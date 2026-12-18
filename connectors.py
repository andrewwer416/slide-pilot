"""Extract PowerPoint connector evidence at packaging time. No model calls."""

import math
import posixpath
import re
import zipfile
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree as ET

# Work in slide coordinates scaled to the same long edge as the stored render.
EDGE = 2400
JOIN = 3.0
NODE_GAP = 12.0
ARROWS = {"arrow", "stealth", "triangle"}
STRAIGHT = {"line", "lineInv", "straightConnector1"}
BLOCK_ARROWS = {
    "rightArrow": ((0, 0.5), (1, 0.5)),
    "leftArrow": ((1, 0.5), (0, 0.5)),
    "upArrow": ((0.5, 1), (0.5, 0)),
    "downArrow": ((0.5, 0), (0.5, 1)),
}


@dataclass(frozen=True)
class Segment:
    points: tuple
    refs: tuple = (None, None)
    arrows: tuple = (False, False)
    strip: bool = False
    rgb: str = ""


@dataclass(frozen=True)
class Bar:
    ident: str
    box: tuple
    axis: int  # 0 measures from the left, 1 from the top
    cuts: tuple
    labels: dict

    def contact(self, point, other):
        """Require an approach from outside a long edge, not a parallel line."""
        a, c = self.axis, 1 - self.axis
        if not self.box[a] <= point[a] <= self.box[a + 2]:
            return None
        if abs(other[c] - point[c]) < 0.5 * math.dist(point, other):
            return None
        for side, sign in ((0, -1), (2, 1)):
            edge = self.box[c + side]
            if abs(point[c] - edge) <= NODE_GAP and (other[c] - edge) * sign > max(
                0, (point[c] - edge) * sign
            ):
                return ("left", "top", "right", "bottom")[c + side]
        return None

    def measure(self, point, edge):
        """Locate a terminal on the bar without assuming evenly spaced labels."""
        a = self.axis
        start, stop = self.box[a], self.box[a + 2]
        pos = point[a]

        def percent(x):
            return round(100 * (x - start) / (stop - start), 2)

        result = {
            "edge": edge,
            "from": ("left", "top")[a],
            "position_pct": percent(pos),
        }
        if self.cuts:
            if any(abs(pos - cut) <= JOIN for cut in self.cuts):
                result["note"] = "on or near a divider"
                return result, None
            index = bisect_right(self.cuts, pos)
            lo = self.cuts[index - 1] if index else start
            hi = self.cuts[index] if index < len(self.cuts) else stop
            result.update(
                interval=index + 1,
                interval_count=len(self.cuts) + 1,
                interval_pct=[percent(lo), percent(hi)],
            )
            # A box spanning two intervals cannot name either one reliably.
            matches = [
                (box, label)
                for box, label in self.labels.values()
                if lo - JOIN <= box[a] and box[a + 2] <= hi + JOIN
            ]
            bounds = list(self.box)
            bounds[a], bounds[a + 2] = lo, hi
        else:
            # Without actual dividers, only report direct alignment. Never
            # extrapolate a label's range halfway to the neighboring label.
            matches = [
                (box, label)
                for box, label in self.labels.values()
                if box[a] <= pos <= box[a + 2]
            ]
            result["note"] = "label alignment only, boundaries unknown"
            bounds = None
        if len(matches) == 1:
            box, result["label"] = matches[0]
            return result, bounds or box
        if matches:
            result["note"] = "multiple possible labels"
        elif not self.cuts:
            result["note"] = "no aligned label or measured interval"
        return result, bounds


def slides(pptx):
    """Preserve presentation order and the original numbers of visible slides."""
    with zipfile.ZipFile(pptx) as z:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        rels = ET.fromstring(z.read("ppt/_rels/presentation.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        size = pres.find("{*}sldSz")
        dims = (
            tuple(int(size.get(k, "0")) for k in ("cx", "cy"))
            if size is not None
            else (0, 0)
        )
        for n, slide in enumerate(pres.findall("./{*}sldIdLst/{*}sldId"), 1):
            rid = next(v for k, v in slide.attrib.items() if k.endswith("}id"))
            path = posixpath.normpath(posixpath.join("ppt", targets[rid])).lstrip("/")
            root = ET.fromstring(z.read(path))
            if root.get("show", "1").lower() not in ("0", "false", "off"):
                yield n, root, dims


def _pair(xfrm, name, attrs):
    el = xfrm.find("{*}" + name)
    return tuple(int(el.attrib[k]) for k in attrs)


def _mapping(xfrm, parent, group):
    x, y = _pair(xfrm, "off", ("x", "y"))
    w, h = _pair(xfrm, "ext", ("cx", "cy"))
    if group:
        u, v = _pair(xfrm, "chOff", ("x", "y"))
        sw, sh = _pair(xfrm, "chExt", ("cx", "cy"))
        if not sw or not sh:
            raise ValueError("Empty group")
    else:
        u, v, sw, sh = 0, 0, 1, 1
    a = math.radians(int(xfrm.get("rot", "0")) / 60000)
    c, s = math.cos(a), math.sin(a)
    sx = -w if xfrm.get("flipH") in ("1", "true") else w
    sy = -h if xfrm.get("flipV") in ("1", "true") else h

    def point(i, j):
        dx, dy = ((i - u) / sw - 0.5) * sx, ((j - v) / sh - 0.5) * sy
        return parent(x + w / 2 + c * dx - s * dy, y + h / 2 + s * dx + c * dy)

    return point


def _objects(group, parent):
    for shape in group:
        kind = shape.tag.split("}")[-1]
        if kind not in {"sp", "grpSp", "cxnSp", "pic"}:
            continue
        meta = shape.find("./*/{*}cNvPr")
        if meta is None or meta.get("hidden") in ("1", "true"):
            continue
        props = shape.find("{*}grpSpPr" if kind == "grpSp" else "{*}spPr")
        if props is None:
            continue
        try:
            point = _mapping(props.find("{*}xfrm"), parent, kind == "grpSp")
        except (AttributeError, KeyError, ValueError, TypeError):
            continue
        if kind == "grpSp":
            yield from _objects(shape, point)
        else:
            yield shape, props, meta.get("id"), point


def _bounds(points):
    x, y = zip(*points)
    return min(x), min(y), max(x), max(y)


def _bar_shape(shape, props, kind, pt, box):
    """Only long, axis-aligned rectangles can supply reliable bar edges."""
    if kind not in {"rect", "roundRect", "round1Rect", "round2SameRect"}:
        return False
    short, long = sorted((box[2] - box[0], box[3] - box[1]))
    if short <= 6 or long < max(90, 3 * short):
        return False
    text = shape.find("./{*}nvSpPr/{*}cNvSpPr")
    if text is not None and text.get("txBox") in ("1", "true"):
        return False
    if (
        props.find("{*}noFill") is not None
        and props.find("./{*}ln/{*}noFill") is not None
    ):
        return False
    origin = pt(0, 0)
    return all(
        min(abs(v - u) for v, u in zip(origin, corner)) < 0.5
        for corner in (pt(1, 0), pt(0, 1))
    )


def _collect(root, dims, native):
    """Skip invisible objects and use only labels also found in rendered text."""
    nodes, lines, heads = {}, [], []
    rectangles = set()
    strips = []
    tree = root.find("./{*}cSld/{*}spTree")
    if tree is None or min(dims) <= 0:
        return nodes, lines, heads, rectangles
    scale = EDGE / max(dims)
    visible = "".join(native.casefold().split())

    def in_slide(p):
        return all(-0.5 <= v <= d * scale + 0.5 for v, d in zip(p, dims))

    for shape, props, ident, pt in _objects(tree, lambda x, y: (x * scale, y * scale)):
        geom = props.find("{*}prstGeom")
        kind = geom.get("prst", "") if geom is not None else ""
        start, end = (pt(0, 1), pt(1, 0)) if kind == "lineInv" else (pt(0, 0), pt(1, 1))
        if not in_slide(start) or not in_slide(end):
            continue
        if kind in STRAIGHT or shape.tag.endswith("}cxnSp"):
            if props.find("./{*}ln/{*}noFill") is not None:
                continue
            refs = []
            for tag in ("stCxn", "endCxn"):
                ref = shape.find("./{*}nvCxnSpPr/{*}cNvCxnSpPr/{*}" + tag)
                refs.append(ref.get("id") if ref is not None else None)
            # For native curves and elbows trust explicit bindings only.
            if kind not in STRAIGHT and not all(refs):
                continue
            arrows = []
            for tag in ("headEnd", "tailEnd"):
                mark = props.find("./{*}ln/{*}" + tag)
                arrows.append(mark is not None and mark.get("type") in ARROWS)
            if math.dist(start, end) > JOIN:
                color = props.find("./{*}ln/{*}solidFill/{*}srgbClr")
                rgb = (
                    color.get("val", "") if color is not None and not len(color) else ""
                )
                rgb = rgb.upper() if re.fullmatch("[0-9a-fA-F]{6}", rgb) else ""
                lines.append(Segment((start, end), tuple(refs), tuple(arrows), rgb=rgb))
            continue
        box = _bounds([pt(0, 0), pt(0, 1), pt(1, 0), pt(1, 1)])
        x, y, r, b = box
        label = " ".join(
            "".join(t.text or "" for t in p.iterfind(".//{*}t"))
            for p in shape.findall("./{*}txBody/{*}p")
        )
        label = " ".join(label.split())
        if not label and kind in BLOCK_ARROWS and props.find("{*}noFill") is None:
            axis = tuple(pt(*p) for p in BLOCK_ARROWS[kind])
            if math.dist(*axis) > JOIN:
                lines.append(Segment(axis, arrows=(False, True)))
            continue
        if not label and kind == "rect" and props.find("{*}noFill") is None:
            width = math.dist(pt(0, 0), pt(1, 0))
            height = math.dist(pt(0, 0), pt(0, 1))
            if 0 < min(width, height) <= 6 and max(width, height) >= 8 * min(
                width, height
            ):
                strips.append(
                    (pt(0, 0.5), pt(1, 0.5))
                    if width > height
                    else (pt(0.5, 0), pt(0.5, 1))
                )
                continue
        if "".join(label.casefold().split()) not in visible:
            label = ""
        if (
            kind == "triangle"
            and not label
            and max(r - x, b - y) <= 90
            and props.find("{*}noFill") is None
        ):
            heads.append((pt(0.5, 1), pt(0.5, 0)))
        elif ident and min(r - x, b - y) > 4:
            nodes[ident] = (box, label[:150])
            if _bar_shape(shape, props, kind, pt, box):
                rectangles.add(ident)
    # A lone narrow rectangle could just be a border. Limit strips to
    # diagrams that contain line or arrow objects or a possible divided bar.
    if lines or heads or rectangles:
        lines.extend(Segment(strip, strip=True) for strip in strips)
    return nodes, lines, heads, rectangles


def _bar_layouts(nodes, lines, rectangles):
    """Separate cross-bar dividers from connector strokes before joining lines."""
    bars, dividers = [], set()
    labeled = {k: v for k, v in nodes.items() if v[1]}
    for ident in sorted(rectangles):
        box, _ = nodes[ident]
        a = int(box[3] - box[1] > box[2] - box[0])
        c = 1 - a
        start, stop = box[a], box[a + 2]
        near, far = box[c], box[c + 2]
        tolerance = min(NODE_GAP, max(JOIN, 0.15 * (far - near)))
        cuts = []
        for i, line in enumerate(lines):
            if any(line.arrows) or any(line.refs):
                continue
            p, q = line.points
            u, v = sorted((p[c], q[c]))
            x = (p[a] + q[a]) / 2
            if (
                abs(p[a] - q[a]) <= JOIN
                and abs(u - near) <= tolerance
                and abs(v - far) <= tolerance
                and start + JOIN < x < stop - JOIN
            ):
                cuts.append(x)
                dividers.add(i)
        labels = {
            k: (b, label)
            for k, (b, label) in labeled.items()
            if k != ident
            and start - JOIN <= b[a]
            and b[a + 2] <= stop + JOIN
            and near <= (b[c] + b[c + 2]) / 2 <= far
            and b[c + 2] - b[c] <= max(2 * (far - near), 60)
        }
        # A long button or a single ordinary text box is not a segmented bar.
        if not cuts and (
            len(labels) < 2
            or max(b[a] for b, _ in labels.values())
            < min(b[a + 2] for b, _ in labels.values())
        ):
            continue
        unique = []
        for cut in sorted(cuts):
            if not unique or cut - unique[-1] > JOIN:
                unique.append(cut)
        bar = Bar(ident, box, a, tuple(unique), labels)
        # A title banner may also contain several labels. With no dividers,
        # require at least one incoming stroke before treating it as a bar.
        if cuts or any(
            bar.contact(*line.points) or bar.contact(*reversed(line.points))
            for line in lines
        ):
            bars.append(bar)
    return bars, dividers


def _node_labels(nodes):
    # Some diagrams superimpose one or two text boxes on a blank rectangle.
    labeled = {k: v for k, v in nodes.items() if v[1]}
    result = {}
    for key, (box, label) in nodes.items():
        x, y, r, b = box
        if not label and (r - x) * (b - y) < EDGE**2 * 0.1:
            inside = [
                (t, left, text)
                for (left, t, u, v), text in labeled.values()
                if x <= left and y <= t and r >= u and b >= v
            ]
            if 1 <= len(inside) <= 3:
                result[key] = (
                    box,
                    " / ".join(v[2] for v in sorted(inside))[:150],
                    False,
                )
        elif label:
            result[key] = (box, label, True)
    return result


def _edge_distance(point, box):
    x, y = point
    left, t, r, b = box
    if left < x < r and t < y < b:
        return min(x - left, r - x, y - t, b - y)
    return math.hypot(max(left - x, 0, x - r), max(t - y, 0, y - b))


def _resolve(ref, p, other, nodes):
    if ref is not None:
        return nodes.get(ref)
    matches = []
    for box, label, _ in nodes.values():
        d = _edge_distance(p, box)
        x, y = other
        if box[0] < x < box[2] and box[1] < y < box[3]:
            continue
        if d <= NODE_GAP and _edge_distance(other, box) > d:
            matches.append((d, box, label))
    matches.sort()
    if not matches or (len(matches) > 1 and matches[1][0] - matches[0][0] <= JOIN):
        return None
    _, box, label = matches[0]
    return box, label, False


def _tip_candidates(point, other, heads):
    """Separate triangle shapes count only as visual hints, never as bindings."""
    dx, dy = point[0] - other[0], point[1] - other[1]
    for base, tip in heads:
        length = math.dist(base, tip)
        if length <= 1:
            continue
        # A line may stop at the base or underneath a separate triangular tip.
        ux, uy = (tip[0] - base[0]) / length, (tip[1] - base[1]) / length
        x, y = point[0] - base[0], point[1] - base[1]
        if abs(x * uy - y * ux) > JOIN or not -JOIN <= x * ux + y * uy <= length + JOIN:
            continue
        if dx * (tip[0] - base[0]) + dy * (
            tip[1] - base[1]
        ) > 0.96 * length * math.hypot(dx, dy):
            yield tip


def _joins(lines):
    # Index endpoints only. Interior crossings cannot turn one path into another.
    cell = defaultdict(list)
    near = defaultdict(list)
    for i, line in enumerate(lines):
        for side, p in enumerate(line.points):
            x, y = (math.floor(v / JOIN) for v in p)
            here = (i, side)
            for a in (x - 1, x, x + 1):
                for b in (y - 1, y, y + 1):
                    for j, k in cell[a, b]:
                        q = lines[j].points[k]
                        if i != j and math.dist(p, q) <= JOIN:
                            # Two alternatives already make this joint ambiguous.
                            if len(near[here]) < 2:
                                near[here].append((j, k))
                            if len(near[j, k]) < 2:
                                near[j, k].append(here)
            cell[x, y].append(here)
    adjacent = {}
    blocked = set()
    for here, candidates in near.items():
        i, k = here
        if lines[i].refs[k]:
            continue
        if len(candidates) != 1 or len(near[candidates[0]]) != 1:
            blocked.add(here)
            continue
        j, m = candidates[0]
        if lines[i].arrows[k] or lines[j].arrows[m] or lines[j].refs[m]:
            blocked.add(here)
            continue
        if lines[i].rgb and lines[j].rgb and lines[i].rgb != lines[j].rgb:
            blocked.add(here)
            continue
        # Two parallel strands ending side-by-side do not form a U-turn.
        p, q = lines[i].points[k], lines[j].points[m]
        a, b = lines[i].points[1 - k], lines[j].points[1 - m]
        dot = (a[0] - p[0]) * (b[0] - q[0]) + (a[1] - p[1]) * (b[1] - q[1])
        if dot > 0.98 * math.dist(p, a) * math.dist(q, b):
            blocked.add(here)
            continue
        adjacent[here] = (j, m)
    return adjacent, blocked


def _bar_end(bars, ref, p, other):
    matches = []
    for bar in bars:
        if ref and ref != bar.ident and ref not in bar.labels:
            continue
        edge = bar.contact(p, other)
        if edge:
            matches.append((bar, edge))
    if len(matches) == 1:
        bar, edge = matches[0]
        return bar.measure(p, edge)
    return None


def trace(root, dims, native):
    nodes, lines, heads, rectangles = _collect(root, dims, native)
    if not lines:
        return None
    if len(lines) > 2000 or len(nodes) > 4000:
        return {"segments": len(lines), "paths": [], "skipped": len(lines)}
    # Keep native label centers for crop selection when OCR misses small print.
    # They are never interpreted as connections or added to the search index.
    centers = [
        [label, round((x + r) / 2), round((y + b) / 2)]
        for (x, y, r, b), label in nodes.values()
        if label
    ]
    bars, dividers = _bar_layouts(nodes, lines, rectangles)
    lines = [line for i, line in enumerate(lines) if i not in dividers]
    # Do not merge several overlaid segment names into one endpoint label.
    for bar in bars:
        nodes.pop(bar.ident)
    nodes = _node_labels(nodes)
    adjacent, blocked = _joins(lines)
    paths = []
    landings = []
    seen = set()
    skipped = 0
    ignored = 0
    for first in range(len(lines) * 2):
        start = divmod(first, 2)
        if start[0] in seen or start in adjacent:
            continue
        i, k = start
        points = []
        colors = set()
        has_strip = False
        while i not in seen:
            seen.add(i)
            has_strip |= lines[i].strip
            colors.add(lines[i].rgb)
            points.extend([lines[i].points[k], lines[i].points[1 - k]])
            end = i, 1 - k
            if end not in adjacent:
                break
            i, k = adjacent[end]
        parts = len(points) // 2
        if start in blocked or end in blocked:
            skipped += parts
            continue
        labels = []
        boxes = []
        arrows = []
        contacts = []
        terminals = []
        attached = len(points) == 2
        for i, k in (start, end):
            line = lines[i]
            p, other = line.points[k], line.points[1 - k]
            marked = line.arrows[k]
            tips = list(_tip_candidates(p, other, heads)) if not marked else []
            if len(tips) == 1:
                p = tips[0]
                attached = False
            arrows.append(marked or len(tips) == 1)
            terminals.append(p)
            contacts.append(_bar_end(bars, line.refs[k], p, other))
            node = _resolve(line.refs[k], p, other, nodes)
            if node and not contacts[-1]:
                box, label, direct = node
                attached = attached and direct
                boxes.extend([box[:2], box[2:]])
                labels.append(label)
            else:
                labels.append(None)
        if sum(bool(c) for c in contacts) == 1:
            side = 0 if contacts[0] else 1
            landing, bounds = contacts[side]
            if bounds:
                boxes.extend([bounds[:2], bounds[2:]])
            if labels[1 - side]:
                landing["element"] = labels[1 - side]
            else:
                # A measured termination is useful even without a named source.
                landing["other_end_pct_xy"] = [
                    round(100 * v * max(dims) / (d * EDGE), 2)
                    for v, d in zip(terminals[1 - side], dims)
                ]
            if len(colors) == 1 and "" not in colors:
                landing["stroke_rgb"] = colors.pop()
            landings.append(
                {
                    "landing": landing,
                    "parts": parts,
                    "box": [round(x) for x in _bounds(points + terminals + boxes)],
                }
            )
            continue
        if parts == 1 and has_strip and not heads:
            ignored += 1
            continue
        if not all(labels) or labels[0] == labels[1] or (has_strip and not any(arrows)):
            skipped += parts
            continue
        if arrows == [True, False]:
            labels.reverse()
            arrows.reverse()
        direction = "both" if all(arrows) else "forward" if arrows[1] else "unknown"
        rect = _bounds(points + boxes)
        paths.append(
            {
                "ends": labels,
                "direction": direction,
                "parts": parts,
                "attached": attached,
                "box": [round(x) for x in rect],
            }
        )
    return {
        "segments": len(lines) - ignored,
        **(
            {"bars": len(bars), "dividers": len(dividers), "landings": landings}
            if bars
            else {}
        ),
        "centers": centers,
        "paths": paths,
        "skipped": skipped + len(lines) - len(seen),
    }
