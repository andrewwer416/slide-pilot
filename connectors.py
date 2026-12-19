"""Read PPTX slide order and prepare the optional Show connections report."""

import math
import posixpath
import zipfile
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


def _collect(root, dims, native):
    """Skip invisible objects and use only labels also found in rendered text."""
    nodes, lines, heads = {}, [], []
    strips = []
    tree = root.find("./{*}cSld/{*}spTree")
    if tree is None or min(dims) <= 0:
        return nodes, lines, heads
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
                lines.append(Segment((start, end), tuple(refs), tuple(arrows)))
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
    # A lone narrow rectangle could just be a border. Only include strips in
    # diagrams with line or arrow objects, and require a terminal arrow below.
    if lines or heads:
        lines.extend(Segment(strip, strip=True) for strip in strips)
    return nodes, lines, heads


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
        # Two parallel strands ending side-by-side do not form a U-turn.
        p, q = lines[i].points[k], lines[j].points[m]
        a, b = lines[i].points[1 - k], lines[j].points[1 - m]
        dot = (a[0] - p[0]) * (b[0] - q[0]) + (a[1] - p[1]) * (b[1] - q[1])
        if dot > 0.98 * math.dist(p, a) * math.dist(q, b):
            blocked.add(here)
            continue
        adjacent[here] = (j, m)
    return adjacent, blocked


def trace(root, dims, native):
    nodes, lines, heads = _collect(root, dims, native)
    if not lines:
        return None
    if len(lines) > 2000 or len(nodes) > 4000:
        return {"segments": len(lines), "paths": [], "skipped": len(lines)}
    # Keep native label centers for report ordering when OCR misses small print.
    # They are never interpreted as connections or added to the search index.
    centers = [
        [label, round((x + r) / 2), round((y + b) / 2)]
        for (x, y, r, b), label in nodes.values()
        if label
    ]
    nodes = _node_labels(nodes)
    adjacent, blocked = _joins(lines)
    paths = []
    seen = set()
    skipped = 0
    ignored = 0
    for first in range(len(lines) * 2):
        start = divmod(first, 2)
        if start[0] in seen or start in adjacent:
            continue
        i, k = start
        points = []
        has_strip = False
        while i not in seen:
            seen.add(i)
            has_strip |= lines[i].strip
            points.extend([lines[i].points[k], lines[i].points[1 - k]])
            end = i, 1 - k
            if end not in adjacent:
                break
            i, k = adjacent[end]
        parts = len(points) // 2
        if start in blocked or end in blocked:
            skipped += parts
            continue
        if parts == 1 and has_strip and not heads:
            ignored += 1
            continue
        labels = []
        boxes = []
        arrows = []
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
            node = _resolve(line.refs[k], p, other, nodes)
            if not node:
                break
            box, label, direct = node
            attached = attached and direct
            boxes.extend([box[:2], box[2:]])
            labels.append(label)
        if (
            len(labels) != 2
            or labels[0] == labels[1]
            or (has_strip and not any(arrows))
        ):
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
        "centers": centers,
        "paths": paths,
        "skipped": skipped + len(lines) - len(seen),
    }
