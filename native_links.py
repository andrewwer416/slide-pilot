"""Page-local DrawingML connection evidence from the original PowerPoint file.

Certification means one native connector joins two explicitly referenced,
labelled shapes at their declared sites. It says nothing about a rendered
page's pixels, the meaning of an arrow, or whether other connections exist.
No PDF, OCR, model text, object names or alt text enter the decision.
"""

import cmath
import math
import posixpath
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from connector_evidence import _bounds_of
from slide_core import normalized_phrase

_ERRORS = (
    BadZipFile,
    OSError,
    ET.ParseError,
    ValueError,
    ArithmeticError,
    LookupError,
    RuntimeError,
    EOFError,
    zlib.error,
)
_TRUE = {"1", "true", "on"}
_RECTANGLES = {"rect", "roundRect", "flowChartProcess"}
_DIAMONDS = {"diamond", "flowChartDecision"}
_SUPPORTED = _RECTANGLES | _DIAMONDS | {"ellipse"}
_ARROWS = {"arrow", "stealth", "triangle"}


def _xml(deck, name):
    if deck.getinfo(name).file_size > 8_000_000:
        raise ValueError("Oversize XML")
    raw = deck.read(name)
    if b"\0" in raw or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("Unsupported XML")
    return ET.fromstring(raw)


def _presentation(deck):
    main = _xml(deck, "ppt/presentation.xml")
    size = main.find("{*}sldSz")
    if size is None:
        raise ValueError("Missing slide size")
    w, h = (int(size.attrib[k]) for k in ("cx", "cy"))
    if min(w, h) <= 0:
        raise ValueError("Invalid slide size")
    rels = {}
    for rel in _xml(deck, "ppt/_rels/presentation.xml.rels"):
        rid = rel.attrib["Id"]
        if rid in rels:
            raise ValueError("Duplicate relationship")
        name = posixpath.normpath(posixpath.join("ppt", rel.attrib["Target"])).lstrip(
            "/"
        )
        if rel.get("TargetMode", "Internal") == "Internal" and name.startswith(
            "ppt/slides/"
        ):
            rels[rid] = name
    parts = []
    for slide in main.findall("{*}sldIdLst/{*}sldId"):
        refs = [v for k, v in slide.items() if k.endswith("}id")]
        parts.append(rels.get(refs[0]) if len(refs) == 1 else None)
    return complex(w, h), parts


def _transparent(el):
    return el is not None and (
        el.find("{*}noFill") is not None
        or any(
            int(a.get("val", "0")) <= 0
            for key in ("alpha", "alphaMod")
            for a in el.findall(".//{*}" + key)
        )
    )


def _label(el):
    body = el.find("{*}txBody")
    if (
        body is None
        or _transparent(el.find("{*}style/{*}fontRef"))
        or any(_transparent(p) for p in body.findall(".//{*}defRPr"))
    ):
        return ""
    text = []
    for para in body.findall("{*}p"):
        text.append(" ")
        for run in para:
            kind = run.tag.rsplit("}", 1)[-1]
            if kind == "r":
                if _transparent(run.find("{*}rPr")):
                    return ""
                text.append(run.findtext("{*}t", ""))
            elif kind == "br":
                text.append(" ")
            elif kind not in {"pPr", "endParaRPr"}:
                # Fields, equations and alternate content can change on display.
                return ""
    return " ".join("".join(text).split())


@dataclass(frozen=True)
class _Transform:
    """Affine basis in page space, including rotations and group reflections."""

    origin: complex
    dx: complex
    dy: complex

    def __call__(self, x, y):
        return self.origin + x * self.dx + y * self.dy

    def child(self, xf, group):
        def pair(tag, keys):
            elem = xf.find("{*}" + tag)
            if elem is None:
                raise ValueError("Missing transform")
            return (int(elem.attrib[k]) for k in keys)

        x, y = pair("off", ("x", "y"))
        w, h = pair("ext", ("cx", "cy"))
        if min(w, h) < 0:
            raise ValueError("Negative extent")
        center = self(x + w / 2, y + h / 2)
        angle = cmath.rect(1, math.radians(int(xf.get("rot", "0")) / 60000))

        def axis(vector, flag):
            v = angle * vector * (-1 if xf.get(flag, "").lower() in _TRUE else 1)
            return self.dx * v.real + self.dy * v.imag

        dx, dy = axis(w, "flipH"), axis(h * 1j, "flipV")
        origin = center - (dx + dy) / 2
        if group:
            u, v = pair("chOff", ("x", "y"))
            cw, ch = pair("chExt", ("cx", "cy"))
            if w == cw == 0 or h == ch == 0:
                # A collinear group can have zero extent on the same axis in
                # both spaces. No 2-D owner can be validated within that group.
                return None
            if min(w, h, cw, ch) <= 0:
                raise ValueError("Empty group")
            dx, dy = dx / cw, dy / ch
            origin -= u * dx + v * dy
        if not all(cmath.isfinite(v) for v in (origin, dx, dy)):
            raise ValueError("Invalid transform")
        return _Transform(origin, dx, dy)


@dataclass
class _Shape:
    sid: str
    groups: tuple
    kind: str
    xf: _Transform
    label: str

    def distance(self, point):
        """Signed boundary test in local coordinates. Negative means inside."""
        p = point - self.xf.origin
        x, y = self.xf.dx, self.xf.dy
        det = (x.conjugate() * y).imag
        u = abs((p.conjugate() * y).imag / det - 0.5)
        v = abs((x.conjugate() * p).imag / det - 0.5)
        if self.kind == "ellipse":
            d = math.hypot(u, v)
        elif self.kind in _DIAMONDS:
            d = u + v
        else:
            return max((u - 0.5) * abs(x), (v - 0.5) * abs(y))
        return (d - 0.5) * min(abs(x), abs(y))

    def site(self, index):
        count = 8 if self.kind == "ellipse" else 4
        if 0 <= index < count:
            t = math.tau * index / count
            return self.xf(0.5 - math.sin(t) / 2, 0.5 - math.cos(t) / 2)

    def corners(self):
        return [self.xf(x, y) for x in (0, 1) for y in (0, 1)]


@dataclass
class _Line:
    sid: str
    groups: tuple
    path: list
    refs: tuple
    markers: tuple
    style: tuple


def _curve3(xf, adj):
    """Sample the two cubic sections of the DrawingML curvedConnector3 preset."""
    mid = xf(adj, 0.5)
    sections = (
        (xf(0, 0), xf(adj / 2, 0), xf(adj, 0.25), mid),
        (mid, xf(adj, 0.75), xf((1 + adj) / 2, 1), xf(1, 1)),
    )
    points = [xf(0, 0)]
    for a, b, c, d in sections:
        for i in range(1, 25):
            t = i / 24
            s = 1 - t
            p = s**3 * a + 3 * s**2 * t * b + 3 * s * t**2 * c + t**3 * d
            if abs(p - points[-1]) > 1e-6:
                points.append(p)
    return points


def _path(xf, preset):
    kind = preset.get("prst")
    if kind in ("line", "straightConnector1"):
        return [xf(0, 0), xf(1, 1)] if abs(xf.dx + xf.dy) > 1e-6 else []
    if kind not in {
        "bentConnector2",
        "bentConnector3",
        "bentConnector4",
        "bentConnector5",
        "curvedConnector3",
    }:
        return []
    adj = {"adj1": 0.5, "adj2": 0.5, "adj3": 0.5}
    for guide in preset.findall("{*}avLst/{*}gd"):
        fmla = guide.get("fmla", "")
        if guide.get("name") not in adj or not fmla.startswith("val "):
            return []
        adj[guide.get("name")] = int(fmla[4:]) / 100000
    a, b, c = adj.values()
    if kind == "curvedConnector3":
        return _curve3(xf, a)
    bends = {
        "2": [(1, 0)],
        "3": [(a, 0), (a, 1)],
        "4": [(a, 0), (a, b), (1, b)],
        "5": [(a, 0), (a, b), (c, b), (c, 1)],
    }
    path = [xf(0, 0)]
    for u, v in [*bends[kind[-1]], (1, 1)]:
        p = xf(u, v)
        if abs(p - path[-1]) > 1e-6:
            path.append(p)
    return path


def _line(el, sid, groups, path):
    ln = el.find("{*}spPr/{*}ln")
    ref = el.find("{*}style/{*}lnRef")
    if ln is None and ref is None:
        return None
    if (
        _transparent(ln)
        or _transparent(ref)
        or (ln is not None and int(ln.get("w", "1")) <= 0)
    ):
        return None
    if (
        ref is not None
        and ref.get("idx") == "0"
        and (ln is None or ln.find("{*}solidFill") is None)
    ):
        return None
    refs = []
    for side in ("stCxn", "endCxn"):
        tags = el.findall("{*}nvCxnSpPr/{*}cNvCxnSpPr/{*}" + side)
        if len(tags) > 1:
            return None
        refs.append(
            (tags[0].attrib["id"], int(tags[0].attrib["idx"])) if tags else None
        )
    markers = []
    for name in ("headEnd", "tailEnd"):
        tags = el.findall("{*}spPr/{*}ln/{*}" + name)
        value = tags[0].get("type", "none") if tags else "none"
        if len(tags) > 1 or value not in _ARROWS | {"none", "oval", "diamond"}:
            return None
        markers.append(value)
    style = (
        tuple(sorted(ln.items())) if ln is not None else (),
        tuple(
            ET.tostring(t)
            for t in ln
            if t.tag.rsplit("}", 1)[-1] not in ("headEnd", "tailEnd")
        )
        if ln is not None
        else (),
        ET.tostring(ref) if ref is not None else b"",
    )
    return _Line(sid, groups, path, tuple(refs), tuple(markers), style)


def _objects(tree, scale):
    shapes, lines = [], []
    seen = set()

    def walk(parent, xf, groups):
        if len(groups) > 16:
            raise ValueError("Excessive nesting")
        for el in parent:
            kind = el.tag.rsplit("}", 1)[-1]
            if kind not in ("grpSp", "sp", "cxnSp", "pic", "graphicFrame"):
                continue
            props = el.find("*/{*}cNvPr")
            if props is None:
                continue
            sid = props.attrib["id"]
            if (
                not sid.isascii()
                or not sid.isdecimal()
                or len(sid) > 10
                or int(sid) in seen
                or len(seen) >= 600
            ):
                raise ValueError("Invalid shape inventory")
            seen.add(int(sid))
            if props.get("hidden", "").lower() in _TRUE:
                continue
            group = kind == "grpSp"
            transform = el.find("{*}grpSpPr/{*}xfrm" if group else "{*}spPr/{*}xfrm")
            if kind == "graphicFrame":
                transform = el.find("{*}xfrm")
            if transform is None:
                continue
            local = xf.child(transform, group)
            if group:
                if local is not None:
                    walk(el, local, (*groups, sid))
                continue
            preset = el.find("{*}spPr/{*}prstGeom")
            geom = preset.get("prst") if preset is not None else ""
            if kind == "cxnSp" or geom == "line":
                path = _path(local, preset) if preset is not None else []
                if len(path) >= 2 and (line := _line(el, sid, groups, path)):
                    lines.append(line)
            elif abs((local.dx.conjugate() * local.dy).imag) > 1e-6:
                label = _label(el) if kind == "sp" else ""
                shapes.append(_Shape(sid, groups, geom, local, label))

    walk(tree, _Transform(0j, scale, scale * 1j), ())
    return shapes, lines


def _near_segment(p, a, b):
    t = ((p - a) / (b - a)).real
    return abs(p - (a + min(1, max(0, t)) * (b - a))) < 0.1


def _chains(lines, shapes):
    """Join only mutual, unmarked, matching tips. Stop at shapes and forks."""
    tips = [p for line in lines for p in (line.path[0], line.path[-1])]
    joins = {}
    for i, p in enumerate(tips):
        line = lines[i // 2]
        if line.refs[i % 2] or line.markers[i % 2] != "none":
            continue
        if any(s.distance(p) <= 1 for s in shapes):
            continue
        neighbors = [
            j for j, q in enumerate(tips) if j // 2 != i // 2 and abs(p - q) < 0.1
        ]
        if len(neighbors) != 1:
            continue
        j = neighbors[0]
        other = lines[j // 2]
        if line.groups != other.groups or line.style != other.style:
            continue
        if any(
            _near_segment(p, a, b)
            for k, candidate in enumerate(lines)
            if k not in (i // 2, j // 2)
            for a, b in zip(candidate.path, candidate.path[1:])
        ):
            continue
        joins[i] = j
    joins = {i: j for i, j in joins.items() if joins.get(j) == i}
    used = set()
    for start in range(len(tips)):
        if start in joins or start // 2 in used:
            continue
        i, parts, path = start, [], []
        while i // 2 not in used:
            used.add(i // 2)
            line = lines[i // 2]
            parts.append(line)
            points = line.path if i % 2 == 0 else line.path[::-1]
            path.extend(points[1:] if path else points)
            i ^= 1
            if i not in joins:
                if (
                    len(parts) <= 16
                    and len(path) <= 64
                    and abs(path[0] - path[-1]) >= 1
                ):
                    yield parts, path, (start % 2, i % 2)
                break
            i = joins[i]


def _owner(shapes, tip, next_point, ref):
    # All distances use 1000 units along the long edge. Never replace a stale
    # reference with a different nearby object, even for a review candidate.
    contacts = [s for s in shapes if abs(s.distance(tip)) <= 1]
    if len(contacts) != 1:
        return None
    shape = contacts[0]
    if shape.kind not in _SUPPORTED or not shape.label or len(shape.label) > 240:
        return None
    if ref:
        site = shape.site(ref[1])
        if shape.sid != ref[0] or site is None or abs(site - tip) > 0.5:
            return None
    step = next_point - tip
    outside = tip + step * min(1, 3 / abs(step))
    if shape.distance(outside) <= shape.distance(tip) + 0.05:
        return None
    return shape


def _obstructed(shapes, path):
    # A third object over the line, or a line crossing back through its own
    # endpoint, requires a rendered review. Use bounding boxes for rejection.
    for a, b in zip(path, path[1:]):
        left, top, right, bottom = _bounds_of([(p.real, p.imag) for p in (a, b)])
        for shape in shapes:
            x, y, r, s = _bounds_of([(p.real, p.imag) for p in shape.corners()])
            if r <= left or x >= right or s <= top or y >= bottom:
                continue
            count = math.ceil(abs(b - a))
            if any(
                shape.distance(a + (b - a) * (i / count)) < -1 for i in range(count + 1)
            ):
                return True
    return False


def _records(shapes, lines, size):
    def inside(point):
        return 0 <= point.real <= size.real and 0 <= point.imag <= size.imag

    def normalized(point):
        return [round(point.real / size.real, 7), round(point.imag / size.imag, 7)]

    names = Counter(normalized_phrase(s.label) for s in shapes)
    for parts, path, sides in _chains(lines, shapes):
        if not all(map(inside, path)):
            continue
        reasons, ends, arrows = [], [], []
        if len(parts) > 1:
            reasons.append("joined_segments")
        terminals = (
            (parts[0], sides[0], path[0], path[1]),
            (parts[-1], sides[1], path[-1], path[-2]),
        )
        for line, side, tip, other in terminals:
            ref = line.refs[side]
            shape = _owner(shapes, tip, other, ref)
            if shape is None or not all(map(inside, shape.corners())):
                break
            key = normalized_phrase(shape.label)
            if not key or names[key] != 1:
                reasons.append("ambiguous_label")
            if ref is None:
                reasons.append("geometric_attachment")
            arrows.append(line.markers[side] in _ARROWS)
            ends.append(
                dict(
                    id=shape.sid,
                    label=shape.label,
                    groups=list(shape.groups),
                    box=list(_bounds_of([normalized(p) for p in shape.corners()])),
                    attachment="explicit" if ref else "geometric",
                    site=ref[1] if ref else None,
                    marker=line.markers[side],
                )
            )
        if len(ends) != 2 or ends[0]["id"] == ends[1]["id"]:
            continue
        if _obstructed(shapes, path):
            reasons.append("intervening_shape")
        direction = ("unknown", "a_to_b", "b_to_a", "both")[2 * arrows[0] + arrows[1]]
        yield dict(
            a=ends[0],
            b=ends[1],
            connector_ids=[line.sid for line in parts],
            connector_groups=list(parts[0].groups),
            path=list(map(normalized, path)),
            direction=direction,
            reasons=list(dict.fromkeys(reasons)),
        )


def _page(deck, report, dims):
    root = _xml(deck, report["part"])
    if root.get("show", "1").lower() in ("0", "false", "off"):
        report["status"] = "hidden"
        return
    tree = root.find("{*}cSld/{*}spTree")
    if tree is None or sum(1 for _ in tree.iter()) > 50000:
        raise ValueError("Invalid shape tree")
    scale = 1000 / max(dims.real, dims.imag)
    shapes, lines = _objects(tree, scale)
    records = list(_records(shapes, lines, dims * scale))
    for record in records:
        report["leads" if record["reasons"] else "certified"].append(record)
    report["status"] = "ok"


def native_link_pages(source, numbers):
    """Read requested original slide numbers (1-based) from one shared archive.

    Missing pages, hidden slides and invalid sources return empty reports.
    A hidden slide still consumes its position in the presentation order.
    """
    reports = {
        n: dict(page=n, part=None, status="invalid", certified=[], leads=[])
        for n in numbers
    }
    if not reports:
        return reports
    try:
        with ZipFile(BytesIO(source) if isinstance(source, bytes) else source) as deck:
            dims, parts = _presentation(deck)
            for n, report in reports.items():
                if type(n) is not int or not 1 <= n <= len(parts):
                    report["status"] = "missing"
                    continue
                report["part"] = parts[n - 1]
                if report["part"]:
                    try:
                        _page(deck, report, dims)
                    except _ERRORS:
                        continue
    except _ERRORS:
        pass
    return reports


def native_links(source, page):
    """Return JSON-ready evidence for one original slide in PPTX bytes or a Path.

    Boxes (left, top, right, bottom) and points are relative to slide dimensions,
    from the top left. A and B are path order. Direction only reports explicit
    arrowhead placement. Geometric matches and joined segments are leads only.
    """
    return native_link_pages(source, [page])[page]
