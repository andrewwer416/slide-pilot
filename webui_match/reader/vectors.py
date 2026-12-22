"""Recover native stroke primitives in the rendered coordinate system.

Keep separate strokes independent at an ordinary intersection. Require an
endpoint, marked junction or a common vertex to splice paths. Check the visible
page again before any native drawing can contribute evidence.
"""

import ctypes as ct
import threading
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, dist, isfinite

import numpy as np

from .geometry import dot, maximum, unit


@dataclass
class Stroke:
    pts: list
    color: tuple
    width: float
    order: int

    def at(self, j):
        return self.pts[:: 1 if j == 0 else -1]

    def length(self):
        return sum(dist(a, b) for a, b in zip(self.pts, self.pts[1:]))


def _coordinates(o, k, mat, H, s):
    import pypdfium2.raw as r

    seg = r.FPDFPath_GetPathSegment(o, k)
    x, y = ct.c_float(), ct.c_float()
    if not r.FPDFPathSegment_GetPoint(seg, x, y):
        return
    u, v = mat.on_point(x.value, y.value)
    a, b = u * s, (H - v) * s
    if not all(isfinite(p) and abs(p) < 9600 for p in (a, b)):
        return
    return (a, b), r.FPDFPathSegment_GetType(seg), bool(r.FPDFPathSegment_GetClose(seg))


def _curves(path):
    first = path[0][0]
    out = [first]
    i = 1
    while i < len(path):
        p, code, closed = path[i]
        if code == 0:
            out.append(p)
            i += 1
        elif code == 1 and i + 2 < len(path):
            a, b, c, d = np.array(
                [out[-1], p, path[i + 1][0], path[i + 2][0]], np.float64
            )
            n = min(180, ceil((dist(a, b) + dist(b, c) + dist(c, d)) / 8))
            t = np.linspace(0, 1, max(4, n) + 1)[1:, None]
            pts = (
                (1 - t) ** 3 * a
                + 3 * (1 - t) ** 2 * t * b
                + 3 * t * t * (1 - t) * c
                + t**3 * d
            )
            out.extend(pts.tolist())
            i += 3
        else:
            return []
    return out


def _clip_bounds(obj, h, s):
    import pypdfium2.raw as raw

    clip = raw.FPDFPageObj_GetClipPath(obj)
    if raw.FPDFClipPath_CountPaths(clip) != 1:
        return None
    n = raw.FPDFClipPath_CountPathSegments(clip, 0)
    if not 3 <= n <= 200:
        return None
    xs = []
    ys = []
    for i in range(n):
        seg = raw.FPDFClipPath_GetPathSegment(clip, 0, i)
        x = ct.c_float()
        y = ct.c_float()
        if not raw.FPDFPathSegment_GetPoint(seg, x, y):
            return None
        xs.append(x.value * s)
        ys.append((h - y.value) * s)
    return min(xs), min(ys), max(xs), max(ys)


def primitives(pdf, page, shape):
    """Open paths only. Raster-only documents yield no native evidence."""
    if not pdf:
        return [], []
    import pypdfium2 as p
    import pypdfium2.raw as r

    lines = []
    photos = []
    with (
        vars(p).setdefault("_slide_pilot_render_lock", threading.Lock()),
        p.PdfDocument(pdf) as doc,
    ):
        pg = doc[page - 1]
        w, h = pg.get_size()
        if pg.get_rotation() or max(map(abs, pg.get_bbox()[:2])) > 0.01:
            return [], []
        s = max(shape[:2]) / max(w, h)
        for order, o in enumerate(pg.get_objects(max_depth=1)):
            if order > 12000 or len(lines) > 1800:
                return [], []
            if o.type == r.FPDF_PAGEOBJ_IMAGE:
                a, b, c, d = o.get_bounds()
                coords = [a * s, (h - d) * s, c * s, (h - b) * s]
                clip = _clip_bounds(o, h, s)
                if clip:
                    coords = [
                        fn(v, cut)
                        for v, cut, fn in zip(coords, clip, (max, max, min, min))
                    ]
                if (
                    all(isfinite(v) and abs(v) < 13000 for v in coords)
                    and coords[2] > coords[0]
                    and coords[3] > coords[1]
                ):
                    photos.append(list(map(round, coords)))
                continue
            if o.type != r.FPDF_PAGEOBJ_PATH:
                continue
            count = r.FPDFPath_CountSegments(o)
            fill, stroke = ct.c_int(), ct.c_int()
            if (
                not 2 <= count <= 220
                or not r.FPDFPath_GetDrawMode(o, fill, stroke)
                or fill.value
                or not stroke.value
            ):
                continue
            width = ct.c_float()
            col = [ct.c_uint() for _ in range(4)]
            if not r.FPDFPageObj_GetStrokeWidth(
                o, width
            ) or not r.FPDFPageObj_GetStrokeColor(o, *col):
                continue
            z = width.value * s
            if col[-1].value < 100 or not 0 <= z <= 25:
                continue
            mat = o.get_matrix()
            path = [_coordinates(o, k, mat, h, s) for k in range(count)]
            if any(not v or v[-1] for v in path) or dist(path[0][0], path[-1][0]) < 1:
                continue
            pts = _curves(path)
            if len(pts) < 2 or len(pts) > 1800:
                continue
            lines.append(Stroke(pts, tuple(c.value for c in col[:3]), z, order))
    return lines, photos


def _near(p, a, b):
    u = (b[0] - a[0], b[1] - a[1])
    t = dot((p[0] - a[0], p[1] - a[1]), u) / max(0.001, dot(u, u))
    if not 0 <= t <= 1:
        return 1e6
    return dist(p, (a[0] + t * u[0], a[1] + t * u[1]))


def _sample(line):
    pts = []
    for a, b in zip(line.pts, line.pts[1:]):
        n = min(1200, max(1, round(dist(a, b) / 2)))
        if n <= 1:
            pts.append(a)
        else:
            pts.extend(np.linspace(a, b, n, endpoint=False).tolist())
    pts.append(line.pts[-1])
    return np.array(pts)


def _visible(line, rgb, layers):
    pts = _sample(line)
    h, w = rgb.shape[:2]
    xs, ys = np.floor(pts).astype(np.int32).T
    xs = xs.clip(1, w - 2)
    ys = ys.clip(1, h - 2)
    col = np.array(line.color, np.int16)
    actual = np.minimum.reduce(
        [
            np.abs(rgb[ys + j, xs + i] - col).max(axis=1)
            for i, j in ((0, 0), (-1, 0), (1, 0), (0, 1), (0, -1))
        ]
    )
    probs = np.maximum.reduce(
        [
            layers[0, ys + j, xs + i]
            for i, j in ((0, 0), (-1, 0), (1, 0), (0, 1), (0, -1))
        ]
    )
    support = (actual < 52) | (probs > 125)
    return float((probs > 75).mean()), float(support.mean())


def _nearby(vertices, radius):
    grid = defaultdict(list)
    for key, (x, y) in vertices.items():
        u, v = int(x // radius), int(y // radius)
        for i in (u - 1, u, u + 1):
            for j in (v - 1, v, v + 1):
                for other in grid[i, j]:
                    if dist(vertices[key], vertices[other]) <= radius:
                        yield key, other
        grid[u, v].append(key)


def native_paths(pdf, page, rgb, layers, terminal=None):
    lines, photos = primitives(pdf, page, rgb.shape)
    if not lines:
        return [], photos
    from .visibility import contribution, visibility

    delta = contribution(pdf, page, rgb, {stroke_line.order for stroke_line in lines})
    # Some editors draw a thick erasing stroke and a foreground stroke
    # along the exact same path. Only the last exposed centerline survives.
    unique = {}
    for line in lines:
        pts = tuple((round(x), round(y)) for x, y in line.pts)
        unique[min(pts, pts[::-1])] = line
    lines = list(unique.values())
    parents = list(range(len(lines)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        if a != b:
            parents[a] = b

    def compatible(i, j):
        return max(abs(a - b) for a, b in zip(lines[i].color, lines[j].color)) <= 46

    vertices = {(i, j): line.pts[-j] for i, line in enumerate(lines) for j in range(2)}
    attached = set()
    dots = set()
    neighbors = defaultdict(list)
    for a, b in _nearby(vertices, 3.0):
        if a[0] == b[0]:
            continue
        if dist(vertices[a], vertices[b]) > 1.1 and not compatible(a[0], b[0]):
            continue
        neighbors[a].append(b)
        neighbors[b].append(a)
    for k, peers in neighbors.items():
        if k in attached:
            continue
        if terminal and terminal(vertices[k]):
            continue
        cluster = [k] + peers
        marked = maximum(layers[1], vertices[k], 5) > 110
        if marked:
            dots.add(k)
        pt = vertices[k]
        if (
            not marked
            and maximum(layers[2], pt, 3) > 180
            and maximum(layers[3], pt, 20) > 130
        ):
            # A line drawn to the center may hide under its terminal.
            # Other leads to that center remain separate.
            continue
        if len(cluster) == 2:

            def tangent(q):
                seg = lines[q[0]].at(q[1])
                return unit(seg[0], seg[1])

            if (
                dot(tangent(k), tangent(peers[0])) > 0.35
                and maximum(layers[2], pt, 12) > 130
                and not marked
            ):
                # Two leads may fan out from exactly the same terminal.
                # Keep each lead intact if both leave in the same direction.
                continue
        if len(cluster) == 4 and not marked:

            def axis(end):
                pts = lines[end[0]].at(end[1])
                return unit(pts[0], pts[1])

            pair = min(peers, key=lambda e: dot(axis(k), axis(e)))
            if dot(axis(k), axis(pair)) < -0.8:
                others = [q for q in peers if q != pair]
                if dot(axis(others[0]), axis(others[1])) < -0.8:
                    join(k[0], pair[0])
                    join(others[0][0], others[1][0])
                    attached.update(cluster)
                    continue
        for peer in peers:
            join(k[0], peer[0])
        attached.update(cluster)
    bounds = []
    count = 0
    for stroke_line in lines:
        xs, ys = zip(*stroke_line.pts)
        bounds.append((min(xs), min(ys), max(xs), max(ys)))
        count += len(stroke_line.pts)
    if count > 16000:
        return [], photos
    boxes = np.array(bounds)
    # Only free *ends* can join the interior of another stroke.
    for k, p in vertices.items():
        if k in attached or k in neighbors:
            continue
        if terminal and terminal(p):
            continue
        i = k[0]
        x, y = p
        hits = np.flatnonzero(
            (boxes[:, 0] <= x + 3)
            & (boxes[:, 1] <= y + 3)
            & (boxes[:, 2] >= x - 3)
            & (boxes[:, 3] >= y - 3)
        )
        marked = maximum(layers[1], p, 6) > 110
        for j in hits.tolist():
            if i == j or not compatible(i, j):
                continue
            q = lines[j]
            if min(_near(p, a, b) for a, b in zip(q.pts, q.pts[1:])) > (
                3 if marked else 1.45
            ):
                continue
            if not marked and lines[i].color != lines[j].color:
                # A cut in one line can land exactly on a different wire.
                # Check for a collinear, same-paint continuation across a
                # blank space before permitting a tee at that point.
                inside = lines[i].at(k[1])[1]
                outward = unit(inside, p)

                def continuation(end):
                    r, side = end
                    if r in (i, j) or lines[r].color != lines[i].color:
                        return False
                    z = vertices[end]
                    if not 4 < dist(p, z) < 82 or dot(outward, unit(p, z)) < 0.994:
                        return False
                    return dot(outward, unit(z, lines[r].at(side)[1])) > 0.99

                if any(continuation(end) for end in vertices):
                    continue
            join(i, j)
            attached.add(k)
            if marked:
                dots.add(k)
    groups = defaultdict(list)
    for i in range(len(lines)):
        groups[root(i)].append(i)
    paths = []
    for group in groups.values():
        length = sum(lines[i].length() for i in group)
        if length < 56:
            continue
        endpoints = []
        joints = []
        for i in group:
            for j in (0, 1):
                v = (i, j)
                p = tuple(round(z) for z in vertices[v])
                if v in dots:
                    joints.append(p)
                if v in attached:
                    continue
                route = lines[i].at(j)
                far = next((q for q in route[1:] if dist(q, route[0]) >= 12), route[-1])
                endpoints.append(
                    dict(xy=p, axis=unit(route[0], far), tip=maximum(layers[4], p, 12))
                )
        if len(endpoints) < 2:
            continue
        edges = [np.rint(lines[i].pts).astype(int).tolist() for i in group]
        track = seen = 0
        for i in group:
            t, s = _visible(lines[i], rgb, layers)
            track += t * lines[i].length()
            seen += s * lines[i].length()
        fraction, gap = visibility([lines[i] for i in group], delta)
        paths.append(
            dict(
                contribution=fraction,
                occlusion=gap,
                edges=edges,
                ends=endpoints,
                dots=joints,
                blocked=seen < length * 0.64,
                length=round(length, 1),
                stroke=round(track / length, 3),
                visible=round(seen / length, 3),
                native=True,
                colors=[lines[i].color for i in group],
            )
        )
    return paths, photos
