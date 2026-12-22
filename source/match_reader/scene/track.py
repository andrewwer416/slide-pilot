"""Local stroke continuity behind an independently visible crossing.

A detached segment may be part of the same trace. Joining it requires both
tangents and the same ink, a narrow aperture, a clear independent stroke on
top at the interruption and no plausible alternative partner. Never draw
over a gap using proximity alone. The inferred span is reported separately.
"""

from collections import defaultdict
from math import dist, hypot

import cv2
import numpy as np

from match_reader import geometry as g

from . import mesh, straight
from .under import fragments, relief, remnant, resembles, tips


def near(q, boxes, rounds):
    x, y = q
    for k, ((x_left, t, r, b), circle) in enumerate(zip(boxes, rounds)):
        if x < x_left - 48 or x > r + 48 or y < t - 48 or y > b + 48:
            continue
        if circle:
            dx, dy = x - 0.5 * (x_left + r), y - 0.5 * (t + b)
            f = hypot(2 * dx / (r - x_left), 2 * dy / (b - t))
            gap = hypot(dx, dy) * (1 - 1 / max(f, 1))
        else:
            gap = hypot(max(x_left - x, 0, x - r), max(t - y, 0, y - b))
        if gap <= min(36, max(19, min(b - t, r - x_left) * 0.30)):
            yield float(gap), k


def terminals(edges, boxes, rounds, unmasked, allow_shallow=False):
    conn = g._halfedges(edges)
    for v, arms in conn.items():
        if len(arms) != 1:
            continue
        i, side = arms[0]
        path = edges[i].at(side)
        if len(path) < 2:
            continue
        used = {i}
        prev = edges[i].ends[1 - side]
        while len(path) < 24 and len(conn[prev]) == 2:
            choice = next(((idx, s) for idx, s in conn[prev] if idx not in used), None)
            if choice is None:
                break
            j, s = choice
            path = path + edges[j].at(s)
            used.add(j)
            prev = edges[j].ends[1 - s]
        if len(path) < 7:
            continue
        tip = path[0]
        options = sorted(near(tip, boxes, rounds))
        if not options:
            continue
        gap, k = options[0]
        if len(options) > 1 and options[1][0] - gap < 6:
            continue
        vec = g.ray(path, 23)
        x_left, t, r, b = boxes[k]
        normal = g.unit(((x_left + r) / 2, (t + b) / 2), tip)
        if not rounds[k]:
            x, y = tip
            face = g.unit((min(max(x_left, x), r), min(max(t, y), b)), tip)
            if g.dot(face, g.ray(path, 9)) > 0.72:
                vec = face
        if g.dot(vec, normal) < 0.25:
            if not allow_shallow or gap > 17 or len(path) < 39:
                continue
            far = g.unit(path[9], path[min(42, len(path) - 1)])
            if g.dot(far, vec) < 0.85:
                continue
            if g.dot(normal, far) < 0.26:
                if rounds[k] or gap > 13:
                    continue
                if g.dot(face, far) < 0.23 or g.dot(face, vec) < 0.16:
                    # A dot centered on a port may deflect the last few
                    # skeleton pixels. Require the more distant shaft to
                    # independently point into that same face.
                    if gap > 9 or len(path) < 55 or g.dot(face, normal) < 0.98:
                        continue
                    along = g.unit(path[20], path[54])
                    if (
                        min(g.dot(face, along), g.dot(normal, along)) < 0.27
                        or g.dot(vec, along) < 0.86
                    ):
                        continue
                    far = along
            vec = far
        if gap > max(12, min(b - t, r - x_left) * 0.30):
            # Inspect the original ink at the very end. A small
            # terminal plug can be wider than the cable.
            if gap > 19 or g.dot(vec, normal) < 0.61:
                continue
            xy = np.rint(tip - np.arange(0, max(4.0, gap - 6))[:, None] * vec).astype(
                int
            )
            xs, ys = xy.T
            if (
                min(xs) < 0
                or min(ys) < 0
                or max(xs) >= unmasked.shape[1]
                or max(ys) >= len(unmasked)
            ):
                continue
            if np.mean(unmasked[ys, xs] > 32) < 0.41:
                continue
        yield dict(node=v, k=k, gap=round(gap, 1), p=tip, d=vec)


def crossmask(field, point, other, width):
    """Test for an independent transverse stroke in the missing interval."""
    x, y = point
    u, v = other
    span = dist(point, other)
    if span < 4:
        return False
    ux = (u - x) / span
    uy = (v - y) / span
    # Probe a cross-section and the space on both sides of it.
    distance = np.linspace(0, span, max(6, round(span) + 1))
    px = x + ux * distance
    py = y + uy * distance
    center = field[np.rint(py).astype(int), np.rint(px).astype(int)]
    on = center != 0
    indices = np.flatnonzero(~on)
    if not len(indices):
        return False
    interior = np.flatnonzero(
        on & (distance >= 0.21 * span) & (distance <= 0.79 * span)
    )
    if not len(interior):
        return False
    h = float(np.median(interior))
    if not indices[0] < h < indices[-1]:
        return False
    cx = x + ux * h
    cy = y + uy * h
    lag = max(8, min(width * 1.8, 18))
    # Search both directions along a single axis. Nearby text won't
    # normally provide a crossing stroke with both arms.
    angles = np.linspace(0.21, np.pi - 0.21, 47)
    along = np.cos(angles)
    perp = np.sin(angles)
    vx = ux * along - uy * perp
    vy = uy * along + ux * perp
    ray = np.linspace(-lag, lag, 29)
    xx = np.rint(cx + vx[:, None] * ray).astype(int)
    yy = np.rint(cy + vy[:, None] * ray).astype(int)
    if (
        xx.min() < 0
        or yy.min() < 0
        or xx.max() >= field.shape[1]
        or yy.max() >= len(field)
    ):
        return False
    support = field[yy, xx].astype(bool)
    if np.any(
        (support.sum(axis=1) >= 25)
        & (support[:, :7].sum(axis=1) >= 5)
        & (support[:, -7:].sum(axis=1) >= 5)
    ):
        return True
    # The crossing stroke may itself be dashed. Ignore short gaps only
    # when the middle of the interval and both more distant portions are
    # actually present on one transverse axis.
    if width > 12 or span > 48:
        return False
    farther = np.flip(np.arange(9, 23, dtype=float))
    t = np.r_[-farther, -4:5, farther[::-1]]
    xx = np.rint(cx + vx[:, None] * t).astype(int)
    yy = np.rint(cy + vy[:, None] * t).astype(int)
    if (
        xx.min() < 0
        or yy.min() < 0
        or xx.max() >= field.shape[1]
        or yy.max() >= len(field)
    ):
        return False
    far = field[yy, xx] > 0
    return bool(
        np.any(
            (far[:, :14].sum(axis=1) >= 10)
            & (far[:, -14:].sum(axis=1) >= 10)
            & (far[:, 14:23].sum(axis=1) >= 7)
            & (support.sum(axis=1) >= 18)
            & (perp > 0.45)
        )
    )


def follows(points, tip, span):
    path = points if points[0] == tip else points[::-1]
    if span >= 16:
        for start, stop in ((13, 45), (19, 52), (8, 34)):
            z = path[start:stop]
            if len(z) < 20:
                continue
            pts = np.asarray(z, dtype=float)
            mid = np.mean(pts, axis=0)
            direction = g.unit(pts[:4].mean(axis=0), pts[-4:].mean(axis=0))
            dirs = np.array([-direction[1], direction[0]])
            if np.max(abs((pts - mid) @ dirs)) > 2.2:
                continue
            yield direction, mid
    if span > 30:
        # The last few skeleton pixels run along an occluding edge at
        # shallow crossings. Estimate the bearing back from that edge.
        probes = ((9, 46), (7, 34))
    else:
        probes = ((3, 19), (1, 9), (6, 30))
    for a, b in probes:
        z = path[a : b + 1]
        if len(z) < 7:
            continue
        ray = g.unit(z[0], z[-1])
        mid = z[len(z) // 2]
        if abs(ray[0] * (mid[1] - z[0][1]) - ray[1] * (mid[0] - z[0][0])) > 1.8:
            continue
        yield ray, z[0]


def collinear(p, q, first, last, width):
    span = dist(p, q)
    axis = g.unit(p, q)
    center = np.add(p, q) * 0.5
    best = None
    for a, ap in follows(first.points, p, span):
        for b, bp in follows(last.points, q, span):
            if g.dot(a, b) > -0.951 or g.dot(axis, a) > -0.85 or g.dot(axis, b) < 0.85:
                continue
            gap = max(
                abs(
                    direction[0] * (center[1] - pt[1])
                    - direction[1] * (center[0] - pt[0])
                )
                for direction, pt in ((a, ap), (b, bp))
            )
            # Allow a small directional error as an occluder gets
            # wider. Both projected rays must still meet the same
            # part of the observed crossing.
            if gap > max(2.35, 0.70 * width) + min(2.0, max(0, span - 30) * 0.065):
                continue
            if best is None or gap < best:
                best = gap
    return best


def aligned(seg, rgb, mask, barrier, across=None):
    free = list(tips(seg, rgb, mask, barrier))
    if len(free) > 360 or len(free) < 2:
        return
    pos = np.array([val[2] for val in free])
    margins = defaultdict(list)
    for j, (a, i, p, d, c, w) in enumerate(free):
        delta = pos - p
        for k in np.nonzero((delta**2).sum(axis=1) < 79**2)[0]:
            if k <= j:
                continue
            b, idx, q, f, e, t = free[k]
            if i == idx:
                continue
            sep = dist(p, q)
            if not 4 <= sep <= min(78, 24 + 8.0 * min(w, t)):
                continue
            if np.max(abs(c - e)) > 66 or max(w, t) > 2 * min(w, t) + 1:
                continue
            error = collinear(p, q, seg[i], seg[idx], min(w, t))
            if error is None:
                continue
            if not crossmask(mask, p, q, 0.5 * (w + t)):
                if across is None:
                    continue
                if not any(
                    crossmask(view, p, q, 0.5 * (w + t))
                    for view in (across if isinstance(across, tuple) else (across,))
                ):
                    continue
            cost = sep + error * 2
            margins[j].append((cost, k))
            margins[k].append((cost, j))

    def only(n):
        ranked = sorted(margins[n])
        if ranked and (len(ranked) == 1 or ranked[1][0] > ranked[0][0] + 9):
            return ranked[0][1]

    for j in sorted(margins):
        k = only(j)
        if k is None or k <= j or only(k) != j:
            continue
        a, i, p = free[j][:3]
        b, idx, q = free[k][:3]
        yield g.Edge((a, b), [p, q])


def extract(rgb, boxes, rounds, red, margin=6, variants=None):
    mask = mesh.mark(rgb.shape, boxes, rounds, margin)
    border = mesh.mark(rgb.shape, boxes, rounds, 11)
    if variants is None:
        if red:
            fields = [
                ("red", cv2.subtract(rgb[:, :, 0], cv2.max(rgb[:, :, 1], rgb[:, :, 2])))
            ]
        else:
            fields = list(zip(["dark", "light"], relief(rgb)))
        variants = [(name, a, (56, 84, 113), 0, None) for name, a in fields]
    for field, level, curves, close, context in variants:
        across = None
        if context is not None:
            across = tuple(
                cv2.bitwise_and(a, 1 - mask)
                for a in (context if isinstance(context, tuple) else (context,))
            )
        for cut in curves:
            if int(level.max()) < cut:
                continue
            layer = (level >= cut).astype("uint8")
            if close > 0:
                layer = cv2.morphologyEx(
                    layer,
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)),
                )
            layer[mask == 1] = 0
            # Keep small interruptions to distinguish a crossing from a joint.
            segments = fragments(layer)
            if not segments:
                continue
            joins = list(aligned(segments, rgb, layer, border, across))
            remnants = list(remnant(segments, joins, rgb, layer, border, boxes, rounds))
            for step, tail in remnants:
                joins.append(step)
                segments.append(tail)
            added = {id(e) for e in joins}
            # A junction connects only the arms belonging to its local route.
            all_edges = segments + joins
            conn = g._halfedges(all_edges)
            for edges, blocked in g._route(all_edges, np.zeros_like(layer)):
                if blocked or len(edges) > 60:
                    continue
                # Oblique strokes share a few skeleton pixels. The router
                # associates opposite arms but omits that short fragment
                # from both lists. Preserve those pixels in each walk.
                loose = {
                    key
                    for key, arms in g._halfedges(edges).items()
                    if len(arms) == 1 and len(conn[key]) == 3
                }
                if len(loose) >= 2:
                    center = set()
                    for node in loose:
                        for i, side in conn[node]:
                            e = all_edges[i]
                            if (
                                len(e.points) <= 30
                                and e.ends[1 - side] in loose
                                and id(e) not in added
                            ):
                                center.add(i)
                    present = {id(e) for e in edges}
                    edges = edges + [
                        all_edges[i]
                        for i in sorted(center)
                        if id(all_edges[i]) not in present
                    ]
                ends = list(terminals(edges, boxes, rounds, level, True))
                if not 2 <= len(ends) <= 12:
                    continue
                missing = [e.points for e in edges if id(e) in added]
                yield field, cut, edges, ends, missing


def candidates(rgb, boxes, mode="generic", red=False, margin=6, variants=None):
    rounds = straight.silhouette(rgb, boxes)
    for field, cut, edges, ends, missing in extract(
        rgb, boxes, rounds, red, margin, variants
    ):
        for a, b in mesh.pairs(ends, boxes, mode):
            route = mesh.trace(edges, a["node"], b["node"])
            if not 30 <= len(route) < 3300:
                continue
            i, j = a["k"], b["k"]
            if i == j or a["gap"] + b["gap"] > max(37, 2 * margin + 13):
                continue
            poly = mesh.simplify(route)
            if not 2 <= len(poly) <= 35:
                continue
            length = sum(dist(p, q) for p, q in zip(poly, poly[1:]))
            if length < 39 or length > 4.3 * dist(route[0], route[-1]):
                continue
            direction = [
                g.unit(x, y) for x, y in zip(poly, poly[1:]) if dist(x, y) >= 7
            ]
            if any(g.dot(u, v) < -0.56 for u, v in zip(direction, direction[1:])):
                continue
            if (
                len(ends) == 2
                and g.dot(a["d"], b["d"]) > 0.66
                and length > 1.36 * dist(route[0], route[-1])
            ):
                # A U may legitimately connect two contacts on the same
                # face. Require two sustained outward arms and a long
                # transverse segment, keeping local hooks excluded.
                if len(direction) < 3 or length < 132:
                    continue
                if max(
                    abs(g.dot(d, a["d"])) < 0.33 and dist(p, q) > 48
                    for p, q, d in (
                        (p, q, g.unit(p, q)) for p, q in zip(poly, poly[1:])
                    )
                ):
                    pass
                else:
                    continue
            joins = resembles(route, missing)
            if sum(dist(p, q) for p, q in joins) > 0.18 * length:
                continue
            yield dict(
                i=i,
                j=j,
                path=poly,
                rate=round(0.97 - (a["gap"] + b["gap"]) / 260 - 0.023 * len(joins), 3),
                method="continuity",
                field=field,
                level=cut,
                ends=len(ends),
                margin=margin,
                spacing=[a["gap"], b["gap"]],
                under=joins,
            )
