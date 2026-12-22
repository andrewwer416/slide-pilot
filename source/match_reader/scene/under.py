"""Local stroke continuity behind an independently visible crossing.

A detached segment may be part of the same trace. Joining it requires both
tangents and the same ink, a narrow aperture, a clear independent stroke on
top at the interruption and no plausible alternative partner. Never draw
over a gap using proximity alone. The inferred span is reported separately.
"""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from match_reader import geometry as g

from . import mesh, straight


def relief(rgb):
    """Capture thin light ink on a dark wash as well as dark ink on paper."""
    kernel = np.ones((21, 21), np.uint8)
    bottom = np.zeros(rgb.shape[:2], np.uint8)
    top = np.zeros_like(bottom)
    for plate in cv2.split(rgb):
        cv2.max(bottom, cv2.morphologyEx(plate, cv2.MORPH_BLACKHAT, kernel), dst=bottom)
        cv2.max(top, cv2.morphologyEx(plate, cv2.MORPH_TOPHAT, kernel), dst=top)
    return bottom, top


def fragments(mask):
    n, image, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 16000:
        return []
    width, height, area = stats[:, 2:].T
    scale = np.maximum(width, height)
    keep = (
        (scale >= 15)
        & (area >= 20)
        & (area < 57000)
        & (area < scale * 26)
        & ((np.minimum(width, height) < 44) | (area < 0.34 * width * height))
    )
    keep[0] = False
    if np.sum(keep) > 920 or np.sum(area[keep]) > 174000:
        return []
    # Skeleton coordinates are unique across the whole page, including
    # disconnected components needed to test an apparent gap.
    m = keep[image].astype(np.uint8)
    m[:2] = m[-2:] = m[:, :2] = m[:, -2:] = 0
    skeleton = g.thin(m)
    if cv2.countNonZero(skeleton) > 46000:
        return []
    seg = g._segments(skeleton)
    if len(seg) > 4300:
        return []
    degree = g._halfedges(seg)
    result = []
    for e in seg:
        leaf = min(len(degree[x]) for x in e.ends) == 1
        if leaf and len(e.points) < 13:
            continue
        result.append(e)
    return result


def tips(segments, rgb, mask, prohibited):
    conn = g._halfedges(segments)
    radius = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    for key, arms in conn.items():
        if len(arms) != 1:
            continue
        i, side = arms[0]
        segment = segments[i]
        ps = segment.at(side)
        x, y = point = ps[0]
        if len(ps) < 12 or prohibited[y, x]:
            continue
        xy = np.array(ps[2:21])
        ink = np.median(rgb[xy[:, 1], xy[:, 0]], axis=0)
        w = 2 * np.median(radius[xy[:, 1], xy[:, 0]])
        if w > 16:
            continue
        yield (key, i, point, g.ray(ps, 19), ink, float(w))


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
    return bool(
        np.any(
            (support.sum(axis=1) >= 25)
            & (support[:, :7].sum(axis=1) >= 5)
            & (support[:, -7:].sum(axis=1) >= 5)
        )
    )


def follows(points, tip, span):
    path = points if points[0] == tip else points[::-1]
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
            if g.dot(a, b) > -0.951 or g.dot(axis, a) > -0.91 or g.dot(axis, b) < 0.91:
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


def aligned(seg, rgb, mask, barrier):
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


def remnant(segments, joins, rgb, mask, barrier, boxes, rounds):
    """A line can pass behind a crossing just before its terminal.

    A remnant shorter than the skeleton noise filter can still be tested
    directly in the source field. Require a narrow, uninterrupted shaft
    of the same ink pointing at an isolated site and a transverse witness.
    """
    if len(segments) > 500:
        return
    used = {key for e in joins for key in e.ends}
    candidates = list(tips(segments, rgb, mask, barrier))
    if len(candidates) > 260:
        return
    for j, (key, i, p, d, ink, w) in enumerate(candidates):
        if key in used or len(segments[i].points) < 24:
            continue
        slots = list(mesh.near(p, boxes, rounds))
        # The distance to an actual endpoint can be slightly greater
        # than the ordinary contact radius. Probe the original shaft.
        edge = segments[i]
        short = g.ray(edge.at(int(edge.ends[1] == key)), 11)
        if g.dot(d, short) < 0.93:
            d = short
        direction = -np.array(d)
        xy = np.rint(np.array(p) + np.arange(49)[:, None] * direction).astype(int)
        x, y = xy.T
        if min(x) < 0 or min(y) < 0 or max(x) >= mask.shape[1] or max(y) >= len(mask):
            continue
        probe = mask[y, x]
        bends = np.flatnonzero(probe[1:] != probe[:-1]) + 1
        if len(bends) < 5 or not probe[0]:
            continue
        stop, first, last, start, end = map(int, bends[:5])
        if not (
            stop < 10
            and 1 <= last - first < 13
            and start >= 9
            and 7 <= end - start <= 19
        ):
            continue

        def point(n):
            return tuple(map(int, xy[n]))

        at = point(end - 1)
        choices = sorted(mesh.near(at, boxes, rounds))
        if not choices or choices[0][0] > 10 or len(choices) > 1 and choices[1][0] < 16:
            continue
        if any(k != choices[0][1] for gap, k in slots):
            continue
        if any(o != key and dist(at, z) < 9 for o, _, z, *_ in candidates):
            continue
        color = np.median(rgb[y[start:end], x[start:end]], axis=0)
        if np.max(abs(ink - color)) > 42:
            continue
        # Nearby lettering or a filled area is not a continuation.
        across = np.array([-d[1], d[0]]) * max(4, w)
        flanks = np.rint(
            xy[None, start:end] + np.array([across, -across])[:, None]
        ).astype(int)
        u, v = flanks.transpose(2, 0, 1)
        if (
            u.min() < 0
            or v.min() < 0
            or u.max() >= mask.shape[1]
            or v.max() >= len(mask)
        ):
            continue
        if np.mean(mask[v, u]) > 0.34:
            continue
        if not crossmask(mask, p, point(start), w):
            continue
        a = -2 * j - 1
        b = a - 1
        yield (
            g.Edge((key, a), [p, point(start)]),
            g.Edge((a, b), [point(n) for n in range(start, end)]),
        )


def extract(rgb, boxes, rounds, red, margin=6):
    mask = mesh.mark(rgb.shape, boxes, rounds, margin)
    border = mesh.mark(rgb.shape, boxes, rounds, 11)
    if red:
        fields = [
            ("red", cv2.subtract(rgb[:, :, 0], cv2.max(rgb[:, :, 1], rgb[:, :, 2])))
        ]
    else:
        fields = list(zip(["dark", "light"], relief(rgb)))
    for field, level in fields:
        for cut in (56, 113):
            if int(level.max()) < cut:
                continue
            layer = (level >= cut).astype("uint8")
            layer[mask == 1] = 0
            # Keep small interruptions to distinguish a crossing from a joint.
            segments = fragments(layer)
            if not segments:
                continue
            joins = list(aligned(segments, rgb, layer, border))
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
                ends = list(mesh.terminals(edges, boxes, rounds, True))
                if not 2 <= len(ends) <= 12:
                    continue
                missing = [e.points for e in edges if id(e) in added]
                yield field, cut, edges, ends, missing


def resembles(steps, missing):
    if not missing:
        return []
    selected = []
    part = set(steps)
    for a, b in missing:
        if a not in part or b not in part:
            continue
        selected.append([a, b])
    return selected


def candidates(rgb, boxes, mode="generic", red=False, margin=6):
    rounds = straight.silhouette(rgb, boxes)
    for field, cut, edges, ends, missing in extract(rgb, boxes, rounds, red, margin):
        for a, b in mesh.pairs(ends, boxes, mode):
            route = mesh.trace(edges, a["node"], b["node"])
            if not 30 <= len(route) < 3300:
                continue
            i, j = a["k"], b["k"]
            if i == j or a["gap"] + b["gap"] > max(35, 2 * margin + 13):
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


def select(rgb, boxes, mode="generic", red=False):
    options = list(candidates(rgb, boxes, mode, red))
    options = [e for e in options if not contradicted(e, options)]
    measured = mesh.combine([], options)
    reliable = [e for e in measured if not cut_short(e, measured)]
    return separate(rgb, boxes, mode, red, reliable)


def separate(rgb, boxes, mode, red, paths):
    """Test a reversal beside another object. A shared terminal dot can
    make two contacts look like a path that doubles back from the dot.
    Require independent support for both arms, at both contrast levels."""
    if mode != "generic" or not paths:
        return paths
    rounds = straight.silhouette(rgb, boxes)
    wider = None
    out = []
    for e in paths:
        want = []
        points = e["path"]
        for n, p in enumerate(points[1:-1], 1):
            if e["ends"] > 2 or min(dist(points[0], p), dist(points[-1], p)) < 45:
                continue
            if g.dot(g.unit(points[0], p), g.unit(p, points[-1])) > -0.25:
                continue
            near = sorted(mesh.near(p, boxes, rounds))
            if not near or near[0][0] > 10 or len(near) > 1 and near[1][0] < 19:
                continue
            k = near[0][1]
            if k in (e["i"], e["j"]):
                continue
            if wider is None:
                wider = list(candidates(rgb, boxes, mode, red, margin=10))
            arms = []
            for subject, side in ((e["i"], 0), (e["j"], -1)):
                choose = []
                for z in wider:
                    if z["field"] != e["field"] or z["ends"] > 2:
                        continue
                    if {z["i"], z["j"]} != {subject, k}:
                        continue
                    outer, inner = z["path"][:: 1 if z["i"] == subject else -1][
                        0 :: len(z["path"]) - 1
                    ]
                    if dist(outer, points[side]) > 15 or dist(inner, p) > 22:
                        continue
                    choose.append(z)
                if len({a["level"] for a in choose}) == 2:
                    arms.append(max(choose, key=lambda a: a["rate"]))
            if len(arms) == 2:
                want = arms
                break
        out.extend(want or [e])
    return mesh.combine([], out)


def contradicted(e, paths):
    if e["ends"] <= 2:
        return False
    for k, a in (("i", 0), ("j", -1)):
        # A crossing interrupting this shaft cannot act as a bus.
        for q in paths:
            if q["ends"] != 2 or q["field"] != e["field"] or not q["under"]:
                continue
            if q["level"] == e["level"] or e[k] not in (q["i"], q["j"]):
                continue
            if {q["i"], q["j"]} == {e["i"], e["j"]}:
                continue
            end = q["path"][0 if q["i"] == e[k] else -1]
            if dist(end, e["path"][a]) > 7:
                continue
            if any(
                min(dist(p, u), dist(p, v)) < 15
                for p in e["path"][1:-1]
                for u, v in q["under"]
            ):
                return True
    return False


def cut_short(e, paths):
    if len(paths) < 2 or e.get("ends", 2) > 2:
        return False
    for k in ("i", "j"):
        p = e["path"] if k == "i" else e["path"][::-1]
        if dist(p[0], p[-1]) < 27:
            continue
        for q in paths:
            if q is e or e[k] not in (q["i"], q["j"]):
                continue
            if {q["i"], q["j"]} == {e["i"], e["j"]}:
                continue
            other = q["path"] if q["i"] == e[k] else q["path"][::-1]
            if dist(other[0], p[0]) > 6:
                continue
            if not q.get("under"):
                continue
            # One threshold detected a crossing gap and continued along
            # the line. A shorter version of the same route which ends
            # at the gap cannot also supply a new terminal.
            for a, b in q["under"]:
                if (
                    min(dist(p[-1], b), dist(p[-1], a)) < 6
                    and dist(other[-1], p[-1]) > 29
                ):
                    return True
    return False
