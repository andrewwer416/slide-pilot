"""Trace individual lines into a crowded receiver."""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import curved, flow, frame_paths, round_nodes, sites
from . import geometry as geo
from .inventory import token
from .labels import dimension


def network(rgb, frames, radius):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = ((gray < 192) & (np.ptp(rgb, axis=2) < 70)).astype(np.uint8)
    active = curved.outside(ink, frames, 5)
    if not 0.0004 < active.mean() < 0.08:
        return
    n, ids, stats, _ = cv2.connectedComponentsWithStats(active)
    if n > 8700:
        return
    mask = (stats[:, 4] > 40) & (stats[:, 2:4].max(axis=1) > 18)
    mask[0] = False
    if mask.sum() > 430:
        return
    seed = geo.thin(mask[ids].astype(np.uint8))
    skeleton = curved.outside(seed, frames, radius)
    edges = geo._segments(skeleton)
    if not 3 < len(edges) < 2300:
        return
    return active, edges


def site(frames, ink, line, radius):
    """Attach a cut at the reading perimeter to its own visible tip."""
    start = line[0]
    unit = np.array(geo.ray(line, 22))
    if not unit.any():
        return
    x, y = start
    w = radius + 7
    x0, y0 = max(0, x - w), max(0, y - w)
    roi = ink[y0 : y + w + 1, x0 : x + w + 1]
    p = x - x0, y - y0
    if not roi[p[1], p[0]]:
        return
    candidates = []
    for i, f in enumerate(frames):
        delta = -cv2.pointPolygonTest(f.hull, tuple(map(float, start)), True)
        if not radius - 2 <= delta <= radius + 3:
            continue
        if not f.has(np.array(start) - unit * (delta + 9), 4):
            continue
        canvas = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(canvas, f.hull - (x0, y0), 1)
        d = cv2.distanceTransform(1 - canvas, cv2.DIST_L2, 5)
        _, parts = cv2.connectedComponents(roi)
        ys, xs = np.where((parts == parts[p[1], p[0]]) & (d < 8))
        if not len(xs):
            continue
        pos = np.column_stack((xs, ys))
        dist_ = np.linalg.norm(pos - (p - unit * (delta - 5)), axis=1) + d[ys, xs]
        tip = pos[dist_.argmin()]
        if dist_.min() > radius * 0.73 + 7:
            continue
        walk = flow.walk(roi, p, tuple(map(int, tip)))
        if not walk:
            continue
        extension = [(a + x0, b + y0) for a, b in walk]
        guide = extension[::-1] + line[1:57]
        head = frame_paths.flared(ink, guide)
        candidates.append((i, extension, head))
    return candidates[0] if len(candidates) == 1 else None


def survey(edges, frames, ink, radius):
    neighbors = geo._halfedges(edges)
    sites_ = {}
    count = 0
    for j, e in enumerate(edges):
        if len(e.points) < 8:
            continue
        for direction, node in enumerate(e.ends):
            if len(neighbors[node]) != 1:
                continue
            count += 1
            if count > 900:
                return neighbors, {}
            s = site(frames, ink, e.at(direction), radius)
            if s:
                sites_[(j, direction)] = s
    return neighbors, sites_


def reverse(arm):
    return arm[0], 1 - arm[1]


def ahead(arms, edges, contacts, org, start, reach, taken):
    """Inspect the far side of nearby forks before choosing a turn."""
    pending = [(start, [org], [], frozenset(taken))]
    budget = 164
    while pending:
        budget -= 1
        if budget < 0:
            return
        arm, path, parts, used = pending.pop()
        j, d = arm
        if j in used or len(used) > 48:
            continue
        extension = edges[j].at(d)
        done = reverse(arm) in contacts
        stop = next((i for i, p in enumerate(extension) if dist(org, p) >= reach), None)
        if stop is not None or done:
            points = path + extension[: stop + 1 if stop is not None else None]
            if dist(points[-1], org) > 0.45 * reach:
                yield points, parts + [arm]
            continue
        if len(path) + len(extension) > reach * 1.62:
            continue
        node = edges[j].ends[1 - d]
        for other in arms[node]:
            if other[0] != j:
                pending.append((other, path + extension, parts + [arm], used | {j}))


def follow(edges, arms, contacts, start, reach=37):
    path = contacts[start][1][::-1]
    taken = []
    bends = []
    route = [start]
    while len(taken) < 64:
        for current in route:
            j, d = current
            if j in taken:
                return
            taken.append(j)
            part = edges[j].at(d)
            if dist(path[-1], part[0]) > 4:
                return
            path.extend(part[1:] if path[-1] == part[0] else part)
        end = reverse(current)
        if end in contacts:
            path.extend(contacts[end][1][1:])
            return end, path, taken, bends
        node = edges[j].ends[1 - d]
        past = geo.ray(path[::-1], reach * 0.92)
        options = {}
        for other in arms[node]:
            if other[0] in taken:
                continue
            for chord, branch in ahead(
                arms, edges, contacts, path[-1], other, reach, taken
            ):
                departure = geo.unit(chord[0], chord[-1])
                incoming = geo.ray(chord[::-1], reach * 0.57)
                stretch = sum(dist(p, q) for p, q in zip(chord, chord[1:])) / max(
                    1.0, dist(chord[0], chord[-1])
                )
                cost = (
                    0.75 * geo.dot(past, departure)
                    - 0.25 * geo.dot(past, incoming)
                    + 0.47 * max(0, stretch - 1.15)
                )
                if cost < options.get(branch[-1], (2, None))[0]:
                    options[branch[-1]] = (cost, branch)
        if not options:
            return
        candidates = sorted(options.values())
        cost, route = candidates[0]
        bends.append(
            (round(cost, 2), round(candidates[1][0], 2) if len(candidates) > 1 else 2.0)
        )
        if cost > -0.50:
            return
    return


def stable(edges, arms, contacts, start, scale):
    """Require the same inlet under different amounts of lookahead."""
    traces = []
    for factor in (0.23, 0.29, 0.34):
        candidate = follow(edges, arms, contacts, start, round(scale * factor))
        if not candidate:
            continue
        end, path, taken, turns = candidate
        i, p, first = contacts[start]
        j, q, last = contacts[end]
        if i == j or first == last:
            return
        if traces and (j != traces[0][1] or dist(q[-1], traces[0][2]) > 9):
            return
        if any(cost > -0.76 or competitor - cost < 0.035 for cost, competitor in turns):
            continue
        traces.append((end, j, q[-1], path, taken))
    if len(traces) >= 2:
        return traces[len(traces) // 2]


def walks(rgb, frames, radius, scale):
    info = network(rgb, frames, radius)
    if not info:
        return []
    ink, edges = info
    arms, contacts = survey(edges, frames, ink, radius)
    heads = [i for i, term in contacts.items() if term[2]]
    tails = [i for i, term in contacts.items() if not term[2]]
    if min(len(tails), len(heads)) < max(3, 0.48 * len(frames)) or len(contacts) > min(
        168, 7 * len(frames)
    ):
        return []
    # Each distinct arrowhead must also produce a walk in reverse.
    # Multiple incoming paths are allowed to share the final shaft.
    back = {h: stable(edges, arms, contacts, h, scale) for h in heads}
    forward = {t: stable(edges, arms, contacts, t, scale) for t in tails}
    links = []
    for t, trace in forward.items():
        if not trace:
            continue
        end, j, q, path, taken = trace
        opposite = back.get(end)
        if not opposite or not forward.get(opposite[0]):
            continue
        if forward[opposite[0]][0] != end:
            continue
        i, p, _ = contacts[t]
        if dist(p[-1], q) < 32 or len(path) > 4300:
            continue
        # A second incoming stroke needs its own long stem. This
        # prevents the branches of one open arrow being counted twice.
        if (
            opposite[0] != t
            and sum(len(edges[x].points) for x in taken if x not in opposite[4]) < scale
        ):
            continue
        pts = cv2.approxPolyDP(np.asarray(path, np.int32), 1.1, False).reshape(-1, 2)
        if len(pts) > 165 or len(pts) < 2:
            continue
        links.append(
            dict(
                a=i,
                b=j,
                path=[pts.tolist()],
                ends=[list(p[-1]), list(q)],
                native=False,
                reason="matched",
                stage="tangent walk",
                joints=[],
                sockets=[None, None],
                flares=[False, True],
                surfaces=[list(frames[k].box) for k in (i, j)],
                support=[
                    "continuous ink",
                    "tangent through junctions",
                    "reverse from arrowhead",
                ],
            )
        )
    return links


def corroborate(first, second):
    def agrees(a, b):
        return (
            a["a"] == b["a"]
            and a["b"] == b["b"]
            and max(dist(p, q) for p, q in zip(a["ends"], b["ends"])) <= 10
        )

    for row in first:
        if sum(agrees(row, v) for v in second) != 1:
            continue
        if sum(agrees(row, v) for v in first) != 1:
            continue
        yield row


def local_walks(rgb, circles, scale):
    """Separate dark ink from broad gray shading on a mixed-fill graph.

    Limit the search to the marked region. Two distinct reading radii
    must recover the same physical tips and the same direction. An
    opposing arrow can share its labels but has two other tips.
    """
    pad = round(scale * 0.7)
    x, y = (max(0, min(f.box[k] for f in circles) - pad) for k in (0, 1))
    u, v = (max(f.box[k] for f in circles) + pad for k in (2, 3))
    patch = rgb[y:v, x:u]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    contrast = (gray < 134) & (np.ptp(patch, axis=-1) < 66)
    local = np.full_like(rgb, 255)
    local[y:v, x:u][contrast] = 0
    runs = [
        walks(local, circles, round(r * scale), scale) for r in (0.26, 0.3, 0.18, 0.14)
    ]
    rows = []
    for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
        for row in corroborate(runs[a], runs[b]):
            if any(
                min(dist(p, q) for p, q in zip(old["ends"], row["ends"])) <= 12
                for old in rows
            ):
                continue
            rows.append(row)
    return rows, max(map(len, runs))


def resolve(rgb, frames, lines, loose, subjects):
    circles = round_nodes.family(frames, len(subjects))
    mixed = not circles
    if mixed:
        circles = round_nodes.mixed(rgb, frames, len(subjects))
    if not circles:
        return
    raw = {token(w): w for w in subjects if token(w)}
    if len(raw) != len(subjects):
        return
    scale = median(min(dimension(f.box)) for f in circles)
    if not 52 <= scale <= 183:
        return
    scale = min(scale, 144)
    if mixed:
        rows, tested = local_walks(rgb, circles, scale)
        incomplete = len(rows) < tested
    else:
        first = walks(rgb, circles, round(0.22 * scale), scale)
        if len(first) < 0.68 * len(circles):
            return
        second = walks(rgb, circles, round(0.25 * scale), scale)
        rows = list(corroborate(first, second))
        tested = max(len(first), len(second))
        incomplete = len(first) != len(rows) or len(second) != len(rows)
    if len(rows) < 0.68 * len(circles):
        return

    # This pass concerns genuinely curved strokes, not a set of short
    # straight links where tiny weights might be mistaken for terminals.
    def ratio(r):
        path = r["path"][0]
        return sum(dist(p, q) for p, q in zip(path, path[1:])) / max(
            1, dist(*r["ends"])
        )

    if sum(ratio(r) > 1.16 for r in rows) < 2:
        if not mixed or not any(
            (r["b"], r["a"]) in {(s["a"], s["b"]) for s in rows} for r in rows
        ):
            return
    if len({r[k] for r in rows for k in ("a", "b")}) < len(circles) * 0.77:
        return
    labels = round_nodes.bind(rgb, circles, lines + list(loose), raw)
    if not labels:
        return
    return sites.finalize(
        labels,
        rows,
        True,
        subjects,
        dict(
            convention="opposing arrows" if mixed else "arrows with shared tips",
            tested=max(tested, len(rows)),
            landmarks=len(circles),
        ),
        incomplete,
    )
