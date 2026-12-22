"""Display only the branch between two nominated ends of a measured component."""

from collections import defaultdict
from heapq import heappop, heappush
from math import ceil, dist

import cv2
import numpy as np


def route(row):
    """Walk measured strokes. Only terminals can change strokes at crossings."""
    edges = row.get("path", [])
    if not edges or not row.get("ends"):
        return []
    coords = []
    links = defaultdict(list)
    tips = []
    bycell = defaultdict(list)

    def add(p):
        k = len(coords)
        coords.append(p)
        bycell[int(p[0] // 5), int(p[1] // 5)].append(k)
        return k

    def join(i, j):
        if i == j:
            return
        d = dist(coords[i], coords[j])
        links[i].append((j, d))
        links[j].append((i, d))

    for edge in edges:
        if len(edge) < 2:
            continue
        p = edge[0]
        first = last = add(p)
        for q in edge[1:]:
            n = max(1, ceil(dist(p, q) / 1.7))
            for h in range(1, n + 1):
                j = add((p[0] + h * (q[0] - p[0]) / n, p[1] + h * (q[1] - p[1]) / n))
                join(last, j)
                last = j
            p = q
        tips.extend([(first, first, last), (last, first, last)])
    if not coords:
        return []
    for k, a, b in tips:
        u, v = coords[k]
        for x in range(int(u // 5) - 1, int(u // 5) + 2):
            for y in range(int(v // 5) - 1, int(v // 5) + 2):
                for j in bycell[x, y]:
                    if a <= j <= b:
                        continue
                    if dist(coords[k], coords[j]) < 4.5:
                        join(k, j)
    start, finish = [
        min(range(len(coords)), key=lambda k: dist(coords[k], point))
        for point in row["ends"]
    ]
    if start == finish:
        return []
    queue = [(0, start, -1)]
    seen = {}
    while queue:
        d, k, parent = heappop(queue)
        if k in seen:
            continue
        seen[k] = parent
        if k == finish:
            path = []
            while k != -1:
                path.append(coords[k])
                k = seen[k]
            points = np.array(path[::-1], np.float32)
            return (
                np.rint(cv2.approxPolyDP(points, 0.6, False))
                .astype(int)
                .reshape(-1, 2)
                .tolist()
            )
        for j, w in links[k]:
            if j not in seen:
                heappush(queue, (d + w, j, k))
    return []


def walkable(row):
    """Both contact points must be on one walk through measured strokes.

    Arrow tips can protrude from a thinned centerline. Bound this tolerance
    at the same scale used to resolve the two ends of an arrowhead.
    """
    ends = row.get("ends", [])
    if len(ends) != 2:
        return False
    path = route(row)
    return bool(
        len(path) >= 2
        and dist(ends[0], path[0]) <= 24
        and dist(ends[1], path[-1]) <= 24
    )


def display(row):
    """Measure which part of the selected walk is obscured.

    Keep the highlight on the selected branch even when an unrelated branch
    in the same component carries a note. An open trace never becomes a link.
    """
    opened = row.get("open_trace") if row.get("b") is None else None
    if row.get("b") is None and not opened:
        return dict(route=[], parts=[])
    walk = route(opened or row)
    parts = []
    if not walk:
        return dict(route=[], parts=[])
    zones = [b["box"] for b in row.get("bridges", [])]
    if row.get("interval"):
        (x, y), (u, v) = row["interval"]
        zones.append([min(x, u), min(y, v), max(x, u), max(y, v)])
    if opened or not zones:
        parts = [dict(pts=walk, kind="open" if opened else "trace")]
    else:
        # Split into visible portions and the ranges that need an inference.
        def add_segment(a, b, kind):
            if parts and parts[-1]["kind"] == kind:
                pts = parts[-1]["pts"]
                pts.append(b)
                return
            parts.append(dict(pts=[a, b], kind=kind))

        for a, b in zip(walk, walk[1:]):
            points = np.linspace(a, b, max(2, round(dist(a, b) / 2) + 1))
            mid = (points[1:] + points[:-1]) / 2
            mask = np.zeros(len(mid), bool)
            for x, y, u, v in zones:
                mask |= (
                    (mid[:, 0] >= x - 4)
                    & (mid[:, 0] <= u + 4)
                    & (mid[:, 1] >= y - 4)
                    & (mid[:, 1] <= v + 4)
                )
            boundaries = np.r_[0, np.nonzero(mask[1:] != mask[:-1])[0] + 1, len(mid)]
            for j, k in zip(boundaries, boundaries[1:]):
                add_segment(
                    np.rint(points[j]).astype(int).tolist(),
                    np.rint(points[k]).astype(int).tolist(),
                    "inferred" if mask[j] else "trace",
                )
    return dict(route=walk, parts=parts)
