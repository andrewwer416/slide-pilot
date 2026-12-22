"""Resolve small groups of forks at crossings in a thinned raster.

At shallow angles two independent lines may share several dozen pixels.
Treat the whole local overlap as a single matching problem. Compare the
tangents *outside* it, the transverse offset and the colors of the arms.
Reuse measured centerline pixels through the overlap.
"""

import heapq
from collections import defaultdict
from functools import lru_cache
from math import dist

import numpy as np

from .geometry import Edge, _halfedges, _pairing, dot, maximum, ray, unit


def _arm(edge, end, rgb):
    pts = edge.at(end)
    n = len(pts)
    a = min(n // 4, 9)
    b = min(n - 1, a + 36)
    origin = pts[a]
    d = unit(origin, pts[b])
    if rgb is None:
        color = None
    else:
        x, y = np.array(pts[a : b + 1 : 2]).T
        color = np.median(rgb[y, x], axis=0)
    return origin, d, color, b - a


def _match(arms):
    @lru_cache(None)
    def cost(i, j):
        a, u, c, n = arms[i]
        b, v, e, m = arms[j]
        x, y = b[0] - a[0], b[1] - a[1]
        length = dist(a, b)
        deviation = max(0, 1 + dot(u, v))
        miss = 0.5 * (abs(u[0] * y - u[1] * x) + abs(v[0] * y - v[1] * x))
        # Adjacent forks can belong to different intersections. Parallel
        # but offset arms cannot justify a connection just by angle.
        lateral = max(0, miss - 2.8) / max(9, length * 0.51)
        mismatch = 0 if c is None else min(1.0, float(np.max(np.abs(c - e))) / 132.0)
        angular = deviation * (1.4 if min(n, m) >= 8 else 0.57)
        value = angular + min(lateral, 1.4) ** 2 * 0.31 + mismatch**2 * 0.44
        # Intersect the incoming rays. A single right-angle elbow inside a
        # crossing is much more likely than two false, moderately bent paths.
        if len(arms) >= 6 and abs(dot(u, v)) < 0.16 and min(n, m) >= 9:
            du, dv = -dot((x, y), u), dot((x, y), v)
            if min(du, dv) > 3 and max(du, dv) < 115:
                value = min(value, 0.72 + abs(dot(u, v)) * 0.65 + mismatch**2 * 0.72)
        return value

    @lru_cache(None)
    def best(todo):
        if not todo:
            return 0, ()
        a = todo[0]
        result = []
        for b in todo[1:]:
            z, p = best(tuple(k for k in todo[1:] if k != b))
            result.append((z + cost(a, b), ((a, b),) + p))
        return min(result)

    score, pairs = best(tuple(range(len(arms))))
    return score, pairs, sorted(cost(i, j) for i, j in pairs)


def _internal_path(i, j, adj, edges):
    """Shortest chain between two vertices, constrained to original graph pixels."""
    q = [(0, i, ())]
    visited = set()
    while q:
        cost, p, seq = heapq.heappop(q)
        if p == j:
            return [pt for idx, end in seq for pt in edges[idx].at(end)]
        if p in visited:
            continue
        visited.add(p)
        for idx, end in adj[p]:
            nxt = edges[idx].ends[1 - end]
            if nxt not in visited:
                heapq.heappush(
                    q, (cost + len(edges[idx].points), nxt, seq + ((idx, end),))
                )
    return None


def resolve(edges, joints, rgb=None, span=76):
    conn = _halfedges(edges)
    nodes = {v for v, arms in conn.items() if len(arms) > 2}
    confidence = {}
    for v in nodes:
        i, j = conn[v][0]
        confidence[v] = maximum(joints, edges[i].at(j)[0], 7)
    # First isolate well defined individual crossings. A chain of adjacent,
    # ordinary X junctions should not collapse into a single intersection.
    local = set()
    for v in nodes:
        if confidence[v] > 135:
            continue
        if len(conn[v]) == 4 and _pairing(edges, conn[v])[0] < 0.15:
            local.add(v)
    simple = []
    for idx, e in enumerate(edges):
        a, b = e.ends
        if len(e.points) > span or len(conn[a]) != 3 or len(conn[b]) != 3:
            continue
        if max(confidence[a], confidence[b]) >= 100:
            continue
        arms = [p for p in conn[a] + conn[b] if p[0] != idx]

        def aligned(end, pair):
            axis = ray(e.at(end), 24)
            return max(dot(axis, ray(edges[j].at(k), 24)) for j, k in pair)

        direction = max(aligned(0, arms[:2]), aligned(1, arms[2:]))
        loss, matching = _pairing(edges, arms)
        if min(len(edges[i].points) for i, end in arms) < 29:
            continue
        if len(e.points) <= 11 and loss < 0.20 or direction < -0.35 and loss < 0.24:
            simple.append((loss + 0.04 * direction, a, b))
    prepaired = []
    for _, a, b in sorted(simple):
        if a in local or b in local:
            continue
        local.update([a, b])
        prepaired.append((a, b))
    # Group short fork-to-fork runs. A strong round dot stays separate.
    parent = {v: v for v in nodes}
    size = {v: 1 for v in nodes}

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in prepaired:
        parent[a] = b
        size[b] += size[a]
    for idx in sorted(range(len(edges)), key=lambda k: len(edges[k].points)):
        edge = edges[idx]
        a, b = edge.ends
        if len(edge.points) > span:
            break
        if a not in nodes or b not in nodes or a in local or b in local:
            continue
        if max(confidence[a], confidence[b]) >= 145 and len(edge.points) > 18:
            continue
        i, j = root(a), root(b)
        if i == j or size[i] + size[j] > 16:
            continue
        parent[i] = j
        size[j] += size[i]
    groups = defaultdict(list)
    for v in sorted(nodes):
        groups[root(v)].append(v)
    remove = set()
    more = []
    replacement = {}
    fresh = -1
    for center, nodes in groups.items():
        if len(nodes) < 2:
            continue
        if len(nodes) == 2 and max(confidence[v] for v in nodes) > 160:
            continue
        external = []
        adj = defaultdict(list)
        internal = set()
        for v in nodes:
            for i, j in conn[v]:
                if edges[i].ends[1 - j] in nodes:
                    adj[v].append((i, j))
                    internal.add(i)
                else:
                    external.append((i, j))
        if len(external) not in (4, 6, 8, 10):
            continue
        arms = [_arm(edges[i], j, rgb) for i, j in external]
        score, pairs, costs = _match(arms)
        if costs[-2] > 0.26 or costs[-1] > (0.57 if len(nodes) < 4 else 1.83):
            continue
        if score > max(0.66, len(pairs) * 0.25) and costs[-2] > 0.09:
            continue
        # A connecting arc is reused by each pair that traverses it.
        remove.update(internal)
        for a, b in pairs:
            i, j = external[a]
            k, end_index = external[b]
            v0 = edges[i].ends[j]
            v1 = edges[k].ends[end_index]
            points = _internal_path(v0, v1, adj, edges)
            if points:
                replacement[i, j] = fresh
                replacement[k, end_index] = fresh - 1
                more.append(Edge((fresh, fresh - 1), points))
                fresh -= 2
            else:
                replacement[i, j] = replacement[k, end_index] = fresh
                fresh -= 1
    return [
        Edge(
            tuple(replacement.get((i, j), v) for j, v in enumerate(edge.ends)),
            edge.points,
        )
        for i, edge in enumerate(edges)
        if i not in remove
    ] + more
