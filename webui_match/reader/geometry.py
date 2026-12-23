"""Extract unlabeled connector trees. No words or question text enter this step."""

from collections import defaultdict
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

# Directions clockwise from north, as (dx,dy).
DIR = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)


def _table():
    remove = np.zeros((2, 256), np.uint8)
    links = []
    for i in range(256):
        n = [(i >> j) & 1 for j in range(8)]
        links.append(
            [
                j
                for j, k in enumerate(n)
                if k and (j % 2 == 0 or not (n[(j - 1) % 8] or n[(j + 1) % 8]))
            ]
        )
        if 2 <= sum(n) <= 6 and sum(k and not n[j - 1] for j, k in enumerate(n)) == 1:
            N, E, S, W = n[::2]
            remove[0, i] = not (N * E * S or E * S * W)
            remove[1, i] = not (N * E * W or N * S * W)
    return 1 - remove, links


_KEEP, _LINKS = _table()


def _neighbors(m):
    return cv2.filter2D(m, -1, KERNEL, borderType=cv2.BORDER_CONSTANT)


def thin(binary):
    """Zhang-Suen thinning with a fixed work bound and a zero rim."""
    cur = binary.copy()
    for _ in range(25):
        before = cv2.countNonZero(cur)
        for keep in _KEEP:
            cur &= cv2.LUT(_neighbors(cur), keep)
        if before == cv2.countNonZero(cur):
            break
    return cur


def unit(a, b):
    d = dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d) if d else (0.0, 0.0)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def ray(points, radius=20):
    # Skip pixel-scale offsets at crossings. Look along the stroke's tangent.
    origin = points[0]
    near = next(
        (i for i, p in enumerate(points[1:], 1) if dist(p, origin) >= radius),
        len(points) - 1,
    )
    if near > 0:
        r = max(0, min(near // 3, 5))
        return unit(points[r], points[near])
    return (0.0, 0.0)


def maximum(im, p, r):
    x, y = map(round, p)
    v = im[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
    return int(v.max()) if v.size else 0


@dataclass
class Edge:
    ends: tuple
    points: list

    def at(self, i):
        return self.points[:: 1 if i == 0 else -1]

    def length(self):
        return sum(dist(a, b) for a, b in zip(self.points, self.points[1:]))


def _segments(skeleton):
    # Only count diagonal neighbours when they do not cut across an edge.
    w = skeleton.shape[1]
    offsets = [dx + dy * w for dx, dy in DIR]
    nb = [tuple(offsets[j] for j in ref) for ref in _LINKS]
    ys, xs = np.nonzero(skeleton)
    if len(xs) > 160000:
        return []
    graph = dict(
        zip(
            (ys * w + xs).tolist(),
            [nb[n] for n in _neighbors(skeleton)[ys, xs].tolist()],
        )
    )
    forks = {p for p, choices in graph.items() if len(choices) > 2}
    labels = {}
    for p in sorted(forks):
        if p in labels:
            continue
        stack = [p]
        while stack:
            q = stack.pop()
            if q not in labels:
                labels[q] = p
                stack.extend(
                    q + d for d in graph[q] if q + d in forks and q + d not in labels
                )
    edges = []
    for p, choices in graph.items():
        if len(choices) == 2:
            continue
        for d in choices:
            q = p + d
            if labels.get(p, p) == labels.get(q, q):
                continue
            path = [p, q]
            while len(graph[q]) == 2:
                a, b = graph[q]
                nxt = q + (a if q + a != path[-2] else b)
                path.append(nxt)
                q = nxt
            if p >= q:
                continue
            i, j = labels.get(p, p), labels.get(q, q)
            if i == j:
                continue
            edges.append(Edge((i, j), [(v % w, v // w) for v in path]))
    return edges


def _halfedges(edges):
    conn = defaultdict(list)
    for i, edge in enumerate(edges):
        for end, p in enumerate(edge.ends):
            conn[p].append((i, end))
    return conn


def _prune(edges, joints, tips):
    for _ in range(3):
        degree = _halfedges(edges)
        drop = set()
        for i, e in enumerate(edges):
            if len(e.points) >= 25:
                continue
            u, v = e.ends
            lo, hi = sorted([len(degree[u]), len(degree[v])])
            if lo != 1:
                continue
            lim = 10 if hi >= 3 else 19
            if len(e.points) < lim or (
                hi >= 3 and maximum(tips, e.points[len(e.points) // 2], 4) > 110
            ):
                drop.add(i)
        if not drop:
            break
        edges = [e for i, e in enumerate(edges) if i not in drop]
    return edges


def _pairing(edges, ends, radius=19):
    def cost(pair):
        a, b = pair
        return 1 + dot(*[ray(edges[i].at(end), radius) for i, end in (a, b)])

    def options():
        a, b, c, d = ends
        for pairs in [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]:
            loss = [cost(pair) for pair in pairs]
            yield max(loss) + sum(loss) * 0.2, pairs

    return min(options())


def _route(edges, joints, radius=19):
    """At an unmarked crossing, connect opposite tangents, never every arm."""
    conn = _halfedges(edges)
    code = {}
    for v, arms in conn.items():
        if len(arms) < 3:
            continue
        i, e = arms[0]
        p = edges[i].at(e)[0]
        code[v] = maximum(joints, p, 6)
    handled = set()
    components = list(range(len(edges)))

    def root(i):
        while components[i] != i:
            components[i] = components[components[i]]
            i = components[i]
        return i

    def link(a, b):
        components[root(a[0])] = root(b[0])

    def cross(arms, pairs):
        for a, b in pairs:
            link(a, b)
        handled.update(arms)

    # An oblique crossing can thin to two T junctions with a short shared run.
    for idx, e in sorted(enumerate(edges), key=lambda r: len(r[1].points)):
        a, b = e.ends
        if len(e.points) > 30:
            break
        if not (len(conn[a]) == len(conn[b]) == 3 and max(code[a], code[b]) < 88):
            continue
        if (idx, 0) in handled or (idx, 1) in handled:
            continue
        arms = [p for p in conn[a] + conn[b] if p[0] != idx]
        cost, pairs = _pairing(edges, arms, radius)
        if cost < 0.23 and (len(e.points) < 11 or cost < 0.08):
            cross(conn[a] + conn[b], pairs)
            link((idx, 0), pairs[0][0])
    invalid = set()
    for v, arms in conn.items():
        if len(arms) < 2 or any(a in handled for a in arms):
            continue
        if len(arms) >= 4 and code[v] < 88:
            if len(arms) == 4:
                cost, pairs = _pairing(edges, arms, radius)
                if cost < 0.60:
                    cross(arms, pairs)
                    continue
            invalid.update(i for i, end in arms)
            continue
        for a in arms[1:]:
            link(arms[0], a)
    groups = defaultdict(list)
    blocked = set(root(i) for i in invalid)
    for i, e in enumerate(edges):
        groups[root(i)].append(e)
    return [(edges, comp in blocked) for comp, edges in groups.items()]


def line_mask(layers, threshold=85, rim=4):
    wires, joints, cards, words, tips = layers
    # Keep only areas that have real interior. Thin borders can themselves look like strokes.
    body = cv2.morphologyEx(
        (cards > 147).astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(body, 8)
    # A small patch enclosed on two sides by a bend can resemble a corner of a card.
    # Require a substantial interior or type in the same connected region.
    area = stats[:, 4]
    text_area = np.bincount(labels[words > 128], minlength=count)
    real = (area >= 2400) | ((area > 750) & (text_area > 72))
    real[0] = False
    body = real[labels].astype(np.uint8)
    keep = cv2.dilate(body, np.ones((1 + rim * 2,) * 2, np.uint8))
    m = ((wires >= threshold) & ((keep == 0) | (tips > 110))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, idx, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    good = (np.maximum(stats[:, 2], stats[:, 3]) >= 19) & (stats[:, 4] >= 30)
    good[0] = False
    return good[idx].astype(np.uint8)


def ink_paths(
    layers,
    threshold=85,
    rim=4,
    rgb=None,
    refine=False,
    span=76,
    precomputed=None,
    stitch=False,
    crossing_radius=19,
):
    if precomputed is not None:
        mask = precomputed
    elif refine:
        from .mask import trace_mask

        mask = trace_mask(layers, rgb, threshold, rim)
    else:
        mask = line_mask(layers, threshold, rim)
    wires, joints, cards, words, tips = layers
    if mask.mean() > 0.16:
        return []
    # Small voids in a stroke can make thinning invent tiny parallel loops.
    _, holes, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    fill = stats[:, 4] < 120
    fill[0] = False
    mask |= fill[holes].astype(np.uint8)
    edges = _prune(_segments(thin(mask)), joints, tips)
    if len(edges) > 1500:
        return []
    if span:
        from .crossings import resolve

        edges = resolve(compress(edges), joints, rgb, span)
    out = []
    marks = []
    for k, channel in enumerate((joints, tips)):
        count, lab, stats, pts = cv2.connectedComponentsWithStats(
            (channel >= 110).astype(np.uint8)
        )
        for idx in range(1, count):
            if 20 <= stats[idx, 4] <= 2200:
                x, y = map(round, pts[idx])
                marks.append(((x, y), k))
    contacts = _halfedges(edges)
    for parts, invalid in _route(edges, joints, crossing_radius):
        conn = _halfedges(parts)
        length = sum(seg.length() for seg in parts)
        if length < 26:
            continue
        ends = []
        dots = []
        for v, arms in conn.items():
            i, e = arms[0]
            p = parts[i].at(e)
            if len(contacts[v]) == 1:
                ends.append(dict(xy=p[0], axis=ray(p, 21), tip=maximum(tips, p[0], 12)))
            if len(arms) >= 3 and maximum(joints, p[0], 7) > 95:
                dots.append(p[0])
        if not ends:
            continue
        for turn in cusps(parts, cards, tips):
            if all(dist(turn["xy"], t["xy"]) > 23 for t in ends):
                ends.append(turn)
        # A shared end can be a dot or a short arrow vanishing into a
        # card. It need not look like an endpoint after skeletonization.
        all_points = np.asarray([p for seg in parts for p in seg.points], np.int32)
        if len(marks) < 96:
            lo = all_points.min(axis=0)
            hi = all_points.max(axis=0)
            for p, kind in marks:
                if (
                    p[0] < lo[0] - 11
                    or p[1] < lo[1] - 11
                    or p[0] > hi[0] + 11
                    or p[1] > hi[1] + 11
                ):
                    continue
                if any(dist(e["xy"], p) < 22 for e in ends):
                    continue
                if np.min(np.sum((all_points - p) ** 2, axis=1)) > 11**2:
                    continue
                tip = maximum(tips, p, 20)
                if maximum(cards, p, 37) < 128:
                    continue
                target = next((q for q, t in marks if t == 1 and dist(p, q) < 25), None)
                if target is not None and target != p:
                    axis = unit(target, p)
                    p = target
                else:
                    x, y = p
                    r = 33
                    yy, xx = np.nonzero(
                        cards[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
                        > 180
                    )
                    if not len(yy):
                        continue
                    axis = unit(
                        (
                            float(xx.mean()) + max(0, x - r),
                            float(yy.mean()) + max(0, y - r),
                        ),
                        p,
                    )
                ends.append(dict(xy=p, axis=axis, tip=tip, interior=True))
        lines = [
            cv2.approxPolyDP(np.array(seg.points, np.int32), 1.0, False)
            .reshape(-1, 2)
            .tolist()
            for seg in parts
        ]
        if stitch:
            # At an oblique crossing the thinned centerline can run
            # together briefly. _route assigns that short segment to one
            # group to keep component lengths stable. Retain the identical
            # measured pixels in the other group's evidence too.
            loose = {
                v
                for v, arms in conn.items()
                if len(arms) == 1 and len(contacts[v]) == 3
            }
            if loose:
                for seg in edges:
                    if (
                        len(seg.points) > 30
                        or seg.ends[0] not in loose
                        or seg.ends[1] not in loose
                    ):
                        continue
                    if seg in parts:
                        continue
                    lines.append(
                        cv2.approxPolyDP(np.array(seg.points, np.int32), 1.0, False)
                        .reshape(-1, 2)
                        .tolist()
                    )
        out.append(
            dict(
                edges=lines,
                ends=ends,
                dots=dots,
                blocked=invalid,
                length=round(length, 1),
            )
        )
    return out


def compress(edges):
    """Rejoin straight-through degree-two runs left behind by spur pruning."""
    links = _halfedges(edges)
    used = set()
    out = []
    for k, arms in links.items():
        if len(arms) == 2:
            continue
        for i, e in arms:
            if i in used:
                continue
            points = []
            while i not in used:
                used.add(i)
                seg = edges[i]
                pts = seg.at(e)
                points.extend(pts[1:] if points and points[-1] == pts[0] else pts)
                v = seg.ends[1 - e]
                if len(links[v]) != 2:
                    break
                other = [p for p in links[v] if p[0] != i]
                if not other:
                    break
                i, e = other[0]
            if k != v:
                out.append(Edge((k, v), points))
    return out


def cusps(parts, cards, tips):
    """Detect two leads converging at the same spot on the side of a box.

    The skeleton can fold back on itself. Demand two long outgoing limbs
    pointing away from a substantial surface, and a turn sharper than an elbow.
    """
    for e in parts:
        if len(e.points) < 54:
            continue
        curve = cv2.approxPolyDP(np.array(e.points, np.int32), 3.0, False).reshape(
            -1, 2
        )
        for a, pt, b in zip(curve, curve[1:], curve[2:]):
            p = tuple(map(int, pt))
            if maximum(cards, p, 22) < 175:
                continue
            if min(dist(a, p), dist(b, p)) < 4:
                continue
            k = e.points.index(p)
            if min(k, len(e.points) - 1 - k) < 25:
                continue
            first, second = e.points[k - 24], e.points[k + 24]
            ua, ub = unit(p, first), unit(p, second)
            if dot(ua, ub) < 0.58:
                continue
            direction = unit((0, 0), (ua[0] + ub[0], ua[1] + ub[1]))
            inside = (p[0] - direction[0] * 24, p[1] - direction[1] * 24)
            if maximum(cards, inside, 6) < 180:
                continue
            yield dict(
                xy=p, axis=direction, tip=maximum(tips, p, 11), interior=True, cusp=True
            )
