"""Follow connectors after separating the interiors of closed drawing objects.

An ink component is a set of possible routes. It is not a group of mutually
connected labels. At a crossing, test the straight continuations separately.
At a merge, require incoming heads onto an already verified outgoing line.
"""

from collections import Counter, defaultdict
from itertools import combinations
from math import dist

import cv2
import numpy as np

from . import flow


def layers(rgb, frames):
    g = np.zeros(rgb.shape[:2], np.uint16)
    for i, f in enumerate(frames, 1):
        cv2.fillConvexPoly(g, f.hull, i)
    extent = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hi, lo = rgb.max(axis=2), rgb.min(axis=2)
    for kind, mask in (
        ("color", hi - lo > 63),
        ("tone", (gray < 182) & (hi - lo <= 63)),
    ):
        mask[extent > 0] = 0
        if mask.mean() > 0.24:
            continue
        yield kind, g, mask.astype(np.uint8)


def contacts(frames, g, ids, stats, *, density=17, limit=11000):
    result = defaultdict(list)
    for i, f in enumerate(frames):
        a, b, c, d = f.box
        pad = min(23, max(15, round(0.28 * min(c - a, d - b))))
        x, y = max(0, a - pad), max(0, b - pad)
        u, v = min(c + pad, g.shape[1]), min(d + pad, g.shape[0])
        local = ids[y:v, x:u]
        region = (g[y:v, x:u] == i + 1).astype(np.uint8)
        distance = cv2.distanceTransform(1 - region, cv2.DIST_L2, 5)
        candidates = np.unique(local[distance <= pad])
        if len(candidates) > 310:
            continue
        for k in candidates:
            if k == 0:
                continue
            _, _, w, h, size = stats[k].tolist()
            if not 18 <= max(w, h) <= 1570 or not 24 <= size <= min(
                limit, max(w, h) * density
            ):
                continue
            if min(c - a, d - b) > max(w, h) * 12:
                continue
            near = np.where(local == k, distance, 5000)
            low = near.min()
            yy, xx = np.nonzero(near <= low + 2)
            if len(xx) < 2:
                continue
            center = (np.median(xx), np.median(yy))
            closest = np.argmin(
                (xx - center[0]) ** 2
                + (yy - center[1]) ** 2
                + 0.5 * (near[yy, xx] - low) ** 2
            )
            tip = int(x + xx[closest]), int(y + yy[closest])
            result[int(k)].append((i, tip, float(low)))
    return result


def flared(m, line):
    """Test for growth on both sides of a possible head."""
    p = np.array(line[0])
    far = next((q for q in line[1:] if dist(q, p) >= 38), line[-1])
    unit = (far - p) / max(dist(far, p), 1)
    width = np.array([-unit[1], unit[0]])
    length = min(44, round(dist(p, line[-1]) * 0.64))
    if length < 10:
        return False
    samples = (
        p
        + unit * np.arange(length)[:, None, None]
        + width * np.arange(-10, 11)[None, :, None]
    )
    x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
    patch = m[y.clip(0, len(m) - 1), x.clip(0, m.shape[1] - 1)]
    patch[(x < 0) | (x >= m.shape[1]) | (y < 0) | (y >= m.shape[0])] = 0
    # Use both flanks, so a line that comes into a tee from only one side
    # does not count as an arrow on the trunk.
    w = patch.sum(axis=1)
    flank = np.minimum(patch[:, :10].sum(axis=1), patch[:, 11:].sum(axis=1))
    body = np.median(w[-6:])
    peak = w[: min(32, length - 4)]
    return bool(
        (flank[: len(peak)] >= 3).sum() >= 3
        and np.max(peak) >= max(7, body + 3)
        and np.mean(peak >= body + 2) > 0.10
    )


def direct(m, p, q):
    n = round(dist(p, q)) + 1
    xs, ys = np.rint(np.linspace(p, q, n)).astype(int).T
    present = 0
    for dx, dy in (
        (0, 0),
        (-1, 0),
        (0, 1),
        (1, 0),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ):
        present = (
            present
            | m[(ys + dy).clip(0, m.shape[0] - 1), (xs + dx).clip(0, m.shape[1] - 1)]
        )
    active = np.flatnonzero(present)
    return len(active) > max(1, 0.95 * n) and np.max(np.diff(active)) <= 4


def route(m, start, end, offset, frames=()):
    x, y = offset
    i, p, dp = start
    j, q, dq = end
    length = dist(p, q)
    if length < 17 or length < 1.02 * max(dp, dq):
        return
    a = p[0] - x, p[1] - y
    b = q[0] - x, q[1] - y
    coords = flow.walk(m, a, b)
    if not coords or len(coords) > 33:
        return
    head = (flared(m, coords), flared(m, coords[::-1]))
    for node, gap, flare, point, other in (
        (i, dp, head[0], p, q),
        (j, dq, head[1], q, p),
    ):
        if gap <= 16 or flare:
            continue
        if not frames or frames[node].shape != "illustration" or not any(head):
            return
        # A visible arrow in front of a picture can stop short of the
        # body. Require its direction to hit the actual picture boundary.
        projected = np.array(point) + np.subtract(point, other) * ((gap + 3) / length)
        if not frames[node].has(projected):
            return
    total = sum(dist(a, b) for a, b in zip(coords, coords[1:]))
    if total > 1.8 * length:
        return
    straight = direct(m, a, b)
    if not straight:
        turns = cv2.approxPolyDP(np.array(coords, np.int32), 4, False)
        if len(turns) > 7:
            return
    path = [[x + start_x, y + r] for start_x, r in coords]
    return dict(
        a=i,
        b=j,
        path=[path],
        ends=[list(p), list(q)],
        flares=list(head),
        straight=bool(straight),
        reason="matched",
        native=False,
        stage="outline contacts",
        support=["continuous ink", "two contacts"],
        joints=[],
        sockets=[None, None],
    )


def incoming(m, route, trunk, target, offset):
    line = route["path"][0]
    if route["a"] == target:
        line = line[::-1]
    p, q = np.asarray(trunk["ends"])
    unit = (q - p) / dist(p, q)
    normal = np.array([-unit[1], unit[0]])
    position = (np.array(line) - p) @ normal
    hits = np.flatnonzero(np.abs(position) < 4)
    if not len(hits) or hits[0] == 0:
        return False
    i = hits[0]
    joint = line[i]
    length = (joint - p) @ unit
    if not 10 < length < dist(p, q) - 10:
        return False
    before = next((pt for pt in reversed(line[:i]) if dist(pt, joint) > 15), None)
    if before is None:
        return False
    heading = np.subtract(joint, before) / dist(joint, before)
    if abs(heading @ normal) < 0.60:
        return False
    xy = (np.asarray(line[: i + 1][::-1]) - offset).tolist()
    if not flared(m, xy):
        return False
    # A line continuing across the spine is a crossing, not a merge.
    beyond = np.rint(xy[0] + np.arange(6, 16)[:, None] * heading).astype(int)
    for x, y in beyond:
        if 0 <= x < m.shape[1] and 0 <= y < m.shape[0] and m[y, x]:
            return False
    return True


def select(m, ports, rows, offset):
    if len(ports) == 2:
        return rows
    direct_rows = [v for v in rows if v["straight"]]
    degree = Counter(j for row in direct_rows for j in (row["a"], row["b"]))
    if not direct_rows:
        return []
    if len(direct_rows) > 1:
        # At an X only the two opposite continuations have a whole trace.
        # At a Y require separate straight branches and visible heads.
        if len(degree) != len(ports):
            return []
        if max(degree.values()) == 1:
            return direct_rows
        if sum(n > 1 for n in degree.values()) != 1:
            return []
        for r in direct_rows:
            outer = 0 if degree[r["a"]] == 1 else 1
            if not r["flares"][outer]:
                return []
        return direct_rows
    stem = direct_rows[0]
    if sum(stem["flares"]) != 1:
        return []
    target = stem["a"] if stem["flares"][0] else stem["b"]
    verified = [stem]
    for r in rows:
        if r is stem or target not in (r["a"], r["b"]):
            continue
        if incoming(m, r, stem, target, offset):
            r["support"].append("incoming arrow onto shared line")
            verified.append(r)
    return verified


def trace(rgb, frames):
    groups = []
    for layer, g, m in layers(rgb, frames):
        n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 5200:
            continue
        points = contacts(frames, g, ids, stats)
        if len(points) > 260:
            continue
        for k, ports in points.items():
            if not 2 <= len(ports) <= 6:
                continue
            x, y, w, h, size = stats[k].tolist()
            if w * h > 1200000:
                continue
            local = (ids[y : y + h, x : x + w] == k).astype(np.uint8)
            rows = []
            for start, end in combinations(ports, 2):
                row = route(local, start, end, (x, y), frames)
                if row:
                    row.update(
                        layer=layer,
                        surfaces=[list(frames[i].box) for i in (row["a"], row["b"])],
                    )
                    rows.append(row)
            if rows:
                groups.append((layer, ports, select(local, ports, rows, (x, y))))
    return groups
