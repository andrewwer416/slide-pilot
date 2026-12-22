"""Follow regularly spaced small marks. Locate both owners geometrically."""

from collections import defaultdict
from math import dist, hypot

import cv2
import numpy as np

from match_reader import geometry as g

from . import mesh


def relief(rgb):
    kernel = np.ones((17, 17), np.uint8)
    val = np.zeros(rgb.shape[:2], np.uint8)
    for plane in cv2.split(rgb):
        d = cv2.subtract(cv2.morphologyEx(plane, cv2.MORPH_CLOSE, kernel), plane)
        np.maximum(val, d, out=val)
    return val


def dots(score, low):
    _, labels, stats, c = cv2.connectedComponentsWithStats(
        (score >= low).astype(np.uint8), 8
    )
    w, h, area = stats[:, 2:].T
    take = (
        (area >= 2)
        & (area <= 278)
        & (w <= 22)
        & (h <= 22)
        & (area >= 0.35 * w * h)
        & (w <= h * 2.7)
        & (h <= w * 2.7)
    )
    if take.sum() > 1350:
        return None
    return c[take], area[take]


def levels(score):
    # Keep the strongest contour of each dot and weaker contours of faint
    # ones. Area estimates are rough in a fade, so use a robust range.
    layers = []
    for threshold in (16, 38, 82, 7):
        values = dots(score, threshold)
        if values is not None:
            layers.append(values)
            if threshold >= 16:
                yield threshold, values
    if len(layers) < 2 or sum(len(area) for centers, area in layers) > 2450:
        return
    merged = []
    s = []
    used = np.zeros_like(score)
    for centers, areas in layers:
        for (x, y), area in zip(centers, areas):
            px, py = round(x), round(y)
            if used[py, px]:
                continue
            merged.append([x, y])
            s.append(np.clip(area, 9, 124))
            cv2.circle(used, (px, py), max(4, round(0.55 * area**0.5)), 1, -1)
    if 5 <= len(merged) <= 1350:
        yield 0, (np.array(merged), np.array(s))


def sequences(centers, areas):
    # Index small marks by nearby cells, then predict the position of each next one.
    grid = defaultdict(list)
    radius = 29
    for j, (x, y) in enumerate(centers):
        grid[(int(x // radius), int(y // radius))].append(j)
    if any(len(v) > 27 for v in grid.values()):
        return
    near = []
    for j, (x, y) in enumerate(centers):
        nx = int(x // radius)
        ny = int(y // radius)
        n = []
        for a in range(nx - 1, nx + 2):
            for b in range(ny - 1, ny + 2):
                for i in grid.get((a, b), ()):
                    if i == j:
                        continue
                    length = dist((x, y), centers[i])
                    if not 4.8 < length <= radius:
                        continue
                    if (
                        not 0.19 * length
                        < max(areas[j], areas[i]) ** 0.5
                        < length * 0.81
                    ):
                        continue
                    if areas[j] > 0.25 * areas[i] and areas[i] > 0.25 * areas[j]:
                        n.append((i, length))
        # Suppress harmonics. When the next bead is visible we cannot
        # skip over it and invent a larger period and a longer reach.
        first = []
        for i, length in sorted(n, key=lambda z: z[1]):
            v = g.unit(centers[j], centers[i])
            if any(g.dot(v, g.unit(centers[j], centers[t])) > 0.89 for t, d in first):
                continue
            first.append((i, length))
        near.append(first)

    def grow(seq):
        while len(seq) < 146:
            a, b = seq[-2:]
            dx, dy = centers[b] - centers[a]
            prev = hypot(dx, dy)
            period = (
                prev
                if len(seq) == 2
                else dist(centers[b], centers[seq[max(0, len(seq) - 5)]])
                / min(4, len(seq) - 1)
            )
            best = None
            for i, length in near[b]:
                if i in seq:
                    continue
                if abs(length - period) > max(1.8, 0.30 * period):
                    continue
                x, y = centers[i] - centers[b]
                cos = (x * dx + y * dy) / (length * prev)
                if cos < 0.86:
                    continue
                cost = abs(length - period) / period + 1.8 * (1 - cos)
                if best is None or cost < best[0]:
                    best = cost, i
            if best is None:
                break
            seq.append(best[1])

    visited = set()
    for i, neighbors in enumerate(near):
        for j, step in neighbors:
            if j < i or (i, j) in visited:
                continue
            sequence = [i, j]
            grow(sequence)
            sequence.reverse()
            grow(sequence)
            if len(sequence) < 5:
                continue
            for u, v in zip(sequence, sequence[1:]):
                visited.add(tuple(sorted([u, v])))
            coords = centers[sequence]
            lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
            pitch = float(np.median(lengths))
            if np.std(lengths) / pitch > 0.162 or dist(
                coords[0], coords[-1]
            ) < 0.74 * sum(lengths):
                continue
            if np.percentile(areas[sequence], 90) > 5 * np.percentile(
                areas[sequence], 10
            ):
                continue
            yield coords, pitch


def owner(points, pitch, boxes, rounds):
    tip = points[0]
    vec = g.unit(points[min(3, len(points) - 1)], tip)
    choices = []
    for i, (x_left, t, r, b) in enumerate(boxes):
        cx = (x_left + r) * 0.5
        cy = (t + b) * 0.5
        w = (r - x_left) * 0.5
        h = (b - t) * 0.5
        normal = g.unit(tip, (cx, cy))
        if g.dot(vec, normal) < 0.4:
            continue
        x, y = tip
        if rounds[i]:
            a = hypot((x - cx) / w, (y - cy) / h)
            gap = hypot(x - cx, y - cy) * (1 - 1 / max(a, 1))
        else:
            gap = hypot(max(x_left - x, 0, x - r), max(t - y, 0, y - b))
        if gap > min(95, pitch * 4.25 + 5):
            continue
        u = x + vec[0] * (gap + pitch)
        v = y + vec[1] * (gap + pitch)
        miss = hypot(max(x_left - u, 0, u - r), max(t - v, 0, v - b))
        if miss > pitch * 1.6:
            continue
        choices.append((gap + miss, gap, i))
    choices.sort()
    if not choices or len(choices) > 1 and choices[1][0] - choices[0][0] < pitch:
        return
    return choices[0][1:]


def candidates(rgb, boxes, rounds, red):
    score = relief(rgb)
    if red:
        score = np.minimum(
            score, cv2.subtract(rgb[:, :, 0], np.maximum(rgb[:, :, 1], rgb[:, :, 2]))
        )
    score[mesh.mark(rgb.shape, boxes, rounds, 3) > 0] = 0
    for threshold, values in levels(score):
        for coords, step in sequences(*values):
            a = owner(coords, step, boxes, rounds)
            b = owner(coords[::-1], step, boxes, rounds)
            if a is None or b is None or a[1] == b[1]:
                continue
            if len(coords) < 6 and a[0] + b[0] > 3 * step:
                continue
            if len(coords) < 6 and max(a[0], b[0]) > 3 * step:
                continue
            if (a[0] + b[0]) > step * max(4, len(coords)) or (
                len(coords) - 1
            ) * step < 52:
                continue
            yield dict(
                i=a[1],
                j=b[1],
                path=np.rint(coords).astype(int).tolist(),
                method="dot",
                dots=len(coords),
                pitch=round(step, 1),
                spacing=[round(a[0], 1), round(b[0], 1)],
                rate=round(0.95 - (a[0] + b[0]) / (step * len(coords)), 3),
            )


def select(rgb, boxes, mode="generic", red=False):
    from . import straight

    firm = straight.select(rgb, boxes, mode, red)
    rounds = straight.silhouette(rgb, boxes)
    paths = list(mesh.drawn(rgb, boxes, mode, red))
    drawn = {tuple(sorted([e["i"], e["j"]])) for e in firm + paths}
    if mode == "generic":
        from . import broad

        for fn in (candidates, broad.candidates):
            paths.extend(
                e
                for e in fn(rgb, boxes, rounds, red)
                if tuple(sorted([e["i"], e["j"]])) not in drawn
            )
    return mesh.combine(firm, paths)
