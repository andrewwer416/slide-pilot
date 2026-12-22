"""Recover bundles of crossing strokes between two tinted lists of text."""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import blocks, filaments, landmarks
from .inventory import token
from .labels import center, contains, dimension


def proposals(rgb, count):
    panels = blocks.find(rgb, 48, 15)
    if len(panels) > 25:
        return
    banks = []
    for p in panels:
        w, h = dimension(p)
        if min(w, h) < 67:
            continue
        lines = blocks.lanes(rgb, p)
        if not 3 <= len(lines) <= count - 3:
            continue
        size = median(dimension(b)[1] for b in lines)
        if sum(0.58 * size <= dimension(b)[1] <= 1.6 * size for b in lines) < 0.9 * len(
            lines
        ):
            continue
        if min(np.diff([center(b)[1] for b in lines])) < size * 1.22:
            continue
        banks.append((p, lines))
    for p, left in banks:
        for q, right in banks:
            if len(left) + len(right) != count:
                continue
            if q[0] - p[2] < 65:
                continue
            if min(q[3], p[3]) - max(q[1], p[1]) < 0.7 * max(
                dimension(q)[1], dimension(p)[1]
            ):
                continue
            yield left, right


def names(rgb, boxes, lines, words):
    placed = []
    missing = []
    for i, b in enumerate(boxes):
        possible = {
            token(row["text"])
            for row in lines
            if contains(row["box"], center(b), 5)
            and token(row["text"]) in words
            and abs(center(row["box"])[1] - center(b)[1]) < 0.56 * dimension(b)[1]
        }
        if len(possible) == 1:
            placed.append(next(iter(possible)))
        else:
            missing.append(i)
            placed.append(None)
    if len(missing) > 0.55 * len(boxes):
        return
    for i, probes in zip(
        missing, landmarks.glyph_readings(rgb, [boxes[k] for k in missing])
    ):
        placed[i] = landmarks.choice(probes, words)
    if set(placed) != set(words):
        return
    return {
        i: dict(text=words[k], box=b, kind="visual")
        for i, (k, b) in enumerate(zip(placed, boxes))
    }


def tinted(rgb, a, b, width):
    """Refit a long edge onto the corresponding thin ridge. When it travels
    over different fills, estimate the paper colour along the stroke.
    """
    strength, offset = filaments.read(rgb, a, b, width=width)
    if np.mean(strength >= 28) < 0.83:
        return
    n = len(offset)
    t = np.linspace(0, 1, n)
    mask = strength > 30
    for _ in range(2):
        f = t < 0.35
        left = mask & f
        right = mask & (t > 0.65)
        if min(left.sum(), right.sum()) < 10:
            return
        x, y = np.median(t[left]), np.median(offset[left])
        u, v = np.median(t[right]), np.median(offset[right])
        predicted = y + (t - x) * (v - y) / (u - x)
        mask = (strength > 24) & (np.abs(predicted - offset) < 2.8)
    bilateral = float(mask.mean())
    if bilateral < 0.69:
        return
    normal = np.array([a[1] - b[1], b[0] - a[0]]) / dist(a, b)
    p = (a + normal * predicted[0]).tolist()
    q = (b + normal * predicted[-1]).tolist()
    trace = filaments.read(rgb, p, q, width=8, profile=True)
    center_ink = trace[:, 12:15].mean(axis=1)
    flank = trace[:, [0, 2, 24, 26]]
    bg = np.median(flank, axis=1)
    excursion = np.median(center_ink - bg, axis=0)
    k = np.argmax(np.abs(excursion))
    delta = float(excursion[k])
    if abs(delta) < 52:
        return
    sign = np.sign(delta)
    back = np.min(flank[:, :, k] * sign, axis=1).astype(np.float32)
    # Short crossing strokes can darken one or both flanks.
    back = cv2.erode(back, np.ones((11, 1), np.uint8)).reshape(-1)
    signal = (center_ink[:, k] * sign - back) / abs(delta)
    visible = signal > 0.35
    if visible.mean() < 0.955:
        return
    actual = np.flatnonzero(visible)
    if not len(actual):
        return
    low, high = int(actual[0]), int(actual[-1])
    if max(low, len(visible) - 1 - high) > 8:
        return
    gaps = np.diff(actual) - 1
    if not len(gaps) or gaps.max() > 3:
        return
    unit = np.subtract(q, p) / (len(visible) - 1)
    ends = np.rint([p + unit * low, p + unit * high]).astype(int).tolist()
    return dict(
        ends=ends,
        contrast=round(abs(delta), 1),
        longest_gap=int(gaps.max()),
        fraction=round(float(visible.mean()), 4),
        bilateral=round(bilateral, 4),
    )


def connect(rgb, left, right):
    """Propose rays from line segments and verify their extent independently."""
    spans = filaments.segments(rgb)
    spans = spans[spans[:, 2] - spans[:, 0] >= 36]
    if len(spans) > 950:
        return []
    edges = []
    efforts = 0
    for i, source in enumerate(left):
        sy = center(source)[1]
        h = dimension(source)[1]
        sx = source[2] + h * 0.66
        for j, target in enumerate(right):
            ty = center(target)[1]
            z = dimension(target)[1]
            tx = target[0] - z * 1.11
            if tx - sx < 92:
                continue
            seeds = []
            for x, y, u, v in spans:
                if x < sx - h or u > tx + z:
                    continue
                slope = (v - y) / (u - x)
                y0 = float(y + (sx - x) * slope)
                y1 = float(y + (tx - x) * slope)
                if abs(y0 - sy) > h * 0.88 or abs(y1 - ty) > z * 1.08:
                    continue
                seeds.append((u - x, y0, y1))
            for length, y0, y1 in sorted(seeds, reverse=True)[:5]:
                efforts += 1
                if efforts > 210:
                    return []
                obs = tinted(rgb, [sx, y0], [tx, y1], min(9, max(4, round(h * 0.26))))
                if not obs:
                    continue
                p, q = obs["ends"]
                if abs(p[1] - sy) > h * 0.69 or abs(q[1] - ty) > z * 0.87:
                    continue

                def cost(b, tip):
                    return abs(center(b)[1] - tip[1])

                if any(
                    cost(v, t) < cost(b, t) + max(4, 0.23 * h)
                    for group, b, t in ((left, source, p), (right, target, q))
                    for v in group
                    if b != v
                ):
                    continue
                edges.append((i, j + len(left), obs))
                break
    return edges


def resolve(rgb, lines, groups):
    words = {token(s): s for g in groups for s in g if s}
    if len(words) < 6 or len(words) > 32:
        return
    options = list(proposals(rgb, len(words)))
    if len(options) != 1:
        return
    left, right = options[0]
    boxes = left + right
    found = names(rgb, boxes, lines, words)
    if not found:
        return
    pairs = connect(rgb, left, right)
    if len(pairs) < 3:
        return
    sites = {i: (*center(b), dimension(b)[1] / 2) for i, b in enumerate(boxes)}
    g = tuple(range(len(left)))
    h = tuple(range(len(left), len(boxes)))
    diagram = landmarks.Diagram(sites, pairs, (g, h))
    result = landmarks.finish(diagram, found, words, groups, dict(), False)
    if result:
        result["inspection"]["convention"] = "tinted lists"
        for row in result["lines"]:
            row.pop("marker")
        return result
