"""Broad filled arrows and overlapping rectangular image panels."""

from itertools import combinations
from math import dist
from statistics import median

import cv2
import numpy as np

from . import ridges, vignettes
from .inventory import token
from .labels import dimension


def pointing(points):
    """Identify the opposing shoulders, neck, shaft and flat end of a
    solid arrow. A star and a plain triangle have no parallel shaft.
    """
    if len(points) != 7:
        return
    for j in range(7):
        poly = np.roll(points, -j, axis=0)
        q = poly[0]
        p = (poly[3] + poly[4]) * 0.5
        d = dist(p, q)
        if d < 48:
            continue
        axis = (q - p) / d
        perp = np.asarray([-axis[1], axis[0]])
        x = (poly - p) @ axis
        y = (poly - p) @ perp
        width = abs(y[3]) * 2
        if not max(8, 0.03 * d) < width < 0.53 * d:
            continue
        if np.max(abs(x[3:5])) > 0.14 * width:
            continue
        if not 0.85 < abs(y[2] / y[3]) < 1.18 or not 0.85 < abs(y[5] / y[4]) < 1.18:
            continue
        if not 1.35 < y[1] / y[3] < 4.4 or not 1.35 < y[6] / y[4] < 4.4:
            continue
        if abs(y[1] + y[6]) > 0.24 * width:
            continue
        neck = x[[1, 2, 5, 6]]
        if np.ptp(neck) > 0.25 * width:
            continue
        if not 0.35 * d < neck.mean() < d - 0.32 * width:
            continue
        return p, q, width, 1.0


def detached(ink, p, q, r):
    """An interrupted, same-width shaft can leave a shorter valid-looking
    arrow. Reject it if a collinear fragment resumes behind the flat end.
    """
    direction = (p - q) / dist(p, q)
    samples, _ = ridges.slices(ink, p, direction, (1, round(2.8 * r)), round(r))
    offset, width, mid = ridges.boundaries(samples)
    paper = np.flatnonzero((offset > r * 0.19) | (width == 0))
    if not len(paper) or paper[0] > max(3, r * 0.16):
        return False
    same = (width >= r * 0.82) & (width <= r * 1.22) & (abs(mid) <= max(1, r * 0.12))
    span = max(4, round(0.45 * r))
    return bool(
        np.any(
            np.convolve(same.astype(float), np.ones(span), "valid")
            >= span - 0.08 * span
        )
    )


def arrows(ink):
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 6000:
        return
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 24 or max(w, h) < 55 or max(w, h) > 980:
            continue
        if cv2.contourArea(c) < 0.13 * w * h:
            continue
        length = cv2.arcLength(c, True)
        for ratio in (0.025, 0.017, 0.035):
            corners = cv2.approxPolyDP(c, ratio * length, True)
            if len(corners) != 7:
                continue
            arrow = pointing(corners.reshape(-1, 2).astype(float))
            if not arrow:
                continue
            p, q, r, _ = arrow
            samples = np.rint(np.linspace(p, q, 46)[1:-1]).astype(int)
            if np.min(ink[samples[:, 1], samples[:, 0]]) == 0:
                continue
            if detached(ink, p, q, r):
                continue
            yield arrow, c
            break


def transitions(m):
    count = np.count_nonzero(m[:, 1:] != m[:, :-1], axis=0)
    return (
        [0]
        + list(map(int, np.flatnonzero(count > max(26, 0.17 * len(m))) + 1))
        + [m.shape[1]]
    )


def divide(m):
    """Two overlapping photos may look like one nonrectangular region.
    Test all visible long borders and refuse ambiguous decompositions.
    """
    h, w = m.shape
    if m.mean() > 0.88:
        yield 0, 0, w, h
        return
    xs, ys = transitions(m), transitions(m.T)
    if max(len(xs), len(ys)) > 9:
        return
    options = []
    for (left_edge, r), (t, b) in (
        (p, q) for p in combinations(xs, 2) for q in combinations(ys, 2)
    ):
        if min(r - left_edge, b - t) < 65:
            continue
        tile = m[t:b, left_edge:r]
        if tile.mean() < 0.88:
            continue
        sides = [
            m[t:b, left_edge - 1].mean() if left_edge else 0,
            m[t:b, r].mean() if r < w else 0,
            m[t - 1, left_edge:r].mean() if t else 0,
            m[b, left_edge:r].mean() if b < h else 0,
        ]
        if sum(sides) > 0.97 or max(sides) > 0.67:
            continue
        options.append((left_edge, t, r, b))
    if not 2 <= len(options) <= 6:
        return
    merged = np.zeros_like(m)
    for x, y, u, v in options:
        merged[y:v, x:u] += 1
    if (merged[m > 0] > 0).mean() < 0.9 or (merged > 1).sum() > 0.16 * m.sum():
        return
    yield from options


def scenes(rgb, objects, h):
    paper = np.median(rgb[::14, ::14].reshape(-1, 3), axis=0)
    if paper.min() < 180 or (rgb[::12, ::12].min(axis=2) > 237).mean() < 0.18:
        return []
    m = (rgb.min(axis=2) < 231).astype(np.uint8)
    for _, c in objects:
        cv2.drawContours(m, [c], -1, 0, -1)
        cv2.drawContours(m, [c], -1, 0, max(5, round(h * 0.41)))
    k = min(63, max(21, round(h * 1.07) | 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    result = []
    for i, (x, y, w, t, size) in enumerate(stats.tolist()[1:], 1):
        if min(w, t) < 1.65 * h or size < h * h * 6:
            continue
        patch = (ids[y : y + t, x : x + w] == i).astype(np.uint8)
        for left_edge, u, r, b in divide(patch):
            if max(r - left_edge, b - u) > 6.5 * min(r - left_edge, b - u):
                continue
            a, z, c, d = left_edge + x, u + y, r + x, b + y
            ctr = np.int32([[a, z], [c, z], [c, d], [a, d]])[:, None, :]
            result.append(((a, z, c, d), ctr))
    return result


def resolve(rgb, lines, subjects):
    words = {token(s) for s in subjects}
    if not 3 <= len(words) == len(subjects) <= 32:
        return
    names = [v for v in lines if token(v["text"]) in words]
    if len(names) < 0.75 * len(words) or len({token(v["text"]) for v in names}) != len(
        names
    ):
        return
    h = median(dimension(v["box"])[1] for v in names)
    if not 10 < h < 85:
        return
    plans = []
    for hue, ink in ridges.inks(rgb, tone=True):
        sprites = list(arrows(ink))
        if not max(3, 0.51 * len(names)) <= len(sprites) <= min(86, 4 * len(names)):
            continue
        shapes = scenes(rgb, sprites, h)
        paths = [path for path, c in sprites]
        if len(shapes) < len(names) * 0.73:
            continue
        plan = vignettes.evaluate(shapes, names, paths, h, subjects, minimum=3)
        if not plan:
            continue
        plan["inspection"].update(convention="filled arrows", hue=hue)
        for row in plan["rows"]:
            row.update(
                stage="filled arrows",
                support=["arrow shoulders", "solid shaft", "panels"],
            )
        plans.append(plan)
    return plans[0] if len(plans) == 1 else None
