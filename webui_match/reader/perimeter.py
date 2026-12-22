"""Verify thin straight wires between repeated device symbols.

Take readings outside both silhouettes. Each proposed segment must fit
visible ink between those two contacts. A named device is always a stop.
A small repeated inline badge is allowed only when the ink on each side
establishes a through line. Mark its occlusion on the receipt.
"""

from collections import Counter
from math import dist
from statistics import median

import cv2
import numpy as np

from . import ridges, sites, vignettes
from .inventory import token
from .labels import box_dist, center, dimension


def field(rgb, names, h):
    _, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    black = ((s < 55) & (v < 138)).astype(np.uint8)
    for z in names:
        x, y, u, d = z["box"]
        black[max(0, y - 2) : d + 2, max(0, x - 3) : u + 3] = 0
    dark = cv2.morphologyEx(
        black, cv2.MORPH_CLOSE, np.ones((round(h * 0.5) | 1,) * 2, np.uint8)
    )
    colored = ((s > 116) & (v < 221)).astype(np.uint8)
    plates = []
    symbols = []
    for layer in (dark, colored):
        ink = cv2.morphologyEx(
            layer, cv2.MORPH_OPEN, np.ones((round(h * 0.27) | 1,) * 2, np.uint8)
        )
        for box, c in vignettes.contours(ink, h * 0.47, 5):
            x, y, u, d = box
            w, t = dimension(box)
            if max(w, t) > 5 * h or min(x, y, len(rgb) - d, rgb.shape[1] - u) < 6:
                continue
            if cv2.contourArea(c) < 0.58 * w * t:
                continue
            if min(w, t) > 1.79 * h and max(w, t) > 2.20 * h:
                plates.append((box, c))
            elif layer is colored and cv2.contourArea(c) > 0.80 * w * t:
                symbols.append(box)
    return plates, symbols, ((s < 131) & (v < 189)).astype(np.uint8)


def match(plates, marks, names, h):
    if not len(names) <= len(plates) <= min(64, 3 * len(names)) or len(marks) > 180:
        return
    chosen = vignettes.select(plates, names, 1.32 * h)
    if len(chosen) != len(names):
        return
    kept = [plates[k] for k in chosen]
    size = np.array([dimension(b) for b, c in kept])

    # Check for repeated pictures before treating the intervening small
    # subjects as a different class. Keep unknown bodies as blockers.
    def similar(v, others):
        return sum(np.max(abs(v - p) / p) < 0.22 for p in others) >= 3

    if not all(similar(v, size) for v in size):
        return
    words = [names[j] for j in chosen.values()]
    labels = vignettes.binding(kept, dict(enumerate(range(len(words)))), words)
    block = [b for k, (b, _) in enumerate(plates) if k not in chosen]
    small = np.array([dimension(b) for b in marks])
    limit = np.min(np.prod(size, axis=1)) * 0.43
    badges = []
    for b, v in zip(marks, small):
        if (
            np.prod(v) < limit
            and similar(v, small)
            and all(box_dist(w["box"], center(b)) > 0.79 * h for w in names)
        ):
            badges.append(b)
        else:
            block.append(b)
    return labels, block, badges


def rim(ink, box, h):
    points = []
    for pad in sorted({2, round(0.23 * h), round(0.43 * h), round(0.62 * h)}):
        x, y, u, v = box
        x -= pad
        y -= pad
        u += pad
        v += pad
        if min(x, y, len(ink) - v, ink.shape[1] - u) < 0:
            continue
        roi = ink[y:v, x:u].copy()
        roi[1:-1, 1:-1] = 0
        _, _, stats, centers = cv2.connectedComponentsWithStats(roi)
        for q, n in zip(centers[1:], stats[1:, 4]):
            if not 1 <= n <= 0.48 * h:
                continue
            points.append(q + [x, y])
    return points


def arrives(clear, box, point, unit, h):
    """Searching a wider ring must not skip a real break at the rim."""
    for i in range(round(0.9 * h) + 1):
        p = point + unit * i
        if box_dist(box, p) <= 2.1:
            return True
        x, y = np.rint(p).astype(int)
        if not (0 <= y < len(clear) and 0 <= x < clear.shape[1] and clear[y, x]):
            return False
    return False


def crossings(rgb, ink, labels, block, badges, h):
    masks = np.zeros(ink.shape, np.int16)
    for i, b in enumerate(badges, 1):
        x, y, u, v = b
        masks[y:v, x:u] = -i
    for n, b in enumerate([t["picture"] for t in labels] + block, 1):
        x, y, u, v = b
        masks[y:v, x:u] = n
    rings = [rim(ink, t["picture"], h) for t in labels]
    if sum(map(len, rings)) > 260:
        return
    clear = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    paper = cv2.dilate(
        (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 196).astype(np.uint8),
        np.ones((3, 3), np.uint8),
    )
    for i, first in enumerate(rings):
        for j, second in enumerate(rings[:i]):
            proposals = []
            for p in first:
                for q in second:
                    length = dist(p, q)
                    if length < h * 1.27:
                        continue
                    axis = (q - p) / length
                    if any(
                        box_dist(labels[k]["picture"], point + unit * 0.9 * h) > 1.0
                        for point, unit, k in ((p, -axis, i), (q, axis, j))
                    ):
                        continue
                    x, y = np.rint(
                        p[:, None] + (q - p)[:, None] * np.linspace(0, 1, 23)
                    ).astype(np.int32)
                    if (masks[y, x] > 0).any():
                        continue
                    if ((masks[y, x] >= 0) & (clear[y, x] == 0)).sum() > 1:
                        continue
                    if not arrives(clear, labels[i]["picture"], p, -axis, h):
                        continue
                    if not arrives(clear, labels[j]["picture"], q, axis, h):
                        continue
                    proposals.append((length, p, q))
            if len(proposals) > 164:
                continue
            verified = []
            for length, p, q in sorted(proposals, reverse=True, key=lambda z: z[0]):
                result = trace(ink, masks, p, q, h, badges, paper)
                if result:
                    score, width, boxes = result
                    verified.append((score + 0.11 * length / h, p, q, width, boxes))
            if not verified:
                continue
            _, p, q, width, boxes = max(verified, key=lambda z: z[0])
            path = np.rint([p, q]).astype(int).tolist()
            w = vignettes.witness(i, j, path, labels, "symbol contacts", 0)
            if boxes:
                w["bridges"] = [dict(box=list(b), kind="inline") for b in boxes]
            w["support"].extend(["two rims", "paint across span"])
            yield width, w


def trace(ink, mask, p, q, h, badges, paper=None):
    length = dist(p, q)
    x, y = np.rint(np.linspace(p, q, round(length) + 1)).astype(np.int32).T
    zones = mask[y, x]
    if np.any(zones > 0):
        return
    hidden = zones < 0
    if hidden.mean() > 0.67 or hidden[0] or hidden[-1]:
        return
    visible = ~hidden
    # Require a stable, narrow line through the uncovered portion.
    band, _ = ridges.slices(ink, p, (q - p) / length, (0, len(zones)), round(0.52 * h))
    gap, width, offset = ridges.boundaries(band)
    good = (gap <= 1) & (width > 0) & (width <= 0.55 * h) & (abs(offset) <= 0.16 * h)
    if good[visible].mean() < 0.71:
        return
    w = float(np.median(width[good & visible]))
    if not max(1, h * 0.043) <= w < h * 0.34:
        return
    center = (
        good
        & (width > 0.48 * w)
        & (width < 1.75 * w)
        & (abs(offset) <= max(1, 0.52 * w))
    )
    if center[visible].mean() < 0.58:
        return
    probe = gap <= max(1, 0.29 * w)
    if np.diff(np.r_[-1, np.flatnonzero(probe | hidden), len(zones)]).max() > 3:
        return
    if paper is not None:
        if np.diff(np.r_[-1, np.flatnonzero(paper[y, x]), len(zones)]).max() > 2:
            return
    if not probe[0] or not probe[-1]:
        return
    boxes = []
    for z in np.unique(zones[hidden]):
        b = badges[-z - 1]
        ids = np.flatnonzero(zones == z)
        if len(ids) < 0.56 * min(dimension(b)):
            return
        if (
            not center[max(0, ids[0] - round(3 * w)) : ids[0]].any()
            or not center[ids[-1] + 1 : ids[-1] + round(3 * w) + 1].any()
        ):
            return
        boxes.append(b)
    error = np.minimum(1.0, abs(offset[visible]) / w)
    return float(center[visible].mean() - error.mean() * 0.92), w, boxes


def resolve(rgb, lines, subjects):
    terms = {token(t) for t in subjects if token(t)}
    if not 5 <= len(terms) == len(subjects) <= 36:
        return
    names = [v for v in lines if token(v["text"]) in terms]
    if len(names) != len(terms) or len({token(z["text"]) for z in names}) < len(terms):
        return
    hs = [dimension(z["box"])[1] for z in names]
    h = median(hs)
    if not 10 < h < 56 or max(hs) > h * 1.51 or min(hs) < 0.63 * h:
        return
    plates, small, ink = field(rgb, names, h)
    result = match(plates, small, names, h)
    if not result:
        return
    labeled, other, badges = result
    measures = list(crossings(rgb, ink, labeled, other, badges, h))
    if len(measures) < max(4, len(labeled) * 0.6):
        return
    mid = median(w for w, z in measures)
    rows = [z for w, z in measures if 0.53 * mid <= w <= 1.55 * mid]
    covered = Counter(i for z in rows for i in (z["a"], z["b"]))
    if len(covered) < 0.72 * len(names):
        return
    return sites.finalize(
        labeled,
        rows,
        True,
        subjects,
        dict(
            convention="symbol contacts", tested=len(measures), landmarks=len(labeled)
        ),
        len(covered) != len(names) or len(rows) != len(measures),
    )
