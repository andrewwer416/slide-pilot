"""Locate tiny solid symbols beside isolated letters. Use the same
measurements for all hues. Neither the position nor the order of the
target letters is read from the name list."""

from math import dist

import cv2
import numpy as np

from match_reader import landmarks
from match_reader.labels import box_dist, center, dimension

from . import assign


def pigment(rgb):
    """Highlight one ink against nearby paper or a contrasting wash."""
    for a, b, c in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
        unique = cv2.subtract(rgb[:, :, a], cv2.max(rgb[:, :, b], rgb[:, :, c]))
        if int(unique.max()) >= 68:
            yield unique
        missing = cv2.subtract(cv2.min(rgb[:, :, b], rgb[:, :, c]), rgb[:, :, a])
        if int(missing.max()) >= 68:
            yield missing


def components(field, level=59):
    count, index, stats, _ = cv2.connectedComponentsWithStats(
        (field >= level).astype("uint8"), 8
    )
    if count > 3600:
        return
    good = (
        (stats[:, 2] >= 3)
        & (stats[:, 3] >= 5)
        & (stats[:, 4] >= 17)
        & (stats[:, 2] <= 100)
        & (stats[:, 3] <= 100)
    )
    good[0] = False
    for i in np.nonzero(good)[0]:
        x, y, w, h, area = stats[i].tolist()
        yield [x, y, x + w, y + h], w, h, area


def marks(rgb, n):
    for score in pigment(rgb):
        candidates = []
        closed = cv2.morphologyEx(
            score, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        for field in [score, closed]:
            for box, w, h, area in components(field, 48):
                if min(w, h) < 5 or max(w, h) > 68 or min(w, h) < 0.52 * max(w, h):
                    continue
                if not 0.6 < area / (w * h) < 0.938:
                    continue
                x, y, r, b = box
                core = field[y + h // 4 : b - h // 4, x + w // 4 : r - w // 4]
                if np.median(core) < 60 or (score[y:b, x:r] >= 48).mean() < 0.34:
                    continue
                if any(assign.printmap.iou(box, p) > 0.57 for p in candidates):
                    continue
                candidates.append(box)
                if len(candidates) > 180:
                    break
        if len(candidates) < n * 0.82 or len(candidates) > 180:
            continue
        sizes = np.array([dimension(b) for b in candidates])
        seen = set()
        for w, h in sizes:
            matched = (
                abs(sizes - (w, h)) <= np.maximum([2, 2], np.array([w, h]) * 0.25)
            ).all(axis=1)
            ids = tuple(np.nonzero(matched)[0])
            if not n <= len(ids) <= 2 * n or ids in seen:
                continue
            seen.add(ids)
            yield [candidates[i] for i in ids]


def peripheral(rgb, pins):
    """Separate adjacent ink joined only by a dark outline."""
    candidates = []
    for field in pigment(rgb):
        words = []
        for pos, w, h, a in components(field, 79):
            if h >= 10 and w >= 4 and w / h < 1.38 and 0.12 * w * h < a < 0.83 * w * h:
                words.append(pos)
        if len(words) > 400:
            continue
        for i, b in enumerate(pins):
            size = max(dimension(b))
            q = []
            for r in words:
                u, v = dimension(r)
                if not 0.47 * size < v < 3.3 * size or u > 2.61 * size:
                    continue
                if box_dist(r, center(b)) < 0.34 * size:
                    continue
                d = dist(center(b), center(r)) / max(v, size)
                if d <= 1.9:
                    q.append((d, r))
            if not q:
                continue
            q.sort()
            if len(q) > 1 and q[1][0] < q[0][0] + 0.26:
                continue
            candidates.append((q[0][0], i, q[0][1]))
    best = {}
    for d, i, b in sorted(candidates):
        if i not in best:
            best[i] = b
    return best


def colored(rgb, roster):
    """A full set of labels and marks must be independently present.
    Never complete a list by elimination."""
    wanted = {assign.clean(v): (role, v) for role, v in roster}
    if not 4 <= len(wanted) == len(roster) <= 42 or not all(
        len(k) == 1 for k in wanted
    ):
        return
    proposals = []
    for j, pins in enumerate(marks(rgb, len(wanted))):
        if j >= 10:
            break
        samples = peripheral(rgb, pins)
        if len(samples) != len(wanted):
            continue
        pins = [pins[i] for i in sorted(samples)]
        ordered = [samples[i] for i in sorted(samples)]
        if len(set(map(tuple, ordered))) < len(ordered):
            continue
        reads = landmarks.glyph_readings(rgb, ordered)
        words = [landmarks.choice(sample, wanted) for sample in reads]
        if set(words) != set(wanted):
            continue
        placed = []
        for key, marker, box in zip(words, pins, ordered):
            role, label = wanted[key]
            x, y, r, b = marker
            pad = max(1, round((b - y) * 0.2))
            box2 = [
                max(0, x - pad),
                max(0, y - pad),
                min(rgb.shape[1] - 1, r + pad),
                min(rgb.shape[0] - 1, b + pad),
            ]
            placed.append(
                dict(
                    role=role,
                    label=label,
                    kind="oval",
                    box=box2,
                    source=dict(label=label, box=box, criterion="separate ink"),
                )
            )
        proposals.append(sorted(placed, key=lambda s: s["label"]))
    if proposals and all(
        assign.printmap.iou(a["box"], b["box"]) > 0.67
        for group in proposals
        for a, b in zip(group, proposals[0])
    ):
        return proposals[0]
