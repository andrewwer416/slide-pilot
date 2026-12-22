"""Find repeated physical sites without knowing their names."""

from itertools import combinations

import cv2
import numpy as np

from match_reader.labels import dimension

from . import printmap, straight


def groups(shapes, count):
    if not shapes or count < 3:
        return []
    n = max(count, 3)
    p = np.asarray([dimension(b["box"]) for b in shapes])
    candidates = []
    for i, b in enumerate(shapes):
        if min(p[i]) < 17 or b["kind"] not in ("oval", "panel"):
            continue
        ok = (np.abs(np.log(p / p[i])) < 0.175).all(axis=1)
        group = tuple(
            j for j in np.where(ok)[0].tolist() if shapes[j]["kind"] == b["kind"]
        )
        if len(group) < max(3, 0.55 * n) or len(group) > min(45, max(5, 2 * n)):
            continue
        size = np.median(p[list(group)], axis=0)
        var = float(np.median(abs(p[list(group)] / size - 1)))
        signal = float(np.mean([shapes[j]["fit"] for j in group]))
        merit = (
            (1.0 - 0.7 * abs(1.0 - len(group) / n))
            * (1.0 - var)
            * signal
            * min(1, (min(size) / 59) ** 0.58)
        )
        candidates.append((merit, group))
    kept = []
    for merit, group in sorted(candidates, reverse=True):
        if any(
            len(set(group) & set(g)) > 0.62 * min(len(group), len(g)) for _, g in kept
        ):
            continue
        kept.append((merit, group))
        if len(kept) >= 4:
            break
    return kept


def interior(rgb, shape):
    """Separate a mark's print from its boundary and any outgoing lines.
    Estimate surface color by row, independent of known names."""
    x_left, t, r, b = shape["box"]
    w = r - x_left
    h = b - t
    if w < 13 or h < 13:
        return []
    roi = rgb[t:b, x_left:r].astype(np.int16)
    y, x = np.ogrid[:h, :w]
    oval = shape["kind"] == "oval"
    u = abs((2 * x + 1 - w) / w)
    v = abs((2 * y + 1 - h) / h)
    radius = np.sqrt(u * u + v * v) if oval else np.maximum(u, v)
    # Background estimate per row to handle gradients.
    center = radius < 0.8
    base = np.median(roi[center], axis=0)
    bg = np.median(roi[:, round(0.16 * w) : round(0.84 * w)], axis=1)
    bg = np.where(np.max(np.abs(bg - base), axis=1)[:, None] < 61, bg, base)
    score = np.max(np.abs(roi - bg[:, None]), axis=2)
    limit = 0.79 if min(w, h) < 40 else 0.83
    used = (radius < limit) & (
        score > max(31, min(109, np.percentile(score[center], 96) * 0.46))
    )
    if used.mean() > 0.46 or used.sum() < 4:
        return []
    _, idx, st, _ = cv2.connectedComponentsWithStats(used.astype(np.uint8))
    ok = (st[:, 3] > 0.084 * h) & (st[:, 4] >= max(0.0019 * w * h, 3))
    ok[0] = False
    band = ok[idx]
    if not band.any():
        return []
    rows = band.any(axis=1).astype(np.uint8)
    spans = np.nonzero(np.diff(np.pad(rows, (1, 1))))[0].reshape(-1, 2)
    result = []
    for y1, y2 in spans:
        if y2 - y1 < 0.11 * h:
            continue
        start = np.nonzero(band[y1:y2].any(axis=0))[0]
        x1, x2 = start[0], start[-1] + 1
        if x2 - x1 < 1 or y2 - y1 < 5:
            continue
        result.append([int(x_left + x1), int(t + y1), int(x_left + x2), int(t + y2)])
    return result


def fills(rgb, shape):
    x, y, r, b = shape["box"]
    u, v = round((r - x) * 0.29), round((b - y) * 0.29)
    tile = rgb[y + v : b - v, x + u : r - u]
    a = np.median(tile.reshape(-1, 3), axis=0)
    edge = rgb[[y, y, b - 1, b - 1], [x, r - 1, x, r - 1]]
    delta = np.max(abs(np.median(edge, axis=0) - a))
    return bool(delta > 72 and np.max(np.std(tile, axis=(0, 1))) < 23)


def choose(rgb, shapes, count, geometry=None):
    # Distinct measurements for the shape family. Do not use the spelling
    # of any item or a predicted target to fit a missing site.
    all_options = []
    for quality, ids in groups(shapes, count):
        sub = [shapes[j] for j in ids]
        boxes = [a["box"] for a in sub]
        if any(printmap.iou(a, b) > 0.08 for a, b in combinations(boxes, 2)):
            continue
        samples = [interior(rgb, s) for s in sub]
        captioned = [int(len(text) > 0 and len(text) <= 5) for text in samples]
        edge = np.array(straight.shapes.support(rgb, boxes))
        disk = sub[0]["kind"] == "oval"
        solid = [fills(rgb, x) for x in sub] if disk else [False] * len(ids)
        quality *= np.mean(edge[:, 2]) * (
            0.58 + 0.42 * np.mean(np.maximum(solid, captioned))
        )
        if geometry:
            edges = geometry(rgb, boxes)
            touched = {p[v] for p in edges for v in ("i", "j")}
            quality *= 0.29 + 0.71 * len(touched) / len(ids)
        all_options.append(
            dict(
                score=round(float(quality), 4),
                ids=list(ids),
                shape=sub[0]["kind"],
                ink=samples,
                solid=solid,
            )
        )
    return sorted(all_options, key=lambda e: -e["score"])


def narrow(rgb, shapes, group):
    """Take a second reading of the isolated constituent marks. Return
    scores only for printed labels. No use of answer order."""
    from match_reader import landmarks

    samples = group["ink"]
    collection = [w[0] for w in samples if w]
    ballots = iter(landmarks.glyph_readings(rgb, collection))
    return [
        [printmap.summarize(v) for v in next(ballots)] if w else [] for w in samples
    ]
