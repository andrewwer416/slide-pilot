"""Find repeated filled regions and individual lines of print inside them."""

import cv2
import numpy as np

from .labels import dimension


def paper_difference(rgb):
    bg = np.median(rgb[::13, ::13].reshape(-1, 3), axis=0).astype(int)
    values = [cv2.absdiff(rgb[:, :, k], int(bg[k])) for k in range(3)]
    return cv2.max(cv2.max(*values[:2]), values[2])


def find(rgb, threshold=41, k=9):
    diff = paper_difference(rgb)
    return filled_regions(diff, threshold, k)


def gradient(rgb):
    """Distance from a low-frequency page color. Decline textured backgrounds."""
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h:18, 0:w:18]
    rows = np.column_stack([np.ones(y.size), x.ravel() / w, y.ravel() / h])
    seen = rgb[::18, ::18].reshape(-1, 3).astype(np.float32)
    valid = np.max(abs(seen - np.median(seen, axis=0)), axis=1) < 47
    if valid.mean() < 0.45:
        return
    for _ in range(3):
        if np.linalg.matrix_rank(rows[valid]) < 3:
            return
        colors = np.linalg.lstsq(rows[valid], seen[valid], rcond=None)[0]
        valid = np.max(abs(seen - rows @ colors), axis=1) < 14
        if valid.mean() < 0.42:
            return
    gx = np.arange(w, dtype=np.float32) / w
    gy = np.arange(h, dtype=np.float32) / h
    diff = np.zeros((h, w), np.uint8)
    for i, (a, b, c) in enumerate(colors.astype(np.float32).T):
        plane = a + gx[None, :] * b + gy[:, None] * c
        paper = np.rint(plane).clip(0, 255).astype(np.uint8)
        diff = cv2.max(diff, cv2.absdiff(rgb[:, :, i], paper))
    return diff


def filled_regions(diff, threshold, k):
    filled = cv2.compare(diff, threshold, cv2.CMP_GT)
    kernel = np.ones((k, k), np.uint8)
    m = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 26 or max(w, h) > 560 or max(w, h) / min(w, h) > 6.5:
            continue
        ratio = cv2.contourArea(c) / (w * h)
        if ratio < 0.43:
            continue
        boxes.append((x, y, x + w, y + h))
        if len(boxes) > 90:
            return []
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def groups(mask):
    ids = np.flatnonzero(mask)
    if ids.size:
        for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            yield int(run[0]), int(run[-1]) + 1


def printed(rgb, box):
    """Project foreground lettering in the direction opposite the fill."""
    x, y, u, v = box
    w, h = dimension(box)
    margin = max(3, round(0.055 * min(w, h)))
    x += margin
    y += margin
    u -= margin
    v -= margin
    part = rgb[y:v, x:u].astype(np.int16)
    fill = np.median(part.reshape(-1, 3), axis=0)
    # Pick the dark or light foreground relative to each colored panel.
    sign = 1 if fill.mean() < 156 else -1
    contrast = (part - fill) * sign
    paper = 255 - fill if sign == 1 else fill
    score = (
        contrast.mean(axis=2) + np.min(contrast / np.maximum(60, paper), axis=2) * 150
    ) * 0.5
    cut = np.clip(np.percentile(score, 98.8) * 0.40, 30, 80)
    letter = score > cut
    out = []
    for p, q in groups(letter.sum(axis=1) >= max(2, 0.013 * w)):
        if q - p < 4 or q - p > 0.80 * h:
            continue
        cols = np.flatnonzero(letter[p:q].sum(axis=0) >= max(1, 0.13 * (q - p)))
        if len(cols) < 2:
            continue
        out.append([int(cols[0] + x), p + y, int(cols[-1] + 1 + x), q + y])
    return out


def lanes(rgb, box):
    """Dark or light print repeated over a common tinted fill."""
    x, y, u, v = box
    w, h = dimension(box)
    pad = max(6, round(0.062 * min(h, w)))
    x += pad
    y += pad
    data = rgb[y : v - pad, x : u - pad].astype(np.int16)
    bg = np.median(data.reshape(-1, 3), axis=0)
    difference = (
        (bg - data) / np.maximum(60, bg)
        if bg.mean() >= 144
        else (data - bg) / np.maximum(60, 255 - bg)
    )
    strength = difference.min(axis=2)
    mask = strength > 0.34
    counts = np.count_nonzero(mask, axis=1)
    closed = cv2.morphologyEx(
        (counts >= 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8)
    ).reshape(-1)
    result = []
    for start, end in groups(closed):
        height = end - start
        if height < 9 or height > h * 0.36:
            continue
        cols = np.flatnonzero(mask[start:end].sum(axis=0) > 1)
        if len(cols) < 3:
            continue
        zones = np.split(cols, np.flatnonzero(np.diff(cols) > 0.88 * height) + 1)
        body = max(zones, key=lambda a: mask[start:end, a].sum())
        p, q = max(0, start - 4), min(end + 4, mask.shape[0])
        a, b = max(0, int(body[0]) - 6), int(body[-1]) + 7
        yi, xi = np.nonzero(strength[p:q, a:b] > 0.22)
        if not len(xi):
            continue
        result.append(
            [
                int(x + a + min(xi)),
                int(y + p + min(yi)),
                int(x + a + max(xi) + 1),
                int(y + p + max(yi) + 1),
            ]
        )
    return result
