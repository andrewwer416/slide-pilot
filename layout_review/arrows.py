"""Measure hidden contacts near arrows and recurring dashed connectors."""

import cv2
import numpy as np

from connector_evidence import _interrupted_photo_line
from layout_review import strokes


def project(box, p, q, scale):
    """Extend the tangent through a masked tip, to the first point on the subject."""
    left, t, r, b = box
    x, y = p
    u, v = q
    dx, dy = x - u, y - v
    dist = max(abs(dx), abs(dy))
    if dist < 7:
        return None
    slope = np.asarray([dx, dy]) / dist
    pts = p + np.outer(np.arange(0, int(scale * 30 + 6)), slope)
    u, v = pts.T
    hits = np.flatnonzero((left - 1 <= u) & (u <= r) & (t - 1 <= v) & (v <= b))
    if not hits.size:
        return None
    p = pts[hits[0]]
    return p


def coverage(raw, a, b):
    """Sample one column at a time with no longitudinal search across gaps."""
    h, w = raw.shape
    dx, dy = b - a
    dist = int(max(abs(dx), abs(dy)))
    if dist == 0:
        return np.array([], dtype=bool)
    z = np.linspace(a, b, dist + 1)
    normal = np.array([-dy, dx]) / np.hypot(dx, dy)
    v = np.rint(z[:, None, :] + np.arange(-2, 3)[None, :, None] * normal).astype(
        "int32"
    )
    c = raw[v[..., 1].clip(0, h - 1), v[..., 0].clip(0, w - 1)].max(axis=1)
    return c > 19


def valid(ink, scale):
    """Require a supported stroke or recurring short gaps with a stable period."""
    n = len(ink)
    if n < 28 or not np.any(ink):
        return False
    swaps = np.flatnonzero(np.diff(np.r_[False, ~ink, False]))
    gaps = swaps[1::2] - swaps[::2]
    if len(gaps) == 0:
        return True
    if gaps.max() > scale * 11 + 1 or ink.mean() < 0.45:
        return False
    significant = gaps[gaps >= 2]
    if len(significant) == 0:
        return True
    if len(significant) < 4:
        return False
    avg = np.median(significant)
    if max(significant) > 2 * avg + 1:
        return False
    spaces = np.diff(swaps[::2][gaps >= 2])
    period = np.median(spaces)
    return np.mean(np.abs(spaces - period) <= period * 0.28) >= 0.55


def trial(im, boxes, raw, support, pad, threshold, dash):
    w, h = im.size
    scale = max(im.size) / 1000
    outer = {
        key: (max(0, x - pad), max(0, y - pad), min(w, r + pad), min(h, b + pad))
        for key, (x, y, r, b) in boxes.items()
    }
    # Closing proposes paths. Always check their support on the unclosed source.
    mask = (support >= threshold).astype("uint8")
    if dash in (1, 2):
        for x, y, r, b in outer.values():
            mask[y:b, x:r] = 0
        k = max(3, round(scale * 5))
        if dash == 1:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((1, 2 * k + 1), np.uint8)
            ) | cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 1), np.uint8)
            )
        else:
            mask = cv2.dilate(
                mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)
            )
            mask = cv2.erode(
                mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k - 3,) * 2)
            )
    # Close only tiny holes left in the interior of a thick bend.
    if dash == 3:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if dash == 2:
        margin = round(scale * 3)
        outer = {
            k: (
                max(0, x - margin),
                max(0, y - margin),
                min(w, r + margin),
                min(h, b + margin),
            )
            for k, (x, y, r, b) in outer.items()
        }
    sk = strokes.skeleton(mask.copy(), outer)
    hints = cv2.dilate(mask, np.ones((9, 9), np.uint8)) * 255
    for p in strokes.traces(sk, outer, im, hints):
        pts = np.array(p["path"]) * [w, h] - 0.5
        start = project(boxes[p["a"]], pts[0], pts[1], scale)
        end = project(boxes[p["b"]], pts[-1], pts[-2], scale)
        if start is None or end is None:
            continue
        pts[0], pts[-1] = start, end
        ink = np.concatenate([coverage(raw, a, b) for a, b in zip(pts, pts[1:])])
        d = np.diff(pts, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1)[:, None], 0.01)
        if len(d) >= 2 and np.min(np.sum(d[1:] * d[:-1], axis=1)) < -0.43:
            continue
        if len(d) >= 3 and any(
            np.dot(a, c) < -0.60 and np.linalg.norm(b) < 15 * scale
            for a, b, c in zip(d[:-2], np.diff(pts, axis=0)[1:-1], d[2:])
        ):
            continue
        if dash == 2 and np.count_nonzero(~ink) < 8:
            continue
        if valid(ink, scale):
            p["path"] = ((pts + 0.5) / [w, h]).tolist()
            if np.count_nonzero(~ink) < 8 and _interrupted_photo_line(im, p):
                continue
            yield p


def refine(image, nodes, paths):
    """Trace through a range of clipping distances to separate arrowheads from boxes."""
    if (
        image.mode != "RGB"
        or min(image.size) < 64
        or max(image.size) > 2400
        or len(nodes) > 256
        or len(paths) > 512
    ):
        return nodes, paths
    boxes = strokes.node_boxes(image, nodes)
    if not 2 <= len(boxes) <= 64:
        return nodes, paths
    scale = max(image.size) / 1000
    buf = np.asarray(image)
    support = cv2.absdiff(buf, cv2.medianBlur(buf, 9)).max(axis=2)
    raw = cv2.absdiff(buf, cv2.medianBlur(buf, round(9 * scale) * 2 + 1)).max(axis=2)
    raw = np.maximum(raw, support)
    # Near arrowheads, the narrow-window difference can miss filled ink.
    # Use the wider local contrast for verification, never for dilation.
    votes = {}
    for radius, th, dash in [
        (4, 27, 0),
        (9, 31, 0),
        (13, 38, 0),
        (22, 34, 3),
        (12, 35, 3),
        (7, 48, 3),
        (9, 27, 1),
        (14, 40, 1),
        (5, 22, 1),
        (10, 26, 2),
    ]:
        for p in trial(image, boxes, raw, support, round(radius * scale), th, dash):
            votes.setdefault(frozenset((p["a"], p["b"])), []).append(p)
    old = {frozenset((p["a"], p["b"])) for p in paths}
    extra = [
        dict(v[0], confidence=0.72)
        for k, v in votes.items()
        if k not in old and len(v) >= 1
    ]
    return nodes, list(paths) + extra
