"""Separate differently colored wires even when their pixels overlap."""

import cv2
import numpy as np

from .geometry import ink_paths
from .mask import contrast


def dominant(hue, spread, wire):
    samples = (spread > 36) & (wire > 95)
    counts = np.bincount(hue[samples], minlength=180)
    threshold = max(255.0, float(counts.sum()) * 0.052)
    for _ in range(5):
        peaks = sum(np.roll(counts, i) for i in range(-5, 6))
        k = int(peaks.argmax())
        if peaks[k] < threshold:
            break
        d = np.abs(np.arange(180) - k)
        group = np.minimum(d, 180 - d)
        indices = group <= 8
        k = round(
            (
                k
                + float(np.dot(np.arange(-8, 9), counts[(np.arange(-8, 9) + k) % 180]))
                / max(1, sum(counts[indices]))
            )
            % 180
        )
        counts[group <= 16] = 0
        yield k


def connect(mask, allow):
    filled = mask.copy()
    for n in (9, 17):
        for theta in np.arange(0, np.pi, np.pi / 12):
            d = np.rint((n - 1) / 2 * np.array([np.cos(theta), np.sin(theta)])).astype(
                int
            )
            r = (n - 1) // 2
            k = np.zeros((n, n), np.uint8)
            cv2.line(k, tuple(r - d), tuple(r + d), 1, 1)
            filled |= cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return filled & allow


def paths_by_color(rgb, layers):
    wire, joins, cards, words, arrows = layers
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    channels = cv2.split(rgb)
    spread = np.maximum.reduce(channels) - np.minimum.reduce(channels)
    colors = list(dominant(hue, spread, wire))
    if not colors:
        return []
    ridge = contrast(rgb)
    routes = []
    for k in colors:
        d = np.abs(hue.astype(np.int16) - k)
        similar = (np.minimum(d, 180 - d) < 12) & (spread >= 20)
        support = similar & (wire >= 14) & (ridge > 10) & (words < 175)
        # A broad saturated background is not a path.
        if support.sum() < 190 or support.mean() > 0.043:
            continue
        ys, xs = np.nonzero(support)
        if len(ys) < 200:
            continue
        a, b = max(0, int(xs.min()) - 15), max(0, int(ys.min()) - 15)
        c, f = min(w, int(xs.max()) + 16), min(h, int(ys.max()) + 16)
        roi = np.s_[b:f, a:c]
        mask = support[roi].astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        allow = cv2.dilate(
            (wire[roi] > 8).astype(np.uint8), np.ones((11, 11), np.uint8)
        )
        allow[cards[roi] > 192] = 0
        mask = connect(mask, allow)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, idx, stats, _ = cv2.connectedComponentsWithStats(mask)
        large = (np.maximum(stats[:, 2], stats[:, 3]) >= 73) & (stats[:, 4] > 106)
        large[0] = False
        if not large.any():
            continue
        full = np.zeros_like(wire)
        full[roi] = large[idx]
        aux = layers.copy()
        aux[1] = np.where(similar, joins, 0)
        for route in ink_paths(aux, rgb=rgb, precomputed=full):
            if route["length"] < 90:
                continue
            route["hue"] = int(k)
            routes.append(route)
    return routes
