"""Support the learned wire mask with thin contrast ridges in the original pixels."""

import cv2
import numpy as np


def contrast(rgb):
    # Either polarity, including isoluminant colored lines.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    a = cv2.morphologyEx(rgb, cv2.MORPH_TOPHAT, k)
    b = cv2.morphologyEx(rgb, cv2.MORPH_BLACKHAT, k)
    return np.maximum.reduce(cv2.split(cv2.max(a, b)))


def trace_mask(layers, rgb, threshold=68, rim=5, boost=True):
    wires, joints, cards, words, tips = layers
    body = cv2.morphologyEx(
        (cards > 172).astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)
    )
    n, index, stats, _ = cv2.connectedComponentsWithStats(body)
    text = np.bincount(index[words > 108], minlength=n)
    good = ((stats[:, 4] > 960) & (text > 86)) | (stats[:, 4] > 5250)
    good[0] = False
    body = good[index].astype(np.uint8)
    keep = cv2.dilate(body, np.ones((1 + rim * 2,) * 2, np.uint8))
    base = wires >= threshold
    if boost and rgb is not None:
        ridge = contrast(rgb)
        base = base | ((wires >= 5) & (ridge >= 24)) | ((wires >= 2) & (ridge > 64))
        base = base & ((ridge >= 8) | (wires > 155) | (joints >= 70) | (tips > 68))
    m = (base & ((keep == 0) | (tips > 130))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, idx, stats, _ = cv2.connectedComponentsWithStats(m)
    good = (np.maximum(stats[:, 2], stats[:, 3]) >= 18) & (stats[:, 4] >= 26)
    good[0] = False
    return good[idx].astype(np.uint8)
