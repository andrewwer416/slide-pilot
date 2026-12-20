"""Distinguish the stroke of an oval enclosure from its centered label."""

import cv2
import numpy as np


def refine(image, nodes):
    if not any(n.get("bare") for n in nodes):
        return nodes
    scale = max(image.size) / 1000
    rect = np.array([n["box"] for n in nodes]) * (image.size * 2)
    cx, cy = (0.5 * (rect[:, :2] + rect[:, 2:])).T
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours(
        cv2.Canny(gray, 30, 90), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    if len(contours) > 6000:
        return nodes
    updated = list(nodes)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (
            24 * scale <= h <= 200 * scale and 1.08 * h <= w <= min(6 * h, 365 * scale)
        ):
            continue
        if not 0.70 * w * h < cv2.contourArea(c) < 0.846 * w * h:
            continue
        inside = np.flatnonzero((cx >= x) & (cx < x + w) & (cy >= y) & (cy < y + h))
        if len(inside) != 1:
            continue
        j = inside[0]
        n = nodes[j]
        if not n.get("preferred") or not n.get("bare"):
            continue
        if abs(cx[j] - x - 0.5 * w) > 0.12 * w or abs(cy[j] - y - 0.5 * h) > 0.15 * h:
            continue
        a, t, r, b = rect[j]
        if not (w * 0.18 < r - a < w * 0.90 and b - t < 0.80 * h):
            continue
        radial = np.linalg.norm(
            (c[:, 0] - [x + w * 0.5, y + h * 0.5]) / [w * 0.5, h * 0.5], axis=1
        )
        if np.percentile(abs(radial - 1), 93) > max(0.045, 3 / h):
            continue
        box = [
            x / image.width,
            y / image.height,
            (x + w) / image.width,
            (y + h) / image.height,
        ]
        updated[j] = dict(n, box=box, context=box, bare=False, oval=True)
    return updated
