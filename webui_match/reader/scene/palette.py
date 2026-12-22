"""Find the inks that account for long thin marks, allowing two different
inks to share the same pixel location at a crossing."""

import cv2
import numpy as np


def seeds(signal):
    ok = (signal > 48).astype(np.uint8)
    part = cv2.dilate(ok, np.ones((3, 3), np.uint8))
    votes = np.zeros(signal.shape, np.uint8)
    for theta in np.arange(10) * np.pi / 10:
        step = np.rint(
            np.arange(-10, 11)[:, None] * np.array([np.cos(theta), np.sin(theta)])
        ).astype(int)
        kernel = np.zeros((21, 21), np.float32)
        kernel[10 + step[:, 1], 10 + step[:, 0]] = 1.0
        score = cv2.filter2D(part, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        votes[(score >= 0.95 * kernel.sum()) & (ok != 0)] += 1
    support = (votes > 0) & (votes < 6)
    # Prefer the center of a confident stroke, away from its shoulders.
    y, x = np.nonzero(support)
    if not 25 < len(y) < 155000:
        return
    strength = signal[y, x].astype(float)
    local = cv2.distanceTransform(ok, cv2.DIST_L2, 3)[y, x]
    weights = np.minimum(2.1, local) ** 2 * (strength / 255.0)
    return x, y, weights
