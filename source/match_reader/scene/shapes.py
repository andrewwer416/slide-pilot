"""Measure a corner where a circle and rectangle disagree."""

import cv2
import numpy as np


def support(rgb, boxes, extent=False):
    if not boxes:
        return []
    b = np.asarray(boxes, float)
    centers = (b[:, 2:] + b[:, :2]) * 0.5
    radius = (b[:, 2:] - b[:, :2]) * 0.5
    a = np.arange(64) * np.pi / 32.0
    normals = np.stack((np.sin(a), np.cos(a)), axis=-1)
    diagonal = np.max(np.abs(normals), axis=1) < 0.85
    axis = np.max(np.abs(normals), axis=1) > 0.94

    def scores(rectangle):
        angles = (
            normals / np.max(np.abs(normals), axis=-1, keepdims=True)
            if rectangle
            else normals
        )
        loc = (
            centers[:, None, None]
            + (radius[:, None, None] + np.arange(-5, 6)[None, :, None, None]) * angles
        )
        x = loc[..., 0].reshape(-1, len(a))
        y = loc[..., 1].reshape(-1, len(a))
        channels = cv2.remap(
            rgb,
            x.astype("f"),
            y.astype("f"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        values = channels.astype(float).reshape(len(boxes), -1, len(a), 3)
        gradients = np.abs(values[:, 2:] - values[:, :-2]).max(axis=-1)
        if extent:
            evidence = (gradients.max(axis=1) >= 14).reshape(len(boxes), 8, 8)
            return evidence.mean(axis=(1, 2)), (evidence.mean(axis=2) >= 0.45).sum(
                axis=1
            )
        grades = (gradients / 85).clip(0, 1)
        overall = np.max(grades[:, 2:-2], axis=1)
        return overall[:, diagonal].mean(axis=1), overall[:, axis].mean(axis=1)

    disc, main = scores(False)
    if extent:
        return [(float(v), int(n)) for v, n in zip(disc, main)]
    rect, edge = scores(True)
    return [
        (round(c, 3), round(r, 3), round(m, 3)) for c, r, m in zip(disc, rect, main)
    ]
