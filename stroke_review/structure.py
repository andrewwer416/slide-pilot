"""Veto links that are better explained by rules, frames or shared strokes."""

import cv2
import numpy as np


def contrast_grid(image):
    rgb = np.asarray(image)
    return cv2.absdiff(rgb, cv2.medianBlur(rgb, 9)).max(axis=2)


def supports(raw, xy):
    h, w = raw.shape
    x, y = np.rint(xy).astype(int).T
    return (
        (x >= 0)
        & (y >= 0)
        & (x < w)
        & (y < h)
        & (raw[y.clip(0, h - 1), x.clip(0, w - 1)] >= 32)
    )


def extends(raw, p, q, scale, distance):
    """Test whether the same thin mark runs well past a masked contact."""
    delta = p - q
    unit = delta / max(1, np.linalg.norm(delta))
    normal = np.array([-unit[1], unit[0]])
    xy = p + unit * np.arange(round(scale * 4), round(scale * distance) + 1)[:, None]
    return any(
        supports(raw, xy + offset * normal).mean() >= 0.90 for offset in range(-2, 3)
    )


def rail(raw, p, q, scale):
    """Look for long parallel rules across the same horizontal or vertical span."""
    step = q - p
    span = np.linalg.norm(step)
    if span < 90 * scale or min(abs(step)) > 3 * scale:
        return False
    unit = step / span
    normal = np.array([-unit[1], unit[0]])
    # Search in the coordinate system of the page so that narrow rectangular
    # borders and chart axes still align after the link fit drifts by a pixel.
    if abs(unit[1]) < 0.1:
        normal = np.array([0.0, 1.0])
        q = np.array([q[0], p[1]])
    else:
        normal = np.array([1.0, 0.0])
        q = np.array([p[0], q[1]])
    xy = np.linspace(p, q, 72)[2:-2]
    offsets = np.arange(round(8 * scale), round(110 * scale))
    test = xy + np.r_[-offsets, offsets][:, None, None] * normal
    marks = supports(raw, test).mean(axis=0) > 0.94
    if not np.any(marks):
        return False
    shifts = np.r_[-offsets, offsets][marks]
    # A heading underline may run across the whole slide. Require
    # either repeated rails or a rail ending where this route ends.
    if np.ptp(shifts) > 7 * scale:
        return True
    for shift in shifts:
        a, b = np.array([p, q]) + shift * normal
        if not (extends(raw, a, b, scale, 16) or extends(raw, b, a, scale, 16)):
            return True
    return False


def suspect(raw, path, indexed, *, gradual=None):
    scale = max(raw.shape) / 1000
    points = np.asarray(path["path"]) * raw.shape[::-1] - 0.5
    for name, i, j in (("a", 0, 1), ("b", -1, -2)):
        box = indexed[path[name]]["box"]
        if (
            min((box[2] - box[0]) * raw.shape[1], (box[3] - box[1]) * raw.shape[0])
            >= 28 * scale
        ):
            if extends(raw, points[i], points[j], scale, 22):
                return True
    if len(points) == 2 and rail(raw, *points, scale):
        return True
    for p, q, r, s in zip(points, points[1:], points[2:], points[3:]):
        if min(np.linalg.norm(a - b) for a, b in ((p, q), (r, s))) < 16 * scale:
            continue
        if np.linalg.norm(r - q) > 55 * scale:
            continue
        if gradual is not None and gradual(p, q, r, s):
            continue
        if extends(raw, q, r, scale, 16) and extends(raw, r, q, scale, 16):
            return True
    return False
