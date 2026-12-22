"""Small repeated visual landmarks independent of the whole-page segmenter.

A circular mark is a hypothesis about a terminal, never a link. Near-circular
letters, bullets and diagram marks are all candidates at this stage.
"""

from collections import Counter
from math import dist

import cv2
import numpy as np


def _contours(gray):
    # An opening detaches attached hairlines. Raw contours also catch thin rings.
    kernels = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in (5, 9)}
    for level, sizes in ((142, (0, 5)), (190, (9,)), (212, (0, 9))):
        mask = cv2.compare(gray, level, cv2.CMP_LT)
        for k in sizes:
            m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernels[k]) if k else mask
            contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 18000:
                continue
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                if not 8 <= min(w, h) <= max(w, h) <= 136 or abs(w - h) > 0.17 * max(
                    w, h
                ):
                    continue
                if min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) < 4:
                    continue
                if not 0.63 < cv2.contourArea(c) / ((w - 1) * (h - 1)) < 0.90:
                    continue
                yield x + (w - 1) / 2, y + (h - 1) / 2, (w + h) / 4


def disks(rgb):
    """Measure repeated radii using the contrast all around the circumference."""
    coords = sorted(set(_contours(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))))
    if len(coords) < 3 or len(coords) > 2300:
        return []
    center = np.array(coords, np.float32)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False, dtype=np.float32)
    cs, sn = np.cos(angles), np.sin(angles)
    response = []
    for offset in (0.5, 0.80, 0.94, 1.02, 1.13, 1.32):
        r = center[:, 2:3] * offset
        x = np.rint(center[:, 0:1] + cs * r).astype(int).clip(0, rgb.shape[1] - 1)
        y = np.rint(center[:, 1:2] + sn * r).astype(int).clip(0, rgb.shape[0] - 1)
        response.append(rgb[y, x].astype(np.int16))
    # Verify a flat inner fill or outline against the surrounding surface.
    profile = np.stack(response)
    score = np.abs(profile[1:-1] - profile[-1]).max(axis=(0, 3))
    valid = (score >= 52).mean(axis=1)
    tone = np.median(profile[0], axis=1)
    solid = (np.abs(profile[0] - tone[:, None]).max(axis=2) < 40).mean(axis=1)
    outer = np.median(profile[-1], axis=1)
    flat = (solid > 0.81) & (np.abs(outer - tone).max(axis=1) > 60)
    quality = valid + 0.12 * flat + 0.0009 * np.minimum(185, np.median(score, axis=1))
    result = []
    for i in np.argsort(-quality - 0.002 * center[:, 2], kind="stable"):
        if valid[i] < 0.80:
            continue
        x, y, r = coords[i]
        if r < 10 and not flat[i]:
            continue
        if any(
            dist((x, y), (u, v)) < max(a, r) * 0.8 and min(a, r) > 0.52 * max(a, r)
            for u, v, a in result
        ):
            continue
        result.append((x, y, r))
        if len(result) > 240:
            return []
    return sorted(result, key=lambda p: (p[1], p[0]))


def centers(rgb):
    """Inscribed radii survive thick arrows attached to a dot."""
    ink = (rgb.min(axis=2) < 103).astype(np.uint8)
    if ink.mean() > 0.26:
        return []
    d = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    y, x = np.nonzero(
        (d >= 6) & (d <= 56) & (d >= cv2.dilate(d, np.ones((7, 7), np.uint8)))
    )
    if not 3 <= len(x) <= 1800:
        return []
    radius = d[y, x]
    arc = np.linspace(0, np.pi * 2, 64, endpoint=False)[None, :]

    def rim(offset):
        col = np.rint(x[:, None] + radius[:, None] * offset * np.cos(arc)).astype(
            np.int32
        )
        row = np.rint(y[:, None] + radius[:, None] * offset * np.sin(arc)).astype(
            np.int32
        )
        return ink[row.clip(0, len(ink) - 1), col.clip(0, ink.shape[1] - 1)]

    boundary = (1 - rim(1.21)).mean(axis=1)
    flat = (1 - rim(1.57)).mean(axis=1)
    seen = []
    for i in np.argsort(-boundary - flat * 0.5):
        if boundary[i] < 0.55 or flat[i] < 0.54:
            continue
        p = float(x[i]), float(y[i]), float(radius[i])
        if min(p[0], p[1], ink.shape[1] - p[0], len(ink) - p[1]) < p[2] * 1.8:
            continue
        if any(dist(v[:2], p[:2]) < max(v[2], p[2]) * 1.1 for v in seen):
            continue
        seen.append(p)
    return sorted(seen, key=lambda m: (m[1], m[0]))


def families(marks):
    """Partition by scale without assuming a particular number of items."""
    groups = []
    remaining = Counter(round(m[2]) for m in marks)
    while marks:
        radius = remaining.most_common(1)[0][0]
        near, far = [], []
        for mark in marks:
            (near if abs(mark[2] - radius) <= max(1.45, radius * 0.17) else far).append(
                mark
            )
        if 3 <= len(near) <= 56:
            groups.append(near)
        marks = far
        remaining = Counter(round(m[2]) for m in marks)
    return groups
