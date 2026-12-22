"""Identify pasted diagrams even when the slide also contains native paths."""

import cv2
import numpy as np

from .decision import usable_native
from .labels import area, cover


def needs_image(paths, frames, layers, entries):
    if not paths:
        return True
    h, w = layers.shape[1:]
    bounds = (0, 0, w, h)
    images = [
        cover(b, bounds) for b in frames if area(cover(b, bounds)) > 0.075 * h * w
    ]
    if not images:
        return False
    # Check for wire pixels inside images, with text and filled shapes
    # excluded. A gradient backdrop alone should not compete with vectors.
    covered = np.zeros((h, w), np.uint8)
    for x, y, u, v in images:
        cv2.rectangle(covered, (x, y), (u, v), 1, -1)
    signal = (layers[0] > 166) & (covered > 0)
    furniture = cv2.dilate(
        np.maximum(layers[2], layers[3]), np.ones((15, 15), np.uint8)
    )
    signal &= furniture < 85
    total = np.count_nonzero(signal)
    if total < 140:
        return False
    native = np.zeros((h, w), np.uint8)
    for p in paths:
        for edge in p["edges"]:
            cv2.polylines(native, [np.int32(edge)], False, 1, 15)
    free = signal & (native == 0)
    unclaimed = np.count_nonzero(free)
    outside = sum(e.get("kind") != "native" for e in entries)
    if outside * 2 >= len(entries) and unclaimed > max(136, 0.075 * total):
        return True
    if unclaimed < max(500, 0.40 * total):
        return False
    active = sum(usable_native(p) for p in paths)
    return active < max(2, len(entries) * 0.29)


def independent(native, resources):
    """An edit may cover just one leg of an older raster wire.

    Require both editable ends to coincide with visible terminal positions
    in the composite. An elbow added on top of a screenshot is not a port.
    """
    from math import dist

    views = [
        [end["xy"] for p in r["paths"] if p["length"] >= 65 for end in p["ends"]]
        for k, r in resources.items()
        if k in ("sensitive", "standard", "strong", "ridges")
    ]

    def confirmed(point):
        return sum(any(dist(point, q) <= 13 for q in v) for v in views) >= 2

    keep = [
        p
        for p in native["paths"]
        if usable_native(p) and all(confirmed(end["xy"]) for end in p["ends"])
    ]
    return dict(native, paths=keep)
