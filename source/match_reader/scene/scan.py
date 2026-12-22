"""Test extra magnification levels at fixed physical positions.

These are hypotheses from the same drawing. Never use a vote between
levels as the sole reason to accept a connection.
"""

import cv2
import numpy as np

from . import bands, bank, decide


def measurements(rgb, boxes, scale, mode="generic", red=False):
    h, w = rgb.shape[:2]
    more = tuple(round(s * scale) for s in (w, h))
    view = cv2.resize(
        rgb, more, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )
    factors = np.array(more) / np.array([w, h])
    large = np.rint(np.array(boxes) * np.tile(factors, 2)).astype(int).tolist()
    if any(min(r - x, b - y) < 3 for x, y, r, b in large):
        return []

    def rescale(points):
        q = np.rint(np.array(points) / factors).astype(int)
        return np.clip(q, 0, [w - 1, h - 1]).tolist()

    out = []
    for e in decide.decide(bank.collect(view, large, mode, red)):
        line = rescale(e["path"])
        item = dict(e, path=line, scale=scale)
        if "spacing" in e:
            item["spacing"] = [round(t / scale, 2) for t in e["spacing"]]
        if e.get("under"):
            item["under"] = [rescale(k) for k in e["under"]]
        sample = bands.fit(rgb, line)
        if sample is not None:
            item["check"] = sample.describe()
        out.append(item)
    return out
