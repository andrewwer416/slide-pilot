"""Confirm ownership of a measured terminal outside a printed caption.

A narrow symbol can disappear from the picture mask. A wide strip can
have many captions inside one mask. Use local ink and the other subjects
to verify each case, without predicting which subjects should be linked.
"""

import cv2
import numpy as np

from . import caption_strips
from .labels import center, contains, dimension


def _icon(rgb, box, sign):
    """Find one compact picture just above or below the printed name."""
    x, y, u, b = box
    h = b - y
    if not 9 <= h <= 60 or not 0.85 * h <= u - x <= 9.8 * h:
        return
    cx = round((u + x) / 2)
    edge = b if sign == 1 else y
    pad = round(h * 4.7)
    if cx - pad < 0 or cx + pad > rgb.shape[1]:
        return
    stop = min(round(7.7 * h), len(rgb) - edge if sign == 1 else edge)
    if stop < 3 * h:
        return
    band = rgb[edge + sign * np.arange(stop), cx - pad : cx + pad].astype("f")
    paper = np.median(np.concatenate([band[:, :h], band[:, -h:]], axis=1), axis=1)
    contrast = np.max(np.abs(band - paper[:, None, :]), axis=2)
    k = max(3, int(h * 0.22) | 1)
    kernel = np.ones((k, k), np.uint8)
    solid = cv2.morphologyEx(np.uint8(contrast > 31), cv2.MORPH_OPEN, kernel)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    if n > 40:
        return
    found = []
    for i, (a, t, w, d, num) in enumerate(stats[1:].tolist(), 1):
        if not (
            0.17 * h < t < 1.33 * h
            and 1.55 * h <= w < 7.3 * h
            and 1.78 * h <= d < 6.8 * h
            and min(a, 2 * pad - a - w, stop - t - d) >= 2
            and abs(a + 0.5 * w - pad) < 0.23 * w
            and num >= 0.24 * w * d
        ):
            continue
        middle = labels[t : t + d, pad - 4 : pad + 5] == i
        if middle.any(axis=1).mean() <= 0.70:
            continue
        first, last = edge + sign * t, edge + sign * (t + d - 1)
        found.append(
            [cx - pad + a, min(first, last), cx - pad + a + w, max(first, last)]
        )
    if len(found) == 1:
        return found[0]


def pictures(rgb, lines):
    """Require several distinct, similarly captioned pictures on this side."""
    for sign in (-1, 1):
        found = {}
        for i, line in enumerate(lines):
            box = _icon(rgb, line["box"], sign)
            if box is not None and not any(
                contains(box, center(other["box"]), 3) for other in lines
            ):
                found[i] = box
        if len(found) < 3:
            continue
        for i, box in found.items():
            size = dimension(box)
            peers = [
                j
                for j, other in found.items()
                if max(abs(np.divide(dimension(other), size) - 1)) < 0.32
                and lines[i].get("role") == lines[j].get("role")
            ]
            if len(peers) >= 3 and not any(
                i != j and contains(other, center(box)) for j, other in found.items()
            ):
                yield i, sign, box


def interior_breaks(rgb, lines, rows):
    """A blank *inside* a repeated icon says nothing about the stroke outside it.

    Keep the break as a veto unless a separate, complete path starts on
    this same icon's outer edge. Never extend the path through the blank.
    """
    gaps = {
        row["a"]: row["gap"]
        for row in rows
        if row.get("rejection") == "visible break"
        and row.get("reason") == "unconnected"
        and row.get("b") is None
        and not row.get("open_trace")
        and isinstance(row.get("gap"), (tuple, list))
        and len(row["gap"]) == 2
    }
    if not gaps:
        return {}
    inside = {}
    for i, _, box in pictures(rgb, lines):
        if i in gaps and all(contains(box, pt, -5) for pt in gaps[i]):
            inside[i] = box
    return inside


def columns(rgb, lines):
    """Find separate landings at a vertical rim with a column of names."""
    if len(lines) < 4:
        return
    view = np.ascontiguousarray(rgb.transpose(1, 0, 2))
    for x, t, r, b in caption_strips.boundaries(view, column=True):
        field = [t, x, b, r]
        labels = [
            i
            for i, row in enumerate(lines)
            if contains(field, center(row["box"]))
            and dimension(row["box"])[0] < 0.86 * (b - t)
        ]
        if len(labels) < 4:
            continue
        points = set(caption_strips.arrivals(view, [[x, t, r, b]]))
        for side in (t, b):
            group = {}
            for i in labels:
                box = lines[i]["box"]
                y = center(box)[1]
                h = dimension(box)[1]
                on = [px for px, py in points if py == side and abs(y - px) <= 0.58 * h]
                if not on or any(
                    abs(center(lines[j]["box"])[1] - y) < 2.2 * h
                    for j in labels
                    if j != i
                ):
                    continue
                group[i] = on
            if len(group) >= max(3, 0.55 * len(labels)):
                for i, on in group.items():
                    yield i, field, side, on


def attach(tip, icons, strips):
    """The actual end must reach the outward edge, pointing into the object."""
    x, y = tip["xy"]
    dx, dy = tip["axis"]
    hits = []
    for i, sign, box in icons:
        w, h = dimension(box)
        edge = box[3] if sign > 0 else box[1]
        if (
            sign * dy > 0.95
            and -2 <= (y - edge) * sign <= min(9, 0.15 * h)
            and abs(x - center(box)[0]) <= min(13, 0.17 * w)
        ):
            hits.append((i, box))
    for i, field, side, positions in strips:
        sign = -1 if side == field[0] else 1
        if (
            sign * dx > 0.95
            and -2 <= (x - side) * sign <= 9
            and min(abs(y - py) for py in positions) <= 5
        ):
            hits.append((i, field))
    if len(hits) == 1:
        tip["terminal_surface"] = hits[0]
