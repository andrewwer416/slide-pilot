"""Check whether a straight proposal follows one of many background gridlines."""

import cv2
import numpy as np


def _rules(image, scale):
    # Compare the center with both sides. A step in a color gradient or
    # at a panel edge only contrasts with one side.
    step = max(3, round(4 * scale))
    center = image[step:-step]
    contrast = cv2.min(
        cv2.absdiff(center, image[2 * step :]),
        cv2.absdiff(center, image[: -2 * step]),
    ).max(2)
    support = (contrast >= 10).mean(1)
    turns = np.flatnonzero(np.diff(np.r_[False, support > 0.32, False]))
    peaks = np.array(
        [
            lo + np.argmax(support[lo:hi])
            for lo, hi in zip(turns[::2], turns[1::2])
            if hi - lo <= max(5, 5 * scale)
        ]
    )
    if not 5 <= len(peaks) <= 96:
        return {}
    # Identify only rules participating in a sequence of five or more.
    # Permit unrelated lines between two consecutive rulings.
    valid = set()
    for j, first in enumerate(peaks[:-4]):
        for last in peaks[j + 4 :]:
            pitch = (last - first) / 4
            if not 14 * scale <= pitch <= 125 * scale:
                continue
            err = abs(np.linspace(first, last, 5)[:, None] - peaks)
            if err.min(1).max() <= max(1.6, 1.6 * scale):
                valid.update(peaks[err.argmin(1)])
    return {v + step: contrast[v] for v in valid}


def veto(image, paths):
    """Return positions of tentative straight routes explained by a crossing grid."""
    scale = max(image.size) / 1000
    tolerance = max(2, 2 * scale)
    tests = []
    for index, path in enumerate(paths):
        if not path.get("proposed") or len(path["path"]) != 2:
            continue
        a, b = np.asarray(path["path"]) * image.size - 0.5
        axis = np.argmin(abs(a - b))
        if abs(a[axis] - b[axis]) <= tolerance:
            tests.append((index, a, b, axis))
    if not tests or min(image.size) < 64:
        return set()
    rgb = np.asarray(image)
    rows = _rules(rgb, scale)
    if not rows:
        return set()
    cols = _rules(rgb.transpose(1, 0, 2), scale)
    if not cols:
        return set()
    bad = set()
    for index, a, b, axis in tests:
        match = [
            (x, v)
            for x, v in (cols, rows)[axis].items()
            if max(abs(x - a[axis]), abs(x - b[axis])) <= tolerance
        ]
        if len(match) != 1:
            continue
        _, line = match[0]
        lo, hi = sorted((round(a[1 - axis]), round(b[1 - axis])))
        margin = round(8 * scale)
        if hi - lo < 5 * margin:
            continue
        core = line[lo + margin : hi - margin]
        rest = np.r_[line[: max(0, lo - margin)], line[hi + margin :]]
        if len(rest) < 0.3 * len(line):
            continue
        # Require the same faint mark extending well outside the proposal.
        # Keep stronger connectors visibly superimposed on a rule.
        if (rest >= 10).mean() < 0.22 or (core >= 10).mean() < 0.70:
            continue
        strength = np.median(core)
        background = np.median(rest[rest >= 10])
        if strength < 70 and abs(strength - background) < max(14, 0.4 * background):
            bad.add(index)
    return bad
