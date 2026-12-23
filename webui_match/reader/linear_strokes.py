"""Verify a straight shaft despite compression rings and accidental tiny branches."""

from math import dist

import cv2
import numpy as np


def side_branch(ridge, ends, witnesses=(), joints=None):
    """A sustained, one-sided arm is a T. X crossings continue on both sides."""
    a, b = np.asarray(ends, dtype=np.float32)
    axis = (b - a) / dist(a, b)
    normal = axis[::-1] * [1, -1]
    across = np.r_[-54:-8, 9:55]
    start = np.arange(-3, dist(a, b) + 4)
    grid = a + start[None, :, None] * axis + across[:, None, None] * normal
    arms = cv2.remap(ridge, grid.astype(np.float32), None, cv2.INTER_LINEAR)
    # Allow the position of the perpendicular stroke to vary by two pixels.
    hist = cv2.dilate(arms, np.ones((1, 5), np.uint8))
    left, right = [(side >= 8).mean(axis=0) for side in np.split(hist, 2)]
    one_sided = (np.maximum(left, right) > 0.88) & (np.minimum(left, right) < 0.24)
    # Include the ends. A frame corner or an elbow that turns here
    # is not an arrival at a nearby name. Panel interiors are masked.
    if not np.any(one_sided):
        return False
    # At an oblique X the two arms enter different columns in the
    # perpendicular strip. Only discount those columns when another
    # independently grounded shaft crosses here and extends on both sides.
    for pair in witnesses:
        u, v = np.asarray(pair, dtype=np.float32)
        p, q = np.dot(u - a, normal), np.dot(v - a, normal)
        if (
            min(p, q) > -54
            or max(p, q) < 54
            or abs(np.dot(v - u, axis)) > 0.34 * dist(u, v)
        ):
            continue
        xy = u + (v - u) * p / (p - q)
        s = np.dot(xy - a, axis)
        if not 54 <= s <= dist(a, b) - 54:
            continue
        x, y = map(round, xy)
        if joints is not None and np.any(
            joints[max(0, y - 7) : y + 8, max(0, x - 7) : x + 8] >= 110
        ):
            continue
        one_sided[np.abs(start - s) <= 14] = False
    return bool(one_sided.any())


def balanced(rgb, ends):
    """Check the background and the dominant local stroke in a straight strip.

    JPEG halos can supply a second edge alongside a shadow, a filled shape
    or even the blank half of an offset stroke. Use a wider sample of the
    unmasked colors. Both sides should return to similar local backgrounds.
    """
    a, b = np.asarray(ends, np.float32)
    axis = (b - a) / dist(a, b)
    normal = axis[::-1] * [1, -1]
    along = np.arange(6, dist(a, b) - 5)
    grid = a + along[:, None, None] * axis + np.arange(-16, 17)[None, :, None] * normal
    strip = cv2.remap(
        rgb,
        grid.astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    left = strip[:, 4:10].mean(axis=1)
    right = strip[:, 23:29].mean(axis=1)
    height = np.abs(strip - (left + right)[:, None, :] * 0.5).max(axis=2)
    crest = height[:, 13:20].max(axis=1)
    difference = np.abs(left - right).max(axis=1)
    if np.median(difference) > max(4, 0.65 * np.median(crest)):
        return False
    if (difference > np.maximum(18, crest * 0.64)).mean() > 0.20:
        return False
    if (height.max(axis=1) > np.maximum(24, 2 * crest)).mean() > 0.16:
        return False
    # A short blank run may retain a faint compression echo. Compare
    # against shoulders on both sides, so a gradual fade cannot count as a cut.
    shoulders = np.lib.stride_tricks.sliding_window_view(crest, 39)
    reference = np.minimum(
        np.median(shoulders[:, :12], axis=1), np.median(shoulders[:, -12:], axis=1)
    )
    cut = (reference >= 14) & (shoulders[:, 19] < 0.27 * reference)
    return not np.any(np.convolve(cut.astype(int), np.ones(3, dtype=int), "valid") == 3)


def faint_band(rgb, ends):
    """Require a coherent color change along a faint, fitted centerline.

    Measure the return to the local background on both sides. The same
    channel and polarity must persist in every short window. A faint JPEG
    ripple at a gap cannot borrow support from a different color channel.
    """
    a, b = np.asarray(ends, np.float32)
    if dist(a, b) < 220:
        return False
    axis = (b - a) / dist(a, b)
    normal = axis[::-1] * [1, -1]
    along = np.arange(5, dist(a, b) - 4)
    grid = a + along[:, None, None] * axis + np.arange(-12, 13)[None, :, None] * normal
    strip = cv2.remap(
        rgb,
        grid.astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    left, right = strip[:, :6].mean(axis=1), strip[:, -6:].mean(axis=1)
    core = strip[:, 10:15]
    strength = np.abs(core - ((left + right) / 2)[:, None, :]).max(axis=(1, 2))
    if np.median(strength) > 24:
        return False
    for sign in (1, -1):
        delta = (sign * core).max(axis=1) - np.maximum(sign * left, sign * right)
        steady = ((delta >= 2).mean(axis=0) > 0.88) & (np.median(delta, axis=0) >= 6)
        for i in np.flatnonzero(steady):
            # The broad flank of a pale shadow stays much closer to
            # the center color than the background on its other side.
            if np.median(np.abs(left[:, i] - right[:, i])) > 0.65 * np.median(
                delta[:, i]
            ):
                continue
            samples = np.lib.stride_tricks.sliding_window_view(delta[:, i], 9)
            if (
                samples.mean(axis=1).min() >= 2.5
                and (samples >= 3).sum(axis=1).min() >= 3
            ):
                return True
    return False


def _band(a, t, low, high, depth, shape):
    z = np.arange(np.floor(low), np.ceil(high) + 1)
    n = t[::-1] * [1, -1]
    points = a + z[:, None, None] * t + np.arange(-depth, depth + 1)[None, :, None] * n
    x, y = np.rint(points).astype(np.int32).T
    return z, points, x.clip(0, shape[1] - 1), y.clip(0, shape[0] - 1)


def _fit(p, q, ridge, edges, blocked, active, level):
    """Refine the stroke center on its connected run of near-axis support."""
    a = np.array(p, dtype=float)
    low, high = 0.0, dist(p, q)
    t = (q - a) / high
    for _ in range(2):
        reach = 0.9 * (high - low)
        s, points, x, y = _band(a, t, low - reach, high + reach, 4, ridge.shape)
        ink = active[y, x]
        mid = (low + high) / 2
        ids = np.flatnonzero(ink.any(axis=0))
        if len(ids) < 120:
            return
        spans = np.split(ids, np.flatnonzero(np.diff(ids) > 6) + 1)
        section = next((v for v in spans if s[v[0]] <= mid <= s[v[-1]]), None)
        if section is None or len(section) < 120:
            return
        # Fit the center of the stroke, not its two outlines. A robust
        # fit reduces the influence of a crossing or compression artifacts.
        weight = (np.minimum(ridge[y, x][:, section], 30) * ink[:, section]).T ** 1.4
        center = (points[section] * weight[:, :, None]).sum(axis=1) / weight.sum(
            axis=1
        )[:, None]
        v = cv2.fitLine(center.astype("f"), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
        t, a = v[:2], v[2:]
        low, high = sorted((center[[0, -1]] - a) @ t)
    if high - low < 190:
        return
    s, _, x, y = _band(a, t, low, high, 3, ridge.shape)
    # At an oblique arrival one side of the strip can stay outside
    # the panel several pixels longer than the fitted center. Stop at
    # the rim. Never skip an obstruction in the middle of the shaft.
    clear = np.flatnonzero(~blocked[y[3], x[3]])
    if (
        len(clear) < 180
        or clear[0] > 12
        or len(s) - 1 - clear[-1] > 12
        or np.diff(clear).max() > 1
    ):
        return
    if len(clear) < len(s):
        low, high = s[clear[[0, -1]]]
        x, y = x[:, clear], y[:, clear]
    valid = ~blocked[y, x]
    peak = np.where(valid, ridge[y, x], 0)
    if (peak[2:5].max(axis=0) >= level).mean() < 0.85:
        return
    # A long vote in itself can bridge a blank interval. Test both
    # signals on the whole shaft, including the two approaches.
    for support in ((peak >= level).any(axis=0), (edges[y, x] & valid).any(axis=0)):
        if (
            support.mean() < 0.90
            or np.diff(np.r_[-1, np.flatnonzero(support), len(support)]).max() > 7
        ):
            return
    return [np.rint(a + s * t).astype(int).tolist() for s in (low, high)]


def extract(edge, ridge, blocked, *, weak_rgb=None):
    """A Hough vote proposes a direction, never a connection.

    Search only a narrow strip about that direction. Reject every proposal
    without sustained, co-located edge and ridge support and two measured
    contacts. Work is bounded even on a densely textured page.
    """
    edges = edge >= 40
    level = 5 if weak_rgb is None else 2
    active = (
        (ridge >= level)
        & ~blocked
        & (cv2.dilate(edges.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    )
    if not 150 <= np.count_nonzero(active) <= 0.075 * active.size:
        return
    votes = cv2.HoughLinesP(
        active.astype("uint8"), 1, np.pi / 900, 55, minLineLength=140, maxLineGap=7
    )
    if votes is None or len(votes) > 340:
        return
    accepted = []
    for v in sorted(votes[:, 0, :], key=lambda v: -dist(v[:2], v[2:]))[:96]:
        p, q = v.reshape(2, 2)
        # Two disjoint links can lie on the same infinite line. Suppress
        # repeated votes only inside an already measured segment.
        if any(
            max(abs((v.reshape(2, 2) - a) @ n)) < 4
            and max(dist(x, y) for x in (p, q) for y in (a, b)) <= length + 6
            for a, b, n, length in accepted
        ):
            continue
        ends = _fit(p, q, ridge, edges, blocked, active, level)
        if not ends:
            continue
        if weak_rgb is not None and not faint_band(weak_rgb, ends):
            continue
        a, b = np.array(ends)
        t = (b - a) / dist(a, b)
        accepted.append((a, b, t[::-1] * [1, -1], dist(a, b)))
        yield dict(
            length=dist(a, b),
            edges=[ends],
            ends=[dict(xy=p, axis=axis, tip=0) for p, axis in zip(ends, (t, -t))],
            blocked=False,
            dots=[],
        )
