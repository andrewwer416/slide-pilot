"""Reconcile a pair of dashed strokes at an occluded or crowded mark."""

from math import dist

import numpy as np

from match_reader import geometry as g

from . import dotted, gapped, track


def boundaries(chains, pts, stats, inks):
    for i, chain in enumerate(chains):
        if len(chain) < 4:
            continue
        # A partly covered mark can belong to either side. Look back
        # one full pitch and test it from both partial sequences.
        size = stats[chain, 4]
        low = np.median(size) * 0.54
        for raw in (chain, chain[::-1]):
            arm = raw[:-1] if stats[raw[-1], 4] < low else raw
            if len(arm) < 4:
                continue
            xy = pts[arm]
            gaps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            step = float(np.median(gaps))
            if not 8 <= step <= 33 or np.median(abs(gaps / step - 1)) > 0.12:
                continue
            if min(gaps) < step * 0.48 or max(gaps) > step * 1.47:
                continue
            v = g.unit(*xy[-2:])
            if g.dot(v, g.unit(*xy[-3:-1])) < 0.78:
                continue
            color = np.median(inks[arm], axis=0)
            yield i, arm, xy[-1], v, step, color


def turn_at_rim(pitch, ids, points, stats, boxes, rounds):
    side = dotted.owner(points[ids[:3]], pitch, boxes, rounds)
    if side:
        return side
    tip = points[ids[0]]
    # The last mark can be oriented perpendicular to the previous one.
    # Inspect its own long axis before projecting across the elbow.
    _, _, width, height, _ = stats[ids[0]]
    axis = 1 if width < height else 0
    long = max(width, height)
    if long < 2.25 * min(width, height) or long < pitch * 0.37:
        return
    near = sorted(track.near(tip, boxes, rounds))
    if not near or len(near) > 1 and near[1][0] - near[0][0] < pitch * 0.65:
        return
    gap, k = near[0]
    if gap > long * 0.5 + 7:
        return
    x_left, t, r, b = boxes[k]
    x, y = tip
    d = g.unit(tip, (min(max(x, x_left), r), min(max(y, t), b)))
    if abs(d[axis]) < 0.91:
        return
    if g.dot(d, g.unit(points[ids[1]], tip)) < 0.12:
        return
    return gap, k


def through(mask, p, q, width):
    if track.crossmask(mask, p, q, width * 0.30):
        return True
    # A small surviving piece can displace the central point used for
    # this test. Look for a thin independent mark along an oblique axis
    # near the predicted missing center. Both sides need visible ink.
    center = (p + q) * 0.5
    radius = width * 0.12
    u = g.unit(p, q)
    angles = np.arange(1, 30) * np.pi / 30
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    perp = np.asarray([-u[1], u[0]])
    dirs = directions[np.abs(directions @ perp) > 0.56]
    t = np.arange(-14, 15)
    pts = (
        center
        + np.arange(-radius, radius + 0.9, 1.0)[:, None, None, None] * np.asarray(u)
        + dirs[None, :, None, :] * t[None, None, :, None]
    )
    x, y = np.rint(pts).astype(int).transpose(3, 0, 1, 2)
    if x.min() < 0 or y.min() < 0 or x.max() >= mask.shape[1] or y.max() >= len(mask):
        return False
    inside = mask[y, x] > 0
    return bool(
        np.any(
            (inside.sum(axis=2) >= 25)
            & (inside[:, :, 10:19].sum(axis=2) >= 8)
            & (inside[:, :, :7].sum(axis=2) >= 5)
            & (inside[:, :, -7:].sum(axis=2) >= 5)
        )
    )


def reconcile(parts, chains, mask, boxes, rounds, cut):
    """Require one interrupted mark witnessed by an independent
    crossing, or a physical mark exactly where both ends predict it."""
    pts, stats, colors = parts
    arms = list(boundaries(chains, pts, stats, colors))
    if not 2 <= len(arms) <= 164:
        return
    locs = np.stack([a[2] for a in arms])
    for j, (i, first, p, u, d, h) in enumerate(arms):
        metric = np.linalg.norm(locs - p, axis=1)
        for k in np.flatnonzero((metric < 2.35 * d) & (metric > 1.67 * d)):
            if k <= j:
                continue
            other, last, q, v, s, c = arms[k]
            if i == other or not 0.89 < s / d < 1.12 or np.max(abs(c - h)) > 34:
                continue
            direction = g.unit(p, q)
            if min(g.dot(u, direction), -g.dot(v, direction)) < 0.93:
                continue
            width = 0.5 * (d + s)
            if abs(dist(p, q) / width - 2) > 0.22:
                continue
            center = (p + q) / 2.0
            candidates = np.flatnonzero(
                (np.linalg.norm(pts - center, axis=1) < 0.22 * width)
                & (np.max(abs(colors - h), axis=1) < 32)
            )
            under = []
            ids = first + last[::-1]
            if len(ids) < 10:
                continue
            if (
                len(candidates) == 1
                and stats[candidates[0], 4] > np.median(stats[ids, 4]) * 0.6
            ):
                ids = first + [int(candidates[0])] + last[::-1]
                step = gapped.regular(
                    pts[ids], stats[ids, 2:4].max(axis=1), stats[ids, 4]
                )
            else:
                if not through(mask, p, q, width):
                    continue
                under = [np.rint([p, q]).astype(int).tolist()]
                # A single virtual midpoint is used only for the cadence
                # fit. The returned path explicitly reports the interruption.
                points = np.insert(pts[ids], len(first), center, axis=0)
                step = gapped.regular(
                    points, stats[ids, 2:4].max(axis=1), stats[ids, 4]
                )
            if not step:
                continue
            xyz = pts[ids]
            a = turn_at_rim(step, ids, pts, stats, boxes, rounds)
            b = turn_at_rim(step, ids[::-1], pts, stats, boxes, rounds)
            if not a or not b or a[1] == b[1]:
                continue
            if max(a[0], b[0]) > 1.68 * step or a[0] + b[0] > 2.55 * step:
                continue
            yield dict(
                i=a[1],
                j=b[1],
                path=np.rint(xyz).astype(int).tolist(),
                method="dash",
                dots=len(ids),
                pitch=round(step, 1),
                level=cut,
                under=under,
                spacing=[round(a[0], 1), round(b[0], 1)],
                rate=round(0.92 - (a[0] + b[0]) / (step * len(ids) * 2), 3),
            )
