"""Infer how far a diagram's strokes stop short of repeated markers.

Only geometry is transferred between sites. Every pair is tested on its own
pixels. A rule for a target cannot be inferred from that target's two tips.
"""

from itertools import combinations
from math import dist
from statistics import median

import numpy as np

from . import filaments


def lanes(marks, ax):
    """Two parallel banks of evenly aligned, similarly sized markers."""
    axis = 1 - ax
    emitted = set()
    for x in marks:
        r = x[2]
        group = sorted(
            (
                i
                for i, m in enumerate(marks)
                if abs(m[ax] - x[ax]) < max(3, 0.57 * r)
                and abs(m[2] - r) < max(1.5, 0.18 * r)
            ),
            key=lambda i: marks[i][axis],
        )
        if len(group) < 2:
            continue
        current = []
        for i in group:
            if current and marks[i][axis] - marks[current[-1]][axis] > 17 * r:
                if len(current) >= 2:
                    emitted.add(tuple(current))
                current = []
            current.append(i)
        if len(current) >= 2:
            emitted.add(tuple(current))
    keep = []
    for ids in sorted(emitted, key=lambda row: (-len(row), row)):
        if len(ids) > 20 or any(set(ids) <= set(e) for e in keep):
            continue
        radius = median(marks[i][2] for i in ids)
        pitch = np.diff([marks[i][axis] for i in ids])
        if pitch.min() < 3.5 * radius or pitch.max() > 2.5 * pitch.min():
            continue
        keep.append(ids)
    return keep


def proposals(marks):
    for ax in (0, 1):
        for g, h in combinations(lanes(marks, ax), 2):
            if max(len(g), len(h)) < 3 or set(g) & set(h):
                continue
            if marks[g[0]][ax] > marks[h[0]][ax]:
                g, h = h, g
            span = marks[h[0]][ax] - marks[g[0]][ax]
            radii = [marks[i][2] for i in g + h]
            r = median(radii)
            if not (10 * r < span < 110 * r and max(radii) - min(radii) < 0.38 * r):
                continue
            q = 1 - ax
            if (
                max(marks[g[0]][q], marks[h[0]][q])
                > min(marks[g[-1]][q], marks[h[-1]][q]) + r
            ):
                continue
            yield ax, g, h, span, r


def tip_sample(marks, i, ax, side, segments, span):
    """Look for observed endpoints at a repeatable offset from this marker."""
    m = marks[i]
    r = m[2]
    delta = side * (segments[:, ax] - m[ax])
    near = (
        (np.abs(segments[:, 1 - ax] - m[1 - ax]) < max(5, 0.62 * r))
        & (delta > 1.35 * r)
        & (delta < min(7 * r, span * 0.31))
    )
    forward = side * (segments[:, 2 + ax] - segments[:, ax])
    ids = np.where(near & (forward > max(11, span * 0.045)))[0]
    if not ids.size:
        return
    return float(np.min(delta[ids]))


def first_ink(rgb, mark, ax, side, span, tip):
    """Where does ink first appear across the gap outside a terminal?

    A long diagonal shaft sometimes ends in an arrowhead whose sides are
    too short to register as line segments. Measure the cap itself.
    """
    x, y, r = mark
    d = min(round(r * 7.5), round(0.33 * span))
    u = round(r * 1.28)
    s = max(4, round(r * 0.75))
    if ax:
        x, y = y, x
        rgb = rgb.transpose(1, 0, 2)
    x, y = round(x), round(y)
    left, right = sorted((x + u * side, x + d * side))
    if not (0 <= left < right < rgb.shape[1] and s <= y < rgb.shape[0] - s):
        return tip
    local = rgb[y - s : y + s + 1, left : right + 1].astype(np.int16)
    if side < 0:
        local = local[:, ::-1]
    paper = np.median(local.reshape(-1, 3), axis=0)
    excursion = np.abs(local - paper).max(axis=2)
    cutoff = max(40, np.quantile(excursion, 0.95) * 0.42)
    ink = (excursion > cutoff).sum(axis=0)
    present = np.flatnonzero((ink[:-2] > 0) & (ink[1:-1] > 0) & (ink[2:] > 0))
    if not len(present):
        return tip
    onset = int(present[0])
    if tip is not None and tip < u + onset - 1:
        return tip
    if tip is None and np.count_nonzero(ink[onset : onset + round(r * 2)]) < r:
        return
    return u + onset + min(2.0, r * 0.19)


def learn(samples, i, j, r):
    # A short end cap can be formed from two sides of a shaft. Count
    # independent neighboring markers, not the number of detected sides.
    other = [x for k, x in samples.items() if k not in (i, j) and x is not None]
    if len(other) < 2:
        return
    offset = median(other)
    peers = [x for x in other if abs(x - offset) < max(3.2, 0.55 * r)]
    if len(peers) < 2:
        return
    return median(peers)


def _position(mark, ax, amount):
    p = list(mark[:2])
    p[ax] += amount
    return p


def corroborate(samples, i, j, r):
    """Prefer visible tips, check for a loose end and retain peers as a backup."""
    measured = [samples[k] for k in (i, j) if samples[k] is not None]
    prior = learn(samples, i, j, r)
    if not measured:
        return prior
    local = median(measured)
    if prior is None:
        return local
    if abs(local - prior) > max(5, 0.80 * r):
        return prior
    return (0.65 * local + 0.35 * prior) if len(measured) == 2 else prior


def inspect(rgb, marks, segments, rule=corroborate):
    """Test each partner with its own predicted contacts and pixel evidence."""
    boards = []
    effort = 0
    for ax, g, h, span, r in proposals(marks):
        samples = {
            i: tip_sample(marks, i, ax, 1 if i in g else -1, segments, span)
            for i in g + h
        }
        if sum(e is not None for e in samples.values()) < 3:
            continue
        samples = {
            i: first_ink(rgb, marks[i], ax, 1 if i in g else -1, span, x)
            for i, x in samples.items()
        }
        links = []
        for i in g:
            for j in h:
                d = rule(samples, i, j, r)
                if d is None:
                    continue
                effort += 1
                if effort > 480:
                    return []
                p = _position(marks[i], ax, d)
                q = _position(marks[j], ax, -d)
                # Merged arrowheads can themselves appear as small blobs.
                others = [
                    m
                    for k, m in enumerate(marks)
                    if k not in (i, j)
                    and min(dist(m[:2], z) for z in (p, q)) > max(1.6 * r, 1.5 * m[2])
                ]
                if filaments.blocked(p, q, others):
                    continue
                obs = filaments.support(
                    rgb,
                    p,
                    q,
                    width=min(9, max(6, round(0.33 * r))),
                    trim=min(8, round(0.4 * r)),
                )
                if not obs:
                    continue
                if max(dist(pt, z) for pt, z in zip((p, q), obs["ends"])) > max(
                    6, 0.45 * r
                ):
                    continue
                obs["clearance"] = round(d, 2)
                links.append((i, j, obs))
        if len(links) >= 2:
            boards.append((g, h, ax, samples, links))
    return boards
