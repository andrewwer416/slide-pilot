"""Recover straight hairlines from source pixels, including at crossings.

A detected edge is a proposal. We check the middle and both ends on the
original RGB image. A parallel edge on a panel boundary has no return to the
surrounding colour on its other side, so fails the bilateral contrast test.
"""

from math import dist

import cv2
import numpy as np


def segments(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if detected is None:
        return np.empty((0, 4), np.float32)
    lines = detected.reshape(-1, 4)
    long = lines[np.hypot(*(lines[:, :2] - lines[:, 2:]).T) >= 14]
    if len(long) > 2400:
        return np.empty((0, 4), np.float32)
    return np.concatenate((long, long[:, [2, 3, 0, 1]]))


def read(rgb, start, end, *, width=4, extra=0, profile=False):
    """Subpixel measurements on both sides of the proposed centerline."""
    d = dist(start, end)
    if d < 8:
        return None
    ux, uy = (end[0] - start[0]) / d, (end[1] - start[1]) / d
    s = np.linspace(-extra, d + extra, round(d) + 2 * extra + 1, dtype=np.float32)[
        :, None
    ]
    lateral = np.arange(-width - 5, width + 6, dtype=np.float32)[None, :]
    color = cv2.remap(
        rgb,
        start[0] + s * ux - lateral * uy,
        start[1] + s * uy + lateral * ux,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.int16)
    if profile:
        return color
    left = color[:, :-10]
    right = color[:, 10:]
    ink = color[:, 5:-5]
    # On a sloping background require the two excursions to have the
    # same sign within one channel. Allows dark, white and coloured lines.
    contrast = np.minimum(np.abs(ink - left), np.abs(ink - right))
    agreement = np.abs(left - right)
    values = (contrast - agreement * 0.65).max(axis=2)
    strength = values.max(axis=1)
    weights = np.clip(values - 0.57 * strength[:, None], 0, 150)
    offset = (weights * lateral[:, 5:-5]).sum(axis=1) / np.maximum(
        1, weights.sum(axis=1)
    )
    return strength, offset


def pigment(rgb, p, q):
    """A crossing contaminates one flank. Require actual ink in the middle.

    Estimate the background from both sides. A bright interruption in a dark
    line (or vice versa) remains a gap even between two collinear segments.
    """
    strip = read(rgb, p, q, width=2, profile=True)
    if strip is None:
        return
    edges = strip[:, [0, -1]].reshape(-1, 3)
    bg = np.median(edges, axis=0)
    paper = np.mean(np.abs(edges - bg).max(axis=1) < 31)
    if paper < 0.60:
        return
    core = strip[:, 5:10]
    scale = np.median(core, axis=0) - bg
    i, k = np.unravel_index(np.abs(scale).argmax(), scale.shape)
    delta = scale[i, k]
    if abs(delta) < 44:
        return
    density = (core[:, :, k] - bg[k]) / delta
    power = density[:, 1:-1].max(axis=1)
    # A second crossing stroke can keep the darkest pixel continuous
    # through a real break. Test each usually solid stripe in the frame of
    # the original shaft. Do not let the measurement move to follow it.
    if len(density) > 20:
        for row in density.T:
            if np.mean(row > 0.7) < 0.79:
                continue
            intact = np.flatnonzero(row[4:-4] > 0.40)
            if len(intact) and np.diff(np.r_[-1, intact, len(row) - 8]).max() > 5:
                return np.zeros(len(row), bool)
    if paper < 0.76 and (abs(delta) < 105 or np.min(power[2:-2]) < 0.48):
        return
    present = power > 0.42
    if present.mean() < 0.985:
        return
    return present


def support(rgb, start, end, *, width=4, trim=0):
    """One continuous stroke. Do not hop across a gap between almost parallel lines."""
    sampled = read(rgb, start, end, width=width)
    if sampled is None:
        return
    strength, offset = sampled
    if np.mean(strength > 29) < 0.76:
        return
    # Fit a line to the narrow local ridges, ignoring crossing clutter.
    n = len(offset)
    f = np.linspace(0, 1, n)
    present = strength > 29
    for _ in range(2):
        centers = []
        for a, b in ((0.03, 0.40), (0.60, 0.97)):
            mask = present & (f >= a) & (f <= b)
            if np.count_nonzero(mask) < 3:
                return
            centers.append((np.median(f[mask]), np.median(offset[mask])))
        (x, y), (u, v) = centers
        slope = (v - y) / (u - x)
        pred = y + (f - x) * slope
        present = (strength > 26) & (np.abs(pred - offset) < 2.25)
    if present.mean() < 0.61:
        return
    vec = np.subtract(end, start)
    normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec)
    p = np.asarray(start) + normal * pred[0]
    q = np.asarray(end) + normal * pred[-1]
    t = read(rgb, tuple(p.tolist()), tuple(q.tolist()), width=2)
    if t is None:
        return
    signal, shift = t
    hits = (signal > 28) & (np.abs(shift) <= 1.95)
    fraction = float(hits.mean())
    continuous = pigment(rgb, p.tolist(), q.tolist())
    if continuous is not None and fraction >= 0.62:
        hits = continuous
    elif fraction < 0.90:
        return
    if trim and hits.any():
        nonzero = np.flatnonzero(hits)
        a, b = int(nonzero[0]), int(nonzero[-1])
        if a > trim or len(hits) - 1 - b > trim or b - a < 10:
            return
        unit = (q - p) / (len(hits) - 1)
        p, q = p + a * unit, p + b * unit
        hits = hits[a : b + 1]
    gaps = np.diff(np.r_[-1, np.flatnonzero(hits), len(hits)]) - 1
    tip = max(6, min(16, len(hits) // 7))
    if gaps.max() > 3 or min(hits[:tip].mean(), hits[-tip:].mean()) < 0.55:
        return
    return dict(
        ends=np.rint([p, q]).astype(int).tolist(),
        fraction=round(float(hits.mean()), 4),
        bilateral=round(fraction, 4),
        longest_gap=int(gaps.max()),
        contrast=round(float(np.median(signal)), 1),
    )


def blocked(p, q, other):
    if not other:
        return False
    x, y = p
    dx, dy = q[0] - x, q[1] - y
    square = dx * dx + dy * dy
    if square < 1:
        return True
    for a, b, r in other:
        t = ((a - x) * dx + (b - y) * dy) / square
        if 0 < t < 1 and (x + t * dx - a) ** 2 + (y + t * dy - b) ** 2 < (r + 0.8) ** 2:
            return True
    return False


def rim(mark, stubs):
    x, y, r = mark
    delta = stubs[:, :2] - (x, y)
    d = np.hypot(*delta.T)
    m = (d > r - 3) & (d < r + max(6, 0.26 * r))
    vec = stubs[:, 2:] - stubs[:, :2]
    return stubs[m & ((delta * vec).sum(axis=1) > 0)]


def reaches(stubs, q):
    if len(stubs) == 0:
        return []
    x, y, r = q
    u, v = stubs[:, :2].T
    a, b = (stubs[:, 2:] - stubs[:, :2]).T
    d = np.hypot(a, b)
    off = np.abs(a * (y - v) - b * (x - u)) / d
    along = (a * (x - u) + b * (y - v)) / d
    return stubs[
        (off < r + 5 + 0.028 * along) & (along > d + r * 0.5 - 5) & (d > along * 0.075)
    ]


def projects(e, p):
    x, y, u, v = e
    length = dist((x, y), (u, v))
    t = dist((x, y), p)
    if length < 1 or t < 1:
        return False
    return abs((u - x) * (p[1] - y) - (v - y) * (p[0] - x)) / length < 4.8 + 0.016 * t


def joined(rgb, segments_, nodes):
    """Check marker pairs with incoming evidence at *both* circumferences."""
    outgoing = [rim(p, segments_) for p in nodes]
    trials = 0
    links = []
    for i, left in enumerate(outgoing):
        for j in range(i + 1, len(nodes)):
            if not len(left) and not len(outgoing[j]):
                continue
            a, b = nodes[i], nodes[j]
            if abs(a[2] - b[2]) > max(1.7, 0.22 * max(a[2], b[2])) or dist(
                a[:2], b[:2]
            ) < max(35, a[2] + b[2] + 16):
                continue
            first = reaches(left, b)
            last = reaches(outgoing[j], a)
            if not len(first) and not len(last):
                continue
            other = [p for p in nodes if p not in (a, b)]
            found = []
            for e in first[:6]:
                for f in last[:6]:
                    p, q = e[:2].tolist(), f[:2].tolist()
                    if not (projects(e, q) and projects(f, p)):
                        continue
                    if blocked(p, q, other):
                        continue
                    trials += 1
                    if trials > 250:
                        return []
                    obs = support(rgb, p, q)
                    if obs:
                        p, q = obs["ends"]
                        if max(
                            abs(dist(u[:2], v) - u[2]) for u, v in [(a, p), (b, q)]
                        ) < max(6, 0.25 * max(a[2], b[2])):
                            found.append(obs)
            if not found:
                vec = np.subtract(b[:2], a[:2])
                unit = vec / np.linalg.norm(vec)
                p = (a[:2] + (a[2] + 1) * unit).tolist()
                q = (b[:2] - (b[2] + 1) * unit).tolist()
                if not blocked(p, q, other):
                    trials += 1
                    if trials > 250:
                        return []
                    obs = support(rgb, p, q)
                    if obs and obs["fraction"] >= 0.975:
                        found.append(obs)
            if found:
                best = max(found, key=lambda o: (o["fraction"], o["contrast"]))
                links.append((i, j, best))
    return links
