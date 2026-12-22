"""Measure a family of printed shafts before considering its endpoints."""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import ridges


def taper(width, offset, full, r):
    """A long wedge can extend far beyond a short-head detector's window.

    Require broadening on both sides, a fast return to shaft width and
    a stable straight neck. A single spike at a crossing is insufficient.
    """
    stop = min(round(max(26, 12 * r)), len(full) // 2)
    if stop < 14 or not 1.4 <= r <= 8:
        return
    t = int(np.argmax(width[:stop]))
    if not 3.1 * r <= t <= 11 * r:
        return
    peak = width[t]
    if not max(6, 2.4 * r) < peak < 7.5 * r or not 0.36 * t < peak < 1.21 * t:
        return
    base = slice(round(0.62 * t), t + 1)
    front = slice(0, max(3, round(t * 0.25)))
    if np.median(full[base]) < 0.61 * peak:
        return
    if np.mean(width[front]) > 0.47 * peak:
        return
    if np.max(np.abs(offset[base])) > 0.23 * peak:
        return
    mid = width[round(0.28 * t) : round(0.61 * t)]
    if not 0.27 * peak < np.median(mid) < 0.77 * peak:
        return
    back = width[t + round(1.7 * r) : t + round(3.6 * r)]
    if len(back) < 3 or np.mean(abs(back - r) < 0.7 * r) < 0.67:
        return
    return float(t), float(peak)


def pens(m, minimum):
    measures = []
    for p, q, w, width, c, f in ridges.strokes(m, limit=655):
        first = taper(width, c, f, w)
        last = taper(width[::-1], c[::-1], f[::-1], w)
        if bool(first) == bool(last):
            continue
        if first:
            p, q = q, p
        measures.append((p, q, w, first or last))
    if not minimum <= len(measures) <= 134:
        return []
    lengths, peaks = np.asarray([v for p, q, w, v in measures]).T
    gauge = median(w for p, q, w, f in measures)
    length, peak = np.median(lengths), np.median(peaks)
    return [
        (p, q, w, round(a / w, 2), [])
        for p, q, w, (a, b) in measures
        if 0.62 * gauge <= w <= gauge * 1.55
        and 0.72 * length <= a <= 1.29 * length
        and 0.73 * peak <= b <= 1.37 * peak
    ]


def shoulder(f, w):
    """Read the shoulders of a short or JPEG-softened triangular tip."""
    stop = min(round(w * 3.7), len(f) // 2 + 1)
    if w < 3 or stop < 9:
        return 0
    high = np.flatnonzero(f[:stop] > 1.52 * w)
    if not len(high):
        return 0
    shoulder = high[0]
    band = high[high < shoulder + 1.45 * w]
    if len(band) < max(2, w * 0.29) or shoulder < 0.31 * w:
        return 0
    peak = band[-1]
    if peak < 0.87 * w:
        return 0
    if f[0] > 0.88 * w or np.mean(f[: max(2, round(w * 0.28))]) > 0.99 * w:
        return 0
    front = np.mean(f[: max(2, int(0.45 * shoulder))])
    wide = np.mean(f[band])
    neck = f[peak + round(0.38 * w) : peak + round(w * 1.43)]
    if len(neck) < 2 or not 0.41 * w < np.median(neck) < 1.40 * w:
        return 0
    if wide < 1.60 * w or wide < front + 0.81 * w:
        return 0
    return float(round((wide - front) / w, 2))


def whole(m, r):
    """Resolve isolated, short stems using all pixels of their component."""
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 5500:
        return
    spent = 0
    for i, (x, y, w, h, count) in enumerate(stats.tolist()[1:], 1):
        extent = max(w, h)
        if (
            count < r * r * 2.8
            or extent < r * 2.9
            or not 0.51 * r * extent < count < r * extent * 2.4
        ):
            continue
        pos = cv2.findNonZero((ids[y : y + h, x : x + w] == i).astype(np.uint8))
        if spent > 360:
            return
        spent += 1
        vx, vy, x0, y0 = cv2.fitLine(pos, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        unit = np.array([vx, vy])
        n = np.array([-vy, vx])
        centered = pos[:, 0, :] - (x0, y0)
        t = centered @ unit
        length = float(np.ptp(t))
        if length < 3.41 * r or np.ptp(centered @ n) > 3.25 * r:
            continue
        base = np.array([x + x0, y + y0], float)
        p, q = base + unit * t.min(), base + unit * t.max()
        width, bias, f = ridges.profile(m, p, q)
        test = np.abs(bias) < 0.33 * r
        stem = test & (width > 0.65 * r) & (width < 1.36 * r)
        if stem.sum() < 0.46 * length or np.mean(test) < 0.85:
            continue
        if (width[1:-1] < 0.5 * r).mean() > 0.13:
            continue
        yield p, q, float(np.median(width[stem])), width, bias, f


def pieces(m, initial):
    long = [
        w for p, q, w, *_ in initial if dist(p, q) > max(81, 6.3 * w) and 3 <= w <= 26
    ]
    if len(long) < 2:
        return []
    r = median(long)
    if sum(0.7 * r <= v <= 1.35 * r for v in long) < 0.56 * len(long):
        return []
    raw = []
    for p, q, w, width, bias, f in initial + list(whole(m, r)):
        if not 0.61 * r <= w <= 1.36 * r:
            continue
        if dist(p, q) < 3.48 * w:
            continue
        if any(
            max(ridges.proximity(x, u, v) for x in (p, q)) < 0.92 * r
            for u, v, *_ in raw
        ):
            continue
        # In a low-resolution patch the two flanks can quantize in
        # opposite directions. Also check the modal shaft width, while
        # still requiring both shoulders and a narrowing neck at the tip.
        a, b = (
            max(
                shoulder(s, w),
                shoulder(s, 0.88 * w),
                ridges.headscore(s, w),
                ridges.headscore(s, r) if w < r else 0,
            )
            for s in (f, f[::-1])
        )
        if a > b:
            p, q = q, p
            a, b = b, a
        raw.append((p, q, w, b, a))
    return raw


def spectrum(rgb):
    """Rank thin color families without assuming a connector hue."""
    ranked = []
    for hue, mask in ridges.inks(rgb):
        if not 0.002 < mask.mean() < 0.14:
            continue
        core = cv2.erode(mask, np.ones((33, 33), np.uint8))
        fine = mask & (1 - cv2.dilate(core, np.ones((37, 37), np.uint8)))
        if fine.sum() < 0.55 * mask.sum():
            continue
        seeds = cv2.HoughLinesP(
            fine[::2, ::2].copy(),
            1,
            np.pi / 360,
            threshold=47,
            minLineLength=59,
            maxLineGap=2,
        )
        if seeds is None or len(seeds) < 4:
            continue
        length = np.linalg.norm(seeds[:, 0, :2] - seeds[:, 0, 2:], axis=1)
        ranked.append((float(length.sum()), int(hue), mask))
    for _, hue, mask in sorted(ranked, reverse=True, key=lambda z: z[0])[:2]:
        yield hue, mask


def cross(m, rows, start, other, p, q, a, b, w):
    """A printing break is supported only by a different continuous
    stroke with both flanks and its own direction established.
    """
    gap = dist(p, q)
    if not 0.85 * w < gap < 2.43 * w:
        return
    unit = (p - q) / gap
    mid = (p + q) * 0.5
    if abs(unit @ ((b - a) / dist(a, b))) < 0.97:
        return
    if max(ridges.proximity(x, a, b) for x in (p, q)) > max(1.8, 0.27 * w):
        return
    evidence = []
    for i, (u, v, s, head, tail) in enumerate(rows):
        if i in (start, other) or not head or tail:
            continue
        if not 0.72 * w <= s <= 1.35 * w:
            continue
        if min(dist(u, mid), dist(v, mid)) < w * 1.65:
            continue
        if abs(((v - u) / dist(v, u)) @ unit) > 0.78:
            continue
        if ridges.proximity(mid, u, v) > 0.30 * w:
            continue
        # The interruption on each flank must be much shorter than
        # the independent crossing stroke. No extrapolation over paper.
        pts = np.rint(np.linspace(p, q, round(gap) + 1)).astype(int)
        x, y = pts.T
        ink = m[y, x]
        if np.mean(ink) < 0.4 or not ink[len(ink) // 2]:
            continue
        if np.diff(np.r_[-1, np.flatnonzero(ink), len(ink)]).max() > 0.59 * w + 1:
            continue
        evidence.append(
            dict(
                kind="crossing",
                box=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            )
        )
    if len(evidence) == 1:
        return evidence[0]


def joined(m, rows):
    """Follow from each tip back through any confirmed crossings."""
    for i, (p, q, w, head, tail) in enumerate(rows):
        if not head or tail:
            continue
        used = {i}
        bridges = []
        for _ in range(5):
            options = []
            for j, (first_pt, r, s, a, b) in enumerate(rows):
                if a or b or j in used or not 0.78 * w <= s <= 1.3 * w:
                    continue
                for u, v in ((first_pt, r), (r, first_pt)):
                    if dist(v, p) < 3.4 * w or dist(q, v) <= dist(p, q):
                        continue
                    entry = cross(m, rows, i, j, p, u, q, v, w)
                    if entry:
                        options.append((j, v, entry))
            if len(options) != 1:
                break
            j, p, entry = options[0]
            used.add(j)
            bridges.append(entry)
        yield p, q, w, head, bridges
