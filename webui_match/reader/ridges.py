"""Recover the center, endpoints and direction of straight runs in crossing ink."""

from math import dist

import cv2
import numpy as np


def inks(rgb, tone=False):
    hue, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    dark = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    available = (sat > 90) & (value >= 48)
    for i in range(6):
        hist = np.bincount(hue[available], minlength=180)
        hue0 = int(hist.argmax())
        around = cv2.absdiff(hue, hue0)
        near = (around < 12) | (around > 168)
        seen = near & available
        if seen.sum() < 1050:
            break
        available[near] = False
        ink = (near & (sat > 64) & (value > 28)).astype(np.uint8)
        if ink.mean() > 0.23:
            continue
        yield hue0, ink
    if tone:
        yield "dark", ((dark < 170) & (sat < 92)).astype(np.uint8)


def slices(m, p, axis, span, width):
    t = np.arange(*span, dtype=np.float32)[:, None]
    n = np.arange(-width, width + 1, dtype=np.float32)[None, :]
    dx, dy = axis.astype(np.float32)
    body = cv2.remap(
        m, p[0] + dx * t - dy * n, p[1] + dy * t + dx * n, cv2.INTER_NEAREST
    )
    return body, t[:, 0]


def boundaries(body):
    mid = body.shape[1] // 2
    # Find the closest painted segment to the proposed centerline.
    seen = np.any(body, axis=1)
    lhs = mid - body[:, : mid + 1][:, ::-1].argmax(axis=1)
    rhs = mid + body[:, mid:].argmax(axis=1)
    lhs[body[:, : mid + 1].max(axis=1) == 0] = -100
    rhs[body[:, mid:].max(axis=1) == 0] = mid + 100
    idx = np.where(mid - lhs < rhs - mid, lhs, rhs)
    gap = np.abs(idx - mid)
    val = np.arange(body.shape[1])
    blank = body == 0
    left = np.max(np.where(blank & (val < idx[:, None]), val, -1), axis=1) + 1
    right = np.min(np.where(blank & (val > idx[:, None]), val, len(val)), axis=1) - 1
    width = (right - left + 1) * seen
    middle = (right + left) * 0.5 - mid
    return gap, width, middle


def separated(m, p, q, w, dyed=False):
    """Look back from a shaft for an aligned fragment beyond clear paper.

    A stroke with a head but a missing middle can land on the wrong
    subject. Never use the separated fragment to complete a route.
    """
    v = (p - q) / dist(p, q)
    body, t = slices(
        m, p, v, (0, round(min(230, max(86, 15 * w)))), max(7, round(1.2 * w))
    )
    gap, width, mid = boundaries(body)
    good = (
        (gap <= 1) & (width >= 0.45 * w) & (width < 1.55 * w) & (np.abs(mid) < 0.40 * w)
    )
    empty = (gap > 0.32 * w) | (width == 0)
    active = np.flatnonzero(good)
    parts = []
    for run in np.split(active, np.flatnonzero(np.diff(active) > 3) + 1):
        if len(run) < 4:
            continue
        a = int(run[0])
        if empty[:a].sum() < max(2, 0.48 * w):
            continue
        if len(run) < max(10, 1.36 * w):
            if (
                not dyed
                or len(run) < max(7, 0.77 * w)
                or empty[:a].sum() < 1.4 * w
                or a > 6 * w
            ):
                continue
        if a > 7.5 * w and (len(run) < 2 * w or np.ptp(mid[run]) > 0.36 * w):
            continue
        parts.append(run)
    if not parts:
        return
    return p + v * float(parts[0][0])


def refine(m, p, q, allow=14):
    span = dist(p, q)
    axis = (q - p) / span
    normal = np.array([-axis[1], axis[0]])
    body, t = slices(m, p, axis, (0, round(span) + 1), allow)
    gap, w, c = boundaries(body)
    keep = (gap < 3) & (w >= 1) & (w < allow * 1.3)
    if np.count_nonzero(keep) < 0.44 * len(t):
        return
    r = float(np.median(w[keep]))
    keep = keep & (w >= 0.60 * r) & (w < 1.5 * r + 0.75)
    if keep.sum() < max(13, 0.45 * span):
        return
    a, b = np.polyfit(t[keep], c[keep], 1)
    keep &= np.abs(c - (t * a + b)) < 1.24
    if keep.sum() < 0.40 * span:
        return
    a, b = np.polyfit(t[keep], c[keep], 1)
    if abs(a) > 0.16:
        return
    v = axis + a * normal
    return p + b * normal, v / np.linalg.norm(v), r


def section(mask, p, v, r, span):
    normal = np.array([-v[1], v[0]])
    size = round(np.hypot(*mask.shape))
    # Intersect both rays with image limits.
    offset = np.divide(
        np.array([[0, 0], mask.shape[::-1]]) - p,
        v,
        out=np.full((2, 2), -1e6),
        where=abs(v) > 0.00001,
    )
    for j, x in enumerate(v):
        if abs(x) < 0.00001:
            offset[:, j] = [-size, size]
    lo, hi = round(offset.min(axis=0).max()), round(offset.max(axis=0).min()) + 1
    if hi - lo < 26:
        return
    body, t = slices(mask, p, v, (lo, hi), max(9, round(min(22, 2 * r + 4))))
    gaps, w, c = boundaries(body)
    ok = gaps <= max(1, r * 0.21)
    good = np.flatnonzero(ok)
    if len(good) < 26:
        return
    runs = np.split(good, np.flatnonzero(np.diff(good) > 2) + 1)

    def rank(z):
        return np.count_nonzero((t[z] >= 0) & (t[z] <= span))

    run = max(runs, key=rank)
    if rank(run) < 0.50 * span or len(run) < 31:
        return
    a, b = run[0], run[-1] + 1
    keep = run[
        (w[run] > 0.55 * r) & (w[run] < r * 1.47 + 0.45) & (abs(c[run]) < r * 0.42 + 1)
    ]
    if len(keep) < max(15, 0.32 * (b - a)):
        return
    slope, bias = np.polyfit(t[keep], c[keep], 1)
    v2 = v + slope * normal
    return (
        p + bias * normal,
        v2 / np.linalg.norm(v2),
        float(t[a]),
        float(t[b - 1]),
        float(np.median(w[keep])),
    )


def profile(mask, p, q):
    d = dist(p, q)
    v = (q - p) / d
    body, t = slices(mask, p, v, (0, round(d) + 1), 23)
    gap, w, c = boundaries(body)
    left = np.cumprod(body[:, 22::-1], axis=1).sum(axis=1)
    right = np.cumprod(body[:, 24:], axis=1).sum(axis=1)
    full = 2 * np.minimum(left, right) + body[:, 23]
    return w, c, full


def measure(mask, p, q):
    setup = refine(mask, p, q)
    if setup is None:
        return
    x, v, r = setup
    for _ in range(2):
        refined = section(mask, x, v, r, dist(p, q))
        if refined is None:
            return
        x, v, a, b, r = refined
    left = x + v * a
    right = x + v * b
    if dist(left, right) < max(38, 5 * r) or r > 18:
        return
    w, c, f = profile(mask, left, right)
    edge = max(2, round(r * 0.80))
    center = f[edge:-edge]
    # The two-sided profile has odd integer widths. At three pixels
    # a one-pixel displacement can leave just the center sample present.
    active = center >= max(1, 0.35 * r - 0.5)
    if not active.any() or active.mean() < 0.928:
        return
    present = (w[edge:-edge] >= max(1, 0.52 * r)) & (np.abs(c[edge:-edge]) <= r * 0.4)
    ok = active | present
    if max(np.diff(np.r_[-1, np.flatnonzero(ok), len(ok)])) > 3:
        return
    return left, right, r, w, c, f


def isolated(m):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 8500:
        return
    for k, (x, y, w, h, count) in enumerate(stats.tolist()[1:], 1):
        if max(w, h) < 34 or count < 50 or count > 14500:
            continue
        if count > max(w, h) * 31:
            continue
        points = cv2.findNonZero((ids[y : y + h, x : x + w] == k).astype(np.uint8))
        (a, b), (u, v), theta = cv2.minAreaRect(points)
        if max(u, v) < min(u, v) * 1.7:
            continue
        angle = np.radians(theta if u >= v else theta + 90.0)
        half = 0.38 * max(u, v) * np.array([np.cos(angle), np.sin(angle)])
        yield np.array([x + a, y + b]) + np.array([-half, half])


def strokes(m, limit=210):
    candidates = list(isolated(m))
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(m * 255)[0]
    if lsd is not None:
        candidates.extend(s for s in lsd.reshape(-1, 2, 2) if dist(*s) > 27)
    hough = cv2.HoughLinesP(
        m, 1, np.pi / 720, threshold=38, minLineLength=32, maxLineGap=2
    )
    if hough is not None:
        candidates.extend(hough.reshape(-1, 2, 2))
    if not candidates:
        return
    seeds = np.array(candidates)
    sizes = np.linalg.norm(seeds[:, 0] - seeds[:, 1], axis=1)
    found = []
    attempted = 0
    for i in np.argsort(-sizes)[:1100]:
        p, q = seeds[i].astype(float)
        if any(
            all(proximity(s, first_pt, u) < 5 for s in (p, q)) for first_pt, u in found
        ):
            continue
        attempted += 1
        if attempted > limit:
            break
        part = measure(m, p, q)
        if part is None:
            continue
        a, b, r, *_ = part
        if any(
            max(proximity(a, first_pt, u), proximity(b, first_pt, u)) < max(5, 0.7 * r)
            for first_pt, u in found
        ):
            continue
        found.append((a, b))
        yield part


def proximity(p, first_pt, u):
    axis = u - first_pt
    return dist(
        p, first_pt + min(1, max(0, (p - first_pt) @ axis / (axis @ axis))) * axis
    )


def same_paint(rgb, p, q, lo, hi, t, narrow):
    """Sample the unmasked centerline and both shoulders at pixel spacing.

    A photo can have high contrast against the paper but a very different
    color from the observed line. Require a thin stripe of the same paint
    through the whole interruption. Keep gaps and flat patches separate.
    """
    length = dist(p, q)
    unit = (q - p) / length
    flank = max(3, round(0.86 * t + 2))
    normal = np.array([-unit[1], unit[0]])
    positions = np.arange(round(length) + 1)
    grid = (
        p
        + unit * positions[:, None, None]
        + normal * np.array([0, -flank, flank, -1, 1])[:, None]
    )
    x, y = grid.transpose(2, 0, 1).astype(np.float32)
    sample = cv2.remap(
        rgb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)
    before = sample[8 : max(8, lo - 5)]
    after = sample[hi + 6 : -8]
    if min(len(before), len(after)) < 12:
        return False
    shaft = np.concatenate((before, after))
    pen = np.median(shaft[:, 0], axis=0)
    bg = np.median(shaft[:, 1:3], axis=(0, 1))
    contrast = np.linalg.norm(pen - bg)
    if contrast < 35:
        return False
    if (
        np.linalg.norm(np.median(before[:, 0], axis=0) - np.median(after[:, 0], axis=0))
        > 0.22 * contrast
    ):
        return False
    inside = sample[lo : hi + 1]
    if not len(inside):
        return False
    gaps = np.linalg.norm(inside[:, [0, 3, 4]] - pen, axis=2).min(axis=1)
    good = gaps < contrast * 0.42
    if not good.any() or gaps.mean() > 0.23 * contrast:
        return False
    if np.diff(np.r_[-1, np.flatnonzero(good), len(good)]).max() > 2:
        return False
    # At a crossing one flank may briefly have another stroke on it.
    different = (
        np.linalg.norm(inside[:, 1:3] - inside[:, 0, None, :], axis=2) > 0.25 * contrast
    )
    # A neighboring stroke can occupy one of the two sampled flanks.
    # In that case also require a tight measured core at the actual edge.
    sides = different.all(axis=1).mean()
    return bool(
        (sides >= 0.73 or (narrow and sides >= 0.4))
        and different.any(axis=1).mean() >= 0.9
    )


def continuous(ink, segments, rgb=None):
    """Undo a false cut made by masking artwork.

    Two halves must align and match in width. Re-measure all the pixels
    on the *original* image between their outer contacts. A real break, an
    arrowhead before the break, or a solid patch cannot certify a through line.
    """
    used = set()
    for i, (p, q, r, _, _, f) in enumerate(segments):
        if i in used:
            continue
        rivals = []
        for j in range(i + 1, len(segments)):
            if j in used:
                continue
            first_pt, u, s, _, _, g = segments[j]
            if not 0.7 * r <= s <= 1.42 * r:
                continue
            near, a, b, x, y = min(
                (dist(h, k), m, n, v, w)
                for h, m, n in ((p, 1, 0), (q, 0, 1))
                for k, v, w in ((first_pt, 0, 1), (u, 1, 0))
            )
            outer, inner = (p, q)[a], (p, q)[b]
            next_pt, last = (first_pt, u)[x], (first_pt, u)[y]
            if dist(outer, last) < 38 or near > min(264, 0.34 * dist(outer, last)):
                continue
            if max(proximity(z, outer, last) for z in (inner, next_pt)) > max(
                2, r * 0.41
            ):
                continue
            # A mask can cut off an ordinary crossing so it looks flared
            # at the new endpoint. Test the original stripe before deciding.
            if rgb is None and (
                headscore(f if b == 0 else f[::-1], r)
                or headscore(g if x == 0 else g[::-1], s)
            ):
                continue
            # Keep the proved outer contacts. Extending into a dark photo
            # can shift a genuine tip to some unrelated detail in the image.
            widths, offsets, signal = profile(ink, outer, last)
            t = (r + s) * 0.5
            lo, hi = sorted((round(dist(outer, inner)), round(dist(outer, next_pt))))
            bridge = signal[lo : hi + 1]
            aligned = (abs(offsets[lo : hi + 1]) <= 0.42 * t + 0.4) & (
                widths[lo : hi + 1] >= 0.55 * t
            )
            painted = bridge >= max(1, 0.32 * t - 0.5)
            if not len(bridge):
                continue
            narrow = (aligned | painted).all() and (bridge > t * 1.71).mean() <= 0.24
            if rgb is None:
                if not narrow:
                    continue
            elif not same_paint(rgb, outer, last, lo, hi, t, narrow):
                continue
            detail = outer, last, t, widths, offsets, signal
            rivals.append((j, detail))
        if len(rivals) == 1:
            j, detail = rivals[0]
            used.add(j)
            yield detail
        elif not rivals:
            yield segments[i]


def headscore(f, r):
    """An arrowhead widens from a tip to both shoulders, then narrows to the shaft."""
    stop = int(min(len(f) * 0.61, max(16, r * 5.2)))
    if stop < 9:
        return 0
    top = f[:stop]
    first = max(2, round(r * 0.60))
    minimum = max(3, round(1.25 * r))
    trial = np.where(top >= max(1.51 * r, 4))[0]
    trial = trial[trial >= minimum]
    if len(trial) < max(2, r * 0.40):
        return 0
    stretches = np.split(trial, np.flatnonzero(np.diff(trial) > 3) + 1)
    broad = next((g for g in stretches if len(g) >= max(2, r * 0.40)), None)
    if broad is None:
        return 0
    seat = int(broad[-1])
    front = float(np.mean(top[:first]))
    base = top[max(0, seat - round(r * 1.29)) : seat + 1]
    after = f[seat + 2 : seat + max(5, round(r * 1.55))]
    width = float(np.mean(base))
    if front > r * 1.10 or width < 1.51 * r or not len(after):
        return 0
    pen = float(np.median(after))
    if pen >= 1.4 * r or width - pen < r * 0.52:
        return 0
    return round((width - front) / r, 2)
