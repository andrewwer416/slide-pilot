"""Pair anonymous physical sites along line measurements at two resolutions."""

import cv2
import numpy as np

from . import shapes


def silhouette(rgb, boxes):
    if not boxes:
        return np.array([], bool)
    scores = shapes.support(rgb, boxes)
    fit = np.array([c > 0.76 and a > 0.7 and c - r > 0.10 for c, r, a in scores])
    if len(boxes) > 2 and np.mean(fit) > 0.78:
        fit |= np.array([c > 0.56 and a > 0.5 and c > r for c, r, a in scores])
        # On a repeated row of round markers a partial erasure cannot
        # change an individual circle into a rectangular port.
        size = np.subtract(np.asarray(boxes)[:, 2:], np.asarray(boxes)[:, :2])
        peer = np.median(size[fit], axis=0)
        if len(boxes) >= 5:
            fit |= np.array([c > 0.36 and c > r and a > 0.38 for c, r, a in scores]) & (
                np.abs(size / peer - 1) < 0.23
            ).all(axis=1)
    elif len(boxes) > 3 and np.median([a for c, r, a in scores]) < 0.61:
        # Round printed letters can masquerade as circular ports.
        fit &= np.array(
            [
                a > 0.95
                and r < 0.23
                and 0.8 < (box[2] - box[0]) / (box[3] - box[1]) < 1.25
                for (c, r, a), box in zip(scores, boxes)
            ]
        )
    return fit


def port_radii(boxes, rounds):
    """Estimate a text port's free space from the local lane spacing."""
    tol = np.zeros(len(boxes))
    if len(boxes) < 4 or sum(rounds) > 0.34 * len(boxes):
        return tol
    b = np.array(boxes, float)
    c = (b[:, 2:] + b[:, :2]) / 2
    size = b[:, 2:] - b[:, :2]
    for i in range(len(boxes)):
        if rounds[i]:
            continue
        delta = np.abs(c - c[i])
        common = (delta[:, 0] < np.maximum(10, 0.44 * (size[i, 0] + size[:, 0]))) & (
            delta[:, 1] > size[i, 1]
        )
        if not np.any(common):
            continue
        step = np.min(delta[common, 1])
        if step < 2.0 * size[i, 1] or step > 7.0 * size[i, 1]:
            continue
        tol[i] = 0.82 * step
    return tol


def different_level(a, b):
    return min(a[3], b[3]) - max(a[1], b[1]) < 0.16 * min(a[3] - a[1], b[3] - b[1])


def clearance(a, b):
    gap = np.hypot(max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3]))
    return gap / max(1, min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]))


def slots(boxes, rounds, segs, slack=2.3):
    if not len(segs) or len(boxes) < 2:
        return
    d = segs[:, 2:] - segs[:, :2]
    lengths = np.linalg.norm(d, axis=1)
    d /= lengths[:, None]
    source = segs[:, :2]
    inv = 1 / np.where(np.abs(d) < 1e-6, 1e-6, d)
    b = np.asarray(boxes, float)
    radii = (b[:, 2:] - b[:, :2]) / 2
    centers = (b[:, 2:] + b[:, :2]) / 2
    for first in range(0, len(segs), 200):
        sl = slice(first, first + 200)
        v = source[sl, None, :]
        lower = (b[None, :, :2] - slack - v) * inv[sl, None, :]
        upper = (b[None, :, 2:] + slack - v) * inv[sl, None, :]
        left = np.minimum(lower, upper).max(axis=2)
        right = np.maximum(lower, upper).min(axis=2)
        if any(rounds):
            delta = (centers[None, rounds] - v) / (radii[rounds] + 1.4)
            ray = d[sl, None] / (radii[rounds] + 1.4)
            divisor = (ray**2).sum(axis=2)
            mid = (delta * ray).sum(axis=2) / divisor
            disq = ((delta - mid[:, :, None] * ray) ** 2).sum(axis=2)
            half = np.sqrt((1.0 - disq).clip(0) / divisor)
            left[:, rounds] = mid - half
            right[:, rounds] = mid + half
        inside = right > left
        for t in np.where(inside.sum(axis=1) >= 2)[0]:
            k = first + t
            good = np.where(inside[t])[0]
            ids = good[np.argsort(left[t, good])]
            for i, j in zip(ids, ids[1:]):
                a = right[t, i]
                end = left[t, j]
                gap = end - a
                if gap < max(7.5, 0.23 * min(*radii[i], *radii[j])):
                    continue
                overlap = min(lengths[k], end) - max(a, 0.0)
                if overlap < max(7.5, gap * 0.195, lengths[k] * 0.63):
                    continue
                if -a < -gap * 0.80 or lengths[k] > end + gap * 0.66:
                    continue
                yield (
                    int(i),
                    int(j),
                    source[k] + a * d[k],
                    d[k],
                    round(gap),
                    overlap / gap,
                )


def radial(boxes, rounds):
    if sum(rounds) < 2:
        return
    b = np.array(boxes, float)
    r = (b[:, 2:] - b[:, :2]) / 2
    c = (b[:, 2:] + b[:, :2]) / 2
    for i in np.flatnonzero(rounds):
        for j in np.flatnonzero(rounds[:i]):
            diff = c[j] - c[i]
            norm = np.linalg.norm(diff)
            if norm < 1:
                continue
            v = diff / norm
            offset = 1 / np.linalg.norm(v / r[i])
            n = norm - offset - 1 / np.linalg.norm(v / r[j]) - 4
            if n < 9:
                continue
            along = (c - c[i]) @ v
            d = np.linalg.norm(((c - c[i]) - along[:, None] * v) / r, axis=1)
            if np.any((along > offset) & (along < offset + n) & (d < 0.94)):
                continue
            yield int(i), int(j), c[i] + (2 + offset) * v, v, round(n), 0.0


def ridge(rgb, start, v, n, red):
    centers = start + v * np.arange(n + 1)[:, None]
    stripe = sample(rgb, centers, v, np.arange(-24, 25))
    base = stripe[16:-16]
    votes = 0
    for w in (2, 5, 9, 16):
        x_left = base - stripe[16 - w : len(stripe) - 16 - w]
        r = base - stripe[16 + w : len(stripe) - 16 + w]
        vote = np.maximum(np.minimum(x_left, r), np.minimum(-x_left, -r)).max(axis=2)
        votes = np.maximum(votes, vote)
    if red:
        warm = base[:, :, 0] - np.maximum(base[:, :, 2], base[:, :, 1])
        votes = np.where(warm > 34, votes, 0)
    scores = votes.clip(0, 126).astype("f")
    values = (
        scores.mean(axis=1)
        + 35 * (scores > 20).mean(axis=1)
        - np.abs(np.arange(-8, 9)) * 0.9
    )
    winner = int(np.argmax(values))
    xy = centers + np.array([-v[1], v[0]]) * (winner - 8)
    return xy, cv2.blur(scores, (1, 3))[winner], votes[winner]


def test(rgb, boxes, rounds, arg, red, radii=None):
    i, j, u, v, n, part = arg
    if clearance(boxes[i], boxes[j]) < 0.185 and n < 74:
        return
    xy, score, mag = ridge(rgb, u, v, n, red)
    valid = (score > 17) & (mag > 9)
    ids = np.flatnonzero(valid)
    if len(ids) < 2:
        return
    if n >= 60:
        # Isolated edge pixels from the marker itself do not extend the
        # verified shaft. Trim at the ends only, keep every internal gap.
        keep = np.convolve(valid.astype(np.int16), np.ones(7, np.int16), "same") >= 4
        ids = np.flatnonzero(valid & keep)
        if len(ids) < 2:
            return
    start, end = int(ids[0]), int(ids[-1])
    core = valid[start : end + 1]
    miss = longest_gap(core)
    med = np.median(mag[start : end + 1])
    if len(ids) < max(8, n * 0.67) or core.mean() < 0.87 or miss > max(6, n * 0.045):
        return
    if med < 32:
        return
    if part == 0 and (core.mean() < 0.959 or n > 144 or med < 45):
        return
    for k, gap in [(i, start), (j, n - end)]:
        x, y, r, b = boxes[k]
        tol = max(9, min((b - y) * 1.55, n * 0.18, 76))
        if (
            radii is not None
            and abs(v[0]) > 0.72
            and med > 65
            and core.mean() > 0.92
            and n > radii[k] * 4
        ):
            tol = max(tol, min(radii[k], n * 0.154))
        if rounds[k]:
            tol = max(8, min((b - y) * 0.33, n * 0.13, 26))
        if gap > tol:
            return
    # If the segment source was only an axial hypothesis, require
    # center-line support nearly all the way to both contacts.
    if part == 0 and max(start, n - end) > 5:
        return
    path = np.rint(xy[[start, end]]).astype(int).tolist()
    if any(x < 0 or x >= rgb.shape[1] or y < 0 or y >= rgb.shape[0] for x, y in path):
        return
    for k, p, q in ((i, path[0], path[1]), (j, path[1], path[0])):
        if rounds[k]:
            x_left, t, r, b = boxes[k]
            # A line grazing a marker is not a contact. Recheck the
            # measured ridge after the transverse search has shifted it.
            travel = np.subtract(q, p)
            radial = np.subtract(p, [(x_left + r) * 0.5, (t + b) * 0.5])
            if radial @ travel <= 0.46 * np.linalg.norm(travel) * np.linalg.norm(
                radial
            ):
                return
    return dict(
        i=i,
        j=j,
        path=path,
        rate=round(float(np.mean(valid) + 0.16 * part + med / 2000 - 0.009 * miss), 3),
        coverage=round(float(core.mean()), 3),
        unobserved=miss,
        spacing=[start, n - end],
        method="axis" if part == 0 else "line",
        contrast=int(med),
    )


def select(rgb, boxes, mode="generic", red=False):
    rounds = silhouette(rgb, boxes)
    radii = port_radii(boxes, rounds)
    raw = []
    for lines in geometry(rgb, red):
        raw.extend(
            test(rgb, boxes, rounds, arg, red, radii)
            for arg in slots(boxes, rounds, lines)
        )
    raw.extend(test(rgb, boxes, rounds, arg, red) for arg in radial(boxes, rounds))
    found = choose(raw)
    if mode == "lineage":
        found = [e for e in found if different_level(boxes[e["i"]], boxes[e["j"]])]
    return found


def segments(grey, scale, sigma, ref=0):
    raw = cv2.createLineSegmentDetector(ref, scale, sigma, 1.4, 32.0).detect(grey)[0]
    if raw is None:
        return np.empty((0, 4))
    q = raw[:, 0].astype(np.float64)
    length = np.linalg.norm(q[:, 2:] - q[:, :2], axis=1)
    return q[length >= max(11, 0.008 * max(grey.shape))]


def geometry(rgb, red):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if red:
        grey = cv2.subtract(rgb[:, :, 0], np.maximum(rgb[:, :, 1], rgb[:, :, 2]))
    yield from (segments(grey, s, sig) for s, sig in ((0.5, 1.0), (0.8, 0.6)))


def choose(candidates):
    best = {}
    for edge in candidates:
        if edge is None:
            continue
        k = tuple(sorted((edge["i"], edge["j"])))
        if k not in best or best[k]["rate"] < edge["rate"]:
            best[k] = edge
    return list(best.values())


def sample(rgb, u, v, s):
    xx = (u[None, :, 0] - s[:, None] * v[1]).astype("f")
    yy = (u[None, :, 1] + s[:, None] * v[0]).astype("f")
    return cv2.remap(
        rgb, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.int16)


def longest_gap(active):
    return int(np.diff(np.r_[-1, np.where(active)[0], len(active)]).max() - 1)
