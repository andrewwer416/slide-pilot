"""Read a set of strokes traversing the space between two lists.

In one layer of ink, test whether each proposed track is supported across
the entire span. Keep two intersecting tracks only when each survives
independently on both sides. A lone curved component can be measured along
its actual center, with no endpoint prediction from list order.
"""

from statistics import median

import cv2
import numpy as np

from .labels import center, dimension


def inks(im):
    high = np.max(im, axis=2)
    low = np.min(im, axis=2)
    for name, mask in (
        ("colored", (high - low > 62) & (high > 100)),
        ("dark", (high < 125)),
        ("light", (low > 208)),
    ):
        if not 0.001 < mask.mean() < 0.37:
            continue
        if np.mean(mask.any(axis=0)) < 0.57:
            continue
        yield name, mask.astype(np.uint8)


def runs(m):
    """Inclusive vertical ink intervals with their centers, grouped by column."""
    d = np.diff(m.T.astype(np.int16), axis=1, prepend=0, append=0)
    x, y = np.nonzero(d > 0)
    v = np.nonzero(d < 0)[1]
    return x, (y + v - 1) * 0.5, v - y


def subsample(pts):
    p = np.rint(pts).astype(np.int32)
    return cv2.approxPolyDP(p, 1.75, False).reshape(-1, 2).tolist()


def single(m, data):
    x, y, w = data
    size = m.shape[1]
    # A single track may curve and flare but cannot fork in mid span.
    if len(x) != size:
        # Oblique arrowheads can overhang the narrow tip at the very end.
        # Preserve the shaft. Reject any split in the body of a stroke.
        count = np.bincount(x, minlength=size)
        extra = np.flatnonzero(count > 1)
        if (
            not len(extra)
            or (count == 0).any()
            or np.any((extra > 0.12 * size) & (extra < 0.88 * size))
        ):
            return
        lo = np.minimum.reduceat(
            y - w * 0.5, np.flatnonzero(np.r_[True, np.diff(x) > 0])
        )
        hi = np.maximum.reduceat(
            y + w * 0.5, np.flatnonzero(np.r_[True, np.diff(x) > 0])
        )
        y, w, x = (lo + hi) * 0.5, hi - lo, np.arange(size)
    width = float(np.median(w))
    if width > size * 0.082 or np.mean(w <= max(3, width * 1.65)) < 0.73:
        return
    middle = y[round(size * 0.14) : round(size * 0.86)]
    if np.max(np.abs(np.diff(middle))) > max(4, width * 0.55):
        return
    if np.max(w) > width * 6 + 5:
        return
    if width > 5 and np.any(w[round(size * 0.06) : round(size * 0.94)] < 0.43 * width):
        return
    curve = np.column_stack([x, y])
    # At steep approach angles the last column is a wing of the
    # arrowhead. Project the end pixels onto the measured tangent.
    for reverse in (False, True):
        if reverse:
            curve = curve[::-1]
        i = round(len(curve) * 0.85)
        vector = curve[i] - curve[round(len(curve) * 0.74)]
        if abs(vector[1]) > 0.36 * abs(vector[0]):
            tail = curve[i + 1 :, 0].astype(int)
            rows, cols = np.nonzero(m[:, tail])
            pts = np.column_stack([tail[cols], rows])
            tip = pts[np.argmax(pts @ vector)]
            if np.max(w[tail]) > width * 1.65:
                from .flow import walk

                start = np.rint(curve[i]).astype(int)
                x0 = max(0, min(tail.min(), start[0]) - 3)
                x1 = max(tail.max(), start[0]) + 4
                path = walk(
                    m[:, x0:x1],
                    (int(start[0] - x0), int(start[1])),
                    (int(tip[0] - x0), int(tip[1])),
                )
                if not path:
                    return
                curve = np.vstack([curve[:i], np.array(path) + (x0, 0)])
        if reverse:
            curve = curve[::-1]
    return subsample(curve), width


def seeds(m, data):
    # Choose two sections far enough apart to distinguish neighbors that
    # share a terminal. Estimate a straight line before verifying pixels.
    n = m.shape[1]
    x, y, w = data
    sections = []
    for i in (0.16, 0.84):
        t = round(n * i)
        k = max(3, round(0.055 * n))
        costs = []
        for pos in range(t - k, t + k + 1):
            idx = x == pos
            if not idx.any():
                continue
            good = idx & (w <= max(9, 0.059 * n))
            if not good.any():
                continue
            costs.append((-int(good.sum()), abs(t - pos), pos))
        if not costs:
            return
        p = min(costs)[2]
        candidates = y[(x == p) & (w <= max(9, 0.059 * n))]
        if len(candidates) > 18:
            return
        sections.append((p, candidates))
    (p, left), (q, right) = sections
    for u in left:
        for v in right:
            slope = (v - u) / (q - p)
            if abs(slope) <= 1.55:
                yield u - p * slope, slope


def straight(m, data, seed):
    n = m.shape[1]
    x, y, w = data
    a, b = seed
    t = np.arange(n)
    keep = w < max(7, 0.057 * n)
    if not keep.any():
        return
    width = float(np.median(w[keep]))
    for _ in range(2):
        near = (np.abs(y - a - b * x) < max(1.8, 0.52 * width)) & keep
        if near.sum() < 0.57 * n:
            return
        width = float(np.median(w[near]))
        u, v = x[near], y[near]
        mean = u.mean()
        var = np.mean((u - mean) ** 2)
        if var < 0.02 * n * n:
            return
        b = np.mean((u - mean) * v) / var
        a = v.mean() - b * mean
    points = a + b * t
    dy = max(0, int((width - 1) * 0.39))
    ys = np.rint(points).astype(np.int32)
    band = np.arange(-dy, dy + 1)[:, None] + ys
    on = (band >= 0) & (band < m.shape[0])
    raw = m[band.clip(0, m.shape[0] - 1), t] * on
    visible = raw.mean(axis=0) >= 0.52
    # The extreme columns of the component may belong to a different branch.
    ids = np.flatnonzero(visible)
    if len(ids) < 0.77 * n:
        return
    splits = np.split(ids, np.flatnonzero(np.diff(ids) > 3) + 1)
    body = max(splits, key=len)
    if len(body) < 0.77 * n:
        return
    start, end = int(body[0]), int(body[-1])
    if len(body) < 0.985 * (end - start + 1):
        return
    # Reject synthetic continuations assembled from adjacent parallel lines.
    for seg in (x < 0.38 * n, x > 0.62 * n):
        if (near & seg).sum() < n * 0.14:
            return
    return [[start, int(ys[start])], [end, int(ys[end])]], width


def paths(m, trim=(0, 0)):
    data = runs(m)
    if len(data[0]) > 21 * m.shape[1]:
        return
    result = single(m, data)
    if result:
        yield result
        return
    start, last = trim
    if start or last:
        m = m[:, start : m.shape[1] - last]
        if m.shape[1] < 31:
            return
        data = runs(m)
    found = []
    for seed in seeds(m, data):
        hit = straight(m, data, seed)
        if not hit:
            continue
        path, width = hit
        signature = np.array([v for _, v in path])
        if any(np.max(np.abs(signature - s)) < max(4, width) for s in found):
            continue
        found.append(signature)
        yield [[x + start, y] for x, y in path], width


def closest(tip, boxes, sign, tangent=None):
    x, y = tip
    options = []
    for i, b in enumerate(boxes):
        w, h = dimension(b)
        dx = sign * ((b[0] if sign > 0 else b[2]) - x)
        dy = abs(center(b)[1] - y)
        if -0.42 * h <= dx < 1.53 * h and dy < 1.49 * h:
            options.append(((dy + 0.25 * max(dx, 0)) / h, i))
    options.sort()
    if not options:
        return
    if options[0][0] > 1.40:
        if tangent is None:
            return
        from .alignment import anchor

        if anchor(np.asarray(tip), np.asarray(tangent), boxes, sign) != options[0][1]:
            return
    if len(options) > 1 and options[1][0] - options[0][0] < 0.32:
        return
    return options[0][1]


def coverage(mask, curve):
    """Check the simplified polyline against the pre-filtered layer."""
    if len(curve) < 2 or len(curve) > 95:
        return
    pts = []
    for p, q in zip(curve, curve[1:]):
        n = max(abs(x - y) for x, y in zip(p, q))
        if n:
            pts.extend(np.linspace(p, q, n, endpoint=False))
    if len(pts) < 30:
        return
    x, y = np.rint(pts).astype(int).T
    visible = mask[y, x] > 0
    if visible.mean() < 0.88:
        return
    close = cv2.dilate(mask, np.ones((3, 3), np.uint8))[y, x] > 0
    hits = np.flatnonzero(close)
    if len(hits) < 0.978 * len(pts) or max(np.diff(hits)) > 4:
        return
    return round(float(visible.mean()), 4)


def search(rgb, left, right):
    typical = median(dimension(b)[1] for b in left + right)
    x = max(round(center(b)[0]) for b in left)
    u = min(round(center(b)[0]) for b in right)
    y = max(0, round(min(b[1] for b in left + right) - 0.58 * typical))
    v = min(len(rgb), round(max(b[3] for b in left + right) + 0.58 * typical))
    gap = min(b[0] for b in right) - max(b[2] for b in left)
    if gap < 47 or gap < typical * 1.12:
        return []
    results = []
    for name, mask in inks(rgb[y:v, x:u]):
        for box in left + right:
            left_edge, t, r, d = box
            mask[
                max(t - y - 1, 0) : d - y + 1, max(left_edge - x - 1, 0) : r - x + 1
            ] = 0
        n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n > 2700:
            # Suppress isolated dots only in a textured scene with heavy lettering.
            if typical < 45:
                continue
            n, ids, stats, _ = cv2.connectedComponentsWithStats(cv2.medianBlur(mask, 5))
            if n > 2700:
                continue
        for k in range(1, n):
            a, b, w, h, size = stats[k].tolist()
            if w < 0.52 * gap or w < 32 or size > max(42, 1.7 * typical) * w:
                continue
            m = (ids[b : b + h, a : a + w] == k).astype(np.uint8)
            trim = (
                max(0, max(t[2] for t in left) + 1 - x - a),
                max(0, x + a + w - min(t[0] for t in right) + 1),
            )
            for curve, width in paths(m, trim):
                line = [[p + x + a, q + y + b] for p, q in curve]
                start, end = line[0], line[-1]
                i = closest(start, left, -1, line[1])
                j = closest(end, right, 1, line[-2])
                if i is None or j is None:
                    continue
                fraction = coverage(mask[b : b + h, a : a + w], curve)
                if not fraction:
                    continue
                measure = dict(
                    layer=name,
                    width=width,
                    ends=[start, end],
                    curve=line,
                    fraction=fraction,
                )
                results.append((i, j + len(left), measure))
    return results


def enclosed(rgb, left, right, observed):
    """Recheck compact or dense lists from independent threshold views.

    Enclosure outlines often join otherwise separate edges in one blob.
    A shaft must reappear under another sampling of the page, have the
    same two owners, and follow the ink at the original resolution.
    """
    from collections import defaultdict
    from math import dist

    from . import alignment, frame_paths, ridges

    h = median(dimension(b)[1] for b in left + right)
    left_edge = max(b[2] for b in left) + 1
    u = min(b[0] for b in right) - 1
    y = max(0, int(min(b[1] for b in left + right) - h))
    v = min(len(rgb), int(max(b[3] for b in left + right) + h))
    if not max(52, 2 * h) < u - left_edge < min(1250, h * 28):
        return []
    region = rgb[y:v, left_edge:u]
    dark = np.min(region, axis=-1)
    original = (dark < 211).astype(np.uint8)
    if not 0.002 < original.mean() < 0.29:
        return []
    hits = defaultdict(list)
    scale = 0.72 if h >= 32 else 1.0
    trials = [(1.0, 170), (scale, 183), (1.0, 122), (scale, 145)]
    if h >= 40:
        trials.extend([(0.83, 157), (0.63, 165)])
    for idx, (zoom, level) in enumerate(trials):
        source = (
            dark
            if zoom == 1
            else cv2.resize(dark, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
        )
        mask = (source < level).astype(np.uint8)
        if mask.mean() > 0.24:
            continue
        for p, q, width, *_ in ridges.strokes(mask, limit=75):
            if q[0] < p[0]:
                p, q = q, p
            if q[0] - p[0] < 0.56 * mask.shape[1] or width > 0.39 * h * zoom:
                continue
            if p[0] < 0.9 or q[0] > mask.shape[1] - 1.9:
                continue
            a, b = p / zoom + (left_edge, y), q / zoom + (left_edge, y)
            i = alignment.anchor(a, b, left, -1)
            j = alignment.anchor(b, a, right, 1)
            if i is None or j is None:
                continue
            # A broken run may disappear against the list margins. Never
            # take a middle segment for a complete path when its line resumes.
            if ridges.separated(mask, p, q, width) is not None:
                continue
            if ridges.separated(mask, q, p, width) is not None:
                continue
            tips = np.rint([a, b]).astype(int)
            line = tips - (left_edge, y)
            if not frame_paths.direct(original, *line):
                continue
            fraction = coverage(original, line)
            if fraction is None:
                continue
            ends = tips.tolist()
            hit = dict(
                ends=ends,
                curve=ends,
                width=float(width / zoom),
                layer="contrast",
                fraction=fraction,
            )
            hits[i, j + len(left)].append((idx, hit))
    extra = []
    prior = {(i, j) for i, j, o in observed}
    for (i, j), views in hits.items():
        if (i, j) in prior:
            continue
        for idx, v in views:
            close = {
                k
                for k, w in views
                if all(
                    dist(p, q) <= max(5, 0.18 * h) for p, q in zip(v["ends"], w["ends"])
                )
            }
            if len(close) < 2:
                continue
            extra.append((i, j, dict(v, views=len(close))))
            break
    unique = prior | {(i, j) for i, j, v in extra}
    # There may be an oversized bank of unused destinations. A single
    # severed line should not suppress the other complete assignments.
    covered = len({p for pair in unique for p in pair})
    smaller = min(len(left), len(right))
    if len(unique) < 3 or (
        covered < 0.54 * (len(left) + len(right))
        and (
            smaller < 4
            or min(len({pair[i] for pair in unique}) for i in (0, 1)) < 0.75 * smaller
        )
    ):
        return []
    return extra
