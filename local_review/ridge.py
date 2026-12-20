"""Follow local thin-ink ridges independently from each subject boundary."""

from itertools import combinations

import cv2
import numpy as np

from stroke_review.walk import _axis


def runs(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(changes[::2], changes[1::2])


def seed(raw, mask, boxes, scale):
    """Pin start and outgoing tangent using only local transverse slices."""
    outer = max(7, round(10 * scale))
    inner = max(2, round(3 * scale))
    depth = outer - inner
    h, w = raw.shape
    for key, b in boxes.items():
        x, y, r, t = b
        for axis, sign, at, start, end in (
            (0, -1, x, y, t),
            (0, 1, r, y, t),
            (1, -1, y, x, r),
            (1, 1, t, x, r),
        ):
            j = at + sign * outer
            if (
                j < 0
                or j >= raw.shape[1 - axis]
                or not 0 <= at <= raw.shape[1 - axis]
                or end - start < 7
            ):
                continue
            lo = max(0, start - depth)
            hi = min(raw.shape[axis], end + depth)
            view = raw if axis == 1 else raw.T
            a, bline = view[at + sign * inner, lo:hi], view[j, lo:hi]
            for p, q in runs(bline >= 29):
                if q - p > max(5, 4 * scale):
                    continue
                center = (p + q - 1) / 2
                i, j2 = max(0, p - depth), min(len(a), q + depth)
                if j2 <= i:
                    continue
                candidates = []
                for aa, bb in runs(a[i:j2] >= 24):
                    v = (aa + bb - 1) / 2 + i
                    if abs(v - center) > depth * 1.4:
                        continue
                    land = lo + v + (v - center) * inner / depth
                    if not start + 0.5 <= land <= end - 0.5:
                        continue
                    pin = np.array([at, land]) if axis == 0 else np.array([land, at])
                    target = (
                        np.array([j, center + lo])
                        if axis == 0
                        else np.array([center + lo, j])
                    )
                    # Demand visible support through the approach, including
                    # pixels inside the region masked by other estimators.
                    xs, ys = np.rint(np.linspace(pin, target, outer + 1)).astype(int).T
                    if (
                        np.mean(mask[ys[2:].clip(0, h - 1), xs[2:].clip(0, w - 1)])
                        < 0.72
                    ):
                        continue
                    delta = target - pin
                    candidates.append(
                        (abs(v - center), pin, target, delta / np.linalg.norm(delta))
                    )
                if candidates:
                    _, pin, target, heading = min(candidates, key=lambda v: v[0])
                    yield key, pin, target, heading


theta = np.radians(np.arange(-104, 105, 8))
rotation = np.stack((np.cos(theta), np.sin(theta)), axis=1)
bias = (1 - np.cos(theta)) * 0.14
along = np.arange(2, 12)


def walk(raw, coverage, seed, scale):
    key, pin, pos, heading = seed
    h, w = raw.shape
    step = max(1, scale)
    points = [pin, pos]
    for _ in range(195):
        # Advance by local tangent. Do not let a far-away caption influence
        # where a route turns or what pixel wins at an intersection.
        dx, dy = heading
        rays = rotation @ np.array([[dx, dy], [-dy, dx]])
        locations = pos + rays[:, None, :] * (along * step)[:, None]
        x, y = np.rint(locations).astype(int).transpose(2, 0, 1)
        if x.min() < 0 or y.min() < 0 or x.max() >= w or y.max() >= h:
            break
        ink = raw[y, x]
        good = coverage[y, x]
        # Prefer near-axis ink to the blurred skirt around it.
        weight = 0.60 * good + 0.40 * np.minimum(1, ink / 95)
        scores = weight.mean(1) - bias
        best = scores.argmax()
        # Near an elbow the tangent loses support abruptly. Follow the
        # last supported pixel to the corner before testing the next bend.
        if scores[best] < 0.63:
            partial = weight[:, :5].mean(1) - bias
            best = partial.argmax()
            if partial[best] < 0.57:
                break
            offset = 3
        else:
            offset = 5
        route = locations[best]
        heading = rays[best]
        nxt = route[offset]
        # Recenter on the original thin ridge, using a local cross-section.
        span = np.arange(-2, 3)
        cross = np.array([-heading[1], heading[0]])
        xy = nxt + span[:, None] * cross
        u, v = np.rint(xy).astype(int).T
        if u.min() < 0 or v.min() < 0 or u.max() >= w or v.max() >= h:
            break
        levels = raw[v, u].astype(float)
        if levels.max() >= 24:
            nxt = nxt + cross * (levels @ span) / levels.sum()
        if len(points) > 9 and np.linalg.norm(nxt - points[-8]) < 6 * scale:
            break
        points.append(nxt)
        pos = nxt
    return key, np.array(points)


def profile(p, n=64):
    dist = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    frac = np.linspace(0, dist[-1], n)
    return np.column_stack([np.interp(frac, dist, axis) for axis in p.T])


def eligible(image, node, point):
    quad = node.get("quad")
    if quad:
        dx, dy = (np.asarray(quad[1]) - quad[0]) * image.size
        # Oblique side comments are unsafe without an independent frame.
        if abs(dy) > 0.095 * abs(dx):
            return False
    left, top, right, bottom = np.asarray(node["box"]) * (image.size * 2)
    u, v = point
    if min(abs(u - left), abs(u - right)) < min(abs(v - top), abs(v - bottom)):
        frac = (v - top) / (bottom - top)
    else:
        frac = (u - left) / (right - left)
    return 0.16 <= frac <= 0.84


def match(traces, scale):
    for (a, p), (b, q) in combinations(traces, 2):
        if a == b:
            continue
        dp = np.linalg.norm(p - q[1], axis=1)
        dq = np.linalg.norm(q - p[1], axis=1)
        ii = np.flatnonzero(dp <= 6 * scale)
        jj = np.flatnonzero(dq <= 6 * scale)
        if not len(ii) or not len(jj):
            continue
        i = ii[0] + dp[ii[0] : ii[0] + 3].argmin()
        j = jj[0] + dq[jj[0] : jj[0] + 3].argmin()
        if min(i, j) < 4 or max(dp[i], dq[j]) > 6 * scale:
            continue
        if (p[i] - p[i - 2]) @ (q[1] - q[0]) >= 0 or (q[j] - q[j - 2]) @ (
            p[1] - p[0]
        ) >= 0:
            continue
        left = profile(np.vstack((p[: i + 1], q[1], q[0])))
        right = profile(np.vstack((q[: j + 1], p[1], p[0])))[::-1]
        distances = np.linalg.norm(left - right, axis=1)
        if distances.max() > 10 * scale:
            continue

        # Small shifts in arclength accumulate at corners. Compare each point
        # to the other walk within a short neighborhood of its own position.
        def along_error(line, other):
            start, end = other[:-1], other[1:]
            delta = end - start
            diff = line[:, None, :] - start
            dot = (diff * delta).sum(2) / np.maximum(1e-6, (delta * delta).sum(1))
            lateral = diff - dot.clip(0, 1)[:, :, None] * delta
            return np.linalg.norm(lateral, axis=2).min(1)

        if distances.mean() > 2 * scale:
            errors = np.r_[along_error(left, right), along_error(right, left)]
            if errors.mean() > 1.6 * scale or errors.max() > 6 * scale:
                continue
        # Use the first walk, keeping the other as a route-level witness.
        path = np.vstack((p[: i + 1], q[0]))
        yield a, b, path


def trace(image, nodes):
    if (
        not 2 <= len(nodes) <= 96
        or _axis(nodes)
        or min(image.size) < 64
        or max(image.size) > 2000
    ):
        return []
    if len({n["id"] for n in nodes}) != len(nodes):
        return []
    scale = max(0.7, max(image.size) / 1000)
    src = np.asarray(image.convert("RGB"))
    raw = cv2.absdiff(src, cv2.medianBlur(src, 11)).max(2)
    mask = cv2.dilate((raw >= 21).astype(np.uint8), np.ones((3, 3), np.uint8))
    boxes = {
        n["id"]: np.rint(np.array(n["box"]) * (image.size * 2)).astype(int)
        for n in nodes
        if n.get("preferred") and not n.get("nested_in")
    }
    seeds = list(seed(raw, mask, boxes, scale))
    if len(seeds) > 140:
        return []
    return [walk(raw, mask, s, scale) for s in seeds]


def find(image, nodes):
    scale = max(0.7, max(image.size) / 1000)
    out = {}
    index = {n["id"]: n for n in nodes}
    for a, b, path in match(trace(image, nodes), scale):
        if (
            len(path) < 10
            or not eligible(image, index[a], path[0])
            or not eligible(image, index[b], path[-1])
        ):
            continue
        pts = cv2.approxPolyDP(path.astype(np.float32), 1.8 * scale, False).reshape(
            -1, 2
        )
        if not 2 <= len(pts) <= 40:
            continue
        out[frozenset((a, b))] = dict(a=a, b=b, path=(pts / image.size).tolist())
    # A stroke that continues through a word is safer than treating that
    # word as an endpoint of exactly the same stroke.
    result = []
    ordered = sorted(
        out.values(),
        key=lambda p: (
            -np.linalg.norm(
                np.diff(np.array(p["path"]) * image.size, axis=0), axis=1
            ).sum()
        ),
    )
    tips = []
    for item in ordered:
        ends = [
            (item[k], np.array(item["path"][j]) * image.size)
            for k, j in [("a", 0), ("b", -1)]
        ]
        if any(
            key == other and np.linalg.norm(x - y) < 7 * scale
            for key, x in ends
            for other, y in tips
        ):
            continue
        tips.extend(ends)
        result.append(item)
    return result
