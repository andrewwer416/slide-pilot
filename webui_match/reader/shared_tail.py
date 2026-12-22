"""Check whether two proposed matches are borrowing the same final stroke.

A long shared approach can be correct. Inspect the actual entrance into
the common section. At a marked join, keep both branches. Else require
a smooth through-route and independent evidence that the turning stroke
stops there. A difference in curvature by itself is never sufficient.
"""

from itertools import combinations
from math import dist

import cv2
import numpy as np

from . import geometry, proof


def samples(row):
    path = np.asarray(proof.route(row), np.float64)
    if len(path) < 2:
        return
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if not 260 <= distance[-1] <= 3500:
        return
    x = np.arange(0, distance[-1])
    return np.column_stack([np.interp(x, distance, col) for col in path.T])


def split(c, other, shape):
    # Ignore small differences in where the two observations end on a
    # destination card. All of the preceding common stem must coincide.
    band = np.zeros(shape, np.uint8)
    cv2.polylines(band, [np.rint(other).astype(np.int32)], False, 1, 12)
    x, y = np.rint(c[:-24]).astype(np.int32).T
    if x.min() < 0 or y.min() < 0 or x.max() >= shape[1] or y.max() >= shape[0]:
        return
    out = np.flatnonzero(band[y, x] == 0)
    if not len(out):
        return
    pos = int(out[-1])
    if pos >= 72 and len(c) - pos >= max(230, 0.42 * len(c)):
        return pos


def turn(c, pos, span):
    a = c[pos] - c[pos - span]
    b = c[pos + span] - c[pos]
    cosine = (a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1.0)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def strip(rgb, c):
    """Straighten a narrow strip following a measured path, with both margins."""
    u = np.arange(len(c))
    tangent = c[np.minimum(u + 6, u[-1])] - c[np.maximum(u - 6, 0)]
    normal = (
        tangent[:, ::-1]
        * [1.0, -1.0]
        / np.maximum(0.01, np.linalg.norm(tangent, axis=1)[:, None])
    )
    p = c[:, None] + normal[:, None] * np.arange(-12, 13)[None, :, None]
    img = cv2.remap(
        rgb,
        p.astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    mid = img[:, 9:16]
    bg = np.median(img[:, [0, 1, 2, 22, 23, 24]], axis=1)
    mark = mid[u, np.argmax(np.linalg.norm(mid - bg[:, None], axis=2), axis=1)]
    return img, bg, mark


def color(run):
    ref = np.median(run, axis=0)
    spread = np.linalg.norm(run - ref, axis=1)
    return ref, float(np.percentile(spread, 72))


def two_strokes(img, bg, ref):
    """A loop formed after two incidental intersections, seen in cross section."""
    delta = ref - bg
    amplitude = np.linalg.norm(delta, axis=1)
    ratio = np.sum((img - bg[:, None]) * delta[:, None], axis=2) / np.maximum(
        1, amplitude[:, None] ** 2
    )
    ink = (ratio[:, 2:-2] > 0.52).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 2), np.uint8))
    count = np.sum(
        np.diff(np.pad(ink.astype(np.int8), ((0, 0), (1, 1))), axis=1) == 1, axis=1
    )
    two = (count == 2) & (amplitude > 65)
    if len(two) < 80:
        return
    runs = np.flatnonzero(np.convolve(two.astype(int), np.ones(26), mode="valid") >= 22)
    if not len(runs):
        return
    end = int(runs[-1] + 26)
    if end + 24 <= len(two) and (count[end : end + 24] == 1).mean() > 0.75:
        return end


def contradiction(rgb, curved, p, through, q):
    first, background, ink = strip(rgb, curved)
    second, paper, steady = strip(rgb, through)
    origin, noise = color(ink[15 : p - 10])
    peer, spread = color(steady[15 : q - 10])
    tail, variation = color(ink[-117:-17])
    if max(noise, spread, variation) > 43 or dist(peer, tail) > 36:
        return
    if min(dist(origin, tail), dist(origin, peer)) > 65:
        # Different prefix ink. Follow it through the overlay until it
        # stops. A single missing pixel is often just JPEG attenuation.
        finish = min(p + 188, len(curved) - 35)
        zone = first[p:finish, 6:19, :]
        own = np.linalg.norm(zone - origin, axis=2)
        other = np.linalg.norm(zone - peer, axis=2)
        available = ((own < 56) & (own + 16 < other)).any(axis=1)
        absence = np.flatnonzero(
            np.convolve(available.astype(int), np.ones(18), mode="valid") < 2
        )
        if not len(absence):
            return
        end = int(absence[0])
        resumed = available[end + 12 : end + 55]
        if len(resumed) < 16 or resumed.mean() > 0.2:
            return
        return p + end, "Different paint ends at an unmarked crossing"
    if max(dist(origin, tail), dist(origin, peer)) < 30:
        # Even two black strokes can separate and meet twice. Let the
        # pixels on the far side testify to the second strand.
        after = slice(q + 14, min(q + 212, len(through) - 16))
        span = two_strokes(second[after], paper[after], peer)
        if span is not None:
            return (
                p + 14 + span,
                "Overlapping curves separate without a marked junction",
            )


def detached(rgb, layers, walk, other):
    """Reject a shortcut across blank pixels to a differently colored line.

    Require a long empty interval, a real free end near the departure and
    independent coverage of the contested part by the other stroke.
    """
    _, bg, ink = strip(rgb, walk)
    start, noise = color(ink[15:107])
    end, wobble = color(ink[-107:-15])
    if max(noise, wobble) > 34 or dist(start, end) < 86:
        return
    contrast = np.linalg.norm(ink - bg, axis=1)
    strong = np.flatnonzero(contrast > 45)
    if len(strong) < 205:
        return
    i = int(np.diff(strong).argmax())
    u, v = strong[i : i + 2]
    if u < 110 or v - u < 65 or len(walk) - v < 245:
        return
    if (contrast[:u] > 65).mean() < 0.88 or (contrast[v:] > 65).mean() < 0.86:
        return
    blank = walk[u + 9 : v - 9]
    x, y = np.rint(blank).astype(int).T
    h, w = rgb.shape[:2]
    if min(x.min(), y.min(), w - 1 - x.max(), h - 1 - y.max()) < 14:
        return
    if max(geometry.maximum(layers[1], point, 18) for point in blank[::9]) > 68:
        return
    if len(layers) > 3 and layers[3][y, x].max() > 78:
        return
    _, paper, paint = strip(rgb, other)
    peer, variation = color(paint[15:-15])
    if (
        variation > 40
        or dist(end, peer) > 40
        or (np.linalg.norm(paint - paper, axis=1) > 45).mean() < 0.91
    ):
        return
    shared = np.zeros((h, w), np.uint8)
    cv2.polylines(shared, [np.rint(other).astype(np.int32)], False, 1, 12)
    xx, yy = np.rint(walk[v:]).astype(int).T
    if (
        min(xx.min(), yy.min(), w - 1 - xx.max(), h - 1 - yy.max()) < 0
        or shared[yy, xx].mean() < 0.80
    ):
        return
    # Observe the tip on the original image ahead of the false turn.
    # No support from the predicted mask can fill in missing surface ink.
    vec = walk[u - 16] - walk[u - 64]
    if np.linalg.norm(vec) < 44:
        return
    vec /= np.linalg.norm(vec)
    ahead = walk[u - 16] + np.arange(150)[:, None] * vec
    cross, _, _ = strip(rgb, ahead)
    distance = np.linalg.norm(cross[:, 6:19, :] - start, axis=2)
    occupied = distance.min(axis=1) < 62
    stop = np.flatnonzero(
        np.convolve(occupied.astype(int), np.ones(22), mode="valid") == 0
    )
    if not len(stop) or stop[0] < 11:
        return
    k = int(stop[0]) - 1
    if occupied[:k].mean() < 0.97:
        return
    point = ahead[k] + vec[::-1] * [1, -1] * (int(np.argmin(distance[k])) - 6)
    x0, y0 = np.rint(point).astype(int)
    if min(x0, y0, w - 1 - x0, h - 1 - y0) < 23:
        return
    # A real elbow or change of color would leave the tip in a
    # second direction. Check the entire annulus, excluding the stem.
    from . import mask

    ring = mask.contrast(rgb[y0 - 22 : y0 + 23, x0 - 22 : x0 + 23])
    dy, dx = np.mgrid[-22:23, -22:23]
    radius = np.hypot(dx, dy)
    rest = (radius >= 9) & (radius <= 15) & (dx * vec[0] + dy * vec[1] > -0.79 * radius)
    if ring[rest].max() > 52:
        return
    return np.vstack([walk[: u - 15], point])


def contested(rgb, layers, a, b):
    for order, (arm, witness) in enumerate(((a, b), (b, a))):
        trace = detached(rgb, layers, arm, witness)
        if trace is None:
            continue
        clip = cv2.approxPolyDP(np.float32(trace), 0.8, False)
        path = np.rint(clip).astype(int).reshape(-1, 2).tolist()
        if len(path) >= 2:
            yield (
                order,
                "Visible free end before a gap to a different stroke",
                dict(path=[path], ends=[path[0], path[-1]]),
            )
    p = split(a, b, rgb.shape[:2])
    q = split(b, a, rgb.shape[:2])
    if p is None or q is None or dist(a[p], b[q]) > 25:
        return
    if max(geometry.maximum(layers[1], v, 22) for v in (a[p], b[q])) > 90:
        return
    for order, (x, u, y, v) in enumerate(((a, p, b, q), (b, q, a, p))):
        if turn(y, v, 66) > 9 or turn(y, v, 36) > 9:
            continue
        if not 18 < turn(x, u, 66) < 76 or turn(x, u, 36) < 10:
            continue
        finding = contradiction(rgb, x, u, y, v)
        if not finding:
            continue
        end, why = finding
        if end > len(x) - 32:
            continue
        clip = cv2.approxPolyDP(np.float32(x[: end + 1]), 0.8, False)
        path = np.rint(clip).astype(int).reshape(-1, 2).tolist()
        if len(path) >= 2:
            yield order, why, dict(path=[path], ends=[path[0], path[-1]])


def verify(rgb, layers, rows):
    matches = [i for i, row in enumerate(rows) if row.get("b") is not None]
    if len(matches) < 4 or len(matches) > 32:
        return
    cache = {}
    disputes = {}
    work = 0
    for i, j in combinations(matches, 2):
        a, b = rows[i], rows[j]
        if a["b"] != b["b"] or (a.get("native") and b.get("native")):
            continue
        if dist(a["ends"][1], b["ends"][1]) > 19:
            continue
        if a.get("junction") and b.get("junction"):
            continue
        for k in (i, j):
            if k not in cache:
                cache[k] = samples(rows[k])
        if cache[i] is None or cache[j] is None:
            continue
        work += 1
        if work > 42:
            return
        for index, why, stub in contested(rgb, layers, cache[i], cache[j]):
            k = (i, j)[index]
            r = rows[k]
            if r.get("native") or r.get("junction") or r.get("bridges"):
                continue
            disputes[k] = (why, stub, (j, i)[index])
    for k, (why, stub, witness) in disputes.items():
        if witness in disputes:
            continue
        rows[k] = dict(
            a=rows[k]["a"], b=None, reason="unconnected", rejection=why, open_trace=stub
        )
