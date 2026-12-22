"""Restore the last visible pixels where object masking trimmed a displayed path.

A tracing mask covers the captioned shape plus a narrow margin. Revisit that
margin after deciding the answer. Require an unbroken run of matching ink,
and stop before the surface or any missing sample. This never decides a pair.
"""

from math import dist

import cv2
import numpy as np

from . import geometry, proof


def measured(rgb, path, body):
    from .landing import border

    p = path[0]
    far = next((v for v in path[1:] if dist(p, v) > 21), None)
    if far is None:
        return
    contour = np.array(body["outline"], np.float32)
    d = -cv2.pointPolygonTest(contour, tuple(p), True)
    if not 3 <= d <= 20:
        return
    direction = geometry.unit(far, p)
    length = border(body["outline"], p, direction)
    if length is None or not d - 1 <= length <= 23 or length > d * 1.65:
        return
    # Sample the original color on both sides of the stroke. The first
    # ten samples lie on the existing walk, the rest in the masked margin.
    length = int(length)
    t = np.arange(-10, length + 1, dtype=np.float32)
    cross = np.arange(-9, 10, dtype=np.float32)
    u, v = direction
    x = p[0] + t[:, None] * u - cross[None, :] * v
    y = p[1] + t[:, None] * v + cross[None, :] * u
    pixels = cv2.remap(
        rgb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)
    mid = pixels[:, 6:13]
    a, b = np.median(pixels[:, :3], axis=1), np.median(pixels[:, -3:], axis=1)
    # Bilateral contrast rejects the transition at a fill boundary.
    strength = np.minimum(
        np.linalg.norm(mid - a[:, None], axis=2),
        np.linalg.norm(mid - b[:, None], axis=2),
    )
    core = mid[np.arange(10), np.argmax(strength[:10], axis=1)]
    ref = np.median(core, axis=0)
    peak = np.median(strength[:10].max(1))
    if peak < 38 or np.median(np.linalg.norm(core - ref, axis=1)) > 31:
        return
    delta = np.linalg.norm(mid - ref, axis=2)
    keep = (strength > max(27, 0.40 * peak)) & (delta < min(60, 0.57 * peak))
    # Use an actual contrast peak near the extrapolated tangent in each
    # column. No interpolation across missing columns is permitted.
    observed = [p]
    offset = 0
    for i in range(11, len(t)):
        active = np.flatnonzero(keep[i])
        if not len(active):
            break
        idx = int(
            active[
                np.argmax(
                    strength[i, active]
                    - 0.65 * delta[i, active]
                    - 9 * np.abs(active - 3 - offset)
                )
            ]
        )
        if abs(idx - 3 - offset) > 1:
            break
        offset = idx - 3
        point = [round(float(x[i, idx + 6])), round(float(y[i, idx + 6]))]
        if cv2.pointPolygonTest(contour, tuple(point), True) > 0.5:
            break
        if point != observed[-1]:
            observed.append(point)
    if len(observed) >= 3 and dist(p, observed[-1]) >= 2:
        return observed


def extend(rgb, rows, owners):
    for row in rows:
        if (
            row.get("b") is None
            or row.get("native")
            or row.get("bridges")
            or row.get("interval")
        ):
            continue
        if not (row["a"] in owners or row["b"] in owners):
            continue
        walk = proof.route(row)
        if not walk:
            continue
        original = row["ends"]
        ends = list(original)
        extras = []
        for side, k in enumerate((row["a"], row["b"])):
            if k not in owners:
                continue
            path = walk[::-1] if side else walk
            if dist(path[0], original[side]) > 2:
                continue
            final = measured(rgb, path, owners[k])
            if final:
                extras.append(final)
                ends[side] = final[-1]
        if extras:
            updated = dict(row, path=list(row["path"]) + extras, ends=ends)
            if proof.walkable(updated):
                row.update(path=updated["path"], ends=ends, trimmed_ends=original)


def continuation(rgb, path):
    """Follow a colored ridge obscured by the soft mask at a card edge.

    Some strokes arrive at a shallow angle and run along the border.
    Unroll the local image in the direction of travel. Require the same
    color, narrow width, bilateral contrast and continuity in every column.
    """
    p = path[0]
    far = next((q for q in path if dist(p, q) > 18), None)
    if far is None:
        return
    u, v = geometry.unit(far, p)
    start, mid = 12, 40
    t = np.arange(-start, 65, dtype=np.float32)[:, None]
    offsets = np.arange(-mid, mid + 1, dtype=np.float32)[None, :]
    x = p[0] + u * t - v * offsets
    y = p[1] + v * t + u * offsets
    px = cv2.remap(rgb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(
        np.float32
    )
    core = px[:, 7:-7]
    # Spread the two side samples far enough to clear a four-pixel stroke.
    strength = np.minimum(
        np.linalg.norm(core - px[:, :-14], axis=2),
        np.linalg.norm(core - px[:, 14:], axis=2),
    )
    center = mid - 7
    local = slice(center - 3, center + 4)
    ids = (
        np.argmax(strength[:start, local] - 8 * np.abs(np.arange(-3, 4)), axis=1)
        + center
        - 3
    )
    before = core[np.arange(start), ids]
    ink = np.median(before, axis=0)
    peak = np.median(strength[np.arange(start), ids])
    if (
        np.ptp(ink) < 48
        or peak < 60
        or np.percentile(np.linalg.norm(before - ink, axis=1), 80) > 34
    ):
        return
    delta = np.linalg.norm(core - ink, axis=2)
    like = (delta < min(56, 0.5 * peak)) & (strength > max(34, 0.42 * peak))
    current = center
    travel = []
    trace = [p]
    for k in range(start, len(like)):
        hits = np.flatnonzero(like[k])
        active = hits[np.abs(hits - current) <= 2]
        if not len(active):
            break
        pivot = active[np.argmin(np.abs(active - current))]
        a = b = int(pivot)
        while a > 0 and like[k, a - 1]:
            a -= 1
        while b < len(like[k]) - 1 and like[k, b + 1]:
            b += 1
        if b - a > 6 or a <= 0 or b == len(like[k]) - 1:
            break
        idx = (a + b) / 2
        if abs(idx - current) > 1.6 or (
            len(travel) > 7 and abs(idx - travel[-8]) > 7.6
        ):
            break
        travel.append(idx)
        current = idx
        if k == start:
            continue
        pt = [
            round(p[0] + (k - start) * u - (idx - center) * v),
            round(p[1] + (k - start) * v + (idx - center) * u),
        ]
        if not (1 <= pt[0] < rgb.shape[1] - 1 and 1 <= pt[1] < rgb.shape[0] - 1):
            break
        if pt != trace[-1]:
            trace.append(pt)
    if len(travel) >= 65 or len(trace) < 4 or dist(trace[0], trace[-1]) < 3:
        return
    return trace


def complete(rgb, rows):
    for row in rows:
        if (
            row.get("b") is None
            or row.get("bridges")
            or row.get("interval")
            or row.get("intermittent")
            or row.get("native")
        ):
            continue
        walk = proof.route(row)
        if not walk:
            continue
        ends = list(row["ends"])
        extras = []
        for i, way in enumerate((walk, walk[::-1])):
            if dist(ends[i], way[0]) > 2:
                continue
            extra = continuation(rgb, way)
            if extra:
                extras.append(extra)
                ends[i] = extra[-1]
        if extras:
            v = dict(row, path=list(row["path"]) + extras, ends=ends)
            if proof.walkable(v):
                row.update(path=v["path"], ends=ends, boundary_ends=row["ends"])
