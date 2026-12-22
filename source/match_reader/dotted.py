"""Verify regular strings of separate compact marks between closed shapes."""

from math import dist

import cv2
import numpy as np

from . import decision, enclosures


def strings(m):
    # Dots occupy disconnected components. Use their centers to seed lines.
    n, _, stats, loc = cv2.connectedComponentsWithStats(m)
    if not 8 < n < 9200:
        return
    w, h, s = stats[1:, 2:].T
    keep = (
        (np.minimum(w, h) >= 2)
        & (np.maximum(w, h) <= 14)
        & (s >= 6)
        & (s > 0.44 * w * h)
        & (w < 1.9 * h)
        & (h < 1.9 * w)
    )
    if not 7 <= keep.sum() <= 540:
        return
    points = loc[1:][keep]
    area = s[keep]
    radii = np.sqrt(area)
    ink = np.zeros_like(m)
    x, y = np.rint(points).astype(int).T
    ink[y, x] = 255
    lines = cv2.HoughLinesP(ink, 1.45, np.pi / 360, 6, minLineLength=44, maxLineGap=20)
    if lines is None or len(lines) > 100:
        return
    for p, q in lines.astype(float).reshape(-1, 2, 2):
        axis = (q - p) / dist(q, p)
        d = (points - p) @ axis
        offset = np.abs((points - p) @ [-axis[1], axis[0]])
        ids = np.flatnonzero((offset <= 1.5) & (d >= -9) & (d <= dist(q, p) + 9))
        if len(ids) < 5:
            continue
        ids = ids[np.argsort(d[ids])]
        # Hough often finds only the middle of a dotted stroke. Refit to
        # the component centers and extend by one *observed* tick at a time.
        step = np.median(np.diff(d[ids]))
        if step < 3.5:
            continue
        unit = cv2.fitLine(
            points[ids].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01
        ).ravel()
        axis = unit[:2] if axis @ unit[:2] > 0 else -unit[:2]
        d = (points - unit[2:]) @ axis
        offset = np.abs((points - unit[2:]) @ [-axis[1], axis[0]])
        for sign in (-1, 1):
            for _ in range(60):
                end = ids[0] if sign < 0 else ids[-1]
                valid = (offset < 1.45) & (
                    np.abs(sign * (d - d[end]) - step) < max(1.2, step * 0.24)
                )
                indices = np.flatnonzero(valid)
                if len(indices) != 1:
                    break
                ids = np.r_[indices, ids] if sign < 0 else np.r_[ids, indices]
        if len(ids) < 7:
            continue
        width = np.median(radii[ids])
        steps = np.diff(d[ids])
        pitch = np.median(steps)
        if not max(4, 1.26 * width) < pitch < min(21, 3.9 * width):
            continue
        if np.max(abs(steps - pitch)) > max(1.2, 0.24 * pitch):
            continue
        if np.max(abs(radii[ids] - width)) > 0.43 * width:
            continue
        if (
            np.count_nonzero(
                (offset >= 2.5)
                & (offset < 2 * pitch)
                & (d >= d[ids[0]])
                & (d <= d[ids[-1]])
            )
            > len(ids) * 0.5
        ):
            continue
        yield points[ids], float(pitch)


def hit(p, q, frames, pitch):
    axis = (p - q) / dist(p, q)
    options = []
    for i, f in enumerate(frames):
        if f.has(p):
            continue
        gap = -cv2.pointPolygonTest(f.hull, tuple(map(float, p)), True)
        if gap > min(26, 2.8 * pitch):
            continue
        if not f.has(p + axis * (gap + 7)):
            continue
        options.append(i)
    if len(options) == 1:
        return options[0]


def supplement(rgb, result):
    """Only attach a separately witnessed style to registered objects."""
    lines = result.get("lines", [])
    if not 3 <= len(lines) <= 42 or any(not v.get("surface") for v in lines):
        return result
    if any(not v.get("box") for v in lines):
        return result
    frames = [enclosures.rectangle(v["surface"]) for v in lines]
    rows = list(result["rows"])
    covered = {tuple(sorted((r["a"], r["b"]))) for r in rows if r.get("b") is not None}
    added = 0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for dots, step in strings((gray < 182).astype(np.uint8)):
        p, q = dots[0], dots[-1]
        i, j = hit(p, q, frames, step), hit(q, p, frames, step)
        if i is None or j is None or i == j:
            continue
        pair = tuple(sorted((i, j)))
        if pair in covered:
            continue
        if any(f.has(x) for x in dots for f in frames):
            continue
        pts = np.rint(dots).astype(int).tolist()
        rows.append(
            dict(
                a=i,
                b=j,
                ends=[pts[0], pts[-1]],
                path=[pts],
                reason="matched",
                stage="repeated dots",
                native=False,
                support=["dot spacing", "two contacts"],
                marks=len(pts),
                joints=[],
                sockets=[None, None],
                surfaces=[list(frames[k].box) for k in (i, j)],
            )
        )
        covered.add(pair)
        added += 1
    if not added:
        return result
    return dict(
        result,
        rows=rows,
        pairs=decision.format_pairs(lines, rows),
        inspection=dict(result["inspection"], dotted=added),
    )
