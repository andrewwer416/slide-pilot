"""A second reconstruction using cross sections of the actual ink.

A mask can treat two parallel lines three pixels apart as a single line.
Maintain separate local contrast maxima, constrain turns at the ends of
runs, and reject shared or unsupported sections between pictures.
"""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from .geometry import dot, unit
from .labels import box_dist, center
from .mask import contrast
from .patterns import samples


def frame_mask(boxes, shape):
    mask = np.zeros(shape, np.uint8)
    for x, y, u, v in boxes:
        cv2.rectangle(mask, (x, y), (u, v), 1, -1)
    return cv2.erode(mask, np.ones((53, 53), np.uint8))


def spans(ridge, field, occupied):
    all = []
    for vertical in (False, True):
        r, w, m = (a.T.copy() if vertical else a for a in (ridge, field, occupied))
        # Local transverse peaks persist through neighboring columns.
        smooth = cv2.blur(r.astype(np.float32), (7, 1))
        local = cv2.dilate(smooth, np.ones((5, 1), np.uint8))
        active = (
            (smooth >= 0.81 * local) & (smooth > 22) & (w > 11) & (m == 0)
        ).astype(np.uint8)
        for length in (9, 38):
            mask = cv2.morphologyEx(
                active, cv2.MORPH_CLOSE, np.ones((1, length | 1), np.uint8)
            )
            candidates = np.transpose(
                np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
            ).reshape(-1, 2, 2)
            for (i, a), (_, z) in candidates[
                (candidates[:, 1, 1] - candidates[:, 0, 1]) >= 37
            ].tolist():
                score = smooth[i, a:z].mean()
                support = (w[i, a:z] > 74).mean()
                density = (r[i, a:z] > 18).mean()
                peak = (smooth[i, a:z] == local[i, a:z]).mean()
                if support < 0.48 or density < 0.60 or score < 24 or peak < 0.08:
                    continue
                key = score + density * 12 + peak * 43 + support * 13
                if length > 10 and density < 0.86:
                    continue
                all.append((key, i, a, z, vertical, round(density, 3)))
    results = []
    for key, i, a, z, vertical, dens in sorted(all, reverse=True):

        def duplicate(v):
            f, t, u, d, zv = v
            return (
                d == vertical
                and abs(f - i) < 3
                and min(u, z) - max(a, t) > 0.58 * min(u - t, z - a)
            )

        sup = next((n for n, v in enumerate(results) if duplicate(v)), None)
        if sup is not None:
            f, t, u, d, zv = results[sup]
            if abs(f - i) < 2:
                results[sup] = (f, min(t, a), max(u, z), d, min(zv, dens))
            continue
        results.append((i, a, z, vertical, dens))
    return results


def segments(ridge, field, occupied):
    lines = []
    for offset, a, b, vert, density in spans(ridge, field, occupied):
        lines.append(
            ((offset, a), (offset, b - 1)) if vert else ((a, offset), (b - 1, offset))
        )
    if len(lines) > 155:
        return []
    # A diagonal joining a pair of elbows often survives as one clear
    # oblique line even when a nearby intersection splits a skeleton.
    sig = ((field > 103) & (ridge > 22) & (occupied == 0)).astype(np.uint8)
    if np.mean(sig) > 0.09:
        return lines
    peaks = cv2.HoughLinesP(
        sig, 1, np.pi / 720, threshold=80, minLineLength=115, maxLineGap=10
    )
    if peaks is None or len(peaks) > 440:
        return lines
    angles = []
    for x, y, u, v in peaks.reshape(-1, 4).tolist():
        if min(abs(x - u), abs(y - v)) < 0.05 * max(abs(x - u), abs(y - v)):
            continue
        pts = ((x, y), (u, v))
        angles.append((dist(*pts), pts))
    for _, (p, q) in sorted(angles, reverse=True):
        if any(
            max(
                abs(dot((z[0] - a[0], z[1] - a[1]), (-unit(a, b)[1], unit(a, b)[0])))
                for z in [p, q]
            )
            < 5
            and (
                dist(a, p) + dist(b, p) < dist(a, b) + 35
                or dist(a, q) + dist(b, q) < dist(a, b) + 35
            )
            for a, b in lines
        ):
            continue
        lines.append((p, q))
    return lines if len(lines) <= 155 else []


def joins(lines):
    ranked = defaultdict(list)
    for i, line_segment in enumerate(lines):
        for j, m in enumerate(lines[:i]):
            if abs(dot(unit(*line_segment), unit(*m))) > 0.65:
                continue
            for x, p in enumerate(line_segment):
                for y, q in enumerate(m):
                    d = dist(p, q)
                    if d > 36:
                        continue
                    u, v = unit(p, line_segment[1 - x]), unit(q, m[1 - y])
                    a, b = q[0] - p[0], q[1] - p[1]
                    denom = u[0] * v[1] - u[1] * v[0]
                    t = (v[1] * a - v[0] * b) / denom
                    s = (u[1] * a - u[0] * b) / denom
                    # Allow trimming past a corner where two slanted
                    # strokes nearly touch. Do not extrapolate across space.
                    if min(t, s) < -7 or min(abs(t), abs(s)) > 6:
                        continue
                    c = (round(p[0] + t * u[0]), round(p[1] + t * u[1]))
                    ranked[i, x].append((d, j, y, c))
                    ranked[j, y].append((d, i, x, c))
    links = {}
    for v, pairs in ranked.items():
        d, k, j, c = min(pairs)
        if min(ranked[k, j])[1:3] == v:
            links[v] = (k, j, c)
    return links


def junctions(lines, links):
    blocked = set()
    for i, line_segment in enumerate(lines):
        for k, p in enumerate(line_segment):
            if (i, k) in links:
                continue
            for j, (a, b) in enumerate(lines):
                if i == j or min(dist(p, a), dist(p, b)) < 15:
                    continue
                u = unit(a, b)
                v = (p[0] - a[0], p[1] - a[1])
                if not 0 < dot(v, u) < dist(a, b):
                    continue
                if abs(v[0] * u[1] - v[1] * u[0]) > 5:
                    continue
                if abs(dot(unit(*line_segment), u)) > 0.55:
                    continue
                blocked.update([i, j])
    return blocked


def walks(lines):
    links = joins(lines)
    blocked = junctions(lines, links)
    seen = set()
    for i, line_segment in enumerate(lines):
        for k, p in enumerate(line_segment):
            if i in seen or (i, k) in links:
                continue
            j, t = i, k
            out = [p]
            ok = True
            while j not in seen and len(out) < 21:
                seen.add(j)
                if j in blocked:
                    ok = False
                turn = links.get((j, 1 - t))
                if turn is None:
                    if ok:
                        yield out + [lines[j][1 - t]]
                    break
                j, t, q = turn
                out.append(q)


def landing(p, q, boxes):
    direction = unit(q, p)
    options = []
    for j, b in enumerate(boxes):
        d = box_dist(b, p)
        if d > 16:
            continue
        c = center(b)
        if dot(direction, unit(p, c)) < 0.42:
            continue
        if (
            min(
                box_dist(b, (p[0] + direction[0] * m, p[1] + direction[1] * m))
                for m in (4, 14, 26)
            )
            > 2
        ):
            continue
        options.append((d, j))
    if not options:
        return None
    options.sort()
    if len(options) > 1 and options[1][0] - options[0][0] < 9:
        return None
    return options[0][1]


def observed(pts, peak, strength, annotation):
    x, y = samples(pts)
    if (
        min(x) < 0
        or min(y) < 0
        or max(x) >= strength.shape[1]
        or max(y) >= strength.shape[0]
    ):
        return
    ridge = strength[y, x]
    trust = peak[y, x]
    value = trust > 86
    ink = ridge > 20
    holes = np.flatnonzero(ink & value)
    if len(holes) < 76 or value.mean() < 0.83 or ink.mean() < 0.77:
        return
    cuts = []
    for a, b in zip(holes, holes[1:]):
        if b - a < 11:
            continue
        if b - a > 39 or np.mean(annotation[y[a:b], x[a:b]] > 95) < 0.22:
            return
        cuts.append([[int(x[n]), int(y[n])] for n in (a, b)])
    return dict(
        coverage=round(float(ink.mean()), 3),
        supported=round(float(value.mean()), 3),
        occlusions=cuts,
    )


def measure(rgb, b, c, boxes):
    ridge = contrast(rgb)
    field = np.maximum(b[0], c[0])
    mask = frame_mask(boxes, field.shape)
    paths = segments(ridge, field, mask)
    k = np.ones((3, 3), np.uint8)
    peak = cv2.dilate(field, k)
    strength = cv2.dilate(ridge, k)
    annotation = cv2.dilate(np.maximum(b[2], b[3]), k)
    for pts in walks(paths):
        a = landing(*pts[:2], boxes)
        z = landing(*pts[:-3:-1], boxes)
        if a is None or z is None or a == z:
            continue
        evidence = observed(pts, peak, strength, annotation)
        if evidence:
            yield (
                a,
                z,
                dict(
                    edges=[pts],
                    ends=[dict(xy=pts[j]) for j in (0, -1)],
                    profile=evidence,
                ),
            )
