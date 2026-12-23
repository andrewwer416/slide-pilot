"""Resolve short dotted branches in rows of captioned pictures.

Two marks in isolation are not a reliable connector. Estimate ink and
pitch from longer crossbars in the same drawing. Look separately for the
outgoing dashes and the illustrated subject above the next caption.
"""

import re
from math import dist
from statistics import median

import cv2
import numpy as np

from . import assign, choose


def _marks(field, delta, level, height):
    n, ids, stats, xy = cv2.connectedComponentsWithStats(np.uint8(field >= level))
    if n > 480:
        return
    for i, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if (
            min(w, h) < 2
            or max(w, h) > 0.32 * height
            or size < max(4, 0.001 * height**2, 0.30 * w * h)
        ):
            continue
        region = ids[y : y + h, x : x + w] == i
        color = np.median(delta[y : y + h, x : x + w][region], axis=0)
        yield (*xy[i], w, h, color)


def _contrast(rgb, x, y, u, v):
    patch = rgb[y:v, x:u].astype("f")
    return patch - np.median(patch.reshape(-1, 3), axis=0)


def _crossbar(rgb, a, b, h):
    x, y = a[2] + 3, max(a[1], b[1])
    u, v = b[0] - 3, min(a[3], b[3]) + 4
    if not 0.17 * h < u - x < 2.9 * h or v - y < 0.50 * h:
        return
    delta = _contrast(rgb, x, y, u, v)
    contrast = np.linalg.norm(delta, axis=2)
    for cut in (32, 44, 68, 94, 22):
        marks = list(_marks(contrast, delta, cut, h))
        for first in marks:
            row = sorted(
                (z for z in marks if abs(z[1] - first[1]) < max(2, 0.04 * h)),
                key=lambda z: z[0],
            )
            if len(row) < 3 or row[0] is not first:
                continue
            gaps = np.diff([z[0] for z in row])
            pitch = float(np.median(gaps))
            if (
                not 0.06 * h < pitch < 0.37 * h
                or max(abs(gaps - pitch)) > 0.33 * pitch
                or median(z[3] for z in row) > 0.82 * pitch
                or max(first[0], u - x - row[-1][0]) > 1.35 * pitch
            ):
                continue
            color = np.median([z[4] for z in row], axis=0)
            if any(
                dist(z[4], color) > max(29, 0.45 * np.linalg.norm(color)) for z in row
            ):
                continue
            return pitch, color


def _stems(rgb, boxes, row, color, pitch, h):
    x = max(0, min(boxes[i][0] for i in row) - round(0.4 * h))
    y = min(boxes[i][3] for i in row) + 1
    u = max(boxes[i][2] for i in row) + round(0.4 * h)
    v = max(boxes[i][3] for i in row) + round(1.2 * h)
    delta = _contrast(rgb, x, y, u, v)
    length = np.linalg.norm(color)
    if length < 20:
        return
    # Require the same direction of color change relative to the
    # local paper. Keep light marks as well as dark ones.
    unit = color / length
    signal = delta @ unit
    residual = np.linalg.norm(delta - signal[:, :, None] * unit, axis=2)
    signal[
        (residual > np.maximum(0.47 * length, 0.40 * signal)) | (signal > length * 1.95)
    ] = 0
    traces = []
    for level in (0.75, 0.9, 0.56):
        marks = list(_marks(signal, delta, level * length, h))
        for first in marks:
            column = sorted(
                (
                    z
                    for z in marks
                    if abs(z[0] - first[0]) < max(2, 0.18 * pitch)
                    and z[2] <= 0.83 * pitch
                    and z[3] <= 1.12 * pitch
                ),
                key=lambda z: z[1],
            )
            if len(column) < 2 or column[0] is not first:
                continue
            n = 1
            for a, b in zip(column, column[1:]):
                if not 0.72 * pitch < b[1] - a[1] < 1.28 * pitch:
                    break
                n += 1
            if n >= 2:
                path = [[round(p[0]) + x, round(p[1]) + y] for p in column[:n]]
                traces.append((level, path))
    for _, path in traces:
        scales = {
            level
            for level, alt in traces
            if len(alt) == len(path) and max(map(dist, path, alt)) < 0.28 * pitch
        }
        if len(scales) >= 2:
            yield path, len(scales)


def _picture(rgb, paper, box, h):
    """Get a visible, substantial shape immediately above a nameplate."""
    x, y, u, _ = box
    top, end = max(0, y - round(4.5 * h)), y - round(0.2 * h)
    pad = round(0.08 * (u - x))
    if end <= top:
        return
    patch = rgb[top:end, x + pad : u - pad].astype("f")
    ink = np.uint8(np.linalg.norm(patch - paper, axis=2) > 46)
    k = max(3, round(0.19 * h) | 1)
    body = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    stats = cv2.connectedComponentsWithStats(body)[2]
    found = []
    for a, b, w, d, count in stats.tolist()[1:]:
        if (
            w > 0.39 * (u - x)
            and d > 1.5 * h
            and count > 0.24 * w * d
            and end - top - (b + d) < 0.5 * h
            and b > 1
        ):
            found.append([x + pad + a, top + b, x + pad + a + w, top + b + d])
    if len(found) == 1:
        return found[0]


def branches(rgb, spec, old):
    """Both parents must be explicitly requested. Never add siblings or partners."""
    question = old["question"]
    if not re.search(r"\bboth parents\b", question, re.I) or re.search(
        r"\b(?:omit|exclude|without|skip|never|no|not|don['’]t)\b[^.?!]{0,24}\bboth parents\b",
        question,
        re.I,
    ):
        return
    sites = spec["sites"]
    if (
        spec["unread"]
        or not 6 <= len(sites) <= 40
        or any(s["kind"] != "panel" for s in sites)
    ):
        return
    boxes = [s["box"] for s in sites]
    h = median(v[3] - v[1] for v in boxes)
    w = median(v[2] - v[0] for v in boxes)
    if (
        h < 18
        or not 1.35 * h <= w <= 6 * h
        or any(
            abs((b - t) / h - 1) > 0.24 or abs((r - x) / w - 1) > 0.24
            for x, t, r, b in boxes
        )
    ):
        return
    rows = []
    for i in sorted(range(len(boxes)), key=lambda j: boxes[j][3]):
        if not rows or boxes[i][3] - boxes[rows[-1][0]][3] > 0.61 * h:
            rows.append([])
        rows[-1].append(i)
    if len(rows) < 2:
        return
    for row in rows:
        row.sort(key=lambda j: boxes[j][0])
    ties = {}
    for above, below in zip(rows, rows[1:]):
        if min(boxes[i][1] for i in below) - max(boxes[i][3] for i in above) < 2 * h:
            return
        for i, j in zip(above, above[1:]):
            bar = _crossbar(rgb, boxes[i], boxes[j], h)
            if bar:
                ties[i, j] = bar
    if len(ties) < 2 or len({i for pair in ties for i in pair}) != 2 * len(ties):
        return
    # An earlier independent reading can include a crossbar that the
    # question excludes. Keep any other prior result intact.
    crossbars = {
        tuple(sorted(assign.clean(sites[i]["label"]) for i in pair)) for pair in ties
    }
    if set(choose.existing(old)) - crossbars:
        return
    pitch = median(p for p, _ in ties.values())
    color = np.median([c for _, c in ties.values()], axis=0)
    if any(
        abs(p - pitch) > 0.23 * pitch or dist(color, c) > 30 for p, c in ties.values()
    ):
        return
    paper = np.median(rgb[::18, ::18].reshape(-1, 3), axis=0)
    paths = []
    for above, below in zip(rows, rows[1:]):
        pictures = {i: _picture(rgb, paper, boxes[i], h) for i in below}
        if not all(pictures.values()):
            return
        attached = {}
        for path, votes in _stems(rgb, boxes, above, color, pitch, h):
            x, y = path[0]
            origins = [
                (i, j)
                for i, j in ties
                if i in above
                and j in above
                and boxes[i][0] - 0.7 * pitch <= x <= boxes[j][2] + 0.7 * pitch
                and min(abs(boxes[k][3] - y) for k in (i, j)) < 1.62 * pitch
            ]
            arrivals = [
                i
                for i, (a, b, u, t) in pictures.items()
                if a <= x <= u
                and abs((a + u) * 0.5 - x) < 0.36 * (u - a)
                and 0 < b - path[-1][1] < min(0.9 * h, 4.6 * pitch)
            ]
            if len(origins) != 1 or len(arrivals) != 1:
                continue
            k = arrivals[0]
            if k in attached and (
                attached[k][0] != origins[0]
                or dist(path[-1], attached[k][1][-1]) > 0.4 * pitch
            ):
                return
            attached[k] = origins[0], path, votes
        for k, (parents, path, votes) in attached.items():
            for parent in parents:
                paths.append(
                    dict(
                        i=parent,
                        j=k,
                        path=path,
                        method="shared marks",
                        agreement=votes,
                        checks=["crossbar pitch", "colored marks", "portrait"],
                    )
                )
    if paths:
        linked = {p[k] for p in paths for k in ("i", "j")}
        return dict(
            spec=spec, paths=paths, traces=paths, incomplete=len(linked) < len(sites)
        )
