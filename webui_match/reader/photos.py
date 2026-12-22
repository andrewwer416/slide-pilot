"""Match the actual visible picture, including the clip in the exported PDF."""

import json

import cv2
import numpy as np

from .labels import area, box_dist, cover, dimension
from .reader import board, grid_grammar


def regions(photos, shape):
    h, w = shape[:2]
    out = []
    for box in photos:
        b = list(cover(box, (0, 0, w, h)))
        if min(dimension(b)) < 34 or not 0.0013 * w * h < area(b) < 0.13 * w * h:
            continue
        if any(area(cover(b, o)) > 0.8 * min(area(b), area(o)) for o in out):
            continue
        out.append(b)
    return sorted(out, key=lambda b: (b[1], b[0]))[:54]


def names(session, images):
    grammar = (
        grid_grammar(len(images), "word")
        + r"""
word ::= "\"" [a-zA-Z?] [^"\\\n\r]{0,58} "\""
"""
    )
    prompt = (
        "Identify the main visible subject of each numbered photograph. Name the object specifically in plain English. "
        "Use a short common noun, skipping measurements, models, captions and background. Use ? if unrecognizable. "
        'Return one object name per tile in ID order as JSON, e.g. {"1":"object name","2":"object name"}.'
    )
    txt = session.ask(
        [board(images, 368, 261)],
        prompt,
        grammar,
        100 + 18 * len(images),
        "photographs",
    )
    try:
        data = json.loads(txt)
        return [data[str(i + 1)].strip() for i in range(len(images))]
    except (ValueError, TypeError, KeyError, AttributeError):
        return ["?"] * len(images)


def identify(session, rgb, boxes):
    out = []
    for k in range(0, len(boxes), 12):
        subset = boxes[k : k + 12]
        found = names(session, [rgb[t:b, x:r] for x, t, r, b in subset])
        out.extend(dict(text=n, box=q, kind="photo") for q, n in zip(subset, found))
    return out


def associate(paths, labels):
    """Resolve picture-to-picture paths. Do not invent a direction for bare lines."""
    from .visibility import overlap

    edges = []
    reasons = []
    for i, p in enumerate(paths):
        if p["blocked"] or len(p["ends"]) != 2:
            continue
        hits = []
        for e in p["ends"]:
            order = sorted(
                (box_dist(label_entry["box"], e["xy"]), j)
                for j, label_entry in enumerate(labels)
            )
            if (
                not order
                or order[0][0] > 18
                or (len(order) > 1 and order[1][0] - order[0][0] < 8)
            ):
                break
            hits.append(order[0][1])
        if len(set(hits)) != 2:
            continue
        if (
            p.get("occlusion", 0) > 32
            or p.get("contribution") is not None
            and p["contribution"] < 0.55
        ):
            reasons.append((i, "obscured"))
            continue
        edges.append((i, hits[0], hits[1]))
    paths_by_photo = {}
    for i, a, b in edges:
        paths_by_photo.setdefault(a, []).append(i)
        paths_by_photo.setdefault(b, []).append(i)
    conflict = set()
    for j, (i, a, b) in enumerate(edges):
        for k, _, _ in edges[:j]:
            if overlap(paths[i]["edges"], paths[k]["edges"]):
                conflict.update((i, k))
    reasons.extend((i, "shared segment") for i in sorted(conflict))
    return [(i, a, b) for i, a, b in edges if i not in conflict], reasons


def describe(session, images):
    grammar = (
        grid_grammar(len(images), "word")
        + r"""
word ::= "\"" [a-zA-Z?] [^"\\\n\r]{0,69} "\""
"""
    )
    prompt = (
        "Caption each numbered photograph precisely, using common English names for what is visible. "
        "Include the main object and its attached equipment, contents or support when present. "
        "Use a short descriptive phrase of at most eight words. Skip serial numbers and background. "
        'Return one phrase per tile in ID order as JSON, e.g. {"1":"description","2":"description"}.'
    )
    txt = session.ask(
        [board(images, 527, 359, 2)], prompt, grammar, 75 + 26 * len(images), "subjects"
    )
    try:
        data = json.loads(txt)
        return [data[str(i + 1)].strip() for i in range(len(images))]
    except (ValueError, TypeError, KeyError, AttributeError):
        return ["?"] * len(images)


def details(session, rgb, boxes):
    out = []
    for k in range(0, len(boxes), 4):
        subset = boxes[k : k + 4]
        found = describe(session, [rgb[t:b, x:r] for x, t, r, b in subset])
        out.extend(dict(text=n, box=q, kind="photo") for q, n in zip(subset, found))
    return out


def texture(tile):
    """Amount and distribution of detail in a proposed picture frame."""
    pixels = cv2.resize(tile, (96, 72))
    g = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    grad = dx**2 + dy**2
    regions = (grad > 26**2).reshape(6, 12, 8, 12).mean((1, 3))
    colors = pixels.astype(np.int32) >> 4
    code = colors[:, :, 0] * 256 + colors[:, :, 1] * 16 + colors[:, :, 2]
    cell = np.bincount(code.ravel())
    mix = cell[cell > 0] / code.size
    entropy = -(mix * np.log(mix)).sum()
    if np.mean(regions > 0.2) < 0.46 or np.mean(grad > 676) < 0.34:
        return 0
    if entropy < 3.52 or mix.max() > 0.25:
        return 0
    return float(entropy + np.mean(regions > 0.2))


def bounding(rgb, box):
    """Snap a detected panel to abrupt rectangular texture boundaries.

    Look slightly beyond each proposed edge. Nearby text and stickers
    can enlarge a detected frame. A shaded sky can make it too small.
    """
    h, w = rgb.shape[:2]
    x, y, u, v = box
    dx = min(82, round(0.71 * (u - x)))
    dy = min(82, round(0.71 * (v - y)))
    x0, y0 = max(0, x - dx), max(0, y - dy)
    tile = rgb[y0 : min(h, v + dy), x0 : min(w, u + dx)].astype(np.int16)

    def cut(a, start, stop):
        length = stop - start
        if length < 28:
            return start, stop
        delta = np.max(np.abs(a[:, 1:] - a[:, :-1]), axis=2)
        power = np.clip(
            (np.max(np.abs(a[:, 4:] - a[:, :-4]), axis=2) - 9) / 38.0, 0.0, 1.0
        ).mean(0)
        along = np.clip((delta - 7) / 17.0, 0.0, 1.0).mean(0)
        prefix = np.r_[0, np.cumsum(along)]
        j = np.arange(2, a.shape[1] - 2)

        def boundary(first):
            sign = 1 if first else -1
            ref = start if first else stop
            idx = (j - ref) * sign
            outside = np.clip(j - 3 * sign, 0, len(along))
            far = np.clip(j - 14 * sign, 0, len(along))
            flat = (
                (prefix[outside] - prefix[far])
                * sign
                / np.maximum(1, abs(outside - far))
            )
            rating = power - 0.76 * flat - 0.18 * abs(idx) / length
            rating[idx > 0.57 * length] = -1
            k = rating.argmax()
            return int(j[k]) if rating[k] > 0.58 else ref

        x1, x2 = boundary(True), boundary(False)
        if x2 - x1 < max(24, 0.40 * length) or x2 - x1 > 1.82 * length:
            return start, stop
        return x1, x2

    a, b = x - x0, u - x0
    c, d = y - y0, v - y0
    for _ in range(2):
        a, b = cut(tile[c:d], x - x0, u - x0)
        c, d = cut(tile[:, a:b].transpose(1, 0, 2), y - y0, v - y0)
    return [a + x0, c + y0, b + x0, d + y0]


def find_frames(rgb, views):
    """Select textured, approximately rectangular surfaces at multiple scales."""
    candidates = []
    seen = set()
    for k in ("standard", "smaller", "larger"):
        for surface in views.get(k, {}).get("objs", []):
            b = surface["box"]
            if min(dimension(b)) < 29 or max(dimension(b)) > 4 * min(dimension(b)):
                continue
            if tuple(b) in seen:
                continue
            seen.add(tuple(b))
            for rect in (b, bounding(rgb, b)):
                x, y, u, v = rect
                if min(u - x, v - y) < 36 or max(u - x, v - y) > 3 * min(u - x, v - y):
                    continue
                score = texture(rgb[y:v, x:u])
                if score:
                    candidates.append((score, rect))

    def selection(x):
        q, r = x
        agreement = sum(
            area(cover(r, b)) > 0.76 * max(area(b), area(r)) for v, b in candidates
        )
        return q + min(5, agreement) * 0.28 + min(2, area(r) / 20000.0) * 0.17

    boxes = []
    for _, b in sorted(candidates, key=selection, reverse=True):
        if any(area(cover(b, o)) > 0.48 * min(area(b), area(o)) for o in boxes):
            continue
        boxes.append(b)
    return regions(boxes, rgb.shape)
