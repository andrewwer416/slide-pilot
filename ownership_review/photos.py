"""Resolve ambiguous captions from the placement of independently labelled peers."""

from collections import Counter

import cv2
import numpy as np

from layout_review.boundary import _locate
from layout_review.captions import verifier
from photo_review.review import engine
from slide_core import normalized_phrase
from stroke_review.glyphs import _views


def peers(image, nodes, obstacles):
    for n in nodes:
        if (
            n["id"] in obstacles
            or n.get("bare")
            or not n.get("preferred")
            or not n.get("strip")
        ):
            continue
        x, t, r, b = np.asarray(n["box"]) * (image.size * 2)
        a, u, c, v = np.asarray(n["strip"]) * (image.size * 2)
        if min(r - x, b - t) < 12 or v - u < 6 or abs(x + r - a - c) > 0.23 * (r - x):
            continue
        gap = max(u - b, t - v)
        if -0.12 * (v - u) <= gap <= 1.35 * (v - u):
            yield (r - x, b - t, 1 if u > t else -1, gap, v - u)


def exterior(image, raw, box):
    """Require four clear edges before reassigning text to a fragment."""
    x, y, r, b = box
    w, h = image.size
    if x < 6 or y < 6 or r > w - 6 or b > h - 6:
        return None
    tx, ty = raw
    pad = max(3, round(0.1 * (b - y)))
    sides = [
        _locate(g, j, i, k, di, pad)
        for g, j, i, k, di in [
            (tx, x, y, b, -1),
            (ty.T, y, x, r, -1),
            (tx, r, y, b, 1),
            (ty.T, b, x, r, 1),
        ]
    ]
    if (
        min(t[1] for t in sides) < 0.4
        or sum(t[1] for t in sides) < 2.65
        or max(t[2] for t in sides) > 0.25
    ):
        return None
    return tuple(int(s[0]) for s in sides)


def caption(image, box):
    """An unindexed strip needs independent readings at the inferred location."""
    if min(box) < 0 or box[2] > image.width or box[3] > image.height:
        return None
    strip = (np.asarray(box) / (image.size * 2)).tolist()
    crops = _views(image, dict(strip=strip))
    if not crops:
        return None
    texts = Counter(
        " ".join(text.split())
        for text, confidence in engine().text_rec(crops)[0]
        if confidence >= 0.88
    )
    if not texts:
        return None
    value, count = texts.most_common(1)[0]
    if count < 2 or not 3 <= len(normalized_phrase(value)) <= 40:
        return None
    api = verifier()
    if api is None:
        return None
    with api, image.crop(box) as patch:
        with patch.resize((patch.width * 3, patch.height * 3)) as large:
            api.SetImage(large)
            read = " ".join(api.GetUTF8Text().split())
            if api.MeanTextConf() < 85 or normalized_phrase(read) != normalized_phrase(
                value
            ):
                return None
    return dict(
        strip=strip,
        preferred=value,
        readings=[dict(text=value, rapid_views=count, tesseract=True)],
    )


def refine(image, nodes, obstacles=()):
    """Transfer only unique, verified ownership without altering indexed names."""
    if image.mode != "RGB" or not 4 <= len(nodes) <= 96:
        return nodes
    patterns = list(peers(image, nodes, obstacles))
    if len(patterns) < 2:
        return nodes
    boxes = np.rint(np.array([n["box"] for n in nodes]) * (image.size * 2)).astype(int)
    out = list(nodes)
    pending = []
    reads = 0
    raw = None
    for i, (n, (x, y, r, b)) in enumerate(zip(nodes, boxes)):
        if (
            n["id"] in obstacles
            or min(r - x, b - y) < 8
            or n.get("bare")
            or n.get("preferred")
            or n.get("label")
            or n.get("nested_in")
        ):
            continue
        proposals = []

        def clear(box, j=-1):
            a, t, c, s = box
            return all(
                k in (i, j) or min(r, c) <= max(x, a) or min(b, s) <= max(y, t)
                for k, (x, y, r, b) in enumerate(boxes)
            )

        for side in (1, -1):
            nearby = [
                p
                for p in patterns
                if p[2] == side
                and 0.8 < (r - x) / p[0] < 1.2
                and 0.8 < (b - y) / p[1] < 1.2
            ]
            if len(nearby) >= 2:
                _, _, _, gap, height = np.median(nearby, axis=0)
                near = round(b + gap) if side == 1 else round(y - gap - height)
                rect = (x, near, r, near + round(height))
                if reads < 12 and clear(rect):
                    reads += 1
                    fields = caption(image, rect)
                    if fields:
                        proposals.append((None, dict(n, **fields)))
            # A surviving inner rectangle need not touch any exterior edge.
            for j, m in enumerate(nodes):
                if (
                    not m.get("bare")
                    or not m.get("strip")
                    or m.get("label")
                    or m["id"] in obstacles
                    or not m.get("preferred")
                    or not m.get("readings")
                ):
                    continue
                left, t, q, s = boxes[j]
                if not (s < y if side == -1 else t > b):
                    continue
                matching = [
                    p
                    for p in patterns
                    if p[2] == side
                    and 1.3 < (p[0] * p[1]) / ((r - x) * (b - y)) < 12
                    and 0.54 < (s - t) / p[4] < 1.6
                    and abs(left + q - x - r) < p[0]
                    and q - left < 1.4 * p[0]
                    and max(y - s, t - b) < p[1]
                ]
                if len(matching) < 2:
                    continue
                width, height, _, gap, _ = np.median(matching, axis=0)
                if any(
                    abs(p[0] / width - 1) > 0.1 or abs(p[1] / height - 1) > 0.1
                    for p in matching
                ):
                    continue
                cx = (left + q) / 2
                cy = t - gap - height / 2 if side == 1 else s + gap + height / 2
                box = tuple(
                    round(v)
                    for v in (
                        cx - width / 2,
                        cy - height / 2,
                        cx + width / 2,
                        cy + height / 2,
                    )
                )
                if not clear(box, j):
                    continue
                if raw is None:
                    rgb = np.asarray(image)
                    raw = [
                        cv2.absdiff(rgb, np.roll(rgb, 1, axis=ax)).max(2)
                        for ax in (1, 0)
                    ]
                bounds = exterior(image, raw, box)
                if not bounds or not clear(bounds, j):
                    continue
                a, u, c, v = bounds
                if not (
                    a <= x < r <= c
                    and u <= y < b <= v
                    and abs((c - a) / width - 1) < 0.14
                    and abs((v - u) / height - 1) < 0.14
                ):
                    continue
                norm = (np.array(bounds) / (image.size * 2)).tolist()
                fields = {
                    k: m[k]
                    for k in ("preferred", "readings", "strip", "quad")
                    if k in m
                }
                proposals.append((j, dict(n, box=norm, context=norm, **fields)))
        if len(proposals) == 1:
            pending.append((i, *proposals[0]))
    # Defer acceptance to avoid assigning a shared caption by iteration order.
    owners = Counter(j for _, j, _ in pending if j is not None)
    taken = set()
    for i, j, candidate in pending:
        if j is None:
            out[i] = candidate
        elif owners[j] == 1:
            out[i] = candidate
            taken.add(j)
    return [n for i, n in enumerate(out) if i not in taken]
