"""Locate contact points without assuming OCR boxes end at the last letter."""

import itertools

import cv2
import numpy as np

from layout_review import arrows, boundary, regions


def trim_arrow(image, area, texts):
    """Exclude a leading or trailing OCR arrow only at a visible ink break."""
    left, top, right, bottom = [round(x * d) for x, d in zip(area, image.size * 2)]
    h, w = bottom - top, right - left
    if h < 8 or w < 2 * h:
        return area
    prefix = any(t["text"].startswith(("→", ">", "➜", "➔")) for t in texts)
    suffix = any(t["text"].endswith(("←", "<")) for t in texts)
    patch = np.asarray(image)[top:bottom, left:right].astype(np.int16)
    bg = np.median(patch, axis=(0, 1))
    columns = (np.max(np.abs(patch - bg), axis=2) > 42).sum(axis=0)

    def cut(counts, recognized):
        limit = min(w // 3, int(1.5 * h))
        # Look for a thin shaft entering the crop, then whitespace and a
        # taller glyph. Without all three cues, retain the original mask.
        if not 0 < counts[0] < h * 0.3:
            return 0
        for i in range(3, limit):
            if (
                counts[i - 1] == 0
                and counts[i] > 0
                and max(counts[i : i + 4]) > 0.4 * h
            ):
                ink = counts[:i]
                peak = int(np.argmax(ink))
                # A small triangular head may be present even if OCR omitted it.
                taper = (
                    1 <= peak < i - 3
                    and ink[peak] >= 0.32 * h
                    and ink[0] < ink[peak] * 0.5
                    and np.all(np.diff(ink[peak:]) <= 1)
                    and ink[-2] < ink[peak] * 0.5
                )
                if recognized or taper:
                    return max(0, i - round(0.20 * h))
                return 0
        return 0

    a = cut(columns, prefix)
    b = cut(columns[::-1], suffix)
    return [(left + a) / image.width, area[1], (right - b) / image.width, area[3]]


def complete_panels(image, panels):
    """A thumbnail fragment may obscure its own exterior caption.

    Infer extent from repeated panel dimensions, then require four edges
    in the original pixels. Keep existing subject IDs for linked fragments.
    """
    panels = boundary.augment(image, panels)
    boxes = [
        tuple(round(v * d) for v, d in zip(n["box"], image.size * 2)) for n in panels
    ]
    sizes = [
        (r - x, b - y) for (x, y, r, b), n in zip(boxes, panels) if not n.get("bare")
    ]
    if len(sizes) < 3:
        return panels
    edges = regions.edges(image)
    result = list(panels)
    for i, (node, box) in enumerate(zip(panels, boxes)):
        if node.get("bare") or node.get("label"):
            continue
        x, y, r, b = box
        candidates = set()
        for j, (w, h) in enumerate(sizes):
            if w * h < 1.6 * (r - x) * (b - y) or w < r - x or h < b - y:
                continue
            if not any(
                abs(u - w) <= 0.04 * w and abs(v - h) <= 0.04 * h for u, v in sizes[:j]
            ):
                continue
            for a, t in itertools.product((x, r - w), (y, b - h)):
                c, s = a + w, t + h
                if min(a, t) < 2 or c + 2 >= image.width or s + 2 >= image.height:
                    continue
                if any(
                    k != i
                    and n.get("label")
                    and a < (left + q) / 2 < c
                    and t < (m + z) / 2 < s
                    for k, (n, (left, m, q, z)) in enumerate(zip(panels, boxes))
                ):
                    continue
                # Only accept a transition extending along every side.
                sides = [edges[t:s, v - 2 : v + 2] for v in (a, c)]
                sides.extend(edges[v - 2 : v + 2, a:c].T for v in (t, s))
                if all(np.mean(strip.max(axis=1) > 25) > 0.65 for strip in sides):
                    candidates.add((a, t, c, s))
        if not candidates:
            continue
        bounds = np.array(sorted(candidates))
        if np.ptp(bounds, axis=0).max() > max(image.size) * 0.006:
            continue
        norm = (np.median(bounds, axis=0) / (image.size * 2)).tolist()
        result[i] = dict(node, box=norm, context=norm)
    # Do not turn a second unlabelled interior fragment into a fresh subject.
    for i, n in enumerate(result):
        if n.get("label") or n.get("bare"):
            continue
        a, t, c, s = n["box"]
        for k, m in enumerate(result):
            if k == i or m.get("bare"):
                continue
            x, y, r, b = m["box"]
            if (
                x <= a < c <= r
                and y <= t < s <= b
                and (r - x) * (b - y) > 1.5 * (c - a) * (s - t)
            ):
                result[i] = dict(n, bare=True, nested_in=m["id"])
                break
    return result


def repeatable(image, nodes, contrast):
    """Clip beyond glyphs or arrowheads, then trace back to visible contacts.

    A route needs two views. Each walk is independently checked against
    the unclosed source for solid ink or regularly recurring dashes.
    """
    boxes = {
        n["id"]: tuple(round(v * d) for v, d in zip(n["box"], image.size * 2))
        for n in nodes
        if not n.get("nested_in")
    }
    if not 2 <= len(boxes) <= 96:
        return
    rgb = np.asarray(image)
    scale = max(image.size) / 1000

    def difference(width):
        return cv2.absdiff(rgb, cv2.medianBlur(rgb, width)).max(axis=2)

    raw = difference(2 * round(9 * scale) + 1)
    views = [
        (difference(5), 4, 26, 0),
        (difference(7), 7, 30, 0),
        (difference(11), 11, 28, 0),
        (difference(15), 13, 36, 0),
        (np.asarray(contrast), 5, 27, 1),
        (np.asarray(contrast), 12, 38, 1),
    ]
    votes = {}
    for data, margin, threshold, mode in views:
        seen = set()
        for p in arrows.trial(
            image, boxes, raw, data, round(margin * scale), threshold, mode
        ):
            key = frozenset((p["a"], p["b"]))
            if key in seen:
                continue
            seen.add(key)
            for other in votes.setdefault(key, []):
                yield key, other, p
            votes[key].append(p)


def axis_ticks(nodes):
    """Exclude aligned numeric scales from new route endpoints.

    A row or column of bare numbers needs a consistent change in value
    per unit distance. A missing tick can span multiple increments.
    """
    import re

    ticks = []
    for n in nodes:
        value = n.get("preferred", "").strip().replace(",", "")
        if not n.get("bare") or not re.fullmatch(r"[-+−]?\d{1,10}(?:\.\d+)?%?", value):
            continue
        ticks.append((n["id"], n["box"], float(value.rstrip("%").replace("−", "-"))))
    excluded = set()
    for axis in (0, 1):
        for _, box, _ in ticks:
            aligned = sorted(
                ((b[1 - axis] + b[3 - axis]) / 2, v, key)
                for key, b, v in ticks
                if min(abs(b[a] - box[a]) for a in (axis, axis + 2)) <= 0.007
            )
            if len(aligned) < 4:
                continue
            for group in zip(aligned, aligned[1:], aligned[2:], aligned[3:]):
                spans = np.diff([item[0] for item in group])
                if spans.min() < 0.012:
                    continue
                rates = np.diff([item[1] for item in group]) / spans
                if min(abs(rates)) and np.ptp(rates) < 0.3 * abs(np.median(rates)):
                    excluded.update(k for _, _, k in group)
    return excluded
