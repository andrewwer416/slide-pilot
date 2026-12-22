"""Recover and locate a set of labels printed at an unexpected orientation.

Test rotated views for a family of names. A successful reading maps the
actual print boxes back onto the source slide. Paths are always measured
and displayed in the original coordinates.
"""

from collections import defaultdict
from statistics import median

import cv2
import numpy as np

from . import landmarks, unlisted
from .inventory import token


def restore(b, k, shape):
    x, y, u, v = b
    h, w = shape[:2]
    if k == 1:
        return [w - v, x, w - y, u]
    if k == 2:
        return [w - u, h - v, w - x, h - y]
    if k == 3:
        return [y, h - u, v, h - x]
    return list(b)


def source_point(p, k, shape):
    x, y = map(int, p)
    return restore((x, y, x + 1, y + 1), k, shape)[:2]


def unturn(result, k, shape):
    """Transform both the visible records and the underlying witnesses."""
    if not result:
        return
    for word in result["lines"] + result.get("unread_sites", []):
        for key in ("box", "picture", "surface"):
            if key in word:
                word[key] = restore(word[key], k, shape)
    for row in result["rows"]:
        row["ends"] = [source_point(p, k, shape) for p in row["ends"]]
        row["path"] = [
            [source_point(p, k, shape) for p in walk] for walk in row["path"]
        ]
        row["surfaces"] = [restore(b, k, shape) for b in row["surfaces"]]
    return result


def strips(m, limit=70):
    close = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 13), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(close)
    boxes = []
    for x, y, w, h, mass in stats.tolist()[1:]:
        if not 10 <= h <= 82 or not 1.28 * h <= w <= 16 * h:
            continue
        if 0.13 <= mass / (w * h) < 0.86:
            boxes.append([x, y, x + w, y + h])
    return boxes if len(boxes) <= limit else []


def adjacent_views(choices, b, words):
    """Check a slightly wider window for a clipped first or last letter."""
    left_edge, t, r, d = b
    h = d - t
    if h < 12:
        return
    guesses = {token(s) for s, c in choices if c and len(token(s)) >= 3}
    if any(w[1:] in guesses for w in words):
        yield [max(0, left_edge - round(1.48 * h)), max(0, t - round(0.35 * h)), r, d]
    if any(w[:-1] in guesses for w in words):
        yield [left_edge, max(0, t - round(0.35 * h)), r + round(1.48 * h), d]


def read(rgb, boxes, words, k, shape):
    results = defaultdict(list)
    expanded = []

    def consider(b, guesses):
        key = landmarks.choice(guesses, words)
        if (
            key
            and sum(token(s) == key and bool(c) and min(c) > 0.59 for s, c in guesses)
            >= 2
        ):
            results[key].append(b)
            return True

    for b, g in zip(boxes, landmarks.glyph_readings(rgb, boxes)):
        if not consider(b, g):
            expanded.extend(adjacent_views(g, b, words))
    if len(results) < 0.50 * len(words) or len(expanded) > 16:
        return []
    expanded = [[x, y, min(u, rgb.shape[1]), v] for x, y, u, v in expanded]
    if expanded:
        for b, g in zip(expanded, landmarks.glyph_readings(rgb, expanded)):
            consider(b, g)
    loc = []
    for key, options in results.items():
        if len(options) != 1:
            continue
        b = options[0]
        loc.append(
            dict(
                text=words[key],
                box=restore(b, k, shape),
                role="node",
                kind="visual",
                read="rotated print",
                rotation=90 * k,
                print_height=b[3] - b[1],
            )
        )
    return loc


def resolve(rgb, ink, lines, subjects):
    words = {token(v): v for v in subjects if token(v)}
    if not 4 <= len(words) == len(subjects) <= 32:
        return
    if sum(len(k) >= 3 for k in words) < 0.63 * len(words):
        return
    if sum(unlisted.nearby(v) for v in lines) > 0.50 * len(words):
        return
    if not 0.015 < ink.mean() < 0.28:
        return
    results = []
    for k in (1, 3, 2):
        boxes = strips(np.ascontiguousarray(np.rot90(ink, k)))
        if len(boxes) < 0.80 * len(words):
            continue
        found = read(np.ascontiguousarray(np.rot90(rgb, k)), boxes, words, k, rgb.shape)
        if len(found) < 0.78 * len(words):
            continue
        h = median(v["print_height"] for v in found)
        if sum(0.65 * h <= v["print_height"] <= 1.6 * h for v in found) < 0.85 * len(
            found
        ):
            continue
        results.append((found, h))
    if len(results) == 1:
        return results[0]
