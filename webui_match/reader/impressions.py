"""Check long names against the actual silhouettes of blurred letters.

When the word detector cannot resolve small print, render the available
readings locally. Compare width, spacing and high-frequency strokes across
each possible line break. No word is assigned by elimination. This check
is only used inside a set of independently measured panels.
"""

from difflib import SequenceMatcher
from itertools import combinations
from math import log
from statistics import median

import cv2
import numpy as np
from PIL import ImageFont

from . import blocks, second_read
from .inventory import token
from .labels import dimension, union


def lanes(rgb, box, shadow, inset):
    x, y, u, v = box
    w, h = dimension(box)
    pad = max(4, round(min(w, h) * inset))
    x += pad
    y += pad
    u -= pad
    v -= pad
    if shadow:
        u -= 8
        v -= 8
    data = cv2.cvtColor(rgb[y:v, x:u], cv2.COLOR_RGB2GRAY).astype(np.float32)
    low, mid, high = np.percentile(data, [3, 50, 97])
    dark = shadow or mid - low > high - mid
    paper = np.percentile(data, 82 if dark else 18, axis=1).astype(np.float32)
    score = (data - paper[:, None]) * (-1 if dark else 1)
    mask = (score > np.clip(np.percentile(score, 94) * 0.46, 28, 63)).astype(np.uint8)
    mask[:, mask.mean(axis=0) > 0.79] = 0
    mask[mask.mean(axis=1) > 0.79] = 0
    if shadow:
        mask[:5] = 0
    a = (mask.sum(axis=1) >= max(2, 0.017 * w)).astype(np.uint8)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)).ravel()
    for i, j in blocks.groups(a):
        if j - i < 8 or j - i > 0.78 * h:
            continue
        hit = np.flatnonzero(mask[i:j].sum(axis=0) >= max(1, 0.08 * (j - i)))
        if len(hit) < 4:
            continue
        pieces = np.split(hit, np.flatnonzero(np.diff(hit) > 0.95 * (j - i)) + 1)
        part = max(pieces, key=lambda p: mask[i:j, p].sum())
        left_edge = max(0, part[0] - 2)
        u = min(part[-1] + 3, score.shape[1])
        box = [int(z) for z in [x + left_edge, y + i, x + u, y + j]]
        yield box, np.clip(score[i:j, left_edge:u], 0, 255)


def render(font, s):
    mask = font.getmask(s, mode="L")
    a = np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])
    if not a.size:
        return
    x, y, w, h = cv2.boundingRect(a)
    return a[y : y + h, x : x + w].astype(np.float32)


def detail(x):
    return x - cv2.GaussianBlur(x, (0, 0), 2.6)


def sim(a, b):
    if b is None or not b.size:
        return -0.6
    h, w = a.shape
    p, q = b.shape
    ratio = abs(log(w * p / (h * q)))
    if ratio > 0.64:
        return -0.6
    scale = 23 / h
    width = int(w * scale)
    if width < 6:
        return -0.6
    image = cv2.resize(a, (width, 23), interpolation=cv2.INTER_LINEAR)
    image = np.pad(image, ((5, 5), (6, 6)))
    decor = detail(image)
    scores = []
    for dx in [-4, 0, 4]:
        for dy in (-3, 1, 5):
            temp = cv2.resize(b, (width + dx, 23 + dy), interpolation=cv2.INTER_AREA)
            temp = cv2.GaussianBlur(temp, (0, 0), 1.75)
            temp = np.pad(temp, 2)
            sharp = detail(temp)
            r = cv2.matchTemplate(image, temp, cv2.TM_CCOEFF_NORMED)
            z = cv2.matchTemplate(decor, sharp, cv2.TM_CCOEFF_NORMED)
            scores.append((0.32 * r + 0.68 * z).max())
    return max(scores) - 0.33 * ratio


def splits(words):
    for key, name in words.items():
        tokens = name.split()
        if not 1 <= len(tokens) <= 6 or not 5 <= len(key) <= 46:
            continue
        if not name.isascii() or any(ch.isdigit() for ch in key):
            continue
        for n in range(1, min(4, len(tokens)) + 1):
            for cuts in combinations(range(1, len(tokens)), n - 1):
                parts = [
                    " ".join(tokens[i:j])
                    for i, j in zip((0,) + cuts, cuts + (len(tokens),))
                ]
                if any(len(s) < 2 for s in parts):
                    continue
                yield key, parts


def match(crops, options, rendered):
    if not 1 <= len(crops) <= 5:
        return
    cache = {}
    for key, parts in options:
        for start in range(len(crops) - len(parts) + 1):
            scores = []
            for j, part in enumerate(parts, start):
                if (j, part) not in cache:
                    cache[j, part] = sim(crops[j][1], rendered[part])
                score = cache[j, part]
                if score < 0.17:
                    break
                scores.append(score)
            else:
                weights = [len(s) for s in parts]
                score = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
                yield float(score), key, crops[start : start + len(parts)], scores


def compare(rgb, frame, shadow, options, rendered):
    results = {}
    for inset in (0.04, 0.088) if shadow else (0.04,):
        crops = list(lanes(rgb, frame.box, shadow, inset))
        for score, key, observed, parts in match(crops, options, rendered):
            if key not in results or results[key][0] < score:
                results[key] = (score, key, observed, parts)
    if not results:
        return
    ranked = sorted(results.values(), key=lambda v: -v[0])
    best, key, crops, strength = ranked[0]
    if best < 0.475 or min(strength) < 0.34:
        return
    if len(ranked) > 1 and ranked[1][0] > best - 0.083:
        return
    return best, key, crops


def repeat(a, b):
    """Repeated titles must make comparable marks on the slide."""
    if len(a) != len(b):
        return False
    for (p, s), (q, t) in zip(a, b):
        if not all(
            0.78 * x <= y <= 1.27 * x for x, y in zip(dimension(p), dimension(q))
        ):
            return False
        w, h = dimension(p)
        patch = np.pad(s, 4)
        other = cv2.resize(t, (w, h))
        if cv2.matchTemplate(patch, other, cv2.TM_CCOEFF_NORMED).max() < 0.38:
            return False
    return True


def verify(rgb, frames, labels, words, shadow):
    if all(labels):
        return
    options = list(splits(words))
    if not options or len(options) > 142:
        return
    # Keep the candidate images local to this page. Similar short strings
    # or changing a single code suffix require real transcription.
    parts = {p for _, tokens in options for p in tokens}
    if len(parts) > 160:
        return
    font = ImageFont.load_default(size=34)
    rendered = {part: render(font, part) for part in parts}
    prior = {token(v["text"]) for v in labels if v}
    readings = []
    for i, (f, label) in enumerate(zip(frames, labels)):
        if label:
            continue
        out = compare(rgb, f, shadow, options, rendered)
        if not out:
            continue
        score, key, crops = out
        if any(
            k != key and SequenceMatcher(None, k, key, autojunk=False).ratio() > 0.84
            for k in words
        ):
            continue
        if key in prior:
            continue
        readings.append((score, key, i, crops))
    if not readings:
        return
    if len(prior) < 0.5 * len(words):
        if len(readings) < 0.65 * len(frames) or median(v[0] for v in readings) < 0.54:
            return
    retained = {}
    for score, key, i, crops in sorted(readings, key=lambda v: -v[0]):
        if key in retained and not repeat(retained[key], crops):
            continue
        if not second_read.verify(rgb, [b for b, _ in crops], words[key]):
            continue
        retained[key] = crops
        labels[i] = dict(
            text=words[key],
            box=list(union([b for b, _ in crops])),
            kind="visual",
            read="render and local OCR",
            correlation=round(score, 3),
        )
