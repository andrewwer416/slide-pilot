"""Read short labels with other printed labels as a scale reference.

The flank crops come from this page. No digit sequence, alphabetical
ordering or one-to-one correspondence is assumed. The center must be
actually decoded. Neither missing names nor possible destinations are
used as answer choices.
"""

import re
from collections import Counter

import cv2
import numpy as np

from . import landmarks, spelling
from .inventory import token
from .labels import center, contains, dimension


def stable(guesses):
    usable = [v for v, c in guesses if v and c and min(c) > 0.86]
    if len(usable) < 3 or len(set(map(token, usable))) > 1:
        return
    w = Counter(usable).most_common(1)[0][0]
    if not w or not any(c.isalnum() for c in w):
        return
    return w


def printed(b, candidates):
    w, h = dimension(b)
    for v in candidates:
        t = v.get("text", "")
        if not t or not contains(v["box"], center(b), 3):
            continue
        a, c = dimension(v["box"])
        if a > w * 1.7 + h or c > h * 1.9:
            continue
        yield t


def context(rgb, b, refs):
    """Decode one glyph between two copies of a separately readable tile."""
    if not refs:
        return

    def small(box):
        crop = landmarks.local(rgb, box, 0.16)
        return spelling.letterbox(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))

    target = small(b)
    if target.shape[1] > 96:
        return
    inputs = []
    slots = []
    for k, box in refs[:3]:
        if len(k) != 1 or not k.isalnum():
            continue
        side = small(box)
        if side.shape[1] > 96:
            continue
        for pad in (0, 3, 8):
            m = np.zeros((spelling.HEIGHT, pad), np.uint8)
            inputs.append(np.hstack([side, m, target, m, side]))
            slots.append(k)
    if not inputs:
        return
    votes = []
    for k, (text, scores) in zip(slots, spelling.glyphs(inputs)):
        raw = "".join(text.split())
        word = token(raw)
        if len(word) != 3 or word[0] != k or word[-1] != k or not word[1].isalnum():
            continue
        if not scores or min(scores) < 0.51:
            continue
        votes.append((raw[1], min(scores)))
    if len(votes) < 2 or len({token(s) for s, _ in votes}) != 1:
        return
    if max(v for _, v in votes) < 0.62:
        return
    return Counter(s for s, _ in votes).most_common(1)[0][0]


def shapes(rgb, b):
    x, y, u, v = b
    ink = (
        spelling.signal(cv2.cvtColor(landmarks.local(rgb, b, 0.08), cv2.COLOR_RGB2GRAY))
        > 102
    )
    _, ids, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    result = []
    for i, (left_edge, t, w, h, area) in enumerate(stats.tolist()[1:], 1):
        if area < 0.034 * (u - x) * (v - y):
            continue
        crop = (ids[t : t + h, left_edge : left_edge + w] == i).astype(np.uint8) * 255
        tile = cv2.resize(crop, (32, 40), interpolation=cv2.INTER_AREA)
        result.append(((left_edge, t, w, h), tile))
    return sorted(result, key=lambda p: p[0])


def same(a, b):
    w, h = a[0][2:]
    u, v = b[0][2:]
    return (
        0.84 <= w / u <= 1.2
        and 0.84 <= h / v <= 1.2
        and cv2.absdiff(a[1], b[1]).mean() < 24
    )


def reconstruct(rgb, boxes, readings, words):
    """Register repeated glyphs from independently read neighbors.

    Match each character to a same-size visible reference. No completion
    from a sequence number, column length or unassigned answer.
    """
    if all(readings):
        return
    parts = [shapes(rgb, b) for b in boxes]
    examples = []
    for w, glyphs in zip(readings, parts):
        if w and len(w) == len(glyphs) and len(w) <= 3 and w.isalnum():
            examples.extend(zip(w, glyphs))
    for i, (w, glyphs) in enumerate(zip(readings, parts)):
        if w or not 1 <= len(glyphs) <= 3:
            continue
        match = []
        for mark in glyphs:
            chars = {v for v, p in examples if same(p, mark)}
            if len(chars) != 1:
                break
            match.append(next(iter(chars)))
        else:
            value = "".join(match)
            key = token(value)
            if key in words or (
                re.fullmatch("[a-zA-Z][0-9]", value)
                and sum(bool(re.fullmatch("[a-z][0-9]", k)) for k in words) >= 3
            ):
                readings[i] = words.get(key, value)


def signed(rgb, b, w, refs):
    if not w or not re.fullmatch("-[0-9]", w):
        return
    marks = shapes(rgb, b)
    if len(marks) != 2:
        return
    (x, y, u, v), _ = marks[0]
    (a, t, _, h), _ = marks[1]
    if x + u >= a or u < 2 * v or abs(y + v * 0.5 - t - h * 0.5) > 0.22 * h:
        return
    for key, ref in refs:
        if key != w[1]:
            continue
        p = shapes(rgb, ref)
        if len(p) == 1 and same(p[0], marks[1]):
            return w


def neighbor_case(guesses, peers):
    """Preserve capitalization only when the aligned titles agree in case."""
    if not all(v["text"].isalpha() and v["text"].isupper() for v in peers):
        return
    upper = [
        s
        for s, p in guesses
        if len(s) == 1 and s.isalpha() and s.isupper() and p and min(p) > 0.6
    ]
    if len(upper) < 3 or len(set(upper)) != 1:
        return
    if any(s != upper[0] and p and min(p) > 0.60 for s, p in guesses):
        return
    return upper[0]


def subscript(rgb, b, observed, words):
    """A round subscript can read as a lowercase o. Require physical
    evidence of reduced size plus an unambiguous numeric symbol family.
    """
    if not observed or not re.fullmatch("[a-zA-Z]o", observed):
        return
    low = token(observed)
    if low in words:
        return
    digit = low[0] + "0"
    codes = {k for k in words if re.fullmatch("[a-z][0-9]", k)}
    if len(codes) < 2 or not any(k[0] == low[0] for k in codes):
        return
    if not any(k[-1] == "0" for k in codes):
        return
    parts = shapes(rgb, b)
    if len(parts) != 2:
        return
    ((a, h, w, j), _), ((p, t, z, k), _) = parts
    if (
        p < a + w
        or t < h + 0.12 * j
        or k > 0.89 * j
        or k < 0.42 * j
        or z < 0.44 * k
        or z > 1.42 * k
    ):
        return
    return words.get(digit, observed[0] + "0")


def mixed(symbols):
    """A list of printed numeric codes and a list of names have distinct contexts."""
    return (
        "numeric"
        if symbols and all(w.lstrip("+-").isdigit() for w in symbols)
        else "other"
    )


def label_sheet(rgb, side, words, prior):
    guesses = landmarks.glyph_readings(rgb, side)
    reads = [landmarks.choice(g, words) for g in guesses]
    raw = [stable(g) for g in guesses]
    refs = [(k, b) for k, b in zip(reads, side) if k and len(k) == 1]
    kind = mixed([k for k, b in refs])
    result = []
    for i, (b, direct, w) in enumerate(zip(side, reads, raw)):
        if direct:
            result.append(words[direct])
            continue
        peers = [v for v in refs if v[1] != b]
        retry = context(rgb, b, peers)
        if (
            retry
            and retry.isdigit()
            and kind == "numeric"
            and len(peers) == 1
            and not w
        ):
            # A second independently legible numeral can supply the flanks
            # of a test. Do not extrapolate a sequence or fill in a gap.
            sure = [
                (v, box)
                for v, box in zip(raw, side)
                if v
                and v.isdigit()
                and len(v) == 1
                and box != b
                and all(v != k and box != p for k, p in peers)
            ]
            if (
                sure
                and context(rgb, b, sure) == retry
                and sum(
                    token(v) == retry and bool(c) and min(c) > 0.60
                    for v, c in guesses[i]
                )
                >= 2
            ):
                peers += sure
        phys = subscript(rgb, b, w, words) or signed(rgb, b, w, refs)
        other = {token(t) for t in printed(b, prior)}
        if w and token(w) not in words:
            # A tiny letter and a round zero can agree across the reader
            # and the crop model but still conflict with a visible code.
            # Leave the site for the reference-shape check below.
            folded = token(w).translate(str.maketrans("oil", "011"))
            if any(k.translate(str.maketrans("oil", "011")) == folded for k in words):
                w = None
        if phys:
            result.append(phys)
        elif retry and token(retry) in words and (not w or token(w) == token(retry)):
            result.append(words[token(retry)])
        elif w and (token(w) in other or (retry and token(w) == token(retry))):
            result.append(w)
        elif (
            retry
            and kind == "numeric"
            and retry.isdigit()
            and len(peers) >= 2
            and not w
        ):
            result.append(retry)
        else:
            result.append(None)
    return result
