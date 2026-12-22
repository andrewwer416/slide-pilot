"""Test a proposed spelling against alternate glyphs actually present in a crop.

The overview is a list of candidates. A per-character alignment must beat
competing names and stay close to the unconstrained reading. A short or
ambiguous code is left unread.
"""

import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

import cv2
import numpy as np

from . import labels, landmarks, spelling
from .inventory import token
from .labels import center, dimension, union


def base(word):
    text = unicodedata.normalize("NFKD", token(word))
    return "".join(c for c in text if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def alphabet():
    values = [""]
    source = [0]
    for letter in spelling.ALPHABET:
        s = base(letter)
        if len(s) > 1:
            s = letter
        if s not in values:
            values.append(s)
        source.append(values.index(s))
    encoder = np.zeros((len(source), len(values)), np.float32)
    encoder[np.arange(len(source)), source] = 1
    return values, encoder


def evidence(prob):
    """Sum case and accent variants before testing the complete word."""
    alphabet_, mapper = alphabet()
    p = prob @ mapper
    ids = p.argmax(axis=-1)
    free = "".join(
        alphabet_[v] for i, v in enumerate(ids) if v and (i == 0 or ids[i - 1] != v)
    )
    penalty = np.minimum(
        -np.log(np.maximum(p, 1.0e-12) / p.max(axis=1, keepdims=True)), 24.0
    )
    return free, penalty


def characters(s):
    alphabet_, _ = alphabet()
    return [alphabet_.index(c) for c in s if c in alphabet_]


def cost(loss, keys):
    """Viterbi alignment relative to the best free reading of the crop.

    Move by up to one character at each step. Repeated characters require
    an intervening blank. Include a possible blank before and after a word.
    """
    labels = [characters(k) for k in keys]
    widths = np.asarray(list(map(len, labels)), dtype=np.int32)
    n = len(keys)
    if not n:
        return []
    if widths.min() < 1:
        raise ValueError("Empty spelling")
    grid = np.zeros((n, int(2 * widths.max()) + 1), np.int32)
    for i, cs in enumerate(labels):
        grid[i, 1 : len(cs) * 2 : 2] = cs
    jump = (grid[:, 2:] > 0) & (grid[:, 2:] != grid[:, :-2])
    history = np.full_like(grid, 1e4, dtype=np.float32)
    history[:, 0] = 0
    for step in loss:
        advance = history.copy()
        advance[:, 1:] = np.minimum(advance[:, 1:], history[:, :-1])
        np.minimum(advance[:, 2:], history[:, :-2], out=advance[:, 2:], where=jump)
        history = advance + step[grid]
    end = widths * 2
    return (
        np.minimum(history[np.arange(n), end - 1], history[np.arange(n), end]) / widths
    )


def readings(rgb, boxes):
    trims = (0.18, 0.36, 0.61)
    chips = [
        spelling.letterbox(
            cv2.cvtColor(landmarks.local(rgb, b, pad), cv2.COLOR_RGB2GRAY)
        )
        for b in boxes
        for pad in trims
    ]
    result = []
    n = len(trims)
    batch = n * 2
    for i in range(0, len(chips), batch):
        result.extend(evidence(y) for y in spelling.probabilities(chips[i : i + batch]))
    return [result[i : i + n] for i in range(0, len(result), n)]


def rank(views, candidates):
    guesses = [s.strip("_~-<>|/") for s, p in views]
    plausible = []
    for key in candidates:
        k = base(key)
        if not k or len(k) > 50 or len(characters(k)) != len(k):
            continue
        sims = [SequenceMatcher(None, k, s, autojunk=False).ratio() for s in guesses]
        if max(sims) < 0.36:
            continue
        plausible.append((key, k, np.asarray(sims)))
    if not plausible:
        return []
    tests = [v[1] for v in plausible]
    scores = np.asarray([cost(p, tests) for _, p in views]).T
    values = []
    for (key, text, sims), penalty in zip(plausible, scores):
        adjusted = penalty + 2.3 * (1 - sims)
        score = float(0.37 * adjusted.min() + 0.63 * np.median(adjusted))
        values.append(
            (
                score,
                key,
                float(sims.max()),
                float(penalty.min()),
                sum(text == s for s in guesses),
            )
        )
    return sorted(values)


def distinct(tests, views):
    """Short codes need literal confirmation. Never infer one by elimination."""
    if not tests:
        return
    score, key, match, minimum, same = tests[0]
    n = len(base(key))
    if len(tests) > 1:
        rival, other = tests[1][:2]
        if rival - score < (0.3 if same >= 2 else 0.73):
            return
        if (
            not same
            and SequenceMatcher(None, key, other, autojunk=False).ratio() > 0.83
        ):
            # Closely related names may differ by an entire suffix. The
            # distinguishing characters must be visible on the page.
            suffix = key[len(other) :] if key.startswith(other) else ""
            if len(suffix) < 2 or sum(s.endswith(suffix) for s, p in views) < 2:
                return
    if n <= 3 and same < 2:
        return
    if score > (0.75 if n <= 3 else 3.2):
        return
    if not same and (
        n < 5 or match < 0.64 or minimum > 1.95 or score > min(2.85, 0.41 * n)
    ):
        return
    digits = re.findall(r"[0-9]+", key)
    counts = [re.findall(r"[0-9]+", s) for s, p in views]
    if digits and (
        digits not in counts or (same < 2 and any(d and d != digits for d in counts))
    ):
        return
    if any(d for d in counts) and not digits and not same:
        # Zero/O confusion is possible in printed uppercase words. Require
        # correspondence at the actual position, not an ignored suffix.
        confusions = [s for s, p in views if not re.search("[1-9]|0$", s)]
        if len(confusions) < 2:
            return
        if (
            max(
                SequenceMatcher(
                    None,
                    base(key),
                    s.replace("0", "o").replace("$", "s"),
                    autojunk=False,
                ).ratio()
                for s in confusions
            )
            < 0.84
        ):
            return
    return key, float(score)


def together(a, b):
    x, y = center(a)
    u, v = center(b)
    w, h = dimension(a)
    s, t = dimension(b)
    if not 0.58 * h < t < 1.8 * h:
        return False
    return (
        -0.24 * h <= b[1] - a[3] < 1.16 * max(h, t) and abs(x - u) < 0.38 * max(w, s)
    ) or (0 <= b[0] - a[2] <= h and abs(y - v) < 0.38 * h)


def join(views, other):
    # Use one explicit inter-line blank. A repeated letter at the turn
    # must start a new run in the flattened candidate string.
    result = []
    for (a, p), (b, q) in zip(views, other):
        boundary = np.full((1, p.shape[1]), 24.0, np.float32)
        boundary[:, 0] = 0
        result.append((a + b, np.concatenate([p, boundary, q])))
    return result


def alternatives(boxes, views, missing, words):
    hits = defaultdict(list)

    def propose(ids, chip):
        winner = distinct(rank(chip, words), chip)
        if not winner or winner[0] not in missing:
            return
        key, score = winner
        b = list(union([boxes[i] for i in ids]))
        hits[key].append((score + 0.095 * (len(ids) - 1), ids, b))

    joins = 0
    for i, b in enumerate(boxes):
        propose((i,), views[i])
        if not any(len(k) >= 4 for k in missing):
            continue
        for j, c in enumerate(boxes):
            if i == j or not together(b, c):
                continue
            if not any(s for s, p in views[i]) or not any(s for s, p in views[j]):
                continue
            if joins >= 120:
                break
            joined = join(views[i], views[j])
            # A third line is common for long labels inside a narrow card.
            if any(
                len(k) >= 8
                and any(
                    base(k).startswith(s) and len(s) >= 5 and len(s) < len(base(k))
                    for s, _ in joined
                )
                for k in missing
            ):
                for f, third in enumerate(boxes):
                    if f == i or f == j or not together(c, third) or joins >= 120:
                        continue
                    joins += 1
                    propose((i, j, f), join(joined, views[f]))
            if not any(
                SequenceMatcher(None, base(k), s, autojunk=False).ratio() > 0.58
                for s, p in joined
                for k in missing
                if len(k) >= 4
            ):
                continue
            joins += 1
            propose((i, j), joined)
    selected = []
    for key, options in hits.items():
        score, ids, box = min(options)
        if any(
            not set(ids) & set(js) and val <= score + 0.80 for val, js, b in options
        ):
            continue
        selected.append((key, score, ids, box))
    for key, score, ids, box in selected:
        if any(k != key and set(js) & set(ids) for k, v, js, b in selected):
            continue
        yield dict(
            text=missing[key],
            ref=missing[key],
            kind="visual",
            box=box,
            read="glyph alternatives",
            discovery="local print",
            alignment=round(score, 3),
        )


def locate(rgb, subjects, lines, regions):
    """Admit a located name only with direct pixel support and no conflict."""
    words = {token(v): v for v in subjects if token(v) not in ("", "?", "-")}
    if len(words) != len(subjects) or not 2 <= len(words) <= 44:
        return []
    present = {token(v["text"]) for v in lines}
    missing = {k: v for k, v in words.items() if k not in present}
    if not missing:
        return []
    boxes = []
    for v in regions:
        b = v["box"]
        w, h = dimension(b)
        if min(w, h) < 7 or w < 0.18 * h or h > min(174, 0.17 * len(rgb)):
            continue
        if any(
            labels.contains(a["box"], center(b), 0)
            for a in lines
            if token(a["text"]) in words
        ):
            continue
        if any(max(abs(x - y) for x, y in zip(b, c)) < 3 for c in boxes):
            continue
        boxes.append(b)
    if not 1 <= len(boxes) <= 82:
        return []
    return list(alternatives(boxes, readings(rgb, boxes), missing, words))


def supplement(rgb, groups, lines, regions, unused, network):
    # Shared prefixes can make two inventory names vote for one patch.
    # Check for a second, *distinct* patch even if neither went unplaced.
    if not unused and not network:
        return lines, unused
    words = [name for g in groups for name in g]
    recovered = locate(rgb, words, lines, regions)
    if not recovered:
        return lines, unused
    kept = list(lines)
    unplaced = list(unused)
    for item in recovered:
        name = item["text"]
        if not network and name not in unplaced:
            continue
        # The same inscription can have a slightly different spelling in
        # the overview. Two readings of one box do not make two nodes.
        if network and any(
            v.get("ref") == name and tuple(v["box"]) == tuple(item["box"]) for v in kept
        ):
            continue
        item.update(
            match=1.0, votes=[(0, i) for i, g in enumerate(groups) if name in g]
        )
        if network:
            item["role"] = "node"
        kept.append(item)
        if name in unplaced:
            unplaced.remove(name)
    return kept, unplaced
