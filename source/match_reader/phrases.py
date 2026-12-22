"""Ground a caption spanning several baselines in its original type.

The overview can suggest a search, but every character of the words must
be read at that location. Keep repeated full labels as separate sites.
"""

from collections import Counter
from statistics import median

import cv2
import numpy as np

from . import labels, local_print, second_read
from .inventory import token
from .labels import center, dimension, union


def plain(word):
    if not word or not word.isascii():
        return ""
    if any(c not in " ,()" and not c.isalnum() for c in word):
        return ""
    if not any(c.isalpha() for c in word):
        return ""
    return second_read.cleaned(word)


def adjacent(b, c):
    w, t = dimension(b)
    left_edge, h = dimension(c)
    if not 0.53 * t < h < 1.6 * t or not -0.07 * t < c[1] - b[3] < 0.80 * max(h, t):
        return False
    return min(abs(center(b)[0] - center(c)[0]), abs(c[0] - b[0])) < 0.73 * max(h, t)


def paths(strips, readings, keys):
    hits = []

    def search(ids, key):
        if key in keys:
            hits.append((ids, key))
        if len(ids) >= 4 or not any(
            len(k) > len(key) and k.startswith(key) for k in keys
        ):
            return
        for j, w in readings.items():
            if adjacent(strips[ids[-1]], strips[j]):
                search(ids + (j,), key + w)

    for i, v in readings.items():
        if v:
            search((i,), v)
    for ids, key in hits:
        if any(set(ids) & set(other) and ids != other for other, _ in hits):
            continue
        yield list(union([strips[i] for i in ids])), key, len(ids)


def gather(rgb, lines, subjects, *, repeat=False):
    """Use a compact second pass only for captions missing from a roster."""
    hts = [dimension(z["box"])[1] for z in lines if 12 <= dimension(z["box"])[1] <= 86]
    if not hts or not 3 <= len(subjects) <= 40:
        return lines
    known = {token(t) for t in subjects}
    needed = known if repeat else known - {token(z["text"]) for z in lines}
    if not needed:
        return lines
    count = Counter(plain(t) for t in subjects)
    keys = {
        plain(t): t for t in subjects if len(plain(t)) >= 4 and count[plain(t)] == 1
    }
    missing = {k for k, v in keys.items() if token(v) in needed}
    if not missing:
        return lines
    h = min(50.0, max(min(hts), 0.54 * median(hts)))
    # Differentiate fine ink from the broad connector, then remove
    # sites which already have an independent complete reading.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    existing = [v for v in lines if token(v["text"]) in known]
    strips = local_print.stripes((gray < 160).astype(np.uint8), h, round(h * 0.79))
    strips = [
        b
        for b in strips
        if not any(labels.contains(z["box"], center(b), 0) for z in existing)
    ]
    if not 1 <= len(strips) <= 32:
        return lines
    readings = {}
    for i, b in enumerate(strips):
        w, t = dimension(b)
        if t < h * 0.6 or w / t > max(map(len, missing)) * 1.36:
            continue
        votes = Counter(word for word, _ in second_read.read(rgb, b))
        if not votes:
            continue
        word, n = votes.most_common(1)[0]
        if n < 4 or len(word) < 2:
            continue
        if any(word in k for k in missing):
            readings[i] = word
    extra = []
    replaced = set()
    for b, key, parts in paths(strips, readings, keys):
        if key not in missing:
            continue
        if any(labels.contains(b, center(z["box"]), 0) for z in existing):
            continue
        covered = [
            i for i, v in enumerate(lines) if labels.contains(b, center(v["box"]), 0)
        ]
        if any(
            not plain(lines[i]["text"]) or plain(lines[i]["text"]) not in key
            for i in covered
        ):
            continue
        replaced.update(covered)
        extra.append(
            dict(
                text=keys[key],
                box=b,
                role="node",
                kind="visual",
                read="corroborated print",
                baselines=parts,
                match=1.0,
            )
        )
    if not extra:
        return lines
    return [v for i, v in enumerate(lines) if i not in replaced] + extra


def stacked(rgb, lines, subjects, h):
    """Resolve repeated headings with their own smaller type below.

    Use the common foreground of existing print to find sites to query.
    Verify the complete spelling locally. Even if the other subtypes
    have all been seen, a partly legible caption stays anonymous.
    """
    keys = {second_read.cleaned(s): s for s in subjects}
    if len(keys) != len(subjects) or any(len(k) < 3 or not k.isalpha() for k in keys):
        return
    if any(
        not s.isascii()
        or s.lstrip().startswith("-")
        or any(not (c.isalpha() or c in " ,()-") for c in s)
        for s in subjects
    ):
        return
    pigments = []
    for line in lines:
        x, y, u, v = line["box"]
        colors = rgb[y:v, x:u].reshape(-1, 3)
        if len(colors) > 100:
            pigments.append(np.percentile(colors, 11, axis=0))
    if len(pigments) < 3:
        return
    color = np.rint(np.median(pigments, axis=0)).astype(np.int16)
    if color.max() > 135:
        return
    d = np.max(np.abs(rgb.astype(np.int16) - color), axis=2)

    def scan(threshold):
        return local_print.stripes((d < threshold).astype(np.uint8), h, round(h * 0.83))

    bold = scan(67)
    fine = scan(98)
    if not bold or not fine:
        return
    strips = [b for b in bold if dimension(b)[1] > 0.70 * h]
    starts = len(strips)
    for v in fine:
        if any(labels.contains(b, center(v), 2) for b in strips):
            continue
        strips.append(v)
    if not len(subjects) * 0.67 <= starts <= 50:
        return
    read = {}

    def local(i):
        if i in read:
            return read[i]
        votes = Counter(t for t, _ in second_read.read(rgb, strips[i]))
        first, count = votes.most_common(1)[0] if votes else ("", 0)
        read[i] = first if count >= 4 and len(first) >= 2 else ""
        return read[i]

    def search(i, prefix, chain):
        if len(read) >= 64 or len(chain) >= 4 or i in chain:
            return
        word = local(i)
        if not word:
            return
        prefix += word
        chain = chain + [i]
        if prefix in keys:
            yield prefix, chain
        if not any(k.startswith(prefix) and k != prefix for k in keys):
            return
        for j, box in enumerate(strips):
            if adjacent(strips[i], box):
                yield from search(j, prefix, chain)

    hits = []
    for i in range(starts):
        hits.extend(search(i, "", []))
    used = Counter(i for _, part in hits for i in part)
    seen = Counter(k for k, _ in hits)
    words = []
    for key, part in hits:
        if seen[key] > 1 or any(used[i] > 1 for i in part):
            continue
        box = list(union([strips[j] for j in part]))
        if any(
            labels.contains(box, center(s["box"]), 0)
            and second_read.cleaned(s["text"]) not in key
            for s in lines
        ):
            continue
        words.append(
            dict(
                text=keys[key],
                box=box,
                kind="visual",
                role="node",
                read="stacked caption",
                baselines=len(part),
            )
        )
    return words, fine
