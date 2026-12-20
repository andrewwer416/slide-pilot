"""Read nearby text at three scales. No names or slide numbers needed."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher

from connector_evidence import (
    _box_gap,
    _caption_words,
    _center_of,
    _photo_panels,
    _visible_caption_space,
)
from slide_core import normalized_phrase


def readings(engine, im, edge):
    import cv2
    import numpy as np

    f = edge / max(im.size)
    sample = cv2.resize(
        cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR),
        None,
        fx=f,
        fy=f,
        interpolation=cv2.INTER_CUBIC,
    )
    result, _ = engine(sample)
    return [
        [(np.asarray(box) / f).tolist(), label, float(prob)]
        for box, label, prob in result or []
    ]


def attached(image, panels, results):
    # Score each external label against all subjects. Require a unique owner.
    scale = 1000 / max(image.size)
    words = []
    for quad, text, conf in results:
        if conf < 0.78 or not 1 <= len(text) <= 80:
            continue
        x, y = zip(*quad)
        rect = tuple(v * scale for v in (min(x), min(y), max(x), max(y)))
        if not 4 <= rect[3] - rect[1] <= 40:
            continue
        words.append((rect, text.strip()))
    labels = _caption_words(words, True)
    options = defaultdict(list)
    for rect, text in labels:
        a, b, c, d = rect
        u, v = _center_of(rect)
        scores = []
        for i, box in enumerate(panels):
            x, y, r, s = [v * scale * dim for v, dim in zip(box, image.size * 2)]
            width, height = r - x, s - y
            if c - a > width * 1.7 or d - b > height * 0.48:
                continue
            cx, cy = (x + r) / 2, (y + s) / 2
            if x <= u <= r and min(abs(v - y), abs(v - s)) < 0.4 * height:
                cost = min(abs(v - y), abs(v - s)) + 0.15 * abs(cx - u)
            elif (
                y <= v <= s
                and (u < x or u > r)
                and min(abs(c - x), abs(a - r)) < width * 0.6
            ):
                cost = min(abs(c - x), abs(a - r)) + 0.12 * abs(cy - v)
            else:
                continue
            scores.append((cost, i))
        scores.sort()
        if not scores or len(scores) > 1 and scores[1][0] - scores[0][0] < 4:
            continue
        cost, i = scores[0]
        text = _visible_caption_space(image, tuple(2.4 * t for t in rect), text)
        options[i].append((cost, text, rect))
    out = {}
    for i, lst in options.items():
        lst.sort()
        if len(lst) == 1 or lst[1][0] - lst[0][0] >= 3:
            out[i] = lst[0][1:]
    return out


def clean(t):
    return normalized_phrase(t).replace(" ", "")


def choose(old, proposals):
    if not proposals:
        return old
    # Two agreeing views can separate a truncated label from nearby notes.
    votes = defaultdict(list)
    for val, rect in proposals:
        if clean(val):
            votes[clean(val)].append(val)
    if not votes:
        return old
    top = sorted(votes, key=lambda k: (len(votes[k]), len(k)), reverse=True)
    winner = top[0]
    if len(votes[winner]) < 2:
        if len(top) > 1 or old and not (clean(old) == winner or clean(old) in winner):
            return old
        if len(winner) < 3:
            return old
    if len(proposals) >= 2:
        # A rule can obscure an initial or short prefix in both normal views.
        # Prefer the expanded reading only if its remaining tokens agree.
        expanded = normalized_phrase(proposals[-1][0])
        if (
            len(expanded.split()) > 1
            and clean(" ".join(expanded.split()[1:])) == winner
            and len(expanded.split()[0]) <= 2
        ):
            winner = clean(expanded)
    if (
        len(normalized_phrase(old).split()) > 1
        and all(len(normalized_phrase(v).split()) == 1 for v in votes[winner])
        and SequenceMatcher(None, clean(old), winner).ratio() > 0.85
    ):
        return old
    if clean(old) == winner and len(normalized_phrase(old).split()) >= len(
        normalized_phrase(votes[winner][0]).split()
    ):
        return old
    return max(votes[winner], key=lambda v: len(normalized_phrase(v).split()))


def spelling(chosen, proposals):
    """Use only variants the reader produced with exactly the same search terms."""
    key = normalized_phrase(chosen)
    forms = [t.strip() for t, _ in proposals if normalized_phrase(t) == key]
    if not key or len(forms) < 2:
        return chosen
    counts = Counter("".join(t.split()) for t in forms)
    best, freq = counts.most_common(1)[0]
    if freq <= len(forms) / 2:
        return chosen
    # Crop re-OCR often closes gaps. Preserve visible spacing if one read retained it.
    candidates = [t for t in [chosen, *forms] if "".join(t.split()) == best]
    return max(candidates, key=lambda t: (len(t.split()), forms.count(t)))


def refine(image, nodes, read):
    boxes = _photo_panels(image)

    # Discard small, overlapping flat panels at a photo edge before assigning text.
    def panel_area(b):
        return (b[2] - b[0]) * (b[3] - b[1])

    def overlaps(b, o):
        return min(b[2], o[2]) > max(b[0], o[0]) and min(b[3], o[3]) > max(b[1], o[1])

    boxes = [
        b
        for b in boxes
        if not any(overlaps(b, o) and panel_area(o) > 2 * panel_area(b) for o in boxes)
    ]
    views = [attached(image, boxes, r) for r in read]
    out = []
    for n in nodes:
        matches = [
            i
            for i, box in enumerate(boxes)
            if _box_gap(_center_of(n["box"]), box)
            == _box_gap(_center_of(box), n["box"])
            == 0
        ]
        if len(matches) != 1:
            out.append(n)
            continue
        i = matches[0]
        options = [v[i] for v in views if i in v]
        label = spelling(choose(n["label"], options), options)
        context = n["context"]
        if label != n["label"]:
            x, y, r, b = n["box"]
            for t, rect in options:
                if clean(t) != clean(label):
                    continue
                a, u, c, d = [
                    max(0, min(1, v * max(image.size) / 1000 / s))
                    for v, s in zip(rect, image.size * 2)
                ]
                context = [min(x, a), min(y, u), max(r, c), max(b, d)]
                break
        out.append(dict(n, label=label, context=context))
    return out
