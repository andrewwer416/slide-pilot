"""Locate tiny light and dark labels printed directly on a textured slide.

A strip needs local contrast, a measured letter scale and direct support
from the glyph recognizer. Cropped names are not completed from proximity.
"""

import cv2
import numpy as np

from . import alternatives as alt
from . import spelling, unlisted
from .inventory import token
from .labels import box_dist, center, dimension, union


def stripes(m, h, width):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 30000:
        return []
    w, t = stats[:, 2], stats[:, 3]
    ok = (
        (t >= h * 0.19)
        & (w >= h * 0.09)
        & (t <= h * 1.45)
        & (w <= h * 9)
        & (stats[:, 4] > 0.014 * h * h)
    )
    stripe = ok[ids].astype(np.uint8)
    pupil = cv2.morphologyEx(stripe, cv2.MORPH_CLOSE, np.ones((3, width), np.uint8))
    _, _, st, _ = cv2.connectedComponentsWithStats(pupil)
    pool = []
    for x, y, w, t, n in st.tolist()[1:]:
        if not (1.42 * t < w < 20 * h and 0.50 * h < t < 1.59 * h and n > 0.38 * t * w):
            continue
        if w * h < 1.73 * h * h:
            continue
        pool.append([x, y, x + w, y + t])
    return pool if len(pool) <= 72 else []


def regions(rgb, h):
    chroma = np.ptp(rgb, axis=2)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    size = max(5, round(0.63 * h) | 1)
    for d in (gray, 255 - gray):
        z = cv2.morphologyEx(d, cv2.MORPH_TOPHAT, np.ones((size, size), np.uint8))
        for level, limit, bright, width in [(48, 100, 150, 0.56), (74, 137, 124, 0.48)]:
            t = (z > level) & (d > bright) & (chroma < limit)
            boxes = stripes(t.astype(np.uint8), h, max(3, round(width * h)))
            if boxes:
                yield boxes


def pin(box, key, prior, h):
    return any(
        token(v["text"]) == key and box_dist(v["box"], center(box)) < h * 0.75
        for v in prior
        if v.get("text")
    )


def focus(rgb, box):
    """Recheck fine print against the two strips of paper bordering it.

    Thick blurred type can occupy most of the crop. Get polarity from
    outside the crop, then compensate mild blur before recognition.
    """
    x, y, u, v = box
    h = v - y
    if h < 5 or h > 42 or u - x < 4 or y < 3 or v + 3 > len(rgb):
        return []
    gray = cv2.cvtColor(rgb[y - 1 : v + 1, x:u], cv2.COLOR_RGB2GRAY)
    border = rgb[y - 3 : v + 3, max(0, x - 5) : u + 5]
    paper = cv2.cvtColor(border, cv2.COLOR_RGB2GRAY)
    bg = np.median(np.r_[paper[:2].ravel(), paper[-2:].ravel()])
    image = cv2.resize(
        gray, None, fx=3.75, fy=3.0, interpolation=cv2.INTER_CUBIC
    ).astype(np.float32)
    low, hi = np.percentile(image, [4, 94])
    if hi - low < 46:
        return []
    blur = cv2.GaussianBlur(image, (0, 0), 0.27 * h)
    patch = np.clip(
        255 * (image + 1.4 * (image - blur) - low) / (hi - low), 0, 255
    ).astype(np.uint8)
    if bg > (low + hi) / 2:
        patch = 255 - patch
    chips = []
    for pad in (0.16, 0.28, 0.48):
        margin = round(pad * 3 * h)
        chips.append(
            spelling.letterbox(
                cv2.copyMakeBorder(
                    patch, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0
                )
            )
        )
    return [alt.evidence(v) for v in spelling.probabilities(chips)]


def inspect_again(rgb, parts, views, words, prior, h):
    """The unfiltered and enhanced crops must favor the same name.
    Retain a conflicting literal transcription only on repeated exact reads.
    """
    tests = alt.rank(views, words)
    if not tests:
        return
    score, key, similarity, penalty, same = tests[0]
    if len(key) < 5 or any(c.isdigit() for c in key):
        return
    if similarity < 0.58 or penalty > 2.55 or score > 3.25:
        return
    if len(tests) > 1 and tests[1][0] - score < 1.1:
        return
    detail = [focus(rgb, b) for b in parts]
    if not all(detail):
        return
    enhanced = alt.join(*detail) if len(parts) == 2 else detail[0]
    box = list(union(parts))
    literal = views[0][0]
    if (
        len(parts) == 1
        and literal.isalpha()
        and len(literal) >= 5
        and literal not in words
        and similarity > 0.89
        and all(s == literal for s, _ in views)
        and sum(s == literal for s, _ in enhanced) >= 2
    ):
        return dict(
            text=literal,
            overview=words[key],
            box=box,
            kind="visual",
            role="node",
            read="local inscription",
            alignment=0.18,
        )
    item = proposal(box, enhanced, words, prior, h)
    if not item or token(item["text"]) != key:
        return
    item.update(
        read="sharpened local letters",
        alignment=round(0.5 * (score + item["alignment"]), 3),
    )
    return item


def proposal(box, views, words, prior, h):
    tests = alt.rank(views, words)
    if not tests:
        return
    choice = alt.distinct(tests, views)
    score, key, similarity, penalty, same = tests[0]
    if not choice:
        # A previous crop containing the same phrase can disambiguate
        # a long, imperfect local reading. Codes need literal support.
        if not pin(box, key, prior, h) or any(t.isdigit() for t in key):
            return
        if len(tests) > 1 and tests[1][0] - score < 1.3:
            return
        long = len(key) >= 8 and similarity > 0.78 and score < 1.6 and penalty < 1.15
        short = len(key) >= 4 and similarity >= 0.68 and score < 2.55 and penalty < 0.52
        if not (long or short):
            return
    return dict(
        text=words[key],
        box=list(box),
        kind="visual",
        role="node",
        read="local letters",
        alignment=round(float(score), 3),
    )


def survey(rgb, boxes, words, prior, h):
    views = alt.readings(rgb, boxes)
    for i, (b, vs) in enumerate(zip(boxes, views)):
        if item := proposal(b, vs, words, prior, h):
            yield item
        else:
            # If both the earlier reader and every local read see a
            # different literal inscription, retain that inscription.
            if item := inspect_again(rgb, [b], vs, words, prior, h):
                yield item
            free = {s for s, c in vs}
            if len(free) == 1:
                literal = next(iter(free))
                for v in prior:
                    if (
                        len(literal) >= 4
                        and v.get("text")
                        and token(v["text"]) == literal
                        and box_dist(v["box"], center(b)) < 0.46 * h
                        and token(v.get("ref") or "") in words
                        and literal not in words
                    ):
                        yield dict(
                            text=v["text"],
                            box=b,
                            kind="visual",
                            role="node",
                            read="local inscription",
                            overview=v.get("ref"),
                            alignment=0.12,
                        )
                        break
        for j, c in enumerate(boxes):
            if i == j or not alt.together(b, c):
                continue
            joined = alt.join(vs, views[j])
            if not any(len(s) >= 6 for s, p in joined):
                continue
            if item := proposal(union([b, c]), joined, words, prior, h):
                yield item
            elif item := inspect_again(rgb, [b, c], joined, words, prior, h):
                yield item


def select(h, all_words):
    located = []
    for v in sorted(all_words, key=lambda e: e["alignment"]):
        b = v["box"]
        if any(
            box_dist(w["box"], center(b)) < 0.6 * h
            or box_dist(b, center(w["box"])) < 0.6 * h
            for w in located
        ):
            continue
        located.append(v)
    return located


def read(rgb, lines, loose, subjects, h):
    words = {token(s): s for s in subjects}
    prior = lines + list(loose)
    found = []
    for item in prior:
        if not item.get("text") or token(item["text"]) not in words:
            continue
        if (
            not unlisted.nearby(item)
            or not 0.65 * h < dimension(item["box"])[1] < 1.6 * h
        ):
            continue
        found.append(dict(item, alignment=0.55, role="node"))
    for boxes in regions(rgb, h):
        found.extend(survey(rgb, boxes, words, prior, h))
    return select(h, found)
