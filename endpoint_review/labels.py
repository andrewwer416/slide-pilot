"""Find text by location first. Preserve conflicting readings of the same pixels."""

from collections import defaultdict
from contextlib import nullcontext
from math import hypot

import cv2
import numpy as np
from PIL import Image

from layout_review.captions import crop, verifier
from photo_review.captions import readings
from photo_review.review import engine, read_captions
from slide_core import normalized_phrase

from .contacts import trim_arrow


def tiled(image):
    """One extra detector view. An overlap never votes twice for a word."""
    w, h = image.size
    mx, my = round(w * 0.42), round(h * 0.42)
    for x, r in ((0, w - mx), (mx, w)):
        for y, b in ((0, h - my), (my, h)):
            with image.crop((x, y, r, b)) as tile:
                for quad, text, conf in readings(engine(), tile, 1200):
                    # Discard fragments truncated by internal tile boundaries.
                    if any(
                        (x and u < 4)
                        or (y and v < 4)
                        or (r < w and u > tile.width - 4)
                        or (b < h and v > tile.height - 4)
                        for u, v in quad
                    ):
                        continue
                    yield [[u + x, v + y] for u, v in quad], text, conf


def bounds(quad):
    x, y = zip(*quad)
    return min(x), min(y), max(x), max(y)


def overlap(a, b):
    """Intersection over union in page pixels."""
    x, y, r, s = a
    u, v, q, t = b
    area = max(0, min(q, r) - max(u, x)) * max(0, min(t, s) - max(v, y))
    return area / max(1, (r - x) * (s - y) + (q - u) * (t - v) - area)


def groups(image):
    # Use initial geometry as the anchor to prevent chains of overlap drifting
    # into another line. Keep at most one detection per view per location.
    views = [*read_captions(image), tiled(image)]
    locations = []
    for index, view in enumerate(views):
        for quad, text, score in sorted(view, key=lambda item: -item[2])[:192]:
            text = " ".join(text.split())
            if score < 0.73 or not normalized_phrase(text) or len(text) > 80:
                continue
            p = np.asarray(quad, dtype=np.float32)
            height = float(np.linalg.norm(p[3] - p[0]))
            width = float(np.linalg.norm(p[1] - p[0]))
            if not (
                3 <= height <= 0.08 * max(image.size) and 3 <= width <= 30 * height
            ):
                continue
            box = bounds(quad)
            best, i = max(
                ((overlap(box, a), i) for i, (a, _) in enumerate(locations)),
                default=(0, -1),
            )
            if best < 0.48:
                locations.append((box, {}))
                i = len(locations) - 1
            locations[i][1].setdefault(index, (quad, text, score, height))
    return sorted(
        (list(items.values()) for _, items in locations),
        key=lambda g: (-len(g), -max(v[2] for v in g)),
    )[:128]


def owner(box, subjects, h):
    """Return one owner, None for a standalone line, or False for ambiguity."""
    a, b, c, d = box
    u, v = (a + c) / 2, (b + d) / 2
    scores = []
    blocked = False
    for node, (x, y, r, s) in subjects:
        w, height = r - x, s - y
        cx, cy = (x + r) / 2, (y + s) / 2
        if node.get("bare"):
            if overlap(box, (x, y, r, s)) >= 0.34:
                scores.append((0, node["id"]))
            elif x <= u <= r and y <= v <= s:
                blocked = True
            continue
        if x <= u <= r and y <= v <= s:
            blocked = True
            # A central card title can be the label. Tiny menu rows cannot.
            if (
                abs(cx - u) < w * 0.24
                and abs(cy - v) < height * 0.28
                and h > height * 0.14
            ):
                scores.append((0.2 * hypot(cx - u, cy - v), node["id"]))
            continue
        gap = hypot(max(x - c, a - r, 0), max(y - d, b - s, 0))
        if gap > min(2 * h, max(w, height) * 0.36):
            continue
        blocked = True
        if c - a > 2.15 * w or h > height * 0.55:
            continue
        if x <= u <= r:
            offset = abs(cx - u)
        elif y <= v <= s:
            offset = abs(cy - v)
        else:
            continue
        scores.append((gap + 0.26 * offset, node["id"]))
    scores.sort()
    if not scores:
        return False if blocked else None
    if len(scores) > 1 and scores[1][0] - scores[0][0] < 0.5 * h:
        return False
    return scores[0]


def reread(bgr, items, api):
    """Read an aligned strip independently. Never construct or fix identifiers."""
    votes = defaultdict(list)
    for _, text, score, _ in items:
        votes[text].append(float(score))
    quad = max(items, key=lambda v: v[2])[0]
    extra = ""
    if api is not None:
        strip = cv2.copyMakeBorder(
            crop(bgr, quad), 12, 12, 18, 18, cv2.BORDER_CONSTANT, value=255
        )
        with Image.fromarray(strip) as patch:
            api.SetImage(patch)
            candidate = " ".join(api.GetUTF8Text().split())
            if (
                api.MeanTextConf() >= 78
                and normalized_phrase(candidate)
                and len(candidate) <= 80
            ):
                extra = candidate
                votes.setdefault(candidate, [])
    ranked = sorted(
        votes,
        key=lambda t: (len(votes[t]) + (extra == t), extra == t, sum(votes[t])),
        reverse=True,
    )
    return [
        dict(text=t, rapid_views=len(votes[t]), tesseract=(t == extra))
        for t in ranked
        if extra == t or len(votes[t]) >= 2 or max(votes[t]) >= 0.84
    ][:3]


def locate(image, nodes):
    """Associate readings with subjects, or create independent text regions."""
    subjects = [
        (n, tuple(v * d for v, d in zip(n["box"], image.size * 2))) for n in nodes
    ]
    by_id = {n["id"]: dict(n) for n in nodes}
    options = defaultdict(list)
    free = []
    for items in groups(image):
        box = tuple(float(v) for v in np.median([bounds(q) for q, *_ in items], axis=0))
        h = float(np.median([i[3] for i in items]))
        match = owner(box, subjects, h)
        if match is False:
            continue
        area = [max(0.0, min(1.0, z / d)) for z, d in zip(box, image.size * 2)]
        if area[2] <= area[0] or area[3] <= area[1]:
            continue
        if match is None:
            if len(items) >= 2 or items[0][2] >= 0.9:
                free.append((area, items))
        else:
            score, key = match
            options[key].append((score / h, area, items))

    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    def strip_data(area, items, texts):
        quad = max(items, key=lambda item: item[2])[0]
        normalized = [
            [max(0.0, min(1.0, float(v) / d)) for v, d in zip(point, image.size)]
            for point in quad
        ]
        return dict(strip=area, quad=normalized, readings=texts)

    with verifier() or nullcontext() as api:
        for key, choices in options.items():
            choices.sort(key=lambda c: c[0])
            if len(choices) > 1 and choices[1][0] - choices[0][0] < 0.35:
                continue
            _, area, items = choices[0]
            texts = reread(bgr, items, api)
            if texts:
                by_id[key].update(strip_data(area, items, texts))
        for i, (area, items) in enumerate(free[:64]):
            texts = reread(bgr, items, api)
            if not texts or (
                len(items) < 2
                and not (texts[0]["tesseract"] and texts[0]["rapid_views"])
            ):
                continue
            # Multi-scale detectors may report both one word and the entire
            # caption. An overlapping second box cannot be a second subject.
            if any(
                n.get("bare")
                and overlap(
                    tuple(v * d for v, d in zip(n["box"], image.size * 2)),
                    tuple(v * d for v, d in zip(area, image.size * 2)),
                )
                > 0.15
                for n in by_id.values()
            ):
                continue
            key = f"word-{i}"
            while key in by_id:
                key += "x"
            by_id[key] = dict(
                id=key,
                box=trim_arrow(image, area, texts),
                context=area,
                bare=True,
                label="",
                **strip_data(area, items, texts),
            )
    return list(by_id.values())


def preferred(node):
    """Choose a single provisional reading, leaving the measured label intact."""
    import re
    from difflib import SequenceMatcher

    original = node.get("label", "")
    options = node.get("readings", [])
    check = next((v for v in options if v["tesseract"]), None)
    if not check:
        return original or (options[0]["text"] if options else "")
    text = check["text"]
    before, after = normalized_phrase(original), normalized_phrase(text)
    joined = after.replace(" ", "")
    votes = sum(
        v["rapid_views"]
        for v in options
        if normalized_phrase(v["text"]).replace(" ", "") == joined
    )
    if not original:
        if normalized_phrase(options[0]["text"]) == after:
            return options[0]["text"]
        return text if votes >= 2 else options[0]["text"]
    if (
        not after
        or votes < 2
        or re.findall(r"\d+", before) != re.findall(r"\d+", after)
    ):
        return original
    if sorted(before.split()) == sorted(after.split()) and check["rapid_views"]:
        return text
    if (
        check["rapid_views"] >= 2
        and SequenceMatcher(None, before, after).ratio() >= 0.8
    ):
        return text
    return original
