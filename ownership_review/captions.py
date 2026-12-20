"""Use glyph-support columns to separate bare labels from their connecting marks."""

import numpy as np

from photo_review.review import engine
from slide_core import normalized_phrase as norm


def ink_span(c):
    bg = np.median(c, axis=(0, 1))
    level = abs(c - bg).max(2)
    ink = np.median(c[level >= np.percentile(level, 90)], axis=0)
    strength = np.max(abs(ink - bg))
    if strength < 35:
        return None
    return ink, strength


def pillars(c, ink, strength):
    near = abs(c - ink).max(2) < 0.40 * strength
    span = np.where(
        near.any(axis=0), len(near) - near.argmax(axis=0) - near[::-1].argmax(axis=0), 0
    )
    return np.flatnonzero((near.sum(axis=0) >= 0.18 * len(c)) & (span >= 0.35 * len(c)))


def geometry(image, n):
    """Keep the horizontal extent of glyphs, excluding hairlines and arrowheads."""
    if not n.get("bare") or not n.get("preferred"):
        return n
    box = n.get("strip", n["box"])
    left, t, r, b = np.rint(np.array(box) * (image.size * 2)).astype(int)
    h = b - t
    if not 8 <= h <= 84 or not 1.5 * h < r - left < 24 * h:
        return n
    if (
        n.get("quad")
        and abs(n["quad"][0][1] - n["quad"][1][1]) * image.height > 0.22 * h
    ):
        return n
    c = np.array(image.crop((left, t, r, b))).astype(float)
    pair = ink_span(c)
    if pair is None:
        return n
    idx = pillars(c, *pair)
    if len(idx) < 5:
        return n
    x, u = int(left + idx[0]), int(left + idx[-1] + 1)
    options = n.get("readings", [])
    if n.get("label"):
        k = norm(n["label"])
        full = [
            a["text"]
            for a in options
            if a.get("rapid_views", 0) >= 2
            and (
                norm(a["text"]).endswith(" " + k) or norm(a["text"]).startswith(k + " ")
            )
        ]
        if not full:
            return n
        a, _, z, _ = np.rint(np.array(n["box"]) * (image.size * 2))
        if (
            z <= a
            or not k
            or x > a + 0.38 * h
            or u < z - 0.38 * h
            or (u - x) < (z - a) + 0.7 * h
        ):
            return n
        text = full[0]
        if not 0.55 < ((u - x) / (z - a)) / (len(text) / len(k)) < 1.45:
            return n
        n = dict(n, preferred=text)
    else:
        # Keep a border already corrected by the previous arrow detector.
        if max(abs(a - z) * s for a, z, s in zip(box, n["box"], image.size * 2)) > 2:
            return n
        if max(x - left, r - u) < max(0.37 * h, 0.005 * max(image.size)):
            return n
        if u - x < 0.60 * (r - left):
            return n
        if x - left < 0.35 * h:
            x = left
        if r - u < 0.35 * h:
            u = r
    left = max(left, x - round(0.09 * h))
    r = min(r, u + round(0.09 * h))
    new = [left / image.width, box[1], r / image.width, box[3]]
    # A tiny change in the mask can disrupt the tangent at the landing.
    if (
        not n.get("label")
        and max(abs(a - z) * s for a, z, s in zip(new, n["box"], image.size * 2))
        < 0.35 * h
    ):
        return n
    return dict(n, box=new, strip=new, context=new)


def _read(image, node):
    from stroke_review.glyphs import _views

    crops = _views(image, node)
    if not crops:
        return []
    results, _ = engine().text_rec(crops)
    return [" ".join(text.split()) for text, conf in results if conf > 0.90]


def _full_line(image, node, nodes):
    """Read a nearby aligned fragment only when it lacks an owner of its own."""
    left, t, right, b = np.rint(np.array(node["box"]) * (image.size * 2)).astype(int)
    h = b - t
    if not 8 <= h <= 55 or not 1.3 * h <= right - left < 13 * h:
        return node
    core = np.array(image.crop((left, t, right, b))).astype(float)
    pair = ink_span(core)
    if pair is None:
        return node
    origin = max(0, left - 6 * h)
    patch = np.array(
        image.crop((origin, t, min(right + 6 * h, image.width), b))
    ).astype(float)
    x = origin + pillars(patch, *pair)
    if len(x) < 5:
        return node
    spans = np.split(x, np.flatnonzero(np.diff(x) > 0.78 * h) + 1)
    candidates = [
        v for v in spans if v[0] <= left + 0.4 * h and v[-1] >= right - 0.4 * h
    ]
    if len(candidates) != 1:
        return node
    v = candidates[0]
    if (v[0] < left - 0.8 * h) == (v[-1] > right + 0.8 * h):
        return node
    box = [
        float(min(v[0] - 1, left) / image.width),
        node["box"][1],
        float(max(v[-1] + 2, right) / image.width),
        node["box"][3],
    ]
    if not 0 <= box[0] < box[2] <= 1:
        return node
    for other in nodes:
        if other["id"] == node["id"]:
            continue
        a, y, c, s = other["box"]
        if max(a, box[0]) < min(c, box[2]) and max(y, box[1]) < min(s, box[3]):
            return node
    choices = _read(image, dict(node, strip=box))
    words = [text.strip(" -–—→←") for text in choices]
    if len(words) < 3 or len(set(words)) != 1:
        return node
    text = words[0]
    old = node["preferred"]
    if not (
        norm(text).startswith(norm(old) + " ") or norm(text).endswith(" " + norm(old))
    ):
        return node
    if len(norm(text).split()) != len(norm(old).split()) + 1:
        return node
    if not text.replace(" ", "").isalpha():
        return node
    return dict(node, box=box, strip=box, context=box, preferred=text)


def _spacing(image, node):
    current = norm(node["preferred"])
    if not 4 <= len(current) <= 25:
        return node
    choices = {
        r["text"]
        for r in node.get("readings", [])
        if norm(r["text"]).replace(" ", "") == current.replace(" ", "")
        and len(norm(r["text"]).split()) > len(current.split())
    }
    if not choices:
        return node
    reads = _read(image, node)
    for text in sorted(choices):
        if sum(norm(s) == norm(text) for s in reads) >= 2:
            return dict(node, preferred=text)
    return node


def refine(image, nodes):
    """Return provisional regions. Never overwrite the indexed label or identifier."""
    out = []
    for n in nodes:
        if not n.get("bare") or not n.get("preferred") or image.mode != "RGB":
            out.append(n)
            continue
        m = geometry(image, n)
        if n.get("label") and not n.get("strip"):
            m = _full_line(image, n, nodes)
        elif not n.get("label") and n.get("strip"):
            m = _spacing(image, m)
        out.append(m)
    return out
