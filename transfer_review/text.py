"""Require local glyph and recognition evidence before revising a short caption."""

import re

import cv2
import numpy as np
from PIL import Image

from layout_review.captions import verifier
from local_review.readback import crops
from photo_review.review import engine
from slide_core import normalized_phrase as norm


def separated(gray, ratio):
    mask = gray < 145
    ink = np.flatnonzero(mask.sum(0) > 3)
    if len(ink) < 8:
        return False
    gaps = np.diff(ink) - 1
    h = np.ptp(np.where(mask)[0])
    valid = (gaps >= 0.23 * h) & (gaps >= 0.85 * gaps.max())
    positions = ((ink[:-1] + ink[1:]) * 0.5 - ink[0]) / max(1, np.ptp(ink))
    return np.any(valid & (abs(positions - ratio) < 0.15))


def resolve(image, node):
    old = node.get("preferred", "")
    if (
        node.get("label")
        or not node.get("strip")
        or not 3 <= len(old) <= 18
        or " " in old
    ):
        return node
    alternatives = {
        norm(r["text"])
        for r in node.get("readings", [])
        if r.get("rapid_views") and r.get("tesseract") and norm(r["text"]) != norm(old)
    }
    split = re.fullmatch(r"([A-Za-z]{2,})([0-9]+|[A-Z])", old)
    if not alternatives and not split:
        return node
    patches = crops(image, node)
    if not patches:
        return node
    api = verifier()
    if api is None:
        return node
    from tesserocr import PSM

    checks = []
    with api:
        for crop in patches:
            with Image.fromarray(crop) as tile:
                api.SetPageSegMode(PSM.SINGLE_LINE)
                api.SetImage(tile)
                checks.append((norm(api.GetUTF8Text()), api.MeanTextConf()))
    reads = engine().text_rec(
        [cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) for crop in patches]
    )[0]
    if len(reads) != 2:
        return node
    for (t, c), (s, p) in zip(checks, reads):
        if (
            c >= 90
            and p >= 0.95
            and norm(s) == t
            and t in alternatives
            and len(old) == len(t)
            and old.isalpha()
            and t.isalpha()
            and sum(x != y for x, y in zip(t, norm(old))) == 1
        ):
            return dict(node, preferred=s.strip())
    if not split:
        return node
    name = " ".join(split.groups())
    if not separated(patches[0], len(split[1]) / len(old)):
        return node
    rapid = any(norm(s) == norm(name) and p >= 0.88 for s, p in reads)
    votes = sum(s == norm(name) for s, _ in checks)
    if (
        votes == 2
        and any(norm(s).replace(" ", "") == norm(old) for s, p in reads if p >= 0.9)
    ) or (rapid and votes):
        return dict(node, preferred=name)
    return node
