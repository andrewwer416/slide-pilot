"""Reread uncertain short labels in a local background-relative color space."""

import re
from difflib import SequenceMatcher

import cv2
import numpy as np

from layout_review.captions import verifier
from photo_review.review import engine
from slide_core import normalized_phrase as norm


def _compact(text):
    return norm(text).replace(" ", "")


def _views(image, node):
    """Reopen a tight horizontal detector crop by a fraction of a glyph."""
    left, top, right, bottom = np.rint(
        np.array(node["strip"]) * np.array(image.size * 2)
    ).astype(int)
    height = bottom - top
    if not 5 <= height <= 80 or not 1.5 * height < right - left <= 14 * height:
        return []
    quad = node.get("quad")
    if quad and abs(quad[0][1] - quad[1][1]) * image.height > 0.28 * height:
        return []
    margin = round(0.56 * height)
    box = (max(0, left - margin), top, min(image.width, right + margin), bottom)
    with image.crop(box) as patch:
        rgb = np.asarray(patch).astype(float)
    delta = abs(rgb - np.median(rgb, axis=(0, 1))).max(axis=2)
    fg = np.percentile(delta, 96)
    if fg < 8:
        return []
    # This preserves light-on-light lettering when luminance contrast is small.
    gray = (255 - (255 * delta / fg).clip(0, 255)).astype("uint8")
    gray = cv2.resize(
        gray, (round(40 * gray.shape[1] / height), 40), interpolation=cv2.INTER_CUBIC
    )
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    clipped = np.clip((gray.astype(float) - 60) * 1.8, 0, 255).astype("uint8")
    return [cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) for a in (gray, binary, clipped)]


def _candidate(node):
    old = node.get("preferred", "")
    if not node.get("strip") or not 3 <= len(old) <= 32:
        return False
    options = node.get("readings", [])
    if node.get("label"):
        return any(r["tesseract"] and norm(r["text"]) != norm(old) for r in options)
    if any(norm(r["text"]) != norm(old) and r["rapid_views"] >= 2 for r in options):
        return True
    if any(
        r["tesseract"] and r["rapid_views"] and norm(r["text"]) == norm(old)
        for r in options
    ):
        return False
    return " " not in old or not old[-1].isalnum()


def _isolated(crop, suffix):
    """Demand a visible gap and independent recognition of the last glyph."""
    gray = crop[:, :, 0]
    ink = gray.min(axis=0) < 130
    gaps = np.flatnonzero(np.diff(np.r_[False, ~ink, False])).reshape(-1, 2)
    candidates = [
        stop
        for start, stop in gaps
        if start > 0 and stop < len(ink) and stop - start >= 9
    ]
    if not candidates:
        return False
    tail = gray[:, candidates[-1] - 1 :]
    if tail.shape[1] > 68 or ink[-1] or len(suffix) != 1:
        return False
    api = verifier()
    if api is None:
        return False
    from PIL import Image
    from tesserocr import PSM

    with api, Image.fromarray(np.pad(tail, 8, constant_values=255)) as patch:
        api.SetPageSegMode(PSM.SINGLE_CHAR)
        api.SetImage(patch)
        return api.GetUTF8Text().strip() == suffix and api.MeanTextConf() >= 85


def _choose(node, reads, crop):
    if len(reads) != 3 or min(c for _, c in reads) < 0.90:
        return None
    guesses = {" ".join(t.split()) for t, _ in reads}
    if len(guesses) != 1:
        return None
    text = guesses.pop()
    old = node["preferred"]
    before, after = norm(old), norm(text)
    if not after or before == after or len(text) > 36:
        return None
    options = node.get("readings", [])
    rapid = sum(
        r["rapid_views"] for r in options if _compact(r["text"]) == _compact(text)
    )
    tess = any(r["tesseract"] and norm(r["text"]) == after for r in options)
    if node.get("label"):
        if (
            not tess
            or rapid < 2
            or re.findall(r"\d+", before) != re.findall(r"\d+", after)
        ):
            return None
        if SequenceMatcher(None, before, after).ratio() < 0.8:
            return None
        return text
    if (
        _compact(old) == _compact(text)
        and rapid >= 2
        and len(after.split()) > len(before.split())
    ):
        if (
            tess
            or any(norm(r["text"]) == after for r in options)
            or _isolated(crop, text.split()[-1])
        ):
            return text
    # A clipped identifier may have an isolated glyph outside the detector.
    # Require both engines to see it, with a gap on each side of the glyph.
    if (
        len(before) >= 3
        and after.startswith(before + " ")
        and len(after) == len(before) + 2
        and all(norm(r["text"]) == before for r in options)
        and options
        and _isolated(crop, text.split()[-1])
    ):
        return text


def refine(image, nodes):
    """Keep original measured labels and options. Only revise a provisional choice."""
    out = list(nodes)
    indexes = []
    views = []
    for i, node in enumerate(out):
        if len(indexes) >= 24:
            break
        if _candidate(node):
            samples = _views(image, node)
            if samples:
                views.extend(samples)
                indexes.append(i)
    if views:
        results, _ = engine().text_rec(views)
        for j, i in enumerate(indexes):
            text = _choose(out[i], results[3 * j : 3 * j + 3], views[3 * j])
            if text:
                out[i] = dict(out[i], preferred=text)
    return out
