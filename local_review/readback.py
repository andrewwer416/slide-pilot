"""Read short bare captions inside the detected strip to exclude connector tips."""

import re

import cv2
import numpy as np
from PIL import Image

from layout_review.captions import verifier
from photo_review.review import engine
from slide_core import normalized_phrase as norm


def alternate(old, new, previous):
    """Allow word separation or independent confirmation of an existing alternative."""
    a, b = norm(old), norm(new)
    left, right = a.replace(" ", ""), b.replace(" ", "")
    if not a or not b or a == b:
        return False
    if left == right:
        return b.count(" ") > a.count(" ")
    if b not in previous:
        return False
    if b.startswith(a + " ") and len(b) == len(a) + 2 and b[-1].isalpha():
        return True
    # Only a letter embedded in an alphabetic word can be a misread zero.
    # Preserve digit sequences and require independently observed spacing.
    return "0" in left and re.sub("(?<=[a-z])0(?=[a-z])", "o", left) == right


def crops(image, n):
    x, y, r, b = np.rint(np.array(n["strip"]) * (image.size * 2)).astype(int)
    h = b - y
    if not 8 <= h <= 70 or not 1.5 * h < r - x < 15 * h:
        return []
    pixels = np.asarray(image.crop((x, y, r, b)))
    diff = abs(pixels - np.median(pixels, axis=(0, 1))).max(2)
    fg = np.percentile(diff, 97)
    if fg < 25:
        return []
    raw = 255 - np.clip(diff * 255 / fg, 0, 255).astype("uint8")
    gray = cv2.resize(raw, (round(36 * (r - x) / h), 36), interpolation=cv2.INTER_CUBIC)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return [np.pad(t, 8, constant_values=255) for t in (gray, binary)]


def read(image, n):
    old = n.get("preferred", "")
    if (
        not n.get("bare")
        or n.get("label")
        or not n.get("strip")
        or not 4 <= len(old) <= 28
    ):
        return n
    previous = {norm(a["text"]) for a in n.get("readings", [])}
    if not (
        any(alternate(old, v, previous) for v in previous)
        or re.search("[a-z][A-Z]", old)
    ):
        return n
    patches = crops(image, n)
    if not patches:
        return n
    readings = engine().text_rec(
        [cv2.cvtColor(t, cv2.COLOR_GRAY2BGR) for t in patches]
    )[0]
    if len(readings) != 2 or min(c for _, c in readings) < 0.88:
        return n
    api = verifier()
    if api is None:
        return n
    from tesserocr import PSM

    verified = []
    with api:
        for t in patches:
            with Image.fromarray(t) as img:
                api.SetPageSegMode(PSM.SINGLE_LINE)
                api.SetImage(img)
                text = " ".join(api.GetUTF8Text().split())
                if api.MeanTextConf() < 82:
                    return n
                verified.append(text.strip("“”’‘~—-+ "))
    answer = verified[0]
    if norm(verified[1]) != norm(answer) or not alternate(old, answer, previous):
        return n
    guesses = [norm(t) for t, _ in readings]
    if norm(answer) not in guesses or any(
        v.replace(" ", "") != norm(answer).replace(" ", "") for v in guesses
    ):
        return n
    return dict(n, preferred=answer)
