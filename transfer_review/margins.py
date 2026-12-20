"""Look for missed caption lines next to the four edges of an illustration."""

import cv2
import numpy as np
from PIL import Image

from layout_review.captions import verifier
from photo_review.review import engine
from slide_core import normalized_phrase as norm


def bands(box, h):
    a, t, r, b = box
    x, y = (a + r) / 2, (t + b) / 2
    w = r - a
    pad = max(2, h * 0.16)
    yield [x - 0.68 * w, t - 2.3 * h, x + 0.68 * w, t - pad], 0
    yield [x - 0.68 * w, b + pad, x + 0.68 * w, b + 2.3 * h], 0
    yield [a - 1.5 * w, y - 1.1 * h, a - pad, y + 1.1 * h], -1
    yield [r + pad, y - 1.1 * h, r + 1.5 * w, y + 1.1 * h], 1


def lines(raw, frame, h):
    """Find compact, centered glyph runs, allowing the side to vary per picture."""
    height, width = raw.shape[:2]
    for rect, side in bands(frame, h):
        x, y, r, b = np.rint(rect).astype(int).clip(0, [width, height, width, height])
        if b - y < 0.65 * h or r - x < 1.2 * h:
            continue
        patch = raw[y:b, x:r]
        diff = np.max(abs(patch - np.median(patch, axis=(0, 1))), axis=2)
        strongest = np.percentile(diff, 98.7)
        if strongest < 32:
            continue
        mask = (diff > max(26, 0.42 * strongest)).astype(np.uint8)
        stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
        joined = np.zeros_like(mask)
        for a, t, w, height_px, pixels in stats:
            if (
                0.17 * h <= height_px <= 1.28 * h
                and w < h * 2.6
                and pixels >= max(3, 0.018 * h * h)
            ):
                joined[t : t + height_px, a : a + w] = 1
        u = np.flatnonzero(joined.any(0))
        if len(u) < 4:
            continue
        for run in np.split(u, np.flatnonzero(np.diff(u) > 0.7 * h) + 1):
            a, c = int(run.min()), int(run.max() + 1)
            yy = np.flatnonzero(joined[:, a:c].any(1))
            t, v = int(yy.min()), int(yy.max() + 1)
            if not (
                0.41 * h < v - t < 1.17 * h
                and 1.28 * h < c - a < min(12 * h, (frame[2] - frame[0]) * 1.4)
            ):
                continue
            if side:
                gap = (r - x - c) if side < 0 else a
                if gap > 1.7 * h or abs(t + v + 2 * y - frame[1] - frame[3]) > 0.95 * h:
                    continue
            elif abs(a + c + 2 * x - frame[0] - frame[2]) > h:
                continue
            if min(a, t, r - x - c, b - y - v) < 1:
                continue
            if not 0.09 < mask[t:v, a:c].mean() < 0.69:
                continue
            m = max(2, round(h * 0.22))
            yield (
                x + max(a - m, 0),
                y + max(0, t - m),
                x + min(r - x, c + m),
                y + min(b - y, v + m),
            )


def recognize(image, box):
    """Verify both the source colors and a background-normalized magnification."""
    a, t, c, b = map(int, box)
    rgb = np.asarray(image)[t:b, a:c]
    fg = abs(rgb - np.median(rgb, axis=(0, 1))).max(2)
    dark = 255 - np.clip(fg * 255 / max(1, np.percentile(fg, 95)), 0, 255).astype(
        "uint8"
    )
    width = round(42 * (c - a) / (b - t))
    if not 46 <= width <= 600:
        return
    gray = cv2.resize(dark, (width, 42), interpolation=cv2.INTER_CUBIC)
    light = cv2.cvtColor(np.pad(gray, 8, constant_values=255), cv2.COLOR_GRAY2BGR)
    orig = cv2.resize(rgb[:, :, ::-1], (width, 42), interpolation=cv2.INTER_CUBIC)
    results = engine().text_rec([orig, light])[0]
    if len(results) != 2 or min(q for _, q in results) < 0.89:
        return
    text = " ".join(results[1][0].split())
    if (
        not 3 <= len(text) <= 36
        or norm(text) != norm(results[0][0])
        or not any(c.isalpha() for c in text)
    ):
        return
    api = verifier()
    if api is None:
        return
    from tesserocr import PSM

    with api, Image.fromarray(light[:, :, 0]) as patch:
        api.SetPageSegMode(PSM.SINGLE_LINE)
        api.SetImage(patch)
        if norm(api.GetUTF8Text()) != norm(text) or api.MeanTextConf() < 77:
            return
    return dict(
        strip=(np.asarray(box) / (image.size * 2)).tolist(),
        preferred=text,
        readings=[dict(text=text, rapid_views=2, tesseract=True)],
    )


def find(image, nodes, obstacles):
    if image.mode != "RGB" or not 3 <= len(nodes) <= 96:
        return nodes
    frames = []
    peers = []
    boxes = np.array([n["box"] for n in nodes]) * (image.size * 2)
    for i, n in enumerate(nodes):
        if n.get("bare") or n.get("nested_in") or n["id"] in obstacles:
            continue
        a, t, r, b = boxes[i]
        w, h = r - a, b - t
        if not 22 <= min(w, h) <= 0.32 * max(image.size) or w >= 0.41 * image.width:
            continue
        if not n.get("label") and not n.get("preferred"):
            frames.append((i, w, h))
        elif n.get("readings") and n.get("strip") and n.get("preferred"):
            x, y, c, v = np.array(n["strip"]) * (image.size * 2)
            if max(x - r, a - c, y - b, t - v) >= -1 and 6 <= v - y < 0.55 * h:
                peers.append((w, h, v - y))
    if len(peers) < 2:
        return nodes
    seen = []
    out = list(nodes)
    raw = np.asarray(image)
    for i, w, h in frames:
        heights = [
            v for a, b, v in peers if 0.82 < w / a < 1.21 and 0.82 < h / b < 1.21
        ]
        if len(heights) < 2:
            continue
        choices = []
        for box in lines(raw, boxes[i], np.median(heights)):
            a, t, r, b = box
            if any(
                j != i and min(r, q) > max(a, x) and min(v, b) > max(y, t)
                for j, (x, y, q, v) in enumerate(boxes)
            ):
                continue
            choices.append(box)
        if len(choices) == 1:
            seen.append((i, choices[0]))
    if len(seen) > 10:
        return nodes
    for i, box in seen:
        a, t, r, b = box
        if any(
            i != j and min(r, q) > max(a, x) and min(b, s) > max(t, y)
            for j, (x, y, q, s) in seen
        ):
            continue
        fields = recognize(image, box)
        if fields:
            out[i] = dict(nodes[i], **fields)
    return out
