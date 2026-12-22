"""Find closed drawing surfaces independently of the text detector.

Interior contours see what can hold a caption. Recover a convex outline only
when most of its boundary is present. A connector entering a hollow outline
can interrupt a small portion of it. Nested glyphs are never extra panels.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .labels import center, dimension, union


@dataclass
class Frame:
    box: tuple
    hull: np.ndarray
    shape: str
    solidity: float

    def mask(self, inset=0):
        x, y, u, v = self.box
        m = np.zeros((v - y, u - x), np.uint8)
        cv2.fillConvexPoly(m, self.hull - (x, y), 1)
        if inset:
            m = cv2.erode(
                m, np.ones((inset * 2 + 1, inset * 2 + 1), np.uint8), borderValue=0
            )
        return m

    def has(self, point, pad=0):
        return (
            cv2.pointPolygonTest(
                self.hull.astype(np.float32), tuple(map(float, point)), True
            )
            >= -pad
        )


def outlines(gray, threshold):
    mask = cv2.compare(gray, threshold, cv2.CMP_LT)
    contours, h = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if h is None or len(contours) > 36000:
        return
    for c, v in zip(contours, h[0]):
        if v[3] < 0:
            continue
        x, y, w, height = cv2.boundingRect(c)
        if (
            min(w, height) < 33
            or max(w, height) > 7.5 * min(w, height)
            or w * height > gray.size * 0.38
        ):
            continue
        hull = cv2.convexHull(c)
        size = cv2.contourArea(hull)
        if size < 1280:
            continue
        area = size / ((w - 1) * (height - 1))
        solidity = cv2.contourArea(c) / size
        if solidity < 0.84 or area < 0.435:
            continue
        kind = None
        if 0.735 < area < 0.835:
            unit = (hull.reshape(-1, 2) - [x, y]) * (
                2.0 / np.array([w - 1, height - 1])
            ) - 1.0
            deviation = np.abs(np.linalg.norm(unit, axis=1) - 1)
            if np.median(deviation) < 0.045 and np.max(deviation) < 0.13:
                kind = "oval"
        box = x, y, x + w, y + height
        if not kind:
            poly = cv2.approxPolyDP(hull, 0.026 * min(w, height) + 0.5, True)
            if len(poly) > 8 or cv2.contourArea(poly) < 0.93 * size:
                continue
            if area > 0.925:
                kind = "rectangle"
            elif 0.445 < area < 0.58 and len(poly) <= 5:
                kind = "pointed"
            elif 0.78 < area < 0.965 and len(poly) <= 7:
                kind = "other"
            else:
                continue
        yield Frame(box, hull, kind, solidity)


def find(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found = []
    # Two levels separate fine dark borders and pale inset dividers.
    # Use the lighter cut for pale objects on a textured ground as well.
    for level in (154, 214, 232):
        for f in outlines(gray, level):
            x, y = center(f.box)
            w, h = dimension(f.box)
            same = [
                b
                for b in found
                if abs(center(b.box)[0] - x) < 0.22 * w
                and abs(center(b.box)[1] - y) < 0.22 * h
            ]
            if any(
                b.has((x, y))
                and dimension(b.box)[0] >= w * 0.91
                and dimension(b.box)[1] >= h * 0.76
                for b in same
            ):
                continue
            found.append(f)
            if len(found) > 155:
                return []
    found.sort(key=lambda f: -cv2.contourArea(f.hull))
    kept = []
    for f in found:
        if any(b.has(center(f.box)) for b in kept):
            continue
        kept.append(f)
    return sorted(kept, key=lambda s: (s.box[1], s.box[0]))


def rectangle(box):
    x, y, u, v = box
    return Frame(
        box,
        np.array([[[x, y]], [[u - 1, y]], [[u - 1, v - 1]], [[x, v - 1]]], np.int32),
        "rectangle",
        1,
    )


def colored(rgb):
    """Solid tinted card interiors can span internal dividers or a grid."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, chrom, height = cv2.split(hsv)
    saturated = (chrom > 75) & (height > 113)
    hues = hue[saturated]
    if len(hues) < 5600:
        return []
    peak = int(np.argmax(np.bincount(hues)))
    active = cv2.absdiff(hue, peak)
    solid = (saturated & ((active < 8) | (active >= 173))).astype(np.uint8)
    base = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    grouped = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
    if count > 1100:
        return []
    boxes = []
    for x, y, w, h, area in stats.tolist()[1:]:
        if min(w, h) < 34 or max(w, h) > 620 or area < w * h * 0.84:
            continue
        if base[y : y + h, x : x + w].mean() < 0.48:
            continue
        boxes.append(rectangle((x, y, x + w, y + h)))
    return boxes


def captions(rgb, lines):
    """Locate repeated illustrations with independently read captions.

    A line ending at a picture and one touching its caption may have the
    same owner. Require an unambiguous local pair and consistent scale.
    """
    from . import blocks

    if not 3 <= len(lines) <= 36:
        return []
    heights = [dimension(v["box"])[1] for v in lines]
    typical = float(np.median(heights))
    if typical < 8:
        return []
    side = min(13, max(5, round(typical * 0.45)))
    mask = (blocks.paper_difference(rgb) > 60).astype(np.uint8)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    if count > 7000:
        return []
    regions = [
        (x, y, x + w, y + h)
        for x, y, w, h, size in stats.tolist()[1:]
        if h >= typical * 2.2
        and w > typical * 1.28
        and h <= typical * 17
        and w <= typical * 19
        and size / (w * h) > 0.25
    ]
    if not regions or len(regions) > 160:
        return []
    options = []
    for sign in (-1, 1):
        paired = {}
        for ln in lines:
            box = ln["box"]
            x, _ = center(box)
            w, h = dimension(box)
            if not 0.6 * typical < h < 1.75 * typical:
                continue
            valid = []
            for r in regions:
                a, b = dimension(r)
                dy = box[1] - r[3] if sign < 0 else r[1] - box[3]
                if not 0 <= dy <= h * 2.5 or abs(center(r)[0] - x) > min(
                    a * 0.35, w * 0.30
                ):
                    continue
                if max(w, a) > min(w, a) * 4.3:
                    continue
                valid.append(r)
            if len(valid) == 1:
                paired.setdefault(valid[0], []).append(box)
        if not len(paired) == len(lines) or any(len(v) != 1 for v in paired.values()):
            continue
        w, h = zip(*(dimension(r) for r in paired))
        if max(w) > 2.4 * min(w) or max(h) > 1.85 * min(h):
            continue
        frames = []
        for r, (b,) in paired.items():
            outline = cv2.convexHull(np.vstack([rectangle(k).hull for k in (r, b)]))
            frames.append(Frame(tuple(union([b, r])), outline, "illustration", 1))
        options.append(frames)
    return options[0] if len(options) == 1 else []
