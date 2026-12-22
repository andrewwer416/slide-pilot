"""Separate a family of colored arrows laid over dense artwork.

Local text can be lighter or darker than the picture. Require repeated
ink width, a flare, the requested color and a complete center on every
shaft. The direction at each end must distinguish one nearby caption.
"""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import local_print, ridges, sites, tinted_paths, vignettes
from .inventory import token
from .labels import box_dist, center, dimension


def narrow(m, pts, r):
    """Check the width profile of an arrow shorter than the long-line
    detector permits. Both flanks must narrow into a real shaft.
    """
    for i in range(len(pts)):
        q = pts[i]
        wings = pts[i - 1], pts[(i + 1) % len(pts)]
        span = dist(*wings)
        if not 1.7 * r < span < 3.7 * r:
            continue
        inward = np.mean(wings, axis=0) - q
        reach = float(np.linalg.norm(inward))
        if not 1.29 * r < reach < 3.6 * r:
            continue
        axis = inward / reach
        if abs((wings[0] - wings[1]) @ axis) > 0.53 * r:
            continue
        body, t = ridges.slices(m, q, axis, (0, round(9 * r)), round(2.3 * r))
        gap, width, mid = ridges.boundaries(body)
        cut = np.flatnonzero((gap > 1) | (width == 0))
        length = int(cut[0]) if len(cut) else len(t)
        neck = round(reach)
        if not reach + 1.54 * r < length < 7 * r:
            continue
        shaft = width[neck + round(0.6 * r) : length - 2]
        if len(shaft) < 6 or not 0.64 * r <= np.median(shaft) <= 1.3 * r:
            continue
        if np.max(abs(mid[neck + 2 : length - 2])) > 0.51 * r:
            continue
        if (
            np.max(width[neck - 2 : neck + 2]) < r * 1.8
            or np.mean(width[:3]) >= r * 0.88
        ):
            continue
        if np.median(width[neck // 2 : neck - 1]) < r * 1.34:
            continue
        p = q + axis * (length - 2)
        return p, q, r, max(width[:length]) / r


def short_arrows(m, r):
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 4400:
        return
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 1.6 * r or not 2.5 * r < max(w, h) < 7.4 * r:
            continue
        if not 2.5 * r * r < cv2.contourArea(c) < 10 * r * r:
            continue
        p = (
            cv2.approxPolyDP(c, cv2.arcLength(c, True) * 0.033, True)
            .reshape(-1, 2)
            .astype(float)
        )
        if not 5 <= len(p) <= 9:
            continue
        measure = narrow(m, p, r)
        if measure:
            yield measure


def painted(rgb, color):
    """Use an inclusive edge band for antialiasing. Confirm the actual
    center with the requested narrower band in measurements()."""
    low, high = tinted_paths.BANDS[color]
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    good = (
        (hue >= low - 2) & (hue <= high + 2)
        if low < high
        else ((hue >= low - 2) | (hue <= high + 2))
    )
    return (good & (sat > 55) & (val >= 170)).astype(np.uint8)


def flare(f, w):
    confidence = ridges.headscore(f, w)
    if confidence or len(f) < 25:
        return confidence
    # JPEG quantization can clip a single fine sample from a blunt tip.
    # Require a monotonic rise followed by a much wider shoulder.
    if f[0] > 0.92 * w or np.any(np.diff(f[:6].astype(float)) < 0) or f[5] < 1.52 * w:
        return 0
    if max(f[: round(w * 3)]) < 2.55 * w:
        return 0
    return ridges.headscore(np.r_[f[0], f], w)


def measurements(rgb, color):
    m = painted(rgb, color)
    if not 0.002 < m.mean() < 0.18:
        return []
    long = []
    for p, q, w, _, _, f in ridges.strokes(m, 380):
        if w < 3:
            continue
        a, b = (flare(s, w) for s in (f, f[::-1]))
        if not max(a, b):
            continue
        if a > b:
            p, q = q, p
        long.append((p, q, w, max(a, b)))
    if not 5 <= len(long) <= 108:
        return []
    r = median(v[2] for v in long)
    if max(dist(p, q) for p, q, w, head in long) < 20 * r:
        return []
    strict = cv2.dilate(tinted_paths.painted(rgb, color), np.ones((3, 3), np.uint8))
    observed = []
    tested = []
    for p, q, w, head in long + list(short_arrows(m, r)):
        if not 0.72 * r <= w <= 1.32 * r:
            continue
        if any(max(dist(p, a), dist(q, b)) < 1.8 * r for a, b in tested):
            continue
        tested.append((p, q))
        line = np.rint(np.linspace(p, q, round(dist(p, q)) + 1)).astype(int)
        if np.min(line) < 0 or np.any(line >= rgb.shape[1::-1]):
            continue
        if strict[line[:, 1], line[:, 0]].mean() < 0.89:
            continue
        if (
            ridges.separated(m, p, q, w, dyed=True) is not None
            or ridges.separated(m, q, p, w) is not None
        ):
            continue
        observed.append((p, q, w, float(head)))
    return observed


def candidates(tags, p, unit, gap):
    """Estimate contact scale from the actual caption separation. Penalize
    labels behind the local terminal more heavily than labels to its side.
    """
    options = []
    for i, t in enumerate(tags):
        b = t["box"]
        delta = center(b) - p
        forward = delta @ unit
        base = box_dist(b, p)
        if base > gap * 1.16:
            continue
        offset = min(box_dist(b, p + unit * d * gap) for d in np.linspace(0, 0.76, 8))
        score = (0.68 * base + 0.50 * offset + 0.62 * max(0, -forward)) / gap
        options.append((float(score), i))
    return sorted(options)


def owner(options):
    if not options or options[0][0] > 0.81:
        return
    if len(options) > 1 and options[1][0] - options[0][0] < 0.10:
        return
    return options[0][1]


def assign(tags, paths):
    if not 5 <= len(tags) <= 60:
        return []
    points = [center(t["box"]) for t in tags]
    gap = median(
        min(dist(p, q) for j, q in enumerate(points) if i != j)
        for i, p in enumerate(points)
    )
    h = median(dimension(t["box"])[1] for t in tags)
    if not 3 * h < gap < min(23 * h, 264):
        return []
    rows = []
    for p, q, r, head in paths:
        axis = (p - q) / dist(p, q)
        i = owner(candidates(tags, p, axis, gap))
        j = owner(candidates(tags, q, -axis, gap))
        if i is None or j is None or i == j:
            continue
        xy = np.rint([p, q]).astype(int).tolist()
        row = vignettes.witness(i, j, xy, tags, "overlaid arrows", head)
        row.update(support=["requested color", "direction to caption", "arrowhead"])
        rows.append(row)
    return rows


def resolve(rgb, color, lines, loose, subjects):
    terms = {token(t) for t in subjects if token(t)}
    if not 6 <= len(terms) == len(subjects) <= 36:
        return
    paths = measurements(rgb, color)
    if not max(5, len(terms) * 0.46) <= len(paths) <= 4 * len(terms):
        return
    hs = sorted(
        dimension(v["box"])[1]
        for v in lines
        if v.get("text") and dimension(v["box"])[1] >= 8
    )
    if len(hs) < 4:
        return
    h = int(median(hs[: max(3, len(hs) // 3)]))
    if not 9 <= h <= 34:
        return
    tags = local_print.read(rgb, lines, loose, subjects, h)
    if len({token(v["text"]) for v in tags} & terms) < 0.71 * len(terms):
        return
    for t in tags:
        t["surface"] = list(t["box"])
    rows = assign(tags, paths)
    if len(rows) < 0.78 * len(paths):
        return
    touched = {r[k] for r in rows for k in ("a", "b")}
    if len(touched) < 0.49 * len(terms):
        return
    return sites.finalize(
        tags,
        rows,
        True,
        subjects,
        dict(
            convention="overlaid arrows",
            color=color,
            tested=len(paths),
            letter_height=h,
            zoom=len(tags),
        ),
        len(rows) < len(paths),
    )
