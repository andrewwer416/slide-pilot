"""Attach a physical illustration to nearby labels only where the page
independently supports a repeated caption convention."""

import cv2
import numpy as np

from match_reader.labels import area, center, cover, dimension, union

from . import printmap


def discs(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    candidates = []
    for shade in [64, 140, 211]:
        plane = (gray < shade).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        m = cv2.morphologyEx(plane, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 6000:
            continue
        for c in contours:
            x_left, t, a, b = cv2.boundingRect(c)
            if (
                min(a, b) < 47
                or max(a, b) > 0.46 * max(h, w)
                or not 0.71 < a / b < 1.45
            ):
                continue
            hull = cv2.convexHull(c)
            if cv2.contourArea(c) < 0.32 * a * b:
                continue
            if not 0.70 < cv2.contourArea(hull) / (a * b) < 0.832:
                continue
            unit = 2 * (hull[:, 0] - [x_left, t]) / np.array([a - 1, b - 1]) - 1
            residual = np.abs(np.linalg.norm(unit, axis=1) - 1)
            if np.median(residual) > 0.067 or np.max(residual) > 0.147:
                continue
            box = [x_left, t, x_left + a, t + b]
            if not any(printmap.iou(box, p) > 0.65 for p in candidates):
                candidates.append(box)
            if len(candidates) > 71:
                return []
    return candidates


def complete_captions(rgb, sites, shapes, question):
    if len(sites) < 3:
        return
    count = len(sites)
    # A portrait and the label may form a single compound terminal. The
    # graphic must repeat, have a separate title, and use the same side.
    if sum(s["kind"] == "oval" for s in sites) > 0.17 * count:
        return
    candidates = [
        s["box"]
        for s in shapes
        if min(dimension(s["box"])) >= 61 and s["kind"] in ("oval", "panel")
    ]
    for p in discs(rgb):
        if not any(printmap.iou(b, p) > 0.72 for b in candidates):
            candidates.append(p)
    labels = [s["box"] for s in sites]
    candidates = [
        p
        for p in candidates
        if not any(area(cover(q, p)) > 0.24 * area(q) for q in labels)
    ]
    if len(candidates) < 0.70 * count:
        return

    def pick(side):
        matches = {}
        for i, site in enumerate(sites):
            a = site["box"]
            x, y = center(a)
            w, h = dimension(a)
            options = []
            for j, p in enumerate(candidates):
                v, u = dimension(p)
                if not 1.24 * h <= u < 12 * h or v < 0.30 * w:
                    continue
                separation = a[1] - p[3] if side == 1 else p[1] - a[3]
                if not (-0.10 * h < separation < min(h * 2.75, u * 0.58)):
                    continue
                dx = (center(p)[0] - x) / v
                if abs(dx) > 0.46:
                    continue
                value = abs(dx) + abs(separation) / u
                options.append((value, j, dx, separation / u))
            if options:
                value, j, dx, dy = min(options)
                if value < 0.74:
                    matches[i] = (j, dx, dy)
        keys = [v[0] for v in matches.values()]
        if len(keys) < max(3, count * 0.80) or len(set(keys)) != len(keys):
            return {}
        if np.ptp([v[2] for v in matches.values()]) > 0.37:
            return {}
        if np.ptp([v[1] for v in matches.values()]) > 0.43:
            return {}
        sizes = np.array([dimension(candidates[j]) for j in keys])
        if np.any(np.ptp(sizes, axis=0) > 0.79 * np.median(sizes, axis=0)):
            return {}
        return {i: candidates[v[0]] for i, v in matches.items()}

    above = pick(1)
    under = pick(-1)
    if above and under:
        return
    obtained = above or under
    if obtained and len(obtained) < count:
        repeated_tiles(rgb, sites, obtained)
    for i, box in obtained.items():
        a = sites[i]
        a["picture"] = box
        a["caption"] = a["box"]
        if a["kind"] == "panel" or "parent" in question.lower():
            a["box"] = list(union([box, a["box"]]))
        else:
            a["box"] = box
        a["kind"] = "captioned"


def repeated_tiles(rgb, sites, known):
    """Look for a pixel copy where an outline merged into the background.
    Use the layout to choose a search area, never to supply a missing site."""
    if len(known) < 3:
        return
    sizes = np.array([dimension(b) for b in known.values()])
    w, h = np.median(sizes, axis=0)
    if np.any(np.ptp(sizes, axis=0) > 0.12 * np.array([w, h])):
        return
    displacement = np.array(
        [np.subtract(center(b), center(sites[i]["box"])) for i, b in known.items()]
    )
    if np.any(np.ptp(displacement, axis=0) > 0.16 * np.array([w, h])):
        return
    dx, dy = np.median(displacement, axis=0)
    copies = []
    for i, b in list(known.items())[:4]:
        x, y, r, t = b
        ref = rgb[y:t, x:r]
        if np.std(ref, axis=(0, 1)).max() < 32:
            continue
        copies.append(ref)
    if not copies:
        return
    for i, z in enumerate(sites):
        if i in known:
            continue
        x, y = center(z["box"])
        x_left, t = max(0, round(x + dx - 0.67 * w)), max(0, round(y + dy - 0.67 * h))
        patch = rgb[t : round(y + dy + 0.67 * h), x_left : round(x + dx + 0.67 * w)]
        scores = []
        for ref in copies:
            a, b = ref.shape[:2]
            if a > patch.shape[0] or b > patch.shape[1]:
                continue
            m = cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)
            _, sim, _, (u, v) = cv2.minMaxLoc(m)
            if sim < 0.79:
                continue
            match = [u + x_left, v + t, u + x_left + b, v + t + a]
            if any(printmap.iou(other, match) > 0.12 for other in known.values()):
                continue
            scores.append((sim, match))
        if (
            len(scores) >= 2
            and min(printmap.iou(match, scores[0][1]) for sim, match in scores) > 0.86
        ):
            known[i] = max(scores)[1]


def fragments(rgb, sites):
    """A mark with a contrary overprint may have lost its contour.
    Compare its remaining fill to other marks on this same slide."""
    examples = [s["box"] for s in sites if s["kind"] == "oval"]
    words = [s for s in sites if s["kind"] == "word"]
    if len(examples) < 3 or not 1 <= len(words) <= 12:
        return
    tones = []
    for x, y, r, b in examples:
        dx, dy = round((r - x) * 0.2), round((b - y) * 0.2)
        patch = rgb[y + dy : b - dy, x + dx : r - dx]
        if not patch.size:
            return
        tones.append(np.median(patch.reshape(-1, 3), axis=0))
    color = np.median(tones, axis=0)
    if np.ptp(color) < 27 or np.ptp(tones, axis=0).max() > 26:
        return
    mask = cv2.inRange(
        rgb,
        np.clip(color - 23, 0, 255).astype("uint8"),
        np.clip(color + 23, 0, 255).astype("uint8"),
    )
    if np.mean(mask > 0) > 0.33:
        return
    cap = min(min(dimension(b)) for b in examples)
    shapes = []
    field = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    )
    cs, _ = cv2.findContours(field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cs) > 2800:
        return
    for c in cs:
        x_left, t, w, h = cv2.boundingRect(c)
        if not 20 < min(w, h) <= max(w, h) < cap * 0.95 or not 0.76 < w / h < 1.30:
            continue
        if not 0.53 < cv2.contourArea(cv2.convexHull(c)) / (w * h) < 0.91:
            continue
        if np.mean(mask[t : t + h, x_left : x_left + w] > 0) < 0.36:
            continue
        box = [
            max(0, x_left - 3),
            max(0, t - 3),
            min(x_left + w + 3, rgb.shape[1] - 1),
            min(t + h + 3, len(rgb) - 1),
        ]
        if any(printmap.iou(b, box) > 0.12 for b in examples):
            continue
        shapes.append(box)
    proposals = []
    for s in words:
        q = s["box"]
        w, h = dimension(q)
        options = [
            box
            for box in shapes
            if abs(center(box)[0] - center(q)[0]) < 0.28 * w
            and -0.13 * h < max(box[1] - q[3], q[1] - box[3]) < 1.05 * h
        ]
        if len(options) == 1:
            proposals.append((s, options[0]))
    if len(proposals) < 2 or len({tuple(box) for s, box in proposals}) < len(proposals):
        return
    for site, box in proposals:
        site.update(kind="oval", box=box)
