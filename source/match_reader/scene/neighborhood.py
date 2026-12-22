"""Run small, local measurements when an unnamed mark has no OCR reading."""

from math import dist

import cv2
import numpy as np

from match_reader import frames, landmarks
from match_reader.labels import box_dist, center, contains, dimension

from . import assign, printmap, snap


def independent(rgb, marked, shapes, group, wanted):
    """An isolated character next to a marker may be absent from the
    line detector. Re-read its own pixels. Verify size and an open margin."""
    blind = set(group["ids"]) - {r["source"]["frame"] for r in marked}
    if len(blind) > 36:
        return
    known = {assign.clean(r["label"]) for r in marked}
    letters = {assign.clean(v): v for v in wanted if len(assign.clean(v)) == 1}
    items = []
    for idx in sorted(blind):
        shape = shapes[idx]
        if shape["kind"] != "oval":
            continue
        box = shape["box"]
        side = min(dimension(box))
        x, y = map(round, center(box))
        reach = round(2.28 * side)
        x_left, t = max(0, x - reach), max(0, y - reach)
        tile = rgb[t : y + reach, x_left : x + reach]
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        level = float(np.median(gray))
        if level < 174:
            continue
        count, idxmap, st, _ = cv2.connectedComponentsWithStats(
            (gray < level - 64).astype(np.uint8), 8
        )
        if count > 500:
            continue
        candidates = []
        for u, v, w, h, total in st.tolist()[1:]:
            if not (
                0.25 * side < h < 1.15 * side
                and 0.074 * side < w < 0.9 * side
                and total > 6
            ):
                continue
            b = [x_left + u, t + v, x_left + u + w, t + v + h]
            if box_dist(b, (x, y)) < 0.42 * side:
                continue
            d = dist(center(b), (x, y)) / side
            if d > 1.9:
                continue
            candidates.append((d, idx, b))
        if not candidates:
            continue
        candidates.sort()
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.26:
            continue
        items.append(candidates[0])
    if not items:
        return
    readings = landmarks.glyph_readings(rgb, [b for _, _, b in items])
    for (_, idx, b), sample in zip(items, readings):
        val = landmarks.choice(sample, letters)
        competing = {assign.clean(k) for k, q in sample if q and min(q) > 0.73}
        if (
            not val
            and set(letters).issubset(set("0123456789"))
            and competing <= set("1li")
            and "1" in letters
        ):
            # Distinguish a thin one from l / I with a second reader.
            votes = [printmap.read(rgb, [b], pad, pad)[0] for pad in (0.18, 0.35)]
            if all(k == "1" and conf and min(conf) > 0.97 for k, conf in votes) and any(
                k == "1" for k, q in sample
            ):
                val = "1"
                competing = {val}
        if not val or val in known or competing - {val}:
            continue
        known.add(val)
        s = shapes[idx]
        yield dict(
            role="subject",
            label=letters[val],
            box=s["box"],
            kind="oval",
            source=dict(frame=idx, box=b, rank=1.05, label=letters[val]),
        )


def disputed(rgb, items, words):
    """Require an independent reading of a single disputed character
    from a cleanly segmented line. Never use nearest spelling alone."""
    seen = set()
    for v in items:
        key = v["norm"]
        if not 6 <= len(key) <= 32 or key in words or v["score"] < 0.89:
            continue
        targets = [
            w
            for w in words
            if len(w) == len(key) and sum(x != y for x, y in zip(w, key)) == 1
        ]
        if len(targets) != 1:
            continue
        target = targets[0]
        pos = next(i for i, (a, b) in enumerate(zip(key, target)) if a != b)
        left, top, r, b = v["box"]
        h = b - top
        if not 12 <= h <= 100 or (left, top) in seen:
            continue
        if len(seen) > 14:
            return
        seen.add((left, top))
        patch = cv2.cvtColor(rgb[top:b, left:r], cv2.COLOR_RGB2GRAY)
        if np.median(patch) < 164:
            continue
        level, _ = cv2.threshold(patch, 0, 255, cv2.THRESH_OTSU)
        group = []
        for cut in (level, 136, 110, 155):
            _, _, stats, _ = cv2.connectedComponentsWithStats(
                (patch < cut).astype("uint8"), 8
            )
            boxes = sorted(
                [x + left, y + top, x + left + w, y + top + d]
                for x, y, w, d, total in stats[1:].tolist()
                if d > h * 0.4 and total > 6
            )
            if len(boxes) != len(key):
                # The OCR grouped several words. A later ligature may
                # change the total count. Trust only an isolated first
                # word ending at a measurable inter-word gap.
                words_in_line = v["text"].split()
                if len(words_in_line) < 2:
                    continue
                n = len(assign.clean(words_in_line[0]))
                if not pos < n < len(boxes):
                    continue
                gap = boxes[n][0] - boxes[n - 1][2]
                if gap < 0.25 * h or any(
                    z[0] - a[2] > 0.64 * gap for a, z in zip(boxes[:n], boxes[1:n])
                ):
                    continue
                boxes = boxes[:n]
            if any(a[2] > z[0] + 1 for a, z in zip(boxes, boxes[1:])):
                continue
            if boxes[pos] not in group:
                group.append(boxes[pos])
        if not group:
            continue
        desired = target[pos]
        for rect, sample in zip(group, landmarks.glyph_readings(rgb, group)):
            good = [min(q) for word, q in sample if q and assign.clean(word) == desired]
            if len(good) < 3 or max(good) < 0.92 or sum(good) < 2.56:
                continue
            if any(
                q and min(q) > 0.68 and assign.clean(word) != desired
                for word, q in sample
            ):
                continue
            yield dict(
                v,
                norm=target,
                recheck=rect,
                per_letter=pos,
                score=min(v["score"], 0.94),
            )
            break


def confirm(rgb, items, words, repeats=False):
    """Focus on a word edge if a long literal reading almost matches
    the overview. Require a new complete spelling in a new aperture."""
    claimed = {v["norm"] for v in items if v["norm"] in words}
    candidates = [k for k in words if (k not in claimed or repeats) and len(k) >= 4]
    if not candidates:
        return
    todo = []
    for v in items:
        key = v["norm"]
        if key in claimed or len(key) < 3:
            continue
        for target in candidates:
            clipped = target.startswith(key) and 0 < len(target) - len(key) <= 2
            miss = (
                len(key) >= 6
                and len(key) == len(target)
                and sum(a != b for a, b in zip(key, target)) == 1
            )
            if not (clipped or miss):
                continue
            x, y, r, b = v["box"]
            h = b - y
            for up, down, right in (
                (0.12, -0.09, 0.18),
                (0.2, 0.1, 0.35),
                (0.20, -0.2, 0.0),
                (0.4, 0.25, 0.54),
                (0.45, 0.09, 1.0),
            ):
                box = [
                    max(0, x - round(0.19 * h)),
                    max(0, y - round(up * h)),
                    min(rgb.shape[1], r + round(right * h)),
                    min(rgb.shape[0], b + round(down * h)),
                ]
                todo.append((target, v, box))
                if len(todo) > 65:
                    return
    if not todo:
        return
    new = printmap.read(rgb, [z for k, v, z in todo], 0.0, 0.0)
    saved = set()
    for (target, v, box), (txt, confidence) in zip(todo, new):
        if not confidence or min(confidence) < 0.42 or np.mean(confidence) < 0.89:
            continue
        if assign.clean(txt) != target or (target, tuple(v["box"])) in saved:
            continue
        saved.add((target, tuple(v["box"])))
        yield dict(
            text=txt,
            norm=target,
            box=v["box"],
            score=round(float(np.mean(confidence)), 3),
            parts=v["parts"],
            recheck=box,
        )


def cards(rgb, placed):
    """Measure independently colored regions even when an attached shaft
    or a rounded end disturbed their first contour."""
    if len(placed) > 64:
        return
    for s in placed:
        if s["kind"] != "word" or len(assign.clean(s["label"])) < 2:
            continue
        x, y, r, b = s["box"]
        h = b - y
        if h < 7 or h > 124:
            continue
        left = max(0, x - round(5.7 * h))
        top = max(0, y - round(3.3 * h))
        patch = rgb[top : b + round(h * 3.3), left : r + round(h * 5.7)]
        block = rgb[y:b, x:r]
        tone = np.median(block.reshape(-1, 3), axis=0).astype(np.int16)
        if np.ptp(tone) < 32 and np.mean(tone) > 120:
            continue
        search = cv2.inRange(
            patch,
            (tone - 38).clip(0, 255).astype("uint8"),
            (tone + 38).clip(0, 255).astype("uint8"),
        )
        d = max(2, round(0.25 * h))
        search = cv2.morphologyEx(search, cv2.MORPH_CLOSE, np.ones((d, d), np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        search = cv2.morphologyEx(search, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(
            search, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contours:
            a, t, w, m = cv2.boundingRect(c)
            if (
                min(a, t) < 2
                or a + w + 1 >= patch.shape[1]
                or t + m + 1 >= patch.shape[0]
            ):
                continue
            if (
                w < 0.90 * (r - x)
                or not 1.08 * h < m < 5.0 * h
                or cv2.contourArea(c) < 0.68 * w * m
            ):
                continue
            box = [left + a, top + t, left + a + w, top + t + m]
            if dist(center(s["box"]), center(box)) > 0.39 * m or not assign.inside(
                box, s["box"]
            ):
                continue
            if any(contains(box, center(v["box"])) for v in placed if v is not s):
                continue
            s.update(kind="panel", box=box)
            break


def expand(rgb, shapes, placed):
    """For a label within a divided box, test the whole measured perimeter
    where several neighbors agree on the dimensions and the point of entry."""
    panels = [s for s in placed if s["kind"] == "panel"]
    if len(panels) < 4:
        return
    peer = []
    for s in panels:
        w, h = dimension(s["box"])
        matches = [
            p["box"]
            for p in panels
            if max(abs(np.array(dimension(p["box"])) / (w, h) - 1)) < 0.13
        ]
        if len(matches) < max(3, len(panels) * 0.52):
            continue
        peer.append(
            (len(matches), w * h, np.median([dimension(b) for b in matches], axis=0))
        )
    if not peer:
        return
    _, _, (w, h) = max(peer, key=lambda p: p[:2])
    review = []
    for s in panels:
        u, v = dimension(s["box"])
        if not (0.85 < u / w < 1.15 and 0.38 < v / h < 0.84):
            continue
        x, y, r, b = s["box"]
        for t in [y, round(b - h), round(center(s["source"]["box"])[1] - h * 0.5)]:
            box = [round((x + r - w) / 2), t, round((x + r + w) / 2), round(t + h)]
            if min(box) < 0 or box[2] >= rgb.shape[1] or box[3] >= len(rgb):
                continue
            if any(contains(box, center(o["box"])) for o in placed if s is not o):
                continue
            if not assign.inside(box, s["box"]):
                continue
            review.append((s, box))
    if not review:
        return
    maps = frames.gradients(rgb)
    measured = []
    for s, b in review:
        v = snap.sidefit(rgb, b)
        q = frames.quality(maps, v)
        if q > 0.54:
            measured.append((q, s, list(map(int, v))))
    used = set()
    for _, s, box in sorted(measured, key=lambda p: -p[0]):
        if id(s) in used:
            continue
        if max(abs(np.array(dimension(box)) / (w, h) - 1)) > 0.15:
            continue
        s["box"] = box
        used.add(id(s))
