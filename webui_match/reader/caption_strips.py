"""Locate text sharing a continuous band of color with other labels.

A long strip is a background. Separate contacts along its edge can identify
different positions in a merged caption. The edge itself supplies no route.
"""

from collections import Counter
from math import dist, isfinite

import cv2
import numpy as np

from . import proof
from .inventory import token
from .labels import box_dist, center, contains, dimension, union
from .scene import printmap


def boundaries(rgb, *, column=False):
    """Find two extended horizontal transitions bounding one continuous fill."""
    h, w = rgb.shape[:2]
    if h < 72 or w < 160:
        return
    delta = cv2.absdiff(rgb[5:], rgb[:-5]).max(axis=2)
    hot = cv2.boxFilter(
        (delta >= 17).astype("uint8"), cv2.CV_16U, (33, 1), normalize=False
    )
    runs = cv2.morphologyEx(
        (hot >= 25).astype("uint8"), cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8)
    )
    edges = []
    for x, y, a, b in map(
        cv2.boundingRect,
        cv2.findContours(runs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
    ):
        if a < max(145, 0.28 * w):
            continue
        if b > 15:
            # JPEG ringing near an incoming line can attach a local patch
            # to the edge. Look for a single thin rim spanning most of the
            # strip. A thick block or several parallel rules are ambiguous.
            cover = runs[y : y + b, x : x + a].mean(axis=1)
            rim = np.flatnonzero(cover >= 0.74)
            if not 3 <= len(rim) <= 15 or rim[-1] - rim[0] + 1 != len(rim):
                continue
            y += int(rim[0])
            b = len(rim)
        edges.append((y + b // 2 + 3, x, x + a))
    edges.sort()
    if len(edges) > 48:
        return
    # A column of horizontal words needs more width than a single row.
    limit = min(h * 0.34, 440) if column else min(h * 0.30, 244)
    aspect = 0.56 if column else 0.22
    for i, (t, x, u) in enumerate(edges):
        for b, v, z in edges[i + 1 :]:
            left, right = max(x, v), min(u, z)
            height = b - t
            if height > limit:
                break
            if not 17 <= height <= (right - left) * aspect or right - left < 0.80 * max(
                u - x, z - v
            ):
                continue
            # Both rims need to bound the same fill, not two lines of a
            # table. Ignore narrow ticks, letters and connector ends.
            upper = rgb[t + 3 : t + 6, left:right:3].mean(axis=0)
            lower = rgb[b - 6 : b - 3, left:right:3].mean(axis=0)
            fill = (upper + lower) / 2
            change = np.abs(upper - lower).max(axis=1)
            if np.median(change) > 60 or (change > 90).mean() > 0.22:
                continue
            diff = np.abs(np.diff(fill, axis=0)).max(axis=1)
            if (diff > 20).mean() > 0.23 or np.max(
                np.ptp(np.percentile(fill, [8, 92], axis=0), axis=0)
            ) < 28:
                continue
            yield [max(0, left - 10), t, min(w, right + 10), b]
            break


def find(rgb, lines):
    """Require a row of labels covering several parts of the same strip."""
    fields = []
    for box in boundaries(rgb):
        x, y, u, v = box
        spans = [
            r["box"]
            for r in lines
            if contains(box, center(r["box"]))
            and 5 <= dimension(r["box"])[1] <= (v - y) * 0.87
        ]
        if len(spans) < 3:
            continue
        mid = float(np.median([center(b)[1] for b in spans]))
        row = [b for b in spans if abs(center(b)[1] - mid) < max(7, 0.2 * (v - y))]
        if len(row) < 3 or np.ptp([center(b)[0] for b in row]) < 0.36 * (u - x):
            continue
        if not any(contains(a, center(box)) for a in fields):
            fields.append(box)
    return fields[:6]


def backgrounds(rgb, lines, bands):
    """Find label rows on a gradient that extends off the page.

    These are sampling windows for text. They have no observed rim and
    cannot supply a connector endpoint.
    """
    height, width = rgb.shape[:2]
    spans = [r["box"] for r in lines if 7 <= dimension(r["box"])[1] <= 75]
    windows = []
    for box in sorted(spans, key=lambda b: b[0] - b[2]):
        _, y = center(box)
        h = dimension(box)[1]
        if any(a[1] - h <= y <= a[3] + h for a in bands + windows):
            continue
        row = [
            b
            for b in spans
            if abs(center(b)[1] - y) <= 0.43 * h
            and 0.59 * h <= dimension(b)[1] <= 1.65 * h
        ]
        if (
            len(row) < 4
            or max(b[0] for b in row) - min(b[2] for b in row) < 0.33 * width
        ):
            continue
        y = round(float(np.median([center(b)[1] for b in row])))
        h = round(float(np.median([dimension(b)[1] for b in row])))
        x, _, u, _ = union(row)
        margin = round(1.34 * h)
        top, bottom = y - margin, y + margin
        if top < 0 or bottom > height or u - x < 180:
            continue
        # Check the paper in many small patches. A set of unrelated solid
        # panels has only isolated jumps, even when it has many colors.
        step = max(6, (u - x) // 44)
        stop = x + step * ((u - x) // step)

        def samples(edges):
            return np.median(
                edges[:, x:stop].reshape(len(edges), -1, step, 3), axis=(0, 2)
            )

        high = samples(rgb[top + 1 : top + 4])
        low = samples(rgb[bottom - 4 : bottom - 1])
        paper = (high + low) * 0.5
        if (np.abs(high - low).max(axis=1) > 50).mean() > 0.22:
            continue
        delta = np.abs(np.diff(paper, axis=0)).max(axis=1)
        if ((delta >= 2) & (delta < 48)).mean() < 0.48 or np.median(
            np.ptp(paper, axis=1)
        ) < 18:
            continue
        if np.ptp(np.percentile(paper, [10, 90], axis=0), axis=0).max() < 36:
            continue
        windows.append([x, top, u, bottom])
        if len(windows) == 4:
            break
    return windows


def indexed(page, shape):
    """Word extents from the selected folder page, in the reader's coordinates.

    OCR in a folder index was measured at the 2400 pixel long edge. These
    are proposals for crops only. A name must be read from this page again.
    """
    raw = getattr(page, "ocr_boxes", None)
    if not isinstance(raw, list):
        return []
    scale = max(shape[:2]) / 2400
    out = []
    for item in raw[:256]:
        if not isinstance(item, (list, tuple)) or len(item) != 5:
            continue
        text, x, y, w, h = item
        if (
            not isinstance(text, str)
            or not 1 <= len(text) <= 80
            or not text.isprintable()
        ):
            continue
        if not all(
            type(z) in (int, float) and 0 <= z <= 2400 and isfinite(z) for z in item[1:]
        ):
            continue
        b = [round(v * scale) for v in (x, y, x + w, y + h)]
        if b[2] <= shape[1] and b[3] <= shape[0] and min(dimension(b)) >= 4:
            out.append((text, b))
    return out


def aligned(field, box, tips):
    x, y = center(box)
    w, h = dimension(box)
    t, b = field[1], field[3]
    return {
        (px, py)
        for px, py in tips
        if abs(px - x) <= max(h * 0.48, min(w * 0.44, 64))
        and t - 17 <= py <= b + 17
        and (abs(py - y) > 0.35 * h or min(abs(py - t), abs(py - b)) <= 10)
    }


def single_contact(fields, left, right, landings):
    """A lead under a word space belongs to the complete caption.

    One oblique approach often creates several detections a few pixels
    apart. Do not count them as two separate positions. Leave a wide gap
    eligible for the one-disconnected-caption check.
    """
    combined = union([left, right])
    h = dimension(combined)[1]
    if right[0] - left[2] >= 0.58 * h:
        return False
    x = center(combined)[0]
    for field in fields:
        if not all(contains(field, center(b)) for b in (left, right)):
            continue
        hits = [
            px
            for px, py in landings
            if py in (field[1], field[3]) and combined[0] <= px <= combined[2]
        ]
        if (
            hits
            and max(hits) - min(hits) < max(14, h)
            and min(abs(px - x) for px in hits) <= h
        ):
            return True
    return False


def distinct(fields, left, right, tips, lines=(), center_limit=None):
    """Two different landings can share a background and even a photo mask."""
    for field in fields:
        if not all(contains(field, center(b)) for b in (left, right)):
            continue
        a, b = (aligned(field, box, tips) for box in (left, right))
        if center_limit is not None:
            a, b = (
                {
                    p
                    for p in points
                    if abs(p[0] - center(span)[0]) <= center_limit * dimension(span)[1]
                }
                for points, span in ((a, left), (b, right))
            )
        if any(
            abs(p[0] - q[0]) >= max(14, 0.22 * (center(right)[0] - center(left)[0]))
            for p in a - b
            for q in b - a
        ):
            return True
        if center_limit is not None:
            continue
        # One caption may have no wire. Require the neighboring captions
        # to establish the same centered alignment on this particular rim.
        box = union([left, right])
        h = dimension(box)[1]
        if bool(a) == bool(b) or right[0] - left[2] < 0.58 * h:
            continue
        landing = left if a else right
        x, y = center(box)
        neighbors = [
            r["box"]
            for r in lines
            if r["text"]
            and contains(field, center(r["box"]))
            and abs(center(r["box"])[1] - y) <= 0.6 * h
            and not contains(box, center(r["box"]))
            and 0.70 * h <= dimension(r["box"])[1] <= 1.4 * h
        ]
        if len(neighbors) < 3:
            continue
        for rim in (field[1], field[3]):
            same = [px for px, py in tips if abs(py - rim) <= 9]

            def hits(span):
                return any(
                    abs(n - center(span)[0]) <= dimension(span)[1] * 2 / 3 for n in same
                )

            if (
                hits(landing)
                and not any(abs(n - x) < 1.40 * h for n in same)
                and sum(map(hits, neighbors)) >= max(3, 0.72 * len(neighbors))
            ):
                return True
    return False


def neutral(rgb, fields):
    """Estimate the paper color at each letter from the two rims of the strip.

    Use all three channels. Text can have the same luminance as the ink
    behind it. Use the full width so lettering can overhang a colored edge.
    """
    out = rgb.copy()
    for left, y, right, b in fields:
        source = rgb[y:b]
        h = b - y
        rim = max(2, min(6, h // 11))
        upper = np.median(source[2 : 2 + rim], axis=0).astype("f")
        lower = np.median(source[-2 - rim : -2], axis=0).astype("f")
        a = np.clip((np.arange(h, dtype="f") - 2 - rim / 2) / (h - 4 - rim), 0, 1)[
            :, None, None
        ]
        background = upper[None] * (1 - a) + lower[None] * a
        strength = np.abs(source.astype("f") - background).max(axis=2)
        peak = np.percentile(strength, 94, axis=0).astype("f")
        peak = cv2.dilate(peak[None], np.ones((1, max(9, h // 4)), np.uint8))[0]
        ink = np.uint8(np.clip((strength - 6) * 255 / np.maximum(peak - 6, 15), 0, 255))
        ink[:3] = ink[-3:] = 0
        lo, hi = max(0, left - h), min(rgb.shape[1], right + h)
        out[y:b, lo:hi] = 255 - ink[:, lo:hi, None]
    return out


def _overlap(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) >= 0.58 * min(
        a[2] - a[0], b[2] - b[0]
    ) and min(a[3], b[3]) - max(a[1], b[1]) >= 0.64 * min(a[3] - a[1], b[3] - b[1])


def _confident(reading):
    word, scores = reading
    return (
        token(word)
        if scores and np.mean(scores) >= 0.91 and min(scores) >= 0.60
        else ""
    )


def _local(rgb, boxes):
    """Normalize with paper just above and below each caption.

    A wide color sample can hide the faint half of a letter where the
    colored strip ends. Measure its foreground over a few adjacent columns.
    """
    out = rgb.copy()
    for x, y, r, b in boxes:
        height = b - y
        pad = max(4, round(height * 0.23))
        top, bottom = max(y - pad, 0), min(len(rgb), b + pad)
        left, right = max(x - 2 * height, 0), min(rgb.shape[1], r + 2 * height)
        crop = rgb[top:bottom, left:right].astype("f")
        rim = max(2, pad // 2)
        high = np.median(crop[:rim], axis=0)
        low = np.median(crop[-rim:], axis=0)
        paper = np.linspace(high, low, len(crop), dtype="f")
        delta = np.abs(crop - paper).max(axis=2)
        peak = cv2.dilate(
            delta.max(axis=0)[None], np.ones((1, max(3, height // 3)), np.uint8)
        )
        ink = np.clip((delta - 3) * 255 / np.maximum(peak - 3, 12), 0, 255).astype(
            "uint8"
        )
        out[top:bottom, left:right] = 255 - ink[:, :, None]
    return out


def _extension(current, observations, allowed, longer):
    """Require corroborating reads for every extension, including at an edge."""
    readings = {}
    for origin, (text, scores) in observations.items():
        key = token(text)
        if not scores or not longer(current, key) or len(text.split()) != 1:
            continue
        if min(scores) < 0.62 or np.mean(scores) < 0.91:
            continue
        readings.setdefault(key, {})[origin] = (text, min(scores))
    supported = {}
    for key, words in readings.items():
        # Keep the strongest view of each kind. Repeated crops of the same
        # color image count only once.
        def best(first, second):
            return max(
                (words[name] for name in (first, second) if name in words),
                key=lambda reading: reading[1],
                default=None,
            )

        color = best("color", "wide")
        normalized = best("flat", "local")
        if not normalized:
            continue
        if (
            key in allowed
            or "glyph" in words
            or (color and color[1] >= 0.90 and normalized[1] >= 0.74)
        ):
            supported[key] = (color or normalized)[0]
    if not supported:
        return None
    key = max(supported, key=len)
    if any(k != key and not longer(k, key) for k in supported):
        return None
    # Don't cut a letter off if the original clearly reads further.
    if any(
        longer(key, k) and any(v[1] > 0.93 for v in words.values())
        for k, words in readings.items()
    ):
        return None
    return supported[key]


def _missing(views, names, longer):
    """Read a skipped crop only if it can be checked against the inventory.

    A printed word may be one part of a joined observation or the complete
    spelling of a truncated name. A candidate name alone proves neither.
    """
    printed = {source: _confident(v) for source, v in views.items()}
    color = {printed["color"], printed["wide"]} - {""}
    restored = {printed["flat"], printed["local"], printed["glyph"]} - {""}
    direct = {
        key
        for key in color & restored
        if key in names
        or any(len(key) >= 3 and (n.startswith(key) or n.endswith(key)) for n in names)
    }
    prefixes = {n for n in names if any(longer(n, k) for k in color | restored)}
    if len(prefixes) == 1:
        word = _extension(prefixes.pop(), views, names, longer)
        if word and all(longer(k, token(word)) for k in direct):
            return word
    if len(direct) == 1:
        match = direct.pop()
        if not any(longer(match, key) for key in color | restored):
            return next(
                word
                for word, scores in views.values()
                if _confident((word, scores)) == match
            )


def reread(rgb, flat, fields, lines, names, page, extent, longer):
    """Recover a clipped name only when local readings support extra letters."""
    proposals = indexed(page, rgb.shape)
    checks = []
    for row in lines:
        if row["kind"] == "native":
            continue
        box = row["box"]
        if not any(contains(field, center(box)) for field in fields):
            continue
        text = token(row["text"])
        if len(text) > 72 or (
            not text
            and (dimension(box)[1] < 7 or dimension(box)[0] < 1.2 * dimension(box)[1])
        ):
            continue
        grow = extent(flat, box)
        evidence = {}
        width, height = dimension(box)
        for word, b in proposals:
            w, h = dimension(b)
            if (
                w < 2.3 * width
                and 0.50 * height <= h <= 1.7 * height
                and _overlap(box, b)
                and longer(text, token(word))
            ):
                evidence[token(word)] = b
        if len(evidence) == 1:
            grow = list(union([grow, next(iter(evidence.values()))]))
        if dimension(grow)[0] > min(0.55 * rgb.shape[1], dimension(box)[0] * 2.5):
            continue
        checks.append((row, grow, evidence))
        if len(checks) >= 32:
            break
    if not checks:
        return
    boxes = [b for _, b, _ in checks]
    readings = printmap.read(flat, boxes)
    raw = printmap.read(rgb, boxes)
    glyphs = printmap.custom(flat, boxes)
    # If the restored glyphs run out of this crop, allow at most one
    # character height on each side and check the same span in color.
    local = _local(rgb, boxes)
    wider = []
    for line, box, _ in checks:
        x, y, r, b = box
        a, _, z, _ = extent(local, box)
        # Only continue in a direction with consecutive letter strokes.
        a = max(a, x - (b - y)) if x < line["box"][0] else x
        z = min(z, r + (b - y)) if r > line["box"][2] else r
        wider.append([a, y, z, b])
    detail = printmap.read(local, wider)
    extra = printmap.read(rgb, wider)
    for (row, box, evidence), read, source, other, subcrop, wide, grown in zip(
        checks, readings, raw, glyphs, detail, extra, wider
    ):
        views = dict(color=source, wide=wide, flat=read, glyph=other, local=subcrop)
        current = token(row["text"])
        if current:
            word = _extension(current, views, names.keys() | evidence.keys(), longer)
        else:
            word = _missing(views, names, longer)
        if word is None:
            continue
        if token(word) == token(subcrop[0]) == token(wide[0]) and token(
            source[0]
        ) != token(word):
            box = grown
        row.update(text=word, box=box, discovery="verified extent")
        row.pop("tool", None)
        row.pop("confidence", None)
        if _confident(other) == token(word):
            row.update(tool=other[0], confidence=other[1])


def _word_spans(rgb, flat, field, peers, index):
    """Find separate ink runs on the baseline of the remaining captions.

    A tick may look like a letter in one view. Look at both the original
    paper and the normalized strip. Keep the actual span of the letters
    since padding can swallow a small but genuine space between words.
    """
    left, top, right, bottom = field
    h = float(np.median([dimension(b)[1] for b in peers]))
    mid = float(np.median([center(b)[1] for b in peers]))
    if not 8 <= h <= min(68, 0.65 * (bottom - top)):
        return
    t, b = round(mid - h / 2), round(mid + h / 2)
    if t < top + 2 or b > bottom - 2:
        return
    for _, box in index:
        if (
            contains(field, center(box))
            and 0.70 * h <= dimension(box)[1] <= 1.35 * h
            and abs(center(box)[1] - mid) <= 0.3 * h
        ):
            yield tuple(box)
    for image in (rgb, flat):
        strength = np.ptp(image[t:b, left:right], axis=0).max(axis=1)
        for limit in (25, 54):
            ink = np.flatnonzero(strength >= limit) + left
            cuts = np.flatnonzero(np.diff(ink) > max(3, 0.24 * h)) + 1
            for part in np.split(ink, cuts):
                if len(part) >= 8 and 1.1 * h <= part[-1] - part[0] <= 12 * h:
                    yield int(part[0]), t, int(part[-1]) + 1, b


def _neighbors(rgb, flat, bands, landings, lines, page):
    index = indexed(page, rgb.shape)
    for field in bands:
        peers = [
            v["box"]
            for v in lines
            if contains(field, center(v["box"])) and dimension(v["box"])[1] >= 7
        ]
        if len(peers) < 3:
            continue
        free = {
            x
            for x, y in landings
            if y in (field[1], field[3])
            and field[0] < x < field[2]
            and not any(p[0] - 2 <= x <= p[2] + 2 for p in peers)
        }
        if not free:
            continue
        boxes = sorted(set(_word_spans(rgb, flat, field, peers, index)))
        if len(boxes) > 84:
            continue
        for i, left in enumerate(boxes):
            for right in boxes[i + 1 :]:
                h = max(dimension(left)[1], dimension(right)[1])
                if not 0.13 * h <= right[0] - left[2] <= 2.5 * h:
                    continue
                if not any(
                    left[0] <= x <= left[2] or right[0] <= x <= right[2] for x in free
                ):
                    continue
                if not single_contact([field], left, right, landings) and distinct(
                    [field], left, right, landings, lines
                ):
                    yield left, right


def restore_pair(rgb, flat, bands, landings, lines, names, groups, page):
    """Recover neighboring labels if one or both detector boxes are absent.

    The overview can nominate a phrase. Require independent confirmation
    of each word in both views, its position and its separation from its
    neighbor. Preserve existing names and abstain at competing locations.
    """
    if not landings:
        return
    present = Counter(token(row["text"]) for row in lines if row["text"])
    phrases = set()
    for group in groups:
        for phrase in group:
            words = phrase.split()
            if len(words) != 2 or any(len(w) < 3 or not w.isalpha() for w in words):
                continue
            a, b = map(token, words)
            if (
                a != b
                and names[a + b] == 1
                and not present[a + b]
                and not names[a]
                and not names[b]
                and present[a] + present[b] <= 1
            ):
                phrases.add((a, b))
    if not phrases:
        return
    pairs = []
    for pair in _neighbors(rgb, flat, bands, landings, lines, page):
        pairs.append(pair)
        if len(pairs) > 64:
            return
    boxes = sorted({b for pair in pairs for b in pair})
    if not 2 <= len(boxes) <= 40:
        return
    reads = {}
    for box, color, restored in zip(
        boxes, printmap.read(rgb, boxes), printmap.read(flat, boxes)
    ):
        key = _confident(color)
        if key and key == _confident(restored):
            reads[box] = key, color
    chosen = None
    for pair in pairs:
        if any(box not in reads for box in pair):
            continue
        if tuple(reads[b][0] for b in pair) not in phrases:
            continue
        result = []
        for box in pair:
            label, (word, confidence) = reads[box]
            hits = [v for v in lines if _overlap(v["box"], box)]
            if not hits and not present[label]:
                result.append(
                    dict(
                        text=word,
                        tool=word,
                        confidence=confidence,
                        box=list(box),
                        kind="visual",
                        discovery="verified extent",
                    )
                )
            elif len(hits) == 1 and token(hits[0]["text"]) == label:
                result.append(hits[0])
        if len(result) != 2:
            continue
        left, right = [v["box"] for v in result]
        gap = right[0] - left[2]
        if gap < 0.13 * max(dimension(left)[1], dimension(right)[1]):
            continue
        if chosen:
            if any(
                token(x["text"]) != token(y["text"]) or not _overlap(x["box"], y["box"])
                for x, y in zip(chosen, result)
            ):
                return
            if gap <= chosen[1]["box"][0] - chosen[0]["box"][2]:
                continue
        chosen = result
    for row in chosen or ():
        row["separate"] = True
        if row not in lines:
            lines.append(row)


def _proposals(flat, lines, bands, landings):
    """Measure print near an unassigned approach, even without a detected box.

    Take the baseline from the other captions. Use ink columns for the
    width, since adjacent captions can be very different lengths.
    """
    for field in bands:
        members = [
            row["box"]
            for row in lines
            if contains(field, center(row["box"])) and dimension(row["box"])[1] >= 7
        ]
        if len(members) < 3:
            continue
        mid = float(np.median([center(b)[1] for b in members]))
        h = float(np.median([dimension(b)[1] for b in members]))
        if not 8 <= h <= min(68, 0.65 * dimension(field)[1]):
            continue
        t, b = round(mid - 0.58 * h), round(mid + 0.58 * h)
        if t < field[1] + 2 or b > field[3] - 2:
            continue
        prior = [z for z in members if abs(center(z)[1] - mid) < 0.8 * h]
        if len(prior) < 3:
            continue
        xs = {
            px
            for px, py in landings
            if py in (field[1], field[3]) and field[0] < px < field[2]
        }
        if not xs:
            continue
        # A tick running through the full row has no vertical variation.
        grey = flat[t:b, :, 0]
        occupied = np.flatnonzero(np.ptp(grey, axis=0) >= 54)
        for run in np.split(
            occupied, np.flatnonzero(np.diff(occupied) > max(3, 0.23 * h)) + 1
        ):
            if len(run) < 8:
                continue
            x, u = max(0, int(run[0]) - 1), min(flat.shape[1], int(run[-1]) + 2)
            if not 1.2 * h < u - x < 14 * h or not any(
                abs(px - (x + u) / 2) < min(0.34 * (u - x), h) for px in xs
            ):
                continue
            # A detector can retain only the last two or three letters of
            # a word. Leave room to verify a fragment at either edge.
            if any(min(u, v[2]) - max(x, v[0]) > 0.22 * (u - x) for v in prior):
                continue
            yield dict(text="", box=[x, t, u, b], kind="visual")


def _faded_end(rgb, flat, box, names, extent, longer):
    """Finish a faint word that even the first rediscovered crop clips.

    The original colors and a separate glyph reader must first agree on
    the fragment. Follow contiguous strokes for at most one more letter
    height. Require a better reading in both the color and local views.
    """
    x, y, u, b = box
    h = b - y
    local = _local(rgb, [box])
    a, _, r, _ = extent(local, box)
    a, r = max(x - h, a), min(u + h, r)
    if max(x - a, r - u) < 0.34 * h:
        return
    first = _confident(printmap.read(rgb, [box])[0])
    if not first or first in names or not any(longer(k, first) for k in names):
        return
    if _confident(printmap.custom(flat, [box])[0]) != first:
        return
    strength = (flat[y:b, a:r, 0] < 166).sum(axis=1)
    occupied = np.flatnonzero(strength >= max(4, strength.max() * 0.12))
    if len(occupied) < 0.5 * h:
        return
    crop = [a, max(y, y + int(occupied[0]) - 1), r, min(b, y + int(occupied[-1]) + 2)]
    word, scores = printmap.read(rgb, [crop])[0]
    confirmed = printmap.read(local, [crop])[0]
    key = _confident((word, scores))
    if (
        longer(first, key)
        and key == _confident(confirmed)
        and min(scores) >= 0.9
        and min(confirmed[1]) >= 0.9
        and word.isalpha()
        and confirmed[0].isalpha()
    ):
        return word, crop


def _fragment(part, box, key, names):
    """Permit incorporation of an unclaimed fragment at the same printed edge."""
    b = part["box"]
    k = token(part["text"])
    if (
        part["kind"] != "visual"
        or not 2 <= len(k) <= 0.4 * len(key)
        or k in names
        or not k.isalpha()
        or not _overlap(b, box)
    ):
        return False
    margin = 0.48 * dimension(b)[1]
    return (key.startswith(k) and abs(b[0] - box[0]) <= margin) or (
        key.endswith(k) and abs(b[2] - box[2]) <= margin
    )


def restore_missing(rgb, flat, bands, landings, lines, names, page, extent, longer):
    """A tip prompts a read. Only independent printed evidence can add a name."""
    if not landings:
        return
    options = list(_proposals(flat, lines, bands, landings))
    if not 1 <= len(options) <= 12:
        return
    reread(rgb, flat, bands, options, names, page, extent, longer)
    for row in options:
        if row["text"]:
            continue
        result = _faded_end(rgb, flat, row["box"], names, extent, longer)
        if result:
            word, box = result
            row.update(text=word, box=box, discovery="verified extent", continued=True)
    counts = Counter(token(r["text"]) for r in lines + options if r["text"])
    words = indexed(page, rgb.shape)
    for row in options:
        k = token(row["text"])
        if len(k) < 3 or counts[k] != 1:
            continue
        box = row["box"]
        occupied = [
            i
            for i, r in enumerate(lines)
            if contains(r["box"], center(box), 2)
            or contains(box, center(r["box"]), 2)
            or _overlap(box, r["box"])
        ]
        if occupied and (
            len(occupied) != 1 or not _fragment(lines[occupied[0]], box, k, names)
        ):
            continue
        if not any(
            contains(b, center(box)) and aligned(b, box, landings) for b in bands
        ):
            continue
        complementary = any(
            k + a in names or a + k in names
            for a in counts
            if a != k and len(a) >= 2 and counts[a] == 1
        )
        if k not in names and not complementary:
            if not any(longer(n, k) for n in names):
                continue
            if (
                not row.get("continued")
                and token(row.get("tool", "")) != k
                and not any(token(w) == k and _overlap(b, box) for w, b in words)
            ):
                continue
        row.pop("continued", None)
        if occupied:
            lines[occupied[0]] = row
        else:
            lines.append(row)


def arrivals(rgb, fields, *, minimum=29):
    """Find short, independently visible approaches outside the colored edge.

    This only tells us where to split a caption. A complete path still
    needs to be found by the normal tracer, including through crossings.
    """
    for x, t, u, b in fields:
        for y, sign in ((t, -1), (b, 1)):
            stop = min(90, y if sign < 0 else len(rgb) - y - 1)
            if stop < 35:
                continue
            band = rgb[y + sign * np.arange(3, stop), x:u]
            # A thin shaft should return to the background on both sides.
            middle = band[:, 5:-5].astype(np.int16)
            left, right = middle - band[:, :-10], middle - band[:, 10:]
            peak = np.maximum(np.minimum(left, right), -np.maximum(left, right)).max(
                axis=2
            )
            on = np.uint8(peak >= 9)
            if not 24 <= np.count_nonzero(on) <= 0.12 * on.size:
                continue
            parts = cv2.HoughLinesP(
                on, 1, np.pi / 360, 21, minLineLength=minimum, maxLineGap=3
            )
            if parts is None or len(parts) > 128:
                continue
            for a, c, d, e in parts[:, 0, :].tolist():
                if e < c:
                    a, c, d, e = d, e, a, c
                if c > 9 or e - c < 20 or abs(d - a) > 4 * (e - c):
                    continue
                dx = (d - a) / (e - c)
                first = a - c * dx
                ys = np.arange(e + 1)
                xs = np.rint(first + ys * dx).astype(int)
                if xs.min() < 2 or xs.max() + 2 >= on.shape[1]:
                    continue
                good = on[ys[:, None], xs[:, None] + np.arange(-2, 3)].any(axis=1)
                if good.mean() > 0.84 and good[:10].sum() >= 5:
                    yield (round(x + 5 + first - 3 * dx), y)


def contact(tip, line, lines):
    """Check the final masked pixels where a trace enters a shared rim.

    The direction must enter the strip at one name, with open space to
    either side. A global distance to the center of a wide image can
    penalize even a perfectly centered landing at its far end.
    """
    field = line.get("strip")
    if not field:
        return False
    x, y = tip["xy"]
    dx, dy = tip["axis"]
    if abs(dy) < 0.35:
        return False
    top, bottom = field[1], field[3]
    rim = top if dy < 0 else bottom
    travel = (y - rim) / dy
    if not -1 <= travel <= 22 or abs(y - rim) > 10:
        return False
    at = x - travel * dx
    # Require a visible approach to the same location outside the mask.
    if not any(
        py == rim and abs(at - px) <= 7 for px, py in line.get("approaches", ())
    ):
        return False
    box = line["box"]
    w, h = dimension(box)
    if abs(center(box)[0] - at) > max(5, min(w * 0.34, h * 0.95)):
        return False
    if not box[0] - 2 <= x <= box[2] + 2:
        return False
    return not any(
        other is not line
        and contains(field, center(other["box"]))
        and other["box"][0] - h <= at <= other["box"][2] + h
        for other in lines
    )


def _direct_contact(start, end, line):
    """Project a straight, fully measured trajectory over its last masked pixels."""
    x, y = end
    dx, dy = start[0] - x, start[1] - y
    if abs(dy) < max(80, 0.31 * dist(start, end)):
        return False
    field = line["strip"]
    rim = field[1] if dy < 0 else field[3]
    if (y - rim) * dy < -abs(dy) or abs(y - rim) > 10:
        return False
    px = x - (y - rim) * dx / dy
    b = line["box"]
    w, h = dimension(b)
    return (
        b[0] <= x <= b[2]
        and b[0] <= px <= b[2]
        and abs(px - center(b)[0]) <= min(0.41 * w, 1.25 * h)
        and any(py == rim and abs(px - u) <= 6 for u, py in line["approaches"])
    )


def settle(lines, resources, choices):
    """Resolve a disputed name only when every walk reaches the same position.

    Several views may trace the same shaft while attaching it to different
    parts of a large shared image. Keep the conflict if the *strokes*
    disagree, or if we lack two observations of either alternative.
    """
    for row in choices:
        if row["reason"] != "conflict" or row["b"] is not None:
            continue
        options = row["alternatives"]
        if len(options) != 2 or any(
            not lines[p["b"]].get("approaches")
            or not p.get("witnesses")
            or p.get("native")
            for p in options
        ):
            continue
        field = lines[options[0]["b"]]["strip"]
        if lines[options[1]["b"]]["strip"] != field:
            continue
        candidates = [i for i, v in enumerate(lines) if v.get("strip") == field]
        positions = []
        for p in options:
            for key, ref in [(p["stage"], p["choice"]), *p["witnesses"]]:
                item = resources[key]["paths"][ref["index"]]
                if item.get("dots") or item.get("native") or ref.get("multiple"):
                    positions.append(None)
                    continue
                ends = [item["ends"][ref[k]["tip"]]["xy"] for k in ("start", "end")]
                path = proof.route(dict(ends=ends, path=item["edges"]))
                owners = [j for j in candidates if _direct_contact(*ends, lines[j])]
                if (
                    len(owners) != 1
                    or not path
                    or max(dist(path[j], ends[j]) for j in (0, -1)) > 5
                    or sum(map(dist, path, path[1:])) > 1.04 * dist(*ends)
                ):
                    positions.append(None)
                    continue
                positions.append(owners[0])
        if len(set(positions)) != 1 or positions[0] not in {p["b"] for p in options}:
            continue
        options.sort(key=lambda p: p["b"] != positions[0])
        row.update(b=positions[0], reason="matched")


def place(lines, bands, landings):
    """Keep arrivals at blank locations distinct from the next printed name."""
    for field in bands:
        members = [
            line
            for line in lines
            if line["text"] and contains(field, center(line["box"]))
        ]
        for line in members:
            approaches = aligned(field, line["box"], landings)
            if approaches:
                line["strip"] = field
                line["approaches"] = sorted(approaches)[:24]
        if sum(bool(row.get("approaches")) for row in members) < 3:
            continue

        def near(x, box):
            h = dimension(box)[1]
            return box[0] - h <= x <= box[2] + h

        free = [
            (x, y)
            for x, y in landings
            if y in (field[1], field[3])
            and field[0] < x < field[2]
            and not any(near(x, row["box"]) for row in members)
        ]
        if 0 < len(free) <= 48:
            for line in members:
                line["unlabeled"] = free


def surviving(name, visible):
    """Keep a printed word when its apparent neighbor has no caption at all."""
    parts = name.split()
    if len(parts) != 2 or any(len(token(w)) < 3 for w in parts):
        return
    a, b = [visible.get(token(w), []) for w in parts]
    if len(a) + len(b) != 1:
        return
    row = (a or b)[0]
    if not row.get("approaches") or not row.get("unlabeled"):
        return
    word = row["text"]
    if (
        row["kind"] != "native"
        and row.get("discovery") != "verified extent"
        and token(word) != _confident((row.get("tool", ""), row.get("confidence")))
    ):
        return
    box = row["box"]
    h = dimension(box)[1]
    side = 1 if a else -1
    edge = box[2] if a else box[0]
    if any(
        0 < (x - edge) * side < 8 * h and any(py == y for px, py in row["approaches"])
        for x, y in row["unlabeled"]
    ):
        return word


def _at_blank(x, y, free):
    return any(
        abs(y - py) <= 16 and abs(x - px) <= 7 + 2.5 * abs(y - py) for px, py in free
    )


def _continues(row, side, free):
    """Test a turn against a measured straight route to an unnamed landing.

    Avoid switching shafts at an unmarked intersection just because only
    one of the landings has a caption. A real marked junction can branch.
    """
    if not free or not row.get("unmarked_fork") or row.get("joints"):
        return False
    origin = row["ends"][1 - side]
    destination = row["ends"][side]
    edges = row.get("path") or []
    if len(edges) > 96:
        return False
    tips = {
        tuple(p)
        for edge in edges
        if len(edge) >= 2
        for p in (edge[0], edge[-1])
        if _at_blank(*p, free) and dist(p, origin) >= 100 and dist(p, destination) > 30
    }
    if not 1 <= len(tips) <= 4:
        return False
    for tip in sorted(tips):
        dx, dy = tip[0] - origin[0], tip[1] - origin[1]
        length = dist(origin, tip)

        def offset(p):
            return abs((p[0] - origin[0]) * dy - (p[1] - origin[1]) * dx) / length

        if offset(destination) <= 30:
            continue
        path = proof.route(dict(row, ends=[origin, tip]))
        if (
            path
            and dist(origin, path[0]) <= 5
            and dist(tip, path[-1]) <= 5
            and all(offset(p) <= 6 for p in path)
        ):
            return True
    return False


def verify(lines, rows):
    """A shared surface must not carry a link past an uncaptioned landing."""
    for i, row in enumerate(rows):
        if row.get("b") is None or len(row.get("ends") or ()) != 2:
            continue
        for side, key in enumerate(("a", "b")):
            line = lines[row[key]]
            surfaces = row.get("surfaces") or (None, None)
            if (
                line.get("gradient")
                and line.get("separate")
                and not line.get("strip")
                and not row.get("native")
                and len(surfaces) == 2
                and not surfaces[side]
                and box_dist(line["box"], row["ends"][side])
                > 4 * dimension(line["box"])[1]
            ):
                # A remote free end can align with the x coordinate of
                # a newly separated word. There is no measured contact.
                rows[i] = dict(
                    a=row["a"],
                    b=None,
                    reason="unconnected",
                    rejection="Stroke stops far from the printed caption",
                )
                break
            free = line.get("unlabeled", ())
            if not free:
                continue
            if _at_blank(*row["ends"][side], free) or _continues(row, side, free):
                rows[i] = dict(
                    a=row["a"],
                    b=None,
                    reason="unlabeled",
                    rejection="Stroke reaches an uncaptioned part of a shared band",
                )
                break
