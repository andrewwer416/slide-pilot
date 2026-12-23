"""Verify the extents of printed names before registering connector sites."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import anchors, geometry
from .inventory import token
from .labels import box_dist, center, contains, dimension, union
from .scene import printmap


def _ink(rgb, box):
    """Vertical variation removes gradual changes in the paper color."""
    x, y, r, b = box
    strip = rgb[max(0, y - 1) : b + 1, x:r]
    if not strip.size:
        return np.array([], dtype=int)
    profile = np.ptp(strip, axis=0).max(axis=1)
    threshold = max(18, np.percentile(profile, 85) * 0.32)
    return np.flatnonzero(profile >= threshold) + x


def _extent(rgb, box):
    """Look past the crop only as far as consecutive letter strokes."""
    x, y, r, b = box
    h = b - y
    m = min(6 * h, r - x)
    occupied = _ink(rgb, (max(0, x - m), y, min(rgb.shape[1], r + m), b))
    for run in np.split(
        occupied, np.where(np.diff(occupied) > max(3, 0.23 * h))[0] + 1
    ):
        if len(run) < 4 or run[0] > r or run[-1] < x:
            continue
        if x - run[0] >= 0.34 * h or run[-1] - r >= 0.34 * h:
            x = max(0, min(x, int(run[0]) - 1))
            r = min(rgb.shape[1], max(r, int(run[-1]) + 2))
    return [x, y, r, b]


def _longer(part, whole):
    """Don't extend short identifiers, numbers or separate words."""
    return (
        3 <= len(part) < len(whole) <= 2.2 * len(part)
        and whole.isalpha()
        and (whole.startswith(part) or whole.endswith(part))
    )


def _read(rgb, boxes):
    return [
        word if scores and min(scores) >= 0.68 and np.mean(scores) >= 0.90 else ""
        for word, scores in printmap.read(rgb, boxes)
    ]


def _repair(rgb, lines, names):
    """A partial transcription is a locator, never a license to autocomplete.

    Read questionable regions using the independent recognizer. Accept extra
    letters only when the expanded crop itself supplies a second reading.
    """
    jobs = []
    for line in lines:
        if line["kind"] == "native":
            continue
        text = line["text"]
        tool = line.get("tool", "")
        a, b = token(text), token(tool)
        box = line["box"]
        if not (a or b) or len(jobs) >= 64:
            continue
        expanded = _extent(rgb, box) if len(a or b) >= 3 else box
        if (
            "&amp;" in text
            or _longer(a, b)
            or _longer(b, a)
            or expanded != box
            or (a and any(_longer(n, a) for n in names))
        ):
            jobs.append((line, expanded))
    if not jobs:
        return
    boxes = [b for _, b in jobs]
    readings = _read(rgb, boxes)
    for (line, box), word in zip(jobs, readings):
        if not word:
            continue
        current = line["text"]
        key = token(word)
        prior = token(current)
        if "&amp;" in current and token(current.replace("&amp;", "&")) == key:
            line.update(text=word, discovery="verified punctuation")
            continue
        if len(word.split()) != 1 or not (_longer(prior, key) or key == prior):
            continue
        if key == prior:
            # The expanded crop added no letters. A neighboring wire or
            # caption must not enlarge this label's landing surface.
            if key not in names:
                line["discovery"] = "verified extent"
            continue
        if box != line["box"]:
            tool, scores = printmap.custom(rgb, [box])[0]
        else:
            tool, scores = line.get("tool", ""), line.get("confidence")
        if key not in names and (
            token(tool) != key or not scores or min(scores) < 0.60
        ):
            continue
        line.update(box=box, text=word, discovery="verified extent")
        if token(tool) != key:
            line.pop("tool", None)
            line.pop("confidence", None)
        else:
            line.update(tool=tool, confidence=scores)


def _border_names(rgb, lines, groups):
    """Check skipped margin crops against the inventory, including short codes.

    A cut through the last row often hides print from the overview gallery.
    Require a unique, exact reading over several apertures. A name being
    the only one missing does not make it a match.
    """
    from . import second_read

    visible = {token(line["text"]) for line in lines}
    names = defaultdict(list)
    for group in groups:
        for word in group:
            names[second_read.cleaned(word)].append(word)
    wanted = {
        k: words[0]
        for k, words in names.items()
        if len(words) == 1 and len(k) >= 4 and k == token(words[0]) and k not in visible
    }
    if not wanted:
        return
    h, w = rgb.shape[:2]
    crops = []
    for line in lines:
        x, y, u, v = line["box"]
        if (
            line["kind"] == "visual"
            and not line["text"]
            and min(x, y, w - u, h - v) <= 3
            and 9 <= v - y <= 90
            and 2 * (v - y) <= u - x < w * 0.4
        ):
            crops.append(line)
    if not 1 <= len(crops) <= 10:
        return
    matches = defaultdict(list)
    for line in crops:
        reads = second_read.read(rgb, line["box"])
        votes = Counter(text for text, _ in reads)
        for key in wanted:
            if votes[key] >= 5:
                matches[key].append(line)
    for k, rows in matches.items():
        if len(rows) == 1:
            rows[0].update(text=wanted[k], discovery="verified margin")


def _cuts(rgb, line):
    """Keep real PDF glyph locations or find the white space between runs."""
    b = line["box"]
    x, y, r, t = b
    w, h = dimension(b)
    if not (6 <= h <= 140 and 1.6 * h < w < 0.65 * rgb.shape[1]):
        return
    if line["kind"] == "native":
        words = line.get("words", [])
        for i in range(1, len(words)):
            parts = (words[:i], words[i:])
            yield (
                [list(union([b for _, b in p])) for p in parts],
                [" ".join(s for s, _ in p) for p in parts],
            )
        return
    ink = _ink(rgb, b)
    for i in np.flatnonzero(np.diff(ink) >= max(4, h * 0.30)):
        a, c = int(ink[i]) + 1, int(ink[i + 1])
        if min(a - x, r - c) >= 0.45 * h:
            yield [[x, y, a, t], [c, y, r, t]], None


def _contacts(rgb, layers, paths, frames, lines):
    """Return support for separate positions. This never supplies a pair."""
    objects = anchors.visible_surfaces(layers, frames)
    wires = paths or geometry.ink_paths(layers, threshold=26)

    def positions(paths):
        return [
            tip["xy"]
            for path in paths
            if not path["blocked"] and path["length"] >= 55
            for tip in path["ends"]
            if not tip.get("interior")
        ]

    tips = positions(wires)

    @lru_cache(maxsize=1)
    def thin_contacts():
        # A failed mask can hide the very evidence needed to separate
        # two names. Only use these extra terminals to check their sites.
        from . import fine_lines

        mask = fine_lines.clean(
            fine_lines.ridges(rgb, 3) >= 6, fine_lines.exclude(layers, lines)
        )
        return positions(geometry.ink_paths(layers, rgb=rgb, precomputed=mask))

    def centered(box):
        x, _ = center(box)
        h = dimension(box)[1]
        return any(
            abs(p[0] - x) < max(4, h * 0.33) and box_dist(box, p) <= max(14, h)
            for p in tips
        )

    def supported(left, right):
        h = max(dimension(left)[1], dimension(right)[1])
        for obj in objects:
            b = obj["box"]
            if contains(b, center(left)) and contains(b, center(right)):
                return False
            # Text and edges inside a picture can both produce spurious
            # terminals. Don't let those split an ordinarily spaced caption.
            if (
                right[0] - left[2] < 0.60 * h
                and dimension(b)[1] > 1.3 * h
                and min(box_dist(b, center(box)) for box in (left, right)) < 1.8 * h
            ):
                return False

        def sites(box):
            w, h = dimension(box)
            x, y = center(box)
            hits = {
                ("end", i)
                for i, p in enumerate(tips)
                if box_dist(box, p) <= max(14, min(32, h))
                and abs(x - p[0]) <= max(0.38 * w, h * 0.52)
            }
            for i, obj in enumerate(objects):
                b = obj["box"]
                if (
                    abs(center(b)[0] - x) < max(0.35 * w, h)
                    and box_dist(b, (x, y)) < 1.8 * h
                ):
                    hits.add(("surface", i))
            return hits

        first, second = sites(left), sites(right)
        if any(a[0] == b[0] for a in first - second for b in second - first):
            return True
        if not paths:

            def aligned(box):
                w, h = dimension(box)
                x = center(box)[0]
                return {
                    p
                    for p in map(tuple, thin_contacts())
                    if box_dist(box, p) <= max(14, min(32, h))
                    and abs(x - p[0]) < max(0.25 * w, 0.42 * h)
                }

            a, b = aligned(left), aligned(right)
            if a - b and b - a:
                return True
        # One caption may genuinely be disconnected. Only separate it if
        # several neighboring labels demonstrate the same centered layout.
        box = union([left, right])
        h = dimension(box)[1]
        if (
            bool(first) == bool(second)
            or right[0] - left[2] < 0.60 * h
            or not centered(left if first else right)
            or centered(box)
        ):
            return False
        neighbors = [
            row["box"]
            for row in lines
            if row["text"]
            and not contains(box, center(row["box"]))
            and abs(center(row["box"])[1] - center(box)[1]) <= 0.7 * h
            and 0.75 * h < dimension(row["box"])[1] < 1.35 * h
        ]
        return sum(map(centered, neighbors)) >= max(3, 0.8 * len(neighbors))

    return supported


def _separate(rgb, lines, names, supported):
    """Separate only a verified partition of the same visible inscription."""
    candidates = []
    for i, line in enumerate(lines):
        text = line["text"]
        key = token(text)
        if not key or len(key) > 80:
            continue
        listed = any(key.startswith(s) and key[len(s) :] in names for s in names)
        if not listed and (key not in names or len(text.split()) < 2):
            continue
        for boxes, parts in _cuts(rgb, line):
            left, right = boxes
            gap = (right[0] - left[2]) / dimension(line["box"])[1]
            if gap < 0.26:
                continue
            if not (listed and gap >= 0.55) and not supported(*boxes):
                continue
            candidates.append((i, boxes, parts, gap))
            if len(candidates) >= 48:
                break
        if len(candidates) >= 48:
            break
    images = [box for _, boxes, parts, _ in candidates if not parts for box in boxes]
    readings = iter(_read(rgb, images) if images else ())
    changed = defaultdict(list)
    for i, boxes, parts, gap in candidates:
        a, b = parts or (next(readings), next(readings))
        k, j = token(a), token(b)
        if not k or not j or k == j or k + j != token(lines[i]["text"]):
            continue
        if not (k in names and j in names) and (
            k + j not in names or not supported(*boxes)
        ):
            continue
        changed[i].append((boxes, (a, b)))

    out = []
    for i, line in enumerate(lines):
        line.pop("words", None)
        if len(changed[i]) != 1:
            out.append(line)
            continue
        boxes, parts = changed[i][0]
        for box, word in zip(boxes, parts):
            child = dict(
                line, box=box, text=word, separate=True, discovery="separate captions"
            )
            for key in ("tool", "confidence", "transcription"):
                child.pop(key, None)
            out.append(child)
    return out


def review(rgb, layers, regions, groups, paths=(), frames=()):
    """Apply the same grounded names to grouping, tracing and the second pass."""
    names = Counter(token(w) for group in groups for w in group if token(w))
    lines = [dict(r) for r in regions]
    if not names or len(lines) > 180:
        return lines, groups

    @lru_cache(maxsize=1)
    def detector():
        return _contacts(rgb, layers, paths, frames, lines)

    def supported(a, b):
        return detector()(a, b)

    _border_names(rgb, lines, groups)
    _repair(rgb, lines, names)
    lines = _separate(rgb, lines, names, supported)
    visible = defaultdict(list)
    for line in lines:
        key = token(line["text"])
        if key and key not in ("?", "-"):
            visible[key].append(line)

    corrected = []
    for group in groups:
        updated = []
        for name in group:
            key = token(name)
            if names[key] != 1 or key in visible:
                updated.append(name)
                continue
            # Never let a shorter overview spelling undo an independently
            # verified word. A shared prefix or repeated site is ambiguous.
            replacements = [
                row
                for k, rows in visible.items()
                for row in rows
                if k not in names
                and (
                    (_longer(key, k) and len(row["text"].split()) == 1)
                    or ("&amp;" in name and token(name.replace("&amp;", "&")) == k)
                )
                and (
                    row["kind"] == "native"
                    or row.get("discovery")
                    in ("verified extent", "verified punctuation")
                    or (
                        token(row.get("tool", "")) == k
                        and min(row.get("confidence") or [0]) > 0.68
                    )
                )
            ]
            if len(replacements) == 1:
                updated.append(replacements[0]["text"])
                continue
            # The overview can fuse labels even if the detector kept
            # their crops apart. Two separately supported sites are needed.
            choices = []
            for k in range(1, len(key)):
                a, b = visible.get(key[:k], ()), visible.get(key[k:], ())
                if len(a) != 1 or len(b) != 1 or a[0] is b[0]:
                    continue
                left, right = a[0], b[0]
                lbox, rbox = left["box"], right["box"]
                h = max(dimension(lbox)[1], dimension(rbox)[1])
                offset = abs(center(lbox)[1] - center(rbox)[1])
                if (
                    not (0.12 if offset > 0.5 * h else 0.26) * h
                    <= rbox[0] - lbox[2]
                    <= 2.6 * h
                    or offset > 1.2 * h
                    or not supported(lbox, rbox)
                ):
                    continue
                choices.append((left, right))
            if len(choices) == 1:
                for part in choices[0]:
                    part["separate"] = True
                    if token(part["text"]) not in names:
                        updated.append(part["text"])
            else:
                updated.append(name)
        corrected.append(updated)
    return lines, corrected
