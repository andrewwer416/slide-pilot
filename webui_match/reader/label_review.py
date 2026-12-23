"""Verify the extents of printed names before registering connector sites."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import anchors, caption_strips, geometry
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


def _printed_prefix(line, names):
    """A much longer word requires a full reading inside the original box."""
    part = line["text"]
    word = line.get("tool", "")
    a, b = token(part), token(word)
    return (
        part.isalpha()
        and word.isalpha()
        and 4 <= len(a) < len(b) <= 64
        and b.startswith(a)
        and not _longer(a, b)
        and names.get(a) == 1
        and b not in names
        and min(line.get("confidence") or [0]) >= 0.80
    )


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
        if _printed_prefix(line, names):
            # A short model observation can omit most of a word. Keep
            # the crop fixed so we cannot collect a neighboring label.
            jobs.append((line, box))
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
        if (
            _printed_prefix(line, names)
            and word.isalpha()
            and key == token(line["tool"])
        ):
            line.update(text=word, discovery="verified extent", printed_prefix=prior)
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


def _short_names(rgb, lines, groups):
    """Resolve skipped, compact legends or node identifiers from their crops.

    A missing node can change which wires appear to meet. Require a unique
    location and stable letters with different margins. For repeated
    indexed symbols, check the full series before admitting new sites.
    """
    from . import second_read

    names = defaultdict(list)
    for group in groups:
        for name in group:
            names[token(name)].append(name)
    seen = {token(row["text"]) for row in lines}
    wanted = {
        k: values[0]
        for k, values in names.items()
        if k not in seen
        and len(values) == 1
        and 0 < len(k) <= 4
        and values[0].isascii()
        and values[0].isalnum()
    }
    if not 1 <= len(wanted) <= 24:
        return
    crops = []
    for row in lines:
        if row["kind"] != "visual" or row["text"]:
            continue
        w, h = dimension(row["box"])
        if 8 <= h <= 114 and max(6, h * 0.2) <= w <= 4.4 * h:
            crops.append(row)
    if not 1 <= len(crops) <= 72:
        return
    indexed = defaultdict(set)
    for k in names:
        if len(k) >= 2 and k[0].isalpha() and k[1:].isdigit():
            indexed[k[0]].add(k)
    series = {k for members in indexed.values() if len(members) >= 3 for k in members}
    possible = defaultdict(list)
    for row, (word, scores) in zip(
        crops, printmap.read(rgb, [v["box"] for v in crops])
    ):
        k = token(word)
        if k not in wanted or not word.isalnum() or not scores:
            continue
        if min(scores) < 0.67 or np.mean(scores) < 0.80:
            continue
        if k not in series and (min(scores) < 0.77 or np.mean(scores) < 0.82):
            continue
        if len(k) == 1 and word != wanted[k]:
            continue
        other = token(row.get("tool", ""))
        if other in names and other != k and min(row.get("confidence") or [0]) >= 0.72:
            continue
        if k in ("1", "i", "l", "0", "o") and k != other:
            continue
        possible[k].append(row)
    if len(possible) > 16:
        return
    confirmed = {}
    for k, sites in possible.items():
        if len(sites) != 1:
            continue
        row = sites[0]
        votes = Counter(w for w, _ in second_read.read(rgb, row["box"]))
        if any(w in names and w != k and n > 1 for w, n in votes.items()):
            continue
        if votes[k] >= 5:
            confirmed[k] = row
        elif k in series and votes[k] >= 2:
            # Subscripts can sit just below a tight detector box.
            x, y, u, b = row["box"]
            extra = round((b - y) / 4)
            taller = [x, max(0, y - extra), u, min(len(rgb), b + extra)]
            more = Counter(w for w, _ in second_read.read(rgb, taller))
            if more[k] >= 4 and not any(w in names and w != k for w in more):
                confirmed[k] = row
    if series - seen - confirmed.keys():
        return
    for k, row in confirmed.items():
        row.update(text=wanted[k], discovery="verified print")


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


def _cuts(rgb, line, narrow=False):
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
        if len(words) >= 2 or not narrow:
            return
    ink = _ink(rgb, b)
    for i in np.flatnonzero(
        np.diff(ink) >= (max(3, h * 0.17) if narrow else max(4, h * 0.30))
    ):
        a, c = int(ink[i]) + 1, int(ink[i + 1])
        if min(a - x, r - c) >= 0.45 * h:
            yield [[x, y, a, t], [c, y, r, t]], None


def _shared_rim(rgb, left, right):
    """Detect the continuous edge above or below a single picture caption.

    A photograph can have many short paths that terminate at its border.
    Check the pixels through the space between the words even when the
    object mask picked up only a few small pieces of the photograph.
    """
    x, top, u, bot = union([left, right])
    h = bot - top
    if not 6 <= h <= 110 or u - x < 2 * h or right[0] - left[2] >= 0.75 * h:
        return False
    # Require the same edge on the two words and through the middle.
    # A pair of adjacent pictures separated by paper fails this test.
    middle = slice(max(0, left[2] - x - 2), min(u - x, right[0] - x + 2))
    for edge, sign in ((top, -1), (bot, 1)):
        ys = edge + sign * np.arange(1, round(1.65 * h) + 3)
        ys = ys[(ys >= 0) & (ys < len(rgb))]
        if len(ys) < 5:
            continue
        band = rgb[ys, x:u].astype(np.int16)
        delta = band[4:] - band[:-4]
        on = np.max(np.abs(delta), axis=2) >= 52
        for row in np.flatnonzero(on.mean(axis=1) >= 0.92):
            if not on[row, middle].all():
                continue
            if np.max(np.abs(np.median(delta[row], axis=0))) >= 48:
                return True
    return False


def _offset_tips(left, right, tips, lines, fields):
    """Learn spacing from other terminals on a row with no visible rim.

    A wide background can extend well beyond the caption baseline.
    Keep the two putative word centers out of the spacing estimate.
    """
    box = union([left, right])
    h = dimension(box)[1]
    y = center(box)[1]
    if (
        not h
        or len(tips) > 128
        or not any(
            contains(f, center(left)) and contains(f, center(right)) for f in fields
        )
    ):
        return False

    def distances(span):
        cx, _ = center(span)
        return [
            abs(v - y)
            for u, v in tips
            if abs(u - cx) <= 0.8 * h and 1.25 * h <= abs(v - y) <= 3.25 * h
        ]

    a, b = distances(left), distances(right)
    if len(a) != 1 or len(b) != 1 or abs(a[0] - b[0]) > 0.55 * h:
        return False
    votes = 0
    for r in lines:
        other = r["box"]
        if (
            not r["text"]
            or contains(box, center(other))
            or abs(center(other)[1] - y) > 0.5 * h
        ):
            continue
        offsets = distances(other)
        if len(offsets) == 1 and max(abs(offsets[0] - d) for d in a + b) <= 0.6 * h:
            votes += 1
    return votes >= 3 and abs(center(left)[0] - center(right)[0]) > 2 * h


def _contacts(rgb, layers, paths, frames, lines, fields=(), landings=()):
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

    strip_tips = tips + list(landings)

    def supported(left, right, center_limit=None):
        if landings and caption_strips.single_contact(fields, left, right, landings):
            # The segmenter can see ticks inside a strip as terminals.
            # Preserve the name centered over one real incoming shaft.
            return False
        if fields and caption_strips.distinct(
            fields, left, right, strip_tips, lines, center_limit
        ):
            return True
        if fields and not landings and _offset_tips(left, right, tips, lines, fields):
            return True
        if center_limit is not None:
            return False
        if _shared_rim(rgb, left, right):
            return False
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


def _separate(rgb, lines, names, supported, fields=(), flat=None):
    """Separate only a verified partition of the same visible inscription."""
    candidates = []
    inscriptions = {}
    for i, line in enumerate(lines):
        text = line["text"]
        strip = any(contains(field, center(line["box"])) for field in fields)
        # The chip transcription can omit a word or reverse two words.
        # Keep a second whole-line reading for comparison with both crops.
        sources = {token(text)}
        if strip and min(line.get("confidence") or [0]) >= 0.62:
            sources.add(token(line.get("tool", "")))
        sources = {s for s in sources if 0 < len(s) <= 80}
        if not sources:
            continue
        inscriptions[i] = sources
        listed = any(
            s.startswith(n) and s[len(n) :] in names for s in sources for n in names
        )
        if (
            not strip
            and not listed
            and (token(text) not in names or len(text.split()) < 2)
        ):
            continue
        if strip and not any(
            s in names
            or any(s.startswith(n) or s.endswith(n) for n in names)
            or any(s[j:] + s[:j] in names for j in range(2, len(s) - 1))
            for s in sources
        ):
            continue
        for boxes, parts in _cuts(flat if strip else rgb, line, strip):
            left, right = boxes
            gap = (right[0] - left[2]) / dimension(line["box"])[1]
            if gap < (0.13 if strip else 0.26):
                continue
            if not (listed and gap >= 0.55) and not supported(*boxes):
                continue
            candidates.append((i, boxes, parts, gap))
            if len(candidates) >= 48:
                break
        if len(candidates) >= 48:
            break
    images = [box for _, boxes, parts, _ in candidates if not parts for box in boxes]
    readings = _read(rgb, images) if images else []
    if fields and images:
        # Extracting the individual words can be harder than reading the
        # whole line. Retain both attempts until their union is checked.
        normalized = _read(flat, images)
    else:
        normalized = readings
    variants = iter(zip(readings, normalized))
    changed = defaultdict(list)
    for i, boxes, parts, gap in candidates:
        pairs = [parts] if parts else list(zip(next(variants), next(variants)))
        possibilities = {}
        for a, b in pairs:
            k, j = token(a), token(b)
            if k and j and k != j and k + j in inscriptions[i]:
                possibilities.setdefault((k, j), (a, b))
        if len(possibilities) != 1:
            continue
        (k, j), (a, b) = next(iter(possibilities.items()))
        line = lines[i]
        source = k + j
        if not (k in names and j in names):
            if source in names:
                if not supported(*boxes):
                    continue
            elif names.get(j + k) == 1:
                if min(len(k), len(j)) < 2 or not supported(*boxes, center_limit=1):
                    continue
            else:
                # The overview missed one caption. Both independently
                # read words and two distinct centered landings are needed.
                if not (
                    names[k] + names[j] == 1
                    and min(len(k), len(j)) >= 3
                    and any(
                        [token(p) for p in value.split()] == [k, j]
                        for value in (line["text"], line.get("tool", ""))
                    )
                    and (
                        line["kind"] == "native"
                        or token(line.get("tool", "")) == source
                    )
                    and supported(*boxes, center_limit=1)
                ):
                    continue
        if not (k in names and j in names) and (
            k.isdecimal()
            or j.isdecimal()
            or (
                len(k) >= 3
                and len(j) == 1
                and b.isalpha()
                and source in names
                and gap < 0.55
            )
        ):
            # A trailing letter or number is often part of the identifier.
            # Edges inside a nearby illustration can resemble a second lead.
            continue
        if any(contains(field, center(line["box"])) for field in fields):
            # Some fonts leave as much room inside a word as between words.
            # A recognizer can reproduce a string even if cut mid-syllable.
            # Prefer a real word boundary whenever one was observed.
            breaks = set()
            for value in (line["text"], line.get("tool", "")):
                if token(value) == source:
                    words = value.split()
                    breaks.update(
                        token(" ".join(words[:t])) for t in range(1, len(words))
                    )
            if not (k in names and j in names) and (
                k not in breaks if breaks else gap < 0.26
            ):
                continue
        # A tick between words can create two gaps reading the same pair.
        # Keep one physical split per distinct partition of the text.
        key = (k, j)
        if not any(part == key for part, _, _ in changed[i]):
            changed[i].append((key, boxes, (a, b)))

    out = []
    joined = defaultdict(list)
    for i, line in enumerate(lines):
        line.pop("words", None)
        partitions = changed[i]
        if len(partitions) > 1 and fields:
            # Two real spaces may flank a middle word. Only assign it if
            # exactly one partition centers both captions on the arrivals.
            partitions = [v for v in partitions if supported(*v[1], center_limit=0.59)]
        if len(partitions) != 1:
            out.append(line)
            continue
        (k, j), boxes, parts = partitions[0]
        if k + j not in names and j + k not in names and names[k] + names[j] == 1:
            joined[k if k in names else j].append(parts)
        for box, word in zip(boxes, parts):
            child = dict(
                line, box=box, text=word, separate=True, discovery="separate captions"
            )
            for key in ("tool", "confidence", "transcription"):
                child.pop(key, None)
            out.append(child)
    return out, joined


def _independent_sites(rgb, line, boxes, ends, peers, height):
    """Test a word boundary against the final contacts, including the far rim."""

    def centered(x, span):
        return span[0] <= x <= span[2] and abs(x - center(span)[0]) <= 0.65 * height

    owners = []
    for x, _ in ends:
        hits = [i for i, box in enumerate(boxes) if centered(x, box)]
        if len(hits) != 1:
            return
        owners.append(hits[0])
    if len(set(owners)) == 2:
        return owners

    # An unconnected word can still have a short, broken lead. Locate the
    # edge from other contacts, never by extrapolating the proposed line.
    other = boxes[1 - owners[0]]
    x, top, right, bottom = line["box"]
    above = [v for _, v in peers if v < top]
    below = [v for _, v in peers if v > bottom]
    if min(len(above), len(below)) >= 2 and max(np.ptp(above), np.ptp(below)) <= height:
        # A diagonal can leave the text crop almost immediately. Give the
        # shaft room on both sides but keep its contact inside the word.
        upper = round(float(np.median(above)))
        lower = round(float(np.median(below)))
        pad = lower - upper
        field = [max(0, x - pad), upper, min(rgb.shape[1], right + pad), lower]
        for u, v in caption_strips.arrivals(rgb, [field]):
            if centered(u, other) and all((y < top) != (v < top) for _, y in ends):
                return owners

    # For a one-sided row require the measured rim as well as a wider
    # space than an ordinary word gap. Use the typical letter height of
    # the row so a descender in one word cannot hide the gap.
    approaches = line.get("approaches")
    if (
        approaches
        and boxes[1][0] - boxes[0][2] >= 0.65 * height
        and all(centered(u, boxes[owners[0]]) for u, _ in approaches)
        and len(peers) >= 4
        and all(
            (y < top) == (peers[0][1] < top) for _, y in peers + ends + list(approaches)
        )
    ):
        return owners


def check_landings(rgb, lines, rows):
    """Revisit fused gradient labels after tracing. Never create a new path."""
    contacts = defaultdict(list)
    for row in rows:
        j = row.get("b")
        if (
            j is not None
            and lines[j].get("gradient")
            and lines[j].get("role") == "dest"
        ):
            contacts[j].append(row)
    if not 4 <= len(contacts) <= 48:
        return
    boxes_before = {j: lines[j]["box"] for j in contacts}
    visible = {token(r["text"]) for r in lines}
    for j, routes in contacts.items():
        line = lines[j]
        words = line["text"].split()
        if (
            len(words) != 2
            or not all(len(s) >= 3 and s.isalpha() for s in words)
            or line.get("separate")
            or any(
                len(r.get("ends") or ()) != 2
                or r.get("bridges")
                or r.get("gap")
                or r.get("unmarked_fork")
                for r in routes
            )
            or len(set(map(token, words))) < 2
            or any(token(w) in visible for w in words)
        ):
            continue
        box = line["box"]
        x, y = center(box)
        h = dimension(box)[1]
        ends = [r["ends"][1] for r in routes]
        if not all(
            abs(u - x) > 1.2 * h and abs(v - y) < 3.5 * h and not box[1] <= v <= box[3]
            for u, v in ends
        ):
            continue

        peers = []
        heights = []
        for k, group in contacts.items():
            b = boxes_before[k]
            cx, cy = center(b)
            if (
                k == j
                or abs(cy - y) > 0.65 * h
                or not 0.6 * h <= dimension(b)[1] <= 1.5 * h
            ):
                continue
            heights.append(dimension(b)[1])
            # One vote per distinct caption, even on a shared branch.
            if len(group[0].get("ends") or ()) == 2:
                u, v = group[0]["ends"][1]
                if abs(u - cx) <= 0.65 * h and abs(v - cy) <= 3.5 * h:
                    peers.append((u, v))
        if len(peers) < max(3, 0.75 * len(heights)):
            continue
        height = float(np.median(heights))
        options = []
        for boxes, _ in _cuts(rgb, line, narrow=True):
            if boxes[1][0] - boxes[0][2] < 0.35 * height:
                continue
            owners = _independent_sites(rgb, line, boxes, ends, peers, height)
            if owners:
                options.append((boxes, owners))
                if len(options) > 1:
                    break
        if len(options) != 1:
            continue
        boxes, owners = options[0]
        if list(map(token, _read(rgb, boxes))) != list(map(token, words)):
            continue
        visible.update(map(token, words))
        ids = [j, len(lines)]
        for i, (word, span) in enumerate(zip(words, boxes)):
            part = dict(
                line,
                text=word,
                ref=word,
                box=span,
                separate=True,
                discovery="separate captions",
            )
            for key in ("tool", "confidence", "transcription", "words"):
                part.pop(key, None)
            if part.get("approaches"):
                part["approaches"] = sorted(
                    caption_strips.aligned(part["strip"], span, part["approaches"])
                )
            if i:
                lines.append(part)
            else:
                lines[j] = part
        for row, owner in zip(routes, owners):
            row["b"] = ids[owner]


def _one_node(outlines, left, right):
    """An angled border can look like two wires ending above adjacent words."""
    box = union([left, right])
    w, h = dimension(box)
    if right[0] - left[2] > h:
        return False
    x, y = center(box)
    for frame in outlines:
        width, height = dimension(frame.box)
        u, v = center(frame.box)
        # The whole caption must be centered inside one compact shape.
        # Wide panels and background frames can contain separate nodes.
        if (
            w <= width <= 3 * w
            and 1.6 * h <= height <= 8 * h
            and abs(x - u) <= 0.65 * h
            and abs(y - v) <= 0.65 * h
            and frame.has(center(left))
            and frame.has(center(right))
        ):
            return True
    return False


def review(
    rgb, layers, regions, groups, paths=(), frames=(), page=None, *, outlines=()
):
    """Apply the same grounded names to grouping, tracing and the second pass."""
    names = Counter(token(w) for group in groups for w in group if token(w))
    lines = [dict(r) for r in regions]
    if not names or len(lines) > 180:
        return lines, groups

    bands = caption_strips.find(rgb, lines)
    fields = bands + caption_strips.backgrounds(rgb, lines, bands)
    landings = sorted(set(caption_strips.arrivals(rgb, bands)))

    @lru_cache(maxsize=1)
    def detector():
        return _contacts(rgb, layers, paths, frames, lines, fields, landings)

    def supported(a, b, center_limit=None):
        if outlines and _one_node(outlines, a, b):
            return False
        return detector()(a, b, center_limit)

    _border_names(rgb, lines, groups)
    _short_names(rgb, lines, groups)
    _repair(rgb, lines, names)
    flat = None
    if fields:
        flat = caption_strips.neutral(rgb, fields)
        caption_strips.reread(rgb, flat, fields, lines, names, page, _extent, _longer)
        caption_strips.restore_pair(
            rgb, flat, bands, landings, lines, names, groups, page
        )
        caption_strips.restore_missing(
            rgb, flat, bands, landings, lines, names, page, _extent, _longer
        )
    lines, joined = _separate(rgb, lines, names, supported, fields, flat)
    caption_strips.place(lines, bands, landings)
    visible = defaultdict(list)
    for line in lines:
        key = token(line["text"])
        if key and key not in ("?", "-"):
            if any(contains(field, center(line["box"])) for field in fields):
                line["gradient"] = True
            visible[key].append(line)

    corrected = []
    for group in groups:
        updated = []
        for name in group:
            key = token(name)
            if len(joined[key]) == 1 and all(
                len(visible[token(t)]) == 1 for t in joined[key][0]
            ):
                updated.extend(joined[key][0])
                continue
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
                    or row.get("printed_prefix") == key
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
                reverse = left["box"][0] > right["box"][0]
                if reverse:
                    # Keep the physical reading order. Require two actual
                    # sites on one strip when the inventory order disagrees.
                    if min(k, len(key) - k) < 2:
                        continue
                    left, right = right, left
                lbox, rbox = left["box"], right["box"]
                h = max(dimension(lbox)[1], dimension(rbox)[1])
                offset = abs(center(lbox)[1] - center(rbox)[1])
                split = left.get("separate") and right.get("separate")
                if (
                    not (0.12 if split or offset > 0.5 * h else 0.26) * h
                    <= rbox[0] - lbox[2]
                    <= 2.6 * h
                    or offset > 1.2 * h
                    or not supported(lbox, rbox, center_limit=1 if reverse else None)
                ):
                    continue
                choices.append((left, right))
            if len(choices) == 1:
                for part in choices[0]:
                    part["separate"] = True
                    if token(part["text"]) not in names:
                        updated.append(part["text"])
            else:
                updated.append(caption_strips.surviving(name, visible) or name)
        corrected.append(updated)
    return lines, corrected
