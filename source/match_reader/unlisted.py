"""Check printed names that were absent from an overview.

The structure supplies locations to test. Text always comes from the slide
or a transcription of the local crop. Neither position nor elimination may
supply a missing word.
"""

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from statistics import median

from . import survey
from .inventory import token
from .labels import center, dimension, union


def fold(s):
    """Compare noisy glyphs. Never use folded text as the answer."""
    text = unicodedata.normalize("NFKD", survey.printed(s))
    return "".join(c for c in text if not unicodedata.combining(c)).translate(
        str.maketrans({"0": "o", "$": "s"})
    )


def nearby(v):
    text = v.get("text") or ""
    if not text or len(text) > 70 or not any(c.isalnum() for c in text):
        return False
    if v.get("kind") == "native":
        return True
    a, b = fold(text), fold(v.get("tool") or "")
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    # Don't accept an OCR discrepancy in an identifier's number.
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.71


def centered(frame, v):
    x, y = center(frame.box)
    p, q = center(v["box"])
    w, h = dimension(frame.box)
    return abs(p - x) <= w * 0.14 and abs(q - y) <= h * 0.22


def caption(frame, parts, height):
    """One compact label may be typeset over several centered rows."""
    parts = sorted(parts, key=lambda v: v["box"][1])
    if not 1 <= len(parts) <= 3:
        return
    if sum(":" in v["text"] for v in parts) >= 2:
        return
    if len(parts) > 1 and any(len(v["text"].split()) > 4 for v in parts):
        return
    boxes = [v["box"] for v in parts]
    if not all(0.48 * height <= dimension(b)[1] <= 2.05 * height for b in boxes):
        return
    if any(
        not -0.18 * height <= b[1] - a[3] < height
        or abs(center(a)[0] - center(b)[0]) > height
        for a, b in zip(boxes, boxes[1:])
    ):
        return
    box = list(union(boxes))
    w, h = dimension(box)
    a, b = dimension(frame.box)
    if w > a * 1.12 or h > b * 0.94:
        return
    if not centered(frame, dict(box=box)):
        return
    strong = [nearby(v) for v in parts]
    # A short line of a compound label can touch the next row. Check that
    # the local reader actually saw its first glyph and another row agrees.
    if not all(strong):
        if len(strong) < 2 or strong.count(False) > 1:
            return
        u = parts[strong.index(False)]
        ref, tool = fold(u["text"]), fold(u.get("tool") or "")
        if len(ref) != 2 or len(tool) != 1 or not ref.startswith(tool):
            return
    return dict(text=" ".join(v["text"] for v in parts), box=box, kind="visual")


def heading(frame, parts, marked, frames):
    """Require at least two independently named frames with aligned titles."""
    x, y, u, v = frame.box
    w, h = dimension(frame.box)
    anchors = []
    for idx, printed in marked.items():
        f = frames[idx]
        a, b = dimension(f.box)
        if f.shape != frame.shape or not 0.54 < a / w < 2.1 or not 0.52 < b / h < 2:
            continue
        cx, cy = center(printed["box"])
        rx, ry = (cx - f.box[0]) / a, (cy - f.box[1]) / b
        if abs(rx - 0.5) < 0.17 and ry < 0.34:
            anchors.append((rx, ry, dimension(printed["box"])[1]))
    if len(anchors) < 2:
        return
    if max(p[1] for p in anchors) - min(p[1] for p in anchors) > 0.17:
        return
    nx, ny, ht = [median(p[i] for p in anchors) for i in range(3)]
    matches = []
    for row in parts:
        if not nearby(row):
            continue
        a, b = center(row["box"])
        if abs((a - x) / w - nx) > 0.12 or abs((b - y) / h - ny) > 0.11:
            continue
        if 0.64 * ht <= dimension(row["box"])[1] <= 1.48 * ht:
            matches.append(row)
    if (
        len(matches) == 1
        and matches[0]["box"][1] <= min(p["box"][1] for p in parts) + 0.35 * ht
    ):
        return matches[0]


def proposals(frames, lines, loose, subjects, rgb=None):
    if (
        not 2 <= len(subjects) <= 44
        or len(frames) > 76
        or not loose
        or len(loose) > 210
    ):
        return []
    names = set(map(token, subjects))
    if len(names) != len(subjects):
        return []
    marked = {}
    empty = []
    for i, f in enumerate(frames):
        known = [
            v for v in lines if f.has(center(v["box"])) and token(v["text"]) in names
        ]
        if not known:
            empty.append(i)
        elif len(known) == 1:
            marked[i] = known[0]
    if len(marked) < max(2, 0.55 * len(names)):
        return []
    height = median(dimension(v["box"])[1] for v in marked.values())
    pool = []
    for i in empty:
        f = frames[i]
        parts = [v for v in loose if v.get("text") and f.has(center(v["box"]))]
        if not parts:
            continue
        label = heading(f, parts, marked, frames) or caption(f, parts, height)
        if not label and rgb is not None and len(parts) == 1 and centered(f, parts[0]):
            # A small identifier may have included part of the frame.
            # Re-read its own pixels. A competing crop cannot change the ID.
            from . import landmarks, peer_read

            item = parts[0]
            key = token(item["text"])
            if (
                2 <= len(key) <= 14
                and key not in names
                and dimension(item["box"])[0] <= dimension(f.box)[0]
            ):
                found = peer_read.stable(
                    landmarks.glyph_readings(rgb, [item["box"]])[0]
                )
                if found and token(found) == key:
                    label = caption(f, [dict(item, tool=found)], height)
        if not label:
            continue
        name = token(label["text"])
        if not name or name in names:
            continue
        pool.append(dict(label, read="local agreement", role="node", discovery="frame"))
    count = Counter(token(v["text"]) for v in pool)
    out = [v for v in pool if count[token(v["text"])] == 1]
    return out if len(out) <= min(16, 0.6 * len(names)) else []
