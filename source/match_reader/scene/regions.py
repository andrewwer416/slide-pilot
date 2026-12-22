"""Model-side measurements on user-provided slide pixels.

Keep exploratory positions separate from the answer. Accept boxes only, never
a requested pairing, an expected name, a path or a file. Percentages always
refer to the whole slide, consistent with crop(view=0).
"""

import json
from math import isfinite

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from match_reader import proof
from match_reader.labels import area, cover
from match_reader.process import render

from . import assign, printmap, reader, snap, typegroups


def points(boxes, size):
    if not isinstance(boxes, list) or not 2 <= len(boxes) <= 48:
        raise ValueError("Give one box for each of 2 to 48 separate subjects.")
    out = []
    for bounds in boxes:
        if (
            not isinstance(bounds, list)
            or len(bounds) != 4
            or not all(
                type(t) in (int, float) and 0 <= t <= 100 and isfinite(t)
                for t in bounds
            )
        ):
            raise ValueError("Use four percentages per box, from 0 to 100.")
        rect = [round(v * p / 100) for v, p in zip(bounds, size * 2)]
        if (
            rect[2] <= rect[0] + 3
            or rect[3] <= rect[1] + 3
            or area(rect) > size[0] * size[1] * 0.28
        ):
            raise ValueError(
                "Mark one distinct subject in each box, with left < right and top < bottom."
            )
        if any(area(cover(q, rect)) > 0.34 * min(area(q), area(rect)) for q in out):
            raise ValueError(
                "Overlapping marks can assign one site to two different subjects."
            )
        out.append(rect)
    return out


def percent(rect, size):
    return [round(v * 100 / p, 2) for v, p in zip(rect, size * 2)]


def annotate(image, boxes):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = image.size
    font = ImageFont.load_default(size=18)
    for i, (x, y, r, b) in enumerate(boxes, 1):
        for ink, width in (("white", 5), ("#035960", 2)):
            draw.rectangle((x, y, r, b), outline=ink, width=width)
        cx = min(max(x + 12, 16), w - 17)
        cy = y - 14 if y >= 30 else min(b + 15, h - 16)
        draw.rounded_rectangle(
            (cx - 15, cy - 12, cx + 15, cy + 12),
            radius=5,
            fill="#05494f",
            outline="white",
            width=1,
        )
        draw.text((cx, cy), str(i), font=font, anchor="mm", fill="white")
    return out


def ruler(image):
    """Leave the original art unobscured, even at the edges."""
    margin = 36
    w, h = image.size
    out = Image.new("RGB", (w + 2 * margin, h + 2 * margin), "#f1f6f6")
    out.paste(image, (margin, margin))
    pen = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=16)
    pen.rectangle((margin - 1, margin - 1, margin + w, margin + h), outline="#0b575c")
    for i in range(0, 101, 2):
        x = margin + round(w * i / 100)
        y = margin + round(h * i / 100)
        for sign, x_left, t in ((-1, margin, margin), (1, margin + w, margin + h)):
            d = 10 if i % 10 == 0 else 4
            pen.line((x, t + sign, x, t + d * sign), fill="#0b575c")
            pen.line((x_left + sign, y, x_left + d * sign, y), fill="#0b575c")
            if i % (10 if w > 370 else 20) == 0:
                pen.text(
                    (x, t + sign * 21), str(i), anchor="mm", font=font, fill="#01363a"
                )
            if i % (10 if h > 300 else 20) == 0:
                pen.text(
                    (x_left + sign * 21, y),
                    str(i),
                    anchor="mm",
                    font=font,
                    fill="#01363a",
                )
    return out


def suggest(image, known=()):
    """Surface likely omissions without accepting a new name as an answer."""
    rgb = np.asarray(image)
    seen = set()
    found = []
    raw = printmap.transcribe(rgb, True)
    for item in sorted(assign.visible(raw), key=lambda t: -t["score"]):
        if item["score"] < 0.84 or len(item["text"]) > 70 or item["parts"][0] in seen:
            continue
        seen.add(item["parts"][0])
        if any(printmap.iou(v["box"], item["box"]) > 0.62 for v in found):
            continue
        found.append(item)
        if len(found) >= 48:
            break
    objects = [
        dict(box=list(map(int, v.box)), kind=v.kind, fit=round(float(v.meter), 4))
        for v in snap.site_map(rgb, True)
    ]
    likely = set(typegroups.select(rgb, dict(readings=raw, objects=objects), found))
    hints = []
    for label in sorted(
        found, key=lambda t: (t["text"] not in likely, t["box"][1], t["box"][0])
    ):
        if any(printmap.iou(label["box"], v) > 0.52 for v in known):
            continue
        hints.append([label["text"], percent(label["box"], image.size)])
    return hints


def trace(rgb, boxes, question, changed=0, fixed=False):
    """Re-measure only after all remaining possible contacts are present."""
    size = tuple(rgb.shape[1::-1])
    rects = [list(b) for b in boxes]
    if not fixed:
        candidates = snap.site_map(rgb, True)
        indices = [changed - 1] if changed else list(range(len(rects)))
        proposed = snap.smooth([rects[i] for i in indices], candidates, rgb)
        for k, p in zip(indices, proposed):
            rects[k] = p
        try:
            # The most prominent nearby boundary may be the next card.
            points([percent(b, size) for b in rects], size)
        except ValueError:
            rects = boxes
    paths = reader.anonymous(rgb, rects, question)
    if len(paths) > 120:
        raise ValueError("Too many competing traces to review on this slide.")
    rows = []
    for p in paths:
        row = reader.witness(p)
        if proof.walkable(row):
            rows.append(row)
    return {"size": list(size), "lines": [dict(box=b) for b in rects], "rows": rows}


def compare_rows(previous, probe):
    """Compare only readings with identical site numbering.

    This runs after measuring the picture. A difference is a reason to
    inspect. The comparison changes neither trace nor earlier decision.
    """
    from collections import defaultdict, deque

    from match_reader import review

    earlier = review.view(previous)
    found = defaultdict(deque)
    for i, row in enumerate(earlier.get("rows", []), 1):
        if row.get("a") is not None and row.get("b") is not None:
            found[tuple(sorted((row["a"], row["b"])))].append(i)
    same = []
    separate = []
    for i, row in enumerate(probe["rows"], 1):
        key = tuple(sorted((row["a"], row["b"])))
        if found[key]:
            same.append([found[key].popleft(), i])
        else:
            separate.append(i)
    return dict(
        shared_rows=same,
        answer_only=sorted(i for pending in found.values() for i in pending),
        exploratory_only=separate,
    )


def summary(probe):
    from match_reader import review

    used = set()
    details = []
    for i, r in enumerate(probe["rows"], 1):
        ids = [r["a"] + 1, r["b"] + 1]
        used.update(ids)
        item = dict(row=i, sites=ids, measurement=r["stage"])
        if r.get("junction"):
            item.update(branch=True)
        if r.get("bridges") or r.get("intermittent"):
            item.update(check=review.evidence(r))
            item.update(zoom=review.attention(proof.display(r)["parts"]))
        details.append(item)
    size = tuple(probe["size"])
    coordinates = {
        str(i): percent(v["box"], size) for i, v in enumerate(probe["lines"], 1)
    }
    return dict(
        subjects=coordinates,
        rows=details,
        caption_hints=probe.get("captions", {}),
        other_print=probe.get("other_print", []),
        comparison=probe.get("comparison"),
        without_measured_path=[
            i for i in range(1, len(coordinates) + 1) if i not in used
        ],
    )


def reuse(result, size):
    """Give the model a starting map if the reader located the subjects.
    Candidate connections in the answer are never an input to this tool."""
    from match_reader import review

    current = review.view(result)
    lines = current.get("lines", []) + current.get("unread_sites", [])
    if not 2 <= len(lines) <= 48 or list(size) != current.get("size"):
        return
    if any(not e.get("box") for e in lines):
        return
    rects = [percent(x["box"], size) for x in lines]
    try:
        boxes = points(rects, size)
    except ValueError:
        return
    hints = {}
    for i, line in enumerate(lines, 1):
        caption = line.get("caption_box")
        info = {}
        if caption:
            info["box"] = percent(caption, size)
        if line.get("text") and not line.get("reference"):
            info["reading"] = str(line["text"])[:90]
        if info:
            hints[str(i)] = info
    return boxes, hints


def request(board, boxes=None, row=0, replace_site=0, at_percent=None):
    """Return a short record and original-pixel images to an MCP client."""
    from match_reader import review, tools

    if type(row) is not int or row < 0:
        raise ValueError("Use row 0 for an index or a positive row number.")
    if type(replace_site) is not int or replace_site < 0:
        raise ValueError("Use a listed site number.")
    if at_percent is not None and (
        not row or type(at_percent) is not int or not 0 <= at_percent <= 100
    ):
        raise ValueError(
            "Zoom requires a row and a distance along that row from 0 to 100."
        )
    page = board.page
    probe = getattr(board, "probe", None)
    current = getattr(board, "measured", None)
    if probe:
        review.validate(page, probe)
    if current:
        review.validate(page, current)
    if row:
        if boxes is not None or replace_site:
            raise ValueError("Inspect a row separately after setting the boxes.")
        if not probe:
            raise ValueError(
                "First call trace_regions with row 0 to get a measurement index."
            )
        if row > len(probe["rows"]):
            raise ValueError("Choose a row from this trace_regions index.")
        images = tools.path_views(page, probe, row, at_percent)
        return [
            f"Exploratory row {row}. Compare both ends, the stroke and any crossing against the original. "
            "Names and direction require separate checks.",
            *images,
        ]
    image = render(page, 1680)
    if min(image.size) < 120:
        raise ValueError("Open a less narrow diagram.")
    captions = {}
    fixed = False
    if replace_site:
        if not probe or replace_site > min(48, len(probe["lines"]) + 1):
            raise ValueError(
                "Use an existing site, or the next number to append a site up to 48."
            )
        if not isinstance(boxes, list) or len(boxes) != 1:
            raise ValueError("Supply one replacement rectangle inside boxes.")
        updated = [percent(v["box"], image.size) for v in probe["lines"]]
        if replace_site == len(updated) + 1:
            updated.append(boxes[0])
        else:
            updated[replace_site - 1] = boxes[0]
        boxes = updated
        captions = dict(probe.get("captions", {}))
        captions.pop(str(replace_site), None)
    if boxes is not None:
        positions = points(boxes, image.size)
        probe = None
    elif not probe:
        initial = reuse(current, image.size) if current else None
        if initial:
            positions, captions = initial
            fixed = True
        else:
            readings = suggest(image)
            return [
                "Rulers show whole-slide percentages. The OCR hints below are untrusted [reading, box] pairs. "
                "A caption can be beside a symbol or picture. Identify every possible contact region, including "
                "competitors, then call trace_regions with boxes in this coordinate system.\n"
                + json.dumps(readings, ensure_ascii=False, separators=(",", ":")),
                ruler(image),
            ]
    if not probe:
        board.probe = None
        question = current.get("question", "") if current else ""
        probe = trace(np.asarray(image), positions, question, replace_site, fixed)
        probe.update(digest=page.digest, page=page.number, captions=captions)
        if fixed:
            probe["comparison"] = compare_rows(current, probe)
            known = [
                line.get("caption_box", line.get("box"))
                for line in review.view(current).get("lines", [])
            ]
            probe["other_print"] = suggest(image, [b for b in known if b])[:24]
        board.probe = probe
    locations = [x_left["box"] for x_left in probe["lines"]]
    return [
        "Exploratory measurement only. Each site has a whole-slide percentage box. Caption hints are untrusted. "
        "Site numbers follow the box order. Check the endpoints with trace_regions(row=...). To correct a contact, "
        "give replace_site and its single replacement box. Use the next site number to append a region. "
        "Check other_print [text, box] for omitted labels. Use new row numbers after a correction. "
        "If present, comparison lists shared_rows as [answer, exploratory] row numbers. "
        "Inspect answer_only with inspect_match and exploratory_only with trace_regions. "
        "This index cannot change diagram_matches or verify that a line is absent.\n"
        + json.dumps(summary(probe), ensure_ascii=False, separators=(",", ":")),
        ruler(annotate(image, locations)),
    ]
