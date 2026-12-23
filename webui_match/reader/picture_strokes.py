"""Measure straight connections between printed and unlabelled photographs.

Treat opaque rectangles as obstacles. A question can explicitly identify small
illustrations on the lines as annotations. Even then, require aligned ink at
both ends and up to the obstruction. Keep the hidden part marked for review.
"""

import re
from collections import Counter
from itertools import combinations
from math import dist

import cv2
import numpy as np

from . import blocks, photos, pictographs, sites
from .inventory import token
from .labels import area, center, dimension


def panels(rgb, diff):
    """Find textured frames independently of the color of their connectors."""
    mask = np.uint8(diff > 28)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 480:
        return
    for j, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if min(w, h) < 42 or max(w, h) > 600 or size < 0.52 * w * h:
            continue
        if not photos.texture(rgb[y : y + h, x : x + w]):
            continue
        # A thick arrowhead may extend one side of the apparent rectangle.
        patch = ids[y : y + h, x : x + w] == j
        xx = np.flatnonzero(patch.mean(axis=0) > 0.70)
        yy = np.flatnonzero(patch.mean(axis=1) > 0.70)
        if not len(xx) or not len(yy):
            continue
        a, r = int(xx[0]), int(xx[-1]) + 1
        t, b = int(yy[0]), int(yy[-1]) + 1
        if r - a < 0.83 * w or b - t < 0.83 * h or patch[t:b, a:r].mean() < 0.83:
            yield (x, y, x + w, y + h)
        else:
            yield (x + a, y + t, x + r, y + b)


def inks(rgb, boxes, diff):
    """Collect repeated thin paint samples away from the pictures."""
    mask = np.uint8(diff > 54)
    mask -= cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    for x, y, u, v in boxes:
        mask[max(y - 2, 0) : v + 2, max(x - 2, 0) : u + 2] = 0
    pixels = rgb[mask > 0]
    if not 375 <= len(pixels) <= 0.24 * mask.size:
        return
    bins = pixels.astype(np.int32) // 16
    code = bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]
    counts = np.bincount(code)
    seen = []
    for k in np.argsort(counts)[::-1][:18]:
        if counts[k] < 210 or len(seen) >= 3:
            break
        color = np.median(pixels[code == k], axis=0).astype(int)
        if any(abs(c - color).max() <= 51 for c in seen):
            continue
        seen.append(color)
        ink = cv2.inRange(
            rgb, tuple((color - 58).tolist()), tuple((color + 58).tolist())
        ) & (diff > 35)
        for x, y, u, v in boxes:
            ink[y:v, x:u] = 0
        yield ink


def faces(a, b):
    """Propose the opposed edge centers. Both orientations must face out."""
    for axis in (0, 1):
        p, q = np.array(center(a)), np.array(center(b))
        sign = 1 if p[axis] < q[axis] else -1
        p[axis] = a[axis + 2] if sign > 0 else a[axis]
        q[axis] = b[axis] if sign > 0 else b[axis + 2]
        length = dist(p, q)
        if length >= 48 and sign * (q[axis] - p[axis]) >= max(23, 0.17 * length):
            yield p, q


def measure(ink, p, q, boxes, ends, limit, annotations):
    length = dist(p, q)
    direction = (q - p) / length
    across = np.array([-direction[1], direction[0]])
    steps = np.arange(round(length))
    xy = p + steps[:, None] * direction
    points = xy[:, None, :] + np.arange(-10, 11)[None, :, None] * across
    mask = cv2.remap(ink, np.float32(points), None, cv2.INTER_NEAREST)
    occupied = mask[:, 3:-3].any(axis=1)
    if occupied.mean() < 0.36 or min(occupied[:23].sum(), occupied[-23:].sum()) < 9:
        return
    live = np.ones(len(mask), bool)
    covered = []
    for k, (x, y, u, v) in enumerate(boxes):
        if k in ends:
            continue
        hit = (
            (xy[:, 0] >= x - 3)
            & (xy[:, 0] < u + 3)
            & (xy[:, 1] >= y - 3)
            & (xy[:, 1] < v + 3)
        )
        if hit.sum() < 3:
            continue
        if area(boxes[k]) >= limit or len(covered) >= 2:
            return
        # Aligned ports may be a real intermediate node. Allow crossing
        # only for an explicitly identified, repeated illustration.
        entry, exit_ = xy[hit][[0, -1]]
        if k not in annotations and any(
            max(abs(entry[i] - m), abs(exit_[i] - m)) <= 5
            for i, m in enumerate(center(boxes[k]))
        ):
            return
        live[hit] = False
        covered.append(k)
    visible = live.sum()
    if (
        visible < max(48, 0.44 * len(mask))
        or min(live[:24].sum(), live[-24:].sum()) < 13
        or occupied[live].mean() < 0.87
    ):
        return
    # Refit within the measured corridor to account for a few pixels of
    # registration error. A nearby parallel stroke cannot fill a gap.
    along, lateral = np.nonzero(mask & live[:, None])
    valid = abs(lateral - 10) < 9
    for _ in range(2):
        if valid.sum() < 25 or np.ptp(along[valid]) < 20:
            return
        line = np.polyfit(along[valid], lateral[valid], 1)
        valid = abs(lateral - np.polyval(line, along)) < 4
    centers = np.rint(np.polyval(line, steps)).astype(int)
    if np.max(abs(centers - 10)) > 8:
        return
    ridge = mask[steps[:, None], centers[:, None] + np.arange(-2, 3)].any(axis=1)
    hits = np.flatnonzero(ridge[live])
    if (
        len(hits) < 0.87 * visible
        or hits[0] > 10
        or hits[-1] < visible - 11
        or np.diff(hits).max() > 4
    ):
        return
    flank = mask[:, [0, 1, 2, -1, -2, -3]].any(axis=1)
    if flank[live].mean() > 0.48 or np.median(mask[live].sum(axis=1)) > 9:
        return
    contacts = (
        np.rint(xy[[0, -1]] + (centers[[0, -1], None] - 10) * across)
        .astype(int)
        .tolist()
    )
    return contacts, covered


def repeated(rgb, boxes, small):
    """A repeated little illustration is unsafe to name as an endpoint."""
    tiles = {}
    for k, (x, y, u, v) in enumerate(boxes):
        if area(boxes[k]) < small:
            tiles[k] = cv2.resize(
                rgb[y:v, x:u], (19, 15), interpolation=cv2.INTER_AREA
            ).astype(float)
    matches = set()
    for a, b in combinations(tiles, 2):
        if abs(tiles[a] - tiles[b]).mean() >= 19:
            continue
        # Similar average color is insufficient. Check the texture in
        # the middle of one image even when the two borders differ.
        x, y, u, v = boxes[a]
        w, h = (u - x) // 4, (v - y) // 4
        core = rgb[y + h : v - h, x + w : u - w]
        left, t, r, d = boxes[b]
        if (
            r - left < core.shape[1]
            or d - t < core.shape[0]
            or cv2.meanStdDev(core)[1].max() < 8
        ):
            continue
        if cv2.matchTemplate(rgb[t:d, left:r], core, cv2.TM_CCOEFF_NORMED).max() > 0.70:
            matches.update((a, b))
    return matches


def locate(rgb, annotations=False, names=()):
    diff = blocks.gradient(rgb)
    if diff is None:
        return
    boxes = list(panels(rgb, diff))
    if not 4 <= len(boxes) <= 27:
        return
    candidates = [
        dict(text="", role="node", box=list(box), kind="photo") for box in boxes
    ]
    printed(candidates, names)
    areas = list(map(area, boxes))
    small = 0.66 * np.percentile(areas, 65)
    avoid = repeated(rgb, boxes, small)
    edges = {}
    for ink in inks(rgb, boxes, diff):
        for i, j in combinations(range(len(boxes)), 2):
            if i in avoid or j in avoid or (i, j) in edges:
                continue
            limit = min(small, 0.76 * min(areas[i], areas[j]))
            for p, q in faces(boxes[i], boxes[j]):
                hit = measure(
                    ink, p, q, boxes, (i, j), limit, avoid if annotations else ()
                )
                if hit:
                    edges[(i, j)] = hit
                    break
    # Without an explicit instruction, a small picture interrupting an
    # otherwise aligned line is ambiguous. Omit both interpretations.
    hidden = {k for ends, covered in edges.values() for k in covered}
    paths = [
        (i, j, crossing)
        for (i, j), crossing in edges.items()
        if i not in hidden
        and j not in hidden
        and (
            not crossing[1]
            or (annotations and not any(candidates[k]["text"] for k in crossing[1]))
        )
    ]
    seen = sorted({k for i, j, _ in paths for k in (i, j)})
    if len(paths) < 3 or len(seen) < max(4, 0.60 * (len(boxes) - len(hidden))):
        return
    lines = [candidates[k] for k in seen]
    rows = []
    for i, j, (ends, covered) in paths:
        rows.append(
            dict(
                a=seen.index(i),
                b=seen.index(j),
                stage="picture strokes",
                reason="matched",
                ends=ends,
                path=[ends],
                bridges=[dict(box=list(boxes[k])) for k in covered],
            )
        )
    return lines, rows


def printed(lines, names):
    """Use a unique, closely centered caption under just one picture."""
    choices = {}
    for name in names:
        x, y, u, v = name["box"]
        targets = []
        for i, site in enumerate(lines):
            left, top, right, bottom = site["box"]
            w, h = dimension(site["box"])
            if (
                -3 <= y - bottom <= min(0.17 * h, 0.55 * (v - y))
                and u - x <= 1.1 * w
                and abs(x + u - left - right) < 0.29 * w
            ):
                targets.append(i)
        if len(targets) == 1:
            choices.setdefault(targets[0], []).append(name)
    for i, reads in choices.items():
        if len(reads) == 1:
            lines[i].update(
                text=reads[0]["text"],
                read="printed picture caption",
                caption=reads[0]["box"],
            )


def resolve(session, rgb, names, subjects, question):
    annotations = re.search(
        r"\b(?:pictures?|illustrations?|photos?|images?|icons?)\b[^.?;!]{0,45}\b(?:are|is) (?:only |just )?(?:annotations?|decorations?)\b",
        question,
        re.I,
    )
    if annotations and re.search(
        r"\b(?:not|never|don['’]t|aren['’]t|isn['’]t|assume|whether|if)\b",
        question[: annotations.end()].rsplit(".", 1)[-1],
        re.I,
    ):
        annotations = None
    plan = locate(rgb, bool(annotations), names)
    if not plan:
        return
    lines, rows = plan
    pending = [v for v in lines if not v["text"]]
    if pending and subjects:
        pictographs.identify(session, rgb, pending, subjects)
    counts = Counter(token(v["text"]) for v in lines)
    for v in lines:
        if counts[token(v["text"])] > 1:
            v["text"] = ""
    answer = sites.finalize(
        lines,
        rows,
        True,
        subjects,
        dict(convention="picture strokes", landmarks=len(lines)),
    )
    if not answer["rows"]:
        answer["picture_map"] = dict(lines=lines, rows=rows)
    return answer
