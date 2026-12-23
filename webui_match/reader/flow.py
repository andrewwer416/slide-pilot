"""Follow short, colored process arrows between filled panels.

Proximity to the next panel does not grant a path. Remove the interiors,
inspect the remaining components, and walk actual pixels from side to side.
"""

from heapq import heappop, heappush
from itertools import combinations
from math import dist

import cv2
import numpy as np

from . import blocks
from .labels import center, dimension


def paint(rgb, boxes):
    diff = blocks.paper_difference(rgb)
    tint = cv2.absdiff(np.max(rgb, axis=2), np.min(rgb, axis=2))
    # Require colored ink against the paper. A gray lane divider is not a route.
    mask = ((diff > 24) & (tint > 19)).astype(np.uint8)
    for x, y, u, v in boxes:
        mask[max(0, y - 1) : v + 1, max(0, x - 1) : u + 1] = 0
    return mask


def stems(mask):
    """Find interruptions in a long horizontal or vertical stroke."""
    straight = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
    contours, _ = cv2.findContours(straight, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h <= 7 and w >= 10 and w < 0.86 * mask.shape[1]:
            parts.append((x, x + w - 1, round(y + (h - 1) * 0.5)))
    return sorted(parts)


def interruptions(mask):
    """Only cross a short interruption with print on the line.

    The gap must have two independently measured stubs and ink spreading to
    both flanks in the middle. Keep the inference visible in the receipt.
    """
    work = mask.copy()
    bridges = []
    for vertical in (False, True):
        a = np.ascontiguousarray(mask.T) if vertical else mask
        runs = stems(a)
        if len(runs) > 260:
            return mask, []
        for i, (_, x, y) in enumerate(runs):
            for b, _, v in runs[i + 1 :]:
                if b - x > 36:
                    break
                if abs(v - y) > 2 or b - x < 8 or min(y, a.shape[0] - y) < 10:
                    continue
                text = a[y - 8 : y + 9, x + 1 : b]
                rows, cols = np.nonzero(text)
                if (
                    len(rows) < 14
                    or np.ptp(rows) < 6
                    or np.ptp(cols) < 5
                    or abs(np.mean(cols) - (b - x) / 2) > 4
                    or abs(np.mean(rows) - 8) > 3
                ):
                    continue
                if rows.min() >= 6 or rows.max() <= 10:
                    continue
                start, end = (x, y), (b, v)
                if vertical:
                    start, end = start[::-1], end[::-1]
                cv2.line(work, start, end, 1, 1)
                box = [x, y - 6, b, y + 6] if not vertical else [y - 6, x, y + 6, b]
                bridges.append(dict(box=box, ends=[start, end], reason="inline mark"))
                break
    return work, bridges


def contacts(boxes, blobs, paper=None):
    """Inspect the center of each side and look for a flared arrow tip."""
    result = {}
    for i, box in enumerate(boxes):
        x, y, u, v = box
        a, b = map(round, center(box))
        for px, py, dx, dy in (
            (x, b, -1, 0),
            (u - 1, b, 1, 0),
            (a, y, 0, -1),
            (a, v - 1, 0, 1),
        ):
            # Along the outward normal and across the edge.
            f = np.arange(1, 23)[:, None]
            t = np.arange(-8, 9)[None, :]
            cx = px + dx * f + dy * t
            cy = py + dy * f - dx * t
            if (
                min(cx.min(), cy.min()) < 0
                or cx.max() >= blobs.shape[1]
                or cy.max() >= blobs.shape[0]
            ):
                continue
            patch = blobs[cy, cx]
            for k in np.unique(patch[:11, 4:13]):
                if k == 0:
                    continue
                q = patch == k
                support = q.sum(axis=1)
                active = np.flatnonzero(support)
                start = int(active[0])
                if len(active) < 7 or start > 9 or np.max(np.diff(active[:7])) > 2:
                    continue
                if start > 2:
                    # An opening erodes the tips of a diamond. Restore the
                    # extent only when the raw image still shows that ink.
                    if paper is None:
                        continue
                    gap = paper[cy[:start, 7:10], cx[:start, 7:10]].max(axis=1)
                    if np.count_nonzero(gap < 36) > 2:
                        continue
                offsets = np.flatnonzero(q[start])
                mid = int(offsets[np.argmin(np.abs(offsets - 8))])
                if abs(mid - 8) > 5:
                    continue
                tip = (int(cx[start, mid]), int(cy[start, mid]))
                s = support[active]
                flare = bool(
                    s[:11].max() >= 6
                    and s[:11].max() - np.median(s[-4:]) >= 3
                    and np.argmax(s[:11]) >= 2
                    and np.sum(s[:11] >= 5) >= 3
                )
                result.setdefault(int(k), []).append((i, tip, flare))
    return result


def walk(m, p, q):
    """Eight-neighbor shortest walk, before polygonal simplification."""
    if max(m.shape) > 1600 or m.size > 1300000:
        return
    todo = [(0, p, None)]
    parents = {}
    while todo:
        d, a, prev = heappop(todo)
        if a in parents:
            continue
        parents[a] = prev
        if a == q:
            line = []
            while a is not None:
                line.append(a)
                a = parents[a]
            points = cv2.approxPolyDP(np.array(line[::-1], np.int32), 1.25, False)
            return points.reshape(-1, 2).tolist()
        if len(parents) > 10000:
            return
        for dx, dy in (
            (0, 1),
            (1, 0),
            (-1, 0),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            x, y = a[0] + dx, a[1] + dy
            if (
                0 <= y < m.shape[0]
                and 0 <= x < m.shape[1]
                and (x, y) not in parents
                and m[y, x]
            ):
                heappush(todo, (d + (14 if dx and dy else 10), (x, y), a))


def links(rgb, boxes, *, gray=None):
    if gray is None:
        ink = paint(rgb, boxes)
    else:
        # A second view of ink on paper for the panel cross-check below.
        ink = np.uint8(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < gray)
        for x, y, u, v in boxes:
            ink[max(0, y - 1) : v + 1, max(0, x - 1) : u + 1] = 0
    mask, bridges = interruptions(ink)
    n, blobs, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 8000:
        return []
    readings = []
    for k, ends in contacts(boxes, blobs, blocks.paper_difference(rgb)).items():
        x, y, w, h, area = stats[k].tolist()
        if not 2 <= len(ends) <= 5 or area > 10000 or area > 7 * (w + h):
            continue
        if len(set(i for i, p, head in ends)) < len(ends):
            continue
        heads = sum(head for i, p, head in ends)
        if gray is not None:
            if len(ends) > 3 or heads != len(ends) - 1:
                continue
        elif len(ends) > 2 and heads != 1:
            continue
        crop = blobs[y : y + h, x : x + w] == k
        for (i, p, hi), (j, q, hj) in combinations(ends, 2):
            if len(ends) > 2 and hi == hj:
                continue
            if dist(p, q) < 12:
                continue
            line = walk(crop, (p[0] - x, p[1] - y), (q[0] - x, q[1] - y))
            if not line or len(line) > 26:
                continue
            path = [[a + x, b + y] for a, b in line]
            row = dict(
                a=i,
                b=j,
                ends=[list(p), list(q)],
                path=[path],
                stage="panel strokes",
                support=["color", "side contacts"],
                reason="matched",
                native=False,
                joints=[],
                surfaces=[list(boxes[i]), list(boxes[j])],
                sockets=[None, None],
                flares=[hi, hj],
            )
            here = [
                g
                for g in bridges
                if all(blobs[b, a] == k for a, b in g["ends"])
                and any(
                    cv2.clipLine(
                        (g["box"][0], g["box"][1], *dimension(g["box"])),
                        tuple(start),
                        tuple(end),
                    )[0]
                    for start, end in zip(path, path[1:])
                )
            ]
            if here:
                row.update(bridges=here)
            if gray is not None:
                row.update(
                    component=sorted(i for i, _, _ in ends),
                    support=["side contacts", "flared tip"],
                )
            readings.append(row)
    return readings


def annotated(rgb, boxes):
    """Verify both arms of a decision with short labels interrupting its lines.

    Only compare contacts in the centers of panel sides. A T with
    two arrowheads offers two paths from the stem. It does not offer
    a third path from one arrowhead to the other.
    """

    def measure(level):
        rows = links(rgb, boxes, gray=level)
        lookup = {(e["a"], e["b"]): e for e in rows}
        return lookup if len(lookup) == len(rows) else {}

    first = measure(132)
    if not any(v.get("bridges") and len(v["component"]) == 3 for v in first.values()):
        return {}
    second = measure(182)
    stable = {}
    for k in first.keys() & second.keys():
        a, b = first[k], second[k]
        if a["component"] != b["component"] or a["flares"] != b["flares"]:
            continue
        if max(map(dist, a["ends"], b["ends"])) > 4:
            continue
        left, right = a.get("bridges", []), b.get("bridges", [])
        if len(left) != len(right) or len(left) > 1:
            continue
        if left and max(map(dist, left[0]["ends"], right[0]["ends"])) > 4:
            continue
        stable[k] = a
    return stable


def first_lines(rgb, box):
    """Inspect the text on one surface, retaining distinguishing second lines."""
    x, y, u, v = box
    words = blocks.printed(rgb, box)
    if not words:
        return
    # The visible lines on small filled boxes can merge vertically.
    _, h = dimension(box)
    a = words[0][1]
    b = words[0][-1]
    if len(words) > 1 and b - a < max(9, 0.24 * h):
        b = words[1][-1]
    return [x + 2, max(y + 1, a - 3), u - 2, min(v - 1, b + 3)]


def key(s):
    return "".join(c for c in s.casefold() if c.isalnum())


def identify(text, words):
    k = key(text)
    if k in words:
        return k
    # Several stages can begin with identical words. A generic prefix
    # must not choose which of those stages was pictured.
    hits = [v for v in words if len(v) >= 6 and k.startswith(v)]
    return hits[0] if len(hits) == 1 else None


def recover(session, rgb, boxes, lines, subjects):
    from . import landmarks, reader
    from .labels import contains

    words = {key(w): w for w in subjects if key(w)}
    if len(words) != len(subjects):
        return
    placed = {}
    for i, box in enumerate(boxes):
        candidates = {}
        for line in lines:
            if not contains(box, center(line["box"])):
                continue
            k = identify(line["text"], words)
            if k:
                candidates[k] = line
        if len(candidates) == 1:
            k, line = next(iter(candidates.items()))
            placed[i] = dict(line, text=words[k])
    if len(placed) < max(3, 0.48 * len(boxes)):
        return
    tentative = {}
    for i, box in enumerate(boxes):
        if i not in placed:
            b = first_lines(rgb, box)
            if b:
                tentative[i] = b
    if len(tentative) > 15:
        return
    local, pending = {}, []
    if tentative:
        for i, guesses in zip(
            tentative, landmarks.glyph_readings(rgb, tentative.values())
        ):
            result = landmarks.choice(guesses, words)
            if result and result in words:
                placed[i] = dict(
                    box=tentative[i], text=words[result], kind="visual", read="zoom"
                )
                continue
            local[i] = guesses
            pending.append(i)
    if pending and len(session.calls) < 31:
        images = [
            rgb[b[1] : b[3], b[0] : b[2]] for b in (tentative[i] for i in pending)
        ]
        replies = reader.transcribe(session, images)
        for i, s in zip(pending, replies):
            k = identify(s, words)
            if k:
                placed[i] = dict(
                    box=tentative[i], text=words[k], kind="visual", read="transcribe"
                )
            elif key(s) and len(key(s)) >= 2:
                # A node missing in the overview needs a second local reader.
                proposed = landmarks.choice(local[i], {key(s): s})
                if proposed:
                    placed[i] = dict(
                        box=tentative[i], text=s, kind="visual", read="confirmed"
                    )
    return placed, dict(zoom=len(tentative), requested=len(pending))


def resolve(session, rgb, lines, subjects):
    """Activate only on repeated bodies with strong evidence of process arrows."""
    if len(subjects) < 5 or len(lines) < 3:
        return
    boxes = blocks.find(rgb)
    if not max(5, 0.8 * len(subjects)) <= len(boxes) <= min(42, 1.45 * len(subjects)):
        return
    rows = links(rgb, boxes)
    if len(rows) < 4 or sum(sum(v["flares"]) == 1 for v in rows) < 0.8 * len(rows):
        return
    edges = {k for v in rows for k in (v["a"], v["b"])}
    if len(edges) < 0.78 * len(boxes):
        return
    answer = recover(session, rgb, boxes, lines, subjects)
    if not answer:
        return
    placed, work = answer
    present = {key(ln["text"]) for ln in placed.values()}
    if len(present) != len(placed) or len(placed) < 0.70 * len(boxes):
        return
    indices = sorted(placed)
    names = [dict(placed[i], role="node") for i in indices]
    verified = [
        dict(v, a=indices.index(v["a"]), b=indices.index(v["b"]))
        for v in rows
        if v["a"] in placed and v["b"] in placed
    ]
    if not verified:
        return
    incomplete = len(verified) < len(rows)
    return dict(
        lines=names,
        rows=verified,
        evidence="image",
        state="partial" if incomplete else "network",
        incomplete=incomplete,
        unplaced=[w for w in subjects if key(w) not in present],
        pairs=[(names[v["a"]]["text"], names[v["b"]]["text"]) for v in verified],
        inspection=dict(
            landmarks=len(boxes), tested=len(rows), convention="process arrows", **work
        ),
    )
