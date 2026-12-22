"""Separate a requested connector color from nearby text and panel fills."""

import re

import cv2
import numpy as np

from . import decision, enclosures, frame_paths, frame_reader, proof, scope, sites
from .inventory import token

BANDS = {
    "red": (170, 10),
    "yellow": (21, 37),
    "orange": (10, 21),
    "blue": (99, 132),
    "green": (39, 81),
    "purple": (132, 155),
    "cyan": (81, 99),
    "pink": (155, 170),
}


def named_color(question):
    """Require a single color to qualify the line itself."""
    text = scope.cleaned(question)
    palette = "|".join(BANDS)
    noun = r"(?:arrows?|paths?|lines?|connectors?|links?|edges?|connections?)"
    # "Connections drawn in red" has the same scope as "red connections".
    # Avoid assigning a hue to the wire from a phrase like "red boxes".
    qualification = r"(?:(?:that |which )?(?:are |is )?)?(?:drawn |shown |marked |highlighted |printed |traced )?"
    ending = r"(?=\s*(?:[.,?!]|$)| (?:ink|only|between|among|from|on|in|above|below|and|or|versus|with)\b)"
    part = rf"\b(?:({palette}) {noun}|{noun} {qualification}in ({palette}){ending})\b"
    if re.search(r"\b(?:not only|except|excluding|without|either|instead of)\b", text):
        return
    matches = set()
    for m in re.finditer(part, text):
        before = text[: m.start()]
        after = text[m.end() :]
        if re.search(
            r"\b(?:ignore|exclude|skip|omit|not|disregard) (?:all )?(?:the )?(?:direct )?$",
            before,
        ):
            continue
        if re.match(r" (?:are|and|or|versus|vs\.?|as well as) ", after):
            return
        if re.search(rf"\b(?:{palette}) (?:or|and|versus|vs\.?) (?:the )?$", before):
            return
        matches.add(m.group(1) or m.group(2))
    if len(matches) == 1:
        return next(iter(matches))


def painted(rgb, color):
    low, high = BANDS[color]
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    h = (hue >= low) & (hue < high) if low < high else ((hue >= low) | (hue < high))
    return (h & (sat >= 84) & (val >= 59)).astype(np.uint8)


def restrict(result, rgb, question):
    """A fallback detector must still respect the requested ink on each branch.

    Test the center of the actual route, not all edges in a component. Reject
    a stroke with only a colored tip or an incidental colored crossing.
    """
    color = named_color(question)
    if not color or not result.get("rows"):
        return result
    if result.get("inspection", {}).get("convention") == "requested color":
        return result
    ink = cv2.dilate(painted(rgb, color), np.ones((3, 3), np.uint8))

    def correct(row):
        path = proof.route(row)
        if len(path) < 2:
            return False
        x, y, w, h = cv2.boundingRect(np.asarray(path, np.int32))
        if x < 0 or y < 0 or x + w > ink.shape[1] or y + h > len(ink):
            return False
        track = np.zeros((h, w), np.uint8)
        cv2.polylines(
            track, [(np.asarray(path) - (x, y)).astype(np.int32)], False, 1, 1
        )
        pixels = ink[y : y + h, x : x + w][track > 0]
        return len(pixels) >= 16 and pixels.mean() >= 0.84

    kept = [r for r in result["rows"] if r.get("b") is not None and correct(r)]
    if (
        len(kept) == len(result["rows"])
        and result.get("inspection", {}).get("convention") == "overlaid arrows"
    ):
        return result
    return dict(
        result,
        rows=kept,
        pairs=decision.format_pairs(result["lines"], kept),
        state="partial" if kept else "unresolved",
        incomplete=True,
        inspection=dict(
            result.get("inspection", {}),
            color=color,
            excluded=len(result["rows"]) - len(kept),
        ),
    )


def plates(rgb):
    """Recover large colored enclosures on a common fill, including ovals."""
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    use = (sat > 63) & (val > 96)
    if use.sum() < 5600:
        return []
    peak = int(np.argmax(np.bincount(hue[use])))
    distance = cv2.absdiff(hue, peak)
    solid = (use & ((distance < 8) | (distance >= 173))).astype(np.uint8)
    kernel = np.ones((9, 9), np.uint8)
    shapes = cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel)
    shapes = cv2.morphologyEx(shapes, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(shapes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 230:
        return []
    frames = []
    for c in contours:
        h = cv2.convexHull(c)
        x, y, w, d = cv2.boundingRect(h)
        area = cv2.contourArea(h)
        if min(w, d) < 34 or area > solid.size * 0.3:
            continue
        if cv2.contourArea(c) < 0.77 * area or area < w * d * 0.58:
            continue
        frames.append(
            enclosures.Frame(
                (x, y, x + w, y + d), h, "filled", cv2.contourArea(c) / area
            )
        )
    return sorted(frames, key=lambda f: (f.box[1], f.box[0]))


def links(rgb, frames, color):
    marker = np.zeros(rgb.shape[:2], np.uint16)
    for i, f in enumerate(frames, 1):
        cv2.fillConvexPoly(marker, f.hull, i)
    m = painted(rgb, color)
    m[marker > 0] = 0
    if not m.any() or m.mean() > 0.21:
        return []
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 3900:
        return []
    rows = []
    for k, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if max(w, h) < 24 or max(w, h) > 1600 or size < 45 or size > m.size * 0.08:
            continue
        points = cv2.findNonZero((ids[y : y + h, x : x + w] == k).astype(np.uint8))
        _, (a, b), angle = cv2.minAreaRect(points)
        if max(a, b) < 1.06 * min(a, b) or min(a, b) < 1:
            continue
        rad = np.radians(angle if a > b else angle + 90.0)
        axis = np.array([np.cos(rad), np.sin(rad)])
        if max(w, h) >= min(w, h) * 1.14 and abs(np.cos(rad) * np.sin(rad)) < 0.2:
            axis = np.array([1, 0]) if w > h else np.array([0, 1])
        points = points.reshape(-1, 2) + (x, y)
        t = points @ axis
        if np.ptp(t) < 24:
            continue
        owners = []
        for side in (1, -1):
            end = side * t
            near = points[end > end.max() - 1.45]
            middle = np.median(near, axis=0)
            tip = near[np.argmin(np.linalg.norm(near - middle, axis=1))]
            candidates = []
            for i, frame in enumerate(frames):
                distance = -cv2.pointPolygonTest(
                    frame.hull, tuple(map(float, tip)), True
                )
                if distance > min(38, 0.55 * max(a, b)):
                    continue
                future = tip + side * axis * (distance + max(12, 0.23 * min(a, b)))
                if not frame.has(future):
                    continue
                candidates.append((distance, i))
            candidates.sort()
            if not candidates or (
                len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 9
            ):
                break
            owners.append((candidates[0][1], tip.tolist()))
        if len(owners) < 2:
            continue
        (i, p), (j, q) = owners
        if i == j or not frame_paths.direct(m, p, q):
            continue
        rows.append(
            dict(
                a=i,
                b=j,
                ends=[p, q],
                path=[[p, q]],
                joints=[],
                sockets=[None, None],
                native=False,
                reason="matched",
                stage="selected color",
                support=["continuous ink", color],
                surfaces=[list(frames[node].box) for node in (i, j)],
            )
        )
    return rows


def resolve(session, rgb, lines, loose, subjects, surfaces, color):
    """Activate only when the requested paint reaches labeled surfaces."""
    words = {token(v): v for v in subjects if token(v)}
    if len(words) != len(subjects) or not 2 <= len(words) <= 44:
        return
    for frames in (surfaces, plates(rgb)):
        if not max(2, len(words) * 0.72) <= len(frames) <= min(52, len(words) * 1.5):
            continue
        rows = links(rgb, frames, color)
        if not rows:
            continue
        detected = frame_reader.readings(
            session, rgb, frames, lines, words, list(loose)
        )
        if not detected:
            continue
        found, info = detected
        tokens = [token(v["text"]) for v in found.values()]
        if len(set(tokens) & words.keys()) < 0.66 * len(words) or len(tokens) != len(
            set(tokens)
        ):
            continue
        grounded = [
            dict(
                found.get(i, dict(text=None, box=list(f.box))),
                role="node",
                surface=list(f.box),
            )
            for i, f in enumerate(frames)
        ]
        return sites.finalize(
            grounded,
            rows,
            True,
            subjects,
            dict(convention="requested color", color=color, tested=len(rows), **info),
        )
