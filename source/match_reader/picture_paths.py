"""Verify connections between pictures with captions on tinted backgrounds."""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import blocks, illustrated, landmarks, ridges, sites
from .inventory import token
from .labels import box_dist, center, dimension, union


def window(plate, offset, height, limits):
    x, y, u, v = plate
    cx, cy = center(plate)
    cy = (y if offset < 0 else v) + offset
    half = max((u - x) * 0.59, height * 3.5)
    return [
        int(max(0, cx - half)),
        int(max(0, cy - height)),
        int(min(limits[1], cx + half)),
        int(min(limits[0], cy + height)),
    ]


def damaged_word(guesses, words, blocked):
    """Do visible letters support a single reading with one covered glyph?

    This test can trigger a separate transcription. It can never name a
    picture on its own. Include all rivals, even names used elsewhere.
    """
    evidence = {}
    for text, _ in guesses:
        raw = token(text)
        if len(raw) < 5:
            continue
        for word in words:
            if len(word) != len(raw) or not word.isalpha():
                continue
            mismatch = [i for i, (a, b) in enumerate(zip(word, raw)) if a != b]
            if len(mismatch) > 1:
                continue
            if mismatch:
                index = mismatch[0]
                dx = blocked.shape[1] / len(raw)
                span = blocked[
                    :, max(0, round((index - 0.45) * dx)) : round((index + 1.45) * dx)
                ]
                if not span.size or span.mean() < 0.02:
                    continue
            evidence[word] = evidence.get(word, 0) + 1
    if len(evidence) != 1:
        return
    word, hits = next(iter(evidence.items()))
    if hits < 2:
        return
    if any(
        len(q) == len(word) and q != word and sum(a != b for a, b in zip(q, word)) < 2
        for q in words
    ):
        return
    return word


def read_again(rgb, faces, paths, words, height, followup=None):
    """Look for missed captions in the same position as confirmed neighbors."""
    active = [z for z in faces if z["text"]]
    if not active or len(active) == len(faces):
        return 0
    offsets = []
    for node in active:
        p = node["picture"]
        y = center(node["box"])[1]
        offsets.append(y - (p[1] if y < center(p)[1] else p[3]))
    offset = median(offsets)
    if (
        abs(offset) < 0.68 * height
        or median(abs(v - offset) for v in offsets) > 0.47 * height
    ):
        return 0
    clean = rgb.copy()
    blocked = np.zeros(rgb.shape[:2], np.uint8)
    for a, b, r, *_ in paths:
        p, q = (tuple(np.rint(i).astype(int)) for i in (a, b))
        cv2.line(blocked, p, q, 1, round(r))
    occupied = {token(z["text"]) for z in active}
    pending = {}
    for i, node in enumerate(faces):
        if node["text"]:
            continue
        p = node["picture"]
        x, y, u, v = window(p, offset, height, rgb.shape)
        if u <= x or v <= y:
            continue
        cy = (p[1] if offset < 0 else p[3]) + offset
        y = max(y, round(cy - 0.72 * height))
        v = min(v, round(cy + 0.73 * height))
        if v <= y:
            continue
        crop = clean[y:v, x:u]
        pixels = blocked[y:v, x:u] > 0
        if pixels.mean() > 0.32:
            continue
        crop[pixels] = np.median(crop[~pixels], axis=0)
        box = landmarks.tighten(
            clean, [x, y, u, v], (center(p)[0], 0, height * 0.49), 1
        )
        if (
            box
            and 0.56 * height <= dimension(box)[1] < height * 1.58
            and abs(center(box)[0] - center(p)[0]) < 0.32 * (u - x)
        ):
            pending[i] = box
    recognized = {}
    for i, guesses in zip(pending, landmarks.glyph_readings(clean, pending.values())):
        face = faces[i]
        box = pending[i]
        face.update(box=box, surface=list(union([face["picture"], box])))
        key = landmarks.choice(guesses, words)
        if key and key not in occupied:
            recognized.setdefault(key, []).append(i)
        if not key and followup is not None:
            x, y, u, v = box
            match = damaged_word(guesses, words, blocked[y:v, x:u])
            if match and match not in occupied:
                followup[i] = match
    for key, ids in recognized.items():
        if len(ids) != 1:
            continue
        i = ids[0]
        face = faces[i]
        face.update(
            text=words[key],
            box=pending[i],
            kind="visual",
            read="isolated caption",
            surface=list(union([face["picture"], pending[i]])),
        )
    return len(pending)


def confirm(session, rgb, faces, words, followup, rows):
    from . import reader, second_read

    if not followup:
        return 0
    incident = {i for row in rows for i in (row["a"], row["b"])}
    visible = {token(v["text"]) for v in faces if v["text"]}
    ids = [
        i
        for i, key in followup.items()
        if i in incident
        and key not in visible
        and list(followup.values()).count(key) == 1
    ]
    if not 1 <= len(ids) <= 12:
        return 0
    # Send the unedited pixels. No candidate names appear in the call.
    crops = [reader.sample(rgb, faces[i]["box"], 0.4, 0.3) for i in ids]
    ask = session is not None and len(session.calls) < 31
    readings = reader.transcribe(session, crops) if ask else ["?"] * len(ids)
    for i, value in zip(ids, readings):
        key = followup[i]
        if token(value) == key:
            faces[i].update(text=words[key], kind="visual", read="confirmed local crop")
        elif (
            value.strip() in ("", "?")
            and key.isascii()
            and key.isalpha()
            and len(key) >= 5
        ):
            # A connector in the same ink as the caption can cross a
            # character. Removing the line also removes part of the glyph.
            # Require the original pixels to independently spell the
            # complete name, even though we already have a partial reading.
            raw = second_read.read(rgb, faces[i]["box"])
            if len(raw) >= 5 and sum(label == key for label, _ in raw) >= len(raw) - 1:
                faces[i].update(
                    text=words[key], kind="visual", read="confirmed original lettering"
                )
    return len(ids) if ask else 0


def contact(faces, p, q, h, limit=None):
    unit = (p - q) / dist(p, q)
    options = []
    reach = limit or 1.1 * h
    for i, node in enumerate(faces):
        b = node["surface"]
        gap = box_dist(b, p)
        if gap > reach:
            continue
        ahead = min(box_dist(b, p + t * unit * reach) for t in (0.33, 0.76, 1.22))
        options.append(((gap + 0.7 * ahead) / reach, i))
    if not options or min(options)[0] > 1:
        return
    return illustrated.owner(sorted(options))


def connections(faces, m, paths, h):
    residue = m.copy()
    rows = []
    typical = median(z[2] for z in paths)
    # Learn an upper bound on local clearance from other visible contacts.
    baseline = [
        min(box_dist(z["surface"], a) for z in faces)
        for path in paths
        for a in path[:2]
    ]
    for pos, (p, q, r, _, _, f) in enumerate(paths):
        if not 0.60 * typical - 0.5 < r < 1.57 * typical + 0.5:
            continue
        others = baseline[: 2 * pos] + baseline[2 * pos + 2 :]
        peer = median(others) if len(others) >= 6 else 0
        limit = max(1.1 * h, min(1.54 * h, 1.8 * peer + 1))
        i = contact(faces, p, q, h, limit)
        j = contact(faces, q, p, h, limit)
        if i is None or j is None or i == j:
            continue
        heads = [ridges.headscore(v, r) for v in (f, f[::-1])]
        points = np.rint([p, q]).astype(int).tolist()
        if heads[0] > heads[1]:
            i, j = j, i
            points.reverse()
            heads.reverse()
        cv2.line(residue, *points, 0, round(2 * r + 7))
        rows.append(
            dict(
                a=i,
                b=j,
                ends=points,
                path=[points],
                joints=[],
                sockets=[None, None],
                native=False,
                reason="matched",
                support=["continuous ink", "picture captions"]
                + (["arrowhead"] if max(heads) else []),
                stage="picture contacts",
                head_evidence=heads,
                surfaces=[faces[t]["surface"] for t in (i, j)],
            )
        )
    return rows, float(residue.sum() / max(1, m.sum()))


def recover_edges(delta, shapes):
    """A pale border can disappear into the gradient. Accept it only if
    it still surrounds the same drawing with a centered, bounded expansion.
    """
    lighter = blocks.filled_regions(delta, 6, 9)
    typical_w = median(b[2] - b[0] for b in shapes)
    typical_h = median(b[3] - b[1] for b in shapes)

    def similar(a, b, c, d):
        if not (
            0.6 * typical_w < c - a < 1.54 * typical_w
            and 0.56 * typical_h < d - b < 1.58 * typical_h
        ):
            return False
        return (
            sum(1 for pt in map(center, shapes) if a <= pt[0] < c and b <= pt[1] < d)
            == 1
        )

    for x, y, u, v in shapes:
        w, h = u - x, v - y
        choices = [
            (a, b, c, d)
            for a, b, c, d in lighter
            if a <= x
            and b <= y
            and u <= c
            and v <= d
            and (
                similar(a, b, c, d)
                or (
                    c - a < 2 * w
                    and d - b < 2 * h
                    and abs(x + u - a - c) < 0.34 * w
                    and abs(y + v - b - d) < 0.36 * h
                )
            )
        ]
        yield choices[0] if len(choices) == 1 else (x, y, u, v)


def resolve(rgb, lines, words, subjects, h, session=None):
    if len(lines) < 4 or len(lines) > 48:
        return
    delta = blocks.gradient(rgb)
    if delta is None:
        return
    shapes = [
        b for b in blocks.filled_regions(delta, 15, 9) if min(dimension(b)) > 1.84 * h
    ]
    if len(shapes) < max(4, len(subjects) * 0.71) or len(shapes) > min(
        46, 1.49 * len(lines)
    ):
        return
    extended = list(recover_edges(delta, shapes))
    choices = [
        f
        for plates in (shapes, extended)
        if (f := illustrated.regions(plates, lines, h))
    ]
    if not choices:
        return
    faces = max(choices, key=lambda seq: sum(bool(z["text"]) for z in seq))
    shown = [token(v["text"]) for v in faces if v["text"]]
    if len(set(shown) & words.keys()) < 0.70 * len(words) or len(set(shown)) != len(
        shown
    ):
        return
    # Never use the text or picture itself as the starting evidence for a stroke.
    full = (delta > 39).astype(np.uint8)
    mask = full.copy()
    for node, core in zip(faces, shapes):
        for box, pad in ((node["box"], 0), (core, 3)):
            x, y, u, v = box
            mask[max(0, y - pad) : v + pad, max(0, x - pad) : u + pad] = 0
    if not 0.0007 < mask.mean() < 0.123:
        return
    edges = list(ridges.strokes(mask))
    if not 3 <= len(edges) <= min(100, len(faces) * 4):
        return
    paths = list(ridges.continuous(full, edges, rgb))
    if not paths:
        return
    # A fainter measured boundary may help assign a contact. Never let
    # this second estimate hide a longer section of the original ink.
    for face, large in zip(faces, extended):
        if not face["text"]:
            continue
        sign = 1 if center(face["box"])[1] > center(large)[1] else -1
        if illustrated.relative(large, face["box"], sign, h) is None:
            continue
        face["surface"] = list(union([large, face["box"]]))
    followup = {}
    zoom = read_again(rgb, faces, paths, words, h, followup)
    rows, left = connections(faces, mask, paths, h)
    if left > 0.35 or len(rows) < max(3, 0.62 * len(paths), len(faces) * 0.60):
        return
    if len({i for r in rows for i in (r["a"], r["b"])}) < len(faces) * 0.65:
        return
    requested = confirm(session, rgb, faces, words, followup, rows)
    return sites.finalize(
        faces,
        rows,
        True,
        subjects,
        dict(
            convention="picture contacts",
            tested=len(paths),
            landmarks=len(faces),
            zoom=zoom,
            requested=requested,
            unexplained=round(left, 3),
        ),
        uncertain=len(rows) < len(paths),
    )
