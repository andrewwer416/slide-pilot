"""Disambiguate a connector's subject from a nearby or overlaid annotation."""

from collections import defaultdict

import cv2
import numpy as np

from endpoint_review.review import pair, proposed, samples
from stroke_review.review import candidates
from stroke_review.verify import select


def possible_notes(image, nodes):
    """Propose an alternative mask for small, oblique, unframed runs only."""
    result = set()
    for n in nodes:
        quad = n.get("quad")
        if not n.get("bare") or not quad or n.get("label"):
            continue
        points = np.array(quad) * image.size
        dx, dy = points[1] - points[0]
        if abs(dy) > 0.06 * abs(dx) and abs(dy) < 0.5 * abs(dx):
            result.add(n["id"])
    return result


def arm(image, path, note):
    """Orient from the note outward, and measure a short strip of line color."""
    pts = (
        np.asarray(path["path"] if path["a"] == note else path["path"][::-1])
        * image.size
    )
    p, q = pts[:2]
    length = np.linalg.norm(q - p)
    scale = max(image.size) / 1000
    if length < 14 * scale:
        return
    unit = (q - p) / length
    normal = np.array([-unit[1], unit[0]])
    lines = (
        p
        + np.linspace(3 * scale, min(length - 1, 16 * scale), 14)[:, None, None] * unit
    )
    x, y = (
        np.rint(lines + np.arange(-5, 6)[:, None] * normal)
        .astype(int)
        .transpose(2, 0, 1)
    )
    strip = np.asarray(image)[
        y.clip(0, image.height - 1), x.clip(0, image.width - 1)
    ].astype(float)
    delta = np.max(abs(strip - np.median(strip, axis=1)[:, None]), axis=2)
    best = delta.argmax(axis=1)
    if np.mean(delta.max(axis=1) > 28) < 0.85 or np.std(best) > 2.1:
        return
    color = np.median(strip[np.arange(len(best)), best], axis=0)
    return pts, unit, color


def backed(image, quad):
    """Require evidence of a physical overlay before inferring hidden ink.

    Bare tilted type may be an intermediate subject. An opaque note should
    show a common, contrasting fill along both edges parallel to its text.
    """
    xx, yy = np.meshgrid(np.linspace(0.07, 0.93, 41), [-0.42, 0.05, 0.95, 1.42])
    points = (
        quad[0]
        + xx[..., None] * (quad[1] - quad[0])
        + yy[..., None] * (quad[3] - quad[0])
    )
    x, y = np.rint(points).astype(int).transpose(2, 0, 1)
    if x.min() < 0 or y.min() < 0 or x.max() >= image.width or y.max() >= image.height:
        return False
    above, top, bottom, below = np.asarray(image)[y, x].astype(float)
    fill = np.median(np.vstack((top, bottom)), axis=0)
    for inner, outer in ((top, above), (bottom, below)):
        if np.mean(abs(inner - fill).max(1) < 18) < 0.55:
            return False
        if np.mean(abs(outer - fill).max(1) > 22) < 0.75:
            return False
    return True


def continuity(image, note, paths, indexed):
    """Join two observed stubs only at the same outer corner of a tilted note.

    The covered interval is an inference. Retain a distinct method name and
    never promote this to a measured connection or cross an entire word.
    """
    if len(paths) != 2:
        return
    outer = [next(iter(pair(p) - {note})) for p in paths]
    if outer[0] == outer[1] or any(indexed[k].get("bare") for k in outer):
        return
    arms = [arm(image, p, note) for p in paths]
    if not all(arms):
        return
    (a, ua, ca), (b, ub, cb) = arms
    jump = b[0] - a[0]
    distance = np.linalg.norm(jump)
    if distance < 1 or distance > 0.032 * max(image.size):
        return
    if np.dot(ua, -jump) / distance < 0.78 or np.dot(ub, jump) / distance < 0.78:
        return
    if np.max(abs(ca - cb)) > 28:
        return
    quad = np.asarray(indexed[note]["quad"]) * image.size
    if not backed(image, quad):
        return
    h = np.linalg.norm(quad[0] - quad[3])
    if h < 4 or distance > 1.9 * h:
        return
    # Both landings must hug the same end of the oriented text strip.
    corners = [(quad[i] + quad[j]) / 2 for i, j in ((0, 3), (1, 2))]
    if (
        min(
            max(np.linalg.norm(a[0] - point), np.linalg.norm(b[0] - point))
            for point in corners
        )
        > 1.7 * h
    ):
        return
    span = np.linspace(a[0], b[0], 21)
    hull = quad.astype(np.float32)
    if not any(cv2.pointPolygonTest(hull, tuple(v), False) >= 0 for v in span):
        return
    line = np.vstack([a[::-1], b]) / image.size
    if len(line) > 48:
        return
    return dict(
        a=outer[0],
        b=outer[1],
        path=line.tolist(),
        method="partly covered by note",
        proposed=True,
    )


def retrace(image, nodes, obstacles, known, contrast, boxes, paths, proof):
    """Prefer a complete visible path over a stop at the edge of a rotated note."""
    notes = possible_notes(image, nodes)
    fixed = {key for p in known for key in pair(p)}
    notes -= fixed
    if not notes or len(notes) > 8:
        return paths
    core = [n for n in nodes if n["id"] not in notes]
    if not 2 <= len(core) <= 96 or not any(not n.get("bare") for n in core):
        return paths
    rest, contacts = [], defaultdict(list)
    for path in paths:
        here = pair(path) & notes
        if len(here) == 1:
            contacts[next(iter(here))].append(path)
        else:
            rest.append(path)
    choices = [
        (
            "two contrast views",
            proposed(image, core, obstacles, known, contrast, boxes),
        ),
        *candidates(image, core),
    ]

    def validated(index, options):
        return select(
            image,
            core,
            obstacles,
            index,
            contrast,
            boxes,
            options,
            structural=proof.suspect,
            issues=proof.reasons,
        )

    # Two methods must agree after verification, along the whole route.
    # A matching pair of names can still be reached by different strokes.
    votes = defaultdict(list)
    for title, group in choices:
        for p in validated(known + rest, [(title, group)]):
            curve = samples(p, image.size)
            for prev, trace in votes[pair(p)]:
                if prev != title and np.max(
                    np.linalg.norm(trace - curve, axis=1)
                ) <= max(4, 0.008 * max(image.size)):
                    if validated(known + rest, [(title, [p])]):
                        rest.append(p)
                    break
            votes[pair(p)].append((title, curve))
    indexed = {n["id"]: n for n in nodes}
    for note, group in contacts.items():
        # Do not count the same departing pin as a second route to a note.
        def reused(p):
            key = next(iter(pair(p) - {note}))
            point = np.array(p["path"][0 if p["a"] == key else -1])
            return any(
                key in pair(q)
                and np.linalg.norm(
                    (point - q["path"][0 if q["a"] == key else -1]) * image.size
                )
                < 0.012 * max(image.size)
                for q in rest
            )

        free = [p for p in group if not reused(p)]
        link = continuity(image, note, free, indexed)
        if link and validated(known + rest, [(link["method"], [link])]):
            rest.append(link)
        else:
            rest.extend(free)
    return rest
