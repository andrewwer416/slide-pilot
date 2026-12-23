"""Attach connector terminals to visible objects and their nearby captions."""

from math import hypot

import cv2
import numpy as np

from .geometry import dot, unit
from .labels import box_dist, center, dimension
from .offsets import crowded, repeated, reserve_captions


def surfaces(layers):
    # A contour keeps the shape of an image, trapezoid or rotated card.
    c = layers[2]
    m = cv2.morphologyEx(
        (c >= 128).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)
    )
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objs = []
    for p in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(p)
        a = cv2.contourArea(p)
        if a < 580 or min(w, h) < 18 or a > c.size * 0.14 or a < 0.25 * w * h:
            continue
        outline = cv2.approxPolyDP(p, 1.5, True).reshape(-1, 2)
        if not 3 <= len(outline) <= 256:
            continue
        objs.append(
            dict(box=[x, y, x + w, y + h], outline=outline.tolist(), square=round(a))
        )
    return objs[:120]


def projections(paths, objs):
    """Measure distance to the outline rather than distance to an object's name."""
    curves = [np.array(o["outline"], np.float32) for o in objs]
    for path in paths:
        for end in path["ends"]:
            p = end["xy"]

            def depth(i, z):
                return cv2.pointPolygonTest(curves[i], tuple(z), True)

            matches = []
            for i, o in enumerate(objs):
                b = o["box"]
                if box_dist(b, p) > 85:
                    continue
                d = -depth(i, p)
                if d > 90:
                    continue
                axis = end["axis"]
                samples = [
                    (p[0] - axis[0] * k, p[1] - axis[1] * k)
                    for k in (7, 17, 30, 50, 75)
                ]
                toward = max(depth(i, v) for v in samples)
                away = dot(axis, unit(center(b), p))
                matches.append([i, round(d, 2), round(toward, 2), round(away, 3)])
            end["near"] = sorted(matches, key=lambda v: v[1])[:8]
    return paths


def affinity(o, line):
    """Association cost of a card or photograph and the printed caption."""
    b = o["box"]
    p = center(b)
    w, h = dimension(b)
    a = line["box"]
    q = center(a)
    u, v = dimension(a)
    gx = max(abs(p[0] - q[0]) - (w + u) / 2, 0)
    gy = max(abs(p[1] - q[1]) - (h + v) / 2, 0)
    ix = abs(p[0] - q[0])
    iy = abs(p[1] - q[1])
    if box_dist(b, q) < 3:
        return -28 + 20 * (ix / w + iy / h) + 12 * max(0, u / w - 1)
    if min(w, h) < 22 or w > 600 or h > 350 or gx + gy > 88:
        return 999
    return (
        hypot(gx, gy)
        + 0.35 * min(ix, iy, 200)
        + (0.08 * max(ix, iy))
        + 0.07 * max(w, h)
        + max(u - w - 90, 0) * 0.16
    )


def bind_cards(objs, lines):
    attached = {}
    contained = set()
    for i, o in enumerate(objs):
        scores = sorted(
            (affinity(o, label_entry), j) for j, label_entry in enumerate(lines)
        )
        insides = [
            (j, cost)
            for cost, j in scores
            if box_dist(o["box"], center(lines[j]["box"])) < 4
        ]
        if insides:
            contained.update(j for j, cost in insides)
            attached[i] = insides
        elif scores and scores[0][0] < 115:
            attached[i] = [(j, cost) for cost, j in scores if cost < scores[0][0] + 58]
    for i, j in repeated(objs, lines).items():
        attached[i] = [(j, 12)]
    reserve_captions(objs, lines, attached)
    return attached, contained


def _aligned(p, q):
    dx = abs(p[0] - q[0])
    dy = abs(p[1] - q[1])
    return min(dx, dy)


def caption_frames(rgb, lines, resources):
    """Store the same measured picture rims in each view of the page."""
    matched = crowded(rgb, lines, next(iter(resources.values()))["objs"])
    if not matched:
        return
    for view in resources.values():
        view["objs"] = view["objs"] + matched
        projections(view["paths"], view["objs"])


def _alignments(lines, paths):
    """Find recurring offsets, e.g. pictures with captions directly below them."""
    displacements = []
    for path in paths:
        if path["length"] < 80 or path["blocked"]:
            continue
        for e in path["ends"]:
            x, y = e["xy"]
            for j, label_entry in enumerate(lines):
                u, v = center(label_entry["box"])
                dx = x - u
                dy = y - v
                if min(abs(dx), abs(dy)) > 45 or max(abs(dx), abs(dy)) > 290:
                    continue
                displacements.append((dx, dy, j, label_entry["role"]))
    return displacements


def nearest(end, objs, lines, bound, offsets=(), native=False):
    attached, contained = bound
    p = end["xy"]
    axis = end["axis"]
    choices = []
    limit = 24 + (4 if end["tip"] > 90 else 0)
    beyond = set()
    frames = [
        (d, i)
        for i, d, inward, away in end["near"]
        if "caption" in objs[i] and d <= 18 and inward >= -4 and away > 0.1
    ]
    if frames:
        d, i = min(frames)
        j = objs[i]["caption"]
        margin = min((x - d for x, k in frames if k != i), default=100)
        if j is None or margin < 7:
            return None
        return dict(cost=max(0, d), label=j, card=i, margin=margin)
    for i, d, inward, away in end["near"]:
        if i not in attached:
            continue
        for j, cost in attached[i]:
            q = center(lines[j]["box"])
            if d > limit:
                if (
                    j in contained
                    and d <= 90
                    and inward > 0
                    and box_dist(lines[j]["box"], p) > 28
                ):
                    beyond.add(j)
                continue
            off = 0 if inward >= 0 else min(32, -inward * 1.4)
            price = max(-7, d) + off + max(0, 0.6 - away) * 10 + max(0, cost) * 0.19
            if len(attached[i]) > 1:
                if cost <= 0:
                    sideways = abs((q[0] - p[0]) * axis[1] - (q[1] - p[1]) * axis[0])
                    price += (
                        0.12 * box_dist(lines[j]["box"], p)
                        + 0.19 * _aligned(p, q)
                        + 0.25 * min(sideways, 100)
                    )
                else:
                    ux, uy = p[0] - q[0], p[1] - q[1]
                    peers = {
                        k
                        for x, y, k, r in offsets
                        if k != j
                        and r == lines[j]["role"]
                        and abs(x - ux) < 22
                        and abs(y - uy) < 22
                    }
                    price += (
                        min(15, _aligned(p, q) * 0.22)
                        + max(0, 0.5 - dot(axis, unit(q, p))) * 13
                        - 4 * min(3, len(peers))
                    )
            if inward < 0 and away < 0.05 and d > 15:
                continue
            choices.append((price, j, i))
    # Repeated caption offsets are particularly important for named photographs.
    for j, line in enumerate(lines):
        if j in beyond:
            continue
        b = line["box"]
        d = box_dist(b, p)
        if d > 276:
            continue
        q = center(b)
        dx = p[0] - q[0]
        dy = p[1] - q[1]
        aligned = _aligned(p, q)
        angle = dot(axis, unit(q, p))
        peers = len(
            {
                k
                for u, v, k, r in offsets
                if k != j
                and r == line["role"]
                and abs(dx - u) < 23
                and abs(dy - v) < 23
            }
        )
        if d > 108 and (aligned > 35 or not peers):
            continue
        if d > 108 and j in contained:
            # A distant free end aligned with a named panel can be the
            # other half of a broken line. The stroke must reach the panel.
            continue
        if j in contained and d > 80 and not peers and aligned > 12:
            continue
        if angle < -0.35 and d > 25 and not peers:
            continue
        price = (
            10 + min(d, 95) * 0.40 + max(0, 0.56 - angle) * 19 + 12 * (j in contained)
        )
        if peers and aligned <= 35 and d > 42:
            price = min(
                price,
                32
                + min(190, d) * 0.068
                + 0.30 * aligned
                - 4 * min(3, peers)
                + max(0, 0.25 - angle) * 18,
            )
        if d > 135 and angle < 0.1:
            price += 35
        choices.append((price, j, None))
    choices.sort(key=lambda item: item[0])
    if not choices:
        return None
    best, j, i = choices[0]
    second = next((v - best for v, k, _ in choices if k != j), 100)
    return dict(cost=round(best, 1), label=j, card=i, margin=round(second, 1))


def hypotheses(measure, lines):
    paths = measure["paths"]
    objs = measure["objs"]
    bound = bind_cards(objs, lines)
    offsets = _alignments(lines, paths)
    results = []
    for index, path in enumerate(paths):
        if path["length"] < 65 or path["blocked"] or path.get("stroke", 1) < 0.38:
            continue
        contacts = {}
        for k, tip in enumerate(path["ends"]):
            nearest_label = nearest(
                tip, objs, lines, bound, offsets, path.get("native", False)
            )
            if nearest_label is None:
                continue
            price = nearest_label["cost"]
            j = nearest_label["label"]
            if price >= 55:
                continue
            if tip.get("interior") and nearest_label["card"] is None:
                continue
            if j not in contacts or price < contacts[j]["cost"]:
                contacts[j] = dict(nearest_label, tip=k)
        srcs = [j for j in contacts if lines[j]["role"] == "item"]
        tgts = [j for j in contacts if lines[j]["role"] == "dest"]
        if not srcs or not tgts:
            continue
        for j in srcs:
            for k in tgts:
                results.append(
                    dict(
                        a=j,
                        b=k,
                        index=index,
                        start=contacts[j],
                        end=contacts[k],
                        multiple=len(tgts) > 1,
                        fanout=len(srcs),
                    )
                )
    return results


def visible_surfaces(layers, photos=()):
    """Preserve clipped native image frames, including the transparent rim.

    A rendered picture frequently contains several smaller shapes. Keep their
    contours, but use the original frame as another possible landing surface.
    """
    objects = surfaces(layers)
    h, w = layers.shape[1:]
    for x, y, u, v in photos[:180]:
        if x < 0 or y < 0 or u > w + 1 or v > h + 1 or min(u - x, v - y) < 21:
            continue
        if (u - x) * (v - y) > 0.14 * w * h:
            continue
        objects.append(
            dict(
                box=[x, y, u, v],
                outline=[[x, y], [u, y], [u, v], [x, v]],
                square=(u - x) * (v - y),
                photo=True,
            )
        )
    return objects
