"""Measure outlines of shapes, plot panels and illustrations in flat images."""

import cv2
import numpy as np

from . import labels
from .labels import area, box_dist, center, cover, dimension


def gradients(im):
    def here(z):
        t = np.max(cv2.absdiff(z[2:], z[:-2]), axis=2)
        return np.pad(t, ((1, 1), (0, 0)))

    return here(im), here(im.transpose(1, 0, 2).copy()).T.copy()


def sides(g, level):
    # Retain long transitions, even when individual pixels inside a
    # photograph happen to match its background.
    binary = (g >= level).astype(np.uint8)
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    rows = np.transpose(
        np.nonzero(np.diff(np.pad(joined, ((0, 0), (1, 1))), axis=1))
    ).reshape(-1, 2, 2)
    rows = rows[rows[:, 1, 1] - rows[:, 0, 1] > 27]
    if len(rows) > 7500:
        return []
    candidates = []
    for (y, x), (_, u) in rows.tolist():
        if u - x > 620:
            continue
        w = g[y, x:u]
        hit = np.mean(w >= level)
        if hit < 0.56:
            continue
        score = hit * np.mean(np.minimum(175, w)) * min(1, (u - x) / 88) ** 0.55
        candidates.append((float(score), y, x, u))
    keep = []
    for score, y, x, u in sorted(candidates, reverse=True):
        if any(
            abs(y - k) < 3 and min(u, d) - max(x, c) > 0.60 * min(u - x, d - c)
            for k, c, d in keep
        ):
            continue
        keep.append((y, x, u))
        if len(keep) > 520:
            break
    return keep


def frame(x, y, u, v, photo=True):
    return dict(
        box=[x, y, u, v],
        square=(u - x) * (v - y),
        outline=[[x, y], [u, y], [u, v], [x, v]],
        photo=photo,
    )


def quality(maps, box):
    x, y, u, v = box
    h, w = maps[0].shape
    if min(x, y) < 2 or max(u - w, v - h) > -3 or min(u - x, v - y) < 16:
        return 0.0
    ey, ex = maps
    edges = (
        ey[y - 2 : y + 3, x + 5 : u - 4].max(0),
        ey[v - 2 : v + 3, x + 5 : u - 4].max(0),
        ex[y + 5 : v - 4, x - 2 : x + 3].max(1),
        ex[y + 5 : v - 4, u - 2 : u + 3].max(1),
    )
    values = [
        0.40 * float(np.mean(edge > 17))
        + 0.60 * float(np.mean(np.minimum(90, edge))) / 90
        for edge in edges
    ]
    if min(values) < 0.16 or any(np.mean(edge > 18) < 0.80 for edge in edges):
        return 0.0
    if min(x, y, w - u, h - v) > 13:
        outs = [
            float(np.mean(tile > 24))
            for tile in (
                ey[y - 11 : y - 6, x:u],
                ey[v + 6 : v + 12, x:u],
                ex[y:v, x - 11 : x - 6],
                ex[y:v, u + 6 : u + 12],
            )
        ]
        if sum(v > 0.36 for v in outs) > 1:
            return 0.0
    return 0.75 * sum(values) / 4 + 0.25 * min(values)


def possible(maps):
    for direction, source in enumerate(maps):
        mat = source.T.copy() if direction else source
        for level in (24, 68):
            sides_found = sides(mat, level)
            for i, (y, x, u) in enumerate(sides_found):
                for v, a, b in sides_found[:i]:
                    height = abs(y - v)
                    if not 27 <= height < 445:
                        continue
                    if (
                        abs(a - x) > 17
                        or abs(b - u) > 17
                        or max(u - x, b - a) > height * 6
                    ):
                        continue
                    if height > max(u - x, b - a) * 6:
                        continue
                    top, bottom = sorted((y, v))
                    for left_edge, r in [(x, u), (a, b), (max(x, a), min(u, b))]:
                        box = (left_edge, top, r, bottom)
                        yield (top, left_edge, bottom, r) if direction else box


def rectangles(rgb, objects):
    maps = gradients(rgb)
    boxes = set(possible(maps))
    for obj in objects:
        a = obj["box"]
        if min(dimension(a)) > 22:
            boxes.add(tuple(a))
    picked = []
    for b in sorted(boxes)[:2600]:
        w, h = dimension(b)
        if w > 7 * h or h > 4 * w or area(b) > rgb.shape[0] * rgb.shape[1] * 0.115:
            continue
        q = quality(maps, b)
        if q < 0.47:
            continue
        picked.append((q, b))
    out = []
    for q, b in sorted(
        picked, key=lambda v: v[0] * min(1, area(v[1]) / 19000) ** 0.35, reverse=True
    ):
        if any(area(cover(b, a)) > 0.80 * max(area(a), area(b)) for v, a in out):
            continue
        out.append((q, b))
        if len(out) >= 160:
            break
    return [dict(frame(*b), border=round(q, 3)) for q, b in out]


def surfaces(rgb, resources, boxes, lines, *, calibrate=False):
    """Select a set of distinct, independent picture-caption associations.
    Tight boxes around individual words can be pictures or labels themselves.
    """
    candidates = list(boxes)
    for stage in ("smaller", "standard", "larger"):
        for v in resources[stage]["objs"]:
            b = v["box"]
            if min(dimension(b)) < 32 or area(b) < 1900 or v["square"] < 0.55 * area(b):
                continue
            if not any(
                area(cover(b, o["box"])) > 0.86 * max(area(b), o["square"])
                for o in boxes
            ):
                candidates.append(v)
    ranked = []
    for v in candidates:
        b = v["box"]
        w, h = dimension(b)
        x, y = center(b)
        if min(w, h) < 30 or w > 6 * h or h > 4 * w:
            continue
        if w > 505 or h > 310:
            continue
        inside = [
            j
            for j, s in enumerate(lines)
            if box_dist(b, center(s["box"])) < 1
            and (
                abs(center(s["box"])[1] - y) < 0.35 * h
                or dimension(s["box"])[1] > h * 0.36
            )
        ]
        if len(inside) > 1:
            continue
        agreement = 0
        for tag in ("standard", "smaller", "larger"):
            if any(
                area(cover(b, o["box"])) > 0.76 * max(area(b), area(o["box"]))
                for o in resources[tag]["objs"]
            ):
                agreement += 1
        q = v.get("border", 0.0)
        if (q < 0.55 and agreement == 0) or (q == 0 and agreement < 1):
            continue
        for j, line in enumerate(lines):
            if inside and j not in inside:
                continue
            r = line["box"]
            rw, rh = dimension(r)
            u, t = center(r)
            if not inside and (w < 0.40 * rw or h < 1.1 * rh):
                continue
            dx = abs(x - u)
            dy = abs(y - t)
            if inside:
                if dx > w * 0.43 or dy > h * 0.44:
                    continue
                price = dx * 0.16 + dy * 0.23 + 42 * (min(w, h) < 41)
                if dx > w * 0.31 or dy > h * 0.32:
                    price += 18
            else:
                horizontal = dx > w * 0.47 and dy <= max(26, 0.42 * h)
                vertical = dy > h * 0.47 and dx <= max(29, 0.42 * w)
                if not horizontal and not vertical:
                    continue
                gap = max(0.0, dx - (w + rw) / 2) + max(0.0, dy - (h + rh) / 2)
                if gap > 116 or min(w, h) < 41:
                    continue
                if gap > 82 and (min(dx, dy) > 19 or not (q > 0.56 or agreement >= 1)):
                    continue
                price = (
                    22
                    + gap * 0.68
                    + 0.74 * (dy if horizontal else dx)
                    + 0.05 * max(dx, dy)
                )
            if not q:
                price += 9
            value = (
                price
                - 46 * q
                - 7 * agreement
                - 24 * min(1.0, area(b) / 17300)
                - 4 * min(3.0, area(b) / 15900)
            )
            if value < 39 or (
                (q > 0.56 or agreement >= 1)
                and price < 126
                and min(dx, dy) < 23
                and max(w, h) > 94
            ):
                ranked.append((value, price, v, j, agreement))
    selected = []
    owned = set()
    from . import captions

    offsets = captions.costs(ranked, lines) if calibrate else {}

    def price(candidate):
        v, cost, o, j, agr = candidate
        # A high contrast detail in the middle can be sharper than
        # the outside of a picture. Prefer a complete silhouette observed
        # at several scales if it supports the same printed caption.
        b = o["box"]
        a = area(b)
        for score, t, r, i, agreement in ranked:
            if i != j or agreement < 2 or t > cost + 18:
                continue
            u = r["box"]
            if (
                1.30 * a < area(u) < 4.1 * a
                and area(cover(b, u)) > 0.80 * a
                and labels.box_dist(u, center(lines[j]["box"])) > 1
            ):
                v += 48
                break
        return v + offsets.get(id(candidate), 0)

    for v, cost, o, j, repeats in sorted(ranked, key=price):
        if j in owned:
            continue
        if any(
            area(cover(o["box"], t["box"])) > 0.18 * min(area(o["box"]), area(t["box"]))
            for t in selected
        ):
            continue
        observation = dict(o, id=j, cost=round(cost))
        if (
            calibrate
            and offsets
            and any(
                entry[2] is o and entry[3] == j and id(entry) in offsets
                for entry in ranked
            )
        ):
            observation["caption_pattern"] = True
        selected.append(observation)
        owned.add(j)
    if len(selected) == 1 and not selected[0].get("border"):
        return []
    return selected
