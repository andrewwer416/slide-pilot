"""One-to-one caption ownership for repeated picture layouts."""

from collections import defaultdict
from math import hypot
from statistics import median

from .labels import box_dist, center, dimension


def crowded(rgb, lines, objects):
    """Measure a strip of repeated pictures when captions touch the next row.

    A tight crop of the word can be inside the *next* picture. Use visible
    rectangular rims and look for a repeated displacement among distinct
    centered captions. Two equally persuasive conventions must abstain.
    """
    if not 5 <= len(lines) <= 64:
        return []
    from . import frames

    # The learned mask can merge adjacent photographs or isolate only a
    # small detail inside a picture. Check the four actual borders.
    boxes = [
        o
        for o in frames.rectangles(rgb, objects)
        if o["border"] >= 0.69 and min(dimension(o["box"])) >= 36
    ]
    if not 5 <= len(boxes) <= 90:
        return []
    centers = [center(line["box"]) for line in lines]
    typical = median(dimension(line["box"])[1] for line in lines)

    def family(b):
        w, h = dimension(b["box"])
        return [
            o
            for o in boxes
            if all(
                abs(a - v) <= max(5, 0.09 * v)
                for a, v in zip(dimension(o["box"]), (w, h))
            )
        ]

    group = max(map(family, boxes), key=len)
    if len(group) < 5:
        return []
    if sum(sum(box_dist(o["box"], p) < 36 for o in group) > 1 for p in centers) < 2:
        return []
    offsets = {}
    for i, o in enumerate(group):
        x, y = center(o["box"])
        w, h = dimension(o["box"])
        for j, (u, v) in enumerate(centers):
            dx, dy = u - x, v - y
            # An oversized OCR region can include some of the next photo.
            # It cannot establish a layout or veto the other captions.
            if dimension(lines[j]["box"])[1] > 1.8 * typical:
                continue
            if abs(dx) < 0.31 * w and abs(dy) < 0.31 * h:
                return []
            if 3 <= box_dist(o["box"], (u, v)) <= 58 and min(abs(dx), abs(dy)) <= 18:
                offsets[i, j] = (dx, dy)
    if not 4 <= len(offsets) <= 220:
        return []
    votes = []
    for x, y in offsets.values():
        close = [
            (i, j) for (i, j), (u, v) in offsets.items() if hypot(x - u, y - v) <= 14
        ]
        support = min(len(set(s)) for s in zip(*close))
        votes.append((support, x, y))
    count, x, y = max(votes)
    if count < max(4, 0.56 * len(group)):
        return []
    if any(n >= count - 1 and hypot(x - u, y - v) > 30 for n, u, v in votes):
        return []
    dx, dy = map(
        median, zip(*(p for p in offsets.values() if hypot(x - p[0], y - p[1]) <= 14))
    )
    proposals = []
    for o in group:
        x, y = center(o["box"])
        options = [
            j
            for j, (u, v) in enumerate(centers)
            if hypot(u - x - dx, v - y - dy) < min(34, max(16, 1.55 * typical))
            and box_dist(lines[j]["box"], (x + dx, y + dy)) < 0.6 * typical
        ]
        proposals.append(options[0] if len(options) == 1 else None)
    return [
        dict(o, caption=j if proposals.count(j) == 1 else None)
        for o, j in zip(group, proposals)
    ]


def reserve_captions(objects, lines, attached):
    """Keep a missing caption from moving a neighboring name to a new picture.

    A flattened slide has no PDF image frames. Use a repeating, tightly
    aligned offset on several distinct surfaces. Only withdraw a distant
    alternative across the text, never add an owner or require one link per
    picture.
    """
    if not 4 <= len(attached) <= 120 or len(lines) > 100:
        return
    candidates = []
    for i, choices in attached.items():
        if not choices or any(cost < 0 for _, cost in choices):
            continue
        box = objects[i]["box"]
        x, y = center(box)
        w, h = dimension(box)
        if min(w, h) < 35:
            continue
        for j, cost in choices:
            label = lines[j]["box"]
            u, v = center(label)
            height = dimension(label)[1]
            if box_dist(box, (u, v)) > 1.4 * height or min(
                abs(u - x), abs(v - y)
            ) > max(9, 1.2 * height):
                continue
            candidates.append((i, j, u - x, v - y, w, h, cost))
    if not 4 <= len(candidates) <= 160:
        return
    for i, j, dx, dy, w, h, cost in candidates:
        peers = [
            (k, other)
            for k, other, u, v, a, b, _ in candidates
            if i != k
            and j != other
            and 0.62 < w / a < 1.62
            and 0.62 < h / b < 1.62
            and hypot(u - dx, v - dy) <= 26
        ]
        if len(peers) < 3 or min(len(set(col)) for col in zip(*peers)) < 3:
            continue
        x, y = center(lines[j]["box"])
        for k, owners in attached.items():
            if k == i or not any(q == j and price > cost + 30 for q, price in owners):
                continue
            u, v = center(objects[k]["box"])
            if dx * (x - u) + dy * (y - v) < 0:
                attached[k] = [(q, price) for q, price in owners if q != j]


def repeated(objects, lines):
    """Vote for the displacement of a caption, not for its nearest edge.

    A short word at the center of a long text box can be far from its
    picture. A longer word in the previous row can be physically closer.
    Accept a layout only when it repeats with independent pictures AND
    labels. One picture cannot acquire a label reserved for another.
    """
    photos = [i for i, v in enumerate(objects) if v.get("photo")]
    if len(photos) < 3 or len(photos) > 90 or len(lines) > 100:
        return {}
    candidates = []
    for i in photos:
        b = objects[i]["box"]
        x, y = center(b)
        w, h = dimension(b)
        if min(w, h) < 29 or any(box_dist(b, center(v["box"])) < 4 for v in lines):
            continue
        for j, v in enumerate(lines):
            u, t = center(v["box"])
            dx = u - x
            dy = t - y
            if max(abs(dx), abs(dy)) > 292:
                continue
            if abs(dx) > 0.45 * w and abs(dy) < max(14, min(31, 0.29 * h)):
                lack = abs(dy)
            elif abs(dy) > 0.45 * h and abs(dx) < max(14, min(31, 0.29 * w)):
                lack = abs(dx)
            else:
                continue
            if box_dist(b, (u, t)) > 176:
                continue
            candidates.append((i, j, dx, dy, w, h, lack))
    if not 3 <= len(candidates) <= 420:
        return {}
    costs = defaultdict(list)
    for i, j, dx, dy, w, h, lack in candidates:
        close = [
            (k, next_card, hypot(dx - u, dy - v))
            for k, next_card, u, v, a, b, _ in candidates
            if k != i
            and next_card != j
            and 0.65 < w / a < 1.54
            and 0.65 < h / b < 1.54
            and abs(dx - u) < 25
            and abs(dy - v) < 22
        ]
        support = min(
            len({k for k, next_card, d in close}),
            len({next_card for k, next_card, d in close}),
        )
        if support < 2:
            continue
        spread = sorted(v for k, next_card, v in close)[1]
        weight = lack + 0.16 * hypot(dx, dy) + 0.5 * spread - 6 * min(5, support)
        costs[i].append((weight, j))
    winners = {}
    for i, options in costs.items():
        options.sort()
        if len(options) > 1 and options[1][0] - options[0][0] < 10:
            continue
        winners[i] = options[0][1]
    return {
        i: j for i, j in winners.items() if sum(k == j for k in winners.values()) == 1
    }
