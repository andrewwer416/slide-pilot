"""One-to-one caption ownership for repeated picture layouts."""

from collections import defaultdict
from math import hypot

from .labels import box_dist, center, dimension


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
