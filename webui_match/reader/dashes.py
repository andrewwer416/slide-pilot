"""Very long dashes may leave just two visible strokes between two objects.
Only consider them when a separate dashed route on the same page establishes
the ink convention. A plain line ending in a gap is not a complete link.
"""

from itertools import combinations
from math import dist

import numpy as np

from . import geometry, patterns, proof


def sample(profiles, pts):
    h, w = profiles.ridge.shape
    x, y = patterns.samples(pts)
    x = x.clip(1, w - 2)
    y = y.clip(1, h - 2)
    opts = np.array([(0, 0), (-1, 0), (0, 1), (1, 0), (0, -1)])
    xx = x + opts[:, 0:1]
    yy = y + opts[:, 1:2]
    s = profiles.ridge[yy, xx]
    j = s.argmax(0), np.arange(len(x))
    r = s[j]
    on = r >= max(22, np.percentile(r, 72) * 0.57)
    if on.sum() < 26:
        return
    fg = profiles.rgb[yy[j], xx[j]][on]
    return on, np.median(fg, 0)


def styles(broken, profiles):
    for path in broken.get("paths", ()):
        if len(path["ends"]) != 2 or path["blocked"] or not 176 < path["length"] < 3500:
            continue
        pts = proof.route(
            dict(path=path["edges"], ends=[e["xy"] for e in path["ends"]])
        )
        if len(pts) < 2:
            continue
        evidence = sample(profiles, pts)
        if evidence is None:
            continue
        on, color = evidence
        gaps = np.diff(np.flatnonzero(on))
        good = gaps[gaps >= 4]
        if len(good) < 4 or len(good) > 125:
            continue
        median = np.median(good)
        if np.mean(np.abs(good - median) <= max(3, median * 0.4)) < 0.68:
            continue
        if np.ptp(color) < 45:
            continue
        yield color


def verify(resources, profiles, lines):
    from .network import contacts

    conventions = list(styles(resources.get("broken", {}), profiles))
    if not conventions:
        return
    shape = resources["outer"]
    candidates = []
    for item in contacts(shape, lines):
        if len(item["hits"]) != 1:
            continue
        p = shape["paths"][item["index"]]
        if not 40 <= p["length"] <= 145 or len(p["ends"]) != 2 or p["dots"]:
            continue
        v = next(iter(item["hits"].values()))
        if v["card"] is None or v["cost"] > 18:
            continue
        head, tail = p["ends"][:: 1 if not v["tip"] else -1]
        a, b = head["xy"], tail["xy"]
        if dist(a, b) < 0.73 * p["length"] or tail["tip"] > 53:
            continue
        candidates.append((v["label"], head, tail))
    if len(candidates) > 40:
        return
    for (i, t, a), (j, u, b) in combinations(candidates, 2):
        p, q = a["xy"], b["xy"]
        v, w = t["xy"], u["xy"]
        if i == j or max(t["tip"], u["tip"]) < 98:
            continue
        if min(t["tip"], u["tip"]) > 59:
            continue
        axis = np.asarray(geometry.unit(p, q))
        if min(geometry.dot(axis, b["axis"]), -geometry.dot(axis, a["axis"])) < 0.978:
            continue
        gap = dist(p, q)
        if not 12 < gap < 54:
            continue

        def miss(z):
            return abs(axis[0] * (z[1] - p[1]) - axis[1] * (z[0] - p[0]))

        if max(miss(v), miss(w)) > 11 or min(miss(v), miss(w)) > 4:
            continue
        # Use the axis of the dashes at the two plain ends. An arrow
        # may have thinned to one wing instead of the head.
        left, right = dist(v, p), dist(w, q)
        if not 0.72 < left / right < 1.39 or not 0.19 < gap / min(left, right) < 0.70:
            continue
        start, end = (
            np.rint(np.array(p) - axis * np.array(left)),
            np.rint(np.array(q) + axis * np.array(right)),
        )
        first = sample(profiles, [start.tolist(), p])
        last = sample(profiles, [q, end.tolist()])
        if first is None or last is None:
            continue
        if min(first[0].mean(), last[0].mean()) < 0.81:
            continue
        if np.max(np.abs(first[1] - last[1])) > 28:
            continue
        if not any(np.max(np.abs(first[1] - color)) < 36 for color in conventions):
            continue
        gap_ink = profiles.sample(p, q, 2)[0]
        if np.mean(gap_ink[3:-3].max(1) > 31) > 0.17:
            continue
        if (
            geometry.maximum(profiles.layers[3], np.mean([p, q], 0), round(gap / 2))
            > 95
        ):
            continue
        pts = [start.astype(int).tolist(), end.astype(int).tolist()]
        tips = [
            dict(d, xy=x, axis=geometry.unit(x, y))
            for d, x, y in ((t, *pts), (u, *pts[::-1]))
        ]
        yield dict(
            ends=tips,
            edges=[pts],
            dots=[],
            length=round(dist(*pts), 1),
            blocked=False,
            interval=[p, q],
        )
