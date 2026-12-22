"""Find a pair of open lists, even when their text also appears in a table.

Locate every occurrence of each subject. Require a coherent printed column
on each side AND independent support from arrows spanning the column gap.
Use only the two contacts of each visible shaft to decide the assignment.
"""

from itertools import combinations
from statistics import median

import numpy as np

from . import ribbons, ridges
from .inventory import token
from .labels import center, dimension


def columns(words, prior, minimum):
    candidates = []
    for v in prior:
        name = token(v.get("text") or "")
        if name not in words:
            continue
        if v.get("tool") and token(v["tool"]) != name:
            continue
        b = v["box"]
        w, h = dimension(b)
        if h < 9 or w < h * 0.19:
            continue
        candidates.append((name, tuple(b)))
    if not minimum <= len(candidates) <= min(80, 8 * minimum):
        return
    seen = set()

    def align(b, j):
        return b[j] if j != 1 else center(b)[0]

    for _, ref in candidates:
        h = dimension(ref)[1]
        for j in (0, 1, 2):
            group = tuple(
                sorted(
                    {
                        (b, k)
                        for k, b in candidates
                        if 0.59 * h <= dimension(b)[1] <= 1.65 * h
                        and abs(align(b, j) - align(ref, j)) < 0.85 * h
                    },
                    key=lambda v: (center(v[0])[1], v),
                )
            )
            if len(group) < 3 or group in seen:
                continue
            seen.add(group)
            if len({k for b, k in group}) < len(group):
                continue
            if any(b[1] - a[3] < 0.43 * h for (a, _), (b, _) in zip(group, group[1:])):
                continue
            if group[-1][0][3] - group[0][0][1] < 5.1 * h:
                continue
            yield group


def anchor(p, other, boxes, side):
    """Find an unambiguous nearby word on the outward tangent."""
    tangent = p - other
    length = np.linalg.norm(tangent)
    if length < 1:
        return
    direction = tangent / length
    if side * direction[0] < 0.27:
        return
    scores = []
    for i, box in enumerate(boxes):
        h = dimension(box)[1]
        dx = side * ((box[0] if side > 0 else box[2]) - p[0])
        off = center(box)[1] - p[1]
        if not -0.22 * h <= dx <= 2.1 * h or abs(off) > 2.25 * h:
            continue
        along = max(0, dx) * direction[1] / abs(direction[0])
        miss = min(abs(off), abs(off - along))
        if miss > 1.16 * h:
            continue
        scores.append(((0.31 * max(0, dx) + 0.36 * abs(off) + 0.64 * miss) / h, i))
    if not scores:
        return
    scores.sort()
    if len(scores) > 1 and scores[1][0] - scores[0][0] < 0.53:
        return
    return scores[0][1]


def crossing(rgb, a, b, confirmed=()):
    """Register independently traced strokes against visible contacts.

    On open lists use neighboring arrowheads. Inside two known enclosures
    allow distinct complete lines from the component trace as references.
    """
    h = median(dimension(v)[1] for v in a + b)
    left_edge = max(v[2] for v in a) + 1
    u = min(v[0] for v in b) - 1
    t = max(0, int(min(v[1] for v in a + b) - h))
    d = int(max(v[3] for v in a + b) + h)
    width = u - left_edge
    if width < max(80, h * 2.75) or width > min(1240 if confirmed else 740, 23 * h):
        return
    if min(a[-1][3], b[-1][3]) - max(a[0][1], b[0][1]) < h * 2.8:
        return
    seen = {}
    candidates = []
    for name, m in ribbons.inks(rgb[t:d, left_edge:u]):
        if m.mean() > 0.19:
            continue
        for p, q, r, _, _, signal in ridges.strokes(m, limit=52):
            if q[0] < p[0]:
                p, q, signal = q, p, signal[::-1]
            if q[0] - p[0] < 0.56 * width or r > min(18, 0.48 * h):
                continue
            if p[0] < 0.9 or q[0] > width - 1.9:
                continue
            heads = [ridges.headscore(s, r) for s in (signal, signal[::-1])]
            p, q = p + (left_edge, t), q + (left_edge, t)
            i, j = anchor(p, q, a, -1), anchor(q, p, b, 1)
            if i is None or j is None:
                continue
            ends = np.rint([p, q]).astype(int).tolist()
            key = i, j + len(a)
            obs = dict(
                layer=name,
                width=float(r),
                ends=ends,
                curve=ends,
                heads=list(map(float, heads)),
            )
            if max(heads):
                seen.setdefault(key, obs)
            else:
                candidates.append((key, obs))
    # Some small or open arrowheads disappear on binarization. Require a
    # measured shaft, with BOTH endpoints on the same margins as at least
    # two independently witnessed arrows of that color and weight.
    evidence = list(seen.values())
    by_key = {(i, j): obs for i, j, obs in confirmed}
    for key, obs in candidates:
        prior = by_key.get(key)
        if prior is None or key in seen or prior["layer"] != obs["layer"]:
            continue
        if max(
            np.linalg.norm(np.subtract(x, y))
            for x, y in zip(obs["ends"], prior["ends"])
        ) > max(4, 0.15 * h):
            continue
        evidence.append(obs)
        seen[key] = obs
    for key, obs in candidates:

        def agrees(other):
            if other["layer"] != obs["layer"]:
                return False
            if abs(other["width"] - obs["width"]) > max(1, 0.28 * obs["width"]):
                return False
            return all(
                abs(p[0] - q[0]) <= max(3, 0.32 * h)
                for p, q in zip(other["ends"], obs["ends"])
            )

        if sum(agrees(v) for v in evidence) >= 2:
            seen.setdefault(key, obs)
    if len(seen) < 3:
        return
    left = {i for i, j in seen}
    right = {j for i, j in seen}
    if (
        len(left) < 2
        or len(right) < 2
        or (len(left) + len(right)) < 0.7 * (len(a) + len(b))
    ):
        return
    return [(i, j, obs) for (i, j), obs in seen.items()]


def find(rgb, words, prior):
    from . import unlisted

    if not 4 <= len(words) <= 32:
        return
    pool = {token(v["text"]): v["text"] for v in prior if unlisted.nearby(v)}
    for candidates in ({**pool, **words}, words):
        groups = sorted(
            columns(candidates, prior, len(words)), key=lambda g: center(g[0][0])[0]
        )
        if len(groups) > 26:
            continue
        chosen = []
        for a, b in combinations(groups, 2):
            labels = {k for box, k in a + b}
            if not words.keys() <= labels or len(labels) > 1.6 * len(words):
                continue
            if len(labels) != len(a) + len(b):
                continue
            edges = crossing(rgb, [box for box, k in a], [box for box, k in b])
            if not edges:
                continue
            sites = a + b
            used = {sites[i][1] for s, t, o in edges for i in (s, t)}
            if not (labels - words.keys()) <= used:
                continue
            lines = [
                dict(text=candidates[k], box=list(box), kind="visual", read="aligned")
                for box, k in sites
            ]
            chosen.append((lines, edges, len(a)))
        if len(chosen) == 1:
            return chosen[0]
        if len(chosen) > 1:
            return


def interior(rgb, entries, reserve, groups):
    """An item omitted within a well defined column may still be visible.

    Only admit text between two peers or one more row aligned with the
    other column, next to a physical shaft. This does not attach the other
    end. An assignment still requires verification along the whole route.
    """
    from . import unlisted

    if len(groups) != 2 or min(map(len, groups)) < 3 or len(entries) > 36:
        return []
    if not reserve or len(reserve) > 94:
        return []
    known = {token(v["text"]): v for v in entries}
    sets = [{token(t) for t in g} for g in groups]
    if (
        len(known) != len(entries)
        or sets[0] & sets[1]
        or set.union(*sets) != known.keys()
    ):
        return []
    banks = [[known[k]["box"] for k in s] for s in sets]
    banks.sort(key=lambda boxes: min(v[0] for v in boxes))
    h = median(dimension(v)[1] for v in banks[0] + banks[1])
    if h < 10:
        return []
    if min(v[0] for v in banks[1]) - max(v[2] for v in banks[0]) < h * 4:
        return []
    fits = []
    for side, boxes in enumerate(banks):
        if any(not 0.66 * h <= dimension(b)[1] <= 1.57 * h for b in boxes):
            return []

        def coords(b):
            return (b[0], center(b)[0], b[2])

        spans = np.ptp([coords(b) for b in boxes], axis=0)
        index = int(np.argmin(spans))
        if spans[index] > h * 0.91:
            return []
        axis = median(coords(b)[index] for b in boxes)
        ys = [center(b)[1] for b in boxes]
        opposite = [center(b)[1] for b in banks[1 - side]]
        for v in reserve:
            if not unlisted.nearby(v) or token(v["text"]) in known:
                continue
            b = v["box"]
            y = center(b)[1]
            if min(abs(y - z) for z in ys) < 2 * h:
                continue
            if not min(ys) < y < max(ys):
                if (
                    min(abs(y - z) for z in opposite) > 0.52 * h
                    or sum(min(abs(t - z) for z in opposite) < 0.55 * h for t in ys) < 2
                    or token(v["text"]) != token(v.get("tool") or "")
                ):
                    continue
            if (
                abs(coords(b)[index] - axis) > 0.67 * h
                or not 0.73 * h <= dimension(b)[1] <= 1.43 * h
            ):
                continue
            fits.append((side, v))
    if (
        not fits
        or len(fits) > len(known) * 0.45
        or len({token(v["text"]) for _, v in fits}) != len(fits)
    ):
        return []
    left_edge = int(min(v[2] for v in banks[0]) - h)
    r = int(max(v[0] for v in banks[1]) + h)
    extent = banks[0] + banks[1] + [v["box"] for side, v in fits]
    t = max(0, int(min(v[1] for v in extent) - h))
    d = int(max(v[3] for v in extent) + h)
    if left_edge < 0 or r - left_edge > min(24 * h, 810):
        return []
    found = set()
    for name, m in ribbons.inks(rgb[t:d, left_edge:r]):
        if m.mean() > 0.2:
            continue
        for p, q, s, _, _, f in ridges.strokes(m, limit=35):
            if abs(q[0] - p[0]) < (r - left_edge) * 0.4 or s > 0.41 * h:
                continue
            if not (ridges.headscore(f, s) or ridges.headscore(f[::-1], s)):
                continue
            p, q = sorted([p + (left_edge, t), q + (left_edge, t)], key=lambda v: v[0])
            for i, (side, v) in enumerate(fits):
                b = v["box"]
                hit = anchor(q, p, [b], 1) if side else anchor(p, q, [b], -1)
                if hit is not None:
                    found.add(i)
                    continue
                # A diagonal crossing the full row gap may start well
                # inside it. Allow the label back into consideration only
                # when the other terminal is clear, both banks have the
                # same row, and there is no competing label on either side.
                tip, other = (q, p) if side else (p, q)
                if abs(tip[1] - other[1]) < abs(tip[0] - other[0]):
                    continue
                if anchor(other, tip, banks[1 - side], -1 if side else 1) is None:
                    continue
                if (
                    min(abs(center(c)[1] - center(b)[1]) for c in banks[1 - side])
                    > 0.52 * h
                ):
                    continue
                if (
                    abs(tip[1] - center(b)[1]) > 1.45 * h
                    or abs(tip[0] - b[0 if side else 2]) > 3.5 * h
                ):
                    continue
                if any(abs(tip[1] - center(c)[1]) < 2.6 * h for c in banks[side]):
                    continue
                if token(v["text"]) == token(v.get("tool") or ""):
                    found.add(i)
    return [fits[i][1] for i in sorted(found)]
