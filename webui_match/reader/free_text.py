"""Trace individual arrows between unframed words.

A verb may repeat a noun printed at one end. Resolve the instance at the
end of the line, verifying each direction separately on parallel shafts.
"""

from collections import Counter
from math import dist
from statistics import median

import cv2
import numpy as np

from . import frame_paths, ridges, sites
from .inventory import token
from .labels import box_dist, center, dimension


def owner(p, q, sites_, h):
    unit = (p - q) / dist(p, q)
    ahead = p + unit * h * 1.30
    scored = []
    for i, v in enumerate(sites_):
        b = v["box"]
        gap = box_dist(b, p)
        if gap > h * 1.78:
            continue
        projected = min(box_dist(b, p + (ahead - p) * a) for a in (0.32, 0.69, 1))
        if projected > 0.61 * h:
            continue
        if (np.subtract(center(b), p) @ unit) < -0.06 * h:
            continue
        scored.append(((gap + 0.45 * projected) / h, i))
    scored.sort()
    if not scored or (len(scored) > 1 and scored[1][0] - scored[0][0] < 0.45):
        return
    return scored[0][1]


def shafts(m, words, h):
    for p, q, r, _, _, f in ridges.strokes(m, limit=110):
        if dist(p, q) < max(45, 2.35 * h) or r > 0.36 * h:
            continue
        heads = [
            bool(ridges.headscore(s, r)) or frame_paths.flared(m, [a, b])
            for a, b, s in ((p, q, f), (q, p, f[::-1]))
        ]
        if sum(heads) != 1:
            continue
        if heads[0]:
            p, q = q, p
        i, j = owner(p, q, words, h), owner(q, p, words, h)
        if i is None or j is None or i == j:
            continue
        if token(words[i]["text"]) == token(words[j]["text"]):
            continue
        middle = np.linspace(p, q, 23)[2:-2]
        if any(
            box_dist(v["box"], x) < 1
            for k, v in enumerate(words)
            if k not in (i, j)
            for x in middle
        ):
            continue
        points = np.rint([p, q]).astype(int).tolist()
        yield dict(
            a=i,
            b=j,
            path=[points],
            ends=points,
            native=False,
            reason="matched",
            stage="arrows between words",
            support=["ink width", "terminal flare"],
            joints=[],
            sockets=[None, None],
            surfaces=[None, None],
        )


def resolve(rgb, lines, subjects, loose=()):
    names = {token(s) for s in subjects}
    if not 3 <= len(names) == len(subjects) <= 32:
        return
    words = [v for v in lines if token(v["text"]) in names]
    if not len(names) <= len(words) <= len(names) * 1.5:
        return
    if {token(v["text"]) for v in words} != names:
        return
    heights = [dimension(v["box"])[1] for v in words]
    h = median(heights)
    if not 10 <= h <= 100 or min(heights) < 0.56 * h or max(heights) > 1.78 * h:
        return
    if any(dimension(v["box"])[0] < 0.54 * h for v in words):
        return
    from . import unlisted

    candidates = [
        v
        for v in loose
        if unlisted.nearby(v)
        and token(v["text"]) not in names
        and 0.73 * h < dimension(v["box"])[1] < 1.35 * h
        and dimension(v["box"])[0] > h
    ]
    if len(candidates) <= 24:
        words.extend(
            dict(v, discovery="shaft contact", read="local agreement")
            for v in candidates
        )
    # Use neutral ink here. The color-separated illustration reader checks
    # pictures first. Reject a dense full-page image or a whole paper fill.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = (gray < 182).astype(np.uint8)
    if not 0.002 < m.mean() < 0.106:
        return
    rows = list(shafts(m, words, h))
    if len(rows) < 3:
        return
    used = {i for r in rows for i in (r["a"], r["b"])}
    seen = {token(words[i]["text"]) for i in used}
    if len(seen) != len(used) or not names <= seen or len(seen) > 1.5 * len(names):
        return
    ordered = Counter((r["a"], r["b"]) for r in rows)
    if max(ordered.values()) > 1:
        return
    # In this layer repeated opposing arrows provide evidence that the
    # printed words are the terminals rather than an annotation on a map.
    if not any((j, i) in ordered for i, j in ordered):
        return
    order = sorted(used)
    compact = [dict(words[i], role="node") for i in order]
    remapped = [dict(r, a=order.index(r["a"]), b=order.index(r["b"])) for r in rows]
    return sites.finalize(
        compact,
        remapped,
        True,
        subjects,
        dict(convention="arrows between words", tested=len(rows)),
    )
