"""An independent measurement of long strokes in the raw slide."""

from collections import defaultdict
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from . import anchors, geometry


@dataclass(frozen=True)
class Run:
    begin: int
    end: int
    level: int
    vertical: bool
    confidence: int
    strength: int

    def point(self, x):
        return (self.level, x) if self.vertical else (x, self.level)

    @property
    def ab(self):
        return (self.point(self.begin), self.point(self.end))


def axis(profiles, vertical):
    # A long line can be visually erased by another color as they cross.
    # Require agreement between the learned mask and the original pixels.
    ridge = profiles.ridge
    wires, joins, card, text, arrow = profiles.layers
    if vertical:
        ridge, wires, card, text = [s.T.copy() for s in (ridge, wires, card, text)]
    inside = (card > 174) | (text > 143)
    mask = ((ridge >= 23) & (wires >= 9) & ~inside).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8))
    spans = np.transpose(np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)))
    spans = spans.reshape(-1, 2, 2)
    spans = spans[spans[:, 1, 1] - spans[:, 0, 1] > 31]
    if len(spans) > 1700:
        return
    rows = []
    for (i, x), (_, u) in spans.tolist():
        value = int(ridge[i, x:u].mean())
        confidence = int(wires[i, x:u].mean())
        if value < 26 or confidence < 63:
            continue
        score = (value + confidence * 0.15) * min(1, (u - x) / 70) ** 0.4
        rows.append((score, i, x, u, value, confidence))
    seen = []
    for _, y, x, u, value, confidence in sorted(rows, reverse=True):

        def same_line(r):
            delta = abs(r.level - y)
            a, b = max(x, r.begin), min(u, r.end)
            if delta >= 6 or b - a <= 0.47 * min(u - x, r.end - r.begin):
                return False
            if delta < 3 or b - a < 32 or min(r.confidence, confidence) < 195:
                return True
            # Two parallel ridges may be separated by only a few pixels.
            # Confirm that a darker or lighter trough persists between
            # them before suppressing one as a thick edge of the other.
            low, t = sorted((r.level, y))
            cut = ridge[low : t + 1, a:b]
            low = cut[1:-1].min(axis=0)
            edge = np.minimum(cut[0], cut[-1])
            return float(np.mean((edge > 45) & (low < 0.74 * edge))) < 0.58

        if any(same_line(r) for r in seen):
            continue
        tips = arrow[x:u, y] if vertical else arrow[y, x:u]
        if len(tips) < 94 and (tips > 100).mean() > 0.27:
            continue
        r = Run(x, u - 1, y, vertical, confidence, value)
        seen.append(r)
        yield r


def all_runs(profiles):
    return [r for vert in (False, True) for r in axis(profiles, vert)]


def marks(layers):
    count, _, stats, pts = cv2.connectedComponentsWithStats(
        (layers[1] >= 125).astype(np.uint8)
    )
    return [
        tuple(map(round, p))
        for p, s in zip(pts[1:], stats[1:])
        if 28 <= s[4] < 1800 and min(s[2:4]) > 0.53 * max(s[2:4])
    ]


def turns(runs, tips=None):
    candidates = defaultdict(list)
    for i, x in enumerate(runs):
        for j, y in enumerate(runs[:i]):
            if x.vertical == y.vertical:
                continue
            for k, p in enumerate(x.ab):
                for end_index, q in enumerate(y.ab):
                    d = dist(p, q)
                    if d > 15:
                        continue
                    if tips is not None and geometry.maximum(tips, p, 13) > 110:
                        continue
                    intersection = (
                        (x.level, y.level) if x.vertical else (y.level, x.level)
                    )
                    candidates[i, k].append((d, j, end_index, intersection))
                    candidates[j, end_index].append((d, i, k, intersection))
    out = {}
    for k, v in candidates.items():
        d, i, j, p = min(v)
        if min(candidates[i, j])[1:3] == k:
            out[k] = (i, j, p)
    return out


def legs(profiles, runs, dots, links, objs, terms):
    stick = []
    for i, r in enumerate(runs):
        if r.confidence < 104:
            continue
        for j, p in enumerate(r.ab):
            if (i, j) in links:
                continue
            q = r.ab[1 - j]
            item = dict(
                xy=p,
                axis=geometry.unit(p, q),
                tip=geometry.maximum(profiles.layers[4], p, 13),
            )
            stick.append(
                dict(ends=[item], length=dist(p, q), blocked=False, index=i, side=j)
            )
    anchors.projections(stick, objs)
    bound = anchors.bind_cards(objs, terms)
    offs = anchors._alignments(terms, stick)
    for piece in stick:
        i, j = piece["index"], piece["side"]
        item = piece["ends"][0]
        t = anchors.nearest(item, objs, terms, bound, offs)
        if not t or t["cost"] > 40:
            continue
        pts = [item["xy"]]
        for _ in range(7):
            r = runs[i]
            p, q = r.ab[j], r.ab[1 - j]
            for d in dots:
                x, y = d[:: -1 if r.vertical else 1]
                if (
                    abs(y - r.level) < 6
                    and r.begin - 13 < x < r.end + 13
                    and dist(p, d) > 18
                ):
                    yield (t["label"], item, pts + [d], True)
            turn = links.get((i, 1 - j))
            if not turn:
                pts = pts + [q]
                break
            i, j, v = turn
            if v in pts:
                break
            # A shallow line near its bend can look like a short additional
            # horizontal run. Offer the actual corner as a possible knot.
            if dots and len(pts) >= 2:
                yield (t["label"], item, pts + [v], False)
            pts = pts + [v]
        if len(pts) >= 2:
            yield (t["label"], item, pts, False)


def _vary(path, n):
    a, b = path[-2:]
    axis = geometry.unit(b, a)
    return (round(b[0] + axis[0] * n), round(b[1] + axis[1] * n))


def middle(profiles, pa, pb, da, db):
    p = pa[-1]
    q = pb[-1]
    length = dist(p, q)
    if length < 7:
        return [pa[:-1] + [p] + pb[-2::-1], [1, 0, 1, 0]]
    if length < 38:
        return
    if geometry.dot(geometry.unit(p, q), geometry.unit(p, pa[-2])) > 0.55:
        return
    if geometry.dot(geometry.unit(q, p), geometry.unit(q, pb[-2])) > 0.55:
        return
    if len(pa) == len(pb) == 2 and not da and not db:
        if geometry.dot(geometry.unit(p, pa[-2]), geometry.unit(q, pb[-2])) > 0:
            return
    a, b = pa[-2], pb[-2]
    for shrink in (0, 3, 7, 13, 23, 38):
        u = p if da else _vary(pa, shrink)
        v = q if db else _vary(pb, shrink)
        if min(dist(u, a), dist(b, v)) < 20:
            break
        if min(dist(u, a), dist(b, v)) < shrink:
            break
        profile = profiles.line(u, v)
        if profile and profile[0] > 0.90 and profile[2] > 0.84:
            return pa[:-1] + [u, v] + pb[-2::-1], profile
        if da and db:
            break


def bend(profiles, resources, terms, ends):
    runs = all_runs(profiles)
    if not 2 <= len(runs) <= 122:
        return []
    dots = marks(profiles.layers)
    links = turns(runs, profiles.layers[4])
    proposals = list(
        legs(profiles, runs, dots, links, resources["standard"]["objs"], terms)
    )
    if len(proposals) > 90:
        return []
    found = {}
    for k, (i, t, pa, da) in enumerate(proposals):
        for j, s, pb, db in proposals[:k]:
            if i == j or dist(pa[0], pb[0]) < 130:
                continue
            if (not da and not db and (pa[-1] != pb[0] or pb[-1] != pa[0])) and set(
                pa
            ) & set(pb):
                continue
            if pa[-1] == pb[0] and pb[-1] == pa[0]:
                if len(pa) < 3:
                    continue
                shape = pa, [1, 0, 1, 0]
            else:
                shape = middle(profiles, pa, pb, da, db)
            if not shape:
                continue
            points, profile = shape
            key = tuple(sorted((i, j)))
            if key in found:
                continue
            if len(points) > 14:
                continue
            # If there are separate marked hubs, reject a route that switches
            # to a color inconsistent with its own incoming and outgoing arms.
            if dots and len(points) >= 3 and not profiles.compatible(points):
                continue
            length = sum(dist(a, b) for a, b in zip(points, points[1:]))
            found[key] = dict(
                ends=[dict(t), dict(s)],
                edges=[points],
                length=round(length, 1),
                dots=[p for p in points if p in dots],
                blocked=False,
                profile=profile,
                form="bend",
            )
    return list(found.values())
