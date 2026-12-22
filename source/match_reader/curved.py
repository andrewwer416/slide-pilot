"""Measure curved arrows between labeled sites.

Thin the actual ink after masking the subjects. A fork is a set of possible
routes. Take opposite tangents at crossings. At a real fork a single stem
may feed multiple tips only when the terminal evidence selects that stem.
"""

from collections import defaultdict
from itertools import combinations
from math import dist
from statistics import median

import cv2
import numpy as np

from . import enclosures, frame_paths, geometry, proof, sites, unlisted
from .inventory import token
from .labels import center, dimension


def outside(ink, frames, margin):
    inside = np.zeros(ink.shape, np.uint8)
    for frame in frames:
        cv2.fillConvexPoly(inside, frame.hull, 1)
    if margin:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
        inside = cv2.dilate(inside, kernel)
    return (ink & (1 - inside)).astype(np.uint8)


def centerlines(rgb, ink):
    if not 0.0004 < ink.mean() < 0.12:
        return []
    n, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n > 16400:
        return []
    widths = stats[:, 2:4].max(axis=1)
    use = (widths >= 30) & (stats[:, 4] >= 45)
    use[0] = False
    if use.sum() > 600:
        return []
    mask = use[ids].astype(np.uint8)
    zero = np.zeros_like(mask)
    paths = geometry.ink_paths([zero] * 5, precomputed=mask, rgb=rgb, stitch=True)
    return [collapse_wings(path) for path in paths]


def collapse_wings(path):
    """Two short, symmetric arms pointing back along a longer shaft are
    evidence for an open arrowhead. Use their joint as the physical tip.
    """
    if not 3 <= len(path["ends"]) <= 10 or not 3 <= len(path["edges"]) <= 90:
        return path
    terminals = {tuple(t["xy"]): t for t in path["ends"]}
    arms = defaultdict(list)
    for part in path["edges"]:
        if len(part) < 2:
            continue
        arms[tuple(part[0])].append(part)
        arms[tuple(part[-1])].append(part[::-1])
    for origin, edges in arms.items():
        if len(edges) != 3:
            continue
        main, left, right = sorted(edges, key=lambda a: dist(a[0], a[-1]), reverse=True)
        first_pt, r = tuple(left[-1]), tuple(right[-1])
        if first_pt not in terminals or r not in terminals:
            continue
        a, b = dist(origin, first_pt), dist(origin, r)
        if not 6 <= b <= a <= min(40, 1.40 * b, 0.47 * dist(origin, main[-1])):
            continue
        axis = geometry.ray(main, 34)
        x, y = geometry.unit(origin, first_pt), geometry.unit(origin, r)
        projection = [geometry.dot(axis, v) for v in (x, y)]
        if min(projection) < 0.49 or abs(projection[0] - projection[1]) > 0.27:
            continue
        side = [axis[0] * v[1] - axis[1] * v[0] for v in (x, y)]
        if side[0] * side[1] > -0.13:
            continue
        terminals.pop(first_pt)
        terminals.pop(r)
        terminals[origin] = dict(xy=origin, axis=axis, open_head=True)
    return dict(path, ends=list(terminals.values()))


def outlines(rgb, frames, lines, loose, subjects):
    """Preserve separate sites even when several circles repeat one name."""
    if not 5 <= len(subjects) <= 42 or len(frames) > 110:
        return
    possible = [f for f in frames if f.shape == "oval" and min(dimension(f.box)) >= 48]
    if len(possible) < len(subjects) * 0.75:
        return
    w, h = [median(dimension(f.box)[k] for f in possible) for k in (0, 1)]
    objects = [
        f
        for f in possible
        if all(0.72 * a <= v <= 1.38 * a for v, a in zip(dimension(f.box), (w, h)))
    ]
    if not max(5, 0.78 * len(subjects)) <= len(objects) <= min(len(subjects) * 1.6, 60):
        return
    names = []
    roster = {token(v): v for v in subjects}
    if len(roster) != len(subjects):
        return
    for f in objects:

        def locate(values):
            return [
                v
                for v in values
                if v.get("text")
                and token(v["text"]) in roster
                and f.has(center(v["box"]), 2)
            ]

        hits = locate(lines) or [v for v in locate(loose) if unlisted.nearby(v)]
        if len(hits) == 1:
            term = hits[0]
            name = dict(term, text=roster[token(term["text"])])
        else:
            name = dict(text=None, box=list(f.box))
        names.append(dict(name, role="node", surface=list(f.box)))
    found = {token(v["text"]) for v in names if v["text"]}
    if len(found) < 0.77 * len(roster):
        return
    return objects, names


def approach(tip, frame, reach):
    """The final short tangent must approach the neighborhood of the owner."""
    p, unit = tip["xy"], np.array(tip["axis"])
    gap = -cv2.pointPolygonTest(frame.hull, tuple(map(float, p)), True)
    if gap < -1 or gap > reach:
        return
    q = np.subtract(p, unit * (gap + reach * 0.31))
    after = -cv2.pointPolygonTest(frame.hull, tuple(q), True)
    if gap > 0.27 * reach and after > reach * 0.23:
        return
    if after > gap + 0.12 * reach:
        return
    return max(0, gap) + max(0, after) * 0.8


def site(tip, frames, reach):
    candidates = []
    for i, f in enumerate(frames):
        score = approach(tip, f, reach)
        if score is not None:
            candidates.append((score, i))
    candidates.sort()
    if not candidates or candidates[0][0] > 1.06 * reach:
        return
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.23 * reach:
        return
    return candidates[0][1]


def walk(m, frames, path, u, v):
    i, p = u
    j, q = v
    if i == j or dist(p, q) < 32:
        return
    route = proof.route(dict(path=path["edges"], ends=[p, q]))
    if len(route) < 2 or dist(p, route[0]) > 3 or dist(q, route[-1]) > 3:
        return
    if sum(dist(first_pt, r) for first_pt, r in zip(route, route[1:])) > 2.05 * dist(
        p, q
    ):
        return
    marked = {tuple(t["xy"]) for t in path["ends"] if t.get("open_head")}
    flares = [
        tuple(part[0]) in marked or frame_paths.flared(m, part)
        for part in (route, route[::-1])
    ]
    return dict(
        a=i,
        b=j,
        ends=[list(p), list(q)],
        path=[route],
        native=False,
        reason="matched",
        stage="terminal walk",
        flares=flares,
        joints=[],
        sockets=[None, None],
        surfaces=[list(frames[k].box) for k in (i, j)],
        support=["centerline", "two contacts"],
    )


def links(path, frames, m, reach):
    if path.get("blocked") or not 2 <= len(path["ends"]) <= 6 or path["length"] < 40:
        return []
    feet = defaultdict(list)
    for t in path["ends"]:
        index = site(t, frames, reach)
        if index is not None:
            feet[index].append(t["xy"])
    if any(
        len(v) > 2 or len(v) == 2 and dist(*v) > 0.65 * reach for v in feet.values()
    ):
        return []
    if not 2 <= len(feet) <= 4:
        return []
    rows = []
    for i, j in combinations(feet, 2):
        options = []
        for p in feet[i]:
            for q in feet[j]:
                candidate = walk(m, frames, path, (i, p), (j, q))
                if candidate:
                    options.append(candidate)
        if options:
            rows.append(max(options, key=lambda r: sum(r["flares"])))
    if len(feet) == 2:
        return rows
    # An X has no shared origin. For a fan require one unique common
    # terminal, corroborated by an arrowhead on every other branch.
    groups = []
    for stem in feet:
        for inward in (False, True):
            accepted = [
                r
                for r in rows
                if (
                    (stem == r["a"] and r["flares"] == [inward, not inward])
                    or (stem == r["b"] and r["flares"] == [not inward, inward])
                )
            ]
            if len(accepted) == len(feet) - 1:
                groups.append(accepted)
    return groups[0] if len(groups) == 1 else []


def trace(rgb, frames, m, reach):
    return [
        row for path in centerlines(rgb, m) for row in links(path, frames, m, reach)
    ]


def resolve(rgb, frames, lines, loose, subjects):
    placed = outlines(rgb, frames, lines, loose, subjects)
    if not placed:
        return
    objects, names = placed
    h = median(min(dimension(f.box)) for f in objects)
    ink = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 172).astype(np.uint8)
    m = outside(ink, objects, max(4, round(0.04 * h)))
    rows = trace(rgb, objects, m, min(49, max(16, 0.33 * h)))
    if len(rows) < len(objects) * 0.83:
        return
    if len({i for r in rows for i in (r["a"], r["b"])}) < len(objects) * 0.78:
        return
    if sum(any(r["flares"]) for r in rows) < 0.69 * len(rows):
        return
    return sites.finalize(
        names, rows, True, subjects, dict(convention="curved arrows", tested=len(rows))
    )


def plain(rgb, lines, subjects):
    """A middle shade may carry the arrows while words are much darker.
    Require a distinct light paper and a supported printed name at each site.
    """
    names = {token(t) for t in subjects}
    if not 5 <= len(names) == len(subjects) <= 42:
        return
    labels = [dict(v, role="node") for v in lines if token(v["text"]) in names]
    if len(labels) != len(names) or {token(v["text"]) for v in labels} != names:
        return
    heights = [dimension(v["box"])[1] for v in labels]
    h = median(heights)
    if h < 10 or min(heights) < 0.58 * h or max(heights) > h * 1.85:
        return
    if not all(dimension(v["box"])[0] > 0.63 * h for v in labels):
        return
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if np.mean(gray > 239) < 0.73:
        return
    if np.mean(gray < 108) > 0.08:
        return
    sites_ = [enclosures.rectangle(v["box"]) for v in labels]
    m = outside(
        (gray >= 115) & (gray < 214) & (rgb.max(axis=2) - rgb.min(axis=2) < 38),
        sites_,
        1,
    )
    if not 0.0035 < m.mean() < 0.06:
        return
    # Smoothing suppresses isolated dark specks and tiny loops in a wide
    # pale stroke. Require the resulting route to lie on the source ink.
    smoothed = cv2.medianBlur(m, 3)
    candidates = trace(rgb, sites_, smoothed, min(51, h * 1.55))
    rows = [row for row in candidates if supported(m, row)]
    if len(rows) < max(4, len(labels) * 0.7) or len(rows) > len(labels) * 3.5:
        return
    if len({i for r in rows for i in (r["a"], r["b"])}) < len(labels) * 0.77:
        return
    if sum(any(r["flares"]) for r in rows) < 0.80 * len(rows):
        return
    return sites.finalize(
        labels, rows, True, subjects, dict(convention="gray arrows", tested=len(rows))
    )


def supported(m, row):
    track = row["path"][0]
    contact = []
    for a, b in zip(track, track[1:]):
        pts = np.linspace(a, b, max(2, round(dist(a, b))))
        x, y = np.rint(pts).astype(int).T
        contact.extend(m[y, x])
    if len(contact) < 25 or np.mean(contact) < 0.89:
        return False
    return bool(np.max(np.diff(np.r_[-1, np.flatnonzero(contact), len(contact)])) <= 4)
