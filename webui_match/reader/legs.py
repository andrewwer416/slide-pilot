"""Recover right angle routes from actual intensities even when adjacent
parallel links collapse to a single line in a thresholded image.
"""

from collections import defaultdict
from math import dist

import numpy as np

from . import anchors, geometry, runs


def corners(rails, profiles):
    """Choose ends of perpendicular segments in both directions.
    Use the paint on the original arms to decide where one turn should
    fall if its vertical segment projects a few pixels past the elbow.
    """
    options = defaultdict(list)
    paints = {}

    def paint(i, j):
        if (i, j) not in paints:
            line = rails[i]
            p = line.ab[j]
            q = line.ab[1 - j]
            axis = np.array(geometry.unit(p, q))
            paints[i, j] = profiles.paint(
                p + axis * 13, p + axis * min(62, line.end - line.begin - 4)
            )
        return paints[i, j]

    tips = profiles.layers[4]
    for i, u in enumerate(rails):
        for k, v in enumerate(rails[:i]):
            if v.vertical == u.vertical:
                continue
            for a, p in enumerate(u.ab):
                for b, q in enumerate(v.ab):
                    d = dist(p, q)
                    if d > 18 or geometry.maximum(tips, p, 14) > 130:
                        continue
                    intersection = (
                        (u.level, v.level) if u.vertical else (v.level, u.level)
                    )
                    z = paint(i, a) - paint(k, b)
                    dc = np.max(np.abs(z - z.mean()))
                    if dc > 68:
                        continue
                    loss = (
                        d
                        + min(21, dc * 0.36)
                        + min(5, float(np.max(np.abs(z))) * 0.052)
                    )
                    options[i, a].append((loss, k, b, intersection))
                    options[k, b].append((loss, i, a, intersection))
    return {
        key: choice[1:]
        for key, t in options.items()
        for choice in [min(t)]
        if min(options[choice[1:3]])[1:3] == key
    }


def segments(profiles, objects, blocked):
    rails = runs.all_runs(profiles)
    if not 2 <= len(rails) <= 155:
        return []
    selected = []
    for r in rails:
        if r.end - r.begin < 36 or r.confidence < 111 or r.strength < 37:
            continue
        zone = (
            blocked[r.begin : r.end, r.level]
            if r.vertical
            else blocked[r.level, r.begin : r.end]
        )
        if np.mean(zone > 0) > 0.27:
            continue
        selected.append(r)
    links = corners(selected, profiles)
    keep = set()
    out = []
    for i in range(len(selected)):
        for j in range(2):
            if (i, j) in links or i in keep:
                continue
            path = [selected[i].ab[j]]
            a, b = i, j
            while len(path) <= 12:
                if a in keep:
                    break
                keep.add(a)
                turn = links.get((a, 1 - b))
                if turn is None:
                    path.append(selected[a].ab[1 - b])
                    break
                a, b, x = turn
                path.append(x)
            else:
                continue
            if len(path) < 3 or dist(path[0], path[-1]) < 120:
                continue
            if not profiles.compatible(path):
                # Antialiasing blends the paint with a gradient. The
                # core of a thin line is more diagnostic than its edges.
                def core(a, b):
                    x, y = (
                        np.rint(np.linspace(a, b, min(50, round(dist(a, b)))))
                        .astype(int)
                        .T
                    )
                    return np.median(profiles.rgb[y, x], axis=0)

                colors = np.array([core(x, y) for x, y in zip(path, path[1:])])
                chroma = colors - colors.mean(axis=1, keepdims=True)
                if np.max(np.ptp(chroma, axis=0)) > 50:
                    continue
            material = [
                np.mean(profiles.sample(x, y, 2)[0].max(1) > 24)
                for x, y in zip(path, path[1:])
            ]
            if min(material) < 0.85:
                continue
            ends = [
                dict(
                    xy=p[0],
                    axis=geometry.unit(p[0], p[1]),
                    tip=geometry.maximum(profiles.layers[4], p[0], 11),
                )
                for p in (path, path[::-1])
            ]
            out.append(
                dict(
                    ends=ends,
                    edges=[path],
                    dots=[],
                    length=round(sum(dist(p, q) for p, q in zip(path, path[1:])), 2),
                    blocked=False,
                    angles=True,
                )
            )
    return anchors.projections(out, objects)
