"""Verify old routes that remain outside an anonymous reconstruction.

This computation uses the original slide, the candidate site's silhouette,
and the public evidence for that row. It does not see any answer key.
"""

from collections import defaultdict
from math import dist

from match_reader import proof

from . import assign, bands, straight, track


def roster(sites):
    indices = defaultdict(list)
    for i, s in enumerate(sites):
        indices[assign.clean(s["label"])].append(i)
    return indices


def inspect(rgb, reading, plan):
    paths = plan["paths"]
    sites = plan["spec"]["sites"]
    if not paths or not 2 <= len(sites) <= 60:
        return []
    boxes = [s["box"] for s in sites]
    by_name = roster(sites)
    shoulders = defaultdict(list)
    pairs = set()
    for e in paths:
        for k, side in (("i", 0), ("j", -1)):
            shoulders[e[k]].append(e["path"][side])
        pairs.add(frozenset([e["i"], e["j"]]))
    circles = None
    out = []
    for row, (pair, r) in enumerate(
        zip(reading.get("pairs", []), reading.get("rows", []))
    ):
        if len(pair) != 2 or not all(isinstance(v, str) and v for v in pair):
            continue
        ids = [by_name[assign.clean(v)] for v in pair]
        if min(map(len, ids)) != 1 or max(map(len, ids)) != 1:
            continue
        i, j = ids[0][0], ids[1][0]
        if i == j or frozenset((i, j)) in pairs:
            continue
        hold = dict(row=row, i=i, j=j)
        out.append(hold)
        if row >= 180 or r.get("b") is None or not proof.walkable(r):
            continue
        line = proof.route(r)
        if len(line) < 2 or len(line) > 180:
            continue
        if circles is None:
            circles = straight.silhouette(rgb, boxes)
        contacts = []
        for k, x in [(i, line[0]), (j, line[-1])]:
            closest = sorted(track.near(x, boxes, circles))
            hit = next((gap for gap, t in closest if t == k), None)
            rival = next((gap for gap, t in closest if t != k), None)
            used = round(min((dist(x, p) for p in shoulders[k]), default=999), 1)
            contacts.append(
                dict(
                    gap=round(hit, 1) if hit is not None else None,
                    other=round(rival, 1) if rival is not None else None,
                    used=used,
                )
            )
        hold["terminals"] = contacts
        ribbon = bands.fit(rgb, line)
        if ribbon is None:
            continue
        hold.update(
            profile=ribbon.describe(),
            width=len(ribbon.xy),
            views=len(r.get("support", [])),
            under=len(r.get("bridges", [])),
            dotted=bool(r.get("intermittent")),
            display=line,
        )
    return out
