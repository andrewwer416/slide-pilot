"""Trace an undirected graph of directly connected subjects."""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from . import (
    anchors,
    covered,
    decision,
    geometry,
    junctions,
    labels,
    panels,
    proof,
    roles,
)


def isolate(bodies, layers, rim=4):
    h, w = layers[0].shape
    forbidden = np.zeros((h, w), np.uint8)
    for ob in bodies:
        if ob["square"] > h * w * 0.18:
            continue
        cv2.fillPoly(forbidden, [np.array(ob["outline"], np.int32)], 255)
    return cv2.dilate(forbidden, np.ones((2 * rim + 1, 2 * rim + 1), np.uint8))


def trace_nodes(rgb, b, c, objects, sites=(), rim=7):
    """Measure strokes outside physical objects. A path never continues
    through a picture simply because the picture has stroke-like details."""
    fields = {}
    h, w = b[0].shape
    blocked = isolate(objects, b, rim)
    for tag, v, ch, level in [
        ("outer", b, 0, 78),
        ("pattern", c, 0, 62),
        ("solid", c, 5, 63),
        ("broken", c, 6, 35),
    ]:
        if ch == 6 and np.sum(v[6] > 92) < 140:
            continue
        wire = (v[ch] > level).astype(np.uint8)
        if sites:
            covered.restore(wire, v[ch], sites)
        wire[blocked > 0] = 0
        wire = cv2.morphologyEx(wire, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        paths = geometry.ink_paths(v[:5], rgb=rgb, stitch=True, precomputed=wire)
        if sites:
            for p in paths:
                bridge = covered.segment_hits(sites, p["edges"])
                if bridge:
                    p["bridges"] = bridge
        fields[tag] = dict(objs=objects, paths=anchors.projections(paths, objects))
    return fields


def contacts(surface, lines):
    for i, p in enumerate(surface["paths"]):
        if p["blocked"] or p["length"] < 58 or not decision.usable_native(p):
            continue
        h = {}
        for k, t in enumerate(p["ends"]):
            options = []
            x = t["xy"]
            for j, d, towards, away in t.get("near", ()):
                if towards < -9 or away < 0:
                    continue
                if d > 26 and not (
                    d <= 42 and towards >= -3 and away > 0.70 and p.get("bridges")
                ):
                    continue
                obj = surface["objs"][j]
                if "id" not in obj:
                    continue
                options.append(
                    (
                        max(0, d) - 0.2 * min(16, towards) + max(0, 0.73 - away) * 13,
                        obj["id"],
                        j,
                    )
                )
            # A row of sockets often has the names inside an adjoining
            # panel rather than near the end of the cable. Require
            # agreement from the other sockets in the row.
            if not options:
                for j, d, towards, away in t.get("near", ()):
                    ob = surface["objs"][j]
                    if "id" not in ob or not 26 < d <= 76:
                        continue
                    b = ob["box"]
                    u, v = labels.center(b)
                    w, z = labels.dimension(b)
                    if (
                        abs(t["axis"][1]) < 0.27
                        or abs(x[0] - u) > 0.47 * w
                        or w < 1.3 * z
                        or abs(x[1] - v) < z * 0.5
                    ):
                        continue
                    peers = [
                        o
                        for o in surface["objs"]
                        if "id" in o
                        and o != ob
                        and abs(labels.center(o["box"])[1] - v) < 17
                        and 0.74 < labels.dimension(o["box"])[1] / z < 1.28
                    ]
                    if len(peers) < 2:
                        continue
                    options.append((19 + d * 0.13 + 0.06 * abs(x[0] - u), ob["id"], j))
            for j, label_entry in enumerate(lines):
                r = label_entry["box"]
                d = labels.box_dist(r, x)
                if d > 45:
                    continue
                aim = geometry.dot(geometry.unit(labels.center(r), x), t["axis"])
                if aim < -0.05 and d > 6:
                    continue
                options.append((8 + 0.7 * d + max(0, 0.62 - aim) * 11, j, None))
            if not options:
                continue
            options.sort(key=lambda z: z[0])
            cost, j, card = options[0]
            if cost > 37 or t.get("interior") and card is None:
                continue
            if j in h and h[j]["cost"] < cost:
                continue
            margin = next((v - cost for v, a, b in options if a != j), 100.0)
            h[j] = dict(
                label=j,
                cost=round(cost, 1),
                margin=round(margin, 1),
                card=card,
                point=x,
                arrow=t["tip"],
                tip=k,
            )
        if h:
            yield dict(index=i, hits=h)


def incoming(hits):
    """Unordered direct pairs for one physical component.

    A branched component with no identifiable common owner does not
    license all possible pairs. A consistent arrow convention can give
    the component one common sender or one common receiver.
    """
    if len(hits) == 2:
        yield tuple(sorted(hits))
    elif 3 <= len(hits) <= 12:
        arrows = [j for j, t in hits.items() if t["arrow"] >= 164]
        plain = [j for j, t in hits.items() if t["arrow"] < 62]
        if len(arrows) + len(plain) != len(hits):
            return
        if len(arrows) == 1:
            hub = arrows[0]
        elif len(plain) == 1:
            hub = plain[0]
        else:
            return
        for j in hits:
            if j != hub:
                yield tuple(sorted((hub, j)))


def native_evidence(native, lines, rgb=None, sites=()):
    """Recover dashed primitives whose visible ink is intermittent."""
    paths = []
    objs = native["objs"]
    art = panels.pictograms(native["paths"], rgb, lines) if rgb is not None else []
    if art:
        objs = art + objs
    for p in native["paths"]:
        if art and any(
            all(labels.contains(o["box"], e["xy"], 3) for e in p["ends"]) for o in art
        ):
            continue
        if (p.get("contribution") or 0) > 0.85 and 32 < p["occlusion"] < 96:
            bridges = covered.segment_hits(sites, p["edges"])
            if bridges:
                p = dict(p, bridges=bridges)
        if (
            p["blocked"]
            and p.get("visible", 0) > 0.36
            and p.get("stroke", 0) > 0.36
            and (p.get("contribution") or 0) > 0.67
            and p["occlusion"] <= 18
            and len(p["ends"]) == 2
            and all(
                any(-7 <= d <= 7 and o > 2 and a > 0.32 for i, d, o, a in t["near"])
                for t in p["ends"]
            )
        ):
            p = dict(p, blocked=False, intermittent=True)
        if not decision.usable_native(p):
            if (
                p["blocked"]
                or (p.get("contribution") or 0) < 0.70
                or p["occlusion"] > 22
                or p.get("stroke", 0) < 0.18
                or len(p["ends"]) != 2
            ):
                continue
            if not all(
                any(
                    -7 <= d <= 7 and o > 2 and a > 0.32 and objs[i].get("panel")
                    for i, d, o, a in t["near"]
                )
                for t in p["ends"]
            ):
                continue
            p = dict(p, intermittent=True)
        paths.append(p)
    return dict(
        native, paths=anchors.projections(paths, objs) if art else paths, objs=objs
    )


def witnesses(resources, lines):
    """Keep physical terminal observations for an undirected graph."""
    out = defaultdict(list)
    framed = (
        "outer",
        "pattern",
        "solid",
        "broken",
        "bare",
        "white",
        "axes",
        "interval",
        "cut",
        "loose",
        "clean",
    )
    for tag, surface in resources.items():
        events = (
            contacts(surface, lines)
            if tag in framed
            else roles.observations({tag: surface}, lines)
        )
        for ev in events:
            hits = ev["hits"]
            p = surface["paths"][ev["index"]]
            if not decision.usable_native(p):
                continue
            selected = (
                junctions.match(hits, p, surface["objs"]) if tag in framed else None
            )
            if selected:
                pairs = [tuple(sorted(z)) for z in selected]
            elif (
                len(hits) > 3
                and sum(v["arrow"] > 148 for v in hits.values()) < len(hits) - 1
                and not p["dots"]
                and len(p["edges"]) > 4
                and not p.get("native")
            ):
                continue
            else:
                pairs = list(incoming(hits))
            for a, b in pairs:
                start, end = hits[a], hits[b]
                if dist(start["point"], end["point"]) < 49:
                    continue
                h = dict(
                    a=a,
                    b=b,
                    index=ev["index"],
                    start=start,
                    end=end,
                    multiple=False,
                    knot=bool(selected),
                    fanout=(1 if selected and len(hits) > 3 else len(hits) - 1),
                )
                out[a, b].append((tag, h))
    return out


def descriptor(key, h, resources):
    p = resources[key]["paths"][h["index"]]
    a, b = h["start"], h["end"]
    cost = max(a["cost"], b["cost"])
    margin = min(a["margin"], b["margin"])
    length = dist(a["point"], b["point"])
    v = dict(
        k=key,
        c=cost,
        m=margin,
        d=round(length),
        p=round(p["length"]),
        n=len(p["ends"]),
        s=h["fanout"],
        aa=a["point"],
        bb=b["point"],
        f=sum(v["card"] is not None for v in (a, b)),
        t=max(a["arrow"], b["arrow"]),
    )
    if h.get("knot"):
        v["knot"] = True
    if min(a["arrow"], b["arrow"]) > 155:
        v["double"] = True
    if p.get("bridges"):
        v["bridges"] = p["bridges"]
    return v


def beside_gap(lines, rows):
    """Do not turn a small side note into two nodes of a broken line."""
    pairs = defaultdict(list)
    for k, r in enumerate(rows):
        if r.get("surfaces") != [None, None]:
            continue
        for side, idx in enumerate((r["a"], r["b"])):
            p = r["ends"][side]
            if labels.box_dist(lines[idx]["box"], p) < 19:
                continue
            path = proof.route(r)
            if not path:
                continue
            if side:
                path = path[::-1]
            other = next((q for q in path if dist(q, p) >= 36), None)
            if other is not None:
                pairs[idx].append((k, p, geometry.unit(p, other)))
    avoid = set()
    for idx, proposals in pairs.items():
        if len(proposals) != 2:
            continue
        (k, a, u), (j, b, v) = proposals
        ray = geometry.unit(a, b)
        if min(geometry.dot(v, ray), -geometry.dot(u, ray)) < 0.994:
            continue
        if not 46 < dist(a, b) < 280:
            continue
        rect = lines[idx]["box"]
        h = labels.dimension(rect)[1]
        peers = [
            labels.dimension(lines[n]["box"])[1]
            for r in (rows[k], rows[j])
            for n in (r["a"], r["b"])
            if n != idx
        ]
        if h > 0.84 * min(peers):
            continue
        c = labels.center(rect)
        along = geometry.dot(np.subtract(c, a), ray)
        margin = abs((c[0] - a[0]) * ray[1] - (c[1] - a[1]) * ray[0])
        if 0.1 * dist(a, b) < along < 0.9 * dist(a, b) and margin > h:
            avoid.update([k, j])
    return [r for k, r in enumerate(rows) if k not in avoid]
