"""Additional independent path observations for ungrouped diagrams."""

from math import dist

import cv2
import numpy as np

from . import anchors, covered, geometry, proof


def strip_labels(signal, entries, objects):
    inside = {o["id"] for o in objects}
    for i, line in enumerate(entries):
        if i in inside:
            continue
        x, y, u, v = line["box"]
        signal[max(0, y - 1) : v + 2, max(0, x - 1) : u + 2] = 0


def support(ridge, ink, threshold):
    """Follow measured ink in a narrow corridor even where a detector
    confused a wire with the baseline of the word above it."""
    allow = cv2.dilate((ink > 43).astype(np.uint8), np.ones((21, 21), np.uint8))
    return ((ridge >= threshold) & (allow > 0)).astype(np.uint8)


def cover(image, site, signal, blocked):
    if site:
        covered.restore(image, signal, site)
    image[blocked > 0] = 0
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def recover(rgb, b, c, objects, sites, labels_, profiles, blocked):
    strength = profiles.ridge
    signal = np.maximum(b[0], c[0])
    bare = support(strength, signal, 69)
    white = support(strength, signal, 35)
    for tag, plane, src in [("bare", bare, b), ("white", white, c)]:
        strip_labels(plane, labels_, objects)
        v = cover(plane, sites, signal, blocked)
        ps = geometry.ink_paths(src[:5], rgb=rgb, stitch=True, precomputed=v)
        for p in ps:
            if sites:
                bridges = covered.segment_hits(sites, p["edges"])
                if bridges:
                    p.update(bridges=bridges)
        yield tag, dict(objs=objects, paths=anchors.projections(ps, objects))


def sample(h, p, profiles):
    pts = proof.route(
        dict(path=p["edges"], ends=[h[k]["point"] for k in ("start", "end")])
    )
    if not pts:
        return {}
    if len(pts) > 1024:
        return {}
    pts = cv2.approxPolyDP(np.int32(pts), 2.0, False).reshape(-1, 2).tolist()
    parts = [(p, q) for p, q in zip(pts, pts[1:]) if dist(p, q) > 11]
    if not parts or len(parts) > 90:
        return {}
    strengths = []
    inks = []
    paints = []
    for a, b in parts:
        t, i, _ = profiles.sample(a, b, 3)
        strengths.append(t.max(1))
        inks.append(i.max(1))
        if dist(a, b) > 46:
            paints.append(profiles.paint(a, b))
    strength = np.concatenate(strengths)
    ink = np.concatenate(inks)
    colors = np.array(paints)
    chroma = (
        np.ptp(colors - colors.mean(axis=1, keepdims=True), axis=0).max()
        if len(colors) > 1
        else 0
    )
    return dict(
        track=pts,
        amp=round(float(np.percentile(strength, 73))),
        fg=round(float((strength > 35).mean()), 3),
        high=round(float((ink > 120).mean()), 3),
        segs=len(parts),
        dev=round(float(chroma)),
        walk=len(strength),
    )


def alternate(sites):
    """Do not create artificial junctions at crossing points behind a note.
    Test each pair of arms on its own copy of the obstruction."""
    planes = max((len(s["tests"]) for s in sites), default=1)
    for i in range(planes):
        yield [dict(s, tests=[s["tests"][min(i, len(s["tests"]) - 1)]]) for s in sites]


def surfaces(resources, rgb, b, c, objects, sites, names, profiles):
    from . import dashes, legs, network

    blocked = network.isolate(objects, b, 5)
    for plane in alternate(sites):
        regions = network.trace_nodes(rgb, b, c, objects, plane)
        regions.update(recover(rgb, b, c, objects, plane, names, profiles, blocked))
        for key, z in regions.items():
            if key not in resources:
                resources[key] = z
            else:
                resources[key]["paths"].extend(
                    p for p in z["paths"] if p.get("bridges")
                )
    resources["axes"] = dict(
        paths=legs.segments(profiles, objects, blocked), objs=objects
    )
    intervals = list(dashes.verify(resources, profiles, names))
    if intervals:
        resources["interval"] = dict(
            paths=anchors.projections(intervals, objects), objs=objects
        )
