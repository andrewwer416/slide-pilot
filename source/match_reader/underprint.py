"""Check for a note over an assignment away from either contact."""

from math import dist

import numpy as np

from . import (
    anchors,
    covered,
    decision,
    frames,
    ground,
    labels,
    network,
    proof,
    strokes,
)


def annotations(rgb, layers, pattern, objects, names, other, profiles):
    signal = layers[0] if pattern is None else np.maximum(layers[0], pattern[0])
    sites = []
    extra = [
        q for q in other if q.get("text") and q["box"] not in [s["box"] for s in names]
    ]
    if not extra:
        return []
    for q in covered.candidates(rgb, objects, names, extra):
        if q["id"] is not None:
            continue
        x, y, u, v = q["box"]
        if not (29 < u - x < 325 and 14 < v - y < 97):
            continue
        # Preserve the distinction between sticky notes in the middle of a
        # diagram and overprints at the ends of incomplete lines.
        if any(
            labels.box_dist(q["box"], labels.center(label_entry["box"])) < 134
            for label_entry in names
        ):
            continue
        q["tests"] = []
        for t in covered.across(profiles, signal, q["box"]):
            if t["cost"] > 0.45 or t["trials"] < 2:
                continue
            a, b = t["ends"]

            def parallel(o):
                p, r = o["ends"]
                u = np.subtract(a, b)
                v = np.subtract(p, r)
                return abs(float(np.dot(u, v))) > 0.98 * dist(a, b) * dist(p, r)

            if any(
                min(dist(p, s) for p in (a, b) for s in o["ends"]) < 11
                or parallel(o)
                and min(dist(p, s) for p in (a, b) for s in o["ends"]) < 44
                for o in q["tests"]
            ):
                continue
            q["tests"].append(t)
        if 0 < len(q["tests"]) <= 5:
            sites.append(q)
    return sites[:6]


def isolate(site):
    # The shoulders of different routes may cross just outside the note.
    # Resample farther back along the same pair of measured tangents.
    x, y, u, v = site["box"]

    def lengthen(t):
        def point(a, b):
            ux, uy = np.subtract(a, b) / dist(a, b)
            stops = [(X - a[0]) / ux for X in [x - 18, u + 18] if abs(ux) > 0.001]
            stops += [(Y - a[1]) / uy for Y in [y - 18, v + 18] if abs(uy) > 0.001]
            step = min([k for k in stops if k > 0] + [32])
            return [round(a[0] + ux * step), round(a[1] + uy * step)]

        a, b = t["ends"]
        return dict(t, ends=[point(a, b), point(b, a)])

    return dict(
        site,
        box=[x - 11, y - 11, u + 11, v + 11],
        tests=[lengthen(t) for t in site["tests"]],
    )


def by_paint(rgb, layers, pattern, profiles, panels, plane):
    """Separate a hidden line from the paths crossing it near a label.

    Two exterior samples set the permitted color. No palette is prescribed.
    Reject images without a stable and distinct color signature.
    """
    import cv2

    from . import geometry

    signal = np.maximum(layers[0], pattern[0])
    blocked = network.isolate(panels, layers, 6)
    y, x = np.nonzero((signal >= 23) & (blocked == 0) & (profiles.ridge >= 15))
    if not len(x) or len(x) > signal.size * 0.12:
        return
    pixels = rgb[y, x].astype(np.float32)
    for q in plane:
        a, b = q["tests"][0]["ends"]

        def paint(p, o):
            far = np.asarray(p) + np.asarray(geometry.unit(o, p)) * 48
            return profiles.paint(p, far)

        one, two = paint(a, b), paint(b, a)
        if np.max(np.abs(one - two)) > 39:
            continue
        target = (one + two) / 2
        if np.ptp(target) < 14:
            continue
        delta = pixels - target
        deviation = np.abs(delta - delta.mean(1, keepdims=True)).max(1)
        for limit, size in [(15, 11), (21, 15)]:
            ok = (deviation < limit) & (np.abs(delta).max(1) < 91)
            if np.count_nonzero(ok) < 145:
                continue
            mask = np.zeros_like(signal)
            mask[y[ok], x[ok]] = 1
            covered.restore(mask, signal, [q])
            width = size // 2
            pts = mask.copy()
            for angle in np.arange(0, np.pi, np.pi / 8):
                dx, dy = np.rint(
                    width * np.array([np.cos(angle), np.sin(angle)])
                ).astype(int)
                k = np.zeros((size, size), np.uint8)
                cv2.line(k, (width - dx, width - dy), (width + dx, width + dy), 1, 1)
                mask |= cv2.morphologyEx(pts, cv2.MORPH_CLOSE, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            paths = geometry.ink_paths(layers, rgb=rgb, precomputed=mask)
            for p in anchors.projections(paths, panels):
                p["bridges"] = covered.segment_hits([q], p["edges"])
            yield "paint" + str(limit), dict(objs=panels, paths=paths)


def recovery(rows, names, other, resources, rgb, layers, pattern=None, profiles=None):
    """Only supply new witnesses for failed, visually grounded assignments.

    Accept a hidden portion when its visible shoulders agree independently
    in direction and paint. Never invent a missing terminal.
    """
    pending = [r for r in rows if r["b"] is None and not r.get("gap")]
    if not pending:
        return
    if pattern is None:
        v = resources.get("native")
        if not v or not any(32 < p["occlusion"] <= 160 for p in v["paths"]):
            return
        profiles = strokes.Profiles(rgb, layers)
    objs = next(iter(resources.values()))["objs"]
    sites = annotations(rgb, layers, pattern, objs, names, other, profiles)
    if not sites:
        return
    if pattern is None:
        native = resources["native"]
        paths = []
        for p in native["paths"]:
            if (p.get("contribution") or 0) < 0.76 or not 32 < p["occlusion"] <= 160:
                continue
            bridge = covered.segment_hits(sites, p["edges"])
            if bridge:
                paths.append(dict(p, bridges=bridge))
        check = {"covered_native": dict(native, paths=paths)}
    else:
        shapes = [
            o for k in ("smaller", "standard", "larger") for o in resources[k]["objs"]
        ]
        boxes = frames.rectangles(rgb, shapes)
        panels = frames.surfaces(rgb, resources, boxes, names)
        check = {}
        for plane in ground.alternate([isolate(q) for q in sites]):
            stages = network.trace_nodes(rgb, layers, pattern, panels, plane)

            def stages_for_note():
                yield from stages.items()
                if not any(
                    p.get("bridges") and len(p["ends"]) == 2
                    for p in stages["pattern"]["paths"]
                ):
                    yield from by_paint(rgb, layers, pattern, profiles, panels, plane)

            for tag, v in stages_for_note():
                branch = check.setdefault("covered_" + tag, dict(objs=panels, paths=[]))
                for p in v["paths"]:
                    if not p.get("bridges"):
                        continue
                    if len(p["ends"]) == 3:
                        p = follow_shoulder(p)
                    if not p or len(p["ends"]) != 2:
                        continue
                    if max(e["tip"] for e in p["ends"]) < 120:
                        continue
                    branch["paths"].append(p)
    votes = decision.options(check, names)
    for r in pending:
        options = decision.rank(votes[r["a"]], check)
        good, why = decision.choose(options)
        if not good:
            continue
        if len(options) > 1:
            continue
        h = good["choice"]
        p = check[good["stage"]]["paths"][h["index"]]
        tips = [p["ends"][h[k]["tip"]]["xy"] for k in ("start", "end")]
        if max(h[k]["cost"] for k in ("start", "end")) > 35:
            continue
        if min(labels.box_dist(q["box"], pt) for q in p["bridges"] for pt in tips) < 64:
            continue
        if not proof.route(dict(path=p["edges"], ends=tips)):
            continue
        if r.get("open_trace"):
            start, stop = r["open_trace"]["ends"]
            if (
                dist(tips[0], start) > 20
                or min(labels.box_dist(q["box"], stop) for q in p["bridges"]) > 12
            ):
                continue
            r.pop("open_trace")
            r.pop("rejection", None)
        r.update(b=good["b"], alternatives=options, reason=why)
        resources.update(check)


def follow_shoulder(p):
    """Only continue through a crossing next to a hidden section along both
    exterior tangents. Losing either sample invalidates the proposal."""
    import itertools

    selected = []
    for a, b in itertools.combinations(p["ends"], 2):
        if min(a["tip"], b["tip"]) > 70 or max(a["tip"], b["tip"]) < 146:
            continue
        path = proof.route(dict(path=p["edges"], ends=[a["xy"], b["xy"]]))
        if not path:
            continue

        def near(a):
            return min(_near(a, u, v) for u, v in zip(path, path[1:])) < 5

        from .vectors import _near

        if not any(all(near(pt) for pt in item["ends"]) for item in p["bridges"]):
            continue
        selected.append([a, b])
    return dict(p, ends=selected[0]) if len(selected) == 1 else None
