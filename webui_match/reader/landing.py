"""Inspect the last few pixels between a candidate stroke and its owner."""

from math import dist
from pathlib import Path

import cv2
import numpy as np

from . import frames, geometry, ink, labels, panels, proof


def border(contour, p, unit):
    """Distance along the actual approaching stroke to a visible contour."""
    vertices = np.asarray(contour, dtype=float)
    edges = np.roll(vertices, -1, axis=0) - vertices
    direction = np.array(unit)

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    den = cross(direction, edges)
    active = np.abs(den) > 1e-5
    base = vertices[active] - p
    part = cross(base, direction) / den[active]
    values = cross(base, edges[active]) / den[active]
    hits = values[(part >= -0.015) & (part <= 1.015)]
    if not len(hits):
        return None
    return float(hits[np.abs(hits).argmin()])


def board(rgb, point, direction):
    """Rectify the last section to run horizontally toward a panel."""
    x, y = np.meshgrid(
        np.arange(-41, 23, dtype=np.float32), np.arange(-20, 20, dtype=np.float32)
    )
    u, v = direction
    return cv2.remap(
        rgb,
        point[0] + u * x - v * y,
        point[1] + v * x + u * y,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def read(patches, model=None):
    if not patches:
        return []
    if model is None:
        model = Path(__file__).with_name("weights") / "contact.onnx"
    engine = ink._session(str(model), 1)
    a = (np.float32(patches) - 128.0) / 128.0
    batch = np.ascontiguousarray(a.transpose(0, 3, 1, 2))
    logits = engine.run(None, {"image": batch})[0]
    return (
        1.0 / (1.0 + np.exp(np.clip(logits[:, 0] - logits[:, 1], -24, 24)))
    ).tolist()


def boundaries(rgb, pdf, pg, resources, names, native):
    if native:
        boxes = panels.drawn(pdf, pg, rgb)
        selected = {}
        for o in boxes:
            ids = [
                i
                for i, v in enumerate(names)
                if labels.contains(o["box"], labels.center(v["box"]), 2)
            ]
            if len(ids) != 1:
                continue
            j = ids[0]
            if j not in selected or labels.area(o["box"]) < labels.area(
                selected[j]["box"]
            ):
                selected[j] = o
        return selected
    if "standard" not in resources:
        return {}
    shapes = [
        o for k in ("smaller", "standard", "larger") for o in resources[k]["objs"]
    ]
    boxes = frames.rectangles(rgb, shapes)
    return {
        p["id"]: p
        for p in frames.surfaces(rgb, resources, boxes, names, calibrate=True)
    }


def measure(rgb, layers, names, rows, owners, model=None):
    results = []
    windows = []
    for i, r in enumerate(rows):
        if r["b"] is None:
            continue
        path = proof.route(r)
        if len(path) < 2:
            continue
        for side, j in enumerate([r["a"], r["b"]]):
            if j not in owners:
                continue
            body = owners[j]
            p = r["ends"][side]
            lead = path[::-1] if side else path
            far = next((v for v in lead if dist(p, v) > 19), None)
            if far is None:
                continue
            vec = geometry.unit(far, p)
            rect = body["box"]
            d = -cv2.pointPolygonTest(
                np.asarray(body["outline"], np.float32), tuple(p), True
            )
            extent = border(body["outline"], p, vec)
            m = dict(
                row=i,
                label=j,
                side=side,
                d=round(d, 2),
                tip=p,
                box=rect,
                arrow=geometry.maximum(layers[4], p, 17),
                dot=geometry.maximum(layers[1], p, 10),
            )
            if extent is not None:
                pt = [round(float(x + u * extent), 2) for x, u in zip(p, vec)]
                m.update(contact=pt, reach=round(extent, 1))
                if -10 < extent < 53 and not r.get("native"):
                    windows.append((m, board(rgb, pt, vec)))
            results.append(m)
    scores = read([a for v, a in windows], model)
    for (m, _), s in zip(windows, scores):
        m["open_score"] = round(float(s), 5)
    return results


def explicit(question):
    import re

    return bool(
        re.search(
            r"\b(?:unbroken|uninterrupted|touch(?:es|ing)? (?:both|the|each)|physical contact|"
            r"stops? short of|fully continuous|no (?:visible )?gaps in)\b",
            question,
            re.I,
        )
    )


def convention(values, names):
    """Require evidence on this page that distance distinguishes an open
    end from the normal layout. Many slides leave uniform padding.
    """
    groups = []
    for side in (0, 1):
        cases = [
            m
            for m in values
            if m["side"] == side and m["arrow"] < 75 and m["dot"] < 126
        ]
        if len(cases) < 5:
            continue
        near = [
            m
            for m in cases
            if (
                m["d"] <= 3
                if m["stage"] == "native"
                else m["d"] < 10 and m.get("open_score", 1) < 0.08
            )
        ]
        if len(near) < 3:
            continue
        far = [
            m
            for m in cases
            if 5 <= m["d"] <= 47
            and (m["stage"] == "native" or m.get("open_score", 0) > 0.94)
        ]
        if len(far) < 2:
            continue
        separation = [m["d"] for m in far]
        if max(separation) >= 13 and np.ptp(separation) >= 6:
            groups.append(side)
    return groups


def rim_evidence(rgb, layers, box, caption):
    from . import mask

    x, y, u, v = map(int, box)
    if min(x, y, rgb.shape[1] - u, rgb.shape[0] - v) < 25:
        return
    yy, xx = np.ogrid[y - 24 : v + 25, x - 24 : u + 25]
    distance = np.maximum(np.maximum(x - xx, xx - u), np.maximum(y - yy, yy - v))
    margin = (distance >= 8) & (distance <= 16)
    left, top, right, bottom = caption
    margin &= ~(
        (xx >= left - 4) & (xx <= right + 4) & (yy >= top - 4) & (yy <= bottom + 4)
    )
    if not margin.any():
        return
    region = np.s_[y - 24 : v + 25, x - 24 : u + 25]
    ridge = mask.contrast(rgb[region])
    wire = layers[0][region]
    agreement = np.minimum(ridge, wire)
    # A true connection crosses successive contours at the edge. Score
    # detector and image at the same points, including the weakest contour.
    aligned = np.where(margin, agreement, 0)
    floor = min(int(aligned[distance == n].max(initial=0)) for n in range(8, 17))
    return int(ridge[margin].max()), int(wire[margin].max()), int(aligned.max()), floor


def isolated(rgb, layers, owners, names, rows):
    """Verify the empty margin of a repeated object on all four sides.

    An ambiguous single detection can be a shadow. A remote fragment can
    also appear to land on a nearby caption. Require a visible frame, a
    strong convention on the other links and clear surrounding pixels.
    """
    connected = [
        r
        for r in rows
        if r.get("b") is not None
        and r["a"] in owners
        and labels.box_dist(owners[r["a"]]["box"], r["ends"][0]) <= 18
    ]
    if len(connected) < max(3, 0.65 * len(rows)):
        return
    coordinates = [owners[r["a"]]["box"] for r in connected]
    calibrated = sum(owners[r["a"]].get("caption_pattern", False) for r in connected)
    editable = sum(r.get("stage") == "overlay" for r in connected)
    references = None
    for i, row in enumerate(rows):
        a = row["a"]
        if a not in owners or row.get("native") or row.get("bridges"):
            continue
        obj = owners[a]
        box = obj["box"]
        caption = names[a]["box"]
        external = obj.get("caption_pattern") and calibrated >= 3
        if row.get("b") is not None:
            if (
                not external
                or min(labels.box_dist(b, row["ends"][0]) for b in (box, caption)) < 64
            ):
                continue
            if not any(
                t["b"] == row["b"] and dist(t["ends"][1], row["ends"][1]) < 16
                for t in connected
            ):
                continue
        elif row.get("reason") != "single":
            continue
        if not external and not (
            editable >= 3 and labels.contains(box, labels.center(caption))
        ):
            continue
        w, h = labels.dimension(box)
        if (
            sum(
                abs(u - w) < 0.2 * w and abs(v - h) < 0.2 * h
                for u, v in map(labels.dimension, coordinates)
            )
            < 3
        ):
            continue
        rim = rim_evidence(rgb, layers, box, caption)
        if rim is None:
            continue
        peak, signal, together, _ = rim
        if not ((peak <= 31 and signal < 60) or (editable >= 3 and peak < 16)):
            if not (
                external
                and calibrated >= 4
                and row.get("reason") == "single"
                and peak <= 31
                and together <= 12
            ):
                continue
            if references is None:
                references = sum(
                    1
                    for match in connected
                    if owners[match["a"]].get("caption_pattern")
                    and (
                        peer := rim_evidence(
                            rgb,
                            layers,
                            owners[match["a"]]["box"],
                            names[match["a"]]["box"],
                        )
                    )
                    and peer[3] >= 82
                )
            if references < 4:
                continue
        rows[i] = dict(
            a=a,
            b=None,
            reason="unconnected",
            rejection="Clear margin around the repeated object",
        )


def reaches_rim(row, measurement, names):
    """Is the apparent gap inside a shared surface the shaft already reached?"""
    from . import caption_strips

    line = names[measurement["label"]]
    field = line.get("strip")
    point = measurement.get("contact")
    if not field or point is None or not labels.contains(field, point):
        return False
    path = proof.route(row)
    if len(path) < 2:
        return False
    axis = geometry.ray(path[::-1] if measurement["side"] else path)
    tip = measurement["tip"]
    rim = field[1] if axis[1] < 0 else field[3]
    if abs(tip[1] - rim) > 3 or abs(point[1] - rim) < 5:
        return False
    return caption_strips.contact(dict(xy=tip, axis=axis), line, names)


def verify(rgb, layers, pdf, pg, names, resources, rows, question, native, circles=()):
    from . import breaks

    strict = explicit(question)
    if not strict and len(rows) < 5 and (native or len(names) < 5):
        return
    owners = boundaries(rgb, pdf, pg, resources, names, native)
    if not native:
        from . import section

        section.review(rgb, rows)
    if not native and not strict:
        from . import ownership

        ownership.review(rgb, layers, owners, names, rows)
        if pdf and "native" in resources:
            from . import overlays

            overlays.review(rgb, layers, pdf, pg, owners, names, rows)
        from . import arrowheads, shared_tail, strands

        shared_tail.verify(rgb, layers, rows)
        strands.review(rgb, layers, owners, names, rows)
        arrowheads.review(rgb, layers, resources, owners, names, rows)
        isolated(rgb, layers, owners, names, rows)
        if len(rows) < 5:
            return
    if len(owners) < (1 if strict else 4):
        return
    observations = measure(rgb, layers, names, rows, owners)
    for m in observations:
        m["stage"] = rows[m["row"]]["stage"]
        m["port"] = len(circles) > 6 and any(
            dist(m["tip"], (x, y)) <= min(9, 0.8 * r) for x, y, r in circles
        )
    observations = [m for m in observations if not m["port"]]
    compare = convention(observations, names)
    drop = {}
    for m in observations:
        i = m["row"]
        r = rows[i]
        if not strict and m["side"] not in compare:
            continue
        r.setdefault("contact_tests", []).append(m)
        if (
            m["arrow"] >= 75
            or m["dot"] >= 126
            or r.get("bridges")
            or r["stage"] == "socket"
        ):
            continue
        if r.get("native"):
            broken = m["d"] > 4
        else:
            broken = m.get("open_score", 0) > 0.94 or strict and m["d"] > 47
            if broken and not strict and reaches_rim(r, m, names):
                m["reached_rim"] = True
                continue
        if broken:
            point = m.get("contact")
            if point is None or dist(m["tip"], point) > 200:
                x, y = m["tip"]
                left_edge, t, b, u = m["box"]
                point = [max(left_edge, min(b, x)), max(t, min(u, y))]
            drop[i] = ("visible space before an object", [m["tip"], point])
    if not native:
        gaps = {}
        for i, t in breaks.possible(rgb, rows):
            gaps.setdefault(i, []).append(t)
        for i, parts in gaps.items():
            if len(parts) != 1:
                continue
            part = parts[0]
            if part["max"] < 0.985 or not 6 <= part["width"] < 53:
                continue
            center = np.mean(part["points"], axis=0)
            if geometry.maximum(layers[1], center, 12) >= 85:
                continue
            part["blank"] = breaks.blank_fraction(rgb, part)
            if part["blank"] < (0.19 if strict else 0.46):
                continue
            r = rows[i]
            if not strict:
                if r["stage"] not in ("direct", "bend") or not all(
                    v in owners for v in (r["a"], r["b"])
                ):
                    continue
                if part["max"] < 0.999 or part["mean"] < 0.76:
                    continue
            r["gap_test"] = part
            drop[i] = ("visible interruption in the stroke", part["points"])
    for i, (why, gap) in drop.items():
        r = rows[i]
        rows[i] = dict(
            a=r["a"],
            b=None,
            reason="unconnected",
            rejection=why,
            gap=gap,
            contact_tests=r.get("contact_tests", []),
            gap_test=r.get("gap_test"),
        )
    if not strict and not native:
        from . import approach

        approach.extend(rgb, rows, owners)
