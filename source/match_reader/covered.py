"""Local tests for strokes interrupted by printed annotations."""

from math import dist

import cv2
import numpy as np

from . import geometry, labels


def plate(rgb, box):
    """Bound a patch of flat-color paper enclosing a short label. Treat the
    slide background, ordinary photo textures and page edges as negatives."""
    w, h = labels.dimension(box)
    if w > 321 or h < 7 or h > 65:
        return
    a, b, u, v = box
    x, y = max(0, a - 92), max(0, b - 57)
    t = rgb[y : v + 57, x : u + 92]
    if not t.size:
        return
    patch = t[b - y : v - y, a - x : u - x]
    if not patch.size:
        return
    background = np.median(patch.reshape(-1, 3), axis=0)
    strongest = np.max(
        np.abs(t.astype(np.int16) - np.int16(background)), axis=2
    ).astype(np.uint8)
    for th in [16, 31]:
        mask = cv2.morphologyEx(
            (strongest <= th).astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        count, comp, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        candidates = np.bincount(comp[b - y : v - y, a - x : u - x].ravel())
        candidates[0] = 0
        k = int(candidates.argmax())
        if not k or candidates[k] < w * h * 0.25:
            continue
        left, top, width, height, total = stats[k].tolist()
        if (
            left < 2
            or top < 2
            or left + width > t.shape[1] - 2
            or top + height > t.shape[0] - 2
        ):
            continue
        if (
            width < w * 0.71
            or height < h
            or min(width, height) < 17
            or width < height * 0.8
        ):
            continue
        if total < width * height * 0.39:
            continue
        contours, _ = cv2.findContours(
            (comp == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        p = cv2.boxPoints(rect).astype(float) + [x, y]
        if cv2.contourArea(largest) < 0.75 * rect[1][0] * rect[1][1]:
            continue
        return np.rint(p).astype(int).tolist()


def surfaces(rgb, lines, loose):
    for j, line in enumerate(lines + loose):
        if j > 110:
            break
        p = plate(rgb, line["box"])
        if p is None:
            continue
        poly = np.array(p, np.float32)
        if any(
            cv2.pointPolygonTest(poly, labels.center(v["box"]), True) > -3
            for k, v in enumerate(lines)
            if k != j
        ):
            continue
        yield dict(
            index=j if j < len(lines) else None,
            text=line["text"],
            label=line["box"],
            outline=p,
            box=labels.union([[x, y, x, y] for x, y in p]),
        )


def candidates(rgb, objects, lines, loose):
    """Find a bounded patch whose role might be explanatory text."""
    from . import roles

    shapes = {x["text"]: x for x in surfaces(rgb, lines, loose)}
    measurements = roles.features(rgb, lines, [])
    median = float(np.median([x["h"] for x in measurements])) if measurements else 0.0
    for i, item in enumerate((lines + loose)[:110]):
        b = item["box"]
        x, y = labels.center(b)
        if not 80 < y < rgb.shape[0] - 30 or x < 84 or x > rgb.shape[1] - 84:
            continue
        w, h = labels.dimension(b)
        if not (w < 311 and 7 <= h <= 52):
            continue
        if i < len(lines):
            close = [
                v
                for j, v in enumerate(measurements)
                if i != j and roles.similarity(measurements[i], v) > 0.61
            ]
            if h > 0.85 * median and close:
                continue
        plate = shapes.get(item["text"])
        box = plate["box"] if plate and plate["label"] == b else None
        if box is None:
            cards = [
                v["box"]
                for v in objects
                if labels.contains(v["box"], (x, y))
                and w * 0.88 < labels.dimension(v["box"])[0] < w + 145
                and h < labels.dimension(v["box"])[1] < h + 44
            ]
            if cards:
                box = min(cards, key=labels.area)
        if box is None:
            if i < len(lines) and h >= 0.82 * median:
                continue
            box = [b[0] - 7, b[1] - 5, b[2] + 7, b[3] + 5]
        if any(
            labels.contains(box, labels.center(t["box"]), 3)
            for k, t in enumerate(lines)
            if k != i
        ):
            continue
        tilt = 0.0
        if plate and plate["label"] == b:
            p, q = plate["outline"][:2]
            tilt = min(abs(p[0] - q[0]), abs(p[1] - q[1])) / max(1.0, dist(p, q))
        yield dict(
            id=i if i < len(lines) else None,
            box=list(box),
            text=item["text"],
            label=b,
            tilt=tilt,
        )


def entries(v, box, rim):
    """Cross the perimeter of an obstruction outside the printed area."""
    x, y, u, t = box
    x = max(1, x - rim)
    u = min(v.shape[1] - 2, u + rim)
    y = max(1, y - rim)
    t = min(v.shape[0] - 2, t + rim)
    if x >= u or y >= t:
        return []
    chain = (
        [(k, y) for k in range(x, u)]
        + [(u, k) for k in range(y, t)]
        + [(k, t) for k in range(u, x, -1)]
        + [(x, k) for k in range(t, y, -1)]
    )
    xy = np.array(chain, dtype=int)
    z = v[xy[:, 1], xy[:, 0]]
    if not np.any(z < 48):
        return []
    j = int(np.argmin(z))
    z = np.roll(z, -j)
    xy = np.roll(xy, -j, axis=0)
    active = np.flatnonzero(z >= 48)
    if not len(active):
        return []
    parts = np.split(active, np.where(np.diff(active) > 2)[0] + 1)
    out = []
    for a in parts:
        if len(a) > 31 or z[a].max() < 102:
            continue
        m = np.rint(np.average(xy[a], axis=0, weights=z[a])).astype(int)
        out.append(m.tolist())
    return out


def across(profiles, signal, box):
    """Require independently visible incoming and outgoing strokes."""
    import itertools

    h, w = signal.shape
    x, y, u, t = box
    results = []
    for rim in (6, 14, 22):
        pts = entries(signal, box, rim)
        if len(pts) > 9:
            continue
        for a, b in itertools.combinations(pts, 2):
            length = dist(a, b)
            if length < max(26, 2 * rim + 13):
                continue
            middle = tuple((i + j) / 2 for i, j in zip(a, b))
            if not labels.contains(box, middle):
                continue
            cost = 0.0
            colors = []
            strengths = []
            for p, q in ((a, b), (b, a)):
                axis = np.array(geometry.unit(q, p))
                v = np.array(p) + axis * 30
                if min(*v, w - v[0], h - v[1]) < 1:
                    break
                if geometry.maximum(profiles.layers[4], p, 12) > 103:
                    break
                r, s, m = profiles.sample(p, v, 5)
                ridge = r.max(1)
                support = s.max(1)
                x1, y1 = np.rint(np.linspace(p, v, 30)).astype(int).T
                center = signal[y1, x1]
                if (ridge > 14).mean() < 0.38:
                    break
                if (support > 55).mean() < 0.60 and (center > 90).mean() < 0.61:
                    break
                cost += 1 - 0.50 * (support > 95).mean() - 0.50 * (center > 70).mean()
                colors.append(profiles.paint(p, v))
                strengths.append(float(np.percentile(ridge, 72)))
            if len(colors) != 2:
                continue
            c1, c2 = colors
            delta = c1 - c2
            diff = np.max(np.abs(delta - delta.mean()))
            if diff > 72 or np.max(np.abs(delta)) > 147:
                continue
            price = (
                cost
                + float(diff) * 0.004
                + 0.17 * abs(strengths[0] - strengths[1]) / max(strengths)
            )
            results.append(dict(ends=[a, b], rim=rim, cost=round(float(price), 3)))
    results.sort(key=lambda v: v["cost"])
    selected = []
    for v in results:
        a, b = v["ends"]

        def agrees(p, q):
            return min(max(dist(a, p), dist(b, q)), max(dist(a, q), dist(b, p))) < 30

        if any(agrees(*s["ends"]) for s in selected):
            continue
        v["trials"] = len({r["rim"] for r in results if agrees(*r["ends"])})
        selected.append(v)
    return selected


def screened(sites, rgb, subjects, surfaces):
    """Only consider interruptions supported on both sides. Repeated
    panels and large central subjects remain stops in the network."""
    from . import roles

    f = roles.features(rgb, subjects, [])
    median = float(np.median([x["h"] for x in f])) if f else 0.0
    for q in sites:
        if not q["tests"]:
            continue
        w, h = labels.dimension(q["label"])
        if len(q["text"].strip()) < 2 or w > max(55, h * max(2, len(q["text"])) * 1.9):
            continue
        j = q["id"]
        if j is not None:
            if len(subjects) < 4:
                continue
            if max(roles.similarity(f[j], v) for k, v in enumerate(f) if k != j) > 0.33:
                continue
            w, h = labels.dimension(q["box"])
            x, y = labels.center(q["box"])
            similar = sum(
                0.75 < w / u < 1.35 and 0.78 < h / v < 1.25
                for o in surfaces
                for u, v in [labels.dimension(o["box"])]
                if o.get("id") != j
            )
            if similar > 1 and q.get("tilt", 0.0) < 0.06 or h > max(3.1 * median, 68):
                continue
            if w / h < 1.45 and h > 1.7 * median:
                continue
        if any(
            o.get("id") != j and labels.contains(o["box"], labels.center(q["box"]), 2)
            for o in surfaces
        ):
            continue
        active = []
        for trial in q["tests"]:
            if trial["trials"] < 2 and trial["cost"] > 0.51 or trial["cost"] > 1.2:
                continue
            a, b = trial["ends"]
            if any(
                min(dist(p, v) for p in [a, b] for v in t["ends"]) < 16 for t in active
            ):
                continue
            active.append(trial)
        if 0 < len(active) < 4:
            yield dict(q, tests=active)


def restore(wire, signal, sites):
    """Separate hypothesis plane. Never replace the measured wire."""
    for q in sites:
        x, y, u, v = q["box"]
        margin = 7 if any("corner" in t for t in q["tests"]) else 2
        wire[
            max(0, y - margin) : v + margin + 1, max(0, x - margin) : u + margin + 1
        ] = 0
        for test in q["tests"]:
            a, b = test["ends"]

            def mark(p):
                i, j = p
                return int(signal[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3].max())

            if min(mark(a), mark(b)) < 30:
                continue
            mid = [test["corner"]] if "corner" in test else []
            cv2.polylines(wire, [np.int32([a] + mid + [b])], False, 1, 3)


def segment_hits(sites, points):
    """Record which part of the confirmation requires interpolation."""
    if not sites:
        return []
    out = []
    for q in sites:
        for t in q["tests"]:
            a, b = t["ends"]
            x, y = (
                t["corner"]
                if "corner" in t
                else [round((u + v) / 2) for u, v in zip(a, b)]
            )
            from .vectors import _near

            if any(
                _near((x, y), p, r) < 5 or dist((x, y), p) < 4
                for edge in points
                for p, r in zip(edge, edge[1:])
            ):
                out.append(
                    dict(
                        ends=[a, b],
                        note=q["text"],
                        box=q["box"],
                        trials=t["trials"],
                        corner=t.get("corner"),
                    )
                )
    return out


def turns(profiles, signal, box, existing):
    """Two independently visible strokes entering the same obstruction may
    turn a corner underneath it. Require two stable outside tangents and
    matching paint. Identify the obstruction in the evidence."""
    import itertools

    x, y, u, v = box
    h, w = signal.shape
    if u - x > 270 or v - y > 105:
        return []
    sides = entries(signal, box, 10)
    if not 2 <= len(sides) <= 6:
        return []
    far = entries(signal, box, 43)
    sides = [
        p
        for p in sides
        if not any(
            min(dist(p, r) for r in t["ends"]) < 26
            for t in existing
            if t["trials"] >= 2
        )
    ]
    rays = []
    for pt in sides:
        if geometry.maximum(profiles.layers[4], pt, 13) > 71:
            continue
        options = []
        for other in far:
            d = dist(pt, other)
            if not 26 < d < 69:
                continue
            a = geometry.unit(pt, other)
            inside = np.subtract(pt, np.multiply(a, 19))
            if not labels.contains(box, inside, 3):
                continue
            strength, ink, cover = profiles.sample(pt, other, 3)
            if (ink.max(1) > 95).mean() < 0.83 or (strength.max(1) > 19).mean() < 0.77:
                continue
            cost = (
                2
                - (ink[:, 2:5].max(1) > 109).mean()
                - (strength[:, 2:5].max(1) > 24).mean()
            )
            if cost > 0.37:
                continue
            options.append((float(cost), a, profiles.paint(pt, other)))
        if options:
            cost, a, paint = min(options, key=lambda v: v[0])
            rays.append((pt, np.array(a), paint, cost))
    selected = []
    for (p, a, f, i), (q, b, g, j) in itertools.combinations(rays, 2):
        if abs(geometry.dot(a, b)) > 0.90 or dist(p, q) < 33:
            continue
        diff = f - g
        if np.max(np.abs(diff - diff.mean())) > 34 or np.max(np.abs(diff)) > 86:
            continue
        k, shift_to_p = np.linalg.solve(np.column_stack([a, -b]), np.subtract(p, q))
        if min(k, shift_to_p) < 6 or max(k, shift_to_p) > 172:
            continue
        elbow = np.rint(p - k * a).astype(int).tolist()
        if (
            not labels.contains(box, elbow, 6)
            or not 0 <= elbow[0] < w
            or not 0 <= elbow[1] < h
        ):
            continue
        selected.append(
            dict(
                ends=[p, q], corner=elbow, rim=10, cost=round(i + j + 0.08, 3), trials=1
            )
        )
    return selected
