"""Trace a single repeated connector style on a sheet of pictures or words.

The artwork mask and the line mask serve different purposes. Measure
routes on the original paint. Erase only the measured shafts on a copy
to look for objects. Test the outlines of anonymous and named objects.
"""

import re
from collections import Counter
from math import dist
from statistics import median

import cv2
import numpy as np

from . import labels, perimeter, phrases, ridges, sites, stencils, vignettes
from .inventory import token
from .labels import box_dist, center, dimension


def isolated(rgb, m, paths, words, h):
    img = (
        (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 186) | (np.ptp(rgb, axis=2) > 83)
    ).astype(np.uint8)
    cut = np.zeros_like(m)
    for p, q, w, _, _ in paths:
        u, v = np.rint([p, q]).astype(int)
        cv2.line(cut, u, v, 1, round(w * 3.1))
    area = vignettes.remove(img, [], words)
    # If almost the entire color belongs to our wires, a severed
    # arrowhead must not silently enlarge the outline of a picture.
    # This erasure affects only the picture segmentation pass.
    if np.count_nonzero(m & cut) > 0.86 * np.count_nonzero(m):
        cut.fill(1)
    area[(cut > 0) & (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0)] = 0
    close = cv2.morphologyEx(
        area, cv2.MORPH_CLOSE, np.ones((round(h * 0.45) | 1,) * 2, np.uint8)
    )
    fill = cv2.morphologyEx(
        close, cv2.MORPH_OPEN, np.ones((round(h * 0.21) | 1,) * 2, np.uint8)
    )
    return list(vignettes.contours(fill, h * 0.64, round(h * 1.28) | 1))


def fragments(plates, words, h):
    """Small details such as claws can detach from the main silhouette.

    Assign one only if its center lies within a single larger bounding
    box and there is no independent word or comparably large subject.
    """
    active = vignettes.select(plates, words, h * 1.26)
    contours = {i: c for i, (b, c) in enumerate(plates)}
    for i, (b, c) in enumerate(plates):
        if i in active or max(dimension(b)) > 2.65 * h:
            continue
        if any(box_dist(b, center(v["box"])) < 0.25 * h for v in words):
            continue
        possible = [
            j
            for j in active
            if labels.contains(plates[j][0], center(b), 0.35 * h)
            and np.prod(dimension(b)) < 0.09 * np.prod(dimension(plates[j][0]))
        ]
        if len(possible) != 1:
            continue
        j = possible[0]
        contours[j] = cv2.convexHull(np.vstack([contours[j], c]))
        del contours[i]
    return [(plates[i][0], c) for i, c in contours.items()]


def contact(plates, words, p, unit, h):
    options = []
    for i, v in enumerate(words):
        b = v["box"]
        pic = v.get("picture")
        near = box_dist(b, p)
        aft = min(box_dist(b, p + s * h * unit) for s in (0.33, 1.0, 1.64, 2.16))
        score = (near + 0.54 * aft) / h
        if pic:
            area = plates[i][1]
            gap = box_dist(pic, p)
            exact = vignettes.clearance(area, p)
            forward = min(
                vignettes.clearance(area, p + s * h * unit)
                for s in (0.33, 1.0, 1.64, 2.16)
            )
            score = min(score, (gap * 0.38 + exact * 0.62 + 0.54 * forward) / h)
        if np.dot(np.subtract(center(pic or b), p), unit) < -0.54 * h:
            continue
        options.append((score, i))
    options.sort()
    if not options or options[0][0] > (2.95 if plates else 2.20):
        return
    if len(options) > 1 and options[1][0] - options[0][0] < 0.57:
        return
    return options[0][1]


def attached(m, row, plates, words, h):
    p, q, w, head, bridges = row
    unit = (p - q) / dist(p, q)
    i = contact(plates, words, p, unit, h)
    j = contact(plates, words, q, -unit, h)
    if i is None or j is None or i == j:
        return
    # A gap near the tail can move the apparent endpoint to another
    # subject. Permit a following glyph only inside the confirmed caption.
    for point, other, t in [(p, q, i)] + ([] if head else [(q, p, j)]):
        continuation = ridges.separated(m, point, other, w, dyed=True)
        if continuation is None:
            continue
        v = words[t]
        if not v.get("heading") and box_dist(v["box"], continuation) == 0:
            continue
        if (
            v.get("picture")
            and box_dist(v["picture"], point) < w * 0.64
            and vignettes.clearance(plates[t][1], continuation) == 0
        ):
            continue
        return
    if not plates and dist(p, q) < 2.05 * h:
        return
    if max(box_dist(words[k]["surface"], z) for k, z in ((i, p), (j, q))) > max(
        1.67 * w, 0.40 * dist(p, q)
    ):
        return
    points = np.rint(np.linspace(p, q, round(dist(p, q)) + 1)).astype(int)
    if np.any(points < 0) or np.any(points >= m.shape[::-1]):
        return
    # A through-line cannot pass through a third subject.
    for a in range(len(words)):
        if a in (i, j):
            continue
        v = words[a]
        if any(labels.contains(v["box"], z, -2) for z in points[::7]):
            return
        if plates and any(
            cv2.pointPolygonTest(plates[a][1], tuple(map(float, z)), False) > 0
            for z in points[::7]
            if labels.contains(v["picture"], z)
        ):
            return
    out = vignettes.witness(
        i, j, points[[0, -1]].tolist(), words, "printed shafts", head
    )
    if not plates:
        out["support"] = ["caption registration", "line profile"]
    if bridges:
        out["bridges"] = bridges
    return out


def category(words, h):
    """Use a column heading only on an explicit request for grouped names.
    Every picture needs its own measured connection, including duplicates.
    """
    if sum(v["text"] is None for v in words) < 2:
        return

    def above(v):
        return v["text"] and v["box"][3] <= v["picture"][1] + 0.25 * h

    if any(v["text"] and not above(v) for v in words):
        return
    stacks = []
    for i, v in enumerate(words):
        b = v["picture"]
        x = center(b)[0]
        near = [
            j
            for j, z in enumerate(words)
            if abs(center(z["picture"])[0] - x)
            < 0.41 * min(dimension(b)[0], dimension(z["picture"])[0])
        ]
        near.sort(key=lambda j: words[j]["picture"][1])
        if len(near) < 2:
            return
        if near in stacks:
            continue
        if any(set(near) & set(prior) for prior in stacks):
            return
        stacks.append(near)
    if len(stacks) < 2:
        return
    result = words.copy()
    grouped = 0
    for group in stacks:
        first = words[group[0]]
        if not first["text"]:
            return
        if all(words[j]["text"] for j in group):
            continue
        if any(words[j]["text"] for j in group[1:]):
            return
        for a, b in zip(group, group[1:]):
            top, base = words[a]["picture"], words[b]["picture"]
            if (
                not 0
                < base[1] - top[3]
                < 2.65 * max(dimension(top)[1], dimension(base)[1])
            ):
                return
            if any(
                not 0.55 < i / j < 1.85 for i, j in zip(dimension(top), dimension(base))
            ):
                return
            result[b] = dict(
                words[b],
                text=first["text"],
                box=first["box"],
                read="column heading",
                heading=list(first["box"]),
            )
        grouped += 1
    if grouped >= 2:
        return result


def assign(m, shafts, plates, words, subjects, h, grouped=False):
    if grouped:
        ids = [
            i
            for i, v in enumerate(words)
            if v["text"]
            or any(
                box_dist(v["picture"], x) < 2 * h for p, q, *_ in shafts for x in (p, q)
            )
        ]
        words = [words[i] for i in ids]
        plates = [plates[i] for i in ids]
        words = category(words, h)
        if not words:
            return
        candidates = [
            (p, q, w, 0, []) for p, q, w, _, _ in shafts if dist(p, q) > 6 * h
        ]
    else:
        candidates = [
            s for s in stencils.joined(m, shafts) if plates or dist(*s[:2]) >= 2.05 * h
        ]
    return register(m, candidates, plates, words, subjects, h, grouped)


def register(m, candidates, plates, words, subjects, h, grouped=False):
    if (
        not max(4, 0.63 * len(subjects))
        <= len(candidates)
        <= min(100, 5 * len(subjects))
    ):
        return
    rows = []
    for row in candidates:
        proposal = attached(m, row, plates, words, h)
        if grouped and proposal:
            # A group label can sit far from the plate. Require actual
            # contact with the constituent photo on each side.
            p, q, width, head, bridges = row
            if any(
                box_dist(words[proposal[key]]["picture"], z) > 1.48 * width
                for key, z in (("a", p), ("b", q))
            ):
                continue
        if proposal:
            rows.append(proposal)
    if len(rows) < max(4, 0.71 * len(candidates)):
        return
    claimed = Counter(tuple(sorted((z["a"], z["b"]))) for z in rows)
    if max(claimed.values()) > 1:
        return
    ids = sorted({t for pair in claimed for t in pair})
    touched = {token(words[k]["text"]) for k in ids if words[k]["text"]}
    if len(touched) < len(subjects) * 0.79:
        return
    missing = any(i not in ids and v["text"] for i, v in enumerate(words))
    # Do not suppress unrelated complete paths when one image lacks
    # a wire. Preserve its site so review can magnify that picture.
    ids = sorted(set(ids) | {i for i, v in enumerate(words) if v["text"]})
    used = [words[t] for t in ids]
    if not grouped and len({token(z["text"]) for z in used if z["text"]}) < sum(
        bool(z["text"]) for z in used
    ):
        return
    rows = [dict(row, a=ids.index(row["a"]), b=ids.index(row["b"])) for row in rows]
    details = dict(
        convention="printed shafts",
        landmarks=len(used),
        tested=len(candidates),
        column_headings=grouped,
    )
    return sites.finalize(
        used, rows, True, subjects, details, missing or len(rows) < len(candidates)
    )


def cutouts(rgb, paths, words, h):
    """Keep narrow illustrations, even when the page has a colored border.
    Work on a copy for segmentation, with no inferred line pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = ((gray < 224) | ((np.ptp(rgb, axis=-1) > 54) & (gray < 241))).astype(np.uint8)
    m = vignettes.remove(m, [v[:4] for v in paths], words)
    k = round(0.24 * h) | 1
    start = cv2.morphologyEx(
        m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    n, indices, stats, _ = cv2.connectedComponentsWithStats(start)
    if n > 19000:
        return []
    remove = np.unique(
        np.concatenate([indices[:, 0], indices[:, -1], indices[0], indices[-1]])
    )
    active = np.ones(n, bool)
    active[remove] = False
    active[0] = False
    start = active[indices].astype(np.uint8)
    close = cv2.morphologyEx(
        start,
        cv2.MORPH_CLOSE,
        np.ones((round(0.91 * h) | 1, round(1.58 * h) | 1), np.uint8),
        borderValue=0,
    )
    contours, _ = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for c in contours:
        x, y, w, t = cv2.boundingRect(c)
        if min(w, t) <= 0.73 * h or max(w, t) < h * 2.4 or w * t > m.size * 0.18:
            continue
        if cv2.contourArea(c) < 2.1 * h * h:
            continue
        if min(x, y, m.shape[1] - x - w, len(m) - y - t) < 2:
            continue
        results.append(((x, y, x + w, y + t), c))
    return results


def fine(rgb, words, subjects, h):
    """Thin dark lines and photographs printed on the same light paper."""
    if len(words) < 5 or (rgb[::10, ::10].min(axis=2) > 215).mean() < 0.41:
        return
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    minimum = max(4, 0.65 * len(words))
    shafts = []
    for level in (144, 194, 124):
        ink = (gray < level).astype(np.uint8)
        if not 0.004 < ink.mean() < 0.34:
            continue
        views = stencils.pens(ink, minimum)
        if len(views) < minimum:
            continue
        for v in views:
            if not any(
                max(dist(p, q) for p, q in zip(v[:2], z[:2])) < max(6, 2.6 * v[2])
                for z in shafts
            ):
                shafts.append(v)
    if not minimum <= len(shafts) <= 100:
        return
    fields = cutouts(rgb, shafts, words, h)
    if not 0.72 * len(words) <= len(fields) <= 1.65 * len(words):
        return
    anchors = vignettes.select(fields, words, h * 1.25)
    if len(anchors) < 0.78 * len(words):
        return
    marked = vignettes.binding(fields, anchors, words)
    record = register(
        (gray < 194).astype(np.uint8), shafts, fields, marked, subjects, h
    )
    if record:
        record["inspection"].update(convention="thin arrows", letter_height=int(h))
        for r in record["rows"]:
            r["support"].append("repeated wedge")
    return record


def trace(rgb, words, subjects, groups, h):
    for hue, m in stencils.spectrum(rgb):
        # A shared dark pigment in most captions also covers the center
        # of a connector crossing an annotation in the same ink.
        same = sum(
            float(m[y:v, x:u].mean()) > 0.08
            for x, y, u, v in (t["box"] for t in words)
            if y < v and x < u
        )
        printed = not groups and same >= 0.57 * len(words)
        if printed:
            m = m | (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 86)
        paths = stencils.pieces(m, list(ridges.strokes(m, limit=166)))
        if not max(4, 0.65 * len(subjects)) <= len(paths) <= 100:
            continue
        if printed:
            labels_ = [dict(z, surface=z["box"], role="node") for z in words]
            r = assign(m, paths, [], labels_, subjects, h)
        else:
            plates = isolated(rgb, m, paths, words, h)
            if (
                not len(words) * 0.77
                <= len(plates)
                <= min(72, len(words) * (3.6 if groups else 1.67))
            ):
                continue
            plates = fragments(plates, words, h)
            assigned = vignettes.select(plates, words, h * 1.26)
            if len(assigned) < len(words) * 0.81:
                continue
            labels_ = vignettes.binding(plates, assigned, words)
            r = assign(m, paths, plates, labels_, subjects, h, groups)
        if r:
            r["inspection"].update(hue=hue, letter_height=int(h))
            return r


def resolve(rgb, lines, subjects, question):
    terms = set(map(token, subjects))
    if not 3 <= len(terms) == len(subjects) <= 36:
        return
    grouped = bool(
        re.search(
            r"\b(group|column|category)\s+(names?|labels?|headings?)\b", question, re.I
        )
    )
    words = phrases.gather(rgb, lines, subjects, repeat=grouped)
    words = [z for z in words if token(z["text"]) in terms]
    if not words or {token(z["text"]) for z in words} != terms:
        return
    if not grouped and len(words) != len(terms):
        return
    if not grouped:
        measured = perimeter.resolve(rgb, words, subjects)
        if measured:
            return measured
    heights = [dimension(v["box"])[1] for v in words]
    h = round(min(median(heights), min(heights) * 1.30))
    if not 12 <= h <= 68:
        return
    return trace(rgb, words, subjects, grouped, h) or (
        None if grouped else fine(rgb, words, subjects, h)
    )
