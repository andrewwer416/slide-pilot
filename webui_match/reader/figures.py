"""Curved arrows between separate illustrations with nearby captions."""

from statistics import median

import cv2
import numpy as np

from . import curved, enclosures, geometry, ridges, sites, turned, vignettes
from .inventory import token
from .labels import box_dist, dimension


def clear(m, lines):
    for v in lines:
        x, y, u, d = v["box"]
        m[max(0, y - 2) : d + 2, max(0, x - 2) : u + 2] = 0


def pictures(m, h):
    size = max(3, round(0.12 * h) | 1)
    z = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    )
    contours, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, d = cv2.boundingRect(c)
        if min(w, d) < 1.7 * h or max(w, d) < 2.9 * h or w * d > 0.27 * m.size:
            continue
        area = cv2.contourArea(c)
        if area / (w * d) < 0.18 or area / max(w, d) < 0.52 * h:
            continue
        yield (x, y, x + w, y + d), c


def shafts(ink, h):
    """Trim only terminal twigs on a copy of the skeleton. Retain the full
    pixel widths separately for testing the flare at the end of the walk.
    """
    n, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n > 12000:
        return
    keep = (stats[:, 2:4].max(axis=1) > 1.72 * h) & (stats[:, 4] > h * 2.8)
    keep[0] = False
    if not 2 <= keep.sum() <= 200:
        return
    body = keep[ids].astype(np.uint8)
    if body.mean() > 0.09:
        return
    trace = geometry.thin(body)
    edges = geometry._segments(trace)
    if len(edges) > 1600:
        return
    for _ in range(4):
        fork = geometry._halfedges(edges)
        edges = [
            e
            for e in edges
            if min(len(fork[i]) for i in e.ends) > 1 or e.length() > 0.84 * h
        ]
    out = np.zeros_like(ink)
    for e in edges:
        cv2.polylines(out, [np.int32(e.points)], False, 1, 1)
    return out


def contact(tip, plates, names, h):
    p = np.asarray(tip["xy"])
    outward = np.negative(tip["axis"])
    scores = []
    for i, ((b, c), s) in enumerate(zip(plates, names)):

        def distance(pos):
            return min(box_dist(s["box"], pos), vignettes.clearance(c, pos))

        d = distance(p)
        # Permit a corner of a concave drawing to be part of the same
        # object. An alternative object remains a reason to abstain.
        if box_dist(b, p) < h * 0.38:
            d = min(d, 0.86 * h + 0.21 * d)
        if d > h * 2.28:
            continue
        ahead = min(distance(p + outward * u * h) for u in (0.48, 1.14, 1.73, 2.24))
        scores.append(((d + 0.55 * ahead) / h, i))
    return vignettes.endpoint(sorted(scores))


def interrupted(ink, route, h):
    """Reject an apparent tail when a similar stroke resumes on its tangent.

    Work on the original residual ink, before skeleton pruning. A small
    detached piece can have disappeared from the graph entirely. A gap
    is grounds to abstain, never to reconstruct an unobserved curve.
    """
    p = np.asarray(route[0], float)
    radius = max(9.0, 0.42 * h)
    q = next((t for t in route if np.linalg.norm(p - t) >= radius), None)
    if q is None:
        return False
    axis = (p - q) / np.linalg.norm(p - q)
    body, t = ridges.slices(
        ink, p, axis, (-round(radius), round(2.2 * h)), max(9, round(0.66 * h))
    )
    gap, width, mid = ridges.boundaries(body)
    own = width[(t < 0) & (gap <= 1)]
    if len(own) < 0.58 * radius:
        return False
    w = float(np.median(own))
    if w < 2 or w > 0.65 * h:
        return False
    # A curve can turn gradually during the gap. Require a run of
    # similar widths whose direction agrees on the far side as well.
    empty = (t > 0) & ((gap > 0.49 * w) | (width == 0))
    good = (
        (t > 0)
        & (abs(mid) < 0.6 * w + 0.22 * t)
        & (width > 0.55 * w)
        & (width < 1.52 * w)
    )
    positions = np.flatnonzero(good)
    for run in np.split(positions, np.flatnonzero(np.diff(positions) > 2) + 1):
        if len(run) < max(6, 1.23 * w):
            continue
        if empty[: run[0]].sum() < max(3, 0.63 * w):
            continue
        sample = run[: max(7, round(1.85 * w))]
        if np.ptp(mid[sample]) < 0.36 * len(sample) + 0.31 * w:
            return True
    return False


def supported(ink, row, plates, words, h):
    route = row["path"][0]
    chord = np.linalg.norm(np.subtract(route[-1], route[0]))
    for i, idx in enumerate((row["a"], row["b"])):
        if row["flares"][i]:
            continue
        points = route[:: 1 - 2 * i]
        p = points[0]
        box, contour = plates[idx]
        tissue = vignettes.clearance(contour, p)
        # A bounding box is not a caption. Empty space in the corner
        # of an uncaptioned illustration cannot support a severed tail.
        if words[idx].get("text"):
            tissue = min(tissue, box_dist(words[idx]["box"], p))
            if box_dist(box, p) < 0.38 * h:
                tissue = min(tissue, 1.24 * h)
        if tissue > 0.47 * chord or interrupted(ink, points, h):
            return False
    return True


def inspect(rgb, m, found, h, subjects):
    if not 11 <= h <= 69:
        return
    clear(m, found)
    plates = list(pictures(m, h))
    if not 0.75 * len(found) <= len(plates) <= 1.5 * len(found):
        return
    chosen = vignettes.select(plates, found, h)
    if len(chosen) < 0.74 * len(found):
        return
    words = vignettes.binding(plates, chosen, found)
    frames = [enclosures.rectangle(tuple(v["surface"])) for v in words]
    copy = np.zeros_like(m)
    for b, c in plates:
        cv2.drawContours(copy, [c], -1, 1, -1)
    ink = m & (1 - cv2.dilate(copy, np.ones((3, 3), np.uint8)))
    thin = shafts(ink, h)
    if thin is None:
        return
    paths = curved.centerlines(rgb, thin)
    rows = []
    for path in paths:
        if len(path["ends"]) != 2 or path["blocked"]:
            continue
        p, q = path["ends"]
        i, j = (contact(t, plates, words, h) for t in (p, q))
        if i is None or j is None or i == j:
            continue
        row = curved.walk(ink, frames, path, (i, p["xy"]), (j, q["xy"]))
        if row and any(row["flares"]) and supported(ink, row, plates, words, h):
            rows.append(row)
    if len(rows) < max(4, len(plates) * 0.78, len(paths) * 0.67):
        return
    involved = {r[k] for r in rows for k in ("a", "b")}
    if len(involved) < len(plates) * 0.79:
        return
    return sites.finalize(
        words,
        rows,
        True,
        subjects,
        dict(
            convention="adjacent artwork",
            tested=len(paths),
            rotation=found[0].get("rotation", 0),
        ),
        len(rows) < len(paths),
    )


def resolve(rgb, lines, subjects):
    keys = set(map(token, subjects))
    if not 4 <= len(keys) == len(subjects) <= 36:
        return
    samples = rgb[::11, ::11]
    if (np.ptp(samples, axis=2) > 29).mean() > 0.036 or (
        samples.min(axis=2) > 225
    ).mean() < 0.53:
        return
    m = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 179).astype(np.uint8)
    rotated = turned.resolve(rgb, m, lines, subjects)
    if rotated:
        found, h = rotated
        k = found[0]["rotation"] // 90
        sheet = np.ascontiguousarray(np.rot90(rgb, k))
        ink = np.ascontiguousarray(np.rot90(m, k))
        labels = [
            dict(v, box=turned.restore(v["box"], 4 - k, sheet.shape)) for v in found
        ]
        result = inspect(sheet, ink, labels, h, subjects)
        return turned.unturn(result, k, rgb.shape)
    found = [v for v in lines if token(v["text"]) in keys]
    if len(found) < 0.81 * len(keys) or len(found) != len(
        {token(v["text"]) for v in found}
    ):
        return
    h = median(dimension(v["box"])[1] for v in found)
    return inspect(rgb, m, found, h, subjects)
