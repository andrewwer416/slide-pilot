"""Curved strokes in a repeated pigment between captioned illustrations.

The thin centerline, painted arrowheads, artwork and print are different
observations. Check them on separate copies. Do not turn a descriptive
footnote, a list of possible names or a color match alone into a link.
"""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import curved, figures, phrases, plates, proof, ribbons, ridges, sites, vignettes
from .inventory import token
from .labels import dimension


def angle(line, reach):
    p = np.asarray(line[0], float)
    q = next((step for step in line[1:] if dist(p, step) >= reach), line[-1])
    return (p - q) / max(1, dist(p, q))


def width_of(line, widths):
    samples = []
    for p, q in zip(line, line[1:]):
        samples.extend(np.linspace(p, q, max(1, round(dist(p, q))), endpoint=False))
    if len(samples) < 40:
        return 0
    x, y = np.rint(samples[len(samples) // 4 : len(samples) * 3 // 4]).astype(int).T
    return float(np.median(widths[y, x]))


def grown(ink, line, w):
    p = np.asarray(line[0])
    axis = angle(line, max(16, 2 * w))
    # Thinning can stop near the neck of a wedge. Test the unthinned ink
    # on both sides and follow the actual center pixels through the tip.
    flank = round(max(9, 2.2 * w))
    patch, t = ridges.slices(ink, p, axis, (-round(2 * w), round(4.8 * w)), flank)
    a = np.cumprod(patch[:, flank - 1 :: -1], axis=1).sum(axis=1)
    b = np.cumprod(patch[:, flank + 1 :], axis=1).sum(axis=1)
    thick = (2 * np.minimum(a, b) + 1) * patch[:, flank]
    window = max(3, round(0.48 * w))
    means = np.convolve(thick[t < 2.7 * w], np.ones(window) / window, "valid")
    peak = int(means.argmax())
    if not 1.51 * w <= means[peak] <= 3.37 * w:
        return
    if t[peak] > 1.48 * w or t[peak] < -1.76 * w:
        return
    start = np.searchsorted(t, 0)
    center = next((i for i in range(start, len(t)) if not patch[i, flank]), len(t)) - 1
    if start <= center < len(t) - 1 and t[center] - t[peak] >= 0.4 * w:
        if (
            t[center] < 2.7 * w
            or np.median(thick[center - window + 1 : center + 1]) < 0.64 * means[peak]
        ):
            return np.rint(p + axis * t[center]).astype(int).tolist()
        return
    # A counter or compression blemish inside a broad arrowhead may
    # interrupt the center pixel. Follow the connected foreground inside
    # a narrow strip. Even a one-row break across it ends the search.
    inner = max(1, round(0.43 * w))
    _, ids = cv2.connectedComponents(patch[:, flank - inner : flank + inner + 1])
    label = ids[start, inner]
    if not label:
        return
    end = int(np.flatnonzero(np.any(ids == label, axis=1))[-1])
    if end < start or t[end] >= 2.7 * w:
        return
    if t[end] - t[peak] < 0.4 * w:
        return
    index = np.flatnonzero(ids[end] == label)
    offset = index[np.argmin(abs(index - inner))] - inner
    tip = p + axis * t[end] + np.asarray([-axis[1], axis[0]]) * offset
    return np.rint(tip).astype(int).tolist()


def trails(rgb, ink, core, h):
    thin = figures.shafts(core, h)
    if thin is None:
        return []
    paths = curved.centerlines(rgb, thin)
    if not 4 <= len(paths) <= 180:
        return []
    widths = cv2.distanceTransform(ink, cv2.DIST_L2, 3) * 2
    strokes = []
    for option in paths:
        if option["blocked"] or len(option["ends"]) != 2:
            continue
        ends = [z["xy"] for z in option["ends"]]
        chord = dist(*ends)
        if chord < 1.9 * h or not 2.6 * h < option["length"] <= 1.95 * chord:
            continue
        route = proof.route(dict(path=option["edges"], ends=ends))
        if not 2 <= len(route) <= 94:
            continue
        w = width_of(route, widths)
        if not 1.8 <= w <= min(21, 0.58 * h, 0.13 * chord):
            continue
        tips = [grown(ink, line, w) for line in (route, route[::-1])]
        if not any(tips):
            continue
        if tips[0] and tips[0] != route[0]:
            route.insert(0, tips[0])
        if tips[1] and tips[1] != route[-1]:
            route.append(tips[1])
        fraction = ribbons.coverage(ink, route)
        if not fraction or fraction < 0.95:
            continue
        strokes.append((route, w, list(map(bool, tips)), fraction))
    if len(strokes) < 4:
        return []
    usual = median(v[1] for v in strokes)
    return [v for v in strokes if 0.62 * usual <= v[1] <= 1.52 * usual]


def drawings(rgb, strokes, letters, h):
    shade = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    layer = (shade < 157).astype(np.uint8)
    for x, y, u, v in letters:
        layer[max(0, y - 2) : v + 2, max(0, x - 3) : u + 3] = 0
    for line, w, _, _ in strokes:
        cv2.polylines(layer, [np.asarray(line, np.int32)], False, 0, round(2 * w))
    k = round(0.6 * h) | 1
    block = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    close = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, block)
    contours, _ = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 8000:
        return []
    picked = []
    for c in contours:
        x, y, w, t = cv2.boundingRect(c)
        if min(w, t) < 1.24 * h or not 1.55 * h < max(w, t) < 23 * h:
            continue
        if cv2.contourArea(c) < h * h * 1.4:
            continue
        picked.append(((x, y, x + w, y + t), c))
    return picked


def contacts(ink, strokes, pictures, cells, h):
    for line, w, flags, fill in strokes:

        def owner(side):
            return plates.contact(
                pictures, cells, np.asarray(side[0]), angle(side, h), h
            )

        i, j = owner(line), owner(line[::-1])
        if i is None or j is None or i == j:
            continue
        if not (cells[i]["text"] or cells[j]["text"]):
            continue
        row = vignettes.witness(i, j, line, cells, "curved ink", float(flags[1]))
        row.update(flares=flags, head_evidence=list(map(int, flags)), coverage=fill)
        row["support"] += ["solid pigment", "measured wedge"]
        if figures.supported(ink, row, pictures, cells, h):
            yield row


def resolve(rgb, lines, subjects):
    keys = set(map(token, subjects))
    if not 5 <= len(keys) == len(subjects) <= 34:
        return
    found = [v for v in lines if token(v["text"]) in keys]
    if len(found) < 3 or len(found) != len({token(v["text"]) for v in found}):
        return
    h = median(dimension(v["box"])[1] for v in found)
    if not 12 <= h <= 56:
        return
    sample = rgb[::13, ::13]
    if (np.ptp(sample, axis=2) > 46).mean() < 0.025:
        return
    contrast = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1] > 100
    proposals = []
    for hue, ink in ridges.inks(rgb):
        if not 0.002 < ink.mean() < 0.17:
            continue
        strokes = trails(rgb, ink, ink & contrast, h)
        if max(4, 0.71 * len(subjects)) <= len(strokes) <= min(78, 4 * len(subjects)):
            proposals.append((hue, ink, strokes))
    if len(proposals) != 1:
        return
    hue, ink, strokes = proposals[0]
    regions = phrases.stacked(rgb, found, subjects, h)
    if not regions:
        return
    words, letters = regions
    if len(words) < 0.70 * len(subjects):
        return
    pictures = drawings(rgb, strokes, letters, h)
    if not 0.75 * len(words) <= len(pictures) <= 2.2 * len(words):
        return
    assigned = vignettes.select(pictures, words, h * 1.19)
    if len(assigned) < len(subjects) * 0.7:
        return
    cells = vignettes.binding(pictures, assigned, words)
    rows = list(contacts(ink, strokes, pictures, cells, h))
    if len(rows) < max(4, len(strokes) * 0.63):
        return
    pairs = {tuple(sorted([r["a"], r["b"]])) for r in rows}
    if len(pairs) != len(rows):
        return
    owners = {i for pair in pairs for i in pair}
    if len(owners) < 0.70 * len(subjects):
        return
    ids = sorted(owners | set(assigned))
    names = [cells[t] for t in ids]
    rows = [dict(row, a=ids.index(row["a"]), b=ids.index(row["b"])) for row in rows]
    return sites.finalize(
        names,
        rows,
        True,
        subjects,
        dict(
            convention="curved ink",
            tested=len(strokes),
            landmarks=len(pictures),
            hue=hue,
        ),
        len(rows) < len(strokes),
    )
