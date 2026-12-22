"""Locate repeated containers or adjacent illustrations.

Each stroke endpoint belongs to a physical object, which can be distinct
from its printed caption. Derive locations without a fixed caption side.
"""

from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np

from match_reader.labels import area, center, contains, cover, dimension

from . import assign, printmap, shapes


def planes(rgb):
    blurred = cv2.GaussianBlur(rgb, (5, 5), 0.82)
    edges = cv2.Canny(blurred, 22, 58)
    for width in (3, 7):
        yield cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, np.ones((width, width), np.uint8)
        )
    gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
    for q in (gray, cv2.bitwise_not(gray)):
        # Leave most of each solid surface intact while removing lines.
        m = cv2.morphologyEx(
            (q > 145).astype("uint8"),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        )
        yield m


def silhouettes(rgb):
    for mask in planes(rgb):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 18000:
            continue
        for c in contours:
            x_left, t, w, h = cv2.boundingRect(c)
            if (
                min(w, h) < 40
                or max(w, h) > 0.40 * max(rgb.shape[:2])
                or not 0.46 <= w / h < 5.4
            ):
                continue
            hull = cv2.convexHull(c)
            coverage = cv2.contourArea(hull) / ((w - 1) * (h - 1))
            if coverage < 0.69 or cv2.contourArea(c) < 0.74 * coverage * w * h:
                continue
            kind = "panel"
            if coverage < 0.86:
                xy = (2 * (hull[:, 0] - [x_left, t]) / [w - 1, h - 1]) - 1
                err = abs(np.linalg.norm(xy, axis=1) - 1)
                if np.median(err) > 0.085 or err.max() > 0.22:
                    if coverage < 0.8:
                        continue
                else:
                    kind = "oval"
            yield [x_left, t, x_left + w - 1, t + h - 1], kind


def rounds(rgb):
    """Recover arcs even where the caption or connector interrupts a circle."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(frame, (5, 5), 1.25)
    if cv2.countNonZero(cv2.Canny(soft, 24, 48)) > 46000:
        return
    centers = cv2.HoughCircles(
        soft,
        cv2.HOUGH_GRADIENT,
        1.3,
        26,
        param1=48,
        param2=26,
        minRadius=21,
        maxRadius=100,
    )
    if centers is None:
        return
    for cx, cy, r in centers[0][:110]:
        left, top, right, bottom = map(
            round, (2 * (cx - r), 2 * (cy - r), 2 * (cx + r), 2 * (cy + r))
        )
        if left >= 0 and top >= 0 and right < rgb.shape[1] and bottom < len(rgb):
            yield [left, top, right, bottom], "oval"


def inventory(rgb, shapes_found=()):
    kept = []
    cached = [
        (z["box"], z["kind"])
        for z in shapes_found
        if z["kind"] in ("oval", "panel") and min(dimension(z["box"])) >= 42
    ]
    from itertools import chain

    for box, kind in chain(cached, silhouettes(rgb), rounds(rgb)):
        if any(printmap.iou(box, b) > 0.85 for b, k in kept):
            continue
        kept.append((box, kind))
        if len(kept) > 350:
            return []
    if not kept:
        return []
    signal = shapes.support(rgb, [p[0] for p in kept])
    # The first radius from an open arc can land on the soft inner fill.
    # Measure both sides of this rim before treating it as a picture.
    for i, ((b, k), (oval, panel, sides)) in enumerate(zip(kept, signal)):
        if k != "oval" or oval > 0.61:
            continue
        x_left, t, r, v = b
        nearby = [
            [x_left - d, t - d, r + d, v + d]
            for d in (-4, 3, 5)
            if min(x_left, t, rgb.shape[1] - r, len(rgb) - v) > d
        ]
        for loc, row in zip(nearby, shapes.support(rgb, nearby)):
            if row[0] + row[2] > signal[i][0] + signal[i][2] + 0.064:
                kept[i] = (loc, k)
                signal[i] = row
    options = []
    arcs = shapes.support(rgb, [p[0] for p in kept], extent=True)
    for (box, kind), (oval, panel, sides), (arc, bins) in zip(kept, signal, arcs):
        fit = max(oval, panel)
        if oval > panel + 0.13:
            kind = "oval"
        if kind == "oval":
            if arc < 0.61 or bins < 6 or oval < panel + 0.055:
                continue
            if min(oval, sides) < 0.21 and (bins < 7 or arc < 0.76):
                continue
            if oval < 0.31 and (oval < 0.16 or oval < 2 * panel or arc < 0.73):
                continue
            fit = 0.58 * oval + 0.42 * arc
        elif fit < 0.295 or sides < 0.21:
            continue
        x_left, t, r, b = box
        w, h = dimension(box)
        dx, dy = round(0.15 * w), round(0.15 * h)
        core = rgb[t + dy : b - dy : 2, x_left + dx : r - dx : 2]
        if core.size < 50:
            continue
        variation = float(np.max(np.std(core.reshape(-1, 3), axis=0)))
        rx = core.reshape(-1, 3)
        peripheral = np.median(rx, axis=0)
        mass = float(np.mean(np.max(np.abs(rx - peripheral), axis=1) > 42))
        color = bool(variation > 24 and mass > 0.069)
        options.append(
            dict(
                box=box,
                kind=kind,
                rich=color,
                fit=round(float(0.55 * fit + 0.45 * sides), 3),
            )
        )
    out = []
    for p in sorted(options, key=lambda e: -e["fit"] - 0.000002 * area(e["box"])):
        if any(printmap.iou(p["box"], b["box"]) > 0.63 for b in out):
            continue
        out.append(p)
        if len(out) >= 96:
            break
    return out


def association(word, box):
    """Score an inscription or a nearby narrow gap. No score for a distant match."""
    x, y = center(word)
    cx, cy = center(box)
    w, h = dimension(box)
    u, v = dimension(word)
    if not v:
        return
    if assign.inside(box, word) and h > 1.17 * v:
        if abs(y - cy) > 0.25 * h or max(abs(x - cx) / w, abs(y - cy) / h) > 0.32:
            return
        return "contains", abs(x - cx) / w + abs(y - cy) / h - 0.10
    if h < 1.43 * v or max(w, h) > 11 * v:
        return
    if abs(x - cx) < 0.24 * w and w > 0.38 * u:
        gap = max(word[1] - box[3], box[1] - word[3])
        if -0.19 * v <= gap < min(1.26 * v, h * 0.33):
            return ("above" if y < cy else "below"), abs(gap) / h + 1.36 * abs(
                x - cx
            ) / w
    if abs(y - cy) < 0.24 * h:
        gap = max(word[0] - box[2], box[0] - word[2])
        if -0.19 * v <= gap < min(1.52 * v, w * 0.48):
            return ("left" if x < cx else "right"), abs(gap) / w + 1.36 * abs(
                y - cy
            ) / h


def place(rgb, sites, shapes_found=()):
    if len(sites) < 3 or len(sites) > 52:
        return
    words = [e["source"]["box"] for e in sites]
    if sum(v["kind"] == "word" for v in sites) < 0.24 * len(sites):
        return
    options = inventory(rgb, shapes_found)
    good = []
    for j, obj in enumerate(options):
        b = obj["box"]
        w, h = dimension(b)
        peers = sum(
            max(abs(np.array(dimension(p["box"])) / (w, h) - 1)) < 0.22 for p in options
        )
        if peers < 3:
            continue
        owners = [i for i, q in enumerate(words) if contains(b, center(q))]
        if len(owners) > 1:
            continue
        for i, q in enumerate(words):
            if owners and i not in owners:
                continue
            testing = association(q, b)
            if not testing:
                continue
            side, error = testing
            if side != "contains" and not obj["rich"]:
                continue
            if error > 0.53:
                continue
            rating = error - 0.18 * obj["fit"] - 0.02 * min(8, peers)
            good.append((rating, i, j, side))
    paired = []
    for score, i, j, side in good:
        # A site or an image with two equally good owners is unresolved.
        if any(
            (i == a and j != b or i != a and j == b) and val <= score + 0.064
            for val, a, b, k in good
        ):
            continue
        paired.append((score, i, j, side))
    best = []
    for score, i, j, side in paired:
        w, h = dimension(options[j]["box"])
        members = [
            (v, u)
            for s, v, u, t in paired
            if (side == "contains") == (t == "contains")
            and max(abs(np.asarray(dimension(options[u]["box"])) / (w, h) - 1)) < 0.24
        ]
        if len(members) < max(3, len(sites) * 0.28):
            continue
        if any(
            printmap.iou(options[u]["box"], options[v]["box"]) > 0.05
            for (_, u), (_, v) in combinations(members, 2)
        ):
            continue
        best.append((i, j, side))
    for i, j, side in best:
        if sites[i]["kind"] != "word":
            continue
        obj = options[j]
        if any(
            i != k
            and area(cover(s["box"], obj["box"]))
            > 0.23 * min(area(s["box"]), area(obj["box"]))
            for k, s in enumerate(sites)
        ):
            continue
        sites[i].update(kind=obj["kind"], box=obj["box"], caption_side=side)


def side(rgb, box, idx, at, band=5):
    x, y, r, b = box
    im = rgb if idx % 2 == 0 else rgb.transpose(1, 0, 2)
    low, high = (y, b) if idx % 2 == 0 else (x, r)
    gap = round(0.16 * (high - low))
    lo = max(at - band, 0)
    region = im[low + gap : high - gap, lo : at + band + 1].astype("int16")
    if region.shape[1] < 5 or len(region) < 4:
        return (0.0, at)
    sharp = np.abs(region[:, 1:-2] - region[:, 2:-1]).max(axis=2)
    response = np.maximum(
        sharp, np.abs(region[:, :-3] - region[:, 3:]).max(axis=2) * 0.76
    )
    merit = (np.minimum(response / 47, 1.0)).mean(axis=0)
    index = int(np.argmax(merit))
    return float(merit[index]), lo + index + 1


def perimeter(rgb, sites):
    """Look outside an image for a visible frame.

    Learn the dimensions and caption gaps of repeated panels to propose
    missing frames, then require four independently observed edges before
    assigning one of them. Each caption can own at most one frame.
    """
    neighbors = [
        v
        for v in sites
        if v["kind"] == "panel"
        and v.get("caption_side") in ("left", "right", "above", "below")
    ]
    if len(neighbors) < 3:
        return
    for s in neighbors:
        box = list(s["box"])
        inset = round(min(11, 0.075 * min(dimension(box))))
        if inset < 6:
            continue
        for j, at in enumerate(box):
            outward = at + inset * (-1 if j < 2 else 1)
            if not 2 < outward < rgb.shape[1 - j % 2] - 2:
                continue
            strength, edge = side(rgb, box, j, outward)
            if abs(edge - at) >= 5 and strength > 0.75:
                box[j] = edge
        if not any(t is not s and area(cover(t["box"], box)) > 0 for t in sites):
            s["box"] = box
    sizes = np.array([dimension(s["box"]) for s in neighbors])
    typical = np.median(sizes, axis=0)
    coherent = (abs(sizes / typical - 1) < 0.17).all(axis=1)
    if np.sum(coherent) < max(3.0, 0.75 * len(sizes)):
        return
    displacements = defaultdict(list)
    for s, ok in zip(neighbors, coherent):
        if ok:
            displacements[s["caption_side"]].append(
                np.subtract(center(s["box"]), center(s["source"]["box"]))
            )
    for current in sites:
        if current["kind"] != "word":
            continue
        word = current["source"]["box"]
        suggestions = []
        for way, values in displacements.items():
            if len(values) < 2:
                continue
            midpoint = center(word) + np.median(values, axis=0)
            loc = (
                np.rint(np.r_[midpoint - 0.5 * typical, midpoint + 0.5 * typical])
                .astype(int)
                .tolist()
            )
            if min(loc[:2]) < 1 or loc[2] >= rgb.shape[1] - 1 or loc[3] >= len(rgb) - 1:
                continue
            found = [
                side(rgb, loc, j, at, band=round(min(17, 0.11 * min(typical))))
                for j, at in enumerate(loc)
            ]
            score, coords = zip(*found)
            if min(score) < 0.32 or np.mean(score) < 0.64:
                continue
            if max(abs(np.asarray(dimension(coords)) / typical - 1)) > 0.155:
                continue
            match = association(word, coords)
            if not match or match[0] != way or match[1] > 0.48:
                continue
            if any(
                t is not current and area(cover(t["box"], coords)) > 0 for t in sites
            ):
                continue
            suggestions.append((list(coords), way))
        if len(suggestions) == 1:
            coords, way = suggestions[0]
            current.update(box=coords, kind="panel", caption_side=way)


def boundaries(rgb, sites):
    """A wire passing close to a panel may become the panel's new edge.
    Require agreement from at least three other perimeters. Snap back only
    when the proposed edge is also individually visible in the source."""
    panels = [s for s in sites if s["kind"] == "panel"]
    if len(panels) < 4:
        return
    sizes = np.array([dimension(s["box"]) for s in panels])
    for i, subject in enumerate(panels):
        w, h = sizes[i]
        if min(w, h) < 42:
            continue
        near = np.max(abs(sizes / sizes[i] - 1.0), axis=1) < 0.184
        near[i] = False
        peers = sizes[near]
        if len(peers) < max(3, 0.42 * len(panels)):
            continue
        typical = np.median(peers, axis=0)
        agrees = np.all(
            abs(peers - typical) <= np.maximum(7.0, 0.065 * typical), axis=1
        )
        if np.mean(agrees) < 0.72:
            continue
        box = subject["box"]
        for axis in (0, 1):
            error = round(sizes[i, axis] - typical[axis])
            if error < max(9, 0.067 * typical[axis]):
                continue
            proposals = []
            for idx, delta in [(axis, error), (axis + 2, -error)]:
                level, at = side(rgb, box, idx, box[idx] + delta)
                revised = list(box)
                revised[idx] = at
                if level < 0.57 or not assign.inside(revised, subject["source"]["box"]):
                    continue
                proposals.append((level, revised))
            if len(proposals) == 1:
                subject["box"] = box = proposals[0][1]
