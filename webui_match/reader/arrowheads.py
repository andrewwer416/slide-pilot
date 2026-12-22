"""Check an obscured terminal against other visible heads on that object.

A short approach can be much closer to another line than the width of
the arrow detector's response. Learn the appearance of the heads from
visible neighbors. A missing head or shaft invalidates the completion.
"""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from . import geometry, labels, proof, runs, strokes


def oriented(vals, axis, sign):
    view = vals.swapaxes(0, 1) if axis else vals
    return view[:, ::sign]


def find(rgb, layers, objects, edge, points, orient):
    """Compare the patch with the median of two or more distinct heads."""
    axis, sign = orient
    data = oriented(rgb, axis, sign)
    arrows = oriented(layers[4], axis, sign)
    wire = oriented(layers[0], axis, sign)
    words = oriented(layers[3], axis, sign)
    h, w = data.shape[:2]

    def xy(pt):
        x, y = pt[:: (-1 if axis else 1)]
        return (w - 1 - x if sign < 0 else x, y)

    def undo(x, y):
        p = (w - 1 - x if sign < 0 else x, y)
        return list(map(int, p[:: (-1 if axis else 1)]))

    def rect(box):
        x, y = xy(box[:2])
        u, v = xy(box[2:])
        return min(x, u), min(y, v), max(x, u), max(y, v)

    left, top, right, bottom = rect(edge)
    refs = []
    centers = []
    for pt in points:
        x, y = xy(pt)
        if x < 35 or abs(x - left) > 4 or min(y, h - y) < 14:
            continue
        if any(abs(y - k) < 14 for k in centers):
            continue
        if arrows[y - 2 : y + 3, x - 15 : x - 4].max() < 185:
            continue
        refs.append(data[y - 9 : y + 10, x - 28 : x])
        centers.append(y)
    if not 2 <= len(refs) <= 12:
        return
    proto = np.median(refs, axis=0).astype(np.uint8)
    if any(
        cv2.matchTemplate(r, proto, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.82 for r in refs
    ):
        return
    # Both wings must differ from the blank shoulders of the shaft.
    flank = proto[[4, 14], :7].mean(axis=1)
    wing = proto[[5, 13], 13:18].mean(axis=1)
    paint = proto[9, :7].mean(axis=0)
    if (
        np.linalg.norm(wing - flank, axis=1).min() < 88
        or np.linalg.norm(wing - paint, axis=1).max() > 85
    ):
        return
    for obj in objects:
        x, y, u, v = rect(obj["box"])
        if not (32 <= left - u < 138 and 36 <= u - x <= 189 and 15 <= v - y <= 75):
            continue
        if min(y, h - v) < 15 or x < 88 or v < top or y > bottom:
            continue
        lettering = words[y + 3 : v - 2, x + 3 : u - 3] > 99
        if np.count_nonzero(lettering) < 32:
            continue
        ink = data[y + 3 : v - 2, x + 3 : u - 3].astype(np.float32)
        background = np.median(ink, axis=(0, 1))
        visible = lettering & (np.linalg.norm(ink - background, axis=2) > 64)
        if visible.sum() < 22 or np.count_nonzero(visible.any(axis=1)) < 7:
            continue
        # Restrict the scan to the span of the occluding label.
        image = data[y - 11 : v + 11, left - 32 : left + 5]
        scores = cv2.matchTemplate(image, proto, cv2.TM_CCOEFF_NORMED)
        levels = np.arange(len(scores)) + y - 2
        valid = (levels >= top + 4) & (levels <= bottom - 4)
        for k in centers:
            valid &= abs(levels - k) >= 14
        scores[~valid] = 0
        a, b = np.unravel_index(scores.argmax(), scores.shape)
        if scores[a, b] < 0.88:
            continue
        cy = int(levels[a])
        cx = int(left - 4 + b)
        if arrows[cy - 1 : cy + 2, cx - 14 : cx - 3].max() < 178:
            continue
        if (scores[abs(levels - cy) > 5] > 0.78).any():
            continue
        # Look for the same paint on the exact axis. The detector alone
        # can diffuse a strong response onto an adjacent unmarked shaft.
        sample = data[cy - 1 : cy + 2, x - 84 : cx].astype(np.float32)
        dark = (np.linalg.norm(sample - paint, axis=2).min(axis=0) < 85) & (
            wire[cy - 2 : cy + 3, x - 84 : cx].max(axis=0) > 38
        )
        if dark[u - x + 87 : -5].mean() < 0.97:
            continue
        if dark[90 : u - x + 78].mean() > 0.19:
            continue
        if (
            np.linalg.norm(sample[:, 90 : u - x + 78] - paint, axis=2).min(axis=0) < 82
        ).mean() > 0.43:
            continue
        before = dark[:81]
        starts = np.flatnonzero(~before)
        if not len(starts):
            continue
        reach = 83 - int(starts[-1])
        if not 13 <= reach <= 78:
            continue
        pose = undo(cx, cy)
        elbow = undo(x - reach, cy)
        yield pose, elbow, undo(x, cy), undo(u, cy), obj["box"]


def trace(profile, leg, tip, corner, near, far):
    if dist(leg[-1], corner) < 52:
        return
    if not profile.line(far, tip):
        return
    candidate = runs.middle(profile, leg, [tip, corner], False, False)
    if not candidate:
        return
    pts, score = candidate
    if dist(pts[-2], corner) > 7 or score[0] < 0.96 or score[1] > 3 or score[2] < 0.85:
        return
    if not profile.compatible(pts[:-1]):
        return
    for a, b in zip(pts[:-2], pts[1:-1]):
        if dist(a, b) < 23:
            return
        evidence = profile.line(a, b)
        if not evidence or evidence[0] < 0.96 or evidence[1] > 3 or evidence[2] < 0.85:
            return
    lead = profile.paint(*pts[:2])
    for a, b in [(corner, near), (far, tip)]:
        if dist(a, b) < 9 or dist(profile.paint(a, b), lead) > 79:
            return
    return [list(p) for p in pts]


def review(rgb, layers, resources, owners, names, rows):
    """Run after assignment, with no effect on confirmed connections."""
    if "standard" not in resources or not 4 <= len(rows) <= 30:
        return
    pending = {
        r["a"]: i
        for i, r in enumerate(rows)
        if r["b"] is None
        and not (r.get("gap") or r.get("open_trace") or r.get("native"))
        and r["a"] in owners
    }
    if not pending:
        return
    edges = defaultdict(list)
    for row in rows:
        if row["b"] not in owners or row.get("native") or row.get("bridges"):
            continue
        route = proof.route(row)
        if len(route) < 2:
            continue
        a, b = route[-2:]
        if dist(a, b) < 40:
            continue
        direction = geometry.unit(a, b)
        axis = int(abs(direction[1]) > abs(direction[0]))
        if abs(direction[axis]) < 0.998:
            continue
        edges[row["b"], axis, 1 if direction[axis] > 0 else -1].append(b)
    if not any(len(v) > 1 for v in edges.values()):
        return
    objects = resources["standard"]["objs"]
    notes = [
        o
        for o in objects
        if not any(labels.contains(o["box"], labels.center(n["box"])) for n in names)
    ]
    if not notes:
        return
    profile = None
    found = defaultdict(list)
    for (b, axis, sign), pts in edges.items():
        if len(pts) < 2:
            continue
        for tip, corner, near, far, box in find(
            rgb, layers, notes, owners[b]["box"], pts, (axis, sign)
        ):
            if any(dist(tip, r["ends"][-1]) < 12 for r in rows if r["b"] is not None):
                continue
            if profile is None:
                profile = strokes.Profiles(rgb, layers)
                rails = runs.all_runs(profile)
                if len(rails) > 122 or runs.marks(layers):
                    return
                legs = list(
                    runs.legs(
                        profile, rails, [], runs.turns(rails, layers[4]), objects, names
                    )
                )
                if len(legs) > 92:
                    return
            options = []
            for a, info, leg, dot in legs:
                if dot or a not in pending or info["tip"] > 86:
                    continue
                if labels.box_dist(owners[a]["box"], leg[0]) > 12:
                    continue
                path = trace(profile, leg, tip, corner, near, far)
                if path is None:
                    continue
                options.append((a, path))
            if len(options) != 1:
                continue
            a, path = options[0]
            found[a].append(
                dict(
                    a=a,
                    b=b,
                    reason="matched",
                    path=[path],
                    ends=[path[0], tip],
                    stage="covered_head",
                    support=["border", "arrow", "ink"],
                    joints=[],
                    native=False,
                    sockets=[None, None],
                    surfaces=[owners[a]["box"], owners[b]["box"]],
                    bridges=[
                        dict(box=box, ends=[near, far], reason="overprinted shaft")
                    ],
                )
            )
    for a, proposals in found.items():
        if len(proposals) == 1:
            rows[pending[a]] = proposals[0]
