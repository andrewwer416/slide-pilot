"""Verify visible vector wires placed over illustrations or screenshots.

The normal vector extractor requires unbroken paths and the normal image
reader sees every exposed mark. This third check recovers a chain of small
editable segments, including runs of regular dashes. Only collinear dashes
of one style may span a blank, and only after a repeating rhythm is visible.
The two ends must both meet independently located owner surfaces.
"""

from collections import defaultdict
from math import dist
from statistics import median

import cv2
import numpy as np

from . import geometry, labels, vectors, visibility


def rhythm(a, b):
    """Two consecutive dashes face one another across a narrow gap."""
    first, second = a[0], b[0]
    if dist(first, second) < 1.25:
        return False
    u = geometry.unit(a[1], first)
    v = geometry.unit(first, second)
    t = geometry.unit(second, b[1])
    return min(geometry.dot(u, v), geometry.dot(t, v)) > 0.997


def chains(strokes):
    """Join only reciprocal, unambiguous contacts. Never splice at a crossing."""
    vertices = {(i, j): s.pts[-j] for i, s in enumerate(strokes) for j in (0, 1)}
    choices = defaultdict(list)
    styles = [(s.color, round(s.width, 2)) for s in strokes]
    for a, b in vectors._nearby(vertices, 9.0):
        i, j = a[0], b[0]
        if i == j or styles[i] != styles[j]:
            continue
        gap = dist(vertices[a], vertices[b])
        if gap > 1.25:
            if max(strokes[i].length(), strokes[j].length()) > 55:
                continue
            if not rhythm(strokes[i].at(a[1]), strokes[j].at(b[1])):
                continue
        choices[a].append((gap, b))
        choices[b].append((gap, a))
    visited = set()
    for start in vertices:
        if start[0] in visited or choices[start]:
            continue
        end = start
        segments = []
        blanks = []
        while end[0] not in visited:
            i, j = end
            visited.add(i)
            segments.append((i, j))
            options = choices[i, 1 - j]
            if not options:
                if blanks and not patterned(segments, blanks, strokes):
                    break
                yield segments, bool(blanks)
                break
            if len(options) > 1:
                break
            gap, end = options[0]
            if len(choices[end]) != 1:
                break
            if gap > 1.25:
                blanks.append(gap)


def patterned(segments, gaps, strokes):
    if len(gaps) < 4 or len(gaps) < 0.52 * len(segments):
        return False
    typical = median(gaps)
    if max(abs(v - typical) for v in gaps) > max(1.6, 0.34 * typical):
        return False
    lengths = [strokes[i].length() for i, j in segments]
    tick = median(lengths)
    return 1.15 * typical < tick < 54 and sum(
        abs(x - tick) < max(3, 0.21 * tick) for x in lengths
    ) >= 0.74 * len(lengths)


def owner(path, objects):
    """An end has to leave a particular object, not just graze a nearby border."""
    tip = path[0]
    far = next((v for v in path[1:] if dist(v, tip) > 14), None)
    if far is None:
        return
    step = np.array(geometry.unit(far, tip)) * 10
    claimed = []
    for i, o in objects.items():
        if labels.box_dist(o["box"], tip) > 6:
            continue
        contour = np.asarray(o["outline"], np.float32)
        d = cv2.pointPolygonTest(contour, tuple(tip), True)
        if d < -3.75 or d > 11:
            continue
        outward = cv2.pointPolygonTest(contour, tuple(tip - step), True)
        if outward > d - 3.2 or outward > 2:
            continue
        claimed.append(i)
    if len(claimed) == 1:
        return claimed[0]


def support(group, paint, rgb, layers):
    samples = np.vstack([vectors._sample(v) for v in group])
    x, y = np.floor(samples).astype(np.int32).T
    h, w = rgb.shape[:2]
    if x.min() < 1 or x.max() >= w - 1 or y.min() < 1 or y.max() >= h - 1:
        return False
    seen = paint[y, x] > 6
    if seen.mean() < 0.975:
        return False
    # Matching color is checked independently of the stroke detector.
    # A hidden wire crossing other visible content is not enough.
    ref = np.array(group[0].color, np.int16)
    delta = np.minimum.reduce(
        [
            np.abs(rgb[y + b, x + a] - ref).max(axis=1)
            for a, b in ((0, 0), (-1, 0), (1, 0), (0, 1), (0, -1))
        ]
    )
    real = (delta <= 47) & seen
    if real.mean() < 0.8 or (layers[0, y, x] > 65).mean() < 0.74:
        return False
    far = np.diff(np.r_[-1, np.flatnonzero(real), len(real)])
    if max(far) > 17 or min(real[:7].sum(), real[-7:].sum()) < 3:
        return False
    return True


def traces(strokes, rgb, layers, owners, roles, contribution):
    for parts, dashed in chains(strokes):
        group = [strokes[i] for i, j in parts]
        length = sum(s.length() for s in group)
        if not 60 <= length <= 3800:
            continue
        path = [p for i, j in parts for p in strokes[i].at(j)]
        a, b = owner(path, owners), owner(path[::-1], owners)
        if a is None or b is None or a == b:
            continue
        if roles.get(a) == "dest":
            a, b = b, a
            path.reverse()
        if (roles.get(a), roles.get(b)) != ("item", "dest"):
            continue
        if not support(group, contribution, rgb, layers):
            continue
        pts = np.rint(path).astype(int).tolist()
        # Keep a single walk. Zero-length vertices can appear when the
        # exported segments meet or share a cap.
        walk = [p for i, p in enumerate(pts) if not i or p != pts[i - 1]]
        if len(walk) < 2:
            continue
        interior = np.vstack([vectors._sample(s) for s in group])[::3]
        blocked = False
        for k, o in owners.items():
            if k in (a, b):
                continue
            x, y, u, v = o["box"]
            if np.any(
                (interior[:, 0] > x + 8)
                & (interior[:, 0] < u - 8)
                & (interior[:, 1] > y + 8)
                & (interior[:, 1] < v - 8)
            ):
                blocked = True
                break
        if blocked:
            continue
        yield dict(
            a=a,
            b=b,
            reason="matched",
            stage="overlay",
            native=True,
            support=["overlay"],
            path=[walk],
            ends=[walk[0], walk[-1]],
            surfaces=[owners[a]["box"], owners[b]["box"]],
            sockets=[None, None],
            joints=[],
            intermittent=dashed,
            overlay=dict(
                pieces=len(group), length=round(length, 1), color=group[0].color
            ),
        )


def review(rgb, layers, pdf, pg, owners, names, rows):
    if len(owners) < max(5, 0.77 * len(names)):
        return
    strokes, _ = vectors.primitives(pdf, pg, rgb.shape)
    if not 3 <= len(strokes) <= 750 or len({s.color for s in strokes}) < 2:
        return
    if (
        sum(len(s.pts) for s in strokes) > 10000
        or sum(s.length() for s in strokes) > 37000
    ):
        return
    contribution = visibility.contribution(pdf, pg, rgb, {s.order for s in strokes})
    if contribution is None:
        return
    roles = {i: v.get("role") for i, v in enumerate(names)}
    claims = defaultdict(list)
    for record in traces(strokes, rgb, layers, owners, roles, contribution):
        claims[record["a"]].append(record)
    confirmed = {k: v[0] for k, v in claims.items() if len(v) == 1}
    if len(confirmed) < max(3, 0.58 * len(rows)):
        return
    if len({r["overlay"]["color"] for r in confirmed.values()}) < 2:
        return
    for i, r in enumerate(rows):
        k = r["a"]
        if k not in confirmed:
            continue
        other = confirmed[k]
        if r["b"] == other["b"]:
            if not r.get("native") and not r.get("junction"):
                other["support"] += r.get("support", [])
                rows[i] = other
            else:
                r.setdefault("support", []).append("overlay")
        elif not r.get("native"):
            rows[i] = other
