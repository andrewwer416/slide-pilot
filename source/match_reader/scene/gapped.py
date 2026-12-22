"""Read a path as a sequence of separate fragments with a stable cadence.
A corner need not correspond to one fragment. Neither the location of an
unseen mark nor a blank interval long enough to contain one is evidence.
"""

from collections import defaultdict
from math import dist, hypot

import cv2
import numpy as np

from match_reader import geometry as g

from . import dotted, mesh, straight, under


def components(rgb, mask):
    n, lbl, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    if n > 16000:
        return
    w, h, a = stats[:, 2:].T
    dim = np.maximum(w, h)
    ok = (
        (dim >= 4)
        & (dim <= 36)
        & (a >= 8)
        & (a <= 395)
        & (a >= dim * 1.4)
        & (a <= dim * 15)
    )
    ok[0] = False
    ids = np.flatnonzero(ok)
    if not 4 <= len(ids) <= 1450:
        return
    paint = []
    for i in ids:
        x, y, u, v, area = stats[i]
        here = np.s_[y : y + v, x : x + u]
        inside = rgb[here][lbl[here] == i]
        paint.append(np.median(inside, axis=0))
    return centers[ids], stats[ids], np.array(paint)


def clusters(centers, stats, colors):
    radius = 42
    grid = defaultdict(list)
    adj = defaultdict(list)
    for i, p in enumerate(centers):
        x, y = int(p[0] // radius), int(p[1] // radius)
        for a in range(x - 1, x + 2):
            for b in range(y - 1, y + 2):
                for j in grid[(a, b)]:
                    q = centers[j]
                    length = dist(p, q)
                    if not 5 <= length <= radius:
                        continue
                    if np.max(abs(colors[i] - colors[j])) > 49:
                        continue
                    # Rectangular lower bound on the distance between visible ends.
                    x1, y1, w, h, m = stats[i]
                    x2, y2, u, v, n = stats[j]
                    dx = max(0, x1 - x2 - u, x2 - x1 - w)
                    dy = max(0, y1 - y2 - v, y2 - y1 - h)
                    if hypot(dx, dy) > min(21.0, 5.0 + 0.53 * max(w, h, u, v)):
                        continue
                    if length < 0.54 * max(w, h, u, v) or max(n, m) > 8.0 * min(m, n):
                        continue
                    adj[i].append((length, j))
                    adj[j].append((length, i))
        grid[(x, y)].append(i)
    # Keep the nearest peer in each direction.
    reduce = {}
    for i, c in adj.items():
        keep = []
        for d, j in sorted(c):
            if any(
                g.dot(g.unit(centers[i], centers[j]), g.unit(centers[i], centers[k]))
                > 0.57
                for k in keep
            ):
                continue
            keep.append(j)
        reduce[i] = keep
    both = {i: [j for j in vs if i in reduce[j]] for i, vs in reduce.items()}
    used = set()
    for i, neighbors in both.items():
        if i in used or len(neighbors) != 1:
            continue
        chain = [i]
        used.add(i)
        prev = i
        j = neighbors[0]
        while j not in used:
            if len(both[j]) > 2:
                break
            used.add(j)
            chain.append(j)
            choices = [q for q in both[j] if q != prev]
            if not choices:
                break
            prev, j = j, choices[0]
        if len(chain) >= 4:
            yield chain


def regular(coords, size, areas):
    delta = np.diff(coords, axis=0)
    gaps = np.linalg.norm(delta, axis=1)
    step = float(np.median(gaps))
    if (
        np.std(gaps) / step > 0.226
        or np.max(gaps) > 1.52 * step
        or np.min(gaps) < 0.44 * step
    ):
        return
    if np.mean(abs(gaps / step - 1) < 0.19) < 0.59:
        return
    if min(size) < 2 or not (0.2 * step < np.median(size) < 0.88 * step):
        return
    if len(coords) < 5 or np.sum(gaps) < 73:
        return
    if len(coords) > 6 and np.quantile(areas, 0.85) > 4 * np.quantile(areas, 0.15):
        return
    directions = delta / gaps[:, None]
    turns = (directions[:-1] * directions[1:]).sum(axis=1)
    if min(turns) < -0.36 or np.mean(turns < 0.81) > 0.38:
        return
    return step


def candidates(rgb, boxes, mode="generic", red=False):
    if mode != "generic":
        return
    rounds = straight.silhouette(rgb, boxes)
    mask = mesh.mark(rgb.shape, boxes, rounds, 3)
    channels = (
        (cv2.subtract(rgb[:, :, 0], np.maximum(rgb[:, :, 1], rgb[:, :, 2])),)
        if red
        else under.relief(rgb)
    )
    for field, delta in enumerate(channels):
        for cut in (61, 112):
            layer = (delta >= cut).astype("uint8")
            layer[mask > 0] = 0
            parts = components(rgb, layer)
            if parts is None:
                continue
            centers, stats, colors = parts
            chains = list(clusters(*parts))
            from . import rhythm

            yield from rhythm.reconcile(parts, chains, layer, boxes, rounds, cut)
            for chain in chains:
                coords = centers[chain]
                areas = stats[chain, 4]
                step = regular(coords, stats[chain, 2:4].max(axis=1), areas)
                if not step:
                    continue
                contacts = []
                for points in (coords, coords[::-1]):
                    found = dotted.owner(points[:3], step, boxes, rounds)
                    if not found or found[0] > 1.68 * step:
                        break
                    contacts.append(found)
                if len(contacts) != 2:
                    continue
                (da, a), (db, b) = contacts
                if a == b or da + db > 2.55 * step:
                    continue
                if len(chain) < 7 and da + db > 2.0 * step:
                    continue
                yield dict(
                    i=a,
                    j=b,
                    path=np.rint(coords).astype(int).tolist(),
                    method="dash",
                    dots=len(coords),
                    pitch=round(step, 1),
                    level=cut,
                    spacing=[round(da, 1), round(db, 1)],
                    rate=round(0.94 - (da + db) / (step * len(coords) * 2), 3),
                )
