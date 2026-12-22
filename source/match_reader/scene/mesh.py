"""Measure line components between anonymous sites on the slide."""

from collections import defaultdict
from heapq import heappop, heappush
from itertools import combinations
from math import dist, hypot

import cv2
import numpy as np

from match_reader import geometry as g

from . import straight


def mark(shape, boxes, rounds, space=5):
    mask = np.zeros(shape[:2], np.uint8)
    for (x, y, r, b), rounded in zip(boxes, rounds):
        if rounded:
            cv2.ellipse(
                mask,
                ((x + r) // 2, (y + b) // 2),
                ((r - x) // 2 + space, (b - y) // 2 + space),
                0,
                0,
                360,
                1,
                -1,
            )
        else:
            cv2.rectangle(mask, (x - space, y - space), (r + space, b + space), 1, -1)
    return mask


def masks(rgb, red):
    if red:
        yield (
            "warm",
            (
                cv2.subtract(rgb[:, :, 0], np.maximum(rgb[:, :, 1], rgb[:, :, 2])) > 42
            ).astype("uint8"),
        )
        return
    # Reject gradual shading and require a local extremum on at least one color channel.
    kernel = np.ones((23, 23), np.uint8)
    base = np.zeros(rgb.shape[:2], np.uint8)
    for channel in cv2.split(rgb):
        val = cv2.subtract(cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel), channel)
        np.maximum(base, val, out=base)
    yield "ink", (base > 54).astype("uint8")
    yield "dark", (base > 120).astype("uint8")
    yield (
        "tint",
        (cv2.subtract(np.max(rgb, axis=2), np.min(rgb, axis=2)) > 98).astype("uint8"),
    )


def unclutter(edges):
    # Remove only the original terminal spurs. Repeated pruning would
    # turn short but genuine branch contacts into apparent loose ends.
    conn = g._halfedges(edges)
    clean = [
        e for e in edges if len(e.points) >= 25 or min(len(conn[v]) for v in e.ends) > 1
    ]
    return clean


def pieces(mask, shared=False):
    # Thin only components with room for a shaft and with a tractable number of pixels.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for i in np.argsort(-stats[:, 4])[:260]:
        if i == 0:
            continue
        x, y, w, h, a = (int(v) for v in stats[i])
        size = max(w, h)
        if a < 45:
            break
        if (
            size < 37
            or a > 63000
            or a > size * 33
            or min(w, h) > 56
            and a > 0.38 * w * h
        ):
            continue
        if x < 2 or y < 2 or x + w + 2 > mask.shape[1] or y + h + 2 > mask.shape[0]:
            continue
        region = (labels[y - 2 : y + h + 2, x - 2 : x + w + 2] == i).astype(np.uint8)
        skeleton = g.thin(region)
        edges = g._segments(skeleton)
        if not edges or len(edges) > 115:
            continue
        silent = np.zeros(region.shape, np.uint8)
        edges = unclutter(edges)
        for paths, blocked in [(edges, False)] if shared else g._route(edges, silent):
            if blocked or not paths or len(paths) > 29:
                continue
            for e in paths:
                e.points = [(a + x - 2, b + y - 2) for a, b in e.points]
            yield paths


def near(q, boxes, rounds):
    x, y = q
    for k, ((x_left, t, r, b), circle) in enumerate(zip(boxes, rounds)):
        if x < x_left - 48 or x > r + 48 or y < t - 48 or y > b + 48:
            continue
        if circle:
            dx, dy = x - 0.5 * (x_left + r), y - 0.5 * (t + b)
            f = hypot(2 * dx / (r - x_left), 2 * dy / (b - t))
            gap = hypot(dx, dy) * (1 - 1 / max(f, 1))
        else:
            gap = hypot(max(x_left - x, 0, x - r), max(t - y, 0, y - b))
        if gap <= min(36, max(12, min(b - t, r - x_left) * 0.30)):
            yield float(gap), k


def terminals(edges, boxes, rounds, allow_shallow=False):
    conn = g._halfedges(edges)
    for v, arms in conn.items():
        if len(arms) != 1:
            continue
        i, side = arms[0]
        path = edges[i].at(side)
        if len(path) < 2:
            continue
        used = {i}
        prev = edges[i].ends[1 - side]
        while len(path) < 24 and len(conn[prev]) == 2:
            choice = next(((idx, s) for idx, s in conn[prev] if idx not in used), None)
            if choice is None:
                break
            j, s = choice
            path = path + edges[j].at(s)
            used.add(j)
            prev = edges[j].ends[1 - s]
        if len(path) < 7:
            continue
        tip = path[0]
        options = sorted(near(tip, boxes, rounds))
        if not options:
            continue
        gap, k = options[0]
        if len(options) > 1 and options[1][0] - gap < 6:
            continue
        vec = g.ray(path, 23)
        x_left, t, r, b = boxes[k]
        normal = g.unit(((x_left + r) / 2, (t + b) / 2), tip)
        if not rounds[k]:
            x, y = tip
            face = g.unit((min(max(x_left, x), r), min(max(t, y), b)), tip)
            if g.dot(face, g.ray(path, 9)) > 0.72:
                vec = face
        if g.dot(vec, normal) < 0.25:
            if not allow_shallow or gap > 17 or len(path) < 39:
                continue
            far = g.unit(path[9], path[min(42, len(path) - 1)])
            if g.dot(far, vec) < 0.85:
                continue
            if g.dot(normal, far) < 0.26:
                if rounds[k] or gap > 13:
                    continue
                if g.dot(face, far) < 0.23 or g.dot(face, vec) < 0.16:
                    # A dot centered on a port may deflect the last few
                    # skeleton pixels. Require the more distant shaft to
                    # independently point into that same face.
                    if gap > 9 or len(path) < 55 or g.dot(face, normal) < 0.98:
                        continue
                    along = g.unit(path[20], path[54])
                    if (
                        min(g.dot(face, along), g.dot(normal, along)) < 0.27
                        or g.dot(vec, along) < 0.86
                    ):
                        continue
                    far = along
            vec = far
        yield dict(node=v, k=k, gap=round(gap, 1), p=tip, d=vec)


def trace(edges, a, b):
    adj = g._halfedges(edges)
    todo = [(0, a)]
    seen = set()
    tracks = {a: []}
    best = {a: 0}
    while todo:
        n, v = heappop(todo)
        if v in seen:
            continue
        seen.add(v)
        if v == b:
            return tracks[v]
        for i, k in adj[v]:
            e = edges[i]
            w = e.ends[1 - k]
            length = n + len(e.points)
            if w in seen or best.get(w, float("inf")) <= length:
                continue
            best[w] = length
            tracks[w] = tracks[v] + e.at(k)
            heappush(todo, (length, w))
    return []


def simplify(points):
    if len(points) < 2:
        return []
    return cv2.approxPolyDP(np.array(points, np.int32), 2.7, False)[:, 0].tolist()


def measure(rgb, boxes, rounds, red, shared=False):
    occlude = mark(rgb.shape, boxes, rounds)
    for kind, mask in masks(rgb, red):
        mask[occlude == 1] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for edges in pieces(mask, shared):
            ends = list(terminals(edges, boxes, rounds))
            if len(ends) >= 2:
                yield kind, edges, ends


def pairs(ends, boxes, mode):
    if len(ends) == 2:
        a, b = ends
        if a["k"] != b["k"] and (
            mode != "lineage" or straight.different_level(boxes[a["k"]], boxes[b["k"]])
        ):
            yield a, b
        return
    if len(ends) > 12 or len(set(p["k"] for p in ends)) != len(ends):
        return
    if mode in ("family", "lineage"):
        y = [(boxes[e["k"]][1] + boxes[e["k"]][3]) * 0.5 for e in ends]
        step = np.median([boxes[e["k"]][3] - boxes[e["k"]][1] for e in ends])
        if (
            max(y) - min(y) > 2.25 * step
            or min(
                sum(t < min(y) + step * 0.48 for t in y),
                sum(t > max(y) - step * 0.48 for t in y),
            )
            > 2
        ):
            return
        for a, b in combinations(ends, 2):
            if straight.different_level(boxes[a["k"]], boxes[b["k"]]):
                yield a, b
        return
    # Several aligned inputs and outputs on one continuous bus.
    for axis in (0, 1):
        if not all(abs(p["d"][axis]) > 0.9 for p in ends):
            continue
        out = [p for p in ends if p["d"][axis] > 0]
        back = [p for p in ends if p["d"][axis] < 0]
        if not out or not back:
            continue
        if min(p["p"][axis] for p in back) - max(p["p"][axis] for p in out) < 12:
            continue
        for a in out:
            for b in back:
                yield a, b


def drawn(rgb, boxes, mode, red):
    rounds = straight.silhouette(rgb, boxes)
    for kind, edges, ends in measure(
        rgb, boxes, rounds, red, mode in ("family", "lineage")
    ):
        for a, b in pairs(ends, boxes, mode):
            i, j = a["k"], b["k"]
            pa, pb = a["p"], b["p"]
            path = trace(edges, a["node"], b["node"])
            if len(path) < 36 or len(path) > 5.4 * dist(pa, pb):
                continue
            if a["gap"] + b["gap"] > 32:
                continue
            if straight.clearance(boxes[i], boxes[j]) < 0.185 and len(path) < 74:
                continue
            poly = simplify(path)
            length = sum(dist(x, y) for x, y in zip(poly, poly[1:]))
            if len(poly) > 32 or len(path) > 1.15 * length:
                continue
            if length < 100 and len(poly) > 7:
                continue
            branch = False
            if len(ends) == 2:
                # An acute return or two contacts on the same face can
                # be the remnants of a truncated bus. Use only confirmed
                # return edges between subjects already connected.
                segs = [g.unit(x, y) for x, y in zip(poly, poly[1:]) if dist(x, y) > 8]
                if any(g.dot(u, v) < -0.59 for u, v in zip(segs, segs[1:])):
                    continue
                coarse = cv2.approxPolyDP(
                    np.array(poly, np.int32), max(6, 0.058 * length), False
                )[:, 0].tolist()
                if (
                    len(coarse) == 3
                    and g.dot(
                        g.unit(coarse[1], coarse[0]), g.unit(coarse[1], coarse[2])
                    )
                    > 0.64
                ):
                    continue
                if length > 1.88 * dist(pa, pb) and g.dot(a["d"], b["d"]) > 0.55:
                    # A zigzag where two unmarked arms end together has
                    # no evidence that either arm turns into the other.
                    branch = True
                branch = branch or (
                    g.dot(a["d"], b["d"]) > 0.74
                    and len(segs) >= 2
                    and (
                        mode in ("lineage", "family")
                        or all(max(abs(x), abs(y)) > 0.95 for x, y in segs)
                    )
                )
            yield dict(
                i=i,
                j=j,
                path=poly,
                rate=round(0.93 - min(0.7, (a["gap"] + b["gap"]) / 200), 3),
                spacing=[a["gap"], b["gap"]],
                method=kind,
                ends=len(ends),
                return_only=branch,
            )


def similar(a, b):
    # Compare in the same direction.
    line = b["path"] if b["i"] == a["i"] else b["path"][::-1]
    if min(dist(a["path"][k], line[k]) for k in (0, -1)) < 24:
        return True
    # Keep a second visibly different stroke when it returns to another face.
    p = np.array(a["path"], np.int32)
    return all(abs(cv2.pointPolygonTest(p, tuple(q), True)) < 14 for q in line)


def reuses(p, firm):
    # A continuous component can follow two existing paths through a
    # junction or the edge of an image. Do not count that as a new pair.
    if p.get("ends", 2) > 2 or not firm:
        return False
    coords = np.array(p["path"], float)
    points = np.vstack(
        [
            np.linspace(a, b, max(1, round(dist(a, b) / 4)), endpoint=False)
            for a, b in zip(coords, coords[1:])
        ]
    )
    for e in firm:
        if not {p["i"], p["j"]}.intersection((e["i"], e["j"])):
            continue
        a, b = np.array(e["path"], float)[[0, -1]]
        v = b - a
        u = ((points - a) @ v / max(1, v @ v)).clip(0, 1)
        common = np.linalg.norm(points - (a + u[:, None] * v), axis=1) < 7
        if common.sum() >= 10 and common.mean() > 0.30:
            return True
    return False


def combine(firm, options):
    visible = defaultdict(list)
    for p in firm + sorted(
        (e for e in options if not reuses(e, firm)), key=lambda e: -e["rate"]
    ):
        k = tuple(sorted([p["i"], p["j"]]))
        if p.get("return_only") and not visible.get(k):
            continue
        if any(similar(e, p) for e in visible[k]):
            continue
        visible[k].append(p)
    return [e for v in visible.values() for e in v]
