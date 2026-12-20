"""Recover continuous strokes between subjects on raster slides."""

import math
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from connector_evidence import (
    _ambiguous_photo_line,
    _interrupted_photo_line,
    _photo_panels,
)
from raster_trace import _raster_chains, _raster_thin


def expand(image, nodes):
    """Look for low-contrast photos and preserve existing regions."""
    if (
        min(image.size) < 64
        or not 512 <= max(image.size) <= 2400
        or image.mode != "RGB"
    ):
        return nodes
    result = list(nodes)
    ids = {n["id"] for n in result}

    def overlaps(box, other):
        return max(box[0], other[0]) < min(box[2], other[2]) and max(
            box[1], other[1]
        ) < min(box[3], other[3])

    with ImageEnhance.Contrast(image).enhance(1.6) as sample:
        photos = _photo_panels(sample)
    for i, box in enumerate(photos):
        if any(not n.get("bare") and overlaps(box, n["box"]) for n in result):
            continue
        key = f"contrast-{i}"
        while key in ids:
            key += "x"
        ids.add(key)
        result.append(
            dict(id=key, box=list(box), label="", context=list(box), bare=False)
        )
    return result


def node_boxes(image, nodes):
    return {
        n["id"]: tuple(round(a * b) for a, b in zip(n["box"], image.size * 2))
        for n in nodes
        if not n.get("bare")
    }


def skeleton(mask, boxes, pad=1):
    h, w = mask.shape
    for left, t, r, b in boxes.values():
        mask[max(0, t - pad) : b + pad, max(0, left - pad) : r + pad] = 0
    if mask.sum() > mask.size * 0.18:
        return {}
    _, ids, rects, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.maximum(rects[:, 2], rects[:, 3]) > max(w, h) * 0.025
    keep[0] = False
    ink = keep[ids]
    if ink.sum() > 90000:
        return {}
    graph = _raster_chains(_raster_thin(bytearray(np.pad(ink, 1).tobytes()), w + 2))

    def xy(p):
        return p % (w + 2) - 1, p // (w + 2) - 1

    return {xy(p): [[xy(x) for x in a] for a in arms] for p, arms in graph.items()}


def contrast(image):
    a = np.asarray(image)
    return cv2.absdiff(a, cv2.medianBlur(a, 7)).max(2)


def on_edge(support, x, y, dx, dy, box):
    """Require visible ink to the panel boundary even inside the mask padding."""
    left, t, r, b = box
    # Test one pixel-wide cross sections, taking a small sideways tolerance
    # to account for a one-pixel tangent error. Never look forward across a gap.
    if left <= x < r:
        a = t - 1 if y < t else b
        if abs(dy) < 0.15:
            return False
        for v in range(min(y, a), max(y, a) + 1):
            u = round(x + (v - y) * dx / dy)
            if not np.any(support[v, max(0, u - 2) : u + 3] >= 20):
                return False
    elif t <= y < b:
        a = left - 1 if x < left else r
        if abs(dx) < 0.15:
            return False
        for u in range(min(x, a), max(x, a) + 1):
            v = round(y + (u - x) * dy / dx)
            if not np.any(support[max(0, v - 2) : v + 3, u] >= 20):
                return False
    return True


def _pair_arms(image, arms, directions, scale):
    """Require paired continuation across an even-degree crossing."""
    links = {}
    for i, (x, y) in enumerate(directions):
        options = sorted(
            (x * u + y * v, j) for j, (u, v) in enumerate(directions) if i != j
        )
        if options[0][0] < -0.94 and options[1][0] - options[0][0] > 0.04:
            links[i] = options[0][1]
    # An elbow just past a crossing creates two near-parallel outgoing
    # arms. Resolve the straight continuation by lateral offset and
    # require different colors between the continuation and its neighbor.
    if len(arms) == 4 and len(links) < 4:

        def ink(a):
            pixels = np.asarray([image.getpixel(q) for q in a[6:24]], "float64")
            return np.median(pixels, axis=0)

        for i, (dx, dy) in enumerate(directions):
            opposite = [
                j for j, (u, v) in enumerate(directions) if dx * u + dy * v < -0.97
            ]
            if len(opposite) != 2:
                continue
            x, y = arms[i][min(len(arms[i]) - 1, 8)]
            distances = []
            for j in opposite:
                q, r = arms[j][min(len(arms[j]) - 1, 8)]
                distances.append((abs((q - x) * dy - (r - y) * dx), j))
            (small, j), (large, k) = sorted(distances)
            if small > 2 * scale or large - small < 3 * scale:
                continue
            turn = 6 - i - j - k
            if abs(directions[turn][0] * dx + directions[turn][1] * dy) > 0.3:
                continue
            base = ink(arms[i])
            if (
                np.linalg.norm(base - ink(arms[j])) > 35
                or np.linalg.norm(base - ink(arms[k])) < 60
            ):
                continue
            links = {i: j, j: i, k: turn, turn: k}
            break
    return links


def traces(sk, boxes, image, support):
    """Follow distinct ports through crossings with reciprocal tangent support."""
    scale = max(image.size) / 1000
    # Junctions from antialiased bundles are often spread across several pixels.
    span = max(6, round(10 * scale))
    seen = set()
    through = {}
    contacts = {}

    def key(arm):
        return arm[0], arm[1]

    def direction(a):
        # Skip the center jitter when measuring outward tangents.
        b = a[min(3, len(a) // 4)]
        c = a[min(len(a) - 1, max(8, round(scale * 18)))]
        length = math.dist(b, c) or 1
        return (c[0] - b[0]) / length, (c[1] - b[1]) / length

    for p in sk:
        if p in seen:
            continue
        todo = [p]
        component = []
        arms = []
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            component.append(current)
            seen.add(current)
            for arm in sk[current]:
                if len(arm) > span:
                    arms.append(arm)
                else:
                    todo.append(arm[-1])
        if len(component) > 48:
            continue
        arms = [a for a in arms if a[-1] not in component]
        if not arms:
            continue

        if len(arms) == 1:
            a = arms[0]
            x, y = a[0]
            dx, dy = direction(a)
            nearby = []
            for k, (left, t, r, b) in boxes.items():
                gap = math.hypot(max(left - x - 1, x - r, 0), max(t - y - 1, y - b, 0))
                if gap > 2 * scale + 1:
                    continue
                # Check that the reverse ray meets this panel.
                u, v = x - dx * 5 * scale, y - dy * 5 * scale
                if left - 1 <= u < r + 1 and t - 1 <= v < b + 1:
                    if on_edge(support, x, y, dx, dy, boxes[k]):
                        nearby.append(k)
            if len(nearby) == 1:
                contacts[key(a)] = (nearby[0], a)
            continue
        if len(arms) not in (4, 6, 8):
            continue
        directions = list(map(direction, arms))
        links = _pair_arms(image, arms, directions, scale)
        for i, j in links.items():
            if links.get(j) == i:
                through[key(arms[i])] = arms[j]
    w, h = image.size
    for k, (name, arm) in contacts.items():
        line = []
        for _ in range(24):
            if len(line) + len(arm) > scale * 4000:
                break
            line.extend(arm)
            reverse = (arm[-1], arm[-2])
            if reverse in contacts:
                second = contacts[reverse][0]
                if name == second or reverse < k:
                    break
                points = cv2.approxPolyDP(
                    np.asarray(line, np.float32), 2 * scale + 0.4, False
                ).reshape(-1, 2)
                if len(points) > 18 or len(line) < 40 * scale:
                    break
                p = dict(
                    a=name,
                    b=second,
                    path=[
                        [(float(x) + 0.5) / w, (float(y) + 0.5) / h] for x, y in points
                    ],
                    confidence=0.76,
                    method="raster review",
                )
                if not _ambiguous_photo_line(image, p):
                    yield p
                break
            arm = through.get(reverse)
            if arm is None:
                break


def suppress_shorts(paths, candidates, nodes, support):
    """Resolve an OCR box made solely of intersecting strokes.

    Keep every measured link except a raster segment ending on bare OCR
    when a longer line follows that segment through the supposed text.
    Require at least two strokes crossing the box to explain its visible ink.
    """
    if not candidates:
        return list(paths)
    h, w = support.shape
    info = {n["id"]: n for n in nodes}
    scale = max(w, h) / 1000

    def coords(p):
        return np.rint(np.asarray(p["path"]) * [w, h] - 0.5).astype("int32")

    def covered(p):
        if p.get("method") != "raster" or len(p["path"]) != 2:
            return False
        a, b = p["a"], p["b"]
        if a not in info or b not in info:
            return False
        points = coords(p)
        if info[a].get("bare"):
            a, b = b, a
            points = points[::-1]
        if info[a].get("bare") or not info[b].get("bare"):
            return False
        x, y, r, s = tuple(round(t * v) for t, v in zip(info[b]["box"], [w, h, w, h]))
        if max(r - x, s - y) > scale * 90 or min(r - x, s - y) < 5:
            return False
        ink = support[y:s, x:r] >= 35
        if ink.sum() < 15:
            return False
        mask = np.zeros_like(ink, "uint8")
        superseded = False
        count = 0
        for line in candidates:
            q = coords(line)
            prev = mask.copy()
            cv2.polylines(
                mask,
                [q - np.array([x, y], dtype="int32")],
                False,
                1,
                max(3, round(scale * 5)),
            )
            if np.count_nonzero(ink & (prev != mask)) < 5:
                continue
            count += 1
            if a not in (line["a"], line["b"]) or len(q) != 2:
                continue
            if a == line["b"]:
                q = q[::-1]
            u, v = q[1] - q[0]
            ax, m = points[1] - q[0]
            span = math.hypot(u, v)
            if (
                math.dist(points[0], q[0]) < 4 * scale
                and 0.15 * span**2 < u * ax + v * m < 0.85 * span**2
                and abs(u * m - v * ax) < 4 * scale * span
            ):
                superseded = True
        return (
            superseded
            and count >= 2
            and np.count_nonzero(ink & (mask == 0)) < 0.10 * ink.sum()
        )

    return [p for p in paths if not covered(p)]


def refine(image, nodes, paths, *, discover=True):
    """Add routes that terminate on enclosed subjects in at least two contrast views."""
    if (
        image.mode != "RGB"
        or min(image.size) < 64
        or max(image.size) > 2400
        or len(nodes) > 256
        or len(paths) > 512
    ):
        return nodes, paths
    if discover:
        nodes = expand(image, nodes)
    boxes = node_boxes(image, nodes)
    if not 2 <= len(boxes) <= 64:
        return nodes, paths
    support = contrast(image)
    accepted = consensus(image, boxes, support)
    # When rendering thickens a stroke or separates neighboring pixels,
    # a reduced view can recover it. Require repeatable contact at both ends.
    edge = max(image.size)
    if edge >= 1250:
        shape = tuple(max(1, round(1000 * v / edge)) for v in image.size)
        with image.resize(shape, Image.Resampling.BOX) as sample:
            reduced = consensus(sample, node_boxes(sample, nodes), contrast(sample))
        for key, p in reduced.items():
            if key not in accepted and not _ambiguous_photo_line(image, p):
                accepted[key] = p
    # Check original ink again after contracting a short junction. Two offset
    # T intersections can otherwise look like a single four-way crossing.
    accepted = {
        k: p for k, p in accepted.items() if not _interrupted_photo_line(image, p)
    }
    old = {frozenset((p["a"], p["b"])) for p in paths}
    extra = [p for k, p in accepted.items() if k not in old]
    return nodes, suppress_shorts(paths, accepted.values(), nodes, support) + extra


def consensus(image, boxes, support):
    hits = defaultdict(list)
    for threshold in (24, 42, 60):
        sk = skeleton((support > threshold).astype("uint8"), boxes)
        votes = {}
        for p in traces(sk, boxes, image, support=support):
            votes[frozenset((p["a"], p["b"]))] = p
        for k, p in votes.items():
            hits[k].append(p)
    return {k: v[len(v) // 2] for k, v in hits.items() if len(v) >= 2}
