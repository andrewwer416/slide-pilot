"""Separate dashed strokes into color layers, then verify their rhythm and landings."""

import cv2
import numpy as np

from layout_review import arrows


def layers(image, boxes, scale, nodes):
    rgb = np.asarray(image)
    raw = cv2.absdiff(rgb, cv2.medianBlur(rgb, 9)).max(2)
    source = raw.copy()
    bare = {n["id"] for n in nodes if n.get("bare")}
    for name, (x, y, r, b) in boxes.items():
        # Keep a narrow rim on text. OCR can absorb a passing stroke.
        pad = -min(4, (b - y) // 4, (r - x) // 4) if name in bare else 3
        raw[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad] = 0
    y, x = np.nonzero(raw > 18)
    if not 35 <= len(x) <= 0.1 * raw.size:
        return
    yield (raw > 35).astype(np.uint8), source
    # JPEG may bleed color across a hairline. Use a small average to
    # identify hue, with all coordinates and support from the source.
    pix = cv2.blur(rgb, (3, 3))[y, x]
    chroma = np.ptp(pix, axis=1)
    hue = cv2.cvtColor(pix[:, None], cv2.COLOR_RGB2HSV)[:, 0, 0].astype(int)
    hist = np.bincount(hue, weights=(chroma >= 10) * (raw[y, x] >= 30), minlength=180)
    hist = sum(np.roll(hist, shift) for shift in range(-3, 4))
    for _ in range(6):
        k = np.argmax(hist)
        if hist[k] < 40 * scale:
            break
        hist[(k + np.arange(-10, 11)) % 180] = 0
        color = (np.abs((hue - k + 90) % 180 - 90) <= 14) & (chroma >= 5)
        mask = np.zeros_like(raw)
        mask[y[color], x[color]] = 1
        if mask.sum() > 0.03 * raw.size:
            continue
        yield mask, source


def endpoint(p, q, boxes, scale):
    delta = (p - q) / max(1, np.linalg.norm(q - p))
    ray = p + np.arange(0, 18 * scale + 3)[:, None] * delta
    x, y = ray.T
    candidates = []
    for name, (left, t, r, b) in boxes.items():
        inside = np.flatnonzero((left <= x) & (x <= r) & (t <= y) & (y <= b))
        if len(inside) >= 2:
            candidates.append((name, ray[inside[0]]))
    if len(candidates) == 1:
        return candidates[0]


def find(image, nodes):
    """Require unbranched dash spacing and confirm on original unbridged pixels."""
    if image.mode != "RGB" or not 2 <= len(nodes) <= 96:
        return []
    boxes = {
        n["id"]: tuple(round(u * v) for u, v in zip(n["box"], image.size * 2))
        for n in nodes
        if not n.get("nested_in")
    }
    scale = max(image.size) / 1000
    found = {}
    for mask, raw in layers(image, boxes, scale, nodes):
        for a, b, pts in paths(mask, boxes, scale):
            color = mask * 255
            candidate = np.concatenate(
                [arrows.coverage(color, p, q) for p, q in zip(pts, pts[1:])]
            )
            if not len(candidate) or not 0.44 < candidate.mean() < 0.95:
                continue
            ink = np.concatenate(
                [arrows.coverage(raw, p, q) for p, q in zip(pts, pts[1:])]
            )
            margin = max(3, round(6 * scale))
            # Ignore the first border pixels. Projection alone is insufficient.
            if not all(end[2 : margin + 2].any() for end in (ink, ink[::-1])):
                continue
            if not arrows.valid(ink[margin:-margin], scale):
                continue
            norm = ((pts + 0.5) / image.size).clip(0, 1)
            found.setdefault(frozenset([a, b]), dict(a=a, b=b, path=norm.tolist()))
    return list(found.values())


def paths(mask, boxes, scale):
    # Build local centroid chains. Repeated gaps get verified independently.
    _, _, rect, mid = cv2.connectedComponentsWithStats(mask, connectivity=8)
    extent = np.max(rect[:, 2:4], axis=1)
    keep = (
        (rect[:, 4] >= max(3, 4 * scale))
        & (extent >= 2 * scale)
        & (extent <= 23 * scale)
    )
    mids = mid[keep]
    if not 6 <= len(mids) <= 250:
        return
    cost = np.linalg.norm(mids[:, None] - mids[None, :], axis=2)
    i, j = np.where(np.triu(cost <= 23 * scale, 1))
    edges = sorted(zip(cost[i, j], i, j))
    group = np.arange(len(mids))
    adj = [[] for _ in group]
    # Kruskal forest. Only accept a whole component that is a single chain.
    for _, i, j in edges:
        if group[i] != group[j]:
            group[group == group[i]] = group[j]
            adj[i].append(j)
            adj[j].append(i)
    for i in range(len(mids)):
        if len(adj[i]) != 1:
            continue
        path = [i, adj[i][0]]
        while len(adj[path[-1]]) == 2:
            p, q = adj[path[-1]]
            path.append(q if path[-2] == p else p)
        if len(path) < 6 or len(adj[path[-1]]) != 1 or path[0] > path[-1]:
            continue
        pts = mids[path]
        delta = np.diff(pts, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        period = np.median(lengths)
        if not 5 * scale < period < 23 * scale:
            continue
        if np.mean(np.abs(lengths - period) < period * 0.28) < 0.70:
            continue
        if np.min(lengths) < 0.2 * period or np.max(lengths) > 1.7 * period:
            continue
        unit = delta / lengths[:, None]
        if np.min(np.sum(unit[:-1] * unit[1:], axis=1)) < -0.22:
            continue
        pts = cv2.approxPolyDP(pts.astype(np.float32), 2.3 * scale, False).reshape(
            -1, 2
        )
        if not 2 <= len(pts) <= 18:
            continue
        a = endpoint(pts[0], pts[1], boxes, scale)
        b = endpoint(pts[-1], pts[-2], boxes, scale)
        if not a or not b or a[0] == b[0]:
            continue
        pts[0], pts[-1] = a[1], b[1]
        yield a[0], b[0], pts
