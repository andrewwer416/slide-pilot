"""Verify local traces meeting under a visibly opaque, tilted annotation."""

from itertools import combinations

import cv2
import numpy as np

from local_review import ridge


def covers(rgb, scale):
    """Locate compact tilted backings from flat regions and bordering gradients."""
    kernel = np.ones((3, 3), np.uint8)
    edge = (cv2.dilate(rgb, kernel) - cv2.erode(rgb, kernel)).max(2)
    contours, _ = cv2.findContours(
        (edge < 13).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) > 12000:
        return []
    out = []
    for c in contours:
        if len(c) < 6:
            continue
        r = cv2.minAreaRect(c)
        h, w = sorted(r[1])
        if not 9 * scale < h < 47 * scale or not 2 * h < w < min(12 * h, 230 * scale):
            continue
        if not 2.8 < min(r[2], 90 - r[2]) < 22 or cv2.contourArea(c) < 0.30 * h * w:
            continue
        angle = np.radians(r[2] - (90 if r[1][1] > r[1][0] else 0))
        axis = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        center = np.array(r[0])
        # Original pixels must show a flat-colored slip with contrasting text
        # between two long, parallel boundaries.
        x, y = np.meshgrid(
            np.linspace(-0.44, 0.44, 46) * w,
            np.r_[-0.95, -0.4, -0.32, -0.12, 0, 0.12, 0.32, 0.4, 0.95] * h,
        )
        points = center + np.stack([x, y], -1) @ axis
        u, v = np.rint(points).astype(int).transpose(2, 0, 1)
        if (
            u.min() < 0
            or v.min() < 0
            or u.max() >= rgb.shape[1]
            or v.max() >= rgb.shape[0]
        ):
            continue
        colors = rgb[v, u].astype(float)
        bands = colors[[1, 2, -3, -2]]
        bg = np.median(bands, axis=(0, 1))
        ink = np.max(abs(colors - bg), 2)
        if min((ink[[1, 2, -3, -2]] < 13).mean(1)) < 0.48:
            continue
        if min((ink[[0, -1]] > 18).mean(1)) < 0.76:
            continue
        if not 0.05 < (ink[3:6] > 37).mean() < 0.78:
            continue
        if any(np.linalg.norm(center - prev[0]) < h * 0.45 for prev in out):
            continue
        out.append((center, axis, np.array([w, h]) * 0.5 + 2))
    return out if len(out) <= 15 else []


def paths(image, nodes):
    """Walk toward the foreground overlay after masking its glyphs."""
    scale = max(0.7, max(image.size) / 1000)
    rgb = np.asarray(image)
    overlays = covers(rgb, scale)
    if not overlays:
        return
    raw = cv2.absdiff(rgb, cv2.medianBlur(rgb, 11)).max(2)
    boxes = {
        n["id"]: np.rint(np.asarray(n["box"]) * (image.size * 2)).astype(int)
        for n in nodes
        if n.get("preferred") and not n.get("nested_in")
    }
    for center, axis, span in overlays:
        poly = np.rint(
            center
            + (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (span + 2)) @ axis
        ).astype(np.int32)
        cv2.fillConvexPoly(raw, poly, 0)
        for k, (x, y, r, b) in list(boxes.items()):
            if np.all(abs(((np.array([x, y]) + [r, b]) / 2 - center) @ axis.T) < span):
                boxes.pop(k)
    mask = cv2.dilate((raw >= 21).astype(np.uint8), np.ones((3, 3), np.uint8))
    seeds = list(ridge.seed(raw, mask, boxes, scale))
    if len(seeds) > 130:
        return
    for seed in seeds:
        k, pts = ridge.walk(raw, mask, seed, scale)
        if len(pts) < 3:
            continue
        for j, (center, axis, span) in enumerate(overlays):
            dist = np.max(abs((pts - center) @ axis.T) - span, 1)
            close = np.flatnonzero(dist < 6 * scale + 2)
            if not len(close) or close[0] < 2:
                continue
            n = min(len(pts), close[0] + 2)
            if dist[n - 1] > dist[n - 2]:
                n -= 1
            yield j, k, pts[:n], span, center, axis, raw


def arm(rgb, raw, pts, scale):
    """Match incoming and outgoing colors to the entire visible arm."""
    p = cv2.approxPolyDP(pts.astype(np.float32), max(1.6, 2 * scale), False).reshape(
        -1, 2
    )
    if len(p) > 18:
        return
    x = np.linalg.norm(pts - pts[-1], axis=1)
    u = pts[-1] - pts[np.argmin(abs(x - 23 * scale))]
    if np.linalg.norm(u) < 10 * scale:
        return
    unit = u / np.linalg.norm(u)
    coords = []
    for a, b in zip(p, p[1:]):
        step = b - a
        size = np.linalg.norm(step)
        if size < 1:
            return
        normal = np.array([-step[1], step[0]]) / size
        coords.append(
            np.linspace(a, b, round(size) + 1)[:, None, :]
            + normal * np.arange(-2, 3)[:, None]
        )
    if not coords:
        return
    xx, yy = np.rint(np.vstack(coords)).astype(int).transpose(2, 0, 1)
    x = xx.clip(0, rgb.shape[1] - 1)
    y = yy.clip(0, rgb.shape[0] - 1)
    c = raw[y, x].argmax(1)
    idx = np.arange(len(c))
    power = raw[y[idx, c], x[idx, c]]
    color = rgb[y[idx, c], x[idx, c]].astype(float)
    seen = power > 27
    if seen.mean() < 0.83:
        return
    ink = np.median(color[power >= np.median(power)], axis=0)
    same = seen & (abs(color - ink).max(1) < 75)
    if same.mean() < 0.72:
        return
    if min(same[1:14].mean(), same[-14:-1].mean()) < 0.55:
        return
    return p, unit, ink


def make(a, b, center, axis, span, scale):
    """Constrain the hidden span to one straight chord or an interior elbow."""
    p, u, col = a
    q, v, other = b
    gap = q[-1] - p[-1]
    dist = np.linalg.norm(gap)
    if not 6 * scale < dist < 50 * scale or abs(col - other).max() > 60:
        return
    if abs((col - col.mean()) - (other - other.mean())).max() > 29:
        return
    path = [p]
    if u @ v < -0.975 and min(u @ gap, -v @ gap) > 0.975 * dist:
        if np.max(abs(((q[-1] + p[-1]) / 2 - center) @ axis.T) - span) > 0:
            return
    elif abs(u @ v) < 0.17:
        i, j = np.linalg.solve(np.stack((u, -v), axis=1), gap)
        corner = p[-1] + i * u
        if min(i, j) < 6 * scale or max(i, j) > 37 * scale:
            return
        if np.max(abs((corner - center) @ axis.T) - span) > -2:
            return
        path.append(corner)
    else:
        return
    return np.vstack([*path, q[::-1]])


def find(image, nodes):
    if (
        image.mode != "RGB"
        or not 2 <= len(nodes) <= 96
        or min(image.size) < 64
        or max(image.size) > 2000
        or ridge._axis(nodes)
    ):
        return []
    rgb = np.asarray(image)
    scale = max(0.7, max(image.size) / 1000)
    by_id = {n["id"]: n for n in nodes}
    if len(by_id) != len(nodes):
        return []
    options = []
    for index, key, pts, span, center, axis, raw in paths(image, nodes):
        if not ridge.eligible(image, by_id[key], pts[0]):
            continue
        result = arm(rgb, raw, pts, scale)
        if result:
            options.append((index, key, result, span, center, axis))
    if len(options) > 64:
        return []
    links = {}
    for (idx, a, first, span, center, axis), (j, b, second, *_) in combinations(
        options, 2
    ):
        if idx != j or a == b:
            continue
        path = make(first, second, center, axis, span, scale)
        if path is None:
            continue
        points = path / image.size
        if not np.all((points >= 0) & (points <= 1)):
            continue
        links.setdefault(frozenset((a, b)), dict(a=a, b=b, path=points.tolist()))
    # Drop rival explanations for the same arm. Distinct strokes can
    # share a subject only if their two landing positions are separate.
    contested = set()
    for p, q in combinations(links, 2):
        for key in p & q:
            tips = [
                np.asarray(links[x]["path"][0 if links[x]["a"] == key else -1])
                for x in (p, q)
            ]
            if np.linalg.norm((tips[0] - tips[1]) * image.size) < 8 * scale:
                contested.update((p, q))
    return [v for k, v in links.items() if k not in contested]
