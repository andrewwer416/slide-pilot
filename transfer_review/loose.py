"""Recover orthogonal dashes as runs with a common period on their own axes."""

import cv2
import numpy as np

from local_review.guarded import backing
from stroke_review.dashes import endpoint


def lines(mask, scale, flip):
    if flip:
        mask = mask.T
    # A narrow opening suppresses text without eroding dashes.
    runs = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((1, max(3, round(4 * scale))), np.uint8)
    )
    seg = cv2.morphologyEx(
        runs, cv2.MORPH_CLOSE, np.ones((1, round(9 * scale) | 1), np.uint8)
    )
    seg = cv2.morphologyEx(
        seg, cv2.MORPH_OPEN, np.ones((1, round(27 * scale) | 1), np.uint8)
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(seg)
    for x, y, w, h, _ in stats[1:]:
        if h > max(5, 5 * scale):
            continue
        section = runs[y : y + h, x : x + w].max(0)
        edge = np.flatnonzero(np.diff(np.r_[0, section, 0]))
        length = edge[1::2] - edge[::2]
        if len(length) < 3 or not 0.38 < section.mean() < 0.89:
            continue
        pitch = np.diff((edge[1::2] + edge[::2]) / 2)
        period = np.median(pitch)
        if (
            not 6 * scale <= period <= 23 * scale
            or np.mean(abs(pitch - period) < 0.26 * period) < 0.65
        ):
            continue
        pts = np.array([[x, y + 0.5 * (h - 1)], [x + w - 1, y + 0.5 * (h - 1)]])
        yield pts[:, ::-1] if flip else pts, period, len(length), flip


def refine(pin, axis, direction, raw, box, scale):
    """Snap a loose frame proposal onto a supported transverse border."""
    x, y, r, b = box
    depth = min(round(14 * scale), (b - y if axis else r - x) // 5)
    start, end = (x, r) if axis else (y, b)
    strip = raw if axis else raw.T
    band = strip[:, max(0, start) : end]
    index = round(pin[axis]) + direction * np.arange(depth + 1)
    index = index[(index >= 0) & (index < len(strip))]
    if not len(index) or band.shape[1] < 10:
        return pin
    strength = (band[index] > 38).mean(1)
    if max(strength) > 0.63:
        pin[axis] = index[np.argmax(strength)]
    return pin


def find(image, nodes):
    if not 2 <= len(nodes) <= 96 or image.mode != "RGB":
        return []
    rgb = np.asarray(image)
    raw = cv2.absdiff(rgb, cv2.medianBlur(rgb, 9)).max(2)
    scale = max(image.size) / 1000
    boxes = {
        n["id"]: tuple(round(x * y) for x, y in zip(n["box"], image.size * 2))
        for n in nodes
        if not n.get("nested_in")
    }
    frames = {n["id"] for n in nodes if not n.get("bare")}
    tilted = set()
    for n in nodes:
        if n["id"] in boxes and n.get("bare") and n.get("quad"):
            dx, dy = abs((np.array(n["quad"][1]) - n["quad"][0]) * image.size)
            if 0.05 * dx < dy < 0.5 * dx and backing(
                image, np.array(n["quad"]) * image.size
            ):
                tilted.add(n["id"])
    original = raw.copy()
    for x, y, r, b in boxes.values():
        raw[max(0, y - 2) : b + 2, max(0, x - 2) : r + 2] = 0
    found = {}
    for level in (38, 65):
        mask = (raw > level).astype(np.uint8)
        parts = [ln for flip in (False, True) for ln in lines(mask, scale, flip)]
        if len(parts) > 60:
            continue
        join = {}
        for i, (p, t, n, f) in enumerate(parts):
            for k in range(2):
                links = []
                for j, (q, u, m, g) in enumerate(parts):
                    if i == j or abs(t - u) > 0.22 * max(t, u):
                        continue
                    for other in range(2):
                        gap = q[other] - p[k]
                        a = gap[int(f)] * (2 * k - 1)
                        b = -gap[int(g)] * (2 * other - 1)
                        if f != g:
                            if min(a, b) < -3 * scale or abs(a) + abs(b) > 1.75 * t:
                                continue
                            elbow = p[k].copy()
                            elbow[int(f)] = q[other][int(f)]
                        else:
                            if (
                                abs(gap[int(not f)]) > 2
                                or not 0 < a < 3.5 * t
                                or a != b
                            ):
                                continue
                            elbow = (p[k] + q[other]) / 2
                            # Bridge an occlusion only across a slanted note.
                            if not any(
                                boxes[key][0] - 2 <= elbow[0] <= boxes[key][2] + 2
                                and boxes[key][1] - 2 <= elbow[1] <= boxes[key][3] + 2
                                for key in tilted
                            ):
                                continue
                        links.append((j, other, elbow))
                if len(links) == 1:
                    join[i, k] = links[0]
                elif not links:
                    pin = endpoint(p[k], p[1 - k], boxes, scale)
                    if (
                        pin
                        and pin[0] not in tilted
                        and np.linalg.norm(pin[1] - p[k]) < max(6, 0.84 * t)
                    ):
                        if pin[0] in frames:
                            refine(
                                pin[1],
                                int(f),
                                2 * k - 1,
                                original,
                                boxes[pin[0]],
                                scale,
                            )
                        join[i, k] = (-1, *pin)
        for (i, k), (j, a, start) in join.items():
            if j != -1:
                continue
            points = [start]
            count = 0
            for _ in range(12):
                count += parts[i][2]
                if (i, 1 - k) not in join:
                    break
                j, other, p = join[i, 1 - k]
                points.append(p)
                if j == -1:
                    if a != other and count >= 10:
                        found[frozenset((a, other))] = dict(
                            a=a,
                            b=other,
                            path=((np.array(points) + 0.5) / image.size).tolist(),
                        )
                    break
                if join.get((j, other), ())[:2] != (i, 1 - k):
                    break
                i, k = j, other
    return list(found.values())
