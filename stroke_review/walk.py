"""Detect stable, unbranched paths outside uncertain label and panel borders."""

import math

import cv2
import numpy as np

from connector_evidence import _interrupted_photo_line
from layout_review import arrows, strokes


def _direction(arm, scale):
    lo, hi = arm[min(3, len(arm) // 4)], arm[min(len(arm) - 1, round(11 * scale))]
    length = math.dist(lo, hi) or 1
    return (hi[0] - lo[0]) / length, (hi[1] - lo[1]) / length


def _port(arm, boxes, support, scale, pad):
    # Intersect a forward tangent with the near side of a unique subject.
    p = np.asarray(arm[0], dtype=float)
    dx, dy = _direction(arm, scale)
    limit = pad + round(6 * scale)
    hits = []
    for name, (left, t, r, b) in boxes.items():
        x, y = p
        if math.hypot(max(0, left - x, x - r), max(0, t - y, y - b)) > limit:
            continue
        offsets = []
        if x < left and dx < -0.35:
            offsets.append((x - left) / dx)
        if x > r and dx > 0.35:
            offsets.append((x - r) / dx)
        if y < t and dy < -0.35:
            offsets.append((y - t) / dy)
        if y > b and dy > 0.35:
            offsets.append((y - b) / dy)
        if not offsets or max(offsets) > limit * 1.4:
            continue
        q = p - np.array([dx, dy]) * max(offsets)
        if not (left <= q[0] <= r and t <= q[1] <= b):
            continue
        x, y = q - np.array([dx, dy]) * 4
        if not (left + 1 < x < r - 1 and t + 1 < y < b - 1):
            continue
        # Never cover a gap inside the clipping band by extrapolation alone.
        ink = arrows.coverage(support, p, q)
        if len(ink) and (~ink).sum() > max(2, round(5 * scale)):
            continue
        hits.append((name, q))
    if len(hits) == 1:
        return hits[0]


def _color_pair(image, arms, tangents):
    """Allow an elbow at a crossing only with two internally consistent inks."""
    if any(len(arm) < 10 for arm in arms):
        return {}
    colors = np.array(
        [np.median([image.getpixel(q) for q in arm[7:26]], axis=0) for arm in arms]
    )
    distances = np.linalg.norm(colors[:, None] - colors[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    pairs = {i: int(np.argmin(v)) for i, v in enumerate(distances)}
    for i, j in pairs.items():
        first, second = sorted(distances[i])[:2]
        if (
            pairs[j] != i
            or first > 26
            or second < first + 28
            or np.dot(tangents[i], tangents[j]) > 0.25
        ):
            return {}
    if min(np.dot(tangents[i], tangents[j]) for i, j in pairs.items()) > -0.95:
        return {}
    return pairs


def _walk(image, sk, boxes, support, scale, pad):
    contacts, through, seen = {}, {}, set()
    span = max(6, round(10 * scale))
    for p in sk:
        if p in seen:
            continue
        todo = [p]
        arms, component = [], set()
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            component.add(current)
            for a in sk[current]:
                if len(a) > span:
                    arms.append(a)
                else:
                    todo.append(a[-1])
        if len(component) > 40:
            continue
        arms = [a for a in arms if a[-1] not in component]
        if len(arms) == 1:
            (a,) = arms
            port = _port(a, boxes, support, scale, pad)
            if port:
                contacts[a[0], a[1]] = (*port, a)
            continue
        if len(arms) not in (2, 4, 6, 8):
            continue
        tangents = [_direction(a, scale) for a in arms]
        if len(arms) == 2:
            # A tiny spur or double outline can split an otherwise straight stroke.
            if np.dot(*tangents) > -0.78 or math.dist(arms[0][0], arms[1][0]) > span:
                continue
            pairing = {0: 1, 1: 0}
        else:
            pairing = strokes._pair_arms(image, arms, tangents, scale)
            if len(arms) == 4 and len(pairing) < 4:
                for depth in (6, 22):
                    alt = [_direction(a, scale * depth / 11) for a in arms]
                    linked = strokes._pair_arms(image, arms, alt, scale)
                    if len(linked) == 4 and all(
                        linked.get(j) == i for i, j in linked.items()
                    ):
                        pairing = linked
                        break
                else:
                    pairing = _color_pair(image, arms, tangents) or pairing
        for i, j in pairing.items():
            if pairing.get(j) == i:
                through[arms[i][0], arms[i][1]] = arms[j]
    for key, (a, start, arm) in contacts.items():
        line = [start]
        for _ in range(24):
            if len(line) + len(arm) > scale * 4000:
                break
            line.extend(arm)
            reverse = arm[-1], arm[-2]
            if reverse in contacts:
                b, end, _ = contacts[reverse]
                if a < b and len(line) > scale * 34:
                    yield a, b, np.asarray([*line, end], dtype=np.float32)
                break
            arm = through.get(reverse)
            if arm is None:
                break


def _trial(image, boxes, support, mask, scale, pad):
    sk = strokes.skeleton(mask.copy(), boxes, pad=pad)
    for a, b, line in _walk(image, sk, boxes, support, scale, pad):
        pts = cv2.approxPolyDP(line, max(1.4, 1.8 * scale), False).reshape(-1, 2)
        if not 2 <= len(pts) <= 24:
            continue
        delta = np.diff(pts, axis=0)
        unit = delta / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 0.001)
        if np.any((unit[1:] * unit[:-1]).sum(axis=1) < -0.42):
            continue
        ink = np.concatenate(
            [arrows.coverage(support, p, q) for p, q in zip(pts, pts[1:])]
        )
        margin = min(len(ink) // 6, round(11 * scale))
        if not arrows.valid(ink[margin:-margin], scale):
            # Diagonal resampling can miss one-pixel strokes. Check the
            # unsimplified walk directly, without bridging unsupported gaps.
            x, y = line[1:-1].astype(int).T
            if (
                not np.all(support[y, x] >= 20)
                or np.max(np.abs(np.diff(line[1:-1], axis=0))) > 1
            ):
                continue
        path = dict(a=a, b=b, path=((pts + 0.5) / image.size).tolist())
        if not _interrupted_photo_line(image, path):
            yield path


def _axis(nodes):
    # Charts can resemble a web of straight links between data labels.
    # Test for numeric tick labels on a regularly spaced vertical axis.
    ticks = []
    for n in nodes:
        t = n.get("preferred") or n.get("label") or ""
        try:
            value = float(t.strip(" $%").replace(",", ""))
        except ValueError:
            continue
        _, top, right, bottom = n["box"]
        ticks.append((right, (top + bottom) / 2, value))
    for x, _, _ in ticks:
        aligned = sorted((y, v) for u, y, v in ticks if abs(u - x) < 0.012)
        if len(aligned) < 5:
            continue
        diffs = np.diff(aligned, axis=0)
        for start in range(len(diffs) - 3):
            gap, step = diffs[start : start + 4].T
            if (
                min(gap) > 0.01
                and max(gap) < 1.5 * min(gap)
                and (max(step) < 0 or min(step) > 0)
            ):
                return True
    return False


def find(image, nodes):
    if len(nodes) < 2:
        return []
    scale = max(0.55, max(image.size) / 1000)
    boxes = {
        n["id"]: tuple(round(u * v) for u, v in zip(n["box"], image.size * 2))
        for n in nodes
    }
    src = np.asarray(image.convert("RGB"))
    raw = cv2.absdiff(src, cv2.medianBlur(src, 11)).max(2)
    found, confirmed = {}, {}
    for thresh, pad in ((26, 4), (52, 10), (74, 6), (62, 15)):
        mask = (raw >= thresh).astype(np.uint8)
        for row in _trial(image, boxes, raw, mask, scale, max(2, round(pad * scale))):
            key = (row["a"], row["b"])
            pts = np.asarray(row["path"]) * image.size
            dist = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
            sample = np.stack(
                [np.interp(np.linspace(0, dist[-1], 64), dist, v) for v in pts.T],
                axis=1,
            )
            histories = found.setdefault(key, [])
            if any(
                previous != thresh
                and np.max(np.linalg.norm(h - sample, axis=1)) <= 6 * scale
                for previous, h in histories
            ):
                confirmed.setdefault(key, row)
            histories.append((thresh, sample))
    return list(confirmed.values())
