"""Recover missed cards and captions from nearby, similarly sized subjects."""

from collections import Counter

import cv2
import numpy as np

from ownership_review.captions import _read
from ownership_review.photos import caption
from slide_core import normalized_phrase as norm


def _side(box, text):
    left, t, r, b = box
    x, y, u, v = text
    w, h = r - left, b - t
    if (
        min(w, h) < 12
        or not 0.09 * h < v - y < 0.55 * h
        or u - x > 1.45 * w
        or abs(t + b - y - v) > 0.31 * h
    ):
        return
    if u <= left:
        sign, gap = -1, left - u
    elif x >= r:
        sign, gap = 1, x - r
    else:
        return
    if gap < 0.6 * w:
        return sign, gap, v - y


def _lateral(image, nodes, obstacles):
    dims = image.size * 2
    peers = []
    loose = []
    frames = []
    for i, n in enumerate(nodes):
        if n["id"] in obstacles or n.get("nested_in"):
            continue
        b = np.asarray(n["box"]) * dims
        if not n.get("bare"):
            if not n.get("preferred") and not n.get("label"):
                frames.append((i, b))
            elif n.get("strip") and n.get("readings"):
                pos = _side(b, np.asarray(n["strip"]) * dims)
                if pos:
                    peers.append((b[2] - b[0], b[3] - b[1], *pos))
        elif (
            n.get("preferred")
            and n.get("strip")
            and not n.get("label")
            and any(v.get("rapid_views", 0) >= 2 for v in n.get("readings", []))
        ):
            loose.append((i, b))
    if len(peers) < 2 or not loose:
        return nodes
    options = []
    for i, b in frames:
        w, h = b[2:] - b[:2]
        for j, box in loose:
            pos = _side(b, box)
            if not pos:
                continue
            sign, gap, ht = pos
            matches = [
                p
                for p in peers
                if sign == p[2]
                and abs(p[0] - w) < 0.13 * w
                and abs(p[1] - h) < 0.13 * h
                and 0.67 < ht / p[4] < 1.45
                and abs(p[3] - gap) < max(0.15 * w, ht)
            ]
            if len(matches) < 2:
                continue
            # Reject intervening subjects and competing assignments.
            left, r = (b[2], box[0]) if sign == 1 else (box[2], b[0])
            if any(
                k != i and min(box[3], s) > max(box[1], t) and min(r, u) > max(left, x)
                for k, (x, t, u, s) in frames + loose
                if k != j
            ):
                continue
            options.append((i, j))
    counts = Counter(k for p in options for k in p)
    used = set()
    out = list(nodes)
    for i, j in options:
        if counts[i] != 1 or counts[j] != 1:
            continue
        fields = {
            k: nodes[j][k]
            for k in ("quad", "strip", "preferred", "readings")
            if k in nodes[j]
        }
        out[i] = dict(nodes[i], **fields, external_caption=True)
        used.add(j)
    return [n for i, n in enumerate(out) if i not in used]


def _glyphs(image, box):
    x, y, r, b = box
    pad = max(3, round((b - y) * 0.10))
    rgb = np.asarray(image)[y + pad : b - pad, x + pad : r - pad]
    if min(rgb.shape[:2]) < 10:
        return
    levels = np.max(abs(rgb - np.median(rgb, axis=(0, 1))), axis=2)
    ink = levels > 53
    if not 0.018 < ink.mean() < 0.36:
        return
    v, u = np.where(ink)
    if np.ptp(v) > 0.8 * len(rgb) or np.ptp(v) < 0.15 * len(rgb):
        return
    if abs(u.mean() - 0.5 * rgb.shape[1]) > 0.18 * rgb.shape[1] or abs(
        v.mean() - 0.5 * len(rgb)
    ) > 0.16 * len(rgb):
        return
    xx, yy = x + pad, y + pad
    extra = max(2, round(np.ptp(v) * 0.24))
    return tuple(
        int(k)
        for k in (
            xx + min(u) - extra,
            yy + min(v) - extra,
            xx + max(u) + extra + 1,
            yy + max(v) + extra + 1,
        )
    )


def _cards(image, nodes, obstacles):
    dims = image.size * 2
    bounds = np.rint(np.asarray([n["box"] for n in nodes]) * dims).astype(int)
    peers = []
    outer = []
    for i, (n, box) in enumerate(zip(nodes, bounds)):
        if n.get("bare") or n.get("nested_in") or n["id"] in obstacles:
            continue
        w, h = box[2:] - box[:2]
        if min(w, h) < 20:
            continue
        if not n.get("preferred") and not n.get("label"):
            outer.append(i)
        elif n.get("strip") and n.get("readings"):
            a, t, r, b = np.asarray(n["strip"]) * dims
            if box[0] <= a < r <= box[2] and box[1] <= t < b <= box[3]:
                peers.append((i, w, h))
    if len(peers) < 2 or not outer:
        return nodes
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    curves = cv2.findContours(
        cv2.Canny(gray, 28, 92), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    if len(curves) > 5000:
        return nodes
    candidates = []
    for curve in curves:
        x, y, w, h = cv2.boundingRect(curve)
        if h < 16 or not 1.2 * h < w < 7 * h or cv2.contourArea(curve) < 0.89 * w * h:
            continue
        rect = np.array([x, y, x + w, y + h])
        same = [
            i for i, u, v in peers if abs(w - u) < 0.15 * u and abs(h - v) < 0.15 * v
        ]
        if len(same) < 2:
            continue
        if any(np.max(abs(bounds[i] - rect)) < 0.25 * min(h, w) for i in same):
            continue
        overlaps = np.maximum(
            0, np.minimum(rect[2:], bounds[:, 2:]) - np.maximum(rect[:2], bounds[:, :2])
        ).prod(axis=1) / (w * h)
        if not any(
            overlaps[i] > 0.24 and np.prod(bounds[i, 2:] - bounds[i, :2]) > 1.55 * w * h
            for i in outer
        ):
            continue
        if any(i not in outer and rate > 0.15 for i, rate in enumerate(overlaps)):
            continue
        if any(max(abs(rect - old)) < 5 for old, _ in candidates):
            continue
        glyphs = _glyphs(image, rect)
        if glyphs:
            candidates.append((rect, glyphs))
    if not 1 <= len(candidates) <= 10:
        return nodes
    out = list(nodes)
    ids = {n["id"] for n in nodes}
    for k, (rect, box) in enumerate(candidates):
        fields = caption(image, box)
        if not fields:
            continue
        key = "inset-" + str(k)
        while key in ids:
            key += "x"
        ids.add(key)
        b = (rect / dims).tolist()
        out.append(
            dict(id=key, box=b, context=b, bare=False, label="", inset=True, **fields)
        )
    return out


def _spacing(image, n):
    if not n.get("strip") or n.get("bare") or n.get("label") or not n.get("preferred"):
        return n
    current = norm(n["preferred"])
    if not current.replace(" ", "").isalpha():
        return n
    for v in n.get("readings", []):
        text = norm(v["text"])
        if (
            v.get("rapid_views", 0) < 2
            or text.replace(" ", "") != current.replace(" ", "")
            or text.count(" ") <= current.count(" ")
        ):
            continue
        box = _glyphs(image, np.rint(np.array(n["box"]) * (image.size * 2)).astype(int))
        if box:
            readings = _read(
                image, dict(strip=(np.asarray(box) / (image.size * 2)).tolist())
            )
            if len(readings) >= 2 and all(norm(x) == text for x in readings):
                return dict(n, preferred=v["text"])
    return n


def refine(image, nodes, obstacles):
    if image.mode != "RGB" or not 3 <= len(nodes) <= 96:
        return nodes
    refined = _lateral(image, nodes, obstacles)
    refined = _cards(image, refined, obstacles)
    if len(refined) > 96:
        return nodes
    return [_spacing(image, n) for n in refined]
