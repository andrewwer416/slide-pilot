"""Reconnect smooth, unbranched arcs by reciprocal endpoint tangents."""

import cv2
import numpy as np

from layout_review.strokes import skeleton
from local_review.guarded import backing
from local_review.ridge import eligible
from stroke_review.verify import profiles
from stroke_review.walk import _axis


def fragments(raw, boxes, pad, scale):
    graph = skeleton((raw > 31).astype("uint8"), boxes, pad=pad)
    arcs = []
    for key, branches in graph.items():
        for b in branches:
            if key < b[-1] and len(b) > max(10, 12 * scale):
                pts = np.asarray(b, dtype=float)
                arcs.extend([pts, pts[::-1]])
    return arcs


def tangent(a, scale):
    i = min(round(13 * scale), len(a) - 2)
    d = a[:2].mean(0) - a[i - 1 : i + 2].mean(0)
    return d / max(1, np.linalg.norm(d))


def assemble(arcs, scale):
    # At crossings, skeleton junctions are small patches with many short edges.
    # Match the long outer pieces across them with an explicit locality penalty.
    p = np.stack([a[0] for a in arcs])
    v = np.stack([tangent(a, scale) for a in arcs])
    gap = p[None] - p[:, None]
    aligned = -(v @ v.T)
    forward = (gap * v[:, None]).sum(-1)
    lateral = np.abs((gap * np.stack([-v[:, 1], v[:, 0]], axis=1)[:, None]).sum(-1))
    dist = np.linalg.norm(gap, axis=-1)
    allowed = (forward >= -1.6) & (lateral < 3 * scale + 0.24 * dist)
    allowed &= allowed.T.copy()
    allowed &= (aligned > 0.78) & (dist < max(45, 40 * scale))
    score = dist / scale + (1 - aligned) * 42 + (lateral + lateral.T) * 1.2
    order = np.arange(len(arcs)) // 2
    score[~allowed | (order[:, None] == order[None])] = 1e6
    chosen = score.argmin(1)
    linked = {
        k: j for k, j in enumerate(chosen) if chosen[j] == k and score[k, j] < 1e6
    }
    for i in range(len(arcs)):
        if i in linked:
            continue
        path = [arcs[i]]
        j = i ^ 1
        while j in linked:
            k = linked[j]
            path.append(arcs[k])
            j = k ^ 1
        if i >= j:
            continue
        # An unpaired third arm near the interior is an ambiguous branch.
        # Another true crossing would have an opposite partner.
        route = np.vstack(path)
        ends = [k for k in range(len(arcs)) if k not in linked and k not in (i, j)]
        if ends and len(route) > 40:
            mid = route[16:-16:2]
            if any(
                np.min(np.sum((mid - p[k]) ** 2, axis=1)) < max(4, 5 * scale) ** 2
                for k in ends
            ):
                continue
        yield route


def anchor(a, boxes, scale):
    v = tangent(a, scale)
    ray = a[0] + np.arange(1, 28 * scale + 2)[:, None] * v
    inside = ((ray[:, None] >= boxes[:, :2]) & (ray[:, None] <= boxes[:, 2:])).all(-1)
    keys = np.flatnonzero(inside.sum(0) >= 2)
    if len(keys) != 1:
        return
    k = keys.item()
    hit = ray[inside[:, k].argmax()]
    frac = (hit - boxes[k, :2]) / np.maximum(1, boxes[k, 2:] - boxes[k, :2])
    if np.min(np.abs(frac - 0.5)) > 0.31:
        return
    return k, hit


def valid(path, raw, scale, rgb):
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    # Reject straight edges and abrupt bends.
    if lengths[-1] < 64 * scale:
        return False
    count = max(5, round(lengths[-1] / (13 * scale)))
    pts = np.column_stack(
        [np.interp(np.linspace(0, lengths[-1], count), lengths, col) for col in path.T]
    )
    chord = pts[-1] - pts[0]
    d = np.linalg.norm(chord)
    if d < 38 * scale:
        return False
    if abs((pts - pts[0]) @ np.array([-chord[1], chord[0]])).max() < 8 * d * scale:
        return False
    delta = np.diff(pts, axis=0)
    u = delta / np.maximum(1, np.linalg.norm(delta, axis=1))[:, None]
    turns = (u[1:] * u[:-1]).sum(1)
    if turns.min() < 0.5 or np.median(turns) < 0.81:
        return False
    # A gap may lie in the blurred skirt of two separate strokes. Check
    # each cross-section without borrowing ink from either neighbor.
    cross = np.concatenate([strength for strength, _ in profiles(rgb, path, scale)])
    margin = round(12 * scale)
    weak = cross[margin:-margin] < max(19, 0.3 * np.median(cross))
    limits = np.flatnonzero(np.diff(np.r_[False, weak, False]))
    if np.any(limits[1::2] - limits[::2] > max(2, 2.4 * scale)):
        return False
    # Require continuous ink along the fitted path, including endpoint approach.
    pts = np.column_stack(
        [np.interp(np.arange(2, lengths[-1] - 1), lengths, col) for col in path.T]
    )
    # A sustained hue change at a crossing can indicate a switch between
    # two routes. Ignore small color differences caused by antialiasing.
    dx, dy = np.gradient(pts, axis=0).T
    transverse = (
        pts[:, None] + np.arange(-2, 3)[:, None] * np.stack([-dy, dx], axis=-1)[:, None]
    )
    x, y = np.rint(transverse).astype(int).transpose(2, 0, 1)
    pixels = rgb[y.clip(0, rgb.shape[0] - 1), x.clip(0, rgb.shape[1] - 1)].astype(float)
    hue = pixels - pixels.mean(2, keepdims=True)
    ix = np.ptp(hue, axis=2).argmax(1)
    ink = hue[np.arange(len(pts)), ix]
    a, b = np.median([ink[margin : 2 * margin], ink[-2 * margin : -margin]], axis=1)
    if (
        min(np.linalg.norm(a), np.linalg.norm(b)) > 30
        and a @ b < 0
        and np.linalg.norm(a - b) > 65
    ):
        return False
    x, y = np.rint(pts).astype(int).T
    mask = raw[y.clip(0, raw.shape[0] - 1), x.clip(0, raw.shape[1] - 1)] > 19
    return mask.mean() >= 0.98 and max(
        np.diff(np.flatnonzero(np.r_[True, mask, True])), default=0
    ) <= max(3, 3.5 * scale)


def safe(image, n, point):
    if not n.get("preferred") or n.get("nested_in"):
        return False
    if not n.get("bare"):
        return True
    if not n.get("quad") or not eligible(image, n, point):
        return False
    return not backing(image, np.array(n["quad"]) * image.size)


def find(image, nodes):
    if (
        not 2 <= len(nodes) <= 96
        or _axis(nodes)
        or image.mode != "RGB"
        or not 64 <= min(image.size) <= max(image.size) <= 2000
    ):
        return []
    scale = max(0.7, max(image.size) / 1000)
    rgb = np.asarray(image)
    raw = cv2.absdiff(rgb, cv2.medianBlur(rgb, 11)).max(2)
    evidence = cv2.dilate(raw, np.ones((5, 5), np.uint8))
    boxes = {
        n["id"]: np.rint(np.asarray(n["box"]) * (image.size * 2)).astype(int)
        for n in nodes
    }
    if len(boxes) != len(nodes):
        return []
    rect = np.array(list(boxes.values()))
    keys = list(boxes)
    out = {}
    for padding in (4, 11):
        arcs = fragments(raw, boxes, round(padding * scale), scale)
        if not 2 <= len(arcs) <= 280:
            continue
        for a in assemble(arcs, scale):
            first = anchor(a, rect, scale)
            last = anchor(a[::-1], rect, scale)
            if first is None or last is None or first[0] == last[0]:
                continue
            if not all(safe(image, nodes[k], pt) for k, pt in (first, last)):
                continue
            path = np.vstack([first[1], a, last[1]])
            pts = cv2.approxPolyDP(
                path.astype(np.float32), max(0.95, 0.90 * scale), False
            ).reshape(-1, 2)
            if not 4 <= len(pts) <= 42 or not valid(pts, evidence, scale, rgb):
                continue
            i, j = keys[first[0]], keys[last[0]]
            out.setdefault(
                frozenset((i, j)),
                dict(a=i, b=j, path=((pts + 0.5) / image.size).tolist()),
            )
    return list(out.values())
