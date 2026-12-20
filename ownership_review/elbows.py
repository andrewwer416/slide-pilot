"""Trace repeated dashes through elbows with unclosed cross-section verification."""

import cv2
import numpy as np

from layout_review import arrows, strokes
from stroke_review.dashes import endpoint


def fields(im, boxes, scale):
    rgb = np.asarray(im)
    raw = cv2.absdiff(rgb, cv2.medianBlur(rgb, 11)).max(2)
    mask = raw.copy()
    for x, y, r, b in boxes.values():
        p = max(2, round(3 * scale))
        mask[max(0, y - p) : b + p, max(0, x - p) : r + p] = 0
    y, x = np.nonzero(mask >= 38)
    if len(x) < 30 or len(x) > 0.075 * raw.size:
        return
    for threshold in (48, 84):
        yield (mask >= threshold).astype(np.uint8), raw
    rgb = rgb[y, x]
    hue = cv2.cvtColor(rgb[:, None], cv2.COLOR_RGB2HSV)[:, 0, 0].astype(int)
    good = (np.ptp(rgb, axis=1) >= 30) & (mask[y, x] >= 45)
    hist = np.bincount(hue[good], minlength=180)
    hist = sum(np.roll(hist, i) for i in range(-4, 5))
    for _ in range(3):
        k = np.argmax(hist)
        if hist[k] < 80 * scale:
            break
        hist[(k + np.arange(-15, 16)) % 180] = 0
        use = good & (abs((hue - k + 90) % 180 - 90) < 7)
        color = np.zeros_like(mask)
        color[y[use], x[use]] = 1
        yield color, raw


def segments(mask, boxes, scale):
    _, ids, rect, _ = cv2.connectedComponentsWithStats(mask)
    extent = rect[:, 2:4].max(1)
    ok = (
        (rect[:, 4] >= 3)
        & (extent >= 3 * scale)
        & (extent <= 36 * scale)
        & (rect[:, 4] <= extent * 6 * scale)
    )
    if not 7 <= ok.sum() <= 250:
        return
    # Bridge short gaps to propose one unbranched chain. The original
    # contrast map controls whether this is a real sequence of dashes.
    radius = max(6, round(scale * 12))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    filled = cv2.dilate(ok[ids].astype(np.uint8), k)
    _, ids, rect, _ = cv2.connectedComponentsWithStats(filled)
    keep = rect[:, 2:4].max(1) > scale * 140
    keep[0] = False
    if not keep.any():
        return
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 - 7,) * 2)
    ink = cv2.erode(keep[ids].astype(np.uint8), ker)
    proto = strokes.skeleton(ink, {}, pad=0)
    for pin, arms in proto.items():
        if len(arms) != 1:
            continue
        arm = arms[0]
        if len(arm) < scale * 120 or pin >= arm[-1] or len(proto[arm[-1]]) != 1:
            continue
        pts = cv2.approxPolyDP(
            np.array(arm, np.float32), max(2.5 * scale, 3), False
        ).reshape(-1, 2)
        if not 2 <= len(pts) <= 21:
            continue
        a = endpoint(pts[0], pts[1], boxes, scale)
        b = endpoint(pts[-1], pts[-2], boxes, scale)
        if not a or not b or a[0] == b[0]:
            continue
        pts[0], pts[-1] = a[1], b[1]
        # Dilation rounds corners of rectangular dashes. Refit each
        # nearly orthogonal run, intersect its adjacent centerlines.
        delta = np.diff(pts, axis=0)
        take = np.flatnonzero(np.linalg.norm(delta, axis=1) > 16 * scale)
        axes = np.argmax(abs(delta[take]), axis=1)
        if (
            len(take) > 1
            and take[0] == 0
            and take[-1] == len(delta) - 1
            and np.all(np.diff(axes) != 0)
            and np.max(np.min(abs(delta[take]), axis=1)) < 5 * scale
        ):
            values = [pts[0, 1 - axes[0]]]
            for k, axis in zip(take[1:-1], axes[1:-1]):
                values.append((pts[k, 1 - axis] + pts[k + 1, 1 - axis]) / 2)
            values.append(pts[-1, 1 - axes[-1]])
            corners = [
                [u, v] if axis else [v, u]
                for u, v, axis in zip(values, values[1:], axes)
            ]
            pts = np.array([pts[0], *corners, pts[-1]], np.float32)
        yield a[0], b[0], pts


def find(image, nodes):
    """Require visible terminal support and multiple repetitions on raw pixels."""
    if (
        image.mode != "RGB"
        or not 2 <= len(nodes) <= 96
        or min(image.size) < 64
        or max(image.size) > 2000
    ):
        return []
    scale = max(image.size) / 1000
    # Angled marginal annotations can overlap a dash. Never let these
    # observations become the new endpoint of a bridged sequence.
    boxes = {
        n["id"]: tuple(round(x * z) for x, z in zip(n["box"], image.size * 2))
        for n in nodes
        if not n.get("nested_in")
        and not (
            n.get("bare")
            and n.get("quad")
            and abs(n["quad"][0][1] - n["quad"][1][1]) > 0.01
        )
    }
    if len(boxes) < 2:
        return []
    out = {}
    check = None
    for mask, raw in fields(image, boxes, scale):
        for a, b, pts in segments(mask, boxes, scale):
            if check is None:
                check = (raw >= 42).astype(np.uint8) * 255
            ink = np.concatenate(
                [arrows.coverage(check, p, q) for p, q in zip(pts, pts[1:])]
            )
            if len(ink) < 40 or not 0.44 < ink.mean() < 0.95:
                continue
            margin = max(4, round(7 * scale))
            if not all(side[2 : margin + 2].any() for side in (ink, ink[::-1])):
                continue
            inner = ink[4:-4]
            gaps = np.flatnonzero(np.diff(np.r_[False, ~inner, False]))
            if np.sum(gaps[1::2] - gaps[::2] >= 2) < 5 or not arrows.valid(
                inner, scale
            ):
                continue
            out[frozenset([a, b])] = dict(
                a=a, b=b, path=((pts + 0.5) / image.size).clip(0, 1).tolist()
            )
    return list(out.values())
