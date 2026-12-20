"""Find repeated caption cards inside larger decorative or map regions."""

import cv2
import numpy as np

from endpoint_review.labels import locate, preferred


def candidates(image, nodes, obstacles):
    dims = image.size * 2
    scale = max(image.size) / 1000
    outer = [
        (n, np.array(n["box"]) * dims)
        for n in nodes
        if not n.get("bare")
        and not n.get("label")
        and not n.get("nested_in")
        and n["id"] not in obstacles
    ]
    outer = [
        (n, b)
        for n, b in outer
        if b[2] - b[0] >= 80 * scale and b[3] - b[1] >= 50 * scale
    ]
    if not 2 <= len(outer) <= 48:
        return {}
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    cnts, _ = cv2.findContours(
        cv2.Canny(gray, 30, 90), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(cnts) > 4000:
        return {}
    seen = {}
    for cnt in cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        if not 20 * scale <= h <= 105 * scale or not 1.3 <= w / h <= 7:
            continue
        if cv2.contourArea(cnt) < 0.88 * w * h:
            continue
        shape = cv2.approxPolyDP(cnt, max(2.5, 2.5 * scale), True)
        if len(shape) != 4 or not cv2.isContourConvex(shape):
            continue
        owner = [
            n["id"]
            for n, (a, b, c, d) in outer
            if a < x
            and b < y
            and x + w < c
            and y + h < d
            and w * h < 0.48 * (c - a) * (d - b)
        ]
        if len(owner) != 1:
            continue
        # Require a flat card interior with a smaller run of contrasting glyphs around the center.
        ix = round(0.075 * w)
        iy = round(0.12 * h)
        roi = gray[y + iy : y + h - iy, x + ix : x + w - ix]
        ink = abs(roi - np.median(roi)) > 42
        if not 0.02 < ink.mean() < 0.31:
            continue
        rows, cols = np.where(ink)
        if (max(rows) - min(rows)) > 0.82 * len(roi) or (
            max(rows) - min(rows)
        ) < 0.14 * h:
            continue
        if (
            abs(np.mean(rows) + iy - h / 2) > 0.16 * h
            or abs(np.mean(cols) + ix - w / 2) > 0.17 * w
        ):
            continue
        rect = np.array([x, y, x + w, y + h])
        bucket = seen.setdefault(owner[0], [])
        if not any(np.max(abs(prev - rect)) < 4 * scale + 1 for prev in bucket):
            bucket.append(rect)
    cards = {k: lst[0] for k, lst in seen.items() if len(lst) == 1}
    return cards if len(cards) >= 2 else {}


def refine(image, nodes, obstacles):
    cards = candidates(image, nodes, obstacles)
    if not cards:
        return nodes
    replacements = []
    for k, box in cards.items():
        b = (box / (image.size * 2)).tolist()
        replacements.append(dict(id=k, box=b, context=b, bare=False, label=""))
    result = {}
    for n in locate(image, replacements):
        if n["id"] not in cards or not n.get("readings"):
            continue
        a, b, c, d = n["box"]
        x, y, r, s = n["strip"]
        if not (a <= x < r <= c and b <= y < s <= d):
            continue
        if not any(opt["rapid_views"] >= 2 for opt in n["readings"]):
            continue
        result[n["id"]] = dict(n, preferred=preferred(n), nested_card=True)
    if len(result) < 2:
        return nodes
    return [
        result.get(n["id"], n) if n["id"] in result else _spacing(image, n)
        for n in nodes
    ]


def _spacing(image, node):
    from ownership_review.captions import _read
    from slide_core import normalized_phrase as norm

    if not node.get("strip") or node.get("label"):
        return node
    current = norm(node.get("preferred", ""))
    for r in node.get("readings", []):
        text = r["text"]
        if (
            r["rapid_views"] >= 2
            and len(norm(text).split()) > len(current.split())
            and norm(text).replace(" ", "") == current.replace(" ", "")
        ):
            reads = _read(image, node)
            if reads and all(norm(s) == norm(text) for s in reads):
                return dict(node, preferred=text)
    return node


def find(image, nodes):
    """Use hue to isolate colored map routes, but verify gaps against original visible ink."""
    from layout_review import arrows, strokes
    from stroke_review.dashes import endpoint
    from stroke_review.verify import ridge

    if not 2 <= sum(bool(n.get("nested_card")) for n in nodes) <= 40:
        return []
    scale = max(image.size) / 1000
    hsv = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0].astype(int)
    active = hsv[:, :, 1] > 42
    boxes = {}
    for n in nodes:
        x, y, r, b = np.rint(np.array(n["box"]) * (image.size * 2)).astype(int)
        boxes[n["id"]] = (x, y, r, b)
        pad = max(2, round(4 * scale))
        active[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad] = 0
    if np.mean(active) > 0.12:
        return []
    hist = np.bincount(h[active], minlength=180)
    hist = sum(np.roll(hist, j) for j in range(-6, 7))
    output = {}
    for _ in range(5):
        peak = np.argmax(hist)
        if hist[peak] < 90 * scale:
            break
        hist[(peak + np.arange(-14, 15)) % 180] = 0
        mask = (active & (abs((h - peak + 90) % 180 - 90) < 18)).astype(np.uint8)
        size = 2 * round(5 * scale) + 1
        filled = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)
        )
        skeleton = strokes.skeleton(filled, {}, pad=0)
        for pin, arms in skeleton.items():
            if len(arms) != 1:
                continue
            arm = arms[0]
            if (
                pin >= arm[-1]
                or len(arm) < 130 * scale
                or len(skeleton.get(arm[-1], ())) != 1
            ):
                continue
            pts = cv2.approxPolyDP(
                np.array(arm, dtype=np.float32), max(2, 2.5 * scale), False
            ).reshape(-1, 2)
            if not 2 <= len(pts) <= 24:
                continue
            a = endpoint(pts[0], pts[1], boxes, scale)
            b = endpoint(pts[-1], pts[-2], boxes, scale)
            if not a or not b or a[0] == b[0]:
                continue
            if any(
                np.linalg.norm(p - x[1]) > 11 * scale
                for p, x in ((pts[0], a), (pts[-1], b))
            ):
                continue
            ink = np.concatenate(
                [arrows.coverage(mask * 255, p, q) for p, q in zip(pts, pts[1:])]
            )
            if ink.mean() < 0.92:
                continue
            pts[0], pts[-1] = a[1], b[1]
            p = dict(a=a[0], b=b[0], path=((pts + 0.5) / image.size).tolist())
            if ridge(image, p):
                output.setdefault(frozenset((a[0], b[0])), p)
    return list(output.values())
