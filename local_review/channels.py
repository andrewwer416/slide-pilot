"""Trace ridges in overlapping hue bands seeded from the ends of a stroke."""

import cv2
import numpy as np

from layout_review import arrows, strokes
from stroke_review.dashes import endpoint


def layers(image, boxes, scale):
    rgb = np.asarray(image)
    raw = cv2.absdiff(rgb, cv2.medianBlur(rgb, 11)).max(2)
    cut = raw.copy()
    pad = max(3, round(4 * scale))
    for x, y, r, b in boxes.values():
        cut[max(y - pad, 0) : b + pad, max(x - pad, 0) : r + pad] = 0
    v, u = np.nonzero(cut >= 18)
    if len(u) > 0.12 * raw.size or len(u) < 60:
        return
    pix = rgb[v, u]
    hue = cv2.cvtColor(pix[:, None], cv2.COLOR_RGB2HSV)[:, 0, 0].astype(int)
    saturation = np.ptp(pix, axis=1)
    yield (cut > 28).astype(np.uint8), raw, -1
    for k in range(0, 180, 15):
        mask = (abs((hue - k + 90) % 180 - 90) <= 12) & (saturation >= 14)
        if mask.sum() < 55 * scale or mask.sum() > 0.034 * raw.size:
            continue
        field = np.zeros_like(raw)
        field[v[mask], u[mask]] = 1
        yield field, raw, k


def runs(mask):
    change = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return change[::2], change[1::2] - change[::2]


def routes(field, boxes, scale):
    # Search each colored component independently. Close only to find
    # possible routes. All gaps are remeasured in the untouched image.
    for width in [max(2, round(3 * scale)), max(5, round(7 * scale))]:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2)
        filled = cv2.morphologyEx(field, cv2.MORPH_CLOSE, kernel)
        graph = strokes.skeleton(filled, {}, pad=0)
        for node, links in graph.items():
            if len(links) != 1:
                continue
            chain = links[0]
            if (
                len(chain) < 60 * scale
                or node >= chain[-1]
                or len(graph.get(chain[-1], ())) != 1
            ):
                continue
            # Verify that both ends reach each other along the same pixels.
            opposite = graph[chain[-1]][0]
            if opposite[-1] != node or len(opposite) != len(chain):
                continue
            pts = cv2.approxPolyDP(
                np.array(chain, np.float32), max(1.5, 1.5 * scale), False
            ).reshape(-1, 2)
            if not 2 <= len(pts) <= 40:
                continue
            ids = []
            for half in (pts, pts[::-1]):
                tip = endpoint(half[0], half[1], boxes, scale)
                if not tip:
                    possible = []
                    for name, (x, y, r, b) in boxes.items():
                        pin = np.clip(half[0], [x, y], [r, b])
                        if np.linalg.norm(half[0] - pin) < max(6, 6 * scale):
                            possible.append((name, pin))
                    if len(possible) == 1:
                        tip = possible[0]
                if not tip or np.linalg.norm(half[0] - tip[1]) > max(7, 10 * scale):
                    break
                half[0] = tip[1]
                ids.append(tip[0])
            if len(set(ids)) == 2:
                yield ids[0], ids[1], pts


def find(image, nodes):
    if not 2 <= len(nodes) <= 96:
        return []
    scale = max(image.size) / 1000
    boxes = {
        n["id"]: tuple(round(x * y) for x, y in zip(n["box"], image.size * 2))
        for n in nodes
        if not n.get("nested_in")
    }
    out = {}
    for field, raw, hue in layers(image, boxes, scale):
        ink = field * 255
        for a, b, pts in routes(field, boxes, scale):
            key = frozenset((a, b))
            if key in out:
                continue
            color = np.concatenate(
                [arrows.coverage(ink, p, q) for p, q in zip(pts, pts[1:])]
            )
            margin = max(6, round(8 * scale))
            if len(color) < 3 * margin or color[margin:-margin].mean() < 0.47:
                continue
            if not all(
                c[margin : 3 * margin].mean() > 0.30 for c in (color, color[::-1])
            ):
                continue
            trace = np.concatenate(
                [arrows.coverage(raw, p, q) for p, q in zip(pts, pts[1:])]
            )
            if not all(c[1 : margin + 1].mean() > 0.55 for c in (trace, trace[::-1])):
                continue
            gaps = runs(~trace[margin:-margin])[1]
            clean = (
                max(gaps, default=0) <= max(1, round(2 * scale)) and trace.mean() > 0.92
            )
            if not clean and not arrows.valid(trace[margin:-margin], scale):
                continue
            if clean and color[margin:-margin].mean() < 0.76:
                continue
            out[key] = dict(
                a=a, b=b, path=((pts + 0.5) / image.size).tolist(), dashed=not clean
            )
    return list(out.values())
