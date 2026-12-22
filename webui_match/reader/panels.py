"""Precise landing surfaces for direct connections.

An edge of a diagram node can be a terminal for several other subjects.
Reconstruct the panel outline in page coordinates and check that the
outline or its fill is visible before accepting it as a potential boundary.
"""

import ctypes as ct
import threading
from math import dist

import cv2
import numpy as np

from . import vectors, visibility
from .labels import area, box_dist, center, cover


def drawn(pdf, page, rgb):
    if not pdf:
        return []
    import pypdfium2 as p
    import pypdfium2.raw as raw

    candidates = []
    with (
        vars(p).setdefault("_slide_pilot_render_lock", threading.Lock()),
        p.PdfDocument(pdf) as d,
    ):
        pg = d[page - 1]
        w, h = pg.get_size()
        if pg.get_rotation() or max(map(abs, pg.get_bbox()[:2])) > 0.01:
            return []
        s = max(rgb.shape[:2]) / max(w, h)
        for idx, obj in enumerate(pg.get_objects(max_depth=1)):
            if idx > 12000 or len(candidates) > 650:
                return []
            if obj.type != raw.FPDF_PAGEOBJ_PATH:
                continue
            n = raw.FPDFPath_CountSegments(obj)
            if not 4 <= n <= 180:
                continue
            a, b, c, z = obj.get_bounds()
            if min(c - a, z - b) * s < 23 or (c - a) * (z - b) > 0.18 * w * h:
                continue
            fill, stroke = ct.c_int(), ct.c_int()
            if not raw.FPDFPath_GetDrawMode(obj, fill, stroke) or not (
                fill.value or stroke.value
            ):
                continue
            mat = obj.get_matrix()
            data = [vectors._coordinates(obj, k, mat, h, s) for k in range(n)]
            if not all(data) or not data[-1][-1] and dist(data[0][0], data[-1][0]) > 2:
                continue
            pts = vectors._curves(data)
            if len(pts) < 3:
                continue
            contour = (
                cv2.approxPolyDP(np.array(pts, np.float32), 0.85, True)
                .round()
                .astype(np.int32)
            )
            x, y, u, v = cv2.boundingRect(contour)
            a = cv2.contourArea(contour)
            if x < -2 or y < -2 or x + u > rgb.shape[1] + 2 or y + v > rgb.shape[0] + 2:
                continue
            if (
                a < 1600
                or min(u, v) < 23
                or a < 0.37 * u * v
                or u * v > rgb.shape[0] * rgb.shape[1] * 0.18
            ):
                continue
            b = [x, y, x + u - 1, y + v - 1]
            candidates.append((idx, b, contour, round(a), bool(fill.value)))
    if not candidates:
        return []
    delta = visibility.contribution(pdf, page, rgb, {idx for idx, *_ in candidates})
    if delta is None:
        return []
    out = []
    for idx, b, contour, square, solid in candidates:
        if any(
            area(cover(b, v["box"])) > 0.96 * max(area(b), area(v["box"])) for v in out
        ):
            continue
        wire = vectors.Stroke(contour.reshape(-1, 2).tolist(), (0, 0, 0), 1, idx)
        wire.pts.append(wire.pts[0])
        fraction, _ = visibility.visibility([wire], delta)
        if fraction is None or fraction < 0.55:
            continue
        out.append(
            dict(
                box=b,
                outline=contour.reshape(-1, 2).tolist(),
                square=square,
                panel=True,
            )
        )
    return out[:160]


def contains_subject(panel, lines):
    b = panel["box"]
    shape = np.array(panel["outline"], np.float32)
    return any(
        box_dist(b, center(label_entry["box"])) <= 3
        and cv2.pointPolygonTest(shape, center(label_entry["box"]), True) >= -3
        for label_entry in lines
    )


class Boundaries:
    def __init__(self, panels):
        self.shapes = [(o["box"], np.array(o["outline"], np.float32)) for o in panels]

    def __call__(self, point, radius=3.5):
        return any(
            box_dist(b, point) <= radius
            and cv2.pointPolygonTest(poly, point, True) >= -radius
            for b, poly in self.shapes
        )


def pictograms(paths, rgb, lines):
    """Look for repeated line-art objects with captions under the drawing.

    A drawing may itself be made of open paths. Group the local artwork by
    ink color and connectivity. A connector must then stop at the outside
    of the whole illustration.
    """
    from collections import defaultdict

    groups = defaultdict(list)
    for p in paths:
        if (p.get("contribution") or 0) < 0.68:
            continue
        for edge, color in zip(p["edges"], p.get("colors", ())):
            groups[tuple(color)].append(edge)
    for color, edges in sorted(groups.items(), key=lambda q: -len(q[1]))[:10]:
        if len(edges) < 8:
            continue
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.polylines(mask, [np.asarray(v, np.int32) for v in edges], False, 1, 13)
        total, idx, stats, centers = cv2.connectedComponentsWithStats(mask)
        shapes = []
        for x, y, w, h, a in stats[1:].tolist():
            if w < 65 or w > 480 or h < 45 or h > 325:
                continue
            if a < w * h * 0.18 or a > w * h * 0.87:
                continue
            options = []
            for j, t in enumerate(lines):
                u, v = center(t["box"])
                if (
                    abs(u - x - w / 2) > max(18, 0.17 * w)
                    or v - y - h < -2
                    or v - y - h > 64
                ):
                    continue
                options.append(j)
            if len(options) != 1:
                continue
            shapes.append(
                dict(
                    box=[x, y, x + w, y + h],
                    square=w * h,
                    photo=True,
                    id=options[0],
                    outline=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                    drawing=True,
                )
            )
        if len(shapes) >= 3 and len({v["id"] for v in shapes}) == len(shapes):
            return shapes
    return []
