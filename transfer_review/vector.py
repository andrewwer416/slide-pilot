"""Land visible editable strokes on the actual contour of a labeled PDF object."""

import ctypes
import math
import threading

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw

from connector_evidence import (
    _extend_tip,
    _join_strokes,
    _overlapping_pieces,
    _page_marks,
    _split_shapes,
    _visible_stroke,
)


def _outline(obj, bounds, scale):
    """Sample a single closed path. A second move could introduce a hole."""
    size = raw.FPDFPath_CountSegments(obj)
    if not 4 <= size <= 96:
        return
    last = raw.FPDFPath_GetPathSegment(obj, size - 1)
    if not raw.FPDFPathSegment_GetClose(last):
        return
    left, _, _, top = bounds
    matrix = obj.get_matrix()
    points = []
    controls = []
    for j in range(size):
        segment = raw.FPDFPath_GetPathSegment(obj, j)
        kind = raw.FPDFPathSegment_GetType(segment)
        x, y = ctypes.c_float(), ctypes.c_float()
        if not raw.FPDFPathSegment_GetPoint(segment, x, y):
            return
        x, y = matrix.on_point(x.value, y.value)
        p = np.array([x - left, top - y]) * scale
        if kind == raw.FPDF_SEGMENT_BEZIERTO and points:
            controls.append(p)
            if len(controls) == 3:
                a, b, c = controls
                t = np.linspace(0, 1, 13)[1:, None]
                points.extend(
                    (1 - t) ** 3 * points[-1]
                    + 3 * t * (1 - t) ** 2 * a
                    + 3 * t * t * (1 - t) * b
                    + t**3 * c
                )
                controls = []
        elif not controls and kind == (
            raw.FPDF_SEGMENT_LINETO if j else raw.FPDF_SEGMENT_MOVETO
        ):
            points.append(p)
        else:
            return
    if controls or len(points) < 4:
        return
    contour = np.asarray(points, np.float32)
    if not np.isfinite(contour).all():
        return
    contour = cv2.approxPolyDP(contour, 0.15, True).reshape(-1, 2)
    if len(contour) < 4 or not cv2.isContourConvex(contour):
        return
    return contour


def _frames(pdf, page, size):
    """Bounded extraction in the same page coordinates as _page_marks."""
    frames = []
    lock = vars(pdfium).setdefault("_slide_pilot_render_lock", threading.Lock())
    with lock, pdfium.PdfDocument(pdf) as doc:
        pg = doc[page - 1]
        if pg.get_rotation():
            return []
        bounds = pg.get_bbox()
        scale = 1000 / max(pg.get_size())
        for i, obj in enumerate(pg.get_objects(max_depth=1)):
            if i >= 3000 or len(frames) > 160:
                return []
            if obj.type != raw.FPDF_PAGEOBJ_PATH:
                continue
            fill, stroke = ctypes.c_int(), ctypes.c_int()
            if not raw.FPDFPath_GetDrawMode(obj, fill, stroke) or not stroke.value:
                continue
            color = [ctypes.c_uint() for _ in range(4)]
            if not raw.FPDFPageObj_GetStrokeColor(obj, *color) or color[-1].value < 100:
                continue
            shape = _outline(obj, bounds, scale)
            if shape is None:
                continue
            lo, hi = shape.min(0), shape.max(0)
            span = hi - lo
            if min(span) < 15 or max(span) > 360 or min(lo) < 0 or np.any(hi > size):
                continue
            if cv2.contourArea(shape) < 0.40 * np.prod(span):
                continue
            frames.append(shape)
    return frames


def _visible(shape, image, size):
    """Check the rendered outline at regular arclength, including curved sides."""
    ring = np.vstack([shape, shape[0]]) * image.size / size
    arc = np.r_[0, np.linalg.norm(np.diff(ring, axis=0), axis=1).cumsum()]
    mids = (np.arange(100) + 0.5) * arc[-1] / 100
    pts = np.stack([np.interp(mids, arc, v) for v in ring.T], axis=1)
    delta = np.roll(pts, 1, axis=0) - np.roll(pts, -1, axis=0)
    norm = (
        delta[:, ::-1] * [-1, 1] / np.maximum(1, np.linalg.norm(delta, axis=1)[:, None])
    )
    offsets = np.arange(-4, 5) * max(1, max(image.size) / 1200)
    x, y = (
        (pts[:, None] + norm[:, None] * offsets[:, None]).astype(int).transpose(2, 0, 1)
    )
    rgb = np.asarray(image)[
        y.clip(0, image.height - 1), x.clip(0, image.width - 1)
    ].astype(np.int16)
    return (np.ptp(rgb, axis=1).max(1) > 24).mean() > 0.82


def _bind(image, nodes, frames, size):
    """Uniquely associate actual OCR or measured subjects with visible shapes."""
    boxes = np.array([n["box"] for n in nodes]) * np.tile(size, 2)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    occupied = {}
    candidates = []
    for shape in frames:
        lo, hi = shape.min(0), shape.max(0)
        inside = np.flatnonzero(((centers > lo) & (centers < hi)).all(1))
        if len(inside) != 1:
            continue
        i = int(inside[0])
        n = nodes[i]
        if (
            n.get("nested_in")
            or not n.get("preferred")
            or not (n.get("readings") or n.get("native_visible") or n.get("label"))
        ):
            continue
        if n.get("bare"):
            if np.max(abs((centers[i] - (lo + hi) * 0.5) / (hi - lo))) > 0.2:
                continue
            if np.any(boxes[i, :2] < lo - 2) or np.any(boxes[i, 2:] > hi + 2):
                continue
        elif abs(boxes[i] - np.r_[lo, hi]).max() > 6:
            continue
        if not _visible(shape, image, size):
            continue
        occupied[i] = occupied.get(i, 0) + 1
        candidates.append((i, shape))
    return [(i, shape) for i, shape in candidates if occupied[i] == 1]


def _terminal(point, adjacent, frames):
    """Require a unique approach from outside. A bounding box corner is insufficient."""
    p = np.asarray(point)
    direction = np.asarray(adjacent) - p
    if np.linalg.norm(direction) < 1:
        return
    outside = p + direction * 5 / np.linalg.norm(direction)
    matches = []
    for i, shape in frames:
        depth = cv2.pointPolygonTest(shape, tuple(p), True)
        if abs(depth) > 2:
            continue
        if cv2.pointPolygonTest(shape, tuple(outside), True) > min(-2, depth - 1):
            continue
        matches.append(i)
    return matches[0] if len(matches) == 1 else None


def _clear(line, frames, other_tips):
    """Disallow T junctions and proposals that pass through a framed subject."""
    delta = np.diff(line, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 0.1) or lengths.sum() > 3500:
        return False
    if len(other_tips):
        tips = np.asarray(other_tips)
        inside = tips[
            (np.linalg.norm(tips - line[0], axis=1) > 3)
            & (np.linalg.norm(tips - line[-1], axis=1) > 3)
        ]
        diff = inside[:, None] - line[:-1]
        progress = ((diff * delta).sum(2) / lengths**2).clip(0, 1)
        if np.any(np.linalg.norm(diff - progress[:, :, None] * delta, axis=2) < 1.2):
            return False
    arc = np.r_[0, lengths.cumsum()]
    samples = np.arange(4, arc[-1] - 2, 4)
    points = np.stack([np.interp(samples, arc, col) for col in line.T], axis=1)
    for _, shape in frames:
        inside = ((points > shape.min(0) + 2) & (points < shape.max(0) - 2)).all(1)
        if any(cv2.pointPolygonTest(shape, tuple(p), True) > 2 for p in points[inside]):
            return False
    return True


def scan(image, nodes, pdf, page):
    """Return revised evidence boxes plus independent candidate lines, retaining IDs."""
    if pdf is None or image.mode != "RGB" or not 2 <= len(nodes) <= 96:
        return nodes, []
    try:
        w, h, strokes, tips, shapes, _, _, grid = _page_marks(pdf, page)
        if grid or not strokes or len(strokes) > 320 or len(shapes) > 160:
            return nodes, []
        size = np.array([w, h])
        frames = _bind(image, nodes, _frames(pdf, page, size), size)
    except (ValueError, RuntimeError, AttributeError, IndexError):
        return nodes, []
    if len(frames) < 2:
        return nodes, []
    _, dividers = _split_shapes(shapes, strokes)
    pieces = _overlapping_pieces(
        [s for i, s in enumerate(strokes) if i not in dividers]
    )
    used = set()
    links = []
    lines = list(_join_strokes(pieces))
    tips_by_line = [(pts[0], pts[-1]) for _, pts in lines]
    for index, (color, line) in enumerate(lines):
        if len(line) > 48 or math.dist(line[0], line[-1]) < 35:
            continue
        bounds = list(line)
        for j, k in ((0, 1), (-1, -2)):
            bounds[j] = _extend_tip(line[j], line[k], color[:3], tips) or line[j]
        a = _terminal(bounds[0], bounds[1], frames)
        b = _terminal(bounds[-1], bounds[-2], frames)
        if a is None or b is None or a == b:
            continue
        path = np.array(bounds) / size
        if not ((path >= 0) & (path <= 1)).all():
            continue
        other_tips = [
            p for k, ends in enumerate(tips_by_line) if k != index for p in ends
        ]
        if not _clear(np.asarray(bounds), frames, other_tips):
            continue
        if not _visible_stroke(image, path, color):
            continue
        if any(
            bounds[j] != line[j]
            and not _visible_stroke(image, [path[j], np.array(line[j]) / size], color)
            for j in (0, -1)
        ):
            continue
        links.append(dict(a=nodes[a]["id"], b=nodes[b]["id"], path=path.tolist()))
        used.update((a, b))
    revised = list(nodes)
    for i, shape in frames:
        if i in used and nodes[i].get("bare"):
            box = np.r_[shape.min(0) / size, shape.max(0) / size].tolist()
            revised[i] = dict(nodes[i], box=box, context=box, bare=False)
    return revised, links


def find(image, nodes, pdf, page):
    return scan(image, nodes, pdf, page)[1]
