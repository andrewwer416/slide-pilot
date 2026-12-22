"""Measure changes to the actual slide pixels when native strokes are suppressed."""

import threading
from math import dist

import cv2
import numpy as np


def contribution(pdf, page, rgb, strokes=None):
    """Render a temporary copy. Never persist edits to source data."""
    import pypdfium2 as p
    import pypdfium2.raw as raw

    if not hasattr(raw, "FPDFPageObj_SetIsActive"):
        return None
    if strokes is not None and not strokes:
        return None
    with (
        vars(p).setdefault("_slide_pilot_render_lock", threading.Lock()),
        p.PdfDocument(pdf) as doc,
    ):
        pg = doc[page - 1]
        changed = False
        for i, obj in enumerate(pg.get_objects(max_depth=1)):
            if (strokes is None and obj.type == raw.FPDF_PAGEOBJ_TEXT) or (
                strokes is not None
                and i in strokes
                and obj.type == raw.FPDF_PAGEOBJ_PATH
            ):
                changed = True
                if not raw.FPDFPageObj_SetIsActive(obj, False):
                    return None
        if not changed:
            return None
        bm = pg.render(scale=max(rgb.shape[:2]) / max(pg.get_size()))
        try:
            result = np.asarray(bm.to_pil().convert("RGB"))
            if rgb.shape != result.shape:
                return None
            magnitude = np.maximum.reduce(cv2.split(cv2.absdiff(rgb, result)))
            return cv2.dilate(magnitude, np.ones((5, 5), np.uint8))
        finally:
            bm.close()


def visibility(lines, mask):
    """Find the longest interior section with no visible contribution."""
    if mask is None:
        return None, 0
    from .vectors import _sample

    worst = 0
    active = seen = 0
    for line in lines:
        pts = _sample(line)
        x, y = np.floor(pts).astype(np.int32).T
        on = mask[y.clip(0, mask.shape[0] - 1), x.clip(0, mask.shape[1] - 1)] >= 5
        ix = np.where(on)[0]
        active += len(on)
        seen += len(ix)
        if len(ix) > 1:
            gap = np.max(np.diff(ix)) - 1
            worst = max(worst, float(gap) * line.length() / (len(pts) - 1))
    return round(seen / max(1, active), 3), round(worst, 1)


def overlap(first, second):
    for seg1 in first:
        for p, q in zip(seg1, seg1[1:]):
            if dist(p, q) < 22:
                continue
            u = np.subtract(q, p)
            u = u / dist(p, q)
            for seg2 in second:
                for a, b in zip(seg2, seg2[1:]):
                    if dist(a, b) < 22:
                        continue
                    m = (u[1], -u[0])
                    if abs(m[0] * (a[0] - p[0]) + m[1] * (a[1] - p[1])) > 1.4:
                        continue
                    if abs(m[0] * (b[0] - p[0]) + m[1] * (b[1] - p[1])) > 1.4:
                        continue
                    v, w = sorted([np.dot(u, np.subtract(t, p)) for t in (a, b)])
                    if min(w, dist(p, q)) - max(v, 0) > 22:
                        return True
    return False
