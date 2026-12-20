"""Limit new traces to visible diagram areas on flattened and mixed pages."""

import threading

import pypdfium2 as pdfium
import pypdfium2.raw as raw

from connector_evidence import _cropped_bounds, raster_page_size


def areas(pdf, number):
    """Use object bounds only. All readings and traces come from the rendered page."""
    lock = vars(pdfium).setdefault("_slide_pilot_render_lock", threading.Lock())
    with lock, pdfium.PdfDocument(pdf) as document:
        page = document[number - 1]
        grid = raster_page_size(page)
        if grid:
            if max(grid) < 512:
                return None, []
            return min(2000, max(grid)), [(0, 0, 1, 1)]
        if page.get_rotation():
            return None, []
        left, bottom, right, top = page.get_bbox()
        w, h = right - left, top - bottom
        if min(w, h) <= 0 or max(w, h) > 16 * min(w, h):
            return None, []
        boxes = []
        edges = []
        for i, obj in enumerate(page.get_objects(max_depth=1)):
            if i >= 3000:
                break
            if obj.type != raw.FPDF_PAGEOBJ_IMAGE:
                continue
            bounds = _cropped_bounds(raw, obj)
            if not bounds:
                continue
            x, y, r, b = bounds
            a, c = max(0, (x - left) / w), min(1, (r - left) / w)
            t, s = max(0, (top - b) / h), min(1, (top - y) / h)
            if min(c - a, s - t) >= 0.20 and (c - a) * (s - t) >= 0.15:
                boxes.append((a, t, c, s))
                # Match the rendering scale to the image's displayed pixel density.
                # Object bounds before clipping describe the full pixel grid.
                px = (getattr(obj, "get_px_size", None) or obj.get_size)()
                lft, lo, rt, hi = (getattr(obj, "get_bounds", None) or obj.get_pos)()
                if rt > lft and hi > lo and min(px) > 0:
                    density = max(px[0] / (rt - lft), px[1] / (hi - lo))
                    edges.append(round(max(w, h) * density))
        edge = min(2000, max(512, max(edges, default=2000)))
        return (edge, boxes) if boxes else (None, [])


def contained(path, nodes, boxes):
    """Require the whole route, both subjects and any reading strips in one image."""
    points = list(path["path"])
    for side in ("a", "b"):
        node = nodes[path[side]]
        for key in ("box", "strip"):
            if key in node:
                points.extend((node[key][:2], node[key][2:]))
        points.extend(node.get("quad", []))
    return any(
        all(x <= a <= r and y <= b <= s for a, b in points) for x, y, r, s in boxes
    )
