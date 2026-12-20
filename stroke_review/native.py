"""Scope inspection to editable linework, including lines leaving a pasted picture."""

from math import dist

from connector_evidence import (
    _glyph_evidence,
    _node_regions,
    _page_marks,
    _split_shapes,
)
from layout_review.regions import extend


def geometry(pdf, page, boxes):
    """Require a substantial native stroke to relax the single-image boundary."""
    if boxes == [(0, 0, 1, 1)]:
        return None
    try:
        w, h, strokes, _, shapes, labels, icons, grid = _page_marks(pdf, page)
    except (ValueError, RuntimeError, AttributeError, IndexError):
        return None
    if grid or min(w, h) < 64 or len(strokes) > 320 or len(shapes) > 160:
        return None
    cells, dividers = _split_shapes(shapes, strokes)
    for i, (_, pts) in enumerate(strokes):
        if i in dividers or sum(dist(a, b) for a, b in zip(pts, pts[1:])) < 40:
            continue
        if not boxes:
            return w, h, cells, labels, icons
        for x, t, r, b in boxes:
            inside = [x <= u / w <= r and t <= v / h <= b for u, v in pts]
            if any(inside) and not all(inside):
                return w, h, cells, labels, icons
    return None


def seeds(image, marks, known):
    """Use editable panel extents. Require visible glyphs before reading a card."""
    w, h, cells, labels, icons = marks
    panels = []
    for box, _, _ in _node_regions(cells, labels, icons):
        if box not in cells and box not in icons:
            continue
        x, y, r, b = box
        if 0 <= x < r <= w and 0 <= y < b <= h and min(r - x, b - y) > 10:
            panels.append([x / w, y / h, r / w, b / h])
    nodes = extend(known, panels)
    for n in nodes[len(known) :]:
        x, t, r, b = box = tuple(v * d for v, d in zip(n["box"], (w, h, w, h)))
        if not any(
            max(abs(a - z) for a, z in zip(other, box)) < 0.1 for other in cells
        ):
            continue
        texts = [
            (coords, text)
            for coords, text in labels
            if x <= coords[0] < coords[2] <= r and t <= coords[1] < coords[3] <= b
        ]
        if 1 <= len(texts) <= 4 and all(
            _glyph_evidence(image, tuple(2.4 * k for k in coords), text)
            for coords, text in texts
        ):
            n["native_visible"] = True
            n["label"] = " / ".join(text for _, text in texts)[:120]
    return nodes
