"""Build a revision-bound supplement without changing the measured graph."""

import math

import cv2
import numpy as np

from connector_evidence import (
    _crosses_text,
    _interrupted_photo_line,
    _local_strokes,
    _photo_panels,
)
from layout_review import regions
from slide_core import connection_graph, render_pdf

from .contacts import axis_ticks, complete_panels, repeatable
from .labels import locate, preferred
from .pages import areas, contained


def samples(path, size):
    """Orient consistently, then sample equal distances along the whole polyline."""
    points = np.asarray(path["path"], dtype=float) * size
    if path["a"] > path["b"]:
        points = points[::-1]
    distance = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    at = np.linspace(0, distance[-1], 64)
    return np.column_stack([np.interp(at, distance, xy) for xy in points.T])


def pair(path):
    return frozenset((path["a"], path["b"]))


def plausible_stroke(contrast):
    """Skip OCR on unindexed pages without even one elongated, sparse mark."""
    mask = (np.asarray(contrast) >= 22).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for x, y, w, h, area in stats[1:]:
        if max(w, h) >= 0.035 * max(mask.shape) and area <= 12 * max(w, h):
            return True
    return False


def proposed(image, nodes, obstacles, known, contrast, boxes):
    """Two distinct contrast operators must recover the same path and landings."""
    indexed = {n["id"]: n for n in nodes}
    if not 2 <= len(nodes) <= 160 or len(indexed) != len(nodes):
        return []
    edge = max(image.size)
    taken = {pair(p) for p in known}

    pins = [np.asarray([p["path"][0], p["path"][-1]]) * image.size for p in known]
    possible = []
    for ids, path, confirmation in repeatable(image, nodes, contrast):
        if ids in taken or not ids.isdisjoint(obstacles):
            continue
        if not contained(path, indexed, boxes):
            continue
        if not any(indexed[k].get("readings") for k in ids):
            continue
        if not all(
            not indexed[k].get("bare") or indexed[k].get("readings") for k in ids
        ):
            continue
        first = samples(path, image.size)
        other = samples(confirmation, image.size)
        if math.dist(first[0], first[-1]) < 0.035 * edge:
            continue
        if np.linalg.norm(first - other, axis=1).max() > max(3, 0.004 * edge):
            continue
        if any(
            # arrows.trial checks ticks and junctions before projecting onto
            # the box. A second tick test there mistakes the border for a cap.
            _crosses_text(contrast, p, indexed) or _interrupted_photo_line(image, p)
            for p in (path, confirmation)
        ):
            continue
        # If different endpoint assignments explain the same pins, keep the
        # original graph only. One subject may still have several distinct pins.
        if any(
            min(
                max(math.dist(first[i], q[j]) for i, j in ((0, a), (-1, b)))
                for a, b in ((0, -1), (-1, 0))
            )
            < max(4, edge * 0.008)
            for q in pins
        ):
            continue
        taken.add(ids)
        possible.append(
            dict(
                a=path["a"],
                b=path["b"],
                path=path["path"],
                method="two contrast views",
                proposed=True,
            )
        )
    return possible[:48]


def supplement(image, row, graph, boxes, *, recover=None, prepare=None):
    with _local_strokes(image) as contrast:
        if recover is None and not graph["paths"] and not plausible_stroke(contrast):
            return None
        frames = regions.panels(image)
        isolated = regions.isolated(image, frames)
        panels = regions.extend(graph["nodes"], _photo_panels(image))
        panels = complete_panels(image, regions.extend(panels, isolated))
        if len(panels) > 96:
            return None
        # Contiguous cells must block ink, but cannot become fresh endpoints.
        all_boxes = regions.extend(panels, [f for f in frames if f not in isolated])
        obstacles = {n["id"] for n in all_boxes[len(panels) :]}
        nodes = locate(image, all_boxes)
        for n in nodes:
            n["preferred"] = preferred(n)
        if prepare is not None:
            nodes = prepare(image, nodes, obstacles)
        obstacles.update(axis_ticks(nodes))
        extra = proposed(image, nodes, obstacles, graph["paths"], contrast, boxes)
        if recover is not None:
            extra = recover(
                image, nodes, obstacles, graph["paths"], contrast, boxes, prior=extra
            )

    by_id = {n["id"]: n for n in nodes}
    existing = [
        dict(a=p["a"], b=p["b"], path=p["path"], method=p["method"], proposed=False)
        for p in graph["paths"]
        if pair(p) <= by_id.keys()
        and contained(p, by_id, boxes)
        and any(by_id[k].get("readings") for k in pair(p))
    ]
    paths = existing + extra
    if not paths:
        return None
    used = {p[k] for p in paths for k in ("a", "b")}
    return dict(
        version=1,
        source=row["source"],
        page=row["page"],
        revision=row["revision"],
        nodes=[n for n in nodes if n["id"] in used],
        paths=paths,
    )


def review(row, pdf):
    if row.get("native_content_only"):
        return None
    graph = connection_graph(row) or dict(
        nodes=[], paths=[], page=row["page"], revision=row["revision"]
    )
    if any(p.get("method") == "PDF" for p in graph["paths"]):
        return None
    edge, boxes = areas(pdf, row["page"])
    if not boxes:
        return None
    cv2.setNumThreads(1)
    with render_pdf(pdf, row["page"], edge) as image:
        evidence = supplement(image, row, graph, boxes)
    if not evidence:
        return None
    # The usual audit still describes the same primary measurements.
    return dict(baseline=graph, final=graph, endpoint_review=evidence)
