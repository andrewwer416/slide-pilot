"""Combine the earlier measurements with independent region and stroke checks."""

import cv2
from PIL import Image

from connector_evidence import (
    _photo_panels,
    measure_connectors,
    page_grid,
    photo_routes,
)
from photo_review import captions as earlier_captions
from photo_review import scales
from photo_review.review import read_captions
from slide_core import connection_graph, render_pdf

from . import arrows, boundary, captions, regions, strokes, verify


def record(row, nodes, paths):
    return dict(nodes=nodes, paths=paths, page=row["page"], revision=row["revision"])


def inspect(row, image, nodes, paths, photos, frames, previous_eligible, adjacent=()):
    """One-page inference. A diagram may have several independent pins per node."""
    before = record(row, nodes, paths)
    readings = None
    if previous_eligible:
        nodes, paths = scales.refine(image, nodes, paths, row)
        if paths:
            readings = read_captions(image)
            nodes = earlier_captions.refine(image, nodes, readings)
    previous = record(row, nodes, paths)
    nodes = strokes.expand(image, regions.extend(nodes, photos))
    # A single frame amongst many pictures can be a masking patch or note
    # over a connector. Seek independent evidence of a repeated shape layout.
    positioned = regions.extend(nodes, frames)
    if len(photos) < 2 or len(positioned) - len(nodes) >= 2:
        nodes = positioned
    nodes = boundary.augment(image, nodes)
    paths = boundary.external(nodes, paths)
    initial = paths
    # Touching cells can explain a straight rule between two subjects.
    # Mask their full extent, but do not propose them as new endpoints.
    masked = regions.extend(nodes, adjacent)
    obstacles = {n["id"] for n in masked[len(nodes) :]}
    nodes, paths = strokes.refine(image, masked, paths, discover=False)
    nodes, paths = arrows.refine(image, nodes, paths)
    if obstacles:
        paths = [
            p for p in paths if p["a"] not in obstacles and p["b"] not in obstacles
        ]
        nodes = [n for n in nodes if n["id"] not in obstacles]
    paths = verify.prune(nodes, paths, initial)
    traced = record(row, nodes, paths)
    changes = []
    if paths:
        if readings is None:
            readings = read_captions(image)
            nodes = earlier_captions.refine(image, nodes, readings)
        nodes = captions.refine(image, nodes, paths, readings, changes)
        nodes = regions.inside(image, nodes, readings, changes, before["nodes"])
    return dict(
        baseline=before,
        previous=previous,
        paths=traced,
        final=dict(record(row, nodes, paths), raster_review="layout-v2"),
        changes=changes,
    )


def review(row, pdf):
    if row.get("native_content_only"):
        return None
    graph = connection_graph(row)
    if graph and any(p.get("method") == "PDF" for p in graph["paths"]):
        return None
    grid = page_grid(pdf, row["page"])
    if not grid or max(grid) < 512 or min(grid) < 64:
        return None
    edge = min(max(grid), 2000)
    cv2.setNumThreads(1)
    with render_pdf(pdf, row["page"], edge) as image:
        photos = _photo_panels(image)
        contours = regions.panels(image)
        frames = regions.isolated(image, contours)
        adjacent = [box for box in contours if box not in frames]
        previous_eligible = (
            max(grid) <= 2000
            and 2 <= len(photos) <= 32
            and max(image.resize((64, 64), Image.Resampling.NEAREST).getcolors(4096))[0]
            < 2458
        )
        if len(photos) + len(frames) < 2 or max(len(photos), len(frames)) > 48:
            return None
        if graph:
            nodes, paths = graph["nodes"], graph["paths"]
        else:
            with render_pdf(pdf, row["page"], 4800) as overview:
                nodes, paths = measure_connectors(overview, row, pdf)
            if any(p.get("method") == "PDF" for p in paths):
                return None
        nodes, paths = photo_routes(image, nodes, paths, row)
        return inspect(
            row, image, nodes, paths, photos, frames, previous_eligible, adjacent
        )
