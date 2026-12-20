"""Offer independently traced pixel paths to the existing visual inspection tools."""

from functools import partial

import cv2

from endpoint_review.pages import areas
from endpoint_review.review import supplement
from slide_core import connection_graph, render_pdf

from . import dashes, glyphs, segments, walk
from .boundary import trim_check
from .native import geometry, seeds
from .verify import screen, select

READERS = (
    ("pixel walk", walk.find),
    ("dash sequence", dashes.find),
    ("line fit", segments.find),
)


def candidates(image, nodes, methods=None):
    if not 2 <= len(nodes) <= 96 or min(image.size) < 64 or max(image.size) > 2000:
        return []
    if len({n["id"] for n in nodes}) != len(nodes) or walk._axis(nodes):
        return []
    nodes = [trim_check(image, n) for n in nodes]
    return [
        (name, find(image, nodes))
        for name, find in READERS
        if methods is None or name in methods
    ]


def recover(image, nodes, obstacles, known, contrast, boxes, *, methods=None, prior=()):
    old = screen(image, nodes, prior)
    new = select(
        image,
        nodes,
        obstacles,
        known + old,
        contrast,
        boxes,
        candidates(image, nodes, methods),
    )
    return (old + new)[:48]


def review(row, pdf, *, methods=None, prepare=None, tracer=None):
    """Keep each proposed route separate from the indexed measurements."""
    if row.get("native_content_only"):
        return None
    graph = connection_graph(row) or dict(
        nodes=[], paths=[], page=row["page"], revision=row["revision"]
    )
    vector = any(p.get("method") == "PDF" for p in graph["paths"])
    edge, boxes = areas(pdf, row["page"])
    marks = geometry(pdf, row["page"], [] if vector else boxes)
    if not boxes and marks is None:
        return None
    cv2.setNumThreads(1)
    with render_pdf(pdf, row["page"], edge or 1600) as image:
        if min(image.size) < 64:
            return None
        work = graph
        if marks:
            work = dict(graph, nodes=seeds(image, marks, graph["nodes"]))
            boxes = [(0, 0, 1, 1)]
        evidence = supplement(
            image,
            row,
            work,
            boxes,
            recover=tracer or partial(recover, methods=methods),
            prepare=prepare,
        )
        if not evidence:
            return None
        paths = evidence["paths"]
        if vector:
            paths = [p for p in paths if p["proposed"]]
        if not paths:
            return None
        ids = {p[k] for p in paths for k in ("a", "b")}
        nodes = glyphs.refine(image, [n for n in evidence["nodes"] if n["id"] in ids])
        if vector:
            original = {n["id"]: n["label"] for n in graph["nodes"] if n.get("label")}
            nodes = [
                dict(n, preferred=original.get(n["id"], n["preferred"])) for n in nodes
            ]
        evidence.update(paths=paths, nodes=nodes)
    return dict(baseline=graph, final=graph, endpoint_review=evidence)
