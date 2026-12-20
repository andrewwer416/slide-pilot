"""Measure each page in isolation. Only the benchmark caller knows the key."""

from functools import lru_cache

from PIL import Image

from connector_evidence import (
    _photo_panels,
    measure_connectors,
    page_grid,
    photo_routes,
)
from slide_core import connection_graph, render_pdf

from . import captions, scales
from .unrule import unrule


@lru_cache(maxsize=1)
def engine():
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    cv2.setNumThreads(1)
    return RapidOCR(
        intra_op_num_threads=3,
        inter_op_num_threads=1,
        det_limit_side_len=736,
        use_cls=False,
    )


def read_captions(image):
    """The rule-suppressed copy is for lettering only. Trace untouched pixels."""
    model = engine()
    return [
        captions.readings(model, image, 1800),
        captions.readings(model, image, 1000),
        captions.readings(model, unrule(image), 1400),
    ]


def review(row, pdf):
    """Return baseline and candidate measurements without modifying input data."""
    if row.get("native_content_only"):
        return None
    grid = page_grid(pdf, row["page"])
    if not grid or not 512 <= max(grid) <= 2000:
        return None
    graph = connection_graph(row)
    if graph and any(p["method"] == "PDF" for p in graph["paths"]):
        return None
    with render_pdf(pdf, row["page"], max(grid)) as image:
        if (
            max(image.resize((64, 64), Image.Resampling.NEAREST).getcolors(4096))[0]
            >= 2458
            or not 2 <= len(_photo_panels(image)) <= 32
        ):
            return None
        if graph:
            nodes, paths = graph["nodes"], graph["paths"]
        else:
            # Match the default High overview when there is no packaged geometry.
            with render_pdf(pdf, row["page"], 4800) as overview:
                nodes, paths = measure_connectors(overview, row, pdf)
        nodes, paths = photo_routes(image, nodes, paths, row)

        def record(nodes, paths):
            return dict(
                nodes=nodes, paths=paths, page=row["page"], revision=row["revision"]
            )

        stages = {"baseline": record(nodes, paths)}
        nodes, paths = scales.refine(image, nodes, paths, row)
        stages["paths"] = record(nodes, paths)
        if paths:
            observations = read_captions(image)
            nodes = captions.refine(image, nodes, observations)
        stages["final"] = record(nodes, paths)
        return stages
