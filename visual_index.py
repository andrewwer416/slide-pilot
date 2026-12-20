"""Build slide-local evidence once at import. No model server or WebUI dependencies."""

import json
from functools import lru_cache

import models


@lru_cache(maxsize=1)
def reviewers():
    """Load local OCR only on the packaging host."""
    try:
        from layout_review.review import review as layout
        from transfer_review.cautious import review as endpoints
    except (ImportError, OSError) as exc:
        print(
            f"Visual indexing unavailable ({type(exc).__name__}). Rebuild the packaging image for layout and caption recovery."
        )
        return None
    return layout, endpoints


def require_visual_index(*, building=False):
    """Check all local engines before producing an upgraded library."""
    try:
        if not reviewers():
            raise RuntimeError("missing review modules")
        from layout_review.captions import verifier
        from photo_review.review import engine

        engine()
        api = verifier()
        if api is None:
            raise RuntimeError("missing English OCR data or Tesseract bindings")
        api.End()
    except Exception as exc:
        message = (
            f"Visual indexing unavailable ({type(exc).__name__}). "
            "Build the new image with sh pilot.sh build or select an upgraded image with SLIDE_PILOT_IMAGE."
        )
        if building:
            raise RuntimeError(message) from exc
        print(message + " Keeping available extraction only.")
        return False
    if building:
        print("Visual indexing enabled with local layout, endpoint and OCR checks.")
    return True


def checked_graph(row, graph):
    """Preserve empty inspections so live tracing cannot revive disproved paths."""
    if any(graph[k] != row[k] for k in ("revision", "page")):
        raise ValueError("Cross-page layout")
    if graph.get("raster_review") and any(p.get("proposed") for p in graph["paths"]):
        raise ValueError("Proposed paths are for inspection only")
    ids = {p[side] for p in graph["paths"] for side in ("a", "b")}
    nodes = [n for n in graph["nodes"] if n["id"] in ids]
    if len(nodes) != len(ids) or {n["id"] for n in nodes} != ids:
        raise ValueError("Missing or duplicate endpoint")
    return dict(graph, nodes=nodes)


def verified_review(row, data):
    """Accept only the two evidence fields from a matching review."""
    result = {}
    if not isinstance(data, dict) or data.keys() - {"connections", "endpoint_review"}:
        raise ValueError("Unexpected review keys")
    if "connections" in data:
        graph = checked_graph(row, data["connections"])
        if graph.get("raster_review") != "layout-v2":
            raise ValueError("Unknown layout review")
        result["connections"] = graph
    if "endpoint_review" in data:
        extra = checked_graph(row, data["endpoint_review"])
        if extra["source"] != row["source"] or extra["version"] != 1:
            raise ValueError("Wrong source for endpoint evidence")
        if extra["paths"]:
            result["endpoint_review"] = extra
    return result


def review_page(page, pdf, source, cache_dir, write_json, *, coverage=None):
    """Distinguish visible paths from possible continuations and caption alternatives."""
    if page.get("native_content_only"):
        return {}
    row = {key: page[key] for key in ("revision", "page", "slide")}
    row["source"] = source
    row["ocr_boxes"] = [v for v in page["boxes"] if len(v[0]) <= 80][:256]
    if page.get("connections"):
        row["connections"] = page["connections"]
    key = models.digest(["visual-index-v2", row])
    cache = cache_dir / "visual" / (key + ".json")
    if cache.exists():
        try:
            stored = json.loads(cache.read_bytes())
            if stored["key"] == key and stored["checksum"] == models.digest(
                stored["evidence"]
            ):
                evidence = verified_review(row, stored["evidence"])
                if coverage is not None:
                    coverage["reviewed"] += 1
                return evidence
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass  # Invalid or incomplete cache. Measure this page again.
    methods = reviewers()
    if not methods:
        return {}
    evidence = {}
    complete = True
    for stage, measure in zip(("layout", "endpoints"), methods):
        try:
            log = measure(row, pdf)
            if not log:
                continue
            if stage == "layout":
                graph = verified_review(row, {"connections": log["final"]})[
                    "connections"
                ]
                row["connections"] = evidence["connections"] = graph
            else:
                # Inferred routes are leads for inspection, never attachment facts.
                evidence.update(
                    verified_review(row, {"endpoint_review": log["endpoint_review"]})
                )
        except Exception as exc:
            # An unavailable OCR engine must not block source search. Retry the
            # missing measurement on the next import rather than caching a miss.
            print(
                f"Slide {page['slide']} {stage} review failed ({type(exc).__name__}). Kept available evidence."
            )
            complete = False
    if complete:
        write_json(
            cache,
            {"key": key, "evidence": evidence, "checksum": models.digest(evidence)},
        )
        if coverage is not None:
            coverage["reviewed"] += 1
    return evidence
