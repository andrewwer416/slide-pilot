"""Attach local traces to revision-bound visual evidence. Keep indexed paths fixed."""

import numpy as np

from endpoint_review.pages import areas, contained
from endpoint_review.review import pair, samples
from ownership_review import continuation
from ownership_review import review as prior
from ownership_review.review import recover as original_recovery
from slide_core import connection_graph, render_pdf
from stroke_review import glyphs, walk
from stroke_review.verify import same_ink

from . import (
    channels,
    enclosures,
    geometry,
    grid,
    occlusion,
    ports,
    readback,
    ridge,
    verification,
)

READERS = (
    ("opposite ridge walks", ridge.find),
    ("opposite edge fits", ports.find),
    ("inferred under tilted note", occlusion.find),
    ("color centerline", channels.find),
)


def prepare(image, nodes, obstacles):
    return geometry.refine(image, enclosures.refine(image, nodes), obstacles)


def groups(image, nodes):
    if (
        not 2 <= len(nodes) <= 96
        or min(image.size) < 64
        or max(image.size) > 2000
        or len({n["id"] for n in nodes}) != len(nodes)
        or walk._axis(nodes)
    ):
        return []
    return [(title, fn(image, nodes)) for title, fn in READERS]


def possible(image, nodes, obstacles, boxes, options):
    by_id = {n["id"]: n for n in nodes}
    found = {}
    rgb = np.asarray(image)
    scale = max(image.size) / 1000
    for title, paths in options:
        for p in paths:
            keys = pair(p)
            if (
                len(keys) != 2
                or not keys <= by_id.keys()
                or not keys.isdisjoint(obstacles)
            ):
                continue
            ns = [by_id[k] for k in keys]
            if any(not n.get("preferred") or n.get("nested_in") for n in ns):
                continue
            if not any(n.get("readings") or n.get("native_visible") for n in ns):
                continue
            xy = np.asarray(p["path"])
            if (
                not 2 <= len(xy) <= 48
                or not ((xy >= 0) & (xy <= 1)).all()
                or not contained(p, by_id, boxes)
            ):
                continue
            if title == "color centerline" and (
                any(n.get("bare") for n in ns) or len(xy) < 5
            ):
                continue
            points = xy * image.size
            if verification.blocked(
                points,
                scale,
                (
                    n
                    for n in nodes
                    if n["id"] not in keys
                    and (n.get("preferred") or n["id"] in obstacles)
                ),
                image.size,
            ):
                continue
            if title == "color centerline" and not verification.gradual(points):
                continue
            if title != "inferred under tilted note":
                if not verification.bent(points, scale) or verification.disk(
                    rgb, points, scale
                ):
                    continue
            item = dict(
                a=p["a"], b=p["b"], method=title, proposed=True, path=xy.tolist()
            )
            if title != "inferred under tilted note" and verification.broken(
                image, item, points, scale
            ):
                continue
            found.setdefault(keys, []).append(item)
    return found


def compete(image, nodes, base, choices):
    by_id = {n["id"]: n for n in nodes}
    drop = grid.veto(image, base)
    keep = [p for i, p in enumerate(base) if i not in drop]
    distinct = {pair(p) for p in base}
    scale = max(image.size) / 1000

    def pins(x, y):
        return any(
            k == j and np.linalg.norm((np.array(p) - q) * image.size) < 8 * scale
            for k, p in ((x["a"], x["path"][0]), (x["b"], x["path"][-1]))
            for j, q in ((y["a"], y["path"][0]), (y["b"], y["path"][-1]))
        )

    def length(p):
        return np.linalg.norm(
            np.diff(np.asarray(p["path"]) * image.size, axis=0), axis=1
        ).sum()

    def bare(p):
        return any(by_id.get(k, {}).get("bare") for k in pair(p))

    for ids, items in sorted(
        choices.items(), key=lambda kv: (-len(kv[1]), -length(kv[1][0]))
    ):
        if ids in distinct:
            continue
        candidate = items[0]
        if any(
            pins(candidate, other[0])
            for key, other in choices.items()
            if key != ids and key not in distinct and not bare(other[0])
        ):
            continue
        trace = samples(candidate, image.size)
        clashes = [
            p
            for p in keep
            if pins(candidate, p)
            or same_ink(trace, samples(p, image.size), max(3, scale * 5))
        ]
        if clashes:
            if len(clashes) > 1 and not (
                len(clashes) == 2
                and all(p["method"] == "dash sequence" for p in clashes)
                and verification.regular_dashes(image, candidate)
            ):
                continue
            if bare(candidate) or not all(
                p.get("proposed")
                and bare(p)
                and pins(p, candidate)
                and same_ink(trace, samples(p, image.size), max(3, scale * 5))
                and length(p) + 10 * scale < length(candidate)
                for p in clashes
            ):
                continue
            keep = [p for p in keep if p not in clashes]
        distinct.add(ids)
        keep.append(candidate)
    return keep


def review(row, pdf):
    cache = {}

    def trace(image, nodes, obstacles, known, contrast, boxes, *, prior=()):
        cache.update(nodes=nodes, obstacles=obstacles, boxes=boxes)
        return original_recovery(
            image,
            nodes,
            obstacles,
            known,
            contrast,
            boxes,
            prior=prior,
            pdf=pdf,
            page=row["page"],
        )

    report = prior.strokes.review(row, pdf, prepare=prior.prepare, tracer=trace)
    report = continuation.adjust(report, row, pdf)
    if not cache:
        return report
    graph = connection_graph(row) or dict(
        nodes=[], paths=[], page=row["page"], revision=row["revision"]
    )
    extra = (report or {}).get("endpoint_review", {})
    base = graph["paths"] + [p for p in extra.get("paths", []) if p["proposed"]]
    edge, _ = areas(pdf, row["page"])
    with render_pdf(pdf, row["page"], edge or 1600) as image:
        nodes = prepare(image, cache["nodes"], cache["obstacles"])
        choices = possible(
            image, nodes, cache["obstacles"], cache["boxes"], groups(image, nodes)
        )
        final = compete(image, nodes, base, choices)
        if final == base and not extra:
            return report
        paths = [p for p in extra.get("paths", []) if not p["proposed"]] + [
            p for p in final if p.get("proposed")
        ]
        if not paths:
            return None
        paths = paths[:48]
        ids = {k for p in paths for k in pair(p)}
        existing = {n["id"]: n for n in extra.get("nodes", []) if n["id"] in ids}
        fresh = glyphs.refine(
            image, [n for n in nodes if n["id"] in ids - existing.keys()]
        )
        selected = [readback.read(image, n) for n in list(existing.values()) + fresh]
        assert len(ids) == len(selected)
        evidence = dict(
            source=row["source"],
            revision=row["revision"],
            page=row["page"],
            version=1,
            nodes=selected,
            paths=paths,
        )
    return dict(baseline=graph, final=graph, endpoint_review=evidence)
