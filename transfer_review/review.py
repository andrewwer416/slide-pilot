"""Preserve measured routes and collect independent second looks at missing links."""

import numpy as np

from endpoint_review.pages import areas, contained
from endpoint_review.review import pair, samples
from local_review import guarded, readback
from local_review import review as previous
from ownership_review import continuation
from ownership_review import review as prior
from slide_core import connection_graph, render_pdf
from stroke_review import glyphs, walk
from stroke_review.verify import same_ink

from . import curves, interruptions, loose, margins, styles, text, vector

ALL = frozenset({"dashes", "vectors", "curves", "bridges", "captions", "reread"})


def unique(image, nodes, boxes, obstacles, occupied, proposals):
    """Withhold duplicate or competing landings and paths already explained by the index."""
    links = {pair(p) for p in occupied}
    index = {n["id"]: n for n in nodes}
    margin = max(3, max(image.size) * 0.005)
    history = [samples(p, image.size) for p in occupied]
    pins = [np.asarray([p["path"][0], p["path"][-1]]) * image.size for p in occupied]
    pool = []
    for name, items in proposals:
        for p in items:
            ids = pair(p)
            if (
                len(ids) != 2
                or ids in links
                or not ids <= index.keys()
                or not ids.isdisjoint(obstacles)
            ):
                continue
            if any(
                not index[k].get("preferred") or index[k].get("nested_in") for k in ids
            ):
                continue
            xy = np.asarray(p["path"])
            if not 2 <= len(xy) <= 48 or not ((xy >= 0) & (xy <= 1)).all():
                continue
            if not contained(p, index, boxes):
                continue
            trace = samples(p, image.size)
            if any(same_ink(trace, x, margin) for x in history):
                continue
            tips = xy[[0, -1]] * image.size
            if any(
                np.linalg.norm(tips[:, None, :] - t, axis=-1).min() < 1.2 * margin
                for t in pins
            ):
                continue
            pool.append(
                (
                    ids,
                    tips,
                    trace,
                    dict(
                        a=p["a"], b=p["b"], path=xy.tolist(), method=name, proposed=True
                    ),
                )
            )
    accepted = []
    for ids, tips, trace, item in pool:
        if ids in links:
            continue
        if any(
            other != ids
            and (
                np.linalg.norm(tips[:, None, :] - other_tips, axis=-1).min()
                < 1.2 * margin
                or same_ink(trace, other_trace, margin)
            )
            for other, other_tips, other_trace, _ in pool
        ):
            continue
        links.add(ids)
        accepted.append(item)
    return accepted


def revisit(image, nodes, obstacles, boxes, known, evidence, pdf, page, passes=ALL):
    """Use previously observed subject geometry, then check each new route at source scale."""
    current = evidence.get("paths", [])
    existing = evidence.get("nodes", [])
    if "bridges" in passes:
        current = interruptions.revise(
            image,
            existing,
            current,
            known,
            protected=styles.protect(image, existing, current, known),
        )
    proposed = []
    if 2 <= len(nodes) <= 96 and min(image.size) >= 64 and not walk._axis(nodes):
        if "captions" in passes:
            more = margins.find(image, nodes, obstacles)
            if more != nodes:
                added = {n["id"] for n, m in zip(more, nodes) if n != m}
                nodes = more
                options = previous.possible(
                    image, nodes, obstacles, boxes, previous.groups(image, nodes)
                )
                for ids, paths in options.items():
                    if added & ids:
                        proposed.append((paths[0]["method"], [paths[0]]))
        if "vectors" in passes:
            nodes, routes = vector.scan(image, nodes, pdf, page)
            proposed.append(("visible vector outline", routes))
        if "dashes" in passes:
            proposed.append(("reciprocal dash runs", loose.find(image, nodes)))
        if "curves" in passes:
            proposed.append(("reciprocal curve fragments", curves.find(image, nodes)))
    accepted = unique(
        image,
        nodes,
        boxes,
        obstacles,
        known + [p for p in current if p.get("proposed")],
        proposed,
    )
    paths = (current + accepted)[:48]
    ids = {k for p in paths for k in pair(p)}
    by_id = {n["id"]: n for n in existing if n["id"] in ids}
    fresh = glyphs.refine(image, [n for n in nodes if n["id"] in ids - by_id.keys()])
    for n in fresh:
        by_id[n["id"]] = readback.read(image, n)
    if set(by_id) != ids:
        raise ValueError("Route missing its endpoint")
    selected = list(by_id.values())
    if "reread" in passes:
        selected = [text.resolve(image, n) for n in selected]
    return dict(nodes=selected, paths=paths)


def first_pass(image, raw, obstacles, boxes, graph, extra):
    """Reproduce the earlier reader while retaining all unselected OCR regions."""
    nodes = previous.prepare(image, raw, obstacles)
    options = previous.possible(
        image, nodes, obstacles, boxes, previous.groups(image, nodes)
    )
    base = graph["paths"] + [p for p in extra.get("paths", []) if p["proposed"]]
    result = previous.compete(image, nodes, base, options)
    paths = [p for p in extra.get("paths", []) if not p["proposed"]] + [
        p for p in result if p.get("proposed")
    ]
    paths = paths[:48]
    needed = {k for p in paths for k in pair(p)}
    old = {n["id"]: n for n in extra.get("nodes", []) if n["id"] in needed}
    fresh = glyphs.refine(image, [n for n in nodes if n["id"] in needed - old.keys()])
    selected = [readback.read(image, n) for n in list(old.values()) + fresh]
    filtered = guarded.screen(image, selected, paths, graph["paths"])
    used = {k for p in filtered for k in pair(p)}
    return nodes, dict(paths=filtered, nodes=[n for n in selected if n["id"] in used])


def review(row, pdf, *, passes=ALL):
    captured = {}

    def trace(image, nodes, obstacles, known, contrast, boxes, *, prior=()):
        captured.update(raw=nodes, obstacles=obstacles, boxes=boxes)
        return previous.original_recovery(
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
    if not captured:
        return (
            guarded.adjust(report, row, pdf)
            if (report or {}).get("endpoint_review")
            else None
        )
    graph = connection_graph(row) or dict(
        nodes=[], paths=[], page=row["page"], revision=row["revision"]
    )
    edge, _ = areas(pdf, row["page"])
    with render_pdf(pdf, row["page"], edge or 1600) as image:
        nodes, evidence = first_pass(
            image,
            graph=graph,
            extra=(report or {}).get("endpoint_review", {}),
            **captured,
        )
        updated = revisit(
            image,
            nodes,
            captured["obstacles"],
            captured["boxes"],
            graph["paths"],
            evidence,
            pdf,
            row["page"],
            passes,
        )
    if not updated["paths"]:
        return None
    updated.update(
        source=row["source"], revision=row["revision"], page=row["page"], version=1
    )
    return dict(baseline=graph, final=graph, endpoint_review=updated)
