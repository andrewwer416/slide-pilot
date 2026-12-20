"""Inspect alternative endpoint boundaries and verify disputed crossings."""

from functools import partial

from stroke_review import review as strokes
from stroke_review.structure import contrast_grid
from stroke_review.verify import select

from . import captions, document, elbows, notes, panels, photos, proof


def prepare(image, nodes, obstacles):
    nodes = panels.refine(image, nodes, obstacles)
    return photos.refine(image, captions.refine(image, nodes), obstacles)


def recover(
    image, nodes, obstacles, known, contrast, boxes, *, prior=(), pdf=None, page=1
):
    groups = strokes.candidates(image, nodes)
    # Respect the same density, identifier and numeric-axis limits for
    # optional alternatives as for the earlier pixel walks.
    if not groups:
        return []
    raw = contrast_grid(image)
    indexed = {n["id"]: n for n in nodes}
    old = [
        p
        for p in prior
        if not proof.suspect(raw, p, indexed) and not proof.reasons(image, p)
    ]
    groups.append(("dash sequence", elbows.find(image, nodes)))
    groups.append(("card hue", panels.find(image, nodes)))
    native = document.find(image, nodes, pdf, page)
    if native:
        groups.append(("visible document stroke", native))
    extra = select(
        image,
        nodes,
        obstacles,
        known + old,
        contrast,
        boxes,
        groups,
        structural=proof.suspect,
        issues=proof.reasons,
    )
    return notes.retrace(
        image, nodes, obstacles, known, contrast, boxes, old + extra, proof
    )[:48]


def review(row, pdf):
    return strokes.review(
        row,
        pdf,
        prepare=prepare,
        tracer=partial(recover, pdf=pdf, page=row.get("page")),
    )
