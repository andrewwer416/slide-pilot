"""Check whether tentative endpoints terminate on a slanted overlay."""

from collections import defaultdict

import numpy as np

from endpoint_review.pages import areas
from endpoint_review.review import pair
from ownership_review.continuation import sample_arm
from ownership_review.notes import backed
from photo_review.__main__ import main
from slide_core import render_pdf

from .review import READERS
from .review import review as trace

PROPOSALS = frozenset(m for m, _ in READERS)


def backing(image, quad):
    """Compare both edges of the word with the outside of its backing.

    OCR quadrilaterals may include the padding or stop at the cap height.
    Probe several depths within the same oriented rectangle on both sides.
    """
    if backed(image, quad):
        return True
    top = quad[1] - quad[0]
    side = quad[3] - quad[0]
    rows = np.array([-0.78, -0.45, -0.03, 0.08, 0.19, 0.81, 0.92, 1.03, 1.45, 1.78])
    samples = (
        quad[0]
        + np.linspace(0.09, 0.91, 47)[:, None] * top
        + rows[:, None, None] * side
    )
    x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
    if min(x.min(), y.min()) < 0 or x.max() >= image.width or y.max() >= image.height:
        return False
    rgb = np.asarray(image)[y, x].astype(float)
    for upper in (2, 3, 4):
        band = rgb[[upper, -upper - 1]]
        fill = np.median(band, axis=(0, 1))
        if (abs(band - fill).max(2) < 16).mean(1).min() < 0.50:
            continue
        outer = abs(rgb[[0, 1, -2, -1]] - fill).max(2)
        if min((outer[:2] > 20).mean(1).max(), (outer[2:] > 20).mean(1).max()) > 0.70:
            return True
        # Low-contrast highlights on a gradient can differ by only a few levels.
        # Require the same color shift on both edges and a stable background.
        outer_color = np.median(rgb[[0, -1]], axis=1)
        shift = fill - outer_color
        if (
            np.linalg.norm(shift, axis=1).min() > 14
            and shift[0] @ shift[1] > 180
            and abs(shift[0] - shift[1]).max() < 11
            and (abs(band - fill).max(2) < 13).mean() > 0.6
        ):
            return True
    return False


def join(image, paths, note, quad):
    """Require two co-linear and similarly colored outer arms across a slip.

    Preserve ambiguity for contacts centered on the same word. A highlighted
    subject may legitimately have an incoming and an outgoing link.
    """
    scale = max(image.size) / 1000
    arms = []
    for p in paths:
        endpoint = p["b"] if p["a"] == note else p["a"]
        points = np.array(p["path"] if p["a"] == note else p["path"][::-1]) * image.size
        arm = sample_arm(np.asarray(image), points, scale)
        if not arm:
            return
        arms.append((endpoint, points, *arm))
    (a, x, u, first), (b, y, v, second) = arms
    if a == b or len(x) + len(y) > 48 or u @ v > -0.99:
        return
    gap = y[0] - x[0]
    distance = np.linalg.norm(gap)
    if not 6 * scale <= distance <= 94 * scale or np.max(abs(first - second)) > 30:
        return
    if min(gap @ v, -gap @ u) < 0.98 * distance:
        return
    direction = gap / distance
    if max(abs(gap @ [-k[1], k[0]]) for k in (u, v)) > max(4, 5 * scale):
        return
    center = quad.mean(0)
    offset = abs((center - x[0]) @ [-direction[1], direction[0]])
    height = np.linalg.norm(quad[3] - quad[0])
    # A long crossing through the text baseline or a crossing well away
    # from the center is more specific than a pair aimed at a central hub.
    if offset < max(3 * scale, 0.26 * height) and distance < 2.2 * height:
        return
    t = (center - x[0]) @ direction
    if not 0 < t < distance:
        return
    return dict(
        a=a,
        b=b,
        path=(np.vstack([x[::-1], y]) / image.size).tolist(),
        proposed=True,
        method="inferred between aligned strokes at note",
    )


def screen(image, nodes, paths, known):
    contacts = defaultdict(list)
    for idx, p in enumerate(paths):
        if p.get("proposed"):
            for key in pair(p):
                contacts[key].append(idx)
    protected = {pair(p) for p in known + paths}
    locked = {i for p in known for i in pair(p)}
    notes = {}
    for n in nodes:
        k = n["id"]
        if (
            k in locked
            or k not in contacts
            or not n.get("bare")
            or not n.get("quad")
            or n.get("label")
        ):
            continue
        quad = np.asarray(n["quad"]) * image.size
        dx, dy = abs(quad[1] - quad[0])
        if dx > 0 and 0.05 * dx < dy < 0.5 * dx and backing(image, quad):
            notes[k] = quad
    removed = set()
    added = []
    for k, quad in notes.items():
        ids = contacts[k]
        group = [paths[i] for i in ids]
        if (
            len(ids) == 2
            and all(p["method"] not in PROPOSALS for p in group)
            and not any((pair(p) - {k}) & notes.keys() for p in group)
        ):
            through = join(image, group, k, quad)
            if through and pair(through) not in protected:
                removed.update(ids)
                added.append(through)
                protected.add(pair(through))
                continue
        removed.update(i for i in ids if paths[i]["method"] in PROPOSALS)
    return [p for j, p in enumerate(paths) if j not in removed] + added


def adjust(report, row, pdf):
    extra = (report or {}).get("endpoint_review")
    if not extra:
        return report
    if not any(
        n.get("bare") and n.get("quad") and not n.get("label") for n in extra["nodes"]
    ):
        return report
    edge, _ = areas(pdf, row["page"])
    with render_pdf(pdf, row["page"], edge or 1600) as im:
        paths = screen(im, extra["nodes"], extra["paths"], report["baseline"]["paths"])
    if not paths:
        return None
    ids = {k for p in paths for k in pair(p)}
    return dict(
        report,
        endpoint_review=dict(
            extra, paths=paths, nodes=[n for n in extra["nodes"] if n["id"] in ids]
        ),
    )


def review(row, pdf):
    return adjust(trace(row, pdf), row, pdf)


if __name__ == "__main__":
    main(
        measure=review,
        title="Local stroke tracing with endpoint checks",
        description=__doc__,
    )
