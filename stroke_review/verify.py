"""Check independent line fits against the source grid before proposing a link."""

import numpy as np

from connector_evidence import _crosses_text, _interrupted_photo_line
from endpoint_review.pages import contained
from endpoint_review.review import pair, samples

from .cross_section import reasons
from .structure import contrast_grid, suspect


def profiles(rgb, points, step):
    """Contrast with both banks of the line at each pixel along its length.

    A transition between filled areas is a sharp edge, but a line should
    stand out from the pixels on *both* sides. Avoid searching along the
    tangent so an unsupported gap cannot borrow evidence from its ends.
    """
    h, w = rgb.shape[:2]
    band = np.arange(-2, 3)
    flank = max(4, round(5 * step))
    offsets = np.r_[-flank, band, flank]
    for start, end in zip(points, points[1:]):
        dx, dy = end - start
        span = np.hypot(dx, dy)
        if span < 1:
            continue
        along = np.linspace(start, end, round(span) + 1)
        normal = np.array([-dy, dx]) / span
        xy = np.rint(along[:, None, :] + offsets[:, None] * normal).astype(int)
        x, y = xy.transpose(2, 0, 1)
        strip = rgb[y.clip(0, h - 1), x.clip(0, w - 1)].astype(np.int16)
        left = strip[:, :1]
        right = strip[:, -1:]
        mid = strip[:, 1:-1]
        diff = np.minimum(abs(mid - left), abs(mid - right)).max(axis=(1, 2))
        yield diff, abs(left - right).max(axis=(1, 2))


def ridge(image, path):
    """Check for an isolated thin stroke, including the fitted corners."""
    points = np.asarray(path["path"]) * image.size - 0.5
    scale = max(image.size) / 1000
    results = []
    for ink, background in profiles(np.asarray(image), points, scale):
        seen = (ink >= 12) & (ink >= 0.65 * background)
        if len(seen) > 24 and seen[5:-5].mean() < 0.62:
            return False
        results.append(seen)
    if not results:
        return False
    mask = np.concatenate(results)
    if len(mask) < 32:
        return False
    inside = mask[6:-6]
    runs = np.flatnonzero(np.diff(np.r_[False, ~inside, False]))
    return inside.mean() >= 0.80 and max(runs[1::2] - runs[::2], default=0) <= max(
        8, scale * 9
    )


def same_ink(a, b, margin):
    """Reject a second interpretation of the same physical line.

    Crossings only share a point. Multiple legitimate links can also share
    a subject, so compare the interiors of the routes in pixel space.
    """
    distance = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return max(np.mean(distance.min(axis=i) < margin) for i in (0, 1)) > 0.66


def select(
    image,
    nodes,
    obstacles,
    known,
    contrast,
    boxes,
    groups,
    *,
    structural=suspect,
    issues=reasons,
):
    indexed = {n["id"]: n for n in nodes}
    taken = {pair(p) for p in known}
    traces = [samples(p, image.size) for p in known]
    margin = max(3, max(image.size) * 0.005)
    accepted = []
    raw = None
    for method, paths in groups:
        for path in paths:
            ids = pair(path)
            if len(ids) != 2 or ids in taken or not ids.isdisjoint(obstacles):
                continue
            if not ids <= indexed.keys() or any(
                indexed[k].get("nested_in") for k in ids
            ):
                continue
            if not all(indexed[k].get("preferred") for k in ids):
                continue
            if not any(
                indexed[k].get("readings") or indexed[k].get("native_visible")
                for k in ids
            ):
                continue
            points = np.asarray(path["path"], dtype=float)
            if not 2 <= len(points) <= 48 or not np.all((points >= 0) & (points <= 1)):
                continue
            if not contained(path, indexed, boxes) or _crosses_text(
                contrast, path, indexed
            ):
                continue
            if method == "line fit" and (
                not ridge(image, path) or _interrupted_photo_line(image, path)
            ):
                continue
            if raw is None:
                raw = contrast_grid(image)
            if structural(raw, path, indexed) or issues(
                image, dict(path, method=method)
            ):
                continue
            trace = samples(path, image.size)
            if any(same_ink(trace, t, margin) for t in traces):
                continue
            if traces:
                # Two occupied contacts cannot justify a new pairing at a crossing.
                pins = np.concatenate([t[[0, -1]] for t in traces])
                if all(
                    np.linalg.norm(pins - p, axis=1).min() < margin
                    for p in trace[[0, -1]]
                ):
                    continue
            traces.append(trace)
            taken.add(ids)
            accepted.append(
                dict(
                    a=path["a"],
                    b=path["b"],
                    method=method,
                    proposed=True,
                    path=points.tolist(),
                )
            )
            if len(accepted) == 48:
                return accepted
    return accepted


def screen(image, nodes, prior):
    """Apply the same structural checks to the legacy optional proposals."""
    if not prior:
        return []
    raw = contrast_grid(image)
    indexed = {n["id"]: n for n in nodes}
    return [p for p in prior if not suspect(raw, p, indexed) and not reasons(image, p)]
