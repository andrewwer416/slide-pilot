"""Screen local matches before combining them with the existing graph."""

import cv2
import numpy as np


def bent(points, scale):
    chord = points[-1] - points[0]
    norm = np.linalg.norm(chord)
    if norm < 35 * scale:
        return False
    deviation = abs((points - points[0]) @ np.array([-chord[1], chord[0]])) / norm
    return deviation.max() > 7 * scale


def gradual(points):
    delta = np.diff(points, axis=0)
    u = delta / np.maximum(1, np.linalg.norm(delta, axis=1))[:, None]
    turns = (u[1:] * u[:-1]).sum(1)
    return len(turns) >= 3 and turns.min() > 0.65 and np.median(turns) > 0.9


def disk(rgb, points, scale):
    """Check for filled junctions in the vicinity of intermediate turns."""
    r = round(21 * scale)
    h, w = rgb.shape[:2]
    for x, y in np.rint(points[1:-1]).astype(int):
        patch = rgb[
            max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)
        ]
        fill = np.median(patch, axis=(0, 1))
        mask = (abs(patch - fill).max(2) > 46).astype("uint8")
        depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        v, u = np.nonzero(depth > max(3.5, 4 * scale))
        if len(u) and np.any(
            (u - min(x, r)) ** 2 + (v - min(y, r)) ** 2 < (13 * scale) ** 2
        ):
            return True
    return False


def blocked(points, scale, others, size):
    """A path entering a third framed object can imply two different links."""
    vertices = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    at = np.arange(0, vertices[-1], max(1, scale * 2))
    trace = np.stack([np.interp(at, vertices, p) for p in points.T], axis=1)
    for n in others:
        if n.get("bare") or n.get("nested_in"):
            continue
        box = np.asarray(n["box"]) * (size * 2)
        width = box[2:] - box[:2]
        if width.max() > 300 * scale or width.min() < 10 * scale:
            continue
        inside = (
            (trace > box[:2] + width * 0.12) & (trace < box[2:] - width * 0.12)
        ).all(axis=1)
        if inside.sum() >= 6:
            return True
    return False


def handoff(points, scale):
    """Two parallel lines with one short unsupported jump are easy to splice."""
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-5):
        return True
    directions = delta / lengths[:, None]
    for k in range(1, len(delta) - 1):
        if min(lengths[k - 1], lengths[k + 1]) < 30 * scale or lengths[k] > 13 * scale:
            continue
        u, v = directions[k - 1], directions[k + 1]
        if u @ v > 0.993 and abs(delta[k] @ [-u[1], u[0]]) > 3.5 * scale:
            return True
    return False


def broken(image, path, points, scale):
    """Check each arm, including for transverse spurs far from its corners."""
    from ownership_review.proof import reasons
    from stroke_review.cross_section import runs
    from stroke_review.verify import profiles

    if handoff(points, scale):
        return True
    if "disk" in reasons(image, path):
        return True
    rgb = np.asarray(image)
    for k, (a, b) in enumerate(zip(points, points[1:])):
        span = np.linalg.norm(a - b)
        if span < max(2, 28 * scale):
            continue
        part = dict(path, path=path["path"][k : k + 2])
        issues = reasons(image, part)
        if "disk" in issues or ("branch" in issues and span >= max(100, 100 * scale)):
            return True
        if "gap" in issues:
            diff, bg = next(profiles(rgb, np.array([a, b]) - 0.5, scale))
            cut = max(14, np.median(diff) * 0.36)
            start, w = runs(diff < cut)
            interior = (start > 7) & (start + w < len(diff) - 7) & (w >= 2)
            gaps = w[interior]
            if (
                len(gaps)
                and max(gaps) >= max(4, 4 * scale)
                and (len(gaps) < 3 or max(gaps) > np.median(gaps) * 2.2)
            ):
                return True
        if span >= 60 * scale:
            # Contrast at a crossing may change briefly. Look for a sustained
            # change of hue between two strongly colored sections.
            u = (b - a) / span
            xy = (
                np.linspace(a, b, round(span))[:, None]
                + np.arange(-2, 3)[:, None] * [-u[1], u[0]]
            ).astype(int)
            x, y = xy.transpose(2, 0, 1)
            strip = rgb[
                y.clip(0, rgb.shape[0] - 1), x.clip(0, rgb.shape[1] - 1)
            ].astype(float)
            chroma = strip - strip.mean(2, keepdims=True)
            ink = chroma[np.arange(len(x)), np.ptp(chroma, axis=2).argmax(1)]
            m = max(6, round(12 * scale))
            bins = np.median(ink[: len(ink) // m * m].reshape(-1, m, 3), axis=1)
            if len(bins) >= 4:
                before, after = bins[:-2], bins[2:]
                if np.any(
                    ((before * after).sum(1) < -1000)
                    & (np.linalg.norm(before, axis=1) > 30)
                    & (np.linalg.norm(after, axis=1) > 30)
                    & (np.linalg.norm(after - before, axis=1) > 90)
                ):
                    return True
    return False


def regular_dashes(image, path):
    """For two competing partial routes require a consistent period across arms."""
    from stroke_review.cross_section import runs
    from stroke_review.verify import profiles

    points = np.asarray(path["path"]) * image.size - 0.5
    periods = []
    scale = max(image.size) / 1000
    for diff, _ in profiles(np.asarray(image), points, scale):
        if len(diff) < 70 * scale:
            continue
        start, width = runs(diff < max(14, np.median(diff) * 0.36))
        gaps = start[(width >= 3) & (start > 3) & (start + width < len(diff) - 3)]
        intervals = np.diff(gaps)
        if len(intervals) < 4:
            return False
        period = np.median(intervals)
        if np.mean(abs(intervals - period) < period * 0.22) < 0.72:
            return False
        periods.append(period)
    return len(periods) >= 2 and max(periods) < min(periods) * 1.2
