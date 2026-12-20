"""Distinguish smooth turns, true X crossings, and shared linework."""

import cv2
import numpy as np

from stroke_review import cross_section, structure


def smooth(p, q, r, s):
    """The extrapolation of a short chord follows a smooth arc's own ink.

    A shared trunk needs two real turns whose incoming/outgoing arms leave
    the trunk. Treat a gradual turn as one arc, never as a trunk by itself.
    """
    delta = np.diff([p, q, r, s], axis=0)
    norm = np.linalg.norm(delta, axis=1)
    if np.any(norm < 1):
        return False
    u = delta / norm[:, None]
    return np.min((u[:-1] * u[1:]).sum(axis=1)) > 0.90


def crossing(strip, position, amplitude, side=0):
    """Recover a true crossing by fitting a second stroke to both flanks.

    The flank-based contrast test reports a false gap when a dark shaft
    crosses another dark shaft. Require independent arms, a common tangent
    and consistent ink, extrapolated to the same crossing point. A T or a
    pair of offset parallel arms should fail these checks.
    """
    if position < 16 or position > len(strip) - 17:
        return False
    offsets = np.arange(-28, 29)
    y = np.r_[-14:-3, 4:15]
    x = (position + offsets[:, None]).clip(5, len(strip) - 6)
    rgb = strip[x, 18 + y]
    strength = np.minimum(
        abs(rgb - strip[x - 5, 18 + y]), abs(rgb - strip[x + 5, 18 + y])
    ).max(axis=2)
    peak = strength.max(axis=0)
    limit = max(15, 0.26 * amplitude)
    valid = peak > limit
    if min(valid[:11].sum(), valid[11:].sum()) < 9:
        return False
    weights = np.maximum(0, strength - 0.55 * peak)
    centers = offsets @ weights / np.maximum(1, weights.sum(axis=0))
    # If multiple unrelated side marks compete, abstain instead of trying
    # arbitrary pairs of them. Extrapolate the two arms separately.
    hits = []
    inks = []
    for sel in (valid & (y < 0), valid & (y > 0)):
        axis = y[sel]
        center = centers[sel]
        slope, intercept = np.polyfit(axis, center, 1)
        if abs(slope) > 1.9 or np.std(center - slope * axis) > 0.85:
            return False
        if side == 0 or np.sign(axis[0]) == side:
            if abs(intercept + side * 7 * slope) > 3.5:
                return False
        hits.append((slope, intercept))
        sample = rgb[strength[:, sel].argmax(axis=0), sel]
        inks.append(np.median(sample, axis=0))
    if abs(hits[0][0] - hits[1][0]) > 0.32 or abs(hits[0][1] - hits[1][1]) > 2.35:
        return False
    return np.max(np.abs(inks[0] - inks[1])) < max(40, 0.4 * amplitude)


def suspect(raw, path, indexed):
    return structure.suspect(raw, path, indexed, gradual=smooth)


def reasons(image, path):
    if path["method"] == "dash sequence" or path.get("dashed"):
        # A skeleton can briefly detour around a junction dot. Test both
        # the original and simplified centerline. Ignore periodic spaces.
        pts = np.asarray(path["path"]) * image.size
        simple = cv2.approxPolyDP(
            pts.astype(np.float32), 0.008 * max(image.size), False
        ).reshape(-1, 2)
        for coords in (pts, simple):
            probe = dict(
                path, method="junction check", path=(coords / image.size).tolist()
            )
            if "disk" in cross_section.reasons(image, probe):
                return {"disk"}
        return set()
    return cross_section.reasons(image, path, crossing=crossing)
