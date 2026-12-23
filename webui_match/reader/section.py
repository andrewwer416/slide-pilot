"""Look across the ink to distinguish a stroke from the edge of a filled area."""

import cv2
import numpy as np

from . import proof


def cross_section(rgb, path):
    # Parameterize on arc length, so the vote of a long diagonal does not
    # depend on how many vertices its segmenter happened to emit.
    if len(path) < 2:
        return
    v = np.asarray(path, dtype=np.float32)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    if arc[-1] < 28 or arc[-1] > 12000:
        return
    s = np.arange(3, arc[-1] - 1, 2)

    def points(t):
        return np.stack([np.interp(t, arc, x) for x in v.T], axis=1)

    tangent = points(s + 6) - points(s - 6)
    norm = tangent[:, ::-1] * [1, -1]
    norm /= np.maximum(1, np.linalg.norm(norm, axis=1, keepdims=True))
    # For each lateral sample seek a narrow ridge of either polarity.
    # RGB channels retain edges of similar brightness but different hue.
    grid = points(s)[:, None, :] + np.arange(-17, 18)[None, :, None] * norm[:, None, :]
    strip = cv2.remap(
        rgb,
        grid.astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.int16)
    peak = np.zeros(len(s), np.int16)
    mid = strip[:, 15:20]
    for d in (3, 6, 10, 15):
        first = mid - strip[:, 15 - d : 20 - d]
        other = mid - strip[:, 15 + d : 20 + d]
        peak = np.maximum(
            peak,
            np.maximum(np.minimum(first, other), -np.maximum(first, other)).max(
                axis=(1, 2)
            ),
        )
    return peak


def blank_interval(rgb, path, peak):
    """Check for a real cut in an otherwise continuous stroke.

    A detector can smooth over a blank interval. Conversely its centerline
    can drift sideways at a crossing. Re-fit the local chord and require
    blank paper on the chord as well before declaring an interruption.
    """
    low = np.flatnonzero(peak < 4)
    if len(low) < 4 or len(low) > 0.12 * len(peak):
        return False
    v = np.asarray(path, dtype=np.float32)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    for run in np.split(low, np.flatnonzero(np.diff(low) > 1) + 1):
        if len(run) < 4 or run[0] < 16 or run[-1] > len(peak) - 17:
            continue
        start, stop = 3 + 2 * run[0] - 28, 3 + 2 * run[-1] + 28
        a, b = np.stack([np.interp([start, stop], arc, c) for c in v.T], axis=1)
        if np.linalg.norm(b - a) < 0.94 * (stop - start):
            continue
        check = cross_section(rgb, [a, b])
        if check is None or min(np.median(check[:10]), np.median(check[-10:])) < 12:
            continue
        if np.diff(np.flatnonzero(check >= 4)).max(initial=0) < 5:
            continue
        for i in run:
            x, y = [round(np.interp(3 + 2 * i, arc, c)) for c in v.T]
            patch = rgb[y - 5 : y + 6, x - 5 : x + 6]
            if patch.shape[:2] == (11, 11) and np.ptp(patch, axis=(0, 1)).max() <= 2:
                return True
    return False


def shared_run(rgb, path):
    """A turn onto a through-line followed by another turn off it
    leaves two competing T contacts. A single elbow fit cannot choose.
    """
    for a, b, c, d in zip(path, path[1:], path[2:], path[3:]):
        axis = np.subtract(c, b)
        length = np.linalg.norm(axis)
        if length < 55:
            continue
        axis = axis / length
        arms = (np.subtract(a, b), np.subtract(d, c))
        if any(
            np.linalg.norm(v) < 24 or abs(np.dot(axis, v)) > 0.15 * np.linalg.norm(v)
            for v in arms
        ):
            continue
        first = cross_section(rgb, [b - 68 * axis, b - 5 * axis])
        last = cross_section(rgb, [c + 5 * axis, c + 68 * axis])
        if all(s is not None and (s >= 9).mean() >= 0.92 for s in (first, last)):
            return True
    return False


def rejection(rgb, row):
    """Reject a long shadow boundary only when both approaches lack a stroke.

    A center section may coincide with a real divider. Crossings, short
    dashes and arrowheads can also interrupt one of the two approaches.
    Look for sustained missing contrast on both sides before intervening.
    """
    if row.get("native") or row.get("b") is None:
        return
    path = proof.route(row)
    peaks = cross_section(rgb, path)
    if peaks is None or len(peaks) < 24:
        return
    if not any(
        row.get(k)
        for k in ("interval", "intermittent", "bridges", "junction", "joints")
    ):
        if row.get("support") == ["bend"] and shared_run(rgb, path):
            return "Ambiguous turns along a shared stroke"
        if blank_interval(rgb, path, peaks):
            return "Visible break in an otherwise continuous stroke"
    # A terminal can still be inside the caption, an icon or a node's
    # border. That contrast says nothing about a line leaving the node.
    # Skip one cross-section radius at each end, even on short paths.
    peaks = peaks[7:-7]
    # Faint, continuous connectors can have less contrast than bright
    # dashes. Preserve a sustained weaker signal at both contacts.
    faint = peaks >= 4
    if min(faint[:48].mean(), faint[-48:].mean()) >= 0.6:
        return
    on = peaks >= 12
    if max(on[:48].mean(), on[-48:].mean()) < 0.12:
        return "Both approaches follow a fill or shadow boundary without a visible line"


def review(rgb, rows):
    for i, row in enumerate(rows):
        reason = rejection(rgb, row)
        if reason:
            rows[i] = dict(
                a=row["a"],
                b=None,
                reason="ambiguous",
                rejection=reason,
            )
