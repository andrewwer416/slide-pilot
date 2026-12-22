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


def reject(rgb, row):
    """Reject a long shadow boundary only when both approaches lack a stroke.

    A center section may coincide with a real divider. Crossings, short
    dashes and arrowheads can also interrupt one of the two approaches.
    Look for sustained missing contrast on both sides before intervening.
    """
    if row.get("native") or row.get("b") is None:
        return False
    peaks = cross_section(rgb, proof.route(row))
    if peaks is None or len(peaks) < 24:
        return False
    # A terminal can still be inside the caption, an icon or a node's
    # border. That contrast says nothing about a line leaving the node.
    # Skip one cross-section radius at each end, even on short paths.
    peaks = peaks[7:-7]
    # Faint, continuous connectors can have less contrast than bright
    # dashes. Preserve a sustained weaker signal at both contacts.
    faint = peaks >= 4
    if min(faint[:48].mean(), faint[-48:].mean()) >= 0.6:
        return False
    on = peaks >= 12
    return bool(max(on[:48].mean(), on[-48:].mean()) < 0.12)


def review(rgb, rows):
    for i, row in enumerate(rows):
        if reject(rgb, row):
            rows[i] = dict(
                a=row["a"],
                b=None,
                reason="ambiguous",
                rejection="Both approaches follow a fill or shadow boundary without a visible line",
            )
