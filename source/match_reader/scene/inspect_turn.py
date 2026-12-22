"""Check for a competing line beyond an apparent bend.

Eroded and occluded drawings can join two unrelated arms. A free end
does not have to make it all the way to another subject to participate
in this check. Work in the original image, before any gap closing.
"""

import numpy as np

from . import bands


def evidence(rgb, path):
    ribbon = bands.fit(rgb, path)
    if ribbon is None or len(ribbon.xy) < 48:
        return
    p = ribbon.xy
    # Inspect the arms away from the apex of the bend, where they may
    # have bridged into each other at reduced resolution.
    n = len(p)
    pos = np.arange(21, n - 21, 4)
    left, right = np.maximum(0, pos - 37), np.minimum(n - 1, pos + 37)
    back, front = p[pos - 9], p[pos + 9]
    u, v = back - p[left], front - p[right]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.0)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0)
    angle = -np.sum(u * v, axis=1)
    best = []
    for i in np.argsort(angle):
        if angle[i] > 0.956 or len(best) >= 10:
            break
        if not any(abs(pos[j] - pos[i]) < 21 for j in best):
            best.append(i)
    t = np.arange(23, 109, 2)
    offsets = np.arange(-7, 8)
    for i in best:
        supports = []
        for a, b, start, axis in [
            (left[i], pos[i] - 9, back[i], u[i]),
            (pos[i] + 9, right[i], front[i], v[i]),
        ]:
            valid = ribbon.support[a:b]
            if np.count_nonzero(valid) < 7:
                break
            shade = np.median(ribbon.color[a:b][valid], axis=0)
            # Opposing ink must be separate from the claimed path.
            ray = start + axis * t[:, None]
            sides = ray[:, None, :] + offsets[None, :, None] * axis[::-1] * [-1, 1]
            x, y = np.rint(sides).astype(int).transpose(2, 0, 1)
            visible = (x >= 0) & (x < rgb.shape[1]) & (y >= 0) & (y < rgb.shape[0])
            samples = rgb[
                np.clip(y, 0, rgb.shape[0] - 1), np.clip(x, 0, rgb.shape[1] - 1)
            ]
            matching = (abs(samples - shade).max(axis=2) < 32) & visible
            ok = (matching.sum(axis=1) >= 1) & (matching.sum(axis=1) <= 11)
            # Ignore a reading if the proposed line could explain it.
            local = p[max(0, pos[i] - 108) : pos[i] + 109 : 3]
            free = (
                np.min(
                    np.sum((ray[:, None, :] - local[None, :, :]) ** 2, axis=2), axis=1
                )
                > 10**2
            )
            row = ok & free
            run = np.convolve(row.astype(int), np.ones(14, int), "valid")
            supports.append(int(np.max(run)))
        if len(supports) == 2:
            yield min(supports), max(supports)


def grazes(e, boxes):
    # A loose end near a corner can travel parallel to a box or
    # point past it. Check whether the incoming ray hits the box.
    path = e["path"]
    for k, points in [(e["i"], path), (e["j"], path[::-1])]:
        xy = bands.orient(points)
        if xy is None:
            continue
        p = xy[0]
        u = p[0] - p[min(22, len(p) - 1)]
        u /= max(1.0, np.linalg.norm(u))
        ray = p[0] + u * np.arange(0, 50)[:, None]
        x_left, t, r, b = boxes[k]
        delta = np.maximum(np.maximum([x_left, t] - ray, ray - [r, b]), 0)
        if np.min(np.linalg.norm(delta, axis=1)) > 5:
            return True
    return False


def concerns(rgb, e, boxes):
    """Only challenge two-ended paths that lack broad agreement.
    A drawn branch legitimately continues in several directions."""
    if (
        e["method"] != "continuity"
        or e.get("ends", 2) != 2
        or e.get("agreement", 0) > 3
    ):
        return False
    if not set(e.get("checks", [])) & {"contrast", "aperture"} and grazes(e, boxes):
        return True
    return any(both >= 7 and either >= 11 for both, either in evidence(rgb, e["path"]))
