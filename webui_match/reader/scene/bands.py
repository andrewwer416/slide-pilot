"""Observe narrow ribbons of any hue without assuming a light background.
Use the two flanks to predict the drawing behind a stroke. Score the gain
of a low-parameter ribbon over leaving the observed mark unexplained.
"""

from dataclasses import dataclass

import cv2
import numpy as np


def delta(one, two):
    a, b, c = cv2.split(cv2.absdiff(one, two))
    return cv2.max(a, cv2.max(b, c))


def contrast(rgb, width=7):
    # Neighboring colors may differ even across an empty space. Deduct
    # most of the disagreement before claiming ink between them.
    sides = cv2.copyMakeBorder(rgb, width, width, width, width, cv2.BORDER_REPLICATE)
    yy, xx = rgb.shape[:2]

    def part(dx, dy):
        return sides[width + dy : width + dy + yy, width + dx : width + dx + xx]

    def test(dx, dy):
        x_left, r = part(-dx, -dy), part(dx, dy)
        a = cv2.min(delta(rgb, x_left), delta(rgb, r))
        cost = cv2.convertScaleAbs(delta(x_left, r), alpha=0.72)
        return cv2.subtract(a, cost)

    return cv2.max(test(width, 0), test(0, width))


def linefield(rgb, range_=(4, 8)):
    signal = contrast(rgb, range_[0])
    for step in range_[1:]:
        cv2.max(signal, contrast(rgb, step), dst=signal)
    return signal


def marks(field, level=55):
    layer = (field >= level).astype(np.uint8)
    return cv2.morphologyEx(layer, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def orient(path):
    # Evaluate the drawing repeatedly at one-pixel intervals along the
    # path. Keep both sides of every corner for verification.
    points = np.asarray(path, dtype=float)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    nz = lengths >= 0.7
    if not np.any(nz):
        return
    total = lengths[nz].sum()
    if total > 6500:
        return
    directions = delta[nz] / lengths[nz, None]
    t = np.arange(0.5, total, 1.0)
    segments = lengths[nz].cumsum()
    indices = np.searchsorted(segments, t)
    u = points[1:][nz][indices] - (segments[indices] - t)[:, None] * directions[indices]
    v = directions[indices][:, ::-1].copy()
    v[:, 0] *= -1
    return u, v


def offset_profile(rgb, path, radius=11):
    pair = orient(path)
    if pair is None:
        return
    xy, normal = pair
    coords = (
        xy[:, None, :]
        + np.arange(-radius, radius + 1)[None, :, None] * normal[:, None, :]
    )
    pixels = cv2.remap(
        rgb,
        coords[:, :, 0].astype("f"),
        coords[:, :, 1].astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return xy, normal, pixels


def gaps(signed):
    blocks = np.flatnonzero(np.diff(np.r_[0, signed, 0])).reshape(-1, 2)
    return blocks


@dataclass
class Ribbon:
    xy: np.ndarray
    normal: np.ndarray
    color: np.ndarray
    center: np.ndarray
    width: np.ndarray
    support: np.ndarray
    cost: np.ndarray

    def describe(self):
        ok = (self.support > 0) & (self.cost > 0)
        runs = gaps(~ok)
        return dict(
            rate=round(float(np.mean(ok)), 3),
            evidence=round(float(np.median(self.cost)), 2),
            interruptions=[(int(a), int(b)) for a, b in runs if b - a >= 6][:40],
            width=round(float(np.median(self.width[ok])), 1) if np.any(ok) else 0,
            deviation=round(float(np.std(self.center[ok])), 2) if np.any(ok) else 0,
            color=np.rint(np.median(self.color[ok], axis=0)).astype(int).tolist()
            if np.any(ok)
            else None,
        )


def fit(rgb, path):
    """Fit the interior paint and compare it against a local linear wash.
    Estimate center and width per column, constrain color over neighboring
    slices, and use the shoulder pixels held out of the fit for validation."""
    profile = offset_profile(rgb, path)
    if profile is None:
        return
    xy, normals, raw = profile
    width = raw.shape[1]
    zero = width // 2
    axis = np.arange(-zero, zero + 1, dtype="f")
    pix = raw.astype("f")
    left = np.median(pix[:, :3], axis=1)
    right = np.median(pix[:, -3:], axis=1)
    bg = 0.5 * (left + right)[:, None, :] + (right - left)[:, None, :] * axis[
        None, :, None
    ] / (width - 3)
    # Fit a single ribbon of width 1..12 near the proposed center.
    raw_diff = np.max(np.abs(pix - bg), axis=2)
    noise = np.max(np.abs(left - right), axis=1)
    mid = raw_diff[:, zero - 3 : zero + 4]
    amplitude = mid.max(axis=1)
    valid = (amplitude > 32) & (amplitude > noise * 0.72)
    marked = raw_diff > np.maximum(0.36 * amplitude, 21)[:, None]
    best = mid.argmax(axis=1) + zero - 3
    t = np.arange(len(raw))
    coords = np.arange(width)[None, :]
    x_left = (
        np.max(np.where((coords < best[:, None]) & ~marked, coords, -1), axis=1) + 1
    )
    r = np.min(np.where((coords > best[:, None]) & ~marked, coords, width), axis=1) - 1
    thickness = r - x_left + 1
    u = 0.5 * (r + x_left)
    a = u - zero
    valid &= (thickness > 0) & (thickness <= 12) & (np.abs(a) <= 3.0)
    colors = pix[t, np.rint(u).astype(int)]
    # Infer what held-out samples should look like from neighboring slices.
    if len(xy) < 8:
        return
    m = 8
    prev = np.maximum(t - m, 0)
    nxt = np.minimum(t + m, len(t) - 1)
    both = valid[prev] & valid[nxt]
    estimate = 0.5 * (colors[prev] + colors[nxt])
    agreement = np.max(np.abs(colors - estimate), axis=1)
    alt = np.minimum(
        np.max(np.abs(colors - colors[prev]), axis=1),
        np.max(np.abs(colors - colors[nxt]), axis=1),
    )
    color_error = np.where(both, np.minimum(agreement, alt + 8), alt)
    err = amplitude - color_error - 0.40 * noise
    prior = (
        np.abs(thickness - np.median(thickness[valid]))
        if np.any(valid)
        else np.zeros(len(xy))
    )
    cost = err - 32 - prior * 7
    return Ribbon(xy, normals, colors, a, thickness, valid, cost)
