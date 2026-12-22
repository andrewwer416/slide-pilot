"""Audit the interior of a candidate stroke at full rendered resolution."""

from math import dist
from pathlib import Path

import cv2
import numpy as np

from . import geometry, ink, proof


def sample(rgb, a, b):
    n = round(dist(a, b))
    if n < 60:
        return None
    u, v = geometry.unit(a, b)
    x, y = np.meshgrid(
        np.arange(n, dtype=np.float32), np.arange(-16, 16, dtype=np.float32)
    )
    view = cv2.remap(
        rgb,
        a[0] + x * u - y * v,
        a[1] + x * v + y * u,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return view


def bands(rgb, points):
    if len(points) < 2:
        return
    path = cv2.approxPolyDP(np.int32(points), 1.65, False).reshape(-1, 2).tolist()
    for a, b in zip(path, path[1:]):
        if dist(a, b) < 80:
            continue
        yield a, b, sample(rgb, a, b)


def possible(rgb, rows, model=None):
    if model is None:
        model = Path(__file__).with_name("weights") / "gaps.onnx"
    # Concatenate strips to limit inference overhead. Only observations away
    # from either bend can qualify as a gap.
    pages = []
    items = []
    length = 0
    for i, row in enumerate(rows):
        if row["b"] is None or row.get("bridges"):
            continue
        for a, b, strip in bands(rgb, proof.route(row)):
            n = strip.shape[1]
            items.append((i, a, b, n, length))
            margin = 42 + n % 2
            pages.extend([strip, np.zeros((32, margin, 3), np.uint8)])
            length += n + margin
            if length > 65000:
                break
        if length > 65000:
            break
    if not pages:
        return
    engine = ink._session(str(model), 1)
    data = np.concatenate(pages, axis=1)
    data = np.ascontiguousarray(data.transpose(2, 0, 1)[None], np.float32)
    logits = engine.run(None, {"image": (data - 128.0) / 128.0})[0][0]
    probs = 1 / (1 + np.exp(-np.clip(logits, -24, 24)))
    for i, a, b, n, start in items:
        p = probs[start // 2 : (start + n) // 2]
        limits = np.flatnonzero(np.diff(np.r_[False, p > 0.52, False].astype(np.int8)))
        for lo, hi in limits.reshape(-1, 2):
            if lo < 6 or hi > len(p) - 6 or hi - lo < 2:
                continue
            u = geometry.unit(a, b)

            def point(k):
                return [round(x + 2 * k * d) for x, d in zip(a, u)]

            yield (
                i,
                dict(
                    points=[point(lo), point(hi)],
                    max=round(float(p[lo:hi].max()), 5),
                    mean=round(float(p[lo:hi].mean()), 5),
                    width=int((hi - lo) * 2),
                    run=[a, b],
                ),
            )


def blank_fraction(rgb, part):
    """Verify a predicted interruption using pixels, independently of the
    learned detector. Measure the page color off the line on both sides.
    A solid junction dot or a change in ink normally has no blank columns.
    """
    a, b = part["run"]
    strip = sample(rgb, a, b).astype(np.float32)
    lo, hi = [round(dist(a, v)) for v in part["points"]]
    bg = np.median(np.r_[strip[:7], strip[26:]], axis=(0, 1))
    ink = np.max(np.abs(strip[12:21] - bg), axis=(0, 2))
    inside = ink[lo:hi]
    sides = np.r_[ink[max(0, lo - 30) : lo], ink[hi : hi + 30]]
    if not len(inside) or not len(sides):
        return 0.0
    return round(float(np.mean(inside < max(17, 0.32 * float(np.median(sides))))), 3)


def from_open(rgb, origin, tip):
    """Extend a witnessed stub, testing whether its trace really ends."""
    u, v = geometry.unit(origin, tip)
    q = [tip[0] + u * 63, tip[1] + v * 63]
    p = [tip[0] - u * 46, tip[1] - v * 46]
    row = dict(a=0, b=1, path=[[p, q]], ends=[p, q])
    for _, part in possible(rgb, [row]):
        if (
            dist(part["points"][0], tip) < 11
            and part["max"] > 0.995
            and blank_fraction(rgb, part) > 0.24
        ):
            return part["points"]
