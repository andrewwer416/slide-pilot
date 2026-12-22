"""Measure an original-pixel line profile between independent terminal pairs.

Intersections can change the topology of a thresholded mask. A second
measurement asks whether the actual pixels make one continuous straight
stroke between two visible terminals, irrespective of local branching.
"""

from math import dist

import cv2
import numpy as np

from . import geometry
from .labels import box_dist
from .mask import contrast


class Profiles:
    def __init__(self, rgb, layers, native=()):
        self.layers = layers
        self.edits = [
            edge for path in native if not path.get("blocked") for edge in path["edges"]
        ]
        self.rgb = rgb
        w, d, c, t, a = layers
        self.ridge = contrast(rgb)
        self.channels = cv2.merge([self.ridge, w, np.maximum(t, c)])

    def sample(self, p, q, radius=5):
        n = round(dist(p, q))
        u, v = geometry.unit(p, q)
        x, y = np.linspace(p, q, n, dtype=np.float32).T
        offsets = np.arange(-radius, radius + 1, dtype=np.float32)[:, None]
        strip = cv2.remap(
            self.channels, x - v * offsets, y + u * offsets, cv2.INTER_LINEAR
        )
        return [s.T for s in cv2.split(strip)]

    def paint(self, p, q):
        n = min(64, round(dist(p, q)))
        if n < 3:
            return None
        u, v = geometry.unit(p, q)
        x, y = np.linspace(p, q, n).T
        offsets = np.arange(-2, 3)[:, None]
        xx = np.rint(x - v * offsets).astype(int).clip(0, self.ridge.shape[1] - 1)
        yy = np.rint(y + u * offsets).astype(int).clip(0, self.ridge.shape[0] - 1)
        best = self.ridge[yy, xx].argmax(0)
        return np.median(self.rgb[yy[best, np.arange(n)], xx[best, np.arange(n)]], 0)

    def overprint(self, port):
        from .patterns import samples

        for edit in self.edits:
            if min(dist(port, edit[k]) for k in (0, -1)) > 14:
                continue
            sample = edit if dist(port, edit[0]) < dist(port, edit[-1]) else edit[::-1]
            x, y = samples(sample)
            h, w = self.ridge.shape
            if (
                np.count_nonzero(
                    self.layers[3, y[:160].clip(0, h - 1), x[:160].clip(0, w - 1)] > 140
                )
                > 12
            ):
                return True
        return False

    def compatible(self, points):
        def similar(colors):
            if len(colors) < 2:
                return True
            colors = np.array(colors, float)
            chroma = colors - colors.mean(axis=1, keepdims=True)
            return (
                float(np.max(np.ptp(chroma, axis=0))) < 42
                and float(np.max(np.ptp(colors, axis=0))) < 88
            )

        segments = [(u, v) for u, v in zip(points, points[1:]) if dist(u, v) >= 25]
        values = [self.paint(u, v) for u, v in segments]
        if similar(values):
            return True
        if not self.edits:
            return False
        # Thin JPEG strokes inherit color from the background. An
        # editable overlay may be more saturated than the underlying
        # wire. Compare colors within each rendering medium.
        from .visibility import overlap

        editable = []
        pixels = []
        for leg, color in zip(segments, values):
            (editable if overlap([leg], self.edits) else pixels).append(color)
        if not editable or not pixels or not similar(editable) or not similar(pixels):
            return False

        def chroma(v):
            c = np.mean(v, axis=0)
            return c - c.mean()

        u, v = chroma(editable), chroma(pixels)
        return float(np.dot(u, v)) >= 0 and float(np.max(np.abs(u - v))) < 72

    def line(self, p, q):
        ridge, wire, cover = self.sample(p, q, 4)
        ridge = ridge[4:-4, 2:7]
        wire = wire[4:-4, 2:7]
        cover = cover[4:-4, 2:7]
        # Off-axis tolerance accommodates antialiasing and a 1px tip offset.
        best = ridge.max(axis=1)
        confident = wire.max(axis=1) >= 40
        fg = ((best >= 13) & confident) | (best > 43)
        if fg.mean() < 0.32 or confident.mean() < 0.27:
            return
        gaps = np.diff(np.r_[-1, np.nonzero(fg)[0], len(fg)]) - 1
        if np.max(gaps) > 19 or (cover.min(axis=1) > 176).sum() > 12:
            return
        # Dashes must recur regularly. Require visible ink near the fitted
        # axis, not just the sides of the supporting strip.
        if fg.mean() < 0.91:
            runs = np.nonzero(gaps > 3)[0]
            intervals = np.diff(runs)
            if len(intervals) < 3 or np.percentile(
                np.abs(intervals - np.median(intervals)), 75
            ) > max(3, np.median(intervals) * 0.23):
                return
        if (ridge[:, 1:4].max(axis=1) >= 13).sum() < 0.86 * fg.sum():
            return
        return [
            round(float(v), 3)
            for v in [
                fg.mean(),
                np.max(gaps),
                confident.mean(),
                np.percentile(best, 80),
            ]
        ]


def terminals(resources, terms):
    seen = []
    for stage, data in resources.items():
        if stage in ("color", "native"):
            continue
        for path in data["paths"]:
            if path["length"] < 43:
                continue
            for tip in path["ends"]:
                if tip.get("interior"):
                    continue
                p = tip["xy"]
                if any(dist(t["xy"], p) < 10 for t in seen):
                    continue
                if not tip.get("near") and not any(
                    box_dist(label_entry["box"], p) < 208 for label_entry in terms
                ):
                    continue
                seen.append(dict(tip))
    return seen


def direct(profiles, resources, terms, ends):
    result = []
    if len(ends) > 100:
        return result
    for i, t in enumerate(ends):
        for s in ends[i + 1 :]:
            p, q = t["xy"], s["xy"]
            if dist(p, q) < 115:
                continue
            a = geometry.dot(t["axis"], geometry.unit(p, q))
            b = geometry.dot(s["axis"], geometry.unit(q, p))
            if min(a, b) < 0.90 or max(a, b) < 0.977:
                continue
            data = profiles.line(p, q)
            if not data:
                continue
            result.append(
                dict(
                    ends=[dict(t), dict(s)],
                    edges=[[p, q]],
                    length=round(dist(p, q), 1),
                    dots=[],
                    blocked=False,
                    profile=data,
                    form="direct",
                )
            )
    return result
