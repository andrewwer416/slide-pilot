"""Verify a periodic stroke independently of nearby continuous marks."""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from . import anchors, geometry
from .proof import route


def traces(surface, rgb, layers, separate, keys):
    objects = surface["objs"]
    out = {}
    for key, channel in [("solid", separate[5]), ("pulse", separate[6])]:
        if np.count_nonzero(channel > 180) < 65:
            continue
        fields = np.stack([channel, separate[1], layers[2], separate[3], separate[4]])
        for level in (24, 155):
            name = key + str(level)
            if name not in keys:
                continue
            paths = geometry.ink_paths(fields, threshold=level, rgb=rgb)
            out[name] = dict(paths=anchors.projections(paths, objects), objs=objects)
    return out


def samples(points):
    xy = np.vstack(
        [
            np.linspace(p, q, max(1, round(dist(p, q))), endpoint=False)
            for p, q in zip(points, points[1:])
        ]
    )
    return np.rint(xy).astype(int).T


def confirm(traces, lines, ridge, probability):
    if "pulse24" not in traces:
        return {}
    surface = traces["pulse24"]
    k = np.ones((3, 3), np.uint8)
    support = cv2.dilate(ridge, k)
    pulse = cv2.dilate(probability, k)
    verified = defaultdict(dict)
    for h in anchors.hypotheses(surface, lines):
        a, b = h["start"], h["end"]
        p = surface["paths"][h["index"]]
        if h["multiple"] or len(p["ends"]) != 2 or p["length"] < 110:
            continue

        def bound(end):
            if (
                end["card"] is not None
                and end["margin"] > 20
                and p["ends"][end["tip"]]["tip"] > 175
            ):
                return 48
            return 40

        if (
            any(e["cost"] > bound(e) for e in (a, b))
            or min(a["cost"], b["cost"]) > 24
            or min(a["margin"], b["margin"]) < 3
        ):
            continue
        points = route(dict(path=p["edges"], ends=[v["xy"] for v in p["ends"]]))
        if not points:
            continue
        x, y = samples(points)
        r = support[y, x]
        land = r > max(15, 0.4 * np.percentile(r, 78))
        gaps = np.diff(np.r_[0, np.flatnonzero(land), len(r)])
        field = float(np.mean(pulse[y, x] > 135))
        if not 0.3 <= np.mean(land) <= 0.965 or field < 0.8:
            continue
        if gaps.max() > 22 or np.count_nonzero(gaps > 2) < 4:
            continue
        profile = dict(
            coverage=round(float(np.mean(land)), 3),
            repeated=round(field, 3),
            longest_break=int(gaps.max() - 1),
            interruptions=int(np.count_nonzero(gaps > 2)),
        )
        verified[h["a"]][h["b"]] = dict(p, verified=True, form="pulse", profile=profile)
    confirmed = [next(iter(v.values())) for v in verified.values() if len(v) == 1]
    if not confirmed:
        return {}
    return {"pulse": dict(surface, paths=confirmed)}
