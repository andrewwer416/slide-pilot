"""Detect concentric circular boundaries and the true outside rim of
irregularly placed repeated symbols. Any internal circle is only a seed."""

from math import dist

import cv2
import numpy as np

from match_reader import markers
from match_reader.labels import area, center, cover, dimension

from . import shapes


def disks(rgb):
    centers = []
    for x, y, r in sorted(markers.disks(rgb), key=lambda v: -v[2]):
        if any(dist((x, y), p[:2]) < 6 for p in centers):
            continue
        centers.append((x, y, r))
        if len(centers) > 300:
            return []
    if len(centers) < 3:
        return []
    # Test a longer sweep than the initial radius for small solid rings.
    a = np.arange(72).astype("f") * np.pi / 36.0
    radius = np.arange(1, 86, dtype="f")[:, None]
    dx = radius * np.cos(a)
    dy = radius * np.sin(a)
    guesses = []
    for x, y, r in centers:
        loc = cv2.remap(
            rgb, dx + x, dy + y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        change = np.max(cv2.absdiff(loc[2:], loc[:-2]), axis=2)
        valid = change >= 42
        smooth = (np.minimum(change / 84.0, 1.0)).mean(axis=1)
        extent = valid.mean(axis=1)
        ids = np.flatnonzero((extent >= 0.685) & (smooth >= 0.585))
        if not len(ids):
            continue
        rings = []
        for span in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1):
            idx = int(span[np.argmax(smooth[span])])
            rings.append((idx + 2, float(smooth[idx])))
        size, merit = rings[-1]
        if size < 8 or min(x, y, rgb.shape[1] - x, len(rgb) - y) <= size:
            continue
        if size > r * 4 + 7:
            continue
        clear = len([k for k, e in rings if k < size - 2])
        box = [round(x - size), round(y - size), round(x + size), round(y + size)]
        guesses.append(
            dict(
                box=box,
                kind="oval",
                extent=merit,
                fit=merit,
                edge=merit,
                texture=0.94,
                rings=clear,
                mid=[float(x), float(y)],
                radius=size,
            )
        )
    out = []
    for q in guesses:
        q["peers"] = sum(
            abs(e["radius"] / q["radius"] - 1) < 0.145
            and dist(q["mid"], e["mid"]) > 2.4 * q["radius"]
            for e in guesses
        )
        if q["peers"] >= 2:
            out.append(q)
    return out


def edge_strength(rgb, box):
    oval, rect, tangent = shapes.support(rgb, [box])[0]
    return float(max(oval, rect)), float(tangent)


def refine(rgb, site_list, choices):
    rings = disks(rgb)
    for menu, previous in zip(choices, site_list):
        for opt in menu:
            if "extent" in opt:
                continue
            if opt["kind"] == "word":
                continue
            w, h = dimension(opt["box"])
            direction = previous.get("caption_side", "contains")
            fit, edge = edge_strength(rgb, opt["box"])
            opt.update(
                side=direction,
                cost=0.13,
                extent=min(0.85, 0.5 + fit * 0.53),
                fit=fit,
                edge=edge,
                texture=0.75,
            )
        col = previous["source"]["box"]
        for r in rings:
            from .sites import touch

            pair = touch(r["box"], col)
            # A label and its little socket can share a wider rail even
            # if the text is short. Demand both be inside the same panel.
            same_panel = any(
                v["side"] == "contains"
                and area(cover(r["box"], v["box"])) > 0.90 * area(r["box"])
                for v in menu
            )
            if r["rings"] >= 2:
                cx, cy = center(r["box"])
                x, y = center(col)
                if abs(y - cy) < 0.39 * min(dimension(col)[1], r["radius"] * 2):
                    gap = abs(x - cx) - dimension(col)[0] * 0.5 - r["radius"]
                    aligned = sum(
                        other.get("rings", 0) >= 2
                        and abs(other["mid"][0] - cx) < 4
                        and abs(other["radius"] - r["radius"]) < 4
                        and abs(other["mid"][1] - cy) > r["radius"] * 2
                        for other in rings
                    )
                    if same_panel or 0 <= gap < max(
                        2.75 * dimension(col)[1],
                        r["radius"] * (7 if aligned >= 3 else 4),
                    ):
                        pair = (
                            "left" if x < cx else "right",
                            0.085 if same_panel else min(0.77, gap / 120),
                        )
            if not pair:
                continue
            side, distance = pair
            if side == "contains" or distance > 0.94:
                continue
            if any(
                area(cover(s["source"]["box"], r["box"])) > 0.07 * area(r["box"])
                for s in site_list
            ):
                continue
            menu.append(dict(r, rank=0.9, verified_rim=True, side=side, cost=distance))


def nested(options):
    for menu in options:
        for o in menu:
            if o.get("verified_rim"):
                o["score"] += 0.15 * min(2, o["rings"]) + 0.16
            if o["side"] != "contains" and not o.get("initial") and o["peers"] < 1.34:
                o["score"] -= 0.45
            if o.get("initial") and o["kind"] != "word":
                o["score"] += 0.055
        for o in menu:
            if o["kind"] == "word":
                continue
            conflict = False
            for b in menu:
                if b is o or b["kind"] == "word":
                    continue
                box, outer = o["box"], b["box"]
                if area(cover(box, outer)) < 0.81 * area(box) or area(
                    box
                ) > 0.57 * area(outer):
                    continue
                if (
                    b.get("verified_rim")
                    or b.get("fit", 0) > 0.51
                    and b.get("edge", 0) > 0.47
                    and b["score"] >= 1.0
                ):
                    if (
                        o["side"] != "contains"
                        and b["side"] == "contains"
                        and o.get("rings", 0) >= 2
                    ):
                        continue
                    conflict = True
            if conflict:
                o["score"] -= 0.42 if not o.get("verified_rim") else 0.13
