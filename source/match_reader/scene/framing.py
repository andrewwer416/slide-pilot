"""The visible extent of a panel can include a header or a shadow bias
beyond the internal fill. Only accept additional sides measured on the
individual frame, with repeated support for wide strips."""

from math import dist

import numpy as np

from match_reader.labels import area, cover, dimension

from .collective import side


def attached(rgb, box, edge, i):
    """An edge beyond the current frame might be a passing wire.
    Require a filled strip or a return into each lateral boundary."""
    if i % 2 == 0:
        rgb = rgb.transpose(1, 0, 2)
        x_left, t, r, b = [box[j] for j in (1, 0, 3, 2)]
    else:
        x_left, t, r, b = box
    y = t if i < 2 else b
    if abs(edge - y) < 9:
        return True
    sign = -1 if edge < y else 1
    along = np.rint(y + np.linspace(0.21, 0.68, 9) * (edge - y)).astype(int)
    beyond = edge + sign * np.arange(6, 11)
    if beyond.min() < 0 or beyond.max() >= len(rgb):
        return False
    interior = np.arange(x_left + (r - x_left) // 5, r - (r - x_left) // 5)
    strip = np.median(rgb[along[:, None], interior], axis=0)
    outside = np.median(rgb[beyond[:, None], interior], axis=0)
    if np.median(np.max(abs(strip - outside), axis=1)) > 20:
        return True
    for end, direction in ((x_left, 1), (r, -1)):
        x = end + direction * np.arange(-11, max(13, int(0.22 * (r - x_left))))
        roi = rgb[along[:, None], x.clip(0, rgb.shape[1] - 1)].astype("int16")
        gradients = abs(roi[:, :-3] - roi[:, 3:]).max(axis=(1, 2))
        if np.median(gradients) < 26:
            return False
    return True


def reassess(rgb, objects):
    panels = [
        s for s in objects if s["kind"] == "panel" and min(dimension(s["box"])) >= 40
    ]
    if len(panels) < 3:
        return
    for i in range(4):
        observations = []
        sign = -1 if i < 2 else 1
        for s in panels:
            rect = s["box"]
            scale = min(dimension(rect))
            candidates = {}
            for depth in (9, 16, 23, 30):
                if depth > 0.50 * scale:
                    continue
                at = rect[i] + sign * depth
                if not 4 < at < rgb.shape[1 - i % 2] - 4:
                    continue
                strength, edge = side(rgb, rect, i, at)
                gap = sign * (edge - rect[i])
                if gap < 5 or gap > scale * 0.51 or strength < 0.28:
                    continue
                candidates[edge] = (edge, gap, strength)
            observations.append(list(candidates.values()))
        updates = []
        for j, (s, values) in enumerate(zip(panels, observations)):
            rect = s["box"]
            scale = min(dimension(rect))
            choices = []
            for edge, gap, strength in values:
                if not attached(rgb, rect, edge, i):
                    continue
                others = [
                    max((q for x, g, q in o if abs(gap - g) < 4), default=0.0)
                    for k, o in enumerate(observations)
                    if j != k
                ]
                votes = sum(score > 0.31 for score in others)
                if strength > 0.71 and gap <= min(10, 0.14 * scale):
                    choices.append((gap, edge))
                elif (
                    strength > 0.78
                    and votes >= max(2, 0.23 * len(others))
                    and gap < 0.36 * scale
                ):
                    choices.append((gap, edge))
                elif (
                    strength > 0.31
                    and gap > max(11, scale * 0.14)
                    and votes >= max(2, 0.36 * len(others))
                    and np.mean(others) > 0.19
                    and sum(score > 0.46 for score in others) >= 2
                ):
                    choices.append((gap, edge))
            if choices:
                gap, edge = max(choices)
                revised = rect.copy()
                revised[i] = edge
                if all(z is s or area(cover(revised, z["box"])) == 0 for z in objects):
                    updates.append((s, revised))
        for s, box in updates:
            s["box"] = box


def repeated_rings(groups):
    """Use one repeated marker family if it reaches nearly every caption.
    A small inset must be supported by its own complete physical rim."""
    matches = {}
    for i, options in enumerate(groups):
        strong = [o for o in options if o.get("rings", 0) >= 2 and o["peers"] >= 3]
        if not strong:
            continue
        best = max(strong, key=lambda e: e["score"])
        if len(strong) > 1 and any(
            dist(best["mid"], p["mid"]) > 7 and best["score"] - p["score"] < 0.18
            for p in strong
        ):
            continue
        matches[i] = best
    if len(matches) < max(4, 0.70 * len(groups)):
        return
    radius = np.median([o["radius"] for o in matches.values()])
    if sum(abs(o["radius"] / radius - 1) < 0.14 for o in matches.values()) < 0.83 * len(
        matches
    ):
        return
    if len(set(tuple(o["box"]) for o in matches.values())) != len(matches):
        return
    for i, v in matches.items():
        if abs(v["radius"] / radius - 1) < 0.14:
            v["score"] += 0.42
