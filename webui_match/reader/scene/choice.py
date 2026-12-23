"""Solve only local conflicts and compare to a less specific hypothesis."""

from math import dist

import cv2
import numpy as np
from match_reader.labels import area, center, cover, dimension

from . import bands, framing, outer, printmap, sites, straight


def votes(rgb, marks):
    """Count the ends of established thin ribbons pointing toward each
    site, allowing multiple terminals to share a physical subject."""
    if not marks:
        return []
    field = bands.linefield(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Bound fragment and stencil work for cluttered originals.
    seg = straight.segments(gray, 0.8, 0.65)
    if not len(seg) or len(seg) > 13500:
        return [0] * len(marks)
    length = np.linalg.norm(seg[:, :2] - seg[:, 2:], axis=1)
    seg = seg[length >= 23]
    if not len(seg):
        return [0] * len(marks)
    arms = np.vstack([seg, seg[:, [2, 3, 0, 1]]])
    tips = arms[:, :2]
    b = arms[:, 2:]
    out = b - tips
    out /= np.linalg.norm(out, axis=1)[:, None]
    x, y = tips.T
    stop = np.stack([tips + out * 5, tips + out * 13, tips + out * 21])
    xq = np.rint(stop[:, :, 0]).astype(int).clip(0, rgb.shape[1] - 1)
    yq = np.rint(stop[:, :, 1]).astype(int).clip(0, len(rgb) - 1)
    broad = cv2.dilate(field, np.ones((7, 7), np.uint8))
    in_band = (broad[yq, xq] >= 40).sum(axis=0) == 3
    counts = []
    for m in marks:
        x_left, t, r, d = m["box"]
        w, h = dimension(m["box"])
        cx, cy = center(m["box"])
        radius = min(24, max(17, min(w, h) * 0.18))
        here = (
            in_band
            & (x >= x_left - radius)
            & (x <= r + radius)
            & (y >= t - radius)
            & (y <= d + radius)
        )
        j = np.flatnonzero(here)
        if not len(j):
            counts.append(0)
            continue
        near = tips[j]
        aim = out[j]
        if m["kind"] == "oval":
            rel = (near - [cx, cy]) / [w / 2, h / 2]
            norm = np.linalg.norm(rel, axis=1)
            hits = (abs(norm - 1) * min(w, h) / 2 <= radius) & (norm > 0.59)
            meet = np.sum(rel * aim, axis=1) > 0.31 * norm
        else:
            margins = np.column_stack(
                (x_left - near[:, 0], near[:, 0] - r, t - near[:, 1], near[:, 1] - d)
            )
            hits = margins.max(axis=1) > -min(19.0, min(w, h) * 0.24)
            toward = np.column_stack((-aim[:, 0], aim[:, 0], -aim[:, 1], aim[:, 1]))
            meet = toward[np.arange(len(j)), margins.argmax(axis=1)] > 0.32
        marks_at = near[hits & meet]
        # Edges of the same narrow stroke count once.
        picked = []
        for q in marks_at:
            if not any(dist(q, p) < 15 for p in picked):
                picked.append(q)
            if len(picked) == 3:
                break
        counts.append(len(picked))
    return counts


def evaluate(image, groups):
    markers = [m for g in groups for m in g]
    counts = votes(image, markers)
    for m, q in zip(markers, counts):
        m["sockets"] = q
    for k, menu in enumerate(groups):
        neighbors = [o for j, o in enumerate(groups) if j != k]
        for m in menu:
            w, h = dimension(m["box"])
            x, y = center(m["box"])
            peer = 0
            support = 0
            for block in neighbors:
                best = 0
                agreement = 0
                for p in block:
                    u, v = dimension(p["box"])
                    if not (
                        min(w, u) / max(w, u) > 0.75 and min(h, v) / max(h, v) > 0.75
                    ):
                        continue
                    if overlap(p["box"], m["box"]) > 0.05:
                        continue
                    if (m["side"] == "contains") != (p["side"] == "contains"):
                        continue
                    similarity = 1.0 - 0.45 * (abs(u / w - 1) + abs(v / h - 1))
                    if p["kind"] != m["kind"]:
                        similarity *= 0.84
                    if p["side"] != m["side"]:
                        similarity *= 0.86
                    best = max(best, similarity)
                    if p["sockets"]:
                        agreement = max(agreement, similarity)
                peer += best
                support += agreement
            connection = 0.18 * bool(m["sockets"]) + 0.037 * m["sockets"]
            if m["kind"] == "word":
                prior = 0.43
            elif "extent" not in m:
                prior = 0.41
            else:
                prior = 0.23 * m["extent"] + 0.22 * m["fit"] + 0.14 * m["edge"]
                if m["side"] != "contains":
                    prior += 0.19 * m["texture"] - 0.05
                else:
                    prior += 0.14
                prior -= 0.29 * m["cost"]
                prior += 0.03 * bool(m.get("initial"))
                prior += 0.06 * min(6, support) + 0.053 * min(7, peer)
                if m["side"] != "contains" and peer >= 2.4 and m["texture"] > 0.55:
                    prior += 0.12
            m.update(
                score=round(float(prior + connection), 4),
                peers=round(peer, 2),
                agree=round(support, 2),
            )


def overlap(b, c):
    return area(cover(b, c)) / max(1, min(area(b), area(c)))


def allocate(groups, limit=24):
    """Keep competing configurations and the fallback word. Compare
    against a local alternate claim even when a narrow beam lost it."""
    order = sorted(
        range(len(groups)),
        key=lambda i: (len(groups[i]), -max(r["score"] for r in groups[i])),
    )
    plans = [(0.0, {})]
    for i in order:
        choices = []
        for total, partial in plans:
            for k, r in enumerate(groups[i]):
                if any(
                    overlap(r["box"], groups[j][s]["box"]) > 0.23
                    for j, s in partial.items()
                    if s >= 0
                ):
                    continue
                copy = dict(partial)
                copy[i] = k
                choices.append((total + r["score"], copy))
            fallback = dict(partial)
            fallback[i] = -1
            choices.append((total + 0.29, fallback))
        plans = sorted(choices, key=lambda o: -o[0])[:limit]
    value, top = plans[0]
    results = []
    for i, menu in enumerate(groups):
        pick = top.get(i, -1)
        if pick < 0:
            results.append((None, 0.0))
            continue
        runner = max(
            (
                total
                for total, other in plans
                if other[i] != pick
                and (
                    other[i] < 0
                    or printmap.iou(menu[other[i]]["box"], menu[pick]["box"]) < 0.40
                )
            ),
            default=-1.0,
        )
        # Compare to a one-change competitor, including leaving only a word.
        margin = value - runner
        for k, candidate in enumerate(menu):
            if k == pick or printmap.iou(candidate["box"], menu[pick]["box"]) >= 0.40:
                continue
            if any(
                j != i
                and s >= 0
                and overlap(groups[j][s]["box"], candidate["box"]) > 0.23
                for j, s in top.items()
            ):
                continue
            margin = min(margin, menu[pick]["score"] - candidate["score"])
        margin = min(margin, menu[pick]["score"] - 0.29)
        results.append((menu[pick], round(margin, 4)))
    return results


def expectations(groups, rgb):
    """Condition a weak individual crop on repeated relative placement.

    Count at most one other instance per caption and exclude nested
    candidates at the same location. A group of filled silhouettes in
    the same column may provide better evidence than their faint rims.
    """
    for i, menu in enumerate(groups):
        for m in menu:
            if "extent" not in m or m["side"] == "contains":
                continue
            width, height = dimension(m["box"])
            x, y = center(m["box"])
            # Two long wires meeting the same rule can enclose a
            # triangle that appears textured at the precise boundary.
            # Check the interior after taking the small edges away.
            if min(width, height) > 28 and not m.get("initial") and m["fit"] < 0.55:
                x_left, t, r, b = m["box"]
                image = rgb[t:b, x_left:r]
                broad = cv2.medianBlur(image, 11)
                content = np.max(np.std(broad[::3, ::3].reshape(-1, 3), axis=0))
                if content < 14:
                    m["score"] -= 0.64
                    continue
            # A small logo inside a strong labeled frame rarely owns
            # contacts if the wires end on the whole panel.
            if m.get("rings", 0) < 2 and any(
                o["side"] == "contains"
                and o["kind"] == "panel"
                and o.get("fit", 0) > 0.57
                and o.get("edge", 0) > 0.41
                and o["peers"] >= 3
                and area(o["box"]) > 2.2 * area(m["box"])
                and overlap(o["box"], m["box"]) > 0.55
                for o in menu
            ):
                m["score"] -= 0.40
                continue
            similar = along = 0
            for j, others in enumerate(groups):
                if i == j:
                    continue
                found = aligned = False
                for o in others:
                    if (
                        o["kind"] != m["kind"]
                        or "extent" not in o
                        or o["side"] == "contains"
                    ):
                        continue
                    u, v = dimension(o["box"])
                    cx, cy = center(o["box"])
                    if (
                        max(abs(1 - u / width), abs(1 - v / height)) > 0.14
                        or overlap(o["box"], m["box"]) > 0.03
                    ):
                        continue
                    found = True
                    if m["side"] == o["side"] and (
                        abs(x - cx) < width * 0.46 or abs(y - cy) < height * 0.46
                    ):
                        aligned = True
                        break
                similar += found
                along += aligned
            m["similar"] = similar
            if m["kind"] == "patch" and m["texture"] > 0.67 and min(width, height) > 28:
                if along >= 3 and m["extent"] > 0.55:
                    m["score"] += 0.32
            elif m["kind"] == "oval" and similar >= 3:
                m["score"] += min(0.18, 0.026 * similar)
                if m["fit"] > 0.78 and m["edge"] > 0.74:
                    m["score"] += 0.11
            elif m["kind"] == "panel" and not m.get("initial"):
                if (m["cost"] > 0.72 or min(width, height) < 29) and similar < 3:
                    m["score"] -= 0.33


def _interior_cell(rgb, earlier, choice, sites):
    """Keep a repeated outer frame when a nearby cell sits inside it.

    A table printed on a task card can contain boxes much closer to the
    caption than any wire. Require four visible borders on the enclosing
    card and several other similarly framed subjects before retaining it.
    """
    if earlier["kind"] != "panel" or choice["kind"] != "panel" or choice.get("initial"):
        return False
    from . import assign, collective

    outer_box = earlier["box"]
    cell = choice["box"]
    word = earlier["source"]["box"]
    if (
        area(cell) >= 0.25 * area(outer_box)
        or not assign.inside(outer_box, cell)
        or not assign.inside(outer_box, word)
        or assign.inside(cell, word)
    ):
        return False
    size = np.asarray(dimension(outer_box))
    if min(size) < 42:
        return False
    peers = 0
    for peer in sites:
        if peer is earlier:
            continue
        if area(cover(peer["box"], outer_box)):
            return False
        if (
            peer["kind"] == "panel"
            and assign.inside(peer["box"], peer["source"]["box"])
            and np.max(abs(dimension(peer["box"]) / size - 1)) < 0.14
        ):
            peers += 1
    if peers < max(3, 0.5 * len(sites)):
        return False
    strengths = [
        collective.side(rgb, outer_box, j, at, band=7)[0]
        for j, at in enumerate(outer_box)
    ]
    return min(strengths) > 0.47 and np.mean(strengths) > 0.72


def propose(rgb, record, raw):
    selected = record["sites"]
    catalog = sites.proposals(rgb, raw, [s["source"]["box"] for s in selected])
    groups = sites.hypotheses(selected, catalog)
    outer.refine(rgb, selected, groups)
    evaluate(rgb, groups)
    outer.nested(groups)
    framing.repeated_rings(groups)
    expectations(groups, rgb)
    chosen = allocate(groups)
    new = []
    for previous, (decision, margin) in zip(selected, chosen):
        if (
            decision is None
            or previous.get("caption_side")
            and previous["kind"] == "panel"
            and printmap.iou(decision["box"], previous["box"]) > 0.65
            or not decision.get("initial")
            and (margin < 0.04 or decision["score"] < 0.71)
            or _interior_cell(rgb, previous, decision, selected)
        ):
            new.append(dict(previous, margin=margin, abstained=True))
        else:
            new.append(
                dict(
                    previous,
                    box=decision["box"],
                    kind=decision["kind"],
                    margin=margin,
                    source=previous["source"],
                    via=decision["side"],
                )
            )
    framing.reassess(rgb, new)
    return dict(record, sites=new), groups
