"""Recover names left out by the overview, using independent local testimony."""

import re
from math import dist

from . import clearance, markers
from .inventory import token
from .labels import center, dimension


def corroborated(v):
    key = token(v.get("text", ""))
    if not key or not any(c.isalnum() for c in key):
        return False
    if v.get("kind") == "native":
        return True
    confidence = v.get("confidence") or []
    return (
        key == token(v.get("tool") or "")
        and bool(confidence)
        and min(confidence) > 0.79
    )


def banks(rgb, lines, loose, groups):
    """Find a caption at an otherwise empty terminal in a repeated bank."""
    total = sum(map(len, groups))
    if not 5 <= total <= 34:
        return []
    extra = [
        v
        for v in loose
        if corroborated(v)
        or (
            token(v.get("text", "")) == token(v.get("tool") or "")
            and len(token(v.get("text", ""))) == 1
            and min(v.get("confidence") or [0]) > 0.48
        )
    ]
    if not extra:
        return []
    marks = markers.disks(rgb)
    if not total < len(marks) <= 190:
        return []
    proposals = list(clearance.proposals(marks))
    if len(proposals) > 25:
        return []
    by_role = [{token(s) for s in g} for g in groups]
    plans = []
    for axis, g, h, _, r in proposals:
        if not total < len(g + h) <= min(40, 1.6 * total):
            continue
        nearby = {}
        for side, sign in ((g, -1), (h, 1)):
            for i in side:
                here = marks[i]
                hits = []
                for v in lines + extra:
                    b = v["box"]
                    p = center(b)
                    w, height = dimension(b)
                    if not 0.59 * r < height < 5.2 * r or w > 38 * r:
                        continue
                    if abs(p[1 - axis] - here[1 - axis]) > 1.36 * r:
                        continue
                    if (
                        not r * 0.52
                        < sign * (p[axis] - here[axis])
                        < r * (26 if axis == 0 else 7)
                    ):
                        continue
                    hits.append(v)
                if len(hits) == 1:
                    nearby[i] = hits[0]
        if len(nearby) != len(g + h):
            continue
        observed = [{token(nearby[i]["text"]) for i in side} for side in (g, h)]
        if len(set.union(*observed)) != len(nearby):
            continue
        for order in (by_role, by_role[::-1]):
            if not all(len(s) >= 2 and s <= v for s, v in zip(order, observed)):
                continue
            proposed = [
                v
                for v in nearby.values()
                if v in extra and token(v["text"]) not in set.union(*by_role)
            ]
            if any(not corroborated(v) for v in proposed):
                from . import peer_read

                def witnessed(v):
                    bank = g if any(nearby[i] is v for i in g) else h
                    refs = [
                        (token(nearby[i]["text"]), nearby[i]["box"])
                        for i in bank
                        if nearby[i] is not v and corroborated(nearby[i])
                    ]
                    read = peer_read.context(rgb, v["box"], refs)
                    return read and token(read) == token(v["text"])

                if not all(corroborated(v) or witnessed(v) for v in proposed):
                    continue
            if proposed:
                plans.append(proposed)
    return plans[0] if len(plans) == 1 else []


def typed(text):
    return re.sub(r"\d+", "#", token(text))


def illustrated(lines, loose):
    """A repeated name followed by an identifier can identify a missing portrait."""
    from collections import Counter

    kinds = Counter(typed(v["text"]) for v in lines)
    return [
        v
        for v in loose
        if corroborated(v)
        and "#" in typed(v["text"])
        and len(typed(v["text"])) >= 4
        and kinds[typed(v["text"])] >= 2
    ]


def repeated_frame(frames, lines, loose):
    """A candidate must sit inside a shape like its named peers."""
    if len(frames) > 70:
        return []
    marked = []
    for f in frames:
        hits = [v for v in lines if f.has(center(v["box"]))]
        if len(hits) == 1:
            marked.append((f, hits[0]))
    recovered = []
    for f in frames:
        w, h = dimension(f.box)
        if any(f.has(center(v["box"])) for v in lines):
            continue
        hits = [v for v in loose if f.has(center(v["box"])) and corroborated(v)]
        if len(hits) != 1:
            continue
        v = hits[0]
        if dist(center(f.box), center(v["box"])) > min(w, h) * 0.21:
            continue
        match = 0
        for peer, u in marked:
            a, b = dimension(peer.box)
            if (
                peer.shape != f.shape
                or not 0.79 < a / w < 1.25
                or not 0.79 < b / h < 1.25
            ):
                continue
            if dist(center(peer.box), center(u["box"])) > min(a, b) * 0.21:
                continue
            if 0.70 < dimension(u["box"])[1] / max(1, dimension(v["box"])[1]) < 1.45:
                match += 1
        if match >= 3:
            recovered.append(v)
    if len(recovered) > 0.58 * len(marked):
        return []
    return recovered


def add(lines, loose, proposals):
    if not proposals:
        return lines, loose
    added = []
    known = {token(v["text"]) for v in lines}
    for v in proposals:
        if token(v["text"]) in known:
            continue
        known.add(token(v["text"]))
        added.append(
            dict(
                v,
                discovery="repeated surface",
                read="local agreement",
                match=0.0,
                votes=[],
                ref="",
            )
        )
    return lines + added, [v for v in loose if v not in proposals]


def title_site(frames, found, frame):
    """Learn where a label sits from other similar marked objects.

    For instance, on a grid the ID may be the small bottom cell and the
    larger number above it might be a duration. Measure the normalized
    locations of independently named examples before choosing a text row.
    """
    from statistics import median

    x, y, u, v = frame.box
    w, h = dimension(frame.box)
    samples = []
    for i, reading in found.items():
        f = frames[i]
        a, b = dimension(f.box)
        if f.shape != frame.shape or not 0.63 < w / a < 1.6 or not 0.68 < h / b < 1.5:
            continue
        cx, cy = center(reading["box"])
        samples.append(
            (
                (cx - f.box[0]) / a,
                (cy - f.box[1]) / b,
                dimension(reading["box"])[1] / b,
                reading,
            )
        )
    if len(samples) < 3:
        return
    a, b, c = (median(s[j] for s in samples) for j in range(3))
    peers = [
        s[-1]
        for s in samples
        if abs(s[0] - a) < 0.095 and abs(s[1] - b) < max(0.052, c * 0.47)
    ]
    if len(peers) < max(3, 0.71 * len(samples)):
        return

    def fits(box):
        center_x, t = center(box)
        return abs((center_x - x) / w - a) < 0.135 and abs((t - y) / h - b) < max(
            0.06, c * 0.48
        )

    return fits, peers
