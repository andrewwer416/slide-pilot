"""Measure the branches of repeated solid cards, including offset shadows.

Establish a hierarchy only from physical attachment. A two-sided spine can
inherit its direction from the incoming fan. Never label all members of a
connected component as connected to one another.
"""

from collections import Counter
from math import dist

import cv2
import numpy as np

from . import blocks, enclosures, frame_paths, impressions, shared_frames, sites
from .inventory import token
from .labels import center, dimension, union


def faces(diff):
    # Use opening alone. Closing after opening can weld neighboring peers.
    m = cv2.morphologyEx(
        cv2.compare(diff, 22, cv2.CMP_GT), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)
    )
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cs) > 2400:
        return []
    boxes = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 33 or max(w, h) > 0.74 * diff.shape[1] or not 0.78 < w / h < 8:
            continue
        if cv2.contourArea(c) < 0.75 * w * h:
            continue
        boxes.append((x, y, x + w, y + h))
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def shadows(diff):
    """Locate a repeated dark L behind a pale card.

    Require a solid baseline with a tall dark stop. A row of letters or
    an unbounded line does not supply a filled card.
    """
    dark = (diff > 186).astype(np.uint8)
    bars = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 39), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bars)
    if n > 1200:
        return []
    out = []
    for x, y, w, h, _ in stats[1:].tolist():
        if w < 54 or w > 0.65 * diff.shape[1] or h > 22:
            continue
        top = max(0, y - 244)
        mask = dark[top : y + h, x + w - 26 : x + w + 4]
        stops = list(blocks.groups(mask.sum(axis=1) >= 5))
        if not stops:
            continue
        i, j = stops[-1]
        if j - i < 37 or j != len(mask) or j - i > 1.42 * w:
            continue
        # The right bar has to reach the bottom and stay close to vertical.
        if mask[i:j, -16:].mean() < 0.27:
            continue
        pad = min(16, max(5, h))
        b = (max(0, x - pad), max(0, top + i - pad), x + w, y + h)
        left_edge, t, u, v = b
        if (diff[t:v, left_edge:u] > 12).mean() < 0.48:
            continue
        out.append(b)
    return out


def groups(diff, frames):
    g = np.zeros_like(diff, np.uint16)
    for i, f in enumerate(frames, 1):
        x, y, u, v = f.box
        if np.count_nonzero(g[y:v, x:u]) > 0.06 * (v - y) * (u - x):
            return
        g[y:v, x:u] = i
    near = cv2.dilate(g, np.ones((9, 9), np.uint8)) > 0
    m = ((diff > 39) & ~near).astype(np.uint8)
    if m.mean() > 0.17:
        return
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 6600:
        return
    contacts = frame_paths.contacts(frames, g, ids, stats, density=30)
    for k, ports in contacts.items():
        # A thin stripe of leftover border between adjacent panels can
        # touch both neighborhoods at the same point.
        ports = [p for p in ports if p[2] < 8.1]
        if len(ports) < 2:
            continue
        x, y, w, h, size = stats[k].tolist()
        if len(ports) > 17 or size > 16000 or w * h > 1150000:
            continue
        piece = (ids[y : y + h, x : x + w] == k).astype(np.uint8)
        yield piece, (x, y), ports


def spines(frames, m, offset, ports, incoming):
    """A set of aligned lateral strokes must attach to the same trunk.

    The entering face has to be a child of an independently observed fan.
    Test both orientations, including transposed charts.
    """
    choices = []
    for k, (i, p, d) in enumerate(ports):
        if i not in incoming:
            continue
        axis, sign = incoming[i]
        if sign * (center(frames[i].box)[axis] - p[axis]) >= 0:
            continue
        across = 1 - axis
        children = ports[:k] + ports[k + 1 :]
        levels = []
        for j, q, _ in children:
            if (q[axis] - p[axis]) * sign <= 22:
                break
            off = q[across] - p[across]
            delta = q[across] - center(frames[j].box)[across]
            if abs(off) > 12 and delta * off >= 0:
                break
            if abs(off) > 12:
                levels.append(q[axis])
        else:
            if len(levels) < 2 or max(levels) - min(levels) < 35:
                continue
            trunk = sorted(children, key=lambda e: abs(e[1][axis] - p[axis]))[-1][1]
            lo = np.array(p) - offset
            hi = lo.copy()
            hi[axis] = trunk[axis] - offset[axis]
            # A slight slope or two-pixel alignment error is common.
            best = False
            for drift in (0, 2, -2, 4, -4):
                end = hi.copy()
                end[across] += drift
                if frame_paths.direct(m, lo, end):
                    best = True
                    break
            if not best:
                continue
            paths = [shared_frames.path(m, offset, ports[k], v, axis) for v in children]
            if all(paths):
                choices.append(paths)
    return choices[0] if len(choices) == 1 else []


def trace(diff, frames):
    rows = []
    incoming = {}
    delayed = []
    for m, offset, ports in groups(diff, frames):
        if len(ports) == 2:
            if dist(ports[0][1], ports[1][1]) < 14:
                continue
            row = frame_paths.route(m, *ports, offset, frames)
            if row and row["straight"]:
                rows.append(row)
            continue
        links = shared_frames.branches(m, offset, frames, ports)
        if not links:
            delayed.append((m, offset, ports))
            continue
        for axis, sign, k in shared_frames.axes(frames, ports):
            if ports[k][0] != links[0]["a"]:
                continue
            for row in links:
                incoming[row["b"]] = (axis, sign)
        rows.extend(links)
    for part in delayed:
        rows.extend(spines(frames, *part, incoming))
    return rows, incoming


def structure(frames, rows, incoming):
    # When branches separate directly at the edge of a card they are
    # independent shafts. Require more than one visible fan in that case.
    if not incoming:
        fan = Counter()
        for row in rows:
            a, b = frames[row["a"]].box, frames[row["b"]].box
            for i, x, y in ((row["a"], a, b), (row["b"], b, a)):
                for axis in (0, 1):
                    if x[axis + 2] < y[axis]:
                        fan[i, axis, 1] += 1
                    if y[axis + 2] < x[axis]:
                        fan[i, axis, -1] += 1
        if len({i for (i, a, s), d in fan.items() if d >= 2}) < 2:
            return False
    # Require a tree as a veto only. A missing line can never be supplied
    # by the number of nodes in the structure.
    if not len(frames) - 2 <= len(rows) <= len(frames) - 1:
        return False
    roots = list(range(len(frames)))
    for r in rows:
        x, y = roots[r["a"]], roots[r["b"]]
        if x == y:
            return False
        roots = [x if i == y else i for i in roots]
    return True


def printed(frame, prior, words):
    inside = [v for v in prior if v.get("text") and frame.has(center(v["box"]))]
    inside.sort(key=lambda z: (z["box"][1], z["box"][0]))
    found = {}
    for k, v in enumerate(inside):
        parts = []
        for z in inside[k : k + 4]:
            if parts and z["box"][1] < parts[-1][3] - 0.25 * dimension(z["box"])[1]:
                break
            parts.append(z["box"])
            key = token(" ".join(w["text"] for w in inside[k : k + len(parts)]))
            if key in words:
                found[key] = list(union(parts))
    if len(found) != 1:
        return
    key, box = next(iter(found.items()))
    return dict(text=words[key], box=box, kind="visual", read="inside panel")


def resolve(rgb, lines, loose, subjects):
    if not 5 <= len(subjects) <= 48:
        return
    words = {token(w): w for w in subjects if token(w)}
    if len(words) != len(subjects):
        return
    diff = blocks.paper_difference(rgb)
    for detect in (shadows, faces):
        boxes = detect(diff)
        if not max(5, len(words) * 0.92) <= len(boxes) <= min(56, len(words) * 2.6):
            continue
        frames = [enclosures.rectangle(b) for b in boxes]
        rows, incoming = trace(diff, frames)
        if not structure(frames, rows, incoming):
            continue
        labels = [printed(f, lines + list(loose), words) for f in frames]
        impressions.verify(rgb, frames, labels, words, detect is shadows)
        distinct = {token(z["text"]) for z in labels if z}
        if len(distinct) < 0.7 * len(words) or sum(map(bool, labels)) < 0.63 * len(
            frames
        ):
            continue
        filled = [
            dict(
                z or dict(text=None, box=list(f.box)), role="node", surface=list(f.box)
            )
            for f, z in zip(frames, labels)
        ]
        for r in rows:
            r["surfaces"] = [list(frames[r[i]].box) for i in ("a", "b")]
        return sites.finalize(
            filled,
            rows,
            True,
            subjects,
            dict(convention="tiered panels", tested=len(rows), landmarks=len(frames)),
            len(rows) < len(frames) - 1,
        )
