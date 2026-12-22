"""Read a group of named panels in their own coordinate frames.

A table, legend or paragraph can repeat every name on a slide. Anchor a
title inside the actual node, keeping identical inscriptions at distinct
positions. A junction and an elbow have different physical tests.
"""

from collections import Counter
from math import dist

import cv2
import numpy as np

from . import (
    blocks,
    labels,
    second_read,
    shared_frames,
    sites,
    tiers,
)
from . import enclosures as en
from .inventory import token
from .labels import center, dimension, union


def inside(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cs, hierarchy = cv2.findContours(
        cv2.compare(gray, 149, cv2.CMP_LT), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(cs) > 12500:
        return []
    out = []
    for c, p in zip(cs, hierarchy[0]):
        if p[3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not 32 <= min(w, h) <= max(w, h) <= 910 or not 0.64 < w / h < 8:
            continue
        if cv2.contourArea(c) < 0.70 * w * h:
            continue
        outline = cv2.convexHull(c)
        if cv2.contourArea(outline) < 0.875 * w * h:
            continue
        out.append(en.Frame((x, y, x + w, y + h), outline, "rectangle", 1.0))
    return sorted(out, key=lambda f: (f.box[1], f.box[0]))


def join(main, secondary):
    faces = list(main)
    for f in secondary:
        if not any(o.has(center(f.box)) or f.has(center(o.box)) for o in faces):
            faces.append(f)
    return faces


def unique_groups(rgb, names):
    holes = inside(rgb)
    panels = [
        en.rectangle(v)
        for v in tiers.faces(blocks.paper_difference(rgb))
        if dimension(v)[0] < 1000
    ]
    colored = en.colored(rgb)
    known = set()
    for kind, frames in [
        ("mixed", join(panels, holes)),
        ("tint", colored),
        ("hollow", holes),
        ("panels", panels),
    ]:
        if not max(3, len(names) - 2) <= len(frames) <= min(35, len(names) * 2.6):
            continue
        boxes = tuple(v.box for v in frames)
        if boxes in known:
            continue
        known.add(boxes)
        yield kind, frames


def fields(rgb, rect):
    x, y, u, v = rect
    w, h = dimension(rect)
    pad = max(4, round(0.055 * min(w, h)))
    # Robust to gradients on buttons and shadows at the right and bottom.
    x += pad
    y += pad
    u -= pad
    v -= pad
    sample = rgb[y:v, x:u].astype(np.int16)
    paper = np.median(sample[::4, ::4].reshape(-1, 3), axis=0).astype(np.int16)
    # Choose the ink channel with the largest local contrast.
    diff = abs(sample - paper).max(axis=2)
    peak = np.percentile(diff, 93)
    if peak < 58 and np.percentile(diff, 99.6) < 76:
        return
    m = (diff > min(115, max(58, 0.50 * peak))).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 640:
        return
    bad = {0}
    for i, (left_edge, t, a, b, s) in enumerate(stats.tolist()[1:], 1):
        if (
            a > 0.87 * w
            or b > 0.77 * h
            or s < 7
            or (not min(left_edge, t) or left_edge + a >= u - x or t + b >= v - y)
            and (
                left_edge + a * 0.5 < 0.09 * w
                or left_edge + a * 0.5 > 0.82 * w
                or t + b * 0.5 < 0.09 * h
                or t + b * 0.5 > 0.82 * h
            )
        ):
            bad.add(i)
    m[np.isin(ids, list(bad))] = 0
    axis = cv2.morphologyEx(
        (m.sum(axis=1) >= max(2, 0.014 * w)).astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 1), np.uint8),
    ).ravel()
    for t, b in blocks.groups(axis):
        if b - t < 8 or b - t > 0.82 * h:
            continue
        ys, xs = np.where(m[t:b])
        left_edge, r = int(xs.min()), int(xs.max()) + 1
        if r - left_edge < 4 or abs((left_edge + r) * 0.5 - 0.5 * (u - x)) > 0.24 * w:
            continue
        yield [x + left_edge, y + t, x + r, y + b]


def masked(rgb, p):
    x, y, u, v = p
    h = v - y
    buff = round(0.61 * h)
    roi = rgb[max(0, y - buff) : v + buff, max(0, x - buff) : u + buff]
    dx = x - max(0, x - buff)
    dy = y - max(0, y - buff)
    backup = np.concatenate(
        (roi[: max(1, dy - 1)].reshape(-1, 3), roi[dy + h + 1 :].reshape(-1, 3))
    )
    paper = np.median(backup, axis=0)
    signal = abs(roi - paper).max(axis=2)
    hi = np.percentile(signal[dy : dy + h, dx : dx + u - x], 91)
    clean = 255 - np.clip((signal - 25) * (255.0 / max(46, hi - 25)), 0, 255).astype(
        np.uint8
    )
    return second_read.read(
        cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB), [dx, dy, dx + u - x, dy + h]
    )


def local_name(rgb, frame, prior, words, limit):
    crops = list(fields(rgb, frame.box))
    local = [
        z
        for z in prior
        if z.get("text")
        and frame.has(center(z["box"]))
        and dimension(z["box"])[0] < dimension(frame.box)[0] * 1.04
    ]
    candidate = tiers.printed(frame, local, {token(t): t for t in words.values()})
    if not crops:
        if candidate and len(local) == 1:
            x, y, u, v = candidate["box"]
            region = rgb[y:v, x:u]
            if (
                region.size
                and np.percentile(np.ptp(region.astype(np.float32), axis=0), 75) > 48
            ):
                return candidate
        return
    if len(crops) > 4 or max(dimension(b)[1] for b in crops) > 134:
        return
    box = list(union(crops))
    if len(crops) > 1 and any(
        b[1] - a[3] > max(dimension(a)[1], dimension(b)[1])
        for a, b in zip(crops, crops[1:])
    ):
        return
    if candidate and len(local) == 1 and len(crops) == 1:
        # A single complete name in the actual panel is sufficient.
        b = candidate["box"]
        overlap = labels.area(labels.cover(box, b))
        if overlap > 0.78 * labels.area(box) and overlap > 0.60 * labels.area(b):
            return candidate
    if not limit or limit[0] < len(crops):
        return
    limit[0] -= len(crops)
    votes = [Counter(s for s, _ in masked(rgb, b)) for b in crops]
    if not all(votes):
        return
    best = [v.most_common(1)[0] for v in votes]
    if any(n < 5 or not s for s, n in best):
        return
    key = "".join(s for s, n in best)
    reading = words.get(key)
    if reading:
        if candidate and len(crops) == 1 and candidate["text"] != reading:
            return
        return dict(
            text=reading,
            box=box,
            kind="visual",
            read="panel lettering",
            baselines=len(crops),
        )
    if len(key) < 8 or not key.isalpha() or any(n < 6 for _, n in best):
        return
    # Do not silently replace a slide's spelling with a more familiar
    # one. A repeated reading may preserve a single transposition only
    # when both the original and contrast crops agree in every view.
    near = [
        k
        for k in words
        if len(k) == len(key) and sum(a != b for a, b in zip(k, key)) == 2
    ]
    if len(near) != 1:
        return
    k = near[0]
    i, j = [i for i, (a, b) in enumerate(zip(k, key)) if a != b]
    if j != i + 1 or k[i : j + 1] != key[i : j + 1][::-1]:
        return
    spelling = list(words[k])
    indexes = [i for i, c in enumerate(spelling) if c.isascii() and c.isalnum()]
    if indexes[j] != indexes[i] + 1:
        return
    if limit[0] < len(crops):
        return
    limit[0] -= len(crops)
    for b, (s, _) in zip(crops, best):
        if sum(t == s for t, _ in second_read.read(rgb, b)) < 6:
            return
    left_key, r = indexes[i], indexes[j]
    spelling[left_key], spelling[r] = spelling[r], spelling[left_key]
    return dict(
        text="".join(spelling),
        overview=words[k],
        box=box,
        kind="visual",
        read="local spelling",
        baselines=len(crops),
    )


def names_at(rgb, frames, prior, words, limit):
    data = [local_name(rgb, f, prior, words, limit) for f in frames]
    return [
        dict(z or dict(text=None, box=list(f.box)), role="node", surface=list(f.box))
        for z, f in zip(data, frames)
    ]


def outside_title(frames, lines, words):
    """Consider one unboxed root only when it is read on this slide.
    A heading must then pass the same attachment test as a panel.
    """
    elsewhere = []
    for v in lines:
        if second_read.cleaned(v.get("text") or "") not in words:
            continue
        if any(f.has(center(v["box"])) for f in frames):
            continue
        elsewhere.append(v)
    return elsewhere[0] if len(elsewhere) == 1 else None


def registers(frames, axis):
    """Consecutive cells with a shared outer border form one possible panel."""
    groups = []
    t = 1 - axis
    for f in sorted(frames, key=lambda f: f.box[axis]):
        if f.shape != "rectangle":
            continue
        for chain in groups:
            b = chain[-1].box
            if abs(f.box[axis] - b[axis + 2]) > 5:
                continue
            if max(abs(f.box[j] - b[j]) for j in (t, t + 2)) > 5:
                continue
            chain.append(f)
            break
        else:
            groups.append([f])
    return [group for group in groups if len(group) >= 2]


def in_register(frames, lines, subjects):
    """Keep only repeated grids with a unique, consistent name slot."""
    for axis in (1, 0):
        groups = registers(frames, axis)
        if len(groups) != len(subjects):
            continue
        panels = [en.rectangle(union([f.box for f in group])) for group in groups]
        result = shared_frames.registration(panels, lines, subjects)
        if not result or result[-1]:
            continue
        by_id = {id(f): group for f, group in zip(panels, groups)}
        fields, names, _ = result
        slots = [
            [i for i, b in enumerate(by_id[id(f)]) if b.has(center(name["box"]))]
            for f, name in zip(fields, names)
        ]
        if len(slots[0]) != 1 or any(indices != slots[0] for indices in slots):
            continue
        if any(
            labels.area(labels.cover(f.box, g.box))
            for i, f in enumerate(fields)
            for g in fields[:i]
        ):
            continue
        yield fields, names


def divided(rgb, surfaces, lines, subjects):
    """Read node inscriptions separately from dates, costs or other metadata."""
    if not 4 <= len(subjects) <= 34 or len(surfaces) < 2 * len(subjects):
        return
    from . import panel_paths

    for frames, names in in_register(surfaces, lines, subjects):
        groups = []
        for kind, label, ink, _ in panel_paths.channels(rgb, frames):
            rows = panel_paths.forward(label, ink, frames)
            if rows:
                groups.append(rows)
        if len(groups) != 1:
            continue
        (rows,) = groups
        reached = {v[k] for v in rows for k in ("a", "b")}
        captions = [
            dict(name, surface=list(f.box), role="node")
            for name, f in zip(names, frames)
        ]
        return sites.finalize(
            captions,
            rows,
            True,
            subjects,
            dict(convention="divided panels", tested=len(rows), landmarks=len(frames)),
            len(reached) < len(frames),
        )


def physical_rows(rgb, frames):
    from . import panel_paths

    choices = []
    isolated = []
    layers = []
    for kind, label, ink, pigment in panel_paths.channels(rgb, frames):
        raw = panel_paths.route(rgb, frames, kind, label, ink, pigment)
        unique = {}
        conflict = False
        for r in raw:
            key = tuple(sorted([r["a"], r["b"]]))
            if key in unique:
                prev = unique[key]
                ends = r["ends"] if prev["a"] == r["a"] else r["ends"][::-1]
                if max(dist(p, q) for p, q in zip(prev["ends"], ends)) > 20:
                    conflict = True
                    break
                continue
            unique[key] = r
        if conflict:
            continue
        if len(unique) == 1 and kind == "color":
            isolated.append(next(iter(unique.values())))
        elif len(unique) >= 2:
            layers.append((label, list(unique.values()), ink, pigment))
    for label, rows, ink, pigment in layers:
        if pigment is not None and isolated:
            rows = panel_paths.secondary(
                rgb, frames, label, rows, ink, pigment, isolated
            )
        unique = {tuple(sorted([v["a"], v["b"]])) for v in rows}
        if not 0.40 * len(frames) <= len(rows) <= len(frames) * 3.4:
            continue
        reached = {v[k] for v in rows for k in ("a", "b")}
        if len(reached) < max(3, len(frames) - 2):
            continue
        rank = (
            len(reached),
            len(unique),
            sum(any(v.get("flares", [])) for v in rows),
            -sum(bool(r.get("bridges")) for r in rows),
        )
        choices.append((rank, rows, unique))
    if not choices:
        return []
    # We cannot collapse two distinct edge sets because they happen
    # to connect the same number of nodes.
    _, rows, chosen = max(choices, key=lambda it: it[0])
    if any(other - chosen for _, _, other in choices):
        return []
    return rows


def resolve(rgb, lines, loose, subjects):
    if not 4 <= len(subjects) <= 30:
        return
    words = {second_read.cleaned(w): w for w in subjects}
    if not all(words) or len(words) != len(subjects):
        return
    if any(w.strip().startswith(("-", "+", "−")) for w in subjects):
        return
    if any(not all(c.isascii() or c in "’‘“”–" for c in w) for w in subjects):
        return
    limit = [44]
    plans = sorted(
        unique_groups(rgb, subjects), key=lambda pair: abs(len(pair[1]) - len(words))
    )
    for kind, frames in plans:
        if any(
            labels.area(labels.cover(f.box, g.box))
            > 0.06 * min(labels.area(f.box), labels.area(g.box))
            for i, f in enumerate(frames)
            for g in frames[:i]
        ):
            continue
        bare = (
            outside_title(frames, lines, words)
            if len(frames) + 1 == len(words)
            else None
        )
        if bare:
            x, y, u, v = bare["box"]
            if min(x, y, rgb.shape[1] - u, len(rgb) - v) < 6:
                continue
            frames = frames + [en.rectangle((x - 5, y - 5, u + 5, v + 5))]
        if len(frames) < len(words):
            continue
        rows = physical_rows(rgb, frames)
        if not rows:
            continue
        if bare and not any(len(frames) - 1 in (v["a"], v["b"]) for v in rows):
            continue
        captions = names_at(rgb, frames, lines + list(loose), words, limit)
        if not all(v["text"] for v in captions):
            continue
        known = {second_read.cleaned(v.get("overview", v["text"])) for v in captions}
        if known != set(words):
            continue
        # Repeated titles need the same printed content, not two weak
        # matches to a common substring or a heading in a distant table.
        if any(
            v["text"] != z["text"] and token(v["text"]) == token(z["text"])
            for i, v in enumerate(captions)
            for z in captions[:i]
        ):
            continue
        uncertain = len({v[k] for v in rows for k in ("a", "b")}) < len(captions)
        return sites.finalize(
            captions,
            rows,
            True,
            subjects,
            dict(
                convention="panel inscriptions",
                tested=len(rows),
                landmarks=len(frames),
                crops=44 - limit[0],
                surface=kind,
            ),
            uncertain,
        )
