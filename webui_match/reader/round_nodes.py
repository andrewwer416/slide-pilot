"""Ground repeated round nodes before interpreting nearby text.

A table may repeat every name in a network. Its cells cannot substitute
for print in a node. Use the marker boundary as an independent reading
window. Work only on one repeated size with mostly unique inscriptions.
"""

from collections import Counter
from itertools import combinations
from math import dist
from statistics import median

import cv2
import numpy as np

from . import frame_paths, peer_read, sites
from .inventory import token
from .labels import center, dimension


def family(frames, n):
    if not 4 <= n <= 38:
        return []
    choices = [
        v
        for v in frames
        if v.shape == "oval"
        and min(dimension(v.box)) >= 36
        and max(dimension(v.box)) <= 228
    ]
    if not 0.76 * n <= len(choices) <= 1.66 * n:
        return []
    w, h = [median(dimension(v.box)[k] for v in choices) for k in (0, 1)]
    if not 0.80 <= w / h <= 1.25:
        return []
    subset = [
        v
        for v in choices
        if all(0.87 * r <= val <= 1.13 * r for val, r in zip(dimension(v.box), (w, h)))
    ]
    if not max(4, 0.82 * n) <= len(subset) <= min(38, 1.24 * n):
        return []
    return subset


def inside(rgb, f):
    x, y, u, v = f.box
    w, h = dimension(f.box)
    patch = rgb[y:v, x:u]
    mask = f.mask(max(3, round(min(w, h) * 0.08)))
    cells = patch[mask > 0]
    if len(cells) < 120:
        return
    paper = np.median(cells, axis=0)
    delta = np.max(abs(patch - paper), axis=2)
    text = (delta > 87) & (mask > 0)
    if not 0.015 < text.sum() / len(cells) < 0.48:
        return
    left_edge, t, a, b = cv2.boundingRect(text.astype(np.uint8))
    if (
        b < 0.18 * h
        or a < 3
        or abs(left_edge + a * 0.5 - w * 0.5) > 0.26 * w
        or abs(t + b * 0.5 - h * 0.5) > 0.23 * h
    ):
        return
    return [x + left_edge, y + t, x + left_edge + a, y + t + b]


def mixed(rgb, frames, n):
    """Find companions of hollow nodes with a reverse-video inscription.

    Use the observed diameter and printed centers as independent tests.
    A bullet or a disc in a photo does not complete the family.
    """
    from .enclosures import Frame

    if not 4 <= n <= 38:
        return []
    circles = [
        f
        for f in frames
        if f.shape == "oval"
        and min(dimension(f.box)) >= 36
        and max(dimension(f.box)) < 228
        and 0.81 <= dimension(f.box)[0] / dimension(f.box)[1] <= 1.22
    ]
    if not max(2, 0.4 * n) <= len(circles) < n:
        return []
    d = median(sum(dimension(c.box)) / 2 for c in circles)
    if max(abs(min(dimension(f.box)) - d) for f in circles) > 0.14 * d:
        return []

    def disk(size):
        width = 2 * round(size * d) + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = cv2.morphologyEx((gray < 149).astype(np.uint8), cv2.MORPH_CLOSE, disk(0.14))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(0.18))
    _, _, stats, _ = cv2.connectedComponentsWithStats(m)
    for x, y, w, h, area in stats.tolist()[1:]:
        if (
            not 0.91 * d <= min(w, h) <= max(w, h) <= 1.21 * d
            or not 0.71 <= area / w / h <= 0.85
        ):
            continue
        r = round((min(w, h) + d) * 0.25)
        cx, cy = x + w // 2, y + h // 2
        if min(cx, cy, gray.shape[1] - cx, len(gray) - cy) <= r:
            continue
        if any(dist(center(c.box), (cx, cy)) < 1.04 * d for c in circles):
            continue
        cir = cv2.ellipse2Poly((cx, cy), (r, r), 0, 0, 360, 6).reshape(-1, 1, 2)
        f = Frame((cx - r, cy - r, cx + r + 1, cy + r + 1), cir, "oval", 1.0)
        if inside(rgb, f) and np.median(gray[y : y + h, x : x + w]) < 130:
            circles.append(f)
    return circles if len(circles) == n else []


def subscript(rgb, box):
    """Find the relative baseline in a two-glyph crop, allowing the
    antialiasing of the stems to touch at a narrow saddle.
    """
    x, y, u, v = box
    img = cv2.cvtColor(rgb[y:v, x:u], cv2.COLOR_RGB2GRAY)
    h, w = img.shape
    if min(h, w) < 8 or not 0.58 <= w / h <= 1.98:
        return
    ink = (img < 122).astype(np.uint8)
    lo, hi = round(0.42 * w), round(0.69 * w)
    k = lo + int(ink[:, lo:hi].sum(axis=0).argmin())
    if ink[:, k].sum() > 0.21 * h:
        return
    left, right = ink[:, :k], ink[:, k:]
    _, a, _, head = cv2.boundingRect(left)
    _, b, _, foot = cv2.boundingRect(right)
    if (
        not 0.47 * head <= foot <= 1.14 * head
        or b - a < 0.18 * head
        or b + foot - a - head < 0.12 * head
    ):
        return
    contour, tree = cv2.findContours(right, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    ring = tree is not None and any(
        p[3] >= 0 and cv2.contourArea(c) > foot * foot * 0.064
        for c, p in zip(contour, tree[0])
    )
    return foot, b + foot - a - head, ring


def indices(rgb, crops, proposals, words):
    """A lowered o can be a zero only within an observed numbered
    family. Never invent a new index or infer one by its position.
    """
    from . import second_read

    if not 4 <= len(words) <= 24:
        return
    if not all(
        len(k) == 2 and k[0].isascii() and k[0].isalpha() and k[1].isdigit()
        for k in words
    ):
        return
    repair = {}
    for i, b in crops.items():
        if i in proposals:
            continue
        votes = Counter(s for s, p in second_read.read(rgb, b))
        if not votes:
            continue
        text, n = votes.most_common(1)[0]
        if n < 5 or len(text) != 2:
            continue
        if text in words:
            proposals[i] = dict(
                text=words[text], box=b, kind="visual", read="local code"
            )
        elif text[1] == "o" and text[0] + "0" in words:
            repair[i] = text[0]
    for i, prefix in repair.items():
        parts = subscript(rgb, crops[i])
        if not parts or not parts[2]:
            continue
        evidence = set()
        for j, r in proposals.items():
            key = token(r["text"])
            if j not in crops or not key.startswith(prefix):
                continue
            other = subscript(rgb, crops[j])
            if other and all(
                abs(a - b) <= max(2, 0.18 * a) for a, b in zip(parts[:2], other[:2])
            ):
                evidence.add(key)
        if len(evidence) >= 2:
            proposals[i] = dict(
                text=words[prefix + "0"],
                box=crops[i],
                kind="visual",
                read="round subscript",
            )


def bind(rgb, frames, lines, words):
    proposals = {}
    crops = {}
    for i, frame in enumerate(frames):
        local = [
            v
            for v in lines
            if token(v.get("text") or "") in words
            and frame.has(center(v["box"]))
            and dimension(v["box"])[0] <= dimension(frame.box)[0] * 1.08
        ]
        chip = inside(rgb, frame)
        if chip:
            crops[i] = chip
        if len(local) == 1:
            proposals[i] = local[0]
    if len(crops) < 0.74 * len(frames):
        return []
    typed = peer_read.label_sheet(rgb, list(crops.values()), words, lines)
    disputed = set()
    for i, text in zip(crops, typed):
        if not text or token(text) not in words:
            continue
        other = proposals.get(i)
        if other and token(other["text"]) != token(text):
            proposals.pop(i)
            disputed.add(i)
            continue
        proposals[i] = dict(
            box=crops[i],
            text=words[token(text)],
            read="inside repeated marker",
            kind="visual",
        )
    indices(
        rgb, {k: b for k, b in crops.items() if k not in disputed}, proposals, words
    )
    # A single digit in an isolated window may be hard for a text-line
    # detector. Only use an exact, repeated reading in a numeric family.
    if all(k.isascii() and k.isdecimal() and len(k) <= 4 for k in words):
        from . import second_read

        for i, b in crops.items():
            if i in proposals or i in disputed:
                continue
            votes = Counter(t for t, _ in second_read.read(rgb, b))
            if len(votes) != 1:
                continue
            key = next(iter(votes))
            if key not in words or votes[key] < 5:
                continue
            proposals[i] = dict(
                box=b, text=words[key], kind="visual", read="local numeral"
            )
    active = {token(t["text"]) for t in proposals.values()}
    if len(active) != len(proposals) or len(active) < 0.73 * max(
        len(words), len(frames)
    ):
        return []
    return [
        dict(
            proposals.get(i, dict(text=None, box=list(f.box))),
            role="node",
            surface=list(f.box),
        )
        for i, f in enumerate(frames)
    ]


def radial(rgb, frames, rows):
    """Test both borders for an uninterrupted radial line missed when
    several shafts touched. Each intervening circle occludes the path.
    """
    dark = ((rgb.max(axis=2) < 206) & (np.ptp(rgb, axis=2) < 64)).astype(np.uint8)
    for f in frames:
        cv2.fillConvexPoly(dark, f.hull, 0)
    band = cv2.dilate(dark, np.ones((3, 3), np.uint8))
    seen = {tuple(sorted([r["a"], r["b"]])) for r in rows}
    centers = np.asarray([center(f.box) for f in frames])
    for i, j in combinations(range(len(frames)), 2):
        if (i, j) in seen:
            continue
        p, q = centers[i], centers[j]
        if dist(p, q) < 20:
            continue
        axis = (q - p) / dist(p, q)
        a = p + axis * (max(dimension(frames[i].box)) * 0.5 + 1)
        b = q - axis * (max(dimension(frames[j].box)) * 0.5 + 1)
        if (b - a) @ axis < 24:
            continue
        pts = np.rint(np.linspace(a, b, 1 + round(dist(a, b)))).astype(int)
        x, y = pts.T
        if not band[y, x].all() or dark[y, x].mean() < 0.81:
            continue
        if dark[y[:6], x[:6]].sum() < 4 or dark[y[-6:], x[-6:]].sum() < 4:
            continue
        path = pts[[0, -1]].tolist()
        yield dict(
            a=i,
            b=j,
            ends=path,
            path=[path],
            straight=True,
            flares=[False, False],
            native=False,
            stage="radial",
            support=["node centers", "continuous ink", "two contacts"],
            reason="matched",
            surfaces=[list(frames[k].box) for k in (i, j)],
            joints=[],
            sockets=[None, None],
        )


def separate(rgb, rows):
    """Do not count the antialiased rim of a gray highlight twice.

    Parallel links with a visible gap or two dark centers remain distinct.
    A rim must be pale relative to the real stroke and uninterruptedly
    joined to it across the full interior of the route.
    """
    drop = set()
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if not a["straight"] or not b["straight"]:
            continue
        if (a["a"], a["b"]) != (b["a"], b["b"]):
            continue
        if max(dist(x, y) for x, y in zip(a["ends"], b["ends"])) > 32:
            continue
        p, q = (np.linspace(*v["ends"], 36)[5:-5] for v in (a, b))
        x, y = np.rint(np.linspace(p, q, 38)).astype(int).transpose(2, 0, 1)
        light = rgb[y, x].mean(axis=2)
        if np.quantile(light, 0.96) > 214:
            continue
        u, v = [np.median(a.min(axis=0)) for a in (light[:12], light[-12:])]
        if min(u, v) < 115 and max(u, v) > 136 and abs(u - v) > 58:
            drop.add(i if u > v else j)
    return [v for i, v in enumerate(rows) if i not in drop]


def resolve(rgb, frames, lines, loose, subjects):
    circles = family(frames, len(subjects))
    if not circles:
        return
    words = {token(s): s for s in subjects if token(s)}
    if len(words) != len(subjects):
        return
    groups = frame_paths.trace(rgb, circles)
    rows = [v for layer, ports, links in groups if layer == "tone" for v in links]
    if len(rows) < max(3, 0.50 * len(circles)):
        return
    more = list(radial(rgb, circles, rows))
    for layer, ports, links in groups:
        if layer != "tone":
            # A highlight must coincide with a measured black shaft.
            # Separated parallel arrows may have distinct meanings.
            for mark in links:
                scale = min(min(dimension(circles[mark[k]].box)) for k in ("a", "b"))
                if not any(same_line(mark, r, scale) for r in rows):
                    return
        elif len(ports) > 2 and not links:
            ids = {p[0] for p in ports}
            joined = [(r["a"], r["b"]) for r in more if {r["a"], r["b"]} <= ids]
            if {i for pair in joined for i in pair} != ids:
                return
    rows = separate(rgb, rows + more)
    if not 0.68 * len(circles) <= len(rows) <= 3.2 * len(circles):
        return
    if sum(v["straight"] for v in rows) < 0.89 * len(rows):
        return
    reached = {r[k] for r in rows for k in ("a", "b")}
    if len(reached) < 0.79 * len(circles):
        return
    sites_ = bind(rgb, circles, lines + loose, words)
    if not sites_:
        return
    return sites.finalize(
        sites_,
        rows,
        True,
        subjects,
        dict(convention="repeated circles", tested=len(rows), landmarks=len(sites_)),
    )


def same_line(mark, stroke, scale):
    if {mark["a"], mark["b"]} != {stroke["a"], stroke["b"]}:
        return False
    if not (mark["straight"] and stroke["straight"]):
        return False
    x, y = np.asarray(stroke["ends"])
    axis = (y - x) / max(1, dist(x, y))
    deviation = np.abs((np.asarray(mark["ends"]) - x) @ [-axis[1], axis[0]])
    return max(deviation) < min(16, scale * 0.12)
