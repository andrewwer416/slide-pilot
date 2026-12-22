"""Verify relations inside paired enclosures using the actual line pixels."""

from itertools import combinations
from statistics import median

import cv2
import numpy as np

from . import blocks, enclosures, landmarks, peer_read, reader, ribbons, sites
from .inventory import token
from .labels import center, dimension


def letters(rgb, frame, *, texture=False):
    x, y, u, v = frame.box
    w, h = dimension(frame.box)
    if min(w, h) < 46:
        return []
    mask = frame.mask(max(2, round(min(w, h) * 0.02)))
    region = rgb[y:v, x:u].astype(np.int16)
    interior = region[mask != 0]
    if len(interior) < 30:
        return []
    paper = np.median(interior[::5], axis=0)
    if paper.mean() >= 144:
        difference = (paper - region) / np.maximum(paper, 65)
    else:
        difference = (region - paper) / np.maximum(255 - paper, 65)
    # Remove colored insets and edge-touching marks entering the border.
    strength = difference.mean(axis=2) * 0.58 + difference.min(axis=2) * 0.42
    if texture:
        strength = np.max(np.abs(region - paper), axis=2) / 206.0
    raw = ((strength > 0.35) & (mask > 0)).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(raw)
    if n > 220:
        return []
    rim = cv2.erode(mask, np.ones((3, 3), np.uint8), borderValue=0)
    touch = np.unique(ids[rim == 0])
    usable = stats[:, cv2.CC_STAT_AREA] > 7
    usable[touch] = False
    usable[0] = False
    text = usable[ids]
    results = []
    rows = np.count_nonzero(text, axis=1) >= 2
    closed = cv2.morphologyEx(
        rows.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)
    ).reshape(-1)
    for a, b in blocks.groups(closed):
        if b - a < 9 or b - a > h * 0.38:
            continue
        ys, xs = np.nonzero(text[a:b])
        if len(xs) < 17:
            continue
        left_edge, r = int(xs.min()), int(xs.max()) + 1
        if abs((left_edge + r) * 0.5 - w / 2) > 0.29 * w:
            continue
        results.append([left_edge + x, a + y, r + x, b + y])
    return results


def centered(rgb, frame):
    """Separate isolated glyphs from notes encircling or crossing a list.

    Require multiple independent glyphs in a narrow column. Leave touching
    letters and multi-character words for the usual word reader.
    """
    x, y, u, v = frame.box
    w, h = dimension(frame.box)
    if w < 60 or h < 2.05 * w:
        return []
    paper = rgb[y:v, x:u].astype(np.int16)
    inside = frame.mask(max(2, round(w * 0.04)))
    samples = paper[inside != 0]
    if not len(samples):
        return []
    bg = np.median(samples[::5], axis=0)
    raw = ((abs(paper - bg).max(axis=2) > 68) & (inside > 0)).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(raw)
    if n > 220:
        return []
    result = []
    for left_edge, t, a, d, mass in stats.tolist()[1:]:
        if abs(left_edge + a * 0.5 - w * 0.5) > 0.115 * w or d < max(10, w * 0.114):
            continue
        if d > min(0.71 * w, 0.32 * h) or not 0.19 * d <= a <= 1.44 * d:
            continue
        if not 0.125 * a * d <= mass <= 0.92 * a * d:
            continue
        result.append([x + left_edge, y + t, x + left_edge + a, y + t + d])
    return result


def ovals(rgb, surfaces, count, reader=letters):
    prospects = []
    for f in surfaces:
        w, h = dimension(f.box)
        if f.shape != "oval" or h <= max(w, 98):
            continue
        boxes = reader(rgb, f)
        if not 2 <= len(boxes) <= 32:
            continue
        typical = median(dimension(b)[1] for b in boxes)
        if not all(0.56 * typical <= dimension(b)[1] <= typical * 1.65 for b in boxes):
            continue
        if min(np.diff([center(b)[1] for b in boxes])) < 1.23 * typical:
            continue
        prospects.append((f.box, boxes))
    for (p, a), (q, b) in combinations(sorted(prospects), 2):
        if not count * 0.91 <= len(a) + len(b) <= min(32, count * 1.6):
            continue
        if q[0] - p[2] < 25:
            continue
        if min(p[3], q[3]) - max(p[1], q[1]) < 0.77 * max(
            dimension(p)[1], dimension(q)[1]
        ):
            continue
        yield a, b


def boundaries(rgb):
    high = np.max(rgb, axis=2)
    low = np.min(rgb, axis=2)
    h, w = high.shape
    for m in (high - low > 88, high < 125):
        tall = cv2.morphologyEx(
            m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((max(5, h // 32), 1), np.uint8)
        )
        tall = cv2.morphologyEx(
            tall, cv2.MORPH_OPEN, np.ones((max(32, h // 4), 1), np.uint8)
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(tall)
        bars = [
            (x, y, x + a, y + b)
            for x, y, a, b, _ in stats.tolist()[1:]
            if 2 <= a < 0.06 * b
        ]
        if len(bars) > 9:
            continue
        for p, q in combinations(sorted(bars), 2):
            if q[0] - p[2] < w * 0.1:
                continue
            if min(p[3], q[3]) - max(p[1], q[1]) < 0.81 * max(
                dimension(p)[1], dimension(q)[1]
            ):
                continue
            yield p, q


def outside(rgb, count):
    def strip(x, y, u, v):
        points = np.array([[x, y], [u - 1, y], [u - 1, v - 1], [x, v - 1]], np.int32)[
            :, None, :
        ]
        return letters(
            rgb, enclosures.Frame((x, y, u, v), points, "rectangle", 1), texture=True
        )

    for p, q in boundaries(rgb):
        width = round(min((q[0] - p[2]) * 0.69, dimension(p)[1] * 0.38))
        pad = round(0.12 * dimension(p)[1])
        if min(p[0], rgb.shape[1] - q[2], width) < 49:
            continue
        a = strip(max(0, p[0] - width), p[1], p[0] - 1, min(len(rgb), p[3] + pad))
        b = strip(
            q[2] + 1, q[1], min(rgb.shape[1], q[2] + width), min(len(rgb), q[3] + pad)
        )
        if min(len(a), len(b)) < 2 or not count <= len(a) + len(b) <= min(
            32, count * 1.6
        ):
            continue
        heights = [dimension(box)[1] for box in a + b]
        if max(heights) > min(heights) * 2.1:
            continue
        yield a, b


def read(session, rgb, a, b, words, prior):
    """Keep identity per printed site, even if a name occurs on both sides."""
    boxes = a + b
    names = peer_read.label_sheet(rgb, a, words, prior) + peer_read.label_sheet(
        rgb, b, words, prior
    )
    peer_read.reconstruct(rgb, boxes, names, words)
    pending = [i for i, k in enumerate(names) if not k]
    if len(pending) > 15:
        return
    uncertain = set(pending)
    if pending and len(session.calls) < 31:
        crops = [landmarks.local(rgb, boxes[i], 0.28) for i in pending]
        for i, w in zip(pending, reader.transcribe(session, crops)):
            k = token(w)
            if w.strip() not in ("", "?"):
                uncertain.discard(i)
            if k in words:
                names[i] = words[k]
    local = set()
    if all(k.isascii() and k.isdecimal() and len(k) <= 5 for k in words):
        from . import second_read

        for i in pending:
            if names[i] or i not in uncertain:
                continue
            readings = [s for s, _ in second_read.read(rgb, boxes[i])]
            if len(readings) < 5 or len(set(readings)) != 1 or readings[0] not in words:
                continue
            names[i] = words[readings[0]]
            local.add(i)
    return [
        dict(
            text=k,
            box=box,
            kind="visual",
            read="local numeral"
            if i in local
            else "transcribe"
            if i in pending
            else "zoom",
        )
        for i, (k, box) in enumerate(zip(names, boxes))
    ], len(pending)


def open_side(rgb, box, left):
    """A missing path alone does not establish a blank. Inspect the approach."""
    x, y, u, v = box
    h = v - y
    length = round(h * 1.45)
    a, b = (u + 2, u + length) if left else (x - length, x - 2)
    if a < 0 or b >= rgb.shape[1]:
        return False
    data = rgb[max(0, y - h // 4) : v + h // 4, a:b]
    if data.size < 100:
        return False
    median_color = np.median(data.reshape(-1, 3), axis=0)
    printed = np.max(np.abs(data - median_color), axis=2) > 45
    return bool(printed.mean() < 0.012 and np.max(printed.mean(axis=1)) < 0.20)


def finish(rgb, lines, edges, split, groups, requested, network, open_lists=False):
    sides = (list(range(split)), list(range(split, len(lines))))
    known = [
        {token(lines[i]["text"]) for i in ids if lines[i]["text"]} for ids in sides
    ]
    want = [{token(v) for v in g} for g in groups]
    read = sum(bool(v["text"]) for v in lines)
    if sum(map(len, known)) != read or read < len(lines) * 0.60:
        return
    if len(set.union(*want) & set.union(*known)) < 0.60 * len(set.union(*want)):
        return
    if network:
        if len(set.union(*known)) != read:
            return
        left = True
        for row in lines:
            row["role"] = "node"
    else:

        def compatible(order):
            return all(len(s & t) >= max(1, 0.64 * len(t)) for s, t in zip(order, want))

        left = compatible(known)
        if left == compatible(known[::-1]):
            # The drawing alone cannot decide which role the user named.
            return dict(
                state="unresolved",
                pairs=[],
                rows=[],
                unplaced=[],
                lines=[v for v in lines if v["text"]],
                incomplete=True,
                reason="Ambiguous list orientation",
            )
        for i, line in enumerate(lines):
            line["role"] = "item" if (i < split) == left else "dest"
    options = {}
    for i, j, obs in edges:
        if not left:
            i, j = j, i
            obs = dict(obs, ends=obs["ends"][::-1], curve=obs["curve"][::-1])
        row = landmarks.witness(i, j, obs)
        row.update(path=[obs["curve"]], stage="measured list strokes")
        options.setdefault((i, j), row)
    rows = list(options.values())
    if not network:
        assignments = []
        for i in sides[0 if left else 1]:
            hits = [r for r in rows if r["a"] == i]
            if len(hits) == 1:
                assignments.append(hits[0])
            else:
                reason = (
                    "conflict"
                    if hits
                    else "unconnected"
                    if not open_lists and open_side(rgb, lines[i]["box"], left)
                    else "ambiguous"
                )
                assignments.append(dict(a=i, b=None, reason=reason))
        rows = assignments
    return sites.finalize(
        lines,
        rows,
        network,
        [w for g in groups for w in g],
        dict(
            landmarks=len(lines),
            tested=len(edges),
            convention="paired lists",
            zoom=len(lines),
            requested=requested,
        ),
    )


def resolve(session, rgb, observations, network=False, surfaces=None, prior=()):
    groups = [observations] if network else observations
    count = sum(map(len, groups))
    if count < 3 or count > 32 or min(map(len, groups)) < 1:
        return
    words = {token(w): w for g in groups for w in g if token(w) not in ("", "?", "-")}
    if sum(len(set(map(token, g))) for g in groups) != count:
        return
    if surfaces is None:
        surfaces = enclosures.find(rgb)
    variants = list(ovals(rgb, surfaces, count))
    if not variants:
        variants = list(ovals(rgb, surfaces, count, centered))
    if not variants and count >= 5:
        variants = inset_variants(rgb, surfaces, count)
    enclosure = bool(variants)
    if not variants and count >= 5:
        variants = list(outside(rgb, count))
    if not variants and len(words) == count:
        from . import alignment

        open_lists = alignment.find(rgb, words, prior)
        if open_lists:
            lines, edges, split = open_lists
            result = finish(
                rgb, lines, edges, split, groups, 0, network, open_lists=True
            )
            if result and result.get("inspection"):
                result["inspection"].update(convention="open lists", zoom=0)
            return result
    if len(variants) != 1:
        return
    a, b = variants[0]
    edges = ribbons.search(rgb, a, b)
    if len(a) >= 3 and len(b) >= 3 and len({i for i, j, o in edges}) < len(a):
        from . import alignment

        straight = alignment.crossing(rgb, a, b, edges)
        if straight:
            same = {(i, j) for i, j, o in edges}
            alternative = {(i, j) for i, j, o in straight}
            if not same or len(same & alternative) >= min(2, len(same)):
                edges.extend(v for v in straight if v[:2] not in same)
    if (
        enclosure
        and count >= 5
        and len({i for pair in edges for i in pair[:2]}) < count
    ):
        edges.extend(ribbons.enclosed(rgb, a, b, edges))
    if len(edges) < max(1, min(len(a), len(b)) * 0.5):
        return
    readout = read(session, rgb, a, b, words, prior)
    if not readout:
        return
    lines, requested = readout
    return finish(rgb, lines, edges, len(a), groups, requested, network)


def inset_variants(rgb, surfaces, count):
    """Re-scan inside the two enclosures. A line may touch an outline
    without touching its own label. Avoid counting stray arrow pixels
    and leave the outside captions for the ordinary text reader.
    """

    def crops(group):
        stacks = []
        for f in group:
            w, h = dimension(f.box)
            if w < 58 or h < 1.22 * w:
                continue
            boxes = inset(rgb, f)
            if not 1 <= len(boxes) <= 28:
                continue
            typical = median(dimension(b)[1] for b in boxes)
            if any(
                not 0.60 * typical <= dimension(b)[1] <= 1.65 * typical for b in boxes
            ):
                continue
            if any(v[1] - u[3] < 0.29 * typical for u, v in zip(boxes, boxes[1:])):
                continue
            stacks.append((f.box, boxes, typical))
        for (p, a, x), (q, b, y) in combinations(sorted(stacks), 2):
            if p[2] + 18 > q[0] or not 0.59 <= x / y <= 1.7:
                continue
            if len(a) + len(b) != count or max(len(a), len(b)) < 3:
                continue
            if min(p[3], q[3]) - max(p[1], q[1]) < 0.74 * max(
                dimension(p)[1], dimension(q)[1]
            ):
                continue
            yield a, b

    common = list(crops(surfaces))
    if common:
        return common
    return list(crops(pale(rgb)))


def pale(rgb):
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = (raw < 239).astype(np.uint8)
    m = cv2.morphologyEx(
        border, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(contours) > 5200:
        return
    for c, p in zip(contours, hier[0]):
        if p[3] < 0:
            continue
        left_edge, t, w, h = cv2.boundingRect(c)
        if not 90 <= w < h or w * h > 0.4 * m.size:
            continue
        hull = cv2.convexHull(c)
        if cv2.contourArea(hull) < 0.8 * w * h or cv2.contourArea(c) < 0.58 * w * h:
            continue
        yield enclosures.Frame(
            (left_edge, t, left_edge + w, t + h), hull, "rectangle", 1.0
        )


def inset(rgb, frame):
    x, y, u, v = frame.box
    w, h = dimension(frame.box)
    x += round(0.23 * w)
    u -= round(0.23 * w)
    gray = cv2.cvtColor(rgb[y:v, x:u], cv2.COLOR_RGB2GRAY)
    m = (gray < 180).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    clean = np.zeros(n, bool)
    for i, (left_edge, t, c, d, area) in enumerate(stats.tolist()[1:], 1):
        if not 0.016 * w <= d <= 0.52 * w or d >= h * 0.35 or c > 0.50 * w:
            continue
        if min(left_edge, t, m.shape[1] - left_edge - c, m.shape[0] - t - d) < 1:
            continue
        if area >= 6:
            clean[i] = True
    text = clean[ids]
    rows = text.sum(axis=1) >= 1
    out = []
    for t, b in blocks.groups(rows):
        yy, xx = np.where(text[t:b])
        if b - t < 8 or xx.max() - xx.min() < 3:
            continue
        if abs((xx.max() + xx.min()) * 0.5 - 0.5 * (u - x)) > 0.18 * w:
            continue
        out.append([int(i) for i in (x + xx.min(), y + t, x + xx.max() + 1, y + b)])
    return out
