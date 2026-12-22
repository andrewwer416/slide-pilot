"""Separate illustrated objects, printed captions and arrow shafts by color.

The layout is learned from this page. A pictogram and its caption form one
possible contact. Competing labels, unrelated strokes and missing pictures
are retained as reasons to abstain. Never infer a connection from proximity
of two subjects alone.
"""

from collections import Counter
from math import dist
from statistics import median

import cv2
import numpy as np

from . import blocks, landmarks, ridges, sites
from .inventory import token
from .labels import box_dist, center, dimension, union


def pictures(rgb, ink, h, boxes):
    # Group nearby parts of a drawing after removing its caption and lines.
    base = (blocks.paper_difference(rgb) > 66).astype(np.uint8)
    base = cv2.subtract(base, cv2.dilate(ink, np.ones((3, 3), np.uint8)))
    for x, y, u, v in boxes:
        base[max(0, y - 3) : v + 3, max(0, x - 3) : u + 3] = 0
    size = round(0.56 * h) | 1
    merged = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(merged)
    return [
        (x, y, x + w, y + t)
        for x, y, w, t, n in stats.tolist()[1:]
        if min(w, t) > h * 0.79
        and max(w, t) > h * 1.5
        and n / (h * h) >= 1.15
        and n < 0.13 * ink.size
    ]


def text_boxes(ink, h, lines):
    mask = np.zeros(ink.shape, np.uint8)
    for a, b, r, _, _, f in lines:
        p, q = [tuple(np.rint(i).astype(int)) for i in (a, b)]
        cv2.line(mask, p, q, 1, round(r) + 3)
        for x, unit, v in ((a, b - a, f), (b, a - b, f[::-1])):
            index = np.argmax(v[: min(round(4 * r), len(v) // 2)])
            if v[index] < max(6, r * 1.45):
                continue
            point = x + unit * (index / (len(v) - 1))
            cv2.circle(
                mask, tuple(np.rint(point).astype(int)), round(0.81 * v[index]), 1, -1
            )
    text = ink & (1 - mask)
    body = cv2.morphologyEx(
        text,
        cv2.MORPH_CLOSE,
        np.ones((round(0.32 * h) | 1, round(0.48 * h) | 1), np.uint8),
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(body)
    return [
        [x, y, x + u, y + v]
        for x, y, u, v, n in stats.tolist()[1:]
        if h * 0.54 <= v < h * 1.6 and u > h * 0.75 and n > h * h * 0.47
    ]


def adjacent(a, b, h):
    x, y = center(a)
    u, v = center(b)
    if abs(v - y) < 0.35 * h:
        return 0 <= b[0] - a[2] < 0.91 * h
    return (
        0 <= b[1] - a[3] < 0.80 * h
        and abs(x - u) < max(dimension(a)[0], dimension(b)[0]) * 0.45
    )


def phrases(rgb, boxes, words, h, prior, shapes=()):
    """Join adjacent tokens only when the result has independent support."""
    from . import unlisted

    chips = landmarks.glyph_readings(rgb, boxes)
    readings = {}
    for i, (box, guesses) in enumerate(zip(boxes, chips)):
        exact = landmarks.choice(guesses, words)
        if exact:
            readings[i] = (words[exact], True)
            continue
        agg = Counter()
        repeated = {}
        for s, conf in guesses:
            key = token(s)
            if not key or not conf or min(conf) < 0.52:
                continue
            agg[key] += 1
            if key not in repeated or min(conf) > repeated[key][1]:
                repeated[key] = (s, min(conf))
        if not agg:
            continue
        k, count = agg.most_common(1)[0]
        text, quality = repeated[k]
        if quality < 0.75 or count < 2:
            continue
        votes = [v for v in prior if token(v["text"]) == k]
        local = [v for v in votes if box_dist(box, center(v["box"])) < h * 0.48]
        if len(local) == 1:
            text = local[0]["text"]
        # A repeated word across several two-line captions can corroborate
        # two confident readings at this site. Never borrow the other box.
        reused = (
            quality > 0.96
            and count >= 2
            and len(k) >= 5
            and any(unlisted.nearby(v) for v in votes)
        )
        readings[i] = (text, bool(local) or reused or count >= 3 and quality > 0.92)
    found = {}

    def add(ixs):
        label = " ".join(readings[i][0] for i in ixs)
        k = token(label)
        box = union([boxes[i] for i in ixs])
        if k in words or (all(readings[i][1] for i in ixs) and len(k) >= 3):
            found[ixs] = dict(
                box=list(box),
                text=words.get(k, label),
                role="node",
                kind="visual",
                read="isolated caption",
            )
        if len(ixs) == 4 or len(found) > 120:
            return
        for i in readings:
            if i in ixs or not adjacent(box, boxes[i], h):
                continue
            if not any(key.startswith(k + token(readings[i][0])) for key in words):
                # Continue a multi-line caption when both words are clear,
                # on separate baselines and neither is independently named.
                if (
                    k in words
                    or token(readings[i][0]) in words
                    or len(ixs) > 1
                    or boxes[i][1] < box[3]
                    or min(dimension(box)[0], dimension(boxes[i])[0]) < 1.35 * h
                ):
                    continue
            add(ixs + (i,))

    for i in readings:
        add((i,))
    # A previous crop covering the entire phrase can rescue a low confidence
    # character. Match the extent of that print, not the whole nearby image.
    for line in prior:
        k = token(line["text"])
        if k not in words and not unlisted.nearby(line):
            continue
        ids = tuple(
            i for i, b in enumerate(boxes) if box_dist(line["box"], center(b)) < 0.2 * h
        )
        if not 1 <= len(ids) <= 4:
            continue
        b = union([boxes[i] for i in ids])
        if max(abs(x - y) for x, y in zip(b, line["box"])) > h * 0.48:
            continue
        if any(set(ixs) == set(ids) for ixs in found):
            continue
        if any(j in readings and token(readings[j][0]) not in k for j in ids):
            continue
        if k not in words:
            # Do not combine adjacent independent captions just because a
            # coarser OCR window spanned them. Confirm both outside words.
            if len(ids) < 2 or any(
                token(readings[i][0]) in words for i in ids if i in readings
            ):
                continue
            variants = [
                {
                    token(s)
                    for s, conf in chips[i]
                    if conf and min(conf) > 0.78 and token(s)
                }
                for i in ids
            ]
            if not all(variants):
                continue
            joined = {""}
            for choices in variants:
                joined = {a + v for a in joined for v in choices if k.startswith(a + v)}
            if k not in joined:
                continue
            if max(boxes[j][0] - boxes[i][2] for i, j in zip(ids, ids[1:])) > 0.84 * h:
                continue
            # Two different pictures aligned with separate portions of this
            # print rule out a joint caption, even for unlisted subjects.
            if not shapes:
                continue
            aligned = {
                tuple(s)
                for s in shapes
                for i in ids
                for sign in (1, -1)
                if relative(s, boxes[i], sign, h) is not None
            }
            if len(aligned) != 1 or not any(
                relative(next(iter(aligned)), b, sg, h) is not None for sg in (-1, 1)
            ):
                continue
        found[ids] = dict(
            box=list(b),
            text=words.get(k, line["text"]),
            role="node",
            kind="visual",
            read="caption location",
        )
    return [
        ln
        for ids, ln in found.items()
        if not any(set(ids) < set(rest) for rest in found)
    ]


def relative(plat, box, sign, h):
    x, _ = center(plat)
    u, _ = center(box)
    left, width = dimension(plat)[0], dimension(box)[0]
    gap = box[1] - plat[3] if sign > 0 else plat[1] - box[3]
    if not -0.88 * h < gap < 1.8 * h or abs(x - u) > 0.45 * max(width, left):
        return
    return abs(gap) / h + 0.85 * abs(x - u) / max(width, left)


def regions(shapes, names, h):
    """Estimate the side of the picture carrying its name, including a test
    for the opposite convention. Require a one-to-one local registration."""
    viable = []
    for sign in (1, -1):
        costs = {}
        for i, a in enumerate(shapes):
            for j, b in enumerate(names):
                d = relative(a, b["box"], sign, h)
                if d is not None:
                    costs[i, j] = d
        assignments = {}
        for (i, j), cost in costs.items():
            if any(
                other < cost + 0.18
                for (p, q), other in costs.items()
                if ((p == i) ^ (q == j))
            ):
                continue
            assignments[i] = j
        viable.append(assignments)
    best, other = sorted(viable, key=len, reverse=True)
    if len(best) < max(4, len(other) + 2, 0.69 * max(len(names), len(shapes))):
        return
    return [
        dict(
            names[best[i]] if i in best else dict(text=None, box=list(b), role="node"),
            picture=list(b),
            surface=list(union([b, names[best[i]]["box"]]) if i in best else b),
        )
        for i, b in enumerate(shapes)
    ]


def scores(names, p, q, h):
    """Only extrapolate the last short approach, never an entire route."""
    unit = (p - q) / dist(p, q)
    choices = []
    for i, word in enumerate(names):
        b = word["picture"], word["box"]

        def distance(point):
            return min(box_dist(a, point) for a in b)

        gap = distance(p)
        if gap > h * 1.5:
            continue
        ahead = min(distance(p + unit * d * h) for d in (0.20, 0.62, 1.0, 1.42))
        if ahead > 0.78 * h:
            continue
        choices.append(((gap + 0.72 * ahead) / h, i))
    return sorted(choices)


def owner(options):
    if not options or options[0][0] > 1.58:
        return
    if len(options) > 1 and options[1][0] - options[0][0] < 0.38:
        return
    return options[0][1]


def routes(lines, names, h):
    rows = []
    typical = median(r for _, _, r, *_ in lines)
    for p, q, r, _, _, f in lines:
        if not 0.60 * typical < r < 1.57 * typical:
            continue
        heads = [ridges.headscore(v, r) for v in (f, f[::-1])]
        if not max(heads):
            continue
        i = owner(scores(names, p, q, h))
        j = owner(scores(names, q, p, h))
        if i is None or j is None or i == j:
            continue
        points = np.rint([p, q]).astype(int).tolist()
        if heads[0] > heads[1]:
            i, j = j, i
            points.reverse()
            heads.reverse()
        rows.append(
            dict(
                a=i,
                b=j,
                ends=points,
                path=[points],
                joints=[],
                sockets=[None, None],
                native=False,
                reason="matched",
                support=["ink width", "arrowhead", "picture captions"],
                stage="illustrated arrows",
                head_evidence=heads,
                surfaces=[names[t]["surface"] for t in (i, j)],
            )
        )
    return rows


def scale(lines, rgb):
    heights = [
        dimension(v["box"])[1]
        for v in lines
        if 0.005 * len(rgb) < dimension(v["box"])[1] < 0.05 * len(rgb)
    ]
    if len(heights) >= 3:
        return median(heights)


def resolve(rgb, lines, loose, subjects, session=None):
    words = {token(v): v for v in subjects if token(v) not in ("", "?", "-")}
    if not 5 <= len(words) == len(subjects) <= 38:
        return
    h = scale(lines, rgb)
    if h is None:
        return
    from . import picture_paths

    measured = picture_paths.resolve(rgb, lines, words, subjects, h, session)
    if measured:
        return measured
    for hue, m in ridges.inks(rgb):
        if m.mean() < 0.005 or m.mean() > 0.15:
            continue
        # Require repeated ink in the printed labels, not a lone decorative
        # color. Avoid searching thousands of paths in an arbitrary image.
        used = sum(
            m[y:v, x:u].mean() > 0.082
            for x, y, u, v in (z["box"] for z in lines)
            if x < u and y < v
        )
        if used < max(3, 0.4 * len(lines)):
            continue
        paths = list(ridges.strokes(m))
        if not max(4, 0.68 * len(lines)) <= len(paths) <= min(100, 4 * len(words)):
            continue
        boxes = text_boxes(m, h, paths)
        if not 0.75 * len(words) <= len(boxes) <= min(56, len(words) * 3.4):
            continue
        shapes = pictures(rgb, m, h, boxes)
        if not 0.81 * len(words) <= len(shapes) <= min(46, len(words) * 1.67):
            continue
        labels = phrases(rgb, boxes, words, h, lines + loose, shapes)
        faces = regions(shapes, labels, h)
        if not faces:
            continue
        shown = [token(z["text"]) for z in faces if z["text"]]
        if len(set(shown) & words.keys()) < 0.74 * len(words) or len(set(shown)) != len(
            shown
        ):
            continue
        rows = routes(paths, faces, h)
        if len(rows) < max(0.75 * len(paths), len(faces) * 0.67):
            continue
        if len({x for z in rows for x in (z["a"], z["b"])}) < len(faces) * 0.76:
            continue
        return sites.finalize(
            faces,
            rows,
            True,
            subjects,
            dict(
                convention="illustrated arrows",
                tested=len(paths),
                landmarks=len(faces),
                zoom=len(boxes),
                hue=int(hue),
            ),
            uncertain=len(rows) < len(paths),
        )
