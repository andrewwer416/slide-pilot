"""Look for bounded, distinct diagram subjects without requiring a photo texture."""

import cv2
import numpy as np


def edges(image):
    data = np.asarray(image)
    # Max across color channels retains boundaries with equal luminance.
    return cv2.morphologyEx(data, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(
        axis=2
    )


def panels(image):
    """Candidates from closed outlines or densely textured blocks, including cards."""
    w, h = image.size
    size = max(image.size)
    e = edges(image)
    data = np.asarray(image, dtype=np.int16)
    radius = max(2, round(size * 0.0025))
    k = np.ones((radius * 2 + 1,) * 2, np.uint8)
    boxes = set()
    for level in (30, 66):
        strong = (e >= level).astype(np.uint8)
        # Eliminate narrow connecting lines, retain filled thumbnails. Include
        # enclosed holes to detect rounded frames with quiet interiors.
        close = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, k)
        thick = cv2.morphologyEx(
            close, cv2.MORPH_OPEN, np.ones((radius * 4 + 1,) * 2, np.uint8)
        )
        for mask in (strong, thick):
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                x, y, a, b = cv2.boundingRect(c)
                if (
                    min(a, b) < size * 0.032
                    or a > size * 0.34
                    or b > size * 0.29
                    or not 0.36 < a / b < 4.8
                ):
                    continue
                if x < 2 or y < 2 or x + a > w - 2 or y + b > h - 2:
                    continue
                if cv2.contourArea(c) < 0.73 * a * b:
                    continue
                if len(boxes) > 160:
                    return []
                boxes.add((x, y, x + a, y + b))
    out = []
    for x, y, r, b in sorted(boxes, key=lambda z: (-(z[2] - z[0]) * (z[3] - z[1]), z)):
        if any(min(r, q) > max(x, u) and min(b, s) > max(y, v) for u, v, q, s in out):
            continue

        # Measure contrast along each side and immediately outside that same side.
        def contrast(g, left, top, right, bottom):
            margin = max(3, round((bottom - top) * 0.12))
            z = g[top + margin : bottom - margin, :]
            return [
                float(
                    np.mean(
                        np.max(z[:, max(0, L - radius) : L + radius + 1], axis=1) > 24
                    )
                )
                for L in (left, right - 1)
            ]

        scores = contrast(e, x, y, r, b) + contrast(e.T, y, x, b, r)
        if min(scores) < 0.45 or sum(scores) < 3.12:
            continue
        # Rectangular loops formed by crossed connectors have neither
        # interior detail nor a fill distinct from the local background.
        pad = max(4, 2 * radius)
        content = e[y + pad : b - pad, x + pad : r - pad]
        if content.size == 0:
            continue
        if np.mean(content >= 30) < 0.035:

            def separate(grid, left, top, right, bottom):
                strip = grid[top + pad : bottom - pad]
                return [
                    np.median(
                        np.max(
                            np.abs(strip[:, edge + pad] - strip[:, edge - pad]), axis=1
                        )
                    )
                    > 23
                    for edge in (left, right - 1)
                    if pad <= edge < grid.shape[1] - pad
                ]

            if (
                sum(
                    separate(data, x, y, r, b)
                    + separate(data.transpose(1, 0, 2), y, x, b, r)
                )
                < 3
            ):
                continue
        out.append((x, y, r, b))
    return [tuple(float(v) / d for v, d in zip(box, image.size * 2)) for box in out]


def isolated(image, boxes):
    # Adjacent cells and chart bars also have strong contours. An unconnected
    # interior with essentially no room for an entering stroke is not a subject.
    pad = max(image.size) * 0.008
    xy = [tuple(v * d for v, d in zip(box, image.size * 2)) for box in boxes]
    return [
        box
        for i, box in enumerate(boxes)
        if all(
            i == j or max(x - xy[i][2], y - xy[i][3], xy[i][0] - r, xy[i][1] - b) > pad
            for j, (x, y, r, b) in enumerate(xy)
        )
    ]


def extend(nodes, boxes):
    """Add distinct closed shapes and never overwrite existing source boxes."""
    result = list(nodes)
    ids = {n["id"] for n in nodes}
    for i, box in enumerate(boxes):
        x, y, r, b = box

        def intersects(q):
            a, v, c, d = q
            return min(c, r) > max(a, x) and min(b, d) > max(y, v)

        if any(intersects(n["box"]) for n in result if not n.get("bare")):
            continue
        uid = f"frame-{i}"
        while uid in ids:
            uid += "x"
        result.append(
            dict(id=uid, box=list(box), context=list(box), label="", bare=False)
        )
        ids.add(uid)
    return result


def inside(image, nodes, observations, audit, original=()):
    """Read a centered, internal card caption only with two supporting views."""
    from collections import Counter

    from slide_core import normalized_phrase

    from . import captions

    prior = {n["id"]: n for n in original}
    result = []
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    for n in nodes:
        known = prior.get(n["id"], {}).get("label", "")
        if n.get("bare"):
            result.append(n)
            continue
        x, y, r, b = (v * d for v, d in zip(n["box"], image.size * 2))
        sx, sy = r - x, b - y
        votes = []
        for view in observations:
            candidates = []
            for quad, text, confidence in view:
                if (
                    confidence < 0.9
                    or len(text) > 80
                    or len(normalized_phrase(text)) < 2
                ):
                    continue
                X, Y = zip(*quad)
                if min(X) < x - 1 or max(X) > r + 1 or min(Y) < y - 1 or max(Y) > b + 1:
                    continue
                if (
                    abs((min(X) + max(X) - x - r) / 2) > 0.20 * sx
                    or abs((min(Y) + max(Y) - y - b) / 2) > 0.26 * sy
                ):
                    continue
                if max(Y) - min(Y) < 0.15 * sy:
                    continue
                candidates.append((quad, text, confidence, max(Y) - min(Y)))
            if len(candidates) == 1:
                votes.append(candidates[0])
        if len(votes) >= 2:
            options = votes
            votes = [o[1] for o in options]
            label, count = Counter(votes).most_common(1)[0]
            supported = (
                known
                and sum(normalized_phrase(t) == normalized_phrase(known) for t in votes)
                >= 2
            )
            # For an existing name, allow spacing recovery only when the
            # original word characters are unchanged in the centered reads.
            same = (
                n["label"]
                and sum(captions.clean(t) == captions.clean(n["label"]) for t in votes)
                >= 2
            )
            if supported or same or (count >= 2 and not n["label"] and not known):
                if supported:
                    label = known
                elif same:
                    label = n["label"]
                if (
                    any(t.isdigit() for t in label)
                    and len(normalized_phrase(label).split()) == 1
                ):
                    api = captions.verifier()
                    if api is not None:
                        with api:
                            checked = captions.choose(label, options, bgr, api, {})
                        if captions.clean(label) == captions.clean(checked):
                            label = checked
                if label == n["label"]:
                    result.append(n)
                    continue
                audit.append(
                    dict(
                        node=n["id"],
                        after=label,
                        before=n["label"],
                        method="centered text",
                        rapid=votes,
                        box=list(n["box"]),
                    )
                )
                n = dict(n, label=label, context=list(n["box"]))
        result.append(n)
    return result
