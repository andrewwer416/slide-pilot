"""Recover exterior frames by locating evidence on all four sides."""

import cv2
import numpy as np


def _lines(diff, scale):
    gap = max(3, round(5 * scale))
    span = max(16, round(32 * scale))
    on = (diff > 22).astype(np.uint8)
    long = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((1, gap | 1), np.uint8))
    long = cv2.morphologyEx(long, cv2.MORPH_OPEN, np.ones((1, span | 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(long, 8)
    out = []
    for x, y, w, h, _ in stats[1:]:
        if h > 7 * scale or w > 330 * scale:
            continue
        z = diff[y : y + h, x : x + w]
        out.append((int(x), int(x + w), int(y + np.argmax(np.sum(z, axis=1)))))
    return sorted(out)


def _locate(g, i, start, stop, sign, pad):
    """Score parallel edges near the estimate and check exterior clutter."""
    q = max(1, i - pad)
    a = g[start + 2 : stop - 2, q : i + pad + 1]
    if a.size == 0:
        return i, 0.0, 1.0
    scores = (
        (a >= 5).mean(0) * 0.55
        + (a >= 25).mean(0) * 0.2
        + np.minimum(a / 105, 1).mean(0) * 0.25
    )
    best = int(np.argmax(scores - 0.015 * np.abs(np.arange(len(scores)) + q - i)))
    pos = q + best
    beyond = (
        g[start + 2 : stop - 2, max(0, pos - 5) : pos - 1]
        if sign < 0
        else g[start + 2 : stop - 2, pos + 2 : pos + 6]
    )
    return pos, scores[best], (beyond > 18).mean() if beyond.size else 1.0


def boxes(image):
    """Find rectangles from adjacent strong edges and two possibly faint edges."""
    if (
        image.mode != "RGB"
        or min(image.size) < 64
        or not 512 <= max(image.size) <= 2400
    ):
        return []
    s = max(image.size) / 1000
    a = np.asarray(image)
    tx = cv2.absdiff(a, np.roll(a, 1, axis=1)).max(2)
    ty = cv2.absdiff(a, np.roll(a, 1, axis=0)).max(2)
    xs = _lines(tx.T.copy(), s)
    ys = _lines(ty, s)
    if len(xs) + len(ys) > 500:
        return []
    pad = max(3, round(5 * s))
    found = {}
    for x, r, c in ys:
        for y, b, d in xs:
            if (
                min(abs(x - d), abs(r - d)) > pad
                or min(abs(y - c), abs(b - c)) > pad
                or not 0.4 < (r - x) / (b - y) < 4.2
            ):
                continue
            if (x, y, r, b) in found:
                continue
            sides = [
                _locate(g, j, i, k, di, pad)
                for g, j, i, k, di in [
                    (tx, x, y, b, -1),
                    (ty.T, y, x, r, -1),
                    (tx, r, y, b, 1),
                    (ty.T, b, x, r, 1),
                ]
            ]
            score = [m for _, m, _ in sides]
            if min(score) < 0.26 or sum(score) < 2.55:
                continue
            outside = [z for _, _, z in sides]
            if sum(outside) > 0.64 or max(outside) > 0.39:
                continue
            aa, bb, cc, dd = [v for v, _, _ in sides]
            if min(cc - aa, dd - bb) <= 8:
                continue
            inside = (tx[bb + 4 : dd - 4, aa + 4 : cc - 4] > 25).mean() + (
                ty[bb + 4 : dd - 4, aa + 4 : cc - 4] > 25
            ).mean()
            if inside < 0.06:
                continue
            found[aa, bb, cc, dd] = None

    def area(rect):
        x, y, r, b = rect
        return (r - x) * (b - y)

    # Give precedence to the full screenshot over a nested table or pane.
    out = []
    for x, y, r, b in sorted(found, key=area, reverse=True):
        if any(min(r, p) > max(x, i) and min(q, b) > max(y, j) for i, j, p, q in out):
            continue
        out.append((x, y, r, b))
    return out


def augment(image, nodes):
    """Extend boxes in place in a copy. Preserve IDs and flag nested fragments."""
    shape = image.size * 2
    out = list(nodes)
    candidates = boxes(image)
    taken = {n["id"] for n in nodes}
    for i, box in enumerate(candidates):
        x, y, r, b = box
        # A similarly sized object elsewhere helps distinguish a screen
        # frame from an accidental loop or a note across a connector.
        peer = any(
            (a, bb) != (x, y)
            and max(abs((c - a) / (r - x) - 1), abs((d - bb) / (b - y) - 1)) < 0.25
            for a, bb, c, d in candidates
        )
        if not peer:
            continue
        match = []
        for j, n in enumerate(out):
            if n.get("bare"):
                continue
            a, d, p, q = np.array(n["box"]) * shape
            overlap = max(0, min(r, p) - max(x, a)) * max(0, min(q, b) - max(y, d))
            if overlap > 0.5 * min((p - a) * (q - d), (r - x) * (b - y)):
                match.append((overlap, j))
        norm = [z / a for z, a in zip(box, shape)]
        if not match:
            name = "subject-" + str(i)
            while name in taken:
                name += "x"
            taken.add(name)
            out.append(dict(id=name, box=norm, context=norm, label="", bare=False))
            continue
        match.sort(key=lambda item: -item[0])
        j = match[0][1]
        before = out[j]
        current = np.array(before["box"]) * shape
        a, d, p, q = current
        if (p - a) * (q - d) > 0.96 * (r - x) * (b - y):
            continue
        context = before.get("context", before["box"])
        if before.get("label"):
            # Do not grow across the center of a known exterior caption.
            diff = (np.array(context) * shape - current) * [-1, -1, 1, 1]
            growth = (np.array(box) - current) * [-1, -1, 1, 1]
            if np.count_nonzero(diff > 5) == 1 and np.any(
                (diff > 5) & (growth > diff * 0.5)
            ):
                continue
        for _, k in match[1:]:
            out[k] = dict(out[k], bare=True, nested_in=before["id"])
        out[j] = dict(
            before,
            box=norm,
            context=[op(v, w) for op, v, w in zip([min, min, max, max], norm, context)],
        )
    return out


def external(nodes, paths):
    """Omit spurious links wholly contained within one recovered subject."""
    owner = {n["id"]: n.get("nested_in", n["id"]) for n in nodes}
    return [p for p in paths if owner.get(p["a"], p["a"]) != owner.get(p["b"], p["b"])]
