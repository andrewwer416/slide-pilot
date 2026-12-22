"""Calibrate caption placement from the other pictures on this page.

An image may be directly between two captions. Compare the side, spacing,
alignment and scale across independent image/text pairs before resolving
the ambiguity. No subject semantics or proposed destinations are involved.
"""

from statistics import median

from .labels import area, center, cover, dimension


def placement(box, caption):
    width, height = dimension(box)
    if min(width, height) < 30 or max(width, height) > 445:
        return
    x, y = center(box)
    u, v = center(caption)
    cw, ch = dimension(caption)
    if min(cw, ch) < 6 or height < 1.35 * ch:
        return
    dx, dy = u - x, v - y
    if abs(dy) > (height + ch) / 2 - 5 and abs(dx) < 0.47 * width:
        axis, side = 1, 1 if dy > 0 else -1
        along = abs(dy) - (height + ch) / 2
        offset = dx / width
    elif abs(dx) > (width + cw) / 2 - 5 and abs(dy) < 0.47 * height:
        axis, side = 0, 1 if dx > 0 else -1
        along = abs(dx) - (width + cw) / 2
        offset = dy / height
    else:
        return
    if along > min(56, 2.1 * ch):
        return
    return (width, height, axis, side, along, offset)


def costs(candidates, lines):
    """Return cost adjustments only for a clear repeated pattern."""
    if len(candidates) > 520 or len(lines) < 4:
        return {}
    eligible = []
    for idx, (score, price, frame, j, agreement) in enumerate(candidates):
        if agreement < 2 and frame.get("border", 0) < 0.59:
            continue
        if price > 88:
            continue
        box = frame["box"]
        details = placement(box, lines[j]["box"])
        if details is None:
            continue
        if any(
            box[0] + 2 < center(line["box"])[0] < box[2] - 2
            and box[1] + 2 < center(line["box"])[1] < box[3] - 2
            for i, line in enumerate(lines)
            if i != j
        ):
            continue
        role = lines[j].get("role")
        eligible.append((idx, j, role, box, details))
    votes = {}
    for idx, j, role, box, (w, h, axis, side, gap, offset) in eligible:
        neighbors = {}
        for _, peer, kind, other, (u, v, d, k, s, a) in eligible:
            if peer == j or kind != role or (axis, side) != (d, k):
                continue
            if abs(w - u) > 0.16 * w or abs(h - v) > 0.18 * h:
                continue
            if abs(gap - s) > 11 or abs(offset - a) > 0.43:
                continue
            if area(cover(box, other)) > 0.18 * min(area(box), area(other)):
                continue
            quality = (
                abs(w - u) / w + abs(h - v) / h + abs(gap - s) / 26 + abs(offset - a)
            )
            if peer not in neighbors or quality < neighbors[peer][0]:
                neighbors[peer] = (quality, other, s)
        if len(neighbors) < 3:
            continue
        support = []
        for quality, other, s in sorted(neighbors.values()):
            if any(
                area(cover(other, b)) > 0.18 * min(area(b), area(other))
                for _, b, _ in support
            ):
                continue
            support.append((quality, other, s))
        if len(support) < 3:
            continue
        typical = median(s for _, _, s in support)
        # When multiple shifts appear plausible, prefer the close, repeated
        # arrangement. A row of photographs can support a one-place shift.
        if typical > max(18, min(w, h) * 0.23) or abs(gap - typical) > 8:
            continue
        votes[idx] = (len(support), median(q for q, _, _ in support), gap, axis, side)
    if not votes:
        return {}
    result = {}
    for i, (n, quality, gap, axis, side) in votes.items():
        if quality > 0.57:
            continue
        j = candidates[i][3]
        if any(
            candidates[k][3] == j
            and (axis, side) != (d, a)
            and m >= n - 1
            and err <= quality + 0.15
            and s < gap + 6
            for k, (m, err, s, d, a) in votes.items()
        ):
            continue
        result[id(candidates[i])] = -43 - min(n - 3, 4) * 4
    return result
