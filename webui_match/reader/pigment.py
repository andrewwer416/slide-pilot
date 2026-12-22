"""Verify colored runs directly between distinct object boundaries.

Use separate pigment components as independent observations. Membership in a
color family cannot connect endpoints on disconnected pieces. Cut out each
object before searching for routes, and only allow exchanges at marked joins.
"""

from math import dist

import cv2
import numpy as np


def samples(rgb, wire, blocked, ridge, words):
    allowed = (
        (blocked == 0)
        & (ridge >= 12)
        & (
            ((wire > 4) & ((words < 155) | (wire >= 153)))
            | ((ridge > 47) & (words < 225))
        )
    )
    y, x = np.nonzero(allowed)
    if not 300 <= len(x) <= 190000:
        return
    pixels = rgb[y, x].astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[y, x, 0].astype(np.int16)
    chroma = np.ptp(pixels, axis=1)
    core = (wire[y, x] > 156) & (ridge[y, x] > 50) & (words[y, x] < 101)
    if np.sum(core) < 190:
        return
    # Sample the actual ink on the slide. JPEG and partial coverage pull
    # thinner wires toward the lightness of the background.
    counts = np.bincount(hue[core & (chroma >= 32)], minlength=180)
    floor = max(80, 0.013 * counts.sum())
    groups = []
    for _ in range(14):
        scores = sum(np.roll(counts, i) for i in range(-3, 4))
        peak = int(np.argmax(scores))
        if scores[peak] < floor:
            break
        delta = np.abs(np.arange(180) - peak)
        counts[np.minimum(delta, 180 - delta) <= 9] = 0
        d = np.abs(hue - peak)
        band = np.minimum(d, 180 - d)
        idx = core & (chroma >= 28) & (band <= 4)
        if idx.sum() < 0.75 * floor:
            continue
        ref = np.median(pixels[idx], axis=0)
        groups.append((peak, ref, idx.sum()))
    if len(groups) < 2:
        return
    for light in (True, False):
        lum = pixels.mean(1)
        idx = core & (chroma < 36) & ((lum > 190) if light else (lum < 74))
        if idx.sum() >= floor:
            groups.append((181 + int(light), np.median(pixels[idx], axis=0), idx.sum()))
    # Choose among the sampled colors. Leave low contrast pixels undecided.
    best = np.full(len(x), 10, np.float32)
    ranks = np.full(len(x), -1, np.int32)
    for k, (key, ref, n) in enumerate(groups):
        error = np.abs(pixels - ref).max(1)
        if key > 180:
            values = error / 109 + chroma / 60
        else:
            dh = abs(hue - key)
            values = error / 115 + np.minimum(dh, 180 - dh) / 12
            values[chroma < 16] = 10
        better = values < best
        best[better] = values[better]
        ranks[better] = k
    for k, (key, ref, n) in enumerate(groups):
        use = (ranks == k) & (best <= 1.28)
        if use.sum() < 100:
            continue
        yield key, ref.astype(int).tolist(), x[use], y[use], best[use]


def hits(x, y, objects, limit=16):
    found = {}
    for ob in objects:
        box = ob["box"]
        a, b, c, d = box
        active = (x > a - limit) & (x < c + limit) & (y > b - limit) & (y < d + limit)
        if active.sum() < 3:
            continue
        u, v = x[active], y[active]
        gap = np.hypot(
            np.maximum(0, np.maximum(a - u, u - c)),
            np.maximum(0, np.maximum(b - v, v - d)),
        )
        m = gap.min()
        sel = gap <= m + 3
        if m > 13 or sum(sel) < 2:
            continue
        pts = np.column_stack([u[sel], v[sel]])
        if np.ptp(pts, axis=0).max() > 35:
            found[ob["id"]] = None
            continue
        mid = np.median(pts, axis=0)
        pt = pts[np.argmin(np.linalg.norm(pts - mid, axis=1))]
        found[ob["id"]] = (pt.tolist(), float(m))
    return found


def line(data, p, q):
    """Follow high support between contacts. Expanding the search corridor
    must not move its center into the empty strip between parallel wires."""
    import heapq

    weight, w = data
    origin = int(p[1] // 2) * w + int(p[0] // 2)
    dest = int(q[1] // 2) * w + int(q[0] // 2)
    if origin not in weight or dest not in weight or origin == dest:
        return
    prev = {}
    best = {origin: 0.0}
    queue = [(0.0, origin, -1)]
    offsets = (
        (-w, 1),
        (-1, 1),
        (w, 1),
        (1, 1),
        (-w + 1, 1.414),
        (w + 1, 1.414),
        (w - 1, 1.414),
        (-w - 1, 1.414),
    )
    while queue:
        cost, u, last = heapq.heappop(queue)
        if u in prev:
            continue
        prev[u] = last
        if u == dest:
            path = [q]
            while u != -1:
                path.append([2 * (u % w), 2 * (u // w)])
                u = prev[u]
            path[1] = q
            path[-1] = p
            return path[::-1]
        for delta, d in offsets:
            v = u + delta
            if v in prev:
                continue
            penalty = weight.get(v)
            if not penalty:
                continue
            value = cost + d * penalty
            if value < best.get(v, float("inf")):
                best[v] = value
                heapq.heappush(queue, (value, v, u))


def corridor(mask, marked):
    h, w = mask.shape
    if mask.size > 5000000:
        return
    a, b = (h + 1) // 2, (w + 1) // 2
    m = np.zeros((a * 2, b * 2), np.uint8)
    m[:h, :w] = mask
    n = m.reshape(a, 2, b, 2).max((1, 3))
    yy, xx = np.nonzero(n)
    if not 10 < len(xx) < 38000:
        return
    m[:h, :w] = marked
    evidence = m.reshape(a, 2, b, 2).sum(axis=(1, 3))
    d = cv2.distanceTransform((evidence == 0).astype(np.uint8), cv2.DIST_L2, 3)
    costs = 1 + np.square(d[yy, xx]) * 7 - 0.16 * evidence[yy, xx]
    return dict(zip((yy * b + xx).tolist(), costs.tolist())), b


def spans(on):
    return np.diff(np.r_[-1, np.nonzero(on)[0], len(on)]) - 1


def assessment(curve, mask, rich, wire, contrast=None):
    path = cv2.approxPolyDP(np.int32(curve), 1.15, False).reshape(-1, 2)
    pts = np.concatenate(
        [
            np.linspace(p, q, max(1, round(dist(p, q))), endpoint=False)
            for p, q in zip(path, path[1:])
        ]
    )
    x, y = np.int32(np.rint(pts)).T
    active = mask[y, x] > 0
    meaningful = rich[y, x] > 0
    strong = wire[y, x] >= 83
    raw = meaningful if contrast is None else (contrast[y, x] > 19)
    low = spans(raw)
    spaces = low[low >= 4]
    worst = int(np.max(low))
    repeat = bool(
        len(spaces) >= 4
        and np.percentile(spaces, 75) * 1.65 >= worst
        and np.mean(raw) > 0.50
    )
    gaps = spans(active)
    losses = np.flatnonzero(gaps > 12)
    slots = np.r_[-1, np.nonzero(active)[0]] + 1
    width = 0
    for index in losses:
        first = slots[index]
        last = first + gaps[index]
        stretch = pts[max(0, first - 15) : last + 15]
        dx, dy = stretch[-1] - stretch[0]
        dev = np.abs((stretch - stretch[0]) @ [-dy, dx]) / max(1, np.hypot(dx, dy))
        width = max(width, round(float(dev.max()), 2))
    patch = []
    span = 0
    if len(losses):
        first = slots[losses[0]]
        last = slots[losses[-1]] + gaps[losses[-1]]
        span = int(last - first)
        patch = pts[first:last:3].round().astype(int).tolist()
    return path.tolist(), dict(
        length=len(x),
        paint=round(float(active.mean()), 4),
        longest=int(np.max(gaps)),
        ink=round(float(meaningful.mean()), 4),
        empty=int(np.max(spans(meaningful))),
        strong=round(float(strong.mean()), 4),
        bend=width,
        blank=worst,
        periodic=repeat,
        losses=len(losses),
        span=span,
        patch=patch,
    )


def free_end(ports, x, y, objects, signal, ridge):
    """Require a measured stroke at the box and a visible stop in free space."""
    owner = next(iter(ports))
    p = ports[owner][0]
    d = np.hypot(x - p[0], y - p[1])
    j = d.argmax()
    size = d[j]
    if size < 58 or size > 510 or len(x) < size or np.mean(signal[y, x] > 115) < 0.87:
        return
    tip = np.array([x[j], y[j]], np.float32)
    behind = (d > size - 22) & (d < size - 10)
    if behind.sum() < 8:
        return
    mid = np.median(np.column_stack([x[behind], y[behind]]), axis=0)
    vec = tip - mid
    vec /= max(np.linalg.norm(vec), 1.0)
    if any(
        np.hypot(max(a - tip[0], 0, tip[0] - c), max(b - tip[1], 0, tip[1] - e)) < 36
        for a, b, c, e in [s["box"] for s in objects]
    ):
        return
    # Open endings have no forward leg or sideways turn.
    h, w = signal.shape
    xx, yy = map(int, tip)
    roi = np.s_[max(0, yy - 24) : yy + 25, max(0, xx - 24) : xx + 25]
    # A line predictor sometimes continues into blank space. Inspect
    # raw thin-structure contrast for competing ink around the tip.
    ys, xs = np.nonzero(ridge[roi] > 32)
    onward = np.column_stack([xs + max(0, xx - 24) - xx, ys + max(0, yy - 24) - yy])
    if not len(xs) or (onward @ vec > 13).any():
        return
    length = np.linalg.norm(onward, axis=1)
    if ((length > 14) & (onward @ vec > -0.5 * length)).any():
        return
    return dict(a=owner, start=p, tip=tip.astype(int).tolist())


def components(rgb, wire, ridge, words, objects, radius=6, loose=None, joints=None):
    h, w = wire.shape
    blocked = np.zeros((h, w), np.uint8)
    for ob in objects:
        x, y, u, v = ob["box"]
        cv2.rectangle(blocked, (x - 4, y - 4), (u + 4, v + 4), 255, -1)
    if joints is not None:
        ridge = ridge.copy()
        # A filled junction can be wider than the thin-ridge filter.
        # Verify its actual local contrast before admitting its center.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
        for x_, y_, u_, v_ in [
            cv2.boundingRect(c)
            for c in cv2.findContours(
                (joints > 150).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )[0]
        ][:64]:
            if max(u_, v_) > 58:
                continue
            roi = np.s_[max(0, y_ - 16) : y_ + v_ + 16, max(0, x_ - 16) : x_ + u_ + 16]
            local = rgb[roi]
            up = cv2.morphologyEx(local, cv2.MORPH_TOPHAT, kernel)
            down = cv2.morphologyEx(local, cv2.MORPH_BLACKHAT, kernel)
            fill = (joints[roi] > 105) & (cv2.max(up, down).max(2) > 25)
            ridge[roi][fill] = np.maximum(ridge[roi][fill], 60)
    contrast = cv2.dilate(ridge, np.ones((3, 3), np.uint8))
    rich = cv2.dilate(
        ((ridge > 22) & (wire > 1)).astype(np.uint8), np.ones((5, 5), np.uint8)
    )
    wide = cv2.dilate(wire, np.ones((5, 5), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for key, color, x, y, err in samples(rgb, wire, blocked, ridge, words):
        touches = len(hits(x, y, objects))
        if touches < 2 and (touches < 1 or loose is None):
            continue
        left = max(0, int(x.min()) - 16)
        right = min(w, int(x.max()) + 17)
        top = max(0, int(y.min()) - 16)
        bottom = min(h, int(y.max()) + 17)
        xx, yy = x - left, y - top
        paint = np.zeros((bottom - top, right - left), np.uint8)
        paint[yy, xx] = 1
        tube = cv2.dilate(paint, kernel)
        if touches == 2:
            influence = cv2.dilate(paint, np.ones((91, 91), np.uint8))
            local = np.s_[top:bottom, left:right]
            # Letter-like dash patterns and ink through another layer may
            # be suppressed by a text detector. Require local contrast.
            stroke = cv2.dilate(
                (ridge[local] > 37).astype(np.uint8), np.ones((3, 3), np.uint8)
            )
            tube |= influence & (stroke | (rich[local] & (wide[local] > 10)))
        tube[blocked[top:bottom, left:right] != 0] = 0
        count, labels_, stats, _ = cv2.connectedComponentsWithStats(tube)
        if count > 850:
            continue
        cc = labels_[yy, xx]
        for i in np.flatnonzero(
            (stats[:, 4] >= 390) & (np.maximum(stats[:, 2], stats[:, 3]) >= 45)
        ):
            if i == 0:
                continue
            sel = cc == i
            num = int(sel.sum())
            if num < 50:
                continue
            ports = hits(x[sel], y[sel], objects)
            if not ports or len(ports) > 10 or not all(ports.values()):
                continue
            quality = round(float(np.mean(err[sel])), 3)
            stub = None
            if len(ports) == 1:
                if loose is not None and quality < 0.60:
                    stub = free_end(ports, x[sel], y[sel], objects, wide, ridge)
                if not stub:
                    continue
            u, v, dx, dy, _ = map(int, stats[i])
            a, b = max(0, u - 6), max(0, v - 6)
            j, k = a + left, b + top
            area = np.s_[b : v + dy + 6, a : u + dx + 6]
            shape = (labels_[area] == i).astype(np.uint8)
            shape[:1] = 0
            shape[-1:] = 0
            shape[:, :1] = 0
            shape[:, -1:] = 0
            if min(shape.shape) > 64 and shape.mean() > 0.45:
                continue
            skeleton = corridor(shape, paint[area])
            if not skeleton:
                continue
            allow = cv2.dilate(paint[area], np.ones((5, 5), np.uint8))
            if stub:
                delta = np.array([j, k])
                curve = line(skeleton, stub["start"] - delta, stub["tip"] - delta)
                if curve and len(curve) < 480:
                    shape_, metrics = assessment(
                        curve,
                        allow,
                        rich[top:bottom, left:right][area],
                        wide[top:bottom, left:right][area],
                    )
                    if (
                        metrics["paint"] > 0.96
                        and metrics["ink"] > 0.94
                        and metrics["longest"] < 11
                    ):
                        loose.append(
                            dict(
                                stub,
                                peak=key,
                                color=color,
                                path=(np.int32(shape_) + delta).tolist(),
                            )
                        )
                continue
            yield dict(
                ports=ports,
                color=color,
                peak=key,
                offset=[j, k],
                mask=allow,
                contrast=contrast[top:bottom, left:right][area],
                support=rich[top:bottom, left:right][area],
                signal=wide[top:bottom, left:right][area],
                skeleton=skeleton,
                quality=quality,
            )


def walk(obj, a, b):
    delta = np.int32(obj["offset"])
    start, end = [obj["ports"][i][0] for i in (a, b)]
    if dist(start, end) < 40:
        return
    curve = line(obj["skeleton"], start - delta, end - delta)
    if not curve:
        return
    if len(curve) > 2300:
        return
    route, stats = assessment(
        curve, obj["mask"], obj["support"], obj["signal"], obj["contrast"]
    )
    path = (np.int32(route) + delta).tolist()
    if stats["patch"]:
        stats["patch"] = (np.int32(stats["patch"]) + delta).tolist()
    return dict(
        a=a,
        b=b,
        path=path,
        stats=stats,
        color=obj["color"],
        peak=obj["peak"],
        quality=obj["quality"],
    )
