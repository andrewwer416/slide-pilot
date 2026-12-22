"""Revisit a disputed endpoint on smooth, overlaid, colored curves.

Estimate a curve using short independent observations at the two object
borders. The estimate only defines where to look. The original ink, its
color on both sides of an overlap and every intervening cross-section
must corroborate the walk.
"""

from math import dist

import cv2
import numpy as np

from . import mask


def hues(rgb):
    a, b, c = np.moveaxis(rgb.astype(np.float32), -1, 0)
    return np.stack([a - b, c - b], axis=-1)


def scan(rgb, layer):
    ridge = mask.contrast(rgb)
    visible = (ridge >= 25) & (layer >= 46)
    return rgb, visible, ridge


def post(data, box, direction, span=59):
    rgb, visible, ridge = data
    x, y, u, v = map(int, box)
    edge = u if direction > 0 else x
    if (
        not (0 <= edge + direction * (span + 4) < rgb.shape[1])
        or y < 7
        or len(rgb) - v < 7
    ):
        return
    start = edge + direction * 13
    hits = np.flatnonzero(visible[y - 6 : v + 7, start]) + y - 6
    if not 2 <= len(hits) <= 36:
        return
    for g in np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1):
        if not 2 <= len(g) <= 10:
            continue
        center = g.mean()
        pts = []
        ink = []
        for i in range(7, span):
            xx = edge + direction * i
            pred = center
            if pts:
                pred = pts[-1][1]
                if len(pts) >= 9:
                    pred += (pred - pts[-9][1]) / 8
            low = max(0, int(pred) - 9)
            high = int(pred) + 10
            candidates = np.flatnonzero(visible[low:high, xx]) + low
            if not len(candidates):
                break
            mid = candidates[abs(candidates - pred).argmin()]
            if abs(mid - pred) > (6.75 if not pts else 2.6):
                break
            piece = candidates[abs(candidates - mid) <= 3]
            yy = piece[ridge[piece, xx].argmax()]
            pts.append((xx, np.mean(piece)))
            ink.append(rgb[yy, xx])
        if len(pts) < span - 7:
            continue
        p = np.array(pts)
        slope, b = np.polyfit(*p.T, 1)
        if abs(slope) > 1.2 or np.max(abs(b + slope * p[:, 0] - p[:, 1])) > 2.5:
            continue
        ref = hues(np.array(ink))
        mean = np.median(ref, axis=0)
        if np.median(np.linalg.norm(ref - mean, axis=1)) > 19:
            continue
        yield p, mean


def project(data, left, right):
    rgb, visible, ridge = data
    low, ref = left
    high, color = right
    gap = dist(ref, color)
    if gap > 24:
        return
    start = low[0, 0]
    end = high[0, 0]
    if end - start < 306 or end - start > 2300:
        return
    x = np.arange(start, end + 1, dtype=int)
    t = (x - start) / (end - start)
    seen = np.vstack([low, high])
    tt = (seen[:, 0] - start) / (end - start)
    estimate = np.polyval(np.polyfit(tt, seen[:, 1], 3), t)
    if np.max(abs(np.diff(estimate))) > 1.26:
        return
    expected = ref[None] * (1 - t)[:, None] + color[None] * t[:, None]
    for rad in [21, 12, 7, 5]:
        y = np.rint(estimate[:, None]).astype(int) + np.arange(-rad, rad + 1)
        if min(y.min(), len(rgb) - 1 - y.max()) < 0:
            return
        good = visible[y, x[:, None]]
        tones = hues(rgb[y, x[:, None]])
        tint = np.linalg.norm(tones - expected[:, None], axis=2)
        loss = (
            (~good) * 1000
            + np.abs(y - estimate[:, None]) * 1.7
            + tint * 0.26
            - ridge[y, x[:, None]] * 0.029
        )
        chosen = x - x[0], np.argmin(loss, axis=1)
        yy = y[chosen]
        reliable = good[chosen] & (tint[chosen] < 26)
        if reliable.mean() < 0.53:
            return
        estimate = np.polyval(
            np.polyfit(np.r_[t[reliable], tt], np.r_[yy[reliable], seen[:, 1]], 3), t
        )

    if reliable.mean() < 0.80:
        return
    error = np.abs(yy - estimate)
    if error[good[chosen]].mean() > 1.24:
        return
    # In addition to matching the color, require unbroken ink in the
    # original image inside a narrow tube. A fit cannot span an empty swath.
    window = good & (np.abs(y - estimate[:, None]) <= 3.65)
    h = int(y.min())
    proof = np.zeros((int(y.max()) - h + 1, len(x)), np.uint8)
    proof[y - h, np.arange(len(x))[:, None]] = window
    missing = np.flatnonzero(~proof.any(axis=0))
    if len(missing):
        # A missing strip on a disputed curve invalidates the old claim.
        # Neither a polynomial nor a second terminal can repair the gap.
        if 6 <= len(missing) <= 42 and np.ptp(missing) < len(missing) + 5:
            i, j = missing[0], missing[-1]
            if (
                i > 35
                and j < len(x) - 35
                and np.mean(~good[i : j + 1].any(axis=1)) > 0.55
            ):
                return None, [[int(x[k]), int(round(estimate[k]))] for k in (i, j)]
        return
    if error.max() > 5:
        return
    components = cv2.connectedComponents(proof)[1]
    if not set(components[:, 0]).intersection(components[:, -1]) - {0}:
        return
    # Mark color changes in the displayed evidence, including switches at
    # crossings where another stroke has been printed over this one.
    gaps = []
    weak = np.flatnonzero(~reliable)
    for g in np.split(weak, np.flatnonzero(np.diff(weak) > 7) + 1):
        if len(g) < 5:
            continue
        if g[0] < 18 or g[-1] > len(x) - 18 or np.ptp(g) > min(75, len(x) * 0.12):
            return
        chosen = slice(g[0], g[-1] + 1)
        gaps.append(
            [int(x[g[0]]), int(yy[chosen].min()), int(x[g[-1]]), int(yy[chosen].max())]
        )
    # Use a median of actual measurements to suppress the JPEG halo.
    centers = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(yy, 4, mode="edge"), 9), axis=1
    )
    path = (
        cv2.approxPolyDP(np.float32(np.column_stack([x, centers])), 1.0, False)
        .reshape(-1, 2)
        .astype(int)
    )
    return path, gaps


def candidates(rgb, layers, owners, names, rows, indices, axis, step):
    data = scan(
        rgb.transpose(1, 0, 2) if axis else rgb, layers[0].T if axis else layers[0]
    )

    def box(i):
        rect = owners[i]["box"]
        return [rect[j] for j in (1, 0, 3, 2)] if axis else rect

    exits = [
        (k, port)
        for k in owners
        if names[k]["role"] == "dest"
        for port in post(data, box(k), -step)
    ]
    if not exits or len(exits) > 24:
        return
    for i in indices:
        r = rows[i]
        a = r["a"]
        start = [
            p
            for p in post(data, box(a), step)
            if dist(p[0][0][:: (-1 if axis else 1)], r["ends"][0]) <= 13
        ]
        if len(start) != 1:
            continue
        head = start[0]
        trials = []
        for b, tail in exits:
            if b == a:
                continue
            hit = project(data, head, tail) if step > 0 else project(data, tail, head)
            if not hit:
                continue
            path, gaps = hit
            if path is None:
                if axis:
                    gaps = [point[::-1] for point in gaps]
                trials.append(
                    dict(
                        a=a,
                        b=None,
                        reason="ambiguous",
                        gap=gaps[::step],
                        rejection="A break in the curve contradicts a shared endpoint",
                    )
                )
                continue
            if axis:
                path = path[:, ::-1]
                gaps = [[y, x, v, u] for x, y, u, v in gaps]
            path = path[::step].tolist()
            if any(
                any(x + 2 <= p <= u - 2 and y + 2 <= q <= v - 2 for p, q in path)
                for k, obj in owners.items()
                if k not in (a, b)
                for x, y, u, v in [obj["box"]]
            ):
                continue
            out = dict(
                a=a,
                b=b,
                reason="matched",
                stage="smooth",
                support=["borders", "ink", "color"],
                path=[path],
                ends=[path[0], path[-1]],
                native=False,
                joints=[],
                sockets=[None, None],
                surfaces=[owners[k]["box"] for k in (a, b)],
            )
            if gaps:
                out["bridges"] = [dict(box=g, reason="ink overlap") for g in gaps]
            trials.append(out)
        if len(trials) == 1:
            yield i, head[1], trials[0]


def review(rgb, layers, owners, names, rows):
    """Recheck multiple claims on the same port. Never use a vacant
    destination or the order of labels as evidence for the new link."""
    if not 4 <= len(rows) <= 24 or len(owners) < 5:
        return
    groups = {}
    for i, r in enumerate(rows):
        if r["b"] not in owners or r["a"] not in owners:
            continue
        if any(
            r.get(k)
            for k in ("native", "interval", "bridges", "junction", "intermittent")
        ):
            continue
        p, q = r["ends"]
        axis = int(abs(q[1] - p[1]) > abs(q[0] - p[0]))
        if abs(q[axis] - p[axis]) < 320:
            continue
        groups.setdefault((r["b"], axis, 1 if q[axis] > p[axis] else -1), []).append(i)
    for (_, axis, step), indices in groups.items():
        close = [
            i
            for i in indices
            if any(
                i != j and dist(rows[i]["ends"][1], rows[j]["ends"][1]) < 10
                for j in indices
            )
        ]
        if not 2 <= len(close) <= 7:
            continue
        found = list(candidates(rgb, layers, owners, names, rows, close, axis, step))
        intact = [p for p in found if p[2]["b"] is not None]
        for i, color, r in found:
            if r["b"] is None:
                if any(dist(color, c) > 36 for j, c, other in found):
                    rows[i] = r
                continue
            if rows[i]["stage"] == "pigment":
                continue
            if any(
                i != j
                and dist(color, c) > 36
                and (other["b"] is None or dist(r["ends"][1], other["ends"][1]) > 12)
                for j, c, other in found
            ) and not any(
                i != j and dist(r["ends"][1], other["ends"][1]) <= 10
                for j, c, other in intact
            ):
                if (
                    rows[i]["b"] != r["b"]
                    or dist(rows[i]["ends"][1], r["ends"][1]) > 10
                ):
                    rows[i] = r
