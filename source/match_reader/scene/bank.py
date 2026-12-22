"""Measure independent stroke proposals for an anonymous drawing."""

import cv2
import numpy as np

from . import bands, dotted, gapped, mesh, palette, straight, track


def pigments(rgb, signal):
    seeds = palette.seeds(signal)
    if seeds is None:
        return
    x, y, w = seeds
    v = rgb[y, x].astype("int32")
    keep = w > 0.36
    # Quantize only the seed colors, then refit the ink in RGB space.
    q = v // 16
    colorid = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    for j in range(8):
        hist = np.bincount(colorid[keep], weights=w[keep], minlength=4096)
        i = int(hist.argmax())
        if hist[i] < 93:
            break
        center = np.median(v[keep & (colorid == i)], axis=0)
        close = keep & (np.max(abs(v - center), axis=1) < 18)
        mean = np.rint(np.average(v[close], weights=w[close], axis=0)).astype(int)
        group = np.max(abs(v - mean), axis=1) < 27
        used = keep & group
        keep &= ~group
        if used.sum() < 168:
            continue
        if len(set(zip(x[used] // 110, y[used] // 110))) < 4:
            continue
        yield mean


def views(rgb, boxes, rounds, signal, context, red):
    # Choose colors outside subjects. Include the original flank mask
    # as context for traces passing under another color.
    omit = mesh.mark(rgb.shape, boxes, rounds, 3)
    use = signal.copy()
    use[omit == 1] = 0
    for index, color in enumerate(pigments(rgb, use)):
        if red and color[0] <= max(color[1:]) + 35:
            continue
        # A compact RGB nucleus accepts JPEG variation while keeping
        # adjacent ink colors distinct.
        dist3 = [
            cv2.absdiff(channel, int(c)) for c, channel in zip(color, cv2.split(rgb))
        ]
        worst = cv2.max(dist3[0], cv2.max(dist3[1], dist3[2]))
        ink = cv2.subtract(98, worst)
        ink[signal < 16] = 0
        n = cv2.countNonZero((ink >= 73).astype(np.uint8))
        if not 220 < n < 140000:
            continue
        yield "tone" + str(index), ink, (73,), 5, context
        if n >= 600:
            yield "tone" + str(index), ink, (63,), 9, context


def measures(rgb, boxes, mode="generic", red=False, extra=True):
    points = straight.silhouette(rgb, boxes)
    if red:
        names = ["red"]
        layers = (cv2.subtract(rgb[:, :, 0], cv2.max(rgb[:, :, 1], rgb[:, :, 2])),)
    else:
        names = ["dark", "light"]
        layers = track.relief(rgb)
    only = [(n, s, (56, 84, 113), 0, None) for n, s in zip(names, layers)]
    signal = np.maximum.reduce(layers)
    context = tuple((signal > v).astype(np.uint8) for v in (82, 118, 145))
    only = [(name, s, c, z, context) for name, s, c, z, _ in only]
    yield from track.candidates(rgb, boxes, mode, red, variants=only)
    yield from gapped.candidates(rgb, boxes, mode, red)
    if mode == "generic":
        yield from dotted.candidates(rgb, boxes, points, red)
    more = [(n + "-sealed", s, (74,), 5, context) for n, s in zip(names, layers)]
    yield from track.candidates(rgb, boxes, mode, red, variants=more)
    if not extra:
        return
    # Use the second aperture to detect frame splices.
    wide = [(n + "-wide", s, (62, 105), 0, context) for n, s in zip(names, layers)]
    yield from track.candidates(rgb, boxes, mode, red, margin=11, variants=wide)
    signal = bands.linefield(rgb)
    yield from track.candidates(
        rgb, boxes, mode, red, variants=views(rgb, boxes, points, signal, context, red)
    )


def features(rgb, e, boxes, rounds):
    path = e["path"]
    trace = bands.fit(rgb, path)
    if trace is None:
        return {}
    score = trace.describe()
    corners = []
    xy = trace.xy
    shifts = []
    if len(xy) >= 36:
        n = np.arange(15, len(xy) - 15, 4)
        u = xy[n] - xy[n - 15]
        v = xy[n + 15] - xy[n]
        turns = np.sum(u * v, axis=1) / np.maximum(
            1, np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        )
        changes = np.max(abs(trace.color[n - 11] - trace.color[n + 11]), axis=1)
        both = trace.support[n - 11] & trace.support[n + 11]
        score.update(
            rough=round(float((turns < 0.905).mean()), 3),
            sharp=int((turns < 0.3).sum()),
            abrupt=int(((changes > 45) & (turns < 0.90) & both).sum()),
        )
        for idx in n[turns < 0.79]:
            if any(abs(t - idx) < 14 for t in corners):
                continue
            corners.append(idx)
        for idx in n[(changes > 35) & (turns < 0.93) & both]:
            shifts.append(
                [
                    np.rint(xy[idx]).astype(int).tolist(),
                    int(np.max(abs(trace.color[idx - 11] - trace.color[idx + 11]))),
                ]
            )
    score["shifts"] = shifts[:16]
    near = {}
    for idx in corners:
        p = tuple(xy[idx])
        for gap, k in mesh.near(p, boxes, rounds):
            if k in (e["i"], e["j"]):
                continue
            if gap < near.get(k, [35])[0]:
                near[k] = (round(float(gap), 1), np.rint(p).astype(int).tolist())
    score["near"] = [[int(k), d, p] for k, (d, p) in near.items()]
    score["meters"] = len(xy)
    return score


def collect(rgb, boxes, mode="generic", red=False):
    if not 2 <= len(boxes) <= 60:
        return []
    rounds = straight.silhouette(rgb, boxes)
    results = []
    for e in measures(rgb, boxes, mode, red):
        if len(results) > 600:
            return []
        if e["method"] == "continuity":
            e["profile"] = features(rgb, e, boxes, rounds)
        results.append(e)
    return results
