"""Verify arrows drawn as unfilled polygons, including tapered shafts.

Search the outside silhouette for a flat end and two shoulders. Track
the two rails independently on the raw pixels. A second, complete shape
can explain a local occlusion but a naked gap never completes a shaft.
"""

from math import dist
from statistics import median

import cv2
import numpy as np

from . import phrases, plates, ridges, sites, vignettes
from .inventory import token
from .labels import dimension


def shape(poly):
    """Order the two neck corners and the base relative to the proposed tip."""
    n = len(poly)
    if n < 7 or n > 36:
        return
    nxt = np.roll(poly, -1, 0)
    widths = np.linalg.norm(nxt - poly, axis=1)
    mid = (poly + nxt) * 0.5
    for j, q in enumerate(poly):
        if not 5 < min(widths[j - 1], widths[j]) <= max(widths[j - 1], widths[j]) < 86:
            continue
        if abs(widths[j - 1] - widths[j]) > max(7, 0.35 * widths[j]):
            continue
        tip = np.take(poly, [j - 2, j - 1, j + 1, j + 2], axis=0, mode="wrap")
        if not 0.35 < dist(tip[1], tip[2]) / max(widths[j - 1], widths[j]) < 1.76:
            continue
        for k in np.flatnonzero((widths >= 8) & (widths <= 70)):
            if not 3 <= (k - j) % n <= n - 4:
                continue
            p = mid[k]
            span = dist(p, q)
            w = widths[k]
            if not max(51, w * 4) < span < min(1140, w * 53):
                continue
            axis = (q - p) / span
            if abs((nxt[k] - poly[k]) @ axis) > 0.31 * w:
                continue
            normal = np.asarray([-axis[1], axis[0]])
            y = (tip - q) @ normal
            s = (q - tip) @ axis
            if np.any(s < 0.37 * w) or np.any(s > 2.82 * w) or np.max(s) > 0.36 * span:
                continue
            if np.ptp(s) > 0.53 * w:
                continue
            if y[0] * y[-1] >= 0 or y[1] * y[-2] >= 0:
                continue
            if abs(y[1] + y[-2]) > 0.33 * w or abs(y[0] + y[-1]) > 0.31 * w:
                continue
            if not 0.34 * w <= abs(y[0] - y[-1]) <= 1.25 * w:
                continue
            if not 1.09 * w < abs(y[1] - y[-2]) < 3.9 * w:
                continue
            if not np.all(y[[1, 2]] * np.sign(y[[0, 3]]) > abs(y[[0, 3]]) + 0.12 * w):
                continue
            yield p, q, float(w), float(s.mean())


def measure(ink, p, q, w, head):
    n = dist(p, q)
    step = (q - p) / n
    body, t = ridges.slices(ink, p, step, (-2, int(n) + 1), int(0.88 * w) + 1)
    side = body.shape[1] // 2
    inner = round(w * 0.34)
    if (
        body[:6, side - inner : side + inner + 1].mean(axis=0).astype(bool).mean()
        < 0.90
    ):
        return
    zone = (t > max(3, 0.32 * w)) & (t < n - head - 0.24 * w)
    # Follow the ink on either side of the hollow center. The two rails
    # can approach each other along the length of a tapered shaft.
    stripes = body[:, :side].any(axis=1) & body[:, side + 1 :].any(axis=1)
    both = zone & stripes
    if zone.sum() < 26 or both.sum() < 0.71 * zone.sum():
        return
    if (body[zone, side] > 0).mean() > 0.24:
        return
    # A break in both sides needs a measured crossing to explain it.
    missing = zone & ~stripes
    gaps = np.flatnonzero(missing)
    if not len(gaps):
        return []
    return [p + t[i] * step for i in gaps if missing[i - 1] or missing[i + 1]]


def shapes(ink):
    contours, _ = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 6600:
        return
    budget = 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 13 or not 50 < max(w, h) < 1200:
            continue
        if cv2.contourArea(c) < max(w, h) * 3.86:
            continue
        if cv2.arcLength(c, True) > 18 * max(w, h):
            continue
        seen = []
        for epsilon in (4.0, 5.5, 3.0, 7.0):
            corners = cv2.approxPolyDP(c, epsilon, True).reshape(-1, 2)
            if not 7 <= len(corners) <= 36:
                continue
            budget += len(corners) ** 2
            if budget > 135000:
                return
            for p, q, r, head in shape(corners.astype(float)):
                if any(max(dist(p, u), dist(q, v)) <= 0.51 * r for u, v in seen):
                    continue
                gaps = measure(ink, p, q, r, head)
                if gaps is None:
                    continue
                seen.append((p, q))
                yield p, q, r, head, gaps


def independent(ink):
    """Do not count the inner and outer contours as separate links."""
    strokes = []
    for route in shapes(ink):
        p, q, w, h, _ = route
        if len(strokes) > 100:
            return []
        duplicates = [
            i
            for i, (u, v, r, s, _) in enumerate(strokes)
            if max(dist(p, u), dist(q, v)) < 0.72 * max(w, r)
        ]
        if len(duplicates) > 1:
            return []
        if not duplicates:
            strokes.append(route)
        elif strokes[duplicates[0]][2] < w:
            strokes[duplicates[0]] = route
    return strokes


def across(route, strokes):
    p, q, w, h, gaps = route
    if not gaps:
        return []
    # Both rails should fail only at the independently measured crossing,
    # never along a parallel line, a caption, or a pair of detached stubs.
    if len(gaps) > 1.65 * w:
        return
    crossings = []
    for u, v, r, s, other in strokes:
        if other or not 0.58 * w <= r <= 1.75 * w:
            continue
        if abs((p - q) @ (u - v)) > 0.85 * dist(p, q) * dist(u, v):
            continue
        if min(ridges.proximity(z, p, q) for z in (u, v)) < r:
            continue
        if any(ridges.proximity(z, u, v) > 0.79 * r + 0.41 * w for z in gaps):
            continue
        xy = np.asarray(gaps)
        center = xy.mean(axis=0)
        if dist(center, p) < w or dist(center, q) < h + 2:
            continue
        crossings.append(
            dict(
                kind="crossing",
                box=np.r_[
                    np.floor(xy.min(axis=0) - w / 2), np.ceil(xy.max(axis=0) + w / 2)
                ]
                .astype(int)
                .tolist(),
            )
        )
    return crossings if len(crossings) == 1 else None


def panel(ink, axes, words, h):
    m = vignettes.remove(ink, [], words)
    for p, q, w, head, _ in axes:
        base, tip = np.rint([p, q]).astype(int)
        cv2.line(m, base, tip, 0, round(w + 6))
        cv2.circle(m, tip, round(head * 1.43), 0, -1)
    plates_ = list(vignettes.contours(m, h * 0.65, round(h * 0.60) | 1))
    if not 0.72 * len(words) <= len(plates_) <= 1.55 * len(words):
        return
    active = vignettes.select(plates_, words, h * 1.2)
    if len(active) < 0.78 * len(words):
        return
    return plates_, vignettes.binding(plates_, active, words)


def connect(arts, words, h, strokes):
    for route in strokes:
        p, q, w, head, _ = route
        overlaps = across(route, strokes)
        if overlaps is None:
            continue
        axis = (p - q) / dist(p, q)
        i = plates.contact(arts, words, p, axis, h)
        j = plates.contact(arts, words, q, -axis, h)
        if i is None or j is None or i == j:
            continue
        points = np.rint([p, q]).astype(int).tolist()
        row = vignettes.witness(i, j, points, words, "hollow arrows", 1.0)
        row["support"].extend(["two outline rails", "paired shoulders"])
        if overlaps:
            row["bridges"] = overlaps
        yield row


def resolve(rgb, lines, subjects):
    keys = set(map(token, subjects))
    if not 3 <= len(keys) == len(subjects) <= 34:
        return
    found = [v for v in lines if token(v["text"]) in keys]
    if len(found) < 0.66 * len(subjects):
        return
    if (rgb[::13, ::13].min(axis=2) > 210).mean() < 0.42:
        return
    ink = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 174).astype(np.uint8)
    if not 0.006 < ink.mean() < 0.32:
        return
    axes = independent(ink)
    if not max(3, 0.57 * len(subjects)) <= len(axes) <= 4 * len(subjects):
        return
    words = phrases.gather(rgb, found, subjects)
    if {token(v["text"]) for v in words} != keys or len(words) != len(keys):
        return
    h = median(dimension(v["box"])[1] for v in words)
    if not 11 < h < 78:
        return
    plan = panel(ink, axes, words, h)
    if not plan:
        return
    arts, labels_ = plan
    rows = list(connect(arts, labels_, h, axes))
    if len(rows) < max(3, len(axes) * 0.67):
        return
    ids = sorted(
        i
        for i, v in enumerate(labels_)
        if v.get("text") or any(i in (r["a"], r["b"]) for r in rows)
    )
    active = [labels_[i] for i in ids]
    results = [dict(r, a=ids.index(r["a"]), b=ids.index(r["b"])) for r in rows]
    return sites.finalize(
        active,
        results,
        True,
        subjects,
        dict(convention="hollow arrows", landmarks=len(arts), tested=len(axes)),
        len(results) < len(axes),
    )
