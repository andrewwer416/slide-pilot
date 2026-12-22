"""Find families of printed captions before identifying any connections."""

import cv2
import numpy as np


def _spans(options, width, height):
    # A second spelling or a partial crop cannot corroborate the first one.
    keep, parts = [], set()
    for p in sorted(options, key=lambda z: -z["score"]):
        if not p["norm"] or parts.intersection(p["parts"]):
            continue
        x_left, t, r, b = (
            max(0, min(round(a), limit))
            for a, limit in zip(p["box"], (width, height) * 2)
        )
        if min(r - x_left, b - t) < 3:
            continue
        for q in keep:
            x, y, u, v = q["box"]
            area = max(0, min(r, u) - max(x_left, x)) * max(0, min(b, v) - max(t, y))
            if area > 0.68 * min((r - x_left) * (b - t), (u - x) * (v - y)):
                break
        else:
            keep.append(dict(p, box=(x_left, t, r, b)))
            parts.update(p["parts"])
            if len(keep) == 128:
                break
    return keep


def _print(rgb, box):
    """Estimate ink height, relative stroke thickness and local palette."""
    x_left, t, r, b = box
    crop = rgb[t:b, x_left:r]
    scale = min(1.0, 58 / (b - t), 256 / (r - x_left))
    if scale < 1:
        crop = cv2.resize(
            crop,
            (max(3, round((r - x_left) * scale)), max(3, round((b - t) * scale))),
            interpolation=cv2.INTER_AREA,
        )
    tile = crop.astype("f")
    bg = np.median(tile[::2, ::2].reshape(-1, 3), axis=0)
    diff = abs(tile - bg).max(axis=2)
    top = np.partition(diff.ravel(), -max(1, diff.size // 12))[-max(1, diff.size // 12)]
    mask = diff >= max(12, 0.48 * top)
    rows = np.flatnonzero(mask.sum(axis=1) >= max(1.0, mask.shape[1] * 0.035))
    if len(rows) < 2:
        return 0.76 * (b - t), 0.12, *bg, *bg
    fg = np.median(tile[diff >= max(12, 0.83 * top)], axis=0)
    h = rows[-1] - rows[0] + 1
    # Area per crossing is less sensitive to the number of letters than
    # the proportion of the whole box occupied by ink.
    transitions = np.count_nonzero(mask[1:] != mask[:-1]) + np.count_nonzero(
        mask[:, 1:] != mask[:, :-1]
    )
    weight = 2 * mask.sum() / max(1, transitions) / h
    return (0.73 * h / len(tile) + 0.20) * (b - t), weight, *fg, *bg


def _surroundings(rgb, x, y, w, h, bg):
    # Broad support beside a caption can survive a missing photo boundary.
    # A few isolated dark pixels give almost no support.
    H, W = rgb.shape[:2]
    u = np.linspace(-1.12, 1.12, 13)
    v = np.linspace(0.18, 2.15, 11)
    cross, away = (a.ravel() for a in np.meshgrid(u, v))
    dx = w[:, None] / 2 + h[:, None] * away
    dy = h[:, None] * (0.5 + away)
    shift = h[:, None] * cross
    a = x[:, None, None] + np.stack((shift, shift, -dx, dx), axis=1)
    b = y[:, None, None] + np.stack((-dy, dy, shift, shift), axis=1)
    inside = (a >= 0) & (b >= 0) & (a < W) & (b < H)
    pixels = rgb[b.astype(int).clip(0, H - 1), a.astype(int).clip(0, W - 1)]
    region = (abs(pixels - bg[:, None, None]).max(axis=3) > 47) & inside
    return np.clip((region.mean(axis=2) - 0.22) / 0.45, 0, 1)


def _frames(objects, x, y, w, h):
    """Match inscriptions and nearby captions to independently found objects."""
    n = len(x)
    if not objects:
        return np.zeros(n), np.zeros((n, n))
    x_left, t, r, b = np.array([o["box"] for o in objects[:1500]], dtype="f").T
    u, v = np.maximum(1, r - x_left), np.maximum(1, b - t)
    a, c = (x_left + r) / 2, (t + b) / 2
    dx, dy = x[:, None] - a, y[:, None] - c
    w, h = w[:, None], h[:, None]
    gx, gy = abs(dx) - (w + u) / 2, abs(dy) - (h + v) / 2
    cover = np.minimum(w, np.minimum(u, -gx)) * np.minimum(h, np.minimum(v, -gy))
    inside = (gx < 0) & (gy < 0) & (cover > 0.73 * w * h)
    count = inside.sum(axis=0)
    center = abs(dx) / u + abs(dy) / v
    own = inside & (count == 1) & (v > 1.04 * h) & (u * v < 90 * w * h)
    vertical = gy > gx
    offset = np.where(vertical, abs(dx) / np.maximum(u, w), abs(dy) / np.maximum(v, h))
    gap = np.maximum(gx, gy) / h
    near = (
        (count == 0)
        & (gap > -0.14)
        & (gap < 1.75)
        & (offset < 0.55)
        & (np.minimum(u, v) > 0.54 * h)
        & (np.maximum(u, v) < 18 * h)
    )
    external = np.where(near, 0.86 - 0.43 * offset - 0.21 * abs(gap), 0.0)
    merit = np.where(own, 1.0 - 0.79 * center, external)
    i = np.arange(n)
    j = merit.argmax(axis=1)
    confidence = np.maximum(0, merit[i, j])
    side = np.where(own, 0, np.where(vertical, 1 + (dy > 0), 3 + (dx > 0)))[i, j]
    kind = np.array([o.get("kind", "") for o in objects[:1500]])[j]
    delta = abs(_diff(np.log(v[j]))) + 0.52 * abs(_diff(np.log(u[j])))
    repeat = np.exp(-0.5 * (delta / 0.44) ** 2) * (1 - 0.22 * (kind != kind[:, None]))
    repeat *= np.where(_diff(side) == 0, 1.0, 0.69)
    repeat *= (abs(_diff(a[j])) > 0.55 * u[j]) | (abs(_diff(c[j])) > 0.55 * v[j])
    return confidence, repeat * np.minimum(confidence, confidence[:, None])


def _diff(x):
    return x[:, None] - x


def _votes(matrix):
    # Bounded influence from any one family, regardless of page density.
    return np.sort(matrix, axis=1)[:, -3:] @ np.array([0.18, 0.29, 0.53])


def select(rgb, obs, options) -> list[str]:
    H, W = rgb.shape[:2]
    words = _spans(options, W, H)
    n = len(words)
    if n < 3:
        return list(dict.fromkeys(p["text"] for p in words))
    x_left, t, r, b = np.array([p["box"] for p in words], dtype="f").T
    x, y, w, h = (x_left + r) / 2, (t + b) / 2, r - x_left, b - t
    features = np.array([_print(rgb, p["box"]) for p in words], dtype="f")
    glyph, stroke = features[:, :2].T
    ink, paper = features[:, 2:5], features[:, 5:]
    nearby = _surroundings(rgb, x, y, w, h, paper)
    owner, frames = _frames(obs.get("objects", ()), x, y, w, h)
    matching = np.minimum(nearby[:, None], nearby[None, :]).max(axis=2)

    def similar(v, spread):
        return np.exp(-0.5 * (_diff(np.log(v)) / spread) ** 2)

    size = similar(glyph + 1.0, 0.22)
    weight = similar(stroke + 0.025, 0.29)
    color = abs(_diff(ink)).max(axis=2) + 0.58 * abs(_diff(paper)).max(axis=2)
    style = size * (0.62 + 0.38 * weight) * (0.70 + 0.30 * np.exp(-color / 58))
    dx = np.minimum.reduce([abs(_diff(q)) for q in (x, x_left, r)])
    dy = np.minimum(abs(_diff(y)), abs(_diff(b)))
    unit = (h + h[:, None]) / 2
    aligned = np.exp(-0.5 * (np.minimum(dx, dy) / (1.7 + 0.25 * unit)) ** 2)
    gap = np.maximum(abs(_diff(x)) - (w + w[:, None]) / 2, abs(_diff(y)) - unit)
    lengths = np.array([len(p["norm"]) for p in words])
    compact = similar(lengths + 1, 0.91)
    pair = style * (0.66 + 0.23 * aligned + 0.11 * compact)
    pair = np.maximum(pair, aligned * size * (0.40 + 0.23 * compact))
    pair = np.maximum(pair, matching * (0.48 + 0.32 * style))
    pair *= np.clip(0.47 + 0.70 * gap / unit, 0.25, 1)
    pair = np.maximum(pair, frames)
    np.fill_diagonal(pair, 0.0)

    # Estimate the main population, then allow other well-supported groups
    # and individual inscriptions with different type or layout to survive.
    anchor = np.maximum(owner, 0.68 * nearby.max(axis=1))
    support = _votes(pair)
    edge = (y < 0.15 * H) | (y > 0.89 * H)
    strength = support + 0.13 * anchor - 0.10 * edge - 0.17 * (w > 0.38 * W)
    body = strength >= max(0.27, 0.71 * strength.max())
    if body.sum() < 2:
        body[np.argsort(strength)[-2:]] = True
    fit = 0.74 * _votes(pair * body) + 0.26 * support
    fit = np.maximum.reduce(
        [fit + 0.14 * anchor, 0.72 * support, 0.84 * frames.max(axis=1), 0.61 * owner]
    )
    typical = np.median(lengths[body])
    long = (lengths > 2.5 * typical + 3) | (w > 0.40 * W)
    prose = np.array([len(p["text"].split()) >= 4 for p in words])
    weak = np.array([p["score"] < 1.06 for p in words]) & (lengths == 1)
    isolated = (y < t[body].min() - 0.8 * h) | (y > b[body].max() + 0.8 * h)
    missing = np.clip(np.median(anchor[body]) - anchor, 0, 1)
    cutoff = (
        min(0.395, 0.60 * max(0.34, strength.max()))
        + 0.19 * long
        + 0.10 * prose
        + 0.10 * weak
        + 0.17 * edge
        + 0.11 * isolated
        + 0.28 * missing
    )
    keep = (fit >= cutoff) | ((frames.max(axis=1) > 0.61) & ~prose)
    names = {}
    for p, accepted in zip(words, keep):
        if accepted:
            names.setdefault(p["norm"], p["text"])
    return list(names.values())[:48]
