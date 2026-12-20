"""Resolve two partial proposals at the edges of a visible annotation."""

from collections import defaultdict

import numpy as np

from endpoint_review.review import pair
from local_review.guarded import backing
from ownership_review.continuation import sample_arm


def _strip(rgb, coordinates):
    x, y = np.rint(coordinates).astype(int).transpose(2, 0, 1)
    if x.min() < 0 or y.min() < 0 or x.max() >= rgb.shape[1] or y.max() >= rgb.shape[0]:
        return
    return rgb[y, x].astype(float)


def _clipped(rgb, fill, points, unit, scale):
    """Locate the paper edge using only the two banks of the incoming line.

    A real endpoint may stop short of a highlighted word. Require the center
    stripe to be visible continuously from the edge into the free arm.
    """
    axis = np.arange(-16 * scale, 18 * scale)
    side = np.arange(-6, 7) * max(0.8, scale)
    strip = _strip(
        rgb,
        points[0] + axis[:, None, None] * unit + side[:, None] * [-unit[1], unit[0]],
    )
    if strip is None:
        return False
    bg = np.median(strip[:, [0, 1, 2, 10, 11, 12]], axis=1)
    shift = np.median(bg[-6:], axis=0) - fill
    if np.linalg.norm(shift) < 15:
        return False
    frac = (bg - fill) @ shift / (shift @ shift)
    start = np.flatnonzero(frac < 0.44)
    if len(start) < 2:
        return False
    edge = start[-1] + 1
    if edge + 7 > len(axis) or np.median(frac[edge - 2 : edge]) > 0.3:
        return False
    contrast = abs(strip[:, 4:9] - bg[:, None]).max((1, 2))
    limit = max(26, 0.23 * np.median(contrast[-7:]))
    if np.min(contrast[edge : edge + 7]) <= limit:
        return False
    # Compare subpixel coverage. A blank margin can disappear after
    # downsampling, while the stroke still trails the background change.
    boundary = slice(edge - 1, edge + 2)
    strength = np.median(contrast[edge + 4 : edge + 9])
    coverage = np.clip(contrast[boundary] / max(1, strength), 0, 1)
    return coverage.mean() >= np.clip(frac[boundary], 0, 1).mean() - 0.02


def _periodic(rgb, p, q, scale):
    """Validate phase and color across a break at the corner of a tilted note."""
    x, y = p[1], q[1]
    d = y - x
    span = np.linalg.norm(d)
    if not 95 * scale < span < max(rgb.shape):
        return False
    unit = d / span
    normal = np.array([-unit[1], unit[0]])
    if max(abs((p[0] - x) @ normal), abs((q[0] - x) @ normal)) > 3 * scale:
        return False
    strip = _strip(
        rgb,
        np.linspace(x, y, round(span))[:, None]
        + np.arange(-6, 7)[:, None] * normal * max(0.8, scale),
    )
    if strip is None:
        return False
    bg = np.median(strip[:, [0, 1, 2, 10, 11, 12]], axis=1)
    core = strip[:, 4:9]
    diff = abs(core - bg[:, None]).max(2)
    ink = core[np.arange(len(strip)), diff.argmax(1)]
    strength = diff.max(1)
    mask = strength > max(30, 0.40 * np.percentile(strength, 85))
    if not 0.28 < mask.mean() < 0.83:
        return False
    color = np.median(ink[mask], axis=0)
    marks = mask & (abs(ink - color).max(1) < 47)
    starts = np.flatnonzero(np.diff(np.r_[False, marks].astype(int)) > 0)
    starts = starts[starts > 0]  # The segment may start halfway through a dash.
    period = np.median(np.diff(starts)) if len(starts) >= 7 else 0
    if not 7 * scale < period < 34 * scale:
        return False
    # Compare each incoming side to a periodic signal estimated on the other side.
    a, b = ((v[0] - x) @ unit for v in (p, q))
    left = starts[starts < a - 2 * scale]
    right = starts[starts > b + 2 * scale]
    if min(len(left), len(right)) < 3:
        return False
    pitch = np.median(np.r_[np.diff(left), np.diff(right)])
    if abs(pitch - period) > 1.5:
        return False
    err = right[0] - left[-1]
    cycles = round(err / period)
    if not 1 <= cycles <= 4 or abs(err - cycles * period) > 0.21 * period:
        return False
    return all(
        np.mean(abs(np.diff(st) - period) < 0.21 * period) >= 0.75
        for st in (left, right)
    )


def _bridge(rgb, quad, p, q, dashed, scale):
    x, y = p[0], q[0]
    gap = y - x
    distance = np.linalg.norm(gap)
    if not 6 * scale < distance < 100 * scale:
        return
    direction = gap / distance
    if dashed:
        if _periodic(rgb, p, q, scale):
            return np.vstack((p[::-1], q))
        return
    a, b = sample_arm(rgb, p, scale), sample_arm(rgb, q, scale)
    if a is None or b is None:
        return
    u, ink1 = a
    v, ink2 = b
    if abs(ink1 - ink2).max() > 29:
        return
    if min(-direction @ u, direction @ v) < 0.86 or -u @ v < 0.67:
        return
    center = quad.mean(0)
    if not 0 < (center - x) @ direction < distance:
        return
    # A centered top-to-bottom interruption looks like a genuine intermediate
    # subject if the edge is too small to observe the margin independently.
    width = quad[1] - quad[0]
    height = np.linalg.norm(quad[3] - quad[0])
    if height < 16 and abs(direction @ width) < 0.35 * np.linalg.norm(width):
        return
    t, r = np.meshgrid(np.linspace(0.08, 0.92, 40), [0.05, 0.1, 0.9, 0.95])
    colors = _strip(
        rgb,
        quad[0]
        + t[..., None] * (quad[1] - quad[0])
        + r[..., None] * (quad[3] - quad[0]),
    )
    if colors is None:
        return
    fill = np.median(colors, axis=(0, 1))
    if not _clipped(rgb, fill, p, u, scale) or not _clipped(rgb, fill, q, v, scale):
        return
    if min(-direction @ u, direction @ v) > 0.985:
        return np.vstack([p[::-1], q])
    # The missing chord of one smooth curve is close to the bisector
    # of the two independently measured directions at the margins.
    if (v - u) @ direction / np.linalg.norm(v - u) < 0.995:
        return
    if max(len(p), len(q)) < 4 or distance < 24 * scale:
        return
    t = np.array([0.25, 0.5, 0.75])[:, None]
    curve = (
        (1 - t) ** 3 * x
        + 3 * (1 - t) ** 2 * t * (x - u * distance / 3)
        + 3 * t**2 * (1 - t) * (y - v * distance / 3)
        + t**3 * y
    )
    if np.any(curve < quad.min(0) - 5 * scale) or np.any(
        curve > quad.max(0) + 5 * scale
    ):
        return
    return np.vstack((p[::-1], curve, q))


def revise(image, nodes, paths, known, *, protected=()):
    """Keep measured routes and withhold joins without an independent layout witness."""
    if image.mode != "RGB" or not 250 <= max(image.size) <= 2000:
        return paths
    scale = max(image.size) / 1000
    by_id = {n["id"]: n for n in nodes}
    links = {pair(p) for p in [*paths, *known]}
    locked = {key for p in known for key in pair(p)} | set(protected)
    neighbors = defaultdict(list)
    for i, p in enumerate(paths):
        if p.get("proposed"):
            for k in pair(p):
                neighbors[k].append(i)
        else:
            locked.update(pair(p))
    removed = set()
    added = []

    def kinds(ids):
        return sorted(bool(by_id[k].get("bare")) for k in ids)

    for key, indices in neighbors.items():
        n = by_id.get(key, {})
        if (
            len(indices) != 2
            or key in locked
            or not n.get("bare")
            or not n.get("quad")
            or not n.get("readings")
        ):
            continue
        if removed.intersection(indices):
            continue
        group = [paths[i] for i in indices]
        if any(len(pair(p)) != 2 for p in group):
            continue
        outer = [next(iter(pair(p) - {key})) for p in group]
        ids = frozenset(outer)
        if len(ids) != 2 or ids in links or not ids <= by_id.keys():
            continue
        # A similarly composed link elsewhere is evidence for the proposed outer pair.
        if not any(
            k <= by_id.keys() and k.isdisjoint(ids | {key}) and kinds(k) == kinds(ids)
            for k in links
        ):
            continue
        quad = np.asarray(n["quad"]) * image.size
        dx, dy = abs(quad[1] - quad[0])
        if not 0.05 * dx < dy < 0.5 * dx or not backing(image, quad):
            continue
        dashed = [p.get("method") == "dash sequence" for p in group]
        if dashed[0] != dashed[1]:
            continue
        p, q = [
            np.array(a["path"] if a["a"] == key else a["path"][::-1]) * image.size
            for a in group
        ]
        if len(p) + len(q) < 6:
            continue
        joined = _bridge(np.asarray(image), quad, p, q, dashed[0], scale)
        if joined is None or len(joined) > 48:
            continue
        item = dict(
            a=outer[0],
            b=outer[1],
            path=(joined / image.size).tolist(),
            proposed=True,
            method="inferred across clipped annotation",
        )
        removed.update(indices)
        added.append(item)
        links.add(ids)
    return [p for j, p in enumerate(paths) if j not in removed] + added
