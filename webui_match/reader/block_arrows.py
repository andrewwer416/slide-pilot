"""Broad filled arrows and overlapping rectangular image panels."""

from itertools import combinations
from math import dist
from statistics import median

import cv2
import numpy as np

from . import ridges, sites, vignettes
from .inventory import token
from .labels import box_dist, dimension


def pointing(points):
    """Identify the opposing shoulders, neck, shaft and flat end of a
    solid arrow. A star and a plain triangle have no parallel shaft.
    """
    if len(points) != 7:
        return
    for j in range(7):
        poly = np.roll(points, -j, axis=0)
        q = poly[0]
        p = (poly[3] + poly[4]) * 0.5
        d = dist(p, q)
        if d < 48:
            continue
        axis = (q - p) / d
        perp = np.asarray([-axis[1], axis[0]])
        x = (poly - p) @ axis
        y = (poly - p) @ perp
        width = abs(y[3]) * 2
        if not max(8, 0.03 * d) < width < 0.53 * d:
            continue
        if np.max(abs(x[3:5])) > 0.14 * width:
            continue
        if not 0.85 < abs(y[2] / y[3]) < 1.18 or not 0.85 < abs(y[5] / y[4]) < 1.18:
            continue
        if not 1.35 < y[1] / y[3] < 4.4 or not 1.35 < y[6] / y[4] < 4.4:
            continue
        if abs(y[1] + y[6]) > 0.24 * width:
            continue
        neck = x[[1, 2, 5, 6]]
        if np.ptp(neck) > 0.25 * width:
            continue
        if not 0.35 * d < neck.mean() < d - 0.32 * width:
            continue
        return p, q, width, 1.0


def detached(ink, p, q, r):
    """An interrupted, same-width shaft can leave a shorter valid-looking
    arrow. Reject it if a collinear fragment resumes behind the flat end.
    """
    direction = (p - q) / dist(p, q)
    samples, _ = ridges.slices(ink, p, direction, (1, round(2.8 * r)), round(r))
    offset, width, mid = ridges.boundaries(samples)
    paper = np.flatnonzero((offset > r * 0.19) | (width == 0))
    if not len(paper) or paper[0] > max(3, r * 0.16):
        return False
    same = (width >= r * 0.82) & (width <= r * 1.22) & (abs(mid) <= max(1, r * 0.12))
    span = max(4, round(0.45 * r))
    return bool(
        np.any(
            np.convolve(same.astype(float), np.ones(span), "valid")
            >= span - 0.08 * span
        )
    )


def arrows(ink):
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 6000:
        return
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 24 or max(w, h) < 55 or max(w, h) > 980:
            continue
        if cv2.contourArea(c) < 0.13 * w * h:
            continue
        length = cv2.arcLength(c, True)
        for ratio in (0.025, 0.017, 0.035):
            corners = cv2.approxPolyDP(c, ratio * length, True)
            if len(corners) != 7:
                continue
            arrow = pointing(corners.reshape(-1, 2).astype(float))
            if not arrow:
                continue
            p, q, r, _ = arrow
            samples = np.rint(np.linspace(p, q, 46)[1:-1]).astype(int)
            if np.min(ink[samples[:, 1], samples[:, 0]]) == 0:
                continue
            if detached(ink, p, q, r):
                continue
            yield arrow, c
            break


def transitions(m):
    count = np.count_nonzero(m[:, 1:] != m[:, :-1], axis=0)
    return (
        [0]
        + list(map(int, np.flatnonzero(count > max(26, 0.17 * len(m))) + 1))
        + [m.shape[1]]
    )


def divide(m):
    """Two overlapping photos may look like one nonrectangular region.
    Test all visible long borders and refuse ambiguous decompositions.
    """
    h, w = m.shape
    if m.mean() > 0.88:
        yield 0, 0, w, h
        return
    xs, ys = transitions(m), transitions(m.T)
    if max(len(xs), len(ys)) > 9:
        return
    options = []
    for (left_edge, r), (t, b) in (
        (p, q) for p in combinations(xs, 2) for q in combinations(ys, 2)
    ):
        if min(r - left_edge, b - t) < 65:
            continue
        tile = m[t:b, left_edge:r]
        if tile.mean() < 0.88:
            continue
        sides = [
            m[t:b, left_edge - 1].mean() if left_edge else 0,
            m[t:b, r].mean() if r < w else 0,
            m[t - 1, left_edge:r].mean() if t else 0,
            m[b, left_edge:r].mean() if b < h else 0,
        ]
        if sum(sides) > 0.97 or max(sides) > 0.67:
            continue
        options.append((left_edge, t, r, b))
    if not 2 <= len(options) <= 6:
        return
    merged = np.zeros_like(m)
    for x, y, u, v in options:
        merged[y:v, x:u] += 1
    if (merged[m > 0] > 0).mean() < 0.9 or (merged > 1).sum() > 0.16 * m.sum():
        return
    yield from options


def scenes(rgb, objects, h):
    paper = np.median(rgb[::14, ::14].reshape(-1, 3), axis=0)
    if paper.min() < 180 or (rgb[::12, ::12].min(axis=2) > 237).mean() < 0.18:
        return []
    m = (rgb.min(axis=2) < 231).astype(np.uint8)
    for _, c in objects:
        cv2.drawContours(m, [c], -1, 0, -1)
        cv2.drawContours(m, [c], -1, 0, max(5, round(h * 0.41)))
    k = min(63, max(21, round(h * 1.07) | 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    result = []
    for i, (x, y, w, t, size) in enumerate(stats.tolist()[1:], 1):
        if min(w, t) < 1.65 * h or size < h * h * 6:
            continue
        patch = (ids[y : y + t, x : x + w] == i).astype(np.uint8)
        for left_edge, u, r, b in divide(patch):
            if max(r - left_edge, b - u) > 6.5 * min(r - left_edge, b - u):
                continue
            a, z, c, d = left_edge + x, u + y, r + x, b + y
            ctr = np.int32([[a, z], [c, z], [c, d], [a, d]])[:, None, :]
            result.append(((a, z, c, d), ctr))
    return result


def _tail(ink, p, axis, lateral, width):
    """Two short, separate bars of the same width can finish a striped shaft."""
    t = np.arange(round(1.22 * width), dtype="f")[:, None]
    n = round(0.88 * width)
    side = np.arange(-n, n + 1, dtype="f")[None, :]
    patch = cv2.remap(
        ink,
        np.float32(p[0] - axis[0] * t + lateral[0] * side),
        np.float32(p[1] - axis[1] * t + lateral[1] * side),
        cv2.INTER_NEAREST,
    )
    _, w, shift = ridges.boundaries(patch)
    good = np.flatnonzero(
        (w >= 0.69 * width) & (w <= 1.27 * width) & (abs(shift) <= 0.17 * width)
    )
    bars = [
        run
        for run in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1)
        if len(run) and run[0] > 1
    ]
    if (
        len(bars) == 2
        and bars[-1][-1] < 1.09 * width
        and all(0.036 * width <= len(run) < 0.38 * width for run in bars)
    ):
        return p - bars[-1][-1] * axis
    return p


def _silhouette(ink, c):
    """Fit a filled arrow even if compression rounds off its two inside corners.

    Five outer corners determine a possible shaft, two shoulders and a
    point. Reconstruct the inner corners and verify the entire silhouette
    against the original ink, including the center. PowerPoint can shear
    an arrow when a group is resized, so measure along its own flat end.
    """
    length = cv2.arcLength(c, True)
    hull = cv2.convexHull(c)
    for fraction in (0.016, 0.011, 0.023, 0.030, 0.007):
        points = cv2.approxPolyDP(hull, fraction * length, True).reshape(-1, 2)
        if len(points) == 5:
            break
    else:
        return
    for i in range(5):
        arrow = np.roll(points, -i, axis=0).astype(float)
        q = arrow[0]
        p = (arrow[2] + arrow[3]) / 2
        span, w = dist(p, q), dist(arrow[2], arrow[3])
        if not (54 <= span <= 910 and max(9, 0.038 * span) < w < 0.53 * span):
            continue
        axis = (q - p) / span
        lateral = (arrow[2] - arrow[3]) / w
        if abs(axis @ lateral) > 0.68:
            continue
        along, across = np.linalg.solve(np.array([axis, lateral]).T, (arrow - p).T)
        shoulder = float((along[1] + along[4]) / 2)
        if (
            not 0.34 * span < shoulder < span - 0.30 * w
            or abs(along[1] - along[4]) > 0.32 * w
            or not 0.656 * w < across[1] < 2.15 * w
            or not 0.656 * w < -across[4] < 2.15 * w
            or abs(across[1] + across[4]) > 0.32 * w
        ):
            continue
        neck = p + shoulder * axis + 0.5 * w * lateral
        model = np.array(
            [q, arrow[1], neck, arrow[2], arrow[3], neck - lateral * w, arrow[4]]
        )
        x, y, u, r = cv2.boundingRect(c)
        shape = np.zeros((r, u), np.uint8)
        expected = np.zeros_like(shape)
        cv2.fillPoly(expected, [np.int32(np.rint(model - [x, y]))], 1)
        cv2.drawContours(shape, [np.int32(c - [x, y])], -1, 1, -1)
        overlap = np.count_nonzero(expected & shape) / np.count_nonzero(
            expected | shape
        )
        if overlap < 0.877 or ink[y : y + r, x : x + u][expected > 0].mean() < 0.85:
            continue
        samples = np.rint(np.linspace(p, q, 56)[2:-2]).astype(int)
        if not ink[samples[:, 1], samples[:, 0]].all() or detached(ink, p, q, w):
            continue
        return _tail(ink, p, axis, lateral, w), q, w


def _families(rgb):
    """Combine fill and outline observations. Count each visible arrow only once."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def masks():
        # Keep the light antialias fringe as a separate observation.
        # Small changes to the flat end can shift a measured shoulder.
        for cut in (190, 156, 115, 215, 224):
            yield np.uint8(gray < cut)
        for _, ink in ridges.inks(rgb, tone=True):
            yield ink

    detected = []
    for ink in masks():
        if ink.mean() > 0.45:
            continue
        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 6000:
            continue
        for c in contours:
            _, _, w, h = cv2.boundingRect(c)
            if (
                min(w, h) < 24
                or not 55 <= max(w, h) <= 980
                or cv2.contourArea(c) < 0.13 * w * h
            ):
                continue
            match = _silhouette(ink, c)
            if not match:
                continue
            p, q, width = match
            if any(
                dist(a, p) < max(10, width) and dist(z, q) < max(9, 0.33 * width)
                for (a, z, _), _, _ in detected
            ):
                continue
            pts = np.rint(np.linspace(p, q, 24)[7:16]).astype(int)
            paint = np.median(rgb[pts[:, 1], pts[:, 0]], axis=0)
            detected.append((match, c, paint))
            if len(detected) > 86:
                return []
    # Require a repeated style to keep isolated decorations out.
    return [
        (triple, contour)
        for triple, contour, paint in detected
        if sum(np.max(abs(other - paint)) < 28 for _, _, other in detected) >= 3
    ]


def _target(point, other, width, faces, owners, scale):
    """Check both a picture and its caption while keeping other objects in play."""
    direction = (point - other) / dist(point, other)
    options = vignettes.candidates(faces, point, direction, scale)
    best = {}
    for score, index in options:
        best.setdefault(owners[index], score)
    winner = vignettes.endpoint(sorted((v, k) for k, v in best.items()))
    if winner is None:
        return
    for _, index in options:
        if owners[index] != winner:
            continue
        shape = faces[index][1]
        if vignettes.clearance(shape, point) > max(
            0.88 * dist(point, other), 2.5 * width
        ):
            continue
        if any(
            vignettes.clearance(shape, point + t * direction) <= 0.23 * scale
            for t in range(0, round(3.4 * scale), 3)
        ):
            return winner


def _mixed(rgb, names, subjects, h):
    """Mixed pictures, hollow panels and captions around broad arrows."""
    if (rgb[::10, ::10].min(axis=2) > 220).mean() < 0.4:
        return
    sprites = _families(rgb)
    if not max(3, 0.51 * len(names)) <= len(sprites) <= min(86, 4 * len(names)):
        return
    mask = np.uint8(rgb.min(axis=2) < 218)
    for (p, q, w), c in sprites:
        cv2.drawContours(mask, [c], -1, 0, -1)
        cv2.drawContours(mask, [c], -1, 0, max(5, round(0.34 * h)))
        a, b = np.rint([p, q]).astype(int)
        cv2.line(mask, a, b, 0, round(w * 1.32))
    for row in names:
        x, y, u, t = row["box"]
        mask[max(0, y - 4) : t + 4, max(0, x - 4) : u + 4] = 0
    plates = list(vignettes.contours(mask, h, size=max(3, round(0.46 * h) | 1)))
    if not 0.8 * len(names) <= len(plates) <= 1.54 * len(names):
        return
    width = median(w for (_, _, w), _ in sprites)
    scale = max(h, min(h * 1.84, width * 1.37))
    labels = vignettes.select(plates, names, scale)
    if len(labels) < 0.8 * len(names):
        return
    nearby = [
        i
        for i, (box, _) in enumerate(plates)
        if i in labels
        or any(
            box_dist(box, tip) < 3 * scale for (p, q, _), _ in sprites for tip in (p, q)
        )
    ]
    plates = [plates[i] for i in nearby]
    labels = {j: labels[i] for j, i in enumerate(nearby) if i in labels}
    sides = vignettes.binding(plates, labels, names)
    faces = list(plates)
    owners = list(range(len(plates)))
    for i, j in labels.items():
        box = names[j]["box"]
        x, y, u, t = box
        faces.append((box, np.int32([[x, y], [u, y], [u, t], [x, t]])[:, None, :]))
        owners.append(i)
    rows = []
    for (p, q, w), _ in sprites:
        a = _target(p, q, w, faces, owners, scale)
        b = _target(q, p, w, faces, owners, scale)
        if a not in labels or b not in labels or a == b:
            continue
        path = np.rint([p, q]).astype(int).tolist()
        rows.append(vignettes.witness(a, b, path, sides, "filled arrows", 1.0))
    covered = {row[k] for row in rows for k in ("a", "b")}
    if len(covered) < 0.76 * len(plates) or len(rows) < max(3, 0.73 * len(sprites)):
        return
    details = dict(
        convention="filled arrows", landmarks=len(plates), tested=len(sprites)
    )
    return sites.finalize(
        sides, rows, True, subjects, details, len(rows) < len(sprites)
    )


def resolve(rgb, lines, subjects):
    words = {token(s) for s in subjects}
    if not 3 <= len(words) == len(subjects) <= 32:
        return
    names = [v for v in lines if token(v["text"]) in words]
    if len(names) < 0.75 * len(words) or len({token(v["text"]) for v in names}) != len(
        names
    ):
        return
    h = median(dimension(v["box"])[1] for v in names)
    if not 10 < h < 85:
        return
    plans = []
    for hue, ink in ridges.inks(rgb, tone=True):
        sprites = list(arrows(ink))
        if not max(3, 0.51 * len(names)) <= len(sprites) <= min(86, 4 * len(names)):
            continue
        shapes = scenes(rgb, sprites, h)
        paths = [path for path, c in sprites]
        if len(shapes) < len(names) * 0.73:
            continue
        plan = vignettes.evaluate(shapes, names, paths, h, subjects, minimum=3)
        if not plan:
            continue
        plan["inspection"].update(convention="filled arrows", hue=hue)
        for row in plan["rows"]:
            row.update(
                stage="filled arrows",
                support=["arrow shoulders", "solid shaft", "panels"],
            )
        plans.append(plan)
    if plans:
        return plans[0] if len(plans) == 1 else None
    return _mixed(rgb, names, subjects, h)
