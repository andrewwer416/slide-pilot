"""Check both sides of a potential endpoint before advertising a proposal."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from endpoint_review.pages import areas
from endpoint_review.review import pair, samples
from photo_review.__main__ import main
from slide_core import connection_graph, render_pdf
from stroke_review.verify import same_ink

from .named_only import filter_report
from .notes import backed
from .review import review as primary


def sample_arm(rgb, pts, scale):
    """Estimate the color of a thin line from self-contrast on each side."""
    delta = pts[1] - pts[0]
    length = np.linalg.norm(delta)
    if length < 12 * scale:
        return
    unit = delta / length
    side = np.array([-unit[1], unit[0]])
    t = np.arange(2, min(34, length / scale - 1))
    grid = pts[0] + scale * (unit * t[:, None, None] + np.arange(-6, 7)[:, None] * side)
    x, y = np.rint(grid).astype(int).transpose(2, 0, 1)
    strip = rgb[y.clip(0, rgb.shape[0] - 1), x.clip(0, rgb.shape[1] - 1)].astype(float)
    bg = (strip[:, 0] + strip[:, -1]) / 2
    core = strip[:, 3:-3]
    diff = core - bg[:, None]
    level = abs(diff).max(2)
    pick = level.argmax(1)
    good = (level.max(1) > 35) & (abs(strip[:, 0] - strip[:, -1]).max(1) < 35)
    if good.mean() < 0.31 or good.sum() < 4:
        return
    ink = core[np.arange(len(pick)), pick][good]
    # Antialiasing creates a much paler sample at one end of a thin dash.
    # Estimate the foreground from the highest-contrast half of each arm.
    strength = level.max(1)[good]
    med = np.median(ink[strength >= np.median(strength)], axis=0)
    if np.mean(abs(ink - med).max(1) < 55) < 0.72:
        return
    return unit, med


def continues(rgb, pts, box, scale):
    """Look through a short interruption for the same ink on the far side."""
    sampled = sample_arm(rgb, pts, scale)
    if sampled is None:
        return False
    unit, ink = sampled
    t = np.arange(0, 90)
    ray = pts[0] - scale * unit * t[:, None]
    inside = ((ray >= box[:2]) & (ray <= box[2:])).all(1)
    if not inside.any():
        return False
    distance = np.flatnonzero(inside)[-1]
    if not 5 <= distance <= 47:
        return False
    side = np.array([-unit[1], unit[0]])
    # Allow curvature but keep one consistent offset on the far side.
    rows = ray[distance + 4 : distance + 28]
    coords = rows[:, None, :] + scale * np.arange(-14, 15)[:, None] * side
    x, y = np.rint(coords).astype(int).transpose(2, 0, 1)
    if x.min() < 0 or y.min() < 0 or x.max() >= rgb.shape[1] or y.max() >= rgb.shape[0]:
        return False
    strip = rgb[y, x].astype(float)
    level = abs(strip - ink).max(2)
    bg = np.median(strip, axis=1)
    ok = (level < 60) & (abs(strip - bg[:, None]).max(2) > 42)
    for slope in np.linspace(-0.38, 0.38, 9):
        shifted = 14 + slope * np.arange(len(rows))[:, None]
        for offset in range(-7, 8):
            match = ok & (abs(np.arange(29) - shifted - offset) <= 2)
            if match.any(1).mean() >= 0.65:
                return True
    return False


def paired_stubs(rgb, contacts, scale):
    """An annotation covering several separate tracks can split all of them.
    Require two unambiguous pairs with separated ports and two distinct inks.
    """
    size = len(contacts)
    if size not in (4, 6, 8) or len({i for i, _, _ in contacts}) != size:
        return []
    arms = [sample_arm(rgb, p, scale) for _, p, _ in contacts]
    if not all(arms):
        return []
    edges = []
    for i, j in combinations(range(size), 2):
        a, x, _ = contacts[i]
        b, y, _ = contacts[j]
        if a == b:
            continue
        u, c = arms[i]
        v, d = arms[j]
        gap = y[0] - x[0]
        length = np.linalg.norm(gap)
        dashed = [contacts[k][2]["method"] == "dash sequence" for k in (i, j)]
        if dashed[0] != dashed[1]:
            continue
        # Dashes can vary markedly in brightness with sampling phase. Their
        # hue must be consistent, even when their luminance differs.
        if abs(c - d).max() > 44 and not (
            all(dashed)
            and min(np.ptp(c), np.ptp(d)) > 12
            and np.max(abs((c - c.mean()) - (d - d.mean()))) < 12
            and abs(c.mean() - d.mean()) < 75
        ):
            continue
        if not 7 * scale <= length <= 32 * scale:
            continue
        if min(-u @ gap, v @ gap) / length < 0.965 or -u @ v < 0.94:
            continue
        edges.append((i, j))
    if len(edges) * 2 != size or len({v for e in edges for v in e}) != size:
        return []
    for first, second in combinations(edges, 2):
        if abs(arms[first[0]][1] - arms[second[0]][1]).max() < 46:
            return []
        if (
            min(
                np.linalg.norm(contacts[i][1][0] - contacts[j][1][0])
                for i in first
                for j in second
            )
            < 15 * scale
        ):
            return []
    result = []
    for i, j in edges:
        a, x, _ = contacts[i]
        b, y, _ = contacts[j]
        path = np.vstack([x[::-1], y]) / (rgb.shape[1], rgb.shape[0])
        if len(path) > 48:
            return []
        result.append(
            dict(
                a=a,
                b=b,
                path=path.tolist(),
                proposed=True,
                method="paired strokes under annotation",
            )
        )
    return result


def arrow_tip(rgb, n, points):
    """Ignore a recognized arrow fused with the first or last glyph of a caption."""
    if not n.get("bare"):
        return
    text = n.get("preferred", "").strip()
    if not text:
        return
    direction = 1 if text[0] == "→" else -1 if text[-1] == "←" else 0
    if not direction:
        return
    delta = points[1] - points[0]
    if direction * delta[0] >= 0 or abs(delta[1]) > 0.25 * abs(delta[0]):
        return
    x, y, r, b = np.rint(
        np.array(n["box"]) * (rgb.shape[1], rgb.shape[0], rgb.shape[1], rgb.shape[0])
    ).astype(int)
    h = b - y
    if (
        h < 10
        or r - x < 2.5 * h
        or abs(points[0, 0] - (x if direction == 1 else r)) > 0.2 * h
    ):
        return
    patch = rgb[y:b, x:r][:, ::direction].astype(float)
    flags = abs(patch - np.median(patch, axis=(0, 1))).max(2) > 46
    # The arrow narrows to its tip while the following glyph has ascenders.
    occupied = flags.sum(0)
    span = np.where(flags.any(0), h - flags.argmax(0) - flags[::-1].argmax(0), 0)
    idx = np.flatnonzero((span > 0.56 * h) & (occupied > 0.15 * h))
    if not len(idx):
        return
    cut = idx[0]
    if not 0.45 * h < cut < 1.2 * h:
        return
    if (
        max(occupied[: cut // 2]) < 0.28 * h
        or np.mean(occupied[cut * 2 // 3 : cut]) > 0.28 * h
    ):
        return
    points[0, 0] = x + cut if direction == 1 else r - cut


def screened(image, extra, known):
    rgb = np.asarray(image)
    scale = max(image.size) / 1000
    nodes = {n["id"]: n for n in extra["nodes"]}
    groups = defaultdict(list)
    indexed = [samples(p, image.size) for p in known]
    result = []
    for raw in extra["paths"]:
        if not raw["proposed"]:
            result.append(raw)
            continue
        if any(
            same_ink(samples(raw, image.size), trace, max(3, 5 * scale))
            for trace in indexed
        ):
            continue
        path = dict(raw)
        points = np.array(path["path"]) * image.size
        for k, other, pts in (("a", "b", points), ("b", "a", points[::-1])):
            node = nodes[path[k]]
            arrow_tip(rgb, node, pts)
            if not node.get("bare") or not node.get("quad"):
                continue
            quad = np.asarray(node["quad"]) * image.size
            if backed(image, quad):
                groups[path[k]].append((path[other], pts, path))
        path["path"] = (points / image.size).tolist()
        result.append(path)
    skip = set()
    occupied = {pair(p) for p in known + result}
    for key, records in groups.items():
        replacements = []
        if all(not nodes[other].get("bare") for other, _, _ in records):
            replacements = paired_stubs(rgb, records, scale)
        if (
            replacements
            and len({pair(p) for p in replacements}) == len(replacements)
            and all(pair(p) not in occupied for p in replacements)
        ):
            result.extend(replacements)
            occupied.update(map(pair, replacements))
            skip.update(id(p) for _, _, p in records)
        elif len(records) == 1:
            _, pts, p = records[0]
            if continues(
                rgb, pts, np.asarray(nodes[key]["box"]) * (image.size * 2), scale
            ):
                skip.add(id(p))
    return [p for p in result if id(p) not in skip]


def adjust(report, row, pdf):
    report = filter_report(report)
    if not report or "endpoint_review" not in report:
        return report
    extra = report["endpoint_review"]
    graph = connection_graph(row) or dict(paths=[])
    edge, _ = areas(pdf, row["page"])
    with render_pdf(pdf, row["page"], edge or 1600) as image:
        paths = screened(image, extra, graph["paths"])
    return filter_report(dict(report, endpoint_review=dict(extra, paths=paths)))


def review(row, pdf):
    return adjust(primary(row, pdf), row, pdf)


if __name__ == "__main__":
    main(measure=review, title="Endpoint continuation trial", description=__doc__)
