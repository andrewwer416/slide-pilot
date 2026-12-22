"""A label is a reading, not an endpoint. Build an independent catalog of
overlapping candidate physical objects before choosing between them."""

from math import hypot

import cv2
import numpy as np

from match_reader.labels import area, center, contains, cover, dimension

from . import printmap, shapes


def islands(rgb, words):
    """Inside a visible contour the drawing can be arbitrarily complex.
    Consider open outlines as well as color-filled regions. Suppress thin
    link tails with a morphological opening rather than convexifying them."""
    soft = cv2.GaussianBlur(rgb, (5, 5), 1.14)
    size = max(rgb.shape[:2])
    edges = cv2.Canny(soft, 23, 62)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for mask in (edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)):
        rows, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(rows) > 19500:
            continue
        for c in rows:
            x_left, t, w, h = cv2.boundingRect(c)
            if min(w, h) < 20 or max(w, h) > size * 0.45 or w / h > 8 or h / w > 3:
                continue
            a = cv2.contourArea(c)
            if a < 0.36 * w * h or a < 500:
                continue
            solidity = a / max(cv2.contourArea(cv2.convexHull(c)), 1)
            if solidity < 0.70:
                continue
            # A long tail can contaminate the bounding rectangle even
            # when a visible core is isolated by a little blank space.
            tmp = np.zeros((h + 4, w + 4), np.uint8)
            cv2.drawContours(tmp, [c], -1, 1, -1, offset=(2 - x_left, 2 - t))
            clean = cv2.morphologyEx(
                tmp,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            )
            x, y, r, b = cv2.boundingRect(clean)
            if r * b < 580:
                continue
            box = [x_left + x - 2, t + y - 2, x_left + x - 2 + r - 1, t + y - 2 + b - 1]
            yield box, 0.6 * solidity + 0.4 * min(1.0, a / (r * b))
    # Broad color transitions or shadows may interrupt a contour at one
    # of its corners. Test compact local changes after removing wires.
    for scale in (9, 19):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale, scale))
        blur = cv2.medianBlur(soft, scale)
        # Use a morphology gradient to get large structures without
        # asking for one shared foreground color.
        signal = np.max(
            cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)),
            axis=2,
        )
        mask = cv2.morphologyEx((signal >= 21).astype("uint8"), cv2.MORPH_CLOSE, kernel)
        for x_left, t, r, b in words:
            mask[max(0, t - 2) : b + 3, max(0, x_left - 2) : r + 3] = 0
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n > 6000:
            continue
        for x_left, t, w, h, a in stats[1:]:
            if (
                min(w, h) < 30
                or not 0.42 <= w / h < 6
                or max(w, h) > 0.37 * size
                or a < 300
            ):
                continue
            yield (
                list(map(int, (x_left + 1, t + 1, x_left + w - 2, t + h - 2))),
                0.55 + 0.25 * min(1.0, a / (w * h)),
            )


def scale_family(b, boxes):
    if len(boxes) < 2:
        return 0
    size = dimension(b)
    alike = (
        np.max(abs(np.array([dimension(v) for v in boxes]) / size - 1), axis=1) < 0.19
    )
    return sum(1 for i in np.flatnonzero(alike) if area(cover(b, boxes[i])) == 0)


def proposals(rgb, objects, words):
    inventory = []
    for z in objects:
        box = z["box"]
        if min(dimension(box)) < 16 or max(dimension(box)) > max(rgb.shape[:2]) * 0.43:
            continue
        inventory.append((box, z.get("fit", 0.8), z["kind"]))
    for box, fit in islands(rgb, words):
        inventory.append((box, fit, "patch"))
    retained = []
    for b, f, k in sorted(
        inventory, key=lambda p: -(0.44 * p[1] + 0.56 * min(1, area(p[0]) / 4000))
    ):
        if any(printmap.iou(b, c[0]) > 0.85 for c in retained):
            continue
        retained.append((b, f, k))
        if len(retained) >= 240:
            break
    boxes = [b for b, f, k in retained]
    strengths = shapes.support(rgb, boxes) if boxes else []
    catalog = []
    for (b, f, k), (disc, rect, edge) in zip(retained, strengths):
        fit = max(rect, disc)
        if disc > rect + 0.14 and disc > 0.41:
            k = "oval"
        elif rect > disc + 0.16 and rect > 0.31:
            k = "panel"
        x_left, t, r, y = b
        crop = rgb[t:y:2, x_left:r:2].reshape(-1, 3)
        # Restrict repeated-size voting to separate occurrences.
        peers = min(8, scale_family(b, boxes))
        texture = float(min(np.max(np.std(crop, axis=0)) / 48.0, 1.0))
        catalog.append(
            dict(
                box=b,
                kind=k,
                extent=round(float(f), 3),
                fit=round(float(fit), 3),
                edge=round(float(edge), 3),
                peers=peers,
                texture=round(texture, 3),
            )
        )
    return catalog


def touch(box, word):
    width, height = dimension(box)
    x, y = center(word)
    u, v = dimension(word)
    a, b = center(box)
    inside = area(cover(box, word)) / max(1, u * v)
    if inside > 0.77:
        # Text printed inside the object.
        if max(width, height) > max(u, v) * 8.0 and width * height > 40 * u * v:
            return
        if height < v * 0.98 or width < u * 0.84:
            return
        return ("contains", abs(x - a) / width + abs(y - b) / height)
    if inside > 0.38 or min(width, height) < 0.56 * v:
        return
    if max(width, height) > 13 * v:
        return
    dx, dy = abs(x - a), abs(y - b)
    gx = max(0, dx - 0.5 * (u + width))
    gy = max(0, dy - 0.5 * (v + height))
    gap = hypot(gx, gy)
    if gap > min(106, max(v * 1.75, 0.48 * max(width, height))):
        return
    vertical = dy / (height + v) > dx / (width + u)
    if inside > 0 and not contains(box, (x, y)):
        # A caption tucked into an irregular silhouette may overlap its
        # bounding rectangle. Use the side the lettering extends beyond.
        vertical = dy / height > dx / width
    cross = dx / max(width, u) if vertical else dy / max(height, v)
    if cross > 0.61:
        return
    side = (
        ("above" if y < b else "below") if vertical else ("left" if x < a else "right")
    )
    return side, 1.23 * cross + 0.55 * gap / max(v, 0.34 * min(width, height))


def hypotheses(sites, inventory):
    words = [v["source"]["box"] for v in sites]
    center_mass = [center(b) for b in words]
    options = [[] for _ in words]
    for item in inventory:
        box = item["box"]
        hit = [i for i, q in enumerate(center_mass) if contains(box, q)]
        if len(hit) > 1:
            continue
        for i, w in enumerate(words):
            if hit and i not in hit:
                continue
            association = touch(box, w)
            if not association:
                continue
            side, distance = association
            if side != "contains":
                if any(
                    j != i and area(cover(box, b)) > 0.19 * area(b)
                    for j, b in enumerate(words)
                ):
                    continue
            prior = 0.33 * item["extent"] + 0.26 * item["fit"] + 0.13 * item["edge"]
            prior += 0.18 * min(1.0, item["peers"] / 4)
            if side == "contains":
                prior += 0.18
            else:
                prior += 0.24 * item["texture"] - 0.12
            prior -= 0.96 * distance
            options[i].append(
                dict(
                    item,
                    side=side,
                    cost=round(float(distance), 3),
                    rank=round(float(prior), 3),
                )
            )
    for i, q in enumerate(options):
        q.sort(key=lambda v: -v["rank"])
        initial = sites[i]
        b = initial["box"]
        match = max(
            (v for v in q if printmap.iou(v["box"], b) > 0.71),
            key=lambda v: printmap.iou(v["box"], b),
            default=None,
        )
        if match:
            match["rank"] += 0.13
            match["initial"] = True
        else:
            q.append(
                dict(
                    box=b,
                    kind=initial["kind"],
                    side=initial.get("caption_side", "contains"),
                    initial=True,
                    rank=0.53 if initial["kind"] == "word" else 0.64,
                )
            )
        q.sort(key=lambda v: -v["rank"])
        del q[9:]
    return options
