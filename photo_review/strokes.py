"""Independent stroke review for RGB scans with detected subject regions.

Preserve measured paths and reject ambiguous endpoints. A proposed route is
evidence for inspection, especially where a small caption obscures the stroke.
"""

import math
import re

from connector_evidence import (
    _ambiguous_photo_line,
    _interrupted_photo_line,
    _photo_panels,
)


def contrast(image):
    from PIL import ImageChops

    # Local maximum contrast against both sides of a thin stroke in any colour band
    masks = []
    for band in image.split():
        for x, y in ((3, 0), (0, 3)):
            u, v = ImageChops.offset(band, x, y), ImageChops.offset(band, -x, -y)
            masks.extend(
                (
                    ImageChops.subtract(band, ImageChops.lighter(u, v)),
                    ImageChops.subtract(ImageChops.darker(u, v), band),
                )
            )
    out = masks[0]
    for mask in masks[1:]:
        out = ImageChops.lighter(out, mask)
    return out


def segments(image, boxes):
    from PIL import Image

    scale = max(image.size) / 1000
    mask = contrast(image).point([0] * 12 + [255] * 244)
    for box in boxes:
        mask.paste(0, box)
    lines = []
    for axis, im in enumerate((mask, mask.transpose(Image.Transpose.TRANSPOSE))):
        w, h = im.size
        data = im.tobytes()
        for j in range(4, h - 4):
            row = data[j * w : (j + 1) * w]
            runs = [(r.start(), r.end() - 1) for r in re.finditer(rb"\xff{2,}", row)]
            if not runs:
                continue

            def append(a, b, dashed):
                if b - a < scale * 20:
                    return
                start = (a, j) if not axis else (j, a)
                end = (b, j) if not axis else (j, b)
                lines.append((start, end, dashed))

            for a, b in runs:
                append(a, b, False)
            gaps = [c - b - 1 for (a, b), (c, d) in zip(runs, runs[1:])]
            k = 0
            while k < len(gaps):
                if gaps[k] > 7 * scale:
                    k += 1
                    continue
                p = k
                while k < len(gaps) and gaps[k] <= 7 * scale:
                    k += 1
                if k - p < 5:
                    continue
                lengths = [b - a + 1 for a, b in runs[p : k + 1]]
                if not 3 <= sorted(lengths)[len(lengths) // 2] <= 12 * scale:
                    continue
                if sum(3 <= x <= 12 * scale for x in lengths) < 0.78 * len(lengths):
                    continue
                append(runs[p][0], runs[k][1], True)
    return lines


def simplify(lines, scale):
    clean = []
    for a, b, d in sorted(lines, key=lambda item: -math.dist(item[0], item[1])):
        axis = int(a[0] == b[0])
        if any(
            c[axis] != e[axis]
            and abs(a[1 - axis] - c[1 - axis]) <= 2
            and c[axis] - 3 <= a[axis]
            and b[axis] <= e[axis] + 3
            for c, e, _ in clean
        ):
            continue
        clean.append((a, b, d))
    return clean


def cover(image, x, y):
    # A horizontal colored label, several pixels tall on a flat background.
    w, h = image.size
    if x < 14 or x >= w - 14 or y < 3 or y >= h - 3:
        return False
    from collections import Counter

    data = Counter(
        {v: n for n, v in image.crop((x - 13, y - 2, x + 14, y + 3)).getcolors()}
    )
    return data.most_common(1)[0][1] >= 55


def join_occluded(image, lines, scale):
    out = []
    for a, b, d in lines:
        if a[0] != b[0]:
            out.append((a, b, d))
            continue
        for c, e, _ in lines:
            if (
                c[0] != e[0]
                or abs(c[0] - b[0]) > 1
                or not 8 * scale < c[1] - b[1] < 24 * scale
            ):
                continue
            if (
                b[0] >= 14
                and b[1] >= 3
                and b[1] + 4 < image.height
                and all(cover(image, b[0], j) for j in range(b[1] + 3, c[1] - 3, 3))
            ):
                left = image.getpixel(b)
                right = image.getpixel(c)
                if max(abs(x - y) for x, y in zip(left, right)) > 95:
                    continue
                # Require a sharp change at the boundary of the occluding patch.
                x = b[0]
                if (
                    max(
                        abs(u - v)
                        for u, v in zip(
                            image.getpixel((x - 5, b[1] - 3)),
                            image.getpixel((x - 5, b[1] + 4)),
                        )
                    )
                    > 35
                ):
                    b = (a[0], e[1])
        out.append((a, b, d))
    return simplify(out, scale)


def ink_extension(image, x, y, top):
    pixel = image.load()
    return all(
        max(abs(a - b) for a, b in zip(pixel[x, j], pixel[x, y])) < 32
        for j in range(top, min(y, top + 4))
    )


def axial(image, lines, boxes, scale):
    def nearby(point, other):
        x, y = point
        axis = int(x == other[0])
        sign = 1 if point[axis] > other[axis] else -1
        goal = tuple(
            p + sign * max(11, scale * 11) * (idx == axis)
            for idx, p in enumerate(point)
        )
        owners = [
            k
            for k, (a, b, c, d) in boxes.items()
            if a <= goal[0] <= c
            and b <= goal[1] <= d
            and (
                k == "elbow"
                or max(a - x, b - y, x - c, y - d) <= max(2, 2 * scale)
                or (axis and y > d and ink_extension(image, x, y, d))
            )
        ]
        if not owners and axis and sign > 0 and x > 6 and 3 < y < image.height - 4:
            owners = [
                k
                for k, (a, b, c, d) in boxes.items()
                if a < x < c
                and 8 * scale < b - y < 24 * scale
                and all(cover(image, x, j) for j in range(y + 3, b - 2, 3))
                and max(
                    abs(u - v)
                    for u, v in zip(
                        image.getpixel((x - 6, y - 3)), image.getpixel((x - 6, y + 4))
                    )
                )
                > 35
            ]
        return owners[0] if len(owners) == 1 else None

    def turns(line, side):
        point = line[side]
        axis = int(line[0][0] == line[1][0])
        return [
            (i, j)
            for i, c in enumerate(lines)
            if c[0][axis] == c[1][axis]
            for j in (0, 1)
            if math.dist(point, c[j]) <= max(5, 5 * scale)
        ]

    for line in lines:
        for side in (0, 1):
            start = nearby(line[side], line[1 - side])
            if start is None:
                continue
            x, y = line[side]
            if (
                start != "elbow"
                and x == line[1 - side][0]
                and y < boxes[start][1] - 6 * scale
            ):
                y = boxes[start][1] - 1
            if (
                start != "elbow"
                and x == line[1 - side][0]
                and y > boxes[start][3] + 5 * scale
                and ink_extension(image, x, y, boxes[start][3])
            ):
                y = boxes[start][3]
            chain = [(x, y)]
            current = line
            seen = set()
            while current not in seen and len(seen) < 24:
                seen.add(current)
                tip = current[1 - side]
                end = nearby(tip, current[side])
                if end == "elbow":
                    break
                if end is not None:
                    if end != start:
                        x, y = tip
                        if x == current[side][0] and y < boxes[end][1] - 6 * scale:
                            tip = (x, boxes[end][1] - 1)
                        if (
                            x == current[side][0]
                            and y > boxes[end][3] + 5 * scale
                            and ink_extension(image, x, y, boxes[end][3])
                        ):
                            tip = (x, boxes[end][3])
                        yield start, end, chain + [tip]
                    break
                choices = turns(current, 1 - side)
                if len(choices) != 1:
                    break
                i, side = choices[0]
                if len(turns(lines[i], side)) != 1:
                    break
                joint = tuple(
                    b if p == q else a
                    for a, b, p, q in zip(tip, lines[i][side], lines[i][0], lines[i][1])
                )
                chain.append(joint)
                current = lines[i]


def refine(image, nodes, paths, row=None):
    w, h = image.size
    if image.mode != "RGB" or max(w, h) > 2000 or min(w, h) < 64:
        return nodes, paths
    scale = max(w, h) / 1000
    photos = _photo_panels(image)
    if not 2 <= len(photos) <= 32:
        return nodes, paths
    used = {p[k] for p in paths for k in ("a", "b")}
    boxes = {}
    for a, b, c, d in photos:
        matches = [
            n
            for n in nodes
            if a < (n["box"][0] + n["box"][2]) / 2 < c
            and b < (n["box"][1] + n["box"][3]) / 2 < d
            and n["box"][0] < (a + c) / 2 < n["box"][2]
            and n["box"][1] < (b + d) / 2 < n["box"][3]
        ]
        if len(matches) == 1:
            boxes[matches[0]["id"]] = tuple(
                round(v * j) for v, j in zip((a, b, c, d), image.size * 2)
            )
    if len(set(boxes) - used) < 2:
        return nodes, paths
    raw = segments(image, boxes.values())
    if len(raw) > 1200:
        return nodes, paths
    lines = join_occluded(image, simplify(raw, scale), scale)
    if len(lines) > 300:
        return nodes, paths

    def blank(start, other):
        x, y = start
        if other[1] != y or y < 3 or y >= h - 3:
            return False
        step = 1 if other[0] > x else -1
        px = image.load()
        return all(
            max(
                abs(c - d) for c, d in zip(px[x + i * step, y], px[x + i * step, y + j])
            )
            < 12
            for i in (0, 1)
            for j in (-3, 3)
        )

    extra = {}
    mask = contrast(image)
    for a, b, line in axial(image, lines, boxes, scale):
        if a in used or b in used:
            continue
        p = dict(
            a=a,
            b=b,
            path=[[(x + 0.5) / w, (y + 0.5) / h] for x, y in line],
            confidence=0.77,
            method="raster review",
        )
        if any(
            mask.crop((x - 1, y - 1, x + 2, y + 2)).getextrema()[1] < 12
            for x, y in line[1:-1]
        ):
            continue
        if blank(line[0], line[1]) or blank(line[-1], line[-2]):
            continue
        if len(line) < 3:
            continue
        if len(line) == 3:
            corner = line[1]
            if any(
                math.dist(pt, corner) < 14 * scale and math.dist(pt, corner) > 4 * scale
                for item in lines
                for pt in item[:2]
            ):
                continue
        if _ambiguous_photo_line(image, p):
            continue
        if _interrupted_photo_line(image, p) and not regular(image, line):
            continue
        extra[frozenset((a, b))] = p
    for a, b, line in diagonals(image, boxes, used, lines):
        if a in used or b in used:
            continue
        p = dict(
            a=a,
            b=b,
            path=[[(x + 0.5) / w, (y + 0.5) / h] for x, y in line],
            confidence=0.75,
            method="raster review",
        )
        if not _ambiguous_photo_line(image, p) and not _interrupted_photo_line(
            image, p
        ):
            extra[frozenset((a, b))] = p
    return nodes, list(paths) + [
        p
        for k, p in extra.items()
        if all(k == other or not k.intersection(other) for other in extra)
    ]


def regular(image, line):
    px = image.load()
    ok = 0
    for (x, y), (u, v) in zip(line, line[1:]):
        if math.dist((x, y), (u, v)) < 40:
            continue
        moving = int(y != v)
        data = []
        for i in range(
            min((x, y)[moving], (u, v)[moving]) + 3,
            max((x, y)[moving], (u, v)[moving]) - 3,
        ):
            c = [x, y]
            c[moving] = i
            c[1 - moving] -= 4
            b = px[tuple(c)]
            c[1 - moving] += 4
            data.append(max(abs(a - z) for a, z in zip(px[tuple(c)], b)))
        if not data:
            continue
        high = max(data)
        peaks = []
        for i in range(1, len(data) - 1):
            if (
                data[i] < data[i - 1]
                and data[i] <= data[i + 1]
                and data[i] < 0.6 * high
            ):
                peaks.append(i)
        if len(peaks) >= 4:
            period = sorted(b - a for a, b in zip(peaks, peaks[1:]))[len(peaks) // 2]
            if 4 <= period <= 18 and sum(
                abs(b - a - period) <= 2 for a, b in zip(peaks, peaks[1:])
            ) >= 0.6 * (len(peaks) - 1):
                ok += 1
    return ok >= 2


def diagonals(image, boxes, used, lines):
    # Look for end stubs outside photo edges. Require full-length straight support.
    w, h = image.size
    mask = contrast(image)
    for box in boxes.values():
        mask.paste(0, box)
    px = mask.load()
    starts = []
    for key, (item, t, r, b) in boxes.items():
        if key in used:
            continue
        for point in [(x, y) for x in (item - 4, r + 3) for y in range(t, b)] + [
            (x, y) for y in (t - 4, b + 3) for x in range(item, r)
        ]:
            x, y = point
            if 1 <= x < w - 1 and 1 <= y < h - 1 and px[x, y] > 55:
                if starts and math.dist(starts[-1][1], point) < 2:
                    continue
                starts.append((key, point))
    if len(starts) > 70 or len(lines) > 150:
        return
    endings = [(None, p) for a, b, d in lines for p in (a, b) if math.dist(a, b) > 30]
    for i, (key, (x, y)) in enumerate(starts):
        for target, (u, v) in starts[:i] + endings:
            if key == target:
                continue
            dx, dy = u - x, v - y
            steps = max(abs(dx), abs(dy))
            if steps < max(32, w * 0.12) or min(abs(dx), abs(dy)) < 0.06 * steps:
                continue
            horizontal = abs(dx) > abs(dy)

            def hit(q):
                a, b = round(x + dx * q / steps), round(y + dy * q / steps)
                if not 1 <= a < w - 1 or not 1 <= b < h - 1:
                    return 0
                return max(
                    px[a + k * (not horizontal), b + k * horizontal] for k in (-1, 0, 1)
                )

            if min(hit(q) for q in range(10, steps - 10, 18)) < 15:
                continue
            if min(hit(q) for q in range(3, steps - 3)) < 12:
                continue
            if target is not None:
                yield key, target, [(x, y), (u, v)]
            else:
                # Link a straight approach to a genuine elbow, never to the middle of a run.
                for end, point in (
                    (a, b) if math.dist(b, (u, v)) < 3 else (b, a)
                    for a, b, d in lines
                    if min(math.dist(a, (u, v)), math.dist(b, (u, v))) < 3
                ):
                    if abs(dx * (end[0] - u) + dy * (end[1] - v)) > 0.55 * math.hypot(
                        dx, dy
                    ) * math.dist(end, (u, v)):
                        continue
                    for a, b, chain in axial(
                        image,
                        lines,
                        dict(boxes, elbow=(u - 15, v - 15, u + 15, v + 15)),
                        max(w, h) / 1000,
                    ):
                        if a == "elbow" and b != key and math.dist(chain[0], point) < 3:
                            yield key, b, [(x, y)] + chain
