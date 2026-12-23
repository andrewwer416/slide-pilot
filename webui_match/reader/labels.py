"""Place native text and visible text regions into a single slide coordinate frame."""

import threading
from math import hypot, isfinite

import cv2
import numpy as np


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def dimension(b):
    return b[2] - b[0], b[3] - b[1]


def area(b):
    w, h = dimension(b)
    return max(0, w) * max(0, h)


def cover(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def contains(b, p, pad=0):
    return b[0] - pad <= p[0] <= b[2] + pad and b[1] - pad <= p[1] <= b[3] + pad


def box_dist(b, p):
    x, y = p
    return hypot(max(0, b[0] - x, x - b[2]), max(0, b[1] - y, y - b[3]))


def union(boxes):
    left_edge, t, r, b = zip(*boxes)
    return min(left_edge), min(t), max(r), max(b)


def native(pdf, page, shape):
    """Join nearby letters on a baseline, including rotated, split PDF runs."""
    if not pdf:
        return []
    import ctypes as ct

    import pypdfium2 as p
    import pypdfium2.raw as raw

    with (
        vars(p).setdefault("_slide_pilot_render_lock", threading.Lock()),
        p.PdfDocument(pdf) as doc,
    ):
        pg = doc[page - 1]
        if pg.get_rotation():
            return []
        x0, y0, x1, y1 = pg.get_bbox()
        height, width = shape[:2]
        sx = width / max(0.1, x1 - x0)
        sy = height / max(0.1, y1 - y0)
        tx = pg.get_textpage()
        if tx.count_chars() > 12000:
            return []
        current = []
        letters = []
        space = False
        result = []
        stamp = None

        def style(i):
            rgba = [ct.c_uint() for _ in range(4)]
            if not raw.FPDFText_GetFillColor(tx, i, *rgba):
                return None
            buf = ct.create_string_buffer(180)
            flags = ct.c_int()
            n = raw.FPDFText_GetFontInfo(tx, i, buf, len(buf), flags)
            size = raw.FPDFText_GetFontSize(tx, i)
            if not n or n > 180 or not isfinite(size):
                return None
            return [
                buf.value.decode("utf-8", "replace"),
                round(size, 1),
                *[t.value for t in rgba],
            ]

        def emit():
            if current:
                box = union(current)
                if area(box) > 0:
                    text = "".join(letters)
                    # Keep the actual glyph bounds around a space. PDFium
                    # can emit two neighboring captions on one baseline.
                    words = []
                    start = 0
                    parts = text.split()
                    if sum(map(len, parts)) == len(current):
                        for word in parts:
                            stop = start + len(word)
                            words.append((word, list(union(current[start:stop]))))
                            start = stop
                    result.append(
                        dict(
                            box=list(box),
                            text=text,
                            kind="native",
                            style=stamp,
                            words=words,
                        )
                    )
            current.clear()
            letters.clear()

        for i in range(tx.count_chars()):
            char = tx.get_text_range(i, 1)
            if char in ("\r", "\n"):
                emit()
                space = False
                continue
            if char.isspace():
                space = True
                continue
            if not char or not char.isprintable():
                continue
            left_edge, b, r, t = tx.get_charbox(i)
            if not all(map(isfinite, (left_edge, b, r, t))):
                continue
            rect = (
                round((left_edge - x0) * sx),
                round((y1 - t) * sy),
                round((r - x0) * sx),
                round((y1 - b) * sy),
            )
            if not contains((0, 0, width, height), center(rect)) or area(rect) == 0:
                continue
            if current:
                before = current[-1]
                h = max(max(e[3] - e[1] for e in current[-6:]), rect[3] - rect[1], 5)
                gap = rect[0] - before[2]
                off = abs(center(rect)[1] - center(before)[1])
                if (
                    gap > h * 0.92 + 3
                    or gap < -h * 1.6
                    or off > h * 0.97 + 2
                    or len(letters) >= 150
                ):
                    emit()
                elif space:
                    letters.append(" ")
            space = False
            if not current:
                stamp = style(i)
            current.append(rect)
            letters.append(char)
        emit()
        return result


def regions(binary, limit):
    n, index, stats, _ = cv2.connectedComponentsWithStats(binary)
    candidates = [
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h, a in stats[1:]
        if a >= limit and h >= 6 and w >= 4
    ]
    return sorted(candidates, key=area, reverse=True)[:160]


def printed(layers):
    """Find text before asking any reader for its spelling."""
    c = layers[3]
    m = cv2.morphologyEx(
        (c >= 106).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 6), np.uint8)
    )
    boxes = regions(m, 68)
    ordered = []
    for b in sorted(boxes, key=lambda v: (v[0], v[1])):
        x, y = center(b)
        w, h = dimension(b)
        if h < 7:
            continue
        place = None
        for i, a in enumerate(ordered):
            u, v = center(a)
            wa, ha = dimension(a)
            gap = b[0] - a[2]
            if (
                -4 <= gap < 0.7 * max(h, ha)
                and abs(y - v) < 0.33 * max(ha, h)
                and min(h, ha) >= max(h, ha) * 0.44
            ):
                place = i
        if place is None:
            ordered.append(b)
        else:
            ordered[place] = union([b, ordered[place]])
    return [dict(box=list(b), text="", kind="visual") for b in ordered]


def candidates(layers, pdf, page, rgb=None):
    h, w = layers.shape[1:]
    lines = native(pdf, page, (h, w))
    if lines and rgb is not None:
        from .visibility import contribution

        mask = contribution(pdf, page, rgb)
        if mask is not None:

            def legible(item):
                x, y, u, v = item["box"]
                delta = mask[max(0, y) : v, max(0, x) : u]
                return delta.size and np.count_nonzero(delta > 6) >= max(
                    3, 0.045 * delta.size
                )

            lines = [label_entry for label_entry in lines if legible(label_entry)]
            for line in lines:
                words = line.get("words")
                if words and not all(legible({"box": b}) for _, b in words):
                    # A hidden run next to visible print must not become
                    # a new endpoint based on its PDF coordinates alone.
                    line.pop("words")
    labels = native_lines(lines)
    for visual in printed(layers):
        b = visual["box"]
        if any(
            box_dist(b, center(m["box"])) < 4
            or box_dist(m["box"], center(b)) < 5
            or area(cover(m["box"], b)) > 0.23 * area(b)
            for m in labels
        ):
            continue
        labels.append(visual)

    def order(item):
        x, y = center(item["box"])
        return (int(y / 34), x, y)

    return sorted(labels, key=order)


def chips(labels, shape):
    """Filter long paragraphs, edge furniture, and very small fragments for gallery reads."""
    h, w = shape[:2]
    scale = max(h, w) / 1680
    indices = []
    for i, label in enumerate(labels):
        b = label["box"]
        x, y = center(b)
        width, height = dimension(b)
        if (
            label["kind"] == "native"
            or not 0.087 * h < y < 0.946 * h
            or width > 0.36 * w
            or height > 0.14 * h
        ):
            continue
        if width < 12 * scale or height < 9 * scale or width < height * 0.56:
            continue
        indices.append(i)
    return indices[:54]


def native_lines(labels):
    """Rejoin fragments some PDF exporters emit as distinct objects per glyph."""
    runs = []
    for line in sorted(labels, key=lambda label_entry: label_entry["box"][0]):
        b = line["box"]
        x, y = center(b)
        w, h = dimension(b)
        found = []
        for i, item in enumerate(runs):
            a = item["tail"]
            u, v = center(a)
            _, height = dimension(a)
            gap = b[0] - a[2]
            scale = max(h, height)
            if (
                -scale * 0.23 <= gap <= scale * 1.28
                and abs(y - v) <= scale * 0.46
                and min(h, height) > 0.33 * scale
            ):
                found.append((abs(gap) + abs(y - v), i))
        if not found:
            runs.append(
                dict(line, tail=b, words=list(line.get("words") or [(line["text"], b)]))
            )
        else:
            _, idx = min(found)
            item = runs[idx]
            a = item["tail"]
            spacer = " " if b[0] - a[2] >= 0.27 * max(h, dimension(a)[1]) else ""
            words = list(line.get("words") or [(line["text"], b)])
            if not spacer:
                # Exporters often split one word into multiple font runs.
                prefix, left = item["words"].pop()
                suffix, right = words[0]
                words[0] = (prefix + suffix, list(union([left, right])))
            item["words"].extend(words)
            item.update(
                tail=b,
                box=list(union([item["box"], b])),
                text=item["text"] + spacer + line["text"],
            )
    for i in runs:
        i.pop("tail")
    return runs


def _gaps(rgb, rect):
    """Split a row of several captions merged by the text detector."""
    x, y, r, b = rect
    w, h = dimension(rect)
    if w < 5 * h or h < 6:
        return [rect]
    tile = rgb[y:b, x:r]
    if not tile.size:
        return [rect]
    rows = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(rows, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(rows, cv2.CV_16S, 0, 1)
    texture = np.abs(dx) + np.abs(dy)
    occupied = (texture > max(38, min(170, np.percentile(texture, 90) * 0.25))).sum(
        axis=0
    ) >= max(2, h // 11)
    on = np.where(occupied)[0]
    if len(on) < 6:
        return [rect]
    separate = np.where(np.diff(on) > max(h * 0.80, 10))[0] + 1
    if not len(separate):
        return [rect]
    boxes = [
        [max(x, x + int(v[0]) - 1), y, min(r, x + int(v[-1]) + 2), b]
        for v in np.split(on, separate)
        if len(v) > 1 and v[-1] - v[0] >= 0.45 * h
    ]
    return boxes if len(boxes) > 1 else [rect]


def discover(rgb, layers, pdf, page):
    lines = candidates(layers, pdf, page, rgb)
    result = []
    h, w = rgb.shape[:2]
    for label_entry in lines:
        if label_entry["kind"] == "native":
            result.append(label_entry)
            continue
        for b in _gaps(rgb, label_entry["box"]):
            if min(dimension(b)) < 4:
                continue
            x, y, r, t = b
            if r - x > 0.64 * w or t - y > 0.18 * h:
                continue
            result.append(dict(label_entry, box=b))
    return result


def visible_chips(rgb, labels):
    h, w = rgb.shape[:2]
    scale = max(h, w) / 1680
    ranks = []
    for i, label in enumerate(labels):
        b = label["box"]
        x, y = center(b)
        width, height = dimension(b)
        if (
            label["kind"] == "native"
            or not 0.030 * h < y < 0.96 * h
            or width > 0.38 * w
            or height > 0.145 * h
        ):
            continue
        if width < 10 * scale or height < 7 * scale or width < height * 0.45:
            continue
        left_edge, t, r, u = b
        g = cv2.cvtColor(rgb[t:u, left_edge:r], cv2.COLOR_RGB2GRAY)
        if float(np.std(g)) < 4:
            continue
        score = (
            min(1.0, width / (height * 1.88))
            * min(1.0, height / (23 * scale))
            * min(1.0, float(np.std(g)) / 22.0)
        )
        if y < h * 0.085 or y > h * 0.94:
            score *= 0.7
        ranks.append((score, i))
    selected = [
        i for score, i in sorted(ranks, key=lambda e: -e[0])[:90] if score >= 0.14
    ]
    return sorted(selected)
