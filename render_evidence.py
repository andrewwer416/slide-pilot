"""Packaging-time vetoes for explicit PowerPoint attachments.

The PDF must show the complete labels inside their owners and a contrasting
stroke along the native route. These checks cannot attribute a coincident
stroke to an object, identify arrowheads or establish a semantic relationship.
"""

import math
import threading
import unicodedata

from page_evidence import _valid_attachment

_LONG_EDGE = 2400
_CONTRAST = 24  # roughly a tenth of the 8-bit range


def _render(page, scale):
    bitmap = page.render(scale=scale)
    try:
        return bitmap.to_pil().convert("RGB")
    finally:
        bitmap.close()


def _read_page(page):
    """Compare the rendered page with a text-free copy in memory.

    Extractable glyphs can be transparent, clipped, or covered by later
    objects. Require actual pixel changes inside each character's tight box.
    """
    import pypdfium2.raw as raw
    from PIL import Image, ImageChops, ImageDraw

    x0, y0, x1, y1 = page.get_bbox()
    w, h = x1 - x0, y1 - y0
    if page.get_rotation() or not (0 < w <= 1e6 and 0 < h <= 1e6):
        raise ValueError("Unsupported page geometry")
    text = page.get_textpage()
    try:
        count = text.count_chars()
        if not 1 <= count <= 20000:
            raise ValueError("Missing or excessive text")
        content = "".join(chr(raw.FPDFText_GetUnicode(text, i)) for i in range(count))
        glyphs = {}
        for i, char in enumerate(content):
            if char.isspace():
                continue
            left, bottom, right, top = text.get_charbox(i)
            glyphs[i] = (
                (left - x0) / w,
                (y1 - top) / h,
                (right - x0) / w,
                (y1 - bottom) / h,
            )
    finally:
        text.close()

    scale = _LONG_EDGE / max(w, h)
    original = _render(page, scale)
    # Mutate only this disposable document. Nested form text is unsupported
    # and won't contribute evidence. Close the text page before detaching.
    for obj in list(page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=1)):
        page.remove_obj(obj)
        obj.close()
    with _render(page, scale) as background:
        diff = ImageChops.difference(original, background).convert("L")
    ink = diff.point(lambda v: 255 if v >= _CONTRAST else 0)
    occupied = Image.new("1", original.size)
    draw = ImageDraw.Draw(occupied)
    width, height = original.size
    visible = set()
    for i, (left, top, right, bottom) in glyphs.items():
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            continue
        rect = (
            int(left * width),
            int(top * height),
            math.ceil(right * width),
            math.ceil(bottom * height),
        )
        draw.rectangle(rect, fill=1)
        patch = ink.crop(rect)
        # Require more than an antialiased fringe from a neighboring letter.
        if patch.histogram()[255] >= max(3, patch.width * patch.height * 0.05):
            visible.add(i)
    return content, glyphs, visible, original, occupied


def _owner(node, content, glyphs, visible):
    x0, y0, x1, y1 = node["box"]
    chars = []
    for i, (left, top, right, bottom) in glyphs.items():
        if right <= x0 or bottom <= y0 or left >= x1 or top >= y1:
            continue
        if i not in visible or not (
            x0 <= left and y0 <= top and right <= x1 and bottom <= y1
        ):
            return False
        chars.append(i)
    if not chars:
        return False
    first, end = chars[0], chars[-1] + 1
    # Avoid accepting the leading part of an identifier clipped by a box.
    if first and not content[first - 1].isspace():
        return False
    if end < len(content) and not content[end].isspace():
        return False
    span = content[first:end]
    if sum(not c.isspace() for c in span) != len(chars):
        return False
    return unicodedata.normalize(
        "NFC", " ".join(span.split())
    ) == unicodedata.normalize("NFC", node["label"])


def _stroke(path, image, occupied):
    """Sample across the entire route. A single background edge is insufficient."""
    width, height = image.size
    points = [complex(x * width, y * height) for x, y in path]
    pixels, text = image.load(), occupied.load()

    def sample(p):
        if 0 <= p.real < width and 0 <= p.imag < height:
            return pixels[int(p.real), int(p.imag)]

    def supported(point, normal, radius):
        left = sample(point - normal * radius)
        right = sample(point + normal * radius)
        if left is None or right is None:
            return False
        # Demand stronger contrast than the variation in the background.
        variation = max(abs(a - b) for a, b in zip(left, right))
        threshold = max(_CONTRAST, variation)
        for offset in (0, -1, 1):
            center = sample(point + normal * offset)
            for a, c, b in zip(left, center, right):
                if c >= max(a, b) + threshold or c <= min(a, b) - threshold:
                    return True
        return False

    supported_length = total = gap = 0.0
    for a, b in zip(points, points[1:]):
        length = abs(b - a)
        if length == 0:
            continue
        normal = (b - a) * 1j / length
        steps = math.ceil(length / 2)
        total += length
        for i in range(steps):
            point = a + (b - a) * ((i + 0.5) / steps)
            if not (0 <= point.real < width and 0 <= point.imag < height):
                return False
            if text[int(point.real), int(point.imag)]:
                return False
            # A wider probe near a tip allows for a filled line ending.
            near_tip = min(abs(point - points[0]), abs(point - points[-1])) < 48
            radii = (6, 12, 24) if near_tip else (6, 12)
            if any(supported(point, normal, radius) for radius in radii):
                supported_length += length / steps
                gap = 0
            else:
                gap += length / steps
                if gap > 12:
                    return False
    # Allow isolated crossings and corners, but avoid certifying tiny stubs,
    # interrupted lanes or stretches obscured for >0.5% of the long edge.
    return total >= 20 and supported_length >= 0.85 * total


def rendered_attachments(pdf, page_number, edges):
    """Corroborate native certified edges on a 1-based visible PDF page.

    Accept a PDF path or bytes. A False result means insufficient evidence.
    The two renders are shared by every attachment on the page.
    """
    result = [False] * len(edges)
    if not edges or type(page_number) is not int or page_number < 1:
        return result
    try:
        import pypdfium2 as pdfium

        lock = vars(pdfium).setdefault("_slide_pilot_render_lock", threading.Lock())
        with lock, pdfium.PdfDocument(pdf) as document:
            if page_number > len(document):
                return result
            content, glyphs, visible, image, occupied = _read_page(
                document[page_number - 1]
            )
    except Exception:
        # Corrupt or unsupported PDF content must not break indexing.
        return result
    for i, edge in enumerate(edges):
        if _valid_attachment(edge, True) and all(
            _owner(edge[key], content, glyphs, visible) for key in ("a", "b")
        ):
            result[i] = _stroke(edge["path"], image, occupied)
    return result
