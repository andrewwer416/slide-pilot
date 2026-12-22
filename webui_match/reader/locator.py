"""Choose relevant pages by looking at short contact sheets, including pages
with no searchable text. The selector has no control of filenames or paths.
"""

import json

from PIL import Image, ImageDraw, ImageFont


def contact(pages, preview):
    n = len(pages)
    cols = 2 if n > 1 else 1
    w = 664 if n > 2 else 736
    h = round(w * 0.58)
    canvas = Image.new(
        "RGB", (cols * w, (h + 54) * ((n + cols - 1) // cols)), (30, 41, 54)
    )
    draw = ImageDraw.Draw(canvas)
    for j, page in enumerate(pages):
        x = (j % cols) * w
        y = (j // cols) * (h + 54)
        with preview(page, w) as image:
            image.thumbnail((w - 12, h - 6), Image.Resampling.LANCZOS)
            canvas.paste(
                image, (x + (w - image.width) // 2, y + 48 + (h - image.height) // 2)
            )
        draw.text(
            (x + 18, y + 18),
            "VIEW  " + str(j + 1),
            fill="white",
            font=ImageFont.load_default(size=26),
            anchor="lm",
        )
    return canvas


def views(session, pages, question, preview):
    slots = " | ".join('"' + str(i) + '"' for i in range(len(pages) + 1))
    grammar = (
        r""""{\"view\":" number "}"
number ::= """
        + slots
    )
    prompt = (
        "Select the slide that shows the subjects asked about. Use the VIEW number printed on the dark strip above each picture. "
        "Return zero if none of the slides concerns the requested topic. Do not solve the task or read the connections. "
        'Return only JSON, for example {"view":0}.\nQuestion: ' + question
    )
    with contact(pages, preview) as sheet:
        raw = session.ask([sheet], prompt, grammar, 30, "select")
    try:
        number = json.loads(raw)["view"]
        if type(number) is int and 0 <= number <= len(pages):
            return number - 1 if number else None
    except (KeyError, TypeError, ValueError):
        pass
    raise SelectionError(
        "The model did not select a valid preview. Specify a deck and slide number."
    )


def locate(session, pages, question, preview):
    """Return an index in a finite authorized shortlist, or None."""
    if not pages or len(pages) > 36:
        raise ValueError("Choose a shortlist of 1 to 36 pages.")
    if len(pages) == 1:
        # An offset or topic search can narrow the scope to one page
        # without that page actually containing the requested subjects.
        return views(session, pages, question, preview)
    top = []
    for i in range(0, len(pages), 6):
        k = views(session, pages[i : i + 6], question, preview)
        if k is not None:
            top.append(i + k)
    if len(top) <= 1:
        return top[0] if top else None
    pick = views(session, [pages[j] for j in top], question, preview)
    return top[pick] if pick is not None else None


class SelectionError(ValueError):
    """No unique slide was established. Do not answer from a fallback slide."""


def signature(gray):
    """Compare the positions of visible edges on the slide."""
    import cv2
    import numpy as np

    edges = cv2.Canny(gray, 33, 96)
    region = edges[12:252, 10:470]
    return region, cv2.dilate(region, np.ones((3, 3), np.uint8)), gray


def similar(a, b):
    """Two revisions can have identical subjects and different links."""
    import numpy as np

    x, xd, p = a
    y, yd, q = b
    if min(np.count_nonzero(x), np.count_nonzero(y)) < 150:
        return False
    common = min(
        np.count_nonzero(x & yd) / np.count_nonzero(x),
        np.count_nonzero(y & xd) / np.count_nonzero(y),
    )
    change = float(np.mean(np.abs(p.astype(np.int16) - q) > 23))
    return common > 0.48 and change < 0.16


def select(reader, rows, question, preview):
    """Choose a row using small contact sheets, without loading the diagram reader."""
    import numpy as np

    if not question or not 1 <= len(question.strip()) <= 3000:
        raise ValueError("Supply a question of at most 3000 characters.")
    if not rows:
        raise SelectionError("No slides in this selection.")
    if len(rows) > 36:
        raise SelectionError("Narrow the selection by naming a deck or slide.")

    # Keep only a small grayscale copy for the competing-revision check.
    # Never render every slide a second time just to detect close variants.
    gray = {}

    def thumbnail(index, edge):
        image = preview(rows[index], edge)
        if len(rows) > 1 and index not in gray:
            with image.convert("L") as mono:
                gray[index] = np.array(
                    mono.resize((480, 270), Image.Resampling.BILINEAR)
                )
        return image

    selected = locate(reader, list(range(len(rows))), question, thumbnail)
    if selected is None:
        raise SelectionError(
            "I could not find a slide about those subjects. Include a slide number to inspect one directly."
        )
    if len(rows) == 1:
        return selected
    main = signature(gray[selected])
    other = [
        i
        for i, candidate in gray.items()
        if i != selected and similar(main, signature(candidate))
    ]
    if other:
        matches = ", ".join(
            str(rows[i]["slide"]) for i in sorted([selected] + other)[:8]
        )
        raise SelectionError(
            "These slides look like parallel versions of the same diagram. Specify one of "
            + matches
            + "."
        )
    return selected
