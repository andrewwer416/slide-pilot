"""Verify editable connector geometry against the pixels and detected subjects."""

from math import dist

from connector_evidence import (
    _at_terminal,
    _extend_tip,
    _join_strokes,
    _overlapping_pieces,
    _page_marks,
    _split_shapes,
    _visible_stroke,
)


def find(image, nodes, pdf, page):
    """Provide another source of shape and stroke evidence for mixed slides.

    Omit rules dividing cells. Require one unambiguous subject at each end
    and a visible centerline along every segment, including projected tips.
    """
    if pdf is None or not 2 <= len(nodes) <= 96:
        return []
    try:
        w, h, strokes, tips, shapes, _, _, grid = _page_marks(pdf, page)
    except (ValueError, RuntimeError, AttributeError, IndexError):
        return []
    if grid or not strokes or len(strokes) > 320 or len(shapes) > 160:
        return []
    _, dividers = _split_shapes(shapes, strokes)
    slots = [
        (
            tuple(x * y for x, y in zip(n["box"], (w, h, w, h))),
            n.get("preferred"),
            n["id"],
        )
        for n in nodes
    ]
    pieces = _overlapping_pieces(
        [s for i, s in enumerate(strokes) if i not in dividers]
    )
    result = []
    for color, line in _join_strokes(pieces):
        if len(line) > 48 or dist(line[0], line[-1]) < 35:
            continue
        path = [[x / w, y / h] for x, y in line]
        if not all(0 <= v <= 1 for p in path for v in p) or not _visible_stroke(
            image, path, color
        ):
            continue
        contacts = []
        for i, j in ((0, 1), (-1, -2)):
            tip = _extend_tip(line[i], line[j], color[:3], tips)
            if tip:
                point = [tip[0] / w, tip[1] / h]
                if not _visible_stroke(image, [path[i], point], color):
                    break
                path[i] = point
            index = _at_terminal(tip or line[i], line[j], slots)
            if index is None or index < 0:
                break
            contacts.append(slots[index][2])
        if len(set(contacts)) != 2:
            continue
        result.append(
            dict(a=contacts[0], b=contacts[1], path=path, dashed=len(color) == 4)
        )
    return result
