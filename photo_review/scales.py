"""Cross-check alternate render scales on the same bitmap."""

from PIL import Image

from .strokes import refine as _trace


def refine(image, nodes, paths, row=None):
    """At high resolution require matching endpoint pairs at two scales."""
    edge = max(image.size)
    if edge <= 1000:
        return _trace(image, nodes, paths, row)
    if edge > 2000 or min(image.size) < 64:
        return nodes, paths

    def trial(size, mode):
        shape = tuple(max(1, round(k * min(size, edge) / edge)) for k in image.size)
        with image.resize(shape, mode) as resized:
            _, routes = _trace(resized, nodes, paths, row)
        return {frozenset((p["a"], p["b"])): p for p in routes[len(paths) :]}

    a = trial(1000, Image.Resampling.NEAREST)
    if not a:
        return nodes, paths
    b = trial(1152, Image.Resampling.BOX)
    return nodes, list(paths) + [p for k, p in a.items() if k in b]
