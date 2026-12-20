import numpy as np


def trim_check(image, node):
    """Check the disputed border for ink matching the glyphs before trimming."""
    if not node.get("bare") or not node.get("strip"):
        return node
    text = np.array(node["box"]) * np.array(image.size * 2)
    strip = np.array(node["strip"]) * np.array(image.size * 2)
    side = int(np.argmax(abs(strip - text)))
    if abs(strip[side] - text[side]) < 3:
        return node
    region = strip.copy()
    region[(side + 2) % 4] = text[side]
    if min(region[2:] - region[:2]) <= 0 or min(text[2:] - text[:2]) <= 0:
        return node

    def patch(box):
        return (
            np.array(image.crop(np.rint(box).astype(int))).reshape(-1, 3).astype(float)
        )

    core = patch(text)
    disputed = patch(region)
    if len(disputed) < 10 or len(core) < 20:
        return node
    bg = np.median(core, axis=0)
    delta = np.max(abs(core - bg), axis=1)
    dense = np.percentile(delta, 92)
    if dense < 20:
        return node
    typical = np.median(core[delta >= dense], axis=0)
    similar = np.max(abs(disputed - typical), axis=1) < max(30, 0.25 * dense)
    box = node["strip"] if similar.mean() > 0.075 else node["box"]
    return dict(node, box=box, strip=box)
