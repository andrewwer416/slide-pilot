"""Which evidence is present? Never combine a crossing and a junction
hypothesis at the same location, even when that yields more pairs."""

from . import dotted, under


def interrupted(paths):
    if not paths or any(p["method"] != "continuity" for p in paths):
        return False
    return any(p.get("under") for p in paths)


def select(rgb, boxes, mode="generic", red=False):
    if mode == "generic":
        high = under.select(rgb, boxes, mode, red)
        if interrupted(high):
            # Most sites on a genuine interrupted drawing should be
            # accounted for. A single crossing in a text block is weak.
            used = {e[k] for e in high for k in ("i", "j")}
            if len(used) >= 0.70 * len(boxes) and len(high) >= 3:
                return high
    return dotted.select(rgb, boxes, mode, red)
