"""Reconcile a long apparent edge that followed an embedded panel rule."""

from collections import defaultdict


def prune(nodes, paths, prior):
    """Require a new pair on each side of a different subject before dropping a path."""
    earlier = {frozenset((p["a"], p["b"])) for p in prior}
    added = defaultdict(set)
    for p in paths:
        a, b = p["a"], p["b"]
        if frozenset((a, b)) not in earlier:
            added[a].add(b)
            added[b].add(a)
    boxes = {n["id"]: n["box"] for n in nodes if not n.get("bare")}

    def divider(p):
        """A rule along the common edge of contiguous cells is not a connector."""
        if len(p["path"]) != 2 or p.get("method") != "raster":
            return False
        a, b = p["a"], p["b"]
        if a not in boxes or b not in boxes:
            return False
        first, last = p["path"]
        for axis in (0, 1):
            if abs(first[axis] - last[axis]) > 0.002:
                continue
            for side in (axis, axis + 2):
                matches = {
                    k for k, v in boxes.items() if abs(v[side] - first[axis]) < 0.003
                }
                if a not in matches or b not in matches or len(matches) < 4:
                    continue
                spans = sorted(
                    (boxes[k][1 - axis], boxes[k][3 - axis]) for k in matches
                )
                if (
                    sum(abs(v[0] - u[1]) <= 0.005 for u, v in zip(spans, spans[1:]))
                    >= 2
                ):
                    return True
        return False

    def spans(p):
        a, b = p["a"], p["b"]
        if p.get("method") != "raster" or frozenset((a, b)) not in earlier:
            return False
        for name in added[a] & added[b]:
            if name not in boxes:
                continue
            x, y, r, d = boxes[name]
            w, h = r - x, d - y
            if w <= 0 or h <= 0:
                continue
            interior = [
                ((u - x) / w, (v - y) / h)
                for u, v in p["path"][1:-1]
                if x + 0.03 * w < u < r - 0.03 * w and y + 0.03 * h < v < d - 0.03 * h
            ]
            if (
                len(interior) >= 2
                and max(max(axis) - min(axis) for axis in zip(*interior)) > 0.65
            ):
                return True
        return False

    return [p for p in paths if not divider(p) and not spans(p)]
