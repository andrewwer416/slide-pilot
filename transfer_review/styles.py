"""Reject a through interpretation when the same style is used by terminal labels."""

from collections import Counter

import numpy as np

from endpoint_review.review import pair
from local_review.guarded import backing

from .interruptions import _strip


def style(image, node):
    if not node.get("bare") or not node.get("quad"):
        return
    q = np.array(node["quad"]) * image.size
    w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    if h < 6 or w / h < 1.2 or not backing(image, q):
        return
    t, r = np.meshgrid(np.linspace(0.09, 0.91, 23), [0.04, 0.11, 0.89, 0.96])
    centers = q[0] + t[..., None] * (q[1] - q[0]) + r[..., None] * (q[3] - q[0])
    rgb = _strip(np.asarray(image), centers)
    if rgb is None:
        return
    return h, np.median(rgb, axis=(0, 1))


def protect(image, nodes, paths, known):
    """Return IDs of possible intermediate subjects. Prefer keeping both on ambiguity."""
    byid = {n["id"]: n for n in nodes}
    incident = Counter(k for p in set(pair(path) for path in paths + known) for k in p)
    potential = [
        k for k in incident if incident[k] == 2 and byid.get(k, {}).get("bare")
    ]
    if not potential:
        return set()
    styles = {k: style(image, byid.get(k, {})) for k in incident}
    protected = set()
    for k in potential:
        if styles[k] is None:
            continue
        h, fill = styles[k]
        if any(
            incident[j] == 1
            and v is not None
            and 0.72 < h / v[0] < 1.40
            and max(abs(fill - v[1])) < 24
            for j, v in styles.items()
        ):
            protected.add(k)
    return protected
