"""Physically disambiguate crossing strokes and small ports shared by two wires."""

from math import dist

import numpy as np

from . import geometry, proof


def match(hits, p, objects):
    if (
        p.get("dots")
        or len(hits) != len(p["ends"])
        or len(hits) not in (3, 4)
        or p["length"] < 186
    ):
        return
    # Trace from each endpoint as far as the first multi-way fork.
    # Use the incoming tangent there, not the direction at the label.
    pts = [e for edge in p["edges"] for e in (edge[0], edge[-1])]
    if len(pts) > 82:
        return
    hubs = [e for e in pts if sum(dist(e, v) < 4.5 for v in pts) >= 3]
    if not hubs or len(hubs) > 22:
        return

    def tangent(x):
        r = proof.route(dict(path=p["edges"], ends=[x, hubs[0]]))
        if not r or len(r) < 2:
            return
        for j in range(1, len(r)):
            if any(dist(r[j], v) < 5.5 for v in hubs):
                break
        q = r[j]
        k = next((v for v in range(j - 1, -1, -1) if dist(q, r[v]) >= 43), 0)
        if dist(q, r[k]) < 19:
            return
        # Do not allow a short elbow right at the overlap to rotate
        # an otherwise straight run into its crossing.
        return q, geometry.unit(q, r[k]), dist(q, x)

    names = list(hits)
    arms = [tangent(hits[k]["point"]) for k in names]
    if not all(arms):
        return
    if len(names) == 3:
        if any(v["card"] is None or v["arrow"] >= 62 for v in hits.values()):
            return
        if min(v[2] for v in arms) > 73:
            return
        j = min(range(3), key=lambda i: arms[i][2])
        q, d, r = arms[j]
        s = hits[names[j]]
        if s["cost"] > 17:
            return
        if max(dist(q, a[0]) for a in arms) > 16:
            return
        if min(a[2] for a in arms if a != arms[j]) < max(109, 2.5 * r):
            return
        if any(geometry.dot(a[1], d) > -0.68 for k, a in enumerate(arms) if k != j):
            return
        return [(names[j], v) for k, v in enumerate(names) if k != j]
    if len(arms) != 4:
        return
    if sum(s["arrow"] > 148 for s in hits.values()) > 2:
        return
    if max(dist(v[0], w[0]) for v in arms for w in arms) > 174:
        return

    def cost(i, j):
        a, u, _ = arms[i]
        b, v, _ = arms[j]
        p = np.subtract(a, b)
        d = dist(a, b)
        off = 0.5 * (abs(u[0] * p[1] - u[1] * p[0]) + abs(v[0] * p[1] - v[1] * p[0]))
        return 1 + geometry.dot(u, v) + 0.5 * min(1.0, max(0.0, off - 6) / max(19, d))

    def rank(pairs):
        x, y = sorted(cost(*pair) for pair in pairs)
        return x + y * 0.5, x, y, pairs

    best, another, _ = sorted(
        rank(option)
        for option in ([(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)])
    )
    total, x, y, pairs = best
    if x > 0.16 or y > 1.48 or another[0] - total < 0.24:
        return
    return [(names[i], names[j]) for i, j in pairs]
