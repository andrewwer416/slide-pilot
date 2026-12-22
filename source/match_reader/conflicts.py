"""Reconcile individual routes with the rest of the drawing."""

from collections import defaultdict
from math import dist

import numpy as np

from . import anchors, geometry, roles
from .proof import route


def evidence(row, resources):
    best = row["alternatives"][0]
    h = best["choice"]
    measure = resources[best["stage"]]
    path = measure["paths"][h["index"]]
    ends = [path["ends"][h[side]["tip"]] for side in ("start", "end")]
    return best, path, ends


def rule(points, profiles):
    """A line that continues past both supposed tips is a poor witness."""
    p, q = points
    if min(abs(p[0] - q[0]), abs(p[1] - q[1])) > 8 or dist(p, q) < 130:
        return False
    for a, b in [(p, q), (q, p)]:
        beyond = np.asarray(a) + np.asarray(geometry.unit(b, a)) * 92
        r, w, m = profiles.sample(a, beyond, 2)
        if (r.max(1) > 26).mean() < 0.93 or (w.max(1) > 42).mean() < 0.68:
            return False
    return True


def faint(points, profiles):
    strengths = []
    for a, b in zip(points, points[1:]):
        if dist(a, b) < 82:
            continue
        r, w, m = profiles.sample(a, b, 3)
        strengths.append(float(np.percentile(r.max(1), 80)))
    return (
        len(strengths) >= 2
        and min(strengths) < 28
        and max(strengths) > min(strengths) * 4.0
    )


def cancel(row, why, **proof):
    row.update(b=None, reason="unconnected", rejection=why, **proof)


def through_marks(rows, lines, resources, profiles):
    """Exclude through-rules and low-contrast bleed from a repeating grid."""
    validated = sum(
        r.get("b") is not None and r["alternatives"][0].get("verified") for r in rows
    )
    for row in rows:
        if not row.get("alternatives") or row["reason"] not in ("matched", "single"):
            continue
        best, path, tips = evidence(row, resources)
        if best["verified"] or best["native"] or max(v["tip"] for v in tips) > 110:
            continue
        pts = [v["xy"] for v in tips]
        if (
            len(path["ends"]) == 2
            and path["length"] < 1.043 * dist(*pts)
            and rule(pts, profiles)
        ):
            cancel(row, "line continues beyond both ends")
        if (
            row["reason"] == "single"
            and validated >= max(3, 0.60 * len(rows))
            and len(path["ends"]) > 2
            and faint(route(dict(path=path["edges"], ends=pts)), profiles)
        ):
            cancel(row, "isolated low-contrast fragment")


def blocked_labels(rows, lines, resources):
    """Distinguish a small overlaid note occupying a break from an endpoint."""
    gaps = [r["gap"] for r in rows if r.get("gap")]
    if not gaps:
        return rows
    keep = []
    for r in rows:
        i = r["a"]
        if r["b"] is not None and r["alternatives"][0].get("verified"):
            keep.append(r)
            continue
        x, y = anchors.center(lines[i]["box"])
        by_shape = False
        for a, b in gaps:
            if (
                abs(dist(a, (x, y)) + dist(b, (x, y)) - dist(a, b)) > 4
                or dist(a, b) < 24
            ):
                continue
            if min(dist(a, (x, y)), dist(b, (x, y))) < 0.30 * dist(a, b):
                continue
            for panel in resources["standard"]["objs"]:
                g = panel["box"]
                if anchors.box_dist(g, (x, y)) > 3:
                    continue
                if max(anchors.box_dist(g, p) for p in (a, b)) > 7:
                    continue
                if max(anchors.dimension(g)) > 1.28 * dist(a, b):
                    continue
                by_shape = True
        if not by_shape:
            keep.append(r)
        else:
            lines[i].update(
                role="annotation", reason="overprint spans a measured break"
            )
    return keep


def free_ends(rows, lines, resources):
    """Require repeated evidence of a visible unmatched end AND independent
    evidence that the competing route commandeered another subject's port."""
    seen = defaultdict(list)
    for r in rows:
        if r["b"] is None:
            continue
        best, path, tips = evidence(r, resources)
        if best["verified"]:
            seen[r["b"]].append((r["a"], tips[1]["xy"]))
    watch = {}
    for r in rows:
        if not r["alternatives"] or r["reason"] not in ("matched", "single"):
            continue
        best, path, tips = evidence(r, resources)
        if best["verified"] or best["native"] or path["dots"] or len(path["ends"]) < 3:
            continue
        if any(j != r["a"] and dist(tips[1]["xy"], p) < 13 for j, p in seen[best["b"]]):
            watch[r["a"]] = (r, path)
    if not watch:
        return
    support = defaultdict(list)
    subset = {
        k: resources[k]
        for k in ("sensitive", "standard", "strong", "smaller", "larger")
    }
    for ev in roles.observations(subset, lines):
        if len(ev["hits"]) != 1:
            continue
        j, v = next(iter(ev["hits"].items()))
        if j not in watch or v["cost"] > 26:
            continue
        path = resources[ev["stage"]]["paths"][ev["index"]]
        if len(path["ends"]) != 2 or path["length"] < 115:
            continue
        other = path["ends"][1 - v["tip"]]["xy"]
        support[j].append((ev["stage"], [v["point"], other], path))
    for j, (r, joined) in watch.items():
        for tag, pts, p in support[j]:
            stages = {s for s, z, h in support[j] if max(map(dist, z, pts)) < 18}
            if not stages.intersection(("smaller", "larger")) or len(stages) < 2:
                continue
            if not any(dist(t["xy"], pts[1]) < 7 for t in joined["ends"]):
                if r["reason"] != "single" or len(stages) < 3:
                    continue
            cancel(
                r,
                "open branch at a crossing",
                open_trace=dict(path=p["edges"], ends=pts, support=sorted(stages)),
            )
            break
