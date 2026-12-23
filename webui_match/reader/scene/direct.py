"""Verify a straight stroke obscured by a second pass over a diagram.

Re-estimating the outlines of the subjects can put a short interval of
the line inside the exclusion mask. Compare the two sets of outlines,
then check the original line without masking its ends.
"""

from math import dist

import numpy as np
from match_reader import flow

from . import bank, choose, decide, dotted, straight


def _direct(edge):
    return (
        edge["method"] == "line"
        and len(edge["path"]) == 2
        and dist(*edge["path"]) >= 78
        and max(edge["spacing"]) == 0
        and edge["coverage"] >= 0.98
        and edge["unobserved"] <= 2
        and edge["contrast"] >= 128
    )


def _spaced(edge):
    return (
        edge["method"] == "dot"
        and edge["dots"] >= 7
        and max(edge["spacing"]) < 2.5 * edge["pitch"]
        and edge["rate"] > 0.62
    )


def _unique(edge, existing, mode, boxes):
    shared = [p for p in existing if decide.share(p, edge)]
    if not shared:
        return mode == "generic"
    # A line between partners can leave from the same point as the
    # shared line to a child. Require both halves and the shared child.
    i, j = edge["i"], edge["j"]
    if mode != "family" or straight.different_level(boxes[i], boxes[j]):
        return False
    children = []
    for v in (i, j):
        others = set()
        for path in shared:
            pair = {path["i"], path["j"]}
            if v in pair and path.get("ends", 2) > 2 and path.get("agreement", 0) >= 2:
                others.update(pair - {v})
        children.append(others)
    return any(
        boxes[k][1] > max(boxes[i][3], boxes[j][3]) for k in children[0] & children[1]
    )


def _branches(rgb, sites, current, original, known):
    """Require a second physical map to reproduce the known diagram.

    A word can hide a short section of one branch. Require the other
    marked arm at the same fork and show the inferred interval to the
    reader. A separate short path still needs its own measured shaft.
    """
    if not 4 <= len(sites) <= 32 or any(
        s["kind"] not in ("panel", "diamond") for s in sites
    ):
        return current
    annotated = {
        tuple(sorted((e["i"], e["j"])))
        for e in current["paths"]
        if e.get("under") and e.get("agreement", 0) >= 2
    }
    if not annotated or not original.keys() - known:
        return current
    marks = flow.annotated(rgb, [v["box"] for v in sites])
    if not known < marks.keys():
        return current
    extra = []
    for k, row in sorted(marks.items()):
        if k in known:
            continue
        bridges = row.get("bridges")
        if len(row["component"]) == 3:
            source = k[row["flares"].index(False)]
            if sites[source]["kind"] != "diamond":
                continue
            if not bridges or not any(
                pair in marks
                and marks[pair]["component"] == row["component"]
                and marks[pair].get("bridges")
                for pair in annotated
            ):
                continue
        else:
            prior = original.get(k)
            if (
                not prior
                or bridges
                or prior["method"] != "line"
                or prior["coverage"] < 0.99
                or max(prior["spacing"]) > 1
                or prior["contrast"] < 120
                or dist(*prior["path"]) < 32
                or max(map(dist, decide.directed(prior, row["a"]), row["ends"])) > 5
            ):
                continue
        extra.append(
            dict(
                i=row["a"],
                j=row["b"],
                path=row["path"][0],
                method="continuity",
                ends=len(row["component"]),
                agreement=2,
                checks=["panel contact", "arrowhead"],
                under=[v["ends"] for v in bridges or []],
            )
        )
    if not extra:
        return current
    return dict(
        current, paths=current["paths"] + extra, traces=current["traces"] + extra
    )


def verify(rgb, current, backup, mode):
    """Offer only additions to a consistent map. Return the old map on conflict."""
    if mode not in ("generic", "family"):
        return current
    first, second = backup["spec"], current["spec"]
    if first["unread"] or second["unread"]:
        return current
    sites = second["sites"]
    if len(sites) != len(first["sites"]) or any(
        a["label"] != b["label"]
        or a["kind"] != b["kind"]
        or max(abs(u - v) for u, v in zip(a["box"], b["box"])) > 12
        for a, b in zip(first["sites"], sites)
    ):
        return current

    def pair(row):
        return tuple(sorted((row["i"], row["j"])))

    original = {pair(e): e for e in backup["paths"]}
    known = {pair(e) for e in current["paths"]}
    if len(original) != len(backup["paths"]):
        return current
    if not known < original.keys():
        return (
            _branches(rgb, sites, current, original, known)
            if mode == "generic"
            else current
        )
    missing = {k: e for k, e in original.items() if k not in known and _direct(e)}
    intermittent = {
        k: e
        for k, e in original.items()
        if mode == "generic" and k not in known and _spaced(e)
    }
    if not (missing or intermittent):
        return current

    boxes = [s["box"] for s in sites]
    rounds = straight.silhouette(rgb, boxes)
    radii = straight.port_radii(boxes, rounds)
    sightings = {}
    for scale, raw in enumerate(straight.geometry(rgb, False) if missing else ()):
        observed = straight.choose(
            straight.test(rgb, boxes, rounds, hit, False, radii)
            for hit in straight.slots(boxes, rounds, raw)
        )
        for edge in observed:
            if pair(edge) in missing and _direct(edge):
                sightings.setdefault(pair(edge), {})[scale] = edge
    extra = []
    for views in sightings.values():
        edge = max(views.values(), key=lambda row: row["rate"])
        old = missing.get(pair(edge))
        if not all(
            decide.agrees(v, old) and decide.agrees(edge, v) for v in views.values()
        ):
            continue
        if any(sites[k]["kind"] == "word" for k in pair(edge)):
            continue
        if not _unique(edge, current["paths"] + extra, mode, boxes):
            continue
        # Both measurements already cover the full span, including
        # contacts. Independently sample a two-sided color profile of
        # the shaft away from the wider arrowhead and panel outlines.
        a, b = np.asarray(old["path"], float)
        trim = (b - a) * min(0.22, 30 / dist(a, b))
        core = np.rint([a + trim, b - trim]).astype(int).tolist()
        profile = bank.features(rgb, dict(old, path=core), boxes, rounds)
        check = dict(edge, profile=profile)
        if choose.strong(check) and profile.get("evidence", 0) > 100:
            check.update(agreement=len(views), checks=["ridge", "shaft profile"])
            extra.append(check)
    if intermittent:
        for edge in dotted.candidates(rgb, boxes, rounds, False):
            old = intermittent.get(pair(edge))
            if (
                old
                and _spaced(edge)
                and abs(edge["pitch"] - old["pitch"]) <= 0.1 * old["pitch"]
                and decide.agrees(edge, old)
                and _unique(edge, current["paths"] + extra, mode, boxes)
                and all(sites[k]["kind"] != "word" for k in pair(edge))
            ):
                extra.append(edge)
                del intermittent[pair(edge)]
    if not extra:
        return current
    return dict(
        current, paths=current["paths"] + extra, traces=current["traces"] + extra
    )
