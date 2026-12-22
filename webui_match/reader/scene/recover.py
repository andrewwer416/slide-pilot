"""Additional magnifications for drawings with several visible crossings.

Zoomed images share the same underlying pixels. Agreement is a discovery
aid, and each addition still needs evidence at the original resolution.
"""

from collections import defaultdict
from math import dist

from . import decide, scan, straight, track


def worth_checking(paths):
    return len(paths) >= 4 and sum(bool(e.get("under")) for e in paths) >= 2


def available(e, used, boxes, rounds):
    # Both ends must be distinct from existing contacts and the
    # proposed subject must be the sole plausible owner there.
    for k, tip in ((e["i"], e["path"][0]), (e["j"], e["path"][-1])):
        if any(dist(tip, old) < 20 for old in used[k]):
            return False
        nearby = sorted(track.near(tip, boxes, rounds))
        if not nearby or nearby[0][1] != k or nearby[0][0] > 18:
            return False
        if len(nearby) > 1 and nearby[1][0] - nearby[0][0] < 8:
            return False
    return True


def accepted(e):
    if e.get("method") != "continuity" or e.get("ends", 2) != 2:
        return False
    profile = e.get("check")
    if not profile or profile["rate"] < 0.78 or profile["evidence"] < 45:
        return False
    if profile["width"] < 2 or profile["deviation"] > 1.7:
        return False
    if e["profile"]["near"] or e["profile"]["rough"] > 0.12:
        return False
    if max(e["spacing"]) > 18 or e["profile"]["abrupt"] > 1:
        return False
    return True


def new_contacts(core, views, boxes, rounds):
    used = defaultdict(list)
    existing = set()
    for e in core:
        existing.add(tuple(sorted((e["i"], e["j"]))))
        used[e["i"]].append(e["path"][0])
        used[e["j"]].append(e["path"][-1])
    options = defaultdict(list)
    for e in views:
        if not accepted(e):
            continue
        key = tuple(sorted((e["i"], e["j"])))
        if key in existing or not available(e, used, boxes, rounds):
            continue
        options[key].append(e)
    choices = []
    for contenders in options.values():
        if any(not decide.agrees(contenders[0], e) for e in contenders[1:]):
            continue
        picked = max(contenders, key=lambda e: (e["agreement"], e["check"]["rate"]))
        if len(contenders) == 1 and picked["agreement"] < 2:
            continue
        choices.append(dict(picked, scales=sorted({e["scale"] for e in contenders})))
    # Two novel paths competing for one arm are both unresolved.
    for e in choices:
        if any(e is not p and decide.share(e, p) for p in choices):
            continue
        yield e


def additional(rgb, boxes, paths, mode="generic", red=False):
    if mode != "generic" or red or not worth_checking(paths):
        return []
    views = []
    for zoom in (0.83, 1.19):
        views.extend(scan.measurements(rgb, boxes, zoom, mode, red))
    return list(new_contacts(paths, views, boxes, straight.silhouette(rgb, boxes)))
