"""Counter-check assignments by removing subjects, then tracing what remains."""

from collections import defaultdict
from math import dist

import numpy as np

from . import conflicts, frames, ground, network, proof, topology


def repeated_ruling(image, level):
    """Check if a faint line extends across the slide on a regular grid."""
    y = round(level)
    if not 4 <= y < len(image) - 4:
        return False
    score = ((image >= 18) & (image <= 48)).mean(1)
    if score[y - 3 : y + 4].max() < 0.52:
        return False
    peaks = []
    for i in np.flatnonzero(score > 0.52):
        if i < 4 or i >= len(score) - 4 or score[i] < score[i - 4 : i + 5].max():
            continue
        if not peaks or peaks[-1] < i - 10:
            peaks.append(i)
    if len(peaks) < 5 or peaks[-1] - peaks[0] < len(image) * 0.37:
        return False
    steps = np.diff(peaks)
    return any((np.abs(steps - d) < 4).sum() >= 3 for d in steps if d > 30)


def lined(path, profiles):
    for p, q in zip(path, path[1:]):
        if dist(p, q) < 61:
            continue
        if min(abs(p[i] - q[i]) for i in range(2)) > 3:
            return False
        strength = profiles.sample(p, q, 2)[0].max(1)
        if not 15 < np.median(strength) < 47:
            return False
        if abs(p[1] - q[1]) <= 3:
            return repeated_ruling(profiles.ridge, p[1])
        return repeated_ruling(profiles.ridge.T, p[0])
    return False


def measured(lines, rgb, layers, pattern, profiles, panels):
    stages = {}
    ground.surfaces(stages, rgb, layers, pattern, panels, [], lines, profiles)
    candidates = network.witnesses(stages, lines)
    groups = []
    for (i, j), hits in candidates.items():
        if {lines[i]["role"], lines[j]["role"]} != {"item", "dest"}:
            continue
        votes = []
        for tag, h in hits:
            p = stages[tag]["paths"][h["index"]]
            data = network.descriptor(tag, h, stages)
            data.update(ground.sample(h, p, profiles))
            votes.append(data)
        groups.append((i, j, votes))
    out = defaultdict(list)
    for (i, j), (weight, v, hits) in topology.choose(groups).items():
        if v["f"] != 2 or v["m"] < 7 or v["s"] > 1:
            continue
        if v["c"] > 11 or v["d"] < 105 or v.get("walk", 0) < 140:
            continue
        if (
            v.get("amp", 0) < 63
            or v.get("high", 0) < 0.81
            or v.get("fg", 0) < 0.93
            or v.get("dev", 99) > 36
        ):
            continue
        if len(hits) < 2 and not (
            v["k"] == "axes" and v["high"] > 0.94 and v["fg"] > 0.97 and v["dev"] < 25
        ):
            continue
        if weight < 4.5:
            continue
        k = v["k"]
        h = candidates[i, j][hits[k][1]][1]
        if lines[i]["role"] == "dest":
            h = dict(h, a=j, b=i, start=h["end"], end=h["start"])
        out[h["a"]].append(
            dict(
                b=h["b"],
                stage="panel_" + k,
                choice=h,
                views=sorted(hits),
                score=weight,
                native=False,
                verified=True,
            )
        )
    return out, {"panel_" + k: v for k, v in stages.items()}


def review(rows, lines, resources, rgb, layers, pattern, profiles):
    if not rows:
        return
    seen = defaultdict(list)
    test = set()
    prior = {}
    for row in rows:
        i = row["a"]
        if row["b"] is None:
            if not row.get("gap") and not row.get("open_trace"):
                test.add(i)
            if not row["alternatives"]:
                continue
        best, p, e = conflicts.evidence(row, resources)
        if best["native"] or p.get("bridges") or best["stage"] == "socket":
            continue
        path = proof.route(dict(path=p["edges"], ends=[v["xy"] for v in e]))
        if row["b"] is not None:
            seen[row["b"]].append((i, e[-1]["xy"]))
        prior[i] = (best, path, e)
    shared = {
        i
        for entries in seen.values()
        for i, t in entries
        if any(i != j and dist(t, s) < 12 for j, s in entries)
    }
    ruled = {i for i, (best, path, e) in prior.items() if lined(path, profiles)}
    test.update(ruled | shared)
    if not test:
        return
    shapes = [
        o for k in ("smaller", "standard", "larger") for o in resources[k]["objs"]
    ]
    boxes = frames.rectangles(rgb, shapes)
    panels = frames.surfaces(rgb, resources, boxes, lines)
    checked = {p["id"] for p in panels}
    if len(checked) < 4:
        return
    candidates, stages = measured(lines, rgb, layers, pattern, profiles, panels)
    for r in rows:
        i = r["a"]
        if i not in test or i not in checked:
            continue
        options = candidates[i]
        if not options and i in ruled:
            if r["reason"] == "single":
                conflicts.cancel(r, "ruling continues across the slide")
            continue
        if len(options) != 1:
            continue
        opt = options[0]
        if r["b"] is not None:
            if i not in prior:
                continue
            previous, path, e = prior[i]
            if i not in ruled and (opt["b"] == r["b"] or i not in shared):
                continue
            if i not in ruled and previous["stage"] not in ("bend", "direct"):
                continue
            if dist(opt["choice"]["start"]["point"], e[0]["xy"]) > 23:
                continue
            # A genuine common stem is allowed. Do not replace it if the
            # panel pass still shows that the same terminal is in use.
            if i not in ruled and not any(
                k != i
                and any(
                    o["b"] == r["b"]
                    and dist(o["choice"]["end"]["point"], e[1]["xy"]) < 20
                    for o in candidates[k]
                )
                for k, z in seen[r["b"]]
            ):
                continue
        resources.update(stages)
        r.update(b=opt["b"], reason="matched", alternatives=options)
