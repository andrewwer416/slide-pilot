"""Attach names by visible characters and boundaries. No edges in this stage."""

import re
from collections import Counter, defaultdict

import numpy as np

from match_reader.labels import center, dimension, union

from . import printmap, snap


def clean(t):
    return "".join(c for c in t.casefold() if c.isalnum())


def roster(observed):
    if "subjects" in observed:
        return [("subject", s) for s in observed["subjects"]]
    return [("item", s) for s in observed["items"]] + [
        ("dest", s) for s in observed["destinations"]
    ]


def structures(rgb, raw):
    shapes = [
        snap.Surface(tuple(p["box"]), p["kind"], p["fit"])
        for p in raw
        if min(dimension(p["box"])) >= 13
    ]
    keep = []
    for o in sorted(shapes, key=lambda s: -s.meter):
        if any(printmap.iou(o.box, q["box"]) > 0.55 for q in keep):
            continue
        keep.append(dict(box=list(o.box), kind=o.kind, fit=o.meter))
        if len(keep) >= 165:
            break
    changed = snap.smooth([s["box"] for s in keep], shapes, rgb)
    for box, z in zip(changed, keep):
        z["box"] = box
    if not keep:
        return []
    arr = np.array([dimension(p["box"]) for p in keep], dtype=float)
    for i, z in enumerate(keep):
        w, h = dimension(z["box"])
        ok = (np.abs(arr / arr[i] - 1) < 0.28).all(axis=1)
        z["peers"] = (
            sum(z["kind"] == p["kind"] and bool(v) for p, v in zip(keep, ok)) - 1
        )
    return keep


def visible(entries):
    for idx, r in enumerate(entries):
        ballots = defaultdict(list)
        for text, mean, low in r["options"]:
            k = clean(text)
            if not k or mean < 0.43:
                continue
            ballots[k].append((mean, low, text))
        for key, votes in ballots.items():
            mean, low, text = max(votes)
            s = (
                0.6 * mean
                + 0.23 * low
                + 0.17 * r["confidence"]
                + min(0.19, 0.1 * (len(votes) - 1))
            )
            if len(key) == 1 and (len(votes) == 1 and mean < 0.94 or s < 0.71):
                continue
            if len(key) > 1 and s < 0.57:
                continue
            yield dict(
                text=text, norm=key, box=r["box"], parts=[idx], score=round(s, 3)
            )


def adjacent(a, b):
    x, y, r, t = a
    x_left, k, u, v = b
    h = t - y
    if not 0.38 * h <= v - k <= 2.45 * h:
        return False
    if -0.22 * h <= x_left - r <= 2.0 * h and abs(y - k) < 0.48 * h:
        return True
    return -0.28 * h <= k - t <= 1.14 * h and abs((x + r) - (x_left + u)) < max(
        r - x, u - x_left, 2 * h
    )


def phrases(candidates, wanted):
    # Match only literal adjacent strings, no completion from the roster.
    prefixes = {w[:k] for w in wanted if len(w) <= 144 for k in range(1, len(w))}
    table = [
        v for v in candidates if any(v["norm"] in k and v["norm"] != k for k in wanted)
    ]
    todo = [v for v in table if v["norm"] in prefixes]
    for _ in range(3):
        if not todo or len(todo) > 350:
            return
        next_level = []
        for u in todo:
            for v in table:
                if v["parts"][0] in u["parts"]:
                    continue
                key = u["norm"] + v["norm"]
                if key not in prefixes and key not in wanted:
                    continue
                if not adjacent(u.get("last", u["box"]), v["box"]):
                    continue
                pair = dict(
                    text=u["text"] + " " + v["text"],
                    parts=u["parts"] + v["parts"],
                    norm=key,
                    box=list(union([u["box"], v["box"]])),
                    last=v["box"],
                    score=min(u["score"], v["score"]) - 0.014,
                )
                if key in wanted:
                    yield pair
                if key in prefixes:
                    next_level.append(pair)
        todo = next_level


def ballot(readings, observed, question):
    wanted = {clean(v) for role, v in roster(observed)}
    items = list(visible(readings))
    choices = [z for z in items if z["norm"] in wanted]
    choices.extend(phrases(items, wanted))
    if re.search(r"\b(first|activity|alone)\b", question, re.I):
        for z in items:
            toks = list(re.finditer(r"\w+", z["text"]))
            for n in (1, 2):
                if len(toks) <= n:
                    continue
                key = clean(z["text"][: toks[n - 1].end()])
                if key not in wanted:
                    continue
                if len(key) == 1 and (
                    "activity" not in question.lower() or not toks[n].group().isdigit()
                ):
                    continue
                choices.append(dict(z, norm=key, score=z["score"] - 0.045))
    return choices


def inside(outer, inner, allow=0.17):
    x, y, r, t = outer
    x_left, k, u, v = inner
    tol = max(2.0, allow * (v - k))
    return x_left >= x - tol and u <= r + tol and k >= y - tol and v <= t + tol


def owners(choices, shapes):
    for s in shapes:
        s["contains"] = sorted(
            set(v["norm"] for v in choices if inside(s["box"], v["box"]))
        )
    for v in choices:
        x, y = center(v["box"])
        parts = []
        for i, s in enumerate(shapes):
            if len(s["contains"]) != 1 or s["contains"][0] != v["norm"]:
                continue
            if not inside(s["box"], v["box"]):
                continue
            w, h = dimension(s["box"])
            cx, cy = center(s["box"])
            dx = abs(x - cx) / w
            dy = abs(y - cy) / h
            if min(w, h) < 17 or h < 1.05 * dimension(v["box"])[1]:
                continue
            if max(dx, dy) > 0.39 and s["peers"] < 2:
                continue
            if w * h > 45 * np.prod(dimension(v["box"])) and s["peers"] < 1:
                continue
            fitness = 0.22 * s["fit"] + 0.16 * min(s["peers"], 4) - 0.6 * (dx + dy)
            parts.append((fitness, i))
        if parts:
            q, i = max(parts)
            if q > 0.047:
                v.update(frame=i, meter=round(q, 3))
    return choices


def pools(choices):
    groups = defaultdict(list)
    for v in choices:
        candidate = dict(v, rank=round(v["score"] + 0.55 * v.get("meter", 0), 3))
        groups[v["norm"]].append(candidate)
    for k, values in groups.items():
        keep = []
        for v in sorted(values, key=lambda z: -z["rank"]):
            if any(
                printmap.iou(v["box"], p["box"]) > 0.28
                or "frame" in v
                and v.get("frame") == p.get("frame")
                for p in keep
            ):
                continue
            keep.append(v)
        groups[k] = keep
    return groups


def resolve(choices, shapes, observed):
    buckets = pools(choices)
    people = roster(observed)
    counts = Counter(clean(v) for _, v in people)
    chosen = []
    for role, name in people:
        word = clean(name)
        options = buckets[word]
        if counts[word] == 1:
            if len(options) > 1 and options[0]["rank"] < options[1]["rank"] + 0.124:
                continue
            if not options:
                continue
            pick = options[0]
        else:
            if len(options) != 2 or counts[word] != 2 or role == "subject":
                continue
            ordered = sorted(options, key=lambda e: center(e["box"])[0])
            if center(ordered[1]["box"])[0] - center(ordered[0]["box"])[0] < 100:
                continue
            pick = ordered[int(role == "dest")]
        box = pick["box"]
        kin = "word"
        if "frame" in pick:
            plate = shapes[pick["frame"]]
            box = plate["box"]
            kin = plate["kind"]
        chosen.append(dict(role=role, label=name, box=box, kind=kin, source=pick))
    # One printed instance cannot anchor two different names.
    sites = []
    for site in chosen:
        conflict = [
            other
            for other in chosen
            if other is not site
            and (
                printmap.iou(site["box"], other["box"]) > 0.47
                or set(site["source"]["parts"]) & set(other["source"]["parts"])
            )
        ]
        if any(t["source"]["rank"] >= site["source"]["rank"] - 0.16 for t in conflict):
            continue
        sites.append(site)
    return sites
