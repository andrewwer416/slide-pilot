"""Keep the physical graph alive when a site has no reading."""

import re
from collections import Counter, defaultdict

from match_reader import landmarks
from match_reader.labels import area, box_dist, center, contains, dimension

from . import assign, neighborhood, seek


def same(a, b):
    x, y = center(a)
    u, v = center(b)
    w, h = dimension(a)
    c, d = dimension(b)
    return abs(x - u) < 0.28 * max(w, c) and abs(y - v) < 0.28 * max(h, d)


def semantic_key(raw):
    # A numerical specification on a separate line isn't a name.
    head = re.fullmatch(r"\s*([a-zA-Z])\s*[,;:]\s*\d+(?:\.\d+)?\s*", raw)
    return assign.clean(head[1] if head else raw)


def inscriptions(rgb, shapes, group, choices, names):
    refs = {assign.clean(n): n for n in names}
    readings = seek.narrow(rgb, shapes, group)
    found = []
    for ix, (i, votes) in enumerate(zip(group["ids"], readings)):
        shape = shapes[i]
        box = shape["box"]
        hits = defaultdict(list)
        for word, mean, conf in votes:
            key = semantic_key(word)
            if not key or mean < 0.34:
                continue
            hits[key].append(0.58 * mean + 0.42 * conf)
        # Independent reading of the original page.
        raw = defaultdict(float)
        for v in choices:
            if assign.inside(box, v["box"]) and v["norm"] in refs:
                raw[v["norm"]] = max(raw[v["norm"]], v["score"])
        eligible = []
        for key in set(hits) | set(raw):
            if key not in refs:
                continue
            direct = hits.get(key, [])
            score = sum(direct) + raw.get(key, 0)
            if (
                len(direct) >= 2
                and sum(direct) >= 1.23
                or key in raw
                and (raw[key] >= 0.96 or direct)
            ):
                eligible.append((score, key))
        if not eligible:
            continue
        score, key = max(eligible)
        if any(other != key and val >= score - 0.53 for val, other in eligible):
            continue
        if any(
            other != key
            and sum(val) > score + 0.4
            and (other in refs or key not in raw or {key, other} - {"i", "l", "1"})
            for other, val in hits.items()
        ):
            continue
        found.append(
            dict(
                label=refs[key],
                box=box,
                kind=shape["kind"],
                role="subject",
                source=dict(
                    frame=i,
                    box=group["ink"][ix][0] if group["ink"][ix] else box,
                    label=refs[key],
                    rank=round(float(score), 3),
                ),
            )
        )
    seen = Counter(s["label"] for s in found)
    return [s for s in found if seen[s["label"]] == 1]


def attachments(group, shapes, choices, used=None, below=False):
    records = []
    for idx in group["ids"]:
        if used and idx in used:
            continue
        shape = shapes[idx]
        box = shape["box"]
        w, h = dimension(box)
        options = []
        for v in choices:
            t = v["box"]
            x, y = center(t)
            if contains(box, (x, y)):
                continue
            cost = box_dist(box, (x, y)) / min(w, h)
            if below:
                if (
                    not box[3] - 0.02 * h <= t[1] <= box[3] + 0.74 * h
                    or x < box[0] - 0.17 * w
                    or x > box[2] + 0.17 * w
                ):
                    continue
                cost = abs(t[1] - box[3]) / h + abs(x - center(box)[0]) / (1.9 * w)
            elif cost > 1.36:
                continue
            options.append((cost, v))
        if not options:
            continue
        cost, pick = min(options, key=lambda p: p[0])
        if any(q["norm"] != pick["norm"] and val < cost + 0.22 for val, q in options):
            continue
        records.append((idx, pick, cost))
    return [
        (i, v)
        for i, v, q in records
        if not any(
            p["norm"] == v["norm"] and j != i and quality < q + 0.22
            for j, p, quality in records
        )
    ]


def external(rgb, group, shapes, choices, observed, used=None, below=False):
    refs = {assign.clean(n): n for role, n in assign.roster(observed)}
    sites = []
    for idx, pick in attachments(group, shapes, choices, used, below):
        key = pick["norm"]
        if key not in refs:
            continue
        shape = shapes[idx]
        sites.append(
            dict(
                label=refs[key],
                box=shape["box"],
                kind=shape["kind"],
                role="subject",
                source=dict(
                    frame=idx, box=pick["box"], label=pick["text"], rank=pick["score"]
                ),
            )
        )
    return sites


def refine(rgb, choices, observed):
    # Merge proposals for one printed word, including repeats at different zooms.
    picks = []
    for a in sorted(choices, key=lambda p: -p["score"]):
        if any(p["norm"] == a["norm"] and same(p["box"], a["box"]) for p in picks):
            continue
        picks.append(a)
    if "subjects" in observed and not all(len(v["norm"]) <= 2 for v in picks):
        return picks
    for a in picks:
        if len(a["norm"]) > 3:
            continue
        rect = landmarks.tighten(rgb, a["box"])
        if rect and area(rect) > 0.12 * area(a["box"]):
            a["box"] = rect
    # A printed column of similar-sized labels is better supported than
    # the same letter appearing in a title or paragraph.
    for a in picks:
        w, h = dimension(a["box"])
        x, y = center(a["box"])
        common = set()
        for p in picks:
            if p is a or p["norm"] == a["norm"]:
                continue
            cw, ch = dimension(p["box"])
            u, v = center(p["box"])
            if (
                0.72 < h / ch < 1.37
                and abs(x - u) < max(12, 0.37 * max(w, cw))
                and 1.26 * h < abs(y - v) < 7.9 * h
            ):
                common.add(p["norm"])
        if len(common) >= 2:
            a["score"] += 0.34
    return picks


def multi(choices, shapes, observed):
    # The same name can occur in different places on a repeated diagram.
    ref = {assign.clean(v): v for v in observed["subjects"]}
    options = assign.pools(choices)
    for name, z in options.items():
        for item in z:
            if item["score"] < 0.92:
                continue
            box = item["box"]
            kind = "word"
            if "frame" in item:
                panel = shapes[item["frame"]]
                box = panel["box"]
                kind = panel["kind"]
            else:
                x, y = center(box)
                near = [
                    (box_dist(e["box"], (x, y)), i)
                    for i, e in enumerate(shapes)
                    if e["kind"] == "oval"
                    and min(dimension(e["box"])) > 27
                    and not e["contains"]
                ]
                if near:
                    d, i = min(near)
                    if d < 2.1 * dimension(box)[1]:
                        box = shapes[i]["box"]
                        kind = "oval"
            yield dict(label=ref[name], role="subject", kind=kind, box=box, source=item)


def stage(rgb, observation, observed, question, shapes):

    choices = assign.ballot(observation["readings"], observed, question)
    words = {assign.clean(v) for role, v in assign.roster(observed)}
    repeat = bool(
        re.search(
            r"\b(?:repeat|repeated|each occurrence|each copy)\b", question.lower()
        )
    )
    visible = list(assign.visible(observation["readings"]))
    choices.extend(neighborhood.confirm(rgb, visible, words, repeat))
    choices.extend(neighborhood.disputed(rgb, visible, words))
    choices = refine(rgb, choices, observed)
    candidates = assign.owners(choices, shapes)
    first = assign.resolve(candidates, shapes, observed)
    if "subjects" in observed and repeat:
        first = list(multi(candidates, shapes, observed))
        from . import emblems

        emblems.fragments(rgb, first)
    neighborhood.cards(rgb, first)
    neighborhood.expand(rgb, shapes, first)
    if len(first) < len(words) and all(len(s) == 1 for s in words):
        from . import pins

        micro = pins.colored(rgb, assign.roster(observed))
        if micro:
            return micro, []
    if "subjects" not in observed:
        return first, []
    names = observed["subjects"]
    short = sum(len(assign.clean(n)) == 1 for n in names)
    options = seek.choose(rgb, shapes, len(names))
    for group in options:
        if group["score"] < 0.39:
            continue
        ids = group["ids"]
        if len(ids) < 0.78 * len(names) or len(ids) > 1.32 * len(names):
            continue
        nodes = [shapes[i]["box"] for i in ids]
        if short > 0.65 * len(names):
            if sum(group["solid"]) > 0.65 * len(ids):
                matched = external(rgb, group, shapes, choices, observed)
                matched.extend(
                    neighborhood.independent(rgb, matched, shapes, group, names)
                )
            else:
                matched = inscriptions(rgb, shapes, group, choices, names)
                if len(matched) < 0.45 * len(names):
                    continue
                extra = external(
                    rgb,
                    group,
                    shapes,
                    choices,
                    observed,
                    {s["source"]["frame"] for s in matched},
                )
                claimed = {s["label"] for s in matched}
                for s in extra:
                    if len(s["label"]) > 2 and s["label"] not in claimed:
                        matched.append(s)
            if len(matched) < 0.42 * len(names):
                continue
            vacant = [
                shapes[i]["box"]
                for i, filled in zip(ids, group["solid"])
                if i not in {s["source"]["frame"] for s in matched}
                and (filled or sum(group["solid"]) < 0.65 * len(ids))
            ]
            return matched, vacant
        if min(min(dimension(b)) for b in nodes) >= 62 and group["shape"] == "oval":
            ext = external(rgb, group, shapes, choices, observed, below=True)
            if len(ext) >= 0.86 * len(names) and sum(
                1 for s in first if s["kind"] == "word"
            ) >= 0.72 * len(names):
                return ext, []
    from . import emblems

    emblems.complete_captions(rgb, first, shapes, question)
    return first, []
