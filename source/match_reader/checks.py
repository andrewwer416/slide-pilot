"""Independent route evidence, including evidence against connecting an item."""

from collections import defaultdict
from math import dist

import numpy as np

from . import anchors, geometry, roles, runs, strokes
from .proof import route


def measure(rgb, layers, resources, terms, native=()):
    terms = [dict(label_entry, role="candidate") for label_entry in terms]
    profiles = strokes.Profiles(rgb, layers, native)
    ends = strokes.terminals(resources, terms)
    data = {}
    objects = resources["standard"]["objs"]
    for tag, fn in [("direct", strokes.direct), ("bend", runs.bend)]:
        paths = fn(profiles, resources, terms, ends)
        data[tag] = dict(paths=anchors.projections(paths, objects), objs=objects)
    return data, profiles


def dominant(surface, terms):
    terms = [dict(label_entry, role="candidate") for label_entry in terms]
    # A page of straight lines is more reliably grouped by a full
    # end-to-end measurement than by looking for local T intersections.
    strong = []
    events = roles.observations({"direct": surface["direct"]}, terms)
    seen = set()
    for event in events:
        h = event["hits"]
        if len(h) != 2:
            continue
        key = tuple(sorted(h))
        path = surface["direct"]["paths"][event["index"]]
        if (
            key in seen
            or min(v["cost"] for v in h.values()) > 22
            or max(v["cost"] for v in h.values()) > 39
        ):
            continue
        if min(v["margin"] for v in h.values()) < 4:
            continue
        if path["profile"][3] < 50:
            continue
        strong.append(path)
        seen.add(key)
    if len(strong) >= max(3, len(terms) * 0.32):
        return {"direct": dict(surface["direct"], paths=strong)}


def validate(data, lines):
    approved = {}
    direct = defaultdict(set)
    for k, v in data.items():
        proposals = anchors.hypotheses(v, lines)
        groups = defaultdict(set)
        for h in proposals:
            a, b = h["start"], h["end"]
            if (
                h["multiple"]
                or max(a["cost"], b["cost"]) > 39
                or min(a["cost"], b["cost"]) > 22
            ):
                continue
            path = v["paths"][h["index"]]
            if min(a["margin"], b["margin"]) < 3:
                continue
            if k == "direct" and path["profile"][3] < 50:
                continue
            if k == "bend" and max(a["cost"], b["cost"]) > 25:
                continue
            groups[h["a"]].add(h["b"])
            if k == "direct":
                direct[h["a"]].add(h["b"])
        if k == "bend":
            for j, targets in groups.items():
                agreed = targets & direct[j]
                if len(agreed) == 1:
                    groups[j] = agreed
        clean = [j for j, targets in groups.items() if len(targets) == 1]
        if len(clean) < max(
            3, 0.48 * sum(label_entry["role"] == "item" for label_entry in lines)
        ):
            continue
        seen = {}
        for h in proposals:
            if h["a"] not in clean or h["b"] not in groups[h["a"]]:
                continue
            key = h["a"], h["b"]
            path = v["paths"][h["index"]]
            seen.setdefault(key, path)
        approved[k] = dict(v, paths=[dict(p, verified=True) for p in seen.values()])
    return approved


def interruptions(profiles, resources, lines):
    rails = runs.all_runs(profiles)
    if not 2 <= len(rails) <= 122:
        return {}
    dots = runs.marks(profiles.layers)
    links = runs.turns(rails, profiles.layers[4])
    ends = list(
        runs.legs(profiles, rails, dots, links, resources["standard"]["objs"], lines)
    )
    out = {}
    for a, t, pa, da in ends:
        if da or lines[a]["role"] != "item":
            continue
        p = pa[-1]
        for b, s, pb, db in ends:
            if db or lines[b]["role"] != "dest":
                continue
            q = pb[-1]
            if not 6 <= dist(p, q) <= 171:
                continue
            v = geometry.unit(p, q)
            u = geometry.unit(pa[-2], p)
            w = geometry.unit(q, pb[-2])
            if min(geometry.dot(v, u), geometry.dot(v, w)) < 0.999:
                continue
            ridge, wire, cover = profiles.sample(p, q, 2)
            if np.mean(ridge.max(1) < 32) < 0.26:
                continue
            # A solid dot or a tip is a physical junction, not a gap.
            x, y = np.rint(np.linspace(p, q, round(dist(p, q)) + 1)).astype(int).T
            if (
                max(
                    int(c[y, x].max()) for c in (profiles.layers[1], profiles.layers[4])
                )
                >= 112
            ):
                continue
            out[a] = [p, q]
    return out


def invalid_single(best, resources, profiles):
    # Negative evidence must be about this specific candidate. Do not
    # convert a vote tie, a weak legible route or an unread word into a gap.
    h = best["choice"]
    path = resources[best["stage"]]["paths"][h["index"]]
    points = [path["ends"][h[k]["tip"]]["xy"] for k in ("start", "end")]
    if len(path["ends"]) > max(12, 2 * h["fanout"] + 4) and not path.get("dots"):
        return "isolated noisy component"
    for key, pt in zip(("start", "end"), points):
        contact = h[key]
        if contact.get("port") is not None:
            continue
        if contact["card"] is None and contact["cost"] > 33:
            return "no landing surface"
        observed = sum(
            any(
                dist(pt, t["xy"]) <= 10
                for p in r["paths"]
                if p["length"] >= 70
                for t in p["ends"]
            )
            for name, r in resources.items()
            if name
            in ("sensitive", "standard", "strong", "smaller", "larger", "ridges")
        )
        if observed < 2 and (contact["card"] is None or contact["margin"] < 10):
            return "unstable endpoint"
    path = route(dict(path=path["edges"], ends=points))
    if not path:
        return "no walkable branch"
    for a, b in zip(path, path[1:]):
        if dist(a, b) < 40:
            continue
        ridge, wire, cover = profiles.sample(a, b, 2)
        signal = ridge.max(1)
        f = signal > max(15, min(68, float(np.median(signal)) * 0.34))
        gaps = np.diff(np.r_[0, np.flatnonzero(f), len(f)])
        if gaps.max() >= 10 and np.count_nonzero(gaps > 3) <= 2:
            return "visible break"


def orphan_traces(rows, lines, resources, rgb=None):
    """Locate a visible open end with matching start/end positions at
    independent image resolutions. Record a witness for inspection."""
    watch = {r["a"] for r in rows if r["reason"] in ("unconnected", "single")}
    if not watch:
        return
    views = {
        k: v
        for k, v in resources.items()
        if k in ("color", "standard", "smaller", "larger")
    }
    seen = defaultdict(list)
    for obs in roles.observations(views, lines):
        if len(obs["hits"]) != 1:
            continue
        i = next(iter(obs["hits"]))
        if i not in watch:
            continue
        entry = obs["hits"][i]
        path = views[obs["stage"]]["paths"][obs["index"]]
        if len(path["ends"]) != 2 or path["length"] < 124 or entry["cost"] > 25:
            continue
        pts = [entry["point"], path["ends"][1 - entry["tip"]]["xy"]]
        if dist(*pts) < 92:
            continue
        seen[i].append((obs["stage"], pts, path))
    for r in rows:
        records = seen[r["a"]]
        for stage, points, path in records:
            stages = {
                k for k, other, p in records if max(map(dist, points, other)) <= 10
            }
            if len(stages) < 2:
                continue
            if r["reason"] == "single":
                first = r["alternatives"][0]
                h = first["choice"]
                comp = resources[first["stage"]]["paths"][h["index"]]
                # The lone opposing trace must come from a noisy merger.
                if len(stages) < 3:
                    continue
                if len(comp["ends"]) < 9:
                    # Isolated low-resolution merges happen at small breaks
                    # and crossings. Require the stub at multiple scales and
                    # directly confirm the break in the original pixels.
                    if "larger" not in stages or not stages.intersection(
                        {"standard", "color"}
                    ):
                        continue
                    from . import breaks

                    trace = route(dict(path=path["edges"], ends=points))
                    if not trace:
                        continue
                    source = next(
                        (q for q in reversed(trace) if dist(q, points[-1]) > 26), None
                    )
                    if source is None or rgb is None:
                        continue
                    gap = breaks.from_open(rgb, source, points[-1])
                    if not gap:
                        continue
                    r.update(gap=gap)
            r.update(
                reason="unconnected",
                rejection="visible open end",
                open_trace=dict(
                    ends=points, path=path["edges"], support=sorted(stages)
                ),
            )
            break


def adjudicate(rows, lines, resources, profiles):
    orphan_traces(rows, lines, resources, profiles.rgb)
    blocked = interruptions(profiles, resources, lines)

    def exit_point(candidate):
        h = candidate["choice"]
        path = resources[candidate["stage"]]["paths"][h["index"]]
        return path["ends"][h["end"]["tip"]]

    arrows = [
        exit_point(r["alternatives"][0])["tip"] > 145
        for r in rows
        if r["b"] is not None
    ]
    for r in rows:
        if r["a"] not in blocked:
            continue
        p, q = blocked[r["a"]]

        def covers_break(candidate):
            if not candidate.get("verified"):
                return False
            end = exit_point(candidate)
            if (
                dist(end["xy"], p) <= 9
                and end["tip"] < 80
                and sum(arrows) >= max(3, 0.68 * len(arrows))
            ):
                # Text or a drawing interrupting an arrowshaft is not
                # a receptor merely because ink touches the obstruction.
                center = anchors.center(lines[candidate["b"]]["box"])
                if dist(center, p) + dist(center, q) < dist(p, q) + 7:
                    return False
            return True

        if not any(covers_break(a) for a in r["alternatives"]):
            r.update(
                b=None,
                reason="unconnected",
                rejection="visible break",
                gap=blocked[r["a"]],
            )
    # On an arrow diagram with separate incoming ports, a weak route
    # cannot reuse an occupied port unless there is a verified branch.
    marked = [
        exit_point(r["alternatives"][0])["xy"]
        for r in rows
        if r["b"] is not None
        and r["alternatives"][0].get("verified")
        and exit_point(r["alternatives"][0])["tip"] >= 145
    ]
    if len(marked) >= max(3, len(rows) * 0.5):
        for r in rows:
            if r["b"] is None:
                continue
            tag = r["alternatives"][0]
            if tag.get("verified"):
                continue
            component = resources[tag["stage"]]["paths"][tag["choice"]["index"]]
            if component["dots"]:
                continue
            # A text box overprinted by a late edit can be mistaken for an
            # incoming arrow in a crowded component. Check the actual tip.
            point = exit_point(tag)["xy"]
            if (
                len(component["ends"]) > 2
                and geometry.maximum(profiles.layers[4], point, 9) < 90
                and min(dist(point, z) for z in marked) < 48
                and profiles.overprint(point)
            ):
                r.update(b=None, reason="conflict", rejection="unmarked lead over text")
                continue
            if len(tag["views"]) >= 4:
                continue
            if min(dist(exit_point(tag)["xy"], pt) for pt in marked) < 20:
                r.update(
                    b=None, reason="conflict", rejection="uncertain shared terminal"
                )
    for r in rows:
        if r["reason"] == "single":
            rejection = invalid_single(r["alternatives"][0], resources, profiles)
            if rejection:
                r.update(reason="unconnected", rejection=rejection)


def weak_annotations(rows, lines, rgb, objects):
    # A fragment of a longer note can have just enough edit similarity
    # to pass inventory registration. Check how the other items are styled.
    candidates = [
        r for r in rows if r["b"] is None and 0 < lines[r["a"]]["match"] < 0.83
    ]
    if not candidates or len(rows) < 4:
        return rows
    features = roles.features(rgb, lines, objects)
    ignore = set()
    for row in candidates:
        i = row["a"]
        t = lines[i]
        if t["text"].casefold() not in t.get("ref", "").casefold():
            continue
        peer = max(
            roles.similarity(features[i], features[r["a"]]) for r in rows if i != r["a"]
        )
        if peer < 0.18:
            ignore.add(i)
    return [r for r in rows if r["a"] not in ignore]
