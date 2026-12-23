"""Reconcile visual inventories, repeated design patterns and branching topology.

Reader votes are a prior on the meaning of a label. They never supply an edge.
"""

import math
from collections import defaultdict

import numpy as np

from .anchors import _alignments, bind_cards, nearest
from .inventory import token
from .labels import center, dimension


def features(rgb, lines, objs):
    result = []
    attached, _ = bind_cards(objs, lines)
    for j, label_entry in enumerate(lines):
        b = label_entry["box"]
        x, y = center(b)
        w, h = dimension(b)
        patch = rgb[max(0, b[1]) : b[3], max(0, b[0]) : b[2]]
        if patch.size == 0:
            patch = np.zeros((1, 1, 3), np.float32)
        colors = patch.reshape(-1, 3)[:: max(1, patch.size // 8000)]
        bg = np.median(colors, axis=0)
        delta = np.max(np.abs(colors - bg), axis=1)
        fg = np.median(colors[delta >= np.percentile(delta, 92)], axis=0)
        options = [
            (c, i)
            for i, items in attached.items()
            for k, c in items
            if j == k and c < 0
        ]
        if options:
            card = objs[min(options)[1]]
            cw, ch = dimension(card["box"])
        else:
            cw = ch = 0
        result.append(dict(x=x, y=y, w=w, h=h, fg=fg, bg=bg, cw=cw, ch=ch))
    return result


def similarity(f, g):
    bg = float(np.max(np.abs(f["bg"] - g["bg"])))
    fg = float(np.max(np.abs(f["fg"] - g["fg"])))
    size = abs(math.log(max(f["h"], 1) / max(g["h"], 1)))
    align = min(abs(f["x"] - g["x"]), abs(f["y"] - g["y"]))
    col = math.exp(-bg / 51 - fg / 88)
    geom = math.exp(-size * 3.2)
    style = 0.74 * geom * col + 0.26 * math.sqrt(geom * col) * math.exp(-align / 70)
    if f["cw"] and g["cw"]:
        card = math.exp(
            -abs(math.log(f["cw"] / g["cw"])) * 3
            - abs(math.log(f["ch"] / g["ch"])) * 3.2
        )
        style = max(
            style, (0.5 + 0.50 * math.exp(-bg / 42)) * (card * 0.87 + geom * 0.13)
        )
    return style


def observations(resources, entries):
    out = []
    for stage, measure in resources.items():
        objs = measure["objs"]
        paths = measure["paths"]
        bound = bind_cards(objs, entries)
        offsets = _alignments(entries, paths)
        for i, path in enumerate(paths):
            if (
                path["blocked"]
                or path["length"] < 65
                or (path.get("stroke", 1) < 0.38 and not path.get("intermittent"))
            ):
                continue
            hits = {}
            for k, tip in enumerate(path["ends"]):
                v = nearest(
                    tip, objs, entries, bound, offsets, path.get("native", False)
                )
                if (
                    not v
                    or v["cost"] >= 55
                    or tip.get("interior")
                    and v["card"] is None
                ):
                    continue
                j = v["label"]
                if j not in hits or v["cost"] < hits[j]["cost"]:
                    hits[j] = dict(v, tip=k, arrow=tip["tip"], point=tip["xy"])
            if hits:
                out.append(dict(stage=stage, index=i, hits=hits))
    return out


def _omitted_peer(rgb, members, feats, j, n, obs):
    """A bare caption missing from the overview can still own a terminal."""
    from .scene import printmap

    line = members[j]
    word = token(line["text"])
    if len(word) < 2 or any(token(m["text"]) == word for m in members[:n]):
        return False
    h = feats[j]["h"]
    peers = [
        k
        for k in range(n)
        if similarity(feats[j], feats[k]) >= 0.53
        and min(
            abs(feats[j]["y"] - feats[k]["y"]),
            abs(feats[j]["x"] - feats[k]["x"]),
            abs(line["box"][0] - members[k]["box"][0]),
            abs(line["box"][2] - members[k]["box"][2]),
        )
        < 0.8 * h
    ]
    if len(peers) < 2:
        return False
    contacts = defaultdict(set)
    for event in obs:
        hits = event["hits"]
        if j not in hits or len(hits) != 2:
            continue
        (k,) = set(hits) - {j}
        if (
            k >= n
            or max(v["cost"] for v in hits.values()) > 23
            or min(v["margin"] for v in hits.values()) < 8
        ):
            continue
        contacts[k].add(event["stage"])
    if len(contacts) != 1:
        return False
    stages = next(iter(contacts.values()))
    if len(stages) < 2 and "native" not in stages:
        return False
    if line.get("kind") == "native":
        return True
    ((read, scores),) = printmap.read(rgb, [line["box"]])
    return bool(token(read) == word and scores and min(scores) > 0.76)


def recover(entries, remaining, rgb, resources):
    """Find overlooked peers at the other side of the slide."""
    if len(entries) < 3 or len(entries) > 26:
        return entries
    h, w = rgb.shape[:2]
    reserve = [
        label_entry
        for label_entry in remaining
        if len(token(label_entry["text"])) >= 2
        and 0.12 * h < center(label_entry["box"])[1] < 0.92 * h
        and dimension(label_entry["box"])[0] < 0.31 * w
        and dimension(label_entry["box"])[1] > 9
    ]
    # Exclude repeated furniture and subtitles next to an already registered label.
    counts = defaultdict(int)
    for label_entry in reserve:
        counts[token(label_entry["text"])] += 1
    heights = [dimension(label_entry["box"])[1] for label_entry in entries]
    typical = float(np.median(heights))

    def secondary(label_entry):
        if counts[token(label_entry["text"])] > 1:
            return True
        w, h = dimension(label_entry["box"])
        x, y = center(label_entry["box"])
        if h < typical * 0.70 or h > typical * 1.65:
            return True
        if len(label_entry["text"]) > max(
            28, max(len(e["text"]) for e in entries) * 1.6
        ):
            return True
        for e in entries:
            a = e["box"]
            u, v = center(a)
            ww, hh = dimension(a)
            if (
                abs(v - y) < max(44, 1.7 * hh)
                and abs(x - u) < max(68, (w + ww) * 0.59)
                and h < 1.15 * hh
            ):
                return True
        return False

    reserve = [label_entry for label_entry in reserve if not secondary(label_entry)]
    if not reserve or len(reserve) > 90:
        return entries
    members = [dict(label_entry, role="known") for label_entry in entries + reserve]
    ref = next(iter(resources.values()))
    feats = features(rgb, members, ref["objs"])
    n = len(entries)
    obs = [
        ev
        for ev in observations(dict(list(resources.items())[:2]), members)
        if len(ev["hits"]) <= 5
    ]
    seen = set()
    connected = set()
    for r in obs:
        hits = {j for j, v in r["hits"].items() if v["cost"] < 35}
        seen.update(hits)
        if any(j < n for j in hits):
            connected.update(hits)
    out = list(entries)
    connected = {
        j
        for j in connected
        if any(
            j in r["hits"]
            and r["hits"][j]["cost"] < 29
            and any(k < n and v["cost"] < 32 for k, v in r["hits"].items())
            for r in obs
        )
    }
    potential = set()
    for j in range(n, len(members)):
        mates = sorted((similarity(feats[j], feats[k]) for k in range(n)), reverse=True)
        if (j in connected and mates[0] > 0.38 and mates[1] > 0.23) or (
            j in seen and mates[1] > 0.75
        ):
            potential.add(j)
        # A whole column can be new. Check for distinct, repeated objects
        # other line terminals meet in this area.
        support = sum(
            1
            for k in connected
            if k >= n and k != j and similarity(feats[j], feats[k]) >= 0.45
        )
        if j in connected and support >= 1:
            potential.add(j)
    # A whole side may be skipped, including its disconnected entries.
    # A repeated native font and color can identify an isolated peer.
    # Require two geometrically recovered neighbors and existing examples.
    if len(potential) >= 2:
        grounded = potential.copy()
        for j in range(n, len(members)):
            if j in potential:
                continue
            font = members[j].get("style")
            if not font:
                continue
            matching = [
                k
                for k in grounded
                if members[k].get("style") == font
                and min(
                    abs(feats[k]["x"] - feats[j]["x"]),
                    abs(feats[k]["y"] - feats[j]["y"]),
                )
                < 86
            ]
            if (
                len(matching) >= 2
                and sum(label_entry.get("style") == font for label_entry in entries)
                >= 2
            ):
                potential.add(j)
    if len(potential) == 1:
        j = next(iter(potential))
        votes = {
            r["stage"]
            for r in obs
            if j in r["hits"]
            and r["hits"][j]["cost"] < 29
            and any(k < n and v["cost"] < 32 for k, v in r["hits"].items())
        }
        owned = {
            names[0][0]
            for names in bind_cards(ref["objs"], members)[0].values()
            if len(names) == 1 and names[0][1] < 0
        }
        if j not in owned:
            if _omitted_peer(rgb, members, feats, j, n, obs):
                out.append(
                    dict(
                        members[j],
                        ref=members[j]["text"],
                        votes=[],
                        match=1.0,
                        discovery="terminal",
                    )
                )
            return out
        similar = sum(
            k in owned and similarity(feats[j], feats[k]) > 0.52 for k in range(n)
        )
        if (len(votes) >= 2 or "native" in votes) and similar >= 2:
            out.append(
                dict(members[j], ref="", votes=[], match=0.0, discovery="terminal")
            )
        return out
    if not potential:
        return out
    for j in range(n, len(members)):
        f = feats[j]
        near = [
            k
            for k in potential
            if k != j
            and (min(abs(f["x"] - feats[k]["x"]), abs(f["y"] - feats[k]["y"])) < 125)
            and similarity(f, feats[k]) > 0.29
        ]
        strength = max(similarity(f, feats[k]) for k in range(n))
        if j in potential or (len(near) >= 2 and strength > 0.37):
            out.append(dict(members[j], ref="", votes=[], match=0.0))
    return out


def _ballots(terms):
    counts = defaultdict(set)
    for i, line in enumerate(terms):
        for r, role in line.get("votes", ()):
            counts[r, role].add(i)
    vote = np.zeros(len(terms), np.float32)
    for r in sorted({r for r, k in counts}):
        a, b = counts[r, 0], counts[r, 1]
        if a <= b:
            b = b - a
        elif b <= a:
            a = a - b
        weight = 1.0 if r == 0 else 0.58
        for i in a:
            vote[i] -= weight
        for i in b:
            vote[i] += weight
    return vote


def infer(terms, rgb, resources):
    entries = [dict(label_entry, role="candidate") for label_entry in terms]
    n = len(entries)
    if n < 2:
        return [], dict(state="inventory")
    votes = _ballots(entries)
    obs = observations(resources, entries)
    primary = next(iter(resources.values()))
    feats = features(rgb, entries, primary["objs"])
    ties = []
    for i in range(n):
        nearest_matches = sorted(
            ((similarity(feats[i], feats[j]), j) for j in range(n) if i != j),
            reverse=True,
        )
        for weight, j in nearest_matches[:4]:
            if weight > 0.32:
                ties.append((i, j, (weight - 0.32) * 0.66))
    # A model can have two internally consistent groups in reverse order.
    # Reward keeping its groups together, then let connector evidence orient them.
    weight = 1.84 / max(2, n - 1)
    for i in range(n):
        for j in range(i):
            if votes[i] * votes[j]:
                ties.append((i, j, weight * float(np.sign(votes[i] * votes[j]))))
    votes_backup = votes.copy()
    votes *= 0.23
    groups = defaultdict(dict)
    for event in obs:
        hits = event["hits"]
        if len(hits) < 2 or len(hits) > 10:
            continue
        path = resources[event["stage"]]["paths"][event["index"]]
        weight = max(0.2, 1 - max(v["cost"] for v in hits.values()) / 70) * min(
            1, path["length"] / 210
        )
        key = tuple(sorted(hits))
        old = groups[key].get(event["stage"], (0, None))
        if weight > old[0]:
            groups[key][event["stage"]] = (weight, event)
    quality = {
        k: sum(w for w, t in g.values()) / len(resources) for k, g in groups.items()
    }
    for k, g in groups.items():
        for w, t in g.values():
            arrows = [i for i, v in t["hits"].items() if v["arrow"] >= 155]
            if len(arrows) == 1:
                votes[arrows[0]] += w / len(resources) * 1.75

    # Search role assignments using a bounded beam, with both directions
    # represented until the strongest geometric constraints are available.
    def score(z, count):
        energy = np.sum(z * votes[:count], axis=1)
        for i, j, weight in ties:
            if max(i, j) < count:
                energy -= weight * (z[:, i] != z[:, j])
        appearances = defaultdict(list)
        for members, q in quality.items():
            if max(members) >= count:
                continue
            tally = z[:, members].sum(axis=1)
            energy += np.where(tally == 1, 1.0, -0.40) * q * (2.2 + 0.75 * len(members))
            for j in members:
                appearances[j].append(q)
        for j, qs in appearances.items():
            if len(qs) > 1:
                energy += z[:, j] * min(3.0, (sum(qs) - max(qs)) * 2.0)
        return energy

    states = np.zeros((1, 0), np.uint8)
    for i in range(n):
        states = np.repeat(states, 2, axis=0)
        states = np.column_stack(
            [states, np.arange(len(states), dtype=np.uint32).astype(np.uint8) & 1]
        )
        if len(states) > 2048:
            keep = np.argpartition(-score(states, i + 1), 2047)[:2048]
            states = states[keep]
    choices = score(states, n)
    choices[(states.sum(axis=1) == 0) | (states.sum(axis=1) == n)] = -1e6
    top = int(choices.argmax())
    result = states[top]
    confidence = [
        round(float(choices[top] - choices[states[:, j] != v].max()), 3)
        if np.any(states[:, j] != v)
        else 999.0
        for j, v in enumerate(result)
    ]
    for j, label_entry in enumerate(entries):
        label_entry["role"] = "dest" if result[j] else "item"
        label_entry["margin"] = confidence[j]
    # A merger near a crossing can make a whole receiving card look like
    # a member of the other set. Reconcile a minority disagreement only
    # with independent support from the repeated typography of both groups.
    present = [i for i, v in enumerate(votes_backup) if v]
    agree = {i for i in present if (votes_backup[i] > 0) == bool(result[i])}
    if len(agree) * 2 < len(present):
        agree = set(present) - agree
    dissent = set(present) - agree
    if dissent and (
        len(dissent) == 1
        and len(agree) >= max(6, len(entries) * 0.78)
        or len(present) == n
        and n >= 8
    ):
        # Missing wires can leave several peers isolated. Require a
        # consistent inventory AND a wide, empty strip between the groups.
        left = [i for i in present if votes_backup[i] < 0]
        right = [i for i in present if votes_backup[i] > 0]
        if min(len(left), len(right)) >= 3:
            for axis, span in [("x", rgb.shape[1]), ("y", rgb.shape[0])]:
                p = [feats[i][axis] for i in left]
                q = [feats[i][axis] for i in right]
                if (
                    max(min(p) - max(q), min(q) - max(p)) > 0.39 * span
                    and max(np.ptp(p), np.ptp(q)) < 0.22 * span
                ):
                    for j in dissent:
                        entries[j].update(
                            role="item" if result[j] else "dest", bank_agreement=True
                        )
                    dissent.clear()
                    break
    if dissent and len(agree) >= max(4, len(present) * 0.74):
        for i in dissent:

            def styles(same):
                return sorted(
                    [
                        similarity(feats[i], feats[j])
                        for j in agree
                        if (votes_backup[i] == votes_backup[j]) == same
                    ],
                    reverse=True,
                )

            support, opposition = styles(True), styles(False)
            if (
                len(support) >= 2
                and opposition
                and support[1] > 0.44
                and support[1] - opposition[0] > 0.24
            ):
                entries[i].update(
                    role="item" if result[i] else "dest", style_agreement=True
                )
    return entries, dict(state="grouped", margin=min(confidence), observations=len(obs))


def annotations(terms, rgb, objects):
    """Separate an isolated small annotation from large repeated panels.

    Require three similar full-size peers in the same proposed group.
    Other types of artwork and low agreement stay in the inventory.
    """
    f = features(rgb, terms, objects)
    votes = _ballots(terms)
    keep = []
    small = []
    for i, (term, shape) in enumerate(zip(terms, f)):
        group = [f[j] for j, v in enumerate(votes) if j != i and votes[i] * v > 0]
        if (
            len(group) >= 3
            and shape["cw"]
            and max(similarity(shape, g) for g in group) < 0.19
        ):
            typical = {
                k: float(np.median([g[k] for g in group])) for k in ["h", "cw", "ch"]
            }
            repeated = sum(
                1 for g in group if sum(similarity(g, x) > 0.49 for x in group) >= 3
            )
            if (
                repeated >= 3
                and shape["cw"] < typical["cw"] * 0.6
                and shape["ch"] < typical["ch"] * 0.6
                and shape["h"] < typical["h"] * 0.72
            ):
                small.append(
                    dict(
                        box=term["box"],
                        text=term["text"],
                        reason="smaller than role peers",
                    )
                )
                continue
        keep.append(term)
    return keep, small
