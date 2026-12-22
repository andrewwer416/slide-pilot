"""Choose routes using witnesses at other apertures.

A measured terminal can support competing claims. Require a separate
branch observation before using one arm to support several contacts.
No subject name or reference graph participates in the decision.
"""

from collections import defaultdict
from math import dist

import numpy as np

from match_reader import geometry as g

from . import under


def directed(e, vertex):
    if e["i"] == vertex:
        return e["path"]
    return e["path"][::-1]


def share(a, b):
    # Paths meeting opposite sides of an object are distinct contacts.
    for i in (a["i"], a["j"]):
        if i not in (b["i"], b["j"]):
            continue
        p, q = directed(a, i), directed(b, i)
        if dist(p[0], q[0]) > 15:
            continue
        if (
            g.dot(g.ray(p, 25), g.ray(q, 25)) > 0.971
            and g.dot(g.ray(p, 50), g.ray(q, 50)) > 0.93
        ):
            return True
    return False


def grade(e):
    if e["method"] in ("dash", "dot"):
        return 0.4 + min(1.0, e["dots"] / 10) * 0.50 + e["rate"] * 0.25
    p = e.get("profile")
    if not p or p["rate"] < 0.50:
        return 0.0
    strong = min(1.0, max(0.0, p["evidence"] / 100.0))
    angle = 0.14 * bool(p["near"]) + 0.13 * bool(p.get("abrupt", 0) > 1)
    gap = max(e["spacing"]) - e["margin"]
    return round(
        0.45 * p["rate"]
        + 0.39 * strong
        + 0.21 * e["rate"]
        - angle
        - 0.012 * max(0, gap - 6),
        4,
    )


def cue(e):
    if e["method"] in ("dot", "dash"):
        return "rhythm"
    if e["field"].startswith("tone"):
        return "color"
    if "-wide" in e["field"]:
        return "aperture"
    if "-sealed" in e["field"]:
        return "interruption"
    return "contrast"


def supported(e, witnesses):
    channels = {cue(v) for v in witnesses}
    if cue(e) == "rhythm":
        return max(e["spacing"]) < 2.05 * e["pitch"] and e["rate"] > 0.49
    p = e.get("profile")
    if not p:
        return False
    levels = {v["level"] for v in witnesses if cue(v) == "contrast"}
    repeated = len(levels) >= 2 or len(channels) >= 2
    if p.get("rough", 0) > 0.165 and not repeated:
        return False
    if e.get("ends", 2) > 2 and (not levels or len(levels) < 2 and len(channels) < 2):
        return False
    if p["evidence"] < 25 and not repeated:
        return False
    if p["rate"] < 0.63:
        return False
    if p["rate"] < 0.79 and not repeated:
        return False
    if p.get("abrupt", 0) > 1 and not repeated:
        return False
    if p.get("near") and not repeated:
        return False
    if not repeated and (max(e["spacing"]) - e["margin"] > 15 or p["meters"] < 63):
        return False
    if (
        cue(e) == "aperture"
        and not repeated
        and (p.get("shifts") or p["meters"] < 100 or e.get("ends", 2) > 2)
    ):
        return False
    return True


def agrees(a, b):
    p = a["path"]
    q = directed(b, a["i"])
    return max(dist(p[k], q[k]) for k in (0, -1)) < 23


def choose(links):
    groups = defaultdict(list)
    for e in links:
        k = tuple(sorted((e["i"], e["j"])))
        groups[k].append(e)
    candidates = []
    for k, obs in groups.items():
        good = []
        values = sorted(((grade(e), i) for i, e in enumerate(obs)), reverse=True)
        for score, i in values:
            if score < 0.54:
                break
            e = obs[i]
            same = [v for v in obs if agrees(e, v) and grade(v) > 0.5]
            if not supported(e, same):
                continue
            cues = sorted({cue(v) for v in same})
            perception = 0.12 * min(4, len(cues) - 1) + 0.048 * min(5, len(same) - 1)
            strength = score + perception
            strong = [v for v in good if agrees(e, v)]
            if strong:
                continue
            good.append(
                dict(e, checks=cues, agreement=len(same), confidence=round(strength, 4))
            )
        if good:
            candidates.append(good)
    arms = [arm for group in candidates for arm in group if arm.get("ends", 2) > 2]
    if len(arms) > 216 or len(candidates) > 216:
        return []
    chosen = []
    for group in candidates:
        remaining = [e for e in group if not siblings(e, arms)]
        if remaining:
            chosen.append(
                max(
                    remaining,
                    key=lambda z: (z["confidence"], z["agreement"], len(z["path"])),
                )
            )
    return chosen


def conflict(a, b):
    if {a["i"], a["j"]} == {b["i"], b["j"]}:
        return True
    if not share(a, b):
        return False
    if a.get("ends", 2) > 2 and b.get("ends", 2) > 2:
        return False
    if (
        max(a.get("ends", 2), b.get("ends", 2)) > 2
        and min(a["agreement"], b["agreement"]) >= 2
    ):
        branch = a if a.get("ends", 2) > 2 else b
        if branch["agreement"] >= 3:
            return False
    return True


def consensus(group, adj):
    """A reading must prevail over *all* conflicting readings at both
    ends. A switch through a crossing can consume two distinct real
    terminals, so score compatible sets instead of comparing one by one.
    An unresolved near tie stays out of the answer.
    """
    from functools import lru_cache

    if len(group) == 1:
        return group
    if len(group) > 15:
        return []
    weights = [max(0.0, e["confidence"] - 0.50) for e in group]
    block = [(1 << i) | sum(1 << j for j in row) for i, row in enumerate(adj)]

    @lru_cache(None)
    def solve(mask):
        if not mask:
            return 0.0
        i = (mask & -mask).bit_length() - 1
        return max(weights[i] + solve(mask & ~block[i]), solve(mask & ~(1 << i)))

    full = (1 << len(group)) - 1
    best = solve(full)
    selected = []
    for i, e in enumerate(group):
        advantage = best - solve(full & ~(1 << i))
        if advantage > 0.065:
            selected.append(dict(e, margin_over_alternative=round(advantage, 3)))
    return selected


def covered(path, left, right):
    """Check if two arms together account for the claimed third line."""
    a = np.array(path, dtype=float)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    query = np.linspace(0, lengths[-1], 41)
    xy = np.stack([np.interp(query, lengths, v) for v in a.T], axis=1)

    def close(points):
        b = np.array(points, dtype=float)
        run = np.diff(b, axis=0)
        offset = xy[:, None, :] - b[None, :-1, :]
        ratio = np.sum(offset * run, axis=2) / np.maximum(np.sum(run * run, axis=1), 1)
        delta = offset - np.clip(ratio, 0.0, 1.0)[:, :, None] * run
        return np.min(np.sum(delta * delta, axis=2), axis=1) < 8**2

    return np.mean(close(left) | close(right)) >= 0.86


def siblings(e, options):
    """A faint stem on a T can vanish from a binary view. The bar then
    resembles a second link between the two children. Require a separate
    pair of contacts to claim that extra link."""
    if e.get("ends", 2) > 2:
        return False
    roots = []
    for k in (e["i"], e["j"]):
        sources = defaultdict(list)
        tip = directed(e, k)[0]
        for other in options:
            if other.get("ends", 2) < 3 or other["agreement"] < 2:
                continue
            if k not in (other["i"], other["j"]):
                continue
            parent = other["i"] if other["i"] != k else other["j"]
            if parent in (e["i"], e["j"]):
                continue
            if dist(tip, directed(other, k)[0]) < 15:
                sources[parent].append(directed(other, k))
        roots.append(sources)
    for parent in roots[0].keys() & roots[1].keys():
        for left in roots[0][parent]:
            for right in roots[1][parent]:
                if dist(left[-1], right[-1]) < 20 and covered(e["path"], left, right):
                    return True
    return False


def decide(observations):
    proposals = choose(observations)
    if len(proposals) > 216:
        return []
    contenders = [
        e for e in proposals if not under.cut_short(dict(e, ends=2), proposals)
    ]
    compatible = []
    graph = defaultdict(set)
    for i, a in enumerate(contenders):
        for j, b in enumerate(contenders[:i]):
            if conflict(a, b):
                graph[i].add(j)
                graph[j].add(i)
    pending = set(range(len(contenders)))
    while pending:
        chosen = set()
        stack = [min(pending)]
        while stack:
            i = stack.pop()
            if i in chosen:
                continue
            chosen.add(i)
            stack.extend(graph[i] - chosen)
        pending -= chosen
        indices = sorted(chosen)
        local = {k: n for n, k in enumerate(indices)}
        group = [contenders[i] for i in indices]
        edges = [[local[k] for k in graph[i]] for i in indices]
        compatible.extend(consensus(group, edges))
    return compatible
