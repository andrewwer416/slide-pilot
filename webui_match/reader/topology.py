"""Select undirected links using physical observations at both ports."""

from math import dist

import numpy as np

RAW = {"outer", "pattern", "solid", "broken"}
MEASURED = {"bare", "white"}
AUX = {
    "smaller",
    "larger",
    "color",
    "bend",
    "direct",
    "standard",
    "sensitive",
    "strong",
    "ridges",
}


def votes(p):
    """Agreement of masks alone cannot rescue an implausible endpoint."""
    if p["k"] == "native":
        return 100.0
    if p["k"] == "interval":
        return 6.0
    if p["k"] == "axes":
        return 8.0 if p["c"] <= 32 and not p.get("double") else 0
    noisy = p["n"] > p["s"] + 1
    if p["d"] < 133 and p["f"] < 1:
        return 0
    if p["f"] < 1 and p["c"] > 30 and noisy:
        return 0
    primary = p["k"] in RAW
    if p["s"] > 1 and p["s"] + 1 < p["n"] and not primary:
        return 0
    if p.get("walk", 0):
        if p["amp"] < 42 or p["fg"] < 0.46:
            return 0
        if p["dev"] > 59 and not primary:
            return 0
        if p["high"] < 0.2 and (not primary or p["c"] > 18):
            return 0
    elif not primary:
        return 0
    if p["c"] > 43 and p["f"] != 2:
        return 0
    value = 2.4 if primary else 1.0 if p["k"] in MEASURED else 0.69
    if p["k"] == "broken":
        value += 0.5
    if p["k"] == "pattern":
        value += 0.5
    if p["k"] in ("color", "bend", "smaller", "larger"):
        value += 0.25
    if p["f"] == 2:
        value += 0.25
    if noisy:
        value *= 0.7
    if p["c"] > 31:
        value *= 0.68
    if p["m"] < 5:
        value *= 0.61
    return value


def qualify(opts):
    order = sorted([(votes(p), idx) for idx, p in enumerate(opts)], reverse=True)
    hits = {}
    for v, j in order:
        if v <= 0:
            continue
        hits.setdefault(opts[j]["k"], (v, j))
    if not hits:
        return
    best = opts[order[0][1]]
    score = sum(z[0] for z in hits.values())
    if "native" in hits:
        return 100, best, hits
    core = set(hits) & RAW
    # Agreement across rendered sizes and independent crops on both
    # the text and the physical terminals can support a noisy page.
    multiscale = {"smaller", "larger"} & hits.keys()
    peers = [
        v
        for v in opts
        if v["k"] != best["k"] and max(dist(v[k], best[k]) for k in ("aa", "bb")) < 29
    ]
    grounded = (
        best["c"] < 25
        and best["m"] >= 8
        and best.get("walk", 0) > 124
        and best.get("amp", 0) > 72
        and best.get("dev", 99) < 44
        and best.get("fg", 0) > 0.72
    )
    clean = (
        best.get("high", 0) > 0.82
        and best.get("walk", 0) > 355
        and best.get("amp", 0) > 74
        and best.get("dev", 99) < 42
        and best.get("fg", 0) > 0.8
        and best["m"] >= 9
    )
    if (
        "interval" in hits
        or "axes" in hits
        or len(core) >= 2
        or "broken" in hits
        and best["n"] == 2
        and best["f"] >= 1
        or best["f"] == 2
        and best["c"] < 24
        and best["n"] == 2
        and best.get("amp", 0) >= 75
        and (
            best.get("walk", 0) >= 218
            and best["k"] in ("bare", "smaller", "bend")
            or len(hits) >= 4
            and best["m"] >= 10
            and sum(o["t"] > 119 for o in opts) >= 2
        )
        or "broken" in hits
        and (grounded or "smaller" in hits)
        or clean
        and multiscale
        and len(hits) >= 2
        and peers
        and best["f"] >= 1
        and best["c"] < 36
        or clean
        and best["k"] == "bare"
        and best["f"] > 0
        and peers
        or grounded
        and clean
        and ("bare" in hits or ("white" in hits and len(hits) > 3))
        or core
        and len(hits) >= 2
        and score >= 3.1
        or {"bare", "white"} <= hits.keys()
        and best["f"] == 2
        and best["n"] == 2
        and best["d"] > 218
        or best["n"] == 2
        and best["d"] > 235
        and score >= 2.7
        and len(set(hits) & AUX) >= 2
    ):
        return score, best, hits


def shared_pixels(first, second):
    """Fraction of a short branch that merely repeats a stronger longer
    route. A fragment ending at an overlaid label can have several votes
    from the same underlying pixels."""
    a = first.get("track")
    b = second.get("track")
    if not a or not b:
        return False
    if first.get("walk", 0) > 0.92 * second.get("walk", 0):
        return False
    pieces = [
        np.linspace(p, q, max(2, round(dist(p, q) / 8))) for p, q in zip(a, a[1:])
    ]
    if not pieces:
        return False
    pts = np.concatenate(pieces)
    best = np.full(len(pts), 1e6)
    for p, q in zip(b, b[1:]):
        d = np.subtract(q, p)
        t = np.clip(np.sum((pts - p) * d, axis=1) / max(1, np.dot(d, d)), 0.0, 1.0)
        best = np.minimum(best, np.sum((pts - (p + t[:, None] * d)) ** 2, axis=1))
    return np.mean(best < 8**2) > 0.68


def choose(pairs):
    options = []
    for a, b, opts in pairs:
        proof = qualify(opts)
        if proof is not None:
            options.append((*proof, a, b))

    def order(row):
        score, v, hits, a, b = row
        strength = (
            9 * len(RAW & hits.keys())
            + score
            + 6 * v["f"]
            + min(v["d"] / 70, 15)
            - 0.57 * max(v["c"], 0)
        )
        if {"bare", "white"} <= hits.keys():
            strength += 4
        if v.get("knot"):
            strength += 6
        return -(strength + 20 * ("axes" in hits))

    options.sort(key=order)
    keep = {}
    for score, anchor, hits, a, b in options:
        conflict = False
        for (i, j), (_, pos, bundle) in keep.items():
            if anchor["k"] == "native" or pos["k"] == "native":
                continue
            if (
                min(dist(anchor[t], pos[u]) for t in ("aa", "bb") for u in ("aa", "bb"))
                > 29
            ):
                continue
            if anchor["s"] > 1 and pos["s"] > 1:
                continue
            if shared_pixels(anchor, pos):
                conflict = True
                break
            if (
                {a, b} & {i, j}
                and "broken" in hits
                and "broken" not in bundle
                and "solid" in bundle
            ):
                continue
            if (
                {a, b} & {i, j}
                and RAW & hits.keys() & bundle.keys()
                and "broken" not in hits
                and "broken" not in bundle
            ):
                continue
            if (
                {a, b} & {i, j}
                and RAW & hits.keys()
                and RAW & bundle.keys()
                and (
                    anchor["f"] == pos["f"] == 2
                    or anchor.get("knot")
                    or pos.get("knot")
                )
            ):
                continue
            conflict = True
            break
        if not conflict:
            keep[a, b] = (score, anchor, hits)
    return keep
