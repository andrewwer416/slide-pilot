"""Compare complete routes between the same two grounded labels."""

from collections import defaultdict

from .anchors import hypotheses
from .ports import port_links


def usable_native(path):
    if not path.get("native"):
        return True
    visible = path.get("contribution")
    return (
        visible is not None
        and visible >= 0.54
        and (path["occlusion"] <= 32 or bool(path.get("bridges")))
        and not path["blocked"]
        and (path.get("stroke", 0) >= 0.38 or path.get("intermittent", False))
    )


def options(resources, lines, spots=()):
    # In a reversed or incomplete inventory the same line might include
    # two different destinations. Never resolve this by taking the first.
    choices = defaultdict(lambda: defaultdict(list))
    ports = port_links(resources, lines, spots) if len(spots) > 6 else []
    occupied = {(stage, h["index"]) for stage, h in ports}
    for key, h in ports:
        choices[h["a"]][h["b"]].append((key, h))
    for key, measure in resources.items():
        for h in hypotheses(measure, lines):
            if h["multiple"] or (key, h["index"]) in occupied:
                continue
            path = measure["paths"][h["index"]]
            if not usable_native(path):
                continue
            choices[h["a"]][h["b"]].append((key, h))
    return choices


def _strength(v, p):
    a, b = v["start"], v["end"]
    d = max(a["cost"], b["cost"])
    q = min(a["margin"], b["margin"])
    busy = max(0, len(p["ends"]) - 1 - v["fanout"])
    return (
        1
        + 0.48 * (p.get("stroke", 1) - 1)
        - 0.55 * max(0, d) / max(1, p["length"])
        - 0.006 * max(d, 0)
        - max(0, 7 - q) * 0.019
        - min(0.4, busy * 0.063)
        + 0.04 * bool(p["dots"])
        + 0.1 * bool(p.get("hue") is not None)
        + 0.43 * bool(v.get("ports"))
    )


def rank(data, resources):
    result = []
    for b, votes in data.items():
        strengths = {}
        for k, v in votes:
            path = resources[k]["paths"][v["index"]]
            s = _strength(v, path) + 8 * bool(path.get("verified"))
            if k not in strengths or strengths[k][0] < s:
                strengths[k] = (s, v)
        values = list(strengths.values())
        best = max(strengths, key=lambda k: strengths[k][0])
        s, v = strengths[best]
        # A PDF primitive must change the actual rendered page. Raster
        # evidence, including color isolation, is counted once per operation.
        native = resources[best]["paths"][v["index"]].get("native", False)
        result.append(
            dict(
                b=b,
                views=sorted(strengths),
                score=round(sum(x for x, y in values) + 5 * native, 3),
                stage=best,
                choice=v,
                witnesses=[
                    (k, strengths[k][1])
                    for k in sorted(strengths, key=lambda name: -strengths[name][0])
                    if k != best
                ],
                native=native,
                verified=bool(resources[best]["paths"][v["index"]].get("verified")),
            )
        )
    return sorted(result, key=lambda r: -r["score"])


def choose(rows):
    if not rows:
        return None, "unconnected"
    top = rows[0]
    if len(top["views"]) < 2 and not top["native"] and not top.get("verified"):
        return None, "single"
    if len(rows) > 1 and top["score"] - rows[1]["score"] < 0.36:
        return None, "conflict"
    return top, "matched"


def decide(resources, lines, spots=()):
    evidence = options(resources, lines, spots)
    rows = []
    for j, label_entry in enumerate(lines):
        if label_entry["role"] != "item":
            continue
        options_here = rank(evidence[j], resources)
        selected, reason = choose(options_here)
        rows.append(
            dict(
                a=j,
                b=selected["b"] if selected else None,
                reason=reason,
                alternatives=options_here,
            )
        )
    return rows


def format_pairs(lines, rows):
    return [
        (
            lines[v["a"]]["text"],
            lines[v["b"]]["text"]
            if v["b"] is not None
            else ("-" if v["reason"] == "unconnected" else "?"),
        )
        for v in rows
    ]
