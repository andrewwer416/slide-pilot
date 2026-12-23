"""A temporary graph of physically supported contacts on one slide.

Keep OCR / registration and tracing separate. The tracing operation receives
positions and pixels. It cannot choose a path based on names or world facts.
"""

import re

from match_reader import proof

from . import (
    assign,
    bank,
    checks,
    choice,
    choose,
    collective,
    decide,
    direct,
    inspect_turn,
    printmap,
    recover,
    router,
    short_marks,
    snap,
    staged,
    walk,
)


def relation(question):
    text = question.casefold()
    if not re.search(r"\bparents?\b", text):
        return "generic"
    if re.search(r"\b(?:partners?|spouses?)\b", text) and not re.search(
        r"\b(?:ignore|exclude|omit|skip|without)\b.{0,25}\b(?:partners?|spouses?)\b",
        text,
    ):
        return "family"
    return "lineage"


def anonymous(rgb, boxes, question, *, multiple=True):
    if not 2 <= len(boxes) <= 60:
        return []
    height, width = rgb.shape[:2]
    if not all(
        0 <= x_left < r <= width and 0 <= t < b <= height for x_left, t, r, b in boxes
    ):
        raise ValueError("Site outside the original drawing.")
    sites = sorted(enumerate(boxes), key=lambda z: tuple(z[1]))
    marks = [b for _, b in sites]
    detector = bank.collect if multiple else walk.select
    mode = relation(question)
    red = choose.positive_red(question)
    found = detector(rgb, marks, mode=mode, red=red)
    if multiple:
        found = decide.decide(found)
        # Check the original contacts before any withdrawal. Otherwise
        # an ambiguous arm could be recycled to justify a different link.
        found = found + recover.additional(rgb, marks, found, mode, red)
        found = [e for e in found if not inspect_turn.concerns(rgb, e, marks)]
    out = []
    for e in found:
        i, j = sites[e["i"]][0], sites[e["j"]][0]
        if i == j or len(e["path"]) < 2:
            continue
        if not all(0 <= x < width and 0 <= y < height for x, y in e["path"]):
            continue
        out.append(dict(e, i=i, j=j))
    return out if len(out) <= 180 else []


def subjects(rgb, names, question):
    reading = printmap.transcribe(rgb, True)
    objects = [
        dict(box=list(map(int, s.box)), kind=s.kind, fit=round(float(s.meter), 4))
        for s in snap.site_map(rgb, True)
    ]
    observation = dict(readings=reading, objects=objects)
    shapes = assign.structures(rgb, objects)
    sites, unread = staged.stage(rgb, observation, names, question, shapes)
    collective.place(rgb, sites, shapes)
    collective.boundaries(rgb, sites)
    collective.perimeter(rgb, sites)
    sites.sort(key=lambda item: tuple(item["box"]))
    return dict(sites=sites, unread=unread, size=list(rgb.shape[:2][::-1])), objects


def measure(rgb, spec, question, *, multiple):
    sites = spec["sites"]
    traces = anonymous(
        rgb, [s["box"] for s in sites] + spec["unread"], question, multiple=multiple
    )
    paths = [e for e in traces if max(e["i"], e["j"]) < len(sites)]
    return dict(spec=spec, traces=traces, paths=paths)


def witness(p, swap=False):
    """Return a receipt that can be inspected using the original pixels."""
    a, b = p["i"], p["j"]
    path = p["path"]
    if swap:
        a, b, path = b, a, path[::-1]
    endpoints = [path[0], path[-1]]
    kind = p["method"]
    name = {
        "line": "measured ridge",
        "axis": "short measured ridge",
        "dot": "repeated dots",
        "dash": "regular dashes",
        "broad": "filled arrow",
        "continuity": "crossing check",
    }.get(kind, "connected stroke")
    row = dict(
        a=a,
        b=b,
        reason="matched",
        stage=name,
        ends=endpoints,
        path=[path],
        support=[kind],
        intermittent=kind in ("dot", "dash", "shared marks"),
    )
    if kind == "shared marks":
        row.update(shared_parent=True)
    if p.get("agreement"):
        row["measurements"] = p["agreement"]
        row["channels"] = p.get("checks", [])
    if p.get("scales"):
        row["scales"] = p["scales"]
    if p.get("ends", 2) > 2:
        row.update(junction=True)
    if p.get("under"):
        row["bridges"] = [
            dict(
                box=[min(x, u) - 2, min(y, v) - 2, max(x, u) + 2, max(y, v) + 2],
                note="crossing gap",
            )
            for (x, y), (u, v) in p["under"]
        ]
    intervals = p.get("spacing")
    if intervals:
        if swap:
            intervals = intervals[::-1]
        row["measured_spacing"] = [round(float(d), 2) for d in intervals]
    return row


def resolve(old, current, backup, evidence):
    """Keep the earlier evidence unless the full roster and paths are supported."""
    decision, plan = choose.select(old, current, backup, evidence)
    if plan is None:
        return old
    return _result(old, decision, plan, evidence)


def _result(old, decision, plan, evidence):
    facts = plan["spec"]
    lines = []
    for item in facts["sites"]:
        source = item["source"]
        word = item["label"]
        info = dict(
            role="node" if item["role"] == "subject" else item["role"],
            box=item["box"],
            text=word,
            kind="visual",
            ref=word,
            caption_box=source["box"],
            read="located on slide",
            landmark=item["kind"],
        )
        if source.get("text"):
            info["overview"] = source["text"]
        if source.get("recheck"):
            info["recheck"] = source["recheck"]
            if "per_letter" in source:
                info["read"] = "separate letter"
                info["overview"] = source.get("text")
        lines.append(info)
    network = old["request"] == "network"
    rows = []
    for path in plan["paths"]:
        reverse = not network and lines[path["i"]]["role"] == "dest"
        if path["method"] == "supported":
            i, j = path["i"], path["j"]
            k = path["source_row"]
            if not network or not 0 <= k < len(old["rows"]):
                return old
            labels = [assign.clean(lines[s]["text"]) for s in (i, j)]
            if labels != [assign.clean(t) for t in old["pairs"][k]]:
                return old
            row = dict(old["rows"][k], a=i, b=j)
        else:
            row = witness(path, reverse)
        if not proof.walkable(row):
            return old
        rows.append(row)
    if not network:
        rows.sort(key=lambda r: (lines[r["a"]]["box"][1], lines[r["a"]]["box"][0]))
    pairs = [(lines[r["a"]]["text"], lines[r["b"]]["text"]) for r in rows]
    audit = dict(
        convention="independent physical map",
        earlier_state=old["state"],
        basis=decision,
        registered_before=len(old.get("lines", [])),
        rows_before=len(old.get("pairs", [])),
    )
    base = {
        k: v
        for k, v in old.items()
        if k
        in {
            "reader",
            "model",
            "question",
            "page",
            "digest",
            "source",
            "request",
            "events",
            "observations",
            "kind",
            "size",
            "elapsed",
            "slide",
            "selection",
        }
    }
    placed = {assign.clean(s["text"]) for s in lines}
    unresolved = [
        s
        for s in old.get("unplaced", [])
        if isinstance(s, str) and assign.clean(s) not in placed
    ]
    if unresolved:
        base["unplaced"] = unresolved
    # Preserve rejected contacts as a reason to inspect the drawing.
    # They carry no affirmative claim about the names or the link.
    if plan.get("withheld"):
        audit["opposed_rows"] = len(plan["withheld"])
        audit["inspect_sites"] = sorted(
            {
                int(v[k]) + 1
                for v in evidence
                if v["row"] in plan["withheld"]
                for k in ("i", "j")
            }
        )
    if (
        old.get("incomplete")
        or plan.get("incomplete")
        or unresolved
        or plan.get("withheld")
        or facts.get("unread")
    ):
        base["incomplete"] = True
    for q in facts["unread"]:
        base.setdefault("unread_sites", []).append(dict(box=q, role="unconfirmed mark"))
    return dict(
        base,
        state="network" if network else "matched",
        pairs=pairs,
        rows=rows,
        lines=lines,
        evidence="image",
        inspection=audit,
    )


def second_pass(result, rgb):
    if not choose.applicable(result):
        return result
    names = router.observed(result)
    if not names:
        return result
    candidates = assign.roster(names)
    if not 2 <= len(candidates) <= 48:
        return result
    if not all(
        isinstance(v, str) and 1 <= len(v) <= 144 and assign.clean(v)
        for _, v in candidates
    ):
        return result
    if result.get("request") == "network" and result.get("state") == "network":
        all_names = {assign.clean(v) for _, v in candidates}
        if (
            all_names <= router.labels(result)
            and len(result.get("pairs", []))
            >= len(candidates) * (len(candidates) - 1) // 2
            and not result.get("unplaced")
        ):
            return result
    question = result["question"]
    spec, objects = subjects(rgb, names, question)
    if not 2 <= len(spec["sites"]) <= 60:
        return result
    backup = measure(rgb, spec, question, multiple=False)
    current = backup
    details = []
    if "subjects" in names and not choose.repeated(question):
        updated, _ = choice.propose(rgb, spec, objects)
        current = measure(rgb, updated, question, multiple=True)
        if choose.accounts(result, current):
            if not choose.positive_red(question):
                extended = direct.verify(rgb, current, backup, relation(question))
                if extended is not current and choose.accounts(result, extended):
                    current = extended
            details = checks.inspect(rgb, result, current)
        if (
            not current["paths"]
            and not backup["paths"]
            and relation(question) == "lineage"
        ):
            shared = short_marks.branches(rgb, spec, result)
            if shared and choose.accounts(result, shared):
                return _result(result, "shared dotted branches", shared, [])
    final = resolve(result, current, backup, details)
    if final is result and details:
        # The original answer still supplies the evidence. Do not imply
        # that the second pass independently confirmed every one of its rows.
        pending = [d["row"] + 1 for d in details if not choose.reviewed(d)]
        if pending:
            return dict(final, review_contacts=pending)
    return final
