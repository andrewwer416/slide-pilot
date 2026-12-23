"""A physical map is useful only if the request and roster still match.

Qualify claims against the earlier observation. A path missing from one
view is an unknown. If it has strong independent pixel support and uses
two distinct contacts, preserve the earlier trace and original proof.
"""

import re
from collections import Counter

from match_reader import landing, tinted_paths

from . import assign, router


def reviewed(profile):
    measured = profile.get("profile")
    if not measured or profile["width"] < 53:
        return False
    a, b = profile["terminals"]
    for corner in (a, b):
        gap = corner["gap"]
        if gap is None or gap > 19 or corner["used"] < 17:
            return False
        if corner["other"] is not None and corner["other"] < gap + 8:
            return False
    # A regular series of short, evenly spaced gaps can be a dashed stroke.
    rate = measured["rate"]
    if rate < 0.77:
        gaps = measured["interruptions"]
        spans = [b - a for a, b in gaps]
        periods = [v[0] - u[0] for u, v in zip(gaps, gaps[1:])]
        if (
            rate < 0.54
            or len(periods) < 4
            or measured["evidence"] < 40
            or max(periods) > 1.30 * min(periods)
            or max(spans) > min(spans) + 5
        ):
            return False
    if measured["evidence"] < 29:
        return False
    if measured["width"] < 2 or measured["deviation"] > 2.35:
        return False
    if profile["views"] < 2 or profile["under"] > 4:
        return False
    return True


def keys(sites, paths):
    return Counter(
        tuple(sorted(assign.clean(sites[p[k]]["label"]) for k in ("i", "j")))
        for p in paths
    )


def accounts(result, plan):
    spec = plan["spec"]
    sites = spec["sites"]
    paths = plan["paths"]
    inventory = router.observed(result)
    if not inventory or not paths:
        return False
    asked = Counter(assign.clean(v) for role, v in assign.roster(inventory))
    if max(asked.values(), default=0) != 1 or sum(asked.values()) < 3:
        return False
    present = Counter(assign.clean(s["label"]) for s in sites)
    if present != asked or len(plan.get("traces", paths)) != len(paths):
        return False
    if any(assign.clean(s["label"]) == "" for s in sites):
        return False
    if max(keys(sites, paths).values()) > 1:
        return False
    contacts = Counter(p[k] for p in paths for k in ("i", "j"))
    if len(contacts) < len(sites) - 1:
        return False
    # Require independent measurements over a substantial part of the
    # page. Weak marks or a single apparent line cannot set the rules.
    if sum(e.get("agreement", 0) > 1 for e in paths) < max(2, 0.66 * len(paths)):
        return False
    if sum(s["kind"] != "word" for s in sites) < 0.4 * len(sites):
        return False
    return True


def existing(result):
    return Counter(
        tuple(sorted([assign.clean(a), assign.clean(b)]))
        for a, b in result.get("pairs", [])
        if a and b and b not in ("-", "?")
    )


def positive_red(question):
    """An exclusion or a second color cannot enable positive-red geometry."""
    parts = re.split(r"[.!?;]", question)
    return {color for part in parts if (color := tinted_paths.named_color(part))} == {
        "red"
    } and not re.search(
        r"\b(?:excluding|ignore|skip|without|except|exclude|omit|no|not)\b[^.!?;]{0,25}\bred\b",
        question,
        re.I,
    )


def applicable(old):
    if not router.scope(old) or landing.explicit(old["question"]):
        return False
    # Basic geometry cannot certify requested direction, line style,
    # explicit exemptions or color-dependent subsets.
    text = old["question"]
    # Including dashed strokes in a request for all connections is
    # inclusive. A request to isolate them is a constraint.
    if not re.search(
        r"\b(?:only|never|not|without|don['’]t)\s+(?:include|including)\b",
        text,
        re.I,
    ):
        text = re.sub(
            r"\b(?:include|including) (?:the |both |all )?(?:(?:solid|dotted|dashed) and )?"
            r"(?:solid|dashed|dotted) (?:line|arrow|connection|stroke|path|link|connector)s?\b(?! only)",
            " ",
            text,
            flags=re.I,
        )
    if positive_red(text):
        text = re.sub(r"\bred (arrows?)\b", r"\1", text, flags=re.I)
    return not re.search(
        r"\b(?:only (?:count |include )?arrows?|arrows? only|arrowheads?|direction(?:s|al)?|"
        r"(?:point|go)(?:ing|s)? (?:into|towards?|to)|from .{1,22} (?:to|towards?) (?:the )?"
        r"(?:left|right|bottom|top)|outgoing|incoming|predecessors?|successors?|"
        r"upstream|downstream|except for|"
        r"(?:solid|dotted|dashed|broken|dotted[- ]line|thin|thick|colored|coloured|"
        r"red|orange|yellow|green|cyan|blue|purple|pink|magenta|black|grey|gray|white) "
        r"(?:edges?|links?|lines?|connections?|strokes?|arrows?|paths?|connectors?)|"
        r"(?:only|ignore|exclude|excluding|except|without|skip) (?:the )?(?:red|blue|green|dashed|dotted|solid|curved))\b",
        text,
        re.I,
    )


def repeated(question):
    return bool(
        re.search(
            r"\b(repeat|repeated|each drawn path|both ways|each occurrence|each copy|return paths?)\b",
            question,
            re.I,
        )
    )


def assignments(old, plan):
    if router.reason(old, plan) != "new":
        return False
    sites = plan["spec"]["sites"]
    ordered = Counter((s["role"], assign.clean(s["label"])) for s in sites)
    asked = Counter(
        (role, assign.clean(name)) for role, name in assign.roster(router.observed(old))
    )
    if ordered != asked or max(ordered.values(), default=0) != 1:
        return False
    predicted = Counter()
    for path in plan["paths"]:
        a, b = sites[path["i"]], sites[path["j"]]
        if a["role"] == "dest":
            a, b = b, a
        if (a["role"], b["role"]) != ("item", "dest"):
            return False
        predicted[assign.clean(a["label"]), assign.clean(b["label"])] += 1
    # A measured rejection or visible open end cannot be turned into
    # a connection. On an incomplete reading an empty candidate list
    # without a measured gap can still be verified by a separate trace.
    if any(
        r.get("rejection") or r.get("gap") or r.get("open_trace")
        for r in old.get("rows", [])
    ):
        return False
    required = Counter()
    for a, b in old.get("pairs", []):
        if not a or b == "-" and old.get("state") != "partial":
            return False
        if b and b not in ("-", "?"):
            required[assign.clean(a), assign.clean(b)] += 1
    return not (required - predicted) and bool(predicted - required)


def strong(e):
    # Single-view candidates still need a strong paint profile or a
    # repeated dash pattern. A strong neighboring path is insufficient.
    if e.get("agreement", 0) >= 2:
        return True
    if e["method"] in ("dot", "dash"):
        return e.get("dots", 0) >= 5 and e["rate"] > 0.57
    p = e.get("profile", {})
    return (
        p.get("rate", 0) > 0.81
        and p.get("evidence", 0) > 48
        and not p.get("near")
        and not p.get("abrupt")
        and (
            not e.get("under")
            or p["rate"] > 0.87
            and p["evidence"] > 65
            and p["rough"] < 0.065
        )
    )


def redundant(m):
    """Both contact points are reused, or measurable ink is missing."""
    p = m.get("profile")
    if not p:
        return False
    if p["evidence"] < 18:
        return True
    a, b = m["terminals"]
    if max(a["used"], b["used"]) < 20:
        return True
    if min(a["used"], b["used"]) < 5 and m["views"] <= 1:
        return True
    if a["gap"] is None and b["gap"] is None:
        return True
    if max(a["gap"] or 0, b["gap"] or 0) > 23 or None in (a["gap"], b["gap"]):
        return min(a["used"], b["used"]) < 18 or p["rate"] < 0.58 or p["evidence"] < 27
    return False


def inserts_stop(known, candidate):
    """Avoid turning a label over a direct connection into a new stop.

    The ink on both sides of a note can look like two strong contacts.
    Keep the earlier direct trace for review when the only new evidence
    for this isolated label is the two halves of the disputed edge.
    A third arm or an existing contact gives independent evidence.
    """
    lost = known - candidate
    if not lost:
        return False
    previous = {name for pair in known for name in pair}
    adjacent = {}
    for a, b in candidate:
        if a not in previous:
            adjacent.setdefault(a, set()).add(b)
        if b not in previous:
            adjacent.setdefault(b, set()).add(a)
    return any(
        len(neighbors) == 2 and tuple(sorted(neighbors)) in lost
        for neighbors in adjacent.values()
    )


def select(old, current, backup, checks):
    if not applicable(old):
        return "excluded", None
    if old.get("request") != "network":
        return ("simple", backup) if assignments(old, backup) else ("original", None)
    known = existing(old)
    if re.search(
        r"\b(?:each (?:pair|connection|link|edge) (?:just )?once|no duplicates|unique pairs?)\b",
        old["question"],
        re.I,
    ):
        known = Counter(set(known))
    fallback = router.reason(old, backup)
    if not repeated(old["question"]) and accounts(old, current):
        sites = current["spec"]["sites"]
        paths = [
            e for e in current["paths"] if strong(e) or not (keys(sites, [e]) - known)
        ]
        discarded = []
        for measure in checks:
            if reviewed(measure):
                paths.append(
                    dict(
                        i=measure["i"],
                        j=measure["j"],
                        path=measure["display"],
                        method="supported",
                        source_row=measure["row"],
                    )
                )
            elif redundant(measure):
                discarded.append(measure)
        candidate = keys(sites, paths)
        omitted = known - candidate
        withheld = keys(sites, discarded)
        if candidate and (candidate - known or omitted) and not (omitted - withheld):
            if omitted:
                # A subset of an earlier map provides no new endpoint
                # evidence. Keep the disputed rows available for inspection.
                if (
                    not (candidate - known)
                    or inserts_stop(known, candidate)
                    or len(paths) < 4
                    or len(candidate) < 0.80 * len(known)
                    or (
                        len(omitted) > max(2, len(known) * 0.35)
                        and not all(
                            e.get("agreement", 0) >= 3 for e in current["paths"]
                        )
                    )
                ):
                    return "conflict", None
            if omitted or len(candidate) > len(known):
                return (
                    "combined"
                    if any(e["method"] == "supported" for e in paths)
                    else "confirmed"
                ), dict(current, paths=paths, withheld=[m["row"] for m in discarded])
    if fallback == "new":
        secondary = keys(backup["spec"]["sites"], backup["paths"])
        if known - secondary:
            return "conflict", None
        if secondary - known:
            return "simple", backup
    return "original", None
