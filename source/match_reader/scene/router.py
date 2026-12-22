"""Use a second, physically independent pass where the primary reading
does not account for all the subjects on a flattened page."""

import re
from collections import Counter

from match_reader import tinted_paths

from .assign import clean, roster
from .walk import interrupted


def observed(result):
    raw = result.get("observations")
    if not raw:
        return
    if result["request"] == "network":
        return {"subjects": raw}
    if result["request"] == "assignments" and len(raw) == 2:
        return dict(items=raw[0], destinations=raw[1])


def labels(old):
    return {clean(t["text"]) for t in old.get("lines", ()) if t.get("text")}


def scope(old):
    network = old["request"] == "network"
    if old["request"] not in ("network", "assignments"):
        return False
    if old.get("kind") in ("table", "chart", "other"):
        return False
    if old.get("evidence") in ("vector", "mixed", "overview"):
        return False
    if tinted_paths.named_color(old["question"]):
        return False
    if (
        not network
        and old["state"] not in ("unresolved", "partial")
        and not old.get("unplaced")
    ):
        return False
    if network and old.get("picture_map"):
        return False
    return True


def reason(old, news):
    if not scope(old):
        return "scope"
    given = observed(old)
    if not given:
        return "inventory"
    requested = Counter(clean(name) for role, name in roster(given))
    if not 2 <= sum(requested.values()) <= 48 or not all(requested):
        return "inventory"
    sites = news["spec"]["sites"]
    if not news["paths"] or not sites:
        return "empty"
    present = Counter(clean(e["label"]) for e in sites)
    explicit = bool(
        re.search(
            r"\b(repeat|repeated|both ways|each drawn path|each occurrence|each copy|return paths?)\b",
            old["question"],
            re.I,
        )
    )
    if present != requested and not (
        explicit and "subjects" in given and set(present) == set(requested)
    ):
        return "unplaced"
    if len(news.get("traces", news["paths"])) != len(news["paths"]):
        return "unread endpoints"
    contacts = Counter()
    pairs = Counter()
    for p in news["paths"]:
        a, b = p["i"], p["j"]
        contacts.update((a, b))
        x_left = clean(sites[a]["label"])
        r = clean(sites[b]["label"])
        if x_left == r:
            return "alias"
        if "subjects" not in given:
            if sites[a]["role"] == sites[b]["role"]:
                return "wrong side"
        pairs[tuple(sorted((x_left, r)))] += 1
    network = "subjects" in given
    if network and not explicit and max(pairs.values()) == 1:
        # One isolated subject need not be an error. A connected
        # object on either side of a witnessed crossing can appear to
        # own the other line when read from a single contrast level.
        if len(contacts) >= len(sites) - 1 and interrupted(news["paths"]):
            return "new"
        if (
            len(contacts) >= len(sites) - 1
            and len(pairs) >= 3
            and all(p["method"] == "dot" for p in news["paths"])
            and sum(pairs.values()) > len(old.get("pairs", ()))
        ):
            return "new"
    if network and len(contacts) < len(sites):
        return "unconnected"
    if "subjects" not in given and any(
        contacts[i] != 1 for i, e in enumerate(sites) if e["role"] == "item"
    ):
        return "unconnected"
    if max(pairs.values()) > 1 and not explicit:
        return "duplicate"
    oldlinks = Counter(
        tuple(sorted([clean(a), clean(b)]))
        for a, b in old.get("pairs", [])
        if a and b and b not in ("-", "?")
    )
    if sum(pairs.values()) <= sum(oldlinks.values()):
        return "no increase"
    if oldlinks - pairs and ("subjects" not in given or set(requested) <= labels(old)):
        return "disagree"
    return "new"
