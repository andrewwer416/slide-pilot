"""Strict scoring independent of the reader, with a frozen denominator."""

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def norm(text):
    if text is None:
        return "-"
    if not isinstance(text, str):
        raise ValueError("Labels must be strings.")
    return "".join(unicodedata.normalize("NFC", text).casefold().split()) or "?"


def table(result, strict=True):
    observations = defaultdict(list)
    pairs = result.get("pairs", [])
    rows = result.get("rows", [])
    if rows and len(rows) != len(pairs):
        raise ValueError("Incomplete evidence rows.")
    for i, (a, b) in enumerate(pairs):
        name = norm(a)
        dest = norm(b)
        if rows and strict and rows[i]["reason"] not in ("matched", "unconnected"):
            if dest in ("-", "?"):
                dest = "?"
        observations[name].append(dest)
    return dict(observations)


def grade(key, result, strict=True):
    truth = {norm(a): norm(b) for a, b in key.items()}
    if len(truth) != len(key):
        raise ValueError("Non-unique normalized names")
    observed = table(result, strict)
    c = Counter(
        pages=1,
        positive=sum(b != "-" for b in truth.values()),
        negative=sum(b == "-" for b in truth.values()),
    )
    diff = []
    for a, b in truth.items():
        vals = observed.get(a, [])
        if vals == [b]:
            c["correct" if b != "-" else "gaps"] += 1
            continue
        diff.append([a, b, vals])
        c["absent"] += int(not vals)
        c["open"] += int("?" in vals)
        c["false_gap"] += int(b != "-" and "-" in vals)
        c["duplicate"] += int(len(vals) > 1)
        for t in vals:
            if t not in (b, "-", "?"):
                c["wrong"] += 1
                c["invented_link"] += int(b == "-")
    for a, vals in observed.items():
        if a not in truth:
            c["extra_items"] += 1
            c["wrong"] += sum(v not in ("-", "?") for v in vals)
            diff.append([a, None, vals])
    c["exact"] = int(not diff)
    c["bad_page"] = int(c["wrong"] > 0)
    return c, diff


def pictures(key, result):
    """Score an unordered physical correspondence using literal noun mentions."""
    terms = list(key) + [b for b in key.values() if b]

    def noun(s):
        hits = {
            w for w in terms if (w if w != "turbines" else "turbine") in s.casefold()
        }
        return next(iter(hits)) if len(hits) == 1 else "?"

    expected = Counter(tuple(sorted((a, b))) for a, b in key.items() if b)
    observed = Counter(
        tuple(sorted((noun(a), noun(b)))) for a, b in result.get("pairs", [])
    )
    diff = dict(
        missed=list((expected - observed).elements()),
        extra=list((observed - expected).elements()),
    )
    return Counter(
        pages=1,
        positive=sum(expected.values()),
        correct=sum((expected & observed).values()),
        wrong=sum((observed - expected).values()),
        exact=int(expected == observed),
    ), diff


def evaluate(jobs, keys, folder, strict=True):
    groups = defaultdict(Counter)
    differences = {}
    for case in jobs:
        name = case["id"]
        file = folder / (name + ".json")
        result = json.loads(file.read_bytes()) if file.exists() else {}
        if result and (
            result["question"] != case["question"] or result["deck"] != case["sha256"]
        ):
            raise ValueError("Answer bound to a different input " + name)
        if case["set"] == "field":
            score, diff = pictures(keys[name], result)
            groups["untitled photos"].update(score)
        elif case["set"] == "ordinary":
            score = Counter(
                pages=1,
                exact=int(result.get("state") == "ordinary"),
                wrong=len(result.get("pairs", [])),
            )
            diff = result.get("state")
            groups["ordinary"].update(score)
        else:
            score, diff = grade(keys[name], result, strict)
            groups["named"].update(score)
            groups[case["set"]].update(score)
            if case.get("format"):
                groups[case["format"]].update(score)
        if not score["exact"]:
            differences[name] = diff
    return dict(strict=strict, groups=dict(groups), misses=differences)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path)
    p.add_argument("key", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    jobs = json.loads(args.jobs.read_bytes())
    key = json.loads(args.key.read_bytes())
    print(json.dumps(evaluate(jobs, key, args.results), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
