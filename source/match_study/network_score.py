"""Strict undirected matching, including extra and repeated assertions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .score import norm


def edge(a, b):
    return tuple(sorted((norm(a), norm(b))))


def expected(key):
    names = [n["label"] for n in key["nodes"]]
    return Counter(edge(names[i], names[j]) for i, j in key["links"])


def grade(key, result):
    gold = expected(key)
    guesses = Counter(
        edge(a, b) for a, b in result.get("pairs", []) if b not in ("?", None, "-")
    )
    missing = gold - guesses
    extra = guesses - gold
    issued = result.get("state") in ("network", "partial", "no_links")
    # Empty output without an actual completed inspection is a failure,
    # including on the negative controls.
    exact = issued and not missing and not extra
    return Counter(
        pages=1,
        positive=gold.total(),
        correct=(gold & guesses).total(),
        exact=int(exact),
        wrong=extra.total(),
        bad_page=bool(extra),
        unanswered=int(not issued),
        controls=int(not gold),
        clean=int(not gold and exact),
    ), dict(missing=list(missing.elements()), extra=list(extra.elements()))


def evaluate(jobs, key, folder):
    groups = defaultdict(Counter)
    diff = {}
    for c in jobs:
        k = c["id"]
        path = folder / (k + ".json")
        obj = json.loads(path.read_bytes()) if path.exists() else {}
        if obj and (
            obj["deck"] != c["sha256"]
            or obj["question"] != c["question"]
            or obj["slide"] != c["slide"]
        ):
            raise ValueError("Different source for " + k)
        score, difference = grade(key[k], obj)
        for g in (
            c["set"],
            "all",
            "linked" if key[k]["links"] else "controls",
            obj.get("evidence", "unknown"),
        ):
            groups[g].update(score)
        if not score["exact"]:
            diff[k] = difference
    return dict(groups=groups, misses=diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path)
    p.add_argument("key", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            evaluate(
                json.loads(a.jobs.read_bytes()),
                json.loads(a.key.read_bytes()),
                a.results,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
