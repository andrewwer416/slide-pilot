"""Grade two fixed readers against every scheduled job, including nonanswers.

This evaluator never opens slide files or connects to model servers. Each
record must be bound to the right source, original page, question, and reader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import network_score, score


def load(path):
    return json.loads(Path(path).read_bytes())


def result_for(job, folder, reader, batch=None):
    k = job["id"]
    if Path(k).name != k or not k:
        raise ValueError("Invalid question ID")
    f = folder / (k + ".json")
    if not f.is_file():
        return {}
    if f.is_symlink():
        raise ValueError("Use regular files for stored results")
    obj = load(f)
    if batch and obj.get("trial_id") != batch:
        raise ValueError("Mismatched trial for " + k)
    for name, value in [
        ("id", k),
        ("reader", reader),
        ("deck", job["sha256"]),
        ("slide", job["slide"]),
        ("question", job["question"]),
    ]:
        if obj.get(name) != value:
            raise ValueError("Mismatched " + name + " for " + k)
    return obj


def identity(folder, reader, manifest):
    path = folder / ".run.json"
    if not path.exists():
        return None, None
    spec = load(path)
    if spec.get("reader") != reader or spec.get("input") != manifest:
        raise ValueError("This model run used different inputs or a different reader.")
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(), spec


def grade(job, truth, r):
    if job["set"] == "field":
        counts, diff = score.pictures(truth, r)
    elif job["set"] == "ordinary":
        counts = Counter(
            pages=1,
            exact=int(r.get("state") == "ordinary" and not r.get("pairs")),
            wrong=len(r.get("pairs", [])),
        )
        diff = r.get("state")
    elif isinstance(truth.get("links"), list) and isinstance(truth.get("nodes"), list):
        counts, diff = network_score.grade(truth, r)
    else:
        counts, diff = score.grade(truth, r)
    counts["missing_file"] = int(not r)
    counts["incorrect_links"] = counts["wrong"]
    counts["unsafe_pages"] = int(bool(counts["wrong"]))
    counts["exact"] = int(bool(r) and counts["exact"] and not counts["wrong"])
    return counts, diff


def ratios(c):
    pages = c["pages"]
    return dict(
        pages=pages,
        complete=c["exact"],
        incorrect_links=c["incorrect_links"],
        complete_pct=round(100 * c["exact"] / pages, 2) if pages else None,
        unsafe_pages=c["unsafe_pages"],
        missing_files=c["missing_file"],
        connections=c["positive"],
        correct=c["correct"],
        connected_pct=round(100 * c["correct"] / c["positive"], 2)
        if c["positive"]
        else None,
        unmatched=c["negative"],
        verified_unmatched=c["gaps"],
        clears_sample_target=bool(
            pages
            and 100 * c["exact"] >= 95 * pages
            and 100 * c["correct"] >= 95 * c["positive"]
            and not c["incorrect_links"]
            and not c["missing_file"]
        ),
    )


def evaluate(jobs, key, inkling, muse, manifest=None):
    if not jobs or len(set(j["id"] for j in jobs)) != len(jobs):
        raise ValueError("A nonempty, unique question list is required.")
    rows = defaultdict(Counter)
    variants = defaultdict(lambda: defaultdict(Counter))
    runs = {}
    for name, folder in [("inkling", inkling), ("muse", muse)]:
        runs[name] = identity(folder, name, manifest) if manifest else (None, None)
    specs = [v for _, v in runs.values() if v is not None]
    modes = {v.get("mode", "live") for v in specs}
    if len(modes) > 1 or modes - {"live", "playback"}:
        raise ValueError("Score live runs and recorded playback separately.")
    if len(specs) == 2 and any(
        specs[0][k] != specs[1][k] for k in ("method", "rendered")
    ):
        raise ValueError(
            "Use the same reader software and rendering mode for both runs."
        )
    if manifest:
        for name, folder in [("inkling", inkling), ("muse", muse)]:
            if not runs[name][0] and folder.exists() and any(folder.glob("*.json")):
                raise ValueError("Run manifest missing for " + name)
    joint = Counter()
    misses = {}
    for job in jobs:
        k = job["id"]
        truth = key[k]
        both = []
        for reader, folder in [("inkling", inkling), ("muse", muse)]:
            r = result_for(job, folder, reader, runs[reader][0])
            counts, diff = grade(job, truth, r)
            rows[reader].update(counts)
            if job.get("format"):
                variants[job["format"]][reader].update(counts)
            if not counts["exact"]:
                misses.setdefault(k, {})[reader] = diff
            both.append(counts)
        joint.update(
            pages=1,
            exact=int(all(item["exact"] for item in both)),
            unsafe=int(any(item["wrong"] for item in both)),
            missing=int(any(item["missing_file"] for item in both)),
        )
    metrics = {name: ratios(counts) for name, counts in rows.items()}
    formats = {
        label: {name: ratios(c) for name, c in values.items()}
        for label, values in variants.items()
    }
    return dict(
        mode=next(iter(modes)) if modes else "unverified",
        readers=metrics,
        questions=len(jobs),
        both_complete=joint["exact"],
        formats=formats,
        either_unsafe=joint["unsafe"],
        any_missing=joint["missing"],
        both_complete_pct=round(100 * joint["exact"] / len(jobs), 2),
        clears_paired_sample_target=bool(
            all(m["clears_sample_target"] for m in metrics.values())
            and all(
                m["clears_sample_target"]
                for group in formats.values()
                for m in group.values()
            )
            and 100 * joint["exact"] >= 95 * len(jobs)
        ),
        misses=misses,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs", "key", "inkling", "muse"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    raw = args.jobs.read_bytes()
    summary = evaluate(
        json.loads(raw),
        load(args.key),
        args.inkling,
        args.muse,
        hashlib.sha256(raw).hexdigest(),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["clears_paired_sample_target"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
