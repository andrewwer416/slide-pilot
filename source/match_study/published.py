"""Reconstruct and grade the external raster exercises from local PDF copies.

Only run prepare with a local directory containing documents you are
entitled to use. The URLs in the source log are provenance, never commands
or download targets. Reading uses the question and optional subject list
in a separate process. No grade or cut key is needed to reconstruct a page.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from slide_core import render_pdf

from . import paired
from .check_files import checksum
from .trial import digest, inputs, member, store


def flatten(raw, spec):
    if digest(raw) != spec["source_sha256"]:
        raise ValueError("Source PDF has changed.")
    page = spec["page"]
    clip = spec["crop"]
    scale = spec["pixels"]
    if (
        type(page) is not int
        or page < 1
        or type(scale) is not int
        or not 200 <= scale <= 3000
    ):
        raise ValueError("Bad page or scale.")
    x, y, r, b = clip
    if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
        raise ValueError("Bad crop.")
    fixed = datetime.datetime(2000, 1, 1).timetuple()
    buf = io.BytesIO()
    with render_pdf(raw, page, scale, clip) as picture:
        picture.save(
            buf, "PDF", quality=93, subsampling=0, creationDate=fixed, modDate=fixed
        )
    payload = buf.getvalue()
    if digest(payload) != spec["export"]:
        raise ValueError(
            "Different page export. Check the pinned rendering environment."
        )
    return payload


def prepare(recipe, library, output):
    jobs, _ = inputs(recipe)
    ref = paired.load(member(recipe, "sources.json"))
    if [s["id"] for s in ref] != [j["id"] for j in jobs]:
        raise ValueError("Different questions and source list.")
    paths = {
        checksum(p): p
        for p in library.iterdir()
        if not p.is_symlink()
        and p.is_file()
        and p.suffix.casefold() == ".pdf"
        and p.stat().st_size <= 128 * 1024**2
    }
    absent = {s["source"] for s in ref if s["source_sha256"] not in paths}
    if absent:
        raise ValueError(
            f"{len(absent)} source files missing or changed. See sources.json."
        )
    output.mkdir(mode=0o700, parents=True)
    copies = [output / "decks", output / "pdf"]
    for folder in copies:
        folder.mkdir(mode=0o700)
    for job, s in zip(jobs, ref):
        if s["export"] != job["sha256"] or job.get("page", 1) != 1 or job["slide"] != 1:
            raise ValueError("Invalid exercise page.")
        data = flatten(paths[s["source_sha256"]].read_bytes(), s)
        for folder in copies:
            with member(folder, job["deck"]).open("xb") as f:
                f.write(data)
    (output / "jobs.json").write_bytes(member(recipe, "jobs.json").read_bytes())
    return len(jobs)


def score(recipe, grading, results):
    """Include every scheduled question. Keep a missing run in the denominator."""
    jobs, _ = inputs(recipe)
    refs = paired.load(member(recipe, "sources.json"))
    roster = paired.load(member(recipe, "names.json"))
    key = paired.load(grading)
    if set(key) != set(roster) or set(roster) != {j["id"] for j in jobs}:
        raise ValueError("Different question lists.")
    metrics = defaultdict(Counter)
    cases = []
    readers = set()
    for j in jobs:
        k = j["id"]
        record = paired.result_for(j, results, "given-names-only")
        if record:
            stamp = digest(
                json.dumps(roster[k], sort_keys=True, ensure_ascii=False).encode()
            )
            if not (
                record.get("trial") == "assisted"
                and record.get("ration") == "roster"
                and record["roster"] == stamp
                and record.get("digest") == j["sha256"]
                and record["runtime"]
            ):
                raise ValueError("Expected a matching list-only exercise.")
            readers.add(record["runtime"])
        totals, _ = paired.grade(j, key[k], record)
        for group in ("all", j["set"]):
            metrics[group].update(totals)
        cases.append(dict(id=k, counts=totals))
    if len(readers) > 1:
        raise ValueError("Readers changed during the exercise.")
    return dict(
        trial="Assisted. Supplied overview names and roles, every crop reply withheld. No model endpoint.",
        runtime=next(iter(readers), None),
        sources=refs,
        counts=dict(metrics),
        results={k: paired.ratios(v) for k, v in metrics.items()},
        cases=cases,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode, fields in [
        ("prepare", ("recipe", "library", "output")),
        ("grade", ("recipe", "key", "results", "output")),
    ]:
        cmd = modes.add_parser(mode)
        for field in fields:
            cmd.add_argument(field, type=Path)
    arg = cli.parse_args()
    cv2.setNumThreads(1)
    if arg.mode == "prepare":
        print(prepare(arg.recipe, arg.library, arg.output), "verified pages")
    else:
        result = score(arg.recipe, arg.key, arg.results)
        if arg.output.exists() or arg.output.is_symlink():
            raise FileExistsError("Choose a new file for results.")
        store(arg.output, result)
        print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
