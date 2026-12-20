"""Measure offline evidence retrieval on a dedicated synthetic PowerPoint library.

Only raw questions reach search or the optionally configured test Pipe.
Unsupported questions remain separate because ranking cannot verify abstention.
"""

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from package_model import read_library
from slide_core import parse_question, rank_slides

FIXTURES = Path(__file__).resolve().parent / "tests" / "ordinary"


def prepare(root):
    """Use an isolated output directory. Only the two editable decks enter the index."""
    import contextlib
    import sys

    import documents
    from package_model import export

    root.mkdir(parents=True, exist_ok=False)
    previous = documents.DATA
    try:
        documents.DATA = root.resolve() / "cache"
        with contextlib.redirect_stdout(sys.stderr):
            documents.build(FIXTURES / "decks", lexical=True)
            export(
                documents.DATA,
                root / "slide_pilot_general",
                "Ordinary PowerPoint trials",
                "slide_pilot_general",
            )
    finally:
        documents.DATA = previous
    return root / "slide_pilot_general_data.json"


def expected(case):
    decks = case["expected_deck"]
    slides = case["expected_slides"]
    if not decks and not slides:
        return set()
    files = decks.split("|")
    numbers = [int(n) for n in slides.split("|")]
    if len(files) == 1:
        files *= len(numbers)
    if len(files) != len(numbers):
        raise ValueError("Unmatched files and slides.")
    return set(zip(files, numbers))


def live_metrics(question, wanted, send, include_replies=False):
    """Record citations and decisions. A correct source alone cannot certify the answer."""
    from reader_benchmark import tool_counts

    start = time.monotonic()
    response = send(question)
    seconds = round(time.monotonic() - start, 2)
    text = response.partition("<details>")[0]
    sources = {
        (name, int(page))
        for name, page in re.findall(
            r"(?:\[S\d+\] |`)([^`\n]+?\.(?:pdf|pptx))`? · slide (\d+)\b", text, re.I
        )
    }
    return dict(
        **({"reply": text.strip()} if include_replies else {}),
        seconds=seconds,
        tools=dict(tool_counts(response)),
        sources=sorted(sources),
        correct_source_set=(sources == wanted) if wanted else None,
        explicit_abstention=bool(
            re.search(
                r"(?im)^(?:\*\*)?(?:UNSUPPORTED|No matching slides|No answer)\b", text
            )
        ),
    )


def send_chat(question):
    import models

    result = models.post(
        "CHAT",
        "/chat/completions",
        messages=[dict(role="user", content=question)],
        stream=False,
    )
    try:
        answer = result["choices"][0]["message"]["content"]
        if isinstance(answer, str) and answer.strip():
            return answer
    except (KeyError, IndexError, TypeError):
        pass
    raise ValueError(
        "A live test needs a text reply from an installed synthetic test Pipe."
    )


def evaluate(
    library,
    probes=FIXTURES / "probes.csv",
    send=None,
    repeats=1,
    embed=None,
    distractors=(),
    include_replies=False,
):
    rows = read_library(library)["slides"]
    keys = {(r["deck"], r["slide"]) for r in rows}
    required = {("Operations.pptx", i) for i in [1, 2, 3, 4, 5, 6, 7, 9]} | {
        ("Archive.pptx", i) for i in [1, 2, 3]
    }
    if keys != required or len(rows) != len(required):
        raise ValueError(
            "Use the isolated Operations and Archive fixture, with hidden page excluded."
        )
    if any("amber skylark" in r["text"].casefold() for r in rows):
        raise ValueError("Hidden slide text reached the index.")
    seen = set(keys)
    for path in distractors:
        extra = read_library(path)["slides"]
        for row in extra:
            key = row["deck"], row["slide"]
            if key in seen or key[0] not in {
                "Assembly.pdf",
                "Field.pptx",
                "Pixels1000.pdf",
                "Pixels1600.pdf",
                "routing.pptx",
                "flows.pptx",
            }:
                raise ValueError(
                    "Use each bundled synthetic distractor deck only once."
                )
            seen.add(key)
        rows.extend(extra)
    if embed:
        vectors = [embed(r["text"], "passage") for r in rows]
        rows = [dict(r, vectors=[i]) for i, r in enumerate(rows)]
        for row in rows:
            row.pop("image_vector", None)
    results = []
    counts = Counter()
    categories = defaultdict(Counter)
    runs = Counter()
    with probes.open(encoding="utf8", newline="") as f:
        for i, case in enumerate(csv.DictReader(f), 1):
            wanted = expected(case)
            if not wanted <= keys:
                raise ValueError("Unknown fixture source.")
            q = case["question"]
            if any(parse_question(q, rows, False)):
                raise ValueError(f"Probe {i} is not an unscoped natural question.")
            ranked = (
                rank_slides(rows, q, embed(q, "query"), vectors.__getitem__)
                if embed
                else rank_slides(rows, q)
            )
            all_keys = [(r["deck"], r["slide"]) for r in ranked]
            rank = (
                max((1 + all_keys.index(k) for k in wanted), default=None)
                if wanted <= set(all_keys)
                else None
            )
            result = dict(
                probe=i,
                category=case["category"],
                required=len(wanted),
                last_rank=rank,
                shortlist=all_keys[:5],
            )
            result["first_rank"] = next(
                (pos for pos, key in enumerate(all_keys, 1) if key in wanted), None
            )
            if embed and wanted:
                ranks = [
                    r["scores"]["text_rank"]
                    for r in ranked
                    if (r["deck"], r["slide"]) in wanted
                ]
                result["vector_ranks"] = sorted(ranks)
                counts["vectors_single_first"] += int(len(wanted) == 1 and ranks == [1])
                counts["vectors_all_in_3"] += int(max(ranks) <= 3)
                counts["vectors_all_in_5"] += int(max(ranks) <= 5)
            if send:
                attempts = [
                    live_metrics(q, wanted, send, include_replies)
                    for _ in range(repeats)
                ]
                result["reader"] = attempts
                for attempt in attempts:
                    runs["requests"] += 1
                    runs["with_all_and_only_required_sources"] += int(
                        bool(attempt["correct_source_set"])
                    )
                    runs["unsupported_explicit_abstentions"] += int(
                        not wanted and attempt["explicit_abstention"]
                    )
                    runs.update(attempt["tools"])
            results.append(result)
            family = categories[case["category"]]
            family["questions"] += 1
            if not wanted:
                counts["unsupported"] += 1
                counts["unsupported_with_candidates"] += int(bool(all_keys))
                continue
            counts["answerable"] += 1
            counts["single"] += int(len(wanted) == 1)
            counts["any_in_1"] += int(result["first_rank"] == 1)
            family["any_in_1"] += int(result["first_rank"] == 1)
            family["all_in_3"] += int(rank is not None and rank <= 3)
            for size in (1, 3, 5):
                counts[f"all_in_{size}"] += int(rank is not None and rank <= size)
    return dict(
        counts=dict(counts),
        candidate_pages=len(rows),
        categories=dict(categories),
        reader=dict(runs),
        indexed_paths=sum(len(r.get("connections", {}).get("paths", [])) for r in rows),
        results=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--library", type=Path, help="Existing test folder or Data Function JSON"
    )
    inputs.add_argument(
        "--prepare",
        type=Path,
        help="Create a new directory and build both test Functions with LibreOffice and OCR",
    )
    p.add_argument("--probes", type=Path, default=FIXTURES / "probes.csv")
    p.add_argument(
        "--distractor",
        type=Path,
        action="append",
        default=[],
        help="Include a bundled demo, Assembly or Field test library in offline ranking. Repeatable.",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Send only the synthetic questions to CHAT_MODEL. Use the isolated general test Pipe.",
    )
    p.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    p.add_argument(
        "--include-replies",
        action="store_true",
        help="Include the visible replies without effort traces in live JSON for manual grading.",
    )
    p.add_argument(
        "--embed",
        action="store_true",
        help="Send all test libraries' indexed text and the probe questions to the configured embedding service for a hybrid comparison.",
    )
    args = p.parse_args()
    if args.include_replies and not args.live:
        p.error("--include-replies requires --live.")
    if args.live and args.distractor:
        p.error("Distractors change the offline ranking corpus only. Omit --live.")
    if args.live and args.prepare:
        p.error(
            "Install the synthetic Functions before a live run. Use --library with --live."
        )
    library = prepare(args.prepare) if args.prepare else args.library
    embed = None
    if args.embed:
        from models import embed
    print(
        json.dumps(
            evaluate(
                library,
                args.probes,
                send_chat if args.live else None,
                args.repeats,
                embed,
                args.distractor,
                args.include_replies,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
