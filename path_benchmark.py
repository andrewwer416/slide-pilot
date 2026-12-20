"""Measure slide selection when exactly the same two names also occur unconnected."""

import argparse
from itertools import combinations
from pathlib import Path

from package_model import read_library
from slide_core import rank_slides
from tests.diagram_cases import cases


def questions():
    diagrams = list(cases())
    nodes = [{n for n, *_ in d.nodes} for d in diagrams]
    for a, b in combinations(sorted(set().union(*nodes)), 2):
        matching = {
            n
            for n, d in enumerate(diagrams, 1)
            if d.expected.get(a) == b or d.expected.get(b) == a
        }
        if not 1 <= len(matching) <= 3 or len(matching) == sum(
            {a, b} <= page for page in nodes
        ):
            continue
        yield f"Which slides have a connector between {a} and {b}?", matching


def evaluate(rows, embed=None, rank=rank_slides):
    docs = []
    if embed:
        docs = [embed(row["text"], "passage") for row in rows]
    records = [dict(row, vectors=[i]) for i, row in enumerate(rows)]
    scores = {}
    for question, expected in questions():
        query = embed(question, "query") if embed else None
        stripped = [
            {k: v for k, v in row.items() if k != "connections"} for row in records
        ]
        channels = {
            "without paths": rank(stripped, question, query, docs.__getitem__),
            "with paths": rank(records, question, query, docs.__getitem__),
        }
        if embed:
            channels["vectors alone"] = sorted(
                channels["without paths"], key=lambda r: r["scores"]["text_rank"]
            )
        for key, page_order in channels.items():
            ids = [r["slide"] for r in page_order]
            first, all_three, count = scores.get(key, (0, 0, 0))
            scores[key] = (
                first + int(bool(ids and ids[0] in expected)),
                all_three + int(expected <= set(ids[:3])),
                count + 1,
            )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send all page text and test questions to the configured embedding service",
    )
    args = parser.parse_args()
    rows = read_library(args.library)["slides"]
    if len(rows) != len(list(cases())) or any(
        r["deck"] != "Assembly.pdf" or r["slide"] != i for i, r in enumerate(rows, 1)
    ):
        parser.error("Use the isolated Assembly.pdf test library only.")
    embed = None
    if args.live:
        import models

        embed = models.embed
    for channel, (first, all_three, n) in evaluate(rows, embed).items():
        print(
            f"{channel} · a correct slide first {first}/{n} · all required slides in first three {all_three}/{n}"
        )


if __name__ == "__main__":
    main()
