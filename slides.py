"""PowerPoint retrieval and visual evidence pilot."""

import argparse
import json
import sys
from pathlib import Path

import documents
from engine import run
from reports import display, save_report


def example(lexical):
    # Run against a deliberately indexed sample to avoid replacing any user index.
    opts = {"deck": "flows.pptx", "lexical": lexical}
    checks = []
    for query, expected in [("Quartz Archive", {2, 3}), ("Source Ledger", {1})]:
        r, _ = run(query, read=False, **opts)
        nums = [c["slide"] for c in r["candidates"]]
        ok = set(nums[: len(expected)]) == expected
        checks.append(ok)
        print("Retrieval", query, nums[:4], "PASS" if ok else "REVIEW")
    if not lexical:
        import re

        for n, expected in [(2, "Archive"), (3, "Quartz")]:
            r, selected = run(
                "Which box does the arrow point TO? Return only the destination label followed by its slide citation.",
                slides=[n],
                mode="overview",
                **opts,
            )
            path = save_report(r, selected)
            ok = (
                r["status"] == "answered"
                and re.fullmatch(
                    expected + r"\s*\[S1\]\s*\.?", r["answer"], re.IGNORECASE
                )
                is not None
            )
            checks.append(ok)
            print(
                "Vision",
                n,
                "expected",
                expected,
                "returned",
                r["answer"],
                "PASS" if ok else "REVIEW",
                path,
            )
        r, selected = run(
            "Compare the arrow directions between Quartz and Archive. Give source and destination separately for each slide.",
            **opts,
        )
        print("End-to-end (review visually):", display(r), save_report(r, selected))
        checks.append(
            r["status"] == "answered"
            and all(t in r["answer"] for t in ["[S1]", "[S2]"])
        )
    if not all(checks):
        raise RuntimeError(
            "One or more checks need review. Check retrieval ranks, image inputs and response formatting."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    index = commands.add_parser(
        "index", help="Publish a snapshot of one deck or directory"
    )
    index.add_argument("source", type=Path)
    index.add_argument("--no-ocr", action="store_true")
    index.add_argument("--lexical", action="store_true")
    for command in ("search", "ask"):
        sub = commands.add_parser(command)
        sub.add_argument("question")
        sub.add_argument("--deck", help="Exact filename including extension")
        sub.add_argument(
            "--lexical", action="store_true", help="Skip Nemotron for this search"
        )
        if command == "ask":
            sub.add_argument(
                "--preview",
                action="store_true",
                help="Prepare evidence without calling Inkling",
            )
            sub.add_argument(
                "--slides",
                type=lambda x: [int(n) for n in x.split(",")],
                help="Pin one or two numbers, e.g. 2,3",
            )
            sub.add_argument(
                "--box",
                type=lambda x: [float(n) for n in x.split(",")],
                help="Manual crop x1,y1,x2,y2 normalized to [0,1]",
            )
            sub.add_argument(
                "--mode", choices=["overview", "detail", "full"], default="detail"
            )
            sub.add_argument("--top", type=int, choices=[1, 2], default=2)
    check = commands.add_parser("check", help="Run after indexing examples/flows.pptx")
    check.add_argument(
        "--lexical", action="store_true", help="Only test offline retrieval"
    )
    serve = commands.add_parser("serve", help="Start the Open WebUI adapter")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8787, type=int)
    args = vars(parser.parse_args())
    command = args.pop("cmd")
    if command == "index":
        documents.build(**args)
    elif command == "check":
        example(**args)
    elif command == "serve":
        import uvicorn

        from api import create_app

        uvicorn.run(create_app(), **args)
    else:
        r, selected = run(**args, read=command == "ask")
        print(display(r))
        for i, c in enumerate(r["candidates"], 1):
            print(
                i,
                c["deck"],
                "slide",
                c["slide"],
                {k: round(v, 6) for k, v in c["scores"].items()},
            )
        print(json.dumps(r["ms"]), "ms")
        print("Report", save_report(r, selected))
        if r["status"] == "invalid_citations":
            raise RuntimeError("Citation check failed")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(type(e).__name__ + ":", e, file=sys.stderr)
        sys.exit(1)
