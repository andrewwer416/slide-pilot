"""Recompute a recorded example without a GPU, network or answer key.

A capture contains model observations and exact request digests. This utility
only reads the local PDF and the capture. It has no model server fallback.
"""

import argparse
import hashlib
import json
from pathlib import Path

from .recording import play


def local_file(folder, name):
    if (
        not isinstance(name, str)
        or not name
        or Path(name).name != name
        or name in (".", "..")
    ):
        raise ValueError("Expected a local example name.")
    f = folder / name
    if f.is_symlink() or f.stat().st_size > 32 * 1024**2:
        raise ValueError("Choose an original example file.")
    return f


def run(folder, record, inspect=None):
    from slide_lab.workspace import Page

    capture = json.loads(local_file(folder, record).read_bytes())
    source = local_file(folder, capture["file"]).read_bytes()
    if (
        not source.startswith(b"%PDF-")
        or hashlib.sha256(source).hexdigest() != capture["pdf"]
    ):
        raise ValueError("The presentation export has changed.")
    selected = []
    if capture.get("selection"):
        from match_reader.locator import select
        from slide_lab.library import _pdf

        from .recording import session

        count = _pdf(source)[0]
        if not 1 <= count <= 36:
            raise ValueError("Unexpected example size")
        pages = [Page(capture["deck"], source, j + 1) for j in range(count)]
        reader = session(dict(capture, events=capture["selection"]), inspect=inspect)
        chosen = select(reader, pages, capture["question"], list(range(1, count + 1)))
        reader.client.finish(reader.calls)
        page = pages[chosen]
        selected = reader.calls
    else:
        page = Page(capture["deck"], source, capture["page"])
    result = play(page, capture["question"], capture, inspect=inspect)
    if selected:
        result["selection"] = selected
    result["slide"] = capture.get("slide", page.number)
    return page, result


def main():
    import cv2

    from match_reader import report
    from match_reader.__main__ import persist
    from match_reader.process import render

    from .recording import Mismatch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "capture", type=Path, help="A local recording JSON from the examples folder."
    )
    cli.add_argument(
        "--html", type=Path, help="A new interactive report for this read."
    )
    cli.add_argument("--json", type=Path, help="A new file for the measured evidence.")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    observer = report.Observations() if args.html else None
    try:
        page, result = run(args.capture.parent, args.capture.name, inspect=observer)
    except Mismatch as problem:
        cli.error(
            str(problem) + ". Use the supplied files and locked library versions."
        )
    print("Recorded observations · no live model calls")
    print(report.answer(result))
    if args.html:
        persist(
            args.html,
            report.document(
                [(render(page, 1680), [observer.attach(result)])],
                title="Recorded example",
            ),
        )
    if args.json:
        persist(args.json, json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
