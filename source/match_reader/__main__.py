"""Direct reader and stdio tool server."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import URLError

import cv2

from . import report, service
from .process import render


def persist(path, data):
    """Keep intermediate content private and refuse accidental overwrites."""
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(data)


def cli(argv=None):
    parser = argparse.ArgumentParser(prog="slide-match")
    parser.add_argument(
        "--reader",
        choices=["inkling", "muse", "glimmer"],
        help="Defaults to Inkling unless configured.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    read = commands.add_parser(
        "read", help="Read a matching question against a visible slide."
    )
    read.add_argument("file", type=Path)
    read.add_argument("question")
    read.add_argument(
        "--slide",
        type=int,
        help="Original one-based slide number. Otherwise search the visible pages.",
    )
    read.add_argument(
        "--html",
        type=Path,
        help="Create a private report with crops and thumbnails of searched slides.",
    )
    read.add_argument(
        "--json",
        type=Path,
        help="Create a private log of typed observations and evidence.",
    )
    mcp = commands.add_parser(
        "mcp", help="Expose the selected files as local tools over stdio."
    )
    mcp.add_argument("files", nargs="+", type=Path)
    mcp.add_argument(
        "--notebook",
        action="store_true",
        help="Include the separate Slide Lab sandbox.",
    )
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    settings = service.Settings.configured(args.reader)
    if args.command == "mcp":
        from .tools import serve

        serve(args.files, settings, args.notebook)
        return 0
    for file in (args.html, args.json):
        if file and (file.is_symlink() or file.exists()):
            raise ValueError(f"Output already exists at {file}")
    if args.html and args.json and args.html.resolve() == args.json.resolve():
        raise ValueError("Choose different paths for HTML and JSON.")
    observer = report.Observations() if args.html else None
    page, result = service.read_path(
        args.file, args.slide, args.question, settings, observe=observer
    )
    print(report.answer(result))
    if args.html:
        persist(
            args.html,
            report.document([(render(page, 1680), [observer.attach(result)])]),
        )
    if args.json:
        persist(args.json, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0 if result.get("rows") or result["state"] == "no_links" else 2


def main():
    try:
        status = cli()
    except URLError as e:
        print(
            "The configured model server could not complete the request. "
            + str(e)[:200],
            file=sys.stderr,
        )
        status = 1
    except (OSError, RuntimeError, ValueError) as e:
        print("Slide Pilot could not finish. " + str(e)[:300], file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
