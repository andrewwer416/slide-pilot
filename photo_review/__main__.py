"""Build a separate, disabled test Pipe from a trusted split Slide Pilot 4.1 library."""

import argparse
import base64
import json
import re
import time
import zlib
from pathlib import Path

from documents import write_json
from package_model import function_code, read_library, write_function
from pipe import selected_pdf

from .review import review


def publish(snapshot, output, identifier, reports, *, title="Photo review trial"):
    if not re.fullmatch("[a-z][a-z0-9_]{0,54}", identifier):
        raise ValueError("Choose a short lowercase identifier.")
    if len(snapshot["slides"]) != len(reports):
        raise ValueError("Incomplete review.")
    slides = []
    for row, log in zip(snapshot["slides"], reports):
        graph = log["final"]
        if (row["deck"], row["slide"], row["revision"], row["page"]) != (
            log["source"],
            log["slide"],
            graph["revision"],
            graph["page"],
        ):
            raise ValueError("Measurements belong to another source or page.")
        row = dict(row)
        # A new build invalidates any previous auxiliary OCR and line guesses.
        row.pop("endpoint_review", None)
        if "endpoint_review" in log:
            extra = log["endpoint_review"]
            if any(extra[key] != row[key] for key in ("source", "page", "revision")):
                raise ValueError("Endpoint evidence belongs to another page.")
            row["endpoint_review"] = extra
        elif not log["skipped"]:
            row.pop("connections", None)
            # Keep an explicit empty result if review invalidated every old
            # path. Otherwise an on-demand tool could restore those paths.
            if graph["paths"] or (
                graph.get("raster_review") and log["baseline"]["paths"]
            ):
                ids = {p[k] for p in graph["paths"] for k in ("a", "b")}
                nodes = [n for n in graph["nodes"] if n["id"] in ids]
                if len(nodes) != len(ids):
                    raise ValueError("Invalid path endpoints.")
                row["connections"] = dict(graph, nodes=nodes)
        slides.append(row)
    library = dict(snapshot, slides=slides)
    data = base64.b64encode(
        zlib.compress(
            json.dumps(library, separators=(",", ":"), allow_nan=False).encode(), 6
        )
    ).decode()
    code = (
        '"""\ntitle: Slide Pilot Data\ndescription: Private source library. Leave disabled.\nversion: 1.0.0\n"""\n\n'
        "class Filter:\n    pass\n\nSLIDE_PILOT_LIBRARY = 1\n"
        f'SNAPSHOT = "{data}"\n'
    )
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    name = title + " (" + identifier + ")"
    write_function(
        output / (identifier + "_data"),
        name + " Data",
        identifier + "_data",
        code,
        "filter",
    )
    write_function(
        output / identifier, name, identifier, function_code("", identifier + "_data")
    )
    write_json(output / "measurements.json", reports)


def main(*, measure=review, title="Photo review trial", description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--library", type=Path, required=True, help="Trusted 4.1 split Data JSON"
    )
    p.add_argument("--output", type=Path, required=True, help="New private directory")
    p.add_argument("--id", required=True, help="New private trial Pipe ID")
    args = p.parse_args()
    if (
        not args.library.is_file()
        or args.library.suffix != ".json"
        or args.output.exists()
    ):
        p.error("Choose a trusted split Data JSON and a new output directory.")
    info = json.loads(args.library.read_bytes())
    if (
        len(info) != 1
        or info[0].get("type") != "filter"
        or info[0].get("id") == args.id + "_data"
    ):
        p.error("Use a split Data Function and a distinct output ID.")
    if not re.fullmatch("[a-z][a-z0-9_]{0,54}", args.id):
        p.error("Choose a short lowercase identifier.")
    snapshot = read_library(args.library)
    if snapshot.get("format") != "pdf-v1":
        p.error("Requires a PDF-backed Data Function.")
    reports = []
    for i, row in enumerate(snapshot["slides"], 1):
        start = time.monotonic()
        stages = (
            None
            if row.get("native_content_only")
            else measure(row, selected_pdf(snapshot, row))
        )
        skipped = stages is None
        if skipped:
            graph = row.get("connections") or dict(
                nodes=[], paths=[], page=row["page"], revision=row["revision"]
            )
            stages = dict(baseline=graph, paths=graph, final=graph)
        reports.append(
            dict(
                source=row["deck"],
                slide=row["slide"],
                seconds=round(time.monotonic() - start, 3),
                skipped=skipped,
                **stages,
            )
        )
        print(
            f"Page {i} of {len(snapshot['slides'])} · {'unchanged' if skipped else 'reviewed'}",
            flush=True,
        )
    publish(snapshot, args.output, args.id, reports, title=title)


if __name__ == "__main__":
    main()
