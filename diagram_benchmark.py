"""Score undirected endpoint pairs offline, with separate OCR and search checks.

Run python diagram_benchmark.py --export data/assembly to also generate a
flattened PDF, two retrieval CSVs, blank predictions and a separate answer key.
Use --library PATH on a packaged copy of that PDF to measure detected regions
and paths at 4800px. By default the tracer gets known boxes at 1600px.
Use --predictions data/assembly/predictions.json to score recorded answers.
Every assembly must be represented, e.g. {"Q-114": [["Alder", "Canyon"]], ...}.
List every proposed pair, including competing answers, and use [] to abstain.
"""

import argparse
import base64
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from tests.diagram_cases import cases


def links(expected):
    return [
        [source, target] for source, target in expected.items() if target is not None
    ]


def score(expected, pairs):
    """Count every unique edge, including extras between non-query endpoints."""
    if not isinstance(pairs, list) or any(
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or not all(isinstance(label, str) and label.strip() for label in pair)
        for pair in pairs
    ):
        raise ValueError("Provide a list of two-label pairs or [] to abstain.")
    truth = {tuple(sorted(pair)) for pair in links(expected)}
    proposed = {tuple(sorted(pair)) for pair in pairs}
    counts = Counter(
        hits=len(truth & proposed),
        false_links=len(proposed - truth),
        missing_links=len(truth - proposed),
        exact_pages=int(truth == proposed),
        pages=1,
    )
    for source, target in expected.items():
        connected = {pair for pair in proposed if source in pair}
        if target is None:
            counts["false_match" if connected else "withheld"] += 1
        elif not connected:
            counts["abstain"] += 1
        elif connected == {tuple(sorted((source, target)))}:
            counts["correct"] += 1
        else:
            counts["wrong"] += 1
    return counts


def nearest(diagram):
    """A proximity control given the list of queried sources and possible targets."""
    others = [n for n in diagram.nodes if n[0] not in diagram.expected]
    guesses = []
    for name, x, y in diagram.nodes:
        if name in diagram.expected:
            target = min(others, key=lambda n: (x - n[1]) ** 2 + (y - n[2]) ** 2)
            guesses.append([name, target[0]])
    return guesses


def label_queries(diagrams):
    """Ask about pairs on 2–3 pages, once per distinct set of relevant pages."""
    labels = [{name for name, *_ in d.nodes} for d in diagrams]
    seen = set()
    for a, b in combinations(sorted(set().union(*labels)), 2):
        hits = tuple(i for i, names in enumerate(labels, 1) if {a, b} <= names)
        if 2 <= len(hits) <= 3 and hits not in seen:
            seen.add(hits)
            yield f"Which diagrams contain both {a} and {b}?", "|".join(map(str, hits))


def export(directory, diagrams, width):
    """Put only the raster PDF under decks/. The answer key stays outside it."""
    import pypdfium2 as pdfium

    decks = directory / "decks"
    decks.mkdir(parents=True)
    name = "Assembly.pdf"
    with (
        pdfium.PdfDocument.new() as doc,
        (directory / "cases.csv").open("w", newline="", encoding="utf-8") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(["question", "expected_deck", "expected_slides"])
        for n, diagram in enumerate(diagrams, 1):
            query = (
                f"In assembly {diagram.code.replace('-', '')}, trace the connectors from "
                f"{', '.join(diagram.expected)}. Match each to its other endpoint. "
                "Report unresolved if no unique continuous path is visible."
            )
            writer.writerow([query, name, n])
            image, _ = diagram.render(width)
            page = doc.new_page(*image.size)
            bitmap = pdfium.PdfBitmap.from_pil(image)
            obj = pdfium.PdfImage.new(doc)
            obj.set_bitmap(bitmap)
            obj.set_matrix(pdfium.PdfMatrix(image.width, 0, 0, image.height, 0, 0))
            page.insert_obj(obj)
            page.gen_content()
            bitmap.close()
            page.close()
        doc.save(decks / name)
    with (directory / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "expected_deck", "expected_slides"])
        for question, slides in label_queries(diagrams):
            writer.writerow([question, name, slides])
    (directory / "answers.json").write_text(
        json.dumps({d.code: links(d.expected) for d in diagrams}, indent=2),
        encoding="utf-8",
    )
    (directory / "predictions.json").write_text(
        json.dumps({d.code: None for d in diagrams}, indent=2), encoding="utf-8"
    )


def library_answers(source, diagrams, width):
    """Measure the production path on the exported PDF without supplying node boxes."""
    from connector_evidence import measure_connectors
    from package_model import read_library
    from slide_core import folder_pdf, render_pdf

    library = read_library(source)
    rows = [r for r in library["slides"] if r["deck"] == "Assembly.pdf"]
    if (
        library.get("format") not in ("pdf-folder-v1", "pdf-v1")
        or len(rows) != len(diagrams)
        or len({r["source"] for r in rows}) != 1
        or any(n != row["slide"] or n != row["page"] for n, row in enumerate(rows, 1))
    ):
        raise ValueError(
            "Use a package containing the complete exported Assembly.pdf in original order."
        )
    key = rows[0]["source"]
    pdf = (
        folder_pdf(library, key)
        if source.is_dir()
        else base64.b64decode(library["sources"][key], validate=True)
    )
    totals = Counter()
    answers = {}
    for d, row in zip(diagrams, rows):
        with render_pdf(pdf, row["page"], width) as image:
            regions, paths = measure_connectors(image, row, pdf)
        nodes = {r["id"]: r["label"] for r in regions}
        labels = {name for name, *_ in d.nodes}
        indexed = set(row["text"].split())
        # Only after measuring, verify the detected label's region center
        # actually falls on its expected card, icon or bare text.
        boxes = {r["id"]: r["box"] for r in d.render()[1]}
        bound = set()
        for region in regions:
            name = region["label"]
            if name in boxes:
                x0, y0, x1, y1 = region["box"]
                left, top, right, bottom = boxes[name]
                if left <= (x0 + x1) / 2 <= right and top <= (y0 + y1) / 2 <= bottom:
                    bound.add(name)
        totals.update(
            labels=len(labels),
            indexed=len(labels & indexed),
            bound=len(labels & bound),
            traces=len(paths),
        )
        if labels - indexed or labels - bound:
            print(
                f"{d.code} missing from index {sorted(labels - indexed)}, "
                f"missing or misplaced in detected regions {sorted(labels - bound)}"
            )
        pairs = []
        for path in paths:
            pair = [nodes.get(path[k]) for k in ("a", "b")]
            if not all(pair):
                # Report every incomplete path, but never supply its label
                # from the answer key or count it as a named prediction.
                totals["unassigned"] += 1
                print(f"{d.code} incomplete endpoints {pair}")
            else:
                pairs.append(pair)
        answers[d.code] = pairs
    print(
        f"Exact labels in index {totals['indexed']}/{totals['labels']}, "
        f"on correct regions {totals['bound']}/{totals['labels']}. "
        f"Paths without two labels {totals['unassigned']}/{totals['traces']} "
        "(excluded from predictions)."
    )
    return answers


def summary(counts):
    def ratio(num, den):
        return f"{num}/{den} ({num / den:.1%})" if den else "n/a"

    c = counts
    return (
        f"link precision {ratio(c['hits'], c['hits'] + c['false_links'])}, "
        f"recall {ratio(c['hits'], c['hits'] + c['missing_links'])}, "
        f"{c['false_links']} false links, {c['missing_links']} missing. "
        f"Answerable items {c['correct']} correct, {c['wrong']} wrong, {c['abstain']} abstained. "
        f"Negative controls {c['withheld']} withheld, {c['false_match']} false matches. "
        f"Exact pages {ratio(c['exact_pages'], c['pages'])}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, help="long edge in pixels")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--export", type=Path, help="also write fixtures to a new directory"
    )
    mode.add_argument(
        "--library", type=Path, help="folder library or Data Function with Assembly.pdf"
    )
    mode.add_argument(
        "--predictions", type=Path, help="score external pairs instead of tracing"
    )
    args = parser.parse_args()
    maximum = 4800 if args.library else 3200
    if args.width is None:
        args.width = 4800 if args.library else 1600
    if not 512 <= args.width <= maximum:
        parser.error(f"Width must be between 512 and {maximum} pixels.")
    diagrams = list(cases())
    if args.export:
        if args.export.exists():
            parser.error("Use a new export directory to preserve earlier predictions.")
        export(args.export, diagrams, args.width)
    recorded = None
    if args.library:
        try:
            recorded = library_answers(args.library, diagrams, args.width)
        except ValueError as exc:
            parser.error(str(exc))
        method = f"Detected regions at {args.width}px"
    elif args.predictions:
        recorded = json.loads(args.predictions.read_bytes())
        if not isinstance(recorded, dict) or set(recorded) != {
            d.code for d in diagrams
        }:
            parser.error("Predictions must cover the exact set of assembly codes.")
        method = "Recorded answers"
    else:
        from raster_trace import trace_raster

        method = f"Raster with known regions at {args.width}px"
    total, control, challenge = Counter(), Counter(), Counter()
    for d in diagrams:
        if recorded is not None:
            pairs = recorded[d.code]
        else:
            image, regions = d.render(args.width)
            pairs = [[edge["a"], edge["b"]] for edge in trace_raster(image, regions)]
        try:
            outcome = score(d.expected, pairs)
        except ValueError as exc:
            parser.error(f"{d.code} — {exc}")
        total.update(outcome)
        if d.code.startswith("R-"):
            challenge.update(outcome)
        control.update(score(d.expected, nearest(d)))
        print(
            f"{d.code} {d.name:<15} {outcome['hits']} hit, "
            f"{outcome['false_links']} false, {outcome['missing_links']} missing  {pairs}"
        )
    print("Nearest target —", summary(control))
    print(method, "—", summary(total))
    print("Challenge subset (R) —", summary(challenge))


if __name__ == "__main__":
    main()
