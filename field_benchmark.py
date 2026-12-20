"""Package a native PowerPoint and two flattened copies. Grade measured landings separately from captions."""

import argparse
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium

import documents
from diagram_benchmark import score, summary
from package_model import export_folder, read_library
from slide_core import connection_graph, normalized_phrase, render_pdf
from tests.field_cases import NAMES, STYLES, SUBJECTS, TRUTH, drawings, write_pptx


def flatten(source, dest, width):
    with pdfium.PdfDocument.new() as doc:
        for page in range(1, len(TRUTH) + 1):
            with render_pdf(source, page, width) as im:
                out = doc.new_page(*im.size)
                bitmap = pdfium.PdfBitmap.from_pil(im)
                obj = pdfium.PdfImage.new(doc)
                obj.set_bitmap(bitmap)
                obj.set_matrix(pdfium.PdfMatrix(im.width, 0, 0, im.height, 0, 0))
                out.insert_obj(obj)
                out.gen_content()
                bitmap.close()
                out.close()
        doc.save(dest)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    decks = root / "decks"
    decks.mkdir()
    original = decks / "Field.pptx"
    write_pptx(original)
    # Populate the native cache once, then flatten its actual PDF export.
    previous = documents.DATA
    try:
        documents.DATA = root.resolve() / "cache"
        rows = documents.pages(original, "eng")
        source = documents.DATA / rows[0]["path"]
        shutil.copyfile(source, root / "Field-reference.pdf")
        for width in (1600, 1000):
            flatten(source, decks / f"Pixels{width}.pdf", width)
    finally:
        documents.DATA = previous
    (root / "answers.json").write_text(
        json.dumps(
            {
                str(n): {
                    SUBJECTS[k]: SUBJECTS[v] if v is not None else None
                    for k, v in {**pairs, **dict.fromkeys(negatives)}.items()
                }
                for n, (pairs, negatives) in enumerate(TRUTH, 1)
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def package(root):
    previous = documents.DATA
    name = "slide_pilot_field"
    try:
        documents.DATA = root.resolve() / "cache"
        documents.build(root / "decks", lexical=True)
        export_folder(documents.DATA, root / name, "Field diagram trials", name)
    finally:
        documents.DATA = previous
    return root / (name + "_library")


def landing(pt, layout):
    """The scorer alone knows the photo rectangles. Require a unique visible boundary."""
    x, y = pt[0] * 1600, pt[1] * 900
    hits = []
    for k, (a, b, w, h) in enumerate(layout):
        gap = math.hypot(max(a - x, 0, x - a - w), max(b - y, 0, y - b - h))
        edge = min(abs(a - x), abs(a + w - x), abs(b - y), abs(b + h - y))
        if gap <= 14 and edge <= 14:
            hits.append(k)
    return hits[0] if len(hits) == 1 else None


def grade(row, layout, style, truth):
    pairs, negatives = truth
    expected = {SUBJECTS[k]: SUBJECTS[v] for k, v in pairs.items()}
    expected.update({SUBJECTS[k]: None for k in negatives})
    graph = connection_graph(row) or dict(nodes=[], paths=[])
    regions = {v["id"]: v for v in graph["nodes"]}
    proposed = []
    captions = Counter()
    # Count every fully captioned true pair, even when the tracer missed it.
    target_pairs = {
        frozenset((a, b))
        for a, b in pairs.items()
        if STYLES[style][a] != "none" and STYLES[style][b] != "none"
    }
    captions["named_targets"] = len(target_pairs)
    named_matches = set()
    literal_matches = set()
    for idx, path in enumerate(graph["paths"]):
        names = []
        exact_ends = []
        literal_ends = []
        for k, pos in (("a", 0), ("b", -1)):
            hit = landing(path["path"][pos], layout)
            if hit is None:
                names.append(f"off-photo-{idx}-{k}")
                continue
            names.append(SUBJECTS[hit])
            label = regions.get(path[k], {}).get("label", "")
            if STYLES[style][hit] != "none":
                captions["visible"] += 1
                if label == NAMES[hit]:
                    literal_ends.append(hit)
                if normalized_phrase(label) == normalized_phrase(NAMES[hit]):
                    exact_ends.append(hit)
                    captions["exact"] += 1
                captions["unlabeled"] += int(not label)
            else:
                captions["spurious_caption"] += int(bool(label))
        proposed.append(names)
        if len(literal_ends) == 2:
            literal_matches.add(frozenset(literal_ends))
        if len(exact_ends) == 2:
            named_matches.add(frozenset(exact_ends))
    captions["literal_pairs"] = len(literal_matches & target_pairs)
    captions["fully_named"] = len(named_matches & target_pairs)
    result = score(expected, proposed)
    result.update(captions)
    return result, proposed


def evaluate(library):
    rows = read_library(library)["slides"]
    report = {}
    fixtures = list(drawings())
    for deck in ("Field.pptx", "Pixels1600.pdf", "Pixels1000.pdf"):
        selected = [r for r in rows if r["deck"] == deck]
        if [r["slide"] for r in selected] != list(range(1, len(TRUTH) + 1)):
            raise ValueError("Use the complete, isolated Field library.")
        total = Counter()
        for row, (_, style, layout, _, _), truth in zip(selected, fixtures, TRUTH):
            counts, predicted = grade(row, layout, style, truth)
            print(
                f"{deck} slide {row['slide']} · {counts['hits']} correct, {counts['false_links']} extra, {counts['missing_links']} missing · {predicted}"
            )
            total.update(counts)
        print(f"{deck} total · {summary(total)}")
        print(
            f"{deck} labels · {total['exact']}/{total['visible']} normalized captions at measured landings, {total['unlabeled']} blank, {total['spurious_caption']} extra on uncaptained images"
        )
        print(
            f"{deck} named pairs · {total['fully_named']}/{total['named_targets']} correct paths with both captions normalized, {total['literal_pairs']} with both captions verbatim"
        )
        report[deck] = total
    return report


def photo_coverage(boxes, layout):
    """Count a photo once when a proposed box covers it at IoU >= 0.5."""
    found = set()
    for left, top, right, bottom in boxes:
        a, b, c, d = left * 1600, top * 900, right * 1600, bottom * 900
        for i, (x, y, w, h) in enumerate(layout):
            area = max(0, min(c, x + w) - max(a, x)) * max(0, min(d, y + h) - max(b, y))
            if area >= 0.5 * ((c - a) * (d - b) + w * h - area):
                found.add(i)
    return len(found)


def evaluate_tools(library):
    """Force two real tools on synthetic sources. Score only after they finish."""
    from unittest.mock import patch

    import pipe

    snapshot = read_library(library)
    fixtures = list(drawings())
    report = {}
    valves = pipe.Pipe.Valves()
    with patch.object(
        pipe, "FOLDER_ID", snapshot.get("id", "") if library.is_dir() else ""
    ):
        for deck in ("Field.pptx", "Pixels1600.pdf", "Pixels1000.pdf"):
            rows = [r for r in snapshot["slides"] if r["deck"] == deck]
            if [r["slide"] for r in rows] != list(range(1, len(TRUTH) + 1)):
                raise ValueError("Use the complete, isolated Field library.")
            total = Counter()
            for row, (_, style, layout, _, _), truth in zip(rows, fixtures, TRUTH):
                tools = pipe.PageTools(snapshot, row, valves, "", None, None, [])
                tools.source = tools.overview = pipe.source_image(
                    snapshot, row, valves, valves.VISION_MAX_IMAGE_EDGE
                )
                tools.view("inspect_endpoints", pipe.SubjectQuery(), None)
                tools.view("trace_connections", pipe.PathQuery(), None)
                nodes, paths = tools.geometry
                graph = dict(
                    nodes=nodes, paths=paths, revision=row["revision"], page=row["page"]
                )
                counts, _ = grade(dict(row, connections=graph), layout, style, truth)
                crops = tools.subjects[:9]
                counts.update(
                    photos=len(layout),
                    crops=len(crops),
                    covered=photo_coverage(crops, layout),
                )
                total.update(counts)
                print(
                    f"{deck} slide {row['slide']} · {counts['covered']} photos, {counts['hits']} correct paths, {counts['false_links']} extra",
                    flush=True,
                )
            print(f"{deck} visual tools · {dict(total)}", flush=True)
            report[deck] = total
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--output",
        type=Path,
        help="New directory for test decks, keys, measurements and package",
    )
    choice.add_argument(
        "--library", type=Path, help="Score a previously produced Field package"
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help="Also force endpoint inspection and tracing on every page. No model calls.",
    )
    args = parser.parse_args()
    if args.output:
        prepare(args.output)
        library = package(args.output)
    else:
        library = args.library
    evaluate(library)
    if args.tools:
        evaluate_tools(library)


if __name__ == "__main__":
    main()
