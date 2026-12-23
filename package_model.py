"""Build a chat Pipe and a folder or inactive Open WebUI data Function."""

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import struct
import tempfile
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def publish_pdf(source, folder):
    import documents

    digest = documents.file_digest(source)
    target = folder / (digest + ".pdf")
    if target.is_symlink():
        raise ValueError("Unexpected symlink in the library folder.")
    if target.exists() and (
        target.samefile(source) or documents.file_digest(target) == digest
    ):
        return digest
    try:
        os.link(source, target)
    except OSError:
        # Some shared filesystems don't support hard links.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "source.pdf"
            documents.copy_pdf(source, staged)
            staged.replace(target)
    return digest


def snapshot(root, folder=None):
    index = json.loads((root / "index.json").read_bytes())
    config = index.get("config") or {}
    result = {
        "style": config.get("style"),
        "dimensions": 0,
        "slides": [],
        "format": "pdf-folder-v1" if folder else "pdf-v1",
        "sources": {},
        "vectors": {},
    }
    stats = index.get("visual_index")
    if isinstance(stats, dict) and all(type(v) is int for v in stats.values()):
        result["visual_index"] = stats
    stored = {}
    for row in index["slides"]:
        item = {k: row[k] for k in ("deck", "slide", "text", "revision")}
        if row.get("connections"):
            item["connections"] = row["connections"]
        if row.get("native_content_only"):
            item["native_content_only"] = True
        if row.get("title"):
            item["title"] = row["title"]
        # OCR runs on the 2400 px long-edge rendering. Preserve those
        # measurements for raster endpoints without adding a stored image.
        if row.get("boxes"):
            item["ocr_boxes"] = [v for v in row["boxes"] if len(v[0]) <= 80][:256]
        path = row["path"]
        if path not in stored:
            if folder:
                digest = publish_pdf(root / path, folder)
                result["sources"][digest] = (root / path).stat().st_size
            else:
                pdf = (root / path).read_bytes()
                digest = hashlib.sha256(pdf).hexdigest()
                if digest not in result["sources"]:
                    result["sources"][digest] = base64.b64encode(pdf).decode()
            stored[path] = digest
        item.update(source=stored[path], page=row["page"])
        extra = row.get("endpoint_review")
        if extra and all(
            extra.get(k) == item[k] for k in ("page", "revision", "source")
        ):
            item["endpoint_review"] = extra
        if row.get("attachments"):
            item["attachments"] = dict(row["attachments"], source=stored[path])
        if config:
            item["vectors"] = row["vectors"]
            if "image_vector" in row:
                item["image_vector"] = row["image_vector"]
            for key in item["vectors"] + (
                [row["image_vector"]] if "image_vector" in row else []
            ):
                if key in result["vectors"]:
                    continue
                vector = json.loads((root / "vectors" / (key + ".json")).read_bytes())
                if result["dimensions"] not in (0, len(vector)):
                    raise ValueError(
                        "Mixed embedding dimensions. Reindex with one model."
                    )
                result["dimensions"] = len(vector)
                result["vectors"][key] = (
                    base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()
                    if folder
                    else vector
                )
        result["slides"].append(item)
    if not result["slides"]:
        raise ValueError("No slides to package.")
    return result


def function_code(data="", data_id="", folder_id="", *, separate_models=False):
    template = (HERE / "pipe.py").read_text()
    # Inline the shared, reviewed Python source. Deck contents only enter a base64 literal.
    start = template.index("from connector_evidence import")
    end = template.index("# The packager", start)
    code = (
        template[:start]
        + (HERE / "slide_core.py").read_text()
        + "\n\n"
        + (HERE / "raster_trace.py").read_text()
        + "\n\n"
        + (HERE / "connector_evidence.py")
        .read_text()
        .replace("from raster_trace import trace_raster\n", "")
        + "\n\n"
        + (HERE / "page_evidence.py").read_text()
        + "\n\n"
        + template[end:]
    )
    if code.count('SNAPSHOT = ""') != 1:
        raise ValueError("Missing snapshot placeholder")
    code = code.replace('SNAPSHOT = ""', f'SNAPSHOT = "{data}"')
    code = code.replace('DATA_ID = ""', "DATA_ID = " + json.dumps(data_id))
    code = code.replace('FOLDER_ID = ""', "FOLDER_ID = " + json.dumps(folder_id))
    if folder_id:
        from webui_match.build import integrate

        code = integrate(code, separate=separate_models)
    compile(code, "slide_pilot.py", "exec")
    return code


def snapshot_literal(source, *, legacy_only=False):
    """Read only the data literal. Never run or import the old Function."""
    if not source.is_file() or source.suffix not in (".py", ".json"):
        raise ValueError("Select your existing data/packages/<id>.py or .json file.")
    original = source.read_text(encoding="utf-8")
    if source.suffix == ".json":
        bundle = json.loads(original)
        if not (
            isinstance(bundle, list)
            and len(bundle) == 1
            and isinstance(bundle[0], dict)
            and bundle[0].get("type") in ("pipe", "filter")
            and isinstance(bundle[0].get("content"), str)
        ):
            raise ValueError("Expected a single Slide Pilot Function package.")
        original = bundle[0]["content"]
    if legacy_only and "\nSLIDE_PILOT_LIBRARY = 1\n" in original:
        raise ValueError(
            "Use --code-only --id YOUR_PIPE_ID to update the chat Function."
        )
    if 'SNAPSHOT = ""' in original and 'DATA_ID = "' in original:
        raise ValueError("Use the _data.py or _data.json library for this command.")
    matches = re.findall(r'^SNAPSHOT = "([a-zA-Z0-9+/]+={0,2})"$', original, re.M)
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous Slide Pilot snapshot.")
    data = matches[0]
    # Check the entire compressed stream without constructing the image index.
    try:
        check = zlib.decompressobj()
        raw = base64.b64decode(data, validate=True)
        for i in range(0, len(raw), 65536):
            block = check.decompress(raw[i : i + 65536], 1048576)
            if i == 0 and not block.startswith(b"{"):
                raise ValueError
            while check.unconsumed_tail:
                check.decompress(check.unconsumed_tail, 1048576)
        if not check.eof or check.unused_data:
            raise ValueError
    except (ValueError, zlib.error):
        raise ValueError("Invalid Slide Pilot snapshot.") from None
    return data


def read_library(source):
    if source.is_dir():
        from slide_core import folder_library

        return folder_library(source.absolute(), source.name.removesuffix("_library"))[
            1
        ]
    raw = base64.b64decode(snapshot_literal(source), validate=True)
    return json.loads(zlib.decompress(raw))


def save_trace(pdf, row, folder):
    """Save page measurements and every group of six endpoint crops privately."""
    from connector_evidence import (
        connector_records,
        connector_sheet,
        measure_connectors,
    )
    from slide_core import connection_graph, render_pdf

    graph = connection_graph(row)
    with render_pdf(pdf, row["page"], 4800) as image:
        regions, paths = (
            (graph["nodes"], graph["paths"])
            if graph
            else measure_connectors(image, row, pdf)
        )
        records = connector_records(regions, paths, "")
        target = Path(tempfile.mkdtemp(dir=folder, prefix=f"trace-{row['slide']}-"))
        report = {
            "deck": row["deck"],
            "slide": row["slide"],
            "page": row["page"],
            "revision": row.get("revision"),
            "indexed": bool(graph),
            "coordinates": "percent from top left, A and B are unordered",
            "paths": [record for record, _ in records],
        }
        (target / "paths.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        for i in range(0, len(records), 6):
            with connector_sheet(image, regions, records[i : i + 6], 4800) as sheet:
                sheet.save(target / f"pairs-{1 + i // 6:02d}.png")
    return target


def extract_slide(source, deck, slide, *, trace=False):
    """Render a selected PDF page or extract an older package’s stored image."""
    library = read_library(source)
    matches = [
        row
        for row in library["slides"]
        if row["deck"].casefold() == deck.casefold() and row["slide"] == slide
    ]
    if len(matches) != 1:
        raise ValueError("Select an exact deck filename and one visible slide number.")
    if library.get("format") in ("pdf-v1", "pdf-folder-v1"):
        from slide_core import folder_pdf, render_pdf

        row = matches[0]
        raw = (
            folder_pdf(library, row["source"])
            if library["format"] == "pdf-folder-v1"
            else base64.b64decode(library["sources"][row["source"]], validate=True)
        )
        if trace:
            return save_trace(raw, row, source.parent)
        with (
            render_pdf(raw, row["page"], 2400) as im,
            tempfile.NamedTemporaryFile(
                dir=source.parent, prefix=f"slide-{slide}-", suffix=".png", delete=False
            ) as f,
        ):
            im.save(f, "PNG")
        return Path(f.name)
    if trace:
        raise ValueError("Tracing requires a PDF-backed library.")
    image = base64.b64decode(library["images"][matches[0]["image"]], validate=True)
    if image[:4] != b"RIFF" or image[8:12] != b"WEBP":
        raise ValueError("Expected a packaged WebP slide image.")
    with tempfile.NamedTemporaryFile(
        dir=source.parent, prefix=f"slide-{slide}-", suffix=".webp", delete=False
    ) as f:
        f.write(image)
    return Path(f.name)


def evaluate_search(source, cases):
    """Check the offline keyword baseline on labeled, unpinned questions."""
    from slide_core import parse_question, rank_slides

    slides = read_library(source)["slides"]
    ranks = []
    with cases.open(newline="", encoding="utf-8-sig") as f:
        for line, case in enumerate(csv.DictReader(f), 2):
            question = (case.get("question") or "").strip()
            deck = (case.get("expected_deck") or "").strip().casefold()
            numbers = (case.get("expected_slides") or "").strip()
            if (
                not question
                or not deck
                or not re.fullmatch(r"\d+(?:[ ,|;]+\d+)*", numbers)
            ):
                raise ValueError(
                    f"Row {line} needs question, expected_deck and expected_slides."
                )
            expected = {int(n) for n in re.findall(r"\d+", numbers)}
            immediate, selected, pins = parse_question(question, slides, False)
            if immediate or pins or isinstance(selected, tuple):
                raise ValueError(
                    f"Row {line} must be an unpinned search question for a single target file."
                )
            ranked = rank_slides(
                [s for s in slides if not selected or s["deck"] == selected], question
            )
            positions = {
                r["slide"]: i
                for i, r in enumerate(ranked, 1)
                if r["deck"].casefold() == deck
            }
            rank = (
                max(positions[n] for n in expected)
                if expected <= positions.keys()
                else None
            )
            ranks.append(rank)
            print(f"Row {line} · all required slides by rank {rank or 'missing'}")
    if not ranks:
        raise ValueError("Include at least one labeled search question.")
    for k in (1, 3, 5):
        hits = sum(r is not None and r <= k for r in ranks)
        print(f"Keyword search · all required slides in top {k} · {hits}/{len(ranks)}")
    return ranks


def refresh(source):
    data = snapshot_literal(source, legacy_only=True)
    code = function_code(data)
    print(
        "Legacy refresh preserves stored images. Repackage the original decks for source rendering."
    )
    output = source.with_suffix(".updated.py")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        f.write(code.encode())
    Path(f.name).replace(output)
    return output


def write_function(target, name, identifier, code, kind="pipe", *, model_pack=False):
    import documents

    compile(code, "slide_pilot.py", "exec")
    obj = {
        "id": identifier,
        "name": name,
        "type": kind,
        "is_active": False,
        "is_global": False,
        "meta": {
            "description": "Private Slide Pilot library. Leave disabled."
            if kind == "filter"
            else "Ask about presentations and PDFs with source citations."
        },
        "content": code,
        "created_at": 0,
        "updated_at": 0,
    }
    if model_pack:
        obj["meta"]["description"] = (
            "Local CPU model data for Slide Pilot. Leave disabled with Global off."
        )
    documents.write_json(target.with_suffix(".json"), [obj])
    if model_pack:
        print(
            f"Created {target.parent.name}/{identifier}.json · {len(code.encode()) / 1048576:.2f} MiB"
        )
        return
    documents.atomic(target.with_suffix(".py"), code.encode())
    print(
        f"Created {target.name}.json and .py · {len(code.encode()) / 1048576:.2f} MiB"
    )


def export_folder(root, target, name, identifier):
    import documents

    folder = target.with_name(identifier + "_library")
    if folder.is_symlink():
        raise ValueError("Use a real library directory.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Check the host-side reader and model files before publishing a new index.
    code = function_code(folder_id=identifier)
    library = snapshot(root, folder)
    library["id"] = identifier
    write_function(target, name, identifier, code)
    write_update(target, identifier)
    # Publish last. Old indexes and in-flight reads still point at immutable PDFs.
    documents.write_json(folder / "library.json", library)
    print(
        f"Published {folder.name}/. Keep LIBRARY_DIR pointed at the matching folder inside WebUI."
    )
    folder_instructions(identifier)


def write_update(target, identifier):
    """Offer a small in-place update alongside the self-contained Function."""
    import documents
    from webui_match import build

    folder = target.with_name(identifier + "_update")
    if folder.is_symlink():
        raise ValueError("Use a real update directory.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    model_id, data = build.companion(build.HERE)
    code = function_code(folder_id=identifier, separate_models=True)
    write_function(
        folder / model_id,
        "Slide Pilot Reader Models " + model_id.rsplit("_", 1)[1],
        model_id,
        data,
        "filter",
        model_pack=True,
    )
    documents.atomic(folder / (identifier + ".py"), code.encode())
    print(
        f"Created {folder.name}/{identifier}.py · {len(code.encode()) / 1048576:.2f} MiB"
    )


def folder_instructions(identifier):
    from webui_match.build import HERE, MATCH_RELEASE, model_id

    print(
        f"Match {MATCH_RELEASE} included. For a small update open {identifier}_update/ in data/packages/.\n"
        f"1. In Admin Panel → Functions, import {model_id(HERE)}.json once. Leave it disabled with Global off. "
        "Skip this step if that exact model ID is installed.\n"
        f"2. Edit the existing chat Pipe. Paste {identifier}_update/{identifier}.py and save. Keep the same ID and Valves.\n"
        f"The original {identifier}.py still contains all models for a single-file update. "
        f"Use {identifier}.json only for a new installation."
    )
    print(
        "Test with Check reader, then Check reader live. For vLLM use MATCH_PROTOCOL=vllm or auto."
    )


def export(root, target, name, identifier):
    payload = json.dumps(
        snapshot(root), separators=(",", ":"), allow_nan=False
    ).encode()
    data = base64.b64encode(zlib.compress(payload, 6)).decode()
    # This inert Filter carries data only. The Pipe parses its one data literal.
    source = (
        '"""\ntitle: Slide Pilot Data\ndescription: Private source library. Leave disabled.\nversion: 1.0.0\n"""\n\n'
        "class Filter:\n    pass\n\nSLIDE_PILOT_LIBRARY = 1\n"
        f'SNAPSHOT = "{data}"\n'
    )
    data_id = identifier + "_data"
    write_function(target.with_name(data_id), name + " Data", data_id, source, "filter")
    write_function(target, name, identifier, function_code("", data_id))
    print(
        f"Import {data_id}.json first and leave it disabled. Install or update the {identifier} Pipe separately. Protect both files."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", action="store_true", help="Use only the bundled synthetic decks"
    )
    parser.add_argument(
        "--folder",
        action="store_true",
        help="Publish a private PDF folder and compact index instead of a Data Function.",
    )
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Update Function files without rebuilding the library. Use the original --id and include --folder for folder libraries.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Also embed the slides using the configured gateway",
    )
    parser.add_argument(
        "--id", help="Unique Function identifier, e.g. slide_pilot_finance"
    )
    parser.add_argument("--name", help="Display name in the model picker")
    parser.add_argument(
        "--refresh",
        type=Path,
        help="Rebuild only the Function code around an existing Slide Pilot .py or .json snapshot.",
    )
    parser.add_argument(
        "--extract",
        type=Path,
        help="Render one slide from a library folder, _data.py or _data.json.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="With --extract, save endpoint sheets and coordinates for one PDF page.",
    )
    parser.add_argument(
        "--deck", help="Exact filename for --extract, including the extension."
    )
    parser.add_argument(
        "--slide", type=int, help="Original slide number for --extract."
    )
    parser.add_argument(
        "--evaluate",
        type=Path,
        help="Measure offline keyword search against a library folder or packaged .py or .json.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        help="CSV with question, expected_deck and expected_slides.",
    )
    args = parser.parse_args()
    if args.trace and not args.extract:
        parser.error(
            "Use --trace with --extract PACKAGE --deck FILENAME --slide NUMBER."
        )
    if args.folder and (args.refresh or args.evaluate or args.extract):
        parser.error("Use --folder when building the library or updating its Pipe.")
    if args.code_only and (
        args.hybrid or args.evaluate or args.extract or args.refresh
    ):
        parser.error("Use --code-only with the existing --id and optional --name.")
    if args.evaluate or args.cases:
        if (
            not args.evaluate
            or not args.cases
            or any(
                (
                    args.sample,
                    args.hybrid,
                    args.refresh,
                    args.name,
                    args.id,
                    args.extract,
                    args.deck,
                    args.slide is not None,
                )
            )
        ):
            parser.error("Use --evaluate PACKAGE --cases CSV together.")
        evaluate_search(args.evaluate, args.cases)
        return
    if args.extract or args.deck is not None or args.slide is not None:
        if (
            args.refresh
            or args.sample
            or args.hybrid
            or args.id
            or args.name
            or not args.extract
            or not args.deck
            or not args.slide
            or args.slide < 1
        ):
            parser.error(
                "Use --extract PACKAGE --deck FILENAME --slide NUMBER together."
            )
        if args.trace:
            location = extract_slide(args.extract, args.deck, args.slide, trace=True)
            print(
                f"Saved measurements to {location}. Keep this directory private. Missing paths are inconclusive."
            )
        else:
            print(
                f"Saved the slide image to {extract_slide(args.extract, args.deck, args.slide)}. Keep this file private."
            )
        return
    if args.refresh:
        if args.sample or args.hybrid or args.id or args.name:
            parser.error("Use --refresh by itself with a packaged Function file.")
        print(
            f"Replace the existing Function code with {refresh(args.refresh)}. Keep this file private."
        )
        return

    import documents

    identifier = args.id or ("slide_pilot_demo" if args.sample else "slide_pilot")
    if not re.fullmatch("[a-z][a-z0-9_]{0,62}", identifier):
        parser.error(
            "Use a short lowercase identifier with letters, digits and underscores."
        )
    root = documents.DATA / "packages"
    if args.code_only:
        write_function(
            root / identifier,
            args.name or "Slide Pilot",
            identifier,
            function_code(folder_id=identifier)
            if args.folder
            else function_code("", identifier + "_data"),
        )
        if args.folder:
            write_update(root / identifier, identifier)
            print("Code only. The existing library was left unchanged.")
            folder_instructions(identifier)
        return
    # Each audience has its own index, including during simultaneous builds.
    documents.DATA = root / "cache" / identifier
    source = Path("examples" if args.sample else "decks")
    if args.sample:
        files = {
            p.name for p in source.iterdir() if p.suffix.lower() in {".pptx", ".pdf"}
        }
        if files != {"flows.pptx", "routing.pptx"}:
            parser.error("Keep only the two supplied sample decks in examples/.")
    documents.build(source, lexical=not args.hybrid)
    publish = export_folder if args.folder else export
    publish(
        documents.DATA,
        root / identifier,
        args.name or ("Slide Pilot Demo" if args.sample else "Slide Pilot"),
        identifier,
    )


if __name__ == "__main__":
    try:
        main()
    except zipfile.BadZipFile:
        raise SystemExit(
            "Invalid PowerPoint file. Wait for all copies to finish and check that each .pptx opens."
        ) from None
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
