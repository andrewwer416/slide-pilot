"""Build a self-contained Open WebUI Function from the selected decks."""

import argparse
import base64
import csv
import io
import json
import re
import tempfile
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def snapshot(root):
    from PIL import Image

    index = json.loads((root / "index.json").read_bytes())
    config = index.get("config") or {}
    result = {
        "style": config.get("style"),
        "dimensions": 0,
        "slides": [],
        "images": {},
        "vectors": {},
    }
    for row in index["slides"]:
        item = {k: row[k] for k in ("deck", "slide", "text", "revision")}
        if row.get("title"):
            item["title"] = row["title"]
        image_id = f"{row['revision']}-{row['slide']}"
        if row.get("detail_path"):
            image_id += "-detail"
            item["detail"] = True
        if image_id not in result["images"]:
            # Keep just one lossless image per slide, even in detail packages.
            with Image.open(root / (row.get("detail_path") or row["path"])) as im:
                buffer = io.BytesIO()
                im.save(buffer, "WEBP", lossless=True, method=3)
                result["images"][image_id] = base64.b64encode(
                    buffer.getvalue()
                ).decode()
        item["image"] = image_id
        if config:
            item["vectors"] = row["vectors"]
            if "image_vector" in row:
                item["image_vector"] = row["image_vector"]
            for key in item["vectors"] + (
                [row["image_vector"]] if "image_vector" in row else []
            ):
                vector = json.loads((root / "vectors" / (key + ".json")).read_bytes())
                if result["dimensions"] not in (0, len(vector)):
                    raise ValueError(
                        "Mixed embedding dimensions. Reindex with one model."
                    )
                result["dimensions"] = len(vector)
                result["vectors"][key] = vector
        result["slides"].append(item)
    if not result["slides"]:
        raise ValueError("No slides to package.")
    return result


def function_code(data):
    template = (HERE / "pipe.py").read_text()
    # Inline the shared, reviewed Python source. Deck contents only enter a base64 literal.
    start = template.index("from slide_core import")
    end = template.index("# The packager", start)
    code = (
        template[:start]
        + (HERE / "slide_core.py").read_text()
        + "\n\n"
        + template[end:]
    )
    if code.count('SNAPSHOT = ""') != 1:
        raise ValueError("Missing snapshot placeholder")
    code = code.replace('SNAPSHOT = ""', f'SNAPSHOT = "{data}"')
    compile(code, "slide_pilot.py", "exec")
    return code


def snapshot_literal(source):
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
            and bundle[0].get("type") == "pipe"
            and isinstance(bundle[0].get("content"), str)
        ):
            raise ValueError("Expected a single Slide Pilot Function package.")
        original = bundle[0]["content"]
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
    raw = base64.b64decode(snapshot_literal(source), validate=True)
    return json.loads(zlib.decompress(raw))


def extract_slide(source, deck, slide):
    """Copy the exact lossless image into a new private file next to the package."""
    library = read_library(source)
    matches = [
        row
        for row in library["slides"]
        if row["deck"].casefold() == deck.casefold() and row["slide"] == slide
    ]
    if len(matches) != 1:
        raise ValueError("Select an exact deck filename and one visible slide number.")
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
    data = snapshot_literal(source)
    code = function_code(data)
    output = source.with_suffix(".updated.py")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        f.write(code.encode())
    Path(f.name).replace(output)
    return output


def export(root, target, name, identifier):
    import documents

    payload = json.dumps(
        snapshot(root), separators=(",", ":"), allow_nan=False
    ).encode()
    code = function_code(base64.b64encode(zlib.compress(payload, 6)).decode())
    obj = {
        "id": identifier,
        "name": name,
        "type": "pipe",
        "is_active": False,
        "is_global": False,
        "meta": {
            "description": "Ask about prepared PowerPoint and PDF slides with visual citations."
        },
        "content": code,
        "created_at": 0,
        "updated_at": 0,
    }
    documents.write_json(target.with_suffix(".json"), [obj])
    documents.atomic(target.with_suffix(".py"), code.encode())
    print(
        f"Import {target.name}.json in Admin > Functions. Treat the entire file as sensitive."
    )
    print(
        f"Size {target.with_suffix('.json').stat().st_size / 1048576:.2f} MiB. The .py file is for review and editor updates."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", action="store_true", help="Use only the bundled synthetic decks"
    )
    parser.add_argument(
        "--detail",
        nargs="?",
        const="*",
        metavar="FILENAME",
        help="Store a 4800px render for High detail retries, optionally for only one named deck or PDF.",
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
        help="Export one stored image from a .py or .json for a direct chat comparison.",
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
        help="Measure offline keyword search against a packaged .py or .json.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        help="CSV with question, expected_deck and expected_slides.",
    )
    args = parser.parse_args()
    if args.detail is not None and (
        not args.detail or args.refresh or args.extract or args.evaluate
    ):
        parser.error("--detail requires packaging from source files.")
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
        print(
            f"Saved the stored image to {extract_slide(args.extract, args.deck, args.slide)}. Keep this file private."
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
    # Each audience has its own index, including during simultaneous builds.
    documents.DATA = root / "cache" / identifier
    source = Path("examples" if args.sample else "decks")
    if args.sample:
        files = {
            p.name for p in source.iterdir() if p.suffix.lower() in {".pptx", ".pdf"}
        }
        if files != {"flows.pptx", "routing.pptx"}:
            parser.error("Keep only the two supplied sample decks in examples/.")
    documents.build(source, lexical=not args.hybrid, detail=args.detail)
    export(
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
