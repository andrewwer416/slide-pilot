"""Build a self-contained Open WebUI Function from the selected decks."""

import argparse
import base64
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
        item = {k: row[k] for k in ("deck", "slide", "text", "boxes", "revision")}
        if "diagram" in row:
            item["diagram"] = row["diagram"]
        image_id = f"{row['revision']}-{row['slide']}"
        if image_id not in result["images"]:
            with Image.open(root / row["path"]) as im:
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


def reader_code():
    """Inline the same inspection code without any local data or configuration."""
    source = (HERE / "reader.py").read_text()
    reader = source[source.index("def extract_library(") :]
    base = function_code("").replace(
        "title: Slide Pilot\n", "title: Slide Pilot Reader\n", 1
    )
    code = base + "\n\nSlidePilot = Pipe\n\n\n" + reader
    compile(code, "slide_pilot_reader.py", "exec")
    return code


def refresh(source):
    """Reuse only the data literal. Never run or import the old Function."""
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
    code = function_code(data)
    output = source.with_suffix(".updated.py")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        f.write(code.encode())
    Path(f.name).replace(output)
    return output


def export(root, target, name, identifier):
    payload = json.dumps(
        snapshot(root), separators=(",", ":"), allow_nan=False
    ).encode()
    code = function_code(base64.b64encode(zlib.compress(payload, 6)).decode())
    write_package(target, name, identifier, code)


def write_package(target, name, identifier, code):
    target.parent.mkdir(parents=True, exist_ok=True)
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
    for suffix, content in [
        (".json", json.dumps([obj], ensure_ascii=False)),
        (".py", code),
    ]:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
            f.write(content.encode())
        Path(f.name).replace(target.with_suffix(suffix))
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
        "--reader",
        action="store_true",
        help="Build a small Reader for an existing active Slide Pilot Function.",
    )
    args = parser.parse_args()
    if args.reader:
        if args.sample or args.hybrid or args.refresh or args.id or args.name:
            parser.error("Use --reader by itself.")
        write_package(
            Path("data/reader/slide_pilot_reader"),
            "Slide Pilot Reader",
            "slide_pilot_reader",
            reader_code(),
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
    documents.build(source, lexical=not args.hybrid)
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
