"""Build a self-contained Open WebUI Function from the selected decks."""

import argparse
import base64
import io
import json
import re
import zipfile
import zlib
from pathlib import Path

from PIL import Image

import documents

HERE = Path(__file__).resolve().parent


def snapshot(root):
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


def export(root, target, name, identifier):
    library = snapshot(root)
    diagrams = [s["diagram"] for s in library["slides"] if "diagram" in s]
    if diagrams:
        bars = sum(d.get("bars", 0) for d in diagrams)
        positions = sum(len(d.get("landings", [])) for d in diagrams)
        print(f"PowerPoint geometry · Bars {bars} · Bar positions {positions}")
    payload = json.dumps(library, separators=(",", ":"), allow_nan=False).encode()
    del library
    data = base64.b64encode(zlib.compress(payload, 6)).decode()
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
        "--hybrid",
        action="store_true",
        help="Also embed the slides using the configured gateway",
    )
    parser.add_argument(
        "--id", help="Unique Function identifier, e.g. slide_pilot_finance"
    )
    parser.add_argument("--name", help="Display name in the model picker")
    args = parser.parse_args()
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
