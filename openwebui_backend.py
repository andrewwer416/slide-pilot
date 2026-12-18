"""Launch an authenticated Slide Pilot API for the official Open WebUI service."""

import json
import os
import sys
from pathlib import Path


def source_for(root):
    decks = Path("decks")
    if decks.is_dir() and any(
        p.is_file()
        and not p.name.startswith("~$")
        and p.suffix.lower() in {".pptx", ".pdf"}
        for p in decks.iterdir()
    ):
        return decks
    current = root / "index.json"
    if current.exists():
        rows = json.loads(current.read_bytes())["slides"]
        if any(r["deck"] not in {"flows.pptx", "routing.pptx"} for r in rows):
            return None
    return Path("examples")


def launch(port):
    import uvicorn

    root = Path(os.environ.get("SLIDE_DATA", "data")).resolve()
    source = source_for(root)
    # Select the data directory before importing documents or engine.
    if source is not None:
        os.environ["SLIDE_DATA"] = str(root / "openwebui")
    import documents
    from api import create_app

    if source is not None:
        print(f"Preparing slides from {source}/", flush=True)
        try:
            documents.build(source)
        except (RuntimeError, ValueError) as exc:
            if not str(exc).startswith(
                (
                    "EMBED ",
                    "EMBED_",
                    "Set EMBED_",
                    "IMAGE_EMBED",
                    "Embedding",
                    "Expected one vector",
                )
            ):
                raise
            print(
                "Nemotron unavailable. Check EMBED_BASE, EMBED_MODEL, EMBED_STYLE and access. Using keyword search.",
                flush=True,
            )
            documents.build(source, lexical=True)
    target = "http://127.0.0.1:" + os.getenv("SLIDE_UI_PORT", "3030")
    print(f"Open WebUI: {target}", flush=True)
    uvicorn.run(create_app(target), host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    port = int(os.getenv("SLIDE_API_PORT", "8789"))
    if sys.argv[1:] == ["health"]:
        from urllib.request import Request, urlopen

        req = Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer " + os.environ["PILOT_KEY"]},
        )
        with urlopen(req, timeout=3) as response:
            sys.exit(0 if response.status == 200 else 1)
    launch(port)
