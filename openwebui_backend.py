"""Launch an authenticated Slide Pilot API for the official Open WebUI service."""

import asyncio
import json
import os
import socket
import sys
from ipaddress import IPv4Address
from pathlib import Path


def ui_url():
    return f"http://{os.getenv('SLIDE_UI_HOST', '127.0.0.1')}:{os.getenv('SLIDE_UI_PORT', '3030')}"


def check_ui_host():
    host = os.getenv("SLIDE_UI_HOST", "127.0.0.1")
    try:
        ip = IPv4Address(host)
        if ip.is_unspecified or ip.is_multicast or host == "255.255.255.255":
            raise ValueError
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, 0))
    except (ValueError, OSError):
        sys.exit(
            f"Cannot bind SLIDE_UI_HOST={host!r}. Choose a single IPv4 address "
            "from 'ip -br -4 addr show up' on the Docker host, without the /prefix."
        )
    if not ip.is_loopback:
        print(
            f"Open WebUI will listen on {ui_url()} over plain HTTP. Use only on a trusted network.",
            file=sys.stderr,
        )


def data_owner():
    # Resolve bind mount ownership inside the container, including rootless UID mappings.
    data = Path("data")
    st = data.stat()
    for child in (data / "openwebui", data / "index.json"):
        try:
            st = child.stat()
            break
        except (FileNotFoundError, PermissionError):
            continue
    return f"{st.st_uid}:{st.st_gid}"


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
    from models import ModelError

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
                "Nemotron unavailable. "
                + (
                    str(exc)
                    if isinstance(exc, ModelError)
                    else "Check EMBED_BASE, EMBED_MODEL and EMBED_STYLE."
                )
                + " Using keyword search.",
                flush=True,
            )
            documents.build(source, lexical=True)
    target = ui_url()
    print(f"Open WebUI: {target}", flush=True)
    from webui_link import listeners

    async def serve():
        config = uvicorn.Config(
            create_app(target), host="127.0.0.1", port=port, access_log=False
        )
        unix, tcp = await listeners(webui=False)
        async with unix, tcp:
            await uvicorn.Server(config).serve()

    asyncio.run(serve())


if __name__ == "__main__":
    if sys.argv[1:] == ["preflight"]:
        check_ui_host()
        print(data_owner())
        sys.exit(0)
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
