"""Bridge two fixed local services across Open WebUI's isolated network namespace.

Only the two containers mount this socket volume. Neither relay takes a target
from a request. The browser connection (including WebSocket upgrades) goes to
Open WebUI, and the model connection goes to Slide Pilot's authenticated API.
"""

import asyncio
import os
import socket
import sys
from functools import partial
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path("/run/slide-link")


async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def forward(connect, reader, writer):
    peer = None
    try:
        incoming, peer = await connect()
        await asyncio.gather(copy(reader, peer), copy(incoming, writer))
    except OSError:
        # A browser can close a connection or the other service can restart.
        pass
    finally:
        if peer:
            peer.close()
        writer.close()


async def listeners(*, webui):
    api = ROOT / "api.sock"
    ui = ROOT / "ui.sock"
    api_port = int(os.getenv("SLIDE_API_PORT", "8789"))
    ui_port = int(os.getenv("SLIDE_UI_PORT", "3030"))
    if webui:
        # The backend runs as the owner of its bind mount. Only the two
        # services have access to this dedicated, non-host socket directory.
        ROOT.chmod(0o1777)
        own, other = ui, api
        local_port, bind_host, bind_port = ui_port, "127.0.0.1", api_port
    else:
        own, other = api, ui
        local_port, bind_host, bind_port = (
            api_port,
            os.getenv("SLIDE_UI_HOST", "127.0.0.1"),
            ui_port,
        )

    local = partial(asyncio.open_connection, "127.0.0.1", local_port)
    remote = partial(asyncio.open_unix_connection, str(other))
    unix = await asyncio.start_unix_server(partial(forward, local), path=str(own))
    own.chmod(0o666)
    tcp = await asyncio.start_server(partial(forward, remote), bind_host, bind_port)
    return unix, tcp


async def serve():
    unix, tcp = await listeners(webui=True)
    async with unix, tcp:
        await asyncio.gather(unix.serve_forever(), tcp.serve_forever())


def verify_privacy():
    """Inspect the running UI locally. Never contact an external test host."""
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        sys.exit("Open WebUI has a network interface other than loopback.")
    if os.getenv("OFFLINE_MODE") != "true" or any(
        os.getenv(flag) != "false"
        for flag in (
            "ENABLE_VERSION_UPDATE_CHECK",
            "ENABLE_OTEL",
            "ANONYMIZED_TELEMETRY",
        )
    ):
        sys.exit("Open WebUI privacy settings are missing. Rerun the launcher.")
    conn = HTTPConnection("127.0.0.1", int(os.environ["PORT"]), timeout=5)
    try:
        conn.request("GET", "/")
        response = conn.getresponse()
        policy = response.getheader("Content-Security-Policy", "")
        if (
            response.status != 200
            or not policy
            or policy != os.getenv("CONTENT_SECURITY_POLICY")
        ):
            sys.exit("Could not verify Open WebUI's browser content policy.")
    finally:
        conn.close()
    print(
        "Open WebUI privacy check passed. Loopback only, telemetry disabled, browser policy active."
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["privacy"]:
        verify_privacy()
    else:
        asyncio.run(serve())
