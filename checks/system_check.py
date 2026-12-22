"""Check an installed reader in isolation using only example recordings.

This test never starts a model. A temporary local HTTP listener answers
requests only if they match the saved inputs, including the exact PNG crops.
Start from outside the checkout using a test environment with the wheel and
its MCP extra installed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CASES = {
    "inkling": ("inkling-ForestFlat-2", 2, "Nevada", "Birch", "Maine"),
    "glimmer": ("muse-Workshop", 5, "Mesa", "Larch", "No complete route"),
}


@contextlib.contextmanager
def observed(record):
    events = list(record.get("selection", [])) + list(record["events"])
    nonce = secrets.token_hex(18)
    errors = []

    class Reply(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass

        def do_POST(self):
            if (
                self.path != "/v1/chat/completions"
                or self.headers.get("Authorization") != "Bearer " + nonce
            ):
                self.send_error(403)
                return
            n = int(self.headers.get("Content-Length", "0"))
            if n > 10_000_000 or n < 1:
                self.send_error(400)
                return
            body = self.rfile.read(n)
            if not events or hashlib.sha256(body).hexdigest() != events[0]["request"]:
                errors.append("Unexpected model request")
                self.send_error(422)
                return
            event = events.pop(0)
            response = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": event["text"]},
                            "finish_reason": event["finish"],
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with HTTPServer(("127.0.0.1", 0), Reply) as listener:
        worker = threading.Thread(
            target=listener.serve_forever, kwargs={"poll_interval": 0.05}
        )
        worker.start()
        try:
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("SLIDE_MATCH_", "PYTHONPATH"))
            }
            env.update(
                SLIDE_MATCH_URL=f"http://127.0.0.1:{listener.server_port}/v1/chat/completions",
                SLIDE_MATCH_TOKEN=nonce,
                PYTHONNOUSERSITE="1",
            )
            yield env
            if events or errors:
                raise AssertionError((len(events), errors))
        finally:
            listener.shutdown()
            worker.join()


def check_answer(reader, text):
    _, number, pine, other, target = CASES[reader]
    for part in [
        " · " + str(number),
        "| Pine | " + pine + " |",
        "| " + other + " | " + target + " |",
    ]:
        if part not in text:
            raise AssertionError(
                "Missing expected evidence " + part + " in " + text[:260]
            )


def run_cli(reader, cli, file, data, env):
    with tempfile.TemporaryDirectory() as place:
        folder = Path(place)
        evidence, report = folder / "trace.json", folder / "report.html"
        args = [
            str(cli),
            "--reader",
            reader,
            "read",
            str(file),
            data["question"],
            "--json",
            str(evidence),
            "--html",
            str(report),
        ]
        res = subprocess.run(
            args,
            check=True,
            env=env,
            cwd=place,
            text=True,
            stdout=subprocess.PIPE,
            timeout=120,
        )
        check_answer(reader, res.stdout)
        trace = json.loads(evidence.read_bytes())
        assert trace["slide"] == CASES[reader][1] and not trace.get("trial")
        assert len(trace["events"]) == len(data["events"])
        assert len(trace.get("selection", [])) == len(data.get("selection", []))
        html = report.read_text(encoding="utf-8")
        assert "<canvas" in html and "visual_steps" not in trace
        gallery = json.loads(
            html.split('id="data" type="application/json">')[1].split("</script>")[0]
        )
        steps = gallery[0]["results"][0]["steps"]
        recorded = data.get("selection", []) + data["events"]
        assert len(steps) == len(recorded)
        import base64

        for actual, original in zip(steps, recorded, strict=True):
            assert actual["response"] == original["text"]
            assert [
                hashlib.sha256(base64.b64decode(url.split(",")[1])).hexdigest()
                for url in actual["images"]
            ] == original["images"]
        assert all(
            nonce not in f.read_text(encoding="utf-8")
            for nonce in [env["SLIDE_MATCH_TOKEN"], env["SLIDE_MATCH_URL"]]
            for f in [evidence, report]
        )
        assert not (report.stat().st_mode & 0o077 or evidence.stat().st_mode & 0o077)
        failure = subprocess.run(
            args, env=env, cwd=place, text=True, capture_output=True, timeout=20
        )
        assert failure.returncode and "already exists" in failure.stderr


async def run_mcp(reader, cli, file, data, env):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=str(cli), args=["--reader", reader, "mcp", str(file)], env=env
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        opened = await client.initialize()
        assert (
            "diagram_matches" in opened.instructions
            and "Python" not in opened.instructions
        )
        names = {k.name for k in (await client.list_tools()).tools}
        assert names == {
            "pages",
            "open_slide",
            "slide_text",
            "crop",
            "recall",
            "isolate_strokes",
            "diagram_matches",
            "find_diagram",
            "inspect_match",
            "review_diagram",
            "trace_regions",
        }, names

        async def call(method, **payload):
            reply = await client.call_tool(method, payload)
            if reply.isError:
                raise AssertionError(reply.content[0].text)
            return reply.content

        listing = await call("pages")
        assert file.name in listing[0].text
        if data.get("selection"):
            info = await call("find_diagram", document=1, question=data["question"])
        else:
            info = await call("open_slide", document=1, slide=CASES[reader][1])
        assert "Session 1." in info[0].text
        await call("crop", session=1, view=0, left=10, top=20, right=90, bottom=70)
        overlay = await call("isolate_strokes", session=1, view=1)
        assert overlay[-1].type == "image"
        await call("recall", session=1, views=[0, 2])
        result = await call("diagram_matches", session=1, question=data["question"])
        text = result[0].text
        check_answer(reader, text)
        rows = [row for row in text.splitlines() if row.startswith("| ")][1:]
        coverage = await call("review_diagram", session=1)
        brief = json.loads(coverage[0].text.split("\n", 1)[1])
        assert len(brief["rows"]) == len(rows)
        assert all(
            v["evidence"] in ("traced", "no complete route") for v in brief["rows"]
        )
        pine = next(v for v in brief["sites"] if v["name"] == "Pine")
        zoom = await call("review_diagram", session=1, site=pine["site"])
        assert json.loads(zoom[0].text)["name"] == "Pine"
        assert zoom[1].type == "image"
        assert (
            await client.call_tool("review_diagram", {"session": 1, "site": 8000})
        ).isError
        for i in range(1, len(rows) + 1):
            pics = await call("inspect_match", session=1, row=i)
            assert len(pics) >= 2 and all(p.type == "image" for p in pics[1:])
        close = await call("inspect_match", session=1, row=1, at_percent=63)
        assert "63%" in close[0].text and close[-1].type == "image"
        # Editing the exploratory positions must leave the answer untouched.
        hint = await call("trace_regions", session=1)
        assert hint[-1].type == "image"
        boxes = [[5, 7, 21, 24], [72, 58, 91, 75]]
        probe = await call("trace_regions", session=1, boxes=boxes)
        trial = json.loads(probe[0].text.split("\n", 1)[1])
        assert set(trial["subjects"]) == {"1", "2"}
        change = await call(
            "trace_regions", session=1, replace_site=2, boxes=[[42, 52, 57, 74]]
        )
        other = json.loads(change[0].text.split("\n", 1)[1])
        assert other["subjects"]["1"] == trial["subjects"]["1"]
        assert other["subjects"]["2"] != trial["subjects"]["2"]
        assert (
            await client.call_tool(
                "trace_regions", {"session": 1, "boxes": [[0, 0, 10, 20]]}
            )
        ).isError
        assert (await call("review_diagram", session=1))[0].text == coverage[0].text
        assert (
            await client.call_tool(
                "inspect_match", {"session": 1, "row": 1, "at_percent": 103}
            )
        ).isError
        assert (
            await client.call_tool("open_slide", {"document": 2, "slide": 1})
        ).isError
        assert (
            await client.call_tool(
                "diagram_matches",
                {"session": 1, "question": "Match the trees to cities on slide 23"},
            )
        ).isError
        assert (
            await client.call_tool("inspect_match", {"session": 1, "row": 1})
        ).isError
        assert (await client.call_tool("review_diagram", {"session": 1})).isError
        assert (
            await client.call_tool("trace_regions", {"session": 1, "row": 1})
        ).isError


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("examples", type=Path)
    cmd.add_argument("--mode", choices=["cli", "mcp", "both"], default="both")
    args = cmd.parse_args()
    exe = Path(sys.executable).parent / "slide-match"
    if not exe.is_file():
        raise RuntimeError("Use the Python environment where the reader is installed.")
    for reader, (name, *_) in CASES.items():
        record = json.loads((args.examples / (name + ".json")).read_bytes())
        source = (args.examples / record["file"]).resolve()
        assert source.parent == args.examples.resolve()
        assert hashlib.sha256(source.read_bytes()).hexdigest() == record["pdf"]
        for mode in ["cli", "mcp"]:
            if mode != args.mode and args.mode != "both":
                continue
            with observed(record) as settings:
                if mode == "mcp":
                    asyncio.run(
                        asyncio.wait_for(
                            run_mcp(reader, exe, source, record, settings), 120
                        )
                    )
                else:
                    run_cli(reader, exe, source, record, settings)
            print(reader, mode, "passed using recorded responses", flush=True)


if __name__ == "__main__":
    main()
