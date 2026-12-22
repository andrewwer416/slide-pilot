"""Exercise the released Function as imported, against offline example observations.

Use an isolated interpreter with the normal WebUI image libraries. No standalone
reader, CLI, Open WebUI, GPU, Docker, secret, HTTP server or model is used.
"""

import __future__

import argparse
import asyncio
import builtins
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace


def digest(b):
    return hashlib.sha256(b).hexdigest()


def imported(path):
    [f] = json.loads(path.read_bytes())
    assert not f["is_global"] and not f["is_active"] and f["type"] == "pipe"
    assert f["id"] == "slide_pilot_vision_match"
    assert not any(
        k in f["content"]
        for k in (
            "from match_reader",
            "from slide_lab",
            "from slide_core",
            "import match_reader",
            "requirements:",
            "pip install",
            "sys.path.insert",
            "sys.path.append",
            "subprocess.",
        )
    )
    m = ModuleType("function_" + f["id"])
    sys.modules[m.__name__] = m
    # Simulate the WebUI plugin loader including the removal of its temporary
    # module. Reader modules initialize lazily after the loader has returned.
    flags = __future__.annotations.compiler_flag
    try:
        exec(compile(f["content"], m.__name__ + ".py", "exec", flags=flags), vars(m))
        m.Pipe()
    finally:
        del sys.modules[m.__name__]
    assert m.FOLDER_ID == "slide_pilot_vision" and not m.DATA_ID and not m.SNAPSHOT
    assert m.Pipe.Valves.model_json_schema()["properties"]["LIBRARY_DIR"]
    return m


def library(folder, src, rec):
    import pypdfium2 as pdf

    raw = (src / rec["file"]).read_bytes()
    key = digest(raw)
    assert key == rec["pdf"]
    (folder / (key + ".pdf")).write_bytes(raw)
    with pdf.PdfDocument(raw) as document:
        pages = len(document)
    slides = [
        dict(deck=rec["deck"], slide=i, page=i, text="", source=key, revision=key)
        for i in range(1, pages + 1)
    ]
    index = dict(
        format="pdf-folder-v1",
        id="slide_pilot_vision",
        sources={key: len(raw)},
        slides=slides,
        style=None,
        vectors={},
        dimensions=0,
    )
    (folder / "library.json").write_text(json.dumps(index))


class Case:
    def __init__(self, m, folder, src, filename, protocol):
        self.folder, self.m = folder, m
        self.rec = rec = json.loads((src / (filename + ".json")).read_bytes())
        self.events = list(rec.get("selection", ())) + list(rec["events"])
        self.called = 0
        self.errors = []
        self.protocol = protocol
        self.who = dict(id="test-user", role="admin")
        self.model = model = rec["model"]
        self.request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(MODELS={model: dict(id=model)}))
        )
        self.chat = m.Pipe()
        self.chat.valves = m.Pipe.Valves(
            ALLOWED_USERS="test-user",
            LIBRARY_DIR=str(folder),
            VISION_MODEL=model,
            MATCH_PROTOCOL=protocol,
        )
        library(folder, src, rec)
        for name in (
            "open_webui",
            "open_webui.utils",
            "open_webui.utils.chat",
            "open_webui.models",
            "open_webui.models.users",
        ):
            sys.modules[name] = ModuleType(name)

        async def get_user_by_id(identity):
            assert identity == "test-user"
            return self.who

        sys.modules["open_webui.models.users"].Users = SimpleNamespace(
            get_user_by_id=get_user_by_id
        )
        sys.modules["open_webui.utils.chat"].generate_chat_completion = self.generate

    async def generate(self, request, payload, user):
        try:
            assert request is self.request and user is self.who
            assert payload["model"] == self.model and payload.pop("stream") is False
            event = self.events[self.called]
            if self.protocol == "llama":
                assert digest(json.dumps(payload).encode()) == event["request"], event[
                    "stage"
                ]
            else:
                import base64

                views = [
                    digest(base64.b64decode(item["image_url"]["url"].split(",", 1)[1]))
                    for item in payload["messages"][-1]["content"]
                    if item["type"] == "image_url"
                ]
                assert views == event["images"]
                if self.protocol == "vllm":
                    assert payload["structured_outputs"]["grammar"].startswith(
                        "root ::= "
                    )
                else:
                    assert payload["response_format"] == {"type": "json_object"}
            self.called += 1
            return dict(
                choices=[
                    dict(
                        message=dict(content=event["text"]),
                        finish_reason=event["finish"],
                    )
                ]
            )
        except Exception as exc:
            self.errors.append(repr(exc))
            raise

    async def ask(self, text, user=None, task=None):
        return await self.chat.pipe(
            {
                "model": "slide_pilot_vision_match",
                "messages": [{"role": "user", "content": text}],
            },
            self.who if user is None else user,
            self.request,
            task,
        )

    async def controls(self):
        for command in ("Check reader", "Check library", self.rec["question"]):
            assert (
                "denied"
                in (await self.ask(command, {"id": "other", "role": "admin"})).lower()
            )
        assert (
            "denied"
            in (await self.ask("Check reader", dict(self.who, role="user"))).lower()
        )
        assert await self.ask(self.rec["question"], task="title") == ""
        assert self.chat.library_cache is None
        assert "Library OK" in await self.ask("Check library")
        status = await self.ask("Check reader")
        print(status, flush=True)
        assert "RC8 · Ready" in status
        assert self.rec["deck"] in await self.ask("List decks")
        v = self.chat.valves
        v.LIBRARY_ID = "another_folder"
        assert "Wrong library format or ID" in await self.ask(self.rec["question"])
        v.LIBRARY_ID = "slide_pilot_vision"
        v.RENDER_URL = "https://invalid.invalid"
        assert "Clear RENDER_URL" in await self.ask(self.rec["question"])
        v.RENDER_URL = ""
        v.VISION_MODEL = "unknown"
        assert "not found" in await self.ask(self.rec["question"])
        v.VISION_MODEL = self.model
        assert not self.called and not self.errors

    async def read(self):
        text = await self.ask(self.rec["question"])
        print(
            self.model,
            self.protocol,
            self.called,
            "observations",
            text[:440],
            self.errors,
            flush=True,
        )
        assert not self.errors and self.called == len(self.events)
        expected = (
            ["| Pine | Nevada |", "| Birch | Maine |", " · 2"]
            if self.model == "inkling"
            else ["| Pine | Mesa |", "| Larch | No complete route |", " · 5"]
        )
        assert all(
            e in text for e in expected + ["Slide Pilot Match RC8", "High effort"]
        )
        assert self.m._SP_FOLDER.get() is None


async def run(opts):
    # Fail even if an unrelated installation has made these imports available.
    normal = builtins.__import__

    def restricted(name, *args, **kwargs):
        if name.split(".")[0] in {
            "match_reader",
            "match_study",
            "slide_core",
            "slide_lab",
        }:
            raise AssertionError("Unexpected external dependency " + name)
        return normal(name, *args, **kwargs)

    builtins.__import__ = restricted
    try:
        m = imported(opts.function)
        for filename in ("inkling-ForestFlat-2", "muse-Workshop"):
            with tempfile.TemporaryDirectory() as place:
                folder = Path(place).resolve()
                if opts.assets:
                    for name in m._SP_ASSETS:
                        (folder / ("match-rc8-" + name)).write_bytes(
                            (opts.assets / name).read_bytes()
                        )
                t = time.monotonic()
                case = Case(m, folder, opts.examples, filename, opts.protocol)
                await case.controls()
                await case.read()
                print(
                    "Passed",
                    filename,
                    round(time.monotonic() - t, 1),
                    "seconds",
                    flush=True,
                )
    finally:
        builtins.__import__ = normal


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("function", type=Path)
    cli.add_argument("examples", type=Path)
    cli.add_argument("--assets", type=Path)
    cli.add_argument("--protocol", choices=("llama", "vllm", "openai"), default="llama")
    asyncio.run(run(cli.parse_args()))
