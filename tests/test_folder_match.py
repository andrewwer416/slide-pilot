"""Folder upgrade and authenticated vision transport regression tests."""

import __future__

import asyncio
import base64
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

import documents
import package_model
import pipe
from webui_match import build
from webui_match.reader.gateway import Gateway, ReaderError, Settings


def reply(text='{"color":"blue"}', finish="stop"):
    return dict(choices=[dict(message=dict(content=text), finish_reason=finish)])


def thin_diagram():
    """Adjacent names with individual glyph bounds and six narrow paths."""
    marks = ["0.03 0.09 0.2 rg 0.15 0.31 0.5 RG 0.42 w"]
    for x, item, dx, dest, offset in (
        (140, "Greenhouse", 98, "3&4", 31),
        (455, "Clover", 51, "Lot 6", 40),
        (575, "Orchid", 52, "Lane", 39),
        (869, "Lake View", 82, "Gate", 38),
        (1180, "Sunrise", 60, "Post", 35),
        (1450, "River", 41, "Dock", 39),
    ):
        marks.extend(
            [
                f"BT /F1 35 Tf {x - dx} 715 Td ({item}) Tj ET",
                f"BT /F1 35 Tf {x - offset} 165 Td ({dest}) Tj ET",
                f"{x} 703 m {x} 202 l S",
            ]
        )
    stream = "\n".join(marks).encode()
    result = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1680 945] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ):
        offsets.append(len(result))
        result += b"%d 0 obj\n" % len(offsets) + obj + b"\nendobj\n"
    start = len(result)
    result += b"xref\n0 6\n0000000000 65535 f \n"
    for pos in offsets:
        result += b"%010d 00000 n \n" % pos
    result += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start
    return bytes(result)


class TransportTests(unittest.IsolatedAsyncioTestCase):
    def gateway(
        self,
        generate,
        protocol="auto",
        profile="muse",
        *,
        limit=32768,
        initial=0,
        effort="xhigh",
    ):
        return Gateway(
            "registered",
            profile,
            protocol,
            generate,
            pipe.provider_failure,
            settings=Settings(pipe.vision_options(effort, limit), initial),
        )

    async def test_match_observations_follow_valves_independent_of_profile(self):
        for profile in ("muse", "inkling"):
            for effort in ("low", "medium", "high", "xhigh"):
                send = AsyncMock(side_effect=[reply('{"view":1}'), reply("B")])
                client = self.gateway(send, "vllm", profile, limit=50000, effort=effort)
                for stage, tokens in (("select", 30), ("direction", 16)):
                    original = dict(model="registered", stream=False, max_tokens=tokens)
                    await client.observe(original, '"1"', stage)
                    payload = send.await_args.args[0]
                    self.assertEqual(payload["reasoning_effort"], effort)
                    self.assertEqual(payload["max_tokens"], 50000)
                    self.assertNotIn("max_completion_tokens", payload)
                    self.assertEqual(original["max_tokens"], tokens)
                    self.assertNotIn("reasoning_effort", original)

    async def test_delegate_to_open_webui_omits_settings_in_all_protocols(self):
        for protocol in ("auto", "llama", "vllm", "openai"):
            send = AsyncMock(return_value=reply())
            client = self.gateway(
                send, protocol, limit=0, initial=512, effort="Open WebUI"
            )
            await client.probe()
            payload = send.await_args.args[0]
            for key in (
                "temperature",
                "seed",
                "max_tokens",
                "max_completion_tokens",
                "reasoning_effort",
                "chat_template_kwargs",
            ):
                self.assertNotIn(key, payload)
            self.assertIn("max_tokens=Open WebUI", client.settings.describe())

    async def test_retry_only_the_interrupted_request_and_never_accept_cutoff_json(
        self,
    ):
        budgets = []

        async def send(payload):
            budgets.append(payload["max_tokens"])
            self.assertEqual(payload["reasoning_effort"], "xhigh")
            self.assertEqual(payload["model"], "registered")
            self.assertEqual(payload["messages"], [{"content": "test image"}])
            self.assertIn("structured_outputs", payload)
            payload["messages"].clear()
            if len(budgets) == 1:
                return reply('{"view":1}', "length")
            if len(budgets) == 2:
                return reply('{"view":2}')
            return reply("A", "length")

        client = self.gateway(send, initial=4096, limit=65536)
        base = dict(
            model="registered",
            stream=False,
            max_tokens=30,
            messages=[dict(content="test image")],
        )
        result = await client.observe(base, '"1" | "2"', "select")
        self.assertEqual(json.loads(result), {"view": 2})
        with self.assertRaisesRegex(ReaderError, "token limit"):
            await client.observe(base, '"A" | "B"', "direction")
        self.assertEqual(budgets, [4096, 65536, 65536])
        self.assertEqual(client.calls, 3)
        self.assertEqual(len(base["messages"]), 1)
        self.assertEqual(base["max_tokens"], 30)

    async def test_truncation_limit_and_redacted_usage(self):
        for cap, initial, budget in (
            (0, 0, [None]),
            (0, 64, [None]),
            (96, 256, [96]),
            (2048, 2048, [2048]),
            (10000, 1024, [1024, 10000]),
            (131072, 0, [131072]),
            (150000, 64000, [64000, 150000]),
        ):
            with self.subTest(cap=cap):
                data = reply("PRIVATE", "length")
                data["choices"][0]["message"]["reasoning"] = "PRIVATE"
                data["usage"] = dict(
                    completion_tokens=91,
                    completion_tokens_details=dict(
                        reasoning_tokens=89, private="PRIVATE"
                    ),
                )
                send = AsyncMock(return_value=data)
                with self.assertRaisesRegex(ReaderError, "token limit") as exc:
                    await self.gateway(send, limit=cap, initial=initial).probe()
                self.assertEqual(
                    [call.args[0].get("max_tokens") for call in send.await_args_list],
                    budget,
                )
                self.assertIn(
                    f"requested {budget[-1]}" if cap else "server default",
                    str(exc.exception),
                )
                self.assertIn("completion_tokens=91", str(exc.exception))
                self.assertIn("reasoning_tokens=89", str(exc.exception))
                self.assertNotIn("PRIVATE", str(exc.exception))
                self.assertIn("VISION_MAX_TOKENS", str(exc.exception))
        data["usage"] = dict(
            completion_tokens="PRIVATE",
            completion_tokens_details={"reasoning_tokens": True},
        )
        with self.assertRaisesRegex(ReaderError, "token limit") as exc:
            await self.gateway(AsyncMock(return_value=data)).probe()
        for field in ("PRIVATE", "completion_tokens=", "reasoning_tokens="):
            self.assertNotIn(field, str(exc.exception))

    async def test_format_fallback_and_truncation_are_independently_bounded(self):
        unavailable = {
            "error": {"code": 400, "message": "unsupported structured_outputs"}
        }
        for order in (
            [unavailable, reply(None, "length")],
            [reply(None, "length"), unavailable],
        ):
            send = AsyncMock(side_effect=[*order, reply()])
            client = self.gateway(send, initial=4096)
            await client.probe()
            self.assertEqual(client.protocol, "openai")
            self.assertEqual(client.calls, 3)
            self.assertTrue(
                all(
                    call.args[0]["reasoning_effort"] == "xhigh"
                    for call in send.await_args_list
                )
            )
            self.assertEqual(send.await_args.args[0]["max_tokens"], 32768)
            self.assertNotIn("structured_outputs", send.await_args.args[0])
        send = AsyncMock(
            side_effect=[reply(None, "length"), {"status": 403, "detail": "PRIVATE"}]
        )
        with self.assertRaisesRegex(ReaderError, "HTTP 403"):
            await self.gateway(send, initial=4096).probe()
        self.assertEqual(send.await_count, 2)

    async def test_llama_grammar_and_template_effort_survive_a_budget_retry(self):
        send = AsyncMock(side_effect=[reply(None, "length"), reply()])
        await self.gateway(send, "llama", initial=8192, effort="high").probe()
        first, second = [call.args[0] for call in send.await_args_list]
        self.assertEqual(first["max_tokens"], 8192)
        self.assertEqual(second["max_tokens"], 32768)
        self.assertEqual(first["grammar"], second["grammar"])
        self.assertEqual(first["chat_template_kwargs"], {"reasoning_effort": "high"})
        self.assertNotIn("reasoning_effort", first)
        self.assertNotIn("max_completion_tokens", first)

    async def test_format_retry_is_bounded_and_does_not_change_models(self):
        payloads = []

        async def provider(payload):
            payloads.append(payload)
            if len(payloads) == 1:
                payload["messages"].clear()
                return {
                    "error": {
                        "code": "400",
                        "message": "Unsupported parameter structured_outputs",
                    }
                }
            return reply()

        client = self.gateway(provider)
        await client.probe()
        await client.probe()
        self.assertEqual(client.protocol, "openai")
        self.assertEqual(len(payloads), 3)
        self.assertIn("structured_outputs", payloads[0])
        for payload in payloads[1:]:
            self.assertEqual(payload["model"], "registered")
            self.assertTrue(payload["messages"])
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            self.assertNotIn("structured_outputs", payload)
        fail = AsyncMock(
            return_value=SimpleNamespace(
                status_code=422,
                body=b"unsupported structured_outputs or response_format",
            )
        )
        with self.assertRaisesRegex(ReaderError, "HTTP 422"):
            await self.gateway(fail).probe()
        self.assertEqual(fail.await_count, 2)

    async def test_explicit_protocols_and_object_direction(self):
        for protocol, key in (
            ("vllm", "structured_outputs"),
            ("openai", "response_format"),
            ("llama", "grammar"),
        ):
            send = AsyncMock(return_value=reply())
            await self.gateway(send, protocol).probe()
            payload = send.await_args.args[0]
            self.assertEqual(
                set(payload) & {"structured_outputs", "response_format", "grammar"},
                {key},
            )
            self.assertEqual("chat_template_kwargs" in payload, protocol == "llama")
            if protocol == "vllm":
                grammar = payload[key]["grammar"]
                self.assertTrue(grammar.startswith("root ::= "))
                self.assertNotIn("<|", grammar)
        send = AsyncMock(return_value=reply('{"group":"B"}'))
        client = self.gateway(send, "openai")
        base = dict(
            model="registered",
            stream=False,
            messages=[dict(content=[dict(text="group")])],
        )
        self.assertEqual(
            await client.observe(base, '"A" | "B" | "?"', "direction"), "B"
        )
        self.assertEqual(base["messages"][0]["content"][0]["text"], "group")

    async def test_rejections_never_echo_provider_text_or_retry(self):
        cases = [
            ({"error": {"code": 403, "message": "PRIVATE grammar"}}, "HTTP 403"),
            ({"detail": "PRIVATE grammar", "status": 429}, "HTTP 429"),
            (SimpleNamespace(status_code=413, body=b"PRIVATE grammar"), "HTTP 413"),
            (
                {
                    "error": "maximum context length PRIVATE structured_outputs",
                    "status_code": 400,
                },
                "Context limit",
            ),
            ({"error": "PRIVATE grammar", "status": 503}, "HTTP 503"),
            (
                {"error": "PRIVATE invalid reasoning_effort", "status": 422},
                "diagram reasoning setting",
            ),
            (
                {
                    "choices": [
                        dict(finish_reason="length", message={"refusal": "PRIVATE"})
                    ]
                },
                "declined",
            ),
            (reply("PRIVATE", "content_filter"), "declined"),
            (reply("PRIVATE"), "structured answer"),
            (reply(None), "no answer text"),
            (reply('{"color":"red"}'), "incorrectly"),
            ({"choices": [], "metadata": "PRIVATE"}, "no completion choices"),
        ]
        for response, message in cases:
            with self.subTest(case=message):
                send = AsyncMock(return_value=response)
                with self.assertRaisesRegex(ReaderError, message) as exc:
                    await self.gateway(send).probe()
                self.assertNotIn("PRIVATE", str(exc.exception))
                send.assert_awaited_once()
        timeout = AsyncMock(side_effect=asyncio.TimeoutError())
        with self.assertRaises(asyncio.TimeoutError):
            await self.gateway(timeout).probe()
        timeout.assert_awaited_once()

    async def test_report_raised_gateway_error_and_explicit_format(self):
        err = RuntimeError("PRIVATE")
        err.status_code = 400
        err.detail = "invalid grammar PRIVATE"
        send = AsyncMock(side_effect=err)
        with self.assertRaisesRegex(ReaderError, "MATCH_PROTOCOL to vllm") as exc:
            await self.gateway(send, "llama").probe()
        self.assertNotIn("PRIVATE", str(exc.exception))
        send.assert_awaited_once()

    async def test_handle_json_response_and_text_parts(self):
        data = reply(
            [
                {"type": "reasoning", "text": "PRIVATE"},
                {"type": "output_text", "text": '{"color":"blue"}'},
            ]
        )
        send = AsyncMock(
            return_value=SimpleNamespace(
                status_code=200, body=json.dumps(data).encode()
            )
        )
        await self.gateway(send).probe()
        send.assert_awaited_once()

    async def test_wrong_model_and_streaming_blocked(self):
        send = AsyncMock()
        for model, stream in (("other", False), ("registered", True)):
            with self.assertRaises(ReaderError):
                await self.gateway(send).observe(
                    dict(model=model, stream=stream), "", "probe"
                )
        send.assert_not_awaited()


class FolderUpgradeTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the CLI output, including the transient module lifecycle
        # used by WebUI. Never regenerate the index during a code-only update.
        with tempfile.TemporaryDirectory() as root:
            data = Path(root)
            original = data / "packages/ops_9_library/library.json"
            original.parent.mkdir(parents=True)
            original.write_bytes(b"private index stays intact")
            args = [
                "package_model.py",
                "--folder",
                "--code-only",
                "--id",
                "ops_9",
                "--name",
                "Ops",
            ]
            with (
                patch.object(documents, "DATA", data),
                patch.object(sys, "argv", args),
                patch.object(documents, "build", side_effect=AssertionError),
            ):
                package_model.main()
            testcase = unittest.TestCase()
            testcase.assertEqual(original.read_bytes(), b"private index stays intact")
            file = data / "packages/ops_9.py"
            [item] = json.loads(file.with_suffix(".json").read_bytes())
            testcase.assertEqual(
                (item["id"], item["name"], item["type"]), ("ops_9", "Ops", "pipe")
            )
            testcase.assertFalse(item["is_global"] or item["is_active"])
            source = item.pop("content")
            testcase.assertEqual(source, file.read_text())
            testcase.assertIn(
                f"title: Slide Pilot · Match {build.MATCH_RELEASE}\n", source
            )
            testcase.assertNotIn("__MATCH_RELEASE__", source)
            for token in (
                "from match_reader",
                "from webui_match",
                "pip install",
                "requirements:",
                "private index stays intact",
            ):
                testcase.assertNotIn(token, source)
            module = ModuleType("folder_ops")
            with patch.dict(sys.modules, {module.__name__: module}):
                exec(
                    compile(
                        source,
                        "ops_9.py",
                        "exec",
                        flags=__future__.annotations.compiler_flag,
                    ),
                    vars(module),
                )
                module.Pipe()
            del source
            cls.module = module

    def test_generation_controls_are_visible_and_saved_zeros_are_preserved(self):
        values = self.module.Pipe.Valves
        schema = values.model_json_schema()["properties"]
        self.assertEqual(schema["HIGH_REASONING_EFFORT"]["default"], "xhigh")
        self.assertIn("Open WebUI", schema["HIGH_REASONING_EFFORT"]["enum"])
        self.assertEqual(schema["VISION_MAX_TOKENS"]["default"], 32768)
        self.assertEqual(schema["MATCH_INITIAL_TOKENS"]["default"], 0)
        self.assertEqual(schema["HIGH_TIMEOUT_SECONDS"]["default"], 900)
        original = values(VISION_MAX_TOKENS=0, HIGH_REASONING_EFFORT="high")
        restored = values.model_validate(original.model_dump())
        self.assertEqual(restored.VISION_MAX_TOKENS, 0)
        self.assertEqual(restored.HIGH_REASONING_EFFORT, "high")

    async def test_admin_check_and_live_probe_with_large_library(self):
        m = self.module
        self.assertEqual(m.FOLDER_ID, "ops_9")
        self.assertEqual(len(m._SP_ASSETS), 8)
        self.assertEqual(sum(name.endswith(".onnx") for name in m._SP_ASSETS), 7)
        self.assertTrue(m.MATCH.eligible("Match the trees to their location"))
        self.assertFalse(m.MATCH.eligible("Summarize each slide"))
        account = SimpleNamespace(id="approved")
        get_user = AsyncMock(return_value=account)
        generate = AsyncMock(return_value=reply())
        model = "Muse-Glimmer-1.5"
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(MODELS={model: {"id": model}}))
        )
        reader = m.Pipe()
        role = {"id": "approved", "role": "admin"}
        saved = SimpleNamespace(
            params=SimpleNamespace(
                model_dump=lambda: dict(
                    custom_params={"max_completion_tokens": "768", "system": "PRIVATE"}
                )
            )
        )
        get_model = AsyncMock(return_value=saved)

        async def ask(q, identity=role):
            messages = [
                dict(role="user", content="PRIVATE HISTORY"),
                dict(role="user", content=q),
            ]
            return await reader.pipe(
                dict(model="ops_9", messages=messages), identity, request
            )

        modules = {
            "open_webui.models.models": SimpleNamespace(
                Models=SimpleNamespace(get_model_by_id=get_model)
            ),
            "open_webui.models.users": SimpleNamespace(
                Users=SimpleNamespace(get_user_by_id=get_user)
            ),
            "open_webui.utils.chat": SimpleNamespace(generate_chat_completion=generate),
        }
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(sys.modules, modules),
            patch.object(m, "_sp_local_check", return_value="") as local,
        ):
            key = "a" * 64
            slides = [
                dict(
                    source=key,
                    page=i,
                    slide=i,
                    deck="PRIVATE.pdf",
                    revision=key,
                    text="PRIVATE LABEL",
                )
                for i in range(1, 52)
            ]
            index = dict(
                format="pdf-folder-v1",
                id="ops_9",
                sources={key: 24},
                vectors={},
                dimensions=0,
                style=None,
                slides=slides,
            )
            (Path(root) / "library.json").write_text(json.dumps(index))
            reader.valves = reader.Valves(
                ALLOWED_USERS="approved",
                LIBRARY_DIR=str(Path(root).resolve()),
                VISION_MODEL="unused",
                HIGH_VISION_MODEL=model,
            )
            self.assertEqual(reader.valves.MATCH_PROTOCOL, "auto")
            for identity in (
                {"id": "unknown", "role": "admin"},
                {"id": "approved", "role": "user"},
            ):
                self.assertIn("denied", await ask("Check reader live", identity))
            local.assert_not_called()
            get_user.assert_not_awaited()
            get_model.assert_not_awaited()
            result = await ask("Check reader")
            get_model.assert_awaited_once_with(model)
            self.assertIn(f"Slide Pilot Match {build.MATCH_RELEASE} · ", result)
            self.assertIn("max_completion_tokens=768", result)
            self.assertIn("can replace max_tokens", result)
            self.assertNotIn("PRIVATE", result)
            self.assertIn("51 slides", result)
            self.assertIn("selects one slide before diagram analysis", result)
            self.assertIn("Glimmer profile", result)
            self.assertIn("reasoning_effort=xhigh", result)
            self.assertIn("max_tokens=32768", result)
            self.assertIn("No inference", result)
            settings = await ask("Check vision settings")
            self.assertIn("reasoning_effort=xhigh", settings)
            self.assertIn("VISION_MAX_TOKENS=32768", settings)
            generate.assert_not_awaited()
            live = await ask("Check reader live")
            self.assertIn("Vision test passed", live)
            self.assertIn("max_completion_tokens=768", live)
            self.assertIn("reasoning_effort=xhigh", live)
            get_user.assert_awaited_once_with("approved")
            generate.assert_awaited_once()
            req, payload, who = generate.await_args.args
            self.assertIs(req, request)
            self.assertIs(who, account)
            self.assertEqual(payload["model"], model)
            self.assertEqual(payload["max_tokens"], 32768)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertEqual(payload["reasoning_effort"], "xhigh")
            self.assertIn("structured_outputs", payload)
            self.assertFalse(payload["stream"])
            self.assertNotIn("PRIVATE", json.dumps(payload))
            url = payload["messages"][-1]["content"][0]["image_url"]["url"]
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as image:
                self.assertEqual(image.size, (256, 256))
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
            generate.return_value = dict(error=dict(code=401, message="PRIVATE"))
            result = await ask("Check reader live")
            self.assertIn("HTTP 401", result)
            self.assertNotIn("PRIVATE", result)
            reader.valves.HIGH_VISION_MODEL = "unknown"
            self.assertIn("not found", await ask("Check reader live"))
            self.assertEqual(generate.await_count, 2)

            # Saving new valves on the same Pipe must affect its very next call.
            reader.valves.HIGH_VISION_MODEL = model
            reader.valves.HIGH_REASONING_EFFORT = "high"
            reader.valves.VISION_MAX_TOKENS = 65536
            get_model.return_value = None
            generate.return_value = reply()
            live = await ask("Check reader live")
            self.assertIn("reasoning_effort=high", live)
            self.assertIn("max_tokens=65536", live)
            self.assertNotIn("max_completion_tokens=768", live)
            changed = generate.await_args.args[1]
            self.assertEqual(changed["max_tokens"], 65536)
            self.assertEqual(changed["reasoning_effort"], "high")
            reader.valves.HIGH_REASONING_EFFORT = "Open WebUI"
            reader.valves.VISION_MAX_TOKENS = 0
            live = await ask("Check reader live")
            self.assertIn("max_tokens=Open WebUI", live)
            inherited = generate.await_args.args[1]
            self.assertNotIn("reasoning_effort", inherited)
            self.assertNotIn("max_tokens", inherited)
            self.assertEqual(payload["max_tokens"], 32768)

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    async def test_packaged_reader_selects_before_any_diagram_work(self):
        """The installed Pipe must honor search scope, even with inaccessible decoys."""
        m = self.module
        model = "Muse-Glimmer-1.5"
        account = dict(id="approved", role="admin")
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(MODELS={model: {"id": model}}))
        )
        # A parseable but truncated choice must never trigger analysis.
        generate = AsyncMock(
            side_effect=[
                reply('{"view":1}', "length"),
                reply('{"view":0}'),
                reply('{"view":1}'),
            ]
        )
        modules = {
            "open_webui.models.users": SimpleNamespace(
                Users=SimpleNamespace(get_user_by_id=AsyncMock(return_value=account))
            ),
            "open_webui.utils.chat": SimpleNamespace(generate_chat_completion=generate),
        }
        analysis = m._sp_load("process")
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(sys.modules, modules),
            patch.object(m, "_sp_support", return_value=[]),
            patch.object(m, "guard_relationship", side_effect=AssertionError),
            patch.object(analysis, "process") as analyze,
            patch.object(m, "render_pdf", wraps=m.render_pdf) as render,
        ):
            folder = Path(root).resolve()
            buffer = io.BytesIO()
            with Image.new("RGB", (160, 90), "blue") as picture:
                picture.save(buffer, format="PDF")
            data = buffer.getvalue()
            hit = hashlib.sha256(data).hexdigest()
            (folder / (hit + ".pdf")).write_bytes(data)
            decoy = "0" * 64
            rows = [
                dict(
                    source=decoy,
                    revision=decoy,
                    deck="Other.pdf",
                    slide=1,
                    page=1,
                    text="Invoices",
                ),
                dict(
                    source=hit,
                    revision=hit,
                    deck="Forest.pptx",
                    slide=7,
                    page=1,
                    text="Pine trees and locations",
                ),
            ]
            index = dict(
                format="pdf-folder-v1",
                id="ops_9",
                slides=rows,
                sources={hit: len(data), decoy: 400 * 1024 * 1024},
                style=None,
                dimensions=0,
                vectors={},
            )
            (folder / "library.json").write_text(json.dumps(index))
            reader = m.Pipe()
            reader.valves = reader.Valves(
                ALLOWED_USERS="approved",
                LIBRARY_DIR=str(folder),
                VISION_MODEL=model,
                MATCH_PROTOCOL="vllm",
                VISION_MAX_TOKENS=50000,
                MATCH_INITIAL_TOKENS=7000,
                HIGH_REASONING_EFFORT="high",
            )
            question = "High: Match the trees to their locations"
            body = dict(model="ops_9", messages=[dict(role="user", content=question)])
            refused = await reader.pipe(body, account, request)
            self.assertIn("could not find a slide", refused)
            analyze.assert_not_called()
            self.assertEqual(generate.await_count, 2)
            analyze.return_value = dict(
                state="no_links", source="Forest.pptx", page=1, rows=[]
            )
            answer = await reader.pipe(body, account, request)
            self.assertIn("**Forest.pptx** · 7", answer)
            self.assertIn("1 candidate slide · 1 slide analyzed", answer)
            self.assertEqual(
                [call.args[1]["max_tokens"] for call in generate.await_args_list],
                [7000, 50000, 7000],
            )
            self.assertIn("reasoning_effort=high", answer)
            self.assertIn("max_tokens=7000", answer)
            self.assertIn("max_tokens=50000", answer)
            self.assertTrue(
                all(
                    call.args[1]["reasoning_effort"] == "high"
                    for call in generate.await_args_list
                )
            )
            analyze.assert_called_once()
            page = analyze.call_args.args[0]
            self.assertEqual((page.digest, page.number), (hit, 1))
            self.assertTrue(page.source.closed)
            self.assertEqual(render.call_count, 2)
            self.assertTrue(all(call.args[2] <= 736 for call in render.call_args_list))

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    async def test_packaged_reader_reconciles_disputed_names_before_matching(self):
        m = self.module
        data = thin_diagram()
        hit = hashlib.sha256(data).hexdigest()
        calls = []

        async def generate(payload, grammar, stage):
            calls.append(stage)
            if stage == "inventory":
                # Only the visible name groups, with two recognition errors.
                return json.dumps(
                    dict(
                        items=[
                            "Greenh",
                            "Clover Orchid",
                            "Lake View",
                            "Sunrise",
                            "River",
                        ],
                        destinations=["Gate", "Lot 6", "Dock", "Lane", "3&4", "Post"],
                    )
                )
            self.assertEqual(stage, "describe")
            return json.dumps(
                dict(
                    listEach="labels",
                    assignTo="locations",
                    A="labels",
                    B="locations",
                    listGroup="A" if calls.count(stage) == 1 else "B",
                )
            )

        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "sheet.pdf"
            source.write_bytes(data)
            result, status = await m._sp_load("webui").respond(
                lambda row: source,
                [dict(deck="Sheet.pptx", source=hit, slide=4, page=1)],
                "Match each label to its location.",
                "Muse-Glimmer-1.5",
                generate,
                asyncio.get_running_loop().time() + 90,
                profile="muse",
                page_type=m._SPPage,
                render_preview=m.render_pdf,
                on_selected=lambda n: self.assertEqual(n, 4),
                reading=threading.Lock(),
                pinned=True,
            )
        self.assertIn("6 measured pairs", status)
        for pair in (
            "Greenhouse | 3&4",
            "Clover | Lot 6",
            "Orchid | Lane",
            "Lake View | Gate",
        ):
            self.assertIn("| " + pair + " |", result)
        self.assertNotIn("&amp;", result)

    def test_inventory_is_pinned_and_split_builds_stay_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights").mkdir()
            (root / "models.json").write_bytes(
                (build.HERE / "models.json").read_bytes()
            )
            with self.assertRaisesRegex(ValueError, "inventory"):
                build.models(root)
        with patch.object(build, "integrate", side_effect=AssertionError):
            source = package_model.function_code(data_id="ops_9_data")
            self.assertNotIn("_SP_ASSETS =", source)
            self.assertNotIn("_sp_module_", source)
