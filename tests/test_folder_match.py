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


def thin_diagram(gradient=False):
    """Adjacent names with individual glyph bounds and six narrow paths."""
    marks = []
    if gradient:
        # A single continuous background behind six separate names.
        for x in range(0, 1680, 4):
            t = x / 1680
            marks.append(
                f"{0.20 + 0.76 * t:.3f} {0.43 + 0.51 * t:.3f} {0.85 - 0.52 * t:.3f} rg {x} 684 4 90 re f"
            )
    marks.append("0.03 0.09 0.2 rg 0.15 0.31 0.5 RG 0.42 w")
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
                f"{x} {684 if gradient else 703} m {x} 202 l S",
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
            update = data / "packages/ops_9_update"
            expected_id = build.model_id(build.HERE)
            model_json = update / (expected_id + ".json")
            small = update / "ops_9.py"
            testcase.assertEqual(set(update.iterdir()), {model_json, small})
            testcase.assertLess(small.stat().st_size, file.stat().st_size // 5)
            [models] = json.loads(model_json.read_bytes())
            testcase.assertEqual(models["type"], "filter")
            testcase.assertEqual(models["id"], expected_id)
            testcase.assertFalse(models["is_active"] or models["is_global"])
            testcase.assertNotIn("private index stays intact", models["content"])
            testcase.assertIn("Apache-2.0.txt", models["content"])
            cls.models = models
            compact = ModuleType("folder_compact")
            with patch.dict(sys.modules, {compact.__name__: compact}):
                exec(
                    compile(
                        small.read_bytes(),
                        small.name,
                        "exec",
                        flags=__future__.annotations.compiler_flag,
                    ),
                    vars(compact),
                )
                compact.Pipe()
            testcase.assertEqual(compact.FOLDER_ID, module.FOLDER_ID)
            testcase.assertEqual(compact._SP_MODEL_ID, expected_id)
            testcase.assertFalse(module._SP_MODEL_ID)
            testcase.assertEqual(compact._SP_ASSETS.keys(), module._SP_ASSETS.keys())
            testcase.assertTrue(
                all(blob is None for _, _, blob in compact._SP_ASSETS.values())
            )
            testcase.assertFalse(compact._SP_PACK.files)
            cls.compact = compact

    async def test_compact_reader_checks_disabled_record_and_caches_by_revision(self):
        m = self.compact
        record = SimpleNamespace(**self.models, version_id="v1")
        fetch = AsyncMock(return_value=None)
        functions = SimpleNamespace(Functions=SimpleNamespace(get_function_by_id=fetch))
        state = SimpleNamespace(lock=asyncio.Lock(), revision=None, files={})
        with (
            patch.dict(sys.modules, {"open_webui.models.functions": functions}),
            patch.object(m, "_SP_PACK", state),
            patch.object(
                m, "library_revision", AsyncMock(return_value="v1")
            ) as revision,
        ):
            self.assertIn(record.id + ".json", await m._sp_prepare_models())
            fetch.return_value = record
            for option in ("is_active", "is_global"):
                with patch.object(record, option, True):
                    self.assertIn("Disable", await m._sp_prepare_models())
            with patch.object(record, "type", "pipe"):
                self.assertIn("Import", await m._sp_prepare_models())
            self.assertFalse(state.files)
            fetch.reset_mock()
            results = await asyncio.gather(
                m._sp_prepare_models(), m._sp_prepare_models()
            )
            self.assertEqual(results, ["", ""])
            fetch.assert_awaited_once_with(record.id)
            revision.assert_awaited_once_with(record.id)
            for name in m._SP_ASSETS:
                self.assertEqual(m._sp_asset(name), self.module._sp_asset(name))
            revision.return_value = "v2"
            with patch.object(record, "content", record.content[:-200]):
                self.assertIn("failed verification", await m._sp_prepare_models())
                self.assertIsNone(state.revision)
            # Older versions without a cheap revision query reload the validated data.
            with patch.object(
                functions.Functions, "get_function_by_id", lambda key: record
            ):
                self.assertEqual(await m._sp_prepare_models(refresh=True), "")
            if find_spec("cv2"):
                await self.check_caption_read(thin_diagram(), module=m)

    def test_compact_reader_rejects_code_and_unexpected_model_bytes(self):
        m = self.compact
        text = self.models["content"]
        for invalid in ("pass\n" + text, text + "pass\n", "\n" * 100000):
            with self.assertRaises(m._SPAssetError):
                m._sp_unpack(invalid)
        first = next(iter(m._SP_ASSETS))
        _, size, _ = m._SP_ASSETS[first]
        with patch.dict(m._SP_ASSETS, {first: ("0" * 64, size, None)}):
            with self.assertRaises(m._SPAssetError):
                m._sp_unpack(text)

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
        await self.check_caption_read(thin_diagram())

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    async def test_packaged_reader_checks_merged_labels_on_a_flattened_gradient(self):
        m = self.module
        with m.render_pdf(thin_diagram(gradient=True), 1, 1680) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PDF", quality=96, subsampling=0)
        for missing in (False, True):
            with self.subTest(no_transcription=missing):
                await self.check_caption_read(
                    buf.getvalue(), flattened=True, missing=missing
                )
        # The detector can miss the two words entirely. Keep their ink
        # and the nearby two-word label, with no fallback index or VLM
        # transcription to supply the separate names.
        labels = m._sp_load("labels")
        discover = labels.discover
        removed = []

        def omit_adjacent(*args):
            retained = []
            for line in discover(*args):
                x, y, u, v = line["box"]
                if y <= 218 <= v and (x <= 455 <= u or x <= 575 <= u):
                    removed.append(line)
                else:
                    retained.append(line)
            return retained

        with patch.object(labels, "discover", omit_adjacent):
            await self.check_caption_read(buf.getvalue(), flattened=True, missing=True)
        self.assertTrue(removed)

    async def check_caption_read(
        self, data, flattened=False, missing=False, module=None
    ):
        m = module or self.module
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
            if stage == "transcribe" and flattened:
                # Simulate a model transcribing the numbered crops using
                # the packaged CPU reader. Keep the same missing suffix.
                import numpy as np

                content = payload["messages"][-1]["content"]
                count = int(content[-1]["text"].split("these ")[1].split()[0])
                if missing:
                    return json.dumps({str(i + 1): "?" for i in range(count)})
                raw = base64.b64decode(content[0]["image_url"]["url"].split(",")[1])
                with Image.open(io.BytesIO(raw)) as board:
                    rgb = np.array(board.convert("RGB"))
                crops = []
                for i in range(count):
                    x, y = (i % 3) * 360 + 55, (i // 3) * 124 + 5
                    v, u = np.where(rgb[y : y + 114, x : x + 300].min(axis=2) < 229)
                    crops.append(
                        [
                            x + int(u.min()),
                            y + int(v.min()),
                            x + int(u.max()) + 1,
                            y + int(v.max()) + 1,
                        ]
                        if len(u)
                        else [x, y, x + 300, y + 114]
                    )
                words = m._sp_load("scene.printmap").read(rgb, crops, 0, 0)
                return json.dumps(
                    {
                        str(i): "Greenh"
                        if word.lower().startswith("green")
                        else word or "?"
                        for i, (word, _) in enumerate(words, 1)
                    }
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
        if flattened:
            self.assertIn("transcribe", calls)
            self.assertIn("6 labels on a gradient", status)
            self.assertIn("captions separated", status)
        self.assertNotIn("&amp;", result)

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    def test_inner_table_cell_does_not_replace_a_visible_task_card(self):
        import cv2
        import numpy as np

        choose = self.module._sp_load("scene.choice")
        rgb = np.full((265, 660, 3), 235, np.uint8)
        sites = []
        for x in (25, 180, 330, 485):
            box = [x, 64, x + 128, 196]
            cv2.rectangle(rgb, box[:2], box[2:], (20, 30, 60), 2)
            sites.append(
                dict(kind="panel", box=box, source=dict(box=[x + 5, 111, x + 99, 133]))
            )
        cell = dict(kind="panel", box=[74, 138, 95, 160])
        cv2.rectangle(rgb, cell["box"][:2], cell["box"][2:], (20, 30, 60), 2)
        self.assertTrue(choose._interior_cell(rgb, sites[0], cell, sites))
        self.assertFalse(choose._interior_cell(rgb, sites[0], cell, sites[:3]))
        self.assertFalse(
            choose._interior_cell(
                rgb, sites[0], dict(cell, box=[160, 138, 175, 160]), sites
            )
        )
        rgb[:, 20:29] = 235
        self.assertFalse(choose._interior_cell(rgb, sites[0], cell, sites))

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    def test_straight_additions_require_two_outlines_and_the_original_pixels(self):
        import cv2
        import numpy as np

        direct = self.module._sp_load("scene.direct")
        rgb = np.full((268, 785, 3), 246, np.uint8)
        sites = []
        for x, label in zip((25, 312, 601), ("Larch", "Iris", "Juniper")):
            box = [x, 78, x + 114, 181]
            sites.append(dict(box=box, label=label, kind="panel"))
            cv2.rectangle(rgb, box[:2], box[2:], (31, 32, 34), 2)
        for x, y in ((139, 312), (426, 601)):
            cv2.line(rgb, (x, 128), (y, 128), (24, 32, 32), 4)
        first = dict(i=0, j=1, method="continuity", path=[[143, 128], [308, 128]])
        extra = dict(
            i=1,
            j=2,
            path=[[429, 128], [598, 128]],
            method="line",
            spacing=[0, 0],
            contrast=214,
            coverage=1.0,
            unobserved=0,
        )
        spec = dict(sites=sites, unread=[])
        current = dict(spec=spec, paths=[first], traces=[first])
        before = [
            dict(s, box=[s["box"][0] + 3, 80, s["box"][2] - 3, 179]) for s in sites
        ]
        backup = dict(spec=dict(sites=before, unread=[]), paths=[first, extra])
        checked = direct.verify(rgb, current, backup, "generic")
        self.assertEqual(len(checked["paths"]), 2)
        self.assertEqual(len(current["paths"]), 1)
        self.assertIs(direct.verify(rgb, current, backup, "lineage"), current)
        before[1]["box"][0] += 48
        self.assertIs(direct.verify(rgb, current, backup, "generic"), current)
        before[1]["box"][0] -= 48
        rgb[107:149, 492:526] = 246
        self.assertIs(direct.verify(rgb, current, backup, "generic"), current)

        rgb[112:146, 430:598] = 246
        dots = [[x, 128] for x in range(441, 600, 12)]
        for pt in dots:
            cv2.circle(rgb, pt, 2, (31, 34, 32), -1)
        dotted = dict(
            i=1,
            j=2,
            method="dot",
            dots=len(dots),
            pitch=12,
            path=dots,
            spacing=[15, 4],
            rate=0.8,
        )
        backup["paths"] = [first, dotted]
        self.assertEqual(
            len(direct.verify(rgb, current, backup, "generic")["paths"]), 2
        )
        rgb[112:146, 450:585] = 246
        self.assertIs(direct.verify(rgb, current, backup, "generic"), current)

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    def test_including_a_dotted_connection_is_distinct_from_selecting_it(self):
        choose = self.module._sp_load("scene.choose")

        def applies(question):
            return choose.applicable(
                dict(request="network", state="network", question=question)
            )

        self.assertTrue(applies("List all connections including the dotted arrow."))
        self.assertTrue(applies("List all pairs. Include both solid and dashed lines."))
        self.assertFalse(applies("List only the dotted connection."))
        self.assertFalse(applies("Only include the dashed lines."))
        self.assertFalse(applies("Do not include the dotted arrows."))
        self.assertFalse(
            applies("List all outgoing connections including the dotted arrow.")
        )

    @unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
    def test_shared_branches_need_the_markers_and_two_illustrated_rows(self):
        import cv2
        import numpy as np

        scene = self.module._sp_load("scene.reader")
        rgb = np.full((700, 1090, 3), [246, 242, 238], np.uint8)
        sites = []
        paint = (125, 99, 128)
        for bottom in (266, 592):
            for x in (56, 312, 568, 824):
                box = [x, bottom - 70, x + 200, bottom]
                sites.append(dict(box=box, label=str(len(sites) + 1), kind="panel"))
                cv2.rectangle(rgb, box[:2], box[2:], (38, 32, 38), -1)
                cv2.rectangle(
                    rgb,
                    (x + 3, bottom - 67),
                    (x + 197, bottom - 3),
                    (237, 239, 239),
                    -1,
                )
                cv2.ellipse(
                    rgb,
                    (x + 100, bottom - 172),
                    (71, 100),
                    0,
                    0,
                    360,
                    (98, 159, 130),
                    -1,
                )
        for p in (14, 28, 42):
            for x in (256, 768):
                cv2.rectangle(rgb, (x + p - 3, 246), (x + p + 3, 250), paint, -1)
            for x in (156, 412, 668, 924):
                cv2.rectangle(rgb, (x - 2, 263 + p), (x + 2, 269 + p), paint, -1)
        spec = dict(sites=sites, unread=[])

        def edges(question):
            plan = scene.short_marks.branches(
                rgb, spec, dict(question=question, pairs=[])
            )
            return {(p["i"], p["j"]) for p in (plan or {}).get("paths", [])}

        q = "Include both parents."
        full = {(i, j + 4) for i in range(4) for j in range(4) if i // 2 == j // 2}
        self.assertEqual(edges(q), full)
        self.assertFalse(edges("Do not include both parents."))
        self.assertFalse(edges("List every direct link."))
        rgb[284:316, 405:421] = [246, 242, 238]
        self.assertEqual(edges(q), full - {(0, 5), (1, 5)})
        rgb[236:254, 258:302] = [246, 242, 238]
        self.assertFalse(edges(q))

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
