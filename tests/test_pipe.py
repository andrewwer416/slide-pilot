"""Build the actual import file and exercise the Pipe without a running Open WebUI."""

import ast
import asyncio
import base64
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

import documents
import package_model
import pipe


class StandalonePipe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        Image.new("RGB", (180, 90), "blue").save(self.root / "slide.png")
        self.row = {
            "deck": "Quarterly.pptx",
            "slide": 3,
            "path": "slide.png",
            "revision": "abc",
            "text": "Juniper Archive",
            "boxes": [["Archive", 10, 30, 60, 30]],
        }
        self.admin = {"role": "admin", "email": "admin@example.org", "id": "001"}
        self.user = {"role": "user", "email": "alice@example.org", "id": "002"}

    def build(self, hybrid=False):
        cfg = None
        if hybrid:
            cfg = {"style": "prefix", "model": "PRIVATE_ID", "base_id": "PRIVATE_HOST"}
            documents.write_json(self.root / "vectors" / "v.json", [1, 0])
            self.row["vectors"] = ["v"]
        documents.write_json(
            self.root / "index.json", {"config": cfg, "slides": [self.row]}
        )
        with patch.dict(os.environ, EMBED_KEY="UNSHAREABLE", CHAT_KEY="UNSHAREABLE"):
            # Model older packages explicitly, without a production raster packager.
            item = {
                k: self.row[k]
                for k in ("deck", "slide", "text", "revision", "title", "vectors")
                if k in self.row
            }
            item["image"] = "legacy"
            if self.row.get("detail_path"):
                item["detail"] = True
            with Image.open(
                self.root / (self.row.get("detail_path") or self.row["path"])
            ) as im:
                buf = io.BytesIO()
                im.save(buf, "WEBP", lossless=True)
            legacy = dict(
                slides=[item],
                style="prefix" if hybrid else None,
                dimensions=2 if hybrid else 0,
                images={"legacy": base64.b64encode(buf.getvalue()).decode()},
                vectors={"v": [1, 0]} if hybrid else {},
            )
            data = base64.b64encode(zlib.compress(json.dumps(legacy).encode())).decode()
            package_model.write_function(
                self.root / "demo", "Demo", "demo", package_model.function_code(data)
            )
        obj = json.loads((self.root / "demo.json").read_bytes())[0]
        self.assertEqual(obj["content"], (self.root / "demo.py").read_text())
        self.assertFalse(obj["is_active"])
        self.assertFalse(obj["is_global"])
        self.assertNotIn("UNSHAREABLE", obj["content"])
        self.assertNotIn("from slide_core", obj["content"])
        spec = importlib.util.spec_from_file_location("demo", self.root / "demo.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertNotIn("PRIVATE_", json.dumps(module.library()))
        return module

    def test_deny_before_data_or_inference(self):
        model = pipe.Pipe()
        denied_emitter = AsyncMock()
        spoofed = {
            "messages": [{"role": "user", "content": "List decks"}],
            "__user__": self.user,
        }
        with patch.object(
            pipe, "library", side_effect=AssertionError("accessed library")
        ):
            for who in (None, self.admin, self.user):
                self.assertIn(
                    "Access denied",
                    asyncio.run(
                        model.pipe(spoofed, who, __event_emitter__=denied_emitter)
                    ),
                )
            denied_emitter.assert_not_awaited()
            model.valves.ALLOWED_USERS = "002"
            for who in (
                self.admin,
                dict(self.user, role="pending"),
                dict(self.user, id="003"),
            ):
                self.assertIn("Access denied", asyncio.run(model.pipe(spoofed, who)))
            self.assertEqual(
                asyncio.run(
                    model.pipe(spoofed, self.user, __task__="title_generation")
                ),
                "",
            )

    def test_check_vision_settings_requires_approved_admin_and_keeps_values_private(
        self,
    ):
        module = self.build(True)
        model = module.Pipe()
        model.valves.VISION_MODEL = "PRIVATE_ID"
        model.valves.VISION_MAX_TOKENS = 50000
        state = SimpleNamespace(MODELS={"PRIVATE_ID": {"id": "PRIVATE_ID"}})
        request = SimpleNamespace(app=SimpleNamespace(state=state))
        params = {
            "max_tokens": 2048,
            "stop": ["PRIVATE_STOP"],
            "system": "PRIVATE_PROMPT",
            "custom_params": {
                "max_completion_tokens": "4096",
                "chat_template_kwargs": {"PRIVATE_KEY": True},
                "PRIVATE_FIELD": "PRIVATE_VALUE",
            },
        }
        saved = SimpleNamespace(
            params=SimpleNamespace(model_dump=lambda: params.copy())
        )
        lookup = AsyncMock(return_value=saved)
        models = SimpleNamespace(Models=SimpleNamespace(get_model_by_id=lookup))

        def ask(who):
            body = {
                "messages": [{"role": "user", "content": "Check vision settings"}],
                "max_tokens": 131072,
                "__user__": self.admin,
            }
            return asyncio.run(model.pipe(body, who, request))

        with (
            patch.dict(sys.modules, {"open_webui.models.models": models}),
            patch.object(
                module, "library", side_effect=AssertionError("opened slides")
            ),
            patch.object(module, "read_slides") as vision,
            patch.object(module, "query_embedding") as embed,
        ):
            model.valves.ALLOWED_USERS = "002"
            self.assertIn("Access denied", ask(self.admin))
            self.assertIn("Access denied", ask(self.user))
            lookup.assert_not_awaited()
            model.valves.ALLOWED_USERS = "001"
            out = ask(self.admin)
            lookup.assert_awaited_once_with("PRIVATE_ID")
            self.assertIn("VISION_MAX_TOKENS=50000", out)
            self.assertIn("VISION_MAX_IMAGE_EDGE=4800px", out)
            self.assertIn("HIGH_DETAIL_IMAGE_MIB=4", out)
            self.assertIn("max_tokens=2048", out)
            self.assertIn("max_completion_tokens=4096", out)
            self.assertIn("stop", out)
            self.assertNotIn("PRIVATE", out)
            self.assertNotIn("131072", out)
            model.valves.VISION_MAX_TOKENS = 0
            lookup.return_value = None
            self.assertIn("omitted", ask(self.admin))
            lookup.side_effect = RuntimeError("PRIVATE")
            self.assertNotIn("PRIVATE", ask(self.admin))
            state.MODELS["PRIVATE_ID"]["pipe"] = True
            lookup.reset_mock()
            self.assertIn("underlying", ask(self.admin))
            lookup.assert_not_awaited()
            vision.assert_not_awaited()
            embed.assert_not_awaited()

    def test_original_function_defaults_with_saved_153_valves(self):
        module = self.build(True)
        model = module.Pipe()
        model.valves = model.Valves(
            VISION_MODEL="vision",
            EMBED_MODEL="nemotron",
            ALLOWED_USERS="002",
            VISION_MAX_TOKENS=131072,
            TOP_SLIDES=2,
            AUTO_ZOOM=True,
            NATIVE_TOOLS=False,
        )
        self.assertEqual(model.valves.VISION_MAX_TOKENS, 131072)
        self.assertEqual(model.valves.VISION_MODEL, "vision")
        self.assertEqual(model.valves.EMBED_MODEL, "nemotron")
        self.assertEqual(model.valves.HIGH_MAX_SLIDES, 3)
        self.assertTrue(model.valves.HIGH_FULL_PAGE_FIRST)
        self.assertEqual(model.valves.EVIDENCE_MODE, "Auto")
        self.assertEqual(model.valves.HIGH_DETAIL_IMAGE_MIB, 4)
        self.assertEqual(
            set(model.valves.model_dump()),
            {
                "ALLOWED_USERS",
                "VISION_MODEL",
                "HIGH_VISION_MODEL",
                "VISION_MAX_TOKENS",
                "VISION_MAX_IMAGE_EDGE",
                "EMBED_MODEL",
                "DOCUMENT_TOOLS",
                "LIBRARY_DIR",
                "RENDER_URL",
                "RENDER_TOKEN",
                "RENDER_CA",
                "RERANK_MODEL",
                "RERANK_IMAGES",
                "RERANK_TIMEOUT_SECONDS",
                "HIGH_MAX_SLIDES",
                "HIGH_DETAIL_RETRIES",
                "HIGH_FULL_PAGE_FIRST",
                "EVIDENCE_MODE",
                "HIGH_DETAIL_IMAGE_MIB",
                "HIGH_TIMEOUT_SECONDS",
                "HIGH_REASONING_EFFORT",
            },
        )
        spec = model.UserValves.model_json_schema()["properties"]
        self.assertEqual(list(spec), ["EFFORT"])
        self.assertEqual(spec["EFFORT"]["enum"], ["Low", "Medium", "High"])
        self.assertEqual(spec["EFFORT"]["default"], "High")
        body = {"messages": [{"role": "user", "content": "List decks"}]}
        self.assertIn("Quarterly.pptx", asyncio.run(model.pipe(body, self.user)))
        self.assertIn("Access denied", asyncio.run(model.pipe(body, self.admin)))
        out, requests, embeds = self.ask_with_responses(
            ["Archive [S1]"],
            "In Quarterly.pptx slide 3, read Archive",
        )
        self.assertIn("Archive [S1]", out)
        self.assertEqual(
            (len(requests), len(self.pictures(requests[0])), embeds), (1, 1, 0)
        )

    def test_packaged_inventory_access_and_pins(self):
        packaged = self.build()
        model = packaged.Pipe()
        model.valves.ALLOWED_USERS = "001, ALICE@example.org"

        def ask(text):
            return asyncio.run(
                model.pipe(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": text}],
                            }
                        ]
                    },
                    self.user,
                )
            )

        self.assertIn("Quarterly.pptx", ask("List decks"))
        self.assertIn("missing or hidden", ask("describe slide 1"))
        self.assertIn("VISION_MODEL", ask("describe slide 3"))
        model.valves.ALLOWED_USERS = "001"
        self.assertIn("Access denied", ask("List decks"))
        (row,) = packaged.select_rows(packaged.library(), "Archive", None, [3], None, 1)
        self.assertEqual(row["slide"], 3)
        self.assertTrue(
            packaged.slide_image(packaged.library(), row).startswith(
                "data:image/png;base64,"
            )
        )

    def test_legacy_read_omits_geometry_and_legacy_tools(self):
        self.row["diagram"] = {"paths": [{"ends": ["Alpha", "Beta"]}]}
        module = self.build()
        (row,) = module.library()["slides"]
        self.assertNotIn("diagram", row)
        self.assertNotIn("boxes", row)
        code = (self.root / "demo.py").read_text()
        self.assertIn("version: 4.3.0rc3", code)
        for legacy in [
            "zoom_slide",
            "AUTO_ZOOM",
            "MAX_ZOOMS",
            "SINGLE_IMAGE",
            "NATIVE_TOOLS",
            "diagram_report",
        ]:
            self.assertNotIn(legacy, code)

    def test_title_preserved_in_new_package(self):
        self.row["title"] = "Team readiness"
        module = self.build(True)
        (row,) = module.library()["slides"]
        self.assertEqual(row["title"], self.row["title"])
        self.assertEqual(
            module.rank_slides([row], "Tell me about Team readiness")[0]["scores"][
                "phrase"
            ],
            3,
        )

    def test_hybrid_data_and_selection(self):
        module = self.build(True)
        snapshot = module.library()
        self.assertEqual(snapshot["dimensions"], 2)
        self.assertEqual(snapshot["style"], "prefix")
        chosen = module.select_rows(snapshot, "unmatched", None, None, [1, 0], 1)
        self.assertEqual(chosen[0]["scores"]["text"], 1)
        self.assertEqual(
            module.select_rows(snapshot, "unmatched", None, None, None, 1), []
        )

    def test_refresh_from_py_or_json_preserves_only_the_snapshot(self):
        self.build(True)
        py = self.root / "demo.py"
        expected = py.read_text()
        # --refresh compiles the inlined code on the packaging host.
        ast.parse(expected, feature_version=(3, 6))
        py.write_text("raise RuntimeError('never execute old code')\n" + expected)
        for source in [py, self.root / "demo.json"]:
            original = source.read_bytes()
            target = package_model.refresh(source)
            self.assertEqual(target.read_text(), expected)
            self.assertEqual(source.read_bytes(), original)
        for invalid in [
            'SNAPSHOT = "junk"',
            expected + expected,
            expected.replace('SNAPSHOT = "', 'SNAPSHOT = "!!!'),
        ]:
            py.write_text(invalid)
            with self.assertRaises(ValueError):
                package_model.refresh(py)
            self.assertEqual(target.read_text(), expected)

    def test_extract_copies_one_original_image_without_executing_function(self):
        module = self.build(True)
        original = base64.b64decode(next(iter(module.library()["images"].values())))
        source = self.root / "demo.py"
        source.write_text("raise RuntimeError('must never run')\n" + source.read_text())
        for path in (source, self.root / "demo.json"):
            image = package_model.extract_slide(path, "Quarterly.pptx", 3)
            self.assertEqual(image.read_bytes(), original)
            self.assertEqual(image.stat().st_mode & 0o077, 0)
        with self.assertRaises(ValueError):
            package_model.extract_slide(source, "Quarterly.pptx", 4)

    def test_offline_search_scoring_and_identifier_lookup(self):
        self.row["text"] = "label ABC-512 equipment"
        self.build()
        source = self.root / "demo.json"
        cases = self.root / "cases.csv"
        header = "question,expected_deck,expected_slides\n"
        cases.write_text(
            header
            + "Where is ABC512?,Quarterly.pptx,3\nWhere is XYZ345?,Quarterly.pptx,3\n"
        )
        self.assertEqual(package_model.evaluate_search(source, cases), [1, None])
        cases.write_text(
            header + "In Quarterly.pptx slide 3 which code?,Quarterly.pptx,3\n"
        )
        with self.assertRaisesRegex(ValueError, "unpinned"):
            package_model.evaluate_search(source, cases)
        rows = [
            {"text": f"Warehouse aisle {n} label on diagram AC-{n}"}
            for n in range(100, 148)
        ]
        for number in range(100, 148):
            for code in (f"AC-{number}", f"ac{number}"):
                winner = pipe.rank_slides(
                    rows, f"What does the {code} label point to?"
                )[0]
                self.assertEqual(winner["text"], rows[number - 100]["text"])
                self.assertEqual(winner["scores"]["identifier_rank"], 1)

    def ask_with_responses(
        self,
        replies,
        question="Where does Juniper lead?",
        *,
        two=False,
        emitter=None,
        max_tokens=None,
        preference=None,
        high_effort="xhigh",
        detail_retries=2,
    ):
        # Hostile, unsupported or stale extraction data must never affect the
        # model, the first view, or user-visible fallback text.
        self.row["diagram"] = {"paths": [{"ends": ["Juniper", "UNTRUSTED_GUESS"]}]}
        module = self.build(True)
        model = module.Pipe()
        model.valves.ALLOWED_USERS = "002"
        model.valves.VISION_MODEL = "vision"
        model.valves.EMBED_MODEL = "nemotron"
        model.valves.HIGH_REASONING_EFFORT = high_effort
        model.valves.HIGH_DETAIL_RETRIES = detail_retries
        if max_tokens is not None:
            model.valves.VISION_MAX_TOKENS = max_tokens
        # A refreshed 1.x snapshot still carries unused geometry.
        module.library()["slides"][0]["diagram"] = self.row["diagram"]
        if two:
            rows = module.library()["slides"]
            rows.append(dict(rows[0], slide=7))
        users = SimpleNamespace(
            Users=SimpleNamespace(get_user_by_id=AsyncMock(return_value=self.user))
        )
        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(MODELS={"vision": {"id": "vision"}})
            )
        )

        def api_response(r):
            if isinstance(r, (Exception, SimpleNamespace)):
                return r
            if isinstance(r, dict) and ("choices" in r or "error" in r):
                return r
            message = {"content": r} if isinstance(r, str) else r
            return {
                "choices": [
                    {
                        "message": message,
                        "finish_reason": "tool_calls"
                        if message.get("tool_calls")
                        else "stop",
                    }
                ]
            }

        vision = AsyncMock(side_effect=[api_response(r) for r in replies])
        chat = SimpleNamespace(generate_chat_completion=vision)
        with (
            patch.dict(
                sys.modules,
                {"open_webui.models.users": users, "open_webui.utils.chat": chat},
            ),
            patch.object(module, "query_embedding", return_value=[1, 0]) as query,
        ):
            who = dict(self.user)
            if preference:
                who["valves"] = model.UserValves(EFFORT=preference)
            body = {"messages": [{"role": "user", "content": question}]}
            response = asyncio.run(
                model.pipe(body, who, request, __event_emitter__=emitter)
            )
        inputs = [c.args[1] for c in vision.await_args_list]
        self.assertNotIn("UNTRUSTED_GUESS", str(inputs) + response)
        self.assertNotIn("PowerPoint connectors", str(inputs))
        return response, inputs, query.await_count

    @staticmethod
    def pictures(payload):
        return [
            p["image_url"]["url"]
            for m in payload["messages"]
            if isinstance(m["content"], list)
            for p in m["content"]
            if p["type"] == "image_url"
        ]

    def test_effort_read_preserves_original_pixels_and_request_isolation(self):
        image = Image.new("RGB", (2400, 1350), "white")
        image.putpixel((2399, 1349), (0, 10, 20))
        image.save(self.root / "slide.png")
        for preference, prefix, expected in [
            (None, "", "xhigh"),
            ("Medium", "", "medium"),
            ("Low", "", "low"),
            ("Medium", "High: ", "xhigh"),
            ("High", "Low: ", "low"),
        ]:
            out, calls, embeds = self.ask_with_responses(
                [{"content": "A supported answer", "reasoning_content": "PRIVATE"}],
                prefix + "In Quarterly.pptx slide 3, where is Archive?",
                preference=preference,
            )
            self.assertEqual((len(calls), embeds), (1, 0))
            self.assertIn("A supported answer", out)
            self.assertIn("[S1] Quarterly.pptx · slide 3", out)
            self.assertNotIn("PRIVATE", out)
            (payload,) = calls
            self.assertEqual(payload["reasoning_effort"], expected)
            self.assertNotIn("temperature", payload)
            self.assertNotIn("max_tokens", payload)
            self.assertNotIn("tools", payload)
            self.assertNotIn("zoom_slide", str(payload))
            self.assertEqual(len(payload["messages"]), 1)
            (url,) = self.pictures(payload)
            with Image.open(
                io.BytesIO(base64.b64decode(url.split(",")[1]))
            ) as received:
                self.assertEqual(received.size, image.size)
                self.assertEqual(received.tobytes(), image.tobytes())

    def test_whole_slide_effort_failures_and_grounding(self):
        for response, hint in [
            ("Unknown [S7]", "invalid slide citations"),
            ("UNSUPPORTED. Not visible.", "UNSUPPORTED"),
            ({"content": None, "reasoning": "PRIVATE"}, "no final text"),
            (
                SimpleNamespace(status_code=400, body=b"xhigh unsupported PRIVATE"),
                "HIGH_REASONING_EFFORT",
            ),
            (TimeoutError(), "timed out"),
            ({"tool_calls": [{"id": "fake"}]}, "tool call"),
        ]:
            out, calls, embeds = self.ask_with_responses([response])
            self.assertEqual((len(calls), embeds), (1, 1))
            self.assertIn(hint, out)
            self.assertNotIn("PRIVATE", out)
        out, calls, _ = self.ask_with_responses(
            ["A reply"], "High: Read slide 3", high_effort="high", max_tokens=50000
        )
        self.assertEqual(calls[0]["reasoning_effort"], "high")
        self.assertEqual(calls[0]["max_tokens"], 50000)
        out, calls, _ = self.ask_with_responses(
            ["A reply"], "Medium: compare slides 3 and 7", two=True
        )
        self.assertIn("missing or invalid", out)
        self.assertEqual(len(self.pictures(calls[0])), 2)

    def test_search_shows_real_ranked_candidates_without_vision(self):
        out, calls, embeds = self.ask_with_responses(
            [], "Search: Juniper Archive", two=True
        )
        self.assertEqual((len(calls), embeds), (0, 1))
        self.assertIn("Ranked candidates", out)
        self.assertIn("keywords", out)
        self.assertIn("text vector", out)
        self.assertIn("1. `Quarterly.pptx` · slide 3", out)
        self.assertIn("2. `Quarterly.pptx` · slide 7", out)
        out, calls, embeds = self.ask_with_responses([], "Search: slide 3")
        self.assertEqual((len(calls), embeds), (0, 0))
        self.assertIn("Pinned slides", out)

    def test_high_retrieval_expands_only_on_missing_evidence(self):
        result, calls, embeds = self.ask_with_responses(
            ["NEED_MORE. PRIVATE_FIRST_GUESS", "Archive is visible."],
            "High: What is Juniper?",
            two=True,
        )
        self.assertIn("Archive is visible.", result)
        self.assertIn("[S1] Quarterly.pptx · slide 7", result)
        self.assertIn("Rank 2", result)
        self.assertNotIn("PRIVATE_FIRST_GUESS", result + str(calls[1]))
        self.assertEqual((len(calls), embeds), (2, 1))
        self.assertEqual([len(self.pictures(p)) for p in calls], [1, 1])
        for response in (
            "Answer.",
            TimeoutError(),
            {"content": None, "refusal": "PRIVATE"},
        ):
            _, calls, embeds = self.ask_with_responses(
                [response], "High: What is Juniper?", two=True
            )
            self.assertEqual((len(calls), embeds), (1, 1))
        result, calls, embeds = self.ask_with_responses(
            ["UNSUPPORTED. Not present."],
            "High: In Quarterly.pptx slide 3, what is Juniper?",
            two=True,
        )
        self.assertEqual((len(calls), embeds), (1, 0))
        result, calls, embeds = self.ask_with_responses(
            ["I cannot verify the answer.", "NEED_MORE. More context."],
            "High: What is Juniper?",
            two=True,
        )
        self.assertEqual((len(calls), embeds), (2, 1))
        self.assertIn("UNSUPPORTED", result)
        self.assertNotIn("NEED_MORE", result)

    def test_high_retrieval_uses_one_deadline_and_honors_candidate_limit(self):
        module = self.build(True)
        model = module.Pipe()
        model.valves.ALLOWED_USERS = "002"
        model.valves.VISION_MODEL = "vision"
        model.valves.HIGH_MAX_SLIDES = 3
        rows = module.library()["slides"]
        rows.extend(dict(rows[0], slide=i) for i in range(4, 8))
        users = SimpleNamespace(
            Users=SimpleNamespace(get_user_by_id=AsyncMock(return_value=self.user))
        )
        waits = []

        async def read(*args, **kwargs):
            waits.append(kwargs["timeout"])
            return "NEED_MORE"

        with (
            patch.dict(sys.modules, {"open_webui.models.users": users}),
            patch.object(module, "read_slides", side_effect=read),
        ):
            answer = asyncio.run(
                model.pipe(
                    {
                        "messages": [
                            {"role": "user", "content": "High: What is Juniper?"}
                        ]
                    },
                    self.user,
                )
            )
        self.assertIn("UNSUPPORTED", answer)
        self.assertEqual(len(waits), 3)
        self.assertTrue(900 >= waits[0] > waits[1] > waits[2] > 0)

    def test_provider_errors_are_actionable_and_sanitized(self):
        for reply, expected in [
            (SimpleNamespace(status_code=401, body=b"secret"), "HTTP 401"),
            (
                SimpleNamespace(
                    status_code=400, body=b"context_length_exceeded secret"
                ),
                "Context limit",
            ),
            (
                SimpleNamespace(status_code=422, body=b"Too many images secret"),
                "Image count limit",
            ),
            ({"error": {"code": 403, "message": "secret"}}, "HTTP 403"),
            (
                {
                    "choices": [
                        {"finish_reason": "length", "message": {"content": "secret"}}
                    ]
                },
                "output limit",
            ),
            ({"choices": [{"finish_reason": "content_filter"}]}, "filtered"),
            ({"content": None, "reasoning_content": "secret"}, "no final text"),
            (TimeoutError("secret"), "timed out"),
        ]:
            with self.subTest(expected=expected):
                out, requests, _ = self.ask_with_responses([reply], two=True)
                self.assertEqual(len(requests), 1)
                self.assertIn(expected, out)
                self.assertNotIn("secret", out)

    def test_missing_answer_reports_finish_and_usage_once(self):
        for reason, hint in [("length", "output limit"), ("stop", "no final text")]:
            msg = {
                "choices": [
                    {
                        "finish_reason": reason,
                        "message": {"content": "", "reasoning": "secret"},
                    }
                ],
                "usage": {
                    "completion_tokens": 256,
                    "completion_tokens_details": {"reasoning_tokens": 255},
                },
            }
            out, requests, embeds = self.ask_with_responses([msg])
            self.assertEqual((len(requests), embeds), (1, 1))
            self.assertIn(hint, out)
            self.assertIn("finish_reason=" + reason, out)
            self.assertIn("completion_tokens=256", out)
            self.assertIn("reasoning_tokens=255", out)
            self.assertNotIn("secret", out + str(requests))
        out, requests, _ = self.ask_with_responses(
            [msg], "Read slide 3", max_tokens=8192
        )
        self.assertEqual(len(requests), 1)
        self.assertIn("requested max_tokens=8192", out)
        out, requests, _ = self.ask_with_responses(
            [{"content": None, "refusal": "private", "reasoning": "secret"}]
        )
        self.assertIn("declined", out)
        self.assertEqual(len(requests), 1)

    def test_fast_modes_stay_on_first_slide_and_explicit_comparison_uses_two(self):
        for level in ("Low", "Medium"):
            out, calls, embeds = self.ask_with_responses(
                ["UNSUPPORTED. No answer."], f"{level}: Juniper", two=True
            )
            self.assertIn("UNSUPPORTED", out)
            self.assertEqual((len(calls), embeds), (1, 1))
            self.assertEqual(len(self.pictures(calls[0])), 1)
            self.assertEqual(calls[0]["reasoning_effort"], level.lower())
        out, calls, embeds = self.ask_with_responses(
            ["Archive [S1] versus Juniper [S2]."],
            "Compare slides 7 and 3 in Quarterly.pptx",
            two=True,
        )
        self.assertIn("[S1] Quarterly.pptx · slide 7", out)
        self.assertIn("[S2] Quarterly.pptx · slide 3", out)
        self.assertEqual((len(calls), embeds), (1, 0))
        self.assertEqual(len(self.pictures(calls[0])), 2)

    def test_search_keywords_and_plain_question_about_connections(self):
        for question, expected in (
            ("Keywords: Juniper", 0),
            ("Show connections from Juniper", 1),
            ("Show connections on slide 3 in Quarterly.pptx", 0),
        ):
            out, calls, embeds = self.ask_with_responses(["The full answer."], question)
            self.assertEqual((len(calls), embeds), (1, expected))
            self.assertIn("The full answer.", out)
            self.assertNotIn("tools", calls[0])
            self.assertEqual(len(self.pictures(calls[0])), 1)

    def test_vision_timeout_cancels_pending_request(self):
        cancelled = asyncio.Event()

        async def blocked(*args):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(MODELS={"vision": {"id": "vision"}})
            )
        )
        with patch.dict(
            sys.modules,
            {
                "open_webui.utils.chat": SimpleNamespace(
                    generate_chat_completion=blocked
                )
            },
        ):
            with self.assertRaisesRegex(pipe.VisionFailure, "timed out"):
                asyncio.run(
                    pipe.read_slides(
                        request,
                        self.user,
                        "vision",
                        [],
                        timeout=0.02,
                        max_tokens=0,
                        effort="medium",
                    )
                )
        self.assertTrue(cancelled.is_set())

    def test_timer_replaces_one_line_across_candidates_then_clears(self):
        async def scenario():
            events = []
            ticks = asyncio.Queue()

            async def emit(event):
                events.append(event)
                ticks.put_nowait(event["data"]["content"])

            async with pipe.Elapsed(emit) as timer:
                timer.stage = "Reading slide 1"
                self.assertIn(
                    "Reading slide 1 · 00:00", await asyncio.wait_for(ticks.get(), 1)
                )
                timer.stage = "Reading slide 2"
                self.assertIn(
                    "Reading slide 2 · 00:01", await asyncio.wait_for(ticks.get(), 1.6)
                )
                self.assertIn(
                    "Reading slide 2 · 00:02", await asyncio.wait_for(ticks.get(), 1.6)
                )
                task = timer.task
            self.assertTrue(task.done())
            self.assertEqual([e["type"] for e in events], ["chat:message"] * 4)
            self.assertEqual(events[-1]["data"], {"content": ""})

        asyncio.run(scenario())

    def test_timer_cleans_up_after_cancellation(self):
        async def scenario():
            shown = asyncio.Event()
            events = []

            async def emit(event):
                events.append(event["data"]["content"])
                shown.set()

            timer = pipe.Elapsed(emit)

            async def wait():
                async with timer:
                    await asyncio.Event().wait()

            turn = asyncio.create_task(wait())
            await asyncio.wait_for(shown.wait(), 1)
            ticking = timer.task
            turn.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(turn, 1)
            self.assertTrue(ticking.done())
            self.assertEqual(events[-1], "*Stopped.*")

        asyncio.run(scenario())

    def test_event_stream_never_exposes_model_output_or_blocks_answer(self):
        emitter = AsyncMock()
        result, calls, _ = self.ask_with_responses(
            [TimeoutError("secret")], emitter=emitter
        )
        self.assertIn("timed out", result)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("secret", str(emitter.await_args_list))
        self.assertNotIn("Juniper", str(emitter.await_args_list))
        self.assertEqual(emitter.await_args.args[0]["data"]["content"], "")
        result, calls, _ = self.ask_with_responses(
            ["Archive."], emitter=AsyncMock(side_effect=OSError())
        )
        self.assertIn("Archive.", result)
        self.assertEqual(len(calls), 1)

    def test_high_preserves_a_supported_answer_with_a_caveat(self):
        for answer in (
            "The route ends at Juniper. I cannot verify the date in the footer.",
            "The destination is Archive [S1]. One note is illegible.",
            "I cannot verify the date, but the diagram shows Juniper.",
            "Unsupported file types include CSV and XML.",
            "The slide does not show a return arrow. The only arrow goes to Archive.",
            "The slide labels the third field NEED_MORE.",
        ):
            with self.subTest(answer=answer):
                out, calls, embeddings = self.ask_with_responses([answer], two=True)
                self.assertEqual((len(calls), embeddings), (1, 1))
                self.assertIn(answer, out)
                self.assertIn("[S1] Quarterly.pptx · slide 3", out)
                self.assertNotIn("Rank 2", out)

    def test_high_preserves_second_slide_with_caveat(self):
        out, calls, embeddings = self.ask_with_responses(
            [
                "**NEED_MORE:** The route is missing.",
                "Juniper. The footer is unreadable.",
            ],
            two=True,
        )
        self.assertEqual((len(calls), embeddings), (2, 1))
        self.assertIn("Juniper. The footer is unreadable.", out)
        self.assertIn("[S1] Quarterly.pptx · slide 7", out)
        self.assertIn("· No answer", out)
        self.assertIn("· Answer", out)
        self.assertNotIn("The route is missing.", out + str(calls[1]))

    def test_high_keeps_partial_evidence_on_later_miss_or_timeout(self):
        for next_reply, expected in (
            ("NEED_MORE. No relevant diagram.", "· No answer"),
            (TimeoutError("PRIVATE_ERROR"), "timed out"),
            ({"content": None, "reasoning": "PRIVATE_REASONING"}, "no final text"),
        ):
            out, calls, embeddings = self.ask_with_responses(
                [
                    {
                        "content": "**PARTIAL_ANSWER**\nJuniper [S1] is visible. Lower label unclear.",
                        "reasoning_content": "PRIVATE_REASONING",
                    },
                    next_reply,
                ],
                two=True,
            )
            self.assertEqual((len(calls), embeddings), (2, 1))
            self.assertIn("**Partial answer**", out)
            self.assertIn("Juniper `Quarterly.pptx` · slide 3", out)
            self.assertIn(expected, out)
            self.assertNotIn("Lower label unclear", str(calls[1]))
            self.assertNotIn("PARTIAL_ANSWER", out)
            self.assertNotIn("PRIVATE", out + str(calls[1]))

    def test_high_prefers_complete_later_answer_to_partial(self):
        out, calls, _ = self.ask_with_responses(
            [
                "PARTIAL_ANSWER: Incomplete fragment.",
                "Both paths terminate at Archive.",
            ],
            two=True,
        )
        self.assertIn("Both paths terminate at Archive.", out)
        self.assertNotIn("Incomplete fragment", out + str(calls[1]))
        self.assertIn("[S1] Quarterly.pptx · slide 7", out)

    def test_high_explains_missing_evidence_per_slide(self):
        out, calls, _ = self.ask_with_responses(
            [
                "NEED_MORE\nThe title is missing.",
                "**UNSUPPORTED**. The labels are illegible.",
                "NEED_MORE. The content is unreadable.",
            ],
            two=True,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(self.pictures(calls[2])), 3)
        self.assertIn("No new detail view", out)
        self.assertIn("UNSUPPORTED", out)
        self.assertIn("slide 3\n\nThe title is missing.", out)
        self.assertIn("slide 7\n\nThe labels are illegible.", out)
        self.assertNotIn("NEED_MORE", out)
        self.assertNotIn("Search:", out)

    def test_high_never_relays_partial_with_an_invalid_citation(self):
        out, calls, _ = self.ask_with_responses(
            ["PARTIAL_ANSWER\nFalse source [S9]", "NEED_MORE"], two=True
        )
        self.assertEqual(len(calls), 2)
        self.assertIn("invalid slide citations", out)
        self.assertNotIn("False source", out)

    @staticmethod
    def image_size(url):
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as image:
            return image.size

    def test_rank_two_can_reinspect_at_source_resolution_then_focus(self):
        Image.new("RGB", (4800, 2700), "white").save(self.root / "large.png")
        self.row["detail_path"] = "large.png"
        result, calls, embeds = self.ask_with_responses(
            [
                "NEED_MORE. The page is unrelated.",
                "PARTIAL_ANSWER\nPRIVATE_FIRST. Insufficient precision at this resolution.",
                "PARTIAL_ANSWER\nDETAIL [30,50,55,70]\nPRIVATE_SECOND. Still unclear.",
                "Both endpoints are visible [S1].",
            ],
            two=True,
            max_tokens=50000,
        )
        self.assertEqual(embeds, 1)
        self.assertEqual(
            [[self.image_size(url) for url in self.pictures(c)] for c in calls],
            [
                [(2400, 1350)],
                [(2400, 1350)],
                [(4800, 2700)],
                [(2400, 1350), (1776, 864)],
            ],
        )
        self.assertEqual(self.pictures(calls[1])[0], self.pictures(calls[3])[0])
        for payload in calls:
            self.assertEqual(payload["reasoning_effort"], "xhigh")
            self.assertEqual(payload["max_tokens"], 50000)
            self.assertNotIn("tools", payload)
        self.assertIn("Both endpoints are visible", result)
        self.assertIn("Rank 2", result)
        self.assertIn("slide 7 · revision", result)
        self.assertIn("full slide 4800×2700", result)
        self.assertIn("detail 2", result)
        self.assertNotIn("PRIVATE", result + str(calls))

    def test_pinned_detail_keeps_the_same_overview_and_original_pixels(self):
        image = Image.new("RGB", (1000, 500), "white")
        image.putpixel((0, 0), (1, 2, 3))
        image.putpixel((999, 499), (4, 5, 6))
        image.save(self.root / "slide.png")
        result, calls, embeds = self.ask_with_responses(
            [
                "PARTIAL_ANSWER\nDETAIL [0,0,24,24]\nOne label is visible.",
                "NEED_MORE\nDETAIL [76,76,100,100]\nToo small to resolve.",
                "The route ends at the right edge.",
            ],
            "High: In Quarterly.pptx slide 3, which route?",
        )
        self.assertEqual((len(calls), embeds), (3, 0))
        for call, point, color in [
            (calls[1], (0, 0), (1, 2, 3)),
            (calls[2], (299, 149), (4, 5, 6)),
        ]:
            overview, detail = self.pictures(call)
            self.assertEqual(overview, self.pictures(calls[0])[0])
            with Image.open(
                io.BytesIO(base64.b64decode(detail.split(",")[1]))
            ) as rendered:
                self.assertEqual(rendered.size, (300, 150))
                self.assertEqual(rendered.getpixel(point), color)
        self.assertIn("right edge", result)
        self.assertIn("slide 3 · revision", result)
        self.assertNotIn("PARTIAL_ANSWER", result)

    def test_detail_failure_repeated_view_and_invalid_citation_keep_partial(self):
        for followup in [
            TimeoutError("SECRET"),
            SimpleNamespace(status_code=400, body=b"Too many images. SECRET"),
            "False source [S2]",
            "NEED_MORE\nDETAIL [30,20,40,50]\nCannot read.",
            "The content is unreadable.",
            {"content": None, "reasoning": "SECRET"},
        ]:
            result, calls, _ = self.ask_with_responses(
                [
                    "PARTIAL_ANSWER\nDETAIL [30,20,40,50]\nOne fact supported [S1].",
                    followup,
                ],
                "High: Read slide 3.",
            )
            self.assertEqual(len(calls), 2)
            self.assertIn("**Partial answer**", result)
            self.assertIn("One fact supported", result)
            self.assertNotIn("False source", result)
            self.assertNotIn("SECRET", result)
            self.assertNotIn("DETAIL [", result)
            self.assertNotIn("One fact supported", str(calls[1]))

    def test_no_detail_when_disabled_for_fast_reads_or_comparisons(self):
        for q, limit in [
            ("Low: Read slide 3", 2),
            ("Medium: Read slide 3", 2),
            ("High: Read slide 3", 0),
        ]:
            result, calls, _ = self.ask_with_responses(
                ["PARTIAL_ANSWER\nCannot verify at this resolution."],
                q,
                detail_retries=limit,
            )
            self.assertEqual(len(calls), 1)
            self.assertNotIn("DETAIL [", str(calls))
            self.assertNotIn("PARTIAL_ANSWER", result)
        _, calls, _ = self.ask_with_responses(
            ["UNSUPPORTED. Insufficient resolution."],
            "High: Compare slides 3 and 7.",
            two=True,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(self.pictures(calls[0])), 2)

    def test_unmarked_abstention_and_bad_coordinates_use_overlapping_views(self):
        for first in [
            "The content is unreadable.",
            "I cannot match these at this resolution.",
            "PARTIAL_ANSWER\nDETAIL [-3,77,0,0]\nVisible path.",
            "NEED_MORE\nDETAIL [0,0,true,23]\nUnclear.",
            "NEED_MORE\nDETAIL [1,2,bad,4]\nUnclear.",
        ]:
            result, calls, _ = self.ask_with_responses(
                [first, "The destination is visible."], "High: Read slide 3"
            )
            self.assertEqual(len(calls), 2)
            self.assertEqual(
                [self.image_size(u) for u in self.pictures(calls[1])],
                [(180, 90), (108, 90), (108, 90)],
            )
            self.assertIn("The destination is visible.", result)
        self.assertEqual(
            pipe.detail_regions(None, 100, 200), [(0, 0, 100, 120), (0, 80, 100, 200)]
        )

    def test_details_stop_at_existing_deadline_or_retry_bound(self):
        async def scenario():
            timer = pipe.Elapsed(None)
            valves = pipe.Pipe.Valves(VISION_MODEL="vision")
            trace = []

            async def inspect(seconds):
                return await pipe.inspect_details(
                    None,
                    None,
                    valves,
                    "question",
                    {},
                    {"slide": 3},
                    "image",
                    "PARTIAL_ANSWER\nDETAIL\nFirst fact.",
                    asyncio.get_running_loop().time() + seconds,
                    timer,
                    trace,
                )

            with (
                patch.object(
                    pipe, "detail_views", return_value=("view", [(None, "image")])
                ) as views,
                patch.object(
                    pipe,
                    "read_slides",
                    side_effect=[
                        "NEED_MORE\nDETAIL\nToo small.",
                        "NEED_MORE\nDETAIL\nStill unclear.",
                    ],
                ) as read,
            ):
                self.assertIn("First fact", await inspect(-1))
                views.assert_not_called()
                self.assertIn("First fact", await inspect(50))
                self.assertEqual(read.await_count, 2)
                self.assertTrue(
                    50
                    >= read.await_args_list[0].kwargs["timeout"]
                    > read.await_args_list[1].kwargs["timeout"]
                    > 0
                )

        asyncio.run(scenario())
