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
            package_model.export(self.root, self.root / "demo", "Demo", "demo")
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
        self.assertFalse(model.valves.SINGLE_IMAGE)
        self.assertEqual(model.valves.VISION_TIMEOUT_SECONDS, 30)
        self.assertEqual(model.valves.MAX_ZOOMS, 10)
        self.assertEqual(model.valves.TOP_SLIDES, 2)
        self.assertEqual(module.Pipe.Valves().TOP_SLIDES, 1)
        self.assertFalse(hasattr(model.valves, "SOURCE_ID"))
        self.assertEqual(model.valves.VISION_MAX_TOKENS, 131072)
        self.assertFalse(model.valves.NATIVE_TOOLS)
        body = {"messages": [{"role": "user", "content": "List decks"}]}
        self.assertIn("Quarterly.pptx", asyncio.run(model.pipe(body, self.user)))
        self.assertIn("Access denied", asyncio.run(model.pipe(body, self.admin)))
        out, requests, embeds = self.ask_with_responses(
            ["Archive [S1]"],
            "In Quarterly.pptx slide 3, read Archive",
            single=None,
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
        chosen, images = packaged.select_views(
            packaged.library(), "Archive", None, [3], None, 1
        )
        self.assertEqual(chosen[0]["slide"], 3)
        self.assertTrue(images[0][0][1].startswith("data:image/png;base64,"))
        self.assertEqual(len(images[0]), 2)

    def test_packaged_connections_without_inference(self):
        self.row["diagram"] = {
            "segments": 3,
            "skipped": 0,
            "paths": [
                {
                    "ends": ["Juniper", "Archive"],
                    "parts": 3,
                    "box": [10, 10, 80, 80],
                    "attached": False,
                    "direction": "forward",
                }
            ],
        }
        module = self.build(True)
        model = module.Pipe()
        model.valves.EMBED_MODEL = "registered"
        prompt = {
            "messages": [
                {
                    "role": "user",
                    "content": "Show connections in Quarterly.pptx slide 3",
                }
            ]
        }
        self.assertIn("Access denied", asyncio.run(model.pipe(prompt, self.user)))
        model.valves.ALLOWED_USERS = "002"
        text = asyncio.run(model.pipe(prompt, self.user))
        self.assertIn("Geometry candidate · 3 segments", text)
        self.assertIn("`Juniper` → `Archive`", text)

    def test_hybrid_data_and_selection(self):
        module = self.build(True)
        snapshot = module.library()
        self.assertEqual(snapshot["dimensions"], 2)
        self.assertEqual(snapshot["style"], "prefix")
        chosen, _ = module.select_views(snapshot, "unmatched", None, None, [1, 0], 1)
        self.assertEqual(chosen[0]["scores"]["text"], 1)
        self.assertEqual(
            module.select_views(snapshot, "unmatched", None, None, None, 1), ([], [])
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
        auto=True,
        two=False,
        native=True,
        emitter=None,
        max_tokens=None,
        low_reasoning=False,
        single=False,
        max_zooms=None,
        inspect=True,
        preference=None,
        high_effort="xhigh",
    ):
        # Hostile, unsupported or stale extraction data must never affect the
        # model, the first view, or user-visible fallback text.
        self.row["diagram"] = {"paths": [{"ends": ["Juniper", "UNTRUSTED_GUESS"]}]}
        module = self.build(True)
        model = module.Pipe()
        model.valves.ALLOWED_USERS = "002"
        model.valves.VISION_MODEL = "vision"
        model.valves.EMBED_MODEL = "nemotron"
        model.valves.AUTO_ZOOM = auto
        model.valves.NATIVE_TOOLS = native
        model.valves.HIGH_REASONING_EFFORT = high_effort
        if max_tokens is not None:
            model.valves.VISION_MAX_TOKENS = max_tokens
        model.valves.LOW_REASONING = low_reasoning
        if single is not None:
            model.valves.SINGLE_IMAGE = single
        if max_zooms is not None:
            model.valves.MAX_ZOOMS = max_zooms
        if two:
            model.valves.TOP_SLIDES = 2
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
            if inspect and ":" not in question:
                question = "Inspect: " + question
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
    def zoom(view="S1", box=(50, 0, 100, 100), ident="call_1", name="zoom_slide"):
        return {
            "content": None,
            "tool_calls": [
                {
                    "id": ident,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps({"view": view, "box": box}),
                    },
                }
            ],
        }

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
                inspect=False,
                preference=preference,
                low_reasoning=True,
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
            ("The content is unreadable.", "unreadable"),
            ({"content": None, "reasoning": "PRIVATE"}, "no final text"),
            (
                SimpleNamespace(status_code=400, body=b"xhigh unsupported PRIVATE"),
                "HIGH_REASONING_EFFORT",
            ),
            (TimeoutError(), "timed out"),
            (self.zoom(), "tool call"),
        ]:
            out, calls, embeds = self.ask_with_responses([response], inspect=False)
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
            single=True,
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
            return {"content": "NEED_MORE"}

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

    def test_nested_native_zoom_uses_original_pixels_and_preserves_citations(self):
        events = AsyncMock()
        pattern = Image.frombytes(
            "RGB", (180, 90), bytes(i % 251 for i in range(180 * 90 * 3))
        )
        pattern.save(self.root / "slide.png")
        result, requests, embeds = self.ask_with_responses(
            [
                self.zoom("S2"),
                self.zoom("Z1", [0, 0, 50, 100], "call_2"),
                "Recovered [S2].",
            ],
            two=True,
            emitter=events,
            max_zooms=2,
        )
        self.assertEqual(embeds, 1)
        self.assertIn("[S2] Quarterly.pptx · slide 7", result)
        self.assertIn("Zoomed (native tool)", result)
        self.assertIn("[S2] · x 50–75% · y 0–100%", result)
        updates = [item.args[0] for item in events.await_args_list]
        self.assertTrue(all(u["type"] == "status" for u in updates))
        self.assertEqual(
            [u["data"]["done"] for u in updates], [False, False, False, False, True]
        )
        labels = [u["data"]["description"] for u in updates]
        self.assertIn("Searching slides", labels[0])
        self.assertIn("Reading slides 3, 7", labels[1])
        self.assertIn("Zoom 1 of 2 · slide 7", labels[2])
        self.assertIn("Zoom 2 of 2 · slide 7", labels[3])
        self.assertNotIn("Juniper", str(updates))
        self.assertNotIn("data:image", str(updates))
        self.assertEqual([len(self.pictures(p)) for p in requests], [2, 3, 4])
        first, second, last = requests
        self.assertEqual(first["tools"][0]["function"]["name"], "zoom_slide")
        self.assertEqual(first["tool_choice"], "auto")
        available = second["tools"][0]["function"]["parameters"]["properties"]["view"][
            "enum"
        ]
        self.assertEqual(available, ["S1", "S2", "Z1"])
        self.assertNotIn("tools", last)
        self.assertEqual(
            [m["tool_call_id"] for m in last["messages"] if m["role"] == "tool"],
            ["call_1", "call_2"],
        )
        self.assertIn("final inspection", str(last))
        raw = base64.b64decode(self.pictures(last)[-1].split(",")[1])
        expected = pattern.crop((90, 0, 135, 90)).resize(
            (180, 360), Image.Resampling.LANCZOS
        )
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual(
                (im.size, im.tobytes()), (expected.size, expected.tobytes())
            )

    def test_ten_zooms_share_one_search_and_keep_bounded_image_context(self):
        for native in (True, False):
            replies = []
            for n in range(10):
                box = [4 * n, 10, 4 * n + 45, 90]
                replies.append(
                    self.zoom(box=box, ident=f"call_{n}")
                    if native
                    else json.dumps({"tool": "zoom_slide", "view": "S1", "box": box})
                )
            emitter = AsyncMock()
            out, calls, searches = self.ask_with_responses(
                replies + ["Archive [S1]"], native=native, emitter=emitter
            )
            self.assertIn("Archive [S1]", out)
            self.assertEqual((searches, len(calls)), (1, 11))
            self.assertEqual([len(self.pictures(c)) for c in calls], [1] + [2] * 10)
            self.assertTrue(
                all(self.pictures(c)[0] == self.pictures(calls[0])[0] for c in calls)
            )
            self.assertIn("Zoom 10 of 10", str(emitter.await_args_list))
            self.assertIn("Z10 from [S1]", str(calls[-1]))
            self.assertNotIn("Z1 from [S1]", str(calls[-1]))
            self.assertNotIn("tools", calls[-1])
            self.assertNotIn("JSON object", str(calls[-1]))
            self.assertIn("final inspection", str(calls[-1]))
        out, calls, _ = self.ask_with_responses(replies + [replies[0]], native=False)
        self.assertEqual(len(calls), 11)
        self.assertIn("unavailable zoom", out)

    def test_cutoff_after_zoom_widens_from_original_without_guessing(self):
        pattern = Image.frombytes(
            "RGB", (180, 90), bytes(i % 251 for i in range(180 * 90 * 3))
        )
        pattern.save(self.root / "slide.png")
        for single in (True, False):
            clipped = (
                "UNSUPPORTED. The destination is cut off at the edge of the zoom. [S1]"
            )
            out, calls, searches = self.ask_with_responses(
                [self.zoom(box=[40, 40, 60, 60]), clipped, "Archive [S1]"],
                "In Quarterly.pptx slide 3, trace the path",
                single=single,
            )
            self.assertEqual(searches, 0)
            self.assertIn("Widened view", out)
            self.assertIn("Archive [S1]", out)
            self.assertNotIn(clipped, str(calls[-1]))
            self.assertEqual(
                [len(self.pictures(c)) for c in calls],
                [1, 1, 1] if single else [1, 2, 2],
            )
            raw = base64.b64decode(self.pictures(calls[-1])[-1].split(",")[1])
            with Image.open(io.BytesIO(raw)) as im:
                expected = pattern.crop((54, 27, 126, 63)).resize(
                    (288, 144), Image.Resampling.LANCZOS
                )
                self.assertEqual(
                    (im.size, im.tobytes()), (expected.size, expected.tobytes())
                )
        out, calls, _ = self.ask_with_responses(
            ["NEEDS_DETAIL [S1]", "NEEDS_CONTEXT [S1]", "Archive [S1]"], single=True
        )
        self.assertIn("Widened view", out)
        self.assertEqual(len(calls), 3)
        out, calls, _ = self.ask_with_responses(
            [self.zoom(box=[25, 25, 75, 75]), clipped, "NEEDS_CONTEXT [S1]"]
        )
        self.assertEqual(len(calls), 3)
        self.assertNotIn("NEEDS_CONTEXT", out)
        self.assertIn("couldn't verify", out)
        for answer in [
            "The cutoff date is Friday [S1].",
            "The label is not cut off [S1].",
            "UNSUPPORTED. No destination is specified.",
        ]:
            out, calls, _ = self.ask_with_responses([self.zoom(), answer])
            self.assertEqual(len(calls), 2)
            self.assertNotIn("Widened view", out)

    def test_zoom_deadline_includes_render_and_caps_legacy_timeout(self):
        module = self.build()
        original = module.crop_batch

        def render(*args):
            clock[0] += 6
            return original(*args)

        for limit in (0, 15, 60):
            clock = [0]
            responses = [self.zoom(), {"content": "Archive [S1]"}]

            async def run():
                with (
                    patch.object(module, "read_slides", side_effect=responses) as read,
                    patch.object(module, "crop_batch", side_effect=render),
                    patch.object(
                        module.asyncio,
                        "get_running_loop",
                        return_value=SimpleNamespace(time=lambda: clock[0]),
                    ),
                ):
                    await module.inspect_slides(
                        None,
                        None,
                        "vision",
                        module.library(),
                        [module.library()["slides"][0]],
                        [[("overview", "img")]],
                        "test",
                        True,
                        True,
                        AsyncMock(),
                        timeout=limit,
                    )
                    return [r.args[-1] for r in read.await_args_list]

            cap = limit if limit == 15 else 30
            self.assertEqual(asyncio.run(run()), [cap, cap - 6])

    def test_progress_closes_on_failure_and_does_not_block_answers(self):
        events = AsyncMock()
        out, _, _ = self.ask_with_responses([RuntimeError("secret")], emitter=events)
        self.assertIn("failed", out)
        self.assertTrue(events.await_args_list[-1].args[0]["data"]["done"])
        self.assertNotIn("secret", str(events.await_args_list))
        disconnected = AsyncMock(side_effect=RuntimeError("disconnected"))
        out, _, _ = self.ask_with_responses(["Fine [S1]."], emitter=disconnected)
        self.assertIn("Fine [S1]", out)

    def test_two_rectangles_in_one_request(self):
        batch = self.zoom()
        batch["tool_calls"].extend(
            self.zoom("S1", [0, 0, 45, 90], "call_2")["tool_calls"]
        )
        result, requests, embeds = self.ask_with_responses(
            [batch, "Scanned text [S1]."], "Read slide 3", max_zooms=2
        )
        self.assertEqual((len(requests), embeds), (2, 0))
        self.assertEqual(len(self.pictures(requests[1])), 3)
        self.assertNotIn("tools", requests[1])
        self.assertIn("Scanned text [S1]", result)

    def test_gateway_compatibility_and_budget(self):
        action = '{"tool":"zoom_slide","view":"S1","box":[5,10,70,80]}'
        for native, replies in [
            (True, [SimpleNamespace(status_code=422), action, "OK [S1]"]),
            (False, [action, "OK [S1]"]),
        ]:
            result, requests, embeds = self.ask_with_responses(replies, native=native)
            self.assertEqual((len(requests), embeds), (len(replies), 1))
            self.assertIn("Zoomed (JSON)", result)
            self.assertIn("OK [S1]", result)
            self.assertIn("JSON object", str(requests[-2]))
            self.assertNotIn("tools", requests[-2])
            self.assertEqual(len(requests[-1]["messages"]), 1)
            self.assertEqual(len(self.pictures(requests[-1])), 2)
        result, requests, _ = self.ask_with_responses(
            [self.zoom(), self.zoom("Z1", ident="call_2"), self.zoom()]
        )
        self.assertEqual(len(requests), 3)
        self.assertIn("unavailable zoom", result)

    def test_bounded_plain_vision_retry_preserves_question_and_images(self):
        reject = SimpleNamespace(status_code=400, body=b"bad request private-key")
        for native in (True, False):
            replies = [reject] * (2 if native else 1) + ["Recovered [S1]"]
            out, requests, embeds = self.ask_with_responses(replies, native=native)
            self.assertEqual(embeds, 1)
            self.assertEqual(len(requests), len(replies))
            self.assertIn("Recovered [S1]", out)
            self.assertIn("HTTP 400", out)
            self.assertNotIn("private-key", out)
            self.assertEqual(self.pictures(requests[0]), self.pictures(requests[-1]))
            self.assertIn("Where does Juniper lead?", str(requests[-1]))
            self.assertNotIn("zoom_slide", str(requests[-1]))
            self.assertNotIn("tools", requests[-1])
        out, requests, _ = self.ask_with_responses([reject, reject, reject])
        self.assertIn("Request 3 · plain vision", out)
        self.assertIn("Request 2 · JSON zoom", out)
        self.assertIn("Request 1 · native tools", out)
        self.assertEqual(len(requests), 3)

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
                out, requests, _ = self.ask_with_responses(
                    [reply], two=True, auto=False
                )
                self.assertEqual(len(requests), 1)
                self.assertIn(expected, out)
                self.assertIn("Request 1 · plain vision · 2 images", out)
                self.assertNotIn("secret", out)
        out, requests, _ = self.ask_with_responses(
            [{"error": {"message": "unexpected tool_choice secret"}}, "Recovered [S1]."]
        )
        self.assertIn("Recovered [S1]", out)
        self.assertNotIn("secret", out)
        self.assertEqual(len(requests), 2)

    def test_overview_is_one_image_without_action_instructions(self):
        out, requests, embeds = self.ask_with_responses(
            [{"content": [{"type": "text", "text": "Label [S1]."}]}],
            "Overview: In Quarterly.pptx slide 3, describe Archive.",
        )
        self.assertEqual((len(requests), embeds), (1, 0))
        self.assertIn("Label [S1]", out)
        self.assertNotIn("tools", requests[0])
        self.assertNotIn("zoom_slide", str(requests[0]))
        self.assertEqual(len(self.pictures(requests[0])), 1)

    def test_rejected_tool_calls_never_leave_the_selected_slides(self):
        for bad in [
            self.zoom("S2"),
            self.zoom("Z1"),
            self.zoom("file:///secret"),
            self.zoom(name="read_file"),
            self.zoom(box=[-1, 0, 30, 70]),
            self.zoom(box=[0, 0, 0.1, 0.2]),
            self.zoom(box=[0, 0, 100, 100]),
            self.zoom(box=[0, 0, 101, 100]),
            self.zoom(box=[True, 0, 99, 90]),
            self.zoom(box=[0, 0, float("nan"), 80]),
            self.zoom(box=[50, 0, 30, 70]),
            '{"tool":"zoom_slide","view":"S1","box":[0,0,20,20],"url":"secret"}',
            {
                "tool_calls": [
                    {"id": "call", "function": {"name": "zoom_slide", "arguments": "{"}}
                ]
            },
        ]:
            out, requests, _ = self.ask_with_responses([bad])
            self.assertEqual(len(requests), 1)
            self.assertIn("invalid", out)
            self.assertNotIn("secret", out)
        out, requests, _ = self.ask_with_responses(
            [self.zoom(), self.zoom(ident="call_2")]
        )
        self.assertEqual(len(requests), 2)
        self.assertIn("repeated", out)

    def test_reasoning_retry_can_still_inspect_unreadable_details(self):
        reply = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"reasoning": "private", "content": None},
                }
            ],
            "usage": {
                "completion_tokens": 99,
                "completion_tokens_details": {"reasoning_tokens": 55},
            },
        }
        unclear = "Uncertain. The text is not legible [S1]."
        for single in (False, True):
            result, inputs, embeds = self.ask_with_responses(
                [reply, unclear, "Archive [S1]."],
                "Where is Archive?",
                two=True,
                max_tokens=131072,
                native=False,
                single=single,
            )
            self.assertIn("Archive [S1].", result)
            self.assertIn("reasoning_tokens=55", result)
            self.assertIn(
                "Single crop (matched labels)"
                if single
                else "Checked overlapping views",
                result,
            )
            self.assertEqual(embeds, 1)
            self.assertEqual(
                [len(self.pictures(p)) for p in inputs],
                [1, 1, 1] if single else [2, 2, 4],
            )
            self.assertNotIn("private", result + str(inputs))
            self.assertNotIn(unclear, str(inputs[-1]))
            self.assertNotIn("zoom_slide", str(inputs[-1]))
            self.assertNotEqual(self.pictures(inputs[0]), self.pictures(inputs[-1]))
        for failure in [reply, TimeoutError()]:
            result, inputs, _ = self.ask_with_responses(
                [reply, unclear, failure], single=True
            )
            self.assertIn("Kept the earlier answer", result)
            self.assertIn(unclear, result)
            self.assertEqual(len(inputs), 3)

    def test_single_image_zoom_and_manual_crop(self):
        out, inputs, _ = self.ask_with_responses(
            [self.zoom(), self.zoom("Z1", ident="call_2"), "Archive [S1]"],
            single=True,
        )
        self.assertIn("Archive [S1]", out)
        self.assertEqual([len(self.pictures(p)) for p in inputs], [1, 1, 1])
        self.assertNotIn(self.pictures(inputs[0])[0], str(inputs[1:]))
        self.assertIn("Z2 from [S1]", str(inputs[2]))
        for prefix, label in [
            ("Zoom", "matched labels"),
            ("Crop 25,0,75,100", "manual"),
        ]:
            out, inputs, embeds = self.ask_with_responses(
                ["Archive [S1]"],
                prefix + ": In Quarterly.pptx slide 3, read Archive",
                single=True,
            )
            self.assertIn("Single crop (" + label + ")", out)
            self.assertEqual((len(inputs), embeds), (1, 0))
            self.assertNotIn("zoom_slide", str(inputs[0]))
            (url,) = self.pictures(inputs[0])
            if prefix.startswith("Crop"):
                with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
                    self.assertEqual(im.size, (360, 360))
        for prefix in (
            "Crop",
            "Crop 0,-1,50,60",
            "Crop 0,0,101,100",
            "Crop 50,20,10,90",
        ):
            out, inputs, embeds = self.ask_with_responses(
                [], prefix + ": In Quarterly.pptx slide 3, read Archive", single=True
            )
            self.assertIn("Use Crop", out)
            self.assertEqual((inputs, embeds), ([], 0))

    def test_timeout_cancels_pending_vision_request(self):
        cancelled = []

        async def wait(*args):
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append(True)

        chat = SimpleNamespace(generate_chat_completion=wait)
        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(MODELS={"vision": {"id": "vision"}})
            )
        )
        with (
            patch.dict(sys.modules, {"open_webui.utils.chat": chat}),
            self.assertRaises(pipe.VisionTimeout),
        ):
            asyncio.run(
                pipe.read_slides(request, self.user, "vision", [], timeout=0.01)
            )
        self.assertEqual(cancelled, [True])

    def test_readability_fallback(self):
        text = "The thin connector lines are not clearly readable enough to correctly match elements of the diagram."
        answer, inputs, embeds = self.ask_with_responses([text, "To Archive [S1]."])
        self.assertEqual(embeds, 1)
        self.assertIn("To Archive [S1]", answer)
        self.assertIn("Single crop", answer)
        first, second = inputs
        self.assertNotIn(text, str(second))
        self.assertEqual([len(self.pictures(p)) for p in inputs], [1, 2])
        self.assertIn("crop at", str(second))
        self.assertNotIn("tools", second)

    def test_targeted_retry_preserves_source_order(self):
        out, inputs, embeds = self.ask_with_responses(
            ["NEEDS_DETAIL [S2]", "Archive [S2]"], two=True
        )
        self.assertEqual(embeds, 1)
        self.assertIn("[S2] Quarterly.pptx · slide 7", out)
        self.assertNotIn("NEEDS_DETAIL", out)
        self.assertEqual(len(inputs), 2)
        labels = [
            p["text"]
            for p in inputs[-1]["messages"][0]["content"]
            if "overlapping detail" in p.get("text", "")
        ]
        self.assertEqual(len(labels), 2)
        self.assertTrue(all("[S2] slide number 7" in label for label in labels))
        self.assertEqual(len(self.pictures(inputs[-1])), 4)

    def test_uncertainty_does_not_trigger_fabricated_matches(self):
        out, inputs, embeds = self.ask_with_responses(
            ["UNSUPPORTED. Arrowhead too faint.", "NEEDS_DETAIL [S1]"], two=True
        )
        self.assertEqual((len(inputs), embeds), (2, 1))
        self.assertEqual(len(self.pictures(inputs[-1])), 4)
        self.assertIn("still unclear", out)
        self.assertNotIn("Geometry candidate", out)
        self.assertNotIn("NEEDS_DETAIL", out)
        out, inputs, _ = self.ask_with_responses(
            ["NEEDS_DETAIL [S1]", RuntimeError("secret")]
        )
        self.assertIn("failed", out)
        self.assertNotIn("secret", out)
        self.assertEqual(len(inputs), 2)

    def test_no_unnecessary_retries(self):
        for answer in [
            "Archive [S1].",
            "UNSUPPORTED. No capacity is given.",
            "UNSUPPORTED. Two slides disagree.",
            "NEEDS_DETAIL [S9]",
            "No citation",
            "A guess [S2]",
            SimpleNamespace(status_code=401),
            SimpleNamespace(status_code=500),
        ]:
            with self.subTest(answer=answer):
                _, inputs, embeds = self.ask_with_responses([answer])
                self.assertEqual((len(inputs), embeds), (1, 1))
        _, inputs, _ = self.ask_with_responses(
            ["UNSUPPORTED. Lines unreadable."], auto=False
        )
        self.assertEqual(len(inputs), 1)
        self.assertNotIn("tools", inputs[0])
        _, inputs, embeds = self.ask_with_responses(
            ["UNSUPPORTED. Illegible."], "Zoom: Describe slide 3"
        )
        self.assertEqual((len(inputs), embeds), (1, 0))
        self.assertIn("overlapping detail", str(inputs[0]))
        self.assertNotIn("tools", inputs[0])

    def test_token_controls_and_private_reasoning(self):
        hidden = {"content": None, "reasoning_content": "secret"}
        result, requests, embeds = self.ask_with_responses(
            [hidden, "Answer [S1]"], max_tokens=8192
        )
        self.assertIn("Answer [S1]", result)
        self.assertEqual(embeds, 1)
        self.assertNotIn("secret", result + str(requests))
        self.assertEqual([p["max_tokens"] for p in requests], [8192, 8192])
        self.assertTrue(all("reasoning_effort" not in p for p in requests))
        self.assertNotIn("tools", requests[1])
        self.assertNotIn("zoom_slide", str(requests[1]))
        self.assertEqual(self.pictures(requests[0]), self.pictures(requests[1]))
        result, requests, _ = self.ask_with_responses(
            [self.zoom(), hidden, "OK [S1]"], max_tokens=16384, low_reasoning=True
        )
        self.assertEqual(len(requests), 3)
        self.assertTrue(
            all(
                p["max_tokens"] == 16384 and p["reasoning_effort"] == "low"
                for p in requests
            )
        )
        self.assertEqual(self.pictures(requests[1]), self.pictures(requests[2]))
        self.assertEqual(len(requests[2]["messages"]), 1)
        self.assertNotIn("secret", str(requests) + result)
        result, requests, _ = self.ask_with_responses(
            [hidden], auto=False, max_tokens=0
        )
        self.assertEqual(len(requests), 1)
        self.assertNotIn("max_tokens", requests[0])
        self.assertIn("no final text", result)
        self.assertIn("max_tokens omitted", result)
        with patch.dict(os.environ, MAX_TOKENS="131072"):
            result, requests, _ = self.ask_with_responses(
                [hidden], "Overview: Read slide 3", max_tokens=50000
            )
        self.assertEqual(requests[0]["max_tokens"], 50000)
        self.assertIn("requested max_tokens=50000", result)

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
            out, requests, embeds = self.ask_with_responses([msg, msg], native=False)
            self.assertEqual((len(requests), embeds), (2, 1))
            self.assertIn(hint, out)
            self.assertIn("finish_reason=" + reason, out)
            self.assertIn("completion_tokens=256", out)
            self.assertIn("reasoning_tokens=255", out)
            self.assertNotIn("secret", out + str(requests))
        out, requests, _ = self.ask_with_responses(
            [msg], "Overview: Read slide 3", max_tokens=8192
        )
        self.assertEqual(len(requests), 1)
        self.assertIn("requested max_tokens=8192", out)
        out, requests, _ = self.ask_with_responses(
            [{"content": None, "refusal": "private", "reasoning": "secret"}]
        )
        self.assertIn("declined", out)
        self.assertEqual(len(requests), 1)
