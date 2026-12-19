"""Exercise the actual split Functions, on-demand rendering and optional TLS server."""

import base64
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw

import documents
import package_model
import pipe
import renderer
from slide_core import SourceError, render_pdf


class SourceReading(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        decks = self.root / "decks"
        decks.mkdir()
        image = Image.new("RGB", (800, 400), "blue")
        ImageDraw.Draw(image).rectangle((0, 0, 399, 199), fill="red")
        image.save(decks / "File.pdf")
        with patch.object(documents, "DATA", self.root):
            documents.build(decks, lexical=True, no_ocr=True)
            package_model.export(self.root, self.root / "model", "Model", "model")
        data = json.loads((self.root / "model_data.json").read_bytes())[0]
        self.data = NS(**data)
        self.provider = AsyncMock()
        self.fetch = AsyncMock(return_value=self.data)
        user = NS(id="ok", role="user")
        self.modules = patch.dict(
            sys.modules,
            {
                "open_webui.models.functions": NS(
                    Functions=NS(get_function_by_id=self.fetch)
                ),
                "open_webui.models.users": NS(
                    Users=NS(get_user_by_id=AsyncMock(return_value=user))
                ),
                "open_webui.utils.chat": NS(generate_chat_completion=self.provider),
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.configure("model")
        self.who = {"id": "ok", "role": "user"}
        self.q = "In File.pdf page 1, what color is the upper left?"

    def configure(self, identifier):
        spec = importlib.util.spec_from_file_location(
            "test_model", self.root / (identifier + ".py")
        )
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        self.request = NS(app=NS(state=NS(MODELS={"vision": {"id": "vision"}})))
        self.reader = self.m.Pipe()
        self.reader.valves = self.reader.Valves(
            ALLOWED_USERS="ok", VISION_MODEL="vision"
        )

    def folder(self):
        package_model.export_folder(self.root, self.root / "local", "Local", "local")
        self.configure("local")
        path = self.root / "local_library"
        self.reader.valves.LIBRARY_DIR = str(path)
        return path

    async def ask(self, q=None):
        return await self.reader.pipe(
            {"messages": [dict(role="user", content=q or self.q)]},
            self.who,
            self.request,
        )

    def reply(self, text):
        return {
            "choices": [
                {
                    "message": {"content": text, "reasoning": "SECRET"},
                    "finish_reason": "stop",
                }
            ]
        }

    def tool(self, args):
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "render_slide_region",
                                    "arguments": json.dumps(args),
                                }
                            }
                        ],
                        "reasoning": "SECRET",
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    async def test_folder_does_not_upload_or_read_whole_pdfs(self):
        read = Path.read_bytes

        def guard(path):
            self.assertNotEqual(path.suffix, ".pdf")
            return read(path)

        with patch.object(Path, "read_bytes", guard):
            folder = self.folder()
            self.assertFalse((self.root / "local_data.json").exists())
            self.assertNotIn("File.pdf", (self.root / "local.py").read_text())
            self.assertEqual(
                (self.root / "local.py").read_text(),
                package_model.function_code(folder_id="local"),
            )
            self.assertEqual(self.m.DATA_ID, "")
            self.assertLess((folder / "library.json").stat().st_size, 1024)
            self.assertIn("File.pdf", await self.ask("List decks"))
            self.assertIn("Ranked candidates", await self.ask("Search: File"))
            self.provider.assert_not_awaited()
            self.provider.side_effect = [
                self.tool({"region": [0, 0, 0.25, 0.25], "resolution": 1600}),
                self.reply("Red [S1]."),
            ]
            with patch.object(self.m, "render_pdf", wraps=self.m.render_pdf) as render:
                self.assertIn("Red [S1]", await self.ask())
                self.assertEqual(render.call_count, 2)
                for call in render.call_args_list:
                    self.assertEqual(call.args[0], next(folder.glob("*.pdf")))
            self.assertNotIn(str(folder), str(self.provider.await_args_list))
            self.fetch.assert_not_awaited()
            png = package_model.extract_slide(folder, "File.pdf", 1)
            with Image.open(png) as image:
                self.assertEqual(image.size, (2400, 1200))

    async def test_folder_checks_access_and_never_falls_back_to_another_library(self):
        self.folder()
        self.who["id"] = "blocked"
        with patch.object(self.m, "folder_library") as load:
            self.assertIn("Access denied", await self.ask("List decks"))
            self.assertIn("Access denied", await self.ask("Check library"))
            load.assert_not_called()
        self.who["id"] = "ok"
        self.assertIn("Access denied", await self.ask("Check library"))
        self.who["role"] = "admin"
        self.assertIn("Library OK", await self.ask("Check library"))
        self.reader.valves.RENDER_URL = "https://unused"
        self.assertIn("Clear RENDER_URL", await self.ask("List decks"))
        self.reader.valves.RENDER_URL = ""
        for path in ("", "relative", str(self.root / "missing")):
            self.reader.valves.LIBRARY_DIR = path
            result = await self.ask("List decks")
            self.assertIn("LIBRARY_DIR", result)
            self.assertNotIn(str(self.root), result)
        self.fetch.assert_not_awaited()
        self.provider.assert_not_awaited()

    async def test_folder_reload_checks_revision_id_paths_and_deleted_index(self):
        folder = self.folder()
        path = folder / "library.json"
        index = json.loads(path.read_bytes())
        self.assertIn("File.pdf", await self.ask("List decks"))
        with patch.object(
            Path, "read_bytes", side_effect=AssertionError("index reread")
        ):
            self.assertIn("File.pdf", await self.ask("List decks"))
        index["slides"][0]["deck"] = "Updated.pdf"
        documents.write_json(path, index)
        self.assertIn("Updated.pdf", await self.ask("List decks"))
        documents.write_json(path, dict(index, id="wrong"))
        self.assertIn("Wrong library", await self.ask("List decks"))
        documents.write_json(path, dict(index, sources={"../other": 1}))
        self.assertIn("Cannot load", await self.ask("List decks"))
        path.unlink()
        self.assertIn("Cannot read", await self.ask("List decks"))
        path.symlink_to(self.root / "index.json")
        self.assertIn("Cannot read", await self.ask("List decks"))
        self.fetch.assert_not_awaited()

    async def test_folder_rejects_incomplete_or_symlinked_pdf(self):
        folder = self.folder()
        self.who["role"] = "admin"
        file = next(folder.glob("*.pdf"))
        file.unlink()
        file.symlink_to(self.root / "decks" / "File.pdf")
        self.assertIn("Cannot read", await self.ask("Check library"))
        file.unlink()
        file.write_bytes(b"x")
        self.assertIn("Incomplete", await self.ask("Check library"))
        self.assertIn("File.pdf", await self.ask("List decks"))

    async def test_split_no_source_or_pixels_in_pipe_and_no_snapshot_execution(self):
        self.assertEqual(self.data.type, "filter")
        self.assertFalse(self.data.is_active or self.data.is_global)
        index = package_model.read_library(self.root / "model_data.py")
        self.assertEqual(
            index, package_model.read_library(self.root / "model_data.json")
        )
        self.assertNotIn("images", index)
        self.assertNotIn("image", index["slides"][0])
        self.assertEqual(len(index["sources"]), 1)
        code = (self.root / "model.py").read_text()
        self.assertNotIn("File.pdf", code)
        self.assertNotIn(next(iter(index["sources"].values())), code)
        self.assertEqual(code, package_model.function_code("", "model_data"))
        self.data.content = "raise RuntimeError('never execute')\n" + self.data.content
        self.assertIn("File.pdf", await self.ask("List decks"))
        self.fetch.assert_awaited_once_with("model_data")
        self.provider.assert_not_awaited()
        self.data.is_active = True
        self.assertIn("Disable", await self.ask("List decks"))
        self.data.is_active = False
        self.data.content = "not a data Function"
        self.assertIn("Unexpected data", await self.ask("List decks"))
        self.fetch.return_value = None
        self.assertIn("model_data.json", await self.ask("List decks"))
        with self.assertRaises(ValueError):
            package_model.refresh(self.root / "model_data.json")

    async def test_cache_refreshes_only_on_data_revision_changes(self):
        self.data.version_id = "v1"
        with patch.object(
            self.m, "library_revision", new=AsyncMock(side_effect=["v1", "v2", None])
        ):
            self.assertIn("File.pdf", await self.ask("List decks"))
            self.assertIn("File.pdf", await self.ask("List decks"))
            self.fetch.assert_awaited_once()
            self.data.version_id = "v2"
            self.assertIn("File.pdf", await self.ask("List decks"))
            self.assertEqual(self.fetch.await_count, 2)
            self.fetch.return_value = None
            self.assertIn("model_data.json", await self.ask("List decks"))

    async def test_access_before_data_and_diagnostics(self):
        self.who["id"] = "blocked"
        for q in (self.q, "List decks", "Check renderer"):
            self.assertIn("Access denied", await self.ask(q))
        self.fetch.assert_not_awaited()
        self.provider.assert_not_awaited()
        self.who = {"id": "ok", "role": "admin"}
        self.assertIn("Local PDF renderer OK", await self.ask("Check renderer"))
        self.fetch.assert_not_awaited()

    async def test_text_only_and_search_never_request_pixels(self):
        with patch.object(
            self.m, "source_image", side_effect=AssertionError("unexpected render")
        ) as render:
            await self.ask("Search: File")
            self.provider.assert_not_awaited()
            self.provider.return_value = self.reply("Title [S1].")
            result = await self.ask("File.pdf page 1 title?")
            self.assertIn("Title [S1]", result)
            self.assertIn("extracted text only", result)
            self.assertNotIn("SECRET", result)
            self.provider.assert_awaited_once()
            payload = self.provider.await_args.args[1]
            self.assertEqual(
                payload["tools"][0]["function"]["name"], "render_slide_region"
            )
            self.assertNotIn("image_url", str(payload))
            render.assert_not_called()

    async def test_native_on_demand_region_reaches_reader_at_true_resolution(self):
        self.provider.side_effect = [
            self.tool({"region": [0, 0, 0.25, 0.25], "resolution": 1600}),
            self.reply("Red [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Red [S1]", result)
        self.assertIn("render_slide_region", result)
        payload = self.provider.await_args.args[1]
        self.assertNotIn("tools", payload)
        self.assertNotIn("SECRET", str(payload) + result)
        urls = [
            p["image_url"]["url"]
            for p in payload["messages"][0]["content"]
            if p["type"] == "image_url"
        ]
        self.assertEqual(len(urls), 2)
        images = [
            Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))) for u in urls
        ]
        self.assertEqual([i.size for i in images], [(2400, 1200), (1600, 800)])
        self.assertGreater(images[1].getpixel((800, 400))[0], 230)
        self.assertGreater(images[0].getpixel((2000, 1050))[2], 230)

    async def test_gateway_fallback_and_finer_retry_without_a_new_search(self):
        self.provider.side_effect = [
            NS(status_code=400, body=b"tools unsupported"),
            self.reply(
                '{"name":"render_slide_region","arguments":{"resolution":1500}}'
            ),
            self.reply("PARTIAL_ANSWER\nDETAIL [30,20,60,70]\nPRIVATE first response."),
            self.reply("Found [S1]."),
        ]
        with patch.object(self.m, "source_image", wraps=self.m.source_image) as render:
            result = await self.ask()
        self.assertIn("Found [S1]", result)
        self.assertEqual(self.provider.await_count, 4)
        self.assertNotIn("tools", self.provider.await_args_list[1].args[1])
        self.assertEqual(render.call_count, 2)
        self.assertEqual(render.call_args.args[-1], [0.26, 0.16, 0.64, 0.74])
        self.assertNotIn("PRIVATE", str(self.provider.await_args.args[1]) + result)

    def sent_images(self, turn=-1):
        payload = self.provider.await_args_list[turn].args[1]
        return [
            p["image_url"]["url"]
            for p in payload["messages"][0]["content"]
            if p["type"] == "image_url"
        ]

    def decode_image(self, url):
        return Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))

    @staticmethod
    def table(*rows):
        return "| Item | Finding |\n| --- | --- |\n" + "\n".join(
            f"| {name} | {value} |" for name, value in rows
        )

    def choose_file(self):
        chosen = self.tool({"refs": [1]})
        chosen["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = (
            "read_presentation_document"
        )
        return chosen

    async def test_live_updates_on_planner_selection_without_exact_visible_format(self):
        self.folder()
        self.reader.valves.DOCUMENT_TOOLS = "Always"
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        updates = []

        async def display(event):
            self.assertEqual(event["type"], "chat:message")
            updates.append(event["data"]["content"])

        self.provider.side_effect = [
            self.choose_file(),
            self.tool({}),
            self.reply(
                "PARTIAL_ANSWER\nDETAIL [5,6,85,21]\nAlder goes to Build. Two items still unclear."
            ),
            self.reply(
                "PARTIAL_ANSWER\n"
                + self.table(
                    ("Alder", "Build"),
                    ("Birch", "? [5,65,85,92]"),
                    ("Cedar", "? [23,40,63,60]"),
                ).replace("Item | Finding", "Picture | Destination")
            ),
            self.reply(
                "PARTIAL_ANSWER\n"
                + self.table(("Birch", "Design"), ("Cedar", "? [23,40,63,60]"))
            ),
            self.reply(self.table(("Cedar", "Review"))),
        ]
        answer = await self.reader.pipe(
            {"messages": [dict(role="user", content="Match every File label")]},
            self.who,
            self.request,
            __event_emitter__=display,
        )
        self.assertIn("read_presentation_document", answer)
        self.assertIn("checking partial findings", answer)
        self.assertIn("3/3 items supported", answer)
        self.assertIn("| Alder | Build |", answer)
        self.assertNotIn("Partial answer", answer.partition("<details>")[0])
        self.assertEqual(updates[-1], "")
        self.assertTrue(
            any("Alder goes to Build" in u and "upper area" in u for u in updates)
        )
        first = next(u for u in updates if "1 of 3 matched" in u)
        self.assertIn("| Birch | **Checking now** |", first)
        self.assertIn("| Cedar | Unresolved |", first)
        self.assertIn("lower area", first)
        second = next(u for u in updates if "2 of 3 matched" in u)
        self.assertIn("| Cedar | **Checking now** |", second)
        self.assertIn("| Birch | Design |", second)
        self.assertNotIn("1 of 3", second)
        for hidden in (
            "SECRET",
            "DETAIL [",
            "VISIBLE:",
            "PARTIAL_ANSWER",
            "image_url",
            "? [",
        ):
            self.assertNotIn(hidden, str(updates))

    async def test_only_selected_candidate_can_probe_without_findings_or_visible_marker(
        self,
    ):
        self.reader.valves.DOCUMENT_TOOLS = "Always"
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        self.provider.side_effect = [
            self.choose_file(),
            self.tool({}),
            self.reply(
                "NEED_MORE\nDETAIL [12,67,94,95]\nThe small labels need inspection."
            ),
            self.reply("NEED_MORE\nDETAIL [2,3,95,15]\nNo findings."),
        ]
        answer = await self.ask("Match every File label")
        self.assertEqual(self.provider.await_count, 4)
        self.assertIn("checking tool selection and requested view", answer)
        self.assertIn("stopped details", answer)
        self.assertNotIn("detail 2", answer)
        self.provider.reset_mock()
        self.provider.side_effect = [
            self.choose_file(),
            self.tool({}),
            self.reply("SKIP_SLIDE\nDETAIL [2,3,95,15]"),
        ]
        self.assertIn("skipped details", await self.ask("Match every File label"))
        self.assertEqual(self.provider.await_count, 3)

    async def test_explicit_page_check_can_follow_tool_selection_without_a_box(self):
        self.reader.valves.DOCUMENT_TOOLS = "Always"
        self.provider.side_effect = [
            self.choose_file(),
            self.tool({}),
            self.reply("NEED_MORE\nDETAIL PAGE\nThe lines need another look."),
            self.reply("Verified on the page [S1]."),
        ]
        result = await self.ask("Match every File label")
        self.assertIn("checking tool selection and requested view", result)
        self.assertIn("Verified on the page", result)
        self.assertEqual(self.provider.await_count, 4)
        self.provider.reset_mock()
        self.provider.side_effect = [
            self.choose_file(),
            self.tool({}),
            self.reply("NEED_MORE\nDETAIL PAGE\nThe slide is unrelated."),
        ]
        self.assertIn("skipped details", await self.ask("Match every File label"))
        self.assertEqual(self.provider.await_count, 3)

    def test_provisional_readings_are_bounded_and_safe_for_display(self):
        self.assertEqual(pipe.live_area([5, 40, 95, 60]), "central area")
        self.assertEqual(pipe.live_area([0, 0, 60, 100]), "left area")
        self.assertEqual(pipe.live_area([50, 65, 95, 95]), "lower right area")
        items = pipe.ReviewItems()
        for text in (
            "NEED_MORE\nHidden",
            "PARTIAL_ANSWER\nNo [S2]",
            "PARTIAL_ANSWER\n<think>Hidden</think>",
            "PARTIAL_ANSWER\n![bad](https://invalid.example)",
            "PARTIAL_ANSWER\nVISIBLE: hidden",
        ):
            self.assertEqual(pipe.live_answer(text, items, None), "")
        reply, _ = items.update(
            self.table(
                *[(f"Item {i}", "Category") for i in range(30)],
                ("New", "? [1,5,99,40]"),
            )
        )
        preview = pipe.live_answer(reply, items, None)
        self.assertIn("30 of 31 matched", preview)
        self.assertIn("Showing 24 items", preview)
        self.assertIn("| New | **Checking now** |", preview)
        self.assertNotIn("Item 29", preview)
        self.assertNotIn("? [", preview)
        reply, _ = items.update(self.table(("Item 1", "Different"), ("New", "Found")))
        self.assertIn("Conflicting readings", pipe.live_answer(reply, items, None))
        self.assertIn("Unresolved (conflicting readings)", reply)

    async def test_partial_feedback_selects_unread_items_and_merges_across_passes(self):
        self.folder()
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        self.provider.side_effect = [
            self.tool({}),
            self.reply(
                "PARTIAL_ANSWER\nDETAIL [1,2,30,20]\n"
                + self.table(
                    ("One", "PRIVATE first assignment"),
                    ("Two", "? [2,3,48,22]"),
                    ("Three", "? [40,61,90,99]"),
                )
            ),
            self.reply(
                "PARTIAL_ANSWER\nDETAIL [1,2,30,20]\n"
                + self.table(("Two", "Second assignment"), ("Three", "? [46,69,89,98]"))
            ),
            self.reply(self.table(("Three", "Third assignment"))),
        ]
        with patch.object(self.m, "source_image", wraps=self.m.source_image) as render:
            result = await self.ask("In File.pdf page 1, match every label.")
        self.assertIn("3/3 items supported", result)
        self.assertNotIn("**Partial answer**", result)
        self.assertIn("| One | PRIVATE first assignment |", result)
        self.assertIn("| Two | Second assignment |", result)
        self.assertIn("| Three | Third assignment |", result)
        self.assertNotIn("? [", result)
        self.assertEqual(self.provider.await_count, 4)
        self.assertEqual(
            [call.args[-1] for call in render.call_args_list],
            [None, [0, 0, 0.52, 0.26], [0.42, 0.65, 0.93, 1]],
        )
        self.assertNotIn("PRIVATE", str(self.provider.await_args_list))
        last = str(self.provider.await_args.args[1])
        self.assertIn("Three", last)
        self.assertNotIn("Second assignment", last)
        self.assertEqual(len(self.sent_images()), 2)

    async def test_repeated_upper_views_switch_to_missing_side_only_for_broad_question(
        self,
    ):
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        for scope, shift in [
            ("match every item", True),
            ("match every item in the top row", False),
            ("identify one icon", False),
        ]:
            with self.subTest(scope=scope):
                self.provider.reset_mock()
                self.provider.side_effect = [
                    self.tool({}),
                    self.reply("PARTIAL_ANSWER\nDETAIL [0,0,38,18]\nFirst group."),
                    self.reply("PARTIAL_ANSWER\nDETAIL [62,0,100,22]\nSecond group."),
                    self.reply(
                        "PARTIAL_ANSWER\nDETAIL [22,4,74,24]\nUnresolved items."
                    ),
                    self.reply("Done [S1]."),
                ]
                with patch.object(
                    self.m, "source_image", wraps=self.m.source_image
                ) as render:
                    result = await self.ask("In File.pdf page 1, " + scope)
                self.assertEqual("bottom coverage" in result, shift)
                self.assertIn("Done", result)
                region = render.call_args.args[-1]
                if shift:
                    self.assertEqual(region, [0, 0.4, 1, 1])
                    self.assertIn(
                        "missed the bottom", str(self.provider.await_args.args[1])
                    )
                    self.assertEqual(len(self.sent_images()), 2)
                else:
                    self.assertLess(region[-1], 0.4)

    def test_adaptive_scope_works_in_both_axes_and_honors_new_targets(self):
        for first, side in [
            ((0, 0, 100, 23), "bottom"),
            ((0, 80, 100, 100), "top"),
            ((0, 0, 26, 100), "right"),
            ((72, 0, 100, 100), "left"),
        ]:
            work = pipe.ReviewItems()
            work.focused.append(first)
            self.assertIsNone(work.next_view("What is this?", None))
            self.assertEqual(
                work.next_view("Identify the groups", None, scan=True)[2], side
            )
            work.focused.append(first)
            self.assertIsNone(work.next_view("Identify every group", (0, 0, 100, 100)))
            self.assertEqual(work.next_view("Identify every group", None)[2], side)
        work = pipe.ReviewItems()
        work.focused.append((0, 0, 100, 30))
        work.update(self.table(("One", "? [5,3,8,10]"), ("Two", "? [50,65,88,90]")))
        self.assertEqual(work.next_view("Map", (1, 1, 12, 10))[1], "Two")

    async def test_item_review_preserves_partial_on_rejection_and_abstains_on_conflict(
        self,
    ):
        for reply in [
            NS(status_code=429, body=b"SECRET"),
            self.reply("False [S2]"),
            self.reply("SKIP_SLIDE"),
            self.reply(self.table(("One", "West"), ("Two", "North"))),
        ]:
            self.provider.reset_mock()
            self.provider.side_effect = [
                self.tool({}),
                self.reply(
                    "PARTIAL_ANSWER\n"
                    + self.table(("One", "East"), ("Two", "? [5,73,28,85]"))
                ),
                reply,
            ]
            result = await self.ask()
            self.assertIn("**Partial answer**", result)
            if "West" in str(reply):
                self.assertIn("conflicting readings", result)
                self.assertNotIn("| One | East |", result)
                self.assertIn("| Two | North |", result)
            else:
                self.assertIn("| One | East |", result)
                self.assertIn("| Two | Unresolved |", result)
            self.assertNotIn("SECRET", result)
            self.assertNotIn("False", result)

    def test_feedback_validation_rejects_invalid_table_or_region(self):
        for bad in [
            "? [0,2,70,900]",
            "? [true,0,1,1]",
            "? [1,0,0,1]",
            "? []",
            "Untrusted [S2]",
        ]:
            self.assertIsNone(pipe.item_table(self.table(("Row", bad))))
        self.assertIsNone(pipe.item_table(self.table(("One", "A"), ("One", "B"))))
        self.assertIsNone(
            pipe.item_table(
                self.table(("Name", "value")) + "\nBut the answer is uncertain."
            )
        )
        self.assertEqual(
            pipe.item_table(self.table(("Label", "? [0.1,0.7,0.5,0.9]")))["Label"],
            (None, (10, 70, 50, 90)),
        )

    def test_disconnected_is_a_finding_and_inference_is_not(self):
        work = pipe.ReviewItems()
        reply, merged = work.update(
            self.table(
                ("Oak", "Direct: Inference Server"),
                ("Elm", "No connection"),
                ("Ash", "Not shown"),
                ("Yew", "East (inferred)"),
                ("Bay", "Direct: West by elimination"),
                ("Fir", "West via inference [10,65,80,95]"),
                ("Pine", "Likely no connection"),
            ).replace("Item | Finding", "Picture | Class")
        )
        self.assertTrue(merged)
        self.assertEqual(work.supported, 2)
        self.assertEqual(work.disconnected, 1)
        self.assertEqual(set(work.targets), {"Yew", "Bay", "Fir", "Pine"})
        self.assertEqual(work.targets["Fir"], (10, 65, 80, 95))
        self.assertIn("| Oak | Inference Server |", reply)
        self.assertIn("| Elm | No connection |", reply)
        self.assertIn("| Ash | Not shown |", reply)
        preview = pipe.live_answer(reply, work, None)
        self.assertIn("1 of 7 matched · 1 with no connection", preview)
        for output in (reply, preview, work.prompt("Map the items", None)):
            self.assertNotIn("East", output)
            self.assertNotIn("West", output)

    async def test_inferred_matches_rechecked_without_reassigning_other_rows(self):
        self.folder()
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        self.provider.side_effect = [
            self.tool({}),
            self.reply(
                "VISIBLE: Diagram with labels.\n"
                + self.table(
                    *[(f"Node {i}", "Direct: West") for i in range(11)],
                    ("Free", "No connection"),
                    ("A", "East by inference [2,60,82,77]"),
                    ("B", "? [5,76,82,90]"),
                    ("C", "? [84,3,95,35]"),
                )
            ),
            self.reply(
                "PARTIAL_ANSWER\n"
                + self.table(("A", "No connection"), ("B", "Direct: North"), ("C", "?"))
            ),
            self.reply(self.table(("C", "Direct: South"))),
        ]
        with patch.object(self.m, "source_image", wraps=self.m.source_image) as render:
            result = await self.ask("In File.pdf page 1, classify every node.")
        self.assertIn(
            "15/15 items supported · 13 matched · 2 with no connection", result
        )
        self.assertEqual(result.count("| No connection |"), 2)
        self.assertEqual(result.count("| West |"), 11)
        self.assertIn("| B | North |", result)
        self.assertIn("| C | South |", result)
        self.assertNotIn("East", result)
        self.assertNotIn("Unresolved", result)
        self.assertNotIn("**Partial answer**", result)
        self.assertEqual(
            [call.args[-1] for call in render.call_args_list],
            [None, [0, 0.56, 0.86, 0.94], [0.80, 0, 0.99, 0.39]],
        )
        for call in self.provider.await_args_list[2:]:
            prompt = str(call.args[1])
            self.assertIn("zero, one or several", prompt)
            for hidden in ("assigned destination", "East", "West", "Node 1", "Free"):
                self.assertNotIn(hidden, prompt)

    async def test_dispute_gets_a_blind_recheck_and_an_unconfirmed_guess_stays_open(
        self,
    ):
        self.reader.valves.HIGH_DETAIL_RETRIES = 2
        self.provider.side_effect = [
            self.tool({}),
            self.reply(self.table(("**A**", "East"), ("B", "? [5,73,28,85]"))),
            self.reply(self.table(("A", "No connection"), ("B", "North"))),
            self.reply(self.table(("A", "No connection"))),
        ]
        result = await self.ask("In File.pdf page 1, match every item.")
        self.assertIn("1 disputed", result)
        self.assertIn("| A | No connection |", result)
        self.assertIn("| B | North |", result)
        self.assertNotIn("**Partial answer**", result)
        last = str(self.provider.await_args.args[1])
        self.assertIn('["A"]', last)
        self.assertNotIn("East", last)
        self.assertNotIn("North", last)
        work = pipe.ReviewItems()
        for finding in ("East", "West", "South", "East (inferred)"):
            reply, _ = work.update(self.table(("A", finding)))
        self.assertIn("Unresolved (conflicting readings)", reply)
        self.assertEqual(work.supported, 0)

    async def test_coordinates_survive_abstention_and_missing_partial_marker(self):
        self.provider.side_effect = [
            self.tool({}),
            self.reply("NEED_MORE\n" + self.table(("A", "? [1,60,35,91]"), ("B", "?"))),
            self.reply(
                "DETAIL\n" + self.table(("A", "Direct: North"), ("B", "? [4,5,30,20]"))
            ),
            self.reply(self.table(("B", "No connection"))),
        ]
        with patch.object(self.m, "source_image", wraps=self.m.source_image) as render:
            result = await self.ask("In File.pdf page 1, map both labels.")
        self.assertEqual(
            [call.args[-1] for call in render.call_args_list],
            [None, [0, 0.56, 0.39, 0.95], [0, 0.01, 0.34, 0.24]],
        )
        self.assertIn("| A | North |", result)
        self.assertIn("| B | No connection |", result)

    def test_adjacent_targets_preserve_the_long_edge_on_both_axes(self):
        for box, other, size, combined in [
            ((3, 10, 80, 20), (4, 20, 75, 29), (1600, 900), (3, 10, 80, 29)),
            ((10, 3, 20, 80), (20, 4, 29, 75), (900, 1600), (10, 3, 29, 80)),
        ]:
            self.assertEqual(pipe.nearby_targets(box, [None, other], size), combined)
            self.assertEqual(pipe.nearby_targets(box, [(80, 80, 95, 95)], size), box)

    async def test_prose_cannot_confirm_an_inferred_class_or_abandon_pending_boxes(
        self,
    ):
        self.provider.side_effect = [
            self.reply("Elm belongs to Class East by inference."),
            self.reply(
                self.table(
                    ("Oak", "West"), ("Elm", "? [3,75,70,95]"), ("Fir", "? [3,5,70,22]")
                )
            ),
            self.reply("Elm belongs to Class East."),
            self.reply(self.table(("Elm", "No connection"), ("Fir", "South"))),
        ]
        result = await self.ask("In File.pdf page 1, map each item.")
        self.assertIn("kept earlier item table", result)
        self.assertIn("| Oak | West |", result)
        self.assertIn("| Elm | No connection |", result)
        self.assertIn("| Fir | South |", result)
        self.assertNotIn("East", result + str(self.provider.await_args_list))

        self.provider.reset_mock()
        self.provider.side_effect = [
            self.tool({}),
            self.reply("Elm belongs to Class East by inference."),
            self.reply(self.table(("Elm", "No connection"))),
        ]
        result = await self.ask("In File.pdf page 1, is Elm connected?")
        self.assertIn("| Elm | No connection |", result)
        self.assertNotIn("East", result + str(self.provider.await_args_list))
        self.assertEqual(self.provider.await_count, 3)

    async def ranked_read(self):
        folder = self.folder()
        _, snapshot = self.m.folder_library(str(folder), "local")
        first = snapshot["slides"][0]
        return await self.m.answer_slides(
            self.request,
            self.who,
            self.reader.valves,
            "Match every label",
            snapshot,
            [first, dict(first, slide=2)],
            False,
            "high",
            self.m.Elapsed(None),
        )

    async def test_unrelated_candidate_does_not_spend_a_detail_or_leak_into_second(
        self,
    ):
        for response in [
            "SKIP_SLIDE\nDETAIL [5,10,50,30]\nPRIVATE",
            "NEED_MORE\nDETAIL [6,12,70,32]\nToo blurry.",
            "NEED_MORE\nVISIBLE: None\nDETAIL\nUnrelated.",
            self.table(("One", "Not shown"), ("Two", "Not shown")),
            "PARTIAL_ANSWER\nDETAIL\n" + self.table(("One", "? [5,5,45,50]")),
        ]:
            self.provider.reset_mock()
            self.provider.side_effect = [
                self.tool({"region": [0.1, 0.1, 0.5, 0.5], "resolution": 4800}),
                self.reply(response),
                self.tool({}),
                self.reply(
                    "PARTIAL_ANSWER\nVISIBLE: A relevant flow diagram.\nDETAIL [60,72,90,95]\nOne supported match."
                ),
                self.reply("All verified [S1]."),
            ]
            answer, tried = await self.ranked_read()
            trace = "\n".join(tried)
            self.assertIn("All verified", answer)
            self.assertIn("slide 2", answer)
            self.assertIn("skipped details", trace)
            self.assertNotIn("Slide 1 · detail", trace)
            self.assertIn("Slide 2 · detail 1", trace)
            self.assertEqual(self.provider.await_count, 5)
            self.assertNotIn(
                "PRIVATE", answer + trace + str(self.provider.await_args_list)
            )
            self.assertNotIn(
                "A relevant flow diagram", str(self.provider.await_args.args[1])
            )
            self.assertEqual(len(self.sent_images(1)), 1)
            self.assertEqual(
                self.m.png_dimensions(self.sent_images(1)[0]), (2400, 1200)
            )

    async def test_text_only_skip_opens_no_images(self):
        self.provider.side_effect = [
            self.reply("SKIP_SLIDE\nDETAIL\nPRIVATE"),
            self.reply("Relevant title [S1]."),
        ]
        answer, tried = await self.ranked_read()
        self.assertIn("Relevant title", answer)
        self.assertNotIn("PRIVATE", answer + str(tried))
        self.assertNotIn("render_slide_region", str(tried))
        self.assertEqual(self.provider.await_count, 2)

    async def test_repeated_unresolved_table_is_not_a_supported_finding(self):
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        blank = self.table(("One", "? [5,65,86,96]"), ("Two", "?"))
        self.provider.side_effect = [
            self.tool({}),
            self.reply("PARTIAL_ANSWER\nVISIBLE: A diagram with labels.\n" + blank),
            self.reply("PARTIAL_ANSWER\n" + blank),
            self.reply("Second candidate [S1]."),
        ]
        answer, tried = await self.ranked_read()
        self.assertIn("Second candidate", answer)
        self.assertIn("stopped details", "\n".join(tried))
        self.assertEqual(self.provider.await_count, 4)

    async def test_ranked_candidate_stops_after_one_unproductive_detail(self):
        self.reader.valves.HIGH_DETAIL_RETRIES = 4
        self.provider.side_effect = [
            self.tool({}),
            self.reply(
                "NEED_MORE\nVISIBLE: A small matching table.\nDETAIL [4,20,60,70]\nToo fine."
            ),
            self.reply("NEED_MORE\nDETAIL [70,20,80,30]\nNothing verified."),
            self.reply("Second candidate [S1]."),
        ]
        answer, tried = await self.ranked_read()
        self.assertIn("Second candidate", answer)
        self.assertIn("stopped details", "\n".join(tried))
        self.assertEqual(self.provider.await_count, 4)

    async def test_distant_regions_keep_both_closeups_and_original_overview(self):
        self.folder()
        self.provider.side_effect = [
            self.tool({"resolution": 1200}),
            self.reply("PARTIAL_ANSWER\nDETAIL [5,5,35,35]\nPRIVATE guess A"),
            self.reply("NEED_MORE\nDETAIL [0.7,0.05,0.95,0.35]\nPRIVATE guess B"),
            self.reply("Red on the left and blue on the right [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Red on the left", result)
        self.assertEqual(self.provider.await_count, 4)
        self.assertIn("retained [1.0, 1.0, 39.0, 39.0]%", result)
        self.assertIn("source region [66.0, 1.0, 99.0, 39.0]%", result)
        full, left, right = self.sent_images()
        self.assertEqual(left, self.sent_images(-2)[1])
        with (
            self.decode_image(full) as page,
            self.decode_image(left) as first,
            self.decode_image(right) as second,
        ):
            self.assertEqual(page.size, (1200, 600))
            self.assertEqual(full, self.sent_images(1)[0])
            self.assertGreater(first.getpixel((100, 100))[0], 230)
            self.assertGreater(second.getpixel((100, 100))[2], 230)
        self.assertNotIn("PRIVATE", result + str(self.provider.await_args_list))

    async def test_join_strips_in_both_axes_and_cross_page_diagonal(self):
        self.folder()
        cases = [
            ([0, 12, 100, 28], [0, 61, 100, 86], [0, 0.08, 1, 0.90]),
            ([20, 0, 30, 100], [50, 0, 61, 100], [0.16, 0, 0.65, 1]),
            ([6, 12, 14, 20], [75, 75, 88, 97], [0.02, 0.08, 0.92, 1]),
        ]
        for first, second, span in cases:
            with (
                self.subTest(span=span),
                patch.object(
                    self.m, "source_image", wraps=self.m.source_image
                ) as render,
            ):
                self.provider.reset_mock()
                hint = "The path leaves the crop." if first[0] == 6 else "Unresolved."
                self.provider.side_effect = [
                    self.tool({}),
                    self.reply(f"PARTIAL_ANSWER\nDETAIL {first}\nPRIVATE initial."),
                    self.reply(f"PARTIAL_ANSWER\nDETAIL {second}\n{hint}"),
                    self.reply("Verified [S1]."),
                ]
                result = await self.ask()
                self.assertIn("continuous region", result)
                self.assertIn("Verified", result)
                self.assertEqual(render.call_args.args[-1], span)
                self.assertEqual(render.call_count, 3)
                self.assertEqual(len(self.sent_images()), 2)
                self.assertEqual(self.sent_images()[0], self.sent_images(1)[0])
                self.assertNotIn("PRIVATE", str(self.provider.await_args_list))

    async def test_clipped_path_can_leave_and_reenter_a_view_at_any_edge(self):
        self.folder()
        for marker in [
            "DETAIL PAGE",
            "The arrow goes off-screen.",
            "Two items remain unresolved.",
        ]:
            self.provider.reset_mock()
            self.provider.side_effect = [
                self.tool({}),
                self.reply("PARTIAL_ANSWER\nDETAIL [30,20,65,80]\nCheck the path."),
                self.reply("PARTIAL_ANSWER\n" + marker + "\nSome items verified."),
                self.reply("Found the endpoint [S1]."),
            ]
            with patch.object(
                self.m, "source_image", wraps=self.m.source_image
            ) as render:
                result = await self.ask()
            self.assertIn("whole source page", result)
            self.assertIn("Found the endpoint", result)
            self.assertEqual(render.call_args.args[-2:], (4800, None))
            self.assertEqual(len(self.sent_images()), 1)
            self.assertIn("leave and re-enter", str(self.provider.await_args.args[1]))
            self.assertNotIn(marker, result)
        self.assertFalse(
            pipe.detail_signal("The items are blue. An unrelated note is unclear.")[1]
        )
        self.assertFalse(
            pipe.detail_signal("NEED_MORE\nThis slide has no relevant connections.")[1]
        )

    async def test_winding_path_survives_return_to_whole_page_in_both_orientations(
        self,
    ):
        self.reader.valves.VISION_MAX_IMAGE_EDGE = 1600
        vertices = [
            (12, 40),
            (12, 3),
            (97, 3),
            (97, 96),
            (16, 96),
            (16, 70),
            (55, 40),
            (70, 70),
        ]
        for width, height in [(800, 450), (450, 800)]:
            with Image.new("RGB", (width, height), "white") as im:
                points = [(x * width // 100, y * height // 100) for x, y in vertices]
                ImageDraw.Draw(im).line(points, fill=(88, 157, 157), width=4)
                pdf = io.BytesIO()
                im.save(pdf, "PDF", quality=99, subsampling=0)

            def render(snapshot, row, valves, pixels, region):
                with render_pdf(pdf.getvalue(), 1, pixels, region) as page:
                    return pipe.full_slide(page)

            self.provider.reset_mock()
            self.provider.side_effect = [
                self.tool({"resolution": 1024}),
                self.reply("PARTIAL_ANSWER\nDETAIL [8,30,72,75]\nSome labels."),
                self.reply("The arrow goes off-screen."),
                self.reply("Resolved [S1]."),
            ]
            with patch.object(self.m, "source_image", side_effect=render):
                result = await self.ask()
            self.assertIn("whole source page", result)
            with self.decode_image(self.sent_images()[0]) as page:
                self.assertEqual(page.size, (2 * width, 2 * height))
                for (x1, y1), (x2, y2) in zip(points, points[1:]):
                    for j in range(1, 10):
                        x = round(2 * (x1 + (x2 - x1) * j / 10))
                        y = round(2 * (y1 + (y2 - y1) * j / 10))
                        r, g, b = page.getpixel((x, y))
                        self.assertGreater(min(g, b) - r, 30)

    async def test_fallback_keeps_both_crops_and_avoids_repeating_rejection(self):
        self.reader.valves.HIGH_DETAIL_RETRIES = 3
        self.provider.side_effect = [
            self.tool({}),
            self.reply("PARTIAL_ANSWER\nDETAIL [5,5,18,21]\nOne match."),
            self.reply("PARTIAL_ANSWER\nDETAIL [78,8,95,20]\nTwo matches."),
            NS(status_code=422, body=b"SECRET"),
            self.reply("PARTIAL_ANSWER\nDETAIL [15,76,39,80]\nThree matches."),
            self.reply("Checked [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Checked", result)
        self.assertNotIn("SECRET", result)
        self.assertEqual(
            [len(self.sent_images(i)) for i in range(1, 6)], [1, 2, 3, 1, 1]
        )
        self.assertIn(
            "close-up [1.0, 1.0, 22.0, 25.0]% + close-up [74.0, 4.0, 99.0, 24.0]%",
            result,
        )
        with self.decode_image(self.sent_images(4)[0]) as panel:
            self.assertGreater(panel.getpixel((20, 20))[0], 230)
            self.assertGreater(panel.getpixel((20, 1500))[0], 230)
            self.assertGreater(panel.getpixel((20, panel.height - 5))[2], 230)
        self.assertEqual(self.reader.valves.VISION_MAX_IMAGE_EDGE, 4800)

    async def test_budget_preflights_the_sum_and_keeps_detail_before_context(self):
        self.reader.valves.HIGH_DETAIL_IMAGE_MIB = 1
        self.provider.side_effect = [
            self.tool({}),
            self.reply("PARTIAL_ANSWER\nDETAIL [15,10,30,25]\nOne fact."),
            self.reply("Found [S1]."),
        ]
        with (
            Image.effect_noise((960, 540), 40) as noise,
            Image.new("RGB", (800, 280), "blue") as crop,
        ):
            overview = pipe.full_slide(noise)
            zoom = pipe.full_slide(crop)
        with patch.object(self.m, "source_image", side_effect=[overview, zoom]):
            result = await self.ask()
        self.assertIn("Found [S1]", result)
        self.assertIn("fitted from", result)
        self.assertEqual(self.provider.await_count, 3)
        page, detail = self.sent_images()
        self.assertEqual(detail, zoom)
        self.assertNotEqual(page, overview)
        parts = self.provider.await_args.args[1]["messages"][0]["content"]
        self.assertLessEqual(pipe.detail_bytes(parts), 1048576)
        self.assertEqual(pipe.png_dimensions(overview), (960, 540))
        self.assertEqual(self.sent_images(1)[0], overview)
        self.assertIs(pipe.fit_detail(parts, 0), parts)
        self.assertIs(pipe.fit_detail(parts, 1048576), parts)

    async def test_cutoff_after_zoom_shows_both_edges_and_shared_landmarks(self):
        self.folder()
        self.provider.side_effect = [
            self.tool({"resolution": 1600}),
            self.reply("PARTIAL_ANSWER\nDETAIL [0,0,30,40]\nOne side only."),
            self.reply("NEED_MORE\nDETAIL OVERLAP\nThe right half is cut off."),
            self.reply("Both sides are visible [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Both sides are visible", result)
        self.assertEqual(self.provider.await_count, 4)
        self.assertIn("full coverage · left + right · 20% overlap", result)
        full, left, right = self.sent_images()
        self.assertEqual(full, self.sent_images(-2)[0])
        with self.decode_image(left) as a, self.decode_image(right) as b:
            self.assertEqual(a.size, (2880, 2400))
            self.assertEqual(b.size, a.size)
            self.assertGreater(a.getpixel((4, 20))[0], 230)
            self.assertGreater(b.getpixel((2875, 20))[2], 230)
            self.assertEqual(
                a.crop((1920, 0, 2880, 200)).tobytes(),
                b.crop((0, 0, 960, 200)).tobytes(),
            )

    async def test_closer_look_in_prose_and_rejected_views_recover_on_the_same_slide(
        self,
    ):
        self.folder()
        self.provider.side_effect = [
            self.tool({}),
            self.reply(
                "Some items are visible [S1]. PRIVATE exact boundaries cannot be verified. The key needs a closer look at the clipped right-hand labels."
            ),
            NS(status_code=400, body=b"unspecified SECRET"),
            self.reply(
                "PARTIAL_ANSWER\nDETAIL [80,40,100,65]\nOne value is still clipped."
            ),
            self.reply("Resolved both values [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Resolved both values", result)
        self.assertIn("full coverage", result)
        self.assertIn("HTTP 400", result)
        self.assertIn("single image · overview + close-up [40, 0, 100, 100]%", result)
        self.assertIn("detail 2", result)
        self.assertIn("source region [76.0, 36.0, 100, 69.0]%", result)
        self.assertEqual([len(self.sent_images(i)) for i in range(1, 5)], [1, 3, 1, 2])
        self.assertNotIn("PRIVATE", result + str(self.provider.await_args_list))
        self.assertNotIn("SECRET", result + str(self.provider.await_args_list))
        with self.decode_image(self.sent_images(3)[0]) as panel:
            self.assertLessEqual(max(panel.size), 3200)
            self.assertGreater(panel.getpixel((20, 20))[0], 230)
            self.assertGreater(panel.getpixel((1800, 20))[2], 230)
            self.assertGreater(panel.getpixel((20, 1240))[0], 230)
            self.assertGreater(panel.getpixel((panel.width - 10, 1240))[2], 230)

    async def test_high_can_turn_a_text_request_for_detail_into_a_read(self):
        self.provider.side_effect = [
            self.reply("The layout needs a closer look. I can read one label."),
            self.reply("Now visible [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Now visible", result)
        self.assertIn("closer look requested during text review", result)
        self.assertEqual(len(self.sent_images()), 1)

    async def test_unknown_rejection_without_a_clear_side_keeps_whole_page(self):
        self.provider.side_effect = [
            self.tool({}),
            self.reply("PARTIAL_ANSWER\nDETAIL OVERLAP\nBoth sides are clipped."),
            NS(status_code=422, body=b"SECRET"),
            self.reply("Recovered [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Recovered", result)
        self.assertIn("single whole page", result)
        self.assertEqual(self.provider.await_count, 4)
        with self.decode_image(self.sent_images()[0]) as page:
            self.assertEqual(page.size, (3200, 1600))

    async def test_rejected_zoom_obeys_non_retriable_failures_and_keeps_findings(self):
        for status, reason in [
            (401, b"secret"),
            (429, b"secret"),
            (400, b"content policy"),
        ]:
            with (
                self.subTest(status=status),
                patch.object(self.m, "source_image", return_value="image"),
            ):
                self.provider.reset_mock()
                self.provider.side_effect = [
                    self.tool({}),
                    self.reply(
                        "PARTIAL_ANSWER\nDETAIL [60,30,90,70]\nSupported fact [S1]."
                    ),
                    NS(status_code=status, body=reason),
                ]
                result = await self.ask()
                self.assertIn("Supported fact", result)
                self.assertNotIn("secret", result)
                self.assertEqual(self.provider.await_count, 3)

    def test_closer_look_requests_and_caveats(self):
        for text in (
            "I can identify the groups. A closer look is needed to verify the match.",
            "The numbers have poor contrast. I would need a closer view.",
            "One value is certain. The key needs a closer look.",
        ):
            partial, needed, _, _ = pipe.detail_signal(text)
            self.assertTrue(needed)
            self.assertIn(text, partial)
        for text in (
            "A closer look shows that both totals match.",
            "No closer look is needed. The answer is 42.",
            "I don't need a closer look. It's 42.",
            "Blue [S1]. The caption is clipped.",
        ):
            self.assertFalse(pipe.detail_signal(text)[1], text)

    async def test_repeat_opens_pair_then_rejected_payload_uses_whole_source(self):
        self.provider.side_effect = [
            self.tool({"resolution": 1600}),
            self.reply("PARTIAL_ANSWER\nDETAIL [5,5,30,40]\nOne fact [S1]."),
            self.reply("NEED_MORE\nDETAIL [5,5,30,40]\nStill too fine."),
            NS(status_code=400, body=b"Too many images. SECRET"),
            self.reply("Successful whole source [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Successful whole source", result)
        self.assertIn("single whole page", result)
        self.assertNotIn("SECRET", result)
        self.assertEqual(len(self.sent_images(-2)), 3)
        (whole,) = self.sent_images()
        with self.decode_image(whole) as im:
            self.assertEqual(im.size, (4800, 2400))

    async def test_whole_page_rejection_only_reduces_the_current_retry(self):
        self.folder()
        self.provider.side_effect = [
            self.tool({"resolution": 2400}),
            self.reply("PARTIAL_ANSWER\nDETAIL\nRed [S1]."),
            NS(status_code=400, body=b"unknown error SECRET"),
            self.reply("Resolved at intermediate size [S1]."),
            self.tool({}),
            self.reply("NEED_MORE\nDETAIL\nToo fine."),
            self.reply("Full size works [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Resolved at intermediate size", result)
        self.assertIn("Retrying the same whole page at up to 3200px", result)
        self.assertNotIn("SECRET", result)
        self.assertIn("Full size works", await self.ask())
        self.assertEqual(self.reader.valves.VISION_MAX_IMAGE_EDGE, 4800)
        self.assertEqual(self.provider.await_count, 7)
        for turn, edge in [(1, 2400), (2, 4800), (3, 3200), (5, 2400), (6, 4800)]:
            (image,) = self.sent_images(turn)
            with self.decode_image(image) as im:
                self.assertEqual(im.size, (edge, edge // 2))
            payload = self.provider.await_args_list[turn].args[1]
            self.assertEqual(payload["reasoning_effort"], "xhigh")
            self.assertNotIn("max_tokens", payload)

    async def test_rejected_large_page_leaves_a_read_for_a_partial_match(self):
        self.folder()
        self.provider.side_effect = [
            self.tool({"resolution": 2400}),
            self.reply("PARTIAL_ANSWER\nDETAIL\nSome groups visible."),
            NS(status_code=400, body=b"unknown upstream issue SECRET"),
            self.reply(
                "PARTIAL_ANSWER\nThirteen assignments are clear. Low contrast hides the rest [S1]."
            ),
            self.reply("All assignments verified [S1]."),
        ]
        result = await self.ask()
        self.assertIn("All assignments verified", result)
        self.assertIn("detail 1 · Retrying the same whole page at up to 3200px", result)
        self.assertIn("detail 2 · `render_slide_region` · full coverage", result)
        self.assertIn("4800×2400", result)
        self.assertIn("3200×1600", result)
        self.assertIn("MiB base64", result)
        self.assertIn("UTC", result)
        self.assertNotIn("SECRET", result)
        self.assertNotIn("Thirteen", str(self.provider.await_args.args[1]))
        self.assertEqual(self.provider.await_count, 5)
        self.assertEqual(len(self.sent_images()), 3)
        self.assertIn(
            "check every item independently", str(self.provider.await_args.args[1])
        )

    async def test_high_deployment_is_isolated_and_missing_model_fails_closed(self):
        self.reader.valves.HIGH_VISION_MODEL = "special"
        self.request.app.state.MODELS["special"] = {"id": "special"}
        self.provider.side_effect = [
            self.tool({"resolution": 1024}),
            self.reply("PARTIAL_ANSWER\nDETAIL [40,50,70,75]\nCheck this."),
            self.reply("High result [S1]."),
            self.reply("Low result [S1]."),
            self.reply("Medium result [S1]."),
        ]
        for level in ("High", "Low", "Medium"):
            result = await self.ask(level + ": " + self.q)
            self.assertIn(level + " result", result)
            self.assertEqual("High used HIGH_VISION_MODEL" in result, level == "High")
        self.assertEqual(
            [r.args[1]["model"] for r in self.provider.await_args_list],
            ["special", "special", "special", "vision", "vision"],
        )
        self.assertEqual(self.reader.valves.VISION_MODEL, "vision")
        self.reader.valves.HIGH_VISION_MODEL = "missing"
        self.assertIn("HIGH_VISION_MODEL was not found", await self.ask())
        self.assertEqual(self.provider.await_count, 5)
        self.assertIn("File.pdf", await self.ask("List decks"))

    async def test_rejection_respects_remaining_reads_and_preserves_partial(self):
        for status, reason, limit, expected in [
            (401, b"secret", 2, 3),
            (429, b"secret", 2, 3),
            (400, b"xhigh unsupported", 2, 3),
            (400, b"content policy", 2, 3),
            (400, b"unrecognized", 1, 4),
            (422, b"unrecognized", 2, 4),
            (413, b"secret", 2, 4),
            (400, b"image too large", 2, 4),
        ]:
            self.reader.valves.HIGH_DETAIL_RETRIES = limit
            self.provider.reset_mock()
            self.provider.side_effect = [
                self.tool({}),
                self.reply("PARTIAL_ANSWER\nDETAIL\nStill supported [S1]."),
                NS(status_code=status, body=reason),
                NS(status_code=400, body=b"secret"),
            ]
            with patch.object(self.m, "source_image", return_value="image") as render:
                result = await self.ask()
                self.assertIn("Still supported", result)
                self.assertNotIn("secret", result)
                self.assertEqual(self.provider.await_count, expected)
                self.assertEqual(
                    [c.args[3] for c in render.call_args_list],
                    [2400, 4800, 3200][: expected - 1],
                )

    async def test_shared_image_cap_applies_to_initial_read_overview_and_zoom(self):
        self.reader.valves.VISION_MAX_IMAGE_EDGE = 1600
        self.provider.side_effect = [
            self.tool({"resolution": 4800, "region": [0, 0, 0.4, 0.8]}),
            self.reply("NEED_MORE\nDETAIL OVERLAP\nThe right side is cut off."),
            self.reply("Both sides [S1]."),
        ]
        result = await self.ask()
        self.assertIn("up to 1600px each", result)
        self.assertEqual(len(self.sent_images(1)), 2)
        self.assertEqual(len(self.sent_images(2)), 3)
        for url in self.sent_images(1) + self.sent_images(2):
            with self.decode_image(url) as im:
                self.assertLessEqual(max(im.size), 1601)

    async def test_initial_native_crop_and_portrait_overlap(self):
        self.provider.side_effect = [
            self.tool({"region": [0, 0, 0.4, 1], "resolution": 1600}),
            self.reply("PARTIAL_ANSWER\nDETAIL [60,0,100,100]\nLeft only."),
            self.reply("Resolved [S1]."),
        ]
        self.assertIn("Resolved", await self.ask())
        self.assertEqual(len(self.sent_images()), 1)
        with self.decode_image(self.sent_images()[0]) as page:
            self.assertEqual(page.size, (4800, 2400))
            self.assertGreater(page.getpixel((8, 8))[0], 230)
            self.assertGreater(page.getpixel((4700, 8))[2], 230)
        im = Image.new("RGB", (80, 160), "red")
        review = pipe.SourceReview(
            None,
            None,
            pipe.Pipe.Valves(),
            None,
            pipe.image_url(im, 160),
            pipe.RenderRequest(),
            None,
        )
        review.render = AsyncMock(return_value="image")
        label, views = await review.prepare(None, True)
        self.assertIn("top + bottom", label)
        self.assertEqual([v[0] for v in views], [[0, 0, 100, 60], [0, 40, 100, 100]])
        self.assertIsNone(await review.prepare(None, True))
        self.assertEqual(review.render.await_count, 2)

    def test_explicit_overlap_and_supported_caveat(self):
        for answer in [
            "NEED_MORE\nDETAIL OVERLAP\nMore context needed.",
            "PARTIAL_ANSWER\nDETAIL [0,0,35,90]\nThe other side is clipped.",
            "PARTIAL_ANSWER\nThe path runs outside the supplied detail.",
            "I cannot verify the endpoint because it is cropped out.",
        ]:
            cleaned, needed, _, wide = pipe.detail_signal(answer)
            self.assertTrue(needed and wide)
            self.assertNotIn("DETAIL", cleaned)
        self.assertFalse(pipe.detail_signal("Blue [S1]. A footer is cut off.")[1])

    async def test_invalid_render_plan_is_discarded_only_selected_page_is_read(self):
        self.folder()
        for args, reason in [
            ({"page": 2}, "unexpected argument"),
            (
                {
                    "source": "https://SECRET",
                    "resolution": 4000,
                    "region": [0, 0, 0.5, 0.5],
                },
                "unexpected argument",
            ),
            ({"SECRET": "a private value"}, "unexpected argument"),
            ({"resolution": 999999}, "invalid resolution"),
            ({"resolution": True}, "invalid resolution"),
            ({"resolution": "2400"}, "invalid resolution"),
            ({"region": None}, "invalid region"),
            ({"region": [0, 0, 0.5]}, "incomplete region"),
            ({"region": [0, 0.5, 1, 0.1]}, "invalid region bounds"),
            ({"region": [0, 0, 1, 2]}, "invalid region bounds"),
            ({"region": [0, 0, 100, 100]}, "invalid region bounds"),
            ({"region": [0, 0, 0.001, 0.5]}, "invalid region bounds"),
        ]:
            with (
                self.subTest(args=args),
                patch.object(self.m, "source_image", return_value="image") as render,
            ):
                call = self.tool(args)
                with self.assertRaises(self.m.InvalidRenderArguments):
                    self.m.parse_render_request(
                        call["choices"][0]["message"]["tool_calls"][0]["function"], 1
                    )
                self.provider.reset_mock()
                self.provider.side_effect = [call, self.reply("Red [S1].")]
                result = await self.ask()
                self.assertIn("Red [S1]", result)
                self.assertIn("full-page fallback · " + reason, result)
                self.assertNotIn(
                    "SECRET", result + str(self.provider.await_args.args[1])
                )
                self.assertEqual(self.provider.await_count, 2)
                render.assert_called_once()
                snapshot, row, _, pixels, region = render.call_args.args
                self.assertEqual(row["source"], next(iter(snapshot["sources"])))
                self.assertEqual(
                    (row["deck"], row["page"], pixels, region),
                    ("File.pdf", 1, 2400, None),
                )

    async def test_recovered_render_still_allows_high_detail(self):
        self.folder()
        self.provider.side_effect = [
            self.tool({"region": None}),
            self.reply("NEED_MORE\nDETAIL [20,10,50,60]\nToo small."),
            self.reply("Red after zoom [S1]."),
        ]
        result = await self.ask()
        self.assertIn("Red after zoom", result)
        self.assertIn("full-page fallback", result)
        self.assertIn("source region", result)
        self.assertEqual(self.provider.await_count, 3)
        with self.decode_image(self.sent_images(-2)[0]) as im:
            self.assertEqual(im.size, (2400, 1200))
        self.assertEqual(self.sent_images(-2)[0], self.sent_images()[0])

    async def test_malformed_native_render_duplicate_and_json_fallback(self):
        bad = self.tool({})
        bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            "{SECRET"
        )
        double = self.tool({})
        double["choices"][0]["message"]["tool_calls"] *= 2
        for prefix in [
            [bad],
            [double],
            [self.reply('{"name":"render_slide_region","arguments":{')],
            [
                NS(status_code=400, body=b"tools unsupported"),
                self.reply(
                    '{"name":"render_slide_region","arguments":{"url":"SECRET"}}'
                ),
            ],
        ]:
            self.provider.reset_mock()
            self.provider.side_effect = [*prefix, self.reply("Recovered [S1].")]
            with patch.object(self.m, "source_image", return_value="image") as render:
                result = await self.ask()
                self.assertIn("Recovered", result)
                self.assertIn("full-page fallback", result)
                self.assertNotIn(
                    "SECRET", result + str(self.provider.await_args.args[1])
                )
                self.assertEqual(self.provider.await_count, len(prefix) + 1)
                render.assert_called_once()
                self.assertEqual(render.call_args.args[-2:], (2400, None))

    async def test_unknown_tool_and_mixed_calls_cannot_trigger_render(self):
        wrong = self.tool({})
        calls = wrong["choices"][0]["message"]["tool_calls"]
        calls[0]["function"]["name"] = "SECRET"
        for mixed in (False, True):
            if mixed:
                calls.extend(self.tool({})["choices"][0]["message"]["tool_calls"])
            self.provider.return_value = wrong
            with patch.object(self.m, "source_image") as render:
                result = await self.ask()
                render.assert_not_called()
                self.assertIn("unexpected tool", result)
                self.assertNotIn("SECRET", result)

    async def test_pair_rejects_crops_and_keeps_both_bound_pages(self):
        second = self.root / "decks" / "Second.pdf"
        Image.new("RGB", (600, 400), "white").save(second)
        with patch.object(documents, "DATA", self.root):
            documents.build(self.root / "decks", lexical=True, no_ocr=True)
        self.folder()
        self.provider.side_effect = [
            self.tool({"region": [0, 0, 0.8, 0.8]}),
            self.reply("Comparison [S1] [S2]."),
        ]
        with patch.object(self.m, "source_image", return_value="image") as render:
            result = await self.ask("Compare File.pdf page 1 with Second.pdf page 1")
            self.assertIn("Comparison", result)
            self.assertIn("crop requested for a comparison", result)
            self.assertEqual(
                [
                    (call.args[1]["deck"], *call.args[-2:])
                    for call in render.call_args_list
                ],
                [("File.pdf", 2400, None), ("Second.pdf", 2400, None)],
            )

    def test_renderer_itself_still_rejects_invalid_pages_and_bounds(self):
        library = package_model.read_library(self.root / "model_data.py")
        raw = base64.b64decode(next(iter(library["sources"].values())))
        for page, pixels, box in [
            (0, 2400, None),
            (2, 2400, None),
            (1, 50000, None),
            (1, 1600, [0, 0, 0, 0.1]),
        ]:
            with self.assertRaises(SourceError):
                render_pdf(raw, page, pixels, box)

    def test_private_extraction(self):
        path = package_model.extract_slide(self.root / "model_data.py", "File.pdf", 1)
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        with Image.open(path) as image:
            self.assertEqual(image.size, (2400, 1200))

    @unittest.skipUnless(shutil.which("openssl"), "local TLS fixture")
    def test_authenticated_renderer_respects_source_page_and_ca(self):
        token = "synthetic-test-" + "a" * 40
        cert = self.root / "renderer.crt"
        key = self.root / "renderer.key"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
                "-out",
                str(cert),
                "-keyout",
                str(key),
            ],
            check=True,
            capture_output=True,
        )
        lib = package_model.read_library(self.root / "model_data.py")
        service = renderer.server(
            ("127.0.0.1", 0), renderer.Library(lib), token, cert, key
        )
        self.addCleanup(service.server_close)
        threading.Thread(target=service.serve_forever, daemon=True).start()
        self.addCleanup(service.shutdown)
        vals = pipe.Pipe.Valves(
            RENDER_URL=f"https://127.0.0.1:{service.server_port}", RENDER_TOKEN=token
        )
        with self.assertRaisesRegex(SourceError, "Cannot reach"):
            pipe.check_renderer(vals)
        vals.RENDER_CA = cert.read_text()
        self.assertIn("renderer OK", pipe.check_renderer(vals))
        row = lib["slides"][0]
        self.assertTrue(
            pipe.source_image(lib, row, vals, 1200, [0, 0, 0.5, 0.5]).startswith(
                "data:image/png"
            )
        )
        with self.assertRaisesRegex(SourceError, "mismatch"):
            pipe.source_image(lib, dict(row, page=2), vals, 1200)
        vals.RENDER_TOKEN = "different"
        with self.assertRaisesRegex(SourceError, "401"):
            pipe.check_renderer(vals)
        vals.RENDER_URL = "http://localhost"
        with self.assertRaisesRegex(SourceError, "HTTPS"):
            pipe.check_renderer(vals)
