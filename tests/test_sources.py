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

    async def test_wrong_source_or_invalid_bounds_fail_closed(self):
        for args in [
            {"page": 2},
            {"source": "https://host"},
            {"resolution": 999999},
            {"resolution": True},
            {"region": [0, 0, 0.5]},
            {"region": [0, 0.5, 1, 0.1]},
            {"region": [0, 0, 1, 2]},
        ]:
            self.provider.return_value = self.tool(args)
            with patch.object(self.m, "source_image") as render:
                result = await self.ask()
                self.assertIn("Invalid slide render request", result)
                render.assert_not_called()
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
