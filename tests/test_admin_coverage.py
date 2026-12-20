"""Visual index diagnostics on synthetic pages and standalone Functions."""

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

import documents
import package_model
import pipe
import visual_index


class CoverageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdf = self.root / "sample.pdf"
        with Image.new("RGB", (120, 80), "white") as image:
            image.save(self.pdf)
        self.pages = [
            dict(
                page=n, slide=n, path=self.pdf.name, revision="abc", boxes=[], native=""
            )
            for n in (1, 2, 3)
        ]
        self.pages[-1]["native_content_only"] = True

    def build(self, **kwargs):
        with (
            patch.dict(os.environ, OCR_LANG="eng"),
            patch.object(documents, "DATA", self.root),
            patch.object(documents, "pages", return_value=self.pages),
            patch.object(documents, "page_graph", return_value=None),
            redirect_stdout(io.StringIO()) as log,
        ):
            documents.build(self.pdf, lexical=True, **kwargs)
        self.assertEqual(log.getvalue().count("Visual indexing v2"), 1)
        index = json.loads((self.root / "index.json").read_bytes())
        self.assertTrue(all("visual_index" not in row for row in index["slides"]))
        return index["visual_index"]

    def test_empty_cache_hit_counts_and_failed_stage_is_retried(self):
        layout = Mock(return_value=None)
        endpoints = Mock(side_effect=[None, OSError(), None])
        with (
            patch.object(documents, "require_visual_index", return_value=True) as ready,
            patch.object(visual_index, "reviewers", return_value=(layout, endpoints)),
        ):
            first = self.build()
            ready.assert_called_once_with()
            self.assertEqual(
                first,
                dict(version=2, eligible=2, reviewed=1, degraded=1, native_skipped=1),
            )
            self.assertEqual(self.build(), dict(first, reviewed=2, degraded=0))
            self.assertEqual((layout.call_count, endpoints.call_count), (3, 3))

    def test_failed_preflight_cannot_cache_incomplete_review(self):
        measure = Mock(return_value=None)
        modules = {
            "layout_review.captions": NS(
                require_verifier=Mock(side_effect=RuntimeError("missing OCR data"))
            ),
            "photo_review.review": NS(engine=Mock()),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(visual_index, "reviewers", return_value=(measure, measure)),
        ):
            self.assertEqual(self.build()["degraded"], 2)
            modules["photo_review.review"].engine.assert_called_once_with()
            modules["layout_review.captions"].require_verifier.assert_called_once_with()
            measure.assert_not_called()
            self.assertFalse((self.root / "visual").exists())
            with self.assertRaises(RuntimeError):
                visual_index.require_visual_index(building=True)

    def test_ocr_disabled_and_native_only_skip_preflight(self):
        with patch.object(documents, "require_visual_index") as ready:
            self.assertEqual(self.build(no_ocr=True)["degraded"], 2)
            self.pages = self.pages[-1:]
            self.assertEqual(self.build()["eligible"], 0)
            ready.assert_not_called()

    def test_old_and_invalid_metadata(self):
        snapshot = dict(slides=self.pages)
        expected = pipe.visual_index_status(snapshot)
        self.assertIn("coverage unavailable", expected)
        valid = self.build(no_ocr=True)
        for bad in (
            None,
            [],
            {},
            dict(valid, version=3),
            dict(valid, native_skipped=True),
            dict(valid, degraded="private"),
            dict(valid, reviewed=-1, degraded=3),
            dict(valid, reviewed=1),
            dict(valid, native_skipped=2),
        ):
            self.assertEqual(
                pipe.visual_index_status(dict(snapshot, visual_index=bad)), expected
            )

    def test_exported_library_checks_require_approved_admin(self):
        empty = Mock(return_value=None)
        with (
            patch.object(documents, "require_visual_index", return_value=True),
            patch.object(visual_index, "reviewers", return_value=(empty, empty)),
        ):
            self.build()
        body = {"messages": [dict(role="user", content="Check library")]}
        for mode, publish in (
            ("split", package_model.export),
            ("folder", package_model.export_folder),
        ):
            publish(self.root, self.root / mode, "Demo", mode)
            module = {"__name__": "standalone"}
            exec((self.root / f"{mode}.py").read_text(), module)
            reader = module["Pipe"]()
            reader.valves.ALLOWED_USERS = "ok"
            reader.valves.LIBRARY_DIR = str(self.root / "folder_library")
            fetch = AsyncMock()
            if mode == "split":
                data = json.loads((self.root / "split_data.json").read_bytes())[0]
                fetch.return_value = NS(**data)
            services = {
                "open_webui.models.functions": NS(
                    Functions=NS(get_function_by_id=fetch)
                )
            }
            with patch.dict(sys.modules, services):
                for who in (
                    dict(role="user", id="ok"),
                    dict(role="admin", id="blocked"),
                ):
                    self.assertIn("Access denied", asyncio.run(reader.pipe(body, who)))
                fetch.assert_not_awaited()
                result = asyncio.run(reader.pipe(body, dict(role="admin", id="ok")))
                self.assertIn("Visual indexing v2 reviewed 2/2", result)
                self.assertIn("0 degraded", result)
                self.assertIn("Skipped 1 with simple native content", result)
                if mode == "folder":
                    self.assertIn("first page rendered locally", result)
                    fetch.assert_not_awaited()
                else:
                    self.assertIn("Library index loaded", result)
                    fetch.assert_awaited_once_with("split_data")

    def test_folder_renderer_keeps_url_clearable_and_never_calls_remote(self):
        with (
            patch.object(pipe, "FOLDER_ID", "local"),
            patch.object(pipe, "remote_request") as remote,
        ):
            fields = pipe.Pipe.Valves.model_json_schema()["properties"]
            self.assertIn("stay blank", fields["RENDER_URL"]["description"])
            valves = pipe.Pipe.Valves(RENDER_URL="https://legacy.invalid")
            with self.assertRaisesRegex(pipe.SourceError, "Clear RENDER_URL"):
                pipe.check_renderer(valves)
            valves.RENDER_URL = ""
            with patch.dict(sys.modules, {"pypdfium2": None}):
                report = pipe.check_renderer(valves)
            self.assertIn("require local PDFium", report)
            self.assertNotIn("separate renderer", report)
            remote.assert_not_called()
