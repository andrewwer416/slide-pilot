"""Build the actual import file and exercise the Pipe without a running Open WebUI."""

import asyncio
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
        spoofed = {
            "messages": [{"role": "user", "content": "List decks"}],
            "__user__": self.user,
        }
        with patch.object(
            pipe, "library", side_effect=AssertionError("accessed library")
        ):
            for who in (None, self.admin, self.user):
                self.assertIn("Access denied", asyncio.run(model.pipe(spoofed, who)))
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
