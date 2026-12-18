"""Build the actual import file and exercise the Pipe without a running Open WebUI."""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

import connectors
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

    def ask_with_responses(
        self,
        replies,
        question="Where does Juniper lead?",
        *,
        auto=True,
        two=False,
        diagram=None,
    ):
        self.row["diagram"] = diagram or {
            "segments": 15,
            "skipped": 0,
            "paths": [
                {
                    "ends": ["Juniper", f"Destination {i}"],
                    "parts": 1,
                    "direction": "forward",
                    "attached": False,
                    "box": [10, 10, 80, 60],
                }
                for i in range(15)
            ],
        }
        module = self.build(True)
        model = module.Pipe()
        model.valves.ALLOWED_USERS = "002"
        model.valves.VISION_MODEL = "vision"
        model.valves.EMBED_MODEL = "nemotron"
        model.valves.AUTO_ZOOM = auto
        if two:
            rows = module.library()["slides"]
            rows.append(dict(rows[0], slide=7))
        users = SimpleNamespace(
            Users=SimpleNamespace(get_user_by_id=AsyncMock(return_value=self.user))
        )
        with (
            patch.dict(sys.modules, {"open_webui.models.users": users}),
            patch.object(module, "query_embedding", return_value=[1, 0]) as query,
            patch.object(module, "read_slides", side_effect=replies) as vision,
        ):
            body = {"messages": [{"role": "user", "content": question}]}
            response = asyncio.run(model.pipe(body, self.user))
        inputs = [c.args[-1] for c in vision.await_args_list]
        return response, inputs, query.await_count

    def test_bar_measurements_survive_inconclusive_model(self):
        ((_, root, dims),) = connectors.slides("tests/handoffs.pptx")
        native = " ".join(t.text or "" for t in root.findall(".//{*}t"))
        diagram = connectors.trace(root, dims, native)
        unclear = "UNSUPPORTED. The teal connector lines are not resolvable into labeled paths."
        answer, inputs, embeds = self.ask_with_responses(
            [unclear, unclear],
            "Which segment of the bar for each element on slide 3?",
            diagram=diagram,
        )
        self.assertEqual((len(inputs), embeds), (2, 0))
        for parts in inputs:
            self.assertIn('"element": "Alder"', str(parts))
            self.assertIn('"label": "Build"', str(parts))
            self.assertNotIn("unresolved line segments", str(parts))
        self.assertEqual(answer.count("Bar position"), 5)
        self.assertIn(
            "`Cedar` · 40% from left (top edge) · on or near a divider", answer
        )
        self.assertIn("segment 4 of 5 (60–85%) · `Review`", answer)

    def test_readability_fallback(self):
        text = "The thin connector lines are not clearly readable enough to correctly match elements of the diagram."
        answer, inputs, embeds = self.ask_with_responses([text, "To Archive [S1]."])
        self.assertEqual(embeds, 1)
        self.assertIn("To Archive [S1]", answer)
        self.assertIn("Checked enlarged views", answer)
        first, second = inputs
        self.assertIn("NEEDS_DETAIL", first[0]["text"])
        self.assertNotIn(text, str(second))
        self.assertNotIn("Destination 14", str(first))
        self.assertIn("Destination 14", str(second))
        self.assertEqual(sum(p["type"] == "image_url" for p in second), 3)
        self.assertIn("overlapping detail", str(second))

    def test_targeted_retry_preserves_source_order(self):
        out, inputs, embeds = self.ask_with_responses(
            ["NEEDS_DETAIL [S2]", "Archive [S2]"], two=True
        )
        self.assertEqual(embeds, 1)
        self.assertIn("[S2] Quarterly.pptx · slide 7", out)
        self.assertNotIn("NEEDS_DETAIL", out)
        self.assertEqual(len(inputs), 2)
        labels = [
            p["text"] for p in inputs[-1] if "overlapping detail" in p.get("text", "")
        ]
        self.assertEqual(len(labels), 2)
        self.assertTrue(all("[S2] slide number 7" in label for label in labels))
        self.assertEqual(sum(p["type"] == "image_url" for p in inputs[-1]), 4)

    def test_uncertainty_stops_after_one_review(self):
        out, inputs, embeds = self.ask_with_responses(
            ["UNSUPPORTED. Arrowhead too faint.", "NEEDS_DETAIL [S1]"], two=True
        )
        self.assertEqual((len(inputs), embeds), (2, 1))
        self.assertEqual(sum(p["type"] == "image_url" for p in inputs[-1]), 4)
        self.assertIn("still unclear", out)
        self.assertIn("Geometry candidate", out)
        self.assertNotIn("NEEDS_DETAIL", out)
        out, inputs, _ = self.ask_with_responses(
            ["NEEDS_DETAIL [S1]", RuntimeError("secret")]
        )
        self.assertIn("could not be checked", out)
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
        ]:
            with self.subTest(answer=answer):
                _, inputs, embeds = self.ask_with_responses([answer])
                self.assertEqual((len(inputs), embeds), (1, 1))
        _, inputs, _ = self.ask_with_responses(
            ["UNSUPPORTED. Lines unreadable."], auto=False
        )
        self.assertEqual(len(inputs), 1)
        self.assertNotIn("NEEDS_DETAIL", inputs[0][0]["text"])
        _, inputs, embeds = self.ask_with_responses(
            ["UNSUPPORTED. Illegible."], "Zoom: Describe slide 3"
        )
        self.assertEqual((len(inputs), embeds), (1, 0))
        self.assertIn("overlapping detail", str(inputs[0]))
