"""Pixel-only connector tests. No renderer metadata is passed to the tracer."""

import base64
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from package_model import read_library
from raster_trace import trace_raster
from slide_core import render_pdf


class RasterTrace(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (800, 500), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.regions = []

    def node(self, name, x, y):
        box = (x - 30, y - 20, x + 30, y + 20)
        self.draw.rectangle(box, fill="#4c5e83")
        self.regions.append(
            {"id": name, "box": [v / d for v, d in zip(box, self.image.size * 2)]}
        )

    def test_hairline_crossing_vs_marked_junction(self):
        for name, position in zip(
            "ADBC", [(50, 250), (400, 450), (750, 250), (400, 50)]
        ):
            self.node(name, *position)
        self.draw.line([(80, 250), (720, 250)], "black")
        self.draw.line([(400, 70), (400, 430)], "black")
        links = trace_raster(self.image, self.regions)
        self.assertEqual(
            sorted(sorted((a["a"], a["b"])) for a in links), [["A", "B"], ["C", "D"]]
        )
        self.assertTrue(all("tip" not in link for link in links))
        self.draw.ellipse((394, 244, 406, 256), fill="black")
        self.assertEqual(trace_raster(self.image, self.regions), [])

    def test_turns_on_dark_background_and_gap(self):
        self.draw.rectangle((0, 0, 799, 499), fill="#22232b")
        self.node("Start", 50, 75)
        self.node("End", 750, 425)
        self.draw.line(
            [(80, 75), (610, 75), (610, 230), (200, 230), (200, 425), (720, 425)],
            fill="#88cdde",
            width=2,
        )
        (link,) = trace_raster(self.image, self.regions)
        self.assertEqual({link["a"], link["b"]}, {"Start", "End"})
        self.assertGreaterEqual(len(link["path"]), 6)
        for x, y in [(610, 75), (610, 230), (200, 230), (200, 425)]:
            self.assertTrue(
                any(
                    abs(u * 800 - x) < 4 and abs(v * 500 - y) < 4
                    for u, v in link["path"]
                )
            )
        self.draw.rectangle((300, 220, 304, 240), fill="#22232b")
        self.assertEqual(trace_raster(self.image, self.regions), [])

    def test_bare_label_spacing_requires_a_facing_terminal(self):
        self.node("A", 50, 250)
        self.node("B", 750, 250)
        for region in self.regions:
            region["bare"] = True
        self.draw.line([(87, 250), (712, 250)], fill="black")
        self.assertEqual(len(trace_raster(self.image, self.regions)), 1)
        # The same gap is insufficient if the line heads past the label.
        self.draw.line([(712, 250), (712, 230)], fill="black")
        self.assertEqual(trace_raster(self.image, self.regions), [])

    def test_no_inference_on_boundary_or_branch(self):
        self.node("One", 50, 250)
        self.node("Two", 750, 230)
        self.node("Three", 750, 270)
        self.draw.line([(80, 250), (719, 249)], fill="black")
        self.assertEqual(trace_raster(self.image, self.regions), [])
        self.draw.line([(400, 250), (400, 480)], fill="black")
        self.assertEqual(trace_raster(self.image, self.regions[:2]), [])

    def test_published_flows_reverse_arrow_on_same_two_boxes(self):
        source = (
            Path(__file__).resolve().parents[1] / "dist" / "slide_pilot_demo_data.json"
        )
        if not source.exists():
            self.skipTest(
                "The generated demo library is outside the Docker build context."
            )
        library = read_library(source)
        regions = [
            {"id": "Quartz", "box": [0.136, 0.367, 0.385, 0.531]},
            {"id": "Archive", "box": [0.616, 0.367, 0.865, 0.531]},
        ]
        for slide, target in [(2, "Archive"), (3, "Quartz")]:
            with self.subTest(slide=slide):
                row = next(
                    r
                    for r in library["slides"]
                    if r["deck"] == "flows.pptx" and r["slide"] == slide
                )
                pdf = base64.b64decode(library["sources"][row["source"]])
                with render_pdf(pdf, row["page"], 1600) as image:
                    (link,) = trace_raster(image, regions)
                self.assertEqual({link["a"], link["b"]}, {"Quartz", "Archive"})
                self.assertEqual(link.get("tip"), target)

    def test_malformed_boxes_and_resource_limits(self):
        self.node("One", 50, 250)
        self.node("Two", 750, 250)
        self.draw.line([(80, 250), (720, 250)], "black")
        self.assertEqual(len(trace_raster(self.image, self.regions)), 1)
        bad = {"id": "bad", "box": [0, 0, float("nan"), 1]}
        for regions in [self.regions + [bad], self.regions * 2, self.regions * 100]:
            self.assertEqual(trace_raster(self.image, regions), [])
        oversized = Image.new("RGB", (5100, 200), "white")
        self.assertEqual(trace_raster(oversized, self.regions), [])
        for x in range(0, 800, 2):
            self.draw.line([(x, 0), (x, 499)], fill="black")
        self.assertEqual(trace_raster(self.image, self.regions), [])
