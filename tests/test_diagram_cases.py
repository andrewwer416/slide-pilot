"""Separate page retrieval, supported path reconstruction and answer scoring."""

import base64
import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

import diagram_benchmark as benchmark
from raster_trace import trace_raster
from slide_core import parse_question, rank_slides, render_pdf
from tests.diagram_cases import cases


class Benchmark(unittest.TestCase):
    def test_competing_guesses_and_entirely_unrelated_extras_count_as_false_links(self):
        truth = {"alpha": "south", "beta": "east", "gamma": "west", "delta": None}
        guesses = [
            ["south", "alpha"],
            ["alpha", "south"],  # same undirected edge
            ["beta", "east"],
            ["beta", "north"],  # a hedge isn't a correct answer
            ["delta", "south"],
            ["north", "west"],
        ]
        score = benchmark.score(truth, guesses)
        self.assertEqual(
            (score["hits"], score["false_links"], score["missing_links"]), (2, 3, 1)
        )
        self.assertEqual(
            (score["correct"], score["wrong"], score["abstain"]), (1, 1, 1)
        )
        self.assertEqual((score["false_match"], score["exact_pages"]), (1, 0))
        self.assertEqual(benchmark.score(truth, [])["withheld"], 1)
        # An uncompleted score sheet is different from an explicit abstention.
        for malformed in (None, {}, ["ab"], [["beta", ""]], [["alpha", 1]]):
            with self.assertRaises(ValueError):
                benchmark.score(truth, malformed)

    def test_library_traces_require_real_label_assignments(self):
        d = next(cases())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benchmark.export(root, [d], 1600)
            pdf = (root / "decks" / "Assembly.pdf").read_bytes()
            row = dict(deck="Assembly.pdf", page=1, slide=1, text=d.code, source="pdf")
            library = dict(
                format="pdf-v1",
                slides=[row],
                sources={"pdf": base64.b64encode(pdf).decode()},
            )
            output = io.StringIO()
            with (
                patch("package_model.read_library", return_value=library),
                redirect_stdout(output),
            ):
                path = root / "data.json"
                # There are two real strokes but no labels. The scorer must
                # never backfill their names from the fixture's known regions.
                self.assertEqual(
                    benchmark.library_answers(path, [d], 1600), {d.code: []}
                )
                self.assertIn("Paths without two labels 2/2", output.getvalue())
                row["ocr_boxes"] = [
                    [name, int(1.5 * x) - 45, int(1.5 * y) - 14, 90, 28]
                    for name, x, y in d.nodes
                ]
                found = benchmark.library_answers(path, [d], 1600)
                self.assertTrue(
                    benchmark.score(d.expected, found[d.code])["exact_pages"]
                )
                row["page"] = 2
                with self.assertRaises(ValueError):
                    benchmark.library_answers(path, [d], 1600)

    def test_export_pixels_and_page_lookup_with_perfect_transcription(self):
        diagrams = list(cases())
        self.assertEqual(len(set(d.code for d in diagrams)), len(diagrams))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benchmark.export(root, diagrams, 800)
            (pdf,) = (root / "decks").iterdir()
            with (root / "cases.csv").open(encoding="utf-8") as f:
                queries = list(csv.DictReader(f))
            key = json.loads((root / "answers.json").read_text())
            blanks = json.loads((root / "predictions.json").read_text())
            self.assertEqual(len(queries), len(diagrams))
            self.assertEqual(blanks, {d.code: None for d in diagrams})
            # This isolates the search engine from OCR and endpoint judgments.
            rows = [
                {
                    "deck": pdf.name,
                    "slide": n,
                    "text": f"Assembly | Assembly {d.code} | "
                    + " ".join(node[0] for node in d.nodes),
                }
                for n, d in enumerate(diagrams, 1)
            ]
            with (root / "labels.csv").open(encoding="utf-8") as f:
                word_queries = list(csv.DictReader(f))
            self.assertGreaterEqual(len(word_queries), 10)
            for item in word_queries:
                pages = {int(n) for n in item["expected_slides"].split("|")}
                ranked = rank_slides(rows, item["question"])
                self.assertLessEqual(pages, {r["slide"] for r in ranked[:3]})
            for n, (d, row) in enumerate(zip(diagrams, queries), 1):
                with self.subTest(case=d.name):
                    self.assertEqual(
                        benchmark.score(d.expected, key[d.code])["exact_pages"], 1
                    )
                    self.assertEqual(
                        (row["expected_deck"], int(row["expected_slides"])),
                        (pdf.name, n),
                    )
                    query = row["question"]
                    self.assertEqual(
                        parse_question(query, rows, False), (None, None, None)
                    )
                    self.assertEqual(rank_slides(rows, query)[0]["slide"], n)
                    pixels, _ = d.render(800)
                    difference = ImageChops.difference(render_pdf(pdf, n, 800), pixels)
                    self.assertIsNone(difference.getbbox())


class Paths(unittest.TestCase):
    def check_support(self, d, regions, edges):
        # Each returned polyline must stay on a stroke, including the middle
        # of each segment. Checking only endpoints would miss corner cutting.
        support = Image.new("1", (1600, 900))
        for line in d.strokes:
            draw = ImageDraw.Draw(support)
            draw.line(line, 1, 19)
            for x, y in (line[0], line[-1]):
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), 1)
        bounds = {r["id"]: r["box"] for r in regions}
        for edge in edges:
            if "tip" in edge:
                self.assertTrue(d.arrows)
                self.assertIn(edge["tip"], d.expected.values())
                self.assertIn(edge["tip"], (edge["a"], edge["b"]))
            self.assertTrue(0 < edge["confidence"] <= 1)
            self.assertGreaterEqual(len(edge["path"]), 2)
            for label, (x, y) in zip(("a", "b"), (edge["path"][0], edge["path"][-1])):
                left, top, right, bottom = bounds[edge[label]]
                self.assertTrue(left - 0.02 <= x <= right + 0.02)
                self.assertTrue(top - 0.04 <= y <= bottom + 0.04)
            path = [(x * 1600, y * 900) for x, y in edge["path"]]
            for (a, b), (x, y) in zip(path, path[1:]):
                steps = max(1, math.ceil(math.hypot(x - a, y - b) / 4))
                for i in range(steps + 1):
                    point = (
                        round(a + (x - a) * i / steps),
                        round(b + (y - b) * i / steps),
                    )
                    self.assertTrue(support.getpixel(point), (edge, point))

    def test_rotation_order_and_opaque_ids(self):
        # Same graph after a quarter turn, changing every region ID and
        # reversing the input order. No label or left-to-right shortcut works.
        for d in cases():
            if d.name not in (
                "cross",
                "elbows",
                "return",
                "divider",
                "crowded-icons",
                "fork",
            ):
                continue
            with self.subTest(case=d.name):
                image, regions = d.render()
                rotated = []
                names = {}
                for i, r in enumerate(regions):
                    x, y, right, bottom = r["box"]
                    names[str(i)] = r["id"]
                    rotated.append({"id": str(i), "box": [y, 1 - right, bottom, 1 - x]})
                edges = trace_raster(
                    image.transpose(Image.Transpose.ROTATE_90), rotated[::-1]
                )
                pairs = [[names[e["a"]], names[e["b"]]] for e in edges]
                self.assertTrue(
                    benchmark.score(d.expected, pairs)["exact_pages"], pairs
                )

    def test_paths_at_native_and_reduced_size(self):
        for width in (1600, 800):
            for d in cases():
                with self.subTest(width=width, case=d.name):
                    image, regions = d.render(width)
                    self.assertEqual(
                        {r["id"] for r in regions}, {n[0] for n in d.nodes}
                    )
                    edges = trace_raster(image, regions)
                    self.check_support(d, regions, edges)
                    pairs = [[e["a"], e["b"]] for e in edges]
                    result = benchmark.score(d.expected, pairs)
                    self.assertEqual(result["false_links"], 0, pairs)
                    # At reduced scale the 1px bare-label strokes can lose
                    # their terminals. This benchmark supplies no text-type
                    # hint. Shallow and multiway crossings must still pass.
                    if width == 1600 or d.name != "bare-labels":
                        self.assertEqual(result["missing_links"], 0, pairs)
