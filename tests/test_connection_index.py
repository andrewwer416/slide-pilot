"""Regression gates for offline path retrieval and messy PowerPoint drawings."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image, ImageDraw

import connector_evidence as ev
import documents
import field_benchmark as field
import pipe
import reader_benchmark
from path_benchmark import questions
from slide_core import connection_graph, rank_slides, render_pdf, shortlist
from tests.field_cases import TRUTH, drawings, write_pptx
from tests.test_connector_evidence import pdf_fixture


def example_row(slide, opposite=False):
    labels = ["Alder", "Canyon", "Birch", "Delta"]
    paths = [
        dict(
            a="0",
            b="3" if opposite else "1",
            method="PDF",
            path=[[0.1, 0.1], [0.9, 0.9]],
        ),
        dict(
            a="2",
            b="1" if opposite else "3",
            method="PDF",
            path=[[0.1, 0.9], [0.9, 0.1]],
        ),
    ]
    graph = dict(
        nodes=[dict(id=str(i), label=v) for i, v in enumerate(labels)],
        paths=paths,
        page=slide,
        revision="tested",
    )
    return dict(
        deck="Roles.pdf",
        text="Roles | Alder Birch Canyon Delta | ",
        slide=slide,
        page=slide,
        revision="tested",
        connections=graph,
    )


class ConnectionIndex(unittest.IsolatedAsyncioTestCase):
    def test_pair_ranking_is_relation_specific(self):
        rows = [example_row(i) for i in range(1, 32)] + [example_row(32, True)]
        for query in (
            "Which page has a line between Alder and Delta?",
            "Does Delta connect to Alder?",
        ):
            result = rank_slides(rows, query)
            self.assertEqual(result[0]["slide"], 32)
            self.assertIn("measured path", pipe.search_report(result[:1], False))
            self.assertEqual(shortlist(result[:25], list(range(25)))[0]["slide"], 32)
        matches = rank_slides(rows, "Which slides contain both Alder and Delta?")
        self.assertTrue(all(r["scores"].get("both_labels") for r in matches))
        self.assertTrue(all("path_match" not in r["scores"] for r in matches))
        self.assertEqual(len(list(questions())), 12)

    def test_page_and_revision_must_match(self):
        r = example_row(1)
        for k, v in (("revision", "replacement"), ("page", 2)):
            stale = {**r, k: v}
            self.assertIsNone(connection_graph(stale))
            self.assertIn("No indexed path", pipe.links_report([stale], "Alder"))
        self.assertIn("No indexed path", pipe.links_report([r], "Alder | Delta"))
        self.assertIn("Canyon", pipe.links_report([r], "Alder"))
        self.assertNotIn("Alder", pipe.links_report([r], "Birch"))
        self.assertNotIn("Alder", pipe.links_report([r], "ld"))

    async def test_cached_measurements_bypass_render_and_provider(self):
        row = example_row(1)
        model = pipe.Pipe()
        model.valves.ALLOWED_USERS = "reviewer"

        def body(q):
            return {"messages": [dict(role="user", content=q)]}

        with (
            patch.object(pipe, "FOLDER_ID", "private"),
            patch.object(
                pipe,
                "load_library",
                return_value=dict(slides=[row], sources={"doc": 1}, style="vllm"),
            ),
            patch.object(
                pipe, "rendered_view", side_effect=AssertionError("unexpected renderer")
            ),
        ):
            for command in ("Links: Alder | Canyon", "Trace: Roles.pdf slide 1"):
                self.assertIn(
                    "Access denied",
                    await model.pipe(body(command), dict(role="user", id="other")),
                )
                result = await model.pipe(
                    body(command), dict(role="user", id="reviewer")
                )
                self.assertIn("Alder", result)
                self.assertIn("Canyon", result)
                self.assertIn("no model call", result)

    def test_repeated_wrong_answer_cannot_override_unique_named_path(self):
        reply = (
            "| Item | Finding |\n| --- | --- |\n| Alder | Delta |\n| Birch | Canyon |"
        )
        revised, count = pipe.check_named_matches(reply, example_row(1))
        self.assertEqual(count, 2)
        self.assertNotIn("| Alder | Delta |", revised)
        self.assertEqual(
            pipe.check_named_matches(reply, example_row(1, True)), (reply, 0)
        )
        self.assertEqual(
            pipe.check_named_matches("Free text", example_row(1)), ("Free text", 0)
        )
        row = example_row(1)
        row["connections"]["paths"].append(dict(a="0", b="3"))
        self.assertEqual(pipe.check_named_matches(reply, row)[1], 1)

    def test_cached_graph_avoids_remeasurement_and_invalidates_on_new_ocr(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(documents, "DATA", Path(tmp)),
        ):
            (Path(tmp) / "one.pdf").write_bytes(pdf_fixture())
            row = dict(
                page=1,
                slide=1,
                revision="sample",
                native="One",
                boxes=[],
                vector_key="pdf-1",
                path="one.pdf",
            )
            first = documents.page_graph(row, "eng")
            self.assertEqual(len(first["paths"]), 2)
            with patch.object(
                documents, "measure_connectors", wraps=ev.measure_connectors
            ) as detect:
                again = documents.page_graph(row, "eng")
                self.assertEqual(json.loads(json.dumps(first)), again)
                detect.assert_not_called()
                documents.page_graph(
                    dict(row, boxes=[["Word", 100, 75, 20, 22]]), "eng"
                )
                detect.assert_called_once()

    def test_short_overlap_allowed_but_shared_run_is_ambiguous(self):
        a = ("ink", [(0, 0), (32, 0)])
        b = ("ink", [(30, 0), (60, 0)])
        c = ("ink", [(5, 0), (30, 0)])
        merged = ev._overlapping_pieces([a, b])
        self.assertEqual(merged, [("ink", [(0, 0), (60, 0)])])
        self.assertEqual(ev._overlapping_pieces([a, c]), [])
        self.assertEqual(
            len(ev._overlapping_pieces([a, ("ink", [(33, 0), (60, 0)])])), 2
        )

    def test_ocr_mask_cannot_turn_a_long_rule_into_a_short_connector(self):
        layer = Image.new("L", (1000, 600))
        draw = ImageDraw.Draw(layer)
        nodes = {"a": dict(bare=True, box=(0.1, 0.45, 0.2, 0.55))}
        link = dict(a="a", b="b", path=[[0.201, 0.5], [0.9, 0.5]])
        draw.line((201, 300, 900, 300), fill=120)
        self.assertFalse(ev._crosses_text(layer, link, nodes))
        draw.line((31, 300, 980, 300), fill=120)
        self.assertTrue(ev._crosses_text(layer, link, nodes))


class PhotoDeck(unittest.TestCase):
    def test_deck_has_independent_photos_gradients_and_split_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Field.pptx"
            write_pptx(path)
            self.assertEqual(documents.visible_numbers(path), list(range(1, 13)))
            with ZipFile(path) as z:
                for i in range(1, 13):
                    xml = z.read(f"ppt/slides/slide{i}.xml")
                    self.assertEqual(xml.count(b"<p:pic>"), 9)
                    self.assertEqual(xml.count(b"<a:srcRect"), 9)
                    self.assertEqual(xml.count(b"<a:gs pos="), 5)
                    self.assertNotIn(b"headEnd", xml)
                    self.assertNotIn(b"tailEnd", xml)
                    self.assertGreater(xml.count(b"<p:cxnSp>"), 4)
                self.assertIn(b"lgDash", z.read("ppt/slides/slide4.xml"))
                self.assertFalse(any("answer" in n for n in z.namelist()))

    def test_replay_rejects_the_same_slide_number_in_a_different_copy(self):
        d = next(reader_benchmark.field_cases("Field.pptx"))
        prompt = reader_benchmark.prompts(d, 1)["pinned"]
        self.assertIn("Field.pptx slide 1", prompt)
        self.assertNotIn("forklift | pallet", prompt)
        text = "| Item | Finding |\n| --- | --- |\n" + "".join(
            f"| {k} | {v or 'Unresolved'} |\n" for k, v in d.expected.items()
        )
        for deck, want in (("Field.pptx", 1), ("Pixels1600.pdf", 0)):
            score, _ = reader_benchmark.score_reply(
                d, 1, "pinned", text + f"[S1] {deck} · slide 1"
            )
            self.assertEqual(score["exact_pages"], want)

    @unittest.skipUnless(shutil.which("soffice"), "LibreOffice integration")
    def test_real_photo_clips_shared_lines_and_dashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Field.pptx"
            write_pptx(path)
            pdf, _ = documents.export(path, Path(tmp))
            fixtures = list(drawings())
            for number in (1, 2, 4, 5, 6, 7):
                _, style, layout, _, _ = fixtures[number - 1]
                with (
                    self.subTest(number=number),
                    render_pdf(pdf, number, 2400) as image,
                ):
                    nodes, paths = ev.measure_connectors(image, dict(page=number), pdf)
                    self.assertTrue(all(p["method"] == "PDF" for p in paths))
                    row = dict(
                        page=number,
                        revision="r",
                        connections=dict(
                            page=number, revision="r", nodes=nodes, paths=paths
                        ),
                    )
                    counts, _ = field.grade(row, layout, style, TRUTH[number - 1])
                    self.assertEqual(counts["false_links"], 0)
                    self.assertEqual(counts["exact_pages"], 1)
                if number == 1:
                    with render_pdf(pdf, number, 1600) as flat:
                        nodes, paths = ev.measure_connectors(flat, dict(page=number))
                        self.assertEqual(len(nodes), 9)
                        self.assertTrue(all(p["method"] == "raster" for p in paths))
                        row["connections"].update(nodes=nodes, paths=paths)
                        counts, _ = field.grade(row, layout, style, TRUTH[number - 1])
                        self.assertEqual(counts["exact_pages"], 1)
