"""Verify extraction, packaging, retrieval and the actual High retry path separately."""

import base64
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont

import connector_evidence as ev
import documents
import package_model
import pipe
import reader_benchmark
from diagram_benchmark import export
from slide_core import rank_slides, render_pdf, shortlist
from tests.diagram_cases import cases


def pdf_fixture():
    """Small vector PDF with two crossing polylines and a nearby unconnected label."""
    stream = b"""0 0 0 rg
BT /F1 13 Tf 42 304 Td (One) Tj ET
BT /F1 13 Tf 38 84 Td (Two) Tj ET
BT /F1 13 Tf 528 304 Td (Three) Tj ET
BT /F1 13 Tf 528 84 Td (Four) Tj ET
BT /F1 13 Tf 205 178 Td (Decoy) Tj ET
0 0 0 RG .25 w
20 290 70 36 re S
20 70 70 36 re S
510 290 70 36 re S
510 70 70 36 re S
q 1 0 0 1 90 88 cm
0 220 m 70 220 l 70 180 l S
420 0 m 320 0 l 70 180 l S
0 0 m 420 220 l S Q
"""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 400] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    trailer = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % position for position in offsets)
    return data + b"trailer << /Root 1 0 R /Size 6 >>\nstartxref\n%d\n%%%%EOF" % trailer


def records(pdf, page=1, edge=1600):
    with render_pdf(pdf, page, edge) as image:
        regions, paths = ev.measure_connectors(image, dict(page=page), pdf)
        return [r for r, _ in ev.connector_records(regions, paths, "")]


def pairs(values):
    return {frozenset([rec["A"]["label"], rec["B"]["label"]]) for rec in values}


class Measurements(unittest.TestCase):
    def test_private_trace_export_matches_coordinates_and_sheets(self):
        pdf = pdf_fixture()
        row = dict(page=1, slide=7, deck="A.pdf", revision="test", source="a")
        library = dict(
            slides=[row], format="pdf-v1", sources={"a": base64.b64encode(pdf).decode()}
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(package_model, "read_library", return_value=library),
        ):
            location = package_model.extract_slide(
                Path(tmp) / "model_data.json", "A.pdf", 7, trace=True
            )
            self.assertEqual(location.stat().st_mode & 0o077, 0)
            report = json.loads((location / "paths.json").read_bytes())
            self.assertEqual((report["slide"], report["page"]), (7, 1))
            self.assertEqual(pairs(report["paths"]), pairs(records(pdf)))
            with Image.open(location / "pairs-01.png") as sheet:
                sheet.verify()
            with self.assertRaises(ValueError):
                package_model.extract_slide(
                    Path(tmp) / "model_data.json", "A.pdf", 1, trace=True
                )

    def test_thin_vector_crossing_translated_ctm_and_rotation(self):
        pdf = pdf_fixture()
        for angle in range(0, 360, 90):
            with self.subTest(angle=angle), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "rotated.pdf"
                with pdfium.PdfDocument(pdf) as document:
                    page = document[0]
                    page.set_rotation(angle)
                    page.set_cropbox(5, 5, 595, 395)
                    document.save(output)
                routes = records(output)
                self.assertEqual(
                    pairs(routes),
                    {frozenset(["One", "Four"]), frozenset(["Two", "Three"])},
                )
                self.assertTrue(
                    all(
                        r["method"] == "PDF" and "possible_arrowhead" not in r
                        for r in routes
                    )
                )

    def test_do_not_join_nearby_paths_or_turn_at_a_fork(self):
        strokes = [
            ("red", [(0, 0), (50, 0)]),
            ("red", [(51, 0), (80, 0)]),
            ("blue", [(50, 0), (50, 40)]),
        ]
        self.assertEqual(len(list(ev._join_strokes(strokes))), 3)
        branch = [("red", [(50, 0), end]) for end in [(0, 0), (100, 0), (50, 100)]]
        self.assertEqual(len(list(ev._join_strokes(branch))), 3)

    def test_occluded_vector_must_have_visible_support(self):
        with render_pdf(pdf_fixture(), 1, 1600) as image:
            image.paste("white", (0, 0, *image.size))
            _, links = ev.measure_connectors(image, dict(page=1), pdf_fixture())
            self.assertFalse(links)

    def test_icon_can_only_take_unambiguous_caption(self):
        icon = (20, 20, 50, 50)
        names = [((17, 55, 53, 63), "A")]
        self.assertEqual(
            ev._node_regions([], names, [icon])[0], (icon, "A", (17, 20, 53, 63))
        )
        names.append(((17, 7, 53, 15), "B"))
        self.assertFalse(ev._node_regions([], names, [icon])[0][1])

    def test_shared_caption_is_not_claimed_by_first_icon(self):
        boxes = [(10, 30, 40, 60), (60, 30, 90, 60)]
        for icons in (boxes, boxes[::-1]):
            regions = ev._node_regions([], [((43, 40, 57, 50), "Port")], icons)
            self.assertEqual([r[1] for r in regions], ["", "", "Port"])

    def test_crossed_faint_lines_from_hollow_icons_to_bare_labels(self):
        # Supply OCR rectangles only. No known bounds or IDs for either
        # icon, and no color distinction between the two paths.
        image = Image.new("RGB", (1600, 900), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(28)
        boxes = []
        for y, other, left, right in [
            (225, 675, "Crow", "Porter"),
            (675, 225, "Wren", "Dover"),
        ]:
            target = draw.textbbox((1380, other), right, font, anchor="mm")[0]
            draw.line([(192, y), (target - 5, other)], "#a6a6a6", 2)
            draw.rounded_rectangle((128, y - 32, 192, y + 32), 10, "#396466")
            draw.rectangle((146, y - 10, 176, y + 10), "white")
            for label, point in [(left, (160, y + 58)), (right, (1380, other))]:
                draw.text(point, label, "#203040", font, anchor="mm")
                x, t, r, b = draw.textbbox(point, label, font, anchor="mm")
                boxes.append([label, *[round(v * 1.5) for v in (x, t, r - x, b - t)]])
        for width in (1600, 800):
            with self.subTest(width=width):
                page = image.resize((width, width * 9 // 16), Image.Resampling.LANCZOS)
                regions, paths = ev.measure_connectors(
                    page, dict(ocr_boxes=boxes[::-1])
                )
                result = ev.connector_records(regions, paths, "")
                self.assertEqual(
                    pairs([r for r, _ in result]),
                    {frozenset(["Crow", "Porter"]), frozenset(["Wren", "Dover"])},
                )
                self.assertEqual(
                    {r["label"] for r in regions if r["bare"]}, {"Porter", "Dover"}
                )

    @unittest.skipUnless(shutil.which("soffice"), "LibreOffice integration")
    def test_real_pptx_crossings_and_divider(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf, _ = documents.export(Path("tests/handoffs.pptx"), Path(tmp))
            for edge in (1600, 4800):
                routes = records(pdf, edge=edge)
                self.assertTrue(all(r["method"] == "PDF" for r in routes))
                self.assertEqual(
                    pairs(routes),
                    {
                        frozenset(p)
                        for p in [
                            ("Alder", "Build"),
                            ("Birch", "Design"),
                            ("Cedar", "AMBIGUOUS LANDING"),
                            ("Dahlia", "Release"),
                            ("Elm", "Review"),
                        ]
                    },
                )

    @unittest.skipUnless(shutil.which("soffice"), "LibreOffice integration")
    def test_routing_direction_and_station_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf, _ = documents.export(Path("examples/routing.pptx"), Path(tmp))
            for page, origin, target in (
                (1, "Juniper", "Saffron"),
                (2, "Saffron", "Juniper"),
                (3, "Scale", "Scanner"),
            ):
                routes = records(pdf, page, 2400)
                self.assertEqual(len(routes), 15)
                self.assertTrue(
                    all(
                        r["method"] == "PDF" and r["possible_arrowhead"] == "B"
                        for r in routes
                    )
                )
                (route,) = [
                    r
                    for r in routes
                    if r["A"]["label"].startswith(origin)
                    and r["B"]["label"].startswith(target)
                ]
                if page == 2:
                    self.assertIn("S-233", route["B"]["label"])

    @unittest.skipUnless(shutil.which("tesseract"), "OCR integration")
    def test_ocr_recovers_thin_boxed_labels_on_both_source_grids(self):
        for size in (800, 1600):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                diagram = list(cases())[1]
                export(root, [diagram], size)
                with patch.object(documents, "DATA", root):
                    documents.build(root / "decks", lexical=True)
                    library = package_model.snapshot(root)
                (row,) = library["slides"]
                self.assertTrue(row["ocr_boxes"])
                pdf = base64.b64decode(library["sources"][row["source"]])
                with render_pdf(pdf, 1, 4800) as image:
                    regions, paths = ev.measure_connectors(image, row, pdf)
                result = [r for r, _ in ev.connector_records(regions, paths, "")]
                self.assertEqual(
                    pairs(result), {frozenset(e) for e in diagram.expected.items()}
                )

    def test_degraded_words_on_line_cannot_become_endpoints(self):
        image, _ = list(cases())[0].render(800)
        row = dict(ocr_boxes=[["ee", 1000, 359, 38, 30], ["ooo", 1111, 1028, 82, 34]])
        regions, links = ev.measure_connectors(image, row)
        self.assertEqual(len(links), 2)
        self.assertFalse(any(r["label"] for r in regions))


class Verification(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        pdf = pdf_fixture()
        key = hashlib.sha256(pdf).hexdigest()
        self.row = dict(
            deck="Steps.pdf",
            source=key,
            slide=5,
            page=1,
            revision="0123456789",
            text="One Two Four Three",
        )
        self.snapshot = dict(
            sources={key: base64.b64encode(pdf).decode()}, slides=[self.row], style=None
        )
        self.valves = pipe.Pipe.Valves(
            VISION_MAX_IMAGE_EDGE=1600,
            HIGH_DETAIL_RETRIES=1,
            VISION_MODEL="VLM",
            HIGH_DETAIL_IMAGE_MIB=0.16,
        )
        self.query = "In Steps.pdf slide 5, match each item to its endpoint."

    async def ask(self, read, query=None):
        with patch.object(pipe, "read_detail", read):
            return await pipe.answer_slides(
                None,
                None,
                self.valves,
                query or self.query,
                self.snapshot,
                [self.row],
                True,
                "high",
                pipe.Elapsed(None),
            )

    async def test_confident_matches_trigger_review_without_leaking_guess(self):
        first = (
            "| Item | Finding |\n| --- | --- |\n| One | PRIVATE_GUESS |\n| Two | ? |"
        )
        second = "| Item | Finding |\n| --- | --- |\n| One | Four |\n| Two | Three |"
        read = AsyncMock(side_effect=[first, second])
        answer, trace = await self.ask(read)
        self.assertEqual(read.await_count, 2)
        self.assertIn("Unresolved (conflicting readings)", answer)
        self.assertIn("| Two | Three |", answer)
        self.assertIn("connector check", str(trace))
        self.assertIn("2 PDF paths", str(trace))
        parts = read.await_args.args[3]
        self.assertIn("pink tracking overlay", parts[1]["text"])
        self.assertNotIn("PRIVATE_GUESS", str(parts) + answer + str(trace))
        self.assertIn('"label":"Four"', parts[1]["text"])
        self.assertEqual(len(parts), 2)
        self.assertLessEqual(pipe.detail_bytes(parts), round(0.16 * 1048576))

    async def test_unverified_item_is_withdrawn_without_losing_omitted_rows(self):
        header = "| Item | Finding |\n| --- | --- |\n"
        read = AsyncMock(
            side_effect=[
                header + "| One | Earlier guess |\n| Two | Three |",
                "PARTIAL_ANSWER\n" + header + "| One | ? |",
            ]
        )
        result, _ = await self.ask(read)
        self.assertNotIn("Earlier guess", result)
        self.assertIn("| One | Unresolved |", result)
        self.assertIn("| Two | Three |", result)

    async def test_uncertain_pin_and_remote_renderer_use_pixel_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            export(Path(tmp), [list(cases())[1]], 800)
            pdf = Path(tmp) / "decks" / "Assembly.pdf"
            with render_pdf(pdf, 1, 1600) as image:
                page = pipe.full_slide(image)
        self.valves.RENDER_URL = "https://renderer.example"
        read = AsyncMock(side_effect=["NEED_MORE. Too hard.", "Updated [S1]."])
        with (
            patch.object(pipe, "source_image", return_value=page),
            patch.object(
                pipe, "selected_pdf", side_effect=AssertionError("no PDF access")
            ),
        ):
            result, trace = await self.ask(read)
        self.assertIn("Updated", result)
        self.assertIn("2 raster paths", str(trace))

    async def test_confident_answer_rechecked_but_rejection_keeps_source(self):
        read = AsyncMock(side_effect=["Old [S1].", "Corrected [S1]."])
        answer, _ = await self.ask(read)
        self.assertIn("Corrected [S1]", answer)
        for bad in ("Invalid [S2].", pipe.VisionInputRejected("Rejected")):
            answer, _ = await self.ask(AsyncMock(side_effect=["Kept [S1].", bad]))
            self.assertIn("Kept [S1]", answer)
            self.assertNotIn("Invalid", answer)

    async def test_review_respects_skip_intent_and_budget(self):
        for first, query, enabled, retries in [
            ("SKIP_SLIDE", self.query, True, 1),
            ("Done", "What is the title?", True, 1),
            ("Done", self.query, False, 1),
            ("Done", self.query, True, 0),
        ]:
            self.valves.EVIDENCE_MODE = "Auto" if enabled else "Standard"
            self.valves.HIGH_DETAIL_RETRIES = retries
            read = AsyncMock(return_value=first)
            with patch.object(pipe, "page_connectors") as analyze:
                await self.ask(read, query)
                read.assert_awaited_once()
                analyze.assert_not_called()

    async def test_standalone_trace_is_pinned_authorized_and_model_free(self):
        code = package_model.function_code(folder_id="local")
        for module in ("connector_evidence", "raster_trace", "slide_core"):
            self.assertNotIn(f"from {module} import", code)
        namespace = {}
        exec(code, namespace)
        model = namespace["Pipe"]()
        model.valves.ALLOWED_USERS = "alice"
        body = {"messages": [dict(role="user", content="Trace: Steps.pdf slide 5")]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = self.row["source"]
            data = base64.b64decode(self.snapshot["sources"][key])
            (root / (key + ".pdf")).write_bytes(data)
            (root / "library.json").write_text(
                json.dumps(
                    dict(
                        self.snapshot,
                        sources={key: len(data)},
                        format="pdf-folder-v1",
                        id="local",
                        vectors={},
                    )
                )
            )
            model.valves.LIBRARY_DIR = str(root)
            self.assertIn(
                "Access denied",
                await model.pipe(body, dict(role="user", id="unapproved")),
            )
            self.assertIsNone(model.library_cache)
            result = await model.pipe(body, dict(role="user", id="alice"))
            self.assertIn("2 possible paths", result)
            self.assertIn("`Four`", result)
            self.assertIn("slide 5", result)
            body["messages"][0]["content"] = "Trace: Steps.pdf"
            self.assertIn(
                "requires one", await model.pipe(body, dict(role="user", id="alice"))
            )


class Retrieval(unittest.TestCase):
    def test_both_mentions_and_ids_survive_hostile_vector_and_rerank_order(self):
        rows = [
            dict(
                deck="A",
                text="Alpha AB-555" + " filler" * 20,
                slide=i,
                vectors=[0],
                image_vector=0,
            )
            for i in range(30)
        ]
        rows.append(
            dict(
                deck="A",
                text="Alpha AB-111 Zulu" + " filler" * 500,
                slide=31,
                vectors=[1],
                image_vector=1,
            )
        )
        for query in (
            "where does AB111 connect?",
            "Which diagrams contain both Alpha and Zulu?",
        ):
            results = rank_slides(
                rows, query, [1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]].__getitem__
            )
            self.assertEqual(results[0]["slide"], 31)
            final = shortlist(results[:25], list(range(25)))
            self.assertEqual(final[0]["slide"], 31)
            self.assertEqual(final[0]["scores"]["rerank_rank"], 25)

    def test_replay_requires_all_slides_for_both_labels(self):
        report = pipe.search_report(
            [dict(deck="Assembly.pdf", slide=i) for i in (21, 3, 5, 17)], False
        )
        score, positions = reader_benchmark.score_reply(None, (3, 17), "labels", report)
        self.assertEqual((score["top3"], score["top5"], positions), (0, 1, (2, 4)))
        score, _ = reader_benchmark.score_reply(None, (3, 24), "labels", report)
        self.assertEqual(score["top5"], 0)

    def test_replay_separates_source_mismatch_wrong_and_missing(self):
        d = next(cases())
        text = "| Item | Finding |\n| --- | --- |\n| Alder | Canyon |\n| Birch | Delta |\n\n[S1] Assembly.pdf · slide 1 · revision 123"
        score, _ = reader_benchmark.score_reply(d, 1, "auto", text)
        self.assertEqual(score["exact_pages"], 1)
        score, _ = reader_benchmark.score_reply(d, 2, "pinned", text)
        self.assertEqual(score["source_failure"], 1)
        score, _ = reader_benchmark.score_reply(
            d, 1, "pinned", text.replace("| Birch | Delta |", "")
        )
        self.assertEqual(score["missing"], 1)
        report = pipe.search_report([dict(deck="Assembly.pdf", slide=1)], False)
        score, rank = reader_benchmark.score_reply(d, 1, "search", report)
        self.assertEqual((score["top1"], rank), (1, 1))
