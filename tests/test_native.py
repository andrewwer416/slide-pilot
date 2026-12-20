"""Exercise native PowerPoint triage, ordinary retrieval and evidence scoring."""

import shutil
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import documents

ROOT = Path(__file__).resolve().parent.parent
TITLE = '<sp><nvSpPr><nvPr><ph type="title"/></nvPr></nvSpPr><txBody><p><r><t>Review</t></r></p></txBody></sp>'
BOX = '<sp><nvSpPr><cNvSpPr txBox="1"/></nvSpPr><spPr><prstGeom prst="rect"/></spPr><txBody><p><r><t>Summary</t></r></p></txBody></sp>'


def native(shapes):
    return documents.native_content_only(
        ET.fromstring(f"<sld><cSld><spTree>{shapes}</spTree></cSld></sld>")
    )


def frame(kind):
    return f'<graphicFrame><graphic><graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/{kind}"/></graphic></graphicFrame>'


class NativeContent(unittest.TestCase):
    @unittest.skipUnless(
        (shutil.which("soffice") or shutil.which("libreoffice"))
        and shutil.which("tesseract"),
        "Requires the packaging image with LibreOffice and Tesseract",
    )
    def test_real_powerpoint_retrieval_and_decoys(self):
        import general_benchmark as general

        with tempfile.TemporaryDirectory() as root:
            library = general.prepare(Path(root) / "ordinary")
            result = general.evaluate(library)
            self.assertEqual(result["candidate_pages"], 11)
            self.assertEqual(result["indexed_paths"], 0)
            self.assertEqual(result["counts"]["unsupported"], 5)
            self.assertEqual(result["counts"]["answerable"], 28)
            self.assertGreaterEqual(result["counts"]["all_in_3"], 27)
            demo = ROOT / "dist" / "slide_pilot_demo_data.json"
            mixed = general.evaluate(library, distractors=[demo])
            self.assertEqual(mixed["candidate_pages"], 18)
            self.assertGreaterEqual(mixed["counts"]["all_in_5"], 27)
            with self.assertRaises(ValueError):
                general.evaluate(library, distractors=[demo, demo])

    def test_positive_native_content(self):
        for shapes in [TITLE, BOX, TITLE + BOX + frame("table"), frame("chart")]:
            with self.subTest(shapes=shapes):
                self.assertTrue(native(shapes))

    def test_unknown_or_mixed_shapes_keep_full_analysis(self):
        for extra in [
            "<pic/>",
            "<cxnSp/>",
            "<grpSp/>",
            "<customShape/>",
            frame("diagram"),
            "<graphicFrame/>",
            BOX.replace('prst="rect"', 'prst="line"'),
            BOX.replace("<spPr>", "<spPr><ln/>"),
            BOX.replace("<spPr>", "<spPr><blipFill><blip/></blipFill>"),
            BOX.replace("<spPr>", "<spPr><custGeom/>"),
            BOX.replace('txBox="1"', 'txBox="0"'),
        ]:
            with self.subTest(extra=extra):
                self.assertFalse(native(TITLE + frame("chart") + extra))
        self.assertFalse(native(""))

    def test_native_connector_decks_keep_full_analysis(self):
        for name in (
            "examples/routing.pptx",
            "examples/flows.pptx",
            "tests/handoffs.pptx",
        ):
            simple = set()
            titles = documents.visible_titles(ROOT / name, simple)
            self.assertTrue(titles)
            self.assertFalse(simple)

    def test_mixed_slide_and_hidden_page_mapping(self):
        source = ROOT / "tests" / "ordinary" / "decks" / "Operations.pptx"
        simple = set()
        titles = documents.visible_titles(source, simple)
        self.assertEqual(list(titles), [1, 2, 3, 4, 5, 6, 7, 9])
        self.assertEqual(simple, {1, 2, 3, 4, 5, 6, 9})

    def test_strict_citation_scoring_keeps_unanswerable_items_separate(self):
        import general_benchmark as general

        def reader(question):
            self.assertEqual(question, "Test query?")
            return "Something [S1].\n\n[S1] Archive.pptx · slide 1 · revision xyz"

        for wanted, expected in (
            ({("Archive.pptx", 1)}, True),
            ({("Operations.pptx", 1)}, False),
            (set(), None),
        ):
            data = general.live_metrics("Test query?", wanted, reader)
            self.assertIs(data["correct_source_set"], expected)
            self.assertFalse(data["explicit_abstention"])
            self.assertNotIn("reply", data)

    def test_manual_grading_output_separates_planning_from_visual_choices(self):
        import general_benchmark as general

        def send(_):
            return "UNSUPPORTED.\n<details>\n<summary>High</summary>\nTool · `search_slides`\nTool · `render_slide_region` · slide 1 · full page first\n</details>"

        entry = general.live_metrics("Test?", set(), send, include_replies=True)
        self.assertTrue(entry["explicit_abstention"])
        self.assertEqual(entry["tools"]["search_slides"], 1)
        self.assertEqual(entry["tools"]["requests_with_visual_choice"], 0)
        self.assertEqual(entry["reply"], "UNSUPPORTED.")

    def test_three_requested_pages_are_not_silently_clipped(self):
        from slide_core import parse_question

        rows = [dict(deck="Brief.pptx", slide=i) for i in range(1, 4)]
        for query in (
            "Compare slides 1, 2, and 3 in Brief.pptx.",
            "Compare slides 1, 2 and 3 in Brief.pptx.",
        ):
            message, _, pins = parse_question(query, rows, False)
            self.assertIn("pair", message)
            self.assertIsNone(pins)
