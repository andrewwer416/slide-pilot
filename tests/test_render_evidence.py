"""Use real PDFium text and page rendering. No office installation required."""

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import render_evidence
from render_evidence import rendered_attachments
from tests.test_native_links import BOXES, extract, line

_START = "BT /F 20 Tf 125 293 Td (Start) Tj ET"
_LINE = "2 w 200 300 m 685 300 l S 685 308 m 700 300 l 685 292 l f"


def _pdf(start=_START, stroke=_LINE, overlay=""):
    """A blank first page and a diagram on page two."""
    stream = f"""2 w 100 270 100 60 re S 700 270 100 60 re S
q {start} Q
BT /F 20 Tf 723 293 Td (Finish) Tj ET
{stroke}
{overlay}
""".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 1000 600] >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << >> >>",
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(data)
    data += b"xref\n0 7\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % n for n in offsets)
    return data + b"trailer << /Root 1 0 R /Size 7 >>\nstartxref\n%d\n%%%%EOF" % xref


class RenderedAttachments(unittest.TestCase):
    def setUp(self):
        self.edges = extract(BOXES + line(markers='<a:tailEnd type="triangle"/>'))[
            "certified"
        ]

    def test_only_visible_page_and_no_source_changes(self):
        data = _pdf()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pdf"
            path.write_bytes(data)
            self.assertEqual(rendered_attachments(path, 2, self.edges), [True])
            self.assertEqual(path.read_bytes(), data)
        for page in (0, -1, True, 1, 3):
            with self.subTest(page=page):
                self.assertEqual(rendered_attachments(data, page, self.edges), [False])
        self.assertEqual(rendered_attachments(b"invalid", 1, self.edges), [False])

    def test_one_pair_of_renders_and_stable_order(self):
        edge = self.edges[0]
        lead = dict(edge, reasons=["geometric_attachment"])
        wrong = dict(edge, a=dict(edge["a"], label="Star"))
        edges = [edge, None, wrong, lead, edge]
        with patch.object(
            render_evidence, "_render", wraps=render_evidence._render
        ) as render:
            self.assertEqual(rendered_attachments(_pdf(), 2, []), [])
            self.assertEqual(
                rendered_attachments(_pdf(), 2, edges),
                [True, False, False, False, True],
            )
            self.assertEqual(render.call_count, 2)

    def test_owner_requires_complete_visible_text(self):
        for start in (
            _START.replace("Start", "Starter"),
            _START.replace("Start", "Start-A"),
            _START.replace("293", "503"),
            _START.replace("Tf", "Tf 3 Tr"),
            "1 g " + _START,
        ):
            with self.subTest(start=start):
                self.assertEqual(
                    rendered_attachments(_pdf(start), 2, self.edges), [False]
                )

    def test_covered_labels_line_gaps_and_unrelated_text(self):
        for overlay in (
            "1 g 105 275 90 50 re f",
            "1 g 125 275 14 50 re f",
            "1 g 105 275 90 50 re f 0 g BT /F 20 Tf 121 293 Td (Pause) Tj ET",
            "BT /F 10 Tf 125 318 Td (Other) Tj ET",
            "BT /F 20 Tf 399 293 Td (Pause) Tj ET",
            "1 g 401 294 23 11 re f",
            "1 g 200 294 23 11 re f",
        ):
            with self.subTest(overlay=overlay):
                self.assertEqual(
                    rendered_attachments(_pdf(overlay=overlay), 2, self.edges), [False]
                )

    def test_raster_requires_contrast_on_both_sides(self):
        for stroke in ("", "1 G 1 g " + _LINE, "200 300 500 60 re f"):
            with self.subTest(stroke=stroke):
                self.assertEqual(
                    rendered_attachments(_pdf(stroke=stroke), 2, self.edges), [False]
                )
        white_on_dark = "200 270 500 60 re f 1 G 1 g " + _LINE
        self.assertEqual(
            rendered_attachments(_pdf(stroke=white_on_dark), 2, self.edges), [True]
        )

    def test_bends_follow_each_segment_and_labels_can_wrap(self):
        edge = self.edges[0]
        bent = dict(
            edge,
            a=dict(edge["a"], label="Start here"),
            path=[
                [0.2, 0.5],
                [0.4, 0.5],
                [0.4, 0.6],
                [0.6, 0.6],
                [0.6, 0.5],
                [0.7, 0.5],
            ],
        )
        wrapped = "BT /F 16 Tf 123 303 Td (Start) Tj 0 -20 Td (here) Tj ET"
        stroke = "2 w 200 300 m 400 300 l 400 240 l 600 240 l 600 300 l 700 300 l S"
        self.assertEqual(rendered_attachments(_pdf(wrapped, stroke), 2, [bent]), [True])
        self.assertEqual(rendered_attachments(_pdf(wrapped), 2, [bent]), [False])

    def test_contrasting_texture_alone_is_insufficient(self):
        noise = Image.frombytes("RGB", (800, 100), random.Random(23).randbytes(240000))
        self.assertFalse(
            render_evidence._stroke(
                self.edges[0]["path"], noise, Image.new("1", noise.size)
            )
        )
