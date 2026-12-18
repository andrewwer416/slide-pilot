"""Native, multi-piece PowerPoint connectors, including ambiguous layouts."""

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

import connectors
import slide_core


def shape(
    ident, x, y, w, h, label="", *, kind="rect", flip="", arrow="", refs="", hidden=0
):
    tag = "cxnSp" if kind == "line" else "sp"
    return f"""<p:{tag}><p:nvCxnSpPr><p:cNvPr id="{ident}" hidden="{hidden}"/>
    <p:cNvCxnSpPr>{refs}</p:cNvCxnSpPr></p:nvCxnSpPr>
    <p:spPr><a:xfrm {flip}><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
    <a:prstGeom prst="{kind}"/><a:ln>{arrow}</a:ln></p:spPr>
    <p:txBody><a:p><a:r><a:t>{label}</a:t></a:r></a:p></p:txBody></p:{tag}>"""


def segment(*args, **kwargs):
    return shape(*args, kind="line", **kwargs)


def trace(contents, native="Alpha Beta Gamma"):
    root = ET.fromstring(
        f'<p:sld xmlns:p="p" xmlns:a="a"><p:cSld><p:spTree>{contents}</p:spTree></p:cSld></p:sld>'
    )
    return connectors.trace(root, (2400, 1350), native)


BOXES = shape(1, 100, 100, 200, 100, "Alpha") + shape(2, 700, 400, 200, 100, "Beta")
START = segment(3, 300, 150, 200, 0)
MIDDLE = segment(4, 500, 150, 0, 300, flip='flipV="1"')
END = segment(5, 500, 450, 200, 0, arrow='<a:tailEnd type="triangle"/>')
SPLIT = BOXES + MIDDLE + START + END


class ConnectorTests(unittest.TestCase):
    def test_split_reversed_and_crossing(self):
        # One vertical strand crosses an interior point. The middle piece of
        # the actual three-part arrow was drawn backwards and earlier in XML.
        cross = segment(7, 400, 50, 0, 250)
        data = trace(SPLIT + cross)
        self.assertEqual((data["segments"], data["skipped"]), (4, 1))
        (path,) = data["paths"]
        self.assertEqual(path["parts"], 3)
        self.assertEqual(path["ends"], ["Alpha", "Beta"])
        self.assertEqual(path["direction"], "forward")
        self.assertEqual(path["box"], [100, 100, 900, 500])
        self.assertFalse(path["attached"])

    def test_group_rotation_and_scale(self):
        group = '<p:grpSp><p:nvGrpSpPr><p:cNvPr id="22"/></p:nvGrpSpPr><p:grpSpPr><a:xfrm rot="10800000" flipH="1"><a:off x="100" y="150"/><a:ext cx="2000" cy="1000"/><a:chOff x="0" y="0"/><a:chExt cx="1000" cy="500"/></a:xfrm></p:grpSpPr>'
        (path,) = trace(group + SPLIT + "</p:grpSp>")["paths"]
        self.assertEqual(path["ends"], ["Alpha", "Beta"])
        self.assertEqual(path["box"], [300, 150, 1900, 950])

    def test_ambiguous_branches_gaps_and_hidden_parts(self):
        for data in (
            SPLIT
            + segment(6, 500, 150, 200, 0)
            + shape(7, 700, 100, 200, 100, "Gamma"),
            BOXES + segment(3, 300, 150, 188, 0) + MIDDLE + END,
            BOXES + segment(3, 300, 150, 200, 0, hidden=1) + MIDDLE + END,
            SPLIT + shape(6, 700, 400, 200, 100, "Gamma"),
            SPLIT.replace('id="2" hidden="0"', 'id="2" hidden="1"'),
        ):
            self.assertEqual(trace(data)["paths"], [])
        self.assertEqual(trace(SPLIT, native="Alpha")["paths"], [])

    def test_attachment_and_direction(self):
        refs = '<a:stCxn id="1" idx="1"/><a:endCxn id="2" idx="2"/>'
        for arrow, ends, direction in (
            ('<a:headEnd type="stealth"/>', ["Beta", "Alpha"], "forward"),
            (
                '<a:headEnd type="arrow"/><a:tailEnd type="triangle"/>',
                ["Alpha", "Beta"],
                "both",
            ),
            ('<a:tailEnd type="diamond"/>', ["Alpha", "Beta"], "unknown"),
        ):
            (path,) = trace(
                BOXES + segment(6, 300, 150, 400, 300, refs=refs, arrow=arrow)
            )["paths"]
            self.assertTrue(path["attached"])
            self.assertEqual((path["ends"], path["direction"]), (ends, direction))

    def test_detached_triangle(self):
        # Rotating the default upright triangle 90 degrees puts its base at
        # the end of the horizontal segment and its tip on Beta.
        triangle = shape(10, 680, 440, 20, 20, kind="triangle", flip='rot="5400000"')
        (path,) = trace(
            BOXES + START + MIDDLE + segment(6, 500, 450, 180, 0) + triangle
        )["paths"]
        self.assertFalse(path["attached"])
        self.assertEqual(path["direction"], "forward")
        self.assertEqual(path["ends"], ["Alpha", "Beta"])

    def test_bars_and_separate_tip(self):
        shaft = (
            shape(12, 300, 149, 200, 2)
            + shape(13, 499, 150, 2, 300)
            + shape(14, 500, 449, 190, 2)
        )
        tip = shape(15, 680, 440, 20, 20, kind="triangle", flip='rot="5400000"')
        (path,) = trace(BOXES + shaft + tip)["paths"]
        self.assertEqual(path["ends"], ["Alpha", "Beta"])
        self.assertEqual(path["parts"], 3)
        self.assertEqual(path["direction"], "forward")
        self.assertIsNone(trace(BOXES + shaft))

    def test_multiple_piece_report_and_zoom(self):
        row = {
            "deck": "demo.pptx",
            "slide": 4,
            "revision": "abc",
            "boxes": [],
            "diagram": trace(SPLIT),
        }
        text = slide_core.diagram_report(row, "Alpha")
        self.assertIn("Geometry candidate · 3 segments", text)
        self.assertIn("`Alpha` → `Beta`", text)
        with Image.new("RGB", (2400, 1350), "white") as im:
            views = slide_core.prepare_views(im, row, "Alpha")
            self.assertIn("connector detail", views[1][0])
            zoom = slide_core.prepare_views(im, row, "Alpha", "zoom")
        self.assertEqual(len(zoom), 3)
        for _, url in zoom[1:]:
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
                self.assertEqual(im.size, (1440, 1350))
        parts = slide_core.question_parts("Alpha", [views], [row])
        self.assertIn('"parts": 3', parts[-2]["text"])
        self.assertEqual(parts[-1]["text"], "Question: Alpha")

    def test_order_visibility_and_native_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp) / "changed.pptx"
            with ZipFile("examples/routing.pptx") as src, ZipFile(deck, "w") as out:
                for name in src.namelist():
                    raw = src.read(name)
                    if name == "ppt/slides/slide1.xml":
                        raw = raw.replace(b"<p:sld ", b'<p:sld show="0" ')
                    out.writestr(name, raw)
            slides = list(connectors.slides(deck))
        self.assertEqual([s[0] for s in slides], [2, 3])
        _, root, dims = slides[0]
        native = " ".join(t.text or "" for t in root.findall(".//{*}t"))
        data = connectors.trace(root, dims, native)
        row = {"diagram": data, "deck": "routing.pptx", "boxes": []}
        q = "In routing.pptx slide 2, where does Saffron route a label mismatch?"
        first = slide_core.diagram_paths(row, q)[0][1]
        self.assertIn("Saffron", first["ends"][0])
        self.assertIn("Juniper", first["ends"][1])
        self.assertEqual(first["direction"], "forward")
        self.assertIn("Dock D", json.dumps(data))
        self.assertEqual(data["skipped"], 2)
