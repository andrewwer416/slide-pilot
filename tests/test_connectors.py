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

BAR = shape(20, 100, 800, 2000, 100)
LABELS = (
    shape(21, 180, 815, 150, 70, "Early")
    + shape(22, 750, 815, 220, 70, "Middle")
    + shape(23, 1580, 815, 150, 70, "Late")
)
DIVIDERS = segment(24, 500, 800, 0, 100) + segment(25, 1300, 800, 0, 100)
TEXT = "Alpha Beta Gamma Early Middle Late"
TEAL = '<a:solidFill><a:srgbClr val="008080"/></a:solidFill>'
ROUTE = (
    shape(1, 100, 100, 200, 100, "Alpha")
    + segment(2, 200, 200, 0, 200, arrow=TEAL)
    + segment(3, 200, 400, 600, 0, flip='flipH="1"', arrow=TEAL)
    + segment(4, 800, 400, 0, 393, arrow=TEAL)
)


class BarTests(unittest.TestCase):
    def test_handoffs_presentation(self):
        ((_, root, dims),) = connectors.slides("tests/handoffs.pptx")
        native = " ".join(t.text or "" for t in root.findall(".//{*}t"))
        data = connectors.trace(root, dims, native)
        self.assertEqual(
            (data["segments"], data["dividers"], data["skipped"]), (15, 4, 0)
        )
        ends = {p["landing"]["element"]: p["landing"] for p in data["landings"]}
        self.assertEqual(
            {name: d.get("label") for name, d in ends.items()},
            {
                "Alder": "Build",
                "Birch": "Design",
                "Cedar": None,
                "Dahlia": "Release",
                "Elm": "Review",
            },
        )
        self.assertIn("divider", ends["Cedar"]["note"])

    def test_unequal_intervals_and_interior_crossings(self):
        # These are separate strokes drawn in different orders and orientations.
        beta = shape(5, 200, 1000, 200, 100, "Beta") + segment(6, 300, 900, 0, 100)
        cross = segment(7, 450, 300, 0, 200)
        data = trace(BAR + DIVIDERS + LABELS + beta + ROUTE + cross, TEXT)
        self.assertEqual((data["bars"], data["dividers"], data["skipped"]), (1, 2, 1))
        self.assertEqual(data["paths"], [])
        row = dict(diagram=data, boxes=[], deck="Diagram.pptx", slide=3, revision="abc")
        (_, a), (_, b) = slide_core.diagram_paths(row, "Which bar segment for Alpha?")
        self.assertEqual(a["parts"], 3)
        self.assertEqual(
            a["landing"],
            dict(
                element="Alpha",
                label="Middle",
                position_pct=35,
                edge="top",
                interval=2,
                interval_count=3,
                interval_pct=[20, 60],
                stroke_rgb="008080",
                **{"from": "left"},
            ),
        )
        self.assertEqual(b["landing"]["element"], "Beta")
        self.assertEqual(b["landing"]["label"], "Early")
        self.assertEqual(b["landing"]["edge"], "bottom")
        self.assertEqual(a["box"], [100, 100, 1300, 900])
        report = slide_core.diagram_report(row, "Alpha")
        self.assertIn("Bar position · `Alpha` · 35% from left", report)
        self.assertIn("segment 2 of 3 (20–60%) · `Middle`", report)
        with Image.new("RGB", (2400, 1350), "white") as im:
            views = slide_core.prepare_views(im, row, "Alpha")
            self.assertIn("connector detail", views[1][0])
        for review in [(), (1,)]:
            parts = slide_core.question_parts("Alpha", [views], [row], reviewing=review)
            self.assertIn('"element": "Alpha"', parts[-2]["text"])
            self.assertIn('"label": "Middle"', parts[-2]["text"])
            self.assertNotIn("unresolved", str(parts))

    def test_divider_and_overlaid_labels_are_distinct(self):
        for x in (500, 502):
            data = trace(
                BAR
                + DIVIDERS
                + LABELS
                + shape(1, 400, 100, 200, 100, "Alpha")
                + segment(2, x, 200, 0, 600),
                TEXT,
            )
            (record,) = data["landings"]
            d = record["landing"]
            self.assertIn("divider", d["note"])
            self.assertNotIn("label", d)
            self.assertNotIn("interval", d)
            self.assertEqual(d["element"], "Alpha")
        for extra, note in [
            ("", "alignment only"),
            (shape(30, 760, 820, 120, 50, "Gamma"), "multiple"),
        ]:
            (record,) = trace(BAR + LABELS + ROUTE + extra, TEXT)["landings"]
            d = record["landing"]
            self.assertIn(note, d["note"])
            self.assertNotIn("interval", d)
            self.assertEqual(d.get("label"), None if extra else "Middle")

    def test_vertical_bar_and_attached_endpoint(self):
        content = (
            shape(10, 1200, 100, 80, 1000, kind="roundRect")
            + shape(11, 1200, 299, 80, 2)
            + shape(12, 1700, 450, 200, 100, "Gamma")
            + segment(15, 1280, 500, 420, 0, refs='<a:stCxn id="10" idx="0"/>')
        )
        (path,) = trace(content, TEXT)["landings"]
        d = path["landing"]
        self.assertEqual(
            (d["from"], d["edge"], d["position_pct"]), ("top", "right", 40)
        )
        self.assertEqual((d["interval"], d["element"]), (2, "Gamma"))
        self.assertNotIn("label", d)

    def test_no_fabricated_match(self):
        for line in (
            segment(1, 190, 795, 500, 0),
            segment(1, 800, 500, 0, 278),
            segment(1, 800, 790, 0, 100),
            segment(1, 800, 500, 0, 300, hidden=1),
        ):
            data = trace(BAR + DIVIDERS + LABELS + line, TEXT)
            self.assertFalse(data["landings"])
        for extra in (segment(5, 200, 400, 0, 200), BAR.replace('id="20"', 'id="30"')):
            data = trace(BAR + DIVIDERS + ROUTE + extra, TEXT)
            self.assertFalse(data["landings"])
        (record,) = trace(BAR + DIVIDERS + ROUTE + LABELS, native="Early Late")[
            "landings"
        ]
        self.assertNotIn("label", record["landing"])
        self.assertNotIn("element", record["landing"])
        self.assertIn("other_end_pct_xy", record["landing"])
        mixed = ROUTE.replace("008080", "EE5555", 1)
        self.assertFalse(trace(BAR + DIVIDERS + mixed, TEXT)["landings"])

    def test_no_diagnostics_in_vision_prompt(self):
        row = dict(diagram=dict(segments=19, skipped=19, paths=[]), slide=3)
        parts = slide_core.question_parts("Which segment?", [[]], [row], reviewing={1})
        self.assertNotIn("Showing 0", str(parts))
        self.assertNotIn("unresolved", str(parts))
        self.assertNotIn("19", str(parts))
        self.assertEqual(
            slide_core.detail_targets(
                "The teal connector lines are not resolvable into labeled paths.", 1
            ),
            {1},
        )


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
        self.assertFalse(data.get("bars"))  # The title banner has no terminal.
