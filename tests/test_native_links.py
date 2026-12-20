"""Construct presentation-order XML fixtures without a renderer or model."""

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from native_links import native_link_pages, native_links

START = '<a:stCxn id="2" idx="3"/>'
END = '<a:endCxn id="3" idx="1"/>'


def deck(*pages):
    ids, rels = [], []
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for i, text in enumerate(pages):
            ids.append(f'<p:sldId id="{256 + i}" r:id="r{i}"/>')
            part = f"ppt/slides/slide{90 - i}.xml"
            target = "/" + part if i == 0 else part[4:]
            rels.append(f'<Relationship Id="r{i}" Target="{target}"/>')
            z.writestr(part, text)
        z.writestr(
            "ppt/presentation.xml",
            '<p:presentation xmlns:p="p" xmlns:r="r">'
            f"<p:sldIdLst>{''.join(ids)}</p:sldIdLst>"
            '<p:sldSz cx="1000" cy="600"/></p:presentation>',
        )
        z.writestr(
            "ppt/_rels/presentation.xml.rels",
            f"<Relationships>{''.join(reversed(rels))}</Relationships>",
        )
    return stream.getvalue()


def slide(content, show="1"):
    return (
        f'<p:sld xmlns:p="p" xmlns:a="a" show="{show}">'
        f"<p:cSld><p:spTree>{content}</p:spTree></p:cSld></p:sld>"
    )


def box(sid, x, label, y=270, geom="rect"):
    return f"""<p:sp>
        <p:nvSpPr><p:cNvPr id="{sid}" name="Private" descr="Private"/></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="100" cy="60"/></a:xfrm>
        <a:prstGeom prst="{geom}"/></p:spPr>
        <p:txBody><a:p><a:r><a:t>{label}</a:t></a:r></a:p></p:txBody>
    </p:sp>"""


def line(
    sid=4,
    refs=START + END,
    x=200,
    y=300,
    w=500,
    h=0,
    kind="straightConnector1",
    markers="",
    attrs="",
):
    return f"""<p:cxnSp>
        <p:nvCxnSpPr><p:cNvPr id="{sid}"/><p:cNvCxnSpPr>{refs}</p:cNvCxnSpPr></p:nvCxnSpPr>
        <p:spPr><a:xfrm {attrs}><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
        <a:prstGeom prst="{kind}"/><a:ln><a:solidFill><a:srgbClr val="000000"/></a:solidFill>
        {markers}</a:ln></p:spPr>
    </p:cxnSp>"""


def group(sid, content, attrs="", child=(0, 0, 1000, 600)):
    x, y, w, h = child
    return f"""<p:grpSp>
        <p:nvGrpSpPr><p:cNvPr id="{sid}"/></p:nvGrpSpPr>
        <p:grpSpPr><a:xfrm {attrs}><a:off x="0" y="0"/><a:ext cx="1000" cy="600"/>
        <a:chOff x="{x}" y="{y}"/><a:chExt cx="{w}" cy="{h}"/></a:xfrm></p:grpSpPr>
        {content}</p:grpSp>"""


BOXES = box(2, 100, "Start") + box(3, 700, "Finish")


def extract(content):
    return native_links(deck(slide(content)), 1)


class NativeLinks(unittest.TestCase):
    def test_archive_order_and_page_isolation(self):
        data = deck(
            slide(BOXES + line(), "false"),
            slide(BOXES + line()),
            "<broken",
            slide(BOXES + line().replace('cx="500"', 'cx="?"')),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pptx"
            path.write_bytes(data)
            with patch("native_links.ZipFile", wraps=ZipFile) as archive:
                result = native_link_pages(path, [2, 3, 4, 1, 0, 5, 2])
                archive.assert_called_once()
        self.assertEqual(result[2], native_links(data, 2))
        self.assertEqual(result[2]["part"], "ppt/slides/slide89.xml")
        self.assertEqual(result[2]["status"], "ok")
        self.assertEqual(len(result[2]["certified"]), 1)
        for n, key in [
            (0, "missing"),
            (1, "hidden"),
            (3, "invalid"),
            (4, "invalid"),
            (5, "missing"),
        ]:
            self.assertEqual(result[n]["status"], key)
            self.assertEqual(result[n]["certified"] + result[n]["leads"], [])
        self.assertEqual(native_links(b"corrupt", 1)["status"], "invalid")

    def test_ids_label_runs_and_normalized_geometry(self):
        report = extract(BOXES.replace("Start", "Sta</a:t></a:r><a:r><a:t>rt") + line())
        self.assertNotIn("Private", json.dumps(report, allow_nan=False))
        self.assertEqual(report["leads"], [])
        (record,) = report["certified"]
        self.assertEqual(record["connector_ids"], ["4"])
        self.assertEqual(record["path"], [[0.2, 0.5], [0.7, 0.5]])
        self.assertEqual(record["a"]["box"], [0.1, 0.45, 0.2, 0.55])
        self.assertEqual(record["direction"], "unknown")
        self.assertEqual(record["reasons"], [])
        for key, sid, site, label in [("a", "2", 3, "Start"), ("b", "3", 1, "Finish")]:
            endpoint = record[key]
            self.assertEqual(endpoint["attachment"], "explicit")
            self.assertEqual(
                (endpoint["id"], endpoint["site"], endpoint["label"]),
                (sid, site, label),
            )

    def test_direction_depends_only_on_explicit_arrowheads(self):
        for head, tail, expected in [
            ("none", "triangle", "a_to_b"),
            ("stealth", "none", "b_to_a"),
            ("triangle", "arrow", "both"),
            ("diamond", "oval", "unknown"),
        ]:
            markers = f'<a:headEnd type="{head}"/><a:tailEnd type="{tail}"/>'
            result = extract(BOXES + line(markers=markers))
            self.assertEqual(result["certified"][0]["direction"], expected)

    def test_elbow_and_site_validation(self):
        boxes = box(2, 100, "One", geom="roundRect") + box(
            3, 700, "Two", 450, geom="ellipse"
        )
        stroke = line(
            h=180, kind="bentConnector3", refs=START + END.replace('idx="1"', 'idx="2"')
        )
        (record,) = extract(boxes + stroke)["certified"]
        self.assertEqual(
            record["path"], [[0.2, 0.5], [0.45, 0.5], [0.45, 0.8], [0.7, 0.8]]
        )
        self.assertEqual(
            extract(boxes + line(h=180, kind="bentConnector3"))["certified"], []
        )

    def test_curve_both_orientations_and_adjustment(self):
        boxes = box(2, 100, "North", 120) + box(3, 700, "South", 420)
        rev = '<a:stCxn id="3" idx="1"/><a:endCxn id="2" idx="3"/>'
        for attrs, refs, marker, direction, first in (
            ("", START + END, "tailEnd", "a_to_b", "North"),
            ('flipH="1" flipV="1"', rev, "headEnd", "b_to_a", "South"),
        ):
            stroke = line(
                refs=refs,
                y=150,
                h=300,
                kind="curvedConnector3",
                attrs=attrs,
                markers=f'<a:{marker} type="triangle"/>',
            )
            (record,) = extract(boxes + stroke)["certified"]
            self.assertEqual(record["a"]["label"], first)
            self.assertEqual(record["direction"], direction)
            self.assertEqual(len(record["path"]), 49)
            self.assertEqual(record["path"][24], [0.45, 0.5])
        adjusted = stroke.replace(
            'prst="curvedConnector3"/>',
            'prst="curvedConnector3"><a:avLst><a:gd name="adj1" fmla="val 40000"/>'
            "</a:avLst></a:prstGeom>",
        )
        (record,) = extract(boxes + adjusted)["certified"]
        self.assertEqual(record["path"][24], [0.5, 0.5])
        for unsupported in (
            adjusted.replace("val 40000", "val 900000"),
            adjusted.replace("val 40000", "*/ w 1 2"),
            stroke.replace("curvedConnector3", "curvedConnector5"),
        ):
            result = extract(boxes + unsupported)
            self.assertEqual(result["leads"] + result["certified"], [])

    def test_curve_control_points_do_not_substitute_for_a_clear_path(self):
        boxes = box(2, 100, "North", 120) + box(3, 700, "South", 420)
        stroke = line(y=150, h=300, kind="curvedConnector3")
        result = extract(boxes + stroke + box(9, 400, "Third"))
        self.assertFalse(result["certified"])
        self.assertEqual(result["leads"][0]["reasons"], ["intervening_shape"])
        self.assertFalse(
            extract(boxes + stroke + box(9, 100, "Duplicate", 120))["certified"]
        )

    def test_collinear_group_does_not_invalidate_other_attachments(self):
        flat = group(8, line(9, "", y=0)).replace('cy="600"', 'cy="0"')
        (record,) = extract(BOXES + line() + flat)["certified"]
        self.assertEqual(record["connector_ids"], ["4"])

    def test_nested_group_transform_and_provenance(self):
        items = (
            box(2, 60, "One", 60) + box(3, 360, "Two", 60) + line(x=160, y=90, w=200)
        )
        result = extract(group(6, group(7, items), 'flipH="true"', (10, 20, 500, 300)))
        (record,) = result["certified"]
        self.assertEqual(record["path"], [[0.7, 0.2333333], [0.3, 0.2333333]])
        self.assertEqual(record["connector_groups"], ["6", "7"])
        self.assertEqual(record["b"]["groups"], ["6", "7"])
        rotated = box(2, 250, "One") + box(3, 650, "Two") + line(x=350, w=300)
        (record,) = extract(group(6, rotated, 'rot="5400000"'))["certified"]
        self.assertEqual(record["path"], [[0.5, 0.25], [0.5, 0.75]])

    def test_rejects_stale_and_ambiguous_attachment(self):
        for content in [
            BOXES + line(refs=START.replace('id="2"', 'id="9"') + END),
            BOXES + line(refs=START.replace('idx="3"', 'idx="2"') + END),
            BOXES + line(refs=START + START + END),
            BOXES + line(x=205, w=495),
            BOXES + line() + box(5, 100, "Other"),
            BOXES + line() + box(2, 100, "Other"),
            BOXES + line(w=0),
            BOXES + line(kind="custom"),
            BOXES + line(markers='<a:tailEnd type="unrecognized"/>'),
            BOXES
            + line(markers='<a:headEnd type="none"/><a:headEnd type="triangle"/>'),
            BOXES + line(sid="12345678900"),
            BOXES.replace("Start", "X" * 241) + line(),
            BOXES + line(attrs='flipH="1"'),
            BOXES.replace('x="100"', 'x="-1"') + line(x=99, w=601),
            BOXES.replace("<a:xfrm>", "<a:xfrmMissing>").replace(
                "</a:xfrm>", "</a:xfrmMissing>"
            )
            + line(),
        ]:
            with self.subTest(content=content):
                result = extract(content)
                self.assertEqual(result["certified"] + result["leads"], [])

    def test_hidden_content_is_never_label_evidence(self):
        for content in [
            BOXES.replace("Start", "") + line(),
            BOXES.replace('id="2"', 'id="2" hidden="1"') + line(),
            BOXES + line().replace('id="4"', 'id="4" hidden="true"'),
            group(7, BOXES + line()).replace('id="7"', 'id="7" hidden="on"'),
            BOXES.replace("<a:r>", "<a:r><a:rPr><a:noFill/></a:rPr>") + line(),
            BOXES.replace("a:r>", "a:fld>") + line(),
            BOXES + line().replace("<a:ln>", "<a:ln><a:noFill/>"),
            BOXES + line().replace("<a:ln>", '<a:ln w="0">'),
            BOXES + line().replace("<a:ln>", '<a:ln><a:alpha val="0"/>'),
            BOXES + line().replace("<a:ln>", '<a:ln><a:alphaMod val="0"/>'),
            BOXES + line().replace("a:ln>", "a:noLine>"),
            f"<AlternateContent>{BOXES + line()}</AlternateContent>",
        ]:
            with self.subTest(content=content):
                result = extract(content)
                self.assertEqual(result["certified"] + result["leads"], [])

    def test_uncertainty_preserved(self):
        for content, reason in [
            (BOXES + line(refs=""), "geometric_attachment"),
            (BOXES + line(refs=START), "geometric_attachment"),
            (BOXES + line() + box(5, 100, "START", 80), "ambiguous_label"),
            (BOXES + line() + box(5, 400, "Stop"), "intervening_shape"),
        ]:
            result = extract(content)
            self.assertEqual(result["certified"], [])
            (lead,) = result["leads"]
            self.assertEqual(lead["reasons"], [reason])
        (lead,) = extract(BOXES + line(refs=START))["leads"]
        self.assertEqual(lead["a"]["attachment"], "explicit")
        self.assertEqual(lead["b"]["attachment"], "geometric")

    def test_chains_reverse_pieces_and_stop_at_forks(self):
        first = line(refs=START, w=250)
        last = line(
            5,
            refs='<a:stCxn id="3" idx="1"/>',
            x=450,
            w=250,
            attrs='flipH="1"',
            markers='<a:headEnd type="triangle"/>',
        )
        result = extract(group(8, BOXES + first + last))
        self.assertEqual(result["certified"], [])
        (lead,) = result["leads"]
        self.assertEqual(lead["reasons"], ["joined_segments"])
        self.assertEqual(lead["connector_ids"], ["4", "5"])
        self.assertEqual(lead["direction"], "a_to_b")
        self.assertEqual(lead["path"], [[0.2, 0.5], [0.45, 0.5], [0.7, 0.5]])
        for parts in [
            first + last + line(6, "", 450, 300, 0, 100),
            first + last + line(6, "", 450, 200, 0, 200),
            first + last.replace("000000", "FF0000"),
            first + last.replace("headEnd", "tailEnd"),
            first + group(9, last),
        ]:
            result = extract(BOXES + parts)
            self.assertEqual(result["certified"] + result["leads"], [])
