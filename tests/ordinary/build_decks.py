"""Build ordinary synthetic PowerPoints without consulting the evaluation questions.

Requires python-pptx 1.0.2, XlsxWriter, Pillow and DejaVu Sans. Place this
script anywhere, then run it with a new or empty destination directory.
"""

import argparse
import io
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

INK = "152B42"
TEAL = "246A68"
ORANGE = "AF4514"


def color(value):
    return RGBColor.from_string(value)


def stable_zip(blob):
    """Stabilize ZIP and Office timestamps, including embedded chart workbooks."""
    buf = io.BytesIO()
    with ZipFile(io.BytesIO(blob)) as src, ZipFile(buf, "w") as dst:
        for name in sorted(src.namelist()):
            raw = src.read(name)
            if name.endswith(".xlsx"):
                raw = stable_zip(raw)
            if name == "docProps/core.xml":
                raw = re.sub(
                    rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", b"2020-01-01T00:00:00Z", raw
                )
            dst.writestr(ZipInfo(name), raw, ZIP_DEFLATED)
    return buf.getvalue()


def text(slide, label, x, y, w, h=0.5, size=17, ink=INK, bold=False, title=False):
    box = slide.shapes.title if title else slide.shapes.add_textbox(0, 0, 1, 1)
    box.left, box.top, box.width, box.height = map(Inches, (x, y, w, h))
    body = box.text_frame
    body.clear()
    body.word_wrap = True
    body.auto_size = None
    p = body.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = label
    run.font.name = "Liberation Sans"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(ink)
    return box


def page(prs, title, small):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    text(s, title, 0.54, 0.28, 12, 0.68, 30, INK, True, True)
    text(s, small, 0.57, 1, 11.85, 0.46, 15, TEAL, True)
    return s


def bullets(slide, items, left=0.8, width=11.8, spacing=0.85):
    for n, label in enumerate(items):
        text(slide, "•  " + label, left, 1.95 + n * spacing, width, spacing - 0.04, 18)


def chart(slide, kind, groups, series):
    data = CategoryChartData()
    data.categories = groups
    for name, values in series:
        data.add_series(name, values)
    graphic = slide.shapes.add_chart(
        kind, Inches(0.65), Inches(1.65), Inches(11.8), Inches(4.7), data
    )
    c = graphic.chart
    c.has_legend = True
    c.legend.position = XL_LEGEND_POSITION.BOTTOM
    c.legend.include_in_layout = False
    c.plots[0].has_data_labels = True
    c.plots[0].data_labels.font.size = Pt(12)
    c.value_axis.minimum_scale = 0
    for series, ink in zip(c.series, (TEAL, ORANGE)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color(ink)
        if kind == XL_CHART_TYPE.LINE_MARKERS:
            series.format.line.color.rgb = color(ink)
            series.marker.style = XL_MARKER_STYLE.CIRCLE
            series.smooth = False


def table(slide, rows):
    n = len(rows)
    m = len(rows[0])
    t = slide.shapes.add_table(
        n, m, Inches(0.65), Inches(1.85), Inches(11.9), Inches(3.7)
    ).table
    for i, row in enumerate(rows):
        for j, name in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(
                INK if not i else ("DFE9EB" if i % 2 else "F3F5F8")
            )
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = name
            r.font.name = "Liberation Sans"
            r.font.size = Pt(16)
            r.font.bold = not i or not j
            r.font.color.rgb = color("FFFFFF" if not i else INK)


def screenshot():
    im = Image.new("RGB", (1150, 460), "#EBEEF3")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1149, 65), fill="#152B42")
    d.rectangle((230, 80, 1134, 440), fill="white")

    def label(x, y, string, size=21, bold=False, ink="#233546"):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        d.text((x, y), string, font=font, fill=ink)

    label(24, 14, "Tenant Console      /      Workspace settings", 25, True, "white")
    for i, word in enumerate(
        ("General", "Notifications", "Exports", "Integrations", "Members")
    ):
        label(20, 99 + 49 * i, word, 20, i == 2)
    label(265, 103, "Scheduled exports", 24, True)
    for i, (heading, value) in enumerate(
        (
            ("Profile", "Shared warehouse"),
            ("Delivery window", "04:15 UTC"),
            ("Retention period", "45 days"),
            ("Format", "Parquet"),
        )
    ):
        y = 167 + 55 * i
        label(269, y, heading)
        d.rectangle((600, y - 7, 1060, y + 36), outline="#B5BBC5")
        label(619, y, value)
    label(269, 398, "Changes affect future files only.", 16)
    stream = io.BytesIO()
    im.save(stream, "PNG")
    return stream


def operations():
    p = Presentation()
    p.slide_width = Inches(13 + 1 / 3)
    p.slide_height = Inches(7.5)
    s = page(p, "Willow operations review", "Third quarter  •  Decision summary")
    bullets(
        s,
        (
            "Keep the weekend pilot through November.",
            "Delay automatic refunds until the duplicate check ships.",
            "The support team owns escalation training.",
            "West capacity is the main risk for the holiday period.",
        ),
    )
    text(s, "Last revised 9 October", 0.8, 6.74, 9, 0.35, 10)
    s = page(
        p, "Service performance", "Third quarter  /  Median response time in minutes"
    )
    chart(
        s,
        XL_CHART_TYPE.LINE_MARKERS,
        ["July", "August", "September"],
        [("East", [38, 25, 28]), ("West", [29, 31, 21])],
    )
    text(
        s,
        "Weekend requests are excluded. Lower values mean a faster response.",
        0.85,
        6.52,
        11.7,
        0.45,
        12,
    )
    s = page(p, "Service performance", "Third quarter  /  Resolved tickets by channel")
    chart(
        s,
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        ["July", "August", "September"],
        [("Chat", [480, 530, 515]), ("Email", [625, 570, 535])],
    )
    text(s, "Source includes reopened tickets only once.", 0.85, 6.52, 11.7, 0.45, 11)
    s = page(p, "Vendor comparison", "Annual terms  •  prices in USD")
    table(
        s,
        [
            ("Provider", "Monthly fee", "Seat limit", "Setup", "Support"),
            ("Juniper", "$420", "50", "$600", "Weekdays"),
            ("Kite", "$390", "40", "$950", "24 hours"),
            ("Harbor", "$420", "65", "$750", "Weekdays"),
            ("Spruce", "$460", "65", "$600", "24 hours"),
        ],
    )
    text(
        s,
        "* Setup fees are waived for renewals signed before 15 May. Taxes are excluded.",
        0.7,
        6.19,
        11,
        0.42,
        10,
    )
    s = page(p, "Migration decisions", "Two groups, different deadlines")
    for x, title, items in [
        (
            0.62,
            "Support",
            (
                "Owner   Lena Patel",
                "Readiness review   16 October",
                "Escalate missing macros to IT",
            ),
        ),
        (
            6.76,
            "Billing",
            (
                "Owner   Omar Vega",
                "Readiness review   23 October",
                "Keep two invoice copies until signoff",
            ),
        ),
    ]:
        text(s, title, x, 1.8, 5.7, 0.72, 23, TEAL, True)
        for i, label in enumerate(items):
            text(s, label, x, 2.77 + i * 0.93, 5.9, 0.8, 17)
    s = page(p, "Engineering appendix", "Working notes")
    text(s, "Configuration and release history", 1.48, 3.12, 11, 1.22, 35, TEAL, True)
    s = page(
        p, "Workspace configuration", "Production tenant  /  captured after rollout"
    )
    s.shapes.add_picture(screenshot(), Inches(0.7), Inches(1.68), width=Inches(11.9))
    s = page(p, "Draft exception", "Unpublished internal draft")
    s._element.set("show", "0")
    text(s, "Discarded codename   Amber skylark", 0.83, 2.3, 11, 1.4, 26)
    s = page(p, "Release notes", "Production only")
    bullets(
        s,
        (
            "Build PX-204 fixed duplicate alerts.",
            "Build PX-240 restored search filters.",
            "The desktop client requires version 6.3 or later.",
        ),
    )
    text(
        s,
        "Detailed rollback instructions are in the internal handbook.",
        0.67,
        6.28,
        11,
        0.54,
        11,
    )
    return p


def archive():
    p = Presentation()
    p.slide_width = Inches(13 + 1 / 3)
    p.slide_height = Inches(7.5)
    s = page(p, "Willow operations review", "Second quarter  •  Archived decisions")
    bullets(
        s,
        (
            "Weekend pilot approved through September.",
            "Support owns the initial workshop.",
            "Refund rules are still under discussion.",
        ),
    )
    s = page(
        p, "Service performance", "Second quarter  /  Median response time in minutes"
    )
    table(
        s,
        [
            ("Region", "April", "May", "June"),
            ("East", "30", "29", "34"),
            ("West", "34", "30", "28"),
        ],
    )
    s = page(p, "Vendor comparison", "Second quarter  /  Prior rates in USD")
    table(
        s,
        [
            ("Provider", "Monthly fee", "Seat limit"),
            ("Juniper", "$410", "40"),
            ("Harbor", "$440", "65"),
            ("Kite", "$400", "45"),
        ],
    )
    text(s, "Valid through 30 June only.", 0.74, 6.15, 9, 0.45, 12, ORANGE, True)
    return p


def build(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, deck in (("Operations.pptx", operations()), ("Archive.pptx", archive())):
        buf = io.BytesIO()
        deck.save(buf)
        with (root / name).open("xb") as fp:
            fp.write(stable_zip(buf.getvalue()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
