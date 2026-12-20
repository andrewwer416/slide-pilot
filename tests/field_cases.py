"""PowerPoint field trials. The slide painter has no access to the answer key."""

from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).parent
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
# Photo crop order is independent of both label order and slide shape order.
SUBJECTS = (
    "forklift",
    "hydrant",
    "drone",
    "pump",
    "excavator",
    "dome",
    "pallet",
    "bridge",
    "turbines",
)
NAMES = (
    "Lift #17",
    "N. standpipe",
    "UAS / beta",
    "sump B?",
    "pit 2",
    "RAD • west",
    "lot 04",
    "Span-7",
    "WIND (3)",
)
# x, y, width, height in slide design units. Labels are separate shapes.
SIDES = [
    (86, 124, 145, 114),
    (281, 298, 104, 129),
    (47, 493, 156, 118),
    (185, 705, 187, 124),
    (1270, 101, 160, 129),
    (1404, 332, 113, 102),
    (1192, 516, 139, 108),
    (1300, 685, 185, 122),
    (892, 93, 118, 91),
]
SCATTER = [
    (101, 209, 114, 117),
    (575, 90, 140, 115),
    (983, 266, 125, 87),
    (1374, 130, 153, 149),
    (1180, 653, 142, 156),
    (714, 559, 164, 119),
    (95, 634, 179, 110),
    (348, 419, 144, 103),
    (1427, 420, 112, 89),
]
# Routes are lists of drawing coordinates. Each segment becomes its own object.
P = [(231, 169), (573, 169), (573, 483), (456, 483), (456, 568), (1192, 568)]
Q = [(385, 345), (623, 345), (623, 753), (1300, 753)]
R = [(203, 559), (412, 559), (412, 246), (1103, 246), (1103, 151), (1270, 151)]
S = [(372, 789), (752, 789), (752, 380), (1404, 380)]
U = [
    (215, 258),
    (322, 258),
    (322, 181),
    (483, 181),
    (483, 318),
    (839, 318),
    (839, 235),
    (961, 235),
    (961, 745),
    (1180, 745),
]
V = [(651, 205), (651, 397), (1230, 397), (1230, 200), (1374, 200)]
W = [(1040, 353), (1040, 485), (797, 485), (797, 559)]
X = [(274, 700), (619, 700), (619, 477), (492, 477)]
Y = [(1427, 469), (1126, 469), (1126, 607), (878, 607)]


def drawings():
    # theme, caption styles, layout, paths, decorations
    yield 0, 0, SIDES, [P, Q, R, S], []
    yield (
        0,
        0,
        SIDES,
        [
            P[:-1] + [(974, 568), (974, 753), (1300, 753)],
            Q[:2] + [(623, 527), (1063, 527), (1063, 568), (1192, 568)],
            R,
            S,
        ],
        [],
    )
    yield (
        1,
        1,
        SIDES,
        [
            [(231, 182), (1300, 744)],
            [(385, 400), (1270, 153)],
            [(203, 545), (1404, 385)],
            [(372, 761), (1192, 577)],
        ],
        ["hair"],
    )
    yield 2, 2, SIDES, [P, Q, R, S], ["dashes", "short-overlap"]
    # A & B share a horizontal trunk, with no evidence for either exit pairing.
    yield (
        3,
        0,
        SIDES,
        [
            [(231, 183), (485, 183), (485, 218), (1096, 218), (1096, 389), (1404, 389)],
            [(385, 367), (527, 367), (527, 218), (1058, 218), (1058, 139), (1270, 139)],
            [(203, 537), (684, 537)],
            [(733, 537), (1192, 537)],
            S[:2] + [(752, 735), (1300, 735)],
        ],
        ["trunk"],
    )
    yield 4, 1, SIDES, [P, Q, R, S], ["occlude"]
    yield 3, 1, SCATTER, [U, V, W, X], ["notes"]
    yield (
        1,
        0,
        SCATTER,
        [
            [(215, 293), (828, 293), (828, 150), (1374, 150)],
            [(619, 205), (619, 760), (1180, 760)],
            [(274, 689), (596, 689), (596, 501), (1065, 501), (1065, 353)],
            [(492, 454), (905, 454), (905, 578), (878, 578)],
        ],
        ["hair"],
    )
    yield 4, 2, SCATTER, [U, V, X, Y], ["short-overlap", "notes"]
    yield (
        2,
        0,
        SCATTER,
        [
            [(215, 262), (761, 262), (761, 559)],
            [(690, 205), (690, 445), (1427, 445)],
            [(1450, 279), (1450, 372), (563, 372), (563, 690), (274, 690)],
            [(492, 448), (553, 448)],
            [(620, 448), (1113, 448), (1113, 716), (1180, 716)],
        ],
        ["dashes"],
    )
    yield (
        0,
        1,
        SCATTER,
        [
            [(215, 261), (916, 405), (916, 503), (706, 503), (706, 718), (1180, 718)],
            [(642, 205), (642, 353), (523, 353), (523, 597), (714, 597)],
            [(274, 664), (367, 664), (367, 522)],
            [(1108, 316), (1293, 316), (1293, 476), (1427, 476)],
        ],
        ["loose"],
    )
    yield 4, 2, SCATTER, [U, V, W, X], ["trunk", "hair", "notes"]


# Hand-recorded subjects. No line segments or bounding boxes enter this key.
TRUTH = (
    ({0: 6, 1: 7, 2: 4, 3: 5}, [8]),
    ({0: 7, 1: 6, 2: 4, 3: 5}, [8]),
    ({0: 7, 1: 4, 2: 5, 3: 6}, [8]),
    ({0: 6, 1: 7, 2: 4, 3: 5}, [8]),
    ({3: 7}, [0, 1, 2, 8]),
    ({1: 7, 2: 4, 3: 5}, [0, 8]),
    ({0: 4, 1: 3, 2: 5, 6: 7}, [8]),
    ({0: 3, 1: 4, 6: 2, 7: 5}, [8]),
    ({0: 4, 1: 3, 6: 7, 8: 5}, [2]),
    ({0: 5, 1: 8, 6: 3}, [7, 2]),
    ({0: 4, 1: 5, 6: 7, 2: 8}, [3]),
    ({0: 4, 1: 3, 2: 5, 6: 7}, [8]),
)
# Different label placements across revisions. Several labels are intentionally absent.
STYLES = (
    ("bottom", "top", "side", "bottom", "side", "bottom", "top", "bottom", "none"),
    ("top", "side", "none", "bottom", "top", "tilt", "bottom", "top", "side"),
    ("tilt", "bottom", "side", "none", "bottom", "top", "side", "tilt", "top"),
)
PALETTES = (
    ("CDB1C0", "E1F4EF", "EED6AD", "B7BBE8", "9FE0E7"),
    ("09132C", "516181", "36174C", "086269", "312F42"),
    ("B9DAEC", "93B1C1", "F2C687", "DDAEC6", "AECEAA"),
    ("EEEECE", "FDC7BE", "B5D1BE", "DDD8FB", "9ABCED"),
    ("D28276", "EEDEA2", "9CE4DB", "A3A0DA", "EBABC4"),
)


def solid(color):
    return f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'


def transform(x, y, w, h, attrs=""):
    return (
        f'<a:xfrm {attrs}><a:off x="{round(x * 7620)}" y="{round(y * 7620)}"/>'
        f'<a:ext cx="{round(w * 7620)}" cy="{round(h * 7620)}"/></a:xfrm>'
    )


def slide_xml(n, theme, style, layout, paths, flags):
    shapes = []
    fg = "FFF6C5" if theme == 1 else "302838"

    def obj():
        i = len(shapes) + 2
        return f'<p:cNvPr id="{i}" name="Object {i}"/>'

    def label(
        text, x, y, w, h, pt=12, angle=0, fill="", ink=fg, font="Liberation Sans"
    ):
        geo = transform(x, y, w, h, f'rot="{angle * 60000}"')
        color = solid(fill) if fill else "<a:noFill/>"
        shapes.append(
            f'<p:sp><p:nvSpPr>{obj()}<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>{geo}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{color}<a:ln><a:noFill/></a:ln></p:spPr>'
            '<p:txBody><a:bodyPr wrap="none" anchor="ctr" tIns="0" bIns="0" lIns="0" rIns="0"/><a:lstStyle/>'
            f'<a:p><a:pPr algn="ctr"/><a:r><a:rPr sz="{int(pt * 100)}">{solid(ink)}<a:latin typeface="{font}"/></a:rPr>'
            f"<a:t>{escape(text)}</a:t></a:r></a:p></p:txBody></p:sp>"
        )

    def line(a, b, color, weight, dash=False):
        x, y = a
        u, v = b
        attrs = ('flipH="1" ' if x > u else "") + ('flipV="1"' if y > v else "")
        geo = transform(min(x, u), min(y, v), abs(x - u), abs(y - v), attrs)
        pattern = '<a:prstDash val="lgDash"/>' if dash else ""
        shapes.append(
            f"<p:cxnSp><p:nvCxnSpPr>{obj()}<p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>"
            f'<p:spPr>{geo}<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{int(weight * 12700)}">{solid(color)}{pattern}</a:ln></p:spPr></p:cxnSp>'
        )

    def picture(k, box):
        x, y, w, h = box
        u, v = k % 3, k // 3
        crop = f'<a:srcRect l="{33333 * u + 550}" t="{33333 * v + 550}" r="{33333 * (2 - u) + 550}" b="{33333 * (2 - v) + 550}"/>'
        shapes.append(
            f"<p:pic><p:nvPicPr>{obj()}<p:cNvPicPr/><p:nvPr/></p:nvPicPr>"
            f'<p:blipFill><a:blip r:embed="rId2"/>{crop}<a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>{transform(x, y, w, h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
        )

    label(
        f"Ops sync    /    FIELD {n + 70}-B     working rev.",
        26,
        12,
        695,
        65,
        24,
        0,
        "",
        fg,
        "Liberation Serif",
    )
    label("review after Fri • ask T.", 1165, 34, 300, 35, 13, -4, "FFFFA6", "824F62")
    line((30, 76), (1513, 76), fg, 0.65)
    label("saved locally      //   obsolete?    confirm w/ J", 926, 852, 532, 27, 10)
    label("4x   backup list", 448, 830, 201, 27, 10, 2)
    if "notes" in flags:
        label("old callout?", 284, 373, 154, 32, 13, -11, "F8EBB0", "994444")
        line((414, 388), (527, 405), "AA5544", 0.6)
        label("!!", 1067, 534, 51, 38, 18, 16, "D4D94F", "713040")
    if theme == 1:
        inks = ("FCFAE1",) * 4
    elif "trunk" in flags:
        inks = ("3F4056",) * 4
    else:
        inks = ("474367", "8B2450", "474367", "106553")
    parts = []
    for j, points in enumerate(paths):
        for i, (a, b) in enumerate(zip(points, points[1:])):
            if "short-overlap" in flags and i == 0 and j < 2:
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                dx = (b[0] - a[0]) * 0.025
                dy = (b[1] - a[1]) * 0.025
                parts.append((a, (mid[0] + dx, mid[1] + dy), j))
                a = (mid[0] - dx, mid[1] - dy)
            if "loose" in flags and i == 1 and j != 2:
                a = (a[0] + 0.58, a[1] + 0.19)
            parts.append((a, b, j))
    for i, (a, b, j) in enumerate(parts[::2] + parts[1::2][::-1]):
        if i % 3 == 0:
            a, b = b, a
        line(
            a,
            b,
            inks[j % 4],
            0.46 if "hair" in flags else (0.86, 1.1, 0.75, 0.68)[j % 4],
            "dashes" in flags and j == 2,
        )
    # Keep labels offset from their pictures with inconsistent spacing and orientation.
    for k in (2, 6, 5, 8, 0, 7, 3, 4, 1):
        picture(k, layout[k])
        x, y, w, h = layout[k]
        place = STYLES[style][k]
        if place == "none":
            continue
        u = x + w / 2 - 66 + [-11, 4, 18][k % 3]
        v = y + h + 4
        if place == "top":
            v = y - 30
        elif place == "side":
            u = x - 134 if x >= 260 else x + w + 9
            v = y + h - 28
        label(
            NAMES[k],
            u,
            v,
            132,
            27,
            (11, 13, 10)[k % 3],
            -9 if place == "tilt" else 0,
            "FFED96" if k in (2, 5) else "",
            "272344" if k in (2, 5) else fg,
            ("Liberation Sans", "Liberation Serif", "Liberation Mono")[k % 3],
        )
    if "occlude" in flags:
        label("REDACTED", 784, 531, 146, 62, 13, -4, "383A4C", "F4EEDC")
    stops = "".join(
        f'<a:gs pos="{i * 25000}"><a:srgbClr val="{v}"/></a:gs>'
        for i, v in enumerate(PALETTES[theme])
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        f'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="{REL}">'
        f'<p:cSld><p:bg><p:bgPr><a:gradFill><a:gsLst>{stops}</a:gsLst><a:lin ang="{(38 + theme * 27) * 60000}" scaled="1"/>'
        '</a:gradFill><a:effectLst/></p:bgPr></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
        "<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>"
        + "".join(shapes)
        + "</p:spTree></p:cSld>"
        "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"
    )


def write_pptx(path):
    """Reuse the test deck master. Replace all slide content and relationships."""
    with (
        ZipFile(HERE / "handoffs.pptx") as base,
        ZipFile(path, "x", ZIP_DEFLATED) as out,
    ):
        content = base.read("[Content_Types].xml").decode()
        rels = base.read("ppt/_rels/presentation.xml.rels").decode()
        presentation = base.read("ppt/presentation.xml").decode()
        for f in base.namelist():
            if f.startswith("ppt/slides/") or f in (
                "[Content_Types].xml",
                "ppt/_rels/presentation.xml.rels",
                "ppt/presentation.xml",
            ):
                continue
            out.writestr(f, base.read(f))
        out.write(HERE / "field-photos.png", "ppt/media/field.png")
        content = content.replace(
            "</Types>", '<Default Extension="png" ContentType="image/png"/></Types>'
        )
        for n, args in enumerate(drawings(), 1):
            if n > 1:
                rels = rels.replace(
                    "</Relationships>",
                    f'<Relationship Id="rId{6 + n}" Type="{REL}/slide" Target="slides/slide{n}.xml"/></Relationships>',
                )
                presentation = presentation.replace(
                    "</p:sldIdLst>",
                    f'<p:sldId id="{255 + n}" r:id="rId{6 + n}"/></p:sldIdLst>',
                )
                content = content.replace(
                    "</Types>",
                    f'<Override PartName="/ppt/slides/slide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/></Types>',
                )
            out.writestr(f"ppt/slides/slide{n}.xml", slide_xml(n, *args))
            sr = base.read("ppt/slides/_rels/slide1.xml.rels").decode()
            sr = sr.replace(
                "</Relationships>",
                f'<Relationship Id="rId2" Type="{REL}/image" Target="../media/field.png"/></Relationships>',
            )
            out.writestr(f"ppt/slides/_rels/slide{n}.xml.rels", sr)
        out.writestr("[Content_Types].xml", content)
        out.writestr("ppt/_rels/presentation.xml.rels", rels)
        out.writestr("ppt/presentation.xml", presentation)
