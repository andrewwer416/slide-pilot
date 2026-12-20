"""Synthetic endpoint tasks. Only pixels and shuffled region boxes go to the tracer.

Coordinates and strokes are in 1600 x 900 artwork units. The answer key is
written separately from the polylines. None means no unique supported match.
"""

import math
import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

INK = "#19384e"
COLORS = ("#006f8c", "#a14232", "#593796", "#317957")


@dataclass
class Diagram:
    name: str
    code: str
    nodes: list  # (visible label, center x, center y)
    strokes: list  # polylines, independent of endpoint IDs
    expected: dict  # source label -> target label or None
    kind: str = "card"
    weight: int = 1
    colors: tuple = (INK,)
    arrows: bool = False

    def render(self, width=1600):
        image = Image.new("RGB", (1600, 900), "white")
        draw = ImageDraw.Draw(image)
        draw.text((70, 46), f"Assembly {self.code}", INK, ImageFont.load_default(38))
        for i, points in enumerate(self.strokes):
            color = self.colors[i % len(self.colors)]
            draw.line(points, fill=color, width=self.weight)
            if self.arrows:
                (a, b), (x, y) = points[-2:]
                theta = math.atan2(b - y, a - x)
                wings = [
                    (x + 16 * math.cos(t), y + 16 * math.sin(t))
                    for t in (theta - 0.4, theta + 0.4)
                ]
                draw.polygon([(x, y), *wings], color)

        font = ImageFont.load_default(24)
        regions = []
        for i, (name, x, y) in enumerate(self.nodes):
            box = (x - 90, y - 32, x + 90, y + 32)
            if self.kind == "card":
                draw.rounded_rectangle(box, 9, "#eff5f7", INK, 2)
            elif self.kind == "icon":
                # Only the pictogram is the endpoint. Its caption sits below.
                box = (x - 30, y - 30, x + 30, y + 30)
                draw.ellipse(box, COLORS[i % len(COLORS)])
                draw.polygon([(x, y - 17), (x + 16, y + 12), (x - 16, y + 12)], "white")
                y += 54
            elif self.kind == "label":
                box = draw.textbbox((x, y), name, font, anchor="mm")
            draw.text((x, y), name, INK, font, anchor="mm")
            left, top, right, bottom = box
            regions.append(
                {
                    "id": name,
                    "box": [left / 1600, top / 900, right / 1600, bottom / 900],
                }
            )

        # Avoid encoding the association in the API order or IDs.
        random.Random(self.code).shuffle(regions)
        if width != 1600:
            image = image.resize(
                (width, round(width * 9 / 16)), Image.Resampling.LANCZOS
            )
        return image, regions


def cases():
    # These twins have identical endpoint locations and labels but opposite answers.
    sides = [
        ("Alder", 160, 250),
        ("Birch", 160, 700),
        ("Canyon", 1440, 250),
        ("Delta", 1440, 700),
    ]
    straight = [[(250, 250), (1350, 250)], [(250, 700), (1350, 700)]]
    crossed = [[(250, 250), (1350, 700)], [(250, 700), (1350, 250)]]
    level = {"Alder": "Canyon", "Birch": "Delta"}
    swap = {"Alder": "Delta", "Birch": "Canyon"}
    yield Diagram("parallel", "Q-114", sides, straight, level)
    yield Diagram("cross", "Q-115", sides, crossed, swap)
    yield Diagram(
        "color-cross", "Q-119", sides, crossed, swap, colors=COLORS, arrows=True
    )
    yield Diagram(
        "elbows",
        "Q-141",
        sides,
        [
            [(250, 250), (530, 250), (530, 525), (1160, 525), (1160, 700), (1350, 700)],
            [(250, 700), (990, 700), (990, 250), (1350, 250)],
        ],
        swap,
        weight=2,
        colors=COLORS,
    )
    yield Diagram(
        "return",
        "Q-154",
        sides,
        [
            [(250, 250), (1130, 250), (1130, 455), (600, 455), (600, 700), (1350, 700)],
        ],
        {"Alder": "Delta", "Birch": None},
        weight=2,
    )
    yield Diagram("faint", "Q-168", sides, straight, level, colors=("#aaadb0",))
    yield Diagram(
        "broken",
        "Q-181",
        sides,
        [
            [(250, 250), (810, 250)],
            [(862, 250), (1350, 250)],
            [(250, 700), (1350, 700)],
        ],
        {"Alder": None, "Birch": "Delta"},
    )
    yield Diagram("disconnected", "Q-192", sides, [], {"Alder": None, "Birch": None})
    yield Diagram(
        "ambiguous",
        "Q-203",
        [
            ("Alder", 160, 480),
            ("Canyon", 1440, 444),
            ("Delta", 1440, 516),
        ],
        [[(250, 480), (1345, 480)]],
        {"Alder": None},
        arrows=True,
    )
    yield Diagram(
        "near-miss",
        "Q-204",
        [
            ("Birch", 160, 400),
            ("Delta", 1440, 400),
        ],
        [[(250, 400), (1270, 400), (1270, 318)]],
        {"Birch": None},
        weight=2,
        arrows=True,
    )
    yield Diagram(
        "pass-by",
        "Q-221",
        [
            ("Alder", 160, 400),
            ("Canyon", 1440, 400),
            ("Delta", 820, 440),
        ],
        [[(250, 400), (1350, 400)]],
        {"Alder": "Canyon"},
    )
    yield Diagram(
        "icons",
        "Q-230",
        sides,
        [[(190, 250), (1410, 700)], [(190, 700), (1410, 250)]],
        swap,
        kind="icon",
        weight=2,
        colors=COLORS,
        arrows=True,
    )
    yield Diagram(
        "bare-labels",
        "Q-248",
        sides,
        [[(200, 250), (1390, 250)], [(200, 700), (1400, 700)]],
        level,
        kind="label",
    )
    yield Diagram(
        "vertical",
        "Q-263",
        [
            ("Alder", 390, 175),
            ("Birch", 1140, 175),
            ("Canyon", 390, 800),
            ("Delta", 1140, 800),
        ],
        [[(390, 207), (1140, 768)], [(1140, 207), (390, 768)]],
        swap,
        weight=2,
        arrows=True,
    )
    yield Diagram(
        "tight-parallel",
        "Q-274",
        [
            ("Alder", 160, 410),
            ("Birch", 160, 480),
            ("Elm", 160, 550),
            ("Canyon", 1440, 410),
            ("Delta", 1440, 480),
            ("River", 1440, 550),
        ],
        [
            [(250, 410), (1350, 410)],
            [(250, 480), (1350, 480)],
            [(250, 550), (1350, 550)],
        ],
        {**level, "Elm": "River"},
    )
    yield Diagram(
        "dense",
        "Q-291",
        [
            ("Alder", 160, 170),
            ("Birch", 160, 270),
            ("Elm", 160, 370),
            ("Fir", 160, 470),
            ("Oak", 160, 570),
            ("Pine", 160, 670),
            ("Yew", 160, 770),
            ("Canyon", 1440, 170),
            ("Delta", 1440, 270),
            ("River", 1440, 370),
            ("Lake", 1440, 470),
            ("Bay", 1440, 570),
            ("Mesa", 1440, 670),
            ("Bluff", 1440, 770),
        ],
        [
            [(250, 170), (1350, 370)],
            [(250, 270), (1350, 670)],
            [(250, 370), (1350, 170)],
            [(250, 470), (1350, 570)],
            [(250, 570), (1350, 270)],
            [(250, 670), (1350, 770)],
            [(250, 770), (1350, 470)],
        ],
        {
            "Alder": "River",
            "Birch": "Mesa",
            "Elm": "Canyon",
            "Fir": "Bay",
            "Oak": "Delta",
            "Pine": "Bluff",
            "Yew": "Lake",
        },
        arrows=True,
    )

    yield from challenges()


def challenges():
    # Three sources share a contiguous band. The path from Oak hits a divider.
    yield Diagram(
        "divider",
        "R-315",
        [
            ("Fir", 360, 195),
            ("Oak", 990, 195),
            ("Pine", 645, 780),
            ("Bay", 530, 465),
            ("Mesa", 710, 465),
            ("Lake", 890, 465),
            ("Bluff", 1070, 465),
        ],
        [[(360, 227), (730, 433)], [(990, 227), (800, 433)], [(645, 748), (1040, 497)]],
        {"Fir": "Mesa", "Oak": None, "Pine": "Bluff"},
        arrows=True,
    )
    yield Diagram(
        "shallow-cross",
        "R-351",
        [
            ("Yew", 160, 398),
            ("Fir", 160, 497),
            ("Lake", 1440, 398),
            ("Bluff", 1440, 497),
        ],
        [[(250, 398), (1350, 497)], [(250, 497), (1350, 398)]],
        {"Yew": "Bluff", "Fir": "Lake"},
    )
    yield Diagram(
        "fork",
        "R-360",
        [
            ("Oak", 220, 475),
            ("Bay", 1300, 207),
            ("River", 1300, 741),
        ],
        [
            [(310, 475), (892, 475)],
            [(892, 207), (892, 741)],
            [(892, 207), (1210, 207)],
            [(892, 741), (1210, 741)],
        ],
        {"Oak": None},
        weight=2,
    )
    yield Diagram(
        "curved",
        "R-385",
        [
            ("Birch", 190, 675),
            ("Delta", 1380, 275),
            ("Elm", 190, 275),
            ("Canyon", 1380, 675),
        ],
        [
            [(280 + 101 * i, 675 - 4 * i**2) for i in range(11)],
            [(280 + 101 * i, 275 + 4 * i**2) for i in range(11)],
        ],
        {"Birch": "Delta", "Elm": "Canyon"},
        colors=COLORS,
    )
    yield Diagram(
        "same-side",
        "R-412",
        [
            ("Elm", 400, 230),
            ("Canyon", 400, 640),
            ("Delta", 915, 230),
            ("Fir", 1300, 640),
        ],
        [
            [(490, 230), (675, 230), (675, 640), (490, 640)],
            [(915, 262), (915, 640), (1210, 640)],
        ],
        {"Elm": "Canyon", "Delta": "Fir"},
        arrows=True,
    )
    yield Diagram(
        "crowded-icons",
        "R-444",
        [
            ("Alder", 250, 190),
            ("Elm", 250, 333),
            ("Yew", 250, 476),
            ("Lake", 950, 280),
            ("Delta", 950, 408),
            ("River", 950, 548),
        ],
        [
            [(280, 190), (920, 408)],
            [(280, 333), (920, 548)],
            [(280, 476), (920, 280)],
        ],
        {"Alder": "Delta", "Elm": "River", "Yew": "Lake"},
        kind="icon",
        arrows=True,
    )
    yield Diagram(
        "multiple-cross",
        "R-472",
        [
            ("Pine", 160, 167),
            ("Yew", 160, 466),
            ("Birch", 160, 765),
            ("Lake", 1440, 167),
            ("Canyon", 1440, 466),
            ("River", 1440, 765),
        ],
        [
            [(250, 167), (1350, 765)],
            [(250, 466), (1350, 466)],
            [(250, 765), (1350, 167)],
        ],
        {"Pine": "River", "Yew": "Canyon", "Birch": "Lake"},
        colors=COLORS,
    )
    yield Diagram(
        "tiny-gap",
        "R-486",
        [
            ("Alder", 415, 430),
            ("Bluff", 1190, 430),
        ],
        [[(505, 430), (735, 430)], [(749, 430), (1100, 430)]],
        {"Alder": None},
    )
