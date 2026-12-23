"""An inventory observation must not destroy stronger local text evidence."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("cv2"):
    import numpy as np

    from webui_match.reader import (
        anchors,
        caption_strips,
        enclosures,
        inventory,
        label_review,
        labels,
        landing,
        report,
        spelling,
    )


@unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
class LabelTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((360, 720, 3), 250, dtype=np.uint8)
        self.layers = np.zeros((5, 360, 720), dtype=np.uint8)
        self.a = [60, 55, 155, 75]
        self.b = [170, 55, 248, 75]
        self.paths = [
            dict(length=135, blocked=False, ends=[dict(xy=(x, 81)), dict(xy=(x, 216))])
            for x in (110, 209)
        ]

    def review(self, rows, names, paths=()):
        return label_review.review(self.rgb, self.layers, rows, [names, []], paths)

    def test_crowded_caption_can_touch_the_next_picture_in_the_column(self):
        from webui_match.reader import frames

        # Photographs have the same border. Their centers vary from row to
        # row. One real picture lacks any readable name.
        names = []
        objects = []
        tips = []
        for i, x in enumerate([75, 54, 81, 63, 91, 45, 74]):
            y = 5 + 78 * i
            objects.append(dict(frames.frame(x, y, x + 108, y + 59), border=0.96))
            if i != 2:
                names.append(dict(box=[x + 27, y + 69, x + 81, y + 89], role="item"))
            tips.append(dict(xy=[x + 113, y + 30], axis=(1.0, 0.0), tip=0))
        view = dict(objs=[], paths=[dict(ends=tips)])
        with patch.object(frames, "rectangles", return_value=objects):
            anchors.caption_frames(self.rgb, names, {"standard": view})
        bound = anchors.bind_cards(view["objs"], names)
        picks = [anchors.nearest(t, view["objs"], names, bound) for t in tips]
        self.assertEqual([p and p["label"] for p in picks], [0, 1, None, 2, 3, 4, 5])

    def test_free_end_cannot_borrow_the_label_of_a_distant_aligned_card(self):
        from webui_match.reader import frames

        names = [dict(box=[88, 53, 132, 77], role="item")]
        objs = [frames.frame(40, 35, 180, 95)]
        tip = dict(xy=[110, 310], axis=(0.0, 1.0), tip=0, near=[])
        peers = [(0, 245, 1, "item"), (0, 237, 2, "item")]
        self.assertIsNone(
            anchors.nearest(tip, objs, names, anchors.bind_cards(objs, names), peers)
        )

    def test_keep_full_reading_when_overview_is_a_fragment(self):
        row = dict(kind="visual", text="greenhouse", box=self.a)
        groups = [["greenh"], []]
        chosen, _, _ = inventory.register([row], [groups])
        self.assertEqual(chosen[0]["text"], "greenhouse")
        row.update(text="greenh", tool="greenhouse", confidence=[0.95] * 10)
        with patch.object(
            label_review.printmap, "read", return_value=[("greenhouse", [0.98] * 10)]
        ):
            lines, groups = self.review([row], ["greenh"])
        self.assertEqual(groups, [["greenhouse"], []])
        self.assertEqual(spelling.corroborate(lines, [groups])[0]["text"], "greenhouse")

    def test_visual_crop_can_include_a_separate_metric(self):
        for text, name, expected in [
            ("Bay / 5 kg North Point", "North Point", "North Point"),
            ("North Point Sensor | 19%", "North Point", "North Point"),
            ("North Point 3", "North Point", "North Point 3"),
            ("North Point East", "North Point", "North Point East"),
            ("Bay / 5 kg Greenhouse", "Green", "Bay / 5 kg Greenhouse"),
            ("North / South Station", "South Station", "North / South Station"),
        ]:
            with self.subTest(text=text):
                row = dict(kind="visual", text=text, box=self.a)
                entries, _, _ = inventory.register([row], [[[name], []]])
                self.assertEqual(entries[0]["text"], expected)
                row["tool"] = text
                entries, _, _ = inventory.register([row], [[[name], []]])
                self.assertEqual(entries[0]["text"], text)
                row = dict(kind="native", text=text, box=self.a)
                entries, _, _ = inventory.register([row], [[[name], []]])
                self.assertEqual(entries[0]["text"], text)

    def test_require_pixels_for_the_extra_letters(self):
        row = dict(
            kind="visual",
            text="junip",
            box=self.a,
            tool="juniper",
            confidence=[0.99] * 7,
        )
        with patch.object(
            label_review.printmap, "read", return_value=[("juniper", [0.4] * 7)]
        ):
            rows, groups = self.review([row], ["junip"])
        self.assertEqual(rows[0]["text"], "junip")
        self.assertEqual(groups[0], ["junip"])
        for text in ("juniper", "junip"):
            row.update(text="junip", tool="junip")
            rows, groups = self.review([row], [text])
            self.assertEqual(rows[0]["text"], "junip")

    def test_short_prefix_requires_two_readers_on_the_original_word(self):
        # The model has seen only the beginning of a long word. Neither
        # reading gets to borrow pixels from an adjacent caption.
        def read(part, tool, printed, scores=0.99, names=None):
            row = dict(
                kind="visual",
                text=part,
                tool=tool,
                box=self.a,
                confidence=[scores] * len(tool),
            )
            with patch.object(
                label_review.printmap,
                "read",
                return_value=[(printed, [0.99] * len(printed))],
            ) as local:
                rows, groups = self.review([row], names or [part])
            if local.called:
                self.assertEqual(local.call_args.args[1], [self.a])
            self.assertEqual(rows[0]["box"], self.a)
            return rows[0]["text"], groups[0]

        self.assertEqual(
            read("Spec", "Spectrometer", "Spectrometer"),
            ("Spectrometer", ["Spectrometer"]),
        )
        for tool, word, confidence in (
            ("Spectrometer", "Spec", 0.99),
            ("Spectrometer", "Spectroscopy", 0.99),
            ("Spectrometer", "Spectrometer", 0.35),
            ("Specification", "Spec ification", 0.99),
            ("Spec", "Specification", 0.99),
        ):
            with self.subTest(tool=tool, word=word):
                self.assertEqual(
                    read("Spec", tool, word, confidence), ("Spec", ["Spec"])
                )
        for names in (["Spec", "Spec"], ["Spec", "Spectrometer"]):
            self.assertEqual(
                read("Spec", "Spectrometer", "Spectrometer", names=names),
                ("Spec", names),
            )
        self.assertEqual(read("S12A", "S12A987654", "S12A987654"), ("S12A", ["S12A"]))

    def test_shared_prefix_is_not_a_unique_site(self):
        rows = [
            dict(kind="native", text=word, box=b)
            for word, b in [("Redwood", self.a), ("Redwing", self.b)]
        ]
        _, groups = self.review(rows, ["Redw"])
        self.assertEqual(groups[0], ["Redw"])

    def test_a_wire_touching_text_does_not_expand_the_label_box(self):
        self.rgb[65, 10:110] = 25
        row = dict(kind="visual", text="Orchid", box=self.a, tool="Orchid")
        with patch.object(
            label_review.printmap, "read", return_value=[("Orchid", [0.97] * 6)]
        ) as check:
            lines, groups = self.review([row], ["Orchid"])
        self.assertLess(check.call_args.args[1][0][0], self.a[0])
        self.assertEqual(lines, [row])
        self.assertEqual(groups[0], ["Orchid"])

    def test_recover_two_pdf_text_objects_with_independent_contacts(self):
        merged = labels.native_lines(
            [
                dict(kind="native", text="Orchid", box=self.a),
                dict(kind="native", text="Clover", box=self.b),
            ]
        )
        self.assertEqual(len(merged), 1)
        for names in (["Orchid Clover"], ["Orchid", "Clover"]):
            with self.subTest(names=names):
                lines, groups = self.review(merged, names, self.paths)
                selected, _, unused = inventory.register(lines, [groups])
                self.assertEqual(unused, [])
                self.assertEqual([s["box"] for s in selected], [self.a, self.b])
                self.assertEqual(groups[0], ["Orchid", "Clover"])

    def test_a_single_enclosure_keeps_its_full_centered_name(self):
        import cv2

        for form in ("diamond", "oval", "two nodes", "background"):
            with self.subTest(form=form):
                image = self.rgb.copy()
                if form == "diamond":
                    points = np.array([(15, 65), (154, 7), (293, 65), (154, 123)])
                    cv2.polylines(image, [points], True, (25, 25, 25), 2)
                elif form == "oval":
                    cv2.ellipse(image, (154, 65), (137, 57), 0, 0, 360, (25, 25, 25), 2)
                elif form == "two nodes":
                    cv2.rectangle(image, (47, 35), (160, 95), (25, 25, 25), 2)
                    cv2.rectangle(image, (165, 35), (260, 95), (25, 25, 25), 2)
                else:
                    cv2.rectangle(image, (20, 5), (295, 213), (25, 25, 25), 2)
                surfaces = enclosures.find(image)
                self.assertTrue(surfaces)
                merged = labels.native_lines(
                    [
                        dict(kind="native", text="Central", box=self.a),
                        dict(kind="native", text="Depot", box=self.b),
                    ]
                )
                rows, groups = label_review.review(
                    image,
                    self.layers,
                    merged,
                    [["Central Depot"]],
                    self.paths,
                    outlines=surfaces,
                )
                expected = (
                    ["Central Depot"]
                    if form in {"diamond", "oval"}
                    else ["Central", "Depot"]
                )
                self.assertEqual([r["text"] for r in rows], expected)
                self.assertEqual(groups, [expected])

    def test_local_readings_must_confirm_partition_on_flattened_slide(self):
        for a, y, b, t in (self.a, self.b):
            self.rgb[y + 2 : t - 2, a:b] = 10
        row = dict(kind="visual", text="Orchid Clover", box=[60, 55, 248, 75])
        for other, count in (("Clover", 2), ("Cover", 1)):
            with patch.object(
                label_review.printmap,
                "read",
                return_value=[("Orchid", [0.99] * 6), (other, [0.99] * 6)],
            ):
                lines, groups = self.review([row], ["Orchid Clover"], self.paths)
            self.assertEqual(len(lines), count)
            self.assertEqual(len(groups[0]), count)

    def test_real_multiword_label_and_one_contact_stay_together(self):
        rows = labels.native_lines(
            [
                dict(kind="native", text="Green", box=self.a),
                dict(kind="native", text="Harbor", box=self.b),
            ]
        )
        lines, groups = self.review(rows, ["Green Harbor"], self.paths[:1])
        self.assertEqual([s["text"] for s in lines], ["Green Harbor"])
        self.assertEqual(groups[0], ["Green Harbor"])
        rows = [
            dict(kind="native", text="Green", box=self.a),
            dict(kind="native", text="Harbor", box=self.b),
        ]
        _, groups = self.review(rows, ["Green Harbor"], self.paths[:1])
        self.assertEqual(groups[0], ["Green Harbor"])
        self.layers[2, 46:83, 50:259] = 255
        lines, groups = self.review(rows, ["Green Harbor"], self.paths)
        self.assertEqual(groups[0], ["Green Harbor"])
        self.assertFalse(any(line.get("separate") for line in lines))

    def test_paths_inside_a_picture_cannot_split_the_caption_at_its_edge(self):
        rgb = np.full((210, 380, 3), 43, np.uint8)
        a, b = [102, 161, 177, 180], [185, 161, 260, 180]
        rgb[27:149, 72:290] = [206, 211, 185]
        rgb[27:149, 132:135] = [180, 48, 55]
        rgb[27:149, 227:229] = [140, 25, 12]
        self.assertTrue(label_review._shared_rim(rgb, a, b))
        rgb[27:149, 179:183] = 43
        self.assertFalse(label_review._shared_rim(rgb, a, b))

    def test_two_faint_strokes_can_support_distinct_sites_after_a_mask_miss(self):
        rows = labels.native_lines(
            [
                dict(kind="native", text="Poppy", box=self.a),
                dict(kind="native", text="Rose", box=self.b),
            ]
        )
        self.rgb[81:216, 110] = 227
        self.rgb[81:216, 209] = 227
        lines, groups = self.review(rows, ["Poppy Rose"])
        self.assertEqual([r["box"] for r in lines], [self.a, self.b])
        self.assertEqual(groups[0], ["Poppy", "Rose"])
        self.assertFalse(np.any(self.layers))

    def test_a_shared_gradient_is_not_a_single_landing_site(self):
        # The detector and the PDF agree that one long colored panel
        # surrounds an entire row. The contacts are at its bottom edge.
        ramp = np.linspace([74, 211, 191], [246, 173, 104], 700)
        self.rgb[30:100, 10:710] = ramp.astype("uint8")
        self.layers[2, 30:100, 10:710] = 255
        words = (
            ("Orchid", self.a),
            ("Clover", self.b),
            ("North", [344, 55, 406, 75]),
            ("Deck", [545, 55, 597, 75]),
        )
        lines = labels.native_lines(
            [dict(kind="native", text=t, box=b) for t, b in words]
        )
        self.assertEqual(len(lines), 3)
        names = ["Orchid Clover", "North", "Deck"]
        paths = [
            dict(length=125, blocked=False, ends=[dict(xy=(x, 102)), dict(xy=(x, 227))])
            for x in [105, 209, 375, 569]
        ]
        for n in (0, 1, 2, 4):
            with self.subTest(contacts=n):
                found, groups = self.review(lines, names, paths[:n])
                self.assertEqual(
                    [q["text"] for q in found],
                    ["Orchid", "Clover", "North", "Deck"] if n >= 2 else names,
                )
                self.assertEqual(groups[0], [q["text"] for q in found])

    def test_overview_can_reverse_two_words_on_the_same_strip(self):
        self.rgb[30:100, 10:710] = np.linspace([115, 155, 217], [237, 173, 91], 700)
        labels_on_strip = [
            dict(kind="native", text=t, box=b)
            for t, b in (
                ("Orchid", self.a),
                ("Clover", self.b),
                ("North", [344, 55, 406, 75]),
                ("West", [545, 55, 597, 75]),
            )
        ]
        names = ["Clover Orchid", "North", "West"]
        paths = [
            dict(length=125, blocked=False, ends=[dict(xy=(x, 102)), dict(xy=(x, 227))])
            for x in (105, 209, 375, 569)
        ]
        for rows in (labels.native_lines(labels_on_strip), labels_on_strip):
            with self.subTest(separate=len(rows) == 4):
                found, groups = self.review(rows, names, paths)
                self.assertEqual(
                    [line["text"] for line in found],
                    ["Orchid", "Clover", "North", "West"],
                )
                self.assertEqual(groups[0], [line["text"] for line in found])
                self.assertEqual(self.review(rows, names, paths[1:])[1][0], names)
                other = ["Clover Orchard", *names[1:]]
                self.assertEqual(self.review(rows, other, paths)[1][0], other)

    def test_one_real_approach_overrides_spurious_tips_inside_a_caption(self):
        self.rgb[30:100, 10:710] = np.linspace([115, 155, 217], [237, 173, 91], 700)
        rows = labels.native_lines(
            [
                dict(kind="native", text=t, box=b)
                for t, b in (
                    ("Oak", [58, 55, 112, 75]),
                    ("Hill", [119, 55, 168, 75]),
                    ("North", [344, 55, 406, 75]),
                    ("West", [545, 55, 597, 75]),
                )
            ]
        )
        paths = [
            dict(length=130, blocked=False, ends=[dict(xy=(x, 85)), dict(xy=(x, 215))])
            for x in (84, 143)
        ]
        names = ["Oak Hill", "North", "West"]
        for xs, expected in [
            ([101, 104], names),
            ([84, 143], ["Oak", "Hill", "North", "West"]),
        ]:
            with (
                self.subTest(shafts=xs),
                patch.object(
                    caption_strips,
                    "arrivals",
                    side_effect=lambda rgb, fields: [(x, fields[0][3]) for x in xs],
                ),
            ):
                found, groups = self.review(rows, names, paths)
                self.assertEqual([q["text"] for q in found], expected)
                self.assertEqual(groups[0], expected)

    def test_three_words_split_only_where_both_landings_are_centered(self):
        ramp = np.linspace([194, 85, 241], [63, 226, 178], 700)
        self.rgb[30:100, 10:710] = ramp.astype("uint8")
        self.layers[2, 30:100, 10:710] = 255
        words = (
            ("Oak", [60, 55, 105, 75]),
            ("Hill", [112, 55, 145, 75]),
            ("Gate", [157, 55, 203, 75]),
            ("North", [344, 55, 406, 75]),
            ("Deck", [545, 55, 597, 75]),
        )
        lines = labels.native_lines(
            [dict(kind="native", text=t, box=b) for t, b in words]
        )
        names = ["Oak Hill Gate", "North", "Deck"]
        # Both ways of reading the text are exact. Only the positions of
        # the two landings can place the middle word.
        for first, second, expected in [
            (101, 180, ["Oak Hill", "Gate"]),
            (82, 158, ["Oak", "Hill Gate"]),
            (82, 180, ["Oak Hill Gate"]),
        ]:
            paths = [
                dict(
                    length=125,
                    blocked=False,
                    ends=[dict(xy=(x, 102)), dict(xy=(x, 227))],
                )
                for x in (first, second, 375, 569)
            ]
            with self.subTest(x=(first, second)):
                _, groups = self.review(lines, names, paths)
                self.assertEqual(groups[0], expected + names[1:])

    def test_one_landing_requires_agreement_from_other_labels(self):
        self.rgb[30:100, 10:710] = np.linspace([146, 155, 235], [235, 101, 165], 700)
        self.layers[2, 30:100, 10:710] = 255
        words = (
            ("Orchid", self.a),
            ("Clover", self.b),
            ("North", [290, 55, 356, 75]),
            ("Deck", [450, 55, 498, 75]),
            ("River", [590, 55, 640, 75]),
        )
        lines = labels.native_lines(
            [dict(kind="native", text=t, box=b) for t, b in words]
        )
        names = ["Orchid Clover", "North", "Deck", "River"]
        for target, peers, split in [
            (105, [323, 475, 615], True),
            (155, [323, 475, 615], False),
            (105, [323, 475], False),
        ]:
            paths = [
                dict(
                    length=125,
                    blocked=False,
                    ends=[dict(xy=(x, 102)), dict(xy=(x, 227))],
                )
                for x in [target, *peers]
            ]
            with self.subTest(x=target, peers=peers):
                _, groups = self.review(lines, names, paths)
                self.assertEqual(
                    groups[0], ["Orchid", "Clover", *names[1:]] if split else names
                )

    def test_verified_landings_can_reopen_a_merged_label_without_adding_a_path(self):
        def resolve(
            ends,
            *,
            wording=("Cedar", "Birch"),
            peers=4,
            gap=15,
            rim=False,
            opposite=False,
            conflict=False,
        ):
            lines = [
                dict(
                    text=t,
                    role="dest",
                    gradient=True,
                    kind="visual",
                    box=[x - 27, 55, x + 27, 75],
                )
                for x, t in [
                    (322, "Hill"),
                    (420, "Lake"),
                    (540, "Park"),
                    (642, "Dune"),
                ][:peers]
            ]
            label = dict(
                text="Cedar Birch",
                role="dest",
                gradient=True,
                kind="visual",
                box=[60, 55, 248, 75],
            )
            if rim:
                label.update(strip=[10, 30, 710, 100], approaches=[[110, 100]])
            lines.insert(0, label)
            if conflict:
                lines.append(dict(text="Cedar", role="item"))
            rows = [
                dict(b=i + 1, ends=[[x, 210], [x, 30 if opposite and i < 2 else 100]])
                for i, x in enumerate([322, 420, 540, 642][:peers])
            ]
            rows.extend(dict(b=0, ends=[[x, 210], [x, y]]) for x, y in ends)
            rgb = self.rgb.copy()
            rgb[30:100, 10:710] = np.linspace([146, 155, 235], [235, 101, 165], 700)
            rgb[55:75, 60:155] = 15
            rgb[55:75, 155 + gap : 248] = 15
            with (
                patch.object(label_review, "_read", return_value=wording),
                patch.object(
                    caption_strips,
                    "arrivals",
                    return_value=[(210, 30)] if opposite else [],
                ),
            ):
                label_review.check_landings(rgb, lines, rows)
            self.assertEqual(len(rows), peers + len(ends))
            self.assertEqual([r["ends"][1] for r in rows[peers:]], ends)
            return [lines[r["b"]]["text"] for r in rows[peers:]]

        both = [[110, 100], [210, 30]]
        merged = ["Cedar Birch"] * 2
        self.assertEqual(resolve(both), ["Cedar", "Birch"])
        self.assertEqual(resolve(both[::-1]), ["Birch", "Cedar"])
        self.assertEqual(resolve(both, wording=["Cedar", "Bir"]), merged)
        self.assertEqual(resolve(both, peers=2), merged)
        self.assertEqual(resolve(both, conflict=True), merged)
        self.assertEqual(resolve([[110, 100], [155, 30]]), merged)
        self.assertEqual(resolve(both[:1]), merged[:1])
        self.assertEqual(resolve(both[:1], opposite=True), ["Cedar"])
        self.assertEqual(resolve(both[:1], rim=True), ["Cedar"])
        self.assertEqual(resolve(both[:1], rim=True, gap=7), merged[:1])
        self.assertEqual(resolve(both, gap=2), merged)

    def test_a_restored_ending_needs_a_second_reading(self):
        def read(word):
            return word, [0.99] * len(word)

        def check(allowed=(), **views):
            return caption_strips._extension(
                "orch",
                {key: read(v) for key, v in views.items()},
                allowed,
                label_review._longer,
            )

        self.assertIsNone(check(["orchid"], color="Orch", local="Orch"))
        self.assertIsNone(check(color="Orchid", wide="Orchid"))
        self.assertIsNone(check(flat="Orchi", glyph="Orchi", color="Orchid"))
        self.assertIsNone(
            check(flat="Orchid", color="Orchid", local="Orchard", wide="Orchard")
        )
        self.assertEqual(
            check(flat="Orchi", glyph="Orchi", local="Orchid", wide="Orchid"), "Orchid"
        )
        self.assertEqual(check(["orchid"], local="Orchid"), "Orchid")

    def test_oblique_trace_needs_a_unique_local_contact(self):
        strip = [10, 200, 710, 284]
        label = dict(box=[510, 229, 604, 250], strip=strip, approaches=[(558, 200)])

        def check(x=546, y=195, axis=(-0.91, -0.42), extra=()):
            return caption_strips.contact(
                dict(xy=(x, y), axis=axis), label, [label, *extra]
            )

        self.assertTrue(check())
        self.assertFalse(check(x=586))
        self.assertFalse(check(x=532))
        label["approaches"] = []
        self.assertFalse(check())
        label["approaches"] = [(558, 200)]
        self.assertFalse(check(y=176))
        self.assertFalse(check(axis=(-0.91, 0.42)))
        self.assertFalse(check(axis=(-1, 0)))
        self.assertFalse(check(extra=[dict(box=[574, 230, 675, 248], strip=strip)]))
        self.assertFalse(caption_strips.contact({}, dict(box=self.b), []))

    def test_internal_contour_is_not_a_gap_after_a_measured_landing(self):
        label = dict(
            box=[498, 214, 598, 235], strip=[10, 186, 710, 264], approaches=[(548, 264)]
        )

        def check(y=266, side=1, point=(548, 231)):
            tip = [548, y]
            ends = [[548, 352], tip]
            row = dict(ends=ends if side else ends[::-1], path=[ends])
            measurement = dict(tip=tip, contact=point, side=side, label=0)
            return landing.reaches_rim(row, measurement, [label])

        for side in (0, 1):
            self.assertTrue(check(side=side))
            self.assertFalse(check(y=274, side=side))
            self.assertFalse(check(side=side, point=(548, 279)))
            self.assertFalse(check(side=side, point=(548, 263)))
        label["approaches"] = [(591, 264)]
        self.assertFalse(check())
        label.pop("strip")
        self.assertFalse(check())

    def test_an_omitted_name_needs_a_word_break_and_two_landings(self):
        from collections import Counter

        line = dict(
            kind="visual",
            text="OrchidClover",
            tool="Orchid Clover",
            box=[60, 55, 248, 75],
            confidence=[0.99] * 12,
        )
        fields = [(10, 30, 710, 100)]

        def split(supported, **update):
            with (
                patch.object(
                    label_review,
                    "_cuts",
                    return_value=[((self.a, self.b), ("Orchid", "Clover"))],
                ),
                patch.object(label_review, "_read", side_effect=AssertionError),
            ):
                rows, _ = label_review._separate(
                    self.rgb,
                    [dict(line, **update)],
                    Counter(["orchid"]),
                    lambda *args, **kwargs: supported,
                    fields,
                    self.rgb,
                )
            return [r["text"] for r in rows]

        self.assertEqual(split(True), ["Orchid", "Clover"])
        self.assertEqual(split(False), ["OrchidClover"])
        self.assertEqual(split(True, tool="OrchidClover"), ["OrchidClover"])
        self.assertEqual(split(True, tool="Orchid Cloud"), ["OrchidClover"])

    def test_gradient_with_no_edge_supplies_text_only(self):
        self.rgb[:] = np.linspace([65, 38, 93], [255, 163, 79], 720)
        self.layers[2] = 255
        words = (
            ("Oak", self.a),
            ("Hill", self.b),
            ("North", [290, 55, 356, 75]),
            ("Deck", [450, 55, 498, 75]),
            ("River", [590, 55, 640, 75]),
        )
        lines = labels.native_lines(
            [dict(kind="native", text=t, box=b) for t, b in words]
        )
        self.assertFalse(caption_strips.find(self.rgb, lines))
        self.assertEqual(len(caption_strips.backgrounds(self.rgb, lines, [])), 1)
        names = ["Oak Hill", "North", "Deck", "River"]
        found, groups = self.review(lines, names, self.paths)
        self.assertEqual(groups[0], ["Oak", "Hill", *names[1:]])
        self.assertTrue(all("strip" not in r for r in found))
        _, groups = self.review(lines, names)
        self.assertEqual(groups[0], names)
        # A dashboard made of four different solid fills has jumps in
        # color, with no continuous transition behind the text.
        for i in range(4):
            self.rgb[:, i * 180 : (i + 1) * 180] = [94 + i * 28, 150 - i * 15, 232]
        self.assertFalse(caption_strips.backgrounds(self.rgb, lines, []))

    def test_blank_crop_needs_two_local_reads_and_inventory_support(self):
        def check(color, normal):
            views = {
                key: (name, [0.99] * len(name))
                for key, name in zip(
                    ["color", "wide", "flat", "local", "glyph"],
                    [color, color, normal, normal, ""],
                )
            }
            return caption_strips._missing(
                views, {"oakriver": 1, "greenh": 1}, label_review._longer
            )

        self.assertEqual(check("Greenhouse", "Greenhouse"), "Greenhouse")
        self.assertEqual(check("Oak River", "Oak River"), "Oak River")
        self.assertEqual(check("River", "River"), "River")
        self.assertIsNone(check("Park", "Park"))
        self.assertIsNone(check("Greenhouse", "Green"))
        self.assertIsNone(check("Oak River", ""))

    def test_missing_neighbors_need_distinct_landings_and_two_readable_crops(self):
        from collections import Counter

        names = Counter({"northbay": 1})
        field = [0, 30, 720, 100]
        self.rgb[54:73, 110:191] = 60
        self.rgb[55:73, 198:254] = 60
        flat = self.rgb.copy()

        def recover(contacts, disagree=False):
            lines = [
                dict(text=str(x), kind="visual", box=[x, 55, x + 55, 75])
                for x in (310, 465, 620)
            ]

            def read(image, boxes):
                words = ["North", "Ray" if disagree and image is flat else "Bay"]
                self.assertEqual(len(boxes), 2)
                return [(w, [0.99] * len(w)) for w in words]

            with patch.object(caption_strips.printmap, "read", read):
                caption_strips.restore_pair(
                    self.rgb,
                    flat,
                    [field],
                    [(x, 100) for x in contacts],
                    lines,
                    names,
                    [["North Bay"]],
                    None,
                )
            return [r["text"] for r in lines[3:]]

        self.assertEqual(recover([148, 226]), ["North", "Bay"])
        self.assertFalse(recover([148, 226], True))
        self.assertFalse(recover([180, 183]))
        self.assertFalse(recover([]))

    def test_landing_with_no_label_cannot_borrow_its_neighbor(self):
        band = [10, 30, 710, 99]
        rows = [
            dict(kind="native", text=name, box=box)
            for name, box in [
                ("Alder", [53, 52, 117, 76]),
                ("Sunset", [250, 52, 324, 76]),
                ("Cove", [419, 51, 478, 77]),
                ("Bridge", [575, 52, 652, 76]),
            ]
        ]
        occupied = [(85, 99), (283, 99), (448, 99), (618, 99)]
        caption_strips.place(rows, [band], occupied)
        visible = {inventory.token(r["text"]): [r] for r in rows}
        self.assertIsNone(caption_strips.surviving("Bright Sunset", visible))
        caption_strips.place(rows, [band], occupied + [(182, 99)])
        self.assertEqual(caption_strips.surviving("Bright Sunset", visible), "Sunset")
        self.assertIsNone(caption_strips.surviving("Sunset Bright", visible))
        self.assertIsNone(caption_strips.surviving("Cove Bridge", visible))
        links = [
            dict(a=3, b=1, ends=[[618, 101], [284, 102]]),
            dict(a=2, b=1, ends=[[448, 102], [186, 104]]),
            dict(a=1, b=0, ends=[[182, 96], [85, 100]]),
            dict(a=3, b=None, reason="unconnected"),
        ]
        caption_strips.verify(rows, links)
        self.assertEqual(links[0]["b"], 1)
        for row in links[1:3]:
            self.assertIsNone(row["b"])
            self.assertEqual(row["reason"], "unlabeled")
        self.assertEqual(links[3]["reason"], "unconnected")
        answer = report.answer(
            dict(source="Test.pptx", page=2, state="partial", lines=rows, rows=links)
        )
        self.assertIn("no readable caption at the endpoint", answer)

    def test_short_symbols_need_consistent_letters_at_unique_locations(self):
        from webui_match.reader import second_read

        readings = ["elm", "7", "7", "l", "Q", "A", "R"]
        lines = [
            dict(text="", kind="visual", box=[i * 49, 30, i * 49 + 34, 52])
            for i in range(len(readings))
        ]
        lines[4].update(tool="R", confidence=[0.91])
        variants = [(w, [0.95] * len(w)) for w in readings]

        def read(_, box):
            word = readings[box[0] // 49].lower()
            return [(word, None)] * (4 if word == "r" else 6)

        with (
            patch.object(label_review.printmap, "read", return_value=variants),
            patch.object(second_read, "read", read),
        ):
            label_review._short_names(
                self.rgb, lines, [["Elm", "7", "l", "Q", "A", "R"]]
            )
        self.assertEqual([r["text"] for r in lines], ["Elm", "", "", "", "", "A", ""])

    def test_omitted_subscripts_must_be_visible_in_their_own_crops(self):
        from webui_match.reader import second_read

        symbols = ["T1", "T2", "T3", "Pt"]
        lines = [
            dict(text="", kind="visual", box=[j * 84, 60, j * 84 + 47, 92])
            for j in range(len(symbols))
        ]
        strict = [(w, [0.96, 0.73 if w == "T2" else 0.88]) for w in symbols]

        def padded(_, box):
            key = symbols[box[0] // 84].casefold()
            votes = 6 if key != "t2" else (2 if box[1] == 60 else count)
            return [(key, None)] * votes + [("", None)] * (6 - votes)

        with (
            patch.object(label_review.printmap, "read", return_value=strict),
            patch.object(second_read, "read", padded),
        ):
            count = 3
            label_review._short_names(self.rgb, lines, [symbols])
            self.assertTrue(all(not row["text"] for row in lines))
            count = 5
            label_review._short_names(self.rgb, lines, [symbols])
        self.assertEqual([r["text"] for r in lines], symbols)

    def test_wide_color_rim_survives_a_local_compression_patch(self):
        band = self.rgb[120:179, 20:701]
        band[:, :, :] = np.linspace([160, 42, 25], [20, 76, 205], 681)
        self.rgb[104:120:2, 377:455] = 30
        fields = list(caption_strips.boundaries(self.rgb))
        self.assertEqual(len(fields), 1)
        self.assertLessEqual(abs(fields[0][1] - 120), 2)
        self.rgb[104:120:2, 20:701] = 30
        self.assertEqual(list(caption_strips.boundaries(self.rgb)), [])

    def test_unmarked_turn_cannot_steal_a_route_to_a_missing_name(self):
        sites = [{}, dict(unlabeled=[(576, 288)])]
        start, crossing, blank, named = [75, 38], [237, 119], [569, 285], [234, 284]
        turn = dict(
            a=0,
            b=1,
            ends=[start, named],
            unmarked_fork=True,
            path=[[start, crossing], [crossing, blank], [crossing, named]],
        )
        rows = [
            turn,
            dict(turn, a=1, b=0, ends=[named, start]),
            dict(turn, joints=[crossing]),
            dict(
                turn, path=[[start, crossing], [[272, 136], blank], [crossing, named]]
            ),
            dict(
                turn,
                path=[
                    [start, crossing],
                    [crossing, [400, 132], blank],
                    [crossing, named],
                ],
            ),
        ]
        caption_strips.verify(sites, rows)
        self.assertEqual([row["b"] for row in rows], [None, None, 1, 1, 1])

    def test_disputed_names_need_a_single_physical_landing_in_every_view(self):
        field = [22, 260, 689, 330]
        lines = [
            dict(
                text="North",
                box=[100, 289, 188, 310],
                strip=field,
                approaches=[(144, 260)],
            ),
            dict(
                text="South",
                box=[200, 289, 262, 310],
                strip=field,
                approaches=[(231, 260)],
            ),
            dict(text="Depot", box=[198, 14, 270, 38]),
        ]

        def route(end):
            start = [231, 44]
            return dict(
                paths=[dict(ends=[dict(xy=start), dict(xy=end)], edges=[[start, end]])]
            )

        def decide(x):
            mark = dict(index=0, start=dict(tip=0), end=dict(tip=1))
            ways = dict(
                a=route([231, 256]),
                b=route([230, 258]),
                c=route([231, 254]),
                d=route([x, 257]),
            )
            row = dict(
                a=2,
                b=None,
                reason="conflict",
                alternatives=[
                    dict(b=0, stage="a", choice=mark, witnesses=[("b", mark)]),
                    dict(b=1, stage="c", choice=mark, witnesses=[("d", mark)]),
                ],
            )
            caption_strips.settle(lines, ways, [row])
            return row

        chosen = decide(230)
        self.assertEqual(chosen["b"], 1)
        self.assertEqual(chosen["alternatives"][0]["stage"], "c")
        self.assertIsNone(decide(144)["b"])
        self.assertIsNone(decide(198)["b"])

    def test_undetected_print_needs_a_local_approach_and_a_real_word(self):
        band = [10, 30, 710, 99]
        lines = [
            dict(kind="native", text=str(x), box=[x, 52, x + 68, 76])
            for x in (46, 249, 430, 574)
        ]
        flat = self.rgb.copy()
        flat[54:73, 143:216:2] = 30
        flat[50:80, 333:377] = 12
        tips = [(180, 99), (355, 99)]
        for arrivals, expected in [([], 0), (tips[1:], 0), (tips, 1)]:
            boxes = list(caption_strips._proposals(flat, lines, [band], arrivals))
            self.assertEqual(len(boxes), expected)

        # The shape or the expectation of a name by itself cannot create one.
        def skip(*args):
            return [("", []) for _ in args[1]]

        with (
            patch.object(caption_strips.printmap, "read", skip),
            patch.object(caption_strips.printmap, "custom", skip),
        ):
            caption_strips.restore_missing(
                self.rgb,
                flat,
                [band],
                tips,
                lines,
                {"fern": 1},
                None,
                label_review._extent,
                label_review._longer,
            )
        self.assertEqual(len(lines), 4)

    def test_last_letters_can_belong_to_a_rediscovered_name(self):
        box = [220, 52, 334, 75]
        end = dict(text="rn", kind="visual", box=[310, 53, 332, 76])
        self.assertTrue(caption_strips._fragment(end, box, "lantern", {"lante": 1}))
        for part, names in [
            (end, {"rn": 1}),
            (dict(end, kind="native"), {}),
            (dict(end, text="rt"), {}),
            (dict(end, box=[255, 53, 284, 75]), {}),
            (dict(end, box=[340, 53, 365, 76]), {}),
        ]:
            self.assertFalse(caption_strips._fragment(part, box, "lantern", names))

    def test_one_pdf_run_on_a_gradient_can_have_a_real_gap(self):
        for x, y, r, b in [self.a, self.b]:
            self.rgb[y + 1 : b - 1, x:r] = 0
        row = dict(kind="native", text="OrchidClover", box=[60, 55, 248, 75])
        self.assertFalse(list(label_review._cuts(self.rgb, row)))
        self.assertEqual(
            list(label_review._cuts(self.rgb, row, True)), [([self.a, self.b], None)]
        )

    def test_strip_contact_needs_a_sustained_approach(self):
        import cv2

        bounds = [20, 45, 700, 94]
        self.rgb[45:94, 20:700] = np.linspace([115, 155, 217], [237, 173, 91], 680)
        cv2.line(self.rgb, (102, 94), (113, 249), (105, 137, 171), 1)
        cv2.line(self.rgb, (330, 115), (330, 208), (12, 99, 84), 1)
        cv2.line(self.rgb, (410, 94), (621, 94), (12, 99, 84), 1)
        tips = list(caption_strips.arrivals(self.rgb, [bounds]))
        self.assertTrue(tips)
        self.assertTrue(all(abs(102 - x) < 5 and abs(y - 94) < 2 for x, y in tips))

    def test_indexed_word_bounds_are_restricted_to_the_selected_image(self):
        from types import SimpleNamespace

        good = ["Bright", 130, 230, 240, 60]
        page = SimpleNamespace(
            ocr_boxes=[
                good,
                ["hidden", -1, 35, 55, 50],
                ["no", 4, 5, 6, float("nan")],
                ["wrong", 2356, 100, 680, 35],
                ["bad", True, "", 2, None],
                {},
                5,
            ]
        )
        self.assertEqual(
            caption_strips.indexed(page, (360, 720, 3)), [("Bright", [39, 69, 111, 87])]
        )
        self.assertEqual(caption_strips.indexed(None, self.rgb.shape), [])

    def test_two_approaches_do_not_detach_a_numeric_suffix(self):
        rows = labels.native_lines(
            [
                dict(kind="native", text=t, box=b)
                for t, b in [("Section", self.a), ("7", self.b)]
            ]
        )
        result, groups = self.review(rows, ["Section 7"], self.paths)
        self.assertEqual([v["text"] for v in result], ["Section 7"])
        self.assertEqual(groups[0], ["Section 7"])

    def test_tall_backdrop_needs_both_tips_and_three_independent_peers(self):
        field = [[0, 40, 710, 90]]
        lines = [
            dict(text=str(i), box=[x - 30, 55, x + 30, 75])
            for i, x in enumerate([336, 471, 601])
        ]
        tips = [(108, 19), (211, 108), (336, 19), (471, 108), (600, 18)]

        def ok(points):
            return label_review._offset_tips(self.a, self.b, points, lines, field)

        self.assertTrue(ok(tips))
        for j in range(len(tips)):
            self.assertFalse(ok(tips[:j] + tips[j + 1 :]))
        self.assertFalse(ok([*tips, (113, 108)]))
        self.assertFalse(ok(tips[:-1] + [(603, 131)]))

    def test_broken_arm_cannot_claim_a_distant_word_on_a_wide_backdrop(self):
        lines = [
            dict(box=[90, 244, 180, 273]),
            dict(box=self.a, gradient=True, separate=True),
        ]

        def check(y, surface=None):
            rows = [
                dict(a=0, b=1, ends=[[121, 240], [112, y]], surfaces=[None, surface])
            ]
            caption_strips.verify(lines, rows)
            return rows[0]["b"]

        self.assertIsNone(check(206))
        self.assertEqual(check(116), 1)
        self.assertEqual(check(206, [60, 48, 170, 206]), 1)

    def test_letter_suffix_stays_attached_unless_listed_separately(self):
        near = [162, 55, 178, 75]
        rows = labels.native_lines(
            [
                dict(kind="native", text=t, box=b)
                for t, b in (("Panel", self.a), ("B", near))
            ]
        )
        paths = [
            dict(length=135, blocked=False, ends=[dict(xy=(x, 81)), dict(xy=(x, 216))])
            for x in (110, 170)
        ]
        keep, groups = self.review(rows, ["Panel B"], paths)
        self.assertEqual([r["text"] for r in keep], ["Panel B"])
        self.assertEqual(groups[0], ["Panel B"])
        parts, groups = self.review(rows, ["Panel", "B"], paths)
        self.assertEqual([r["text"] for r in parts], ["Panel", "B"])
        self.assertEqual(groups[0], ["Panel", "B"])

    def test_literal_ampersands_survive_the_webui_table(self):
        result = dict(
            state="matched",
            source="R&D",
            page=1,
            lines=[dict(text="3&4"), dict(text="A|B <b> [x](url)")],
            rows=[dict(a=0, b=1)],
        )
        answer = report.answer(result)
        self.assertIn("**R&D**", answer)
        self.assertIn(r"| 3&4 | A\|B &lt;b&gt; \[x\](url) |", answer)
        self.assertNotIn("&amp;", answer)
        self.assertNotIn("<b>", answer)
        self.assertEqual(report.escape("&#60;"), "&amp;#60;")

    def test_an_uncaptioned_last_picture_cannot_borrow_the_previous_name(self):
        objects = [dict(box=[80, y, 220, y + 80]) for y in range(10, 800, 160)]
        lines = [
            dict(box=[90, y + 89, 210, y + 109], text=str(i))
            for i, y in enumerate(range(10, 640, 160))
        ]
        attached, _ = anchors.bind_cards(objects, lines)
        for i in range(4):
            self.assertEqual([j for j, _ in attached[i]], [i])
        self.assertFalse(attached.get(4))

    def test_a_picture_with_multiple_detected_parts_still_has_one_caption(self):
        self.layers[2, 10:48, 62:133] = 255
        self.layers[2, 10:48, 158:232] = 255
        rows = labels.native_lines(
            [
                dict(kind="native", text="Front", box=[60, 55, 155, 75]),
                dict(kind="native", text="Desk", box=[164, 55, 248, 75]),
            ]
        )
        lines, groups = self.review(rows, ["Front Desk"])
        self.assertEqual(groups[0], ["Front Desk"])
        self.assertEqual([line["text"] for line in lines], ["Front Desk"])

    def test_margin_name_needs_a_consistent_reading_of_its_own(self):
        from webui_match.reader import second_read

        row = dict(kind="visual", text="", box=[45, 345, 146, 360])
        for word, seen in (("lot4", "Lot 4"), ("lot5", "")):
            with patch.object(second_read, "read", return_value=[(word, None)] * 6):
                lines, _ = self.review([row], ["Lot 4"])
            self.assertEqual(lines[0]["text"], seen)

    def test_one_shared_caption_is_not_a_repeating_pattern(self):
        objects = [dict(box=[80, 10, 220, 90]), dict(box=[80, 170, 220, 250])]
        line = dict(box=[90, 102, 210, 122], text="Left bank")
        attached, _ = anchors.bind_cards(objects, [line])
        self.assertEqual(set(attached), {0, 1})
