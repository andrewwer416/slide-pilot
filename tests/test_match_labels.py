"""An inventory observation must not destroy stronger local text evidence."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("cv2"):
    import numpy as np

    from webui_match.reader import (
        anchors,
        inventory,
        label_review,
        labels,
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
