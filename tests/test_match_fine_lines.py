"""Regression checks for edge recovery with no assistance from the wire mask."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from PIL import Image

if find_spec("cv2"):
    import cv2
    import numpy as np

    from webui_match.reader import fine_lines, linear_strokes, proof, section


@unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
class FineLineTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((405, 720, 3), 246, dtype=np.uint8)
        self.layers = np.zeros((5, 405, 720), dtype=np.uint8)
        self.lines = [
            dict(kind="native", text="West", role="item", box=[70, 81, 165, 101]),
            dict(kind="native", text="East", role="dest", box=[549, 81, 645, 101]),
        ]
        self.rows = [dict(a=0, b=None, reason="unconnected")]
        self.renders = []

    def render(self, edge):
        self.renders.append(edge)
        h, w = self.rgb.shape[:2]
        return Image.fromarray(self.rgb).resize(
            (edge, round(h * edge / w)), Image.Resampling.BILINEAR
        )

    def recover(self, **opts):
        fine_lines.recover(
            self, self.rgb, self.layers, self.lines, [], self.rows, **opts
        )
        return [(r["a"], r["b"]) for r in self.rows if r["b"] is not None]

    def test_faint_single_pixel_stroke_in_both_polarities(self):
        for paper, ink in ((246, 230), (31, 47)):
            with self.subTest(paper=paper):
                self.rows = [dict(a=0, b=None, reason="unconnected")]
                self.rgb[:] = paper
                self.rgb[91, 176:538] = ink
                self.assertEqual(self.recover(), [(0, 1)])
                self.assertEqual(self.rows[0]["stage"], "fine stroke")
                self.assertTrue(proof.walkable(self.rows[0]))
        self.assertEqual(self.renders, [1440, 1440])

    def test_elbow_and_crossing_are_traced_instead_of_paired_by_order(self):
        self.lines[1]["box"] = [549, 246, 645, 266]
        self.lines.extend(
            [
                dict(
                    kind="native", text="South", role="dest", box=[549, 160, 645, 180]
                ),
                dict(kind="native", text="North", role="item", box=[70, 160, 165, 180]),
            ]
        )
        self.rows.append(dict(a=3, b=None, reason="single"))
        self.rgb[91, 176:347] = 218
        self.rgb[91:257, 346] = 218
        self.rgb[256, 346:538] = 218
        self.rgb[170, 176:538] = 218
        self.assertCountEqual(self.recover(), [(0, 1), (3, 2)])
        self.assertTrue(all(proof.walkable(row) for row in self.rows))
        self.rows = []
        self.assertCountEqual(self.recover(network=True), [(0, 1), (2, 3)])

    def test_plain_fill_gradient_rule_cut_and_unfinished_stroke_are_withheld(self):
        for kind in ("fill", "gradient", "rule", "break", "orphan"):
            with self.subTest(kind=kind):
                self.rgb[:] = 246
                if kind == "fill":
                    self.rgb[91:, 176:538] = 170
                elif kind == "gradient":
                    self.rgb[:, 176:538] = np.linspace(130, 230, 405, dtype=np.uint8)[
                        :, None, None
                    ]
                elif kind == "rule":
                    self.rgb[91, :] = 140
                elif kind == "break":
                    self.rgb[91, 176:538] = 190
                    self.rgb[91, 348:364] = 246
                else:
                    self.rgb[91, 176:478] = 190
                self.assertEqual(self.recover(), [])

    def test_two_corroborating_views_and_unique_owner_required(self):
        self.rgb[91, 176:538] = 210
        with patch.object(
            fine_lines,
            "ridges",
            side_effect=lambda a, _: np.zeros(a.shape[:2], np.uint8),
        ):
            self.assertEqual(self.recover(), [])
        self.assertEqual(self.recover(prior=[dict(a=0, alternatives=[dict(b=2)])]), [])
        self.lines.append(
            dict(kind="native", text="Maybe", role="dest", box=[549, 90, 645, 110])
        )
        self.assertEqual(self.recover(), [])

    def test_weak_edge_requires_consistent_contrast_and_no_blank_run(self):
        span = ([176, 91], [537, 91])
        self.rgb[91, 176:538] = 239
        self.rgb[91, 180:534:5] = 244
        self.assertTrue(linear_strokes.faint_band(self.rgb, span))
        self.assertEqual(self.recover(), [(0, 1)])
        self.rgb[91, 251:263] = 246
        self.rows = [dict(a=0, b=None, reason="unconnected")]
        self.assertFalse(linear_strokes.faint_band(self.rgb, span))
        self.assertEqual(self.recover(), [])
        self.rgb[91, 251:538] = 253
        self.assertFalse(linear_strokes.faint_band(self.rgb, span))

    def test_pale_shadow_with_a_sharp_start_is_not_a_thin_line(self):
        for base, sign in ((45, 1), (210, -1)):
            with self.subTest(base=base):
                self.rgb[:] = base
                for step in range(28):
                    self.rgb[91 + step, 176:538] = base + sign * round(
                        25 * (1 - step / 28)
                    )
                self.assertFalse(
                    linear_strokes.faint_band(self.rgb, ([176, 91], [537, 91]))
                )
                self.assertEqual(self.recover(), [])

    def test_parallel_borders_of_a_faint_elbow_must_have_a_continuous_center(self):
        self.rgb[:] = np.linspace(214, 233, self.rgb.shape[1], dtype=np.uint8)[
            None, :, None
        ]
        bend = np.asarray(
            [[176, 91], [280, 91], [280, 174], [431, 174], [431, 91], [537, 91]],
            np.int32,
        )
        cv2.polylines(self.rgb, [bend], False, (197,) * 3, 3)
        self.assertEqual(self.recover(), [(0, 1)])
        self.rgb[162:185, 351:364] = self.rgb[154, 351:364]
        self.rows = [dict(a=0, b=None, reason="unconnected")]
        self.assertEqual(self.recover(), [])

    def test_shared_native_arrival_needs_a_named_panel(self):
        from webui_match.reader import process

        corner = (354, 294)
        combined = [
            dict(
                edges=[[[106, 107], corner], [[578, 107], corner]],
                ends=[dict(xy=(106, 107)), dict(xy=(578, 107))],
            )
        ]
        self.layers[2, 300:370, 292:415] = 255
        with patch.object(
            process.vectors, "native_paths", return_value=([], [])
        ) as trace:
            self.assertIs(
                process.separate_arrivals(
                    None, 1, self.rgb, self.layers, self.lines, combined
                ),
                combined,
            )
            trace.assert_not_called()
            self.lines.append(dict(box=[310, 322, 398, 339], text="South", role="dest"))
            process.separate_arrivals(
                None, 1, self.rgb, self.layers, self.lines, combined
            )
            trace.assert_called_once()
            stop = trace.call_args.args[-1]
            self.assertTrue(stop(corner))
            self.assertFalse(stop((350, 223)))

    def test_no_retry_for_complete_disputed_or_known_open_routes(self):
        self.rgb[91, 176:538] = 210
        for entry in (
            dict(a=0, b=1, reason="matched"),
            dict(a=0, b=None, reason="ambiguous"),
            dict(a=0, b=None, reason="single", rejection="contradictory evidence"),
            dict(a=0, b=None, reason="unconnected", gap=True),
            dict(a=0, b=None, reason="unconnected", open_trace=True),
        ):
            self.rows = [entry.copy()]
            self.recover()
            self.assertEqual(self.rows, [entry])
        self.assertEqual(self.renders, [])

    def test_blank_interval_on_an_existing_trace_and_intentional_dashes(self):
        self.rgb[91, 176:538] = 192
        row = dict(a=0, b=1, ends=[[176, 91], [537, 91]], path=[[[176, 91], [537, 91]]])
        self.assertIsNone(section.rejection(self.rgb, row))
        self.rgb[91, 317:334] = 246
        self.assertIn("break", section.rejection(self.rgb, row))
        self.assertIsNone(section.rejection(self.rgb, dict(row, intermittent=True)))

    def test_two_unmarked_turns_on_a_shared_stroke_are_ambiguous(self):
        points = [[176, 91], [316, 91], [316, 256], [537, 256]]
        cv2.polylines(self.rgb, [np.array(points, np.int32)], False, (180,) * 3)
        row = dict(
            a=0, b=1, ends=[points[0], points[-1]], path=[points], support=["bend"]
        )
        self.assertIsNone(section.rejection(self.rgb, row))
        self.rgb[10:350, 316] = 180
        self.assertIn("shared", section.rejection(self.rgb, row))
        self.assertIsNone(section.rejection(self.rgb, dict(row, junction=True)))

    def test_straight_vote_cannot_invent_a_link_across_an_overlapping_pair(self):
        self.rgb[91, 176:538] = 218
        self.rgb[91:259, 263] = 218
        self.rgb[28:91, 470] = 218
        self.assertEqual(self.recover(), [])

    def test_oblique_crossing_requires_independent_support_at_that_spot(self):
        ridge = self.layers[0]
        ends = [[126, 198], [591, 198]]
        cross = [[299, 98], [323, 298]]
        cv2.line(ridge, *ends, 80, 2)
        cv2.line(ridge, *cross, 90, 3)
        branch = linear_strokes.side_branch
        self.assertTrue(branch(ridge, ends))
        self.assertTrue(branch(ridge, ends, [[[452, 92], [466, 312]]]))
        self.assertTrue(branch(ridge, ends, [[[311, 198], [323, 298]]]))
        self.assertFalse(branch(ridge, ends, [cross]))
        self.assertFalse(branch(ridge, ends[::-1], [cross[::-1]]))
        self.layers[1, 198, 311] = 200
        self.assertTrue(branch(ridge, ends, [cross], self.layers[1]))

    def test_edge_inside_two_overlapping_surfaces_is_not_a_connection(self):
        from webui_match.reader.frames import frame

        a, b = [252, 121], [405, 121]
        path = dict(
            ends=[dict(xy=a, axis=(1, 0)), dict(xy=b, axis=(-1, 0))],
            length=153,
            edges=[[a, b]],
            dots=[],
            blocked=False,
        )
        for objects, expected in (
            ([frame(35, 46, 420, 120), frame(212, 52, 688, 121)], 0),
            ([frame(35, 46, 248, 120), frame(409, 52, 688, 121)], 1),
        ):
            with patch.object(fine_lines, "contact", side_effect=[(0, 0), (1, 1)]):
                rows = list(fine_lines.anchored([path], self.lines, objects, False))
                self.assertEqual(len(rows), expected)

    def test_parallel_rule_must_enter_the_panel_before_it_can_own_an_end(self):
        from webui_match.reader import anchors
        from webui_match.reader.frames import frame

        objects = [frame(497, 72, 678, 127)]
        bound = anchors.bind_cards(objects, self.lines)
        for y, expected in [(70, None), (73, None), (90, (1, 0))]:
            tip = dict(xy=(492, y), axis=(-1.0, 0.0), tip=0)
            anchors.projections([dict(ends=[tip])], objects)
            self.assertEqual(
                fine_lines.contact(tip, objects, self.lines, bound), expected
            )

    def test_ruling_can_stop_inside_the_outer_page_margin(self):
        ends = [[175, 90], [537, 90]]
        row = dict(
            a=0,
            b=1,
            ends=ends,
            path=[ends],
            surfaces=[[64, 68, 170, 117], [543, 68, 649, 117]],
        )
        self.rgb[90, 14:173] = 188
        self.assertFalse(fine_lines.beyond(self.rgb, row, self.lines))
        self.rgb[90, 650:676] = 188
        self.assertTrue(fine_lines.beyond(self.rgb, row, self.lines))

    def test_collinear_segments_with_separate_ends_remain_independent(self):
        ridge = np.zeros_like(self.rgb[:, :, 0])
        ridge[191, 30:291] = 50
        ridge[191, 395:681] = 50
        segments = list(
            fine_lines.linear_strokes.extract(
                ridge, ridge, np.zeros_like(ridge, dtype=bool)
            )
        )
        self.assertEqual(len(segments), 2)
        for segment in segments:
            x = [end["xy"][0] for end in segment["ends"]]
            self.assertTrue(max(x) < 300 or min(x) > 390)

    def test_compressed_borders_shadows_and_short_breaks_do_not_pass_for_strokes(self):
        for kind in ("shadow", "border", "offset", "break", "elbow"):
            with self.subTest(kind=kind):
                self.rgb[:] = [221, 237, 214]
                ink = (58, 86, 115)
                self.rows = [dict(a=0, b=None, reason="unconnected")]
                if kind == "border":
                    cv2.rectangle(self.rgb, (176, 91), (537, 146), ink, 1)
                elif kind == "shadow":
                    for i in range(28):
                        self.rgb[91 + i, 176:538] = np.asarray(ink) * (
                            1 - i / 28
                        ) + self.rgb[91 + i, 176:538] * (i / 28)
                elif kind == "offset":
                    self.rgb[91, 176:381] = ink
                    self.rgb[103, 336:538] = ink
                elif kind == "break":
                    self.rgb[91, 176:352] = ink
                    self.rgb[91, 361:538] = ink
                else:
                    pts = np.array(
                        [
                            [176, 91],
                            [269, 91],
                            [269, 152],
                            [415, 152],
                            [415, 91],
                            [537, 91],
                        ],
                        np.int32,
                    )
                    cv2.polylines(self.rgb, [pts], False, ink, 1)
                _, encoded = cv2.imencode(
                    ".jpg", self.rgb, [cv2.IMWRITE_JPEG_QUALITY, 76]
                )
                self.rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                self.assertEqual(self.recover(), [(0, 1)] if kind == "elbow" else [])

    def test_a_branch_can_switch_at_an_unmarked_crossing_only_with_both_witnesses(self):
        a, b, c, d = [176, 91], [537, 91], [537, 291], [176, 291]
        fork = dict(
            a=0,
            b=1,
            ends=[a, b],
            path=[[a, [357, 191], b]],
            reason="matched",
            unmarked_fork=True,
        )
        self.lines.extend(
            [
                dict(
                    kind="native", text="Coast", role="dest", box=[549, 281, 645, 301]
                ),
                dict(kind="native", text="Lake", role="item", box=[70, 281, 165, 301]),
            ]
        )
        self.rows = [fork]
        cv2.line(self.rgb, a, c, (210,) * 3)
        self.assertEqual(self.recover(), [(0, 1)])
        cv2.line(self.rgb, d, b, (210,) * 3)
        self.layers[1, 188:195, 354:361] = 210
        self.assertEqual(self.recover(), [(0, 1)])
        self.layers[:] = 0
        self.assertEqual(self.recover(), [(0, 2)])
        self.assertTrue(proof.walkable(self.rows[0]))
