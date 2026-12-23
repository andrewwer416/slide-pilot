"""Regression checks for edge recovery with no assistance from the wire mask."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from PIL import Image

if find_spec("cv2"):
    import cv2
    import numpy as np

    from webui_match.reader import (
        band_routes,
        block_arrows,
        fine_lines,
        flow,
        linear_strokes,
        picture_strokes,
        proof,
        report,
        section,
        terminal_surfaces,
    )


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

    def test_photos_on_lines_need_evidence_and_an_explicit_role(self):
        rgb = np.full((1110, 1230, 3), 247, np.uint8)
        rng = np.random.default_rng(83)
        names = []

        def picture(x, y, w, h):
            rgb[y : y + h, x : x + w] = rng.integers(30, 190, (h, w, 3), np.uint8)

        for i in range(6):
            y = 97 + i * 177
            cv2.line(rgb, (190, y), (1000, y), (136, 48, 80), 3)
            for x in (40, 1000):
                picture(x, y - 54, 150, 108)
                names.append(
                    dict(
                        text=f"Photo {len(names)}",
                        box=[x + 40, y + 60, x + 110, y + 80],
                    )
                )
            if i == 3:
                # Off-center inset across an otherwise continuous stroke.
                picture(515, y - 13, 90, 54)
            if i == 4:
                # A small intermediate object, attached at both ports.
                picture(490, y - 27, 90, 54)
            if i == 5:
                rgb[y - 6 : y + 6, 401:417] = 247

        def read(question, labels):
            return picture_strokes.resolve(None, rgb, labels, [], question)

        prompt = "List direct links. The small pictures on lines are annotations."
        plain = read("List direct links.", names)
        self.assertEqual(
            plain["pairs"], [(f"Photo {i}", f"Photo {i + 1}") for i in (0, 2, 4)]
        )
        checked = read(prompt, names)
        self.assertEqual(checked["pairs"], [*plain["pairs"], ("Photo 6", "Photo 7")])
        veto = read("Do not assume the small pictures on lines are annotations.", names)
        self.assertEqual(veto["pairs"], plain["pairs"])
        labeled = read(prompt, [*names, dict(text="Extra", box=[535, 675, 585, 695])])
        self.assertEqual(labeled["pairs"], plain["pairs"])
        self.assertTrue(
            any(
                z["kind"] == "inferred"
                for z in proof.display(checked["rows"][-1])["parts"]
            )
        )
        anonymous = read(prompt, [])
        self.assertFalse(anonymous["pairs"])
        self.assertIn(
            "†",
            report.answer(dict(anonymous, source="Photos", page=1, size=[1230, 1110])),
        )

    def test_filled_arrows_between_hollow_and_illustrated_sites(self):
        rgb = np.full((392, 1240, 3), 250, np.uint8)
        ink = (30, 126, 92)
        labels = ["Orchid", "Basin", "Quartz", "Willow", "Amber"]
        names = []
        for j, label in enumerate(labels):
            x = 114 + j * 250
            if j % 2:
                cv2.circle(rgb, (x, 170), 49, (31, 104, 170), -1)
                y = 242
            else:
                cv2.rectangle(rgb, (x - 55, 126), (x + 55, 214), (16, 33, 51), 3)
                y = 170
            names.append(
                dict(box=[x - 38, y - 9, x + 38, y + 9], text=label, kind="visual")
            )
            if j == 4:
                continue
            points = np.int32(
                [
                    [x + 76, 159],
                    [x + 152, 159],
                    [x + 152, 148],
                    [x + 174, 170],
                    [x + 152, 192],
                    [x + 152, 181],
                    [x + 76, 181],
                ]
            )
            # One sheared arrow and one genuinely interrupted shaft.
            if j == 0:
                points[:, 0] += np.rint((points[:, 1] - 170) * 0.39).astype(int)
            cv2.fillPoly(rgb, [points], ink)
            if j == 1:
                rgb[150:190, x + 97 : x + 107] = 250
        # A triangle and a bar are not arrows.
        cv2.fillPoly(rgb, [np.int32([[214, 310], [214, 358], [320, 334]])], ink)
        cv2.rectangle(rgb, (579, 326), (750, 346), ink, -1)
        plan = block_arrows._mixed(rgb, names, labels, 18)
        self.assertIsNotNone(plan)
        self.assertEqual(
            {frozenset(pair) for pair in plan["pairs"]},
            {frozenset((labels[i], labels[i + 1])) for i in (0, 2, 3)},
        )
        rgb[139:200, 760:805] = 250
        self.assertIsNone(block_arrows._mixed(rgb, names, labels, 18))

    def test_measured_icon_footprints_need_repeated_individual_captions(self):
        lines = []
        for x in (115, 325, 595):
            lines.append(dict(box=[x - 29, 30, x + 29, 48], role="item"))
            cv2.circle(self.rgb, (x, 92), 35, (70, 103, 164), -1)
        self.assertFalse(list(terminal_surfaces.pictures(self.rgb, lines[:2])))
        icons = list(terminal_surfaces.pictures(self.rgb, lines))
        self.assertEqual(len(icons), 3)
        for x, y, dy, wanted in (
            (115, 132, 1, 0),
            (115, 149, 1, None),
            (115, 132, -1, None),
            (140, 132, 1, None),
        ):
            tip = dict(xy=(x, y), axis=(0, dy))
            terminal_surfaces.attach(tip, icons, [])
            self.assertEqual(tip.get("terminal_surface", (None,))[0], wanted)

        row = dict(
            a=0,
            b=None,
            reason="unconnected",
            rejection="visible break",
            gap=[[115, 81], [115, 112]],
        )
        self.assertEqual(
            terminal_surfaces.interior_breaks(self.rgb, lines, [row]), {0: icons[0][2]}
        )
        for other in (
            dict(row, gap=[[115, 112], [115, 128]]),
            dict(row, gap=[[115, 136], [115, 158]]),
            dict(row, open_trace=True),
            dict(row, reason="conflict"),
        ):
            self.assertFalse(
                terminal_surfaces.interior_breaks(self.rgb, lines, [other])
            )

    def test_a_label_on_both_arms_does_not_join_the_arrowheads(self):
        rgb = np.full((424, 720, 3), 255, np.uint8)
        boxes = [[52, 164, 198, 260], [487, 57, 636, 153], [487, 273, 636, 369]]
        ink = (38, 38, 38)
        for box in boxes:
            cv2.rectangle(rgb, box[:2], box[2:], (42, 170, 132), -1)
        cv2.line(rgb, (198, 212), (355, 212), ink, 2)
        cv2.line(rgb, (355, 105), (355, 321), ink, 2)
        for y, mid, note in ((105, 156, "Y"), (321, 258, "N")):
            cv2.line(rgb, (355, y), (485, y), ink, 2)
            cv2.fillPoly(rgb, [np.int32([[486, y], [472, y - 7], [472, y + 7]])], ink)
            rgb[mid - 12 : mid + 12, 346:365] = 255
            cv2.putText(
                rgb, note, (349, mid + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, 2
            )
        links = flow.annotated(rgb, boxes)
        self.assertEqual(set(links), {(0, 1), (0, 2)})
        self.assertTrue(all(len(row["bridges"]) == 1 for row in links.values()))
        rgb[242:275, 340:375] = 255
        self.assertFalse(flow.annotated(rgb, boxes))

    def test_parallel_strokes_do_not_make_a_shallow_bridge(self):
        a, first, second, end = [84, 72], [214, 72], [214, 195], [621, 195]
        old = dict(
            a=0,
            b=1,
            stage="bend",
            support=["bend"],
            ends=[a, [621, 321]],
            path=[[a, first, second, [418, 202], [418, 321], [621, 321]]],
        )
        full = dict(a=0, b=2, ends=[a, end], path=[[a, first, second, end]])
        self.assertTrue(band_routes.refines(old, full))
        self.assertFalse(band_routes.refines(dict(old, joints=[second]), full))
        self.assertFalse(
            band_routes.refines(dict(old, support=["strong", "bend"]), full)
        )
        self.assertFalse(
            band_routes.refines(old, dict(full, path=[[a, [172, 72], [172, 195], end]]))
        )

    def test_the_gap_between_parallel_strokes_is_not_a_third_line(self):
        for bg, ink in ((246, 80), (20, 188)):
            rgb = np.full_like(self.rgb, bg)
            rgb[92, 60:525] = ink
            rgb[100, 215:674] = ink
            for vertical in (True, False):
                page = rgb.transpose(1, 0, 2) if vertical else rgb
                runs = list(band_routes._runs(page, [], vertical))
                self.assertEqual(sorted(runs), [(92, 60, 524), (100, 215, 673)])

    def test_masked_elbow_still_needs_two_corners_and_independent_edges(self):
        field = [10, 277, 710, 341]
        name = dict(box=[512, 298, 602, 319], strip=field, approaches=[(557, 277)])
        self.rgb[277:341, 10:710] = np.linspace([94, 185, 217], [227, 173, 89], 700)
        color = (175, 164, 171)
        path = [(107, 66), (107, 164), (557, 164), (557, 276)]
        for p, q in zip(path, path[1:]):
            cv2.line(self.rgb, p, q, color)
        # One unrelated through-stroke. Neither end belongs to this route.
        cv2.line(self.rgb, (316, 66), (316, 244), color)

        def results():
            return list(
                band_routes.proposals(self.rgb, [name], self.layers[0], self.layers[1])
            )

        self.assertEqual(results(), [])
        self.layers[0] = cv2.Canny(self.rgb, 15, 35)
        [route] = results()
        self.assertTrue(route["band_elbow"])
        self.assertTrue(np.allclose(route["edges"][0], path, atol=3))
        self.layers[1, 164, 316] = 220
        self.assertEqual(results(), [])
        self.layers[1] = 0
        name["approaches"] = [(523, 277)]
        self.assertEqual(results(), [])
        name["approaches"] = [(557, 277)]
        # Leave the edge guide intact to ensure it cannot fill a missing shaft.
        self.rgb[161:168, 362:388] = 246
        self.assertEqual(results(), [])

    def test_only_a_true_continuation_can_replace_a_short_route(self):
        field = [10, 277, 710, 341]
        source, corner, right, dest = [107, 66], [107, 164], [557, 164], [557, 275]
        lines = [{}, dict(strip=field), dict(strip=field), {}]
        old = dict(
            a=0, b=1, stage="ridges", ends=[source, corner], path=[[source, corner]]
        )
        full = dict(a=0, b=2, path=[[source, corner, right, dest]])
        self.assertTrue(band_routes.short_of_band(old, lines))
        self.assertTrue(band_routes.extends(old, full, lines))
        self.assertFalse(band_routes.extends(old, dict(full, a=3), lines))
        other = dict(full, path=[[source, [107, 208], [557, 208], dest]])
        self.assertFalse(band_routes.extends(old, other, lines))
        self.assertFalse(
            band_routes.short_of_band(dict(old, ends=[source, dest]), lines)
        )
        self.assertFalse(band_routes.short_of_band(dict(old, stage="native"), lines))

    def test_a_band_needs_both_layout_and_inventory_to_correct_a_role(self):
        field = [5, 260, 710, 339]
        lines = [
            dict(role="item", box=[x, 40, x + 70, 60], votes=[[0, 0]])
            for x in (60, 210, 360, 510)
        ]
        lines += [
            dict(
                role="item" if x == 210 else "dest",
                box=[x, 280, x + 70, 300],
                votes=[[0, 1]],
                strip=field,
                approaches=[[x + 30, 260]],
            )
            for x in (60, 210, 360, 510)
        ]
        self.assertEqual(
            [r["role"] for r in band_routes.groups(lines)], ["item"] * 4 + ["dest"] * 4
        )
        for votes in ([], [[0, 0]], [[0, 1], [1, 0]]):
            lines[5]["votes"] = votes
            self.assertEqual(band_routes.groups(lines)[5]["role"], "item")

    def test_broad_gradient_requires_a_consistent_row_and_both_banks(self):
        lines = [
            dict(
                gradient=True,
                role="item" if x == 210 else "dest",
                box=[x, 185, x + 70, 205],
                votes=[[0, 1]],
            )
            for x in (60, 210, 360, 510)
        ]
        lines.extend(
            dict(role="item", box=[x, y, x + 70, y + 20], votes=[[0, 0]])
            for x, y in [(90, 25), (240, 25), (390, 25), (120, 350), (450, 350)]
        )
        self.assertEqual(band_routes.groups(lines)[1]["role"], "dest")
        off = [dict(r) for r in lines]
        off[2]["box"] = [360, 218, 430, 238]
        self.assertIs(band_routes.groups(off), off)
        for row in lines[-2:]:
            row["box"] = [110, 10, 180, 30]
        self.assertIs(band_routes.groups(lines), lines)

    def test_color_band_can_fade_inside_the_outer_caption(self):
        rgb = self.rgb.copy()
        field = [55, 220, 556, 289]
        labels = [
            dict(box=[x - 32, 245, x + 32, 265], role="dest")
            for x in [120, 245, 410, 570]
        ]
        self.assertFalse(list(band_routes._outer_names(rgb, labels, field, [0, 1, 2])))
        cv2.line(rgb, (570, 290), (570, 321), (97, 43, 52), 1, cv2.LINE_AA)
        found = list(band_routes._outer_names(rgb, labels, field, [0, 1, 2]))
        self.assertEqual([n for n, _ in found], [3])
        labels[-1]["box"] = [538, 330, 602, 350]
        self.assertFalse(list(band_routes._outer_names(rgb, labels, field, [0, 1, 2])))

    def test_a_shared_band_mask_is_not_a_connector_endpoint(self):
        band = [20, 275, 690, 330]
        lines = [dict(role="item", box=[95, 5, 180, 25])]
        lines.extend(
            dict(
                role="dest",
                strip=band,
                box=[x - 30, 292, x + 30, 312],
                approaches=[[x, 275]],
            )
            for x in (110, 350, 560)
        )

        def resolve(points, surface, ink):
            rows = [
                dict(
                    a=0,
                    b=1,
                    ends=[points[0], points[-1]],
                    path=[points],
                    surfaces=[None, surface],
                    reason="matched",
                    stage="ridges" if len(points) > 2 else "direct",
                )
            ]
            band_routes.finish(ink, self.layers[1], lines, rows)
            return rows[0]

        surface = [45, 173, 645, 331]
        partial = [[150, 40], [150, 174], [330, 174]]
        ink = self.rgb
        cv2.polylines(
            ink,
            [np.array(partial + [[560, 174], [560, 273]])],
            False,
            (18, 31, 66),
            1,
            cv2.LINE_AA,
        )
        full = resolve(partial, surface, ink)
        self.assertEqual(full["b"], 3)
        self.assertEqual(full["ends"][-1], [560, 275])
        self.assertTrue(proof.walkable(full))
        # A line arriving from below cannot account for a short elbow above
        # the strip. Preserve the original contact if there is one above too.
        short = [[150, 40], [150, 174], [169, 174]]
        lines[1]["approaches"] = [[110, 330]]
        self.assertEqual(resolve(short, surface, ink)["b"], 3)
        lines[1]["approaches"] = [[110, 275], [110, 330]]
        self.assertEqual(resolve(short, surface, ink)["b"], 1)
        lines[1]["approaches"] = [[110, 275]]
        self.assertEqual(resolve(partial, [287, 172, 350, 249], ink)["b"], 1)
        interrupted = ink.copy()
        interrupted[204:235, 550:570] = 246
        self.assertIsNone(resolve(partial, surface, interrupted)["b"])
        lines[1]["approaches"] = [[110, 330]]
        self.assertIsNone(resolve(short, surface, interrupted)["b"])
        lines[1]["approaches"] = [[110, 275]]
        # An intersection halfway along a through-line cannot supply a corner.
        cross = ink.copy()
        cv2.line(cross, (560, 174), (660, 174), (18, 31, 66), 1, cv2.LINE_AA)
        self.assertIsNone(resolve(partial, surface, cross)["b"])
        cv2.line(ink, (560, 40), (560, 174), (18, 31, 66), 1, cv2.LINE_AA)
        straight = [[560, 40], [560, 232]]
        self.assertEqual(resolve(straight, surface, ink)["b"], 3)
        ink[238:255, 550:570] = 246
        self.assertIsNone(resolve(straight, surface, ink)["b"])

    def test_short_carrier_only_rejects_a_turn_with_a_separate_continuation(self):
        from webui_match.reader import shared_tail

        joint = (420, 283)
        origin, top, end = (95, 185), (420, 182), (420, 412)

        def trace(points):
            return shared_tail.samples(
                dict(path=[points], ends=[points[0], points[-1]]), minimum=174
            )

        arm, peer = trace([origin, joint, end]), trace([top, end])
        ink = (74, 31, 61)
        rgb = np.full((500, 800, 3), 238, np.uint8)
        layers = np.zeros((5, 500, 800), np.uint8)

        def dispute(flag=True):
            return [
                n
                for n, _, _ in shared_tail.contested(
                    rgb, layers, arm, peer, (flag, False)
                )
            ]

        cv2.line(rgb, top, end, ink, 1, cv2.LINE_AA)
        cv2.line(rgb, origin, joint, ink, 1, cv2.LINE_AA)
        self.assertEqual(dispute(), [])
        cv2.line(rgb, (520, 313), (704, 368), ink, 1, cv2.LINE_AA)
        self.assertEqual(dispute(), [0])
        self.assertEqual(dispute(False), [])
        layers[1, 282:286, 419:422] = 215
        self.assertEqual(dispute(), [])
        layers.fill(0)
        cv2.line(rgb, joint, (520, 313), ink, 1, cv2.LINE_AA)
        self.assertEqual(dispute(), [])

    def test_unmarked_fork_cannot_turn_onto_unrelated_continuous_paint(self):
        from webui_match.reader import shared_tail

        def walk(points):
            return shared_tail.samples(
                dict(path=[points], ends=[points[0], points[-1]])
            )

        left, joint, tip, end = (45, 261), (255, 261), (255, 50), (670, 261)
        through = walk([left, end])
        branch = walk([tip, joint, end])

        def disputed(incoming, cross, fork=True):
            cv2.line(self.rgb, tip, joint, incoming, 2)
            cv2.line(self.rgb, left, end, cross, 2)
            return [
                index
                for index, _, _ in shared_tail.contested(
                    self.rgb, self.layers, branch, through, (fork, False)
                )
            ]

        red, green = (187, 122, 151), (121, 191, 151)
        self.assertEqual(disputed(red, green), [0])
        self.assertEqual(disputed(red, green, False), [])
        self.assertEqual(disputed(red, red), [])
        self.assertEqual(disputed((85, 85, 85), (186, 186, 186)), [])
        self.layers[1, joint[1], joint[0]] = 241
        self.assertEqual(disputed(red, green), [])

    def test_shallow_crossing_cannot_borrow_a_tail_across_a_gap(self):
        from webui_match.reader import shared_tail

        rgb = np.full((800, 1300, 3), 238, dtype=np.uint8)
        a, j, b = (1050, 105), (750, 355), (170, 605)
        d = (1160, 178)

        def walk(points):
            return shared_tail.samples(
                dict(path=[points], ends=[points[0], points[-1]])
            )

        arm = walk([a, j, b])
        through = walk([d, b])
        i = shared_tail.split(arm, through, rgb.shape[:2])
        k = shared_tail.split(through, arm, rgb.shape[:2])
        color = (80, 90, 120)
        cv2.line(rgb, d, b, color, 1, cv2.LINE_AA)
        cv2.line(rgb, a, j, color, 1, cv2.LINE_AA)
        # A legitimate shared ending cannot be rejected just for turning.
        self.assertFalse(shared_tail.resumes(rgb, arm, i, through, k))
        cv2.line(rgb, (666, 425), (522, 545), color, 1, cv2.LINE_AA)
        self.assertTrue(shared_tail.resumes(rgb, arm, i, through, k))
        cv2.line(rgb, j, (666, 425), color, 1, cv2.LINE_AA)
        self.assertFalse(shared_tail.resumes(rgb, arm, i, through, k))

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
