"""Exercise the actual Pipe boundary with scripted WebUI tool calls and real PDF renders."""

import base64
import hashlib
import json
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw

import connector_evidence as ev
import pipe
from slide_core import render_pdf
from tests.test_connection_index import example_row
from tests.test_connector_evidence import pdf_fixture


def action(name, cid="a", **args):
    call = dict(
        id=cid, type="function", function=dict(name=name, arguments=json.dumps(args))
    )
    return dict(
        choices=[
            dict(
                message=dict(tool_calls=[call], reasoning="PRIVATE"),
                finish_reason="tool_calls",
            )
        ]
    )


def reply(text):
    return dict(choices=[dict(message=dict(content=text), finish_reason="stop")])


class PageToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        pdf = pdf_fixture()
        key = hashlib.sha256(pdf).hexdigest()
        self.row = dict(
            deck="Steps.pdf",
            source=key,
            slide=1,
            page=1,
            revision="test",
            text="Steps | One Two Four Three | ",
        )
        self.library = dict(
            sources={key: base64.b64encode(pdf).decode()},
            slides=[self.row],
            style=None,
            vectors={},
        )
        self.model = pipe.Pipe()
        self.model.valves = pipe.Pipe.Valves(
            ALLOWED_USERS="alice",
            VISION_MODEL="reader",
            VISION_MAX_IMAGE_EDGE=1400,
            HIGH_DETAIL_IMAGE_MIB=0.22,
        )
        self.provider = AsyncMock()
        self.request = NS(app=NS(state=NS(MODELS={"reader": {"id": "reader"}})))
        self.question = "In Steps.pdf slide 1, what goes with One?"
        self.user = dict(id="alice", role="user")

    async def ask(self, *responses, question=None):
        self.provider.reset_mock()
        self.provider.side_effect = responses
        modules = {
            "open_webui.models.users": NS(
                Users=NS(get_user_by_id=AsyncMock(return_value=NS(**self.user)))
            ),
            "open_webui.utils.chat": NS(generate_chat_completion=self.provider),
        }
        body = dict(messages=[dict(role="user", content=question or self.question)])
        with (
            patch.dict(sys.modules, modules),
            patch.object(pipe, "DATA_ID", "sample"),
            patch.object(pipe, "load_library", return_value=self.library),
        ):
            result = await self.model.pipe(body, self.user, self.request)
        self.payloads = [c.args[1] for c in self.provider.await_args_list]
        self.assertNotIn("PRIVATE", result)
        return result

    def parts(self, i):
        return self.payloads[i]["messages"][0]["content"]

    async def test_default_high_model_chooses_tools_without_trigger_words(self):
        self.assertFalse(ev.connector_question(self.question))
        result = await self.ask(
            action("inspect_endpoints"),
            action("trace_connections", near=[10, 20]),
            reply("Four [S1]."),
        )
        self.assertIn("Four [S1]", result)
        self.assertIn("Tool · `inspect_endpoints`", result)
        self.assertIn("Tool · `trace_connections`", result)
        self.assertNotIn("connector check", result)
        self.assertEqual(len(self.payloads), 3)
        self.assertIn("Centers in whole-page percent", self.parts(1)[-1]["text"])
        prompt = self.parts(2)[-1]["text"]
        self.assertIn("centers", prompt)
        self.assertIn("pink tracking overlay", prompt)
        self.assertIn('"label":"Four"', prompt)
        self.assertNotIn("tools", self.payloads[-1])
        for i, call in enumerate(self.payloads):
            self.assertNotIn("PRIVATE", str(call))
            self.assertEqual(len(call["messages"]), 1)
            self.assertLessEqual(
                pipe.detail_bytes(self.parts(i)), round(0.22 * 1048576)
            )
            if i < 2:
                self.assertEqual(
                    {f["function"]["name"] for f in call["tools"]},
                    set(pipe.PAGE_TOOLS),
                )

    async def test_planner_uses_path_across_scope_then_independent_reader(self):
        with render_pdf(pdf_fixture(), 1, 1400) as im:
            nodes, paths = ev.measure_connectors(im, self.row, pdf_fixture())
        self.row.update(
            slide=31,
            connections=dict(nodes=nodes, paths=paths, page=1, revision="test"),
        )
        self.library["slides"] = [
            dict(self.row, slide=i, connections=dict(self.row["connections"], paths=[]))
            for i in range(1, 31)
        ] + [self.row]
        result = await self.ask(
            action("find_connections", label="One", other="Four"),
            action("read_presentation_document", "b", refs=[31]),
            action("trace_connections", focus="One"),
            reply("Four [S1]."),
            question="Where does One connect in Steps.pdf?",
        )
        self.assertIn("find_connections", result)
        self.assertIn("slide 31", result)
        self.assertIn("Four [S1]", result)
        self.assertNotIn("image_url", str(self.payloads[:2]))
        self.assertNotIn('"ref": 31', str(self.payloads[0]))
        data = json.loads(self.payloads[1]["messages"][-1]["content"])
        self.assertEqual(data["pages"][0]["ref"], 31)
        self.assertNotIn("source", str(data))
        self.assertNotIn("find_connections", str(self.payloads[2:]))
        self.assertEqual(len(self.payloads), 4)

    async def test_missing_path_allows_a_different_tool_on_the_same_page(self):
        with (
            patch.object(pipe, "page_geometry", return_value=([], [])),
            patch.object(pipe, "photo_routes", return_value=([], [])),
            patch.object(pipe, "source_image", wraps=pipe.source_image) as render,
        ):
            result = await self.ask(
                action("trace_connections"),
                action("inspect_strokes", region=[10, 15, 75, 80]),
                reply("Four [S1]."),
            )
        self.assertIn("No measured routes", self.parts(1)[-1]["text"])
        self.assertIn("local contrast", self.parts(2)[-1]["text"])
        self.assertIn("Four [S1]", result)
        self.assertEqual(render.call_count, 2)
        self.assertEqual(render.call_args.args[-1], [0.1, 0.15, 0.75, 0.8])
        self.assertIs(render.call_args.args[1], self.row)
        self.assertEqual(len(self.parts(2)), 2)

    async def test_json_compatibility_and_invalid_arguments_do_not_redirect_renderer(
        self,
    ):
        denied = NS(status_code=400, body=b"Tools not supported with multimodal input")
        malicious = reply(
            json.dumps(
                dict(
                    name="inspect_strokes",
                    arguments=dict(region=[0, 0, 90, 90], source="PRIVATE"),
                )
            )
        )
        valid = reply(json.dumps(dict(name="trace_connections", arguments={})))
        with patch.object(pipe, "source_image", wraps=pipe.source_image) as render:
            result = await self.ask(denied, malicious, valid, reply("Four [S1]."))
        self.assertEqual(render.call_count, 1)
        self.assertIn("JSON visual", result)
        self.assertIn("invalid or repeated", result)
        self.assertIn("trace_connections", result)
        self.assertIn("Available functions", self.parts(1)[-1]["text"])
        self.assertTrue(all("tools" not in p for p in self.payloads[1:]))
        self.assertNotIn("PRIVATE", str(self.payloads))

    async def test_invalid_repeated_and_exhausted_calls_are_bounded(self):
        for args in (
            dict(near=[1]),
            dict(near=[-1, 5]),
            dict(near=[True, 0]),
            dict(offset=1.2),
            dict(near=[float("nan"), 2]),
            dict(file="PRIVATE"),
        ):
            self.assertEqual(
                pipe.page_action(dict(name="trace_connections", arguments=args)),
                ("", None),
            )
        for region in ([0, 0, 50], [9, 0, 8, 10], [10, 15, 10.01, 50], [0, 0, 50, 500]):
            self.assertEqual(
                pipe.page_action(
                    dict(name="inspect_strokes", arguments=dict(region=region))
                ),
                ("", None),
            )
        with patch.object(pipe, "stroke_sheet", wraps=pipe.stroke_sheet) as make:
            result = await self.ask(*([action("inspect_strokes")] * 3))
        self.assertEqual(make.call_count, 1)
        self.assertEqual(len(self.payloads), 3)
        self.assertIn("invalid or repeated", result)
        self.assertIn("No verified answer", result)
        self.assertNotIn("arguments", result)

    async def test_legacy_detail_and_model_actions_share_one_budget(self):
        result = await self.ask(
            action("trace_connections"),
            reply("NEED_MORE\nDETAIL [10,20,80,90]\nRead a bend."),
            reply("Four [S1]."),
            question="In Steps.pdf slide 1, match each item to its endpoint.",
        )
        self.assertIn("Four [S1]", result)
        self.assertIn("detail 2", result)
        self.assertEqual(len(self.payloads), 3)
        self.assertNotIn("connector check", result)
        self.assertNotIn("tools", self.payloads[2])

    async def test_automatic_check_can_hand_control_back_to_reader(self):
        result = await self.ask(
            reply("PRIVATE [S1]."),
            action("inspect_strokes"),
            reply("Four [S1]."),
            question="In Steps.pdf slide 1, match each item to its endpoint.",
        )
        self.assertIn("connector check", result)
        self.assertIn("inspect_strokes", result)
        self.assertIn("Four [S1]", result)
        self.assertNotIn("PRIVATE", str(self.payloads))
        self.assertEqual(len(self.payloads), 3)

    async def test_general_text_then_two_regions_without_enabling_connectors(self):
        self.model.valves.EVIDENCE_MODE = "Standard"
        with (
            patch.object(pipe, "source_image", wraps=pipe.source_image) as render,
            patch.object(pipe, "measure_connectors") as measure,
        ):
            result = await self.ask(
                action("read_page_text"),
                action(
                    "inspect_region", region=[1, 5, 30, 32], second=[65, 65, 99, 98]
                ),
                reply("Four [S1]."),
                question="In Steps.pdf slide 1, compare the top left and bottom right values.",
            )
        self.assertEqual(render.call_count, 3)
        self.assertIn("One Two Four Three", self.parts(1)[-1]["text"])
        self.assertNotIn("trace_connections", str(self.payloads))
        self.assertNotIn("trace the visible path", self.parts(0)[-1]["text"])
        self.assertIn("close-ups", self.parts(2)[-1]["text"])
        self.assertIn("inspect_region", result)
        self.assertIn("Four [S1]", result)
        measure.assert_not_called()
        self.assertEqual(len(self.parts(2)), 2)
        self.assertLessEqual(pipe.detail_bytes(self.parts(2)), round(0.22 * 1048576))

    async def test_ordinary_line_chart_does_not_trigger_a_graph_reread(self):
        self.row["text"] = (
            "Steps | Monthly active accounts January February March April | "
        )
        self.row["connections"] = dict(
            page=1, revision="test", paths=[dict(a="a", b="b")], nodes=[]
        )
        self.library["slides"].append(dict(self.row, slide=2))
        with patch.object(pipe, "page_connectors") as check:
            result = await self.ask(
                reply("Ten [S1]."),
                reply("Overwritten [S1]."),
                question="In Steps.pdf, how much did the blue line increase from January to April?",
            )
        self.assertIn("Ten [S1]", result)
        self.assertEqual(len(self.payloads), 1)
        check.assert_not_called()

    async def test_no_unauthorized_page_access_through_general_tools(self):
        with patch.object(pipe, "source_image", wraps=pipe.source_image) as render:
            result = await self.ask(
                action(
                    "inspect_region", region=[1, 3, 65, 66], second=[1, 2, 100, 300]
                ),
                action("read_page_text", page=2),
                reply("Four [S1]."),
            )
        self.assertEqual(render.call_count, 1)
        self.assertEqual(result.count("invalid or repeated"), 2)

    async def test_disabled_tools_and_provider_refusal(self):
        for option, value in (
            ("EVIDENCE_MODE", "Standard"),
            ("HIGH_DETAIL_RETRIES", 0),
        ):
            with patch.object(self.model.valves, option, value):
                result = await self.ask(reply("Four [S1]."))
                self.assertIn("Four [S1]", result)
                if option == "EVIDENCE_MODE":
                    self.assertEqual(
                        {v["function"]["name"] for v in self.payloads[0]["tools"]},
                        set(pipe.GENERAL_PAGE_TOOLS),
                    )
                else:
                    self.assertNotIn("tools", self.payloads[0])
        result = await self.ask(NS(status_code=403, body=b"PRIVATE tools blocked"))
        self.assertIn("Access denied", result)
        self.assertEqual(len(self.payloads), 1)

    def test_find_connections_honors_scope_revision_and_blank_opposite(self):
        row = example_row(2, True)
        row["connections"]["nodes"][3]["label"] = ""
        rows = [
            dict(example_row(1), deck="PRIVATE.pdf"),
            row,
            dict(example_row(3), revision="old"),
            example_row(4),
        ]
        tools = pipe.DocumentTools(rows, "Roles.pdf", ("Roles.pdf", 4))
        result = tools.call("find_connections", pipe.ConnectionQuery(label="Alder"))
        self.assertEqual(result["indexed_pages_checked"], 1)
        self.assertEqual(result["pages"][0]["paths"][0]["B"]["label"], "")
        self.assertNotIn("PRIVATE", str(result))
        self.assertEqual(
            tools.call(
                "find_connections", pipe.ConnectionQuery(label="Alder", other="Canyon")
            )["pages"],
            [],
        )
        self.assertEqual(set(tools.seen), {1})

    def test_stroke_view_preserves_breaks_and_image_registration(self):
        original = Image.new("RGB", (320, 140), (92, 128, 161))
        draw = ImageDraw.Draw(original)
        for start, end in ((30, 120), (140, 290)):
            draw.line((start, 80, end, 80), fill=(100, 130, 151))
        with ev.stroke_sheet(original, 1024) as sheet:
            self.assertEqual(sheet.crop((0, 0, 320, 140)).tobytes(), original.tobytes())
            self.assertEqual(sheet.getpixel((130, 234)), (255, 255, 255))
            self.assertLess(sheet.getpixel((75, 234))[0], 220)

    async def test_missing_trace_retains_unmarked_endpoint_pixels(self):
        with patch.object(pipe.PageTools, "measured", return_value=([], [])):
            result = await self.ask(
                action("inspect_endpoints"),
                action("trace_connections", near=[10, 20]),
                reply("NEED_MORE\nNo supported association."),
            )
        self.assertIn("No supported association", result)
        self.assertIn("No measured routes", self.parts(2)[-1]["text"])
        self.assertIn("Retained subject view", self.parts(2)[-1]["text"])
        self.assertTrue(self.parts(2)[0] == self.parts(1)[0])

    async def test_retry_smaller_result_does_not_repeat_tool_or_overview(self):
        self.model.valves.HIGH_DETAIL_RETRIES = 1
        with patch.object(pipe, "source_image", wraps=pipe.source_image) as render:
            result = await self.ask(
                action("trace_connections"),
                NS(status_code=413, body=b"too large"),
                reply("Four [S1]."),
            )
        self.assertEqual(render.call_count, 1)
        self.assertIn("Four [S1]", result)
        self.assertEqual(result.count("Tool · `trace_connections`"), 1)
        self.assertIn("Retrying the same tool result", result)
        self.assertLess(
            pipe.detail_bytes(self.parts(2)), pipe.detail_bytes(self.parts(1))
        )
        self.assertEqual(self.parts(2)[-1], self.parts(1)[-1])

    async def test_json_lists_rejected_and_cannot_suppress_verification(self):
        malformed = reply('[{"name":"inspect_strokes","arguments":{}}]')
        result = await self.ask(
            malformed,
            reply("PRIVATE [S1]."),
            reply("Four [S1]."),
            question="Where does One connect in Steps.pdf slide 1?",
        )
        self.assertIn("invalid or repeated", result)
        self.assertIn("connector check · detail 2", result)
        self.assertIn("Four [S1]", result)
        self.assertNotIn("arguments", result)

    async def test_rejected_image_size_never_sends_the_unbudgeted_sheet(self):
        original = pipe.size_detail

        async def fit(parts, budget):
            if "Result of inspect_strokes" in parts[-1]["text"]:
                raise pipe.SourceError("PRIVATE")
            return await original(parts, budget)

        with patch.object(pipe, "size_detail", side_effect=fit):
            result = await self.ask(action("inspect_strokes"), reply("Four [S1]."))
        self.assertIn("unavailable", result)
        self.assertEqual(self.parts(1)[0] == self.parts(0)[0], True)
        self.assertIn("Four [S1]", result)

    async def test_tool_results_accumulate_measurements_across_pages_of_results(self):
        def view(tools, name, args, crop):
            record = {"A": {"label": "first" if not args.offset else "second"}}
            return tools.overview, record["A"]["label"], {"paths": [record]}

        with patch.object(pipe.PageTools, "view", view):
            result = await self.ask(
                action("trace_connections"),
                action("trace_connections", offset=6),
                reply("Four [S1]."),
            )
        self.assertIn("Four [S1]", result)
        self.assertIn('"label": "first"', self.parts(2)[-1]["text"])
        self.assertIn("second", self.parts(2)[-1]["text"])

    def test_tilted_and_split_captions_are_only_reassembled_in_review(self):
        tilted = [((10, 40, 32, 50), "Lake"), ((50, 33, 75, 43), "Avalon")]
        split = [((10, 40, 32, 50), "north"), ((33, 40, 74, 50), "bound-3")]
        separate = [tilted[0], ((50, 29, 75, 39), "Orchard")]
        self.assertEqual(len(ev._caption_words(tilted)), 2)
        self.assertEqual(ev._caption_words(tilted, review=True)[0][1], "Lake Avalon")
        self.assertEqual(ev._caption_words(split)[0][1], "north bound-3")
        self.assertEqual(ev._caption_words(split, review=True)[0][1], "northbound-3")
        self.assertEqual(len(ev._caption_words(separate, review=True)), 2)

    def test_photo_review_extends_caption_without_replacing_conflicts_or_index(self):
        photos = [(0.1, 0.2, 0.3, 0.5), (0.65, 0.1, 0.9, 0.3)]
        nodes = [
            dict(id="A", box=photos[0], label="Line"),
            dict(id="B", box=photos[1], label="Dock"),
        ]
        readings = [
            dict(box=box, label=label, bare=False)
            for box, label in zip(photos, ("Line 2", "Warehouse"))
        ]
        paths = [dict(a="A", b="B")]
        with (
            Image.linear_gradient("L").resize((600, 400)).convert("RGB") as im,
            patch.object(ev, "_photo_panels", return_value=photos),
            patch.object(ev, "_raster_regions", return_value=readings),
        ):
            updated, found = ev.photo_routes(
                im, nodes, paths, row={"ocr_boxes": [["Line", 15, 50, 20, 30]]}
            )
        self.assertEqual(found, paths)
        self.assertEqual([n["label"] for n in updated], ["Line 2", "Dock"])
        self.assertEqual(nodes[0]["label"], "Line")

    def test_caption_digit_gap_requires_a_visible_word_space(self):
        with Image.new("RGB", (2400, 20), "white") as image:
            # A tight part number and a caption with a separate numeric suffix.
            for x in (0, 6, 12, 25):
                image.paste("black", (x, 0, x + 4, 15))
            bounds = (0, 0, 29, 15)
            self.assertEqual(ev._visible_caption_space(image, bounds, "Bay8"), "Bay 8")
            image.paste("black", (19, 0, 24, 15))
            self.assertEqual(ev._visible_caption_space(image, bounds, "Bay8"), "Bay8")
            self.assertEqual(ev._visible_caption_space(image, bounds, "B8"), "B8")

    def test_find_connections_continues_beyond_ten_matching_pages(self):
        tools = pipe.DocumentTools([example_row(n) for n in range(1, 13)], None)
        first = tools.call("find_connections", pipe.ConnectionQuery(label="Alder"))
        self.assertEqual(len(first["pages"]), 10)
        self.assertNotIn(11, tools.seen)
        second = tools.call(
            "find_connections",
            pipe.ConnectionQuery(label="Alder", offset=first["next_offset"]),
        )
        self.assertEqual([p["ref"] for p in second["pages"]], [11, 12])
        self.assertIsNone(second["next_offset"])

    def test_benchmark_does_not_count_tool_names_in_an_answer(self):
        import reader_benchmark as rb

        diagram = next(rb.field_cases("Pixels1000.pdf"))
        q = rb.prompts(diagram, 1)["natural"]
        self.assertFalse(ev.connector_question(q))
        self.assertNotIn("High:", q)
        self.assertNotIn("slide 1", q)
        self.assertEqual(rb.tool_counts("Tool · `inspect_strokes`"), {"no_trace": 1})
        counts = rb.tool_counts(
            "Tool · `inspect_strokes`\n<details>\n<summary>High</summary>\nTool · `trace_connections` · slide 1\nSlide 1 · connector check · detail 2 · done\n</details>"
        )
        self.assertEqual(counts["inspect_strokes"], 0)
        self.assertEqual(counts["trace_connections"], 1)
        self.assertEqual(counts["automatic_reviews"], 1)


class FlattenedReview(unittest.TestCase):
    """Independent negative controls on the same subjects in a new arrangement."""

    @staticmethod
    def scene(shape):
        from pathlib import Path

        background = Image.new("RGB", (3, 3))
        background.putdata(
            [
                (206, 157, 120),
                (146, 219, 160),
                (243, 194, 193),
                (245, 239, 202),
                (178, 187, 225),
                (180, 202, 209),
                (155, 197, 163),
                (236, 155, 170),
                (225, 205, 205),
            ]
        )
        image = background.resize((1000, 620), Image.Resampling.BICUBIC)
        draw = ImageDraw.Draw(image)
        ink = (50, 44, 85)
        if shape == "caps":
            draw.line((158, 310, 842, 310), fill=ink)
            for x in (158, 842):
                draw.line((x, 303, x, 317), fill=ink)
        elif shape == "gap":
            draw.line((100, 310, 499, 310), fill=ink)
            draw.line((502, 310, 900, 310), fill=ink)
        else:
            draw.line((100, 310, 900, 310), fill=ink)
            offset = 4 if shape == "shared" else 0
            draw.line((500 - offset, 80, 500 - offset, 310), fill=ink)
            draw.line((500 + offset, 310, 500 + offset, 540), fill=ink)
            if shape == "junction":
                draw.ellipse((498, 308, 502, 312), fill=ink)
        with Image.open(Path(__file__).with_name("field-photos.png")) as photos:
            w, h = photos.width / 3, photos.height / 3
            for i, (x, y) in enumerate(((100, 310), (900, 310), (500, 80), (500, 540))):
                area = (
                    int(i % 3 * w + 8),
                    int(i // 3 * h + 8),
                    int((i % 3 + 1) * w - 8),
                    int((i // 3 + 1) * h - 8),
                )
                image.paste(photos.crop(area).resize((110, 90)), (x - 55, y - 45))
        return image

    def test_colored_masks_cannot_erase_junctions_or_end_caps(self):
        for kind, count in (("cross", 2), ("junction", 0), ("caps", 0)):
            with self.subTest(shape=kind), self.scene(kind) as page:
                nodes, paths = ev.photo_routes(page, [], [])
                self.assertEqual(len(nodes), 4)
                self.assertEqual(len(paths), count)

    def test_recheck_rejects_cached_paths_over_a_break_or_shared_trunk(self):
        for shape in ("gap", "shared"):
            with self.subTest(shape=shape), self.scene(shape) as page:
                nodes, paths = ev.measure_connectors(page, {})
                self.assertTrue(paths)
                _, reviewed = ev.photo_routes(page, nodes, paths)
                self.assertEqual(reviewed, [])
                self.assertTrue(paths)


class OrdinaryRetrieval(unittest.TestCase):
    def test_charts_and_comparisons_cannot_force_distractors_above_correct_results(
        self,
    ):
        from slide_core import rank_slides, shortlist

        for q, bad, right, pair in [
            (
                "How did lead time change between April and May?",
                "Contract renewal milestones April May",
                "Lead time change. April 22 days. May 29 days. Delay reflects vendor testing.",
                ("April", "May"),
            ),
            (
                "What was the market share change in percentage points between North and South?",
                "Delivery routes North South",
                "North 24%. South 31%. Market share change in percentage points 7.",
                ("North", "South"),
            ),
            (
                "What is the reimbursement policy for both airfare and hotels?",
                "Airfare Hotels calendar",
                "Reimbursement policy. Airfare requires prior approval. Hotel charges are capped at $170 per day.",
                None,
            ),
            (
                "What was the warranty reserve for FY25?",
                "FY25 Hiring priorities",
                "Warranty reserve for FY 25 was $1.9M.",
                None,
            ),
            (
                "What caused the margin decline between Q1 and Q2?",
                "Q1 Q2 event calendar",
                "Margin decline from Q1 to the second quarter was caused by unusual maintenance costs.",
                None,
            ),
        ]:
            with self.subTest(q=q):
                rows = [
                    dict(
                        deck="Brief.pptx",
                        slide=i,
                        text=f"Brief | {bad} {i} | ",
                        revision="r",
                        page=i,
                    )
                    for i in range(1, 7)
                ]
                if pair:
                    for r in rows:
                        r["connections"] = dict(
                            page=r["page"],
                            revision="r",
                            nodes=[
                                dict(id=str(n), label=label)
                                for n, label in enumerate(pair)
                            ],
                            paths=[dict(a="0", b="1")],
                        )
                rows.append(
                    dict(deck="Brief.pptx", slide=7, text=f"Brief | {right} | ")
                )
                ranked = rank_slides(rows, q)
                self.assertEqual(ranked[0]["slide"], 7)
                self.assertEqual(
                    shortlist(ranked, [int(r["slide"] == 7) for r in ranked])[0][
                        "slide"
                    ],
                    7,
                )
                self.assertFalse(ev.connector_question(q))

    def test_unrelated_words_do_not_invoke_the_diagram_safety_check(self):
        for q in (
            "How much did the blue line increase from January to April?",
            "What was Q4 cash flow?",
            "How many assignments are complete?",
            "What is the roadmap for Q3?",
            "What is the delivery route cost?",
            "Where is the growth opportunity in Flow.pptx?",
        ):
            self.assertFalse(ev.connector_question(q), q)

    def test_diagram_score_rejects_unverified_prose(self):
        import reader_benchmark as rb
        from tests.diagram_cases import cases

        text = "| Item | Finding |\n| --- | --- |\n| Alder | Canyon |\n| Birch | Delta |\n\nBut Alder actually goes to Delta.\n[S1] Assembly.pdf · slide 1 · revision 123"
        score, _ = rb.score_reply(next(iter(cases())), 1, "auto", text)
        self.assertEqual(score["exact_pages"], 0)
        self.assertEqual(score["extra_prose"], 1)
