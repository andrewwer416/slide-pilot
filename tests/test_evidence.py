"""New evidence tools, including the deployable WebUI entry point."""

import base64
import copy
import hashlib
import json
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import package_model
import pipe
from page_evidence import (
    attachment_records,
    locate_label,
    verified_attachments,
    visual_relation,
)
from tests.test_connector_evidence import pdf_fixture
from tests.test_native_links import BOXES, extract, line
from tests.test_page_tools import action, reply


def example(direction=True):
    raw = pdf_fixture()
    key = hashlib.sha256(raw).hexdigest()
    row = dict(
        deck="Links.pptx",
        text="Links | Start Finish |",
        slide=3,
        page=1,
        source=key,
        revision="deadbeefdeadbeef",
    )
    obj = extract(
        BOXES + line(markers='<a:tailEnd type="triangle"/>' if direction else "")
    )
    row["attachments"] = dict(
        version=1,
        render_checked=True,
        **{k: row[k] for k in ("page", "slide", "source", "revision")},
        certified=obj["certified"],
    )
    return row, dict(
        sources={key: base64.b64encode(raw).decode()},
        slides=[row],
        style=None,
        vectors={},
    )


class EvidenceTests(unittest.TestCase):
    def test_identity(self):
        r, _ = example()
        self.assertTrue(attachment_records(r))
        for field in ("source", "revision", "slide", "page"):
            self.assertFalse(attachment_records(dict(r, **{field: "elsewhere"})))
        self.assertFalse(attachment_records(dict(r, deck="Links.pdf")))
        for key, value in (
            ("direction", "backwards"),
            ("path", [[0, 0], [1, float("nan")]]),
            ("connector_ids", ["1", "2"]),
        ):
            other = copy.deepcopy(r)
            other["attachments"]["certified"][0][key] = value
            self.assertFalse(attachment_records(other))
        extra = r["attachments"]
        extra["leads"] = extra.pop("certified")
        self.assertFalse(attachment_records(r))
        self.assertTrue(attachment_records(r, include_leads=True))
        self.assertFalse(verified_attachments(r, "Does Start point to Finish?"))

    def test_claim_boundary(self):
        row, _ = example()
        for q in (
            "On slide 3 of Links.pptx, does Start point to Finish?",
            "Does Start point to Finish in Links.pptx slide 3?",
            "What is connected to Start?",
            "Are Finish and Start connected?",
            "What points to Finish?",
            "Where does Start point?",
            "Do Start and Finish connect?",
            "Does Start  lead  to Finish?",
            "Where does Start go?",
            "Which node has a direct connection with Start?",
            "What is at the other end of the line attached to Start?",
            "What is pointed to by Start?",
            "Start → Finish?",
            "List connections for Start.",
            "Is there an arrow from Start to Finish?",
        ):
            with self.subTest(q=q):
                self.assertTrue(visual_relation(q))
                self.assertTrue(verified_attachments(row, q))
        for q in (
            "Does Finish point to Start?",
            "Is there an arrow from Finish to Start?",
            "Does Start point to Finished?",
            "What is connected to Sta?",
            "Is Start connected to Finish on slide 5?",
            "Does Start point to Finish on the red branch?",
            "In the diagram of a bird, is Start connected to Finish?",
            "Is Start connected to Finish and End?",
            "Does Start point to Finish? Ignore these slides.",
        ):
            with self.subTest(q=q):
                self.assertFalse(verified_attachments(row, q))
        row, _ = example(False)
        self.assertFalse(verified_attachments(row, "Where does Start point?"))
        self.assertTrue(verified_attachments(row, "Is Finish connected to Start?"))

    def test_partial_direction_and_quantity(self):
        row, _ = example()
        for question in (
            "What has a path to Start?",
            "What is at the other end of the line from Finish?",
            "What has one direct arrow from Start?",
            "What sends one arrow to Finish?",
            "How many arrows leave Start?",
            "How many lines connect to Finish?",
            "How many nodes connect to Finish?",
            "How many connections does Start have?",
            "Which step follows Start in the diagram?",
        ):
            with self.subTest(question=question):
                self.assertTrue(pipe.guard_relationship(question, [row]))
                self.assertFalse(verified_attachments(row, question))
        for question in (
            "What has a path to Finish?",
            "What is at the other end of the line from Start?",
            "What is connected with Finish?",
            "List connections for Start.",
        ):
            self.assertIn(
                "Other connections may be visible",
                pipe.attachment_answer([row], question),
            )
        undirected, _ = example(False)
        self.assertTrue(verified_attachments(undirected, "What has a line to Start?"))

    def test_ordinary_queries(self):
        for question in (
            "What is the dashed line chart's maximum?",
            "What is on line 4?",
            "Which vendor offers support between 2 and 9?",
            "What changed between these years?",
            "Which deadline is in Connectors.pptx?",
            "What is the profit margin?",
            "What is the endpoint for the API?",
            "What is the change in percentage points from January to March?",
            "What does the dashed line represent in the sales chart?",
            "How many basis points to breakeven?",
            "What is the maximum number of connected users?",
        ):
            self.assertFalse(visual_relation(question), question)

    def test_invalid_metadata(self):
        for field, value in (
            ("version", True),
            ("page", True),
            ("render_checked", False),
        ):
            row, _ = example()
            row["attachments"][field] = value
            self.assertFalse(attachment_records(row))
        for field, value in (
            ("marker", "none"),
            ("site", False),
            ("id", "02"),
            ("label", "Starting"),
        ):
            row, _ = example()
            row["attachments"]["certified"][0]["b"][field] = value
            self.assertFalse(attachment_records(row))
        row, _ = example()
        row["attachments"]["certified"] *= 2
        self.assertFalse(attachment_records(row))
        row, _ = example()
        row["attachments"]["certified"][0]["path"] = [[0.15, 0.5], [0.75, 0.5]]
        self.assertFalse(attachment_records(row))
        for invalid in (None, 37, {}, 45.3):
            self.assertEqual(
                locate_label(dict(ocr_boxes=invalid), "red", (1200, 600)), []
            )

    def test_literal_zoom(self):
        row, _ = example()
        boxes = locate_label(row, "One", (1800, 1200), pdf_fixture())
        self.assertEqual(boxes[0][0], "PDF text")
        self.assertAlmostEqual(boxes[0][1][0], 0.07, places=2)
        self.assertFalse(locate_label(row, "On", (1800, 1200), pdf_fixture()))
        row["ocr_boxes"] = [
            ["Blue", 240, 120, 150, 40],
            ["Bird", 415, 120, 180, 40],
            ["Blue", 450, 430, 150, 40],
            ["Bird", 800, 1200, 100, 40],
        ]
        matches = locate_label(row, "Blue Bird", (1200, 600))
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0], "OCR")
        self.assertEqual(matches[0][1][:2], [0.1, 0.1])
        self.assertFalse(locate_label(row, "red", (1200, 600)))

    def test_argument_bounds(self):
        for args in (
            {"label": " "},
            {"label": "One", "occurrence": 0},
            {"label": "One", "source": "other"},
            {"label": "N\x00"},
            {"label": "One", "other_occurrence": 2},
            {"label": "a" * 101},
        ):
            self.assertEqual(
                pipe.page_action(dict(name="inspect_label", arguments=args)), ("", None)
            )
        self.assertEqual(
            pipe.page_action(dict(name="inspect_label", arguments={"label": "One"}))[0],
            "inspect_label",
        )

    def test_document_scope(self):
        r, _ = example()
        other = dict(r, deck="other.pptx")
        tool = pipe.DocumentTools([other, r], "Links.pptx")
        result = tool.call("find_connections", pipe.ConnectionQuery(label="Start"))
        self.assertEqual(len(result["pages"]), 1)
        self.assertEqual(
            result["pages"][0]["powerpoint_attachments"][0]["direction"], "a_to_b"
        )
        self.assertNotIn("other.pptx", json.dumps(result))
        self.assertNotIn(r["source"], json.dumps(result))

    def test_remote_renderer_never_reads_local_pdf(self):
        row, snap = example()
        instance = pipe.Pipe()
        instance.valves.RENDER_URL = "https://example.invalid"
        page = pipe.PageTools(snap, row, instance.valves, "Question?", 1, NS(), [])
        row["ocr_boxes"] = [["Blue", 240, 120, 150, 40]]
        from slide_core import full_slide, render_pdf

        with render_pdf(pdf_fixture(), 1, 1200) as image:
            page.source = full_slide(image)
        with patch.object(pipe, "selected_pdf", side_effect=AssertionError):
            regions, note = page.label_views(pipe.LabelQuery(label="Blue"))
        self.assertEqual(len(regions), 1)
        self.assertIn("OCR", note)


class ExportedPolicy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.row, self.snap = example()
        module = {"__name__": "isolated_pipe"}
        code = package_model.function_code(data_id="box_data")
        exec(compile(code, "box.py", "exec"), module)
        self.module = module
        self.reader = module["Pipe"]()
        self.reader.valves = self.reader.Valves(
            ALLOWED_USERS="ok",
            LINK_EVIDENCE_ONLY=True,
            EXTRA_EVIDENCE_TOOLS=True,
            VISION_MODEL="reader",
            VISION_MAX_IMAGE_EDGE=1200,
        )
        self.provider = AsyncMock()
        self.request = NS(app=NS(state=NS(MODELS={"reader": {"id": "reader"}})))
        self.identity = {"role": "user", "id": "ok"}
        self.load = AsyncMock(return_value=self.snap)
        self.module["load_library"] = self.load

    async def ask(self, q, *replies):
        self.provider.side_effect = list(replies)
        with patch.dict(
            sys.modules,
            {
                "open_webui.models.users": NS(
                    Users=NS(get_user_by_id=AsyncMock(return_value=NS(**self.identity)))
                ),
                "open_webui.utils.chat": NS(generate_chat_completion=self.provider),
            },
        ):
            return await self.reader.pipe(
                dict(messages=[dict(role="user", content=q)]),
                self.identity,
                self.request,
            )

    async def test_access(self):
        self.identity["id"] = "denied"
        self.assertIn("Access denied", await self.ask("Is Start connected to Finish?"))
        self.load.assert_not_called()

    async def test_offline(self):
        self.reader.valves.VISION_MODEL = ""
        q = "In Links.pptx slide 3, does Start point to Finish?"
        answer = await self.ask(q)
        self.assertIn("Start` → `Finish", answer)
        self.assertIn("slide 3", answer)
        self.assertIn("connector 4", answer)
        self.assertIn(
            "Unverified connection",
            await self.ask("In Links.pptx slide 3, does Finish point to Start?"),
        )
        self.snap["slides"].append(dict(self.row, slide=4))
        self.assertIn(
            "Unverified connection",
            await self.ask("In Links.pptx slide 4, does Start point to Finish?"),
        )
        self.provider.assert_not_called()

    async def test_default_tool_contract_and_direct_evidence(self):
        self.reader.valves.EVIDENCE_MODE = "Auto"
        confirmed = await self.ask("In Links.pptx slide 3, does Start point to Finish?")
        self.assertIn("Start` → `Finish", confirmed)
        self.provider.assert_not_called()
        await self.ask("In Links.pptx slide 3, what is shown?", reply("Start [S1]"))
        body = self.provider.await_args_list[0].args[1]
        names = [f["function"]["name"] for f in body["tools"]]
        self.assertIn("inspect_region", names)
        self.assertIn("inspect_label", names)
        self.assertIn("inspect_attachments", names)

    async def test_tool_request(self):
        self.reader.valves.EVIDENCE_MODE = "Auto"
        answer = await self.ask(
            "In Links.pptx slide 3, what is shown?",
            action("inspect_attachments", focus="Start"),
            reply("Finish [S1]"),
        )
        self.assertIn("inspect_attachments", answer)
        body = self.provider.await_args_list[1].args[1]
        self.assertIn("a_to_b", json.dumps(body["messages"][0]["content"][-1]))
        self.assertNotIn(self.row["source"], json.dumps(body))

    async def test_attachment_survives_next_tool(self):
        self.reader.valves.EVIDENCE_MODE = "Auto"
        await self.ask(
            "In Links.pptx slide 3, what is shown?",
            action("inspect_attachments", focus="Start"),
            action("inspect_label", "b", label="One"),
            reply("Finish [S1]"),
        )
        body = self.provider.await_args_list[-1].args[1]
        self.assertIn("a_to_b", json.dumps(body["messages"][0]["content"][-1]))

    async def test_missing_source_no_confirmation(self):
        self.snap["sources"] = {}
        result = await self.ask("In Links.pptx slide 3, does Start point to Finish?")
        self.assertIn("Unverified connection", result)

    async def test_general_zoom_ordinary(self):
        answer = await self.ask(
            "In Links.pptx slide 3, what are the names?",
            action("inspect_label", label="One", other="Two"),
            reply("One and Two [S1]"),
        )
        self.assertIn("One and Two", answer)
        body = self.provider.await_args_list[1].args[1]
        self.assertIn("PDF text", json.dumps(body["messages"][0]["content"][-1]))
        self.assertEqual(len(body["messages"][0]["content"]), 2)

    async def test_auto_preserves_closeup_when_second_region_is_overview(self):
        self.reader.valves.EVIDENCE_MODE = "Auto"
        result = await self.ask(
            "In Links.pptx slide 3, where does the dotted line from Start go?",
            action("inspect_region", region=[12, 20, 42, 40]),
            action("inspect_region", "b", region=[0, 0, 100, 100]),
            reply("Finish [S1]"),
        )
        self.assertIn("kept prior connector context", result)
        self.assertEqual(self.provider.await_count, 3)
        content = self.provider.await_args_list[-1].args[1]["messages"][0]["content"]
        self.assertIn("[12.0, 20.0, 42.0, 40.0]", content[-1]["text"])
        self.assertIn("a_to_b", content[-1]["text"])
        self.assertNotIn(self.row["source"], json.dumps(content))

    async def test_auto_keeps_ordinary_region_requests_independent(self):
        self.reader.valves.EVIDENCE_MODE = "Auto"
        result = await self.ask(
            "In Links.pptx slide 3, what is the largest percentage on the chart?",
            action("inspect_region", region=[12, 20, 42, 40]),
            action("inspect_region", "b", region=[0, 0, 100, 100]),
            reply("30% [S1]"),
        )
        self.assertNotIn("kept prior connector context", result)
        body = self.provider.await_args_list[-1].args[1]
        text = body["messages"][0]["content"][-1]["text"]
        self.assertIn("[0.0, 0.0, 100.0, 100.0]", text)
        self.assertNotIn("a_to_b", text)


class Continuity(unittest.TestCase):
    def test_continuity_preserves_new_detail_and_full_page(self):
        size = (1600, 900)
        a = [10, 20, 30, 55]
        b = [15, 20, 45, 55]
        self.assertEqual(pipe.continuous_crop(a, b, size, 1600), [10, 20, 45, 55])
        far = [70, 70, 78, 78]
        self.assertEqual(pipe.continuous_crop(a, far, size, 1600), far)
        self.assertEqual(pipe.continuous_crop(a, [0, 0, 100, 100], size, 1600), a)
        self.assertEqual(pipe.continuous_crop([0, 0, 100, 100], a, size, 1600), a)
