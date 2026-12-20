"""Exercise Auto routing with the scripted WebUI provider and crossing-path PDF."""

import unittest
from unittest.mock import patch

import pipe
from tests import test_page_tools as pages
from tests.test_relation_scope import LINKS, ORDINARY, PAGE


class AutoRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.page = pages.PageToolTests()
        self.page.setUp()
        # A fresh import supplied a measured path. Expanded detection should
        # not cost an extra read when a page has no supporting measurements.
        with pages.render_pdf(pages.pdf_fixture(), 1, 1400) as image:
            nodes, paths = pages.ev.measure_connectors(
                image, self.page.row, pages.pdf_fixture()
            )
        self.assertTrue(paths)
        self.page.row["connections"] = dict(
            page=1, revision="test", raster_review="layout-v2", nodes=nodes, paths=paths
        )

    async def test_core_page_keeps_first_answer_without_speculative_rereads(self):
        self.page.row.pop("connections")
        self.page.library["slides"].append(dict(self.page.row, slide=2))
        with patch.object(pipe, "choose_documents") as planner:
            result = await self.page.ask(
                pages.reply("Four [S1]."),
                question="In Steps.pdf, where does One point?",
            )
        planner.assert_not_called()
        self.assertEqual(len(self.page.payloads), 1)
        self.assertIn("Four", result)
        self.assertNotIn("connector check", result)
        self.assertNotIn(pipe.ITEM_HINT, self.page.parts(0)[-1]["text"])

    def test_auto_keeps_visual_matching_and_rejects_ordinary_questions(self):
        for query in ORDINARY:
            with self.subTest(query=query):
                self.assertFalse(pipe.connection_view(query, PAGE))
        for query in (
            *LINKS,
            "Match each item to its endpoint.",
            "Pair every label.",
            "Trace the routes.",
            "Which parallel wires run from Beta Unit?",
        ):
            with self.subTest(query=query):
                self.assertTrue(pipe.connection_view(query, PAGE))
        self.assertFalse(
            pipe.connection_view(
                "Where does Beta Unit send e-mail?", dict(PAGE, revision="stale")
            )
        )

    async def test_auto_checks_relationships_without_overwriting_ordinary_reads(self):
        for query, check in (
            ("Where does One point?", True),
            ("Are One and Four connected?", True),
            ("One → Four?", True),
            ("What is the size of the USB connector?", False),
            ("What is the flowchart title?", False),
        ):
            with self.subTest(query=query):
                result = await self.page.ask(
                    pages.reply("Four [S1]."),
                    pages.reply("Three [S1]."),
                    question="In Steps.pdf slide 1, " + query,
                )
                self.assertEqual(len(self.page.payloads), 2 if check else 1)
                self.assertEqual("connector check" in result, check)
                self.assertTrue(
                    result.startswith("Three [S1]" if check else "Four [S1]")
                )
                prompt = self.page.parts(0)[-1]["text"]
                self.assertEqual(pipe.ITEM_HINT in prompt, check)
                self.assertEqual(pipe.PATH_HINT in prompt, check)

    async def test_text_first_and_tool_followup_share_the_original_intent(self):
        self.page.model.valves.HIGH_FULL_PAGE_FIRST = False
        for query, check in (
            ("Where does One point?", True),
            ("What is the flowchart title?", False),
        ):
            with self.subTest(query=query):
                result = await self.page.ask(
                    pages.action("render_slide_region"),
                    pages.action("read_page_text"),
                    pages.reply("Four [S1]."),
                    pages.reply("Three [S1]."),
                    question="In Steps.pdf slide 1, " + query,
                )
                self.assertEqual(len(self.page.payloads), 4 if check else 3)
                self.assertEqual("connector check · detail 2" in result, check)
                for turn in (1, 2):
                    prompt = self.page.parts(turn)[-1]["text"]
                    self.assertEqual(pipe.ITEM_HINT in prompt, check)
                    self.assertEqual(pipe.PATH_HINT in prompt, check)

    async def test_planning_and_cached_conflicts_use_scoped_relationships(self):
        # Disable rereads to isolate the conflict check on the indexed graph.
        self.page.model.valves.HIGH_DETAIL_RETRIES = 0
        self.page.model.valves.HIGH_MAX_SLIDES = 1
        self.page.row["connections"] = dict(
            page=1,
            revision="test",
            raster_review="layout-v2",
            nodes=[
                dict(id=i, label=name)
                for i, name in enumerate(("One", "Four", "Two", "Three"))
            ],
            paths=[dict(a=0, b=1), dict(a=2, b=3)],
        )
        self.page.library["slides"].append(dict(self.page.row, slide=2))
        for query, check in (
            ("Where does One send messages?", True),
            ("What is the size of the USB connector near One?", False),
        ):
            with (
                self.subTest(query=query),
                patch.object(
                    pipe, "choose_documents", return_value=[self.page.row]
                ) as plan,
            ):
                result = await self.page.ask(
                    pages.reply("| Item | Finding |\n| --- | --- |\n| One | Three |"),
                    question="In Steps.pdf, " + query,
                )
                self.assertEqual(plan.await_count, int(check))
                self.assertEqual(len(self.page.payloads), 1)
                self.assertEqual("conflicts with measured path" in result, check)
                self.assertEqual("| One | Three |" in result, not check)
