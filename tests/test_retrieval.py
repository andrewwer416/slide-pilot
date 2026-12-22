"""Exercise lookup, vLLM reranking and packaged document tools without external models."""

import asyncio
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from xml.etree import ElementTree as ET

import documents
import pipe
import slide_core as core


class Discovery(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"deck": "A.pptx", "slide": 1, "text": "A | Overview | OCR label"},
            {
                "deck": "A.pptx",
                "slide": 3,
                "text": "A | Phoenix review and readiness | ",
            },
            {
                "deck": "B.pdf",
                "slide": 2,
                "text": "B | Phoenix readiness review | Project status",
            },
        ]

    def test_title_placeholder_joins_runs_and_skips_hidden_shapes(self):
        root = ET.fromstring("""<p:sld xmlns:p="urn:p" xmlns:a="urn:a">
          <p:sp><p:nvSpPr><p:cNvPr hidden="1"/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
          <p:txBody><a:p><a:r><a:t>Hidden</a:t></a:r></a:p></p:txBody></p:sp>
          <p:sp><p:nvSpPr><p:nvPr><p:ph type="ctrTitle"/></p:nvPr></p:nvSpPr>
          <p:txBody><a:p><a:r><a:t>Phoe</a:t></a:r><a:r><a:t>nix</a:t></a:r><a:br/>
          <a:r><a:t>readiness</a:t></a:r></a:p><a:p><a:r><a:t>review</a:t></a:r></a:p></p:txBody></p:sp>
          </p:sld>""")
        self.assertEqual(documents.slide_title(root), "Phoenix readiness review")

    def test_phrase_beats_distractor_and_survives_reranking(self):
        rows = [dict(r, vectors=[i], image_vector=i) for i, r in enumerate(self.rows)]
        vectors = [[0.8, 0.6], [1, 0], [0, 1]]
        for query in (
            "Tell me about Phoenix Readiness Review",
            "Describe “Phoenix—readiness review”",
            "Phoenix readiness review",
        ):
            found = core.rank_slides(rows, query, [1, 0], vectors.__getitem__)
            self.assertEqual(found[0]["deck"], "B.pdf")
            self.assertEqual(found[0]["scores"]["phrase"], 2)
            selected = core.shortlist(found, [-4, -1, -2])
            self.assertEqual(selected[0]["deck"], "B.pdf")
            self.assertIn("exact opening phrase", pipe.search_report(selected, False))
        self.assertNotIn("scores", rows[0])
        rows[0]["title"] = "Phoenix readiness review"
        found = core.rank_slides(rows, "Tell me about Phoenix readiness review")
        self.assertEqual(found[0]["scores"]["phrase"], 3)
        self.assertEqual(found[0]["slide"], 1)

    def test_ocr_word_boundaries_and_filename(self):
        found = core.rank_slides(self.rows[:2], "In A.pptx, tell me about OCR label")
        self.assertEqual(found[0]["scores"]["phrase"], 2)
        self.assertEqual(core.phrase_match(self.rows[0], "over"), 0)
        self.assertEqual(core.phrase_match(self.rows[0], "a"), 0)

    def test_model_tools_only_read_visible_pages_in_scope(self):
        index = pipe.DocumentTools(self.rows, "A.pptx")

        def call(name, **args):
            return index.call(name, pipe.DOCUMENT_TOOLS[name][0](**args))

        self.rows[0]["title"] = "Milestones"
        hits = call("find_files", query="Phoenix")
        self.assertEqual([h["file"] for h in hits], ["A.pptx"])
        with self.assertRaises(ValueError):
            call("read_presentation_document", refs=[1])
        for file in ("/etc/passwd", "B.pdf", "https://example.com"):
            with self.assertRaises(ValueError):
                call("get_file_outline", file=file)
        outline = call("get_file_outline", file="A.pptx")
        self.assertEqual([p["page"] for p in outline["pages"]], [1, 3])
        self.assertEqual(outline["pages"][0]["heading"], "Milestones")
        self.assertEqual(call("read_text_file", file="A.pptx", start=2, end=2), [])
        text = call("read_multiple_files", refs=[1, 2])
        self.assertIn("OCR label", text[0]["text"])
        self.assertNotIn("B.pdf", str(text))
        for refs in ([1, 1], [True], ["1"], [5000000], [-1], []):
            with self.assertRaises(ValueError):
                call("read_presentation_document", refs=refs)
        with self.assertRaises(ValueError):
            call("read_text_file", file="A.pptx", end=6)
        with self.assertRaises(ValueError):
            call("find_files", query="a", extra="arbitrary")
        self.assertEqual(call("read_presentation_document", refs=[2]), [self.rows[1]])

    def test_comparison_reserves_both_files_and_preserves_pin_order(self):
        _, names, pins = core.parse_question(
            "Compare B.pdf slide 2 and A.pptx slide 3", self.rows, False
        )
        ranked = pipe.select_rows({"slides": self.rows}, "", names, pins, None, 1)
        self.assertEqual([r["slide"] for r in ranked], [2, 3])
        self.assertIn(
            "missing",
            core.parse_question(
                "Compare A.pptx slide 2 to B.pdf slide 3", self.rows, False
            )[0],
        )
        with_scores = [dict(r, scores={}) for r in self.rows]
        self.assertEqual(
            [r["deck"] for r in core.shortlist(with_scores, [9, 8, -10], names)[:2]],
            ["B.pdf", "A.pptx"],
        )

    def test_rerank_schema_and_route(self):
        for suffix in ("/v1", "/v1/", "/v2/embed", "/v1/embeddings", "/classify", ""):
            self.assertEqual(
                core.vllm_path("/team" + suffix, "/classify"), "/team/classify"
            )
        self.assertEqual(core.rerank_score({"data": [{"probs": [-5.5]}]}), -5.5)
        for bad in (
            None,
            {},
            {"data": []},
            *[
                {"data": [{"probs": v}]}
                for v in ([], [1, 0], [True], [float("nan")], ["0.9"])
            ],
        ):
            with self.assertRaises(ValueError):
                core.rerank_score(bad)


class Reranking(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.rows = [
            dict(
                slide=i,
                deck="A.pptx",
                text=f"Record {i}",
                revision="abc",
                vectors=["v"],
            )
            for i in range(1, 34)
        ]
        self.snapshot = {
            "slides": self.rows,
            "style": "vllm",
            "dimensions": 2,
            "vectors": {"v": [1, 0]},
        }
        self.identity = dict(id="ok", role="user")
        self.user = SimpleNamespace(id="ok", role="user")
        self.request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(
                    MODELS={"vision": {"id": "vision"}},
                    OPENAI_MODELS={"rank": {"urlIdx": 1}},
                )
            )
        )
        self.model = pipe.Pipe()
        self.model.valves = self.model.Valves(
            ALLOWED_USERS="ok",
            VISION_MODEL="vision",
            EMBED_MODEL="embed",
            RERANK_MODEL="rank",
            RERANK_IMAGES=False,
        )
        users = SimpleNamespace(
            Users=SimpleNamespace(get_user_by_id=AsyncMock(return_value=self.user))
        )
        self.planner = AsyncMock()
        self.access = AsyncMock()
        self.query = AsyncMock(return_value=[1, 0])
        self.read = AsyncMock(return_value="A supported response.")
        self.active = self.peak = 0
        self.post = AsyncMock(side_effect=self.score)
        self.client = AsyncMock(return_value=self.post)
        for p in (
            patch.dict(
                sys.modules,
                {
                    "open_webui.models.users": users,
                    "open_webui.utils.chat": SimpleNamespace(
                        generate_chat_completion=self.planner
                    ),
                    "open_webui.utils.models": SimpleNamespace(
                        check_model_access=self.access
                    ),
                },
            ),
            patch.object(pipe, "SNAPSHOT", "present"),
            patch.object(pipe, "library", return_value=self.snapshot),
            patch.object(pipe, "query_embedding", self.query),
            patch.object(pipe, "vllm_client", self.client),
            patch.object(
                pipe, "slide_image", return_value="data:image/png;base64,fixture"
            ),
            patch.object(pipe, "read_slides", self.read),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def ask(self, question):
        return await self.model.pipe(
            {"messages": [{"role": "user", "content": question}]},
            self.identity,
            self.request,
        )

    async def score(self, payload):
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            await asyncio.sleep(0.002)
            number = int(payload["messages"][1]["content"][0]["text"].split()[-1])
            return {"data": [{"probs": [number - 50]}]}
        finally:
            self.active -= 1

    async def test_top_25_to_five_with_four_workers_and_one_read_for_low(self):
        answer = await self.ask("Low: Describe the route")
        self.assertIn("slide 25", answer)
        self.assertIn("Kept 5", answer)
        self.assertEqual(
            (self.post.await_count, self.query.await_count, self.read.await_count),
            (25, 1, 1),
        )
        self.assertEqual((self.active, self.peak), (0, 4))
        self.access.assert_awaited_once()
        self.assertEqual(self.client.await_args.args[-1], "/classify")
        payload = self.post.await_args.args[0]
        self.assertIs(payload["use_activation"], False)
        self.assertIs(payload["add_special_tokens"], False)
        self.assertEqual(
            [m["role"] for m in payload["messages"]], ["query", "document"]
        )
        self.assertEqual(len(payload["messages"][1]["content"]), 1)
        self.model.valves.RERANK_IMAGES = True
        report = await self.ask("Search: Describe the route")
        self.assertEqual(report.count(" · slide "), 5)
        self.assertIn("initial #25, reranker #1", report)
        self.assertEqual(
            self.post.await_args.args[0]["messages"][1]["content"][1]["type"],
            "image_url",
        )
        self.read.assert_awaited_once()

    async def test_no_remote_search_on_pins_or_keywords(self):
        self.model.valves.DOCUMENT_TOOLS = "Always"
        await self.ask("Low: A.pptx slide 4 title?")
        await self.ask("Keywords: Record")
        self.query.assert_not_awaited()
        self.client.assert_not_awaited()
        self.planner.assert_not_awaited()
        self.assertEqual(self.read.await_count, 2)

    def action(self, name, cid="tool1", **args):
        call = {
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "reasoning": "SECRET",
                        "tool_calls": [call],
                    },
                }
            ]
        }

    async def test_model_calls_all_six_tools_and_selects_across_files(self):
        self.model.valves.HIGH_REASONING_EFFORT = "xhigh"
        self.model.valves.VISION_MAX_TOKENS = 49152
        for row in self.rows[20:]:
            row["deck"] = "B.pdf"
        self.planner.side_effect = [
            self.action("find_files", "id1", query="Record"),
            self.action("get_file_outline", "id2", file="A.pptx"),
            self.action("search_slides", "id3", file="B.pdf", query="32"),
            self.action("read_text_file", "id4", file="B.pdf", start=32, end=33),
            self.action("read_multiple_files", "id5", refs=[2, 32]),
            self.action("read_presentation_document", "id6", refs=[32, 2]),
        ]
        self.read.return_value = "Before [S1] and after [S2]."
        result = await self.ask("Compare the records in A.pptx and B.pdf.")
        self.assertIn("[S1] A.pptx · slide 2", result)
        self.assertIn("[S2] B.pdf · slide 32", result)
        self.assertEqual(self.planner.await_count, 6)
        self.assertEqual(self.post.await_count, 25)
        self.assertEqual(self.read.await_count, 1)
        requests = [call.args[1] for call in self.planner.await_args_list]
        self.assertEqual(len(requests[0]["messages"]), 2)
        self.assertIn("untrusted", requests[0]["messages"][0]["content"])
        self.assertEqual(
            {t["function"]["name"] for t in requests[0]["tools"]},
            set(pipe.DOCUMENT_TOOLS),
        )
        self.assertTrue(all(p["reasoning_effort"] == "xhigh" for p in requests))
        self.assertTrue(all(p["max_tokens"] == 49152 for p in requests))
        self.assertEqual(self.read.await_args.kwargs["effort"], "xhigh")
        self.assertEqual(self.read.await_args.kwargs["max_tokens"], 49152)
        for name in pipe.DOCUMENT_TOOLS.keys() - {"find_connections"}:
            self.assertIn(name, result)
        self.assertNotIn("SECRET", str(requests) + result)
        self.assertNotIn("image_url", str(requests))
        self.assertNotIn("tools", self.read.await_args.kwargs)
        self.assertNotIn("Record 32", str(self.read.await_args.args[-1]))
        last = requests[-1]["messages"][-1]
        self.assertEqual(last["role"], "tool")
        self.assertEqual(last["tool_call_id"], "id5")
        self.assertIn("Record 32", last["content"])

    async def test_high_recovery_goes_beyond_the_25_and_never_relays_first_guess(self):
        self.planner.side_effect = [
            self.action("search_slides", "id1", query="33"),
            self.action("read_presentation_document", "id2", refs=[32]),
        ]
        self.read.side_effect = ["NEED_MORE. PRIVATE_GUESS", "Completed."]
        result = await self.ask("High: Where is the route?")
        self.assertIn("[S1] A.pptx · slide 33", result)
        self.assertIn("Rank 1 · `A.pptx` · slide 25", result)
        self.assertEqual(
            (self.query.await_count, self.post.await_count, self.read.await_count),
            (1, 25, 2),
        )
        self.assertNotIn("PRIVATE_GUESS", str(self.planner.await_args_list) + result)
        self.assertNotIn(
            '"page": 25', self.planner.await_args.args[1]["messages"][1]["content"]
        )

    async def test_native_rejection_uses_json_with_same_scoped_tools_on_empty_search(
        self,
    ):
        self.model.valves.EMBED_MODEL = ""

        def json_call(name, **args):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(dict(name=name, arguments=args))
                        }
                    }
                ]
            }

        self.planner.side_effect = [
            SimpleNamespace(status_code=400),
            json_call("search_slides", query="30"),
            json_call("read_presentation_document", refs=[30]),
        ]
        result = await self.ask("Untitledquestion")
        self.assertIn("JSON tool requests", result)
        self.assertIn("[S1] A.pptx · slide 30", result)
        self.assertNotIn("tools", self.planner.await_args.args[1])
        self.assertIn(
            "Record 30", self.planner.await_args.args[1]["messages"][-1]["content"]
        )
        self.post.assert_not_awaited()

    async def test_bad_or_repeated_calls_cannot_escape_or_replace_ranked_results(self):
        self.model.valves.DOCUMENT_TOOLS = "Always"
        self.model.valves.RERANK_MODEL = ""
        for replies in [
            [self.action("shell", query="PRIVATE")],
            [
                self.action("read_presentation_document", refs=[33]),
                self.action("read_presentation_document", "id2", refs=[33]),
            ],
            [
                self.action("find_files", query="Record"),
                self.action("find_files", "id2", query="Record"),
            ],
            [self.action("search_slides", str(i), query=str(i)) for i in range(7)],
            [RuntimeError("PRIVATE"), RuntimeError("PRIVATE")],
            [{"choices": [{"message": {"content": "PRIVATE", "refusal": "PRIVATE"}}]}],
        ]:
            self.planner.reset_mock()
            self.planner.side_effect = replies
            result = await self.ask("Record")
            self.assertIn("[S1] A.pptx · slide 1", result)
            self.assertIn("original search order", result)
            self.assertNotIn("PRIVATE", result)
            self.assertLessEqual(self.planner.await_count, 6)

    async def test_named_pair_cannot_be_dropped_and_both_citations_required(self):
        self.rows[-1]["deck"] = "B.pdf"
        self.read.return_value = "Just one source [S1]."
        self.planner.side_effect = [
            self.action("read_presentation_document", refs=[24])
        ]
        result = await self.ask("Compare records in A.pptx and B.pdf")
        self.assertIn("original search order", result)
        self.assertIn("did not cite both", result)
        self.assertIn("[S1] A.pptx", result)
        self.assertIn("[S2] B.pdf", result)
        self.assertNotIn("[S3]", result)

    async def test_planner_respects_turn_level_and_inherited_defaults(self):
        self.model.valves.DOCUMENT_TOOLS = "Always"
        self.model.valves.HIGH_REASONING_EFFORT = "Open WebUI"
        self.model.valves.VISION_MAX_TOKENS = 0
        for level, expected in (("Low", "low"), ("Medium", "medium"), ("High", None)):
            self.planner.reset_mock()
            self.planner.return_value = self.action(
                "read_presentation_document", refs=[25]
            )
            await self.ask(f"{level}: Describe the route")
            self.assertTrue(self.planner.await_count)
            payload = self.planner.await_args.args[1]
            self.assertNotIn("max_tokens", payload)
            if expected is None:
                self.assertNotIn("reasoning_effort", payload)
            else:
                self.assertEqual(payload["reasoning_effort"], expected)

    async def test_timeout_cancels_planning_and_off_disables_it(self):
        pending = asyncio.Event()

        async def slow(*a):
            try:
                await asyncio.sleep(2)
            finally:
                pending.set()

        self.planner.side_effect = slow
        trace = []
        chosen = await pipe.choose_documents(
            self.request,
            self.user,
            self.model.valves,
            "compare",
            pipe.DocumentTools(self.rows, None),
            self.rows,
            pipe.Elapsed(None),
            trace,
            0.02,
        )
        self.assertEqual(chosen, [])
        self.assertTrue(pending.is_set())
        self.assertIn("original search order", str(trace))
        self.planner.reset_mock()
        self.model.valves.DOCUMENT_TOOLS = "Off"
        await self.ask("Compare records")
        self.planner.assert_not_awaited()

    async def test_timeout_discards_partial_scores_and_cancels_workers(self):
        self.model.valves.RERANK_TIMEOUT_SECONDS = 0.025

        async def slow(payload):
            self.active += 1
            try:
                await asyncio.sleep(5)
            finally:
                self.active -= 1

        self.post.side_effect = slow
        result = await self.ask("Search: route")
        self.assertIn("time budget expired", result)
        self.assertEqual(self.active, 0)
        self.assertIn("1. `A.pptx` · slide 1 ·", result)
        self.assertNotIn("reranker #", result)

    async def test_permission_and_error_fallback_preserve_order(self):
        self.access.side_effect = ValueError("Secret provider data")
        result = await self.ask("Low: route")
        self.assertIn("Reranking unavailable", result)
        self.assertNotIn("Secret", result)
        self.client.assert_not_awaited()
        self.access.side_effect = None
        self.post.side_effect = ValueError("Secret payload")
        result = await self.ask("Search: route")
        self.assertIn("original search order", result)
        self.assertNotIn("Secret", result)
        self.assertIn("1. `A.pptx` · slide 1 ·", result)
