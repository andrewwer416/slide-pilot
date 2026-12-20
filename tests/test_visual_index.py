"""Synthetic import and packaging regressions. No external files or network."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

import documents
import models
import package_model
import pipe
import visual_index


def graph(row, *, proposed=None):
    labels = ("Almond", "Berry") if proposed is None else ("Jade", "Sage")
    nodes = []
    for i, label in enumerate(labels):
        x = 0.1 + i * 0.6
        box = [x, 0.25, x + 0.2, 0.45]
        nodes.append(dict(id=str(i), label=label, context=box, box=box))
    route = dict(a="0", b="1", path=[[0.3, 0.35], [0.7, 0.35]], method="raster")
    result = dict(
        page=row["page"], revision=row["revision"], nodes=nodes, paths=[route]
    )
    if proposed is None:
        return dict(result, raster_review="layout-v2")
    nodes[0].update(preferred="Jaded", readings=[{"text": "Jasper"}])
    route.update(proposed=proposed, method="curve" if proposed else "raster")
    return dict(result, source=row["source"], version=1)


def layout(row, pdf):
    return dict(final=graph(row))


def endpoints(row, pdf):
    extra = graph(row, proposed=True)
    return dict(endpoint_review=extra, final=extra, attachments={"certified": [1]})


class IndexCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdf = self.root / "source.pdf"
        self.pdf.write_bytes(b"synthetic descriptor for digest verification")
        self.source = documents.file_digest(self.pdf)
        self.page = dict(
            page=1,
            slide=7,
            deck="Colors.pptx",
            revision="a" * 64,
            boxes=[["Leaf", 1, 2, 30, 40]],
            text="Colors | Jade Sage Almond Berry | Leaf",
            path=self.pdf.name,
            native="Jade Sage Almond Berry",
        )

    def review(self, page=None, source=None):
        return visual_index.review_page(
            page or self.page,
            self.pdf,
            source or self.source,
            self.root,
            documents.write_json,
        )

    def files(self):
        return list((self.root / "visual").glob("*.json"))

    def snapshot(self, row, folder=None):
        documents.write_json(self.root / "index.json", dict(slides=[row]))
        return package_model.snapshot(self.root, folder)

    def test_cache_reuses_only_identical_inputs(self):
        a, b = Mock(side_effect=layout), Mock(side_effect=endpoints)
        with patch.object(visual_index, "reviewers", return_value=(a, b)):
            original = copy.deepcopy(self.page)
            result = self.review()
            self.assertEqual(original, self.page)
            self.assertEqual(b.call_args.args[0]["connections"], result["connections"])
            self.assertEqual(set(result), {"connections", "endpoint_review"})
            self.assertEqual(self.review(), result)
            self.assertEqual(self.review(dict(self.page, deck="Rename.pptx")), result)
            self.assertEqual(a.call_count, 1)
            for update in (
                dict(page=2),
                dict(slide=9),
                dict(revision="b" * 64),
                dict(boxes=[["Root", 1, 2, 30, 40]]),
                dict(connections=graph(self.page)),
            ):
                self.review(dict(self.page, **update))
            self.assertEqual(
                self.review(source="c" * 64)["endpoint_review"]["source"], "c" * 64
            )
            self.assertEqual((a.call_count, b.call_count, len(self.files())), (7, 7, 7))

    def test_cache_mismatched_key_recomputed(self):
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            result = self.review()
            (file,) = self.files()
            documents.write_json(file, dict(key="other", evidence={"wrong": True}))
            self.assertEqual(self.review(), result)
            self.assertEqual(json.loads(file.read_bytes())["evidence"], result)

    def test_cache_truncation_wrong_checksum_and_unexpected_fields(self):
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            original = self.review()
            (file,) = self.files()
            stored = json.loads(file.read_bytes())
            file.write_bytes(b"{")
            self.assertEqual(self.review(), original)
            documents.write_json(file, dict(stored, evidence={}))
            self.assertEqual(self.review(), original)
            for bad in (
                dict(text="oops", attachments={"render_checked": False}),
                dict(endpoint_review=dict(original["endpoint_review"], source="wrong")),
            ):
                documents.write_json(
                    file, dict(stored, evidence=bad, checksum=models.digest(bad))
                )
                self.assertEqual(self.review(), original)
                self.assertEqual(json.loads(file.read_bytes()), stored)

    def test_proposals_stay_out_of_layout_graph(self):
        def wrong(row, pdf):
            proposal = dict(graph(row, proposed=True), raster_review="layout-v2")
            return dict(final=proposal)

        with patch.object(visual_index, "reviewers", return_value=(wrong, endpoints)):
            self.assertEqual(set(self.review()), {"endpoint_review"})
        self.assertFalse(self.files())

    def test_cache_and_reviewer_see_only_searchable_boxes(self):
        valid = [[str(i), i, 10, 20, 30] for i in range(257)]
        boxes = [["x" * 81, 0, 0, 0, 0]] + valid
        entered = []

        def examine(row, pdf):
            entered.append(copy.deepcopy(row))

        with patch.object(visual_index, "reviewers", return_value=(examine, examine)):
            self.assertEqual(self.review(dict(self.page, boxes=boxes)), {})
            self.assertEqual(self.review(dict(self.page, boxes=valid[:256])), {})
        self.assertEqual(len(entered), 2)
        self.assertEqual(entered[0]["ocr_boxes"], valid[:256])
        self.assertNotIn("text", entered[0])

    def test_native_and_unavailable_do_not_create_a_cache(self):
        with patch.object(visual_index, "reviewers", return_value=None) as methods:
            self.assertEqual(self.review(dict(self.page, native_content_only=True)), {})
            methods.assert_not_called()
            self.assertEqual(self.review(), {})
        self.assertFalse(self.files())

    def test_disable_ocr_and_native_text_skip_review_at_import(self):
        placeholder = self.root / "Colors.pptx"
        placeholder.write_bytes(b"synthetic")

        def simple(file, numbers):
            numbers.add(7)
            return {7: "Title"}

        with (
            patch.object(documents, "DATA", self.root),
            patch.object(documents, "pages", return_value=[self.page]),
            patch.object(documents, "page_graph", return_value=None) as baseline,
            patch.object(documents, "native_link_pages", return_value={}),
            patch.object(documents, "visible_titles", side_effect=simple),
            patch.object(documents, "review_page") as measure,
        ):
            documents.build(placeholder, lexical=True)
            baseline.assert_not_called()
            row = package_model.snapshot(self.root)["slides"][0]
            self.assertTrue(row["native_content_only"])
            self.assertIsNone(pipe.endpoint_evidence(row))
            documents.build(self.pdf, lexical=True, no_ocr=True)
            measure.assert_not_called()

    def test_stage_failure_preserves_other_evidence_retries_next_import(self):
        bad = Mock(side_effect=OSError("Dependency unavailable"))
        for methods, retained in [
            ((layout, bad), {"connections"}),
            ((bad, endpoints), {"endpoint_review"}),
            ((bad, bad), set()),
        ]:
            with patch.object(visual_index, "reviewers", return_value=methods):
                self.assertEqual(set(self.review()), retained)
                self.assertFalse(self.files())
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            self.assertEqual(set(self.review()), {"connections", "endpoint_review"})
            self.assertEqual(len(self.files()), 1)

    def test_reviewer_identity_and_graph_failures_never_cached(self):
        for mutation in [
            dict(page=2),
            dict(revision="different"),
            dict(source="wrong"),
            dict(version=2),
            dict(nodes=[]),
            dict(nodes=[dict(id="0"), dict(id="0")]),
        ]:
            with self.subTest(mutation=mutation):

                def invalid(row, pdf):
                    return dict(
                        endpoint_review=dict(graph(row, proposed=True), **mutation)
                    )

                with patch.object(
                    visual_index, "reviewers", return_value=(layout, invalid)
                ):
                    self.assertEqual(set(self.review()), {"connections"})
                    self.assertFalse(self.files())

    def test_layout_pruning_is_authoritative_even_when_empty(self):
        def empty(row, pdf):
            return dict(baseline=graph(row), final=dict(graph(row), paths=[]))

        for initial in ({}, dict(connections=graph(self.page))):
            with patch.object(
                visual_index, "reviewers", return_value=(empty, endpoints)
            ):
                row = dict(self.page, **initial)
                row.update(self.review(row))
                snapshot = self.snapshot(row)
            slide = snapshot["slides"][0]
            with (
                patch.object(pipe, "measure_connectors") as retrace,
                patch.object(pipe, "photo_routes") as discover,
            ):
                tools = pipe.PageTools(
                    snapshot, slide, pipe.Pipe.Valves(), "", None, None, []
                )
                self.assertEqual(tools.measured(None), ([], []))
                retrace.assert_not_called()
                discover.assert_not_called()
            self.assertEqual(slide["connections"]["paths"], [])

    def test_inline_and_folder_snapshot_preserve_exact_identity(self):
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            row = dict(self.page, **self.review())
        folder = self.root / "folder"
        folder.mkdir()
        for target in (None, folder):
            item = self.snapshot(row, target)["slides"][0]
            self.assertEqual(pipe.endpoint_evidence(item), row["endpoint_review"])
            for field, value in [
                ("page", 2),
                ("revision", "invalid"),
                ("source", "invalid"),
            ]:
                altered = dict(
                    row, endpoint_review=dict(row["endpoint_review"], **{field: value})
                )
                self.assertNotIn(
                    "endpoint_review", self.snapshot(altered, target)["slides"][0]
                )
                self.assertIsNone(pipe.endpoint_evidence(dict(item, **{field: value})))
            self.assertIsNone(
                pipe.endpoint_evidence(dict(item, native_content_only=True))
            )
        self.pdf.write_bytes(b"new PDF bytes")
        self.assertNotIn("endpoint_review", self.snapshot(row)["slides"][0])

    def test_queries_and_guard_do_not_certify_proposals_or_alternative_captions(self):
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            snapshot = self.snapshot(dict(self.page, **self.review()))
        rows = snapshot["slides"]
        (row,) = rows
        self.assertEqual(pipe.attachment_records(row, include_leads=True), [])
        for label in ("Jade", "Jaded", "Jasper"):
            args = pipe.ConnectionQuery(label=label, other="Sage")
            result = pipe.DocumentTools(rows, None).connections(rows, args)
            self.assertFalse(result["pages"])
            self.assertEqual(result["unverified"][0]["route"], "proposed")
            self.assertIn(label, result["unverified"][0]["A"])
            self.assertIn("No indexed path", pipe.links_report(rows, label + " | Sage"))
        app = pipe.Pipe()
        app.valves.EVIDENCE_MODE = "Strict"
        for a, b in [("Almond", "Berry"), ("Jade", "Sage"), ("Jaded", "Sage")]:
            query = f"Colors.pptx slide 7 does {a} connect to {b}?"
            self.assertEqual(pipe.attachment_answer(rows, query, snapshot), "")
            with patch.object(pipe, "load_library", AsyncMock(return_value=snapshot)):
                reply = asyncio.run(app._answer({}, query, {}, None, None))
            self.assertIn("Unverified connection", reply)
            self.assertIn("0 explicit attachments", reply)
        tools = pipe.PageTools(snapshot, row, app.valves, "Jade", None, None, [])
        with Image.new("RGB", (720, 360), "white") as image:
            _, note, facts = tools.connection_detail(
                image, pipe.PathQuery(focus="Jade"), None, 800
            )
            self.assertIn('"route": "proposed"', note)
            self.assertEqual(facts, {})

    def test_auto_mode_does_not_shortcut_to_a_verified_relationship(self):
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            snapshot = self.snapshot(dict(self.page, **self.review()))
        app = pipe.Pipe()
        app.valves.EVIDENCE_MODE = "Auto"
        app.valves.VISION_MODEL = ""
        for a, b in [("Almond", "Berry"), ("Jade", "Sage")]:
            query = f"Colors.pptx slide 7 does {a} connect to {b}?"
            with (
                patch.object(pipe, "load_library", AsyncMock(return_value=snapshot)),
                patch.object(
                    pipe, "attachment_answer", wraps=pipe.attachment_answer
                ) as direct,
            ):
                reply = asyncio.run(app._answer({}, query, {}, None, None))
            self.assertEqual(direct.call_args.args[0], [])
            self.assertIn("VISION_MODEL", reply)

    def test_auto_expands_only_for_a_current_reviewed_path(self):
        with patch.object(visual_index, "reviewers", return_value=(layout, endpoints)):
            snapshot = self.snapshot(dict(self.page, **self.review()))
        (row,) = snapshot["slides"]
        graph = row["connections"]
        for current, expected in (
            (graph, True),
            (dict(graph, revision="old"), False),
            (dict(graph, page=2), False),
            (dict(graph, raster_review="old"), False),
            (dict(graph, paths=[]), False),
            (None, False),
        ):
            with self.subTest(current=current):
                item = dict(row, connections=current)
                tools = pipe.PageTools(
                    snapshot,
                    item,
                    pipe.Pipe.Valves(),
                    "where does Jade point?",
                    None,
                    None,
                    [],
                )
                self.assertEqual(tools.enhanced, expected)
                self.assertEqual("inspect_label" in tools.available, expected)
                self.assertEqual(
                    "inspect_connection_detail" in tools.available, expected
                )
                self.assertIn("inspect_region", tools.available)
                self.assertIn("trace_connections", tools.available)
                self.assertEqual(
                    "endpoint_closeups"
                    in pipe.DocumentTools([item], None).results([item])[0],
                    expected,
                )

    def test_extra_only_slide_keeps_both_kinds_of_ocr_hint_separate(self):
        for proposed in (False, True):
            extra = graph(dict(self.page, source=self.source), proposed=proposed)
            snapshot = self.snapshot(dict(self.page, endpoint_review=extra))
            (row,) = snapshot["slides"]
            self.assertIsNone(pipe.connection_graph(row))
            self.assertFalse(pipe.attachment_records(row))
            query = pipe.ConnectionQuery(label="Jasper")
            results = pipe.DocumentTools([row], None).connections([row], query)
            self.assertEqual(results["pages"], [])
            self.assertEqual(
                results["unverified"][0]["route"],
                "proposed" if proposed else "measured",
            )
            for mode in ("Auto", "Strict", "Standard"):
                options = pipe.Pipe.Valves(EVIDENCE_MODE=mode)
                tools = pipe.PageTools(snapshot, row, options, "", None, None, [])
                self.assertEqual(
                    "inspect_connection_detail" in tools.available, mode == "Strict"
                )
                self.assertNotIn("inspect_attachments", tools.available)


if __name__ == "__main__":
    unittest.main()
