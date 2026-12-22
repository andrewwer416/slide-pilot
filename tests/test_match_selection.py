"""Slide selection must not preload the library or analyze unchosen pages."""

import asyncio
import hashlib
import io
import json
import tempfile
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw

from slide_core import render_pdf
from webui_match.reader import locator, sources, webui
from webui_match.reader.gateway import ReaderError


def write_pdf(path, padding=0):
    """Two real PDF pages and an unused sparse stream. No large test assets."""
    drawing = b"0 0 1 rg 10 15 160 65 re f"
    offsets = []
    with path.open("wb") as f:
        f.write(b"%PDF-1.4\n")
        for body in (
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources <<>> >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources <<>> /Contents 5 0 R >>",
            b"<< /Length %d >>\nstream\n" % len(drawing) + drawing + b"\nendstream",
        ):
            offsets.append(f.tell())
            f.write(b"%d 0 obj\n" % len(offsets) + body + b"\nendobj\n")
        offsets.append(f.tell())
        f.write(b"6 0 obj\n<< /Length %d >>\nstream\n" % padding)
        f.seek(padding, 1)
        f.write(b"\nendstream\nendobj\n")
        start = f.tell()
        f.write(b"xref\n0 7\n0000000000 65535 f \n")
        for position in offsets:
            f.write(b"%010d 00000 n \n" % position)
        f.write(b"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SourcesTests(unittest.TestCase):
    def test_digest_reads_in_bounded_chunks_and_rewinds(self):
        class Bounded(io.BytesIO):
            def read(self, size=-1):
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError(f"Unbounded PDF read {size}")
                return super().read(size)

        data = b"%PDF-" + b"X" * (2 * 1024 * 1024 + 13)
        stream = Bounded(data)
        sources._verify(stream, hashlib.sha256(data).hexdigest(), lambda: None)
        self.assertEqual(stream.tell(), 0)

    def test_hash_once_per_unchanged_file_and_reject_a_replacement(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "slides.pdf"
            row = {"source": write_pdf(file)}
            store = sources.Sources(lambda row: file, lambda: None)
            with patch.object(sources, "_verify", wraps=sources._verify) as verify:
                for _ in range(2):
                    with store.open(row) as handle:
                        self.assertEqual(handle.read(5), b"%PDF-")
                    self.assertTrue(handle.closed)
                verify.assert_called_once()
                changed = file.with_suffix(".new")
                changed.write_bytes(file.read_bytes().replace(b"0 0 1 rg", b"1 0 0 rg"))
                changed.replace(file)
                with self.assertRaisesRegex(ReaderError, "digest"), store.open(row):
                    self.fail("A changed PDF reached the reader")
                self.assertEqual(verify.call_count, 2)

    def test_halt_during_verification_and_reject_changes_during_a_read(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "slides.pdf"
            row = {"source": write_pdf(file)}
            checks = iter([True, False])

            def check():
                if not next(checks):
                    raise TimeoutError

            store = sources.Sources(lambda row: file, check)
            with self.assertRaises(TimeoutError), store.open(row):
                self.fail("Read proceeded after cancellation")
            self.assertFalse(store.verified)
            store = sources.Sources(lambda row: file, lambda: None)
            with self.assertRaisesRegex(ReaderError, "changed"), store.open(row) as f:
                with file.open("ab") as out:
                    out.write(b"\n")
            self.assertTrue(f.closed)


@unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
class SelectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.events = []
        self.files = {}
        self.handles = []

    def row(self, deck, page, slide, padding=0):
        path = self.folder / deck
        digest = write_pdf(path, padding)
        self.files[deck] = path
        return dict(deck=deck, source=digest, page=page, slide=slide)

    async def run_read(self, rows, *, pinned=False, answer=2):
        from webui_match.reader import process as diagram

        def source(row):
            self.events.append(("open", row["deck"]))
            return self.files[row["deck"]]

        def preview(stream, page, edge):
            self.assertLessEqual(edge, 736)
            self.handles.append(stream)
            self.events.append(("preview", page))
            return render_pdf(stream, page, edge)

        async def gateway(payload, grammar, stage):
            self.assertEqual(stage, "select")
            self.assertTrue(all(handle.closed for handle in self.handles))
            self.events.append(("select", answer))
            return json.dumps({"view": answer})

        def page_type(label, stream, number, digest):
            self.assertEqual(self.events[-2][0], "chosen")
            self.assertTrue(stream.seekable())
            self.handles.append(stream)
            return SimpleNamespace(
                label=label, source=stream, number=number, digest=digest
            )

        def process(page, question, session):
            self.events.append(("analyze", page.number))
            with render_pdf(page.source, page.number, 1680) as image:
                self.assertEqual(image.getpixel((840, 420)), (0, 0, 255))
            return dict(state="no_links", source=page.label, page=page.number, rows=[])

        with patch.object(diagram, "process", process):
            return await webui.respond(
                source,
                rows,
                "Match the trees to locations",
                "vision",
                gateway,
                asyncio.get_running_loop().time() + 60,
                profile="muse",
                page_type=page_type,
                render_preview=preview,
                on_selected=lambda slide: self.events.append(("chosen", slide)),
                reading=threading.BoundedSemaphore(1),
                pinned=pinned,
            )

    async def test_pinned_large_pdf_no_previews_and_correct_visible_number(self):
        target = self.row("Large.pdf", 2, 7, 257 * 1024 * 1024)
        self.assertGreater(self.files["Large.pdf"].stat().st_size, 256 * 1024 * 1024)
        unrelated = {"deck": "NeverOpen.pdf", "page": 1, "slide": 2, "source": "0" * 64}
        shortlist, _ = webui.shortlist(
            [unrelated, target], [target], pinned=True, document_tools="Auto"
        )
        output, _ = await self.run_read(shortlist, pinned=True)
        self.assertIn("**Large.pdf** · 7", output)
        self.assertEqual(
            self.events, [("chosen", 7), ("open", "Large.pdf"), ("analyze", 2)]
        )
        self.assertTrue(all(handle.closed for handle in self.handles))

    async def test_previews_across_large_documents_reach_only_the_selected_page(self):
        a = self.row("A.pdf", 1, 1, 129 * 1024 * 1024)
        b = self.row("B.pdf", 2, 8, 130 * 1024 * 1024)
        self.assertGreater(
            sum(path.stat().st_size for path in self.files.values()), 256 * 1024 * 1024
        )
        with patch.object(sources, "_verify", wraps=sources._verify) as verify:
            output, effort = await self.run_read([a, b])
            self.assertEqual(verify.call_count, 2)
        self.assertIn("**B.pdf** · 8", output)
        self.assertIn("1 slide analyzed", effort)
        self.assertEqual(
            self.events,
            [
                ("open", "A.pdf"),
                ("preview", 1),
                ("open", "B.pdf"),
                ("preview", 2),
                ("select", 2),
                ("chosen", 8),
                ("open", "B.pdf"),
                ("analyze", 2),
            ],
        )
        self.assertTrue(all(handle.closed for handle in self.handles))

    async def test_ranked_hits_do_not_expand_into_unrelated_files(self):
        hit = dict(self.row("B.pdf", 2, 5), scores={"bm25": 1})
        other = {"deck": "NeverOpen.pdf", "page": 1, "slide": 1, "source": "0" * 64}
        rows, _ = webui.shortlist(
            [other, hit], [hit], pinned=False, document_tools="Auto"
        )
        await self.run_read(rows, answer=1)
        self.assertNotIn(("open", "NeverOpen.pdf"), self.events)

    async def test_no_guess_when_selection_is_empty_or_out_of_range(self):
        row = self.row("B.pdf", 2, 5)
        for answer in (0, 99):
            with self.subTest(answer=answer), self.assertRaises(locator.SelectionError):
                await self.run_read([row], answer=answer)
        self.assertFalse(any(kind in ("analyze", "chosen") for kind, _ in self.events))

    def test_parallel_revisions_are_still_ambiguous(self):
        def preview(row, edge):
            image = Image.new("RGB", (edge, edge // 2), "white")
            ImageDraw.Draw(image).rectangle((12, 20, 300, 153), fill="black")
            return image

        session = SimpleNamespace(ask=lambda *args: '{"view":1}')
        with self.assertRaisesRegex(locator.SelectionError, "parallel versions"):
            locator.select(
                session, [{"slide": 3}, {"slide": 8}], "Match the labels", preview
            )
