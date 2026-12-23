"""Host binding for Slide Pilot's packaged chat Function.

The caller controls the permitted model. The backend is the existing WebUI
chat function, with the same request and authenticated user as ordinary reads.
No document endpoint or user-provided notebook is required.
"""

import asyncio
import threading
from concurrent.futures import TimeoutError as FutureTimeout

from .backend import Session
from .gateway import ReaderError
from .sources import Sources


class _Client:
    """Relay structured visual observations to the calling WebUI event loop."""

    def __init__(self, loop, deadline, generate, stopped):
        self.loop = loop
        self.deadline = deadline
        self.generate = generate
        self.stopped = stopped

    def ask(self, payload, grammar, stage):
        remaining = self.deadline - self.loop.time()
        if remaining <= 0 or self.stopped.is_set():
            raise TimeoutError("Diagram read canceled")
        future = asyncio.run_coroutine_threadsafe(
            self.generate(payload, grammar, stage), self.loop
        )
        try:
            return future.result(remaining)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError("Diagram reader timed out") from None


def shortlist(allowed, candidates, *, pinned, document_tools):
    """Only the app supplies eligible pages. Retain original pins and scope."""
    if pinned:
        if len(candidates) != 1:
            raise ReaderError("Select one slide.")
        return list(candidates), "Pinned slide"
    # Search and reranking ran on the index. Keep those results instead of
    # expanding a useful shortlist back to every PDF in a small library.
    if document_tools == "Off" or any(row.get("scores") for row in candidates):
        return list(candidates), "Ranked slides"
    if len(allowed) <= 36:
        return list(allowed), "Visible slides in scope"
    return list(candidates), "Ranked slides in a larger library"


async def respond(
    source,
    rows,
    question,
    model,
    generate,
    deadline,
    *,
    profile,
    page_type,
    render_preview,
    on_selected,
    reading,
    pinned=False,
):
    """Choose one page within scope, read its diagram and return a fixed table."""
    from .locator import SelectionError, select

    loop = asyncio.get_running_loop()
    stopped = threading.Event()

    def client():
        return Session(profile, model, _Client(loop, deadline, generate, stopped))

    def check_running():
        if stopped.is_set() or loop.time() >= deadline:
            raise TimeoutError("Canceled")

    def calculate():
        with reading:
            check_running()
            if not rows:
                raise SelectionError(
                    "No candidate slides in the requested scope. Include the filename and slide number."
                )
            sources = Sources(source, check_running)

            def preview(row, edge):
                with sources.open(row) as stream:
                    return render_preview(stream, row["page"], edge)

            selector = client()
            if pinned:
                if len(rows) != 1:
                    raise ReaderError("Select one slide.")
                selected = 0
            else:
                selected = select(selector, rows, question, preview)
            row = rows[selected]
            check_running()
            on_selected(row["slide"])

            # Only the chosen row crosses into diagram analysis. Preserve both
            # the visible slide number and its (possibly different) PDF page.
            from .process import process
            from .report import answer

            session = client()
            with sources.open(row) as stream:
                page = page_type(row["deck"], stream, row["page"], row["source"])
                # The measured words belong to this digest-checked page only.
                # They are internal crop proposals and never become a prompt.
                page.ocr_boxes = row.get("ocr_boxes")
                result = process(page, question, session)
            result.update(slide=row["slide"])
            count = len(selector.calls) + len(session.calls)
            links = [r for r in result.get("rows", []) if r["b"] is not None]
            fine = sum(r.get("stage") == "fine stroke" for r in links)
            text = answer(result)
            if (
                not result.get("rows")
                and not result.get("picture_map")
                and result["state"] != "no_links"
            ):
                text = "The reader could not establish the requested relationships. No guesses were added."

            def units(n, noun):
                return f"{n} {noun}" + ("" if n == 1 else "s")

            details = [
                units(len(rows), "candidate slide"),
                "1 slide analyzed",
                units(count, "visual observation"),
                units(len(links), "measured pair"),
            ]
            lines = result.get("lines", [])
            gradient = [row for row in lines if row.get("gradient")]
            if gradient:
                details.append(units(len(gradient), "label") + " on a gradient")
                near = sum(bool(row.get("approaches")) for row in gradient)
                if near:
                    details.append(f"{near} near incoming strokes")
            separated = sum(bool(row.get("separate")) for row in lines)
            corrected = sum(row.get("discovery") == "verified extent" for row in lines)
            if separated:
                details.append(units(separated, "caption") + " separated")
            if corrected:
                details.append(
                    units(corrected, "name") + " verified from the printed letters"
                )
            if fine:
                details.append(
                    units(fine, "pair")
                    + " verified by enlarged edges and stroke contrast"
                )
            return text, " · ".join(details)

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(calculate), max(0, deadline - loop.time())
        )
    finally:
        stopped.set()
