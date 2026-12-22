"""Host binding for Slide Pilot's packaged chat Function.

The caller controls the permitted model. The backend is the existing WebUI
chat function, with the same request and authenticated user as ordinary reads.
No document endpoint or user-provided notebook is required.
"""

import asyncio
import hashlib
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

from .backend import Session
from .gateway import ReaderError
from .process import process
from .report import answer
from .scope import request as question_type


def eligible(question):
    return question_type(question) in ("assignments", "photos", "lookup", "network")


class _Client:
    """Relay structured visual observations to the calling WebUI event loop."""

    def __init__(self, loop, deadline, generate, stopped):
        self.loop = loop
        self.deadline = deadline
        self.generate = generate
        self.stopped = stopped

    def ask(self, payload, grammar, stage):
        remaining = min(210, self.deadline - self.loop.time())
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
    if document_tools == "Off":
        return list(candidates), "Ranked slides"
    if len(allowed) <= 36:
        return list(allowed), "Visible slides in scope"
    return list(candidates), "Ranked slides in a larger library"


def _pages(rows, source, page_type):
    data = {}
    budget = 256 * 1024 * 1024
    for row in rows:
        key = row["source"]
        if key not in data:
            raw = source(row)
            if isinstance(raw, Path):
                size = raw.stat().st_size
                if size > budget:
                    raise ReaderError(
                        "The selected PDFs exceed 256 MiB. Specify one deck and slide, or split a large PDF."
                    )
                with raw.open("rb") as pdf:
                    raw = pdf.read(size + 1)
            if (
                not isinstance(raw, bytes)
                or len(raw) > budget
                or not raw.startswith(b"%PDF-")
            ):
                raise ReaderError(
                    "The selected file is not a complete PDF. Republish the library."
                )
            if hashlib.sha256(raw).hexdigest() != key:
                raise ReaderError(
                    "The PDF digest does not match the library index. Republish the library."
                )
            budget -= len(raw)
            data[key] = raw
        yield page_type(row["deck"], data[key], row["page"])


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
    reading,
    pinned=False,
):
    """Choose one page within scope, read its diagram and return a fixed table."""
    from .locator import SelectionError, select, views

    loop = asyncio.get_running_loop()
    stopped = threading.Event()

    def client():
        return Session(profile, model, _Client(loop, deadline, generate, stopped))

    def calculate():
        with reading:
            if stopped.is_set() or loop.time() >= deadline:
                raise TimeoutError("Canceled")
            if not rows:
                raise SelectionError(
                    "No candidate slides in the requested scope. Include the filename and slide number."
                )
            pages = list(_pages(rows, source, page_type))
            selector = client()
            if pinned:
                if len(pages) != 1:
                    raise ReaderError("Select one slide.")
                i = 0
            elif len(pages) == 1:
                i = views(selector, pages, question)
                if i is None:
                    raise SelectionError(
                        "I could not confirm the topic of this slide. Specify a slide number to inspect it directly."
                    )
            else:
                i = select(selector, pages, question, [r["slide"] for r in rows])
            session = client()
            result = process(pages[i], question, session)
            result.update(slide=rows[i]["slide"])
            count = len(selector.calls) + len(session.calls)
            links = sum(r["b"] is not None for r in result.get("rows", []))
            text = answer(result)
            if (
                not result.get("rows")
                and not result.get("picture_map")
                and result["state"] != "no_links"
            ):
                text = "The reader could not establish the requested relationships. No guesses were added."

            def units(n, noun):
                return f"{n} {noun}" + ("" if n == 1 else "s")

            return text, " · ".join(
                [
                    units(len(pages), "slide"),
                    units(count, "visual observation"),
                    units(links, "measured pair"),
                ]
            )

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(calculate), max(0, deadline - loop.time())
        )
    finally:
        stopped.set()
