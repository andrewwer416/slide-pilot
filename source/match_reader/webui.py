"""Optional host binding for Slide Pilot's packaged chat Function.

The caller controls the permitted model. The backend is the existing WebUI
chat function, with the same request and authenticated user as ordinary reads.
No document endpoint or user-provided notebook is required.
"""

import asyncio
import hashlib
import io
import json
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

from .backend import Session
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

    def open(self, req, timeout):
        remaining = min(timeout, self.deadline - self.loop.time())
        if remaining <= 0 or self.stopped.is_set():
            raise TimeoutError("Diagram read canceled")
        body = json.loads(req.data)
        body["stream"] = False
        future = asyncio.run_coroutine_threadsafe(self.generate(body), self.loop)
        try:
            data = future.result(remaining)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError("Diagram reader timed out") from None
        if not isinstance(data, dict) or not data.get("choices"):
            raise ValueError("The model did not return a completion.")
        # Keep just the bounded text observation. Never log provider metadata.
        choice = data["choices"][0]
        obj = dict(
            choices=[
                dict(
                    message=dict(content=choice["message"]["content"]),
                    finish_reason=choice.get("finish_reason", "stop"),
                )
            ]
        )
        return io.BytesIO(json.dumps(obj).encode())


def detect_reader(model, default):
    name = model.casefold()
    if "inkling" in name:
        return "inkling"
    if "glimmer" in name or "muse" in name:
        return "muse"
    if default in ("inkling", "muse"):
        return default
    raise ValueError("Configure a reader profile for the selected visual model.")


def shortlist(allowed, candidates, *, pinned, document_tools):
    """Only the app supplies eligible pages. Retain original pins and scope."""
    if pinned:
        if len(candidates) != 1:
            raise ValueError("Select one slide.")
        return list(candidates), "Pinned slide"
    if document_tools == "Off":
        return list(candidates), "Ranked slides"
    if len(allowed) <= 36:
        return list(allowed), "Visible slides in scope"
    return list(candidates), "Ranked slides in a larger library"


def _pages(rows, source):
    from slide_lab.workspace import Page

    data = {}
    budget = 256 * 1024 * 1024
    for row in rows:
        key = row["source"]
        if key not in data:
            raw = source(row)
            if isinstance(raw, Path):
                if raw.stat().st_size > budget:
                    raise ValueError("Indexed PDF too large")
                raw = raw.read_bytes()
            if (
                not isinstance(raw, bytes)
                or len(raw) > budget
                or not raw.startswith(b"%PDF-")
            ):
                raise ValueError("Expected a bounded indexed PDF")
            if hashlib.sha256(raw).hexdigest() != key:
                raise ValueError("Indexed PDF differs from the selected slide")
            budget -= len(raw)
            data[key] = raw
        yield Page(row["deck"], data[key], row["page"])


async def respond(
    source,
    rows,
    question,
    model,
    generate,
    deadline,
    *,
    profile,
    protocol,
    pinned=False,
):
    """Choose one page within scope, read its diagram and return a fixed table."""
    from .locator import SelectionError, select, views
    from .service import reading

    loop = asyncio.get_running_loop()
    stopped = threading.Event()

    def client():
        session = Session(detect_reader(model, profile), model=model, protocol=protocol)
        session.client = _Client(loop, deadline, generate, stopped)
        return session

    def calculate():
        with reading:
            if stopped.is_set():
                raise TimeoutError("Canceled")
            if not rows:
                raise SelectionError(
                    "No candidate slides in the requested scope. Include the filename and slide number."
                )
            pages = list(_pages(rows, source))
            selector = client()
            if pinned:
                if len(pages) != 1:
                    raise ValueError("Select one slide.")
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
