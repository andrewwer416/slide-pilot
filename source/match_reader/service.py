"""Bindings for interactive clients. Only the operator selects a server or files."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore

from . import locator
from .backend import Session
from .process import process

# A single process can serve multiple WebUI users. Large image buffers and
# GPU requests have the lifetime of a read, so queue concurrent requests.
reading = BoundedSemaphore(1)


def profile(reader):
    return "muse" if reader == "glimmer" else reader


@dataclass(frozen=True)
class Settings:
    reader: str
    url: str | None = None
    model: str | None = None
    protocol: str = "llama"

    def session(self):
        return Session(
            self.reader,
            self.url,
            self.model,
            os.environ.get("SLIDE_MATCH_TOKEN"),
            self.protocol,
        )

    @classmethod
    def configured(cls, reader=None):
        reader = reader or os.environ.get("SLIDE_MATCH_READER", "inkling")
        return cls(
            profile(reader),
            os.environ.get("SLIDE_MATCH_URL") or None,
            os.environ.get("SLIDE_MATCH_MODEL") or None,
            os.environ.get("SLIDE_MATCH_PROTOCOL", "llama"),
        )


def read_page(page, question, settings, *, observe=None):
    with reading:
        reader = settings.session()
        if observe is not None:
            reader.observe = observe
        return process(page, question, reader)


def select(shelf, document, question, settings, offset=0, *, observe=None):
    from slide_lab.workspace import Page

    if document not in shelf.sources:
        raise ValueError("Unknown document number")
    name, raw, _, visible = shelf.sources[document]
    if type(offset) is not int or not 0 <= offset < len(visible):
        raise ValueError("Choose a visible starting offset.")
    numbers = visible[offset : offset + 36]
    pages = [Page(name, raw, j + 1) for j in range(offset, offset + len(numbers))]
    with reading:
        reader = settings.session()
        if observe is not None:
            reader.observe = observe
        slot = locator.select(reader, pages, question, numbers)
    return numbers[slot], reader.calls


def reference(question):
    found = set(
        map(int, re.findall(r"\b(?:slide|page)\s*#?\s*(\d+)\b", question, re.I))
    )
    if len(found) > 1:
        raise ValueError("Choose one slide at a time.")
    return next(iter(found), None)


def read_path(file, slide, question, settings, *, observe=None):
    from slide_lab.library import load

    calls = []
    pin = reference(question)
    if pin is not None and slide is not None and pin != slide:
        raise ValueError("The question and slide number refer to different pages.")
    if slide is None:
        slide = pin
    if slide is None:
        from slide_lab.server import Shelf

        shelf = Shelf([Path(file)])
        try:
            if len(shelf.sources[1][3]) > 36:
                raise locator.SelectionError(
                    "This file has more than 36 pages. Specify one with --slide."
                )
            slide, calls = select(shelf, 1, question, settings, observe=observe)
            page = shelf.page(1, slide)
        finally:
            shelf.close()
    else:
        page = load(Path(file), slide)
    result = read_page(page, question, settings, observe=observe)
    if calls:
        result["selection"] = calls
    result["slide"] = slide
    result["source"] = Path(file).name
    return page, result
