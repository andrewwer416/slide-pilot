"""Page-bound tools, with the original pixels as the coordinate system."""

import hashlib
import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from slide_core import render_pdf


@dataclass
class Page:
    label: str
    source: bytes
    number: int = 1
    text: str = ""

    @property
    def digest(self):
        return hashlib.sha256(self.source).hexdigest()

    def render(self, width=2400, rect=None):
        if self.source.startswith(b"%PDF-"):
            return render_pdf(self.source, self.number, width, rect)
        import io

        with Image.open(io.BytesIO(self.source)) as pic:
            if pic.width * pic.height > 40000000:
                raise ValueError("Image exceeds 40 MP")
            if rect is not None:
                pic = pic.crop(
                    tuple(round(v * s) for v, s in zip(rect, pic.size * 2, strict=True))
                )
            pic.thumbnail((width, width), Image.Resampling.LANCZOS)
            return pic.convert("RGB")


def indexed(cache: Path, deck: str, slide: int):
    import json

    rows = json.loads((cache / "index.json").read_bytes())["slides"]
    (row,) = [r for r in rows if r["deck"] == deck and r["slide"] == slide]
    p = (cache / row["path"]).resolve()
    if not p.is_relative_to(cache.resolve()):
        raise ValueError("Unexpected cache path")
    pdf = p.read_bytes()
    page = Page(f"{deck} · slide {slide}", pdf, row["page"], row.get("native", ""))
    if row.get("source") and row["source"] != page.digest:
        raise ValueError("Stale PDF")
    return page


class Workspace:
    """One original, a gallery of named views and optional stateful Python."""

    def __init__(self, page, allow_python=True):
        self.page = page
        self.allow_python = allow_python
        self.original = page.render()
        self.gallery = [self.original]
        self.rectangles = [(0.0, 0.0, 1.0, 1.0)]
        self.kernel = None
        self.stack = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def view(self, n):
        if type(n) is not int or not 0 <= n < len(self.gallery):
            raise ValueError("View not found. View 0 is the original page.")
        return self.gallery[n]

    def register(self, image, box=None):
        if len(self.gallery) >= 48:
            raise ValueError("Gallery full. Recall earlier views.")
        self.gallery.append(image)
        self.rectangles.append(box)
        return len(self.gallery) - 1

    def crop(self, left, top, right, bottom, view=0):
        """Look inside any view, retaining original page coordinates on nested crops."""
        src = self.view(view)
        edges = (left, top, right, bottom)
        if not all(type(x) in (int, float) and math.isfinite(x) for x in edges) or not (
            0 <= left < right <= 100 and 0 <= top < bottom <= 100
        ):
            raise ValueError(
                "Expected percentages, 0 <= left < right <= 100 and 0 <= top < bottom <= 100"
            )
        box = self.rectangles[view]
        if box is None:
            points = tuple(
                round(x * s / 100) for x, s in zip(edges, src.size * 2, strict=True)
            )
            if points[0] >= points[2] or points[1] >= points[3]:
                raise ValueError("Empty crop")
            image = src.crop(points)
        else:
            a, b, r, d = box
            box = tuple(
                origin + size * v / 100
                for origin, size, v in zip(
                    (a, b) * 2, (r - a, d - b) * 2, edges, strict=True
                )
            )
            if min(box[2] - box[0], box[3] - box[1]) < 0.01:
                raise ValueError("Region is smaller than 1% of the page.")
            image = self.page.render(1440, box)
        return self.register(image, box)

    def run_python(self, code, view=0):
        if not self.allow_python:
            raise ValueError("Python is unavailable")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Supply a Python cell")
        selected = self.view(view)
        from .kernel import Kernel

        if self.kernel is None:
            self.kernel = self.stack.enter_context(Kernel(self.original))
        try:
            msg, images = self.kernel.run(code, view=selected if view else None)
        except (RuntimeError, OSError, TimeoutError):
            self.kernel = None
            raise
        return msg, [self.register(i) for i in images]

    def describe(self, n):
        w, h = self.view(n).size
        box = self.rectangles[n]
        info = (
            "Python output"
            if box is None
            else "page % " + str([round(t * 100, 2) for t in box])
        )
        return f"View {n} ({w}x{h}, {info})"
