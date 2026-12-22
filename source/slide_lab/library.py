"""Open a local image, PDF or visible presentation slide for the visual workspace.

PowerPoint conversion uses the project's local visual image and private tmpfs.
Only the requested document bytes enter the converter. No host paths or model
code are passed to it. PDFs and raster images use the local pilot renderers.
"""

import hashlib
import io
import json
import os
import subprocess
import threading
from pathlib import Path

from PIL import Image

from .workspace import Page

_LIMIT = 128 * 1024 * 1024
_CONTAINER = "localhost/slide-pilot:visual-v1"
_FORMATS = ("JPEG", "PNG", "BMP", "WEBP", "TIFF", "GIF")

# Use the same presentation-order and visible-slide logic as slide packaging.
# All paths refer to private temporary storage inside this single container.
_CONVERT = r"""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,"/pilot")
from documents import visible_numbers,export

request=int(sys.argv[1])
source=Path("/tmp/source.pptx")
source.write_bytes(sys.stdin.buffer.read(int(sys.argv[3])))
try:
    numbers=visible_numbers(source)
except Exception:
    raise SystemExit(65)
pdf=b""
if request in numbers:
    try:
        path,_=export(source,source.parent,numbers)
        if path.stat().st_size>int(sys.argv[2]):
            raise SystemExit(67)
        pdf=path.read_bytes()
    except Exception:
        raise SystemExit(66)
header=json.dumps([numbers,len(pdf),hashlib.sha256(pdf).hexdigest()]).encode("ascii")
sys.stdout.buffer.write(header+b"\n")
sys.stdout.buffer.flush()
for offset in range(0,len(pdf),65536):
    sys.stdout.buffer.write(pdf[offset:offset+65536])
    sys.stdout.buffer.flush()
    if sys.stdin.buffer.read(1)!=b"+":
        raise SystemExit(68)
"""


def _convert(payload: bytes, slide: int):
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        raise RuntimeError(
            "PowerPoint input requires a local rootless Podman user. You can also export a PDF."
        )
    command = [
        "podman",
        "--remote=false",
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--http-proxy=false",
        "--no-hosts",
        "--user=10001:10001",
        "--read-only",
        "--read-only-tmpfs=false",
        "--image-volume=ignore",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs=/tmp:rw,nodev,nosuid,noexec,notmpcopyup,size=512m,mode=1777",
        "--workdir=/tmp",
        "--memory=1g",
        "--memory-swap=1g",
        "--pids-limit=96",
        "--timeout=90",
        "--stop-timeout=0",
        "--ulimit=core=0:0",
        "--ulimit=cpu=90:90",
        "--entrypoint=/usr/bin/env",
        _CONTAINER,
        "-i",
        "PATH=/opt/slide-pilot/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME=/tmp",
        "LANG=C.UTF-8",
        "OPENBLAS_NUM_THREADS=1",
        "OMP_NUM_THREADS=1",
        "PPTX_TIMEOUT_SECONDS=80",
        "/opt/slide-pilot/bin/python",
        "-I",
        "-B",
        "-c",
        _CONVERT,
        str(slide),
        str(_LIMIT),
        str(len(payload)),
    ]
    try:
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            deadline = threading.Timer(100, process.kill)
            deadline.daemon = True
            deadline.start()
            try:
                try:
                    answer = _exchange(process, payload)
                    process.stdin.close()
                except BrokenPipeError:
                    answer = None
                status = process.wait()
            finally:
                deadline.cancel()
    except FileNotFoundError as e:
        raise RuntimeError(
            "PowerPoint input requires rootless Podman. Export a PDF or install Podman."
        ) from e
    if status == 65:
        raise ValueError(
            "Could not read the PowerPoint slide list. Check for corruption or encryption."
        )
    if status == 66:
        raise RuntimeError(
            "LibreOffice did not render the presentation. Try an exported PDF."
        )
    if status == 67:
        raise ValueError("Rendered PDF exceeds 128 MiB")
    if status:
        raise RuntimeError(
            f"Local PowerPoint converter exited with status {status}. Check rootless Podman and the local {_CONTAINER} image with LibreOffice."
        )
    if answer is None:
        raise RuntimeError("Incomplete response from the PowerPoint converter")
    return answer


def _exchange(process, payload):
    # Acknowledge each binary block. Large single writes can exceed the
    # buffer of a container attach session, even when the caller is reading.
    process.stdin.write(payload)
    process.stdin.flush()
    line = process.stdout.readline(1024 * 1024 + 1)
    if not line:
        return None
    if not line.endswith(b"\n") or len(line) > 1024 * 1024:
        raise RuntimeError("Invalid PowerPoint converter header")
    numbers, length, digest = json.loads(line)
    if type(length) is not int or not 0 <= length <= _LIMIT:
        raise RuntimeError("Invalid PowerPoint output size")
    if (
        not isinstance(numbers, list)
        or not all(type(n) is int and n >= 1 for n in numbers)
        or numbers != sorted(set(numbers))
    ):
        raise RuntimeError("Invalid presentation slide list")
    pdf = bytearray()
    for offset in range(0, length, 65536):
        size = min(65536, length - offset)
        chunk = process.stdout.read(size)
        if len(chunk) != size:
            raise RuntimeError("Incomplete PDF block from the PowerPoint converter")
        pdf.extend(chunk)
        process.stdin.write(b"+")
        process.stdin.flush()
    if hashlib.sha256(pdf).hexdigest() != digest:
        raise RuntimeError("PowerPoint conversion returned an incomplete PDF")
    return numbers, bytes(pdf)


def _pdf(raw: bytes, page: int | None = None, expected: int | None = None):
    if not raw.startswith(b"%PDF-"):
        raise ValueError("Expected PDF data")
    try:
        import pypdfium2 as pdfium
    except (ImportError, OSError) as e:
        raise RuntimeError(
            "Install pypdfium2 in the slide reader environment for PDF and PowerPoint files."
        ) from e
    # Share the PDFium lock used by slide_core.render_pdf.
    lock = vars(pdfium).setdefault("_slide_pilot_render_lock", threading.Lock())
    try:
        with lock, pdfium.PdfDocument(raw) as document:
            total = len(document)
            if expected is not None and total != expected:
                raise ValueError(
                    "Rendered page count differs from visible slide count. Check an exported PDF."
                )
            if page is None:
                return total, ""
            if not 1 <= page <= total:
                raise ValueError(f"PDF page {page} does not exist")
            current = document[page - 1]
            try:
                textpage = current.get_textpage()
                try:
                    text = textpage.get_text_bounded().strip()
                finally:
                    textpage.close()
            finally:
                current.close()
            return total, text
    except pdfium.PdfiumError as e:
        raise ValueError(
            "Cannot read this PDF. Check for corruption or encryption."
        ) from e


def _source(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Expected a local file at {path}")
    with path.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("The slide reader accepts files up to 128 MiB")
    if path.suffix.lower() == ".pptx":
        return path.name, raw, "pptx"
    if raw.startswith(b"%PDF-") or path.suffix.lower() == ".pdf":
        return path.name, raw, "pdf"
    try:
        with Image.open(io.BytesIO(raw), formats=_FORMATS) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Image exceeds 40 MP")
            image.verify()
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError(
            "Expected a PowerPoint .pptx, PDF, JPEG, PNG, WebP, BMP, TIFF or GIF image."
        ) from e
    return path.name, raw, "image"


def catalog(path: Path) -> list[int]:
    """Return visible original slide numbers, PDF page numbers, or [1] for images."""
    _, raw, kind = _source(path)
    if kind == "pptx":
        return _convert(raw, 0)[0]
    if kind == "pdf":
        return list(range(1, _pdf(raw)[0] + 1))
    return [1]


def load(path: Path, slide: int = 1) -> Page:
    """Return the requested one-based page. Never substitute a hidden slide."""
    if type(slide) is not int or slide < 1:
        raise ValueError("Use a positive, one-based slide or page number")
    name, raw, kind = _source(path)
    if kind == "pptx":
        visible, pdf = _convert(raw, slide)
        if slide not in visible:
            raise ValueError(f"Slide {slide} is hidden or missing in {name}")
        page = visible.index(slide) + 1
        _, text = _pdf(pdf, page, expected=len(visible))
        return Page(f"{name} · slide {slide}", pdf, page, text)
    if kind == "pdf":
        _, text = _pdf(raw, slide)
        return Page(f"{name} · page {slide}", raw, slide, text)
    if slide != 1:
        raise ValueError("An image has only one page")
    return Page(name, raw)
