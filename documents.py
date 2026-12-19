"""Render trusted decks and retain visual provenance. Local single-writer pilot."""

import csv
import hashlib
import io
import json
import os
import posixpath
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pypdfium2 as pdfium
from PIL import Image

import models
from slide_core import render_pdf

DATA = Path(os.environ.get("SLIDE_DATA", "data")).resolve()


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def write_json(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode())


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_pdf(source, staged):
    """Stream into a private staging location on the destination filesystem."""
    with source.open("rb") as infile, staged.open("xb") as outfile:
        os.fchmod(outfile.fileno(), 0o600)
        shutil.copyfileobj(infile, outfile, length=1024 * 1024)


def slide_title(root):
    """Read designated PowerPoint title placeholders, excluding hidden shapes."""
    for shape in root.findall(".//{*}sp"):
        placeholder = shape.find("./{*}nvSpPr/{*}nvPr/{*}ph")
        if placeholder is None or placeholder.get("type") not in ("title", "ctrTitle"):
            continue
        props = shape.find("./{*}nvSpPr/{*}cNvPr")
        if props is not None and props.get("hidden", "0").lower() in (
            "1",
            "true",
            "on",
        ):
            continue
        lines = [
            "".join(
                "\n" if e.tag.endswith("}br") else e.text or ""
                for e in para.iter()
                if e.tag.endswith(("}br", "}t"))
            )
            for para in shape.findall("./{*}txBody/{*}p")
        ]
        title = " ".join(" ".join(lines).split())
        if title:
            return title
    return ""


def visible_titles(pptx):
    """Map original visible slide numbers to titles in presentation order."""
    visible = {}
    with ZipFile(pptx) as z:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        rels = ET.fromstring(z.read("ppt/_rels/presentation.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        for n, slide in enumerate(pres.findall("./{*}sldIdLst/{*}sldId"), 1):
            rid = next(v for k, v in slide.attrib.items() if k.endswith("}id"))
            path = posixpath.normpath(posixpath.join("ppt", targets[rid])).lstrip("/")
            root = ET.fromstring(z.read(path))
            if root.get("show", "1").lower() not in ("0", "false", "off"):
                visible[n] = slide_title(root)
    return visible


def visible_numbers(pptx):
    return list(visible_titles(pptx))


def export(source, tmp, numbers=None):
    if source.suffix.lower() == ".pdf":
        return source, None
    if numbers is None:
        numbers = visible_numbers(source)
    exe = os.getenv("SOFFICE") or shutil.which("soffice") or shutil.which("libreoffice")
    if not exe:
        raise ValueError(
            "Set SOFFICE to the LibreOffice executable or provide an exported PDF."
        )
    # Use a private user profile to avoid a running desktop session.
    dest = tmp / "input.pptx"
    shutil.copyfile(source, dest)
    result = subprocess.run(
        [
            exe,
            "-env:UserInstallation=" + (tmp / "profile").as_uri(),
            "--headless",
            "--nologo",
            "--norestore",
            "--convert-to",
            "pdf:impress_pdf_Export",
            "--outdir",
            str(tmp),
            str(dest),
        ],
        check=False,
        capture_output=True,
        timeout=int(os.getenv("PPTX_TIMEOUT_SECONDS", "1800")),
    )
    if result.returncode or not dest.with_suffix(".pdf").exists():
        raise RuntimeError(
            f"LibreOffice failed on {source.name}. Try exporting slides to PDF."
        )
    return dest.with_suffix(".pdf"), numbers


def read_boxes(path, lang):
    if not lang:
        return []
    cmd = [
        os.getenv("TESSERACT") or "tesseract",
        str(path),
        "stdout",
        "-l",
        lang,
        "--psm",
        "11",
        "tsv",
    ]
    try:
        p = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            timeout=120,
            env={**os.environ, "OMP_THREAD_LIMIT": "2"},
        )
    except FileNotFoundError:
        raise ValueError("Install Tesseract or use --no-ocr") from None
    if p.returncode:
        raise ValueError(
            "Tesseract failed. Check OCR_LANG and installed language data."
        )
    rows = csv.DictReader(
        io.StringIO(p.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE
    )
    return [
        [r["text"], *[int(r[k]) for k in ("left", "top", "width", "height")]]
        for r in rows
        if r["text"] and float(r["conf"]) >= 25
    ]


def ocr(path, lang):
    boxes = read_boxes(path, lang)
    if lang and len(boxes) < 30:
        with Image.open(path) as im, tempfile.TemporaryDirectory() as d:
            w, h = im.size
            im.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
            small = Path(d) / "small.png"
            im.save(small)
            known = {r[0].casefold() for r in boxes}
            for word, x, y, bw, bh in read_boxes(small, lang):
                if word.casefold() not in known:
                    boxes.append(
                        [
                            word,
                            round(x * w / im.width),
                            round(y * h / im.height),
                            round(bw * w / im.width),
                            round(bh * h / im.height),
                        ]
                    )
    return boxes


def pages(source, lang, numbers=None):
    """Keep one PDF per revision. OCR uses a temporary raster in a private folder."""
    revision = file_digest(source)
    key = models.digest(
        [
            "render-v2",
            revision,
            source.suffix.lower(),
            lang,
            os.getenv("RENDER_TAG", ""),
        ]
    )
    folder = DATA / "sources" / key
    index = folder / "pages.json"
    saved = folder / "source.pdf"
    if index.exists() and saved.exists():
        return json.loads(index.read_bytes())
    items = []
    folder.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as t,
        tempfile.TemporaryDirectory(dir=folder) as staging,
    ):
        tmp = Path(t).resolve()
        pdf, numbers = export(source, tmp, numbers)
        staged = Path(staging) / "source.pdf"
        copy_pdf(pdf, staged)
        if file_digest(staged if pdf == source else source) != revision:
            raise ValueError(
                "File changed during conversion. Wait for the copy to finish and retry."
            )
        with pdfium.PdfDocument(staged) as doc:
            if numbers is None:
                numbers = list(range(1, len(doc) + 1))
            if not numbers or len(doc) != len(numbers):
                raise ValueError(
                    f"{source.name} rendered page count differs from visible slide count. Verify an exported PDF."
                )
            for i, n in enumerate(numbers):
                print(f"Indexing {source.name} · slide {n}", flush=True)
                page = doc[i]
                textpage = page.get_textpage()
                native = " ".join(textpage.get_text_bounded().split())
                textpage.close()
                page.close()
                labels = []
                if lang:
                    path = tmp / "ocr.png"
                    with render_pdf(staged, i + 1, 2400) as im:
                        im.save(path)
                    labels = ocr(path, lang)
                items.append(
                    {
                        "slide": n,
                        "page": i + 1,
                        "path": saved.relative_to(DATA).as_posix(),
                        "native": native,
                        "boxes": labels,
                        "revision": revision,
                        # Preserve the previous vector cache identity across upgrades.
                        "vector_key": f"renders/{key}/{n}.png",
                    }
                )
        staged.replace(saved)
    write_json(index, items)
    return items


def vector(text, cfg, page=None):
    key = models.digest([cfg, text, page["vector_key"] if page else None])
    path = DATA / "vectors" / (key + ".json")
    if not path.exists():
        if page:
            with render_pdf(DATA / page["path"], page["page"], 2400) as im:
                v = models.embed(models.image_url(im, 1280), image=True)
        else:
            v = models.embed(text)
        write_json(path, v)
    return key


def build(source, lexical=False, no_ocr=False):
    if not source.exists():
        raise ValueError(f"Missing input {source}")
    files = sorted(
        x
        for x in (source.iterdir() if source.is_dir() else [source])
        if x.is_file()
        and x.suffix.lower() in (".pptx", ".pdf")
        and not x.name.startswith("~$")
    )
    if not files:
        raise ValueError("Provide a .pptx, a .pdf, or a directory containing them.")
    cfg = None if lexical else models.settings()
    rows = []
    for file in files:
        # Resolve titles even when all rendered pages and vectors were cached.
        titles = visible_titles(file) if file.suffix.lower() == ".pptx" else {}
        rendered = pages(
            file, "" if no_ocr else os.getenv("OCR_LANG", "eng"), list(titles)
        )
        for page in rendered:
            ocr_text = " ".join(w[0] for w in page["boxes"])
            text = f"{file.stem} | {page['native']} | {ocr_text}"
            row = {**page, "deck": file.name, "text": text}
            title = titles.get(page["slide"])
            if title:
                row["title"] = title
            # Split dense input to avoid losing small labels on busy slides.
            if cfg:
                row["vectors"] = [
                    vector(text[i : i + 1600], cfg) for i in range(0, len(text), 1450)
                ]
                if cfg["images"]:
                    row["image_vector"] = vector("", cfg, page)
            rows.append(row)
    write_json(DATA / "index.json", {"config": cfg, "slides": rows})
    print(
        f"Published {len(rows)} slides from {len(files)} files. Search mode: {'hybrid' if cfg else 'lexical'}."
    )
