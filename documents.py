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

DATA = Path(os.environ.get("SLIDE_DATA", "data")).resolve()


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def write_json(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode())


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
        timeout=180,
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


def pages(source, lang, numbers=None, *, detail=False):
    with source.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    revision = h.hexdigest()
    key = models.digest(
        [
            "render-detail-4800-v1" if detail else "render-v2",
            revision,
            source.suffix.lower(),
            lang,
            os.getenv("RENDER_TAG", ""),
        ]
    )
    folder = DATA / "renders" / key
    index = folder / "pages.json"
    if index.exists():
        return json.loads(index.read_bytes())
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    with tempfile.TemporaryDirectory() as t:
        pdf, numbers = export(source, Path(t).resolve(), numbers)
        with pdfium.PdfDocument(pdf) as doc:
            if numbers is None:
                numbers = list(range(1, len(doc) + 1))
            if len(doc) != len(numbers):
                raise ValueError(
                    f"{source.name} rendered page count differs from visible slide count. Verify an exported PDF."
                )
            for i, n in enumerate(numbers):
                print(f"Rendering {source.name} · slide {n}", flush=True)
                page = doc[i]
                textpage = page.get_textpage()
                native = " ".join(textpage.get_text_bounded().split())
                textpage.close()
                scale = (4800 if detail else 2400) / max(page.get_size())
                bitmap = page.render(scale=scale)
                im = bitmap.to_pil().convert("RGB")
                bitmap.close()
                page.close()
                path = folder / f"{n}.png"
                im.save(path)
                im.close()
                labels = ocr(path, lang)
                items.append(
                    {
                        "slide": n,
                        "path": path.relative_to(DATA).as_posix(),
                        "native": native,
                        "boxes": labels,
                        "revision": revision,
                    }
                )
    if not items:
        raise ValueError(f"No visible slides in {source.name}")
    write_json(index, items)
    return items


def vector(text, cfg, image_path=None):
    key = models.digest([cfg, text, image_path])
    path = DATA / "vectors" / (key + ".json")
    if not path.exists():
        if image_path:
            with Image.open(DATA / image_path) as im:
                v = models.embed(models.image_url(im, 1280), image=True)
        else:
            v = models.embed(text)
        write_json(path, v)
    return key


def build(source, lexical=False, no_ocr=False, detail=None):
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
    if detail and detail != "*" and detail not in {file.name for file in files}:
        raise ValueError("Use --detail alone or with one exact .pptx or .pdf filename.")
    cfg = None if lexical else models.settings()
    rows = []
    for file in files:
        # Resolve titles even when all rendered pages and vectors were cached.
        titles = visible_titles(file) if file.suffix.lower() == ".pptx" else {}
        rendered = pages(
            file, "" if no_ocr else os.getenv("OCR_LANG", "eng"), list(titles)
        )
        # Keep retrieval on the original 2400px cache so enabling detail never
        # invalidates existing text or image vectors. No second OCR pass.
        large = {}
        if detail in ("*", file.name):
            high = pages(file, "", list(titles), detail=True)
            if [(p["revision"], p["slide"]) for p in high] != [
                (p["revision"], p["slide"]) for p in rendered
            ]:
                raise ValueError("The file changed during rendering. Try again.")
            large = {p["slide"]: p["path"] for p in high}
        for page in rendered:
            ocr_text = " ".join(w[0] for w in page["boxes"])
            text = f"{file.stem} | {page['native']} | {ocr_text}"
            row = {**page, "deck": file.name, "text": text}
            if large:
                row["detail_path"] = large[page["slide"]]
            title = titles.get(page["slide"])
            if title:
                row["title"] = title
            # Split dense input to avoid losing small labels on busy slides.
            if cfg:
                row["vectors"] = [
                    vector(text[i : i + 1600], cfg) for i in range(0, len(text), 1450)
                ]
                if cfg["images"]:
                    row["image_vector"] = vector("", cfg, page["path"])
            rows.append(row)
    write_json(DATA / "index.json", {"config": cfg, "slides": rows})
    print(
        f"Published {len(rows)} slides from {len(files)} files. Search mode: {'hybrid' if cfg else 'lexical'}."
    )
