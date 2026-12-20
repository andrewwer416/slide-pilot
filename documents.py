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
from connector_evidence import (
    _photo_panels,
    measure_connectors,
    raster_nodes,
    raster_page_size,
)
from native_links import native_link_pages
from render_evidence import rendered_attachments
from slide_core import render_pdf
from visual_index import require_visual_index, review_page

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


def native_content_only(root):
    """Skip speculative connector indexing on native text, chart and table slides."""
    tree = root.find("./{*}cSld/{*}spTree")
    if tree is None or root.find(".//{*}blip") is not None:
        return False
    found = False
    for shape in tree:
        kind = shape.tag.rsplit("}", 1)[-1]
        if kind in ("nvGrpSpPr", "grpSpPr"):
            continue
        if kind == "graphicFrame":
            data = shape.find("./{*}graphic/{*}graphicData")
            if data is None or data.get("uri") not in (
                "http://schemas.openxmlformats.org/drawingml/2006/chart",
                "http://schemas.openxmlformats.org/drawingml/2006/table",
            ):
                return False
        elif kind == "sp":
            if shape.find("./{*}txBody/{*}p//{*}t") is None:
                return False
            info = shape.find("./{*}nvSpPr/{*}cNvSpPr")
            placeholder = shape.find("./{*}nvSpPr/{*}nvPr/{*}ph")
            if placeholder is None and (
                info is None
                or info.get("txBox", "").casefold() not in ("1", "true", "on")
            ):
                return False
            geometry = shape.find("./{*}spPr/{*}prstGeom")
            if (
                (geometry is not None and geometry.get("prst") != "rect")
                or shape.find("./{*}spPr/{*}custGeom") is not None
                or shape.find("./{*}spPr/{*}ln") is not None
            ):
                return False
        else:
            # Pictures, groups, SmartArt, connectors and unknown types keep full analysis.
            return False
        found = True
    return found


def visible_titles(pptx, simple=None):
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
                if simple is not None and native_content_only(root):
                    simple.add(n)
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


def recover_labels(image, boxes, path, lang):
    """Retry sparse OCR on just card interiors when borders hid the text."""
    cards, _ = raster_nodes(image, icons=False)
    if len(cards) < 2:
        return boxes
    # Keep the original coordinate system so no OCR alignment is inferred.
    isolated = Image.new("RGB", image.size, "white")
    missing = []
    pad = round(max(image.size) * 0.004)
    for card in cards:
        x, y, r, b = (round(d * u) for d, u in zip(image.size * 2, card))
        if any(
            x <= a + w / 2 <= r and y <= c + h / 2 <= b and h < (b - y) * 0.85
            for _, a, c, w, h in boxes
        ):
            continue
        rect = (x + pad, y + pad, r - pad, b - pad)
        if rect[2] > rect[0] and rect[3] > rect[1]:
            isolated.paste(image.crop(rect), rect)
            missing.append(rect)
    if not missing:
        return boxes
    # Suppress pixel stair-steps inside enlarged, low-resolution glyphs.
    from PIL import ImageFilter

    isolated.filter(ImageFilter.GaussianBlur(0.85)).save(path)
    extra = read_boxes(path, lang)

    def inside(label, rect):
        _, x, y, w, h = label
        left, t, r, b = rect
        return left <= x + w / 2 <= r and t <= y + h / 2 <= b

    # Discard OCR that mistook an entire box for a character only when
    # the second pass actually recovered text in that box.
    recovered = [rect for rect in missing if any(inside(word, rect) for word in extra)]
    return [word for word in boxes if not any(inside(word, r) for r in recovered)] + [
        word for word in extra if any(inside(word, r) for r in recovered)
    ]


def _enrich_pages(items, saved, index, lang, simple=()):
    if not lang:
        return items
    with tempfile.TemporaryDirectory() as tmp:
        for item in items:
            if item["slide"] not in simple and len(item["native"]) < 300:
                with render_pdf(saved, item["page"], 2400) as image:
                    item["boxes"] = recover_labels(
                        image, item["boxes"], Path(tmp) / "cards.png", lang
                    )
    write_json(index, items)
    return items


def pages(source, lang, numbers=None, simple=()):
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
    index = folder / ("pages-nodes-v1.json" if lang else "pages.json")
    saved = folder / "source.pdf"
    if index.exists() and saved.exists():
        return json.loads(index.read_bytes())
    previous = folder / "pages.json"
    if lang and saved.exists() and previous.exists():
        return _enrich_pages(
            json.loads(previous.read_bytes()), saved, index, lang, simple
        )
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
                        if n not in simple and len(native) < 300:
                            labels = recover_labels(im, labels, tmp / "cards.png", lang)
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


def photo_captions(image, photos, boxes, lang):
    """Retry captions against local contrast while masking the photo interiors."""
    from PIL import ImageChops, ImageFilter

    if len(photos) < 2 or not lang:
        return boxes
    scale = 2880 / max(image.size)
    size = tuple(round(v * scale) for v in image.size)
    gray = image.convert("L").resize(size, Image.Resampling.LANCZOS)
    gray = ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(11)))
    gray = gray.point([max(0, min(255, 255 - (k - 35) * 4)) for k in range(256)])
    rects = []
    for box in photos:
        a, b, c, d = [round(x * y) for x, y in zip(box, size * 2)]
        gray.paste(255, (a - 2, b - 2, c + 2, d + 2))
        rects.append([round(v / 1.2) for v in (a, b, c, d)])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "captions.png"
        gray.save(path)
        words = [
            [name, *[round(v / 1.2) for v in coords]]
            for name, *coords in read_boxes(path, lang)
        ]

    def location(word):
        _, x, y, w, h = word
        u, v = x + w / 2, y + h / 2
        return min(max(a - u, u - c, b - v, v - d) for a, b, c, d in rects)

    extra = [
        word
        for word in words
        if 0 < location(word) < 230
        and 8 <= word[4] <= 85
        and any(c.isalnum() for c in word[0])
    ]
    if not extra:
        return boxes

    def replaced(word):
        _, x, y, w, h = word
        return any(
            (x - 3 <= a + u / 2 <= x + w + 3 and y - 3 <= b + v / 2 <= y + h + 3)
            or (a <= x + w / 2 <= a + u and b <= y + h / 2 <= b + v)
            for _, a, b, u, v in extra
        )

    return [word for word in boxes if location(word) > 0 and not replaced(word)] + extra


def page_graph(page, lang):
    """Cache measured geometry independently of the OCR and embedding caches."""
    boxes = [v for v in page["boxes"] if len(v[0]) <= 80][:256]
    key = models.digest(
        ["connector-graph-v5", page["vector_key"], page["page"], boxes, lang]
    )
    cache = DATA / "connections" / (key + ".json")
    if cache.exists():
        record = json.loads(cache.read_bytes())
        if "boxes" in record:
            page["boxes"] = record["boxes"]
        return record["graph"]
    pdf = DATA / page["path"]
    try:
        # Re-render flat scans at their native grid. A non-integer rescale
        # can split a one-pixel junction or turn two parallel lines into one.
        with pdfium.PdfDocument(pdf) as doc:
            grid = raster_page_size(doc[page["page"] - 1])
        edge = max(grid) if grid and max(grid) >= 512 else 2400
        changed = False
        with render_pdf(pdf, page["page"], edge) as image:
            if (
                grid
                and lang
                and len(page["native"]) < 50
                and max(image.size) <= 2000
                and max(
                    image.resize((64, 64), Image.Resampling.NEAREST).getcolors(4096)
                )[0]
                < 2458
            ):
                extra = photo_captions(image, _photo_panels(image), page["boxes"], lang)
                if extra != page["boxes"]:
                    page["boxes"] = extra
                    boxes = [v for v in extra if len(v[0]) <= 80][:256]
                    changed = True
            regions, paths = measure_connectors(
                image, dict(page=page["page"], ocr_boxes=boxes), pdf
            )
    except Exception:
        # Keep text search available if optional geometry fails. Retry at the next build.
        print(f"Geometry unavailable on slide {page['slide']}. Kept text and OCR.")
        return None
    graph = None
    if paths:
        needed = {p[k] for p in paths for k in ("a", "b")}
        nodes = [
            {
                **r,
                "box": [round(v, 6) for v in r["box"]],
                "context": [round(v, 6) for v in r["context"]],
            }
            for r in regions
            if r["id"] in needed
        ]
        graph = dict(
            nodes=nodes, paths=paths, page=page["page"], revision=page["revision"]
        )
    record = {"graph": graph}
    if changed:
        record["boxes"] = page["boxes"]
    write_json(cache, record)
    return graph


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
    coverage = dict(version=2, reviewed=0, native_skipped=0)
    review_enabled = None
    for file in files:
        # Resolve titles even when all rendered pages and vectors were cached.
        simple = set()
        titles = visible_titles(file, simple) if file.suffix.lower() == ".pptx" else {}
        lang = "" if no_ocr else os.getenv("OCR_LANG", "eng")
        rendered = pages(file, lang, list(titles), simple)
        # Always read object attachments from the same presentation revision.
        # The PDF cache stores visible page numbers, not original shape IDs.
        native = native_link_pages(file, set(titles) - simple) if titles else {}
        if native and rendered and file_digest(file) != rendered[0]["revision"]:
            raise ValueError("PowerPoint changed during indexing. Retry the build.")
        pdf_path = DATA / rendered[0]["path"] if rendered and lang else None
        pdf_digest = file_digest(pdf_path) if pdf_path else None
        for page in rendered:
            connections = None if page["slide"] in simple else page_graph(page, lang)
            ocr_text = " ".join(w[0] for w in page["boxes"])
            text = f"{file.stem} | {page['native']} | {ocr_text}"
            row = {**page, "deck": file.name, "text": text}
            if page["slide"] in simple:
                row["native_content_only"] = True
            if connections:
                row["connections"] = connections
            if row.get("native_content_only"):
                coverage["native_skipped"] += 1
            elif pdf_path:
                if review_enabled is None:
                    review_enabled = require_visual_index()
                if review_enabled:
                    evidence = review_page(
                        row, pdf_path, pdf_digest, DATA, write_json, coverage=coverage
                    )
                    row.update(evidence)
            found = native.get(page["slide"])
            if found and found["status"] == "ok":
                # Keep only observations whose labels also survived PDF export.
                # Never put arbitrary XML, notes or alternative text in the Pipe.
                literal = " ".join(page["native"].casefold().split())
                data = {}
                for kind in ("certified", "leads"):
                    links = [
                        edge
                        for edge in found[kind]
                        if all(
                            " ".join(edge[side]["label"].casefold().split()) in literal
                            for side in ("a", "b")
                        )
                    ]
                    if links and kind == "certified":
                        checked = rendered_attachments(
                            DATA / page["path"], row["page"], links[:256]
                        )
                        links = [edge for edge, ok in zip(links, checked) if ok]
                    if links:
                        data[kind] = links[:256]
                if data:
                    row["attachments"] = dict(
                        version=1,
                        render_checked=True,
                        slide=row["slide"],
                        page=row["page"],
                        revision=row["revision"],
                        **data,
                    )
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
    coverage["eligible"] = len(rows) - coverage["native_skipped"]
    coverage["degraded"] = coverage["eligible"] - coverage["reviewed"]
    write_json(
        DATA / "index.json", {"config": cfg, "slides": rows, "visual_index": coverage}
    )
    print(
        f"Visual indexing v2 reviewed {coverage['reviewed']}/{coverage['eligible']} eligible pages. "
        f"{coverage['degraded']} degraded. Skipped {coverage['native_skipped']} with simple native content."
    )
    print(
        f"Published {len(rows)} slides from {len(files)} files. Search mode: {'hybrid' if cfg else 'lexical'}."
    )
