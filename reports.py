"""Write local, self-contained, non-executable HTML for visual inspection."""

import json
from datetime import datetime, timezone
from html import escape

from PIL import Image

import models
from documents import DATA, atomic, write_json
from slide_core import render_pdf

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f5f6;color:#162d3a;font:16px/1.6 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:32px 24px 72px}
header{display:flex;justify-content:space-between;border-bottom:2px solid #123747;padding-bottom:14px}
small,header,b,summary{font-size:13px;font-weight:650;color:#186665;letter-spacing:.04em}
h1{font-size:clamp(25px,4vw,38px);max-width:880px;line-height:1.2;margin:32px 0}
h2{font-size:19px;margin:32px 0 12px}
article,details{background:white;border:1px solid #d9e1e4;border-radius:10px;padding:18px;margin:12px 0}
p{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,345px),1fr));gap:18px}
img{display:block;width:100%;border:1px solid #e1e6e9;margin-top:8px}
figure{margin:8px 0}
table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}
td,th{font-size:14px;padding:10px 6px;border-bottom:1px solid #dce3e6;overflow-wrap:anywhere}
summary{cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere}
"""


def save_report(result, selected):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    target = DATA / "reports" / stamp
    write_json(target.with_suffix(".json"), result)
    duration = result["ms"]
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
    <title>Slide pilot · {stamp}</title><style>{STYLE}</style><main>
    <header>SLIDE PILOT <span>{result["retrieval"].upper()} / {result["mode"].upper()}</span></header>
    <h1>{escape(result["question"])}</h1>
    <article><b>{result["status"].upper()}</b><p>{escape(result["answer"])}</p>
    <small>Retrieval {duration["search"]} ms · Image preparation {duration["prepare"]} ms · Inkling {duration["inkling"]} ms</small></article>"""
    candidates = result["candidates"]
    if selected:
        body += (
            "<h2>Prepared images</h2>"
            if result["status"] == "preview"
            else "<h2>Images sent to Inkling</h2>"
        )
    for i, url in enumerate(selected):
        c = candidates[i]
        body += f"<article><b>[S{i + 1}] {escape(c['deck'])} · Slide {c['slide']} · {c['revision'][:10]}</b><section>"
        body += f'<figure><img alt="Slide evidence" src="{url}"></figure>'
        body += "</section></article>"
    if candidates:
        body += "<h2>Retrieval results</h2><article><table><tr><th>#</th><th>Source</th><th>BM25</th><th>Text</th><th>Image</th><th>Fusion</th></tr>"
        for i, c in enumerate(candidates, 1):
            body += f"<tr><td>{i}</td><td>{escape(c['deck'])} · {c['slide']}</td>"
            for field in ("bm25", "text", "image", "rrf"):
                v = c["scores"].get(field)
                body += "<td>" + (f"{v:.4g}" if v is not None else "–") + "</td>"
            body += "</tr>"
        body += "</table></article>"
    if not selected:
        body += "<section>"
        for c in candidates:
            preview = (
                render_pdf(DATA / c["path"], c["page"], 800)
                if "page" in c
                else Image.open(DATA / c["path"])
            )
            with preview as im:
                url = models.image_url(im, 800)
            body += f"""<article><b>{escape(c["deck"])} · {c["slide"]}</b><img alt="Slide preview" src="{url}"></article>"""
        body += "</section>"
    body += (
        "<details><summary>Request metadata</summary><pre>"
        + escape(json.dumps(result, indent=2, ensure_ascii=False))
        + "</pre></details></main></html>"
    )
    atomic(target.with_suffix(".html"), body.encode())
    return target.with_suffix(".html")


def display(result):
    lines = [result["answer"]]
    for i, c in enumerate(result["candidates"][: len(result["input_views"])], 1):
        lines.append(
            f"[S{i}] {c['deck']} · slide {c['slide']} · revision {c['revision'][:10]}"
        )
    return "\n\n".join(lines)
