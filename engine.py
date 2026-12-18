"""Hybrid slide retrieval, bounded region selection, grounded model requests."""

import json
import time
from functools import lru_cache

from PIL import Image

import models
from documents import DATA
from slide_core import (
    prepare_views,
    question_parts,
    rank_slides,
    validate_answer,
)
from slide_core import (
    region as region,
)


@lru_cache(maxsize=512)
def read_vector(key):
    return json.loads((DATA / "vectors" / (key + ".json")).read_bytes())


def rank(rows, question, cfg):
    if cfg and cfg != models.settings():
        raise ValueError("Embedding settings changed. Reindex with the current .env.")
    return rank_slides(
        rows, question, models.embed(question, "query") if cfg else None, read_vector
    )


def search(question, deck=None, slides=None, lexical=False):
    index = DATA / "index.json"
    if not index.exists():
        raise ValueError("Run index first")
    snapshot = json.loads(index.read_bytes())
    rows = [r for r in snapshot["slides"] if not deck or r["deck"] == deck]
    if not rows:
        raise ValueError("No deck with that filename in the active index")
    if slides:
        if len({r["deck"] for r in rows}) > 1:
            raise ValueError("Select --deck for slide numbers in a multi-deck index")
        by_num = {r["slide"]: r for r in rows}
        if not all(n in by_num for n in slides):
            raise ValueError("Requested slide is missing or hidden")
        return [{**by_num[n], "scores": {"pinned": 1}} for n in slides]
    cfg = snapshot["config"]
    if not lexical and not cfg:
        raise ValueError(
            "Index is lexical only. Pass --lexical or rerun index with Nemotron."
        )
    return rank(rows, question, None if lexical else cfg)


def views(row, question, mode, box=None):
    with Image.open(DATA / row["path"]) as im:
        return prepare_views(im, row, question, mode, box)


def interpret(question, selected, chosen):
    answer, usage = models.chat(question_parts(question, selected, chosen))
    return (*validate_answer(answer, selected), usage)


def run(
    question,
    *,
    deck=None,
    slides=None,
    mode="detail",
    top=2,
    lexical=False,
    read=True,
    preview=False,
    box=None,
):
    if not question.strip() or len(question) > 4000:
        raise ValueError("Enter a question of 1–4000 characters")
    if mode not in ("overview", "full", "detail") or top not in (1, 2):
        raise ValueError("Choose overview, full or detail, and 1–2 slides")
    if slides and len(slides) > 2:
        raise ValueError("Pin at most two slides")
    if box and (
        mode != "detail"
        or len(box) != 4
        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
    ):
        raise ValueError(
            "Specify --box left,top,right,bottom between 0 and 1 in detail mode"
        )
    start = time.monotonic()
    ranked = search(question, deck, slides, lexical)
    found = time.monotonic()
    chosen = ranked[: len(slides) if slides else top]
    selected = [views(r, question, mode, box) for r in chosen] if read else []
    sent = time.monotonic()
    status, answer, usage = "retrieved", "", {}
    if not ranked:
        status, answer = "unsupported", "No matching slides found."
    elif preview:
        status, answer = (
            "preview",
            "These are the exact images that would be sent. No Inkling request was made.",
        )
    elif read:
        status, answer, usage = interpret(question, selected, chosen)
    finish = time.monotonic()
    candidates = [
        {k: r[k] for k in ("deck", "slide", "scores", "path", "revision")}
        for r in ranked[:10]
    ]
    return {
        "question": question,
        "status": status,
        "answer": answer,
        "mode": mode,
        "retrieval": "pinned" if slides else ("lexical" if lexical else "hybrid"),
        "candidates": candidates,
        "input_views": [[label for label, _ in group] for group in selected],
        "ms": {
            "search": round(1000 * (found - start)),
            "prepare": round(1000 * (sent - found)),
            "inkling": round(1000 * (finish - sent)),
        },
        "usage": usage,
    }, selected
