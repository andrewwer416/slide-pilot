"""Open WebUI questions, including inventory and explicit slide references."""

import json
import re
from collections import Counter

import documents
from engine import run
from models import ModelError
from reports import display


def inventory(rows, hybrid):
    counts = Counter(row["deck"] for row in rows)
    mode = "Hybrid search (Nemotron + keywords)" if hybrid else "Keyword search only"
    lines = [f"{len(rows)} slides indexed. {mode}."]
    for deck, count in sorted(counts.items()):
        lines.append(f"- `{deck}` · {count} slides")
    if "routing.pptx" in counts:
        lines.append(
            "\nTry asking “At Canyon depot, where does Saffron route a label mismatch?”"
        )
    elif rows:
        lines.append(
            f"\nTry asking “Describe slide {rows[0]['slide']} in {rows[0]['deck']}.”"
        )
    return "\n".join(lines)


def reply(question):
    path = documents.DATA / "index.json"
    if not path.exists():
        return "There is no active index. Put a presentation in decks/ and restart the Open WebUI launcher."
    snapshot = json.loads(path.read_bytes())
    rows = snapshot["slides"]
    hybrid = bool(snapshot["config"])
    q = question.strip().casefold().rstrip(" !?.")
    if q in {
        "hi",
        "hello",
        "help",
        "list decks",
        "list slides",
        "list files",
        "what decks are available",
        "what slides are available",
        "what files are available",
        "what documents do you have",
    }:
        return inventory(rows, hybrid)
    names = {r["deck"] for r in rows}
    named = [n for n in names if n.casefold() in q]
    deck = named[0] if len(named) == 1 else None
    match = re.search(
        r"\bslides?\s*#?\s*(\d{1,6})\b(?:\s*(?:,|and|&|vs\.?)\s*(?:slide\s*)?(\d{1,6})\b)?",
        q,
    )
    pins = None
    if match:
        if len(names) > 1 and not deck:
            return "Include one deck filename with the slide number.\n\n" + inventory(
                rows, hybrid
            )
        pins = [int(n) for n in match.groups() if n]
        available = {r["slide"] for r in rows if not deck or r["deck"] == deck}
        if not set(pins) <= available:
            return "That slide is missing or hidden in this deck.\n\n" + inventory(
                rows, hybrid
            )
    try:
        result, _ = run(question, deck=deck, slides=pins, lexical=not hybrid)
    except ModelError as exc:
        print(str(exc), flush=True)
        return str(exc)
    except (RuntimeError, ValueError) as exc:
        # Do not forward endpoint payloads, local file paths or credentials.
        print("Slide request failed:", type(exc).__name__, flush=True)
        if str(exc).startswith(("EMBED ", "Set EMBED_", "Embedding")):
            return "Nemotron could not process the query. Check EMBED_BASE and EMBED_MODEL, then restart the launcher."
        return "Slide reading failed. Check CHAT_BASE, CHAT_MODEL and Inkling image support. Try one slide by number."
    if not result["candidates"]:
        return (
            "No indexed label matched those words. Try a visible label or name a slide directly.\n\n"
            + inventory(rows, hybrid)
        )
    return display(result)
