"""Deterministic answer and visual receipts, with no final synthesis call."""

import base64
import html
import io
import json
import re
from pathlib import Path

from .proof import display

MODEL_NAMES = {"inkling": "Inkling 2 Mini", "muse": "Muse Glimmer 1.5"}
STATUSES = {
    "single": "Unresolved · one trace",
    "conflict": "Unresolved · competing traces",
    "unconnected": "No complete route",
    "ambiguous": "Unresolved",
    "blocked": "Obscured",
}


class Observations:
    """Keep the precise crops for an explicitly requested local HTML report.

    This includes the images from slide selection. Only carry the PNG views
    and bounded visible answer into the report, never request metadata.
    """

    def __init__(self):
        self.steps = []
        self.available = 18 * 1024 * 1024

    def __call__(self, event, body):
        content = json.loads(body)["messages"][-1]["content"]
        images = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
        length = sum(len(url) for url in images)
        if length > self.available or any(
            not url.startswith("data:image/png;base64,") for url in images
        ):
            images = []
        else:
            self.available -= length
        self.steps.append(
            dict(stage=event["stage"], response=event["text"][:12000], images=images)
        )

    def attach(self, result):
        return dict(result, visual_steps=self.steps)


def escape(s):
    s = " ".join(str(s).split())
    return re.sub(r"([\\|*_`\[\]~])", r"\\\1", html.escape(s, quote=False))


def answer(result):
    """Translate a decision to user-visible text without adding a model guess."""
    state = result["state"]
    if state == "ordinary":
        return "This question needs the general slide reader."
    source = escape(result["source"])
    number = result.get("slide", result["page"])
    out = [f"**{source}** · {number}", ""]
    if state == "no_links":
        return "\n".join(
            out + ["I could not verify a direct connection on this slide."]
        )
    if result.get("picture_map"):
        plan = result["picture_map"]
        out.append(
            f"I traced {len(plan['rows'])} paths between {len(plan['lines'])} pictures. I couldn't verify the names at both ends."
        )
        if result.get("size"):
            width, height = result["size"]
            out += [
                "",
                "For visual review, P numbers identify positions on this slide. Centers are measured from the left and top edges. Direction is unspecified.",
                "",
                "| ID | Across | Down | Connected positions |",
                "|---|---|---|---|",
            ]
            contacts = [set() for _ in plan["lines"]]
            for r in plan["rows"]:
                a, b = r["a"], r["b"]
                contacts[a].add(b + 1)
                contacts[b].add(a + 1)
            for n, (obj, neighbors) in enumerate(zip(plan["lines"], contacts), 1):
                x, y, u, v = obj["box"]
                linked = ", ".join(f"P{j}" for j in sorted(neighbors)) or "Unresolved"
                out.append(
                    f"| P{n} | {(x + u) * 50 / width:.0f}% | {(y + v) * 50 / height:.0f}% | {linked} |"
                )
        return "\n".join(out)
    if not result.get("rows"):
        return "I could not verify a complete assignment on this slide."
    lines = result["lines"]
    paired = result.get("undirected", False)
    network = result.get("request") == "network"
    if network:
        out += [
            "Direct connections traced on the slide. Direction is unspecified.",
            "",
            "| Subject | Connected subject |",
        ]
    elif paired:
        out += [
            "The lines show pairs. Direction is unclear.",
            "",
            "| Picture | Connected picture |",
        ]
    else:
        out += ["| Item | Match |"]
    out += ["|---|---|"]
    used = set()
    inferred = []
    for row in result["rows"]:
        j, k = row["a"], row["b"]
        used.update([j, k])
        label = escape(lines[j]["text"])
        value = (
            escape(lines[k]["text"])
            if k is not None
            else STATUSES.get(row["reason"], "Unresolved")
        )
        if (row.get("bridges") or row.get("interval")) and any(
            p["kind"] == "inferred" for p in display(row)["parts"]
        ):
            inferred.append(len(out))
            value += " †"
        out.append(f"| {label} | {value} |")
    if inferred:
        out += [
            "",
            "† Part of this connection is inferred. Inspect the highlighted section to check the route.",
        ]
    if any(v.get("heading") for v in lines):
        out += [
            "",
            "Each row represents one line. Pictures under a shared column heading use that heading as their name.",
        ]
    if paired:
        other = ", ".join(
            escape(label_entry["text"])
            for i, label_entry in enumerate(lines)
            if i not in used
        )
        if other:
            out += ["", "No verified pair for " + other + "."]
        if result.get("conflict"):
            out += ["", "I left out paths with a shared segment or a hidden section."]
    if result.get("review_contacts"):
        refs = ", ".join(map(str, result["review_contacts"]))
        out += [
            "",
            f"Check the original endpoints on the following rows ({refs}). A second trace could not confirm them.",
        ]
    if (result.get("inspection") or {}).get("opposed_rows"):
        out += [
            "",
            "Some earlier traces conflicted with the contact points in the close-up. I left out those connections. Review the original endpoints.",
        ]
    elif result.get("incomplete"):
        out += [
            "",
            "Some candidate connections lacked a complete trace or readable label and were omitted.",
        ]
    if result.get("unplaced"):
        out += [
            "",
            "I could not locate every proposed label. Some items may be missing.",
        ]
    return "\n".join(out)


def item(result):
    """A compact copy for display. No private inference configuration."""
    from . import review

    result = review.view(result)
    out = dict(
        reader=result["reader"],
        model=MODEL_NAMES.get(result["reader"], result["reader"]),
        title=result["source"],
        slide=result.get("slide", result["page"]),
        question=result["question"],
        state=result["state"],
        size=result.get("size"),
        elapsed=result["elapsed"],
        photo=result.get("undirected", False),
        numbered=bool(result.get("picture_map")),
        network=result.get("request") == "network",
        parts=[
            ev["stage"] for ev in result.get("selection", []) + result.get("events", [])
        ],
        playback=bool(result.get("trial")),
        assisted=result.get("trial") == "assisted",
        highlight=result.get("highlight"),
        quick=result.get("baseline", {}),
        steps=result.get("visual_steps", []),
        issue=bool(result.get("unplaced") or result.get("incomplete")),
        reviewContacts=result.get("review_contacts", []),
        labels=[
            dict(name=label_entry["text"], box=label_entry["box"])
            for label_entry in result.get("lines", [])
        ],
        rows=[],
    )
    for row in result.get("rows", []):
        rec = {
            k: row.get(k)
            for k in [
                "a",
                "b",
                "ends",
                "stage",
                "reason",
                "rejection",
                "overlay",
                "trimmed_ends",
                "support",
                "surfaces",
                "sockets",
                "joints",
                "open_trace",
                "gap",
                "interval",
                "bridges",
                "junction",
                "intermittent",
            ]
        }
        rec.update(**display(row), status=STATUSES.get(row["reason"], "Unresolved"))
        out["rows"].append(rec)
    return out


def inline(image):
    with io.BytesIO() as output:
        image.save(output, format="PNG", compress_level=6)
        return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode(
            "ascii"
        )


def document(entries, title="Diagram matches"):
    """entries is an iterable of (visible page image, list of reader results)."""
    gallery = []
    for image, results in entries:
        if not results:
            continue
        for result in results:
            if result.get("size") and tuple(result["size"]) != image.size:
                raise ValueError("Image and evidence sizes differ.")
        gallery.append(dict(image=inline(image), results=[item(r) for r in results]))
    if not gallery:
        raise ValueError("Supply at least one result.")
    template = (
        Path(__file__)
        .with_name("templates")
        .joinpath("review.html")
        .read_text(encoding="utf-8")
    )
    data = (
        json.dumps(gallery, ensure_ascii=True, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    return template.replace("@@TITLE@@", html.escape(title)).replace("@@DATA@@", data)
