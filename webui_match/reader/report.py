"""Deterministic answer and visual receipts, with no final synthesis call."""

import re

from .proof import display

MODEL_NAMES = {"inkling": "Inkling 2 Mini", "muse": "Muse Glimmer 1.5"}
STATUSES = {
    "single": "Unresolved · one trace",
    "conflict": "Unresolved · competing traces",
    "unconnected": "No complete route",
    "unlabeled": "Unresolved · no readable caption at the endpoint",
    "ambiguous": "Unresolved",
    "blocked": "Obscured",
}


def escape(s):
    s = " ".join(str(s).split())
    # WebUI receives Markdown. A literal ampersand in a part number is
    # already safe. Protect actual entity syntax and untrusted markup.
    s = re.sub(r"&(?=(?:#(?:[xX][\da-fA-F]+|\d+)|[A-Za-z]\w*);)", "&amp;", s)
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\|*_`\[\]~])", r"\\\1", s)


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
            inferred = set()
            for r in plan["rows"]:
                a, b = r["a"], r["b"]
                contacts[a].add(b + 1)
                contacts[b].add(a + 1)
                if r.get("bridges"):
                    inferred.update(((a + 1, b + 1), (b + 1, a + 1)))
            for n, (obj, neighbors) in enumerate(zip(plan["lines"], contacts), 1):
                x, y, u, v = obj["box"]
                linked = (
                    ", ".join(
                        f"P{j} †" if (n, j) in inferred else f"P{j}"
                        for j in sorted(neighbors)
                    )
                    or "Unresolved"
                )
                out.append(
                    f"| P{n} | {(x + u) * 50 / width:.0f}% | {(y + v) * 50 / height:.0f}% | {linked} |"
                )
            if inferred:
                out += [
                    "",
                    "† A small picture covers part of this line. Check the inferred section on the original slide.",
                ]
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
            "† Part of this connection is inferred. Check the route on the original slide.",
        ]
    if any(row.get("shared_parent") for row in result["rows"]):
        out += [
            "",
            "I counted both parents for each shared branch. The dotted marks stop above the portraits. Check the alignment of the marks with the pictures.",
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
