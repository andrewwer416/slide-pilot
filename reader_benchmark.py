"""Opt-in QA replay against a Slide Pilot Pipe with the Assembly or Field library.

Use CHAT_BASE, CHAT_MODEL, CHAT_KEY and TIMEOUT for the Open WebUI connection.
No private slide uploads, saved answers, system prompts or answer keys.
"""

import argparse
import re
import time
from collections import Counter
from types import SimpleNamespace

from diagram_benchmark import label_queries
from tests.diagram_cases import cases


def field_cases(deck):
    from tests.field_cases import SUBJECTS, TRUTH

    for page, (links, empty) in enumerate(TRUTH, 1):
        expected = {SUBJECTS[a]: SUBJECTS[b] for a, b in links.items()}
        expected.update({SUBJECTS[k]: None for k in empty})
        yield SimpleNamespace(code=f"{70 + page}-B", deck=deck, expected=expected)


def prompts(diagram, page):
    query = (
        f"In assembly {diagram.code.replace('-', '')}, trace the connectors from "
        f"{', '.join(diagram.expected)}. Match each to its other endpoint. "
        "Use an Item | Finding table with those items and only the exact endpoint name "
        "in each finding. Write Unresolved if there is no unique supported endpoint."
    )
    deck = getattr(diagram, "deck", "Assembly.pdf")
    if deck != "Assembly.pdf":
        from tests.field_cases import SUBJECTS

        query = (
            f'On the page headed "FIELD {diagram.code}", follow the lines between photographs. '
            f"Match each of these subjects to its other endpoint: {', '.join(diagram.expected)}. "
            f"Use an Item | Finding table. Use only these subject names: {', '.join(SUBJECTS)}. "
            "Use Unresolved for an ambiguous, broken or occluded route."
        )
        lookup = f"In {deck}, " + query
    else:
        lookup = query
    return {
        "search": "Search: " + lookup,
        "pinned": f"High: In {deck} slide {page}, " + query,
        "auto": "High: " + lookup,
        "natural": (
            f"In {deck}, on {diagram.code}, what goes with each of {', '.join(diagram.expected)}? "
            "Use an Item | Finding table. Give only the other name or Unresolved if uncertain."
        ),
    }


def tool_counts(text):
    """Count executed choices separately from the reader's automatic safeguards."""
    _, marker, details = text.rpartition("<details>")
    if not marker or not details.startswith("\n<summary>"):
        return Counter(no_trace=1)
    actions = re.findall(
        r"^Tool · `(find_files|get_file_outline|search_slides|find_connections|read_text_file|read_multiple_files|read_presentation_document|inspect_endpoints|inspect_strokes|trace_connections|inspect_region|read_page_text)`",
        details,
        re.M,
    )
    counts = Counter(actions)
    counts["requests_with_visual_choice"] = int(
        any(
            n.startswith("inspect_") or n in ("trace_connections", "read_page_text")
            for n in actions
        )
    )
    counts["automatic_reviews"] = len(
        re.findall(r"^Slide \d+ · connector check · detail \d+ ", details, re.M)
    )
    counts["rejected_actions"] = details.count(
        "invalid or repeated visual tool request"
    )
    return counts


def score_reply(diagram, page, mode, text):
    """Fail closed on missing citations, omitted sources or ambiguous table formats."""
    text = text.split("<details>", 1)[0]
    deck = getattr(diagram, "deck", "Assembly.pdf")
    if mode in ("search", "labels"):
        results = re.findall(
            rf"^(\d+)\. `{re.escape(deck)}` · slide (\d+)\b", text, re.M
        )
        required = page if mode == "labels" else (page,)
        ranks = {int(n): int(i) for i, n in results}
        positions = tuple(ranks.get(n) for n in required)
        last = max(positions) if all(positions) else None
        return Counter(
            queries=1,
            top1=int(1 in positions),
            top3=int(bool(last and last <= 3)),
            top5=int(bool(last and last <= 5)),
        ), positions if mode == "labels" else last
    counts = Counter(pages=1)
    sources = re.findall(
        r"(?:\[S\d+\] |`)([^`\n]+?\.(?:pdf|pptx))`? · slide (\d+)\b", text, re.I
    )
    grounded = bool(sources and set(sources) == {(deck, str(page))})
    counts["source_failure"] = int(not grounded)
    records = {}
    for name, value in re.findall(
        r"^\s*\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|\s*$", text, re.M
    ):
        key = name.strip(" *`")
        if key == "Item" or re.fullmatch("[:-]+", key):
            continue
        if key not in diagram.expected or key in records:
            counts["extra_or_duplicate"] += 1
        records[key] = value.replace("[S1]", "").strip(" *`")
    signature = []
    for name, target in diagram.expected.items():
        value = records.get(name)
        if not value:
            counts["missing"] += 1
        elif value in (
            "?",
            "Unresolved",
            "Unresolved (conflicting readings)",
            "Unresolved (conflicts with measured path)",
            "No visible connection",
        ):
            counts["abstain" if target else "withheld"] += 1
        elif value == target and grounded:
            counts["correct"] += 1
        else:
            counts["wrong" if target else "false_match"] += 1
        signature.append(value)
    exact = grounded and counts["correct"] + counts["withheld"] == len(diagram.expected)
    # Additional prose could contradict a correct-looking table. Keep the
    # extracted row score, but never certify the entire answer in that case.
    prose = [
        line
        for line in text.splitlines()
        if line.strip()
        and not line.lstrip().startswith("|")
        and not re.fullmatch(
            r"(?:\[S\d+\] |`)[^`\n]+?\.(?:pdf|pptx)`? · slide \d+(?: · revision [a-zA-Z0-9]+)?",
            line.strip(),
            re.I,
        )
    ]
    counts["extra_prose"] = int(bool(prose))
    counts["exact_pages"] = int(
        exact and not counts["extra_or_duplicate"] and not prose
    )
    return counts, (grounded, tuple(signature))


def run(modes, repeats, selected, send):
    for mode in modes:
        totals = Counter()
        start = time.monotonic()
        tasks = (
            [
                (tuple(map(int, pages.split("|"))), None, "Search: " + q)
                for q, pages in label_queries([d for _, d in selected])
            ]
            if mode == "labels"
            else [(page, d, prompts(d, page)[mode]) for page, d in selected]
        )
        for page, diagram, prompt in tasks:
            variants = set()
            for _ in range(repeats):
                text = send(prompt)
                result, signature = score_reply(diagram, page, mode, text)
                if mode in ("pinned", "auto", "natural"):
                    totals.update(tool_counts(text))
                variants.add(signature)
                totals.update(result)
            if repeats > 1:
                totals["changed_across_repeats"] += int(len(variants) > 1)
        print(f"{mode} · {time.monotonic() - start:.1f}s · {dict(totals)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send synthetic text queries to the configured Open WebUI Pipe",
    )
    parser.add_argument(
        "--mode",
        choices=("search", "labels", "pinned", "auto", "natural", "all"),
        default="search",
    )
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    parser.add_argument(
        "--case",
        action="append",
        help="Restrict replay to an assembly code. Repeat for multiple cases.",
    )
    parser.add_argument(
        "--field",
        choices=("Field.pptx", "Pixels1600.pdf", "Pixels1000.pdf"),
        help="Run the photo trials on one version of the Field test deck",
    )
    args = parser.parse_args()
    if args.field and args.mode == "labels":
        parser.error("The label-pair retrieval set belongs to Assembly only.")
    selected = list(enumerate(field_cases(args.field) if args.field else cases(), 1))
    if args.case:
        if args.mode == "labels":
            parser.error(
                "Label pairs span multiple pages. Run --mode labels without --case."
            )
        if set(args.case) - {d.code for _, d in selected}:
            parser.error("Unknown assembly code.")
        selected = [(n, d) for n, d in selected if d.code in args.case]
    modes = ["search", "pinned", "auto"] if args.mode == "all" else [args.mode]
    if args.mode == "all" and not args.case and not args.field:
        modes.insert(1, "labels")
    requests = sum(
        len(list(label_queries([d for _, d in selected])))
        if mode == "labels"
        else len(selected)
        for mode in modes
    )
    print(
        f"{requests * args.repeats} top-level requests · {', '.join(modes)}",
        flush=True,
    )
    if not args.live:
        print("Dry run. Use --live to send the questions.")
        return

    import models

    def send(question):
        response = models.post(
            "CHAT",
            "/chat/completions",
            messages=[dict(role="user", content=question)],
            stream=False,
        )
        try:
            answer = response["choices"][0]["message"]["content"]
            if isinstance(answer, str) and answer.strip():
                return answer
        except (KeyError, TypeError, IndexError):
            pass
        raise ValueError("Expected one text response from the installed Pipe.")

    try:
        run(modes, args.repeats, selected, send)
    except (models.ModelError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
