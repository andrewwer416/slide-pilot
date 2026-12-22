"""Close visual checks for ambiguous or reversed assignment inventories."""

import json

import numpy as np

from .inventory import token
from .labels import center, dimension
from .reader import board


def contexts(image, lines, indices):
    h, w = image.shape[:2]
    images = []
    for i in indices:
        b = lines[i]["box"]
        x, y = map(round, center(b))
        width, height = dimension(b)
        sy = max(88, min(142, round(3.9 * height)))
        sx = max(154, min(286, width // 2 + round(1.8 * sy)))
        images.append(
            image[max(0, y - sy) : min(h, y + sy), max(0, x - sx) : min(w, x + sx)]
        )
    return images


def opposite_examples(session, image, question, lines, rounds=2):
    groups = [
        [i for i, label_entry in enumerate(lines) if label_entry["role"] == role]
        for role in ["item", "dest"]
    ]
    choices = []
    for attempt in range(rounds):
        ids = []
        for group in groups[:: 1 if attempt % 2 == 0 else -1]:
            ids += [
                group[round(t)]
                for t in np.linspace(0, len(group) - 1, min(3, len(group)))
            ]
        guide = {str(j + 1): lines[i]["text"] for j, i in enumerate(ids)}
        sheet = board(contexts(image, lines, ids), 420, 225)
        prompt = (
            "These six zooms show examples of both types of objects in the user's question. "
            "Identify what kind of thing we should list one by one, then give one example name printed on a zoom. "
            "Also give one example of the type we should assign them to. Ignore which examples happen to connect. "
            'Return JSON {"type":"category","example":"label","target":"category","oneTarget":"label"}. '
            "Use ? when unclear.\nUser question: "
            + question
            + "\nZoom labels: "
            + json.dumps(guide, ensure_ascii=False)
        )
        grammar = r'''"{\"type\":" word ",\"example\":" word ",\"target\":" word ",\"oneTarget\":" word "}"
word ::= "\"" [^"\\\n\r]{1,60} "\""'''
        txt = session.ask([sheet], prompt, grammar, 145, "role_examples")
        try:
            v = json.loads(txt)
        except ValueError:
            v = {}
        choices.append(v)
    ballot = []
    for d in choices:
        for k, expected in [("example", 0), ("oneTarget", 1)]:
            found = [
                j
                for j, g in enumerate(groups)
                if any(token(lines[i]["text"]) == token(d.get(k, "")) for i in g)
            ]
            if len(found) == 1:
                ballot.append(1 if found[0] == expected else -1)
    return choices, ballot


def review(session, overview, image, question, lines, observed):
    """Require the same orientation under a counterbalanced second view."""
    from .reader import describe_groups

    counts = [
        sum(label_entry["role"] == role for label_entry in lines)
        for role in ("item", "dest")
    ]
    if min(counts) < 2 or counts[0] > counts[1]:
        return lines, {"review": "none"}
    result = {"review": "examples"}
    votes = []
    if session.reader == "inkling":
        examples, votes = opposite_examples(session, image, question, lines)
        result.update(examples=examples)
        if votes and min(votes) != max(votes):
            cue = category_votes(
                question,
                [{"A": v.get("type", ""), "B": v.get("target", "")} for v in examples],
            )
            if cue:
                result.update(position_votes=votes)
                votes = cue
    else:
        groups = observed

        def overlap(terms, role):
            ref = {token(t) for t in terms}
            return sum(
                token(label_entry["text"]) in ref
                for label_entry in lines
                if label_entry["role"] == role
            )

        support = [overlap(g, "item") - overlap(g, "dest") for g in groups]
        if support[0] == support[1] or not all(groups):
            groups = [
                [
                    label_entry["text"]
                    for label_entry in lines
                    if label_entry["role"] == v
                ]
                for v in ("item", "dest")
            ]
        elif support[0] < support[1]:
            groups = groups[::-1]
        categories = []
        for order, arr in enumerate((groups, groups[::-1])):
            v = describe_groups(session, overview, question, arr)
            categories.append(v)
            option = v.get("listGroup")
            if option in ("A", "B"):
                votes.append(1 if option == "AB"[order] else -1)
        cue = category_votes(question, categories)
        result.update(review="categories", categories=categories, position_votes=votes)
        if cue:
            votes = cue
    result.update(votes=votes)
    if len(votes) >= 2 and max(votes) < 0:
        lines = [
            dict(label_entry, role="dest" if label_entry["role"] == "item" else "item")
            for label_entry in lines
        ]
        result["reverse"] = True
    return lines, result


def category_votes(question, descriptions):
    """Check model-reported categories against the noun phrases in the request.

    A/B is position-biased in small readers. Accept a category cue only when
    it picks the same side after swapping the groups.
    """
    import re

    def words(text):
        return {
            s.rstrip("s")
            for s in re.findall(r"\w+", text.casefold())
            if len(s) > 2
            and s
            not in {
                "the",
                "and",
                "name",
                "names",
                "label",
                "labels",
                "each",
                "all",
                "every",
                "type",
                "item",
                "items",
                "group",
                "for",
                "with",
                "pictured",
                "their",
                "what",
                "which",
                "into",
                "from",
            }
        }

    phrases = re.findall(
        r"\b(?:each|every|match|pair|assign|map)\s+([^,?.!;]+?)(?=\b(?:to|with|against|into|by|and|for|who|which|that)\b|[,?.!;]|$)",
        question.casefold(),
    )
    target = words(" ".join(phrases))
    if not target:
        return []
    votes = []
    for i, answer in enumerate(descriptions):
        if not isinstance(answer, dict):
            continue
        match = [
            bool(target & words(answer.get(k, "")))
            for k in "AB"[:: 1 if i == 0 else -1]
        ]
        if match[0] != match[1]:
            votes.append(1 if match[0] else -1)
    return votes if len(votes) == 2 and votes[0] == votes[1] else []
