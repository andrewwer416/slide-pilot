"""A named question still needs the rest of the slide to disambiguate the path."""

from .scope import find_focus


def whole(question):
    return (
        "Match each member of the set to the corresponding destination on this slide. "
        "Keep unconnected members. The user will look up one of these relationships afterward. "
        "Use this question for the types of objects involved: " + question
    )


def project(result, question):
    result = dict(result, question=question, request="lookup")
    lines = result.get("lines", [])
    ids = find_focus(lines, question)

    def miss(message):
        return dict(result, state="unresolved", reason=message, pairs=[], rows=[])

    if len(ids) != 1:
        return miss("A unique visible name is required")
    j = ids[0]
    role = lines[j].get("role")
    if role == "item":
        components = [
            (p, row)
            for p, row in zip(result["pairs"], result.get("rows", []))
            if row["a"] == j
        ]
    else:
        components = [
            (p, row)
            for p, row in zip(result["pairs"], result.get("rows", []))
            if row["b"] == j
        ]
    if not components:
        return miss("No complete association was verified for the requested label.")
    return dict(
        result,
        pairs=[p for p, _ in components],
        rows=[r for _, r in components],
        state="partial"
        if any(r["reason"] not in ("matched", "unconnected") for _, r in components)
        else "matched",
    )
