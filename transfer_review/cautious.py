"""Optional withholding of inferred joins between two text-only subjects."""

from .review import review as full

JOIN_METHODS = frozenset(
    {
        "inferred across clipped annotation",
        "inferred between aligned strokes at note",
    }
)


def screen(evidence):
    nodes = {n["id"]: n for n in evidence["nodes"]}
    paths = []
    for p in evidence["paths"]:
        if (
            p.get("proposed")
            and p.get("method") in JOIN_METHODS
            and all(nodes[p[k]].get("bare") for k in ("a", "b"))
        ):
            continue
        paths.append(p)
    used = {p[k] for p in paths for k in ("a", "b")}
    return dict(evidence, nodes=[v for k, v in nodes.items() if k in used], paths=paths)


def review(row, pdf):
    report = full(row, pdf)
    if not (report or {}).get("endpoint_review"):
        return report
    screened = screen(report["endpoint_review"])
    return dict(report, endpoint_review=screened) if screened["paths"] else None


if __name__ == "__main__":
    from photo_review.__main__ import main

    main(measure=review, title="Slide Pilot · Cautious trial", description=__doc__)
