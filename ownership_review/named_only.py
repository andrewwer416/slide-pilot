"""Optionally withhold supplemental routes with an unreadable endpoint."""

from photo_review.__main__ import main
from slide_core import normalized_phrase

from .review import review


def keep(path, names):
    return not path.get("proposed") or all(
        normalized_phrase(names.get(path[key]) or "") for key in ("a", "b")
    )


def filter_report(report):
    if not report or "endpoint_review" not in report:
        return report
    extra = report["endpoint_review"]
    names = {n["id"]: n["preferred"] for n in extra["nodes"]}
    paths = [p for p in extra["paths"] if keep(p, names)]
    used = {p[key] for p in paths for key in ("a", "b")}
    nodes = [n for n in extra["nodes"] if n["id"] in used]
    if not paths:
        return dict(
            {k: v for k, v in report.items() if k != "endpoint_review"}, skipped=True
        )
    return dict(report, endpoint_review=dict(extra, paths=paths, nodes=nodes))


def measure(row, pdf):
    return filter_report(review(row, pdf))


if __name__ == "__main__":
    main(measure=measure, title="Named endpoint trial", description=__doc__)
