"""Register independent visual observations to text on the same slide."""

from difflib import SequenceMatcher

from .labels import center, dimension, union
from .spelling import clean


def token(name):
    folded = clean(name).casefold().translate(str.maketrans("’‘ʼ‛º‐‑–—", "''''°----"))
    return "".join(folded.split())


def similarity(a, b):
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 2:
        return 0.0
    if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.5 and not (len(a) > 3 and a in b):
        return 0.0
    if a in b and len(a) >= 4:
        return 0.73 + 0.24 * len(a) / len(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _variants(lines):
    for i, line in enumerate(lines):
        x, y = center(line["box"])
        w, h = dimension(line["box"])
        yield (i,), line
        if line["kind"] == "native" or line.get("separate"):
            continue
        for j, other in enumerate(lines):
            if i == j or other["kind"] == "native" or other.get("separate"):
                continue
            u, v = center(other["box"])
            ww, hh = dimension(other["box"])
            if not 0.45 < h / max(hh, 1) < 2.3:
                continue
            gx = other["box"][0] - line["box"][2]
            gy = other["box"][1] - line["box"][3]
            # Adjacent words, or two short rows forming a single title.
            if (
                -0.12 * h <= gx < 1.88 * max(h, hh) and abs(y - v) < 0.48 * max(h, hh)
            ) or (0 <= gy < 0.72 * max(h, hh) and abs(x - u) < 0.4 * max(w, ww)):
                yield (
                    (i, j),
                    dict(
                        line,
                        text=line["text"] + " " + other["text"],
                        box=list(union([line["box"], other["box"]])),
                    ),
                )


def _caption(row):
    """Keep a complete printed name when a crop also reads a data field.

    The overview and crop must agree on whole words at one edge of the
    crop. A partial word, an ordinary extra word or a number in the name
    is insufficient evidence for shortening it.
    """
    text, name = row["text"], row["ref"]
    words = text.split()
    n = len(name.split())
    if row["kind"] == "native" or not n or len(words) <= n + 1:
        return text
    if token(row.get("tool", "")) == token(text):
        return text
    for span, extra in ((words[:n], words[n:]), (words[-n:], words[:-n])):
        literal = " ".join(span)
        if token(literal) != token(name):
            continue
        if any(w in ("/", "|", "•", "·", ":") for w in extra) and any(
            c.isdigit() for w in extra for c in w
        ):
            return literal
    return text


def register(labels, readings):
    """Use only text actually observed on the slide for accepted names."""
    lines = [
        dict(label_entry, text=clean(label_entry["text"]))
        for label_entry in labels
        if token(label_entry["text"]) not in ("", "?", "-")
    ]
    words = {}
    ballots = {}
    for r, groups in enumerate(readings):
        for role, items in enumerate(groups):
            for name in items:
                k = token(name)
                if not k or k in ("-", "?"):
                    continue
                words.setdefault(k, clean(name))
                ballots.setdefault(k, set()).add((r, role))
    options = []
    for ids, ln in _variants(lines):
        u = token(ln["text"])
        for k in words:
            s = similarity(k, u)
            if s < 0.61:
                continue
            score = s + 0.03 * (ln["kind"] == "native") - 0.019 * (len(ids) > 1)
            options.append((score, k, ids, ln))
    used = set()
    chosen = {}
    indices = {}
    for score, k, ids, v in sorted(options, key=lambda x: -x[0]):
        if k in chosen:
            continue
        if used.intersection(ids):
            old = indices.get(ids)
            # A fused crop might contain two different inventory entries.
            # Don't silently mark both as placed in the same position.
            if old and score > 0.78 and similarity(old, k) > 0.78:
                ballots[old].update(ballots[k])
                chosen[k] = None
            continue
        used.update(ids)
        row = dict(v, ref=words[k], match=round(score, 3))
        row["text"] = _caption(row)
        chosen[k] = row
        indices[ids] = k
    entries = []
    for k, v in chosen.items():
        if v is None:
            continue
        votes = sorted(ballots[k])
        v["votes"] = votes
        entries.append(v)
    remainder = [label_entry for i, label_entry in enumerate(lines) if i not in used]
    unmatched = [words[k] for k in words if k not in chosen]
    return (
        sorted(
            entries,
            key=lambda label_entry: (
                center(label_entry["box"])[1],
                center(label_entry["box"])[0],
            ),
        ),
        remainder,
        unmatched,
    )
