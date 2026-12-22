"""Collect local, ungrouped observations for multi-step network diagrams."""

import json

from . import inventory, labels, reader, spelling

SUBJECTS = r'''"{\"kind\":" kind ",\"subjects\":" names "}"
kind ::= "\"diagram\"" | "\"table\"" | "\"chart\"" | "\"other\""
names ::= "[" (word ("," word){0,36})? "]"
word ::= "\"" [^"\\\n\r]{1,68} "\""'''


def overview(session, image, question):
    prompt = (
        "Inspect the visible slide. Is this a connection diagram, a table, a numerical chart, or other material? "
        "In a diagram, list the printed names of the individual nodes, pictures or stages, including unconnected ones. "
        "Copy the nearby label for each picture. Skip headings, notes about the lines, and decorations. "
        "For other material use an empty list. Do not propose connections. "
        'Use JSON such as {"kind":"diagram","subjects":["a name","a label"]}.\nQuestion: '
        + question
    )
    text = session.ask([image], prompt, SUBJECTS, 550, "subjects_inventory")
    try:
        data = json.loads(text)
        kind = data["kind"]
        if kind not in ("diagram", "table", "chart", "other") or not isinstance(
            data["subjects"], list
        ):
            raise ValueError
        return kind, [
            t.strip()
            for t in data["subjects"][:37]
            if isinstance(t, str) and 0 < len(t.strip()) < 69 and t.isprintable()
        ]
    except (ValueError, KeyError, TypeError):
        return "unknown", []


def collect(session, image, question, rgb, regions):
    kind, subjects = overview(session, image, question)
    ids = labels.visible_chips(rgb, regions)
    reader.read_chips(session, rgb, regions, ids)
    for start in range(0, len(ids), 32):
        batch = ids[start : start + 32]
        names = spelling.glyphs(
            [spelling.glyph_chip(rgb, regions[i]["box"]) for i in batch]
        )
        for i, (word, scores) in zip(batch, names):
            regions[i].update(tool=word, confidence=[round(v, 4) for v in scores])
    return kind, subjects, regions


def names(kind, subjects, regions):
    observed = [[subjects, []]]
    entries = spelling.corroborate(regions, observed)
    names, loose, unused = inventory.register(entries, observed)
    for label in names + loose:
        label.update(text=spelling.choose_word(label), role="node")
    return names, loose, unused


def zoom_regions(rgb, layers):
    """Reuse the second stroke pass to check missed or merged text regions."""
    boxes = labels.printed(layers)
    output = []
    for start in range(0, len(boxes), 20):
        part = boxes[start : start + 20]
        readings = spelling.glyphs([spelling.glyph_chip(rgb, r["box"]) for r in part])
        for line, (word, conf) in zip(part, readings):
            if not word:
                continue
            output.append(
                dict(line, tool=word, confidence=[round(float(v), 4) for v in conf])
            )
    return output


def printed(word):
    # A wire abutting a label can be read as a dash. Only strip the
    # surrounding ink in a comparison with independently observed text.
    return inventory.token(word).strip("-_~|ˉ—–<>")


def reconcile(kind, subjects, regions, zoom=()):
    """Locate node names before any path is considered. Rich pictures can
    get multiple nearby readings. Prefer real glyphs at the reported site.
    """
    if kind in ("table", "chart", "other") and not subjects:
        return [], [], []
    # A constrained decoder occasionally repeats the JSON field
    # separator at the beginning of every item. Discard it only when
    # several independently printed words confirm the shorter readings.
    if len(subjects) >= 3 and sum(w.startswith(":") for w in subjects) >= 0.8 * len(
        subjects
    ):
        visible = {printed(r.get("text", "")) for r in regions} | {
            printed(v.get("tool", "")) for v in zoom
        }
        if (
            sum(
                printed(w[1:]) in visible
                for w in subjects
                if w.startswith(":") and printed(w) not in visible
            )
            >= 3
        ):
            subjects = [
                w[1:].strip() if w.startswith(":") and printed(w) not in visible else w
                for w in subjects
            ]
    observed = [[subjects, []]]
    raw = spelling.corroborate(regions, observed)

    def rank(line):
        a = printed(line.get("text", ""))
        b = printed(line.get("tool", ""))
        return (line.get("kind") == "native", a == b, inventory.similarity(a, b))

    raw.sort(key=rank, reverse=True)
    # A reader may have put an entire arrow expression into a subject cell.
    # Split only into independently printed names, without preserving any edges.
    import re

    visible = {inventory.token(t["text"]) for t in raw}
    singles = []
    for word in subjects:
        pieces = re.split(r"\s*(?:[-=]+>|→|↔|<-)\s*", word)
        if len(pieces) > 1 and all(inventory.token(t) in visible for t in pieces):
            singles.extend(pieces)
        else:
            singles.append(word)
    observed = [[singles, []]]
    chosen, loose, unused = inventory.register(raw, observed)
    for line in chosen:
        line.update(role="node")
        if line["kind"] == "native":
            continue
        key = inventory.token(line["ref"])
        if key == inventory.token(line["text"]):
            continue
        if (
            printed(line["text"]) == printed(line.get("tool", "")) == key
            and len(key) > 2
            and line.get("confidence")
            and min(line["confidence"][0], line["confidence"][-1]) < 0.77
        ):
            line.update(text=line["ref"], discovery="line crosses the name crop")
            continue
        # A close crop may have included a character from a neighboring
        # symbol. Look for an independent reading in a tighter window.
        for z in zoom:
            if inventory.token(z["tool"]) != key and printed(z["tool"]) != key:
                continue
            if labels.area(labels.cover(z["box"], line["box"])) <= 0.51 * min(
                labels.area(z["box"]), labels.area(line["box"])
            ):
                continue
            line.update(z, text=line["ref"], discovery="tighter crop")
            break
        else:
            line["text"] = spelling.choose_word(line)
    for word in unused.copy():
        key = inventory.token(word)
        if len(key) < 2:
            continue
        candidates = []
        for z in zoom:
            if inventory.token(z["tool"]) != key and printed(z["tool"]) != key:
                continue
            if any(labels.contains(t["box"], labels.center(z["box"])) for t in chosen):
                continue
            candidates.append(z)
        if len(candidates) != 1:
            continue
        chosen.append(
            dict(
                candidates[0],
                role="node",
                text=word,
                ref=word,
                discovery="independent print region",
                votes=[(0, 0)],
                match=1.0,
            )
        )
        unused.remove(word)
    for t in loose:
        t.update(role="node")
    return (
        sorted(
            chosen,
            key=lambda v: (labels.center(v["box"])[1], labels.center(v["box"])[0]),
        ),
        loose,
        unused,
    )


def peers(rgb, lines, reserve):
    """A model may name a tiny heading inside a screenshot and omit the
    actual caption underneath it. Compare each with repeated nearby type."""
    if not 4 <= len(lines) <= 42:
        return lines
    import math

    from . import roles

    choices = [
        v
        for v in reserve
        if len(printed(v["text"])) >= 2 and labels.dimension(v["box"])[1] >= 9
    ]
    if not choices or len(choices) > 70:
        return lines
    all_ = lines + choices
    f = roles.features(rgb, all_, [])
    out = list(lines)
    for i, label_entry in enumerate(lines):

        def same(j):
            return [
                k
                for k in range(len(lines))
                if k != i
                and 0.77 < f[k]["h"] / f[j]["h"] < 1.29
                and roles.similarity(f[k], f[j]) > 0.52
            ]

        if len(same(i)) > 1:
            continue
        options = []
        for j in range(len(lines), len(all_)):
            if not 1.36 < f[j]["h"] / f[i]["h"] < 3.2:
                continue
            if math.hypot(f[j]["x"] - f[i]["x"], f[j]["y"] - f[i]["y"]) > 235:
                continue
            if any(
                k != i
                and math.hypot(f[j]["x"] - f[k]["x"], f[j]["y"] - f[k]["y"]) < 113
                for k in range(len(lines))
            ):
                continue
            similar = same(j)
            if (
                len(similar) < 3
                or sum(
                    abs(f[j]["y"] - f[k]["y"]) < 47 or abs(f[j]["x"] - f[k]["x"]) < 50
                    for k in similar
                )
                < 2
            ):
                continue
            if all_[j]["kind"] != "native" and printed(
                all_[j].get("tool", "")
            ) != printed(all_[j]["text"]):
                continue
            options.append(j)
        if len(options) == 1:
            out[i] = dict(
                all_[options[0]],
                role="node",
                discovery="repeated caption",
                ref="",
                match=0.0,
                votes=[],
            )
    return out


def repeats(names, loose, observed):
    """A repeated name at two distant sites can have distinct neighbors."""
    from collections import Counter
    from math import dist

    counts = Counter(printed(s) for s in observed)
    found = Counter(printed(s["text"]) for s in names)
    extra = []
    for label in loose:
        key = printed(label["text"])
        if not key or not found[key]:
            continue
        if label.get("kind") != "native" and printed(label.get("tool", "")) != key:
            continue
        if len(key) < 2 or found[key] >= max(2, counts[key]):
            continue
        same = [s for s in names + extra if printed(s["text"]) == key]
        if any(
            dist(labels.center(label["box"]), labels.center(s["box"])) < 91
            for s in same
        ):
            continue
        h = labels.dimension(label["box"])[1]
        if counts[key] <= 1 and not any(
            0.68 < h / max(1, labels.dimension(t["box"])[1]) < 1.46 for t in same
        ):
            continue
        if any(
            labels.contains(t["box"], labels.center(label["box"]), 6)
            for t in names + extra
        ):
            continue
        extra.append(label)
        found[key] += 1
    return names + [
        dict(s, discovery="repeated name", role="node", ref="", match=0.0, votes=[])
        for s in extra
    ], [v for v in loose if v not in extra]


def fallback(kind, names, loose, rgb):
    """If the overview reader failed to enumerate labels in a diagram,
    recover an inventory from original print and independent crop readings."""
    if kind != "diagram" or len(names) >= 2:
        return names, loose
    added = []
    for label in loose:
        a = printed(label["text"])
        b = printed(label.get("tool", ""))
        if len(a) < 2 or not any(c.isalnum() for c in a):
            continue
        x, y = labels.center(label["box"])
        if y < rgb.shape[0] * 0.125 or y > rgb.shape[0] * 0.94:
            continue
        w, h = labels.dimension(label["box"])
        if h < 10 or h > 74 or w > rgb.shape[1] * 0.36:
            continue
        if label["kind"] != "native" and inventory.similarity(a, b) < 0.79:
            continue
        added.append(label)
    if not 3 <= len(added) <= 38:
        return names, loose
    return names + [
        dict(a, role="node", discovery="region inventory", ref="", match=0.0, votes=[])
        for a in added
    ], [s for s in loose if s not in added]


def captions(names, panels):
    """In a gallery of labeled screenshots, tiny UI text belongs to the
    screen. A repeated external caption names the object at the endpoint."""
    if len(names) < 5 or len(panels) < 3:
        return names
    candidates = []
    for panel in panels:
        b = panel["box"]
        w, h = labels.dimension(b)
        if not (93 < w < 415 and 57 < h < 270):
            continue
        x, y = labels.center(b)
        options = []
        for i, line in enumerate(names):
            q = line["box"]
            u, v = labels.center(q)
            if abs(x - u) > w * 0.32 or not 0 <= abs(y - v) - h * 0.5 < 51:
                continue
            a, c = labels.dimension(q)
            if a > w * 1.5 or c > h * 0.50 or c < 11:
                continue
            if line["kind"] != "native" and printed(line["text"]) != printed(
                line.get("tool", "")
            ):
                continue
            options.append(i)
        if len(options) == 1:
            candidates.append((options[0], b))
    if len({i for i, b in candidates}) < 3:
        return names
    inside = set()
    for j, line in enumerate(names):
        if line["kind"] == "native":
            continue
        label, tool = map(printed, (line["text"], line.get("tool", "")))
        if inventory.similarity(label, tool) > 0.50:
            continue
        q = line["box"]
        if not any(
            labels.area(labels.cover(q, b)) > 0.84 * labels.area(q)
            for i, b in candidates
            if i != j
        ):
            continue
        inside.add(j)
    return [v for j, v in enumerate(names) if j not in inside]
