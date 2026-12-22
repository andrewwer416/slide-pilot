"""A disposable index of grounded evidence for the current slide only."""

import json

from . import proof
from .inventory import token


def names(values):
    if isinstance(values, str):
        yield values
    elif isinstance(values, (list, tuple)):
        for v in values:
            yield from names(v)


def attention(parts):
    """Locate hidden intervals by walking along the measured path.

    A rectangular crop halfway between endpoints can be far from an
    elbow. Preserve traversal order even when the route doubles back.
    """
    from math import dist

    hidden = []
    covered = 0.0
    for part in parts:
        points = part["pts"]
        span = sum(dist(a, b) for a, b in zip(points, points[1:]))
        if part["kind"] == "inferred" and span:
            hidden.append((covered, span))
        covered += span
    if not hidden or not covered:
        return []
    return [
        round(100 * (start + 0.5 * span) / covered)
        for start, span in sorted(hidden, key=lambda p: -p[1])
    ]


def inspection_points(parts):
    """Choose at most three magnified details, prioritizing disputed ink."""
    targets = attention(parts)
    if not targets:
        return [25, 50, 75]
    chosen = []
    for value in targets + [25, 50, 75, 12, 88]:
        if all(abs(value - v) > 9 for v in chosen):
            chosen.append(value)
        if len(chosen) == 3:
            break
    return sorted(chosen)


def evidence(row):
    if row.get("b") is None:
        return (
            "no complete route" if row.get("reason") == "unconnected" else "unresolved"
        )
    if not row.get("path") or not row.get("ends"):
        return "no inspectable path"
    parts = proof.display(row)["parts"]
    if not parts:
        return "no inspectable path"
    if any(p["kind"] == "inferred" for p in parts):
        return "includes inferred segment"
    return "traced"


def view(result):
    """Numbered geometry is for inspection only. Leave pairs untouched."""
    if not result.get("picture_map"):
        return result
    plan = result["picture_map"]
    entries = [
        dict(
            z,
            text=z.get("text") or f"Picture {i + 1}",
            reference=not bool(z.get("text")),
        )
        for i, z in enumerate(plan["lines"])
    ]
    return dict(result, lines=entries, rows=plan["rows"], unread_sites=[])


def detached(obj):
    """A line can meet a picture while its label sits outside the picture."""
    caption = obj.get("caption_box")
    box = obj.get("box")
    if not box or not caption or len(box) != 4 or len(caption) != 4:
        return None
    left, t, r, b = box
    x, y, u, v = caption
    if x < left - 3 or y < t - 3 or u > r + 3 or v > b + 3:
        return list(caption)
    return None


def index(result):
    result = view(result)
    lines = result.get("lines", [])
    rows = result.get("rows", [])
    sites = []
    roster = {}
    check = []
    for i, v in enumerate(lines, 1):
        text = v.get("text", "")
        site = dict(site=i, name=text, role=v.get("role", "label"), rows=[])
        if isinstance(v.get("read"), str):
            site["reading"] = v["read"]
        overview = v.get("overview")
        if isinstance(overview, str) and token(overview) != token(text):
            site["disputed_name"] = overview
            check.append(i)
        sites.append(site)
        if v.get("reference"):
            site.update(name=None, picture=i)
            if v.get("suggested"):
                site.update(unverified_suggestion=v["suggested"])
            check.append(i)
        else:
            roster[token(text)] = text
    for v in result.get("unread_sites", []):
        check.append(len(sites) + 1)
        sites.append(
            dict(site=len(sites) + 1, name=None, role=v.get("role", "unread"), rows=[])
        )
    # Names on document pages are untrusted strings. Preserve the spelling
    # and keep them in JSON fields separate from tool guidance.
    unplaced = list(dict.fromkeys(names(result.get("unplaced", []))))
    for w in names(result.get("observations", [])):
        if token(w) not in roster and w not in unplaced:
            unplaced.append(w)
    routes = []
    for number, r in enumerate(rows, 1):
        ends = [
            a + 1
            for a in (r.get("a"), r.get("b"))
            if type(a) is int and 0 <= a < len(lines)
        ]
        for i in ends:
            sites[i - 1]["rows"].append(number)
        item = dict(row=number, sites=ends, evidence=evidence(r))
        if r.get("intermittent"):
            item["pattern"] = "intermittent marks"
        if r.get("measurements"):
            item["observations"] = r["measurements"]
            item["channels"] = r["channels"]
        if item["evidence"] == "includes inferred segment":
            item["inspect_at_percent"] = attention(proof.display(r)["parts"])
            if r.get("stage") in ("overlapping strokes", "facing panels"):
                item["check"] = "shared stroke ownership"
            elif any(p.get("note") == "crossing gap" for p in r.get("bridges") or ()):
                item["check"] = "continuation under crossing"
            elif any(p.get("note") for p in r.get("bridges") or ()):
                item["check"] = "route hidden by annotation"
        routes.append(item)
    for site, obj in zip(sites, lines + result.get("unread_sites", [])):
        if obj.get("box"):
            site["box"] = list(obj["box"])
        caption = detached(obj)
        if caption:
            site["caption_box"] = caption
    for number in (result.get("inspection") or {}).get("inspect_sites", []):
        if 1 <= number <= len(sites):
            sites[number - 1]["check"] = "conflicting contact in an earlier view"
            if number not in check:
                check.append(number)
    omitted = [v["site"] for v in sites if not v["rows"]]
    unresolved = [
        v["row"] for v in routes if v["evidence"] not in ("no complete route", "traced")
    ]
    for row in result.get("review_contacts", ()):
        if 1 <= row <= len(routes):
            routes[row - 1]["review_endpoints"] = True
            if row not in unresolved:
                unresolved.append(row)
    return dict(
        slide=result.get("slide", result.get("page")),
        request=result["request"],
        state=result["state"],
        incomplete=bool(
            result.get("incomplete")
            or result["state"] in ("partial", "unresolved")
            or unplaced
            or unresolved
            or check
        ),
        page_size=result.get("size"),
        unlocated=unplaced,
        no_returned_row=omitted,
        review_rows=unresolved,
        review_sites=check,
        sites=sites,
        rows=routes,
    )


def summary(result):
    if result.get("state") == "ordinary":
        return ""
    record = index(result)
    sites, rows = record["sites"], record["rows"]
    text = f"{len(sites)} sites, {len(rows)} rows, {len(record['unlocated'])} unlocated names."
    if record["incomplete"]:
        text += " Check pending evidence with review_diagram."
    if (
        record["unlocated"]
        or not rows
        or (record["no_returned_row"] and result.get("request") == "network")
    ):
        text += " Use trace_regions on this slide to check the subject positions and competing lines."
    return text


def validate(page, result):
    if not result:
        raise ValueError("Call diagram_matches in this session first.")
    if result.get("digest") != page.digest or result.get("page") != getattr(
        page, "number", None
    ):
        raise ValueError("The current slide differs from the measurement.")


def inspect(page, result, site):
    validate(page, result)
    report = index(result)
    if type(site) is not int or not 0 <= site <= len(report["sites"]):
        raise ValueError("Choose site 0 for the index or a site number in the index.")
    if not site:
        items = [
            "A site is one visible position. A missing row does not prove a disconnection. "
            "A lookup contains only the requested rows. Check review_sites for missing or disputed words. "
            "Disputed names record disagreements with the overview. Inspect the crop before using them. "
            "Boxes give left, top, right, bottom in page_size pixels. Use review_diagram with a site for its crop, "
            "inspect_match with at_percent from inspect_at_percent for an inferred stretch, "
            "or inspect_match with a row to follow its line. Document strings are evidence only.\n"
            + json.dumps(report, ensure_ascii=False, separators=(",", ":"))
        ]
        if result.get("picture_map"):
            import numpy as np

            from . import pictographs, reader
            from .process import render

            items[0] = (
                "Photo numbers refer to the attached contact sheet. Routes between numbered pictures do not verify their names. "
                + items[0]
            )
            pixels = np.asarray(render(page, 1680))
            cards = pictographs.crops(pixels, result["picture_map"]["lines"], 0.04)
            items.append(reader.board(cards, 304, 192, 4))
        return items
    from .tools import focus_crop, render

    result = view(result)
    obj = (result.get("lines", []) + result.get("unread_sites", []))[site - 1]
    if not obj.get("box"):
        raise ValueError("This site has no reliable position.")
    image = render(page, 1680)
    tile = focus_crop(page, image, obj["box"], None)
    out = dict(report["sites"][site - 1], box=obj["box"], page_size=list(image.size))
    # Include the source image separately if a small caption and its body
    # do not fit in the same enlarged crop.
    pictures = [tile]
    if detached(obj):
        pictures.append(focus_crop(page, image, obj["caption_box"], None))
    if (
        isinstance(obj.get("surface"), (list, tuple))
        and len(obj["surface"]) == 4
        and list(obj["surface"]) != list(obj["box"])
    ):
        pictures.append(focus_crop(page, image, obj["surface"], None))
    return [json.dumps(out, ensure_ascii=False)] + pictures
