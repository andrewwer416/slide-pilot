"""Inspect only shapes supported by both local names and physical strokes."""

from . import (
    columns,
    enclosures,
    frame_paths,
    landmarks,
    peer_read,
    reader,
    roster,
    sites,
)
from .inventory import token
from .labels import center, dimension, union


def formation(rgb, lines, subjects, surfaces):
    n = len(subjects)
    if n < 2 or n > 44:
        return
    for kind in ("outline", "filled", "illustration"):
        frames = (
            surfaces
            if kind == "outline"
            else enclosures.colored(rgb)
            if kind == "filled"
            else enclosures.captions(rgb, lines)
        )
        if not max(3, 0.80 * n) <= len(frames) <= min(48, 1.56 * n):
            continue
        groups = frame_paths.trace(rgb, frames)
        rows = [r for _, _, rs in groups for r in rs]
        if len(rows) < max(2, 0.58 * len(frames)) or len(rows) > len(frames) * 3:
            continue
        used = {a for r in rows for a in (r["a"], r["b"])}
        if len(used) < 0.78 * len(frames):
            continue
        headed = sum(1 for r in rows if any(r["flares"]))
        if kind == "illustration" and (
            headed != len(rows) or not all(r["straight"] for r in rows)
        ):
            continue
        # No single stray color component may introduce an extra layer.
        if len({v["layer"] for v in rows}) > 1:
            continue
        if headed < 0.57 * len(rows):
            continue
        uncertain = any(
            len({a for r in rs for a in (r["a"], r["b"])}) < len(ports)
            for _, ports, rs in groups
        )
        return kind, frames, rows, uncertain


def readings(session, rgb, frames, lines, words, loose):
    found = {}
    for i, frame in enumerate(frames):
        printed = [
            ln
            for ln in lines
            if token(ln["text"]) in words and frame.has(center(ln["box"]))
        ]
        if len(printed) == 1:
            key = token(printed[0]["text"])
            found[i] = dict(printed[0], text=words[key])
            continue
        local = sorted(
            [v for v in lines + loose if frame.has(center(v["box"])) and v.get("text")],
            key=lambda v: (v["box"][1], v["box"][0]),
        )
        if not local:
            continue
        # A title may cover several rows. A compound label is never
        # completed from a roster prefix with a missing word.
        for n in range(min(len(local), 4), 0, -1):
            key = token(" ".join(v["text"] for v in local[:n]))
            if key in words:
                found[i] = dict(
                    text=words[key],
                    box=list(union([v["box"] for v in local[:n]])),
                    kind="visual",
                    read="local rows",
                )
                break
        if i in found:
            continue
        if len(local) <= 3 and all(roster.corroborated(v) for v in local):
            # Require close, non-overlapping baselines, not separate
            # fields printed across the width of a card.
            if all(
                -2 <= b["box"][1] - a["box"][3] < dimension(a["box"])[1]
                for a, b in zip(local, local[1:])
            ):
                text = " ".join(v["text"] for v in local)
                if len(text) <= 68:
                    found[i] = dict(
                        text=text,
                        box=list(union([v["box"] for v in local])),
                        kind="visual",
                        read="local agreement",
                    )
    if len(found) < 0.45 * len(frames):
        return
    if len(found) < len(frames) and loose:
        from . import unlisted

        for word in unlisted.proposals(frames, lines, loose, list(words.values())):
            choices = [i for i, f in enumerate(frames) if f.has(center(word["box"]))]
            if len(choices) == 1:
                found.setdefault(choices[0], word)
    crops = {}
    anchored = found.copy()
    sites = {}
    for i, frame in enumerate(frames):
        if i in found:
            continue
        s = columns.letters(rgb, frame)
        guided = roster.title_site(frames, anchored, frame)
        if guided:
            fits, peers = guided
            registered = [
                v
                for v in loose
                if frame.has(center(v["box"]))
                and fits(v["box"])
                and roster.corroborated(v)
            ]
            if len(registered) == 1:
                found[i] = dict(registered[0], read="repeated position")
                continue
            same = [b for b in s if fits(b)]
            if len(same) == 1:
                sites[i] = peers
                s = same
            elif len(s) > 1:
                continue
        if s:
            b = list(union(s if len(s) <= 4 else s[:1]))
            # Some glyphs are extremely narrow, especially a capital I.
            # Include a small border for strokes at a subpixel location.
            dx = max(2, round(0.1 * dimension(b)[1]))
            x, y, u, v = frame.box
            crops[i] = [
                max(x, b[0] - dx),
                max(y, b[1] - dx),
                min(u, b[2] + dx),
                min(v, b[3] + dx),
            ]
    if len(crops) > 15:
        return
    pending = []
    if crops:
        for i, guesses in zip(crops, landmarks.glyph_readings(rgb, crops.values())):
            k = landmarks.choice(guesses, words)
            if k:
                found[i] = dict(text=words[k], box=crops[i], kind="visual", read="zoom")
            elif (new := peer_read.stable(guesses)) and all(
                v.isalnum() or v in " ?_-" for v in new
            ):
                found[i] = dict(
                    text=new, box=crops[i], kind="visual", read="repeated zoom"
                )
            elif i in sites:
                witness = peer_read.neighbor_case(guesses, sites[i])
                if witness:
                    found[i] = dict(
                        text=witness,
                        box=crops[i],
                        kind="visual",
                        read="repeated position",
                    )
                else:
                    pending.append(i)
            else:
                pending.append(i)
    if pending and len(session.calls) < 31:
        crops_rgb = [landmarks.local(rgb, crops[i], 0.22) for i in pending]
        for i, s in zip(pending, reader.transcribe(session, crops_rgb)):
            k = token(s)
            if k in words:
                found[i] = dict(
                    text=words[k], box=crops[i], kind="visual", read="transcribe"
                )
    return found, dict(zoom=len(crops), requested=len(pending))


def resolve(session, rgb, lines, subjects, surfaces, loose=()):
    words = {token(v): v for v in subjects if token(v) not in ("", "?", "-")}
    if len(words) != len(subjects) or len(lines) < 1:
        return
    portraits = roster.illustrated(lines, loose)
    plan = formation(rgb, lines + portraits, subjects, surfaces)
    if not plan:
        return
    kind, frames, rows, uncertain = plan
    out = readings(session, rgb, frames, lines, words, list(loose))
    if not out:
        return
    found, work = out
    printed = {token(v["text"]) for v in found.values()}
    if len(found) != len(printed) or len(found) < 0.70 * len(frames):
        return
    if len(set(words) & printed) < 0.65 * len(words):
        return
    names = [
        dict(
            found.get(i, dict(text=None, box=list(f.box))),
            role="node",
            surface=list(f.box),
        )
        for i, f in enumerate(frames)
    ]
    return sites.finalize(
        names,
        rows,
        True,
        subjects,
        dict(landmarks=len(frames), tested=len(rows), convention=kind, **work),
        uncertain,
    )


def inspect(session, rgb, lines, subjects, surfaces=None, loose=()):
    if surfaces is None:
        surfaces = enclosures.find(rgb)
    return columns.resolve(
        session, rgb, subjects, True, surfaces, lines + list(loose)
    ) or resolve(session, rgb, lines, subjects, surfaces, loose)


def repeated_breaks(profiles, row):
    """The solid contour pass cannot explain a dashed connector. Test the
    proposed walk on the page itself. A single large hole is insufficient.
    """
    import numpy as np

    from . import dashes, proof

    if row.get("native"):
        return proof.walkable(row)
    votes = set(row.get("support", ()))
    if len(votes) < 3 and not {"broken", "pattern"} <= votes:
        return False
    if not proof.walkable(row):
        return False
    signal = dashes.sample(profiles, proof.route(row))
    if signal is None:
        return False
    on, _ = signal
    # Discard partial end runs, where a real head or an object may cut a
    # dash short. Require both stable spacing and repeated changes of state.
    limits = np.r_[0, np.flatnonzero(np.diff(on)) + 1, len(on)]
    lengths = np.diff(limits)[1:-1]
    gaps = lengths[~on[limits[1:-2]]]
    marks = lengths[on[limits[1:-2]]]
    if len(gaps) < 3 or len(marks) < 2:
        return False
    gap = np.median(gaps)
    painted = np.median(marks)
    if not 1.8 <= gap <= 28 or not 3 <= painted < 68:
        return False
    if len(votes) < 3:
        # The same long dash sequence can be invisible to all solid
        # views. Require a tight period on many independent repetitions.
        if len(gaps) < 10 or np.mean(abs(gaps - gap) <= max(1, 0.26 * gap)) < 0.81:
            return False
        if np.mean(abs(marks - painted) <= max(1, 0.28 * painted)) < 0.76:
            return False
    return bool(
        np.max(gaps) < max(10, 2.7 * gap)
        and np.mean(np.abs(gaps - gap) < max(2, 0.65 * gap)) >= 0.57
        and np.mean(np.abs(marks - painted) < max(4, 0.62 * painted)) >= 0.60
    )


def continuous(profiles, row):
    """Require agreement across scales and one uninterrupted pigment.

    A multi-color stroke mask can break even on continuous edges near
    anti-aliased arrowheads. Do not bridge a missing stretch or switch
    onto a differently painted branch.
    """
    import numpy as np

    from . import dashes, patterns, proof

    votes = set(row.get("support", ()))
    if not {"pattern", "standard", "larger", "smaller", "color"} <= votes:
        return False
    if len(votes) < 7 or not proof.walkable(row):
        return False
    pts = proof.route(row)
    signal = dashes.sample(profiles, pts)
    if signal is None:
        return False
    on, c = signal
    if len(on) < 42 or not on.all() or np.ptp(c) < 28:
        return False
    x, y = patterns.samples(pts)
    return same_paint(profiles, x, y, c)


def same_paint(profiles, x, y, c):
    import numpy as np

    h, w = profiles.ridge.shape
    if np.any((x < 0) | (y < 0) | (x >= w) | (y >= h)):
        return False
    # A sampled polyline may lie a pixel off the stroke's center.
    # Use the same cross-shaped aperture as the ridge measurement.
    delta = np.min(
        [
            np.max(
                abs(profiles.rgb[(y + v).clip(0, h - 1), (x + u).clip(0, w - 1)] - c),
                axis=1,
            )
            for u, v in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        ],
        axis=0,
    )
    same = delta <= 42
    return bool(
        np.mean(same) > 0.93
        and np.diff(np.r_[-1, np.flatnonzero(same), len(x)]).max() < 7
    )


def through_caption(profiles, row, lines):
    """Confirm a path masked by one printed note with visible paint on both sides.

    The candidate must already have passed the local tangent, role,
    topology and competing path checks. A note can't explain another
    break on the same route or conceal one of its subject panels.
    """
    import numpy as np

    from . import dashes, patterns, proof
    from .labels import area, cover

    if len(row.get("bridges", ())) != 1 or row.get("junction"):
        return False
    patch = row["bridges"][0]
    if not patch.get("trials") or not patch.get("note") or not patch.get("ends"):
        return False
    if not {"pattern", "outer", "solid"} <= set(row.get("support", ())):
        return False
    if token(patch["note"]) in {token(v["text"]) for v in lines}:
        return False
    if any(area(cover(patch["box"], v["surface"])) for v in lines):
        return False
    if not proof.walkable(row):
        return False
    pts = proof.route(row)
    sample = dashes.sample(profiles, pts)
    if sample is None:
        return False
    on, c = sample
    if np.ptp(c) < 28:
        return False
    x, y = patterns.samples(pts)
    a, b, u, v = patch["box"]
    inside = np.flatnonzero((x >= a - 4) & (x <= u + 4) & (y >= b - 4) & (y <= v + 4))
    if not 8 <= len(inside) <= min(112, 0.24 * len(on)) or np.any(np.diff(inside) > 1):
        return False
    left, right = inside[0], inside[-1] + 1
    if min(left, len(on) - right) < 47:
        return False
    return all(
        on[side].all() and same_paint(profiles, x[side], y[side], c)
        for side in (slice(None, left), slice(right, None))
    )


def common_contacts(rows, verified, slots):
    """Do the two methods agree on the contacts they both found?"""
    from math import dist

    def aligned(primary, witness):
        indices = slots[witness["a"]], slots[witness["b"]]
        if set(indices) != {primary["a"], primary["b"]}:
            return False
        ends = witness.get("ends", ())
        if len(ends) != 2:
            return False
        if indices[0] != primary["a"]:
            ends = ends[::-1]
        return max(dist(p, q) for p, q in zip(primary["ends"], ends)) <= 19

    return all(any(aligned(row, other) for other in verified) for row in rows)


def cross_check(result, names):
    style = result.get("inspection", {}).get("convention")
    if style in ("outline", "registered"):
        return True
    if style != "panel inscriptions" or not result.get("incomplete"):
        return False
    # A second independent physical pass is useful for a partial panel
    # reading only if it can identify the same set of distinct inscriptions.
    ids = {token(r["text"]) for r in result["lines"]}
    return len(ids) == len(names) == len(result["lines"]) and ids == {
        token(n["text"]) for n in names
    }


def supplement(solid, names, verified, profiles):
    """Use the other measurement only for independently supported styles.

    Require the same registered objects. Never invent a match by connecting
    pieces from two different walks. Alternative readings of the same pair
    do not double its count.
    """
    from . import decision
    from .labels import box_dist

    lines = solid["lines"]
    index = {token(v["text"]): i for i, v in enumerate(lines)}
    if len(index) != len(lines):
        return solid

    def registered(name):
        i = index.get(token(name["text"]))
        if i is None or not lines[i].get("surface"):
            return
        if box_dist(lines[i]["surface"], center(name["box"])) > 3:
            return
        return i

    slots = [registered(v) for v in names]
    known = {i for i in slots if i is not None}
    if len(known) != sum(i is not None for i in slots):
        return solid
    panels = solid["inspection"].get("convention") == "panel inscriptions"
    if panels and (
        len(known) != len(lines) or not common_contacts(solid["rows"], verified, slots)
    ):
        return solid
    covered = {
        tuple(sorted((r["a"], r["b"]))) for r in solid["rows"] if r["b"] is not None
    }
    updates = []
    for row in verified:
        a, b = slots[row["a"]], slots[row["b"]]
        if a is None or b is None or a == b:
            continue
        key = tuple(sorted((a, b)))
        if key in covered:
            continue
        ends = row.get("ends", [])
        if len(ends) != 2:
            continue
        gap = min(
            max(box_dist(lines[i]["surface"], p) for i, p in zip(key, pair))
            for pair in (ends, ends[::-1])
        )
        if gap > 26:
            continue
        if panels and row.get("bridges"):
            if gap > 19 or not through_caption(profiles, row, lines):
                continue
        elif not repeated_breaks(profiles, row):
            if gap > 21 or len(known) != len(lines) or not continuous(profiles, row):
                continue
        updates.append(dict(row, a=a, b=b))
        covered.add(key)
    if not updates:
        return solid
    rows = solid["rows"] + updates
    if (
        panels
        and not solid.get("unplaced")
        and not solid.get("unread_sites")
        and len({r[k] for r in rows for k in ("a", "b")}) == len(lines)
    ):
        solid = dict(solid, state="network", incomplete=False)
    return dict(
        solid,
        rows=rows,
        pairs=decision.format_pairs(lines, rows),
        inspection=dict(solid["inspection"], additional_paths=len(updates)),
    )
