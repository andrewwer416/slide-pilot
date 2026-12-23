"""One bounded visual workspace. No prior deck or separate answer source is read."""

import time

import cv2
import numpy as np

from . import (
    anchors,
    backend,
    caption_strips,
    checks,
    composite,
    conflicts,
    decision,
    focus,
    gallery,
    geometry,
    ink,
    inventory,
    label_review,
    labels,
    lookup,
    palette,
    patterns,
    ports,
    proof,
    reader,
    roles,
    scope,
    spelling,
    sweep,
    vectors,
)


def render(page, edge):
    with page.render(edge) as im:
        return im.convert("RGB")


def measure(paths, objects):
    return dict(paths=anchors.projections(paths, objects), objs=objects)


def separate_arrivals(pdf, number, rgb, layers, entries, paths):
    """Do not splice two native leads into a V at a named panel."""
    if not any(len(p["edges"]) > 1 for p in paths):
        return paths
    from . import panels

    shapes = [
        o for o in anchors.surfaces(layers) if panels.contains_subject(o, entries)
    ]
    if not shapes:
        return paths
    boundary = panels.Boundaries(shapes)

    def terminal(p):
        return boundary(p, radius=8)

    for path in paths:
        if len(path["edges"]) < 2:
            continue
        ends = {tuple(e["xy"]) for e in path["ends"]}
        for edge in path["edges"]:
            if any(
                tuple(p) not in ends and terminal(tuple(p)) for p in (edge[0], edge[-1])
            ):
                return vectors.native_paths(pdf, number, rgb, layers, terminal)[0]
    return paths


def views(rgb, layers, frames=()):
    objs = anchors.visible_surfaces(layers, frames)
    stages = {}
    for name, level in [
        ("sensitive", 26),
        ("standard", 85),
        ("strong", 150),
        ("ridges", 75),
    ]:
        paths = geometry.ink_paths(
            layers, threshold=level, rgb=rgb, refine=name == "ridges"
        )
        stages[name] = measure(paths, objs)
    return stages


def expanded(page, rgb, layers, frames=()):
    h, w = rgb.shape[:2]
    color = palette.paths_by_color(rgb, layers)
    stages = {"color": measure(color, anchors.visible_surfaces(layers, frames))}
    for name, edge in [("smaller", 1088), ("larger", 2320)]:
        other = ink.predict(np.asarray(render(page, edge)), threads=2)
        scaled = np.stack(
            [cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) for p in other]
        )
        paths = geometry.ink_paths(scaled, threshold=114, rgb=rgb)
        stages[name] = measure(paths, anchors.visible_surfaces(scaled, frames))
    return stages


def read_labels(session, rgb, layers, regions, groups, paths, frames, page=None):
    entries = [
        label_entry for label_entry in regions if label_entry["kind"] == "native"
    ]
    names = [s for group in groups for s in group]
    placed = {inventory.token(label_entry["text"]) for label_entry in entries}
    missing = [name for name in names if inventory.token(name) not in placed]
    if len(entries) >= 4 and len(missing) < max(3, len(names) * 0.27):
        lines = entries
    else:
        lines = [dict(label_entry) for label_entry in regions]
        reader.read_chips(session, rgb, lines, labels.visible_chips(rgb, lines))
        ids = [i for i, r in enumerate(lines) if r["kind"] == "visual"]
        for start in range(0, len(ids), 32):
            subset = ids[start : start + 32]
            glyphs = spelling.glyphs(
                [spelling.glyph_chip(rgb, lines[i]["box"]) for i in subset]
            )
            for i, (word, scores) in zip(subset, glyphs):
                lines[i].update(tool=word, confidence=[round(v, 4) for v in scores])
    lines, groups = label_review.review(rgb, layers, lines, groups, paths, frames, page)
    lines = spelling.corroborate(lines, [groups])
    selected, remaining, unused = inventory.register(lines, [groups])
    for row in selected + remaining:
        row["text"] = spelling.choose_word(row)
    return selected, remaining, unused, groups


def retrace(row, resources):
    """Find a complete walk for this pair among the actual supporting views.

    At an acute crossing one scale can assign the shared section to only
    one stroke. A different view may have measured that section. Never
    draw a straight line to fill a void or switch to a different pair.
    """
    best = row["alternatives"][0]
    for stage, h in [(best["stage"], best["choice"]), *best.get("witnesses", [])]:
        if (h["a"], h["b"]) != (row["a"], row["b"]):
            continue
        if stage not in resources:
            continue
        surface = resources[stage]
        p = surface["paths"][h["index"]]
        ends = [p["ends"][h[k]["tip"]]["xy"] for k in ("start", "end")]
        if proof.walkable(dict(ends=ends, path=p["edges"])):
            return stage, h, surface, p, ends
    return None


def surface_evidence(lines, resources, rows):
    out = []
    for row in rows:
        d = dict(a=row["a"], b=row["b"], reason=row["reason"])
        for key in ("rejection", "gap", "open_trace"):
            if key in row:
                d[key] = row[key]
        if row["b"] is not None:
            v = row["alternatives"][0]
            evidence = retrace(row, resources)
            if evidence is None:
                out.append(
                    dict(
                        a=row["a"],
                        b=None,
                        reason="ambiguous",
                        rejection="No complete walk between contacts",
                    )
                )
                continue
            stage, h, r, p, ends = evidence
            d.update(
                stage=stage,
                support=v["views"],
                path=p["edges"],
                joints=p["dots"],
                ends=ends,
                native=bool(p.get("native")),
            )
            for key in ("bridges", "interval", "intermittent"):
                if p.get(key):
                    d[key] = p[key]
            if h.get("knot"):
                d["junction"] = True
            if (
                len(p["ends"]) > 2
                and not (d["native"] or p["dots"] or h.get("knot"))
                and set(d["support"])
                <= {"sensitive", "standard", "strong", "ridges", "smaller", "larger"}
            ):
                d["unmarked_fork"] = True
            if p.get("profile"):
                d.update(profile=p["profile"])
            if d["native"]:
                d.update(contribution=p["contribution"], occlusion=p["occlusion"])
            d["surfaces"] = [
                r["objs"][h[k]["card"]]["box"] if h[k]["card"] is not None else None
                for k in ("start", "end")
            ]
            d["sockets"] = [h[k].get("port") for k in ("start", "end")]
        out.append(d)
    return out


def process(page, question, session):
    start = time.monotonic()
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 3000:
        raise ValueError("Supply a question of at most 3000 characters.")
    request = scope.request(question)
    original = question
    if request == "lookup":
        question = lookup.whole(question)
    base = dict(
        reader=session.reader,
        model=session.model,
        question=question,
        digest=page.digest,
        page=page.number,
        source=page.label,
        request=request,
        events=session.calls,
    )

    def complete(**v):
        result = dict(base, **v)
        if request in ("network", "assignments", "lookup") and result.get(
            "observations"
        ):
            from .scene.reader import second_pass

            # Re-examine the complete drawing before restricting the
            # output to a single named item. Neighboring surfaces can
            # change which contact owns the end of a line.
            if request == "lookup":
                result["request"] = "assignments"
            result = second_pass(result, rgb)
        result["elapsed"] = round(time.monotonic() - start, 3)
        if request == "lookup":
            return lookup.project(result, original)
        return result

    if request == "ordinary":
        return complete(state="ordinary", pairs=[])
    pdf = page.source
    image = render(page, 1680)
    rgb = np.asarray(image)
    base["size"] = list(image.size)
    if min(rgb.shape[:2]) < 120:
        return complete(state="unresolved", reason="Narrow image", pairs=[])
    layers = ink.predict(rgb, threads=2)
    paths, frames = vectors.native_paths(pdf, page.number, rgb, layers)
    if request == "network":
        from . import tinted_paths
        from .graph import inspect

        result = inspect(session, page, rgb, layers, frames, question, paths)
        return complete(**tinted_paths.restrict(result, rgb, question))
    if request == "photos":

        def picture_views():
            return {**views(rgb, layers, frames), **expanded(page, rgb, layers, frames)}

        return complete(
            **gallery.identify(session, rgb, layers, frames, paths, picture_views)
        )
    overview = render(page, 1640)
    observations = backend.collect(session, overview, question)
    regions = labels.discover(rgb, layers, pdf, page.number)
    entries, remaining, unused, observations = read_labels(
        session, rgb, layers, regions, observations, paths, frames, page
    )
    base["observations"] = observations
    if not paths:
        from . import alternatives

        entries, unused = alternatives.supplement(
            rgb, observations, entries, regions, unused, False
        )
    base["unplaced"] = unused
    from . import bands, columns, landing, landmarks, roster

    if not paths and not landing.explicit(question):
        recovered = (
            landmarks.resolve(session, rgb, entries, observations)
            or bands.resolve(rgb, entries, observations)
            or columns.resolve(session, rgb, observations, prior=entries + remaining)
        )
        if not recovered and len(entries) < 0.65 * sum(map(len, observations)):
            from . import sketch

            recovered = sketch.resolve(session, rgb, observations, question)
        if recovered:
            base.pop("unplaced")
            return complete(**recovered)
        proposed = roster.banks(rgb, entries, remaining, observations)
        entries, remaining = roster.add(entries, remaining, proposed)
    if len(entries) < 2 or len(entries) > 48:
        return complete(
            state="unresolved", reason="Cannot identify both groups", pairs=[]
        )
    paths = separate_arrivals(pdf, page.number, rgb, layers, entries, paths)
    raster = composite.needs_image(paths, frames, layers, entries)
    base["evidence"] = (
        "mixed" if raster and paths else ("image" if raster else "vector")
    )
    primary = views(rgb, layers, frames) if raster else {}
    if paths:
        native = measure(paths, anchors.visible_surfaces(layers, frames))
        if not raster:
            primary["native"] = native
    terms = roles.recover(entries, remaining, rgb, primary)
    if not paths and not landing.explicit(question):
        from . import alignment

        proposed = alignment.interior(rgb, entries, remaining, observations)
        terms, _ = roster.add(terms, remaining, proposed)
    terms, small = roles.annotations(terms, rgb, next(iter(primary.values()))["objs"])
    if small:
        base["annotations"] = small
    guiding = primary
    if raster:
        extra, profiles = checks.measure(rgb, layers, primary, terms, paths)
        guiding = checks.dominant(extra, terms) or primary
    lines, detail = roles.infer(terms, rgb, guiding)
    if not lines:
        return complete(state="unresolved", reason="No reliable groups", pairs=[])
    from . import band_routes

    if raster:
        lines = band_routes.groups(lines)
    lines, check = focus.review(session, overview, rgb, question, lines, observations)
    base.update(lines=lines, grouping=detail, orientation=check)
    resources = primary.copy()
    circles = []
    if raster:
        if paths:
            resources["native"] = composite.independent(native, resources)
        resources.update(expanded(page, rgb, layers, frames))
        circles = ports.rings(rgb)
        bank = ports.sockets(profiles, lines, circles, primary["standard"]["objs"])
        if bank:
            resources["socket"] = bank
        resources.update(checks.validate(extra, lines))
        separated = ink.patterns(rgb)
        shapes = patterns.traces(
            resources["standard"], rgb, layers, separated, ["pulse24"]
        )
        resources.update(patterns.confirm(shapes, lines, profiles.ridge, separated[6]))
    anchors.caption_frames(rgb, lines, resources)
    choices = decision.decide(resources, lines, circles)
    if raster:
        caption_strips.settle(lines, resources, choices)
        checks.adjudicate(choices, lines, resources, profiles)
        conflicts.through_marks(choices, lines, resources, profiles)
        conflicts.free_ends(choices, lines, resources)
        choices = conflicts.blocked_labels(choices, lines, resources)
        sweep.recover(choices, lines, resources, profiles, separated, shapes)
    from . import underprint

    underprint.recovery(
        choices,
        lines,
        remaining,
        resources,
        rgb,
        layers,
        separated if raster else None,
        profiles if raster else None,
    )
    if raster:
        from . import corroborate

        corroborate.review(choices, lines, resources, rgb, layers, separated, profiles)
    if not raster and len(choices) >= 5:
        circles = ports.rings(rgb)
    ports.incomplete(choices, lines, resources, circles)
    choices = checks.weak_annotations(
        choices, lines, rgb, next(iter(primary.values()))["objs"]
    )
    if request == "lookup":
        subject = scope.find_focus(lines, original)
        if (
            len(subject) == 1
            and lines[subject[0]]["role"] == "dest"
            and not any(c["b"] == subject[0] for c in choices)
        ):
            # A requested name can be on either side. Explicitly test
            # the other orientation before calling an isolated name a gap.
            reverse = [
                dict(
                    label_entry,
                    role="item" if label_entry["role"] == "dest" else "dest",
                )
                for label_entry in lines
            ]
            probe = decision.decide(resources, reverse, circles)
            if raster:
                checks.adjudicate(probe, reverse, resources, profiles)
            target = next(r for r in probe if r["a"] == subject[0])
            if target["reason"] == "unconnected":
                lines = reverse
                base["lines"] = lines
                choices = probe
    evidence = surface_evidence(lines, resources, choices)
    from . import fine_lines

    fine_lines.recover(
        page,
        rgb,
        layers,
        lines,
        next(iter(resources.values()))["objs"],
        evidence,
        prior=choices,
    )
    if not raster and any(r.get("stage") == "fine stroke" for r in evidence):
        base["evidence"] = "mixed"
    if raster:
        band_routes.finish(rgb, layers[1], lines, evidence)
    landing.verify(
        rgb,
        layers,
        pdf,
        page.number,
        lines,
        resources,
        evidence,
        question,
        not raster,
        circles,
    )
    caption_strips.verify(lines, evidence)
    label_review.check_landings(rgb, lines, evidence)
    if not any(v["b"] is not None for v in evidence):
        return complete(
            state="unresolved", reason="No complete supported routes", pairs=[]
        )
    state = (
        "matched"
        if all(r["reason"] in ("matched", "unconnected") for r in evidence)
        else "partial"
    )
    return complete(
        state=state, rows=evidence, pairs=decision.format_pairs(lines, evidence)
    )
