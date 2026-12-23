"""Inspect a page for undirected connections. Labels are grounded before
generating candidates, with measured strokes kept separate from model votes.
"""

import numpy as np

from . import (
    anchors,
    caption_strips,
    checks,
    composite,
    covered,
    enclosures,
    frames,
    ground,
    ink,
    labels,
    network,
    panels,
    process,
    strokes,
    survey,
    topology,
    vectors,
)


def native_shapes(source, page, rgb, layers, frames_, regions):
    if not source:
        return dict(objs=[], paths=[])
    bodies = panels.drawn(source, page, rgb) + anchors.visible_surfaces(layers, frames_)
    # Do not join distinct strokes meeting the edge of a named panel.
    words = [
        r
        for r in regions
        if any(c.isalnum() for c in str(r.get("tool") or r.get("text", "")))
    ]
    boundary = panels.Boundaries(
        [s for s in bodies if panels.contains_subject(s, words)]
    )
    native, _ = vectors.native_paths(source, page, rgb, layers, boundary)
    return process.measure(native, bodies)


def occlusions(rgb, layers, separate, objects, names, reserve, profiles):
    signal = np.maximum(layers[0], separate[0])
    sites = list(covered.candidates(rgb, objects, names, reserve))
    for q in sites:
        q["tests"] = covered.across(profiles, signal, q["box"])
        if q["id"] is None:
            q["tests"] += covered.turns(profiles, signal, q["box"], q["tests"])
    return sites


def image_routes(page, rgb, layers, separate, photos, names, reserve, native):
    primary = process.views(rgb, layers, photos)
    extra, profiles = checks.measure(rgb, layers, primary, names)
    resources = {**primary, **process.expanded(page, rgb, layers, photos), **extra}
    shapes = [
        o for key in ("smaller", "standard", "larger") for o in resources[key]["objs"]
    ]
    boxes = frames.rectangles(rgb, shapes)
    names[:] = survey.captions(names, boxes)
    subjects = frames.surfaces(rgb, resources, boxes, names)
    raw = occlusions(
        rgb, layers, separate, primary["standard"]["objs"], names, reserve, profiles
    )
    sites = list(covered.screened(raw, rgb, names, subjects))
    if native["paths"]:
        result = network.native_evidence(native, names, rgb, raw)
        ev = network.witnesses({"native": result}, names)
        if any(
            max(h["start"]["cost"], h["end"]["cost"]) < 43
            for entries in ev.values()
            for k, h in entries
        ):
            resources["native"] = result
    blocked = {s["id"] for s in sites if s["id"] is not None}
    subjects = [o for o in subjects if o["id"] not in blocked]
    for j in blocked:
        names[j]["role"] = "annotation"
    ground.surfaces(resources, rgb, layers, separate, subjects, sites, names, profiles)
    return resources, profiles


def vector_view(rgb, layers, separate, photos, names, reserve, native):
    if native["paths"] and not composite.needs_image(
        native["paths"], photos, layers, names
    ):
        profiles = strokes.Profiles(rgb, layers)
        surfaces = anchors.visible_surfaces(layers, photos)
        raw = occlusions(rgb, layers, separate, surfaces, names, reserve, profiles)
        result = network.native_evidence(native, names, rgb, raw)
        ev = network.witnesses({"native": result}, names)
        if any(
            max(h["start"]["cost"], h["end"]["cost"]) < 43
            for entries in ev.values()
            for k, h in entries
        ):
            return {"native": result}, profiles
    return None


def route_views(page, rgb, layers, separate, photos, names, reserve, native):
    return vector_view(
        rgb, layers, separate, photos, names, reserve, native
    ) or image_routes(page, rgb, layers, separate, photos, names, reserve, native)


def editable(views, names):
    """Preserve individual editable strokes on a shared segment.

    A rasterized silhouette can turn two overlapping origins into a
    single T. Use the native route only after the usual visibility,
    attachment, annotation and competing-picture checks.
    """
    if not views:
        return
    resources, profiles = views
    proposed = decide(names, resources, profiles)
    rows = network.beside_gap(names, [r for r in proposed if r["b"] is not None])
    if len(rows) != len(proposed) or len(rows) < 2:
        return
    reached = {r[k] for r in rows for k in ("a", "b")}
    if len(reached) < 0.69 * len(names):
        return
    return dict(
        evidence="vector",
        rows=rows,
        lines=names,
        state="network",
        unplaced=[],
        pairs=[(names[r["a"]]["text"], names[r["b"]]["text"]) for r in rows],
    )


def decide(names, resources, profiles):
    groups = network.witnesses(resources, names)
    pairs = []
    for (a, b), witnesses in groups.items():
        if any(names[j]["role"] == "annotation" for j in (a, b)):
            continue
        opts = []
        for key, h in witnesses:
            claim = network.descriptor(key, h, resources)
            p = resources[key]["paths"][h["index"]]
            if key != "native":
                claim.update(ground.sample(h, p, profiles))
            opts.append(claim)
        pairs.append((a, b, opts))
    accepted = topology.choose(pairs)
    rows = []
    for (a, b), (score, best, hits) in sorted(accepted.items()):
        view = best["k"]
        h = groups[a, b][hits[view][1]][1]
        witnesses = [
            (k, groups[a, b][hit[1]][1]) for k, hit in hits.items() if k != view
        ]
        choice = dict(choice=h, stage=view, views=sorted(hits), witnesses=witnesses)
        rows.append(dict(a=a, b=b, alternatives=[choice], reason="matched"))
    return process.surface_evidence(names, resources, rows)


def inspect(session, page, rgb, layers, photos, question, paths=()):
    pdf = page.source
    regions = labels.discover(rgb, layers, pdf, page.number)
    kind, subjects, regions = survey.collect(
        session, process.render(page, 1640), question, rgb, regions
    )
    surfaces = None
    if kind == "diagram" and subjects:
        from . import label_review

        surfaces = enclosures.find(rgb)
        regions, (subjects,) = label_review.review(
            rgb, layers, regions, [subjects], paths, photos, page, outlines=surfaces
        )
    base = dict(kind=kind, observations=subjects)
    if kind in ("table", "chart", "other") and not subjects:
        return dict(
            base, state="no_links", pairs=[], lines=[], rows=[], evidence="overview"
        )
    separated = ink.patterns(rgb)
    closeups = survey.zoom_regions(rgb, separated)
    names, loose, unused = survey.reconcile(kind, subjects, regions, closeups)
    names, loose = survey.fallback(kind, names, loose, rgb)
    names = survey.peers(rgb, names, loose)
    names, loose = survey.repeats(names, loose, subjects)
    from . import alternatives

    if kind not in ("table", "chart"):
        names, unused = alternatives.supplement(
            rgb, [subjects], names, regions, unused, True
        )
    from . import (
        block_arrows,
        cards,
        curved,
        figures,
        flow,
        frame_reader,
        free_text,
        hollow,
        illustrated,
        landing,
        landmarks,
        painted,
        plates,
        repeated,
        roster,
        round_nodes,
        shared_frames,
        threads,
        tiers,
        tinted_paths,
        vignettes,
    )

    solid = None
    native = None
    if not landing.explicit(question) and kind not in ("table", "chart"):
        if surfaces is None:
            surfaces = enclosures.find(rgb)
        additions = roster.repeated_frame(surfaces, names, loose)
        names, loose = roster.add(names, loose, additions)
        color = tinted_paths.named_color(question)
        if (
            pdf
            and not color
            and not unused
            and 3 <= len(subjects) <= len(names) <= 64
            and all(s.get("kind") == "native" for s in names)
        ):
            native = native_shapes(pdf, page.number, rgb, layers, photos, regions)
            result = editable(
                vector_view(rgb, layers, separated, photos, names, loose, native), names
            )
            if result:
                return dict(base, **result)
        if color:
            colored = tinted_paths.resolve(
                session, rgb, names, loose, subjects, surfaces, color
            )
            if not colored:
                from . import overprint

                colored = overprint.resolve(rgb, color, names, loose, subjects)
            if colored:
                return dict(base, **colored)
        recovered = (
            threads.resolve(rgb, surfaces, names, loose, subjects)
            or round_nodes.resolve(rgb, surfaces, names, loose, subjects)
            or landmarks.resolve(
                session, rgb, names, subjects, network=True, regions=regions
            )
            or tiers.resolve(rgb, names, loose, subjects)
            or flow.resolve(session, rgb, names, subjects)
            or frame_reader.inspect(session, rgb, names, subjects, surfaces, loose)
            or illustrated.resolve(rgb, names, loose, subjects, session)
            or shared_frames.resolve(rgb, surfaces, names, subjects, loose)
            or block_arrows.resolve(rgb, names, subjects)
            or repeated.resolve(rgb, names, loose, subjects)
            or vignettes.resolve(rgb, names, subjects)
            or figures.resolve(rgb, names, subjects)
            or free_text.resolve(rgb, names, subjects, loose)
            or plates.resolve(rgb, names, subjects, question)
            or hollow.resolve(rgb, names, subjects)
            or painted.resolve(rgb, names, subjects)
            or curved.resolve(rgb, surfaces, names, loose, subjects)
            or curved.plain(rgb, names, subjects)
            or (
                None
                if color
                else cards.divided(rgb, surfaces, names, subjects)
                or cards.resolve(rgb, names, loose, subjects)
            )
        )
        if recovered and frame_reader.cross_check(recovered, names):
            solid = recovered
        elif recovered:
            return dict(base, **recovered)
        if not color and not names and kind == "diagram":
            from . import pictographs

            drawing = pictographs.resolve(session, rgb, subjects)
            if drawing:
                return dict(base, **drawing)

    def picture_network():
        if (
            kind == "diagram"
            and not landing.explicit(question)
            and not tinted_paths.named_color(question)
        ):
            from . import picture_strokes

            return picture_strokes.resolve(session, rgb, names, subjects, question)

    base.update(lines=names, unplaced=unused)
    if len(names) < 2 or len(names) > 64:
        if solid:
            return dict(base, **solid)
        if len(names) < 2 and (drawing := picture_network()):
            return dict(base, **drawing)
        return dict(
            base,
            state="unresolved",
            reason="Uncertain inventory of named objects",
            pairs=[],
        )
    if native is None:
        native = native_shapes(pdf, page.number, rgb, layers, photos, regions)
    views, profiles = route_views(
        page, rgb, layers, separated, photos, names, loose, native
    )
    where = (
        "vector"
        if list(views) == ["native"]
        else ("mixed" if "native" in views else "image")
    )
    proposed = decide(names, views, profiles)
    if (
        kind == "diagram"
        and not landing.explicit(question)
        and not tinted_paths.named_color(question)
    ):
        from . import fine_lines

        fine_lines.recover(
            page,
            rgb,
            layers,
            names,
            next(iter(views.values()))["objs"],
            proposed,
            network=True,
        )
    if "standard" in views:
        from . import ownership, section

        owners = landing.boundaries(rgb, pdf, page.number, views, names, False)
        section.review(rgb, proposed)
        ownership.review(rgb, layers, owners, names, proposed, graph=True)
    caption_strips.verify(names, proposed)
    verified = [r for r in proposed if r["b"] is not None]
    if where == "vector" and any(r.get("stage") == "fine stroke" for r in verified):
        where = "mixed"
    rows = network.beside_gap(names, verified)
    if "standard" in views:
        from . import approach

        approach.extend(rgb, rows, owners)
        approach.complete(rgb, rows)
    if solid:
        from . import dotted

        enriched = frame_reader.supplement(solid, names, rows, profiles)
        if solid["inspection"]["convention"] == "panel inscriptions":
            return dict(base, **enriched)
        return dict(base, **dotted.supplement(rgb, enriched))
    if not rows and (drawing := picture_network()):
        return dict(base, **drawing)
    pairs = [(names[r["a"]]["text"], names[r["b"]]["text"]) for r in rows]
    if len(verified) < len(proposed):
        base["incomplete"] = True
        state = "partial" if pairs else "unresolved"
    else:
        state = "network" if pairs else "no_links"
    return dict(
        base,
        evidence=where,
        rows=rows,
        pairs=pairs,
        state=state,
    )
