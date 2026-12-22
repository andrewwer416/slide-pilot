"""Match actual pictures without guessing which side is the source."""

from collections import defaultdict
from math import dist

from . import decision, ink, patterns, photos, proof, rails


def row(a, b, path, stage, support):
    p = dict(
        a=a,
        b=b,
        path=path["edges"],
        stage=stage,
        support=support,
        ends=[e["xy"] for e in path["ends"]],
        reason="matched",
        native=stage == "native",
    )
    if path.get("profile"):
        p["profile"] = path["profile"]
    if p["native"]:
        p.update(contribution=path["contribution"], occlusion=path["occlusion"])
    return p


def matches(rgb, layers, separate, resources, boxes):
    """Axial measurements and traces agree or one of them is missing.

    A path clipped at a note may look attached to a picture touching the
    note. Do not use that same port twice for two different pairs.
    """
    labels = [dict(box=b) for b in boxes]
    seen = defaultdict(dict)
    conflicts = []
    for a, b, path in rails.measure(rgb, layers, separate, boxes):
        seen[tuple(sorted([a, b]))]["sections"] = (a, b, path)
    pulse = patterns.traces(
        resources["standard"], rgb, layers, separate, ["pulse24", "pulse155"]
    )
    for k, item in {**resources, **pulse}.items():
        key = "pulse" if k.startswith("pulse") else k
        paths = item["paths"]
        yes, no = photos.associate(paths, labels)
        for i, a, b in yes:
            seen[tuple(sorted([a, b]))][key] = (a, b, paths[i])
        if no:
            conflicts.extend((k, cause) for _, cause in no)
    result = []

    def occupied(pair):
        return sorted((i, e["xy"]) for i, e in zip(pair[:2], pair[2]["ends"]))

    def shares(v, w):
        return any(
            i == j and dist(p, q) < 21 for i, p in occupied(v) for j, q in occupied(w)
        )

    for key, options in seen.items():
        primary = "sections" in options
        if not primary and len(options) < 2:
            continue
        source = next(iter(options))
        choice = options[source]
        if any(
            shares(choice, o)
            for other, records in seen.items()
            if other != key
            for name, o in records.items()
            if name == "sections"
            or (not primary and "sections" not in records and len(records) >= 2)
        ):
            conflicts.append((list(key), "competing traces at a port"))
            continue
        a, b, p = choice
        result.append(row(a, b, p, source, list(options)))
    return result, conflicts


def identify(session, rgb, layers, frames, paths, views):
    areas = photos.regions(frames, rgb.shape)
    if len(areas) >= 2:
        labels = [dict(box=b) for b in areas]
        pairs, conflict = photos.associate(paths, labels)
        rows = [
            row(a, b, paths[i], "native", ["native"])
            for i, a, b in pairs
            if decision.usable_native(paths[i])
        ]
    else:
        resources = views()
        areas = photos.find_frames(rgb, resources)
        if len(areas) < 2:
            return dict(state="unresolved", reason="No distinct pictures", pairs=[])
        rows, conflict = matches(rgb, layers, ink.patterns(rgb), resources, areas)
    if not rows:
        return dict(state="unresolved", reason="No complete picture pair", pairs=[])
    lines = photos.details(session, rgb, areas)
    grounded = [
        r
        for r in rows
        if all(lines[r[k]]["text"].strip("? .") for k in ("a", "b"))
        and proof.walkable(r)
    ]
    return dict(
        state="photo_pairs" if grounded else "unresolved",
        lines=lines,
        rows=grounded,
        pairs=decision.format_pairs(lines, grounded),
        conflict=conflict,
        incomplete=len(grounded) < len(rows),
        undirected=True,
    )
