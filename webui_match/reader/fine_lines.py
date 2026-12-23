"""A second, optical trace for thin connectors missed by the wire mask.

Detect edges before shrinking the source. Independently trace narrow color
extrema, with either polarity, then compare the two walks on the slide.
Neither the inventory order nor the missing partner supplies a trajectory.
"""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from . import (
    anchors,
    band_routes,
    caption_strips,
    geometry,
    linear_strokes,
    proof,
    section,
    terminal_surfaces,
)
from .inventory import token
from .labels import box_dist, center, dimension


def ridges(rgb, radius):
    """A step, such as the side of a filled area, lacks a matching return."""
    out = np.zeros(rgb.shape[:2], np.uint8)
    for i in range(3):
        c = cv2.extractChannel(rgb, i)
        for axis in (0, 1):
            a = np.roll(c, radius, axis)
            b = np.roll(c, -radius, axis)
            dark = cv2.subtract(cv2.min(a, b), c)
            bright = cv2.subtract(c, cv2.max(a, b))
            cv2.max(out, cv2.max(bright, dark), out)
    out[:radius] = out[-radius:] = 0
    out[:, :radius] = out[:, -radius:] = 0
    return out


def exclude(layers, lines):
    """A caption or the rim of its picture is not part of the wire."""
    body = cv2.morphologyEx(
        (layers[2] > 158).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)
    )
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    for line in lines:
        x, y, u, b = map(round, line["box"])
        cv2.rectangle(body, (x, y), (u, b), 1, -1)
    mask = cv2.dilate(body, np.ones((9, 9), np.uint8))
    mask[:3] = mask[-3:] = mask[:, :3] = mask[:, -3:] = 1
    return mask != 0


def clean(binary, blocked):
    mask = binary.astype(np.uint8)
    mask[blocked] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, index, stats, _ = cv2.connectedComponentsWithStats(mask)
    span = np.maximum(stats[:, 2], stats[:, 3])
    good = (span >= 50) & (stats[:, 4] >= 55) & (stats[:, 4] <= span * 26)
    good[0] = False
    return good[index].astype(np.uint8)


def _readable(line):
    if line.get("role") == "annotation" or not line.get("text"):
        return False
    if line.get("kind") == "native":
        return True
    return token(line["text"]) in (
        token(line.get("ref", "")),
        token(line.get("tool", "")),
    )


def contact(tip, objects, lines, bound, *, elbow=False):
    """Require a nearby, unambiguous owner, even on a repeated grid."""
    if tip.get("interior"):
        return
    pick = anchors.nearest(tip, objects, lines, bound)
    if elbow:
        if tip.get("terminal_surface"):
            owner, _ = tip["terminal_surface"]
            if pick and pick["label"] != owner and pick["margin"] >= 7:
                return
            if _readable(lines[owner]):
                return owner, None
            return
        sites = [
            i for i, r in enumerate(lines) if caption_strips.contact(tip, r, lines)
        ]
        if len(sites) == 1:
            # A large mask can swallow the approach entirely. The local
            # rim and independently traced shaft still have to agree.
            if pick and pick["label"] != sites[0] and pick["margin"] >= 7:
                return
            if _readable(lines[sites[0]]):
                return sites[0], None
            return
    if not pick or pick["margin"] < 7:
        return
    line = lines[pick["label"]]
    if not _readable(line):
        return
    if pick["cost"] <= 40 and caption_strips.contact(tip, line, lines):
        return pick["label"], None
    card = pick["card"]
    if card is not None:
        b = objects[card]["box"]
        # A horizontal rule that skims a corner can appear to arrive
        # after masking the panel. Its tangent must enter the outline.
        inward = next((depth for index, _, depth, _ in tip["near"] if index == card), 0)
        # A picture may contain transparent margins. For a verified
        # two-turn route, require the end to point through the picture's
        # center, with the printed caption directly behind it.
        x, y = tip["xy"]
        w, h = dimension(b)
        dx, dy = tip["axis"]
        caption = center(line["box"])
        inset = (
            elbow
            and pick["margin"] >= 16
            and inward >= 8
            and abs(dy) > 0.95
            and 22 <= w <= 180
            and 22 <= h <= 180
            and abs(x - center(b)[0]) <= w * 0.25
            and abs(x - caption[0]) <= w * 0.36
            and (y - caption[1]) * dy > 0
            and box_dist(b, caption) <= h
        )
        if (
            pick["cost"] > (32 if inset else 26)
            or box_dist(b, tip["xy"]) > (min(24, 0.45 * h) if inset else 15)
            or inward < 3
        ):
            return
    else:
        b = line["box"]
        if pick["cost"] > 26 or box_dist(b, tip["xy"]) > min(
            30, max(14, 1.15 * dimension(b)[1])
        ):
            return
    return pick["label"], card


def traces(rgb, layers, lines, objects, mask, network):
    # A narrow stroke can turn just beyond a crossing. Measure the
    # tangent before the next elbow, separately in each optical mask.
    paths = geometry.ink_paths(
        layers, precomputed=mask, rgb=rgb, stitch=True, crossing_radius=10
    )
    yield from anchored(paths, lines, objects, network)


def anchored(paths, lines, objects, network):
    if len(paths) > 180:
        return
    bound = anchors.bind_cards(objects, lines)
    for path in anchors.projections(paths, objects):
        if (
            path["blocked"]
            or path["length"] < 65
            or len(path["ends"]) != 2
            or path["dots"]
        ):
            continue
        tips = path["ends"]
        elbow = path.get("band_elbow", False)
        contacts = [contact(tip, objects, lines, bound, elbow=elbow) for tip in tips]
        if not all(contacts):
            continue
        (a, i), (b, j) = contacts
        if a == b or (i is not None and i == j):
            continue
        # A slide-wide strip can overlap a picture. A short edge on
        # that picture then appears to touch two different surfaces.
        # Require each end to be clear of the other endpoint's site.
        first = objects[i]["box"] if i is not None else lines[a]["box"]
        last = objects[j]["box"] if j is not None else lines[b]["box"]
        if box_dist(first, tips[1]["xy"]) <= 2 or box_dist(last, tips[0]["xy"]) <= 2:
            continue
        if not network and {lines[a]["role"], lines[b]["role"]} != {"item", "dest"}:
            continue
        if (network and a > b) or (not network and lines[a]["role"] == "dest"):
            a, b, i, j = b, a, j, i
            tips = tips[::-1]
        ends = [t["xy"] for t in tips]
        if dist(*ends) < 54:
            continue
        route = proof.route(dict(ends=ends, path=path["edges"]))
        if not route or max(dist(route[k], ends[k]) for k in (0, -1)) > 3:
            continue
        surfaces = [objects[k]["box"] if k is not None else None for k in (i, j)]
        if elbow:
            for n, label in enumerate((a, b)):
                if tips[n].get("terminal_surface"):
                    surfaces[n] = tips[n]["terminal_surface"][1]
                elif caption_strips.contact(tips[n], lines[label], lines):
                    surfaces[n] = lines[label]["strip"]
        yield dict(
            a=a,
            b=b,
            ends=ends,
            path=[route],
            surfaces=surfaces,
        )


def same_walk(first, second):
    if max(map(dist, first["ends"], second["ends"])) > 9:
        return False

    def samples(row):
        pts = np.asarray(row["path"][0], np.float32)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = np.linspace(0, arc[-1], 96)
        return np.stack([np.interp(t, arc, p) for p in pts.T], axis=1)

    delta = np.linalg.norm(samples(first) - samples(second), axis=1)
    return np.percentile(delta, 95) <= 5 and delta.max() <= 10


def continuous(rgb, path):
    """Cross-sections must show a stroke through the interior and both ends."""
    peak = section.cross_section(rgb, path)
    if peak is None or len(peak) < 28:
        return False
    where = np.flatnonzero(peak >= 4)
    return (
        (peak >= 6).mean() >= 0.90
        and np.diff(np.r_[-1, where, len(peak)]).max() <= 4
        and min((peak[:20] >= 4).mean(), (peak[-20:] >= 4).mean()) >= 0.90
    )


def two_walks(
    rgb, layers, lines, objects, network, edges, contrast, blocked, threshold
):
    candidates = list(
        traces(rgb, layers, lines, objects, clean(edges >= 40, blocked), network)
    )
    if not candidates:
        return
    witnesses = defaultdict(list)
    for row in traces(
        rgb, layers, lines, objects, clean(contrast >= threshold, blocked), network
    ):
        witnesses[row["a"], row["b"]].append(row)
    for row in candidates:
        if any(same_walk(row, other) for other in witnesses[row["a"], row["b"]]):
            yield row


def confirmed(page, rgb, layers, lines, objects, network):
    h, w = rgb.shape[:2]
    blocked = exclude(layers, lines)
    with page.render(2 * max(w, h)) as image:
        large = np.asarray(image)
    contrast = cv2.resize(ridges(large, 6), (w, h), interpolation=cv2.INTER_AREA)
    contrast = cv2.max(contrast, ridges(rgb, 3))
    contrast[blocked] = 0
    scale = np.array(large.shape[:2][::-1]) / (w, h)

    def edge_map(low):
        return cv2.resize(
            cv2.Canny(large, low, round(low * 2.5), L2gradient=True),
            (w, h),
            interpolation=cv2.INTER_AREA,
        )

    faint = edge_map(13)
    elbows = list(band_routes.proposals(rgb, lines, faint, layers[1]))
    if elbows:
        for row in anchored(elbows, lines, objects, network):
            path = row["path"][0]
            if not (proof.walkable(row) and continuous(rgb, path)):
                continue
            if section.shared_run(rgb, path) or section.rejection(rgb, row):
                continue
            yield dict(
                row,
                reason="matched",
                stage="fine stroke",
                support=["enlarged edges", "color ridge", "band elbow"],
            )
    # The faint pass follows hairlines. Higher thresholds separate the
    # core of a compressed stroke from the rings alongside an elbow.
    for low, threshold in ((50, 25), (26, 14), (13, 6)):
        edges = faint if low == 13 else edge_map(low)
        for row in two_walks(
            rgb, layers, lines, objects, network, edges, contrast, blocked, threshold
        ):
            path = row["path"][0]
            if not (
                continuous(large, np.asarray(path) * scale) or continuous(rgb, path)
            ):
                continue
            if not proof.walkable(row) or section.shared_run(rgb, path):
                continue
            if len(path) == 2 and (
                not linear_strokes.balanced(rgb, row["ends"])
                or linear_strokes.side_branch(contrast, row["ends"])
            ):
                continue
            yield dict(
                row,
                reason="matched",
                stage="fine stroke",
                support=["enlarged edges", "color ridge"],
            )

    # JPEG compression can turn a thin stroke into a wider, rippled band.
    # Recover its center independently of skeleton branches. Each accepted
    # shaft still needs the two signals and a new check of the original RGB.
    wide = cv2.max(contrast, ridges(rgb, 10))
    shafts = list(linear_strokes.extract(faint, wide, blocked))
    # A wide elbow can have two borders with a hole between them. Fill
    # that hole in the edge proposal alone. Its independent center trace
    # and the samples of the original colors must still span every bend.
    edges = edge_map(8)
    if np.count_nonzero((edges >= 40) & ~blocked) < 0.075 * blocked.size:
        borders = cv2.morphologyEx(
            np.where(blocked, 0, edges), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        for row in two_walks(
            rgb, layers, lines, objects, network, borders, wide, blocked, 5
        ):
            path = row["path"][0]
            if sum(map(dist, path, path[1:])) < 1.04 * dist(*row["ends"]):
                continue
            if not (proof.walkable(row) and continuous(rgb, path)):
                continue
            if section.shared_run(rgb, path) or section.rejection(rgb, row):
                continue
            yield dict(
                row,
                reason="matched",
                stage="fine stroke",
                support=["enlarged edges", "color ridge", "paired borders"],
            )
    # Low-contrast image exports can retain only part of either edge. A
    # weaker threshold is useful for finding a *direction* on quiet paper,
    # but would merge unrelated strokes if used to build a skeleton.
    if np.count_nonzero((faint >= 40) & ~blocked) < 0.05 * blocked.size:
        weak = edge_map(4)
        if np.count_nonzero((weak >= 40) & ~blocked) < 0.10 * blocked.size:
            shafts.extend(linear_strokes.extract(weak, wide, blocked, weak_rgb=rgb))
    checked = []
    for row in anchored(shafts, lines, objects, network):
        path = row["path"][0]
        if not linear_strokes.balanced(rgb, row["ends"]):
            continue
        if not (
            continuous(large, np.asarray(path) * scale)
            or continuous(rgb, path)
            or linear_strokes.faint_band(rgb, row["ends"])
        ):
            continue
        if not proof.walkable(row) or section.rejection(rgb, row):
            continue
        checked.append(row)
    witnesses = [row["ends"] for row in checked]
    for row in checked:
        if linear_strokes.side_branch(contrast, row["ends"], witnesses, layers[1]):
            continue
        yield dict(
            row,
            reason="matched",
            stage="fine stroke",
            support=["enlarged edges", "color ridge", "straight shaft"],
        )


def beyond(rgb, row, lines, *, ruling=False):
    """A single rule can look like a link after masking two captions.

    Look for a line continuing past both objects. For a previously flagged
    ruling, require visible blank space beyond each picture as well.
    """
    if ruling and not all(row["surfaces"]):
        return True
    h, w = rgb.shape[:2]
    continuations = 0
    partial = False
    for i, key in enumerate(("a", "b")):
        end = row["ends"][i]
        path = row["path"][0]
        if sum(map(dist, path, path[1:])) < 1.01 * dist(*row["ends"]):
            axis = np.array(geometry.unit(row["ends"][1 - i], end))
        else:
            axis = -np.array(geometry.ray(path[::-1] if i else path, radius=48))
        x, y, r, b = row["surfaces"][i] or lines[row[key]]["box"]
        extent = max(
            np.dot(axis, np.subtract(p, end)) for p in ((x, y), (r, y), (x, b), (r, b))
        )
        start = np.asarray(end) + axis * (extent + 5)
        length = min(
            [40]
            + [
                max((size - 2 - z) / d, (1 - z) / d)
                for size, z, d in zip((w, h), start, axis)
                if abs(d) > 1e-6
            ]
        )
        if length < 29:
            if ruling:
                return True
            continue
        finish = start + axis * length
        peak = section.cross_section(rgb, [start, finish])
        if ruling and (peak is None or (peak >= 6).mean() > 0.45):
            return True
        if peak is not None and (peak >= 6).mean() >= 0.80:
            if row["surfaces"][i] is None:
                through = section.cross_section(rgb, [end, start])
                if through is not None and (through >= 6).mean() >= 0.8:
                    return True
            continuations += 1
        elif peak is not None and len(peak) >= 9 and (peak[:9] >= 6).all():
            # Page rulings often stop inside a narrow outer margin.
            # Require a continuous start here and a long continuation
            # beyond the opposite object before ruling out the link.
            partial = True
    return continuations == 2 or (continuations == 1 and partial)


def crossed_turn(row, first, second, joints):
    """Test whether a branched mask switched between two measured shafts.

    Both straight strokes must extend past an unmarked interior crossing.
    The disputed walk must pass through that exact crossing and share its
    start and finish with the two different strokes.
    """
    if row["a"] == second["a"] or first["b"] == row["b"]:
        return False
    a, c = np.asarray(first["ends"], float)
    d, b = np.asarray(second["ends"], float)
    if max(dist(row["ends"][0], a), dist(row["ends"][1], b)) > 15:
        return False
    u, v = c - a, b - d
    system = np.column_stack((u, -v))
    if abs(np.linalg.det(system)) < 0.24 * dist(a, c) * dist(d, b):
        return False
    s, t = np.linalg.solve(system, d - a)
    if min(min(s, 1 - s) * dist(a, c), min(t, 1 - t) * dist(d, b)) < 55:
        return False
    xy = a + s * u
    x, y = map(round, xy)
    if np.any(joints[max(0, y - 8) : y + 9, max(0, x - 8) : x + 9] >= 110):
        return False
    path = np.asarray(proof.route(row), float)
    if len(path) < 3:
        return False
    # Require both sides of the turn, not merely two lines crossing
    # somewhere else on the slide.
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if abs(along[-1] - dist(a, xy) - dist(xy, b)) > 30:
        return False
    point = np.array([np.interp(dist(a, xy), along, axis) for axis in path.T])
    return dist(point, xy) < 14


def recover(page, rgb, layers, lines, objects, rows, *, network=False, prior=()):
    """Check missing routes and turns on unmarked forks. Preserve known breaks."""
    if not 2 <= len(lines) <= 48:
        return
    linked = {r[k] for r in rows if r["b"] is not None for k in ("a", "b")}

    def eligible(row):
        if row["b"] is not None or row.get("gap") or row.get("open_trace"):
            return False
        reason = row.get("rejection")
        if reason == "No complete walk between contacts":
            return True
        return row["reason"] in ("single", "unconnected") and reason in (
            None,
            "unstable endpoint",
            "ruling continues across the slide",
        )

    missing = {r["a"]: i for i, r in enumerate(rows) if eligible(r)}
    interior = {} if network else terminal_surfaces.interior_breaks(rgb, lines, rows)
    missing.update({r["a"]: i for i, r in enumerate(rows) if r["a"] in interior})
    short = (
        {}
        if network
        else {
            r["a"]: i for i, r in enumerate(rows) if band_routes.short_of_band(r, lines)
        }
    )
    forks = [] if network else [i for i, r in enumerate(rows) if r.get("unmarked_fork")]
    bends = (
        {}
        if network
        else {
            r["a"]: i
            for i, r in enumerate(rows)
            if r.get("stage") == "bend" and r.get("b") is not None
        }
    )
    if network and len(linked) == len(lines):
        return
    if not network and not (
        missing
        or forks
        or short
        or any(band_routes.skewed(rows[i]) for i in bends.values())
    ):
        return
    found = defaultdict(list)
    straight = defaultdict(dict)
    previous = {r["a"]: {p["b"] for p in r["alternatives"]} for r in prior}
    for row in confirmed(page, rgb, layers, lines, objects, network):
        a, b = row["a"], row["b"]
        if a in interior and (
            "band elbow" not in row["support"] or row["surfaces"][0] != interior[a]
        ):
            continue
        ruling = (
            not network
            and a in missing
            and rows[missing[a]].get("rejection") == "ruling continues across the slide"
        )
        if beyond(rgb, row, lines, ruling=ruling):
            continue
        if forks and "straight shaft" in row["support"]:
            straight[a][b] = row
        if network:
            if a not in linked or b not in linked:
                found[a, b].append(row)
        elif (
            a in short
            and "band elbow" in row["support"]
            and band_routes.extends(rows[short[a]], row, lines)
        ):
            found[a].append(row)
        elif (
            a in bends
            and "band elbow" in row["support"]
            and band_routes.refines(rows[bends[a]], row)
        ):
            found[a].append(row)
        elif a in missing and not (previous.get(a, set()) - {b}):
            found[a].append(row)
    positions = {**missing, **short, **bends}
    for k, choices in found.items():
        if len({r["b"] for r in choices}) != 1:
            continue
        if network:
            rows.append(choices[0])
        else:
            rows[positions[k]] = choices[0]
    for i in forks:
        row = rows[i]
        choices = straight[row["a"]]
        if len(choices) != 1 or row["b"] in choices:
            continue
        first = next(iter(choices.values()))
        if any(
            crossed_turn(row, first, other[row["b"]], layers[1])
            for other in straight.values()
            if len(other) == 1 and row["b"] in other
        ):
            rows[i] = first
