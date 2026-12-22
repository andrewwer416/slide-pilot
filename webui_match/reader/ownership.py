"""Revisit ownership in diagrams with a repeated visual language of colored lines.

Associate the captions with their shapes first. Then consider only the ink
exterior to those shapes. A connected color alone never licenses all pairs
at a crossing. Use an observed junction and a unique destination for fans.
"""

from collections import defaultdict
from math import dist

import cv2
import numpy as np

from . import labels, mask, pigment


def same_lane(index, group, rivals, boxes):
    """Repeated alignment can corroborate a role within one of several panels."""
    box = boxes[index]
    center = labels.center(box)
    for axis in (0, 1):
        width = box[axis + 2] - box[axis]
        peers = [
            j
            for j in group
            if j != index
            and abs(labels.center(boxes[j])[axis] - center[axis]) < 0.35 * width
            and 0.68 * width < boxes[j][axis + 2] - boxes[j][axis] < 1.5 * width
        ]
        if len(peers) >= 2 and all(
            abs(labels.center(boxes[j])[axis] - center[axis]) > 0.8 * width
            for j in rivals
        ):
            return True
    return False


def proposed_roles(lines, owners):
    """Let a clear physical division resolve local group disagreements.

    Keep the orientation settled in the earlier visual review. A model
    guess on its own never moves a name from one side to the other.
    """
    roles = {i: v["role"] for i, v in enumerate(lines)}
    suggested = {}
    for i in owners:
        votes = {k for _, k in lines[i].get("votes", ())}
        if len(votes) != 1 or not votes <= {0, 1}:
            continue
        suggested[i] = ("item", "dest")[next(iter(votes))]
    counts = sum(roles[i] == g for i, g in suggested.items())
    if len(suggested) < 0.78 * len(owners) or counts < 0.78 * len(suggested):
        return roles, {}
    a = [i for i, t in suggested.items() if t == "item"]
    b = [i for i, t in suggested.items() if t == "dest"]
    if min(len(a), len(b)) < 2:
        return roles, {}
    # The populations should be separated by clear whitespace, irrespective
    # of which (if either) is on the left or at the top.
    boxes = {k: v["box"] for k, v in owners.items()}
    axes = [
        k
        for k in (0, 1)
        if any(
            max(boxes[i][k + 2] for i in x) + 36 < min(boxes[j][k] for j in y)
            for x, y in ((a, b), (b, a))
        )
    ]
    revisions = {i: g for i, g in suggested.items() if roles[i] != g}
    if not axes:
        # An isolated vote cannot reverse a column. Require two independent
        # peers in its own lane and measured contact before commitment.
        if len(revisions) != 1:
            return roles, {}
        i = next(iter(revisions))
        peers, rivals = (a, b) if i in a else (b, a)
        if not same_lane(i, peers, rivals, boxes):
            return roles, {}
        roles[i] = revisions[i]
        return roles, revisions
    roles.update(suggested)
    if 0 not in axes:
        return roles, revisions

    # Two matching column headings, outside and above both runs of shapes.
    extras = [i for i, v in enumerate(lines) if i not in owners and not v.get("votes")]
    if len(extras) == 2:
        heads = [labels.center(lines[i]["box"]) for i in extras]
        level = min(boxes[i][1] for i in suggested)
        if abs(heads[0][1] - heads[1][1]) < 26 and all(
            lines[i]["box"][3] < level for i in extras
        ):
            if all(
                any(
                    abs(np.median([labels.center(boxes[k])[0] for k in group]) - x) < 84
                    for x, _ in heads
                )
                for group in (a, b)
            ):
                for i in extras:
                    roles[i] = revisions[i] = "annotation"
                # Similarly, a detached note in the gutter, near the
                # column headers, may have a perfectly good bounding
                # box. Keep any name supported by the visual inventory
                # or an actual incident line (checked at commitment).
                west, east = sorted((a, b), key=lambda g: min(boxes[i][0] for i in g))
                left = max(boxes[i][2] for i in west)
                right = min(boxes[i][0] for i in east)
                height = np.median([boxes[i][3] - boxes[i][1] for i in suggested])
                for i in owners:
                    if lines[i].get("votes"):
                        continue
                    x, y, u, v = boxes[i]
                    if x > left + height and u < right - height and v <= level + height:
                        roles[i] = revisions[i] = "annotation"
    return roles, revisions


def hub(paths, signal):
    """Find a marked join interior to every claimed arm of a fan."""
    shared = None
    for walk in paths:
        p = np.int32(walk["path"])
        m = np.zeros_like(signal)
        cv2.polylines(m, [p], False, 1, 16)
        for pt in (p[0], p[-1]):
            cv2.circle(m, tuple(pt), 23, 0, -1)
        shared = m if shared is None else shared & m
    vals = np.where(shared, signal, 0)
    if vals.max() < 169:
        return
    y, x = np.unravel_index(vals.argmax(), vals.shape)
    return [int(x), int(y)]


def reliable(h):
    s = h["stats"]
    if h["quality"] >= 0.72 or s["strong"] < 0.83 or s["ink"] < 0.97 or s["empty"] > 10:
        return False
    if s["blank"] > 5 and not s["periodic"]:
        return False
    if s["longest"] <= 12:
        return s["paint"] >= 0.91
    if s["losses"] > 1 and s["span"] > min(0.2 * s["length"], 210):
        return False
    # An overprinted stroke must remain straight and be supported all the
    # way through the change of color, even at JPEG resolution.
    return (
        s["paint"] >= 0.88
        and s["longest"] <= 80
        and s["empty"] == 0
        and s["bend"] <= 5.0
        and s["strong"] > 0.9
    )


def along_other(h, allpaths, shape):
    pts = np.int32(h["stats"]["patch"])
    for w in allpaths:
        if w["peak"] == h["peak"] or w["stats"]["longest"] > 12:
            continue
        if {h["a"], h["b"]} & {w["a"], w["b"]}:
            continue
        m = np.zeros(shape, np.uint8)
        cv2.polylines(m, [np.int32(w["path"])], False, 1, 14)
        if m[pts[:, 1], pts[:, 0]].mean() > 0.85:
            return True
    return False


def measure(rgb, layers, owners, roles, graph, loose):
    paths = []
    for g in pigment.components(
        rgb,
        layers[0],
        mask.contrast(rgb),
        layers[3],
        list(owners.values()),
        loose=loose,
        joints=layers[1],
    ):
        ends = sorted(g["ports"])
        if g["quality"] >= 0.72 or len(ends) > 8:
            continue
        if graph:
            if len(ends) != 2:
                continue
            src, dst = ends[:1], ends[1:]
        else:
            src = [i for i in ends if roles[i] == "item"]
            dst = [i for i in ends if roles[i] == "dest"]
            if len(dst) != 1 or len(src) + 1 != len(ends):
                continue
        claims = []
        for a in src:
            w = pigment.walk(g, a, dst[0])
            if w and reliable(w):
                claims.append(w)
        if len(ends) > 2:
            if len(claims) < 2:
                continue
            joint = hub(claims, layers[1])
            if joint is None:
                continue
            for w in claims:
                w["junction"] = joint
        paths.extend(claims)
    # A long missing stretch of color is accepted only if another
    # independently verified route accounts for the occlusion.
    return [
        p
        for p in paths
        if (p["stats"]["longest"] <= 40 and p["stats"]["losses"] <= 1)
        or along_other(p, paths, layers[0].shape)
    ]


def witness(w, owners):
    a, b = w["a"], w["b"]
    path = w["path"]
    info = dict(
        color=w["color"],
        stats={k: v for k, v in w["stats"].items() if k != "patch"},
        error=w["quality"],
    )
    row = dict(
        a=a,
        b=b,
        reason="matched",
        path=[path],
        ends=[path[0], path[-1]],
        surfaces=[owners[a]["box"], owners[b]["box"]],
        sockets=[None, None],
        stage="pigment",
        support=["pigment"],
        native=False,
        joints=[],
        pigment=info,
    )
    if w["stats"].get("periodic"):
        row["intermittent"] = True
    if "junction" in w:
        row.update(junction=True, joints=[w["junction"]])
    patch = w["stats"].get("patch")
    if patch:
        row["interval"] = [patch[0], patch[-1]]
    return row


def confirm_graph(accepted, lines, rows, owners):
    # A single ambiguous contact does not convert an annotation into a node.
    incident = defaultdict(set)
    for w in accepted:
        for i in (w["a"], w["b"]):
            incident[i].add(w["peak"])
    present = {(r["a"], r["b"]) for r in rows if r["b"] is not None}
    for w in accepted:
        a, b = w["a"], w["b"]
        if (a, b) in present or (b, a) in present:
            continue
        notes = [i for i in (a, b) if lines[i]["role"] == "annotation"]
        if any(
            len(incident[i]) < 2 or not lines[i].get("votes") or owners[i]["cost"] > 24
            for i in notes
        ):
            continue
        for i in notes:
            lines[i]["role"] = "node"
        rows.append(witness(w, owners))
        present.add((a, b))


def portions(path, witness, k):
    """Number of pixels from this terminal explained by a different,
    independently traced connection leaving the same object."""
    branch = witness["path"]
    if witness["b"] == k:
        branch = branch[::-1]
    if dist(path[0], branch[0]) > 13:
        return
    x, y, u, v = cv2.boundingRect(np.int32(branch))
    if u * v > 4800000:
        return
    mask_ = np.zeros((v + 16, u + 16), np.uint8)
    cv2.polylines(mask_, [np.int32(branch) - np.int32((x - 8, y - 8))], False, 1, 12)
    ix, iy = np.rint(path - (x - 8, y - 8)).astype(int).T
    inside = (ix >= 0) & (iy >= 0) & (ix < mask_.shape[1]) & (iy < len(mask_))
    on = np.zeros(len(path), bool)
    on[inside] = mask_[iy[inside], ix[inside]]
    # Stop at the first sustained departure. Incidental contacts later
    # on a densely crossed page do not extend the shared section.
    absent = np.flatnonzero(
        np.convolve((~on).astype(int), np.ones(16), mode="valid") == 16
    )
    count = int(absent[0]) if len(absent) else len(path)
    if count < max(62, 0.18 * len(path)) or count > 0.84 * len(path):
        return
    if np.mean(on[:count]) < 0.94:
        return
    return count, witness["a"] + witness["b"] - k, witness


def through_node(row, left, right, lines, owners):
    if left != right or not row.get("bridges") or left not in owners:
        return False
    if lines[left]["role"] != "node":
        return False
    for bridge in row["bridges"]:
        if bridge.get("note") != lines[left]["text"]:
            continue
        if labels.contains(owners[left]["box"], labels.center(bridge["box"])):
            return True
    return False


def composite_route(row, arms, lines, owners, layers):
    """An apparent line can be two different colored lines. Verify
    both full alternatives before discarding a proposed shortcut."""
    from . import geometry, shared_tail

    a, b = row["a"], row.get("b")
    if (
        b is None
        or row.get("junction")
        or row.get("native")
        or row.get("stage") == "pigment"
    ):
        return False
    if not arms.get(a) or not arms.get(b):
        return False
    if any(w["a"] + w["b"] == a + b for w in arms[a]):
        return False
    walk = shared_tail.samples(row)
    if walk is None:
        return False

    def starts(k, path):
        if len(arms[k]) > 8:
            return []
        return [v for w in arms[k] if (v := portions(path, w, k))]

    first, last = starts(a, walk), starts(b, walk[::-1])
    for n, left, x in first:
        for m, right, y in last:
            if through_node(row, left, right, lines, owners):
                return True
            if left == right or row.get("bridges"):
                continue
            if abs(n + m - len(walk)) > min(56, 0.11 * len(walk)):
                continue
            if x["peak"] == y["peak"] or dist(x["color"], y["color"]) < 68:
                continue
            cut = (n + len(walk) - m) // 2
            if geometry.maximum(layers[1], walk[cut], 26) > 72:
                continue
            if 48 <= cut < len(walk) - 48 and shared_tail.turn(walk, cut, 48) > 30:
                return True
    return False


def reconcile_graph(accepted, lines, rows, owners, layers):
    # A surface treated as a note in the first pass can now have two
    # separate measured connections. Revisit any shortcut it justified.
    present = {tuple(sorted((r["a"], r["b"]))) for r in rows if r.get("b") is not None}
    if len(present) > 120:
        return
    arms = defaultdict(list)
    for w in accepted:
        if tuple(sorted((w["a"], w["b"]))) not in present:
            continue
        if w.get("junction") or w["stats"].get("periodic") or w["stats"]["ink"] < 0.948:
            continue
        for k in (w["a"], w["b"]):
            arms[k].append(w)
    rows[:] = [r for r in rows if not composite_route(r, arms, lines, owners, layers)]


def anchored(row, owners):
    """A true PDF stroke can still belong to the adjacent picture."""
    if not row.get("native"):
        return False
    from .labels import box_dist

    for i, pt in zip((row["a"], row["b"]), row["ends"]):
        if i not in owners or box_dist(owners[i]["box"], pt) <= 26:
            continue
        if any(box_dist(v["box"], pt) < 12 for j, v in owners.items() if j != i):
            return False
    return True


def uninterrupted(w):
    s = w["stats"]
    return (
        s["longest"] == 0
        and s["blank"] == 0
        and s["empty"] == 0
        and s["ink"] >= 0.995
        and s["strong"] >= 0.985
        and s["paint"] >= 0.998
        and not s["periodic"]
    )


def fuller_walk(row, chosen):
    """A collapsed elbow can skip a section without changing either name."""
    from . import proof

    stats = chosen["stats"]
    if (
        row.get("native")
        or row.get("bridges")
        or not row.get("ends")
        or stats["paint"] < 0.985
        or stats["strong"] < 0.97
        or stats["longest"] > 11
        or stats["empty"] > 1
        or stats["periodic"]
    ):
        return False
    path = chosen["path"]
    if max(dist(path[0], row["ends"][0]), dist(path[-1], row["ends"][1])) > 18:
        return False

    def length(points):
        return sum(dist(a, b) for a, b in zip(points, points[1:]))

    initial = length(proof.route(row))
    replacement = length(path)
    # Both walks must use the same contacts. Do not detour around a loop.
    return initial + max(16, 0.025 * initial) < replacement < 1.18 * initial


def follows_frame(row, chosen, owners):
    """A mask may connect a real stroke and two sides of a card border."""
    from . import proof

    if row.get("native") or row.get("bridges") or not uninterrupted(chosen):
        return False
    target = [chosen["path"][0], chosen["path"][-1]]
    for i, label in enumerate((row["a"], row["b"])):
        point = target[i]
        if (
            dist(point, row["ends"][i]) < 36
            or dist(target[1 - i], row["ends"][1 - i]) > 24
        ):
            continue
        outline = np.asarray(owners[label]["outline"], np.float32)

        def near(p):
            return abs(cv2.pointPolygonTest(outline, tuple(p), True)) <= 12

        if not near(point):
            continue
        walk = proof.route(row)
        if i:
            walk.reverse()
        # Require the original route to reach the same contact before
        # following the frame. A different terminal is not a substitute.
        for a, b in zip(walk, walk[1:]):
            if not near(a):
                break
            if dist(a, point) < 14:
                return True
            if not near([(x + y) * 0.5 for x, y in zip(a, b)]):
                break
    return False


def solitary(stub, accepted, row, n):
    """A single item may end in free space among complete, separate wires.

    The pigment detector already requires a walk from a printed boundary,
    a visible terminal and no forward or sideways ink in its neighborhood.
    Before contradicting an apparent link also require its source stretch to
    coincide with that walk and a different, intact wire at the destination.
    """
    from . import proof

    if row.get("junction") or row.get("bridges") or row.get("native"):
        return False
    peak = stub["peak"]
    if peak >= 180 or dist(stub["start"], stub["tip"]) < 95:
        return False
    solid = [
        w
        for w in accepted
        if not w.get("junction")
        and w["peak"] < 180
        and w["stats"]["longest"] <= 11
        and w["stats"]["paint"] > 0.95
        and not w["stats"]["periodic"]
    ]
    if len({w["peak"] for w in solid}) < 3 or len({w["a"] for w in solid}) < max(
        3, 0.50 * n
    ):
        return False
    if not any(w["peak"] == peak for w in solid):
        return False
    if row["b"] is None:
        return row.get("reason") == "single"
    if not any(
        w["b"] == row["b"]
        and w["peak"] != peak
        and dist(w["path"][-1], row["ends"][-1]) < 18
        for w in solid
    ):
        return False
    walk = proof.route(row)
    if len(walk) < 2:
        return False
    # Compare the actual near-source traces. Ignore endpoint quantization.
    first = stub["path"]
    b = np.array(first)
    base = b.min(axis=0) - 15
    width, height = b.max(axis=0) - base + 16
    if max(width, height) > 2000:
        return False
    mask_ = np.zeros((height, width), np.uint8)
    cv2.polylines(mask_, [np.int32(np.asarray(walk) - base)], False, 1, 17)
    x, y = np.int32(b - base).T
    return bool(np.mean(mask_[y, x]) > 0.83)


def confirm_assignments(accepted, lines, rows, owners, roles, revisions, loose):
    approved = defaultdict(dict)
    for w in accepted:
        approved[w["a"]][w["b"]] = w
    fan = {w["peak"] for w in accepted if w.get("junction")}
    touched = {k for w in accepted for k in (w["a"], w["b"])}
    incident = {k for r in rows if r.get("b") is not None for k in (r["a"], r["b"])}
    for i in list(revisions):
        if revisions[i] == "annotation" and i in touched | incident:
            roles[i] = lines[i]["role"]
            revisions.pop(i)
    if any(i not in touched for i, r in revisions.items() if r != "annotation"):
        return
    for i, role in revisions.items():
        lines[i].update(role=role, earlier_role=lines[i]["role"])
    output = []
    by_id = {r["a"]: r for r in rows}
    for i, role in roles.items():
        if role != "item":
            continue
        row = by_id.get(i, dict(a=i, b=None, reason="ambiguous"))
        if row["b"] is not None and roles[row["b"]] != "dest":
            row = dict(a=i, b=None, reason="ambiguous")
        if len(approved[i]) == 1:
            chosen = next(iter(approved[i].values()))
            if (
                row["b"] != chosen["b"]
                and not anchored(row, owners)
                and (
                    not row.get("gap")
                    or (
                        row.get("rejection") == "visible break"
                        and uninterrupted(chosen)
                    )
                )
            ):
                row = witness(chosen, owners)
            elif row["b"] == chosen["b"]:
                support = list(dict.fromkeys(row["support"] + ["pigment"]))
                if (
                    (
                        chosen.get("junction")
                        and not row.get("native")
                        and chosen["stats"]["paint"] > 0.99
                        and chosen["stats"]["longest"] < 6
                    )
                    or fuller_walk(row, chosen)
                    or follows_frame(row, chosen, owners)
                ):
                    # The unseparated centerline can drift across the acute
                    # wedge between neighboring arms. Draw the color-separated
                    # approach through the confirmed marker in that case.
                    row = witness(chosen, owners)
                row["support"] = support
        elif (
            not approved[i]
            and (row["b"] is not None or row.get("reason") == "single")
            and not row.get("native")
        ):
            # A gap can occur on a shared fan or a standalone wire.
            # Do not jump to an adjacent trunk.
            for stub in loose:
                if (
                    stub["a"] == i
                    and (
                        (len(fan) >= 2 and stub["peak"] in fan)
                        or solitary(stub, accepted, row, len(rows))
                    )
                    and (row["b"] is None or dist(stub["start"], row["ends"][0]) < 17)
                ):
                    opened = dict(
                        path=[stub["path"]], ends=[stub["start"], stub["tip"]]
                    )
                    row = dict(
                        a=i,
                        b=None,
                        reason="unconnected",
                        rejection="Separate stroke ends in free space",
                        open_trace=opened,
                    )
                    break
        output.append(row)
    rows[:] = output


def review(rgb, layers, owners, lines, rows, graph=False):
    if len(owners) < max(5, 0.72 * len(lines)):
        return
    roles, revisions = ({}, {}) if graph else proposed_roles(lines, owners)
    loose = []
    candidates = measure(rgb, layers, owners, roles, graph, loose)
    # A neutral gray sometimes encodes one of the fan groups. Count
    # it only when separate measured arms reach an actual junction.
    palette = {w["peak"] for w in candidates if w["peak"] < 180}
    if not palette or (
        len(palette) == 1
        and not any(w["peak"] > 180 and w.get("junction") for w in candidates)
    ):
        return
    if len(candidates) < max(3, 0.3 * len(rows)):
        return
    if graph:
        confirm_graph(candidates, lines, rows, owners)
        reconcile_graph(candidates, lines, rows, owners, layers)
    else:
        confirm_assignments(candidates, lines, rows, owners, roles, revisions, loose)
