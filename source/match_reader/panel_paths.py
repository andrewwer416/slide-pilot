"""Trace between named boxes and verify common spines before assigning edges."""

from itertools import combinations
from math import dist

import cv2
import numpy as np

from . import block_arrows, blocks, ridges
from . import frame_paths as fp
from . import shared_frames as shared
from .labels import center, dimension


def channels(rgb, frames):
    label = np.zeros(rgb.shape[:2], np.uint16)
    for i, f in enumerate(frames, 1):
        cv2.fillConvexPoly(label, f.hull, i)
    extent = cv2.dilate(label, np.ones((11, 11), np.uint8)) > 0
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    active = (s >= 66) & (v > 64) & ~extent
    mono = (v < 208) & (s < 107) & ~extent
    if mono.mean() < 0.33:
        yield "tone", label, mono.astype(np.uint8), None
    if active.sum() < 100:
        return
    for _ in range(4):
        if active.sum() < 100:
            break
        top = int(np.argmax(np.bincount(h[active])))
        d = cv2.absdiff(h, top)
        similar = (d < 11) | (d > 169)
        use = similar & active
        active[similar] = False
        if 110 < use.sum() < 0.22 * use.size:
            pigment = (similar & (s >= 66) & (v > 64)).astype(np.uint8)
            yield "color", label, use.astype(np.uint8), pigment


def mark(frames, i, j, line, stage):
    seq = np.asarray(line, dtype=int).tolist()
    return dict(
        a=i,
        b=j,
        ends=[seq[0], seq[-1]],
        path=[seq],
        native=False,
        reason="matched",
        stage=stage,
        support=["measured line", "two surfaces"],
        joints=[],
        sockets=[None, None],
        surfaces=[list(frames[k].box) for k in (i, j)],
    )


def mouths(frames, mask):
    """Read distinct contacts, including several on a single side.
    Never use the midpoint of a long tangential pass alongside a box.
    """
    result = []
    height, width = mask.shape
    for i, f in enumerate(frames):
        x, y, u, v = f.box
        if min(x, y, width - u, height - v) < 8:
            continue
        for axis, j, left_edge, r, sign in (
            (1, y - 7, x, u, 1),
            (1, v + 6, x, u, -1),
            (0, x - 7, y, v, 1),
            (0, u + 6, y, v, -1),
        ):
            a, b = left_edge, r
            strip = (mask if axis else mask.T)[j, a:b]
            for p, q in blocks.groups(strip):
                if not 1 < q - p <= min(52, (r - left_edge) * 0.58):
                    continue
                mid = a + round((p + q - 1) * 0.5)
                if min(mid - left_edge, r - mid) < 5:
                    continue
                result.append((i, (mid, j) if axis else (j, mid), axis, sign))
                if len(result) > 88:
                    return []
    return result


def continues(pigment, line):
    """A line that continues past a panel is not attached to it.

    Inspect the unmasked paint at both tips. At a curved approach,
    extrapolate only the last short tangent, not a diagonal across turns.
    """
    if pigment is None:
        return False
    for side in (line, line[::-1]):
        p = np.asarray(side[0], float)
        q = next((q for q in side if dist(p, q) > 32), side[-1])
        if dist(p, q) < 20:
            continue
        axis = (p - q) / dist(p, q)
        data, _ = ridges.slices(pigment, p, axis, (16, 38), 3)
        if data.any(axis=1).mean() > 0.85:
            return True
    return False


def strands(frames, ink, pigment):
    """Test each candidate contact pair independently. In particular two
    diagonals can cross a third line and share both of its arrowheads.
    """
    ports = mouths(frames, ink)
    if len(ports) > 42:
        return
    for (i, p, k, s), (j, q, second_axis, t) in combinations(ports, 2):
        if i == j or dist(p, q) < 25:
            continue
        reach = dist(p, q)
        if (p[k] - q[k]) * s < 0.31 * reach or (
            q[second_axis] - p[second_axis]
        ) * t < 0.31 * reach:
            continue
        flags = [fp.flared(ink, [p, q]), fp.flared(ink, [q, p])]
        if not any(flags):
            continue
        if continues(pigment, [p, q]):
            continue
        if not fp.direct(ink, p, q):
            # A stroke can graze a shadow. Inspect its original color in
            # the unmasked image. Both tips still have to be at real ports.
            if pigment is None:
                continue
            fit = ridges.refine(pigment, np.array(p), np.array(q))
            if not fit:
                continue
            start, axis, width = fit
            end = start + axis * reach
            if max(dist(start, p), dist(end, q)) > 6 or width > 20:
                continue
            p2, q2 = map(tuple, np.rint([start, end]).astype(int).tolist())
            if any(
                not 0 <= x < ink.shape[1] or not 0 <= y < len(ink) for x, y in (p2, q2)
            ):
                continue
            if not fp.direct(pigment, p2, q2):
                continue
            w, c, body = ridges.profile(pigment, np.array(p2), np.array(q2))
            if (body > width * 2).mean() > 0.13 or (body < 1).any():
                continue
        else:
            p2, q2 = p, q
        xy = np.rint(np.linspace(p2, q2, 1 + round(reach))).astype(int)
        x, y = xy.T
        if ink[y, x].mean() < 0.79:
            continue
        yield dict(
            mark(frames, i, j, [p2, q2], "separate contacts"),
            flares=flags,
            straight=True,
        )


def bus(m, offset, frames, ports):
    """Each leg must land directly on the same uninterrupted bar."""
    if len(ports) < 3:
        return []
    options = []
    for axis, sign, root in shared.axes(frames, ports, tolerance_fraction=0.27):
        other = 1 - axis
        transverse = [pt[other] for i, pt, d in ports]
        lo, hi = min(transverse), max(transverse)
        if hi - lo < 40 or max(d for i, p, d in ports) > 15:
            continue
        section = (m if axis else m.T)[:, lo - offset[other] : hi + 1 - offset[other]]
        stripes = list(blocks.groups(section.mean(axis=1) > 0.96))
        if len(stripes) != 1:
            continue
        a, b = stripes[0]
        if b - a > 25:
            continue
        middle = offset[axis] + (a + b - 1) // 2
        turns = []
        for idx, (i, p, d) in enumerate(ports):
            c = list(p)
            c[axis] = middle
            if sign * (middle - p[axis]) * (1 if idx == root else -1) < 8:
                break
            if (p[axis] - center(frames[i].box)[axis]) * (middle - p[axis]) <= 0:
                break
            origin = np.subtract(p, offset)
            corner = np.subtract(c, offset)
            if not fp.direct(m, origin, corner):
                break
            turns.append(c)
        else:
            i, p, _ = ports[root]
            fan = []
            for h, (j, q, _) in enumerate(ports):
                if h == root:
                    continue
                seq = [p, turns[root], turns[h], q]
                fan.append(mark(frames, i, j, seq, "shared branch"))
            options.append(fan)
    return options[0] if len(options) == 1 else []


def straight_or_elbow(frames, ports, local, pos):
    if max(d for i, p, d in ports) > 13:
        return
    row = fp.route(local, *ports, pos, frames)
    if not row:
        return
    if row["straight"]:
        return row
    # A missing sibling can leave a single branch of an otherwise
    # complete fan. Require entrances on facing edges, in the direction
    # of travel. Two siblings enter the same face and fail this check.
    (i, p, _), (j, q, _) = ports
    for axis in (0, 1):
        # A bar left behind when the shared stem is broken looks like
        # a U. Two similarly aligned mouths on the same face cannot
        # distinguish this from an intended link. Withhold the pair.
        left, right = frames[i].box, frames[j].box
        if abs(p[axis] - q[axis]) <= max(
            18, 0.20 * min(dimension(b)[axis] for b in (left, right))
        ):
            a = p[axis] - center(left)[axis]
            b = q[axis] - center(right)[axis]
            if (
                a * b > 0
                and min(abs(a) / dimension(left)[axis], abs(b) / dimension(right)[axis])
                > 0.38
            ):
                return
    for axis in (0, 1):
        relation = np.sign(q[axis] - p[axis])
        if not relation:
            continue
        if abs(q[axis] - p[axis]) < 30:
            continue
        if (
            relation * (p[axis] - center(frames[i].box)[axis])
            < 0.33 * dimension(frames[i].box)[axis]
        ):
            continue
        if (
            relation * (center(frames[j].box)[axis] - q[axis])
            < 0.33 * dimension(frames[j].box)[axis]
        ):
            continue
        if shared.path(local, pos, *ports, axis):
            return row
    shape = cv2.approxPolyDP(np.asarray(row["path"][0], np.int32), 5.5, False).reshape(
        -1, 2
    )
    if len(shape) == 2 and any(row["flares"]):
        return row
    if not 3 <= len(shape) <= 5:
        return
    arr = np.abs(np.diff(shape, axis=0))
    if np.max(arr.min(axis=1)) > 6:
        return
    # An outside border can touch two boxes along their edges.
    # Require a normal approach aimed into at least one face.
    inside = 0
    for (i, p, d), z in zip(ports, [shape[1], shape[-2]]):
        axis = (np.subtract(p, z)) / max(1, dist(p, z))
        inside += frames[i].has(p + axis * 22, -11)
    if not inside:
        return
    if len(shape) > 3 and inside != 2 and not any(row["flares"]):
        return
    return row


def freestanding(m, frames):
    for (p, q, width, _), outline in block_arrows.arrows(m):
        # Cropping the cards out can truncate a longer shaft.
        # A freestanding arrow has paper visible at each end.
        owners = []
        for point, other in ((p, q), (q, p)):
            axis = (point - other) / dist(p, q)
            options = []
            for i, f in enumerate(frames):
                span = min(dimension(f.box))
                gap = -cv2.pointPolygonTest(f.hull, tuple(map(float, point)), True)
                if not 12 < gap < min(span * 0.50, dist(p, q) * 0.46):
                    continue
                if not f.has(point + axis * (gap + span * 0.26), -span * 0.13):
                    continue
                options.append(i)
            if len(options) != 1:
                break
            owners += options
        else:
            if owners[0] == owners[1]:
                continue
            row = mark(frames, *owners, np.rint([p, q]), "detached block arrow")
            row.update(straight=True, flares=[False, True])
            yield row


def overlay(rgb, m):
    possible = (rgb.max(axis=2) - rgb.min(axis=2) > 63) & (
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 215
    )
    out = m.copy()
    for shape in ((25, 1), (1, 25)):
        covered = cv2.morphologyEx(
            m, cv2.MORPH_CLOSE, np.ones(shape, np.uint8), borderValue=0
        )
        out[(covered > 0) & possible] = 1
    if np.any(out != m):
        out = cv2.morphologyEx(
            out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), borderValue=0
        )
    return out


def infer(row, added):
    line = np.asarray(row["path"][0], np.int32)
    x, y, w, h = cv2.boundingRect(line)
    region = added[y : y + h, x : x + w]
    if not region.any():
        return
    track = np.zeros((h, w), np.uint8)
    cv2.polylines(track, [(line - (x, y)).astype(np.int32)], False, 1, 2)
    change = region & track
    if not change.any():
        return
    contours, _ = cv2.findContours(change, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    row["bridges"] = [
        dict(
            box=[x + left_edge, y + t, x + left_edge + a, y + t + b],
            reason="small break at junction or overprint",
        )
        for left_edge, t, a, b in map(cv2.boundingRect, contours)
    ]


def facing(a, b, frames):
    i, p, d = a
    j, q, e = b
    if max(d, e) > 8:
        return
    for k in (0, 1):
        gap = q[k] - p[k]
        if abs(gap) < 36:
            continue
        # Both contacts must be on the near, facing edges.
        if any(
            s * (pt[k] - center(frames[idx].box)[k])
            < 0.45 * dimension(frames[idx].box)[k]
            for (idx, pt, _), s in ((a, np.sign(gap)), (b, -np.sign(gap)))
        ):
            continue
        yield k


def advances(row, axis):
    """On parallel rows, accept a slanted touch only when the path keeps
    advancing along the direction normal to both panels. A vertical tie or
    any reversal cannot distinguish the two ways to leave a shared bar.
    """
    pts = np.asarray(row["path"][0], np.int32)
    steps = cv2.approxPolyDP(pts, 3.5, False).reshape(-1, 2)
    if len(steps) > 6:
        return False
    delta = np.diff(steps, axis=0)
    if max(abs(delta).sum(axis=0) - abs(steps[-1] - steps[0])) > 6:
        return False
    lengths = np.linalg.norm(delta, axis=1)
    return bool(np.all((lengths < 14) | (abs(delta[:, axis]) > 0.16 * lengths)))


def overlap_marks(row, peers):
    """Flag the shared part of a diagonal branch, leaving a directly
    measurable crossbar unqualified. A meeting at a point is insufficient.
    """
    if row["straight"]:
        return
    for r in peers:
        if r is row or not r["straight"]:
            continue
        common = {row["a"], row["b"]} & {r["a"], r["b"]}
        if not common:
            continue
        (site,) = common
        path = row["path"][0]
        if row["a"] != site:
            path = path[::-1]
        axis = np.subtract(*r["ends"])
        axis = axis / np.linalg.norm(axis)
        end = path[0]
        for p in path[1:]:
            delta = np.subtract(p, path[0])
            if abs(delta @ np.array([axis[1], -axis[0]])) > 5:
                break
            end = p
        if dist(end, path[0]) > 12:
            x, y, w, h = cv2.boundingRect(np.array([path[0], end], np.int32))
            row.setdefault("bridges", []).append(
                dict(
                    box=[x, y, x + w, y + h],
                    reason="inferred ownership along shared bar",
                )
            )


def explained(part, bundle, offset):
    """A stroke extending beyond a tee is a crossing.

    Reject a split when these proposed lines would leave a substantial
    arm with no endpoint. Keep directly measured through-lines.
    """
    rest = part.copy()
    for row in bundle:
        pts = np.subtract(row["path"][0], offset).astype(np.int32)
        cv2.polylines(rest, [pts], False, 0, 16)
    return not rest.any()


def forward(label, ink, frames):
    """Resolve parallel progressions, without completing a clique.
    All accepted strokes have to agree on the axis of progression.
    """
    n, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n > 4600:
        return
    ports = fp.contacts(frames, label, ids, stats, density=24)
    if len(ports) > 160:
        return
    by_axis = [[], []]
    for k, group in ports.items():
        if not 2 <= len(group) <= 4:
            continue
        x, y, w, h, size = stats[k].tolist()
        if w * h > 520000:
            continue
        part = (ids[y : y + h, x : x + w] == k).astype(np.uint8)
        for axis in (0, 1):
            bundle = []
            for a, b in combinations(group, 2):
                if axis not in facing(a, b, frames):
                    continue
                row = fp.route(part, a, b, (x, y), frames)
                if not row or not advances(row, axis):
                    continue
                row.update(
                    surfaces=[list(frames[row[key]].box) for key in ("a", "b")],
                    stage="facing panels",
                )
                bundle.append(row)
            # A four-way intersection needs two independent through lines.
            if len(group) == 4:
                straight = [r for r in bundle if r["straight"]]
                if len({r[j] for r in straight for j in ("a", "b")}) != 4:
                    bundle = straight
                if len(bundle) > 3 or not explained(part, bundle, (x, y)):
                    bundle = straight
            for row in bundle:
                overlap_marks(row, bundle)
            by_axis[axis].extend(bundle)
    if sum(bool(rows) for rows in by_axis) != 1:
        return
    rows = max(by_axis, key=len)
    keys = {frozenset((r["a"], r["b"])) for r in rows}
    if len(keys) != len(rows) or len(rows) < 0.5 * len(frames):
        return
    if len(set().union(*keys)) < 0.73 * len(frames):
        return
    return rows


def double_exposure(rgb, a, z, b):
    """Decide whether the same shadower was drawn twice on one arm.

    In an antialiased drop shadow one draw transmits a fraction t of
    the background. Repainting it at the same location transmits t*t.
    Test several distinct scanlines outside the colored core. Reject
    different-colored pens, textured backgrounds and uneven arms.
    """
    axis = np.asarray(b) - a
    if min(abs(axis)) > 1 or min(dist(a, z), dist(z, b)) < 52:
        return
    major = int(abs(axis[1]) > abs(axis[0]))
    # Use (length, width) coordinates even on vertical strokes.
    view = rgb if major else rgb.transpose(1, 0, 2)
    x, y = z[major], z[1 - major]
    if y < 15 or y + 16 > view.shape[1]:
        return

    def strips(p):
        step = 1 if p[major] > x else -1
        spans = x + step * np.arange(12, abs(x - p[major]) - 12)
        return view[spans, y - 15 : y + 16].astype(float)

    left, right = strips(a), strips(b)
    if max(np.ptp(arm, axis=0).max() for arm in (left, right)) > 6:
        return
    profiles = np.array([arm.mean(axis=0) for arm in (left, right)])
    borders = profiles[:, [0, 1, 2, -3, -2, -1]].reshape(-1, 3)
    paper = borders.mean(axis=0)
    if np.min(paper) < 150 or np.ptp(borders, axis=0).max() > 4:
        return
    # Both arms must share a colored centerline.
    core = profiles[:, 14:17]
    if not (
        (np.ptp(core, axis=2).min(axis=0) > 52)
        & (np.abs(core[0] - core[1]).max(axis=1) < 6)
    ).any():
        return
    t = profiles / paper
    neutral = np.ptp(t, axis=2).max(axis=0) < 0.041
    if np.any(t[:, neutral] > 1.03):
        return
    loss = 1 - t[:, neutral].mean(axis=2)
    valid = (loss.min(axis=0) > 0.047) & (loss.max(axis=0) < 0.54)
    if valid.sum() < 3:
        return
    dark = int(np.argmax(loss[:, valid].mean(axis=1)))
    faint = 1 - dark
    if np.max(loss[faint] - loss[dark]) > 0.018:
        return
    if np.ptp(loss[faint, valid]) < 0.030:
        return
    delta = abs(t[dark, neutral][valid] - t[faint, neutral][valid] ** 2)
    if delta.max() < 0.041 and delta.mean() < 0.020:
        return dark


def isolated_stems(frames, label, ink, pigment):
    """Single-color unbranched shafts ending away from any other box."""
    n, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n > 4600:
        return
    for k, ports in fp.contacts(frames, label, ids, stats).items():
        if len(ports) != 1:
            continue
        i, p, d = ports[0]
        if d > 7:
            continue
        x, y, w, h, _ = stats[k].tolist()
        if not 2 <= min(w, h) <= 9 or max(w, h) < 40:
            continue
        axis = int(h > w)
        t = y if axis else x
        length = max(w, h)
        q = list(p)
        sign = 1 if p[axis] < t + length / 2 else -1
        q[axis] = t + length - 1 if sign == 1 else t
        if abs(q[axis] - p[axis]) < length - 4:
            continue
        if (p[axis] - center(frames[i].box)[axis]) * sign < 0.42 * dimension(
            frames[i].box
        )[axis]:
            continue
        view = pigment if axis else pigment.T
        transverse = p[1 - axis]
        reach = np.arange(p[axis] - 5 * sign, q[axis] + sign, sign)
        if min(reach) < 0 or max(reach) >= len(view) or transverse < 2:
            continue
        if not view[reach, transverse].all():
            continue
        beyond = np.arange(7, 18) * sign + q[axis]
        if min(beyond) < 0 or max(beyond) >= len(view):
            continue
        if view[beyond, transverse - 2 : transverse + 3].any():
            continue
        yield i, p, q, axis, sign


def ownership(rgb, frames, spine, stems):
    line = (
        cv2.approxPolyDP(np.asarray(spine["path"][0], np.int32), 4, False)
        .reshape(-1, 2)
        .tolist()
    )
    candidates = []
    for i, p, q, k, step in stems:
        if i in (spine["a"], spine["b"]):
            continue
        for j, (a, b) in enumerate(zip(line, line[1:])):
            if abs(b[k] - a[k]) > 1:
                continue
            joint = q.copy()
            joint[k] = a[k]
            if not 1 <= step * (joint[k] - q[k]) <= 4:
                continue
            xx, yy = np.linspace(q, joint, 1 + abs(joint[k] - q[k])).astype(int).T
            samples = rgb[yy, xx]
            if np.any(
                255 * np.ptp(samples.astype(float), axis=1)
                <= 66 * samples.max(axis=1).astype(float)
            ):
                continue
            if not min(a[1 - k], b[1 - k]) < joint[1 - k] < max(a[1 - k], b[1 - k]):
                continue
            side = double_exposure(rgb, a, joint, b)
            if side is None or j + side not in (0, len(line) - 1):
                continue
            target = line[j + side]
            dest = spine["b" if side else "a"]
            row = mark(frames, i, dest, [p, joint, target], "overlapping strokes")
            row["support"].append("shared shadow profile")
            bounds = list(map(min, zip(joint, target))) + list(
                map(max, zip(joint, target))
            )
            row["bridges"] = [
                dict(
                    box=[v + d for v, d in zip(bounds, (-1, -1, 2, 2))],
                    reason="arm inferred from doubled shadow",
                )
            ]
            candidates.append(row)
    if len(candidates) == 1:
        return candidates[0]


def secondary(rgb, frames, label, rows, ink, pigment, isolated):
    """A unique contrasting stroke can connect two established panels.
    Only infer a second path beneath it with independent overlap evidence.
    """
    reached = {r[k] for r in rows for k in ("a", "b")}
    used = {frozenset((r["a"], r["b"])) for r in rows}
    ends = [p for r in rows for p in r["ends"]]
    additional = [
        r
        for r in isolated
        if {r["a"], r["b"]} & reached
        and frozenset((r["a"], r["b"])) not in used
        and not r.get("bridges")
        and not any(r.get("flares", []))
        and min(dist(p, q) for p in r["ends"] for q in ends) > 21
    ]
    if len(additional) != 1:
        return rows
    spine = additional[0]
    branch = ownership(rgb, frames, spine, isolated_stems(frames, label, ink, pigment))
    if branch and frozenset((branch["a"], branch["b"])) not in used:
        additional.append(branch)
    elif not {spine["a"], spine["b"]} <= reached:
        return rows
    return rows + additional


def route(rgb, frames, kind, label, raw, pigment):
    ink = overlay(rgb, raw) if kind == "tone" else raw
    if kind != "tone":
        # Closing is only for measuring a fan. Do not assemble a direct
        # connection this way. Report every inferred stretch on each walk.
        joined = np.maximum(
            *[
                cv2.morphologyEx(
                    ink, cv2.MORPH_CLOSE, np.ones(s, np.uint8), borderValue=0
                )
                for s in ((7, 1), (1, 7))
            ]
        )
    else:
        joined = ink
    n, ids, stats, _ = cv2.connectedComponentsWithStats(joined)
    if n > 4600:
        return []
    contacts = fp.contacts(frames, label, ids, stats, density=36, limit=23000)
    if len(contacts) > 190:
        return []
    rows = []
    for z, ports in contacts.items():
        if not 2 <= len(ports) <= 16:
            continue
        x, y, w, h, area = stats[z].tolist()
        if w * h > 1250000:
            continue
        part = (ids[y : y + h, x : x + w] == z).astype(np.uint8)
        if len(ports) == 2:
            if kind != "tone":
                part &= raw[y : y + h, x : x + w]
            row = straight_or_elbow(frames, ports, part, (x, y))
            if row and not continues(pigment, row["path"][0]):
                rows.append(row)
        else:
            rows.extend(bus(part, (x, y), frames, ports))
    # Adjacent contacts in a common component are not exclusive.
    if kind != "tone":
        rows.extend(strands(frames, raw, pigment))
        if sum(any(r.get("flares", [])) for r in rows) >= 2:
            rows.extend(freestanding(raw, frames))
    added = joined & (1 - raw)
    for row in rows:
        row.update(surfaces=[list(frames[row[k]].box) for k in ("a", "b")])
        infer(row, added)
    return rows
