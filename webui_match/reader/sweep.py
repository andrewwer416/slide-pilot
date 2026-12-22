"""Search for continuous, gently turning strokes between physical contacts.

A threshold intersection is not a compulsory junction. On a shallow crossing
there may be more than one way through the same ink. A sequence of transverse
cross-sections retains the incident angle while scoring each continuation.
All coordinates are measured on the slide. Missing middle sections incur a
penalty and an unsupported span cannot qualify as an observation.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import atan2, dist, pi

import cv2
import numpy as np

from . import anchors


@dataclass
class Contact:
    uid: int
    label: int
    tip: dict
    cost: float
    margin: float

    def along(self, axis):
        x, y = self.tip["xy"]
        return (y, x) if axis else (x, y)

    def slope(self, axis):
        dx, dy = self.tip["axis"]
        return (dy, dx) if axis else (dx, dy)


def contacts(resources, keys, lines, objects):
    tips = []
    for k in keys:
        surface = resources[k]
        paths = surface["paths"]
        bound = anchors.bind_cards(surface["objs"], lines)
        offs = anchors._alignments(lines, paths)
        for p in paths:
            if p["length"] < 72:
                continue
            for tip in p["ends"]:
                if tip.get("interior"):
                    continue
                port = anchors.nearest(tip, surface["objs"], lines, bound, offs)
                if not port or port["cost"] > 37 or port["margin"] < 5:
                    continue
                tips.append((port["cost"] + 0.02 * (255 - tip["tip"]), port, tip))
    out = []
    for _, v, t in sorted(tips, key=lambda z: z[0]):
        i = v["label"]
        if any(dist(t["xy"], c.tip["xy"]) < 11 and c.label == i for c in out):
            continue
        out.append(Contact(len(out), i, t, v["cost"], v["margin"]))
        if len(out) > 82:
            return []
    return out


def turn(theta, other):
    delta = abs(theta - other)
    if delta > pi:
        delta = 2 * pi - delta
    return max(0, delta - 0.070) ** 2 + 0.14 * max(0, delta - 0.12)


def stroke_map(rgb, b, c, kind):
    all_ = c[0]
    plain, pulse = c[5:7]
    if kind == "pulse":
        return pulse
    if kind == "plain":
        # The pattern layer can be uncertain at a crossing. Permit the
        # overall line layer to contribute where no dash run is indicated.
        gap = np.maximum(b[0], all_).astype(np.float32) * (
            1 - pulse.astype(np.float32) / 255.0
        )
        return np.maximum(plain, (gap * 0.74).astype(np.uint8))
    return np.maximum(b[0], all_)


def section(peak, x):
    column = peak[:, x]
    hits = np.flatnonzero(column > 43)
    if not len(hits):
        return []
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
    levels = []
    for g in groups:
        if len(g) > 27:
            continue
        levels.append(float((g @ column[g]) / column[g].sum()))
    return levels if len(levels) < 43 else []


def arcs(raw, outer, points_a, points_b):
    # Caller works in (along, transverse) order.
    if not points_a or not points_b:
        return {}
    a = np.array(points_a)
    b = np.array(points_b)
    dx = b[None, :, 0] - a[:, None, 0]
    dy = b[None, :, 1] - a[:, None, 1]
    aa, bb = np.nonzero((dx > 0) & (np.abs(dy) < dx * 1.83 + 6))
    if not len(aa):
        return {}
    sample = np.linspace(0.03, 0.97, 13)[None, :, None]
    xy = np.rint(a[aa, None, :] * (1 - sample) + b[bb, None, :] * sample).astype(
        np.int32
    )
    x = xy[:, :, 0]
    y = xy[:, :, 1]
    wide = outer[y, x].astype(np.float32) / 255.0
    along = raw[y, x].astype(np.float32) / 255.0
    supported = wide >= 0.16
    weight = 1.0 - 0.67 * wide.mean(1) - 0.33 * along.mean(1)
    loss = (np.maximum(0.0, weight - 0.086) ** 1.42) * 0.43
    slopes = np.arctan2(dy[aa, bb], dx[aa, bb])
    out = defaultdict(list)
    good = (supported.mean(1) > 0.59) & (weight < 0.69)
    for i, j, score, angle in zip(
        aa[good].tolist(), bb[good].tolist(), loss[good].tolist(), slopes[good].tolist()
    ):
        out[i].append((j, score, angle))
    return out


def scan(probability, contacts, axis, step):
    peak = probability.T.copy() if axis else probability
    before = [c for c in contacts if c.slope(axis)[0] > 0.56]
    after = [c for c in contacts if c.slope(axis)[0] < -0.56]
    if not before or not after:
        return []
    if len(before) * len(after) > 500:
        return []
    outer = cv2.dilate(peak, np.ones((7, 5), np.uint8))
    inward = cv2.dilate(peak, np.ones((3, 1), np.uint8))
    sample = cv2.dilate(peak, np.ones((1, 3), np.uint8))
    columns = list(range(2, peak.shape[1], step))
    grid = [[(x, y) for y in section(sample, x)] for x in columns]
    transitions = [arcs(inward, outer, p, q) for p, q in zip(grid, grid[1:])]
    finish = defaultdict(list)
    for c in after:
        x, y = c.along(axis)
        start = next(
            (
                j
                for j in range(len(columns) - 1, -1, -1)
                if columns[j] <= x - step * 0.52
            ),
            None,
        )
        if start is None:
            continue
        dx, dy = c.slope(axis)
        endmap = arcs(inward, outer, grid[start], [(x, y)])
        finish[start].append((c, atan2(-dy, -dx), endmap))
    output = []
    for source in before:
        x, y = source.along(axis)
        start = next((j for j, u in enumerate(columns) if u >= x + step * 0.52), None)
        if start is None:
            continue
        dx, dy = source.slope(axis)
        angle = atan2(dy, dx)
        seed = arcs(inward, outer, [(x, y)], grid[start]).get(0, [])
        active = defaultdict(list)
        for j, cost, d in seed:
            loss = turn(angle, d)
            if loss > 0.60:
                continue
            active[j].append((cost + 0.45 * loss, d, ((x, y), grid[start][j]), loss))
        for pos in range(start, len(grid)):
            if not active:
                break
            for target, theta, endmap in finish.get(pos, ()):
                if source.label == target.label:
                    continue
                u, v = target.along(axis)
                if u - x < 130 or abs(v - y) > 1.17 * (u - x):
                    continue
                best = 999
                result = None
                for i, states in active.items():
                    for _, cost, d in endmap.get(i, ()):
                        end_loss = turn(d, theta)
                        if end_loss > 0.66:
                            continue
                        for val, heading, path, worst in states:
                            t = turn(heading, d)
                            score = val + cost + t + 0.45 * end_loss
                            if score >= best:
                                continue
                            result = (
                                score,
                                source,
                                target,
                                path + ((u, v),),
                                max(t, worst, end_loss),
                            )
                            best = score
                if result:
                    output.append(result)
            if pos >= len(transitions):
                break
            upcoming = defaultdict(list)
            for i, states in active.items():
                for j, cost, d in transitions[pos].get(i, ()):
                    low = 999
                    chosen = None
                    for val, heading, path, worst in states:
                        t = turn(heading, d)
                        if t > 1.2 or val + t >= low:
                            continue
                        low = val + t
                        chosen = (
                            low + cost,
                            d,
                            path + (grid[pos + 1][j],),
                            max(t, worst),
                        )
                    if chosen and chosen[0] < 4.5:
                        upcoming[j].append(chosen)
            active = upcoming
    return output


def proposals(contacts, field, step=17):
    output = []
    for axis in (False, True):
        picks = scan(field, contacts, axis, step)
        for score, a, b, path, worst in picks:
            points = [tuple(map(round, z[::-1] if axis else z)) for z in path]
            output.append((score, a, b, points, worst))
    return sorted(output, key=lambda r: r[0])


def agreement(tips, field, lines, watch):
    """Vary the distance between measurements and require a stable owner."""
    votes = defaultdict(lambda: defaultdict(list))
    for step in (21, 25, 28, 33, 39, 43, 48):
        best = {}
        for score, u, v, points, worst in proposals(tips, field, step):
            if score > 0.9 or worst > 0.34 or len(points) < 7:
                continue
            if lines[u.label]["role"] == lines[v.label]["role"]:
                continue
            if lines[u.label]["role"] == "dest":
                u, v = v, u
                points = points[::-1]
            if u.label not in watch:
                continue
            cost = score + 0.52 * worst
            if u.label in best and best[u.label][0] <= cost:
                continue
            best[u.label] = (cost, u, v, points, step)
        for a, h in best.items():
            votes[a][h[2].label].append(h)
    for a, choices in votes.items():
        for b, picks in choices.items():
            if len(picks) < 5:
                continue
            loss = float(np.median([p[0] for p in picks]))
            if loss > 0.37:
                continue
            yield a, b, sorted(picks, key=lambda p: p[0]), loss


def recover(rows, lines, resources, profiles, separate, shapes):
    """A last pass for an unclaimed, apparently continuous, curved arrow.

    No rescue is possible if a physical gap or an open end was measured.
    Multiple scans of the same stroke are stability tests, never new
    votes for the same edge. Preserve every earlier confident association.
    """
    from . import decision, patterns

    watch = {
        r["a"]: r
        for r in rows
        if r["b"] is None
        and r.get("rejection") in (None, "no landing surface", "unstable endpoint")
        and r["reason"] != "conflict"
    }
    if not watch or np.count_nonzero(separate[4] > 160) < 12:
        return
    rgb = profiles.rgb
    obj = resources["standard"]["objs"]
    shapes.update(
        patterns.traces(
            resources["standard"],
            rgb,
            profiles.layers,
            separate,
            ["solid24", "solid155", "pulse155"],
        )
    )
    all_ = dict(resources, **shapes)
    keys = (
        "solid24",
        "pulse24",
        "solid155",
        "pulse155",
        "standard",
        "smaller",
        "larger",
        "sensitive",
    )
    tips = contacts(all_, [k for k in keys if k in all_], lines, obj)
    if not any(t.label in watch for t in tips):
        return
    field = stroke_map(rgb, profiles.layers, separate, "plain")
    k = np.ones((5, 5), np.uint8)
    ridge = cv2.dilate(profiles.ridge, k)
    support = cv2.dilate(field, k)
    paths = []
    nominated = {}
    for a, b, picks, loss in agreement(tips, field, lines, watch):
        approved = []
        for score, left, right, pts, step in picks:
            if right.tip["tip"] < 180 or max(left.cost, right.cost) > 25:
                continue
            x, y = patterns.samples(pts)
            r = ridge[y, x]
            present = r > max(15, 0.4 * np.percentile(r, 78))
            gaps = np.diff(np.r_[0, np.flatnonzero(present), len(r)])
            if (
                np.mean(present) < 0.985
                or gaps.max() > 6
                or np.mean(support[y, x] > 135) < 0.94
            ):
                continue
            approved.append((step, pts, left, right, float(np.mean(present))))
        if len(approved) < 4:
            continue
        step, pts, left, right, fraction = approved[0]
        path = dict(
            length=round(sum(dist(p, q) for p, q in zip(pts, pts[1:])), 1),
            edges=[pts],
            dots=[],
            ends=[dict(left.tip), dict(right.tip)],
            blocked=False,
            verified=True,
            profile=dict(
                coverage=round(fraction, 3),
                loss=round(loss, 3),
                steps=[v[0] for v in approved],
            ),
        )
        nominated[a] = (b, len(paths))
        paths.append(path)
    if not paths:
        return
    independent_exits(
        paths, nominated, tips, lines, field, ridge, support, rows, resources
    )
    curves = {"curve": dict(paths=anchors.projections(paths, obj), objs=obj)}
    for row in decision.decide(curves, lines):
        if row["b"] is None:
            continue
        a = row["a"]
        if (row["b"], row["alternatives"][0]["choice"]["index"]) != nominated.get(a):
            continue
        watch[a].pop("rejection", None)
        watch[a].update(row)
    resources.update(curves)


def _joint_choices(tips, field, lines, sources, ridge, support, occupied):
    """Measure competing pairings of two trajectories that share a tip.

    A shallow crossing can look locally smoother if both passes follow
    the same continuation. Compare complete walks at each sampling scale.
    Only separate, supported arrowheads count as exits. Minimize the
    length of ink that would have to serve both arrows.
    """
    from .patterns import samples

    options = defaultdict(list)
    for step in (21, 25, 28, 33, 36, 39, 43, 48):
        possible = defaultdict(dict)
        for score, u, v, pts, worst in proposals(tips, field, step):
            if lines[u.label]["role"] == lines[v.label]["role"]:
                continue
            if lines[u.label]["role"] == "dest":
                u, v = v, u
                pts = pts[::-1]
            if u.label not in sources or score > 0.94 or worst > 0.45 or len(pts) < 7:
                continue
            cost = score + 0.52 * worst
            if v.tip["tip"] < 180 or max(u.cost, v.cost) > 25:
                continue
            if any(dist(v.tip["xy"], p) < 11 for p in occupied):
                continue
            x, y = samples(pts)
            r = ridge[y, x]
            land = r > max(15, 0.4 * np.percentile(r, 78))
            gaps = np.diff(np.r_[0, np.flatnonzero(land), len(r)])
            if (
                land.mean() < 0.985
                or gaps.max() > 6
                or np.mean(support[y, x] > 135) < 0.94
            ):
                continue
            old = possible[u.label].get(v.uid)
            if not old or old[0] > cost:
                possible[u.label][v.uid] = (cost, u, v, pts, x, y, float(land.mean()))
        first, second = [list(possible[a].values()) for a in sources]
        if len(first) * len(second) > 100:
            return
        for f in first:
            mask = np.zeros_like(field)
            mask[f[5], f[4]] = 1
            space = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            for s in second:
                if dist(f[2].tip["xy"], s[2].tip["xy"]) < 13:
                    continue
                shared = int(space[s[5], s[4]].sum())
                if shared > 0.22 * min(len(f[4]), len(s[4])):
                    continue
                price = f[0] + s[0] + 0.0025 * shared
                options[f[2].uid, s[2].uid].append((price, step, shared, f, s))
    board = []
    for obs in options.values():
        if len(obs) < 4:
            continue
        obs.sort(key=lambda z: z[0])
        # A decision must survive changing the sampling interval.
        q = (obs[0][0] + obs[1][0]) / 2
        board.append((q, obs))
    if not board:
        return
    board.sort(key=lambda z: z[0])
    q, obs = board[0]
    if q > 1.06 or len(board) > 1 and board[1][0] < q + 0.043:
        return
    return obs[0], round(float(q), 3), [v[1] for v in obs]


def independent_exits(
    paths, nominated, tips, lines, field, ridge, support, rows, resources
):
    from itertools import combinations

    from .conflicts import evidence

    occupants = []
    for row in rows:
        if row["b"] is not None:
            _, _, ends = evidence(row, resources)
            occupants.append(ends[1]["xy"])

    def point(k):
        path = paths[nominated[k][1]]
        return path["ends"][1]["xy"]

    if len(nominated) > 24:
        return
    for a, b in combinations(sorted(nominated), 2):
        if dist(point(a), point(b)) > 10:
            continue
        occupied = occupants + [point(j) for j in nominated if j not in (a, b)]
        change = _joint_choices(tips, field, lines, (a, b), ridge, support, occupied)
        if not change:
            continue
        (_, step, shared, first, second), loss, steps = change
        for j, (cost, left, right, pts, _, _, fraction) in zip((a, b), (first, second)):
            _, idx = nominated[j]
            paths[idx].update(
                length=round(sum(dist(p, q) for p, q in zip(pts, pts[1:])), 1),
                edges=[pts],
                ends=[dict(left.tip), dict(right.tip)],
                profile=dict(
                    coverage=round(fraction, 3),
                    loss=round(float(cost), 3),
                    steps=steps,
                    joint=loss,
                    overlap=shared,
                    interval=step,
                ),
            )
            nominated[j] = (right.label, idx)
