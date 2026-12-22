"""Build a page-local model from visible marks, strokes and label readings.

The work list contains *unread sites*, not unassigned names. Only a local
observation can identify a site. An empty slot cannot acquire the last name
by elimination. Positions and convention estimates expire with this page.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from math import dist

import cv2
import numpy as np

from . import clearance, filaments, markers, reader, spelling
from .inventory import token
from .labels import box_dist, center, dimension


@dataclass
class Diagram:
    sites: dict
    edges: list
    banks: tuple = ()
    axis: int = 0

    def locations(self):
        return {k: tuple(m[:2]) for k, m in self.sites.items()}

    def orientation(self, i):
        x, y, r = self.sites[i]
        if self.banks:
            return self.axis, -1 if i in self.banks[0] else 1
        # Look for a bank with captions on the side away from other nodes.
        choices = []
        for axis in (0, 1):
            normal = 1 - axis
            same = [
                j
                for j, p in self.sites.items()
                if j != i and abs(p[axis] - self.sites[i][axis]) < r * 0.7
            ]
            if not same:
                continue
            side = [
                self.sites[j][axis] - self.sites[i][axis]
                for j in self.sites
                if j != i and j not in same
            ]
            if not side:
                continue
            sign = 1 if max(side) < 0 else -1 if min(side) > 0 else 0
            if not sign:
                continue
            near = min(abs(self.sites[j][normal] - self.sites[i][normal]) for j in same)
            choices.append((len(same), -near, axis, sign))
        return max(choices)[-2:] if choices else None


@dataclass
class Page:
    """Share observations between checks of the same rendered page."""

    rgb: np.ndarray

    @cached_property
    def disks(self):
        return markers.disks(self.rgb)

    @cached_property
    def segments(self):
        return filaments.segments(self.rgb)


def diagrams(rgb, network, page=None):
    page = page or Page(rgb)
    marks = page.disks
    if not 4 <= len(marks) <= 190:
        return
    if not network and not any(clearance.proposals(marks)):
        return
    segments = page.segments
    if not len(segments):
        return
    if network:
        edges = filaments.joined(rgb, segments, marks)
        ids = sorted({i for a, b, _ in edges for i in (a, b)})
        if len(edges) >= 3 and 4 <= len(ids) <= 38:
            yield Diagram({i: marks[i] for i in ids}, edges)
    for g, h, ax, samples, edges in clearance.inspect(rgb, marks, segments):
        if len(edges) >= 3 and len(g + h) <= 40:
            yield Diagram({i: marks[i] for i in g + h}, edges, (g, h), ax)


def associate(diagram, lines, words):
    """Independent ownership with a margin over the next eligible marker."""
    options = {}
    for line in lines:
        key = token(line["text"])
        if key not in words:
            continue
        b = line["box"]
        w, h = dimension(b)
        p = center(b)
        choices = []
        for i, mark in diagram.sites.items():
            x, y, r = mark
            if (
                h > max(6 * r, 42)
                or w > max(35 * r, 144)
                or box_dist(b, (x, y)) > 4.3 * r + 3
            ):
                continue
            if dist(p, (x, y)) > max(w * 0.61, 5.5 * r + 6) and abs(y - p[1]) > 2 * r:
                continue
            if diagram.banks:
                ax, sign = diagram.orientation(i)
                if (
                    sign * (p[ax] - mark[ax]) < 0.45 * r
                    or abs(p[1 - ax] - mark[1 - ax]) > 1.85 * r
                ):
                    continue
            value = box_dist(b, (x, y)) + 0.46 * dist(p, (x, y))
            choices.append((value / r, i))
        choices.sort()
        if not choices:
            continue
        if len(choices) > 1 and choices[1][0] - choices[0][0] < 1.5:
            continue
        score, i = choices[0]
        options.setdefault(i, []).append((score, line))
    return {
        i: min(items, key=lambda q: q[0])[1]
        for i, items in options.items()
        if len({token(ln["text"]) for _, ln in items}) == 1
    }


def region(diagram, i, placed, size):
    """Locate the neighboring caption, including cases missed in the overview."""
    mark = diagram.sites[i]
    x, y, r = mark
    h, w = size
    embedded = sum(
        dist(center(line["box"]), diagram.sites[k][:2]) < diagram.sites[k][2] * 0.66
        for k, line in placed.items()
    )
    if not diagram.banks and embedded >= max(2, len(placed) * 0.7):
        return [
            round(x - r * 0.74),
            round(y - r * 0.74),
            round(x + r * 0.74),
            round(y + r * 0.74),
        ]
    d = diagram.orientation(i)
    if d is None:
        return
    axis, sign = d
    normal = 1 - axis
    peers = [
        pt
        for k, pt in diagram.sites.items()
        if k != i and abs(mark[axis] - pt[axis]) < r * 0.7
    ]
    limits = [-1.0, -1.0, -1.0, -1.0]
    a = mark[axis] + sign * (r * 1.35)
    b = mark[axis] + sign * r * (36 if axis == 0 else 6.4)
    limits[axis], limits[axis + 2] = sorted([a, b])
    span = min([abs(pt[normal] - mark[normal]) for pt in peers] + [29 * r])
    half = min(span * (0.50 if axis == 0 else 0.76), r * (2.55 if axis == 0 else 18))
    limits[normal], limits[normal + 2] = mark[normal] - half, mark[normal] + half
    return [
        max(0, min(round(b), left_edge)) for b, left_edge in zip(limits, [w, h, w, h])
    ]


def tighten(rgb, box, origin=None, axis=None):
    if box is None:
        return
    x, y, u, v = box
    if u - x < 6 or v - y < 6:
        return
    crop = rgb[y:v, x:u].astype(np.int16)
    bg = np.median(crop.reshape(-1, 3), axis=0)
    contrast = np.abs(crop - bg).max(axis=2)
    pix = contrast > max(30, np.percentile(contrast, 98) * 0.31)
    if origin is not None:
        # A border can lie inside the search window, and a long caption
        # can extend beyond the midpoint between neighboring markers.
        col = np.flatnonzero(np.any(pix, axis=0))
        gap = max(4, origin[2] * (1.1 if axis == 1 else 2.1))
        groups = np.split(col, np.flatnonzero(np.diff(col) > gap) + 1)
        if len(groups) > 1:
            pivot = origin[0] - x

            def cost(cols):
                d = min(abs(cols[0] - pivot), abs(cols[-1] - pivot))
                return d if axis == 0 else abs((cols[0] + cols[-1]) / 2 - pivot)

            candidates = [g for g in groups if len(g) >= 3]
            if not candidates:
                return
            chosen = min(candidates, key=cost)
            pix[:, : chosen[0]] = False
            pix[:, chosen[-1] + 1 :] = False
    if pix.sum() < 10:
        return
    rows, cols = np.nonzero(pix)
    if np.ptp(rows) < 4 or np.ptp(cols) < 2:
        return
    return [
        int(x + cols.min()),
        int(y + rows.min()),
        int(x + cols.max() + 1),
        int(y + rows.max() + 1),
    ]


def local(rgb, box, pad):
    x, y, u, v = box
    crop = rgb[y:v, x:u]
    h = round((v - y) * pad) + 1
    surrounding = rgb[max(0, y - h) : v + h, max(0, x - h) : u + h]
    bg = np.median(surrounding.reshape(-1, 3), axis=0).astype(int).tolist()
    return cv2.copyMakeBorder(crop, h, h, h, h, cv2.BORDER_CONSTANT, value=bg)


def glyph_readings(rgb, boxes):
    crops = [
        spelling.letterbox(cv2.cvtColor(local(rgb, b, pad), cv2.COLOR_RGB2GRAY))
        for b in boxes
        for pad in (0.16, 0.24, 0.40, 0.68)
    ]
    guesses = []
    for pos in range(0, len(crops), 16):
        guesses.extend(spelling.glyphs(crops[pos : pos + 16]))
    return [guesses[pos : pos + 4] for pos in range(0, len(guesses), 4)]


def choice(guesses, words):
    # These variants are correlated. A crop cannot introduce a new name
    # without corroboration from a separate reading of the slide.
    candidates = {token(w) for w, _ in guesses}.intersection(words)
    if len(candidates) == 1:
        key = next(iter(candidates))
        votes = [min(q) for w, q in guesses if q and token(w) == key]
        if len(votes) >= 2 and max(votes) > 0.73 and sum(votes) >= 1.28:
            return key


def place(session, rgb, diagram, lines, words):
    placed = associate(diagram, lines, words)
    boxes = {}
    for i in diagram.sites:
        if i not in placed:
            d = diagram.orientation(i)
            b = tighten(
                rgb,
                region(diagram, i, placed, rgb.shape[:2]),
                diagram.sites[i],
                d[0] if d else None,
            )
            if b:
                boxes[i] = b
    if len(boxes) > 15 or len(placed) + len(boxes) < max(3, 0.80 * len(diagram.sites)):
        return placed, {}
    checks = glyph_readings(rgb, boxes.values()) if boxes else []
    roles = {k: token(v["text"]) for k, v in placed.items()}

    def accept(i, key, how):
        if key in words and key not in roles.values():
            roles[i] = key
            placed[i] = dict(kind="visual", box=boxes[i], text=words[key], read=how)
            return True
        return False

    pending = []
    for i, guesses in zip(boxes, checks):
        if not accept(i, choice(guesses, words), "zoom"):
            pending.append(i)
    if pending and len(session.calls) < 31:
        crops = [local(rgb, boxes[i], 0.32) for i in pending]
        answers = reader.transcribe(session, crops)
        for i, name in zip(pending, answers):
            accept(i, token(name), "transcribe")
    return placed, dict(zoom=len(boxes), requested=len(pending))


def witness(i, j, obs):
    ends = obs["ends"]
    return dict(
        a=i,
        b=j,
        ends=ends,
        path=[ends],
        stage="landmarks",
        support=["local pixels"],
        joints=[],
        reason="matched",
        native=False,
        surfaces=[None, None],
        sockets=[None, None],
        measurement=obs,
    )


def finish(diagram, placed, words, groups, work, network):
    if len(placed) != len(diagram.sites):
        return
    names = {k: token(v["text"]) for k, v in placed.items()}
    if len(set(names.values())) != len(names):
        return
    if network:
        order = list(diagram.sites)
        source = set(order)
    else:
        if not diagram.banks or not groups[0] or not groups[1]:
            return
        g, h = diagram.banks
        want = {token(w) for w in groups[0]}
        dest = {token(w) for w in groups[1]}
        if want & dest:
            return
        if want == {names[i] for i in h}:
            g, h = h, g
        if want != {names[i] for i in g} or dest != {names[i] for i in h}:
            return
        order = list(g + h)
        source = set(g)
    lines = [
        dict(
            placed[i],
            marker=list(diagram.sites[i]),
            role="node" if network else "item" if i in source else "dest",
        )
        for i in order
    ]
    rows = []
    for i, j, obs in diagram.edges:
        if i not in source:
            i, j = j, i
            obs = dict(obs, ends=obs["ends"][::-1])
        rows.append(witness(order.index(i), order.index(j), obs))
    if not network:
        by_item = Counter(r["a"] for r in rows)
        if any(by_item[i] != 1 for i in range(len(source))):
            return
    rows.sort(key=lambda r: (r["a"], r["b"]))
    pairs = [(lines[r["a"]]["text"], lines[r["b"]]["text"]) for r in rows]
    extra = [w for k, w in words.items() if k not in set(names.values())]
    return dict(
        lines=lines,
        rows=rows,
        pairs=pairs,
        unplaced=extra,
        evidence="image",
        state="network" if network else "matched",
        inspection=dict(
            landmarks=len(order),
            tested=len(rows),
            convention="offset" if diagram.banks else "rim",
            **work,
        ),
    )


def pinpoint(rgb, diagram, placed, regions, words):
    """Revisit only actual text regions near the unlabelled markers.
    A weight on the line is a competing piece of print, not a location.
    """
    from . import second_read

    existing = {token(t["text"]) for t in placed.values()}
    lookup = {}
    for key, label in words.items():
        simple = second_read.cleaned(label)
        if len(simple) >= 4 and simple.isalpha() and label.isascii():
            lookup[simple] = key if simple not in lookup else None
    if not lookup:
        return
    trials = 0
    extra = []
    for line in regions:
        b = line["box"]
        w, h = dimension(b)
        if not 7 <= h <= 92 or w < 1.15 * h or w > 23 * h:
            continue
        if not any(
            box_dist(b, (x, y)) < 4.1 * r and i not in placed
            for i, (x, y, r) in diagram.sites.items()
        ):
            continue
        trials += 1
        if trials > 12:
            break
        votes = Counter(v for v, c in second_read.read(rgb, b))
        if not votes:
            continue
        read, count = votes.most_common(1)[0]
        key = lookup.get(read)
        if not key or key in existing or count < 3 or 2 * count <= sum(votes.values()):
            continue
        extra.append(
            dict(text=words[key], box=b, kind="visual", read="local OCR beside marker")
        )
    for i, line in associate(diagram, extra, words).items():
        placed.setdefault(i, line)


def compact(rgb, lines, words, regions, page=None):
    """Separate repeated dot sizes before testing the lines.

    A round letter in the name can look like a smaller dot on top of a
    wire. Retain other visible markers as obstructions unless they lie
    inside confirmed captions. Require unique ownership of every dot.
    """
    if not 4 <= len(words) <= 38 or len(lines) < max(2, 0.40 * len(words)):
        return
    page = page or Page(rgb)
    all_marks = page.disks
    proposals = []
    for marks in (all_marks, markers.centers(rgb)):
        for group in markers.families(marks):
            if len(group) != len(words):
                continue
            plan = Diagram(dict(enumerate(group)), [])
            placed = associate(plan, lines, words)
            if len(placed) < max(2, len(group) * 0.64):
                continue
            if len(placed) < len(group):
                pinpoint(rgb, plan, placed, regions, words)
            if len(placed) != len(group):
                continue
            segments = page.segments
            if not len(segments):
                return
            others = [
                p
                for p in marks
                if p not in group
                and not any(box_dist(v["box"], p[:2]) <= 1 for v in placed.values())
            ]
            plan.edges = [
                (a, b, obs)
                for a, b, obs in filaments.joined(rgb, segments, group)
                if not filaments.blocked(*obs["ends"], others)
            ]
            if len({k for a, b, obs in plan.edges for k in (a, b)}) != len(group):
                continue
            if len(plan.edges) < len(group) - 1:
                continue
            result = finish(plan, placed, words, [list(words.values())], {}, True)
            if result:
                proposals.append(result)
    if not proposals:
        return
    best = max(proposals, key=lambda r: len(r["rows"]))

    def pairs(r):
        return {tuple(sorted(p)) for p in r["pairs"]}

    if any(not pairs(result) <= pairs(best) for result in proposals):
        return
    return best


def resolve(session, rgb, lines, observations, network=False, regions=()):
    """Plan a second look only where independent geometry can ground the result."""
    groups = [observations] if network else observations
    words = {token(w): w for g in groups for w in g if token(w) not in ("", "?", "-")}
    if len(words) < 4:
        return
    page = Page(rgb)
    if network:
        marked = compact(rgb, lines, words, regions, page)
        if marked:
            return marked
    plans = [
        d
        for d in diagrams(rgb, network, page)
        if len(d.sites) <= len(words) and len(d.sites) >= 0.78 * len(words)
    ]
    # Two disjoint, compatible diagrams on one page require scoping.
    if len(plans) != 1:
        return
    diagram = plans[0]
    placed, work = place(session, rgb, diagram, lines, words)
    return finish(diagram, placed, words, groups, work, network)
