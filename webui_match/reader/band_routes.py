"""Check turns next to a shared color band in the original pixels.

A picture mask sometimes grows to the first horizontal stroke. Along a
masked elbow the endpoints of the horizontal and vertical runs can still
be measured separately, including across unmarked intersections. The
existing endpoint and enlarged-edge checks must also agree.
"""

from math import dist

import cv2
import numpy as np

from . import caption_strips, geometry, proof, section, terminal_surfaces
from .labels import center, contains, dimension


def groups(lines):
    """Keep a row together when every inventory vote agrees with its layout."""
    fields = {tuple(r["strip"]) for r in lines if r.get("approaches")}
    if len(fields) > 1 or len(lines) < 8:
        return lines
    if fields:
        field = fields.pop()
        band = [r for r in lines if contains(field, center(r["box"]))]
        rest = [r for r in lines if not contains(field, center(r["box"]))]
        if len(band) != len(rest) or sum(bool(r.get("approaches")) for r in band) < 3:
            return lines
    else:
        # A wide backdrop may have no common rim. A distinct baseline
        # surrounded by the other group can still establish membership.
        band = [r for r in lines if r.get("gradient")]
        rest = [r for r in lines if not r.get("gradient")]
        if min(len(band), len(rest)) < 4:
            return lines
        y = [center(r["box"])[1] for r in band]
        height = min(dimension(r["box"])[1] for r in band)
        offsets = [center(r["box"])[1] - np.mean(y) for r in rest]
        if (
            max(y) - min(y) > height * 0.5
            or not min(offsets) < 0 < max(offsets)
            or min(map(abs, offsets)) < 4 * height
        ):
            return lines

    def voters(group):
        if any(not r.get("votes") for r in group):
            return set()
        return {g for r in group for _, g in r["votes"]}

    inside, outside = voters(band), voters(rest)
    if len(inside) != 1 or len(outside) != 1 or inside == outside:
        return lines
    # Leave direction to the usual independent review. Only correct an
    # isolated role reversal, never select a route from the group order.
    role = rest[0]["role"]
    other = {"item": "dest", "dest": "item"}.get(role)
    if not other or any(r["role"] != role for r in rest):
        return lines
    dissent = [r for r in band if r["role"] != other]
    if len(dissent) != 1 or dissent[0]["role"] != role:
        return lines
    return [dict(r, role=other) if r is dissent[0] else r for r in lines]


def _consistent(p, y, x, w):
    """The space between parallel strokes can look like an inverted third line."""
    if not 9 <= y < len(p) - 9:
        return True
    center = p[y, x : x + w].astype(np.int16)

    def contrast(radius):
        a = p[y - radius, x : x + w] - center
        b = p[y + radius, x : x + w] - center
        return np.hstack((np.minimum(a, b), np.minimum(-a, -b)))

    # Require the same channel and polarity at a second distance.
    # Thin strokes survive the close check, thicker ones the outer check.
    stable = np.minimum(contrast(4), np.maximum(contrast(2), contrast(9)))
    return (stable.max(axis=1) >= 5).mean() >= 0.25


def _runs(rgb, fields, vertical):
    """Measure narrow two-sided ridges parallel to a page axis."""
    p = rgb.transpose(1, 0, 2).copy() if vertical else rgb
    strength = np.zeros(p.shape[:2], np.uint8)
    for k in range(3):
        c = cv2.extractChannel(p, k)
        a, b = np.roll(c, 4, 0), np.roll(c, -4, 0)
        narrow = cv2.max(cv2.subtract(cv2.min(a, b), c), cv2.subtract(c, cv2.max(a, b)))
        cv2.max(strength, narrow, strength)
    strength[:4] = strength[-4:] = 0
    for x, t, u, b in fields:
        (strength.T if vertical else strength)[max(0, t - 1) : b + 1, x:u] = 0
    # Bridge a narrow crossing for proposals only. Recheck all three
    # arms and both corners on the unmodified image before accepting.
    binary = np.uint8(strength >= 10)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, 21), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    if len(stats) > 240:
        return
    for x, y, w, h, n in stats[1:].tolist():
        if not (
            w >= 21 and h <= 7 and 0.52 * w * h < n and 0 < x < x + w < binary.shape[1]
        ):
            continue
        roi = strength[y : y + h, x : x + w]
        best = int(roi.mean(1).argmax())
        if np.mean(roi[best] >= 9) < 0.89 or not _consistent(p, y + best, x, w):
            continue
        yield y + best, x, x + w - 1


def _corners(horizontal, vertical, tolerance=4):
    """Turn only at two ends, never from the middle of a through-line."""

    def hits(x, y):
        return [
            (u, i)
            for u, t, b in vertical
            if abs(u - x) <= 4
            for i, j in ((t, b), (b, t))
            if abs(j - y) <= tolerance
        ]

    for y, x, z in horizontal:
        if z - x < 55:
            continue
        left, right = hits(x, y), hits(z, y)
        if len(left) != 1 or len(right) != 1:
            continue
        (a, c), (b, d) = left[0], right[0]
        if (c - y) * (d - y) >= 0 or min(abs(c - y), abs(d - y)) < 21:
            continue
        yield [(a, c), (a, y), (b, y), (b, d)]


def _supported(points, edges, joints):
    for p, q in zip(points, points[1:]):
        x, y = np.linspace(p, q, round(dist(p, q)) + 1, dtype=int).T
        if (joints[y, x] >= 110).any():
            return False
        on = edges[y, x] >= 32
        if (
            on.mean() < 0.91
            or np.diff(np.r_[-1, np.flatnonzero(on), len(on)]).max() > 5
        ):
            return False
    return True


def proposals(rgb, lines, edges, joints):
    fields = {tuple(row["strip"]) for row in lines if row.get("approaches")}
    icons, columns = [], []
    if any(row.get("role") == "item" for row in lines):
        icons = list(terminal_surfaces.pictures(rgb, lines))
        columns = list(terminal_surfaces.columns(rgb, lines))
    if not (fields or icons or columns):
        return
    fields.update(tuple(field) for _, field, _, _ in columns)
    vertical = list(_runs(rgb, fields, True))
    horizontal = list(_runs(rgb, fields, False))
    if max(len(vertical), len(horizontal)) > 120:
        return
    near = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    options = list(_corners(horizontal, vertical, 6 if icons else 4))
    if columns:
        options.extend([p[::-1] for p in arm] for arm in _corners(vertical, horizontal))
    for points in options:
        ends = [
            dict(xy=p, axis=geometry.unit(p, q), tip=0)
            for p, q in ((points[0], points[1]), (points[-1], points[-2]))
        ]
        sites = [
            any(caption_strips.contact(tip, r, lines) for r in lines) for tip in ends
        ]
        for tip in ends:
            terminal_surfaces.attach(tip, icons, columns)
        if sum(sites) != 1 and not any(tip.get("terminal_surface") for tip in ends):
            continue
        if not _supported(points, near, joints):
            continue
        yield dict(
            ends=ends,
            edges=[points],
            length=sum(map(dist, points, points[1:])),
            dots=[],
            blocked=False,
            band_elbow=True,
        )


def skewed(row):
    """A proposed middle segment slopes slightly between parallel runs."""
    if (
        row.get("stage") != "bend"
        or row.get("support") != ["bend"]
        or row.get("joints")
        or row.get("native")
        or len(row.get("path", ())) != 1
    ):
        return False
    points = row["path"][0]
    return len(points) >= 6 and any(
        5 <= min(abs(x - u), abs(y - v)) <= 16 and max(abs(x - u), abs(y - v)) >= 95
        for (x, y), (u, v) in zip(points, points[1:])
    )


def refines(old, full):
    """Require a measured improvement at a shared start and bend.

    A new terminal inside a confirmed icon can trim an interior part of
    the old trace. To change destinations, require an unsupported turn
    off a continuous straight segment at two closely spaced parallel lines.
    """
    if old.get("stage") != "bend" or old.get("joints") or old.get("native"):
        return False
    points = full["path"][0]
    if len(points) != 4 or old["a"] != full["a"]:
        return False
    before = proof.route(old)
    if len(before) < 4:
        return False
    if old["b"] == full["b"]:
        box = full["surfaces"][0]
        return (
            box is not None
            and contains(box, before[0])
            and 7 <= dist(before[0], points[0]) <= 42
            and len(before) == 4
            and max(map(dist, points[1:], before[1:])) <= 6
        )
    if not skewed(old) or len(before) < 6 or max(map(dist, before[:3], points[:3])) > 6:
        return False
    # The third segment should have continued to the edge. The old
    # alternative instead veered across to another line before turning.
    p, q = np.asarray(points[2:4])
    step = (q - p) / dist(p, q)
    normal = np.array([-step[1], step[0]])
    old_middle = np.asarray(before[3]) - p
    return (
        90 <= old_middle @ step <= dist(p, q) - 60
        and 5 <= abs(old_middle @ normal) <= 16
        and abs((before[4] - p) @ normal) >= 60
    )


def short_of_band(row, lines, field=None):
    """A mask-derived path may stop at an apparent object behind the elbow."""
    if row.get("stage") not in (
        "sensitive",
        "standard",
        "strong",
        "ridges",
        "smaller",
        "larger",
    ):
        return False
    if row.get("b") is None or row.get("joints") or not row.get("ends"):
        return False
    strip = field or lines[row["b"]].get("strip")
    if not strip:
        return False
    x, y = row["ends"][1]
    return strip[0] < x < strip[2] and (y < strip[1] - 20 or y > strip[3] + 20)


def extends(old, full, lines):
    """A complete continuation must include the originally measured arm."""
    if old["a"] != full["a"]:
        return False
    if old["b"] == full["b"] or lines[full["b"]].get("strip") != lines[old["b"]].get(
        "strip"
    ):
        return False
    points = full["path"][0]
    if (
        len(points) != 4
        or dist(points[0], old["ends"][0]) > 10
        or dist(points[1], old["ends"][1]) > 10
    ):
        return False
    path = proof.route(old)
    return len(path) >= 2 and all(abs(x - points[0][0]) <= 5 for x, y in path)


def _ink(rgb, a, b):
    """A proposed continuation needs a two-sided ridge over its whole length."""
    peak = section.cross_section(rgb, (a, b))
    if peak is None or len(peak) < 12:
        return False
    on = peak >= 6
    return (
        on.mean() >= 0.88 and np.diff(np.r_[-1, np.flatnonzero(on), len(on)]).max() <= 3
    )


def _stop(rgb, xy, step):
    end = [v + 36 * d for v, d in zip(xy, step)]
    h, w = rgb.shape[:2]
    if not (0 <= end[0] < w and 0 <= end[1] < h):
        return False
    peak = section.cross_section(rgb, (xy, end))
    return peak is not None and (peak >= 6).mean() < 0.22


def _continuations(rgb, joints, lines, members, path, rim, turn):
    """Only a straight extension or a physical corner can cross the mask."""
    x, y = path[-1]
    dx, dy = x - path[0][0], y - path[0][1]
    heading = 1 if x > path[-2][0] else -1
    for j in members:
        line = lines[j]
        for u, v in line["approaches"]:
            if v != rim:
                continue
            end = [u, v]
            if turn:
                if (u - x) * heading < 28:
                    continue
                bend = [u, y]
                if not _ink(rgb, [x, y], bend) or not _ink(rgb, bend, end):
                    continue
                # The second arm must end here. Do not turn at a crossing.
                if (
                    geometry.maximum(joints, bend, 9) >= 100
                    or not _stop(rgb, bend, [heading, 0])
                    or not _stop(rgb, bend, [0, 1 if y > v else -1])
                ):
                    continue
                more = [bend, end]
            else:
                if abs(dy) < 80 or abs(u - x - (v - y) * dx / dy) > 3:
                    continue
                more = [end]
            tip = dict(
                xy=end, axis=geometry.unit(end, more[-2] if turn else [x, y]), tip=0
            )
            if caption_strips.contact(tip, line, lines):
                yield j, more


def _outer_names(rgb, lines, field, members):
    """Check for one more caption where the band fades into the margin."""
    middle = np.median([center(lines[j]["box"])[1] for j in members])
    left, top, right, bottom = field
    for j, line in enumerate(lines):
        if line.get("role") != "dest" or line.get("strip"):
            continue
        a, t, u, b = line["box"]
        _, y = center(line["box"])
        h = b - t
        if abs(y - middle) > 0.5 * h or not (a < left < u or a < right < u):
            continue
        wider = [
            max(0, min(a - h, left)),
            top,
            min(rgb.shape[1], max(u + h, right)),
            bottom,
        ]
        edge = [max(0, a - h), top, min(rgb.shape[1], u + h), bottom]
        approaches = caption_strips.aligned(
            wider, line["box"], caption_strips.arrivals(rgb, [edge], minimum=21)
        )
        if 0 < len(approaches) <= 24:
            yield j, dict(line, strip=wider, approaches=sorted(approaches))


def finish(rgb, joints, lines, rows):
    """Stop a shared image mask from claiming a line before its visible end."""
    fields = {tuple(r["strip"]) for r in lines if r.get("approaches")}
    if not fields:
        return
    extra = {}
    for i, row in enumerate(rows):
        b = row.get("b")
        if (
            b is None
            or not (lines[b].get("strip") or lines[b].get("gradient"))
            or any(
                row.get(k)
                for k in (
                    "native",
                    "joints",
                    "bridges",
                    "junction",
                    "unmarked_fork",
                    "gap",
                    "open_trace",
                )
            )
        ):
            continue
        surfaces = row.get("surfaces") or ()
        field = lines[b].get("strip")
        if not field:
            options = [v for v in fields if contains(v, center(lines[b]["box"]))]
            if len(options) != 1:
                continue
            field = list(options[0])
        if (
            len(surfaces) != 2
            or not surfaces[1]
            or dimension(surfaces[1])[0] < 1.8 * dimension(lines[b]["box"])[0]
        ):
            continue
        path = proof.route(row)
        if len(path) < 2 or max(dist(path[j], row["ends"][j]) for j in (0, -1)) > 4:
            continue
        x, y = path[-1]
        rim = field[1] if path[0][1] < field[1] else field[3]
        gap = abs(y - rim)
        if not (
            28 <= gap <= 110
            and field[0] < x < field[2]
            and (y - rim) * (path[0][1] - y) > 0
        ):
            continue
        # Only an approach on this side can support the original endpoint.
        # The same caption may have a separate line on its opposite edge.
        entered = any(v == rim for _, v in lines[b].get("approaches", ()))
        turn = (
            short_of_band(row, lines, field)
            and abs(path[-2][0] - x) > (26 if entered else 9)
            and abs(path[-2][1] - y) <= 3
        )
        if not turn and not (row.get("stage") == "direct" and len(path) == 2):
            continue
        members = [
            j
            for j, r in enumerate(lines)
            if r.get("strip") == field
            and r.get("approaches")
            and r.get("role") == "dest"
        ]
        if not 3 <= len(members) <= 32:
            continue
        candidates = lines
        if turn:
            key = tuple(field)
            if key not in extra:
                extra[key] = dict(_outer_names(rgb, lines, field, members))
            if extra[key]:
                candidates = list(lines)
                for j, r in extra[key].items():
                    candidates[j] = r
                    members.append(j)
        choices = {}
        for j, more in _continuations(
            rgb, joints, candidates, members, path, rim, turn
        ):
            if turn or _ink(rgb, [x, y], more[0]):
                choices[j] = more
            else:
                # An aligned approach beyond a break can disprove a
                # different panel. It cannot establish a new match.
                choices.setdefault(j, None)
        if len(choices) == 1:
            owner, more = next(iter(choices.items()))
            if owner == b:
                continue
            if more is None:
                rows[i] = dict(
                    a=row["a"],
                    b=None,
                    reason="conflict",
                    rejection="Visible gap before the band",
                )
                continue
            route = path + more
            rows[i] = dict(
                a=row["a"],
                b=owner,
                reason="matched",
                stage="band contact",
                support=[*row.get("support", []), "measured continuation"],
                path=[route],
                ends=[path[0], route[-1]],
                joints=[],
                native=False,
                surfaces=[surfaces[0], None],
            )
        elif turn:
            # No reliable corner. A stroke visibly continuing out of the
            # nominated endpoint is a contradiction, not a new assignment.
            step = 1 if x > path[-2][0] else -1
            if _ink(rgb, [x, y], [x + step * 42, y]):
                rows[i] = dict(
                    a=row["a"],
                    b=None,
                    reason="conflict",
                    rejection="Line continues past the proposed panel",
                )
