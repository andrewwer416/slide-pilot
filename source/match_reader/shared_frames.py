"""Check undirected diagram edges and fan-out on repeated named frames.

A connected component with many terminals is a set of possible walks.
Sibling endpoints do not get linked by taking a detour up a shared bar.
"""

from math import dist

import cv2
import numpy as np

from . import enclosures, flow, frame_paths, ridges, sites
from .inventory import token
from .labels import center, dimension


def registration(frames, lines, subjects):
    """A name must be read within one surface. Permit a bare root separately."""
    names = {token(t) for t in subjects}
    if not 3 <= len(names) <= 44 or len(lines) > 52 or len(frames) > 76:
        return
    if len(names) != len(subjects) or len(frames) < len(names) - 1:
        return
    selected = {}
    used = set()
    bare = None
    for line in lines:
        key = token(line["text"])
        if key not in names:
            continue
        if key in used:
            return
        used.add(key)
        point = center(line["box"])
        candidates = [i for i, f in enumerate(frames) if f.has(point)]
        if not candidates:
            if bare is not None:
                return
            bare = line
            continue
        if len(candidates) != 1:
            return
        i = candidates[0]
        if i in selected:
            return
        selected[i] = line
    if used != names or len(selected) < 3:
        return
    objects = [frames[i] for i in selected]
    words = list(selected.values())
    if bare:
        objects.append(enclosures.rectangle(tuple(bare["box"])))
        words.append(bare)
    return objects, words, bool(bare)


def axes(frames, ports, *, tolerance_fraction=0.12):
    """A fan has one stem on one side and multiple aligned far terminals."""
    for axis in (0, 1):
        for sign in (-1, 1):
            amounts = [sign * v[axis] for _, v, _ in ports]
            span = max(amounts) - min(amounts)
            if span < 25:
                continue
            tolerance = max(7, min(25, span * tolerance_fraction))
            origins = [n for n, v in enumerate(amounts) if v - min(amounts) < tolerance]
            group = [n for n, v in enumerate(amounts) if max(amounts) - v < tolerance]
            if len(origins) != 1 or len(group) < max(2, 0.56 * (len(ports) - 1)):
                continue
            j = origins[0]
            index, p, d = ports[j]
            if sign * (p[axis] - center(frames[index].box)[axis]) <= 0:
                continue
            # Do not infer edges across a mere aligned row of unrelated boxes.
            if any(
                sign * (ports[k][1][axis] - center(frames[ports[k][0]].box)[axis]) >= 0
                for k in group
            ):
                continue
            reach = [ports[k][1][1 - axis] for k in group]
            if max(reach) - min(reach) < 42:
                continue
            yield axis, sign, j


def path(m, offset, a, b, axis):
    i, p, d = a
    j, q, e = b
    if max(d, e) > 15 or min(dist(p, q), abs(p[axis] - q[axis])) < 15:
        return
    x, y = offset
    line = flow.walk(m, (p[0] - x, p[1] - y), (q[0] - x, q[1] - y))
    if not line:
        return
    # A walk may turn down a branch, but must never double back up the tree.
    steps = cv2.approxPolyDP(np.asarray(line, np.int32), 3.5, False).reshape(-1, 2)
    if not 2 <= len(steps) <= 6:
        return
    delta = np.abs(np.diff(steps, axis=0))
    for k in np.flatnonzero(
        (delta.max(axis=1) > 10) & (delta.min(axis=1) > 7 + 0.09 * delta.max(axis=1))
    ):
        # The shortest path may cut across the inside of a thick elbow
        # or a circular junction mark. Look for the actual two square legs.
        if delta[k].max() > 20:
            return
        first_pt, r = steps[k], steps[k + 1]
        if not any(
            frame_paths.direct(m, first_pt, t) and frame_paths.direct(m, t, r)
            for t in [(first_pt[0], r[1]), (r[0], first_pt[1])]
        ):
            return
    if np.max(delta.sum(axis=0) - abs(steps[-1] - steps[0])) > 8:
        return
    points = (np.array(line) + offset).tolist()
    return dict(
        a=i,
        b=j,
        path=[points],
        ends=[list(p), list(q)],
        native=False,
        stage="shared branch",
        reason="matched",
        support=["visible tree", "continuous ink"],
        straight=len(steps) == 2,
        flares=[False, False],
        joints=[],
        sockets=[None, None],
    )


def branches(m, offset, frames, ports, *, tolerance_fraction=0.12):
    """Only one parent may explain the complete fan of actual strokes."""
    answers = []
    for axis, sign, root in axes(frames, ports, tolerance_fraction=tolerance_fraction):
        # Verify that the root's stroke really enters a long transverse bar.
        handoff = 1 - axis
        aperture = [1, 1]
        aperture[1 - handoff] = 32
        straight = cv2.morphologyEx(
            m, cv2.MORPH_OPEN, np.ones(aperture, np.uint8), borderValue=0
        )
        if not straight.any():
            continue
        proposals = [
            path(m, offset, ports[root], child, axis)
            for k, child in enumerate(ports)
            if k != root
        ]
        if not all(proposals):
            continue
        answers.append(proposals)
    return answers[0] if len(answers) == 1 else []


def masks(rgb, frames, margin):
    g = np.zeros(rgb.shape[:2], np.uint16)
    for i, f in enumerate(frames, 1):
        cv2.fillConvexPoly(g, f.hull, i)
    extent = cv2.dilate(
        g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1,) * 2)
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hi, lo = rgb.max(axis=2), rgb.min(axis=2)
    for kind, mask in (
        ("color", hi - lo > 63),
        ("tone", (gray < 206) & (hi - lo <= 63)),
    ):
        mask[extent > 0] = 0
        if mask.mean() > 0.18:
            continue
        yield kind, g, mask.astype(np.uint8)


def measure(rgb, frames, margin, fill):
    for tone, g, m in masks(rgb, frames, margin):
        before = m
        if tone == "tone":
            # A note drawn over a shaft can punch a colored hole in the
            # neutral layer. Require dark pixels, plus support on BOTH sides.
            overlay = (rgb.max(axis=2) - rgb.min(axis=2) > 63) & (
                cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 212
            )
            if overlay.any():
                overlays = np.zeros_like(m)
                for kernel in (np.ones((1, 9), np.uint8), np.ones((9, 1), np.uint8)):
                    overlays |= cv2.morphologyEx(
                        m, cv2.MORPH_CLOSE, kernel, borderValue=0
                    )
                m = np.maximum(m, overlays * overlay)
        if fill:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((fill, fill), np.uint8))
        n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 7200:
            continue
        contacts = frame_paths.contacts(frames, g, ids, stats, density=22)
        if len(contacts) > 310:
            continue
        for k, ports in contacts.items():
            if not 2 <= len(ports) <= 14:
                continue
            x, y, w, h, size = stats[k].tolist()
            if w * h > 1200000:
                continue
            local = (ids[y : y + h, x : x + w] == k).astype(np.uint8)
            if len(ports) == 2:
                if fill:
                    continue
                row = frame_paths.route(local, *ports, (x, y), frames)
                links = [row] if row else []
            else:
                links = branches(local, (x, y), frames, ports)
            for row in links:
                row.update(
                    layer=tone,
                    surfaces=[list(frames[i].box) for i in (row["a"], row["b"])],
                )
                if fill or m is not before:
                    route = np.asarray(row["path"][0], np.int32)
                    left_edge, t, w0, h0 = cv2.boundingRect(route)
                    track = np.zeros((h0, w0), np.uint8)
                    cv2.polylines(
                        track, [(route - (left_edge, t)).astype(np.int32)], False, 1, 2
                    )
                    synthetic = (m & (1 - before))[
                        t : t + h0, left_edge : left_edge + w0
                    ]
                    changed = (synthetic > 0) & (track > 0)
                    if changed.any():
                        regions, _ = cv2.findContours(
                            changed.astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        boxes = [
                            (left_edge + a, t + b, u, v)
                            for a, b, u, v in map(cv2.boundingRect, regions)
                        ]
                        row["bridges"] = [
                            dict(
                                box=[a, b, a + u, b + v],
                                reason="small break at junction"
                                if fill
                                else "ink overlap",
                            )
                            for a, b, u, v in boxes
                        ]
            yield ports, links


def assess(rgb, frames, lines, subjects, margin=8, fill=0):
    plan = registration(frames, lines, subjects)
    if not plan:
        return
    frames, words, bare = plan
    rows = []
    ambiguous = 0
    for ports, proposals in measure(rgb, frames, margin, fill):
        if not proposals:
            ambiguous += 1
        rows.extend(proposals)
    if not fill and any(r["stage"] == "shared branch" for r in rows):
        # A hairline may lose one or two raster samples at a tee. Permit
        # only additional branches from exactly the same measured stem.
        sources = {r["a"] for r in rows if r["stage"] == "shared branch"}
        proved = {(r["a"], r["b"]) for r in rows}
        for pts, extra in measure(rgb, frames, margin, 3):
            if not extra or extra[0]["a"] not in sources:
                continue
            cohort = {(r["a"], r["b"]) for r in extra}
            if len(cohort & proved) < 2:
                continue
            rows.extend(
                r for r in extra if (r["a"], r["b"]) not in proved and r.get("bridges")
            )
            proved.update(cohort)
    if not rows or len(rows) > len(words) * 3:
        return
    participating = {i for r in rows for i in (r["a"], r["b"])}
    if bare and not any(
        r["stage"] == "shared branch" and r["a"] == len(frames) - 1 for r in rows
    ):
        return
    if len({r["layer"] for r in rows}) > 1:
        return
    if len(participating) < 0.70 * len(words):
        if not all(any(r["flares"]) for r in rows):
            return
        ambiguous += 1
    sites_ = [dict(v, role="node", surface=list(f.box)) for f, v in zip(frames, words)]
    return sites.finalize(
        sites_,
        rows,
        True,
        subjects,
        dict(convention="registered", tested=len(rows), ambiguous=ambiguous, bare=bare),
        bool(ambiguous),
    )


def outer(gray, frame):
    """Recover the outside box of a diamond inscribed in a rectangle.

    Check each of four long sides separately. Retain an ordinary diamond
    if any side is missing or crossing that margin is ambiguous.
    """
    if frame.shape != "pointed":
        return frame
    x, y, u, v = frame.box
    w, h = dimension(frame.box)
    extra = min(20, round(0.19 * min(w, h)))
    if extra < 6 or x < extra or y < extra:
        return frame
    if u + extra > gray.shape[1] or v + extra > gray.shape[0]:
        return frame
    m = gray[y - extra : v + extra, x - extra : u + extra] < 184
    pad = extra + 4

    def margins(band, start, end):
        borders = np.flatnonzero(band.mean(axis=1) > 0.86)
        left = borders[borders <= extra + 1]
        right = borders[borders >= len(band) - extra - 2]
        if not len(left) or not len(right) or np.ptp(left) > 9 or np.ptp(right) > 9:
            return
        return start - extra + int(left.min()), end + extra - len(band) + int(
            right.max()
        ) + 1

    rows = margins(m[:, pad:-pad], y, v)
    cols = margins(m.T[:, pad:-pad], x, u)
    if not rows or not cols:
        return frame
    return enclosures.rectangle((cols[0], rows[0], cols[1], rows[1]))


def resolve(rgb, frames, lines, subjects, loose=()):
    if len(lines) < 2 or not 2 <= len(subjects) <= 44:
        return
    from . import unlisted

    def check(objects):
        known = set(map(token, subjects))
        printed = [v for v in lines if token(v["text"]) in known]
        reserve = [v for v in lines if token(v["text"]) not in known] + list(loose)
        proposed = unlisted.proposals(objects, printed, reserve, subjects, rgb)
        if proposed:
            labels = list(subjects) + [v["text"] for v in proposed]
            option = assess(rgb, objects, printed + proposed, labels)
            if option:
                touched = {token(s) for p in option["pairs"] for s in p}
                if all(token(v["text"]) in touched for v in proposed):
                    option["inspection"]["additional_labels"] = len(proposed)
                    return option
        if len(known) >= 3:
            return assess(rgb, objects, lines, subjects)

    if any(f.shape == "pointed" for f in frames):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        frames = [outer(gray, f) for f in frames]
    normal = check(frames)
    if normal:
        return normal
    # Colored outlines stay visible around an interior of monochrome cells.
    # Register the headings with the outside card before reading the arrows.
    if len(frames) < len(subjects):
        return
    plans = []
    for _, mask in ridges.inks(rgb):
        sealed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        shapes = list(enclosures.outlines((1 - sealed) * 255, 127))
        if len(shapes) < len(subjects):
            continue
        option = check(shapes)
        if option:
            plans.append(option)
    if len(plans) == 1:
        return plans[0]
