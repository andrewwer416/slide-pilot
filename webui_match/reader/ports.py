"""Recognize a repeated set of visible line sockets at the ends of cables."""

from math import dist

import cv2
import numpy as np

from .labels import box_dist, center


def rings(rgb):
    """Look for printed rings. Test the actual radial edge around the circle."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(g, (3, 3), 0.65)
    p = cv2.HoughCircles(
        smooth,
        cv2.HOUGH_GRADIENT,
        1.12,
        14,
        param1=93,
        param2=24,
        minRadius=6,
        maxRadius=28,
    )
    if p is None or len(p[0]) > 900:
        return []
    candidates = p[0, :, :]
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    cs, sn = np.cos(t), np.sin(t)
    r = candidates[:, 2, None, None] + np.arange(-3, 4)[:, None]
    x = (
        np.rint(candidates[:, 0, None, None] + cs * r)
        .astype(int)
        .clip(0, g.shape[1] - 1)
    )
    y = (
        np.rint(candidates[:, 1, None, None] + sn * r)
        .astype(int)
        .clip(0, g.shape[0] - 1)
    )
    u = dx[y, x]
    v = dy[y, x]
    response = (
        ((np.abs(cs * u + sn * v) - np.abs(sn * u - cs * v) * 1.18) > 68)
        .any(axis=1)
        .mean(axis=1)
    )
    return np.rint(candidates[response > 0.79]).astype(int).tolist()


def contacts(paths, spots):
    if len(spots) < 7:
        return []
    result = []
    for j, p in enumerate(paths):
        if p["blocked"] or len(p["ends"]) != 2 or p["length"] < 160:
            continue
        ids = []
        for e in p["ends"]:
            u, v = e["xy"]
            ax, ay = e["axis"]
            fits = []
            for i, (x, y, r) in enumerate(spots):
                if abs(x - u) > 34 or abs(y - v) > 34:
                    continue
                d = dist((x, y), (u, v))
                if d > min(32, 1.65 * r + 6):
                    continue
                along = (u - x) * ax + (v - y) * ay
                if along < -0.3 * r:
                    continue
                fits.append((d + 0.34 * abs((u - x) * ay - (v - y) * ax), i))
            if not fits:
                break
            ids.append(min(fits)[1])
        if len(set(ids)) == 2:
            result.append((j, ids))
    return result


def attached(ring, lines):
    options = []
    for j, line in enumerate(lines):
        p = ring[:2]
        b = line["box"]
        u, v = center(b)
        x, y = p
        score = box_dist(b, p) + 0.22 * min(abs(x - u), abs(y - v))
        if score < 125:
            options.append((score, j))
    options.sort()
    if not options:
        return
    if len(options) > 1 and options[1][0] - options[0][0] < 26:
        return
    return options[0][1]


def port_links(resources, lines, spots):
    """A bank of sockets needs a repeating motif and at least four full cables."""
    evidence = []
    for k, rsc in resources.items():
        for i, ids in contacts(rsc["paths"], spots):
            a, b = (attached(spots[j], lines) for j in ids)
            if a is None or b is None or lines[a]["role"] == lines[b]["role"]:
                continue
            order = int(lines[a]["role"] == "dest")
            if order:
                a, b = b, a

            def label(j, t):
                return dict(
                    cost=10.0,
                    margin=26.0,
                    label=j,
                    card=None,
                    tip=t,
                    port=spots[ids[t]],
                )

            evidence.append(
                (
                    k,
                    dict(
                        a=a,
                        b=b,
                        index=i,
                        start=label(a, order),
                        end=label(b, 1 - order),
                        multiple=False,
                        fanout=1,
                        ports=True,
                    ),
                )
            )
    if len({(v["a"], v["b"]) for k, v in evidence}) < 4:
        return []
    if len({v["a"] for k, v in evidence}) < 4:
        return []
    return evidence


def wires(profiles):
    """Trace a stroke from each exposed end to the opposite exposed end.

    Both arms must end at a bend to turn. An arm that continues through
    another line cannot switch to it at the crossing.
    """
    from . import geometry, runs

    spans = runs.all_runs(profiles)
    if not 3 <= len(spans) <= 150:
        return
    corners = runs.turns(spans, profiles.layers[4])
    for k, span in enumerate(spans):
        for j, x in enumerate(span.ab):
            if (k, j) in corners:
                continue
            a, t = k, j
            pts = [x]
            seen = set()
            for _ in range(12):
                if a in seen:
                    break
                seen.add(a)
                if (
                    min(spans[a].confidence, spans[a].strength) < 32
                    or spans[a].confidence < 157
                ):
                    break
                if (a, 1 - t) not in corners:
                    end = spans[a].ab[1 - t]
                    if x >= end:
                        break
                    pts.append(end)
                    if not profiles.compatible(pts):
                        break
                    ends = [
                        dict(
                            xy=p[0],
                            axis=geometry.unit(p[0], p[1]),
                            tip=geometry.maximum(profiles.layers[4], p[0], 13),
                        )
                        for p in (pts, pts[::-1])
                    ]
                    yield dict(
                        blocked=False,
                        verified=True,
                        dots=[],
                        length=round(sum(dist(s, v) for s, v in zip(pts, pts[1:])), 1),
                        ends=ends,
                        edges=[pts],
                    )
                    break
                a, t, v = corners[a, 1 - t]
                pts.append(v)


def sockets(profiles, lines, spots, objects):
    """Validate a repeated bank of sockets against the caption inventory."""
    from . import anchors, roles

    if len(spots) < 7:
        return
    paths = list(wires(profiles))
    votes = roles._ballots(lines)
    proposals = []
    pairs = set()
    for index, ids in contacts(paths, spots):
        i, j = (attached(spots[k], lines) for k in ids)
        if i is None or j is None or votes[i] * votes[j] >= 0:
            continue
        if any(
            box_dist(lines[x]["box"], spots[k][:2]) < 6 for x, k in zip([i, j], ids)
        ):
            continue
        a, b = (i, j) if votes[i] < 0 else (j, i)
        pairs.add((a, b))
        proposals.append(paths[index])
    # Require the ports, the assignment direction read by the model and
    # a one-to-many set of measured cables to reinforce one another.
    sources = {a for a, b in pairs}
    targets = {b for a, b in pairs}
    if (
        len(sources) < 4
        or len(sources) != len(pairs)
        or len(targets) < 2
        or len(sources) + len(targets) < len(lines) * 0.65
    ):
        return
    if len(targets) < len(sources):
        for j in sources | targets:
            role = "item" if j in sources else "dest"
            if lines[j]["role"] != role:
                lines[j].update(role=role, socket_agreement=True)
    return dict(objs=objects, paths=anchors.projections(proposals, objects))


def incomplete(rows, lines, resources, spots):
    """When two banks of ring terminals are established, do not attach
    a loose cable to an isolated caption outside those banks.
    """
    from . import conflicts

    if len(spots) < 7 or len(rows) < 5:
        return
    good = set()
    partial = []
    for r in rows:
        if r["b"] is None:
            continue
        best, path, tips = conflicts.evidence(r, resources)
        if not best["native"] and len(path["ends"]) != 2:
            continue
        pair = []
        for tip, idx in zip(tips, (r["a"], r["b"])):
            pool = [
                (dist(o[:2], tip["xy"]), k)
                for k, o in enumerate(spots)
                if dist(o[:2], tip["xy"]) <= min(35, o[2] * 1.75 + 5)
                and box_dist(lines[idx]["box"], o[:2]) > 6
                and attached(o, lines) == idx
            ]
            pair.append(min(pool)[1] if pool else None)
        if None not in pair:
            good.add((r["a"], r["b"]))
        elif (
            pair[0] is not None
            and best["choice"]["end"]["card"] is None
            and not path["dots"]
        ):
            partial.append((r, path, [e["xy"] for e in tips], best["views"]))
    if len(good) < max(4, len(rows) * 0.65) or len({b for a, b in good}) < 2:
        return
    ends = [center(lines[j]["box"]) for j in {b for a, b in good}]
    align = np.ptp(ends, axis=0)
    if min(align) > 52 or max(align) < 100:
        return
    dim = align.argmin()
    for r, path, tips, views in partial:
        if any(r["b"] == j for i, j in good):
            continue
        gap = min(abs(center(lines[r["b"]]["box"])[dim] - pt[dim]) for pt in ends)
        if gap < 180:
            continue
        conflicts.cancel(
            r,
            "open cable outside the socket bank",
            open_trace=dict(path=path["edges"], ends=tips, support=views),
        )
