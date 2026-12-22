"""Trace routes between isolated drawings before asking what they depict.

Anonymous picture locations and their routes remain inspectable separately
from the named answer. Never assign a name merely because it was left over.
"""

from collections import Counter
from math import dist

import cv2
import numpy as np

from . import curved, enclosures, figures, photos, sites, vignettes
from .inventory import token
from .labels import center, dimension


def taper(m, depth, walk):
    """The skeleton of a triangle can stop inside the head. Find the
    thick center on the same connected stroke and both wings of the tip.
    """
    p = np.array(walk[0], float)
    span = dist(p, walk[-1])
    if span < 39:
        return False
    xy = np.rint(walk).astype(int)
    main = xy[len(xy) // 4 : 3 * len(xy) // 4]
    r = float(np.median(depth[main[:, 1], main[:, 0]]))
    if not 1 <= r <= 10:
        return False
    stem = next((np.array(v) for v in walk if dist(p, v) > max(19.0, r * 6)), None)
    if stem is None:
        return False
    unit = (stem - p) / dist(p, stem)
    length = min(round(0.28 * span), round(7 * r))
    reach = max(6, round(6 * r))
    along = np.arange(-reach, length + 1)[:, None, None]
    side = np.arange(-reach, reach + 1)[None, :, None]
    grid = p + along * unit + side * np.array([-unit[1], unit[0]])
    x, y = np.rint(grid).astype(np.int32).transpose(2, 0, 1)
    if x.min() < 0 or y.min() < 0 or x.max() >= m.shape[1] or y.max() >= len(m):
        return False
    patch = m[y, x]
    _, ids = cv2.connectedComponents(patch)
    k = ids[reach, reach]
    if not k:
        return False
    own = ids == k
    if np.max(depth[y, x][own]) < 1.58 * r:
        return False
    wing = np.minimum(own[:, :reach].sum(axis=1), own[:, reach + 1 :].sum(axis=1))
    return np.count_nonzero(wing > 1.55 * r) >= max(3, r)


def trace(rgb, level, h):
    m = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < level).astype(np.uint8)
    plates = sorted(figures.pictures(m, h), key=lambda p: (p[0][1], p[0][0]))
    if not 4 <= len(plates) <= 32:
        return
    words = vignettes.binding(plates, {}, [])
    body = np.zeros_like(m)
    for b, c in plates:
        cv2.drawContours(body, [c], -1, 1, -1)
    ink = m & (1 - cv2.dilate(body, np.ones((3, 3), np.uint8)))
    thin = figures.shafts(ink, h)
    if thin is None:
        return
    paths = curved.centerlines(rgb, thin)
    if not 4 <= len(paths) <= 110:
        return
    depth = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    frames = [enclosures.rectangle(tuple(v["box"])) for v in words]
    rows = []
    for path in paths:
        if len(path["ends"]) != 2 or path["blocked"]:
            continue
        p, q = path["ends"]
        i, j = (figures.contact(t, plates, words, h) for t in (p, q))
        if i is None or j is None or i == j:
            continue
        row = curved.walk(ink, frames, path, (i, p["xy"]), (j, q["xy"]))
        if not row:
            continue
        walk = row["path"][0]
        if not any(row["flares"]):
            row["flares"] = [bool(taper(ink, depth, z)) for z in (walk, walk[::-1])]
        if sum(row["flares"]) != 1 or not figures.supported(ink, row, plates, words, h):
            continue
        row.update(
            stage="picture contacts", support=["outline", "arrowhead", "centerline"]
        )
        rows.append(row)
    if len(rows) < max(4, len(paths) * 0.60, len(plates) * 0.62):
        return
    if len({i for row in rows for i in (row["a"], row["b"])}) < 0.75 * len(plates):
        return
    return words, rows, len(paths)


def agree(original, alternate):
    if not alternate:
        return []
    words, rows, _ = original
    other, edges, _ = alternate
    sites = {}
    for i, item in enumerate(other):
        b = item["box"]
        matches = [
            j
            for j, z in enumerate(words)
            if dist(center(z["box"]), center(b)) < 0.20 * min(dimension(b))
            and max(abs(p - q) for p, q in zip(b, z["box"])) < 0.29 * max(dimension(b))
        ]
        if len(matches) == 1:
            sites[i] = matches[0]
    if len(set(sites.values())) != len(sites):
        return []
    accepted = []
    for k, r in enumerate(rows):
        for z in edges:
            if (sites.get(z["a"]), sites.get(z["b"])) == (r["a"], r["b"]):
                flip = 1
            elif (sites.get(z["b"]), sites.get(z["a"])) == (r["a"], r["b"]):
                flip = -1
            else:
                continue
            if r["flares"] != z["flares"][::flip]:
                continue
            if max(dist(p, q) for p, q in zip(r["ends"], z["ends"][::flip])) > 18:
                continue
            accepted.append(k)
            break
    return accepted


def locate(rgb):
    sample = rgb[::9, ::9]
    if (sample.min(axis=2) > 217).mean() < 0.52:
        return
    if not 0.023 < (np.ptp(sample, axis=2) > 49).mean() < 0.34:
        return
    h = round(np.clip(min(rgb.shape[:2]) * 0.023, 16, 41))
    plans = [v for level in (151, 181, 197) if (v := trace(rgb, level, h))]
    if len(plans) < 2:
        return
    primary = max(plans, key=lambda plan: len(plan[1]))
    verified = set()
    for plan in plans:
        if plan is not primary:
            verified.update(agree(primary, plan))
    words, rows, tested = primary
    stable = [rows[i] for i in sorted(verified)]
    if len(stable) < max(4, 0.61 * len(words)):
        return
    keys = [tuple(sorted((r["a"], r["b"]))) for r in stable]
    if len(set(keys)) != len(keys):
        return
    return words, stable, tested


def crops(rgb, words, context):
    out = []
    for v in words:
        x, y, u, d = v["box"]
        pad = max(1, round(min(u - x, d - y) * context))
        out.append(rgb[max(0, y - pad) : d + pad, max(0, x - pad) : u + pad])
    return out


def identify(session, rgb, words, subjects):
    """Reorder independent zooms and require literal agreement.

    When no overview corroborates a name, retain it as a suggestion for
    inspection. The assigned name remains blank.
    """
    source = {token(n): n for n in subjects if token(n) not in ("", "-", "?")}

    def ask(order, context):
        result = {}
        images = crops(rgb, words, context)
        for i in range(0, len(order), 8):
            keys = order[i : i + 8]
            values = photos.names(session, [images[j] for j in keys])
            for j, v in zip(keys, values):
                if v and v.isprintable() and "?" not in v and 0 < len(v) < 60:
                    result[j] = v
        return result

    forward = ask(list(range(len(words))), 0.01)
    if not forward:
        return
    reverse = ask(list(range(len(words) - 1, -1, -1)), 0.14)
    repeated = Counter(token(v) for v in forward.values())
    other = Counter(token(v) for v in reverse.values())
    for i, first in forward.items():
        key = token(first)
        if token(reverse.get(i, "")) != key or repeated[key] != 1 or other[key] != 1:
            continue
        if key in source:
            words[i].update(
                text=source[key], kind="photo", read="two picture crops and overview"
            )
        else:
            words[i]["suggested"] = first


def resolve(session, rgb, subjects):
    plan = locate(rgb)
    if not plan:
        return
    words, rows, total = plan
    identify(session, rgb, words, subjects)
    answer = sites.finalize(
        words,
        rows,
        True,
        subjects,
        dict(convention="picture contacts", tested=total, landmarks=len(words)),
        len(rows) < total,
    )
    if not answer["rows"]:
        answer["picture_map"] = dict(lines=words, rows=rows)
    return answer
