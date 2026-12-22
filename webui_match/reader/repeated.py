"""Match repeated printed captions to different picture instances.

An overview often lists a name only once. Search for a second occurrence
using the complete local glyph pattern. Never infer a name from the type
of picture. Treat every visible picture as a separate possible contact.
"""

from difflib import SequenceMatcher
from statistics import median

import cv2
import numpy as np

from . import landmarks, ridges, sites, vignettes
from .inventory import token
from .labels import box_dist, center, dimension, union


def components(view, k=12):
    m = cv2.morphologyEx(view, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 2200:
        return []
    found = []
    for i, (x, y, w, h, s) in enumerate(stats.tolist()[1:], 1):
        if min(w, h) < k * 3.5 or max(w, h) > 5.4 * min(w, h):
            continue
        if s / (w * h) < 0.26 or w * h > m.size * 0.16:
            continue
        hull, _ = cv2.findContours(
            (ids[y : y + h, x : x + w] == i).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not hull:
            continue
        c = max(hull, key=cv2.contourArea) + np.int32([x, y])
        c = edges(view, c)
        x, y, w, h = cv2.boundingRect(c)
        found.append(((x, y, x + w, y + h), c))
        if len(found) > 48:
            return []
    return found


def edges(view, c):
    """Find adjacent long strips belonging to a panel. The opening that
    separates wires from devices can also erase the edge of a faceplate."""
    x, y, w, h = cv2.boundingRect(c)
    points = [c]
    for axis, base, length, near, wide in ((0, y, h, x, w), (1, x, w, y, h)):
        if wide < 1.55 * length:
            continue
        m = view if axis == 0 else view.T
        for start, step in ((base - 1, -1), (base + length, 1)):
            previous = -1
            for n in range(min(26, round(0.38 * length))):
                line = start + step * n
                if not 0 <= line < len(m) or n - previous > 6:
                    break
                filled = np.flatnonzero(m[line, near : near + wide])
                if len(filled) < 0.75 * wide:
                    continue
                previous = n
                points.append(
                    np.int32(
                        [
                            [(near + i, line) if axis == 0 else (line, near + i)]
                            for i in (filled[0], filled[-1])
                        ]
                    )
                )
    if len(points) > 1:
        return cv2.convexHull(np.concatenate(points))
    return c


def strips(m):
    n, indices, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 12000:
        return []
    allowed = (st[:, 2] < 68) & (st[:, 3] <= 57) & (st[:, 3] > 2)
    small = allowed[indices].astype(np.uint8)
    cx = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((5, 11), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(cx)
    return [
        [x, y, x + w, y + h]
        for x, y, w, h, n in stats.tolist()[1:]
        if 12 < h < 62 and 1.3 * h < w < 11 * h and n > 0.24 * h * w
    ]


def identify(rgb, boxes, words, prior):
    gs = landmarks.glyph_readings(rgb, boxes)
    guesses = []
    for b, group in zip(boxes, gs):
        keys = {token(x) for x, c in group if c and min(c) > 0.67}
        reliable = {k for k in keys if sum(token(x) == k for x, c in group) >= 2}
        direct = landmarks.choice(group, words)
        if direct:
            guesses.append(direct)
        elif len(reliable) == 1:
            guesses.append(reliable.pop())
        else:
            guesses.append(None)
    readings = []
    for i, b in enumerate(boxes):
        k = guesses[i]
        if k not in words:
            # An independent close-up may confirm a one-character ambiguity.
            local = {
                token(t["text"])
                for t in prior
                if t.get("text")
                and token(t["text"]) in words
                and box_dist(b, center(t["box"])) < 3
            }
            agree = {key for key in local if any(token(x) == key for x, c in gs[i])}
            if len(agree) == 1:
                k = agree.pop()
        if not k:
            continue
        if k in words:
            readings.append(
                dict(text=words[k], box=b, kind="visual", read="isolated print")
            )
            continue
        if len(k) < 2:
            continue
        for j, q in enumerate(boxes):
            if i == j or not guesses[j] or k + guesses[j] not in words:
                continue
            if not 0 <= q[1] - b[3] <= dimension(b)[1]:
                continue
            if abs(center(q)[0] - center(b)[0]) > 0.34 * max(
                dimension(q)[0], dimension(b)[0]
            ):
                continue
            readings.append(
                dict(
                    text=words[k + guesses[j]],
                    box=list(union([b, q])),
                    kind="visual",
                    read="local rows",
                    first=b,
                )
            )
    return readings


def fresh(gray, items, words, panels):
    """Check all parts of a printed name, especially a suffix or number."""
    visited = set()
    for original in items:
        s = token(original["text"])
        if len(s) < 4 or s in visited or len(visited) >= 18:
            continue
        if any(
            k != s
            and (
                s in k
                or k in s
                or SequenceMatcher(None, s, k, autojunk=False).ratio() > 0.79
            )
            for k in words
        ):
            continue
        x, y, u, v = original["box"]
        if min(x, y) < 3 or u >= gray.shape[1] - 3 or v >= len(gray) - 3:
            continue
        tile = gray[y - 2 : v + 2, x - 2 : u + 2]
        if tile.std() < 28 or min(tile.shape) < 12 or max(tile.shape) > 360:
            continue
        visited.add(s)
        corr = cv2.matchTemplate(gray, tile, cv2.TM_CCOEFF_NORMED)
        for _ in range(10):
            _, quality, _, (left_edge, t) = cv2.minMaxLoc(corr)
            if quality < 0.914:
                break
            corr[max(0, t - 12) : t + 13, max(0, left_edge - 22) : left_edge + 23] = 0
            b = [left_edge + 2, t + 2, left_edge + 2 + u - x, t + 2 + v - y]
            if any(box_dist(q["box"], center(b)) < 8 for q in items):
                continue
            part = gray[t : t + len(tile), left_edge : left_edge + tile.shape[1]]
            if not confirms(tile[2:-2, 2:-2], part[2:-2, 2:-2]):
                continue
            if not any(
                box_dist(p, center(b)) < max(36, 0.75 * (u - x)) for p, c in panels
            ):
                continue
            repeat = dict(
                text=original["text"],
                box=b,
                kind="visual",
                read="repeated print",
                comparison=[x, y, u, v],
                correlation=round(quality, 3),
            )
            if "first" in original:
                repeat["first"] = [
                    p + b[j % 2] - (x, y)[j % 2]
                    for j, p in enumerate(original["first"])
                ]
            yield repeat


def confirms(original, candidate):
    if candidate.shape != original.shape:
        return False
    if not 0.7 * original.std() <= candidate.std() <= 1.45 * original.std():
        return False
    pieces = min(9, max(2, original.shape[1] // 11))
    for left, right in zip(
        np.array_split(original, pieces, 1), np.array_split(candidate, pieces, 1)
    ):
        if min(left.std(), right.std()) < 10:
            if max(left.std(), right.std()) > 25:
                return False
        elif float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0]) < 0.76:
            return False
    return True


def placed(plates, letters, h):
    # Resolve the unambiguous neighbors first. A second pass must still
    # satisfy both contact bounds, even if only one label remains.
    nearby = [dict(t, box=t.get("first", t["box"])) for t in letters]
    assigned = vignettes.select(plates, nearby, h)
    left = [i for i in range(len(plates)) if i not in assigned]
    rest = [i for i in range(len(letters)) if i not in assigned.values()]
    more = vignettes.select([plates[i] for i in left], [nearby[i] for i in rest], h)
    assigned.update({left[i]: rest[j] for i, j in more.items()})
    return assigned


def reaches(rgb, p, d, w, path):
    """A silvery or pale edge can sit outside a dark object's silhouette.
    Look for the paper color in the interval at the tip. A clear strip of
    paper is evidence of a gap, even at the only candidate on this side.
    """
    gap = vignettes.clearance(path, p)
    if gap < max(6.0, 1.25 * w):
        return True
    if gap > min(27, max(13, 3.5 * w)):
        return False
    normal = np.array([-d[1], d[0]])

    def sample(points):
        indices = np.rint(points).astype(int)
        if np.any(indices < 0) or np.any(indices >= rgb.shape[1::-1]):
            return
        return rgb[indices[:, 1], indices[:, 0]].astype(float)

    sides = [
        sample([p - d * v + normal * u for v in (10, 19, 26)])
        for u in (-1.55 * w, 1.55 * w)
    ]
    if any(k is None for k in sides):
        return False
    points = np.vstack(sides)
    paper = np.median(points, axis=0)
    if np.max(np.abs(points - paper)) > 45:
        return False
    extension = sample([p + d * x for x in range(1, round(gap) + 1)])
    if extension is None:
        return False
    diff = np.max(np.abs(extension - paper), axis=1)
    return bool(np.min(diff) > 21)


def link(rgb, view, plates, printed, names, words, prior):
    letters = identify(rgb, printed, words, prior)
    if len({token(v["text"]) for v in letters}) < 0.67 * len(words):
        return
    additions = list(
        fresh(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), letters, words, plates)
    )
    letters = letters + additions
    h = median(dimension(b)[1] for b in printed)
    registered = placed(plates, letters, h)
    if len(registered) < 0.79 * len(plates):
        return
    sites_ = vignettes.binding(plates, registered, letters)
    found = [token(t["text"]) for t in sites_ if t.get("text")]
    if len(set(found)) == len(found):
        return
    m = np.zeros_like(view)
    for b, c in plates:
        cv2.drawContours(m, [c], -1, 1, -1)
    for x, y, u, t in printed:
        view[y:t, x:u] = 0
    strokes = view & (1 - cv2.dilate(m, np.ones((7, 7), np.uint8)))
    rows = []
    suspect = 0
    for p, q, w, _, _, f in ridges.strokes(strokes):
        v = (p - q) / np.linalg.norm(p - q)
        a, b = [
            vignettes.endpoint(vignettes.candidates(plates, pt, d, h))
            for pt, d in ((p, v), (q, -v))
        ]
        if a is None or b is None or a == b:
            continue
        if not all(
            reaches(rgb, x, d, w, plates[i][1]) for i, x, d in ((a, p, v), (b, q, -v))
        ):
            suspect += 1
            continue
        row = vignettes.witness(
            a, b, np.rint([p, q]).astype(int).tolist(), sites_, "picture contacts", 0
        )
        rows.append(row)
    used = {r[k] for r in rows for k in ("a", "b")}
    if len(used) < 0.78 * len(plates) or len(rows) < max(3, 0.65 * len(plates)):
        return
    return sites.finalize(
        sites_,
        rows,
        True,
        names,
        dict(
            convention="repeated captions",
            landmarks=len(plates),
            tested=len(rows) + suspect,
            zoom=len(printed),
            additional_labels=len(additions),
        ),
        bool(suspect),
    )


def resolve(rgb, lines, loose, subjects):
    words = {token(t): t for t in subjects if token(t)}
    if not 3 <= len(words) == len(subjects) <= 26:
        return
    if len(lines) + len(loose) < len(words) + 1:
        return
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray < 149).astype(np.uint8)
    if not 0.018 < dark.mean() < 0.28:
        return
    plates = components(dark)
    if not len(words) < len(plates) <= min(42, len(words) * 4):
        return
    m = dark.copy()
    for b, c in plates:
        cv2.drawContours(m, [c], -1, 0, -1)
    printed = strips(m)
    if not 0.78 * len(plates) <= len(printed) <= min(65, 4 * len(plates)):
        return
    return link(rgb, dark, plates, printed, subjects, words, lines + list(loose))
