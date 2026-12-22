"""Read isolated colored strokes alongside handwritten marker labels.

Follow each connected stroke in the original pixels, including turns
that leave the list boundary. Infer where to look for labels from other
marked tips. Keep the names and the wire evidence independent.
"""

from collections import deque
from math import dist
from statistics import median

import cv2
import numpy as np

from . import flow, labels, landmarks, reader, ridges, second_read, sites
from .inventory import token
from .labels import box_dist, center, dimension


def far(m, start):
    # Only used for selecting tips. The actual ink walk is rechecked.
    queue = deque([start])
    seen = {start}
    steps = ((0, 1), (1, 0), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    while queue:
        here = queue.popleft()
        for dx, dy in steps:
            x, y = here[0] + dx, here[1] + dy
            if (x, y) in seen:
                continue
            if 0 <= x < m.shape[1] and 0 <= y < len(m) and m[y, x]:
                seen.add((x, y))
                queue.append((x, y))
    return here


def traces(ink):
    n, ids, stats, c = cv2.connectedComponentsWithStats(ink)
    if n > 3900:
        return []
    paths = []
    for i, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if (
            w < max(154, ink.shape[1] * 0.21)
            or h > w
            or not w * 1.8 < size < min(9100, w * 15)
        ):
            continue
        m = (ids[y : y + h, x : x + w] == i).astype(np.uint8)
        start = far(m, (0, int(m[:, 0].argmax())))
        other = far(m, start)
        left, right = sorted([start, other])
        if right[0] - left[0] < 0.57 * w:
            continue
        line = flow.walk(m, left, right)
        if not line or not 2 <= len(line) <= 130:
            continue
        # A branching object is not a proven stroke.
        track = np.zeros_like(m)
        cv2.polylines(track, [np.array(line, np.int32)], False, 1, 16)
        if (m & track).sum() < 0.77 * size:
            continue
        paths.append((np.array(line) + (x, y)).tolist())
        if len(paths) > 26:
            return []
    return paths


def components(m):
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 27000:
        return [], []
    marks = []
    words = []
    for i, (x, y, w, h, size) in enumerate(stats.tolist()[1:], 1):
        if size < 30 or min(w, h) < 4:
            continue
        b = [x, y, x + w, y + h]
        if (
            0.58 < w / h < 1.92
            and 7 <= min(w, h) <= max(w, h) <= 39
            and size > 0.36 * w * h
        ):
            marks.append(b)
        if (
            15 <= h <= 110
            and 0.14 <= w / h <= 2.4
            and 0.095 * w * h <= size <= 0.80 * w * h
        ):
            words.append(b)
    return marks, words


def items(rgb, ink):
    dark = (rgb.max(axis=-1) < 144).astype(np.uint8)
    for i, m in enumerate([dark, ink]):
        marks, words = components(m)
        yield i, m, marks, words


def tip(curve):
    length = 0
    limit = max(16, min(59, 0.14 * dist(curve[0], curve[-1])))
    i = 0
    for i, (p, q) in enumerate(zip(curve, curve[1:])):
        length += dist(p, q)
        if length > limit:
            break
    best = max(range(i + 1), key=lambda j: dist(curve[j], curve[-1]))
    if best:
        p = curve[best]
        q = next((t for t in curve[best + 1 :] if dist(p, t) >= 36), curve[-1])
        if np.dot(np.subtract(curve[0], p), np.subtract(q, p)) <= 0:
            return curve
    return (
        curve[best:]
        if dist(curve[best], curve[-1]) - dist(curve[0], curve[-1]) >= 8
        else curve
    )


def around(p, marks, words):
    candidates = []
    for m in marks:
        if dist(center(m), p) > min(60, 4.25 * max(dimension(m))):
            continue
        for b in words:
            sz = dimension(b)[1]
            a = dimension(m)[1]
            if not 0.87 * a <= sz <= 4.8 * a:
                continue
            if min(b[2], m[2]) - max(b[0], m[0]) > 0:
                continue
            dx = center(b)[0] - center(m)[0]
            if abs(center(m)[1] - center(b)[1]) > 0.55 * sz:
                continue
            if abs(dx) > min(95, 2 * a + sz):
                continue
            candidates.append((dist(p, center(m)), m, b))
    return sorted(candidates)


def proposals(rgb, paths, ink):
    parts = list(items(rgb, ink))
    for side in (0, -1):
        sites_ = []
        for path in paths:
            p = path[side]
            options = []
            for i, m, marks, words in parts:
                for d, mark, box in around(p, marks, words):
                    sign = 1 if center(box)[0] > center(mark)[0] else -1
                    options.append((i, sign, d, mark, box))
            sites_.append(options)
        best = []
        for layer in (0, 1):
            for sign in (-1, 1):
                aligned = []
                for collection in sites_:
                    opts = [
                        (d, u, b)
                        for j, s, d, u, b in collection
                        if (j, s) == (layer, sign)
                    ]
                    if len({tuple(b) for d, u, b in opts}) == 1:
                        aligned.append(min(opts))
                    else:
                        aligned.append(None)
                best.append((sum(map(bool, aligned)), layer, sign, aligned))
        best.sort(key=lambda x: -x[0])
        if best[0][0] == best[1][0] or best[0][0] < max(2, len(paths) * 0.50):
            return
        _, layer, sign, aligned = best[0]
        m, marks, words = parts[layer][1:]
        typical = median(dimension(z[2])[1] for z in aligned if z)
        for path, entry in zip(paths, aligned):
            if entry:
                d, mark, box = entry
            else:
                # A tip without a separate dot can point directly to a label.
                # Find a unique component in the region justified by the
                # other tips. Never fill it with a leftover overview name.
                options = []
                p = path[side]
                for box in words:
                    x, y = center(box)
                    w, h = dimension(box)
                    if not 0.67 * typical <= h <= 1.85 * typical:
                        continue
                    if sign * (x - p[0]) < w * 0.50 or abs(y - p[1]) > 0.56 * typical:
                        continue
                    if box_dist(box, p) > min(50, typical):
                        continue
                    options.append(box)
                if len(options) != 1:
                    yield None
                    continue
                mark = None
                box = options[0]
            if not 0.47 * typical <= dimension(box)[1] <= 1.95 * typical:
                yield None
            else:
                yield box, mark, layer


def windows(rgb, observations):
    count = sum(map(len, observations))
    if not 6 <= count <= 32:
        return
    choices = []
    for hue, m in ridges.inks(rgb):
        if not 0.00075 < m.mean() < 0.044:
            continue
        lines = traces(m)
        if not 2 <= len(lines) <= 19 or not 0.66 * count <= 2 * len(lines) <= count + 4:
            continue
        paths = [tip(tip(path)[::-1])[::-1] for path in lines]
        boxes = list(proposals(rgb, paths, m))
        if len(boxes) != len(paths) * 2:
            continue
        # Fit marker placement over all endpoints including the detached
        # stubs. Only a path with two local sites can assert a connection.
        n = len(paths)
        both = [i for i in range(n) if boxes[i] and boxes[i + n]]
        if not 0.66 * count <= 2 * len(both) <= count:
            continue
        paths = [paths[i] for i in both]
        boxes = [boxes[i + j] for j in (0, n) for i in both]
        if (
            min(p[-1][0] for p in paths) - max(p[0][0] for p in paths)
            < rgb.shape[1] * 0.2
        ):
            continue
        if any(
            sum(bool(box[1]) for box in side) < max(2, len(both) - 1)
            for side in (boxes[: len(both)], boxes[len(both) :])
        ):
            continue
        if any(
            labels.area(labels.cover(a[0], b[0]))
            for i, a in enumerate(boxes)
            for b in boxes[:i]
        ):
            continue
        choices.append((paths, boxes))
    return choices[0] if len(choices) == 1 else None


def decode(rgb, boxes, words):
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    sources = [
        cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
        for c in (rgb.max(axis=-1), 255 - saturation)
    ]
    result = []
    for b, mark, idx in boxes:
        raw = landmarks.local(sources[idx], b, 0.70)
        w, h = dimension(b)
        d = (len(raw) - h) // 2
        key = None
        isolated = [s for s, _ in second_read.read(raw, [d, d, d + w, d + h])]
        if len(isolated) == 6 and len(set(isolated)) == 1 and isolated[0] in words:
            if sum(s == isolated[0] for s, _ in second_read.read(sources[idx], b)) >= 5:
                key = words[isolated[0]]
        result.append(
            dict(text=key, box=b, kind="visual", read="local symbol", marker=mark)
        )
    return result


def orientation(question):
    import re

    direct = re.findall(
        r"\b(left|right)\b.{0,22}?\b(?:to|with|onto)\b", question.casefold()
    )
    if len(direct) == 1:
        return direct[0]


def resolve(session, rgb, groups, question):
    if len(groups) != 2 or min(map(len, groups)) < 3:
        return
    if any(len(set(map(token, g))) != len(g) for g in groups):
        return
    words = {token(s): s for g in groups for s in g}
    if not all(len(k) == 1 and k.isascii() and k.isalnum() for k in words):
        return
    plan = windows(rgb, groups)
    if not plan:
        return
    paths, boxes = plan
    data = decode(rgb, boxes, words)
    n = len(paths)

    def valid(first):
        for j, group in enumerate(groups):
            part = data[:n] if first == j else data[n:]
            known = [token(r["text"]) for r in part if r["text"]]
            if len(set(known)) != len(known) or len(known) < 0.5 * n:
                return False
            if len(known) < 2 and not (len(known) == 1 and n == 2 and direction):
                return False
            if not set(known) <= {token(t) for t in group}:
                return False
        return True

    direction = orientation(question)
    orientations = [
        first
        for first in [0, 1]
        if valid(first) and direction in (None, ("left", "right")[first])
    ]
    if len(orientations) != 1:
        return
    first = orientations[0]
    pending = [i for i, v in enumerate(data) if not v["text"]]
    requests = 0
    if 1 <= len(pending) <= 6 and len(session.calls) < 30:
        # Two apertures and reversed order test whether the reading is
        # stable. They are correlated observations. Keep a disagreement
        # unclaimed and let review_diagram expose the original region.
        crop1 = [landmarks.local(rgb, data[i]["box"], 0.46) for i in pending]
        crop2 = [landmarks.local(rgb, data[i]["box"], 0.18) for i in reversed(pending)]
        one = reader.transcribe(session, crop1)
        two = reader.transcribe(session, crop2)[::-1]
        requests = 2 * len(pending)
        for i, left_letter, r in zip(pending, one, two):
            if not token(left_letter) == token(r) or token(left_letter) not in words:
                continue
            data[i].update(text=words[token(left_letter)], read="two local readings")
        if not valid(first):
            return
    rows = []
    for i, path in enumerate(paths):
        j = i + n
        data[i]["role"] = "dest" if first else "item"
        data[j]["role"] = "item" if first else "dest"
        if first:
            i, j, path = j, i, path[::-1]
        rows.append(
            dict(
                a=i,
                b=j,
                path=[path],
                ends=[path[0], path[-1]],
                support=["separate color", "local markers"],
                surfaces=[None, None],
                sockets=[None, None],
                joints=[],
                native=False,
                reason="matched",
                stage="color trace",
            )
        )
    return sites.finalize(
        data,
        rows,
        False,
        [w for g in groups for w in g],
        dict(
            convention="marked strokes",
            landmarks=len(data),
            tested=len(rows),
            zoom=len(data),
            requested=requests,
        ),
        uncertain=n < len(groups[0]),
    )
