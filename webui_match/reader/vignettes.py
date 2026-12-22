"""Assign captions beside irregular illustrations to the visible artwork.

The shaft is measured before removing text or illustrations. Its path is
removed only for finding the objects. Compare contacts with the outline of
each object, including every competing picture without a caption.
"""

from collections import Counter
from math import dist
from statistics import median

import cv2
import numpy as np

from . import ridges, sites
from .inventory import token
from .labels import box_dist, center, dimension, union


def contours(m, h, size=None):
    k = max(3, round(h * 1.1) | 1) if size is None else size
    body = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    regions, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for raw in regions:
        x, y, w, t = cv2.boundingRect(raw)
        if min(w, t) < 2.16 * h or max(w, t) < 3.35 * h or w * t > 0.31 * m.size:
            continue
        if cv2.contourArea(raw) < h * h * 2.15:
            continue
        if max(w, t) > 6 * min(w, t):
            continue
        yield (x, y, x + w, y + t), cv2.approxPolyDP(raw, 0.75, True)


def clearance(path, p):
    return max(0.0, -cv2.pointPolygonTest(path, tuple(map(float, p)), True))


def placement(plate, word, h):
    b, c = plate
    t = word["box"]
    x, y = center(t)
    w, r = dimension(b)
    dx, dy = dimension(t)
    gap = box_dist(b, (x, y))
    if gap > max(2 * h, 0.58 * dx + 1.12 * h):
        return
    closest = min(clearance(c, (i, y)) for i in (x - 0.46 * dx, x, x + 0.46 * dx))
    if closest > 2.26 * h:
        return
    return (0.52 * gap + 0.48 * closest) / h + 0.54 * dist(center(b), (x, y)) / max(
        w, r
    )


def select(plates, names, h):
    """Use mutual registration, with a margin in both directions."""
    options = {}
    for i, plate in enumerate(plates):
        for j, word in enumerate(names):
            value = placement(plate, word, h)
            if value is not None:
                options[i, j] = value
    assigned = {}
    for (i, j), cost in options.items():
        if any(v < cost + 0.16 for (p, q), v in options.items() if (p == i) ^ (q == j)):
            continue
        assigned[i] = j
    return assigned


def binding(plates, assigned, names):
    result = []
    for i, (b, c) in enumerate(plates):
        if i in assigned:
            v = names[assigned[i]]
            result.append(
                dict(
                    v, picture=list(b), surface=list(union([b, v["box"]])), role="node"
                )
            )
        else:
            result.append(
                dict(
                    text=None,
                    box=list(b),
                    picture=list(b),
                    surface=list(b),
                    role="node",
                )
            )
    return result


def candidates(plates, p, unit, h):
    options = []
    for i, (b, c) in enumerate(plates):
        gap = box_dist(b, p)
        if gap > 2.65 * h:
            continue
        actual = clearance(c, p)
        ahead = min(clearance(c, p + h * d * unit) for d in (0.45, 1.0, 1.6, 2.25))
        # The corner of a picture can have a large white cutout. Count
        # the close corner only when the ray actually enters the picture.
        if gap < 1.33 * h and actual > 2 * h:
            reach = min(0.34 * min(dimension(b)), 4.15 * h)
            if reach > 2 * h and clearance(c, p + unit * reach) < 0.18 * h:
                ahead = 0.0
        score = (0.3 * gap + 0.55 * actual + 0.65 * ahead) / h
        options.append((score, i))
    return sorted(options)


def endpoint(options):
    if not options or options[0][0] > 2.65:
        return
    if len(options) > 1 and options[0][0] + 0.61 > options[1][0]:
        return
    return options[0][1]


def limit(costs):
    """Reject isolated distant contacts. Only use this page's comparable
    terminals and never enlarge the absolute search region."""
    if len(costs) < 8:
        return 2.65
    lo, hi = np.percentile(costs, [25.0, 75.0])
    return min(2.65, hi + max(0.36, 1.5 * (hi - lo)))


def monochrome(m, minimum):
    tests = []
    for p, q, w, _, _, f in ridges.strokes(m, limit=810):
        a, b = [ridges.headscore(s, w) for s in (f, f[::-1])]
        if a and b or not max(a, b):
            continue
        if a:
            p, q = q, p
        tests.append((p, q, w, max(a, b)))
    if len(tests) < minimum:
        return []
    # A local change of width can resemble one arrowhead. Require a family
    # of different long shafts before trusting the short ones.
    scale = [w for p, q, w, test in tests if dist(p, q) > max(102, 20 * w)]
    if len(scale) < minimum * 0.65:
        return []
    width, count = Counter(scale).most_common(1)[0]
    if count < 0.46 * len(scale):
        return []
    return [
        v
        for v in tests
        if abs(v[2] - width) <= 0.26 * width
        and (dist(v[0], v[1]) >= 15 * width or abs(v[2] - width) <= 0.14 * width)
    ]


def remove(m, paths, names):
    copy = m.copy()
    for p, q, w, head in paths:
        a, b = np.rint([p, q]).astype(np.int32)
        cv2.line(copy, a, b, 0, round(w) + 4)
        if head:
            cv2.circle(copy, b, round(5 * w), 0, -1)
    for v in names:
        x, y, u, t = v["box"]
        copy[max(0, y - 3) : t + 3, max(0, x - 3) : u + 3] = 0
    return copy


def witness(a, b, points, side, label, head):
    return dict(
        a=a,
        b=b,
        path=[points],
        ends=[points[0], points[-1]],
        joints=[],
        sockets=[None, None],
        reason="matched",
        native=False,
        stage=label,
        support=["picture outline", label],
        head_evidence=[0, head],
        surfaces=[side[t]["surface"] for t in (a, b)],
    )


def evaluate(plates, names, paths, h, subjects, minimum=4):
    if not 0.77 * len(names) <= len(plates) <= 1.54 * len(names):
        return
    assigned = select(plates, names, h)
    if len(assigned) < 0.76 * len(names):
        return
    # A title or footer can pass the rough component test. Keep every
    # unnamed region near a shaft as a competing explanation for its end.
    relevant = [
        i
        for i, (b, c) in enumerate(plates)
        if i in assigned
        or any(box_dist(b, x) <= 3 * h for p, q, w, head in paths for x in (p, q))
    ]
    plates = [plates[i] for i in relevant]
    assigned = {j: assigned[i] for j, i in enumerate(relevant) if i in assigned}
    side = binding(plates, assigned, names)
    result = []
    measured = []
    for p, q, w, head in paths:
        axis = (p - q) / dist(p, q)
        options = candidates(plates, p, axis, h)
        a = endpoint(options)
        b = endpoint(candidates(plates, q, -axis, h))
        if a is None or b is None or a == b:
            continue
        # A filled block arrow can be almost as broad as it is long.
        # Measure its clearance in shaft widths as well as length.
        if clearance(plates[a][1], p) > max(0.44 * dist(p, q), 1.6 * w):
            continue
        measured.append((a, b, p, q, head, options[0][0]))
    upper = limit([value for *_, value in measured])
    for a, b, p, q, head, cost in measured:
        if cost > upper:
            continue
        points = np.rint([p, q]).astype(int).tolist()
        result.append(witness(a, b, points, side, "arrows and artwork", head))
    covered = {v[k] for v in result for k in ("a", "b")}
    if len(covered) < 0.76 * len(plates) or len(result) < max(
        minimum, 0.73 * len(paths)
    ):
        return
    details = dict(
        landmarks=len(plates), tested=len(paths), convention="arrows and artwork"
    )
    return sites.finalize(
        side, result, True, subjects, details, len(result) < len(paths)
    )


def resolve(rgb, lines, subjects):
    words = set(map(token, subjects))
    if not 5 <= len(words) == len(subjects) <= 36:
        return
    names = [v for v in lines if token(v["text"]) in words]
    if len({token(v["text"]) for v in names}) != len(names) or len(names) < 0.72 * len(
        words
    ):
        return
    heights = [dimension(v["box"])[1] for v in names]
    h = median(heights)
    if not 10 <= h <= 64 or sum(0.55 * h <= x <= 1.67 * h for x in heights) < 0.8 * len(
        heights
    ):
        return
    sample = rgb[::12, ::12]
    if (np.ptp(sample, axis=2) > 29).mean() > 0.036 or (
        sample.min(axis=2) > 225
    ).mean() < 0.52:
        return
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    darkest = (gray < 141).astype(np.uint8)
    if not 0.034 < darkest.mean() < 0.27:
        return
    minimum = max(5, len(names) * 0.65)
    shafts = monochrome(darkest, minimum)
    if not minimum <= len(shafts) <= min(80, 4 * len(words)):
        return
    image = remove((gray < 196).astype(np.uint8), shafts, names)
    complete = []
    for p, q, r, head in shafts:
        if ridges.separated(darkest, q, p, r) is not None:
            continue
        other = ridges.separated(darkest, p, q, r)
        if other is None:
            complete.append((p, q, r, head))
            continue
        # Remove the loose portion only on the segmentation copy. A
        # cut wire sticking to a drawing must not expand its outline.
        ray = (p - q) / dist(p, q)
        part = ridges.section(darkest, other, ray, r, 12 * r)
        if part:
            x, v, start, end, width = part
            if abs(start) < 3 * r and abs(width - r) < 0.42 * r:
                cv2.line(image, np.int32(other), np.int32(x + end * v), 0, round(r) + 4)
    ans = evaluate(list(contours(image, h)), names, complete, h, subjects)
    if ans and len(complete) < len(shafts):
        ans.update(state="partial", incomplete=True)
    return ans
