"""Local stroke evidence for raster diagrams with known node boxes."""

import math
import re


def _raster_ink(image, boxes, scale):
    """Find sparse strokes on a mostly uniform background without shrinking hairlines."""
    from PIL import Image, ImageChops, ImageFilter

    sample = image.resize((96, 96), Image.Resampling.NEAREST)
    colors = sample.getcolors(96 * 96)
    background = max(colors)[1]
    # Compression adds short spurs to the skeleton. Raise the contrast
    # threshold only on pages with widespread near-background color noise.
    noise = sum(
        n for n, p in colors if 0 < max(abs(a - b) for a, b in zip(p, background)) < 16
    )
    contrast = 52 if noise > sample.width * sample.height * 0.05 else 32
    mask = Image.new("L", image.size)
    for channel, bg in enumerate(background):
        lut = [255 if abs(i - bg) >= contrast else 0 for i in range(256)]
        mask = ImageChops.lighter(mask, image.getchannel(channel).point(lut))

    # Remove node interiors, outlines and glyphs before looking for endpoints.
    pad = max(1, round(scale * 0.0012))
    # A thin rectangular drop shadow can otherwise look like a T junction.
    # Expand only over near-solid strips parallel to a box edge.
    pixels = mask.load()

    def border(x, y, length, step, vertical):
        samples = [round(length * i / 8) for i in range(1, 8)]
        for offset in range(pad, round(scale * 0.004)):
            pos = x + step * offset
            if not 0 <= pos < (image.width if vertical else image.height):
                return offset
            if (
                sum(
                    bool(pixels[pos, y + i] if vertical else pixels[y + i, pos])
                    for i in samples
                )
                < 6
            ):
                return offset
        return max(pad, round(scale * 0.004))

    for left, top, right, bottom in boxes.values():
        w, h = right - left, bottom - top
        if min(w, h) < 8:
            mask.paste(0, (left - pad, top - pad, right + pad, bottom + pad))
            continue
        mask.paste(
            0,
            (
                left - border(left - 1, top, h, -1, True),
                top - border(top - 1, left, w, -1, False),
                right + border(right, top, h, 1, True),
                bottom + border(bottom, left, w, 1, False),
            ),
        )
    # Reject dense artwork. Remove broad fills like title bars in coarse blocks
    # before applying the limit. This never bridges gaps between components.
    if mask.histogram()[255] > 30000:
        block = max(10, round(scale * 0.022))
        grid = tuple(math.ceil(d / block) for d in mask.size)
        solid = mask.resize(grid, Image.Resampling.BOX).point([0] * 253 + [255] * 3)
        solid = solid.filter(ImageFilter.MaxFilter(3))
        mask.paste(0, mask=solid.resize(mask.size, Image.Resampling.NEAREST))
    if not 8 <= mask.histogram()[255] <= 160000:
        return None
    # Padding allows the skeletonizer to use flat byte offsets even on page edges.
    padded = Image.new("L", (image.width + 2, image.height + 2))
    padded.paste(mask.point([0] + [1] * 255), (1, 1))
    return bytearray(padded.tobytes())


def _raster_thin(ink, stride):
    """Guo-Hall two-phase thinning, restricted to foreground and bounded work."""
    offsets = (-stride, 1 - stride, 1, 1 + stride, stride, stride - 1, -1, -1 - stride)
    alive = [p for m in re.finditer(b"\x01+", ink) for p in range(*m.span())]
    tables = [[], []]
    for code in range(256):
        n, ne, e, se, s, sw, w, nw = [(code >> i) & 1 for i in range(8)]
        groups = sum(
            (not a) and (b or c)
            for a, b, c in ((n, ne, e), (e, se, s), (s, sw, w), (w, nw, n))
        )
        count = min(
            (nw | n) + (ne | e) + (se | s) + (sw | w),
            (n | ne) + (e | se) + (s | sw) + (w | nw),
        )
        simple = groups == 1 and count in (2, 3)
        tables[0].append(simple and not (w and (s or sw or not nw)))
        tables[1].append(simple and not (e and (n or ne or not se)))

    budget = 2000000
    for _ in range(64):
        before = len(alive)
        for remove in tables:
            budget -= len(alive)
            if budget < 0:
                return {}
            keep, drop = [], []
            for p in alive:
                code = (
                    ink[p - stride]
                    | ink[p - stride + 1] << 1
                    | ink[p + 1] << 2
                    | ink[p + stride + 1] << 3
                    | ink[p + stride] << 4
                    | ink[p + stride - 1] << 5
                    | ink[p - 1] << 6
                    | ink[p - stride - 1] << 7
                )
                (drop if remove[code] else keep).append(p)
            for p in drop:
                ink[p] = 0
            alive = keep
        if len(alive) == before:
            # Ignore diagonal shortcuts around the corner of a connected elbow.
            return {
                p: [
                    p + offset
                    for i, offset in enumerate(offsets)
                    if ink[p + offset]
                    and (
                        i % 2 == 0
                        or not (
                            ink[p + offsets[i - 1]] or ink[p + offsets[(i + 1) % 8]]
                        )
                    )
                ]
                for p in alive
            }
    return {}


def _raster_chains(graph):
    """Compress skeleton between forks and terminals into oriented pixel chains."""
    nodes = {p: [] for p, neighbors in graph.items() if len(neighbors) != 2}
    if len(nodes) > 12000:
        return {}
    for start in nodes:
        for nxt in graph[start]:
            path = [start, nxt]
            while nxt not in nodes:
                a, b = graph[nxt]
                nxt = a if b == path[-2] else b
                path.append(nxt)
            nodes[start].append(path)

    return nodes


def _raster_path(points, tolerance):
    """Approximate the measured centerline with a bounded number of vertices."""
    keep = [points[0]]
    stack = [(0, len(points) - 1)]
    while stack and len(keep) + len(stack) <= 24:
        start, end = stack.pop()
        x, y = points[start]
        dx, dy = points[end][0] - x, points[end][1] - y
        limit = tolerance * math.hypot(dx, dy)
        split = None
        for i in range(start + 1, end):
            u, v = points[i]
            deviation = abs((u - x) * dy - (v - y) * dx)
            if deviation > limit:
                split, limit = i, deviation
        if split is None:
            keep.append(points[end])
        else:
            stack.extend(((split, end), (start, split)))
    return [] if stack else keep


def trace_raster(image, regions, *, crowded=False):
    """Trace continuous strokes between known regions. Boxes use normalized xyxy.

    A region has a unique string id, a box, and optionally bare=True for a
    tight text box. Each link reports unordered a/b IDs and a normalized path.
    An optional tip ID indicates a candidate filled arrowhead with taper evidence.
    Confidence ranks visual hints only. Missing paths do not imply disconnection.
    """
    width, height = image.size
    scale, stride = max(image.size), width + 2
    if (
        image.mode != "RGB"
        or scale > 5000
        or width * height > 16100000
        or min(image.size) < 32
        or not isinstance(regions, (list, tuple))
        or not 2 <= len(regions) <= 160
    ):
        return []
    boxes = {}
    bare = set()
    for region in regions:
        if not isinstance(region, dict):
            return []
        name, box = region.get("id"), region.get("box")
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 256
            or name in boxes
            or not isinstance(box, (list, tuple))
            or len(box) != 4
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            return []
        if region.get("bare") is True:
            bare.add(name)
        boxes[name] = tuple(round(v * d) for v, d in zip(box, image.size * 2))
    ink = _raster_ink(image, boxes, scale)
    if ink is None:
        return []
    nodes = _raster_chains(_raster_thin(ink.copy(), stride))

    def point(p):
        return p % stride - 0.5, p // stride - 0.5

    def heading(arm, local=False):
        x, y = point(arm[0])
        span = max(3, round(scale * 0.0035)) if local else max(8, round(scale * 0.016))
        u, v = point(arm[min(len(arm) - 1, span)])
        norm = math.hypot(u - x, v - y) or 1
        return (u - x) / norm, (v - y) / norm

    def endpoint(arm):
        # A terminal must face a unique nearby box. Never link nearest neighbors
        # solely by their positions or continue across blank space.
        x, y = point(arm[0])
        dx, dy = heading(arm)
        # Resolve ties using the physical terminal before checking the tangent.
        # On a divider, subpixel jitter in the last segment can favor either side.
        found = []
        for name, (left, top, right, bottom) in boxes.items():
            gap = math.hypot(max(left - x, 0, x - right), max(top - y, 0, y - bottom))
            if gap <= max(6, scale * 0.015):
                found.append((gap, name))
        if not found:
            return None
        found.sort()
        gap, name = found[0]
        reach = max(4, scale * (0.010 if name in bare else 0.008))
        if gap > reach or len(found) > 1 and found[1][0] - gap < reach * 0.5:
            return None
        left, top, right, bottom = boxes[name]
        u, v = x - dx * reach, y - dy * reach
        if left <= u <= right and top <= v <= bottom:
            return name, gap / reach
        return None

    def radius(p):
        # Compare the ink at a crossing with the strips approaching it.
        # A filled junction dot makes straight-through matching unsafe.
        x, y = p % stride, p // stride
        steps = (1, stride - 1, stride, stride + 1)
        limit = min(14, x, y, width + 1 - x, height + 1 - y)
        for d in range(1, limit + 1):
            if not all(ink[p + step * d] and ink[p - step * d] for step in steps):
                return d - 1
        return limit

    def straight_pairs(component):
        """Recover straight paths through a cluster of nearby crossings.

        Every leaf of this connected component must face a node, have
        one reciprocal collinear partner and continuous supporting ink.
        Reject unlabeled forks, ties, junction dots and bent approaches.
        """
        terminals = [nodes[p][0] for p in component if len(nodes[p]) == 1]
        if len(terminals) not in range(4, 25, 2) or len(component) > 200:
            return []
        sample = max(10, round(scale * 0.02))
        if min(map(len, terminals)) <= sample:
            return []
        labels = [endpoint(a) for a in terminals]
        if not all(labels):
            return []
        thickness = max(radius(a[sample]) for a in terminals)
        if any(
            radius(p) >= max(3, 2 * thickness + 1)
            for p in component
            if len(nodes[p]) > 2
        ):
            return []

        def supported(a, b):
            x, y = point(a[0])
            u, v = point(b[0])
            dx, dy = u - x, v - y
            length = math.hypot(dx, dy)
            if length < scale * 0.10:
                return False
            limit = max(2.5, scale * 0.0015) * length
            for s in (a, b):
                for p in s[:: max(1, len(s) // 24)]:
                    i, j = point(p)
                    if abs(dx * (j - y) - dy * (i - x)) > limit:
                        return False
            # Test the whole line along its major axis. Look sideways for
            # antialiasing, never ahead across a gap in the original ink.
            steps = int(max(abs(dx), abs(dy)))
            across = stride if abs(dx) >= abs(dy) else 1
            for k in range(1, steps):
                i = int(x + dx * k / steps) + 1
                j = int(y + dy * k / steps) + 1
                p = j * stride + i
                if not (ink[p] or ink[p - across] or ink[p + across]):
                    return False
            return True

        matches = [[] for _ in terminals]
        for i, a in enumerate(terminals):
            for j, b in enumerate(terminals[:i]):
                if supported(a, b):
                    matches[i].append(j)
                    matches[j].append(i)
        if any(len(options) != 1 for options in matches):
            return []
        return [
            (
                labels[i][0],
                labels[j][0],
                [point(terminals[i][0]), point(terminals[j][0])],
            )
            for i, (j,) in enumerate(matches)
            if i < j and labels[i][0] != labels[j][0]
        ]

    def follow(arm):
        # A thick X can thin to two short fork pixels. Collapse the bridge
        # locally while retaining its geometry in the outgoing path.
        choices = nodes[arm[-1]]
        incoming = next(a for a in choices if a[1] == arm[-2])
        others = [a for a in choices if a is not incoming]
        bridge = []
        if len(choices) == 3:
            short = [
                a
                for a in others
                if len(a) <= max(14, scale * 0.012)
                and len(nodes[a[-1]]) == 3
                and a[-1] != a[0]
            ]
            if len(short) == 1:
                bridge = short[0]
                others = [a for a in others if a is not bridge] + [
                    a for a in nodes[bridge[-1]] if a[1] != bridge[-2]
                ]

        def outgoing(a):
            return bridge[:-1] + a if bridge and a[0] == bridge[-1] else a

        # The wings of a filled triangle can skeletonize to short side spurs.
        # Permit a unique forward terminal with short *leaf* spurs only. Verify
        # the actual taper against unthinned ink before suggesting direction.
        # In a tight bundle a second four-way crossing or elbow can be
        # just a few pixels downstream. Estimate the tangent before that bend.
        directions = [heading(a, crowded) for a in [incoming] + others]
        if len(others) in (2, 3) and all(
            len(nodes[a[-1]]) == 1 and len(a) <= min(scale * 0.03, len(incoming) / 2)
            for a in others
        ):
            dx, dy = directions[0]
            forward = [
                a
                for a, (u, v) in zip(others, directions[1:])
                if dx * u + dy * v < -0.77
            ]
            if len(forward) == 1:
                return outgoing(forward[0]), True

        # Require a unique, reciprocal straight-through pairing for all arms.
        # T junctions and overlapping bundles remain unknown.
        if len(directions) != 4 or any(
            len(a) < 5 and not (crowded and len(a) >= 3 and len(nodes[a[-1]]) == 4)
            for a in others
        ):
            return None, False
        r = radius(bridge[len(bridge) // 2] if bridge else arm[-1])
        if r >= 3 and r > 2 * max(
            radius(a[min(len(a) - 1, max(10, round(scale * 0.016)))])
            for a in [incoming] + others
        ):
            return None, False
        joins = []
        for i, (dx, dy) in enumerate(directions):
            angles = sorted(
                (dx * u + dy * v, j) for j, (u, v) in enumerate(directions) if i != j
            )
            if angles[0][0] > -0.93 or angles[1][0] - angles[0][0] < 0.025:
                return None, False
            joins.append(angles[0][1])
        if any(joins[j] != i for i, j in enumerate(joins)):
            return None, False
        return outgoing(others[joins[0] - 1]), False

    def tapered(path):
        # Scan cross-sections from the candidate tip to a broad shoulder
        # and back down to a narrow shaft. Topology alone cannot imply a tip.
        end = path[::-1][: max(20, round(scale * 0.045))]
        dx, dy = heading(end)
        widths = []
        for p in end:
            x, y = p % stride, p // stride
            span = 1
            for sign in (-1, 1):
                for d in range(1, max(7, round(scale * 0.022))):
                    u, v = round(x - sign * dy * d), round(y + sign * dx * d)
                    if not (
                        1 <= u <= width and 1 <= v <= height and ink[v * stride + u]
                    ):
                        break
                    span += 1
            widths.append(span)
        peak = max(widths)
        i = widths.index(peak)
        return (
            2 <= i < len(widths) - 3
            and peak >= 5
            and min(widths[:2]) < peak * 0.75
            and max(widths[-3:]) < peak * 0.60
            and sum(widths[i // 2 : i]) >= (i - i // 2) * peak * 0.50
        )

    links = {}
    minimum = max(12, scale * 0.012)
    budget = 350000
    for arms in nodes.values():
        if len(arms) != 1 or len(arms[0]) < 5:
            continue
        arm = arms[0]
        source = endpoint(arm)
        if not source:
            continue
        path = [arm[0]]
        candidate_tip = False
        for crossings in range(13):
            budget -= len(arm)
            if budget < 0:
                return []
            path.extend(arm[1:])
            if len(nodes[arm[-1]]) == 1:
                break
            arm, candidate_tip = follow(arm)
            if arm is None:
                break
        else:
            continue
        if arm is None or len(path) < minimum:
            continue
        target = endpoint(path[::-1])
        if not target or target[0] == source[0]:
            continue
        points = _raster_path([point(p) for p in path], max(1.5, scale * 0.001))
        if not points or math.dist(points[0], points[-1]) < minimum:
            continue
        key = frozenset((source[0], target[0]))
        confidence = round(
            0.95 - 0.15 * max(source[1], target[1]) - 0.02 * crossings, 3
        )
        if key not in links or links[key]["confidence"] < confidence:
            links[key] = {
                "a": source[0],
                "b": target[0],
                "confidence": confidence,
                "path": [
                    [round(x / width, 6), round(y / height, 6)] for x, y in points
                ],
            }
            if candidate_tip and tapered(path):
                links[key]["tip"] = target[0]
        if len(links) >= 128:
            break
    # Shared pixels can make an X look like two T junctions. Use a
    # component-wide test only for paths that the local walk missed.
    remaining = set(nodes)
    while remaining and len(links) < 128:
        component = set()
        queue = [remaining.pop()]
        while queue:
            p = queue.pop()
            component.add(p)
            for arm in nodes[p]:
                if arm[-1] in remaining:
                    remaining.remove(arm[-1])
                    queue.append(arm[-1])
        for a, b, points in straight_pairs(sorted(component)):
            key = frozenset((a, b))
            if key not in links and len(links) < 128:
                links[key] = dict(
                    a=a,
                    b=b,
                    confidence=0.80,
                    path=[
                        [round(x / width, 6), round(y / height, 6)] for x, y in points
                    ],
                )
    return list(links.values())
