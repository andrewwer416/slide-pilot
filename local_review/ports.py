"""Match locally fitted strokes starting at opposite face contacts."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


def runs(x):
    turns = np.flatnonzero(np.diff(np.r_[False, x, False]))
    return zip(turns[::2], turns[1::2])


def length(u):
    return np.hypot(*u)


@dataclass
class Port:
    label: str
    pin: np.ndarray
    direction: np.ndarray
    end: np.ndarray
    ink: np.ndarray
    width: float


class Map:
    def __init__(self, image, nodes):
        scale = 1000 / max(image.size)
        self.size = np.rint(np.asarray(image.size) * scale).astype(int)
        self.rgb = cv2.resize(
            np.asarray(image), self.size, interpolation=cv2.INTER_AREA
        )
        self.bg = cv2.medianBlur(self.rgb, 9)
        self.power = cv2.absdiff(self.bg, self.rgb).max(axis=2)
        self.power = np.minimum(self.power, 100)
        self.nodes = {n["id"]: n for n in nodes}
        self.boxes = {
            k: np.asarray(n["box"]) * np.tile(self.size, 2) - 0.5
            for k, n in self.nodes.items()
        }

    def sample(self, points):
        x, y = np.rint(points).astype(np.int32).clip(0, self.size - 1).T
        return self.power[y, x].T

    def ports(self):
        for label, box in self.boxes.items():
            n = self.nodes[label]
            if n.get("nested_in") or not n.get("preferred"):
                continue
            for d in (0, 1):
                lo, hi = np.rint(box[[1 - d, 3 - d]]).astype(int)
                if hi - lo < 7:
                    continue
                for sign in (-1, 1):
                    pos = box[d + 1 + sign]
                    if not 2 < pos + sign * 14 < self.size[d] - 3:
                        continue
                    center = np.array([pos, (lo + hi) * 0.5])[:: 1 - 2 * d]
                    normal = np.array([sign, 0.0])[:: 1 - 2 * d]
                    if (
                        self.sample(
                            center
                            + normal * np.arange(4, 12)[:, None, None]
                            + normal[::-1] * np.arange(-2, 3)[:, None]
                        ).max()
                        >= 38
                    ):
                        port = self.extend(label, center, normal, d)
                        if port is not None:
                            yield port
                    if not 2 < pos + sign * 24 < self.size[d] - 3:
                        continue
                    first, second = 6, 20
                    left = max(0, lo - 38)
                    right = min(self.size[1 - d], hi + 38)
                    powered = self.power if d else self.power.T
                    lines = []
                    for distance in (first, second):
                        row = round(pos + sign * distance)
                        # Narrow, relatively clean contacts on both sides.
                        v = powered[row - 1 : row + 2, left:right].max(0)
                        centers = [
                            np.average(np.arange(a, b), weights=v[a:b]) + left
                            for a, b in runs(v >= 25)
                            if b - a <= 9 and max(v[a:b]) > 39
                        ]
                        lines.append(centers)
                    for p in lines[0]:
                        if p < lo - 8 or p > hi + 8:
                            continue
                        for q in lines[1]:
                            if abs(p - q) > 26:
                                continue
                            slope = (q - p) / (second - first)
                            y = p - first * slope
                            if not lo + 1 < y < hi - 1:
                                continue
                            pin = np.array([pos, y])[:: 1 - 2 * d]
                            delta = np.array([sign, slope])[:: 1 - 2 * d]
                            port = self.extend(label, pin, delta / length(delta), d)
                            if port is not None:
                                yield port

    def extend(self, label, pin, delta, d):
        # Recenter against local ink. Increase reach only after a compact
        # fit at the previous distance.
        transverse = np.arange(-3, 4)
        active = 24
        first = True
        for step in (26, 75, 240, 1200):
            side = np.array([-delta[1], delta[0]])
            span = np.arange(0, step + 1)
            grid = pin + span[:, None, None] * delta + transverse[:, None] * side
            support = self.sample(grid)
            seen = support.max(1) >= 23
            if first and (np.mean(seen[3:]) < 0.42 or not seen[2:10].any()):
                return
            last = np.flatnonzero(
                ~np.convolve(seen[3:], np.ones(10), mode="valid").astype(bool)
            )
            limit = last[0] + 3 if last.size else step + 1
            loc = np.flatnonzero(seen & (span >= 4) & (span < limit))
            if len(loc) < 8 or loc[-1] < 12:
                return
            weight = np.maximum(0, support[loc].astype(float) - 17)
            shifts = weight @ transverse / weight.sum(axis=1)
            slope, bias = np.polyfit(loc, shifts, 1)
            if first and np.std(shifts - slope * loc - bias) > 1.25:
                return
            if (
                abs(delta[1 - d]) < 0.035
                and np.percentile(abs(shifts - np.median(shifts)), 75) < 1
            ):
                slope = -delta[1 - d] / side[1 - d]
                bias = np.median(shifts - slope * loc)

            unit = delta + slope * side
            k = bias * side[d] / unit[d]
            pin = pin + bias * side - k * unit
            delta = unit / length(unit)
            active = loc[-1]
            first = False
            if active < step - 9:
                break
        box = self.boxes[label]
        if not box[1 - d] < pin[1 - d] < box[3 - d]:
            return
        pts = grid[loc, support[loc].argmax(1)]
        x, y = np.rint(pts).astype(int).clip(0, self.size - 1).T
        strength = self.power[y, x]
        color = self.rgb[y, x]
        ink = np.median(color[strength >= np.median(strength)], axis=0)
        width = np.median((support[loc] >= 23).sum(axis=1))
        if width > 5 or np.median(strength) < 36:
            return
        if np.mean(np.max(abs(color - ink), 1) < 65) < 0.56:
            return
        return Port(label, pin, delta, pin + delta * active, ink, width)

    def segment(self, a, b):
        diff = b - a
        size = length(diff)
        if size < 10:
            return
        tangent = diff / size
        side = np.array([-tangent[1], tangent[0]])
        points = (
            a
            + np.arange(1, round(size))[:, None, None] * tangent
            + np.arange(-2, 3)[:, None] * side
        )
        power = self.sample(points)
        ok = power.max(1) > 22
        if ok.mean() < 0.47 or max((y - x for x, y in runs(~ok)), default=0) > 11:
            return
        best = points[ok, power[ok].argmax(1)]
        x, y = np.rint(best).astype(int).clip(0, self.size - 1).T
        return np.median(
            self.rgb[y, x][self.power[y, x] >= np.median(self.power[y, x])], axis=0
        )

    def supported(self, path):
        # Recheck both fitted arms, including any adjustment at a bend.
        # A short, shared trunk can connect two unrelated side arms.
        if len(path) == 4 and length(path[1] - path[2]) < 32:
            return False
        shades = [self.segment(p, q) for p, q in zip(path, path[1:])]
        if any(ink is None for ink in shades) or np.ptp(shades, axis=0).max() > 70:
            return False
        for x, y in np.rint(path[1:-1]).astype(int):
            if not (6 <= x < self.size[0] - 6 and 6 <= y < self.size[1] - 6):
                return False
            # A fat disk does not encode a one-to-one elbow.
            patch = self.rgb[y - 4 : y + 5, x - 4 : x + 5].astype(float)
            if (abs(patch - patch[4, 4]).max(2) < 24).mean() > 0.92:
                return False
        return True

    def eligible(self, port):
        # A text strip in a diagram of framed objects may be an annotation
        # over the stroke. Require central attachment and a level baseline.
        n = self.nodes[port.label]
        if not n.get("bare"):
            return True
        box = self.boxes[port.label]
        width = box[2:] - box[:2]
        if min(width) < 5:
            return False
        displacement = abs((port.pin - (box[:2] + width / 2)) / width)
        if min(displacement) > 0.2:
            return False
        if n.get("quad"):
            dx, dy = (np.asarray(n["quad"][1]) - n["quad"][0]) * self.size
            if abs(dy) > 0.05 * abs(dx):
                return False
        return True

    def between(self, a, b):
        if a.label == b.label or length(a.pin - b.pin) < 45:
            return
        if abs(a.ink - b.ink).max() > 61:
            return
        if bool(self.nodes[a.label].get("bare")) != bool(
            self.nodes[b.label].get("bare")
        ):
            if not self.eligible(a) or not self.eligible(b):
                return
        color = (a.ink + b.ink) / 2
        # Direct strokes are covered by the existing reader. A straight
        # ruler or an axis crossing can satisfy a port test at both ends.
        # Require evidence for every interior bend in this supplement.

        if length(a.end - b.end) < 10 and a.direction @ b.direction < 0.6:
            u, v = a.direction, b.direction
            if abs(u @ v) < 0.92:
                t, s = np.linalg.solve(np.stack((u, -v), axis=1), b.pin - a.pin)
                j = a.pin + t * u
                if min(t, s) > 10 and max(length(j - a.end), length(j - b.end)) < 8:
                    yield [a.pin, j, b.pin]
        if length(a.end - b.end) > 12:
            dx = b.end - a.end
            v = dx / length(dx)
            if max(abs(a.direction @ v), abs(b.direction @ v)) <= 0.88:
                ink = self.segment(a.end, b.end)
                if ink is not None and abs(ink - color).max() < 56:
                    yield [a.pin, a.end, b.end, b.pin]
                    return
            if abs(a.direction @ b.direction) > 0.985 and min(abs(a.direction)) < 0.025:
                k = abs(a.direction).argmax()
                if abs(dx[k]) < 22:
                    for z in (a.end[k], b.end[k]):
                        p = a.end.copy()
                        q = b.end.copy()
                        p[k] = q[k] = z
                        ink = self.segment(p, q)
                        if ink is not None and abs(ink - color).max() < 56:
                            yield [a.pin, p, q, b.pin]
                            return
            if abs(a.direction @ b.direction) < 0.04 and min(abs(a.direction)) < 0.025:
                j = a.end.copy()
                k = abs(a.direction).argmax()
                j[1 - k] = b.end[1 - k]
                inks = [self.segment(a.end, j), self.segment(j, b.end)]
                if all(i is not None and abs(i - color).max() < 56 for i in inks):
                    yield [a.pin, a.end, j, b.end, b.pin]
            return


def find(image, nodes):
    if (
        not 2 <= len(nodes) <= 96
        or image.mode != "RGB"
        or min(image.size) < 64
        or max(image.size) > 2000
    ):
        return []
    m = Map(image, nodes)
    ports = []
    for port in m.ports():
        if any(
            p.label == port.label
            and length(p.pin - port.pin) < 3
            and length(p.end - port.end) < 6
            for p in ports
        ):
            continue
        ports.append(port)
        if len(ports) > 96:
            return []
    out = {}
    for a, b in combinations(ports, 2):
        for path in m.between(a, b):
            if not m.supported(path):
                continue
            pts = np.array(path) + 0.5
            if not np.all((pts >= 0) & (pts <= m.size)):
                continue
            out.setdefault(
                frozenset((a.label, b.label)),
                dict(a=a.label, b=b.label, path=(pts / m.size).tolist()),
            )
    return list(out.values())
