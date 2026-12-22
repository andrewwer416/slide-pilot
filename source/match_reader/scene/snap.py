"""Locate independently visible sites and adjust imprecise grounding to the page."""

from collections import namedtuple

import cv2
import numpy as np

from match_reader import frames

Surface = namedtuple("Surface", "box kind meter")


def planes(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(rgb, 52, 107)
    yield cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), 1
    yield cv2.compare(gray, 197, cv2.CMP_LT), 0
    # Repeated colored items often attach to lines of the same color.
    for m in [
        cv2.compare(gray, 158, cv2.CMP_LT),
        cv2.compare(gray, 214, cv2.CMP_LT),
        cv2.compare(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1], 58, cv2.CMP_GT),
    ]:
        yield (
            cv2.morphologyEx(
                m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            ),
            2,
        )


def outlines(rgb):
    for plane, mode in planes(rgb):
        contours, _ = cv2.findContours(plane, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 27000:
            continue
        for contour in contours:
            x_left, t, w, h = cv2.boundingRect(contour)
            if (
                min(w, h) < 13
                or w * h > plane.size * 0.20
                or max(w, h) > 7 * min(w, h)
                or min(x_left, t) < 2
            ):
                continue
            ratio = cv2.contourArea(contour) / ((w - 1) * (h - 1))
            if not 0.42 < ratio < 1.04:
                continue
            hull = cv2.convexHull(contour)
            fullness = cv2.contourArea(hull) / ((w - 1) * (h - 1))
            if ratio < fullness * 0.87:
                continue
            box = x_left, t, x_left + w - 1, t + h - 1
            if fullness > 0.929 and w * h > 1320:
                yield Surface(box, "panel", 0.77 + min(0.22, max(0, ratio - 0.86)))
            if 0.711 < fullness < 0.853 and max(w, h) < 2.25 * min(w, h):
                xy = (
                    2 * (hull[:, 0] - np.array([x_left, t])) / np.array([w - 1, h - 1])
                    - 1
                )
                er = abs(np.linalg.norm(xy, axis=1) - 1)
                if np.median(er) < 0.064 and np.max(er) < 0.205:
                    yield Surface(box, "oval", 0.958 - 2 * np.median(er) - 0.035 * mode)
            if 0.46 < fullness < 0.56 and min(w, h) > 46:
                p = cv2.approxPolyDP(hull, 0.034 * min(w, h), True)
                if len(p) == 4:
                    yield Surface(box, "diamond", 0.85)


def site_map(rgb, photos=False):
    out = list(outlines(rgb))
    if photos:
        for f in frames.rectangles(rgb, []):
            out.append(Surface(tuple(f["box"]), "panel", min(f["border"] + 0.21, 0.98)))
    if len(out) > 1500:
        return []
    return out


def sidefit(rgb, box):
    # A photograph touching a line can give the enclosing contour
    # a tail. Search for the long straight transition itself.
    x, y, r, b = box
    result = []
    for axis, v, a, z, span in [
        (0, x, y, b, r - x),
        (1, y, x, r, b - y),
        (0, r, y, b, r - x),
        (1, b, x, r, b - y),
    ]:
        start = max(2, v - max(4, int(span * 0.13)))
        stop = min(rgb.shape[1 - axis] - 2, v + max(4, int(span * 0.13)) + 1)
        if stop <= start:
            return box
        p = max(1, int((z - a) * 0.08))
        mat = rgb if axis == 0 else rgb.transpose(1, 0, 2)
        area = mat[a + p : z - p, start - 2 : stop + 2].astype(np.int16)
        if not area.size:
            return box
        val = np.max(abs(area[:, 1:-3] - area[:, 2:-2]), axis=2)
        inout = np.max(abs(area[:, :-4] - area[:, 3:-1]), axis=2)
        q = np.mean(np.minimum(val / 62, 1) + 0.46 * np.minimum(inout / 90, 1), axis=0)
        score = q - 0.002 * np.abs(np.arange(start, stop) - v)
        sel = np.argmax(score)
        result.append(start + int(sel) if score[sel] > 0.51 else v)
    return result


def smooth(boxes, options, rgb=None):
    if not options:
        return boxes
    loc = np.array([e.box for e in options], float)
    meter = np.array([e.meter for e in options])
    result = []
    for b in boxes:
        x, y, r, t = b
        extent = np.array([max(17, r - x), max(17, t - y)] * 2)
        delta = abs(loc - b)
        fraction = delta / extent
        candidates = np.where((delta <= np.maximum(5.2, 0.18 * extent)).all(axis=1))[0]
        if len(candidates) == 0:
            result.append(list(b))
            continue
        score = meter - 0.84 * fraction.max(axis=1) - 0.35 * fraction.mean(axis=1)
        top = candidates[np.argmax(score[candidates])]
        if score[top] < 0.53:
            result.append(list(b))
            continue
        close = np.amax(abs(loc - loc[top]), axis=1) <= max(4.1, 0.047 * extent.min())
        measured = np.rint(np.median(loc[close], axis=0)).astype(int)
        if options[top].kind == "oval" and extent.min() < 50:
            measured += np.array([-1, -1, 1, 1])
        if options[top].kind == "panel" and rgb is not None:
            measured = np.array(sidefit(rgb, measured))
        if any(measured[:2] < 0):
            result.append(list(b))
            continue
        result.append(measured.tolist())
    return result
