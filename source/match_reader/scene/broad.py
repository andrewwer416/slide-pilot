"""Use the observed outline to test even a shaft with text on top."""

from math import dist

import cv2
import numpy as np

from match_reader import block_arrows

from . import mesh


def colors(rgb):
    sm = rgb[::5, ::5]
    q = sm.astype(np.int32) // 16
    values = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
    freq = np.bincount(values.ravel())
    seen = []
    for i in np.argsort(-freq)[:13]:
        if freq[i] < 95:
            break
        color = np.median(sm[values == i], axis=0).astype(np.int16)
        if any(np.max(abs(color - present)) < 29 for present in seen):
            continue
        seen.append(color)
        yield color


def endpoint(p, boxes, rounds, width):
    near = sorted(mesh.near(p, boxes, rounds))
    if not near or near[0][0] > min(26, width * 0.54):
        return
    if len(near) > 1 and near[1][0] < near[0][0] + width * 0.7:
        return
    return near[0]


def candidates(rgb, boxes, rounds, red):
    mask = mesh.mark(rgb.shape, boxes, rounds, 2)
    for color in colors(rgb):
        if red and color[0] < max(color[1:]) + 35:
            continue
        zone = cv2.inRange(
            rgb,
            (color - 22).clip(0, 255).astype("uint8"),
            (color + 22).clip(0, 255).astype("uint8"),
        )
        zone[mask == 1] = 0
        contours, _ = cv2.findContours(zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 1500:
                continue
            length = cv2.arcLength(c, True)
            for tol in (0.017, 0.011, 0.023):
                corners = cv2.approxPolyDP(c, length * tol, True)[:, 0].astype(float)
                arrow = block_arrows.pointing(corners)
                if arrow is None:
                    continue
                p, q, w, _ = arrow
                start = endpoint(p, boxes, rounds, w)
                end = endpoint(q, boxes, rounds, w)
                if start is None or end is None or start[1] == end[1]:
                    continue
                # A hole in the middle is only acceptable where at least one
                # parallel lane still supports the whole length of the shaft.
                v = (q - p) / dist(p, q)
                a = np.linspace(p, q, round(dist(p, q)))[3:-4]
                pts = np.rint(
                    a[:, None]
                    + np.outer(np.linspace(-0.37 * w, 0.37 * w, 13), [-v[1], v[0]])
                ).astype(np.int32)
                ink = (
                    zone[
                        pts[:, :, 1].clip(0, zone.shape[0] - 1),
                        pts[:, :, 0].clip(0, zone.shape[1] - 1),
                    ]
                    > 0
                )
                if ink.mean() < 0.62 or np.min(ink.sum(axis=1)) < 1:
                    continue
                yield dict(
                    i=start[1],
                    j=end[1],
                    path=np.rint([p, q]).astype(int).tolist(),
                    method="broad",
                    spacing=[round(start[0], 1), round(end[0], 1)],
                    width=round(w, 1),
                    rate=round(float(ink.mean()), 3),
                )
                break
