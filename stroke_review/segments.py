"""Evidence-driven continuous stroke candidates independent of page layout."""

import cv2
import numpy as np


def length(p):
    return float(np.hypot(*p))


def residual(img, boxes):
    mask = cv2.absdiff(img, cv2.medianBlur(img, 7)).max(axis=-1)
    for box in boxes:
        x, y, u, v = np.rint(box).astype(int)
        mask[max(0, y - 3) : v + 4, max(0, x - 3) : u + 4] = 0
    return (mask >= 16).astype(np.uint8)


def segments(mask):
    h, w = mask.shape
    if np.mean(mask) > 0.10:
        return []
    k = np.ones((3, 3), np.uint8)
    lines = cv2.HoughLinesP(
        cv2.dilate(mask, k), 1, np.pi / 1440, 48, minLineLength=44, maxLineGap=5
    )
    if lines is None:
        return []
    lines = sorted(lines.reshape(-1, 2, 2), key=lambda v: -length(v[0] - v[1]))
    accepted = []
    for a, b in lines[:160]:
        axis = (b - a) / length(b - a)
        cross = np.array([axis[1], -axis[0]])
        # Test local support in a thin strip, refit on the observed stroke centers.
        t = np.arange(-100, length(b - a) + 101)
        xy = a + t[:, None, None] * axis + np.arange(-3, 4)[:, None] * cross
        x, y = np.rint(xy).astype(int).T
        hits = (
            mask[y.clip(0, h - 1), x.clip(0, w - 1)]
            * (x >= 0)
            * (y >= 0)
            * (x < w)
            * (y < h)
        )
        idx = np.where(np.any(hits, axis=0))[0]
        if len(idx) < 38:
            continue
        run = max(np.split(idx, np.where(np.diff(idx) > 5)[0] + 1), key=len)
        if len(run) < max(36, 0.85 * length(b - a)) or len(run) < 0.91 * (
            run[-1] - run[0]
        ):
            continue
        d = (hits[:, run].T @ np.arange(-3, 4)) / hits[:, run].sum(axis=0)
        shift = np.polyfit(t[run], d, 1)
        if np.std(d - np.polyval(shift, t[run])) > 1.4:
            continue
        lo, hi = t[run[0]], t[run[-1]]
        a, b = [a + axis * i + cross * np.polyval(shift, i) for i in (lo, hi)]
        repeated = False
        for p, q in accepted:
            along = (q - p) / length(q - p)
            side = np.array([along[1], -along[0]])
            if (
                max(abs((a - p) @ side), abs((b - p) @ side)) < 4
                and max((a - p) @ along, (b - p) @ along) < length(q - p) + 14
                and min((a - p) @ along, (b - p) @ along) > -14
            ):
                repeated = True
                break
        if not repeated:
            accepted.append((a, b))
    return accepted


def attach(a, b, boxes):
    axis = (a - b) / length(a - b)
    near = []
    for idx, box in enumerate(boxes):
        pin = a.clip(box[:2], box[2:])
        dist = length(a - pin)
        if dist > 15 or (pin - a) @ axis < dist * 0.5:
            continue
        near.append((idx, pin))
    return near[0] if len(near) == 1 else None


def find(image, nodes):
    nodes = [n for n in nodes if not n.get("nested_in")]
    if not 2 <= len(nodes) <= 75:
        return []
    numeric = sum(
        (n.get("preferred") or n.get("label", "")).strip().strip("$%,.").isdigit()
        for n in nodes
    )
    if numeric >= 4 and numeric * 3 >= len(nodes):
        return []
    image = np.asarray(image.convert("RGB"))
    h, w = image.shape[:2]
    if max(w, h) != 1000:
        image = cv2.resize(
            image,
            tuple(max(1, round(1000 * v / max(w, h))) for v in (w, h)),
            interpolation=cv2.INTER_AREA,
        )
    dims = np.array(image.shape[:2][::-1])
    # OCR sometimes clips the last glyph together with a suspected head.
    # Fit the stroke outside the whole text strip in this independent pass.
    boxes = np.array(
        [n.get("strip", n["box"]) if n.get("bare") else n["box"] for n in nodes]
    ) * np.tile(dims, 2)
    mask = residual(image, boxes)
    seg = segments(mask)
    if len(seg) > 48:
        return []
    out = {}
    legs = []
    for a, b in seg:
        legs.extend([(a, b), (b, a)])

    def ambiguous(i):
        p, q = legs[i]
        u = (q - p) / length(q - p)
        for j, (x, y) in enumerate(legs):
            if i // 2 == j // 2:
                continue
            side = np.array([u[1], -u[0]])
            if abs(side @ (x - y)) < 0.3 * length(x - y):
                continue
            # A T touching a long segment could disguise two overlapping
            # connectors. Full crossings can continue straight.
            if abs(side @ (x - p)) < 8 and 16 < (x - p) @ u < length(q - p) - 16:
                return True
        return False

    blocked = {i // 2 for i in range(0, len(legs), 2) if ambiguous(i)}
    ends = [attach(a, b, boxes) for a, b in legs]

    def explore(start, idx, path, seen):
        if idx // 2 in blocked:
            return
        p, q = legs[idx]
        if ends[idx ^ 1]:
            finish, terminal = ends[idx ^ 1]
            # A transient ray near a stroke bend can hit a blank frame.
            if any(
                "preferred" in n and not n["preferred"]
                for n in (nodes[start], nodes[finish])
            ):
                return
            if finish > start:
                pair = (start, finish)
                out.setdefault(
                    pair,
                    dict(
                        a=nodes[start]["id"],
                        b=nodes[finish]["id"],
                        path=(np.array(path + [terminal]) / dims).tolist(),
                    ),
                )
            return
        if len(path) >= 5:
            return
        following = []
        for j, (x, y) in enumerate(legs):
            if j // 2 in seen or ends[j]:
                continue
            gap = length(x - q)
            if gap > 27:
                continue
            if (y - x) @ (q - p) < -0.4 * length(y - x) * length(q - p):
                continue
            if gap > 4 and abs((y - x) @ (q - p)) > 0.95 * length(y - x) * length(
                q - p
            ):
                pixels = (
                    np.rint(np.linspace(q, x, int(gap) + 1))
                    .astype(int)
                    .clip(0, dims - 1)
                )
                if (
                    np.mean(
                        cv2.dilate(mask, np.ones((3, 3), np.uint8))[
                            pixels[:, 1], pixels[:, 0]
                        ]
                    )
                    < 0.65
                ):
                    continue
            cos = (y - x) @ (q - p) / (length(y - x) * length(q - p))
            if abs(cos) < 0.95:
                u = (q - p) / length(q - p)
                v = (y - x) / length(y - x)
                t, s = np.linalg.solve(np.stack((u, -v), axis=1), x - q)
                if max(abs(t), abs(s)) > 25 or t > 6 or s < -6:
                    continue
                joint = q + t * u
                if np.any((joint < 0) | (joint >= dims)):
                    continue
            else:
                joint = None
            following.append((j, x, joint))
        if len(following) == 1:
            j, x, joint = following[0]
            explore(
                start, j, path + ([q, x] if joint is None else [joint]), seen | {j // 2}
            )

    for i, end in enumerate(ends):
        if end:
            explore(end[0], i, [end[1]], {i // 2})
    return list(out.values())
