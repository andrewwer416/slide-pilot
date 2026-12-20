"""Check source pixels along and across a proposed solid connector."""

import cv2
import numpy as np


def runs(mask):
    turns = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return turns[::2], turns[1::2] - turns[::2]


def reasons(image, path, *, crossing=None):
    """Return reasons to abstain. Periodic gaps have their own validator."""
    if path["method"] == "dash sequence":
        return set()
    issues = set()
    caps = 0
    pts = np.asarray(path["path"]) * image.size - 0.5
    scale = max(image.size) / 1000
    rgb = np.asarray(image)
    for j, (a, b) in enumerate(zip(pts, pts[1:])):
        length = np.linalg.norm(b - a) / scale
        if length < 50:
            continue
        dx, dy = (b - a) / length
        extent = round(length)
        # Unroll each segment with lateral margins and enough space
        # beyond either end to see any caps concealed by masking.
        along = np.arange(-20, extent + 21)[:, None, None] * [dx, dy]
        side = np.arange(-18, 19)[:, None] * [-dy, dx]
        uv = (a + along + side).astype(np.float32)
        strip = cv2.remap(
            rgb, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.int16)
        left, right = strip[:, :5].mean(axis=1), strip[:, -5:].mean(axis=1)
        diff = np.abs(strip - ((left + right) / 2)[:, None]).max(2)
        center = diff[:, 16:21].max(1)
        inner = slice(20, 21 + extent)
        amplitude = np.median(center[inner])
        if amplitude < 30:
            continue
        cut = max(18, 0.33 * amplitude)
        seen = center > 0.42 * amplitude
        start, gaps = runs(~seen[inner])
        # An isolated light gap in the middle of an otherwise continuous
        # line should not be filled by a fit that spans both sides.
        for k, n in zip(start, gaps):
            if 10 < k < extent - n - 10 and n >= (
                2 if path["method"] == "line fit" else 3
            ):
                if (
                    crossing is None
                    or n > 6
                    or not crossing(strip, 20 + k + n // 2, amplitude)
                ):
                    issues.add("gap")

        # A lateral stroke contrasts with both banks along the tangent.
        def transverse(distance):
            backward = np.abs(strip - np.roll(strip, distance, axis=0))
            forward = np.abs(strip - np.roll(strip, -distance, axis=0))
            return np.minimum(backward, forward).max(2) > cut

        thick = cv2.dilate(transverse(5).astype("uint8"), np.ones((3, 1), np.uint8))
        left = thick[:, 8:15].mean(1)
        right = thick[:, 22:29].mean(1)
        # Compare near-axis offshoots at their actual intersection, even if
        # both have been rounded into a single skeleton junction.
        if crossing is not None and extent > 80 and len(pts) == 2:
            for sign, near, far in ((-1, left, right), (1, right, left)):
                starts, widths = runs(near[40:-40] > 0.45)
                for offset, size in zip(starts + 40, widths):
                    if size > 8:
                        continue
                    mid = offset + size // 2
                    if np.max(far[max(0, mid - 32) : mid + 33]) < 0.24 and not crossing(
                        strip, mid, amplitude, sign
                    ):
                        issues.add("unpaired spur")
                        break
        # An arm leaving a point on only one side is a branch. At a
        # crossing, even when oblique, a counterpart should pass nearby.
        if len(pts) == 2 and extent > 80:
            for side, near, far in ((-1, left, right), (1, right, left)):
                starts, widths = runs(near[40:-40] > 0.8)
                for k, w in zip(starts + 40, widths):
                    point = k + w // 2
                    if any(
                        np.max(far[h - 10 : h + 11]) < 0.28 for h in range(k, k + w)
                    ) and (
                        crossing is None or not crossing(strip, point, amplitude, side)
                    ):
                        issues.add("branch")
                        break
            # Check for a jump between parallel lines in an otherwise
            # straight fit. Compare the lateral ink centroid on either side.
            core = diff[:, 14:23]
            weight = np.maximum(0, core - 0.3 * amplitude)
            centers = weight @ np.arange(-4, 5) / np.maximum(1, weight.sum(axis=1))
            stable = np.median(
                np.lib.stride_tricks.sliding_window_view(centers, 7), axis=1
            )
            shift = np.abs(stable[10:] - stable[:-10])
            if path["method"] == "line fit" and np.any(shift[40:-40] > 3.1):
                issues.add("lateral jump")
        st, _ = runs(((left > 0.43) | (right > 0.43))[31 : extent + 10])
        if len(st) >= 3 and np.ptp(np.diff(st)) / np.median(np.diff(st)) < 0.7:
            issues.add("ticks")
        for k, sgn in ((20, 1), (extent + 20, -1)):
            if (sgn == 1 and j != 0) or (sgn == -1 and j != len(pts) - 2):
                continue
            if np.mean(seen[k + sgn * np.arange(3, 9)]) < 0.48:
                issues.add("end")
            m = k + sgn * np.arange(3, 13)
            if np.any((left[m] > 0.71) & (right[m] > 0.71)):
                caps += 1
        # A junction dot fills a patch. Two crossing strokes leave
        # background in all four quadrants. Include internal elbows.
        widths = transverse(14)[:, 13:24].sum(1)
        lo = 40 if j == 0 else 10
        hi = extent if j == len(pts) - 2 else extent + 30
        _, sz = runs((widths >= 8)[lo:hi])
        if any(sz >= 7):
            issues.add("disk")
    if caps == 2 and len(pts) == 2:
        issues.add("caps")
    return issues
