"""Independent English reading of the original pixels in disputed captions.

Only small local images are examined here. Do not build a word from the
other nodes, a dictionary or the edges. A proposed reading must explain
the letters in its own window, including the spacing of the characters.
See weights/NOTICE.txt for the recognizer and its alphabet.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import alternatives as alt
from .labels import dimension

WEIGHTS = Path(__file__).with_name("weights")


@lru_cache(maxsize=1)
def engine():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    return ort.InferenceSession(
        str(WEIGHTS / "english.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def cleaned(s):
    return "".join(t for t in s.lower() if t.isascii() and t.isalnum())


@lru_cache(maxsize=1)
def project():
    source = [""] + list((WEIGHTS / "english.txt").read_text(encoding="utf-8")) + [" "]
    chars, _ = alt.alphabet()
    proj = np.zeros((len(source), len(chars)), np.float32)
    for i, c in enumerate(source):
        key = cleaned(c)
        proj[i, chars.index(key) if key in chars else 0] = 1
    return proj


def measure(prob):
    vals = prob @ project()
    names = alt.alphabet()[0]
    ids = vals.argmax(axis=1)
    best = "".join(
        names[k] for j, k in enumerate(ids) if k and (not j or k != ids[j - 1])
    )
    return best, np.minimum(
        -np.log(np.maximum(vals, 1.0e-12) / vals.max(axis=1, keepdims=True)), 24.0
    )


def read(rgb, b):
    h = dimension(b)[1]
    x, y, u, v = b
    if not (0 <= x < u <= rgb.shape[1] and 0 <= y < v <= len(rgb) and 4 <= h <= 156):
        return []
    views = []
    # Borders can cut through the type or include text from another panel.
    # Test more than one aperture and a second sampling of narrow strokes.
    for px, py, xscale, blur in [
        (0.38, 0.26, 1.0, 0),
        (0.42, 0.37, 1.0, 0),
        (0.54, 0.40, 1.17, 0),
        (0.36, 0.26, 1.18, 0.065),
        (0.46, 0.45, 1.26, 0.041),
        (0.24, 0.18, 1.13, 0),
    ]:
        dx, dy = round(px * h), round(py * h)
        patch = rgb[max(0, y - dy) : v + dy, max(0, x - dx) : u + dx]
        width = min(958, max(30, round(48 * patch.shape[1] / patch.shape[0] * xscale)))
        z = cv2.resize(patch, (width, 48), interpolation=cv2.INTER_CUBIC)
        if blur:
            g = cv2.GaussianBlur(z, (0, 0), blur * 48)
            z = cv2.addWeighted(z, 1.55, g, -0.55, 0)
        views.append(z)
    data = np.zeros(
        (len(views), 3, 48, max(320, max(v.shape[1] for v in views))), np.float32
    )
    for k, v in enumerate(views):
        data[k, :, :, : v.shape[1]] = v[..., ::-1].transpose(2, 0, 1) / 127.5 - 1
    return [measure(p) for p in engine().run(None, {"x": data})[0]]


def supports(views, candidate):
    """Rerendering a lookalike is insufficient evidence of its spelling."""
    key = cleaned(candidate)
    if not views or len(key) < 5:
        return False
    votes = Counter(s for s, _ in views)
    strongest = max(votes.values())
    if votes[key] >= max(2, strongest):
        return True
    # A complete rival word is evidence against a single-character
    # substitution, even if most other characters agree. Do not silently
    # truncate a plausible plural, suffix or prefix.
    if strongest >= 4:
        return False
    for s, count in votes.items():
        if len(s) == len(key) + 1 and key in s and not votes[key]:
            return False
        if (
            not votes[key]
            and 2 * count >= len(views)
            and len(s) == len(key)
            and sum(a != b for a, b in zip(s, key)) == 1
        ):
            return False
    tests = alt.rank(views, [key])
    if not tests:
        return False
    score, _, match, penalty, same = tests[0]
    if same:
        return score < 1.40
    return (
        match >= 0.81 and penalty < 0.50 and penalty * len(key) < 6.5 and score < 1.25
    )


def verify(rgb, boxes, candidate):
    views = None
    for b in boxes:
        reading = read(rgb, b)
        if not reading:
            return False
        views = alt.join(views, reading) if views is not None else reading
    return supports(views, candidate)
