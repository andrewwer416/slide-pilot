"""Independent glyph evidence for hard-to-read names and punctuation."""

import unicodedata
from pathlib import Path

import cv2
import numpy as np

from .ink import _session

SYMBOLS = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&'()*+,-./:;=?@[]_{}<>|~°ºª‘’–—•·½¼¾×±‰£€¥"
LATIN = "áàâäåãæçéèêëëíìîïñóòôöõøœúùûüýÿšžßāēīōūčřłń"
ALPHABET = "".join(dict.fromkeys(SYMBOLS + LATIN + LATIN.upper()))
HEIGHT = 40


def clean(word):
    return unicodedata.normalize(
        "NFC", "".join(s for s in word if unicodedata.category(s) != "Cf")
    ).strip()


def signal(gray):
    """Absolute contrast against the local paper color."""
    h, w = gray.shape
    edge = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    bg = np.median(edge)
    if abs(np.median(gray) - bg) > 35:
        bg = np.median(gray)
    a = np.abs(gray.astype(np.float32) - bg)
    strength = max(26, float(np.percentile(a, 96)))
    return (a * (235.0 / strength)).clip(0, 255).astype(np.uint8)


def letterbox(g):
    w = max(4, min(556, round(HEIGHT * g.shape[1] / g.shape[0])))
    scaled = cv2.resize(
        g,
        (w, HEIGHT),
        interpolation=cv2.INTER_AREA if g.shape[0] > HEIGHT else cv2.INTER_CUBIC,
    )
    return signal(scaled)


def glyph_chip(rgb, b):
    x, y, r, u = b
    h = u - y
    y = max(0, y - round(0.31 * h))
    u = min(rgb.shape[0], u + round(0.31 * h))
    x = max(0, x - round(0.32 * h))
    r = min(rgb.shape[1], r + round(0.32 * h))
    return letterbox(cv2.cvtColor(rgb[y:u, x:r], cv2.COLOR_RGB2GRAY))


def greedy(probs):
    last = 0
    out = []
    confidence = []
    for k, p in zip(probs.argmax(axis=-1), probs.max(axis=-1)):
        if k and k != last:
            out.append(ALPHABET[k - 1])
            confidence.append(float(p))
        elif k and k == last:
            confidence[-1] = max(confidence[-1], float(p))
        last = k
    return "".join(out).strip(), confidence


def probabilities(inputs, model=None, threads=2):
    if model is None:
        model = Path(__file__).with_name("weights") / "glyphs.onnx"
    if not inputs:
        return []
    session = _session(str(model), threads)
    W = (max(a.shape[1] for a in inputs) + 31) // 16 * 16
    images = np.zeros((len(inputs), 1, HEIGHT, W), np.float32)
    for i, a in enumerate(inputs):
        images[i, 0, :, : a.shape[1]] = a
    y = session.run(None, {"glyphs": images / 255.0})[0]
    p = np.exp(y - y.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return p


def glyphs(inputs, model=None, threads=2):
    return [greedy(q) for q in probabilities(inputs, model, threads)]


def _fold(s):
    return "".join(clean(s).casefold().split())


def choose_word(entry, other_spellings=()):
    """Keep the visual reading, except where a second observation resolves a glyph."""
    if entry.get("kind") == "native" or not entry.get("tool"):
        return entry["text"]
    candidate = clean(entry["tool"])
    current = entry["text"]
    q = _fold(candidate)
    p = _fold(current)
    scores = entry.get("confidence") or [0.0]
    if not q or p == q:
        return current
    refs = (entry.get("ref", ""), *other_spellings)
    for witness in refs:
        if _fold(witness) == q and min(scores) > 0.52:
            return clean(witness)
    # Two readings can bracket the count of a repeated glyph. Accept
    # the intermediate count only with independent pixel confirmation.
    if min(scores) > 0.90:

        def one_extra(longer, shorter):
            return any(
                longer[i] == longer[i - 1] and longer[:i] + longer[i + 1 :] == shorter
                for i in range(1, len(longer))
            )

        for witness in refs:
            a, b = sorted([_fold(witness), p], key=len)
            if (
                len(a) + 1 == len(q) == len(b) - 1
                and one_extra(b, q)
                and one_extra(q, a)
            ):
                return candidate
    if len(q) != len(p) or len("".join(candidate.split())) != len(q):
        return current
    changes = [i for i, (a, b) in enumerate(zip(p, q)) if a != b]
    groups = ["0o", "º°", "'’‘ʼ", "‐-–—"]
    if len(changes) > 2:
        return current
    compact = [(ch, score) for ch, score in zip(candidate, scores) if not ch.isspace()]
    if len(compact) != len(q):
        return current
    # Protect numbers agreed by the overview and the enlarged crop.
    # A number can start with zero. Keep alphanumeric tokens such as
    # chemical formulas eligible for the glyph check.
    numeric = set()
    offset = 0
    for part in current.split():
        word = _fold(part)
        if len(word) >= 2 and word.isdecimal():
            numeric.update(range(offset, offset + len(word)))
        offset += len(word)
    for i in changes:
        if (
            p[i] == "0"
            and q[i] == "o"
            and (
                i in numeric
                or (
                    0 < i < len(p) - 1 and p[i - 1].isdecimal() and p[i + 1].isdecimal()
                )
            )
            and (i in numeric or compact[i][1] < 0.95)
            and any(_fold(v) == p for v in refs)
        ):
            return current
        if not any(p[i] in g and q[i] in g for g in groups) or compact[i][1] < 0.67:
            return current
    idx = 0
    parts = []
    for ch in current:
        if ch.isspace():
            parts.append(ch)
            continue
        if idx in changes:
            ch = compact[idx][0]
        parts.append(ch)
        idx += 1
    return "".join(parts)


def corroborate(labels, readings):
    """Rescue a skipped or misaligned grid cell using two independent views.

    This stage never creates a box from prose. A legible run of foreground
    glyphs has to agree with one of the model's page-scale observations.
    """
    words = {
        _fold(s): clean(s)
        for groups in readings
        for group in groups
        for s in group
        if s
    }
    out = []
    for r in labels:
        v = r.get("tool", "")
        conf = r.get("confidence") or [0.0]
        key = _fold(v)
        if (
            r["kind"] == "visual"
            and len(key) >= 2
            and key in words
            and min(conf) > 0.63
            and _fold(r.get("text", "")) not in words
        ):
            r = dict(r, transcription=r.get("text", ""), text=words[key])
        if r.get("text"):
            out.append(r)
    return out
