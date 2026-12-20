"""Cross-check captions at the geometry of their detected baselines."""

import os
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from photo_review.review import engine, read_captions
from slide_core import normalized_phrase


def require_verifier():
    """Open a local English OCR engine or explain which prerequisite failed."""
    try:
        import tesserocr
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Cannot import tesserocr. Install requirements-vision.txt in the "
            "packaging image's Python environment and check its shared libraries."
        ) from exc

    # The Python wheel and the system CLI can have different data defaults.
    paths = (
        os.environ.get("TESSDATA_PREFIX"),
        "/usr/share/tesseract-ocr/5/tessdata",
        "/usr/share/tesseract/tessdata",  # RHEL 9 and compatible RPMs
        "/usr/share/tessdata",
        "/usr/share/tesseract-ocr/4.00/tessdata",
        "/usr/local/share/tessdata",
    )
    failure = None
    for path in dict.fromkeys(paths):
        if not path:
            continue
        try:
            if not (Path(path) / "eng.traineddata").is_file():
                continue
            return tesserocr.PyTessBaseAPI(
                path=path, lang="eng", psm=tesserocr.PSM.SINGLE_LINE
            )
        except (OSError, RuntimeError) as exc:
            failure = exc
    if failure is not None:
        raise RuntimeError(
            "Cannot load eng.traineddata. Check file permissions for the image "
            "user and compatibility with tesserocr."
        ) from failure
    raise RuntimeError(
        "Cannot find eng.traineddata. Install tesseract-langpack-eng (RHEL) or "
        "tesseract-ocr-eng (Debian), or set TESSDATA_PREFIX in the image to "
        "the directory containing eng.traineddata."
    )


def verifier():
    """Optional second reading for callers that can work without Tesseract."""
    try:
        return require_verifier()
    except RuntimeError:
        return None


def attached(image, nodes, observations):
    """Assign an oriented candidate to a single region, refusing ambiguous ownership."""
    boxes = {
        i: np.array(n["box"]) * (image.size * 2)
        for i, n in enumerate(nodes)
        if not n.get("bare")
    }
    out = defaultdict(list)
    for view in observations:
        candidates = defaultdict(list)
        for quad, text, conf in view:
            if conf < 0.80 or not 1 <= len(text) <= 80:
                continue
            p = np.float32(quad)
            w, h = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
            if not 3 <= h <= max(image.size) * 0.07 or w < 3 or w > 30 * h:
                continue
            u, v = p.mean(axis=0)
            a, c = p[:, 0].min(), p[:, 0].max()
            scores = []
            for i, (x, y, r, s) in boxes.items():
                width, height = r - x, s - y
                # External captions belong outside a panel. OCR from a screen's
                # menu or header should not compete with its external caption.
                if x + 0.18 * h < u < r - 0.18 * h and y + 0.18 * h < v < s - 0.18 * h:
                    continue
                if w > 1.8 * width or h > 0.45 * height:
                    continue
                if x <= u <= r and min(abs(v - y), abs(v - s)) < 0.4 * height:
                    score = min(abs(v - y), abs(v - s)) + 0.15 * abs(u - (x + r) / 2)
                elif (
                    y <= v <= s
                    and (u < x or u > r)
                    and min(abs(c - x), abs(a - r)) < 0.6 * width
                ):
                    score = min(abs(c - x), abs(a - r)) + 0.12 * abs(v - (y + s) / 2)
                else:
                    continue
                scores.append((score, i))
            scores.sort()
            if not scores or len(scores) > 1 and scores[1][0] - scores[0][0] < 0.35 * h:
                continue
            score, i = scores[0]
            candidates[i].append((score, quad, text.strip(), conf, h))
        for i, options in candidates.items():
            options.sort()
            if (
                len(options) > 1
                and options[1][0] - options[0][0] < 0.3 * options[0][-1]
            ):
                continue
            out[i].append(options[0][1:])
    return out


def crop(bgr, quad):
    p = np.array(quad, dtype=np.float32, copy=True)
    w, h = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
    off = (p[3] - p[0]) * 0.075
    p[:2] += off
    p[2:] -= off
    width = max(1, int(48 * w / (h * 0.85)))
    transform = cv2.getPerspectiveTransform(
        p, np.float32([[0, 0], [width, 0], [width, 48], [0, 48]])
    )
    sample = cv2.warpPerspective(
        bgr,
        transform,
        (width, 48),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    if np.median(gray) < 127:
        gray = 255 - gray
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def clean(text):
    return normalized_phrase(text).replace(" ", "")


def equiv(text):
    # In alphabetic words rn and m can merge. Restrict 0/O to words with
    # a lowercase tail. Preserve digits in equipment codes and numeric runs.
    normalized = re.sub(r"(?<![\dA-Z])0(?=[a-z]{3,}\b)", "O", text)
    return clean(normalized).replace("rn", "m")


def choose(old, options, bgr, api, log):
    votes = [text for _, text, score, _ in options if score >= 0.9]
    if len(votes) < 2:
        return old
    locations = np.float32([q for q, _, _, _ in options]).mean(axis=1)
    if np.linalg.norm(locations - locations.mean(axis=0), axis=1).max() > max(
        a[3] for a in options
    ):
        return old
    log["rapid"] = votes
    if api is not None:
        recs = []
        for quad, _, _, _ in options:
            g = crop(bgr, quad)
            api.SetImage(
                Image.fromarray(
                    cv2.copyMakeBorder(
                        g, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255
                    )
                )
            )
            text = api.GetUTF8Text().strip()
            conf = api.MeanTextConf()
            if conf >= 80 and 2 <= len(text) <= 80:
                recs.append((text, conf))
        log["tesseract"] = recs
        if recs:
            winner, count = Counter(normalized_phrase(t) for t, _ in recs).most_common(
                1
            )[0]
            if count >= 2 and len(clean(winner)) >= 3:
                if normalized_phrase(old) == winner:
                    return old
                # Keep the most frequent observed spelling. Never synthesize a name.
                candidate = Counter(
                    t for t, _ in recs if normalized_phrase(t) == winner
                ).most_common(1)[0][0]
                # Do not discard a known numeric identifier or change its digits.
                old_digits = re.findall(r"\d+", equiv(old))
                corroboration = sum(equiv(t) == equiv(candidate) for t in votes)
                if corroboration >= 2 and (
                    not old_digits or old_digits == re.findall(r"\d+", equiv(candidate))
                ):
                    if (
                        not old
                        or equiv(old) == equiv(candidate)
                        or sum(normalized_phrase(t) == winner for t in votes) >= 2
                    ):
                        log["method"] = "Tesseract + RapidOCR"
                        return candidate
    # Fallback to the available recognizer. A rotated crop gives a second
    # check when a word break may have merged or split.
    log["method"] = "RapidOCR"
    winner, count = Counter(votes).most_common(1)[0]
    if count < 2 or len(clean(winner)) < 3:
        return old
    if not old:
        return winner
    if clean(winner) == clean(old):
        if re.search(r"[a-z](?: [a-z]|[A-Z])", old):
            crops = [
                cv2.cvtColor(crop(bgr, q), cv2.COLOR_GRAY2BGR) for q, _, _, _ in options
            ]
            reads, _ = engine().text_rec(crops)
            log["deskewed"] = [text.strip() for text, score in reads if score > 0.9]
            if log["deskewed"]:
                candidate, num = Counter(log["deskewed"]).most_common(1)[0]
                if (
                    num >= 2
                    and clean(candidate) == clean(old)
                    and normalized_phrase(candidate) != normalized_phrase(old)
                ):
                    return candidate
    elif (
        count == len(options) >= 3
        and not any(c.isdigit() for c in old)
        and len(re.findall(r"\W", old)) > len(old) / 3
    ):
        return winner
    return old


def refine(image, nodes, paths, observations=None, audit=None):
    """Recheck oriented labels. Pass a list as audit to record each change."""
    if not paths and observations is None:
        return nodes
    if observations is None:
        observations = read_captions(image)
    out = list(nodes)
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    with verifier() or nullcontext() as api:
        for i, options in attached(image, nodes, observations).items():
            n = nodes[i]
            log = {"node": n["id"], "before": n["label"]}
            new = choose(n["label"], options, bgr, api, log)
            if new != n["label"]:
                coords = (
                    np.float32([q for q, _, _, _ in options]).reshape(-1, 2)
                    / image.size
                )
                x, y, r, s = n["box"]
                a, b = np.maximum(0, coords.min(axis=0))
                c, d = np.minimum(1, coords.max(axis=0))
                out[i] = dict(
                    n, label=new, context=[min(x, a), min(y, b), max(r, c), max(s, d)]
                )
                if audit is not None:
                    audit.append(dict(log, after=new, box=[a, b, c, d]))
    return out
