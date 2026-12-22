"""Find printed spans independently of the marks and links.
The same local rectangles can be reviewed by OCR and a vision client.
"""

import hashlib
from functools import lru_cache

import cv2
import numpy as np

from match_reader import second_read, spelling


@lru_cache(maxsize=1)
def detector():
    import onnxruntime as ort

    weight = second_read.WEIGHTS / "lettering.onnx"
    if (
        hashlib.sha256(weight.read_bytes()).hexdigest()
        != "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"
    ):
        raise ValueError("Different text locator")
    config = ort.SessionOptions()
    config.intra_op_num_threads = 1
    config.inter_op_num_threads = 1
    config.log_severity_level = 3
    config.enable_cpu_mem_arena = False
    config.enable_mem_pattern = False
    config.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(weight), config, providers=["CPUExecutionProvider"])


def cut(rgb, side):
    h, w = rgb.shape[:2]
    ratio = side / max(w, h)
    a, b = (max(32, round(s * ratio / 32) * 32) for s in (w, h))
    out = cv2.resize(
        rgb, (a, b), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    )
    data = out[:, :, ::-1].astype("f")
    data -= np.array([0.485, 0.456, 0.406], np.float32) * 255
    data /= np.array([0.229, 0.224, 0.225], np.float32) * 255
    inp = data.transpose(2, 0, 1)[None].copy()
    model = detector()
    scores = model.run(None, {model.get_inputs()[0].name: inp})[0][0, 0]
    return scores


def spans(rgb, side=896, offset=(0, 0), whole=None, threshold=0.21):
    h, w = rgb.shape[:2]
    m = cut(rgb, side)
    sx = w / m.shape[1]
    sy = h / m.shape[0]
    contours, _ = cv2.findContours(
        (m >= threshold).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) > 980:
        return
    for c in contours:
        x, y, u, v = cv2.boundingRect(c)
        if min(u, v) < 3 or u * v < 13:
            continue
        local = m[y : y + v, x : x + u]
        ink = local[local >= threshold]
        if not len(ink) or np.mean(ink) < 0.38:
            continue
        area = cv2.contourArea(c)
        distance = 1.30 * area / max(1, cv2.arcLength(c, True))
        if area < 7 or area < 0.18 * u * v:
            continue
        a, b = max(0, round((x - distance) * sx)), max(0, round((y - distance) * sy))
        r, z = (
            min(w, round((x + u + distance) * sx)),
            min(h, round((y + v + distance) * sy)),
        )
        if z - b < 6 or r - a < 5:
            continue
        dx, dy = offset
        if whole is not None:
            if (
                (a < 3 and dx)
                or (b < 3 and dy)
                or (r > w - 3 and dx + w < whole[1])
                or (z > h - 3 and dy + h < whole[0])
            ):
                continue
        yield dict(
            box=[a + dx, b + dy, r + dx, z + dy],
            confidence=round(float(np.mean(ink)), 3),
            origin="text",
        )


def iou(a, b):
    x, y, r, t = a
    x_left, k, u, v = b
    both = max(0, min(r, u) - max(x, x_left)) * max(0, min(t, v) - max(y, k))
    return both / max(1, (r - x) * (t - y) + (u - x_left) * (v - k) - both)


def dedupe(raw, limit=130, rho=0.58):
    keep = []
    for z in sorted(raw, key=lambda z: -z["confidence"]):
        if any(iou(z["box"], w["box"]) > rho for w in keep):
            continue
        keep.append(z)
        if len(keep) >= limit:
            break
    return sorted(keep, key=lambda z: (z["box"][1], z["box"][0]))


def find(rgb, detail=False, limit=128):
    initial = list(spans(rgb))
    if detail:
        h, w = rgb.shape[:2]
        a, b = min(w, round(0.6 * w) + 44), min(h, round(0.6 * h) + 32)
        for x in (0, w - a):
            for y in (0, h - b):
                initial.extend(spans(rgb[y : y + b, x : x + a], 736, (x, y), rgb.shape))
    return dedupe(initial, limit)


@lru_cache(maxsize=1)
def vocab():
    return (
        [""]
        + list((second_read.WEIGHTS / "english.txt").read_text(encoding="utf-8"))
        + [" "]
    )


def decode(values):
    chars = vocab()
    if len(chars) != values.shape[-1]:
        raise ValueError("OCR alphabet")
    last = -1
    phrase = []
    strength = []
    for value in values:
        k = int(value.argmax())
        if k and k != last:
            phrase.append(chars[k])
            strength.append(float(value[k]))
        elif k and k == last:
            strength[-1] = max(strength[-1], float(value[k]))
        last = k
    return "".join(phrase).strip(), strength


def read(rgb, boxes, px=0.10, py=0.08, xscale=1.0):
    crops = []
    for x, y, r, b in boxes:
        margin = round((b - y) * px)
        marginy = round((b - y) * py)
        crop = rgb[max(0, y - marginy) : b + marginy, max(0, x - margin) : r + margin]
        h, w = crop.shape[:2]
        size = max(18, min(960, round(48 * w / h * xscale)))
        crops.append(cv2.resize(crop, (size, 48), interpolation=cv2.INTER_CUBIC))
    result = {}
    order = sorted(range(len(crops)), key=lambda k: crops[k].shape[1])
    for start in range(0, len(order), 6):
        ids = order[start : start + 6]
        width = max(320, max(crops[i].shape[1] for i in ids))
        block = np.zeros((len(ids), 3, 48, width), np.float32)
        for j, i in enumerate(ids):
            block[j, :, :, : crops[i].shape[1]] = (
                crops[i][..., ::-1].transpose(2, 0, 1) / 127.5 - 1
            )
        output = second_read.engine().run(None, {"x": block})[0]
        for pos, v in zip(ids, output):
            result[pos] = decode(v)
    return [result[i] for i in range(len(crops))]


def custom(rgb, boxes):
    out = []
    for i in range(0, len(boxes), 16):
        subset = boxes[i : i + 16]
        out.extend(
            spelling.glyphs([spelling.glyph_chip(rgb, b) for b in subset], threads=1)
        )
    return out


def summarize(raw):
    text, score = raw
    if not score:
        return [text, 0.0, 0.0]
    return [text, round(float(np.mean(score)), 3), round(float(min(score)), 3)]


def report(rgb, spans, extra=True):
    if not spans:
        return []
    boxes = [s["box"] for s in spans]
    votes = [read(rgb, boxes)]
    if extra:
        votes.extend((read(rgb, boxes, 0.02, -0.018, 1.12), custom(rgb, boxes)))
    return [
        dict(region, options=[summarize(obs[i]) for obs in votes])
        for i, region in enumerate(spans)
    ]


def transcribe(rgb, detail=True):
    return report(rgb, find(rgb, detail))
