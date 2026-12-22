"""Typed, position-preserving visual observations. No model writes a path."""

import json
from math import ceil

import cv2
import numpy as np
from PIL import Image

from .labels import chips


def sample(rgb, b, padx=0.52, pady=0.37):
    h, w = rgb.shape[:2]
    x, y, u, v = b
    top = max(0, round(y - pady * (v - y)))
    bottom = min(h, round(v + pady * (v - y)))
    left_edge = max(0, round(x - padx * (v - y)))
    r = min(w, round(u + padx * (v - y)))
    return rgb[top:bottom, left_edge:r]


def fit(rgb, w, h):
    s = min(w / rgb.shape[1], h / rgb.shape[0])
    return cv2.resize(
        rgb,
        (max(1, round(rgb.shape[1] * s)), max(1, round(rgb.shape[0] * s))),
        interpolation=cv2.INTER_CUBIC if s >= 1 else cv2.INTER_AREA,
    )


def board(images, width=360, height=124, cols=3):
    cols = min(len(images), cols)
    canvas = np.full(
        (ceil(len(images) / cols) * height, cols * width, 3), 239, np.uint8
    )
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        y, x = r * height, c * width
        tile = canvas[y : y + height, x : x + width]
        tile[2:-2, 2:-2] = 255
        tile[5 : height - 5, 5:49] = [18, 43, 71]
        cv2.putText(
            tile,
            str(i + 1),
            (13 if i < 9 else 7, height // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        thumb = fit(im, width - 63, height - 14)
        h, w = thumb.shape[:2]
        a, b = 55 + (width - 60 - w) // 2, (height - h) // 2
        tile[b : b + h, a : a + w] = thumb
    return Image.fromarray(canvas)


def grid_grammar(n, field):
    return (
        '"{" '
        + ' "," '.join('"\\"' + str(i + 1) + '\\":" ' + field for i in range(n))
        + ' "}"'
    )


def transcribe(session, images):
    n = len(images)
    grammar = (
        grid_grammar(n, "word")
        + r"""
word ::= "\"" [^"\\\n\r]{1,60} "\""
"""
    )
    prompt = (
        f"Copy the text in each of these {n} numbered crops. Preserve case, numbers, spaces, accents and punctuation. "
        "Read only the centered label on each crop. The white number on dark blue is the ID. Use ? for no text. "
        'Return a JSON object in numeric order, e.g. {"1":"caption","2":"another caption"}.'
    )
    txt = session.ask([board(images)], prompt, grammar, 150 + n * 24, "transcribe")
    try:
        data = json.loads(txt)
        return [data[str(i + 1)].strip() for i in range(n)]
    except (ValueError, TypeError, KeyError, AttributeError):
        return ["?"] * n


def read_chips(session, rgb, labels, indices=None):
    indices = chips(labels, rgb.shape) if indices is None else indices
    for i in range(0, len(indices), 15):
        ids = indices[i : i + 15]
        words = transcribe(session, [sample(rgb, labels[j]["box"]) for j in ids])
        for j, value in zip(ids, words):
            labels[j]["text"] = value if value != "?" else ""
    return labels


def choose_group(session, overview, question, groups):
    """Verify the requested direction after grouping, separately from edge tracing."""
    prompt = (
        "A document reader found two groups of labels in this diagram. "
        "Decide which group the question wants listed one by one. Use the objects, legend and nearby labels. "
        "The other group contains the possible answers for each one. "
        "The layout may run either way or span several columns. "
        "Give A or B for the group to list, or ? if the diagram and task do not identify one group.\n"
        "Question: "
        + question
        + "\nGroup A: "
        + json.dumps(groups[0], ensure_ascii=False)
        + "\nGroup B: "
        + json.dumps(groups[1], ensure_ascii=False)
    )
    return session.ask([overview], prompt, '"A" | "B" | "?"', 16, "direction")


def describe_groups(session, overview, question, groups):
    prompt = (
        "The user wants a list of assignments from a slide. Identify what must be matched and what it is matched to. "
        "The layout could run in any direction. Describe a typical member of each proposed group by what it represents, "
        "looking at the picture or heading beside those names. Then give the group that the user asks to enumerate. "
        'Return JSON in this order: {"listEach":"category","assignTo":"category","A":"category","B":"category","listGroup":"A or B"}.\n'
        "Question: "
        + question
        + "\nGroup A: "
        + json.dumps(groups[0], ensure_ascii=False)
        + "\nGroup B: "
        + json.dumps(groups[1], ensure_ascii=False)
    )
    grammar = r'''"{\"listEach\":" phrase ",\"assignTo\":" phrase ",\"A\":" phrase ",\"B\":" phrase ",\"listGroup\":\"" [AB?] "\"}"
phrase ::= "\"" [a-zA-Z] [^"\\\n\r]{0,58} "\""'''
    txt = session.ask([overview], prompt, grammar, 160, "describe")
    try:
        return json.loads(txt)
    except ValueError:
        return {}
