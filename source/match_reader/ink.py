"""Small convolutional detector for printed marks on a visible slide."""

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=2)
def _session(path, threads):
    import onnxruntime as ort

    settings = ort.SessionOptions()
    if hasattr(os, "sched_getaffinity"):
        threads = min(threads, len(os.sched_getaffinity(0)))
    settings.intra_op_num_threads = min(2, max(threads, 1))
    # Multiple models see different tile shapes during a single read.
    # Retaining every inference arena inflates memory through the whole job.
    settings.enable_cpu_mem_arena = False
    settings.enable_mem_pattern = False
    settings.inter_op_num_threads = 1
    settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"], sess_options=settings
    )


def predict(rgb, model=None, threads=3, window=528):
    """Return stroke, join, card, text and arrowhead probabilities, as 0-255."""
    if model is None:
        model = Path(__file__).with_name("weights") / "ink.onnx"
    model = _session(str(model), threads)
    height, width = rgb.shape[:2]
    pad = 48
    window = min(768, max(128, window // 16 * 16))
    canvas = cv2.copyMakeBorder(
        rgb, pad, pad + 16, pad, pad + 16, cv2.BORDER_REFLECT_101
    )
    result = np.empty((model.get_outputs()[0].shape[1], height, width), np.uint8)
    for y in range(0, height, window):
        for x in range(0, width, window):
            w, h = min(window, width - x), min(window, height - y)
            crop = canvas[
                y : y + 2 * pad + (h + 15) // 16 * 16,
                x : x + 2 * pad + (w + 15) // 16 * 16,
            ]
            blob = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], np.float32)
            blob *= 1 / 255
            logits = model.run(None, {"rgb": blob})[0][
                0, :, pad : pad + h, pad : pad + w
            ]
            result[:, y : y + h, x : x + w] = (
                255 / (1 + np.exp(-logits.clip(-12, 12))) + 0.5
            ).astype("uint8")
    return result


def patterns(rgb):
    """Second pass with separate channels for continuous and broken marks."""
    return predict(
        rgb, Path(__file__).with_name("weights") / "patterns.onnx", threads=2
    )
