import cv2
import numpy as np
from PIL import Image


def unrule(image):
    data = np.asarray(image).astype("int16")
    out = data.copy()
    span = round(0.085 * max(image.size))
    for axis in (0, 1):
        a, b = [np.roll(data, j, axis=axis) for j in (-2, 2)]
        diff = np.maximum(
            np.minimum(data - a, data - b), np.minimum(a - data, b - data)
        ).max(axis=-1)
        m = (diff > 40).astype(np.uint8)
        width = [1, 1]
        width[1 - axis] = 13
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones(width, np.uint8))
        width[1 - axis] = span
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(width, np.uint8))
        m[:4] = m[-4:] = 0
        m[:, :4] = m[:, -4:] = 0
        out[m > 0] = (
            (np.roll(data, 1, axis=axis) + np.roll(data, -1, axis=axis)) // 2
        )[m > 0]
    return Image.fromarray(out.astype("uint8"))
