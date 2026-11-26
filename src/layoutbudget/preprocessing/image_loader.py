"""Decode images and map their RGB pixels to the paper's fixed square."""

from pathlib import Path

import numpy as np
from PIL import Image


def page_pixels(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return page_pixels(opened)
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError("expected uint8 grayscale or RGB pixels")
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise TypeError("expected an image, array or image path")
    return np.asarray(image.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC))
