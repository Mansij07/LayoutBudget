"""Render RGB pages in document order with PyMuPDF."""

import pymupdf
from PIL import Image


def render_pdf(path, dpi=144):
    with pymupdf.open(path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            yield Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
