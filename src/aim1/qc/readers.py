"""Read crops at full resolution from a slide file: OpenSlide, or PIL for the plain
JPEG files of BCNB (as in Trident)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


class OpenSlideReader:
    def __init__(self, path):
        import openslide
        self.s = openslide.OpenSlide(str(path))
        self.dimensions = self.s.dimensions

    def thumb(self, size):
        return np.asarray(self.s.get_thumbnail(size).convert("RGB"))

    def crop(self, x, y, n):
        return np.asarray(self.s.read_region((x, y), 0, (n, n)).convert("RGB"))


class ImageReader:
    """BCNB slides are plain JPEG files (PIL, as in Trident)."""

    def __init__(self, path):
        from PIL import Image
        limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
        try:
            self.img = Image.open(path).convert("RGB")
        finally:
            Image.MAX_IMAGE_PIXELS = limit
        self.dimensions = self.img.size

    def thumb(self, size):
        t = self.img.copy()
        t.thumbnail(size)
        return np.asarray(t)

    def crop(self, x, y, n):
        return np.asarray(self.img.crop((x, y, x + n, y + n)))


def open_slide(path):
    return ImageReader(path) if Path(path).suffix.lower() in IMAGE_EXTENSIONS else OpenSlideReader(path)
