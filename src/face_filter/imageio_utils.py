"""Filesystem walking and robust image loading."""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from face_filter.config import SUPPORTED_EXTENSIONS


def walk_images(source_root: Path):
    """Yield absolute paths to supported image files under source_root,
    in a deterministic (sorted) order."""
    for dirpath, dirnames, filenames in os.walk(source_root):
        dirnames.sort()
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS:
                yield Path(dirpath) / filename


def load_image_bgr(path: Path) -> np.ndarray:
    """Load an image as a BGR numpy array (OpenCV convention).

    Tries cv2 first; falls back to Pillow for formats/files cv2 can't
    decode. Raises ValueError if the image cannot be loaded at all.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is not None:
        return img

    with Image.open(path) as im:
        im = im.convert("RGB")
        arr = np.array(im)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
