"""Pictures in folders with an umlaut.

On Windows, OpenCV looks up picture files in the old code page and finds nothing in ``C:\\Users\\Jörg`` or beside
``Das Mädchen.mkv``. These two functions let Python open the file. The package puts them in OpenCV's place there.
Videos are not affected: FFmpeg opens those.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import cv2
import numpy as np


def imread(filename: str | os.PathLike, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    try:
        data = np.fromfile(filename, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(filename: str | os.PathLike, img: np.ndarray, params: Sequence[int] = ()) -> bool:
    done, data = cv2.imencode(os.path.splitext(filename)[1], img, params)
    if not done:
        return False
    try:
        data.tofile(filename)
    except OSError:
        return False
    return True


def install() -> None:
    cv2.imread, cv2.imwrite = imread, imwrite
