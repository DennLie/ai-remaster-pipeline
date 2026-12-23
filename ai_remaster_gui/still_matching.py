"""Find a masked object of one still again in another still, without any AI model.

Works on the grey picture alone, so it does not matter how either still is coloured. It
recognises the same object, or the same camera setup, by its texture and shape. An object
seen from another side is not recognised; that is reported as "not found", never guessed.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_WIDTH = 960
_MIN_MATCHES = 10
# Enough to recognise a camera setup, and nine times faster than comparing all of them.
_SETUP_POINTS = 1000


@dataclass(frozen=True)
class Still:
    grey: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None


@dataclass(frozen=True)
class Found:
    """The object in the other still, at working size. ``likeness`` is the share that looks the same, 0 to 1."""

    mask: np.ndarray
    likeness: float


class StillMatcher:
    """Compares stills; keeps the features of the most recent ones, as each still is compared often."""

    def __init__(self, keep: int = 128) -> None:
        self._stills: OrderedDict[str, Still] = OrderedDict()
        self._setups: OrderedDict[tuple[str, str], np.ndarray | None] = OrderedDict()
        self._keep = keep
        self._sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
        self._pairs = cv2.BFMatcher()

    def still(self, path: Path | str) -> Still:
        key = str(path)
        if key in self._stills:
            self._stills.move_to_end(key)
            return self._stills[key]
        grey = cv2.imdecode(np.fromfile(key, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            raise ValueError(f"Could not read the still {key}")
        height = max(1, round(grey.shape[0] * _WIDTH / grey.shape[1]))
        grey = cv2.resize(grey, (_WIDTH, height), interpolation=cv2.INTER_AREA if grey.shape[1] > _WIDTH else cv2.INTER_LINEAR)
        # Two takes of one setup often differ in exposure, and old prints flicker.
        grey = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grey)
        keypoints, descriptors = self._sift.detectAndCompute(grey, None)
        strongest = np.argsort([-point.response for point in keypoints], kind="stable")
        points = np.float32([point.pt for point in keypoints]).reshape(-1, 2)[strongest]
        still = Still(grey, points, None if descriptors is None else descriptors[strongest])
        self._stills[key] = still
        if len(self._stills) > self._keep:
            self._stills.popitem(last=False)
        return still

    def find(self, source: Path | str, mask: np.ndarray, target: Path | str) -> Found | None:
        """Where the object under ``mask`` in ``source`` is in ``target``, or None."""
        first, second = self.still(source), self.still(target)
        height, width = first.grey.shape
        inside = cv2.resize((mask > 0).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        if first.descriptors is None or second.descriptors is None or len(second.points) < 2 or not inside.any():
            return None
        near = cv2.dilate(inside, np.ones((9, 9), np.uint8)) > 0
        columns, rows = np.clip(first.points.round().astype(int), 0, (width - 1, height - 1)).T
        on_object = near[rows, columns]
        best: Found | None = None
        # The object itself may have moved; or it is too plain to recognise, but the camera setup is the same.
        for matrix in (self._shift(first, second, np.flatnonzero(on_object)), self._setup(str(source), str(target))):
            placed = None if matrix is None else self._place(first, second, inside, matrix)
            if placed is not None and (best is None or placed.likeness > best.likeness):
                best = placed
        return best

    def _setup(self, source: str, target: str) -> np.ndarray | None:
        key = (source, target)
        if key not in self._setups:
            first, second = self.still(source), self.still(target)
            strongest = Still(second.grey, second.points[:_SETUP_POINTS], second.descriptors[:_SETUP_POINTS])
            self._setups[key] = self._shift(first, strongest, np.arange(min(len(first.points), _SETUP_POINTS)))
            if len(self._setups) > 100 * self._keep:
                self._setups.popitem(last=False)
        return self._setups[key]

    def _shift(self, first: Still, second: Still, chosen: np.ndarray) -> np.ndarray | None:
        """How the chosen points of the first still lie in the second: moved, turned and scaled."""
        if len(chosen) < _MIN_MATCHES:
            return None
        pairs = [
            pair[0] for pair in self._pairs.knnMatch(first.descriptors[chosen], second.descriptors, k=2)
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        ]
        if len(pairs) < _MIN_MATCHES:
            return None
        here = first.points[chosen[[pair.queryIdx for pair in pairs]]]
        there = second.points[[pair.trainIdx for pair in pairs]]
        matrix, agreeing = cv2.estimateAffinePartial2D(here, there, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if matrix is None or int(agreeing.sum()) < _MIN_MATCHES:
            return None
        return matrix if 0.4 < np.hypot(matrix[0, 0], matrix[1, 0]) < 2.5 else None

    @staticmethod
    def _place(first: Still, second: Still, inside: np.ndarray, matrix: np.ndarray) -> Found | None:
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        size = (second.grey.shape[1], second.grey.shape[0])
        moved = cv2.warpAffine(first.grey, matrix, size, flags=cv2.INTER_LINEAR, borderValue=0)
        weight = cv2.warpAffine(inside.astype(np.float32), matrix, size, flags=cv2.INTER_LINEAR, borderValue=0)
        visible = cv2.warpAffine(np.ones_like(inside, np.float32), matrix, size, flags=cv2.INTER_LINEAR, borderValue=0)
        if weight.sum() < 0.3 * inside.sum() * scale * scale:
            return None  # mostly outside the picture
        # Cloth folds and arms move: let the pixels settle into place before comparing.
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(second.grey, np.where(visible > 0.99, moved, second.grey), None)
        rows, columns = np.indices(second.grey.shape, dtype=np.float32)
        to_x, to_y = columns + flow[..., 0], rows + flow[..., 1]
        weight = cv2.remap(weight, to_x, to_y, cv2.INTER_LINEAR)
        moved = cv2.remap(moved, to_x, to_y, cv2.INTER_LINEAR)
        found = weight > 0.5
        if not found.any():
            return None
        return Found(found.astype(np.uint8) * 255, float((_agreement(moved, second.grey) > 0.6)[found].mean()))


def _agreement(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Local correlation of two grey pictures; flat areas count as neither like nor unlike."""
    window = (17, 17)
    a, b = first.astype(np.float32), second.astype(np.float32)
    mean_a, mean_b = cv2.blur(a, window), cv2.blur(b, window)
    var_a, var_b = cv2.blur(a * a, window) - mean_a**2, cv2.blur(b * b, window) - mean_b**2
    noise = 25.0
    shared = cv2.blur(a * b, window) - mean_a * mean_b
    return (shared + 0.6 * noise) / np.sqrt(np.clip(var_a + noise, 1e-3, None) * np.clip(var_b + noise, 1e-3, None))
