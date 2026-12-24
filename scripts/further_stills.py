"""How many coloured stills a shot needs, and where: a still can only colour what it shows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from colorize_video import extract_shot_grayscale_frames
from osi_masked_lab import ShotFlow

# Flow at this height follows a shot as well as at full size, in a few milliseconds per frame.
FLOW_LINES = 120
# A new still as soon as a third of the picture is new. Measured on 26 shots with much movement: 3 % of the picture
# got wrong colours, against 14 % with one still and 5 % with as many stills at even distances.
STILL_KNOWN = 0.65
MAX_STILLS = 8
WINDOW = 1024  # frames held at a time


def _pictures(video: Path, start: int, end: int, size: tuple[int, int]) -> Iterator[np.ndarray]:
    """The frames from start to end, both included; backwards if end lies before start."""
    step = WINDOW if end >= start else -WINDOW
    for first in range(start, end + (1 if step > 0 else -1), step):
        last = min(first + step - 1, end) if step > 0 else max(first + step + 1, end)
        low, high = min(first, last), max(first, last)
        yield from extract_shot_grayscale_frames(video, low, high - low + 1, size[1], size[0])[:: 1 if step > 0 else -1]


def _still_shown(flow: ShotFlow, shown: np.ndarray, there: np.ndarray, back: np.ndarray) -> np.ndarray:
    """How much of each pixel could be followed from the first picture on without a break: 1 all the way, 0 for what was hidden or outside.

    ``shown`` is that for the picture before, ``there`` the motion to it and ``back`` the motion from it. What was hidden comes back elsewhere.
    """
    x, y = flow.grid_x + there[..., 0], flow.grid_y + there[..., 1]
    round_trip = there + cv2.remap(back, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    error, motion = np.sum(round_trip**2, axis=-1), np.sum(there**2, axis=-1)
    height, width = flow.size
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    return cv2.remap(shown, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * np.exp(-error / (0.5 + 0.05 * motion)) * inside


def _new_views(flow: ShotFlow, pictures: Iterable[np.ndarray], apart: int) -> list[int]:
    """Distances from the first picture at which the one before no longer shows enough."""
    everything = np.ones(flow.size, np.float32)
    shown, before, found, last = everything, None, [], 0
    for distance, picture in enumerate(pictures):
        if before is not None:
            shown = _still_shown(flow, shown, flow.step(picture, before, 0, 0), flow.step(before, picture, 0, 0))
            if shown.mean() < STILL_KNOWN and distance - last >= apart:
                found.append(distance)
                shown, last = everything, distance
        before = picture
    return found


def frames_for_further_stills(video: Path, start: int, end: int, first_still: int, fps: float, height: int, width: int) -> list[int]:
    """Frames of the shot that need a coloured still besides the first one.

    The nearest to the first still comes first: each still takes over the colours of those before it.
    """
    first_still = min(max(first_still, start), end - 1)
    flow = ShotFlow(height, width, cv2.DISOPTICAL_FLOW_PRESET_FAST, max(0.051, FLOW_LINES / height), None)
    apart = max(1, round(fps / 2))
    later = [first_still + distance for distance in _new_views(flow, _pictures(video, first_still, end - 1, flow.size), apart)]
    earlier = [first_still - distance for distance in _new_views(flow, _pictures(video, first_still, start, flow.size), apart)]
    frames = sorted(earlier + later, key=lambda frame: abs(frame - first_still))
    if len(frames) >= MAX_STILLS:
        frames = [frames[round(place)] for place in np.linspace(0, len(frames) - 1, MAX_STILLS - 1)]
    return frames
