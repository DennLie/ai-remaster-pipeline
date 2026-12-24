"""Motion-compensated detection and repair of dust, blotches and running vertical scratches.

Dust sits on one frame only, so it differs from both neighbouring frames once their motion is
undone. A running scratch stays at the same place on the screen while the scene moves behind it.
Dust is told from movement by a small trained network and a plain rule together (docs/dust-judge.md).
Everything is streamed: a few frames are held, never a whole shot.
"""
from __future__ import annotations

import ctypes
import os
import threading
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import exp, factorial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, NamedTuple

import cv2
import numpy as np

REACH = 3            # frames kept on each side; two neighbours plus one repeated frame
FAR = 110           # 480ths of the picture height that a thing flying past is searched
WORK_HEIGHT = 480    # motion and scratch lines are estimated at this height
BANDS = 8            # a scratch is followed in this many horizontal bands
PART = 3             # and it must run through that many of them without a gap
LAG = 8              # frames over which a line is compared with the motion of the scene
SHOTS = 6            # a line is looked for in that many shots before and after its own
PLACES = np.arange(4, 317) / 320    # where it is looked for, as shares of the width


@dataclass
class Frame:
    image: np.ndarray
    gray: np.ndarray
    small: np.ndarray
    thumb: np.ndarray
    starts_shot: bool = False
    repeats_previous: bool = False
    mask: np.ndarray | None = None
    found: Any = None      # what a caller keeps with the frame


# Scratch lines per frame: x at mid height and tilt per band as shares of the width, sign, certain.
Lines = dict[int, list[tuple[float, float, int, bool]]]


_one_thread = threading.Lock()
_at_work = 0
_threads_before = 0


MEMORY_PER_PIXEL = 200      # bytes that one more core needs, measured with the dust repair in 4K


def _memory() -> int:
    """The memory of this computer in bytes."""
    try:
        if os.name == "nt":
            status = (ctypes.c_ulonglong * 8)()     # MEMORYSTATUSEX: its size and the load share the first place
            status[0] = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return int(status[1])
        else:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        pass
    return 16 * 2**30


def _cores(pixels: int) -> int:
    """How many pictures of this size are computed at once: one core stays free, and so does half of the memory."""
    cores = max(1, min(8, (os.cpu_count() or 2) - 1))
    return max(1, min(cores, _memory() // 2 // (MEMORY_PER_PIXEL * pixels))) if pixels else cores


def side_by_side(work: Callable[..., Any], jobs: Iterable[tuple], pixels: int = 0) -> Iterator[Any]:
    """The results in the order of the jobs, computed on several cores. Only a few pictures are held at a time.

    ``pixels`` is the size of a picture. Without it the pictures are taken to be small.
    OpenCV itself uses one thread meanwhile. Its motion search gives slightly different results with another number.
    """
    global _at_work, _threads_before
    workers = _cores(pixels)
    with _one_thread:
        if not _at_work:
            _threads_before = cv2.getNumThreads()
        _at_work += 1
        cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running: deque = deque()
            for job in jobs:
                running.append(pool.submit(work, *job))
                if len(running) > workers + 1:
                    yield running.popleft().result()
            while running:
                yield running.popleft().result()
    finally:
        with _one_thread:
            _at_work -= 1
            if not _at_work:
                cv2.setNumThreads(_threads_before)


def _small(gray: np.ndarray, height: int) -> np.ndarray:
    h, w = gray.shape
    if h <= height:
        return gray
    return cv2.resize(gray, (max(16, round(w * height / h)), height), interpolation=cv2.INTER_AREA)


def thumbnail(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    scale = 96 / max(h, w)
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def same_shot(before: np.ndarray, after: np.ndarray) -> bool:
    """Compare two thumbnails by structure, so that a pan, a flash or a fade is not taken for a cut."""
    contrast = float(before.std()), float(after.std())
    if min(contrast) < 1.5:
        return max(contrast) < 6 and abs(float(before.mean()) - float(after.mean())) < 12
    h, w = before.shape
    dy, dx = h // 5, w // 5

    def alike(one: np.ndarray, other: np.ndarray) -> float:
        return float(cv2.matchTemplate(other, one[dy:h - dy, dx:w - dx], cv2.TM_CCOEFF_NORMED).max())

    def outlines(image: np.ndarray) -> np.ndarray:
        soft = cv2.GaussianBlur(image, (0, 0), 0.8)
        return cv2.magnitude(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1))
    likeness = alike(before, after)
    if 0.5 <= likeness < 0.8:       # two shots with a bright wall on the same side; their outlines still differ
        return alike(outlines(before), outlines(after)) >= 0.4
    return likeness >= 0.5


def shot_starts(images: Iterable[np.ndarray]) -> tuple[list[int], int]:
    """First frame of every shot, and the number of frames."""
    starts, previous, count = [], None, 0
    for count, image in enumerate(images, 1):
        thumb = thumbnail(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if previous is None or not same_shot(previous, thumb):
            starts.append(count - 1)
        previous = thumb
    return starts, count


def load(images: Iterable[Any], masks: Iterable[np.ndarray] | None = None, gray_of: Callable[[Any], np.ndarray] | None = None) -> Iterator[Frame]:
    previous: Frame | None = None
    masks = iter(masks) if masks is not None else None
    for image in images:
        if gray_of is not None:
            gray = gray_of(image)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        frame = Frame(image, gray, _small(gray, WORK_HEIGHT), thumbnail(gray))
        if masks is not None:
            frame.mask = next(masks)
        if previous is not None:
            frame.starts_shot = not same_shot(previous.thumb, frame.thumb)
            frame.repeats_previous = not frame.starts_shot and int(
                cv2.absdiff(cv2.blur(previous.small, (3, 3)), cv2.blur(frame.small, (3, 3))).max()) <= 3
        yield frame
        previous = frame


def windows(frames: Iterable[Frame]) -> Iterator[tuple[int, dict[int, Frame]]]:
    """Yield every frame with its neighbours of the same shot, keyed by distance."""
    held: deque[Frame] = deque()
    index = 0      # film index of held[position]
    position = 0
    source = iter(frames)
    for frame in source:
        held.append(frame)
        if len(held) > REACH:
            break
    while position < len(held):
        near = {0: held[position]}
        for step in range(1, REACH + 1):
            if position - step < 0 or held[position - step + 1].starts_shot:
                break
            near[-step] = held[position - step]
        for step in range(1, REACH + 1):
            if position + step >= len(held) or held[position + step].starts_shot:
                break
            near[step] = held[position + step]
        yield index, near
        index += 1
        position += 1
        frame = next(source, None)
        if frame is not None:
            held.append(frame)
        if position > REACH:
            held.popleft()
            position -= 1


def neighbours(near: dict[int, Frame]) -> tuple[int, int] | None:
    """Pick the two frames to compare with, skipping repeated frames of a frame-rate conversion."""
    before, after = [], []
    step = 0
    while step - 1 in near:
        if not near[step].repeats_previous:
            before.append(step - 1)
        step -= 1
    step = 1
    while step in near:
        if not near[step].repeats_previous:
            after.append(step)
        step += 1
    if before and after:
        return before[0], after[0]
    side = after if len(after) > 1 else before
    return (side[0], side[1]) if len(side) > 1 else None


def _grid_median(values: np.ndarray, blocks: int = 12) -> np.ndarray:
    """A smooth field from block medians: small damage and small moving things do not bend it."""
    h, w = values.shape[:2]
    step = max(1, h // WORK_HEIGHT)
    sample = values[::step, ::step]
    size = max(1, sample.shape[0] // blocks)
    rows, cols = sample.shape[0] // size, max(1, sample.shape[1] // size)
    size = min(size, sample.shape[1])
    trimmed = sample[:rows * size, :cols * size].reshape(rows, size, cols, size, -1)
    coarse = np.median(trimmed.transpose(0, 2, 1, 3, 4).reshape(rows, cols, size * size, -1), axis=2).astype(np.float32)
    if min(rows, cols) >= 3:
        coarse = np.dstack([cv2.medianBlur(coarse[..., c], 5 if min(rows, cols) >= 5 else 3) for c in range(coarse.shape[2])])
    smooth = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
    return smooth.reshape(values.shape)


class Aligner:
    """Bring two neighbouring frames onto the position of the current one."""

    def __init__(self) -> None:
        self.own = threading.local()       # the search keeps notes; every thread needs one of its own
        self.places: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def flow(self, here: np.ndarray, there: np.ndarray, preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) -> np.ndarray:
        name = f"search{preset}"
        if not hasattr(self.own, name):
            setattr(self.own, name, cv2.DISOpticalFlow_create(preset))
        return getattr(self.own, name).calc(here, there, None)

    def _warp(self, image: np.ndarray, field_: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        shape = field_.shape[:2]
        if shape not in self.places:
            self.places[shape] = tuple(np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32))
        rows, cols = self.places[shape]
        return cv2.remap(image, cols + field_[..., 0], rows + field_[..., 1], interpolation, borderMode=cv2.BORDER_REPLICATE)

    def measure(self, near: dict[int, Frame], pair: tuple[int, int]) -> tuple[np.ndarray, ...]:
        """Displacement to each neighbour, the motion's own error, and how far it leaves the camera's.

        Measured at WORK_HEIGHT, the displacement in pixels of the full size.

        The motion is measured between the neighbours, so damage on the current frame cannot disturb
        it. What is left over (gate weave, uneven speed) is corrected by a smooth field.
        """
        first, second = pair
        a, now, b = (near[key].small for key in (first, 0, second))
        a, now, b = (cv2.medianBlur(image, 3) for image in (a, now, b))
        there = self.flow(a, b)
        error = np.abs(there + self._warp(self.flow(b, a), there)).max(axis=2)
        error = cv2.medianBlur(np.clip(error * 32, 0, 255).astype(np.uint8), 31).astype(np.float32) / 32
        speed = cv2.GaussianBlur(there, (0, 0), 2) / (second - first)
        middle = (self._warp(a, speed * first).astype(np.float32) + self._warp(b, speed * second)) / 2
        # A smooth field is made of this one, for which the quick search is as good.
        rest = _grid_median(self.flow(now, np.clip(middle, 0, 255).astype(np.uint8), cv2.DISOPTICAL_FLOW_PRESET_FAST))
        own = np.abs(speed - _grid_median(speed)).max(axis=2)
        h, w = near[0].gray.shape
        scale = np.array([w / now.shape[1], h / now.shape[0]], np.float32)
        return (speed * first + rest) * scale, (speed * second + rest) * scale, error, own

    @staticmethod
    def full(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        return values if values.shape[:2] == shape else cv2.resize(values, shape[::-1], interpolation=cv2.INTER_LINEAR)

    def fields(self, near: dict[int, Frame], pair: tuple[int, int]) -> tuple[np.ndarray, ...]:
        """What ``measure`` finds, at full size."""
        return tuple(self.full(values, near[0].gray.shape) for values in self.measure(near, pair))


class Judge:
    """A small trained network that tells damage from movement at every point. It was trained on clean film with imitated damage."""

    def __init__(self, weights: Path = Path(__file__).with_name('dust_judge.onnx')) -> None:
        self.weights = weights
        self.own = threading.local()       # a network keeps its last answer; every thread needs one of its own

    @staticmethod
    def planes(x: np.ndarray, a: np.ndarray, b: np.ndarray, unmoved: list[np.ndarray], noise: np.ndarray, error: np.ndarray) -> np.ndarray:
        """What it looks at: the picture against both neighbours, moved onto it and as they are, and how far the motion can be trusted."""
        level = cv2.blur((a + b) / 2, (31, 31))
        return np.stack([x - a, x - b, x - level, a - level, b - level, x - unmoved[0], x - unmoved[1], noise * 8, np.minimum(error, 4) * 32])

    def chance(self, planes: np.ndarray) -> np.ndarray:
        """The chance of damage, from 0 to 1. Both sides of the picture must be a multiple of 4."""
        if not hasattr(self.own, 'net'):
            # OpenCV cannot open every path on Windows, so it gets the content.
            self.own.net = cv2.dnn.readNetFromONNX(np.frombuffer(self.weights.read_bytes(), np.uint8))
        self.own.net.setInput((np.clip(planes, -127, 127) / 32)[None])
        return 1 / (1 + np.exp(-self.own.net.forward()[0, 0]))

    def __call__(self, x: np.ndarray, a: np.ndarray, b: np.ndarray, unmoved: list[np.ndarray], noise: np.ndarray, error: np.ndarray) -> np.ndarray:
        """The chance of damage at every point. All pictures are as bright as ``x``; large ones are judged at a lower size."""
        h, w = x.shape
        step = max(1, round(h / 540))
        low = (-(-(w // step) // 4) * 4, -(-(h // step) // 4) * 4)
        x, a, b, first, second, noise, error = (cv2.resize(plane, low, interpolation=cv2.INTER_AREA) for plane in (x, a, b, *unmoved, noise, error))
        return cv2.resize(self.chance(self.planes(x, a, b, [first, second], noise, error)), (w, h), interpolation=cv2.INTER_LINEAR)


JUDGE = Judge()


def margin(radius: float, unit: float) -> int:
    return 2 * max(1, round(radius * unit)) + 1


def find_dust(
    near: dict[int, Frame], aligner: Aligner, sensitivity: float = 0.65, measured: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, str]:
    """Mask of damage that exists on this frame only, or an empty mask and the reason."""
    x = near[0].gray.astype(np.float32)
    h, w = x.shape
    empty = np.zeros((h, w), np.uint8)
    pair = neighbours(near)
    if pair is None or min(h, w) < 16:
        return empty, 'too few frames in this shot'
    unit = h / 480
    to_a, to_b, error, own_motion = (aligner.full(values, (h, w)) for values in measured or aligner.measure(near, pair))
    a = aligner._warp(near[pair[0]].gray, to_a, cv2.INTER_CUBIC).astype(np.float32)
    b = aligner._warp(near[pair[1]].gray, to_b, cv2.INTER_CUBIC).astype(np.float32)
    for key, image in zip(pair, (a, b)):
        if (gain := _fade(x, image, near[key].gray)) != 1:
            image *= gain
            near = {**near, key: replace(near[key], gray=near[key].gray.astype(np.float32) * gain)}
    light = [_grid_median(x - image) for image in (a, b)]     # flicker, flash or fade between the frames
    a += light[0]
    b += light[1]
    unmoved = [near[key].gray.astype(np.float32) + lift for key, lift in zip(pair, light)]
    for image, before in zip((a, b), unmoved):
        # A title on black gives no hold for measuring motion. Where the picture as it was fits better, it has not moved.
        far, near_ = (cv2.blur(np.abs(x - other), (margin(20, unit),) * 2) for other in (image, before))
        stays = near_ < 0.7 * far
        image[stays] = before[stays]
    rest = np.abs(x - (a + b) / 2)
    noise = np.maximum(1.4826 * _grid_median(rest), 1.0)
    if float(np.median(noise[::8, ::8])) > 14:
        return empty, 'motion could not be followed'

    sure = min(0.95, 1.25 - sensitivity)
    chance = JUDGE(x, a, b, unmoved, noise, error)
    # Where the motion could not be followed. A torn scratch is no such place: it lies beside itself in the neighbours and only looks as if it moved.
    chance[(error > 4) & (own_motion > 8 * unit) & ~_upright(chance > sure, unit)] = 0
    rows, cols = np.mgrid[0:h, 0:w].astype(np.float32)
    for to in (to_a, to_b):       # what has only just come into the picture is in no neighbour
        chance[(rows + to[..., 1] < 0) | (rows + to[..., 1] > h - 1) | (cols + to[..., 0] < 0) | (cols + to[..., 0] > w - 1)] = 0
    one_sided = pair[0] * pair[1] > 0
    if one_sided:
        # Background that a moving thing is about to cover looks like dust, so only accept regions that move with the camera.
        calm = cv2.dilate(own_motion, np.ones((margin(6, unit),) * 2, np.uint8)) < 0.7
        chance = np.where(calm, 0.8 * chance, 0)
    # Two ways to find it. The judge sees what is faint, small or lies in a restless scene; but it looks at a small part of
    # the picture only, so large blotches are left to the plain rule. What is as plain around a find of the judge belongs to it.
    differs = np.where((x - a) * (x - b) > 0, np.minimum(np.abs(x - a), np.abs(x - b)), 0)
    edge = (cv2.blur(differs, (3, 3)) > np.maximum(10, 3.5 * noise)) & (np.abs(a - b) < np.maximum(8, 3 * noise)) & (chance > 0)
    # A blotch upsets the measuring of the motion where it lies. If it stands out from the neighbours as they were just as much
    # as from the aligned ones, the motion does not matter.
    first, second = unmoved
    as_it_was = np.where((x - first) * (x - second) > 0, np.minimum(np.abs(x - first), np.abs(x - second)), 0)
    conspicuous = (np.minimum(as_it_was, differs) > np.maximum(20, 5 * noise)) & (chance > sure / 2)
    strong, weak = _plainly(x, a, b, noise, (error < 1) | conspicuous, unit, 1.65 - sensitivity)
    if one_sided:
        weak &= calm
    still = np.zeros((h, w), bool)     # a title over a moving picture stays where it is
    for before in unmoved:
        still |= np.abs(x - before) < np.maximum(6, 2.5 * noise)

    def elsewhere(where: tuple[slice, slice], spot: np.ndarray) -> bool:
        return _seen_elsewhere(near, pair, (a, b), where, spot, x, light, unit)
    unlike = _unlike(a, b, noise, unit)
    unlike = cv2.morphologyEx(unlike, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin(3, unit),) * 2)) > 0   # no dust
    unlike_but_torn = unlike & ~_upright(unlike, unit)

    def rushes(box: tuple[int, int, int, int], spot: np.ndarray) -> bool:
        # A torn scratch jumps sideways from picture to picture. It lies in the neighbours too, beside the place, and that is no motion.
        others = unlike_but_torn if box[3] > 2.5 * box[2] else unlike
        return _rushes(box, spot, own_motion, None if one_sided else others, error, unit)
    small = (max(1, round(w / max(1, unit))), max(1, round(h / max(1, unit))))
    overview = [cv2.resize(image, small, interpolation=cv2.INTER_AREA) for image in (x, a, b)]

    def moves(where: tuple[slice, slice], spot: np.ndarray, thick: bool) -> bool:
        if _upright(spot, unit).any():
            return False
        off, size = (x - (a + b) / 2)[where], np.count_nonzero(spot)
        return size > 500 * unit * unit and _goes_on(spot, off, differs[where], unit) or _flies(where, spot, off, x, overview, 0.02 if thick else 0.003, unit)
    dust = _without_scene(chance > sure, (chance > sure / 2) | edge, elsewhere, rushes, moves, unit)
    dust |= _without_scene(strong, weak, elsewhere, rushes, moves, unit, lambda where, spot: _stands_out(spot, rest[where], still[where], unit))
    _fill_holes(dust, np.maximum(as_it_was, differs) > np.maximum(10, 3 * noise), margin(2, unit))
    if np.count_nonzero(dust) > 0.05 * h * w:
        return empty, 'too much of the frame differs from its neighbours'
    grow = max(1, round(unit))
    return cv2.dilate(dust.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=grow), ''


def _without_scene(strong: np.ndarray, weak: np.ndarray, elsewhere: Callable[..., bool], rushes: Callable[..., bool], moves: Callable[..., bool],
                   unit: float, stands_out: Callable[..., bool] | None = None) -> np.ndarray:
    """Places that are ``strong`` somewhere, as large as they are ``weak``, without those that move with the scene.

    ``rushes`` is asked about what is large and no thin scratch.
    Whoever goes by a plain rule names ``stands_out``: then a place has to pass that and must not look like a post.
    """
    h, w = weak.shape
    count, labels, stats, centres = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[np.unique(labels[strong & weak])] = True
    keep[0] = False
    keep &= (stats[:, 4] >= max(3, 1.5 * unit * unit)) & (stats[:, 4] <= 0.02 * h * w)
    if stands_out:
        keep &= (stats[:, 3] < h / 8) | (stats[:, 3] < 6 * stats[:, 2])     # a post or wire that passes by
    thick = (stats[:, 4] > (8 * unit) ** 2) & (stats[:, 4] > 4.5 * unit * stats[:, 2:4].max(axis=1))
    pad = max(8, round(8 * unit))
    moving = np.zeros(count, bool)
    for label in np.flatnonzero(keep):
        left, top, width, height = stats[label, :4]
        where = slice(max(0, top - pad), top + height + pad), slice(max(0, left - pad), left + width + pad)
        spot = (labels[where] == label).astype(np.uint8)
        if stands_out and not stands_out(where, spot):
            keep[label] = False
        elif thick[label] and rushes((left, top, width, height), labels[top:top + height, left:left + width] == label):
            keep[label] = False
        elif elsewhere(where, spot):
            moving[label] = True
        elif moves(where, spot, thick[label]):
            keep[label] = False
    moving |= _streaks(labels, stats, keep, unit)
    keep &= ~moving
    if moving.any() and keep.any():
        # Rain, snow, leaves or glitter: where most small things move, the rest of them do so too.
        def close(chosen: np.ndarray) -> np.ndarray:
            return (np.linalg.norm(centres[keep][:, None] - centres[chosen][None], axis=2) < 100 * unit).sum(axis=1)
        crowded = (close(moving) >= np.maximum(3, close(keep))) & (stats[keep, 4] < 6 * np.median(stats[moving, 4]))
        keep[np.flatnonzero(keep)[crowded]] = False
    return keep[labels]


def _fill_holes(dust: np.ndarray, off: np.ndarray, bay: int) -> None:
    """In the middle of a blotch the motion is least known. What damage encloses is damage too if it is ``off`` as well."""
    if not dust.any():
        return
    dust |= off & (cv2.morphologyEx(dust.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((bay, bay), np.uint8)) > 0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~dust).astype(np.uint8), connectivity=4)
    for label in np.flatnonzero(stats[:, 4] < np.count_nonzero(dust)):
        left, top, width, height = stats[label, :4]
        where = slice(top, top + height), slice(left, left + width)
        hole = labels[where] == label
        if label and 0 < left and 0 < top and left + width < dust.shape[1] and top + height < dust.shape[0] and off[where][hole].mean() > 0.5:
            dust[where] |= hole


def _unlike(a: np.ndarray, b: np.ndarray, noise: np.ndarray | float, unit: float) -> np.ndarray:
    """Where the two neighbours differ. An edge that is half a pixel off does not count: the letters of a title tremble in the gate."""
    slight = cv2.morphologyEx(cv2.GaussianBlur((a + b) / 2, (0, 0), unit), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) * unit / 2
    return (cv2.GaussianBlur(np.abs(a - b), (0, 0), unit) > np.maximum(np.maximum(8, 3 * noise), slight)).astype(np.uint8)


def _rushes(box: tuple[int, int, int, int], spot: np.ndarray, own_motion: np.ndarray, unlike: np.ndarray | None, error: np.ndarray,
            unit: float) -> bool:
    """A waving hand or a kicking leg is as unlike both neighbours as a blotch is. But something moves too fast to be
    followed there, and somewhere beside it the neighbours are ``unlike`` each other too.

    Beside a cut both neighbours lie on one side and there is no ``unlike``. Then any motion of its own is too much.
    """
    left, top, width, height = box

    def around(reach: float) -> tuple[slice, slice]:
        r = round(reach)
        return slice(max(0, top - r), top + height + r), slice(max(0, left - r), left + width + r)
    if unlike is None:
        return float(own_motion[around(16 * unit)].max()) > 1
    others = np.count_nonzero(unlike[around(max(24 * unit, width, height))]) - np.count_nonzero(unlike[around(0)] & spot)
    return float(error[around(16 * unit)].max()) > 4 and others > 0.2 * np.count_nonzero(spot)


def _upright(places: np.ndarray, unit: float) -> np.ndarray:
    """The thin upright lines among the places, those too that are torn into pieces."""
    joined = cv2.morphologyEx(places.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((margin(20, unit), 1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    return (labels > 0) & ((stats[:, 3] > 4 * stats[:, 2]) & (stats[:, 2] < 24 * unit))[labels]


def _goes_on(spot: np.ndarray, off: np.ndarray, differs: np.ndarray, unit: float) -> bool:
    """A blotch has an edge. Where the picture is off beyond the edge of a large find too, it is a piece of something, half a hand say."""
    inner, outer = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin(r, unit),) * 2) for r in (2.5, 6))
    ring = (cv2.dilate(spot, outer) > 0) & (cv2.dilate(spot, inner) == 0)
    contrast = float(off[spot > 0].mean())
    return bool(ring.any()) and float(((differs > max(8, 0.4 * abs(contrast))) & (off * contrast > 0))[ring].mean()) > 0.1


def _flies(where: tuple[slice, slice], spot: np.ndarray, off: np.ndarray, brightness: np.ndarray, overview: list[np.ndarray], limit: float, unit: float) -> bool:
    """A ball or a hat that is thrown gets too far from picture to picture for its motion to be measured, and it bounces and turns.

    Both neighbours show a like thing somewhere near. On worn film they do so for many a blotch as well, but then by chance: like
    things are all over the picture. ``limit`` is how likely such a chance may be. ``overview`` is the picture and both neighbours, small.
    """
    core = cv2.erode(spot, np.ones((3, 3), np.uint8), iterations=max(1, round(unit)), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if np.count_nonzero(core) <= 5:
        core = spot > 0
    contrast = float(off[core].mean())
    rows, cols = np.nonzero(core)
    if np.count_nonzero(spot) < (4 * unit) ** 2 or abs(contrast) < 12 or np.ptp(rows) > 3 * np.ptp(cols):     # upright and thin: worn film
        return False
    shrink, sign = max(1.0, unit), np.sign(contrast)
    size, place = len(rows) / shrink ** 2, np.array([cols.mean() + where[1].start, rows.mean() + where[0].start]) / shrink
    x, a, b = overview
    level = float(brightness[where][spot > 0].mean())
    chance = 1.0
    for one, other in ((a, b), (b, a)):
        only_there = np.minimum(sign * (one - x), sign * (one - other))
        count, labels, stats, centres = cv2.connectedComponentsWithStats((only_there > max(8, 0.4 * abs(contrast))).astype(np.uint8))
        strength, shine = (np.bincount(labels.ravel(), values.ravel(), count) / np.maximum(stats[:, 4], 1) for values in (only_there, one))
        # It looks the same against the background, or it is as bright as here and the background is another one.
        same = np.abs(strength / abs(contrast) - 1.1) < 0.5
        same |= np.abs(shine - level) < 0.25 * abs(contrast)
        like = same & (stats[:, 4] >= max(4, 0.18 * size)) & (stats[:, 4] <= 3 * size)
        like[0] = False
        far = np.linalg.norm(centres[like] - place, axis=1).min(initial=np.inf) * shrink / unit
        if far > FAR:
            return False
        chance *= (np.count_nonzero(like) - 0.5) * np.pi * (max(far, 12) * unit / shrink) ** 2 / x.size
    return chance < limit


def _fade(x: np.ndarray, *neighbour: np.ndarray) -> float:
    """How much more contrast this picture has than its neighbour, aligned or as it was, if the film fades in or out; else 1."""
    x = x[::4, ::4].astype(np.float32)
    best, gain = 0.85, 1.0
    for image in neighbour:
        image = image[::4, ::4].astype(np.float32)
        spread, other = float(x.std()), float(image.std())
        if min(spread, other) < 1:
            continue
        alike = float(((x - x.mean()) * (image - image.mean())).mean()) / (spread * other)
        if alike > best:
            best, gain = alike, spread / other
    return min(4.0, max(0.25, gain)) if abs(gain - 1) > 0.08 else 1.0


def _plainly(x, a, b, noise, followed, unit, level) -> tuple[np.ndarray, np.ndarray]:
    """Where a picture leaves the range of two neighbours that agree with each other: far enough to be sure, and at all.

    The letters of a title tremble in the gate. A fraction of a pixel makes a great difference at a steep edge, and that is nothing to be sure of.
    """
    lowest, highest, soft = np.minimum(a, b), np.maximum(a, b), 0.8 * max(1.0, unit / 2.25)
    tremble = 0.4 * unit * cv2.morphologyEx(cv2.GaussianBlur((a + b) / 2, (0, 0), 0.8 * unit), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    outside, clearly = (np.abs(cv2.GaussianBlur(x - np.clip(x, lowest - room, highest + room), (0, 0), soft)) for room in (0, tremble))
    agree = cv2.GaussianBlur(np.abs(a - b), (0, 0), 1.5 * max(1.0, unit / 2.25)) < np.maximum(8, 3 * noise)
    # In an empty sky no motion can be measured. There it does not matter either: nothing is there that could have moved.
    box = (margin(14, unit),) * 2
    bare = np.ones(x.shape, bool)
    for image in (a, b):
        bare &= cv2.blur(image * image, box) - cv2.blur(image, box) ** 2 < np.maximum(8, 1.5 * noise) ** 2
    agree &= followed | bare
    return agree & (clearly > np.maximum(12, 4 * noise) * level), agree & (outside > np.maximum(5, 2 * noise) * level)


def _stands_out(spot: np.ndarray, rest: np.ndarray, still: np.ndarray, unit: float) -> bool:
    """True for a place that differs much more than its surroundings do and is no title that stays where it is."""
    inner, outer = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin(r, unit),) * 2) for r in (2, 7))
    ring = (cv2.dilate(spot, outer) > 0) & (cv2.dilate(spot, inner) == 0)
    if ring.any() and rest[spot > 0].mean() < 4 * np.percentile(rest[ring], 80):
        return False
    return still[spot > 0].mean() <= 0.5


def _streaks(labels: np.ndarray, stats: np.ndarray, keep: np.ndarray, unit: float) -> np.ndarray:
    """Many parallel slanted streaks are rain in the scene. Exactly vertical ones are worn film."""
    found = np.zeros(len(keep), bool)
    chosen, angles = [], []
    for label in np.flatnonzero(keep):
        left, top, width, height = stats[label, :4]
        if max(width, height) < 8 * unit:
            continue
        rows, cols = np.nonzero(labels[top:top + height, left:left + width] == label)
        spread, axes = np.linalg.eigh(np.cov(np.stack([cols, rows]).astype(np.float64)))
        if spread[1] > 9 * max(spread[0], 1 / 12):
            chosen.append(label)
            angles.append(np.degrees(np.arctan2(axes[0, 1], axes[1, 1])))      # 0 is vertical
    if len(chosen) >= 8:
        apart = (np.array(angles) - np.median(angles) + 90) % 180 - 90
        parallel = np.abs(apart) < 12
        lean = abs((float(np.median(angles)) + 90) % 180 - 90)
        if parallel.mean() > 0.6 and lean > 2.5:
            found[np.array(chosen)[parallel]] = True
    return found


def _seen_elsewhere(near, pair, aligned, where, spot, x, light, unit) -> bool:
    """True if a neighbouring frame shows the same small thing nearby: it moves, so it is no dust."""
    rows, cols = where
    outline = cv2.dilate(spot, np.ones((3, 3), np.uint8), iterations=max(2, round(2 * unit)))
    left, top, width, height = cv2.boundingRect(outline)
    part = slice(top, top + height), slice(left, left + width)
    top, left = top + rows.start, left + cols.start
    shrink = max(1, round(unit), int(np.sqrt(height * width) // 24))

    def scaled(values: np.ndarray) -> np.ndarray:
        if shrink == 1:
            return values.astype(np.float32)
        size = (max(3, values.shape[1] // shrink), max(3, values.shape[0] // shrink))
        return cv2.resize(values.astype(np.float32), size, interpolation=cv2.INTER_AREA)

    def view(image: np.ndarray, reach: float = 0) -> np.ndarray:
        r = round(reach * unit)
        return scaled(image[max(0, top - r):top + height + r, max(0, left - r):left + width + r])

    def lowest(area: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return cv2.matchTemplate(area, patch, cv2.TM_SQDIFF, mask=weight)
    whole, inside = scaled(outline[part]), scaled(spot[part])
    ring = np.maximum(whole - inside, 0)
    ring /= max(float(ring.sum()), 1e-6)
    core = inside / max(float(inside.sum()), 1e-6)
    patch = view(x)

    missing = (patch - (view(aligned[0]) + view(aligned[1])) / 2) ** 2
    # Uneven speed: the same thing a few pixels beside its expected place, in both.
    limit = 0.45 * float((whole * whole * missing).sum())
    if all(float(lowest(view(image, 6), whole).min()) < limit for image in aligned):
        return True
    if _shifted(aligned, spot, x, (rows.start, cols.start), unit):
        return True
    contrast = float((patch * core).sum() - (patch * ring).sum())
    reach, around = round(FAR * unit), round(40 * unit / shrink)

    def places(key: int, light_: np.ndarray, room: int) -> tuple[np.ndarray, np.ndarray]:
        """Where a picture shows such a thing, by its distance from here, and where it shows nearly the same."""
        area = near[key].gray[max(0, top - room):top + height + room, max(0, left - room):left + width + room]
        area = cv2.copyMakeBorder(area, max(0, room - top), max(0, top + height + room - x.shape[0]),
                                  max(0, room - left), max(0, left + width + room - x.shape[1]), cv2.BORDER_REPLICATE)
        area = scaled(area) + float(light_[top + height // 2, left + width // 2])
        differs = lowest(area, inside) / max(float((inside * inside * missing).sum()), 1e-6)
        alike = differs < (0.35 if abs(key) == 1 else 0.6)        # further away it has turned or blurred a little
        if alike.any():
            # It must also stand out from its surroundings there; any bright wall resembles bright dust.
            alike &= cv2.matchTemplate(area, core - ring, cv2.TM_CCORR) * np.sign(contrast) > 0.5 * abs(contrast)
        beside = np.zeros(alike.shape, bool)
        nearby = tuple(slice(max(0, size // 2 - around), size // 2 + around + 1) for size in alike.shape)
        beside[nearby] = (alike & (differs < 0.2))[nearby]
        return alike, beside
    # On worn film every speck resembles some other one. What moves is further ahead in one picture and further back in the other.
    (one, one_beside), (other, other_beside) = (places(key, values, reach) for key, values in zip(pair, light))
    ways = np.concatenate([_ways(one, other, pair, 4 * unit / shrink), _ways(one_beside, other_beside, pair, 9 * unit / shrink)])
    if not len(ways):
        return False
    # And it goes on like that: the next picture but one has it twice as far away.
    for key, step in ((2 * pair[0], pair[0]), (2 * pair[1], pair[1])) if pair[0] * pair[1] < 0 else ():
        if key not in near or near[key].repeats_previous:
            continue
        there, _ = places(key, light[pair.index(step)], 2 * reach)
        near_enough = cv2.dilate(there.astype(np.uint8), np.ones((margin(10, unit / shrink),) * 2, np.uint8)) > 0
        middle = np.array(there.shape) // 2
        at = np.round(middle + 2 * step * ways).astype(int)
        inside_ = ((at >= 0) & (at < there.shape)).all(axis=1)
        good = ~inside_
        good[inside_] = near_enough[tuple(at[inside_].T)]
        ways = ways[good]
        if not len(ways):
            return False
    return True


def _shifted(aligned, spot: np.ndarray, x: np.ndarray, corner: tuple[int, int], unit: float) -> bool:
    """A rope that swings or a shoulder that turns: piece by piece both neighbours show it, a little beside its place."""
    size, reach, wider = max(8, round(14 * unit)), round(4 * unit), max(2, round(2 * unit))
    rows, cols = np.nonzero(spot)
    before = after = 0.0
    for top in range(rows.min(), rows.max() + 1, size):
        for left in range(cols.min(), cols.max() + 1, size):
            piece = np.zeros_like(spot)
            piece[top:top + size, left:left + size] = spot[top:top + size, left:left + size]
            if piece.sum() < 6:
                continue
            piece = cv2.dilate(piece, np.ones((3, 3), np.uint8), iterations=wider)
            x0, y0, width, height = cv2.boundingRect(piece)
            weight = piece[y0:y0 + height, x0:x0 + width].astype(np.float32)
            y0, x0 = y0 + corner[0], x0 + corner[1]
            here = x[y0:y0 + height, x0:x0 + width].astype(np.float32)
            misfits = [(weight * (here - image[y0:y0 + height, x0:x0 + width]) ** 2).sum() for image in aligned]
            best = [_lowest(cv2.matchTemplate(image[max(0, y0 - reach):y0 + height + reach, max(0, x0 - reach):x0 + width + reach].astype(np.float32),
                                              here, cv2.TM_SQDIFF, mask=weight)) / max(1.0, misfit) for image, misfit in zip(aligned, misfits)]
            before += float(sum(misfits))
            after += float(sum(misfits)) * float(max(best))
    return before > 0 and after < 0.55 * before


def _lowest(misfits: np.ndarray) -> float:
    """The lowest misfit, between the whole pixels too: half a pixel off, the edge of a letter fits nowhere."""
    row, col = np.unravel_index(int(misfits.argmin()), misfits.shape)
    lowest = least = float(misfits[row, col])
    for line, at in ((misfits[:, col], row), (misfits[row], col)):
        if 0 < at < len(line) - 1 and (bend := float(line[at - 1] - 2 * least + line[at + 1])) > 0:
            lowest -= float(line[at + 1] - line[at - 1]) ** 2 / (8 * bend)
    return max(0.0, lowest)


def _ways(one: np.ndarray, other: np.ndarray, pair: tuple[int, int], room: float) -> np.ndarray:
    """Movements for each picture that explain a likeness in both of these, which are ``pair`` pictures away."""
    middle = np.array(one.shape) // 2
    first, second = (np.argwhere(places) - middle for places in (one, other))
    if not len(first) or not len(second):
        return np.zeros((0, 2))
    first, second = (places[:: 1 + len(places) // 500] / step for places, step in ((first, pair[0]), (second, pair[1])))
    match = np.abs(first[:, None] - second[None]).max(axis=2) <= room / max(map(abs, pair))
    return (first[match.any(axis=1)])[:200]


def survey_scratches(images: Iterable[np.ndarray], progress: Callable[[int], Any] | None = None) -> Lines:
    """Follow narrow vertical lines through every shot and tell scratches from parts of the scene.

    Where the scene is dark, foggy or in wild motion, one shot alone does not tell. The film runs on past the cut, and so does its scratch.
    """
    def look(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        work = _small(gray, WORK_HEIGHT)
        return thumbnail(gray), work, _lines(work.astype(np.float32))

    def with_shots() -> Iterator[tuple[bool, np.ndarray, np.ndarray, list, tuple]]:
        recent: deque[tuple[np.ndarray, list]] = deque(maxlen=LAG)
        previous = None
        for thumb, work, found in side_by_side(look, ((image,) for image in images)):
            cut = previous is not None and not same_shot(previous, thumb)
            if cut:
                recent.clear()
            yield cut, thumb, work, found, tuple(recent)
            recent.append((work, found))
            previous = thumb

    def judge(cut: bool, thumb: np.ndarray, work: np.ndarray, found: list, recent: tuple) -> tuple[bool, np.ndarray, int, list[tuple]]:
        return cut, thumb, work.shape[1], [(*line, _evidence(line, work, recent), _own_way(line, work, recent)) for line in found]

    shots: list[_Shot] = []
    shot: list[list[tuple]] = []
    begin, width, total = 0, 640, np.zeros(0)

    def close() -> None:
        if shot:
            shots.append(_Shot(_follow(shot, begin, width), {sign: _lined(shot, sign) for sign in (1, -1)}, len(shot), total / len(shot)))
    for index, (cut, thumb, width, lines) in enumerate(side_by_side(judge, with_shots())):
        if cut:
            close()
            shot, begin = [], index
        total = total + thumb if shot else thumb.copy()
        shot.append(lines)
        if progress is not None:
            progress(index + 1)
    close()
    proven = _run_on(shots)
    result: Lines = {}
    for own, places in zip(shots, proven):
        for track in own.tracks:
            sure = track.sure or not track.belongs and _is_at(track, places)
            if sure or track.through and track.lasts:        # else it is part of a door or a window, most likely
                for at, (x, tilt) in enumerate(zip(track.x, track.tilt)):
                    result.setdefault(track.begin + at, []).append((float(x), float(tilt), track.sign, sure))
    return result


class _Track(NamedTuple):
    """A line in one shot, from ``begin`` on: where it is and how it leans in every picture, and what the shot tells of it."""
    begin: int
    x: np.ndarray
    tilt: np.ndarray
    place: float          # where it is seen, for most of the time
    sign: int
    lasts: bool
    through: bool
    sure: bool
    belongs: bool


class _Shot(NamedTuple):
    tracks: list[_Track]
    lined: dict[int, np.ndarray]    # for bright and for dark lines: at which of the places there is one again and again
    length: int
    look: np.ndarray                # small, what stands still in it


def _place(line: tuple) -> float:
    """Where a line is seen, as a share of the width."""
    return line[0] + line[1] * (line[3] + line[4] + 1 - BANDS) / 2


def _lined(shot: list, sign: int) -> np.ndarray:
    seen = np.sort([_place(line) for lines in shot for line in lines if line[2] == sign])
    return np.searchsorted(seen, PLACES + 0.006, "right") - np.searchsorted(seen, PLACES - 0.006) >= max(LAG, 0.15 * len(shot))


def _is_at(track: _Track, places: list[tuple[float, int]]) -> bool:
    """Is this one of the scratches at those places? A spoke of a wheel that turns, or an arm, stands there for a few pictures as well."""
    return len(track.x) >= LAG and any(sign == track.sign and abs(place - track.place) <= 0.006 for place, sign in places)


def _run_on(shots: list[_Shot]) -> list[list[tuple[float, int]]]:
    """For every shot, the places and signs of the scratches that run through the film there.

    What is proven for one shot holds for the shots around it too, as long as they show something else at that place.
    """
    long = [number for number, shot in enumerate(shots) if shot.length >= 2 * LAG]     # lightning looks like many short shots; they do not count
    around = []
    for number in range(len(shots)):
        at = bisect_left(long, number)
        around.append([other for other in long[max(0, at - SHOTS):at + SHOTS + 1] if other != number])
    proven = [[(track.place, track.sign) for track in own.tracks if not track.belongs and _runs_on(track, own, [shots[other] for other in near])]
              for own, near in zip(shots, around)]
    return [places + [(place, sign) for other in near for place, sign in proven[other] if _alike_around(place, own.look, shots[other].look) < 0.4]
            for own, near, places in zip(shots, around, proven)]


def _runs_on(track: _Track, own: _Shot, others: list[_Shot]) -> bool:
    """Do the shots around have a line at the same place, and so many of them that it cannot be chance?

    A door is in its place again too when the film returns to a room. So every view counts once, however many shots show it, and the view
    around the line itself does not count at all. Where houses, fences and windows give many lines, more views have to agree.
    """
    at = int(np.abs(PLACES - track.place).argmin())
    views: list[tuple[np.ndarray, np.ndarray]] = []
    for shot in others:
        if _alike_around(track.place, own.look, shot.look) >= 0.4:
            continue
        lined = shot.lined[track.sign]
        for number, (look, before) in enumerate(views):
            if _alike_around(track.place, look, shot.look) >= 0.4:
                views[number] = look, before | lined
                break
        else:
            views.append((shot.look, lined))
    hits, by_chance = sum(int(lined[at]) for _, lined in views), sum(float(lined.mean()) for _, lined in views)
    if hits < 2:
        return False
    chance = 1 - sum(exp(-by_chance) * by_chance ** count / factorial(count) for count in range(hits))
    tried = max(1.0, sum(float(lined.mean()) for lined in own.lined.values()) / 0.012)      # about as many lines as this shot has
    return chance * tried < 0.01


def _alike_around(x: float, one: np.ndarray, other: np.ndarray) -> float:
    """How much the pictures are alike in the strip around ``x``: 1 is the same, 0 nothing in common, or nothing to see in one of them."""
    w = one.shape[1]
    strip = slice(max(0, round((x - 0.1) * w)), round((x + 0.1) * w) + 1)
    one, other = (image[:, strip] - image[:, strip].mean() for image in (one, other))
    contrast = float(one.std()), float(other.std())
    return float((one * other).mean()) / (contrast[0] * contrast[1]) if min(contrast) > 3 else 0.0


def _evidence(line: tuple[float, float, int], work: np.ndarray, recent: tuple) -> bool | None:
    """Does the picture on both sides move while the line stays, or the line wander over a still picture?

    A pole moves with the scene behind it. None means that nothing could be measured.
    """
    h, w = work.shape
    x = line[0] * w
    answer = None
    for lag in (2, LAG):
        if len(recent) < lag:
            continue
        old, lines = recent[-lag]
        shift = min((x - other[0] * w for other in lines if other[2] == line[2]), key=abs, default=None)
        if shift is None or abs(shift) > 6:
            continue
        moved = abs(shift)
        scene, belongs = [], False
        for left in (int(x) - 70, int(x) + 7):
            strip = slice(max(0, left), min(w, left + 64))
            if strip.stop - strip.start < 32:
                continue
            before, after = old[:, strip].astype(np.float32), work[:, strip].astype(np.float32)
            (dx, _), response = cv2.phaseCorrelate(before, after, cv2.createHanningWindow(before.shape[::-1], cv2.CV_32F))
            if response > 0.1:
                scene.append(abs(dx))
                belongs |= abs(dx - shift) > 1 and _goes_with(old, work, x, 1 if left > x else -1, shift, dx)
        if len(scene) < 2:
            continue
        lies_on_it = (min(scene) > 1.5 and moved < 0.5 * min(scene)) or (max(scene) < 0.4 and moved > 1.0)
        answer = bool(answer) or (lies_on_it and not belongs)
    return answer


def _own_way(line: tuple, work: np.ndarray, recent: tuple) -> tuple[float, float] | None:
    """How far the line went since the picture before last, and how far the scene on both sides of it."""
    if len(recent) < 2:
        return None
    h, w = work.shape
    old = recent[-2][0]
    x = round(line[0] * w)
    rows = slice(line[3] * h // BANDS, (line[4] + 1) * h // BANDS)
    if x < 24 or x > w - 24:
        return None

    def profile(image: np.ndarray, reach: int) -> np.ndarray:
        middle = (line[3] + line[4] + 1) / 2 - BANDS / 2
        centre = round((line[0] + line[1] * middle) * w)
        part = np.median(image[rows, max(0, centre - reach):centre + reach + 1].astype(np.float32), axis=0)
        return part
    here, there = profile(work, 5), profile(old, 14)
    if len(here) != 11 or len(there) != 29:
        return None
    here, windows_ = here - here.mean(), np.lib.stride_tricks.sliding_window_view(there, 11)
    windows_ = windows_ - windows_.mean(axis=1, keepdims=True)
    misfit = ((windows_ - here) ** 2).mean(axis=1)
    best = int(misfit.argmin())
    if misfit[best] > 0.35 * float((here ** 2).mean()):
        return None                 # not the same line any more
    bend = misfit[best - 1] - 2 * misfit[best] + misfit[best + 1] if 0 < best < len(misfit) - 1 else 0
    exact = best + (0.5 * (misfit[best - 1] - misfit[best + 1]) / bend if bend > 0 else 0)
    scene = []
    for left in (x - 74, x + 11):
        strip = slice(max(0, left), min(w, left + 64))
        if strip.stop - strip.start < 32:
            continue
        before, after = old[rows, strip].astype(np.float32), work[rows, strip].astype(np.float32)
        (dx, _), response = cv2.phaseCorrelate(before, after, cv2.createHanningWindow(before.shape[::-1], cv2.CV_32F))
        if response > 0.1:
            scene.append(dx)
    if len(scene) < 2 or abs(scene[0] - scene[1]) > 0.7:
        return None
    return 9 - exact, float(np.mean(scene))


def _goes_its_own_way(ways: list[tuple[float, float] | None]) -> bool:
    """Can the line be followed at all, and does it move against its surroundings now and then?

    In a still scene a door frame stays as still as a scratch would; only the film trembles in the gate.
    """
    known = np.array([way for way in ways if way is not None])
    return len(known) >= max(4, 0.25 * len(ways)) and float(np.quantile(np.abs(known[:, 0] - known[:, 1]), 0.8)) > 0.5


def _stands_still(ways: list[tuple[float, float] | None]) -> bool:
    """Does nothing move but the line? A dress, a coat and a door that opens have such lines as well, and there are more of them than scratches."""
    scene = [abs(way[1]) for way in ways if way is not None]
    return bool(scene) and float(np.mean(scene)) < 0.35


def _belongs(ways: list[tuple[float, float] | None]) -> bool:
    """Does the line make every movement of its surroundings? Then it is a post or a door frame."""
    known = np.array([way for way in ways if way is not None])
    if len(known) < 5:
        return False
    line, scene = known.T
    apart = line - scene
    if np.median(np.abs(apart - np.median(apart))) > 0.35 or scene.std() < 0.2:
        return False
    return float(np.corrcoef(line, scene)[0, 1]) > 0.7


def _trembles(ways: list[tuple[float, float] | None]) -> bool:
    """Does the line jump to and fro beside its surroundings? A post goes with them, a stick in a hand moves smoothly."""
    known = np.array([way for way in ways if way is not None])
    if len(known) < 8:
        return False
    line, scene = known.T
    if (np.abs(scene) > 1.5).mean() > 0.5:
        return False                # the camera follows something
    pull = float(np.clip(np.cov(scene, line)[0, 1] / max(float(scene.var(ddof=1)), 1e-6), 0, 3)) if scene.std() > 0.5 else 1.0
    apart = line - pull * scene
    size = 1.4826 * float(np.median(np.abs(apart)))
    steps = [None if way is None else way[0] - pull * way[1] for way in ways]
    pairs = np.array([(one, other) for one, other in zip(steps, steps[2:]) if one is not None and other is not None])
    if len(pairs) < 5 or float(np.mean(pairs[:, 0] * pairs[:, 1])) > 0.2 * float(np.mean(np.square(apart))):
        return False
    return size > 0.8 and float((np.abs(apart) > 1).mean()) > 0.4


def _goes_with(old: np.ndarray, work: np.ndarray, x: float, side: int, line: float, scene: float) -> bool:
    """Is the picture right beside the line carried along with the line? Then it is the edge of a rope or a post."""
    h, w = work.shape
    edges = round(x + 5 * side), round(x + 21 * side)
    left, right, slack = min(edges), max(edges), 6
    if left < 0 or right > w:
        return False
    strip = work[slack:h - slack, left:right]

    def misfit(shift: float) -> float:
        first, last = max(0, round(left - shift) - 1), min(w, round(right - shift) + 1)
        if last - first < right - left:
            return np.inf
        return float(np.sqrt(cv2.matchTemplate(old[:, first:last], strip, cv2.TM_SQDIFF).min() / strip.size))
    return misfit(line) + 1 < 0.4 * misfit(scene)


def _ridge(gray: np.ndarray, flank: int = 5) -> np.ndarray:
    """How far a column is brighter (or darker) than the picture on both of its sides."""
    level = cv2.blur(gray, (3, 1))
    left, right = gray - np.roll(level, flank, 1), gray - np.roll(level, -flank, 1)
    ridge = np.where(left * right > 0, np.sign(left) * np.minimum(np.abs(left), np.abs(right)), 0)
    ridge[:, :flank + 2] = 0
    ridge[:, -flank - 2:] = 0
    return ridge


def _in_a_row(seen: Iterable[bool]) -> int:
    longest = run = 0
    for one in seen:
        run = run + 1 if one else 0
        longest = max(longest, run)
    return longest


def _lines(gray: np.ndarray) -> list[tuple[float, float, int]]:
    """Lines that run through a good part of the height without a gap: (x at mid height, tilt per band, sign, first and last band)."""
    h, w = gray.shape
    size = h // BANDS
    if size < 4 or w < 32:
        return []
    ridge = _ridge(gray)
    bands = np.stack([np.median(ridge[k * size:(k + 1) * size], axis=0) for k in range(BANDS)])
    spread = 1.4826 * np.median(np.abs(bands - np.median(bands, axis=1, keepdims=True)), axis=1, keepdims=True) + 0.5
    found = []
    for sign in (1, -1):
        hits = sign * bands > np.maximum(3.5, 3 * spread)
        votes = cv2.dilate(hits.astype(np.uint8), np.ones((1, 7), np.uint8)).mean(axis=0)
        strength = np.where(hits, np.abs(bands), 0).sum(axis=0)
        order = np.flatnonzero(votes >= PART / BANDS)
        while order.size:
            top = order[np.argmax(strength[order] + 100 * votes[order])]
            order = order[np.abs(order - top) > 6]
            lo = max(0, top - 4)
            part = np.where(hits[:, lo:top + 5], np.abs(bands[:, lo:top + 5]), 0)
            seen = part.max(axis=1) > 0
            if seen.sum() < 0.6 * BANDS and _in_a_row(seen) < PART:
                continue
            place = lo + part.argmax(axis=1)[seen]
            rows = np.flatnonzero(seen) - (BANDS - 1) / 2
            tilt, x = np.polyfit(rows, place, 1)
            if np.sqrt(np.mean((np.polyval((tilt, x), rows) - place) ** 2)) < 1.2:
                found.append((float(x) / w, float(tilt) / w, sign, int(np.flatnonzero(seen)[0]), int(np.flatnonzero(seen)[-1]), int(seen.sum())))
    return found


def _follow(shot: list, begin: int, width: int) -> list[_Track]:
    """Link the lines of one shot over time."""
    reach = max(0.004, 2 / width)
    tracks: list[dict[int, tuple]] = []
    active: list[dict[int, tuple]] = []
    found = []
    for t, lines in enumerate(shot):
        active = [track for track in active if t - next(reversed(track)) <= 5]
        free = list(lines)
        for track in active:
            last = track[next(reversed(track))]
            match = min((line for line in free if line[2] == last[2]), key=lambda line: abs(line[0] - last[0]), default=None)
            if match is not None and abs(match[0] - last[0]) <= reach:
                track[t] = match
                free.remove(match)
        for line in free:
            track = {t: line}
            tracks.append(track)
            active.append(track)
    for track in tracks:
        times = np.array(list(track))
        share = len(times) / (times[-1] - times[0] + 1)
        if len(times) < 3 or share < 0.4:
            continue
        lasts = len(times) >= LAG and share >= 0.6
        evidence = [line[6] for line in track.values() if line[6] is not None]
        through = np.median([line[5] for line in track.values()]) >= 0.6 * BANDS
        sure = through and sum(evidence) >= max(3, 0.25 * len(evidence))
        ways = [track[t][7] if t in track else None for t in range(times[0], times[-1] + 1)]
        belongs = _belongs(ways)
        sure = lasts and not _stands_still(ways) and ((sure and _goes_its_own_way(ways) and not belongs) or _trembles(ways))
        # In one picture a short piece gives a poor slant; over some pictures it hardly changes.
        slants = np.array([line[1] for line in track.values()])
        slants = np.array([np.median(slants[max(0, at - 4):at + 5]) for at in range(len(slants))])
        middles = np.array([(line[3] + line[4] + 1 - BANDS) / 2 for line in track.values()])
        places = np.array([_place(line) for line in track.values()])
        span = np.arange(times[0], times[-1] + 1)
        x = np.interp(span, times, places - slants * middles)
        tilt = np.interp(span, times, slants)
        found.append(_Track(begin + int(times[0]), x, tilt, float(np.median(places)), track[int(times[0])][2], lasts, bool(through), bool(sure), belongs))
    return found


def scratch_masks(gray: np.ndarray, lines: list[tuple[float, float, int, bool]]) -> tuple[np.ndarray, np.ndarray]:
    """Draw the lines at full size, as wide as each really is: (certain scratches, uncertain lines)."""
    h, w = gray.shape
    sure, unsure = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    half = max(4, round(h * 0.008))    # widest half of a scratch
    stray = max(2, round(h / 200))     # how far a band may lie beside the straight line
    flank = 3
    offsets = np.arange(-half - stray - flank, half + stray + flank + 1)
    image = gray.astype(np.float32)
    for x, tilt, sign, certain in lines:
        bands = []
        for k in range(BANDS):
            rows = np.arange(k * h // BANDS, (k + 1) * h // BANDS)
            centre = np.round((x + tilt * (rows / h * BANDS - BANDS / 2)) * w).astype(int)
            cols = centre[:, None] + offsets
            if cols.min() < 0 or cols.max() >= w:
                continue
            strip = image[rows[:, None], cols]
            base = np.linspace(strip[:, :flank].mean(axis=1), strip[:, -flank:].mean(axis=1), len(offsets), axis=1)
            profile = sign * np.median(strip - base, axis=0)
            peak = half + flank + int(np.argmax(profile[half + flank:half + flank + 2 * stray + 1]))
            if profile[peak] >= 2.5:
                bands.append((rows, centre + offsets[peak], profile[peak - half:peak + half + 1]))
        if len(bands) < (PART if certain else BANDS / 2):
            continue
        # One width for the whole line: where it crosses a post or a door frame, that must stay.
        shape = np.median([profile for _, _, profile in bands], axis=0)
        on = shape > max(1.5, 0.2 * shape[half])
        left = next((d for d in range(1, half + 1) if not on[half - d]), half)
        right = next((d for d in range(1, half + 1) if not on[half + d]), half)
        target = sure if certain else unsure
        for rows, centre, _ in bands:
            target[rows[:, None], np.clip(centre[:, None] + np.arange(-left, right + 1), 0, w - 1)] = 255
    return sure, unsure


class Damage(NamedTuple):
    image: np.ndarray
    dust: np.ndarray
    scratch: np.ndarray
    uncertain: np.ndarray
    note: str
    starts_shot: bool


def find_damage(images: Iterable[np.ndarray], lines: Lines, sensitivity: float = 0.65) -> Iterator[Damage]:
    aligner = Aligner()

    def look(index: int, near: dict[int, Frame]) -> Damage:
        dust, note = find_dust(near, aligner, sensitivity)
        sure, unsure = scratch_masks(near[0].gray, lines.get(index, []))
        return Damage(near[0].image, dust, sure, unsure, note, near[0].starts_shot)
    yield from side_by_side(look, windows(load(images)))


def repair(images: Iterable[np.ndarray], masks: Iterable[np.ndarray], radius: int = 3) -> Iterator[np.ndarray]:
    """Fill the masked areas from the neighbouring frames, and from the surroundings where those have nothing."""
    aligner = Aligner()
    yield from side_by_side(_repair_frame, ((near, aligner, radius) for _, near in windows(load(images, masks))))


def _repair_frame(near: dict[int, Frame], aligner: Aligner, radius: int) -> np.ndarray:
    image, mask = near[0].image, near[0].mask
    if not mask.any():
        return image
    result = image.copy()
    open_ = mask.copy()
    pair = neighbours(near)
    if pair is not None:
        h, w = mask.shape
        fills, usable = [], []
        size = 2 * round(h / 16) + 1
        around = (~mask).astype(np.float32)
        halo = np.ones((margin(2, h / 480),) * 2, np.uint8)
        for key, to in zip(pair, aligner.fields(near, pair)[:2]):
            fill = aligner._warp(near[key].image, to, cv2.INTER_CUBIC).astype(np.float32)
            damaged = aligner._warp(cv2.dilate(near[key].mask.astype(np.uint8), halo), to) > 0
            # Match the brightness of the surroundings, so that flicker leaves no visible patch.
            seen = around * ~damaged
            weight = cv2.blur(seen, (size, size))
            offset = cv2.blur((image - fill) * seen[..., None], (size, size)) / np.maximum(weight, 1e-3)[..., None]
            fills.append(np.clip(fill + offset, 0, 255))
            usable.append(~damaged & (weight > 0.02))
        differ = cv2.GaussianBlur(np.abs(fills[0] - fills[1]).max(axis=2), (0, 0), 1.5)
        noise = float(np.median(differ[~mask])) if (~mask).any() else 0.0
        agree = differ < max(10.0, 4 * noise)
        first = mask & usable[0] & (agree | ~usable[1])
        second = mask & usable[1] & (agree | ~usable[0])
        result[first] = np.round(fills[0][first]).astype(np.uint8)
        result[second] = np.round(fills[1][second]).astype(np.uint8)
        open_ &= ~(first | second)
    if open_.any():
        result[open_] = cv2.inpaint(result, open_.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)[open_]
    return result
