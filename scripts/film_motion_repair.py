"""Motion-compensated detection and repair of dust, blotches and running vertical scratches.

Dust sits on one frame only, so it differs from both neighbouring frames once their motion is
undone. A running scratch stays at the same place on the screen while the scene moves behind it.
Everything is streamed: a few frames are held, never a whole shot.
"""
from __future__ import annotations

import ctypes
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, NamedTuple

import cv2
import numpy as np

REACH = 3            # frames kept on each side; two neighbours plus one repeated frame
FAR = 110           # 480ths of the picture height that a thing flying past is searched
WORK_HEIGHT = 480    # motion and scratch lines are estimated at this height
BANDS = 8            # a scratch is followed in this many horizontal bands
LAG = 8              # frames over which a line is compared with the motion of the scene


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
    centre = before[dy:h - dy, dx:w - dx]
    return float(cv2.matchTemplate(after, centre, cv2.TM_CCOEFF_NORMED).max()) >= 0.5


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
    light = [_grid_median(x - image) for image in (a, b)]     # flicker, flash or fade between the frames
    a += light[0]
    b += light[1]
    rest = np.abs(x - (a + b) / 2)
    noise = np.maximum(1.4826 * _grid_median(rest), 1.0)
    if float(np.median(noise[::8, ::8])) > 14:
        return empty, 'motion could not be followed'

    level = 1.65 - sensitivity
    low, high = np.minimum(a, b), np.maximum(a, b)
    outside = x - np.clip(x, low, high)
    outside = np.abs(cv2.GaussianBlur(outside, (0, 0), 0.8 * max(1.0, unit / 2.25)))
    agree = cv2.GaussianBlur(np.abs(a - b), (0, 0), 1.5 * max(1.0, unit / 2.25)) < np.maximum(8, 3 * noise)
    agree &= error < 1.0
    if pair[0] * pair[1] > 0:
        # Both neighbours lie on one side: background that a moving thing is about to cover looks like
        # dust, so only accept regions that move with the camera.
        agree &= cv2.dilate(own_motion, np.ones((margin(6, unit),) * 2, np.uint8)) < 0.7
    still = np.zeros((h, w), bool)     # a title over a moving picture stays where it is
    for key, lift in zip(pair, light):
        still |= np.abs(x - near[key].gray - lift) < np.maximum(6, 2.5 * noise)
    strong = agree & (outside > np.maximum(12, 4 * noise) * level)
    weak = agree & (outside > np.maximum(5, 2 * noise) * level)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    keep &= (stats[:, 4] >= max(3, 1.5 * unit * unit)) & (stats[:, 4] <= 0.02 * h * w)
    keep &= (stats[:, 3] < h / 8) | (stats[:, 3] < 6 * stats[:, 2])     # a post or wire that passes by
    inner, outer = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin(r, unit),) * 2) for r in (2, 7))
    pad = max(8, round(8 * unit))
    moving = np.zeros(count, bool)
    for label in np.flatnonzero(keep):
        left, top, width, height = stats[label, :4]
        rows = slice(max(0, top - pad), top + height + pad)
        cols = slice(max(0, left - pad), left + width + pad)
        spot = (labels[rows, cols] == label).astype(np.uint8)
        ring = (cv2.dilate(spot, outer) > 0) & (cv2.dilate(spot, inner) == 0)
        around = rest[rows, cols][ring]
        if around.size and rest[rows, cols][spot > 0].mean() < 4 * np.percentile(around, 80):
            keep[label] = False
        elif still[rows, cols][spot > 0].mean() > 0.5:
            keep[label] = False
        elif _seen_elsewhere(near, pair, (a, b), (rows, cols), spot, x, light, unit):
            moving[label] = True
    keep &= ~_streaks(labels, stats, keep, unit) & ~moving
    if moving.any() and keep.any():
        # Rain, snow, leaves or glitter: where most small things move, the rest of them do so too.
        def close(chosen: np.ndarray) -> np.ndarray:
            return (np.linalg.norm(centres[keep][:, None] - centres[chosen][None], axis=2) < 100 * unit).sum(axis=1)
        crowded = close(moving) >= np.maximum(3, close(keep))
        keep[np.flatnonzero(keep)[crowded]] = False
    mask = keep[labels].astype(np.uint8) * 255
    if np.count_nonzero(mask) > 0.05 * h * w:
        return empty, 'too much of the frame differs from its neighbours'
    grow = max(1, round(unit))
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=grow), ''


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

    def middle(reach: float = 0) -> np.ndarray:
        return (view(aligned[0], reach) + view(aligned[1], reach)) / 2
    missing = (patch - middle()) ** 2
    # Uneven speed: the same thing a few pixels beside its expected place.
    if float(lowest(middle(6), whole).min()) < 0.45 * float((whole * whole * missing).sum()):
        return True
    contrast = float((patch * core).sum() - (patch * ring).sum())
    reach, around = round(FAR * unit), round(40 * unit / shrink)
    found = []
    for key, values in zip(pair, light):
        area = near[key].gray[max(0, top - reach):top + height + reach, max(0, left - reach):left + width + reach]
        area = cv2.copyMakeBorder(area, max(0, reach - top), max(0, top + height + reach - x.shape[0]),
                                  max(0, reach - left), max(0, left + width + reach - x.shape[1]), cv2.BORDER_REPLICATE)
        area = scaled(area) + float(values[top + height // 2, left + width // 2])
        differs = lowest(area, inside) / max(float((inside * inside * missing).sum()), 1e-6)
        alike = differs < 0.35
        if alike.any():
            # It must also stand out from its surroundings there; any bright wall resembles bright dust.
            alike &= cv2.matchTemplate(area, core - ring, cv2.TM_CCORR) * np.sign(contrast) > 0.5 * abs(contrast)
        nearby = tuple(slice(max(0, size // 2 - around), size // 2 + around + 1) for size in alike.shape)
        if (alike & (differs < 0.15))[nearby].any():
            return True
        found.append(alike)
    if pair[0] * pair[1] > 0:
        return False
    # Further away chance likenesses are common, so it must fly past: as far ahead in one as behind in the other.
    slack = np.ones((margin(4, unit / shrink),) * 2, np.uint8)
    return bool((found[0] & (cv2.dilate(found[1].astype(np.uint8), slack)[::-1, ::-1] > 0)).any())


def survey_scratches(images: Iterable[np.ndarray], progress: Callable[[int], Any] | None = None) -> Lines:
    """Follow narrow vertical lines through every shot and tell scratches from parts of the scene."""
    def look(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        work = _small(gray, WORK_HEIGHT)
        return thumbnail(gray), work, _lines(work.astype(np.float32))

    def with_shots() -> Iterator[tuple[bool, np.ndarray, list, tuple]]:
        recent: deque[tuple[np.ndarray, list]] = deque(maxlen=LAG)
        previous = None
        for thumb, work, found in side_by_side(look, ((image,) for image in images)):
            cut = previous is not None and not same_shot(previous, thumb)
            if cut:
                recent.clear()
            yield cut, work, found, tuple(recent)
            recent.append((work, found))
            previous = thumb

    def judge(cut: bool, work: np.ndarray, found: list, recent: tuple) -> tuple[bool, list[tuple]]:
        return cut, [(*line, _evidence(line, work, recent)) for line in found]

    result: Lines = {}
    shot: list[list[tuple]] = []
    begin = 0
    for index, (cut, lines) in enumerate(side_by_side(judge, with_shots())):
        if cut:
            _follow(shot, begin, result)
            shot, begin = [], index
        shot.append(lines)
        if progress is not None:
            progress(index + 1)
    _follow(shot, begin, result)
    return result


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


def _lines(gray: np.ndarray) -> list[tuple[float, float, int]]:
    """Lines that run through most of the height: (x at mid height, tilt per band, sign)."""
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
        order = np.flatnonzero(votes >= 0.6)
        while order.size:
            top = order[np.argmax(strength[order] + 100 * votes[order])]
            order = order[np.abs(order - top) > 6]
            lo = max(0, top - 4)
            part = np.where(hits[:, lo:top + 5], np.abs(bands[:, lo:top + 5]), 0)
            seen = part.max(axis=1) > 0
            if seen.sum() < 0.6 * BANDS:
                continue
            place = lo + part.argmax(axis=1)[seen]
            rows = np.flatnonzero(seen) - (BANDS - 1) / 2
            tilt, x = np.polyfit(rows, place, 1)
            if np.sqrt(np.mean((np.polyval((tilt, x), rows) - place) ** 2)) < 1.2:
                found.append((float(x) / w, float(tilt) / w, sign))
    return found


def _follow(shot: list, begin: int, result: Lines) -> None:
    """Link the lines of one shot over time and keep those that last."""
    tracks: list[dict[int, tuple]] = []
    active: list[dict[int, tuple]] = []
    for t, lines in enumerate(shot):
        active = [track for track in active if t - next(reversed(track)) <= 5]
        free = list(lines)
        for track in active:
            last = track[next(reversed(track))]
            match = min((line for line in free if line[2] == last[2]), key=lambda line: abs(line[0] - last[0]), default=None)
            if match is not None and abs(match[0] - last[0]) <= 0.004:
                track[t] = match
                free.remove(match)
        for line in free:
            track = {t: line}
            tracks.append(track)
            active.append(track)
    for track in tracks:
        times = np.array(list(track))
        if len(times) < LAG or len(times) < 0.6 * (times[-1] - times[0] + 1):
            continue
        evidence = [line[3] for line in track.values() if line[3] is not None]
        sure = sum(evidence) >= max(3, 0.25 * len(evidence))
        span = np.arange(times[0], times[-1] + 1)
        x = np.interp(span, times, [line[0] for line in track.values()])
        tilt = np.interp(span, times, [line[1] for line in track.values()])
        for t, position, slope in zip(span, x, tilt):
            result.setdefault(begin + int(t), []).append((float(position), float(slope), track[int(times[0])][2], sure))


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
        if len(bands) < BANDS / 2:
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
