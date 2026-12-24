"""How damaged is each scene? Noise, flicker, weave, dust and scratches, measured on the film itself.

The film is read once. Every four seconds of a scene ARP takes a closer look at a short run of pictures. What a look
finds is stored as plain numbers, so that scenes can be split and joined later without reading the film again.
"""
from __future__ import annotations

import multiprocessing
import os
from bisect import bisect_left
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

import film_motion_repair as repair
import motion_clean as clean

RUN = 40                   # pictures of one look
EVERY = 96                 # a look begins at the start of a scene and then after this many pictures
CLOSE = 4, 30              # pictures of a look that are searched for noise and dust
HEIGHT = 270               # light and movement are followed at this height
PLACES = 3, 4              # places of the picture whose movement is compared
SWING = 1, 2, 3, 3, 3, 2, 1

# From here on a finding is worth a repair, and from here on it is strong. Calibrated on film damaged on purpose.
LEVELS = {
    "noise": (1.6, 8.0),         # standard deviation of the brightness, of 255
    "flicker": (0.8, 3.0),       # percent of brightness from picture to picture
    "weave": (0.3, 0.6),         # percent of the picture height
    "dust": (1.5, 8.0),          # spots in a picture
    "scratches": (0.45, 2.0),    # lines in a picture
}

# Dirt belongs to the print, not to a scene. A film that shows a spot in this share of its pictures is worth cleaning,
# even if no scene stands out. A clean film full of quick movement can reach it too: light dirt and false finds differ
# neither in number nor in size nor in contrast. That costs time, but hardly changes the picture.
LIGHT_DUST = 0.25


@dataclass
class Look:
    """What a run of pictures shows. None: this could not be measured here."""
    at: int
    count: int
    noise: float | None = None
    flicker: float | None = None
    weave: float | None = None
    dust: float | None = None
    scratches: float | None = None


@dataclass
class _Run:
    at: int
    smalls: list[np.ndarray] = field(default_factory=list)
    grays: dict[int, np.ndarray] = field(default_factory=dict)


def _wanted(place: int) -> bool:
    return any(abs(place - close) <= repair.REACH for close in CLOSE)


def _light_and_movement(smalls: list[np.ndarray]) -> tuple[float | None, float | None]:
    """Flicker in percent, and weave in percent of the picture height."""
    if len(smalls) < 12:
        return None, None
    h, w = smalls[0].shape
    height = min(HEIGHT, h)
    size = max(16, round(w * height / h)), height
    pictures = [clean.Frame(None, None, cv2.GaussianBlur(cv2.resize(small, size, interpolation=cv2.INTER_AREA), (0, 0), 1.0), None) for small in smalls]
    motion = clean.Motion(size[1], size[0])
    changes, steps = [np.zeros(clean.GRID, np.float32)], [np.zeros((PLACES[0] * PLACES[1], 2))]
    for before, here in zip(pictures, pictures[1:]):
        flow = motion.between(here, before)
        changes.append(clean.change_of_light(before, here, motion, flow))
        steps.append(_movement(here.small, flow))
    path = np.cumsum(np.stack(changes), axis=0, dtype=np.float64)
    uneven = np.abs(clean.slow_part(path) - path)[2:-2].reshape(len(path) - 4, -1)
    # Flicker goes on all the time. An explosion or a flash is over in less than half of the pictures.
    usual = np.minimum(1.4826 * np.median(uneven, axis=0), 2.2 * np.quantile(uneven, 0.35, axis=0))
    return 100 * float(np.median(usual)), 100 * _swing(np.stack(steps)) / height


def _spread(values: np.ndarray) -> np.ndarray:
    """Standard deviation without the few largest values of each column."""
    apart = np.sort(np.abs(values - np.median(values, axis=0)), axis=0)[:max(3, round(0.9 * len(values)))]
    return 1.25 * np.sqrt((apart ** 2).mean(axis=0))


def _movement(picture: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """How far every place of the picture moved, read where it has enough detail to tell; else unknown."""
    detail = cv2.absdiff(picture, cv2.GaussianBlur(picture, (0, 0), 4))
    clear = detail > max(4, np.percentile(detail, 70))
    h, w = picture.shape
    result = np.full((PLACES[0] * PLACES[1], 2), np.nan)
    for row in range(PLACES[0]):
        for column in range(PLACES[1]):
            place = slice(row * h // PLACES[0], (row + 1) * h // PLACES[0]), slice(column * w // PLACES[1], (column + 1) * w // PLACES[1])
            if clear[place].mean() > 0.05:
                result[row * PLACES[1] + column] = np.median(flow[place][clear[place]], axis=0)
    return result


def _swing(steps: np.ndarray) -> float | None:
    """How far the whole picture jumps back and forth. The camera, or a thing in the picture, moves on more calmly."""
    known = np.isfinite(steps[1:]).all(axis=(0, 2))
    if known.sum() < 3:
        return 0.0
    where = np.cumsum(steps[:, known], axis=0)
    weights = np.array(SWING, float) / sum(SWING)
    # What is left after a short average is the jump of single pictures.
    jumps = where[3:-3] - sum(weight * where[3 + step:len(where) - 3 + step] for step, weight in zip(range(-3, 4), weights))
    together = np.median(jumps, axis=1)
    apart = np.median(_spread((jumps - together[:, None]).reshape(len(jumps), -1)))
    # In weave all places jump alike; where each goes its own way, things move in the scene.
    return float(np.sqrt(max(0.0, float((_spread(together) ** 2).sum()) - 2 * float(apart) ** 2)))


def _close(run: _Run) -> tuple[float | None, float | None]:
    """Noise and dust of some pictures at full size."""
    noise, dust = [], []
    pieces: list[tuple[int, list[np.ndarray]]] = []
    for close in CLOSE:
        middle = min(close, len(run.smalls) // 2) if close == CLOSE[0] else close
        around = [place for place in range(middle - repair.REACH, middle + repair.REACH + 1) if place in run.grays]
        if middle in around and len(around) >= 5:
            pieces.append((around.index(middle), [run.grays[place] for place in around]))
    for middle, grays in pieces:
        near = next(near for index, near in repair.windows(repair.load(grays)) if index == middle)
        mask, reason = repair.find_dust(near, repair.Aligner())
        if not reason:
            dust.append(cv2.connectedComponents(mask)[0] - 1)
        others = clean.others(near, 1)
        if others:
            here, there = (near[step].gray.astype(np.float32) for step in (0, others[0]))
            motion = clean.Motion(*here.shape)
            curve = clean.noise_curve(here, motion.fetch(there, motion.between(near[0], near[others[0]]), cv2.INTER_NEAREST))
            if curve is not None:
                noise.append(clean.noise_level(curve))
    return float(np.median(noise)) if noise else None, float(np.mean(dust)) if dust else None


def _look(run: _Run) -> Look:
    flicker, weave = _light_and_movement(run.smalls)
    noise, dust = _close(run)
    scratches = None
    if len(run.smalls) >= 2 * repair.LAG:
        lines = repair.survey_scratches(run.smalls)
        scratches = sum(line[3] for found in lines.values() for line in found) / len(run.smalls)
    return Look(run.at, len(run.smalls), noise, flicker, weave, dust, scratches)


class Survey:
    """Is shown every picture of the film in turn and looks closer now and then, beside the reading.

    The looks need processes of their own: they consist of many small steps, of which Python does one at a time.
    """

    def __init__(self, workers: int | None = None):
        self.workers = max(1, min(6, (os.cpu_count() or 2) - 1)) if workers is None else workers
        self.pool = ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), cv2.setNumThreads, (1,)) if self.workers else None
        self.running: deque[Future] = deque()
        self.looks: list[Look] = []
        self.run: _Run | None = None
        self.count = self.begin = 0
        self.thumb: np.ndarray | None = None

    def see(self, gray: np.ndarray) -> None:
        thumb = repair.thumbnail(gray)
        if self.thumb is None or not repair.same_shot(self.thumb, thumb):
            self._finish()
            self.begin = self.count
        self.thumb = thumb
        place = (self.count - self.begin) % EVERY
        if place == 0:
            self._finish()
            self.run = _Run(self.count)
        if self.run is not None:
            self.run.smalls.append(repair._small(gray, repair.WORK_HEIGHT))
            if _wanted(place):
                self.run.grays[place] = gray
            if place == RUN - 1:
                self._finish()
        self.count += 1

    def _finish(self) -> None:
        run, self.run = self.run, None
        if run is None:
            return
        if self.pool is None:
            self.looks.append(_look(run))
            return
        self.running.append(self.pool.submit(_look, run))
        while len(self.running) > self.workers + 1 or self.running and self.running[0].done():
            self.looks.append(self.running.popleft().result())

    def close(self) -> list[Look]:
        self._finish()
        while self.running:
            self.looks.append(self.running.popleft().result())
        if self.pool is not None:
            self.pool.shutdown()
        return self.looks


def of_scene(looks: list[Look], start: int, end: int) -> dict[str, float]:
    """The findings of a scene. One without a look of its own is judged like the pictures just before it."""
    first, last = (bisect_left(looks, at, key=lambda look: look.at) for at in (start, end))
    own = looks[first:last] or looks[max(0, last - 1):last]
    result = {}
    for name in LEVELS:
        known = [(getattr(look, name), look.count) for look in own if getattr(look, name) is not None]
        if known:
            values, counts = np.array(known, float).T
            result[name] = round(float((values * counts).sum() / counts.sum()), 2)
    return result


def lightly_dirty(looks: list[Look]) -> bool:
    """Whether there is a spot to see here and there all over the film. One very dirty scene is not enough."""
    seen = [min(look.dust, 1.0) for look in looks if look.dust is not None]
    return bool(seen) and sum(seen) / len(seen) >= LIGHT_DUST


def level(name: str, value: float | None) -> int:
    """0: nothing to repair, 1: visible, 2: strong."""
    return 0 if value is None else sum(value >= limit for limit in LEVELS[name])


def as_rows(looks: Iterable[Look]) -> list[dict[str, Any]]:
    return [{key: round(value, 3) if isinstance(value, float) else value for key, value in asdict(look).items()} for look in looks]


def from_rows(rows: Iterable[dict[str, Any]]) -> Iterator[Look]:
    names = Look.__dataclass_fields__
    return (Look(**{key: value for key, value in row.items() if key in names}) for row in rows)
