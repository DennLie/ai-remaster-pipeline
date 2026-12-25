"""Does the coloured film show the colours that were decided on?

Every shot is compared with its own coloured stills: optical flow finds the same place in the still and
in the film, and there the colours have to agree. Each finding names the frame that shows it best.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from .color_science import colour_in_light

WIDTH = 320
SAMPLES = 12
# Chroma in CIE Lab: below COLOURLESS a place counts as grey in the still, too.
COLOURLESS = 8.0
# Places count as the same when flow brings their brightness (L of CIE Lab) at least this close.
SAME_LIGHT = 9.0
LIMITS = {  # code: (look at it, wrong)
    "GREY": (0.25, 0.5),
    "OTHER_COLOUR": (8.0, 14.0),
    "COLOUR_JUMP": (4.0, 8.0),
    "OBJECT_COLOUR": (12.0, 20.0),
    # Shots with nothing in common measure 0.5 to 0.8. Guessed colours are worth a look, never a failure.
    "NOT_IN_STILL": (0.5, 1.1),
}


@dataclass(frozen=True)
class Finding:
    code: str
    status: str  # "warn" or "fail"
    frame: int  # counted from the start of the shot
    value: float
    text: str


@dataclass
class ShotCheck:
    status: str = "pass"
    findings: list[Finding] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def judge(self, code: str, value: float, frame: int, text: str) -> None:
        self.metrics[code.lower()] = round(max(value, self.metrics.get(code.lower(), 0.0)), 3)
        look, wrong = LIMITS[code]
        if value < look:
            return
        status = "fail" if value >= wrong else "warn"
        self.findings.append(Finding(code, status, frame, round(value, 3), text))
        if status == "fail" or self.status == "pass":
            self.status = status

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Picture:
    lab: np.ndarray
    grey: np.ndarray

    @classmethod
    def of(cls, rgb: np.ndarray, size: tuple[int, int] | None = None) -> Picture:
        height, width = rgb.shape[:2]
        size = size or (WIDTH, max(16, round(height * WIDTH / width / 2) * 2))
        if (width, height) != size:
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        return cls(lab, np.clip(lab[..., 0] * 2.55, 0, 255).astype(np.uint8))


@dataclass(frozen=True)
class Comparison:
    seen: float  # share of the picture that the still shows as well
    distance: float  # how far the colours are apart there
    grey: float  # share of the coloured places that turned grey


def compare(frame: Picture, still: Picture) -> Comparison:
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(frame.grey, still.grey, None)
    height, width = frame.grey.shape
    columns, rows = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x, y = columns + flow[..., 0], rows + flow[..., 1]
    there = cv2.remap(still.lab, x, y, cv2.INTER_LINEAR)
    # Compare the brightness of small patches: a flat wall alone proves nothing, but does no harm either.
    light = cv2.blur(frame.lab[..., 0] - there[..., 0], (7, 7))
    close = min(SAME_LIGHT, max(3.0, 0.5 * float(frame.lab[..., 0].std())))  # dark films differ less
    same = (x >= 0) & (y >= 0) & (x < width) & (y < height) & (np.abs(light - np.median(light)) < close)
    if same.mean() < 0.02:
        return Comparison(float(same.mean()), 0.0, 0.0)
    here = cv2.blur(frame.lab[..., 1:], (5, 5))
    there = cv2.blur(there[..., 1:], (5, 5))
    chroma_here, chroma_there = np.hypot(here[..., 0], here[..., 1]), np.hypot(there[..., 0], there[..., 1])
    coloured = same & (chroma_there > COLOURLESS)
    grey = float((chroma_here[coloured] < 0.35 * chroma_there[coloured]).mean()) if coloured.mean() > 0.02 else 0.0
    apart = np.hypot(here[..., 0] - there[..., 0], here[..., 1] - there[..., 1])
    return Comparison(float(same.mean()), float(apart[same].mean()), grey)


def _blocks(picture: Picture) -> np.ndarray:
    return cv2.resize(picture.lab, (16, 9), interpolation=cv2.INTER_AREA)


def check_shot(
    frames: Iterable[np.ndarray], count: int, stills: list[tuple[int, np.ndarray]],
    objects: Iterable[tuple[str, tuple[float, ...], Any]] = (),
) -> ShotCheck:
    """``frames`` are the RGB pictures of the shot in order, ``stills`` its coloured stills by frame.

    ``objects`` are (name, a, b and L* that the Color Bible asks for, function from frame and size to a mask).
    """
    result = ShotCheck()
    count = max(1, count)
    sampled = {round(position) for position in np.linspace(0, count - 1, min(SAMPLES, count))} | {
        frame for frame, _still in stills if 0 <= frame < count
    }
    pictures: dict[int, Picture] = {}
    before: np.ndarray | None = None
    jump, jump_at, seen_frames = 0.0, 0, 0
    objects = list(objects)
    apart: dict[str, list[tuple[float, int]]] = {}
    for number, rgb in enumerate(frames):
        seen_frames += 1
        picture = Picture.of(rgb)
        blocks = _blocks(picture)
        if before is not None:
            change = np.abs(blocks - before).reshape(-1, 3)
            shift = float(np.median(np.hypot(change[:, 1], change[:, 2])))
            # When the brightness changes everywhere as well, it is a flash or a missed cut.
            if shift > jump and float(np.median(change[:, 0])) < 6.0:
                jump, jump_at = shift, number
        before = blocks
        if number in sampled:
            pictures[number] = picture
            for name, wanted, mask_at in objects:
                mask = mask_at(number, *picture.grey.shape)
                if mask is not None and np.count_nonzero(mask) >= 40:
                    light, a, b = np.median(picture.lab[mask > 0], axis=0)
                    share = float(colour_in_light(light, wanted[2])) if len(wanted) > 2 else 1.0
                    apart.setdefault(name, []).append((float(np.hypot(a - share * wanted[0], b - share * wanted[1])), number))
    if not pictures:
        result.status = "fail"
        result.findings.append(Finding("NO_PICTURE", "fail", 0, 0.0, "The coloured film has no picture for this shot."))
        return result
    if not stills:
        result.status = "fail"
        result.findings.append(Finding("NO_STILL", "fail", 0, 0.0, "There is no coloured still for this shot, so its colours are not decided."))
        return result
    size = next(iter(pictures.values())).grey.shape[::-1]
    references = [Picture.of(still, size) for _frame, still in stills]
    best = {number: max((compare(picture, still) for still in references), key=lambda item: item.seen) for number, picture in pictures.items()}
    clear = {number: item for number, item in best.items() if item.seen >= 0.25}
    hidden = max(best, key=lambda number: 1 - best[number].seen)
    result.judge("NOT_IN_STILL", 1 - best[hidden].seen, hidden, "Much of the picture is not in any coloured still, so its colours are guessed. Another still at this frame helps.")
    if clear:
        grey = max(clear, key=lambda number: clear[number].grey)
        result.judge("GREY", clear[grey].grey, grey, f"{clear[grey].grey:.0%} of the coloured places turned grey.")
        other = max(clear, key=lambda number: clear[number].distance)
        result.judge("OTHER_COLOUR", clear[other].distance, other, "The colours differ from the coloured still.")
    result.judge("COLOUR_JUMP", jump, jump_at, "The colours change from one frame to the next.")
    for name, distances in apart.items():
        value = float(np.median([distance for distance, _number in distances]))
        result.judge("OBJECT_COLOUR", value, max(distances)[1], f"{name} does not have its colour from the Color Bible.")
    result.findings.sort(key=lambda item: item.status != "fail")
    return result


def read_frames(command: list[str], width: int, height: int) -> Iterator[np.ndarray]:
    """Pictures from an FFmpeg command that writes rgb24 of this size to its output."""
    import subprocess

    size = width * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout
        try:
            while len(data := process.stdout.read(size)) == size:
                yield np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        finally:
            process.kill()
