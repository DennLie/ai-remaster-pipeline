"""Remove noise and flicker by comparing every picture with its neighbours along the motion of the scene.

Grain and flicker change from picture to picture while the scene itself moves on smoothly. Once the motion
between neighbouring pictures is undone, the scene agrees and only the damage differs. No model, no GPU.
Pictures are streamed, a few at a time; nothing is carried across a cut.
"""
from __future__ import annotations

import subprocess
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common import NUMBERED, ffprobe_for
from film_motion_repair import Frame, same_shot, side_by_side, thumbnail, windows
from intermediate_video import canonical_profile, codec_args, container_args
from stream_copy import count_video_packets, require_frames

VERSION = 3

FLOW_HEIGHT = 480          # motion is estimated at most at this height
TONES = 9                  # points of the noise curve between black and white
BLACK = 16.0               # brightness is scaled around black of the video range


@dataclass
class Picture:
    """Brightness and colour in steps of 8 bit, kept as floats so that nothing is rounded on the way."""
    luma: np.ndarray
    chroma: list[np.ndarray] = field(default_factory=list)


def load(pictures: Iterable[Picture]) -> Iterator[Frame]:
    previous: Frame | None = None
    for picture in pictures:
        gray = np.clip(picture.luma + 0.5, 0, 255).astype(np.uint8)
        h, w = gray.shape
        small = gray
        if h > FLOW_HEIGHT:
            small = cv2.resize(gray, (max(16, round(w * FLOW_HEIGHT / h)), FLOW_HEIGHT), interpolation=cv2.INTER_AREA)
        frame = Frame(picture, gray, cv2.GaussianBlur(small, (0, 0), 1.2), thumbnail(gray))
        if previous is not None:
            frame.starts_shot = not same_shot(previous.thumb, frame.thumb)
            frame.repeats_previous = not frame.starts_shot and float(np.abs(picture.luma - previous.image.luma).max()) <= 3
        yield frame
        previous = frame


class Motion:
    """Where every place of one picture lies in another."""

    def __init__(self, height: int, width: int):
        self.shape = height, width
        self.x, self.y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        self.own = threading.local()       # the search keeps notes; every thread needs one of its own

    def between(self, here: Frame, there: Frame) -> np.ndarray:
        if not hasattr(self.own, "search"):
            self.own.search = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        flow = self.own.search.calc(here.small, there.small, None)
        h, w = here.small.shape
        if (h, w) != self.shape:
            flow = cv2.resize(flow, self.shape[::-1], interpolation=cv2.INTER_LINEAR) * np.float32([self.shape[1] / w, self.shape[0] / h])
        return flow

    def fetch(self, plane: np.ndarray, flow: np.ndarray, how: int = cv2.INTER_CUBIC) -> np.ndarray:
        return cv2.remap(plane, self.x + flow[..., 0], self.y + flow[..., 1], how, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------------------ how strong the noise is


def noise_curve(luma: np.ndarray, matched: np.ndarray) -> np.ndarray | None:
    """Standard deviation of the noise at TONES brightnesses, from a picture and its neighbour brought into place.

    Measured on the smoothest blocks, where a small error of the motion does not matter.
    """
    size = 16
    h, w = (length // size * size for length in luma.shape)
    if h < 4 * size or w < 4 * size:
        return None
    blocks = lambda plane: cv2.resize(plane[:h, :w], (w // size, h // size), interpolation=cv2.INTER_AREA).ravel()
    change = luma - matched
    change -= cv2.GaussianBlur(change, (0, 0), 4)
    spread = np.sqrt(blocks(change * change) / 2 * 1.04)
    soft = cv2.GaussianBlur(luma, (0, 0), 1.5)
    detail = blocks(np.abs(cv2.Sobel(soft, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(soft, cv2.CV_32F, 0, 1)))
    tone = blocks(luma)
    usable = (tone > 18) & (tone < 238) & (spread > 0.05)
    if usable.sum() < 24:
        return None
    usable &= detail <= np.quantile(detail[usable], 0.5)
    points = np.linspace(0, 255, TONES)
    reach = points[1] * 0.75
    levels = np.full(TONES, np.nan)
    for index, point in enumerate(points):
        near = usable & (np.abs(tone - point) < reach)
        if near.sum() >= 8:
            levels[index] = np.quantile(spread[near], 0.4)
    known = ~np.isnan(levels)
    if not known.any():
        levels[:] = np.quantile(spread[usable], 0.4)
        return levels
    return np.interp(points, points[known], levels[known])


def noise_level(curve: np.ndarray) -> float:
    """One number for the noise of a picture: its value in the middle tones."""
    return float(np.mean(curve[1:-1]))


# ------------------------------------------------------------------------------ remove noise


@dataclass(frozen=True)
class Strength:
    reach: int           # pictures on each side
    fine: float          # how much of the noise that is left is taken out inside the picture
    share: float         # share of the removed noise that stays removed


STRENGTHS = {"gentle": Strength(1, 0.0, 0.85), "balanced": Strength(2, 0.7, 1.0), "strong": Strength(3, 1.1, 1.0)}


def _blur(plane: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(plane, (0, 0), sigma)


def _slow(plane: np.ndarray) -> np.ndarray:
    """The large, soft differences: uneven light, but not a thing that moved."""
    h, w = plane.shape
    small = cv2.resize(plane, (max(8, w // 16), max(8, h // 16)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.0), (w, h), interpolation=cv2.INTER_LINEAR)


def _smooth_rest(luma: np.ndarray, rest: np.ndarray, amount: float) -> np.ndarray:
    """Take the noise that is left out of fine detail, scale by scale, where there is nothing but noise."""
    result, current = np.zeros_like(luma), luma
    # Share of white noise that each scale holds, for the widths below.
    for sigma, held in ((0.7, 0.72), (1.4, 0.33), (2.8, 0.17)):
        soft = _blur(current, sigma)
        fine = current - soft
        noise = (rest * held * amount) ** 2
        h, w = fine.shape
        # The strength of the detail is a slow thing; half the size is enough for it.
        half = (w + 1) // 2, (h + 1) // 2
        energy = _blur(cv2.resize(fine * fine, half, interpolation=cv2.INTER_AREA), (1.5 + sigma) / 2)
        noise = 1.5 * cv2.resize(noise, half, interpolation=cv2.INTER_AREA)
        keep = np.maximum(0, energy - noise) / (energy + 1e-3)
        cv2.accumulateProduct(fine, cv2.resize(keep, (w, h), interpolation=cv2.INTER_LINEAR), result)
        current = soft
    return result + current


def others(near: dict[int, Frame], reach: int) -> list[int]:
    """Neighbours to compare with. A repeated picture shows the same noise once more and proves nothing."""
    chosen, step = [], -1
    while -step <= reach and step in near:
        if not near[step + 1].repeats_previous:
            chosen.append(step)
        step -= 1
    step = 1
    while step <= reach and step in near:
        if not near[step].repeats_previous:
            chosen.append(step)
        step += 1
    return chosen


class Denoiser:
    def __init__(self, height: int, width: int, strength: Strength):
        self.motion, self.strength = Motion(height, width), strength
        self.curve: np.ndarray | None = None      # noise of this shot so far
        self.seen = self.age = 0

    def learn(self, near: dict[int, Frame]) -> np.ndarray | None:
        """The noise of this shot as far as it is known. Pictures have to come in their order."""
        here = near[0]
        if here.starts_shot:
            self.seen = self.age = 0
        self.age += 1
        steps = others(near, 1)
        if steps and (self.seen < 8 or self.age % 6 == 0):
            other = near[steps[-1]]
            found = noise_curve(here.image.luma, self.motion.fetch(other.image.luma, self.motion.between(here, other), cv2.INTER_NEAREST))
            if found is not None:
                self.seen += 1
                self.curve = found if self.curve is None or self.seen == 1 else self.curve + (found - self.curve) / min(self.seen, 8)
        return self.curve

    def clean(self, near: dict[int, Frame], curve: np.ndarray | None) -> Picture:
        here = near[0].image
        if curve is None:
            return here
        luma = here.luma
        h, w = luma.shape
        size = (w + 1) // 2, (h + 1) // 2      # what belongs together is decided on the picture at half size
        shrink = lambda plane: cv2.resize(plane, size, interpolation=cv2.INTER_AREA)
        soft = shrink(_blur(luma, 2.0))
        noise = np.interp(soft, np.linspace(0, 255, TONES), curve).astype(np.float32)
        np.maximum(noise, 0.3, out=noise)
        allowed, tolerance, energy = 0.35 * noise, 1 / (0.45 * noise), 1 / (2 * noise * noise)
        total, weights = luma.copy(), np.ones_like(luma)
        colour = [plane.copy() for plane in here.chroma]
        colour_weights = np.ones_like(colour[0]) if colour else None
        apart = np.empty_like(luma)
        for step in others(near, self.strength.reach):
            flow = self.motion.between(near[0], near[step])
            other = self.motion.fetch(near[step].image.luma, flow)
            cv2.subtract(luma, other, dst=apart)
            light = _slow(apart)
            cv2.add(other, light, dst=other)
            cv2.subtract(apart, light, dst=apart)
            shifted = np.abs(_blur(shrink(apart), 0.75))
            shifted = np.maximum(0, shifted - allowed) * tolerance
            rough = np.maximum(0, _blur(shrink(cv2.multiply(apart, apart, dst=apart)), 0.75) * energy - 1.4)
            trust = cv2.exp(-(shifted * shifted + rough))
            weight = cv2.resize(trust, (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.accumulateProduct(weight, other, total)
            cv2.add(weights, weight, dst=weights)
            if colour:
                flow = shrink(flow) * np.float32([size[0] / w, size[1] / h])
                x, y = self.motion.x[:size[1], :size[0]] + flow[..., 0], self.motion.y[:size[1], :size[0]] + flow[..., 1]
                # A neighbour without any colour is grey. Leaving it out while counting its weight turned the picture green.
                for plane, source in zip(colour, near[step].image.chroma or [np.full_like(colour[0], 128)] * 2):
                    plane += trust * cv2.remap(source, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                colour_weights += trust
        result = total / weights
        if self.strength.fine:
            result = _smooth_rest(result, cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR) / cv2.sqrt(weights), self.strength.fine)
        if self.strength.share < 1:
            result = luma + self.strength.share * (result - luma)
        return Picture(result, [plane / colour_weights for plane in colour])


def denoise(pictures: Iterable[Picture], height: int, width: int, preset: str) -> Iterator[Picture]:
    worker = Denoiser(height, width, STRENGTHS[preset])
    # The noise is learnt in the order of the film; the work on each picture then runs side by side.
    yield from side_by_side(worker.clean, ((near, worker.learn(near)) for _, near in windows(load(pictures))), height * width)


# ------------------------------------------------------------------------------ remove flicker

GRID = 6, 8                # places of the picture whose brightness is followed on their own
LIMIT = 0.35               # largest correction, as a logarithm: about 40 percent brighter or 30 percent darker
UNSURE = 0.004             # what the measurement sees in a film without flicker, as a logarithm
CALM = 1500.0              # for 3 percent of flicker: a change of light slower than about a second belongs to the scene


def change_of_light(before: Frame | None, here: Frame, motion: Motion, flow: np.ndarray | None = None) -> np.ndarray:
    """How much brighter each place of the grid became from one picture to the next, as a logarithm."""
    if before is None:
        return np.zeros(GRID, np.float32)
    there = motion.fetch(before.small.astype(np.float32), motion.between(here, before) if flow is None else flow, cv2.INTER_LINEAR)
    now = here.small.astype(np.float32)
    usable = (now > 32) & (there > 32) & (now < 232) & (there < 232)
    if usable.mean() < 0.02:
        return np.zeros(GRID, np.float32)
    ratio = np.log(np.maximum(1, now - BLACK) / np.maximum(1, there - BLACK))
    whole = float(np.median(ratio[usable]))
    result = np.full(GRID, whole, np.float32)
    h, w = now.shape
    for row in range(GRID[0]):
        for column in range(GRID[1]):
            # The places overlap, so that the correction has no borders.
            place = (
                slice(max(0, int((row - 0.25) * h / GRID[0])), int((row + 1.25) * h / GRID[0])),
                slice(max(0, int((column - 0.25) * w / GRID[1])), int((column + 1.25) * w / GRID[1])),
            )
            good = usable[place]
            if good.mean() < 0.15:
                continue
            values = ratio[place][good]
            low, middle, high = np.quantile(values, (0.25, 0.5, 0.75))
            # Where the picture does not agree with itself, something moves or changes; follow the whole picture there.
            trust = float(np.clip(1.6 - (high - low) / 0.08, 0, 1))
            result[row, column] = whole + trust * (middle - whole)
    return result


def _solve(weight: np.ndarray, bend: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Solve (W + D'BD) z = wanted for many curves at once; D is the second difference along the first axis."""
    count = len(wanted)
    main, one, two = weight.copy(), np.zeros_like(weight), np.zeros_like(weight)
    main[:-2] += bend
    main[1:-1] += 4 * bend
    main[2:] += bend
    one[:-2] -= 2 * bend
    one[1:-1] -= 2 * bend
    two[:-2] += bend
    first, second, result = np.zeros_like(weight), np.zeros_like(weight), wanted.copy()
    for at in range(count):
        if at > 0:
            main[at] -= first[at - 1] ** 2 * main[at - 1]
            result[at] -= first[at - 1] * result[at - 1]
            one[at] -= first[at - 1] * two[at - 1]
        if at > 1:
            main[at] -= second[at - 2] ** 2 * main[at - 2]
            result[at] -= second[at - 2] * result[at - 2]
        first[at], second[at] = one[at] / main[at], two[at] / main[at]
    result /= main
    for at in range(count - 2, -1, -1):
        result[at] -= first[at] * result[at + 1]
        if at < count - 2:
            result[at] -= second[at] * result[at + 2]
    return result


def slow_part(path: np.ndarray) -> np.ndarray:
    """The light without its quick changes.

    The curve is sought on the light itself and not on its logarithm: a fade is a straight line there and stays
    untouched to its last picture. The more the light flickers, the calmer the curve.
    """
    if len(path) < 3:
        return path.copy()
    top = path.max(axis=0)
    light = np.exp(path - top)
    flicker = np.median(np.abs(np.diff(path, 2, axis=0))) * 1.4826 / np.sqrt(6)
    calm = float(np.clip(CALM * flicker / 0.03, 60, 6000))
    curve = light
    for _ in range(4):
        # A brightness error counts by its share of the light, in the dark end of a fade as in its bright one.
        share = 1 / np.maximum(curve, 0.02) ** 2
        curve = _solve(share, calm * share[1:-1], share * light)
    return np.log(np.maximum(curve, 1e-3)) + top


def _steps(path: np.ndarray) -> list[int]:
    """Where the light of the scene really changes at once and stays so, as when a lamp is switched on."""
    level = path.reshape(len(path), -1).mean(axis=1)
    found: list[int] = []
    for at in range(5, len(level) - 4):
        before, after = level[at - 5:at], level[at:at + 5]
        jump = abs(after.mean() - before.mean())
        if jump > 0.18 and jump > 4 * max(before.std(), after.std()) and abs(level[at] - level[at - 1]) > 0.6 * jump:
            found.append(at)
    return found


def _only_flicker(wanted: np.ndarray) -> np.ndarray:
    """Leave out what is no flicker: an explosion or a flash stands out, while flicker goes on all the time."""
    size = np.abs(wanted)
    count, reach = len(wanted), 24
    usual = np.stack([np.median(size[max(0, min(at - reach, count - 2 * reach)):max(at + reach, 2 * reach)], axis=0) for at in range(0, count, 4)])
    usual = 1.4826 * np.repeat(usual, 4, axis=0)[:count] + 1e-6
    lasting = np.clip(2 - size / (3 * usual), 0, 1)
    certain = usual ** 2 / (usual ** 2 + UNSURE ** 2)
    return wanted * lasting * certain


def corrections(changes: list[np.ndarray], starts: list[int]) -> np.ndarray:
    """The factor for every picture and every place of the grid."""
    result = np.ones((len(changes), *GRID), np.float32)
    for start, end in zip(starts, [*starts[1:], len(changes)]):
        path = np.cumsum(np.stack(changes[start:end]), axis=0, dtype=np.float64)
        borders = [0, *_steps(path), end - start]
        for first, last in zip(borders, borders[1:]):
            wanted = _only_flicker(slow_part(path[first:last]) - path[first:last])
            result[start + first:start + last] = np.exp(np.clip(wanted, -LIMIT, LIMIT))
    return result


def follow_light(pictures: Iterable[Picture]) -> np.ndarray:
    """First pass: the correction for every picture. Small pictures are enough."""
    starts: list[int] = []

    def pairs() -> Iterator[tuple[Frame | None, Frame, Motion]]:
        previous, motion = None, None
        for number, frame in enumerate(load(pictures)):
            motion = motion or Motion(*frame.small.shape)
            if previous is None or frame.starts_shot:
                starts.append(number)
                previous = None
            yield previous, frame, motion
            previous = frame

    return corrections(list(side_by_side(change_of_light, pairs())), starts)


def even_light(picture: Picture, factors: np.ndarray) -> Picture:
    if np.abs(factors - 1).max() < 2e-4:
        return picture
    grown = lambda plane: cv2.resize(cv2.resize(factors, (GRID[1] * 4, GRID[0] * 4), interpolation=cv2.INTER_CUBIC), plane.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return Picture((picture.luma - BLACK) * grown(picture.luma) + BLACK, [(plane - 128) * grown(plane) + 128 for plane in picture.chroma])


# ------------------------------------------------------------------------------ files


def _describe(ffmpeg: str, source: Path) -> dict[str, Any]:
    import json

    wanted = "width,height,avg_frame_rate,r_frame_rate,sample_aspect_ratio,start_time,color_space,color_transfer,color_primaries,pix_fmt"
    probe = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={wanted}:format=start_time", "-of", "json", str(source)],
        check=True, capture_output=True, text=True,
    )
    found = json.loads(probe.stdout)
    if not found.get("streams"):
        raise ValueError(f"No picture in this file: {source}")
    return {**found["streams"][0], "file_start": found.get("format", {}).get("start_time")}


def _known(value: Any) -> bool:
    return str(value or "unknown") not in {"unknown", "reserved", "unspecified", "N/A", "0:1"}


def _read(ffmpeg: str, source: Path, width: int, height: int, matrix: str) -> Iterator[Picture]:
    half = (height + 1) // 2, (width + 1) // 2
    sizes = [(height, width), half, half]
    total = sum(h * w for h, w in sizes)
    decoder = subprocess.Popen(
        [ffmpeg, "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
         "-vf", f"scale={width}:{height}:flags=area:out_range=tv{matrix},format=yuv420p10le,{NUMBERED}", "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE,
    )
    try:
        while True:
            raw = decoder.stdout.read(total * 2)
            if len(raw) < total * 2:
                if raw:
                    raise RuntimeError("The film ended in the middle of a picture.")
                break
            values, planes, at = np.frombuffer(raw, np.uint16), [], 0
            for h, w in sizes:
                planes.append(values[at:at + h * w].reshape(h, w))
                at += h * w
            coloured = any(int(plane.min()) < 510 or int(plane.max()) > 514 for plane in planes[1:])
            yield Picture(planes[0].astype(np.float32) / 4, [plane.astype(np.float32) / 4 for plane in planes[1:]] if coloured else [])
        if decoder.wait():
            raise RuntimeError(f"The film could not be read to its end: {source}")
    finally:
        decoder.stdout.close()
        if decoder.poll() is None:
            decoder.kill()
        decoder.wait()


def _bytes(plane: np.ndarray) -> bytes:
    return np.clip(np.rint(plane * 4), 4, 1019).astype("<u2").tobytes()


def _write(ffmpeg: str, source: Path, target: Path, about: dict[str, Any], profile: str, tags: str, pictures: Iterable[Picture]) -> int:
    width, height = int(about["width"]), int(about["height"])
    rate = about["avg_frame_rate"] if Fraction(str(about["avg_frame_rate"]).replace("/0", "/1")) > 0 else about["r_frame_rate"]
    # The sound keeps its place, also where the picture begins a little later than the file.
    late = max(0.0, float(about.get("start_time") or 0) - float(about.get("file_start") or 0)) if _known(about.get("start_time")) else 0.0
    shape = f",setsar={str(about['sample_aspect_ratio']).replace(':', '/')}" if _known(about.get("sample_aspect_ratio")) else ""
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s:v", f"{width}x{height}", "-framerate", str(rate),
         "-itsoffset", f"{late:.6f}", "-i", "pipe:0", "-i", str(source), "-map", "0:v:0", "-map", "1:a?",
         "-vf", f"setparams=range=tv{tags}{shape}", "-fps_mode", "passthrough", *codec_args(profile),
         "-c:a", "copy", *container_args(str(target), profile), str(target)],
        stdin=subprocess.PIPE,
    )
    count = 0
    empty = np.full(((height + 1) // 2, (width + 1) // 2), 512, "<u2").tobytes()
    try:
        for picture in pictures:
            encoder.stdin.write(_bytes(picture.luma))
            encoder.stdin.write(b"".join(map(_bytes, picture.chroma)) if picture.chroma else empty * 2)
            count += 1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("The cleaned film could not be written.")
    except BrokenPipeError as exc:
        raise RuntimeError("The cleaned film could not be written.") from exc
    finally:
        if encoder.poll() is None:
            encoder.kill()
        encoder.wait()
    return count


class Film:
    """A film as pictures, and the way back into a film with the same shape, colours, timing and sound."""

    def __init__(self, ffmpeg: str, source: Path):
        self.ffmpeg, self.source, self.about = ffmpeg, source, _describe(ffmpeg, source)
        self.width, self.height = int(self.about["width"]), int(self.about["height"])
        rgb = str(self.about.get("pix_fmt", "")).startswith(("rgb", "bgr", "gbr", "argb", "abgr", "pal"))
        self._matrix = ":out_color_matrix=smpte170m" if rgb else ""
        names = {
            "colorspace": "smpte170m" if rgb else self.about.get("color_space"),
            "color_trc": self.about.get("color_transfer"), "color_primaries": self.about.get("color_primaries"),
        }
        self._tags = "".join(f":{key}={value}" for key, value in names.items() if _known(value) and value != "gbr")
        self.expected = count_video_packets(ffmpeg, source)

    def pictures(self, width: int | None = None, height: int | None = None) -> Iterator[Picture]:
        return _read(self.ffmpeg, self.source, width or self.width, height or self.height, self._matrix)

    def told(self, pictures: Iterable[Any], label: str, first: float, last: float) -> Iterator[Any]:
        """The same pictures, with the progress from ``first`` to ``last`` percent printed as they pass."""
        shown = -1
        for number, picture in enumerate(pictures):
            percent = min(99, int(first + (last - first) * number / max(1, self.expected)))
            if label and percent > shown:
                shown = percent
                print(f"{label}: {percent}%", flush=True)
            yield picture

    def write(self, target: Path, profile: str, pictures: Iterable[Picture]) -> int:
        return _write(self.ffmpeg, self.source, target, self.about, canonical_profile(profile), self._tags, pictures)


def clean_video(ffmpeg: str, source: Path, target: Path, *, work: str, preset: str = "balanced", profile: str = "high", label: str = "") -> int:
    """Write the film without its noise (``work="noise"``) or its flicker (``work="flicker"``). Returns the number of pictures."""
    film = Film(ffmpeg, source)
    if work == "noise":
        result = denoise(film.told(film.pictures(), label, 0, 100), film.height, film.width, preset)
    elif work == "flicker":
        low = min(270, film.height)
        small = film.pictures(max(16, round(film.width * low / film.height)), low)
        factors = follow_light(film.told(small, label, 0, 50))
        numbered = enumerate(film.told(film.pictures(), label, 50, 100))
        result = side_by_side(even_light, ((picture, factors[min(number, len(factors) - 1)]) for number, picture in numbered), film.width * film.height)
    else:
        raise ValueError(f"Unknown work: {work}")
    count = film.write(target, profile, result)
    require_frames(ffmpeg, target, count, "The cleaned film")
    return count
