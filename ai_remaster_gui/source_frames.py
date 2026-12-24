"""Whole pictures at an even pace, with square points: what a film file from television, DVD or a phone may lack.

Television and DVD store every picture as two halves, odd and even lines. When the halves do not belong to the
same moment, moving edges look like combs, and no later stage can work with them. NTSC discs spread four film
pictures over five in this way. Phones write pictures at an uneven pace, which moves the sound against them.
The points of a television picture are wider or narrower than high, and every stage after this one, the colour
models included, takes them for square: the film would come out squeezed. Copies of silent films hold some pictures
twice, see ``repeated_pictures``.

``look`` tells from a few samples which of these a file has. The answer is kept as the setting ``source_frames``:
``as_is``, ``pair@bff@25``, ``whole@tff@25``, ``film@tff@24000/1001`` or ``even@30``, that is what to do, which
half comes first, and the frame rate afterwards; or ``once@16@24``, the pace of the film and that of its file.
``square@768x576`` gives the size of the picture with square
points; it can stand alone or follow another one after a ``+``. The working copy of the film is then made with ``filters``.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from . import repeated_pictures

AS_IS = "as_is"
SETTING = "source_frames"
SAMPLES = (0.05, 0.25, 0.45, 0.65, 0.85)
LINES = 1088  # taller pictures are never stored in halves
RATES = [Fraction(rate) for rate in (
    "15", "16", "18", "20", "24000/1001", "24", "25", "30000/1001", "30", "48", "50", "60000/1001", "60",
)]
FOUND: dict[str, str] = {}  # what was said about each file since ARP started
TEXTS = {
    "pair": "The halves of this film's pictures were stored one step apart. ARP works on a copy in which they are together again.",
    "whole": "This film is stored in half pictures (interlaced). ARP works on a copy with whole pictures.",
    "film": "This film was stretched to 30 pictures a second for NTSC television. ARP works on a copy with its own 24.",
    "even": "The pictures of this file come at an uneven pace. ARP works on a copy with an even one, so that the sound stays in time.",
    "once": "Films of this age have fewer pictures a second than their files. This file makes up for it by showing some pictures twice. "
            "ARP works on a copy with each picture once, at the pace of the film. Length and sound stay as they are.",
    "square": "This film is stored squeezed, as on DVD, and only the player stretches it. ARP works on a copy in its true shape.",
}


def repair_of(settings: dict) -> str:
    value = str(settings.get("global", {}).get(SETTING, ""))
    return value if value and all(part.split("@")[0] in TEXTS for part in value.split("+")) else ""


def texts(repair: str) -> list[str]:
    """What is said about a film that needs this."""
    return [TEXTS[kind] for part in repair.split("+") if (kind := part.split("@")[0]) in TEXTS]


def filters(repair: str, differences: list[float] | None = None) -> list[str]:
    """FFmpeg filters for a repair, for the front of the filter chain.

    ``differences`` are those of the pictures that will go through them, for a repair that ``needs_differences``.
    """
    return [step for part in repair.split("+") for step in _filters(part, differences or [])]


def pace_of(repair: str) -> Fraction | None:
    """The frame rate after a repair, or None if it leaves that alone."""
    for part in repair.split("+"):
        kind, *rest = part.split("@")
        if kind in TEXTS and kind != "square":
            return Fraction(rest[0 if kind == "once" else -1])
    return None


def needs_differences(repair: str) -> bool:
    return any(part.startswith("once@") for part in repair.split("+"))


def _filters(repair: str, differences: list[float]) -> list[str]:
    kind, _, rest = repair.partition("@")
    if kind == "once":
        film, _, rate = rest.partition("@")
        return repeated_pictures.filters(differences, Fraction(rate), Fraction(film))
    if kind == "square":
        return [f"scale={rest.replace('x', ':')}:flags=lanczos", "setsar=1"]
    if kind == "even":
        return [f"fps={rest}:start_time=0:eof_action=pass"]
    first, _, rate = rest.partition("@")
    pace = f"fps={rate}:start_time=0:eof_action=pass"
    if kind == "whole":  # Video camera: the halves show different moments, so the missing lines are interpolated.
        return [f"bwdif=mode=send_frame:parity={first}", pace]
    if kind not in ("pair", "film"):
        return []
    # Film: halves of the same moment are put together without loss. Only what is still combed then is interpolated.
    chain = [f"setfield={first}", f"fieldmatch=order={first}", f"bwdif=mode=send_frame:parity={first}:deint=interlaced"]
    return [*chain, "decimate", pace] if kind == "film" else [*chain, pace]


def look(source: Path, ffmpeg: str, ffprobe: str) -> str:
    """What the file needs."""
    if str(source) not in FOUND:
        needs = [need for need in (_look(source, ffmpeg, ffprobe), _squeezed(source, ffprobe)) if need != AS_IS]
        FOUND[str(source)] = "+".join(needs) or AS_IS
    return FOUND[str(source)]


def _squeezed(source: Path, ffprobe: str) -> str:
    """The size with square points of a film that is stored without them. It only grows, so that no detail is lost."""
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,sample_aspect_ratio", "-of", "json", str(source),
    ]
    try:
        found = json.loads(subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True, timeout=60).stdout)
        stream = found["streams"][0]
        across, down = map(int, str(stream["sample_aspect_ratio"]).split(":"))
        width, height, shape = int(stream["width"]), int(stream["height"]), across / down
    except (OSError, ValueError, LookupError, ZeroDivisionError, subprocess.SubprocessError):
        return AS_IS
    if abs(shape - 1) < 0.01 or not 0.2 < shape < 5:  # nobody sees less, and nothing real has more
        return AS_IS
    size = (width * shape, height) if shape > 1 else (width, height / shape)
    return "square@" + "x".join(str(2 * round(side / 2)) for side in size)


def _look(source: Path, ffmpeg: str, ffprobe: str) -> str:
    """The answer from five short samples."""
    try:
        height, rates, length = _basics(source, ffprobe)
        rate = rates[0]
        starts = [length * place for place in SAMPLES] if length > 20 else [0.0]
        seconds = 3.0 if length > 20 else 20.0
        with ThreadPoolExecutor(max_workers=3) as pool:
            def count(before: str = "") -> list[int]:
                samples = pool.map(lambda start: _halves(source, ffmpeg, start, seconds, before), starts)
                return [sum(column) for column in zip(*samples)]

            top, bottom, whole, repeated, pictures = count() if height <= LINES else (0,) * 5
            # Real halves have one order throughout. Fine patterns that only look like combs often show both.
            # Television runs at 25 or 30 pictures a second: at 24, combs are always a pattern.
            combed = top + bottom if rate > 24.5 else 0
            halves = combed >= 10 and combed > 0.1 * (combed + whole) and max(top, bottom) > 0.9 * combed
            first = "tff" if top >= bottom else "bff"
            left = count(f"setfield={first},fieldmatch=order={first},") if halves else [0] * 5
            times = list(pool.map(lambda start: _times(source, ffprobe, start, seconds + 2), starts))
    except (OSError, ValueError, subprocess.SubprocessError):
        return AS_IS
    if halves:
        if repeated > 0.2 * pictures and abs(float(rate) - 29.97) < 0.1:
            return f"film@{first}@24000/1001"
        still = left[0] + left[1]
        if still < 0.5 * min(combed, left[4]):
            return f"pair@{first}@{_known(rate)}"
        if combed > 0.5 * (combed + whole):
            return f"whole@{first}@{_known(rate)}"
        # Other halves change nothing and most pictures are whole: the combs are a pattern in the picture.
    steps = [step for sample in times for step in sample]
    if pace := _uneven_pace(steps, rates):
        return f"even@{pace}"
    return _repeated(source, ffmpeg, _known(rate), length)


def _repeated(source: Path, ffmpeg: str, rate: Fraction, length: float) -> str:
    """Whether some pictures of the film are in the file twice."""
    seconds = 10.0
    starts = [length * place for place in SAMPLES] if length > 5 * seconds else [0.0]
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            samples = list(pool.map(lambda start: repeated_pictures.changes(
                ["-ss", f"{start:.3f}", "-t", f"{seconds if len(starts) > 1 else 60:g}", "-i", str(source)], ffmpeg), starts))
    except (OSError, subprocess.SubprocessError):
        return AS_IS
    film = repeated_pictures.pace(samples, rate)
    return f"once@{film}@{rate}" if film else AS_IS


def _basics(source: Path, ffprobe: str) -> tuple[int, list[Fraction], float]:
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=height,avg_frame_rate,r_frame_rate:format=duration", "-of", "json", str(source),
    ]
    found = json.loads(subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True, timeout=60).stdout)
    [stream, *_] = found.get("streams") or [{}]
    rates = [Fraction(text) for text in (stream.get("avg_frame_rate"), stream.get("r_frame_rate")) if text and not text.endswith("/0")]
    rates = [rate for rate in rates if rate > 0]
    if not rates:
        raise ValueError("The file states no frame rate.")
    return int(stream.get("height") or 0), rates, float(found.get("format", {}).get("duration") or 0)


def _halves(source: Path, ffmpeg: str, start: float, seconds: float, before: str) -> tuple[int, int, int, int, int]:
    """Pictures of a sample: top half first, bottom half first, whole, with a repeated half, all."""
    command = [
        ffmpeg, "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{seconds:g}", "-i", str(source),
        "-map", "0:v:0", "-vf", f"{before}idet", "-f", "null", "-",
    ]
    said = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=180).stderr
    kinds = re.findall(r"Multi frame detection: TFF:\s*(\d+) BFF:\s*(\d+) Progressive:\s*(\d+) Undetermined:\s*(\d+)", said)
    again = re.findall(r"Repeated Fields: Neither:\s*\d+ Top:\s*(\d+) Bottom:\s*(\d+)", said)
    if not kinds or not again:
        return (0,) * 5
    top, bottom, whole, unclear = map(int, kinds[-1])
    return top, bottom, whole, sum(map(int, again[-1])), top + bottom + whole + unclear


def _times(source: Path, ffprobe: str, start: float, seconds: float) -> list[float]:
    """Time from each picture of a sample to the next one."""
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-read_intervals", f"{start:.3f}%+{seconds:g}",
        "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(source),
    ]
    said = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=180).stdout
    times = sorted(float(text) for text in re.findall(r"^(\d+(?:\.\d+)?)", said, re.MULTILINE))
    # Pictures are stored out of order, so some are missing at both ends of a sample.
    times = times[4:-8]
    return [after - before for before, after in zip(times, times[1:]) if 0 < after - before < 2]


def _known(rate: Fraction | float) -> Fraction:
    """The usual frame rate that is meant, as files round theirs."""
    nearest = min(RATES, key=lambda known: abs(float(known) - float(rate)))
    return nearest if abs(float(nearest) / float(rate) - 1) < 0.01 else Fraction(rate).limit_denominator(1001)


def _uneven_pace(steps: list[float], stated: list[Fraction]) -> Fraction | None:
    """The frame rate that a file with an uneven pace should have, or None if its pace is even."""
    if len(steps) < 20:
        return None
    usual = statistics.median_low(steps)
    odd = [step for step in steps if abs(step - usual) > 0.25 * usual]
    if len(odd) < 2 or len(odd) < 0.005 * len(steps):
        return None
    # Film on NTSC discs alternates between two and three half pictures: only the mean tells its rate.
    # Where single pictures are missing, the usual step does.
    mean = _known(1 / statistics.fmean(steps))
    if mean in RATES and len(odd) > 0.3 * len(steps):
        return mean
    rate = 1 / statistics.fmean(step for step in steps if abs(step - usual) <= 0.25 * usual)
    return next((known for known in stated if known in RATES and abs(float(known) / rate - 1) < 0.01), None) or _known(rate)
