"""Films with fewer pictures than their file: the copies of nearly every silent film.

A cameraman of 1920 cranked 16 to 20 pictures a second. Their copies run at 24, 25 or 30, for which every second or
third picture was stored twice. To the restoration such a pair is a moment in which nothing moves and dust stays where
it is, and the colouring would compute the same picture twice.

How strongly a picture differs from the one before tells the repeated ones. Compression blurs that, and in a still scene
hardly anything differs at all. So the pictures are not judged one by one: the repetitions follow a rhythm, three
pictures from two for example, and the rhythm that fits best is followed through the film. It starts anew where a
reel or a title was spliced in.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from fractions import Fraction
from statistics import median

import cv2
import numpy as np

PACES = (12, 15, 16, 18, 20, 22, 24, 25, 30)      # pictures a second at which films were taken
SPLICE = 4.0        # how much better another beat has to fit before the rhythm starts anew
AT_MOST = 500       # splices; every one makes the command longer, and Windows allows 32,767 characters
STILL = 0.12        # levels of 255: less than this is no difference, a title card for example
PART = 24           # pictures that are looked at together to see whether the rhythm holds there
BROKEN = 0.015      # share of these parts. If it holds in fewer, real pictures would go.
DRIFT = 1.5         # pictures that picture and sound may be apart


def changes(
    given: list[str], ffmpeg: str, progress: Callable[[float], None] | None = None, running: set | None = None,
) -> list[float]:
    """How much each picture differs from the one before, in levels of 255 on average.

    ``given`` are FFmpeg's options up to the input. The process is in ``running`` while it runs.
    """
    command = [
        ffmpeg, "-v", "error", "-nostdin", *given, "-map", "0:v:0", "-vf", "scale=iw/2:-2:flags=area,format=gray",
        "-fps_mode", "passthrough", "-f", "yuv4mpegpipe", "-strict", "-1", "-",
    ]
    found: list[float] = []
    running = set() if running is None else running
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 20) as process:
        assert process.stdout is not None
        running.add(process)
        try:
            says = {field[0]: field[1:] for field in process.stdout.readline().decode("ascii", "replace").split()[1:]}
            size = int(says.get("W", 0)) * int(says.get("H", 0))
            before = None
            while process.stdout.readline() and len(raw := process.stdout.read(size)) == size:
                picture = np.frombuffer(raw, np.uint8)
                # In as many digits as FFmpeg's signalstats gives, which told this before in twice the time.
                found.append(0.0 if before is None else float(f"{cv2.norm(picture, before, cv2.NORM_L1) / size:g}"))
                before = picture
                if progress and len(found) % 100 == 0:
                    progress(len(found) / float(Fraction(says["F"].replace(":", "/"))))
        finally:
            running.discard(process)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return found


def signs(differences: list[float]) -> list[float]:
    """From 1, surely the same picture again, to -1, surely a new one. 0 where nothing can be told."""
    told = []
    for number, difference in enumerate(differences):
        near = sorted(differences[max(1, number - 12):number + 13])
        usual = near[len(near) * 3 // 4] if near else 0.0
        told.append(0.0 if usual < STILL else max(-1.0, min(1.0, 3 * (0.45 - difference / usual))))
    if told:
        told[0] = -1.0
    return told


def follow(told: list[float], share: Fraction, splice: float = SPLICE) -> tuple[float, list[tuple[int, int]]]:
    """How well this share of new pictures fits, 1 at best, and from which picture on the rhythm has which beat.

    Picture n is new where ``(n * share.numerator + beat) % share.denominator < share.numerator``.
    """
    new, beats = share.numerator, share.denominator
    best = [0.0] * beats
    came_from: list[list[int]] = []
    for number, sign in enumerate(told):
        first = max(range(beats), key=best.__getitem__)
        jump = best[first] - splice
        origin = [beat if best[beat] >= jump else first for beat in range(beats)]
        best = [
            (best[beat] if origin[beat] == beat else jump) + (-sign if (number * new + beat) % beats < new else sign)
            for beat in range(beats)
        ]
        came_from.append(origin)
    beat = max(range(beats), key=best.__getitem__)
    fits = best[beat] / max(1, len(told))
    starts: list[tuple[int, int]] = []
    for number in range(len(told) - 1, -1, -1):
        before = came_from[number][beat]
        if before != beat or number == 0:
            starts.append((number, beat))
        beat = before
    return fits, starts[::-1]


def pace(samples: list[list[float]], rate: Fraction) -> Fraction | None:
    """The pace of the film in a file of this rate, or None if its pictures are not repeated in a rhythm."""
    nominal = round(rate)
    told = [signs(sample) for sample in samples]
    told = [sample for sample in told if sum(sign != 0 for sign in sample) >= 60]
    if not told or abs(rate / nominal - 1) > Fraction(1, 500):
        return None

    def fits(share: Fraction) -> float:
        scores = sorted(follow(sample, share)[0] / (sum(sign != 0 for sign in sample) / len(sample)) for sample in told)
        return scores[(len(scores) - 1) // 2] if scores[0] > 0.4 else 0.0
    scores = {Fraction(candidate, nominal): 0.0 for candidate in PACES if candidate < nominal}
    for share in scores:
        scores[share] = fits(share)
    if not scores:
        return None
    share = max(scores, key=scores.__getitem__)
    every = fits(Fraction(1))
    return rate * share if scores[share] > 0.6 and scores[share] > every + 0.15 else None


def _broken(differences: list[float], again: list[bool]) -> float:
    """In how much of the film the pictures taken for repeated ones differ as much as the others: a drawn film, for example."""
    broken = moving = 0
    for first in range(0, len(again) - PART + 1, PART):
        part = range(first, first + PART)
        new = median([differences[number] for number in part if not again[number]] or [0.0])
        same = median([differences[number] for number in part if again[number]] or [0.0])
        moving += new >= STILL
        broken += new >= STILL and same > 0.75 * new
    return broken / max(1, moving)


def _by_part(count: str, parts: list[tuple[int, int]]) -> str:
    """An FFmpeg expression whose value depends on how many pictures have passed."""
    if len(parts) == 1:
        return str(parts[0][1])
    half = len(parts) // 2
    return f"if(lt({count},{parts[half][0]}),{_by_part(count, parts[:half])},{_by_part(count, parts[half:])})"


def filters(differences: list[float], rate: Fraction, film: Fraction) -> list[str]:
    """FFmpeg filters that keep every picture once, at the pace of the film. None if that would cost real pictures."""
    share = (film / rate).limit_denominator(60)
    told, splice = signs(differences), SPLICE
    _fits, starts = follow(told, share, splice)
    while len(starts) > AT_MOST:
        splice *= 2
        _fits, starts = follow(told, share, splice)
    # Each new beat may bring a picture too many or too few. The sound must not notice, so that is made up for at the next one.
    kept = shift = 0
    again = [False] * len(told)
    shifts = [(0, 0)]
    for (first, beat), last in zip(starts, [start for start, _beat in starts[1:]] + [len(told)]):
        ahead = kept + shift - first * share
        if abs(ahead) > DRIFT:
            shift -= round(ahead)
            shifts.append((kept, shift))
        for number in range(first, last):
            if (number * share.numerator + beat) % share.denominator < share.numerator:
                kept += 1
            else:
                again[number] = True
    if _broken(differences, again) > BROKEN:
        return []
    new = f"lt(mod(n*{share.numerator}+{_by_part('n', starts)},{share.denominator}),{share.numerator})"
    return [f"select='{new}'", f"setpts='STARTPTS+(N+{_by_part('N', shifts)})/({film})/TB'", f"fps={film}:start_time=0"]
