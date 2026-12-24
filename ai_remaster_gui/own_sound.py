"""The user's own sound for the film: why it cannot be used, what its page shows, and what the script is told."""
from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import SCRIPTS
from .media import ffprobe_info, local_tool, working_copy_part
from .models import chosen_sound, generated_sounds
from .paths import resolve, resolve_video_source

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import film_sound  # noqa: E402

NO_SOUND = "Choose a sound file on the page Create Audio Track, or switch this step off on the Overview tab."

Settings = Mapping[str, Mapping[str, str]]


def _number(values: Mapping[str, str], key: str, default: float) -> float:
    try:
        value = float(str(values.get(key) or default).replace(",", "."))
    except ValueError:
        return default
    return round(value, 3) if math.isfinite(value) else default


def _choice(values: Mapping[str, str], key: str, first: str, other: str) -> str:
    return other if values.get(key) == other else first


def arguments(values: Mapping[str, str]) -> list[str]:
    """What create_audio_track.py is told about the chosen file."""
    return [
        "--sound-file", str(resolve(chosen_sound(values))),
        "--sound-original", _choice(values, "sound_original", film_sound.REPLACE, film_sound.MIX),
        "--sound-end", _choice(values, "sound_end", film_sound.ONCE, film_sound.REPEAT),
        "--sound-gain-db", str(_number(values, "sound_gain_db", 0)),
        "--sound-fade", str(max(0.0, _number(values, "sound_fade", 3))),
        "--sound-offset", str(_number(values, "sound_offset", 0)),
    ]


def _film(settings: Settings) -> tuple[float, bool]:
    """How long the chosen part of the film is, and whether the film has a sound."""
    text = str(settings.get("global", {}).get("source", ""))
    source = resolve_video_source(text) if text else None
    if not source or not source.is_file():
        return 0.0, False
    return working_copy_part(settings, source)[1], bool(ffprobe_info(source).get("audio"))


def _about(values: Mapping[str, str]) -> dict[str, Any]:
    ffmpeg = local_tool("ffmpeg")
    return film_sound.about(ffmpeg, resolve(chosen_sound(values))) if ffmpeg else {"problem": "", "seconds": 0.0}


def problem(settings: Settings) -> str:
    """Why the soundtrack step cannot begin as far as its sound is concerned, or ""."""
    values = settings.get("audio", {})
    if not chosen_sound(values):
        return "" if generated_sounds(values) else NO_SOUND
    known = _about(values)
    return known["problem"] or film_sound.misplaced(known["seconds"], _number(values, "sound_offset", 0), _film(settings)[0])


def state(settings: Settings) -> dict[str, Any]:
    """What the page says about the chosen file next to the length of the film."""
    values = settings.get("audio", {})
    film_seconds, film_has_sound = _film(settings)
    shown: dict[str, Any] = {"film_seconds": film_seconds, "film_has_sound": film_has_sound, "name": ""}
    if not chosen_sound(values):
        return shown
    known, offset = _about(values), _number(values, "sound_offset", 0)
    shown.update(name=Path(chosen_sound(values)).name, seconds=known["seconds"], problem=problem(settings))
    if known["seconds"] and film_seconds:
        # Where the sound is over, seen from the beginning of the film.
        over = known["seconds"] + offset
        shown["then"] = "cut" if over > film_seconds + film_sound.CUT else "" if over >= film_seconds - film_sound.CUT \
            else _choice(values, "sound_end", film_sound.ONCE, film_sound.REPEAT)
    return shown
