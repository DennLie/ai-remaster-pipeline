"""The finished film: the format it is saved in, the step that writes it, and the subtitles it takes along.

Recomposition, the soundtrack and Upscaling end in a film that can leave the program. A film that is only
restored ends as a working file. So it gets one more step, "film", as soon as a film format is chosen or the
source film has subtitles.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from . import stage_plan
from .config import ROOT, SCRIPTS
from .media import existing_browser_playback, ffprobe_info, local_tool, section_float, source_section_is_active, working_copy_part
from .paths import rel, resolve, resolve_video_source

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import artifact_ids as aid  # noqa: E402
import film_format  # noqa: E402
import film_subtitles  # noqa: E402

KEY = "film"
SETTING = "film_format"        # in the settings of the Output page
WRITERS = ("recomp", "audio", "upscale", KEY)
BROWSER_CODECS = ("h264", "hevc", "av1", "vp8", "vp9")

Settings = Mapping[str, Mapping[str, str]]


def _last_step(steps: Iterable[str]) -> str:
    """The last step that makes a video. Finding shots and stills changes none."""
    return next((key for key in reversed(list(steps)) if key not in ("shots", "references")), "")


def writer(steps: Iterable[str]) -> str:
    """The step that writes the finished film, or "" if the film ends as a working file."""
    last = _last_step(steps)
    return last if last in WRITERS else ""


def with_film_step(settings: Settings, steps: list[str]) -> list[str]:
    """The steps, with the one that writes the film file if no other does and one is wanted."""
    last = _last_step(steps)
    if not last or last in WRITERS or not (_stored(settings) or source_tracks(settings)):
        return steps
    return [*steps, KEY]


def _stored(settings: Settings) -> str:
    value = settings.get("output", {}).get(SETTING, "")
    return value if value in film_format.FORMATS else ""


def is_h264_anyway(settings: Settings, steps: Iterable[str]) -> bool:
    """Recomposition and Upscaling write H.264 without being asked."""
    return writer(steps) in ("recomp", "audio", "upscale") and (stage_plan.enabled(settings, "recomp") or stage_plan.enabled(settings, "upscale"))


def chosen(settings: Settings) -> str:
    """The film format, or "" for what the steps write without one."""
    value = _stored(settings)
    if value != film_format.H264:
        return value
    keys = stage_plan.ordered_stages(settings, ()) if stage_plan.pipeline_configured(settings) else stage_plan.STAGES
    return "" if is_h264_anyway(settings, [key for key in keys if stage_plan.enabled(settings, key)]) else value


def problem(settings: Settings) -> str:
    """Why the chosen format cannot be written on this computer, or ""."""
    value, ffmpeg = chosen(settings), local_tool("ffmpeg")
    return film_format.problem(ffmpeg, value) if value and ffmpeg else ""


def output_for(source_text: str, value: str) -> str:
    """Where the film step saves its film."""
    if not source_text:
        return ""
    name = aid.film_name(resolve(source_text))
    path = ROOT / "output" / "finished" / aid.artifact_name(aid.source_word(name), "film", {"v": 1, "kind": KEY, "source": aid.safe_stem(name)}, "mp4")
    return rel(Path(film_format.film_path(str(path), value)) if value else path.with_suffix(".mkv"))


# ── subtitles ─────────────────────────────────────────────────────────────────


def _source(settings: Settings) -> Path | None:
    text = str(settings.get("global", {}).get("source", ""))
    source = resolve_video_source(text) if text else None
    return source if source and source.is_file() else None


def source_tracks(settings: Settings) -> list[dict[str, Any]]:
    source, ffmpeg = _source(settings), local_tool("ffmpeg")
    return film_subtitles.tracks(ffmpeg, source) if source and ffmpeg else []


def subtitles_for(settings: Settings) -> str:
    """The file with the subtitles for the chosen part of the film, or "" if the source film has none. It is made before the film is written."""
    if not source_tracks(settings):
        return ""
    source, values = _source(settings), settings.get("global", {})
    part = [section_float(values.get(key, ""), 0.0) for key in ("section_start", "section_end")] if source_section_is_active(settings) else [0.0, 0.0]
    identity = {"v": 1, "kind": "subtitles", "source": str(source), "part": part}
    return rel(ROOT / "intermediate" / "subtitles" / aid.artifact_name(aid.source_word(source.name), "subtitles", identity, "mks"))


def collect_subtitles(settings: Settings, tell: Callable[[str], None]) -> None:
    """Read the subtitles from the source film. The original is far too large to hand it to a step, or to a cloud worker, only for them."""
    target = subtitles_for(settings)
    if target:
        start, length = working_copy_part(settings, _source(settings))
        film_subtitles.collect(local_tool("ffmpeg"), _source(settings), resolve(target), start, length, tell)


# ── what the Output page shows ────────────────────────────────────────────────


def state(settings: Settings, steps: list[str], film: str) -> dict[str, Any]:
    h264, ffmpeg = is_h264_anyway(settings, steps), local_tool("ffmpeg")
    formats = [value for value in film_format.FORMATS if not (h264 and value == film_format.H264)]
    value = chosen(settings)
    # The name of the last file tells what it can hold. A working file without a film step takes no subtitles at all.
    holds_pictures = not value and writer(steps) in ("", KEY)
    path = resolve(film) if film else None
    return {
        "format": value,
        "plain": "h264" if h264 else "working",       # what "" stands for
        "formats": [{"value": item, "problem": film_format.problem(ffmpeg, item) if ffmpeg else ""} for item in formats],
        "left_out": [film_subtitles.name_of(track, number) for number, track in enumerate(source_tracks(settings))
                     if film_subtitles.is_picture(track) and not holds_pictures],
        "playable": bool(path) and (ffprobe_info(path).get("video_codec", "") in BROWSER_CODECS or existing_browser_playback(path) is not None),
    }
