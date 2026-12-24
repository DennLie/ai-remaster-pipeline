"""The formats a finished film can be saved in. Working files have their own codecs, see intermediate_video.py.

Everything that writes a finished film asks here for its codec, sound, file ending and name, so that
Recomposition, the soundtrack, Upscaling and the film file agree.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from common import ffprobe_for

H264, HEVC10, PRORES = "h264", "hevc10", "prores"
FORMATS = (H264, HEVC10, PRORES)
TITLES = {H264: "H.264", HEVC10: "HEVC 10 bit", PRORES: "ProRes 422 HQ"}
ENCODERS = {H264: "libx264", HEVC10: "libx265", PRORES: "prores_ks"}
CODECS = {H264: "h264", HEVC10: "hevc", PRORES: "prores"}      # as ffprobe names them
PICTURE = {H264: "yuv420p", HEVC10: "yuv420p10le", PRORES: "yuv422p10le"}


def is_deep(film_format: str) -> bool:
    """The film keeps 10 bit, so nothing on the way to it may work in 8."""
    return film_format in (HEVC10, PRORES)


def codec_args(film_format: str, crf: int = 16, preset: str = "slow") -> list[str]:
    picture = ["-pix_fmt", PICTURE[film_format]]
    if film_format == PRORES:
        return ["-c:v", "prores_ks", "-profile:v", "3", *picture]
    if film_format == HEVC10:
        # x265 is several times slower than x264, so it gets its own preset. Apple's players open only the hvc1 tag.
        return ["-c:v", "libx265", "-crf", str(crf), "-preset", "medium", *picture, "-tag:v", "hvc1", "-x265-params", "log-level=error"]
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", preset, *picture]


def audio_args(film_format: str, codec: str = "") -> list[str]:
    """Sound of a film whose source has this audio codec. A master gets it uncompressed."""
    if film_format == PRORES:
        return ["-c:a", "pcm_s24le", "-ar", "48000"]
    return ["-c:a", "copy"] if codec == "aac" else ["-c:a", "aac", "-b:a", "320k"]


def container_args(film_format: str) -> list[str]:
    # The index goes to the front for playing over a network. A master is far too large to be written twice for that.
    return [] if film_format == PRORES else ["-movflags", "+faststart"]


def film_path(path: str, film_format: str) -> str:
    """The name of a film in this format, from the name it has in H.264."""
    stem = path[:-len(Path(path).suffix)] if Path(path).suffix else path
    return {HEVC10: stem + "_10bit.mp4", PRORES: stem + ".mov"}.get(film_format, path)


def plain_stem(stem: str) -> str:
    """The name without the format, for work that is the same for every format."""
    return stem.removesuffix("_10bit")


@lru_cache(maxsize=None)
def _encoder_help(ffmpeg: str, encoder: str) -> str:
    try:
        return subprocess.run([ffmpeg, "-hide_banner", "-h", f"encoder={encoder}"], capture_output=True, text=True,
                              errors="replace", check=False).stdout
    except OSError:
        return ""


def problem(ffmpeg: str, film_format: str) -> str:
    """Why this FFmpeg cannot write the format, or "". Some builds have x265 without 10 bit, or not at all."""
    answer = _encoder_help(ffmpeg, ENCODERS[film_format])
    if "Encoder " in answer and (PICTURE[film_format] in answer.split() or "pixel formats:" not in answer):
        return ""
    return (f"The FFmpeg on this computer cannot write {TITLES[film_format]} ({ENCODERS[film_format]} is missing). "
            "Choose another film format on the Output page, or install a complete FFmpeg.")


def require(ffmpeg: str, film_format: str) -> None:
    """Say so before the long work begins, not at its end."""
    if film_format != H264 and (message := problem(ffmpeg, film_format)):
        raise SystemExit(message)


def _stream(ffmpeg: str, media: Path, kind: str, entries: str) -> list[str]:
    probe = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", f"{kind}:0", "-show_entries", f"stream={entries}", "-of", "csv=p=0", str(media)],
        capture_output=True, text=True, check=False)
    return probe.stdout.strip().split(",")


def sound_codec(ffmpeg: str, media: Path) -> str:
    return _stream(ffmpeg, media, "a", "codec_name")[0]


def is_written_as(ffmpeg: str, media: Path, film_format: str) -> bool:
    """The picture is already stored in this format, so it can be copied."""
    return _stream(ffmpeg, media, "v", "codec_name,pix_fmt")[:2] == [CODECS[film_format], PICTURE[film_format]]
