"""Cut single scenes out of a film, and put changed scenes back into it.

Everything outside the changed scenes stays the same, pixel for pixel: those packets are copied. Only
the few frames between a cut and the next keyframe cannot be copied; they are stored without loss.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from common import (
    WORKING_COLOURS, ffprobe_for, file_fingerprint, frame_range_input, resolve_path, root_relative, signature_path, store_colours, stored_colours,
)
from encode_parts import write_in_parts
from intermediate_video import WORKING_CODECS, audio_codec_args, codec_args, container_args
from stream_copy import copy_join, count_video_packets, require_frames, stream_format

CUT_CODEC = ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1", "-slicecrc", "1"]
# The faster an encoder searches, the more often it rounds a few colour values even in its lossless mode. Every piece is
# compared with the film, and written again in the next way if a pixel is off.
LOSSLESS = {
    "ffv1": [CUT_CODEC],
    "vp9": [["-c:v", "libvpx-vp9", "-lossless", "1", "-deadline", way, "-cpu-used", speed, "-row-mt", "1"] for way, speed in (("realtime", "4"), ("good", "2"), ("good", "0"))],
    "av1": [["-c:v", "libaom-av1", "-aom-params", "lossless=1", "-crf", "0", "-b:v", "0", "-usage", way, "-cpu-used", speed, "-row-mt", "1"] for way, speed in (("realtime", "8"), ("allintra", "8"), ("allintra", "6"))],
}
SAME_COLOURS = {"", WORKING_COLOURS, "bt470bg"}


@dataclass(frozen=True)
class Scene:
    """The frames [start, end) of the film, and the video that takes their place."""

    start: int
    end: int
    video: Path


@dataclass(frozen=True)
class Packets:
    sizes: list[int]
    keys: list[bool]
    times: list[float]


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _probe(ffmpeg: str, path: Path, entries: str) -> list[str]:
    result = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.split()


def packets(ffmpeg: str, path: Path) -> Packets:
    result = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,size,flags",
         "-of", "compact=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    rows = [dict(part.split("=", 1) for part in line.split("|") if "=" in part) for line in result.stdout.splitlines() if line]
    return Packets([int(row["size"]) for row in rows], ["K" in row["flags"] for row in rows], [float(row["pts_time"]) for row in rows])


def frame_rate(ffmpeg: str, path: Path) -> Fraction:
    rate = Fraction(_probe(ffmpeg, path, "stream=r_frame_rate")[0])
    if rate <= 0:
        raise RuntimeError(f"{path.name} does not say how many pictures it shows per second.")
    return rate


def cut(ffmpeg: str, film: Path, start: int, end: int, output: Path, codec: list[str] | None = None) -> None:
    """The frames [start, end) of the film, without sound and without loss."""
    source, trim = frame_range_input(ffmpeg, film, start, end)
    output.parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg, "-y", "-v", "error", *source, "-map", "0:v:0", "-vf", f"{trim},setpts=PTS-STARTPTS", "-frames:v", str(end - start),
        "-an", *(codec or CUT_CODEC), "-f", "matroska", str(output),
    ])
    require_frames(ffmpeg, output, end - start, f"Scene from frame {start}")


def _pictures(ffmpeg: str, source: list[str], filters: str, frames: int, pixels: str) -> list[str]:
    result = subprocess.run(
        [ffmpeg, "-v", "error", *source, "-map", "0:v:0", "-vf", f"{filters},format={pixels}", "-frames:v", str(frames), "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True,
    )
    return [line.rsplit(",", 1)[-1].strip() for line in result.stdout.splitlines() if line and not line.startswith("#")]


def _cut_exactly(ffmpeg: str, film: Path, start: int, end: int, output: Path, pixels: str, codecs: list[list[str]]) -> None:
    """The frames [start, end) in the film's own codec, without changing a pixel."""
    wanted = _pictures(ffmpeg, *frame_range_input(ffmpeg, film, start, end), end - start, pixels) if len(codecs) > 1 else []
    for codec in codecs:
        cut(ffmpeg, film, start, end, output, [*codec, "-pix_fmt", pixels])
        if not wanted or _pictures(ffmpeg, ["-i", str(output)], "null", end - start, pixels) == wanted:
            return


def _copy(ffmpeg: str, film: Path, known: Packets, start: int, end: int, rate: Fraction, output: Path) -> bool:
    """The frames [start, end) as they are stored. The first one is a keyframe."""
    seek = [] if start == 0 else ["-ss", f"{known.times[start] + 0.4 / float(rate):.6f}"]
    _run([ffmpeg, "-y", "-v", "error", *seek, "-i", str(film), "-map", "0:v:0", "-an", "-c", "copy", "-frames:v", str(end - start), "-f", "matroska", str(output)])
    return packets(ffmpeg, output).sizes == known.sizes[start:end]


def _codec_data(ffmpeg: str, path: Path) -> list[str]:
    result = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_data_hash", "md5", "-show_entries", "stream=extradata_hash",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.split()


def _like_film(ffmpeg: str, scene: Scene, film_format: tuple, encode: list[str], output: Path) -> Path:
    """The scene in the size and format of the film."""
    width, height, pixels, shape = film_format[2:6]
    rgb = pixels.startswith(("rgb", "bgr", "gbr"))
    if stream_format(ffmpeg, scene.video)[:-1] == film_format[:-1] and (rgb or stored_colours(ffmpeg, scene.video) in SAME_COLOURS):
        return scene.video
    colours = "" if rgb else f",{store_colours(WORKING_COLOURS)}"
    _run([
        ffmpeg, "-y", "-v", "error", "-i", str(scene.video), "-map", "0:v:0", "-an",
        "-vf", f"scale={width}:{height}:flags=lanczos,setsar={shape.replace(':', '/')}{colours}", *encode, "-pix_fmt", pixels, "-f", "matroska", str(output),
    ])
    return output


def working_film(ffmpeg: str, film: Path, folder: Path, profile: str) -> Path:
    """The film in ARP's own format, which can be cut without loss. A film file as chosen may not be."""
    if stream_format(ffmpeg, film)[0] in WORKING_CODECS and stored_colours(ffmpeg, film) in {*SAME_COLOURS, "gbr"}:
        return film
    stat = film.stat()
    copy = folder / f"film_{stat.st_size:x}_{stat.st_mtime_ns:x}_{profile}.mkv"
    frames = count_video_packets(ffmpeg, film)
    if copy.is_file() and count_video_packets(ffmpeg, copy) == frames:
        return copy
    print("Making a working copy of the film, so that single scenes can be exchanged in it...", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    partial = copy.with_name(f"{copy.stem}.partial.mkv")
    width, height = map(int, stream_format(ffmpeg, film)[2:4])
    given, colours, codec, container = ["-i", str(film)], store_colours(WORKING_COLOURS), codec_args(profile), container_args(str(partial), profile)
    if not write_in_parts(ffmpeg, given, colours, codec, frames, width * height, folder / f"{copy.stem}.partial", ["-an", *container], partial):
        _run([ffmpeg, "-y", "-v", "error", *given, "-map", "0:v:0", "-an", "-vf", colours, *codec, *container, str(partial)])
    require_frames(ffmpeg, partial, frames, "The working copy")
    partial.replace(copy)
    return copy


def _side_by_side(jobs: list[tuple[Callable[..., Any], tuple]], progress: Callable[[int], None]) -> None:
    """Short pieces keep only one core busy, so several are written at once."""
    if not jobs:
        return
    with ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) - 1))) as pool:
        running = [pool.submit(work, *given) for work, given in jobs]
        told = 0
        try:
            for done, piece in enumerate(as_completed(running), 1):
                piece.result()
                if 100 * done // len(running) > told:
                    told = 100 * done // len(running)
                    progress(told)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def _segments(
    ffmpeg: str, film: Path, scenes: list[Scene], known: Packets, rate: Fraction, folder: Path, profile: str, progress: Callable[[int], None],
) -> list[Path]:
    film_format = stream_format(ffmpeg, film)
    ffv1 = film_format[0] == "ffv1"
    encode = CUT_CODEC if ffv1 else codec_args("high" if profile == "lossless" else profile, film_format[0])
    lossless = LOSSLESS[film_format[0]]
    parts: list[Path] = []
    jobs: list[tuple[Callable[..., Any], tuple]] = []
    frame_range_input(ffmpeg, film, len(known.sizes) - 1, len(known.sizes))  # reads the film's timing once for all pieces

    def new_part(work: Callable[..., Any], *given: Any) -> None:
        parts.append(folder / f"part_{len(parts):05d}.mkv")
        jobs.append((work, (*given, len(parts) - 1)))

    def without_loss(start: int, end: int, at: int) -> None:
        _cut_exactly(ffmpeg, film, start, end, parts[at], film_format[4], lossless)

    def as_stored(start: int, end: int, at: int) -> None:
        if not _copy(ffmpeg, film, known, start, end, rate, parts[at]):
            without_loss(start, end, at)

    def changed(scene: Scene, at: int) -> None:
        parts[at] = _like_film(ffmpeg, scene, film_format, encode, parts[at])
        require_length(ffmpeg, parts[at], scene)

    position = 0
    for scene in (*scenes, None):
        until = scene.start if scene else len(known.sizes)
        if position < until:
            key = next((index for index in range(position, until) if known.keys[index]), until)
            if position < key:
                new_part(without_loss, position, key)
            if key < until:
                new_part(as_stored, key, until)
        if scene:
            new_part(changed, scene)
            position = scene.end
    _side_by_side(jobs, progress)
    if ffv1 and len({tuple(_codec_data(ffmpeg, part)) for part in parts}) > 1:
        # FFV1 describes its layout once per file, so parts written in different ways cannot share one.
        for index, part in enumerate(parts):
            parts[index] = folder / f"same_{index:05d}.mkv"
            _run([ffmpeg, "-y", "-v", "error", "-i", str(part), "-map", "0:v:0", "-an", *CUT_CODEC, "-pix_fmt", film_format[4], "-f", "matroska", str(parts[index])])
    return parts


def require_length(ffmpeg: str, video: Path, scene: Scene) -> None:
    frames = count_video_packets(ffmpeg, video)
    if frames != scene.end - scene.start:
        raise RuntimeError(f"The scene from frame {scene.start} has {frames} pictures instead of {scene.end - scene.start}; the film was left as it is.")


def _same_file(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return (first["size"], first["sha256"]) == (second["size"], second["sha256"])


def pictures_from(film: Path, start: int, end: int) -> tuple[Path, dict[str, Any]]:
    """The file these frames came from, and its fingerprint, for the signature of work done on them.

    Outside the exchanged scenes that is the film from before the exchange, so that a coloured shot
    is coloured again only if one of its own pictures has changed.
    """
    own = file_fingerprint(film)
    try:
        made = json.loads(signature_path(film).read_text(encoding="utf-8"))["exchanged"]
        if not _same_file(made["result"], own):
            return film, own
        inside = [scene["sha256"] for scene in made["scenes"] if scene["start"] < end and start < scene["end"]]
        source = dict(made["source"])
        if inside:
            source["sha256"] = hashlib.sha256("\n".join([source["sha256"], *inside]).encode()).hexdigest()
        return resolve_path(made["path"]), source
    except (OSError, ValueError, KeyError, TypeError):
        return film, own


def insert(
    ffmpeg: str, film: Path, scenes: list[Scene], output: Path, profile: str, work: Path, progress: Callable[[int], None] = lambda percent: None,
) -> dict[str, Any]:
    """Write the film with these scenes in place of its own. Its sound is copied. Returns what ``pictures_from`` needs."""
    scenes = sorted(scenes, key=lambda scene: scene.start)
    base = working_film(ffmpeg, film, work, profile)
    known = packets(ffmpeg, base)
    frames = len(known.sizes)
    if any(first.end > second.start for first, second in zip(scenes, scenes[1:])) or scenes and (scenes[0].start < 0 or scenes[-1].end > frames):
        raise RuntimeError("The scenes do not fit this film. Find its scenes again.")
    rate = frame_rate(ffmpeg, base)
    output.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    with tempfile.TemporaryDirectory(prefix="insert_", dir=work) as folder_text:
        folder = Path(folder_text)
        parts = _segments(ffmpeg, base, scenes, known, rate, folder, profile, progress)
        joined = folder / "joined.mkv"
        if not copy_join(ffmpeg, parts, joined, frames):
            raise RuntimeError("The changed scenes could not be joined with the film; it was left as it is.")
        # The parts carry rounded times of their own; every picture gets its exact place again.
        times = f"setts=ts=round(({known.times[0]:.6f}+N*{rate.denominator}/{rate.numerator})/TB)"
        for sound in (["-c:a", "copy"], audio_codec_args(profile)):
            done = subprocess.run([
                ffmpeg, "-y", "-v", "error", "-i", str(joined), "-i", str(film), "-map", "0:v:0", "-map", "1:a?",
                "-c:v", "copy", "-bsf:v", times, *sound, *container_args(str(partial), profile), str(partial),
            ])
            if done.returncode == 0:
                break
        else:
            raise RuntimeError("The film with the changed scenes could not be written.")
    require_frames(ffmpeg, partial, frames, "The film with the changed scenes")
    partial.replace(output)
    return {
        "path": root_relative(base), "source": file_fingerprint(base), "result": file_fingerprint(output),
        "scenes": [{"start": scene.start, "end": scene.end, "sha256": file_fingerprint(scene.video)["sha256"]} for scene in scenes],
    }
