"""Puts a sound file of the user's own on a film. Only FFmpeg works here: no model, no ComfyUI, no download.

``about`` says before the run whether the file can be used and how long it lasts. ``prepare`` makes from it a sound
that is exactly as long as the picture; ``create_audio_track.mux_audio`` then lays that one under the film.
"""
from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import film_format
from common import ffprobe_for

REPLACE, MIX = "replace", "mix"        # the sound that the film already has
ONCE, REPEAT = "once", "repeat"        # a sound that is shorter than the film
RATE = 48000
CUT = 0.5       # seconds a sound may run past the film before its end counts as cut off
ESTIMATED = {"aac", "mp3"}      # files that do not say how long they are; ffprobe guesses


def about(ffmpeg: str, sound: Path) -> dict[str, Any]:
    """``problem``: why this file cannot be used, in one sentence, or "". ``seconds``: how long it lasts."""
    if not sound.exists():
        return _refused(f"The sound file is no longer in its place. Choose it again: {sound}")
    if sound.is_dir():
        return _refused(f"This is a folder. Choose a sound file in it: {sound}")
    stat = sound.stat()
    return dict(_about(ffmpeg, str(sound), stat.st_size, stat.st_mtime_ns))


def _refused(problem: str) -> dict[str, Any]:
    return {"problem": problem, "seconds": 0.0, "channels": 0}


@lru_cache(maxsize=32)
def _about(ffmpeg: str, sound: str, _size: int, _mtime_ns: int) -> dict[str, Any]:
    name = Path(sound).name
    found = _probe(ffmpeg, sound)
    if not found.get("format"):
        return _refused(f"This file cannot be read as sound. Choose a WAV, FLAC, MP3, M4A, AAC, OGG or Opus file: {name}")
    if not found.get("streams"):
        return _refused(f"There is no sound in this file. Choose another one: {name}")
    # A protected or broken file has a sound track as well, but nothing comes out of it.
    heard = subprocess.run([ffmpeg, "-v", "error", "-i", sound, "-map", "0:a:0", "-t", "1", "-f", "s16le", "-ac", "1", "-ar", "8000", "pipe:1"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if not heard.stdout:
        return _refused(f"The sound in this file is damaged or copy-protected. Choose another one: {name}")
    seconds = _number(found["format"].get("duration"))
    if not seconds or found["format"].get("format_name") in ESTIMATED:
        seconds = _measured(ffmpeg, sound) or seconds
    return {"problem": "", "seconds": round(seconds, 3), "channels": int(found["streams"][0].get("channels") or 0)}


def _probe(ffmpeg: str, media: str) -> dict[str, Any]:
    probe = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels:format=duration,format_name", "-of", "json", media],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    try:
        return json.loads(probe.stdout or "{}")
    except ValueError:
        return {}


def _measured(ffmpeg: str, sound: str) -> float:
    """The length from reading the file to its end, without decoding it."""
    done = subprocess.run([ffmpeg, "-v", "error", "-nostats", "-progress", "pipe:1", "-i", sound, "-map", "0:a:0", "-c", "copy", "-f", "null", "-"],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    times = [_number(line.partition("=")[2]) for line in done.stdout.splitlines() if line.startswith("out_time_us=")]
    return max(times, default=0.0) / 1_000_000


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def misplaced(seconds: float, offset: float, film_seconds: float) -> str:
    """Why nothing of the sound would be heard with this start, or ""."""
    if seconds and offset < 0 and -offset >= seconds:
        return f"The sound lasts only {seconds:.0f} seconds, so {-offset:g} seconds cannot be left out at its beginning. Choose another start for the sound."
    if film_seconds and offset >= film_seconds:
        return f"The sound would begin after the end of the film, which lasts {film_seconds:.0f} seconds. Choose another start for the sound."
    return ""


def _stereo(channels: int) -> str:
    # FFmpeg makes one channel 3 dB quieter when it turns it into two.
    return f"aresample={RATE}," + ("pan=stereo|c0=c0|c1=c0" if channels == 1 else "aformat=channel_layouts=stereo")


def _write(command: list[str], target: Path) -> None:
    subprocess.run([*command, "-c:a", "flac", "-sample_fmt", "s32", "-ar", str(RATE), str(target)], stdin=subprocess.DEVNULL, check=True)


def prepare(ffmpeg: str, sound: Path, film: Path, seconds: float, work_dir: Path, *, original: str = REPLACE, end: str = ONCE,
            gain_db: float = 0.0, fade: float = 0.0, offset: float = 0.0) -> Path:
    """The sound for this film: moved, repeated or cut to exactly ``seconds``, and mixed with that of the film if wanted."""
    work_dir.mkdir(parents=True, exist_ok=True)
    whole, fitted = work_dir / "own_sound.flac", work_dir / "own_sound_fitted.flac"
    try:
        print("Reading the sound file", flush=True)
        # Decoded first: only then its length is known to the sample, and it repeats without a gap.
        skip = [f"atrim=start={-offset:.3f}", "asetpts=PTS-STARTPTS", "afade=t=in:d=0.01"] if offset < 0 else []
        _write([ffmpeg, "-y", "-v", "error", "-i", str(sound), "-map", "0:a:0", "-vn", "-af", ",".join([*skip, _stereo(about(ffmpeg, sound)["channels"])])], whole)
        lasts, start = _number(_probe(ffmpeg, str(whole)).get("format", {}).get("duration")), max(0.0, offset)
        if not lasts:
            raise SystemExit(f"There is no sound in this file. Choose another one: {sound.name}")
        room = seconds - start
        repeats = end == REPEAT and lasts < room
        heard = min(room, seconds if repeats else lasts)

        print("Fitting the sound to the film", flush=True)
        steps = [f"volume={gain_db:g}dB"]
        if fade > 0 and (repeats or lasts > room + CUT):
            steps.append(f"afade=t=out:st={max(0.0, heard - fade):.3f}:d={min(fade, heard):.3f}")
        if start:
            steps.append(f"adelay={round(start * RATE)}S:all=1")
        length = f"apad,atrim=end={seconds:.6f}"
        chain, inputs = f"[0:a]atrim=end={heard:.6f},{','.join(steps)},{length}", ["-stream_loop", "-1"] if repeats else []
        inputs += ["-i", str(whole)]
        loud = "alimiter=limit=0.97:level=false"      # two sounds together, or a louder one, must not crackle
        if original == MIX and film_format.sound_codec(ffmpeg, film):
            inputs += ["-i", str(film)]
            own = _stereo(int(_probe(ffmpeg, str(film))["streams"][0].get("channels") or 0))
            chain += f"[own];[1:a:0]aresample=async=1:first_pts=0,{own},{length}[film];[film][own]amix=inputs=2:normalize=0,{loud}"
        else:
            if original == MIX:
                print("The film has no sound of its own, so only the sound file is used.", flush=True)
            chain += f",{loud}" if gain_db > 0 else ""
        _write([ffmpeg, "-y", "-v", "error", *inputs, "-filter_complex", f"{chain},atrim=end={seconds:.6f}[out]", "-map", "[out]"], fitted)
        return fitted
    except BaseException:
        fitted.unlink(missing_ok=True)
        raise
    finally:
        whole.unlink(missing_ok=True)
