"""Takes the subtitles of the source film over into the finished film.

The program works on pictures and sound only, so the subtitles take a way of their own. ``collect`` writes those
of the chosen part of the film into a small file, timed from its first picture. The script that writes the
finished film gets that file with ``--subtitles`` and lays the tracks in while it writes. Subtitles that are
pictures (DVD, Blu-ray) fit only into MKV. Whatever goes wrong here is said, but never costs a finished film.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from common import ffprobe_for, replace_with_retry, signature_path, write_signature
from stream_copy import count_video_packets

PICTURE_CODECS = {"dvd_subtitle", "hdmv_pgs_subtitle", "dvb_subtitle", "xsub", "dvb_teletext", "arib_caption"}
STYLED_CODECS = {"ass", "ssa"}
NOTE = "subtitles"      # in the signature of a finished film: which subtitles it holds

SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3}) --> (\d+):(\d\d):(\d\d)[,.](\d{3})[^\n]*\n")
ASS_TIME = re.compile(r"^(Dialogue: [^,]*,)(\d+):(\d\d):(\d\d)\.(\d\d),(\d+):(\d\d):(\d\d)\.(\d\d)(,.*)$")


def tracks(ffmpeg: str, media: Path) -> list[dict[str, Any]]:
    """Codec, language, title and flags of every subtitle track, in order."""
    try:
        stat = Path(media).stat()
    except OSError:
        return []
    return json.loads(_tracks(ffmpeg, str(media), stat.st_size, stat.st_mtime_ns))


@lru_cache(maxsize=64)
def _tracks(ffmpeg: str, media: str, _size: int, _mtime_ns: int) -> str:
    try:
        probe = subprocess.run(
            [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "s", "-show_entries",
             "stream=codec_name:stream_tags=language,title:stream_disposition=default,forced", "-of", "json", media],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        streams = json.loads(probe.stdout or "{}").get("streams", [])
    except (OSError, ValueError):
        streams = []
    return json.dumps([{
        "codec": stream.get("codec_name", ""), "language": stream.get("tags", {}).get("language", ""),
        "title": stream.get("tags", {}).get("title", ""),
        "flags": [name for name in ("default", "forced") if stream.get("disposition", {}).get(name)],
    } for stream in streams])


def is_picture(track: dict[str, Any]) -> bool:
    return track["codec"] in PICTURE_CODECS


def name_of(track: dict[str, Any], number: int) -> str:
    return track["title"] or (track["language"] if track["language"] != "und" else "") or f"track {number + 1}"


def _describe(position: int, track: dict[str, Any]) -> list[str]:
    """FFmpeg arguments that keep language, title and flags. Without the flags FFmpeg chooses a default track itself."""
    args = ["-disposition:s:" + str(position), "+".join(track["flags"]) or "0"]
    for key in ("language", "title"):
        if track[key]:
            args += [f"-metadata:s:s:{position}", f"{key}={track[key]}"]
    return args


def _run(command: list[str]) -> str:
    """Run FFmpeg; the answer is empty or what went wrong."""
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    return "" if done.returncode == 0 else (done.stderr.strip() or f"FFmpeg stopped with code {done.returncode}")


# ── from the source film ──────────────────────────────────────────────────────


def _seconds(parts: tuple[str, ...], fraction: int) -> float:
    hours, minutes, seconds, rest = (int(part) for part in parts)
    return hours * 3600 + minutes * 60 + seconds + rest / fraction


def _clock(seconds: float, fraction: int) -> tuple[int, int, int, int]:
    minutes, rest = divmod(round(seconds * fraction), 60 * fraction)
    return (*divmod(minutes, 60), *divmod(rest, fraction))


def _moved(begin: float, end: float, start: float, length: float) -> tuple[float, float] | None:
    """The times in the chosen part, or None if the line is not in it. A line across the cut keeps its rest."""
    begin, end = max(0.0, begin - start), end - start
    if length > 0:
        end = min(end, length)
    return (begin, end) if end - begin >= 0.001 else None


def moved_srt(text: str, start: float, length: float) -> str:
    text = text.replace("\r\n", "\n")
    times = list(SRT_TIME.finditer(text))
    cues = []
    for index, time in enumerate(times):
        body = text[time.end():times[index + 1].start() if index + 1 < len(times) else len(text)]
        if index + 1 < len(times):
            body = re.sub(r"\n\d+[ \t]*\n$", "\n", body)      # the number of the next line
        kept = _moved(_seconds(time.groups()[:4], 1000), _seconds(time.groups()[4:], 1000), start, length)
        if kept and body.strip():
            begin, end = ("{:02d}:{:02d}:{:02d},{:03d}".format(*_clock(value, 1000)) for value in kept)
            cues.append(f"{len(cues) + 1}\n{begin} --> {end}\n{body.strip()}\n")
    return "\n".join(cues)


def moved_ass(text: str, start: float, length: float) -> str:
    lines, found = [], False
    for line in text.replace("\r\n", "\n").split("\n"):
        event = ASS_TIME.match(line)
        if event:
            kept = _moved(_seconds(event.groups()[1:5], 100), _seconds(event.groups()[5:9], 100), start, length)
            if not kept:
                continue
            begin, end = ("{}:{:02d}:{:02d}.{:02d}".format(*_clock(value, 100)) for value in kept)
            line, found = f"{event[1]}{begin},{end}{event[10]}", True
        lines.append(line)
    return "\n".join(lines) if found else ""


def picture_delay(ffmpeg: str, media: Path) -> float:
    """Seconds between the start of the file and its first picture. The finished film starts with the picture."""
    probe = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time:format=start_time", "-of", "json", str(media)],
        capture_output=True, text=True, check=False)
    try:
        found = json.loads(probe.stdout)
        return max(0.0, float(found["streams"][0]["start_time"]) - float(found["format"]["start_time"]))
    except (ValueError, LookupError, TypeError):
        return 0.0


def collect(ffmpeg: str, source: Path, target: Path, start: float, length: float, tell: Callable[[str], None] = print) -> None:
    """Write the subtitles of this part of the film to ``target`` (Matroska). There is no file if the part has none."""
    stat = source.stat()
    signature = {"version": 1, "source": str(source), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "start": round(start, 3), "length": round(length, 3)}
    try:
        known = json.loads(signature_path(target).read_text(encoding="utf-8"))
        if known.pop("tracks") == len(tracks(ffmpeg, target)) and known == signature:
            return
    except (OSError, ValueError, LookupError, AttributeError):
        pass
    target.unlink(missing_ok=True)
    start = max(start, picture_delay(ffmpeg, source))
    found = tracks(ffmpeg, source)
    kept: list[tuple[dict[str, Any], list[str], str]] = []       # track, FFmpeg input, stream of that input
    with tempfile.TemporaryDirectory(prefix="arp_subtitles_") as folder:
        texts = {number: Path(folder) / f"{number}.{'ass' if track['codec'] in STYLED_CODECS else 'srt'}"
                 for number, track in enumerate(found) if not is_picture(track)}

        def read(numbers: list[int]) -> str:
            wanted = [part for number in numbers for part in ("-map", f"0:s:{number}", "-c:s", texts[number].suffix[1:], str(texts[number]))]
            return _run([ffmpeg, "-y", "-v", "error", "-i", str(source), *wanted])

        # One pass through the film for all of them. Only if that fails, one for each, to lose no more than the broken one.
        broken = read(list(texts)) if texts else ""
        for number, track in enumerate(found):
            if number not in texts:
                part = ["-ss", f"{start:.3f}", *(["-t", f"{length:.3f}"] if length > 0 else [])]
                kept.append((track, [*part, "-i", str(source)], f"s:{number}"))
                continue
            if broken and (problem := read([number])):
                tell(f"Subtitles left out: {name_of(track, number)} could not be read ({problem.splitlines()[-1]}).")
                continue
            path = texts[number]
            move = moved_ass if path.suffix == ".ass" else moved_srt
            text = move(path.read_text(encoding="utf-8", errors="replace"), start, length)
            if text:
                path.write_text(text, encoding="utf-8", newline="\n")
                kept.append((track, ["-i", str(path)], "s:0"))
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")

        def write() -> str:
            command = [ffmpeg, "-y", "-v", "error", *(part for _track, given, _stream in kept for part in given)]
            for position, (track, _given, stream) in enumerate(kept):
                command += ["-map", f"{position}:{stream}", *_describe(position, track)]
            if start > 0 and any(is_picture(track) for track, _given, _stream in kept):
                # Pictures from before the part would move everything else behind the time they need.
                command += ["-copypriorss", "0"]
            return _run([*command, "-c", "copy", "-map_chapters", "-1", "-fflags", "+bitexact", "-f", "matroska", str(partial)])

        problem = write() if kept else ""
        if problem and (pictures := [name_of(track, number) for number, track in enumerate(found) if is_picture(track)]):
            tell(f"Subtitles left out: {', '.join(pictures)} could not be read ({problem.splitlines()[-1]}).")
            kept = [item for item in kept if not is_picture(item[0])]
            problem = write() if kept else ""
        if problem:
            partial.unlink(missing_ok=True)
            tell(f"The subtitles of the film could not be taken over: {problem.splitlines()[-1]}")
            return
        if kept:
            replace_with_retry(partial, target)
        partial.unlink(missing_ok=True)
    write_signature(target, {**signature, "tracks": len(kept)})


# ── into the finished film ────────────────────────────────────────────────────


def _tell_taken(found: list[tuple[int, dict[str, Any]]]) -> None:
    print("Subtitles taken over: " + ", ".join(name_of(track, number) for number, track in found), flush=True)


def fitting(ffmpeg: str, subtitles: str | Path | None, output: Path) -> Path | None:
    """The tracks this film file can hold, in the form it holds them in; the others are named and left out.

    Done before the film is written, so that a track FFmpeg does not like cannot spoil hours of work.
    """
    if not subtitles or not Path(subtitles).is_file():
        return None
    subtitles, found = Path(subtitles), tracks(ffmpeg, Path(subtitles))
    if not found:
        return None
    if output.suffix.lower() == ".mkv":
        _tell_taken(list(enumerate(found)))
        return subtitles
    kind = output.suffix[1:].upper()
    texts = []
    for number, track in enumerate(found):
        if is_picture(track):
            print(f"Subtitles left out: {name_of(track, number)} is made of pictures, not text, and an {kind} file can only hold text.", flush=True)
        else:
            texts.append((number, track))
    target = output.with_name(f"{output.stem}.subtitles.partial{output.suffix}")

    def convert(chosen: list[tuple[int, dict[str, Any]]]) -> str:
        wanted = [part for number, _track in chosen for part in ("-map", f"0:s:{number}")]
        notes = [part for position, (_number, track) in enumerate(chosen) for part in _describe(position, track)]
        # These files have no field for the title. Players show this name instead.
        for position, (_number, track) in enumerate(chosen):
            notes += [f"-metadata:s:s:{position}", f"handler_name={track['title']}"] if track["title"] else []
        return _run([ffmpeg, "-y", "-v", "error", "-i", str(subtitles), *wanted, "-c:s", "mov_text", *notes, str(target)])

    if texts and (problem := convert(texts)):
        good = []
        for number, track in texts:
            if problem := convert([(number, track)]):
                print(f"Subtitles left out: {name_of(track, number)} could not be converted ({problem.splitlines()[-1]}).", flush=True)
            else:
                good.append((number, track))
        texts = good if good and not convert(good) else []
    if not texts:
        target.unlink(missing_ok=True)
        return None
    _tell_taken(texts)
    return target


def output_args(ffmpeg: str, prepared: Path | None, position: int) -> list[str]:
    """FFmpeg arguments that lay the prepared tracks, input number ``position``, into the film."""
    if not prepared:
        return []
    notes = [part for number, track in enumerate(tracks(ffmpeg, prepared)) for part in _describe(number, track)]
    return ["-map", f"{position}:s", "-c:s", "copy", *notes]


def input_args(prepared: Path | None) -> list[str]:
    return ["-i", str(prepared)] if prepared else []


def forget(prepared: Path | None) -> None:
    """Delete the converted copy; the collected subtitles themselves stay."""
    if prepared and ".subtitles.partial" in prepared.name:
        prepared.unlink(missing_ok=True)


def digest(subtitles: str | Path | None) -> str:
    if not subtitles or not Path(subtitles).is_file():
        return ""
    return hashlib.sha256(Path(subtitles).read_bytes()).hexdigest()[:16]


def noted(signature: dict[str, Any], subtitles: str | Path | None) -> dict[str, Any]:
    """The signature of a film with these subtitles; unchanged for a film without."""
    mark = digest(subtitles)
    return {**signature, NOTE: mark} if mark else signature


def reuse(ffmpeg: str, film: Path, signature: dict[str, Any], subtitles: str | Path | None, fits: Callable[[dict[str, Any]], bool]) -> bool:
    """Whether the finished film can stay as it is, apart from its subtitles. They are exchanged without encoding it again."""
    try:
        had = json.loads(signature_path(film).read_text(encoding="utf-8")).get(NOTE, "")
    except (OSError, ValueError, AttributeError):
        had = ""
    if not fits({**signature, NOTE: had} if had else signature):
        return False
    if had != digest(subtitles) and exchange(ffmpeg, film, subtitles):
        write_signature(film, noted(signature, subtitles))
    return True


def exchange(ffmpeg: str, film: Path, subtitles: str | Path | None) -> bool:
    """Give a finished film these subtitles instead of those it has. Picture and sound are copied."""
    prepared = fitting(ffmpeg, subtitles, film)
    if not prepared and not tracks(ffmpeg, film):
        return True
    partial = film.with_name(f"{film.stem}.partial{film.suffix}")
    front = ["-movflags", "+faststart"] if film.suffix.lower() == ".mp4" else []
    problem = _run([ffmpeg, "-y", "-v", "error", "-i", str(film), *input_args(prepared), "-map", "0:v", "-map", "0:a?", "-c", "copy",
                    *output_args(ffmpeg, prepared, 1), *front, str(partial)])
    forget(prepared)
    if problem or count_video_packets(ffmpeg, partial) != count_video_packets(ffmpeg, film):
        partial.unlink(missing_ok=True)
        print(f"The film stays as it is, without its subtitles: {problem or 'the copy was not complete'}", flush=True)
        return False
    replace_with_retry(partial, film)
    return True
