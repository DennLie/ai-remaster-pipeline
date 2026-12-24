"""Write a film in several parts at the same time and join them, with the pictures of a single run.

One encoder keeps two to three cores busy, however many there are. So several of them write a film, each its own part.
Every part reads the film from the beginning, puts all of it through the same filters and keeps only its share of what
comes out. That way the pictures are those of a single run, whatever the filters do and however the film is stored:
nothing depends on a jump to the right place. To read a picture and drop it takes a thirtieth of the time that it takes
to write one in VP9, and a sixteenth in AV1. See docs/working-files-measured.md.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from common import end_process, ffprobe_for
from intermediate_video import KEYFRAME_EVERY
from stream_copy import count_video_packets

AT_MOST = 8
PIXELS_AT_ONCE = 25_000_000  # with what reads the film for it, an encoder takes 0.35 GB of memory in Full HD and four times that in 4K
READING = 0.06  # what it takes to read a picture and drop it, where writing one is 1
READ_AHEAD = 30  # seconds of the film that FFmpeg may have read but not yet written while it joins the parts


def starts_of(pictures: int, pixels: int) -> list[int]:
    """The first picture of each part. A single run would have a keyframe there too, so the film does not get larger.

    The later a part begins, the more it has to read before that, and the shorter it is: so all are done at the same time.
    """
    parts = max(1, min(os.cpu_count() or 1, AT_MOST, PIXELS_AT_ONCE // max(1, pixels)))
    places = [1 - (1 - READING) ** part for part in range(parts + 1)]
    starts = {int(pictures * place / places[-1]) // KEYFRAME_EVERY * KEYFRAME_EVERY for place in places[:-1]}
    # How many pictures there are is an estimate. None may be left over for a part that begins just before the end.
    return sorted(start for start in starts if start == 0 or start <= pictures - KEYFRAME_EVERY)


def write_in_parts(
    ffmpeg: str, given: list[str], filters: str, codec: list[str], pictures: int, pixels: int, folder: Path, sound: list[str], output: Path,
    told: Callable[[int], None] = lambda pictures: None, running: set | None = None, stopped: Callable[[], bool] = lambda: False,
) -> bool:
    """Write the picture of ``given``, FFmpeg's options up to the input, in parts of its own ``folder``, and join them.

    It has about so many ``pictures`` of so many ``pixels``. ``sound`` are the options of the joined file for all but the
    picture; there ``given`` is input 1. ``told`` hears how many pictures are written. The processes are in ``running``
    while they run, for whoever wants to end them; ``stopped`` says that this has happened.

    False if this film has to be written in one go: it is too short, it is not written in VP9 or AV1, it was stopped, or it
    has fewer pictures than was thought.
    """
    starts = starts_of(pictures, pixels)
    if len(starts) < 2 or not {"libvpx-vp9", "libaom-av1"} & set(codec):
        return False
    shutil.rmtree(folder, ignore_errors=True)  # from a run that was killed
    folder.mkdir(parents=True)
    paths = [folder / f"{number}.partial.mkv" for number in range(len(starts))]
    running = set() if running is None else running
    # Side by side, encoders with one thread each get more done than those that share out their own work.
    threads = -(-(os.cpu_count() or 1) // len(starts))
    counts = [0] * len(starts)

    def writing(number: int, key: str, value: str) -> bool:
        if key == "frame" and value.isdigit():
            counts[number] = int(value)
            told(sum(counts))
        if (key, value) != ("progress", "end"):
            return True
        return counts[number] == starts[number + 1] - starts[number] if number + 1 < len(starts) else counts[number] > 0

    try:
        jobs = []
        for path, first, until in zip(paths, starts, [*starts[1:], None]):
            share = f"trim=start_frame={first}" + (f":end_frame={until}" if until else "")
            jobs.append([
                "-threads", "2", *given, "-map", "0:v:0", "-vf", f"{filters},{share}", *codec,
                # Without its look ahead, of which this way of encoding makes no use, an encoder gives the same pictures with half the memory.
                "-lag-in-frames", "0", "-threads", str(threads), "-map_chapters", "-1", "-f", "matroska", str(path),
            ])
        if not _run(ffmpeg, jobs, writing, running, stopped):
            return False
        begins = [_begin(ffmpeg, path) for path in paths]

        def joining(_number: int, key: str, value: str) -> bool:
            """Drop what is read, so that the disk never has to hold the film twice."""
            if key == "out_time_us" and value.isdigit():
                for path, end in zip(paths, begins[1:]):
                    if int(value) / 1e6 > end + READ_AHEAD:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:  # Windows, while FFmpeg still holds it
                            pass
            return True

        # Each part is given its exact length, so that every picture is shown when it was in a single run.
        lengths = [f"duration {after - begin:.6f}\n" for begin, after in zip(begins, begins[1:])]
        listing = folder / "parts.txt"
        listing.write_text("".join(f"file '{path.name}'\n{length}" for path, length in zip(paths, [*lengths, ""])), encoding="utf-8")
        join = ["-itsoffset", f"{begins[0]:.6f}", "-f", "concat", "-i", str(listing), *given, "-map", "0:v:0", *sound, "-c:v", "copy", str(output)]
        if not _run(ffmpeg, [join], joining, running, stopped):
            return False
        return count_video_packets(ffmpeg, output) == sum(counts)
    finally:
        for _attempt in range(20):
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                break
            time.sleep(0.1)  # Windows, for a moment after FFmpeg has ended


def _begin(ffmpeg: str, path: Path) -> float:
    """When the first picture is shown, in seconds."""
    probe = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(probe.stdout.split()[0].strip(","))


def _run(ffmpeg: str, jobs: list[list[str]], told: Callable[[int, str, str], bool], running: set, stopped: Callable[[], bool]) -> bool:
    """Run FFmpeg with each of these options at the same time, until all are done, one fails or ``told`` answers no.

    ``told`` hears the number of the job, and what FFmpeg says about its progress.
    """
    processes: list[subprocess.Popen] = []
    problems: list[str] = []

    def end_all(problem: str) -> None:
        problems.append(problem)
        for process in processes:
            end_process(process)

    def follow(number: int, options: list[str]) -> None:
        said: list[str] = []
        process = subprocess.Popen(
            [ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-stats_period", "0.5", "-progress", "pipe:1", "-nostats", *options],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        processes.append(process)
        running.add(process)
        if problems or stopped():
            end_process(process)
        assert process.stdout is not None
        for line in process.stdout:
            key, sign, value = line.strip().partition("=")
            if not sign:
                said.append(key)
            elif not told(number, key, value.strip()) and not problems:
                end_all("")
        failed = process.wait()
        running.discard(process)
        if failed and not problems:
            end_all("\n".join(filter(None, said[-20:])) or "FFmpeg failed without a word.")

    def work(number: int, options: list[str]) -> None:
        try:
            follow(number, options)
        except Exception as error:  # noqa: BLE001 - raised again below, outside this thread
            end_all(str(error) or repr(error))

    # No pool: Python waits for the threads of a pool when it ends, and these may take an hour.
    waiting = [threading.Thread(target=work, args=(number, job), daemon=True) for number, job in enumerate(jobs)]
    for thread in waiting:
        thread.start()
    try:
        for thread in waiting:
            thread.join()
    except BaseException:
        end_all("")
        raise
    if problems and problems[0] and not stopped():
        raise RuntimeError(problems[0])
    return not problems and not stopped()
