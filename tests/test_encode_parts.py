"""A working copy that is written in several parts at once is the one that a single run writes."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from ai_remaster_gui import media, repeated_pictures

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import encode_parts  # noqa: E402
import intermediate_video  # noqa: E402
import scene_insert  # noqa: E402
from intermediate_video import codec_args  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
WIDTH, HEIGHT = 160, 96


def pictures(count: int) -> np.ndarray:
    """Every picture tells its number by the place of a bright bar, below which a pattern moves on."""
    pattern = cv2.GaussianBlur(np.random.default_rng(3).normal(110, 60, (HEIGHT, WIDTH + 2 * count)), (0, 0), 1.5)
    shown = np.stack([pattern[:, 2 * at:2 * at + WIDTH] for at in range(count)])
    for at, picture in enumerate(shown):
        picture[:32] = 30
        for bit in range(9):
            picture[8:24, 8 + 16 * bit:20 + 16 * bit] = 220 if at >> bit & 1 else 30
    return shown.clip(0, 255).astype(np.uint8)


def numbers(film: Path) -> list[int]:
    """Which picture is where."""
    command = [FFMPEG, "-v", "error", "-i", str(film), "-map", "0:v:0", "-vf", "format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    shown = np.frombuffer(subprocess.run(command, check=True, capture_output=True).stdout, np.uint8).reshape(-1, HEIGHT, WIDTH)
    return [sum(1 << bit for bit in range(9) if picture[12:20, 11 + 16 * bit:17 + 16 * bit].mean() > 120) for picture in shown]


def stored(film: Path, stream: str, entries: str) -> str:
    command = ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", entries, "-of", "csv=p=0", str(film)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
class WrittenInPartsTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for patcher in (
            mock.patch.object(encode_parts.os, "cpu_count", return_value=4), mock.patch.object(media, "ROOT", self.folder),
            mock.patch.object(media.state, "APP"), mock.patch.object(media.disk_space, "shortage", return_value=""),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def film(self, count: int = 300, *more: str, name: str = "film.mkv") -> Path:
        """24 pictures a second, with sound that is a second longer."""
        path = self.folder / name
        subprocess.run(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-",
             "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={count / 24 + 1}", *more,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "flac", str(path)],
            input=pictures(count).tobytes(), check=True,
        )
        return path

    def copy(self, film: Path, **values: str) -> tuple[Path, int]:
        """The working copy, and how many encoders wrote it."""
        settings = {"global": {"source": str(film), **values}, "cloud": {"intermediate_format": "high"}}
        with mock.patch.object(subprocess, "Popen", side_effect=subprocess.Popen) as started:
            media.ensure_source_section_clip(settings)
        copy = media.source_section_output_for(settings)
        self.assertEqual([path.name for path in copy.parent.iterdir()], [copy.name], "nothing else is left")
        return copy, sum(codec_args("high")[1] in call.args[0] for call in started.call_args_list)

    def test_every_picture_and_its_time_is_that_of_a_single_run(self) -> None:
        for name, repair, section, av1 in (
            ("part.mp4", "as_is", {"section_start": "1.5", "section_end": "11"}, True),
            ("old.mp4", "as_is", {"section_start": "1.5", "section_end": "11"}, False),
            ("twice.mkv", "once@20@24", {}, True),
            ("halves.mkv", "whole@tff@24", {"section_start": "0.7", "section_end": "10"}, True),
        ):
            with self.subTest(name), mock.patch.object(intermediate_video, "av1_works", return_value=av1 and intermediate_video.av1_works()):
                film = self.film(300, *(["-vf", "settb=1/120,setpts=6*N,fps=24"] if repair.startswith("once") else []), name=name)
                copy, encoders = self.copy(film, source_frames=repair, **section)
                self.assertEqual(encoders, 4)
                parts = copy.replace(self.folder / "parts.mkv")
                with mock.patch.object(encode_parts, "starts_of", return_value=[0]):
                    single, encoders = self.copy(film, source_frames=repair, **section)
                self.assertEqual(encoders, 1)
                self.assertEqual(numbers(parts), numbers(single))
                self.assertGreater(len(numbers(parts)), 180)
                for stream, entries in (("v:0", "packet=pts_time,flags"), ("a:0", "packet=pts_time,size"),
                                        ("v:0", "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,color_space,color_range")):
                    self.assertEqual(stored(parts, stream, entries), stored(single, stream, entries), entries)
                single.unlink()

    def test_a_film_with_fewer_pictures_than_it_says_is_still_whole(self) -> None:
        film = self.film(200)
        with mock.patch.object(media, "size_of_working_copy", return_value=(400, WIDTH * HEIGHT)):
            copy, _encoders = self.copy(film, source_frames="as_is", section_start="0", section_end="9")
        self.assertEqual(numbers(copy), list(range(200)))

    def test_a_film_that_cannot_be_read_says_why_and_leaves_nothing(self) -> None:
        film = self.film(200)
        settings = {"global": {"source": str(film), "section_start": "0", "section_end": "8"}, "cloud": {}}
        with (
            mock.patch.object(media, "intermediate_codec_args", return_value=[*codec_args("high"), "-crf", "99"]),
            self.assertRaisesRegex(RuntimeError, "crf"),
        ):
            media.ensure_source_section_clip(settings)
        self.assertEqual(list((self.folder / "intermediate/source_sections").iterdir()), [])

    def test_a_stopped_copy_leaves_nothing_behind(self) -> None:
        film = self.film(300)
        settings = {"global": {"source": str(film), "section_start": "0", "section_end": "12"}, "cloud": {}}
        told: list[int] = []

        def stop(percent: int, _label: str) -> None:
            told.append(percent)
            if percent > 5:
                media.stop_source_section_trims()

        with self.assertRaises(RuntimeError):
            media.ensure_source_section_clip(settings, progress=stop)
        self.assertLess(max(told), 100)
        self.assertEqual(list((self.folder / "intermediate/source_sections").iterdir()), [])
        self.assertEqual(media._section_processes, set())
        self.assertTrue(media.ensure_source_section_clip(settings), "and it can be made after that")

    def test_quitting_does_not_wait_for_the_copy(self) -> None:
        film = self.folder / "long.mkv"
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=24:d=60", "-c:v", "libx264", "-preset", "ultrafast", str(film)], check=True)
        program = textwrap.dedent(f"""
            import time
            from pathlib import Path
            from ai_remaster_gui import media
            media.ROOT = Path({str(self.folder)!r})
            settings = {{"global": {{"source": {str(film)!r}, "section_start": "0", "section_end": "59"}}, "cloud": {{}}}}
            media.disk_space.shortage = lambda needed: ""
            media.source_section_job_state(settings)
            while media.source_section_job_state(settings)["percent"] < 1:
                time.sleep(0.1)
            print("writing", flush=True)
        """)
        with subprocess.Popen([sys.executable, "-c", program], cwd=ROOT, stdout=subprocess.PIPE, text=True) as process:
            self.assertEqual(process.stdout.readline(), "writing\n")
            begun = time.monotonic()
            process.wait(60)
        self.assertLess(time.monotonic() - begun, 20)
        self.assertEqual(list((self.folder / "intermediate/source_sections").iterdir()), [])

    def test_the_parts_go_while_they_are_joined(self) -> None:
        film, seen = self.film(300), []

        def run(ffmpeg: str, jobs: list, told, *more) -> bool:
            if jobs[0][0] == "-itsoffset":
                parts = self.folder / "parts"
                for seconds in (3, 33, 41, 80):  # the second part begins after 2, the third after 6 and the last after 8 seconds
                    told(0, "out_time_us", str(seconds * 1_000_000))
                    seen.append(sorted(path.name for path in parts.glob("*.mkv")))
                return False
            return write(ffmpeg, jobs, told, *more)

        write = encode_parts._run
        with mock.patch.object(encode_parts, "_run", side_effect=run):
            encode_parts.write_in_parts(
                FFMPEG, ["-i", str(film)], "null", codec_args("low"), 300, WIDTH * HEIGHT, self.folder / "parts", ["-f", "matroska"], self.folder / "joined.mkv",
            )
        names = [f"{number}.partial.mkv" for number in range(4)]
        self.assertEqual(seen, [names, names[1:], names[3:], names[3:]])

    def test_the_film_in_which_scenes_are_exchanged_is_written_in_parts_too(self) -> None:
        # The sound begins two seconds before the picture.
        film = self.film(300, "-map", "0:v", "-map", "1:a", "-output_ts_offset", "0", "-vf", "setpts=PTS+2/TB")
        with mock.patch.object(subprocess, "Popen", side_effect=subprocess.Popen) as started:
            copy = scene_insert.working_film(FFMPEG, film, self.folder / "work", "high")
        self.assertEqual(sum(codec_args("high")[1] in call.args[0] for call in started.call_args_list), 4)
        self.assertEqual(numbers(copy), list(range(300)))
        self.assertEqual([path.name for path in copy.parent.iterdir()], [copy.name])
        self.assertEqual(stored(copy, "v:0", "packet=pts_time").split(), sorted(stored(film, "v:0", "packet=pts_time").split(), key=float))


class SharesTests(unittest.TestCase):
    def test_parts_begin_at_keyframes_and_fit_the_machine(self) -> None:
        for cores, count, pixels, parts in (
            (4, 22531, 1920 * 1080, 4), (32, 100_000, 1920 * 1080, 8), (32, 100_000, 3840 * 2160, 3),
            (8, 100, 1920 * 1080, 2), (8, 60, 100, 1), (1, 5000, 100, 1),
        ):
            with self.subTest(cores=cores, count=count, pixels=pixels), mock.patch.object(encode_parts.os, "cpu_count", return_value=cores):
                starts = encode_parts.starts_of(count, pixels)
                self.assertEqual(len(starts), parts)
                self.assertEqual((starts[0], {start % encode_parts.KEYFRAME_EVERY for start in starts}), (0, {0}))
                self.assertLess(starts[-1], count)


@unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
class DifferencesTests(unittest.TestCase):
    def test_pictures_differ_as_much_as_ffmpeg_says(self) -> None:
        """Copies that were made before were made by those numbers: the same film has to keep the same pictures."""
        with tempfile.TemporaryDirectory() as folder:
            film = Path(folder) / "film.mkv"
            subprocess.run(
                [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=162x90:r=24:d=5,noise=alls=9:allf=t,format=yuv420p10le", "-c:v", "ffv1", str(film)], check=True,
            )
            given = ["-ss", "1", "-t", "3", "-i", str(film)]
            told = subprocess.run(
                [FFMPEG, "-v", "error", *given, "-vf", "scale=iw/2:-2:flags=area,format=gray,signalstats,metadata=print:key=lavfi.signalstats.YDIF:file=-", "-f", "null", "-"],
                check=True, capture_output=True, text=True,
            ).stdout
            wanted = [float(line.partition("=")[2]) for line in told.splitlines() if line.startswith("lavfi.signalstats.YDIF=")]
            self.assertEqual(repeated_pictures.changes(given, FFMPEG), wanted)
            self.assertEqual(len(wanted), 72)
            with self.assertRaises(subprocess.CalledProcessError):
                repeated_pictures.changes(["-i", str(film.with_name("none.mkv"))], FFMPEG)


if __name__ == "__main__":
    unittest.main()
