"""Films from television, DVD and phones: whole pictures at an even pace before any other step."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from ai_remaster_gui import film_list, media, source_frames
from ai_remaster_gui import server as app
from ai_remaster_gui.runtime_settings import default_settings
from scripts.stream_copy import stream_format

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
WIDTH, HEIGHT = 320, 240
CODEC = ("-c:v", "libx264", "-preset", "ultrafast", "-crf", "8")
HALVES = (*CODEC, "-flags", "+ilme+ildct")
CLIPS = {
    # Film on an NTSC disc: four pictures spread over five.
    "ntsc": ("settb=1001/24000,setpts=N,telecine=pattern=23,setfield=tff", ("-r", "30000/1001", *HALVES)),
    # Film on a PAL disc, its halves one step apart.
    "shifted": ("settb=1/25,setpts=N,phase=mode=t,setfield=tff", ("-r", "25", *HALVES)),
    # A video camera: each half shows its own moment.
    "video": ("settb=1/50,setpts=N,fps=50,tinterlace=interleave_top,setfield=tff", ("-r", "25", *HALVES)),
    "gaps": ("select='mod(n,7)*mod(n+3,11)'", ("-fps_mode", "vfr", *CODEC)),
    "film": ("null", CODEC),
    # Stored squeezed: the points are wider than high, narrower than high, and wider in halves that do not fit.
    "wide": ("setsar=16/15", CODEC),
    "narrow": ("setsar=8/9", CODEC),
    "both": ("settb=1/25,setpts=N,phase=mode=t,setfield=tff,setsar=64/45", ("-r", "25", *HALVES)),
    "nearly": ("setsar=1280/1281", CODEC),
}


def original() -> np.ndarray:
    """Ten seconds of film: a picture that moves past, with a thing that moves in it."""
    rng = np.random.default_rng(4)
    view = cv2.GaussianBlur(cv2.resize(rng.integers(0, 256, (50, 260), np.uint8), (1300, HEIGHT), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2)
    shown = np.stack([view[:, at * 4:at * 4 + WIDTH] for at in range(240)])
    for at, picture in enumerate(shown):
        cv2.circle(picture, (60 + at, 120 + int(60 * np.sin(at / 9))), 30, 235, -1, cv2.LINE_AA)
    return shown


def make(folder: Path, name: str, *more: str) -> Path:
    path = folder / f"{name}.mkv"
    graph, codec = CLIPS[name]
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-",
         *more, "-vf", f"format=yuv420p,{graph}", "-t", "4", *codec, str(path)],
        input=original().tobytes(), check=True,
    )
    return path


def pictures(path: Path) -> np.ndarray:
    command = [FFMPEG, "-v", "error", "-i", str(path), "-vf", "format=yuv420p,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    data = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float32)


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg is not installed")
class SourceFramesTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_each_kind_of_file_is_recognised(self) -> None:
        wanted = {"ntsc": "film@tff@24000/1001", "shifted": "pair@bff@25", "video": "whole@tff@25", "gaps": "even@24", "film": "as_is",
                  "wide": "square@342x240", "narrow": "square@320x270", "both": "pair@bff@25+square@456x240", "nearly": "as_is"}
        found = {name: source_frames.look(make(self.folder, name), FFMPEG, FFPROBE) for name in CLIPS}
        self.assertEqual(found, wanted)

    def test_a_fine_pattern_is_not_taken_for_halves(self) -> None:
        # Whole pictures that look combed: only a real order of halves can be put together, and 24 a second is never television.
        for rate, combed, joined, wanted in (
            ("24/1", (0, 80, 141, 0, 221), (0, 80, 141, 0, 221), "as_is"), ("25/1", (0, 80, 141, 0, 221), (0, 80, 141, 0, 221), "as_is"),
            ("25/1", (0, 80, 141, 0, 221), (0, 5, 216, 0, 221), "pair@bff@25"), ("25/1", (200, 0, 21, 0, 221), (190, 10, 21, 0, 221), "whole@tff@25"),
        ):
            with (
                self.subTest(rate=rate, combed=combed), mock.patch.object(source_frames, "_basics", return_value=(240, [Fraction(rate)], 9.0)),
                mock.patch.object(source_frames, "_halves", side_effect=[combed, joined]), mock.patch.object(source_frames, "_times", return_value=[]),
            ):
                self.assertEqual(source_frames._look(self.folder / "film.mkv", "", ""), wanted)

    def test_an_unreadable_file_is_left_alone(self) -> None:
        broken = self.folder / "broken.mkv"
        broken.write_bytes(b"no film")
        self.assertEqual(source_frames.look(broken, FFMPEG, FFPROBE), "as_is")

    def test_the_pace_of_a_disc_is_that_of_its_film(self) -> None:
        # Two and three half pictures in turn, in whole milliseconds: 24 pictures a second, not 30 and not 20.
        halves = np.cumsum([2, 3] * 40) * 1001 / 60000
        steps = np.diff(np.round(halves, 3)).tolist()
        self.assertEqual(source_frames._uneven_pace(steps, [Fraction(30000, 1001)]), Fraction(24000, 1001))
        self.assertIsNone(source_frames._uneven_pace([0.041, 0.042, 0.042] * 30, [Fraction(24)]), "rounding is no uneven pace")

    def working_copy(self, name: str, *more: str, **section: str) -> tuple[Path, Path]:
        source = make(self.folder, name, *more)
        settings = default_settings(include_newest_source=False)
        settings["global"].update(source=str(source), source_frames=source_frames.look(source, FFMPEG, FFPROBE), **section)
        settings["cloud"]["intermediate_format"] = "lossless"
        with mock.patch.object(media, "ROOT", self.folder), mock.patch.object(media.state, "APP"):
            media.ensure_source_section_clip(settings)
            return source, media.source_section_output_for(settings)

    def test_film_pictures_come_back_without_loss(self) -> None:
        film = original().astype(np.float32)
        for name, rate in (("ntsc", Fraction(24000, 1001)), ("shifted", Fraction(25))):
            with self.subTest(name):
                source, copy = self.working_copy(name)
                repaired = pictures(copy)
                self.assertAlmostEqual(len(repaired) / 4, float(rate), delta=0.7)
                self.assertEqual(source_frames._basics(copy, FFPROBE)[1][0], rate)

                def distance(shown: np.ndarray) -> float:
                    """Of each picture to the film picture that is most like it."""
                    return float(np.median([np.abs(film[max(0, at - 6):at + 7] - shown[at]).mean((1, 2)).min() for at in range(10, 80, 7)]))

                self.assertLess(distance(repaired), 1.5)
                self.assertGreater(distance(pictures(source)), 2 * distance(repaired))

    def test_a_squeezed_film_gets_its_true_shape(self) -> None:
        for name, size in (("wide", "342x240"), ("narrow", "320x270"), ("both", "456x240")):
            with self.subTest(name):
                source, copy = self.working_copy(name)
                self.assertEqual(stream_format("ffmpeg", copy)[2:4], tuple(size.split("x")))
                self.assertEqual(stream_format("ffmpeg", copy)[5], "1:1")
                self.assertIn(f"square-{size}", copy.name)
        self.assertEqual(len(source_frames.texts(source_frames.look(source, FFMPEG, FFPROBE))), 2, "halves and shape are both mentioned")
        self.assertEqual(source_frames.repair_of({"global": {"source_frames": "pair@tff@25+melt@9"}}), "")

    def test_a_part_of_a_film_is_repaired_too(self) -> None:
        _source, copy = self.working_copy("video", section_start="1", section_end="3")
        self.assertEqual(len(pictures(copy)), 50)
        self.assertIn("whole-tff-25", copy.name)

    def test_gaps_are_filled_and_the_sound_stays_where_it_was(self) -> None:
        # The sound starts one second after the picture.
        source, copy = self.working_copy("gaps", "-itsoffset", "1", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000")
        self.assertLess(len(pictures(source)), 80)
        self.assertAlmostEqual(len(pictures(copy)), 96, delta=2)
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(copy), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], check=True, capture_output=True).stdout
        loud = np.flatnonzero(np.abs(np.frombuffer(raw, np.int16)) > 500)
        self.assertAlmostEqual(loud[0] / 8000, 1.0, delta=0.06)


class ChosenOnceTests(unittest.TestCase):
    """The answer belongs to the film. Work that was begun without it is not thrown away."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.film = self.folder / "film.mkv"
        self.film.write_bytes(b"film")
        for patcher in (
            mock.patch.object(app, "SETTINGS_FILE", self.folder / "settings.json"),
            mock.patch.object(film_list, "FILE", self.folder / "films.json"),
            mock.patch.object(app, "local_tool", return_value="ffmpeg"),
            mock.patch.object(app, "manifest_for_outpainted", return_value=str(self.folder / "no_shots.csv")),
            mock.patch.object(source_frames, "_look", return_value="whole@tff@25"),
            mock.patch.dict(source_frames.FOUND, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = app.PipelineApp()
        self.app.settings = default_settings()  # not what other tests have saved
        self.app.settings["global"]["source"] = str(self.film)

    def test_a_new_film_is_repaired_from_the_start(self) -> None:
        self.app.settle_source_frames()
        self.assertEqual(self.app.settings["global"]["source_frames"], "whole@tff@25")
        self.assertIn("source_sections", media.pipeline_source_text(self.app.settings))
        self.assertTrue(self.app.source_frames_state()["on"])

    def test_a_film_with_a_shot_list_goes_on_as_it_was(self) -> None:
        shots = self.folder / "shots.csv"
        shots.write_text("start,end\n", encoding="utf-8")
        with mock.patch.object(app, "manifest_for_outpainted", return_value=str(shots)):
            self.app.settle_source_frames()
        self.assertEqual(media.pipeline_source_text(self.app.settings), str(self.film))
        state = self.app.source_frames_state()
        self.assertEqual((state["on"], state["offer"]), (False, "whole@tff@25"), "but Overview offers it")

    def test_a_choice_stays_until_another_film_is_chosen(self) -> None:
        self.app.update_settings("global", {"source_frames": "as_is"})
        self.app.settle_source_frames()
        self.assertEqual(self.app.settings["global"]["source_frames"], "as_is")
        other = self.folder / "other.mkv"
        other.write_bytes(b"film")
        self.app.update_settings("global", {"source": str(other)})
        self.assertEqual(self.app.settings["global"]["source_frames"], "")


if __name__ == "__main__":
    unittest.main()
