"""What a working file loses. The same settings can mean something else in the next version of the encoder."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import copy_to_comfy_input, find_ffmpeg  # noqa: E402
from intermediate_video import av1_works, codec_args  # noqa: E402
from stream_copy import count_frames, stream_format  # noqa: E402

try:
    FFMPEG = find_ffmpeg()
except FileNotFoundError:
    FFMPEG = ""

WIDTH, HEIGHT, FRAMES = 320, 180, 24


def fading_pan() -> np.ndarray:
    """A camera that moves over soft shapes below a smooth sky, with grain, while the light goes down."""
    chance = np.random.default_rng(1)
    wide = np.linspace(60, 190, WIDTH + 200)[None].repeat(HEIGHT, 0)
    wide[60:] += cv2.GaussianBlur(chance.normal(0, 1, wide.shape), (0, 0), 3)[60:] * 160
    frames = [wide[:, at * 4:at * 4 + WIDTH] * (1 - at / 40) + chance.normal(0, 2, (HEIGHT, WIDTH)) for at in range(FRAMES)]
    return (np.clip(frames, 0, 255) * 4).astype("<u2")


@unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
class WorkingFileTests(unittest.TestCase):
    def test_one_more_working_file_changes_the_picture_by_less_than_one_level(self) -> None:
        for codec in ("av1", "vp9"):
            with self.subTest(codec):
                self.less_than_one_level(codec)

    def less_than_one_level(self, codec: str) -> None:
        with tempfile.TemporaryDirectory() as folder_text:
            given, stored = Path(folder_text) / "given.mkv", Path(folder_text) / "stored.mkv"
            grey = ["-f", "rawvideo", "-pix_fmt", "gray10le"]
            subprocess.run([
                FFMPEG, "-v", "error", *grey, "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-",
                "-vf", "scale=out_range=tv,format=yuv420p10le", "-c:v", "ffv1", str(given),
            ], input=fading_pan().tobytes(), check=True)
            subprocess.run([FFMPEG, "-v", "error", "-i", str(given), *codec_args("high", codec), str(stored)], check=True)

            def pictures(path: Path) -> np.ndarray:
                raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", "extractplanes=y", *grey, "-"], capture_output=True, check=True).stdout
                return np.frombuffer(raw, "<u2").reshape(FRAMES, HEIGHT, WIDTH).astype(float) / 4

            off = pictures(stored) - pictures(given)
        places = np.abs(off[:, :176].reshape(FRAMES, 11, 16, 20, 16).mean((2, 4)))
        self.assertGreater(10 * np.log10(255**2 / np.mean(off**2)), 41)
        self.assertLess(np.quantile(places, 0.99), 1, "smooth areas are off, which shows as blocks and unrest")

    def test_a_model_is_never_given_av1(self) -> None:
        """ComfyUI has an OpenCV of its own, which may not know it."""
        with tempfile.TemporaryDirectory() as folder_text:
            folder = Path(folder_text)
            for codec in ("av1", "vp9"):
                film = folder / f"{codec}.mkv"
                subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=24:d=1", *codec_args("high", codec), str(film)], check=True)
                names = [copy_to_comfy_input(film, folder / "comfy", "arp") for _ in range(2)]
                self.assertEqual(names[0], names[1])
                given = folder / "comfy" / "input" / names[0]
                self.assertEqual((stream_format(FFMPEG, given)[0], count_frames(FFMPEG, given)), ("vp9", 24))
            self.assertEqual(len(list(given.parent.iterdir())), 2, "each was written once")

    def test_av1_is_written_wherever_it_works(self) -> None:
        self.assertEqual(codec_args("high")[1], "libaom-av1" if av1_works() else "libvpx-vp9")
        self.assertIn("ffv1", codec_args("lossless"))

    def test_a_film_whose_sound_begins_first_is_read_without_a_word(self) -> None:
        """AAC sound begins 21 ms before the picture. FFmpeg then complained about every third picture that it passed on:
        tens of thousands of lines for a film, and a step that does not read them stood still for ever."""
        with tempfile.TemporaryDirectory() as folder_text:
            folder = Path(folder_text)
            film, output = folder / "film.mkv", folder / "bright.mkv"
            subprocess.run([
                FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x48:r=24:d=125,vignette=PI/3", "-c:v", "ffv1", str(folder / "silent.mkv"),
            ], check=True)
            subprocess.run([
                FFMPEG, "-v", "error", "-itsoffset", "0.021", "-i", str(folder / "silent.mkv"), "-f", "lavfi", "-i", "sine=d=125",
                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "flac", str(film),
            ], check=True)
            shared = [sys.executable, "-u"]
            for command in (
                [*shared, str(ROOT / "scripts" / "cleanup_video.py"), "--source", str(film), "--output", str(output), "--devignette", "--no-dearchive", "--repair-device", "cpu"],
                [*shared, str(ROOT / "scripts" / "denoise_video.py"), "--source", str(film), "--output", str(folder / "clean.mkv"), "--method", "motion"],
            ):
                with self.subTest(Path(command[2]).name):
                    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=90)
                    self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                    self.assertNotIn("non monoton", done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
