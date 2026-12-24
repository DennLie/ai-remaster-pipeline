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

from common import find_ffmpeg  # noqa: E402
from intermediate_video import codec_args  # noqa: E402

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
        with tempfile.TemporaryDirectory() as folder_text:
            given, stored = Path(folder_text) / "given.mkv", Path(folder_text) / "stored.mkv"
            grey = ["-f", "rawvideo", "-pix_fmt", "gray10le"]
            subprocess.run([
                FFMPEG, "-v", "error", *grey, "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-",
                "-vf", "scale=out_range=tv,format=yuv420p10le", "-c:v", "ffv1", str(given),
            ], input=fading_pan().tobytes(), check=True)
            subprocess.run([FFMPEG, "-v", "error", "-i", str(given), *codec_args("high"), str(stored)], check=True)

            def pictures(path: Path) -> np.ndarray:
                raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", "extractplanes=y", *grey, "-"], capture_output=True, check=True).stdout
                return np.frombuffer(raw, "<u2").reshape(FRAMES, HEIGHT, WIDTH).astype(float) / 4

            off = pictures(stored) - pictures(given)
        places = np.abs(off[:, :176].reshape(FRAMES, 11, 16, 20, 16).mean((2, 4)))
        self.assertGreater(10 * np.log10(255**2 / np.mean(off**2)), 41)
        self.assertLess(np.quantile(places, 0.99), 1, "smooth areas are off, which shows as blocks and unrest")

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
