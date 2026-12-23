"""Preview clips begin and end on the pictures that were asked for."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import media

FFMPEG = shutil.which("ffmpeg")


@unittest.skipUnless(FFMPEG and shutil.which("ffprobe"), "needs FFmpeg")
class MediaClipTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for patcher in (
            mock.patch.object(media, "MEDIA_CLIP_DIR", self.folder / "clips"),
            mock.patch.object(media, "local_tool", side_effect=shutil.which),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def film(self, name: str, delay: str = "0") -> Path:
        """40 grey pictures, each 5 steps brighter than the one before, and sound."""
        path = self.folder / name
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-itsoffset", delay, "-f", "lavfi", "-i", "color=black:s=64x48:r=24:d=1.6666,geq=lum='20+5*N':cb=128:cr=128",
             "-f", "lavfi", "-i", "sine=440:duration=1.7", "-c:v", "libx264", "-crf", "8", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
            check=True,
        )
        return path

    def pictures(self, clip: Path) -> list[int]:
        raw = subprocess.run(
            [FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], check=True, capture_output=True,
        ).stdout
        size = 64 * 48 * 3 // 2
        return [round((raw[at + 24 * 64 + 32] - 20) / 5) for at in range(0, len(raw), size)]

    def test_a_clip_holds_exactly_its_pictures(self) -> None:
        # Matroska rounds times to milliseconds, and the picture may begin later than the sound.
        for name, delay in (("exact.mp4", "0"), ("rounded.mkv", "0"), ("late.mkv", "0.0417"), ("later.mp4", "0.25")):
            film = self.film(name, delay)
            for first, last in ((0, 5), (1, 4), (7, 20), (23, 40)):
                with self.subTest(film=name, first=first):
                    self.assertEqual(self.pictures(media.media_clip_path(film, first / 24, last / 24)), list(range(first, last)))


if __name__ == "__main__":
    unittest.main()
