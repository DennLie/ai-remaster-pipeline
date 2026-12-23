"""A user called Jörg and a film called "Das Mädchen" must not stop ARP on Windows."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ai_remaster_gui import opencv_paths

ROOT = Path(__file__).resolve().parent.parent
PICTURE = np.random.default_rng(1).integers(0, 256, (24, 32, 3), np.uint8)


class OpenCvPathTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "Jörg Müller"
        self.folder.mkdir()

    def test_pictures_survive_any_folder_name(self) -> None:
        path = self.folder / "Das Mädchen_歌.png"
        self.assertTrue(opencv_paths.imwrite(str(path), PICTURE))
        self.assertEqual([item.name for item in self.folder.iterdir()], [path.name])
        self.assertTrue(np.array_equal(opencv_paths.imread(str(path)), PICTURE))
        self.assertEqual(opencv_paths.imread(path, cv2.IMREAD_GRAYSCALE).shape, (24, 32))

    def test_failures_are_reported_as_opencv_does(self) -> None:
        self.assertIsNone(opencv_paths.imread(str(self.folder / "missing.png")))
        (self.folder / "empty.png").touch()
        self.assertIsNone(opencv_paths.imread(str(self.folder / "empty.png")))
        self.assertFalse(opencv_paths.imwrite(str(self.folder / "missing" / "a.png"), PICTURE))
        with self.assertRaises(cv2.error):
            opencv_paths.imwrite(str(self.folder / "a.unknown"), PICTURE)

    def test_settings_for_the_file_are_used(self) -> None:
        sizes = []
        for quality in (10, 95):
            path = self.folder / f"{quality}.jpg"
            opencv_paths.imwrite(str(path), PICTURE, [cv2.IMWRITE_JPEG_QUALITY, quality])
            sizes.append(path.stat().st_size)
        self.assertLess(*sizes)

    def test_every_program_that_uses_the_shared_module_can_open_such_paths(self) -> None:
        path = self.folder / "Größe.png"
        opencv_paths.imwrite(path, PICTURE)
        program = "import sys; sys.path.insert(0, 'scripts'); import common, cv2; sys.exit(cv2.imread(sys.argv[1]) is None)"
        self.assertEqual(subprocess.run([sys.executable, "-c", program, str(path)], cwd=ROOT, check=False).returncode, 0)


if __name__ == "__main__":
    unittest.main()
