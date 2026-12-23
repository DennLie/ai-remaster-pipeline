"""Film material and project files as they come: mono sound, long films, parallel edits."""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import common  # noqa: E402

from ai_remaster_gui import manifests, media, references, runtime_settings  # noqa: E402

FFMPEG = common.find_ffmpeg(None)


class Workspace(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="arp-io-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def make(self, name: str, *arguments: str) -> Path:
        path = self.dir / name
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", *arguments, str(path)], check=True)
        return path


class SourceTests(Workspace):
    def test_a_section_of_a_film_with_mono_sound_can_be_prepared(self) -> None:
        for channels in (1, 2):
            source = self.make(
                f"sound{channels}.mkv", "-f", "lavfi", "-i", "testsrc=s=64x48:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1",
                "-ac", str(channels), "-c:v", "ffv1", "-c:a", "flac",
            )
            settings = {"cloud": {"intermediate_format": "high"}, "global": {}}
            output = self.dir / f"section{channels}.mkv"
            media.trim_source_section(settings, source, output, FFMPEG, 0.0, 0.5, None)
            self.assertEqual(media.source_audio_channels(FFMPEG, output), channels)

    def frames(self, source: Path, start: int, end: int) -> list[int]:
        """Each frame of the test films carries its number as brightness."""
        source_input, trim = common.frame_range_input(FFMPEG, source, start, end)
        raw = subprocess.run(
            [FFMPEG, "-loglevel", "error", *source_input, "-vf", f"{trim},setpts=PTS-STARTPTS,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
            capture_output=True, check=True,
        ).stdout
        self.jumped = "-ss" in source_input
        return [int(round(frame.mean())) for frame in np.frombuffer(raw, dtype=np.uint8).reshape(-1, 48, 64)]

    def test_a_shot_deep_in_a_film_is_read_exactly_without_decoding_everything_before_it(self) -> None:
        numbered = ("-f", "lavfi", "-i", "color=black:s=64x48:r=24000/1001:d=10,format=gray,geq=lum=N")
        even = self.make("even.mkv", *numbered, "-f", "lavfi", "-i", "sine=d=10", "-c:v", "ffv1", "-pix_fmt", "gray")
        for start, end in ((0, 5), (120, 131), (200, 239)):
            self.assertEqual(self.frames(even, start, end), list(range(start, end)))
        self.assertTrue(self.jumped)
        uneven = self.make("uneven.mkv", *numbered, "-vf", "select=not(eq(mod(n\\,7)\\,3))", "-fps_mode", "vfr", "-c:v", "ffv1", "-pix_fmt", "gray")
        kept = [number for number in range(239) if number % 7 != 3]
        self.assertEqual(self.frames(uneven, 150, 170), kept[150:170])
        self.assertFalse(self.jumped)

    def test_a_large_file_is_hashed_once_until_it_changes(self) -> None:
        path = self.dir / "film.bin"
        path.write_bytes(b"a" * 4096)
        with mock.patch.object(common, "_LARGE_FILE", 1024), mock.patch.object(common.hashlib, "sha256", wraps=common.hashlib.sha256) as digest:
            first = common.file_fingerprint(path)
            self.assertEqual(common.file_fingerprint(path), first)
            self.assertEqual(digest.call_count, 1)
            path.write_bytes(b"b" * 4097)
            self.assertNotEqual(common.file_fingerprint(path)["sha256"], first["sha256"])


class FileTests(Workspace):
    def shot_list(self, count: int) -> Path:
        path = self.dir / "shots.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, ["start_frame", "end_frame", "prompt"])
            writer.writeheader()
            writer.writerows({"start_frame": n * 10, "end_frame": n * 10 + 10, "prompt": ""} for n in range(count))
        return path

    def test_parallel_edits_all_survive(self) -> None:
        path = self.shot_list(24)
        failures: list[Exception] = []

        def edit(number: int) -> None:
            try:
                manifests.update_manifest_row(path, number, {"prompt": f"text {number}"})
            except Exception as exc:  # noqa: BLE001 - reported by the assertion below
                failures.append(exc)

        threads = [threading.Thread(target=edit, args=(number,)) for number in range(24)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(failures, [])
        self.assertEqual([row["prompt"] for row in manifests.read_manifest(path)], [f"text {number}" for number in range(24)])
        self.assertEqual([item.name for item in self.dir.iterdir()], ["shots.csv"])

    def test_a_damaged_settings_file_is_kept(self) -> None:
        path = self.dir / "settings.json"
        path.write_text('{"global": {"source": "film.mk', encoding="utf-8")
        with mock.patch.object(runtime_settings, "SETTINGS_FILE", path), mock.patch.dict(sys.modules, {"ai_remaster_gui.app": mock.Mock(SETTINGS_FILE=path)}):
            runtime_settings.load_settings()
        self.assertEqual((self.dir / "settings.json.damaged").read_text(encoding="utf-8"), '{"global": {"source": "film.mk')

    def test_recent_references_are_the_nearest_ones(self) -> None:
        rows = []
        for number in range(30):
            still = self.dir / f"{number}.png"
            cv2.imwrite(str(still), np.zeros((2, 2), np.uint8))
            rows.append({"color_reference": str(still)})
        names = [Path(path).stem for path in references.recent_color_references(rows, 3)]
        self.assertEqual(names, ["2", "1", "0", "4", "5", "6", "7", "8"])


if __name__ == "__main__":
    unittest.main()
