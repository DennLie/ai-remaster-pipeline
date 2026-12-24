"""The before and after of a finished step, and what "Delete temporary files" leaves alone."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ai_remaster_gui import cache, frame_inspector


class StepResultTests(unittest.TestCase):
    def test_every_step_shows_its_own_input_and_result(self) -> None:
        with tempfile.TemporaryDirectory(dir=frame_inspector.ROOT) as folder:
            files = {name: Path(folder) / f"{name}.mkv" for name in ("denoise", "deflicker", "enhancement")}
            for path in files.values():
                path.write_bytes(b"film")
            # Each step works on what the one before it made, not on the original.
            inputs = {"denoise": str(files["enhancement"]), "deflicker": str(files["denoise"]), "enhancement": str(files["deflicker"])}
            app = SimpleNamespace(
                processing_input=inputs.get, denoise_output=lambda: str(files["denoise"]),
                deflicker_output=lambda: str(files["deflicker"]), enhancement_output=lambda: str(files["enhancement"]),
            )
            meta = {"width": 640, "height": 480, "fps": 24.0, "fps_fraction": "24", "frames": 90}
            with mock.patch.object(frame_inspector, "_metadata", return_value=meta), \
                 mock.patch.object(frame_inspector, "_decode", side_effect=lambda path, frame: f"{path.stem}-{frame}.png"):
                shown = {stage: frame_inspector.inspection(app, stage, 40) for stage in inputs}
            self.assertEqual((shown["deflicker"]["before"], shown["deflicker"]["after"]), ("denoise-40.png", "deflicker-40.png"))
            self.assertEqual((shown["enhancement"]["before"], shown["denoise"]["after"]), ("deflicker-40.png", "denoise-40.png"))
            self.assertTrue(shown["deflicker"]["after_video"].endswith("deflicker.mkv"))

            files["deflicker"].unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Run Light Deflicker first"):
                frame_inspector.inspection(app, "deflicker", 0)

    def test_deleting_the_temporary_files_leaves_the_finished_films(self) -> None:
        with tempfile.TemporaryDirectory(dir=cache.ROOT) as folder:
            film, preview = Path(folder) / "finished" / "film.mp4", Path(folder) / "previews" / "one.jpg"
            for path in (film, preview):
                path.parent.mkdir()
                path.write_bytes(b"data")
            groups = ({"key": "global", "title": "Overview", "description": "", "folders": (preview.parent,)},
                      {"key": "output", "title": "Finished films", "description": "", "folders": (film.parent,)})
            with mock.patch.object(cache, "cache_categories", return_value=groups), \
                 mock.patch.object(cache, "state", SimpleNamespace(APP=SimpleNamespace(log=[]))):
                self.assertEqual(cache.delete_cache_category("all")["deleted"], 1)
                self.assertEqual((film.is_file(), preview.exists()), (True, False))
                self.assertEqual(cache.delete_cache_category("output")["deleted"], 1)
            self.assertFalse(film.exists())


if __name__ == "__main__":
    unittest.main()
