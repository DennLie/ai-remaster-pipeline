"""A step that has to wait names the first step that is still open, the same one as the line at the top of the page."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import server


class StepOrderRefusalTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        film = Path(folder.name) / "film.mkv"
        film.write_bytes(b"film")
        self.app = server.APP
        self.settings = copy.deepcopy(server.default_settings(include_newest_source=False))
        self.settings["global"].update(source=str(film), denoise="true", dust="true", colorize="true", source_frames="as_is")
        self.settings["colour"]["manifest"] = self.settings["references"]["manifest"] = str(Path(folder.name) / "shots.csv")
        self.finished: set[str] = set()
        for name, value in (
            ("settings", self.settings), ("process", None), ("queue_running", False), ("hydrate_stage_inputs", mock.Mock()),
            ("save", mock.Mock()), ("progress", self.progress), ("dust_by_hand", mock.Mock(return_value="")),
        ):
            patcher = mock.patch.object(self.app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def progress(self) -> list[dict[str, object]]:
        return [{"stage": stage.title, "done": int(stage.key in self.finished), "total": 1} for stage in self.app.active_stages()]

    def refusal(self, step: str) -> tuple[str, str]:
        ok, message = self.app.run_stage(step)
        self.assertFalse(ok)
        return str(message), getattr(message, "step", "")

    def test_the_first_open_step_is_named_not_the_last_one_before(self) -> None:
        for step in ("shots", "references", "colour", "recomp"):
            self.assertEqual(self.refusal(step), ("Run Remove Noise first.", "denoise"), step)

    def test_the_line_moves_on_with_the_work(self) -> None:
        self.finished = {"denoise"}
        self.assertEqual(self.refusal("shots"), ("Run Dust & Scratches first.", "dust"))
        self.settings["global"].update(denoise="false", dust="false")
        self.finished = set()
        self.assertEqual(self.refusal("colour"), ("Run Shot Detection first.", "shots"))
        self.finished = {"shots", "references"}
        self.assertEqual(self.refusal("recomp"), ("Run Colorization first.", "colour"))
        # The path to the coloured film is already known, the film is not there yet.
        self.settings["recomp"].update(source=self.settings["global"]["source"], colorized_video="intermediate/not_there_yet.mkv")
        self.assertEqual(self.refusal("recomp"), ("Run Colorization first.", "colour"))

    def test_another_reason_stays_as_it_is(self) -> None:
        self.settings["global"].update(denoise="false", dust="false")
        self.finished = {stage.key for stage in self.app.active_stages()}
        self.assertEqual(self.refusal("recomp"), ("Missing settings: source, colorized_video", ""))

    def test_a_dust_repair_by_hand_is_offered_on_its_page(self) -> None:
        self.settings["global"]["denoise"] = "false"
        self.app.dust_by_hand.return_value = "painted"
        with mock.patch.object(self.app, "validate_dust_adoption", side_effect=ValueError("Adopt the repair")):
            _, message = self.app.run_stage("shots")
            self.assertEqual((message, message.step, message.by_hand), ("Adopt the repair", "dust", True))
            _, message = self.app.run_stage("dust")
            self.assertTrue(message.by_hand)


if __name__ == "__main__":
    unittest.main()
