"""Shots that the colour check marked get another still where they went wrong, and are coloured again."""

from __future__ import annotations

import copy
import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from ai_remaster_gui import references, server
from ai_remaster_gui.manifests import read_manifest

SHOT = 24


class MarkedShotTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.app = server.APP
        self.manifest = self.folder / "shots.csv"
        settings = copy.deepcopy(server.default_settings(include_newest_source=False))
        settings["colour"]["manifest"] = str(self.manifest)
        for name, value in (("settings", settings), ("process", None)):
            patcher = mock.patch.object(self.app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def film(self, *verdicts: tuple[str, str, str]) -> None:
        """A film whose picture gets brighter with every frame, and a verdict (status, codes, frame) per shot."""
        video = self.folder / "film.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 24, (64, 48))
        for frame in range(SHOT * len(verdicts)):
            writer.write(np.full((48, 64, 3), 20 + 2 * frame % 230, dtype=np.uint8))
        writer.release()
        with self.manifest.open("w", encoding="utf-8", newline="") as handle:
            handle.write(f"# source_video={video}\n")
            table = csv.writer(handle)
            table.writerow([
                "enabled", "start_frame", "end_frame", "selected_frame", "source_reference", "color_reference",
                "qc_status", "qc_failure_codes", "qc_frame",
            ])
            for shot, verdict in enumerate(verdicts):
                still = self.folder / f"cut_{shot:04d}.png"
                table.writerow(["true", shot * SHOT, (shot + 1) * SHOT, shot * SHOT + 4, still, "", *verdict])

    def test_only_shots_that_another_still_can_help_get_one(self) -> None:
        self.film(
            ("pass", "", ""),
            ("fail", "OTHER_COLOUR;GREY", str(SHOT + 20)),
            ("warn", "NOT_IN_STILL", str(2 * SHOT + 7)),  # a still three frames before shows this place
            ("fail", "OBJECT_COLOUR", str(3 * SHOT + 20)),
            ("fail", "NO_STILL", str(4 * SHOT)),
        )
        self.assertEqual(references.frames_for_more_stills(str(self.manifest)), [(1, SHOT + 20, 24.0)])

    def test_the_still_shows_the_named_frame_and_only_two_stages_run(self) -> None:
        self.film(("pass", "", ""), ("fail", "OTHER_COLOUR", str(SHOT + 20)))
        with mock.patch.object(self.app, "_run_queued_stage", return_value="") as run:
            self.assertEqual(self.app.fix_marked_shots()[0], True)
            deadline = time.monotonic() + 20
            while self.app.queue_running and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertFalse(self.app.queue_running)
        self.assertEqual([call.args[0].key for call in run.call_args_list], ["references", "colour"])
        rows = read_manifest(self.manifest)
        self.assertEqual(json.loads(rows[0].get("additional_references") or "[]"), [])
        [added] = json.loads(rows[1]["additional_references"])
        self.assertEqual(added["selected_frame"], str(SHOT + 20))
        picture = cv2.imread(str(references.resolve(added["source_reference"])))
        self.assertAlmostEqual(float(picture.mean()), 20 + 2 * (SHOT + 20), delta=2)

    def test_it_says_why_nothing_can_be_done(self) -> None:
        self.film(("pass", "", ""))
        self.assertEqual(self.app.fix_marked_shots(), (False, "The colour check has marked no shot."))
        self.film(("warn", "OTHER_COLOUR", "6"))
        ok, reason = self.app.fix_marked_shots()
        self.assertFalse(ok)
        self.assertIn("already has a coloured still at that place", reason)
        self.manifest.unlink()
        self.assertEqual(self.app.fix_marked_shots(), (False, "Find the shots of the film first."))


if __name__ == "__main__":
    unittest.main()
