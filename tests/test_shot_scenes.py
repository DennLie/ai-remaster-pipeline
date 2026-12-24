"""The shots of the film are divided like its single scenes: found once, and with the corrections made there."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import scene_settings, scenes_api, server
from ai_remaster_gui.config import SCRIPTS
from tests.test_single_scenes import FFMPEG, SceneCase, make_film

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import generate_references as shots  # noqa: E402


@unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
class ShotScenesTests(SceneCase):
    def setUp(self) -> None:
        super().setUp()
        self.film = make_film(self.folder / "Film.mkv", "-c:v", "ffv1")     # a search finds cuts at 24 and 48
        self.settings["global"]["source"] = str(self.film)
        self.settings["shots"].update(outpainted_video=str(self.film), force="false", dry_run="false", compute="local")
        self.shot_list = self.folder / "shots.csv"

    def run_script(self, *more: str) -> str:
        said = io.StringIO()
        arguments = ["generate_references.py", "--source-video", str(self.film), "--output-manifest", str(self.shot_list), "--reference-root", str(self.folder / "bw"),
                     "--color-reference-root", str(self.folder / "colour"), "--min-shot-seconds", "0.5", *more]
        with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(said):
            self.assertEqual(shots.main(), 0)
        return said.getvalue()

    def spans(self) -> list[tuple[int, int]]:
        return [(int(row["start_frame"]), int(row["end_frame"])) for row in self.rows()]

    def rows(self) -> list[dict[str, str]]:
        return shots.read_manifest(self.shot_list)[2]

    def list_of(self, *starts: int, frames: int = 72) -> str:
        scene_settings.store_found(self.settings, frames, 24.0, list(starts))
        return str(scene_settings.file_for(self.settings))

    def test_the_scenes_with_their_corrections_become_the_shots(self) -> None:
        self.run_script()
        self.assertEqual(self.spans(), [(0, 24), (24, 48), (48, 72)], "what a search finds")
        self.shot_list.unlink()
        said = self.run_script("--cuts-from", self.list_of(0, 10, 48))       # one split at 10, and 24 joined
        self.assertEqual(self.spans(), [(0, 10), (10, 48), (48, 72)])
        self.assertIn('Using the 3 scenes of the page "Single Scenes".', said)
        self.assertTrue(all(Path(row["source_reference"]).is_file() for row in self.rows()))

    def test_scenes_of_another_film_are_not_used(self) -> None:
        said = self.run_script("--cuts-from", self.list_of(0, 10, 48, frames=80))
        self.assertEqual(self.spans(), [(0, 24), (24, 48), (48, 72)])
        self.assertIn("found in 80 pictures, but this film has 72", said)
        self.shot_list.unlink()
        self.assertIn("could not be read", self.run_script("--cuts-from", str(self.folder / "gone.json")))
        self.assertEqual(self.spans(), [(0, 24), (24, 48), (48, 72)])

    def test_a_finished_shot_list_changes_only_when_asked_and_keeps_its_edits(self) -> None:
        self.run_script("--cuts-from", self.list_of(0, 24, 48))
        rows, fields = self.rows(), shots.read_manifest(self.shot_list)[1]
        rows[2]["prompt"] = "a red coat"
        with self.shot_list.open("w", encoding="utf-8", newline="") as file:
            file.write(f"# source_video={self.film}\n")
            writer = csv.DictWriter(file, fields)
            writer.writeheader()
            writer.writerows(rows)
        self.assertIn("Reuse", self.run_script("--cuts-from", self.list_of(0, 10, 24, 48)))
        self.assertEqual(len(self.spans()), 3, "the list is finished")
        self.run_script("--cuts-from", self.list_of(0, 10, 24, 48), "--take-cuts")
        self.assertEqual(self.spans(), [(0, 10), (10, 24), (24, 48), (48, 72)])
        self.assertEqual([row["prompt"] for row in self.rows()], ["", "", "", "a red coat"])
        with self.assertRaises(SystemExit):
            self.run_script("--cuts-from", self.list_of(0, 10, frames=90), "--take-cuts")
        self.assertEqual(len(self.spans()), 4)

    def test_a_long_scene_still_gets_a_second_still_where_its_picture_has_changed(self) -> None:
        options = shots.build_parser().parse_args(["--source-video", str(self.film), "--anchor-min-seconds", "1", "--min-shot-seconds", "0.5", "--anchor-threshold", "0.05"])
        info = shots.probe_video(self.film)
        found = shots.shots_from_cuts(shots.sample_video(self.film, info, options, [0, 48]), info, options, [0, 48])
        self.assertEqual([(shot.start_frame, shot.end_frame) for shot in found], [(0, 24), (24, 48), (48, 72)])
        options.anchor_threshold = 0
        found = shots.shots_from_cuts(shots.sample_video(self.film, info, options, [0, 48]), info, options, [0, 48])
        self.assertEqual([(shot.start_frame, shot.end_frame) for shot in found], [(0, 48), (48, 72)])

    def test_shot_detection_is_told_about_the_scenes_unless_a_search_is_wanted(self) -> None:
        self.assertEqual(scenes_api.cuts_for_shots(self.settings), "")
        path = scenes_api.rel(Path(self.list_of(0, 24)))
        command = self.app.local_command_for("shots")
        self.assertEqual(command[command.index("--cuts-from") + 1], path)
        # What decides whether the shots are up to date knows nothing of it: a finished film stays finished.
        self.assertNotIn("--cuts-from", self.app.local_command_for("shots", run_flags=False))
        for change in ({"shot_threshold": "0.2"}, {"min_shot_seconds": "0.3"}, {"sample_seconds": "0.5"}, {"force": "true"}, {"compute": "runpod"}, {"shot_threshold": "?"}):
            with mock.patch.dict(self.settings["shots"], change):
                self.assertEqual(scenes_api.cuts_for_shots(self.settings), "", change)
        with mock.patch.dict(self.settings["shots"], {"shot_threshold": "0.0750", "min_shot_seconds": ""}):
            self.assertEqual(scenes_api.cuts_for_shots(self.settings), path)

    def test_the_page_knows_where_the_cuts_differ(self) -> None:
        state = lambda: scenes_api.shots_state(self.settings, str(self.shot_list))
        self.assertEqual(state(), {})
        self.list_of(0, 10, 48)
        self.assertEqual(state(), {"scenes": 3, "taken": True, "found": False, "different": 0, "divided": False})
        self.run_script()
        self.assertEqual((state()["found"], state()["different"]), (True, 2), "10 is missing in the shots, 24 was joined in the scenes")
        self.list_of(0, 24, 48)
        self.assertEqual((state()["different"], state()["divided"]), (0, False))
        self.list_of(0, 48)
        self.assertEqual(state()["different"], 1, "one second is no long scene that Shot Detection divides")
        with mock.patch.object(scenes_api, "LONG_SCENE", 1.0):
            self.assertEqual((state()["different"], state()["divided"]), (0, True))
        self.assertEqual(scenes_api.LONG_SCENE, shots.build_parser().parse_args(["--source-video", "f"]).anchor_min_seconds)
        self.list_of(0, 48, frames=100)
        self.assertEqual(state(), {}, "the shots belong to another film")

    def test_the_button_divides_the_shots_like_the_scenes(self) -> None:
        with self.assertRaisesRegex(ValueError, "Find the scenes"):
            scenes_api.ACTIONS["to-shots"](self.app, {})
        path = scenes_api.rel(Path(self.list_of(0, 10, 48)))
        with mock.patch.object(self.app, "start_background_command", return_value=(True, "")) as started:
            scenes_api.ACTIONS["to-shots"](self.app, {})
        label, command = started.call_args.args
        self.assertEqual((label, started.call_args.kwargs), ("Shot Detection", {"stage_key": "shots"}))
        self.assertEqual(command[-3:], ["--cuts-from", path, "--take-cuts"])
        with mock.patch.object(self.app, "queue_running", True, create=True), self.assertRaisesRegex(ValueError, "Try again"):
            scenes_api.ACTIONS["to-shots"](self.app, {})
        self.film.unlink()
        with mock.patch.object(server.PipelineApp, "missing_step", return_value="Run Remove Noise first."), self.assertRaisesRegex(ValueError, "Remove Noise"):
            scenes_api.ACTIONS["to-shots"](self.app, {})
        self.assertEqual(json.loads(Path(scene_settings.file_for(self.settings)).read_text(encoding="utf-8"))["starts"], [0, 10, 48])
