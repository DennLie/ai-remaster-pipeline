"""Films and scenes: every film keeps its own settings, and several run one after the other."""

from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import disk_space, film_list, server


class FilmListTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.app = server.APP
        settings = copy.deepcopy(server.default_settings(include_newest_source=False))
        for target, name, value in (
            (film_list, "FILE", self.folder / "films.json"), (self.app, "settings", settings),
            (self.app, "project_path", None), (self.app, "process", None),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("hydrate_stage_inputs", "save", "remember_project_path"):
            patcher = mock.patch.object(self.app, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def film(self, name: str) -> Path:
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"film")
        return path

    def rows(self) -> list[dict]:
        return film_list.state(self.app, 0)["rows"]

    def open(self, name: str) -> None:
        film_list.open_film(self.app, next(row for row in self.rows() if row["name"] == name))

    def run_films(self, goal: str, **data: object) -> None:
        film_list.ACTIONS["run"](self.app, {"goal": goal, **data})
        deadline = time.monotonic() + 10
        while self.app.queue_running and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.app.queue_running)

    def test_every_film_keeps_its_own_settings(self) -> None:
        self.app.select_source_paths([str(self.film("one.mkv")), str(self.film("two.mkv"))])
        self.assertEqual([(row["name"], row["current"]) for row in self.rows()], [("one.mkv", True), ("two.mkv", False)])
        self.app.settings["recomp"]["saturation"] = "50"
        self.app.settings["global"].update(section_start="3", section_end="7")
        self.open("two.mkv")
        self.assertEqual(self.app.settings["global"]["section_start"], "0")
        self.app.settings["recomp"]["saturation"] = "90"
        self.app.settings["global"]["company_revenue_under_10m_usd"] = "true"
        self.open("one.mkv")
        self.assertEqual(self.app.settings["recomp"]["saturation"], "50")
        self.assertEqual((self.rows()[0]["start"], self.rows()[0]["end"]), (3.0, 7.0))
        self.assertEqual(self.app.settings["global"]["company_revenue_under_10m_usd"], "true", "shared by all films")
        self.app.select_source_paths([str(self.folder / "two.mkv")])
        self.assertEqual(self.app.settings["recomp"]["saturation"], "90", "choosing a listed film again brings it back")
        self.assertEqual(len(self.rows()), 2)

    def test_two_parts_of_one_film_stand_side_by_side(self) -> None:
        self.app.select_source_paths([str(self.film("one.mkv"))])
        self.app.settings["global"].update(section_start="1", section_end="2")
        film_list.ACTIONS["add-part"](self.app, {})
        self.app.settings["global"].update(section_start="5", section_end="6")
        first, second = self.rows()
        self.assertEqual([(row["start"], row["current"]) for row in (first, second)], [(1.0, False), (5.0, True)])
        film_list.open_film(self.app, first)
        self.assertEqual(self.app.settings["global"]["section_start"], "1")
        self.assertEqual([row["start"] for row in self.rows()], [1.0, 5.0])

    def test_two_films_of_one_name_are_refused(self) -> None:
        self.app.select_source_paths([str(self.film("a/scene.mkv"))])
        with self.assertRaisesRegex(ValueError, "stores results under that name"):
            self.app.select_source_paths([str(self.film("b/scene.mp4"))])
        self.assertEqual(Path(self.app.settings["global"]["source"]), self.folder / "a/scene.mkv")
        (self.folder / "a/scene.mkv").unlink()
        self.app.select_source_paths([str(self.folder / "b/scene.mp4")])
        self.assertEqual([row["missing"] for row in self.rows()], [True, False])

    def test_the_film_does_not_change_under_a_running_step(self) -> None:
        self.app.select_source_paths([str(self.film("one.mkv")), str(self.film("two.mkv"))])
        with mock.patch.object(self.app, "process", mock.Mock(poll=lambda: None)):
            with self.assertRaisesRegex(ValueError, "running step"):
                self.open("two.mkv")
            with self.assertRaisesRegex(ValueError, "running step"):
                self.app.update_settings("global", {"source": str(self.folder / "two.mkv")})

    def test_removing_a_line_deletes_no_file(self) -> None:
        self.app.select_source_paths([str(self.film("one.mkv")), str(self.film("two.mkv"))])
        first, second = self.rows()
        with self.assertRaisesRegex(ValueError, "Open another film first"):
            film_list.ACTIONS["remove"](self.app, first)
        film_list.ACTIONS["remove"](self.app, second)
        self.assertEqual([row["name"] for row in self.rows()], ["one.mkv"])
        self.assertTrue((self.folder / "two.mkv").exists())

    def test_one_failing_film_does_not_hold_up_the_others(self) -> None:
        self.app.select_source_paths([str(self.film(f"{name}.mkv")) for name in ("one", "two", "three")])
        done = []

        def stages(until: str = "") -> str:
            name = Path(self.app.settings["global"]["source"]).stem
            done.append(name)
            return "References failed" if name == "two" else ""

        with mock.patch.object(self.app, "_run_all_worker", stages):
            self.run_films("finish", ids=[row["id"] for row in self.rows()])
        self.assertEqual(done, ["one", "two", "three"])
        self.assertEqual([row["note"] for row in self.rows()], ["", "References failed", ""])

    def test_stop_also_ends_the_queue(self) -> None:
        self.app.select_source_paths([str(self.film("one.mkv")), str(self.film("two.mkv"))])
        done = []

        def stages(until: str = "") -> str:
            done.append(until)
            self.app.stop()
            return "Stopped."

        with mock.patch.object(self.app, "_run_all_worker", stages):
            self.run_films("prepare", ids=[row["id"] for row in self.rows()])
        self.assertEqual(done, ["references"])

    def test_preparing_ends_with_the_search_for_objects(self) -> None:
        self.app.select_source_paths([str(self.film("one.mkv"))])
        self.app.settings["global"]["colorize"] = "true"
        with (
            mock.patch.object(self.app, "_run_all_worker", return_value="") as stages,
            mock.patch.object(self.app, "run_and_wait", return_value="") as search,
        ):
            self.run_films("prepare")
        stages.assert_called_once_with(until="references")
        self.assertEqual(search.call_args.args[2], "find")

    def test_chosen_colours_get_their_masks_before_the_film_is_colourised(self) -> None:
        colour = next(stage for stage in server.STAGES if stage.key == "colour")
        self.app.settings["colour"]["method"] = "osi_masked_lab"
        with (
            mock.patch.object(server, "color_bible_waiting", return_value={"searched": True, "open": 0, "masks": 2}),
            mock.patch.object(self.app, "active_stages", return_value=(colour,)),
            mock.patch.object(self.app, "stage_is_current", return_value=True),
            mock.patch.object(self.app, "run_and_wait", return_value="") as masks,
        ):
            with mock.patch.object(server, "installed_tracker", return_value=None):
                self.assertIn("SAM 2.1 is not installed", self.app._run_all_worker())
            with mock.patch.object(server, "installed_tracker", return_value=object()):
                self.app.queue_stop = ""
                self.assertEqual(self.app._run_all_worker(), "")
        masks.assert_called_once()

    def test_a_mishap_after_a_step_does_not_leave_it_running(self) -> None:
        with mock.patch.object(self.app, "_record_stage_compliance", side_effect=OSError("disk gone")):
            self.assertEqual(self.app.run_and_wait("Something", "-c", "pass"), "")
        self.assertEqual((self.app.running_stage, self.app.running_stage_key), ("", ""))
        self.assertIn("disk gone", "\n".join(list(self.app.log)[-3:]))

    def test_a_full_disk_stops_the_queue_and_says_so(self) -> None:
        first, second = (stage for stage in server.STAGES if stage.key in {"references", "colour"})
        usage = shutil.disk_usage(self.folder)._replace(free=int(0.5e9))
        with mock.patch.object(disk_space.shutil, "disk_usage", return_value=usage):
            self.assertIn("0.5 GB are left", self.app.run_stage("shots")[1])
        with (
            mock.patch.object(self.app, "active_stages", return_value=(first, second)),
            mock.patch.object(self.app, "stage_is_current", return_value=False),
            mock.patch.object(self.app, "run_stage", side_effect=lambda key: self.app.start_background_command(
                key, [sys.executable, "-c", "import time; time.sleep(30)"])) as run,
            mock.patch.object(self.app, "queue_running", True),
            mock.patch.object(disk_space.shutil, "disk_usage", return_value=usage),
        ):
            reason = self.app._run_all_worker()
        self.assertRegex(reason, "^Stopped. The disk is almost full: 0.5 GB")
        run.assert_called_once_with("references")
        self.app.queue_stop = ""


if __name__ == "__main__":
    unittest.main()
