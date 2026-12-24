"""A run that ends with an error is kept for every page; what a page asked for and did not get is not."""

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

SHOTS, COLOUR = (next(stage for stage in server.STAGES if stage.key == key) for key in ("shots", "colour"))


class RunFailureTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.app = server.APP
        settings = copy.deepcopy(server.default_settings(include_newest_source=False))
        for target, name, value in (
            (film_list, "FILE", self.folder / "films.json"), (self.app, "settings", settings), (self.app, "process", None),
            (self.app, "failed_run", {}), (self.app, "project_path", None), (self.app, "hydrate_stage_inputs", mock.Mock()),
            (self.app, "save", mock.Mock()), (self.app, "remember_project_path", mock.Mock()),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_code(self, code: str) -> str:
        return self.app.run_and_wait("Colorization", "-c", code)

    def test_a_failed_step_is_told_with_its_reason_and_its_own_log(self) -> None:
        self.app.log.append("> an earlier command\nfrom before")
        self.run_code("print('working'); raise RuntimeError('No room on the graphics card')")
        failure = self.app.state()["failed_run"]
        self.assertEqual((failure["stage"], failure["reason"]), ("Colorization", "No room on the graphics card"))
        self.assertIn("working", failure["log"])
        self.assertNotIn("from before", failure["log"])
        self.assertEqual(self.app.state()["failed_run"]["id"], failure["id"], "the same failure is never told as a new one")
        self.run_code("pass")
        self.assertEqual(self.app.state()["failed_run"], {}, "a run that succeeds takes it back")

    def test_a_crash_and_a_bare_command_give_no_reason(self) -> None:
        for code in (
            "print('Frame 5'); import sys, os; sys.stdout.flush(); os.kill(os.getpid(), 9)",
            "import subprocess, sys; subprocess.run([sys.executable, '-c', 'raise SystemExit(3)'], check=True)",
        ):
            if sys.platform == "win32" and "kill" in code:
                continue
            self.run_code(code)
            self.assertEqual((self.app.failed_run["stage"], self.app.failed_run["reason"]), ("Colorization", ""))

    def test_stopping_is_not_an_error(self) -> None:
        self.app.start_background_command("Colorization", [sys.executable, "-c", "import time; time.sleep(30)"])
        self.app.stop()
        self.app.wait_until_idle()
        self.assertTrue(self.app.process.returncode)
        self.assertEqual(self.app.failed_run, {})

    def test_a_full_disk_is_one(self) -> None:
        usage = shutil.disk_usage(self.folder)._replace(free=int(0.5e9))
        with mock.patch.object(disk_space.shutil, "disk_usage", return_value=usage):
            self.run_code("import time; time.sleep(30)")
        deadline = time.monotonic() + 5
        while not self.app.failed_run and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.app.failed_run["stage"], "Colorization")
        self.assertRegex(self.app.failed_run["reason"], "^The disk is almost full")

    def test_a_step_that_cannot_begin_in_a_queue_is_told_too(self) -> None:
        for refusal, reason in (((False, "Missing settings: manifest"), "Missing settings: manifest"), (OSError("no access"), "no access")):
            self.app.failed_run = {}
            with (
                mock.patch.object(self.app, "active_stages", return_value=(SHOTS, COLOUR)),
                mock.patch.object(self.app, "stage_is_current", side_effect=lambda key: key == "shots"),
                mock.patch.object(self.app, "make_waiting_masks", return_value=""),
                mock.patch.object(self.app, "run_stage", side_effect=[refusal]),
            ):
                self.assertEqual(self.app._run_all_worker(), reason)
            self.assertEqual({key: self.app.failed_run[key] for key in ("stage", "reason", "log")}, {"stage": "Colorization", "reason": reason, "log": ""})

    def test_among_several_films_the_failed_one_is_named_until_the_end(self) -> None:
        for name in ("one.mkv", "two.mkv"):
            (self.folder / name).write_bytes(b"film")
        self.app.select_source_paths([str(self.folder / "one.mkv"), str(self.folder / "two.mkv")])
        rows = film_list.state(self.app, 0)["rows"]

        def stages() -> str:
            return self.run_code("raise SystemExit('No room')" if "one" in self.app.settings["global"]["source"] else "pass")

        with mock.patch.object(self.app, "_run_all_worker", stages):
            film_list.ACTIONS["run"](self.app, {"goal": "finish", "ids": [row["id"] for row in rows]})
            deadline = time.monotonic() + 20
            while self.app.queue_running and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual((self.app.failed_run["film"], self.app.failed_run["reason"]), ("one.mkv", "No room"))


if __name__ == "__main__":
    unittest.main()
