"""The folder of the finished film opens in the file manager, and no other folder does."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ai_remaster_gui import file_dialogs, http_handler, media


class FilmFolderTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.film = self.root / "output" / "finished" / "Hochzeit & Fest; 1931.mp4"
        self.film.parent.mkdir(parents=True)
        self.film.write_bytes(b"film")
        self.opener = MagicMock()
        self.opener.wait.return_value = 0
        for change in (patch.object(file_dialogs, "ROOT", self.root), patch.object(file_dialogs.subprocess, "Popen", return_value=self.opener)):
            change.start()
            self.addCleanup(change.stop)

    def open_on(self, name: str, platform: str) -> MagicMock:
        # pathlib asks os.name as well, so the check of the folder is left to its own test.
        with patch.object(file_dialogs.os, "name", name), patch.object(file_dialogs.sys, "platform", platform), \
                patch.object(file_dialogs.os, "startfile", create=True) as startfile, patch.object(file_dialogs, "is_within", return_value=True):
            file_dialogs.open_folder_of(self.film)
        return startfile

    def test_every_system_opens_the_folder_without_a_shell(self) -> None:
        self.open_on("posix", "linux")
        self.assertEqual(subprocess.Popen.call_args.args[0], ["xdg-open", str(self.film.parent)])
        self.open_on("posix", "darwin")
        self.assertEqual(subprocess.Popen.call_args.args[0], ["open", "-R", str(self.film)])
        self.assertNotIn("shell", subprocess.Popen.call_args.kwargs)
        subprocess.Popen.reset_mock()
        self.open_on("nt", "win32").assert_called_once_with(self.film.parent)
        subprocess.Popen.assert_not_called()

    def test_only_a_film_in_the_output_folder_is_shown(self) -> None:
        outside = self.root / "intermediate" / "film.mkv"
        outside.parent.mkdir()
        outside.write_bytes(b"film")
        link = self.root / "output" / "link.mkv"
        link.symlink_to(outside)
        for film in (outside, link, self.root / "output" / ".." / "intermediate" / "film.mkv", self.film.with_name("missing.mp4"), self.film.parent, self.root):
            with self.assertRaises(ValueError, msg=film):
                file_dialogs.open_folder_of(film)
        subprocess.Popen.assert_not_called()

    def test_a_computer_without_a_file_manager_says_where_the_film_is(self) -> None:
        for problem in ({"side_effect": FileNotFoundError()}, {"return_value": MagicMock(wait=MagicMock(return_value=3))}):
            with patch.object(file_dialogs.subprocess, "Popen", **problem), self.assertRaisesRegex(RuntimeError, "The film is in .*finished"):
                self.open_on("posix", "linux")

    def test_a_file_manager_that_stays_open_is_no_problem(self) -> None:
        self.opener.wait.side_effect = subprocess.TimeoutExpired("xdg-open", 5)
        self.open_on("posix", "linux")

    def test_a_computer_without_a_save_window_says_where_the_file_is(self) -> None:
        with patch.object(file_dialogs.os, "name", "posix"), patch.object(file_dialogs.sys, "platform", "linux"), \
                patch.object(file_dialogs.shutil, "which", return_value=None), patch.object(file_dialogs, "last_browse_dir", return_value=None), \
                self.assertRaises(file_dialogs.NoDialog) as refused:
            media.export_media_file(str(self.film))
        self.assertIn(str(self.film), str(refused.exception))
        self.assertNotIn("into the field", str(refused.exception))

    def test_the_page_cannot_name_a_folder(self) -> None:
        handler = http_handler.Handler.__new__(http_handler.Handler)
        handler.path, handler.headers = "/api/open-film-folder", {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
        handler.read_json = lambda: {"path": "/etc/passwd"}
        answers: list[dict] = []
        handler.send_json = answers.append
        app = MagicMock(log=[])
        with patch.object(http_handler.state, "APP", app), patch.object(http_handler, "open_folder_of") as opened:
            app.existing_outputs.return_value = [str(self.film)]
            handler.do_POST()
        opened.assert_called_once_with(self.film)
        self.assertEqual(answers, [{"ok": True}])
        with patch.object(http_handler.state, "APP", app):
            app.existing_outputs.return_value = []
            handler.do_POST()
        self.assertEqual(answers[1], {"ok": False, "error": "There is no finished film in the output folder yet."})
        subprocess.Popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
