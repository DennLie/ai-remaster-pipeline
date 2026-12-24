"""One choice on the Output page decides the format of the finished film, whichever step finishes it."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import cache, film_list, film_output, media
from ai_remaster_gui import server as app
from ai_remaster_gui.commercial_policy import stage_issue
from ai_remaster_gui.runtime_settings import default_settings, normalize_settings
from scripts import create_audio_track, film_file, film_subtitles, final_composite, runpod_stage, upscale_video

FFMPEG = media.local_tool("ffmpeg")
TRACKS = [{"codec": "subrip", "language": "ger", "title": "", "flags": []}, {"codec": "hdmv_pgs_subtitle", "language": "fre", "title": "", "flags": []}]
ORDER = "denoise,deflicker,enhancement,cleanup,stabilize,dust,detail,outpaint,shots,references,colour,recomp,audio,upscale"
ORDERS = ({}, {"pipeline_order": ORDER})      # the fixed order, and one the user chose


class FinishedFilmTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.film = self.folder / "film.mkv"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=4", "-c:v", "libx264", str(self.film)], check=True)
        self.tracks = mock.patch.object(film_output, "source_tracks", return_value=[]).start()
        for patcher in (
            mock.patch.object(app, "SETTINGS_FILE", self.folder / "settings.json"), mock.patch.object(film_list, "FILE", self.folder / "films.json"),
            mock.patch.object(film_output, "ROOT", self.folder),
        ):
            patcher.start()
        self.addCleanup(mock.patch.stopall)
        self.app = app.PipelineApp()

    def choose(self, film: str = "", **stages: str) -> list[str]:
        """A film with these stages switched on. The answer is what will run."""
        self.app.settings = default_settings()
        self.app.settings["global"].update({**dict.fromkeys(("colorize", "expand_outpaint", "upscale"), "false"), "source": str(self.film), "source_frames": "as_is", **stages})
        self.app.settings["enhancement"].update(method="unsharp")
        self.app.settings["output"]["film_format"] = film
        self.app.hydrate_stage_inputs("global")
        return [stage.key for stage in self.app.active_stages()]

    def command(self, stage: str) -> list[str]:
        """The command, once everything before it is there."""
        with mock.patch.object(app, "safe_exists", return_value=True), mock.patch.object(app, "safe_is_file", return_value=True):
            return self.app.command_for(stage)

    def test_the_scripts_understand_what_they_are_told(self) -> None:
        self.tracks.return_value = TRACKS
        for stage, script, stages in (("recomp", final_composite, {"colorize": "true"}), ("audio", create_audio_track, {"add_soundtrack": "true"}),
                                      ("upscale", upscale_video, {"upscale": "true"}), ("film", film_file, {"enhancement": "true"})):
            for film in ("", "hevc10", "prores"):
                with self.subTest(stage, film=film):
                    self.choose(film, **stages)
                    command = self.command(stage)
                    said = script.build_parser().parse_args(command[command.index(str(app.SCRIPTS / f"{script.__name__.split('.')[-1]}.py")) + 1:])
                    given = said.encoder if stage == "recomp" else said.film_format
                    self.assertEqual((given, said.subtitles), (film or ("h264" if stage in ("recomp", "upscale") else ""), film_output.subtitles_for(self.app.settings)))

    def test_without_a_choice_everything_stays_as_it_was(self) -> None:
        for order in ORDERS:
            self.assertEqual(self.choose(colorize="true", upscale="true", **order)[-2:], ["recomp", "upscale"])
            self.assertTrue(self.app.expected_outputs("recomp")[0].startswith("output/reassembled/film_recomp_"))
            for stage in ("recomp", "upscale"):
                self.assertEqual(Path(self.app.expected_outputs(stage)[0]).suffix, ".mp4")
                self.assertFalse({"--film-format", "--subtitles"} & set(self.command(stage)))
            command = self.command("recomp")
            self.assertEqual(command[command.index("--encoder") + 1], "h264")
            before = [self.app.expected_outputs(stage) for stage in ("recomp", "upscale")]
            self.choose("h264", colorize="true", upscale="true", **order)
            self.assertEqual([self.app.expected_outputs(stage) for stage in ("recomp", "upscale")], before, "H.264 is what they write anyway")
            self.assertEqual(self.command("recomp"), command)

    def test_every_step_that_makes_the_film_gets_the_format(self) -> None:
        for order in ORDERS:
            for film, ending in (("hevc10", "_10bit.mp4"), ("prores", ".mov")):
                self.assertEqual(self.choose(film, colorize="true", add_soundtrack="true", upscale="true", **order)[-3:], ["recomp", "audio", "upscale"])
                for stage in ("recomp", "audio", "upscale"):
                    output = self.app.expected_outputs(stage)[0]
                    self.assertTrue(output.endswith(ending), output)
                    command = self.command(stage)
                    self.assertEqual(command[command.index("--encoder" if stage == "recomp" else "--film-format") + 1], film)
                self.assertEqual(self.app.upscale_output(self.app.upscale_input_for()), self.app.expected_outputs("upscale")[0])
                self.assertNotIn("--film-format", self.app.upscale_command(self.app.settings["upscale"], str(self.film), "preview.mp4"), "previews play in the browser")

    def test_only_the_last_step_lays_the_subtitles_in(self) -> None:
        self.tracks.return_value = TRACKS
        for order in ORDERS:
            for stages, last in (({"colorize": "true"}, "recomp"), ({"colorize": "true", "add_soundtrack": "true"}, "audio"),
                                 ({"colorize": "true", "add_soundtrack": "true", "upscale": "true"}, "upscale"), ({"enhancement": "true"}, "film")):
                active = self.choose(**stages, **order)
                self.assertEqual((active[-1], self.app.film_writer()), (last, last))
                having = [stage for stage in ("recomp", "audio", "upscale", "film") if stage in active and "--subtitles" in self.command(stage)]
                self.assertEqual(having, [last])

    def test_a_restored_film_is_written_only_when_there_is_a_reason(self) -> None:
        for order in ORDERS:
            self.assertEqual(self.choose(enhancement="true", **order), ["enhancement"])
            restored = self.app.output_selection_state()["path"]
            for film, ending in (("h264", ".mp4"), ("hevc10", "_10bit.mp4"), ("prores", ".mov")):
                self.assertEqual(self.choose(film, enhancement="true", **order), ["enhancement", "film"])
                command = self.command("film")
                self.assertEqual((command[command.index("--input") + 1], command[command.index("--film-format") + 1]), (restored, film))
                self.assertTrue(command[command.index("--output") + 1].endswith(ending))
                self.assertEqual(self.app.expected_outputs("film"), [command[command.index("--output") + 1]])
            self.tracks.return_value = TRACKS
            self.assertEqual(self.choose(enhancement="true", **order), ["enhancement", "film"])
            self.assertTrue(self.app.expected_outputs("film")[0].endswith(".mkv"), "copied, with the subtitles")
            self.assertNotIn("--film-format", self.command("film"))
            self.assertEqual(self.choose(**order), [], "nothing is done to this film")
            self.tracks.return_value = []

    def test_a_repair_after_upscaling_still_ends_in_a_film_file(self) -> None:
        order = ORDER.replace("detail,", "") + ",detail"
        self.assertEqual(self.choose("prores", upscale="true", detail="true", pipeline_order=order)[-3:], ["upscale", "detail", "film"])
        self.assertEqual(self.app.pipeline_plan()["output"], self.app.expected_outputs("film")[0])

    def test_the_finished_file_is_what_the_output_page_shows(self) -> None:
        self.choose("prores", enhancement="true")
        film = Path(self.app.expected_outputs("film")[0])
        film.parent.mkdir(parents=True)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(self.film), "-c:v", "prores_ks", str(film)], check=True)
        self.assertEqual(self.app.output_selection_state(), {"path": str(film), "kind": "film", "label": "Finished film"})
        shown = self.app.finished_film_state()
        self.assertEqual((shown["format"], shown["plain"], shown["playable"]), ("prores", "working", False))
        with mock.patch.object(film_output, "existing_browser_playback", return_value=film):
            self.assertTrue(self.app.finished_film_state()["playable"], "/media sends the small copy")

    def test_the_page_offers_what_this_film_can_become(self) -> None:
        self.tracks.return_value = TRACKS
        for film, stages, plain, formats, left_out in (
            ("", {"colorize": "true"}, "h264", ["hevc10", "prores"], ["fre"]), ("prores", {"colorize": "true"}, "h264", ["hevc10", "prores"], ["fre"]),
            ("", {"enhancement": "true"}, "working", ["h264", "hevc10", "prores"], []), ("h264", {"enhancement": "true"}, "working", ["h264", "hevc10", "prores"], ["fre"]),
        ):
            with self.subTest(film, **stages):
                self.choose(film, **stages)
                shown = self.app.finished_film_state()
                self.assertEqual((shown["format"], shown["plain"], [item["value"] for item in shown["formats"]], shown["left_out"]), (film, plain, formats, left_out))

    def test_a_format_this_ffmpeg_cannot_write_is_refused_at_once(self) -> None:
        self.choose(enhancement="true")
        missing = mock.patch.object(film_output.film_format, "problem", side_effect=lambda _ffmpeg, film: "HEVC is missing." if film == "hevc10" else "")
        with missing:
            with self.assertRaisesRegex(ValueError, "HEVC is missing"):
                self.app.update_settings("output", {"film_format": "hevc10"})
            self.assertEqual([item["problem"] for item in self.app.finished_film_state()["formats"]], ["", "HEVC is missing.", ""])
            self.app.settings["output"]["film_format"] = "hevc10"       # chosen on another computer
            with mock.patch.object(self.app, "preprocessing_problem", return_value=""):
                self.assertEqual(self.app.run_stage("film"), (False, "HEVC is missing."))
            self.assertEqual(self.app.run_all(), (False, "HEVC is missing."))

    def test_the_format_does_not_change_under_a_running_step(self) -> None:
        self.choose(enhancement="true")
        with mock.patch.object(self.app, "queue_running", True, create=True), self.assertRaisesRegex(ValueError, "running step"):
            self.app.update_settings("output", {"film_format": "prores"})
        self.app.update_settings("output", {"film_format": "prores"})
        self.assertEqual(self.app.settings["output"]["film_format"], "prores")

    def test_the_old_choice_of_recomposition_is_kept(self) -> None:
        for old, new in (("prores", "prores"), ("h264", "")):
            stored = default_settings()
            stored["recomp"]["encoder"] = old
            settings = normalize_settings(stored, include_newest_source=False)
            self.assertEqual(settings["output"]["film_format"], new)
            self.assertNotIn("encoder", settings["recomp"])

    def test_the_subtitles_are_read_before_the_film_is_written(self) -> None:
        (self.folder / "lines.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nHallo\n", encoding="utf-8")
        spoken = self.folder / "spoken.mkv"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(self.film), "-i", str(self.folder / "lines.srt"), "-map", "0", "-map", "1", "-c", "copy",
                        "-metadata:s:s:0", "language=ger", str(spoken)], check=True)
        self.tracks.side_effect = lambda _settings: film_subtitles.tracks(FFMPEG, spoken)
        self.choose("h264", enhancement="true")
        self.app.settings["global"].update(source=str(spoken), section_start="2", section_end="4")
        self.app.collect_subtitles()
        subtitles = film_output.subtitles_for(self.app.settings)
        output = Path(self.app.film_file())
        command = [sys.executable, str(app.SCRIPTS / "film_file.py"), "--input", str(self.film), "--output", str(output), "--film-format", "h264", "--subtitles", subtitles]
        subprocess.run(command, check=True, capture_output=True)
        text = subprocess.run([FFMPEG, "-v", "error", "-i", str(output), "-map", "0:s", "-f", "srt", "-"], check=True, capture_output=True, text=True).stdout
        self.assertEqual(text.split("\n")[:3], ["1", "00:00:00,000 --> 00:00:01,000", "Hallo"])
        with mock.patch.object(film_output.film_subtitles, "collect", side_effect=OSError("disk full")):
            self.app.collect_subtitles()
        self.assertIn("the subtitles of the film could not be taken over: disk full", self.app.log[-1])
        self.assertEqual(self.app.preparing, {})

    def test_the_film_step_is_known_everywhere(self) -> None:
        self.assertFalse(stage_issue(default_settings(), "film"))
        self.assertIn(app.ROOT / "output" / "finished", next(item for item in cache.cache_categories() if item["key"] == "output")["folders"])
        self.assertTrue(runpod_stage.remote_command(["python", "--subtitles", "intermediate/a.mks"])[2].startswith(runpod_stage.REMOTE_ROOT))
        self.app.running_stage_key, self.app.log = "film", ["Writing the finished film: 41% (5/12 frames)"]
        self.app.run_started_at = 0
        self.assertEqual({key: self.app.estimate_running_progress()[key] for key in ("percent", "label")}, {"percent": 41, "label": "Writing the finished film"})


if __name__ == "__main__":
    unittest.main()
