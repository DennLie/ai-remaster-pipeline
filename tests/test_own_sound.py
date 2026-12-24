"""The user's own sound file on the film: no model, no ComfyUI, and never another number of pictures."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ai_remaster_gui import cloud, file_dialogs, film_list, http_handler, media, own_sound, stage_stamps, start_check
from ai_remaster_gui import server as app
from ai_remaster_gui.commercial_policy import permitted_settings, stage_issue
from ai_remaster_gui.runtime_settings import default_settings
from scripts import create_audio_track, film_sound, upscale_video

FFMPEG = media.local_tool("ffmpeg")
RATE = 8000
SECONDS = 3.0        # of the film


def ffmpeg(*args: object) -> None:
    subprocess.run([FFMPEG, "-v", "error", "-y", *map(str, args)], check=True)


def heard(path: Path) -> np.ndarray:
    """The sound of a file, one channel."""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16) / 32768


def loud(sound: np.ndarray, start: float, end: float) -> float:
    return float(np.sqrt(np.mean(sound[int(start * RATE):int(end * RATE)] ** 2)))


def pitch(sound: np.ndarray, start: float, end: float) -> float:
    part = sound[int(start * RATE):int(end * RATE)]
    return float(np.argmax(np.abs(np.fft.rfft(part * np.hanning(len(part))))) * RATE / len(part))


def pictures(path: Path) -> tuple[int, str]:
    """How many pictures, and what they are made of, without the container around them."""
    count = subprocess.run([str(media.local_tool("ffprobe")), "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True).stdout.strip().strip(",")
    decoded = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return int(count), hashlib.sha256(decoded).hexdigest()


class SoundCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "Töne für den Film"
        self.folder.mkdir()
        self.film = self.folder / "silent film.mp4"
        ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=96x64:rate=24:duration={SECONDS}", "-c:v", "libx264", "-pix_fmt", "yuv420p", self.film)
        patcher = mock.patch.object(create_audio_track, "ROOT", self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tone(self, name: str = "Musik – größer.wav", seconds: float = 1.0, hertz: int = 440, *extra: str) -> Path:
        path = self.folder / name
        ffmpeg("-f", "lavfi", "-i", f"sine=frequency={hertz}:sample_rate=44100:duration={seconds}", "-af", "volume=6dB", *extra, path)
        return path

    def film_with_sound(self, hertz: int = 1000) -> Path:
        path = self.folder / "film with sound.mp4"
        ffmpeg("-i", self.film, "-f", "lavfi", "-i", f"sine=frequency={hertz}:duration={SECONDS}", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", path)
        return path

    def run_script(self, sound: Path, *options: object, film: Path | None = None, output: str = "with sound.mp4") -> tuple[Path, str]:
        target = self.folder / output
        said = io.StringIO()
        args = create_audio_track.build_parser().parse_args(["--input", str(film or self.film), "--output", str(target), "--sound-file", str(sound), *map(str, options)])
        with contextlib.redirect_stdout(said), mock.patch.object(create_audio_track, "wait_for_comfy", side_effect=AssertionError("asked for ComfyUI")), \
                mock.patch.object(create_audio_track, "ensure_audio_models", side_effect=AssertionError("asked for a model")):
            self.assertEqual(create_audio_track.run(args), 0)
        return target, said.getvalue()


class ScriptTests(SoundCase):
    def test_every_usual_format_is_put_on_the_film_and_no_picture_changes(self) -> None:
        cover = self.folder / "cover.png"
        ffmpeg("-f", "lavfi", "-i", "color=red:size=64x64", "-frames:v", "1", cover)
        plain = self.tone("plain.wav", 2.0)
        cases = {"a.wav": ["-c:a", "pcm_s24le"], "a.flac": [], "a b.mp3": ["-c:a", "libmp3lame"], "a.m4a": ["-c:a", "aac"], "a.aac": ["-c:a", "aac"],
                 "a.ogg": ["-c:a", "libvorbis"], "ä ö ü ß.opus": ["-c:a", "libopus"]}
        before = pictures(self.film)
        for name, codec in cases.items():
            with self.subTest(name):
                sound = self.folder / name
                picture = ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic"] if name.endswith((".mp3", ".m4a")) else []
                ffmpeg("-i", plain, *picture, *codec, sound)
                self.assertAlmostEqual(film_sound.about(FFMPEG, sound)["seconds"], 2.0, delta=0.12)
                film, _said = self.run_script(sound, output=f"{sound.stem}.mp4")
                self.assertEqual(pictures(film), before)
                result = heard(film)
                self.assertAlmostEqual(pitch(result, 0.5, 1.5), 440, delta=5)
                self.assertLess(loud(result, 2.3, 2.9), 0.001, "quiet after it")
                self.assertAlmostEqual(len(result) / RATE, SECONDS, delta=0.05)
        self.assertEqual([path.name for path in (self.folder / ".cache" / "audio").rglob("*") if path.is_file()], [], "nothing is left behind")

    def test_the_sound_keeps_its_level_and_one_channel_is_not_made_quieter(self) -> None:
        for name, channels in (("one.wav", "1"), ("two.wav", "2")):
            sound = self.tone(name, SECONDS, 440, "-ac", channels)
            film, _said = self.run_script(sound, output=f"{name}.mp4")
            self.assertAlmostEqual(20 * np.log10(loud(heard(film), 0.5, 2.5) / loud(heard(sound), 0.5, 2.5)), 0, delta=0.3)
            quieter, _said = self.run_script(sound, "--sound-gain-db", -6, output=f"{name}.quieter.mp4")
            self.assertAlmostEqual(20 * np.log10(loud(heard(quieter), 0.5, 2.5) / loud(heard(sound), 0.5, 2.5)), -6, delta=0.3)

    def test_much_louder_does_not_crackle(self) -> None:
        film, _said = self.run_script(self.tone("near full.wav", SECONDS, 440, "-af", "volume=17dB"), "--sound-gain-db", 12)
        self.assertLess(np.abs(heard(film)).max(), 0.999)

    def test_a_short_sound_is_played_once_or_repeated_without_a_gap(self) -> None:
        sound = self.tone(seconds=1.25)
        once = heard(self.run_script(sound)[0])
        self.assertLess(loud(once, 1.4, 2.9), 0.001)
        repeated = heard(self.run_script(sound, "--sound-end", "repeat", output="repeated.mp4")[0])
        steps = [loud(repeated, at / 10, at / 10 + 0.1) for at in range(1, 29)]
        self.assertGreater(min(steps), 0.8 * max(steps), "no gap and no fade without being asked for")
        faded = heard(self.run_script(sound, "--sound-end", "repeat", "--sound-fade", 1, output="faded.mp4")[0])
        self.assertGreater(loud(faded, 1.5, 1.9), 0.9 * loud(repeated, 1.5, 1.9))
        self.assertLess(loud(faded, 2.9, 2.98), 0.2 * loud(repeated, 2.9, 2.98))

    def test_a_long_sound_ends_with_the_film(self) -> None:
        film, _said = self.run_script(self.tone(seconds=9), "--sound-fade", 1)
        result = heard(film)
        self.assertEqual(pictures(film), pictures(self.film))
        self.assertAlmostEqual(len(result) / RATE, SECONDS, delta=0.05)
        self.assertLess(loud(result, 2.9, 2.98), 0.2 * loud(result, 1, 1.9))

    def test_a_sound_made_for_the_film_is_not_faded(self) -> None:
        sound = self.tone(seconds=SECONDS + 0.2)
        result = heard(self.run_script(sound, "--sound-fade", 2)[0])
        self.assertGreater(loud(result, 2.7, 2.9), 0.95 * loud(result, 1, 1.5))

    def test_the_sound_begins_later_or_without_its_beginning(self) -> None:
        low, high = self.tone("low.wav", 1, 300), self.tone("high.wav", 1, 900)
        sound = self.folder / "low then high.wav"
        ffmpeg("-i", low, "-i", high, "-filter_complex", "[0][1]concat=n=2:v=0:a=1", sound)
        later = heard(self.run_script(sound, "--sound-offset", 0.5)[0])
        self.assertLess(loud(later, 0, 0.45), 0.001)
        self.assertAlmostEqual(pitch(later, 0.6, 1.4), 300, delta=5)
        self.assertAlmostEqual(pitch(later, 1.6, 2.4), 900, delta=5)
        without = heard(self.run_script(sound, "--sound-offset", -1, "--sound-end", "repeat")[0])
        for at in (0.1, 1.1, 2.1):
            self.assertAlmostEqual(pitch(without, at, at + 0.8), 900, delta=5)

    def test_the_sound_of_the_film_is_replaced_or_kept_under_the_new_one(self) -> None:
        film, sound = self.film_with_sound(), self.tone(seconds=1)
        replaced = heard(self.run_script(sound, film=film)[0])
        self.assertLess(loud(replaced, 1.3, 2.8), 0.001)
        mixed, _said = self.run_script(sound, "--sound-original", "mix", film=film)
        self.assertEqual(pictures(mixed), pictures(film))
        both = heard(mixed)
        spectrum = np.abs(np.fft.rfft(both[800:7200] * np.hanning(6400)))
        self.assertGreater(min(spectrum[352], spectrum[800]), 50 * np.median(spectrum), "440 and 1000 Hz")
        self.assertAlmostEqual(pitch(both, 1.5, 2.8), 1000, delta=5)
        self.assertAlmostEqual(20 * np.log10(loud(both, 1.5, 2.8) / loud(heard(film), 1.5, 2.8)), 0, delta=0.3)
        _film, said = self.run_script(sound, "--sound-original", "mix", output="silent.mp4")
        self.assertIn("The film has no sound of its own", said)

    def test_the_film_formats_take_it_along(self) -> None:
        sound = self.tone(seconds=SECONDS)
        for film_format, name, codec in (("hevc10", "a_10bit.mp4", "aac"), ("prores", "a.mov", "pcm_s24le")):
            with self.subTest(film_format):
                film, _said = self.run_script(sound, "--film-format", film_format, output=name)
                self.assertEqual(pictures(film)[0], int(SECONDS * 24))
                self.assertEqual(create_audio_track.film_format.sound_codec(FFMPEG, film), codec)
                self.assertTrue(create_audio_track.film_format.is_written_as(FFMPEG, film, film_format))
                self.assertAlmostEqual(pitch(heard(film), 0.5, 2.5), 440, delta=5)

    def test_upscaling_takes_the_new_sound_along_and_does_not_enlarge_the_film_again(self) -> None:
        enlarged = []

        def model(_args, chunk: Path, target: Path, width: int, height: int) -> None:
            enlarged.append(chunk.name)
            ffmpeg("-i", chunk, "-an", "-vf", f"scale={width}:{height}", "-c:v", "libx264", target)

        output = self.folder / "upscaled.mkv"
        for hertz in (700, 300):
            film, _said = self.run_script(self.tone(seconds=SECONDS, hertz=hertz), film=self.film_with_sound())
            args = upscale_video.build_parser().parse_args(["--input", str(film), "--output", str(output), "--chunk-seconds", "2", "--overlap-frames", "0"])
            with mock.patch.object(upscale_video, "flashvsr_run", model), mock.patch.object(upscale_video, "ROOT", self.folder), contextlib.redirect_stdout(io.StringIO()):
                upscale_video.chunked_standard_upscale_run(args, film, output, 192, 128, upscale_video.video_info(film), upscale_video.file_fingerprint(film), "flashvsr", audio_source=film)
            self.assertAlmostEqual(pitch(heard(output), 0.5, 2.5), hertz, delta=5)
            self.assertEqual(pictures(output)[0], int(SECONDS * 24))
        self.assertEqual(len(enlarged), 2, "two pieces, each once")

    def test_it_runs_again_only_for_another_sound_or_setting(self) -> None:
        sound = self.tone()
        film, first = self.run_script(sound)
        self.assertIn("Wrote soundtrack video", first)
        known = json.loads(Path(f"{film}.sig.json").read_text(encoding="utf-8"))
        self.assertEqual(known["sound_fingerprint"]["sha256"], hashlib.sha256(sound.read_bytes()).hexdigest())
        self.assertIn("Reuse soundtrack video", self.run_script(sound)[1])
        moved = sound.rename(self.folder / "renamed.wav")
        self.assertIn("Reuse soundtrack video", self.run_script(moved)[1], "the same sound under another name")
        for options in (("--sound-gain-db", -3), ("--sound-fade", 2), ("--sound-offset", 0.5), ("--sound-end", "repeat"), ("--sound-original", "mix")):
            self.assertIn("Wrote soundtrack video", self.run_script(moved, *options)[1], options)
        self.run_script(moved)
        self.tone("renamed.wav", hertz=500)
        self.assertIn("Wrote soundtrack video", self.run_script(moved)[1], "another sound under the same name")

    def test_a_file_that_cannot_be_used_is_named_in_one_sentence(self) -> None:
        text, empty, mute = self.folder / "text.mp3", self.folder / "empty.wav", self.folder / "without sound.mp4"
        text.write_text("This is not a sound.", encoding="utf-8")
        empty.write_bytes(b"")
        mute.write_bytes(self.film.read_bytes())
        broken = self.folder / "only the head.wav"
        broken.write_bytes(self.tone("whole.wav").read_bytes()[:44])
        for sound, sentence in ((self.folder / "gone.wav", "no longer in its place"), (self.folder, "This is a folder"), (text, "cannot be read as sound"),
                                (empty, "cannot be read as sound"), (mute, "There is no sound in this file"), (broken, "sound")):
            with self.subTest(sound.name), self.assertRaises(SystemExit) as refused:
                self.run_script(sound)
            self.assertIn(sentence, str(refused.exception.code))
            self.assertNotIn("\n", str(refused.exception.code))
        for offset, sentence in ((-5, "cannot be left out"), (3, "after the end of the film")):
            with self.assertRaises(SystemExit) as refused:
                self.run_script(self.folder / "whole.wav", "--sound-offset", offset)
            self.assertIn(sentence, str(refused.exception.code))
        self.assertFalse((self.folder / "with sound.mp4").exists())


class ProgramTests(SoundCase):
    def setUp(self) -> None:
        super().setUp()
        for patcher in (mock.patch.object(app, "SETTINGS_FILE", self.folder / "settings.json"), mock.patch.object(film_list, "FILE", self.folder / "films.json"),
                        mock.patch.object(media, "PREVIEW_DIR", self.folder / "previews"), mock.patch.object(stage_stamps, "STAMP_DIR", self.folder / "stamps")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = app.PipelineApp()
        self.app.settings = default_settings()
        self.app.settings["global"].update({**dict.fromkeys(("colorize", "expand_outpaint", "upscale"), "false"), "source": str(self.film), "source_frames": "as_is",
                                            "add_soundtrack": "true", "commercial_model_guard": "true"})
        self.audio = self.app.settings["audio"]
        self.app.hydrate_stage_inputs("global")

    def test_the_licence_guard_lets_an_own_sound_pass_and_nothing_else(self) -> None:
        self.assertTrue(stage_issue(self.app.settings, "audio"))
        self.assertEqual(permitted_settings(self.app.settings)["global"]["add_soundtrack"], "false")
        self.audio["sound_file"] = str(self.tone())
        self.assertEqual(stage_issue(self.app.settings, "audio"), "")
        self.assertNotIn("add_soundtrack", permitted_settings(self.app.settings).get("global", {}))
        self.assertEqual(self.app.use_permitted_methods(), [])
        self.assertEqual(self.app.settings["global"]["add_soundtrack"], "true")
        self.audio["sound_file"] = "  "
        self.audio["create_sfx"] = "true"
        self.assertTrue(stage_issue(self.app.settings, "audio"))

    def test_the_command_names_the_file_and_no_generator(self) -> None:
        generated = self.app.expected_outputs("audio")
        self.assertIn("--music", self.app.command_for("audio"))
        sound = self.tone()
        self.app.update_settings("audio", {"sound_file": f'"{sound}"', "sound_gain_db": "-3", "sound_offset": "-0.5", "sound_end": "repeat", "compute": "runpod"})
        self.assertEqual(self.audio["sound_file"], str(sound), "Windows copies a path with quotation marks")
        command = self.app.command_for("audio")
        said = create_audio_track.build_parser().parse_args(command[command.index("--input"):])
        self.assertEqual((said.sound_file, said.sound_gain_db, said.sound_offset, said.sound_end, said.sound_original, said.sound_fade), (str(sound), -3, -0.5, "repeat", "replace", 3))
        self.assertFalse({"--music", "--sfx"} & set(command))
        self.assertTrue(command[2].endswith("create_audio_track.py"), "on this computer, whatever the switch for the cloud says")
        self.assertNotEqual(self.app.expected_outputs("audio"), generated, "the generated sound stays")

    def test_nothing_but_ffmpeg_is_needed(self) -> None:
        self.audio["sound_file"] = str(self.tone())
        self.assertFalse(start_check.needs_comfy("audio", self.audio))
        self.assertFalse(self.app._stage_uses_comfy("audio"))
        self.assertEqual(list(start_check.hub_models("audio", self.audio)), [])
        self.assertFalse(self.app.waits_for_consent("audio"))
        self.assertFalse(cloud.stage_uses_runpod("audio", {**self.audio, "compute": "runpod"}))
        self.assertTrue(cloud.stage_uses_runpod("audio", {"compute": "runpod"}))
        self.assertEqual(self.app.audio_stems_state(), [])
        with mock.patch.object(start_check.lifecycle, "comfy_missing", side_effect=AssertionError("asked for ComfyUI")):
            self.assertEqual(start_check.missing(self.app, {"stage": "audio"}), {"missing": [], "begins": True})

    def test_what_is_wrong_is_said_before_the_run(self) -> None:
        sound = self.tone()
        for values, sentence in (({"sound_file": str(self.folder / "gone.wav")}, "no longer in its place"), ({"sound_file": str(self.film)}, "There is no sound in this file"),
                                 ({"sound_file": str(sound), "sound_offset": "-7"}, "cannot be left out"), ({"sound_file": str(sound), "sound_offset": "7"}, "after the end of the film"),
                                 ({"sound_file": "", "create_music": "false", "create_sfx": "false"}, own_sound.NO_SOUND)):
            with self.subTest(sentence):
                self.audio.update({"sound_offset": "0", **values})
                found = start_check.missing(self.app, {"stage": "audio"})
                self.assertFalse(found["begins"])
                self.assertEqual((found["missing"][0]["what"], found["missing"][0]["page"]), ("There is no sound for the film yet", "audio"))
                self.assertIn(sentence, found["missing"][0]["do"])
                started, message = self.app.run_stage("audio")
                self.assertFalse(started)
                self.assertIn(sentence, message)

    def test_switched_on_for_a_film_to_be_sold_the_generators_are_off(self) -> None:
        self.app.update_settings("global", {"add_soundtrack": "false"})
        self.assertEqual(self.audio["create_music"], "true", "switching it off changes nothing")
        self.app.update_settings("global", {"add_soundtrack": "true"})
        self.assertEqual((self.audio["create_music"], self.audio["create_sfx"]), ("false", "false"))
        self.audio.update(create_music="true", create_sfx="true")
        self.app.update_settings("global", {"add_soundtrack": "true"})
        self.assertEqual(self.audio["create_music"], "true", "a project that has it on keeps its settings")
        self.app.update_settings("global", {"commercial_model_guard": "false"})
        self.app.update_settings("global", {"add_soundtrack": "false"})
        self.app.update_settings("global", {"add_soundtrack": "true"})
        self.assertEqual(self.audio["create_music"], "true", "without the guard they may run")

    def test_another_film_does_not_get_the_sound_of_this_one(self) -> None:
        self.app.settings["global"].update(commercial_model_guard="false", non_commercial_benchmark_override="true")
        self.audio.update(sound_file=str(self.tone()), sound_offset="2.5", create_music="false", create_sfx="false")
        other = self.folder / "other.mp4"
        other.write_bytes(self.film.read_bytes())
        self.app.update_settings("global", {"source": str(other)})
        self.assertEqual((self.app.settings["audio"]["sound_file"], self.app.settings["global"]["add_soundtrack"]), ("", "false"))
        self.assertEqual(self.app.settings["audio"]["sound_offset"], "0", "it was measured for the other film")
        self.app.settings["audio"]["create_music"] = "true"
        self.app.update_settings("global", {"source": str(self.film)})
        self.assertEqual(self.app.settings["global"]["add_soundtrack"], "true", "silent, and something makes a sound for it")

    def test_the_browser_may_play_the_chosen_file(self) -> None:
        elsewhere = self.folder / "music"
        elsewhere.mkdir()
        self.audio["sound_file"] = str(self.tone("music/a.wav"))
        with mock.patch.object(http_handler.state, "APP", self.app):
            self.assertEqual(http_handler.served_source_paths(), [str(self.film), self.audio["sound_file"]])
            self.audio["sound_file"] = ""
            self.assertEqual(http_handler.served_source_paths(), [str(self.film)])

    def test_the_windows_dialog_offers_sounds_and_keeps_umlauts(self) -> None:
        chosen = r"D:\Töne\Größe – Ende.flac"
        said = subprocess.CompletedProcess([], 0, stdout=chosen + "\n", stderr="")
        with mock.patch.object(file_dialogs.subprocess, "run", return_value=said) as run, mock.patch.object(file_dialogs.state, "APP", self.app):
            self.assertEqual(file_dialogs.browse_path_windows("sound", self.folder), chosen)
        script = run.call_args.args[0][-1]
        self.assertIn("Sound files (*.wav;*.flac;*.mp3;*.m4a;*.aac;*.ogg;*.opus)|", script)
        self.assertIn("Say $dialog.FileName", script)
        self.assertIn("UTF8.GetBytes", script)
        self.assertEqual(run.call_args.kwargs["encoding"], "utf-8")

    def test_the_page_says_how_the_lengths_fit(self) -> None:
        self.assertEqual(own_sound.state(self.app.settings), {"film_seconds": SECONDS, "film_has_sound": False, "name": ""})
        self.audio["sound_file"] = str(self.tone(seconds=1))
        shown = own_sound.state(self.app.settings)
        self.assertEqual((shown["name"], shown["seconds"], shown["then"], shown["problem"]), ("Musik – größer.wav", 1.0, "once", ""))
        self.audio["sound_end"] = "repeat"
        self.assertEqual(own_sound.state(self.app.settings)["then"], "repeat")
        for seconds, then in ((SECONDS, ""), (9, "cut")):
            self.audio["sound_file"] = str(self.tone(f"{seconds}.wav", seconds))
            self.assertEqual(own_sound.state(self.app.settings)["then"], then)
        self.app.settings["global"]["source"] = str(self.film_with_sound())
        self.assertTrue(own_sound.state(self.app.settings)["film_has_sound"])
        self.assertEqual(self.app.state("audio")["own_sound"]["then"], "cut")

    def test_the_step_runs_from_the_program_and_is_done_until_something_changes(self) -> None:
        sound = self.tone()
        self.app.update_settings("audio", {"sound_file": str(sound)})
        output = Path(self.app.expected_outputs("audio")[0])
        target = self.folder / output.name
        with mock.patch.object(app, "soundtrack_output_for", side_effect=lambda *_: str(target)), \
                mock.patch.object(app, "ensure_comfy_available_for_stage", side_effect=AssertionError("asked for ComfyUI")):
            started, message = self.app.run_stage("audio")
            self.assertTrue(started, message)
            self.app.process.wait(60)
            for _ in range(200):
                if not self.app.running_stage:
                    break
                app.time.sleep(0.05)
            self.assertTrue(target.is_file(), "\n".join(self.app.log[-20:]))
            self.assertTrue(self.app.stage_is_current("audio"))
            self.app.update_settings("audio", {"sound_gain_db": "-4"})
            self.assertFalse(self.app.stage_is_current("audio"))
            self.app.update_settings("audio", {"sound_gain_db": "0"})
            self.assertTrue(self.app.stage_is_current("audio"))
            self.tone(hertz=600)
            self.assertFalse(self.app.stage_is_current("audio"), "another sound in the same file")


if __name__ == "__main__":
    unittest.main()
