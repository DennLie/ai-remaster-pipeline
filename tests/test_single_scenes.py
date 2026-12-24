"""Single scenes that are restored in another way than the rest of the film."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2

from ai_remaster_gui import project_io, scene_run, scene_settings, scenes_api, server, stage_plan
from ai_remaster_gui.commercial_policy import stage_issue
from ai_remaster_gui.models import STAGES
from ai_remaster_gui.runtime_settings import base_settings

import scene_insert

FFMPEG = shutil.which("ffmpeg")
SOFT = {"method": "hqdn3d", "preset": "gentle"}
STRONG = {"method": "nlmeans", "preset": "strong"}


def checksums(film: Path) -> list[str]:
    """One for each picture."""
    command = [FFMPEG, "-v", "error", "-i", str(film), "-map", "0:v:0", "-f", "framemd5", "-"]
    lines = subprocess.run(command, check=True, capture_output=True, text=True).stdout.splitlines()
    return [line.split(",")[-1].strip() for line in lines if line and not line.startswith("#")]


def make_film(path: Path, *codec: str) -> Path:
    """Three seconds with a cut to another picture after each: 72 pictures, and sound."""
    parts = "".join(f"testsrc2=s=128x96:r=24:d=1,hue=h={turn}:s=1,{side}[p{turn}];" for turn, side in ((0, "null"), (90, "hflip"), (180, "vflip")))
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-filter_complex", f"{parts}[p0][p90][p180]concat=n=3,setparams=colorspace=smpte170m:range=tv,format=yuv420p[v]",
         "-f", "lavfi", "-i", "sine=440:duration=3", "-map", "[v]", "-map", "0:a", *codec, "-c:a", "libopus", str(path)],
        check=True,
    )
    return path


class SceneCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.app = server.APP
        self.settings = base_settings()
        self.settings["global"].update({key: "false" for key in (*stage_plan.VIDEO_STAGES, "expand_outpaint", "upscale", "add_soundtrack")})
        self.settings["global"].update(source=str(self.folder / "Film.mkv"), source_frames="as_is", colorize="true")
        for target, name, value in (
            (scene_settings, "FOLDER", self.folder / "lists"), (scene_settings, "RESULTS", self.folder / "results"),
            (scene_settings, "WORK", self.folder / "work"), (scenes_api, "PICTURES", self.folder / "pictures"),
            (self.app, "settings", self.settings), (self.app, "process", None), (self.app, "project_path", None),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def switch_on(self, **steps: dict[str, str]) -> None:
        for step, values in steps.items():
            self.settings["global"][step] = "true"
            self.settings[step].update(values)

    def scenes(self) -> scene_settings.SceneList:
        found = scene_settings.load(self.settings)
        assert found is not None
        return found


class SceneSettingsTests(SceneCase):
    def setUp(self) -> None:
        super().setUp()
        scene_settings.store_found(self.settings, 72, 24.0, [0, 24, 48])

    def test_a_scene_differs_only_when_its_steps_do(self) -> None:
        self.switch_on(denoise=SOFT)
        choose = lambda *arguments: scene_settings.choose(self.settings, [24], *arguments)
        choose("denoise", "own", SOFT)
        self.assertEqual(scene_settings.changed(self.settings), [], "the same settings as the film")
        choose("denoise", "own", STRONG)
        self.assertEqual(scene_settings.changed(self.settings), [24])
        choose("denoise", "skip")
        self.assertEqual(scene_settings.changed(self.settings), [24])
        self.settings["global"]["denoise"] = "false"
        self.assertEqual(scene_settings.changed(self.settings), [], "the film leaves this step out as well")
        choose("dust", "own", {"sensitivity": "0.9"})
        self.assertEqual([step for step, _values in scene_settings.scene_steps(self.settings, self.scenes().settings[24])], ["dust"])
        choose("dust", "")
        scene_settings.reset(self.settings, [24])
        self.assertEqual(self.scenes().settings, {})

    def test_wrong_and_unlicensed_choices_are_refused(self) -> None:
        for step, values in (
            ("denoise", {"method": "off"}), ("deflicker", {"method": "localized_stream"}), ("stabilize", {"zoom": "900"}),
            ("stabilize", {"zoom": "wide"}), ("enhancement", {"method": "nafnet"}), ("cleanup", {"ai_descratch": "true"}), ("colour", {}),
        ):
            with self.subTest(step, values=values), self.assertRaises(ValueError):
                scene_settings.choose(self.settings, [24], step, "own", values)
        with self.assertRaises(ValueError):
            scene_settings.choose(self.settings, [25], "denoise", "own", STRONG)
        self.assertEqual(self.scenes().settings, {})

    def test_dearchive_in_a_single_scene_is_recorded(self) -> None:
        self.settings["global"].update(company_revenue_under_10m_usd="true", ltx_components_audited="true")
        with mock.patch("ai_remaster_gui.compliance.append_compliance_record") as recorded:
            scene_settings.choose(self.settings, [24], "denoise", "own", STRONG)
            self.app._record_stage_compliance(scene_settings.KEY)
            recorded.assert_not_called()
            scene_settings.choose(self.settings, [48], "cleanup", "own", {"dearchive": "true"})
            self.app._record_stage_compliance(scene_settings.KEY)
        self.assertEqual(recorded.call_args.kwargs["models"], [{"model_id": "dearchive", "component_type": "lora"}])

    def test_split_and_join(self) -> None:
        scene_settings.choose(self.settings, [24], "denoise", "own", STRONG)
        scene_settings.split(self.settings, 30)
        self.assertEqual(self.scenes().starts, [0, 24, 30, 48])
        self.assertEqual(scene_settings.changed(self.settings), [24, 30], "both parts keep the settings")
        scene_settings.join(self.settings, 24)
        self.assertEqual(self.scenes().starts, [0, 30, 48])
        self.assertEqual(scene_settings.changed(self.settings), [30])
        for wrong in (0, 30, 72):
            with self.assertRaises(ValueError):
                scene_settings.split(self.settings, wrong)

    def test_a_new_search_keeps_the_settings_of_scenes_that_stay(self) -> None:
        scene_settings.choose(self.settings, [24, 48], "denoise", "own", STRONG)
        lost = scene_settings.store_found(self.settings, 72, 24.0, [0, 24, 48, 60])
        self.assertEqual((lost, list(self.scenes().settings)), (1, [24]))

    def test_a_moved_film_keeps_its_list_and_another_of_the_same_name_gets_its_own(self) -> None:
        def use(folder: str, content: bytes) -> list[int]:
            film = self.folder / folder / "Film.mkv"
            film.parent.mkdir()
            film.write_bytes(content)
            self.settings["global"]["source"] = str(film)
            found = scene_settings.load(self.settings)
            return found.starts if found else []

        scene_settings.file_for(self.settings).unlink()
        self.assertEqual(use("first", b"one film"), [])
        scene_settings.store_found(self.settings, 72, 24.0, [0, 10])
        self.assertEqual(use("moved", b"one film"), [0, 10])
        self.assertEqual(use("other", b"quite another"), [])
        scene_settings.store_found(self.settings, 72, 24.0, [0, 20])
        self.assertEqual(scene_settings.load(self.settings).starts, [0, 20])
        self.settings["global"]["source"] = str(self.folder / "moved" / "Film.mkv")
        self.assertEqual(scene_settings.load(self.settings).starts, [0, 10])

    def test_an_unreadable_list_counts_as_none(self) -> None:
        scene_settings.file_for(self.settings).write_text("{half a", encoding="utf-8")
        self.assertIsNone(scene_settings.load(self.settings))
        self.assertEqual(scene_settings.changed(self.settings), [])

    def test_the_exchange_stands_after_the_restoration_in_every_order(self) -> None:
        self.switch_on(denoise=SOFT)
        restoration = ",".join(stage_plan.VIDEO_STAGES)
        for order in ({}, {"video_order": restoration}, {"pipeline_order": ",".join(stage_plan.STAGES)}):
            with self.subTest(order):
                self.settings["global"].update(order)
                scene_settings.reset(self.settings, [24])
                before = [stage.key for stage in self.app.active_stages()]
                names = [self.app.expected_outputs(key) for key in ("shots", "colour", "recomp")]
                self.assertNotIn("scenes", before)
                scene_settings.choose(self.settings, [24], "denoise", "own", STRONG)
                self.assertEqual([stage.key for stage in self.app.active_stages()], ["denoise", "scenes", *before[1:]])
                # The shot list, the coloured film and the finished film keep their names, and with them all earlier work.
                self.assertEqual([self.app.expected_outputs(key) for key in ("shots", "colour", "recomp")], names)
                self.assertEqual(self.app.expected_outputs("scenes"), [scene_settings.output_for(self.app.denoise_output())])
                self.assertFalse(self.app.run_stage("shots")[0], "the scenes come first")

    def test_the_plan_begins_where_a_scene_leaves_the_film(self) -> None:
        self.switch_on(denoise=SOFT, stabilize={})
        scene_settings.choose(self.settings, [24], "stabilize", "skip")
        output = lambda _settings, step, source: f"{source}>{step}"
        source = self.settings["global"]["source"]
        [row] = scene_settings.plan(self.settings, output)["scenes"]
        self.assertEqual((row["start"], row["end"], row["input"], row["steps"]), (24, 48, f"{source}>denoise", []))
        [row] = scene_settings.plan(self.settings, output, only=[24], ready=lambda _step: False)["scenes"]
        self.assertEqual((row["input"], [step for step, _values in row["steps"]]), (source, ["denoise"]))

    def test_the_page_and_the_project_know_the_scenes(self) -> None:
        self.switch_on(denoise=SOFT)
        scenes_api.ACTIONS["choose"](self.app, {"starts": [24], "step": "denoise", "mode": "own", "values": STRONG})
        shown = scenes_api.state(self.app)
        self.assertEqual((shown["starts"], shown["changed"], shown["tried"], shown["film"]), ([0, 24, 48], [24], {}, ""))
        self.assertNotIn("detail", [step["key"] for step in shown["steps"]], "the older sharpening step only where it is in use")
        with self.assertRaisesRegex(ValueError, "like the rest"):
            scenes_api.ACTIONS["try"](self.app, {"starts": [0]})
        with mock.patch.object(project_io, "ROOT", self.folder):
            self.assertIn(scene_settings.file_for(self.settings), project_io.project_asset_paths(self.settings))


class LicenceTests(unittest.TestCase):
    def test_the_guard_knows_every_stage(self) -> None:
        for stage in STAGES:
            self.assertNotIn("unrecognized", stage_issue(base_settings(), stage.key), stage.key)


@unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
class SceneRunTests(SceneCase):
    def test_scenes_are_found_at_the_cuts(self) -> None:
        make_film(self.folder / "Film.mkv", "-c:v", "libx264", "-crf", "12")
        scene_run.find(self.app)
        self.assertEqual((self.scenes().starts, self.scenes().frames), ([0, 24, 48], 72))

    def test_only_the_changed_scene_is_computed_and_everything_else_stays(self) -> None:
        film = make_film(self.folder / "Film.mkv", "-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-cpu-used", "5")
        scene_settings.store_found(self.settings, 72, 24.0, [0, 24, 48])
        scene_settings.choose(self.settings, [24], "denoise", "own", STRONG)
        content = scene_settings.plan(self.settings, server.ordered_video_output)
        [scene] = content["scenes"]
        scene_run.run(self.app, content, False)
        kept = scene_settings.result_of(content, scene)
        tried = kept.stat().st_mtime_ns
        self.assertEqual(scenes_api.state(self.app)["tried"].keys(), {24})
        scene_run.run(self.app, content, True)
        self.assertEqual(kept.stat().st_mtime_ns, tried, "a scene that was tried is not computed again")
        result = Path(content["output"])
        before, after = checksums(film), checksums(result)
        self.assertEqual(len(after), 72)
        self.assertEqual([at for at in range(72) if before[at] != after[at]], list(range(24, 48)))
        # Work on the other pictures stays valid: it is signed with the film from before the exchange.
        signed = lambda video, start, end: scene_insert.pictures_from(video, start, end)[1]["sha256"]
        self.assertEqual({signed(result, *span) for span in ((0, 24), (48, 72))}, {signed(film, 0, 72)})
        self.assertEqual(len({signed(film, 0, 72), signed(result, 23, 25), signed(result, 0, 72), signed(result, 47, 50)}), 2)
        self.assertEqual(list(self.folder.glob("work/scene_*")), [])
        self.assertEqual(list((server.ROOT / "intermediate" / "denoised").glob(f"scene{kept.stem.split('_')[0]}*")), [])

    def test_several_scenes_are_computed_at_once(self) -> None:
        film = str(make_film(self.folder / "Film.mkv", "-c:v", "ffv1"))
        content = {"scenes": [{"start": at, "end": at + 1, "input": film, "steps": [("denoise", {"method": "motion"})]} for at in range(9)]}
        met = threading.Barrier(3)

        def restore(_app, _content, scene, _place):
            if scene["start"] < 3:
                met.wait(10)  # goes on only if three scenes are being computed at the same time
            return Path(str(scene["start"]))

        with mock.patch.object(scene_run, "restore", restore), mock.patch.object(scene_run.os, "cpu_count", lambda: 8):
            made = scene_run._restore_all(self.app, content)
        self.assertEqual([(scene.start, scene.video.name) for scene in made], [(at, str(at)) for at in range(9)])
        for size, at_once in ((("720", "576"), 4), (("1920", "1080"), 2), (("3840", "2160"), 1)):
            with mock.patch.object(scene_run, "stream_format", lambda *_: ("ffv1", "", *size)), mock.patch.object(scene_run.os, "cpu_count", lambda: 8):
                self.assertEqual(scene_run._at_once(content["scenes"]), at_once, size)

        def some_fail(_app, _content, scene, _place):
            running.append(scene["start"])
            if scene["start"] in failing:
                raise RuntimeError("Remove Noise failed for this scene.")
            return Path("made")

        # One scene that fails does not cost the others; three that fail mean that something else is wrong.
        for steps, failing, computed in (
            ([("cleanup", {"dearchive": "true"})], [1], list(range(9))), ([("enhancement", {"method": "nafnet"})], [1, 2, 4], list(range(5))),
        ):
            running: list[int] = []
            content["scenes"][5]["steps"] = steps  # on the graphics card, one after another
            said = io.StringIO()
            with mock.patch.object(scene_run, "restore", some_fail), self.assertRaisesRegex(RuntimeError, "Remove Noise failed"), redirect_stdout(said):
                scene_run._restore_all(self.app, content)
            self.assertEqual(running, computed)
            self.assertIn(f"could not be restored: {', '.join(str(at + 1) for at in failing)}.", said.getvalue())

    def test_another_file_in_the_place_of_the_film_is_signed_as_itself(self) -> None:
        film = self.folder / "Film.mkv"
        film.write_bytes(b"new")
        described = {"path": "old.mkv", "source": {"size": 1, "sha256": "a"}, "result": {"size": 9, "sha256": "b"}, "scenes": []}
        for text in (json.dumps({"exchanged": described}), "[]", "{half"):
            film.with_name("Film.mkv.sig.json").write_text(text, encoding="utf-8")
            self.assertEqual(scene_insert.pictures_from(film, 0, 9), (film, scene_insert.file_fingerprint(film)))

    def test_a_film_of_another_length_is_refused(self) -> None:
        make_film(self.folder / "Film.mkv", "-c:v", "libx264", "-crf", "20")
        scene_settings.store_found(self.settings, 90, 24.0, [0, 24, 48])
        scene_settings.choose(self.settings, [24], "denoise", "own", STRONG)
        with self.assertRaisesRegex(RuntimeError, "Find the scenes again"):
            scene_run.run(self.app, scene_settings.plan(self.settings, server.ordered_video_output), True)

    def test_a_film_with_far_keyframes_is_changed_only_inside_the_scenes(self) -> None:
        # A film that ARP wrote stays in its format, whatever it would write today.
        for name, codec in (
            ("a.mkv", ("-c:v", "ffv1")), ("b.mp4", ("-c:v", "libx264", "-g", "250", "-strict", "-2")),
            ("new.mkv", scene_insert.codec_args("high", "av1")), ("old.mkv", scene_insert.codec_args("high", "vp9")),
        ):
            with self.subTest(name):
                film, work, output = make_film(self.folder / name, *codec), self.folder / f"work_{name}", self.folder / f"out_{name}.mkv"
                scenes = []
                for start, end in ((0, 11), (30, 41), (65, 72)):
                    cut, changed = self.folder / f"{name}{start}.mkv", self.folder / f"{name}{start}n.mkv"
                    scene_insert.cut(FFMPEG, film, start, end, cut)
                    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(cut), "-vf", "negate", "-c:v", "ffv1", str(changed)], check=True)
                    scenes.append(scene_insert.Scene(start, end, changed))
                scene_insert.insert(FFMPEG, film, scenes, output, "high", work)
                before, after = checksums(scene_insert.working_film(FFMPEG, film, work, "high")), checksums(output)
                inside = [at for scene in scenes for at in range(scene.start, scene.end)]
                self.assertEqual([at for at in range(72) if before[at] != after[at]], inside)
                if name in {"new.mkv", "old.mkv"}:
                    self.assertEqual(scene_insert.stream_format(FFMPEG, output)[0], scene_insert.stream_format(FFMPEG, film)[0])
                    reader = cv2.VideoCapture(str(output))
                    shown = [picture.mean() for found, picture in (reader.read() for _ in range(72)) if found]
                    reader.release()
                    self.assertEqual(len(shown), 72, "OpenCV reads across the places where the pieces meet")

    def test_a_scene_that_lost_the_shape_of_the_film_still_fits_into_it(self) -> None:
        film = self.folder / "squeezed.mkv"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(make_film(self.folder / "Film.mkv", "-c:v", "ffv1")), "-vf", "setsar=51/50",
                        *scene_insert.codec_args("high"), str(film)], check=True)
        changed = self.folder / "changed.mkv"
        scene_insert.cut(FFMPEG, film, 24, 48, self.folder / "cut.mkv")
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(self.folder / "cut.mkv"), "-vf", "negate,setsar=1", *scene_insert.codec_args("high"), str(changed)], check=True)
        output = self.folder / "out.mkv"
        scene_insert.insert(FFMPEG, film, [scene_insert.Scene(24, 48, changed)], output, "high", self.folder / "work")
        self.assertEqual(scene_insert.stream_format(FFMPEG, output)[5], "51:50")
        before, after = checksums(film), checksums(output)
        self.assertEqual([at for at in range(72) if before[at] != after[at]], list(range(24, 48)))


if __name__ == "__main__":
    unittest.main()
