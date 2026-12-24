"""ARP judges the condition of every scene and suggests how to restore the film."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_remaster_gui import dust, frame_inspector, scene_advice, scene_settings, scenes_api, server
from test_single_scenes import SceneCase, checksums, make_film

import scene_condition as condition

HEIGHT, WIDTH = 216, 384
SPAN = condition.EVERY


def pictures(count: int, seed: int = 1, speed: float = 1.5) -> np.ndarray:
    """A calm pan over a scene with coarse and fine detail."""
    random = np.random.default_rng(seed)
    shape = HEIGHT, WIDTH + round(speed * count) + 2
    layers = [cv2.GaussianBlur(random.normal(0, 1, shape), (0, 0), size) for size in (14, 2)]
    wide = np.clip(120 + sum(part * layer / layer.std() for part, layer in zip((30, 10), layers)), 20, 230).astype(np.float32)
    return np.stack([cv2.getRectSubPix(wide, (WIDTH, HEIGHT), ((WIDTH - 1) / 2 + 1 + speed * number, (HEIGHT - 1) / 2)) for number in range(count)])


def survey(film: np.ndarray, workers: int = 0) -> list[condition.Look]:
    look = condition.Survey(workers)
    for picture in np.clip(film, 0, 255).astype(np.uint8):
        look.see(picture)
    return look.close()


def findings(film: np.ndarray) -> dict[str, float]:
    return condition.of_scene(survey(film), 0, len(film))


class FindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clean = pictures(condition.RUN)
        cls.random = np.random.default_rng(7)

    def test_a_clean_scene_needs_nothing(self) -> None:
        found = findings(self.clean)
        self.assertEqual({name: condition.level(name, value) for name, value in found.items()}, dict.fromkeys(condition.LEVELS, 0), found)

    def test_every_damage_is_told_by_its_own_name(self) -> None:
        count = len(self.clean)
        light = 1 + 0.04 * self.random.normal(0, 1, (count, 1, 1))
        jumps = self.random.normal(0, 2.2, (count, 2))
        weaving = np.stack([cv2.warpAffine(picture, np.float32([[1, 0, x], [0, 1, y]]), (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
                            for picture, (x, y) in zip(self.clean, jumps)])
        dusty = self.clean.copy()
        for picture in dusty:
            for x, y in self.random.integers((12, 12), (WIDTH - 12, HEIGHT - 12), (12, 2)):
                cv2.circle(picture, (int(x), int(y)), 3, 250.0, -1)
        scratched = self.clean.copy()
        scratched[:, :, 150:152] = 245
        for name, film in {
            "noise": self.clean + self.random.normal(0, 5, self.clean.shape), "flicker": self.clean * light, "weave": weaving,
            "dust": dusty, "scratches": scratched,
        }.items():
            with self.subTest(name):
                found = findings(film)
                self.assertGreaterEqual(condition.level(name, found[name]), 1, found)
                others = {other: value for other, value in found.items() if other != name and condition.level(other, value)}
                self.assertEqual(others, {}, "found what is not there")

    def test_more_damage_gives_higher_values(self) -> None:
        values = [findings(self.clean + np.random.default_rng(3).normal(0, strength, self.clean.shape))["noise"] for strength in (3, 6, 12)]
        for value, strength in zip(values, (3, 6, 12)):
            self.assertAlmostEqual(value, strength, delta=0.35 * strength)

    def test_a_flash_is_no_flicker(self) -> None:
        film = self.clean.copy()
        film[18:20] *= np.array([1.5, 1.2])[:, None, None]
        self.assertEqual(condition.level("flicker", findings(film)["flicker"]), 0)

    def test_looks_are_taken_at_every_cut_and_again_in_long_scenes(self) -> None:
        film = np.concatenate([pictures(30, 2), pictures(SPAN + 20, 3, speed=0.4)])
        looks = survey(film)
        self.assertEqual([(look.at, look.count) for look in looks], [(0, 30), (30, condition.RUN), (30 + SPAN, 20)])
        self.assertEqual(list(condition.from_rows(condition.as_rows(looks)))[1].at, 30)
        self.assertEqual(survey(film, workers=2), looks, "the same looks in the same order when several are taken at once")

    def test_a_piece_without_a_look_is_judged_like_the_pictures_before_it(self) -> None:
        looks = [condition.Look(0, 40, noise=5.0), condition.Look(96, 40, noise=1.0), condition.Look(192, 20, noise=4.0)]
        self.assertEqual(condition.of_scene(looks, 0, 50), {"noise": 5.0})
        self.assertEqual(condition.of_scene(looks, 50, 90), {"noise": 5.0})
        self.assertEqual(condition.of_scene(looks, 90, 300), {"noise": 2.0}, "a longer look counts for more")
        self.assertEqual(condition.of_scene([], 0, 50), {})


def looks_of(*scenes: dict[str, float]) -> list[condition.Look]:
    clean = {"noise": 0.5, "flicker": 0.1, "weave": 0.0, "dust": 0.0, "scratches": 0.0}
    return [condition.Look(number * 100, 40, **{**clean, **found}) for number, found in enumerate(scenes)]


class AdviceTests(SceneCase):
    def found(self, *scenes: dict[str, float]) -> None:
        scene_settings.store_found(self.settings, 100 * len(scenes), 24.0, [100 * number for number in range(len(scenes))], looks_of(*scenes))

    def advice(self) -> dict:
        return scene_advice.suggest(self.settings, self.scenes())

    def apply(self) -> None:
        with mock.patch.object(self.app, "save"), mock.patch.object(self.app, "hydrate_stage_inputs"):
            scenes_api.ACTIONS["suggest"](self.app, {})

    def test_a_clean_film_is_left_alone(self) -> None:
        self.found({}, {}, {})
        self.assertEqual(self.advice(), {"film": {}, "scenes": {}})
        shown = scenes_api.state(self.app)["condition"]
        self.assertEqual((shown["film"], shown["scenes"], shown["open"], set(shown["counts"].values())), ([], [], False, {0}))

    def test_what_many_scenes_need_goes_to_the_whole_film(self) -> None:
        self.found({"noise": 5.0}, {"noise": 12.0}, {}, {"flicker": 4.0})
        advice = self.advice()
        self.assertEqual(advice["film"], {"denoise": {"method": "motion", "preset": "balanced"}, "deflicker": {"method": "motion"}})
        self.assertEqual({start: list(steps) for start, steps in advice["scenes"].items()}, {100: ["denoise"]}, "only the noisy one is set stronger")
        self.assertEqual(advice["scenes"][100]["denoise"]["values"]["preset"], "strong")

    def test_what_one_scene_needs_stays_there(self) -> None:
        self.found({}, {"dust": 9.0, "weave": 1.0}, {}, {}, {})
        advice = self.advice()
        self.assertEqual(advice["film"], {})
        self.assertEqual({start: {step: choice["mode"] for step, choice in steps.items()} for start, steps in advice["scenes"].items()}, {100: {"stabilize": "own", "dust": "own"}})

    def test_a_print_that_is_a_little_dirty_all_over_is_cleaned(self) -> None:
        self.found({"dust": 0.5}, {"dust": 1.0}, {}, {})        # so the newsreel of 1918, with dirt in every third picture
        self.assertEqual(self.advice(), {"film": {"dust": {}}, "scenes": {}})
        shown = scenes_api.state(self.app)["condition"]
        self.assertEqual((shown["film"], shown["counts"]["dust"], shown["light_dust"]), (["Dust & Scratches"], 0, True))
        self.apply()
        self.assertFalse(scenes_api.state(self.app)["condition"]["open"])

    def test_the_stabiliser_leaves_out_what_stands_still(self) -> None:
        self.found({"weave": 1.0}, {"weave": 0.5}, {}, {"weave": 0.5})
        advice = self.advice()
        self.assertEqual((advice["film"], advice["scenes"]), ({"stabilize": {}}, {200: {"stabilize": {"mode": "skip"}}}))

    def test_a_film_that_is_noisy_everywhere_gets_the_strong_setting(self) -> None:
        self.found({"noise": 12.0}, {"noise": 11.0}, {"noise": 3.0})
        self.assertEqual(self.advice(), {"film": {"denoise": {"method": "motion", "preset": "strong"}}, "scenes": {}})

    def test_it_is_set_up_with_one_action_and_then_done(self) -> None:
        self.found({"noise": 5.0}, {"noise": 12.0}, {"noise": 5.0, "weave": 1.0}, {})
        self.assertTrue(scenes_api.state(self.app)["condition"]["open"])
        self.apply()
        self.assertEqual((self.settings["global"]["denoise"], self.settings["denoise"]["method"], self.settings["global"]["stabilize"]), ("true", "motion", "false"))
        self.assertEqual(scene_settings.changed(self.settings), [100, 200])
        shown = scenes_api.state(self.app)
        self.assertFalse(shown["condition"]["open"])
        self.assertNotIn(scene_settings.SUGGESTED, str(shown["settings"]), "a mark for ARP alone")
        self.assertEqual(shown["condition"]["scenes"], [{"title": "Remove Noise", "count": 1, "mode": "strong"}, {"title": "Stabilization", "count": 1, "mode": "own"}])

    def test_what_a_person_chose_stays_and_what_was_suggested_follows(self) -> None:
        self.found({"noise": 5.0}, {"noise": 12.0}, {"noise": 12.0}, {"noise": 5.0}, {"noise": 5.0})
        scene_settings.choose(self.settings, [100], "denoise", "skip")
        self.apply()
        chosen = self.scenes().settings
        self.assertEqual((chosen[100]["denoise"]["mode"], chosen[200]["denoise"]["values"]["preset"]), ("skip", "strong"))
        self.found({"noise": 5.0}, {"noise": 12.0}, {"noise": 5.0}, {"noise": 5.0}, {"noise": 5.0})
        self.assertTrue(scenes_api.state(self.app)["condition"]["open"])
        self.apply()
        self.assertEqual(self.scenes().settings, {100: {"denoise": {"mode": "skip"}}})

    def test_a_film_without_a_repair_step_waits_for_the_judgement(self) -> None:
        self.assertEqual(scene_advice.waiting(self.settings), "search")
        self.found({}, {})
        self.assertEqual(scene_advice.waiting(self.settings), "")
        self.found({"noise": 5.0}, {"noise": 5.0})
        self.assertEqual(scene_advice.waiting(self.settings), "set_up")
        self.settings["global"]["stabilize"] = "true"
        self.assertEqual(scene_advice.waiting(self.settings), "")
        self.settings["global"].update(stabilize="false", source="")
        self.assertEqual(scene_advice.waiting(self.settings), "")

    def test_steps_that_were_switched_on_keep_their_settings(self) -> None:
        self.switch_on(denoise={"method": "nlmeans", "preset": "gentle"})
        self.found({}, {"noise": 5.0}, {})
        self.assertEqual(self.advice(), {"film": {}, "scenes": {}})
        self.assertEqual(self.settings["denoise"]["method"], "nlmeans")

    def test_split_and_joined_scenes_are_judged_anew(self) -> None:
        self.found({"noise": 12.0}, {})
        self.assertEqual(scene_advice.levels(self.scenes()), {0: {"noise": 2}, 100: {}})
        scene_settings.split(self.settings, 50)
        self.assertEqual(scene_advice.levels(self.scenes()), {0: {"noise": 2}, 50: {"noise": 2}, 100: {}})
        scene_settings.join(self.settings, 50)
        scene_settings.join(self.settings, 100)
        self.assertEqual(scene_advice.levels(self.scenes()), {0: {"noise": 1}})

    def test_a_list_from_before_the_judgement_still_works(self) -> None:
        scene_settings.store_found(self.settings, 72, 24.0, [0, 24])
        self.assertIsNone(scenes_api.state(self.app)["condition"])
        with self.assertRaisesRegex(ValueError, "Find the scenes"):
            self.apply()


class DustInTheQueueTests(SceneCase):
    def test_the_whole_run_repairs_the_film_in_one_go(self) -> None:
        self.switch_on(dust={})
        film = make_film(self.folder / "Film.mkv", "-c:v", "ffv1")
        stage = next(stage for stage in self.app.active_stages() if stage.key == "dust")
        with mock.patch.object(dust.dust_video, "ROOT", self.folder), mock.patch.object(dust, "ROOT", self.folder), \
                mock.patch.object(self.app, "make_dust_repair", side_effect=AssertionError("that way keeps masks and copies of every picture")):
            with self.assertRaisesRegex(ValueError, "Run Dust & Scratches first"):
                self.app.validate_dust_adoption()
            self.assertEqual(self.app._run_queued_stage(stage, False), "")
            made = Path(self.app.dust_output())
            self.assertEqual(made.parent, self.folder / "intermediate" / "dust_repaired")
            self.assertEqual(len(checksums(made)), 72)
            told = server.dust_stage.matrix_state(self.app)["by_itself"]
            self.assertEqual((told["by_hand"], told["ready"], told["found"]["frames"]), ("", True, 72))
            self.assertTrue(self.app.stage_is_current("dust"))
            self.app.validate_dust_adoption()
            self.assertEqual(self.app.restored_film(), str(made))
            shown = frame_inspector.inspection(self.app, "dust", 30)
            self.assertEqual((shown["frames"], shown["width"]), (72, 128))

            # A repair that was chosen on the page counts as long as it fits.
            folder = dust.folder_for(str(film), self.settings["dust"])
            folder.mkdir(parents=True)
            (folder / "report.json").write_text("{}", encoding="utf-8")
            self.settings["dust"]["adopted_report"] = dust.digest(folder / "report.json")
            self.assertEqual((self.app.dust_by_hand(), Path(self.app.dust_output())), ("chosen", folder / "repaired.mkv"))
            self.settings["dust"]["sensitivity"] = "0.5"
            self.assertEqual(self.app.dust_by_hand(), "")
            self.assertFalse(self.app.stage_is_current("dust"), "other settings, so the film is repaired anew")
            self.settings["dust"].update(edit_signature="a" * 64 + ":rev1")
            self.assertEqual(self.app.dust_by_hand(), "painted")

    def test_another_detector_goes_step_by_step(self) -> None:
        self.switch_on(dust={"detector": "consensus_5f", "preset": "high_quality_precision", "repair": "telea"})
        done = []
        stage = next(stage for stage in self.app.active_stages() if stage.key == "dust")
        with mock.patch.object(self.app, "run_dust", lambda values, kind, **more: (done.append((kind, more)), (True, ""))[1]), \
                mock.patch.object(self.app, "adopt_dust", lambda values, **more: done.append(("use", more))), \
                mock.patch.object(self.app, "wait_until_idle", return_value=True), mock.patch.object(self.app, "stage_is_current", return_value=False):
            self.assertEqual(self.app._run_queued_stage(stage, False), "")
            self.assertEqual(done, [(kind, {"queued": True}) for kind in ("mask", "repair", "use")])
        with mock.patch.object(self.app, "run_dust", side_effect=ValueError("no input")), mock.patch.object(self.app, "stage_is_current", return_value=False):
            self.assertEqual(self.app._run_queued_stage(stage, False), "no input")


if __name__ == "__main__":
    unittest.main()
