"""Automatic filling: find objects, let a person decide, make the masks, colour the shots."""

from __future__ import annotations

import base64
import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import colorize_video  # noqa: E402

from ai_remaster_gui import color_bible_autofill as autofill, color_bible_autofill_api as autofill_api, image_segmenters, state  # noqa: E402
from ai_remaster_gui.color_bible_service import ColorBibleService  # noqa: E402
from ai_remaster_gui.http_handler import Handler  # noqa: E402
from ai_remaster_gui.rle_masks import MaskObjectMetadata, ShotMaskArchive  # noqa: E402
from ai_remaster_gui.still_matching import StillMatcher  # noqa: E402
from ai_remaster_gui.things_in_film import things_in_film, things_named  # noqa: E402

WIDTH, HEIGHT, SHOT, STILL = 320, 180, 6, 2
SIZE = (70, 60)
RED, BLUE = (190, 60, 60), (60, 70, 170)


def texture(seed: int, width: int, height: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(0, 256, (height // 3 + 2, width // 3 + 2), dtype=np.uint8)
    return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)


def picture(setup: int, left: int, top: int = 60) -> np.ndarray:
    frame = (texture(setup, WIDTH, HEIGHT) * 0.4 + 40).astype(np.uint8)
    frame[top:top + SIZE[1], left:left + SIZE[0]] = (texture(90 + setup, *SIZE) * 0.5 + 90).astype(np.uint8)
    return frame


def area(left: int, top: int = 60) -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[top:top + SIZE[1], left:left + SIZE[0]] = 255
    return mask


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        first = cv2.resize(first, second.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return float(((first > 0) & (second > 0)).sum() / ((first > 0) | (second > 0)).sum())


class Film(unittest.TestCase):
    """Shots 0 and 2 come from the same camera setup; shot 1 shows the jacket from behind. It moves 2 pixels a frame."""

    descriptions = ("A man.",) * 3
    SETUPS, LEFTS, COLOURS = (1, 2, 1), (60, 200, 90), (RED, BLUE, BLUE)

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="arp-autofill-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ("ai_remaster_gui.color_bible_autofill.ROOT", "ai_remaster_gui.paths.ROOT", "ai_remaster_gui.shot_masks.ROOT"):
            patched = mock.patch(name, self.dir)
            patched.start()
            self.addCleanup(patched.stop)
        self.video, self.manifest, self.db = self.dir / "film.avi", self.dir / "shots.csv", self.dir / "bible.db"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"FFV1"), 24, (WIDTH, HEIGHT))
        for shot, (setup, left) in enumerate(zip(self.SETUPS, self.LEFTS)):
            for frame in range(SHOT):
                writer.write(cv2.cvtColor(self.grey(setup, left, frame), cv2.COLOR_GRAY2BGR))
            still = cv2.cvtColor(self.grey(setup, left, STILL), cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(self.dir / f"grey{shot}.png"), still)
            inside = self.truth(shot) > 0
            lab = cv2.cvtColor(still, cv2.COLOR_BGR2LAB)
            lab[inside, 1:] = cv2.cvtColor(np.uint8([[self.COLOURS[shot]]]), cv2.COLOR_RGB2LAB)[0, 0, 1:]
            cv2.imwrite(str(self.dir / f"colour{shot}.png"), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        writer.release()
        rows = [{
            "enabled": "true", "start_frame": shot * SHOT, "end_frame": (shot + 1) * SHOT, "selected_frame": shot * SHOT + STILL,
            "source_reference": str(self.dir / f"grey{shot}.png"), "color_reference": str(self.dir / f"colour{shot}.png"),
        } for shot in range(len(self.SETUPS))]
        with self.manifest.open("w", encoding="utf-8", newline="") as handle:
            handle.write(f"# source_video={self.video}\n")
            table = csv.DictWriter(handle, list(rows[0]))
            table.writeheader()
            table.writerows(rows)
        self.settings = {
            "global": {"source": str(self.video), "color_bible_db": str(self.db)}, "references": {"manifest": str(self.manifest)},
            "colour": {"manifest": str(self.manifest), "masks_dir": str(self.dir / "masks")},
        }

    @staticmethod
    def grey(setup: int, left: int, frame: int) -> np.ndarray:
        return picture(setup, left + 2 * frame)

    def truth(self, shot: int, frame: int = STILL) -> np.ndarray:
        return area(self.LEFTS[shot] + 2 * frame)

    def recognise(self, *shots: int):
        """A recognition model that knows the jacket in these shots, and describes every shot in the same words."""
        self.asked: list[str] = []
        self.looked_for: list[list[str]] = []

        def run(jobs, step) -> None:
            for job in jobs:
                if step == "describe":
                    Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
                    Path(job["output"]).write_text(json.dumps(self.descriptions[int(Path(job["image"]).stem[-1])]), encoding="utf-8")
                    continue
                self.looked_for.append(job["words"])
                self.asked.append(Path(job["image"]).stem)
                shot = int(Path(job["image"]).stem[-1])
                listed = Path(job["output"])
                listed.parent.mkdir(parents=True, exist_ok=True)
                entries = []
                if shot in shots:
                    cv2.imwrite(str(listed.with_name(f"{listed.stem}_00.png")), self.truth(shot))
                    entries = [{"label": job["words"][0], "file": f"{listed.stem}_00.png"}]
                listed.write_text(json.dumps(entries), encoding="utf-8")

        return run

    def find(self, *shots: int, **options) -> autofill.Autofill:
        return autofill.find_objects(self.settings, labels=["clothes"], recognise=self.recognise(*shots), say=lambda _text: None, **options)

    def decide(self, proposal: autofill.Proposal, action: str = "accept", **options) -> autofill.Autofill:
        return autofill.decide(self.settings, proposal.id, action, **options)

    def masks(self) -> int:
        return autofill.make_masks(self.settings, say=lambda _text: None)

    def assigned(self, name: str = "Jacket") -> list[int]:
        with ColorBibleService(db_path=self.db) as service:
            wanted = {item.object_id for item in service.list_objects("film") if item.name == name}
            return sorted(
                number for item in service.list_assignments("film") if item.entity_id in wanted
                for number in range(item.valid_shot_range_start, item.valid_shot_range_end + 1)
            )


class FindTests(Film):
    def test_one_marked_object_brings_the_other_shot_of_the_same_setup(self) -> None:
        [proposal] = self.find(0).proposals
        self.assertEqual([item.shot for item in proposal.shots], [0, 2])
        self.assertTrue(all(item.ticked for item in proposal.shots))
        self.assertGreater(proposal.difference, 40)  # the two stills colour it differently
        found = cv2.imread(str(self.dir / proposal.shots[1].mask), cv2.IMREAD_GRAYSCALE)
        self.assertGreater(overlap(found, self.truth(2)), 0.85)

    def test_marks_of_the_same_object_become_one_proposal(self) -> None:
        self.assertEqual([[item.shot for item in found.shots] for found in self.find(0, 1, 2).proposals], [[0, 2], [1]])

    def test_a_second_run_does_not_ask_the_model_again_and_keeps_decisions(self) -> None:
        first, second = self.find(0, 1).proposals
        self.decide(second, "reject")
        self.decide(first, name="Jacket")
        again = self.find(0, 1)
        self.assertEqual(self.asked, [])
        self.assertEqual(sorted(item.status for item in again.proposals), ["accepted", "rejected"])
        self.assertEqual({item.status for item in self.decide(second, "reopen").proposals}, {"accepted", "open"})

    def test_a_film_without_coloured_stills_says_what_to_do(self) -> None:
        for path in self.dir.glob("colour*.png"):
            path.unlink()
        with self.assertRaisesRegex(ValueError, "Colour the stills first"):
            self.find(0)

    def test_nothing_reaches_the_color_bible_before_a_decision(self) -> None:
        self.find(0, 1)
        self.assertEqual(self.assigned(), [])
        with ColorBibleService(db_path=self.db) as service:
            self.assertEqual((service.list_objects("film"), service.list_references("film")), ([], []))


class OneShotFilm(Film):
    """A single scene takes the same way as a whole film."""

    SETUPS, LEFTS, COLOURS = (1,), (60,), (RED,)

    def test_from_one_still_to_a_mask_for_every_frame(self) -> None:
        [proposal] = self.find(0).proposals
        self.decide(proposal, name="Jacket")
        self.assertEqual(self.masks(), 0)
        archive = ShotMaskArchive.load_npz(self.dir / "masks" / "film_0.masks.npz")
        self.assertEqual(archive.frame_count, SHOT)
        for frame in range(SHOT):
            self.assertGreater(overlap(archive.get_mask(frame, 1), self.truth(0, frame)), 0.85, frame)


class DecideTests(Film):
    def test_accepted_colour_reaches_every_ticked_shot(self) -> None:
        self.assertEqual(self.colour("masks").count("Colorize segment"), 3)
        [proposal] = self.find(0).proposals
        self.decide(proposal, name="Jacket", colour_shot=0)
        self.assertEqual(self.assigned(), [0, 2])
        self.assertEqual(self.masks(), 0)
        self.assertEqual(autofill.load(autofill.workspace(self.settings)).jobs, [])
        # Only the shots with the jacket are coloured again, even if the masks' folder is called something else now.
        log = self.colour("./masks")
        self.assertEqual((log.count("Colorize segment"), log.count("Reuse colorized segment 2/3")), (2, 1), log)
        capture = cv2.VideoCapture(str(self.dir / "out.mkv"))
        frames = []
        while (read := capture.read())[0]:
            frames.append(read[1].astype(int))
        for shot, red in ((0, True), (1, False), (2, True)):
            jacket = frames[shot * SHOT + 4][self.truth(shot, 4) > 0].mean(axis=0)
            self.assertEqual(jacket[2] - jacket[0] > 25, red, (shot, jacket))

    def colour(self, masks: str) -> str:
        argv = [
            "colorize_video.py", "--manifest", str(self.manifest), "--method", "osi_masked_lab", "--output", str(self.dir / "out.mkv"), "--film-id", "film",
            "--masks-dir", f"{self.dir}/{masks}", "--color-bible-db", str(self.db), "--compliance-output-dir", "",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(colorize_video, "ROOT", self.dir), redirect_stdout(io.StringIO()) as log:
            self.assertEqual(colorize_video.main(), 0)
        return log.getvalue()

    def test_unticked_shots_stay_out(self) -> None:
        [proposal] = self.find(0).proposals
        content = self.decide(proposal, name="Jacket", shots=[2])
        self.assertEqual(self.assigned(), [2])
        self.assertEqual([job.shot for job in content.jobs], [2])

    def test_a_colour_decided_in_another_film_can_be_taken_over(self) -> None:
        still = self.dir / "other.png"
        cv2.imwrite(str(still), np.full((16, 16, 3), (60, 60, 190), dtype=np.uint8))
        with ColorBibleService(db_path=self.db) as service:
            service.create_film("clip_b", "Clip B", "clip_b.mkv")
            coat = service.create_object("clip_b", "other", "Coat").object_id
            service.register_reference_image("clip_b", "object", coat, keyframe_path=still, auto_approve=True, approved_by="colorist")
            [known] = autofill.colours_of_other_films(autofill.workspace(self.settings), service)
        self.assertEqual((known["name"], known["film"], known["colour"]), ("Coat", "Clip B", "#be3c3c"))
        [proposal] = self.find(0).proposals
        self.decide(proposal, name="Coat", colour_from=known["ref"])
        with ColorBibleService(db_path=self.db) as service:
            [reference] = service.list_approved_references("film")
            self.assertEqual(len(service.list_objects("clip_b")), 1)
        self.assertEqual(Path(reference.source_keyframe_path).name, "other.png")

    def test_the_same_name_joins_the_entry_and_keeps_its_colour(self) -> None:
        first, second = self.find(0, 1).proposals
        content = self.decide(first, name="Jacket", colour="#be3c3c")
        with ColorBibleService(db_path=self.db) as service:
            [known] = autofill.decided_here(autofill.workspace(self.settings), service, content.proposals)
        best = next(shot for shot in first.shots if shot.shot == first.best_shot)
        self.assertEqual((known["name"], known["colour"], known["picture"], known["shots"]), ("Jacket", "#be3c3c", best.crop, [shot.shot for shot in first.shots]))
        content = self.decide(second, name=" jacket ")
        self.assertEqual(self.assigned(), [0, 1, 2])
        with ColorBibleService(db_path=self.db) as service:
            [known] = autofill.decided_here(autofill.workspace(self.settings), service, content.proposals)
            self.assertEqual((known["colour"], known["shots"]), ("#be3c3c", [0, 1, 2]))
            [reference] = service.list_approved_references("film")
        self.assertGreater(json.loads(reference.lab_stats_json)["a"][2], 40)

    def test_an_accepted_proposal_can_be_taken_back(self) -> None:
        first, second = self.find(0, 1).proposals
        self.decide(first, name="Jacket")
        self.decide(second, name="Jacket")
        content = self.decide(second, "reopen")
        self.assertEqual((self.assigned(), sorted(job.shot for job in content.jobs)), ([0, 2], [0, 2]))
        content = self.decide(first, "reopen")
        self.assertEqual((content.jobs, {item.status for item in content.proposals}), ([], {"open"}))
        with ColorBibleService(db_path=self.db) as service:
            self.assertEqual((service.list_objects("film"), service.list_references("film")), ([], []))
        self.decide(first, name="Coat")
        self.assertEqual(self.assigned("Coat"), [0, 2])

    def test_mistakes_are_named_and_change_nothing(self) -> None:
        [proposal] = self.find(0).proposals
        for options, message in (({}, "Give the object a name"), ({"name": "x", "shots": []}, "Tick at least one"),
                                 ({"name": "x", "colour": "reddish"}, "not a colour")):
            with self.assertRaisesRegex(ValueError, message):
                self.decide(proposal, **options)
        self.assertEqual(self.find(0).proposals[0].status, "open")


class SeenTests(Film):
    descriptions = ("A man leans on a fence.", "The dog sits next to a wooden fence.", "There is a dog, and the road is empty.")

    def test_a_thing_is_looked_for_only_where_the_description_names_it(self) -> None:
        """Asked for something that a still does not show, the model marks something else."""
        def search(*labels: str) -> list[list[str]]:
            autofill.find_objects(self.settings, labels=labels, recognise=self.recognise(), say=lambda _text: None)
            return self.looked_for

        self.assertEqual(search("*", "clothes"), [["clothes", "fence"], ["clothes", "fence", "dog"], ["clothes", "dog"]])
        kept = autofill.load(autofill.workspace(self.settings))
        self.assertEqual((kept.labels, [(item["word"], item["stills"]) for item in kept.seen if item["chosen"]]),
                         ("*, clothes", [("fence", [0, 1]), ("dog", [1, 2])]))
        self.assertEqual(search("*", "-dog", "piano"), [["piano", "fence"], ["piano", "fence"], ["piano"]])
        self.assertEqual(search("dog"), [["dog"], ["dog"]])
        self.assertEqual(search("dog"), [])  # what is known is not asked again


class ThingsInFilmTests(unittest.TestCase):
    def test_things_are_read_from_a_description(self) -> None:
        self.assertEqual(things_named(
            "The image is a black and white photograph of a man standing in front of a wooden fence. He is wearing a hat and holding two large buckets"
            " in his left hand. In the background, there are trees, several benches and a brick building. The sky is overcast and dramatic."
        ), ["fence", "hat", "bucket", "tree", "bench", "brick building", "sky"])

    def test_the_most_frequent_things_of_a_film_are_chosen(self) -> None:
        texts = ["There is a ship and a goat."] + ["There is a ship, a shirt and a sidewalk."] * 3 + ["A dog and a boat."] * 2
        found = {item.word: (len(item.stills), item.chosen) for item in things_in_film(dict(enumerate(texts)))}
        # The goat was named only once; clothes are found with their persons, and nobody decides on the ground.
        self.assertEqual(found, {"boat": (6, True), "shirt": (3, False), "sidewalk": (3, False), "dog": (2, True)})


class UsualColourTests(unittest.TestCase):
    def usual(self, label: str, lab: list[float], entity: str = "") -> dict | None:
        shot = autofill.ProposalShot(0, 0, "m", "s", "c", lab, "#000000", "recognised")
        return autofill_api._usual_colour(autofill.Proposal("a", label, [shot], 0, 0.0, 1.0, entity_id=entity))

    def test_a_brown_tree_is_offered_green_first_and_a_green_one_stays(self) -> None:
        brown, green = self.usual("tree", [40, 10, 25]), self.usual("Tree", [45, -11, 22])
        self.assertEqual((brown["first"], green["first"], brown["colour"]), (True, False, "#5f7044"))
        self.assertIsNone(self.usual("fence", [40, 10, 25]))
        self.assertIsNone(self.usual("tree", [40, 10, 25], entity="obj_tree"))  # somebody has decided already


class MaskTests(Film):
    def test_a_second_object_does_not_replace_the_first(self) -> None:
        [proposal] = self.find(0).proposals
        self.decide(proposal, name="Jacket", shots=[0])
        path = self.dir / "masks" / "film_0.masks.npz"
        path.parent.mkdir()
        hat = ShotMaskArchive("film_0", SHOT, HEIGHT, WIDTH, [MaskObjectMetadata(1, "Hat", "object", "obj_hat")])
        for frame in range(SHOT):
            hat.set_mask(frame, 1, area(10, 5))
        hat.save_npz(path)
        self.assertEqual(self.masks(), 0)
        self.assertEqual({item.name for item in ShotMaskArchive.load_npz(path).objects}, {"Hat", "Jacket"})

    def test_a_mask_that_fails_is_reported_and_the_others_are_made(self) -> None:
        [proposal] = self.find(0).proposals
        self.decide(proposal, name="Jacket")

        def track(**call):
            if call["shot_id"].endswith("0"):
                raise RuntimeError("out of memory")
            return ShotMaskArchive("x", SHOT, HEIGHT, WIDTH, [MaskObjectMetadata(1, "Jacket", "object")]).save_npz(call["output_npz_path"])

        self.assertEqual(autofill.make_masks(self.settings, track=track, say=lambda _text: None), 1)
        [job] = autofill.load(autofill.workspace(self.settings)).jobs
        self.assertEqual((job.shot, job.error), (0, "out of memory"))


class MatcherTests(Film):
    def test_another_place_is_not_found(self) -> None:
        self.assertIsNone(StillMatcher().find(self.dir / "grey0.png", area(5, 5), self.dir / "grey1.png"))


class _Request(Handler):
    def __init__(self, path: str, body: dict) -> None:
        self.path, self.body, self.answer = path, body, {}
        self.headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}

    def read_json(self) -> dict:
        return self.body

    def send_json(self, value: dict, status: int = 200) -> None:
        self.answer = value


class PageTests(Film):
    def setUp(self) -> None:
        super().setUp()
        self.app = mock.MagicMock(log=[], settings=self.settings, process=None)
        self.app.start_background_command.return_value = (True, "Started")
        patched = mock.patch.object(state, "APP", self.app)
        patched.start()
        self.addCleanup(patched.stop)

    def post(self, route: str, /, **body) -> dict:
        request = _Request(f"/api/color-bible/{route}", body)
        request.do_POST()
        return request.answer

    def test_page_shows_proposals_and_passes_the_decision_on(self) -> None:
        self.find(0)
        request = _Request("/api/color-bible/autofill", {})
        request.do_GET()
        shown = request.answer
        self.assertTrue(shown["ok"] and shown["ready"], shown)
        self.assertEqual((shown["shot_count"], len(shown["stills"]), len(shown["proposals"])), (3, 3, 1))
        answer = self.post("autofill/decide", id=shown["proposals"][0]["id"], action="accept", name="Jacket", shots=[0, 2], colour_shot=None)
        self.assertEqual((answer["ok"], answer["entries"], len(answer["jobs"])), (True, ["Jacket"], 2))

    def test_a_drawn_object_is_stored_and_looked_for(self) -> None:
        drawing = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        drawing[self.truth(0) > 0] = (73, 92, 224, 156)
        image = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", drawing)[1].tobytes()).decode()
        self.assertTrue(self.post("autofill/draw", shot=0, name="Red  jacket", image=image)["ok"])
        command = self.app.start_background_command.call_args.args[1]
        self.assertEqual(command[-2:], ["find", "--drawn=Red jacket"])
        [proposal] = autofill.find_objects(self.settings, drawn_only="Red jacket", say=lambda _text: None).proposals
        self.assertEqual((proposal.name, [item.shot for item in proposal.shots]), ("Red jacket", [0, 2]))

    def test_an_entry_without_a_costume_can_be_filled_by_hand(self) -> None:
        """The page sends null for the costume; that used to be stored as the word "None"."""
        entry = self.post("object", film_id="film", kind="prop", name="Hat")["object"]["object_id"]
        with mock.patch("ai_remaster_gui.http_handler.resolve_served", return_value=self.dir / "colour0.png"), \
                mock.patch("ai_remaster_gui.http_handler.served_source_paths", return_value=[]):
            answer = self.post("reference", film_id="film", entity_type="object", entity_id=entry, variant_id=None,
                               keyframe_path="colour0.png", mask_uri=None, source_shot_id=None, auto_approve=True)
        self.assertTrue(answer["ok"], answer)
        self.assertTrue(self.post("assign-ranges", film_id="film", entity_type="object", entity_id=entry, variant_id=None, ranges="1-2")["ok"])
        self.assertEqual(self.assigned("Hat"), [1, 2])


class RecognitionTests(unittest.TestCase):
    """One man at 50..150 x 10..90 in a picture of 200 x 100, answered by a stand-in for Florence-2."""

    PERSON = [35, 0, 75, 0, 105, 35, 105, 88, 62, 88, 57, 76, 53, 76, 48, 88, 5, 88, 5, 35]

    def florence(self, **outlines: list[int]) -> image_segmenters.Florence2ImageSegmenter:
        backend = image_segmenters.Florence2ImageSegmenter(runner={"processor": None, "model": None})
        shapes = {"head": [40, 0, 70, 0, 70, 33, 40, 33], "hands": [5, 60, 20, 60, 20, 75, 5, 75], "person": self.PERSON, "place": self.PERSON, **outlines}
        boxes = {"clothing": [[5, 30, 105, 88]], "human face": [[45, 5, 65, 30]], "human head": [[40, 0, 70, 33]], "human hand": [[5, 60, 20, 75]]}

        def answers(questions, beams=1):
            self.asked += [text for _image, _task, text in questions]
            return [{task: {"labels": ["man", "chair"], "bboxes": [[50, 10, 150, 90], [0, 0, 40, 40]]} if task == "<OD>"
                     else {"bboxes": boxes[text]} if task == "<OPEN_VOCABULARY_DETECTION>"
                     else {"polygons": [[shapes["place" if text.startswith("<loc") else text]]], "labels": [""]}} for _image, task, text in questions]

        self.asked: list[str] = []
        backend._answers = answers
        return backend

    def clothes(self, **outlines: list[int]) -> list[tuple[str, np.ndarray]]:
        return self.florence(**outlines).find_objects(np.zeros((100, 200, 3), dtype=np.uint8), ["clothes"])

    def assert_only_clothes(self, mask: np.ndarray) -> None:
        self.assertEqual([bool(mask[y, x]) for x, y in ((100, 70), (100, 30), (55, 73), (20, 20))], [True, False, False, False])

    def test_clothes_are_the_person_without_head_and_hands(self) -> None:
        [(word, mask)] = self.clothes()
        self.assertEqual((word, len(self.asked)), ("clothes", 6))  # not the slow one that is needed only if the first outline fails
        self.assert_only_clothes(mask)

    def test_an_outline_beside_the_clothes_is_no_find(self) -> None:
        beside = [80, 0, 109, 0, 109, 40, 80, 40]
        self.assertEqual(self.clothes(person=beside, place=beside), [])

    def test_a_rectangle_and_a_strip_are_no_outlines(self) -> None:
        """That is what the model answers now and then for a blurred person or one behind somebody else."""
        rectangle, strip = [5, 0, 105, 0, 105, 88, 5, 88], [90, 0, 98, 0, 98, 88, 90, 88]
        self.assert_only_clothes(self.clothes(person=rectangle)[0][1])  # the second question helps
        self.assertEqual(self.clothes(person=rectangle, place=rectangle), [])
        for mask, shape in ((rectangle, False), (strip, False), (self.PERSON, True)):
            self.assertEqual(image_segmenters._is_a_shape(image_segmenters._filled([[mask]], (100, 200))), shape)
        self.assertFalse(image_segmenters._is_a_shape(np.zeros((10, 10), np.uint8)))

    def test_the_background_is_not_taken_for_the_person(self) -> None:
        """Asked for the outline at a place, the model may mark what is behind the person."""
        behind = [0, 0, 109, 0, 109, 88, 72, 88, 72, 2, 38, 2, 38, 88, 0, 88]
        self.assert_only_clothes(self.clothes(place=behind)[0][1])
        self.assert_only_clothes(self.clothes(person=behind)[0][1])
        self.assertEqual(self.clothes(person=behind, place=behind), [])

    def test_a_door_in_a_house_is_a_thing_of_its_own(self) -> None:
        house, building = [10, 10, 190, 10, 190, 90, 10, 90], [12, 10, 190, 10, 190, 90, 12, 90]
        backend = self.florence(house=house, building=building, door=[80, 50, 100, 50, 100, 90, 80, 90])
        found = backend.find_objects(np.zeros((100, 200, 3), dtype=np.uint8), ["house", "door", "building"])
        self.assertEqual([word for word, _mask in found], ["house", "door"])  # "building" is the house once more

    def stills(self) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Run both steps on two stills as the program does; returns the jobs and the written lists."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        jobs = [{"image": str(Path(folder.name) / f"{name}.png"), "output": str(Path(folder.name) / f"{name}.json")} for name in "ab"]
        for job in jobs:
            Image.new("RGB", (200, 100)).save(job["image"])
        with redirect_stdout(io.StringIO()):
            image_segmenters.find_objects_in_stills(jobs, ["clothes"])
        return jobs, [json.loads(Path(job["output"]).read_text(encoding="utf-8")) for job in jobs]

    def with_sam(self, predictor) -> None:
        """Both models installed; the registry hands out the stand-ins."""
        registry = image_segmenters.DEFAULT_IMAGE_SEGMENTER_REGISTRY
        models = {"florence2": self.florence, "sam21_image": lambda: image_segmenters.SAM21ImageSegmenter(predictor=predictor)}
        for target, name, value in (
            (registry, "availability_info", lambda name, **_options: {"available": True}), (image_segmenters, "_module_available", lambda _names: True),
            (registry, "create", lambda name, **_options: models[name]()),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_sam_draws_the_outlines_at_the_places_that_were_found(self) -> None:
        predictor = mock.Mock()

        def predict(box, multimask_output):
            mask = np.zeros((1, 100, 200), dtype=np.float32)
            x1, y1, x2, y2 = (int(value) for value in box)
            mask[0, y1 + 2:y2 - 2, x1 + 2:x2 - 2] = 1
            return mask, np.ones(1), None

        predictor.predict.side_effect = predict
        self.with_sam(predictor)
        jobs, lists = self.stills()
        self.assertEqual((predictor.set_image.call_count, [len(entries) for entries in lists]), (2, [1, 1]))
        self.assertNotIn("person", self.asked)  # the slow questions for outlines are not asked
        self.assert_only_clothes(np.array(Image.open(Path(jobs[0]["output"]).with_name(lists[0][0]["file"]))))
        self.assertEqual(list(Path(jobs[0]["output"]).parent.glob("*.places")), [])

    def test_a_large_hand_is_part_of_the_clothes(self) -> None:
        backend = self.florence()
        plain = backend._answers

        def answers(questions, beams=1):
            replies = plain(questions, beams)
            for (_image, task, text), reply in zip(questions, replies):
                if text == "human hand":
                    reply[task] = {"bboxes": [[5, 60, 20, 75], [5, 35, 60, 80]]}
            return replies

        backend._answers = answers
        [place] = backend.find_places(np.zeros((100, 200, 3), dtype=np.uint8), ["clothes"])
        self.assertEqual((place["box"], len(place["without"])), ([50.0, 10.0, 150.0, 90.0], 3))

    def test_several_questions_about_a_picture_look_at_it_only_once(self) -> None:
        torch = __import__("torch")
        seen = []

        def look(pictures, **_options):
            seen.append(len(pictures))
            return pictures * 2

        once = image_segmenters._once_per_picture(look)
        first, second = torch.zeros(3, 4, 4), torch.ones(3, 4, 4)
        for asked in ([second] * 6, [first, second, first], [first]):
            torch.testing.assert_close(once(torch.stack(asked)), torch.stack(asked) * 2)
        self.assertEqual(seen, [1, 3, 1])

    def test_without_a_working_sam_the_first_model_draws_the_outlines(self) -> None:
        predictor = mock.Mock()
        predictor.set_image.side_effect = RuntimeError("no memory")
        self.with_sam(predictor)
        jobs, lists = self.stills()
        self.assert_only_clothes(np.array(Image.open(Path(jobs[1]["output"]).with_name(lists[1][0]["file"]))))


if __name__ == "__main__":
    unittest.main()
