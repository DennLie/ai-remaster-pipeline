"""From a Color Bible entry to the coloured shot: every link that used to break silently."""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import colorize_video  # noqa: E402
import qc_color_consistency  # noqa: E402

from ai_remaster_gui import manifests, project_io, references, shot_masks, shot_numbering, state  # noqa: E402
from ai_remaster_gui.color_bible_context import resolve_color_bible_context  # noqa: E402
from ai_remaster_gui.color_bible_db import QCEvent  # noqa: E402
from ai_remaster_gui.color_bible_service import ColorBibleService  # noqa: E402
from ai_remaster_gui.color_bible_targets import resolve_shot_targets  # noqa: E402
from ai_remaster_gui.http_handler import Handler  # noqa: E402
from ai_remaster_gui.rle_masks import MaskObjectMetadata, ShotMaskArchive  # noqa: E402
from ai_remaster_gui.stage_stamps import compute_stamp, without_film  # noqa: E402

WIDTH, HEIGHT, SHOT = 64, 48, 6
BOX = (slice(12, 36), slice(16, 48))


def box_mask() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[BOX] = 255
    return mask


def archive(count: int = SHOT, **metadata: str) -> ShotMaskArchive:
    result = ShotMaskArchive("shot", count, HEIGHT, WIDTH, [MaskObjectMetadata(1, metadata.pop("name", "jacket"), "object", **metadata)])
    for frame in range(count):
        result.set_mask(frame, 1, box_mask())
    return result


class Film(unittest.TestCase):
    """A grey film of three shots with grey references, one jacket and a Color Bible."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="arp-chain-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.db = self.dir / "bible.db"
        self.masks = self.dir / "masks"
        self.masks.mkdir()
        self.video = self.dir / "film.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"FFV1"), 24, (WIDTH, HEIGHT))
        for shot in range(3):
            frame = np.full((HEIGHT, WIDTH, 3), 90 + 30 * shot, dtype=np.uint8)
            frame[BOX] = 110 + 20 * shot
            for _ in range(SHOT):
                writer.write(frame)
            cv2.imwrite(str(self.dir / f"ref{shot}.png"), frame)
        writer.release()
        self.write_manifest()
        self.service = ColorBibleService(db_path=self.db)
        self.addCleanup(self.service.close)
        self.service.create_film("film", "Film", source_video=str(self.video))
        self.jacket = self.service.create_object("film", "other", "Red Jacket")

    def write_manifest(self, **columns: list[str]) -> None:
        self.manifest = self.dir / "shots.csv"
        rows = [
            {
                "enabled": "true", "start_frame": str(shot * SHOT), "end_frame": str((shot + 1) * SHOT),
                "selected_frame": str(shot * SHOT + 2), "source_reference": str(self.dir / f"ref{shot}.png"),
                "color_reference": str(self.dir / f"ref{shot}.png"), **{key: values[shot] for key, values in columns.items()},
            }
            for shot in range(3)
        ]
        with self.manifest.open("w", encoding="utf-8", newline="") as handle:
            handle.write(f"# source_video={self.video}\n")
            table = csv.DictWriter(handle, list(rows[0]))
            table.writeheader()
            table.writerows(rows)

    def set_colour(self, rgb: tuple[int, int, int]) -> None:
        still = np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8)
        still[BOX] = rgb
        Image.fromarray(still).save(self.dir / "jacket.png")
        Image.fromarray(box_mask()).save(self.dir / "jacket_mask.png")
        self.service.register_reference_image(
            "film", "object", self.jacket.object_id, keyframe_path=self.dir / "jacket.png",
            mask_uri=self.dir / "jacket_mask.png", auto_approve=True, approved_by="test",
        )

    def render(self, *options: str) -> tuple[str, np.ndarray]:
        output = self.dir / "out.mkv"
        argv = [
            "colorize_video.py", "--manifest", str(self.manifest), "--method", "osi_masked_lab", "--output", str(output),
            "--masks-dir", str(self.masks), "--color-bible-db", str(self.db), "--film-id", "film",
            "--anchor-strength", "1", "--compliance-output-dir", "", *options,
        ]
        log = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(colorize_video, "ROOT", self.dir), redirect_stdout(log):
            self.assertEqual(colorize_video.main(), 0)
        capture = cv2.VideoCapture(str(output))
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame[..., ::-1])
        self.assertEqual(len(frames), 3 * SHOT)
        return log.getvalue(), np.stack(frames)

    @staticmethod
    def redness(frames: np.ndarray, shot: int) -> float:
        area = frames[shot * SHOT + 2][BOX].astype(int)
        return float((area[..., 0] - area[..., 1]).mean())


class ColouringTests(Film):
    def test_new_masks_and_new_colours_reach_a_film_that_was_rendered_before(self) -> None:
        _, before = self.render()
        self.assertLess(abs(self.redness(before, 1)), 6)
        self.assertIn("Reuse colorized video", self.render()[0])

        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1)])
        self.set_colour((190, 60, 60))
        archive(name="red_jacket").save_npz(self.masks / "film_1.masks.npz")
        _, red = self.render()
        self.assertGreater(self.redness(red, 1), 40)
        self.assertLess(abs(self.redness(red, 0)), 6)

        self.set_colour((60, 150, 60))
        _, green = self.render()
        self.assertLess(self.redness(green, 1), -30)
        self.assertIn("Reuse colorized video", self.render()[0])

    def test_quality_check_verdicts_in_the_shot_list_do_not_cause_a_new_render(self) -> None:
        self.render()
        self.write_manifest(qc_status=["pass", "warn", "fail"], qc_delta_e=["1", "5", "20"])
        self.assertIn("Reuse colorized video", self.render()[0])

    def test_a_disabled_shot_does_not_move_masks_and_entries_to_the_next_one(self) -> None:
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(2, 2)])
        self.set_colour((190, 60, 60))
        archive(name="Red Jacket").save_npz(self.masks / "film_2.masks.npz")
        self.write_manifest(enabled=["true", "false", "true"])
        rows = colorize_video.read_manifest(self.manifest)[1]
        self.assertEqual(colorize_video.manifest_shot_numbers(self.manifest, rows), [0, 2])
        _, frames = self.render()
        self.assertLess(abs(self.redness(frames, 0)), 6)
        self.assertGreater(self.redness(frames, 2), 40)

    def tint(self, shot: int, rgb: tuple[int, int, int], extra_name: str = "") -> str:
        """Colour still of a shot with a jacket in this colour."""
        path = self.dir / f"colour{shot}{extra_name}.png"
        still = cv2.imread(str(self.dir / f"ref{shot}.png"))
        still[BOX] = rgb[::-1]
        cv2.imwrite(str(path), still)
        return str(path)

    def segments(self) -> list[str]:
        return sorted(path.name for path in (self.dir / ".cache/colorized_chunks/osi_masked_lab/film").glob("*.mkv"))

    def test_shots_that_are_switched_off_stay_in_the_film_uncoloured(self) -> None:
        stills = [self.tint(shot, (190, 60, 60)) for shot in range(3)]
        for enabled in (["false", "true", "true"], ["true", "false", "true"], ["true", "true", "false"]):
            with self.subTest(enabled=enabled):
                self.write_manifest(color_reference=stills, enabled=enabled, fade_to_next=["true"] * 3, crossfade_seconds=["0.1"] * 3)
                _, frames = self.render()
                for shot in range(3):
                    redness = self.redness(frames, shot)
                    self.assertGreater(redness, 40) if enabled[shot] == "true" else self.assertLess(abs(redness), 6)
                    self.assertAlmostEqual(float(frames[shot * SHOT + 2][0, 0].mean()), 90 + 30 * shot, delta=6)

    def test_a_shot_without_a_colour_still_is_named_before_any_work(self) -> None:
        missing = str(self.dir / "never_made.png")
        self.write_manifest(color_reference=[str(self.dir / "ref0.png"), missing, ""], qc_status=["", "", "needs_review"])
        with self.assertRaisesRegex(RuntimeError, r"shot 2, frame 8 \(.*never_made.png\); shot 3, frame 14 \(waits for review\)"):
            self.render()
        self.assertEqual(self.segments(), [])

    def test_a_run_for_chosen_shots_does_not_pass_off_the_others_as_current(self) -> None:
        self.render()
        self.write_manifest(color_reference=[self.tint(shot, (190, 60, 60)) for shot in range(3)])
        log, frames = self.render("--only-shots", "1")
        self.assertIn("Shots 1, 3 changed since they were coloured", log)
        self.assertGreater(self.redness(frames, 1), 40)
        self.assertLess(abs(self.redness(frames, 0)), 6)
        log, frames = self.render()
        self.assertGreater(self.redness(frames, 0), 40)
        self.assertIn("Reuse colorized segment 2/3", log)
        self.assertIn("Reuse colorized video", self.render()[0])

    def test_several_shots_at_a_time_give_the_same_film(self) -> None:
        self.write_manifest(color_reference=[self.tint(shot, colour) for shot, colour in enumerate([(190, 60, 60), (60, 150, 60), (60, 60, 190)])])
        _, one_by_one = self.render("--workers", "1")
        _, together = self.render("--workers", "3", "--force")
        np.testing.assert_array_equal(one_by_one, together)

    def test_a_shot_that_fails_among_several_is_the_one_that_is_reported(self) -> None:
        self.write_manifest(color_reference=[self.tint(shot, (190, 60, 60)) for shot in range(3)])
        (self.dir / "colour1.png").write_bytes(b"no picture")
        with self.assertRaisesRegex(RuntimeError, "Shot 2: its colour still cannot be read"):
            self.render("--workers", "3")
        self.assertFalse((self.dir / "out.mkv").exists())

    def test_merging_two_shots_leaves_the_clips_of_the_others_alone(self) -> None:
        self.render()
        self.assertEqual(self.segments(), ["segment_000000_000006.mkv", "segment_000006_000012.mkv", "segment_000012_000018.mkv"])
        source, fields, rows = manifests.read_manifest_details(self.manifest)
        rows[0]["end_frame"] = rows.pop(1)["end_frame"]
        manifests.write_manifest_details(self.manifest, source, fields, rows)
        log, _ = self.render()
        self.assertIn("Colorize segment 1/2", log)
        self.assertIn("Reuse colorized segment 2/2", log)

    def test_clips_with_the_shot_number_in_their_name_are_still_used(self) -> None:
        self.render()
        folder = self.dir / ".cache/colorized_chunks/osi_masked_lab/film"
        for path in folder.iterdir():
            path.rename(folder / path.name.replace("segment_", "segment_0007_"))
        (self.dir / "out.mkv").unlink()
        log, _ = self.render()
        self.assertEqual(log.count("Reuse colorized segment"), 3)

    def test_deciding_the_number_of_stills_does_not_cause_a_new_render(self) -> None:
        self.render()
        self.write_manifest(stills_decided_for=["0-6", "6-12", "12-18"])
        self.assertIn("Reuse colorized video", self.render()[0])

    def test_the_shot_before_a_switched_off_one_keeps_its_length_and_its_masks(self) -> None:
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1)])
        self.set_colour((190, 60, 60))
        archive(name="red jacket").save_npz(self.masks / "film_1.masks.npz")
        self.write_manifest(enabled=["true", "true", "false"])
        spans = shot_masks.shot_spans(self.manifest)
        self.assertEqual({number: (span.start, span.count) for number, span in spans.items()}, {0: (0, SHOT), 1: (SHOT, SHOT)})
        self.assertGreater(self.redness(self.render()[1], 1), 40)

    def test_only_the_colours_and_masks_of_this_film_make_a_step_run_again(self) -> None:
        command = [
            "--manifest", str(self.manifest), "--film-id", "film", "--color-bible-db", str(self.db), "--masks-dir", str(self.masks),
        ]

        def stamp() -> str:
            return compute_stamp(command, [str(self.dir / "out.mkv")], "label")

        before = stamp()
        self.assertEqual(before, compute_stamp([*command[:2], *command[4:]], [str(self.dir / "out.mkv")], "label"))
        self.assertEqual(without_film(command), [*command[:2], *command[4:]])
        self.service.create_film("other", "Other")
        self.service.create_object("other", "other", "Coat")
        self.service.record_qc_event(QCEvent(event_id="one", film_id="film", shot_id="film_1", qc_status="fail"))
        archive(name="Coat").save_npz(self.masks / "other_1.masks.npz")
        self.assertEqual(stamp(), before)
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1)])
        self.set_colour((190, 60, 60))
        coloured = stamp()
        self.assertNotEqual(coloured, before)
        archive(name="Red Jacket").save_npz(self.masks / "film_1.masks.npz")
        self.assertNotEqual(stamp(), coloured)

    def test_edits_made_during_the_quality_check_are_kept(self) -> None:
        self.render()
        check = qc_color_consistency.check_shot

        def edit_meanwhile(*args, **kwargs):
            manifests.update_manifest_row(self.manifest, 0, {"prompt": "typed meanwhile"})
            return check(*args, **kwargs)

        argv = ["--manifest", str(self.manifest), "--colorized-video", str(self.dir / "out.mkv"), "--masks-dir", str(self.masks),
                "--film-id", "film", "--color-bible-db", str(self.db), "--update-manifest"]
        with mock.patch.object(qc_color_consistency, "check_shot", edit_meanwhile), redirect_stdout(io.StringIO()):
            qc_color_consistency.main(argv)
        rows = manifests.read_manifest(self.manifest)
        self.assertEqual(rows[0]["prompt"], "typed meanwhile")
        self.assertTrue(all(row["qc_status"] for row in rows))

    def test_masks_of_a_shot_that_changed_length_are_reported_and_left_out(self) -> None:
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1)])
        self.set_colour((190, 60, 60))
        archive(count=SHOT + 3, name="Red Jacket").save_npz(self.masks / "film_1.masks.npz")
        log, frames = self.render()
        self.assertIn("shot 2 has 6 frames, but its masks were made for 9", log)
        self.assertLess(abs(self.redness(frames, 1)), 6)

    def test_masks_without_an_entry_are_named_in_the_log(self) -> None:
        archive(name="hat").save_npz(self.masks / "film_1.masks.npz")
        self.assertIn("Color Bible, shot 2: mask 'hat' belongs to no Color Bible entry", self.render()[0])


class TargetTests(Film):
    def link(self, **metadata: str):
        return resolve_shot_targets(self.service, "film", 1, archive(**metadata).objects)

    def test_only_approved_assignments_and_references_count(self) -> None:
        self.set_colour((190, 60, 60))
        for status in ("draft", "pending_review", "rejected"):
            self.service.assign_entity_ranges("film", "object", self.jacket.object_id, [(1, 1)], approval_status=status)
            self.assertEqual(self.link(name="Red Jacket").by_object, {}, status)
        self.service.assign_entity_ranges("film", "object", self.jacket.object_id, [(1, 1)], approval_status="approved")
        self.assertGreater(self.link(name="Red Jacket").by_object[1].chroma[0], 30)

    def test_links_by_id_and_by_name_in_any_spelling(self) -> None:
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1)])
        self.set_colour((190, 60, 60))
        self.assertIn(1, self.link(name="anything", entity_id=self.jacket.object_id).by_object)
        self.assertIn(1, self.link(name=" red_jacket ").by_object)
        other = self.link(name="Red Jacket", entity_id="someone_else")
        self.assertEqual((other.by_object, other.unlinked_masks, other.entries_without_mask), ({}, ["Red Jacket"], ["Red Jacket"]))

    def test_typed_palette_is_used_until_a_reference_is_approved(self) -> None:
        hat = self.service.create_object("film", "prop", "Hat", palette=["#2040C0"])
        self.service.assign_palette_ranges("film", "object", hat.object_id, [(1, 1)])
        self.assertLess(self.link(name="hat").by_object[1].chroma[1], -30)

    def test_costume_beats_character_and_falls_back_to_it(self) -> None:
        eve = self.service.create_character("film", "Eve")
        costumes = [self.service.create_appearance_variant(eve.character_id, name) for name in ("coat", "dress")]
        still = self.dir / "colour.png"

        def colour(rgb: tuple[int, int, int], variant_id: str | None) -> None:
            Image.new("RGB", (8, 8), rgb).save(still)
            self.service.register_reference_image(
                "film", "character", eve.character_id, keyframe_path=still, variant_id=variant_id, auto_approve=True, approved_by="t",
            )

        for costume in costumes:
            self.service.assign_entity_variant("film", "character", eve.character_id, 1, variant_id=costume.variant_id)
        colour((190, 60, 60), None)
        masks = [
            MaskObjectMetadata(index, "Eve", "character", eve.character_id, costume.variant_id)
            for index, costume in enumerate(costumes, start=1)
        ]
        general = resolve_shot_targets(self.service, "film", 1, masks).anchors()
        self.assertEqual(general[1], general[2])
        colour((60, 60, 190), costumes[1].variant_id)
        chosen = resolve_shot_targets(self.service, "film", 1, masks).anchors()
        self.assertGreater(chosen[1][1], 0)
        self.assertLess(chosen[2][1], -30)

    def test_quality_check_judges_against_the_newest_colour(self) -> None:
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1)])
        self.set_colour((60, 150, 60))
        self.set_colour((190, 60, 60))
        path = self.masks / "film_1.masks.npz"
        archive(name="red jacket").save_npz(path)
        [(name, (a, _b, _light), mask_at)] = qc_color_consistency.objects_of_shot(self.service, "film", 1, SHOT, 0, self.masks)
        self.assertEqual(name, "red jacket")
        self.assertGreater(a, 30)
        self.assertGreater(np.count_nonzero(mask_at(0, HEIGHT, WIDTH)), 0)

    def test_deleting_an_entry_removes_its_colours(self) -> None:
        self.set_colour((190, 60, 60))
        self.service.delete_object(self.jacket.object_id)
        self.assertEqual(self.service.list_references("film"), [])


class DatabaseTests(Film):
    def test_opening_a_project_keeps_other_films_and_newer_entries(self) -> None:
        name = "manifests/color_bible.db"
        target = self.dir / name
        target.parent.mkdir()
        with ColorBibleService(db_path=target) as service:
            service.create_film("old", "Old")
            coat = service.create_object("old", "other", "Coat")
            bundle = self.dir / "project.arpp"
            with zipfile.ZipFile(bundle, "w") as packed:
                packed.writestr(name, project_io.color_bible_snapshot(target))
            service.create_film("new", "New")
            service.create_object("old", "other", "Hat")
            service.delete_object(coat.object_id)
        with mock.patch.object(project_io, "ROOT", self.dir), zipfile.ZipFile(bundle) as packed, redirect_stdout(io.StringIO()):
            project_io.extract_project_assets(packed)
        with ColorBibleService(db_path=target) as service:
            self.assertEqual({film.film_id for film in service.list_films()}, {"old", "new"})
            self.assertEqual({item.name for item in service.list_objects("old")}, {"Coat", "Hat"})
        self.assertEqual([path.name for path in target.parent.iterdir()], ["color_bible.db"])

    def test_the_only_film_is_not_used_for_another_source(self) -> None:
        def film_for(source: str) -> str:
            return resolve_color_bible_context({"global": {"color_bible_db": str(self.db), "source": source}}, self.dir)["film_id"]

        self.assertEqual(film_for(str(self.video)), "film")
        self.assertEqual(film_for("input/another.mkv"), "")


class _Post(Handler):
    def __init__(self, path: str, body: dict) -> None:
        self.path, self.body, self.answer = path, body, {}
        self.headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}

    def read_json(self) -> dict:
        return self.body

    def send_json(self, value: dict, status: int = 200) -> None:
        self.answer = value


class TrackingTests(Film):
    def test_tracking_gets_only_the_shot_and_keeps_objects_apart(self) -> None:
        app = mock.MagicMock(log=[], settings={"global": {"source": str(self.video)}, "colour": {}})
        app.state.return_value = {}
        seen: list[tuple[int, dict]] = []

        def tracker(**call) -> Path:
            capture = cv2.VideoCapture(str(call["frames"]))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            prompt = call["prompts"][1]
            seen.append((count, prompt))
            archive(count, name=prompt["name"], entity_id=prompt["entity_id"]).save_npz(call["output_npz_path"])
            return Path(call["output_npz_path"])

        seed = self.dir / "seed.png"
        Image.fromarray(box_mask()).save(seed)
        target = self.masks / "film_1.masks.npz"
        with (
            mock.patch.object(state, "APP", app), mock.patch("ai_remaster_gui.paths.ROOT", self.dir),
            mock.patch("ai_remaster_gui.shot_masks.ROOT", self.dir),
            mock.patch("ai_remaster_gui.http_handler.served_source_paths", return_value=[self.video, seed]),
            mock.patch("ai_remaster_gui.http_handler.resolve_served", return_value=seed),
            mock.patch("ai_remaster_gui.paths.served_roots", return_value=[self.dir]),
            mock.patch("ai_remaster_gui.sam2_tracker.verify_sam2_installation"),
            mock.patch("ai_remaster_gui.sam2_tracker.run_shot_tracking_pipeline", side_effect=tracker),
        ):
            for entity_id, name in (("obj_a", "Jacket"), ("obj_b", "Hat"), ("obj_a", "Jacket")):
                handler = _Post("/api/sam2-track-shot", {
                    "shot_index": 1, "manifest": str(self.manifest), "seed_mask_path": str(seed), "output_npz_path": str(target),
                    "entity_id": entity_id, "entity_type": "object", "entity_name": name,
                })
                handler.do_POST()
                self.assertTrue(handler.answer.get("ok"), handler.answer)
        self.assertEqual([count for count, _ in seen], [SHOT] * 3)
        self.assertEqual(seen[0][1]["frame_idx"], 2)
        saved = ShotMaskArchive.load_npz(target)
        self.assertEqual({(item.name, item.entity_id) for item in saved.objects}, {("Jacket", "obj_a"), ("Hat", "obj_b")})
        self.assertEqual(saved.stored_mask_count(), 2 * SHOT)
        self.assertEqual(list((self.dir / ".cache" / "shot_clips").iterdir()), [])

    def test_shot_frames_include_the_fade_into_the_shot(self) -> None:
        self.write_manifest(fade_to_next=["true", "false", "false"], crossfade_seconds=["0.1667", "", ""])
        spans = shot_masks.shot_spans(self.manifest)
        self.assertEqual((spans[1].start, spans[1].count, spans[1].local_frame(None)), (4, 8, 4))
        with mock.patch("ai_remaster_gui.shot_masks.ROOT", self.dir), shot_masks.shot_clip(spans[1]) as clip:
            probe = subprocess.run(
                [colorize_video.find_ffmpeg(None), "-i", str(clip), "-map", "0:v", "-f", "null", "-"], capture_output=True, text=True, check=True,
            )
        self.assertIn("frame=    8", probe.stderr)


class ShotNumberTests(Film):
    """Splitting and merging shots must not hand one shot's work to another."""

    def setUp(self) -> None:
        super().setUp()
        self.settings = {"global": {"color_bible_db": str(self.db)}, "colour": {"film_id": "film", "masks_dir": str(self.masks)}}
        self.edits = self.dir / "intermediate" / "outpainted_references_color_edits" / "shots"
        for number, name in ((1, "hat"), (2, "jacket")):
            archive(name=name).save_npz(self.masks / f"film_{number}.masks.npz")
            folder = self.edits / f"shot_{number:04d}"
            folder.mkdir(parents=True)
            (folder / f"edit_{name}.png").touch()
        self.service.assign_palette_ranges("film", "object", self.jacket.object_id, [(1, 1), (2, 2)])
        self.service.sync_manifest("film", self.manifest)
        for target in (mock.patch.object(references, "ROOT", self.dir), mock.patch.object(state, "APP", mock.MagicMock(log=[]))):
            target.start()
            self.addCleanup(target.stop)

    def masks_by_shot(self) -> dict[str, tuple[int, list[str], int]]:
        found = {}
        for path in sorted(self.masks.iterdir()):
            saved = ShotMaskArchive.load_npz(path)
            found[path.name.split(".")[0]] = (saved.frame_count, [item.name for item in saved.objects], saved.stored_mask_count())
        return found

    def ranges(self) -> list[tuple[int, int]]:
        return sorted((item.valid_shot_range_start, item.valid_shot_range_end) for item in self.service.list_assignments("film"))

    def test_split_and_merge_keep_everything_with_its_shot(self) -> None:
        name = str(self.manifest)
        with mock.patch.object(references, "manifest_fps", return_value=24.0):
            shot_numbering.edit_shots(self.settings, name, lambda: references.split_manifest_shot(name, 1), split=1)
            self.assertEqual(self.masks_by_shot(), {"film_1": (3, ["hat"], 3), "film_2": (3, ["hat"], 3), "film_3": (SHOT, ["jacket"], SHOT)})
            self.assertEqual(self.ranges(), [(1, 2), (3, 3)])
            self.assertTrue((self.edits / "shot_0003" / "edit_jacket.png").is_file())
            self.assertEqual([shot.start_frame for shot in self.service.list_shots("film")], [0, 6, 9, 12])

            shot_numbering.edit_shots(self.settings, name, lambda: references.merge_manifest_shots(name, 2), merged=2)
        self.assertEqual(self.masks_by_shot(), {"film_1": (3, ["hat"], 3), "film_2": (9, ["hat", "jacket"], 9)})
        self.assertEqual(self.ranges(), [(1, 2), (2, 2)])
        self.assertTrue((self.edits / "merged_shot_0003" / "edit_jacket.png").is_file())
        self.assertEqual(len(self.service.list_shots("film")), 3)

    def test_moving_a_cut_moves_the_masks_of_the_film_frames(self) -> None:
        name = str(self.manifest)
        with mock.patch.object(references, "manifest_fps", return_value=24.0):
            shot_numbering.edit_shots(self.settings, name, lambda: references.update_shot_boundary(name, 1, "end", 0, 10))
        self.assertEqual(self.masks_by_shot(), {"film_1": (4, ["hat"], 4), "film_2": (8, ["hat", "jacket"], 8)})


if __name__ == "__main__":
    unittest.main()
