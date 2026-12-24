"""Shot boundaries must sit exactly on hard cuts and still catch real dissolves."""
from __future__ import annotations

import csv
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_references as shots  # noqa: E402
from common import find_ffmpeg  # noqa: E402
from reference_sets import additional_references, append_reference_item  # noqa: E402

FPS = 24.0
ARGS = SimpleNamespace(
    shot_threshold=0.075, dynamic_threshold_scale=2.4, peak_margin=0.01,
    anchor_threshold=0.50, anchor_min_seconds=8.0, anchor_adjacent_floor=0.004,
    dissolve_threshold=0.20, dissolve_window_seconds=1.5, dissolve_min_gap_seconds=4.0,
    boundary_dedupe_seconds=1.5, min_shot_seconds=1.0, fade_black_ratio=0.72, fade_luma=18.0,
)


def scene(seed: int) -> np.ndarray:
    """A textured still with its own layout and brightness, wider than the frame so it can pan."""
    rng = np.random.default_rng(seed)
    small = rng.integers(20 + 25 * (seed % 3), 150 + 35 * (seed % 3), (9, 24), dtype=np.uint8)
    grey = cv2.resize(small, (480, 180), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def pan(image: np.ndarray, frames: int) -> list[np.ndarray]:
    return [image[:, offset // 2:offset // 2 + 320] for offset in range(frames)]


def boundaries(frames: list[np.ndarray]) -> list[int]:
    samples = [shots.analyze_frame(frame, index, FPS) for index, frame in enumerate(frames)]
    info = SimpleNamespace(fps=FPS, frame_count=len(frames))
    return [shot.start_frame for shot in shots.detect_shots(samples, info, ARGS)][1:]


class ShotDetectionTests(unittest.TestCase):
    def test_hard_cut_is_not_pre_empted_by_the_dissolve_detector(self) -> None:
        # More than dissolve_min_gap_seconds into a shot, the dissolve score is allowed to fire
        # and starts rising a full window (36 frames) before each of these cuts.
        lengths = [150, 130, 200, 140]
        frames = [frame for seed, length in enumerate(lengths) for frame in pan(scene(seed), length)]
        self.assertEqual(boundaries(frames), [150, 280, 480])

    def test_a_jump_at_the_very_last_picture_is_no_scene_of_its_own(self) -> None:
        self.assertEqual(boundaries(pan(scene(0), 11) + pan(scene(1), 1)), [])
        self.assertEqual(boundaries(pan(scene(0), 60) + pan(scene(1), 8) + pan(scene(2), 1)), [60])

    def test_real_dissolve_is_still_detected_inside_the_blend(self) -> None:
        first, second = pan(scene(0), 180), pan(scene(1), 180)
        blend = 24
        mixed = [
            cv2.addWeighted(a, 1 - (step + 1) / (blend + 1), b, (step + 1) / (blend + 1), 0)
            for step, (a, b) in enumerate(zip(first[-blend:], second[:blend]))
        ]
        found = boundaries(first[:-blend] + mixed + second[blend:])
        self.assertEqual(len(found), 1, found)
        self.assertTrue(156 - 12 <= found[0] <= 180 + 12, found)

    def test_continuous_shot_has_no_boundary(self) -> None:
        self.assertEqual(boundaries(pan(scene(2), 300)), [])

    def test_a_short_shot_between_two_hard_cuts_is_kept(self) -> None:
        frames = [*pan(scene(0), 60), *pan(scene(1), 12), *pan(scene(2), 60)]
        self.assertEqual(boundaries(frames), [60, 72])

    def test_a_flash_of_light_does_not_add_short_shots(self) -> None:
        frames = [*pan(scene(0), 60), *pan(scene(1), 60)]
        for index in (*range(68, 71), *range(75, 83)):
            frames[index] = cv2.convertScaleAbs(frames[index], alpha=0.5, beta=125)
        self.assertEqual(boundaries(frames), [60])


    def test_short_shots_are_found_between_black_bars_too(self) -> None:
        """Bars make any two pictures alike. Real scenes also have large plain walls, which random texture lacks."""
        def boxed(seed: int, length: int) -> list[np.ndarray]:
            wall = np.full((180, 480, 3), 70 + 50 * (seed % 3), np.uint8)
            wall[60:140, 50 + 40 * seed:120 + 40 * seed] = scene(seed)[60:140, 40:110]
            frames = [np.zeros((180, 320, 3), np.uint8) for _ in range(length)]
            for frame, picture in zip(frames, pan(wall, length)):
                frame[:, 40:280] = picture[:, 40:280]
            return frames
        frames = [frame for seed, length in enumerate((60, 14, 60, 12, 60)) for frame in boxed(seed, length)]
        self.assertEqual(boundaries(frames), [60, 74, 134, 146])

    def test_black_bars_make_no_fade(self) -> None:
        samples = [shots.analyze_frame(np.pad(frame, ((0, 0), (160, 160), (0, 0))), index, FPS) for index, frame in enumerate(pan(scene(0), 3))]
        self.assertGreater(samples[0].black_ratio, 0.4)
        inside = shots.without_bars(samples)
        self.assertLess(inside[0].black_ratio, 0.01)
        self.assertEqual([sample.frame for sample in inside], [0, 1, 2])

    def test_the_cut_after_a_dim_title_sits_on_the_cut(self) -> None:
        """A title that flickers around the darkness of a fade ends with the cut, not with its last flicker."""
        def title(luma: int) -> np.ndarray:
            frame = np.full((180, 320, 3), luma, np.uint8)
            cv2.putText(frame, "I bought a Ford", (60, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
            return frame
        for length in (45, 14):
            with self.subTest(title=length):
                frames = [*pan(scene(0), 60), *[title(9)] * (length - 2), *[title(19)] * 2, *pan(scene(2), 60)]
                self.assertEqual(boundaries(frames), [60, 60 + length])


    def test_a_flickering_film_is_not_cut_to_pieces(self) -> None:
        """An old film of 1920 was found to have 415 scenes instead of 71: every flash after more than a second was one."""
        frames = [*pan(scene(0), 200), *pan(scene(1), 200)]
        for index in (40, 41, 90, 130, 131, 132, 250, 300, 301, 350):
            frames[index] = cv2.convertScaleAbs(frames[index], alpha=0.5, beta=125)
        self.assertEqual(boundaries(frames), [200])

    def test_a_single_bad_picture_is_no_cut(self) -> None:
        frames = pan(scene(0), 200)
        frames[60] = scene(1)[:, :320]
        frames[120] = np.full_like(frames[0], 250)
        self.assertEqual(boundaries(frames), [])

    def test_a_cut_with_a_picture_mixed_from_both_shots_is_found(self) -> None:
        for share in (0.35, 0.5, 0.65):
            with self.subTest(share=share):
                first, second = pan(scene(0), 100), pan(scene(1), 100)
                mixed = cv2.addWeighted(first[-1], share, second[0], 1 - share, 0)
                found = boundaries([*first, mixed, *second])
                self.assertEqual(len(found), 1)
                self.assertIn(found[0], (100, 101))


class ShotListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="arp-shots-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def film(self, name: str, *seeds: int) -> Path:
        path = self.dir / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (320, 180))
        for seed in seeds:
            for frame in pan(scene(seed), 30):
                writer.write(frame)
        writer.release()
        return path

    def detect(self, film: Path) -> list[dict[str, str]]:
        manifest = self.dir / f"{film.stem}.csv"
        argv = ["generate_references.py", "--source-video", str(film), "--output-manifest", str(manifest),
                "--reference-root", str(self.dir / "grey"), "--color-reference-root", str(self.dir / "colour")]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            self.assertEqual(shots.main(), 0)
        return shots.read_manifest(manifest)[2]

    def test_a_still_taken_over_from_another_film_is_a_copy(self) -> None:
        theirs = Path(self.detect(self.film("first.avi", 0, 1))[0]["color_reference"])
        theirs.parent.mkdir(parents=True)
        theirs.write_bytes(b"coloured by hand")
        ours = Path(self.detect(self.film("second.avi", 0, 2))[0]["color_reference"])
        self.assertEqual((theirs.parent, ours.parent), (self.dir / "colour" / "first", self.dir / "colour" / "second"))
        self.assertEqual(ours.read_bytes(), b"coloured by hand")
        ours.write_bytes(b"new")
        self.assertEqual(theirs.read_bytes(), b"coloured by hand")

    def test_sound_that_goes_on_longer_adds_no_picture(self) -> None:
        film = self.dir / "film.mkv"
        subprocess.run([
            find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24:duration=2", "-f", "lavfi", "-i", "sine=duration=2.08",
            "-c:v", "ffv1", "-c:a", "flac", str(film),
        ], check=True)
        self.assertEqual(shots.probe_video(film).frame_count, 48)
        self.detect(film)
        manifest = self.dir / "film.csv"
        written = manifest.read_text(encoding="utf-8")
        self.assertEqual([row["end_frame"] for row in csv.DictReader(written.splitlines()[1:])], ["48"])
        # Lists from before counted the sound as well. Their edits stay.
        source, _fields, rows = shots.read_manifest(manifest)
        rows[-1]["end_frame"] = "50"
        args = SimpleNamespace(**{name: None for name in shots.DETECTION_ARGS})
        with mock.patch.object(shots, "read_manifest", return_value=(source, [], rows)), mock.patch.object(shots, "signature_path", return_value=self.dir / "none"):
            self.assertTrue(shots.cuts_still_fit(manifest, film, shots.probe_video(film), args))
            rows[-1]["end_frame"] = "47"
            self.assertFalse(shots.cuts_still_fit(manifest, film, shots.probe_video(film), args))

    def test_the_list_stays_when_single_scenes_of_the_film_are_exchanged(self) -> None:
        film = self.film("film.avi", 1, 2)
        self.detect(film)
        manifest = self.dir / "film.csv"
        manifest.write_text(manifest.read_text(encoding="utf-8").replace(",,false,", ",a red coat,false,"), encoding="utf-8")
        # The second scene looks quite different now, but every picture is where it was.
        exchanged = self.dir / "intermediate" / "scenes" / "0123" / "film.avi"
        exchanged.parent.mkdir(parents=True)
        shutil.move(self.film("other.avi", 1, 5), exchanged)
        with mock.patch.object(shots, "ROOT", self.dir):
            for video in (exchanged, film):
                rows = self.detect(video)
                self.assertEqual([row["prompt"] for row in rows], ["a red coat"] * 2)
                self.assertEqual(Path(manifest.read_text(encoding="utf-8").splitlines()[0].partition("=")[2]), video.resolve())
        self.assertFalse(shots.same_film(film, self.dir / "elsewhere" / "film.avi"))

    def test_further_stills_of_a_shot_are_refreshed_and_not_swept_away(self) -> None:
        film = self.film("film.avi", 0, 1)
        manifest = self.dir / "film.csv"
        self.detect(film)
        source, fields, rows = shots.read_manifest(manifest)
        extra = Path(rows[1]["source_reference"]).with_name("cut_0001_0.00.02.000.png")
        append_reference_item(rows[1], {"selected_frame": "48", "source_reference": str(extra), "color_reference": "c.png"})
        from ai_remaster_gui.manifests import write_manifest_details

        write_manifest_details(manifest, source, [*fields, "additional_references"], rows)
        extra.write_bytes(b"old picture")
        self.film("film.avi", 0, 2)  # the same cut, another picture
        rows = self.detect(film)
        self.assertEqual(additional_references(rows[1])[0]["selected_frame"], "48")
        still = cv2.imread(str(extra), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(still)
        self.assertLess(cv2.absdiff(still, cv2.cvtColor(pan(scene(2), 30)[18], cv2.COLOR_BGR2GRAY)).mean(), 2)


if __name__ == "__main__":
    unittest.main()
