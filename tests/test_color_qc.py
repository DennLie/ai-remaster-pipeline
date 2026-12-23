"""The colour difference formula, and the check of a coloured film against its stills and the Color Bible."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

from ai_remaster_gui.color_bible_service import ColorBibleService
from ai_remaster_gui.color_check import check_shot
from ai_remaster_gui.color_qc import ciede2000, compute_cdc
from ai_remaster_gui.manifests import read_manifest
from scripts.qc_color_consistency import main as check_film

# Published Sharma et al. (2005) 34 CIE L*a*b* benchmark test pairs:
# ((L1, a1, b1), (L2, a2, b2), expected_dE00)
SHARMA_2005_TEST_PAIRS: tuple[tuple[tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0010, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
)


class ColourDifferenceTests(unittest.TestCase):
    def test_ciede2000_sharma_benchmark_individual(self) -> None:
        """Verify individual 1D calls against all 34 Sharma et al. (2005) published pairs within 1e-4."""
        for idx, (p1, p2, expected) in enumerate(SHARMA_2005_TEST_PAIRS, 1):
            calculated = ciede2000(p1, p2)
            self.assertIsInstance(calculated, float)
            self.assertAlmostEqual(
                calculated,
                expected,
                delta=1e-4,
                msg=f"Sharma benchmark pair #{idx} failed: got {calculated}, expected {expected}",
            )

    def test_ciede2000_sharma_benchmark_vectorized(self) -> None:
        """Verify batch vectorized CIEDE2000 against all 34 published pairs simultaneously."""
        lab1 = np.array([p[0] for p in SHARMA_2005_TEST_PAIRS], dtype=np.float64)
        lab2 = np.array([p[1] for p in SHARMA_2005_TEST_PAIRS], dtype=np.float64)
        expected = np.array([p[2] for p in SHARMA_2005_TEST_PAIRS], dtype=np.float64)

        calculated = ciede2000(lab1, lab2)
        self.assertIsInstance(calculated, np.ndarray)
        self.assertEqual(calculated.shape, (len(SHARMA_2005_TEST_PAIRS),))

        diff = np.abs(calculated - expected)
        max_diff = float(np.max(diff))
        self.assertLessEqual(max_diff, 1e-4, f"Vectorized max diff {max_diff} exceeded 1e-4 threshold")

    def test_ciede2000_lightness_invariance(self) -> None:
        """Verify normalize_lightness=True isolates chroma drift and eliminates Delta L effect."""
        ref = np.array([50.0, 25.0, 30.0])

        # Test shifting L* by +30 and -30 with identical a*, b*
        test_plus = np.array([80.0, 25.0, 30.0])
        test_minus = np.array([20.0, 25.0, 30.0])

        # When normalize_lightness=False, Delta E must be substantial (> 20.0)
        dE_std_plus = ciede2000(ref, test_plus, normalize_lightness=False)
        dE_std_minus = ciede2000(ref, test_minus, normalize_lightness=False)
        self.assertGreater(dE_std_plus, 20.0)
        self.assertGreater(dE_std_minus, 20.0)

        # When normalize_lightness=True, Delta E must be exactly 0.0
        dE_norm_plus = ciede2000(ref, test_plus, normalize_lightness=True)
        dE_norm_minus = ciede2000(ref, test_minus, normalize_lightness=True)
        self.assertAlmostEqual(dE_norm_plus, 0.0, places=5)
        self.assertAlmostEqual(dE_norm_minus, 0.0, places=5)

    def test_ciede2000_broadcasting(self) -> None:
        """Verify CIEDE2000 supports broadcasting across arbitrary dimensions."""
        ref = np.array([50.0, 10.0, 20.0])  # (3,)
        targets = np.zeros((4, 5, 3), dtype=np.float64)  # (4, 5, 3)
        targets[..., 0] = 60.0
        targets[..., 1] = 15.0
        targets[..., 2] = 25.0

        dE = ciede2000(ref, targets)
        self.assertEqual(dE.shape, (4, 5))
        self.assertTrue(np.all(dE > 0.0))

    def test_compute_cdc_flicker(self) -> None:
        """Verify CDC is 1.0 on static frames and drops below threshold on alternating flicker."""
        h, w = 50, 50
        # Static frames
        static_frames = [np.full((h, w, 3), 150, dtype=np.uint8) for _ in range(6)]
        cdc_static = compute_cdc(static_frames)
        self.assertAlmostEqual(cdc_static, 1.0, places=4)

        # Alternating flicker frames (dark/bright)
        flicker_frames = [
            np.full((h, w, 3), 40 if i % 2 == 0 else 220, dtype=np.uint8)
            for i in range(6)
        ]
        cdc_flicker = compute_cdc(flicker_frames)
        self.assertLess(cdc_flicker, 0.50)


WIDTH, HEIGHT, FRAMES = 320, 180, 12


def scene(shift: int = 0, seed: int = 1, turn: float = 0.0, saturation: float = 1.0) -> np.ndarray:
    """A picture with structure and two colours that moves sideways; ``turn`` rotates its colours."""
    noise = np.random.default_rng(seed).integers(0, 256, (HEIGHT // 6 + 2, WIDTH // 6 + 20), dtype=np.uint8)
    light = cv2.resize(noise, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)[:HEIGHT, 40 + shift:40 + shift + WIDTH]
    lab = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    lab[..., 0] = 30 + light * 0.18
    border = WIDTH // 2 - shift
    lab[:, :border, 1:], lab[:, border:, 1:] = (35, 20), (-20, 25)
    angle = np.deg2rad(turn)
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    lab[..., 1], lab[..., 2] = saturation * (a * np.cos(angle) - b * np.sin(angle)), saturation * (a * np.sin(angle) + b * np.cos(angle))
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)


class ShotTests(unittest.TestCase):
    STILLS = [(4, scene(4))]

    def codes(self, frames: list[np.ndarray], stills=None, objects=()) -> tuple[str, list[str]]:
        result = check_shot(iter(frames), len(frames), self.STILLS if stills is None else stills, objects)
        return result.status, [item.code for item in result.findings]

    def test_a_film_with_the_colours_of_its_still_passes(self) -> None:
        self.assertEqual(self.codes([scene(shift) for shift in range(FRAMES)]), ("pass", []))

    def test_opposite_colours_are_wrong(self) -> None:
        self.assertEqual(self.codes([scene(shift, turn=180) for shift in range(FRAMES)]), ("fail", ["OTHER_COLOUR"]))

    def test_a_film_that_turns_grey_is_wrong_and_the_frame_is_named(self) -> None:
        frames = [scene(shift, saturation=1.0 if shift < 8 else 0.05) for shift in range(FRAMES)]
        result = check_shot(iter(frames), FRAMES, self.STILLS)
        grey = next(item for item in result.findings if item.code == "GREY")
        self.assertEqual((result.status, grey.status), ("fail", "fail"))
        self.assertGreaterEqual(grey.frame, 8)

    def test_a_sudden_change_of_colour_is_found_at_its_frame(self) -> None:
        frames = [scene(shift, turn=0 if shift < 7 else 25) for shift in range(FRAMES)]
        result = check_shot(iter(frames), FRAMES, self.STILLS)
        self.assertEqual([item.frame for item in result.findings if item.code == "COLOUR_JUMP"], [7])

    def test_a_flash_is_no_change_of_colour(self) -> None:
        frames = [scene(shift) for shift in range(FRAMES)]
        frames[6] = np.clip(frames[6].astype(np.int16) + 90, 0, 255).astype(np.uint8)
        self.assertNotIn("COLOUR_JUMP", self.codes(frames)[1])

    def test_a_picture_that_no_still_shows_is_worth_a_look(self) -> None:
        frames = [scene(shift) for shift in range(6)] + [cv2.rotate(cv2.resize(scene(shift, seed=9)[:60, :90], (HEIGHT, WIDTH)), cv2.ROTATE_90_CLOCKWISE) for shift in range(6)]
        result = check_shot(iter(frames), FRAMES, self.STILLS)
        [finding] = [item for item in result.findings if item.code == "NOT_IN_STILL"]
        self.assertEqual(finding.status, "warn")
        self.assertGreaterEqual(finding.frame, 6)

    def test_an_object_has_the_colour_from_the_color_bible(self) -> None:
        def left_half(_frame: int, height: int, width: int) -> np.ndarray:
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[:, :width // 3] = 255
            return mask

        frames = [scene(shift) for shift in range(FRAMES)]
        self.assertEqual(self.codes(frames, objects=[("Coat", (35, 20), left_half)]), ("pass", []))
        self.assertEqual(self.codes(frames, objects=[("Coat", (-20, -30), left_half)]), ("fail", ["OBJECT_COLOUR"]))

    def test_a_shot_without_still_or_picture_never_passes(self) -> None:
        self.assertEqual(self.codes([scene()], stills=[]), ("fail", ["NO_STILL"]))
        self.assertEqual(self.codes([]), ("fail", ["NO_PICTURE"]))


class FilmTests(unittest.TestCase):
    def test_a_lost_coloured_still_is_reported_and_the_grey_one_never_takes_its_place(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            video, manifest, grey = folder / "film.avi", folder / "shots.csv", folder / "grey.png"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 24, (WIDTH, HEIGHT))
            for shift in range(FRAMES):
                writer.write(cv2.cvtColor(scene(shift, saturation=0), cv2.COLOR_RGB2BGR))
            writer.release()
            cv2.imwrite(str(grey), scene(4, saturation=0))
            manifest.write_text(
                f"# source_video={video}\nstart_frame,end_frame,selected_frame,source_reference,color_reference\n"
                f"0,{FRAMES},4,{grey},{folder / 'lost.png'}\n", encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_film(["--manifest", str(manifest), "--colorized-video", str(video), "--update-manifest"]), 0)
            [row] = read_manifest(manifest)
            self.assertEqual((row["qc_status"], row["qc_failure_codes"]), ("fail", "NO_STILL"))

    def test_the_uncoloured_pictures_of_a_shot_that_is_switched_off_are_not_judged(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            video, manifest, still = folder / "film.avi", folder / "shots.csv", folder / "still.png"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 24, (WIDTH, HEIGHT))
            for colour in ({}, {"saturation": 0}):
                for shift in range(FRAMES):
                    writer.write(cv2.cvtColor(scene(shift, **colour), cv2.COLOR_RGB2BGR))
            writer.release()
            cv2.imwrite(str(still), cv2.cvtColor(scene(4), cv2.COLOR_RGB2BGR))
            manifest.write_text(
                f"# source_video={video}\nenabled,start_frame,end_frame,selected_frame,source_reference,color_reference\n"
                f"true,0,{FRAMES},4,{still},{still}\nfalse,{FRAMES},{2 * FRAMES},{FRAMES + 4},{still},{still}\n", encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()) as said:
                self.assertEqual(check_film(["--manifest", str(manifest), "--colorized-video", str(video)]), 0)
            self.assertIn("1 fine, 0 to look at, 0 wrong", said.getvalue())

    def test_every_shot_gets_its_verdict_in_the_list_the_database_and_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            video, manifest, database, report = folder / "film.avi", folder / "shots.csv", folder / "bible.db", folder / "report.json"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 24, (WIDTH, HEIGHT))
            for turn in (0, 180):
                for shift in range(FRAMES):
                    writer.write(cv2.cvtColor(scene(shift, turn=turn), cv2.COLOR_RGB2BGR))
            writer.release()
            still = folder / "still.png"
            cv2.imwrite(str(still), cv2.cvtColor(scene(4), cv2.COLOR_RGB2BGR))
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                handle.write(f"# source_video={video}\n")
                table = csv.writer(handle)
                table.writerow(["enabled", "start_frame", "end_frame", "selected_frame", "source_reference", "color_reference"])
                for shot in range(2):
                    table.writerow(["true", shot * FRAMES, (shot + 1) * FRAMES, shot * FRAMES + 4, still, still])
            with redirect_stdout(io.StringIO()) as said:
                code = check_film([
                    "--manifest", str(manifest), "--colorized-video", str(video), "--film-id", "film", "--color-bible-db", str(database),
                    "--update-manifest", "--record-db", "--output-json", str(report),
                ])
            self.assertEqual(code, 0)
            self.assertIn("1 fine, 0 to look at, 1 wrong", said.getvalue())
            rows = read_manifest(manifest)
            self.assertEqual([row["qc_status"] for row in rows], ["pass", "fail"])
            self.assertIn("differ from the coloured still", rows[1]["qc_note"])
            self.assertGreaterEqual(int(rows[1]["qc_frame"]), FRAMES)
            self.assertEqual(json.loads(report.read_text())["summary"], {"pass": 1, "warn": 0, "fail": 1})
            with ColorBibleService(db_path=database) as service:
                self.assertEqual(sorted(event.qc_status for event in service.repo.list_qc_events("film")), ["fail", "pass"])


if __name__ == "__main__":
    unittest.main()
