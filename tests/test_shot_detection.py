"""Shot boundaries must sit exactly on hard cuts and still catch real dissolves."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_references as shots  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
