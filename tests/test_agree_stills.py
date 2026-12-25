"""Like things get one colour in all stills. The recogniser is a stand-in here: it tells things apart by their brightness."""

from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import agree_stills  # noqa: E402
from match_stills import Still  # noqa: E402
from scripts import ddcolor_reference, dependency_manager  # noqa: E402

FENCE, SKY = 90, 200
YELLOW, RED, BLUE, GREY = (4, 40), (35, 25), (-5, -30), (0, 0)


def describe(grey: np.ndarray) -> torch.Tensor:
    small = cv2.resize(grey, (agree_stills.GRID,) * 2, interpolation=cv2.INTER_AREA).reshape(-1)
    return torch.eye(3)[torch.from_numpy(np.digitize(small, [40, 145]))]


class AgreeTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def still(self, shot: int, fence: tuple[int, int], sky: tuple[int, int] = BLUE, border: int = 120) -> Still:
        """A sky above a fence, which begins at another height in each scene."""
        lab = np.zeros((240, 320, 3), np.float32)
        lab[:border] = (SKY / 2.55, *sky)
        lab[border:] = (FENCE / 2.55, *fence)
        path = self.folder / f"{shot}.png"
        cv2.imwrite(str(path), np.round(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8))
        return Still(path, shot, shot * 24)

    def agree(self, new: list[Still], settled: list[Still] | None = None) -> int:
        with redirect_stdout(io.StringIO()):
            return agree_stills.agree(new, settled or [], describe, torch.device("cpu"))

    def colour(self, still: Still, rows: slice) -> np.ndarray:
        return np.median(Still(still.path).lab[rows, :, 1:], axis=(0, 1))

    def test_a_thing_gets_the_colour_that_most_scenes_have(self) -> None:
        stills = [self.still(shot, RED if shot == 2 else YELLOW, border=90 + 15 * shot) for shot in range(5)]
        usual, before = self.colour(stills[0], slice(340, 420)), Still(stills[2].path).lab[..., 0].copy()
        self.agree(stills)
        for still in stills:
            self.assertLess(float(np.hypot(*(self.colour(still, slice(340, 420)) - usual))), 9, still.path.name)
        self.assertLess(float(np.abs(Still(stills[2].path).lab[..., 0] - before).mean()), 1)  # brightness stays

    def test_a_dark_thing_agrees_also_where_it_is_only_half_recognised(self) -> None:
        # Two colours that hardly differ in the dark are a guess of the model, and no sign of two things.
        def coat(shot: int, colour: tuple[int, int]) -> Still:
            lab = np.zeros((240, 320, 3), np.float32)
            lab[:120], lab[120:] = (SKY / 2.55, *BLUE), (12, *colour)
            path = self.folder / f"{shot}.png"
            cv2.imwrite(str(path), np.round(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8))
            return Still(path, shot, shot * 24)

        shots = iter(range(5))

        def half_sure(grey: np.ndarray) -> torch.Tensor:
            looks = torch.eye(7)[describe(grey).argmax(1).clamp(max=1)]
            looks[looks[:, 0] == 1] = 0.87 * torch.eye(7)[0] + 0.5 * torch.eye(7)[2 + next(shots)]
            return looks

        stills = [coat(shot, (9, -9) if shot == 2 else (5, 5)) for shot in range(5)]
        with redirect_stdout(io.StringIO()):
            agree_stills.agree(stills, [], half_sure, torch.device("cpu"))
        usual, changed = (self.colour(stills[shot], slice(340, 420)) for shot in (0, 2))
        self.assertLess(float(np.hypot(*(changed - usual))), 4)

    def test_unlike_things_do_not_share_a_colour(self) -> None:
        stills = [self.still(shot, YELLOW) for shot in range(4)]
        sky = self.colour(stills[0], slice(5, 90))
        self.agree(stills)
        self.assertLess(float(np.hypot(*(self.colour(stills[0], slice(5, 90)) - sky))), 2)

    def test_stills_from_before_lead_and_keep_their_files(self) -> None:
        settled = [self.still(shot, YELLOW) for shot in range(3)]
        files = [still.path.read_bytes() for still in settled]
        new = self.still(3, RED)
        self.assertEqual(self.agree([new], settled), 1)
        self.assertEqual([still.path.read_bytes() for still in settled], files)
        self.assertLess(float(np.hypot(*(self.colour(new, slice(340, 420)) - self.colour(settled[0], slice(340, 420))))), 9)

    def test_a_black_and_white_still_stays_so_and_has_no_say(self) -> None:
        grey, coloured = self.still(0, GREY, GREY), [self.still(shot, YELLOW) for shot in (1, 2)]
        files = [still.path.read_bytes() for still in (grey, *coloured)]
        self.agree([grey, *coloured])
        self.assertEqual(grey.path.read_bytes(), files[0])
        self.assertLess(float(np.hypot(*(self.colour(coloured[0], slice(340, 420)) - np.array(YELLOW)))), 4)

    def test_a_single_still_has_nobody_to_agree_with(self) -> None:
        still = self.still(0, YELLOW)
        before = still.path.read_bytes()
        self.assertEqual(self.agree([still]), 0)
        self.assertEqual(still.path.read_bytes(), before)


class ModelTests(unittest.TestCase):
    def fetch(self, content: bytes, wanted: str) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "download"), Path(folder, "models", "dinov2.bin")
            source.write_bytes(content)
            hub = types.SimpleNamespace(hf_hub_download=lambda **_: str(source))
            with mock.patch.dict(sys.modules, huggingface_hub=hub), mock.patch.object(dependency_manager, "DINOV2_SHA256", wanted), redirect_stdout(io.StringIO()):
                try:
                    dependency_manager.ensure_dinov2_model(target)
                finally:
                    self.there = target.exists()

    def test_only_the_reviewed_file_is_accepted(self) -> None:
        self.fetch(b"weights", hashlib.sha256(b"weights").hexdigest())
        self.assertTrue(self.there)
        with self.assertRaises(RuntimeError):
            self.fetch(b"something else", hashlib.sha256(b"weights").hexdigest())
        self.assertFalse(self.there)

    def test_colouring_goes_on_without_the_model_and_says_so(self) -> None:
        said = io.StringIO()
        with mock.patch.object(ddcolor_reference, "ensure_dinov2_model", side_effect=OSError("no connection")), redirect_stdout(said):
            self.assertIsNone(ddcolor_reference.find_agreement_model(True, {}))
        self.assertIn("no connection", said.getvalue())
        self.assertIsNone(ddcolor_reference._agreement(None, "cpu"))

    def test_the_commercial_guard_knows_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            other = Path(folder, "other.bin")
            other.write_bytes(b"not the reviewed file")
            decision = ddcolor_reference.evaluate_component("dinov2_small", component_type="checkpoint", file_path=None, settings={"global": {"commercial_model_guard": "true"}})
            self.assertTrue(decision.allowed, decision.reason)
            decision = ddcolor_reference.evaluate_component("dinov2_small", component_type="checkpoint", file_path=other, settings={"global": {"commercial_model_guard": "true"}})
            self.assertFalse(decision.allowed)


if __name__ == "__main__":
    unittest.main()
