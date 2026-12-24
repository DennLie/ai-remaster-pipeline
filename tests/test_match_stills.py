"""Stills that show the same place or person get the same colours, whatever the image model chose for each."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import match_stills  # noqa: E402
from match_stills import Still, follow_still, match, match_new_stills  # noqa: E402

from ai_remaster_gui import references  # noqa: E402

WIDTH, HEIGHT = 576, 240
GREEN, ORANGE, BLUE, BROWN = (-30, 30), (25, 45), (0, -30), (12, 18)


def scenery(seed: int = 1) -> np.ndarray:
    """Brightness of a wide view with a lot of structure."""
    rng = np.random.default_rng(seed)
    view = cv2.resize(rng.integers(0, 256, (40, 200), dtype=np.uint8), (1200, HEIGHT), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    for _ in range(150):
        x, y = int(rng.integers(0, 1180)), int(rng.integers(0, HEIGHT - 12))
        view[y:y + int(rng.integers(5, 30)), x:x + int(rng.integers(5, 30))] = float(rng.integers(0, 256))
    return cv2.GaussianBlur(view, (3, 3), 0)


def still(path: Path, left: tuple[int, int], right: tuple[int, int], x: int = 0, seed: int = 1) -> Path:
    """The view from ``x`` on. What lies left of its place 500 has one colour, the rest the other one."""
    lab = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    lab[..., 0] = 25 + scenery(seed)[:, x:x + WIDTH] * 0.2
    border = max(0, 500 - x)
    lab[:, :border, 1:], lab[:, border:, 1:] = left, right
    cv2.imwrite(str(path), np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255).astype(np.uint8))
    return path


def colour(path: Path, columns: slice) -> np.ndarray:
    return np.median(Still(path).lab[:, columns, 1:], axis=(0, 1))


class MatchTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = mock.patch.object(references, "ROOT", self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def manifest(self, *stills: Path, **extra: str) -> Path:
        path = self.folder / "shots.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            table = csv.DictWriter(handle, ["start_frame", "end_frame", "selected_frame", "source_reference", "color_reference", *extra])
            table.writeheader()
            for shot, item in enumerate(stills):
                table.writerow({"start_frame": shot * 24, "end_frame": shot * 24 + 24, "selected_frame": shot * 24 + 5, "source_reference": item, "color_reference": item, **extra})
        return path

    def matched(self, new: Path, old: Path) -> float:
        still = Still(new)
        shared = match(still, [Still(old)])
        still.save(new)
        return shared

    def assertColour(self, path: Path, columns: slice, wanted: tuple[int, int], within: float = 6) -> None:
        apart = float(np.hypot(*(colour(path, columns) - wanted)))
        self.assertLess(apart, within, f"{path.name} has {colour(path, columns)}, not {wanted}")

    def test_the_same_place_takes_over_the_colours_and_the_rest_of_it_follows(self) -> None:
        old = still(self.folder / "old.png", GREEN, BROWN)
        new = still(self.folder / "new.png", ORANGE, BROWN, x=250)
        light = Still(new).picture[..., 0].copy()
        shared = self.matched(new, old)
        self.assertGreater(shared, 0.3)
        self.assertColour(new, slice(20, 230), GREEN)
        self.assertColour(new, slice(270, 560), BROWN)
        self.assertLess(float(np.abs(Still(new).picture[..., 0] - light).mean()), 1.0)

    def test_a_colour_outside_the_shared_part_changes_with_it(self) -> None:
        # Only the left third of the new still is in the old one, but all of it is the same orange wall.
        old = still(self.folder / "old.png", GREEN, GREEN)
        new = still(self.folder / "new.png", ORANGE, ORANGE, x=380)
        self.matched(new, old)
        self.assertColour(new, slice(20, 170), GREEN)
        self.assertColour(new, slice(300, 560), GREEN, within=12)

    def test_another_place_stays_as_it_is(self) -> None:
        old = still(self.folder / "old.png", GREEN, GREEN)
        new = still(self.folder / "new.png", ORANGE, BLUE, seed=7)
        before = new.read_bytes()
        self.assertEqual(match(Still(new), [Still(old)]), 0.0)
        self.assertEqual(new.read_bytes(), before)

    def test_only_new_stills_change_and_they_agree_with_each_other(self) -> None:
        existing = still(self.folder / "a.png", GREEN, BROWN)
        first, second = still(self.folder / "b.png", ORANGE, BLUE, x=200), still(self.folder / "c.png", BLUE, GREEN, x=300)
        before = existing.read_bytes()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(match_new_stills(self.manifest(existing, first, second), [first, second]), 2)
        self.assertEqual(existing.read_bytes(), before)
        for path, border in ((first, 300), (second, 200)):
            self.assertColour(path, slice(20, border - 20), GREEN)
            self.assertColour(path, slice(border + 20, 540), BROWN, within=8)

    def test_the_still_that_the_others_confirm_leads_not_the_first_one(self) -> None:
        # The model got the first still of the place wrong and the three later ones right.
        paths = [still(self.folder / "a.png", ORANGE, ORANGE)]
        paths += [still(self.folder / f"{name}.png", GREEN, BROWN, x=x) for name, x in (("b", 60), ("c", 120), ("d", 180))]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(match_new_stills(self.manifest(*paths), paths), 3)
        for path, x in zip(paths, (0, 60, 120, 180)):
            self.assertColour(path, slice(20, 480 - x), GREEN)
            self.assertColour(path, slice(520 - x, 556), BROWN, within=8)

    def test_a_person_is_followed_through_the_film(self) -> None:
        # A small figure crosses a plain wall: the pictures alone share too little to find it again.
        figure = scenery(3)[60:180, 100:160]
        frames = []
        for shift in range(0, 60, 4):
            light = np.full((HEIGHT, WIDTH), 120, dtype=np.float32)
            light[60:180, 200 + shift:260 + shift] = figure
            frames.append(light)

        def picture(light: np.ndarray, x: int, tint: tuple[int, int], name: str) -> Still:
            lab = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
            lab[..., 0] = 25 + light * 0.2
            lab[60:180, x:x + 60, 1:] = tint
            cv2.imwrite(str(self.folder / name), np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255, 0, 255).astype(np.uint8))
            return Still(self.folder / name)

        old, new = picture(frames[0], 200, BLUE, "old.png"), picture(frames[-1], 256, ORANGE, "new.png")
        new.frame = len(frames) - 1
        greys = [np.clip((25 + light * 0.2) * 2.55, 0, 255).astype(np.uint8) for light in frames]
        with mock.patch.object(match_stills, "_planes", return_value=[]):
            match(new, [old], lambda first, second: greys[::-1])
        inside = np.median(new.lab[80:160, 266:306, 1:], axis=(0, 1))
        self.assertLess(float(np.hypot(*(inside - BLUE))), 8)

    def test_a_person_is_followed_only_to_the_next_still_on_either_side(self) -> None:
        stills = [Still(still(self.folder / f"{frame}.png", GREEN, BROWN), frame=frame) for frame in (10, 30, 40, 50, 70)]
        new = stills.pop(2)
        asked = []
        match(new, stills, lambda _new, old: asked.append(old.frame) or [])
        self.assertEqual(sorted(asked), [30, 50])

    def test_a_corrected_still_leads_the_others_and_each_of_them_can_be_reverted(self) -> None:
        paths = [still(self.folder / "a.png", ORANGE, BROWN), still(self.folder / "b.png", GREEN, BROWN, x=150), still(self.folder / "c.png", BLUE, BLUE, seed=8)]
        before = [path.read_bytes() for path in paths]
        manifest = self.manifest(*paths)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(follow_still(manifest, paths[1]), 1)
        self.assertEqual([path.read_bytes() for path in paths], before)
        _source, _fields, rows = match_stills.read_manifest_details(manifest)
        [edited] = references.reference_edit_versions(str(manifest), 0)
        self.assertEqual([row["color_reference"] for row in rows], [edited, *map(str, paths[1:])])
        self.assertColour(references.resolve(edited), slice(20, 480), GREEN)
        with mock.patch.object(references.state, "APP"):
            references.revert_reference_edit(str(manifest), 0)
        _source, _fields, rows = match_stills.read_manifest_details(manifest)
        self.assertEqual(references.resolve(rows[0]["color_reference"]), paths[0])

    def test_further_stills_of_a_shot_count_too(self) -> None:
        first, further = still(self.folder / "a.png", GREEN, BROWN), still(self.folder / "b.png", ORANGE, BROWN, x=100)
        manifest = self.manifest(first, additional_references=json.dumps([{"selected_frame": "20", "color_reference": str(further)}]))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(match_new_stills(manifest, [further]), 1)
        self.assertColour(further, slice(20, 380), GREEN)


if __name__ == "__main__":
    unittest.main()
