"""Text cards and black borders of a still: they get no colour."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from still_content import is_lone_paper, is_text_card, picture_area, shadow_limit  # noqa: E402

HEIGHT, WIDTH = 480, 640


def written(ground: np.ndarray, *lines: str, light: int = 220, size: float = 0.9) -> np.ndarray:
    card = ground.copy()
    for number, line in enumerate(lines):
        wide = cv2.getTextSize(line, cv2.FONT_HERSHEY_DUPLEX, size, 1)[0][0]
        place = ((WIDTH - wide) // 2, 200 + 45 * number)
        cv2.putText(card, line, place, cv2.FONT_HERSHEY_DUPLEX, size, light, 1, cv2.LINE_AA)
    return cv2.GaussianBlur(card, (3, 3), 0)


def ground(level: int = 25, grain: float = 4.0, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(level, grain, (HEIGHT, WIDTH))
    return np.clip(noise, 0, 255).astype(np.uint8)


class TextCardTests(unittest.TestCase):
    def test_writing_on_a_dark_ground_is_a_text_card(self) -> None:
        framed = ground()
        cv2.rectangle(framed, (24, 20), (WIDTH - 25, HEIGHT - 21), 200, 3)
        pattern = cv2.resize(np.random.default_rng(1).integers(10, 90, (96, 128), dtype=np.uint8), (WIDTH, HEIGHT))
        torn = ground()
        torn[:14] = 230  # the edge of the picture before, at a splice
        for name, card in {
            "short": written(ground(), "Dreams of Home."),
            "long": written(ground(40), "Driven off their course by a", "violent storm into the circle", "of the Caribbean Islands."),
            "faded": written(ground(12, 2.0), "And everybody", "to greet the", "President", light=90),
            "framed": written(framed, "We must get back", "to Oakland at once"),
            "on a pattern": written(pattern, "One tractor and two wagons", "do the work of three", light=250),
            "torn": written(torn, "A sailor and his", "sweetheart"),
        }.items():
            with self.subTest(name):
                self.assertTrue(is_text_card(card))
                self.assertTrue(is_text_card(np.pad(cv2.resize(card, (1440, 1080)), ((0, 0), (240, 240)))), "in a wide film")

    def test_one_or_two_short_words_are_enough(self) -> None:
        framed = ground()
        cv2.rectangle(framed, (24, 20), (WIDTH - 25, HEIGHT - 21), 200, 3)
        dusty = ground()
        for x, y in np.random.default_rng(3).integers((60, 60), (WIDTH - 60, HEIGHT - 60), (12, 2)):
            cv2.circle(dusty, (int(x), int(y)), 1, 200, -1)
        for name, card in {
            "one word": written(ground(), "Later", size=1.2),
            "very short": written(ground(), "No!", size=1.5),
            "the end": written(ground(), "THE END", size=2),
            "two lines": written(ground(), "THE", "END", size=1.2),
            "wide": written(ground(), "THE END", size=3.2),
            "faded": written(ground(12, 2.0), "Dawn.", light=80, size=1.5),
            "framed": written(framed, "Finis", size=1.5),
            "dusty": written(dusty, "Next day", size=1.5),
        }.items():
            with self.subTest(name):
                self.assertTrue(is_text_card(card))
                self.assertTrue(is_text_card(np.pad(cv2.resize(card, (1440, 1080)), ((0, 0), (240, 240)))), "in a wide film")

    def test_light_things_in_the_dark_are_no_writing(self) -> None:
        def lit(*spots: tuple[int, int, int]) -> np.ndarray:
            picture = ground(10)
            for x, y, size in spots:
                cv2.circle(picture, (x, y), size, 230, -1, cv2.LINE_AA)
            return cv2.GaussianBlur(picture, (5, 5), 0)

        rng = np.random.default_rng(4)
        scene = cv2.resize(rng.integers(0, 255, (48, 64), dtype=np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        iris = np.where(lit((320, 240, 70)) > 120, scene, ground(10))
        for name, picture in {
            "the moon": lit((320, 200, 40)),
            "two lamps": lit((280, 240, 9), (360, 240, 9)),
            "a row of lamps": lit(*((200 + 60 * number, 240, 8) for number in range(5))),
            "a closing iris": iris,
            "a word in a scene": written(cv2.addWeighted(scene, 0.4, scene, 0, 0), "BANK", size=1.5),
        }.items():
            with self.subTest(name):
                self.assertFalse(is_text_card(picture))
                self.assertFalse(is_text_card(np.pad(cv2.resize(picture, (1440, 1080)), ((0, 0), (240, 240)))), "in a wide film")

    def test_a_picture_is_no_text_card(self) -> None:
        rng = np.random.default_rng(2)
        windows = ground(20)
        for row in range(6):
            for column in range(12):
                x, y = 40 + 48 * column + int(rng.integers(-3, 4)), 60 + 60 * row + int(rng.integers(-9, 10))
                windows[y:y + int(rng.integers(8, 26)), x:x + int(rng.integers(6, 22))] = int(rng.integers(120, 255))
        # A wide view with much light in it, and a hoarding whose painted letters are grey: both were taken for cards.
        hoarding = written(ground(60, 6.0), "PARK", "AUTOS PARKED FREE", light=130)
        hoarding[330:] = ground(190, 12.0)[330:]
        hoarding[:330, 560:] = ground(175, 12.0)[:330, 560:]
        hoarding = cv2.GaussianBlur(hoarding, (5, 5), 0)
        sign = cv2.resize(rng.integers(0, 255, (60, 80), dtype=np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        for name, picture in {
            "lit windows": windows,
            "a hoarding": hoarding,
            "a title over a picture": written(ground(180, 10.0), "FARMER MILLER", "GOES INTO HIGH GEAR", light=255),
            "a sign in a scene": written(sign, "PARKED FREE"),
            "dark writing on paper": written(ground(200), "I am cast upon a", "horrible island", light=20),
            "a dark scene": ground(18),
            "nothing": np.zeros((HEIGHT, WIDTH), dtype=np.uint8),
        }.items():
            with self.subTest(name):
                self.assertFalse(is_text_card(picture))
                self.assertFalse(is_text_card(np.pad(cv2.resize(picture, (1440, 1080)), ((0, 0), (240, 240)))), "in a wide film")


class LonePaperTests(unittest.TestCase):
    def test_a_note_on_black_is_paper_and_a_light_place_in_a_scene_is_not(self) -> None:
        def paper(left: int, right: int, top: int = 60, bottom: int = HEIGHT - 60) -> np.ndarray:
            picture = ground(12)
            picture[top:bottom, left:right] = ground(235)[top:bottom, left:right]
            return picture

        note = paper(120, 520)
        cv2.putText(note, "I love you", (170, 250), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, 60, 3, cv2.LINE_AA)
        self.assertTrue(is_lone_paper(note))
        self.assertTrue(is_lone_paper(np.pad(cv2.resize(note, (1440, 1080)), ((0, 0), (240, 240)))), "in a wide film")
        scene = ground(90, 30.0)
        scene[60:-60, 120:520] = ground(235)[60:-60, 120:520]
        for name, picture in {
            "a light sky over a dark sea": paper(0, WIDTH, 0, 290),
            "a door into the light": paper(260, 330),
            "a sheet in a scene": scene,
            "nothing": np.zeros((HEIGHT, WIDTH), dtype=np.uint8),
        }.items():
            with self.subTest(name):
                self.assertFalse(is_lone_paper(picture))


class PictureTests(unittest.TestCase):
    def test_the_picture_lies_inside_the_black_borders(self) -> None:
        still = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        still[30:450, 80:560] = 90
        still[200, 10] = 255  # a single light spot in the border is no picture
        self.assertEqual(picture_area(still), (slice(30, 450), slice(80, 560)))
        rows, columns = picture_area(np.zeros((HEIGHT, WIDTH), dtype=np.uint8))
        self.assertEqual(still[rows, columns].size, 0)

    def test_shadows_have_little_colour_and_light_places_keep_theirs(self) -> None:
        lightness, chroma = np.float32([[0, 5, 50]]), np.float32([[[30, 0], [0, 30], [30, 40]]])
        np.testing.assert_allclose(shadow_limit(lightness, chroma), [[0, 1 / 3, 1]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
