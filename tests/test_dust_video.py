"""The repair that runs through a whole film by itself: in 10 bits, in colour, and nothing but the damage changes."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dust_video
import film_motion_repair as motion
from common import find_ffmpeg
from motion_clean import Picture
from stream_copy import stream_format

HEIGHT, WIDTH, COUNT = 240, 320, 12
SPOTS = ((3, 60, 80, 4), (5, 150, 201, 13), (8, 111, 63, 6))
FFMPEG = find_ffmpeg()


def film(speed=3):
    """A pan over a coloured, grainy background; brightness and colour are fractions of a level, as in 10 bits."""
    rng = np.random.default_rng(4)

    def surface(size, depth, blur):
        plane = cv2.GaussianBlur(rng.normal(0, 1, size).astype(np.float32), (0, 0), blur)
        return plane * (depth / plane.std())
    wide = WIDTH + speed * COUNT + 20
    light = np.clip(120 + surface((HEIGHT, wide), 26, 12) + surface((HEIGHT, wide), 10, 2), 25, 225)
    colour = [128 + surface((HEIGHT // 2, wide // 2), 18, 8) for _ in range(2)]
    # The pan moves by whole pixels of the colour, which has half the size.
    return [Picture((light[:, 2 * (speed * t // 2):][:, :WIDTH] + rng.normal(0, 1.5, (HEIGHT, WIDTH))).astype(np.float32),
                    [plane[:, speed * t // 2:][:, :WIDTH // 2].copy() for plane in colour]) for t in range(COUNT)]


def damaged(clean):
    """White and black spots without colour, and where they are."""
    dirty, marks = [], []
    for t, picture in enumerate(clean):
        mark = np.zeros((HEIGHT, WIDTH), np.uint8)
        for _, y, x, radius in (spot for spot in SPOTS if spot[0] == t):
            cv2.circle(mark, (x, y), radius, 255, -1)
        spot = mark > 0
        half = mark.reshape(HEIGHT // 2, 2, WIDTH // 2, 2).max(axis=(1, 3)) > 0
        dirty.append(Picture(np.where(spot, 225 if t != 8 else 24, picture.luma).astype(np.float32),
                             [np.where(half, 128, plane).astype(np.float32) for plane in picture.chroma]))
        marks.append((spot, half))
    return dirty, marks


def repaired(pictures, **more):
    options = {"sensitivity": 0.65, "repair": "motion_fill", "grow": 0, "radius": 3, "count": dust_video.Count(), **more}
    lines = motion.survey_scratches(dust_video.gray_of(picture) for picture in pictures)
    return list(dust_video.repaired(iter(pictures), lines, **options)), options["count"]


def error(one, other, where):
    return float(np.sqrt(np.mean((one - other)[where] ** 2)))


class RepairTests(unittest.TestCase):
    def test_spots_go_in_brightness_and_colour_and_the_rest_keeps_its_bits(self):
        clean = film()
        dirty, marks = damaged(clean)
        fixed, count = repaired(dirty)
        self.assertEqual((count.dust, count.scratches), (3, 0))
        for t in (3, 5, 8):
            spot, half = marks[t]
            self.assertLess(error(fixed[t].luma, clean[t].luma, spot), 7)
            self.assertGreater(error(dirty[t].luma, clean[t].luma, spot), 60)
            for index in (0, 1):
                self.assertLess(error(fixed[t].chroma[index], clean[t].chroma[index], half), 0.4 * error(dirty[t].chroma[index], clean[t].chroma[index], half))
            around = cv2.dilate(spot.astype(np.uint8), np.ones((15, 15))) == 0
            np.testing.assert_array_equal(fixed[t].luma[around], dirty[t].luma[around])
        for t in (0, 1, 6, 11):
            np.testing.assert_array_equal(fixed[t].luma, dirty[t].luma)

    def test_the_surroundings_fill_what_the_neighbours_cannot(self):
        clean = film()
        dirty, marks = damaged(clean)
        by_surroundings, _ = repaired(dirty, repair="telea")
        by_neighbours, _ = repaired(dirty)
        spot = marks[5][0]
        self.assertLess(error(by_surroundings[5].luma, clean[5].luma, spot), 0.5 * error(dirty[5].luma, clean[5].luma, spot))
        self.assertLess(error(by_neighbours[5].luma, clean[5].luma, spot), 0.6 * error(by_surroundings[5].luma, clean[5].luma, spot))
        alone, _ = repaired(dirty[3:4])
        self.assertEqual(alone[0].luma.shape, (HEIGHT, WIDTH), "a single picture has no neighbours and is no error")

    def test_a_scratch_beside_a_letter_goes_and_the_letter_keeps_its_shape(self):
        """The filling widens the letter to where the scratch was. Along the letter only what the scratch adds elsewhere goes."""
        rng = np.random.default_rng(7)
        title = (30 + rng.normal(0, 1, (HEIGHT, WIDTH))).astype(np.float32)
        title[90:150, 100:108] = 220
        was = title.copy()
        was[:, 108:111] -= 12
        line = np.zeros((HEIGHT, WIDTH), bool)
        line[:, 107:112] = True
        plane, everywhere = was.copy(), (slice(0, HEIGHT), slice(0, WIDTH))
        dust_video._from_around(plane, everywhere, line, 3)
        self.assertGreater(plane[100:140, 108:110].mean(), 60)
        dust_video._without_line(plane, was, everywhere, line, np.zeros_like(line))
        self.assertLess(abs(float(plane[100:140, 109:111].mean()) - 30), 12)
        self.assertGreater(plane[100:140, 107].mean(), 190)
        self.assertLess(abs(float(plane[:60, 108:111].mean()) - 30), 2)

    def test_what_moves_behind_a_scratch_stays_and_a_blotch_on_the_scratch_goes(self):
        """The scratch hides nothing for good. A face behind it must not be patched together from the pictures before and after."""
        rng, clean, dirty = np.random.default_rng(12), [], []
        marks = np.zeros((COUNT, HEIGHT, WIDTH), bool)
        for t in range(COUNT):
            light = np.full((HEIGHT, WIDTH), 60, np.float32)
            head = 160 + round(9 * np.sin(0.3 * t)), 110 + round(6 * np.cos(0.36 * t))
            cv2.ellipse(light, head, (46, 60), 0, 0, 360, 190, -1, cv2.LINE_AA)
            for side in (-18, 18):
                cv2.circle(light, (head[0] + side, head[1] - 14), 7, 50, -1, cv2.LINE_AA)
            cv2.line(light, (head[0] - 20, head[1] + 28), (head[0] + 20, head[1] + 24), 70, 5, cv2.LINE_AA)
            light = cv2.GaussianBlur(light, (0, 0), 1) + rng.normal(0, 1.5, light.shape).astype(np.float32)
            worn = light.copy()
            worn[:, 158:161] = 8 + (worn[:, 158:161] - 8) * 0.6
            if t == 6:
                cv2.circle(worn, (159, 212), 8, 20, -1)
            clean.append(light)
            dirty.append(Picture(worn, []))
            marks[t, :, 158:161] = True
        lines = {t: [(159 / WIDTH, 0.0, -1, True)] for t in range(COUNT)}
        fixed = list(dust_video.repaired(iter(dirty), lines, sensitivity=0.65, repair="motion_fill", grow=0, radius=3, count=dust_video.Count()))
        off = np.abs(np.array([picture.luma for picture in fixed]) - np.array(clean))
        self.assertLess(off[1:-1][marks[1:-1]].mean(), 3)
        self.assertLess(np.mean(off[1:-1][marks[1:-1]] > 30), 0.03)
        self.assertLess(off[6, 204:221, 151:168].mean(), 6)

    def test_a_line_along_a_door_post_is_left_alone(self):
        """Such lines do get taken for a scratch. The post must not become as bright as the wall beside it."""
        rng = np.random.default_rng(31)
        room = np.full((HEIGHT, WIDTH), 150, np.float32)
        room[:, 160:190] = 30
        room[90:120, 130:165] = 215            # a lamp before it
        film = [room + rng.normal(0, 1.5, room.shape).astype(np.float32) for _ in range(COUNT)]
        lines = {t: [(161 / WIDTH, 0.0, -1, True)] for t in range(COUNT)}
        fixed = list(dust_video.repaired((Picture(luma.copy(), []) for luma in film), lines, sensitivity=0.65, repair="motion_fill", grow=0,
                                         radius=3, count=dust_video.Count()))
        self.assertLess(max(np.abs(cv2.blur(after.luma - before, (3, 3))).max() for after, before in zip(fixed, film)), 12)

    def test_a_letter_that_a_scratch_crosses_stays(self):
        rng, clean, dirty = np.random.default_rng(32), [], []
        card = np.full((HEIGHT, WIDTH), 24, np.uint8)
        for row in range(5):
            cv2.putText(card, "ITALIC HILL", (70, 40 + 42 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 200, 4, cv2.LINE_AA)
        for t in range(COUNT):
            clean.append((card + rng.normal(0, 1, card.shape)).astype(np.float32))
            worn, at = clean[-1].copy(), 150 + t % 3
            worn[:, at:at + 2] = 243 - (243 - worn[:, at:at + 2]) * 0.75
            dirty.append(Picture(worn, []))
        lines = {t: [((150.5 + t % 3) / WIDTH, 0.0, 1, True)] for t in range(COUNT)}
        fixed = np.array([picture.luma for picture in dust_video.repaired(iter(dirty), lines, sensitivity=0.65, repair="motion_fill", grow=0,
                                                                          radius=3, count=dust_video.Count())])
        clean = np.array(clean)
        self.assertLess(np.mean(fixed[clean > 150] < clean[clean > 150] - 50), 0.0005)
        ground = np.zeros(clean.shape, bool)
        ground[:, :, 148:156] = cv2.dilate(card, np.ones((5, 5)))[:, 148:156] < 40
        self.assertLess(np.abs(fixed - clean)[ground].mean(), 5)

    def test_the_letters_of_a_card_that_trembles_in_the_gate_stay_and_its_dirt_goes(self):
        """In a real film the I of a title lost its upper half for some pictures: at a steep edge a third of a pixel looks like damage."""
        card = np.zeros((4 * 240, 4 * 480), np.uint8)
        for line, text in enumerate(("I sail to the coast", "of Guinea, not by", "choice but by need.")):
            cv2.putText(card, text, (80, 260 + 240 * line), cv2.FONT_HERSHEY_SIMPLEX, 4.4, 255, 22, cv2.LINE_AA)
        for far in (0.4, 1.4):
            rng, clean, dirty = np.random.default_rng(7), [], []
            for t in range(16):
                moved = cv2.warpAffine(card, np.float32([[1, 0, 4 * far * (t % 2) + rng.normal(0, 0.2)], [0, 1, rng.normal(0, 0.2)]]), (4 * 480, 4 * 240))
                picture = cv2.GaussianBlur(cv2.resize(moved, (480, 240), interpolation=cv2.INTER_AREA), (0, 0), 0.6).astype(np.float32)
                clean.append(np.clip(16 + picture * 219 / 255 + rng.normal(0, 0.7, picture.shape), 16, 235).astype(np.float32))
                dirty.append(clean[-1].copy())
                if t % 5 == 2:
                    cv2.circle(dirty[-1], (60 + 25 * t, 215), 4, 200, -1)
            fixed, _ = repaired([Picture(luma, []) for luma in dirty])
            clean, after = np.array(clean), np.array([picture.luma for picture in fixed])
            with self.subTest(far):
                self.assertEqual(np.count_nonzero((clean > 140) & (after < clean - 50)), 0)
                self.assertLess(np.abs(after - clean)[np.array(dirty) != clean].mean(), 3)

    def test_what_all_three_pictures_show_is_not_wiped_away(self):
        was, now, spot = np.full((40, 80), 20, np.float32), np.full((40, 80), 20, np.float32), np.zeros((40, 80), bool)
        for left in (10, 50):
            spot[8:30, left:left + 6] = True
        was[spot] = 220
        there = was.copy()
        there[:, 45:] = 20                      # the left one is a letter, the right one is dirt
        stays = dust_video._seen_in_both(spot, was, now, [there + 4, there - 6])
        np.testing.assert_array_equal(stays[:, :45], spot[:, :45])
        self.assertFalse(stays[:, 45:].any())

    def test_a_neighbour_that_shows_something_else_is_not_copied(self):
        """An arm passes so fast that its motion cannot be followed: what the neighbours show there is no use for filling."""
        clean = film(speed=0)
        dirty = [Picture(picture.luma.copy(), picture.chroma) for picture in clean]
        dirty[5].luma[60:180, 150:153] = 230
        for t in (4, 6):
            dirty[t].luma[40:200, 100:152] = 20
        near = {key: motion.Frame(dirty[5 + key], dust_video.gray_of(dirty[5 + key]), *[None] * 2) for key in (-1, 0, 1)}
        mark = np.zeros((HEIGHT, WIDTH), np.uint8)
        mark[58:182, 148:155] = 255
        for key, frame in near.items():
            frame.found = dust_video.Found(mark, None if key else mark, (-1, 1), (np.zeros((HEIGHT, WIDTH, 2), np.float32),) * 2, True, False)
        fixed = dust_video.mend(near, "motion_fill", 3)
        self.assertLess(error(fixed.luma, clean[5].luma, mark > 0), 25)

    def test_beside_black_bars_the_picture_trembles_and_the_repair_stays_clean(self):
        """The bars do not tremble. Neither may they be copied into the picture nor count when the brightness is matched."""
        rng, wide = np.random.default_rng(8), film(speed=0)
        clean, dirty = [], []
        for t, picture in enumerate(wide):
            across = 40 + 2 * int(rng.integers(-1, 2))
            luma = np.full((HEIGHT, WIDTH), 16, np.float32)
            luma[:, 40:280] = picture.luma[:, across:across + 240]
            clean.append(Picture(luma, picture.chroma))
            dirty.append(Picture(luma.copy(), picture.chroma))
        spots = ((4, 60, 41), (5, 150, 276), (7, 100, 46), (8, 180, 270))
        for t, y, x in spots:
            dirty[t].luma[y - 6:y + 7, max(40, x - 5):min(280, x + 6)] = 225
        fixed, count = repaired(dirty)
        self.assertGreaterEqual(count.dust, 4)
        for t, y, x in spots:
            near = (slice(y - 20, y + 21), slice(max(40, x - 20), min(280, x + 21)))
            self.assertLess(np.abs(fixed[t].luma[near] - clean[t].luma[near]).mean(), 4)
            self.assertGreater(fixed[t].luma[near].min(), clean[t].luma[near].min() - 25)
            np.testing.assert_array_equal(fixed[t].luma[:, :40], 16)

    def test_a_film_without_colour_and_places_of_every_shape(self):
        clean = film()
        gray, _ = repaired([Picture(picture.luma) for picture in damaged(clean)[0]])
        self.assertLess(error(gray[5].luma, clean[5].luma, damaged(clean)[1][5][0]), 7)
        mask = np.zeros((101, 153), np.uint8)
        mask[0, 0] = mask[100, 152] = mask[50, 70:75] = 255
        seen = np.zeros_like(mask)
        for rows, cols in dust_video.places(mask, 9):
            seen[rows, cols] = 1
        self.assertTrue(seen[mask > 0].all())
        self.assertLess(seen.mean(), 0.7)
        mask[::7, ::7] = 255
        self.assertEqual(dust_video.places(mask, 9), [(slice(0, 101), slice(0, 153))])


class FileTests(unittest.TestCase):
    def test_a_whole_film_keeps_length_shape_sound_and_what_is_not_damaged(self):
        with tempfile.TemporaryDirectory() as folder_text:
            source, output = Path(folder_text) / "Fílm.mkv", Path(folder_text) / "made" / "result.mkv"
            dirty, marks = damaged(film())
            raw = b"".join(np.clip(plane * 4 + 0.5, 0, 1023).astype("<u2").tobytes() for picture in dirty for plane in (picture.luma, *picture.chroma))
            subprocess.run([
                FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-",
                "-f", "lavfi", "-i", "sine=duration=0.5", "-vf", "setsar=16/15", "-c:v", "ffv1", "-c:a", "flac", str(source),
            ], input=raw, check=True)
            command = [sys.executable, str(Path(dust_video.__file__)), "--source", str(source), "--output", str(output), "--intermediate-profile", "lossless"]
            said = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8").stdout
            self.assertIn("Dust & Scratches: 0%", said)
            self.assertIn("Repaired dust in 3 pictures", said)
            self.assertEqual(stream_format(FFMPEG, output)[2:7], ("320", "240", "yuv420p10le", "16:15", "24/1"))

            def picture(path, *more):
                data = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), *more, "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
                return np.frombuffer(data, "<u2").reshape(COUNT, -1)
            before, after = picture(source), picture(output)
            for t in (0, 1, 2, 4, 6, 7, 9, 10, 11):
                np.testing.assert_array_equal(before[t], after[t])
            self.assertGreater(np.abs(before[5].astype(int) - after[5])[:HEIGHT * WIDTH].reshape(HEIGHT, WIDTH)[marks[5][0]].mean(), 100)
            sound = [subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a", "-f", "md5", "-"], check=True, capture_output=True).stdout for path in (source, output)]
            self.assertEqual(*sound)

            made = json.loads(output.with_name("result.mkv.sig.json").read_text(encoding="utf-8"))
            self.assertEqual(made["parameters"], {"sensitivity": 0.65, "repair": "motion_fill", "dilate": 0, "radius": 3})
            again = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8").stdout
            self.assertIn('"reused": true', again)
            self.assertNotIn("%", again)
            self.assertEqual([path.name for path in output.parent.glob("*partial*")], [])


if __name__ == "__main__":
    unittest.main()
