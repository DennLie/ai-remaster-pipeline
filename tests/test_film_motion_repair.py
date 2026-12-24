"""Dust, blotches and running scratches on moving pictures: found, filled, and nothing else touched."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ai_remaster_gui import dust
from ai_remaster_gui.commercial_policy import stage_issue
from ai_remaster_gui.runtime_settings import base_settings
from common import find_ffmpeg
import film_motion_repair as motion

H, W = 240, 320


def texture(seed, h=H + 40, w=W + 200):
    rng = np.random.default_rng(seed)
    coarse = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 12)
    fine = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), 2)
    return np.clip(120 + 35 * coarse / coarse.std() + 14 * fine / fine.std(), 20, 230)


def scene(count, seed=1, speed=3, grain=2.0):
    """A camera pan over a textured background, with grain."""
    rng = np.random.default_rng(seed + 50)
    back = texture(seed)
    return [np.clip(back[20:20 + H, 10 + speed * t:10 + speed * t + W] + rng.normal(0, grain, (H, W)), 0, 255)
            .astype(np.uint8) for t in range(count)]


def spot(frame, y, x, radius, value=240):
    marked = frame.copy()
    cv2.circle(marked, (x, y), radius, value, -1, cv2.LINE_AA)
    return marked


def find(frames):
    return list(motion.find_damage(frames, motion.survey_scratches(frames)))


def fix(frames, masks):
    return list(motion.repair([cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames], masks))


def rmse(a, b, where):
    return float(np.sqrt(np.mean((a.astype(float) - b.astype(float))[where] ** 2)))


class DustTests(unittest.TestCase):
    def test_blotches_on_a_pan_are_found_and_filled_from_the_neighbours(self):
        clean = scene(7)
        dirty = list(clean)
        for t, y, x, radius in ((2, 60, 80, 3), (3, 150, 200, 14), (5, 110, 60, 6)):
            dirty[t] = spot(clean[t], y, x, radius, 240 if radius != 6 else 15)
        found = find(dirty)
        masks = [item.dust > 0 for item in found]
        fixed = fix(dirty, masks)
        for t in (2, 3, 5):
            damage = np.abs(dirty[t].astype(int) - clean[t]) > 12
            self.assertGreater(masks[t][damage].mean(), 0.95)
            spatial = cv2.inpaint(dirty[t], masks[t].astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
            self.assertLess(rmse(fixed[t][..., 0], clean[t], damage), 0.6 * rmse(spatial, clean[t], damage))
            np.testing.assert_array_equal(fixed[t][~masks[t]][:, 0], dirty[t][~masks[t]])
        for t in (0, 1, 4, 6):
            self.assertLess(masks[t].mean(), 0.0005)

    def test_undamaged_pictures_stay_untouched(self):
        pan = scene(8, seed=4, speed=6)
        flash = [np.clip(f * (1.6 if t == 3 else 1), 0, 255).astype(np.uint8) for t, f in enumerate(scene(7, 5))]
        fade = [(f * (1 - t / 7)).astype(np.uint8) for t, f in enumerate(scene(8, 6))]
        ball = [spot(f, 120, 30 + 28 * t, 7) for t, f in enumerate(scene(8, 7, speed=0))]
        title = [cv2.putText(f.copy(), 'TITLE', (90, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 250, 3) for f in scene(8, 8)]
        posts = [f.copy() for f in scene(8, 10, speed=2)]
        for t, f in enumerate(posts):
            f[:, 250 - 25 * t:254 - 25 * t] = 40
        for name, frames in dict(pan=pan, flash=flash, fade=fade, ball=ball, title=title, post=posts).items():
            with self.subTest(name):
                # The first and last frame have neighbours on one side only; a fast thing cannot be followed there.
                marked = np.mean([(item.dust | item.scratch) > 0 for item in find(frames)[1:-1]])
                self.assertLess(marked, 0.001)

    def test_rain_is_left_alone(self):
        marked = []
        for seed in range(3, 9):
            drops = np.random.default_rng(seed).uniform((0, 0), (H, W), (120, 2))
            rain = scene(8, 6 + seed, speed=0)
            for t, f in enumerate(rain):
                rain[t] = f = f.copy()
                for y, x in drops + (26 * t, 5 * t):
                    cv2.line(f, (int(x % W), int(y % H)), (int(x % W) + 3, int(y % H) + 16), 215, 1, cv2.LINE_AA)
            marked += [np.mean((item.dust | item.scratch) > 0) for item in find(rain)[1:-1]]
        # Two drops that touch make a shape of their own, so a trace of rain is still marked.
        self.assertLess(np.mean(marked), 0.006)

    def test_nothing_is_compared_or_copied_across_a_cut(self):
        first, second = scene(5, 11), scene(5, 12)
        second[0] = spot(second[0], 100, 150, 5)
        frames = first + second
        found = find(frames)
        self.assertEqual([t for t, item in enumerate(found) if item.starts_shot], [5])
        self.assertTrue(found[5].dust[100, 150])
        self.assertEqual(sum(np.count_nonzero(item.dust) for t, item in enumerate(found) if t != 5), 0)
        for t, near in motion.windows(motion.load(frames)):
            self.assertEqual({(t + step) // 5 for step in near}, {t // 5})

    def test_damage_on_a_repeated_frame_is_still_found(self):
        film = scene(6, 13)
        film[3] = spot(film[3], 90, 120, 5)
        found = find([film[t] for t in (0, 1, 2, 3, 3, 4, 5)])
        self.assertTrue(found[3].dust[90, 120] and found[4].dust[90, 120])

    def test_very_short_clips_pass_through(self):
        for count in (1, 2):
            film = [spot(f, 90, 120, 5) for f in scene(count, 14)]
            found = find(film)
            self.assertEqual(len(found), count)
            self.assertFalse(any(item.dust.any() or item.scratch.any() for item in found))
            self.assertTrue(all(item.note for item in found))

    def test_marked_area_without_usable_neighbours_is_filled_from_its_surroundings(self):
        film = scene(1, 15)
        mask = np.zeros((H, W), bool)
        mask[100:106, 100:106] = True
        dirty = film[0].copy()
        dirty[mask] = 255
        fixed = fix([dirty], [mask])[0][..., 0]
        self.assertLess(rmse(fixed, film[0], mask), 30)
        np.testing.assert_array_equal(fixed[~mask], dirty[~mask])

    def test_only_a_few_frames_are_held(self):
        read = []

        def film():
            for t, frame in enumerate(scene(30, 16)):
                read.append(t)
                yield frame
        for t, near in motion.windows(motion.load(film())):
            self.assertLessEqual(read[-1], t + motion.REACH + 1)
            self.assertLessEqual(len(near), 2 * motion.REACH + 1)
        self.assertEqual(t, 29)


class ScratchTests(unittest.TestCase):
    @staticmethod
    def line(frames, x, value=235, width=2):
        drawn = [f.copy() for f in frames]
        for t, f in enumerate(drawn):
            at = round(x(t))
            f[:, at:at + width] = value
        return drawn

    def test_a_line_that_stays_while_the_scene_moves_is_a_scratch(self):
        clean = scene(16, 21)
        found = find(self.line(clean, lambda t: 150))
        self.assertGreater(np.mean([item.scratch[:, 150:152].mean() / 255 for item in found]), 0.9)
        self.assertLess(np.mean([item.scratch[:, :140].mean() / 255 for item in found]), 0.001)
        fixed = fix(self.line(clean, lambda t: 150), [item.scratch > 0 for item in found])
        band = np.zeros((H, W), bool)
        band[:, 150:152] = True
        self.assertLess(rmse(fixed[8][..., 0], clean[8], band), 12)

    def test_a_post_in_the_scene_is_never_a_certain_scratch(self):
        for name, speed in (('moves with the picture', 3), ('still picture', 0)):
            with self.subTest(name):
                found = find(self.line(scene(16, 22, speed=speed), lambda t: 200 - speed * t))
                self.assertFalse(any(item.scratch.any() for item in found))
                if not speed:
                    self.assertGreater(np.mean([item.uncertain[:, 200:202].mean() / 255 for item in found]), 0.9)

    def test_the_edge_of_a_rope_that_the_camera_follows_is_no_scratch(self):
        rope = np.random.default_rng(5).normal(150, 30, (H + 60, 24))
        rope = cv2.GaussianBlur(rope, (0, 0), 2) * 1.0
        frames = []
        for t, f in enumerate(scene(20, 23, speed=4)):
            f = f.copy()
            f[:, 150:174] = np.clip(rope[t:t + H], 0, 255)      # it hangs before the scene and swings a little
            f[:, 149:151] = 245                                 # and shines along its edge
            frames.append(f)
        self.assertFalse(any(item.scratch.any() for item in find(frames)))


    def test_a_line_that_swings_before_a_still_scene_is_not_certain(self):
        """The seam of a coat or the edge of a door that opens. In a film of the 1920s, 20 of 22 lines in still scenes were such."""
        sway = np.random.default_rng(26).normal(0, 0.8, 24)
        found = find(self.line(scene(24, 26, speed=0), lambda t: 200 + sway[t]))
        self.assertFalse(any(item.scratch.any() for item in found))
        moving = find(self.line(scene(24, 26, speed=1), lambda t: 200 + sway[t]))
        self.assertTrue(any(item.scratch.any() for item in moving))

    def test_a_scratch_that_runs_on_past_the_cuts_is_told_from_the_door_of_a_room(self):
        """Fog, darkness or a title give no hold for telling one from the other. The shots around do."""
        def shot(seed, line, count=20):
            rng = np.random.default_rng(seed)
            back = texture(seed)[:H, :W]
            back[:] = cv2.GaussianBlur(back, (0, 0), 14)
            frames = [np.clip(back + rng.normal(0, 1.5, (H, W)), 0, 255).astype(np.uint8) for _ in range(count)]
            return self.line(frames, lambda t: line, 200) if line else frames

        def certain(*shots):
            lines = motion.survey_scratches(frame for shot_ in shots for frame in shot_)
            return [any(line[3] for line in lines.get(20 * at + 10, [])) for at in range(len(shots))]
        fog = [shot(seed, 150) for seed in (81, 82, 83)]
        self.assertEqual(certain(*fog), [True] * 3)
        self.assertEqual(certain(fog[0], shot(82, 0), fog[2]), [False] * 3)           # once more may be chance
        turning = shot(82, 0)
        for frame in turning[9:12]:
            frame[:, 150:152] = 200
        self.assertEqual(certain(fog[0], turning, fog[1], fog[2]), [True, False, True, True])    # the spoke of a wheel that turns
        room, outside = shot(84, 150), shot(85, 0)
        self.assertEqual(certain(room, outside, room, outside, room), [False] * 5)    # the door of a room that the film returns to


class WornFilmTests(unittest.TestCase):
    """What a film from the 1920s shows: damage everywhere, much of it faint."""

    def test_a_picture_full_of_dust_is_still_cleaned(self):
        rng = np.random.default_rng(61)
        clean = scene(9, 61, speed=2, grain=3)
        dirty, damage = [], []
        for frame in clean:
            marked = frame.astype(np.float32)
            for y, x in rng.uniform((6, 6), (H - 6, W - 6), (40, 2)):
                mask = np.zeros((H, W), np.uint8)
                cv2.circle(mask, (round(x), round(y)), int(rng.integers(1, 4)), 255, -1, cv2.LINE_AA)
                marked += mask / 255 * rng.choice([-1, 1]) * rng.uniform(45, 90)
            dirty.append(np.clip(marked, 0, 255).astype(np.uint8))
            damage.append(np.abs(dirty[-1].astype(int) - frame) > 25)
        found = find(dirty)
        for t in range(1, 8):
            with self.subTest(picture=t):
                mask = found[t].dust > 0
                self.assertGreater(mask[damage[t]].mean(), 0.8)
                near = cv2.dilate(damage[t].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                self.assertLess((mask & ~near).mean(), 0.002)

    def test_a_large_soft_blotch_among_small_dust_is_found(self):
        """It is too large for the judge, and small things moving around it must not take it along."""
        dirty = [frame.astype(np.float32) for frame in scene(9, 64, speed=2, grain=3)]
        mask = np.zeros((H, W), np.uint8)
        cv2.circle(mask, (170, 120), 15, 255, -1)
        dirty[4] -= cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3) * 90 / 255
        for t in range(9):
            for y, x in ((80, 130), (90, 210), (150, 120), (165, 200), (70, 170)):
                cv2.circle(dirty[t], (x - 40 + 9 * t, y), 2, 225, -1)
        found = find([np.clip(frame, 0, 255).astype(np.uint8) for frame in dirty])
        self.assertGreater(np.mean(found[4].dust[mask > 0] > 0), 0.9)

    def test_a_plain_blotch_is_found_although_it_upsets_the_measuring_of_the_motion(self):
        dirty = [frame.astype(np.float32) for frame in scene(9, 68, speed=0, grain=3)]
        mask = np.zeros((H, W), np.uint8)
        cv2.circle(mask, (170, 120), 22, 255, -1)
        dirty[4][mask > 0] -= 75
        aligner = motion.Aligner()
        frames = motion.load([np.clip(frame, 0, 255).astype(np.uint8) for frame in dirty])
        near = next(near for index, near in motion.windows(frames) if index == 4)
        to_a, to_b, error, own = aligner.measure(near, motion.neighbours(near))
        found, _ = motion.find_dust(near, aligner, measured=(to_a, to_b, np.full_like(error, 2), own))
        self.assertGreater((found[mask > 0] > 0).mean(), 0.9)

    def test_faint_short_scratches_of_one_picture_are_found(self):
        rng = np.random.default_rng(62)
        clean = scene(9, 62, speed=1, grain=2.5)
        dirty, damage = [], []
        for frame in clean:
            marked, where = frame.astype(np.float32), np.zeros((H, W), bool)
            for x in rng.permutation(np.arange(10, W - 10, 12))[:12]:
                top = int(rng.integers(0, H - 70))
                marked[top:top + 60, x] += 20
                where[top:top + 60, x] = True
            dirty.append(np.clip(marked, 0, 255).astype(np.uint8))
            damage.append(where)
        found = find(dirty)
        self.assertGreater(np.mean([(found[t].dust > 0)[damage[t]].mean() for t in range(1, 8)]), 0.6)

    def test_a_scratch_over_part_of_the_height_is_told_from_a_bar_of_the_scene(self):
        rng = np.random.default_rng(63)
        back = texture(63)
        back[60:200, 90:92] = 235        # a bar that belongs to the scene
        film, places = [], []
        for t in range(40):
            y, x = np.round(20 + rng.normal(0, 0.8, 2)).astype(int)
            frame = back[y:y + H, x:x + W] + rng.normal(0, 2, (H, W))
            at = 200 + int(round(rng.normal(0, 0.9)))
            frame[40:180, at:at + 2] = 235
            film.append(np.clip(frame, 0, 255).astype(np.uint8))
            places.append(at)
        found = find(film)
        self.assertGreater(np.mean([item.scratch[50:170, at:at + 2].mean() / 255 for item, at in zip(found, places)]), 0.8)
        self.assertLess(np.mean([item.scratch[:, :150].mean() / 255 for item in found]), 0.001)


    def test_a_hole_in_a_blotch_belongs_to_it_and_what_a_hair_encloses_does_not(self):
        dust, off = np.zeros((H, W), bool), np.zeros((H, W), bool)
        dust[50:80, 50:80] = off[50:80, 50:80] = True
        dust[60:68, 60:68] = False
        dust[150:180, 150:180] = off[150:180, 150:180] = True       # a hair that lies in a ring
        dust[152:178, 152:178] = off[152:178, 152:178] = False
        motion._fill_holes(dust, off, 5)
        self.assertTrue(dust[50:80, 50:80].all())
        self.assertFalse(dust[152:178, 152:178].any())

    def test_a_waving_hand_is_told_from_a_blotch(self):
        still, quick = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        quick[90:120, 100:130] = 8
        same, spot, box = np.zeros((H, W), bool), np.ones((30, 40), bool), (120, 80, 40, 30)
        elsewhere = same.copy()
        elsewhere[60:80, 170:190] = True        # where the hand was, or is going to be
        self.assertTrue(motion._rushes(box, spot, quick, elsewhere, quick, 1.0))
        self.assertFalse(motion._rushes(box, spot, quick, same, quick, 1.0))        # a blotch alone disturbs the measuring too
        self.assertFalse(motion._rushes(box, spot, still, elsewhere, still, 1.0))
        self.assertTrue(motion._rushes(box, spot, quick, None, still, 1.0))
        self.assertFalse(motion._rushes(box, spot, still, None, still, 1.0))

    def test_torn_scratches_that_jump_sideways_are_found(self):
        """Rubbed film has them in every picture, each time a little beside the place. That is no movement in the scene."""
        rng = np.random.default_rng(2)
        places, dirty, damage = np.array([70.0, 110.0, 220.0]), [], []
        for frame in scene(9, 97, speed=1, grain=2):
            marked, where = frame.astype(np.float32), np.zeros((H, W), bool)
            for at, tone in enumerate((110, -80, 120)):
                places[at] = np.clip(places[at] + rng.normal(0, 10), 20, W - 20)
                x, top, line = int(places[at]), int(rng.integers(20, 100)), np.zeros((H, W), np.float32)
                line[top:top + 90, x:x + 4] = np.repeat(rng.choice([0.5, 1.0], (18, 1)), 5, axis=0)
                line = cv2.GaussianBlur(line, (0, 0), 0.8)
                marked += tone * line
                where |= line > 0.5
            dirty.append(np.clip(marked, 0, 255).astype(np.uint8))
            damage.append(where)
        found = find(dirty)
        self.assertGreater(np.mean([(found[t].dust[damage[t]] > 0).mean() for t in range(1, 8)]), 0.8)

    def test_a_torn_line_is_upright_and_a_leg_is_not(self):
        places = np.zeros((H, W), bool)
        for top in (20, 45, 70, 100):
            places[top:top + 14, 50:55] = True
        torn = places.copy()
        places[20:100, 120:160] = True
        cv2.line(leaning := np.zeros((H, W), np.uint8), (220, 20), (270, 100), 1, 5)
        np.testing.assert_array_equal(motion._upright(places | (leaning > 0), 1.0) & places, torn)

    def test_a_ball_that_bounces_is_told_from_a_blotch(self):
        """It gets faster, turns round and is drawn out by its speed, so nothing about it goes on evenly."""
        way = ((30, 60), (46, 76), (82, 94), (130, 112), (100, 140), (72, 166), (62, 190), (70, 212), (92, 230))
        flight, blotch = scene(9, 71, speed=0), scene(9, 71, speed=0)
        where = []
        for t, (y, x) in enumerate(way):
            y0, x0 = way[max(0, t - 1)]
            ball = np.zeros((H, W), np.uint8)
            cv2.ellipse(ball, (x, y), (8, 6 + abs(y - y0) // 8), np.degrees(np.arctan2(x0 - x, y - y0)), 0, 360, 255, -1, cv2.LINE_AA)
            where.append(ball > 0)
            flight[t] = np.where(ball > 0, 235, flight[t]).astype(np.uint8)
            if t == 4:
                blotch[t] = np.where(ball > 0, 235, blotch[t]).astype(np.uint8)
        found = find(flight)
        self.assertLess(max((found[t].dust[where[t]] > 0).mean() for t in range(1, 8)), 0.1)
        self.assertGreater((find(blotch)[4].dust[where[4]] > 0).mean(), 0.9)

    def test_a_title_that_trembles_in_the_gate_is_alike_and_a_moved_hand_is_not(self):
        card = np.full((H, W), 22, np.uint8)
        for y in (60, 100, 140, 180):
            cv2.putText(card, "CREAM PICTURE", (24, y), cv2.FONT_HERSHEY_DUPLEX, 1.0, 215, 2, cv2.LINE_AA)
        card = cv2.GaussianBlur(card, (0, 0), 1)

        def moved(image, by):
            return cv2.warpAffine(image, np.float32([[1, 0, by], [0, 1, by / 2]]), (W, H)).astype(np.float32)
        self.assertLess(motion._unlike(moved(card, 0), moved(card, 0.4), 1.0, 1.0)[20:-20, 20:-20].mean(), 0.01)
        hand = np.zeros((H, W), np.uint8)
        cv2.circle(hand, (150, 120), 15, 200, -1, cv2.LINE_AA)
        hand = cv2.GaussianBlur(hand, (0, 0), 1)
        self.assertGreater(motion._unlike(moved(hand, 0), moved(hand, 12), 1.0, 1.0).sum(), 300)

    def test_large_blotches_in_every_picture_are_still_found(self):
        """Many of them have a like one near by in both neighbours, but by chance."""
        rng = np.random.default_rng(72)
        clean = scene(9, 72, speed=1, grain=3)
        dirty, damage = [], []
        for frame in clean:
            marked, where = frame.astype(np.float32), np.zeros((H, W), bool)
            for y, x in rng.uniform((20, 20), (H - 20, W - 20), (7, 2)):
                mask = np.zeros((H, W), np.uint8)
                cv2.ellipse(mask, (int(x), int(y)), tuple(int(v) for v in rng.integers(5, 11, 2)), float(rng.uniform(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
                marked += mask / 255 * rng.choice([-1, 1]) * rng.uniform(50, 90)
                where |= mask > 128
            dirty.append(np.clip(marked, 0, 255).astype(np.uint8))
            damage.append(where)
        found = find(dirty)
        self.assertGreater(np.mean([(found[t].dust[damage[t]] > 0).mean() for t in range(1, 8)]), 0.7)

    def test_half_a_hand_is_told_from_a_blotch(self):
        off, spot = np.zeros((H, W), np.float32), np.zeros((H, W), np.uint8)
        off[80:120, 100:160] = -50
        spot[80:120, 100:135] = 1
        self.assertTrue(motion._goes_on(spot, off, np.abs(off), 1.0))
        spot[80:120, 100:160] = 1
        self.assertFalse(motion._goes_on(spot, off, np.abs(off), 1.0))

    def test_a_rope_that_swings_is_told_from_a_hair(self):
        wall = texture(66)[:H, :W].astype(np.float32)
        here, one, other, spot = wall.copy(), wall.copy(), wall.copy(), np.zeros((H, W), np.uint8)
        for image, off in ((here, 0), (one, 3), (other, 3), (spot, 0)):
            cv2.line(image, (40, 100 + off), (280, 130 + off), 1 if image is spot else 235, 2)
        self.assertTrue(motion._shifted((one, other), spot, here, (0, 0), 1.0))
        self.assertFalse(motion._shifted((wall, wall), spot, here, (0, 0), 1.0))

    def test_what_stays_as_still_as_the_scene_is_no_scratch(self):
        rng = np.random.default_rng(67)
        gate = rng.normal(0, 0.2, 20)
        self.assertFalse(motion._goes_its_own_way([(x, x + 0.1) for x in gate]))
        self.assertTrue(motion._goes_its_own_way([(x + jump, x) for x, jump in zip(gate, rng.normal(0, 1, 20))]))
        self.assertFalse(motion._goes_its_own_way([(2.0, 0.0)] * 3 + [None] * 17))      # hardly ever the same line again


class JudgeTests(unittest.TestCase):
    def test_the_judge_opens_from_a_folder_with_umlauts(self):
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder) / 'Prüfer.onnx'
            place.write_bytes(motion.JUDGE.weights.read_bytes())
            flat = np.full((64, 96), 100, np.float32)
            chance = motion.Judge(place)(flat, flat, flat, [flat, flat], np.ones_like(flat), np.zeros_like(flat))
            self.assertEqual(chance.shape, flat.shape)
            self.assertLess(chance.max(), 0.2)


class ShotTests(unittest.TestCase):
    def test_pans_fades_and_flashes_are_not_cuts(self):
        thumb = motion.thumbnail
        film = scene(6, 31, speed=25)
        for t in range(5):
            self.assertTrue(motion.same_shot(thumb(film[t]), thumb(film[t + 1])))
        self.assertTrue(motion.same_shot(thumb(film[0]), thumb((film[0] * 0.4).astype(np.uint8))))
        self.assertFalse(motion.same_shot(thumb(film[0]), thumb(scene(1, 32)[0])))
        self.assertFalse(motion.same_shot(thumb(np.zeros_like(film[0])), thumb(film[0])))

    def test_two_shots_lit_the_same_way_are_two_shots(self):
        """A bright wall on the left and a dark one on the right in both: only what stands in front of them differs."""
        light = np.repeat(np.linspace(190, 60, W, dtype=np.float32)[None], H, axis=0)
        rng, shots = np.random.default_rng(4), []
        for _ in range(2):
            shot = light.copy()
            for _ in range(14):
                y, x = int(rng.integers(0, H - 40)), int(rng.integers(0, W - 30))
                shot[y:y + 40, x:x + 25] += float(rng.choice((-45, 45)))
            shots.append(np.clip(shot, 0, 255))
        one, other = (motion.thumbnail(shot.astype(np.uint8)) for shot in shots)
        moved = motion.thumbnail(np.roll(shots[0], 12, axis=1).astype(np.uint8))
        self.assertFalse(motion.same_shot(one, other))
        self.assertTrue(motion.same_shot(one, moved))


class StageTests(unittest.TestCase):
    def test_default_settings_repair_a_ten_bit_clip_with_sound(self):
        film = scene(6, 41)
        film[3] = spot(film[3], 100, 150, 8)
        with tempfile.TemporaryDirectory() as folder, patch.object(dust, 'ROOT', Path(folder)):
            source = Path(folder) / 'film.mkv'
            subprocess.run([find_ffmpeg(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}', '-r', '18',
                            '-i', '-', '-f', 'lavfi', '-i', 'sine=duration=0.33', '-map', '0:v', '-map', '1:a', '-pix_fmt',
                            'yuv420p10le', '-c:v', 'ffv1', '-c:a', 'pcm_s16le', str(source)],
                           input=b''.join(f.tobytes() for f in film), check=True)
            settings = base_settings()
            self.assertEqual(stage_issue(settings, 'dust'), '')
            values = settings['dust']
            dust.run(source, values, 'mask', guard=True)
            report = dust.run(source, values, 'repair', guard=True)
            repaired = dust.folder_for(source, values) / 'repaired.mkv'
            info = dust.metadata(repaired)
            self.assertEqual((info['frames'], info['fps'], info['pixel_format']), (6, '18', 'yuv420p10le'))
            self.assertEqual(report['restoration_provenance']['repair_backend'], 'motion_fill')
            streams = subprocess.run([find_ffmpeg(), '-i', str(repaired)], capture_output=True, text=True).stderr
            self.assertIn('pcm_s16le', streams)
            before, after = (list(dust.frames(path)) for path in (source, repaired))
            self.assertGreater(int(before[3][100, 150, 0]) - int(after[3][100, 150, 0]), 40)
            np.testing.assert_array_equal(before[1], after[1])

    def test_large_scans_are_accepted(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(dust, 'ROOT', Path(folder)):
            source = Path(folder) / 'scan.mkv'
            size = {'frames': 3, 'width': 2304, 'height': 1728, 'fps': '24'}
            writer = dust.Writer(source, size)
            for _ in range(3):
                writer.write(np.full((1728, 2304, 3), 90, np.uint8))
            writer.close()
            self.assertEqual(dust.run(source, {'preset': 'motion_standard'}, 'mask')['metadata']['frames'], 3)

    def test_large_pictures_use_only_as_many_cores_as_the_memory_feeds(self):
        for gigabytes, cores in ((8, 2), (16, 5), (64, 8)):
            with patch.object(motion.os, 'cpu_count', lambda: 16), patch.object(motion, '_memory', lambda size=gigabytes: size * 2**30):
                self.assertEqual((motion._cores(3840 * 2160), motion._cores(0)), (cores, 8))
        self.assertGreater(motion._memory(), 2**30)


if __name__ == '__main__':
    unittest.main()
