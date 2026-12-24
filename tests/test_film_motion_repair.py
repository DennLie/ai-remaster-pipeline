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


class ShotTests(unittest.TestCase):
    def test_pans_fades_and_flashes_are_not_cuts(self):
        thumb = motion.thumbnail
        film = scene(6, 31, speed=25)
        for t in range(5):
            self.assertTrue(motion.same_shot(thumb(film[t]), thumb(film[t + 1])))
        self.assertTrue(motion.same_shot(thumb(film[0]), thumb((film[0] * 0.4).astype(np.uint8))))
        self.assertFalse(motion.same_shot(thumb(film[0]), thumb(scene(1, 32)[0])))
        self.assertFalse(motion.same_shot(thumb(np.zeros_like(film[0])), thumb(film[0])))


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
