"""Noise and flicker are removed from a film that was damaged on purpose, so that the right answer is known."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import deflicker_video  # noqa: E402
import denoise_video  # noqa: E402
import motion_clean as clean  # noqa: E402
from common import find_ffmpeg, ffprobe_for  # noqa: E402

HEIGHT, WIDTH = 144, 192


def scene(count, seed=3, height=HEIGHT, width=WIDTH):
    """A picture with fine and coarse detail that moves over a still background."""
    random = np.random.default_rng(seed)
    background = cv2.resize(random.uniform(60, 190, (9, 12)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    thing = 110 + 50 * cv2.resize(random.uniform(-1, 1, (12, 12)).astype(np.float32), (48, 48), interpolation=cv2.INTER_LINEAR)
    pictures = []
    for number in range(count):
        picture = background.copy()
        left = 20 + 2 * number % (width - 80)
        picture[40:88, left:left + 48] = thing
        pictures.append(np.clip(picture, 20, 230))
    return np.stack(pictures)


def grain(pictures, strength, seed=5):
    return np.clip(pictures + np.random.default_rng(seed).normal(0, strength, pictures.shape), 0, 255).astype(np.float32)


def distance(one, other):
    return float(np.sqrt(np.mean((np.asarray(one) - np.asarray(other)) ** 2)))


def denoised(pictures, preset="balanced", chroma=None):
    given = (clean.Picture(picture, [] if chroma is None else [plane[number] for plane in chroma]) for number, picture in enumerate(pictures))
    return list(clean.denoise(given, *pictures.shape[1:], preset))


def evened(pictures):
    factors = clean.follow_light(clean.Picture(picture) for picture in pictures)
    return np.stack([clean.even_light(clean.Picture(picture), factor).luma for picture, factor in zip(pictures, factors)])


def brightness(pictures):
    return np.array([float((picture - clean.BLACK).mean()) for picture in pictures])


class NoiseTests(unittest.TestCase):
    def test_noise_goes_and_the_picture_comes_closer_to_the_truth(self):
        truth = scene(9)
        noisy = grain(truth, 7)
        before = distance(noisy, truth)
        after = {preset: distance([picture.luma for picture in denoised(noisy, preset)], truth) for preset in clean.STRENGTHS}
        self.assertLess(after["gentle"], 0.8 * before)
        self.assertLess(after["balanced"], 0.55 * before)
        self.assertLess(after["strong"], 0.55 * before)

    def test_the_noise_is_measured_and_not_asked_for(self):
        for strength in (3, 9):
            noisy = grain(scene(5), strength)
            worker = clean.Denoiser(HEIGHT, WIDTH, clean.STRENGTHS["balanced"])
            for _, near in clean.windows(clean.load(clean.Picture(picture) for picture in noisy)):
                worker.learn(near)
            self.assertAlmostEqual(clean.noise_level(worker.curve), strength, delta=0.2 * strength)

    def test_a_clean_film_stays_as_it_is(self):
        truth = scene(6)
        self.assertLess(distance([picture.luma for picture in denoised(truth)], truth), 0.6)

    def test_repeated_pictures_do_not_pass_for_a_film_without_noise(self):
        truth = scene(6)
        noisy = np.repeat(grain(truth, 7), 2, axis=0)      # every picture twice, as in a film shown at twice its speed
        result = [picture.luma for picture in denoised(noisy)]
        self.assertLess(distance(result, np.repeat(truth, 2, axis=0)), 0.65 * distance(noisy, np.repeat(truth, 2, axis=0)))

    def test_nothing_is_carried_over_a_cut(self):
        first, second = scene(4, seed=1), 250 - scene(4, seed=2)
        noisy = grain(np.concatenate([first, second]), 5)
        alone = [picture.luma for picture in denoised(noisy[4:])]
        together = [picture.luma for picture in denoised(noisy)][4:]
        self.assertLess(distance(alone, together), 0.05)

    def test_colour_noise_goes_too(self):
        truth = scene(6)
        colour = np.full((6, HEIGHT // 2, WIDTH // 2), 140, np.float32)
        noisy = [grain(colour, 6, seed) for seed in (1, 2)]
        result = denoised(grain(truth, 7), chroma=noisy)
        self.assertLess(distance([picture.chroma[0] for picture in result], colour), 0.65 * distance(noisy[0], colour))

    def test_a_black_and_white_picture_with_a_tinge_does_not_turn_green(self):
        # A copy of a black and white film has a trace of colour in some pictures and none in their neighbours.
        noisy = grain(scene(7), 7)
        grey, tinge = (np.full((HEIGHT // 2, WIDTH // 2), 128, np.float32) for _ in range(2))
        tinge[10:14, 20:24] = 129
        for coloured in ({3}, {0}, {2, 3}, {0, 1, 2, 4, 5, 6}):
            given = (clean.Picture(picture, [tinge, grey] if number in coloured else []) for number, picture in enumerate(noisy))
            for picture in clean.denoise(given, HEIGHT, WIDTH, "strong"):
                for plane in picture.chroma:
                    self.assertLess(np.abs(plane - 128).max(), 1.5)

    def test_a_single_picture_is_left_alone(self):
        one = grain(scene(1), 7)
        self.assertEqual(distance(denoised(one)[0].luma, one[0]), 0)


class FlickerTests(unittest.TestCase):
    def setUp(self):
        self.film = scene(60)
        self.random = np.random.default_rng(4)

    def lit(self, light):
        light = np.asarray(light, np.float32)
        light = light.reshape(len(light), *(light.shape[1:] or (1, 1)))
        return np.clip((self.film[:len(light)] - clean.BLACK) * light + clean.BLACK, 0, 255).astype(np.float32)

    def left(self, pictures, light):
        return float(np.std(brightness(pictures) / brightness(self.lit(light))))

    def test_flicker_goes(self):
        flicker = np.exp(self.random.normal(0, 0.06, 60))
        self.assertLess(self.left(evened(self.lit(flicker)), np.ones(60)), 0.02)

    def test_a_fade_stays_a_fade_to_its_last_picture(self):
        fade = np.linspace(1, 0.1, 60)
        self.assertLess(np.abs(brightness(evened(self.lit(fade))) / brightness(self.lit(fade)) - 1).max(), 0.02)
        flicker = np.exp(self.random.normal(0, 0.05, 60))
        self.assertLess(self.left(evened(self.lit(fade * flicker)), fade), 0.02)

    def test_a_lamp_that_is_switched_on_stays_sudden(self):
        lamp = np.where(np.arange(60) < 30, 0.6, 1.0)
        seen = brightness(evened(self.lit(lamp * np.exp(self.random.normal(0, 0.03, 60)))))
        self.assertGreater(seen[30] / seen[29], 1.5)

    def test_flicker_in_one_corner_is_evened_there(self):
        places = np.ones((60, 2, 3), np.float32)
        places[:, 0, 0] = np.exp(self.random.normal(0, 0.1, 60))
        light = np.stack([cv2.resize(place, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) for place in places])
        before, after = self.lit(light), evened(self.lit(light))
        corner = lambda pictures: float(np.std(brightness(pictures[:, :36, :36]) / brightness(self.film[:, :36, :36])))
        self.assertLess(corner(after), 0.45 * corner(before))

    def test_a_steady_film_stays_as_it_is(self):
        self.assertLess(distance(evened(self.film), self.film), 0.6)

    def test_the_light_of_one_scene_does_not_change_the_next(self):
        dark = self.film[:20] * 0.4
        result = evened(np.concatenate([self.film[:20], 250 - dark]).astype(np.float32))
        self.assertLess(distance(result[20:], 250 - dark), 1.0)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.place = Path(self.folder.name)
        self.ffmpeg = find_ffmpeg(None)

    def film(self, name, *options, size=f"{WIDTH}x{HEIGHT}", rate="24000/1001", sound=True):
        path = self.place / name
        tone = ["-f", "lavfi", "-i", "sine=440"] if sound else []
        subprocess.run([self.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}", *tone,
                        "-frames:v", "14", "-shortest", *options, str(path)], check=True)
        return path

    def about(self, path):
        probe = subprocess.run([ffprobe_for(self.ffmpeg), "-v", "error", "-count_packets", "-show_streams", "-of", "json", str(path)],
                               check=True, capture_output=True, text=True)
        streams = json.loads(probe.stdout)["streams"]
        return next(stream for stream in streams if stream["codec_type"] == "video"), [stream for stream in streams if stream["codec_type"] == "audio"]

    def test_both_steps_keep_size_rate_length_colours_and_sound(self):
        source = self.film("film ä.mkv", "-vf", "setsar=8/9,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv", "-c:v", "ffv1", "-c:a", "flac")
        before, _ = self.about(source)
        noise = self.place / "noise.mkv"
        denoise_video.run(source, noise, method="motion", preset="balanced", intermediate_profile="high", ffmpeg=self.ffmpeg)
        flicker = deflicker_video.run(source, {"method": "motion"}, "high", output=self.place / "flicker.mkv")
        for result in (noise, flicker):
            after, sound = self.about(result)
            for key in ("width", "height", "avg_frame_rate", "sample_aspect_ratio", "color_space", "color_transfer", "color_primaries", "color_range", "nb_read_packets"):
                self.assertEqual(after.get(key), before.get(key), (result.name, key))
            self.assertEqual(after["pix_fmt"], "yuv420p10le")
            self.assertEqual(len(sound), 1)

    def test_odd_sizes_full_range_and_files_without_sound(self):
        odd = self.film("odd.mkv", "-vf", "scale=101:77,format=bgr0", "-c:v", "ffv1", sound=False)
        full = self.film("full.mov", "-pix_fmt", "yuvj422p", "-c:v", "mjpeg", "-q:v", "2", "-c:a", "pcm_s16le")
        for source in (odd, full):
            target = self.place / f"{source.stem}_clean.mkv"
            count = clean.clean_video(self.ffmpeg, source, target, work="noise")
            self.assertEqual(count, 14)
            mean = lambda path: np.frombuffer(subprocess.run([self.ffmpeg, "-v", "error", "-i", str(path), "-vf", "format=rgb24,scale=8:6:flags=area", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout, np.uint8).astype(float)
            self.assertLess(np.abs(mean(source) - mean(target)).mean(), 5, source.name)
            self.assertEqual((self.about(target)[0]["width"], self.about(target)[0]["height"]), (self.about(source)[0]["width"], self.about(source)[0]["height"]))

    def test_a_broken_film_leaves_no_result(self):
        source = self.place / "broken.mkv"
        source.write_bytes(b"this is no film")
        target = self.place / "result.mkv"
        with self.assertRaises(Exception):
            denoise_video.run(source, target, method="motion", preset="balanced", intermediate_profile="high", ffmpeg=self.ffmpeg)
        self.assertEqual([path.name for path in self.place.iterdir()], ["broken.mkv"])


if __name__ == "__main__":
    unittest.main()
