"""The finished film shows the colours that were approved, also in players that ignore how they are stored."""
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import colorize_video
import final_composite
import upscale_video
from common import file_fingerprint, find_ffmpeg, stored_colours

COLOURS = [(190, 60, 60), (60, 150, 60), (60, 80, 190)]
FRAMES = 6


def stripes(width, height):
    picture = np.zeros((height, width, 3), np.uint8)
    for index, colour in enumerate(COLOURS):
        picture[:, index * width // 3:(index + 1) * width // 3] = colour
    return picture


def as_grey(picture):
    """The grey picture of the same lightness, which is what the colouring keeps of the source."""
    lab = cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lab[..., 1:] = 0
    return np.round(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255).astype(np.uint8)


class FilmColourTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir, self.ffmpeg = Path(folder.name), find_ffmpeg()

    def film(self, width, height, *options):
        """Source and colour layer put together by the real last step."""
        source, silent, colour, film = (self.dir / name for name in ('film.mkv', 'silent.mkv', 'colour.mkv', 'finished.mp4'))
        picture = stripes(width, height)
        for path, image in ((silent, as_grey(picture)), (colour, picture)):
            colorize_video.write_frames_to_video(self.ffmpeg, [image] * FRAMES, path, 24, width, height)
        subprocess.run([self.ffmpeg, '-v', 'error', '-y', '-i', str(silent), '-f', 'lavfi', '-t', '0.25', '-i', 'sine', '-c:v', 'copy',
                        str(source)], check=True)
        arguments = final_composite.build_parser().parse_args([
            '--source', str(source), '--colorized', str(colour), '--output', str(film), '--saturation', '100', *options])
        with redirect_stdout(StringIO()):
            final_composite.run(arguments)
        return film

    def seen(self, path, matrix):
        """Middle of each stripe, for a player that takes this matrix for granted."""
        info = colorize_video.video_info(path)
        raw = subprocess.run([self.ffmpeg, '-v', 'error', '-i', str(path), '-vf', f'scale=in_color_matrix={matrix}:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24',
                              '-frames:v', '1', '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
        picture = np.frombuffer(raw, np.uint8).reshape(info['height'], info['width'], 3)
        return np.array([picture[info['height'] // 2, info['width'] * place // 6] for place in (1, 3, 5)], int)

    def assert_colours(self, path, matrix):
        self.assertEqual(stored_colours(self.ffmpeg, path), matrix)
        self.assertLessEqual(np.abs(self.seen(path, matrix) - COLOURS).max(), 6, path.name)

    def test_the_finished_film_has_the_colours_of_the_colour_layer(self):
        for size, matrix in (((384, 720), 'bt709'), ((384, 288), 'smpte170m')):
            with self.subTest(size):
                self.assert_colours(self.film(*size, '--force'), matrix)

    def test_half_the_colour_leaves_the_brightness_alone(self):
        film = self.film(384, 288, '--color-opacity', '50')
        grey = as_grey(np.uint8([COLOURS]))[0].astype(int)
        halfway = (np.array(COLOURS) + grey) / 2
        self.assertLessEqual(np.abs(self.seen(film, 'smpte170m') - halfway).max(), 6)

    def test_upscaling_keeps_the_colours_of_an_hd_film(self):
        film, chunk, render, output = self.film(384, 720), *(self.dir / name for name in ('chunk.mkv', 'render.mkv', 'large.mp4'))
        upscale_video.split_video_chunk(self.ffmpeg, film, chunk, 0, FRAMES, 24, True, file_fingerprint(film))
        self.assert_colours(chunk, 'smpte170m')
        # A model's render: RGB again, stored as BT.709, which the video nodes of ComfyUI do.
        subprocess.run([self.ffmpeg, '-v', 'error', '-i', str(chunk), '-vf',
                        f"format=gbrp,scale=768:1440:out_color_matrix=bt709:out_range=tv,format=yuv420p10le,{upscale_video.tag_colours('bt709')}",
                        '-c:v', 'ffv1', str(render)], check=True)
        upscale_video.encode_upscale_delivery(self.ffmpeg, render, output)
        self.assert_colours(output, 'bt709')
        with redirect_stdout(StringIO()):
            upscale_video.blend_upscale_delivery(self.ffmpeg, film, render, output, 768, 1440, 24.0, [], 0.5, True)
        self.assert_colours(output, 'bt709')

    def test_joined_shots_may_store_their_colours_differently(self):
        """One shot from this program, one stored like HD video: the film shows the same colours in both."""
        picture, shots = stripes(384, 288), [self.dir / name for name in ('one.mkv', 'two.mkv', 'three.mkv')]
        for path in shots:
            colorize_video.write_frames_to_video(self.ffmpeg, [picture] * FRAMES, path, 24, 384, 288)
        hd = self.dir / 'hd.mkv'
        subprocess.run([self.ffmpeg, '-v', 'error', '-i', str(shots[1]), '-vf', upscale_video.store_colours('bt709'),
                        *colorize_video.working_codec_args(), str(hd)], check=True)
        film = self.dir / 'film.mkv'
        for join in (lambda: colorize_video.stitch(self.ffmpeg, [shots[0], hd, shots[2]], film, 24.0),
                     lambda: upscale_video.stitch_chunks(self.ffmpeg, [shots[0], hd, shots[2]], shots[0], film, 3 * FRAMES)):
            with redirect_stdout(StringIO()):
                join()
            self.assertEqual(colorize_video.video_info(film)['frames'], 3 * FRAMES)
            raw = subprocess.run([self.ffmpeg, '-v', 'error', '-i', str(film), '-vf', 'format=rgb24', '-f', 'rawvideo', '-'],
                                 capture_output=True, check=True).stdout
            frames = np.frombuffer(raw, np.uint8).reshape(-1, 288, 384, 3)[:, 144, [64, 192, 320]].astype(int)
            self.assertEqual(len(frames), 3 * FRAMES)
            self.assertLessEqual(np.abs(frames - COLOURS).max(), 6)


if __name__ == '__main__':
    unittest.main()
