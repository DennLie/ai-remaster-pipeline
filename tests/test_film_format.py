"""A finished film can be a file for every player, a 10-bit film or a master, and keeps picture, colours and sound in each."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import create_audio_track
import film_file
import film_format
import final_composite
import upscale_video
from common import find_ffmpeg

FFMPEG = find_ffmpeg()
FRAMES, WIDTH, HEIGHT = 12, 640, 720
# Codec, tag, points, matrix, sound
WANTED = {
    'h264': ('h264', 'avc1', 'yuv420p', 'aac'),
    'hevc10': ('hevc', 'hvc1', 'yuv420p10le', 'aac'),
    'prores': ('prores', 'apch', 'yuv422p10le', 'pcm_s24le'),
}


def sky(path, width=WIDTH, colour=False, sound=True, height=HEIGHT):
    """A soft gradient over 200 of the 1024 steps of 10 bit, about 50 in 8 bit."""
    planes = [np.tile(np.linspace(300, 500, width).round(), (height, 1)), *(np.full((height, width), level) for level in ((560, 470) if colour else (512, 512)))]
    raw = b''.join(plane.astype('<u2').tobytes() for plane in planes) * FRAMES
    subprocess.run([
        FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv444p10le', '-s', f'{width}x{height}', '-r', '24', '-i', '-',
        *(['-f', 'lavfi', '-t', '0.5', '-i', 'sine=sample_rate=48000', '-c:a', 'flac'] if sound else []),
        '-vf', 'setparams=range=tv:colorspace=smpte170m:color_primaries=bt709:color_trc=bt709', '-c:v', 'ffv1', str(path)], input=raw, check=True)
    return path


def facts(path):
    streams = json.loads(subprocess.run(
        ['ffprobe', '-v', 'error', '-count_packets', '-show_streams', '-of', 'json', str(path)], capture_output=True, text=True, check=True).stdout)['streams']
    return {stream['codec_type']: stream for stream in streams}


def middle(path):
    """The middle line of one picture, in 10 bit."""
    width, height = final_composite.probe_dimensions(FFMPEG, path)
    raw = subprocess.run([FFMPEG, '-v', 'error', '-i', str(path), '-vf', "select='eq(n,5)',format=yuv444p10le", '-frames:v', '1', '-f', 'rawvideo', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, '<u2').reshape(3, height, width)[:, height // 2].astype(int)


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()) as said:
        yield said


class FilmFormatTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def assert_film(self, path, film, colours='bt709'):
        found = facts(path)
        picture, sound = found['video'], found['audio']
        self.assertEqual((picture['codec_name'], picture['codec_tag_string'], picture['pix_fmt'], sound['codec_name']), WANTED[film])
        self.assertEqual((picture['color_space'], picture['color_primaries'], picture['color_transfer']), (colours, 'bt709', 'bt709'))
        if film != 'prores':  # the format has no field for it and is always limited
            self.assertEqual(picture['color_range'], 'tv')
        self.assertEqual(int(picture['nb_read_packets']), FRAMES)
        self.assertAlmostEqual(float(sound['duration']), 0.5, delta=0.05)
        self.assertEqual(path.suffix, '.mov' if film == 'prores' else '.mp4')
        steps = len(np.unique(middle(path)[0]))
        if film == 'h264':
            self.assertLess(steps, 70)
        else:
            self.assertGreater(steps, 180, 'every step of the 10-bit picture is still there')

    def composite(self, film, *options, name='film.mp4'):
        output = Path(film_format.film_path(str(self.folder / name), film))
        with quiet():
            final_composite.run(final_composite.build_parser().parse_args(
                ['--source', str(self.folder / 'source.mkv'), '--output', str(output), '--saturation', '100', '--encoder', film, *map(str, options)]))
        return output

    def test_recomposition_keeps_ten_bit_from_end_to_end(self):
        sky(self.folder / 'source.mkv')
        colour, wide = sky(self.folder / 'colour.mkv', colour=True, sound=False), sky(self.folder / 'wide.mkv', 1280, sound=False)
        for film in film_format.FORMATS:
            for name, options, matrix in (
                ('colour', ['--colorized', colour, '--color-luminance', '30'], 'bt709'),
                ('wider', ['--outpainted', wide], 'smpte170m' if film == 'h264' else 'bt709'),
            ):
                with self.subTest(film, options=name):
                    output = self.composite(film, *options, name=f'{name}.mp4')
                    self.assert_film(output, film, matrix)
                    if name == 'wider' and film != 'h264':
                        centre = middle(output)[0][320 + 80:320 + 560] - middle(self.folder / 'source.mkv')[0][80:560]
                        self.assertLessEqual(np.abs(centre).max(), 6, 'the original is still the original')

    def test_every_format_shows_the_same_colours(self):
        sky(self.folder / 'source.mkv')
        colour = sky(self.folder / 'colour.mkv', colour=True, sound=False)
        shown = {film: middle(self.composite(film, '--colorized', colour)) for film in film_format.FORMATS}
        for film in ('hevc10', 'prores'):
            self.assertLessEqual(np.abs(shown[film] - shown['h264']).max(), 8, film)

    def test_upscaling_and_blending_deliver_the_format(self):
        render, source = sky(self.folder / 'render.mkv'), sky(self.folder / 'source.mkv')
        for film in film_format.FORMATS:
            for strength in (1.0, 0.5):
                with self.subTest(film, strength=strength):
                    output = Path(film_format.film_path(str(self.folder / f'up{strength}.mp4'), film))
                    with quiet():
                        if strength == 1.0:
                            upscale_video.encode_upscale_delivery(FFMPEG, render, output, film)
                        else:
                            upscale_video.blend_upscale_delivery(FFMPEG, source, render, output, WIDTH, HEIGHT, 24.0, [], strength, False, film)
                    self.assert_film(output, film)

    def test_the_soundtrack_goes_onto_a_film_in_the_format(self):
        source, sound = sky(self.folder / 'source.mkv'), self.folder / 'sound.wav'
        subprocess.run([FFMPEG, '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=duration=0.5:sample_rate=44100', str(sound)], check=True)
        for film in film_format.FORMATS:
            with self.subTest(film):
                output = Path(film_format.film_path(str(self.folder / 'sound.mp4'), film))
                create_audio_track.mux_audio(FFMPEG, source, sound, output, film)
                self.assert_film(output, film)
                again = output.with_stem('again')
                create_audio_track.mux_audio(FFMPEG, output, sound, again, film)
                hashes = [subprocess.run([FFMPEG, '-v', 'error', '-i', str(path), '-map', '0:v', '-c', 'copy', '-f', 'md5', '-'], capture_output=True, check=True).stdout
                          for path in (output, again)]
                self.assertEqual(*hashes, 'a picture that is in the format already is copied')

    def film_file(self, film, *options):
        base = self.folder / 'restored.mp4'
        output = Path(film_format.film_path(str(base), film)) if film else base.with_suffix('.mkv')
        with quiet() as said:
            film_file.run(film_file.build_parser().parse_args(['--input', str(self.folder / 'source.mkv'), '--output', str(output), '--film-format', film, *options]))
        return output, said.getvalue()

    def test_a_restored_film_becomes_a_film_file(self):
        source = sky(self.folder / 'source.mkv')
        for film in film_format.FORMATS:
            with self.subTest(film):
                output, said = self.film_file(film)
                self.assert_film(output, film)
                self.assertIn('Writing the finished film: 100%', said)
                self.assertIn('Reuse finished film', self.film_file(film)[1])
        output, _said = self.film_file('')
        self.assertEqual(facts(output)['video']['codec_name'], 'ffv1')
        np.testing.assert_array_equal(middle(output), middle(source))

    def test_smaller_films_keep_the_colours_of_their_size(self):
        sky(self.folder / 'source.mkv', height=480)
        for film in film_format.FORMATS:
            with self.subTest(film):
                self.assert_film(self.film_file(film)[0], film, 'smpte170m')

    def test_full_hd_as_a_master(self):
        sky(self.folder / 'source.mkv', 1920, height=1080)
        output, _said = self.film_file('prores')
        self.assert_film(output, 'prores')
        self.assertEqual([facts(output)['video'][side] for side in ('width', 'height', 'r_frame_rate')], [1920, 1080, '24/1'])

    def test_nothing_changes_for_the_film_that_plays_everywhere(self):
        self.assertEqual(film_format.codec_args('h264'), ['-c:v', 'libx264', '-crf', '16', '-preset', 'slow', '-pix_fmt', 'yuv420p'])
        self.assertEqual(film_format.film_path('output/a_recomp_1.mp4', 'h264'), 'output/a_recomp_1.mp4')
        self.assertEqual(film_format.film_path('output/a_recomp_1.mp4', ''), 'output/a_recomp_1.mp4')
        old = create_audio_track.build_parser().parse_args(['--input', 'a.mp4', '--output', 'b.mp4'])
        self.assertNotIn('film_format', create_audio_track.signature(old, sky(self.folder / 'source.mkv')))

    def test_a_missing_encoder_is_said_in_plain_words_before_the_work(self):
        film_format._encoder_help.cache_clear()
        self.addCleanup(film_format._encoder_help.cache_clear)
        for answer in ("Codec 'libx265' is not recognized by FFmpeg.\n", 'Encoder libx265 [libx265 H.265 / HEVC]:\n    Supported pixel formats: yuv420p yuv422p yuv444p\n'):
            film_format._encoder_help.cache_clear()
            with self.subTest(answer), mock.patch.object(film_format.subprocess, 'run', return_value=mock.Mock(stdout=answer)):
                said = film_format.problem('ffmpeg', 'hevc10')
                self.assertIn('cannot write HEVC 10 bit', said)
                self.assertIn('Choose another film format', said)
                with self.assertRaisesRegex(SystemExit, 'cannot write HEVC'):
                    film_format.require('ffmpeg', 'hevc10')
        film_format._encoder_help.cache_clear()
        self.assertEqual([film_format.problem(FFMPEG, film) for film in film_format.FORMATS], ['', '', ''])


if __name__ == '__main__':
    unittest.main()
