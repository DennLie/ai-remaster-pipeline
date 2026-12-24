"""The subtitles of the source film are in the finished film, at the right moment, in every format that can hold them."""
import contextlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import create_audio_track
import film_file
import film_format
import film_subtitles
import final_composite
import upscale_video
from common import find_ffmpeg
from stream_copy import count_video_packets

from ai_remaster_gui import media
from ai_remaster_gui.runtime_settings import default_settings

FFMPEG = find_ffmpeg()
SRT = """1
00:00:00,500 --> 00:00:01,500
Erste <i>Zeile</i>
zweite Zeile

2
00:00:03,000 --> 00:00:05,000
1914

3
00:00:07,000 --> 00:00:09,500
Ende
"""
ASS = """[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,0

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,Hello there
"""
RUN = lambda *command: subprocess.run([FFMPEG, '-v', 'error', '-y', *map(str, command)], check=True)


def pictures(times):
    """Subtitles of a Blu-ray disc: a white bar for each of these times."""
    found, width, height = b'', 64, 16
    for number, (begin, end) in enumerate(times):
        window = struct.pack('>BBHHHH', 1, 0, 100, 200, width, height)
        image = struct.pack('>HH', width, height) + bytes([0, 0x80 | (width - 1), 1, 1, 0, 0]) * height
        shown = [(0x16, struct.pack('>HHBHBBBBHBBHH', 320, 240, 16, 2 * number, 0x80, 0, 0, 1, 0, 0, 0, 100, 200)), (0x17, window),
                 (0x14, bytes([0, 0, 1, 235, 128, 128, 255])), (0x15, struct.pack('>HBB', 0, 0, 0xC0) + len(image).to_bytes(3, 'big') + image), (0x80, b'')]
        gone = [(0x16, struct.pack('>HHBHBBBB', 320, 240, 16, 2 * number + 1, 0, 0, 0, 0)), (0x17, window), (0x80, b'')]
        for time, segments in ((begin, shown), (end, gone)):
            for kind, data in segments:
                found += b'PG' + struct.pack('>IIBH', round(time * 90000), 0, kind, len(data)) + data
    return found


def times(film, track=0):
    """Start and end of every line, and its text."""
    text = subprocess.run([FFMPEG, '-v', 'error', '-i', str(film), '-map', f'0:s:{track}', '-f', 'srt', '-'], capture_output=True, text=True, check=True).stdout
    cues = []
    for cue in text.strip().split('\n\n'):
        _number, clock, *lines = cue.split('\n')
        begin, end = (sum(float(part.replace(',', '.')) * scale for part, scale in zip(moment.split(':'), (3600, 60, 1))) for moment in clock.split(' --> '))
        cues.append((round(begin, 2), round(end, 2), ' '.join(lines)))
    return cues


class SubtitleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        (cls.folder / 'german.srt').write_text(SRT, encoding='utf-8')
        (cls.folder / 'english.ass').write_text(ASS, encoding='utf-8')
        (cls.folder / 'french.sup').write_bytes(pictures([(0, 2), (5, 6)]))
        cls.source = cls.folder / 'source.mkv'
        RUN('-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=24:duration=10', '-f', 'lavfi', '-i', 'sine=duration=10:sample_rate=48000',
            *(part for name in ('german.srt', 'english.ass', 'french.sup') for part in ('-i', cls.folder / name)), *(part for number in range(5) for part in ('-map', number)),
            '-c:v', 'libx264', '-c:a', 'flac', '-c:s', 'copy', '-metadata:s:s:0', 'language=ger', '-metadata:s:s:1', 'language=eng', '-metadata:s:s:1', 'title=English signs',
            '-metadata:s:s:2', 'language=fre', '-disposition:s:0', 'default', '-disposition:s:1', 'forced', cls.source)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def part(self, start=0.0, length=10.0):
        """Working file and subtitles for a part of the film, as the program makes them."""
        subtitles, picture = self.out / f'{start}.mks', self.out / f'{start}_part.mkv'
        film_subtitles.collect(FFMPEG, self.source, subtitles, start, length)
        RUN('-ss', start, '-t', length, '-i', self.source, '-map', '0:v', '-map', '0:a', '-c:v', 'libx264', '-c:a', 'flac', picture)
        return picture, subtitles

    def film(self, picture, subtitles, film=''):
        base = self.out / f'{picture.stem}_film.mp4'
        output = Path(film_format.film_path(str(base), film)) if film else base.with_suffix('.mkv')
        with contextlib.redirect_stdout(io.StringIO()) as said:
            film_file.run(film_file.build_parser().parse_args(['--input', str(picture), '--output', str(output), '--film-format', film, '--subtitles', str(subtitles)]))
        return output, said.getvalue()

    def test_whole_film_and_part_have_the_lines_at_their_moment(self):
        whole = [(0.5, 1.5, 'Erste <i>Zeile</i> zweite Zeile'), (3, 5, '1914'), (7, 9.5, 'Ende')]
        for start, length, german, english in ((0.0, 10.0, whole, [(4, 6, 'Hello there')]), (4.0, 4.0, [(0, 1, '1914'), (3, 4, 'Ende')], [(0, 2, 'Hello there')])):
            picture, subtitles = self.part(start, length)
            for film in ('', *film_format.FORMATS):
                with self.subTest(film or 'mkv', start=start):
                    output, said = self.film(picture, subtitles, film)
                    self.assertEqual([times(output), times(output, 1)], [german, english])
                    tracks = film_subtitles.tracks(FFMPEG, output)
                    self.assertEqual([track['language'] for track in tracks], ['ger', 'eng'] if film else ['ger', 'eng', 'fre'])
                    self.assertEqual([track['codec'] for track in tracks[:2]], ['mov_text'] * 2 if film else ['subrip', 'ass'])
                    self.assertIn('default', tracks[0]['flags'])
                    self.assertNotIn('default', tracks[1]['flags'])
                    self.assertEqual(count_video_packets(FFMPEG, output), length * 24)
                    self.assertAlmostEqual(media.video_metrics(output)['duration'], length, delta=0.05)
                    if film:
                        self.assertIn(f'Subtitles left out: fre is made of pictures, not text, and an {output.suffix[1:].upper()} file can only hold text.', said)
                    self.assertIn('Subtitles taken over: ger, English signs', said)
                    self.assertEqual([path.name for path in self.out.iterdir() if '.partial' in path.name], [])

    def test_subtitles_that_are_pictures_move_with_the_part(self):
        _picture, subtitles = self.part(4.0, 4.0)
        found = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 's:2', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', str(subtitles)],
                               capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([round(float(time.strip(',')), 2) for time in found], [1, 2])

    def test_a_part_without_a_line_gives_a_film_without_subtitles(self):
        silent = self.out / 'silent.mkv'
        RUN('-i', self.source, '-map', '0:v', '-map', '0:s:0', '-c', 'copy', silent)
        subtitles = self.out / 'none.mks'
        film_subtitles.collect(FFMPEG, silent, subtitles, 1.6, 1.0)
        self.assertFalse(subtitles.exists())
        output, said = self.film(self.part()[0], subtitles, 'h264')
        self.assertEqual((film_subtitles.tracks(FFMPEG, output), 'ubtitles' in said), ([], False))

    def test_a_broken_track_costs_neither_the_film_nor_the_other_tracks(self):
        told = []
        run = film_subtitles._run
        with mock.patch.object(film_subtitles, '_run', side_effect=lambda command: 'Invalid data found' if '0:s:1' in command else run(command)):
            film_subtitles.collect(FFMPEG, self.source, self.out / 'some.mks', 0, 10, told.append)
        self.assertEqual([track['language'] for track in film_subtitles.tracks(FFMPEG, self.out / 'some.mks')], ['ger', 'fre'])
        self.assertEqual(told, ['Subtitles left out: English signs could not be read (Invalid data found).'])
        told.clear()
        with mock.patch.object(film_subtitles, '_run', side_effect=lambda command: 'Unrecognized option' if '-copypriorss' in command else run(command)):
            film_subtitles.collect(FFMPEG, self.source, self.out / 'text.mks', 4, 4, told.append)
        self.assertEqual([track['language'] for track in film_subtitles.tracks(FFMPEG, self.out / 'text.mks')], ['ger', 'eng'])
        self.assertEqual(told, ['Subtitles left out: fre could not be read (Unrecognized option).'])
        picture, subtitles = self.part()
        with mock.patch.object(film_subtitles, '_run', side_effect=lambda command: 'No such codec' if 'mov_text' in command and '0:s:0' in command else run(command)):
            output, said = self.film(picture, subtitles, 'h264')
        self.assertEqual([track['language'] for track in film_subtitles.tracks(FFMPEG, output)], ['eng'])
        self.assertIn('Subtitles left out: ger could not be converted (No such codec).', said)

    def test_every_step_that_ends_the_film_lays_them_in(self):
        picture, subtitles = self.part(4.0, 4.0)
        wanted = [(0, 1, '1914'), (3, 4, 'Ende')]
        colour, sound = self.out / 'colour.mkv', self.out / 'sound.wav'
        RUN('-i', picture, '-an', '-c', 'copy', colour)
        RUN('-i', picture, '-vn', sound)
        for film in film_format.FORMATS:
            output = Path(film_format.film_path(str(self.out / 'end.mp4'), film))
            with self.subTest(film, step='recomposition'), contextlib.redirect_stdout(io.StringIO()):
                final_composite.run(final_composite.build_parser().parse_args(
                    ['--source', str(picture), '--colorized', str(colour), '--output', str(output), '--encoder', film, '--subtitles', str(subtitles)]))
                self.assertEqual((times(output), count_video_packets(FFMPEG, output)), (wanted, 96))
            for step in ('soundtrack', 'upscale', 'blend'):
                with self.subTest(film, step=step), contextlib.redirect_stdout(io.StringIO()):
                    prepared = film_subtitles.fitting(FFMPEG, subtitles, output)
                    if step == 'soundtrack':
                        create_audio_track.mux_audio(FFMPEG, picture, sound, output, film, prepared)
                    elif step == 'upscale':
                        upscale_video.encode_upscale_delivery(FFMPEG, picture, output, film, prepared)
                    else:
                        upscale_video.blend_upscale_delivery(FFMPEG, picture, picture, output, 96, 64, 24.0, [], 0.5, False, film, prepared)
                    self.assertEqual((times(output), count_video_packets(FFMPEG, output)), (wanted, 96))

    def test_a_finished_film_gets_them_without_being_encoded_again(self):
        picture, subtitles = self.part()
        picture_of = lambda path: subprocess.run([FFMPEG, '-v', 'error', '-i', str(path), '-map', '0:v', '-c', 'copy', '-f', 'md5', '-'], capture_output=True, check=True).stdout
        for film in film_format.FORMATS:
            with self.subTest(film):
                output, _said = self.film(picture, '', film)
                before, signed = picture_of(output), json.loads(Path(f'{output}.sig.json').read_text())
                self.assertEqual(film_subtitles.tracks(FFMPEG, output), [])
                self.assertNotIn('subtitles', signed)
                self.assertIn('Reuse finished film', self.film(picture, subtitles, film)[1])
                self.assertEqual((len(times(output)), picture_of(output)), (3, before))
                changed = output.stat().st_mtime_ns
                self.film(picture, subtitles, film)
                self.assertEqual(output.stat().st_mtime_ns, changed, 'nothing to do the second time')
                self.film(picture, '', film)
                self.assertEqual((film_subtitles.tracks(FFMPEG, output), picture_of(output)), ([], before))

    def test_a_repaired_film_is_as_long_as_before_so_the_lines_still_fit(self):
        # Uneven pictures, halves of television, and pictures stored twice.
        for repair, stored in (('even@24', 'null'), ('pair@tff@25', 'setpts=N/(25*TB)'), ('whole@tff@25', 'setpts=N/(25*TB)'), ('film@tff@24000/1001', 'fps=30000/1001'),
                               ('once@16@24', "select='mod(n,3)',setpts=N/(16*TB),fps=24")):
            with self.subTest(repair):
                source = self.out / 'uneven.mkv'
                rate = {'even': '24', 'pair': '25', 'whole': '25', 'film': '30000/1001', 'once': '24'}[repair.split('@')[0]]
                RUN('-f', 'lavfi', '-i', 'testsrc2=size=320x240:rate=24:duration=6', '-vf', stored, '-r', rate, '-t', '6', '-c:v', 'libx264', source)
                settings = default_settings(include_newest_source=False)
                settings['global'].update(source=str(source), source_frames=repair)
                before = float(media._probe_video_metrics(source)['duration'])
                with mock.patch.object(media, 'ROOT', self.out), mock.patch.object(media.state, 'APP'):
                    media.ensure_source_section_clip(settings)
                    copy = media.source_section_output_for(settings)
                self.assertAlmostEqual(media._probe_video_metrics(copy)['duration'], before, delta=0.1)


if __name__ == '__main__':
    unittest.main()
