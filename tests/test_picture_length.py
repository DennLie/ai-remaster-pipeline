"""The picture decides how long a video is: no stage may lose, add or hold frames because of its sound."""
import argparse
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cleanup_video
import create_audio_track
import final_composite
import upscale_video
from common import file_fingerprint, find_ffmpeg, video_info
from prepare_outpaint_input import probe_video
from stream_copy import count_video_packets

FFMPEG = find_ffmpeg()


def clip(path, frames=48, sound=None, codec='flac', rate='24', size='96x64'):
    sound_args = ['-f', 'lavfi', '-i', f'sine=duration={sound}:sample_rate=48000', '-c:a', codec] if sound else []
    video = ['-f', 'lavfi', '-i', f'testsrc2=size={size}:rate={rate},trim=end_frame={frames}']
    subprocess.run([FFMPEG, '-v', 'error', '-y', *video, *sound_args, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)],
                   check=True)
    return path


def sound_of(path):
    done = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'packet=pts_time,duration_time:stream=codec_name',
                           '-of', 'csv=p=0', str(path)], capture_output=True, text=True, check=True).stdout.split()
    start, length = done[-2].split(',')[:2]
    return done[-1].strip(','), float(start) + float(length)


class PictureLengthTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_frame_count_ignores_longer_sound(self):
        for rate in ('24', '24000/1001', '18'):
            path = clip(self.folder / f'{rate[:2]}.mkv', 48, 5, rate=rate)
            self.assertEqual((video_info(path)['frames'], probe_video(path)['frames']), (48, 48))
            # Working files keep the name of the finished film, but are Matroska inside.
            renamed = path.replace(path.with_suffix('.mp4'))
            self.assertEqual((video_info(renamed)['frames'], probe_video(renamed)['frames']), (48, 48))

    def test_sound_never_changes_the_length_of_an_upscale(self):
        picture = clip(self.folder / 'picture.mkv')
        for name, seconds in (('short', 1.2), ('long', 6)):
            with self.subTest(name):
                sound = clip(self.folder / f'{name}.mkv', 48, seconds)
                output = self.folder / f'{name}_out.mkv'
                upscale_video.mux_audio(FFMPEG, picture, sound, output)
                self.assertEqual(count_video_packets(FFMPEG, output), 48)
                self.assertAlmostEqual(sound_of(output)[1], min(seconds, 2), delta=0.12)
                delivery = self.folder / f'{name}_delivery.mp4'
                upscale_video.blend_upscale_delivery(FFMPEG, sound, picture, delivery, 96, 64, 24.0, [], 0.5)
                self.assertEqual(count_video_packets(FFMPEG, delivery), 48)

    def test_soundtrack_stage_keeps_every_frame(self):
        for seconds in (1.2, 6):
            output = create_audio_track.mux_audio(FFMPEG, clip(self.folder / 'film.mp4'), clip(self.folder / 'mix.mkv', 2, seconds),
                                                  self.folder / 'out.mp4')
            self.assertEqual(count_video_packets(FFMPEG, output), 48)

    def test_composite_is_saved_when_the_sound_ends_early(self):
        for seconds in (1.2, 6):
            with self.subTest(seconds):
                source = clip(self.folder / 'source.mkv', 48, seconds)
                output = self.folder / f'composite{seconds}.mp4'
                args = final_composite.build_parser().parse_args(['--source', str(source), '--output', str(output), '--force'])
                self.assertEqual(final_composite.run(args), 0)
                self.assertEqual(count_video_packets(FFMPEG, output), 48)

    def test_cleanup_copies_the_sound_and_holds_no_extra_frames(self):
        source = clip(self.folder / 'source.mkv', 48, 5)
        cleaned = clip(self.folder / 'cleaned.mkv', 46, size='192x128')
        output = self.folder / 'out.mkv'
        cleanup_video.finalize_output(FFMPEG, cleaned, source, output, probe_video(source))
        self.assertEqual(count_video_packets(FFMPEG, output), 48)
        self.assertEqual(sound_of(output)[0], 'flac')
        with self.assertRaisesRegex(RuntimeError, 'only 10 of 48'):
            cleanup_video.finalize_output(FFMPEG, clip(cleaned, 10), source, output, probe_video(source))


class UpscaleChunkTests(unittest.TestCase):
    def upscale(self, folder, lost):
        """Run the chunked upscale with a model that returns ``lost`` frames too few per chunk."""
        source, output = folder / 'source.mkv', folder / 'out.mkv'
        if not source.exists():
            clip(source, 60, 4)

        def model(args, chunk, partial, width, height):
            subprocess.run([FFMPEG, '-v', 'error', '-y', '-i', str(chunk), '-frames:v', str(video_info(chunk)['frames'] - lost),
                            '-vf', f'scale={width}:{height}', str(partial)], check=True)
        args = argparse.Namespace(ffmpeg=None, fps=0, chunk_seconds=1, overlap_frames=2, force=False)
        with mock.patch.object(upscale_video, 'flashvsr_run', model), mock.patch.object(upscale_video, 'ROOT', folder), \
                mock.patch.object(upscale_video, 'signature', return_value={'v': 1}), \
                mock.patch.object(upscale_video, 'upscale_chunk_dir', return_value=folder / 'chunks'):
            upscale_video.chunked_standard_upscale_run(args, source, output, 192, 128, video_info(source), file_fingerprint(source), 'flashvsr')
        return output

    def test_a_chunk_that_comes_back_short_never_shortens_the_film(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(count_video_packets(FFMPEG, self.upscale(Path(temp), 3)), 60)
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(RuntimeError, 'only 14 of 24'):
            self.upscale(Path(temp), 10)

    def test_a_short_chunk_from_an_earlier_run_is_rendered_again(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.upscale(folder, 0)
            stored = sorted((folder / 'chunks').glob('final_*.mkv'))[1]
            clip(stored, 20, size='192x128')
            self.assertEqual(count_video_packets(FFMPEG, self.upscale(folder, 0)), 60)


if __name__ == '__main__':
    unittest.main()
