"""Stage 4 geometry, captions, and input resolution tests (no GPU needed)."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
import json
import subprocess
from unittest.mock import patch

from render import (NORMALIZE, ass_text, ass_time, caption_groups, crop_box, detect_crop, loudness_filter,
                    resolve_inputs, transcript_words, write_captions)


class CropTests(unittest.TestCase):
    def test_center_crop_is_exact_vertical_and_within_source(self):
        for width, height in [(1920, 1080), (1080, 1920), (640, 480), (400, 1600)]:
            box = crop_box(width, height, [])
            self.assertEqual(box['width'] * 16, box['height'] * 9)
            for key in ('x', 'y', 'width', 'height'):
                self.assertEqual(box[key] % 2, 0)
            self.assertLessEqual(box['x'] + box['width'], width)
            self.assertLessEqual(box['y'] + box['height'], height)
            self.assertEqual(box['method'], 'center')

    def test_median_ignores_an_outlier_and_clamps_edges(self):
        normal = crop_box(1920, 1080, [(0.8, 0.4)] * 3)
        outlier = crop_box(1920, 1080, [(0.8, 0.4)] * 3 + [(0.1, 0.9)])
        self.assertEqual((normal['x'], normal['y']), (outlier['x'], outlier['y']))
        edge = crop_box(1920, 1080, [(0.99, 0.01)])
        self.assertEqual(edge['x'] + edge['width'], 1920)
        self.assertEqual(edge['y'], 0)


class FrameSamplingTests(unittest.TestCase):
    """Which frames face detection samples. FFmpeg is simulated; OpenCV is real."""
    GPU = ['-hwaccel', 'cuda', '-c:v', 'av1']
    EVENLY = f'fps=1/2.0:start_time=0,{NORMALIZE}'  # 48 s clip, 24 samples

    def sample(self, decode=(), gpu_fails=False, keyframes=8):
        import cv2
        import numpy as np
        commands = []

        def write(pattern, index):
            cv2.imwrite(pattern % index, np.zeros((36, 64, 3), np.uint8))

        def fake_run(command, **kwargs):
            commands.append(command)
            if gpu_fails and '-hwaccel' in command:
                write(command[-1], 1)  # A partial result must not be mixed in.
                raise RuntimeError('NVDEC unavailable')
            count = keyframes if '-discard' in command else int(command[command.index('-frames:v') + 1])
            for index in range(1, count + 1):
                write(command[-1], index)
            return ''

        with tempfile.TemporaryDirectory() as temp, patch('render.run', side_effect=fake_run), \
                redirect_stdout(io.StringIO()):
            result = detect_crop(Path('in.mp4'), 10, 48, Path(temp), decode=decode)
        return result, commands

    def test_gpu_decodes_the_same_evenly_spaced_frames_as_the_cpu_fallback(self):
        result, commands = self.sample(decode=self.GPU)
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][commands[0].index('-hwaccel'):][:4], self.GPU)
        self.assertEqual(commands[0][commands[0].index('-vf') + 1], self.EVENLY)
        self.assertEqual((result['sampling'], result['sampled_frames']), ('decoded_gpu', 24))

    def test_gpu_failure_falls_back_to_keyframes_without_leftover_frames(self):
        result, commands = self.sample(decode=self.GPU, gpu_fails=True)
        self.assertEqual(len(commands), 2)
        self.assertIn('-discard', commands[1])
        self.assertNotIn('-hwaccel', commands[1])
        self.assertEqual((result['sampling'], result['sampled_frames']), ('keyframes', 8))

    def test_too_few_keyframes_decode_the_range_on_the_cpu(self):
        result, commands = self.sample(keyframes=3)
        self.assertEqual(len(commands), 2)
        self.assertNotIn('-hwaccel', commands[1])
        self.assertNotIn('-discard', commands[1])
        self.assertEqual(commands[1][commands[1].index('-vf') + 1], self.EVENLY)
        self.assertEqual((result['sampling'], result['sampled_frames']), ('decoded', 24))


class CaptionTests(unittest.TestCase):
    def test_clip_offsets_three_word_groups_and_boundary_exclusion(self):
        words = [{'word': str(i), 'start': i, 'end': i + 1} for i in range(9, 18)]
        cues = caption_groups(words, 10.5, 16)
        self.assertEqual([c['text'] for c in cues], ['10 11 12', '13 14 15'])
        self.assertEqual(cues[0]['start'], 0)
        self.assertEqual(cues[-1]['end'], 5.5)
        self.assertTrue(all(c['word_count'] <= 3 for c in cues))

    def test_silent_gaps_do_not_keep_old_caption_visible(self):
        words = [{'word': 'Hello', 'start': 0, 'end': 1}, {'word': 'Again', 'start': 5, 'end': 6}]
        cues = caption_groups(words, 0, 10)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]['end'], 1)
        self.assertEqual(cues[1]['start'], 5)

    def test_unicode_is_preserved_and_ass_control_tags_are_neutralized(self):
        self.assertEqual(ass_text('ఇక్కడా విడియో'), 'ఇక్కడా విడియో')
        escaped = ass_text(r'{\pos(1,1)}hi\Nthere')
        self.assertNotIn('{', escaped)
        self.assertNotIn('\\', escaped)
        self.assertEqual(ass_time(59.999), '0:01:00.00')
        self.assertEqual(ass_time(3600.01), '1:00:00.01')

    def test_zero_length_words_ignored_and_nested_words_supported(self):
        words = transcript_words({'segments': [{'words': [
            {'word': ' Hello', 'start': 1, 'end': 2},
            {'word': ' ', 'start': 2, 'end': 2}]}]})
        self.assertEqual(words, [{'word': 'Hello', 'start': 1.0, 'end': 2.0}])

    def test_ass_style_places_bold_captions_above_bottom_twenty_percent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'captions.ass'
            write_captions(path, [{'start': 0, 'end': 1, 'text': 'ఇక్కడా విడియో'}])
            text = path.read_text(encoding='utf-8')
            fields = next(line for line in text.splitlines() if line.startswith('Style: ')).split(',')
            self.assertEqual(fields[7], '-1')
            self.assertGreater(int(fields[21]), 1920 * 0.2)
            self.assertIn('ఇక్కడా విడియో', text)


class InputTests(unittest.TestCase):
    def test_explicit_video_and_json_paths_with_spaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / 'owned video.mp4'
            video.touch()
            clips = root / 'clips.json'
            transcript = root / 'transcript.json'
            clips.write_text('[]')
            transcript.write_text('{"words": []}')
            source, output_dir, _, _ = resolve_inputs(video, clips, transcript)
            self.assertEqual(source, video.resolve())
            self.assertEqual(output_dir, root.resolve())

    def test_video_id_falls_back_to_download_when_recorded_path_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'downloads').mkdir()
            video = (root / 'downloads' / 'example1234.mp4').resolve()
            video.touch()
            output_dir = root / 'outputs' / 'example1234'
            output_dir.mkdir(parents=True)
            (output_dir / 'clips.json').write_text('[]')
            (output_dir / 'transcript.json').write_text(json.dumps({'source': 'missing.mp4', 'words': []}))
            with patch('render.ROOT', root):
                source, _, _, _ = resolve_inputs('example1234', None, None)
            self.assertEqual(source, video)


class LoudnessTests(unittest.TestCase):
    def test_silence_does_not_send_infinite_measured_values_to_ffmpeg(self):
        measured = {'input_i': '-inf', 'input_tp': '-inf', 'input_lra': '0',
                    'input_thresh': '-70', 'target_offset': 'inf'}
        result = subprocess.CompletedProcess([], 0, '', json.dumps(measured))
        with patch('render.executable', return_value='ffmpeg'), patch('render.subprocess.run', return_value=result):
            filter_text, report = loudness_filter(Path('test.mp4'), 0, 30)
        self.assertNotIn('measured_I', filter_text)
        self.assertEqual(report['mode'], 'silent_or_unmeasurable')


if __name__ == '__main__':
    unittest.main()
