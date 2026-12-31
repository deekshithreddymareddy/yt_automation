"""Focused regression checks; actual GPU/media tests are run separately."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from encoding import encode_video
from transcribe import transcribe_video, validate_transcript


class EncodingTests(unittest.TestCase):
    def test_auto_retries_driver_failure_with_cpu_quality_options(self):
        failed = subprocess.CompletedProcess([], 1, '', 'Required 13.1 Found 13.0')
        passed = subprocess.CompletedProcess([], 0, '', '')
        with patch('encoding.subprocess.run', side_effect=[failed, passed]) as run, redirect_stdout(io.StringIO()):
            result = encode_video(['ffmpeg', '-y', '-i', 'in.mp4'], ['out.mp4'], encoder='auto')
        self.assertEqual(result['encoder'], 'libx264')
        self.assertIn('Required 13.1', result['failed_attempts'][0]['error'])
        self.assertEqual(run.call_args_list[1].args[0][-7:],
                         ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', 'out.mp4'])

    def test_auto_keeps_nvenc_when_it_works(self):
        with patch('encoding.subprocess.run', return_value=subprocess.CompletedProcess([], 0, '', '')) as run, redirect_stdout(io.StringIO()):
            self.assertEqual(encode_video(['ffmpeg'], ['out.mp4'], encoder='auto')['encoder'], 'h264_nvenc')
        self.assertEqual(run.call_count, 1)

    def test_both_failures_are_reported(self):
        with patch('encoding.subprocess.run', return_value=subprocess.CompletedProcess([], 1, '', 'bad input')), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'Video encoding failed'):
                encode_video(['ffmpeg'], ['out.mp4'], encoder='auto')

    def test_explicit_encoder_never_silently_falls_back(self):
        with patch('encoding.subprocess.run', return_value=subprocess.CompletedProcess([], 1, '', 'no driver')) as run:
            with self.assertRaises(RuntimeError):
                encode_video(['ffmpeg'], ['out.mp4'], encoder='h264_nvenc')
        self.assertEqual(run.call_count, 1)


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.data = {'duration': 10.0, 'segments': [
            {'start': 1.0, 'end': 2.0, 'text': ' Hello.', 'words': [
                {'start': 1.0, 'end': 2.0, 'word': ' Hello.', 'probability': 0.9}]},
            {'start': 7.0, 'end': 8.0, 'text': ' Again.', 'words': [
                {'start': 7.0, 'end': 8.0, 'word': ' Again.', 'probability': 0.9}]},
        ]}

    def test_original_timeline_gaps_and_no_speech_are_valid(self):
        validate_transcript(self.data)
        validate_transcript({'duration': 10.0, 'segments': []})

    def test_bad_word_times_and_missing_words_rejected(self):
        for start in (-1, 11, float('nan')):
            data = deepcopy(self.data)
            data['segments'][0]['words'][0]['start'] = start
            with self.assertRaises(ValueError):
                validate_transcript(data)
        self.data['segments'][0]['words'] = []
        with self.assertRaises(ValueError):
            validate_transcript(self.data)

    def test_worker_failure_preserves_previous_output_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'owned.mp4', root / 'transcript.json'
            source.touch()
            output.write_text('previous result', encoding='utf-8')
            for name in ('model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json'):
                (root / name).touch()
            with patch('transcribe.MODEL_DIR', root), patch('transcribe.subprocess.Popen') as popen:
                popen.return_value.wait.return_value = 1
                with self.assertRaisesRegex(RuntimeError, 'Output was not replaced'):
                    transcribe_video(source, output, force=True)
            self.assertEqual(output.read_text(), 'previous result')
            self.assertEqual(list(root.glob('.transcript-*.json')), [])


if __name__ == '__main__':
    unittest.main()
