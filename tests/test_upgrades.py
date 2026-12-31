"""Regression coverage for batching, caption timing, audio plans and concurrency."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from audio_mix import audio_mix
import pipeline
import render
from sfx_plan import SFXClient, SFX_SCHEMA, build_plan, parse_suggestions
from transcribe import batched_records, model_language, required_model_files, transcription_options


class BatchTests(unittest.TestCase):
    def test_batch_eight_word_timestamps_and_beam_one(self):
        segment = SimpleNamespace(id=0, start=0, end=1, text='Hi', avg_logprob=-.1,
                                  no_speech_prob=0, words=[SimpleNamespace(start=0, end=1, word='Hi', probability=.9)])
        backend = Mock()
        backend.transcribe.return_value = (iter([segment]), 'info')
        factory = Mock(return_value=backend)
        records, info, batch = batched_records('model', 'audio', 'en', 1, 8, factory)
        self.assertEqual(batch, 8)
        self.assertEqual(records[0]['words'][0]['end'], 1)
        self.assertEqual(backend.transcribe.call_args.kwargs['beam_size'], 1)
        self.assertTrue(backend.transcribe.call_args.kwargs['word_timestamps'])

    def test_lazy_oom_retries_smaller_batch_without_partial_duplicates(self):
        def failed():
            raise RuntimeError('CUDA out of memory')
            yield
        first, second = Mock(), Mock()
        first.transcribe.return_value = (failed(), None)
        second.transcribe.return_value = (iter([]), 'ok')
        with redirect_stdout(io.StringIO()):
            result = batched_records(None, None, 'en', 1, 8, Mock(side_effect=[first, second]))
        self.assertEqual(result, ([], 'ok', 4))
        self.assertEqual(second.transcribe.call_args.kwargs['batch_size'], 4)

    def test_unrelated_runtime_errors_are_not_retried(self):
        backend = Mock()
        backend.transcribe.side_effect = RuntimeError('bad model')
        with self.assertRaisesRegex(RuntimeError, 'bad model'):
            batched_records(None, None, 'en', 1, 8, Mock(return_value=backend))

    def test_distil_language_restriction(self):
        self.assertEqual(transcription_options('distil-large-v3', 'en', True)[0], 'distil-large-v3')
        for language in ('te', 'hi'):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(transcription_options('distil-large-v3', language, True)[0], 'large-v3')
            self.assertEqual(model_language('medium', language), language)

    def test_official_small_medium_files_do_not_require_missing_preprocessor(self):
        for model in ('medium', 'small'):
            self.assertNotIn('preprocessor_config.json', required_model_files(model))
        for model in ('large-v3', 'distil-large-v3'):
            self.assertIn('preprocessor_config.json', required_model_files(model))


class AnimatedCaptionTests(unittest.TestCase):
    def setUp(self):
        self.cue = render.caption_groups([
            {'word': 'hello', 'start': 10, 'end': 10.3},
            {'word': '50', 'start': 10.5, 'end': 11},
            {'word': 'అద్భుతం', 'start': 11, 'end': 11.5}], 10, 12)[0]

    def test_active_word_changes_and_gap_has_no_color(self):
        events = list(render.caption_events(self.cue, 'colorful'))
        self.assertEqual([(round(a, 2), round(b, 2)) for a, b, _ in events],
                         [(0, .3), (.3, .5), (.5, 1), (1, 1.5)])
        self.assertIn('00FFFF', events[0][2])
        self.assertNotIn('00FFFF', events[1][2])
        self.assertIn('7070FF', events[2][2])
        self.assertIn(r'\fs90', events[2][2])
        self.assertIn('అద్భుతం', events[3][2])

    def test_classic_and_karaoke_are_distinct_and_unicode_safe(self):
        self.assertEqual(list(render.caption_events(self.cue, 'classic'))[0][2], self.cue['text'])
        self.assertIn(r'\kf', list(render.caption_events(self.cue, 'karaoke'))[0][2])
        self.assertEqual(render.ass_text('नमस्ते తెలుగు'), 'नमस्ते తెలుగు')


class AudioPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'music').mkdir()
        (self.root / 'sfx').mkdir()
        for name in ('whoosh_1.wav', 'ding_1.wav', 'pop_1.wav', 'impact_1.wav', 'meme_laugh_1.wav'):
            (self.root / 'sfx' / name).touch()
        (self.root / 'music' / 'track.wav').touch()
        self.words = [{'word': word, 'start': 10 + i, 'end': 10.8 + i}
                      for i, word in enumerate(['hello', 'there', '50', 'amazing', 'joke', 'ha'])]
        self.client = Mock()
        self.client.generate.return_value = {'done': True, 'response': json.dumps({'events': [
            {'word_index': 2, 'word': '50', 'category': 'ding', 'kind': 'number', 'reason': '50'},
            {'word_index': 4, 'word': 'joke', 'category': 'meme', 'kind': 'joke', 'reason': 'joke payoff'}]})}

    def test_llm_indices_become_exact_clip_and_source_times(self):
        plan = build_plan(self.words, [(10, 16)], self.root, client=self.client)
        events = plan['clips'][0]['events']
        self.assertTrue(2 <= len(events) <= 4)
        ding = next(e for e in events if e['category'] == 'ding')
        self.assertEqual((ding['time'], ding['source_time']), (2, 12))
        self.assertTrue(ding['file'].endswith('ding_1.wav'))
        self.assertEqual(plan['clips'][0]['method'], 'llm+rules')

    def test_bad_indices_and_non_joke_memes_rejected(self):
        for event in ({'word_index': 999, 'category': 'ding', 'kind': 'number', 'reason': 'bad'},
                      {'word_index': 1, 'word': 'there', 'category': 'meme', 'kind': 'keyword', 'reason': 'bad'},
                      {'word_index': 2, 'word': 'wrong', 'category': 'ding', 'kind': 'number', 'reason': 'bad'},
                      {'word_index': 1, 'word': 'there', 'category': 'ding', 'kind': 'number', 'reason': 'bad'}):
            with self.assertRaises(ValueError):
                parse_suggestions(json.dumps({'events': [event]}), self.words)

    def test_missing_assets_and_unavailable_llm_are_audited(self):
        self.client.prepare.side_effect = RuntimeError('offline')
        plan = build_plan(self.words, [(10, 16)], self.root / 'empty', client=self.client)
        self.assertEqual(len(plan['warnings']), 3)
        self.assertTrue(all(e['status'] == 'missing_asset' for e in plan['clips'][0]['events']))
        self.assertFalse(any(e['category'] == 'meme' for e in plan['clips'][0]['events']))

    def test_disabled_audio_does_not_contact_llm_or_add_files(self):
        plan = build_plan(self.words, [(10, 16)], self.root, music='off', sfx='off', client=self.client)
        self.client.prepare.assert_not_called()
        self.assertIsNone(plan['clips'][0]['music_file'])
        self.assertEqual(plan['clips'][0]['events'], [])

    def test_unload_failure_is_not_silently_ignored(self):
        self.client.generate.side_effect = RuntimeError('Could not confirm model unloading')
        with self.assertRaisesRegex(RuntimeError, 'unloading'):
            build_plan(self.words, [(10, 16)], self.root, client=self.client)

    def test_real_client_requests_constrained_schema_and_always_unloads(self):
        client = SFXClient()
        with patch.object(client, 'request', return_value={'done': True}) as request, \
             patch.object(client, 'unload') as unload:
            client.generate('word data')
        self.assertEqual(request.call_args.args[1]['format'], SFX_SCHEMA)
        unload.assert_called_once()
        with patch.object(client, 'request', side_effect=RuntimeError('request failed')), \
             patch.object(client, 'unload') as unload:
            with self.assertRaisesRegex(RuntimeError, 'request failed'):
                client.generate('word data')
        unload.assert_called_once()

    def test_mixer_loops_music_ducks_and_keeps_speech_gain(self):
        plan = build_plan(self.words, [(10, 16)], self.root, client=self.client)['clips'][0]
        inputs, options = audio_mix(plan, 6, 'anull', 'low')
        graph = options[1]
        self.assertEqual(inputs[:2], ['-stream_loop', '-1'])
        self.assertIn('sidechaincompress=', graph)
        self.assertIn('adelay=2000:all=1', graph)
        self.assertIn('normalize=0', graph)
        self.assertIn('level=false:latency=true', graph)
        self.assertIn('volume=0.12', graph)


class ParallelRenderTests(unittest.TestCase):
    def test_two_workers_preserve_numbering_and_report_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.mp4'
            source.touch()
            (root / 'transcript.json').write_text('{"words": []}')
            (root / 'clips.json').write_text('[{"start":0,"end":2},{"start":2,"end":4}]')
            barrier = threading.Barrier(2)

            def detect(*args):
                barrier.wait(timeout=5)  # Sequential implementation cannot pass.
                return {'width': 90, 'height': 160, 'x': 0, 'y': 0,
                        'method': 'center', 'face_samples': 0, 'sampled_frames': 8}

            def encode(before, after, **kwargs):
                (kwargs['cwd'] / 'rendered.mp4').write_bytes(b'test')
                return {'encoder': 'libx264'}

            with patch('render.probe', return_value={'streams': [{'codec_type': 'audio'}], 'format': {'duration': 4}}), \
                 patch('render.detect_crop', side_effect=detect), \
                 patch('render.loudness_filter', return_value=('anull', {})), \
                 patch('render.encode_video', side_effect=encode), \
                 patch('render.check_render', return_value={}), redirect_stdout(io.StringIO()):
                paths = render.render_clips(source, clips_path=root / 'clips.json',
                                            music='off', sfx='off', fast=True)
            self.assertEqual([p.name for p in paths], ['clip1.mp4', 'clip2.mp4'])
            report = json.loads((root / 'render_report.json').read_text())
            self.assertEqual(report['workers'], 2)
            self.assertIn('encode', report['clips'][0]['timings'])


if __name__ == '__main__':
    unittest.main()
