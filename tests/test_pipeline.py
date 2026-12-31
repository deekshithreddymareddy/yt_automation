"""Pipeline ordering, cache, restart, callback, and mutual-exclusion contracts."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pipeline

VIDEO_ID = 'AbCdEfGhI12'
URL = f'https://www.youtube.com/watch?v={VIDEO_ID}'


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.output = self.root / 'outputs' / VIDEO_ID
        self.output.mkdir(parents=True)
        self.video = self.root / 'downloads' / f'{VIDEO_ID}.mp4'
        self.video.parent.mkdir()
        self.video.write_bytes(b'cached video')
        self.transcript = self.output / 'transcript.json'
        self.clips = self.output / 'clips.json'
        self.write_transcript()
        self.clips.write_text('[{"start":0,"end":30,"title":"Test"}]')
        self.calls = []
        self.events = []
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.stack.enter_context(redirect_stdout(self.stdout))
        self.stack.enter_context(redirect_stderr(self.stderr))
        self.stack.enter_context(patch('pipeline.ROOT', self.root))
        self.download = self.stack.enter_context(patch('pipeline.download_video', side_effect=self.fake_download))
        self.transcribe = self.stack.enter_context(patch('pipeline.transcribe_video', side_effect=self.fake_transcribe))
        self.highlights = self.stack.enter_context(patch('pipeline.find_highlights', side_effect=self.fake_highlights))
        self.render = self.stack.enter_context(patch('pipeline.render_clips', side_effect=self.fake_render))
        self.idle = self.stack.enter_context(patch('pipeline.check_ollama_idle'))
        self.titles = self.stack.enter_context(patch('pipeline.generate_titles', return_value={'seconds': 0, 'clips': 1}))
        # The local-model path unless a test selects Claude: never read a real API key here.
        self.engine_for = self.stack.enter_context(patch('pipeline.engine_for', return_value=None))

    def write_transcript(self):
        self.transcript.write_text(json.dumps({'duration': 60, 'language': 'te', 'segments': [], 'words': []}))

    def fake_download(self, url):
        self.calls.append('download')
        self.video.write_bytes(b'cached video')
        return self.video

    def fake_transcribe(self, video, output, **options):
        self.calls.append('transcribe')
        self.assertEqual(output, self.transcript)
        self.write_transcript()
        return self.transcript

    def fake_highlights(self, transcript, **options):
        self.calls.append('highlights')
        self.assertTrue(transcript.is_file())
        self.clips.write_text(json.dumps([{'start': 0, 'end': 30, 'score': 9, 'title': 'Test', 'reason': 'Test'}]))
        return self.clips

    def fake_render(self, video, **options):
        self.calls.append('render')
        self.assertEqual(options['clips_path'], self.clips)
        output = self.output / 'clip1.mp4'
        output.write_bytes(b'rendered video')
        return [output]

    def saved_report(self):
        return json.loads((self.output / 'pipeline_report.json').read_text())

    def test_full_fresh_run_is_sequential_and_returns_clip_paths(self):
        self.video.unlink()
        self.transcript.unlink()
        result = pipeline.run(URL, 5, 'te', self.events.append)
        self.assertEqual(self.calls, list(pipeline.STAGES))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['clip_paths'], [str(self.output / 'clip1.mp4')])
        self.assertEqual(self.idle.call_count, 3)
        self.assertEqual(self.events[-1]['completed_stages'], 4)
        self.assertEqual(self.events[-1]['stage'], 'pipeline')
        self.assertTrue(all(s['seconds'] >= 0 for s in result['stages'].values()))
        self.assertEqual(self.saved_report(), result)

    def test_cached_video_and_transcript_skip_transcription(self):
        result = pipeline.run(URL, 5, 'te', self.events.append)
        self.transcribe.assert_not_called()
        self.assertEqual(self.calls, ['download', 'highlights', 'render'])
        self.assertEqual(result['stages']['download']['status'], 'cached')
        self.assertEqual(result['stages']['transcribe']['status'], 'cached')
        self.assertEqual(self.highlights.call_args.kwargs['top'], 5)
        self.assertEqual([e['status'] for e in self.events],
                         ['running', 'cached', 'running', 'cached', 'running', 'completed',
                          'running', 'running', 'completed', 'completed'])

    def test_titles_are_generated_after_render_and_returned_to_app(self):
        def title_step(*args):
            self.assertEqual(self.calls[-1], 'render')
            data = json.loads(self.clips.read_text())
            data[0].update(title='A complete idea 🎯', title_options=[{'text': 'A complete idea 🎯', 'score': 9}])
            self.clips.write_text(json.dumps(data))
            return {'seconds': 0, 'clips': 1}
        self.titles.side_effect = title_step
        result = pipeline.run(URL, 1, 'te')
        self.assertEqual(result['clips'][0]['title'], 'A complete idea 🎯')
        self.assertEqual(len(result['clips'][0]['title_options']), 1)

    def test_claude_engine_drives_ai_steps_without_local_gpu_checks(self):
        engine = Mock(spec=['ask_json', 'map', 'summary', 'model', 'name'])
        engine.model = 'claude-test'
        engine.summary.return_value = {'engine': 'claude', 'model': 'claude-test', 'calls': 7,
                                       'estimated_cost_usd': 0.21}
        self.engine_for.return_value = engine
        self.clips.write_text(json.dumps([{'start': 0, 'end': 30, 'title': 'Test'}]))

        def highlights(transcript, **options):
            options['progress']('Part 1: 6 moment(s) proposed')
            self.calls.append('highlights')
            self.clips.write_text(json.dumps([{'start': 0, 'end': 30, 'score': 9.1, 'title': 'Test',
                                               'reason': 'Strong hook.', 'description': 'A clear tip.',
                                               'hashtags': ['#tips']}]))
            return self.clips
        self.highlights.side_effect = highlights
        result = pipeline.run(URL, 5, 'te', self.events.append, ai='claude')
        self.engine_for.assert_called_once_with('claude')
        self.assertIs(self.highlights.call_args.kwargs['client'], engine)
        self.assertIs(self.render.call_args.kwargs['ai'], engine)
        self.assertIs(self.titles.call_args.kwargs['client'], engine)
        self.idle.assert_not_called()  # Cached transcript; no local model holds the GPU.
        self.assertEqual(result['ai']['calls'], 7)
        self.assertIn('Part 1: 6 moment(s) proposed', [e['message'] for e in self.events])
        clip = result['clips'][0]
        self.assertEqual((clip['score'], clip['description'], clip['hashtags']), (9.1, 'A clear tip.', ['#tips']))
        self.assertEqual(self.saved_report(), result)

    def test_invalid_ai_choice_is_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.run(URL, 5, 'te', ai='gpt')

    def test_title_failure_keeps_rendered_videos_available(self):
        self.titles.side_effect = ValueError('Title schema invalid')
        result = pipeline.run(URL, 1, 'te')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(result['clip_paths']), 1)
        self.assertIn('Title schema invalid', result['warnings'][0])

    def test_overlay_titles_are_ready_before_render(self):
        original_render = self.fake_render
        def render_with_title(*args, **kwargs):
            self.titles.assert_called_once()
            return original_render(*args, **kwargs)
        self.render.side_effect = render_with_title
        pipeline.run(URL, 1, 'te', title_overlay=True)

    def test_force_retranscribes_but_retains_video_cache(self):
        result = pipeline.run(URL, 3, 'en', force=True)
        self.assertEqual(self.calls, list(pipeline.STAGES))
        self.assertTrue(self.transcribe.call_args.kwargs['force'])
        self.assertEqual(self.transcribe.call_args.kwargs['language'], 'en')
        self.assertEqual(result['stages']['download']['status'], 'cached')

    def test_new_options_are_forwarded_and_saved_in_resume_command(self):
        self.render.side_effect = RuntimeError('test failure')
        with self.assertRaises(pipeline.PipelineError) as caught:
            pipeline.run(URL, language='en', force=True, model='small',
                         caption_style='karaoke', music='off', sfx='off', sfx_level='high')
        self.assertEqual(self.transcribe.call_args.kwargs['model'], 'small')
        self.assertEqual(self.render.call_args.kwargs['caption_style'], 'karaoke')
        self.assertEqual(self.render.call_args.kwargs['music'], 'off')
        self.assertIn('--model small --caption-style karaoke --music off --sfx off --sfx-level high',
                      caught.exception.resume_command)

    def test_failed_stage_stops_later_work_and_supplies_resume_command(self):
        self.highlights.side_effect = RuntimeError('Ollama unavailable')
        with self.assertRaises(pipeline.PipelineError) as caught:
            pipeline.run(URL, 5, 'te', self.events.append)
        self.render.assert_not_called()
        self.assertEqual(caught.exception.stage, 'highlights')
        self.assertIn('--from-stage highlights', caught.exception.resume_command)
        self.assertIn("--language 'te'", caught.exception.resume_command)
        self.assertEqual(self.saved_report()['status'], 'failed')
        self.assertEqual(self.events[-1]['status'], 'failed')

    def test_render_restart_does_not_repeat_upstream_stages(self):
        result = pipeline.run(URL, from_stage='render')
        self.assertEqual(self.calls, ['render'])
        self.assertEqual(result['stages']['transcribe']['status'], 'not_run')
        self.assertEqual(result['selected_stages'], ['render'])

    def test_only_highlights_does_not_require_video_or_render(self):
        self.video.unlink()
        result = pipeline.run(URL, only_stage='highlights')
        self.assertEqual(self.calls, ['highlights'])
        self.assertEqual(result['clip_paths'], [])

    def test_missing_clips_recommends_restarting_highlights(self):
        self.clips.unlink()
        with self.assertRaises(pipeline.PipelineError) as caught:
            pipeline.run(URL, only_stage='render')
        self.assertIn('--from-stage highlights', caught.exception.resume_command)
        self.render.assert_not_called()

    def test_corrupt_transcript_requires_force_and_is_not_silently_reused(self):
        self.transcript.write_text('{broken')
        with self.assertRaises(pipeline.PipelineError) as caught:
            pipeline.run(URL)
        self.assertEqual(caught.exception.stage, 'transcribe')
        self.assertIn('--from-stage transcribe --force', caught.exception.resume_command)
        self.highlights.assert_not_called()
        self.assertEqual(self.transcript.read_text(), '{broken')

    def test_bad_callback_is_disabled_without_aborting_work(self):
        callback = Mock(side_effect=ValueError('UI disconnected'))
        result = pipeline.run(URL, 5, 'te', callback)
        self.assertEqual(result['status'], 'completed')
        callback.assert_called_once()
        self.assertIn('UI disconnected', result['callback_warning'])

    def test_lock_rejects_concurrent_run_and_is_reusable_after_release(self):
        with pipeline.pipeline_lock(self.root / 'outputs' / '.pipeline.lock'):
            with self.assertRaises(pipeline.PipelineBusyError):
                pipeline.run(URL)
        self.assertEqual(self.calls, [])
        self.assertEqual(pipeline.run(URL, only_stage='render')['status'], 'completed')

    def test_cancellation_is_recorded_and_releases_lock(self):
        self.highlights.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            pipeline.run(URL)
        self.assertEqual(self.saved_report()['status'], 'cancelled')
        self.render.assert_not_called()
        self.assertEqual(pipeline.run(URL, only_stage='render')['status'], 'completed')

    def test_empty_render_result_does_not_return_old_clips(self):
        (self.output / 'clip99.mp4').write_bytes(b'old file')
        self.render.side_effect = lambda *args, **kwargs: []
        with self.assertRaisesRegex(pipeline.PipelineError, 'produced no video files'):
            pipeline.run(URL, only_stage='render')
        self.assertEqual(self.saved_report()['clip_paths'], [])
        self.assertEqual(self.saved_report()['status'], 'failed')

    def test_empty_highlights_fails_before_rendering(self):
        self.highlights.side_effect = lambda *args, **kwargs: self.clips.write_text('[]')
        with self.assertRaisesRegex(pipeline.PipelineError, 'No suitable clips') as caught:
            pipeline.run(URL)
        self.assertEqual(caught.exception.stage, 'highlights')
        self.render.assert_not_called()
        self.assertEqual(self.saved_report()['status'], 'failed')

    def test_empty_saved_selection_restarts_highlights(self):
        self.clips.write_text('[]')
        with self.assertRaises(pipeline.PipelineError) as caught:
            pipeline.run(URL, only_stage='render')
        self.assertIn('--from-stage highlights', caught.exception.resume_command)
        self.render.assert_not_called()

    def test_draft_policy_is_forwarded_to_selector(self):
        with patch('config.ALLOW_DRAFT_CLIPS', False):
            pipeline.run(URL)
        self.assertFalse(self.highlights.call_args.kwargs['allow_drafts'])

    def test_invalid_stage_selection_and_top_fail_before_work(self):
        for kwargs in ({'top': 0}, {'from_stage': 'unknown'},
                       {'from_stage': 'render', 'only_stage': 'highlights'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pipeline.run(URL, **kwargs)
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
