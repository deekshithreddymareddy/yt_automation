"""Accuracy-mode, edit mapping, title validation and subtitle boundary regressions."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from caption_sync import check_caption_sync
from edit_timeline import make_timeline, map_time, retime_words, retime_sfx, zoom_plan
from render import caption_groups, write_captions
from transcribe import accurate_records, transcription_options
from title_gen import generate_titles, parse_titles


class AccuracyTests(unittest.TestCase):
    def test_accuracy_is_default_and_fast_is_explicit(self):
        self.assertEqual(transcription_options(), ('large-v3', 5))
        self.assertEqual(transcription_options(fast=True), ('large-v3', 1))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(transcription_options(beam_size=1), ('large-v3', 5))
            self.assertEqual(transcription_options('distil-large-v3', None, True)[0], 'large-v3')
            self.assertEqual(transcription_options('distil-large-v3', 'en', False)[0], 'large-v3')

    def test_accurate_calls_nonbatched_model_with_language_and_words(self):
        model = Mock()
        model.transcribe.return_value = (iter([]), 'info')
        self.assertEqual(accurate_records(model, 'audio', 'te'), ([], 'info', 1))
        options = model.transcribe.call_args.kwargs
        self.assertEqual(options['beam_size'], 5)
        self.assertEqual(options['language'], 'te')
        self.assertTrue(options['word_timestamps'] and options['vad_filter'])
        self.assertNotIn('batch_size', options)


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.words = [{'word': 'first', 'start': 10.3, 'end': 10.7},
                      {'word': 'point', 'start': 10.8, 'end': 11.1},
                      {'word': '50', 'start': 13, 'end': 13.4},
                      {'word': 'last', 'start': 15, 'end': 15.4}]

    def test_cuts_keep_padding_and_one_shared_time_map(self):
        timeline = make_timeline(self.words, 10, 16)
        self.assertGreater(timeline['removed_seconds'], 2)
        for removed in timeline['removed']:
            a, b = removed['start'] + 10, removed['end'] + 10
            self.assertFalse(any(w['start'] < b and w['end'] > a for w in self.words))
        edited = retime_words(self.words, timeline)
        self.assertEqual(len(edited), len(self.words))
        for original, word in zip(self.words, edited):
            expected = original['start'] - 10 - sum(r['end'] - r['start'] for r in timeline['removed'] if r['end'] <= original['start'] - 10)
            self.assertAlmostEqual(word['start'], expected)
            self.assertAlmostEqual(word['end'] - word['start'], original['end'] - original['start'])
        event = {'source_time': 13, 'time': 3, 'word': '50'}
        result = retime_sfx({'events': [event]}, timeline, self.words)
        self.assertEqual(result['events'][0]['time'], edited[2]['start'])
        self.assertIsNone(map_time(12, timeline))

    def test_effects_off_has_identity_timeline_and_no_removed_time(self):
        timeline = make_timeline(self.words, 10, 16, False)
        self.assertEqual(timeline['removed'], [])
        self.assertEqual(timeline['duration'], 6)
        self.assertEqual(map_time(13, timeline), 3)

    def test_threshold_and_sfx_outside_word_onset(self):
        words = [{'word': 'a', 'start': 0, 'end': 1}, {'word': 'b', 'start': 1.6, 'end': 2}]
        timeline = make_timeline(words, 0, 2)
        self.assertFalse(timeline['removed'])
        plan = retime_sfx({'events': [{'time': .2, 'source_time': .2}]}, timeline, words)
        self.assertEqual(plan['events'], [])
        self.assertEqual(plan['skipped_events'][0]['status'], 'skipped')

    def test_group_boundaries_are_exact_and_serialized_rounding_is_bounded(self):
        timeline = make_timeline(self.words, 10, 16)
        words = retime_words(self.words, timeline)
        cues = caption_groups(words, 0, timeline['duration'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'captions.ass'
            for style in ('classic', 'colorful', 'karaoke'):
                write_captions(path, cues, style)
                result = check_caption_sync(path, cues, timeline['duration'])
                self.assertEqual(result['status'], 'passed')
                self.assertLessEqual(result['max_error_ms'], 5.001)
                for cue in cues:
                    self.assertEqual(cue['start'], cue['words'][0]['start'])
                    self.assertEqual(cue['end'], cue['words'][-1]['end'])

    def test_zoom_never_exceeds_four_and_keeps_subtle_scale(self):
        words = [{'word': 'Amazing', 'start': i * 5, 'end': i * 5 + 1} for i in range(10)]
        plan = zoom_plan(words, 50)
        self.assertEqual(len(plan), 4)
        self.assertTrue(all(p['zoom'] == 1.08 for p in plan))


class TitleTests(unittest.TestCase):
    text = 'Speed wants to race Usain Bolt. He asks how fast he can run.'

    def payload(self):
        return {'language': 'en', 'titles': [
            {'text': 'Speed Wants to Race Bolt 🏃', 'score': 8, 'source_quote': 'Speed wants to race Usain Bolt.'},
            {'text': 'How Fast Can Speed Run? ⚡', 'score': 9, 'source_quote': 'how fast he can run'},
            {'text': 'Speed Sets His Sights on Bolt 🎯', 'score': 7, 'source_quote': 'race Usain Bolt'}]}

    def test_rejects_missing_emoji_long_ungrounded_or_wrong_language(self):
        for change in ('emoji', 'length', 'quote', 'number', 'language'):
            payload = self.payload()
            if change == 'emoji':
                payload['titles'][0]['text'] = 'No emoji'
            elif change == 'length':
                payload['titles'][0]['text'] = 'x' * 60 + '🏃'
            elif change == 'quote':
                payload['titles'][0]['source_quote'] = 'Speed won the Olympics'
            elif change == 'number':
                payload['titles'][0]['text'] = '100 million wins 🏆'
            else:
                payload['language'] = 'hi'
            with self.assertRaises(ValueError):
                parse_titles(json.dumps(payload), self.text, 'en')

    def test_picks_highest_score_saves_unicode_and_preserves_clip_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript = root / 'transcript.json'
            transcript.write_text(json.dumps({'language': 'en', 'words': [
                {'word': self.text, 'start': 0, 'end': 10}]}))
            clips = root / 'clips.json'
            clips.write_text('[{"start":0,"end":10,"title":"old","score":8,"extra":"keep"}]')
            client = Mock()
            client.generate.return_value = {'done': True, 'response': json.dumps(self.payload())}
            with redirect_stdout(io.StringIO()):
                generate_titles(transcript, client=client)
            result = json.loads(clips.read_text(encoding='utf-8'))[0]
            self.assertEqual(result['title'], self.payload()['titles'][1]['text'])
            self.assertEqual(result['score'], 8)
            self.assertEqual(result['extra'], 'keep')
            self.assertEqual(len(result['title_options']), 3)
            self.assertEqual((root / 'clip1_title.txt').read_text(encoding='utf-8').strip(), result['title'])


if __name__ == '__main__':
    unittest.main()
