"""Two-pass selection, audit, scoring, retries, and local model lifecycle."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import highlights as h


def segment(start, end, text='A complete original story with a satisfying ending.'):
    return {'start': start, 'end': end, 'text': text}


def clip(start, end, score=8):
    return {'start': start, 'end': end, 'score': score, 'title': 'Useful idea', 'reason': 'Proposal reason.'}


def response(data):
    return {'done': True, 'response': json.dumps(data)}


def proposals(*items):
    return response({'clips': list(items)})


def score(value=8, **overrides):
    data = {'scores': dict.fromkeys(h.SCORING_CONFIG['criteria_weights'], value),
            'total': value, 'reject': False, 'reason': 'A complete story with an engaging opening.'}
    data.update(overrides)
    return response(data)


BROKEN = {'done': True, 'response': '{broken'}


class WindowTests(unittest.TestCase):
    def test_four_minutes_with_thirty_second_overlap_and_no_empty_windows(self):
        a, shared, b, later = segment(0, 20), segment(210, 240), segment(240, 280), segment(3000, 3030)
        windows = h.make_windows([a, shared, b, later])
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 240), (210, 450), (2940, 3030)])
        self.assertEqual([w.segments for w in windows], [[a, shared], [shared, b], [later]])

    def test_exact_end_does_not_make_a_redundant_tail(self):
        self.assertEqual(h.make_windows([segment(0, 240)]), [h.Window(0, 240, [segment(0, 240)])])
        self.assertEqual([(w.start, w.end) for w in h.make_windows([segment(0, 450)])], [(0, 240), (210, 450)])

    def test_oversized_segment_does_not_invent_boundaries(self):
        windows = h.make_windows([segment(499, 1582)])
        self.assertTrue(all(w.end - w.start <= 240 for w in windows))
        self.assertEqual(h.snap_clips([clip(650, 700)], windows[1]), [])
        self.assertEqual(h.make_windows([]), [])


class CandidateTests(unittest.TestCase):
    def test_strict_candidate_schema_and_six_limit(self):
        window = h.Window(0, 120, [segment(0, 120)])
        self.assertEqual(len(h.parse_clips(proposals(*[clip(0, 40)] * 6)['response'], window)), 6)
        bad = ['```json\n{"clips":[]}\n```', '{"clips": [', '[]',
               proposals(clip(-1, 30))['response'], proposals(clip(10, 130))['response'],
               proposals(clip(30, 10))['response'], proposals(clip(True, 30))['response'],
               proposals(clip(float('nan'), 30))['response'], proposals(clip(0, 10**400))['response'],
               proposals(*[clip(0, 30)] * 7)['response'], proposals({**clip(0, 30), 'reason': ''})['response']]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                h.parse_clips(raw, window)

    def test_scoring_schema_rejects_invalid_values(self):
        bad = ['[]', '{}', score(total=32)['response'], score(reject='false')['response'], score(reason='')['response']]
        for value in (True, None, float('nan'), -1, 11, 10**400):
            data = json.loads(score()['response'])
            data['scores']['hook'] = value
            bad.append(json.dumps(data))
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                h.parse_scores(raw)

    def test_snapping_duration_filter_and_window_bounds(self):
        segments = [segment(t, t + 10) for t in range(0, 110, 10)]
        result = h.snap_clips([clip(4, 22), clip(4, 92), clip(0, 9), clip(0, 105)], h.Window(0, 110, segments))
        self.assertEqual([(c['start'], c['end']) for c in result], [(0, 20), (0, 90)])
        self.assertEqual(h.snap_clips([clip(212, 242)], h.Window(210, 450, [segment(200, 250)])), [])

    def test_highest_total_wins_overlap_and_adjacent_clips_are_allowed(self):
        result = h.rank_clips([clip(0, 40, 7), clip(20, 60, 10), clip(60, 90, 9), clip(20, 60, 8)], 3)
        self.assertEqual([(c['start'], c['score']) for c in result], [(20, 10), (60, 9)])

    def test_words_inside_clip_only_and_segments_fallback(self):
        segments = [segment(0, 30, 'Earlier context'), segment(30, 60, 'The actual clip.'), segment(60, 90, 'Later context')]
        cut = clip(30, 60)
        self.assertEqual(h.clip_text(cut, segments, []), 'The actual clip.')
        words = [{'word': t, 'start': a, 'end': b} for a, b, t in [(29, 31, 'before'), (31, 32, 'Inside'), (59, 61, 'after')]]
        self.assertEqual(h.clip_text(cut, segments, words), 'Inside')

    def test_fast_speech_and_numbers_do_not_rescue_weak_content(self):
        scores = dict.fromkeys(h.SCORING_CONFIG['criteria_weights'], 8)
        slow = h.score_signals('Why １２ apples?', 40)
        fast = h.score_signals('Why １２ apples? ' * 100, 40)
        self.assertEqual((slow['question'], slow['number']), (1, 1))
        self.assertEqual(h.final_score(scores, fast), h.final_score(scores, slow))
        self.assertEqual(h.final_score(scores, fast), 8)
        self.assertEqual(h.final_score(dict.fromkeys(scores, 10), fast), 10)

    def test_two_distinct_moments_win_over_one_blocking_long_cut(self):
        result = h.rank_clips([clip(0, 80, 9.9), clip(0, 40, 9), clip(40, 80, 8.5)], 2)
        self.assertEqual([(c['start'], c['end']) for c in result], [(0, 40), (40, 80)])

    def test_word_sentences_replace_mid_sentence_segment_boundaries(self):
        words = [{'word': text, 'start': i, 'end': i + 1}
                 for i, text in enumerate(['A', 'full', 'sentence.', 'Another', 'full', 'thought.'])]
        units = h.sentence_units([segment(0, 2), segment(2, 4), segment(4, 6)], words)
        self.assertEqual([(u['start'], u['end']) for u in units], [(0, 3), (3, 6)])


class PipelineTests(unittest.TestCase):
    def run_fixture(self, segments, replies, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'transcript.json'
            path.write_text(json.dumps({'segments': segments}), encoding='utf-8')
            client = Mock()
            remaining = iter(replies)
            client.generate.side_effect = lambda *args, **kwargs: next(remaining, proposals())
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                output = h.find_highlights(path, client=client, **kwargs)
            return (json.loads(output.read_text()), json.loads(path.with_name('candidates.json').read_text()),
                    client, stdout.getvalue(), stderr.getvalue())

    def test_two_passes_clip_only_critic_and_compatible_output(self):
        result, audit, client, _, _ = self.run_fixture(
            [segment(0, 30, 'Earlier secret'), segment(30, 70, 'Only this story is evaluated.'), segment(70, 100, 'Later secret')],
            [proposals(clip(30, 70)), score(9, total=1)], top=1, model='comparison:7b')
        self.assertEqual(len(result), 1)
        self.assertEqual(set(result[0]), {'start', 'end', 'title', 'scores', 'total', 'score', 'reason'})
        self.assertGreaterEqual(result[0]['total'], 9)  # recompute, do not trust model arithmetic
        self.assertEqual(result[0]['score'], result[0]['total'])
        prompt = client.generate.call_args_list[1].args[0]
        self.assertIn('Only this story is evaluated.', prompt)
        for excluded in ('Earlier secret', 'Later secret', 'Proposal reason', 'Useful idea'):
            self.assertNotIn(excluded, prompt)
        self.assertEqual(client.generate.call_args_list[1].kwargs['system'], h.SCORING_PROMPT)
        self.assertEqual(audit['settings']['model'], 'comparison:7b')
        self.assertEqual(audit['candidates'][0]['status'], 'selected')

    def test_overlap_duplicates_scored_once_and_audited(self):
        result, audit, client, _, _ = self.run_fixture(
            [segment(0, 40), segment(210, 240), segment(240, 280)],
            [proposals(clip(210, 240)), proposals(clip(210, 240)), score()], top=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(client.generate.call_count, 3)
        duplicate = audit['candidates'][1]
        self.assertEqual(duplicate['duplicate_of'], 1)
        self.assertEqual(duplicate['scores'], audit['candidates'][0]['scores'])
        self.assertEqual(duplicate['status'], 'rejected')

    def test_broken_json_retried_once_in_each_pass(self):
        result, audit, client, _, stderr = self.run_fixture([segment(0, 40)],
            [BROKEN, proposals(clip(0, 40)), BROKEN, score()], top=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(client.generate.call_count, 4)
        self.assertEqual(len(audit['failures']), 2)
        self.assertIn('retrying once', stderr)

    def test_bad_window_skipped_after_retry_and_later_window_runs(self):
        result, audit, client, _, stderr = self.run_fixture([segment(0, 40), segment(600, 640)],
            [BROKEN, BROKEN, proposals(clip(600, 640)), score()], top=1)
        self.assertEqual(result[0]['start'], 600)
        self.assertEqual(client.generate.call_count, 4)
        self.assertIn('skipped after retry', stderr)
        self.assertEqual(len(audit['failures']), 2)

    def test_bad_critic_json_rejected_without_inventing_scores(self):
        result, audit, _, _, _ = self.run_fixture([segment(0, 40)], [proposals(clip(0, 40)), BROKEN, BROKEN])
        self.assertEqual(result, [])
        self.assertIsNone(audit['candidates'][0]['scores'])
        self.assertIn('Scoring JSON', audit['candidates'][0]['rejection_reason'])

    def test_does_not_backfill_below_threshold_or_filler_clips(self):
        segments = [segment(0, 40), segment(40, 80), segment(80, 120, 'And this is a fragment.')]
        result, audit, _, _, stderr = self.run_fixture(segments,
            [proposals(clip(0, 40), clip(40, 80), clip(80, 120)), score(9), score(7), score(10)], top=3)
        self.assertEqual([c['start'] for c in result], [0])
        self.assertFalse(audit['candidates'][1]['fallback'])
        self.assertIn('filler', audit['candidates'][2]['rejection_reason'])
        self.assertIn('Requested 3, found 1', stderr)

    def test_accepts_complete_twenty_two_second_moments(self):
        result, _, _, _, _ = self.run_fixture([segment(0, 22), segment(22, 44)],
            [proposals(clip(0, 22), clip(22, 44)), score(9), score(9)], top=2)
        self.assertEqual(len(result), 2)

    def test_second_search_fills_shortfall_without_lowering_quality(self):
        result, audit, _, _, _ = self.run_fixture([segment(0, 40), segment(40, 80)],
            [proposals(clip(0, 40)), score(9), proposals(clip(40, 80)), score(9)], top=2)
        self.assertEqual(len(result), 2)
        self.assertEqual(audit['recovery_windows'], 1)
        self.assertIsNone(audit['shortfall_reason'])
        self.assertEqual(audit['candidates'][1]['search_pass'], 2)

    def test_short_quote_gets_context_and_is_judged_as_full_cut(self):
        result, _, client, _, _ = self.run_fixture(
            [segment(0, 10, 'The setup.'), segment(10, 20, 'The answer.'), segment(20, 30, 'Next story.')],
            [proposals(clip(10, 18)), score(9)], top=1)
        self.assertEqual((result[0]['start'], result[0]['end']), (0, 20))
        self.assertIn('The setup. The answer.', client.generate.call_args_list[1].args[0])

    def test_critic_cannot_approve_an_ending_it_says_is_cut_off(self):
        result, audit, _, _, _ = self.run_fixture([segment(0, 40)],
            [proposals(clip(0, 40)), score(9, reason='The ending is cut off, leaving the statement incomplete.')], top=1)
        self.assertEqual(result, [])
        self.assertIn('unfinished ending', audit['candidates'][0]['rejection_reason'])

    def test_model_reject_and_low_context_ending_cannot_be_backfilled(self):
        result, audit, _, _, _ = self.run_fixture([segment(0, 40), segment(40, 80), segment(80, 120)],
            [proposals(clip(0, 40), clip(40, 80), clip(80, 120)), score(9, reject=True),
             score(scores={'hook': 10, 'standalone': 3, 'emotion': 10, 'ending': 10}),
             score(scores={'hook': 10, 'standalone': 10, 'emotion': 10, 'ending': 3})])
        self.assertEqual(result, [])
        self.assertTrue(all(c['scores'] and c['rejection_reason'] for c in audit['candidates']))

    def test_top_limit_overlap_rejections_and_threshold(self):
        segments = [segment(t, t + 10) for t in range(0, 120, 10)]
        result, audit, _, _, stderr = self.run_fixture(segments,
            [proposals(clip(0, 40), clip(20, 60), clip(60, 100)), score(8), score(9), score(7)], top=1, min_score=8)
        self.assertEqual(result[0]['start'], 20)
        self.assertIn('Overlaps', audit['candidates'][0]['rejection_reason'])
        self.assertIn('Below minimum', audit['candidates'][2]['rejection_reason'])
        self.assertNotIn('WARNING', stderr)

    def test_short_and_invalid_duration_are_audited(self):
        result, audit, client, stdout, _ = self.run_fixture([segment(0, 10)], [proposals(clip(0, 10))])
        self.assertEqual(result, [])
        client.generate.assert_called_once()
        self.assertIn('duration', audit['candidates'][0]['rejection_reason'])
        self.assertIn('Found 0 clip(s)', stdout)

    def test_empty_transcript_does_not_load_model(self):
        result, audit, client, _, _ = self.run_fixture([], [])
        self.assertEqual(result, [])
        self.assertEqual(audit['candidates'], [])
        client.prepare.assert_not_called()

    def test_drafts_recover_scored_cuts_and_keep_editorial_rejections_visible(self):
        text = 'This spoken moment has enough words to make a usable video draft for review.'
        result, audit, _, _, _ = self.run_fixture([segment(0, 40, text), segment(40, 80, text)],
            [proposals(clip(0, 40), clip(40, 80)), score(6, reject=True), score(7)],
            top=2, allow_drafts=True)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(c['review_required'] for c in result))
        self.assertTrue(audit['review_required'])
        self.assertIn('draft', audit['warning'])
        self.assertTrue(all(c['fallback'] and c['rejection_reason'] for c in audit['candidates']))

    def test_drafts_never_use_invalid_scores_or_empty_speech(self):
        for text, scores in [('Few words.', [score(5)]),
                             ('This moment has enough words for review but the model response is invalid.', [BROKEN, BROKEN])]:
            result, audit, _, _, _ = self.run_fixture([segment(0, 40, text)],
                [proposals(clip(0, 40)), *scores], allow_drafts=True)
            self.assertEqual(result, [])
            self.assertFalse(audit['review_required'])

    def test_drafts_do_not_backfill_a_successful_strict_selection(self):
        text = 'This spoken moment has enough words to make a usable video draft for review.'
        result, audit, _, _, _ = self.run_fixture([segment(0, 40, text), segment(40, 80, text)],
            [proposals(clip(0, 40), clip(40, 80)), score(9), score(5)], top=2, allow_drafts=True)
        self.assertEqual(len(result), 1)
        self.assertNotIn('review_required', result[0])
        self.assertFalse(audit['review_required'])

    def test_boundary_repair_is_rescored_before_becoming_a_highlight(self):
        result, audit, client, _, _ = self.run_fixture(
            [segment(0, 25, 'A new experiment asks a question.'), segment(25, 35, 'The answer and its payoff.')],
            [proposals(clip(0, 25)), score(4, reject=True), proposals(), score(9)],
            top=1, repair_boundaries=True)
        self.assertEqual((result[0]['start'], result[0]['end']), (0, 35))
        self.assertFalse(audit['review_required'])
        self.assertEqual(audit['candidates'][-1]['search_pass'], 3)
        self.assertIn('answer and its payoff', client.generate.call_args_list[-1].args[0])

    def test_fatal_service_failure_preserves_both_previous_outputs(self):
        for replies in ([RuntimeError('Ollama unavailable')], [proposals(clip(0, 40)), RuntimeError('Ollama unavailable')]):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'transcript.json'
                path.write_text(json.dumps({'segments': [segment(0, 40)]}))
                for name in ('clips.json', 'candidates.json'):
                    path.with_name(name).write_text('previous result')
                client = Mock()
                client.generate.side_effect = replies
                with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'unavailable'):
                    h.find_highlights(path, client=client)
                self.assertTrue(all(path.with_name(name).read_text() == 'previous result' for name in ('clips.json', 'candidates.json')))

    def test_token_truncation_retried_even_with_parseable_json(self):
        reply = {**proposals(clip(0, 40)), 'done_reason': 'length'}
        result, _, client, _, stderr = self.run_fixture([segment(0, 40)], [reply, reply])
        self.assertEqual(result, [])
        self.assertEqual(client.generate.call_count, 2)
        self.assertIn('output token limit', stderr)

    def test_invalid_settings_fail_before_work(self):
        for kwargs in ({'min_score': 0}, {'min_score': 11}, {'min_score': float('nan')}, {'top': True}, {'model': ''}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                h.find_highlights('missing', **kwargs)

    def test_cli_passes_model_and_threshold(self):
        # Pinned to the local model: the developer's own .env must not change this test.
        with patch('sys.argv', ['highlights.py', 'video123', '--model', 'other:7b', '--min-score', '7.5', '--top', '2']), \
                patch('highlights.find_highlights') as find, patch('claude_ai.engine_for', return_value=None) as choose:
            self.assertEqual(h.main(), 0)
        choose.assert_called_once_with('auto')
        find.assert_called_once_with('video123', top=2, model='other:7b', min_score=7.5)

    def test_cli_claude_engine_and_drafts(self):
        engine = Mock(name='engine')
        engine.summary.return_value = {'calls': 3}
        with patch('sys.argv', ['highlights.py', 'video123', '--engine', 'claude', '--drafts']), \
                patch('highlights.find_highlights') as find, patch('claude_ai.engine_for', return_value=engine) as choose, \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(h.main(), 0)
        choose.assert_called_once_with('claude')
        find.assert_called_once_with('video123', top=5, model=h.MODEL, min_score=8.0, client=engine, allow_drafts=True)
        self.assertIn('"calls": 3', out.getvalue())


class OllamaTests(unittest.TestCase):
    def test_custom_model_json_temperature_and_unload(self):
        client = h.OllamaClient('other:7b')
        client.request = Mock(side_effect=[score(), {'done': True}, {'models': []}])
        client.generate('Only clip text', system=h.SCORING_PROMPT)
        body = client.request.call_args_list[0].args[1]
        self.assertEqual((body['model'], body['format'], body['keep_alive']), ('other:7b', 'json', 0))
        self.assertEqual(body['options']['temperature'], .2)
        self.assertEqual(body['system'], h.SCORING_PROMPT)
        self.assertEqual(client.request.call_args_list[1].args[1], {'model': 'other:7b', 'keep_alive': 0})

    def test_prepare_checks_selected_model_and_records_digest(self):
        client = h.OllamaClient('other')
        client.request = Mock(side_effect=[{'models': [{'name': 'other:latest', 'digest': 'abc'}]}, {'models': []}])
        client.prepare()
        self.assertEqual(client.digest, 'abc')
        client.request = Mock(return_value={'models': []})
        with self.assertRaisesRegex(RuntimeError, 'other:latest'):
            client.prepare()

    def test_unload_attempted_when_generation_fails(self):
        client = h.OllamaClient()
        client.request = Mock(side_effect=[RuntimeError('request failed'), {'done': True}, {'models': []}])
        with self.assertRaisesRegex(RuntimeError, 'request failed'):
            client.generate('text')
        self.assertEqual(client.request.call_count, 3)

    def test_unload_failure_is_fatal(self):
        client = h.OllamaClient()
        client.request = Mock(side_effect=[proposals(), ValueError('invalid server response')])
        with self.assertRaisesRegex(RuntimeError, 'Could not confirm model unloading'):
            client.generate('text')


if __name__ == '__main__':
    unittest.main()
