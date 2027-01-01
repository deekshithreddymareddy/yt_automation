"""Claude integration: request handling, engine choice, selection, titles and SFX.

Every test uses a fake engine or a fake SDK client: nothing here calls the API.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import anthropic

import ai_highlights as ai
import claude_ai
import highlights as h
from sfx_plan import build_plan
from title_gen import TITLE_SYSTEM, generate_titles, title_source

SENTENCES = [
    'Most people fail at learning a new language for one simple reason.',
    'They study grammar rules for months but they never speak out loud.',
    'Your brain only learns what it is forced to produce under pressure.',
    'Reading feels productive, yet it trains recognition and not recall.',
    'Speaking forces recall, and recall is what builds real fluency fast.',
    'That is why travellers often learn faster than serious classroom students.',
    'They have to order food, ask for directions and make mistakes daily.',
    'Every mistake becomes a memory that the brain refuses to forget.',
    'Meanwhile the classroom student is protected from every awkward moment.',
    'Protection feels good, but it quietly removes the pressure to improve.',
    'So, um, the best trick is to record yourself speaking every evening.',
    'Pick a topic you care about and talk about it for five minutes.',
    'Then listen back and write down every word you were missing.',
    'Those missing words are your personal vocabulary list for tomorrow.',
    'It sounds small, but after a month you will notice a huge change.',
    'Your sentences get longer and your pauses become shorter each week.',
    'Friends will start asking what secret course you secretly paid for.',
]
FILLER_SENTENCE = 10


def transcript_data(sentences=SENTENCES, repeat=3, seconds_per_word=0.42, gap=0.35, language='en'):
    words, segments, t = [], [], 0.0
    for sentence in sentences * repeat:
        current = []
        for token in sentence.split():
            current.append({'word': ' ' + token, 'start': round(t, 3), 'end': round(t + seconds_per_word * .9, 3),
                            'probability': .99})
            t += seconds_per_word
        segments.append({'start': current[0]['start'], 'end': current[-1]['end'], 'text': ' ' + sentence,
                         'words': current})
        words.extend({key: w[key] for key in ('word', 'start', 'end')} for w in current)
        t += gap
    return {'language': language, 'duration': round(t, 3), 'segments': segments, 'words': words}


def clip_text_from(prompt):
    return re.search(r'<clip_text>\n(.*)\n</clip_text>', prompt, re.S).group(1)


def good_titles(text):
    quote = ' '.join(text.split()[1:5])
    return [{'text': 'Why speaking beats grammar drills 🎯', 'score': 9, 'source_quote': quote},
            {'text': 'The fluency trick nobody uses 💡', 'score': 8, 'source_quote': quote},
            {'text': 'Stop reading, start talking 🔥', 'score': 7, 'source_quote': quote}]


def review_reply(text, value=9, reject=False):
    return {'scores': dict.fromkeys(h.SCORING_CONFIG['criteria_weights'], value), 'reject': reject,
            'reason': f'Opens with "{" ".join(text.split()[:4])}" and pays off clearly.',
            'titles': good_titles(text), 'description': 'Why  speaking practice\nbeats grammar study.',
            'hashtags': ['languagelearning', '#Fluency', '#fluency', 'study tips!', '']}


class FakeEngine:
    """Stands in for ClaudeEngine: answers by system prompt and records every call."""
    name = 'claude'
    model = 'claude-test'
    max_parallel = 4

    def __init__(self, *, propose=None, review=None, titles=None, sfx=None):
        self.handlers = {ai.PROPOSE_SYSTEM: propose, ai.REVIEW_SYSTEM: review, TITLE_SYSTEM: titles}
        self.sfx = sfx
        self.calls, self.lock = [], threading.Lock()

    def ask_json(self, system, prompt, schema, *, effort='low', max_tokens=8000, label='', timeout=240):
        with self.lock:
            self.calls.append({'label': label, 'system': system, 'prompt': prompt, 'effort': effort})
        handler = self.handlers.get(system) or self.sfx
        if handler is None:
            raise AssertionError(f'Unexpected request: {label}')
        return handler(prompt)

    def map(self, function, items):
        return [function(item) for item in items]

    def summary(self, since=0):
        return {'engine': 'claude', 'model': self.model, 'calls': len(self.calls[since:]),
                'estimated_cost_usd': 0.0}


class TempTranscript:
    def __init__(self, test, data):
        directory = Path(test.enterContext(tempfile.TemporaryDirectory()))
        self.path = directory / 'transcript.json'
        self.path.write_text(json.dumps(data), encoding='utf-8')
        self.data = data


def quiet(test):
    test.enterContext(redirect_stdout(io.StringIO()))
    test.enterContext(redirect_stderr(io.StringIO()))


class StrictSchemaTests(unittest.TestCase):
    def test_constraints_removed_and_objects_closed(self):
        schema = {'type': 'object', 'required': ['a'], 'properties': {
            'a': {'type': 'array', 'minItems': 3, 'maxItems': 3, 'items': {
                'type': 'object', 'properties': {'n': {'type': 'number', 'minimum': 0, 'maximum': 10},
                                                 's': {'type': 'string', 'maxLength': 5}}}},
            'b': {'type': 'string', 'enum': ['x', 'y']}}}
        strict = claude_ai.strict_schema(schema)
        self.assertEqual(strict['required'], ['a', 'b'])
        self.assertFalse(strict['additionalProperties'])
        item = strict['properties']['a']['items']
        self.assertEqual(item['required'], ['n', 's'])
        self.assertFalse(item['additionalProperties'])
        self.assertNotIn('minItems', strict['properties']['a'])
        self.assertEqual(item['properties']['n'], {'type': 'number'})
        self.assertEqual(strict['properties']['b']['enum'], ['x', 'y'])
        self.assertIn('minItems', schema['properties']['a'], 'The original schema must not change.')


class EngineChoiceTests(unittest.TestCase):
    def isolated(self, **values):
        # Never read the real .env here, and hide any real key in this process.
        self.enterContext(patch.object(claude_ai, '_env_loaded', True))
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_', 'YOUTUBE_'))}
        self.enterContext(patch.dict(os.environ, {**clean, **values}, clear=True))

    def test_key_selects_claude_and_absence_selects_ollama(self):
        self.isolated()
        self.assertIsNone(claude_ai.default_engine())
        self.assertEqual(claude_ai.status()['engine'], 'ollama')
        os.environ['ANTHROPIC_API_KEY'] = 'test-key'
        engine = claude_ai.default_engine()
        self.assertIsInstance(engine, claude_ai.ClaudeEngine)
        self.assertEqual(engine.model, claude_ai.MODEL)
        self.assertNotIn('test-key', json.dumps(claude_ai.status()))

    def test_overrides_and_explicit_choices(self):
        self.isolated(ANTHROPIC_API_KEY='test-key', LOCAL_SHORTS_AI='ollama', CLAUDE_MODEL='claude-other',
                      CLAUDE_MAX_PARALLEL='3')
        self.assertIsNone(claude_ai.engine_for('auto'))
        engine = claude_ai.engine_for('claude')
        self.assertEqual((engine.model, engine.max_parallel), ('claude-other', 3))
        with self.assertRaises(ValueError):
            claude_ai.engine_for('gpt')
        del os.environ['ANTHROPIC_API_KEY']
        with self.assertRaises(claude_ai.AIError):
            claude_ai.engine_for('claude')

    def test_public_share_never_spends_claude_credits_without_opt_in(self):
        self.isolated(ANTHROPIC_API_KEY='test-key', LOCAL_SHORTS_PUBLIC_ORIGIN='https://x-8000.inc1.devtunnels.ms')
        self.assertIsNone(claude_ai.default_engine())
        os.environ['LOCAL_SHORTS_PUBLIC_CLAUDE'] = '1'
        self.assertIsInstance(claude_ai.default_engine(), claude_ai.ClaudeEngine)

    def test_env_file_parsing_does_not_override_environment(self):
        self.isolated(CLAUDE_MODEL='from-environment')
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / '.env'
        path.write_text('# comment\nexport ANTHROPIC_API_KEY="quoted-key"\nCLAUDE_MODEL=from-file\n'
                        "CLAUDE_FAST_MODE='1'\nnot a setting\nLOCAL_SHORTS_PUBLIC_ORIGIN=https://x.devtunnels.ms\n"
                        'UNRELATED_SETTING=1\nYOUTUBE_API_KEY=youtube-key\n', encoding='utf-8')
        claude_ai.load_env(path, force=True)
        self.assertEqual(os.environ['ANTHROPIC_API_KEY'], 'quoted-key')
        self.assertEqual(os.environ['YOUTUBE_API_KEY'], 'youtube-key')
        self.assertEqual(os.environ['CLAUDE_MODEL'], 'from-environment')
        self.assertEqual(os.environ['CLAUDE_FAST_MODE'], '1')
        # Only AI settings come from .env: a stale share origin must not switch engines.
        self.assertNotIn('LOCAL_SHORTS_PUBLIC_ORIGIN', os.environ)
        self.assertNotIn('UNRELATED_SETTING', os.environ)
        self.assertEqual(claude_ai.engine_name(), 'claude')


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def message(content, stop_reason='end_turn', **extra):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=500, cache_read_input_tokens=0,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage, model='claude-opus-5-6', **extra)


class FakeSDK:
    def __init__(self, *results):
        self.results, self.requests = list(results), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def with_options(self, **options):
        return self

    def create(self, **body):
        self.requests.append(body)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class AskJsonTests(unittest.TestCase):
    def engine(self, sdk, **options):
        self.enterContext(patch.object(claude_ai, '_sdk_client', return_value=sdk))
        self.enterContext(patch.object(claude_ai, '_fast_rejected', set()))
        return claude_ai.ClaudeEngine('claude-opus-5-6', max_parallel=2, **options)

    def test_structured_request_answer_after_fallback_and_usage(self):
        sdk = FakeSDK(message([block('thinking', thinking='...'), block('text', text='{"declined": true}'),
                               block('fallback', model='claude-fallback'), block('text', text='{"ok": true}')]))
        engine = self.engine(sdk)
        self.assertEqual(engine.ask_json('system', 'prompt', {'type': 'object', 'properties': {
            'ok': {'type': 'boolean'}}}, label='Test'), {'ok': True})
        body = sdk.requests[0]
        self.assertEqual(body['output_config']['format']['schema']['required'], ['ok'])
        self.assertEqual((body['betas'], body['fallbacks']), ([claude_ai.FALLBACK_BETA], 'default'))
        self.assertNotIn('speed', body)
        summary = engine.summary()
        self.assertEqual((summary['calls'], summary['input_tokens'], summary['output_tokens']), (1, 1000, 500))
        self.assertAlmostEqual(summary['estimated_cost_usd'], (1000 * 4 + 500 * 20) / 1e6)
        self.assertEqual(engine.summary(since=1)['calls'], 0)

    def test_pictures_are_sent_before_the_prompt_each_under_its_caption(self):
        sdk = FakeSDK(message([block('text', text='{"ok": true}')]))
        engine = self.engine(sdk)
        engine.ask_json('system', 'Which fit?', {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}},
                        images=[('Clip 1', b'\xff\xd8one'), ('Clip 2', b'\xff\xd8two')])
        content = sdk.requests[0]['messages'][0]['content']
        self.assertEqual([part['type'] for part in content], ['text', 'image', 'text', 'image', 'text'])
        self.assertEqual((content[0]['text'], content[2]['text'], content[4]['text']), ('Clip 1', 'Clip 2', 'Which fit?'))
        self.assertEqual(content[1]['source'], {'type': 'base64', 'media_type': 'image/jpeg', 'data': '/9hvbmU='})
        # Without pictures the prompt stays a plain string.
        sdk.results.append(message([block('text', text='{"ok": true}')]))
        engine.ask_json('system', 'plain', {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}})
        self.assertEqual(sdk.requests[1]['messages'][0]['content'], 'plain')

    def test_refusal_truncation_and_bad_json_are_clear_errors(self):
        cases = [(message([], 'refusal', stop_details=SimpleNamespace(category='cyber')), 'declined'),
                 (message([block('text', text='{"a":')], 'max_tokens'), 'cut off'),
                 (message([block('text', text='not json')]), 'invalid JSON'),
                 (message([block('text', text='[1, 2]')]), 'JSON object')]
        for response, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(claude_ai.AIError, expected):
                self.engine(FakeSDK(response)).ask_json('s', 'p', {'type': 'object'}, label='Test')

    def test_fast_mode_falls_back_to_standard_speed(self):
        unsupported = anthropic.BadRequestError.__new__(anthropic.BadRequestError)
        unsupported.message = 'speed "fast" is not supported for this model'
        sdk = FakeSDK(unsupported, message([block('text', text='{"ok": 1}')]))
        engine = self.engine(sdk, fast=True)
        self.assertEqual(engine.ask_json('s', 'p', {'type': 'object'}), {'ok': 1})
        self.assertEqual([r.get('speed') for r in sdk.requests], ['fast', None])
        self.assertEqual(engine.calls[0]['speed'], 'standard')
        self.assertEqual(claude_ai._fast_rejected, {'claude-opus-5-6'})

    def test_map_keeps_order(self):
        engine = self.engine(FakeSDK())
        self.assertEqual(engine.map(lambda value: value * 2, [3, 1, 2]), [6, 2, 4])


class ClaudeSelectionTests(unittest.TestCase):
    def setUp(self):
        quiet(self)
        self.transcript = TempTranscript(self, transcript_data())
        units = h.sentence_units(*h.load_transcript(self.transcript.path))
        self.assertEqual(len(units), len(SENTENCES) * 3)
        self.units = units

    def proposals(self, prompt):
        return {'clips': [
            {'start_unit': 0, 'end_unit': 5, 'title': 'Why learners fail', 'reason': 'Complete idea.', 'virality': 9},
            {'start_unit': FILLER_SENTENCE, 'end_unit': 16, 'title': 'Record yourself', 'reason': 'Tip.', 'virality': 8},
            {'start_unit': 3, 'end_unit': 8, 'title': 'Overlap', 'reason': 'Overlaps.', 'virality': 6},
            {'start_unit': 19, 'end_unit': 19, 'title': 'Too short', 'reason': 'Short.', 'virality': 5},
            {'start_unit': 500, 'end_unit': 505, 'title': 'Invented', 'reason': 'Outside.', 'virality': 9},
            {'start_unit': 17, 'end_unit': 50, 'title': 'Too long', 'reason': 'Long.', 'virality': 7},
        ]}

    def review(self, prompt):
        text = clip_text_from(prompt)
        if text.startswith('Reading feels'):  # The overlapping proposal (units 3-8).
            return review_reply(text, 9, reject=True)
        if text.startswith('Your brain'):  # The short cut extended to 20 seconds.
            return review_reply(text, 5)
        return review_reply(text, 9 if text.startswith('Most people') else 8)

    def test_parallel_selection_writes_clips_audit_and_upload_copy(self):
        engine = FakeEngine(propose=self.proposals, review=self.review)
        progress = []
        output = h.find_highlights(self.transcript.path, top=3, client=engine, progress=progress.append)
        clips = json.loads(output.read_text(encoding='utf-8'))
        audit = json.loads(output.with_name('candidates.json').read_text(encoding='utf-8'))
        self.assertEqual(len(clips), 2)
        by_start = {round(c['start'], 3): c for c in clips}
        first = by_start[self.units[0]['start']]
        self.assertEqual(first['end'], self.units[5]['end'])
        self.assertEqual(first['title'], 'Why speaking beats grammar drills 🎯')
        self.assertEqual(len(first['title_options']), 3)
        self.assertEqual(first['description'], 'Why speaking practice beats grammar study.')
        self.assertEqual(first['hashtags'], ['#languagelearning', '#Fluency', '#studytips'])
        self.assertEqual(first['title_source_sha256'], title_source(self.transcript.data, first)[1])
        # Leading "So, um," is trimmed instead of rejecting the whole moment.
        tip = next(c for c in clips if c is not first)
        tip_words = [w for w in self.transcript.data['words'] if w['start'] >= tip['start']]
        self.assertEqual(tip_words[0]['word'].strip(), 'the')
        self.assertEqual(clips[0]['score'], max(c['score'] for c in clips))
        # Reviewed moments take the reviewer's best title; the audit keeps the proposal's.
        statuses = {c.get('proposal_title', c['title']): c for c in audit['candidates']}
        self.assertEqual(statuses['Why learners fail']['title'], first['title'])
        self.assertIn('outside this transcript part', statuses['Invented']['rejection_reason'])
        self.assertIn('exceeds 90 seconds', statuses['Too long']['rejection_reason'])
        self.assertTrue(statuses['Overlap']['reject'])
        self.assertIn('Fails', statuses['Too short']['rejection_reason'])
        self.assertGreaterEqual(statuses['Too short']['end'] - statuses['Too short']['start'], ai.MIN_SECONDS)
        self.assertEqual(audit['settings']['engine'], 'claude')
        self.assertEqual(audit['selected_count'], 2)
        self.assertIn('Requested 3', audit['shortfall_reason'])
        self.assertEqual(audit['recovery_windows'], 0)
        self.assertEqual(sum(c['label'].startswith('Proposals') for c in engine.calls), 1)
        self.assertEqual(sum(c['label'].startswith('Review') for c in engine.calls), 4)
        self.assertTrue(any('Selected 2 clip' in message for message in progress))
        # The reviewed titles are reused: title generation sends no new requests.
        calls = len(engine.calls)
        generate_titles(self.transcript.path, output, client=engine)
        self.assertEqual(len(engine.calls), calls)

    def test_recovery_round_lists_earlier_attempts(self):
        rounds = []

        def propose(prompt):
            rounds.append(prompt)
            if len(rounds) == 1:
                return {'clips': [{'start_unit': 0, 'end_unit': 5, 'title': 'Weak', 'reason': 'r', 'virality': 4}]}
            return {'clips': [{'start_unit': 6, 'end_unit': 12, 'title': 'Better', 'reason': 'r', 'virality': 8}]}

        def review(prompt):
            text = clip_text_from(prompt)
            return review_reply(text, 4 if text.startswith('Most people') else 9)

        output = h.find_highlights(self.transcript.path, top=4, client=FakeEngine(propose=propose, review=review))
        self.assertEqual(len(rounds), 2)
        self.assertIn('Do not repeat', rounds[1])
        self.assertIn('"start_unit": 0', rounds[1])
        self.assertEqual([c['title'] for c in json.loads(output.read_text(encoding='utf-8'))],
                         ['Why speaking beats grammar drills 🎯'])

    def test_failed_requests_raise_instead_of_reporting_no_clips(self):
        def fail(prompt):
            raise claude_ai.AIError('Proposals part 1: Claude rejected the API key.')

        with self.assertRaisesRegex(claude_ai.AIError, 'rejected the API key'):
            h.find_highlights(self.transcript.path, client=FakeEngine(propose=fail, review=fail))

        def fail_review(prompt):
            raise claude_ai.AIError('Review candidate 1: Claude rate limit reached after retries.')

        with self.assertRaisesRegex(claude_ai.AIError, 'rate limit'):
            h.find_highlights(self.transcript.path, client=FakeEngine(propose=self.proposals, review=fail_review))

    def test_drafts_when_nothing_passes_strict_review(self):
        engine = FakeEngine(propose=self.proposals, review=lambda prompt: review_reply(clip_text_from(prompt), 4))
        output = h.find_highlights(self.transcript.path, top=2, client=engine, allow_drafts=True)
        clips = json.loads(output.read_text(encoding='utf-8'))
        self.assertTrue(clips and all(c['review_required'] for c in clips))
        self.assertTrue(json.loads(output.with_name('candidates.json').read_text(encoding='utf-8'))['review_required'])

    def test_long_transcripts_are_split_into_overlapping_parts(self):
        units = [{'start': i * 10.0, 'end': i * 10.0 + 9, 'text': 'x.'} for i in range(300)]  # 50 minutes
        chunks = ai.make_chunks(units)
        self.assertGreater(len(chunks), 4)
        self.assertEqual((chunks[0][0], chunks[-1][1]), (0, 299))
        self.assertTrue(all(b[0] <= a[1] for a, b in zip(chunks, chunks[1:])), 'Parts must overlap.')
        self.assertEqual(ai.make_chunks(units[:60]), [(0, 59)])
        self.assertEqual(ai.per_chunk_count(5, 1), 8)
        self.assertEqual(ai.per_chunk_count(5, 7), 3)


class ClaudeTitleTests(unittest.TestCase):
    def setUp(self):
        quiet(self)
        self.transcript = TempTranscript(self, transcript_data())
        self.clips = self.transcript.path.with_name('clips.json')
        words = self.transcript.data['words']
        self.clips.write_text(json.dumps([{'start': words[0]['start'], 'end': words[60]['end'], 'title': 'A'},
                                          {'start': words[70]['start'], 'end': words[130]['end'], 'title': 'B'}]),
                              encoding='utf-8')

    def test_invalid_answer_is_retried_with_the_validation_error(self):
        prompts = []

        def titles(prompt):
            prompts.append(prompt)
            text = re.search(r'<clip>\n(.*)\n</clip>', prompt, re.S).group(1)
            options = good_titles(text)
            return {'language': 'en', 'titles': options[:2] if 'failed validation' not in prompt else options}

        engine = FakeEngine(titles=titles)
        result = generate_titles(self.transcript.path, self.clips, client=engine)
        saved = json.loads(self.clips.read_text(encoding='utf-8'))
        self.assertEqual([c['title'] for c in saved], ['Why speaking beats grammar drills 🎯'] * 2)
        self.assertEqual(len(prompts), 4)
        self.assertEqual(len(result['failures']), 2)
        self.assertIn('Exactly three', prompts[1])
        self.assertEqual(self.clips.with_name('clip2_title.txt').read_text(encoding='utf-8').strip(),
                         'Why speaking beats grammar drills 🎯')

    def test_clip_without_valid_titles_keeps_its_title_and_reports_error(self):
        def titles(prompt):
            text = re.search(r'<clip>\n(.*)\n</clip>', prompt, re.S).group(1)
            if 'Most people' in ' '.join(text.split()):  # Transcript words carry their own spaces.
                return {'language': 'en', 'titles': good_titles(text)}
            return {'language': 'en', 'titles': [{**option, 'source_quote': 'never said this'}
                                                 for option in good_titles(text)]}

        with self.assertRaisesRegex(ValueError, 'clip 2'):
            generate_titles(self.transcript.path, self.clips, client=FakeEngine(titles=titles))
        saved = json.loads(self.clips.read_text(encoding='utf-8'))
        self.assertEqual(saved[0]['title'], 'Why speaking beats grammar drills 🎯')
        self.assertEqual(saved[1]['title'], 'B')

    def test_quotes_tolerate_punctuation_and_case(self):
        from title_gen import parse_titles
        options = [{'text': f'Title {emoji} option', 'score': 8, 'source_quote': 'THEY study grammar rules'}
                   for emoji in ('🎯', '💡', '🔥')]
        parsed = parse_titles(json.dumps({'language': 'en', 'titles': options}),
                              'They study grammar-rules for months.', 'en')
        self.assertEqual(len(parsed), 3)


class ClaudeSFXTests(unittest.TestCase):
    def test_claude_accents_for_every_clip_in_one_pass(self):
        quiet(self)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / 'sfx').mkdir()
        for name in ('whoosh_a.wav', 'impact_a.wav', 'pop_a.wav', 'ding_a.wav'):
            (root / 'sfx' / name).write_bytes(b'RIFF')
        words = transcript_data()['words']
        seen = []

        def sfx(prompt):
            listed = json.loads(prompt)
            seen.append(listed)
            pick = listed[6]
            return {'events': [{'word_index': pick['word_index'], 'word': pick['word'], 'category': 'impact',
                                'kind': 'surprise', 'reason': 'Strong claim.'}]}

        engine = FakeEngine(sfx=sfx)
        plan = build_plan(words, [(0, 20), (30, 50)], root, music='off', client=engine)
        self.assertEqual(len(seen), 2)
        self.assertEqual([c['method'] for c in plan['clips']], ['claude+rules', 'claude+rules'])
        self.assertTrue(any(e['reason'] == 'Strong claim.' for e in plan['clips'][0]['events']))

        def broken(prompt):
            return {'events': [{'word_index': 9999, 'word': 'x', 'category': 'pop', 'kind': 'keyword', 'reason': 'r'}]}

        plan = build_plan(words, [(0, 20)], root, music='off', client=FakeEngine(sfx=broken))
        self.assertEqual(plan['clips'][0]['method'], 'rules')
        self.assertEqual(len(plan['llm_failures']), 2)

    def test_no_sound_files_means_no_requests(self):
        quiet(self)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        engine = FakeEngine()
        plan = build_plan(transcript_data()['words'], [(0, 20)], root, music='off', client=engine)
        self.assertEqual(engine.calls, [])
        self.assertEqual(plan['clips'][0]['method'], 'rules')


class ClaudeDetectionTests(unittest.TestCase):
    def test_only_engines_that_declare_claude_take_the_claude_path(self):
        # A Mock has every attribute (ask_json included) but is not Claude: local-model
        # code and its tests pass Mocks as clients.
        self.assertTrue(claude_ai.is_claude(FakeEngine()))
        self.assertTrue(claude_ai.is_claude(claude_ai.ClaudeEngine.__new__(claude_ai.ClaudeEngine)))
        for other in (None, Mock(), SimpleNamespace(ask_json=lambda *a, **k: {})):
            self.assertFalse(claude_ai.is_claude(other))



class ModelOverrideTests(unittest.TestCase):
    """The per-call model override behind the optional Fable opening (fear pack stage S-M)."""

    SCHEMA = {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}}

    def engine(self, sdk, **options):
        self.enterContext(patch.object(claude_ai, '_sdk_client', return_value=sdk))
        self.enterContext(patch.object(claude_ai, '_fast_rejected', set()))
        return claude_ai.ClaudeEngine('claude-opus-5-6', max_parallel=2, **options)

    def reply(self, model, input_tokens=1000, output_tokens=500, cache_read=0):
        usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                cache_read_input_tokens=cache_read, cache_creation_input_tokens=0)
        return SimpleNamespace(content=[block('text', text='{"ok": true}')], stop_reason='end_turn',
                               usage=usage, model=model)

    def test_override_reaches_only_the_call_that_passes_it(self):
        sdk = FakeSDK(self.reply('claude-opus-5-6'), self.reply(claude_ai.FABLE_MODEL), self.reply('claude-opus-5-6'))
        engine = self.engine(sdk)
        engine.ask_json('s', 'plan', self.SCHEMA, label='Plan')
        engine.ask_json('s', 'opening', self.SCHEMA, effort='medium', label='Chapter 1', model='claude-fable-5-2')
        engine.ask_json('s', 'body', self.SCHEMA, label='Chapter 2')
        self.assertEqual([r['model'] for r in sdk.requests], ['claude-opus-5-6', 'claude-fable-5-2', 'claude-opus-5-6'])
        self.assertEqual(engine.model, 'claude-opus-5-6', 'The override must not stick to the engine.')
        self.assertEqual([c['model'] for c in engine.calls], ['claude-opus-5-6', 'claude-fable-5-2', 'claude-opus-5-6'])
        fable = sdk.requests[1]
        # The Fable request keeps the rest of the request: effort, structured output and the fallback opt-in,
        # and sends no thinking field (thinking is always on there).
        self.assertEqual(fable['output_config']['effort'], 'medium')
        self.assertEqual(fable['output_config']['format']['type'], 'json_schema')
        self.assertEqual((fable['betas'], fable['fallbacks']), ([claude_ai.FALLBACK_BETA], 'default'))
        self.assertNotIn('thinking', fable)
        self.assertEqual({k: v for k, v in fable.items() if k not in ('model', 'messages', 'output_config')},
                         {k: v for k, v in sdk.requests[0].items() if k not in ('model', 'messages', 'output_config')})

    def test_default_request_is_unchanged(self):
        for override in (None, '', 'claude-opus-5-6'):
            with self.subTest(override=override):
                sdk = FakeSDK(self.reply('claude-opus-5-6'))
                engine = self.engine(sdk)
                options = {} if override is None else {'model': override}
                engine.ask_json('s', 'p', self.SCHEMA, **options)
                self.assertEqual(sdk.requests[0]['model'], claude_ai.MODEL)
                self.assertEqual(sdk.requests[0]['model'], 'claude-opus-5-6')
                self.assertEqual(engine.summary()['estimated_cost_usd'], round((1000 * 4 + 500 * 20) / 1e6, 4))

    def test_fable_is_priced_at_8_and_40(self):
        self.assertEqual(claude_ai.PRICES['claude-fable-5-2'], (8.0, 40.0))
        self.assertEqual(claude_ai.PRICES['claude-opus-5-6'], (4.0, 20.0))
        sdk = FakeSDK(self.reply(claude_ai.FABLE_MODEL, 5000, 4000), self.reply('claude-opus-5-6', 5000, 4000))
        engine = self.engine(sdk)
        engine.ask_json('s', 'opening', self.SCHEMA, model=claude_ai.FABLE_MODEL)
        self.assertAlmostEqual(engine.summary()['estimated_cost_usd'], (5000 * 8 + 4000 * 40) / 1e6)
        engine.ask_json('s', 'body', self.SCHEMA)
        self.assertAlmostEqual(engine.summary(since=1)['estimated_cost_usd'], (5000 * 4 + 4000 * 20) / 1e6)
        self.assertAlmostEqual(engine.summary()['estimated_cost_usd'],
                               (5000 * 8 + 4000 * 40 + 5000 * 4 + 4000 * 20) / 1e6)
        self.assertEqual(engine.summary()['model'], 'claude-opus-5-6')

    def test_unpriced_serving_model_is_priced_as_the_requested_one(self):
        # After a server-side fallback the response names the model that served it.
        sdk = FakeSDK(self.reply('claude-some-fallback'))
        engine = self.engine(sdk)
        engine.ask_json('s', 'opening', self.SCHEMA, model=claude_ai.FABLE_MODEL)
        self.assertEqual((engine.calls[0]['model'], engine.calls[0]['requested_model']),
                         ('claude-some-fallback', 'claude-fable-5-2'))
        self.assertAlmostEqual(engine.summary()['estimated_cost_usd'], (1000 * 8 + 500 * 40) / 1e6)

    def test_cache_hits_use_each_models_share_of_the_input_price(self):
        million = 1_000_000
        sdk = FakeSDK(self.reply('claude-opus-5-6', 0, 0, million), self.reply(claude_ai.FABLE_MODEL, 0, 0, million))
        engine = self.engine(sdk)
        engine.ask_json('s', 'p', self.SCHEMA)
        engine.ask_json('s', 'p', self.SCHEMA, model=claude_ai.FABLE_MODEL)
        # $0.20 per million cache-hit tokens on both (0.05 x $4 and 0.025 x $8).
        self.assertAlmostEqual(engine.summary()['estimated_cost_usd'], 0.20 + 0.20)

    def test_fable_requests_get_a_longer_timeout(self):
        timeouts = []
        sdk = FakeSDK(self.reply(claude_ai.FABLE_MODEL), self.reply('claude-opus-5-6'))
        sdk.with_options = lambda **options: timeouts.append(options['timeout']) or sdk
        engine = self.engine(sdk)
        engine.ask_json('s', 'opening', self.SCHEMA, timeout=240, model=claude_ai.FABLE_MODEL)
        engine.ask_json('s', 'body', self.SCHEMA, timeout=240)
        self.assertEqual(timeouts, [claude_ai.SLOW_MODEL_TIMEOUT, 240])
        self.assertEqual(claude_ai.SLOW_MODEL_TIMEOUT, 420)

    def test_unknown_override_model_names_the_opening_setting(self):
        missing = anthropic.NotFoundError.__new__(anthropic.NotFoundError)
        missing.message = 'model: claude-fable-9'
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_OPENING_MODEL'):
            self.engine(FakeSDK(missing)).ask_json('s', 'p', self.SCHEMA, label='Chapter 1', model='claude-fable-9')
        missing_default = anthropic.NotFoundError.__new__(anthropic.NotFoundError)
        with self.assertRaisesRegex(claude_ai.AIError, 'Check CLAUDE_MODEL'):
            self.engine(FakeSDK(missing_default)).ask_json('s', 'p', self.SCHEMA)


class OpeningModelSettingTests(unittest.TestCase):
    def isolated(self, **values):
        self.enterContext(patch.object(claude_ai, '_env_loaded', True))
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_', 'YOUTUBE_'))}
        self.enterContext(patch.dict(os.environ, {**clean, **values}, clear=True))

    def test_off_by_default(self):
        self.isolated()
        self.assertEqual(claude_ai.opening_model(), '')
        self.isolated(CLAUDE_OPENING_MODEL='  ')
        self.assertEqual(claude_ai.opening_model(), '')

    def test_read_from_environment_or_env_file(self):
        self.isolated(CLAUDE_OPENING_MODEL='claude-fable-5-2')
        self.assertEqual(claude_ai.opening_model(), 'claude-fable-5-2')
        self.isolated()
        self.assertIn('CLAUDE_OPENING_MODEL', claude_ai.ENV_KEYS)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / '.env'
        path.write_text('CLAUDE_OPENING_MODEL=claude-fable-5-2\n', encoding='utf-8')
        claude_ai.load_env(path, force=True)
        self.assertEqual(claude_ai.opening_model(), 'claude-fable-5-2')
        # The opening setting never changes the engine's own model.
        os.environ['ANTHROPIC_API_KEY'] = 'test-key'
        self.assertEqual(claude_ai.default_engine().model, claude_ai.MODEL)



class RoutingCompatibilityTests(unittest.TestCase):
    """Per-step routing (tests/test_model_routes.py) leaves stepless callers and old reports unchanged."""

    SCHEMA = ModelOverrideTests.SCHEMA
    engine = ModelOverrideTests.engine
    reply = ModelOverrideTests.reply

    def test_fable_5_1_is_priced_at_10_and_50(self):
        self.assertEqual(claude_ai.PRICES['claude-fable-5-1'], (10.0, 50.0))
        sdk = FakeSDK(self.reply('claude-fable-5-1', 5000, 4000))
        engine = self.engine(sdk)
        engine.ask_json('s', 'critic', self.SCHEMA, model='claude-fable-5-1')
        self.assertAlmostEqual(engine.summary()['estimated_cost_usd'], (5000 * 10 + 4000 * 50) / 1e6)

    def test_stepless_requests_and_summary_keep_their_shape(self):
        sdk = FakeSDK(self.reply('claude-opus-5-6'))
        engine = self.engine(sdk)
        engine.ask_json('s', 'p', self.SCHEMA, effort='low')
        self.assertEqual((sdk.requests[0]['model'], sdk.requests[0]['output_config']['effort']),
                         ('claude-opus-5-6', 'low'))
        summary = engine.summary()
        for key in ('engine', 'model', 'fast_mode', 'calls', 'input_tokens', 'output_tokens',
                    'estimated_cost_usd', 'request_seconds'):
            self.assertIn(key, summary)
        self.assertEqual(summary['by_step']['other']['calls'], 1)


class EnvExampleTests(unittest.TestCase):
    """.env.example is what a new user copies: it names the model the code uses and every setting .env is read for."""
    TEXT = (Path(__file__).resolve().parent.parent / '.env.example').read_text(encoding='utf-8')

    def test_it_names_todays_model(self):
        self.assertIn(f'\nCLAUDE_MODEL={claude_ai.MODEL}\n', self.TEXT)

    def test_every_setting_read_from_env_is_explained(self):
        named = set(re.findall(r'^([A-Z][A-Z0-9_]+)=', self.TEXT, re.M))
        routes = {key for key in claude_ai.ENV_KEYS if key.startswith('CLAUDE_ROUTE_')}
        # A second way to sign in that the SDK reads itself: not a setting of this app.
        self.assertEqual(claude_ai.ENV_KEYS - routes - named, {'ANTHROPIC_AUTH_TOKEN'})
        self.assertIn('CLAUDE_ROUTE_PLAN', self.TEXT)  # The per-step lines are explained once, by example.

    def test_the_caps_in_it_are_the_ones_in_the_code(self):
        self.assertIn(f'\nCLAUDE_RUN_BUDGET={claude_ai.RUN_BUDGET:.2f}\nCLAUDE_RUN_HARD_CAP={claude_ai.RUN_HARD_CAP:.2f}\n', self.TEXT)
        self.assertNotRegex(self.TEXT, r'(?m)^[A-Z_]*(?:API_KEY|TOKEN)=.+$')  # A template: no key is ever filled in.


if __name__ == '__main__':
    unittest.main()
