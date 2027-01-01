"""A strict answer format the API cannot compile ("The compiled grammar is too large", seen on the first real
Dyatlov Pass run, 2026-12-21) is sent again as written instructions; the answer is checked here, repaired once,
and every call is booked against the run's budget. Fake SDK only: nothing calls the API.
"""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import anthropic

import claude_ai

SCHEMA = {'type': 'object', 'properties': {
    'title': {'type': 'string'},
    'mood': {'type': 'string', 'enum': ['dread', 'cold']},
    'chapters': {'type': 'array', 'items': {'type': 'object', 'properties': {'n': {'type': 'integer'}}}}}}
GOOD = {'title': 'Dyatlov Pass', 'mood': 'dread', 'chapters': [{'n': 1}, {'n': 2}]}


def refused(text='The compiled grammar is too large, which would cause performance issues. Simplify your tool '
                 'schemas or reduce the number of strict tools.'):
    error = anthropic.BadRequestError.__new__(anthropic.BadRequestError)
    error.message = text
    return error


class ScriptedSDK:
    """Raises or answers in order; an answer is text, served by the requested model with fixed usage."""

    def __init__(self, *steps):
        self.steps, self.requests = list(steps), []
        self.usage = SimpleNamespace(input_tokens=1000, output_tokens=500,
                                     cache_read_input_tokens=0, cache_creation_input_tokens=0)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def with_options(self, **options):
        return self

    def create(self, **body):
        self.requests.append(body)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=step)], stop_reason='end_turn',
                               usage=self.usage, model=body['model'])


class LooseFormTests(unittest.TestCase):
    def engine(self, sdk):
        self.enterContext(patch.object(claude_ai, '_env_loaded', True))
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_', 'YOUTUBE_'))}
        self.enterContext(patch.dict(os.environ, clean, clear=True))
        self.enterContext(patch.object(claude_ai, '_sdk_client', return_value=sdk))
        self.enterContext(patch.object(claude_ai, '_fast_rejected', set()))
        self.enterContext(patch.object(claude_ai, '_loose_forms', set()))
        self.enterContext(patch.object(claude_ai, '_asked_output', {}))
        return claude_ai.ClaudeEngine(max_parallel=2, kind='long')

    def ask(self, engine, schema=SCHEMA):
        return engine.ask_json('system text', 'prompt text', schema, effort='medium', max_tokens=4000,
                          label='Long video plan', step='plan')

    def test_a_refused_format_is_sent_again_as_written_instructions(self):
        sdk = ScriptedSDK(refused(), '```json\n' + json.dumps(GOOD) + '\n```')
        engine = self.engine(sdk)
        self.assertEqual(self.ask(engine), GOOD)
        first, second = sdk.requests
        self.assertIn('format', first['output_config'])
        self.assertNotIn('format', second['output_config'])
        self.assertEqual(second['output_config']['effort'], first['output_config']['effort'])
        self.assertIn('"enum": ["dread", "cold"]', second['system'])
        self.assertTrue(second['system'].startswith('system text'))
        # The refused request cost nothing; the answered one is booked once.
        self.assertEqual(len(engine.calls), 1)
        self.assertGreater(engine.budget.spent, 0)

    def test_the_process_remembers_a_refused_format(self):
        sdk = ScriptedSDK(refused(), json.dumps(GOOD), json.dumps(GOOD))
        engine = self.engine(sdk)
        self.ask(engine)
        self.ask(engine)
        self.assertEqual(len(sdk.requests), 3)
        self.assertNotIn('format', sdk.requests[2]['output_config'])

    def test_other_bad_requests_still_fail_at_once(self):
        sdk = ScriptedSDK(refused('messages: text content blocks must be non-empty'))
        engine = self.engine(sdk)
        with self.assertRaises(claude_ai.AIError):
            self.ask(engine)
        self.assertEqual(len(sdk.requests), 1)

    def test_a_misfit_answer_is_repaired_once_and_both_calls_are_booked(self):
        bad = dict(GOOD, mood='cheerful')
        del bad['title']
        sdk = ScriptedSDK(refused(), 'Here it is: ' + json.dumps(bad), json.dumps(GOOD))
        engine = self.engine(sdk)
        self.assertEqual(self.ask(engine), GOOD)
        repair = sdk.requests[2]
        note = repair['messages'][0]['content']
        self.assertIn('$.title: missing', note)
        self.assertIn("'cheerful' is not one of", note)
        self.assertNotIn('format', repair['output_config'])
        self.assertEqual(len(engine.calls), 2)
        self.assertTrue(engine.calls[1]['label'].endswith('(repair)'))

    def test_a_second_misfit_is_an_error(self):
        sdk = ScriptedSDK(refused(), 'not json', '{"title": 3}')
        engine = self.engine(sdk)
        with self.assertRaises(claude_ai.AIError) as caught:
            self.ask(engine)
        self.assertIn('does not fit the form', str(caught.exception))

    def test_no_repair_past_the_hard_cap(self):
        sdk = ScriptedSDK()
        engine = self.engine(sdk)
        engine.calls.append({'label': 'Long video plan', 'cost_usd': 0.05})  # the first answer cost $0.05
        engine.budget.spent = engine.budget.hard - 0.01                      # only $0.01 is left
        repair = lambda note: engine._repair(sdk, {}, timeout=1, retries=0, model='m', label='Long video plan',
                                             step=None, route=None, effort='medium', hold=None, override=None,
                                             hint='')
        with self.assertRaises(claude_ai.AIError) as caught:
            engine._loose_answer('not json', claude_ai.strict_schema(SCHEMA), label='Long video plan', repair=repair)
        self.assertIn('CLAUDE_RUN_HARD_CAP', str(caught.exception))
        self.assertEqual(sdk.requests, [])

    def test_an_answer_that_broke_the_strict_format_is_mended_not_thrown_away(self):
        # Opus 5.6 ends such an answer with a stop reason of its own (Opus 5.5 never did). It is paid for.
        def ended(text):
            return SimpleNamespace(content=[SimpleNamespace(type='text', text=text)], stop_reason='schema_enforcement_failed', model='claude-opus-5-6',
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0))
        for text, requests in ((json.dumps(GOOD), 1), ('{"title": 1}', 2)):
            sdk = ScriptedSDK(json.dumps(GOOD), json.dumps(GOOD))
            create, answers = sdk.create, [ended(text)]

            def first_ends_so(**body):
                answer = create(**body)
                return answers.pop() if answers else answer
            sdk.beta.messages.create = first_ends_so
            self.assertEqual(self.engine(sdk).ask_json('system', 'prompt', SCHEMA, max_tokens=4000, label='Plan'), GOOD)
            self.assertEqual(len(sdk.requests), requests)

    def test_form_problems_checks_types_required_unknown_and_enums(self):
        form = claude_ai.strict_schema(SCHEMA)
        self.assertEqual(claude_ai.form_problems(GOOD, form), [])
        problems = claude_ai.form_problems({'title': 1, 'mood': 'dread', 'chapters': [{'n': 'x'}], 'extra': 0}, form)
        self.assertIn('$.title: expected string', problems)
        self.assertIn('$.chapters[0].n: expected integer', problems)
        self.assertIn('$.extra: not allowed', problems)

    def test_the_real_fear_plan_form_is_checkable(self):
        import longform
        form = claude_ai.strict_schema(longform.plan_schema('fear'))
        self.assertTrue(claude_ai.form_problems({}, form))  # every field is required


if __name__ == '__main__':
    unittest.main()


class CachedPrefixTests(LooseFormTests):
    def test_a_cached_block_prefix_keeps_its_blocks_and_gets_the_form_after_them(self):
        sdk = ScriptedSDK(refused(), json.dumps(GOOD))
        engine = self.engine(sdk)
        prefix = [{'type': 'text', 'text': 'judge rules', 'cache_control': {'type': 'ephemeral'}}]
        engine.ask_json(prefix, 'prompt', SCHEMA, effort='medium', max_tokens=4000, label='Judge', step='judge')
        first, second = sdk.requests
        self.assertEqual(first['system'], prefix)
        self.assertEqual(second['system'][0], prefix[0])
        self.assertEqual(len(second['system']), 2)
        self.assertIn('"enum": ["dread", "cold"]', second['system'][1]['text'])


class StreamingAndRoomTests(LooseFormTests):
    def test_the_real_sdk_shape_is_streamed(self):
        final = SimpleNamespace(content=[SimpleNamespace(type='text', text=json.dumps(GOOD))], stop_reason='end_turn',
                                usage=SimpleNamespace(input_tokens=10, output_tokens=10, cache_read_input_tokens=0,
                                                      cache_creation_input_tokens=0), model='claude-opus-5-6')
        bodies = []

        class Events:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return final

        def stream(**body):
            bodies.append(body)
            return Events()

        sdk = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream, create=None)))
        self.assertIs(claude_ai.send(sdk, {'model': 'm'}), final)
        self.assertEqual(bodies, [{'model': 'm'}])

    def test_no_answer_is_cut_short_by_the_app_not_even_next_to_the_cap(self):
        # 1 January 2027: a story plan was cut off at 16,000 tokens, paid for and thrown away. The owner's rule since: every
        # request is sent with all its model can write, with the strict format or without it.
        sdk = ScriptedSDK(refused(), json.dumps(GOOD))
        engine = self.engine(sdk)
        self.ask(engine)
        self.assertEqual([(request['model'], request['max_tokens']) for request in sdk.requests],
                         [('claude-opus-5-6', 128000), ('claude-opus-5-6', 128000)])
        sdk = ScriptedSDK(json.dumps(GOOD))
        engine = self.engine(sdk)
        engine.budget.spent = engine.budget.hard - 0.40   # The cap decides whether a request starts, not how long it may be.
        self.ask(engine)
        self.assertEqual(sdk.requests[0]['max_tokens'], claude_ai.MODEL_MAX_OUTPUT[sdk.requests[0]['model']])

    def test_a_model_that_is_not_in_the_table_is_asked_about_once(self):
        asked = []

        def retrieve(name):
            asked.append(name)
            return SimpleNamespace(id=name, max_tokens=64000)

        sdk = SimpleNamespace(models=SimpleNamespace(retrieve=retrieve))
        with patch.object(claude_ai, '_sdk_client', return_value=sdk), patch.object(claude_ai, '_asked_output', {}):
            self.assertEqual(claude_ai.most_output('claude-fable-5-2', 4000), 128000)
            self.assertEqual(asked, [])   # Known: nobody is asked.
            self.assertEqual((claude_ai.most_output('claude-opus-9', 4000), claude_ai.most_output('claude-opus-9', 9000)), (64000, 64000))
            self.assertEqual(asked, ['claude-opus-9'])

    def test_a_length_the_api_refuses_is_asked_again_shorter_and_remembered(self):
        # Nothing is paid for a refused request, and a video must not stop on it.
        too_long = refused('max_tokens: 128000 > 64000, which is the maximum allowed number of output tokens for claude-opus-5-6')
        sdk = ScriptedSDK(too_long, json.dumps(GOOD), json.dumps(GOOD))
        engine = self.engine(sdk)
        self.assertEqual(self.ask(engine), GOOD)
        self.assertEqual(self.ask(engine), GOOD)
        self.assertEqual([request['max_tokens'] for request in sdk.requests], [128000, 64000, 64000])
        self.assertEqual(len(engine.calls), 2)   # Two answers were paid for, not three.

    def test_another_refusal_is_not_taken_for_a_length(self):
        learned = self.enterContext(patch.object(claude_ai, '_asked_output', {}))
        for error, asked in ((refused('messages: text content blocks must be non-empty'), 128000),
                             (refused('max_tokens: 9000 > 8192'), 9000),   # Already a small request: nothing shorter to try.
                             (OSError('max_tokens'), 128000)):
            with self.subTest(error=error):
                self.assertEqual(claude_ai.allowed_output(error, {'model': 'm', 'max_tokens': asked}), 0)
        # A refusal that names no length: the size that always worked, for this request only.
        self.assertEqual(claude_ai.allowed_output(refused('max_tokens is too large for this model'), {'model': 'm', 'max_tokens': 128000}),
                         claude_ai.ROUTED_MAX_TOKENS)
        self.assertEqual(learned, {})

    def test_when_nobody_can_say_the_callers_own_size_is_kept(self):
        # Larger than the model allows would be refused by the API: better the size that worked before.
        with patch.object(claude_ai, '_sdk_client', side_effect=OSError('offline')), patch.object(claude_ai, '_asked_output', {}):
            self.assertEqual(claude_ai.most_output('claude-opus-9', 4000), claude_ai.ROUTED_MAX_TOKENS)
            self.assertEqual(claude_ai.most_output('claude-opus-9', 20000), 20000)

    def test_the_written_format_asks_for_no_json_draft_in_the_reasoning(self):
        self.assertIn('do not draft or write out the JSON', claude_ai.LOOSE_FORM_NOTE)
