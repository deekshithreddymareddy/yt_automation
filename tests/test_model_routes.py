"""Per-step model routing and the per-run Claude budget (claude_ai.ROUTES, Budget, route_for).

Every test uses a fake SDK client and a clean environment: nothing here calls the API or reads the real .env.
"""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import anthropic

import claude_ai

SCHEMA = {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}}
OPUS, FABLE, CRITIC = 'claude-opus-5-6', 'claude-fable-5-2', 'claude-fable-5-2'
NO_FAST = 'claude-fable-5-1'  # A model a .env line may still name: dearer, and without a fast mode.


class EchoSDK:
    """Answers every request with {"ok": true}, served by the requested model, with fixed usage."""

    def __init__(self, input_tokens=1000, output_tokens=500, errors=()):
        self.requests, self.timeouts, self.errors = [], [], list(errors)
        self.usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                     cache_read_input_tokens=0, cache_creation_input_tokens=0)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def with_options(self, **options):
        self.timeouts.append(options['timeout'])
        return self

    def create(self, **body):
        self.requests.append(body)
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(content=[SimpleNamespace(type='text', text='{"ok": true}')], stop_reason='end_turn',
                               usage=self.usage, model=body['model'])


def not_found(text='model: claude-fable-5-1'):
    error = anthropic.NotFoundError.__new__(anthropic.NotFoundError)
    error.message = text
    return error


class RouteTestCase(unittest.TestCase):
    # The caps these tests were worked out for: a tight purse makes the guard decide. The owner's own ($4 a video) are in OwnersCapTests.
    CAPS = (1.5, 2.0)

    def isolated(self, **values):
        # Never read the real .env here, and hide any real Claude setting in this process.
        self.enterContext(patch.object(claude_ai, '_env_loaded', True))
        if self.CAPS:
            self.enterContext(patch.multiple(claude_ai, RUN_BUDGET=self.CAPS[0], RUN_HARD_CAP=self.CAPS[1]))
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_', 'YOUTUBE_'))}
        self.enterContext(patch.dict(os.environ, {**clean, **values}, clear=True))

    def engine(self, sdk=None, kind='long', **values):
        self.isolated(**values)
        self.sdk = sdk or EchoSDK()
        self.enterContext(patch.object(claude_ai, '_sdk_client', return_value=self.sdk))
        self.enterContext(patch.object(claude_ai, '_fast_rejected', set()))
        return claude_ai.ClaudeEngine(max_parallel=2, kind=kind)


class PriceTests(unittest.TestCase):
    def test_every_model_in_use_is_priced(self):
        self.assertEqual(claude_ai.PRICES[OPUS], (4.0, 20.0))
        self.assertEqual(claude_ai.PRICES[FABLE], (8.0, 40.0))
        self.assertEqual(claude_ai.PRICES[NO_FAST], (10.0, 50.0))
        # Cache reads: $0.20, $0.20 and $0.25 per million tokens.
        for model, cache_read in ((OPUS, .20), (FABLE, .20), (NO_FAST, .25)):
            self.assertAlmostEqual(claude_ai.PRICES[model][0] * claude_ai.CACHE_READ_SHARE[model], cache_read)

    def test_fable_5_1_call_cost(self):
        call = {'model': NO_FAST, 'speed': 'standard', 'input_tokens': 2000, 'output_tokens': 1000,
                'cache_read_input_tokens': 1_000_000, 'cache_creation_input_tokens': 0}
        self.assertAlmostEqual(claude_ai.call_cost(call), (2000 * 10 + 1000 * 50) / 1e6 + .25)


class CacheWritePriceTests(RouteTestCase):
    CALL = {'model': FABLE, 'speed': 'standard', 'input_tokens': 0, 'output_tokens': 0,
            'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 1_000_000}

    def test_a_write_without_a_ttl_split_is_priced_at_the_5_minute_rate(self):
        self.assertAlmostEqual(claude_ai.call_cost(dict(self.CALL)), 8.0 * 1.25)

    def test_a_1_hour_write_costs_twice_the_input_price(self):
        call = {**self.CALL, 'cache_creation_1h_input_tokens': 1_000_000}
        self.assertAlmostEqual(claude_ai.call_cost(call), 8.0 * 2.0)
        mixed = {**self.CALL, 'cache_creation_1h_input_tokens': 400_000}
        self.assertAlmostEqual(claude_ai.call_cost(mixed), 8.0 * (0.6 * 1.25 + 0.4 * 2.0))
        odd = {**self.CALL, 'cache_creation_1h_input_tokens': 5_000_000}  # Never more than was written.
        self.assertAlmostEqual(claude_ai.call_cost(odd), 8.0 * 2.0)

    def test_the_engine_records_the_1_hour_part_from_the_usage(self):
        sdk = EchoSDK()
        sdk.usage = SimpleNamespace(input_tokens=10, output_tokens=10, cache_read_input_tokens=0,
                                    cache_creation_input_tokens=1000,
                                    cache_creation=SimpleNamespace(ephemeral_1h_input_tokens=600,
                                                                   ephemeral_5m_input_tokens=400))
        engine = self.engine(sdk)
        engine.ask_json('s', 'p', SCHEMA, effort='medium')
        call = engine.calls[0]
        self.assertEqual(call['cache_creation_1h_input_tokens'], 600)
        self.assertAlmostEqual(call['cost_usd'], round(claude_ai.call_cost(call), 6))
        plain = dict(call, cache_creation_1h_input_tokens=0)
        self.assertGreater(claude_ai.call_cost(call), claude_ai.call_cost(plain))


class DefaultRouteTests(RouteTestCase):
    def test_only_the_two_models_the_owner_asked_for_are_used(self):
        # 26 December 2026: "use fable 5.2 and opus 5.6".
        used = {model or claude_ai.MODEL for model, _ in claude_ai.ROUTES.values()}
        self.assertEqual(used | {claude_ai.BUDGET_FALLBACK_MODEL}, {'claude-opus-5-6', 'claude-fable-5-2'})

    def test_viewer_facing_steps_use_fable_bulk_uses_opus(self):
        engine = self.engine()
        # 2026-12-21: the plan moved to Opus 'high' and the openings to Fable 'medium' so a real video fits $2.
        expected = {'plan': (OPUS, 'high'), 'opening': (FABLE, 'medium'), 'package': (FABLE, 'high'),
                    'chapter': (OPUS, 'medium'), 'wrapup': (OPUS, 'medium'), 'idea': (OPUS, 'medium'),
                    'factcheck': (OPUS, 'medium'), 'short': (OPUS, 'medium'), 'critic': (CRITIC, 'medium'),
                    # The script picker (judge.py): Opus writes the pitches, Fable 5.2 judges them.
                    'pitch': (OPUS, 'medium'), 'judge': (FABLE, 'medium'),
                    'voice_fix': (OPUS, 'low'),  # the few stiff lines of the free voice gate
                    'repair': (OPUS, 'medium'),  # chapters that repeat or read like a documentary (youtuber/repair.py)
                    # A story told in the owner's 5 steps (youtuber/story.py): Fable writes what is spoken.
                    'facts': (OPUS, 'medium'), 'story_plan': (FABLE, 'high'), 'scene': (FABLE, 'medium'),
                    'look': (OPUS, 'medium'), 'painted': (OPUS, 'medium'), 'telling': (FABLE, 'medium'), 'pick': (FABLE, 'medium'),  # told twice, and the better one kept
                    'human': (FABLE, 'medium'), 'story_fix': (OPUS, 'medium'), 'pictures': (OPUS, 'medium')}
        self.assertEqual(set(expected), set(claude_ai.ROUTES))
        for step, (model, effort) in expected.items():
            with self.subTest(step=step):
                route = engine.route_for(step, effort='medium')
                self.assertEqual((route.model, route.effort, route.reason), (model, effort, 'route'))

    def test_bulk_steps_follow_claude_model(self):
        engine = self.engine(CLAUDE_MODEL='claude-other')
        self.assertEqual(engine.route_for('chapter').model, 'claude-other')
        self.assertEqual(engine.route_for('plan').model, 'claude-other')  # the plan follows CLAUDE_MODEL too
        self.assertEqual(engine.route_for('package').model, FABLE)

    def test_step_request_sends_the_routed_model_and_records_where_money_went(self):
        engine = self.engine()
        engine.ask_json('s', 'plan', SCHEMA, effort='medium', label='Long video plan', step='plan')
        engine.ask_json('s', 'chapter', SCHEMA, effort='medium', label='Long video chapter 2', step='chapter')
        engine.ask_json('s', 'critic', SCHEMA, effort='medium', label='Critic', step='critic')
        self.assertEqual([(r['model'], r['output_config']['effort']) for r in self.sdk.requests],
                         [(OPUS, 'high'), (OPUS, 'medium'), (CRITIC, 'medium')])
        plan = engine.calls[0]
        self.assertEqual((plan['step'], plan['routed_model'], plan['requested_model'], plan['model'], plan['route']),
                         ('plan', OPUS, OPUS, OPUS, 'route'))
        self.assertAlmostEqual(plan['cost_usd'], (1000 * 4 + 500 * 20) / 1e6)
        summary = engine.summary()
        self.assertEqual(set(summary['by_step']), {'plan', 'chapter', 'critic'})
        self.assertEqual(summary['by_step']['critic']['models'], {CRITIC: 1})
        self.assertAlmostEqual(sum(row['cost_usd'] for row in summary['by_step'].values()),
                               summary['estimated_cost_usd'], places=4)
        self.assertAlmostEqual(summary['budget']['spent_usd'], summary['estimated_cost_usd'], places=4)
        self.assertEqual(summary['budget']['reserved_usd'], 0)
        self.assertEqual(summary['routes'], 'on')

    def test_fable_5_1_gets_the_slow_model_timeout(self):
        engine = self.engine()
        engine.ask_json('s', 'p', SCHEMA, timeout=240, step='critic')
        self.assertEqual(self.sdk.timeouts, [claude_ai.SLOW_MODEL_TIMEOUT])

    def test_no_step_keeps_the_default_model_and_effort(self):
        engine = self.engine()
        engine.budget.spent = 5.0  # Far past both caps: calls without a step are never guarded or moved.
        engine.ask_json('s', 'p', SCHEMA, effort='low')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', model=FABLE)
        self.assertEqual([(r['model'], r['output_config']['effort']) for r in self.sdk.requests],
                         [(claude_ai.MODEL, 'low'), (FABLE, 'medium')])
        self.assertNotIn('step', engine.calls[0])
        self.assertEqual(engine.summary()['by_step']['other']['calls'], 2)

    def test_explicit_model_wins_over_the_table(self):
        engine = self.engine()
        engine.ask_json('s', 'opening', SCHEMA, effort='medium', step='opening', model=CRITIC)
        self.assertEqual(self.sdk.requests[0]['model'], CRITIC)


class EnvOverrideTests(RouteTestCase):
    def test_per_step_overrides(self):
        engine = self.engine(CLAUDE_ROUTE_OPENING=OPUS, CLAUDE_ROUTE_CHAPTER='claude-fable-5-2:xhigh',
                             CLAUDE_ROUTE_PACKAGE=':medium', CLAUDE_ROUTE_CRITIC='default',
                             CLAUDE_ROUTE_PLAN='claude-fable-5-2:loud')
        self.assertEqual(engine.route_for('opening')[1:3], (OPUS, 'medium'))
        self.assertEqual(engine.route_for('chapter')[1:3], (FABLE, 'xhigh'))
        self.assertEqual(engine.route_for('package')[1:3], (FABLE, 'medium'))
        self.assertEqual(engine.route_for('critic')[1:3], (OPUS, 'medium'))
        self.assertEqual(engine.route_for('plan')[1:3], (FABLE, 'high'), 'An unknown effort keeps the table value.')

    def test_overrides_and_budget_come_from_env_file(self):
        self.isolated()
        for key in ('CLAUDE_ROUTES', 'CLAUDE_RUN_BUDGET', 'CLAUDE_RUN_HARD_CAP', 'CLAUDE_ROUTE_OPENING',
                    'CLAUDE_ROUTE_CRITIC'):
            self.assertIn(key, claude_ai.ENV_KEYS)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / '.env'
        path.write_text('CLAUDE_ROUTE_OPENING=claude-opus-5-6\nCLAUDE_RUN_BUDGET=1.8\n', encoding='utf-8')
        claude_ai.load_env(path, force=True)
        self.assertEqual(claude_ai.route_table()['opening'], (OPUS, 'medium'))
        self.assertEqual(claude_ai.run_caps(), (1.8, 2.0))


class OwnersCapTests(RouteTestCase):
    CAPS = None

    def test_a_long_video_may_cost_four_dollars_and_a_short_sixty_cents_as_before(self):
        self.isolated()
        self.assertEqual(claude_ai.run_caps('long'), (3.0, 4.0))
        self.assertEqual(claude_ai.run_caps('short'), (0.45, 0.6))
        engine = self.engine()
        engine.budget.spent = 3.99
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_RUN_HARD_CAP'):
            engine.ask_json('s', 'p', SCHEMA, step='scene')
        self.assertEqual(self.sdk.requests, [])


class RoutesOffTests(RouteTestCase):
    def test_off_sends_exactly_what_a_stepless_request_sends(self):
        on = self.engine()
        on.ask_json('sys', 'prompt', SCHEMA, effort='medium', max_tokens=9000, label='Chapter 1')
        stepless = self.sdk.requests[0]
        off = self.engine(CLAUDE_ROUTES='off')
        off.budget.spent = 50.0  # No budget guard either when routing is off.
        for step in claude_ai.ROUTES:
            off.ask_json('sys', 'prompt', SCHEMA, effort='medium', max_tokens=9000, label='Chapter 1', step=step)
        self.assertTrue(all(request == stepless for request in self.sdk.requests))
        self.assertEqual({c['route'] for c in off.calls}, {'off'})
        self.assertEqual(off.route_for('plan', effort='low')[1:3], (claude_ai.MODEL, 'low'))
        self.assertEqual(off.summary()['routes'], 'off')

    def test_off_keeps_the_opening_override(self):
        engine = self.engine(CLAUDE_ROUTES='off')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='opening', model=FABLE)
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='plan')
        self.assertEqual([r['model'] for r in self.sdk.requests], [FABLE, claude_ai.MODEL])


class BudgetTests(RouteTestCase):
    def test_over_the_soft_cap_a_fable_step_falls_back_to_opus(self):
        engine = self.engine()
        engine.budget.spent = 1.40
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='package')
        self.assertEqual((self.sdk.requests[0]['model'], self.sdk.requests[0]['output_config']['effort']),
                         (OPUS, 'medium'))
        call = engine.calls[0]
        self.assertEqual((call['route'], call['routed_model'], call['requested_model']), ('soft_cap', FABLE, OPUS))
        self.assertEqual(engine.summary()['by_step']['package']['fallbacks'], 1)

    def test_soft_cap_setting(self):
        engine = self.engine(CLAUDE_RUN_BUDGET='0.32')
        self.assertEqual(engine.route_for('plan', effort='medium').model, OPUS)  # Fable plan projects $0.31.
        self.assertEqual(engine.route_for('opening', effort='medium').model, FABLE)  # $0.25 fits.

    def test_opus_steps_still_run_between_the_caps(self):
        engine = self.engine()
        engine.budget.spent = 1.60
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')
        self.assertEqual((self.sdk.requests[0]['model'], engine.calls[0]['route']), (OPUS, 'over_soft_cap'))

    def test_the_judge_keeps_fable_past_the_soft_cap(self):
        # Gate 3 must be judged by Fable 5.2, not by the Opus that wrote the chapters: no soft-cap downgrade.
        engine = self.engine()
        engine.budget.spent = 1.60
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='judge')
        self.assertEqual((self.sdk.requests[0]['model'], engine.calls[0]['route']), (FABLE, 'over_soft_cap'))
        self.assertEqual(engine.route_for('package', effort='medium').model, OPUS, 'Other Fable steps still drop.')
        self.assertIn('judge', claude_ai.SOFT_CAP_EXEMPT)

    def test_the_judge_still_stops_at_the_hard_cap(self):
        engine = self.engine()
        engine.budget.spent = 1.97
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_RUN_HARD_CAP'):
            engine.ask_json('s', 'p', SCHEMA, effort='medium', label='Script judge', step='judge')
        self.assertEqual(self.sdk.requests, [])
        self.assertEqual(engine.budget.reserved, 0)

    def test_an_unavailable_fable_judge_still_falls_back(self):
        # Exempt from the soft cap is not exempt from a key without Fable: the fallback still runs.
        engine = self.engine()
        route = engine._choose('judge', 'medium', None, 6000, 'Script judge', unavailable=True)
        self.assertEqual((route.model, route.reason), (OPUS, 'unavailable'))

    def test_hard_cap_raises_before_any_request(self):
        engine = self.engine()
        engine.budget.spent = 1.95
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_RUN_HARD_CAP') as caught:
            engine.ask_json('s', 'p', SCHEMA, effort='medium', label='Long video chapter 5', step='chapter')
        self.assertIn('Long video chapter 5', str(caught.exception))
        self.assertEqual(self.sdk.requests, [])
        self.assertEqual(engine.budget.reserved, 0)
        with self.assertRaises(claude_ai.AIError):
            engine.route_for('plan')

    def test_in_flight_requests_count_against_the_budget(self):
        # Parallel chapters: what is reserved by requests still running is treated as spent.
        engine = self.engine()
        engine.budget.reserved = 1.45
        self.assertEqual(engine.route_for('opening', effort='medium').reason, 'soft_cap')
        engine.ask_json('s', 'p', SCHEMA, step='chapter')
        self.assertAlmostEqual(engine.budget.reserved, 1.45, msg='A finished request drops only its own reservation.')

    def test_reservation_is_released_after_an_error(self):
        bad = anthropic.BadRequestError.__new__(anthropic.BadRequestError)
        bad.message = 'bad'
        engine = self.engine(EchoSDK(errors=[bad]))
        with self.assertRaises(claude_ai.AIError):
            engine.ask_json('s', 'p', SCHEMA, step='plan')
        self.assertEqual((engine.budget.reserved, engine.budget.spent), (0, 0))

    def test_short_runs_get_a_share_of_the_caps(self):
        self.isolated()
        self.assertEqual(claude_ai.run_caps('long'), (1.5, 2.0))
        self.assertEqual(claude_ai.run_caps('short'), (0.225, 0.3))
        self.isolated(CLAUDE_RUN_BUDGET='3', CLAUDE_RUN_HARD_CAP='2.5')
        self.assertEqual(claude_ai.run_caps(), (2.5, 2.5), 'The soft cap never exceeds the hard cap.')
        self.isolated(CLAUDE_RUN_BUDGET='lots', CLAUDE_RUN_HARD_CAP='-1')
        self.assertEqual(claude_ai.run_caps(), (1.5, 2.0))
        engine = self.engine(kind='short')
        self.assertEqual((engine.budget.soft, engine.budget.hard), (0.225, 0.3))

    def test_engine_for_passes_the_run_kind(self):
        self.isolated(ANTHROPIC_API_KEY='test-key')
        self.assertEqual(claude_ai.engine_for('claude', kind='short').budget.hard, 0.3)
        self.assertEqual(claude_ai.default_engine().budget.hard, 2.0)


class UnavailableModelTests(RouteTestCase):
    def test_a_routed_model_this_key_cannot_use_falls_back_to_opus(self):
        engine = self.engine(EchoSDK(errors=[not_found()]))
        self.assertEqual(engine.ask_json('s', 'p', SCHEMA, effort='medium', step='critic'), {'ok': True})
        self.assertEqual([r['model'] for r in self.sdk.requests], [CRITIC, OPUS])
        self.assertEqual((engine.calls[0]['route'], engine.calls[0]['routed_model']), ('unavailable', CRITIC))
        self.assertEqual(engine.budget.reserved, 0)

    def test_an_explicit_model_still_fails_and_names_its_setting(self):
        engine = self.engine(EchoSDK(errors=[not_found('model: claude-fable-9')]))
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_OPENING_MODEL'):
            engine.ask_json('s', 'p', SCHEMA, step='opening', model='claude-fable-9')
        self.assertEqual(len(self.sdk.requests), 1)


def speed_not_supported():
    error = anthropic.BadRequestError.__new__(anthropic.BadRequestError)
    error.message = 'speed "fast" is not supported for this model'
    return error


class FastModeRouteTests(RouteTestCase):
    def test_a_model_without_fast_mode_is_never_asked_for_it_and_cannot_turn_it_off(self):
        # Fable 5.1 has no fast mode: asking would 400 and used to switch fast mode off for the whole process.
        engine = self.engine(CLAUDE_FAST_MODE='1', CLAUDE_ROUTE_CRITIC=NO_FAST)
        for step in ('chapter', 'critic', 'chapter', 'package'):
            engine.ask_json('s', 'p', SCHEMA, effort='medium', step=step)
        self.assertEqual([(r['model'], r.get('speed')) for r in self.sdk.requests],
                         [(OPUS, 'fast'), (NO_FAST, None), (OPUS, 'fast'), (FABLE, 'fast')])
        self.assertEqual(claude_ai._fast_rejected, set())
        self.assertTrue(engine.summary()['fast_mode'])

    def test_a_fast_refusal_turns_fast_off_for_that_model_only(self):
        engine = self.engine(EchoSDK(errors=[speed_not_supported()]), CLAUDE_FAST_MODE='1')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='package')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='package')
        self.assertEqual([(r['model'], r.get('speed')) for r in self.sdk.requests],
                         [(FABLE, 'fast'), (FABLE, None), (OPUS, 'fast'), (FABLE, None)])
        self.assertEqual(claude_ai._fast_rejected, {FABLE})
        self.assertTrue(claude_ai.ClaudeEngine(kind='long')._fast_for(OPUS), 'A new run keeps fast Opus.')

    def test_the_projection_prices_fast_mode_where_it_will_be_used(self):
        engine = self.engine(CLAUDE_FAST_MODE='1', CLAUDE_ROUTE_CRITIC=NO_FAST)
        chapter = claude_ai.projected_cost('chapter', OPUS, 'medium')
        self.assertAlmostEqual(engine.route_for('chapter', effort='medium').projected_usd, 2 * chapter)
        self.assertAlmostEqual(engine.route_for('critic', effort='medium').projected_usd,
                               claude_ai.projected_cost('critic', NO_FAST, 'medium'), msg='No fast mode, no 2x.')

    def test_fast_chapters_never_cross_the_hard_cap(self):
        # Each fast chapter really costs $0.16. Priced at the standard $0.08, they ran to $2.04 on a $2.00 cap.
        engine = self.engine(EchoSDK(input_tokens=4000, output_tokens=3200), CLAUDE_FAST_MODE='1')
        engine.budget.spent = 1.40
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_RUN_HARD_CAP'):
            for index in range(7):
                engine.ask_json('s', 'p', SCHEMA, effort='medium', label=f'Chapter {index}', step='chapter')
        self.assertEqual(len(self.sdk.requests), 3)
        self.assertLessEqual(engine.budget.spent, engine.budget.hard)


class BookingTests(RouteTestCase):
    def test_a_finished_call_is_never_counted_twice(self):
        engine = self.engine()
        seen, ask = [], engine._ask

        def probe(*args, **kwargs):
            # The moment _ask returns, before ask_json's own clean-up: a parallel step would check here.
            result = ask(*args, **kwargs)
            seen.append((engine.budget.spent, engine.budget.reserved))
            return result

        engine._ask = probe
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')
        self.assertEqual(seen, [(engine.calls[0]['cost_usd'], 0.0)])

    def test_the_hard_cap_message_counts_requests_in_progress(self):
        engine = self.engine()
        engine.budget.reserved = 1.95
        with self.assertRaisesRegex(claude_ai.AIError, r'about \$1\.95 of Claude spent or in progress'):
            engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')

    def test_unknown_models_are_priced_the_same_way_both_times(self):
        tokens_in, tokens_out = claude_ai.STEP_TOKENS['chapter']
        call = {'model': 'claude-unknown', 'speed': 'standard', 'input_tokens': tokens_in,
                'output_tokens': tokens_out, 'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0}
        self.assertEqual(claude_ai.model_price('claude-unknown'), (10.0, 50.0))
        self.assertAlmostEqual(claude_ai.call_cost(call), (tokens_in * 10 + tokens_out * 50) / 1e6)
        self.assertAlmostEqual(claude_ai.call_cost(call), claude_ai.projected_cost('chapter', 'claude-unknown',
                                                                                   'medium'))
        # Known models a setting might name are counted at their own price, not Opus 5.5's.
        self.assertAlmostEqual(claude_ai.call_cost(dict(call, model='claude-opus-5')),
                               (tokens_in * 5 + tokens_out * 25) / 1e6)


class SettingMistakeTests(RouteTestCase):
    def test_a_wrong_claude_model_fails_loudly_instead_of_moving_to_opus(self):
        engine = self.engine(EchoSDK(errors=[not_found('model: claude-typo')]), CLAUDE_MODEL='claude-typo')
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_MODEL'):
            engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')
        self.assertEqual([r['model'] for r in self.sdk.requests], ['claude-typo'])
        self.assertEqual(engine.budget.reserved, 0)

    def test_a_route_override_model_the_key_cannot_use_still_falls_back(self):
        engine = self.engine(EchoSDK(errors=[not_found('model: claude-fable-9')]),
                             CLAUDE_ROUTE_CHAPTER='claude-fable-9')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')
        self.assertEqual([r['model'] for r in self.sdk.requests], ['claude-fable-9', OPUS])

    def test_misspelt_steps_and_kinds_are_rejected(self):
        engine = self.engine()
        for call in (lambda: engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapters'),
                     lambda: engine.route_for('Plan'), lambda: claude_ai.run_caps('shorts'),
                     lambda: claude_ai.ClaudeEngine(kind='shorts')):
            with self.assertRaises(ValueError):
                call()
        off = self.engine(CLAUDE_ROUTES='off')
        with self.assertRaisesRegex(ValueError, 'chapters'):
            off.ask_json('s', 'p', SCHEMA, effort='medium', step='chapters')
        self.assertEqual(self.sdk.requests, [])


class EffortAndRoomTests(RouteTestCase):
    def test_an_omitted_effort_falls_back_at_the_table_effort(self):
        engine = self.engine()
        engine.ask_json('s', 'p', SCHEMA)
        engine.budget.spent = 1.40
        engine.ask_json('s', 'p', SCHEMA, step='package')
        self.assertEqual([(r['model'], r['output_config']['effort']) for r in self.sdk.requests],
                         [(OPUS, 'low'), (OPUS, 'high')])

    def test_the_guard_counts_steps_that_think_longer_with_more(self):
        engine = self.engine()
        sizes = [engine.route_for(step, effort=effort, max_tokens=size).max_tokens for step, effort, size in (
            ('plan', 'medium', 10000),      # Opus, high
            ('chapter', 'medium', 9000),    # as asked
            ('idea', 'low', 7000),          # low -> medium
            ('plan', 'medium', 20000))]     # already enough
        self.assertEqual(sizes, [claude_ai.ROUTED_MAX_TOKENS, 9000, claude_ai.ROUTED_MAX_TOKENS, 20000])
        engine.budget.spent = 1.40  # Back on Opus at the caller's effort: the caller's own size again.
        self.assertEqual(engine.route_for('opening', effort='medium', max_tokens=10000).max_tokens, 10000)

    def test_every_request_is_sent_with_all_its_model_can_write(self):
        # 1 January 2027, the owner's rule: the sizes above decide whether a request may start, never how long its answer may be.
        engine = self.engine()
        engine.ask_json('s', 'p', SCHEMA, effort='medium', max_tokens=10000, step='plan')
        engine.ask_json('s', 'p', SCHEMA, effort='medium', max_tokens=9000, step='chapter')
        engine.ask_json('s', 'p', SCHEMA, max_tokens=300)   # a request without a step too
        engine.budget.spent = 1.40
        engine.ask_json('s', 'p', SCHEMA, effort='medium', max_tokens=10000, step='opening')
        self.assertEqual([r['max_tokens'] for r in self.sdk.requests], [claude_ai.MODEL_MAX_OUTPUT[r['model']] for r in self.sdk.requests])
        self.assertEqual({r['max_tokens'] for r in self.sdk.requests}, {128000})

class StreamSDK:
    """A fake SDK that streams: each request records when it was sent and when its first event came; the first
    request of the test holds its first event until every other request has had the chance to be sent."""

    def __init__(self, hold=0.3):
        import threading
        self.hold, self.lock, self.log, self.requests = hold, threading.Lock(), [], []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def with_options(self, **options):
        return self

    def stream(self, **body):
        import time
        sdk = self
        with self.lock:
            self.requests.append(body)
            number = len(self.requests)
            self.log.append(('sent', number))
        usage = SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        final = SimpleNamespace(content=[SimpleNamespace(type='text', text='{"ok": true}')], stop_reason='end_turn',
                                usage=usage, model=body['model'])

        class Events:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __next__(self):
                if number == 1:
                    time.sleep(sdk.hold)  # the writer reads its prompt; nobody else may be sent meanwhile
                with sdk.lock:
                    sdk.log.append(('started', number))
                return 'message_start'

            def get_final_message(self):
                return final

        return Events()


VIDEO_PLAN = '<video_plan>\n' + '{"title": "The tent", "chapters": ["' + 'beat ' * 500 + '"]}' + '\n</video_plan>'


class PrefixCacheTests(RouteTestCase):
    def test_a_chapter_sends_the_shared_plan_as_a_cached_prefix(self):
        engine = self.engine()
        prompt = VIDEO_PLAN + '\n\nWrite chapter 3 of 7: "The ravine".'
        for step in ('opening', 'chapter', 'wrapup'):
            engine.ask_json('system rules', prompt, SCHEMA, effort='medium', step=step)
        for request in self.sdk.requests:
            head, tail = request['messages'][0]['content']
            self.assertEqual(head, {'type': 'text', 'text': VIDEO_PLAN, 'cache_control': {'type': 'ephemeral'}})
            self.assertEqual(tail, {'type': 'text', 'text': '\n\nWrite chapter 3 of 7: "The ravine".'})
            self.assertEqual(request['system'], 'system rules')  # before the mark: part of the cached prefix

    def test_other_steps_short_plans_and_the_off_switch_send_the_prompt_as_it_is(self):
        engine = self.engine()
        prompt = VIDEO_PLAN + '\nWrite.'
        engine.ask_json('s', prompt, SCHEMA, effort='medium', step='plan')
        engine.ask_json('s', prompt, SCHEMA, effort='medium', step='package')
        engine.ask_json('s', '<video_plan>{}</video_plan>\nWrite.', SCHEMA, effort='medium', step='chapter')
        engine.ask_json('s', 'no plan here', SCHEMA, effort='medium', step='chapter')
        self.assertTrue(all(isinstance(r['messages'][0]['content'], str) for r in self.sdk.requests))
        off = self.engine(CLAUDE_PREFIX_CACHE='off')
        off.ask_json('s', prompt, SCHEMA, effort='medium', step='chapter')
        self.assertIsInstance(self.sdk.requests[-1]['messages'][0]['content'], str)
        self.assertFalse(off.prefix_cache)

    def test_parallel_chapters_wait_for_the_one_that_writes_the_prefix(self):
        # Sent together, every chapter would pay the full price: the cache is readable only once the writer streams.
        sdk = StreamSDK()
        engine = self.engine(sdk)
        engine.max_parallel = 4
        engine._slots = __import__('threading').BoundedSemaphore(4)
        prompts = [VIDEO_PLAN + f'\nWrite chapter {n}.' for n in range(4)]
        engine.map(lambda prompt: engine.ask_json('s', prompt, SCHEMA, effort='medium', step='chapter'), prompts)
        first_start = sdk.log.index(('started', 1))
        later_sends = [i for i, (kind, number) in enumerate(sdk.log) if kind == 'sent' and number > 1]
        self.assertEqual(len(later_sends), 3)
        self.assertTrue(all(i > first_start for i in later_sends), sdk.log)

    def test_another_prefix_or_model_is_its_own_cache_entry(self):
        sdk = StreamSDK(hold=0.0)
        engine = self.engine(sdk)
        engine.ask_json('s', VIDEO_PLAN + '\nA.', SCHEMA, effort='medium', step='chapter')
        engine.ask_json('s', VIDEO_PLAN.replace('tent', 'pine') + '\nB.', SCHEMA, effort='medium', step='chapter')
        engine.ask_json('s', VIDEO_PLAN + '\nC.', SCHEMA, effort='medium', step='opening', model=FABLE)
        self.assertEqual(len(engine._prefix_gates), 3)

    def test_send_reports_the_start_and_returns_the_whole_answer(self):
        sdk = StreamSDK(hold=0.0)
        started = []
        answer = claude_ai.send(sdk, {'model': OPUS}, lambda: started.append(True))
        self.assertTrue(started)
        self.assertEqual(answer.stop_reason, 'end_turn')
        failing = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
            create=lambda **body: (_ for _ in ()).throw(RuntimeError('boom')))))
        released = []
        with self.assertRaises(RuntimeError):
            claude_ai.send(failing, {'model': OPUS}, lambda: released.append(True))
        self.assertTrue(released, 'a failed writer must never keep the others waiting')

    def test_expected_savings_per_call(self):
        # Opus 5.5: a read costs 0.05x of $4/M; the writer pays 1.25x.
        self.assertAlmostEqual(claude_ai.cache_read_saving('chapter', OPUS), (5000 + claude_ai.PLAYBOOK_PREFIX) * 4 * 0.95 / 1e6)
        self.assertAlmostEqual(claude_ai.cache_write_premium('chapter', OPUS), (5000 + claude_ai.PLAYBOOK_PREFIX) * 4 * 1.2 / 1e6)
        self.assertEqual(claude_ai.cache_read_saving('plan', OPUS), 0.0)


class GuardedEffortTests(RouteTestCase):
    def test_the_plan_keeps_high_effort_only_when_the_guard_allows_it(self):
        engine = self.engine()
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='plan')  # no guard: the table's 'high'
        engine.upgrade = lambda step: False
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='plan')
        engine.upgrade = lambda step: True
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='plan')
        engine.upgrade = lambda step: 1 / 0  # a guard error changes nothing
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='plan')
        self.assertEqual([r['output_config']['effort'] for r in self.sdk.requests], ['high', 'medium', 'high', 'high'])
        engine.upgrade = lambda step: False
        engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter')  # not a guarded step
        self.assertEqual(self.sdk.requests[-1]['output_config']['effort'], 'medium')


class CostModelTests(unittest.TestCase):
    # The first real long fear video (run 34a0f272, Dyatlov Pass, 10 minutes, 2026-12-21), ai.by_step of its run.json:
    # every call on Opus 5.5, the plan at 'high', the rest at 'medium'; dollars per call.
    REAL_RUN = {'pitch': ('medium', 0.0998), 'plan': ('high', 0.5669), 'chapter': ('medium', 0.6784 / 6),
                'opening': ('medium', 0.3965 / 3), 'wrapup': ('medium', 0.0619)}

    def test_estimates_match_the_first_real_long_video(self):
        for step, (effort, real) in self.REAL_RUN.items():
            with self.subTest(step=step):
                more, out = claude_ai.PLAYBOOK_TOKENS.get(step, (0, 0))  # added since that run
                added = (more * 4 + out * claude_ai.EFFORT_OUTPUT_SCALE[effort] * 20) / 1e6
                self.assertAlmostEqual(claude_ai.projected_cost(step, OPUS, effort) - added, real, delta=0.002)

    def test_the_full_route_table_no_longer_fits_the_soft_cap_so_the_guard_decides(self):
        # Every step on its routed model (Fable openings and package, the plan at 'high') would cost more than the
        # owner's whole $2 cap at the measured sizes: judge.Guard keeps the package and the fact check and buys the
        # upgrades and judge gates in its cut order (test_judge.WholeVideoBudgetTests).
        steps = ['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 5 + ['wrapup', 'package', 'factcheck']
        total = sum(claude_ai.projected_cost(step, claude_ai.ROUTES[step][0] or OPUS, claude_ai.ROUTES[step][1])
                    for step in steps)
        self.assertGreater(total, 2.00)
        self.assertLess(total, claude_ai.RUN_HARD_CAP)  # With $4 it fits, and the guard has room for its judge gates.

    def test_fable_output_is_inflated_and_capped_by_max_tokens(self):
        opus = claude_ai.projected_cost('plan', OPUS, 'high')
        fable = claude_ai.projected_cost('plan', FABLE, 'high')
        tokens_in, tokens_out = claude_ai.STEP_TOKENS['plan']
        self.assertAlmostEqual(fable, (tokens_in * 8 + tokens_out * 1.5 * 1.15 * 40) / 1e6)
        self.assertGreater(fable, 2 * opus)
        self.assertAlmostEqual(claude_ai.projected_cost('plan', FABLE, 'high', max_tokens=1000),
                               (tokens_in * 8 + 1000 * 40) / 1e6)


if __name__ == '__main__':
    unittest.main()
