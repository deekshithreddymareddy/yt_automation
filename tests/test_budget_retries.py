"""The $2 cap on a judged (fear) long video: retries ask the budget guard first, a refused retry keeps the answer it
has, the fact check that cannot run is said out loud, the Fable package keeps the fact check's room, and no request
can cost more than the room left under the cap (review findings before the Dyatlov Pass run).

Every engine here is a fake or the real ClaudeEngine with nothing sent: no Claude request, no network, no GPU.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import claude_ai
from claude_ai import AIError
import judge
import longform
from longform import ScriptLedger, fact_check, fix_repeats, write_chapter, write_plan

from test_integration_script import (NICHE, REPEATED, TODAY, Engine, chapter_answer, unique, words_in, wow_item,
                                     wow_plan, written)
from test_longform_fear import WPM

CAP_ERROR = AIError('Long video chapter 4: this run has about $1.95 of Claude spent or in progress, and the "chapter" '
                    'step (about $0.08) would cross the $2.00 limit. Raise CLAUDE_RUN_HARD_CAP in the .env file to '
                    'allow more.')
OPUS, FABLE = claude_ai.MODEL, claude_ai.FABLE_MODEL


class GuardedEngine(Engine):
    """The fake engine with a budget guard's answer for retries (judge.Guard.may_retry)."""

    def __init__(self, *answers, room: bool):
        super().__init__(*answers)
        self.room, self.retries = room, []

    def may_retry(self, step):
        self.retries.append(step)
        return self.room


def repeat_chapter():
    """A chapter that repeats an earlier one (the ledger sends it back), its clean rewrite and the ledger."""
    ledger = ScriptLedger()
    earlier = unique(6, start=400)
    ledger.add(1, written([' '.join(earlier[:3]) + f' {REPEATED}', ' '.join(earlier[3:])]))
    says = unique(6, start=420)
    repeat = [' '.join(says[:3]), ' '.join(says[3:]) + f' {REPEATED}']
    clean = [' '.join(says[:3]), ' '.join(says[3:])]
    return ledger, repeat, clean


class RetryTests(unittest.TestCase):
    def test_a_chapter_retry_the_guard_refuses_keeps_the_first_answer_with_its_notes(self):
        ledger, repeat, clean = repeat_chapter()
        engine = GuardedEngine(chapter_answer(repeat), chapter_answer(clean), room=False)
        chapter = write_chapter(engine, wow_plan([]), 3, words_in(clean), NICHE, wpm=WPM, ledger=ledger)
        self.assertEqual(len(engine.asked), 1)  # no second request
        self.assertEqual(engine.retries, ['chapter'])
        self.assertTrue(any('repeats chapter 2' in note for note in chapter['chapter_notes']))

    def test_a_chapter_retry_with_room_is_sent(self):
        ledger, repeat, clean = repeat_chapter()
        engine = GuardedEngine(chapter_answer(repeat), chapter_answer(clean), room=True)
        chapter = write_chapter(engine, wow_plan([]), 3, words_in(clean), NICHE, wpm=WPM, ledger=ledger)
        self.assertEqual(len(engine.asked), 2)
        self.assertNotIn('chapter_notes', chapter)

    def test_a_retry_refused_at_the_hard_cap_keeps_the_first_answer_instead_of_failing_the_run(self):
        ledger, repeat, _ = repeat_chapter()
        engine = Engine(chapter_answer(repeat), CAP_ERROR)
        chapter = write_chapter(engine, wow_plan([]), 3, words_in(repeat), NICHE, wpm=WPM, ledger=ledger)
        self.assertEqual(len(engine.asked), 2)
        self.assertTrue(chapter['segments'])
        self.assertTrue(any('repeats chapter 2' in note for note in chapter['chapter_notes']))

    def test_a_first_request_refused_at_the_cap_still_fails(self):
        with self.assertRaises(AIError):
            write_chapter(Engine(CAP_ERROR), wow_plan([]), 3, 50, NICHE, wpm=WPM)

    def test_an_unusable_first_answer_is_retried_even_without_room(self):
        # Nothing to fall back on: the chapter is mandatory, so the retry is sent (the router still checks the cap).
        says = unique(6, start=460)
        engine = GuardedEngine({'segments': []}, chapter_answer([' '.join(says[:3]), ' '.join(says[3:])]), room=False)
        chapter = write_chapter(engine, wow_plan([]), 3, words_in(says), NICHE, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertTrue(chapter['segments'])

    def test_a_plan_retry_for_its_beats_is_skipped_without_room(self):
        beats = [{'n': 1, 'kind': 'scale', 'chapter': 2, 'setup_fact': '', 'payoff_line': '', 'source': '',
                  'strongest': False}]  # a wow moment with hard problems: normally sent back once
        engine = GuardedEngine(wow_item(beats), wow_item(beats), room=False)
        plan = write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM)
        self.assertEqual(len(engine.asked), 1)
        self.assertEqual(engine.retries, ['plan'])
        self.assertTrue(plan['title'])

    def test_fix_repeats_rewrites_only_with_room(self):
        chapters = [written(unique(4, start=500)), written(unique(3, start=510) + [REPEATED]),
                    written(unique(3, start=520) + [REPEATED])]
        engine = GuardedEngine({}, room=False)
        kept, notes = fix_repeats(engine, wow_plan([]), chapters, [40, 40, 40], NICHE, wpm=WPM)
        self.assertEqual(engine.asked, [])
        self.assertEqual(kept, chapters)
        self.assertTrue(notes)

    def test_without_a_guard_retries_go_ahead(self):
        self.assertTrue(longform.may_retry(Engine({}), 'chapter'))

        class Broken(Engine):
            def may_retry(self, step):
                raise RuntimeError('boom')

        with self.assertLogs('longform', 'WARNING'):
            self.assertTrue(longform.may_retry(Broken({}), 'chapter'))


class FactCheckTests(unittest.TestCase):
    def test_strict_raises_so_the_caller_can_say_the_facts_were_not_checked(self):
        plan, chapters = wow_plan([]), [written(unique(3, start=540))]
        with self.assertRaises(AIError):
            fact_check(Engine(CAP_ERROR), plan, chapters, strict=True)
        self.assertIn('NOT checked', longform.FACTS_UNCHECKED_NOTE)


class RunNoteTests(unittest.TestCase):
    def test_a_fact_check_refused_at_the_cap_is_a_note_and_the_video_is_still_made(self):
        from test_integration_autopilot import FEAR_IDEA, FakeBank, fear_engine, run_long

        def capped(*args, **options):
            self.assertTrue(options.get('strict'))
            raise AIError('Long video fact check: this run has about $1.95 of Claude spent or in progress, and the '
                          '"factcheck" step (about $0.08) would cross the $2.00 limit. Raise CLAUDE_RUN_HARD_CAP.')
        made = run_long(fear_engine(), FakeBank([FEAR_IDEA]), facts=capped)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertFalse(run['facts_checked'])
        self.assertIn(longform.FACTS_UNCHECKED_NOTE.format('the run reached its Claude spending limit'), run['notes'])

    def test_a_clean_fact_check_is_recorded_as_checked(self):
        from test_integration_autopilot import FEAR_IDEA, FakeBank, fear_engine, run_long
        run = run_long(fear_engine(), FakeBank([FEAR_IDEA]), facts=[])['run']
        self.assertTrue(run['facts_checked'])
        self.assertFalse(any('NOT checked' in note for note in run['notes']))


class RouterTests(unittest.TestCase):
    def engine(self, spent=0.0, ahead=None):
        with patch.dict(os.environ, {'CLAUDE_RUN_BUDGET': '1.5', 'CLAUDE_RUN_HARD_CAP': '2.0', 'CLAUDE_ROUTES': ''}):
            engine = claude_ai.ClaudeEngine(kind='long')
        engine.routes, engine.routes_on = dict(claude_ai.ROUTES), True
        engine.budget = claude_ai.Budget(1.5, 2.0)
        engine.budget.spent = spent
        engine.ahead = ahead
        return engine

    def test_near_the_cap_max_tokens_shrinks_so_the_worst_case_fits(self):
        engine = self.engine(spent=1.60)
        route = engine.route_for('judge', effort='medium', max_tokens=6000)
        self.assertEqual(route.model, FABLE)
        self.assertLess(route.max_tokens, claude_ai.ROUTED_MAX_TOKENS)
        self.assertLessEqual(1.60 + claude_ai.worst_cost('judge', FABLE, route.max_tokens), 2.0 + 1e-9)

    def test_far_from_the_cap_max_tokens_is_untouched_and_never_below_the_floor(self):
        self.assertEqual(self.engine().route_for('plan', effort='medium', max_tokens=10000).max_tokens,
                         claude_ai.ROUTED_MAX_TOKENS)
        floor = claude_ai.capped_max_tokens('chapter', OPUS, 'medium', 11000, 0.0)
        self.assertEqual(floor, max(claude_ai.MIN_CAPPED_TOKENS,
                                    int(claude_ai.CAPPED_OUTPUT_SHARE * claude_ai.expected_output('chapter', OPUS,
                                                                                                  'medium'))))

    def test_the_fable_package_keeps_the_fact_checks_room(self):
        # With a guard: Fable past the soft cap only when what is still ahead fits after it.
        rich = self.engine(spent=1.45, ahead=lambda step: 0.10)
        self.assertEqual(rich.route_for('package', effort='medium').model, FABLE)
        poor = self.engine(spent=1.45, ahead=lambda step: 0.45)
        self.assertEqual(poor.route_for('package', effort='medium').model, OPUS)
        # Without a guard (the explainer) the package drops to Opus past the soft cap, as before.
        self.assertEqual(self.engine(spent=1.45).route_for('package', effort='medium').model, OPUS)
        self.assertEqual(self.engine(spent=0.2, ahead=lambda step: 1.75).route_for('package', effort='medium').model,
                         OPUS)  # under the soft cap too


    def test_the_fact_check_runs_at_a_lower_effort_when_medium_no_longer_fits(self):
        for spent, effort in ((0.5, 'medium'), (1.80, 'medium'), (1.87, 'low'), (1.90, 'low')):
            route = self.engine(spent=spent).route_for('factcheck', effort='low', max_tokens=6000)
            self.assertEqual((route.effort, route.model), (effort, OPUS), spent)
            self.assertGreaterEqual(route.max_tokens, claude_ai.expected_output('factcheck', OPUS, route.effort))
        with self.assertRaises(AIError):
            self.engine(spent=1.95).route_for('factcheck', effort='low', max_tokens=6000)

        class Seen(Engine):
            routes_on = True
        engine = Seen({'claims': []})
        fact_check(engine, wow_plan([]), [written(unique(3, start=540))])
        self.assertEqual(engine.asked[0]['options']['effort'] if 'options' in engine.asked[0] else
                         engine.asked[0]['effort'], 'low')


class GuardTests(unittest.TestCase):
    """The chapters are written in parallel, and real answers can run longer than the measured ones."""

    def guard(self, spent, calls=(), minutes=10):
        engine = SimpleNamespace(calls=list(calls), budget=claude_ai.Budget(1.5, 2.0), prefix_cache=False,
                                 routes=dict(claude_ai.ROUTES), model=OPUS)
        engine.budget.spent = spent
        guard = judge.Guard(engine, minutes=minutes, hard=2.0)
        guard.gates_done.update({'pitch_judge', 'opening_judge'})
        return guard

    CALLS = [{'step': 'pitch', 'label': 'Long video pitches'}, {'step': 'plan', 'label': 'Long video plan'},
             *[{'step': 'opening', 'label': 'Long video chapter 1'}] * 2,
             *[{'step': 'chapter', 'label': f'Long video chapter {n}'} for n in range(2, 7)],
             {'step': 'wrapup', 'label': 'Long video chapter 7'}]

    def test_chapters_that_finish_together_do_not_share_the_last_room(self):
        guard = self.guard(0.0, self.CALLS)
        chapter = guard.price('chapter')
        guard.engine.budget.spent = 2.0 - guard.mandatory_left(retry_reserve=False) - judge.SAFETY_USD - 1.5 * chapter
        self.assertEqual([guard.may_retry('chapter') for _ in range(4)], [True, False, False, False])
        # The retry is booked: it is spent now, no longer kept apart, and the next one is asked against what is left.
        guard.engine.calls.append({'step': 'chapter', 'label': 'Long video chapter 3'})
        guard.engine.budget.spent += chapter
        self.assertEqual(guard._open_retries(), 0.0)
        self.assertFalse(guard.may_retry('chapter'))
        guard.engine.budget.spent -= chapter
        self.assertTrue(guard.may_retry('chapter'))
        self.assertAlmostEqual(guard._open_retries(), chapter)
        guard.engine.calls.append({'step': 'chapter', 'label': 'Long video chapter 4 rewrite'})
        self.assertEqual(guard._open_retries(), 0.0)

    def test_an_openings_retry_is_open_until_a_call_beyond_the_candidates(self):
        guard = self.guard(0.0, self.CALLS[:3])  # one candidate is back and retries while the other is still written
        self.assertTrue(guard.may_retry('opening'))
        guard.engine.calls.append(self.CALLS[3])
        self.assertGreater(guard._open_retries(), 0.0)
        guard.engine.calls.append(self.CALLS[3])
        self.assertEqual(guard._open_retries(), 0.0)

    def test_longer_answers_make_everything_ahead_dearer(self):
        usual = {'step': 'plan', 'label': 'Long video plan', 'model': OPUS, 'effort': 'medium',
                 'output_tokens': claude_ai.STEP_TOKENS['plan'][1]}
        self.assertEqual(self.guard(0.3, [usual]).drift(), 1.0)
        self.assertEqual(self.guard(0.3, [{**usual, 'output_tokens': 900}]).drift(), 1.0)  # never below the measured size
        long = self.guard(0.3, [{**usual, 'output_tokens': int(usual['output_tokens'] * 1.4)}])
        self.assertGreater(long.drift(), 1.25)
        self.assertGreater(long.mandatory_left(), self.guard(0.3, [usual]).mandatory_left() * 1.2)
        self.assertEqual(self.guard(0.3, [{**usual, 'output_tokens': 10 ** 6}]).drift(), judge.DRIFT_LIMIT)

    def test_the_title_candidates_are_given_up_before_the_fact_check(self):
        guard = self.guard(0.0, self.CALLS)
        both = guard.price('package', OPUS, 'medium') + guard.price('factcheck')

        class Judged(Engine):
            may_retry = guard.may_retry
        for spent, asked in ((2.0 - both - 0.001, 1), (2.0 - both + 0.001, 0)):
            guard.engine.budget.spent = spent
            engine = Judged({'candidates': []})
            self.assertEqual(longform.write_package(engine, wow_plan([]), [written(unique(3, start=540))]), [])
            self.assertEqual(len(engine.asked), asked)


class WholeVideoTests(unittest.TestCase):
    """A 10-minute fear video walked through the real router and guard with every call at its projected price
    (uncached: the guard is told the engine does not cache), with the guard deciding the plan's effort and gate 2
    before the openings (Guard.opening_count), as autopilot does since the first real run."""

    def walk(self, plans=1, opening_retries=0, chapter_retries=0, repeat_rewrites=0):
        with patch.dict(os.environ, {'CLAUDE_RUN_BUDGET': '1.5', 'CLAUDE_RUN_HARD_CAP': '2.0', 'CLAUDE_ROUTES': ''}):
            engine = claude_ai.ClaudeEngine(kind='long')
        engine.routes, engine.routes_on = dict(claude_ai.ROUTES), True
        engine.prefix_cache = False  # every call below is booked at its uncached projection
        guard = judge.Guard(engine, minutes=10, hard=2.0)
        engine.ahead, engine.may_retry, engine.upgrade = guard.ahead, guard.may_retry, guard.upgrade

        def call(step, label, max_tokens=11000, model=None, retry=False):
            if retry and not longform.may_retry(engine, step):
                return
            route = engine.route_for(step, effort='medium', max_tokens=max_tokens, model=model, label=label)
            engine.calls.append({'step': step, 'label': label, 'model': route.model, 'cost_usd': route.projected_usd,
                                 'cache_read_input_tokens': 1})
            engine.budget.spent += route.projected_usd

        def judge_call(gate=None):
            engine.route_for('judge', effort='medium', max_tokens=6000, label='Script judge')  # raises at the cap
            cost = guard.judge_cost()  # what a cached judge call books (the router only holds its projection)
            engine.calls.append({'step': 'judge', 'label': 'Script judge', 'model': FABLE, 'cost_usd': cost,
                                 'cache_read_input_tokens': 1})
            engine.budget.spent += cost
            if gate:
                guard.gates_done.add(gate)

        call('pitch', 'Long video pitches', 14000)
        judge_call('pitch_judge')
        for number in range(plans):
            call('plan', 'Long video plan', 10000, retry=number > 0)
        count = guard.opening_count()
        writer = guard.opening_writer()
        for number in range(count + (opening_retries if count > 1 else 0)):
            call('opening', 'Long video chapter 1', model=writer, retry=number >= count)
        if count > 1:
            judge_call('opening_judge')
        for number in range(5):
            call('chapter', f'Long video chapter {number + 2}')
        for number in range(chapter_retries):
            call('chapter', f'Long video chapter {number + 2}', retry=True)
        call('wrapup', 'Long video chapter 7')
        for number in range(repeat_rewrites):
            call('chapter', f'Long video chapter {number + 2} rewrite', retry=True)
        call('package', 'Long video package', 4000)
        if guard.allow('review'):
            judge_call('review')
        call('factcheck', 'Long video fact check', 6000)
        return engine, guard

    def test_retries_never_stop_the_run_and_the_fact_check_always_runs(self):
        for plans, opening_retries, chapter_retries, rewrites in ((1, 0, 0, 0), (2, 1, 2, 1), (3, 2, 3, 2)):
            with self.subTest(plans=plans, opening_retries=opening_retries, chapter_retries=chapter_retries):
                engine, guard = self.walk(plans, opening_retries, chapter_retries, rewrites)  # no AIError
                self.assertIn('Long video fact check', [call['label'] for call in engine.calls])
                self.assertLessEqual(engine.budget.spent, 2.0)


if __name__ == '__main__':
    unittest.main()
