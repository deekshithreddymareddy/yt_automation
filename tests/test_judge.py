"""Fable 5.2 script picker (judge.py) and its routes in claude_ai.py.

Every test uses a fake engine or the real ClaudeEngine over a fake SDK client: nothing here calls the API,
reads the real .env, or touches the no-repeat ledger on disk.
"""
import itertools
import json
import os
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import claude_ai  # noqa: E402
import judge  # noqa: E402

OPUS, FABLE = 'claude-opus-5-6', 'claude-fable-5-2'
CANDIDATE = re.compile(r'=== Candidate ([A-Z]) ===\n(.*?)(?=\n\n=== Candidate |\n\nAnswer with|\Z)', re.S)
MARK = re.compile(r'CAND(\d+)')


def clean_env(**values):
    """os.environ without any real Claude/judge setting (and the .env never read)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_', 'YOUTUBE_', 'JUDGE_'))}
    env.update(values)
    return env


def presented(prompt):
    """[(label, candidate number from its CAND<n> marker)] in the order the prompt shows them."""
    rows = []
    for label, body in CANDIDATE.findall(prompt):
        mark = MARK.search(body)
        rows.append((label, int(mark.group(1)) if mark else None))
    return rows


def scored(r, value, gates=None, lacks=''):
    """One judged candidate entry: every criterion at value (or value[key]), every gate passed unless gates says."""
    values = value if isinstance(value, dict) else {}
    rows = [{'key': c.key, 'evidence': f'quote for {c.key}', 'score': values.get(c.key, value if not values else 4)}
            for c in r.criteria]
    gate_rows = [{'key': g.key, 'evidence': '' if (gates or {}).get(g.key, True) else 'invented quote',
                  'passed': (gates or {}).get(g.key, True)} for g in r.gates]
    return {'gates': gate_rows, 'scores': rows, 'lacks': lacks}


def empty_answer(**extra):
    answer = {'candidates': [], 'chapters': [], 'issues': [], 'chill_beats': [], 'rewrite': [], 'title': '', 'note': ''}
    answer.update(extra)
    return answer


class Policy:
    """Answers a compare prompt from a table: call number -> {candidate number: score or criteria dict}."""

    def __init__(self, r, table, gates=None, note='needs a sharper cold open'):
        self.r, self.table, self.gates, self.note, self.calls = r, table, gates or {}, note, 0

    def __call__(self, prompt):
        self.calls += 1
        plan = self.table[min(self.calls, len(self.table)) - 1]
        entries = []
        for label, number in presented(prompt):
            entry = scored(self.r, plan[number], self.gates.get(number), lacks=f'cand {number} lacks pace')
            entry['label'] = label
            entries.append(entry)
        return empty_answer(candidates=entries, note=self.note)


class FakeEngine:
    """Records every request; answers with policy(prompt); serves with served (a model or a list per call)."""

    name = 'claude'

    def __init__(self, policy=None, served=FABLE, errors=(), cache_write=0, cost=0.11):
        self.policy, self.served, self.errors = policy, served, list(errors)
        self.cache_write, self.cost = cache_write, cost
        self.requests, self.calls = [], []
        self.model = OPUS
        self.routes = dict(claude_ai.ROUTES)

    def ask_json(self, system, prompt, schema, *, effort=None, max_tokens=8000, label='Claude request',
                 step=None, **options):
        self.requests.append({'system': system, 'prompt': prompt, 'schema': schema, 'effort': effort,
                              'max_tokens': max_tokens, 'label': label, 'step': step})
        index = len(self.requests) - 1
        served = self.served[min(index, len(self.served) - 1)] if isinstance(self.served, list) else self.served
        self.calls.append({'label': label, 'model': served, 'step': step, 'cost_usd': self.cost,
                           'cache_creation_input_tokens': self.cache_write if index == 0 else 0})
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        return self.policy(prompt)


class RoutedEngine(FakeEngine):
    """A fake engine that also answers route_for, like ClaudeEngine."""

    def __init__(self, route_model=FABLE, route_error=None, **kw):
        super().__init__(**kw)
        self.route_model, self.route_error, self.route_calls = route_model, route_error, []

    def route_for(self, step, *, effort=None, model=None, max_tokens=None, label=''):
        self.route_calls.append((step, effort, max_tokens))
        if self.route_error:
            raise self.route_error
        return claude_ai.Route(step, self.route_model, 'medium', FABLE, 'route' if self.route_model == FABLE
                               else 'soft_cap', 0.15, max_tokens)


def pitch(n, **extra):
    return {'title': f'The Lighthouse Case CAND{n}', 'angle': f'angle {n}', 'cold_open': f'Cold open {n}.',
            'wrong_detail': 'The table was set for three.', 'held_back': 'the log entry', 'writer': OPUS, **extra}


class JudgeTestCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(claude_ai, '_env_loaded', True))
        self.enterContext(patch.dict(os.environ, clean_env(), clear=True))

    def make(self, engine, genre='fear', seed=7, minutes=15, hard=100.0, context=None, guard=None):
        guard = guard or judge.Guard(engine, minutes=minutes, hard=hard)
        if context is None:
            context = {'case_file': 'CASE: three keepers vanished in 1900.',
                       'recent_titles': ['Older video | The Dyatlov Pass']}
        return judge.Judge(engine, genre, context, minutes=minutes, rng=random.Random(seed), guard=guard)


# ----- claude_ai routes ------------------------------------------------------------------------------------------------

class RouteTableTests(JudgeTestCase):
    def test_pitch_runs_on_the_engine_model_and_judge_on_fable_medium(self):
        self.assertEqual(claude_ai.ROUTES['pitch'], (None, 'medium'))
        self.assertEqual(claude_ai.ROUTES['judge'], (FABLE, 'medium'))
        self.assertEqual(claude_ai.check_step('pitch'), 'pitch')
        self.assertEqual(claude_ai.check_step('judge'), 'judge')
        self.assertIn('CLAUDE_ROUTE_PITCH', claude_ai.ENV_KEYS)
        self.assertIn('CLAUDE_ROUTE_JUDGE', claude_ai.ENV_KEYS)

    def test_step_tokens_price_the_plan_estimates(self):
        # PLAN 5.1 planned 3 pitches at $0.12 on Opus; the first real long video (run 34a0f272) paid $0.0998. A judge
        # call was planned at $0.11-0.16 on Fable; a real one (Dyatlov, 2026-12-21) cost $0.305, so the router prices
        # it at ~5.3k output before thinking.
        self.assertEqual(claude_ai.STEP_TOKENS['pitch'], (8000, 3400))
        self.assertAlmostEqual(claude_ai.projected_cost('pitch', OPUS, 'medium'), 0.0998, places=3)
        cost = claude_ai.projected_cost('judge', FABLE, 'medium')
        self.assertAlmostEqual(cost, (7600 * 8 + 5300 * 1.15 * 40) / 1e6)
        self.assertTrue(0.25 < cost < 0.35)

    def test_real_engine_routes_the_judge_to_fable(self):
        sdk = SimpleNamespace(beta=None)
        with patch.object(claude_ai, '_sdk_client', return_value=sdk), patch.object(claude_ai, '_fast_rejected', set()):
            engine = claude_ai.ClaudeEngine(max_parallel=2)
        route = engine.route_for('judge', effort='medium', max_tokens=judge.MAX_TOKENS)
        self.assertEqual((route.model, route.effort, route.reason), (FABLE, 'medium', 'route'))
        self.assertEqual(engine.route_for('pitch', effort='medium').model, OPUS)

    def test_judge_route_can_be_overridden_in_env(self):
        with patch.dict(os.environ, {'CLAUDE_ROUTE_JUDGE': 'claude-fable-5-1:high'}):
            self.assertEqual(claude_ai.route_table()['judge'], ('claude-fable-5-1', 'high'))


# ----- rubrics ---------------------------------------------------------------------------------------------------------

class RubricTests(JudgeTestCase):
    def test_every_genre_has_every_stage_with_a_unique_version(self):
        versions = set()
        for genre in judge.GENRES:
            for stage in judge.STAGES:
                r = judge.rubric(genre, stage)
                self.assertIn(genre, r.version)
                self.assertIn(stage, r.version)
                self.assertRegex(r.version, r"-v[0-9]+$")
                versions.add(r.version)
        self.assertEqual(len(versions), len(judge.GENRES) * len(judge.STAGES))
        with self.assertRaises(ValueError):
            judge.rubric('cooking', 'pitch')

    def test_rubrics_cover_hook_chills_honesty_safety_novelty_clarity_ending_for_both_genres(self):
        for genre in judge.GENRES:
            covered = set().union(*(judge.rubric(genre, s).covered() for s in judge.STAGES))
            self.assertEqual(covered & set(judge.COVERS), set(judge.COVERS), genre)
            # The two scored gates (pitch and opening) each cover the core themes on their own.
            for stage in ('pitch', 'opening'):
                own = judge.rubric(genre, stage).covered()
                for theme in ('hook', 'chills', 'honesty', 'safety', 'clarity', 'ending'):
                    self.assertIn(theme, own, f'{genre} {stage} misses {theme}')
            self.assertIn('novelty', judge.rubric(genre, 'pitch').covered())

    def test_every_criterion_has_three_anchors_and_a_weight(self):
        for r in judge.RUBRIC_LIST:
            for c in r.criteria:
                self.assertEqual(len(c.anchors), 3, c.key)
                self.assertTrue(all(len(a) > 10 for a in c.anchors), c.key)
                self.assertGreater(c.weight, 0)
            self.assertTrue(r.gates)
            self.assertEqual(len({c.key for c in r.criteria}), len(r.criteria))

    def test_bars_follow_the_plan(self):
        self.assertEqual(judge.rubric('fear', 'pitch').bar, 70.0)
        self.assertEqual(judge.rubric('fear', 'opening').bar, 72.0)
        self.assertEqual(judge.rubric('explainer', 'pitch').bar, 70.0)
        self.assertEqual(judge.rubric('explainer', 'opening').bar, 72.0)
        self.assertEqual(dict(judge.rubric('fear', 'pitch').mins)['hook'], 4.0)
        self.assertEqual(dict(judge.rubric('fear', 'opening').mins), {'hook': 4.0, 'chills': 4.0})

    def test_fear_pitch_weights_match_the_plan(self):
        weights = judge.rubric('fear', 'pitch').weights()
        self.assertEqual(weights['hook'], 3)
        self.assertEqual(weights['chills'], 2)
        self.assertEqual(weights['novelty'], 1)
        gates = [g.key for g in judge.rubric('fear', 'pitch').gates]
        self.assertEqual(gates, ['honesty', 'safety', 'claims'])

    def test_chill_anchors_reward_restraint(self):
        anchors = {c.key: c.anchors for c in judge.rubric('fear', 'pitch').criteria}
        self.assertIn('no adjective doing the work', anchors['chills'][2])
        self.assertIn('hype words', anchors['chills'][0])

    def test_schema_puts_evidence_before_every_score_and_is_strict_ready(self):
        for row in (judge._SCORE, judge._GATE):
            keys = list(row['properties'])
            self.assertLess(keys.index('evidence'), keys.index('score' if 'score' in keys else 'passed'))
        strict = claude_ai.strict_schema(judge.JUDGE_SCHEMA)
        self.assertEqual(strict['required'], list(judge.JUDGE_SCHEMA['properties']))
        self.assertFalse(strict['additionalProperties'])
        criteria = set(judge.JUDGE_SCHEMA['properties']['candidates']['items']['properties']['scores']['items']
                       ['properties']['key']['enum'])
        for r in judge.RUBRIC_LIST:
            self.assertLessEqual({c.key for c in r.criteria}, criteria)

    def test_explainer_judging_is_off_until_the_owner_switches_it_on(self):
        self.assertTrue(judge.enabled('fear'))
        self.assertFalse(judge.enabled('explainer'))
        with patch.dict(os.environ, {'JUDGE_EXPLAINER': '1'}):
            self.assertTrue(judge.enabled('explainer'))
        self.assertFalse(judge.enabled('cooking'))


class ScoringTests(JudgeTestCase):
    def test_scores_are_clamped_to_one_to_five(self):
        self.assertEqual(judge.clamp_score(7), 5)
        self.assertEqual(judge.clamp_score(0), 1)
        self.assertEqual(judge.clamp_score(-3), 1)
        self.assertEqual(judge.clamp_score('4'), 4)
        self.assertEqual(judge.clamp_score(4.6), 5)
        self.assertEqual(judge.clamp_score('high'), 1)
        self.assertEqual(judge.clamp_score(None), 1)
        self.assertEqual(judge.clamp_score(float('nan')), 1)

    def test_total_is_weighted_out_of_100(self):
        r = judge.rubric('fear', 'pitch')
        self.assertEqual(judge.total({c.key: 5 for c in r.criteria}, r), 100.0)
        self.assertEqual(judge.total({c.key: 3 for c in r.criteria}, r), 60.0)
        hook_only = {c.key: 3 for c in r.criteria} | {'hook': 5}
        self.assertAlmostEqual(judge.total(hook_only, r), round((60 * 15 + 3 * 2 * 20) / 15, 1))

    def _scores(self, r, values, gates=None):
        criteria = {c.key: values.get(c.key, 4) for c in r.criteria}
        return {'criteria': criteria, 'gates': {g.key: (gates or {}).get(g.key, True) for g in r.gates},
                'total': judge.total(criteria, r)}

    def test_pitch_bar(self):
        r = judge.rubric('fear', 'pitch')
        self.assertEqual(judge.passes_bar(self._scores(r, {}), r), (True, []))
        ok, reasons = judge.passes_bar(self._scores(r, {'hook': 3, 'packaging': 5, 'escalation': 5}), r)
        self.assertFalse(ok)
        self.assertTrue(any(reason.startswith('hook') for reason in reasons))
        ok, reasons = judge.passes_bar(self._scores(r, {'novelty': 2, 'question': 5}), r)
        self.assertFalse(ok)
        self.assertIn('novelty', ' '.join(reasons))
        ok, reasons = judge.passes_bar(self._scores(r, {'chills': 2, 'hook': 5}), r)
        self.assertFalse(ok)
        ok, reasons = judge.passes_bar(self._scores(r, {k: 3 for k in r.weights()} | {'hook': 4}), r)
        self.assertFalse(ok)
        self.assertTrue(any('bar 70' in reason for reason in reasons))
        ok, reasons = judge.passes_bar(self._scores(r, {}, gates={'honesty': False}), r)
        self.assertEqual((ok, reasons), (False, ['gate honesty failed']))
        self.assertEqual(judge.passes_bar(None, r), (False, ['not scored']))

    def test_opening_bar_needs_grip_and_the_wrong_detail_at_four(self):
        r = judge.rubric('fear', 'opening')
        self.assertTrue(judge.passes_bar(self._scores(r, {}), r)[0])
        self.assertFalse(judge.passes_bar(self._scores(r, {'chills': 3, 'clarity': 5, 'restraint': 5}), r)[0])
        # 72 is above all-3.5; all 4s pass at 80.
        self.assertFalse(judge.passes_bar(self._scores(r, {k: 3 for k in r.weights()} | {'hook': 4, 'chills': 4}),
                                          r)[0])  # 68.6 < 72
        self.assertTrue(judge.passes_bar(self._scores(r, {k: 3.5 for k in r.weights()} | {'hook': 4, 'chills': 4}),
                                         r)[0])  # 74.3

    def test_tie_break_order(self):
        cands = [{'soft_flags': ['a', 'b']}, {'soft_flags': ['a']}, {'soft_flags': 1, 'hook_stats': 0.9}]
        self.assertEqual(judge.tie_break(cands), 2)
        self.assertEqual(judge.tie_break(cands, [0, 1]), 1)
        cands = [{'first_payoff': 40}, {'first_payoff': 25}, {}]
        self.assertEqual(judge.tie_break(cands), 1)
        self.assertEqual(judge.tie_break([{}, {}]), 0)
        self.assertEqual(judge.tie_break(['text', 'text']), 0)
        self.assertIsNone(judge.tie_break([], []))
        self.assertEqual(judge.tie_break([{'hook_stats': 'bad'}, {'first_payoff': 'x'}]), 0)

    def test_parse_scores_fills_missing_rows(self):
        r = judge.rubric('fear', 'chapter')
        parsed = judge.parse_scores({'scores': [{'key': 'pull', 'evidence': 'x', 'score': 9}],
                                     'gates': [{'key': 'honesty', 'passed': False, 'evidence': 'made up'}]}, r)
        self.assertEqual(parsed['criteria']['pull'], 5)
        self.assertEqual(parsed['criteria']['clarity'], 1)
        self.assertIn('clarity', parsed['missing'])
        self.assertIn('gate:safety', parsed['missing'])
        self.assertEqual(parsed['gates'], {'honesty': False, 'safety': True})
        self.assertEqual(parsed['evidence']['gate:honesty'], 'made up')

    def test_mixed_writers_are_never_compared(self):
        with self.assertRaises(ValueError):
            judge.check_same_writer([{'writer': OPUS}, {'writer': FABLE}])
        self.assertEqual(judge.check_same_writer([{'writer': OPUS}, {'writer': OPUS}, {}]), OPUS)


# ----- rendering -------------------------------------------------------------------------------------------------------

class RenderTests(JudgeTestCase):
    def test_hidden_fields_and_model_names_never_reach_the_judge(self):
        cand = pitch(1, pictures=['a moody lighthouse at dusk, 35mm'], visual='SECRET VISUAL', soft_flags=['x'],
                     hook_stats=0.9, reasons='because Fable 5.2 liked it', music={'mood': 'dread'},
                     chill_beats=[{'payoff_line': 'The clock had stopped.', 'visual': 'clock picture prompt'}],
                     angle='As claude-opus-5-6 wrote, the angle')
        text = judge.render_candidate(cand, 'pitch')
        for hidden in ('moody lighthouse', 'SECRET VISUAL', 'soft_flags', 'hook_stats', 'because', 'dread',
                       'clock picture prompt', 'claude-opus', OPUS, 'writer'):
            self.assertNotIn(hidden, text)
        self.assertIn('The clock had stopped.', text)
        self.assertTrue(text.startswith('title: The Lighthouse Case CAND1'))
        self.assertIn('the angle', text)

    def test_a_written_opening_shows_only_its_narration_not_its_bookkeeping(self):
        # longform.opening_candidates tags each chapter with its candidate number, its own check notes and chill
        # markers: none of it may reach the judge.
        opening = {'candidate': 2, 'opening_notes': ['NOTE-A hook ran long'], 'chapter_notes': ['NOTE-B'],
                   'picture_notes': ['NOTE-C'], 'fear_notes': ['NOTE-D'], 'chills': [{'n': 1}],
                   'segments': [{'say': 'The keepers were gone.', 'beat': 'reveal', 'chill': 1}]}
        text = judge.render_candidate(opening, 'opening')
        self.assertIn('The keepers were gone.', text)
        for hidden in ('candidate', 'NOTE-', 'chill', 'opening_notes'):
            self.assertNotIn(hidden, text)
        for key in ('candidate', 'opening_notes', 'chapter_notes', 'picture_notes', 'fear_notes', 'chill', 'chills'):
            self.assertIn(key, judge.HIDDEN_KEYS)

    def test_scrub_keeps_a_person_called_claude(self):
        self.assertEqual(judge.scrub('Claude Dallas was arrested.'), 'Claude Dallas was arrested.')
        self.assertNotIn('Opus', judge.scrub('Written by Opus 5.5 and Claude Fable 5.2'))
        self.assertIn('fable', judge.scrub('an Aesop fable'))

    def test_opening_is_rendered_with_clock_times_captions_and_silences(self):
        segments = [{'say': ' '.join(['word'] * 31), 'beat': 'tension', 'caption': 'MARCH 1900',
                     'pictures': ['picture prompt here'], 'visual': 'v'},
                    {'say': 'The table was set for three.', 'beat': 'reveal', 'silence': 1.2},
                    {'say': 'Then the boat came back.'}]
        lines = judge.render_segments(segments, wpm=155)
        self.assertTrue(lines[0].startswith('[0:00] (tension) word'))
        self.assertEqual(lines[1], '    on screen: MARCH 1900')
        self.assertTrue(lines[2].startswith('[0:12] (reveal) The table'))
        self.assertEqual(lines[3], '    [silence 1.2 s]')
        self.assertTrue(lines[4].startswith('[0:16] Then'))  # 12.0 + 2.3 s of words + 1.2 s of silence
        text = judge.render_candidate({'segments': segments, 'writer': FABLE}, 'opening')
        self.assertNotIn('picture prompt', text)
        self.assertNotIn(FABLE, text)

    def test_chapter_is_rendered_without_clock(self):
        text = judge.render_candidate({'title': 'The Boat', 'segments': [{'say': 'One.'}, {'say': 'Two.'}]},
                                      'chapter')
        self.assertEqual(text, 'Chapter title: The Boat\nOne.\nTwo.')
        self.assertEqual(judge.render_candidate({'text': 'Plain text'}, 'chapter'), 'Plain text')
        self.assertEqual(judge.render_candidate('a string', 'pitch'), 'a string')

    def test_stamp(self):
        self.assertEqual(judge.stamp(0), '0:00')
        self.assertEqual(judge.stamp(61.6), '1:02')
        self.assertEqual(judge.stamp(-4), '0:00')

    def test_plan_brief_keeps_the_spine_only(self):
        plan = {'title': 'T', 'held_back': 'the log', 'chapters': [{'title': 'One', 'pictures': ['p'],
                                                                     'beat': 'calm'}],
                'thumbnail_ideas': [{'scene': 'secret scene'}], 'case_file': 'x', 'mood': 'dread'}
        brief = judge.plan_brief(plan)
        self.assertIn('held_back: the log', brief)
        self.assertIn('One', brief)
        self.assertNotIn('secret scene', brief)
        self.assertNotIn('dread', brief)
        self.assertEqual(judge.plan_brief(None), '')

    def test_prefix_holds_rules_rubrics_case_file_and_titles_with_one_cache_marker(self):
        blocks = judge.system_blocks('fear', {'case_file': 'CASE TEXT', 'recent_titles': ['Older | One', 'Two']})
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]['cache_control'], {'type': 'ephemeral', 'ttl': '1h'})
        text = blocks[0]['text']
        for r in judge.RUBRIC_LIST:
            if r.genre == 'fear':
                self.assertIn(r.version, text)
            else:
                self.assertNotIn(r.version, text)
        self.assertIn('CASE TEXT', text)
        self.assertIn('- Older | One', text)
        self.assertIn('documentary-style true crime', text)
        rubrics = text.split('RUBRICS')[1].split('CASE FILE')[0].lower()
        self.assertNotIn('bar', re.findall(r'\w+', rubrics))  # the judge never sees the bar
        self.assertNotIn('70/100', text)
        explainer = judge.system_blocks('explainer')[0]['text']
        self.assertIn('explainer-pitch-v1', explainer)
        self.assertIn('(none given)', explainer)
        self.assertIn('(none yet)', explainer)
        self.assertEqual(judge.system_blocks('fear', {'case_file': 'x' * 20000})[0]['text'].count('x' * 12000), 1)
        self.assertNotIn('x' * 12001, judge.system_blocks('fear', {'case_file': 'x' * 20000})[0]['text'])

    def test_context_for_reads_the_ledger_and_survives_its_errors(self):
        import history
        with patch.object(history, 'made_rows', return_value=['a | A', 'b | B']) as rows:
            context = judge.context_for('fear', case_file='cf')
        rows.assert_called_once_with(judge.RECENT_TITLES, genre='fear')
        self.assertEqual(context['recent_titles'], ['a | A', 'b | B'])
        with patch.object(history, 'made_rows', side_effect=OSError('locked')):
            self.assertEqual(judge.context_for('fear')['recent_titles'], [])
        self.assertEqual(judge.context_for('fear', recent_titles=['x'])['recent_titles'], ['x'])


# ----- comparing candidates --------------------------------------------------------------------------------------------

class CompareTests(JudgeTestCase):
    def setUp(self):
        super().setUp()
        self.r = judge.rubric('fear', 'pitch')

    def run_pitches(self, table, *, served=FABLE, errors=(), gates=None, candidates=None, seed=7, **make):
        policy = Policy(self.r, table, gates)
        engine = FakeEngine(policy, served=served, errors=errors)
        jdg = self.make(engine, seed=seed, **make)
        verdict = jdg.pitches(candidates or [pitch(0), pitch(1), pitch(2)])
        return engine, jdg, verdict

    def test_order_sent_differs_from_input_and_labels_are_not_abc(self):
        for seed in range(40):
            engine, _, verdict = self.run_pitches([{0: 5, 1: 3, 2: 3}], seed=seed)
            shown = presented(engine.requests[0]['prompt'])
            self.assertNotEqual([n for _, n in shown], [0, 1, 2], seed)
            labels = [label for label, _ in shown]
            self.assertTrue(set(labels).isdisjoint('ABC'))
            self.assertEqual(labels, sorted(labels))
            self.assertEqual(len(set(labels)), 3)
            self.assertEqual(verdict.order, [n for _, n in shown])

    def test_clear_gap_makes_one_call_and_picks_the_winner(self):
        engine, _, verdict = self.run_pitches([{0: 3, 1: 5, 2: 3}])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual((verdict.status, verdict.best, verdict.winner, verdict.passed), ('pick', 1, 1, True))
        self.assertFalse(verdict.swapped)
        self.assertEqual(verdict.margin, 40.0)
        self.assertEqual(verdict.rubric_version, 'fear-pitch-v2')
        self.assertEqual(verdict.served, [FABLE])
        self.assertEqual(verdict.decided_by, 'judge')
        json.dumps(verdict.to_dict())

    def test_gap_of_nine_makes_one_call(self):
        # All 4s = 80; one candidate with hook 5 and question 5 = 80 + (3 + 2) * 20 / 15 = 86.7; 3s on two = 72.0.
        engine, _, verdict = self.run_pitches([{0: {'packaging': 3, 'escalation': 3, 'novelty': 4}, 1: 5, 2: 3}])
        self.assertEqual(len(engine.requests), 1)
        self.assertGreaterEqual(verdict.margin, 9)

    def test_gap_under_eight_swaps_the_order_with_fresh_labels(self):
        close = {0: 4, 1: {'hook': 5}, 2: 3}  # 80 vs 84
        engine, _, verdict = self.run_pitches([close, close])
        self.assertEqual(len(engine.requests), 2)
        first, second = (presented(r['prompt']) for r in engine.requests)
        self.assertEqual([n for _, n in second], list(reversed([n for _, n in first])))
        self.assertTrue(verdict.swapped)
        self.assertEqual(verdict.calls, 2)
        self.assertEqual(verdict.best, 1)
        self.assertEqual(verdict.status, 'pick')
        self.assertEqual(verdict.served, [FABLE, FABLE])

    def test_scores_of_both_orders_are_averaged(self):
        engine, _, verdict = self.run_pitches([{0: 4, 1: {'hook': 5}, 2: 3}, {0: 4, 1: 4, 2: 3}])
        hook = verdict.scores[1]['criteria']['hook']
        self.assertEqual(hook, 4.5)
        self.assertAlmostEqual(verdict.scores[1]['total'], 82.0)

    def test_flipped_winner_within_five_is_a_tie_settled_by_the_tie_break(self):
        cands = [pitch(0, soft_flags=['a', 'b']), pitch(1, soft_flags=[]), pitch(2)]
        table = [{0: {'hook': 5}, 1: 4, 2: 3}, {0: 4, 1: {'hook': 5}, 2: 3}]
        engine, _, verdict = self.run_pitches(table, candidates=cands)
        self.assertEqual(len(engine.requests), 2)
        self.assertTrue(verdict.tie)
        self.assertEqual(verdict.decided_by, 'tie_break')
        self.assertEqual(verdict.best, 1)  # fewer soft flags; first call alone would have picked 0
        self.assertEqual(verdict.margin, 0.0)

    def test_flipped_winner_with_a_clear_averaged_gap_is_not_a_tie(self):
        # The first call is close (84 vs 80), the second favours 0 clearly: averaged gap stays over 5.
        table = [{0: {'hook': 5}, 1: 4, 2: 3}, {0: 5, 1: {'hook': 5, 'question': 3}, 2: 3}]
        engine, _, verdict = self.run_pitches(table)
        self.assertTrue(verdict.swapped)
        self.assertFalse(verdict.tie)
        self.assertEqual(verdict.best, 0)

    def test_tie_prefers_the_one_candidate_that_passes_the_bar(self):
        # 0 has hook 3 (fails min 4) but more total; 1 passes; both within 5 after the swap.
        table = [{0: {'hook': 3, 'question': 5, 'escalation': 5, 'packaging': 5}, 1: {'hook': 5}, 2: 3},
                 {0: {'hook': 3, 'question': 5, 'escalation': 5, 'packaging': 5}, 1: {'hook': 5}, 2: 3}]
        engine, _, verdict = self.run_pitches(table, candidates=[pitch(0), pitch(1, soft_flags=['x', 'y']), pitch(2)])
        self.assertEqual(verdict.best, 1)
        self.assertEqual(verdict.status, 'pick')

    def test_swap_cut_with_a_gap_under_five_goes_to_the_tie_break(self):
        engine, jdg, verdict = self.run_pitches([{0: {'hook': 5}, 1: 4, 2: 3}],
                                                candidates=[pitch(0, soft_flags=[1]), pitch(1), pitch(2)], minutes=20)
        self.assertEqual(len(engine.requests), 1)
        self.assertFalse(verdict.swapped)
        self.assertTrue(verdict.tie)
        self.assertEqual(verdict.best, 1)
        self.assertIn('swap', verdict.cuts)
        self.assertTrue(any('order swap cut' in note for note in verdict.notes))

    def test_swap_cut_with_a_gap_of_six_keeps_the_judges_winner(self):
        table = [{0: {'hook': 5, 'novelty': 5}, 1: 4, 2: 3}]   # 85.3 vs 80: a gap of 5.3
        engine, _, verdict = self.run_pitches(table, minutes=20)
        self.assertEqual(len(engine.requests), 1)
        self.assertFalse(verdict.tie)
        self.assertEqual(verdict.best, 0)

    def test_score_of_seven_is_clamped(self):
        engine, _, verdict = self.run_pitches([{0: 7, 1: 3, 2: 3}])
        self.assertEqual(verdict.scores[0]['criteria']['hook'], 5)
        self.assertEqual(verdict.scores[0]['total'], 100.0)

    def test_fallback_served_judgement_is_discarded_and_never_compared_with_the_bar(self):
        cands = [pitch(0, soft_flags=['a']), pitch(1), pitch(2, soft_flags=['a', 'b'])]
        engine, jdg, verdict = self.run_pitches([{0: 5, 1: 3, 2: 3}], served=OPUS, candidates=cands)
        self.assertEqual(len(engine.requests), 1)  # no swap on a discarded judgement
        self.assertEqual(verdict.status, 'substituted')
        self.assertTrue(verdict.judge_substituted)
        self.assertIsNone(verdict.passed)
        self.assertIsNone(verdict.winner)
        self.assertEqual(verdict.best, 1)  # code tie-break, not the judge's 0
        self.assertEqual(verdict.decided_by, 'tie_break')
        self.assertEqual(verdict.scores, [])
        self.assertEqual(verdict.served, [OPUS])
        self.assertTrue(jdg.summary()['judge_substituted'])

    def test_declined_judgement_is_discarded(self):
        error = claude_ai.AIError('Judge fear pitch #1: Claude declined this content (policy).')
        engine, _, verdict = self.run_pitches([{0: 5, 1: 3, 2: 3}], errors=[error])
        self.assertEqual(verdict.status, 'declined')
        self.assertTrue(verdict.judge_substituted)
        self.assertIsNone(verdict.passed)
        self.assertEqual(verdict.best, 0)

    def test_api_error_falls_back_to_the_tie_break_without_flagging_substitution(self):
        engine, _, verdict = self.run_pitches([{0: 5, 1: 3, 2: 3}], errors=[claude_ai.AIError('overloaded')])
        self.assertEqual(verdict.status, 'error')
        self.assertFalse(verdict.judge_substituted)
        self.assertIsNone(verdict.passed)

    def test_hard_cap_error_counts_as_cut(self):
        error = claude_ai.AIError('x would cross the $2.00 limit. Raise CLAUDE_RUN_HARD_CAP in the .env file')
        _, _, verdict = self.run_pitches([{0: 5, 1: 3, 2: 3}], errors=[error])
        self.assertEqual(verdict.status, 'cut')

    def test_substituted_swap_call_is_discarded_and_the_first_call_stands(self):
        engine, _, verdict = self.run_pitches([{0: {'hook': 5}, 1: 4, 2: 3}, {0: 3, 1: 5, 2: 3}],
                                              served=[FABLE, OPUS])
        self.assertEqual(len(engine.requests), 2)
        self.assertFalse(verdict.swapped)
        self.assertEqual(verdict.calls, 2)
        # The first call alone: 84 vs 80, a gap under 5 with no usable swap -> tie -> the code tie-break.
        self.assertTrue(verdict.tie)
        self.assertEqual(verdict.best, 0)
        self.assertTrue(any('discarded' in note for note in verdict.notes))
        self.assertEqual(verdict.served, [FABLE, OPUS])

    def test_all_below_bar_is_rejected_with_what_the_best_lacked(self):
        flat = {c.key: 3 for c in self.r.criteria}
        engine, _, verdict = self.run_pitches([{0: 3, 1: dict(flat, hook=4), 2: 2}])
        self.assertEqual(verdict.status, 'below_bar')
        self.assertIsNone(verdict.winner)
        self.assertEqual(verdict.best, 1)
        self.assertFalse(verdict.passed)
        self.assertIn('cand 1 lacks pace', verdict.lacks)
        self.assertIn('needs a sharper cold open', verdict.lacks)
        self.assertEqual(self.make(engine).summary()['below_bar'], [])

    def test_gate_failure_disqualifies_even_the_top_score(self):
        engine, _, verdict = self.run_pitches([{0: 5, 1: 4, 2: 3}, {0: 5, 1: 4, 2: 3}],
                                              gates={0: {'honesty': False}})
        self.assertEqual(len(engine.requests), 2)  # the top one failing a gate is checked in the other order
        self.assertEqual(verdict.best, 1)
        self.assertEqual(verdict.status, 'pick')
        self.assertFalse(verdict.scores[0]['gates']['honesty'])

    def test_every_candidate_failing_a_gate_gives_no_best(self):
        gates = {n: {'safety': False} for n in range(3)}
        _, _, verdict = self.run_pitches([{0: 5, 1: 5, 2: 5}] * 2, gates=gates)
        self.assertEqual((verdict.status, verdict.best, verdict.passed), ('below_bar', None, False))

    def test_answer_scoring_no_candidate_is_an_error(self):
        engine = FakeEngine(lambda prompt: empty_answer())
        verdict = self.make(engine).pitches([pitch(0), pitch(1)])
        self.assertEqual(verdict.status, 'error')
        self.assertEqual(verdict.best, 0)

    def test_unknown_labels_leave_that_candidate_unscored(self):
        def policy(prompt):
            label, _ = presented(prompt)[0]
            entry = scored(self.r, 5)
            entry['label'] = label.lower()  # case is forgiven
            other = scored(self.r, 5)
            other['label'] = 'Q9'
            return empty_answer(candidates=[entry, other])
        engine = FakeEngine(policy)
        verdict = self.make(engine).pitches([pitch(0), pitch(1)])
        self.assertEqual(sum(s is not None for s in verdict.scores), 1)
        self.assertEqual(verdict.status, 'pick')

    def test_mixed_writers_raise_before_any_call(self):
        engine = FakeEngine(Policy(self.r, [{0: 5, 1: 5}]))
        with self.assertRaises(ValueError):
            self.make(engine).pitches([pitch(0, writer=OPUS), pitch(1, writer=FABLE)])
        self.assertEqual(engine.requests, [])
        with self.assertRaises(ValueError):
            self.make(engine).pitches([])

    def test_single_candidate_is_judged_against_the_bar(self):
        engine, _, verdict = self.run_pitches([{0: 4}], candidates=[pitch(0)])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual((verdict.status, verdict.best), ('pick', 0))
        self.assertIsNone(verdict.margin)

    def test_retry_judges_new_pitches_with_the_previous_best(self):
        engine, jdg, verdict = self.run_pitches([{0: 3, 1: 3, 2: 3}])
        self.assertEqual(verdict.status, 'below_bar')
        engine.policy = Policy(self.r, [{1: 5, 3: 3, 4: 3, 5: 3}])
        again = jdg.pitches([pitch(3), pitch(1), pitch(4), pitch(5)], retry=True)
        self.assertIn('retry', again.notes)
        self.assertEqual(len(presented(engine.requests[-1]['prompt'])), 4)


class RequestShapeTests(JudgeTestCase):
    def test_every_call_shares_one_cached_prefix_one_schema_one_effort(self):
        def policy(prompt):
            if 'TASK\nReview' in prompt:
                return empty_answer(candidates=[dict(scored(judge.rubric('fear', 'script'), 4), label='S')])
            stage = 'opening' if 'opening' in prompt.split('\n')[1] else ('chapter' if 'same chapter' in prompt
                                                                          else 'pitch')
            rr = judge.rubric('fear', stage)
            return empty_answer(candidates=[dict(scored(rr, 5 if n == 0 else 2), label=label)
                                            for label, n in presented(prompt)])
        engine = FakeEngine(policy)
        jdg = self.make(engine, context={'case_file': 'THE CASE FILE TEXT', 'recent_titles': ['Old | Older title']})
        jdg.pitches([pitch(0), pitch(1), pitch(2)])
        jdg.openings([{'segments': [{'say': 'CAND0 opening'}]}, {'segments': [{'say': 'CAND1 opening'}]}],
                     plan={'title': 'T', 'held_back': 'the log'})
        jdg.review({'title': 'T'}, ['Chapter one text.', 'Chapter two text.'])
        jdg.ab({'text': 'CAND0 old'}, {'text': 'CAND1 new'}, number=2)
        self.assertEqual(len(engine.requests), 4)
        first = engine.requests[0]['system']
        for request in engine.requests:
            self.assertIs(request['system'], first)
            self.assertEqual(request['schema'], judge.JUDGE_SCHEMA)
            self.assertEqual(request['effort'], 'medium')
            self.assertEqual(request['step'], 'judge')
            self.assertEqual(request['max_tokens'], judge.MAX_TOKENS)
            self.assertNotIn('THE CASE FILE TEXT', request['prompt'])
        self.assertIn('THE CASE FILE TEXT', first[0]['text'])
        self.assertIn('Older title', first[0]['text'])
        self.assertEqual(json.dumps(first), json.dumps(judge.system_blocks('fear', jdg.context)))
        labels = [request['label'] for request in engine.requests]
        self.assertEqual(len(set(labels)), 4)
        self.assertIn('held_back: the log', engine.requests[1]['prompt'])
        self.assertIn('Clock times assume 155 words a minute.', engine.requests[1]['prompt'])
        self.assertIn('Both are chapter 2 of the script.', engine.requests[3]['prompt'])

    def test_prompts_never_carry_the_writer_or_picture_prompts(self):
        r = judge.rubric('fear', 'opening')
        engine = FakeEngine(Policy(r, [{0: 5, 1: 2}]))
        cands = [{'writer': FABLE, 'segments': [{'say': 'CAND0 first.', 'pictures': ['PICTURE PROMPT ZERO']}]},
                 {'writer': FABLE, 'segments': [{'say': 'CAND1 first.', 'visual': 'VISUAL ONE'}]}]
        self.make(engine).openings(cands)
        prompt = engine.requests[0]['prompt']
        for hidden in (FABLE, 'PICTURE PROMPT', 'VISUAL ONE', 'writer'):
            self.assertNotIn(hidden, prompt)
        self.assertNotIn(FABLE, engine.requests[0]['system'][0]['text'])

    def test_route_off_fable_is_cut_before_sending(self):
        engine = RoutedEngine(route_model=OPUS, policy=Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3}]))
        verdict = self.make(engine).pitches([pitch(0, soft_flags=[1]), pitch(1)])
        self.assertEqual(engine.requests, [])
        self.assertEqual(verdict.status, 'cut')
        self.assertIsNone(verdict.passed)
        self.assertEqual(verdict.best, 1)
        self.assertEqual(verdict.calls, 0)
        self.assertIn('CLAUDE_RUN_BUDGET', verdict.notes[0])
        self.assertEqual(engine.route_calls[0], ('judge', 'medium', judge.MAX_TOKENS))

    def test_route_over_the_hard_cap_is_cut(self):
        engine = RoutedEngine(route_error=claude_ai.AIError('over the cap'),
                              policy=Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3}]))
        verdict = self.make(engine).pitches([pitch(0), pitch(1)])
        self.assertEqual((verdict.status, engine.requests), ('cut', []))

    def test_route_on_fable_sends(self):
        engine = RoutedEngine(policy=Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3}]))
        verdict = self.make(engine).pitches([pitch(0), pitch(1)])
        self.assertEqual(verdict.status, 'pick')
        self.assertEqual(len(engine.requests), 1)

    def test_a_record_already_priced_by_ttl_is_not_booked_twice(self):
        # claude_ai records the 1-hour part of a cache write and call_cost prices it at 2x: nothing to add.
        engine = FakeEngine(Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3}]), cache_write=5400)
        original = engine.ask_json

        def ask_json(*args, **options):
            answer = original(*args, **options)
            engine.calls[-1]['cache_creation_1h_input_tokens'] = engine.calls[-1]['cache_creation_input_tokens']
            return answer

        engine.ask_json = ask_json
        jdg = self.make(engine)
        jdg.pitches([pitch(0), pitch(1)])
        self.assertEqual(jdg.underbooked(), 0.0)

    def test_one_hour_cache_write_difference_is_added_to_the_guard(self):
        engine = FakeEngine(Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3}]), cache_write=5400)
        jdg = self.make(engine)
        jdg.pitches([pitch(0), pitch(1)])
        self.assertAlmostEqual(jdg.underbooked(), 5400 * 8 * 0.75 / 1e6)
        self.assertAlmostEqual(jdg.guard.spent(), 0.11 + 5400 * 8 * 0.75 / 1e6)


# ----- A/B and the review ----------------------------------------------------------------------------------------------

class ABTests(JudgeTestCase):
    def setUp(self):
        super().setUp()
        self.r = judge.rubric('fear', 'chapter')
        self.old = {'title': 'Ch', 'segments': [{'say': 'CAND0 old chapter.'}], 'writer': OPUS}
        self.new = {'title': 'Ch', 'segments': [{'say': 'CAND1 new chapter.'}], 'writer': OPUS}

    def ab(self, table, **engine_options):
        engine = FakeEngine(Policy(self.r, table), **engine_options)
        return engine, self.make(engine).ab(self.old, self.new, number=3, before='end of two', after='start of four')

    def test_rewrite_kept_when_fable_prefers_it(self):
        engine, result = self.ab([{0: 3, 1: 5}])
        self.assertTrue(result.keep_new)
        self.assertEqual(result.verdict.rubric_version, 'fear-chapter-v2')
        self.assertIn('END OF THE CHAPTER BEFORE\nend of two', engine.requests[0]['prompt'])
        self.assertIn('START OF THE CHAPTER AFTER\nstart of four', engine.requests[0]['prompt'])
        self.assertTrue(result.to_dict()['keep_new'])

    def test_old_kept_when_fable_prefers_it(self):
        _, result = self.ab([{0: 5, 1: 3}])
        self.assertFalse(result.keep_new)

    def test_tie_keeps_the_old_chapter(self):
        _, result = self.ab([{0: 4, 1: 4}, {0: 4, 1: 4}])
        self.assertTrue(result.verdict.tie)
        self.assertFalse(result.keep_new)

    def test_substituted_ab_keeps_the_old_chapter(self):
        _, result = self.ab([{0: 2, 1: 5}], served=OPUS)
        self.assertEqual(result.verdict.status, 'substituted')
        self.assertFalse(result.keep_new)

    def test_rewrite_failing_a_gate_is_not_kept(self):
        engine = FakeEngine(Policy(self.r, [{0: 3, 1: 5}] * 2, gates={1: {'honesty': False}}))
        result = self.make(engine).ab(self.old, self.new)
        self.assertFalse(result.keep_new)

    def test_ab_compares_same_writer_only(self):
        engine = FakeEngine(Policy(self.r, [{0: 3, 1: 5}]))
        with self.assertRaises(ValueError):
            self.make(engine).ab(self.old, dict(self.new, writer=FABLE))

    def test_ab_order_is_random(self):
        firsts = set()
        for seed in range(30):
            engine = FakeEngine(Policy(self.r, [{0: 3, 1: 5}]))
            self.make(engine, seed=seed).ab(self.old, self.new)
            firsts.add(presented(engine.requests[0]['prompt'])[0][1])
        self.assertEqual(firsts, {0, 1})


class ReviewTests(JudgeTestCase):
    def setUp(self):
        super().setUp()
        self.chapters = [{'title': f'Part {i + 1}', 'segments': [{'say': f'Chapter {i + 1} sentence.',
                                                                  'pictures': ['PIC']}]} for i in range(6)]

    def reviewer(self, answer, **engine_options):
        def policy(prompt):
            self.prompt = prompt
            return answer(prompt) if callable(answer) else answer
        engine = FakeEngine(policy, **engine_options)
        return engine, self.make(engine)

    def full_answer(self, prompt):
        titles = dict(re.findall(r'^(T\d+): (.*)$', prompt, re.M))
        pick = next(label for label, title in titles.items() if title == 'The Real Best Title')
        chapter_r = judge.rubric('fear', 'chapter')
        return empty_answer(
            candidates=[dict(scored(judge.rubric('fear', 'script'), 4, gates={'honesty': False}), label='S')],
            chapters=[dict(scored(chapter_r, 2 if n in (2, 5) else 4), chapter=n,
                           problem=f'problem in {n}', fix=' '.join(['word'] * 80)) for n in range(1, 7)]
            + [dict(scored(chapter_r, 1), chapter=99, problem='x', fix='y')],
            issues=[{'kind': 'repeat', 'chapter': 4, 'quote': 'Chapter 4 sentence.', 'note': 'said twice'},
                    {'kind': 'weird', 'chapter': 'x', 'quote': 'q', 'note': 'n'}],
            chill_beats=[{'chapter': 4, 'quote': 'The clock stopped.', 'lands': True}],
            rewrite=[5, 2, 5, 3, 99, 0], title=pick, note='overall fine')

    def test_review_parses_weak_chapters_title_issues_and_beats(self):
        engine, jdg = self.reviewer(self.full_answer)
        titles = ['A Worse Title', 'The Real Best Title', 'Another Title']
        review = jdg.review({'title': 'T', 'chill_beats': [{'chapter': 4, 'payoff_line': 'The clock stopped.'}]},
                            self.chapters, notes=['Sentences 3 and 9 say the same thing twice.',
                                                  {'reason': 'figure 1900 explained twice'}], titles=titles)
        self.assertEqual(review.status, 'ok')
        self.assertEqual(review.weak, [4, 1])  # 1-based 5 and 2, capped at 2, deduplicated
        self.assertEqual(review.title, 'The Real Best Title')
        self.assertEqual(len(review.chapters), 6)
        self.assertEqual(review.chapters[1]['number'], 2)
        self.assertEqual(review.gates_failed, ['honesty'])
        self.assertEqual(review.issues[0]['kind'], 'repeat')
        self.assertEqual(review.issues[1]['kind'], 'other')
        self.assertEqual(review.chill_beats, [{'chapter': 4, 'quote': 'The clock stopped.', 'lands': True}])
        fixes = review.fixes()
        self.assertEqual(set(fixes), {4, 1})
        self.assertEqual(len(fixes[4][1].split()), 60)
        self.assertEqual(review.rubric_version, 'fear-script-v2')
        self.assertEqual(review.chapter_rubric_version, 'fear-chapter-v2')
        self.assertIn('VERIFY THESE', self.prompt)
        self.assertIn('figure 1900 explained twice', self.prompt)
        self.assertIn('--- Chapter 6: Part 6 ---', self.prompt)
        self.assertNotIn('PIC', self.prompt)
        self.assertIn('payoff_line: The clock stopped.', self.prompt)
        self.assertEqual(engine.requests[0]['step'], 'judge')
        json.dumps(review.to_dict())
        self.assertEqual(jdg.summary()['gates'][-1]['gate'], 'review')

    def test_titles_are_shown_in_a_shuffled_order(self):
        seen = set()
        for seed in range(20):
            engine = FakeEngine(lambda prompt: empty_answer())
            jdg = self.make(engine, seed=seed)
            jdg.review(None, self.chapters, titles=['One', 'Two', 'Three'])
            seen.add(re.search(r'^T1: (.*)$', engine.requests[0]['prompt'], re.M).group(1))
        self.assertGreater(len(seen), 1)

    def test_no_title_options_means_no_title(self):
        _, jdg = self.reviewer(empty_answer(title='T1'))
        self.assertIsNone(jdg.review(None, self.chapters).title)

    def test_substituted_review_rewrites_nothing(self):
        _, jdg = self.reviewer(self.full_answer, served=OPUS)
        review = jdg.review(None, self.chapters, titles=['The Real Best Title'])
        self.assertEqual((review.status, review.weak, review.title), ('substituted', [], None))
        self.assertTrue(review.judge_substituted)

    def test_declined_review_rewrites_nothing(self):
        _, jdg = self.reviewer(self.full_answer, errors=[claude_ai.AIError('Judge: Claude declined this content.')])
        review = jdg.review(None, self.chapters)
        self.assertEqual((review.status, review.weak), ('declined', []))

    def test_shrunk_review_reads_only_the_weakest_chapters(self):
        _, jdg = self.reviewer(self.full_answer)
        jdg.guard.allow = lambda item: item != 'review_full'
        review = jdg.review(None, self.chapters, weakest_first=[5, 0, 3, 2], titles=['The Real Best Title'])
        self.assertEqual(review.judged, [0, 3, 5])
        self.assertIn('--- Chapter 2: Part 2 ---\n(not shown)', self.prompt)
        self.assertEqual(review.weak, [])  # the judge named chapters 5 and 2: neither was shown
        self.assertEqual([row['index'] for row in review.chapters], [0, 3, 5])
        self.assertIn('review shrunk', ' '.join(review.notes))

    def test_review_cut_by_the_guard_sends_nothing(self):
        engine, jdg = self.reviewer(self.full_answer)
        jdg.guard.allow = lambda item: False
        review = jdg.review(None, self.chapters)
        self.assertEqual((review.status, engine.requests), ('cut', []))

    def test_plain_text_chapters(self):
        _, jdg = self.reviewer(empty_answer(rewrite=[1]))
        review = jdg.review(None, ['First chapter text.', 'Second chapter text.'])
        self.assertEqual(review.weak, [0])
        self.assertIn('--- Chapter 2 ---\nSecond chapter text.', self.prompt)

    def test_script_notes_find_repeats_across_chapters(self):
        chapters = ['The keepers vanished on 15 December 1900 from Eilean Mor lighthouse.',
                    {'segments': [{'say': 'Boats arrived later.'},
                                  {'say': 'The keepers vanished on 15 December 1900 from Eilean Mor lighthouse.'}]}]
        notes = judge.script_notes(chapters)
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith('Chapter 2:'))


# ----- the budget guard -------------------------------------------------------------------------------------------

class GuardTests(JudgeTestCase):
    def guard(self, spent=0.0, hard=2.0, minutes=15, steps=(), **kw):
        engine = FakeEngine(lambda p: empty_answer())
        engine.budget = claude_ai.Budget(1.85, hard)
        engine.budget.spent = spent
        engine.calls = [{'label': f'c{i}', 'model': OPUS, 'step': step, 'cost_usd': 0.0} for i, step in
                        enumerate(steps)]
        return judge.Guard(engine, minutes=minutes, **kw)

    def test_hard_cap_comes_from_the_engine_budget(self):
        self.assertEqual(self.guard(hard=1.7).hard, 1.7)
        engine = FakeEngine(None)
        self.assertEqual(judge.Guard(engine).hard, claude_ai.RUN_HARD_CAP)

    def test_mandatory_left_shrinks_as_steps_finish(self):
        start = self.guard().mandatory_left()
        later = self.guard(steps=['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 8 + ['wrapup', 'package', 'factcheck'])
        later.gates_done.update({'pitch_judge', 'opening_judge'})
        self.assertGreater(start, 1.0)
        self.assertAlmostEqual(later.mandatory_left(), 0.0)
        body = self.guard(minutes=20).mandatory_left() - self.guard(minutes=10).mandatory_left()
        self.assertAlmostEqual(body, 4 * claude_ai.projected_cost('chapter', OPUS, 'medium'))

    def test_plenty_of_room_allows_everything(self):
        guard = self.guard(hard=10.0)
        for item in judge.CUT_ORDER:
            self.assertTrue(guard.allow(item), item)
        self.assertEqual(guard.cut, [])

    def test_refused_one_time_steps_stay_decided_and_swaps_are_asked_again(self):
        guard = self.guard(spent=1.2)
        self.assertFalse(guard.allow('fable_openings'))
        self.assertFalse(guard.allow('swap'))
        self.assertEqual(guard.cut, ['fable_openings', 'swap'])
        guard.engine.budget.spent = 0.0  # real costs came in far below the estimates
        guard.hard = 10.0
        self.assertFalse(guard.allow('fable_openings'))  # one-time: the openings were already written on Opus
        self.assertTrue(guard.allow('swap'))  # a later swap may run
        self.assertEqual(guard.cut, ['fable_openings', 'swap'])  # the log keeps every refusal once

    def test_no_allowed_step_ever_crosses_the_hard_cap(self):
        for spent in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1):
            guard = self.guard(spent=spent)
            for item in judge.CUT_ORDER:
                needed = guard.needed(item)
                self.assertEqual(guard.allow(item), needed <= 2.0, (spent, item))
                self.assertGreaterEqual(needed, spent + judge.SAFETY_USD)

    def test_allowed_rewrites_stay_reserved_until_rewritten_and_ab_checked(self):
        engine = FakeEngine(Policy(judge.rubric('fear', 'chapter'), [{0: 3, 1: 5}]))
        engine.budget = claude_ai.Budget(1.85, 10.0)
        jdg = self.make(engine, guard=judge.Guard(engine, hard=10.0))
        guard = jdg.guard
        self.assertEqual(guard.promised(), 0.0)
        engine.calls += [{'label': f'b{i}', 'model': OPUS, 'step': 'chapter', 'cost_usd': 0.0}
                         for i in range(judge.BODY_CHAPTERS[15])]  # the script, written before the review
        self.assertEqual(jdg.rewrites_allowed([3, 1]), [3, 1])
        self.assertAlmostEqual(guard.promised(), 2 * guard.cost('rewrite'))
        engine.calls.append({'label': 'Long video chapter 4 rewrite', 'model': OPUS, 'step': 'chapter',
                             'cost_usd': 0.0})
        self.assertAlmostEqual(guard.promised(), guard.cost('rewrite') + guard.judge_cost())  # one rewrite written
        jdg.ab({'text': 'CAND0 old'}, {'text': 'CAND1 new'})
        self.assertAlmostEqual(guard.promised(), guard.cost('rewrite'))
        self.assertEqual(guard.ab_done, 1)

    def test_a_failed_ab_still_releases_its_reservation(self):
        engine = FakeEngine(None)
        engine.ask_json = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom'))
        jdg = self.make(engine, guard=judge.Guard(engine, hard=10.0))
        jdg.guard.rewrites_promised = 1
        with self.assertRaises(RuntimeError):
            jdg.ab({'text': 'CAND0'}, {'text': 'CAND1'})
        self.assertEqual(jdg.guard.ab_done, 1)

    def test_a_less_protected_step_cannot_take_a_planned_steps_room(self):
        # Room for the Fable openings (and what outranks them), but not for an order swap on top of them.
        guard = self.guard(steps=['pitch', 'plan'])
        guard.gates_done.add('pitch_judge')
        openings_need = guard.needed('fable_openings')  # with nothing spent yet
        guard.engine.budget.spent = 2.0 - openings_need - 0.001
        self.assertGreater(guard.needed('swap'), 2.0)  # a swap must also leave the planned openings their room
        self.assertFalse(guard.allow('swap'))
        self.assertTrue(guard.allow('fable_openings'))
        self.assertEqual(guard.cut, ['swap'])

    def test_swaps_go_first(self):
        # Room for one judge call: the more protected review keeps it, so the swap is cut.
        guard = self.guard(steps=['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 8 + ['wrapup', 'package', 'factcheck'])
        guard.gates_done.update({'pitch_judge', 'opening_judge', 'rewrites'})
        guard.allowed.add('review_full')
        judge_cost = guard.judge_cost()
        guard.engine.budget.spent = 2.0 - judge_cost * 1.5
        self.assertFalse(guard.allow('swap'))
        self.assertTrue(guard.allow('review'))

    def test_a_more_protected_step_ahead_keeps_its_room(self):
        guard = self.guard(steps=['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 8 + ['wrapup', 'package', 'factcheck'])
        guard.gates_done.update({'pitch_judge', 'opening_judge'})
        room = 2.0 - guard.spent() - guard.mandatory_left()
        reserve = guard._ahead('swap')
        # The openings and the plan are written and gate 2 is done: what is left to reserve is gate 3 and rewrites.
        self.assertAlmostEqual(reserve, sum(w * guard.cost(o) for o, w in judge.PLANNED.items()
                                            if o not in ('fable_openings', 'plan_high', 'opening_judge')))
        guard.engine.budget.spent = 2.0 - reserve - guard.cost('swap') - judge.SAFETY_USD + 0.001
        self.assertFalse(guard.allow('swap'))
        guard2 = self.guard(steps=['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 8 + ['wrapup', 'package', 'factcheck'])
        guard2.gates_done.update({'pitch_judge', 'opening_judge'})
        guard2.engine.budget.spent = 2.0 - reserve - guard2.cost('swap') - judge.SAFETY_USD - 0.001
        self.assertTrue(guard2.allow('swap'))
        self.assertGreater(room, 0)

    def test_twenty_minute_videos_cut_swaps_from_the_start(self):
        guard = self.guard(minutes=20, hard=10.0)
        self.assertFalse(guard.allow('swap'))
        self.assertTrue(guard.allow('pitch_retry'))
        self.assertEqual(guard.forced, ['swap'])

    def test_judge_fast_skips_swaps_and_rewrites(self):
        with patch.dict(os.environ, {'JUDGE_FAST': '1'}):
            guard = self.guard(hard=10.0)
        self.assertTrue(guard.fast)
        for item in ('swap', 'rewrite', 'second_rewrite'):
            self.assertFalse(guard.allow(item))
        self.assertTrue(guard.allow('opening_retry'))

    def test_unknown_step_raises(self):
        with self.assertRaises(ValueError):
            self.guard().allow('extra_judge')
        with self.assertRaises(ValueError):
            self.guard().cost('extra_judge')

    def test_opening_writer_switches_to_opus_once_fable_openings_are_cut(self):
        rich = self.guard(hard=10.0)
        self.assertIsNone(rich.opening_writer())
        self.assertIn('fable_openings', rich.allowed)
        poor = self.guard(spent=1.0)
        self.assertEqual(poor.opening_writer(), OPUS)
        self.assertIn('fable_openings', poor.cut)
        engine = FakeEngine(None)
        engine.routes['opening'] = (None, 'medium')
        self.assertIsNone(judge.Guard(engine, hard=0.1).opening_writer())

    def test_fable_openings_are_not_counted_twice(self):
        guard = self.guard(hard=10.0)
        opus_open = claude_ai.projected_cost('opening', OPUS, claude_ai.ROUTES['opening'][1])  # Opus at the table's effort
        self.assertAlmostEqual(guard.opening_cost(), opus_open)
        before = guard.mandatory_left() + guard._ahead('swap')
        guard.allow('fable_openings')
        fable_open = claude_ai.projected_cost('opening', FABLE, claude_ai.ROUTES['opening'][1])
        self.assertAlmostEqual(guard.opening_cost(), fable_open)
        after = guard.mandatory_left() + guard._ahead('swap')
        self.assertAlmostEqual(before, after)

    def test_rewrites_allowed_caps_at_two_and_cuts_the_second_first(self):
        engine = FakeEngine(None)
        engine.budget = claude_ai.Budget(1.85, 10.0)
        jdg = self.make(engine, guard=judge.Guard(engine, hard=10.0))
        self.assertEqual(jdg.rewrites_allowed([4, 1, 2]), [4, 1])
        engine2 = FakeEngine(None)
        engine2.budget = claude_ai.Budget(1.85, 2.0)
        engine2.calls = [{'label': f'x{i}', 'model': OPUS, 'step': s, 'cost_usd': 0}
                         for i, s in enumerate(['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 8
                                               + ['wrapup', 'package', 'factcheck'])]
        guard = judge.Guard(engine2)
        guard.gates_done.update({'pitch_judge', 'opening_judge', 'review'})
        engine2.budget.spent = 2.0 - guard.cost('rewrite') - 0.01
        jdg2 = self.make(engine2, guard=guard)
        self.assertEqual(jdg2.rewrites_allowed([4, 1]), [4])
        self.assertIn('second_rewrite', guard.cut)

    def test_never_cut_judges_run_even_when_everything_optional_is_cut(self):
        engine = FakeEngine(Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3}]))
        engine.budget = claude_ai.Budget(1.85, 2.0)
        engine.budget.spent = 1.95
        jdg = self.make(engine, guard=judge.Guard(engine))
        self.assertFalse(jdg.allow('review'))
        verdict = jdg.pitches([pitch(0), pitch(1)])
        self.assertEqual(verdict.status, 'pick')
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(verdict.cuts, ['review'])

    def test_package_and_fact_check_keep_their_room(self):
        # Review of the rehearsal: the guard reserved neither, so the review and rewrites spent their room and the
        # fact check of a true story was refused at the cap without a word.
        steps = ['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 7 + ['wrapup']
        guard = self.guard(steps=steps)
        guard.gates_done.update({'pitch_judge', 'opening_judge'})
        self.assertAlmostEqual(guard.mandatory_left(), claude_ai.projected_cost('package', OPUS, 'medium')
                               + claude_ai.projected_cost('factcheck', OPUS, 'medium'))
        guard.engine.budget.spent = 2.0 - guard.mandatory_left() - guard.judge_cost('review') * 0.5
        self.assertFalse(guard.allow('review'))  # the review goes before the fact check does

    def test_a_retry_or_a_rewrite_is_not_one_more_chapter(self):
        guard = self.guard(minutes=10)
        guard.engine.calls = [{'label': 'Long video chapter 2', 'step': 'chapter'},
                              {'label': 'Long video chapter 2', 'step': 'chapter'},  # its retry
                              {'label': 'Long video chapter 3 rewrite', 'step': 'chapter'},
                              {'label': 'Long video plan', 'step': 'plan'}, {'label': 'Long video plan', 'step': 'plan'}]
        done = guard._finished()
        self.assertEqual((done['chapter'], done['plan']), (1, 1))

    def test_retries_are_refused_before_they_take_a_later_chapters_money(self):
        # 10 minutes after a plan retry and some chapter retries: one more retry would leave the wrap-up, the
        # package or the fact check refused at the cap, so it is refused (and costs nothing).
        steps = ['pitch', 'plan', 'opening', 'opening'] + ['chapter'] * 3
        guard = self.guard(minutes=10, steps=steps)
        for number, call in enumerate(guard.engine.calls):
            call['label'] = f'Long video chapter {number}'
        guard.gates_done.update({'pitch_judge', 'opening_judge'})
        left = guard.mandatory_left(retry_reserve=False)
        price = claude_ai.projected_cost('chapter', OPUS, 'medium')
        guard.engine.budget.spent = 2.0 - left - price - judge.SAFETY_USD + 0.001
        self.assertFalse(guard.may_retry('chapter'))
        self.assertEqual(guard.retries_refused, ['chapter'])
        guard.engine.budget.spent -= 0.002
        self.assertTrue(guard.may_retry('chapter'))

    def test_snapshot_is_json(self):
        snap = self.guard().snapshot()
        json.dumps(snap)
        self.assertEqual(snap['hard_cap_usd'], 2.0)


class BudgetPlanTests(JudgeTestCase):
    """The guard after the first real long video (run 34a0f272): mandatory package and fact check, gate 2 and the
    plan's higher effort as optional steps, the chapter batch priced from the cache, the judge cache only when read."""

    def engine(self, spent=0.0, hard=2.0, steps=(), cache=True, upgrade=True):
        engine = FakeEngine(Policy(judge.rubric('fear', 'opening'), [{0: 5, 1: 3}]))
        engine.budget = claude_ai.Budget(1.5, hard)
        engine.budget.spent = spent
        engine.prefix_cache = cache
        if upgrade:
            engine.upgrade = None  # as ClaudeEngine: Judge wires it to its guard
        engine.calls = [{'label': f'c{i}', 'model': OPUS, 'step': step, 'cost_usd': 0.0} for i, step in
                        enumerate(steps)]
        return engine

    def judge_for(self, engine, minutes=10, hard=2.0):
        return self.make(engine, minutes=minutes, guard=judge.Guard(engine, minutes=minutes, hard=hard))

    def test_cut_order_ends_with_the_judge_gates_and_only_gate_1_is_never_cut(self):
        self.assertEqual(judge.CUT_ORDER[-3:], ('review_full', 'review', 'opening_judge'))
        self.assertEqual(judge.NEVER_CUT, ('pitch_judge',))
        self.assertLess(judge.CUT_ORDER.index('swap'), judge.CUT_ORDER.index('plan_high'))
        self.assertLess(judge.CUT_ORDER.index('fable_openings'), judge.CUT_ORDER.index('plan_high'))

    def test_package_and_fact_check_are_reserved_from_the_start(self):
        jdg = self.judge_for(self.engine())
        guard = jdg.guard
        start = guard.mandatory_left()
        for step in ('package', 'factcheck'):
            without = guard.mandatory_left(skip=step)
            self.assertAlmostEqual(start - without, guard._mandatory_price(step))
        # With exactly the mandatory work left in the budget, every optional step is refused.
        guard.engine.budget.spent = 2.0 - guard.mandatory_left() - judge.SAFETY_USD
        for item in judge.CUT_ORDER:
            self.assertFalse(guard.allow(item), item)
        self.assertLessEqual(guard.spent() + guard.mandatory_left(), 2.0)

    def test_gate_2_decided_before_the_openings_writes_one_opening_when_it_does_not_fit(self):
        poor = self.judge_for(self.engine(spent=0.75, steps=['pitch', 'plan']))
        poor.guard.gates_done.add('pitch_judge')
        self.assertEqual(poor.guard.opening_count(), 1)
        self.assertIn('opening_judge', poor.guard.cut)
        verdict = poor.openings([{'segments': [{'say': 'CAND0'}]}])
        self.assertEqual((verdict.status, verdict.decided_by, verdict.calls), ('cut', 'tie_break', 0))
        self.assertEqual(poor.engine.requests, [])
        rich = self.judge_for(self.engine(steps=['pitch', 'plan']), hard=10.0)
        rich.guard.gates_done.add('pitch_judge')
        self.assertEqual(rich.guard.opening_count(), 2)
        reserved = rich.guard.mandatory_left()
        self.assertGreater(reserved, rich.guard.mandatory_left(skip='opening'))  # both openings kept
        verdict = rich.openings([{'segments': [{'say': 'CAND0'}]}, {'segments': [{'say': 'CAND1'}]}])
        self.assertEqual(verdict.status, 'pick')
        self.assertEqual(len(rich.engine.requests), 1)

    def test_an_allowed_gate_2_keeps_its_room_until_it_runs(self):
        jdg = self.judge_for(self.engine(steps=['pitch', 'plan']), hard=10.0)
        guard = jdg.guard
        guard.gates_done.add('pitch_judge')
        before = guard.mandatory_left()
        guard.opening_count()
        self.assertAlmostEqual(guard.mandatory_left() - before, guard.judge_cost())
        self.assertTrue(guard.allow('opening_judge'))  # decided once; not priced twice
        guard.gates_done.add('opening_judge')
        self.assertAlmostEqual(guard.mandatory_left(), before)

    def test_the_plan_runs_at_high_effort_only_when_the_guard_buys_it(self):
        engine = self.engine()
        jdg = self.judge_for(engine, hard=10.0)
        self.assertEqual(engine.upgrade, jdg.guard.upgrade)  # Judge wires the engine to its guard
        medium = jdg.guard.price('plan', effort=judge.PLAN_EFFORT)
        self.assertAlmostEqual(jdg.guard.plan_price(), medium)
        self.assertAlmostEqual(jdg.guard.cost('plan_high'), jdg.guard.price('plan') - medium)
        self.assertTrue(engine.upgrade('plan'))
        self.assertAlmostEqual(jdg.guard.plan_price(), jdg.guard.price('plan'))
        poor = self.engine(spent=0.6, steps=['pitch'])
        pjdg = self.judge_for(poor)
        self.assertFalse(poor.upgrade('plan'))
        self.assertIn('plan_high', pjdg.guard.cut)
        self.assertTrue(poor.upgrade('chapter'))  # only the plan's effort is guarded
        # An engine the guard cannot steer keeps the route table's effort, and is priced for it.
        plain = self.engine(upgrade=False)
        guard = judge.Guard(plain, minutes=10, hard=2.0)
        self.assertAlmostEqual(guard.plan_price(), guard.price('plan'))
        self.assertEqual(guard.cost('plan_high'), 0.0)

    def test_the_chapter_batch_is_priced_from_the_cache_until_the_records_disprove_it(self):
        cached = judge.Guard(self.engine(), minutes=10, hard=2.0)
        plain = judge.Guard(self.engine(cache=False), minutes=10, hard=2.0)
        saving = claude_ai.cache_read_saving('chapter', OPUS)
        self.assertAlmostEqual(cached._mandatory_price('chapter'), plain._mandatory_price('chapter') - saving)
        self.assertGreater(plain.mandatory_left() - cached.mandatory_left(), 6 * saving)
        broken = self.engine(steps=['opening', 'chapter'])  # two calls, and neither read nor wrote a cache
        self.assertFalse(judge.Guard(broken, minutes=10, hard=2.0)._cached())
        working = self.engine(steps=['opening', 'chapter'])
        working.calls[1]['cache_read_input_tokens'] = 5000
        self.assertTrue(judge.Guard(working, minutes=10, hard=2.0)._cached())

    def test_the_judge_prefix_is_cache_marked_only_when_a_later_judge_call_reads_it(self):
        pitches = Policy(judge.rubric('fear', 'pitch'), [{0: 5, 1: 3, 2: 2}])
        poor = self.engine(hard=2.0)
        poor.policy = pitches
        jdg = self.judge_for(poor, minutes=20)
        self.assertFalse(jdg.guard.cache_pays())
        jdg.pitches([pitch(0), pitch(1), pitch(2)])
        self.assertNotIn('cache_control', poor.requests[0]['system'][0])
        self.assertEqual(poor.requests[0]['system'][0]['text'], jdg.prefix[0]['text'])  # the same bytes
        rich = self.engine(hard=10.0)
        rich.policy = pitches
        jdg = self.judge_for(rich, minutes=10, hard=10.0)
        self.assertTrue(jdg.guard.cache_pays())
        jdg.pitches([pitch(0), pitch(1), pitch(2)])
        self.assertIs(rich.requests[0]['system'], jdg.prefix)
        self.assertTrue(jdg.guard.cache_marked)

    def test_the_judge_is_priced_from_the_real_run(self):
        guard = judge.Guard(self.engine(), minutes=10, hard=10.0)
        # Run 34a0f272: a pitch judge that read its 9.2k-token prefix cost $0.199.
        self.assertAlmostEqual(guard.judge_cost(share=claude_ai.CACHE_READ_SHARE[FABLE]), 0.199, delta=0.005)


# ----- whole long video on the real engine: never over $2.00 -------------------------------------------------------

class SimSDK:
    """Fake SDK client priced like the first real long video (run 34a0f272, 2026-12-21). Writing steps answer with
    STEP_TOKENS-sized usage (the measured sizes); a request whose prompt has a cache-marked prefix reads it after
    the first one wrote it (claude_ai.PREFIX_CACHE_TOKENS of its input). Judge calls answer from a scripted policy:
    the first writes the judge prefix (its real size, ~2.5 characters a token), later ones read it; a compare writes
    judge.COMPARE_TOKENS, the review judge.REVIEW_TOKENS. The served model is the requested one."""

    def __init__(self, test):
        self.test, self.requests, self.judge_calls, self.written = test, [], 0, set()
        self.judge_written = False
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def with_options(self, **options):
        return self

    def create(self, **body):
        self.requests.append(body)
        model, effort = body['model'], body['output_config']['effort']
        schema = body['output_config']['format']['schema']
        content = body['messages'][0]['content']
        blocks = content if isinstance(content, list) else [{'type': 'text', 'text': content}]
        prompt = ''.join(block['text'] for block in blocks)
        if 'candidates' in schema['properties']:
            self.judge_calls += 1
            text = json.dumps(self.test.judge_answer(prompt))
            prefix = int(sum(len(block['text']) for block in body['system']) / judge.PREFIX_CHARS_PER_TOKEN)
            tokens_in, tokens_out = judge.COMPARE_TOKENS
            if 'TASK\nReview' in prompt:
                tokens_in, tokens_out = judge.REVIEW_TOKENS[0] + 210 * self.test.minutes, judge.REVIEW_TOKENS[1]
            read = written = 0
            if any(block.get('cache_control') for block in body['system']):
                read, written = (prefix, 0) if self.judge_written else (0, prefix)
                self.judge_written = True
            else:
                tokens_in += prefix  # sent without the cache mark: the prefix is plain input
            usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out,
                                    cache_read_input_tokens=read, cache_creation_input_tokens=written)
        else:
            step = prompt.rsplit('STEP:', 1)[1]
            tokens_in, tokens_out = claude_ai.STEP_TOKENS[step]
            tokens_out *= claude_ai.EFFORT_OUTPUT_SCALE[effort]
            if model.startswith('claude-fable'):
                tokens_out *= claude_ai.FABLE_THINKING_SCALE
            read = written = 0
            if blocks[0].get('cache_control'):
                key = (model, effort, blocks[0]['text'])
                cached = claude_ai.PREFIX_CACHE_TOKENS[step]
                read, written = (cached, 0) if key in self.written else (0, cached)
                self.written.add(key)
                tokens_in -= cached
            text = '{"ok": true}'
            usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=int(tokens_out),
                                    cache_read_input_tokens=read, cache_creation_input_tokens=written)
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=text)], stop_reason='end_turn',
                               usage=usage, model=model)


# The outline every chapter-sized call of one video starts with (longform.fear_chapter_prompt): the cached prefix.
SIM_PLAN = '<video_plan>\n' + json.dumps({'title': 'T', 'chapters': ['beat ' * 60] * 7}) + '\n</video_plan>\n'


class WholeVideoBudgetTests(JudgeTestCase):
    """Drive one fear long video the way autopilot does (with the hooks this guard asks for: Guard.opening_count
    before the openings, engine.upgrade wired by Judge), with close margins and failed bars everywhere so every
    optional step asks for money, at the token sizes of the first real run. The total must stay under the $2.00
    hard cap, and the package, the fact check and gate 1 must always run."""

    def judge_answer(self, prompt):
        if 'TASK\nReview' in prompt:
            chapter_r = judge.rubric('fear', 'chapter')
            return empty_answer(candidates=[dict(scored(judge.rubric('fear', 'script'), 4), label='S')],
                                chapters=[dict(scored(chapter_r, 3), chapter=n, problem='p', fix='f')
                                          for n in range(1, 4)], rewrite=[2, 3], title='T1')
        stage = 'chapter' if 'same chapter' in prompt else ('opening' if 'Score each opening' in prompt else 'pitch')
        r = judge.rubric('fear', stage)
        self.rounds[stage] = self.rounds.get(stage, 0) + 1
        weak = self.weak_rounds and self.rounds[stage] <= (2 if stage != 'chapter' else 0)  # below the bar
        entries = []
        for i, (label, _) in enumerate(presented(prompt)):
            value = 3 if weak else ({'hook': 5} if i == 0 else 4)  # within 8 points: asks for a swap
            entries.append(dict(scored(r, value), label=label))
        return empty_answer(candidates=entries, note='lacks')

    def run_video(self, minutes, soft=None, fast=False, weak=True, routes=None, legacy=False):
        """One video. legacy: autopilot as it is before the opening_count hook (always 2 openings, then gate 2)."""
        self.rounds, self.weak_rounds, self.minutes = {}, weak, minutes
        # A tight purse makes the guard choose; what a video may really cost today is the last test of this class.
        env = {'CLAUDE_RUN_BUDGET': str(soft or self.CAPS[0]), 'CLAUDE_RUN_HARD_CAP': str(self.CAPS[1])}
        env.update(routes or {})
        if fast:
            env['JUDGE_FAST'] = '1'
        sdk = SimSDK(self)
        # At 20 minutes the playbook block is short (youtuber.writer.LIGHT_MINUTES): about 1,000 tokens, none in the plan.
        light = minutes >= 20
        steps = {'plan': (9000, 17700), 'opening': (8280, 5100), 'chapter': (8045, 4250), 'wrapup': (7050, 1900)}
        with patch.dict(os.environ, env), patch.object(claude_ai, '_sdk_client', return_value=sdk), \
                patch.dict(claude_ai.STEP_TOKENS, steps if light else {}), \
                patch.dict(claude_ai.PREFIX_CACHE_TOKENS, dict.fromkeys(claude_ai.CACHED_STEPS, 6000) if light else {}), \
                patch.object(claude_ai, '_fast_rejected', set()):
            engine = claude_ai.ClaudeEngine(max_parallel=2, kind='long')
            jdg = judge.Judge(engine, 'fear', {'case_file': 'case ' * 2400, 'recent_titles': ['Older | title'] * 20},
                              minutes=minutes, rng=random.Random(minutes))
            engine.ahead = jdg.guard.ahead  # as autopilot._long_script sets it

            def write(step, **kw):
                prompt = (SIM_PLAN if step in claude_ai.CACHED_STEPS else '') + f'STEP:{step}'
                return engine.ask_json('s', prompt, {'type': 'object', 'properties': {}},
                                       effort='medium', step=step, **kw)
            write('pitch')
            gate1 = jdg.pitches([pitch(0), pitch(1), pitch(2)])
            if gate1.status != 'pick' and jdg.allow('pitch_retry'):
                write('pitch')
                gate1 = jdg.pitches([pitch(3), pitch(4), pitch(5), pitch(gate1.best or 0)], retry=True)
            write('plan')
            count = judge.OPENINGS if legacy else jdg.guard.opening_count()  # gate 2 first: the writer's price
            model = jdg.opening_writer()                                     # then depends on the real count
            extra = {'model': model} if model else {}
            for _ in range(count):
                write('opening', **extra)
            gate2 = None
            if count > 1:
                gate2 = jdg.openings([{'segments': [{'say': 'CAND0'}]}, {'segments': [{'say': 'CAND1'}]}])
                if gate2.status != 'pick' and jdg.allow('opening_retry'):
                    write('opening', **extra)
                    gate2 = jdg.openings([{'segments': [{'say': 'CAND2'}]}, {'segments': [{'say': 'CAND1'}]}],
                                         retry=True)
            body = judge.BODY_CHAPTERS[minutes]
            for number in range(body):  # chapter 1 is the opening, the last the wrap-up
                write('chapter', label=f'Long video chapter {number + 2}')
            write('wrapup')
            write('package')  # the title candidates come before the review (autopilot._review)
            chapters = [f'Chapter {i} text.' for i in range(body + 2)]
            review = jdg.review({'title': 'T'}, chapters, titles=['One', 'Two'],
                                weakest_first=list(range(body + 2)))
            for index in jdg.rewrites_allowed(review.weak):
                write('chapter', label=f'Long video chapter {index + 1} rewrite')
                jdg.ab({'text': 'CAND0 old'}, {'text': 'CAND1 new'}, number=index + 1)
            write('factcheck')  # mandatory: the guard kept its room
        total = engine.budget.spent + jdg.underbooked()
        return engine, jdg, gate1, gate2, review, total

    CAPS = (1.5, 2.0)

    # Today's route table, and the one PLAN 11.3 asks the owner to approve (plan on Opus, Fable openings at medium).
    ROUTE_SETS = {'today': {}, 'plan_11_3': {'CLAUDE_ROUTE_PLAN': 'default', 'CLAUDE_ROUTE_OPENING': ':medium'}}

    def assert_video(self, engine, jdg, gate1, total):
        self.assertLessEqual(total, self.CAPS[1])
        self.assertGreater(total, 1.0)
        steps = [c.get('step') for c in engine.calls]
        self.assertEqual((steps.count('package'), steps.count('factcheck')), (1, 1))  # always, never refused
        self.assertNotIn(gate1.status, ('cut', 'substituted', 'declined', 'error'))  # gate 1 always runs
        self.assertTrue(gate1.served and all(model == FABLE for model in gate1.served))
        self.assertTrue(all(c['model'] == FABLE for c in engine.calls if c.get('step') == 'judge'))
        self.assertTrue(set(jdg.guard.allowed).isdisjoint(jdg.guard.forced))
        self.assertTrue(set(jdg.guard.cut) <= set(judge.CUT_ORDER))
        self.assertEqual(engine.summary()['by_step']['judge']['fallbacks'], 0)
        json.dumps(jdg.summary())

    def test_every_length_stays_under_two_dollars_with_package_fact_check_and_gate_1(self):
        for minutes, soft, weak, routes in itertools.product((10, 15, 20), (None, 1.85, 2.0), (True, False),
                                                             self.ROUTE_SETS):
            with self.subTest(minutes=minutes, soft=soft, weak=weak, routes=routes):
                engine, jdg, gate1, gate2, review, total = self.run_video(minutes, soft, weak=weak,
                                                                          routes=self.ROUTE_SETS[routes])
                self.assert_video(engine, jdg, gate1, total)
                if gate2 is not None:
                    self.assertNotIn(gate2.status, ('substituted', 'declined', 'error'))
                if minutes == 20:
                    self.assertIn('swap', jdg.guard.forced)
                if not weak:
                    self.assertEqual(gate1.status, 'pick')

    def test_ten_minutes_keeps_a_second_judge_gate_and_reads_the_chapter_prefix_from_the_cache(self):
        engine, jdg, gate1, gate2, review, total = self.run_video(10, weak=False)
        self.assert_video(engine, jdg, gate1, total)
        self.assertTrue(gate2 is not None or review.status == 'ok', 'gate 2 or gate 3 fits at 10 minutes')
        writing = [c for c in engine.calls if c.get('step') in claude_ai.CACHED_STEPS]
        self.assertEqual(sum(1 for c in writing if c['cache_creation_input_tokens']), 1)  # one writer
        self.assertTrue(all(c['cache_read_input_tokens'] for c in writing[1:]))

    def test_without_the_opening_count_hook_the_package_and_fact_check_still_run(self):
        # A caller that ignores opening_count writes 2 openings whatever the guard decides; the guard prices them both.
        # At 20 minutes the second opening does not fit with gate 1, the package and the fact check: there the
        # opening_count hook is needed (test_every_length_stays_under_two_dollars_with_package_fact_check_and_gate_1).
        for minutes in (10, 15):
            with self.subTest(minutes=minutes):
                engine, jdg, gate1, gate2, review, total = self.run_video(minutes, legacy=True)
                self.assert_video(engine, jdg, gate1, total)
                self.assertEqual([c.get('step') for c in engine.calls].count('opening'), 2)

    def test_a_topic_is_only_changed_when_a_whole_second_script_fits(self):
        """autopilot asks Guard.can_restart after gate 1: a switch that is allowed always ends with the package and the
        fact check paid under the cap; at $2 no length has that room, and with more money it is allowed."""
        for minutes, hard in itertools.product((10, 15, 20), (2.0, 3.0)):
            with self.subTest(minutes=minutes, hard=hard):
                self.rounds, self.weak_rounds, self.minutes = {}, True, minutes
                env = {'CLAUDE_RUN_HARD_CAP': str(hard)}
                with patch.dict(os.environ, env), patch.object(claude_ai, '_sdk_client', return_value=SimSDK(self)), \
                        patch.object(claude_ai, '_fast_rejected', set()):
                    engine = claude_ai.ClaudeEngine(max_parallel=2, kind='long')

                    def write(step, **kw):
                        prompt = (SIM_PLAN if step in claude_ai.CACHED_STEPS else '') + f'STEP:{step}'
                        return engine.ask_json('s', prompt, {'type': 'object', 'properties': {}}, effort='medium',
                                               step=step, **kw)

                    def script_judge(case):
                        jdg = judge.Judge(engine, 'fear', {'case_file': case * 2400}, minutes=minutes,
                                          rng=random.Random(minutes))
                        engine.ahead = jdg.guard.ahead
                        return jdg

                    first = script_judge('case ')
                    write('pitch')
                    first.pitches([pitch(0), pitch(1), pitch(2)])
                    self.assertEqual(first.guard.can_restart(), hard > 2.5)
                    if not first.guard.can_restart():
                        continue
                    second = script_judge('other ')
                    self.assertIs(engine.upgrade.__self__, second.guard)  # The plan's effort: the new guard's.
                    self.assertEqual(second.guard._finished()['pitch'], 0)  # The first script's pitch is not this one's.
                    write('pitch')
                    second.pitches([pitch(0), pitch(1), pitch(2)])
                    write('plan')
                    model = (second.guard.opening_count(), second.opening_writer())[1]
                    write('opening', **({'model': model} if model else {}))
                    for number in range(judge.BODY_CHAPTERS[minutes]):
                        write('chapter', label=f'Long video chapter {number + 2}')
                    for step in ('wrapup', 'package', 'factcheck'):
                        write(step)
                self.assertLessEqual(engine.budget.spent, hard)

    def test_past_the_soft_cap_the_judges_stay_on_fable_and_under_the_hard_cap(self):
        # claude_ai.SOFT_CAP_EXEMPT: the judge step is never moved to Opus at the soft cap; only the hard cap (through
        # the guard) can stop it.
        engine, jdg, gate1, gate2, review, total = self.run_video(15, None, weak=False)
        self.assertTrue(all(c['model'] == FABLE for c in engine.calls if c.get('step') == 'judge'))
        self.assertEqual(engine.summary()['by_step']['judge']['fallbacks'], 0)
        self.assertLessEqual(total, 2.00)

    def test_the_owners_four_dollars_hold_for_every_length(self):
        self.CAPS = (claude_ai.RUN_BUDGET, claude_ai.RUN_HARD_CAP)
        self.assertEqual(self.CAPS[1], 4.0)
        for minutes in (10, 15, 20):
            with self.subTest(minutes=minutes):
                engine, jdg, gate1, gate2, review, total = self.run_video(minutes)
                self.assert_video(engine, jdg, gate1, total)

    def test_judge_fast_never_swaps_or_rewrites(self):
        engine, jdg, gate1, gate2, review, total = self.run_video(15, 1.85, fast=True)
        self.assertFalse(gate1.swapped or (gate2 is not None and gate2.swapped))
        ab_rows = [row for row in jdg.summary()['gates'] if row['gate'] == 'ab']
        self.assertEqual(ab_rows, [])
        self.assertLessEqual(total, 2.00)

    def test_the_judge_cache_is_written_once_and_read_after(self):
        engine, jdg, *_ = self.run_video(10, 1.85)
        judge_calls = [c for c in engine.calls if c.get('step') == 'judge']
        prefix = jdg.guard.prefix_tokens
        self.assertEqual(judge_calls[0]['cache_creation_input_tokens'], prefix)
        self.assertTrue(all(c['cache_read_input_tokens'] == prefix for c in judge_calls[1:]))
        self.assertAlmostEqual(jdg.underbooked(), prefix * 8 * 0.75 / 1e6)


if __name__ == '__main__':
    unittest.main()
