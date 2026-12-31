"""market.score (DESIGN section 2-5 and 12): pure scoring, guardrails, shape choices and the reason line.

No network, no files, no clock: every function is pure. The YouTube gap fixtures are the 0-1 scores the probe
topics produce (what ytcache.json may store), never raw view numbers.
"""
from __future__ import annotations

import ast
import itertools
from datetime import timedelta
import math
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market import score  # noqa: E402
from market.score import (ANGLES, BONUS, RECORD_ANGLE, RECORD_WORDS, SERIES, WEIGHTS, arm_multiplier,  # noqa: E402
                          choose_angle, choose_minutes, combine, explore_due, fear_share, guard_ok, own_part,
                          rank_titles, reason_line, score_idea, series_of, spearman, title_tips, yt_part)

# The probe topics' gap scores (scan.gap_scores shape), worked out from probe/raw.json.
DYATLOV = {'demand_yt': 1.0, 'room': 1.0, 'crowd': 0.65, 'saturated': False, 'fad': False}
MARY = {'demand_yt': 0.94, 'room': 0.6, 'crowd': 0.15, 'saturated': False, 'fad': False}
FLANNAN = {'demand_yt': 0.31, 'room': 0.4, 'crowd': 0.05, 'saturated': True, 'fad': False}
KENTUCKY = {'demand_yt': 0.15, 'room': 0.0, 'crowd': 0.2, 'saturated': True, 'fad': True}


def row(**fields) -> dict:
    """A checked fear idea as the bank holds it."""
    base = {'id': 'a1b2c3d4e5f6', 'topic': 'Mary Celeste', 'angle': 'The crew left a sound ship',
            'pillar': 'disappearances', 'format': 'disappearance', 'genre': 'fear', 'score': 70, 'doc': 0.9,
            'thin': False, 'year': 1872, 'about': 'A ship found adrift with no crew', 'hook_promise': '',
            'sensitive': False, 'close_to': '', 'evidence': {'wiki': {'median': 35_000, 'spike': False}}}
    base.update(fields)
    return base


def explainer(**fields) -> dict:
    base = {'id': 'b1b2c3d4e5f6', 'topic': 'Tunguska event', 'angle': 'A forest flattened by nothing',
            'pillar': 'space', 'format': 'how_it_works', 'genre': 'explainer', 'score': 60, 'sensitive': False,
            'close_to': '', 'evidence': {}}
    base.update(fields)
    return base


class Combine(unittest.TestCase):
    def test_all_parts_weighted_mean(self):
        self.assertAlmostEqual(combine({'bank': 1, 'yt': 0, 'own': 0}), 0.45)
        self.assertAlmostEqual(combine({'bank': 0, 'yt': 1, 'own': 0}), 0.35)
        self.assertAlmostEqual(combine({'bank': 0, 'yt': 0, 'own': 1}), 0.20)
        self.assertAlmostEqual(combine({'bank': .5, 'yt': .5, 'own': .5}), 0.5)

    def test_missing_parts_renormalise(self):
        self.assertAlmostEqual(combine({'bank': .8}), .8)
        self.assertAlmostEqual(combine({'bank': .8, 'yt': None, 'own': None}), .8)
        self.assertAlmostEqual(combine({'bank': 1.0, 'yt': 0.0}), .45 / .80)
        self.assertAlmostEqual(combine({'yt': .6, 'own': .3}), (.35 * .6 + .2 * .3) / .55)

    def test_nothing_present_is_zero(self):
        self.assertEqual(combine({}), 0.0)
        self.assertEqual(combine({'bank': None, 'yt': float('nan')}), 0.0)
        self.assertEqual(combine(None), 0.0)

    def test_stays_in_range_and_ignores_junk(self):
        self.assertEqual(combine({'bank': 7, 'yt': 3}), 1.0)
        self.assertEqual(combine({'bank': -4}), 0.0)
        self.assertAlmostEqual(combine({'bank': .5, 'L': 9, 'bonus': 1, 'bonuses': ['promo']}), .5)
        self.assertAlmostEqual(combine({'bank': .5, 'yt': True}), .5)   # A bool is not a score.
        for values in itertools.product((0, .3, .7, 1, None), repeat=3):
            value = combine(dict(zip(('bank', 'yt', 'own'), values)))
            self.assertTrue(0 <= value <= 1, values)

    def test_rises_with_each_part(self):
        base = {'bank': .4, 'yt': .4, 'own': .4}
        for name in WEIGHTS:
            self.assertGreater(combine({**base, name: .9}), combine(base), name)

    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)
        self.assertEqual(set(BONUS), {'promo', 'series', 'spike', 'anniversary'})


class YoutubePart(unittest.TestCase):
    def test_probe_calibration(self):
        self.assertGreaterEqual(yt_part(DYATLOV), 0.85)
        self.assertAlmostEqual(yt_part(DYATLOV), 0.90, delta=0.01)
        self.assertTrue(0.75 <= yt_part(MARY) <= 0.85)
        self.assertLessEqual(yt_part(FLANNAN), 0.30)
        self.assertAlmostEqual(yt_part(FLANNAN), 0.26, delta=0.01)

    def test_saturation_multiplies_by_point_six(self):
        clear = yt_part({**FLANNAN, 'saturated': False})
        self.assertAlmostEqual(yt_part(FLANNAN), clear * 0.6)

    def test_missing_scan_is_none(self):
        self.assertIsNone(yt_part(None))
        self.assertIsNone(yt_part({}))
        self.assertIsNone(yt_part({'demand_yt': .5, 'room': .5}))
        self.assertIsNone(yt_part('junk'))

    def test_range(self):
        self.assertEqual(yt_part({'demand_yt': 9, 'room': 9, 'crowd': -3}), 1.0)
        self.assertEqual(yt_part({'demand_yt': 0, 'room': 0, 'crowd': 1}), 0.0)

    def test_crowd_lowers_it(self):
        self.assertGreater(yt_part({**MARY, 'crowd': 0}), yt_part({**MARY, 'crowd': 1}))


class OwnAndArms(unittest.TestCase):
    def test_own_needs_three(self):
        self.assertIsNone(own_part([]))
        self.assertIsNone(own_part([1.0, 2.0]))
        self.assertIsNone(own_part(None))
        self.assertAlmostEqual(own_part([0, 0, 0]), 0.5)
        self.assertAlmostEqual(own_part([2, 2, 2]), 1.0)
        self.assertAlmostEqual(own_part([-2, -2, -2]), 0.0)
        self.assertAlmostEqual(own_part([-2, 1, 2]), 0.75)        # The median, not the mean.

    def test_arm_is_one_with_no_data(self):
        self.assertEqual(arm_multiplier([]), 1.0)
        self.assertEqual(arm_multiplier(None), 1.0)
        self.assertEqual(arm_multiplier(['x', float('nan')]), 1.0)

    def test_one_outcome_moves_it_little(self):
        for reward in (-2, -1, 0.5, 2):
            self.assertLessEqual(abs(arm_multiplier([reward]) - 1), 0.075 + 1e-9)
            self.assertLessEqual(abs(arm_multiplier([reward]) - 1), 0.1)

    def test_saturates_in_bounds(self):
        for n in (3, 10, 100, 1000):
            self.assertTrue(0.7 <= arm_multiplier([2] * n) <= 1.3)
            self.assertTrue(0.7 <= arm_multiplier([-2] * n) <= 1.3)
        self.assertGreater(arm_multiplier([2] * 1000), 1.28)
        self.assertLess(arm_multiplier([-2] * 1000), 0.72)

    def test_shrinkage_grows_with_n(self):
        values = [arm_multiplier([1.0] * n) for n in range(1, 8)]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(arm_multiplier([1, 1, 1]), 1 + 0.3 * math.tanh(1) * 0.5)


class ScoreIdea(unittest.TestCase):
    def test_bank_only(self):
        final, market, parts = score_idea(row(score=70), None, {}, {'kind': 'long'})
        self.assertAlmostEqual(final, 0.7)
        self.assertAlmostEqual(market, 0.7)
        self.assertEqual(parts['bank'], 0.7)
        self.assertIsNone(parts['yt'])
        self.assertIsNone(parts['own'])
        self.assertEqual(parts['L'], 1.0)

    def test_bank_and_youtube(self):
        final, market, parts = score_idea(row(score=80), MARY, {}, {})
        expected = (0.45 * 0.8 + 0.35 * yt_part(MARY)) / 0.8
        self.assertAlmostEqual(final, expected, places=3)
        self.assertAlmostEqual(market, expected, places=3)

    def test_own_rewards_from_own_channel_shape(self):
        rewards = {('pillar', 'disappearances', 'long'): [1.5, 1.5, 1.5, 1.5],
                   ('pillar', 'disappearances', 'shorts'): [-2, -2, -2]}
        final, market, parts = score_idea(row(score=60), None, rewards, {'kind': 'long'})
        self.assertIsNotNone(parts['own'])
        self.assertGreater(parts['L'], 1.0)
        self.assertGreater(final, market)
        self.assertEqual(parts['n_own'], 4)
        short_final, _, short_parts = score_idea(row(score=60), None, rewards, {'kind': 'shorts'})
        self.assertLess(short_parts['L'], 1.0)
        self.assertLess(short_final, final)

    def test_rewards_as_plain_list(self):
        _, _, parts = score_idea(row(), None, [1, 1, 1], {})
        self.assertEqual(parts['n_own'], 3)

    def test_explainer_uses_explore_arm(self):
        rewards = {('pillar', 'explore', 'long'): [2, 2, 2]}
        _, _, parts = score_idea(explainer(), None, rewards, {})
        self.assertEqual(parts['n_own'], 3)

    def test_market_only_ignores_learning_and_own_bonuses(self):
        rewards = {('pillar', 'disappearances', 'long'): [-2] * 6}
        flags = {'promo': True, 'series': True, 'anniversary': True}
        final, market, parts = score_idea(row(score=50), MARY, rewards, flags)
        plain = combine({'bank': 0.5, 'yt': yt_part(MARY)})
        self.assertAlmostEqual(market, plain + BONUS['anniversary'], places=3)
        self.assertEqual(parts['bonuses'], ['promo', 'series', 'anniversary'])
        self.assertAlmostEqual(parts['bonus'], 0.23)

    def test_bonuses_add_and_clamp(self):
        base, _, _ = score_idea(row(score=50), None, {}, {})
        spiked, _, parts = score_idea(row(score=50), None, {}, {'spike': True})
        self.assertAlmostEqual(spiked - base, 0.05, places=4)
        top, _, _ = score_idea(row(score=100), None, {}, {name: True for name in BONUS})
        self.assertEqual(top, 1.0)

    def test_bank_spike_counts_once(self):
        spiky = row(score=50, evidence={'wiki': {'median': 900, 'spike': True}})
        a, _, parts = score_idea(spiky, None, {}, {})
        b, _, parts_b = score_idea(spiky, None, {}, {'spike': True})
        self.assertEqual(parts['bonuses'], [])          # a bank spike of unknown age is not news on its own
        self.assertEqual(parts_b['bonuses'], ['spike'])
        self.assertAlmostEqual(a, 0.50)
        self.assertAlmostEqual(b, 0.55)

    def test_bank_spike_is_news_only_when_its_month_is_recent(self):
        from datetime import date
        today = date(2026, 12, 20)
        old = row(evidence={'wiki': {'median': 900, 'spike': True}})
        self.assertFalse(score.wiki_spike(old, today))
        self.assertFalse(score.wiki_spike(old))
        for month, recent in ((12, True), (11, True), (10, False), (1, False)):
            spiky = row(evidence={'wiki': {'median': 900, 'spike': True, 'spike_month': month}})
            self.assertEqual(score.wiki_spike(spiky, today), recent, month)
        january = row(evidence={'wiki': {'median': 900, 'spike': True, 'spike_month': 12}})
        self.assertTrue(score.wiki_spike(january, date(2027, 1, 5)))

    def test_flannan_scores_below_mary(self):
        flannan, _, _ = score_idea(row(topic='Flannan Isles Lighthouse', score=55), FLANNAN, {}, {})
        mary, _, _ = score_idea(row(score=70), MARY, {}, {})
        dyatlov, _, _ = score_idea(row(topic='Dyatlov Pass incident', score=80), DYATLOV, {}, {})
        self.assertLess(flannan, mary)
        self.assertLess(mary, dyatlov)

    def test_final_in_range(self):
        for bank, gap, rew in itertools.product((0, 40, 100), (None, FLANNAN, DYATLOV), ([], [-2] * 9, [2] * 9)):
            final, market, _ = score_idea(row(score=bank), gap, rew, {})
            self.assertTrue(0 <= final <= 1 and 0 <= market <= 1)

    def test_anniversary_rule(self):
        self.assertTrue(score.anniversary_ok(100, 20))
        self.assertTrue(score.anniversary_ok(75, 10))
        self.assertTrue(score.anniversary_ok(150, 40))
        self.assertFalse(score.anniversary_ok(50, 20))      # Under 75 years old.
        self.assertFalse(score.anniversary_ok(100, 9))
        self.assertFalse(score.anniversary_ok(100, 41))
        self.assertFalse(score.anniversary_ok(90, 20))      # Not a round one.


class Guardrails(unittest.TestCase):
    def test_clean_pick_passes(self):
        self.assertEqual(guard_ok(row(), [], []), '')

    def test_no_same_pillar_as_last_long(self):
        recent = [{'pillar': 'disappearances', 'kind': 'long', 'series': 'Vanished Without a Trace'},
                  {'pillar': 'legends and cryptids', 'kind': 'shorts', 'series': 'Legends Explained'}]
        self.assertIn('same pillar', guard_ok(row(), recent, ['disappearances']))
        recent[0]['pillar'] = 'unsolved murders'
        self.assertEqual(guard_ok(row(), recent, ['unsolved murders']), '')

    def test_pillar_rule_is_for_long_slots(self):
        recent = [{'pillar': 'disappearances', 'kind': 'long', 'series': 'x'}]
        self.assertEqual(guard_ok(row(), recent, ['disappearances'], kind='shorts'), '')

    def test_pillar_not_over_a_third_of_last_ten(self):
        ten = ['disappearances'] * 4 + ['unsolved murders'] * 3 + ['legends and cryptids'] * 3
        self.assertIn('third', guard_ok(row(), [], ten))
        ten = ['disappearances'] * 3 + ['unsolved murders'] * 4 + ['legends and cryptids'] * 3
        self.assertEqual(guard_ok(row(), [], ten), '')
        self.assertIn('third', guard_ok(row(), [], ['Disappearances', 'disappearances']))
        self.assertEqual(guard_ok(row(), [], ['disappearances']), '')
        # Only the last 10 count.
        self.assertEqual(guard_ok(row(), [], ['disappearances'] * 5 + ['x', 'y', 'z'] * 3 + ['w']), '')

    def test_the_window_after_this_video_holds_no_pillar_over_a_third(self):
        # Review 1: with 3 of the last 10 in a pillar a 4th was allowed, so the next window held 4 of 10.
        last10 = ['hauntings and haunted places'] + ['disappearances'] * 3 + ['hauntings and haunted places'] * 6
        self.assertIn('third', guard_ok(row(), [], last10, kind='shorts'))
        # The oldest one drops out of the window, so this one still leaves 3 of 10.
        last10 = ['disappearances'] * 3 + ['hauntings and haunted places'] * 7
        self.assertEqual(guard_ok(row(), [], last10, kind='shorts'), '')
        last10 = ['x', 'disappearances'] + ['legends and cryptids'] * 5 + ['disappearances'] * 2 + ['y']
        self.assertIn('third', guard_ok(row(), [], last10, kind='shorts'))

    def test_at_most_two_of_a_series_in_a_row(self):
        name = 'Vanished Without a Trace'
        recent = [{'pillar': 'p1', 'kind': 'long', 'series': name}, {'pillar': 'p2', 'kind': 'long', 'series': name}]
        self.assertIn('series', guard_ok(row(pillar='odd pillar', format='disappearance'), recent, []))
        self.assertEqual(guard_ok(row(), recent[-1:], []).count('series'), 0)

    def test_fad_never_long(self):
        self.assertIn('fad', guard_ok(row(), [], [], fad=True))
        self.assertIn('fad', guard_ok(row(fad=True), [], []))
        self.assertEqual(guard_ok(row(fad=True), [], [], kind='shorts'), '')

    def test_sensitive_needs_a_click(self):
        self.assertIn('sensitive', guard_ok(row(sensitive=True), [], []))
        self.assertEqual(guard_ok(row(sensitive=True), [], [], auto=False), '')

    def test_near_duplicate_skipped(self):
        self.assertIn('close', guard_ok(row(close_to='The Mary Celeste mystery'), [], []))

    def test_explainer_after_explainer_long(self):
        recent = [{'pillar': 'space', 'genre': 'explainer', 'kind': 'long', 'series': 'Strange Science'}]
        self.assertIn('same pillar', guard_ok(explainer(), recent, []))
        self.assertEqual(guard_ok(row(), recent, []), '')


class Minutes(unittest.TestCase):
    def test_fifteen_until_five_long(self):
        for count in range(5):
            self.assertEqual(choose_minutes(row(doc=1.0), DYATLOV, count, {}), 15)

    def test_twenty_with_doc_and_demand(self):
        self.assertEqual(choose_minutes(row(doc=0.85), DYATLOV, 5, {}), 20)
        self.assertEqual(choose_minutes(row(doc=0.85), {**DYATLOV, 'demand_yt': 0.4}, 5, {}), 15)
        self.assertEqual(choose_minutes(row(doc=0.7), DYATLOV, 5, {}), 15)

    def test_twenty_without_scan_needs_wiki_readers(self):
        self.assertEqual(choose_minutes(row(doc=0.9, evidence={'wiki': {'median': 31_000}}), None, 6, {}), 20)
        self.assertEqual(choose_minutes(row(doc=0.9, evidence={'wiki': {'median': 20_000}}), None, 6, {}), 15)
        self.assertEqual(choose_minutes(row(doc=0.9, evidence={}), None, 6, {}), 15)

    def test_ten_when_thin_or_weak_doc(self):
        self.assertEqual(choose_minutes(row(doc=0.4), DYATLOV, 9, {}), 10)
        self.assertEqual(choose_minutes(row(thin=True, doc=0.9), DYATLOV, 9, {}), 10)
        self.assertEqual(choose_minutes(row(doc=None), DYATLOV, 9, {}), 10)
        self.assertEqual(choose_minutes(row(doc=0.4), DYATLOV, 0, {}), 10)   # 15 is a cap, not a floor.

    def test_best_arm_once_each_bucket_has_three(self):
        arms = {('minutes', 10): [1.5] * 3, ('minutes', 15): [0.0] * 3, ('minutes', 20): [-1.0] * 3}
        self.assertEqual(choose_minutes(row(doc=0.9), DYATLOV, 8, arms), 10)
        arms = {10: [-1] * 3, 15: [0.2] * 4, 20: [1.0] * 3}
        self.assertEqual(choose_minutes(row(doc=0.6), None, 8, arms), 20)
        # Until all three buckets have 3 outcomes, the rules decide.
        arms = {10: [2] * 3, 15: [0] * 3, 20: [0] * 2}
        self.assertEqual(choose_minutes(row(doc=0.9), DYATLOV, 8, arms), 20)

    def test_arm_tie_prefers_fifteen(self):
        arms = {10: [0] * 3, 15: [0] * 3, 20: [0] * 3}
        self.assertEqual(choose_minutes(row(doc=0.9), DYATLOV, 8, arms), 15)

    def test_learning_waits_for_the_cap(self):
        arms = {10: [2] * 3, 15: [-2] * 3, 20: [2] * 3}
        self.assertEqual(choose_minutes(row(doc=0.9), DYATLOV, 4, arms), 15)


class Angles(unittest.TestCase):
    def test_every_format_list_is_short_and_known(self):
        for name, angles in ANGLES.items():
            self.assertTrue(1 <= len(angles) <= 6, name)
            self.assertEqual(len(angles), len(set(angles)), name)

    def test_untried_first_in_list_order(self):
        idea = row(format='unsolved_case')
        self.assertEqual(choose_angle(idea, {}, {}), 'nobody knows')
        self.assertEqual(choose_angle(idea, {}, {'nobody knows': 1}), 'what really happened')
        self.assertEqual(choose_angle(idea, {}, {'nobody knows': 2, 'what really happened': 1}), 'what really happened')
        self.assertEqual(choose_angle(idea, {}, {('angle', 'nobody knows'): 3}), 'what really happened')

    def test_best_arm_after_tries(self):
        idea = row(format='legend_origin')
        uses = {'the truth behind': 2, 'the legend of': 3}
        rewards = {'the truth behind': [-1, -0.5], 'the legend of': [1, 1, 0.5]}
        self.assertEqual(choose_angle(idea, rewards, uses), 'the legend of')
        rewards = {('angle', 'the truth behind'): [2, 2], ('angle', 'the legend of'): [-1, -1, -1]}
        self.assertEqual(choose_angle(idea, rewards, uses), 'the truth behind')

    def test_always_from_the_format_list(self):
        for fmt in list(ANGLES) + ['what_happens_if', 'myth_vs_truth', 'nonsense']:
            for genre in ('fear', 'explainer'):
                idea = row(format=fmt, genre=genre, about='an old film reel and a tape')
                uses = {}
                for _ in range(12):
                    angle = choose_angle(idea, {}, uses)
                    allowed = score.angles_for(idea)
                    self.assertIn(angle, allowed)
                    if genre == 'fear' and fmt in ANGLES and fmt != 'explainer':
                        self.assertIn(angle, ANGLES[fmt])
                    if genre == 'explainer':
                        self.assertIn(angle, ANGLES['explainer'])
                    uses[angle] = uses.get(angle, 0) + 1

    def test_record_angle_needs_record_words(self):
        plain = row(format='recording_or_letter', about='A note left on a table', angle='', hook_promise='')
        for uses in ({}, {'nobody knows': 5, 'what really happened': 5}):
            self.assertNotEqual(choose_angle(plain, {}, uses), RECORD_ANGLE)
        self.assertNotIn(RECORD_ANGLE, score.angles_for(plain))
        for words in ('A pirate broadcast cut into the news', 'The last photograph of the crew',
                      'A tape recording from the cabin', 'A strange radio signal', 'Filmed on a home camera'):
            taped = row(format='recording_or_letter', about=words)
            self.assertEqual(choose_angle(taped, {}, {}), RECORD_ANGLE, words)
        self.assertTrue(RECORD_WORDS.search('the recordings'))
        self.assertFalse(RECORD_WORDS.search('a record number of visitors'))
        self.assertFalse(RECORD_WORDS.search('photogenic tapestry'))


class Series(unittest.TestCase):
    def test_one_per_pillar_and_explore(self):
        import topicbank
        self.assertEqual(set(SERIES) - {score.EXPLORE}, set(topicbank.FEAR_PILLARS))
        self.assertEqual(len(set(SERIES.values())), 7)
        self.assertEqual(series_of(row(pillar='disappearances'), 'fear'), 'Vanished Without a Trace')
        self.assertEqual(series_of(row(pillar='Hauntings and haunted places'), 'fear'), 'Haunted Places')
        self.assertEqual(series_of(explainer(), 'explainer'), 'Strange Science')

    def test_unknown_pillar_uses_format(self):
        self.assertEqual(series_of(row(pillar='ships', format='haunted_place'), 'fear'), 'Haunted Places')
        self.assertEqual(series_of(row(pillar='', format='unsolved_case'), 'fear'), 'Unexplained Deaths')

    def test_angles_cover_every_fear_format(self):
        import topicbank
        self.assertEqual(score.FEAR_FORMATS, set(topicbank.FEAR_FORMATS))


class ExploreShare(unittest.TestCase):
    def test_every_fifth_long_at_point_eight(self):
        due = [n for n in range(1, 21) if explore_due(n, 0.8)]
        self.assertEqual(due, [5, 10, 15, 20])
        self.assertFalse(explore_due(0, 0.8))

    def test_other_shares(self):
        self.assertEqual([n for n in range(1, 21) if explore_due(n, 0.9)], [10, 20])
        self.assertEqual([n for n in range(1, 7) if explore_due(n, 0.6)], [3, 6])   # never over 1 - floor
        self.assertEqual([n for n in range(1, 21) if explore_due(n, 0.99)], [10, 20])   # Capped at 0.9.

    def test_explore_never_takes_more_than_one_minus_the_share(self):
        # Review: round(2.5) == 2 made every 2nd long an explainer at the 0.6 floor (50% > 40%).
        for share in (0.6, 0.61, 0.65, 0.67, 0.7, 0.75, 0.8, 0.85, 0.9):
            explore = sum(explore_due(n, share) for n in range(1, 101))
            self.assertLessEqual(explore, round(100 * (1 - share)) + 1e-9, share)
        self.assertLessEqual(sum(explore_due(n, fear_share({('genre', 'fear'): [-1] * 6,
                                                             ('genre', 'explainer'): [1.5] * 6}, 12))
                                 for n in range(1, 101)), 40)

    def test_share_starts_at_point_eight(self):
        self.assertEqual(fear_share({}, 0), 0.8)
        self.assertEqual(fear_share({'fear': [2] * 9, 'explainer': [-2] * 9}, 9), 0.8)

    def test_share_bounds(self):
        self.assertEqual(fear_share({'fear': [2] * 50, 'explainer': [-2] * 50}, 60), 0.9)
        self.assertEqual(fear_share({'fear': [-2] * 50, 'explainer': [2] * 50}, 60), 0.6)
        self.assertEqual(fear_share({('genre', 'fear'): [-2] * 50, ('genre', 'explainer'): [2] * 50}, 60), 0.6)
        self.assertEqual(fear_share({}, 30), 0.8)
        for f, e in itertools.product(([2] * 5, [-2] * 5, [0], []), repeat=2):
            self.assertTrue(0.6 <= fear_share({'fear': f, 'explainer': e}, 20) <= 0.9)

    def test_share_mean_of_arms(self):
        table = {'fear': [[1, 1, 1], [-1, -1, -1]], 'explainer': []}
        self.assertAlmostEqual(fear_share(table, 12), 0.8, places=3)
        table = {'fear': [[1, 1, 1], [1, 1, 1]], 'explore': [[-0.2, -0.2]]}
        self.assertGreater(fear_share(table, 12), 0.8)


class Titles(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(title_tips('The Ship Nobody Explains'), [])
        self.assertTrue(any('question' in tip for tip in title_tips('What happened to the crew?')))
        self.assertTrue(any('characters' in tip for tip in title_tips('Mary Celeste: the ghost ship mystery')))
        self.assertTrue(any('words' in tip for tip in title_tips('One two three four five six')))
        self.assertTrue(any('numbers' in tip for tip in title_tips('7 Ships That Vanished')))
        self.assertEqual(title_tips('Vanished in 1872'), [])
        self.assertEqual(title_tips('The 1950s Signal'), [])
        self.assertEqual(title_tips(''), [])

    def test_rank(self):
        titles = ['What really happened to the Mary Celeste ship?', 'The Ghost Ship', 'Vanished in 1872',
                  '10 facts about the Mary Celeste', '', 'the ghost ship']
        ranked = rank_titles(titles)
        self.assertEqual(ranked[:2], ['The Ghost Ship', 'Vanished in 1872'])
        self.assertEqual(ranked[-1], 'What really happened to the Mary Celeste ship?')
        self.assertEqual(len(ranked), 4)


class Reason(unittest.TestCase):
    YT_NUMBERS = ('203678', '203,678', '74208', '74,208', '74k', '203k', '13250', '893919', '50k', '100k', '1M')

    def decision(self, **fields):
        idea = row()
        final, market, parts = score_idea(idea, MARY, {}, {})
        base = {'topic': 'Mary Celeste', 'kind': 'long', 'minutes': 15, 'series': 'Vanished Without a Trace',
                'angle': 'what really happened', 'parts': parts, 'flags': {}, 'evidence': idea['evidence'],
                'gap': dict(MARY, long_median=74_208, small_wins=3, views=203_678, subs=13_250)}
        base.update(fields)
        return base

    def test_short_and_words(self):
        line = reason_line(self.decision())
        self.assertLessEqual(len(line), 140)
        self.assertTrue(line.startswith('Mary Celeste · long 15 min · Vanished Without a Trace.'), line)
        self.assertIn('35k Wikipedia readers a month', line)
        self.assertNotIn('not checked', line)

    def test_no_youtube_numbers(self):
        for gap in (MARY, DYATLOV, FLANNAN, KENTUCKY):
            decision = self.decision(gap=dict(gap, long_median=74_208, views=203_678, subs=13_250))
            line = reason_line(decision)
            for text in self.YT_NUMBERS:
                self.assertNotIn(text, line)
            for value in (gap['demand_yt'], gap['room'], gap['crowd'], decision['parts']['yt']):
                self.assertNotIn(str(value), line)
            digits = re.findall(r'\d[\d.,]*k?', line)
            self.assertTrue(set(digits) <= {'15', '35k'}, digits)

    def test_not_checked_when_youtube_missing(self):
        _, _, parts = score_idea(row(), None, {}, {})
        line = reason_line(self.decision(parts=parts, gap=None))
        self.assertTrue(line.endswith('(not checked on YouTube today)'), line)
        self.assertLessEqual(len(line), 140)

    def test_always_fits(self):
        long_topic = 'The extraordinarily long and winding case of the ' * 6
        flags = {'promo': True, 'series': True, 'spike': True, 'anniversary': 100}
        for gap, topic in itertools.product((None, MARY), ('X', long_topic)):
            _, _, parts = score_idea(row(), gap, {}, flags)
            line = reason_line(self.decision(topic=topic, parts=parts, gap=gap, flags=flags))
            self.assertLessEqual(len(line), 140, line)
            if gap is None:
                self.assertIn('not checked on YouTube today', line)
        self.assertLessEqual(len(reason_line({})), 140)
        self.assertLessEqual(len(reason_line(None)), 140)

    def test_a_youtube_warning_outlives_the_length_cut(self):
        # Review 3: the YouTube clause went first, so saturated picks lost 'many recent videos, few hits'.
        flags = {'anniversary': 100, 'promo': True, 'series': True}
        long_name = 'Flannan Isles Lighthouse'
        _, _, parts = score_idea(row(), FLANNAN, {}, flags)
        line = reason_line(self.decision(topic=long_name, parts=parts, gap=FLANNAN, flags=flags))
        self.assertLessEqual(len(line), 140)
        self.assertIn('many recent videos, few hits', line)
        self.assertNotIn('trying', line)                    # the angle goes before the warning does

    def test_a_short_never_borrows_the_long_videos_youtube_check(self):
        _, _, parts = score_idea(row(), DYATLOV, {}, {})
        line = reason_line({'topic': 'Dyatlov Pass incident', 'kind': 'shorts', 'slot': {'kind': 'teaser'},
                            'parts': parts, 'flags': {}, 'wiki_median': 70_000})
        self.assertNotIn('YouTube', line)
        self.assertNotIn('not checked', line)
        fad = reason_line({'topic': 'Kentucky meat shower', 'kind': 'shorts', 'slot': {'kind': 'test'},
                           'parts': {'yt': None}, 'gap': KENTUCKY, 'flags': {}})
        self.assertIn('does better as a Short', fad)

    def test_shorts_and_flags(self):
        line = reason_line(self.decision(kind='shorts', slot={'kind': 'TEASER'}, flags={'spike': True}, angle=''))
        self.assertIn('teaser Short', line)
        self.assertIn('in the news', line)
        self.assertNotIn('15 min', line)
        line = reason_line(self.decision(flags={'anniversary': 100}, gap=None, angle=''))
        self.assertIn('100 years on', line)

    def test_readers_words(self):
        self.assertEqual(score.readers(35_123), '35k')
        self.assertEqual(score.readers(812), '800')
        self.assertEqual(score.readers(1_250_000), '1.2M')
        self.assertEqual(score.readers(2_000_000), '2M')
        self.assertEqual(score.readers(42), '42')

    def test_wiki_median_field_wins(self):
        line = reason_line(self.decision(wiki_median=90_400))
        self.assertIn('90k', line)


class Spearman(unittest.TestCase):
    def test_known_vectors(self):
        self.assertEqual(spearman([1, 2, 3, 4, 5], [5, 6, 7, 8, 9]), 1.0)
        self.assertEqual(spearman([1, 2, 3, 4, 5], [9, 8, 7, 6, 5]), -1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), 0.8)
        # Ties share their mean rank (the textbook example: rho = 0.6708 with ties).
        self.assertAlmostEqual(spearman([1, 2, 2, 3], [1, 3, 2, 4]), 0.9487, places=3)
        self.assertAlmostEqual(spearman([106, 86, 100, 101, 99, 103, 97, 113, 112, 110],
                                        [7, 0, 27, 50, 28, 29, 20, 12, 6, 17]), -0.1758, places=3)

    def test_none_cases(self):
        self.assertIsNone(spearman([1, 2], [1, 2]))
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(spearman([], []))
        self.assertIsNone(spearman([1, None, 3, None], [1, 2, None, 4]))
        self.assertEqual(spearman([1, None, 2, 3], [1, 9, 2, 3]), 1.0)


class Purity(unittest.TestCase):
    def test_no_io_or_network_imports(self):
        tree = ast.parse(Path(score.__file__).read_text(encoding='utf-8'))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or '').split('.')[0])
        self.assertTrue(names <= {'__future__', 'math', 're', 'statistics'}, names)
        text = Path(score.__file__).read_text(encoding='utf-8')
        for word in ('open(', 'urllib', 'requests', 'os.environ', '.env', 'random'):
            self.assertNotIn(word, text)


class Backtest(unittest.TestCase):
    def test_runs_on_fake_probe(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        try:
            import market_backtest
        finally:
            sys.path.remove(str(ROOT / 'scripts'))
        topics = {}
        for n, (median, wins, big) in enumerate([(200_000, 8, 13), (70_000, 3, 3), (4_000, 2, 1), (20_000, 2, 4),
                                                 (15_000, 2, 4), (800, 0, 3)]):
            topics[f'T{n}'] = {'safety': 'ok', 'wiki_60d_per_day': median // 60, 'yt_long_median_views': median,
                               'yt_small_chan_wins': wins, 'yt_top20_bigchan': big, 'yt_last90_count': 20,
                               'yt_last90_10k': 5, 'yt_shorts_share': 0.5, 'yt_short_median_views': 900}
        topics['Bad'] = dict(topics['T0'], safety='EXCLUDE: too recent')
        report = market_backtest.backtest({'topics': topics})
        self.assertEqual(report['n'], 6)
        self.assertNotIn('Bad', [line['topic'] for line in report['rows']])
        self.assertGreater(report['rho']['combined_vs_long_median'], 0.7)
        text = market_backtest.render(report)
        self.assertIn('Spearman', text)



class BacktestUsesTheScanCode(unittest.TestCase):
    """Review 3: the backtest rebuilt gaps from summary fields and never ran market.scan.gap_scores."""

    def test_per_video_results_go_through_market_scan(self):
        from unittest import mock
        from market import scan
        bt = _backtest_module()
        videos = [{'views': 150_000, 'age_days': 300, 'duration_s': 900, 'channel_id': f'UC{n:022d}', 'subs': 50_000}
                  for n in range(20)]
        raw = {'run_at': '2026-12-20T00:00:00+00:00',
               'topics': {'A': {'safety': 'ok', 'wiki_60d_per_day': 900, 'videos': videos},
                          'B': dict(zip(FIELDS, PROBE['Mary Celeste']))}}
        with mock.patch.object(bt.scan, 'gap_scores', wraps=scan.gap_scores) as real:
            report = bt.backtest(raw)
        self.assertEqual(real.call_count, 1)
        rows = {item['topic']: item for item in report['rows']}
        self.assertEqual(rows['A']['yt_source'], 'scan')
        self.assertEqual(rows['B']['yt_source'], 'summary')
        self.assertEqual(rows['A']['yt'], round(score.yt_part(scan.gap_scores(
            [{'views': 150_000, 'published': bt._when(raw) - timedelta(days=300), 'duration_s': 900,
              'channel_id': f'UC{n:022d}'} for n in range(20)], {f'UC{n:022d}': 50_000 for n in range(20)},
            bt._when(raw))), 4))
        self.assertEqual(report['yt_sources'], {'scan': 1, 'summary': 1})

    def test_circular_rows_never_claim_the_target(self):
        bt = _backtest_module()
        text = bt.render(bt.backtest(probe_raw()))
        combined = next(line for line in text.splitlines() if line.strip().startswith('combined_vs_long_median'))
        self.assertNotIn('meets target', combined)
        self.assertIn('circular', combined)
        bank = next(line for line in text.splitlines() if line.strip().startswith('bank_vs_long_median'))
        self.assertIn('meets target', bank)
        self.assertIn('NOT market.scan.gap_scores', text)


class PillarKeys(unittest.TestCase):
    def test_casing_of_stored_pillar_is_tolerated(self):
        rewards = {('pillar', 'Disappearances', 'long'): [1, 1], ('pillar', ' disappearances ', 'long'): [1],
                   ('pillar', 'Disappearances', 'shorts'): [-2, -2, -2]}
        _, _, parts = score_idea(row(), None, rewards, {'kind': 'long'})
        self.assertEqual(parts['n_own'], 3)
        self.assertAlmostEqual(parts['own'], 0.75)

    def test_exact_key_wins_over_casing_merge(self):
        rewards = {('pillar', 'disappearances', 'long'): [2, 2, 2], ('pillar', 'Disappearances', 'long'): [-2] * 5}
        _, _, parts = score_idea(row(), None, rewards, {})
        self.assertEqual(parts['n_own'], 3)

    def test_other_pillars_and_kinds_ignored(self):
        rewards = {('pillar', 'unsolved murders', 'long'): [2] * 5, ('angle', 'disappearances'): [2] * 5,
                   ('pillar', 'disappearances', 'shorts'): [2] * 5}
        _, _, parts = score_idea(row(), None, rewards, {'kind': 'long'})
        self.assertEqual(parts['n_own'], 0)
        self.assertIsNone(parts['own'])
        self.assertEqual(parts['L'], 1.0)


class Robustness(unittest.TestCase):
    def test_junk_inputs_do_not_raise(self):
        self.assertEqual(guard_ok(row(), [None, 'x', 3], ['', None]), '')
        self.assertIn(choose_angle({}, None, None), ANGLES['explainer'])
        self.assertEqual(choose_minutes({}, None, 0, None), 10)
        self.assertEqual(series_of({}, 'fear'), 'Unexplained Deaths')
        final, market, parts = score_idea({'score': 'high'}, 'junk', 'junk', None)
        self.assertEqual((final, market, parts['bank']), (0.0, 0.0, 0.0))

    def test_deterministic(self):
        first = [score_idea(row(), MARY, {}, {'spike': True}), choose_angle(row(), {}, {}),
                 reason_line({'topic': 'Mary Celeste', 'parts': {'yt': None}})]
        for _ in range(5):
            again = [score_idea(row(), MARY, {}, {'spike': True}), choose_angle(row(), {}, {}),
                     reason_line({'topic': 'Mary Celeste', 'parts': {'yt': None}})]
            self.assertEqual(first, again)


def _backtest_module():
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        import market_backtest
    finally:
        sys.path.remove(str(ROOT / 'scripts'))
    return market_backtest


# Summary fields copied from the probe (probe/results.md): long median, small wins, 1M+ channels in the top 20,
# uploads and 10k+ hits in the last 90 days, Shorts share, Short median, Wikipedia readers a day.
PROBE = {
    'Dyatlov Pass': ('ok (1959)', 203_678, 8, 13, 13, 11, 0.32, 89_620, 2515),
    'Mary Celeste': ('ok', 74_208, 3, 3, 31, 11, 0.56, 1_456, 1455),
    'Flannan Isles keepers': ('ok', 4_165, 2, 1, 30, 4, 0.58, 428, 333),
    'Bell Witch': ('ok', 20_624, 2, 4, 16, 4, 0.50, 3_671, 399),
    'Somerton Man': ("ok (ID'd 2022)", 14_841, 2, 4, 33, 2, 0.68, 1_099, 790),
    'Max Headroom incident': ('ok', 20_162, 2, 5, 26, 1, 0.70, 1_434, 752),
    'Oakville blobs': ('ok', 712, 0, 3, 29, 0, 0.68, 331, None),
    'Kentucky meat shower': ('ok', 1_997, 0, 4, 26, 3, 0.78, 1_377, 296),
    'Hinterkaifeck': ('CAUTION (2 child victims)', 22_539, 0, 4, 25, 3, 0.66, 1_279, 717),
    'Elisa Lam': ('EXCLUDE (2013, family living)', 223_098, 13, 5, 17, 11, 0.56, 58_989, 1505),
}
FIELDS = ('safety', 'yt_long_median_views', 'yt_small_chan_wins', 'yt_top20_bigchan', 'yt_last90_count',
          'yt_last90_10k', 'yt_shorts_share', 'yt_short_median_views', 'wiki_60d_per_day')


def probe_raw() -> dict:
    return {'topics': {name: dict(zip(FIELDS, values), label=name) for name, values in PROBE.items()}}


class BacktestOnProbe(unittest.TestCase):
    def setUp(self):
        self.bt = _backtest_module()
        self.report = self.bt.backtest(probe_raw())
        self.rows = {item['topic']: item for item in self.report['rows']}

    def test_only_safe_topics(self):
        self.assertEqual(self.report['n'], 8)
        self.assertEqual(set(self.report['skipped']), {'Hinterkaifeck', 'Elisa Lam'})
        self.assertNotIn('Elisa Lam', self.rows)

    def test_gap_matches_the_design_calibration(self):
        self.assertAlmostEqual(self.rows['Dyatlov Pass']['yt'], 0.90, delta=0.01)
        self.assertTrue(0.75 <= self.rows['Mary Celeste']['yt'] <= 0.85)
        self.assertFalse(self.rows['Mary Celeste']['saturated'])
        self.assertTrue(self.rows['Flannan Isles keepers']['saturated'])
        self.assertLessEqual(self.rows['Flannan Isles keepers']['yt'], 0.30)
        for name in ('Kentucky meat shower', 'Oakville blobs'):
            self.assertTrue(self.rows[name]['fad'], name)
        for name in ('Somerton Man', 'Max Headroom incident', 'Dyatlov Pass', 'Mary Celeste'):
            self.assertFalse(self.rows[name]['fad'], name)

    def test_correlations_and_order(self):
        rho = self.report['rho']
        self.assertGreaterEqual(rho['combined_vs_long_median'], 0.7)
        self.assertGreaterEqual(rho['bank_vs_long_median'], 0.7)
        self.assertEqual(self.report['rows'][0]['topic'], 'Dyatlov Pass')
        self.assertEqual(self.report['rows'][-1]['topic'], 'Oakville blobs')

    def test_no_article_is_thin_and_low(self):
        self.assertIsNone(self.rows['Oakville blobs']['wiki_month'])
        self.assertLess(self.rows['Oakville blobs']['bank'], self.rows['Kentucky meat shower']['bank'])

    def test_local_fear_score_matches_topicbank(self):
        import topicbank
        for values in PROBE.values():
            idea = self.bt.bank_idea(dict(zip(FIELDS, values)))
            self.assertEqual(self.bt._local_fear_score(idea), topicbank.fear_score(idea))

    def test_render_and_cli(self):
        import contextlib
        import io
        import json
        import tempfile
        text = self.bt.render(self.report)
        self.assertIn('Spearman', text)
        self.assertIn('meets target', text)
        self.assertIn('Hinterkaifeck', text)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.json'
            path.write_text(json.dumps(probe_raw()), encoding='utf-8')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(self.bt.main([str(path), '--json']), 0)
            self.assertEqual(json.loads(out.getvalue())['n'], 8)
            (Path(folder) / 'bad.json').write_text('{not json', encoding='utf-8')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.bt.main([str(Path(folder) / 'bad.json')]), 2)
                self.assertEqual(self.bt.main([str(Path(folder) / 'missing.json')]), 2)

    def test_empty_and_junk(self):
        report = self.bt.backtest({})
        self.assertEqual(report['n'], 0)
        self.assertIsNone(report['rho']['combined_vs_long_median'])
        self.assertIn('n/a', self.bt.render(report))
        report = self.bt.backtest({'topics': {'x': 'junk', 'y': {'safety': 'ok'}}})
        self.assertEqual(report['n'], 1)
        self.assertIsNone(report['rows'][0]['yt'])

    def test_backtest_is_offline(self):
        text = Path(self.bt.__file__).read_text(encoding='utf-8')
        for word in ('urllib', 'requests', 'http', 'socket', 'youtube_key', 'os.environ'):
            self.assertNotIn(word, text)


if __name__ == '__main__':
    unittest.main()
