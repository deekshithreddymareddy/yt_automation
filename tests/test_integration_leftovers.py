"""The integration leftovers: what the file-level stages left for the lead, now done.

Napoleon fixes 7 (the last chapter's kicker) and 8 (the presenter's real speaking rate), the fear thumbnail needs
(a spare idea, a bound, the honesty rules, no famous names, no duotone, size words, the 'subject' role), the
judge's exemption from the soft cap, and the local weakest-first ranking gate 3 uses when the budget shrinks it.
No Claude, no GPU.
"""
from __future__ import annotations

from datetime import datetime, timezone
import unittest

import autopilot
import claude_ai
import fearcheck
import judge
import longedit
import longform
import mixer
import thumbs

from test_longform import narration
from test_longform_fear import NICHE as FEAR_NICHE, WPM, fear_item, scored_item

TODAY = datetime(2026, 12, 20, tzinfo=timezone.utc)


def fear_prompt() -> str:
    return longform.plan_prompt(FEAR_NICHE, 10, [], TODAY, wpm=WPM, genre='fear')


class PresenterRateTests(unittest.TestCase):
    """Napoleon fix 8: the presenter's voice ran 171 words a minute over the whole video, not 155."""

    def test_the_presenter_rate_is_the_measured_whole_video_rate(self):
        self.assertEqual(longform.PRESENTER_WPM, 171)
        self.assertEqual(longform.words_per_minute('presenter'), 171)
        self.assertAlmostEqual(mixer.WORDS_PER_SECOND * 60, longform.PRESENTER_WPM, delta=0.5)
        self.assertEqual(longform.words_per_minute('footage'), longform.WORDS_PER_MINUTE)  # The other voice is kept.

    def test_a_ten_minute_presenter_video_asks_for_about_1710_words(self):
        words = longform.chapter_words(10, 7, wpm=longform.PRESENTER_WPM)
        self.assertAlmostEqual(sum(words), 1710, delta=8)
        self.assertEqual(words[0], round(longform.OPENING_SECONDS * 171 / 60))

    def test_a_stock_clip_is_sized_for_the_presenters_rate(self):
        # mixer sizes the stock clip for a sentence by its words: 57 words take about 20 s at 171 a minute.
        self.assertAlmostEqual(57 / mixer.WORDS_PER_SECOND, 20.0, delta=0.1)


class KickerTests(unittest.TestCase):
    """Napoleon fix 7: the last chapter card shows its number; 'WRAP-UP' told viewers the video was over."""

    def setUp(self):
        spoken = narration([(0, 3), (3.4, 6)], 6.5)
        self.timing = longedit.plan_chapter(spoken, [0, 1], 2.4)
        self.segments = [{'headline': 'Pay yourself first', 'bullets': ['Automate it']}] * 2
        self.cues = longedit.subtitle_cues(spoken['words'], 2.4)

    def ass(self, number, total, **options):
        return longedit.chapter_ass(self.timing, self.segments, self.cues, number=number, total=total,
                                    title='Final word', footage=set(), subtitles=False, **options)

    def test_every_chapter_card_of_an_explainer_carries_its_number(self):
        for studio in (False, True):
            with self.subTest(studio=studio):
                last = self.ass(7, 7, studio=studio)
                self.assertIn('CHAPTER 6', last)
                self.assertNotIn('WRAP-UP', last)
                self.assertIn('CHAPTER 2', self.ass(3, 7, studio=studio))

    def test_the_kicker_comes_from_longform(self):
        self.assertEqual([longform.chapter_kicker(n, 7) for n in (2, 6, 7)], ['CHAPTER 1', 'CHAPTER 5', 'CHAPTER 6'])
        self.assertEqual(longform.chapter_kicker(1, 7), 'CHAPTER 1')  # Never "CHAPTER 0".

    def test_a_fear_video_numbers_its_last_chapter_too(self):
        # Owner decision: 'FINAL CHAPTER' announced the end like 'WRAP-UP' did; the fear look numbers it as well.
        segments = [{'say': 'The lamp was cold.', 'beat': 'reveal', 'caption': 'DEC 1900'}] * 2
        for studio in (False, True):
            last = longedit.chapter_ass(self.timing, segments, self.cues, number=7, total=7, title='The coat',
                                        footage=set(), subtitles=False, genre='fear', studio=studio)
            self.assertIn('CHAPTER 6', last)
            for word in ('FINAL', 'WRAP-UP', '★'):
                self.assertNotIn(word, last)
        self.assertFalse(hasattr(longedit, 'FEAR_KICKER_LAST'))


class FearThumbnailPromptTests(unittest.TestCase):
    """What thumbs.py asked of the fear plan prompt (thumb_needs)."""

    def test_the_prompt_asks_for_a_spare_fourth_idea_in_different_shots(self):
        prompt = fear_prompt()
        self.assertIn('exactly 4 concepts', prompt)
        self.assertIn('spare', prompt)
        self.assertIn('(a wide place, a close object, the host)', prompt)
        self.assertIn('A lamp, lantern or candle appears in at most one of the scenes.', prompt)

    def test_the_honesty_rules_are_in_the_prompt(self):
        prompt = fear_prompt()
        self.assertIn('rounded down', prompt)
        self.assertIn('"73 YEARS"', prompt)
        self.assertIn('identified is not a case that was solved', prompt)
        self.assertIn('never show or name an event the script does not contain', prompt)
        self.assertIn('exact name of a famous show, film', prompt)
        self.assertIn('THE VOICE', prompt)

    def test_a_clue_is_a_figure_with_its_noun_and_still_open_is_no_example(self):
        prompt = fear_prompt()
        self.assertIn('"9 DAYS ADRIFT"', prompt)
        self.assertIn('never\n     a bare figure', prompt)
        self.assertNotIn('"STILL OPEN",', prompt)  # No longer offered as an example.
        self.assertIn('Never "STILL OPEN" or "ONGOING"', prompt)
        self.assertIn('"UNSOLVED" (only\n  if true)', prompt)

    def test_no_duotone_wording_and_size_words_are_kept(self):
        prompt = fear_prompt()
        for old in ('two-tone', 'duotone'):
            self.assertNotIn(old, prompt.lower())
        self.assertIn('a dark silhouette against a lit sky or window', prompt)
        self.assertIn('Keep size words', prompt)
        self.assertIn('a tiny rolled strip of paper with two printed words', prompt)

    def test_the_bound_is_explained_and_in_the_format(self):
        prompt = fear_prompt()
        self.assertIn('bound: "max"', prompt)
        self.assertIn('UP TO or OVER', prompt)
        schema = claude_ai.strict_schema(longform.plan_schema('fear', longform.MUSIC_FAMILIES['fear']))
        idea = schema['properties']['thumbnail_ideas']['items']
        self.assertEqual(idea['properties']['bound']['enum'], ['', 'max', 'min'])
        self.assertIn('bound', idea['required'])
        explainer = claude_ai.strict_schema(longform.PLAN_SCHEMA)['properties']['thumbnail_ideas']['items']
        self.assertNotIn('bound', explainer['properties'])  # The explainer format is unchanged.

    def test_a_person_the_case_is_about_is_a_subject_unless_foul_play_is_shown(self):
        prompt = fear_prompt()
        self.assertIn("a 'subject', and a 'victim' only when foul play is established", prompt)
        self.assertIn('subject', longform.PEOPLE_ROLES)
        people = longform.clean_people([{'name': 'Carl Webb', 'role': 'subject', 'living': 'no',
                                         'named_in_script': True}])
        self.assertEqual(people[0]['role'], 'subject')
        # A subject is not someone who was never charged: naming him is no problem.
        self.assertEqual(fearcheck.people_flags({'people': people}, 'Carl Webb was named in 2022.'), [])

    def test_the_package_step_gets_the_same_honesty_rules(self):
        for words in ('rounded down', 'Identified is not solved', 'UP TO 9 DAYS', 'famous show', '"still open"'):
            self.assertIn(words, longform.FEAR_PACKAGE_RULES)


class FearThumbnailIdeaTests(unittest.TestCase):
    IDEAS = [
        {'style': 'host_evidence', 'text': '3 KEEPERS', 'highlight': 'KEEPERS', 'chapter': 3, 'payoff': 'Who.',
         'scene': 'December 1900, a stone lighthouse at dusk', 'bound': ''},
        {'style': 'clue', 'text': '9 DAYS ADRIFT', 'highlight': '9', 'chapter': 2, 'payoff': 'The log.',
         'scene': 'December 1900, a small ship log on a desk', 'bound': 'max'},
        {'style': 'place', 'text': '', 'highlight': '', 'chapter': 5, 'payoff': 'The landing.',
         'scene': 'December 1900, a stone landing below cliffs', 'bound': 'sideways'},
        {'style': 'object', 'text': 'THE COAT', 'highlight': 'COAT', 'chapter': 7, 'payoff': 'The coat.',
         'scene': 'December 1900, a small oilskin coat on a hook', 'bound': 'min'},
        {'style': 'object', 'text': 'ONE MORE', 'highlight': 'MORE', 'chapter': 7, 'payoff': '', 'scene': ''}]

    def test_a_fear_plan_keeps_the_spare_idea_and_each_bound(self):
        ideas = longform.clean_thumbnail_ideas({'thumbnail_ideas': self.IDEAS}, '', 7, genre='fear')
        self.assertEqual(len(ideas), longform.FEAR_THUMB_IDEAS)
        self.assertEqual(longform.FEAR_THUMB_IDEAS, 4)
        self.assertEqual([idea['bound'] for idea in ideas], ['', 'max', '', 'min'])  # An odd value is no bound.
        self.assertEqual(ideas[3]['text'], 'THE COAT')

    def test_an_explainer_keeps_three_ideas_and_no_bound(self):
        explainer = [{**idea, 'style': 'object', 'text': idea['text'] or 'A PLACE'} for idea in self.IDEAS]
        ideas = longform.clean_thumbnail_ideas({'thumbnail_ideas': explainer}, '', 7)
        self.assertEqual(len(ideas), 3)
        self.assertTrue(all('bound' not in idea for idea in ideas))

    def test_the_fear_fallback_idea_has_no_bound(self):
        ideas = longform.clean_thumbnail_ideas({}, 'DEC 1900', 7, genre='fear')
        self.assertEqual((ideas[0]['text'], ideas[0]['bound']), ('DEC 1900', ''))

    def test_a_cleaned_plan_carries_the_bound_to_the_thumbnail_designer(self):
        item = scored_item(thumbnail_ideas=[dict(idea) for idea in self.IDEAS[:4]])
        plan = longform.clean_plan(item, FEAR_NICHE, 10, wpm=WPM, genre='fear')
        self.assertEqual(len(plan['thumbnail_ideas']), 4)
        story = 'The log shows she drifted for nine days at most. Three keepers were gone.'
        chapters = [{'segments': [{'say': story, 'lines': [story]}]} for _ in plan['chapters']]
        found = thumbs.fear_ideas(plan, len(chapters), story)
        self.assertEqual([idea['bound'] for idea in found], ['', 'max', '', 'min'])
        self.assertEqual(thumbs.bound_of(found[1], found[1]['text'], story), 'max')
        self.assertTrue(thumbs.bounded(found[1]['text'], 'max').startswith('UP TO 9 DAYS'))

    def test_older_plans_without_a_bound_still_clean(self):
        ideas = longform.clean_thumbnail_ideas(fear_item(), '', 7, genre='fear')
        self.assertTrue(ideas and all(idea['bound'] == '' for idea in ideas))


class JudgeBudgetTests(unittest.TestCase):
    def test_only_the_judge_is_always_exempt_from_the_soft_cap(self):
        # The opening and the package are exempt only on an engine with a budget guard (GUARDED_EXEMPT).
        self.assertEqual(claude_ai.SOFT_CAP_EXEMPT - claude_ai.GUARDED_EXEMPT, frozenset({'judge'}))
        self.assertEqual(claude_ai.GUARDED_EXEMPT, frozenset({'opening', 'package', 'scene', 'human', 'story_plan', 'telling', 'pick'}))
        self.assertEqual(judge.STEP, 'judge')

    def test_bookkeeping_never_reaches_the_judge(self):
        for key in ('candidate', 'opening_notes', 'chapter_notes', 'chills', 'chill'):
            self.assertIn(key, judge.HIDDEN_KEYS)


def chapter(words: int, **notes) -> dict:
    line = ' '.join(['word'] * words)
    return {'segments': [{'say': line, 'lines': [line]}], **notes}


class WeakestFirstTests(unittest.TestCase):
    """autopilot.weakest_first: the local ranking gate 3 reads when the budget shrinks the review."""

    def test_without_signals_the_chapters_come_in_order(self):
        self.assertEqual(autopilot.weakest_first({}, [chapter(10)] * 4), [0, 1, 2, 3])
        self.assertEqual(autopilot.weakest_first({}, []), [])

    def test_notes_repeats_missed_chills_and_length_rank_a_chapter_weaker(self):
        chapters = [chapter(100), chapter(100, chapter_notes=['x']), chapter(40), chapter(100), chapter(100)]
        plan = {'chill_beats': [{'n': 1, 'chapter': 4, 'payoff_line': 'The lamp was still warm.'}]}
        notes = ['Chapter 5: "a" repeats "b" (same fact)', 'Chapter 5: "c" repeats "d" (same fact)']
        ranked = autopilot.weakest_first(plan, chapters, [100] * 5, notes)
        # Chapter 5: two repeats (6); chapter 3: 60 words short (2.4); chapter 4: its chill line is missing (3);
        # chapter 2: one note (2).
        self.assertEqual(ranked, [4, 3, 2, 1, 0])

    def test_a_found_chill_line_is_no_weakness(self):
        line = 'The lamp was still warm.'
        chapters = [chapter(5), {'segments': [{'say': line, 'lines': [line]}]}]
        plan = {'chill_beats': [{'n': 1, 'chapter': 2, 'payoff_line': line}]}
        self.assertEqual(autopilot.weakest_first(plan, chapters), [0, 1])

    def test_a_broken_signal_never_raises(self):
        self.assertEqual(autopilot.weakest_first({'chill_beats': 'nonsense'}, [chapter(3), chapter(3)], None,
                                                 ['Chapter 9: out of range']), [0, 1])


if __name__ == '__main__':
    unittest.main()
