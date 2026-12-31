"""The idea bank's side of the market brain (stage 4): candidates() for the brain and free Wikipedia cases with no
Claude (seed_from_wikipedia). A fake Wikipedia and a fake clock: no network, no credits, nothing really waits."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import topicbank  # noqa: E402
from test_topicbank_fear import ARTICLES, NICHE, FearBankCase, idea  # noqa: E402

SOURCES = (('List of ghosts', 'hauntings and haunted places'), ('Category:Ghosts', 'hauntings and haunted places'),
           ('List of unsolved murders (before 1900)', 'unsolved murders'))
# The listed cases the gate can look up (the fake Wikipedia only knows these articles).
LISTED = {
    'Bell Witch': {'about': 'Poltergeist legend from Tennessee', 'class': 'C', 'length': 28_000,
                   'cats': ['American ghosts', 'Tennessee folklore'], 'views': [40_000] * 12},
    'Lantern Road': {'about': 'Reportedly haunted road in Ohio', 'class': 'C', 'length': 28_000,
                     'cats': ['Reportedly haunted roads'], 'views': [9_000] * 12},
    'Hinterkaifeck murders': {'about': 'Unsolved 1922 killings in Germany', 'class': 'GA', 'length': 40_000,
                              'cats': ['1922 murders in Germany', 'Murdered children'], 'views': [80_000] * 12},
    'Ghost': {'about': 'Soul of a dead person', 'class': 'B', 'length': 90_000, 'cats': ['Ghosts'],
              'views': [50_000] * 12},
}


class CandidateTests(FearBankCase):
    def test_candidates_hold_score_and_evidence_hide_unchecked_and_are_copies(self):
        self.bank.add(NICHE, [idea('The ship found sailing with nobody aboard', 'Mary Celeste',
                                   pillar='disappearances', form='disappearance'),
                              idea('The farm that knocked at night', 'Bell Witch')], genre='fear')
        self.assertEqual(self.bank.candidates(NICHE), [])          # added, but the gate has not run yet
        self.assertEqual(len(self.bank.pending_check(NICHE)), 2)
        self.bank.check(NICHE, self.wiki)
        rows = self.bank.candidates(NICHE)
        self.assertEqual(sorted(row['wiki_title'] for row in rows), ['Bell Witch', 'Mary Celeste'])
        self.assertEqual(rows, sorted(rows, key=lambda row: -row['score']))     # best first
        first = next(row for row in rows if row['wiki_title'] == 'Mary Celeste')
        for key in ('score', 'evidence', 'doc', 'thin', 'year', 'pillar', 'format', 'genre', 'wiki_title', 'about',
                    'sensitive', 'close_to', 'checked', 'id'):
            self.assertIn(key, first)
        self.assertTrue(first['checked'])
        self.assertIsNotNone(first['evidence']['wiki'])
        self.assertEqual(self.bank.pending_check(NICHE), [])
        first['topic'] = 'changed by the caller'
        self.assertNotIn('changed by the caller', [row['topic'] for row in self.bank.candidates(NICHE)])
        # payload() (the page) still shows words only.
        card = self.bank.payload(NICHE)['ideas'][0]
        self.assertNotIn('score', card)
        self.assertNotIn('evidence', card)

    def test_candidates_of_an_empty_or_unknown_niche_are_empty_and_write_nothing(self):
        self.assertEqual(self.bank.candidates('nothing here yet'), [])
        self.assertFalse(self.bank.path('nothing here yet').exists())


class WikipediaSeedTests(FearBankCase):
    def setUp(self):
        super().setUp()
        self.wiki.articles.update(LISTED)
        patcher = patch.object(topicbank, 'SEED_SOURCES', SOURCES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_listed_cases_are_added_with_no_claude_and_wait_for_the_gate(self):
        result = self.bank.seed_from_wikipedia(NICHE, self.wiki)
        added = {card['topic'] for card in result['added']}
        # The 1995 murder (too recent), the doll (a child) and the short newspaper article are never offered.
        self.assertTrue({'Bell Witch', 'Lantern Road', 'Hinterkaifeck murders', 'Ghost'} <= added, added)
        self.assertNotIn('Murder of Ada Example', added)
        self.assertNotIn('Haunted Child Doll', added)
        self.assertNotIn('Ghost Town Gazette', added)
        saved = {row['topic']: row for row in self.saved()['ideas']}
        self.assertEqual({row['source'] for row in saved.values()}, {'market'})
        self.assertFalse(any(row['checked'] for row in saved.values()))
        self.assertEqual(saved['Bell Witch']['format'], 'haunted_place')
        self.assertEqual(saved['Hinterkaifeck murders']['format'], 'unsolved_case')
        self.assertTrue(saved['Hinterkaifeck murders']['sensitive'])        # a real crime: the owner starts it
        self.assertFalse(saved['Bell Witch']['sensitive'])
        self.assertEqual(self.bank.candidates(NICHE), [])                     # nothing offered before the gate
        self.assertGreater(result['wikipedia_calls'], 0)
        # The gate then decides: a case with murdered children never reaches the list.
        self.bank.check(NICHE, self.wiki)
        offered = [row['wiki_title'] for row in self.bank.candidates(NICHE)]
        self.assertIn('Bell Witch', offered)
        self.assertNotIn('Hinterkaifeck murders', offered)

    def test_a_case_named_in_popular_video_titles_goes_first_and_counts_as_wanted(self):
        result = self.bank.seed_from_wikipedia(NICHE, self.wiki, limit=2,
                                               hints=['What REALLY happened on LANTERN ROAD? (Full Story)'])
        self.assertEqual(result['added'][0]['topic'], 'Lantern Road')
        self.assertEqual(result['hinted'], 1)
        saved = {row['topic']: row for row in self.saved()['ideas']}
        self.assertEqual(saved['Lantern Road']['demand_guess'], 7)
        self.assertEqual(len(saved), 2)

    def test_a_list_with_few_wanted_stories_is_topped_up_with_strong_ones(self):
        # 29 December 2026: the Lady Be Good (5,339 readers a month) was made because the list held hardly anything stronger.
        self.bank.add(NICHE, [{'topic': 'Lantern Road', 'wikipedia': 'Lantern Road', 'pillar': 'hauntings and haunted places', 'fit': 7,
                               'hookability': 6}], genre='fear')
        with patch.object(topicbank, 'STRONG_CASES', (('Mary Celeste', 'disappearances'), ('Hinterkaifeck murders', 'unsolved murders'))):
            result = self.bank.top_up(NICHE, self.wiki)
            self.assertEqual({card['topic'] for card in result['added']}, {'Mary Celeste', 'Hinterkaifeck murders'})
            offered = {row['wiki_title']: row for row in self.bank.candidates(NICHE)}
            self.assertIn('Mary Celeste', offered)
            self.assertNotIn('Hinterkaifeck murders', offered)  # The safety gate looks at these too.
            self.assertEqual(self.bank.interest(NICHE, offered['Mary Celeste']['id']), {'readers': 60_000, 'year': 1872})
            before = len(self.wiki.wiki_calls())
            self.assertEqual(self.bank.top_up(NICHE, self.wiki)['added'], [])  # Never twice, the refused one neither.
            self.assertEqual(len(self.wiki.wiki_calls()), before)
        with patch.object(topicbank, 'STRONG_WAITING', 1):
            self.bank.set_photos(NICHE, offered['Mary Celeste']['id'], 30)
            before = len(self.wiki.wiki_calls())
            self.assertEqual(self.bank.top_up(NICHE, self.wiki), {'added': [], 'waiting': 1})  # Enough of them wait: nothing is asked.
            self.assertEqual(len(self.wiki.wiki_calls()), before)

    def test_a_famous_story_nobody_can_show_does_not_keep_the_strong_ones_out(self):
        row = {'year': 1937, 'evidence': {'wiki': {'median': 139_342}}}
        self.assertFalse(topicbank.strong(row))                                               # nobody has counted its photos
        self.assertTrue(topicbank.strong({**row, 'photos': 38}))
        self.assertFalse(topicbank.strong({**row, 'photos': 10}))                            # D. B. Cooper
        self.assertFalse(topicbank.strong({**row, 'photos': 38, 'year': 1590}))                            # Roanoke: before there was photography
        self.assertFalse(topicbank.strong({**row, 'photos': 38, 'evidence': {'wiki': {'median': 5_339}}}))  # the Lady Be Good
        self.assertFalse(topicbank.strong({'year': 1937, 'photos': 38, 'evidence': {}}))

    def test_an_explainer_list_is_never_topped_up_with_cases(self):
        self.assertEqual(self.bank.top_up('compound interest', self.wiki), {'added': [], 'waiting': 0})
        self.assertFalse(self.bank.path('compound interest').exists())

    def test_every_strong_case_is_one_the_list_can_take(self):
        titles = [title for title, _ in topicbank.STRONG_CASES]
        self.assertEqual(len(titles), len(set(titles)))
        self.assertGreaterEqual(len(titles), 10)
        for title, pillar in topicbank.STRONG_CASES:
            self.assertIn(pillar, topicbank.FEAR_PILLARS, title)

    def test_a_second_call_adds_no_case_twice(self):
        first = self.bank.seed_from_wikipedia(NICHE, self.wiki)
        second = self.bank.seed_from_wikipedia(NICHE, self.wiki)
        topics = [card['topic'] for card in first['added'] + second['added']]
        self.assertEqual(len(topics), len(set(topics)))

    def test_wikipedia_down_adds_nothing_and_says_so(self):
        self.wiki.down = True
        result = self.bank.seed_from_wikipedia(NICHE, self.wiki)
        self.assertEqual(result['added'], [])
        self.assertTrue(any('Wikipedia' in note for note in result['notes']))


class CaseNameTests(unittest.TestCase):
    def test_case_key_drops_the_article_words_people_do_not_type(self):
        for title, key in (('Dyatlov Pass incident', 'dyatlov pass'), ('Murder of Ada Example', 'ada example'),
                           ('Lady Be Good (aircraft)', 'lady be good'), ('Hinterkaifeck murders', 'hinterkaifeck'),
                           ('The Bell Witch', 'bell witch'), ('The Hum', ''), ('Mary Celeste', 'mary celeste')):
            with self.subTest(title=title):
                self.assertEqual(topicbank.case_key(title), key)

    def test_named_in_needs_whole_words(self):
        self.assertTrue(topicbank.named_in('Dyatlov Pass incident', ['What happened at Dyatlov Pass?']))
        self.assertTrue(topicbank.named_in('Mary Celeste', ['The Mary-Celeste: a ghost ship']))
        self.assertFalse(topicbank.named_in('Bell Witch', ['Bellwitchery explained']))
        self.assertFalse(topicbank.named_in('The Hum', ['The hum nobody explains']))  # too short to match safely

    def test_market_is_a_source_kept_on_reload(self):
        self.assertIn('market', topicbank.SOURCES)
        raw = {'id': 'a' * 12, 'topic': 'Bell Witch', 'source': 'market', 'genre': 'fear', 'checked': True}
        self.assertEqual(topicbank.saved_idea(raw)['source'], 'market')

    def test_seed_idea_is_a_valid_fear_idea(self):
        row = topicbank.seed_idea({'title': 'Lantern Road', 'about': 'Reportedly haunted road', 'doc': 0.5,
                                   'pillar': 'hauntings and haunted places'})
        cleaned = topicbank.clean_idea(row, 'market', 'fear')
        self.assertEqual(cleaned['format'], 'haunted_place')
        self.assertGreaterEqual(cleaned['hookability'], topicbank.MIN_HOOKABILITY)
        self.assertFalse(cleaned['checked'])


if __name__ == '__main__':
    unittest.main()
