"""The market brain never shows an empty choice: free idea sources (seed cases, Wikipedia's documented-case lists,
one popular-titles search a day), the background warm-up, and the long-video brief (title keyword, angle,
competitor titles not to copy). Fakes only: no network, no quota, no Claude, no video is made."""
from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from market import brain as brain_module, brief, quota  # noqa: E402
from market.brain import CORE_NICHE, EXPLORE_SEEDS, SEED_CASES, MarketBrain  # noqa: E402
import topicbank  # noqa: E402
from test_market_brain import (FAKE_KEY, BrainCase, FakeAutopilot, FakeBank, FakeClock, FakeYouTube,  # noqa: E402
                               MarketAutopilot, fear, six_rows)
from test_topicbank_fear import FakeWiki as ListWiki  # noqa: E402
from test_topicbank_market import LISTED, SOURCES  # noqa: E402

COMPETITORS = ['What REALLY happened at Dyatlov Pass', 'The Dyatlov Pass mystery &amp; the empty tent',
               'Dyatlov Pass: nine hikers', 'Solved? The Dyatlov Pass incident', 'Dyatlov Pass explained',
               'A sixth long title that is never kept']


class PopularYouTube(FakeYouTube):
    """FakeYouTube whose searches also carry titles: the popular-titles search names Lantern Road, and every
    video has a title (the gap check keeps the first five long ones)."""

    def get(self, endpoint, **params):
        if endpoint == 'search' and params.get('order') == 'viewCount':
            self.calls.append((endpoint, params))
            return {'items': [{'id': {'videoId': f'p{n:010d}'},
                               'snippet': {'title': title, 'channelTitle': 'Some Channel'}}
                              for n, title in enumerate(['The LANTERN ROAD haunting: full story',
                                                         'Top 10 scariest videos'])]}
        answer = super().get(endpoint, **params)
        if endpoint == 'videos':
            for n, item in enumerate(answer['items']):
                item['snippet']['title'] = COMPETITORS[n % len(COMPETITORS)] if n < len(COMPETITORS) else f'Other {n}'
        return answer


def all_seeded(brain, clock):
    """Starter cases already added (so only Wikipedia's lists and the popular titles are new here)."""
    brain._set_state(seeded={'core': [seed['wikipedia'].casefold() for seed in SEED_CASES],
                             'explore': [seed['wikipedia'].casefold() for seed in EXPLORE_SEEDS]},
                     last_refresh={'core': clock().isoformat(), 'explore': clock().isoformat()})


class FreeSeedTests(unittest.TestCase):
    """A real TopicBank on a temporary folder and a fake Wikipedia that knows the listed cases."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clock = FakeClock()
        for target in ('urllib.request.urlopen', 'topicbank.wiki_fetch', 'topicbank.http_fetch'):
            blocker = mock.patch(target, side_effect=AssertionError('a test tried to use the network'))
            blocker.start()
            self.addCleanup(blocker.stop)
        sources = mock.patch.object(topicbank, 'SEED_SOURCES', SOURCES)
        sources.start()
        self.addCleanup(sources.stop)
        self.wiki = ListWiki(self.clock)
        self.wiki.articles.update(LISTED)
        self.bank = topicbank.TopicBank(self.root / 'topics', runs_folder=self.root / 'runs', clock=self.clock,
                                        sleep=self.clock.sleep, contact='')
        self.auto = FakeAutopilot(self.clock)

    def brain(self, youtube=None):
        self.youtube = youtube
        brain = MarketBrain(self.root / 'market', self.bank, self.auto, lambda: youtube, clock=self.clock,
                            fetch=self.wiki, engine_factory=self.auto.engine_factory, history=False, local=quota.ist)
        all_seeded(brain, self.clock)
        return brain

    def test_an_empty_list_is_filled_for_free_from_wikipedia_and_popular_titles(self):
        brain = self.brain(PopularYouTube())
        self.assertFalse(brain.preview()['ok'])                     # empty: nothing to show yet
        result = brain.warm()
        self.assertTrue(any("Wikipedia's lists" in note for note in result['notes']), result)
        offered = [row['wiki_title'] for row in brain.bank_rows('core')]
        self.assertIn('Bell Witch', offered)
        self.assertIn('Lantern Road', offered)
        self.assertNotIn('Hinterkaifeck murders', offered)        # the gate still decides (murdered children)
        saved = {row['topic']: row for row in self.bank.candidates(CORE_NICHE)}
        self.assertEqual(saved['Lantern Road']['source'], 'market')
        self.assertEqual(saved['Lantern Road']['demand_guess'], 7)  # named in a popular video title
        # No Claude at all; one metered search for the popular titles, inside the market caps.
        self.assertEqual(self.auto.engine.calls, 0)
        self.assertEqual(brain.ledger.today()['searches'], 1)
        preview = brain.preview()
        self.assertTrue(preview['ok'], preview)
        self.assertIn(preview['case'], offered)
        # Later the same day: no second popular-titles search and no second walk of the lists.
        searches, walks = len(self.youtube.searches()), len(self.wiki.calls)
        brain.top_up('core', claude=False)
        self.assertEqual(len(self.youtube.searches()), searches)
        self.assertFalse([call for call in self.wiki.calls[walks:] if 'generator=categorymembers' in call[0]])

    def test_without_a_youtube_key_wikipedia_alone_fills_the_list(self):
        brain = self.brain(None)
        brain.warm()
        self.assertTrue(brain.bank_rows('core'))
        self.assertTrue(brain.preview()['ok'])
        self.assertEqual(brain.ledger.today()['units'], 0)

    def test_preview_with_warm_starts_the_background_top_up_and_says_so(self):
        brain = self.brain(None)
        with mock.patch.object(brain, '_warm_quietly', side_effect=lambda: None) as quiet:
            first = brain.preview(warm=True)
        quiet.assert_called_once()
        self.assertFalse(first['ok'])
        self.assertIn('waiting', first)
        brain.wait_warm(5)
        brain.warm()
        self.assertTrue(brain.preview(warm=True)['ok'])

    def test_a_warm_up_runs_at_most_every_30_minutes(self):
        brain = self.brain(None)
        brain.warm()
        with mock.patch('threading.Thread') as thread:
            self.assertFalse(brain.warm_async())
            thread.assert_not_called()
        self.clock.forward(minutes=31)
        self.assertTrue(brain.warm_async())
        self.assertTrue(brain.wait_warm(30))

    def test_the_warm_up_never_asks_claude_even_with_an_empty_list(self):
        self.wiki.down = True                                   # Wikipedia offline: nothing can be checked
        brain = self.brain(None)
        brain._set_state(last_refresh={})                       # a refresh would be due
        result = brain.warm()
        self.assertTrue(result['ok'])
        self.assertEqual(self.auto.engine.calls, 0)
        preview = brain.preview()
        self.assertFalse(preview['ok'])
        self.assertIn('Nothing safe to make today', preview['reason'])


class BriefTests(BrainCase):
    def dyatlov_bank(self):
        rows = six_rows()
        rows[4] = fear(5, 'Dyatlov Pass incident', pillar='unexplained deaths and survival', form='survival_ordeal',
                       score_=95, year=1959)
        return FakeBank(rows)

    def test_the_brief_carries_the_title_keyword_and_competitor_titles_to_the_run(self):
        auto = MarketAutopilot(self.clock)
        youtube = PopularYouTube()
        brain = self.make_brain(self.dyatlov_bank(), youtube=youtube, autopilot=auto)
        result = brain.make()
        record = auto.submits[0]['market']
        self.assertEqual(result['decision']['case'], 'Dyatlov Pass incident')
        self.assertEqual(record['keyword'], 'Dyatlov Pass')
        self.assertEqual(record['avoid_titles'], ['What REALLY happened at Dyatlov Pass',
                                                  'The Dyatlov Pass mystery & the empty tent',
                                                  'Dyatlov Pass: nine hikers', 'Solved? The Dyatlov Pass incident',
                                                  'Dyatlov Pass explained'])
        self.assertIn('Title keyword: Dyatlov Pass.', record['brief'])
        self.assertNotIn('nine hikers', record['brief'])        # competitor titles travel apart, never in the brief
        # The page never gets the competitor titles.
        self.assertNotIn('avoid_titles', result['decision'])
        self.assertNotIn('nine hikers', json.dumps(brain.preview()))
        # What longform appends to its plan and pitch requests.
        block = brief.prompt_block(record)
        self.assertIn('"Dyatlov Pass"', block)
        self.assertIn('within its first 40 characters', block)
        self.assertIn('<competitor_titles>', block)
        self.assertIn('Never copy them', block)
        self.assertEqual(brief.prompt_block(None), '')
        self.assertEqual(brief.prompt_block({'decision_id': 'x'}), '')

    def test_competitor_titles_are_kept_30_days_at_most(self):
        auto = MarketAutopilot(self.clock)
        brain = self.make_brain(self.dyatlov_bank(), youtube=PopularYouTube(), autopilot=auto)
        brain.make()
        self.assertIn('nine hikers', (self.folder / 'titles.json').read_text(encoding='utf-8'))
        self.clock.forward(days=31)
        brain.titles.purge()
        self.assertNotIn('nine hikers', (self.folder / 'titles.json').read_text(encoding='utf-8'))
        self.assertNotIn('nine hikers', json.dumps(brain._decisions()))
        stored = (self.folder / 'titles.json').read_text(encoding='utf-8')
        self.assertNotIn('Some Channel', stored)
        self.assertNotIn(FAKE_KEY, stored)

    def test_the_page_says_why_with_demand_numbers_and_competition_in_words(self):
        brain = self.make_brain(self.dyatlov_bank(), youtube=FakeYouTube())
        decision = brain.decide(spend=True)
        why = decision['why']
        self.assertTrue(any(line.startswith('Demand: about 40k people read its Wikipedia page') for line in why), why)
        competition = [line for line in why if line.startswith('Competition on YouTube')]
        self.assertEqual(len(competition), 1)
        self.assertFalse(any(char.isdigit() for char in competition[0]))
        self.assertLessEqual(len(why), 5)
        self.folder = self.root / 'market2'                    # no cached YouTube check either
        unchecked = self.make_brain(self.dyatlov_bank(), youtube=None)
        self.assertIn('Competition on YouTube: not checked today (no key or no quota left).',
                      unchecked.decide(spend=True)['why'])

    def test_keywords_people_search_for(self):
        for title, keyword in (('Dyatlov Pass incident', 'Dyatlov Pass'), ('Mary Celeste', 'Mary Celeste'),
                               ('Lady Be Good (aircraft)', 'Lady Be Good'), ('The Hum', 'The Hum')):
            with self.subTest(title=title):
                self.assertEqual(brief.title_keyword({'wiki_title': title}), keyword)
        self.assertEqual(brief.title_keyword({'topic': 'The Bell Witch haunting'}), 'Bell Witch haunting')


class BudgetTests(BrainCase):
    def test_a_long_video_is_budgeted_at_the_owners_four_dollar_cap(self):
        self.assertEqual(MarketBrain.estimate({'kind': 'long', 'minutes': 15}), 4.0)
        self.assertLessEqual(max(brain_module.COST['long'].values()), 4.0)
        self.assertGreaterEqual(brain_module.DAILY_DOLLARS, 4.0)       # one long video fits in a day
        brain = self.make_brain(FakeBank(six_rows()))
        status = brain.status()
        self.assertTrue(status['can_make'], status['why_not'])
        brain.make()
        self.assertEqual(len(self.auto.submits), 1)

    def test_the_ticker_waits_before_its_first_tick(self):
        brain = self.make_brain(FakeBank(six_rows()))
        with mock.patch.object(brain, 'tick') as tick:
            ticker = brain_module.MarketTicker(brain, interval=0.01, delay=30)
            ticker.start()
            ticker.stop(timeout=5)
        tick.assert_not_called()
        self.assertFalse(ticker.thread.is_alive())


if __name__ == '__main__':
    unittest.main()
