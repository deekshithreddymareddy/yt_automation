"""The "Let the app decide" routes in main.py (stage 3): owner only, free to look at, one click to start, never a
Claude credit on a shared link. A fake autopilot and a fake idea bank: no network, no quota, no Claude."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from main import create_app  # noqa: E402
from market import quota  # noqa: E402
from market.brain import CORE_NICHE, EXPLORE_SEEDS, SEED_CASES, MarketBrain  # noqa: E402
from test_market_brain import FakeAutopilot, FakeBank, FakeClock, FakeError, FakeYouTube, six_rows  # noqa: E402

ORIGIN = 'https://test-8000.inc1.devtunnels.ms'
ROUTES = (('/api/market/go', {}), ('/api/market/skip', {'idea_id': 'a' * 12, 'lane': 'core'}),
          ('/api/market/settings', {'auto_make': True}),
          ('/api/market/link', {'run_id': 'a' * 32, 'number': 1, 'url': 'https://youtu.be/abcdefghijk'}),
          ('/api/market/confirm', {'video_id': 'abcdefghijk', 'run_id': 'a' * 32, 'yes': True}),
          ('/api/market/winner', {'decision_id': 'a' * 12, 'angle': 'nobody knows'}))


class AppAutopilot(FakeAutopilot):
    """FakeAutopilot with what the app itself needs: the shared idea bank, close() and the factories."""

    def __init__(self, clock, bank, **options):
        super().__init__(clock, **options)
        self.topics = bank
        self.closed = False

    def youtube_factory(self):
        return None

    def close(self):
        self.closed = True


class MarketWebTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.outputs = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.clock = FakeClock()
        for target in ('urllib.request.urlopen', 'topicbank.wiki_fetch', 'topicbank.http_fetch'):
            self.stack.enter_context(patch(target, side_effect=AssertionError('a test tried to use the network')))
        self.bank = FakeBank(six_rows())
        self.auto = AppAutopilot(self.clock, self.bank)
        self.youtube = FakeYouTube()

    def brain(self, quiet=True):
        brain = MarketBrain(self.outputs / 'autopilot' / 'market', self.bank, self.auto, lambda: self.youtube,
                            clock=self.clock, fetch=lambda url, headers: (500, b''),
                            engine_factory=self.auto.engine_factory, history=False, local=quota.ist)
        if quiet:
            now, day = self.clock().isoformat(), quota.pacific_date(self.clock())
            brain._set_state(seeded={'core': [seed['wikipedia'].casefold() for seed in SEED_CASES],
                                     'explore': [seed['wikipedia'].casefold() for seed in EXPLORE_SEEDS]},
                             last_refresh={'core': now, 'explore': now}, wiki_seed={'core': now, 'explore': now},
                             hint_day={'core': day, 'explore': day}, last_warm=now)
        return brain

    def client(self, brain=None, **options):
        self.market = brain or self.brain()
        app = create_app(runner=lambda *args: {}, output_root=self.outputs, autopilot=self.auto, market=self.market,
                         **options)
        self.app = app
        return self.stack.enter_context(TestClient(app, base_url='http://127.0.0.1'))

    def test_looking_is_free_and_says_what_and_why(self):
        client = self.client()
        response = client.get('/api/market')
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        preview = data['preview']
        self.assertTrue(preview['ok'], preview)
        self.assertEqual(preview['genre'], 'fear')
        self.assertEqual(preview['kind'], 'long')
        self.assertTrue(preview['reason'])
        self.assertTrue(any(line.startswith('Demand:') for line in preview['why']))
        for private in ('parts', 'final', 'market_only', 'avoid_titles'):
            self.assertNotIn(private, preview)
        self.assertIn('budget', data)
        self.assertTrue(data['can_make'])
        self.assertEqual(self.market.ledger.today()['units'], 0)   # 0 YouTube units
        self.assertEqual(self.youtube.calls, [])
        self.assertEqual(self.auto.engine.calls, 0)                # 0 Claude
        self.assertEqual(self.auto.submits, [])                    # nothing started by looking

    def test_one_click_chooses_and_starts_the_run(self):
        client = self.client()
        with patch.object(main, 'claude_allowed', return_value=True):
            response = client.post('/api/market/go', json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(len(self.auto.submits), 1)
        submitted = self.auto.submits[0]
        self.assertEqual((submitted['genre'], submitted['kind'], submitted['minutes']), ('fear', 'long', 15))
        self.assertEqual(data['run']['id'], data['decision']['run_id'])
        self.assertTrue(data['decision']['reason'])
        self.assertNotIn('final', data['decision'])

    def test_go_needs_claude(self):
        client = self.client()
        with patch.object(main, 'claude_allowed', return_value=False):
            response = client.post('/api/market/go', json={})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.auto.submits, [])

    def test_go_maps_the_brains_refusals(self):
        client = self.client()
        with patch.object(main, 'claude_allowed', return_value=True):
            self.auto.add_ready('long')
            self.auto.add_ready('long')
            full = client.post('/api/market/go', json={})
            self.assertEqual(full.status_code, 409, full.text)
            self.assertIn('order', full.json())                    # the posting order comes with it
            self.assertTrue(full.json()['detail'])
            for run in list(self.auto.runs.values()):
                for item in run['shorts']:
                    item['posted'] = True
            self.auto.error = FakeError('Autopilot already has 5 runs waiting. Let them finish first.', 429)
            busy = client.post('/api/market/go', json={})
            self.assertEqual(busy.status_code, 429, busy.text)
            self.auto.error = None
            self.auto.claude = False
            off = client.post('/api/market/go', json={})
            self.assertEqual(off.status_code, 503, off.text)
            unknown = client.post('/api/market/go', json={'decision_id': 'f' * 12})
            self.assertEqual(unknown.status_code, 404, unknown.text)

    def test_bodies_are_checked(self):
        client = self.client()
        with patch.object(main, 'claude_allowed', return_value=True):
            for path, body in (('/api/market/go', {'decision_id': 'not-hex'}), ('/api/market/go', {'colour': 'red'}),
                               ('/api/market/skip', {'idea_id': 'a' * 12, 'lane': 'other'}),
                               ('/api/market/settings', {'hour': 24}), ('/api/market/settings', {'daily_dollars': 9}),
                               ('/api/market/settings', {'secret': 1}),
                               ('/api/market/link', {'run_id': 'x', 'number': 1, 'url': 'https://youtu.be/abcdefghijk'}),
                               ('/api/market/confirm', {'video_id': 'short', 'run_id': 'a' * 32, 'yes': True})):
                with self.subTest(path=path, body=body):
                    self.assertEqual(client.post(path, json=body).status_code, 422)
        self.assertEqual(self.auto.submits, [])

    def test_settings_round_trip(self):
        client = self.client()
        response = client.post('/api/market/settings', json={'auto_make': True, 'hour': 9, 'daily_dollars': 2.5})
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()
        self.assertEqual((saved['auto_make'], saved['hour'], saved['daily_dollars']), (True, 9, 2.5))
        self.assertTrue(client.get('/api/market').json()['settings']['auto_make'])

    def test_skip_marks_the_idea_and_shows_another(self):
        client = self.client()
        first = client.get('/api/market').json()['preview']
        response = client.post('/api/market/skip', json={'idea_id': first['idea_id'], 'lane': 'core'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn(('status', CORE_NICHE, first['idea_id'], 'skipped'), self.bank.log)
        self.assertNotEqual(response.json().get('idea_id'), first['idea_id'])

    def test_every_market_route_is_owner_only_on_a_shared_link(self):
        client = self.client(public_origin=ORIGIN)
        with patch.object(main, 'claude_allowed', return_value=True):
            self.assertEqual(client.get('/api/market').status_code, 403)
            for path, body in ROUTES:
                with self.subTest(path=path):
                    response = client.post(path, json=body, headers={'Origin': ORIGIN})
                    self.assertEqual(response.status_code, 403, response.text)
                    self.assertIn('not through a shared link', response.json()['detail'])
        self.assertEqual(self.auto.submits, [])
        self.assertEqual(self.auto.engine.calls, 0)
        self.assertIsNone(self.app.state.market_ticker)             # no daily tick on a shared server

    def test_the_lifespan_starts_and_stops_the_ticker(self):
        with patch.object(main, 'MARKET_FIRST_TICK', 30):
            self.client()                                           # entering it starts the app
            ticker = self.app.state.market_ticker
            self.assertIsNotNone(ticker)
            self.assertTrue(ticker.thread.is_alive())
            self.assertEqual(ticker.thread.name, 'market-tick')
            self.stack.close()                                      # leaves the TestClient: the app shuts down
        self.assertFalse(ticker.thread.is_alive())
        self.assertTrue(self.auto.closed)

    def test_an_email_contact_is_never_sent_to_wikipedia(self):
        with patch.object(main, 'wiki_contact', return_value='someone@example.com'):
            self.client()
        self.assertEqual(self.bank.contact, '')

    def test_looking_at_thin_lists_starts_the_free_warm_up(self):
        self.bank = FakeBank([])
        self.auto = AppAutopilot(self.clock, self.bank)
        brain = self.brain()
        brain._set_state(last_warm=None)
        client = self.client(brain)
        with patch.object(MarketBrain, '_warm_quietly', return_value=None) as warm:
            data = client.get('/api/market').json()
        self.assertEqual(warm.call_count, 1)
        self.assertFalse(data['preview']['ok'])
        self.assertIn('reason', data['preview'])
        self.assertEqual(self.auto.engine.calls, 0)

    def test_the_page_has_the_card_and_keeps_the_manual_form(self):
        page = (HERE.parent / 'static' / 'index.html').read_text(encoding='utf-8')
        for text in ('id="decide"', 'Let the app decide', "request('/api/market'", "'/api/market/go'",
                     "'/api/market/skip'", "'/api/market/settings'", 'id="autopilot-form"',
                     'id="auto-wish"', 'What should the video be about?'):
            self.assertIn(text, page)
        self.assertNotIn('innerHTML', page)
        self.assertLess(page.index('id="auto-wish"'), page.index('id="decide"'))  # The topic box comes first.


if __name__ == '__main__':
    unittest.main()
