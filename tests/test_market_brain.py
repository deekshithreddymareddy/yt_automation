"""market/brain.py with fakes only: a fake clock, fake YouTube, fake Wikipedia, fake autopilot, fake Claude engine
and (where noted) a real TopicBank on a temporary folder. No network, no quota, no Claude, no video is made."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.parse
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from discover import DiscoveryError  # noqa: E402
from market import brain as brain_module, quota, score  # noqa: E402
from market.brain import (CORE_NICHE, EXPLORE_NICHE, EXPLORE_SEEDS, SEED_CASES, MarketBrain, MarketError,  # noqa: E402
                          MarketTicker)
import topicbank  # noqa: E402

FAKE_KEY = 'TESTKEY-123'
WED = datetime(2026, 12, 23, 9, 0, tzinfo=timezone.utc)      # Wed 14:30 IST; long #1 (Wed 15:00 ET) is due
THU = datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)      # Thu 14:30 IST; the teaser slot is due
UC = 'UC' + 'b' * 22
UU = 'UU' + 'b' * 22


# ----------------------------------------------------------------------------------------------- fakes
class FakeClock:
    def __init__(self, now=WED):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    def forward(self, **amount):
        self.now += timedelta(**amount)


class FakeEngine:
    name = 'claude'

    def __init__(self):
        self.calls = 0

    def ask_json(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError('the market brain must not ask Claude')


class FakeError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class FakeYouTube:
    """Answers search / videos / channels like the Data API: every topic looks strong. Holds a key it must
    never leak (the key never travels in a request here, as in discover.YouTube)."""

    def __init__(self, *, views=250_000, subs=40_000, error=None):
        self.key = FAKE_KEY
        self.views, self.subs, self.error = views, subs, error
        self.calls = []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        if self.error:
            raise self.error
        if endpoint == 'search':
            return {'items': [{'id': {'videoId': f'v{n:010d}'}} for n in range(20)]}
        if endpoint == 'videos':
            return {'items': [{'id': vid, 'snippet': {'channelId': 'UC' + f'{n:022d}', 'publishedAt': '2026-05-01T00:00:00Z'},
                               'statistics': {'viewCount': str(self.views)}, 'contentDetails': {'duration': 'PT22M'}}
                              for n, vid in enumerate(params['id'].split(','))]}
        if endpoint == 'channels':
            if params.get('part') == 'contentDetails':
                return {'items': [{'id': UC, 'contentDetails': {'relatedPlaylists': {'uploads': UU}}}]}
            return {'items': [{'id': cid, 'statistics': {'subscriberCount': str(self.subs)}}
                              for cid in params['id'].split(',')]}
        if endpoint == 'playlistItems':
            return {'items': []}
        raise AssertionError(endpoint)

    def searches(self):
        return [params['q'] for endpoint, params in self.calls if endpoint == 'search']


class FakeAutopilot:
    """The parts of AutopilotService the brain uses. submit() only records the request: nothing is made."""

    def __init__(self, clock, *, presenter=False, footage=True, claude=True):
        self.clock = clock
        self.runs: dict[str, dict] = {}
        self.submits: list[dict] = []
        self.posted: list[tuple] = []
        self.error = None
        self.gate = None
        self.engine = FakeEngine()
        self.claude = claude
        self.opts = {'presenter': presenter, 'long_footage': footage, 'default_voice': 'af_heart', 'claude': claude}

    def engine_factory(self):
        return self.engine if self.claude else None

    def options(self):
        return dict(self.opts)

    def submit(self, niche, count=1, voice='af_heart', *, kind='shorts', minutes=10, subtitles=True, look='footage',
               topic_id=None, genre=None):
        self.submits.append({'niche': niche, 'count': count, 'voice': voice, 'kind': kind, 'minutes': minutes,
                             'subtitles': subtitles, 'look': look, 'topic_id': topic_id, 'genre': genre})
        if self.gate is not None:
            self.gate.wait(5)
        if self.error is not None:
            raise self.error
        run_id = uuid4().hex
        self.runs[run_id] = {'id': run_id, 'kind': kind, 'niche': niche, 'status': 'queued', 'genre': genre,
                             'created_at': self.clock().isoformat(), 'finished_at': None, 'shorts': [],
                             'youtube_units': 0, 'ai': None}
        return deepcopy(self.runs[run_id])

    def finish(self, run_id, *, at=None, title='The Ship With Nobody Aboard', cost=0.5, posted=False):
        run = self.runs[run_id]
        at = (at or self.clock()).isoformat()
        item = {'index': 1, 'status': 'ready', 'posted': posted, 'title': title, 'seo': {'title': title},
                'finished_at': at}
        if run['kind'] == 'long':
            item['kind'] = 'long'
        run.update(status='ready', finished_at=at, shorts=[item], ai={'estimated_cost_usd': cost})

    def add_ready(self, kind='long', *, days_ago=1.0, posted=False):
        run_id = uuid4().hex
        at = self.clock() - timedelta(days=days_ago)
        self.runs[run_id] = {'id': run_id, 'kind': kind, 'niche': 'manual', 'status': 'queued', 'genre': 'fear',
                             'created_at': at.isoformat(), 'shorts': [], 'youtube_units': 0, 'ai': None}
        self.finish(run_id, at=at, posted=posted, title=f'Manual {kind} {run_id[:4]}')
        return run_id

    def snapshot(self, run_id):
        if run_id not in self.runs:
            raise FakeError('This autopilot run was not found.', 404)
        return deepcopy(self.runs[run_id])

    def recent(self, limit=12):
        runs = sorted(self.runs.values(), key=lambda run: run['created_at'], reverse=True)[:limit]
        return deepcopy(runs)

    def mark_posted(self, run_id, number, posted=True):
        self.posted.append((run_id, number))
        for item in self.runs[run_id]['shorts']:
            if item['index'] == number:
                item['posted'] = posted
        return self.snapshot(run_id)


class MarketAutopilot(FakeAutopilot):
    """The stage-4 submit() that also takes the market record and can skip the competitor scan."""

    def submit(self, niche, count=1, voice='af_heart', *, kind='shorts', minutes=10, subtitles=True, look='footage',
               topic_id=None, genre=None, market=None, trends=True):
        snapshot = super().submit(niche, count, voice, kind=kind, minutes=minutes, subtitles=subtitles, look=look,
                                  topic_id=topic_id, genre=genre)
        self.submits[-1].update(market=market, trends=trends)
        return snapshot


def fear(n, case, *, pillar='disappearances', form='disappearance', score_=70, doc=0.9, year=1900, median=40_000,
         checked=True, sensitive=False, about='', spike=False, **extra):
    row = {'id': f'{n:012x}', 'topic': f'The {case} case', 'wiki_title': case, 'wikipedia': case,
           'about': about or f'Case from {year}', 'angle': 'What happened that night', 'hook_promise': 'A detail',
           'pillar': pillar, 'format': form, 'genre': 'fear', 'checked': checked, 'thin': False, 'doc': doc,
           'year': year, 'score': score_, 'status': 'new', 'sensitive': sensitive, 'close_to': '', 'lane': 'core',
           'evidence': {'wiki': {'median': median, 'spike': spike}}}
    row.update(extra)
    return row


def explore(n, topic, score_=60):
    return {'id': f'{n:012x}', 'topic': topic, 'wikipedia': topic, 'pillar': 'strange science', 'format': 'explainer',
            'score': score_, 'status': 'new', 'sensitive': False, 'close_to': '', 'angle': 'How it works',
            'hook_promise': 'A detail', 'evidence': {}}


PILLARS = [('disappearances', 'disappearance'), ('hauntings and haunted places', 'haunted_place'),
           ('legends and cryptids', 'legend_origin'), ('unsolved murders', 'unsolved_case'),
           ('unexplained deaths and survival', 'survival_ordeal'), ('historical true crime (solved)', 'solved_case_twist')]
CASES = ['Mary Celeste', 'Borley Rectory', 'Jersey Devil', 'Axeman of New Orleans', 'Dyatlov Pass incident',
         'Somerton Man']


def six_rows():
    return [fear(n + 1, case, pillar=PILLARS[n][0], form=PILLARS[n][1], score_=80 - 3 * n)
            for n, case in enumerate(CASES)]


class FakeBank:
    """The stage-4 TopicBank.candidates() shape. It may even leak unchecked ideas: the brain must not use them."""

    def __init__(self, core=None, explore_rows=None):
        self.rows = {CORE_NICHE: list(core or []), EXPLORE_NICHE: list(explore_rows or [])}
        self.lock = threading.RLock()
        self.log: list[tuple] = []
        self.fail = None

    def candidates(self, niche):
        if self.fail is not None:
            raise self.fail
        rows = [deepcopy(row) for row in self.rows.get(niche, []) if row.get('status', 'new') == 'new']
        return sorted(rows, key=lambda row: -row['score'])

    def add(self, niche, ideas, source='plan', genre=None):
        self.log.append(('add', niche, len(ideas), source, genre, [idea.get('wikipedia') for idea in ideas]))
        return []

    def check(self, niche, fetch=None):
        self.log.append(('check', niche))
        return {'checked': 0, 'dropped': 0, 'waiting': 0, 'notes': []}

    def refresh(self, niche, engine, youtube=None, fetch=None, genre=None):
        self.log.append(('refresh', niche, genre))
        return {'added': 0}

    def set_status(self, niche, idea_id, status):
        self.log.append(('status', niche, idea_id, status))
        for row in self.rows.get(niche, []):
            if row['id'] == idea_id:
                row['status'] = status
        return {}

    def calls(self, name):
        return [entry for entry in self.log if entry[0] == name]


class FakeHistory:
    def __init__(self, blocked=(), error=None):
        self.blocked, self.error, self.asked = set(blocked), error, []

    def check_topic(self, topic, title='', kind='short', **options):
        self.asked.append((topic, kind, options))
        if self.error:
            raise self.error
        if options.get('subject') in self.blocked:
            return {'verdict': 'block', 'ok': False, 'reason': 'made before'}
        return {'verdict': 'pass', 'ok': True, 'reason': 'new'}


def offline(url, headers):
    raise AssertionError(f'unexpected network call {url}')


# ----------------------------------------------------------------------------------------------- base
class BrainCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / 'market'
        self.clock = FakeClock()
        for target in ('urllib.request.urlopen', 'topicbank.wiki_fetch', 'topicbank.http_fetch'):
            blocker = mock.patch(target, side_effect=AssertionError('a test tried to use the network'))
            blocker.start()
            self.addCleanup(blocker.stop)

    def make_brain(self, bank, *, youtube=None, autopilot=None, history=False, fetch=offline, local=quota.ist,
                   quiet=True, **options):
        self.auto = autopilot or FakeAutopilot(self.clock, **options)
        self.yt = youtube
        brain = MarketBrain(self.folder, bank, self.auto, lambda: youtube, clock=self.clock, fetch=fetch,
                            engine_factory=self.auto.engine_factory, history=history, local=local)
        if quiet:   # Starter cases added, Wikipedia's lists walked, today's popular titles read and a refresh just
            # done: nothing tops the lists up.
            now, day = self.clock().isoformat(), quota.pacific_date(self.clock())
            brain._set_state(seeded={'core': ['x'] + [seed['wikipedia'].casefold() for seed in SEED_CASES],
                                     'explore': [seed['wikipedia'].casefold() for seed in EXPLORE_SEEDS]},
                             last_refresh={'core': now, 'explore': now}, wiki_seed={'core': now, 'explore': now},
                             hint_day={'core': day, 'explore': day})
        return brain

    def decisions(self):
        path = self.folder / 'decisions.jsonl'
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

    def folder_text(self):
        return ''.join(path.read_text(encoding='utf-8', errors='replace') for path in self.folder.rglob('*')
                       if path.is_file())


# ----------------------------------------------------------------------------------------------- safety
class SafetyTests(BrainCase):
    def test_unchecked_fear_ideas_are_never_picked(self):
        rows = six_rows()
        rows.insert(0, fear(99, 'Unchecked Case', score_=99, checked=False))
        brain = self.make_brain(FakeBank(rows))
        decision = brain.decide(spend=True)
        self.assertTrue(decision['ok'])
        self.assertNotEqual(decision['case'], 'Unchecked Case')
        self.assertNotIn('Unchecked Case', json.dumps(decision['alternatives']))
        self.folder = self.root / 'market2'
        only_unchecked = self.make_brain(FakeBank([fear(99, 'Unchecked Case', checked=False)]))
        self.assertFalse(only_unchecked.preview()['ok'])

    def test_brain_rechecks_young_suicide_and_age_rules(self):
        now = self.clock()
        brain = self.make_brain(FakeBank())
        cases = {
            'a child victim or a sexual crime': fear(1, 'Some case', about='Murder of a schoolgirl in 1910'),
            'a suicide': fear(2, 'Bridge', about='Suicide site in 1920'),
            'less than 40 years old': fear(3, 'New case', pillar='unsolved murders', year=2013),
            'no date in the record': fear(4, 'Undated', pillar='disappearances', year=0),
            'waiting for its safety check': fear(5, 'Waiting', checked=False),
            'not a fear idea': {**fear(6, 'Explainer'), 'genre': 'explainer'},
        }
        for reason, row in cases.items():
            self.assertEqual(brain._unsafe(row, 'core', now), reason)
        self.assertEqual(brain._unsafe(fear(7, 'Bell Witch', pillar='legends and cryptids', year=0), 'core', now), '')

    def test_an_error_while_reading_or_gating_means_no_pick(self):
        bank = FakeBank(six_rows())
        bank.fail = RuntimeError('broken file')
        brain = self.make_brain(bank)
        decision = brain.decide(spend=True)
        self.assertFalse(decision['ok'])
        self.assertIn('Nothing safe to make today', decision['reason'])

        class Exploding:
            def search(self, text):
                raise RuntimeError('regex engine broke')

        with mock.patch.object(topicbank, 'YOUNG', Exploding()):
            fresh = self.make_brain(FakeBank(six_rows()))
            self.assertFalse(fresh.decide(spend=True)['ok'])
        with mock.patch.object(MarketBrain, '_context', side_effect=RuntimeError('boom')):
            self.assertFalse(self.make_brain(FakeBank(six_rows())).decide(spend=True)['ok'])

    def test_sensitive_ideas_need_a_click(self):
        rows = [fear(1, 'Mary Celeste', sensitive=True, score_=90), fear(2, 'Borley Rectory',
                                                                          pillar='hauntings and haunted places')]
        brain = self.make_brain(FakeBank(rows))
        self.assertEqual(brain.decide(spend=False, auto=True)['case'], 'Borley Rectory')
        self.assertEqual(brain.decide(spend=False, auto=False)['case'], 'Mary Celeste')

    def test_history_ledger_blocks_a_repeat_and_a_crash_is_a_pass(self):
        rows = six_rows()
        brain = self.make_brain(FakeBank(rows), history=FakeHistory(blocked={'Mary Celeste'}))
        decision = brain.decide(spend=False)
        self.assertEqual(decision['case'], 'Borley Rectory')
        self.assertEqual(brain.history.asked[0][1], 'long')
        crashing = self.make_brain(FakeBank(rows), history=FakeHistory(error=RuntimeError('ledger broke')))
        self.assertEqual(crashing.decide(spend=False)['case'], 'Mary Celeste')


# ----------------------------------------------------------------------------------------------- real bank
ARTICLES = {
    'Mary Celeste': {'about': 'Ship found abandoned in the Atlantic Ocean in 1872', 'class': 'FA', 'length': 62_848,
                     'cats': ['Ghost ships', 'Unexplained disappearances', '1870s missing person cases'],
                     'living': [('Brian Dunning (author)', 'American writer and podcaster (born 1965)')],
                     'views': 60_000},
    'Killing of JonBenét Ramsey': {'about': '1996 murder in Boulder, Colorado', 'class': 'B', 'length': 90_000,
                                   'cats': ['1996 murders in the United States', 'Murdered American children'],
                                   'views': 200_000},
    'Death of Elisa Lam': {'about': '2013 death in Los Angeles', 'class': 'B', 'length': 30_000,
                           'cats': ['2013 deaths in California'], 'views': 50_000},
    'Killing of Tom Sample': {'about': 'Unsolved 1962 killing in Kent, England', 'class': 'GA', 'length': 40_000,
                              'cats': ['1962 murders in the United Kingdom'],
                              'living': [('John Sample', 'English man acquitted of the 1962 killing')],
                              'views': 15_000},
    'Luigi Mangione': {'about': 'American man charged with murder', 'class': 'B', 'length': 50_000,
                       'cats': ['Living people', '1998 births'], 'views': 500_000},
}
MOSTREAD = ['Killing_of_JonBenét_Ramsey', 'Luigi_Mangione', 'Taylor_Swift']


class FakeWiki:
    """Wikipedia's Action API, pageviews API and feeds, as the gate and the feeds read them."""

    def __init__(self):
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if '/api/rest_v1/feed/featured/' in url:
            pages = [{'title': title, 'normalizedtitle': title.replace('_', ' '), 'namespace': {'id': 0}}
                     for title in MOSTREAD]
            return 200, json.dumps({'mostread': {'articles': pages}}).encode()
        if '/api/rest_v1/feed/onthisday/' in url:
            return 200, b'{"events": []}'
        if 'metrics/pageviews' in url:
            title = urllib.parse.unquote(url.split('/user/', 1)[1].split('/monthly/', 1)[0]).replace('_', ' ')
            if title not in ARTICLES:
                return 404, b''
            items = [{'timestamp': f'2026{month:02d}0100', 'views': ARTICLES[title]['views']} for month in range(1, 13)]
            return 200, json.dumps({'items': items}).encode()
        assert url.startswith('https://en.wikipedia.org/w/api.php?'), url
        query = dict(urllib.parse.parse_qsl(url.split('?', 1)[1]))
        if query.get('list') == 'search':
            return self.answer({'search': []})
        if query.get('generator') == 'links' and 'clcategories' in query:
            people = ARTICLES.get(query['titles'], {}).get('living', [])
            pages = [{'ns': 0, 'title': 'Some Town', 'pageprops': {'wikibase-shortdesc': 'Town'}}]
            pages += [{'ns': 0, 'title': name, 'categories': [{'ns': 14, 'title': 'Category:Living people'}],
                       'pageprops': {'wikibase-shortdesc': about}} for name, about in people]
            return self.answer({'pages': pages})
        pages = []
        for title in query['titles'].split('|'):
            row = ARTICLES.get(title)
            if row is None:
                pages.append({'ns': 0, 'title': title, 'missing': True})
                continue
            pages.append({'ns': 0, 'title': title, 'length': row['length'],
                          'pageprops': {'wikibase-shortdesc': row['about']},
                          'pageassessments': {'Crime': {'class': row['class']}},
                          'categories': [{'ns': 14, 'title': f'Category:{name}'} for name in row['cats']]})
        return self.answer({'pages': pages})

    @staticmethod
    def answer(part):
        return 200, json.dumps({'batchcomplete': True, 'query': part}).encode()


def gate_idea(topic, wikipedia, pillar):
    return {'topic': topic, 'angle': f'The record of {topic}', 'pillar': pillar, 'format': 'unsolved_case',
            'lane': 'core', 'timing': 'evergreen', 'month': 0, 'hook_promise': 'A detail', 'payoff': 'The answer',
            'evidence': [], 'wikipedia': wikipedia, 'fit': 8, 'hookability': 9, 'demand_guess': 9, 'sensitive': False}


class RealBankTests(BrainCase):
    def setUp(self):
        super().setUp()
        self.wiki = FakeWiki()
        self.bank = topicbank.TopicBank(self.root / 'topics', runs_folder=self.root / 'runs', clock=self.clock,
                                        sleep=self.clock.sleep, contact='')
        self.bank.add(CORE_NICHE, [
            gate_idea('The ship found sailing with nobody aboard', 'Mary Celeste', 'disappearances'),
            gate_idea('The Boulder case everyone remembers', 'Killing of JonBenét Ramsey', 'unsolved murders'),
            gate_idea('The hotel water tank death', 'Death of Elisa Lam', 'unexplained deaths and survival'),
            gate_idea('The Kent killing of 1962', 'Killing of Tom Sample', 'unsolved murders'),
            gate_idea('The man in the headlines', 'Luigi Mangione', 'unsolved murders'),
        ], genre='fear')

    def test_gate_rejected_ideas_are_never_picked_even_with_the_best_youtube_scores(self):
        youtube = FakeYouTube()
        brain = self.make_brain(self.bank, youtube=youtube, fetch=self.wiki)
        decision = brain.decide(spend=True)
        self.assertTrue(decision['ok'], decision)
        self.assertEqual(decision['case'], 'Mary Celeste')
        self.assertEqual(decision['niche'], CORE_NICHE)
        self.assertEqual(decision['alternatives'], [])
        self.assertEqual(youtube.searches(), ['Mary Celeste'])
        offered = [row['wiki_title'] for row in brain.bank_rows('core')]
        self.assertEqual(offered, ['Mary Celeste'])
        text = (self.folder / 'decisions.jsonl').read_text(encoding='utf-8')
        for name in ('JonBen', 'Elisa Lam', 'Tom Sample', 'Mangione'):
            self.assertNotIn(name, text)

    def test_unchecked_ideas_in_the_real_bank_are_not_offered_before_the_gate(self):
        brain = self.make_brain(self.bank, fetch=self.wiki)
        self.assertEqual(brain.bank_rows('core'), [])          # added, but the gate has not run
        self.assertFalse(brain.preview()['ok'])                 # preview never runs the gate (0 network)
        self.assertEqual(self.wiki.calls, [])

    def test_mostread_items_never_become_candidates(self):
        self.bank.check(CORE_NICHE, self.wiki)                  # Mary Celeste checked; the rest dropped
        brain = self.make_brain(self.bank, fetch=self.wiki)
        report = brain.tick()
        self.assertTrue(report['ran'], report)
        self.assertIn('1 sent to the safety check', report['steps']['feeds'])
        asked = [url for url, _ in self.wiki.calls if 'api.php' in url and 'JonBen' in urllib.parse.unquote(url)]
        self.assertTrue(asked)                                  # the gate looked at the news title...
        offered = [row['wiki_title'] for row in brain.bank_rows('core')]
        self.assertEqual(offered, ['Mary Celeste'])             # ...and it never became a candidate
        saved = json.loads(self.bank.path(CORE_NICHE).read_text(encoding='utf-8'))
        self.assertEqual([idea['wiki_title'] or idea['wikipedia'] for idea in saved['ideas']], ['Mary Celeste'])
        for row in self.decisions():
            self.assertEqual(row['case'], 'Mary Celeste')
        self.assertNotIn('JonBen', json.dumps(self.decisions()))
        self.assertNotIn('Mangione', json.dumps(self.decisions()))
        for url, headers in self.wiki.calls:
            self.assertNotIn('@', headers['User-Agent'])


# ----------------------------------------------------------------------------------------------- shorts
class ShortsTests(BrainCase):
    def test_a_teaser_is_pinned_to_the_long_videos_case(self):
        brain = self.make_brain(FakeBank(six_rows()))
        first = brain.make()
        long_request = self.auto.submits[0]
        self.assertEqual(long_request['kind'], 'long')
        run_id = first['run']['id']
        self.clock.forward(hours=1)
        self.auto.finish(run_id)
        self.clock.now = THU
        second = brain.make()
        request = self.auto.submits[1]
        self.assertEqual(request['niche'], 'Mary Celeste')
        self.assertEqual((request['kind'], request['count'], request['topic_id'], request['genre']),
                         ('shorts', 1, None, 'fear'))
        self.assertNotIn(request['niche'], topicbank.FEAR_PILLARS + [CORE_NICHE])
        self.assertEqual(second['decision']['teaser_of'], run_id)
        self.assertIn('Set Related video to: The Ship With Nobody Aboard', second['decision']['notes'])
        order = brain.stock()['order']
        self.assertTrue(any('Add to playlist: Vanished Without a Trace' in item['note'] for item in order))

    def test_without_a_recent_long_the_teaser_slot_is_a_test_short_from_a_checked_idea(self):
        self.clock.now = THU
        rows = six_rows()
        rows.insert(1, fear(98, 'Never Checked', score_=79, checked=False))
        brain = self.make_brain(FakeBank(rows))
        result = brain.make()
        request = self.auto.submits[0]
        checked = {row['wiki_title'] for row in rows if row['checked']}
        self.assertIn(request['niche'], checked)
        self.assertEqual(request['niche'], 'Borley Rectory')    # rank #2, no YouTube check yet
        self.assertEqual((request['kind'], request['count'], request['topic_id']), ('shorts', 1, None))
        self.assertEqual(result['decision']['slot_kind'], 'test')
        self.assertTrue(result['decision']['reason'].startswith('Borley Rectory · test Short'))


# ----------------------------------------------------------------------------------------------- stock and plan
class StockAndPlanTests(BrainCase):
    def test_two_unposted_long_videos_give_409_with_the_posting_order(self):
        brain = self.make_brain(FakeBank(six_rows()))
        first, second = self.auto.add_ready('long'), self.auto.add_ready('long', days_ago=2)
        with self.assertRaises(MarketError) as caught:
            brain.make()
        self.assertEqual(caught.exception.status, 409)
        self.assertEqual({item['run_id'] for item in caught.exception.extra['order']}, {first, second})
        self.assertEqual(self.auto.submits, [])
        self.assertIn('post them first', brain.preview()['blocked'])

    def test_videos_older_than_21_days_no_longer_block_and_show_a_banner(self):
        brain = self.make_brain(FakeBank(six_rows()))
        self.auto.add_ready('long', days_ago=22)
        self.auto.add_ready('long', days_ago=23)
        stock = brain.stock()
        self.assertEqual((stock['long_waiting'], stock['stale']), (0, 2))
        self.assertIn('2 videos made but never posted.', brain.status()['banners'])
        brain.make()
        self.assertEqual(len(self.auto.submits), 1)

    def test_week_plan_shape(self):
        brain = self.make_brain(FakeBank())
        slots = brain.plan(28)
        kinds = [slot['kind'] for slot in slots]
        for slot in slots:
            expected = {'long': ('Wed 3 PM ET', 'Fri 3 PM ET'), 'teaser': ('Thu 12 PM ET',), 'test': ('Mon 12 PM ET',)}
            self.assertIn(slot['post_et'], expected[slot['kind']])
        self.assertEqual(slots[0]['label'], 'post Wed 3 PM ET (schedule in Studio for Thu 01:30 IST)')
        mondays = [slot for slot in slots if slot['kind'] == 'test']
        self.assertTrue(all(datetime.fromisoformat(slot['post_at']).isocalendar()[1] % 2 == 0 for slot in mondays))
        self.assertEqual(kinds.count('long'), 8)
        shorts = kinds.count('teaser') + kinds.count('test')
        self.assertTrue(0.25 <= shorts / len(kinds) <= 0.55, shorts / len(kinds))
        times = [datetime.fromisoformat(slot['post_at']) for slot in slots]
        self.assertTrue(all(b - a <= timedelta(days=7) for a, b in zip(times, times[1:])))
        for slot in slots:     # each teaser posts the day after a Wednesday long
            if slot['kind'] == 'teaser':
                self.assertIn((datetime.fromisoformat(slot['post_at']) - timedelta(days=1)).date().isoformat() + '-long1',
                              [other['id'] for other in slots] + [WED.date().isoformat() + '-long1'])
        brain.save_settings({'test_short_every_week': True})
        self.assertEqual([slot['kind'] for slot in brain.plan(28)].count('test'), 4)

    def test_catch_up_makes_at_most_one_slot_and_never_one_already_posted(self):
        self.clock.now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)   # app closed Wed and Thu
        brain = self.make_brain(FakeBank(six_rows()))
        report = brain.tick()
        self.assertTrue(report['ran'])
        rows = self.decisions()
        self.assertEqual([row['slot'] for row in rows], ['2026-12-25-long2'])
        # A slot is due from 48 hours before it posts (two daily ticks), and never after its post time.
        self.clock.now = datetime(2026, 12, 23, 19, 59, tzinfo=timezone.utc)
        self.assertNotIn('2026-12-25-long2', [slot['id'] for slot in brain.plan(3) if slot['due']])
        self.clock.now = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)
        self.assertIn('2026-12-25-long2', [slot['id'] for slot in brain.plan(3) if slot['due']])
        self.clock.now = datetime(2026, 12, 25, 21, 0, tzinfo=timezone.utc)   # posted time passed: nothing due
        self.assertIsNone(brain._due_slot())


# ----------------------------------------------------------------------------------------------- integration
class IntegrationTests(BrainCase):
    def test_make_submits_an_explicit_fear_long_request(self):
        rows = six_rows()
        brain = self.make_brain(FakeBank(rows))
        result = brain.make()
        self.assertEqual(self.auto.submits, [{
            'niche': CORE_NICHE, 'count': 1, 'voice': 'am_shadow', 'kind': 'long', 'minutes': 15, 'subtitles': True,
            'look': 'footage', 'topic_id': rows[0]['id'], 'genre': 'fear'}])
        saved = self.decisions()[-1]
        self.assertEqual((saved['status'], saved['run_id']), ('queued', result['run']['id']))
        self.assertEqual(saved['series'], 'Vanished Without a Trace')
        self.assertLessEqual(len(saved['reason']), 140)
        self.assertEqual(brain.ledger.dollars(1), 4.0)     # a long video is budgeted at the owner's $4 cap

    def test_presenter_look_when_ready(self):
        brain = self.make_brain(FakeBank(six_rows()), presenter=True)
        brain.make()
        self.assertEqual((self.auto.submits[0]['look'], self.auto.submits[0]['voice']), ('presenter', 'am_shadow'))

    def test_no_footage_and_no_presenter_gives_a_short_only(self):
        brain = self.make_brain(FakeBank(six_rows()), presenter=False, footage=False)
        result = brain.make()
        request = self.auto.submits[0]
        self.assertEqual((request['kind'], request['niche'], request['topic_id']), ('shorts', 'Mary Celeste', None))
        self.assertIn('No stock-footage key and no presenter: made as a Short only.', result['decision']['notes'])
        self.assertIn('No stock-footage key and no presenter: only Shorts can be made.', brain.status()['banners'])

    def test_explore_lane_uses_the_default_voice_on_footage(self):
        rows = [explore(n + 1, topic, 70 - n) for n, topic in enumerate(['Tunguska event', 'Wow! signal',
                                                                         'Voynich manuscript', 'Bloop', 'Phaistos Disc'])]
        brain = self.make_brain(FakeBank([], rows))
        brain.make()
        request = self.auto.submits[0]
        self.assertEqual((request['niche'], request['genre'], request['voice'], request['look']),
                         (EXPLORE_NICHE, 'explainer', 'af_heart', 'footage'))
        self.assertEqual(self.decisions()[-1]['series'], 'Strange Science')

    def test_every_fifth_long_is_the_explore_lane(self):
        rows = six_rows()
        ideas = [explore(50 + n, topic, 60) for n, topic in enumerate(['Tunguska event', 'Bloop'])]
        brain = self.make_brain(FakeBank(rows, ideas))
        for n in range(4):
            brain._freeze({'id': f'{n + 1:012d}', 'made_at': WED.isoformat(), 'kind': 'long', 'run_id': f'{n:032d}',
                           'status': 'ready', 'pillar': PILLARS[n + 1][0], 'genre': 'fear', 'series': f'S{n}',
                           'started_at': (WED - timedelta(days=10 - n)).isoformat(), 'final': 0.5,
                           'market_only': 0.5, 'parts': {}, 'slot': 'old', 'idea_id': 'x'})
        decision = brain.decide(spend=False)
        self.assertEqual((decision['lane'], decision['genre']), ('explore', 'explainer'))

    def test_queue_full_is_a_friendly_429_and_is_recorded(self):
        brain = self.make_brain(FakeBank(six_rows()))
        self.auto.error = FakeError('Autopilot already has 5 runs waiting. Let them finish first.', 429)
        with self.assertRaises(MarketError) as caught:
            brain.make()
        self.assertEqual(caught.exception.status, 429)
        self.assertIn('not started', str(caught.exception))
        self.assertEqual(self.decisions()[-1]['status'], 'queue_full')

    def test_claude_off_is_503_and_nothing_starts(self):
        brain = self.make_brain(FakeBank(six_rows()), claude=False)
        with self.assertRaises(MarketError) as caught:
            brain.make()
        self.assertEqual(caught.exception.status, 503)
        self.assertEqual(self.auto.submits, [])
        self.assertFalse(brain.status()['can_make'])

    def test_stage_four_submit_gets_the_market_record_and_no_trends(self):
        auto = MarketAutopilot(self.clock)
        brain = self.make_brain(FakeBank(six_rows()), autopilot=auto)
        brain.make()
        request = auto.submits[0]
        self.assertFalse(request['trends'])
        self.assertEqual(set(request['market']), {'decision_id', 'angle', 'series', 'reason', 'brief', 'keyword',
                                                  'avoid_titles'})
        self.assertEqual(request['market']['decision_id'], self.decisions()[-1]['id'])

    def test_one_market_video_at_a_time_and_one_long_a_day(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'daily_dollars': 5})
        first = brain.make()
        with self.assertRaises(MarketError) as busy:
            brain.make()                                  # the next slot, while the first is being made
        self.assertEqual(busy.exception.status, 429)
        self.auto.finish(first['run']['id'])
        long2 = next(slot for slot in brain.plan(7) if slot['id'] == '2026-12-25-long2')
        decision = brain.decide(spend=True, slot=long2)
        with self.assertRaises(MarketError) as daily:
            brain.make(decision['id'])
        self.assertEqual(daily.exception.status, 503)     # today's long already started
        self.assertIn("Today's market long video", str(daily.exception))
        self.assertEqual(len(self.auto.submits), 1)

    def test_a_story_waiting_for_the_owner_is_not_busy(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'auto_make': True})
        waiting = self.auto.add_ready(days_ago=2)
        self.auto.runs[waiting].update(status='waiting', shorts=[], finished_at=None)
        report = brain.tick()
        self.assertEqual(report['steps']['make'], 'started')  # Nothing is being made: a plan waits for a click.
        self.assertEqual(len(self.auto.submits), 1)

    def test_three_unanswered_plans_stop_the_automatic_runs(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'auto_make': True})
        for _ in range(3):
            waiting = self.auto.add_ready(days_ago=2)
            self.auto.runs[waiting].update(status='waiting', shorts=[], finished_at=None)
        report = brain.tick()
        self.assertIn('3 story plans are waiting for you', report['steps']['make'])
        self.assertEqual(self.auto.submits, [])
        self.assertTrue(brain.make()['ok'])  # The owner's own click still starts one.

    def test_choosing_an_alternative(self):
        brain = self.make_brain(FakeBank(six_rows()))
        decision = brain.decide(spend=True)
        other = decision['alternatives'][0]['idea_id']
        result = brain.make(decision['id'], idea_id=other)
        self.assertEqual(self.auto.submits[0]['topic_id'], other)
        statuses = {row['id']: row['status'] for row in self.decisions()}
        self.assertEqual(statuses[decision['id']], 'replaced')
        self.assertEqual(statuses[result['decision']['id']], 'queued')
        with self.assertRaises(MarketError) as again:
            brain.make(result['decision']['id'])
        self.assertEqual(again.exception.status, 409)
        with self.assertRaises(MarketError) as unknown:
            brain.make('f' * 12)
        self.assertEqual(unknown.exception.status, 404)


# ----------------------------------------------------------------------------------------------- spending
class SpendTests(BrainCase):
    def test_decide_preview_and_tick_never_ask_claude(self):
        bank = FakeBank(six_rows())
        brain = self.make_brain(bank, youtube=FakeYouTube(), quiet=False)
        brain.preview()
        brain.decide(spend=True)
        brain.tick()
        self.assertEqual(self.auto.engine.calls, 0)
        self.assertEqual(bank.calls('refresh'), [])

    def test_refresh_at_most_every_3_days_and_only_below_3_ready(self):
        bank = FakeBank([fear(1, 'Mary Celeste')])
        brain = self.make_brain(bank, quiet=False)
        brain.decide(spend=True)
        self.assertEqual(bank.calls('refresh'), [('refresh', CORE_NICHE, 'fear')])   # Claude itself not asked here
        brain.decide(spend=True)
        self.clock.forward(days=2, hours=23)
        brain.decide(spend=True)
        self.assertEqual(len(bank.calls('refresh')), 1)
        self.clock.forward(hours=2)
        brain.decide(spend=True)
        self.assertEqual(len(bank.calls('refresh')), 2)
        self.assertAlmostEqual(brain.ledger.dollars(7), 0.2)
        self.assertEqual(self.auto.engine.calls, 0)
        full = FakeBank([fear(n, f'Case {n}', pillar=PILLARS[n % 6][0]) for n in range(1, 4)],
                        [explore(10 + n, f'Topic {n}') for n in range(3)])
        self.folder = self.root / 'market2'
        other = self.make_brain(full, quiet=False)
        other.decide(spend=True)
        self.assertEqual(full.calls('refresh'), [])

    def test_auto_make_stops_at_the_daily_cap(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'auto_make': True})
        brain.ledger.add_dollars('earlier-run', 0.9)
        report = brain.tick()
        self.assertIn("Today's Claude limit", report['steps']['make'])
        self.assertEqual(self.auto.submits, [])

    def test_auto_make_stops_at_the_weekly_cap(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'auto_make': True, 'daily_dollars': 5})
        start = self.clock.now
        for day in range(1, 6):
            self.clock.now = start - timedelta(days=day)
            brain.ledger.add_dollars(f'run-{day}', 0.95)
        self.clock.now = start
        report = brain.tick()
        self.assertIn("This week's Claude limit", report['steps']['make'])
        self.assertEqual(self.auto.submits, [])

    def test_auto_make_starts_within_the_caps(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'auto_make': True})
        report = brain.tick()
        self.assertEqual(report['steps']['make'], 'started')
        self.assertEqual(len(self.auto.submits), 1)

    def test_preview_spends_nothing(self):
        bank = FakeBank(six_rows())
        youtube = FakeYouTube()
        brain = self.make_brain(bank, youtube=youtube, quiet=False)
        preview = brain.preview()
        self.assertTrue(preview['ok'])
        self.assertIsNone(preview['id'])
        self.assertEqual(youtube.calls, [])
        self.assertEqual(brain.ledger.today()['units'], 0)
        self.assertEqual(bank.log, [])
        self.assertFalse((self.folder / 'decisions.jsonl').exists())
        self.assertIn('(not checked on YouTube today)', preview['reason'])

    def test_decide_checks_at_most_8_finalists_and_caches_them(self):
        rows = [fear(n, f'Case number {n}', pillar=PILLARS[n % 6][0], score_=90 - n) for n in range(1, 11)]
        youtube = FakeYouTube()
        brain = self.make_brain(FakeBank(rows), youtube=youtube)
        decision = brain.decide(spend=True)
        self.assertEqual(len(youtube.searches()), 8)
        self.assertEqual(brain.ledger.today()['searches'], 8)
        self.assertIsNotNone(decision['parts']['yt'])
        self.assertNotIn('not checked', decision['reason'])
        brain.decide(spend=True)
        self.assertEqual(len(youtube.searches()), 8)             # cached for 7 days: no new searches


# ----------------------------------------------------------------------------------------------- fallbacks
class FallbackTests(BrainCase):
    def test_no_key_still_decides(self):
        brain = self.make_brain(FakeBank(six_rows()), youtube=None)
        decision = brain.decide(spend=True)
        self.assertTrue(decision['ok'])
        self.assertIn('(not checked on YouTube today)', decision['reason'])
        self.assertIsNone(decision['parts']['yt'])

    def test_an_empty_bank_without_claude_adds_seed_cases_and_checks_them(self):
        bank = FakeBank()
        brain = self.make_brain(bank, quiet=False, claude=False)
        decision = brain.decide(spend=True)
        self.assertFalse(decision['ok'])
        adds = bank.calls('add')
        self.assertEqual([(entry[1], entry[2], entry[4]) for entry in adds],
                         [(CORE_NICHE, len(SEED_CASES), 'fear'), (EXPLORE_NICHE, len(EXPLORE_SEEDS), 'explainer')])
        core = [entry[0] for entry in bank.log if entry[1] == CORE_NICHE]
        self.assertEqual(core, ['check', 'add', 'check'])
        self.assertEqual(bank.calls('refresh'), [])
        brain.decide(spend=True)
        self.assertEqual(len(bank.calls('add')), 2)               # each seed is added once

    def test_everything_blocked_is_ok_false_without_an_exception(self):
        rows = [fear(1, 'Case A', checked=False), fear(2, 'Case B', about='A child victim, 1900')]
        brain = self.make_brain(FakeBank(rows))
        decision = brain.decide(spend=True)
        self.assertFalse(decision['ok'])
        self.assertTrue(decision['reason'].startswith('Nothing safe to make today:'))
        self.assertEqual(brain.preview()['ok'], False)
        with self.assertRaises(MarketError):
            brain.make()
        self.assertEqual(self.auto.submits, [])

    def test_youtube_errors_drop_the_part_and_never_leak_the_key(self):
        youtube = FakeYouTube(error=DiscoveryError(f'YouTube said no to {FAKE_KEY}', 403))
        brain = self.make_brain(FakeBank(six_rows()), youtube=youtube)
        with self.assertLogs(level='DEBUG') as logs:
            logging.getLogger('market').info('start')
            decision = brain.decide(spend=True)
        self.assertTrue(decision['ok'])
        self.assertIsNone(decision['parts']['yt'])
        self.assertNotIn(FAKE_KEY, '\n'.join(logs.output))
        self.assertNotIn(FAKE_KEY, json.dumps(decision))
        self.assertNotIn(FAKE_KEY, self.folder_text())

    def test_a_corrupt_decisions_file_is_set_aside(self):
        brain = self.make_brain(FakeBank(six_rows()))
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'decisions.jsonl').write_text('not json\n', encoding='utf-8')
        self.assertTrue(brain.decide(spend=True)['ok'])
        self.assertTrue((self.folder / 'decisions.jsonl.bad').exists())
        self.assertEqual(len(self.decisions()), 1)


# ----------------------------------------------------------------------------------------------- tick
class TickTests(BrainCase):
    def test_two_ticks_on_one_pacific_day_make_one_decision(self):
        brain = self.make_brain(FakeBank(six_rows()))
        first = brain.tick()
        self.assertTrue(first['ran'])
        self.clock.forward(hours=5)
        self.assertEqual(brain.tick(), {'ran': False, 'reason': 'already ran today'})
        self.assertEqual(len(self.decisions()), 1)
        self.assertEqual(self.auto.submits, [])                 # auto_make is off by default
        self.assertEqual(brain.preview()['id'], first['decision_id'])

    def test_not_before_the_hour(self):
        self.clock.now = datetime(2026, 12, 23, 4, 0, tzinfo=timezone.utc)   # 09:30 IST
        brain = self.make_brain(FakeBank(six_rows()))
        self.assertEqual(brain.tick(), {'ran': False, 'reason': 'before the daily hour'})
        self.assertEqual(self.decisions(), [])
        brain.save_settings({'auto_daily': False})
        self.clock.now = WED
        self.assertEqual(brain.tick()['reason'], 'daily decisions are off')

    def test_a_failing_step_does_not_stop_the_others_and_logs_no_key(self):
        brain = self.make_brain(FakeBank(six_rows()), youtube=FakeYouTube(
            error=DiscoveryError(f'bad key {FAKE_KEY}', 400)))
        with mock.patch.object(brain, 'sync_own', side_effect=RuntimeError(f'boom {FAKE_KEY}')), \
                self.assertLogs(level='DEBUG') as logs:
            report = brain.tick()
        self.assertEqual(report['steps']['own'], 'failed (RuntimeError)')
        self.assertIn('Mary Celeste', report['steps']['decide'])
        self.assertEqual(len(self.decisions()), 1)
        self.assertNotIn(FAKE_KEY, '\n'.join(logs.output))
        self.assertNotIn(FAKE_KEY, json.dumps(report))
        self.assertNotIn(FAKE_KEY, self.folder_text())

    def test_tick_links_own_uploads_and_marks_them_posted(self):
        brain = self.make_brain(FakeBank(six_rows()))
        result = brain.make()
        run_id = result['run']['id']
        self.auto.finish(run_id, title='The Mary Celeste Ghost Ship')
        brain.own.data['channel'] = {'channel_id': UC, 'uploads': UU}
        upload = {'video_id': 'abcdefghijk', 'title': 'The Mary Celeste Ghost Ship', 'views': 500,
                  'published': (self.clock() + timedelta(hours=2)).isoformat(), 'kind': 'long'}
        self.clock.forward(days=1)
        with mock.patch.object(brain.own, 'uploads', return_value=[upload]):
            report = brain.tick()
        self.assertIn('1 upload(s) linked', report['steps']['own'])
        self.assertEqual(self.auto.posted, [(run_id, 1)])
        row = brain.own.row('abcdefghijk')
        self.assertEqual((row['decision_id'], row['series'], row['pillar']),
                         (result['decision']['id'], 'Vanished Without a Trace', 'disappearances'))


# ----------------------------------------------------------------------------------------------- learning
class LearningTests(BrainCase):
    def test_frozen_scores_are_never_rewritten(self):
        brain = self.make_brain(FakeBank(six_rows()))
        decision = brain.decide(spend=True)
        final, market_only = decision['final'], decision['market_only']
        for n in range(6):   # strong own results for this pillar, weak for hauntings: L and own move
            brain.own.link(f'{n + 1:032x}', 1, f'vid{n:08d}', 'long',
                           {'pillar': 'disappearances' if n < 3 else 'hauntings and haunted places',
                            'views': 5000 if n < 3 else 100,
                            'posted_at': (self.clock() - timedelta(days=7)).isoformat()})
        brain._update(decision['id'], final=0.0, market_only=0.0, parts={}, status='decided')
        saved = next(row for row in self.decisions() if row['id'] == decision['id'])
        self.assertEqual((saved['final'], saved['market_only']), (final, market_only))
        later = brain.decide(spend=False)
        self.assertEqual(later['case'], 'Mary Celeste')
        self.assertGreater(later['final'], final)
        self.assertIsNotNone(later['parts']['own'])
        self.assertEqual(later['market_only'], market_only)

    def test_the_learning_badge_appears_at_six_outcomes(self):
        brain = self.make_brain(FakeBank())
        views = [60, 120, 250, 500, 1000, 2000]
        for n, count in enumerate(views):
            decision_id = f'{n + 1:012x}'
            brain._freeze({'id': decision_id, 'made_at': self.clock().isoformat(), 'final': 0.1 * (n + 1),
                           'market_only': 0.6 - 0.1 * n, 'parts': {}, 'slot': 's', 'idea_id': 'i'})
            if n < 5:
                brain.own.link(f'{n + 1:032x}', 1, f'vid{n:08d}', 'long',
                               {'decision_id': decision_id, 'views': count, 'pillar': 'disappearances',
                                'posted_at': (self.clock() - timedelta(days=7)).isoformat()})
        self.assertEqual(brain.learning()['text'], 'Learning: 1 more posted video needed')
        brain.own.link(f'{6:032x}', 1, 'vid00000005', 'long',
                       {'decision_id': f'{6:012x}', 'views': views[5], 'pillar': 'hauntings and haunted places',
                        'posted_at': (self.clock() - timedelta(days=7)).isoformat()})
        badge = brain.learning()
        self.assertEqual((badge['outcomes'], badge['text'], badge['helps']), (6, 'Learning helps: yes', True))

    def test_winner_updates_the_angle_arm(self):
        brain = self.make_brain(FakeBank(six_rows()))
        decision = brain.decide(spend=True)
        brain.winner(decision['id'], decision['angles'][1])
        rewards = brain.own.rewards()
        self.assertEqual(rewards[('angle', decision['angles'][1])], [0.5])
        self.assertEqual(rewards[('angle', decision['angle'])], [-0.25])
        with self.assertRaises(MarketError):
            brain.winner('0' * 12, 'nobody knows')


# ----------------------------------------------------------------------------------------------- page API
class PageTests(BrainCase):
    def test_settings_round_trip_and_validation(self):
        brain = self.make_brain(FakeBank(), youtube=FakeYouTube())
        self.assertEqual(brain.settings()['hour'], 14)
        saved = brain.save_settings({'hour': 9, 'auto_make': True, 'daily_dollars': 2})
        self.assertEqual((saved['hour'], saved['auto_make'], saved['daily_dollars']), (9, True, 2.0))
        for bad in ({'hour': 24}, {'auto_make': 'yes'}, {'daily_dollars': 9}, {'colour': 'red'}, {'channel': ''}):
            with self.assertRaises(MarketError) as caught:
                brain.save_settings(bad)
            self.assertEqual(caught.exception.status, 422)
        saved = brain.save_settings({'channel': '@somechannel'})
        self.assertTrue(saved['channel_set'])
        self.assertEqual(brain.ledger.today()['units'], 1)
        self.assertNotIn('somechannel', self.folder_text())

    def test_skip_marks_the_idea_and_previews_another(self):
        bank = FakeBank(six_rows())
        brain = self.make_brain(bank)
        decision = brain.decide(spend=True)
        preview = brain.skip(decision['idea_id'], 'core')
        self.assertEqual(bank.calls('status')[0][1:], (CORE_NICHE, decision['idea_id'], 'skipped'))
        self.assertNotEqual(preview['idea_id'], decision['idea_id'])
        self.assertEqual(self.decisions()[0]['status'], 'skipped')
        with self.assertRaises(MarketError):
            brain.skip('nothex', 'core')
        with self.assertRaises(MarketError):
            brain.skip(decision['idea_id'], 'other')

    def test_status_payload(self):
        brain = self.make_brain(FakeBank(six_rows()))
        status = brain.status()
        self.assertEqual(status['learning']['text'], 'Learning: 6 more posted videos needed')
        self.assertTrue(status['can_make'])
        self.assertEqual(status['budget']['limit_units'], 1200)
        self.assertEqual(status['plan'][0]['id'], '2026-12-23-long1')
        self.assertEqual(status['cost'], {'runs': 0, 'per_video': None, 'offer_auto_make': False})


# ----------------------------------------------------------------------------------------------- lock and ticker
class LockTests(BrainCase):
    def test_tick_and_go_at_once_give_one_submit(self):
        brain = self.make_brain(FakeBank(six_rows()))
        brain.save_settings({'auto_make': True})
        self.auto.gate = threading.Event()
        results = {}

        def click():
            results['go'] = brain.make()

        worker = threading.Thread(target=click)
        worker.start()
        deadline = time.monotonic() + 5
        while not self.auto.submits and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(brain.tick(), {'ran': False, 'reason': 'busy'})
        with self.assertRaises(MarketError) as busy:
            brain.make()
        self.assertEqual(busy.exception.status, 409)
        self.assertFalse(brain.decide(spend=True)['ok'])
        self.auto.gate.set()
        worker.join(5)
        self.assertIn('go', results)
        report = brain.tick()
        self.assertTrue(report['ran'])
        self.assertEqual(len(self.auto.submits), 1)

    def test_ticker_thread_starts_and_stops(self):
        class Counting:
            def __init__(self):
                self.count = 0

            def tick(self):
                self.count += 1
                if self.count == 2:
                    raise RuntimeError('one bad tick')

        counting = Counting()
        ticker = MarketTicker(counting, interval=0.01)
        ticker.start()
        deadline = time.monotonic() + 5
        while counting.count < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(ticker.thread.name, 'market-tick')
        self.assertTrue(ticker.thread.daemon)
        ticker.stop()
        self.assertFalse(ticker.thread.is_alive())
        self.assertGreaterEqual(counting.count, 3)


class ReviewFixTests(BrainCase):
    """Regression tests for the defects the three reviews found (one or more per fixed defect)."""

    def slot(self, kind='test', n=0):
        post = self.clock() + timedelta(hours=20)
        return {'id': f'x-{n}-{kind}', 'name': kind, 'kind': kind, 'make_kind': 'long' if kind == 'long' else 'shorts',
                'post_at': post.isoformat(), 'label': 'x', 'due': True}

    # -- review 1/3: the top 8 were cut before the guards
    def test_an_eligible_idea_below_rank_8_is_reached_and_blocked_ideas_cost_no_quota(self):
        rows = [fear(n + 1, f'Ship {n}', score_=90 - n) for n in range(8)]
        rows.append(fear(50, 'Borley Rectory', pillar='hauntings and haunted places', form='haunted_place', score_=60))
        youtube = FakeYouTube()
        brain = self.make_brain(FakeBank(rows, [explore(200, 'Tunguska event')]), youtube=youtube)
        first = brain.make()
        self.auto.finish(first['run']['id'], posted=True)
        self.assertEqual(first['decision']['pillar'], 'disappearances')
        searched = len(youtube.searches())
        self.clock.forward(days=2)
        second = brain.decide(spend=True, slot=self.slot('long'))
        self.assertTrue(second['ok'], second)
        self.assertEqual(second['case'], 'Borley Rectory')
        self.assertEqual(youtube.searches()[searched:], ['Borley Rectory'])   # no check for a blocked idea

    # -- review 3: 'ready' counted ideas that could not fill the slot
    def test_a_lane_of_unusable_ideas_is_refreshed(self):
        rows = [fear(1, 'Dyatlov Pass incident', pillar='unexplained deaths and survival', sensitive=True, score_=80),
                fear(2, 'Somerton Man', pillar='unexplained deaths and survival', sensitive=True, score_=75),
                fear(3, 'Thin One', pillar='legends and cryptids', doc=0.3, score_=60),
                fear(4, 'Thin Two', pillar='legends and cryptids', doc=0.2, score_=40)]
        bank = FakeBank(rows, [])
        brain = self.make_brain(bank)
        self.clock.forward(days=4)                  # the last refresh was 4 days ago
        brain.decide(spend=True, auto=True, slot=self.slot('long'))
        self.assertEqual(bank.calls('refresh')[:1], [('refresh', CORE_NICHE, 'fear')])

    # -- review 3: the same test Short could be made again and again
    def test_a_case_is_never_made_as_a_test_short_twice(self):
        rows = [fear(1, 'Kentucky meat shower', pillar='legends and cryptids', form='legend_origin', score_=60),
                fear(2, 'Mary Celeste', score_=70), fear(3, 'Bell Witch', pillar='hauntings and haunted places',
                                                     form='haunted_place', score_=50)]
        brain = self.make_brain(FakeBank(rows, []), history=False)
        cases = []
        for n in range(3):
            decision = brain.decide(spend=True, slot=self.slot('test', n))
            self.assertTrue(decision['ok'], decision)
            cases.append(decision['case'])
            result = brain.make(decision['id'])
            self.auto.finish(result['run']['id'], posted=True)
            self.clock.forward(days=1)
        self.assertEqual(len(set(cases)), 3, cases)

    # -- review 3: a fad verdict cached 8-30 days ago was ignored when YouTube could not run
    def test_an_older_cached_fad_still_keeps_an_idea_out_of_a_long_slot(self):
        rows = [fear(1, 'Kentucky meat shower', pillar='legends and cryptids', form='legend_origin', score_=95),
                fear(2, 'Mary Celeste', score_=70)]
        brain = self.make_brain(FakeBank(rows, []))
        old = self.clock.now
        self.clock.now = old - timedelta(days=12)
        brain.gaps.put('Kentucky meat shower', {'demand_yt': 0.1, 'room': 0, 'crowd': 0.2, 'fad': True})
        self.clock.now = old
        decision = brain.decide(spend=True, slot=self.slot('long'))
        self.assertEqual(decision['case'], 'Mary Celeste')
        self.assertIsNone(decision['parts']['yt'])        # the old entry is a guard only, never a score
        test = brain.decide(spend=True, slot=self.slot('test', 1))
        self.assertEqual(test['case'], 'Kentucky meat shower')   # the best fad is the test Short

    # -- review 2: the explore lane skipped the true-crime rules
    def test_crime_ideas_in_the_explainer_lane_are_refused_and_never_auto_made(self):
        idaho = {**explore(300, 'The 2022 University of Idaho student murders'),
                 'angle': 'What the evidence against the suspect shows'}
        brain = self.make_brain(FakeBank([], [idaho, explore(301, 'Tunguska event', score_=40)]))
        now = self.clock()
        self.assertEqual(brain._unsafe(idaho, 'explore', now), 'real deaths or crimes outside the checked fear list')
        self.assertEqual(brain._unsafe(explore(302, 'The Wow! signal'), 'explore', now), '')
        brain.save_settings({'auto_make': True})
        brain.tick()
        self.assertNotIn('Idaho', json.dumps(self.auto.submits))
        self.assertNotIn('Idaho', json.dumps(self.decisions()))
        # Fear lane: crime words need the 40-year rule even outside a crime pillar.
        legend = fear(7, 'Recent legend', pillar='legends and cryptids', about='A man murdered in 2015', year=2015)
        self.assertEqual(brain._unsafe(legend, 'core', now), 'less than 40 years old')

    # -- review 2: --make bypassed auto_make and the sensitive rule
    def test_the_command_line_make_follows_the_unattended_rules(self):
        rows = [fear(n + 1, case, pillar=PILLARS[n][0], form=PILLARS[n][1], sensitive=True)
                for n, case in enumerate(CASES)]
        brain = self.make_brain(FakeBank(rows))
        with self.assertRaises(MarketError) as caught:
            brain_module.cli_make(brain)
        self.assertEqual(caught.exception.status, 409)
        self.assertIn('Automatic making is off', str(caught.exception))
        brain.save_settings({'auto_make': True})
        with self.assertRaises(MarketError):
            brain_module.cli_make(brain)            # every case is sensitive: nothing unattended
        self.assertEqual(self.auto.submits, [])
        source = Path(brain_module.__file__).read_text(encoding='utf-8')
        self.assertIn('result = cli_make(brain)', source)

    # -- review 2: the owner's e-mail reached Wikipedia through check/refresh
    def test_an_email_contact_is_blanked_before_the_bank_talks_to_wikipedia(self):
        bank = topicbank.TopicBank(self.root / 'topics', runs_folder=self.root / 'runs', clock=self.clock,
                                   sleep=self.clock.sleep, contact='owner@example.com')
        self.make_brain(bank)
        self.assertEqual(bank.contact, '')
        bank.contact = 'owner@example.com'           # set again later: blanked before the next check
        wiki = FakeWiki()
        brain = self.make_brain(bank, fetch=wiki)
        bank.contact = 'owner@example.com'
        bank.add(CORE_NICHE, [gate_idea('The ship found sailing with nobody aboard', 'Mary Celeste',
                                        'disappearances')], genre='fear')
        brain.top_up('core')
        self.assertTrue(wiki.calls)
        for _, headers in wiki.calls:
            self.assertNotIn('@', headers['User-Agent'])
            self.assertNotIn('owner', headers['User-Agent'])
        kept = topicbank.TopicBank(self.root / 'topics2', contact='https://youtube.com/@channel-link')
        self.make_brain(kept)
        # A channel link is not an e-mail address, but '@' is never sent either way.
        self.assertEqual(kept.contact, '')

    # -- reviews 1/2: YouTube-derived parts were kept past 30 days from their fetch
    def test_youtube_parts_expire_30_days_after_the_fetch(self):
        brain = self.make_brain(FakeBank())
        now = self.clock()
        rows = [
            {'id': 'a' * 12, 'made_at': (now - timedelta(days=25)).isoformat(),
             'query_checked': (now - timedelta(days=31)).isoformat(), 'parts': {'yt': 0.9, 'bank': 0.5},
             'flags': {'fad': False, 'saturated': False}},
            {'id': 'b' * 12, 'made_at': (now - timedelta(days=30, hours=23)).isoformat(), 'parts': {'yt': 0.9}},
            {'id': 'c' * 12, 'made_at': (now - timedelta(days=29)).isoformat(),
             'query_checked': (now - timedelta(days=29)).isoformat(), 'parts': {'yt': 0.9}},
        ]
        brain._write_decisions(rows)
        saved = {row['id']: row for row in brain._decisions()}
        self.assertIsNone(saved['a' * 12]['parts']['yt'])
        self.assertEqual(saved['a' * 12]['parts']['bank'], 0.5)
        self.assertNotIn('fad', saved['a' * 12]['flags'])
        self.assertIsNone(saved['b' * 12]['parts']['yt'])
        self.assertEqual(saved['c' * 12]['parts']['yt'], 0.9)

    def test_a_teaser_keeps_the_long_videos_fetch_time(self):
        brain = self.make_brain(FakeBank(six_rows()), youtube=FakeYouTube())
        first = brain.make()
        self.auto.finish(first['run']['id'])
        long_row = next(row for row in self.decisions() if row.get('run_id'))
        self.assertIsNotNone(long_row['parts']['yt'])
        self.clock.now = THU
        teaser = brain.decide(spend=True)
        self.assertEqual(teaser['slot_kind'], 'teaser')
        self.assertEqual(teaser['query_checked'], long_row['query_checked'])
        self.clock.now = datetime.fromisoformat(long_row['query_checked']) + timedelta(days=30, minutes=1)
        saved = {row['id']: row for row in brain._decisions()}
        self.assertIsNone(saved[teaser['id']]['parts']['yt'])

    # -- review 2: the page payloads carried YouTube-derived numbers
    def test_page_payloads_hold_no_scores_or_youtube_values(self):
        brain = self.make_brain(FakeBank(six_rows()), youtube=FakeYouTube())
        brain.decide(spend=True)
        for shown in (brain.preview(), brain.status()['next']):
            self.assertIsNotNone(shown)
            for key in ('parts', 'final', 'market_only', 'query_checked'):
                self.assertNotIn(key, shown)
            self.assertFalse({'fad', 'saturated'} & set(shown.get('flags') or {}))
            for item in shown['alternatives']:
                self.assertNotIn('final', item)
        result = brain.make()
        self.assertNotIn('parts', result['decision'])
        self.assertIsNotNone(next(row for row in self.decisions() if row.get('run_id'))['parts']['yt'])

    # -- review 2: an old frozen decision started without a re-check
    def test_an_old_or_withdrawn_decision_is_not_started(self):
        bank = FakeBank(six_rows())
        brain = self.make_brain(bank)
        decision = brain.decide(spend=True)
        bank.set_status(CORE_NICHE, decision['idea_id'], 'skipped')
        with self.assertRaises(MarketError) as caught:
            brain.make(decision['id'])
        self.assertEqual(caught.exception.status, 409)
        self.assertIn('no longer on the list', str(caught.exception))
        again = brain.decide(spend=True)
        self.clock.now = datetime.fromisoformat(again['post_at']) + timedelta(minutes=1)
        with self.assertRaises(MarketError) as caught:
            brain.make(again['id'])
        self.assertIn('slot has passed', str(caught.exception))
        self.assertEqual(self.auto.submits, [])

    # -- review 1: failing most-read titles took every news place every day
    def test_most_read_titles_are_sent_to_the_gate_once_and_list_pages_never(self):
        titles = ['Deaths in 2026', 'Killing of Brian Thompson', 'Murder of Someone Recent', 'Squid Game',
                  'Lists of shipwrecks', 'Murder of Old Case', 'Haunting of Old House', 'Legend of Old Ghost']

        def fetch(url, headers):
            if '/featured/' in url:
                arts = [{'titles': {'normalized': t}, 'namespace': {'id': 0}} for t in titles]
                return 200, json.dumps({'mostread': {'articles': arts}}).encode()
            return 200, json.dumps({'events': []}).encode()
        bank = FakeBank(six_rows())
        brain = self.make_brain(bank, fetch=fetch)
        for _ in range(3):
            brain._feeds(self.clock())
            self.clock.forward(days=1)
        added = [entry[5] for entry in bank.calls('add')]
        self.assertEqual(added[0], ['Killing of Brian Thompson', 'Murder of Someone Recent', 'Murder of Old Case'])
        self.assertEqual(added[1], ['Haunting of Old House', 'Legend of Old Ghost'])
        self.assertEqual(len(added), 2)                  # day 3: nothing new to send
        self.assertNotIn('Deaths in 2026', json.dumps(added))
        self.assertNotIn('Lists of shipwrecks', json.dumps(added))

    # -- review 3: a year-old bank spike read as 'in the news'
    def test_an_old_bank_spike_is_not_news(self):
        rows = [fear(1, 'Mary Celeste', spike=True)]
        brain = self.make_brain(FakeBank(rows))
        decision = brain.decide(spend=True, slot=self.slot('long'))
        self.assertNotIn('in the news', decision['reason'])
        self.assertNotIn('spike', decision['flags'])

    # -- review 3: alternatives printed the chosen pick's minutes
    def test_alternatives_show_their_own_length(self):
        rows = six_rows()
        rows[1]['thin'] = True
        brain = self.make_brain(FakeBank(rows))
        decision = brain.decide(spend=True, slot=self.slot('long'))
        self.assertIn('long 15 min', decision['reason'])
        thin = next(item for item in decision['alternatives'] if item['idea_id'] == rows[1]['id'])
        self.assertIn('long 10 min', thin['reason'])

    # -- reviews 1/3: the teaser slot was lost when the tick hour fell between 12:00 and 15:00 ET
    def test_every_slot_is_made_whatever_the_tick_hour(self):
        for local, hour in ((quota.ist, 23), (quota.ist, 14), (quota.eastern, 14), (quota.eastern, 0)):
            with self.subTest(hour=hour, local=local.__name__):
                self.folder = self.root / f'market-{local.__name__}-{hour}'
                self.clock.now = datetime(2027, 1, 4, 0, 0, tzinfo=timezone.utc)   # a Monday
                rows = [fear(n + 1, f'Case {n}', pillar=PILLARS[n % 6][0], form=PILLARS[n % 6][1], score_=90 - n)
                        for n in range(18)]
                brain = self.make_brain(FakeBank(rows), local=local)
                brain.save_settings({'auto_make': True, 'hour': hour})
                end = self.clock.now + timedelta(days=8)
                while self.clock.now < end:
                    brain.tick()
                    for run in self.auto.runs.values():
                        if run['status'] == 'queued':
                            self.auto.finish(run['id'], posted=True)
                    self.clock.forward(hours=1)
                made = [(row['slot'][11:], row['slot_kind']) for row in self.decisions() if row.get('run_id')]
                self.assertIn(('long1', 'long'), made)
                self.assertIn(('teaser', 'teaser'), made)
                self.assertIn(('long2', 'long'), made)
                for row in self.decisions():
                    if row.get('run_id') and row['kind'] == 'long':
                        lead = datetime.fromisoformat(row['post_at']) - datetime.fromisoformat(row['started_at'])
                        self.assertGreaterEqual(lead, timedelta(hours=12))


class SeedTests(unittest.TestCase):
    def test_seed_cases_are_valid_bank_ideas_without_blocked_words(self):
        names = {seed['wikipedia'] for seed in SEED_CASES}
        for blocked in ('Hinterkaifeck', 'Villisca', 'Zodiac', 'Black Dahlia', 'Lake Bodom', 'Elisa Lam'):
            self.assertFalse(any(blocked in name for name in names))
        for seed in SEED_CASES + EXPLORE_SEEDS:
            words = ' '.join(str(seed[key]) for key in ('topic', 'angle', 'hook_promise', 'payoff', 'wikipedia'))
            self.assertIsNone(topicbank.YOUNG.search(words), words)
            self.assertIsNone(topicbank.SUICIDE.search(words), words)
            self.assertGreaterEqual(seed['hookability'], topicbank.MIN_HOOKABILITY)
            self.assertIn(seed['format'], topicbank.FORMATS)
        for seed in SEED_CASES:
            self.assertIn(seed['pillar'], topicbank.FEAR_PILLARS)
            self.assertIn(seed['format'], score.ANGLES)
        self.assertEqual(len(SEED_CASES), 20)
        self.assertEqual(len(EXPLORE_SEEDS), 10)

    def test_no_key_or_email_text_in_the_market_brain(self):
        text = Path(brain_module.__file__).read_text(encoding='utf-8')
        self.assertNotIn('@gmail', text)
        self.assertNotIn('AIza', text)
        self.assertNotIn('sk-ant', text)


if __name__ == '__main__':
    unittest.main()
