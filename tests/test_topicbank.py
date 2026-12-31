"""The idea bank with a fake Claude, a fake YouTube, fake public sites and a fake clock: no network, no credits."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
from uuid import uuid4

from claude_ai import AIError
from discover import DiscoveryError, YouTube
from seo.nlp import similarity
import topicbank
from topicbank import (CLOSE, DUPLICATE, MAX_IDEAS, TOPIC_SCHEMA, TOPIC_SYSTEM, USER_AGENT, TopicBank, TopicError,
                       clean_idea, demand, demand_words, http_fetch, label_of, score, similar, site_for, slug_of,
                       stamp, topic_prompt, wiki_url, wiki_views, youtube_evidence)

START = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
NICHE = 'Personal Finance'
BIG_VIEWS = 7_654_321      # Numbers this unusual are easy to look for where they must never appear.
BIG_SUBSCRIBERS = 1_234


class FakeClock:
    """Time that moves only when told to, or when the bank 'sleeps'."""

    def __init__(self, now=START):
        self.now, self.slept = now, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += timedelta(seconds=seconds)

    def forward(self, **amount):
        self.now += timedelta(**amount)


class FakeEngine:
    name = 'claude'

    def __init__(self, answer=None, error=None):
        self.answer, self.error = answer, error
        self.labels, self.prompts, self.options, self.systems, self.schemas = [], [], [], [], []

    def ask_json(self, system, prompt, schema, **options):
        self.labels.append(options['label'])
        self.prompts.append(prompt)
        self.options.append(options)
        self.systems.append(system)
        self.schemas.append(schema)
        if self.error:
            raise self.error
        return self.answer


def video_item(number, title, *, views, days_old=30, channel=None, language='en', live='none', now=START):
    published = (now - timedelta(days=days_old)).strftime('%Y-%m-%dT%H:%M:%SZ')
    return {'id': f'vid{number:08d}',
            'snippet': {'title': title, 'publishedAt': published, 'channelId': channel or f'UC{number:022d}',
                        'liveBroadcastContent': live, 'defaultAudioLanguage': language},
            'statistics': {'viewCount': str(views)}}


def library(now=START):
    """40 usable videos (the first is the outlier), and four that must be left out."""
    videos = [video_item(0, 'Best <b>outlier</b> video', views=BIG_VIEWS, now=now)]
    videos += [video_item(n, f'Video title {n}', views=20_000 + n * 1_111, now=now) for n in range(1, 40)]
    videos += [video_item(40, 'TOO NEW', views=900_000, days_old=2, now=now),
               video_item(41, 'TOO SMALL', views=5_000, now=now),
               video_item(42, 'NOT ENGLISH', views=900_000, language='de', now=now),
               video_item(43, 'LIVE NOW', views=900_000, live='live', now=now)]
    return videos


class FakeYouTube:
    """Answers search, videos and channels like the Data API, and counts what was asked."""

    def __init__(self, videos=None, error=None):
        self.videos = {video['id']: video for video in (library() if videos is None else videos)}
        self.error, self.calls = error, []

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        if self.error:
            raise self.error
        if endpoint == 'search':
            ids = sorted(self.videos)
            half = ids[::2] if params['videoDuration'] == 'medium' else ids[1::2]
            return {'items': [{'id': {'videoId': video_id}} for video_id in half]}
        if endpoint == 'videos':
            return {'items': [self.videos[i] for i in params['id'].split(',') if i in self.videos]}
        if endpoint == 'channels':
            rows = []
            for channel in params['id'].split(','):
                number = int(channel[2:])
                rows.append({'id': channel, 'statistics': {
                    'subscriberCount': str(BIG_SUBSCRIBERS if number == 0 else 50_000 + number),
                    'hiddenSubscriberCount': number == 7}})
            return {'items': rows}
        raise AssertionError(endpoint)

    def count(self, endpoint):
        return sum(name == endpoint for name, _ in self.calls)


def wiki_body(views=None):
    views = views or [1_000] * 12
    return json.dumps({'items': [{'timestamp': f'2026{month:02d}0100', 'views': count}
                                 for month, count in enumerate(views, 1)]}).encode()


QUESTIONS = [{'title': 'What&#39;s an emergency fund <i>for</i>?', 'view_count': 432_100, 'score': 900},
             {'title': 'Is it better to pay off debt or invest?', 'view_count': 100_000, 'score': 800},
             {'title': 'How do index funds work?', 'view_count': 1_000, 'score': 700}]


class FakeFetch:
    """The two public sites. wiki maps an article (as in the link) to a status, a list of statuses in turn, or
    a list of 12 monthly view counts given as a tuple."""

    def __init__(self, clock, *, questions=QUESTIONS, wiki=None, down=False):
        self.clock, self.questions, self.wiki, self.down = clock, questions, dict(wiki or {}), down
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers), self.clock.now))
        if self.down:
            raise OSError('no network')
        if 'api.stackexchange.com' in url:
            return 200, json.dumps({'items': self.questions}).encode()
        title = urllib.parse.unquote(url.split('/user/')[1].split('/monthly/')[0])
        answer = self.wiki.get(title, 200)
        if isinstance(answer, list):
            answer = answer.pop(0) if answer else 200
        if isinstance(answer, tuple):
            return 200, wiki_body(list(answer))
        return (200, wiki_body()) if answer == 200 else (answer, b'')

    def to(self, host):
        return [call for call in self.calls if host in call[0]]


def idea(topic, **fields):
    item = {'topic': topic, 'angle': '', 'pillar': 'Saving', 'format': 'explainer', 'lane': 'core',
            'timing': 'evergreen', 'month': 0, 'hook_promise': 'The first ten seconds prove it.',
            'payoff': 'They leave with a plan.', 'sensitive': False, 'fit': 7, 'hookability': 7,
            'demand_guess': 5}
    item.update(fields)
    return item


def distinct(count, prefix='idea', **fields):
    """Ideas that share no word, so none is a duplicate of another."""
    return [idea(f'{prefix}{n}alpha {prefix}{n}beta {prefix}{n}gamma', **fields) for n in range(count)]


def claude_ideas(count=6, **fields):
    names = ['Compound interest', 'Index fund', 'Credit score', 'Inflation', 'Mortgage', 'Pension', 'Tax bracket',
             'Overdraft', 'Insurance', 'Dividend']
    ideas = []
    for n in range(count):
        ideas.append(idea(f'subject{n}alpha subject{n}beta subject{n}gamma', angle=f'angle{n}delta angle{n}epsilon',
                          pillar=('Saving', 'Debt', 'Investing')[n % 3], wikipedia=names[n] if n < len(names) else f'Article {n}',
                          evidence=[], **fields))
    return ideas


class BankCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name) / 'outputs' / 'autopilot'
        self.folder = self.runs / 'topics'
        self.clock = FakeClock()
        self.bank = self.new_bank()
        # Nothing here may touch the network: the real fetch and urllib fail loudly if something tries.
        for target in ('topicbank.http_fetch', 'urllib.request.urlopen'):
            blocker = patch(target, side_effect=AssertionError('a test tried to use the network'))
            blocker.start()
            self.addCleanup(blocker.stop)

    def new_bank(self):
        return TopicBank(self.folder, clock=self.clock, sleep=self.clock.sleep)

    def saved(self, niche=NICHE):
        return json.loads(self.bank.path(niche).read_text(encoding='utf-8'))

    def stored(self, topic, niche=NICHE):
        return next(item for item in self.saved(niche)['ideas'] if item['topic'] == topic)

    def write_run(self, niche, topic, title, *, status='ready', created=None, raw=None):
        run_id = uuid4().hex
        folder = self.runs / run_id
        folder.mkdir(parents=True)
        run = {'id': run_id, 'niche': niche, 'status': 'ready', 'created_at': created or stamp(self.clock.now),
               'shorts': [{'topic': topic, 'title': title, 'keyword': 'money', 'status': status}]}
        if raw is None:
            (folder / 'run.json').write_text(json.dumps(run), encoding='utf-8')
        else:
            (folder / 'run.json').write_bytes(raw)
        return run_id

    def topics(self, niche=NICHE):
        return [item['topic'] for item in self.bank.payload(niche, shown=500)['ideas']]


class AddTests(BankCase):
    def test_the_cached_similarity_is_the_repos_similarity(self):
        for a, b in (('compound interest explained', 'compound interest explained simply'),
                     ('emergency fund mistakes', 'why your emergency fund fails'), ('a beginner guide', 'learn the basics'),
                     ('index funds vs ETFs', 'the cost of index funds'), ('', 'anything'), ('the of and', 'is to')):
            self.assertAlmostEqual(similar(a, b), similarity(a, b), places=9)

    def test_the_same_subject_is_added_once_and_a_different_one_stays(self):
        self.assertEqual(len(self.bank.add(NICHE, [idea('compound interest explained')])), 1)
        self.assertGreaterEqual(similar('compound interest explained', 'compound interest explained simply'), DUPLICATE)
        self.assertEqual(self.bank.add(NICHE, [idea('compound interest explained simply')]), [])
        self.assertEqual(self.bank.add(NICHE, [idea('Compound Interest, Explained!')]), [])  # The same words exactly.
        self.assertEqual(len(self.bank.add(NICHE, [idea('emergency fund mistakes')])), 1)
        self.assertGreaterEqual(similar('emergency fund mistakes', 'why your emergency fund fails'), CLOSE)
        self.assertEqual(self.bank.add(NICHE, [idea('why your emergency fund fails')]), [])
        self.assertEqual(len(self.bank.add(NICHE, [idea('index funds vs ETFs')])), 1)
        self.assertEqual(sorted(self.topics()), ['compound interest explained', 'emergency fund mistakes', 'index funds vs ETFs'])
        # A long angle does not hide that the subject is the same.
        again = idea('compound interest explained', angle='How small monthly deposits quietly grow into a large sum '
                     'over thirty years, shown with one worked example and one picture of a snowball')
        self.assertEqual(self.bank.add(NICHE, [again]), [])

    def test_of_two_new_ideas_on_one_subject_the_better_one_is_kept(self):
        added = self.bank.add(NICHE, [idea('why budgets fail every month', fit=4), idea('why budgets fail every month again', fit=9),
                                      idea('how pensions grow')])
        self.assertEqual(sorted(item['topic'] for item in added), ['how pensions grow', 'why budgets fail every month again'])

    def test_skipped_reserved_and_made_ideas_block_a_repeat(self):
        first = self.bank.add(NICHE, [idea('credit score myths'), idea('renting versus buying a home'),
                                      idea('how overdraft fees work')])
        ids = {item['topic']: item['id'] for item in first}
        self.bank.set_status(NICHE, ids['credit score myths'], 'skipped')
        self.bank.reserve(NICHE, ids['renting versus buying a home'], 'run-a')
        self.bank.reserve(NICHE, ids['how overdraft fees work'], 'run-b')
        self.bank.finish(NICHE, 'run-b', 'Overdraft fees, explained')
        again = [idea('credit score myths busted'), idea('renting versus buying a home today'), idea('how overdraft fees work now')]
        self.assertEqual(self.bank.add(NICHE, again), [])

    def test_an_idea_close_to_a_made_video_is_kept_but_marked_and_ranked_lower(self):
        self.write_run(NICHE, 'Emergency funds', 'Why your emergency fund keeps disappearing')
        close, far = idea('emergency fund rules for couples'), idea('how pensions grow quietly')
        made = self.bank.made_topics(NICHE)
        near = topicbank.nearest(clean_idea(close), made)[0]
        self.assertTrue(CLOSE <= near < DUPLICATE, near)
        added = {item['topic']: item for item in self.bank.add(NICHE, [close, far])}
        self.assertEqual(added[close['topic']]['close_to'], 'Why your emergency fund keeps disappearing')
        self.assertEqual(added[far['topic']]['close_to'], '')
        self.assertLess(self.stored(close['topic'])['score'], self.stored(far['topic'])['score'])
        # The same subject as the made video is not added at all.
        self.assertEqual(self.bank.add(NICHE, [idea('why your emergency fund keeps disappearing')]), [])

    def test_an_idea_is_dropped_once_the_channel_has_made_that_video_another_way(self):
        self.bank.add(NICHE, [idea('compound interest explained'), idea('how pensions grow')])
        self.write_run(NICHE, 'Compound interest explained', 'Compound interest, explained with one snowball')
        self.assertEqual(self.topics(), ['how pensions grow'])

    def test_the_list_stops_at_150_dropping_skipped_then_the_weakest(self):
        strong = distinct(MAX_IDEAS, fit=8)
        added = self.bank.add(NICHE, strong)
        self.assertEqual(len(added), MAX_IDEAS)
        skipped = [added[0]['id'], added[1]['id']]
        for idea_id in skipped:
            self.bank.set_status(NICHE, idea_id, 'skipped')
        self.bank.add(NICHE, distinct(2, 'more', fit=8))
        ideas = self.saved()['ideas']
        self.assertEqual(len(ideas), MAX_IDEAS)
        self.assertFalse({item['id'] for item in ideas} & set(skipped))  # Skipped ideas went first.
        # With nothing skipped left, the lowest-scored new ideas go: weak newcomers never push out better ones.
        self.assertEqual(self.bank.add(NICHE, distinct(50, 'weak', fit=2)), [])
        best = self.bank.add(NICHE, distinct(5, 'best', fit=10))
        self.assertEqual(len(best), 5)
        ideas = self.saved()['ideas']
        self.assertEqual(len(ideas), MAX_IDEAS)
        self.assertEqual(sum(item['topic'].startswith('best') for item in ideas), 5)
        self.assertFalse(any(item['topic'].startswith('weak') for item in ideas))

    def test_made_ideas_do_not_use_up_the_150(self):
        added = self.bank.add(NICHE, distinct(MAX_IDEAS))
        self.bank.reserve(NICHE, added[0]['id'], 'run-a')
        self.bank.finish(NICHE, 'run-a', 'A made title')
        self.assertEqual(len(self.bank.add(NICHE, distinct(1, 'extra'))), 1)
        ideas = self.saved()['ideas']
        self.assertEqual(len(ideas), MAX_IDEAS + 1)
        self.assertEqual(sum(item['status'] == 'made' for item in ideas), 1)

    def test_text_is_cleaned_of_angle_brackets_and_cut_to_length(self):
        raw = idea('<b>Why budgets fail</b>', angle='<script>x</script> ' + 'long ' * 100, pillar='<i>Saving</i> ' * 10,
                   hook_promise='You <u>lose</u> money', payoff='A > B', format='not a format', lane='wild',
                   timing='someday', month=40, fit=99, hookability='high', demand_guess=-3, sensitive='yes',
                   wikipedia='https://en.wikipedia.org/wiki/Personal_budget#History')
        added = self.bank.add(NICHE, [raw, 'not an idea', {'topic': '<>'}, {'topic': ''}, None])
        self.assertEqual(len(added), 1)
        text = self.bank.path(NICHE).read_text(encoding='utf-8')
        self.assertNotIn('<', text)
        self.assertNotIn('>', text)
        saved = self.saved()['ideas'][0]
        self.assertEqual(saved['topic'], 'bWhy budgets fail/b')
        self.assertLessEqual(len(saved['angle']), 200)
        self.assertLessEqual(len(saved['pillar']), 40)
        self.assertEqual((saved['format'], saved['lane'], saved['timing'], saved['month']), ('explainer', 'core', 'evergreen', 0))
        self.assertEqual((saved['fit'], saved['hookability'], saved['demand_guess'], saved['sensitive']), (10, 6, 1, False))
        self.assertEqual(saved['wikipedia'], 'Personal budget')
        self.assertRegex(saved['id'], r'^[0-9a-f]{12}$')
        self.assertEqual((saved['status'], saved['source'], saved['run_id']), ('new', 'plan', None))

    def test_a_plans_spare_ideas_get_the_unknown_ratings(self):
        self.bank.add(NICHE, [{'topic': 'why savings accounts lose value', 'angle': 'Inflation eats it.',
                               'pillar': 'Saving', 'format': 'hidden_cost', 'hook_promise': 'p', 'payoff': 'q',
                               'sensitive': True}], source='plan')
        added = self.stored('why savings accounts lose value')
        self.assertEqual((added['fit'], added['hookability'], added['demand_guess']), (7, 6, 5))
        self.assertEqual((added['format'], added['sensitive'], added['source']), ('hidden_cost', True, 'plan'))

    def test_a_trending_topic_keeps_our_idea_text_but_never_the_youtube_numbers(self):
        added = self.bank.add(NICHE, [{'topic': 'the new savings rate cut', 'why': 'Three videos passed 900,000 views a day.',
                                       'short_idea': 'What a rate cut does to your savings.'}], source='discover')[0]
        self.assertEqual((added['timing'], added['source']), ('timely', 'discover'))
        self.assertEqual(added['angle'], 'What a rate cut does to your savings.')
        self.assertNotIn('900,000', self.bank.path(NICHE).read_text(encoding='utf-8'))

    def test_a_save_survives_a_file_that_is_busy_for_a_moment(self):
        real, attempts = os.replace, []

        def busy_twice(source, target):
            attempts.append(target)
            if len(attempts) <= 2:
                raise PermissionError('in use')
            return real(source, target)

        with patch('topicbank.os.replace', side_effect=busy_twice):
            self.bank.add(NICHE, [idea('how pensions grow')])
        self.assertEqual(len(attempts), 3)
        self.assertEqual(self.clock.slept, [0.05, 0.1])
        self.assertEqual([item['topic'] for item in self.saved()['ideas']], ['how pensions grow'])
        # A file that stays busy is an error, and neither the old list nor the folder is harmed.
        before = self.bank.path(NICHE).read_text(encoding='utf-8')
        with patch('topicbank.os.replace', side_effect=PermissionError('in use')):
            with self.assertRaises(PermissionError):
                self.bank.add(NICHE, [idea('index funds vs ETFs')])
        self.assertEqual(self.bank.path(NICHE).read_text(encoding='utf-8'), before)
        self.assertEqual([path.name for path in self.folder.iterdir()], ['personal-finance.json'])

    def test_each_niche_has_its_own_file_under_the_topics_folder(self):
        self.bank.add(NICHE, [idea('how pensions grow')])
        self.bank.add('Home  workouts!', [idea('push ups every day')])
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ['home-workouts.json', 'personal-finance.json'])
        self.assertEqual(self.bank.path(NICHE), self.folder / 'personal-finance.json')
        self.assertEqual(self.saved()['version'], 1)
        self.assertEqual(self.saved()['niche'], NICHE)
        self.assertEqual(self.topics('personal finance'), ['how pensions grow'])
        self.assertEqual(self.topics('personal-finance'), ['how pensions grow'])  # The slug opens the same list.
        self.assertEqual(slug_of(slug_of('A' * 59 + ' - niche')), slug_of('A' * 59 + ' - niche'))
        self.assertEqual(slug_of('con'), 'con-niche')  # Windows cannot have a file called con.json.
        self.assertRegex(slug_of('తెలుగు'), r'^niche-[0-9a-f]{12}$')
        # Looking at a niche does not leave a file behind.
        self.bank.payload('gardening')
        self.assertFalse(self.bank.path('gardening').exists())

    def test_looking_at_a_list_does_not_rewrite_its_file(self):
        self.bank.add(NICHE, distinct(3) + [idea('the new savings rate cut', timing='timely')])
        with patch('topicbank.os.replace', side_effect=AssertionError('the file was rewritten')):
            self.bank.payload(NICHE)
            self.bank.next(NICHE)
            self.bank.made_titles(NICHE)
            self.new_bank().payload(NICHE)
            self.assertEqual(self.new_bank().release_orphans(), 0)
        self.assertEqual(list(self.saved()['ideas'][0])[:2], ['id', 'topic'])

    def test_a_broken_file_is_a_fresh_start_not_a_crash(self):
        self.folder.mkdir(parents=True)
        self.bank.path(NICHE).write_text('{"ideas": [{"id": "zz", "topic": 5}, 7], "pillars": "x", "picks": "many"', encoding='utf-8')
        self.assertEqual(self.bank.payload(NICHE)['ideas'], [])
        self.bank.path(NICHE).write_text(json.dumps({'ideas': [{'id': 'zz'}, 7, {'id': 'a' * 12, 'topic': 'kept idea here'}],
                                                     'pillars': 'x', 'picks': 'many'}), encoding='utf-8')
        self.assertEqual(self.topics(), ['kept idea here'])

    def test_many_threads_adding_at_once_lose_nothing(self):
        def work(number):
            self.bank.add(NICHE, distinct(5, f'thread{number}x'))

        threads = [threading.Thread(target=work, args=(number,)) for number in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(self.saved()['ideas']), 40)


class HistoryTests(BankCase):
    def test_every_saved_run_is_read_not_only_the_newest_forty(self):
        for number in range(45):
            niche = ('Personal Finance', 'personal finance', 'PERSONAL  FINANCE')[number % 3]
            self.write_run(niche, f'Subject number {number}', f'Title number {number}',
                           created=stamp(START - timedelta(days=400 - number)))
        self.write_run('Home workouts', 'Push ups', 'Push ups every day')
        self.write_run('Personal finance tips', 'Other niche', 'Another niche entirely')
        self.write_run(NICHE, 'Never finished', 'A video that failed', status='error')
        self.write_run(NICHE, 'Broken', 'Broken', raw=b'{"niche": "Personal Finance", "shorts": [')
        self.write_run(NICHE, 'Not text', 'Not text', raw=b'\xff\xfe\x00 not utf-8')
        self.write_run(NICHE, 'Odd', 'Odd', raw=b'{"niche": "Personal Finance", "shorts": 5}')
        self.write_run(NICHE, 'List', 'List', raw=b'[1, 2, 3]')
        made = self.bank.made_topics(NICHE)
        self.assertEqual(len(made), 45)
        self.assertEqual([entry['topic'] for entry in made][:2], ['Subject number 0', 'Subject number 1'])  # Oldest first.
        self.assertEqual(made[0]['keyword'], 'money')
        titles = self.bank.made_titles(NICHE, 60)
        self.assertEqual(len(titles), 45)
        self.assertEqual(titles[0], 'Subject number 44 | Title number 44')  # Newest first.
        self.assertEqual(len(self.bank.made_titles(NICHE, 10)), 10)
        self.assertEqual(len(self.bank.made_topics('home workouts')), 1)
        self.assertEqual(self.bank.made_topics('gardening'), [])

    def test_a_new_or_changed_run_is_noticed(self):
        self.assertEqual(self.bank.made_topics(NICHE), [])
        run_id = self.write_run(NICHE, 'First subject', 'First title', status='making')
        self.assertEqual(self.bank.made_topics(NICHE), [])  # Not finished yet.
        path = self.runs / run_id / 'run.json'
        run = json.loads(path.read_text(encoding='utf-8'))
        run['shorts'][0].update(status='ready', title='First title, finished')
        path.write_text(json.dumps(run), encoding='utf-8')
        self.assertEqual([entry['title'] for entry in self.bank.made_topics(NICHE)], ['First title, finished'])
        self.clock.forward(minutes=1)
        self.write_run(NICHE, 'Second subject', 'Second <b>title</b>')
        self.assertEqual([entry['title'] for entry in self.bank.made_topics(NICHE)][-1], 'Second btitle/b')
        path.unlink()
        self.assertEqual(len(self.bank.made_topics(NICHE)), 1)

    def test_a_made_idea_is_history_even_after_its_run_is_deleted(self):
        added = self.bank.add(NICHE, [idea('how pensions grow')])[0]
        self.bank.reserve(NICHE, added['id'], 'a' * 32)
        self.bank.finish(NICHE, 'a' * 32, 'How your pension really grows')
        self.assertEqual(self.bank.made_titles(NICHE), ['how pensions grow | How your pension really grows'])
        self.assertEqual(self.new_bank().made_titles(NICHE), ['how pensions grow | How your pension really grows'])


class ScoreTests(BankCase):
    def test_the_score_follows_the_formula(self):
        plain = clean_idea(idea('how pensions grow', fit=8, hookability=6, demand_guess=5))
        self.assertAlmostEqual(demand(plain), 0.6 * 5 / 10)  # No evidence: a guess counts for 0.6 of itself.
        self.assertEqual(score(plain), round(100 * (0.30 * 0.3 + 0.25 * 0.8 + 0.25 * 0.6 + 0.20 * 1)))
        self.assertAlmostEqual(demand(clean_idea(idea('x', demand_guess=10))), 0.6)
        # Novelty: an idea close to a made video loses up to 20 points.
        made = [{'topic': 'Pensions', 'title': 'How pensions grow'}]
        self.assertEqual(score(plain, made), round(100 * (0.30 * 0.3 + 0.25 * 0.8 + 0.25 * 0.6 + 0.20 * 0)))
        self.assertEqual(score(plain, ['an unrelated subject']), score(plain))

    def test_real_evidence_beats_a_guess_and_agreeing_evidence_beats_evidence_that_disagrees(self):
        def with_evidence(**evidence):
            return clean_idea(idea('how pensions grow', demand_guess=10, evidence=evidence))

        youtube = {'strength': 0.9, 'fetched_at': stamp(START)}
        both = with_evidence(youtube=youtube, wiki={'median': 50_000, 'peak_month': 0, 'fetched_at': stamp(START)})
        split = with_evidence(youtube=youtube, wiki={'median': 150, 'peak_month': 0, 'fetched_at': stamp(START)})
        one_weak = with_evidence(wiki={'median': 1_000, 'peak_month': 0, 'fetched_at': stamp(START)})
        one_strong, guess = with_evidence(youtube=youtube), with_evidence()
        self.assertAlmostEqual(demand(both), 0.6 * 0.9 + 0.4 * (4.69897 - 2) / 3, places=4)  # Strongest first.
        self.assertAlmostEqual(demand(one_strong), 0.9)
        self.assertAlmostEqual(demand(one_weak), 1 / 3)
        self.assertAlmostEqual(demand(with_evidence(wiki={'median': 100, 'peak_month': 0})), 0.0)       # 100 views: 0.
        self.assertAlmostEqual(demand(with_evidence(wiki={'median': 100_000, 'peak_month': 0})), 1.0)   # 100k: 1.
        self.assertAlmostEqual(demand(with_evidence(questions=0.5, wiki={'median': 100_000})), 0.6 * 1 + 0.4 * 0.5)
        self.assertGreater(score(both), score(split))      # Two signals that agree beat two that do not,
        self.assertGreater(score(both), score(one_weak))   # and beat one weaker signal,
        self.assertGreater(score(both), score(guess))      # and any guess, even a 10.
        self.assertGreaterEqual(score(both), score(one_strong) - 1)
        self.assertEqual(demand_words(both), 'Did well on YouTube this year')
        self.assertEqual(demand_words(with_evidence(wiki={'median': 50_000})), 'Searched a lot (Wikipedia)')
        self.assertEqual(demand_words(with_evidence(questions=0.8)), 'Viewers ask this (Q&A sites)')
        self.assertEqual(demand_words(one_weak), "Claude's estimate")  # A weak signal is not called "a lot".
        self.assertEqual(demand_words(guess), "Claude's estimate")

    def test_a_seasonal_idea_gets_8_points_around_its_month(self):
        def seasonal(month):
            return clean_idea(idea('holiday spending traps', timing='seasonal', month=month))

        base = score(seasonal(6), today=START)
        self.assertEqual(score(seasonal(12), today=START), base + 8)
        self.assertEqual(score(seasonal(1), today=START), base + 8)   # January is one month from December.
        self.assertEqual(score(seasonal(11), today=START), base + 8)
        self.assertEqual(score(seasonal(10), today=START), base)
        self.assertEqual(score(seasonal(0), today=START), base)
        self.assertEqual(score(clean_idea(idea('holiday spending traps', month=12)), today=START), base)  # Not seasonal.

    def test_a_repeat_of_the_last_two_videos_format_or_pillar_loses_10_points(self):
        plain = clean_idea(idea('how pensions grow', format='ranking', pillar='Retirement'))
        base = score(plain)
        self.assertEqual(score(plain, recent=[{'format': 'ranking', 'pillar': 'Debt'}]), base - 10)
        self.assertEqual(score(plain, recent=[{'format': 'mistakes', 'pillar': 'retirement'}, {'format': 'x_vs_y', 'pillar': 'Debt'}]),
                         base - 10)
        self.assertEqual(score(plain, recent=[{'format': 'ranking', 'pillar': 'Retirement'}] * 2), base - 10)  # Once only.
        self.assertEqual(score(plain, recent=[{'format': 'mistakes', 'pillar': 'Debt'}]), base)
        # In the bank: after a "Saving" video is made, the other "Saving" ideas fall behind.
        added = self.bank.add(NICHE, [idea('how pensions grow', pillar='Saving', format='ranking'),
                                      idea('credit score myths', pillar='Debt', format='mistakes', fit=6),
                                      idea('why savings accounts lose value', pillar='Saving', format='hidden_cost')])
        before = {item['topic']: item['score'] for item in self.saved()['ideas']}
        self.bank.reserve(NICHE, added[0]['id'], 'run-a')
        self.bank.finish(NICHE, 'run-a', 'How pensions grow')
        self.assertEqual(self.stored('why savings accounts lose value')['score'], before['why savings accounts lose value'] - 10)
        self.assertEqual(self.stored('credit score myths')['score'], before['credit score myths'])
        self.assertEqual(self.bank.next(NICHE)['topic'], 'credit score myths')

    def test_an_idea_that_cannot_open_strongly_is_not_kept(self):
        added = self.bank.add(NICHE, [idea('how pensions grow', hookability=4), idea('credit score myths', hookability=5)])
        self.assertEqual([item['topic'] for item in added], ['credit score myths'])

    def test_a_timely_idea_expires_after_21_days(self):
        self.bank.add(NICHE, [idea('the new savings rate cut', timing='timely'), idea('how pensions grow')])
        self.bank.add(NICHE, [{'topic': 'tax deadline changes this month', 'short_idea': 'What moved.'}], source='discover')
        self.clock.forward(days=20)
        self.assertEqual(len(self.topics()), 3)
        self.clock.forward(days=2)
        self.assertEqual(self.topics(), ['how pensions grow'])
        self.assertEqual([item['topic'] for item in self.saved()['ideas']], ['how pensions grow'])

    def test_labels_are_strong_good_and_try(self):
        self.assertEqual([label_of(value) for value in (100, 70, 69, 55, 54, 0)], ['Strong', 'Strong', 'Good', 'Good', 'Try', 'Try'])


class ChoosingTests(BankCase):
    def test_an_empty_list_gives_nothing(self):
        self.assertIsNone(self.bank.next(NICHE))
        self.assertIsNone(self.bank.next_and_reserve(NICHE, 'run-a'))
        self.assertFalse(self.bank.path(NICHE).exists())

    def test_the_best_idea_is_next_and_every_fifth_pick_is_an_experiment(self):
        core = [idea(f'core{fit}alpha core{fit}beta', fit=fit, hookability=9) for fit in (10, 9, 8, 7, 6, 5)]
        experiments = [idea('wild1alpha wild1beta', fit=2, hookability=9, lane='experiment'),
                       idea('wild2alpha wild2beta', fit=1, hookability=9, lane='experiment')]
        self.bank.add(NICHE, core + experiments)
        self.assertEqual(self.bank.next(NICHE)['topic'], 'core10alpha core10beta')
        self.assertEqual(self.bank.next(NICHE)['topic'], 'core10alpha core10beta')  # Looking does not take it.
        picked = [self.bank.next_and_reserve(NICHE, f'run-{number}') for number in range(1, 7)]
        self.assertEqual([item['topic'].split('alpha')[0] for item in picked], ['core10', 'core9', 'core8', 'core7', 'wild1', 'core6'])
        self.assertEqual([item['status'] for item in picked], ['reserved'] * 6)
        self.assertEqual(picked[4]['run_id'], 'run-5')
        self.assertEqual(self.saved()['picks'], 6)
        self.assertEqual(self.stored('core9alpha core9beta')['run_id'], 'run-2')

    def test_the_fifth_pick_is_the_best_idea_when_there_is_no_experiment(self):
        self.bank.add(NICHE, [idea(f'core{fit}alpha core{fit}beta', fit=fit) for fit in (10, 9, 8, 7, 6, 5)])
        picked = [self.bank.next_and_reserve(NICHE, f'run-{number}')['topic'] for number in range(1, 6)]
        self.assertEqual(picked[4], 'core6alpha core6beta')

    def test_a_fresh_strong_timely_idea_jumps_the_queue(self):
        self.bank.add(NICHE, [idea('how pensions grow', fit=10, hookability=9),
                              idea('the new savings rate cut', fit=6, hookability=9, timing='timely'),
                              idea('one more passing fad', fit=1, hookability=5, timing='timely')])
        top, timely = self.stored('how pensions grow')['score'], self.stored('the new savings rate cut')['score']
        self.assertTrue(0.8 * top <= timely < top, (top, timely))
        self.assertLess(self.stored('one more passing fad')['score'], 0.8 * top)
        self.assertEqual(self.bank.next(NICHE)['topic'], 'the new savings rate cut')
        self.clock.forward(days=8)  # No longer this week's trend: it waits its turn.
        self.assertEqual(self.bank.next(NICHE)['topic'], 'how pensions grow')
        self.clock.forward(days=-8)
        self.assertEqual(self.bank.next_and_reserve(NICHE, 'run-a')['topic'], 'the new savings rate cut')
        self.assertEqual(self.saved()['picks'], 0)  # A jump does not use up a turn.
        self.assertEqual(self.bank.next_and_reserve(NICHE, 'run-b')['topic'], 'how pensions grow')
        self.assertEqual(self.saved()['picks'], 1)

    def test_reserve_then_finish_makes_it_and_reserve_then_release_returns_it(self):
        added = self.bank.add(NICHE, [idea('how pensions grow', fit=9), idea('credit score myths', pillar='Debt', format='mistakes')])
        first, second = added[0]['id'], added[1]['id']
        snapshot = self.bank.reserve(NICHE, first, 'run-a')
        self.assertEqual((snapshot['status'], snapshot['run_id'], snapshot['topic']), ('reserved', 'run-a', 'how pensions grow'))
        with self.assertRaises(TopicError) as caught:
            self.bank.reserve(NICHE, first, 'run-b')  # Taken already.
        self.assertEqual(caught.exception.status, 409)
        with self.assertRaises(TopicError):
            self.bank.reserve(NICHE, 'f' * 12, 'run-b')
        self.assertEqual(self.bank.next(NICHE)['id'], second)
        made = self.bank.finish(NICHE, 'run-a', 'How your <b>pension</b> grows')
        self.assertEqual((made['status'], made['made_title']), ('made', 'How your bpension/b grows'))
        self.assertEqual(self.stored('how pensions grow')['status'], 'made')
        self.assertEqual(self.stored('how pensions grow')['made_at'], stamp(START))
        self.assertIsNone(self.bank.finish(NICHE, 'run-a', 'Again'))
        self.assertIsNone(self.bank.finish(NICHE, 'no-such-run', 'Nothing'))
        self.bank.reserve(NICHE, second, 'run-c')
        self.assertIsNone(self.bank.next(NICHE))
        released = self.bank.release(NICHE, 'run-c')
        self.assertEqual((released['status'], released['run_id']), ('new', None))
        self.assertEqual(self.bank.next(NICHE)['id'], second)
        self.assertIsNone(self.bank.release(NICHE, 'run-c'))

    def test_an_orphan_reservation_is_released_when_the_app_starts(self):
        added = self.bank.add(NICHE, [idea('how pensions grow', fit=9), idea('credit score myths', pillar='Debt')])
        other = self.bank.add('home workouts', [idea('push ups every day')])
        self.bank.reserve(NICHE, added[0]['id'], 'run-gone')
        self.bank.reserve(NICHE, added[1]['id'], 'run-waiting')
        self.bank.reserve('home workouts', other[0]['id'], 'run-gone-too')
        restarted = self.new_bank()
        self.assertEqual(restarted.release_orphans({'run-waiting'}), 2)
        self.assertEqual(self.stored('how pensions grow')['status'], 'new')
        self.assertIsNone(self.stored('how pensions grow')['run_id'])
        self.assertEqual(self.stored('credit score myths')['status'], 'reserved')
        self.assertEqual(self.stored('push ups every day', 'home workouts')['status'], 'new')
        self.assertEqual(restarted.release_orphans({'run-waiting'}), 0)
        self.assertEqual(TopicBank(self.folder / 'nowhere', clock=self.clock).release_orphans(), 0)

    def test_skip_and_bring_back(self):
        added = self.bank.add(NICHE, [idea('how pensions grow', fit=9), idea('credit score myths', pillar='Debt')])
        first = added[0]['id']
        self.assertEqual(self.bank.set_status('personal-finance', first, 'skipped')['status'], 'skipped')
        self.assertEqual(self.topics(), ['credit score myths'])
        self.assertEqual(self.bank.payload(NICHE)['skipped'], 1)
        self.assertEqual(self.bank.set_status(NICHE, first, 'new')['status'], 'new')
        self.assertEqual(self.topics(), ['how pensions grow', 'credit score myths'])
        for status, idea_id, code in (('made', first, 422), ('skipped', '0' * 12, 404)):
            with self.assertRaises(TopicError) as caught:
                self.bank.set_status(NICHE, idea_id, status)
            self.assertEqual(caught.exception.status, code)
        self.bank.reserve(NICHE, first, 'run-a')
        with self.assertRaises(TopicError) as caught:
            self.bank.set_status(NICHE, first, 'skipped')
        self.assertEqual(caught.exception.status, 409)
        with self.assertRaises(TopicError):
            self.bank.set_status('no such niche', first, 'skipped')
        self.assertFalse(self.bank.path('no such niche').exists())


class EvidenceAgeTests(BankCase):
    def test_youtube_evidence_older_than_30_days_is_cleared_and_the_score_recomputed(self):
        evidence = {'youtube': {'strength': 0.9, 'fetched_at': stamp(START)},
                    'wiki': {'median': 1_000, 'peak_month': 0, 'fetched_at': stamp(START)}, 'questions': 0.2}
        self.bank.add(NICHE, [idea('how pensions grow', evidence=evidence)])
        added = self.stored('how pensions grow')
        self.assertEqual(added['evidence']['youtube']['strength'], 0.9)
        with_youtube = added['score']
        self.assertEqual(with_youtube, round(100 * (0.30 * (0.6 * 0.9 + 0.4 / 3) + 0.25 * 0.7 + 0.25 * 0.7 + 0.20)))
        self.clock.forward(days=29)
        self.assertEqual(self.new_bank().next(NICHE)['label'], 'Strong')
        self.assertEqual(self.stored('how pensions grow')['score'], with_youtube)
        self.assertIsNotNone(self.stored('how pensions grow')['evidence']['youtube'])
        self.clock.forward(days=2)
        self.assertEqual(self.new_bank().next(NICHE)['label'], 'Good')  # Loading the list is enough to clear it.
        saved = self.stored('how pensions grow')
        self.assertEqual(saved['score'], round(100 * (0.30 * (0.6 / 3 + 0.4 * 0.2) + 0.25 * 0.7 + 0.25 * 0.7 + 0.20)))
        self.assertLess(saved['score'], with_youtube)
        self.assertIsNone(saved['evidence']['youtube'])      # The file itself no longer holds it,
        self.assertEqual(saved['evidence']['wiki']['median'], 1_000)  # while our other signals and the idea stay.
        self.assertEqual(saved['topic'], 'how pensions grow')

    def test_evidence_with_no_readable_date_is_cleared(self):
        self.bank.add(NICHE, [idea('how pensions grow', evidence={'youtube': {'strength': 0.9, 'fetched_at': 'last week'}})])
        self.assertIsNone(self.stored('how pensions grow')['evidence']['youtube'])


class RefreshTests(BankCase):
    def refresh(self, engine=None, youtube=None, fetch=None, niche=NICHE):
        self.engine = engine or FakeEngine({'pillars': ['Saving', 'Debt', 'Investing'], 'ideas': claude_ideas()})
        self.fetch = fetch or FakeFetch(self.clock)
        return self.bank.refresh(niche, self.engine, youtube=youtube, fetch=self.fetch)

    def test_one_claude_request_with_the_evidence_as_data(self):
        self.write_run(NICHE, 'Emergency funds', 'Why your <emergency> fund keeps disappearing')
        self.bank.add(NICHE, [idea('an idea already waiting')])
        youtube = FakeYouTube()
        ideas = claude_ideas()
        ideas[0]['evidence'] = ['Y1', 'q2', 'Y999', 'nonsense', 7]
        result = self.refresh(FakeEngine({'pillars': ['Saving', 'Debt', 'Investing'], 'ideas': ideas}), youtube)
        self.assertEqual(self.engine.labels, ['Topic ideas'])
        options = self.engine.options[0]
        self.assertEqual((options['effort'], options['max_tokens']), ('medium', 7000))
        self.assertIs(self.engine.systems[0], TOPIC_SYSTEM)
        self.assertIs(self.engine.schemas[0], TOPIC_SCHEMA)
        prompt = self.engine.prompts[0]
        self.assertTrue(prompt.startswith('Niche: Personal Finance. Today: 2026-12-19.\n'))
        for tag in ('<youtube_videos>', '</youtube_videos>', '<audience_questions>', '</audience_questions>',
                    '<already_made>', '</already_made>', 'Write 20 ideas.', 'hookability 1-10', 'demand_guess 1-10, sensitive.'):
            self.assertEqual(prompt.count(tag), 1, tag)
        # Titles go in as data with their angle brackets removed; the numbers behind them do not go in at all.
        self.assertIn('{"id": "Y1", "title": "Best boutlier/b video", "age_days": 30}', prompt)
        self.assertIn('"id": "Y30"', prompt)
        self.assertNotIn('"id": "Y31"', prompt)
        for hidden in (str(BIG_VIEWS), str(BIG_SUBSCRIBERS), 'views', 'subscriber', 'strength', '432100', 'view_count',
                       'TOO NEW', 'TOO SMALL', 'NOT ENGLISH', 'LIVE NOW'):
            self.assertNotIn(hidden, prompt, hidden)
        self.assertIn('{"id": "Q1", "title": "What\'s an emergency fund ifor/i?"}', prompt)
        self.assertIn('Emergency funds | Why your emergency fund keeps disappearing', prompt)
        self.assertIn('an idea already waiting', prompt)
        self.assertEqual(result['added'], 6)
        self.assertEqual(result['notes'], [])
        # The cited evidence is scored here, from the real numbers, and only the 0-1 results are kept.
        saved = self.stored('subject0alpha subject0beta subject0gamma')
        self.assertEqual(saved['evidence']['youtube'], {'strength': round(39.5 / 40, 3), 'fetched_at': stamp(START)})
        self.assertEqual(saved['evidence']['questions'], 1.0)   # Q2 has 100,000 views.
        self.assertEqual(saved['source'], 'refresh')
        self.assertIsNone(self.stored('subject1alpha subject1beta subject1gamma')['evidence']['youtube'])
        text = self.bank.path(NICHE).read_text(encoding='utf-8')
        for hidden in (str(BIG_VIEWS), str(BIG_SUBSCRIBERS), '432100', 'Best boutlier'):
            self.assertNotIn(hidden, text)
        data = self.saved()
        self.assertEqual(data['pillars'], ['Saving', 'Debt', 'Investing'])
        self.assertEqual((data['last_refresh'], data['built_at']), (stamp(self.clock.now), stamp(START)))

    def test_youtube_is_asked_twice_for_a_year_of_medium_and_long_videos_in_the_us(self):
        youtube = FakeYouTube()
        result = self.refresh(youtube=youtube)
        searches = [params for endpoint, params in youtube.calls if endpoint == 'search']
        self.assertEqual([params['videoDuration'] for params in searches], ['medium', 'long'])
        for params in searches:
            self.assertEqual(params['q'], NICHE)
            self.assertEqual(params['publishedAfter'], (START - timedelta(days=365)).strftime('%Y-%m-%dT%H:%M:%SZ'))
            self.assertEqual((params['order'], params['regionCode'], params['relevanceLanguage'], params['maxResults'], params['type']),
                             ('viewCount', 'US', 'en', 50, 'video'))
        self.assertEqual(youtube.count('search'), 2)
        self.assertLessEqual(youtube.count('videos'), 2)
        self.assertLessEqual(youtube.count('channels'), 2)
        self.assertEqual(len(youtube.calls), youtube.count('search') + youtube.count('videos') + youtube.count('channels'))
        self.assertEqual(result['searches'], 2)
        self.assertEqual(result['youtube_units'], youtube.count('videos') + youtube.count('channels'))
        self.assertLessEqual(result['youtube_units'], 4)

    def test_a_hundred_videos_still_cost_at_most_four_units(self):
        videos = [video_item(n, f'Video title {n}', views=20_000 + n) for n in range(140)]
        youtube, used = FakeYouTube(videos), {'searches': 0, 'units': 0}
        rows = youtube_evidence(youtube, 'personal finance', START, used)
        self.assertEqual(used, {'searches': 2, 'units': 4})
        self.assertEqual(len(rows), 100)
        self.assertEqual(set(rows[0]), {'title', 'age_days', 'strength'})  # Nothing else leaves the function.
        self.assertTrue(all(0 < row['strength'] <= 1 for row in rows))
        self.assertEqual(rows, sorted(rows, key=lambda row: -row['strength']))

    def test_the_real_youtube_client_fits_and_its_key_stays_in_a_header(self):
        requests = []

        def opener(request, timeout=None):
            requests.append(request)
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
            endpoint = urllib.parse.urlsplit(request.full_url).path.rsplit('/', 1)[1]
            fake = FakeYouTube()
            return io.BytesIO(json.dumps(fake.get(endpoint, **{name: values[0] for name, values in query.items()})).encode())

        used = {'searches': 0, 'units': 0}
        rows = youtube_evidence(YouTube('secret-key', opener=opener), 'personal finance', START, used)
        self.assertEqual(len(rows), 40)
        self.assertEqual(rows[0]['title'], 'Best boutlier/b video')
        self.assertEqual(used, {'searches': 2, 'units': 2})
        self.assertTrue(all('secret-key' not in request.full_url for request in requests))
        self.assertIn('regionCode=US', requests[0].full_url)

    def test_one_question_site_call_for_a_niche_that_has_one(self):
        self.refresh()
        calls = self.fetch.to('api.stackexchange.com')
        self.assertEqual(len(calls), 1)
        url, headers, _ = calls[0]
        self.assertEqual(url, 'https://api.stackexchange.com/2.3/questions?order=desc&sort=votes&site=money&pagesize=30')
        self.assertEqual(headers['User-Agent'], USER_AGENT)
        self.assertNotIn('key', url)
        self.assertEqual([site_for(niche) for niche in ('personal finance', 'Investing for beginners', 'home workouts',
                                                         'Psychology facts', 'easy cooking', 'space and astronomy',
                                                         'world history', 'parenting tips', 'gardening', 'workspace tours')],
                         ['money', 'money', 'fitness', 'psychology', 'cooking', 'astronomy', 'history', 'parenting', None, None])

    def test_a_niche_with_no_question_site_asks_none(self):
        result = self.refresh(niche='gardening')
        self.assertEqual(self.fetch.to('api.stackexchange.com'), [])
        self.assertIn('<audience_questions>\n[]\n</audience_questions>', self.engine.prompts[0])
        self.assertEqual(result['added'], 6)

    def test_wikipedia_is_asked_politely_at_most_25_times_a_second_apart(self):
        engine = FakeEngine({'pillars': ['Saving'], 'ideas': claude_ideas(30)})
        result = self.refresh(engine)
        calls = self.fetch.to('wikimedia.org')
        self.assertEqual(len(calls), 25)
        self.assertEqual(result['wikipedia_calls'], 25)
        self.assertEqual(calls[0][0], 'https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/'
                                      'all-access/user/Compound_interest/monthly/20251201/20261130')
        for url, headers, _ in calls:
            self.assertEqual(headers['User-Agent'], 'yt_shorts-topicbank/1.0 (local desktop app)')
            self.assertEqual(set(headers), {'User-Agent', 'Accept'})  # No key, no cookie, nothing personal.
        times = [when for _, _, when in calls]
        gaps = [(later - earlier).total_seconds() for earlier, later in zip(times, times[1:])]
        self.assertTrue(all(gap >= 1.0 for gap in gaps), gaps)
        self.assertEqual(result['added'], 30)
        self.assertEqual(sum(item['evidence']['wiki'] is not None for item in self.saved()['ideas']), 25)

    def test_wikipedia_answers_become_evidence_and_a_404_is_no_evidence(self):
        ideas = claude_ideas(4)
        ideas[2].update(timing='seasonal', month=0)
        fetch = FakeFetch(self.clock, wiki={'Compound_interest': tuple([40_000] * 12), 'Index_fund': 404,
                                            'Credit_score': tuple([1_000] * 10 + [9_000, 1_000]), 'Inflation': 500})
        result = self.refresh(FakeEngine({'pillars': [], 'ideas': ideas}), FakeYouTube(), fetch)
        saved = {item['wikipedia']: item for item in self.saved()['ideas']}
        self.assertEqual(saved['Compound interest']['evidence']['wiki'],
                         {'median': 40_000, 'peak_month': 0, 'fetched_at': stamp(START)})
        self.assertIsNone(saved['Index fund']['evidence']['wiki'])
        self.assertEqual(saved['Credit score']['evidence']['wiki']['peak_month'], 11)
        self.assertEqual(saved['Credit score']['month'], 11)  # A seasonal idea with no month takes its readers' peak.
        self.assertIsNone(saved['Inflation']['evidence']['wiki'])
        self.assertGreater(saved['Compound interest']['score'], saved['Index fund']['score'])
        self.assertEqual(result['notes'], [])
        self.assertEqual(sorted(self.bank.payload(NICHE)['pillars']), ['Debt', 'Investing', 'Saving'])  # From the ideas themselves.

    def test_wikipedia_answers_are_remembered_for_30_days(self):
        fetch = FakeFetch(self.clock, wiki={'Index_fund': 404})
        self.refresh(fetch=fetch)
        self.assertEqual(len(fetch.to('wikimedia.org')), 6)
        cache = json.loads((self.folder / '_wiki_cache.json').read_text(encoding='utf-8'))
        self.assertEqual(cache['compound interest']['median'], 1_000)
        self.assertIsNone(cache['index fund']['median'])
        self.clock.forward(days=1)
        again = [dict(item, topic=f'second{n}alpha second{n}beta second{n}gamma') for n, item in enumerate(claude_ideas())]
        self.refresh(FakeEngine({'pillars': [], 'ideas': again}), fetch=fetch)
        self.assertEqual(len(fetch.to('wikimedia.org')), 6)  # Nothing asked twice, not even the missing article.
        self.assertEqual(self.stored('second0alpha second0beta second0gamma')['evidence']['wiki']['median'], 1_000)
        self.assertIsNone(self.stored('second1alpha second1beta second1gamma')['evidence']['wiki'])
        self.clock.forward(days=31)
        third = [dict(item, topic=f'third{n}alpha third{n}beta third{n}gamma') for n, item in enumerate(claude_ideas())]
        self.refresh(FakeEngine({'pillars': [], 'ideas': third}), fetch=fetch)
        self.assertEqual(len(fetch.to('wikimedia.org')), 12)
        self.assertNotIn('niche', [path.stem for path in self.folder.glob('_*')])

    def test_a_429_from_wikipedia_slows_the_pace_to_6_seconds(self):
        fetch = FakeFetch(self.clock, wiki={'Index_fund': [429, 200]})
        result = self.refresh(youtube=FakeYouTube(), fetch=fetch)
        calls = fetch.to('wikimedia.org')
        self.assertEqual(len(calls), 7)  # Six articles and one second try.
        self.assertEqual(calls[1][0], calls[2][0])
        times = [when for _, _, when in calls]
        gaps = [(later - earlier).total_seconds() for earlier, later in zip(times, times[1:])]
        self.assertEqual(gaps[0], 1.0)
        self.assertTrue(all(gap >= 6.0 for gap in gaps[1:]), gaps)
        self.assertEqual(sum(item['evidence']['wiki'] is not None for item in self.saved()['ideas']), 6)
        self.assertEqual(result['notes'], [])

    def test_wikipedia_that_stays_busy_is_left_alone(self):
        fetch = FakeFetch(self.clock, wiki={'Index_fund': 429})
        result = self.refresh(youtube=FakeYouTube(), fetch=fetch)
        self.assertEqual(len(fetch.to('wikimedia.org')), 3)
        self.assertEqual(result['added'], 6)
        self.assertEqual(result['notes'], ['Wikipedia is busy, so some ideas have no search data.'])

    def test_no_key_and_no_network_still_saves_claudes_ideas_with_notes(self):
        fetch = FakeFetch(self.clock, down=True)
        result = self.refresh(youtube=None, fetch=fetch)
        self.assertEqual(self.engine.labels, ['Topic ideas'])
        self.assertEqual(result['added'], 6)
        self.assertEqual(len(self.topics()), 6)
        self.assertEqual((result['searches'], result['youtube_units']), (0, 0))
        self.assertEqual(len(result['notes']), 3)
        self.assertIn('No YouTube key', result['notes'][0])
        self.assertIn('Q&A site could not be reached', result['notes'][1])
        self.assertIn('Wikipedia could not be reached', result['notes'][2])
        self.assertEqual(len(fetch.to('wikimedia.org')), 1)  # One failure is enough: no 25 slow retries.
        self.assertIn('<youtube_videos>\n[]\n</youtube_videos>', self.engine.prompts[0])
        self.assertTrue(all(item['evidence'] == {'youtube': None, 'wiki': None, 'questions': None}
                            for item in self.saved()['ideas']))
        self.assertEqual({item['demand'] for item in self.bank.payload(NICHE)['ideas']}, {"Claude's estimate"})

    def test_a_youtube_problem_is_a_note_not_a_failure(self):
        problem = DiscoveryError('The YouTube API daily quota is used up. It resets at midnight Pacific time.')
        result = self.refresh(youtube=FakeYouTube(error=problem))
        self.assertEqual(result['added'], 6)
        self.assertEqual(result['notes'], ['The ideas were found without YouTube data. The YouTube API daily quota is used up. '
                                           'It resets at midnight Pacific time.'])
        self.clock.forward(minutes=11)
        again = [dict(item, topic=f'second{n}alpha second{n}beta') for n, item in enumerate(claude_ideas())]
        result = self.refresh(FakeEngine({'pillars': [], 'ideas': again}), youtube=FakeYouTube(error=OSError('C:/a/private/path')))
        self.assertEqual(result['notes'], ['The ideas were found without YouTube data.'])  # Unknown errors are not echoed.

    def test_the_same_niche_is_refused_within_10_minutes(self):
        self.refresh()
        first = self.engine
        self.clock.forward(minutes=9)
        with self.assertRaises(TopicError) as caught:
            self.bank.refresh('personal  FINANCE', first, fetch=self.fetch)
        self.assertEqual(caught.exception.status, 429)
        self.assertIn('Try again in 1 minute.', str(caught.exception))
        self.assertEqual(first.labels, ['Topic ideas'])  # Claude was not asked again.
        self.assertGreater(self.bank.refresh_wait(NICHE), 0)
        self.assertEqual(self.new_bank().refresh_wait(NICHE), self.bank.refresh_wait(NICHE))  # It survives a restart.
        self.assertEqual(self.bank.refresh_wait('home workouts'), 0)
        self.bank.refresh('home workouts', first, fetch=self.fetch)  # Another niche is free to go.
        self.clock.forward(minutes=2)
        self.assertEqual(self.bank.refresh_wait(NICHE), 0)
        self.bank.refresh(NICHE, first, fetch=self.fetch)
        self.assertEqual(first.labels, ['Topic ideas'] * 3)

    def test_a_refresh_that_is_still_running_refuses_a_second_one(self):
        inner = []

        class Reentrant(FakeEngine):
            def ask_json(engine, system, prompt, schema, **options):
                try:
                    self.bank.refresh(NICHE, FakeEngine({'pillars': [], 'ideas': claude_ideas()}), fetch=self.fetch)
                except TopicError as exc:
                    inner.append(exc.status)
                return super().ask_json(system, prompt, schema, **options)

        self.fetch = FakeFetch(self.clock)
        self.bank.refresh(NICHE, Reentrant({'pillars': [], 'ideas': claude_ideas()}), fetch=self.fetch)
        self.assertEqual(inner, [429])

    def test_a_failed_claude_request_saves_nothing_and_may_be_tried_again(self):
        with self.assertRaises(AIError):
            self.refresh(FakeEngine(error=AIError('Topic ideas: Claude rate limit reached after retries.')))
        self.assertFalse(self.bank.path(NICHE).exists())
        self.assertEqual(self.bank.refresh_wait(NICHE), 0)
        with self.assertRaises(TopicError) as caught:
            self.refresh(FakeEngine({'pillars': [], 'ideas': [{'topic': ''}, 'x']}))
        self.assertEqual(caught.exception.status, 502)
        with self.assertRaises(TopicError):
            self.refresh(FakeEngine({'ideas': 'none'}))
        self.assertEqual(self.refresh()['added'], 6)

    def test_claude_is_never_asked_without_an_engine_or_a_real_niche(self):
        fetch = FakeFetch(self.clock)
        with self.assertRaises(TopicError) as caught:
            self.bank.refresh(NICHE, None, fetch=fetch)
        self.assertEqual((caught.exception.status, str(caught.exception)), (503, 'Finding ideas uses Claude, which is off here'))
        engine = FakeEngine({'pillars': [], 'ideas': claude_ideas()})
        for bad in ('', 'x', 'y' * 81):
            with self.assertRaises(TopicError) as caught:
                self.bank.refresh(bad, engine, fetch=fetch)
            self.assertEqual(caught.exception.status, 422)
        self.assertEqual((engine.labels, fetch.calls), ([], []))

    def test_later_refreshes_search_the_niches_pillars_in_turn(self):
        youtube = FakeYouTube()
        self.refresh(youtube=youtube)
        queries = []
        for number in range(1, 5):
            self.clock.forward(minutes=11)
            ideas = [dict(item, topic=f'round{number}x{n}alpha round{number}x{n}beta') for n, item in enumerate(claude_ideas())]
            self.refresh(FakeEngine({'pillars': ['Saving', 'Debt', 'Investing'], 'ideas': ideas}), youtube)
            queries.append([params['q'] for endpoint, params in youtube.calls if endpoint == 'search'][-1])
        self.assertEqual(queries, ['Personal Finance Saving', 'Personal Finance Debt', 'Personal Finance Investing',
                                   'Personal Finance Saving'])

    def test_duplicates_from_claude_are_dropped_and_said_so(self):
        self.refresh()
        self.clock.forward(minutes=11)
        result = self.refresh()
        self.assertEqual(result['added'], 0)
        self.assertIn('No new ideas this time', result['notes'][-1])
        self.assertEqual(len(self.saved()['ideas']), 6)
        weak = claude_ideas(3, hookability=3)
        self.clock.forward(minutes=11)
        self.assertEqual(self.refresh(FakeEngine({'pillars': [], 'ideas': weak}))['added'], 0)
        self.assertEqual(len(self.fetch.to('wikimedia.org')), 0)  # No lookups for ideas that will not be kept.

    def test_the_prompt_takes_at_most_60_made_rows(self):
        made = [f'Topic {n} | Title {n} <x>' for n in range(80)]
        prompt = topic_prompt('personal <b>finance</b>', START, [], [], made)
        rows = json.loads(prompt.split('<already_made>\n')[1].split('\n</already_made>')[0])
        self.assertEqual(len(rows), 60)
        self.assertEqual(rows[0], 'Topic 0 | Title 0 x')
        self.assertTrue(prompt.startswith('Niche: personal bfinance/b. Today: 2026-12-19.'))


class FetchTests(unittest.TestCase):
    """The default fetch, against a fake urlopen."""

    class Response(io.BytesIO):
        status = 200

    def test_it_sends_only_what_it_is_given_and_unzips_the_answer(self):
        seen = []

        def opener(request, timeout=None):
            seen.append((request, timeout))
            return self.Response(gzip.compress(b'{"items": []}'))

        with patch('urllib.request.urlopen', side_effect=opener):
            self.assertEqual(http_fetch('https://api.stackexchange.com/2.3/questions?site=money', {'User-Agent': USER_AGENT}),
                             (200, b'{"items": []}'))
        request, timeout = seen[0]
        self.assertEqual(dict(request.header_items()), {'Accept-encoding': 'gzip', 'User-agent': USER_AGENT})
        self.assertEqual(timeout, 15)
        with patch('urllib.request.urlopen', return_value=self.Response(b'{"plain": true}')):
            self.assertEqual(http_fetch('https://wikimedia.org/x', {}), (200, b'{"plain": true}'))

    def test_an_http_error_is_a_status_and_no_network_is_an_oserror(self):
        missing = urllib.error.HTTPError('https://wikimedia.org/x', 404, 'Not Found', None, io.BytesIO(b''))
        with patch('urllib.request.urlopen', side_effect=missing):
            self.assertEqual(http_fetch('https://wikimedia.org/x', {}), (404, b''))
        with patch('urllib.request.urlopen', side_effect=urllib.error.URLError('offline')):
            with self.assertRaises(OSError):
                http_fetch('https://wikimedia.org/x', {})
        with patch('urllib.request.urlopen', return_value=self.Response(b'\x1f\x8bnot really gzip')):
            with self.assertRaises(OSError):
                http_fetch('https://wikimedia.org/x', {})

    def test_wikipedia_links_and_answers(self):
        self.assertTrue(wiki_url('Roth IRA / 401(k)?', START).endswith('/user/Roth_IRA_%2F_401%28k%29%3F/monthly/20251201/20261130'))
        january = datetime(2027, 1, 3, tzinfo=timezone.utc)
        self.assertTrue(wiki_url('Inflation', january).endswith('/user/Inflation/monthly/20260101/20261231'))
        self.assertEqual(wiki_views(wiki_body([10, 20, 30, 40])), {'median': 25, 'peak_month': 0})
        self.assertEqual(wiki_views(wiki_body([10, 10, 50, 10])), {'median': 10, 'peak_month': 3})
        self.assertIsNone(wiki_views(b'{"items": []}'))
        self.assertIsNone(wiki_views(b'[]'))


class PageTests(BankCase):
    def test_the_page_gets_words_and_no_view_or_subscriber_numbers(self):
        ideas = claude_ideas(14)
        ideas[0].update(evidence=['Y1', 'Q3'], sensitive=True, fit=10, hookability=10)
        ideas[1].update(fit=3, hookability=5, demand_guess=1)
        engine = FakeEngine({'pillars': ['Saving', 'Debt', 'Investing'], 'ideas': ideas})
        fetch = FakeFetch(self.clock, wiki={'Compound_interest': tuple([30_303] * 12)})
        self.bank.refresh(NICHE, engine, youtube=FakeYouTube(), fetch=fetch)
        self.write_run(NICHE, 'Emergency funds', 'Why your emergency fund keeps disappearing')
        waiting = self.bank.next_and_reserve(NICHE, 'run-a')
        self.assertEqual(set(waiting), set(self.bank.payload(NICHE)['reserved'][0]))  # A run's record gets words only too.
        payload = self.bank.payload(NICHE)
        self.assertEqual(len(payload['ideas']), 12)   # The top 12 of the 13 still new.
        self.assertEqual(payload['new'], 13)
        self.assertEqual(payload['weeks_left'], 7)
        self.assertEqual((payload['niche'], payload['slug']), (NICHE, 'personal-finance'))
        self.assertEqual(payload['pillars'], ['Saving', 'Debt', 'Investing'])
        self.assertEqual(payload['last_refresh'], stamp(self.clock.now))
        self.assertEqual(payload['made'], [{'topic': 'Emergency funds', 'title': 'Why your emergency fund keeps disappearing'}])
        self.assertEqual(payload['made_count'], 1)
        self.assertEqual([(item['id'], item['status']) for item in payload['reserved']], [(waiting['id'], 'reserved')])
        self.assertEqual(waiting['topic'], 'subject0alpha subject0beta subject0gamma')  # The strongest went first.
        allowed = {'id', 'topic', 'angle', 'pillar', 'format', 'lane', 'timing', 'month', 'hook_promise', 'payoff',
                   'sensitive', 'close_to', 'source', 'status', 'run_id', 'made_title', 'label', 'demand'}
        for item in payload['ideas'] + payload['reserved']:
            self.assertEqual(set(item), allowed)
            self.assertIn(item['label'], ('Strong', 'Good', 'Try'))
            self.assertIn(item['demand'], ('Did well on YouTube this year', 'Searched a lot (Wikipedia)',
                                           'Viewers ask this (Q&A sites)', "Claude's estimate"))
        reserved = payload['reserved'][0]
        self.assertEqual((reserved['label'], reserved['demand'], reserved['sensitive']), ('Strong', 'Did well on YouTube this year', True))
        self.assertEqual(payload['ideas'][-1]['label'], 'Good')
        labels = [item['label'] for item in payload['ideas']]
        self.assertEqual(labels, sorted(labels, key=('Strong', 'Good', 'Try').index))  # Best first.
        self.assertEqual(self.bank.payload(NICHE, shown=500)['ideas'][-1]['label'], 'Try')
        # The numbers are in the file for ranking; none of them, and no key that names one, reaches the page.
        saved = self.stored('subject0alpha subject0beta subject0gamma')
        self.assertEqual(saved['evidence']['wiki']['median'], 30_303)
        self.assertGreater(saved['evidence']['youtube']['strength'], 0.9)
        text = json.dumps(self.bank.payload(NICHE, shown=500))
        for hidden in ('30303', str(BIG_VIEWS), str(BIG_SUBSCRIBERS), '432100', str(saved['evidence']['youtube']['strength']),
                       'views', 'view_count', 'viewCount', 'subscriber', 'strength', 'median', 'evidence', 'score', '"fit"',
                       'hookability', 'demand_guess'):
            self.assertNotIn(hidden, text, hidden)

    def test_an_empty_niche_has_an_empty_page(self):
        self.assertEqual(self.bank.payload('gardening'),
                         {'niche': 'gardening', 'slug': 'gardening', 'ideas': [], 'new': 0, 'reserved': [], 'skipped': 0,
                          'made': [], 'made_count': 0, 'pillars': [], 'last_refresh': None, 'weeks_left': 0})


if __name__ == '__main__':
    unittest.main()
