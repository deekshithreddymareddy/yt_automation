"""market/own.py with a fake YouTube client, a fake clock and a temporary folder: no network, no quota, no Claude."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from discover import DiscoveryError  # noqa: E402
from market import own  # noqa: E402
from market.own import OwnChannel, OwnError, channel_query, video_id  # noqa: E402

FAKE_KEY = 'TESTKEY-123'
START = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
UC = 'UC' + 'a' * 22
UU = 'UU' + 'a' * 22
RUN_A, RUN_B, RUN_C = 'a' * 32, 'b' * 32, 'c' * 32


def vid(number: int) -> str:
    return f'vid{number:08d}'


class Clock:
    def __init__(self, moment=START):
        self.now = moment

    def __call__(self):
        return self.now

    def advance(self, days: float):
        self.now += timedelta(days=days)


class FakeYouTube:
    """Answers channels / playlistItems / videos like the Data API. Holds a fake key it must never leak."""

    def __init__(self, *, uploads=None, channel_items=None, error=None):
        self.key = FAKE_KEY
        self.calls = []
        self.units = 0
        self.searches = 0
        self.uploads_list = uploads or []          # [{id, title, published (datetime), views, duration}]
        self.channel_items = channel_items
        self.error = error

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        self.units += 100 if endpoint == 'search' else 1
        if self.error:
            raise self.error
        if endpoint == 'channels':
            items = self.channel_items if self.channel_items is not None else [{
                'id': UC, 'snippet': {'title': 'Owner Channel Name'},
                'contentDetails': {'relatedPlaylists': {'uploads': UU, 'likes': ''}}}]
            return {'items': items}
        if endpoint == 'playlistItems':
            return {'items': [{'snippet': {'title': item['title'], 'publishedAt': iso(item['published'])},
                               'contentDetails': {'videoId': item['id'], 'videoPublishedAt': iso(item['published'])}}
                              for item in self.uploads_list[:int(params.get('maxResults', 5))]]}
        if endpoint == 'videos':
            ids = params['id'].split(',')
            assert len(ids) <= 50, 'videos.list takes at most 50 ids'
            known = {item['id']: item for item in self.uploads_list}
            return {'items': [{'id': i, 'snippet': {'title': known[i]['title'],
                                                    'publishedAt': iso(known[i]['published'])},
                               'statistics': {'viewCount': str(known[i]['views'])},
                               'contentDetails': {'duration': known[i].get('duration', 'PT15M')}}
                              for i in ids if i in known]}
        raise AssertionError(f'unexpected endpoint {endpoint}')

    def count(self, endpoint):
        return sum(1 for name, _ in self.calls if name == endpoint)


def iso(moment: datetime) -> str:
    return moment.strftime('%Y-%m-%dT%H:%M:%SZ')


def run(run_id, *items, created=START - timedelta(days=2)):
    return {'id': run_id, 'created_at': created.isoformat(), 'shorts': list(items)}


def long_item(title, *, status='ready', seo_title=None, topic=None):
    return {'index': 1, 'kind': 'long', 'status': status, 'title': title, 'topic': topic or '',
            'seo': {'title': seo_title or title}}


def short_item(index, title, *, status='ready'):
    return {'index': index, 'status': status, 'title': title, 'seo': {'title': title}}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'market' / 'own.json'
        self.clock = Clock()
        self.youtube = FakeYouTube()
        self.own = OwnChannel(self.path, lambda: self.youtube, clock=self.clock)

    def saved(self) -> dict:
        return json.loads(self.path.read_text(encoding='utf-8'))

    def add_row(self, number, kind, *, d7=None, d28=None, posted_days_ago=10, **meta):
        """Link a video posted `posted_days_ago` days ago and record its day-7 / day-28 views."""
        posted = self.clock.now - timedelta(days=posted_days_ago)
        run_id = f'{number:032x}'
        self.own.link(run_id, 1, vid(number), kind, {'posted_at': posted.isoformat(), **meta})
        row = self.own.row(vid(number))
        if d7 is not None:
            row['snaps']['d7'] = {'views': d7, 'age': 7.0, 'at': (posted + timedelta(days=7)).isoformat()}
        if d28 is not None:
            row['snaps']['d28'] = {'views': d28, 'age': 28.0, 'at': (posted + timedelta(days=28)).isoformat()}
            row['growth'] = round(d28 / d7, 1)
        return row


class TestParsing(unittest.TestCase):
    def test_video_url_forms(self):
        expected = 'dQw4w9WgXcQ'
        for text in (expected, f' {expected} ', f'https://www.youtube.com/watch?v={expected}',
                     f'https://youtube.com/watch?feature=share&v={expected}&t=42', f'youtube.com/watch?v={expected}',
                     f'https://youtu.be/{expected}', f'https://youtu.be/{expected}?si=abc',
                     f'https://www.youtube.com/shorts/{expected}', f'https://youtube.com/shorts/{expected}?feature=x',
                     f'https://m.youtube.com/watch?v={expected}', f'https://www.youtube.com/live/{expected}',
                     f'https://www.youtube.com/embed/{expected}'):
            self.assertEqual(video_id(text), expected, text)

    def test_video_url_junk_is_rejected(self):
        for text in ('', 'hello world', 'dQw4w9WgXc', 'dQw4w9WgXcQQ', 'https://example.com/watch?v=dQw4w9WgXcQ',
                     'https://evil.com/shorts/dQw4w9WgXcQ', 'https://www.youtube.com/watch?v=short',
                     'https://www.youtube.com/@somebody', 'https://www.youtube.com/watch',
                     'javascript:alert(1)', 'x' * 400, None, 12345678901,
                     'https://www.youtube.com.evil.net/watch?v=dQw4w9WgXcQ'):
            self.assertIsNone(video_id(text), text)

    def test_channel_query_forms(self):
        self.assertEqual(channel_query('@CreepyCases'), {'forHandle': '@CreepyCases'})
        self.assertEqual(channel_query('CreepyCases'), {'forHandle': '@CreepyCases'})
        self.assertEqual(channel_query('@creepy.cases_1'), {'forHandle': '@creepy.cases_1'})
        self.assertEqual(channel_query('https://www.youtube.com/@CreepyCases'), {'forHandle': '@CreepyCases'})
        self.assertEqual(channel_query('youtube.com/@CreepyCases/videos'), {'forHandle': '@CreepyCases'})
        self.assertEqual(channel_query(UC), {'id': UC})
        self.assertEqual(channel_query(f'https://www.youtube.com/channel/{UC}'), {'id': UC})
        self.assertEqual(channel_query('https://www.youtube.com/user/oldname'), {'forUsername': 'oldname'})

    def test_channel_query_rejects_junk(self):
        for text in ('', 'ab', 'https://example.com/@CreepyCases', 'https://youtu.be/dQw4w9WgXcQ',
                     'https://www.youtube.com/watch?v=dQw4w9WgXcQ', 'two words', 'owner@example.com',
                     'a' * 250, None):
            with self.assertRaises(OwnError, msg=text):
                channel_query(text)


class TestResolve(Base):
    def test_stores_only_channel_and_uploads_ids_for_one_unit(self):
        result = self.own.resolve('https://www.youtube.com/@CreepyCases')
        self.assertEqual(result, {'channel_id': UC, 'uploads': UU})
        self.assertEqual(self.youtube.units, 1)
        self.assertEqual(self.youtube.calls[0][0], 'channels')
        self.assertEqual(self.youtube.calls[0][1]['forHandle'], '@CreepyCases')
        self.assertEqual(self.youtube.calls[0][1]['part'], 'contentDetails')
        saved = self.saved()
        self.assertEqual(saved['channel'], {'channel_id': UC, 'uploads': UU})
        text = self.path.read_text(encoding='utf-8')
        self.assertNotIn('Owner Channel Name', text)
        self.assertNotIn('CreepyCases', text)
        # A restart reads the same ids back.
        again = OwnChannel(self.path, lambda: self.youtube, clock=self.clock)
        self.assertEqual(again.channel(), {'channel_id': UC, 'uploads': UU})

    def test_unknown_channel_is_404_and_nothing_saved(self):
        self.youtube.channel_items = []
        with self.assertRaises(OwnError) as caught:
            self.own.resolve('@nobody_here')
        self.assertEqual(caught.exception.status, 404)
        self.assertEqual(self.own.channel(), {})
        self.assertFalse(self.path.exists())

    def test_no_key_is_503_without_calls(self):
        own_ = OwnChannel(self.path, lambda: None, clock=self.clock)
        with self.assertRaises(OwnError) as caught:
            own_.resolve('@CreepyCases')
        self.assertEqual(caught.exception.status, 503)

    def test_bad_link_makes_no_call(self):
        with self.assertRaises(OwnError):
            self.own.resolve('https://example.com/@x')
        self.assertEqual(self.youtube.calls, [])

    def test_discovery_error_becomes_own_error_without_key(self):
        self.youtube.error = DiscoveryError('The YouTube API daily quota is used up.', 429)
        with self.assertRaises(OwnError) as caught:
            self.own.resolve('@CreepyCases')
        self.assertEqual(caught.exception.status, 429)
        self.assertIn('quota', str(caught.exception))
        self.assertNotIn(FAKE_KEY, str(caught.exception))


class TestUploads(Base):
    def setUp(self):
        super().setUp()
        self.own.resolve(UC)
        self.youtube.calls.clear()
        self.youtube.units = 0

    def make_uploads(self, n, *, days_old=2):
        return [{'id': vid(i), 'title': f'Case number {i}', 'published': self.clock.now - timedelta(days=days_old),
                 'views': 100 + i, 'duration': 'PT15M' if i % 2 else 'PT55S'} for i in range(n)]

    def test_no_channel_returns_empty_without_calls(self):
        own_ = OwnChannel(Path(self.tmp.name) / 'other.json', lambda: self.youtube, clock=self.clock)
        self.assertEqual(own_.uploads(), [])
        self.assertEqual(self.youtube.calls, [])

    def test_one_videos_call_covers_fifty_ids(self):
        self.youtube.uploads_list = self.make_uploads(50)
        found = self.own.uploads()
        self.assertEqual(len(found), 50)
        self.assertEqual(self.youtube.count('playlistItems'), 1)
        self.assertEqual(self.youtube.count('videos'), 1)
        self.assertEqual(self.youtube.units, 2)
        params = dict(self.youtube.calls[0][1])
        self.assertEqual(params['playlistId'], UU)
        self.assertEqual(params['maxResults'], 50)

    def test_linked_videos_outside_playlist_page_add_a_second_batch(self):
        self.youtube.uploads_list = self.make_uploads(60)
        for i in range(50, 60):  # linked earlier, no longer on the playlist's first page
            self.own.link(f'{i:032x}', 1, vid(i), 'long', {'posted_at': (self.clock.now - timedelta(days=2)).isoformat()})
        self.youtube.calls.clear()
        found = self.own.uploads()
        self.assertEqual(len(found), 60)
        self.assertEqual(self.youtube.count('videos'), 2)
        self.assertTrue(all(len(params['id'].split(',')) <= 50 for name, params in self.youtube.calls if name == 'videos'))

    def test_old_uploads_are_skipped_and_kind_from_duration(self):
        uploads = self.make_uploads(2) + [{'id': vid(99), 'title': 'Old one', 'views': 5,
                                           'published': self.clock.now - timedelta(days=40)}]
        self.youtube.uploads_list = uploads
        found = {item['video_id']: item for item in self.own.uploads()}
        self.assertNotIn(vid(99), found)
        self.assertEqual(found[vid(1)]['kind'], 'long')
        self.assertEqual(found[vid(0)]['kind'], 'shorts')
        self.assertEqual(found[vid(1)]['views'], 101)

    def test_uploads_snapshot_linked_videos_and_store_no_titles(self):
        self.youtube.uploads_list = self.make_uploads(3, days_old=7)
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': (self.clock.now - timedelta(days=7)).isoformat()})
        self.own.uploads()
        row = self.own.row(vid(1))
        self.assertEqual(row['snaps']['d7']['views'], 101)
        text = self.path.read_text(encoding='utf-8')
        self.assertNotIn('Case number', text)
        self.assertNotIn(vid(2), text)  # unlinked uploads are not stored

    def test_youtube_error_raises_own_error(self):
        self.youtube.error = DiscoveryError('Cannot reach YouTube.')
        with self.assertRaises(OwnError) as caught:
            self.own.uploads()
        self.assertEqual(caught.exception.status, 502)


class TestMatch(Base):
    def upload(self, number, title, *, kind='long', days_old=1):
        return {'video_id': vid(number), 'title': title, 'kind': kind,
                'published': (self.clock.now - timedelta(days=days_old)).isoformat()}

    def test_thresholds_auto_ask_ignore(self):
        scores = {'auto title': 0.85, 'edge auto': 0.8, 'ask title': 0.7, 'edge ask': 0.6, 'low title': 0.59}
        uploads = [self.upload(i, title) for i, title in enumerate(scores)]
        runs = [run(f'{i + 1:032x}', long_item(f'run {i}')) for i in range(len(scores))]

        def fake_similar(a, b):
            index = int(b.split()[-1])
            return scores[a] if list(scores).index(a) == index else 0.0

        with mock.patch.object(own, '_similar', fake_similar):
            auto, ask = self.own.match(uploads, runs)
        self.assertEqual({pair['title'] for pair in auto}, {'auto title', 'edge auto'})
        self.assertEqual({pair['title'] for pair in ask}, {'ask title', 'edge ask'})
        pair = next(pair for pair in auto if pair['title'] == 'auto title')
        self.assertEqual((pair['run_id'], pair['number'], pair['kind']), (f'{1:032x}', 1, 'long'))

    def test_real_similarity_links_retitled_upload(self):
        uploads = [self.upload(1, 'The Mary Celeste: What Really Happened'),
                   self.upload(2, 'My cat video', kind='shorts')]
        runs = [run(RUN_A, long_item('What Really Happened on the Mary Celeste')),
                run(RUN_B, long_item('Inside Borley Rectory'))]
        auto, ask = self.own.match(uploads, runs)
        self.assertEqual([(p['video_id'], p['run_id']) for p in auto], [(vid(1), RUN_A)])
        self.assertEqual(ask, [])

    def test_each_upload_and_item_used_once_best_first(self):
        uploads = [self.upload(1, 'Inside Borley Rectory'), self.upload(2, 'Inside Borley Rectory tonight')]
        runs = [run(RUN_A, long_item('Inside Borley Rectory'))]
        auto, ask = self.own.match(uploads, runs)
        self.assertEqual(len(auto) + len(ask), 1)
        self.assertEqual(auto[0]['video_id'], vid(1))

    def test_kind_must_agree_and_only_ready_items(self):
        runs = [run(RUN_A, long_item('Inside Borley Rectory')),
                run(RUN_B, long_item('Inside Borley Rectory', status='making'))]
        auto, ask = self.own.match([self.upload(1, 'Inside Borley Rectory', kind='shorts')], runs)
        self.assertEqual((auto, ask), ([], []))
        runs.append(run(RUN_C, short_item(2, 'Inside Borley Rectory')))
        auto, _ = self.own.match([self.upload(1, 'Inside Borley Rectory', kind='shorts')], runs)
        self.assertEqual([(p['run_id'], p['number'], p['kind']) for p in auto], [(RUN_C, 2, 'shorts')])

    def test_already_linked_and_older_uploads_skipped(self):
        runs = [run(RUN_A, long_item('Inside Borley Rectory'), created=self.clock.now - timedelta(days=1))]
        old = self.upload(1, 'Inside Borley Rectory', days_old=5)  # published before the run existed
        self.assertEqual(self.own.match([old], runs), ([], []))
        self.own.link(RUN_A, 1, vid(7), 'long', {})
        fresh = self.upload(2, 'Inside Borley Rectory', days_old=0)
        self.assertEqual(self.own.match([fresh], runs), ([], []))  # the run item is linked already
        self.assertEqual(self.own.match([self.upload(7, 'Inside Borley Rectory', days_old=0)],
                                        [run(RUN_B, long_item('Inside Borley Rectory'))]), ([], []))

    def test_bad_inputs_are_ignored(self):
        self.assertEqual(self.own.match([None, {'video_id': 'bad'}, {'video_id': vid(1)}], [None, {'id': 'x'}]),
                         ([], []))


class TestLink(Base):
    def test_link_accepts_url_forms_and_stores_meta(self):
        posted = START - timedelta(days=1)
        row = self.own.link(RUN_A, 1, 'https://youtu.be/dQw4w9WgXcQ', 'long',
                            {'genre': 'fear', 'pillar': 'disappearance', 'minutes': 15, 'angle': 'unsolved_case',
                             'series': 'Vanished Without a Trace', 'idea_id': 'abc123abc123', 'thumb': 'face_dark',
                             'decision_id': 'd' * 12, 'posted_at': posted.isoformat(), 'retention': {'intro': 66},
                             'channel': 'should not be stored'})
        self.assertEqual(row['video_id'], 'dQw4w9WgXcQ')
        self.assertEqual((row['run_id'], row['n'], row['kind'], row['minutes']), (RUN_A, 1, 'long', 15))
        self.assertEqual(row['retention'], 66.0)
        self.assertEqual(row['posted_at'], posted.isoformat(timespec='seconds'))
        self.assertNotIn('channel', row)
        self.own.link(RUN_B, 2, 'https://www.youtube.com/shorts/abcdefghijk', 'shorts', {})
        self.own.link(RUN_C, 3, 'https://www.youtube.com/watch?v=ABCDEFGHIJK', 'shorts', {})
        self.assertEqual(len(self.saved()['rows']), 3)

    def test_link_rejects_junk(self):
        for args in ((RUN_A, 1, 'https://example.com/v=dQw4w9WgXcQ', 'long'), (RUN_A, 1, 'not a link', 'long'),
                     ('nope', 1, 'dQw4w9WgXcQ', 'long'), (RUN_A, 0, 'dQw4w9WgXcQ', 'long'),
                     (RUN_A, 4, 'dQw4w9WgXcQ', 'long'), (RUN_A, True, 'dQw4w9WgXcQ', 'long'),
                     (RUN_A, 1, 'dQw4w9WgXcQ', 'video')):
            with self.assertRaises(OwnError, msg=str(args)):
                self.own.link(*args, {})
        self.assertFalse(self.path.exists())

    def test_relink_replaces_and_keeps_snapshots(self):
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': (START - timedelta(days=7)).isoformat()})
        self.own.snapshot(vid(1), 500)
        self.own.link(RUN_B, 1, vid(1), 'long', {})  # same video, other run: moved, snapshots kept
        self.assertEqual(len(self.own.rows()), 1)
        self.assertEqual(self.own.row(vid(1))['run_id'], RUN_B)
        self.assertEqual(self.own.row(vid(1))['snaps']['d7']['views'], 500)
        self.own.link(RUN_B, 1, vid(2), 'long', {})  # same run item, other video: replaced
        self.assertEqual([row['video_id'] for row in self.own.rows()], [vid(2)])

    def test_set_retention(self):
        self.own.link(RUN_A, 1, vid(1), 'long', {})
        self.assertTrue(self.own.set_retention(RUN_A, 1, 72))
        self.assertEqual(self.own.row(vid(1))['retention'], 72.0)
        self.assertFalse(self.own.set_retention(RUN_B, 1, 72))
        self.assertFalse(self.own.set_retention(RUN_A, 1, 140))


class TestSnapshots(Base):
    def test_nearest_fetch_wins_each_day(self):
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': START.isoformat()})
        for days, views in ((0.9, 10), (1.5, 15), (3.2, 30), (2.6, 26), (6.0, 60), (7.1, 71), (9.0, 90),
                            (14.4, 140), (27.0, 270), (29.5, 295), (36.0, 360)):
            self.clock.now = START + timedelta(days=days)
            self.own.snapshot(vid(1), views)
        snaps = self.own.row(vid(1))['snaps']
        self.assertEqual({key: snap['views'] for key, snap in snaps.items()},
                         {'d1': 10, 'd3': 30, 'd7': 71, 'd14': 140, 'd28': 270})
        self.assertEqual(self.own.row(vid(1))['growth'], 3.8)

    def test_unknown_video_is_ignored(self):
        self.own.snapshot(vid(5), 100)
        self.assertEqual(self.own.rows(), [])


class TestRewards(Base):
    def test_prior_base_until_three_then_channel_median(self):
        first = self.add_row(1, 'long', d7=440)
        self.assertEqual(self.own.base('long'), 110.0)
        self.assertAlmostEqual(self.own.reward(first), 2.0)  # log2(440/110) = 2
        self.add_row(2, 'long', d7=220)
        self.assertEqual(self.own.base('long'), 110.0)
        self.add_row(3, 'long', d7=55)
        self.assertEqual(self.own.base('long'), 220.0)  # median of 440, 220, 55
        self.assertAlmostEqual(self.own.reward(self.own.row(vid(1))), 1.0)
        self.assertAlmostEqual(self.own.reward(self.own.row(vid(3))), -2.0)  # log2(1/4), clamped at -2
        self.assertEqual(self.own.base('shorts'), 1100.0)  # kinds are counted apart

    def test_reward_clamps_and_needs_d7(self):
        self.assertIsNone(self.own.reward(self.add_row(1, 'shorts')))
        self.assertEqual(self.own.reward(self.add_row(2, 'shorts', d7=10**9)), 2.0)
        self.assertEqual(self.own.reward(self.add_row(3, 'shorts', d7=0)), -2.0)

    def test_retention_blends_for_long_only(self):
        row = self.add_row(1, 'long', d7=220, retention=75)  # r_views 1, r_ret 1
        self.assertAlmostEqual(self.own.reward(row), 1.0)
        row = self.add_row(2, 'long', d7=110, retention=30)  # r_views 0, r_ret -2
        self.assertAlmostEqual(self.own.reward(row), -0.6)
        row = self.add_row(3, 'shorts', d7=1100, retention=90)  # Shorts ignore retention
        self.assertAlmostEqual(self.own.reward(row), 0.0)

    def test_rewards_by_arm(self):
        self.add_row(1, 'long', d7=220, genre='fear', pillar='disappearance', angle='unsolved_case', minutes=15,
                     series='Vanished Without a Trace', thumb='face_dark')
        self.add_row(2, 'shorts', d7=550, genre='fear', pillar='disappearance', angle='unsolved_case', minutes=1)
        self.add_row(3, 'long', genre='fear', pillar='haunted_place')  # no d7 yet: no observation
        arms = self.own.rewards()
        self.assertEqual(arms[('pillar', 'disappearance', 'long')], [1.0])
        self.assertEqual(arms[('pillar', 'disappearance', 'shorts')], [-1.0])
        self.assertEqual(arms[('angle', 'unsolved_case')], [1.0, -1.0])
        self.assertEqual(arms[('minutes', 15)], [1.0])
        self.assertNotIn(('minutes', 1), arms)  # minutes arms are long videos only
        self.assertEqual(arms[('series', 'Vanished Without a Trace')], [1.0])
        self.assertEqual(arms[('genre', 'fear')], [1.0, -1.0])
        self.assertEqual(arms[('thumb', 'face_dark')], [1.0])
        self.assertNotIn(('pillar', 'haunted_place', 'long'), arms)
        outcomes = self.own.outcomes()
        self.assertEqual(sorted(item['r'] for item in outcomes), [-1.0, 1.0])

    def test_ratio_switches_after_three_videos(self):
        self.add_row(1, 'long', d7=100, d28=200)
        self.add_row(2, 'long', d7=100, d28=250)
        self.assertEqual(self.own.ratio('long'), 1.6)
        self.add_row(3, 'long', d7=100, d28=300)
        self.assertEqual(self.own.ratio('long'), 2.5)
        self.assertEqual(self.own.ratio('shorts'), 1.2)

    def test_promo_flag_at_three_times_shorts_base(self):
        self.own.link(RUN_A, 1, vid(1), 'shorts', {'idea_id': 'idea00000001', 'posted_at': START.isoformat()})
        self.own.link(RUN_B, 1, vid(2), 'shorts', {'idea_id': 'idea00000002', 'posted_at': START.isoformat()})
        self.own.link(RUN_C, 1, vid(3), 'long', {'idea_id': 'idea00000003', 'posted_at': START.isoformat()})
        self.clock.now = START + timedelta(days=3)
        self.own.snapshot(vid(1), 3300)   # exactly 3 x 1,100
        self.own.snapshot(vid(2), 3299)
        self.own.snapshot(vid(3), 10**6)  # long videos never promote
        self.assertEqual(self.own.promo_ids(), {'idea00000001'})
        self.assertTrue(self.own.row(vid(1))['promo'])
        self.assertFalse(self.own.row(vid(2)).get('promo'))


class TestBucketize(Base):
    def test_raw_views_older_than_30_days_become_bucket_midpoints(self):
        cases = [(1, 880, 'big', 1.8), (2, 300, 'hit', 0.9), (3, 110, 'ok', 0.0), (4, 30, 'flop', -1.2)]
        for number, d7, _, _ in cases:
            self.own.link(f'{number:032x}', 1, vid(number), 'long', {'posted_at': START.isoformat()})
        self.clock.now = START + timedelta(days=7)
        for number, d7, _, _ in cases:
            self.own.snapshot(vid(number), d7)
        self.clock.now = START + timedelta(days=36)  # d7 fetched 29 days ago: still raw
        self.own.bucketize()
        self.assertIn('d7', self.own.row(vid(1))['snaps'])
        self.clock.now = START + timedelta(days=37, hours=1)
        self.own.bucketize()
        # The base was the median of the 4 raw d7 values (205) when the bucket was taken.
        for number, d7, bucket, middle in cases:
            row = self.own.row(vid(number))
            self.assertEqual(row['snaps'], {})
            expected = max(-2, min(2, math.log2(d7 / 205)))
            self.assertEqual(row['bucket'], own.bucket_of(expected)[0])
            self.assertEqual(row['views_r'], own.bucket_of(expected)[1])
        text = self.path.read_text(encoding='utf-8')
        for _, d7, _, _ in cases:
            self.assertNotIn(f'"views": {d7}', text)

    def test_bucket_midpoints(self):
        self.assertEqual(own.bucket_of(1.5), ('big', 1.8))
        self.assertEqual(own.bucket_of(0.6), ('hit', 0.9))
        self.assertEqual(own.bucket_of(0.59), ('ok', 0.0))
        self.assertEqual(own.bucket_of(-0.5), ('ok', 0.0))
        self.assertEqual(own.bucket_of(-0.51), ('flop', -1.2))

    def test_bucketed_reward_keeps_retention_and_runs_on_load(self):
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': START.isoformat(), 'retention': 75})
        self.clock.now = START + timedelta(days=7)
        self.own.snapshot(vid(1), 220)  # r_views = 1 -> hit 0.9
        later = Clock(START + timedelta(days=40))
        reopened = OwnChannel(self.path, lambda: self.youtube, clock=later)  # load bucketizes and saves
        row = reopened.row(vid(1))
        self.assertEqual((row['bucket'], row['views_r'], row['snaps']), ('hit', 0.9, {}))
        self.assertAlmostEqual(reopened.reward(row), 0.7 * 0.9 + 0.3 * 1.0)
        self.assertNotIn('"views"', self.path.read_text(encoding='utf-8'))

    def test_growth_survives_bucketize(self):
        self.add_row(1, 'long', d7=100, d28=180, posted_days_ago=70)
        self.own.bucketize()
        row = self.own.row(vid(1))
        self.assertEqual(row['snaps'], {})
        self.assertEqual(row['growth'], 1.8)


class TestReviewFixes(Base):
    def test_the_channel_base_outlives_the_raw_numbers(self):
        # Review 1: after bucketing, base() fell back to the prior (110) and a typical video scored +2.
        for number in (1, 2, 3):
            self.own.link(f'{number:032x}', 1, vid(number), 'long', {'posted_at': START.isoformat()})
        self.clock.now = START + timedelta(days=7)
        for number in (1, 2, 3):
            self.own.snapshot(vid(number), 1000)
        self.assertEqual(self.own.base('long'), 1000.0)
        self.clock.now = START + timedelta(days=38)
        self.own.bucketize()
        self.assertTrue(all(row['snaps'] == {} for row in self.own.rows()))
        self.assertEqual(self.own.base('long'), 1000.0)
        reopened = OwnChannel(self.path, lambda: self.youtube, clock=self.clock)
        self.assertEqual(reopened.base('long'), 1000.0)
        self.assertEqual(reopened.base('shorts'), 1100.0)       # no Shorts yet: still the prior
        self.own.link(RUN_A, 1, vid(9), 'long', {'posted_at': (self.clock.now - timedelta(days=7)).isoformat()})
        self.own.snapshot(vid(9), 1000)
        self.assertAlmostEqual(self.own.reward(self.own.row(vid(9))), 0.0)
        stored = self.saved()['base']['long']
        self.assertEqual(stored, {'median': 1000, 'n': 3})        # an aggregate only, 2 significant figures

    def test_stored_base_is_rounded_to_two_significant_figures(self):
        for number, d7 in ((1, 1234), (2, 1260), (3, 5555)):
            self.add_row(number, 'long', d7=d7)
        self.own.snapshot(vid(1), 1234)     # any snapshot refreshes the stored aggregate
        self.assertEqual(self.saved()['base']['long']['median'], 1300)

    def test_day_7_is_estimated_when_no_fetch_landed_in_its_window(self):
        # Review 1: fetches at days 1, 4, 12 and 25 left no d7, so the video never fed learning.
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': START.isoformat()})
        for days, views in ((1, 50), (4, 200), (12, 600), (25, 900)):
            self.clock.now = START + timedelta(days=days)
            self.own.snapshot(vid(1), views)
        row = self.own.row(vid(1))
        self.assertNotIn('d7', row['snaps'])
        self.assertEqual(OwnChannel._d7(row), 350)               # 200 + (600 - 200) x 3/8
        self.assertAlmostEqual(self.own.reward(row), round(math.log2(350 / 110), 4))
        # When those snapshots expire the reward survives as a bucket.
        self.clock.now = START + timedelta(days=60)
        self.own.bucketize()
        row = self.own.row(vid(1))
        self.assertEqual(row['snaps'], {})
        self.assertEqual(row['bucket'], 'big')
        self.assertIsNotNone(self.own.reward(row))

    def test_no_estimate_without_a_snapshot_on_each_side(self):
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': START.isoformat()})
        for days, views in ((22, 900), (30, 1000)):
            self.clock.now = START + timedelta(days=days)
            self.own.snapshot(vid(1), views)
        self.assertIsNone(self.own.reward(self.own.row(vid(1))))


class TestWinner(Base):
    def test_winner_plus_half_losers_minus_quarter(self):
        decision = {'id': 'd' * 12, 'angle': 'unsolved_case',
                    'angles': ['unsolved_case', 'disappearance', 'legend_origin'],
                    'thumbs': ['face_dark', 'object_closeup']}
        self.own.winner(decision, 'disappearance', 'object_closeup')
        arms = self.own.rewards()
        self.assertEqual(arms[('angle', 'disappearance')], [0.5])
        self.assertEqual(arms[('angle', 'unsolved_case')], [-0.25])
        self.assertEqual(arms[('angle', 'legend_origin')], [-0.25])
        self.assertEqual(arms[('thumb', 'object_closeup')], [0.5])
        self.assertEqual(arms[('thumb', 'face_dark')], [-0.25])
        # Saying it again replaces the earlier answer for that decision.
        self.own.winner(decision, 'unsolved_case')
        arms = self.own.rewards()
        self.assertEqual(arms[('angle', 'unsolved_case')], [0.5])
        self.assertEqual(arms[('angle', 'disappearance')], [-0.25])
        self.assertNotIn(('thumb', 'face_dark'), arms)  # no thumbnail result this time

    def test_winner_adds_to_video_observations(self):
        self.add_row(1, 'long', d7=220, angle='unsolved_case')
        self.own.winner({'id': 'e' * 12, 'angle': 'unsolved_case'}, 'unsolved_case')
        self.assertEqual(self.own.rewards()[('angle', 'unsolved_case')], [1.0, 0.5])
        reopened = OwnChannel(self.path, lambda: self.youtube, clock=self.clock)
        self.assertEqual(reopened.rewards()[('angle', 'unsolved_case')], [1.0, 0.5])

    def test_winner_needs_an_angle(self):
        with self.assertRaises(OwnError):
            self.own.winner({'id': 'f' * 12}, '')


class TestStorage(Base):
    def test_corrupt_file_is_set_aside(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text('{not json', encoding='utf-8')
        reopened = OwnChannel(self.path, lambda: self.youtube, clock=self.clock)
        self.assertEqual(reopened.rows(), [])
        self.assertTrue(self.path.with_suffix('.json.bad').exists())
        reopened.link(RUN_A, 1, vid(1), 'long', {})
        self.assertEqual(len(self.saved()['rows']), 1)

    def test_bad_rows_and_channel_are_dropped_on_load(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({'channel': {'channel_id': 'nope', 'uploads': UU, 'title': 'x'},
                                         'rows': [{'video_id': 'bad'}, {'video_id': vid(1), 'kind': 'long'}, 5],
                                         'extra': [{'key': ['angle', 'x'], 'r': 0.5}, {'key': 'bad'}]}),
                             encoding='utf-8')
        reopened = OwnChannel(self.path, lambda: self.youtube, clock=self.clock)
        self.assertEqual(reopened.channel(), {})
        self.assertEqual([row['video_id'] for row in reopened.rows()], [vid(1)])
        self.assertEqual(reopened.rewards(), {('angle', 'x'): [0.5]})

    def test_no_temp_files_left_and_key_never_written(self):
        self.own.resolve('@CreepyCases')
        self.youtube.uploads_list = [{'id': vid(1), 'title': 'Case', 'published': START, 'views': 10}]
        self.own.link(RUN_A, 1, vid(1), 'long', {'posted_at': START.isoformat()})
        self.own.uploads()
        self.youtube.error = DiscoveryError('YouTube rejected the API key. Check YOUTUBE_API_KEY in the .env file.')
        with self.assertRaises(OwnError) as caught:
            self.own.uploads()
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        files = list(self.path.parent.iterdir())
        self.assertEqual([item.name for item in files], ['own.json'])
        for item in files:
            self.assertNotIn(FAKE_KEY, item.read_text(encoding='utf-8'))
        self.assertNotIn(FAKE_KEY, Path(own.__file__).read_text(encoding='utf-8'))

    def test_rows_are_copies(self):
        self.own.link(RUN_A, 1, vid(1), 'long', {})
        self.own.rows()[0]['kind'] = 'shorts'
        self.assertEqual(self.own.row(vid(1))['kind'], 'long')


if __name__ == '__main__':
    unittest.main()
