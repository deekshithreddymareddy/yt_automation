"""market.scan and market.feeds with fake YouTube, fake fetch and a fake clock: no network, no quota."""
from datetime import date, datetime, timedelta, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from market import feeds, scan
from market.feeds import FeedCache
from market.scan import GapCache, checked_gap, gap_scores, topic_query, yt_gap

NOW = datetime(2026, 12, 20, 15, 0, tzinfo=timezone.utc)
FAKE_KEY = 'TESTKEY-123'


class Clock:
    def __init__(self, moment=NOW):
        self.moment = moment

    def __call__(self):
        return self.moment

    def advance(self, **delta):
        self.moment += timedelta(**delta)


def yt_value(gap):
    """Section 2 of the design: the yt part from the gap values (mirrors market.score.yt_part)."""
    value = 0.5 * gap['demand_yt'] + 0.35 * gap['room'] + 0.15 * (1 - gap['crowd'])
    return value * (0.6 if gap['saturated'] else 1.0)


# --------------------------------------------------------------------------- fixtures shaped from probe/raw.json
def synth(*, long_med, short_med, shorts_share, wins, mega_top, up90, hits90, n=50, longs=5):
    """50 search results in relevance order reproducing one probe topic's aggregates:
    the top-20 long median, short median, Shorts share, small-channel wins, 1M+ channels in the top 20,
    uploads of the last 90 days and how many of them reached 10k views."""
    rows = [{'views': 1000, 'age': 400, 'duration_s': 300, 'subs': 500_000} for _ in range(n)]
    n_short = round(shorts_share * n)
    for row in rows[n - n_short:]:
        row.update(duration_s=60, views=short_med)
    for row in rows[:longs]:
        row.update(duration_s=900, views=long_med)
    for row in rows[:mega_top]:
        row['subs'] = 2_000_000
    mid = [i for i in range(longs, n - n_short) if i >= mega_top]
    for i in mid[:wins]:
        rows[i].update(views=60_000, subs=20_000, age=200)
    free_mid = mid[wins:]
    big = [i for i, row in enumerate(rows) if row['views'] >= 10_000]
    while len(big) < hits90:
        i = free_mid.pop(0)
        rows[i]['views'] = 12_000
        big.append(i)
    for i in big[:hits90]:
        rows[i]['age'] = 30
    small = [i for i, row in enumerate(rows) if row['views'] < 10_000 and row['age'] != 30]
    for i in small[:up90 - hits90]:
        rows[i]['age'] = 30
    return rows


def to_inputs(rows, now=NOW):
    videos, subs = [], {}
    for i, row in enumerate(rows):
        channel = f'UC{i:022d}'
        videos.append({'views': row['views'], 'published': now - timedelta(days=row['age']),
                       'duration_s': row['duration_s'], 'channel_id': channel})
        subs[channel] = row['subs']
    return videos, subs


PROBE = {  # probe/raw.json aggregates (results.md table)
    'dyatlov': dict(long_med=203_678, short_med=89_620, shorts_share=0.32, wins=8, mega_top=13, up90=13, hits90=11),
    'mary_celeste': dict(long_med=74_208, short_med=1_456, shorts_share=0.56, wins=3, mega_top=3, up90=31, hits90=11),
    'flannan': dict(long_med=4_165, short_med=428, shorts_share=0.58, wins=2, mega_top=1, up90=30, hits90=4),
    'kentucky': dict(long_med=1_997, short_med=1_377, shorts_share=0.78, wins=0, mega_top=4, up90=26, hits90=3),
    'oakville': dict(long_med=712, short_med=331, shorts_share=0.68, wins=0, mega_top=3, up90=29, hits90=0),
    'somerton': dict(long_med=14_841, short_med=1_099, shorts_share=0.68, wins=2, mega_top=4, up90=33, hits90=2),
    'max_headroom': dict(long_med=20_162, short_med=1_434, shorts_share=0.70, wins=2, mega_top=5, up90=26, hits90=1),
}


def probe_gap(name, **change):
    return gap_scores(*to_inputs(synth(**{**PROBE[name], **change})), NOW)


class FixtureSanity(unittest.TestCase):
    def test_synth_reproduces_the_aggregates(self):
        for name, spec in PROBE.items():
            rows = synth(**spec)
            self.assertEqual(sum(1 for r in rows if r['duration_s'] <= 180), round(spec['shorts_share'] * 50), name)
            recent = [r for r in rows if r['age'] <= 90]
            self.assertEqual(len(recent), spec['up90'], name)
            self.assertEqual(sum(1 for r in recent if r['views'] >= 10_000), spec['hits90'], name)
            self.assertEqual(sum(1 for r in rows if r['subs'] < 100_000 and r['views'] >= 50_000), spec['wins'], name)
            self.assertEqual(sum(1 for r in rows[:20] if r['subs'] >= 1_000_000), spec['mega_top'], name)


class GapScoresProbe(unittest.TestCase):
    def test_dyatlov_is_strong(self):
        gap = probe_gap('dyatlov')
        self.assertGreaterEqual(yt_value(gap), 0.85)
        self.assertFalse(gap['saturated'])
        self.assertFalse(gap['fad'])
        self.assertEqual(gap['demand_yt'], 1.0)
        self.assertEqual(gap['room'], 1.0)
        self.assertAlmostEqual(gap['crowd'], 0.65)

    def test_mary_celeste_is_good_and_not_saturated(self):
        gap = probe_gap('mary_celeste')
        self.assertTrue(0.75 <= yt_value(gap) <= 0.85, yt_value(gap))
        self.assertFalse(gap['saturated'])
        self.assertFalse(gap['fad'])

    def test_flannan_is_saturated_and_weak(self):
        gap = probe_gap('flannan')
        self.assertTrue(gap['saturated'])
        self.assertFalse(gap['fad'])
        self.assertLessEqual(yt_value(gap), 0.3)
        self.assertAlmostEqual(yt_value(gap), 0.26, places=2)

    def test_fads(self):
        for name in ('kentucky', 'oakville'):
            self.assertTrue(probe_gap(name)['fad'], name)
        for name in ('somerton', 'max_headroom', 'dyatlov', 'mary_celeste'):
            self.assertFalse(probe_gap(name)['fad'], name)

    def test_kentucky_is_a_fad_by_shorts_share_alone(self):
        # Design 2's rule (short median > 3x long median) misses Kentucky: 1,377 < 3 x 1,997.
        self.assertLess(PROBE['kentucky']['short_med'], 3 * PROBE['kentucky']['long_med'])
        self.assertTrue(probe_gap('kentucky')['fad'])

    def test_short_median_clause_makes_a_fad(self):
        gap = probe_gap('flannan', short_med=13_000)  # 13,000 >= 3 x 4,165
        self.assertTrue(gap['fad'])

    def test_max_views_has_no_effect(self):
        for name in PROBE:
            rows = synth(**PROBE[name])
            before = gap_scores(*to_inputs(rows), NOW)
            viral = [dict(row) for row in rows]
            # One old viral Short from a giant channel, and one old top long video (a recent one would rightly
            # count as a recent 10k hit, which is a different signal).
            short = max(i for i, row in enumerate(rows) if row['duration_s'] <= 180 and row['age'] > 90)
            viral[short].update(views=15_000_000, subs=30_000_000)
            old_long = [i for i, row in enumerate(rows[:20]) if row['duration_s'] >= 480 and row['age'] > 90]
            if old_long:
                viral[old_long[0]].update(views=15_000_000)
            self.assertEqual(gap_scores(*to_inputs(viral), NOW), before, name)

    def test_one_viral_long_video_changes_nothing(self):
        rows = [{'views': 30_000, 'age': 400, 'duration_s': 900, 'subs': 500_000} for _ in range(5)]
        rows += [{'views': 1_000, 'age': 400, 'duration_s': 300, 'subs': 500_000} for _ in range(15)]
        before = gap_scores(*to_inputs(rows), NOW)
        rows[0] = {**rows[0], 'views': 15_000_000, 'subs': 30_000_000}
        after = gap_scores(*to_inputs(rows), NOW)
        self.assertEqual(after['demand_yt'], before['demand_yt'])
        self.assertEqual(after['room'], before['room'])
        self.assertEqual(after['fad'], before['fad'])

    def test_score_module_agrees_when_present(self):
        try:
            from market.score import yt_part
        except ImportError:
            self.skipTest('market.score not built yet')
        for name in PROBE:
            gap = probe_gap(name)
            self.assertAlmostEqual(yt_part(gap), yt_value(gap), places=6, msg=name)


class GapScoresRules(unittest.TestCase):
    def video(self, views, age, duration, channel='UC' + 'a' * 22):
        return {'views': views, 'published': NOW - timedelta(days=age), 'duration_s': duration, 'channel_id': channel}

    def test_values_in_range_and_types(self):
        for name in PROBE:
            gap = probe_gap(name)
            self.assertEqual(set(gap), {'demand_yt', 'room', 'crowd', 'saturated', 'fad'})
            for key in ('demand_yt', 'room', 'crowd'):
                self.assertTrue(0 <= gap[key] <= 1)
            self.assertIsInstance(gap['saturated'], bool)
            self.assertIsInstance(gap['fad'], bool)

    def test_demand_scale(self):
        def demand(views):
            videos = [self.video(views, 400, 900) for _ in range(3)]
            return gap_scores(videos, {}, NOW)['demand_yt']
        self.assertEqual(demand(1000), 0.0)
        self.assertAlmostEqual(demand(10_000), 0.5)
        self.assertEqual(demand(100_000), 1.0)
        self.assertEqual(demand(5_000_000), 1.0)
        self.assertEqual(demand(10), 0.0)

    def test_fewer_than_two_long_results_in_top_20_means_no_long_median(self):
        videos = [self.video(500_000, 400, 900)] + [self.video(1000, 400, 300) for _ in range(19)]
        videos += [self.video(500_000, 400, 900) for _ in range(5)]   # long, but outside the top 20
        self.assertEqual(gap_scores(videos, {}, NOW)['demand_yt'], 0.0)

    def test_post_view_change_baseline_needs_ten_long_rows_in_the_top_20(self):
        old = [self.video(2_000, 400, 900) for _ in range(10)]
        fresh = [self.video(100_000, 30, 900) for _ in range(10)]
        gap = gap_scores(old + fresh, {}, NOW)
        self.assertEqual(gap['demand_yt'], 1.0)                  # only the 10 new ones: median 100k
        nine = gap_scores(old + fresh[:9] + [self.video(1000, 400, 300)], {}, NOW)
        self.assertAlmostEqual(nine['demand_yt'], (math.log10(2000) - 3) / 2)   # all 19 top-20 long: median 2k

    def test_young_long_videos_below_the_top_20_never_switch_the_pool(self):
        # Review 3: 12 top-20 long videos at 200k plus 10 fresh 60-day-old ones at 3k further down gave 0.24.
        top = [self.video(200_000, 400, 900) for _ in range(12)] + [self.video(1000, 400, 300) for _ in range(8)]
        for count in (9, 10, 25):
            young = [self.video(3_000, 60, 900) for _ in range(count)]
            gap = gap_scores(top + young, {}, NOW)
            self.assertEqual(gap['demand_yt'], 1.0, count)
            self.assertFalse(gap['fad'], count)

    def test_view_change_boundary_counts_as_new(self):
        change = datetime(2026, 8, 27, tzinfo=timezone.utc)
        rows = [{'views': 2000, 'published': change, 'duration_s': 900, 'channel_id': None} for _ in range(10)]
        rows += [{'views': 2000, 'published': change - timedelta(seconds=1), 'duration_s': 900,
                  'channel_id': None}]
        top = [self.video(100_000, 400, 900) for _ in range(5)] + [self.video(1000, 400, 300) for _ in range(5)]
        self.assertLess(gap_scores(top + rows, {}, NOW)['demand_yt'], 0.2)

    def test_hidden_or_unknown_subscribers_are_neither_small_nor_mega(self):
        a, b = 'UC' + 'a' * 22, 'UC' + 'b' * 22
        videos = [self.video(80_000, 30, 900, a) for _ in range(10)] + [self.video(80_000, 30, 900, b)]
        gap = gap_scores(videos, {a: None}, NOW)
        self.assertEqual(gap['room'], 0.0)
        self.assertEqual(gap['crowd'], 0.0)
        gap = gap_scores(videos, {a: 5_000_000, b: 10}, NOW)
        self.assertAlmostEqual(gap['crowd'], 10 / 11)
        self.assertAlmostEqual(gap['room'], 0.2)

    def test_missing_long_evidence_is_not_a_shorts_fad(self):
        # Review 3: 18 mid-length videos at 500k, 1 long at 900k and one small Short read as a fad.
        videos = [self.video(500_000, 400, 400) for _ in range(18)] + [self.video(900_000, 400, 900),
                                                                        self.video(2_000, 400, 50)]
        gap = gap_scores(videos, {}, NOW)
        self.assertEqual(gap['demand_yt'], 0.0)
        self.assertFalse(gap['fad'])
        shorts = [self.video(2_000, 400, 50) for _ in range(14)] + [self.video(500_000, 400, 400) for _ in range(6)]
        self.assertTrue(gap_scores(shorts, {}, NOW)['fad'])     # a Shorts-heavy topic is still a fad

    def test_small_channel_shorts_are_not_long_form_room(self):
        a = 'UC' + 'a' * 22
        shorts = [self.video(60_000, 30, 50, a) for _ in range(10)]
        self.assertEqual(gap_scores(shorts, {a: 1000}, NOW)['room'], 0.0)
        mid = [self.video(60_000, 30, 400, a) for _ in range(10)]
        self.assertEqual(gap_scores(mid, {a: 1000}, NOW)['room'], 1.0)

    def test_uploads_too_young_to_reach_a_hit_do_not_make_a_topic_saturated(self):
        old = [self.video(150_000, 400, 900) for _ in range(20)]
        news = [self.video(800, 3, 900) for _ in range(25)]
        self.assertFalse(gap_scores(old + news, {}, NOW)['saturated'])
        settled = [self.video(800, 30, 900) for _ in range(25)]
        self.assertTrue(gap_scores(old + settled, {}, NOW)['saturated'])

    def test_small_win_must_be_a_week_old(self):
        a = 'UC' + 'a' * 22
        young = [self.video(90_000, 3, 900, a) for _ in range(5)]
        self.assertEqual(gap_scores(young, {a: 1000}, NOW)['room'], 0.0)
        settled = [self.video(90_000, 8, 900, a) for _ in range(5)]
        self.assertEqual(gap_scores(settled, {a: 1000}, NOW)['room'], 1.0)

    def test_empty_and_junk_input(self):
        self.assertEqual(gap_scores([], {}, NOW),
                         {'demand_yt': 0.0, 'room': 0.0, 'crowd': 0.0, 'saturated': False, 'fad': False})
        junk = [None, 'x', {'views': 'lots', 'published': 'yesterday', 'duration_s': None, 'channel_id': 5},
                {'views': -5, 'published': '2026-12-01T00:00:00Z', 'duration_s': 'PT1M'}]
        gap = gap_scores(junk, None, NOW)
        self.assertEqual(gap['demand_yt'], 0.0)

    def test_iso_text_published_and_naive_now(self):
        videos = [{'views': 100_000, 'published': '2025-01-01T00:00:00Z', 'duration_s': 900, 'channel_id': None}] * 3
        self.assertEqual(gap_scores(videos, {}, NOW.replace(tzinfo=None))['demand_yt'], 1.0)


class TopicQuery(unittest.TestCase):
    def test_prefers_wiki_title_with_spaces(self):
        self.assertEqual(topic_query({'wiki_title': 'Dyatlov_Pass_incident', 'topic': 'The pass'}),
                         'Dyatlov Pass incident')

    def test_falls_back_to_topic(self):
        self.assertEqual(topic_query({'wiki_title': '', 'topic': '  The  Bell Witch '}), 'The Bell Witch')
        self.assertEqual(topic_query({'wikipedia': 'Mary_Celeste', 'topic': 'ship'}), 'Mary Celeste')

    def test_drops_disambiguation_and_links(self):
        self.assertEqual(topic_query({'wiki_title': 'Lady Be Good (aircraft)'}), 'Lady Be Good')
        self.assertEqual(topic_query({'wiki_title': 'https://en.wikipedia.org/wiki/Mary_Celeste#History'}),
                         'Mary Celeste')

    def test_length_cap(self):
        query = topic_query({'topic': 'word ' * 40})
        self.assertLessEqual(len(query), 80)
        self.assertFalse(query.endswith(' '))
        self.assertLessEqual(len(topic_query({'topic': 'x' * 200})), 80)

    def test_junk(self):
        self.assertEqual(topic_query({}), '')
        self.assertEqual(topic_query(None), '')
        self.assertEqual(topic_query({'wiki_title': 5, 'topic': None}), '')


# --------------------------------------------------------------------------- fake YouTube
def vid(i):
    return f'vid{i:08d}'


class FakeYouTube:
    """Answers search/videos/channels from synth() rows; counts calls like discover.YouTube."""

    def __init__(self, rows, *, hidden=(), fail=None):
        self.rows, self.hidden, self.fail = rows, set(hidden), fail
        self.calls, self.units, self.searches = [], 0, 0

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        self.units += 100 if endpoint == 'search' else 1
        self.searches += endpoint == 'search'
        if self.fail and endpoint == self.fail:
            from discover import DiscoveryError
            raise DiscoveryError('The YouTube API daily quota is used up. It resets at midnight Pacific time.')
        if endpoint == 'search':
            return {'items': [{'id': {'videoId': vid(i)}} for i in range(len(self.rows))] + [{'id': {}}, 'junk']}
        if endpoint == 'videos':
            items = []
            for video_id in params['id'].split(','):
                i = int(video_id[3:])
                row = self.rows[i]
                minutes, seconds = divmod(row['duration_s'], 60)
                items.append({'id': video_id, 'snippet': {
                    'publishedAt': (NOW - timedelta(days=row['age'])).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'channelId': f'UC{i:022d}', 'channelTitle': f'Channel {i}', 'title': f'Video {i}'},
                    'statistics': {'viewCount': str(row['views'])},
                    'contentDetails': {'duration': f'PT{minutes}M{seconds}S'}})
            return {'items': items}
        if endpoint == 'channels':
            items = []
            for channel in params['id'].split(','):
                i = int(channel[2:])
                stats = ({'hiddenSubscriberCount': True} if i in self.hidden else
                         {'subscriberCount': str(self.rows[i]['subs']), 'hiddenSubscriberCount': False})
                items.append({'id': channel, 'statistics': stats})
            return {'items': items}
        raise AssertionError(endpoint)


class YtGap(unittest.TestCase):
    def test_matches_pure_scores_and_uses_three_calls(self):
        rows = synth(**PROBE['mary_celeste'])
        youtube = FakeYouTube(rows)
        gap = yt_gap(youtube, 'Mary Celeste', NOW)
        self.assertEqual(gap, gap_scores(*to_inputs(rows), NOW))
        self.assertEqual([call[0] for call in youtube.calls], ['search', 'videos', 'channels'])
        self.assertEqual(youtube.units, 102)

    def test_search_parameters(self):
        youtube = FakeYouTube(synth(**PROBE['dyatlov']))
        yt_gap(youtube, '  Dyatlov   Pass incident ', NOW)
        endpoint, params = youtube.calls[0]
        self.assertEqual(endpoint, 'search')
        self.assertEqual(params, {'part': 'snippet', 'q': 'Dyatlov Pass incident', 'type': 'video',
                                  'order': 'relevance', 'publishedAfter': '2024-12-20T15:00:00Z', 'maxResults': 50,
                                  'regionCode': 'US', 'relevanceLanguage': 'en'})
        self.assertLessEqual(len(youtube.calls[1][1]['id'].split(',')), 50)
        self.assertLessEqual(len(youtube.calls[2][1]['id'].split(',')), 50)

    def test_hidden_subscribers(self):
        rows = synth(**PROBE['dyatlov'])
        youtube = FakeYouTube(rows, hidden=range(50))
        gap = yt_gap(youtube, 'Dyatlov', NOW)
        self.assertEqual(gap['crowd'], 0.0)
        self.assertEqual(gap['room'], 0.0)

    def test_empty_search_makes_no_more_calls(self):
        youtube = FakeYouTube([])
        self.assertFalse(yt_gap(youtube, 'nothing', NOW)['fad'])
        self.assertEqual(len(youtube.calls), 1)

    def test_errors_are_raised(self):
        from discover import DiscoveryError
        for endpoint in ('search', 'videos', 'channels'):
            with self.assertRaises(DiscoveryError):
                yt_gap(FakeYouTube(synth(**PROBE['flannan']), fail=endpoint), 'Flannan', NOW)
        with self.assertRaises(ValueError):
            yt_gap(FakeYouTube([]), '   ', NOW)

    def test_real_client_keeps_key_in_header_only(self):
        import discover
        rows = synth(**PROBE['somerton'])
        fake, urls = FakeYouTube(rows), []

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def opener(request, timeout=15):
            urls.append(request.full_url)
            self.assertEqual(request.get_header('X-goog-api-key'), FAKE_KEY)
            endpoint = request.full_url.split('/youtube/v3/')[1].split('?')[0]
            from urllib.parse import parse_qsl, urlsplit
            params = dict(parse_qsl(urlsplit(request.full_url).query))
            return Response(json.dumps(fake.get(endpoint, **params)).encode())

        with tempfile.TemporaryDirectory() as folder:
            cache = GapCache(Path(folder) / 'ytcache.json', clock=Clock())
            gap = checked_gap(discover.YouTube(FAKE_KEY, opener=opener), 'Somerton Man', NOW, cache)
            self.assertIsNotNone(gap)
            self.assertNotIn(FAKE_KEY, (Path(folder) / 'ytcache.json').read_text(encoding='utf-8'))
        self.assertEqual(len(urls), 3)
        self.assertFalse(any(FAKE_KEY in url for url in urls))


# --------------------------------------------------------------------------- cache
class GapCacheTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'ytcache.json'
        self.clock = Clock()
        self.cache = GapCache(self.path, clock=self.clock)

    def tearDown(self):
        self.folder.cleanup()

    def test_second_check_within_7_days_costs_nothing(self):
        youtube = FakeYouTube(synth(**PROBE['dyatlov']))
        first = checked_gap(youtube, 'Dyatlov Pass incident', NOW, self.cache)
        self.assertEqual(len(youtube.calls), 3)
        self.clock.advance(days=6, hours=23)
        second = checked_gap(youtube, 'dyatlov  pass INCIDENT', self.clock(), self.cache)
        self.assertEqual(len(youtube.calls), 3)
        self.assertEqual(first, second)

    def test_eight_day_entry_is_fetched_again(self):
        youtube = FakeYouTube(synth(**PROBE['dyatlov']))
        checked_gap(youtube, 'Dyatlov', NOW, self.cache)
        self.clock.advance(days=8)
        self.assertIsNone(self.cache.get('Dyatlov'))
        self.assertIsNotNone(self.cache.get('Dyatlov', max_days=10))
        checked_gap(youtube, 'Dyatlov', self.clock(), self.cache)
        self.assertEqual(len(youtube.calls), 6)

    def test_refresh_forces_a_fetch(self):
        youtube = FakeYouTube(synth(**PROBE['dyatlov']))
        checked_gap(youtube, 'Dyatlov', NOW, self.cache)
        checked_gap(youtube, 'Dyatlov', NOW, self.cache, refresh=True)
        self.assertEqual(len(youtube.calls), 6)

    def test_no_client_gives_cache_or_none(self):
        self.assertIsNone(checked_gap(None, 'Dyatlov', NOW, self.cache))
        self.cache.put('Dyatlov', probe_gap('dyatlov'))
        self.assertEqual(checked_gap(None, 'Dyatlov', NOW, self.cache)['room'], 1.0)

    def test_errors_store_nothing(self):
        from discover import DiscoveryError
        with self.assertRaises(DiscoveryError):
            checked_gap(FakeYouTube(synth(**PROBE['flannan']), fail='channels'), 'Flannan', NOW, self.cache)
        self.assertIsNone(self.cache.get('Flannan'))

    def test_31_day_entry_is_purged(self):
        self.cache.put('Old topic', probe_gap('flannan'))
        self.clock.advance(days=20)
        self.cache.put('Newer topic', probe_gap('dyatlov'))
        self.clock.advance(days=11)
        self.assertEqual(self.cache.purge(), 1)
        stored = json.loads(self.path.read_text(encoding='utf-8'))['entries']
        self.assertEqual(set(stored), {'newer topic'})
        self.assertEqual(self.cache.purge(), 0)

    def test_old_entries_purged_on_load_by_any_reader(self):
        old = (NOW - timedelta(days=31)).isoformat()
        self.path.write_text(json.dumps({'entries': {
            'old': {'demand_yt': 0.5, 'room': 0.5, 'crowd': 0.5, 'saturated': False, 'fad': False, 'checked_at': old},
            'bad': {'demand_yt': 'high'}, 'nodate': {'demand_yt': 0.1, 'room': 0.1, 'crowd': 0.1}}}),
            encoding='utf-8')
        self.assertIsNone(self.cache.get('old', max_days=100))
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8'))['entries'], {})

    def test_stored_file_holds_only_allowed_values(self):
        rows = synth(**PROBE['mary_celeste'])
        youtube = FakeYouTube(rows)
        checked_gap(youtube, 'Mary Celeste', NOW, self.cache)
        self.cache.put('Extra', {**probe_gap('dyatlov'), 'views': 203_678, 'channel': 'Big Channel',
                                 'video_id': vid(1), 'channel_id': 'UC' + 'x' * 22, 'demand_yt': 7})
        text = self.path.read_text(encoding='utf-8')
        data = json.loads(text)
        for entry in data['entries'].values():
            self.assertLessEqual(set(entry), GapCache.ALLOWED)
            self.assertEqual(set(entry), GapCache.ALLOWED)
            for key in ('demand_yt', 'room', 'crowd'):
                self.assertTrue(0 <= entry[key] <= 1)
                self.assertEqual(entry[key], round(entry[key], 2))
            for key in ('saturated', 'fad'):
                self.assertIsInstance(entry[key], bool)

        def numbers(value):
            if isinstance(value, dict):
                for item in value.values():
                    yield from numbers(item)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                yield value
        self.assertTrue(all(number <= 1 for number in numbers(data['entries'])))
        self.assertNotRegex(text, r'UC[A-Za-z0-9_-]{22}')
        self.assertNotIn('vid0000', text)
        self.assertNotIn('Channel', text)
        self.assertNotIn('Big Channel', text)

    def test_survives_restart_and_corrupt_file(self):
        self.cache.put('Dyatlov', probe_gap('dyatlov'))
        self.assertIsNotNone(GapCache(self.path, clock=self.clock).get('Dyatlov'))
        self.path.write_text('{not json', encoding='utf-8')
        with self.assertLogs('market.scan', 'WARNING'):
            self.assertIsNone(GapCache(self.path, clock=self.clock).get('Dyatlov'))
        self.assertTrue(self.path.with_name('ytcache.json.bad').exists())
        self.cache.put('Dyatlov', probe_gap('dyatlov'))
        self.assertIsNotNone(self.cache.get('Dyatlov'))

    def test_atomic_write_leaves_old_file_on_crash(self):
        self.cache.put('Dyatlov', probe_gap('dyatlov'))
        with patch('market.scan.os.replace', side_effect=OSError('crash')),                 self.assertLogs('market.scan', 'WARNING') as logs:
            self.cache.put('Mary Celeste', probe_gap('mary_celeste'))
        self.assertIn('OSError', logs.output[0])
        self.assertIsNotNone(self.cache.get('Dyatlov'))
        self.assertIsNone(self.cache.get('Mary Celeste'))
        self.assertEqual([p.name for p in Path(self.folder.name).iterdir()], ['ytcache.json'])

    def test_put_ignores_junk(self):
        self.cache.put('x', {'room': 0.5})
        self.cache.put('', probe_gap('dyatlov'))
        self.cache.put('y', None)
        self.assertFalse(self.path.exists())


# --------------------------------------------------------------------------- feeds
def featured_body(titles):
    articles = [{'title': t.replace(' ', '_'), 'normalizedtitle': t, 'views': 1000 * (i + 1), 'rank': i + 1,
                 'titles': {'canonical': t.replace(' ', '_'), 'normalized': t, 'display': f'<i>{t}</i>'},
                 'namespace': {'id': 0, 'text': ''}, 'extract': 'Some text about it.'}
                for i, t in enumerate(titles)]
    articles.append({'title': 'Special:Search', 'namespace': {'id': -1, 'text': 'Special'}})
    articles.append({'title': 'Main_Page', 'namespace': {'id': 0, 'text': ''}})
    return json.dumps({'tfa': {}, 'mostread': {'date': '2026-12-19Z', 'articles': articles}}).encode()


def onthisday_body(events):
    return json.dumps({'events': [
        {'text': f'Something happened at {title}.', 'year': year,
         'pages': [{'title': title.replace(' ', '_'), 'titles': {'normalized': title},
                    'namespace': {'id': 0, 'text': ''}}]}
        for title, year in events] + [{'text': 'BC', 'year': -44, 'pages': [{'title': 'Ides_of_March'}]}]}).encode()


class FakeFetch:
    def __init__(self, answers=None, status=200):
        self.answers, self.status, self.calls = answers or {}, status, []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        for part, body in self.answers.items():
            if part in url:
                return self.status, body
        return 404, b''


class Feeds(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'feeds.json'
        self.clock = Clock()
        self.cache = FeedCache(self.path, clock=self.clock)

    def tearDown(self):
        self.folder.cleanup()

    def test_generic_user_agent_even_with_wiki_contact(self):
        fetch = FakeFetch({'featured/2026/12/20': featured_body(['Mary Celeste']),
                           'onthisday/events': onthisday_body([])})
        with patch.dict(os.environ, {'WIKI_CONTACT': 'owner.person@example.com'}):
            feeds.mostread(date(2026, 12, 20), fetch, cache=self.cache)
            feeds.onthisday(1, 3, fetch, cache=self.cache)
            feeds.anniversary_hits({'Mary Celeste'}, date(2026, 12, 20), fetch, cache=self.cache)
        self.assertTrue(fetch.calls)
        for url, headers in fetch.calls:
            self.assertEqual(headers['User-Agent'], 'yt_shorts-market/1.0 (local desktop app)')
            self.assertEqual(set(headers), {'User-Agent', 'Accept'})
            self.assertNotIn('@', json.dumps(headers))
            self.assertNotIn('@', url)
            self.assertTrue(url.startswith('https://en.wikipedia.org/api/rest_v1/feed/'))

    def test_default_fetch_sends_generic_agent(self):
        seen = []

        class Response(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def urlopen(request, timeout=15):
            seen.append(request)
            return Response(featured_body(['Bell Witch']))

        with patch.dict(os.environ, {'WIKI_CONTACT': 'owner.person@example.com'}), \
                patch('market.feeds.urllib.request.urlopen', urlopen):
            self.assertEqual(feeds.mostread(date(2026, 12, 20)), ['Bell Witch'])
        self.assertEqual(seen[0].get_header('User-agent'), feeds.USER_AGENT)
        self.assertNotIn('owner', str(seen[0].header_items()))

    def test_mostread_titles_only(self):
        fetch = FakeFetch({'featured/2026/12/20': featured_body(
            ['Avengers: Doomsday', 'Killing of JonBenét Ramsey', 'Luigi Mangione', 'Mary Celeste'])})
        titles = feeds.mostread(date(2026, 12, 20), fetch, cache=self.cache)
        self.assertEqual(titles, ['Avengers: Doomsday', 'Killing of JonBenét Ramsey', 'Luigi Mangione',
                                  'Mary Celeste'])
        self.assertTrue(all(isinstance(t, str) for t in titles))
        stored = self.path.read_text(encoding='utf-8')
        self.assertNotIn('views', stored.replace('"version"', ''))
        self.assertNotIn('Some text', stored)
        self.assertNotIn('1000', stored)

    def test_mostread_24h_cache(self):
        fetch = FakeFetch({'featured/2026/12/20': featured_body(['Mary Celeste'])})
        day = date(2026, 12, 20)
        feeds.mostread(day, fetch, cache=self.cache)
        self.clock.advance(hours=23)
        self.assertEqual(feeds.mostread(day, fetch, cache=FeedCache(self.path, clock=self.clock)), ['Mary Celeste'])
        self.assertEqual(len(fetch.calls), 1)
        self.clock.advance(hours=2)
        feeds.mostread(day, fetch, cache=self.cache)
        self.assertEqual(len(fetch.calls), 2)

    def test_failure_is_empty_and_retried_after_an_hour(self):
        fetch = FakeFetch({'featured': b''}, status=429)
        day = date(2026, 12, 20)
        self.assertEqual(feeds.mostread(day, fetch, cache=self.cache), [])
        self.assertEqual(feeds.mostread(day, fetch, cache=self.cache), [])
        self.assertEqual(len(fetch.calls), 1)
        self.clock.advance(minutes=61)
        fetch.status, fetch.answers = 200, {'featured': featured_body(['Bell Witch'])}
        self.assertEqual(feeds.mostread(day, fetch, cache=self.cache), ['Bell Witch'])

    def test_broken_fetch_never_raises(self):
        def boom(url, headers):
            raise OSError('no network')
        self.assertEqual(feeds.mostread(date(2026, 12, 20), boom, cache=self.cache), [])
        self.assertEqual(feeds.onthisday(1, 3, lambda u, h: (200, b'not json'), cache=self.cache), [])
        self.assertEqual(feeds.onthisday(1, 4, lambda u, h: (200, b'[1, 2]'), cache=self.cache), [])
        self.assertEqual(feeds.anniversary_hits({'X'}, date(2026, 12, 20), boom, cache=self.cache), {})

    def test_recent_mostread(self):
        fetch = FakeFetch({'featured/2026/12/01': featured_body(['Mary Celeste']),
                           'featured/2026/12/20': featured_body(['Bell Witch'])})
        self.clock.moment = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
        feeds.mostread(date(2026, 12, 1), fetch, cache=self.cache)
        self.clock.moment = NOW
        feeds.mostread(date(2026, 12, 20), fetch, cache=self.cache)
        self.assertEqual(feeds.recent_mostread(date(2026, 12, 20), cache=self.cache), {'mary celeste', 'bell witch'})
        self.assertEqual(feeds.recent_mostread(date(2026, 12, 20), days=5, cache=self.cache), {'bell witch'})
        self.clock.moment = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)
        feeds.mostread(date(2026, 12, 23), FakeFetch(), cache=self.cache)   # a save prunes days past 21
        self.assertEqual(feeds.recent_mostread(date(2026, 12, 23), days=30, cache=self.cache), {'bell witch'})

    def test_onthisday_pairs(self):
        fetch = FakeFetch({'onthisday/events/01/03': onthisday_body([('Mary Celeste', 1872), ('Bell Witch', 1817)])})
        self.assertEqual(feeds.onthisday(1, 3, fetch, cache=self.cache), [('Mary Celeste', 1872), ('Bell Witch', 1817)])
        self.assertEqual(feeds.onthisday(1, 3, fetch, cache=self.cache), [('Mary Celeste', 1872), ('Bell Witch', 1817)])
        self.assertEqual(len(fetch.calls), 1)
        self.assertIn('/onthisday/events/01/03', fetch.calls[0][0])

    def test_anniversary_hits(self):
        today = date(2026, 12, 20)          # +14 = 2027-01-03, +30 = 2027-01-19
        fetch = FakeFetch({
            'onthisday/events/01/03': onthisday_body([('SS Baychimo', 1927), ('Somerton Man', 1977),
                                                      ('Isdal Woman', 1950), ('Not In Bank', 1927)]),
            'onthisday/events/01/19': onthisday_body([('Lady Be Good (aircraft)', 1902)])})
        hits = feeds.anniversary_hits({'SS_Baychimo', 'Somerton Man', 'Isdal Woman', 'lady be good (aircraft)'},
                                      today, fetch, cache=self.cache)
        self.assertEqual(hits, {'SS_Baychimo': (100, date(2027, 1, 3)),
                                'lady be good (aircraft)': (125, date(2027, 1, 19))})
        self.assertEqual(len(fetch.calls), 2)
        feeds.anniversary_hits({'SS_Baychimo'}, today, fetch, cache=self.cache)
        self.assertEqual(len(fetch.calls), 2)   # both dates cached

    def test_anniversary_remembered_until_out_of_window(self):
        today = date(2026, 12, 20)
        first = FakeFetch({'onthisday/events/01/19': onthisday_body([('Mary Celeste', 1927)])})
        feeds.anniversary_hits({'Mary Celeste'}, today, first, cache=self.cache)
        # Five days later the feed is down, but the 19 January hit (25 days ahead) is still known.
        self.clock.advance(days=5)
        later = FeedCache(self.path, clock=self.clock)
        hits = feeds.anniversary_hits({'Mary Celeste'}, today + timedelta(days=5), FakeFetch(status=500), cache=later)
        self.assertEqual(hits, {'Mary Celeste': (100, date(2027, 1, 19))})
        # Fewer than 10 days ahead: no longer counts.
        self.clock.moment = datetime(2027, 1, 12, 15, tzinfo=timezone.utc)
        self.assertEqual(feeds.anniversary_hits({'Mary Celeste'}, date(2027, 1, 12), FakeFetch(status=500),
                                                cache=later), {})
        stored = self.path.read_text(encoding='utf-8')
        self.assertNotIn('Something happened', stored)

    def test_memory_cache_when_no_path(self):
        fetch = FakeFetch({'featured': featured_body(['Bell Witch'])})
        cache = FeedCache(None, clock=self.clock)
        feeds.mostread(date(2026, 12, 20), fetch, cache=cache)
        feeds.mostread(date(2026, 12, 20), fetch, cache=cache)
        self.assertEqual(len(fetch.calls), 1)
        self.assertFalse(self.path.exists())


class NoSecrets(unittest.TestCase):
    def test_market_files_hold_no_key_or_contact(self):
        root = Path(scan.__file__).parent
        for name in ('scan.py', 'feeds.py'):
            text = (root / name).read_text(encoding='utf-8')
            self.assertNotIn(FAKE_KEY, text)
            self.assertNotIn('YOUTUBE_API_KEY', text)
            self.assertNotIn('load_env', text)
            self.assertNotRegex(text, r'[\w.+-]+@[\w-]+\.[\w.]+')


if __name__ == '__main__':
    unittest.main()
