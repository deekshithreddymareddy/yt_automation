"""Video discovery with a fake YouTube API and a fake Claude: no network, quota or credits."""
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import discover
from claude_ai import AIError
from discover import DiscoveryError, DiscoveryService, YouTube, parse_channel, parse_duration

NOW = datetime.now(timezone.utc)


def vid(number):
    return f'video{number:06d}'


def item(video_id, title, *, days_old=10, views=10_000, duration='PT20M', license='creativeCommon',
         language='en', live='none', likes=500, comments=50, kids=False, channel='Creator'):
    published = (NOW - timedelta(days=days_old)).strftime('%Y-%m-%dT%H:%M:%SZ')
    return {'id': video_id,
            'snippet': {'title': title, 'channelTitle': channel, 'description': f'About {title}', 'tags': ['tag'],
                        'publishedAt': published, 'liveBroadcastContent': live, 'defaultAudioLanguage': language},
            'statistics': {'viewCount': str(views), 'likeCount': str(likes), 'commentCount': str(comments)},
            'contentDetails': {'duration': duration}, 'status': {'license': license, 'madeForKids': kids}}


class FakeYouTube:
    def __init__(self, videos, *, cc_ids=(), hot_ids=(), channels=None):
        self.videos = {video['id']: video for video in videos}
        self.cc_ids, self.hot_ids, self.channels = list(cc_ids), list(hot_ids), channels or {}
        self.calls, self.units = [], 0

    def get(self, endpoint, **params):
        self.calls.append((endpoint, params))
        self.units += 100 if endpoint == 'search' else 1
        if endpoint == 'search':
            ids = self.cc_ids if params.get('videoLicense') == 'creativeCommon' else self.hot_ids
            return {'items': [{'id': {'videoId': video_id}} for video_id in ids]}
        if endpoint == 'videos':
            return {'items': [self.videos[i] for i in params['id'].split(',') if i in self.videos]}
        if endpoint == 'channels':
            name = params.get('forHandle') or params.get('id')
            if name not in self.channels:
                return {'items': []}
            return {'items': [{'contentDetails': {'relatedPlaylists': {'uploads': 'UU-' + name}}}]}
        if endpoint == 'playlistItems':
            return {'items': [{'contentDetails': {'videoId': video_id}}
                              for video_id in self.channels[params['playlistId'][3:]]]}
        raise AssertionError(endpoint)


class FakeEngine:
    name = 'claude'

    def __init__(self, response=None, error=None):
        self.response, self.error, self.prompts = response, error, []

    def ask_json(self, system, prompt, schema, **options):
        self.prompts.append((system, prompt, schema, options))
        if self.error:
            raise self.error
        return self.response

    def summary(self):
        return {'engine': 'claude', 'calls': len(self.prompts), 'estimated_cost_usd': 0.05}


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def service(self, youtube, engine=None):
        return DiscoveryService(self.root, youtube_factory=lambda: youtube, engine_factory=lambda: engine)

    def creative_commons_world(self):
        videos = [item(vid(1), 'How I paid off debt', days_old=10, views=50_000),
                  item(vid(2), 'Budget tips that work', days_old=2, views=20_000, duration='PT31M'),
                  item(vid(3), 'Quick tip', duration='PT50S'),
                  item(vid(4), 'Live money Q&A', live='upcoming'),
                  item(vid(5), 'Hindi money talk', language='hi'),
                  item(vid(6), 'Not reusable', license='youtube'),
                  item(vid(7), 'AI side hustles explode', days_old=2, views=900_000, license='youtube'),
                  item(vid(8), 'Rates cut this week', days_old=1, views=300_000, license='youtube')]
        return FakeYouTube(videos, cc_ids=[vid(n) for n in range(1, 7)], hot_ids=[vid(7), vid(8)])

    def test_durations_and_channel_inputs(self):
        self.assertEqual(parse_duration('PT1H2M3S'), 3723)
        self.assertEqual(parse_duration('P1DT2H'), 93_600)
        self.assertEqual(parse_duration('PT45S'), 45)
        self.assertEqual(parse_duration(''), 0)
        self.assertEqual(parse_duration('soon'), 0)
        channel_id = 'UC' + 'a' * 22
        self.assertEqual(parse_channel('@MyChannel'), ('handle', '@MyChannel'))
        self.assertEqual(parse_channel('https://www.youtube.com/@MyChannel/videos'), ('handle', '@MyChannel'))
        self.assertEqual(parse_channel(f'youtube.com/channel/{channel_id}'), ('id', channel_id))
        self.assertEqual(parse_channel(channel_id), ('id', channel_id))
        for bad in ('https://example.com/@MyChannel', 'my channel', '@x'):
            with self.subTest(bad=bad), self.assertRaises(DiscoveryError) as caught:
                parse_channel(bad)
            self.assertEqual(caught.exception.status, 422)

    def test_creative_commons_candidates_are_filtered_ranked_and_credited(self):
        youtube = self.creative_commons_world()
        # Candidates reach Claude busiest first: index 0 is video 2 (10k a day), index 1 video 1 (5k a day).
        engine = FakeEngine({'trending': [{'topic': 'AI side hustles', 'why': 'Top video this week.',
                                           'short_idea': 'Three side hustles in 30 seconds'}],
                             'ranking': [{'index': 0, 'potential': 6, 'reason': 'Busy but generic.', 'trend': ''},
                                         {'index': 1, 'potential': 9, 'reason': 'A personal debt story.',
                                          'trend': 'AI side hustles'}],
                             'pick': 1})
        result = self.service(youtube, engine).discover('personal finance')
        self.assertEqual([video['id'] for video in result['candidates']], [vid(1), vid(2)])
        best, second = result['candidates']
        self.assertEqual((best['potential'], best['potential_label'], best['best']), (9, 'High', True))
        self.assertEqual((second['potential_label'], second['best']), ('Medium', False))
        self.assertEqual(result['picked']['id'], vid(1))
        self.assertEqual(best['trend'], 'AI side hustles')
        self.assertIn('"How I paid off debt" by Creator', best['credit'])
        self.assertIn('CC BY', best['credit'])
        self.assertEqual(result['trending'][0]['topic'], 'AI side hustles')
        self.assertEqual([video['title'] for video in result['hot']], ['AI side hustles explode', 'Rates cut this week'])
        # A short, a live stream and a Hindi video are skipped; a non-CC video is never a candidate.
        self.assertEqual(result['skipped'], 3)
        self.assertEqual(result['youtube_units'], 202)
        system, prompt, _, options = engine.prompts[0]
        self.assertIn('untrusted', system)
        self.assertEqual(options['effort'], 'medium')
        self.assertIn('AI side hustles explode', prompt)
        self.assertIn('Budget tips that work', prompt)
        for excluded in ('Quick tip', 'Live money', 'Hindi money', 'Not reusable'):
            self.assertNotIn(excluded, prompt)
        searches = [params for endpoint, params in youtube.calls if endpoint == 'search']
        self.assertEqual(searches[0]['order'], 'viewCount')
        self.assertIn('publishedAfter', searches[0])
        self.assertEqual(searches[1]['videoLicense'], 'creativeCommon')
        self.assertTrue(all(params['relevanceLanguage'] == 'en' for params in searches))

    def test_channels_compare_with_the_channel_usual_and_rank_by_numbers_without_claude(self):
        videos = [item(vid(11), 'Old one', days_old=30, views=1_000, license='youtube'),
                  item(vid(12), 'Another', days_old=20, views=1_000, license='youtube'),
                  item(vid(13), 'The breakout', days_old=10, views=5_000, license='youtube'),
                  item(vid(14), 'Brand new', days_old=1, views=3_000, license='youtube')]
        youtube = FakeYouTube(videos, channels={'@mykitchen': [vid(n) for n in range(11, 15)]})
        result = self.service(youtube, engine=None).discover('cooking', 'channels',
                                                             ['https://www.youtube.com/@mykitchen'])
        by_id = {video['id']: video for video in result['candidates']}
        self.assertEqual(by_id[vid(13)]['vs_channel'], 5.0)
        self.assertEqual(by_id[vid(11)]['vs_channel'], 1.0)
        self.assertIsNone(by_id[vid(14)]['vs_channel'], 'Too new to compare with the usual.')
        self.assertEqual(result['picked']['id'], vid(13))
        self.assertEqual([video['potential'] for video in result['candidates']], [10, 7, 4, 1])
        self.assertTrue(all(video['judged_by'] == 'numbers' and 'credit' not in video
                            for video in result['candidates']))
        self.assertIn('Claude is not available', ' '.join(result['notes']))
        self.assertEqual(result['trending'], [])
        self.assertEqual(result['youtube_units'], 103)
        self.assertIn(('channels', {'part': 'contentDetails', 'forHandle': '@mykitchen'}), youtube.calls)
        with self.assertRaises(DiscoveryError) as caught:
            self.service(youtube).discover('cooking', 'channels', ['@someone-else'])
        self.assertEqual(caught.exception.status, 422)

    def test_claude_errors_and_bad_rows_fall_back_to_numbers(self):
        failing = FakeEngine(error=AIError('Video discovery: Claude rate limit reached after retries.'))
        result = self.service(self.creative_commons_world(), failing).discover('personal finance')
        self.assertTrue(all(video['judged_by'] == 'numbers' for video in result['candidates']))
        self.assertIn('rate limit', ' '.join(result['notes']))
        self.assertIsNotNone(result['picked'])
        sloppy = FakeEngine({'trending': [{'topic': ' ', 'why': '', 'short_idea': ''}],
                             'ranking': [{'index': 99, 'potential': 9, 'reason': 'x', 'trend': ''},
                                         {'index': 0, 'potential': 42, 'reason': 'Huge.', 'trend': ''},
                                         {'index': 0, 'potential': 1, 'reason': 'Duplicate.', 'trend': ''}],
                             'pick': -1})
        result = self.service(self.creative_commons_world(), sloppy).discover('personal finance')
        judged = {video['id']: video for video in result['candidates']}
        self.assertEqual((judged[vid(2)]['potential'], judged[vid(2)]['judged_by']), (10, 'claude'))
        self.assertEqual(judged[vid(1)]['judged_by'], 'numbers')
        self.assertEqual(result['picked']['id'], vid(2), 'An invalid pick falls back to the top-ranked video.')
        self.assertEqual(result['trending'], [])

    def test_results_are_cached_and_used_or_made_videos_are_not_picked_again(self):
        youtube = self.creative_commons_world()
        engine = FakeEngine({'trending': [], 'ranking': [{'index': 0, 'potential': 6, 'reason': '', 'trend': ''},
                                                         {'index': 1, 'potential': 9, 'reason': '', 'trend': ''}],
                             'pick': 1})
        service = self.service(youtube, engine)
        first = service.discover('Personal  Finance')
        calls = len(youtube.calls)
        second = service.discover('personal finance')
        self.assertTrue(second['cached'])
        self.assertEqual((len(youtube.calls), len(engine.prompts)), (calls, 1))
        service.mark_used(first['picked']['id'])
        again = service.discover('personal finance')
        self.assertEqual(again['picked']['id'], vid(2))
        self.assertTrue(again['candidates'][-1]['already_made'])
        made = self.root / vid(2)
        made.mkdir()
        (made / 'clip1.mp4').write_bytes(b'x')
        self.assertIsNone(service.discover('personal finance')['picked'])
        self.assertEqual(service.known_video(vid(1))['title'], 'How I paid off debt')
        self.assertIsNone(service.known_video(vid(9)))
        service.discover('personal finance', refresh=True)
        self.assertGreater(len(youtube.calls), calls)

    def test_bad_requests_missing_key_and_busy_searches_are_clear(self):
        service = self.service(self.creative_commons_world())
        for arguments in (('a',), ('money', 'everything'), ('money', 'channels', []),
                          ('money', 'channels', [f'@channel{n}' for n in range(11)])):
            with self.subTest(arguments=arguments), self.assertRaises(DiscoveryError) as caught:
                service.discover(*arguments)
            self.assertEqual(caught.exception.status, 422)
        with (patch.object(discover, 'setting', return_value='') as setting,
              patch.object(discover, 'load_env') as reload, self.assertRaises(DiscoveryError) as caught):
            DiscoveryService(self.root).discover('money')
        self.assertEqual(caught.exception.status, 503)
        self.assertIn('YOUTUBE_API_KEY', str(caught.exception))
        # A key added to .env after startup is found without restarting the app.
        reload.assert_called_once_with(force=True)
        self.assertEqual(setting.call_count, 2)
        with patch.object(discover, 'setting', side_effect=['', 'new-key']), patch.object(discover, 'load_env'):
            self.assertEqual(discover.youtube_key(), 'new-key')
        service.search_lock.acquire()
        self.addCleanup(service.search_lock.release)
        with self.assertRaises(DiscoveryError) as caught:
            service.discover('money')
        self.assertEqual(caught.exception.status, 429)

    def test_trending_topics_reach_the_idea_list_once_and_numbers_are_put_in_words(self):
        engine = FakeEngine({'trending': [{'topic': 'AI side hustles', 'why': 'Top video this week.',
                                           'short_idea': 'Three side hustles in 30 seconds'}],
                             'ranking': [], 'pick': 0})
        seen = []
        service = DiscoveryService(self.root, youtube_factory=self.creative_commons_world,
                                   engine_factory=lambda: engine, topic_sink=lambda *given: seen.append(given))
        result = service.discover('personal finance')
        self.assertEqual(seen, [('personal finance', result['trending'])])
        seen[0][1][0]['topic'] = 'changed by the idea list'
        self.assertEqual(service.discover('personal finance')['trending'][0]['topic'], 'AI side hustles')
        self.assertEqual(len(seen), 1, 'A saved search is not filed a second time.')

        def broken(topic, trending):
            raise OSError('the idea list is read-only')

        service = DiscoveryService(self.root, youtube_factory=self.creative_commons_world,
                                   engine_factory=lambda: engine, topic_sink=broken)
        with self.assertLogs('discover', level='WARNING'):
            self.assertEqual(service.discover('personal finance')['trending'][0]['topic'], 'AI side hustles')
        # Without Claude there are no trending topics, so nothing is filed.
        seen.clear()
        videos = [item(vid(11), 'Old one', days_old=30, views=1_000, license='youtube'),
                  item(vid(12), 'Another', days_old=20, views=1_000, license='youtube'),
                  item(vid(13), 'The breakout', days_old=10, views=5_000, license='youtube')]
        youtube = FakeYouTube(videos, channels={'@mykitchen': [vid(n) for n in range(11, 14)]})
        service = DiscoveryService(self.root, youtube_factory=lambda: youtube, engine_factory=lambda: None,
                                   topic_sink=lambda *given: seen.append(given))
        by_id = {video['id']: video for video in service.discover('cooking', 'channels', ['@mykitchen'])['candidates']}
        self.assertEqual(seen, [])
        # The comparison with the channel is told in words: no number worked out from YouTube's figures is shown.
        self.assertIn("far above the channel's usual views", by_id[vid(13)]['reason'])
        self.assertIn("about the channel's usual views", by_id[vid(11)]['reason'])
        self.assertNotRegex(by_id[vid(13)]['reason'], r'\dx ')
        self.assertEqual([discover.usual_words(ratio) for ratio in (3, 1.5, 0.75, 0.2)],
                         ["far above the channel's usual views", "well above the channel's usual views",
                          "about the channel's usual views", "below the channel's usual views"])


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class YouTubeClientTests(unittest.TestCase):
    def test_key_travels_in_a_header_and_errors_never_show_it(self):
        seen = []

        def opener(request, timeout):
            seen.append(request)
            return Response(json.dumps({'items': []}).encode())

        client = YouTube('SECRET-KEY', opener=opener)
        self.assertEqual(client.get('search', q='money', part='id'), {'items': []})
        self.assertEqual(client.get('videos', id='x'), {'items': []})
        self.assertEqual(client.units, 101)
        self.assertEqual(client.searches, 1, 'Searches are counted apart: only 100 a day are free.')
        self.assertNotIn('SECRET-KEY', seen[0].full_url)
        self.assertEqual(seen[0].get_header('X-goog-api-key'), 'SECRET-KEY')
        cases = [(403, {'errors': [{'reason': 'quotaExceeded'}]}, 'quota is used up'),
                 (400, {'details': [{'reason': 'API_KEY_INVALID'}]}, 'rejected the API key'),
                 (403, {'errors': [{'reason': 'accessNotConfigured'}]}, 'YouTube Data API v3'),
                 (500, {}, 'YouTube API error 500')]
        for code, error, expected in cases:
            body = json.dumps({'error': {**error, 'message': 'details for SECRET-KEY'}}).encode()

            def failing(request, timeout, code=code, body=body):
                raise urllib.error.HTTPError(request.full_url, code, 'error', {}, io.BytesIO(body))

            with self.subTest(code=code), self.assertRaises(DiscoveryError) as caught:
                YouTube('SECRET-KEY', opener=failing).get('search', q='money')
            self.assertIn(expected, str(caught.exception))
            self.assertNotIn('SECRET-KEY', str(caught.exception))

        def offline(request, timeout):
            raise urllib.error.URLError('no route to SECRET-KEY')

        with self.assertRaises(DiscoveryError) as caught:
            YouTube('SECRET-KEY', opener=offline).get('search', q='money')
        self.assertIn('Cannot reach YouTube', str(caught.exception))
        self.assertNotIn('SECRET-KEY', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
