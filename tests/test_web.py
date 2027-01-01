"""Queue/API contracts, with fake pipelines so these tests never use the GPU."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from autopilot import AutopilotService
from discover import DiscoveryError
import main
from main import create_app
from pipeline import PipelineError
import topicbank

from test_topicbank import FakeEngine as IdeaEngine, distinct

URL = 'https://www.youtube.com/watch?v=AbCdEfGhI12'
BODY = {'url': URL, 'language': 'en', 'top': 5}
PICK = {'id': 'PiCkEdViD01', 'url': 'https://www.youtube.com/watch?v=PiCkEdViD01', 'title': 'How I paid off debt',
        'credit': 'Credit: "How I paid off debt" by Creator (https://www.youtube.com/watch?v=PiCkEdViD01), licensed CC BY.'}


class FakeDiscovery:
    def __init__(self, picked=PICK, error=None):
        self.picked, self.error, self.calls, self.used = picked, error, [], []

    def discover(self, topic, source, channels, *, refresh=False):
        self.calls.append((topic, source, list(channels), refresh))
        if self.error:
            raise self.error
        return {'topic': topic, 'candidates': [self.picked] if self.picked else [], 'picked': self.picked,
                'trending': [], 'hot': [], 'notes': [], 'youtube_units': 202, 'ai': None, 'cached': False}

    def known_video(self, video_id):
        return self.picked if self.picked and self.picked['id'] == video_id else None

    def mark_used(self, video_id):
        self.used.append(video_id)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.outputs = self.root / 'outputs'
        self.outputs.mkdir()
        self.video = self.outputs / 'clip1.mp4'
        self.video.write_bytes(b'0123456789abcdef')

    def result(self):
        return {'status': 'completed', 'clip_paths': [str(self.video)],
                'stages': {'render': {'seconds': 0.01, 'status': 'completed'}}}

    def client(self, runner=None, **options):
        app = create_app(runner=runner or (lambda *args: self.result()), output_root=self.outputs, **options)
        return self.stack.enter_context(TestClient(app, base_url='http://127.0.0.1'))

    def submit(self, client, **overrides):
        response = client.post('/api/jobs', json={**BODY, **overrides})
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()['id']

    def wait_done(self, client, job_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            response = client.get(f'/api/jobs/{job_id}')
            self.assertEqual(response.status_code, 200)
            job = response.json()
            if job['status'] in ('done', 'error'):
                return job
            time.sleep(0.01)
        self.fail('The background worker did not finish.')

    def test_page_and_clear_validation(self):
        client = self.client()
        page = client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('Make Shorts', page.text)
        self.assertIn('setTimeout(poll, 2000)', page.text)
        self.assertIn('Find a video for me', page.text)
        self.assertIn('<option value="en" selected>English</option></select>', page.text)
        for name in ('Telugu', 'Hindi', 'Detect automatically'):
            self.assertNotIn(name, page.text)
        for values in ({'url': 'https://example.com/video'}, {'url': 'file:///video.mp4'},
                       {'top': 0}, {'top': 9}, {'top': 1.5}, {'top': True}, {'language': 'xx'},
                       {'language': 'te'}, {'language': 'hi'}, {'language': 'auto'}):
            with self.subTest(values=values):
                response = client.post('/api/jobs', json={**BODY, **values})
                self.assertEqual(response.status_code, 422)
                self.assertIsInstance(response.json()['detail'], str)
        self.assertIn('valid YouTube', client.post('/api/jobs', json={**BODY, 'url': 'bad'}).json()['detail'])
        self.assertEqual(client.get('/api/jobs/missing').status_code, 404)

    def test_fifo_queue_is_nonblocking_and_serial(self):
        entered, release = threading.Event(), threading.Event()
        calls, active = [], []

        def runner(url, top, language, callback):
            active.append(top)
            self.assertEqual(len(active), 1, 'Two pipelines ran concurrently!')
            calls.append((url, top, language))
            callback({'stage': 'highlights', 'status': 'running', 'completed_stages': 2, 'message': 'Choosing moments'})
            if len(calls) == 1:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Test release timed out')
            active.pop()
            return self.result()

        client = self.client(runner)
        self.addCleanup(release.set)
        first = self.submit(client, top=3, language='en')
        self.assertTrue(entered.wait(3))
        second = self.submit(client, top=2)
        first_status = client.get(f'/api/jobs/{first}').json()
        second_status = client.get(f'/api/jobs/{second}').json()
        self.assertEqual(first_status['status'], 'highlights')
        self.assertEqual(first_status['completed_stages'], 2)
        self.assertEqual(second_status['status'], 'queued')
        self.assertEqual(second_status['queue_position'], 1)
        self.assertEqual(len(calls), 1)
        release.set()
        self.assertEqual(self.wait_done(client, first)['status'], 'done')
        self.assertEqual(self.wait_done(client, second)['status'], 'done')
        self.assertEqual(calls, [(URL, 3, 'en'), (URL, 2, 'en')])

    def test_full_queue_has_clear_error(self):
        entered, release = threading.Event(), threading.Event()

        def runner(*args):
            entered.set()
            if not release.wait(5):
                raise RuntimeError('Test release timed out')
            return self.result()

        client = self.client(runner, queue_limit=1)
        self.addCleanup(release.set)
        self.submit(client)
        self.assertTrue(entered.wait(3))
        self.submit(client)
        response = client.post('/api/jobs', json=BODY)
        self.assertEqual(response.status_code, 429)
        self.assertIn('queue is full', response.json()['detail'])
        release.set()

    def test_stage_failure_does_not_stop_next_job(self):
        calls = []

        def runner(*args):
            calls.append(1)
            if len(calls) == 1:
                raise PipelineError('highlights', 'Ollama is unavailable', 'python pipeline.py --from-stage highlights', self.outputs / 'report.json')
            return self.result()

        client = self.client(runner)
        failed = self.wait_done(client, self.submit(client))
        self.assertEqual(failed['status'], 'error')
        self.assertEqual(failed['failed_stage'], 'highlights')
        self.assertIn('Ollama is unavailable', failed['error'])
        self.assertIn('--from-stage highlights', failed['resume_command'])
        self.assertEqual(self.wait_done(client, self.submit(client))['status'], 'done')

    def test_interrupted_pipeline_keeps_worker_alive(self):
        calls = []

        def runner(*args):
            calls.append(1)
            if len(calls) == 1:
                raise KeyboardInterrupt()
            return self.result()

        client = self.client(runner)
        failed = self.wait_done(client, self.submit(client))
        self.assertEqual(failed['status'], 'error')
        self.assertIn('interrupted', failed['error'])
        self.assertEqual(self.wait_done(client, self.submit(client))['status'], 'done')

    def test_video_playback_ranges_and_download(self):
        client = self.client()
        job = self.wait_done(client, self.submit(client))
        self.assertEqual(job['status'], 'done')
        self.assertEqual(job['completed_stages'], 4)
        self.assertIn('render', job['timings'])
        self.assertNotIn('started_clock', job)
        clip = job['clips'][0]
        response = client.get(clip['url'])
        self.assertEqual(response.content, self.video.read_bytes())
        self.assertEqual(response.headers['content-type'], 'video/mp4')
        self.assertIn('inline', response.headers['content-disposition'])
        partial = client.get(clip['url'], headers={'Range': 'bytes=2-5'})
        self.assertEqual(partial.status_code, 206)
        self.assertEqual(partial.content, b'2345')
        self.assertEqual(partial.headers['content-range'], 'bytes 2-5/16')
        self.assertEqual(client.head(clip['url']).content, b'')
        response = client.get(clip['download_url'])
        self.assertIn('attachment', response.headers['content-disposition'])
        self.assertEqual(response.content, self.video.read_bytes())
        self.assertEqual(client.get(f"/outputs/{job['id']}/transcript.json").status_code, 404)
        self.assertEqual(client.get('/outputs/invalid/clip1.mp4').status_code, 404)

    def test_rerender_does_not_replace_previous_job_video(self):
        calls = []

        def runner(*args):
            calls.append(1)
            temporary = self.outputs / 'render.tmp'
            temporary.write_bytes(f'video version {len(calls)}'.encode())
            os.replace(temporary, self.video)
            return self.result()

        client = self.client(runner)
        first = self.wait_done(client, self.submit(client))['clips'][0]['url']
        second = self.wait_done(client, self.submit(client))['clips'][0]['url']
        self.assertEqual(client.get(first).content, b'video version 1')
        self.assertEqual(client.get(second).content, b'video version 2')

    def test_outside_output_file_cannot_be_served(self):
        outside = self.root / 'private.mp4'
        outside.write_bytes(b'private')
        client = self.client(lambda *args: {'status': 'completed', 'clip_paths': [str(outside)]})
        job = self.wait_done(client, self.submit(client))
        self.assertEqual(job['status'], 'error')
        self.assertEqual(job['clips'], [])

    def test_no_clips_is_an_actionable_error(self):
        client = self.client(lambda *args: {'status': 'completed', 'clip_paths': []})
        job = self.wait_done(client, self.submit(client))
        self.assertEqual(job['status'], 'error')
        self.assertIn('No suitable clips', job['message'])
        self.assertEqual(job['clips'], [])

    def test_links_and_uploads_are_transcribed_as_english_only(self):
        calls = []
        def runner(source, top, language, callback):
            calls.append(language)
            return self.result()
        client = self.client(runner)
        response = client.post('/api/jobs', json={'url': URL})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.wait_done(client, response.json()['id'])['status'], 'done')
        response = client.post('/api/jobs/upload', files={'file': ('source.mp4', b'video', 'video/mp4')})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.wait_done(client, response.json()['id'])['status'], 'done')
        # The pipeline is told English, so Whisper never guesses another language.
        self.assertEqual(calls, ['en', 'en'])
        uploads = self.outputs / '.web_jobs' / 'uploads'
        before = sorted(uploads.iterdir())
        for language in ('te', 'hi', 'auto'):
            with self.subTest(language=language):
                response = client.post('/api/jobs/upload', data={'language': language},
                                       files={'file': ('source.mp4', b'video', 'video/mp4')})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(sorted(uploads.iterdir()), before, 'A rejected upload left files behind.')
        self.assertEqual(calls, ['en', 'en'], 'A rejected upload was queued.')

    def test_auto_pick_queues_the_best_video_with_its_title_and_credit(self):
        calls = []

        def runner(source, top, language, callback):
            calls.append((source, top, language))
            return {**self.result(), 'clips': [{'title': 'Debt-free in a year', 'description': 'My story.'}]}

        discovery = FakeDiscovery()
        client = self.client(runner, discovery=discovery)
        response = client.post('/api/discover', json={'topic': 'personal finance', 'auto': True, 'top': 2})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data['job']['source_name'], 'How I paid off debt')
        self.assertEqual(discovery.calls, [('personal finance', 'creative_commons', [], False)])
        self.assertEqual(discovery.used, [PICK['id']])
        job = self.wait_done(client, data['job']['id'])
        self.assertEqual(calls, [(PICK['url'], 2, 'en')])
        self.assertEqual(job['credit'], PICK['credit'])
        self.assertEqual(job['clips'][0]['description'], 'My story.\n\n' + PICK['credit'])
        # Without auto, results come back and nothing is queued.
        response = client.post('/api/discover', json={'topic': 'personal finance', 'source': 'channels',
                                                      'channels': ['@mykitchen'], 'refresh': True})
        self.assertIsNone(response.json()['job'])
        self.assertEqual(discovery.calls[-1], ('personal finance', 'channels', ['@mykitchen'], True))

    def test_make_shorts_from_a_listed_video(self):
        calls = []

        def runner(source, top, language, callback):
            calls.append((source, top))
            return self.result()

        client = self.client(runner, discovery=FakeDiscovery())
        response = client.post('/api/discover/use', json={'video_id': PICK['id'], 'top': 3})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(self.wait_done(client, response.json()['id'])['status'], 'done')
        self.assertEqual(calls, [(PICK['url'], 3)])
        self.assertEqual(client.post('/api/discover/use', json={'video_id': 'NotListed01'}).status_code, 404)
        self.assertEqual(client.post('/api/discover/use', json={'video_id': 'bad id'}).status_code, 422)

    def test_discovery_errors_validation_and_no_pick_are_clear(self):
        discovery = FakeDiscovery(error=DiscoveryError('Add YOUTUBE_API_KEY to .env.', 503))
        client = self.client(discovery=discovery)
        response = client.post('/api/discover', json={'topic': 'money'})
        self.assertEqual((response.status_code, response.json()['detail']), (503, 'Add YOUTUBE_API_KEY to .env.'))
        for body in ({'topic': 'x'}, {'topic': 'money', 'source': 'everything'}, {'topic': 'money', 'top': 9},
                     {'topic': 'money', 'channels': ['@abc'] * 11}, {'topic': 'money', 'extra': 1}):
            with self.subTest(body=body):
                self.assertEqual(client.post('/api/discover', json=body).status_code, 422)
        discovery.error, discovery.picked = None, None
        response = client.post('/api/discover', json={'topic': 'money', 'auto': True})
        self.assertEqual(response.status_code, 422)
        self.assertIn('No suitable video', response.json()['detail'])

    def test_discovery_is_owner_only_on_a_shared_link(self):
        origin = 'https://test-8000.inc1.devtunnels.ms'
        discovery = FakeDiscovery()
        client = self.client(public_origin=origin, discovery=discovery)
        for path, body in (('/api/discover', {'topic': 'money'}), ('/api/discover/use', {'video_id': PICK['id']})):
            with self.subTest(path=path):
                self.assertEqual(client.post(path, json=body, headers={'Origin': origin}).status_code, 403)
        self.assertEqual(discovery.calls, [])

    def test_draft_label_and_warning_reach_the_browser(self):
        client = self.client(lambda *args: {**self.result(),
            'clips': [{'title': 'Review this moment', 'review_required': True}],
            'warnings': ['Review this draft before publishing.']})
        job = self.wait_done(client, self.submit(client))
        self.assertTrue(job['clips'][0]['review_required'])
        self.assertIn('Review this draft', job['message'])

    def test_multiline_encoder_error_is_not_hidden(self):
        def runner(*args):
            raise PipelineError('render', 'Video encoding failed:\nlibx264: invalid filter',
                                'resume command', self.outputs / 'report.json')
        client = self.client(runner)
        job = self.wait_done(client, self.submit(client))
        self.assertIn('libx264: invalid filter', job['error'])
        self.assertNotIn('Resume:', job['error'])

    def test_requested_count_shortfall_and_titles_are_visible(self):
        def runner(*args):
            return {**self.result(), 'selection': {'shortfall_reason': 'Only one complete story passed review.'},
                    'clips': [{'title': 'The complete story 🎯',
                               'title_options': [{'text': 'The complete story 🎯', 'score': 9}]}]}
        client = self.client(runner)
        job = self.wait_done(client, self.submit(client, top=2))
        self.assertEqual((job['requested_count'], job['generated_count']), (2, 1))
        self.assertIn('1 of 2', job['message'])
        self.assertIn('Only one complete story', job['message'])
        self.assertEqual(job['clips'][0]['title'], 'The complete story 🎯')
        title = client.get(job['clips'][0]['title_download_url'])
        self.assertEqual(title.text.strip(), 'The complete story 🎯')
        self.assertIn('attachment', title.headers['content-disposition'])
        # A fresh page does not delete output videos or upload files.
        client.get('/')
        self.assertEqual(client.get(job['clips'][0]['url']).content, self.video.read_bytes())

    def test_no_other_site_may_show_a_page_inside_its_own(self):
        client = self.client()
        job = self.wait_done(client, self.submit(client))
        for path in ('/', f'/api/jobs/{job["id"]}', job['clips'][0]['url'], '/no-such-page', '/seo'):
            with self.subTest(path=path):
                headers = client.get(path).headers
                self.assertEqual(headers['x-frame-options'], 'DENY')
                self.assertIn("frame-ancestors 'none'", headers['content-security-policy'])
                self.assertEqual(headers['x-content-type-options'], 'nosniff')
        refused = client.post('/api/jobs', json=BODY, headers={'Origin': 'https://attacker.example'})
        self.assertEqual(refused.headers['x-frame-options'], 'DENY')      # also on an answer that refuses
        strict = client.get('/seo').headers['content-security-policy']
        self.assertIn("script-src 'self'", strict)              # SEO Studio keeps its own, stricter rule

    def test_an_upload_that_is_too_large_is_refused_before_it_is_kept(self):
        calls = []
        client = self.client(lambda *args: calls.append(args) or self.result(), upload_limit=2000)
        uploads = self.outputs / '.web_jobs' / 'uploads'
        small = client.post('/api/jobs/upload', files={'file': ('source.mp4', b'v' * 500, 'video/mp4')})
        self.assertEqual(small.status_code, 202, small.text)
        self.wait_done(client, small.json()['id'])
        before = sorted(uploads.iterdir())
        large = client.post('/api/jobs/upload', files={'file': ('source.mp4', b'v' * 5000, 'video/mp4')})
        self.assertEqual(large.status_code, 413, large.text)
        self.assertIn('can be at most', large.json()['detail'])
        self.assertEqual(large.headers['x-frame-options'], 'DENY')
        self.assertEqual(sorted(uploads.iterdir()), before, 'A refused upload left files behind.')
        self.assertEqual(len(calls), 1, 'A refused upload was queued.')
        unsized = client.post('/api/jobs/upload', content=iter([b'v' * 100]),
                              headers={'Content-Type': 'multipart/form-data; boundary=x'})
        self.assertEqual(unsized.status_code, 411, unsized.text)

    def test_an_upload_the_disk_has_no_room_for_is_refused(self):
        client = self.client()
        room = type('Usage', (), {'free': int(main.UPLOAD_DISK_RESERVE_GB * 1024 ** 3) + 100})()
        with patch.object(main.shutil, 'disk_usage', return_value=room):
            response = client.post('/api/jobs/upload', files={'file': ('source.mp4', b'v' * 5000, 'video/mp4')})
        self.assertEqual(response.status_code, 507, response.text)
        self.assertIn('not enough room on the disk', response.json()['detail'])

    def test_on_the_owners_pc_only_the_disk_limits_an_upload(self):
        self.assertIsNone(self.client().get('/api/status').json()['upload']['limit_bytes'])

    def test_a_shared_link_limits_the_size_of_an_upload(self):
        origin = 'https://test-8000.inc1.devtunnels.ms'
        shared = self.client(public_origin=origin).get('/api/status', headers={'Host': origin[8:]}).json()
        self.assertEqual(shared['upload']['limit_bytes'], main.SHARED_UPLOAD_LIMIT_GB * 1024 ** 3)

    def test_the_words_for_a_refused_upload(self):
        gb = 1024 ** 3
        self.assertIsNone(main.upload_problem('5000', None, 100 * gb, 5 * gb))
        self.assertIsNone(main.upload_problem(str(4 * gb), 4 * gb, 100 * gb, 5 * gb))       # exactly the limit may come
        self.assertEqual(main.upload_problem(str(6 * gb), 4 * gb, 100 * gb, 5 * gb),
                         ('This file is 6.0 GB. A video file can be at most 4.0 GB here.', 413))
        self.assertEqual(main.upload_problem(str(3 * gb), None, 7 * gb, 5 * gb),
                         ('There is not enough room on the disk for this file: it is 3.0 GB, and 2.0 GB can be used.', 507))
        self.assertEqual(main.upload_problem(str(3 * gb), None, 2 * gb, 5 * gb)[1], 507)    # a disk already under its reserve
        for declared in (None, '', 'many', '-5', '1e9'):
            self.assertEqual(main.upload_problem(declared, None, 100 * gb, 5 * gb), ('The upload does not say how large it is.', 411))
        self.assertEqual(main.size_words(300 * 1024 ** 2), '300 MB')
        self.assertEqual(main.size_words(10), '1 MB')

    def test_local_origin_and_host(self):
        client = self.client()
        response = client.post('/api/jobs', json=BODY, headers={'Origin': 'https://example.com'})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(client.get('/', headers={'Host': 'attacker.example'}).status_code, 400)
        response = client.post('/api/jobs', json=BODY, headers={'Origin': 'http://127.0.0.1'})
        self.assertEqual(response.status_code, 202)

    def test_second_server_cannot_start_another_worker(self):
        self.client()
        with self.assertRaisesRegex(RuntimeError, 'workers 1'):
            self.client()

    def test_public_tunnel_exact_origin_and_rewritten_host(self):
        origin = 'https://test-8000.inc1.devtunnels.ms'
        client = self.client(public_origin=origin)
        self.assertEqual(client.get('/', headers={'Host': origin[8:]}).status_code, 200)
        response = client.post('/api/jobs', json=BODY, headers={'Origin': origin})
        self.assertEqual(response.status_code, 202)
        self.wait_done(client, response.json()['id'])
        self.assertEqual(client.post('/api/jobs', json=BODY,
            headers={'Origin': 'https://other-8000.inc1.devtunnels.ms'}).status_code, 403)
        self.assertEqual(client.post('/api/jobs', json=BODY,
            headers={'Origin': origin, 'Sec-Fetch-Site': 'cross-site'}).status_code, 403)
        self.assertEqual(client.get('/', headers={'Host': 'other-8000.inc1.devtunnels.ms'}).status_code, 400)
        self.assertNotIn('access-control-allow-origin', response.headers)

    def test_public_share_hides_owner_files_and_preserves_media_ranges(self):
        old_id = 'a' * 32
        old = self.outputs / '.web_jobs' / old_id
        old.mkdir(parents=True)
        (old / 'clip1.mp4').write_bytes(b'private old video')
        client = self.client(public_origin='https://test-8000.inc1.devtunnels.ms')
        self.assertEqual(client.get(f'/outputs/{old_id}/clip1.mp4').status_code, 404)
        job = self.wait_done(client, self.submit(client))
        clip = job['clips'][0]
        response = client.get(clip['url'], headers={'Range': 'bytes=2-5'})
        self.assertEqual((response.status_code, response.content), (206, b'2345'))
        self.assertIn('attachment', client.get(clip['download_url']).headers['content-disposition'])
        for path in ('/.env', '/main.py', '/.git/config', '/outputs/seo/workspace.sqlite3',
                     '/outputs/.public_share/seo/workspace.sqlite3', '/seo-assets/../main.py'):
            self.assertEqual(client.get(path).status_code, 404, path)
        self.assertTrue((self.outputs / '.public_share/seo/workspace.sqlite3').is_file())
        self.assertFalse((self.outputs / 'seo/workspace.sqlite3').exists())
        session = client.post('/api/seo/session')
        self.assertEqual(session.status_code, 200)
        self.assertIn('Secure', session.headers['set-cookie'])
        self.assertEqual(client.app.state.seo.provider.output_root, self.outputs)

    def test_public_job_does_not_return_exception_or_local_paths(self):
        def runner(*args):
            raise RuntimeError('SECRET_EXAMPLE C:/private/file.txt')
        client = self.client(runner, public_origin='https://test-8000.inc1.devtunnels.ms')
        job = self.wait_done(client, self.submit(client))
        self.assertEqual(job['status'], 'error')
        self.assertNotIn('SECRET_EXAMPLE', str(job))
        self.assertNotIn('C:/private', str(job))
        self.assertIsNone(job['resume_command'])

    def test_public_job_timings_do_not_expose_paths(self):
        def runner(*args):
            return {**self.result(), 'stages': {'render': {'status': 'completed', 'seconds': 1,
                    'output': 'C:/private/file.mp4'}}, 'warnings': ['secret debug context']}
        client = self.client(runner, public_origin='https://test-8000.inc1.devtunnels.ms')
        job = self.wait_done(client, self.submit(client))
        self.assertEqual(job['timings'], {'render': {'status': 'completed', 'seconds': 1}})
        self.assertNotIn('secret debug context', str(job))

    def test_public_origin_configuration_rejects_wildcards_and_paths(self):
        for origin in ('https://*.devtunnels.ms', 'http://test.devtunnels.ms',
                       'https://example.com', 'https://test.devtunnels.ms/path',
                       'https://user@test.devtunnels.ms', 'https://test.devtunnels.ms:444'):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                create_app(output_root=self.outputs, public_origin=origin)


class TopicWebTests(unittest.TestCase):
    """The idea list and the retention log over the API: owner only, and never a credit spent for a visitor."""
    NICHE = 'space facts'

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.outputs = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.engine = IdeaEngine({'pillars': ['Planets'], 'ideas': distinct(4, 'web')})
        self.engines = []  # Each time the app asked for a Claude engine.

        def engine_factory():
            self.engines.append(self.engine)
            return self.engine

        self.service = AutopilotService(self.outputs, engine_factory=engine_factory, youtube_factory=lambda: None,
                                        pexels_factory=lambda: None, long_pexels_factory=lambda: object(),
                                        voice_factory=lambda voice_id, speed=None: None, sound_pack=lambda: {})
        self.addCleanup(self.service.close)
        # Nothing here may use the network: the public sites are "down" and anything else fails loudly.
        self.fetch = self.stack.enter_context(patch.object(topicbank, 'http_fetch', side_effect=OSError('offline')))
        self.stack.enter_context(patch('urllib.request.urlopen', side_effect=AssertionError('a test tried to use the network')))

    def client(self, **options):
        app = create_app(runner=lambda *args: {}, output_root=self.outputs, autopilot=self.service, **options)
        return self.stack.enter_context(TestClient(app, base_url='http://127.0.0.1'))

    def ideas(self, client):
        response = client.get('/api/topics', params={'niche': self.NICHE})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_the_idea_list_and_the_retention_log_are_owner_only_on_a_shared_link(self):
        origin = 'https://test-8000.inc1.devtunnels.ms'
        bank = self.service.topics
        idea_id = bank.add(self.NICHE, distinct(2, 'held'))[0]['id']
        client = self.client(public_origin=origin)
        with patch.object(main, 'claude_allowed', return_value=True):  # Even with Claude switched on for the owner.
            response = client.get('/api/topics', params={'niche': self.NICHE})
            self.assertEqual(response.status_code, 403)
            self.assertNotIn('held0alpha', response.text)
            for path, body in (('/api/topics/refresh', {'niche': self.NICHE}),
                               (f'/api/topics/space-facts/{idea_id}', {'status': 'skipped'}),
                               (f'/api/autopilot/{"a" * 32}/retention', {'intro': 60, 'at60': 50, 'at120': 40}),
                               ('/api/autopilot', {'niche': self.NICHE, 'kind': 'long', 'topic_id': idea_id})):
                with self.subTest(path=path):
                    response = client.post(path, json=body, headers={'Origin': origin})
                    self.assertEqual(response.status_code, 403)
                    self.assertIn('not through a shared link', response.json()['detail'])
        # Claude was never reached, nothing was fetched and the owner's list is untouched.
        self.assertEqual((self.engines, self.engine.labels), ([], []))
        self.fetch.assert_not_called()
        self.assertEqual([idea['status'] for idea in bank.payload(self.NICHE)['ideas']], ['new', 'new'])
        self.assertEqual(self.service.recent(), [])
        # The list belongs to the owner: it is never kept in the visitors' workspace.
        self.assertTrue((self.outputs / 'autopilot' / 'topics' / 'space-facts.json').is_file())
        self.assertFalse(list((self.outputs / '.public_share').rglob('space-facts.json')))

    def test_finding_ideas_needs_claude_and_is_refused_twice_in_ten_minutes(self):
        client = self.client()
        with patch.object(main, 'claude_allowed', return_value=False):
            response = client.post('/api/topics/refresh', json={'niche': self.NICHE})
        self.assertEqual((response.status_code, response.json()['detail']),
                         (503, 'Finding ideas uses Claude, which is off here'))
        self.assertEqual((self.engines, self.engine.labels), ([], []))  # The engine was not even made.
        self.fetch.assert_not_called()
        with patch.object(main, 'claude_allowed', return_value=True):
            for body in ({'niche': 'x'}, {}, {'niche': self.NICHE, 'extra': 1}):
                with self.subTest(body=body):
                    self.assertEqual(client.post('/api/topics/refresh', json=body).status_code, 422)
            self.assertEqual(self.engine.labels, [])
            first = client.post('/api/topics/refresh', json={'niche': self.NICHE})
            self.assertEqual(first.status_code, 200, first.text)
            data = first.json()
            self.assertEqual((data['added'], len(data['topics']['ideas']), data['topics']['slug']), (4, 4, 'space-facts'))
            self.assertIn('No YouTube key', data['notes'][0])
            self.assertIn('Q&A site could not be reached', data['notes'][1])
            second = client.post('/api/topics/refresh', json={'niche': '  Space   Facts '})  # The same niche.
            self.assertEqual(second.status_code, 429)
            self.assertIn('Try again in 10 minutes', second.json()['detail'])
        self.assertEqual(self.engine.labels, ['Topic ideas'])  # One paid request, not two.
        # The one public site asked got a generic name for this app and nothing about the user.
        (url, headers), = [call.args for call in self.fetch.call_args_list]
        self.assertIn('api.stackexchange.com', url)
        self.assertIn('site=astronomy', url)
        self.assertEqual(headers, {'User-Agent': topicbank.USER_AGENT, 'Accept': 'application/json'})
        # The list is saved beside the autopilot runs, one file per niche.
        folder = self.outputs / 'autopilot' / 'topics'
        self.assertEqual([path.name for path in folder.iterdir()], ['space-facts.json'])
        self.assertIs(client.app.state.topics, self.service.topics)
        self.assertEqual(self.service.topics.folder, folder)
        # The page gets words only: no score and no view or subscriber numbers.
        listed = self.ideas(client)
        self.assertEqual((len(listed['ideas']), listed['new'], listed['weeks_left'], listed['made_count']), (4, 4, 2, 0))
        self.assertEqual({idea['label'] for idea in listed['ideas']} - {'Strong', 'Good', 'Try'}, set())
        self.assertEqual({idea['demand'] for idea in listed['ideas']}, {"Claude's estimate"})
        for hidden in ('score', 'evidence', 'fit', 'hookability', 'demand_guess', 'views', 'subscribers'):
            self.assertNotIn(f'"{hidden}"', client.get('/api/topics', params={'niche': self.NICHE}).text)
        self.assertEqual(client.get('/api/topics', params={'niche': 'x'}).status_code, 422)
        self.assertEqual(client.get('/api/topics').status_code, 422)
        self.assertEqual(client.get('/api/topics', params={'niche': 'never looked at'}).json()['ideas'], [])
        self.assertEqual([path.name for path in folder.iterdir()], ['space-facts.json'])  # Looking saves nothing.

    def test_a_claude_problem_while_finding_ideas_is_shown_and_may_be_tried_again(self):
        from claude_ai import AIError
        self.engine.error = AIError('Topic ideas: Claude rate limit reached after retries.')
        client = self.client()
        with patch.object(main, 'claude_allowed', return_value=True):
            response = client.post('/api/topics/refresh', json={'niche': self.NICHE})
            self.assertEqual((response.status_code, response.json()['detail']),
                             (502, 'Topic ideas: Claude rate limit reached after retries.'))
            self.engine.error = None
            self.assertEqual(client.post('/api/topics/refresh', json={'niche': self.NICHE}).status_code, 200)

    def test_an_idea_can_be_skipped_brought_back_and_chosen_for_a_long_video(self):
        bank = self.service.topics
        bank.add(self.NICHE, distinct(3, 'pick'))
        client = self.client()
        listed = self.ideas(client)
        first, second = listed['ideas'][0]['id'], listed['ideas'][1]['id']
        skipped = client.post(f'/api/topics/space-facts/{first}', json={'status': 'skipped'})
        self.assertEqual(skipped.status_code, 200, skipped.text)
        self.assertEqual(([idea['id'] for idea in skipped.json()['ideas']].count(first), skipped.json()['skipped']), (0, 1))
        back = client.post(f'/api/topics/space-facts/{first}', json={'status': 'new'})
        self.assertEqual((len(back.json()['ideas']), back.json()['skipped']), (3, 0))
        for path, body, status in ((f'/api/topics/space-facts/{first}', {'status': 'made'}, 422),
                                   (f'/api/topics/space-facts/{first}', {}, 422),
                                   (f'/api/topics/space-facts/{"f" * 12}', {'status': 'skipped'}, 404),
                                   (f'/api/topics/other-niche/{first}', {'status': 'skipped'}, 404),
                                   (f'/api/topics/Space%20Facts/{first}', {'status': 'skipped'}, 404),
                                   ('/api/topics/space-facts/not-an-id', {'status': 'skipped'}, 404)):
            with self.subTest(path=path, body=body):
                self.assertEqual(client.post(path, json=body).status_code, status)
        self.assertFalse((self.outputs / 'autopilot' / 'topics' / 'other-niche.json').exists())
        with patch.object(self.service, 'start_worker'):  # The run waits: this test is about choosing, not making.
            for bad in ('nope', second.upper() + 'G', second[:6], second + '0', 12):
                with self.subTest(topic_id=bad):
                    response = client.post('/api/autopilot', json={'niche': self.NICHE, 'kind': 'long', 'topic_id': bad})
                    self.assertEqual(response.status_code, 422)
            self.assertEqual(self.service.runs, {})
            started = client.post('/api/autopilot', json={'niche': self.NICHE, 'kind': 'long', 'topic_id': second})
            self.assertEqual(started.status_code, 202, started.text)
            run = started.json()
            # The chosen idea reached the run and is held for it.
            self.assertEqual((run['idea']['id'], run['idea']['status'], run['idea']['run_id']), (second, 'reserved', run['id']))
            listed = self.ideas(client)
            self.assertEqual([idea['id'] for idea in listed['reserved']], [second])
            self.assertNotIn(second, [idea['id'] for idea in listed['ideas']])
            again = client.post('/api/autopilot', json={'niche': self.NICHE, 'kind': 'long', 'topic_id': second})
            self.assertEqual(again.status_code, 409)
            self.assertIn('no longer in the list', again.json()['detail'])
            held = client.post(f'/api/topics/space-facts/{second}', json={'status': 'skipped'})
            self.assertEqual(held.status_code, 409)
            shorts = client.post('/api/autopilot', json={'niche': self.NICHE, 'topic_id': first})
            self.assertEqual(shorts.status_code, 422)
            self.assertIn('long videos', shorts.json()['detail'])
            self.assertEqual(len(self.service.runs), 1)

    def test_retention_numbers_are_saved_with_the_hook_and_averaged(self):
        run_id = 'e' * 32
        video = {'index': 1, 'kind': 'long', 'status': 'ready', 'posted': True, 'hook_type': 'misconception',
                 'finished_at': '2026-12-18T10:00:00+00:00'}
        self.service.runs[run_id] = {'id': run_id, 'kind': 'long', 'niche': self.NICHE, 'status': 'ready',
                                     'created_at': '2026-12-18T09:00:00+00:00', 'shorts': [video]}
        client = self.client()
        self.assertEqual(client.get('/api/autopilot').json()['retention'],
                         {'videos': 0, 'intro': None, 'at60': None, 'at120': None})
        saved = client.post(f'/api/autopilot/{run_id}/retention', json={'intro': 64, 'at60': 51.5, 'at120': 40})
        self.assertEqual(saved.status_code, 200, saved.text)
        kept = saved.json()['run']['shorts'][0]['retention']
        self.assertEqual({key: kept[key] for key in ('intro', 'at60', 'at120', 'hook_type')},
                         {'intro': 64.0, 'at60': 51.5, 'at120': 40.0, 'hook_type': 'misconception'})
        self.assertEqual(saved.json()['retention'], {'videos': 1, 'intro': 64.0, 'at60': 51.5, 'at120': 40.0})
        self.assertEqual(client.get('/api/autopilot').json()['retention']['intro'], 64.0)
        on_disk = json.loads((self.outputs / 'autopilot' / run_id / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(on_disk['shorts'][0]['retention']['intro'], 64.0)
        # Only the 0:30 number is needed; the others may come later.
        only = client.post(f'/api/autopilot/{run_id}/retention', json={'intro': 70})
        self.assertEqual(only.json()['retention'], {'videos': 1, 'intro': 70.0, 'at60': None, 'at120': None})
        for body in ({}, {'intro': 101}, {'intro': -1}, {'intro': 60, 'at60': 'many'}, {'intro': 60, 'at300': 5},
                     {'at60': 50}):
            with self.subTest(body=body):
                self.assertEqual(client.post(f'/api/autopilot/{run_id}/retention', json=body).status_code, 422)
        self.assertEqual(client.post(f'/api/autopilot/{"d" * 32}/retention', json={'intro': 60}).status_code, 404)
        self.assertEqual(self.service.hook_stats(), {'misconception': {'n': 1, 'intro': 70.0}})

    def test_the_page_has_the_idea_list_and_keeps_the_long_video_controls(self):
        page = self.client().get('/').text
        for expected in ('Ideas for your niche', 'Make this video', 'Find more ideas (about $0.10)',
                         'No ideas yet. Type a topic above, or press Find more ideas.',
                         'Steady beats bursts: 1-2 long videos a week.', 'Sensitive topic',
                         'Already made (', 'Opens with: ', 'Opening plan', 'Opening checks', 'Promises to check before posting',
                         'Still watching at 0:30 (Studio: Intro) %', '10-20 minute video', 'id="auto-minutes"',
                         'Burn subtitles', 'id="auto-presenter"', 'name="topic_id"'):
            self.assertIn(expected, page)
        # What the list says is put on the page as text, never as markup.
        script = page.split('<script>')[1]
        self.assertNotIn('innerHTML', script)
        self.assertNotIn('insertAdjacentHTML', script)


if __name__ == '__main__':
    unittest.main()
