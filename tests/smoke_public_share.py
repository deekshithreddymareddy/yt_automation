"""Live tunnel smoke test using only synthetic inputs and a disposable SEO project."""
import argparse
import json
from pathlib import Path
import time

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--job')
    args = parser.parse_args()
    origin = args.url.rstrip('/')
    with httpx.Client(base_url=origin, timeout=30, limits=httpx.Limits(max_keepalive_connections=0), headers={
        'X-Tunnel-Skip-AntiPhishing-Page': 'true', 'Origin': origin,
        'Sec-Fetch-Site': 'same-origin',
    }) as client:
        def check(path, expected=200, **kwargs):
            method = kwargs.pop('method', 'GET')
            try:
                response = client.request(method, path, **kwargs)
            except httpx.TransportError:
                # Retry only read requests and non-retained deterministic generation.
                safe_retry = method in ('GET', 'HEAD') or (path.endswith(('/research', '/generate'))
                             and kwargs.get('json', {}).get('retain_history') is False)
                if not safe_retry:
                    raise
                print(f'RETRY transient tunnel connection: {path}', flush=True)
                response = client.request(method, path, **kwargs)
            assert response.status_code == expected, (method, path, response.status_code, response.text[:200])
            print(f'PASS {method} {path}: {expected}', flush=True)
            return response

        if not args.job:
            for path in ('/', '/seo', '/seo-assets/seo.js', '/seo-assets/seo.css'):
                check(path)
            for path in ('/.env', '/main.py', '/.git/config', '/docs', '/openapi.json',
                         '/outputs/seo/workspace.sqlite3', '/outputs/.public_share/seo/workspace.sqlite3'):
                check(path, 404)
            check('/api/jobs', 422, method='POST', json={'url': 'invalid'})
            check('/api/jobs', 403, method='POST', json={'url': 'invalid'}, headers={'Origin': 'https://example.com'})
            session = check('/api/seo/session', method='POST')
            assert 'Secure' in session.headers['set-cookie'] and 'HttpOnly' in session.headers['set-cookie']
            client.headers['X-SEO-CSRF'] = session.json()['csrf_token']
            check('/api/seo/status')
            brief = {'topic': 'Growing basil at home', 'primary_keyword': 'growing basil',
                     'script': 'Plant basil in a pot with drainage. Give it sunlight and water when the soil feels dry.',
                     'retain_history': False}
            for path in ('/keywords/research', '/titles/generate', '/tags/generate', '/metadata/generate'):
                check('/api/seo' + path, method='POST', json=brief)
            metadata = {'topic': brief['topic'], 'title': 'Growing basil at home',
                        'description': brief['script'], 'tags': ['basil', 'gardening']}
            check('/api/seo/score', method='POST', json=metadata)
            check('/api/seo/optimize', method='POST', json=metadata)
            project = {'name': 'Temporary tunnel connectivity check', 'brief': brief, 'metadata': metadata}
            saved = check('/api/seo/projects', 201, method='POST', json=project).json()
            identifier = saved['id']
            try:
                check('/api/seo/projects/' + identifier)
                check('/api/seo/projects/' + identifier, method='PUT', json=project)
                export = check('/api/seo/projects/' + identifier + '/export')
                assert 'attachment' in export.headers['content-disposition']
            finally:
                check('/api/seo/projects/' + identifier, method='DELETE')
            check('/api/seo/history')
            if args.video:
                with args.video.open('rb') as video:
                    uploaded = check('/api/jobs/upload', 202, method='POST',
                        files={'file': (args.video.name, video, 'video/mp4')}, data={'top': '1', 'language': 'en'})
                args.job = uploaded.json()['id']
                print('JOB_ID=' + args.job, flush=True)
                Path('outputs/public-share-test-job.txt').write_text(args.job)
        if args.job:
            deadline = time.monotonic() + 45
            previous = None
            while time.monotonic() < deadline:
                job = check('/api/jobs/' + args.job).json()
                if job['status'] != previous:
                    print('JOB ' + job['status'] + ': ' + job['message'], flush=True)
                    previous = job['status']
                if job['status'] == 'error':
                    raise RuntimeError(job['message'])
                if job['status'] == 'done':
                    assert job['clips'], 'No output clips'
                    for clip in job['clips']:
                        partial = check(clip['url'], 206, headers={'Range': 'bytes=0-1023'})
                        assert len(partial.content) == 1024
                        check(clip['url'], method='HEAD')
                        download = check(clip['download_url'])
                        assert 'attachment' in download.headers['content-disposition']
                        check(clip['title_download_url'])
                    Path('outputs/public-share-test-result.json').write_text(json.dumps(job, indent=2))
                    print('PASS complete public upload, pipeline, playback ranges, and downloads', flush=True)
                    return
                time.sleep(3)
            print('STILL_RUNNING=' + args.job, flush=True)


if __name__ == '__main__':
    main()
