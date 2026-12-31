"""The website side of a story plan that waits: the plan reaches the page, his answer goes back, and only the owner may give it."""
from contextlib import ExitStack
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from main import create_app
from test_story_fixture import PLAN
from test_story_run import StoryRunCase

PAGE = Path(__file__).resolve().parents[1] / 'static' / 'index.html'


class PlanPageTests(StoryRunCase):
    def no_youtube(self):
        return None  # The page asks only whether there is a key.

    def client(self, **options):
        stack = ExitStack()
        self.addCleanup(stack.close)
        app = create_app(runner=lambda *args: {}, output_root=self.folder, autopilot=self.app, **options)
        return stack.enter_context(TestClient(app, base_url='http://127.0.0.1'))

    def test_the_plan_is_shown_changed_and_approved_over_the_website(self):
        run = self.begin()
        client, url = self.client(), f'/api/autopilot/{run["id"]}'
        shown = client.get(url).json()
        self.assertEqual((shown['status'], shown['approval']['plan']['opening']), ('waiting', PLAN['opening']))
        self.assertIn('waiting', [row['status'] for row in client.get('/api/autopilot').json()['runs']])
        for body in ({}, {'action': 'yes'}, {'action': 'approve', 'extra': 1}, {'action': 'change', 'changes': 'x' * 2001}):
            self.assertEqual(client.post(f'{url}/plan', json=body).status_code, 422, body)
        self.assertEqual(client.post(f'{url}/plan', json={'action': 'change', 'changes': ' '}).status_code, 422)
        self.assertEqual(self.asked().count('Story plan'), 1)  # Nothing refused was paid for.
        self.assertEqual(client.post(f'{url}/plan', json={'action': 'change', 'changes': 'Start one day earlier.'}).json()['status'], 'queued')
        self.until(run['id'], 'waiting')
        self.assertEqual(self.asked().count('Story plan'), 2)
        self.assertEqual(client.post(f'{url}/plan', json={'action': 'approve'}).status_code, 200)
        self.until(run['id'], 'ready')
        self.assertEqual(client.post(f'{url}/plan', json={'action': 'approve'}).status_code, 409)
        self.assertEqual(client.post(f'/api/autopilot/{"a" * 32}/plan', json={'action': 'approve'}).status_code, 404)

    def test_a_shared_link_may_not_answer(self):
        run, origin = self.begin(), 'https://test-8000.inc1.devtunnels.ms'
        response = self.client(public_origin=origin).post(f'/api/autopilot/{run["id"]}/plan', json={'action': 'approve'}, headers={'Origin': origin})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.app.snapshot(run['id'])['status'], 'waiting')

    def test_the_page_knows_every_answer(self):
        page = PAGE.read_text(encoding='utf-8')
        for action in ("'approve'", "'change'", "'drop'", "'go_on'", "waiting:'Waiting for your OK'"):
            self.assertIn(action, page)


if __name__ == '__main__':
    unittest.main()
