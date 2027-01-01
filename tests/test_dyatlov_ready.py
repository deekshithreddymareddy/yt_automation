"""Before the Dyatlov Pass run: a typed and chosen fear idea gets its Wikipedia case file, and the owner can add
such an idea from the app (POST /api/topics/add) and have it checked at once.

No Claude request, no network (Wikipedia is faked or the bank is a stand-in), no GPU, no video run.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from autopilot import AutopilotError, AutopilotService
from main import create_app
from topicbank import TopicError


class Bank:
    """Stands in for TopicBank: the held idea is checked on Wikipedia (check_held) and its case file read."""

    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.checked, self.read = answer, error, [], []

    def check_held(self, niche, run_id):
        self.checked.append((niche, run_id))
        if self.error:
            raise self.error
        return self.answer

    def case_file(self, title):
        self.read.append(title)
        return f'The {title} article.'

    def release_orphans(self, active=()):
        return 0


class StoryBank:
    """Hands out its ideas in order. articles: what the check finds for each (a title, '' for none, None when Wikipedia is down,
    an error when the safety gate refuses it)."""

    def __init__(self, *ideas, unreadable=()):
        self.ideas, self.unreadable = [{'id': f'i{n}', 'topic': topic, 'found': found} for n, (topic, found) in enumerate(ideas)], unreadable
        self.held, self.skipped = None, []

    def next_and_reserve(self, niche, run_id):
        self.held = next((idea for idea in self.ideas if idea['id'] not in self.skipped), None)
        return {'id': self.held['id'], 'topic': self.held['topic']} if self.held else None

    def check_held(self, niche, run_id, fetch=None, *, story=False):
        assert story
        found = self.held['found']
        if isinstance(found, Exception):
            raise found
        return {'topic': self.held['topic'], 'wiki_title': found or '', 'thin': found == '', 'checked': found is not None}

    def case_file(self, title):
        return '' if title in self.unreadable else f'The {title} article.'

    def release(self, niche, run_id):
        self.held = None

    def set_status(self, niche, idea_id, status):
        self.skipped.append(idea_id)

    def release_orphans(self, active=()):
        return 0


class StorySourceTests(unittest.TestCase):
    """1 January 2027: with no topic typed, the app picked an idea without an article and two videos stopped on it."""

    def source(self, bank, chosen=None):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        service = AutopilotService(folder, engine_factory=lambda: object(), youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, topics=bank)
        self.addCleanup(service.close)
        self.run_ = {'id': 'r1', 'niche': 'creepy legends', 'kind': 'long', 'notes': [], 'idea': chosen, 'status': 'script'}
        self.enterContext(patch.object(service, '_save', lambda run: None))
        return service._story_source(self.run_)

    def test_an_idea_without_a_source_is_put_aside_and_the_next_one_is_told(self):
        refused = TopicError('That idea did not pass the safety check (a living person). Choose another one.', 409)
        bank = StoryBank(('A doll nobody heard of', ''), ('A recent case', refused), ('The ship with nobody aboard', 'Mary Celeste'))
        idea, wiki, case_file = self.source(bank)
        self.assertEqual((idea['topic'], wiki, case_file), ('The ship with nobody aboard', 'Mary Celeste', 'The Mary Celeste article.'))
        self.assertEqual(bank.skipped, ['i0', 'i1'])
        self.assertEqual(self.run_['notes'], ['Put aside an idea with no source to tell it from: A doll nobody heard of',
                                              'Put aside an idea with no source to tell it from: A recent case'])

    def test_the_network_is_not_the_ideas_fault(self):
        for bank in (StoryBank(('The ship with nobody aboard', None)),
                     StoryBank(('The ship with nobody aboard', 'Mary Celeste'), unreadable=('Mary Celeste',))):
            with self.subTest(found=bank.ideas[0]['found']), self.assertRaisesRegex(AutopilotError, 'Try again in a few minutes') as raised:
                self.source(bank)
            self.assertEqual((raised.exception.status, bank.skipped), (503, []))   # It stays in the list for the next try.

    def test_an_idea_the_creator_chose_is_never_swapped(self):
        bank = StoryBank(('A doll nobody heard of', ''), ('The ship with nobody aboard', 'Mary Celeste'))
        bank.held = bank.ideas[0]
        with self.assertRaisesRegex(AutopilotError, 'No Wikipedia article was found for "A doll nobody heard of"') as raised:
            self.source(bank, chosen={'id': 'i0', 'topic': 'A doll nobody heard of'})
        self.assertEqual((raised.exception.status, bank.skipped), (409, []))

    def test_it_gives_up_after_a_few_and_when_the_list_is_empty(self):
        for ideas, tried in ((6, 4), (2, 2)):
            bank = StoryBank(*((f'Nothing known {n}', '') for n in range(ideas)))
            with self.subTest(ideas=ideas), self.assertRaisesRegex(AutopilotError, 'There is no story to tell'):
                self.source(bank)
            self.assertEqual(len(bank.skipped), tried)


class CaseFileTests(unittest.TestCase):
    def service(self, bank):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        service = AutopilotService(folder, engine_factory=lambda: object(), youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, topics=bank)
        self.addCleanup(service.close)
        return service

    def run_of(self, idea):
        return {'id': 'r1', 'niche': 'mountain stories', 'notes': [], 'idea': dict(idea), 'status': 'script'}

    def test_a_chosen_fear_idea_without_an_article_is_checked_then_read(self):
        bank = Bank({'id': 'd', 'topic': 'Dyatlov Pass (1959)', 'genre': 'fear', 'wiki_title': 'Dyatlov Pass incident',
                     'thin': False})
        service = self.service(bank)
        idea = {'id': 'd', 'topic': 'Dyatlov Pass (1959)', 'genre': 'fear', 'wiki_title': ''}
        run = self.run_of(idea)
        with patch.object(service, '_save', lambda run: None):
            wiki, case_file = service._case_file(run, idea, True)
        self.assertEqual(bank.checked, [('mountain stories', 'r1')])
        self.assertEqual((wiki, case_file), ('Dyatlov Pass incident', 'The Dyatlov Pass incident article.'))
        self.assertEqual(run['idea']['wiki_title'], 'Dyatlov Pass incident')
        self.assertEqual(run['notes'], [])

    def test_an_idea_that_already_has_its_article_is_not_checked_again(self):
        bank = Bank()
        service = self.service(bank)
        idea = {'id': 'm', 'topic': 'The Mary Celeste', 'genre': 'fear', 'wiki_title': 'Mary Celeste'}
        with patch.object(service, '_save', lambda run: None):
            wiki, _ = service._case_file(self.run_of(idea), idea, True)
        self.assertEqual((bank.checked, wiki), ([], 'Mary Celeste'))

    def test_an_idea_the_safety_gate_refuses_stops_the_run_before_claude_is_paid(self):
        service = self.service(Bank(error=TopicError('That idea did not pass the safety check (recent case).', 409)))
        idea = {'id': 'x', 'topic': 'A recent murder', 'genre': 'fear', 'wiki_title': ''}
        with patch.object(service, '_save', lambda run: None), self.assertRaises(AutopilotError):
            service._case_file(self.run_of(idea), idea, True)

    def test_wikipedia_down_is_a_note_not_a_failure(self):
        service = self.service(Bank(error=OSError('offline')))
        idea = {'id': 'd', 'topic': 'Dyatlov Pass (1959)', 'genre': 'fear', 'wiki_title': ''}
        run = self.run_of(idea)
        with patch.object(service, '_save', lambda run: None), self.assertLogs('autopilot', 'WARNING'):
            wiki, case_file = service._case_file(run, idea, True)
        self.assertEqual((wiki, case_file), ('', ''))
        self.assertTrue(run['notes'])  # NO_CASE_FILE


class TypedTopicBank:
    def __init__(self, dropped=False):
        self.added, self.checked, self.dropped = [], [], dropped

    def add(self, niche, ideas, source='plan', genre=None):
        self.added.append((niche, ideas, source, genre))
        return [{'id': 'abc123abc123', 'topic': ideas[0]['topic']}]

    def check(self, niche, fetch=None):
        self.checked.append(niche)
        return {'checked': 0 if self.dropped else 1, 'dropped': int(self.dropped), 'waiting': 0, 'notes': [],
                'wikipedia_calls': 3}

    def payload(self, niche):
        ideas = [] if self.dropped else [{'id': 'abc123abc123', 'topic': 'Dyatlov Pass (1959)', 'genre': 'fear',
                                          'wiki_title': 'Dyatlov Pass incident'}]
        return {'niche': niche, 'ideas': ideas, 'reserved': []}

    def release_orphans(self, active=()):
        return 0


class Queued(AutopilotService):
    def start_worker(self) -> None:
        pass


class EndpointTests(unittest.TestCase):
    def client(self, bank):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        service = Queued(root, engine_factory=lambda: object(), youtube_factory=lambda: None,
                         pexels_factory=lambda: None, topics=bank)
        app = create_app(runner=lambda *args: {}, output_root=root, autopilot=service)
        return stack.enter_context(TestClient(app, base_url='http://127.0.0.1'))

    def test_the_owner_adds_a_case_and_it_is_checked_at_once(self):
        bank = TypedTopicBank()
        response = self.client(bank).post('/api/topics/add', json={
            'niche': 'unexplained deaths', 'topic': 'Dyatlov Pass (1959)', 'wikipedia': 'Dyatlov Pass incident'})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body['genre'], 'fear')
        self.assertEqual(body['idea']['wiki_title'], 'Dyatlov Pass incident')
        niche, ideas, _, genre = bank.added[0]
        self.assertEqual((niche, ideas[0]['wikipedia'], genre), ('unexplained deaths', 'Dyatlov Pass incident', 'fear'))
        self.assertEqual(bank.checked, ['unexplained deaths'])

    def test_an_idea_the_gate_refused_is_not_offered(self):
        response = self.client(TypedTopicBank(dropped=True)).post('/api/topics/add', json={
            'niche': 'ghost stories', 'topic': 'A recent case'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()['idea'])
        self.assertTrue(response.json()['notes'])

    def test_bad_bodies_are_refused(self):
        client = self.client(TypedTopicBank())
        for body in ({'niche': 'x', 'topic': 'Dyatlov Pass'}, {'niche': 'ghost stories'},
                     {'niche': 'ghost stories', 'topic': 'Dyatlov', 'genre': 'horror'}):
            self.assertEqual(client.post('/api/topics/add', json=body).status_code, 422, body)


if __name__ == '__main__':
    unittest.main()
