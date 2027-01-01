"""The genre switch: which niches get fear stories, and how the choice is saved with a run."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from autopilot import AutopilotService
import genre
import main
from main import create_app

ROOT = Path(__file__).resolve().parents[1]
FEAR = ('murder mysteries', 'ghost stories', 'unsolved disappearances', 'haunted places', 'true crime', 'creepy legends',
        'scary true stories', 'dark history mysteries', 'cryptids', 'murder mysteries and ghost stories',
        'true crime / unsolved murders', 'True-Crime cold cases', 'paranormal', 'urban legends', 'strange deaths mystery')
EXPLAINER = ('personal finance', 'ocean mysteries', 'legends of football', 'why bees are disappearing', 'history of money',
             'the mystery of sleep', 'health tips', 'space facts', 'mysterious ancient engineering', '')


class DetectionTests(unittest.TestCase):
    def test_fear_niches_are_found_and_explainer_niches_left_alone(self):
        for niche in FEAR:
            with self.subTest(niche=niche):
                self.assertEqual(genre.detect_genre(niche), 'fear')
        for niche in EXPLAINER:
            with self.subTest(niche=niche):
                self.assertEqual(genre.detect_genre(niche), 'explainer')
        self.assertEqual(genre.detect_genre(None), 'explainer')

    def test_a_famous_case_typed_as_the_niche_is_fear(self):
        # Review before the Dyatlov Pass run: these all came back explainer (no judge, no chills, upbeat music).
        for niche in ('Dyatlov Pass', 'Dyatlov Pass incident', 'The Dyatlov Pass mystery', 'dyatlov pass (1959)',
                      'The Mary Celeste', 'Flannan Isles lighthouse', 'Black Dahlia', 'mysterious deaths',
                      'unexplained deaths', 'hikers found dead', 'expedition mysteries', 'the Somerton Man',
                      'Elisa Lam and the Cecil Hotel'):
            with self.subTest(niche=niche):
                self.assertEqual(genre.detect_genre(niche), 'fear')
        for niche in ('Mount Everest expedition', 'zodiac signs explained', 'deaths of stars', 'history of money'):
            with self.subTest(niche=niche):
                self.assertEqual(genre.detect_genre(niche), 'explainer')

    def test_a_choice_beats_the_niche_and_auto_asks_the_niche(self):
        self.assertEqual(genre.resolve('explainer', 'ghost stories'), 'explainer')
        self.assertEqual(genre.resolve('fear', 'personal finance'), 'fear')
        for choice in ('auto', None, '', 'horror'):
            self.assertEqual(genre.resolve(choice, 'ghost stories'), 'fear')
            self.assertEqual(genre.resolve(choice, 'personal finance'), 'explainer')

    def test_anything_saved_without_a_genre_is_an_explainer(self):
        for saved in (None, {}, {'genre': None}, {'genre': 'horror'}, {'genre': 3}, 'not a dict', []):
            self.assertEqual(genre.of(saved), 'explainer')
        self.assertEqual(genre.of({'genre': 'fear'}), 'fear')
        self.assertEqual(genre.of({'genre': 'explainer'}), 'explainer')

    def test_every_fear_mood_has_a_mood_that_exists_today(self):
        from scriptwriter import MOODS
        self.assertEqual(set(genre.MOOD_FALLBACK), set(genre.FEAR_MOODS))
        self.assertTrue(set(genre.MOOD_FALLBACK.values()) <= set(MOODS))


class Queued(AutopilotService):
    """A service whose runs wait in the queue: nothing is written by Claude, voiced or edited."""

    def start_worker(self) -> None:
        pass


class IdeaBank:
    """Stands in for topicbank.TopicBank and records what it was asked."""

    def __init__(self):
        self.asked = []

    def refresh(self, niche, engine, youtube=None, fetch=None, genre='explainer'):
        self.asked.append((niche, genre))
        return {'added': 0, 'notes': []}

    def payload(self, niche):
        return {'niche': niche, 'ideas': []}

    def release_orphans(self, active=()):
        return 0


class OldIdeaBank(IdeaBank):
    """An idea bank from before genres: refresh takes no genre."""

    def refresh(self, niche, engine, youtube=None, fetch=None):
        self.asked.append((niche, None))
        return {'added': 0, 'notes': []}


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()

    def service_at(self, root, topics=None):
        return Queued(root, engine_factory=lambda: object(), youtube_factory=lambda: None, pexels_factory=lambda: None,
                      topics=topics)

    def client(self, topics=None, name='app'):
        root = self.root / name  # One server per folder: each holds that folder's lock.
        self.service = self.service_at(root, topics)
        app = create_app(runner=lambda *args: {}, output_root=root, autopilot=self.service)
        return self.stack.enter_context(TestClient(app, base_url='http://127.0.0.1'))

    def start(self, client, niche, **more):
        response = client.post('/api/autopilot', json={'niche': niche, 'count': 1, **more})
        self.assertEqual(response.status_code, 202, response.text)
        run = response.json()
        saved = json.loads((self.service.root / run['id'] / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['genre'], run['genre'])
        return run['genre']

    def test_the_niche_decides_unless_the_creator_chose(self):
        client = self.client()
        self.assertEqual(self.start(client, 'personal finance'), 'explainer')
        self.assertEqual(self.start(client, 'ghost stories'), 'fear')
        self.assertEqual(self.start(client, 'ghost stories', genre='auto'), 'fear')
        self.assertEqual(self.start(client, 'ghost stories', genre='explainer'), 'explainer')
        self.assertEqual(self.start(client, 'personal finance', genre='fear'), 'fear')
        for wrong in ('horror', '', None, 1):
            response = client.post('/api/autopilot', json={'niche': 'ghost stories', 'genre': wrong})
            self.assertEqual(response.status_code, 422, wrong)

    def test_a_fear_idea_makes_a_fear_video_when_the_style_is_auto(self):
        class Bank(IdeaBank):
            def reserve(self, niche, topic_id, run_id):
                return {'id': topic_id, 'topic': 'Dyatlov Pass (1959)', 'genre': 'fear',
                        'wiki_title': 'Dyatlov Pass incident'}

        service = self.service_at(self.root, Bank())
        self.addCleanup(service.close)
        with patch('autopilot.host_ready', lambda: True), patch.object(service, 'painter_factory', lambda: object()):
            auto = service.submit('mountain stories', kind='long', look='presenter', topic_id='dyatlov')
            chosen = service.submit('mountain stories', kind='long', look='presenter', topic_id='dyatlov',
                                    genre='explainer')
        self.assertEqual(auto['genre'], 'fear')
        self.assertEqual(chosen['genre'], 'explainer')  # the creator's own choice still wins

    def test_the_service_keeps_the_genre_and_a_restart_reads_it_back(self):
        service = self.service_at(self.root)
        fear = service.submit('haunted places', 1, kind='shorts')
        chosen = service.submit('haunted places', 1, kind='shorts', genre='explainer')
        service.close()  # The app stops with both runs still waiting.
        again = self.service_at(self.root)
        self.assertEqual(again.snapshot(fear['id'])['genre'], 'fear')
        self.assertEqual(again.snapshot(chosen['id'])['genre'], 'explainer')

    def test_a_run_saved_before_genres_loads_as_an_explainer(self):
        for run_id, saved in (('a' * 32, {}), ('b' * 32, {'genre': 'horror'})):
            folder = self.root / 'autopilot' / run_id
            folder.mkdir(parents=True)
            run = {'id': run_id, 'kind': 'shorts', 'niche': 'ghost stories', 'status': 'ready', 'shorts': [],
                   'created_at': '2026-12-01T10:00:00+00:00', **saved}
            (folder / 'run.json').write_text(json.dumps(run), encoding='utf-8')
        service = self.service_at(self.root)
        self.assertEqual(service.snapshot('a' * 32)['genre'], 'explainer')
        self.assertEqual(service.snapshot('b' * 32)['genre'], 'explainer')

    def test_finding_ideas_passes_the_genre_to_a_bank_that_knows_genres(self):
        with patch.object(main, 'claude_allowed', lambda: True):
            bank = IdeaBank()
            client = self.client(topics=bank)
            for body, expected in (({'niche': 'ghost stories'}, 'fear'), ({'niche': 'personal finance'}, 'explainer'),
                                   ({'niche': 'ghost stories', 'genre': 'explainer'}, 'explainer')):
                response = client.post('/api/topics/refresh', json=body)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()['genre'], expected)
                self.assertEqual(bank.asked[-1], (body['niche'], expected))
            self.assertEqual(client.post('/api/topics/refresh', json={'niche': 'ghosts', 'genre': 'x'}).status_code, 422)
        with patch.object(main, 'claude_allowed', lambda: True):
            old = OldIdeaBank()
            client = self.client(topics=old, name='old')
            response = client.post('/api/topics/refresh', json={'niche': 'ghost stories'})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(old.asked, [('ghost stories', None)])


class PageTests(unittest.TestCase):
    def setUp(self):
        self.page = (ROOT / 'static' / 'index.html').read_text(encoding='utf-8')

    def test_the_page_offers_the_style_and_fear_niches(self):
        self.assertIn('<select id="auto-genre" name="genre"><option value="auto" selected>Auto</option>'
                      '<option value="explainer">Explainer</option><option value="fear">Fear (true crime, ghosts, legends)'
                      '</option></select>', self.page)
        self.assertIn('id="genre-hint"', self.page)
        for niche in ('true crime / unsolved murders', 'ghost stories', 'haunted places', 'creepy legends',
                      'murder mysteries and ghost stories'):
            self.assertIn(f'<option value="{niche}">', self.page)
        self.assertIn('genre:genreSelect.value', self.page.split('function saveAuto')[1].split('\n')[0])
        self.assertIn("['auto', 'explainer', 'fear'].includes(saved.genre)", self.page)

    def test_an_explainer_of_a_true_story_is_pointed_out(self):
        # 1 January 2027: "creepy legends" was made with Explainer, the choice of an earlier visit, and nothing was said.
        hint = self.page.split('function showGenre()')[1].split('let presenterReady')[0]
        self.assertIn("genreSelect.value === 'explainer' && reads === 'fear'", hint)
        self.assertIn('This reads like a true story. Choose Auto or Fear', hint)
        self.assertIn('genreHint.hidden = !auto && !unlike', hint)

    def test_the_pages_hint_uses_the_same_words_as_the_server(self):
        copies = {name: re.search(rf'const {name} = /(.+)/i;', self.page).group(1)
                  for name in ('fearWords', 'mysteryWord', 'darkWord', 'deathWords', 'caseNames')}
        self.assertEqual(copies['fearWords'], genre._FEAR.pattern)
        self.assertEqual(copies['mysteryWord'], genre._MYSTERY.pattern)
        self.assertEqual(copies['darkWord'], genre._DARK_CONTEXT.pattern)
        self.assertEqual(copies['deathWords'], genre._DEATHS.pattern)
        self.assertEqual(copies['caseNames'], genre._CASES.pattern)
        self.assertIn('deathWords.test(niche) || caseNames.test(niche)', self.page)


if __name__ == '__main__':
    unittest.main()
