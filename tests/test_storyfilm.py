"""Old film of a story's own places, fetched while its script is written (storyfilm.py, tools/film_library_build.of_story). No network here."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
import autopilot  # noqa: E402
import film_library_build as build  # noqa: E402
import storyfilm  # noqa: E402

PLAN = {'scenes': [{'where': 'Cuiaba, Brazil', 'when': 'April 1925', 'what': 'Fawcett walks into the jungle with eight mules.'},
                   {'where': 'the Xingu River', 'when': 'May 29, 1925', 'what': 'He writes a letter by lantern light in a camp in the jungle.'},
                   {'where': 'London', 'when': '1928', 'what': 'Dyott takes canoes up the river.'}]}


class Process:
    def __init__(self, after=0):
        self.left, self.killed = after, False

    def poll(self):
        self.left -= 1
        return 0 if self.left < 0 or self.killed else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


class Wants(unittest.TestCase):
    def test_the_places_the_machine_and_the_things_of_the_scenes(self):
        got = storyfilm.wants(PLAN, 'Percy Fawcett')
        self.assertEqual((got['year'], got['names']), (1925, ['Cuiaba', 'Brazil', 'Xingu River', 'Xingu', 'London']))
        self.assertEqual(got['kinds'][0], 'jungle')
        self.assertIn('mule', got['kinds'])
        self.assertIn('B-24', storyfilm.wants({'scenes': [{'where': 'Soluch Field, Libya', 'at': '1943-03-18', 'what': 'A new B-24 comes.'}]})['names'])
        self.assertEqual(storyfilm.wants({}), {'year': None, 'names': [], 'kinds': []})

    def test_nothing_is_started_without_a_year_or_for_a_story_older_than_film(self):
        with tempfile.TemporaryDirectory() as folder:
            for plan in ({}, {'scenes': [{'where': 'Strasbourg', 'when': 'July 1518', 'what': 'A woman dances in the street.'}]}):
                self.assertIsNone(storyfilm.start(plan, Path(folder), run=lambda *a, **k: self.fail('started')))

    def test_the_fetch_is_a_quiet_process_of_its_own(self):
        with tempfile.TemporaryDirectory() as folder:
            asked = []
            job = storyfilm.start(PLAN, Path(folder), 'Percy Fawcett', run=lambda command, **more: asked.append((command, more)) or Process())
            self.assertIn('--story', asked[0][0])
            self.assertTrue((Path(folder) / 'films_wanted.json').is_file())
            self.assertTrue(job.wait(1.0))
            slow = storyfilm.Fetch(Process(10 ** 6))
            self.assertFalse(slow.wait(0.3))
            self.assertTrue(slow.process.killed)

    def test_only_the_apps_own_folder_fetches(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(storyfilm.for_app(folder))
            self.assertIsNone(autopilot.AutopilotService(Path(folder)).film_fetch)


class TheAppAsks(unittest.TestCase):
    def test_once_a_run_and_never_in_a_rehearsal(self):
        asked, app = [], NS(film_jobs={}, root=Path('x'), closing=False)
        app.film_fetch = lambda plan, folder, title: asked.append(title) or storyfilm.Fetch(Process(10 ** 6))
        fetch = autopilot.AutopilotService._fetch_films
        fetch(app, {'id': 'a', 'rehearsal': True}, PLAN, 'T')
        self.assertEqual(asked, [])
        fetch(app, {'id': 'a'}, PLAN, 'T')
        fetch(app, {'id': 'a'}, PLAN, 'T')
        self.assertEqual(asked, ['T'])
        job = app.film_jobs['a']
        autopilot.AutopilotService._films_in(app, {'id': 'a'}, wait=False)
        self.assertEqual((app.film_jobs, job.process.killed), ({}, True))
        app.film_fetch = lambda *a: 1 / 0
        with self.assertLogs('autopilot', 'WARNING'):
            fetch(app, {'id': 'b'}, PLAN, 'T')   # It costs nothing but a line in the log.


class OneFilmOnce(unittest.TestCase):
    def test_a_second_copy_under_another_name_stays_out(self):
        first, second = 'A Trip Down Market Street Before the Fire (uncompressed HD version)', '[Trip Down Market Street Before the Fire, A]'
        self.assertTrue(build.same_film(first, second))
        self.assertFalse(build.same_film('Chicago Street', 'Chicago River'))
        self.assertFalse(build.same_film('Brazil', 'Brazil'))   # One word is no title to go by.
        films = [{'identifier': name, 'title': title, 'year': '1906', 'subject': '', 'description': '', 'runtime': '10:00'} for name, title in
                 (('hd', first), ('small', second), ('else', 'Market Street in the Rain'))]
        story = {'year': 1906, 'names': ['Market Street'], 'kinds': []}
        self.assertEqual({row['identifier'] for row in build.of_story(films, story, 5)}, {'hd', 'else'})
        self.assertEqual({row['identifier'] for row in build.of_story(films, story, 5, {'small': second})}, {'small', 'else'})   # The one in the library counts.


class Ranking(unittest.TestCase):
    def test_films_of_the_place_and_time_and_no_war_in_peace(self):
        film = lambda name, year, title, **more: {'identifier': name, 'year': str(year), 'title': title, **more}  # noqa: E731
        films = [film('air', 1921, 'Aerial View of Brazilian Colonies and Jungle'), film('war', 1943, 'Brazil at War'), film('late', 1980, 'Brazil and its jungle'),
                 film('soap', 1925, 'How soap is made', description='sold in Brazil'), film('ford', 1929, 'Ford Brazil'), film('none', '', 'Jungle')]
        got = [row['identifier'] for row in build.of_story(films, {'year': 1925, 'names': ['Brazil'], 'kinds': ['jungle', 'canoe']}, 5)]
        self.assertEqual(set(got), {'air', 'ford'})   # "Brazilian" is Brazil.
        boat = build.of_story([film('boat', 1916, 'Excursion Boat Passing Through Canal')], {'year': 1915, 'names': [], 'kinds': ['crowd', 'harbour', 'street', 'steamship']}, 5)
        self.assertEqual(len(boat), 1)
        self.assertEqual([row['theme'] for row in build.of_story(films, {'year': 1943, 'names': ['Brazil'], 'kinds': []}, 5)], ['story'] * 3)


if __name__ == '__main__':
    unittest.main()
