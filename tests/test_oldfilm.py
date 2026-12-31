"""The library of real old film (oldfilm.py) and the photos taken at the story's places (archive.CommonsSource.near). No network."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
import archive  # noqa: E402
import footage  # noqa: E402
import mixer  # noqa: E402
import oldfilm  # noqa: E402
from local_runtime import executable  # noqa: E402

WORDS = {'the sea': 0, 'a train': 1, 'a street': 2}


class Eyes:
    """Stands in for the picture model: one direction for each thing."""

    def text_vectors(self, texts):
        rows = np.zeros((len(texts), 4), np.float32)
        for row, text in zip(rows, texts):
            row[WORDS.get(text, 3)] = 1
        return types.SimpleNamespace(numpy=lambda: rows)


def library(folder: Path, films) -> oldfilm.OldFilm:
    """films: (id, year, [(what it shows, city)], file seconds)."""
    for name in ('index', 'films', 'thumbs'):
        (folder / name).mkdir(parents=True, exist_ok=True)
    for name, year, shows in films:
        shots = [{'start': 5.0 * n, 'end': 5.0 * n + 4.24, 'city': city} for n, (_, city) in enumerate(shows)]
        record = {'id': name, 'title': f'Film {name}', 'year': year, 'file': f'films/{name}.mp4', 'box': [16, 12, 608, 456],
                  'levels': [20, 230], 'mono': True, 'page': f'https://archive.org/details/{name}', 'from': 'Prelinger Archives', 'shots': shots,
                  'faces_seen': True}
        (folder / 'index' / f'{name}.json').write_text(json.dumps(record), encoding='utf-8')
        np.savez_compressed(folder / 'index' / f'{name}.npz', vectors=Eyes().text_vectors([what for what, _ in shows]).numpy().astype(np.float16))
        (folder / 'films' / f'{name}.mp4').write_bytes(b'x')
    return oldfilm.OldFilm(folder / 'cache', folder=folder, matcher=Eyes())


class TestTheYear(unittest.TestCase):
    def test_film_stands_only_near_its_own_time(self):
        for film, story, fine in ((1906, 1900, True), (1938, 1900, True), (1950, 1900, False), (1955, 1959, True), (1925, 1959, False),
                                  (1938, 2004, False), (1995, 2004, True), (1938, None, False), (None, 1900, False), (1900, 1888, True), (1900, 1518, False), (1916, 1799, False)):
            self.assertEqual(oldfilm.suits(film, story), fine, (film, story))

    def test_the_mix_is_told_the_year_of_the_story(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1930, [('the sea', False)])])
            mix = footage.FootageMix([films])
            self.assertEqual(mix.search('the sea'), [])  # No year yet: a video of today never gets old film.
            oldfilm.for_story(mix, {'era': 'December 1900', 'region': 'Outer Hebrides, Scotland'})
            self.assertEqual(films.year, 1900)
            self.assertEqual(len(mix.search('the sea')), 1)
            oldfilm.for_story(mix, {'title': 'How sleep works'})
            self.assertEqual(mix.search('the sea'), [])
            oldfilm.for_story(None, {'era': '1900'})  # No library at all.

    def test_the_storys_own_film_and_its_day(self):
        """The Air Force filmed the search for the Lady Be Good 17 years later: the desert is the crew's, the soldiers are not."""
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1960, [('the sea', False), ('the sea', False)])])
            record = Path(folder) / 'index' / 'a.json'
            film = json.loads(record.read_text(encoding='utf-8'))
            film['title'] = 'Search For Remains Of The B-24 Bomber "Lady Be Good", 1960'
            film['shots'][1]['people'] = True
            record.write_text(json.dumps(film), encoding='utf-8')
            (Path(folder) / 'review.json').write_text(json.dumps({'a': {'scenes': [0, 1]}}), encoding='utf-8')
            plan = {'era': 'April 1943', 'title': 'Lady Be Good', 'wiki_title': 'Lady Be Good (aircraft)', 'region': 'Libya'}
            oldfilm.for_story(footage.FootageMix([films]), plan)
            shots = lambda want: sorted(clip['shot'] for clip in films.by_sight(want))
            self.assertEqual(shots('April 1943, the sea'), [0])
            self.assertEqual(shots('the sea'), [0])
            self.assertEqual(shots('May 1960, the sea'), [0, 1])
            oldfilm.for_story(footage.FootageMix([films]), {**plan, 'title': 'The Mary Celeste', 'wiki_title': 'Mary Celeste'})
            films.searches.clear()
            self.assertEqual(shots('May 1960, the sea'), [])  # Another story of 1943 never gets it.


class TestTheThingItself(unittest.TestCase):
    """mixer.other_thing, with the scores measured on the real clips on 25 December 2026."""

    @staticmethod
    def row(**scores):
        labels = [label for label, _ in mixer.SIGHTS]
        row = np.full(len(labels), -9.0)
        for label, score in scores.items():
            row[labels.index(label.replace('_', ' '))] = score
        return row

    def test_what_a_sentence_is_about(self):
        self.assertEqual(mixer.subject('December 1900, men in a rowing boat close to dark sea cliffs in a heavy swell'), ['boat', 'people'])
        self.assertEqual(mixer.subject('the empty lighthouse buildings on the island, no people'), ['lighthouse'])
        self.assertEqual(mixer.subject("a lighthouse keeper's uniform coat hanging on a wall"), [])
        self.assertEqual(mixer.subject('a wide grey sea with an island on the horizon'), [])

    def test_things_that_are_only_named(self):
        for text, things in (('the empty bed of a missing girl', ['bed']), ('a faded family photograph on a mantelpiece', []),
                             ("a captain's cabin with a half-eaten meal on the table", []), ('a crew cabin with three empty bunks', ['bed']),
                             ('a fire burning in a farmhouse kitchen', []), ("a truck driver's hands on a steering wheel", []),
                             ("soldiers' graves on a hill", []), ('a railway carriage at night', []), ('a station wagon in a driveway', []),
                             ('footprints of two men in the snow', []), ('a group of men on a pier', ['people']),
                             ('the silhouette of a man in a doorway', ['people']), ('a nurse walking down a long ward', ['people']),
                             ('the wreck of a small plane on a mountainside', ['plane']), ('two men in a rowing boat', ['boat', 'people'])):
            self.assertEqual(mixer.subject(text), things, text)

    def test_an_empty_sea_is_no_boat(self):
        sea = self.row(waves_breaking_on_a_shore=-1.2, a_stormy_sea=-1.4, men_in_a_rowing_boat=-5.0)
        self.assertIn('no boat', mixer.other_thing('men in a rowing boat close to dark sea cliffs', -2.1, sea))
        self.assertEqual(mixer.other_thing('a wide grey sea with an island on the horizon', -4.5, sea), '')
        boat = self.row(men_in_a_rowing_boat=-2.1, a_boat_on_the_water=-4.2)
        self.assertEqual(mixer.other_thing('men waiting in an open boat on a heavy sea', 0.0, boat), '')

    def test_a_tower_of_tourists_is_no_crate(self):
        tower = self.row(a_crowd_of_people_on_a_wooden_tower=4.4, a_lookout_tower=0.8)
        self.assertIn('a crowd of people', mixer.other_thing('a wooden crate wedged between rocks high above the sea', -2.4, tower))

    def test_what_a_picture_is_about_stands_in_its_first_eight_words(self):
        self.assertEqual(mixer.subject('December 1900, cold grey ashes in an old iron grate'), ['hearth'])
        self.assertEqual(mixer.subject('December 1900, rain and wind over an empty grassy cliff'), ['cliff'])
        self.assertEqual(mixer.subject("December 1900, a signal ball hanging from a ship's mast"), ['mast'])
        self.assertEqual(mixer.subject('men in a rowing boat close to dark sea cliffs'), ['boat', 'people'])

    def test_men_at_an_oven_are_no_cold_fireplace(self):
        oven = self.row(a_brick_oven_or_furnace_with_workers=-2.3, a_burning_building=-5.6)
        self.assertIn('no hearth', mixer.other_thing('December 1900, an old stone fireplace, cold and empty', -4.4, oven))
        hearth = self.row(a_cold_empty_fireplace=1.0, a_brick_wall=0.5)
        self.assertEqual(mixer.other_thing('December 1900, an old stone fireplace, cold and empty', 0.5, hearth), '')

    def test_people_nobody_asked_for(self):
        crowd, alone = {'people': True}, {}
        self.assertTrue(mixer.uninvited('December 1900, an old steamship leaving a harbour in winter', crowd))
        self.assertTrue(mixer.uninvited('an empty kitchen', crowd))
        self.assertFalse(mixer.uninvited('men in a rowing boat on a heavy sea', crowd))
        self.assertFalse(mixer.uninvited('an old steamship leaving a harbour in winter', alone))
        snake = {'about': 'snake, reptile, coiled, coil, tree, trunk, branch', 'id': 'pixabay-1'}
        self.assertTrue(mixer.uninvited('December 1900, twisted rusty iron railings', snake))
        self.assertFalse(mixer.uninvited('a snake in the grass', snake))
        self.assertFalse(mixer.uninvited('waves on a rocky coast', {'about': 'sea, waves, rocks, seagull', 'id': 'pixabay-2'}))


class TestSearch(unittest.TestCase):
    def test_the_best_shot_first_and_two_of_a_film_at_most(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1930, [('the sea', False), ('a train', False), ('the sea', False), ('a train', False), ('the sea', False)]),
                                           ('b', 1920, [('the sea', False)]), ('late', 1960, [('the sea', False)])])
            films.year = 1900
            found = films.search('the sea')
            self.assertEqual([clip['film'] for clip in found[:3]].count('a'), 2)
            self.assertNotIn('late', [clip['film'] for clip in found])
            self.assertAlmostEqual(found[0]['duration'], 4.0 / oldfilm.SLOW, places=2)
            self.assertTrue(found[0]['real_film'])
            self.assertIn('1930', found[0]['about'] + found[1]['about'])

    def test_pieces_of_one_take_are_one_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1900, [('the sea', False)] * 3 + [('a train', False), ('the sea', False)])])
            films.year = 1900
            found = films.search('the sea')
            self.assertEqual([clip['shot'] for clip in found][:2], [0, 4])  # Not 1 and 2: the viewer would see the same waves again.
            self.assertEqual(films.clip('a', 2)['id'], films.clip('a', 0)['id'])  # ...and a scene used once is used up.

    def test_a_reel_of_many_short_films_gives_more(self):
        with tempfile.TemporaryDirectory() as folder:
            shows = [('the sea', False), ('a train', False)] * 15
            films = library(Path(folder), [('reel', 1900, shows), ('film', 1900, shows)])
            films.year = 1900
            films.load()
            films.films['reel']['theme'] = 'picked'
            films.per_page = 30
            names = [clip['film'] for clip in films.search('the sea')]
            self.assertEqual((names.count('reel'), names.count('film')), (oldfilm.REEL_SHOTS, 2))

    def test_an_american_city_is_not_shown_in_scotland(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1930, [('a street', True), ('a train', False), ('a street', False)])])
            films.year, films.region = 1900, 'Scotland'
            self.assertEqual([clip['shot'] for clip in films.search('a street')], [2, 1])
            films.region = 'New York, United States'
            self.assertEqual([clip['shot'] for clip in films.search('a street')][:2], [0, 2])

    def test_a_whole_picture_is_looked_for_and_people_can_be_left_out(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1916, [('the sea', False), ('a train', False)]), ('b', 1916, [('the sea', False)])])
            films.year = 1900
            films.load()
            films.films['a']['shots'][0]['people'] = True
            self.assertEqual({clip['film'] for clip in films.by_sight('the sea')[:2]}, {'a', 'b'})
            self.assertEqual([clip.get('people') for clip in films.by_sight('the sea') if clip['film'] == 'a' and clip['shot'] == 0], [True])
            alone = [(clip['film'], clip['shot']) for clip in films.by_sight('the sea', nobody=True)]
            self.assertEqual(alone[0], ('b', 0))
            self.assertNotIn(('a', 0), alone)
            mix = footage.FootageMix([films])
            self.assertEqual([(clip['film'], clip['shot']) for clip in mix.by_sight('the sea', True)], alone)
            films.year = None
            self.assertEqual(films.by_sight('the sea'), [])

    def test_a_person_may_say_which_shots_of_a_take_are_another_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1900, [('the sea', False)] * 4)])
            (Path(folder) / 'review.json').write_text(json.dumps({'a': {'scenes': [0, 0, 2, 2]}}), encoding='utf-8')
            films.year = 1900
            self.assertEqual([clip['shot'] for clip in films.search('the sea')], [0, 2])
        with tempfile.TemporaryDirectory() as folder:  # A list for another cutting of the film is not followed.
            films = library(Path(folder), [('a', 1900, [('the sea', False)] * 4)])
            (Path(folder) / 'review.json').write_text(json.dumps({'a': {'scenes': [0, 2]}}), encoding='utf-8')
            films.year = 1900
            self.assertEqual([clip['shot'] for clip in films.search('the sea')], [0])

    def test_a_long_line_is_offered_the_long_shot_of_a_scene(self):
        # 26 December 2026: of the rough sea only its best-looking shot was offered, 5 seconds under a line of 8, and the gale was painted.
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1900, [('the sea', False), ('the sea', False)])])
            films.year = 1900
            films.load()
            films.films['a']['scenes'] = [0, 0]
            short, long = films.films['a']['shots']
            short['end'], long['end'] = short['start'] + 4.0, long['start'] + 16.0
            lasts = films.clip('a', 1)['duration']
            self.assertLess(films.clip('a', 0)['duration'], 7.0)
            self.assertEqual([clip['shot'] for clip in films.by_sight('the sea', seconds=7.0)], [1])
            self.assertEqual(films.by_sight('the sea', seconds=lasts + 1.0), [])
            self.assertEqual(len(films.by_sight('the sea')), 1)

    def test_people_come_from_nearer_the_story_than_places(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('late', 1941, [('a street', False), ('a train', False), ('a street', False)]), ('early', 1916, [('a street', False)])])
            films.year = 1900
            films.load()
            films.films['late']['shots'][0]['people'] = films.films['early']['shots'][0]['people'] = True
            found = [(clip['film'], clip['shot']) for clip in films.search('a street')]
            self.assertIn(('early', 0), found)
            self.assertIn(('late', 2), found)  # An empty street of 1941 may stand for one of 1900,
            self.assertNotIn(('late', 0), found)  # a woman in a dress of 1941 may not.

    def test_what_a_person_saw_is_followed(self):
        with tempfile.TemporaryDirectory() as folder:
            shows = [('the sea', False), ('a train', False), ('the sea', False)]
            films = library(Path(folder), [('a', 1916, shows), ('b', 1916, shows)])
            (Path(folder) / 'review.json').write_text(json.dumps({'a': {'drop': [0.0]}, 'b': {'year': 1955}}), encoding='utf-8')
            films.year = 1900
            self.assertEqual([(clip['film'], clip['shot']) for clip in films.search('the sea')][:1], [('a', 2)])
            self.assertNotIn('b', [clip['film'] for clip in films.search('the sea')])

    def test_a_new_film_waits_until_somebody_looked_at_it(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('new', 1908, [('the sea', False)]), ('seen', 1908, [('the sea', False)])])
            for name in ('new', 'seen'):
                path = Path(folder) / 'index' / f'{name}.json'
                path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'theme': 'picked'}), encoding='utf-8')
            (Path(folder) / 'review.json').write_text(json.dumps({'seen': {'why': 'Looked at', 'drop': []}}), encoding='utf-8')
            films.load()
            self.assertEqual(list(films.films), ['seen'])

    def test_a_film_on_tinted_stock_is_shown_in_grey(self):
        # 29 December 2026: a Coast Guard film of 1928, the best lighthouses and storms of the library, is yellow-green from end to end.
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1928, [('the sea', False)]), ('b', 1928, [('the sea', False)])])
            (Path(folder) / 'review.json').write_text(json.dumps({'a': {'mono': True}}), encoding='utf-8')
            films.load()
            films.films['b']['mono'] = False
            self.assertIn('hue=s=0', oldfilm.picture_filter(films.films['a']))
            self.assertNotIn('hue=s=0', oldfilm.picture_filter(films.films['b']))
        import importlib.util
        spec = importlib.util.spec_from_file_location('film_builder_31e', Path(__file__).resolve().parents[1] / 'tools' / 'film_library_build.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        ramp = np.tile(np.linspace(40, 230, 120).astype(np.uint8), (90, 1))
        yellow = np.dstack([ramp // 4, ramp, (ramp * 0.95).astype(np.uint8)])
        real = yellow.copy()
        real[:45] = np.dstack([ramp[:45], ramp[:45] // 2, ramp[:45] // 4])   # A blue sky over a yellow field.
        self.assertTrue(builder.one_tint([yellow] * 3))
        self.assertFalse(builder.one_tint([real] * 3))
        self.assertFalse(builder.one_tint([np.dstack([ramp] * 3)] * 3))   # Already grey: nothing to say.

    def test_a_new_film_waits_until_a_person_has_looked_at_it(self):
        # 29 December 2026: a modern slide show "Sinking of the Titantic" and a film with a running time code came in with the early films.
        with tempfile.TemporaryDirectory() as folder:
            library(Path(folder), [('new', 1916, [('a train', False), ('the sea', False)])])

            def found():
                films = oldfilm.OldFilm(Path(folder) / 'cache', folder=Path(folder), matcher=Eyes())
                films.year = 1900
                return [clip['shot'] for clip in films.by_sight('the sea')]

            path = Path(folder) / 'index' / 'new.json'
            self.assertIn(1, found())   # Without the mark it is used.
            path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'look': True}), encoding='utf-8')
            self.assertEqual(found(), [])
            (Path(folder) / 'review.json').write_text(json.dumps({'new': {'drop': [0]}}), encoding='utf-8')
            self.assertEqual(found(), [1])

    def test_the_film_of_a_time_is_counted_without_the_locked_and_the_special(self):
        with tempfile.TemporaryDirectory() as folder:
            sea = [('the sea', False)] * 3
            library(Path(folder), [('a', 1946, sea), ('b', 1950, sea), ('c', 1948, sea), ('d', 1916, sea)])
            path = Path(folder) / 'index' / 'c.json'
            path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'look': True}), encoding='utf-8')
            (Path(folder) / 'review.json').write_text(json.dumps({'a': {'drop': [0]}, 'b': {'only': 'flood'}}), encoding='utf-8')
            self.assertEqual(oldfilm.of_the_time(1947, Path(folder)), 2)
            self.assertEqual((oldfilm.of_the_time(1600, Path(folder)), oldfilm.of_the_time(None, Path(folder))), (0, 0))

    def test_a_later_film_picked_by_hand_counts_only_where_the_reviewed_list_has_it_too(self):
        # 29 December 2026: ten films of police, newspapers and hospitals (1940-1960) were silently left out for their year.
        import film_library_build as build
        reviewed = [{'identifier': 'police', 'year': 1951, 'title': 'This Is Your Police Department'}, {'identifier': 'farm', 'year': 1950, 'title': 'A Farm'}]
        early = [{'identifier': 'police', 'year': 1951, 'picked': True}, {'identifier': 'unknown', 'year': 1955, 'picked': True}, {'identifier': 'sea', 'year': 1912}]
        both = build.with_early(reviewed, early)
        self.assertEqual([film['identifier'] for film in both], ['police', 'farm', 'sea'])
        self.assertEqual([bool(film.get('picked')) for film in both], [True, False, False])
        self.assertEqual([film['identifier'] for film in build.wanted(both, 5) if film['theme'] == 'picked'], ['police'])

    def test_a_strangers_face_stays_out_and_a_film_about_one_thing_waits_for_its_word(self):
        # 25 December 2026: four fishermen stood in a told story as "McCormack and his men", a flooded Dutch village as an island.
        with tempfile.TemporaryDirectory() as folder:
            shows = [('the sea', False), ('a train', False), ('the sea', False)]
            films = library(Path(folder), [('a', 1916, shows), ('flood', 1916, [('the sea', False)])])
            (Path(folder) / 'review.json').write_text(json.dumps({'flood': {'only': r'\bflood(?:s|ed)?\b'}}), encoding='utf-8')
            films.year = 1900
            films.load()
            films.films['a']['shots'][0]['face'] = True
            self.assertEqual([(clip['film'], clip['shot']) for clip in films.by_sight('the sea')], [('a', 2), ('a', 1)])
            self.assertIn('flood', [clip['film'] for clip in films.search('a flooded street by the sea')])
            self.assertNotIn(('a', 0), [(clip['film'], clip['shot']) for clip in films.search('a flooded street by the sea')])

    def test_the_films_indexed_before_are_looked_at_for_faces_once(self):
        import cv2
        import film_library_build as build
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            library(folder, [('a', 1916, [('the sea', False), ('a train', False)])])
            index = folder / 'index' / 'a.json'  # As it was indexed before faces were looked for.
            index.write_text(json.dumps({key: value for key, value in json.loads(index.read_text(encoding='utf-8')).items() if key != 'faces_seen'}),
                             encoding='utf-8')
            (folder / 'thumbs' / 'a').mkdir(parents=True)
            for number, grey in enumerate((40, 220)):
                cv2.imwrite(str(folder / 'thumbs' / 'a' / f'{number}.jpg'), np.full((36, 48, 3), grey, np.uint8))
            with mock.patch.object(build, 'FOLDER', folder), \
                    mock.patch.object(build, 'face_in', side_effect=lambda pictures: pictures[0].mean() > 128) as looked:
                self.assertEqual(build.mark_faces(), 1)
                self.assertEqual(build.mark_faces(), 0)
            self.assertEqual(looked.call_count, 2)
            record = json.loads((folder / 'index' / 'a.json').read_text(encoding='utf-8'))
            self.assertEqual([shot.get('face') for shot in record['shots']], [None, True])
            films = oldfilm.OldFilm(folder / 'cache', folder=folder, matcher=Eyes())
            films.year = 1900
            self.assertEqual([clip['shot'] for clip in films.search('a train')], [0])  # Not the shot with the face.

    def test_a_film_nobody_looked_at_for_faces_offers_its_empty_shots_only(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            films = library(folder, [('a', 1916, [('the sea', False), ('a train', False)])])
            record = json.loads((folder / 'index' / 'a.json').read_text(encoding='utf-8'))
            record.pop('faces_seen')
            record['shots'][0]['people'] = True
            (folder / 'index' / 'a.json').write_text(json.dumps(record), encoding='utf-8')
            films.year = 1900
            self.assertEqual([clip['shot'] for clip in films.search('the sea')], [1])

    def test_a_round_year_may_mean_the_whole_decade(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1920, [('a street', False)])])
            films.year = 1900
            films.load()
            self.assertEqual(films.films['a']['until'], 1929)
            films.films['a']['shots'][0]['people'] = True
            self.assertEqual(films.search('a street'), [])  # Its people may be dressed for 1929.

    def test_a_film_whose_archive_gives_a_span_of_years_may_be_as_late_as_its_end(self):
        import film_library_build as build
        gulls = {'identifier': 'a', 'title': 'Gull Island', 'description': 'Actual film date unknown, ca. 1900-1942. On the film is a bird colony.'}
        self.assertEqual(build.last_year(gulls, 1900), 1942)
        self.assertEqual(build.last_year({'title': 'Ford', 'description': ['Made 1918\u2013ca. 1938.']}, 1918), 1938)
        for film, year in (({'title': 'A film', 'description': 'About the years 1910 to 1924.'}, 1962), ({'title': 'A film'}, 1920)):
            self.assertIsNone(build.last_year(film, year))
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            films = library(folder, [('a', 1900, [('the sea', False), ('men on a beach', True)])])
            with mock.patch.object(build, 'FOLDER', folder), mock.patch('builtins.print'):
                self.assertEqual([build.mark_dates([gulls]), build.mark_dates([gulls])], [1, 0])  # Once.
            films.year = 1900
            films.load()
            self.assertEqual(films.films['a']['until'], 1942)
            self.assertEqual([number for (_, number), fine in zip(films.shots, films.allowed()) if fine], [0])  # Its men may be dressed for 1942.
            self.assertIn('1900 to 1942', films.search('the sea')[0]['about'])  # Never credited as a film of 1900.

    def test_people_the_picture_model_missed_in_an_old_film_can_be_marked_by_hand(self):
        with tempfile.TemporaryDirectory() as name:
            films = library(Path(name), [('a', 1930, [('the sea', False), ('a street', False)])])
            start = json.loads((Path(name) / 'index' / 'a.json').read_text(encoding='utf-8'))['shots'][1]['start']
            (Path(name) / 'review.json').write_text(json.dumps({'a': {'places_only': True, 'fix': {str(start): {'people': True}}}}), encoding='utf-8')
            films.year = 1930
            films.load()
            self.assertEqual([bool(shot['off']) for shot in films.films['a']['shots']], [False, True])

    def test_a_famous_place_stays_in_its_own_country(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1930, [('the sea', False)])])
            films.year, films.region = 1900, 'Outer Hebrides, Scotland'
            films.load()
            films.films['a']['title'] = "Nature's Cameo: Bryce Canyon National Park"
            self.assertEqual(films.search('the sea'), [])
            films.region = 'Kane County, Utah'
            self.assertEqual(len(films.search('the sea')), 1)

    def test_a_broken_index_leaves_the_other_libraries_working(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('a', 1930, [('the sea', False)])])
            (Path(folder) / 'index' / 'b.json').write_text('{', encoding='utf-8')
            films.year = 1900
            self.assertEqual(len(films.search('the sea')), 1)
            films._search = mock.Mock(side_effect=RuntimeError('no model'))
            self.assertEqual(films.search('a train'), [])


class TestScenery(unittest.TestCase):
    """Footage of our own time of nature: only what could have been seen in the story's own year and country."""
    SHOTS = [('the sea', {}), ('the sea', {'people': True}), ('the sea', {'modern': True}), ('the sea', {'desert': True}),
             ('the sea', {'built': True}), ('the sea', {})]  # The last one was looked at and dropped (review.json).

    def offered(self, era, region):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [(f's{n}', None, [(what, False)]) for n, (what, _) in enumerate(self.SHOTS)])
            for n, (_, more) in enumerate(self.SHOTS):
                path = Path(folder) / 'index' / f's{n}.json'
                record = json.loads(path.read_text(encoding='utf-8'))
                record.update(scenery=True, year=None, title='Storm waves', **{'from': 'US National Park Service'})
                record['shots'][0].update(more)
                path.write_text(json.dumps(record), encoding='utf-8')
            (Path(folder) / 'review.json').write_text(json.dumps({'s5': {'drop': [0.0]}}), encoding='utf-8')
            oldfilm.for_story(footage.FootageMix([films]), {'era': era, 'region': region})
            found = films.search('the sea')
            for item in found:
                self.assertTrue(item['scenery'])
                self.assertTrue(item['about'].startswith('landscape footage'))  # Never called an old film.
            self.credit = oldfilm.credit(found)
            self.assertEqual(len(found), 1)  # They all look the same here: one is enough.
            return {name for (name, _), fine in zip(films.shots, films.allowed()) if fine}

    def test_a_past_story_abroad_gets_only_empty_nature(self):
        self.assertEqual(self.offered('December 1900', 'Outer Hebrides, Scotland'), {'s0'})
        self.assertIn('US National Park Service', self.credit)
        self.assertNotIn('film of the time', self.credit)

    def test_a_face_the_picture_model_missed_stays_out_of_the_scenery_too(self):
        with mock.patch.object(TestScenery, 'SHOTS', [('the sea', {}), ('the sea', {'face': True})]):
            self.assertEqual(self.offered('December 1900', 'Outer Hebrides, Scotland'), {'s0'})

    def test_an_american_story_may_have_its_deserts_and_old_houses(self):
        self.assertEqual(self.offered('November 1912', 'Iowa, United States'), {'s0', 's3', 's4'})
        self.assertEqual(self.offered('March 1780', 'Virginia, United States'), {'s0', 's3'})  # No such house stood yet.


    def test_what_the_picture_model_saw_wrongly_is_corrected_by_hand(self):
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('grave', None, [('the sea', False)]), ('cactus', None, [('the sea', False)])])
            for name, more in (('grave', {'modern': True}), ('cactus', {})):
                path = Path(folder) / 'index' / f'{name}.json'
                record = json.loads(path.read_text(encoding='utf-8'))
                record.update(scenery=True, year=None)
                record['shots'][0].update(more)
                path.write_text(json.dumps(record), encoding='utf-8')
            (Path(folder) / 'review.json').write_text(json.dumps({'grave': {'fix': {'all': {'modern': False}}},
                                                                  'cactus': {'fix': {'0.0': {'desert': True}}}}), encoding='utf-8')
            oldfilm.for_story(footage.FootageMix([films]), {'era': 'December 1900', 'region': 'Scotland'})
            self.assertEqual([item['film'] for item in films.search('the sea')], ['grave'])

    def test_one_clip_under_two_names_is_shown_once(self):
        """The same foggy hill came as CEP221 and as CEP235."""
        with tempfile.TemporaryDirectory() as folder:
            films = library(Path(folder), [('one', None, [('the sea', False)]), ('two', None, [('the sea', False)]), ('street', None, [('a street', False)])])
            for path in (Path(folder) / 'index').glob('*.json'):
                record = json.loads(path.read_text(encoding='utf-8'))
                record.update(scenery=True, year=None)
                path.write_text(json.dumps(record), encoding='utf-8')
            oldfilm.for_story(footage.FootageMix([films]), {'era': 'December 1900', 'region': 'Scotland'})
            self.assertEqual({item['film'] for item in films.search('the sea')}, {'one', 'street'})
            self.assertEqual(films.clip('one', 0)['id'], films.clip('two', 0)['id'])  # So no later scene brings it back.
            self.assertNotEqual(films.clip('one', 0)['id'], films.clip('street', 0)['id'])

    def test_a_dark_sky_is_no_black_border(self):
        import film_library_build as build
        night = np.zeros((480, 854, 3), np.uint8)
        night[200:260, 500:560] = 240  # The moon.
        hill = np.full((480, 854, 3), 120, np.uint8)
        hill[330:] = 4  # Dark ground at the foot of a grey sky.
        for picture in (night, hill):
            left, top, wide, high = build.scenery_box([picture])
            self.assertGreater(wide, 0.94 * 854)
            self.assertGreater(high, 0.94 * 480)
        framed = np.zeros((480, 854, 3), np.uint8)
        framed[:, 107:747] = 120  # An old 4:3 picture between two real black edges.
        left, top, wide, high = build.scenery_box([framed])
        self.assertGreaterEqual(left, 107)
        self.assertAlmostEqual(wide / high, 4 / 3, delta=0.05)
        cinema = np.zeros((720, 1280, 3), np.uint8)
        cinema[21:699] = 120  # A wide film between two equal black bars.
        left, top, wide, high = build.scenery_box([cinema])
        self.assertGreaterEqual(top, 21)
        self.assertLessEqual(top + high, 699)


class TestClips(unittest.TestCase):
    def film(self, folder: Path):
        films = library(folder, [('a', 1930, [('the sea', False), ('a train', False)])])
        subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
                        'testsrc=size=640x480:rate=30:duration=11', '-pix_fmt', 'yuv420p', str(folder / 'films' / 'a.mp4')], check=True)
        films.year = 1900
        return films

    def test_a_shot_is_cut_full_size_and_a_little_slower_and_the_original_replaces_it(self):
        import cv2
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            films = self.film(folder)
            clip = films.search('a train')[0]
            small = films.download(clip)
            video = cv2.VideoCapture(str(small))
            self.assertEqual((video.get(3), video.get(4), video.get(5)), (1920, 1080, 30))
            self.assertAlmostEqual(video.get(7) / 30, clip['duration'], delta=0.1)
            video.release()
            whole = folder / 'original.mkv'  # The "original": the same film, in the narrow pixels of a DVD, 1.4 s around the shot.
            subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-y', '-ss', '3.72', '-t', '7', '-i',
                            str(folder / 'films' / 'a.mp4'), '-vf', 'scale=368:480', '-c:v', 'ffv1', str(whole)], check=True)

            def fetch(film, start, seconds, source, piece):
                piece.write_bytes(whole.read_bytes())
                return oldfilm.same_moment(source, start, piece, seconds, film['box'])
            with mock.patch.object(films, '_original', side_effect=fetch) as asked:
                better = films.polish(clip, small)
                self.assertTrue(better.name.endswith('-original.mp4'))
                self.assertEqual(films.polish(clip, small), better)
                self.assertEqual(asked.call_count, 1)
            self.assertAlmostEqual(oldfilm.same_moment(folder / 'films' / 'a.mp4', 5.12, whole, 4.0, [0, 0, 640, 480])['at'], 1.4, delta=0.07)

    def test_without_the_archive_the_small_copy_is_shown(self):
        with tempfile.TemporaryDirectory() as name:
            films = self.film(Path(name))
            clip = films.search('the sea')[0]
            small = films.download(clip)
            with mock.patch.object(films, '_address', side_effect=OSError('offline')):
                self.assertEqual(films.polish(clip, small), small)
            films.refused = True
            with mock.patch.object(films, '_original') as asked:
                self.assertEqual(films.polish(clip, small), small)
                asked.assert_not_called()

    def test_another_film_is_never_taken_for_the_original(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.film(folder)
            other = folder / 'other.mkv'
            subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
                            'mandelbrot=size=368x480:rate=30', '-t', '6', '-c:v', 'ffv1', str(other)], check=True)
            self.assertIsNone(oldfilm.same_moment(folder / 'films' / 'a.mp4', 5.12, other, 4.0, [0, 0, 640, 480]))


class TestInTheVideo(unittest.TestCase):
    def test_the_long_shots_stay_free_for_the_long_lines(self):
        # 26 December 2026: two storm lines used both long shots of the rough sea, and the huge wave of the story was painted.
        def row(fits, index, name, seconds, real=True):
            return fits, index, {'id': name, 'duration': seconds, **({'real_film': True} if real else {})}, b''
        order = lambda *rows: [(index, clip['id']) for _, index, clip, _ in mixer.in_order(list(rows))]
        self.assertEqual(order(row(0.0, 1, 'long', 12.4), row(-1.1, 1, 'short', 10.7)), [(1, 'short'), (1, 'long')])
        self.assertEqual(order(row(1.3, 1, 'right', 13.2), row(-0.7, 1, 'so-so', 10.7)), [(1, 'right'), (1, 'so-so')])  # A better fit stays first.
        self.assertEqual(order(row(1.0, 1, 'a', 9.0, False), row(2.0, 1, 'b', 20.0, False)), [(1, 'b'), (1, 'a')])  # Stock clips: by fit alone.
        self.assertEqual(order(row(0.0, 1, 'a', 9.0), row(3.0, 2, 'b', 20.0)), [(2, 'b'), (1, 'a')])

    def test_the_mixer_takes_a_short_shot_whole_and_asks_for_the_better_copy(self):
        clip = {'id': 'oldfilm-a-1', 'source': 'oldfilm', 'real_film': True, 'duration': 4.0}
        kept = types.SimpleNamespace(download=lambda item: 'small.mp4', polish=lambda item, path: 'original.mp4')
        judge = types.SimpleNamespace(judge=lambda *args, **more: {'fits': True})
        with mock.patch.object(mixer, 'frames_from', return_value=[1, 2, 3]) as frames, mock.patch.object(mixer, 'contradiction', return_value=''):
            made = mixer._try_clip(kept, judge, {'want': 'the sea', 'seconds': 3.6, 'twins': None}, clip, b'')
        self.assertEqual((made['file'], made['skip']), ('original.mp4', 0.0))
        self.assertEqual(frames.call_args[0][1], 0.0)
        # A railway line for "a narrow path up a grassy hill": its frames scored -2.1, a right shot's 0.5.
        for score, shown in ((-2.1, False), (0.5, True)):
            judge = types.SimpleNamespace(judge=lambda *args, score=score, **more: {'fits': True, 'score': score})
            with mock.patch.object(mixer, 'frames_from', return_value=[1, 2, 3]), mock.patch.object(mixer, 'contradiction', return_value=''):
                made = mixer._try_clip(kept, judge, {'want': 'the sea', 'seconds': 3.6, 'twins': None}, clip, b'')
            self.assertEqual(made is not None, shown)

    def test_the_credit_says_what_the_film_is_and_is_not(self):
        line = oldfilm.credit([{'source': 'oldfilm', 'about': 'archive film, 1938: Shock Troops of Disaster'}, {'source': 'pixabay'}, None])
        self.assertIn('1938: Shock Troops of Disaster', line)
        self.assertIn('not the people of this story', line)
        self.assertEqual(oldfilm.credit([{'source': 'pixabay'}]), '')


class TestWhatIsFetched(unittest.TestCase):
    def test_only_fitting_films_are_wanted(self):
        import film_library_build as build
        row = lambda name, title, year='1935', **more: {'identifier': name, 'title': title, 'year': year, 'subject': [], **more}  # noqa: E731
        films = build.wanted([row('a', 'Fishing Boats and the Sea'), row('b', 'Police Detectives at Work'), row('c', 'Nazi Murder Mills'),
                              row('d', 'A Cartoon about Ships at Sea'), row('e', 'Farm Village', year='', description='no date'),
                              row('f', 'Pathe News: Ship Fire'), row('g', 'Storm at Sea', runtime='1:20:00')], 10)
        self.assertEqual({film['identifier'] for film in films}, {'a', 'b'})
        self.assertAlmostEqual(build.runtime('0:11:30'), 11.5)
        self.assertAlmostEqual(build.runtime('10:15'), 10.25)


class Commons:
    name = 'commons'

    def __init__(self):
        self.asked = []

    def points(self, names):
        self.asked.append(tuple(names))
        return {'Rona Isles': (58.0, -7.0), 'Breasclete': (58.2, -6.74), 'Rona': (58.001, -7.001)}

    def near(self, lat, lon, metres):
        self.asked.append((lat, lon, metres))
        return [f'photo at {lat}']


class TestPhotosTakenThere(unittest.TestCase):
    def finder(self, commons):
        with tempfile.TemporaryDirectory() as folder:
            finder = archive.ArchiveFinder(cache_dir=Path(folder), http=archive.Polite(fetch=lambda *args: (200, {}, b'{}'), sleep=lambda s: None),
                                           sources=[], matcher=None)
        finder.commons = commons
        finder.report = finder._new_report()
        return finder

    def test_the_storys_point_and_the_named_village_are_asked_once_each(self):
        plan = {'wiki_title': 'Rona Isles', 'topic': 'Rona Isles mystery', 'era': '1900', 'region': 'Scotland', 'genre': 'fear'}
        lines = [archive.read_line(n, 'The families waited there.', plan) for n in range(3)]
        commons, got = Commons(), []
        finder = self.finder(commons)
        with mock.patch.object(archive, 'scene_places', return_value=['Breasclete']), \
                mock.patch.object(finder, '_searching_time', return_value=True):
            finder._gather_nearby(plan, 'Rona Isles', lines, lambda found, via, tier, category: got.append((tuple(found), tier, category)))
        self.assertEqual(got, [(('photo at 58.0',), 'neighbour', 'Rona Isles'), (('photo at 58.2',), 'named', 'Breasclete')])
        self.assertEqual(commons.asked[1:], [(58.0, -7.0, archive.NEAR_METRES), (58.2, -6.74, archive.NEAR_TOWN)])

    def test_the_points_follow_wikipedias_own_names_and_leave_out_what_is_too_wide(self):
        answer = {'query': {'normalized': [{'from': 'loch roag', 'to': 'Loch roag'}], 'redirects': [{'from': 'Loch roag', 'to': 'Loch Roag'}],
                            'pages': [{'title': 'Loch Roag', 'coordinates': [{'lat': 58.2, 'lon': -6.89, 'globe': 'earth', 'dim': 10000}]},
                                      {'title': 'Scotland', 'coordinates': [{'lat': 57, 'lon': -4, 'globe': 'earth', 'dim': 300000}]},
                                      {'title': 'Mars Hill', 'coordinates': [{'lat': 5, 'lon': 5, 'globe': 'mars'}]}]}}
        source = archive.CommonsSource(types.SimpleNamespace(json=lambda *args, **more: answer, last_cached=False))
        self.assertEqual(source.points(['loch roag', 'Scotland', 'Mars Hill', 'Nowhere']), {'loch roag': (58.2, -6.89)})
        self.assertEqual(source.points([]), {})



class PeopleAskedFor(unittest.TestCase):
    """"Crowded decks of an excursion steamer" was looked for without people, so the packed steamer of 1916 never came up (28 December 2026)."""

    def test_words_that_mean_people(self):
        for want in ('1915, crowded decks of an excursion steamer', 'twelve jurors in a courtroom', 'a funeral procession', 'three explorers on a road',
                     'a rescue party on a dock', 'an expedition in canoes', 'a maid washing the windows', 'a diver in a heavy helmet'):
            self.assertFalse(mixer.uninvited(want, {'people': True, 'real_film': True}), want)

    def test_a_thing_named_after_someone_is_not_a_person(self):
        for want in ('the captain\u2019s cabin', "the judge's bench", 'an empty jury box', 'an expedition camp at night', 'a diver helmet on a table', 'an empty deck'):
            self.assertTrue(mixer.uninvited(want, {'people': True, 'real_film': True}), want)


if __name__ == '__main__':
    unittest.main()
