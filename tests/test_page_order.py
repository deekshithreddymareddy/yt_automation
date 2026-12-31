"""What the test video of 30 December 2026 showed: nine men with one man's name under them, and the last page of a diary four minutes before its words are read
out. Offline: no network, no graphics card, no Claude."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive  # noqa: E402
import thumbs  # noqa: E402
from tests.test_cuts_and_empty import said, shot  # noqa: E402
from tests.test_machine_story import FacesAndMachines, photo, read_line  # noqa: E402
from youtuber import cutplan  # noqa: E402

CREW = FacesAndMachines.CREW
del FacesAndMachines   # Or its tests run here once more.
SAYS = {28: "And the co-pilot, Robert Toner, he's got a diary on him same as Rip does, and under Sunday, April fourth, he writes it down: can't find John.",
        35: 'On Thursday they reach the sand dunes, and Toner gets his diary out again and writes: good wind but continuous blowing of sand.',
        43: 'Toner writes it in the diary like this: Shelley, Rip, Moore separate and try to go for help, rest of us all very weak, eyes bad.',
        51: "The next February they find the five, and Toner's diary is with them, and the last thing in it is under Monday, April twelfth: no help yet, very cold night.",
        52: 'Then in May they find Guy Shelley, at least twenty miles north of the five.',
        55: 'Five days later they find Rip, with his diary still on him.'}


def page(number, title='Toner Diary'):
    one = photo(f'{title}{number}', '2021', kind='document')
    one.file_url = one.key
    return one


def match(index, one, kind='document', tier='own', person=False):
    return archive.Match(index, f'{one.key}.jpg', kind, person, person, False, {'source_url': one.file_url, 'title': archive.clean_title(one.title)}, 0.8, {'tier': tier}, '')


class NoManIsNine(unittest.TestCase):
    def test_a_photo_of_the_crew_is_nobodys_portrait(self):
        for title in ('Crew, Topeka, Kansas 1', 'Crew, Kansas 3', 'Crew of Lady Be Good', 'William Hatton crew'):
            self.assertEqual(archive.face_of(photo(title, categories=['William Hatton']), CREW), '', title)
        self.assertEqual(archive.face_of(photo('William Hatton', categories=['William Hatton']), CREW), 'hatton')

    def test_the_faces_count_whatever_the_title_says(self):
        picture, face = Image.new('RGB', (640, 400)), lambda side, sure=0.9: (0.0, 0.0, side, side, sure)  # noqa: E731
        for found, crowd in (([face(40)], False), ([face(40), face(38)], False), ([face(40), face(38), face(36)], True),
                             ([face(120), face(20), face(22)], False), ([face(40), face(38), face(36, 0.6)], False), ([], False)):
            with mock.patch.object(thumbs, 'faces', return_value=found):
                self.assertEqual(archive.a_crowd(picture), crowd, found)
        with mock.patch.object(thumbs, 'faces', side_effect=OSError('no model')):
            self.assertFalse(archive.a_crowd(picture))


class WhoHasNoPortrait(unittest.TestCase):
    def test_he_is_shown_among_his_crew_when_we_meet_him(self):
        got = lambda size: {'picture': Image.new('RGB', (size, size)), 'safety': {'person': True}, 'hash': size}  # noqa: E731
        toner, crew = photo('R.Toner'), photo('Crew, Kansas 3', '1943', categories=['William Hatton'])
        for one in (toner, crew):
            one.file_url = one.key
        checked = {one.key: got(500 + n) for n, one in enumerate((toner, crew))}
        said_ = lambda index, text: read_line(index, {'line': text, 'picture': '1943, a bomber at night'}, CREW)  # noqa: E731
        lines = [said_(0, "That's when Hatton comes on, William Hatton, he's a lieutenant and he's the pilot."), said_(5, 'Hatton asks again.'),
                 said_(9, 'William Hatton gets no answer.')]
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.report, finder._refused, finder.why = {'errors': []}, {}, {}

        def show(candidate, got, line, uses, chosen, years, *rest):
            chosen[line.index] = archive.Match(line.index, candidate.title, 'photo', True, True, True, {'source_url': candidate.file_url}, .5, {}, '')
        finder._show = show
        bomber = archive.Match(0, 'bomber.jpg', 'photo', False, False, True, {'source_url': 'bomber'}, .5, {'type': 'B-24'}, '')
        chosen = {0: bomber}
        with mock.patch.object(thumbs, 'faces', return_value=[]):
            finder._faces(CREW, lines, [toner, crew], checked, chosen, [1943])
        self.assertEqual([(face.path, face.scores.get('said'), face.scores.get('who')) for face in chosen[0].faces], [('File:Crew, Kansas 3.jpg', 'hatton', None)])
        self.assertEqual((chosen[0].path, sorted(chosen)), ('bomber.jpg', [0]))   # Once, and only by his full name.


class ItsOwnCockpit(unittest.TestCase):
    def test_what_lies_under_a_large_category_is_asked_for(self):
        asked = []

        class Http:
            last_cached = False

            def json(self, url, params, **_):
                asked.append(params)
                if params.get('list') == 'categorymembers':
                    return {'query': {'categorymembers': [{'title': 'Category:B-24 cockpits'}]}}
                return {'query': {'pages': []}, 'continue': {'gcmcontinue': 'more'}}
        source = archive.CommonsSource(Http())
        self.assertEqual(source.tree('B-24', pages=2, under=True)[1], ['Category:B-24 cockpits'])
        self.assertEqual(len(asked), 3)
        self.assertEqual((source.tree('B-24', pages=2)[1], len(asked)), ([], 5))   # Where nobody asks for them, no request is spent.

    def test_the_cockpit_comes_first_and_is_known_as_one(self):
        listed = []
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._type, finder.down, finder._searching_time = 'B-24', set(), lambda: True

        def listing(name, add, tier, *, pages=1, seen=None, under=False):
            listed.append(name)
            add([photo(name)], f'category:{name}', tier, name)
            return ['B-24 by year', 'B-24 aircrew', 'B-24 in formation', 'B-24 undercarriages', 'B-24 cockpits', 'B-24 cockpit wrecks'] if name == 'B-24' else []
        finder._list = listing
        kept = []
        finder._gather_type([read_line(0, {'line': "His direction finder isn't working.", 'picture': '1943, dim cockpit dials at night'}, CREW)],
                            lambda found, *_: kept.extend(found), set())
        self.assertEqual(listed[:2], ['B-24', 'B-24 cockpits'])
        self.assertNotIn('B-24 cockpit wrecks', listed)
        self.assertEqual([bool(one.extra.get('inside')) for one in kept[:3]], [False, True, False])

    def test_a_cockpit_of_today_for_a_line_in_the_cockpit(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._far, finder._towns = set(), set()
        cockpit = photo('Consolidated B-24D Liberator Cockpit USAF', '2014', 'neighbour', type='Consolidated B-24 Liberator', inside=True)
        ruin = photo('B-24 cockpit', '2014', 'neighbour', description='Remains of a B-24 in a museum', type='Consolidated B-24 Liberator', inside=True)
        plane = photo('B-24 at an air show', '2014', 'neighbour', type='Consolidated B-24 Liberator')
        why = lambda one: finder._fill_refusal(one, CREW, [1943], [1943, 1959])  # noqa: E731
        self.assertEqual(why(cockpit), '')
        self.assertIn('wreck', why(ruin))
        self.assertIn("not of the story's time", why(plane))
        fits = lambda picture: archive.ArchiveFinder._fill_pair(cockpit, read_line(0, {'line': 'They keep flying.', 'picture': picture, 'when': 'April 1943'}, CREW), CREW)  # noqa: E731
        self.assertTrue(fits('April 1943, a B-24 cockpit at night, glowing dials'))
        self.assertFalse(fits('April 1943, a lone B-24 over the sea at night'))


class ThePagesInTheirOrder(unittest.TestCase):
    def lines(self):
        return [read_line(index, {'line': text, 'picture': '', 'when': 'April 1943'}, CREW) for index, text in SAYS.items()]

    def order(self, chosen, pages=None):
        uses = [[place, 1, [one]] for place, one in enumerate(chosen.values())]
        archive.ArchiveFinder._in_page_order(self.lines(), pages or [page(1), page(2)], chosen, uses)
        return {index: one.licence['title'] for index, one in sorted(chosen.items())}, uses

    def test_which_page_a_picture_is(self):
        self.assertEqual(archive.page_number(page(2)), ('toner diary', 2))
        self.assertEqual(archive.page_number(page(' page 3', 'Letter of Jack')), ('letter of jack', 3))
        for title, kind in (('Toner Diary', 'document'), ('Letter 1888', 'document'), ('Crew, Kansas 3', 'photo'), ('Map 2', 'document')):
            self.assertIsNone(archive.page_number(photo(title, kind=kind)), title)

    def test_the_last_page_waits_for_the_last_words(self):
        titles, _ = self.order({35: match(35, page(2)), 43: match(43, page(1))})
        self.assertEqual(titles, {43: 'Toner Diary1', 51: 'Toner Diary2'})

    def test_what_stood_there_makes_room(self):
        dune = photo('Dune')
        titles, uses = self.order({35: match(35, page(2)), 43: match(43, page(1)), 51: match(51, dune, 'photo')})
        self.assertEqual(titles, {43: 'Toner Diary1', 51: 'Toner Diary2'})
        self.assertEqual(sum(entry[1] for entry in uses), 2)   # The dune is free for another line.

    def test_pages_in_order_and_one_page_alone_stay(self):
        self.assertEqual(self.order({43: match(43, page(1)), 51: match(51, page(2))})[0], {43: 'Toner Diary1', 51: 'Toner Diary2'})
        self.assertEqual(self.order({35: match(35, page(2))})[0], {35: 'Toner Diary2'})
        titles, _ = self.order({35: match(35, page(2, 'Greely Diary')), 43: match(43, page(1, 'Greely Diary'))}, [page(1, 'Greely Diary'), page(2, 'Greely Diary')])
        self.assertEqual(titles, {35: 'Greely Diary2', 43: 'Greely Diary1'})   # No line reads from it.


class ThePageComesWhenItIsSaid(unittest.TestCase):
    def turn(self, title='Remains of five crew members', tier='own', faces=('Guy E. Shelley',)):
        lines = [read_line(index, {'line': text, 'picture': '', 'when': 'May 1960'}, CREW) for index, text in SAYS.items()]
        usable = [photo(name, categories=[]) for name in faces]
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        chosen = {51: match(51, page(2)), 52: match(52, photo(title), 'photo', tier, True)}
        finder._page_when_said(CREW, lines, usable, {one.key: {'picture': None} for one in usable}, chosen)
        return chosen

    def test_the_five_first_and_then_the_page(self):
        chosen = self.turn()
        self.assertEqual((sorted(chosen), chosen[51].licence['title'], chosen[51].index), ([51], 'Remains of five crew members', 51))
        self.assertEqual([(one.licence['title'], one.scores['said']) for one in chosen[51].faces], [('Toner Diary2', 'toner')])

    def test_only_a_photo_of_what_is_told_and_only_when_the_next_line_has_a_face(self):
        for chosen in (self.turn('Lady Be Good propeller'), self.turn(tier='place'), self.turn(faces=())):
            self.assertEqual((sorted(chosen), chosen[51].kind), ([51, 52], 'document'))

    def test_the_edit_cuts_to_the_page_and_stays_there(self):
        words = said('the next February they find the five, and Toner\'s diary is with them, and the last thing in it, is under Monday, no help yet', 0.0)
        real = {'file': 'five.jpg', 'kind': 'photo', 'faces': [{'file': 'page.jpg', 'kind': 'document', 'said': 'toner'}]}
        cut = cutplan.faces_on_names([shot(0.0, 13.0, 0, file='five.jpg', real=real)], words, lines=[{'start': 0.0, 'end': 12.4}])
        self.assertEqual([row['file'] for row in cut], ['five.jpg', 'page.jpg'])
        self.assertLess(cut[1]['start'], 4.1)


class TheCutInsideFinder(unittest.TestCase):
    def test_a_hair_inside_a_word_is_inside(self):
        words = [{'word': 'direction', 'start': 3.0, 'end': 3.576}, {'word': 'finder', 'start': 3.576, 'end': 4.267}, {'word': 'out', 'start': 4.267, 'end': 4.428}]
        shots = cutplan.between_words([shot(0.0, 3.635, 0), shot(3.635, 8.0, 1)], words)
        self.assertAlmostEqual(shots[1]['start'], 3.526, delta=.02)

    def test_a_moment_before_the_next_word_is_where_an_editor_cuts(self):
        words = [{'word': 'direction', 'start': 3.0, 'end': 3.576}, {'word': 'finder', 'start': 3.576, 'end': 4.267}]
        shots = cutplan.between_words([shot(0.0, 3.5, 0), shot(3.5, 8.0, 1)], words)
        self.assertEqual(shots[1]['start'], 3.5)


class NothingIsBuiltOverTheSea(unittest.TestCase):
    AT_SEA = ("They all believe they're over the sea, or right near it.", 'April 1943, night over Libya, a lone airman beneath a pale round parachute, drifting down toward featureless darkness below')

    def test_where_nobody_has_built(self):
        line = lambda say, picture: read_line(0, {'line': say, 'picture': picture, 'when': 'April 1943'}, CREW)  # noqa: E731
        self.assertTrue(archive.in_the_wild(line(*self.AT_SEA)))
        self.assertTrue(archive.in_the_wild(line('They walk on.', 'Libyan Desert, low dunes at noon')))
        for say, picture in (("So they're at Soluch Field.", 'a desert airfield with bombers in a row'), ('Naples is under them.', 'the harbour of Naples from above, dark sea'),
                             ('They keep flying.', 'a bomber alone in the night sky')):
            self.assertFalse(archive.in_the_wild(line(say, picture)), say)

    def test_a_parachute_on_the_ground_is_not_in_the_air(self):
        chute = photo('Extended parachute canopy', '1939', 'neighbour', of='parachute', landed=True)
        fits = lambda say, picture: archive.ArchiveFinder._fill_pair(chute, read_line(0, {'line': say, 'picture': picture, 'when': 'April 1943'}, CREW), CREW)  # noqa: E731
        self.assertFalse(fits(*self.AT_SEA))
        self.assertTrue(fits("His parachute hadn't fully opened.", 'Libyan Desert, a tangled, partly opened parachute lying faded on gravel'))
        chute.extra['landed'] = False
        self.assertTrue(fits(*self.AT_SEA))

    def test_a_photo_over_a_town_waits_for_a_town(self):
        sea = read_line(0, {'line': self.AT_SEA[0], 'picture': self.AT_SEA[1], 'when': 'April 1943'}, CREW)
        jump = photo('Parachute Leap', '1918', 'neighbour')
        fits = lambda: archive.ArchiveFinder._fill_pair(jump, sea, CREW)  # noqa: E731
        self.assertTrue(fits())
        jump.extra['built'] = True
        self.assertFalse(fits())
        jump.extra['tier'] = 'own'   # The story's own photo shows where it was.
        self.assertTrue(fits())


if __name__ == '__main__':
    unittest.main()
