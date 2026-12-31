"""Pictures of the kinds of things a story names (kinds.py, archive._gather_kinds), and moving film for the stills of another machine of the lost
one's type (oldfilm.takes, cutplan.film_takes, scene_look.NightFilm). No network."""
from pathlib import Path
import types
import unittest
import unittest.mock

import cv2
import numpy as np
from PIL import Image

import archive
from archive import Candidate, read_line
import kinds
import oldfilm
import thumbs
from youtuber import cutplan, scene_look

SHIP = {'title': 'The ship nobody was on', 'topic': 'The Mary Celeste is found sailing without her crew in 1872.', 'wiki_title': 'Mary Celeste', 'era': 'November 1872',
        'region': 'Atlantic Ocean', 'story': True, 'genre': 'fear', 'people': [{'name': 'Sarah', 'role': 'victim', 'living': 'no'}]}


def photo(title, date='', of='', **extra):
    return Candidate(source='commons', key=title, year=archive.year_of(date), title=f'File:{title}.jpg', page_url='https://commons.wikimedia.org/x',
                     file_url='https://upload.wikimedia.org/x.jpg', fetch_url='https://upload.wikimedia.org/x.jpg', width=1600, height=1200,
                     licence='Public domain', date=date, description='', categories=[], extra={'tier': 'neighbour', **({'of': of} if of else {}), **extra})


def line(picture, say='And they go on.', index=0):
    return read_line(index, {'line': say, 'picture': picture, 'when': 'November 1872'}, SHIP)


class Words(unittest.TestCase):
    def test_the_first_thing_is_what_the_picture_is_of(self):
        self.assertEqual(kinds.kinds_in('December 1872, men in a rowing boat next to a wooden ship')[0], 'rowing boat')
        self.assertEqual(kinds.kinds_in('1892, a hatchet head without a handle'), ['hatchet'])
        self.assertEqual(kinds.kinds_in('1892, an old banker in a dark suit'), [])

    def test_a_dated_thing_is_asked_for_in_its_time(self):
        asked = list(kinds.names(['1892, an iron stove in a kitchen'], [1892]))
        self.assertIn('Kitchens in the 1890s', asked)
        self.assertLess(asked.index('Kitchens in the 1890s'), asked.index('Kitchens'))
        self.assertLessEqual(len(kinds.names(['a kitchen, a street and a train', 'a barrel on a pier', 'an oil lamp by a bedroom door'] * 9, [1892])), 150)
        self.assertEqual(kinds.names(['an old banker in a dark suit'], [1892]), {})

    def test_never_from_another_time(self):
        for name, kind, year, fine in (('Kitchens in the 1890s', 'kitchen', None, True), ('Kitchens in the 1930s', 'kitchen', None, False), ('Kitchens', 'kitchen', None, False),
                                       ('Kitchens', 'kitchen', 1888, True), ('Kitchens', 'kitchen', 2014, False), ('Barrels', 'barrel', 2014, True),
                                       ('Historical images of kitchens', 'kitchen', None, True)):
            self.assertEqual(kinds.in_time(name, kind, year, [1892]), fine, (name, year))

    def test_one_of_every_kind_before_a_second(self):
        asked = {'Barrels': 'barrel', 'Brigantines': 'sailing ship', 'Barques': 'sailing ship', 'Oars': 'rowing boat'}
        self.assertEqual(kinds.worth({'Barrels': 9, 'Brigantines': 30, 'Barques': 90, 'Oars': 1}, asked), [('Barrels', 'barrel'), ('Brigantines', 'sailing ship'), ('Barques', 'sailing ship')])


class SmallThings(unittest.TestCase):
    """The things a case turns on were not asked for at all, and painted (30 December 2026)."""
    def test_each_is_known_by_its_words(self):
        for text, kind in (("August 1892, Fall River, a small green glass poison bottle on a druggist's counter", 'medicine bottle'), ('1892, an old iron key in a wooden door', 'key'),
                           ('1922, footprints in deep snow leading to a barn', 'footprints in snow'),
                           ('1937, a leather suitcase on an iron bed', 'suitcase'), ('1943, nine empty canvas cots in a hut', 'camp bed'),
                           ('1895, a dark cellar with a dirt floor', 'cellar'), ('1912, a child\'s doll on a stair', 'doll')):
            self.assertEqual(kinds.kinds_in(text)[0], kind, text)

    def test_what_is_not_one(self):
        for text in ('a man with the key to the case', 'he keeps well', 'a low coast', 'the captain captures it', 'April 1943, footprints on a dune', 'a room under one candle', 'the safe side of the river'):
            self.assertEqual(kinds.kinds_in(text), [], text)

    def test_nobodys_own_words_or_face_stand_for_his(self):
        for text in ('a family photograph album', 'a stack of newspapers', "a crumpled officer's cap", 'a pair of flight boots', 'two worn leather wallets'):
            self.assertEqual(kinds.kinds_in(text), [], text)

    def test_a_modern_one_stays_out_of_an_old_story(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._refused = {}

        def one(title, of, category, year=None):
            return photo(title, str(year or ''), of, category=category), {'grayscale': False}
        ready = [one('Samsonite', 'suitcase', 'Suitcases'), one('Old leather suitcase in a museum', 'suitcase', 'Suitcases'), one('House keys', 'key', 'Keys'), one('Rusty key, 19th century', 'key', 'Keys'),
                 one('My cellar', 'cellar', 'Cellars'), one('Suitcase of 1890', 'suitcase', 'Suitcases', 1890)]
        kept = [candidate.title[5:-4] for candidate, _ in finder._no_room_of_today(ready, [1892])]
        self.assertEqual(kept, ['Old leather suitcase in a museum', 'Rusty key, 19th century', 'Suitcase of 1890'])
        self.assertEqual(len(finder._no_room_of_today(ready, [2009])), 6)


class Gathering(unittest.TestCase):
    def gathered(self, files, lines):
        added = []

        class Commons:
            def sizes(self, names):
                assert len(names) <= 50
                return {name: 40 for name in names if name in files}

        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.commons, finder.down, finder.report, finder.time_limit, finder._started = Commons(), set(), {'queries': [], 'errors': []}, None, None

        def listing(name, add, tier, *, pages=1, seen=None):
            add(files[name], f'category:{name}', tier, name)
            return []

        finder._list = listing
        finder._gather_kinds(SHIP, lines, lambda found, via, tier='', category='': added.extend(found), set())
        return added

    def test_what_stays_of_a_category(self):
        files = {'Brigantines': [photo('Brigantine Leon', '1880'), photo('Brigantine at a festival', '2015'), photo('Model of a brigantine', '1880')],
                 'Barrels': [photo(f'Barrels in a cellar {n}', '2012') for n in range(20)]}
        got = self.gathered(files, [line('1872, a brigantine under sail'), line('barrels on a pier', index=1)])
        self.assertEqual([one.title for one in got if one.extra['of'] == 'sailing ship'], ['File:Brigantine Leon.jpg'])
        self.assertEqual(sum(one.extra['of'] == 'barrel' for one in got), kinds.KEEP)
        self.assertEqual(self.gathered({}, [line('a barrel')]), [])

    def test_only_on_a_line_of_such_a_thing(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._far = set()
        barrel, ship = photo('Barrels in a cellar', '2012', 'barrel'), photo('SS Leon', '1880', 'sailing ship')
        self.assertTrue(finder._fill_pair(barrel, line('barrels on a pier'), SHIP))
        self.assertFalse(finder._fill_pair(barrel, line('a wooden table'), SHIP))
        self.assertEqual(finder._fill_refusal(ship, SHIP, [1872]), '')                       # Another ship for a lost one...
        self.assertIn('another', finder._fill_refusal(photo('SS Leon', '1880'), SHIP, [1872]))  # ...only from a search for such ships.
        self.assertFalse(finder._fill_pair(barrel, line('barrels on a pier'), SHIP, True))   # A stranger beside them never plays the crew.

    def test_a_first_name_is_not_asked_for_alone(self):
        asked = archive.query_for(line('1872, a woman on a deck', 'Sarah brings the little one along.'), SHIP)
        self.assertNotIn('Sarah', asked)


class TheTurn(unittest.TestCase):
    """The end of the story is not shown before it happens, though it is all one day."""
    EAST = {'title': 'The Eastland', 'topic': 'The passenger ship Eastland rolls over in 1915.', 'wiki_title': 'SS Eastland', 'era': 'July 1915', 'region': 'Chicago', 'story': True,
            'genre': 'fear', 'people': []}

    def test_not_before_and_not_after(self):
        said = ["It's a Saturday morning in July.", 'Thousands of people walk down to the river.', "The ship's called the Eastland, and she's tied up at the dock.",
                'She leans a little.', 'And then she rolls over onto her side.', 'Men stand on the hull.']
        lines = [read_line(index, {'line': text, 'picture': '', 'when': 'July 1915'}, self.EAST) for index, text in enumerate(said)]
        plan = {**self.EAST, 'turns_at': archive.turning_line(lines)}
        self.assertEqual(plan['turns_at'], 4)
        own = lambda title: photo(title, '1915', tier='own')  # noqa: E731
        fallen, whole, plain = own('Photograph of The Eastland (upside down) on Chicago River'), own('Photograph of The Eastland (upright) at port'), own('S.S. Eastland')
        self.assertEqual([archive.too_early(fallen, line, plan, [1915]) for line in lines], [True] * 4 + [False] * 2)
        self.assertEqual([archive.too_early(whole, line, plan, [1915]) for line in lines], [False] * 4 + [True] * 2)
        self.assertFalse(any(archive.too_early(plain, line, plan, [1915]) for line in lines))
        self.assertIsNone(archive.turning_line(lines[:4]))


class RoomsOfToday(unittest.TestCase):
    def test_a_colour_photo_of_a_room_without_an_old_date_stays_out_of_an_old_story(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._refused = {}
        room = lambda key, of, year, grey: (types.SimpleNamespace(key=key, year=year, extra={'of': of, 'tier': 'neighbour'}), {'grayscale': grey})  # noqa: E731
        ready = [room('bag', 'staircase', None, False), room('grey', 'staircase', None, True), room('old', 'parlour', 1890, False), room('new', 'courtroom', 2015, False),
                 room('barrel', 'barrel', None, False)]
        kept = lambda years: [candidate.key for candidate, _ in finder._no_room_of_today(ready, years)]  # noqa: E731
        self.assertEqual(kept([1892]), ['grey', 'old', 'barrel'])
        self.assertEqual(len(kept([2009])), 5)
        self.assertEqual(finder._refused['bag'], 'a room of today in an old story')
        book = archive.Candidate(source='commons', key='book', title='File:Log Book from Inside Cabin of the Keynot Peak.jpg', page_url='b', file_url='b', fetch_url='b')
        book.extra['of'] = 'logbook'
        self.assertEqual(finder._no_room_of_today([(book, {'grayscale': False})], [1872]), [])   # Hikers' visitors' book.
        book.year = 1868
        self.assertEqual(len(finder._no_room_of_today([(book, {'grayscale': False})], [1872])), 1)

    def test_an_advertisement_is_not_the_thing(self):
        self.assertTrue(kinds.NOT_IT.search('Plumb hatchet advertisement, The Carpenter, December 1926'))
        self.assertIsNone(kinds.NOT_IT.search('Hatchet head, 1890'))
        self.assertTrue(kinds.NOT_IT.search('Brown Leather Wallet with Embroidered Decoration'))   # A lady's purse, in a sergeant's pocket.
        self.assertEqual(kinds.kinds_in('1927, a family gravestone in a cemetery'), ['cemetery'])
        self.assertTrue(kinds.in_time('Gravestones', 'cemetery', None, [1892]))


class MovingFilm(unittest.TestCase):
    def like(self, table, faces=()):
        films = oldfilm.OldFilm.__new__(oldfilm.OldFilm)
        here = Path(__file__)
        films.by_sight = lambda want, nobody, seconds: [{'id': f'f{number}', 'thumb': str(here)} for number in range(len(table) - 1)]
        films.matcher = lambda: types.SimpleNamespace(logits=lambda pictures, texts: np.array(table))
        with unittest.mock.patch.object(oldfilm, 'has_face', lambda thumb: bool(faces)):
            return [clip['id'] for clip in films.like('1872, a ship in a storm', here, 'sailing ship')]

    def test_film_for_a_photo_of_the_same_kind(self):
        photo_row = [-2.0, -3.0, -11.0]
        self.assertEqual(self.like([photo_row, [-1.0, -3.5, -11.0], [-0.5, -9.0, -11.0], [-6.0, -3.0, -11.0], [-1.5, -3.2, -11.0]]), ['f0', 'f3'])
        self.assertEqual(self.like([[2.0, 1.0, -11.0], [-1.0, -3.5, -11.0]]), [])     # The photo shows it far better: it stays.
        self.assertEqual(self.like([photo_row, [-1.0, -3.5, -11.0]], faces=(1,)), [])  # Nobody's face.

    def test_where_the_plane_is(self):
        self.assertEqual(oldfilm.plane_where([-1, -6, -5, -7]), 'air')
        self.assertEqual(oldfilm.plane_where([-6, -5, -1, -7]), 'ground')
        self.assertEqual(oldfilm.plane_where([-6, -5, -7, -1]), 'engine')
        self.assertEqual(oldfilm.plane_where([-2, -2.5, -7, -9]), '')     # Not sure.
        self.assertEqual(oldfilm.plane_where([-9, -12, -12, -12]), '')    # Nothing of the kind.

    def shot(self, start, end, **more):
        return {'kind': 'picture', 'line': 0, 'start': start, 'end': end, 'file': 'a.jpg', 'real': {'type': 'B-24'}, **more}

    def test_film_takes_the_place_of_the_still(self):
        take = {0: {'file': 'film.mp4', 'duration': 18.0}}
        whole = cutplan.film_takes([self.shot(0.0, 6.0)], take)
        self.assertEqual([(shot['kind'], shot['start'], shot['end']) for shot in whole], [('clip', 0.0, 6.0)])
        long = cutplan.film_takes([self.shot(0.0, 14.0)], take)
        self.assertEqual([shot['kind'] for shot in long], ['clip', 'picture'])
        self.assertEqual((long[0]['start'], long[0]['end'], long[1]['end']), (0.0, long[1]['start'], 14.0))
        self.assertGreaterEqual(min(shot['end'] - shot['start'] for shot in long), cutplan.TAKE_LEAST)

    def test_what_is_done_is_seen_done(self):
        take = {0: {'file': 'door.mp4', 'duration': 3.7, 'act': True, 'then': [{'file': 'chutes.mp4', 'duration': 11.2}]}}
        got = cutplan.film_takes([self.shot(0.0, 8.0), self.shot(8.0, 12.0)], take)
        self.assertEqual([(shot['kind'], shot['file']) for shot in got], [('clip', 'door.mp4'), ('clip', 'chutes.mp4'), ('picture', 'a.jpg')])
        self.assertEqual((got[0]['start'], got[1]['end'], got[2]['end']), (0.0, 8.0, 12.0))   # Once: what follows has the line's own picture.
        self.assertFalse(any('real' in shot for shot in got[:2]))
        self.assertIn('real', got[2])
        man = {**self.shot(0.0, 8.0), 'real': {'is_person': True}}
        self.assertEqual(cutplan.film_takes([man], take), [man])

    def test_after_a_face_the_film_goes_on(self):
        face = {'kind': 'picture', 'line': 0, 'start': 4.0, 'end': 6.0, 'file': 'face.jpg', 'real': {'person': 'Toner'}}
        got = cutplan.film_takes([self.shot(0.0, 4.0), face, self.shot(6.0, 10.0)], {0: {'file': 'film.mp4', 'duration': 18.0}})
        self.assertEqual([shot['kind'] for shot in got], ['clip', 'picture', 'clip'])
        self.assertAlmostEqual(got[2]['skip'] - got[0]['skip'], 4.0, places=2)

    def test_the_planes_own_photo_stays(self):
        own = {**self.shot(0.0, 6.0), 'real': {'tier': 'own'}}
        self.assertEqual(cutplan.film_takes([own], {0: {'file': 'film.mp4', 'duration': 18.0}}), [own])
        short = cutplan.film_takes([self.shot(0.0, 6.0)], {0: {'file': 'film.mp4', 'duration': 1.0}})
        self.assertEqual([shot['kind'] for shot in short], ['picture'])

    def spoken(self, seconds):
        return [{'word': f'w{n}' + (',' if n % 5 == 4 else ''), 'start': n * .4, 'end': n * .4 + .3} for n in range(int(seconds / .4))]

    def test_a_portrait_that_stands_too_long_is_left_for_film_and_come_back_to(self):
        face = {'kind': 'picture', 'line': 0, 'start': 0.0, 'end': 14.0, 'file': 'face.jpg', 'real': {'is_person': True, 'kind': 'photo'}, 'move': 2, 'dissolve': .7}
        got = cutplan.cutaways([face], {0: {'file': 'film.mp4', 'duration': 6.0}}, self.spoken(14), spoken=14.0)
        self.assertEqual([shot['kind'] for shot in got], ['picture', 'clip', 'picture'])
        self.assertEqual((got[0]['start'], got[0]['end'], got[1]['end'], got[2]['end']), (0.0, got[1]['start'], got[2]['start'], 14.0))
        self.assertLessEqual(got[1]['end'] - got[1]['start'], 5.9)
        self.assertGreaterEqual(got[0]['end'], cutplan.AWAY_AFTER)
        self.assertNotIn('real', got[1])
        self.assertTrue(got[2]['callback'])      # The check knows the same photo is there again on purpose.
        self.assertEqual((got[0].get('dissolve'), got[2].get('dissolve')), (.7, None))
        whole = cutplan.cutaways([{**face, 'end': 9.0}], {0: {'file': 'film.mp4', 'duration': 20.0}}, self.spoken(9), spoken=9.0)
        self.assertEqual(whole[-1]['end'], 9.0)

    def test_what_is_never_left_for_film(self):
        face = {'kind': 'picture', 'line': 0, 'start': 0.0, 'end': 14.0, 'file': 'a.jpg', 'real': {'kind': 'photo'}}
        film = {0: {'file': 'film.mp4', 'duration': 6.0}}
        for change in ({'end': 7.5}, {'real': {'kind': 'document'}}, {'card': {}, 'kind': 'card'}, {'ending': True}):
            with self.subTest(change=change):
                shot = {**face, **change}
                self.assertEqual(cutplan.cutaways([shot], film, self.spoken(14), spoken=14.0), [shot])
        self.assertEqual(cutplan.cutaways([face], {}, self.spoken(14), spoken=14.0), [face])
        self.assertEqual(cutplan.cutaways([face], film, self.spoken(14), spoken=14.0, held=[(0.0, 14.0)]), [face])   # The held silence.

    def test_the_film_to_go_to_is_of_the_scene_around_the_portrait(self):
        words = ' '.join(['word'] * 25)
        chapter = {'segments': [{'lines': [words, 'He flew that night.'], 'pictures': ['a sergeant, 1943', '1943, a bomber in flight']}]}
        rows = [[{'line': words, 'picture': 'a sergeant, 1943'}, {'line': 'He flew.', 'picture': '1943, a bomber in flight'}]]
        asked = []
        films = types.SimpleNamespace(by_sight=lambda *a, **k: [], takes=lambda said, want, photo: asked.append((want, photo)) or [{'id': 'f1'}, {'id': 'f2'}],
                                      download=lambda clip: Path('x.mp4'))
        used = {'f1'}
        import autopilot
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: rows), unittest.mock.patch.object(autopilot.mixer, 'polished', lambda films, clip, path: path):
            find = lambda reals: autopilot.AutopilotService._film_away(reals, library=types.SimpleNamespace(films=lambda: films), chapter=chapter, used=used,  # noqa: E731
                                                                       lock=None, plan={'story': {'script': 'x'}})
            face, plane = {'kind': 'photo', 'is_person': True, 'file': 'face.jpg'}, {'kind': 'photo', 'type': 'B-24', 'file': 'plane.jpg'}
            got = find({0: face, 1: plane})
            self.assertEqual((list(got), got[0]['id'], asked), ([0], 'f2', [('1943, a bomber in flight', 'plane.jpg')]))   # Never a shot twice.
            self.assertEqual(find({0: {**face, 'more': [{'file': 'b.jpg'}]}, 1: plane}), {})   # It has a second view.
            self.assertEqual(find({0: face}), {})

    def test_a_painting_that_stands_too_long_is_left_for_film_too(self):
        dials = {'kind': 'picture', 'line': 0, 'start': 0.0, 'end': 14.0, 'file': 'dials.png', 'real': None}
        got = cutplan.cutaways([dials], {0: {'file': 'film.mp4', 'duration': 12.0}}, self.spoken(14), spoken=14.0)
        self.assertIn('clip', [shot['kind'] for shot in got])
        self.assertEqual((got[0]['start'], got[-1]['end']), (0.0, 14.0))
        self.assertTrue(all(one['end'] == two['start'] for one, two in zip(got, got[1:])))

    def test_what_only_lights_a_picture_is_not_what_it_is_of(self):
        import kinds
        for text, first in (('1960, Libya, two worn leather wallets lying side by side on a wooden field table under a lantern', None), ('an empty kitchen lit by one oil lamp', 'kitchen'),
                            ('a letter by candlelight', 'letter'), ('1900, an oil lamp burning on a table', 'lamp'), ('1872, a lantern on a wet deck', 'lamp')):
            self.assertEqual(next(iter(kinds.kinds_in(text)), None), first, text)

    def test_which_pictures_stand_too_long(self):
        lines = [{'start': 0.0, 'end': 9.0}, {'start': 9.2, 'end': 17.0}, {'start': 17.5, 'end': 20.0}]
        shot = {'kind': 'picture', 'line': 0, 'start': 0.0, 'end': 17.4, 'file': 'cockpit.jpg', 'real': {'kind': 'photo'}}
        rest = {'kind': 'picture', 'line': 2, 'start': 17.4, 'end': 20.0, 'file': 'b.jpg', 'real': None}
        # The second sentence had a photo that was shown before: it is said over the first one's, and film for it will do.
        self.assertEqual(cutplan.standing([shot, rest], lines, card=0.0, spoken=20.0), {0: {'last': 1, 'file': 'cockpit.jpg'}})
        for change in ({'end': 7.0}, {'kind': 'clip'}, {'ending': True}, {'card': {'text': 'x'}}, {'real': {'kind': 'document'}}):
            self.assertEqual(cutplan.standing([{**shot, **change}], lines, card=0.0, spoken=20.0), {}, change)

    def test_film_for_what_stands_too_long_and_nothing_else(self):
        import autopilot
        rows = [[{'line': 'He asks.', 'picture': 'a cockpit'}, {'line': 'How much Rip could hear.', 'picture': '1943, a bomber in flight'},
                 {'line': 'The dials glow.', 'picture': '1943, glowing dials'}, {'line': 'Dunes.', 'picture': 'dunes'}]]
        asked = []
        films = types.SimpleNamespace(by_sight=lambda *a, **k: [], takes=lambda said, want, photo: asked.append(('takes', want, photo)) or [{'id': 'f1', 'duration': 9.0}],
                                      like=lambda want, photo, kind='': asked.append(('like', want, photo, kind)) or [{'id': 'f2', 'duration': 9.0}], download=lambda clip: Path('x.mp4'))
        reals = {0: {'kind': 'photo', 'tier': 'own', 'file': 'cockpit.jpg'}, 1: {'kind': 'photo', 'type': 'B-24', 'file': 'plane.jpg'}, 3: {'kind': 'photo', 'of': 'dunes', 'file': 'dunes.jpg'}}
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: rows), unittest.mock.patch.object(autopilot.mixer, 'polished', lambda films, clip, path: path):
            find = lambda standing: autopilot.AutopilotService._film_away(reals, library=types.SimpleNamespace(films=lambda: films), chapter={}, used=set(),  # noqa: E731
                                                                          lock=None, plan={'story': {'script': 'x'}}, standing=standing)
            self.assertEqual({index: clip['id'] for index, clip in find({0: {'last': 1, 'file': 'cockpit.jpg'}}).items()}, {0: 'f1'})
            self.assertEqual(asked, [('takes', '1943, a bomber in flight', 'plane.jpg')])   # The sentence said over it, not the next best one.
            asked.clear()
            self.assertEqual({index: clip['id'] for index, clip in find({2: {'last': 2, 'file': 'dials.png'}}).items()}, {2: 'f2'})
            self.assertEqual(asked, [('like', '1943, glowing dials', 'dials.png', '')])     # As well as the painting shows it, or not at all.
            self.assertEqual(find({}), {})

    def test_a_photo_is_left_for_a_shot_long_enough_to_end_on_a_breath(self):
        # The best shot lasted 3.2 seconds, no pause of the sentence fitted it, and the portrait stood for twelve; 20 longer ones were behind it.
        import autopilot
        words = ' '.join(['word'] * 30)
        rows = [[{'line': words, 'picture': 'a sergeant, 1943'}, {'line': 'It is new.', 'picture': '1943, a bomber on the ground'}, {'line': 'He flew.', 'picture': '1943, a bomber in flight'}]]
        shelf = {'ground.jpg': [{'id': 'short', 'duration': 3.2}, {'id': 'cut', 'duration': 9.0, 'skip': 6.0}, {'id': 'long', 'duration': 12.1}, {'id': 'longer', 'duration': 16.0}],
                 'air.jpg': [{'id': 'air', 'duration': 8.0}]}
        films = types.SimpleNamespace(by_sight=lambda *a, **k: [], takes=lambda said, want, photo: shelf[photo], download=lambda clip: Path('x.mp4'))
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: rows), unittest.mock.patch.object(autopilot.mixer, 'polished', lambda films, clip, path: path):
            find = lambda used: autopilot.AutopilotService._film_away(  # noqa: E731
                {0: {'kind': 'photo', 'is_person': True, 'file': 'face.jpg'}, 1: {'kind': 'photo', 'type': 'B-24', 'file': 'ground.jpg'}, 2: {'kind': 'photo', 'type': 'B-24', 'file': 'air.jpg'}},
                library=types.SimpleNamespace(films=lambda: films), chapter={}, used=used, lock=None, plan={'story': {'script': 'x'}})[0]['id']
            self.assertEqual(find(set()), 'long')
            self.assertEqual(find({'long', 'longer'}), 'air')            # A long one of the scene further on, before a short one of this.
            self.assertEqual(find({'long', 'longer', 'air'}), 'short')   # Better than nothing.

    def test_the_real_library_answers_everything_the_edit_asks(self):
        # The app gets its films through footage.FootageMix, not from oldfilm.OldFilm itself. takes() and like() were only in the second, so in a real
        # video no photo was ever left for film, while every test that made its own stand-in passed.
        import inspect
        import re
        import autopilot
        import footage
        for step in (autopilot.AutopilotService._film_takes, autopilot.AutopilotService._film_away, autopilot.AutopilotService._film_cuts):
            for name in sorted(set(re.findall(r'\bfilms\.([a-z_]+)\(', inspect.getsource(step)))):
                for library in (footage.FootageMix, oldfilm.OldFilm):
                    self.assertTrue(callable(getattr(library, name, None)), f'{library.__name__}.{name}, asked by {step.__name__}')

        class Shelf:
            source, label = 'film', 'Old films'

            def by_sight(self, want, nobody=False, seconds=0.0):
                return []

            def takes(self, words, want, photo):
                return [{'id': 'flight', 'source': 'film', 'duration': 6.0}]

            def like(self, want, photo, kind=''):
                return [{'id': f'like {kind}', 'source': 'film', 'duration': 6.0}]

            def download(self, clip):
                return Path(f"{clip['id']}.mp4")
        words = ' '.join(['word'] * 25)
        rows = [[{'line': words, 'picture': 'a sergeant, 1943'}, {'line': 'He flew.', 'picture': '1943, a bomber in flight'}, {'line': 'A pier.', 'picture': 'a pier'}]]
        library, chapter, plan = footage.FootageMix([Shelf()]), {'segments': []}, {'story': {'script': 'x'}}
        face, plane = {'kind': 'photo', 'is_person': True, 'file': 'face.jpg'}, {'kind': 'photo', 'type': 'B-24', 'file': 'plane.jpg'}
        pier = {'kind': 'photo', 'of': 'piers', 'file': 'pier.jpg'}
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: rows):
            service = autopilot.AutopilotService
            taken = service._film_takes({1: plane, 2: pier}, library=library, chapter=chapter, used=set(), lock=None, plan=plan)
            away = service._film_away({0: face, 1: plane}, library=library, chapter=chapter, used=set(), lock=None, plan=plan)
        self.assertEqual({index: Path(shot['file']).name for index, shot in taken.items()}, {1: 'flight.mp4', 2: 'like piers.mp4'})
        self.assertEqual({index: Path(shot['file']).name for index, shot in away.items()}, {0: 'flight.mp4'})

    def test_men_who_jump_are_seen_to_jump(self):
        import autopilot
        import footage

        class Shelf:
            source, label = 'film', 'Old films'

            def by_sight(self, want, nobody=False, seconds=0.0):
                return []

            def acts(self, said):
                return [{'id': name, 'source': 'film', 'duration': seconds} for name, seconds in (('door', 3.7), ('chutes', 11.2), ('tail', 7.0))] if 'parachutes' in said else []

            takes = like = ships = lambda self, *asked: []

            def download(self, clip):
                return Path(f"{clip['id']}.mp4")
        jump = 'So the men go out of the plane one after another with their parachutes, and Rip goes with them into the dark.'
        rows = [[{'line': jump, 'picture': 'a bomber'}] * 4 + [{'line': 'He walked.', 'picture': 'dunes'}]]
        reals = {0: {'kind': 'photo', 'tier': 'own', 'file': 'own.jpg'}, 1: {'kind': 'photo', 'type': 'B-24', 'file': 'other.jpg'}, 2: {'kind': 'document', 'file': 'report.jpg'}}
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: rows):
            taken = autopilot.AutopilotService._film_takes(reals, library=footage.FootageMix([Shelf()]), chapter={'segments': []}, used=set(), lock=None,
                                                           plan={'story': {'script': 'x'}}, painted={3: 'p3.png', 4: 'p4.png'})
        self.assertEqual({index: [Path(shot['file']).name for shot in (row, *row.get('then', ()))] for index, row in taken.items()},
                         {1: ['door.mp4', 'chutes.mp4'], 3: ['tail.mp4']})   # As long as the sentence is, and never the same shot twice.

    def test_a_painted_plane_gives_way_to_film_of_the_real_kind(self):
        import autopilot
        import footage

        class Shelf:
            source, label, asked = 'film', 'Old films', []

            def by_sight(self, want, nobody=False, seconds=0.0):
                return []

            def takes(self, words, want, photo):
                self.asked.append(want)
                return [{'id': name, 'source': 'film', 'duration': 5.0, 'fit': {'fits': True, 'score': score}} for name, score in (('one', 4.0), ('two', 1.0), ('poor', -6.0))]

            def like(self, want, photo, kind=''):
                return []

            def download(self, clip):
                return Path(f"{clip['id']}.mp4")
        words, shelf = ' '.join(['word'] * 20), Shelf()
        rows = [[{'line': words, 'picture': 'April 1943, a single B-24 banking away, tiny against a huge sky'}, {'line': words, 'picture': '1943, inside a B-24 bomber, a wristwatch'},
                 {'line': words, 'picture': '1959, the wreck of the bomber, broken in two'}, {'line': words, 'picture': 'a lamp on a table'}, {'line': words, 'picture': 'a bomber over the sea'}]]
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: rows):
            taken = autopilot.AutopilotService._film_takes({4: {'kind': 'photo', 'tier': 'own', 'file': 'own.jpg'}}, library=footage.FootageMix([shelf]), chapter={'segments': []}, used=set(),
                                                           lock=None, plan={'story': {'script': 'x'}}, painted={0: 'p0.png', 1: 'p1.png', 2: 'p2.png', 3: 'p3.png'})
        self.assertEqual((list(taken), len(shelf.asked)), ([0], 1))   # Not the watch in it, not its wreck, not the lamp, and never the story's own photo.
        self.assertEqual([Path(shot['file']).name for shot in (taken[0], *taken[0]['then'])], ['one.mp4', 'two.mp4'])

    def test_a_painted_ship_gives_way_to_one_shot_of_a_real_one(self):
        import autopilot
        import footage

        class Shelf:
            source, label, asked = 'film', 'Old films', []

            def by_sight(self, want, nobody=False, seconds=0.0):
                return []

            def takes(self, words, want, photo):
                raise AssertionError('a ship is no plane')

            def ships(self, want):
                self.asked.append(want)
                good = 0.6 if 'steamship' in want else -2.6
                return [{'id': name, 'source': 'film', 'duration': 5.0, 'fit': {'fits': True, 'score': score}} for name, score in ((f'steamer{len(self.asked)}', good), ('second', good - .1))]

            def download(self, clip):
                return Path(f"{clip['id']}.mp4")
        words, shelf = ' '.join(['word'] * 20), Shelf()
        wants = ['July 1909, a steamship at sea seen from afar', '1909, a schooner alone at dusk', '1909, the wheelhouse of a steamship at night', '1909, the wreck of the steamship', '1909, a lifeboat beside the ship']
        with unittest.mock.patch.object(autopilot, 'picture_lines', lambda chapters: [[{'line': words, 'picture': want} for want in wants]]):
            taken = autopilot.AutopilotService._film_takes({}, library=footage.FootageMix([shelf]), chapter={'segments': []}, used=set(), lock=None,
                                                           plan={'story': {'script': 'x'}}, painted={index: f'p{index}.png' for index in range(len(wants))})
        self.assertEqual((list(taken), shelf.asked), ([0], wants[:2]))   # The schooner stays painted: no film shows one. Aboard, wrecks and boats are not asked.
        self.assertEqual((taken[0]['id'], taken[0].get('then')), ('steamer1', None))

    def test_only_a_shot_of_a_ship_is_a_ship(self):
        film = oldfilm.OldFilm.__new__(oldfilm.OldFilm)
        clips = [{'id': name, 'thumb': str(Path(__file__))} for name in ('steamer', 'waves', 'far')]
        film.by_sight = lambda want, nobody=False, seconds=0.0: clips
        film.matcher = lambda: types.SimpleNamespace(logits=lambda pictures, texts: [[0.3, -3.2, -6.5], [1.6, -6.2, -2.0], [1.0, -4.0, -6.0]])
        with unittest.mock.patch.object(oldfilm, 'has_face', lambda thumb: False):
            self.assertEqual([clip['id'] for clip in film.ships('1909, a steamship at sea')], ['far', 'steamer'])

    def test_film_covers_a_painted_shot_from_end_to_end(self):
        painted = {**self.shot(0.0, 9.0), 'dissolve': .7}
        painted.pop('real')
        take = {0: {'file': 'a.mp4', 'duration': 5.1, 'painted': True, 'then': [{'file': 'b.mp4', 'duration': 6.0}]}}
        got = cutplan.film_takes([painted], take)
        self.assertEqual([(shot['kind'], shot['file']) for shot in got], [('clip', 'a.mp4'), ('clip', 'b.mp4')])
        self.assertEqual((got[0]['start'], got[0]['end'], got[-1]['end']), (0.0, got[1]['start'], 9.0))
        self.assertEqual([shot.get('dissolve') for shot in got], [.7, None])
        rest = cutplan.film_takes([painted], {0: {'file': 'a.mp4', 'duration': 7.6, 'painted': True}})
        self.assertEqual([shot['kind'] for shot in rest], ['clip', 'picture'])
        self.assertGreaterEqual(rest[1]['end'] - rest[1]['start'], cutplan.TAKE_LEAST - .04)       # No flash of the painting.
        self.assertEqual(cutplan.film_takes([{**self.shot(0.0, 9.0)}], {})[0]['kind'], 'picture')

    def test_night_does_not_flicker(self):
        class Film:
            def frame(self, at):
                return np.full((108, 192, 3), 120 if at < 1 else 150, np.uint8)

            def close(self):
                self.closed = True

        film = Film()
        night = scene_look.NightFilm(film)
        first, later = night.frame(0.0), night.frame(2.0)
        self.assertLess(first.mean(), 80)
        self.assertGreater(first[..., 0].mean(), first[..., 2].mean())   # Blue, not brown.
        self.assertLess(abs(float(later.mean()) - float(first.mean())), 30)
        self.assertGreater(later.mean(), first.mean())                   # A lighter cloud is lighter: it is not set anew for every picture.
        night.close()
        self.assertTrue(film.closed)

    def test_the_light_is_that_of_the_whole_shot_and_not_of_its_first_cloud(self):
        """29 December 2026: a bomber flew out of a white cloud, and the rest of its shot was nearly black (mean 32)."""
        import presenter

        class Film:
            closed = 0

            def frame(self, at):
                return np.full((108, 192, 3), 230 if at < 0.4 else 110, np.uint8)

            def close(self):
                Film.closed += 1

        ahead = presenter._glimpses(Film(), 6.0)
        self.assertEqual((len(ahead), Film.closed), (6, 1))

        def later(*more):
            night = scene_look.NightFilm(Film(), *more)
            night.frame(0.0)
            return night.frame(3.0).mean()
        dark, right = later(), later(ahead)
        self.assertGreater(right, dark + 8)
        self.assertGreater(right, 38)
        broken = unittest.mock.Mock()
        broken.frame.side_effect = RuntimeError('no such file')
        self.assertEqual(presenter._glimpses(broken, 6.0), [])   # The first picture will do, as before.
        broken.close.assert_called_once()


class Thumbnails(unittest.TestCase):
    """A told story's thumbnail is one of its real photos, whole, with the subject beside the words and not behind them."""

    def test_what_the_story_is_about(self):
        ship = [{'segments': [{'pictures': ['1872, a two-masted sailing ship', 'a sailing ship at anchor', 'a barrel on a pier']}]}]
        self.assertEqual(thumbs.story_subject(ship), 'sailing ship')
        self.assertEqual(thumbs.story_subject(ship, [{'type': 'Consolidated B-24 Liberator'}]), 'B-24 Liberator flying')
        self.assertEqual(thumbs.story_subject([]), '')

    def test_a_face_is_looked_for_in_a_real_photo_too(self):
        source, asked = thumbs.Source(Image.new('RGB', (64, 64)), 'archive'), []
        with unittest.mock.patch.object(thumbs, 'faces', lambda picture: asked.append(1) or [(0, 0, 9, 9, 1.0)]):
            self.assertTrue(thumbs._faces_of(source))
        self.assertEqual(asked, [1])   # It was not: a whole crew stood under "80 MILES ON".

    def test_night_only_for_words_of_the_night(self):
        day = thumbs.Source(Image.new('RGB', (320, 180), (190, 190, 180)), 'archive', record={'kind': 'photo'})
        self.assertIs(thumbs.by_night(day, {'text': '80 MILES ON'}), day)
        dark = thumbs.by_night(day, {'text': '12 PAST MIDNIGHT'})
        self.assertLess(np.asarray(dark.image).mean(), 110)
        page = thumbs.Source(day.image, 'archive', record={'kind': 'document'})
        self.assertIs(thumbs.by_night(page, {'text': '12 PAST MIDNIGHT'}), page)

    def test_the_whole_thing_leads_before_a_part_of_it(self):
        def made(behind):
            picture = Image.fromarray(np.full((720, 1280, 3), 90, np.uint8))
            source = thumbs.Source(picture, 'archive', clip_id=f'p{behind}', seen={'faces': [], 'framed': True, 'behind': behind})
            return thumbs.Composite(picture, np.zeros((720, 1280), np.uint8), (0, 0, 9, 9), None, {'style': 'clue', 'text': '12 PAST MIDNIGHT'},
                                    'picture', source, checks={'passed': True, 'contrast': 12, 'cap_small': 18}, notes={'genre': 'fear'})
        rows = [made(3.4), made(0.0), made(40.0)]
        thumbs.score(rows)
        self.assertGreater(rows[1].score, rows[0].score + 0.3)
        self.assertGreater(rows[2].score, rows[1].score - 0.5)   # Behind, never thrown out.

    def test_the_grain_of_an_old_photo_is_not_stretched(self):
        rng = np.random.default_rng(5)
        flat = np.full((540, 960), 150, np.float32); flat[:, 480:] = 40
        grainy = np.uint8(np.clip(flat + rng.normal(0, 9, flat.shape), 0, 255))
        out = scene_look.moonlit(np.dstack([grainy] * 3)).astype(float) @ [0.114, 0.587, 0.299]
        self.assertLess(out[100:440, 60:420].std(axis=1).mean(), 9)   # Along a row: the sky is darker at its top on purpose.
        self.assertGreater(out[100:440, 60:420].mean() - out[100:440, 540:900].mean(), 80)
        sharp = np.uint8(flat); sharp[300:303, 540:900] = 85   # The light along a dark wing, three pixels of it, in a photo with no grain.
        out = scene_look.moonlit(np.dstack([sharp] * 3)).astype(float) @ [0.114, 0.587, 0.299]
        self.assertGreater(out[301, 560:880].mean() - out[330:340, 560:880].mean(), 25)

    def test_the_white_lines_of_a_sharpened_scan_do_not_glow(self):
        # "12 PAST MIDNIGHT" stood over a bomber drawn in glowing outlines, like a negative.
        rng = np.random.default_rng(7)
        flat = np.full((540, 960), 150, np.float32); flat[200:340, 300:800] = 40   # A dark wing against a light field...
        flat[240:300, 500:560] = 200                                              # ...with a star on it...
        flat[196:200, 296:804] = 250; flat[340:344, 296:804] = 250                # ...and the white line the sharpening left along it.
        scan = np.uint8(np.clip(flat + rng.normal(0, 16, flat.shape), 0, 255))
        out = scene_look.moonlit(np.dstack([scan] * 3)).astype(float) @ [0.114, 0.587, 0.299]
        field, line, star, wing = out[100:180, 350:750].mean(), out[196:200, 350:750].mean(), out[255:285, 515:545].mean(), out[215:235, 350:480].mean()
        self.assertLess(line, field + 12)
        self.assertGreater(star, wing + 60)
        self.assertGreater(field, wing + 60)

    def test_a_night_thumbnail_is_moonlit_and_passes_as_lit(self):
        # Every real photo of the bomber was turned down under "12 PAST MIDNIGHT": in the video's even dark nothing in it was lit.
        rng = np.random.default_rng(3)
        sky = cv2.GaussianBlur(rng.uniform(0, 255, (675, 1200)).astype(np.float32), (0, 0), 40)
        sky = np.uint8(np.interp(sky, (sky.min(), sky.max()), (120, 245)))
        cv2.rectangle(sky, (700, 300), (1080, 360), 35, -1)   # The plane, dark against the clouds.
        cv2.rectangle(sky, (1030, 220), (1070, 330), 35, -1)
        day = thumbs.Source(Image.fromarray(np.dstack([sky] * 3)), 'archive', pre=0.5, seen={'faces': [], 'framed': True})
        dark = np.asarray(thumbs.by_night(day, {'text': '12 PAST MIDNIGHT'}).image).astype(float)
        grey = dark @ [0.299, 0.587, 0.114]
        self.assertLess(grey[310:350, 720:1020].mean(), 30)
        self.assertGreater(np.percentile(grey, 95), 120)
        self.assertLess(grey.mean(), 110)
        self.assertGreater(dark[..., 2].mean(), 1.2 * dark[..., 0].mean(), 'moonlight is blue')

    def test_the_whole_thing_beside_the_words(self):
        """The model is a stand-in that sees one white square: the cut has it whole, in the free part."""
        big = np.full((900, 1600, 3), 40, np.uint8)
        big[300:420, 500:700] = 255
        small = thumbs.Source(Image.fromarray(big), 'archive', clip_id='a', record={'kind': 'photo'})

        def logits(sources, texts, matcher):
            white = [float((np.asarray(source.image.convert('L')) > 200).mean()) for source in sources]
            return np.array([[-9.0 if 'sign' in text or 'close-up' in text else -7.8 + min(7.0, 60 * share) for text in texts] for share in white])

        with unittest.mock.patch.object(thumbs, '_logits', logits):
            got = thumbs.story_reals([small], [{'text': 'NOBODY CAME', 'scene': 'a square'}], object(), 'square')
        image = np.asarray(got[0][0].image.convert('L')) > 200
        columns = np.flatnonzero(image.any(axis=0)) / image.shape[1]
        self.assertGreater(columns.min(), 0.40)
        self.assertLess(columns.max(), 0.99)
        self.assertAlmostEqual(thumbs.best_crop(got[0][0], thumbs.SIZE, (0.05, 0.1, 0.5, 0.8))['scale'], thumbs.SIZE[0] / got[0][0].image.width, delta=0.02)   # Not cut again.

    def test_no_photo_of_something_else(self):
        """Bombers above the clouds under "TOES POINTING NORTH", and under a man who walks through the desert."""
        photo = thumbs.Source(Image.fromarray(np.full((900, 1600, 3), 90, np.uint8)), 'archive', clip_id='a', record={'kind': 'photo'})
        ideas = [{'text': 'TOES POINTING NORTH', 'scene': 'a pair of boots'}, {'text': '80 MILES ON FOOT', 'scene': 'one airman on a dune'}, {'text': 'ONE BOMBER', 'scene': 'a bomber'}]

        def logits(sources, texts, matcher):
            return np.array([[-3.0 if 'bomber' in text or 'airman' in text else -14.0 for text in texts] for _ in sources])

        with unittest.mock.patch.object(thumbs, '_logits', logits):
            got = thumbs.story_reals([photo], ideas, object(), '')
        self.assertEqual([len(rows) for rows in got], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
