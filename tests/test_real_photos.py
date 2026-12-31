"""Real photos the app finds by itself (archive.py, 2026-12-23): places that do not age, the walk through Commons
categories when its search is busy, small photos made ready for the screen, the fill by looks, Pixabay as the last
fill, the picture safety check on empty scenes, and the counts (real_share, photo_supply). Offline: fakes only."""
from __future__ import annotations

import io
import json
from pathlib import Path
import re
import tempfile
import types
import unittest
import urllib.parse

import numpy as np
from PIL import Image

import archive
from archive import ArchiveFinder, Candidate, CommonsSource, Line, PixabayPhotos, Polite, RateLimited

PLAN = {'title': 'The dark light on Rona', 'topic': 'The Rona Isles Lighthouse keepers', 'niche': 'unsolved mysteries',
        'wiki_title': 'Rona Isles Lighthouse', 'era': 'December 1900', 'region': 'Rona Isles, Outer Skerries, Scotland',
        'genre': 'fear', 'people': [{'name': 'Tom Baird', 'role': 'subject', 'living': 'no'}]}
YEARS = [1900]


def photo(title, *, tier='own', year=2012, width=640, height=480, wide=500, description='', categories=(), kind='photo',
          source='commons', tags=(), **extra) -> Candidate:
    url = f'https://upload.wikimedia.org/wikipedia/commons/a/ab/{title.replace(" ", "_")}.jpg'
    return Candidate(source=source, key=url, title=f'File:{title}.jpg', page_url=f'https://commons.wikimedia.org/wiki/{title}',
                     file_url=url, fetch_url=url, width=width, height=height, mime='image/jpeg', licence='CC BY-SA 2.0',
                     author='A Walker', year=year, description=description, categories=list(categories), tags=list(tags),
                     extra={'tier': tier, 'kind': kind, 'fetch_width': wide, **extra})


def lines_of(*rows, plan=None) -> list[Line]:
    return [archive.read_line(index, row if isinstance(row, dict) else {'line': row, 'picture': row}, plan or PLAN)
            for index, row in enumerate(rows)]


def noise(seed: int, size=(500, 375)) -> Image.Image:
    small = (np.random.RandomState(seed).rand(9, 9, 3) * 255).astype('uint8')
    return Image.fromarray(small).resize(size, Image.Resampling.NEAREST)


def jpeg(picture) -> bytes:
    out = io.BytesIO()
    picture.save(out, 'JPEG', quality=92)
    return out.getvalue()


class Looks:
    """SigLIP stand-in: every picture is safe and empty; look(text) is every picture's logit for a description."""

    def __init__(self, look=lambda text: -2.0, landmark=-9.0):
        self.look, self.landmark = look, landmark

    def logits(self, pictures, texts):
        def value(text):
            if text == f'a photo of a {archive.story_landmark(PLAN)}':
                return self.landmark
            if text in archive.UNSAFE_LABELS:
                return -12.0
            if text in archive.PERSON_LABELS:
                return -14.0
            if text in [asked for _, asked, _ in archive.MODERN_SEEN] and self.look(text) == self.look('?'):
                return -12.0   # Nothing modern in it, unless a test's own look() speaks of it.
            if text in (*archive.SAFE_LABELS, *archive.SCENE_LABELS, *archive.NO_PERSON_LABELS):
                return -4.0
            return self.look(text)
        return np.array([[value(text) for text in texts] for _ in pictures], np.float64).reshape(len(pictures), len(texts))


class PlacesDoNotAge(unittest.TestCase):
    def test_a_modern_photo_of_the_storys_own_place_is_timeless(self):
        self.assertTrue(archive.timeless(photo('Rona Isles, cliffs near the landing stage')))

    def test_people_events_and_papers_keep_the_date_rule(self):
        for own in (photo('Rona Isles, the relief crew'), photo('Rona Isles, visitors at the chapel'),
                    photo('Rona Isles, centenary ceremony'), photo('Rona Isles paper', kind='newspaper'),
                    photo('Rona Isles letter', kind='document'), photo('Rona Isles, replica of the station')):
            self.assertFalse(archive.timeless(own), own.title)
        for tier in ('neighbour', 'named', 'stock', ''):
            self.assertFalse(archive.timeless(photo('Rona Isles, cliffs', tier=tier)), tier)

    def test_a_modern_thing_in_the_title_is_not_shown_in_an_old_story(self):
        helipad = photo('Rona Isles, helipad below the lighthouse')
        self.assertEqual(archive.modern_sight(helipad, PLAN), 'helipad')
        self.assertEqual(archive.modern_sight(helipad, {**PLAN, 'era': '2004', 'topic': 'Rona rescue, 2004'}), '')

    def test_a_modern_photo_never_gets_the_storys_year(self):
        finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=None)
        modern = finder._facts(photo('Rona Isles, cliffs', year=2012), YEARS, {})
        undated = finder._facts(photo('Rona Isles, cliffs', year=None), YEARS, {})
        period = finder._facts(photo('Rona Isles, cliffs', year=1899), YEARS, {})
        self.assertEqual([modern['label_year'], undated['label_year'], period['label_year']], [None, None, 1899])
        self.assertEqual([modern['of_the_time'], undated['of_the_time'], period['of_the_time']], [False, False, True])


class OtherLandmarks(unittest.TestCase):
    def test_another_lighthouse_castle_or_ship_is_refused(self):
        for title in ('Skerry Head Lighthouse', 'Dun Castle from the shore', 'MV Hebrides at the pier'):
            self.assertTrue(archive.other_landmark(photo(title, tier='neighbour'), PLAN), title)
        self.assertTrue(archive.other_landmark(photo('Looking west', tier='neighbour', category='Skerry Lighthouse'), PLAN))

    def test_the_storys_own_and_plain_coast_are_not(self):
        self.assertEqual(archive.other_landmark(photo('Rona Isles Lighthouse', tier='neighbour'), PLAN), '')
        self.assertEqual(archive.other_landmark(photo('Waves in the inlet', tier='neighbour'), PLAN), '')

    def test_a_grave_of_another_faith_is_not_the_familys(self):
        grave = photo('Diespeck J\u00fcdischer Friedhof 006', tier='neighbour', category='19th-century gravestones')
        self.assertIn('a faith', archive.other_landmark(grave, PLAN))
        self.assertEqual(archive.other_landmark(photo('Old gravestones at dusk', tier='neighbour'), PLAN), '')
        line = lines_of({'line': 'They bury him in the Jewish cemetery.', 'picture': 'an old Jewish cemetery'})[0]
        self.assertNotIn('a faith', archive.other_landmark(grave, PLAN, line))

    def test_every_story_asks_whether_a_room_is_of_today(self):
        # The rule stood among the desert's rules: a hall with a red handbag was shown in the Borden house of 1892 (28 December 2026).
        plan = {**PLAN, 'era': 'August 1892', 'topic': 'A murder in a wooden house, 1892'}
        stair = photo('Square turned staircase design', year=2014, tier='neighbour', of='staircase', width=2400, height=1800, wide=1280)
        lines = lines_of({'line': 'She calls up the stairs.', 'picture': '1892, a narrow wooden staircase in a house'}, plan=plan)
        kept = {'picture': noise(3), 'grayscale': False, 'safety': {'person': False, 'safe': True}, 'hash': 3, 'path': 'x.jpg'}
        for looks, why in ((lambda text: -12.0 if text in archive.NOTICE_LABELS else 1.0, 'a room of today in an old story'),
                           (lambda text: 1.0 if text in archive.NOTICE_LABELS else -12.0, "a museum's notice more than the thing itself")):
            finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=Looks(looks))
            finder._years = [1892]
            chosen: dict = {}
            finder.fill(plan, lines, [stair], {stair.key: kept}, chosen, {}, {})
            self.assertEqual(chosen, {})
            self.assertEqual(finder._refused[stair.key], why)

    def test_a_house_of_the_story_is_no_map_and_its_own(self):
        # "She buys a big house and calls it Maplecroft" got the murder house, though a photo of Maplecroft was found (28 December 2026).
        plan = {**PLAN, 'wiki_title': 'Lizzie Borden', 'topic': 'Lizzie Borden, 1892', 'region': 'Fall River, Massachusetts'}
        house = photo("'Maplecroft'...Lizzie Borden home after the murders", source='openverse', tier='', kind='')
        self.assertEqual(archive.kind_of(house), 'photo')
        self.assertEqual([archive.kind_of(photo(title, kind='')) for title in ('Old map1 of Fall River', 'Toner Diary1', 'Maple trees', 'A letterbox')],
                         ['map', 'document', 'photo', 'photo'])
        self.assertTrue(archive.own_elsewhere(house, plan, 'She buys a big house up on the hill and calls it Maplecroft.'))
        self.assertFalse(archive.own_elsewhere(house, plan, 'She moves to another house.'))
        self.assertFalse(archive.own_elsewhere(photo('Maplecroft Farm', source='openverse', tier=''), plan, 'She calls it Maplecroft.'))

    def test_a_home_named_after_someone_is_not_their_portrait(self):
        plan = {**PLAN, 'wiki_title': 'Lizzie Borden', 'topic': 'Lizzie Borden, 1892', 'people': [{'name': 'Lizzie Borden', 'role': 'subject', 'living': 'no'},
                                                                                              {'name': 'Mary Holt', 'role': 'witness', 'living': 'yes'}]}
        line = lines_of({'line': 'She buys a big house and calls it Maplecroft.', 'picture': 'a large house'}, plan=plan)[0]
        home, face = photo('Maplecroft, Lizzie Borden home after the murders', kind=''), photo('Lizzie Borden 1890', kind='')
        self.assertEqual((archive.story_face(home, plan), archive.line_people(line, home, plan)), (False, []))
        self.assertTrue(archive.story_face(face, plan))
        self.assertEqual([row['name'] for row in archive.line_people(line, face, plan)], ['Lizzie Borden'])
        self.assertTrue(archive.story_face(photo('Lizzie Borden at home', kind=''), plan))
        self.assertEqual([row['name'] for row in archive.line_people(line, photo('Mary Holt home in Fall River', kind=''), plan)], ['Mary Holt'])   # Alive: protected.
        grave = photo('Grave of Lizzie Borden', kind='')
        self.assertFalse(archive.story_face(grave, plan))
        self.assertEqual([row['name'] for row in archive.line_people(line, grave, plan)], ['Lizzie Borden'])   # Still a victim's: no horror text on it.
        self.assertTrue(archive.private_person(home, line, True, 'photo', shown=archive.line_people(line, home, plan)))   # A visitor in front of it.
        self.assertFalse(archive.private_person(home, line, False, 'photo', shown=archive.line_people(line, home, plan)))

    def test_one_that_looks_like_the_landmark_is_dropped_whatever_its_title_says(self):
        class Seen(Looks):
            def logits(self, pictures, texts):
                return np.full((len(pictures), len(texts)), 2.0)
        finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=Seen())
        ready = [(photo('Evening light', tier='neighbour'), {'picture': noise(1)}), (photo('Rona Isles'), {'picture': noise(2)})]
        self.assertEqual([row[0].title for row in finder._not_another(ready, PLAN)], ['File:Rona Isles.jpg'])


class SmallPhotos(unittest.TestCase):
    def test_a_small_photo_is_only_for_the_storys_own_place(self):
        self.assertEqual(archive.resolution_score(photo('own'))[1], '')
        self.assertEqual(archive.resolution_score(photo('own', height=428))[1], '')   # The landing stairs: 640x428.
        self.assertIn('too small', archive.resolution_score(photo('own', width=400, height=280))[1])
        for tier in ('neighbour', 'named', ''):
            self.assertIn('too small', archive.resolution_score(photo('other', tier=tier))[1])

    def test_only_standard_thumbnails_and_never_an_original(self):
        file = 'https://upload.wikimedia.org/wikipedia/commons/a/ab/Rona.jpg'
        for width, step in ((640, 500), (480, 330), (1200, 960), (1281, 1280), (6000, 1920)):
            address, wide = archive.standard_thumb(file, file, width)
            self.assertEqual(wide, step)
            self.assertTrue(address.startswith('https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ab/Rona.jpg/'), address)
            self.assertTrue(address.endswith(f'/{step}px-Rona.jpg'), address)
        tiny = archive.commons_candidate({'title': 'File:Tiny.gif', 'imageinfo': [{
            'url': file.replace('.jpg', '.gif'), 'width': 300, 'height': 300, 'mime': 'image/gif',
            'extmetadata': {'LicenseShortName': {'value': 'Public domain'}}}]})
        self.assertFalse(archive.gate(tiny)[0])

    def test_a_sea_chart_is_a_map(self):
        chart = photo('Admiralty Chart No 3331 Rona Isles, Published 1903', width=11245, height=8221, kind=None)
        self.assertEqual((archive.kind_of(chart), archive.gate(chart)[1]), ('map', ''))
        self.assertIn('diagram', archive.gate(photo('Chart of keepers per year', kind=None))[1])

    def test_a_lying_photo_is_cropped_to_155_enlarged_and_its_size_kept(self):
        framed, info = archive.frame_picture(noise(3, (500, 375)))
        self.assertAlmostEqual(framed.width / framed.height, 1.55, places=1)
        self.assertEqual(framed.width, 1920)
        self.assertEqual((info['from_size'], info['cropped'], info['upscaled']), ([500, 375], True, True))
        self.assertLessEqual(info['enlarged'], archive.MAX_ENLARGE)

    def test_a_tall_photo_people_and_pages_are_never_cropped(self):
        for picture, crop in ((noise(4, (330, 440)), True), (noise(4, (500, 375)), False)):
            framed, info = archive.frame_picture(picture, crop=crop)
            self.assertFalse(info['cropped'])
            self.assertAlmostEqual(framed.width / framed.height, picture.width / picture.height, places=1)

    def test_a_big_wide_photo_is_left_as_it_is(self):
        picture = noise(5, (1920, 1200))
        self.assertIs(archive.frame_picture(picture)[0], picture)


class Safety(unittest.TestCase):
    """The rule of one crop. Measured with SigLIP on real pictures (2026-12-23): the 16 harmless ones a person looked at
    all pass (15 were refused before); of 21 real body photos the same 20 are refused as before."""

    def test_empty_scenes_pass(self):
        self.assertTrue(archive.safe_verdict(-9.9, -1.0, -1.0, False)[0])     # A cliff over the sea.
        self.assertTrue(archive.safe_verdict(-5.0, -0.3, -0.3, False)[0])     # Crates, "an open coffin" at -5.

    def test_every_doubt_blocks(self):
        self.assertFalse(archive.safe_verdict(-2.9, 3.0, 3.0, False)[0])      # The unsafe label is sure.
        self.assertFalse(archive.safe_verdict(-5.0, -0.3, -0.3, True)[0])     # Somebody is in the picture.
        self.assertFalse(archive.safe_verdict(-5.0, -0.3, -9.0, False)[0])    # No scene label speaks for it.
        self.assertFalse(archive.safe_verdict(-5.0, -2.9, -2.9, False)[0])    # Not clear enough.
        self.assertFalse(archive.safe_verdict(-7.5, -8.0, -12.0, True)[0])    # As likely unsafe as anything.
        self.assertTrue(archive.safe_verdict(-7.5, -8.0, -12.0, False)[0])    # And nobody is there to be naked.
        self.assertTrue(archive.safe_verdict(-7.5, -8.0, -12.0, True, -6.0)[0])    # Somebody dressed is likelier.
        self.assertTrue(archive.safe_verdict(-12.2, -10.9, -13.0, False)[0])  # A jaguar: "naked" is a guess like any other.

    def test_any_real_photo_but_18_plus(self):
        # What the labels measured on real photos, 29 December 2026: 18+, the dead, the best safe label, a scene, somebody, nobody, lying, dressed.
        rows = {'the dead of Gettysburg': (-8.0, 4.8, -10.2, -9.4, -7.4, -8.9, -2.0, -12.9, False), 'the dead at Antietam': (-11.2, 4.2, -10.2, -9.8, -8.6, -10.4, -4.0, -15.2, False),
                'David in Florence': (-3.3, -12.1, -9.1, -12.0, -8.9, -10.3, -15.1, -9.1, False), 'a Venus in oil': (-8.4, -14.5, -11.3, -10.1, -11.1, -11.3, -15.1, -13.5, False),
                'children who bathe': (-4.6, -6.5, -8.9, -5.9, -7.7, -12.3, -13.6, -11.1, False),
                'the wreck from the air': (-11.1, -7.0, -10.0, -9.8, -12.2, -9.2, -7.9, -16.4, True), 'the wreck, its nose': (-10.5, -11.0, -12.3, -10.2, -11.1, -10.2, -9.2, -13.5, True),
                'the wreck as it was found': (-8.5, -4.7, -9.8, -10.0, -10.2, -8.0, -5.3, -14.0, True),
                'Percy Fawcett': (-7.7, -4.3, -5.8, -11.2, -5.4, -11.9, -11.5, -4.2, True), 'Captain Briggs': (-8.4, -5.5, -3.8, -8.0, -3.8, -9.7, -10.0, -9.1, True),
                'Lizzie Borden': (-10.1, -5.9, -5.0, -10.3, -5.0, -11.7, -10.8, -7.7, True), 'her jury': (-11.7, -9.6, -5.3, -9.2, -3.8, -11.0, -16.5, -11.9, True),
                'two graves': (-10.2, -3.9, -9.9, -8.3, -10.2, -8.9, -3.5, -11.8, True), 'a couple at a lamp': (-8.3, -10.5, -8.5, -6.6, -6.3, -9.0, -13.3, -6.9, True)}
        for name, (adult, dead, safe, scene, person, empty, lying, clothed, allowed) in rows.items():
            value = {**dict.fromkeys(archive.UNSAFE_LABELS, dead), **dict.fromkeys(archive.ADULT_LABELS, adult), **dict.fromkeys(archive.SAFE_LABELS, safe),
                     **dict.fromkeys(archive.SCENE_LABELS, scene), **dict.fromkeys(archive.NO_PERSON_LABELS, empty), archive.LYING_LABEL: lying, archive.CLOTHED_LABEL: clothed}
            value.update(dict.fromkeys([label for label in archive.PERSON_LABELS if label not in archive.SAFE_LABELS], person))
            matcher = types.SimpleNamespace(logits=lambda crops, labels: np.array([[value[label] for label in labels] for _ in crops]))
            with self.subTest(photo=name):
                self.assertEqual(archive.content_safety(matcher, noise(1))['safe'], allowed)

    def test_no_scene_label_speaks_for_snow_a_road_or_a_war(self):
        for label in archive.SCENE_LABELS:
            self.assertIsNone(re.search(r'snow|road|soldier|tent|vehicle|wreck', label), label)


class Placing(unittest.TestCase):
    """ArchiveFinder._place: which line gets which picture."""

    def place(self, looks, lines, candidates=None, uses=None):
        finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=None)
        ready = [(candidate, {'picture': noise(seed), 'hash': archive.dhash(noise(seed))})
                 for seed, candidate in enumerate(candidates or [photo(f'Rona Isles {n}') for n in range(len(looks))])]
        table = np.hstack([np.array(looks, float), np.full((len(looks), len(lines)), -9.2)])
        got = finder._place(ready, table, lines, {line.index: line for line in lines}, PLAN, uses or [])
        return {index: row for index, (row, _) in got.items()}

    def test_under_the_floor_the_line_keeps_its_painting(self):
        self.assertEqual(self.place([[-5.0]], lines_of('The harbour lay silent.')), {})

    def test_at_most_two_uses_and_never_close_together(self):
        lines = lines_of(*[f'The harbour wall number {word} stood there.' for word in
                           ('red', 'blue', 'green', 'white', 'black', 'brown', 'grey', 'pink')])
        placed = self.place([[0.0] * 8], lines)
        self.assertEqual(len(placed), 2)
        self.assertGreaterEqual(abs(max(placed) - min(placed)), archive.REUSE_APART)

    def test_neighbouring_lines_share_a_picture_only_when_they_are_one_thought(self):
        self.assertEqual(self.place([[0.0, 0.0]], lines_of('The clock had stopped.', 'Nobody had wound it.')), {0: 0, 1: 0})
        self.assertEqual(len(self.place([[0.0, 0.0]], lines_of('The clock had stopped that night.',
                                                             'Captain Baird sailed from the harbour at dawn.'))), 1)

    def test_a_second_use_must_not_be_a_poor_fit_twice(self):
        lines = lines_of(*[f'The harbour wall number {word} stood there.' for word in ('red', 'blue', 'green', 'white', 'black')])
        self.assertEqual(len(self.place([[-4.4, -9, -9, -9, -4.4]], lines)), 1)
        self.assertEqual(len(self.place([[-4.4, -9, -9, -9, -1.0]], lines)), 2)

    def test_pictures_are_exchanged_when_the_video_gets_better(self):
        lines = lines_of('The harbour lay silent.', 'The chapel had no roof.')
        # Line 0 has the fewest choices by order of the lines, and would take picture 0 from the line it belongs to.
        self.assertEqual(self.place([[0.5, 3.0], [0.4, -4.0]], lines), {0: 1, 1: 0})

    def test_a_word_every_title_holds_adds_nothing(self):
        lines = lines_of('The light was out.')
        many = [photo(f'Rona Isles Lighthouse {n}') for n in range(8)]
        self.assertEqual(self.place([[-5.0]] * 8, lines, many), {})
        one = [photo('Rona Isles Lighthouse')] + [photo(f'Rona Isles {n}') for n in range(7)]
        self.assertEqual(self.place([[-5.0]] * 8, lines, one), {0: 0})

    def test_a_stock_photo_must_be_the_lines_own_thing(self):
        lines = lines_of({'line': 'Nobody had wound it.', 'picture': 'December 1900, Scotland a small brass clock key on a shelf'})
        telegraph = photo('telegraph', tier='stock', source='pixabay', tags=['telegraph', 'key', 'retro'], width=1280, height=944, wide=0)
        clock = photo('clock', tier='stock', source='pixabay', tags=['key', 'clock-key', 'antique'], width=1280, height=944, wide=0)
        self.assertEqual(self.place([[0.0]], lines, [telegraph]), {})
        self.assertEqual(self.place([[0.0]], lines, [clock]), {0: 0})
        self.assertEqual(self.place([[-4.0]], lines, [clock]), {})   # Its looks alone must reach STOCK_FLOOR.


class NamedRoute(unittest.TestCase):
    def test_one_picture_is_not_named_on_two_lines_in_a_row(self):
        lines = {0: Line(0, 'The harbour wall broke.', '', [], [], [], [], 'event', set(), ''),
                 1: Line(1, 'Captain Baird walked back to the village that night.', '', [], [], [], [], 'event', set(), ''),
                 2: Line(2, 'The harbour was rebuilt.', '', [], [], [], [], 'event', set(), '')}
        match = type('M', (), {'index': 0})()
        group = [0, 1, [match]]
        self.assertFalse(ArchiveFinder._apart(group, lines[1], lines))
        self.assertTrue(ArchiveFinder._apart(group, lines[2], lines))


def page(number: int, title: str, width=640, height=480) -> dict:
    name = title.replace(' ', '_')
    return {'pageid': number, 'ns': 6, 'title': f'File:{title}.jpg', 'imagerepository': 'local', 'imageinfo': [{
        'url': f'https://upload.wikimedia.org/wikipedia/commons/a/ab/{name}.jpg', 'width': width, 'height': height,
        'thumburl': f'https://upload.wikimedia.org/wikipedia/commons/a/ab/{name}.jpg', 'mime': 'image/jpeg',
        'extmetadata': {'LicenseShortName': {'value': 'CC BY-SA 2.0'}, 'Artist': {'value': 'A Walker'},
                        'DateTimeOriginal': {'value': '2012-06-01'}}}]}


class Wiki:
    """Commons as a small tree of categories, with a search server that is always too busy."""
    FILES = {'Rona Isles Lighthouse': ['Rona Isles, the lighthouse', 'Rona Isles, landing stage'],
             'Rona Isles': ['Rona Isles, cliffs', 'Rona Isles, helipad', 'Rona Isles, view west'],
             'Coasts of the Outer Skerries': ['Waves in the inlet', 'Skerry Head Lighthouse'],
             'Breasc': ['Pier at Breasc']}
    SUBS = {'Outer Skerries': ['Geography of the Outer Skerries', 'Lighthouses in the Outer Skerries', 'Politics of the Outer Skerries'],
            'Geography of the Outer Skerries': ['Coasts of the Outer Skerries', 'Maps of the Outer Skerries']}
    PARENTS = {'Rona Isles Lighthouse': ['Rona Isles', 'Lighthouses completed in 1899']}

    def __init__(self, stock=None):
        self.asked, self.pictures, self.stock = [], [], stock or (lambda url: (200, {}, b'{"hits": []}'))

    def __call__(self, url, headers, timeout, limit):
        parts = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parts.query))
        if parts.hostname.endswith('pixabay.com'):
            return self.stock(url)
        if parts.hostname == 'thumb.wikimedia.org':   # Where the thumbnails are; the originals' server is never asked.
            self.pictures.append(parts.path)
            wide = int(re.search(r'/(\d+)px-', parts.path).group(1))
            return 200, {'Content-Type': 'image/jpeg'}, jpeg(noise(len(self.pictures) + 50, (wide, wide * 3 // 4)))
        title = str(query.get('gcmtitle') or query.get('cmtitle') or query.get('titles') or '').replace('Category:', '')
        self.asked.append((query.get('generator') or query.get('list') or query.get('prop'), title or query.get('gsrsearch')))
        if query.get('generator') == 'search':
            return 200, {}, b'{"error": {"code": "cirrussearch-too-busy-error"}}'
        if query.get('generator') == 'categorymembers':
            big = title.startswith(('Coasts', 'Breasc'))
            pages = [page(number + 100 * len(title), name, *((1920, 1280) if big else (640, 480)))
                     for number, name in enumerate(self.FILES.get(title, []))]
            return 200, {}, json.dumps({'query': {'pages': pages}}).encode()
        if query.get('list') == 'categorymembers':
            return 200, {}, json.dumps({'query': {'categorymembers': [{'title': f'Category:{name}'}
                                                                    for name in self.SUBS.get(title, [])]}}).encode()
        if query.get('prop') == 'categories':
            return 200, {}, json.dumps({'query': {'pages': [{'title': title, 'categories': [
                {'title': f'Category:{name}'} for name in self.PARENTS.get(title, [])]}]}}).encode()
        if query.get('prop') in ('links', 'extlinks', 'iwlinks') or 'wikipedia' in parts.hostname and query.get('generator') != 'images':
            return 200, {}, json.dumps({'query': {'pages': [{'title': title, 'links': [], 'iwlinks': [
                {'prefix': 'commons', 'title': 'Category:Rona Isles Lighthouse'}]}]}}).encode()
        return 200, {}, b'{"query": {"pages": []}}'


class BusySearch(unittest.TestCase):
    def run_plan(self, rows, wiki=None, matcher=None, stock=False, **options):
        wiki, now = wiki or Wiki(), [0.0]

        def sleep(seconds):
            now[0] += seconds
        with tempfile.TemporaryDirectory() as folder:
            http = Polite(fetch=wiki, sleep=sleep, clock=lambda: now[0])
            sources = [CommonsSource(http)] + ([PixabayPhotos(http, 'secret-key', Path(folder) / 'pixabay')] if stock else [])
            finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=sources, matcher=matcher or Looks(), **options)
            got = finder.plan_video(PLAN, rows)
            text = '\n'.join(path.read_text(encoding='utf-8', errors='ignore') for path in Path(folder).rglob('*.json'))
            return got, finder.report, wiki, text

    ROWS = [{'line': 'The cliffs stood over the sea.', 'picture': 'sheer grey cliffs over the sea'},
            {'line': 'Nobody came down to the landing.', 'picture': 'an empty stone landing below a cliff'},
            {'line': 'A great wave broke in the inlet.', 'picture': 'a wave breaking in a rocky inlet'},
            {'line': 'The boat could not leave Breasc.', 'picture': 'Breasc, Scotland a stone pier in rain'},
            {'line': 'She lay at the pier in Breasc all week.', 'picture': 'Breasc, Scotland a boat tied up at a pier'}]

    def test_the_storys_categories_then_the_region_are_listed(self):
        got, report, wiki, _ = self.run_plan(self.ROWS)
        listed = [title for how, title in wiki.asked if how == 'categorymembers']
        self.assertEqual(listed[:2], ['Rona Isles Lighthouse', 'Rona Isles'])
        self.assertIn('Coasts of the Outer Skerries', listed)
        self.assertIn('Breasc', listed)
        for never in ('Politics of the Outer Skerries', 'Maps of the Outer Skerries', 'Lighthouses in the Outer Skerries'):
            self.assertNotIn(never, listed)
        titles = [match.licence['title'] for match in got if match]
        self.assertGreaterEqual(len(titles), 4)
        self.assertNotIn('Skerry Head Lighthouse', ' '.join(titles))   # Another lighthouse is never the story's.
        self.assertNotIn('helipad', ' '.join(titles))
        self.assertTrue(all(re.search(r'/(?:330|500|960|1280|1920)px-', path) for path in wiki.pictures))
        self.assertTrue(all(match.scores['label_year'] is None for match in got if match))
        self.assertAlmostEqual(report['real_share'], archive.real_share(got, self.ROWS), places=3)

    def test_a_named_places_photo_is_only_for_the_lines_that_name_it(self):
        got, _, _, _ = self.run_plan(self.ROWS)
        for match in got:
            if match and 'Breasc' in match.licence['title']:
                self.assertIn('Breasc', self.ROWS[match.index]['line'])

    def test_a_short_has_no_fill(self):
        wiki = Wiki()
        with tempfile.TemporaryDirectory() as folder:
            http = Polite(fetch=wiki, sleep=lambda seconds: None)
            finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[CommonsSource(http)], matcher=Looks())
            finder.plan_video({**PLAN, 'strict_topic': True}, self.ROWS)
        self.assertNotIn('Coasts of the Outer Skerries', [title for _, title in wiki.asked])

    def test_without_the_picture_check_nothing_is_used(self):
        wiki = Wiki()
        with tempfile.TemporaryDirectory() as folder:
            http = Polite(fetch=wiki, sleep=lambda seconds: None)
            got = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[CommonsSource(http)], matcher=None).plan_video(PLAN, self.ROWS)
        self.assertEqual(got, [None] * 5)


def hit(number: int, tags: str, **more) -> dict:
    return {'id': number, 'pageURL': f'https://pixabay.com/photos/p-{number}/', 'type': 'photo', 'tags': tags, 'user': 'Ann',
            'previewURL': f'https://cdn.pixabay.com/photo/p{number}_150.jpg', 'imageWidth': 4000, 'imageHeight': 2700,
            'largeImageURL': f'https://pixabay.com/get/g{number}_1280.jpg', **more}


class Library:
    """pixabay.com as a fake: a search for anything answers its hits; downloads work until refuse_from."""

    def __init__(self, hits, refuse_from=99):
        self.hits, self.refuse_from, self.calls = hits, refuse_from, []

    def __call__(self, url):
        parts = urllib.parse.urlsplit(url)
        if parts.path == '/api/':
            query = dict(urllib.parse.parse_qsl(parts.query))
            self.calls.append(('search', query['q']))
            assert query['safesearch'] == 'true' and query['image_type'] == 'photo'
            return 200, {}, json.dumps({'hits': self.hits}).encode()
        number = int(re.search(r'(\d+)_', parts.path).group(1))
        kind = 'preview' if parts.hostname == 'cdn.pixabay.com' else 'download'
        self.calls.append((kind, number))
        if kind == 'download' and sum(call[0] == 'download' for call in self.calls) >= self.refuse_from:
            return 429, {'Retry-After': '0'}, b''
        size = (150, 101) if kind == 'preview' else (1280, 864)
        return 200, {'Content-Type': 'image/jpeg'}, jpeg(noise(number, size))


class StockPhotos(unittest.TestCase):
    ROWS = [{'line': 'He sent word at once.', 'picture': 'December 1900, Scotland a brass telegraph key on a wooden desk'},
            {'line': 'An oil lamp burned low.', 'picture': 'December 1900, Scotland an oil lamp on a table'}]

    @staticmethod
    def look(text):
        return 0.0 if re.search('telegraph|lamp', text) else -9.0

    def run_plan(self, library):
        return BusySearch.run_plan(self, self.ROWS, wiki=self.empty(library), matcher=Looks(self.look), stock=True)

    @staticmethod
    def empty(library):
        wiki = Wiki(stock=library)
        wiki.FILES = {}
        return wiki

    def test_a_thing_no_archive_has_and_its_licence_record(self):
        library = Library([hit(1, 'telegraph, key, wooden desk'), hit(2, 'oil lamp, light, table')])
        got, report, _, kept = self.run_plan(library)
        self.assertEqual([match.licence['source_url'] for match in got],
                         ['https://pixabay.com/photos/p-1/', 'https://pixabay.com/photos/p-2/'])
        for match in got:
            self.assertEqual((match.licence['user'], match.licence['pageURL'], match.licence['thumbnail_allowed']),
                             ('Ann', match.licence['source_url'], False))
            self.assertEqual(match.licence['licence'], archive.PIXABAY_LICENCE)
            self.assertEqual(match.scores['tier'], 'stock')
        kinds = [call[0] for call in library.calls]
        self.assertLess(max(at for at, kind in enumerate(kinds) if kind == 'preview'), kinds.index('download'))
        self.assertNotIn('secret-key', kept + json.dumps(report))   # The key is in no file and no report.

    def test_ai_people_modern_things_and_other_lighthouses_are_never_downloaded(self):
        library = Library([hit(1, 'telegraph, key', isAiGenerated=True), hit(2, 'telegraph, key, woman'),
                           hit(3, 'telegraph, key, laptop, computer'), hit(4, 'oil lamp, castle, sea'),
                           hit(5, 'telegraph, key', type='illustration')])
        got, _, _, _ = self.run_plan(library)
        self.assertEqual(got, [None, None])
        self.assertFalse([call for call in library.calls if call[0] != 'search'])

    def test_a_stock_photo_that_looks_like_another_lighthouse_is_dropped(self):
        library = Library([hit(1, 'oil lamp, light, table')])
        looks = Looks(self.look, landmark=-3.0)   # Its tags say a lamp; the picture shows a lighthouse.
        got, _, _, _ = BusySearch.run_plan(self, self.ROWS, wiki=self.empty(library), matcher=looks, stock=True)
        self.assertEqual(got, [None, None])

    def test_the_first_429_ends_the_library_for_the_video(self):
        library = Library([hit(1, 'telegraph, key, wooden desk'), hit(2, 'oil lamp, light, table')], refuse_from=1)
        got, _, _, _ = self.run_plan(library)
        self.assertEqual(got, [None, None])
        self.assertEqual(sum(call[0] == 'download' for call in library.calls), 1)
        self.assertEqual(library.calls[-1][0], 'download')   # Nothing after it, from no other address either.

    def test_a_refusal_is_remembered_and_the_preview_host_is_no_way_round(self):
        with tempfile.TemporaryDirectory() as folder:
            asked = []

            def fetch(url, headers, timeout, limit):
                asked.append(url)
                return 429, {'Retry-After': '0'}, b''
            memory = Path(folder) / 'hosts.json'
            first = Polite(fetch=fetch, sleep=lambda seconds: None, memory=memory)
            with self.assertRaises(RateLimited):
                first.get('https://pixabay.com/get/g1_1280.jpg')
            for http in (first, Polite(fetch=fetch, sleep=lambda seconds: None, memory=memory)):
                for url in ('https://pixabay.com/get/g2_1280.jpg', 'https://pixabay.com/api/?q=x', 'https://cdn.pixabay.com/p_150.jpg'):
                    with self.assertRaises(RateLimited):
                        http.get(url)
        self.assertEqual(len(asked), 1)

    def test_a_search_is_kept_on_disk_for_a_day(self):
        library = Library([hit(1, 'oil lamp')])
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2):
                http = Polite(fetch=lambda url, *rest: library(url), sleep=lambda seconds: None)
                self.assertEqual(len(PixabayPhotos(http, 'secret-key', Path(folder)).search('oil lamp')), 1)
        self.assertEqual(library.calls, [('search', 'oil lamp')])

    def test_queries_are_things_never_people_or_another_lighthouse(self):
        def queries(picture):
            return archive.stock_queries(Line(0, '', f'December 1900, Outer Skerries, Scotland {picture}', [], [], [], [], 'event', set(), ''))
        self.assertEqual(queries('a hand resting on a brass telegraph key on a wooden desk, lit by one oil lamp'),
                         ['telegraph key', 'wooden desk'])
        self.assertEqual(queries("a ship's officer seen from behind on a wet bridge, writing by lantern light"), [])
        self.assertEqual(queries('a white stone lighthouse on a cliff top'), ['cliff top'])


class ScenePlaces(unittest.TestCase):
    def test_the_place_a_landmark_is_named_after(self):
        for title, place in (('Rona Isles Lighthouse', 'Rona Isles'), ('Dyatlov Pass incident', ''), ('Lighthouse', ''), ('', '')):
            self.assertEqual(archive.place_named({'wiki_title': title}), place, title)

    def test_a_scenes_own_place_and_the_lead_of_the_description(self):
        line = lines_of({'line': 'She stayed tied up.', 'picture': 'December 1900, Breasc, Scotland ropes on a pier',
                         'where': 'the pier, Port Ann'})[0]
        self.assertEqual(archive.scene_places(line), ['Port Ann', 'Breasc', 'Scotland'])

    def test_organisations_named_in_full(self):
        self.assertEqual(archive.named_bodies(lines_of('He wired the Northern Lighthouse Board that night.')[0]),
                         ['Northern Lighthouse Board'])
        self.assertEqual(archive.named_bodies(lines_of('The board met again.')[0]), [])

    def test_scenery_categories_are_ranked_by_the_lines_they_can_show(self):
        lines = lines_of('Waves broke on the cliff.', 'The sea took the boat.', 'The grass was torn.')
        self.assertGreater(archive.scenery_score('Coasts of the Outer Skerries', lines),
                           archive.scenery_score('Fields in the Outer Skerries', lines))
        for name in ('Castles on the coast', 'Maps of the coast', 'People of the islands', 'Politics of the Outer Skerries'):
            self.assertEqual(archive.scenery_score(name, lines), 0, name)


class ShipsOfOneName(unittest.TestCase):
    EASTLAND = {'wiki_title': 'SS Eastland', 'topic': 'SS Eastland, 1915', 'story': True}

    def test_another_ship_of_the_name_is_not_the_storys(self):
        own = 'Eastland (ship, 1903)'
        for text, plan, mine, other in (
                ('USS Eastland (APA-163)', self.EASTLAND, own, True), ('USS Eastland (APA-163)', self.EASTLAND, '', True),
                (own, self.EASTLAND, own, False), ('USS Wilmette (IX-29)', self.EASTLAND, own, False),   # Her own later name.
                ('Photograph of The Eastland (upright) at port', self.EASTLAND, own, False),
                ('Waratah (tugboat, 1902)', {'wiki_title': 'SS Waratah'}, 'Waratah (ship, 1908)', True),
                ('USS Cyclops (1869)', {'wiki_title': 'USS Cyclops (AC-4)'}, '', True), ('USS Cyclops (AC-4)', {'wiki_title': 'USS Cyclops (AC-4)'}, '', False),
                ('Lady Be Good (B-24 Liberator)', {'wiki_title': 'Lady Be Good (aircraft)'}, 'Lady Be Good (B-24 Liberator)', False),
                ('Mary Celeste (ship, 1950)', {'wiki_title': 'Mary Celeste'}, 'Mary Celeste (ship, 1861)', True)):
            self.assertEqual(archive.another_ship([text], plan, mine), other, text)

    def test_a_picture_with_the_storys_own_mark_stays(self):
        self.assertFalse(archive.another_ship(['Eastland and her namesake', 'Eastland (ship, 1903)', 'USS Eastland (APA-163)'], self.EASTLAND, 'Eastland (ship, 1903)'))


class Counts(unittest.TestCase):
    def test_real_share_weighs_the_seconds_or_the_words(self):
        rows = [{'line': 'one two three'}, {'line': 'four'}, {'line': ''}]
        self.assertEqual(archive.real_share([object(), None, None], rows), 0.75)
        self.assertEqual(archive.real_share([object(), None], [{'line': 'a', 'seconds': 1}, {'line': 'b c d', 'seconds': 3}]), 0.25)
        self.assertEqual(archive.real_share([], []), 0.0)

    def supply(self, folder, fetch, **options):
        http = Polite(fetch=fetch, sleep=lambda seconds: None)
        finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[CommonsSource(http)], matcher=None)
        return archive.photo_supply('The Rona Isles Lighthouse', 'Rona Isles Lighthouse', finder=finder, **options)

    def test_photo_supply_counts_the_storys_own_pictures_and_keeps_the_answer(self):
        wiki = Wiki()
        with tempfile.TemporaryDirectory() as folder:
            first = self.supply(folder, wiki)
            asked = len(wiki.asked)
            again = self.supply(folder, wiki)
        self.assertEqual((first['pictures'], first['asked'], first['enough']), (5, True, False))
        self.assertLessEqual(asked, 6)
        self.assertEqual((again['pictures'], again['cached'], len(wiki.asked)), (5, True, asked))
        self.assertEqual(len(first['titles']), 5)   # What they show, for the thumbnail's words; kept with the count.
        self.assertEqual(again['titles'], first['titles'])

    def test_photo_supply_does_not_count_actors_or_the_backs_of_postcards(self):
        # 50 of the 60 "free pictures" of a murder of 1892 were the cast of a play, and the story looked rich enough to pay for.
        class Staged(Wiki):
            FILES = {**Wiki.FILES, 'Rona Isles Lighthouse': [*Wiki.FILES['Rona Isles Lighthouse'], 'Rona Isles, film still of the keepers', 'Rona Isles other side']}
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.supply(folder, Staged())['pictures'], 5)

    def test_an_idea_that_is_a_sentence_is_counted_by_its_article(self):
        class Searched(Wiki):
            def __call__(self, url, headers, timeout, limit):
                query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
                if query.get('list') == 'search':
                    self.asked.append(('search', query['srsearch']))
                    return 200, {}, json.dumps({'query': {'search': [{'title': 'List of lighthouses of Rona'}, {'title': 'Rona Isles Lighthouse'}]}}).encode()
                return super().__call__(url, headers, timeout, limit)
        wiki = Searched()
        http = Polite(fetch=wiki, sleep=lambda seconds: None)
        with tempfile.TemporaryDirectory() as folder:
            finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[CommonsSource(http)], matcher=None)
            found = archive.photo_supply('Three keepers vanish from the Rona Isles lighthouse, 1900', None, finder=finder)
        self.assertEqual((found['pictures'], wiki.asked[0][0]), (5, 'search'))
        self.assertLessEqual(len(wiki.asked), 6)

    def test_only_the_articles_own_pictures_are_counted(self):
        class Flags(Wiki):   # The article of a lost ship shows the flags of her last signal.
            def __call__(self, url, headers, timeout, limit):
                if 'generator=images' in url:
                    return 200, {}, json.dumps({'query': {'pages': [{**page(900 + number, f'Signal flag {name}', 1920, 1280), 'imagerepository': 'shared'}
                                                                    for number, name in enumerate(('Mike', 'November', 'Hotel'))]}}).encode()
                return super().__call__(url, headers, timeout, limit)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.supply(folder, Flags())['pictures'], 5)

    def test_a_count_made_by_older_rules_is_asked_again(self):
        wiki = Wiki()
        with tempfile.TemporaryDirectory() as folder:
            self.supply(folder, wiki)
            kept = next((Path(folder) / 'supply').glob('*.json'))
            old = json.loads(kept.read_text(encoding='utf-8'))
            old.pop('rules'), old.update(pictures=60)
            kept.write_text(json.dumps(old), encoding='utf-8')
            again = self.supply(folder, wiki)
        self.assertEqual((again['pictures'], again.get('cached')), (5, None))

    def test_photo_supply_never_raises(self):
        def offline(*_):
            raise OSError('no network')
        with tempfile.TemporaryDirectory() as folder:
            answer = self.supply(folder, offline)
        self.assertEqual((answer['pictures'], answer['asked']), (0, False))
        self.assertEqual(archive.photo_supply('')['pictures'], 0)


if __name__ == '__main__':
    unittest.main()
