"""Real archive pictures (archive.py): the licence gate, the agency and safety gates, matching, dedupe, credits,
the cache sidecar and polite HTTP. Offline: recorded API answers (tests/fixtures/archive) and fakes only, no
network, no graphics card, no Claude."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import archive
from archive import (ArchiveFinder, Candidate, CommonsSource, OpenverseSource, Polite, RateLimited, agency_credit,
                     credits, licence_gate, unsafe_words)

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'archive'
PLAN = {'title': 'The Dyatlov Pass Incident', 'topic': 'Dyatlov Pass incident', 'wiki_title': 'Dyatlov Pass incident',
        'era': 'January-February 1959', 'region': 'Kholat Syakhl, northern Ural Mountains, Soviet Union',
        # The roles the planner gives (longform: 'subject' unless foul play is established).
        'people': [{'name': 'Igor Dyatlov', 'role': 'subject', 'living': 'no'},
                   {'name': 'Zinaida Kolmogorova', 'role': 'subject', 'living': 'no'}]}


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def noise_jpeg(seed: int, size=(1200, 900)) -> bytes:
    pixels = (np.random.RandomState(seed).rand(size[1], size[0], 3) * 255).astype('uint8')
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, 'JPEG', quality=90)
    return out.getvalue()


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds


class FakeMatcher:
    """SigLIP stand-in: every picture is safe and fits every line equally, unless told otherwise."""

    def __init__(self, unsafe=None, own=-5.0):
        self.unsafe = unsafe or set()   # Indexes (in call order of safety checks) of pictures that look unsafe.
        self.own, self.checks = own, 0

    def logits(self, pictures, texts):
        table = np.full((len(pictures), len(texts)), self.own)
        if texts and texts[0] == archive.UNSAFE_LABELS[0]:   # The safety check.
            bad = self.checks in self.unsafe
            self.checks += 1
            for column, text in enumerate(texts):
                if text in archive.UNSAFE_LABELS:
                    table[:, column] = -1.0 if bad else -15.0
                elif text in archive.SAFE_LABELS:
                    table[:, column] = -4.0
        return table


def candidate(number: int, title: str, *, licence='Public domain', year=1959, author='Unknown author', credit='',
              description='', categories=(), width=1200, height=900, source='commons') -> Candidate:
    url = f'https://upload.wikimedia.org/wikipedia/commons/x/x{number}.jpg'
    return Candidate(source=source, key=url, title=title, page_url=f'https://commons.wikimedia.org/wiki/{title}',
                     file_url=url, fetch_url=url, width=width, height=height, mime='image/jpeg', licence=licence,
                     author=author, credit=credit, date=str(year or ''), year=year, description=description,
                     categories=list(categories))


class ListSource(archive.Source):
    name = 'commons'

    def __init__(self, http, items):
        super().__init__(http)
        self.items = items

    def search(self, query, limit=20):
        return list(self.items)


def finder_for(items, bodies, folder, matcher=None, no_matcher=False, **options) -> ArchiveFinder:
    def fetch(url, headers, timeout, limit):
        return 200, {'Content-Type': 'image/jpeg'}, bodies[url]
    http = Polite(fetch=fetch, sleep=lambda seconds: None)
    return ArchiveFinder(cache_dir=Path(folder), http=http, sources=[ListSource(http, items)],
                         matcher=None if no_matcher else matcher if matcher is not None else FakeMatcher(), **options)


class LicenceGate(unittest.TestCase):
    def test_truth_table(self):
        allowed = {
            'Public domain': 'Public domain', 'PD-old-70': 'PD-old-70', 'PD-Russia': 'PD-Russia',
            'Public Domain Mark 1.0': 'Public Domain Mark 1.0', 'pdm': 'Public Domain Mark 1.0', 'CC0': 'CC0 1.0',
            'CC0 1.0': 'CC0 1.0', 'cc-zero': 'CC0 1.0', 'CC BY 2.0': 'CC BY 2.0', 'cc-by-4.0': 'CC BY 4.0',
            'CC BY-SA 3.0': 'CC BY-SA 3.0', 'CC-BY-SA-3.0-migrated': 'CC BY-SA 3.0', 'CC BY-SA 2.0 de': 'CC BY-SA 2.0 de',
            'Creative Commons Attribution-ShareAlike 4.0': 'CC BY-SA 4.0', 'by-sa 2.0': 'CC BY-SA 2.0', 'CC BY': 'CC BY',
            'No known restrictions on publication.': 'No known restrictions', 'PD-US-not-renewed': 'PD-US-not-renewed',
            'PD-RU-exempt': 'PD-RU-exempt'}
        for name, canonical in allowed.items():
            with self.subTest(name=name):
                ok, got, _ = licence_gate(name)
                self.assertTrue(ok, name)
                self.assertEqual(got, canonical)
        refused = ['CC BY-NC 2.0', 'CC BY-ND 4.0', 'CC BY-NC-SA 3.0', 'cc-by-nc-nd-4.0', 'Fair use', 'Non-free media',
                   'All rights reserved', '', 'unknown', 'GFDL', 'Copyrighted', 'Free Art License', 'Attribution',
                   'Rights status not evaluated.', 'Publication may be restricted.', None, 'CC BY-SA 3.0 nc',
                   # Public domain at home, copyrighted in the U.S. (URAA), or free text after a PD name.
                   'pd but copyrighted in the US', 'PD-Russia (copyrighted in the U.S.)', 'PD-Russia + Not-PD-US-URAA',
                   'PD-Art (PD-old-70) - Works copyrighted in the U.S.', 'PD-self, Not-PD-US-URAA', 'pd-ussr-not-us',
                   'PD-Russia-expired-URAA-not-PD-US', 'Public domain (not in the US)', 'PD Russia but see notes',
                   # 'No known restrictions' with a warning.
                   'The newspapers are public domain or have no known copyright restrictions... may contain some '
                   'copyrighted third party materials. Researchers are encouraged to perform a copyright analysis',
                   'No known restrictions on publication. Copyright may apply to some items in this collection',
                   'No known copyright restrictions. Privacy and publicity rights may apply.']
        for name in refused:
            with self.subTest(name=name):
                self.assertFalse(licence_gate(name)[0], name)

    def test_licence_url_says_nc(self):
        self.assertFalse(licence_gate('CC BY 2.0', 'https://creativecommons.org/licenses/by-nc/2.0/')[0])

    def test_non_free_flag_wins(self):
        self.assertFalse(licence_gate('Public domain', non_free=True)[0])

    def test_agency_credit(self):
        self.assertEqual(agency_credit('Photo: AP'), 'AP')
        self.assertTrue(agency_credit('', 'Getty Images / Hulton Archive'))
        self.assertTrue(agency_credit('ТАСС'))
        self.assertTrue(agency_credit('RIA Novosti archive, image #1234'))
        self.assertTrue(agency_credit('<a href="x">Reuters</a>'))
        self.assertEqual(agency_credit('Unknown author', 'Own work, map of the Ural route'), '')
        self.assertEqual(agency_credit('Yuri Yudin', 'Dyatlov Memorial Foundation'), '')
        self.assertEqual(agency_credit('the Tass river survey'), '')   # Not the agency (case).

    def test_gate_rejects_agency_and_non_free(self):
        agency = candidate(1, 'File:Dyatlov tent 1959.jpg', author='AFP')
        self.assertEqual(archive.gate(agency)[1], 'credited to an agency (AFP)')
        non_free = candidate(2, 'File:Dyatlov poster.jpg')
        non_free.non_free = True
        self.assertFalse(archive.gate(non_free)[0])
        local = candidate(3, 'File:Dyatlov film still.jpg')
        local.extra['wikipedia_local'] = True
        self.assertIn('local', archive.gate(local)[1])
        disputed = candidate(5, 'File:Dyatlov Pass incident 02.jpg',
                             categories=['Dyatlov Pass incident', 'PD-RU-exempt (possible wrong license)',
                                         'Deletion requests December 2026'])
        self.assertIn('disputed', archive.gate(disputed)[1])
        # The page of a very old picture often names no photographer: no doubt about its licence (Captain Briggs, Percy Fawcett).
        noted = ['Benjamin Briggs', 'Media lacking author information', 'PD-old missing SDC copyright status']
        briggs = candidate(6, 'File:Benjamin Briggs captain of Mary Celeste.jpg', year=None, author='', categories=[*noted, 'PD-old-100-expired'])
        self.assertEqual(archive.gate(briggs), (True, ''))
        self.assertEqual(archive.gate(candidate(7, 'File:PercyFawcett.jpg', year=1911, author='', categories=noted)), (True, ''))
        layout = candidate(8, 'File:B-24 bomber .75 front.jpg', categories=['PD US Air Force', 'Media missing infobox template'])
        self.assertEqual(archive.gate(layout), (True, ''))   # Its page has no table: nothing about its licence.
        for number, (year, licence, more) in enumerate([(1959, 'Public domain', []), (None, 'Public domain', []), (1911, 'CC BY-SA 4.0', []),
                                                         (1911, 'Public domain', ['Images without source']), (1911, 'Public domain', ['Deletion requests May 2026']),
                                                         (1911, 'Public domain', ['Media missing permission as of 3 May 2026'])], 9):
            doubt = candidate(number, 'File:Someone.jpg', year=year, licence=licence, author='', categories=[*noted, *more])
            self.assertIn('disputed', archive.gate(doubt)[1], (year, licence, more))
        nc_code = candidate(4, 'File:Dyatlov ski.jpg', licence='CC BY 2.0')
        nc_code.extra['license_code'] = 'cc-by-nc-2.0'
        self.assertFalse(archive.gate(nc_code)[0])


class Safety(unittest.TestCase):
    def test_words_in_many_languages(self):
        for text in ('Dyatlov Pass bodies found under the snow', 'Autopsy report photo', 'corpse in the ravine',
                     'Тела найдены у кедра', 'Вскрытие', 'морг Ивдель', 'труп', 'Leiche im Schnee', 'a nude study',
                     'open coffin funeral', 'a lynching'):
            with self.subTest(text=text):
                self.assertTrue(unsafe_words(text), text)
        for text in ('Dyatlov group at Vizhay, 1959', 'Igor Dyatlov portrait', 'search party on the slope',
                     'the tent as found by the searchers', 'memorial plaque', 'Телевизор', 'Ивдель, улица',
                     'body of water near the pass'):
            with self.subTest(text=text):
                self.assertEqual(unsafe_words(text), '', text)

    def test_dark_is_not_adult(self):
        # The owner's rule of 29 December 2026: any real photo, only 18+ stays out.
        for text in ('Execution of the Lincoln conspirators, the order', 'Crime scene, 1959', 'Victims of the Dyatlov Pass incident', 'Hanging Rock',
                     'Murdered! The New York Times, 1873', 'Album of Paris Crime Scenes', 'Bloody Sunday, 1905', 'Skeleton Coast', 'murder victim',
                     'Погибшие туристы группы Дятлова', 'Жертвы перевала Дятлова', 'Kitchen hatchet of the Borden murders', 'The deceased captain in 1870'):
            with self.subTest(text=text):
                self.assertEqual(unsafe_words(text), '', text)
        item = candidate(9, 'File:Lady Be Good wreck.jpg')
        item.description = 'The wreck in 1959. The bodies of the crew were found eight years later, their remains 80 miles north.'
        item.categories = ['Killed in action', 'Victims of aviation accidents']
        self.assertTrue(archive.gate(item)[0], archive.gate(item)[1])
        item.title = 'File:Bodies of the crew.jpg'   # A title names what is seen.
        self.assertFalse(archive.gate(item)[0])

    def test_gate_blocks_unsafe_metadata(self):
        for field in ('title', 'description', 'categories'):
            item = candidate(9, 'File:Dyatlov search 1959.jpg')
            if field == 'categories':
                item.categories = ['Dyatlov Pass incident', 'Autopsy photographs']
            else:
                setattr(item, field, getattr(item, field) + ' dead bodies found in the ravine')
            ok, why = archive.gate(item)
            self.assertFalse(ok, field)
            self.assertTrue(why.startswith('unsafe'), why)

    def test_content_check(self):
        picture = Image.new('RGB', (64, 64))
        self.assertTrue(archive.content_safety(FakeMatcher(), picture)['safe'])
        self.assertFalse(archive.content_safety(FakeMatcher(unsafe={0}), picture)['safe'])

    def test_unsafe_close_to_safe_blocks(self):
        class Close:
            def logits(self, pictures, texts):
                return np.array([[-7.0 if text in archive.UNSAFE_LABELS else -6.0 for text in texts]])
        result = archive.content_safety(Close(), Image.new('RGB', (8, 8)))
        self.assertFalse(result['safe'])   # Under the floor, but within the margin of the best safe label.

    def test_private_living_person(self):
        line = archive.read_line(0, 'A hiker posed on the pass.', PLAN)
        recent = candidate(1, 'File:Dyatlov pass tourist 2012.jpg', year=2012)
        self.assertTrue(archive.private_person(recent, line, True, 'photo'))
        old = candidate(2, 'File:Dyatlov group 1959.jpg', year=1959)
        self.assertFalse(archive.private_person(old, line, True, 'photo'))
        undated = candidate(3, 'portrait', year=None, source='openverse')
        self.assertTrue(archive.private_person(undated, line, True, 'portrait'))
        self.assertFalse(archive.private_person(recent, line, False, 'photo'))   # No person in it.
        grave = candidate(4, 'File:Памятник дятловцам.jpg', year=2012)
        # A place with people in it is still a photo of (possibly living) people: a thing named does not exempt it.
        self.assertTrue(archive.private_person(grave, line, True, 'photo', ['memorial']))
        self.assertFalse(archive.private_person(grave, line, False, 'photo', ['memorial']))   # No one in it.


class Lines(unittest.TestCase):
    def test_reads_people_places_and_wants(self):
        line = archive.read_line(0, {'line': "The group's leader was Igor Dyatlov, a 23-year-old student.",
                                     'picture': 'portrait of Igor Dyatlov'}, PLAN)
        self.assertEqual([person['name'] for person in line.people], ['Igor Dyatlov'])
        self.assertIn('portrait', line.wants)
        self.assertIn('group', line.nouns)
        place = archive.read_line(1, 'From Vizhay, the last inhabited settlement, they rode a truck.', PLAN)
        self.assertEqual(place.places, ['vizhay'])
        self.assertIn('Vizhay', archive.query_for(place, PLAN))
        self.assertEqual(archive.read_line(2, 'Today a memorial plaque stands near the pass.', PLAN).era, 'present')
        self.assertEqual(archive.read_line(3, 'Soviet newspapers said almost nothing.', PLAN).wants, {'newspaper'})
        self.assertIn('document', archive.read_line(4, 'The criminal case file was closed in May 1959.', PLAN).wants)
        self.assertEqual(archive.topic_words(PLAN), {'dyatlov'})

    def test_story_name_is_not_the_person(self):
        line = archive.read_line(0, 'the memorial plaque to the Dyatlov group near the pass', PLAN)
        self.assertEqual(line.people, [])   # "Dyatlov group" names the story, not Igor Dyatlov.
        named = archive.read_line(1, 'Igor Dyatlov led the group.', PLAN)
        self.assertEqual([person['name'] for person in named.people], ['Igor Dyatlov'])

    def test_russian_queries(self):
        pool = [candidate(1, 'File:Памятник дятловцам.jpg'), candidate(2, 'File:Палатка группы Дятлова.jpg')]
        native = archive.russian_topic(pool, {'dyatlov'})
        self.assertEqual(native, 'дятлов')
        line = archive.read_line(0, 'Searchers found the tent.', PLAN)
        self.assertIn('дятлов палатк', archive.query_for(line, PLAN, native))

    def test_place_name_needs_the_region(self):
        line = archive.read_line(0, 'This is the snowy slope of Kholat Syakhl, the Dead Mountain.', PLAN)
        topic, weights = archive.topic_words(PLAN), {}
        california = candidate(1, 'File:Dead Mountains 3.jpg', description='Dead Mountains, Mojave Desert, California')
        self.assertEqual(archive.meta_score(line, california, PLAN, weights, topic)['reject'], 'not about this story')
        ural = candidate(2, 'File:Kholat Syakhl.jpg', description='Kholat Syakhl, Northern Ural, Russia')
        self.assertEqual(archive.meta_score(line, ural, PLAN, weights, topic)['reject'], '')

    def test_transliteration_finds_russian_names(self):
        self.assertIn('dyatlov', archive.plain('Игорь Дятлов'))
        self.assertIn('kolmogorova', archive.plain('Зинаида Колмогорова'))

    def test_person_whose_surname_is_the_story(self):
        person = {'tokens': ['igor', 'dyatlov']}
        self.assertFalse(archive.matched_person('dyatlov pass tent', person, {'dyatlov'}))
        self.assertTrue(archive.matched_person('igor dyatlov in 1958', person, {'dyatlov'}))
        self.assertTrue(archive.matched_person(archive.plain('Игорь Дятлов'), person, {'dyatlov'}))


class EraAndScore(unittest.TestCase):
    def test_era_scoring(self):
        event = archive.read_line(0, 'Searchers found their tent cut open.', PLAN)
        years = archive.story_years(PLAN)
        self.assertEqual(years, [1959])
        self.assertGreater(archive.era_score(event, candidate(1, 't', year=1959), years)[0], 0)
        self.assertGreater(archive.era_score(event, candidate(1, 't', year=1961), years)[0], 0)   # Within 2 years.
        self.assertLess(archive.era_score(event, candidate(1, 't', year=1963), years)[0], 0)   # The 1963 plaque.
        adjust, why = archive.era_score(event, candidate(1, 't', year=2016), years)
        self.assertLess(adjust, 0)
        self.assertIn('2016', why)
        self.assertIn('undated', archive.era_score(event, candidate(1, 't', year=None), years)[1])
        present = archive.read_line(1, 'Today a memorial plaque stands near the pass.', PLAN)
        self.assertEqual(archive.era_score(present, candidate(1, 't', year=2016), years), (0.0, ''))
        place = archive.read_line(2, 'This is the snowy slope of Kholat Syakhl.', PLAN)
        self.assertEqual(place.era, 'place')
        self.assertEqual(archive.era_score(place, candidate(1, 't', year=2016), years)[1], '')

    def test_resolution(self):
        self.assertLess(archive.resolution_score(candidate(1, 't', width=600, height=400))[0], 0)
        self.assertGreater(archive.resolution_score(candidate(1, 't', width=1600, height=1100))[0], 0)
        self.assertEqual(archive.resolution_score(candidate(1, 't', width=900, height=700))[0], 0.0)
        self.assertIn('panorama', archive.resolution_score(candidate(1, 't', width=5000, height=900))[1])

    def test_meta_needs_the_story_and_the_line(self):
        lines = [archive.read_line(0, 'Searchers found their tent cut open.', PLAN)]
        weights = {'tent': 2.0, 'searcher': 1.0, 'cut': 1.0, 'open': 1.0}
        topic = archive.topic_words(PLAN)
        other_story = archive.meta_score(lines[0], candidate(1, 'File:Army tent in snow.jpg'), PLAN, weights, topic)
        self.assertEqual(other_story['reject'], 'not about this story')
        unrelated = archive.meta_score(lines[0], candidate(2, 'File:Dyatlov memorial.jpg'), PLAN, weights, topic)
        self.assertEqual(unrelated['reject'], 'names nothing of the line')
        russian = archive.meta_score(lines[0], candidate(3, 'File:Палатка группы Дятлова.jpg'), PLAN, weights, topic)
        self.assertEqual(russian['reject'], '')
        self.assertIn('tent', russian['hits'])

    def test_grave_only_for_a_line_about_one(self):
        topic = archive.topic_words(PLAN)
        grave = candidate(1, 'File:Памятник дятловцам на Михайловском кладбище.jpg')
        plaque = archive.read_line(0, 'Today a memorial plaque for the Dyatlov hikers stands near the pass.', PLAN)
        self.assertIn('grave', archive.meta_score(plaque, grave, PLAN, {}, topic)['reject'])
        buried = archive.read_line(1, 'The Dyatlov hikers were buried in a cemetery in Sverdlovsk; a memorial '
                                      'stands there.', PLAN)
        self.assertEqual(archive.meta_score(buried, grave, PLAN, {}, topic)['reject'], '')

    def test_kinds_need_their_lines(self):
        topic = archive.topic_words(PLAN)
        tent = archive.read_line(0, 'Searchers found their tent cut open.', PLAN)
        paper = candidate(1, 'File:Dyatlov tent newspaper 1959.jpg')
        self.assertIn('newspaper', archive.meta_score(tent, paper, PLAN, {}, topic)['reject'])
        news = archive.read_line(1, 'Soviet newspapers said almost nothing about the Dyatlov tent.', PLAN)
        self.assertEqual(archive.meta_score(news, paper, PLAN, {}, topic)['reject'], '')
        photo = candidate(2, 'File:Dyatlov tent 1959.jpg')
        self.assertEqual(archive.meta_score(news, photo, PLAN, {}, topic)['reject'], 'not a newspaper')
        route = candidate(3, 'File:Dyatlov tent location map.png')
        self.assertIn('map', archive.meta_score(tent, route, PLAN, {}, topic)['reject'])
        symbol = candidate(4, 'File:Dyatlov foundation logo.png')
        self.assertFalse(archive.gate(symbol)[0])


class Pictures(unittest.TestCase):
    def test_dhash_finds_the_same_picture(self):
        first = Image.open(io.BytesIO(noise_jpeg(1)))
        again = first.resize((800, 600))
        other = Image.open(io.BytesIO(noise_jpeg(2)))
        self.assertLessEqual(archive.hamming(archive.dhash(first), archive.dhash(again)), archive.SAME_PICTURE)
        self.assertGreater(archive.hamming(archive.dhash(first), archive.dhash(other)), archive.SAME_PICTURE)

    def test_read_picture_checks(self):
        with self.assertRaises(ValueError):
            archive.read_picture(b'<html>not a picture</html>', 'text/html')
        with self.assertRaises(ValueError):
            archive.read_picture(b'\xff\xd8\xff garbage', 'image/jpeg')
        big = io.BytesIO()
        Image.new('L', (5000, 1000), 128).save(big, 'PNG')
        picture = archive.read_picture(big.getvalue(), 'image/png')
        self.assertEqual(picture.mode, 'RGB')
        self.assertEqual(max(picture.size), archive.MAX_SIDE)
        self.assertTrue(archive.is_grayscale(picture))


class Planner(unittest.TestCase):
    def test_real_where_it_exists_ai_elsewhere(self):
        items = [candidate(1, 'File:Dyatlov group tent 1959.jpg', categories=['Dyatlov Pass incident']),
                 candidate(2, 'File:Igor Dyatlov portrait.jpg', year=1958, licence='CC BY-SA 4.0', author='Yuri Yudin'),
                 candidate(3, 'File:Dyatlov tent NC.jpg', licence='CC BY-NC 2.0'),
                 candidate(4, 'File:Тела найдены Dyatlov.jpg'),
                 candidate(5, 'File:Dyatlov Pass in 2016.jpg', year=2016)]
        bodies = {item.key: noise_jpeg(number) for number, item in enumerate(items)}
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, bodies, folder)
            found = finder.plan_video(PLAN, ['Searchers found the tent cut open.',
                                             {'line': "The group's leader was Igor Dyatlov, a 23-year-old student.",
                                              'picture': 'portrait of Igor Dyatlov'},
                                             'On the night of 1 to 2 February, something made them flee.'])
            self.assertEqual(found[0].licence['title'], 'Dyatlov group tent 1959')
            self.assertEqual(found[1].licence['title'], 'Igor Dyatlov portrait')
            self.assertEqual(found[1].kind, 'portrait')
            self.assertTrue(found[1].is_person and found[1].victim)
            self.assertIsNone(found[2])   # Nothing real shows it: the AI painting stays.
            self.assertTrue(finder.report['lines'][2]['reason'])
            self.assertEqual(len(finder.report['blocked']), 1)   # The bodies photo, by its title.
            self.assertTrue(any('NC' in row['reason'] for row in finder.report['rejected']))
            self.assertTrue(Path(found[0].path).is_file())
            # The cache sidecar: the licence record, the safety result and the scores.
            side = Path(found[0].path).with_suffix('.json')
            data = json.loads(side.read_text(encoding='utf-8'))
            self.assertEqual(data['licence']['licence'], 'Public domain')
            self.assertTrue(data['safety']['safe'])
            self.assertIn('0', data['scores'])
            # The bodies photo was never downloaded.
            self.assertFalse(archive.Cache(Path(folder)).paths(items[3].key)[1].exists())

    def test_picture_check_blocks_and_keeps_no_file(self):
        items = [candidate(1, 'File:Dyatlov search 1959.jpg')]
        bodies = {items[0].key: noise_jpeg(1)}
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, bodies, folder, matcher=FakeMatcher(unsafe={0}))
            found = finder.plan_video(PLAN, ['The search party combed the slope.'])
            self.assertIsNone(found[0])
            self.assertEqual(finder.report['blocked'][0]['by'], 'picture check')
            image, side = archive.Cache(Path(folder)).paths(items[0].key)
            self.assertFalse(image.exists())
            self.assertTrue(json.loads(side.read_text(encoding='utf-8'))['blocked'])

    def test_wrong_era_falls_back(self):
        items = [candidate(1, 'File:Dyatlov tent replica 2019.jpg', year=2019)]
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder)
            found = finder.plan_video(PLAN, ['Searchers found the tent cut open.'])
            self.assertIsNone(found[0])
            self.assertIn('2019', finder.report['lines'][0]['reason'])

    def test_sentence_check_rejects_a_picture_of_something_else(self):
        items = [candidate(1, 'File:Dyatlov tent 1959.jpg')]
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder, matcher=FakeMatcher(own=-14.0))
            self.assertIsNone(finder.plan_video(PLAN, ['Searchers found the tent cut open.'])[0])

    def test_same_picture_at_most_twice(self):
        items = [candidate(1, 'File:Dyatlov tent 1959.jpg'), candidate(2, 'File:Dyatlov tent 1959 (2).jpg')]
        same = noise_jpeg(7)
        bodies = {items[0].key: same, items[1].key: same}   # Two uploads of one photo.
        lines = ['Searchers found the tent.', 'The tent was cut open.', 'Inside the tent were their boots.',
                 'Nobody knows why they left the tent.']
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, bodies, folder, confident=0.3)
            found = finder.plan_video(PLAN, lines)
            used = [match for match in found if match]
            self.assertEqual(len(used), archive.MAX_USES)
            self.assertTrue(all(match.uses == archive.MAX_USES for match in used))
            # The credits name the photo once per upload used.
            self.assertLessEqual(len(credits(found).splitlines()), 1 + 2)

    def test_credits_format(self):
        record = {'title': 'Dyatlov group tent 1959', 'author': 'Unknown author', 'source': 'Wikimedia Commons',
                  'file_page': 'https://commons.wikimedia.org/wiki/File:X.jpg', 'licence': 'CC BY-SA 4.0',
                  'licence_url': 'https://creativecommons.org/licenses/by-sa/4.0/', 'source_url': 'u'}
        match = archive.Match(index=0, path='p', kind='photo', is_person=False, victim=False, grayscale=True,
                              licence=record, score=0.7, scores={}, reason='')
        text = credits([match, None, match])
        self.assertEqual(text, 'Archive pictures (cropped, enlarged and colour-graded from the originals):\n'
                               '"Dyatlov group tent 1959", https://commons.wikimedia.org/wiki/File:X.jpg, '
                               'CC BY-SA 4.0\nLicences: CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/')
        self.assertEqual(credits([None]), '')

    def test_licence_record(self):
        item = candidate(1, 'File:Igor_Dyatlov.jpg', licence='CC BY-SA 4.0', author='<a href="u">Yuri Yudin</a>')
        record = archive.licence_record(item)
        self.assertEqual(record['title'], 'Igor Dyatlov')
        self.assertEqual(record['author'], 'Yuri Yudin')
        self.assertTrue(record['share_alike'] and record['attribution_required'])
        self.assertEqual(record['licence_url'], 'https://creativecommons.org/licenses/by-sa/4.0/')
        public = archive.licence_record(candidate(2, 'File:A.jpg'))
        self.assertFalse(public['attribution_required'])
        self.assertEqual(public['licence_url'], '')


class Http(unittest.TestCase):
    def test_retry_after_is_honoured(self):
        clock = Clock()
        answers = [(429, {'Retry-After': '7'}, b''), (200, {}, b'{"ok": 1}')]
        http = Polite(fetch=lambda *args: answers.pop(0), sleep=clock.sleep, clock=clock)
        self.assertEqual(http.json('https://api.openverse.org/v1/images/', {'q': 'x'}), {'ok': 1})
        self.assertIn(7.0, clock.slept)

    def test_too_long_a_wait_stops_that_host(self):
        clock = Clock()
        calls = []

        def fetch(url, headers, timeout, limit):
            calls.append(url)
            return 503, {'Retry-After': '3600'}, b''
        http = Polite(fetch=fetch, sleep=clock.sleep, clock=clock)
        with self.assertRaises(RateLimited):
            http.get('https://commons.wikimedia.org/w/api.php?x=1')
        with self.assertRaises(RateLimited):
            http.get('https://commons.wikimedia.org/w/api.php?x=2')
        self.assertEqual(len(calls), 1)   # Not asked again.
        self.assertNotIn(3600, clock.slept)

    def test_gap_between_requests_to_one_host(self):
        clock = Clock()
        http = Polite(fetch=lambda *args: (200, {}, b'{}'), sleep=clock.sleep, clock=clock)
        http.get('https://commons.wikimedia.org/w/api.php?a')
        http.get('https://commons.wikimedia.org/w/api.php?b')
        http.get('https://api.openverse.org/v1/images/?q=c')   # Another host: no wait.
        self.assertEqual(clock.slept, [archive.HOST_GAPS['commons.wikimedia.org']])

    def test_maxlag(self):
        clock = Clock()
        lag = json.dumps({'error': {'code': 'maxlag', 'info': 'Waiting for a database server'}}).encode()
        answers = [(200, {'Retry-After': '5'}, lag), (200, {}, b'{"query": {}}')]
        sent = []

        def fetch(url, headers, timeout, limit):
            sent.append((url, headers))
            return answers.pop(0)
        http = Polite(fetch=fetch, sleep=clock.sleep, clock=clock)
        self.assertEqual(http.json(archive.COMMONS_API, {'action': 'query'}, mediawiki=True), {'query': {}})
        self.assertIn('maxlag=5', sent[0][0])
        self.assertIn(5.0, clock.slept)
        self.assertEqual(sent[0][1]['User-Agent'], archive.USER_AGENT)
        self.assertNotIn('@', sent[0][1]['User-Agent'])

    def test_search_too_busy_is_asked_again_later(self):
        clock = Clock()
        answers = [(200, {}, fixture('commons_busy.json')), (200, {}, b'{"query": {"pages": []}}')]
        http = Polite(fetch=lambda *args: answers.pop(0), sleep=clock.sleep, clock=clock)
        self.assertEqual(CommonsSource(http).search('Dyatlov tent'), [])
        self.assertIn(archive.BUSY_CODES['cirrussearch-too-busy-error'], clock.slept)

    def test_answers_are_kept_on_disk(self):
        calls = []

        def fetch(url, headers, timeout, limit):
            calls.append(url)
            return 200, {}, b'{"results": []}'
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2):
                http = Polite(fetch=fetch, sleep=lambda seconds: None, answers=Path(folder))
                self.assertEqual(http.json(archive.OPENVERSE_API, {'q': 'Ivdel'}), {'results': []})
        self.assertEqual(len(calls), 1)

    def test_budget(self):
        http = Polite(fetch=lambda *args: (200, {}, b'{}'), sleep=lambda seconds: None, budget=1)
        http.get('https://api.openverse.org/a')
        with self.assertRaises(archive.Budget):
            http.get('https://api.openverse.org/b')

    def test_bot_challenge_turns_the_host_off(self):
        http = Polite(fetch=lambda *args: (403, {}, b'<html><title>Just a moment...</title> challenge-platform'),
                      sleep=lambda seconds: None)
        with self.assertRaises(RateLimited):
            http.json('https://www.loc.gov/photos/', {'q': 'x', 'fo': 'json'})


class RecordedAnswers(unittest.TestCase):
    """Parsing real answers recorded from the archives (trimmed)."""

    def http(self, name):
        return Polite(fetch=lambda *args: (200, {}, fixture(name)), sleep=lambda seconds: None)

    def test_commons_search(self):
        found = CommonsSource(self.http('commons_search.json')).search('Dyatlov tent')
        self.assertTrue(found)
        for item in found:
            self.assertTrue(item.file_url.startswith('https://upload.wikimedia.org/'))
            self.assertTrue(item.page_url.startswith('https://commons.wikimedia.org/wiki/File:'))
            self.assertTrue(item.licence)
        self.assertTrue(any(item.year for item in found))
        verdicts = {archive.clean_title(item.title): archive.gate(item) for item in found}
        self.assertIn('disputed', verdicts['Dyatlov Pass incident 02'][1])   # Listed for deletion on Commons.
        self.assertTrue(verdicts['Dyatlov.Volume 1.Page 1'][0])
        self.assertEqual(archive.kind_of(next(item for item in found if 'Page 1' in item.title)), 'document')

    def test_article_images_skip_local_files(self):
        found = CommonsSource(self.http('wikipedia_article_images.json')).article_images('Dyatlov Pass incident')
        raw = json.loads(fixture('wikipedia_article_images.json'))
        local = [page for page in raw['query']['pages'] if page.get('imagerepository') == 'local']
        self.assertTrue(local, 'the fixture keeps one local (non-free) file')
        self.assertEqual(len(found), len(raw['query']['pages']) - len(local)
                         - sum(1 for page in raw['query']['pages'] if not page.get('imageinfo')))
        self.assertFalse(any(item.title in {page['title'] for page in local} for item in found))
        self.assertFalse(any('?' in item.key or 'utm_' in item.file_url for item in found))   # One key per file.

    def test_openverse(self):
        found = OpenverseSource(self.http('openverse_search.json')).search('Ivdel')
        self.assertTrue(found)
        for item in found:
            self.assertTrue(licence_gate(item.licence)[0], item.licence)
            self.assertIsNone(item.year)

    def test_loc(self):
        found = archive.LocSource(self.http('loc_search.json'), collections=('photos',)).search('x')
        self.assertTrue(found)
        self.assertTrue(found[0].file_url.startswith('https://'))
        self.assertEqual(licence_gate(found[0].licence)[1], 'No known restrictions')


class ReviewFixes(unittest.TestCase):
    """The review's findings: licence (URAA, pending deletion, Openverse copies, LoC), safety (no checker, cache,
    tiles, words, victims, private people), matching (surnames, era, dates) and robustness."""

    # -- licence
    def test_us_copyright_and_pending_deletion_categories(self):
        for categories in (['PD India', 'Works copyrighted in the U.S.'], ['Works possibly copyrighted in the U.S.'],
                           ['Not-PD-US-URAA'], ['Media without a source as of 19 December 2026'],
                           ['Flickr images needing human review'], ['Flickr images not found'],
                           ['Files with no copyright tag'], ['Images with questionable licensing'],
                           ['Media missing permission as of 3 December 2026'], ['Undelete in 2030']):
            with self.subTest(categories=categories):
                item = candidate(1, 'File:Gandhi closed eyes.jpg', categories=categories)
                ok, why = archive.gate(item)
                self.assertFalse(ok)
                self.assertIn('disputed', why)
        clean = candidate(2, 'File:Dyatlov.Volume 1.Page 384.jpg', categories=['PD-RU-exempt', 'Dyatlov Pass incident'])
        self.assertTrue(archive.gate(clean)[0])

    def test_licence_record_keeps_basis_and_restrictions(self):
        item = candidate(1, 'File:Dyatlov.Volume 1.Page 384.jpg', categories=['Dyatlov Pass incident', 'PD-RU-exempt'])
        item.extra.update(archive.commons_candidate({'title': item.title, 'imageinfo': [{'url': item.file_url, 'extmetadata': {
            'Categories': {'value': 'Dyatlov Pass incident|PD-RU-exempt'}}}]}).extra)
        item.extra['restrictions'] = 'personality'
        item.extra['pageid'] = 123
        record = archive.licence_record(item)
        self.assertEqual(record['basis'], 'PD-RU-exempt')
        self.assertEqual(record['restrictions'], 'personality')
        self.assertFalse(record['thumbnail_allowed'])
        self.assertEqual(record['short_page'], 'https://commons.wikimedia.org/?curid=123')
        self.assertEqual(record['modified'], 'cropped, enlarged and colour-graded')
        us = candidate(2, 'File:X.jpg')
        us.extra['restrictions'] = 'Not-PD-US-URAA'
        self.assertFalse(archive.gate(us)[0])

    def test_ported_licence_keeps_its_port(self):
        self.assertEqual(licence_gate('CC BY-SA 3.0 de')[1], 'CC BY-SA 3.0 de')
        self.assertEqual(archive.licence_url('CC BY-SA 3.0 de'), 'https://creativecommons.org/licenses/by-sa/3.0/de/')
        self.assertEqual(archive.licence_url('CC BY 2.5 pl'), 'https://creativecommons.org/licenses/by/2.5/pl/')
        self.assertEqual(licence_gate('CC BY-SA 4.0')[1], 'CC BY-SA 4.0')

    def test_montage_is_refused(self):
        montage = candidate(1, 'File:1959 Events montage 16-grid version.jpg', licence='CC BY 4.0',
                            author='From a variety of images credited above.')
        self.assertIn('montage', archive.gate(montage)[1])
        collage = candidate(2, 'File:1959 collage.jpg', categories=['Annual review collages'])
        self.assertFalse(archive.gate(collage)[0])

    def test_more_agencies(self):
        for credit in ('Acme Newspictures', 'International News Photo', 'TopFoto', 'Hulton Archive', 'PA Images',
                       'dpa', 'АПН', 'Underwood & Underwood', 'Keystone', 'Fox Photos', 'Фотохроника ТАСС', 'INP'):
            with self.subTest(credit=credit):
                self.assertTrue(agency_credit(credit), credit)
        self.assertEqual(agency_credit('Pittsburgh, PA', 'Map of the route'), '')
        loose = candidate(3, 'File:Street 1960.jpg', source='openverse')
        loose.file_url = loose.key = loose.fetch_url = 'https://live.staticflickr.com/1/street.jpg'
        loose.page_url = 'https://www.flickr.com/photos/x/1'
        loose.description = 'Wirephoto by Acme Newspictures'
        self.assertIn('agency', archive.gate(loose)[1])

    FLANNAN = {'wiki_title': 'Flannan Isles Lighthouse', 'topic': 'the missing keepers of the Flannan Isles lighthouse',
               'region': 'Flannan Isles, Outer Hebrides, Scotland', 'era': 'December 1900', 'genre': 'fear'}

    def test_the_storys_name_is_searched_as_people_write_it(self):
        self.assertEqual(archive.search_name(self.FLANNAN), 'Flannan Isles')
        self.assertEqual(archive.search_name({'wiki_title': 'Villisca axe murders'}), 'Villisca axe')
        self.assertEqual(archive.search_name({'topic': 'the Sodder children disappearance'}), 'Sodder children')
        line = archive.read_line(0, {'line': "On Saturday he'd landed on the rock.", 'picture': 'the landing below the cliff'}, self.FLANNAN)
        self.assertNotIn('saturday', line.places)
        self.assertEqual(archive.query_for(line, self.FLANNAN), ['Flannan Isles landing'])
        for query in archive.query_for(line, self.FLANNAN):
            self.assertLessEqual(len(query.split()), 3)   # "flannan isl keeper lighthouse missing landed" found nothing.

    def test_real_photos_of_the_place_come_from_outside_commons(self):
        asked = []

        def fetch(url, *rest):
            asked.append(url)
            return 200, {}, fixture('openverse_flannan.json')
        finder = ArchiveFinder(sources=[OpenverseSource(Polite(fetch=fetch, sleep=lambda seconds: None))])
        found = []
        whole = finder._gather_elsewhere(self.FLANNAN, lambda rows, via, tier='', category='': found.extend((row, tier) for row in rows))
        self.assertIn('excluded_source=wikimedia%2Cgeographorguk', asked[0])
        self.assertIn('q=Flannan+Isles&', asked[0])
        self.assertIn('q=Outer+Hebrides&', asked[1])
        self.assertEqual(whole, {'openverse'})   # Fewer than a page: no search for "Flannan Isles" and one more word.
        own = {row.title: row for row, tier in found if tier == 'own' and archive.gate(row)[0]}
        card = own['Flannan Isles Lighthouse 1912']
        self.assertEqual((card.year, card.licence), (1912, 'CC BY 2.0'))
        card.extra['tier'] = 'own'
        self.assertEqual(archive.resolution_score(card)[1], '')   # 500x318: the size a Commons photo of the place comes in.
        self.assertIn('Flannan Island lighthouse', own)
        self.assertNotIn('flannan isle', own)   # A sailing boat off another lighthouse: no tag places it there.
        self.assertFalse([title for title in own if 'geograph' in title.casefold()])

    def test_geograph_is_never_fetched(self):
        photo = candidate(9, 'Flannan Isles: the lighthouse', source='openverse')
        photo.file_url = photo.fetch_url = 'https://s0.geograph.org.uk/geophotos/03/20/19/3201947_x.jpg'
        photo.page_url = 'https://www.geograph.org.uk/photo/3201947'
        self.assertIn('Geograph', archive.gate(photo)[1])
        copy = candidate(9, 'The_lighthouse_-_geograph.org.uk_-_100454', source='openverse')
        copy.file_url = copy.fetch_url = 'https://live.staticflickr.com/1/2_b.jpg'
        copy.page_url = 'https://www.flickr.com/photos/1/2'
        self.assertIn('photographer', archive.gate(copy)[1])

    def test_openverse_copies_are_checked_on_commons(self):
        recorded = OpenverseSource(Polite(fetch=lambda *args: (200, {}, fixture('openverse_search.json')),
                                          sleep=lambda seconds: None)).search('Ivdel')
        self.assertTrue(recorded)
        for item in recorded:
            self.assertTrue(archive.commons_copy(item))
            self.assertIn('Commons', archive.gate(item)[1])   # Never trusted as is.
        copy = recorded[-1]   # IvdelLocatie.png, curid 1819247.
        self.assertEqual(archive.commons_copy(copy), ('pageids', '1819247'))

        class FakeCommons(archive.CommonsSource):
            def __init__(self, http, categories):
                super().__init__(http)
                self.categories, self.asked = categories, []

            def files(self, *, pageids=(), titles=()):
                self.asked.append((tuple(pageids), tuple(titles)))
                page = {'pageid': 1819247, 'title': 'File:IvdelLocatie.png', 'imagerepository': 'local',
                        'imageinfo': [{'url': copy.file_url, 'width': 1200, 'height': 900, 'mime': 'image/png',
                                       'extmetadata': {'LicenseShortName': {'value': 'CC BY-SA 3.0'},
                                                       'Categories': {'value': '|'.join(self.categories)}}}]}
                return [archive.commons_candidate(page)]
        http = Polite(fetch=lambda *args: (200, {}, b'{}'), sleep=lambda seconds: None)
        for categories, kept in ((['Maps of Ivdel'], True), (['Deletion requests December 2026'], False)):
            source = FakeCommons(http, categories)
            finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=[source],
                                   matcher=FakeMatcher())
            out = finder._resolve_copies([copy])
            self.assertEqual(source.asked, [(('1819247',), ())])
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].source, 'commons')
            self.assertEqual(archive.gate(out[0])[0], kept)
        # Commons cannot be asked: the copy is dropped.
        finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=[], matcher=FakeMatcher())
        self.assertEqual(finder._resolve_copies([copy]), [])

    def test_stored_commons_answers_are_looked_up_again(self):
        stale = candidate(1, 'File:Dyatlov tent 1959.jpg')
        stale.extra.update({'stored': True, 'pageid': 77})

        class Now(archive.CommonsSource):
            def files(self, *, pageids=(), titles=()):
                page = {'pageid': 77, 'title': stale.title, 'imageinfo': [{'url': stale.file_url, 'extmetadata': {
                    'LicenseShortName': {'value': 'CC BY-SA 4.0'},
                    'Categories': {'value': 'Media without a source as of 19 December 2026'}}}]}
                return [archive.commons_candidate(page)]
        http = Polite(fetch=lambda *args: (200, {}, b'{}'), sleep=lambda seconds: None)
        finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=[Now(http)], matcher=FakeMatcher())
        self.assertEqual(finder._refresh([stale]), set())
        self.assertFalse(archive.gate(stale)[0])   # Commons now says: no source.
        offline = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=[], matcher=FakeMatcher())
        again = candidate(2, 'File:Dyatlov tent 2.jpg')
        again.extra['stored'] = True
        self.assertEqual(offline._refresh([again]), {again.key})   # Not confirmed: not used.

    def test_loc_rights_are_read_before_use(self):
        class Loc(archive.Source):
            name = 'loc'

            def __init__(self, http):
                super().__init__(http)
                self.resolved = []

            def resolve(self, item):
                self.resolved.append(item.title)
                item.licence, item.resolved = 'No known restrictions on publication.', True
                return item
        item = archive.loc_candidate({'id': 'https://www.loc.gov/item/x/', 'title': 'Zodiac search, San Francisco, 1969',
                                      'date': '1969', 'image_url': ['https://tile.loc.gov/x.jpg#h=900&w=1200']}, 'photos')
        self.assertFalse(item.resolved)
        plan = {'topic': 'Zodiac Killer', 'era': '1969', 'region': 'California, United States', 'people': []}
        with tempfile.TemporaryDirectory() as folder:
            def fetch(url, headers, timeout, limit):
                return 200, {'Content-Type': 'image/jpeg'}, noise_jpeg(3)
            http = Polite(fetch=fetch, sleep=lambda seconds: None)
            source = Loc(http)
            finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[source], matcher=FakeMatcher(),
                                   confident=0.3)
            lines = [archive.read_line(0, 'The Zodiac search went on in San Francisco.', plan)]
            found = finder.assign(plan, lines, [item])
            self.assertEqual(source.resolved, [item.title])
            self.assertIsNotNone(found[0])
            self.assertEqual(found[0].licence['licence'], 'No known restrictions')

    def test_loc_newspaper_pages_need_95_years(self):
        page = archive.loc_candidate({'id': 'https://www.loc.gov/item/n/', 'title': 'Evening Star front page',
                                      'date': '1959-02-20', 'rights_advisory': 'No known restrictions on publication.',
                                      'image_url': ['https://tile.loc.gov/n.jpg#h=900&w=1200']}, 'newspapers')
        self.assertIn('95 years', archive.gate(page)[1])
        page.year = 1925
        self.assertTrue(archive.gate(page)[0])

    def test_credits_stay_short_and_fit_a_limit(self):
        records = []
        for number in range(20):
            title = f'Дятлов, Игорь Алексеевич, фотография номер {number} из уголовного дела 1959 года'
            records.append({'title': title, 'author': '<b>Неизвестный автор</b> & <i>архив</i>',
                            'source': 'Wikimedia Commons', 'page_id': 1000 + number,
                            'file_page': 'https://commons.wikimedia.org/wiki/File:' + '%D0%94' * 40 + str(number),
                            'licence': 'CC BY-SA 4.0' if number % 2 else 'Public domain',
                            'licence_url': 'https://creativecommons.org/licenses/by-sa/4.0/' if number % 2 else '',
                            'attribution_required': bool(number % 2), 'source_url': f'u{number}'})
        block = credits(records)
        lines = block.splitlines()
        self.assertTrue(lines[0].startswith('Archive pictures (cropped, enlarged and colour-graded'))
        self.assertTrue(all(len(line) <= 200 for line in lines[1:-1]))
        self.assertNotIn('<', block)
        self.assertNotIn('%D0', block)
        self.assertIn('?curid=1001', block)
        self.assertEqual(block.count('https://creativecommons.org/licenses/by-sa/4.0/'), 1)
        self.assertLess(len(block), 3000)   # 20 pictures, every title and author at its cap (was 4300+).
        short, pinned = archive.credit_parts(records, limit=1700)
        self.assertLessEqual(len(short), 1700)
        self.assertEqual(pinned, block)
        self.assertIn('?curid=1001', short)       # CC BY-SA pictures keep their credit in the description...
        self.assertNotIn('?curid=1000', short)    # ...public domain ones move to the pinned comment.
        tiny, pinned = archive.credit_parts(records, limit=80)
        self.assertEqual(tiny, archive.CREDIT_POINTER)
        self.assertEqual(archive.credit_parts(records, limit=10000), (block, ''))

    # -- safety
    def test_no_picture_check_means_no_real_picture(self):
        items = [candidate(1, 'File:Dyatlov Pass incident 07.jpg', licence='PD-RU-exempt',
                           description='Lyudmila Dubinina in the ravine stream, May 1959')]
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder, no_matcher=True)
            found = finder.plan_video(PLAN, ['In May, the searchers finally found the ravine stream.'])
            self.assertIsNone(found[0])
            self.assertIn('picture check', finder.report['lines'][0]['reason'])
            self.assertFalse(any(Path(folder).glob('*.jpg')))   # Nothing cached.

    def test_unchecked_or_old_safety_is_not_reused(self):
        items = [candidate(1, 'File:Dyatlov search 1959.jpg')]
        with tempfile.TemporaryDirectory() as folder:
            cache = archive.Cache(Path(folder))
            picture = Image.open(io.BytesIO(noise_jpeg(1))).convert('RGB')
            cache.save(items[0].key, picture, {'blocked': False, 'safety': {'safe': None, 'label': 'not checked'}})
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder, matcher=FakeMatcher(unsafe={0}))
            self.assertIsNone(finder.plan_video(PLAN, ['The search party combed the slope.'])[0])
            self.assertEqual(finder.report['blocked'][0]['by'], 'picture check')
            self.assertIn('blocked by the picture check', finder.report['lines'][0]['reason'])
            self.assertIn(items[0].key, finder.report['blocked_keys'])

    def test_documents_are_checked_tile_by_tile(self):
        page = Image.new('RGB', (1400, 2000), (235, 230, 215))
        photo = (np.random.RandomState(4).rand(300, 420, 3) * 120 + 30).astype('uint8')   # Mid-dark, textured.
        page.paste(Image.fromarray(photo), (500, 900))   # A small photo on a case-file page.
        crops = archive.safety_crops(page, 'document')
        self.assertGreater(len(crops), 10)
        region = archive.photo_region(page)
        self.assertIsNotNone(region)
        left, top, right, bottom = region
        self.assertTrue(left <= 500 and top <= 900 and right >= 920 and bottom >= 1200, region)
        self.assertLess((right - left) * (bottom - top), 0.25 * 1400 * 2000)
        self.assertEqual(len(archive.safety_crops(Image.new('RGB', (900, 700)), 'photo')), 1)

        class SmallCropUnsafe:
            """Unsafe only when it sees a crop (not the whole page): the photo is too small on the full page."""
            def logits(self, pictures, texts):
                table = np.full((len(pictures), len(texts)), -4.0)
                for row, picture in enumerate(pictures):
                    for column, text in enumerate(texts):
                        if text in archive.UNSAFE_LABELS:
                            table[row, column] = -1.0 if picture.size != page.size else -15.0
                return table
        result = archive.content_safety(SmallCropUnsafe(), page, 'document')
        self.assertFalse(result['safe'])
        self.assertGreater(result['crop'], 0)
        self.assertEqual(result['version'], archive.SAFETY_VERSION)

    def test_more_unsafe_wording(self):
        for text in ("Zolotaryov's body, May 1959",
                     'Search party finds the first bodies', 'Post-mortemfoto', 'post mortem photograph', 'Leichenfund',
                     'les corps des randonneurs', 'los cuerpos de los excursionistas', 'Место обнаружения Слободина',
                     'dead hikers', 'severed head', 'human remains', 'frozen victims', 'map of bodies',
                     'Фототаблица', 'Cadáver en la nieve', 'Замёрзшие туристы'):
            with self.subTest(text=text):
                self.assertTrue(unsafe_words(text), text)
        for text in ('Памятник погибшим туристам', 'Memorial to the victims of the Dyatlov Pass incident',
                     'the tent as found by the searchers', 'body of water near the pass', 'Dyatlov group at Vizhay'):
            with self.subTest(text=text):
                self.assertEqual(unsafe_words(text), '', text)
        # A category of victims holds portraits: only the picture check decides there.
        self.assertEqual(unsafe_words('Murder victims from Russia', categories=True), '')
        self.assertTrue(unsafe_words('Corpses of murdered people', categories=True))

    def test_found_person_is_blocked(self):
        plan = {**PLAN, 'people': [*PLAN['people'], {'name': 'Lyudmila Dubinina', 'role': 'subject', 'living': 'no'}]}
        self.assertTrue(archive.found_person(archive.plain('Lyudmila Dubinina as found in the stream'), plan))
        self.assertTrue(archive.found_person(archive.plain('Дубинина обнаружена в ручье'), plan))
        self.assertFalse(archive.found_person(archive.plain('the Dyatlov tent as found by the searchers'), plan))
        self.assertFalse(archive.found_person(archive.plain('Lyudmila Dubinina in 1958'), plan))

    def test_subjects_count_as_victims(self):
        line = archive.read_line(0, 'Igor Dyatlov led the group.', PLAN)
        shown = archive.line_people(line, candidate(1, 'File:Igor Dyatlov 1958.jpg'), PLAN)
        self.assertTrue(shown and all(archive.deceased(entry) for entry in shown))
        self.assertTrue(archive.deceased({'role': 'witness', 'living': 'no'}))
        self.assertFalse(archive.deceased({'role': 'investigator', 'living': 'unknown'}))

    def test_modern_people_at_a_place_are_private(self):
        line = archive.read_line(0, 'Today a memorial plaque stands near the pass.', PLAN)
        trip = candidate(1, 'File:Expedition 2019 at the Dyatlov memorial plaque.jpg', year=2019, licence='CC BY-SA 4.0',
                         description='Members of our 2019 expedition next to the memorial plaque at Dyatlov Pass')
        self.assertTrue(archive.private_person(trip, line, True, 'photo', ['memorial', 'plaque', 'pass']))
        named = archive.read_line(1, 'Igor Dyatlov was the leader.', PLAN)
        portrait = candidate(2, 'File:Igor Dyatlov.jpg', year=None)
        self.assertFalse(archive.private_person(portrait, named, True, 'portrait', ['Igor Dyatlov'],
                                                shown=[{'name': 'Igor Dyatlov', 'living': 'no'}]))

    # -- matching
    def test_a_surname_alone_is_not_the_person(self):
        topic = archive.topic_words(PLAN)
        yuri = {'name': 'Yuri Doroshenko', 'tokens': ['yuri', 'doroshenko']}
        self.assertEqual(archive.person_match(archive.plain('Mykhailo Doroshenko, Soviet general, 1960'), yuri, topic), '')
        self.assertEqual(archive.person_match(archive.plain('Ivan Zolotaryov footballer 1957'),
                                              {'tokens': ['semyon', 'zolotaryov']}, topic), '')
        self.assertEqual(archive.person_match(archive.plain('Юрий Дорошенко, 1958'), yuri, topic), 'full')
        self.assertEqual(archive.person_match(archive.plain('Дорошенко у кедра, группа Дятлова'), yuri, topic), 'surname')
        self.assertEqual(archive.person_match(archive.plain('Николай Тибо-Бриньоль'),
                                              {'tokens': ['nicolai', 'tibo-brinol']}, topic), 'full')
        plan = {**PLAN, 'people': [{'name': 'Yuri Doroshenko', 'role': 'subject', 'living': 'no'}]}
        line = archive.read_line(0, 'Yuri Doroshenko was a 21-year-old student.', plan)
        general = candidate(1, 'File:Mykhailo Doroshenko, Soviet general, 1960.jpg', year=1960)
        meta = archive.meta_score(line, general, plan, {}, archive.topic_words(plan))
        self.assertTrue(meta['reject'])

    def test_present_lines_need_present_wording(self):
        event = ('Now the searchers knew: the tent had been cut open from the inside.',
                 'By now the search party had found the tent.', 'Today we know the tent was cut open.',
                 'Searchers found the tent near the memorial site.', 'In 1961, a second group went to the pass.')
        for text in event:
            with self.subTest(text=text):
                self.assertNotEqual(archive.read_line(0, text, PLAN).era, 'present')
        self.assertEqual(archive.read_line(0, 'In 1961, a second group went to the pass.', PLAN).years, [1961])
        for text in ('Today a memorial plaque stands near the pass.', 'Nowadays tourists visit the pass.',
                     'The plaque still stands on the rock.'):
            with self.subTest(text=text):
                self.assertEqual(archive.read_line(0, text, PLAN).era, 'present')
        self.assertFalse(archive.GRAVE_WORDS.search('their tent half-buried in snow'))
        self.assertTrue(archive.GRAVE_WORDS.search('they were buried in Sverdlovsk'))

    def test_dates(self):
        self.assertIsNone(archive.title_year('File:Dyatlov pass tent IMG 1961.jpg'))
        self.assertIsNone(archive.title_year('File:DSC_1959.JPG'))
        self.assertEqual(archive.title_year('File:Dyatlov group 1959.jpg'), 1959)
        self.assertEqual(archive.title_year('File:Ivdel (1959).jpg'), 1959)
        self.assertEqual(archive.story_years({'era': 'late 1950s'}), [1955, 1959])
        self.assertEqual(archive.story_years({'era': '1950s'}), [1950, 1959])
        undated_story = archive.read_line(0, 'Searchers found the tent cut open.', {'topic': 'The tent'})
        self.assertLess(archive.era_score(undated_story, candidate(1, 't', year=2019), [])[0], 0)
        page = {'title': 'File:Dyatlov pass tent IMG 1961.jpg', 'imageinfo': [{'url': 'https://u/x.jpg', 'extmetadata': {}}]}
        self.assertIsNone(archive.commons_candidate(page).year)

    # -- robustness
    def test_plan_video_never_raises(self):
        items = [candidate(1, 'File:Dyatlov tent 1959.jpg')]

        class Broken:
            def logits(self, pictures, texts):
                raise RuntimeError('CUDA out of memory')
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder, matcher=Broken())
            self.assertEqual(finder.plan_video(PLAN, ['Searchers found the tent cut open.']), [None])
            self.assertTrue(any('picture check' in error for error in finder.report['errors']))
        with tempfile.TemporaryDirectory() as folder:
            side = archive.Cache(Path(folder)).paths(items[0].key)[1]
            side.parent.mkdir(parents=True, exist_ok=True)
            side.write_text('[]', encoding='utf-8')   # A corrupt sidecar.
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder)
            self.assertIsNotNone(finder.plan_video({**PLAN, 'people': ['Igor Dyatlov', 7, None]},
                                                   ['Searchers found the tent cut open.'])[0])
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder)

            def full(*args, **kwargs):
                raise OSError('disk full')
            finder.cache.save = full
            self.assertEqual(finder.plan_video(PLAN, ['Searchers found the tent cut open.']), [None])
            finder.gather = lambda plan, lines: 1 / 0
            self.assertEqual(finder.plan_video(PLAN, ['a', 'b']), [None, None])
            self.assertTrue(any('ZeroDivisionError' in error for error in finder.report['errors']))

    def test_unreachable_host_is_turned_off(self):
        calls = []

        def fetch(url, headers, timeout, limit):
            calls.append(url)
            raise ConnectionError('offline')
        http = Polite(fetch=fetch, sleep=lambda seconds: None)
        with self.assertRaises(RateLimited):
            http.get('https://commons.wikimedia.org/w/api.php?a')
        with self.assertRaises(RateLimited):
            http.get('https://commons.wikimedia.org/w/api.php?b')
        self.assertEqual(len(calls), 1)
        self.assertEqual(archive.TIMEOUT[0], 5.0)

    def test_one_slow_picture_does_not_turn_its_host_off(self):
        """A thumbnail that did not come in time cost the Mary Celeste 56 photos. Two in a row are the host's fault, and it is left alone."""
        class ReadTimeout(OSError):
            pass
        answers, asked = [ReadTimeout(), 200, ReadTimeout(), ReadTimeout(), 200], []

        def fetch(url, headers, timeout, limit):
            asked.append(url)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer, {}, b'x'
        http = Polite(fetch=fetch, sleep=lambda seconds: None)
        pace = http._gap('upload.wikimedia.org')
        got = lambda name: http.get(f'https://upload.wikimedia.org/{name}.jpg', accept='image/*')  # noqa: E731
        with self.assertRaises(OSError):
            got('huge')
        self.assertGreater(http._gap('upload.wikimedia.org'), pace)   # Asked more slowly from now on.
        self.assertEqual(got('small')[0], 200)
        with self.assertRaises(OSError):
            got('huge')
        with self.assertRaises(RateLimited):
            got('large')
        with self.assertRaises(RateLimited):
            got('small')
        self.assertEqual(len(asked), 4)   # The last was never sent.

    def test_time_limit_stops_the_network(self):
        clock = Clock()

        def fetch(url, headers, timeout, limit):
            clock.now += 30   # A slow host.
            return 200, {}, b'{"query": {"pages": []}}'
        http = Polite(fetch=fetch, sleep=clock.sleep, clock=clock)
        finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, matcher=FakeMatcher(), time_limit=100)
        lines = [f'Searchers found the tent number {number} in Ivdel and Vizhay.' for number in range(15)]
        finder.plan_video(PLAN, lines)
        self.assertLess(clock.now, 200)
        self.assertLessEqual(http.calls, 5)

    def test_picture_modes(self):
        deep = io.BytesIO()
        Image.fromarray((np.linspace(0, 4000, 800 * 700).reshape(700, 800)).astype('uint16')).save(deep, 'TIFF')
        picture = archive.read_picture(deep.getvalue(), 'image/tiff')
        pixels = np.asarray(picture)
        self.assertLess((pixels >= 250).mean(), 0.1)   # Not almost all white.
        clear = io.BytesIO()
        Image.new('RGBA', (800, 700), (0, 0, 0, 0)).save(clear, 'PNG')
        self.assertGreater(np.asarray(archive.read_picture(clear.getvalue(), 'image/png')).mean(), 250)   # White, not black.
        huge = io.BytesIO()
        Image.new('1', (9000, 7000)).save(huge, 'PNG')
        with self.assertRaises(ValueError):
            archive.read_picture(huge.getvalue(), 'image/png')



def routed_http(routes: dict, seen: list | None = None, **options) -> Polite:
    """A Polite whose answers are recorded fixtures, chosen by a piece of the address."""
    def fetch(url, headers, timeout, limit):
        if seen is not None:
            seen.append((url, dict(headers)))
        for piece, name in routes.items():
            if piece in url:
                return 200, {}, fixture(name) if name.endswith('.json') else name.encode()
        return 200, {}, b'{}'
    return Polite(fetch=fetch, sleep=lambda seconds: None, **options)


class MoreArchives(unittest.TestCase):
    """The keyless open-access archives (recorded answers): each gives candidates through the Source interface and
    the same gate refuses anything not clearly free."""

    def test_met_only_public_domain(self):
        http = routed_http({'v1.1/search': 'met_search.json', 'objects/552816': 'met_object_552816.json',
                            'objects/561539': 'met_object_561539.json', 'objects/561559': 'met_object_488978.json',
                            'objects/545636': 'met_object_488978.json'})
        found = archive.MetSource(http).search('egyptian scarab amulet')
        self.assertEqual(len(found), 4)   # MUSEUM_OBJECTS objects read, one request each.
        free = [item for item in found if archive.gate(item)[0]]
        self.assertEqual([item.title for item in free], ['Winged Scarab Amulet', 'Scarab amulet'])
        for item in free:
            self.assertEqual(item.licence, archive.CC0)
            self.assertTrue(item.fetch_url.startswith('https://images.metmuseum.org/'))
            self.assertEqual(archive.licence_record(item)['source'], 'The Metropolitan Museum of Art')
        pollock = found[-1]
        self.assertIn('not public domain', archive.gate(pollock)[1])
        marked = archive.met_candidate({**json.loads(fixture('met_object_552816.json')),
                                        'rightsAndReproduction': '© Some Estate'})
        self.assertFalse(archive.gate(marked)[0])

    def test_art_institute_public_domain_and_iiif(self):
        seen = []
        http = routed_http({'artic.edu': 'aic_search.json'}, seen)
        found = archive.AicSource(http).search('water lilies')
        self.assertTrue(found)
        self.assertIn('is_public_domain', seen[0][0])
        self.assertEqual(seen[0][1].get('AIC-User-Agent'), archive.USER_AGENT)   # The generic name only.
        for item in found:
            self.assertTrue(archive.gate(item)[0], item.title)
            self.assertRegex(item.fetch_url, r'^https://www\.artic\.edu/iiif/2/[\w-]+/full/\d+,/0/default\.jpg$')
            self.assertLessEqual(item.width, archive.AIC_WIDTH)
        item = json.loads(fixture('aic_search.json'))['data'][0]
        self.assertFalse(archive.gate(archive.aic_candidate({**item, 'is_public_domain': False}))[0])
        self.assertFalse(archive.gate(archive.aic_candidate({**item, 'copyright_notice': '© Artist'}))[0])

    def test_nasa_own_pictures_only(self):
        found = archive.NasaSource(routed_http({'nasa.gov': 'nasa_search.json'})).search('apollo 11 lunar module')
        self.assertTrue(found)
        for item in found:
            self.assertTrue(archive.gate(item)[0], item.title)
            self.assertEqual(item.licence, archive.PUBLIC_DOMAIN)
            self.assertGreaterEqual(min(item.width, item.height), archive.MIN_SHORT_SIDE)
            self.assertLessEqual(max(item.width, item.height), 2600)   # A rendition, not the huge original.
        joint = archive.NasaSource(routed_http({'nasa.gov': 'nasa_search_credits.json'})).search('hubble galaxy')
        self.assertTrue(joint)
        self.assertFalse(any(archive.gate(item)[0] for item in joint))   # NASA/ESA Hubble pictures.
        refused = {'Image credit: NASA/ESA/Hubble': 'third party', 'Credit: NASA/JPL-Caltech': 'third party',
                   '© 2019 Some Observatory': 'copyright', 'Photo courtesy of Boeing': 'copyright',
                   'An artist’s concept of the planet': 'illustration', 'NASA, ESA and the Hubble team': 'joint'}
        for text, why in refused.items():
            with self.subTest(text=text):
                self.assertIn(why, archive.nasa_refusal({'title': 'A picture', 'description': text}))
        self.assertIn('JPL', archive.nasa_refusal({'title': 'Mars', 'center': 'JPL'}))
        for text in ('Image credit: NASA/Bill Ingalls', 'Credit: NASA', 'Photo credit: NASA/Johnson Space Center',
                     'The crew took this picture of the Moon.'):
            with self.subTest(text=text):
                self.assertEqual(archive.nasa_refusal({'title': 'Apollo 11', 'description': text}), '')

    def test_smithsonian_only_with_a_key_that_is_never_kept(self):
        with patch.dict('os.environ', {archive.SMITHSONIAN_KEY: ''}):
            self.assertNotIn('smithsonian', [source.name for source in archive.default_sources(routed_http({}))])
        secret = 'k3y-that-must-not-leak'
        with tempfile.TemporaryDirectory() as folder:
            seen = []
            http = routed_http({'api.si.edu': 'smithsonian_search.json'}, seen, answers=Path(folder) / 'answers')
            with patch.dict('os.environ', {archive.SMITHSONIAN_KEY: secret}):
                sources = archive.default_sources(http)
            source = next(source for source in sources if source.name == 'smithsonian')
            found = source.search('wright flyer')
            stored = ''.join(path.read_text(encoding='utf-8') for path in Path(folder).rglob('*') if path.is_file())
        self.assertTrue(found)
        self.assertTrue(all(archive.gate(item)[0] for item in found))
        self.assertTrue(all('&max=' in item.fetch_url for item in found))
        url, headers = seen[0]
        self.assertNotIn(secret, url)
        self.assertEqual(headers.get('X-Api-Key'), secret)
        self.assertNotIn(secret, stored)
        self.assertNotIn(secret, json.dumps([item.to_dict() if hasattr(item, 'to_dict') else vars(item)
                                             for item in found], default=str))
        row = json.loads(fixture('smithsonian_search.json'))['response']['rows'][0]
        row['content']['descriptiveNonRepeating']['metadata_usage'] = {'access': 'Usage conditions apply'}
        self.assertFalse(archive.gate(archive.smithsonian_candidate(row))[0])

    def test_internet_archive_is_conservative(self):
        texts = archive.InternetArchiveSource(routed_http({'advancedsearch': 'ia_search.json'})).search('titanic')
        allowed = [item for item in texts if archive.gate(item)[0]]
        self.assertEqual([item.extra['identifier'] for item in allowed], ['sinkingoftitanic00stah'])
        self.assertEqual(archive.kind_of(allowed[0]), 'document')
        self.assertTrue(allowed[0].fetch_url.endswith('/page/title_w1200.jpg'))
        reasons = ' '.join(archive.gate(item)[1] for item in texts if item not in allowed)
        self.assertIn('lending-library', reasons)
        pictures = archive.InternetArchiveSource(routed_http({'advancedsearch': 'ia_search_image.json'})).search('lighthouse')
        self.assertTrue(pictures)
        self.assertFalse(any(archive.gate(item)[0] for item in pictures))   # NC/ND, unreviewed uploads, no licence.
        licence = archive.ia_licence
        self.assertEqual(licence({'licenseurl': 'https://creativecommons.org/licenses/by-sa/4.0/', 'collection': ['nasa']})[0],
                         'CC BY-SA 4.0')
        self.assertEqual(licence({'licenseurl': 'http://creativecommons.org/publicdomain/zero/1.0/'})[0], archive.CC0)
        self.assertFalse(licence({'licenseurl': 'http://creativecommons.org/licenses/by-nc/3.0/'})[0])
        self.assertFalse(licence({'licenseurl': 'https://creativecommons.org/licenses/by/4.0/',
                                  'collection': ['opensource_media'], 'year': '2015'})[0])
        self.assertFalse(licence({'mediatype': 'texts', 'year': '1925', 'collection': ['americana'],
                                  'possible-copyright-status': 'Copyright renewed'})[0])
        self.assertFalse(licence({'mediatype': 'texts', 'year': '1925', 'collection': ['americana', 'inlibrary'],
                                  'possible-copyright-status': 'NOT_IN_COPYRIGHT'})[0])
        self.assertEqual(licence({'mediatype': 'texts', 'year': '1925', 'collection': ['americana'],
                                  'possible-copyright-status': 'NOT_IN_COPYRIGHT'})[0], archive.PUBLIC_DOMAIN)
        paper = archive.ia_candidate({'identifier': 'paper', 'mediatype': 'texts', 'title': 'The Evening Star newspaper',
                                      'year': '1950', 'licenseurl': 'https://creativecommons.org/publicdomain/mark/1.0/'})
        self.assertEqual(paper.extra['kind'], 'newspaper')
        self.assertFalse(archive.gate(paper)[0])   # A newspaper page needs 95 years.

    def test_internet_archive_picture_item_is_resolved(self):
        metadata = {'metadata': {'identifier': 'oldphoto', 'mediatype': 'image',
                                 'licenseurl': 'https://creativecommons.org/publicdomain/mark/1.0/', 'year': '1905'},
                    'files': [{'name': 'oldphoto.jpg', 'source': 'original', 'size': '900000', 'width': '2000',
                               'height': '1500'},
                              {'name': 'oldphoto_thumb.jpg', 'source': 'derivative', 'size': '9000'},
                              {'name': '__ia_thumb.jpg', 'source': 'original', 'size': '9000'}]}

        def fetch(url, headers, timeout, limit):
            return 200, {}, json.dumps(metadata).encode()
        source = archive.InternetArchiveSource(Polite(fetch=fetch, sleep=lambda seconds: None))
        item = archive.ia_candidate({'identifier': 'oldphoto', 'mediatype': 'image', 'title': 'Old lighthouse',
                                     'year': '1905'})
        self.assertFalse(item.resolved)
        source.resolve(item)
        self.assertEqual(item.fetch_url, 'https://archive.org/download/oldphoto/oldphoto.jpg')
        self.assertEqual((item.width, item.height), (2000, 1500))
        self.assertTrue(archive.gate(item)[0])
        self.assertEqual(item.licence, archive.PDM)
        # The search said nothing about rights; the record still decides: no licence, no picture.
        metadata['metadata'].pop('licenseurl')
        again = archive.ia_candidate({'identifier': 'oldphoto', 'mediatype': 'image', 'title': 'Old lighthouse'})
        source.resolve(again)
        self.assertFalse(archive.gate(again)[0])
        # The recorded record of a 1915 Library of Congress scan: public domain by its age and its library, but an
        # item with no picture file of its own (only the archive's tile) gives no picture.
        record = json.loads(fixture('ia_metadata.json'))
        self.assertEqual(archive.ia_licence(record['metadata'])[0], archive.PUBLIC_DOMAIN)
        recorded = archive.InternetArchiveSource(routed_http({'archive.org/metadata': 'ia_metadata.json'}))
        tile_only = archive.ia_candidate({'identifier': 'sinkingoftitanic00stah', 'mediatype': 'image', 'title': 'x'})
        recorded.resolve(tile_only)
        self.assertIn('no picture file', archive.gate(tile_only)[1])

    def test_topic_kinds_and_routes(self):
        kind = archive.topic_kind
        self.assertEqual(kind({'title': 'Why Mars has no magnetic field', 'niche': 'space facts'}), 'space')
        self.assertEqual(kind({'title': 'How the pyramids were built', 'niche': 'history facts'}), 'history')
        self.assertEqual(kind({'title': 'Monet and his water lilies', 'niche': 'art'}), 'art')
        self.assertEqual(kind({'title': 'How octopuses think', 'niche': 'animals'}), 'nature')
        self.assertEqual(kind({'title': 'How to budget your salary', 'niche': 'personal finance'}), 'general')
        self.assertEqual(kind(PLAN), 'story')
        # A scary story stays a story, whatever its words.
        self.assertEqual(kind({'title': 'The thing on the Moon', 'niche': 'history mysteries', 'genre': 'fear'}), 'story')
        http = routed_http({})
        finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=archive.default_sources(http),
                               matcher=FakeMatcher())
        space = {'title': 'Apollo 11', 'niche': 'space'}
        line = archive.read_line(0, 'The lunar module landed on the Moon in 1969.', space)
        self.assertEqual(finder._route('space', space, line)[0].name, 'nasa')
        art = {'title': 'Monet', 'niche': 'art'}
        self.assertEqual([source.name for source in finder._route('art', art, archive.read_line(0, 'Monet painted lilies.', art))][:2],
                         ['met', 'aic'])
        story = [source.name for source in finder._route('story', PLAN, archive.read_line(0, 'Searchers found the tent.', PLAN))]
        self.assertEqual(story, ['commons'])   # No museums, no NASA, no Openverse (no place), no old paper.
        rocket = [source.name for source in finder._route('story', PLAN, archive.read_line(
            0, 'Some blamed a rocket launch seen in the sky.', PLAN))]
        self.assertNotIn('nasa', rocket)   # A NASA rocket never names the Dyatlov story: no request wasted.
        apollo = {'title': 'The Apollo 1 fire', 'genre': 'fear', 'era': '1967', 'resolution': 'solved'}
        self.assertEqual(archive.topic_kind(apollo), 'story')
        cabin = [source.name for source in finder._route('story', apollo, archive.read_line(
            0, 'The astronauts climbed into the capsule on the launch pad.', apollo))]
        self.assertIn('nasa', cabin)
        old = {'title': 'Titanic', 'era': '1912', 'region': 'North Atlantic', 'people': []}
        paper = [source.name for source in finder._route('story', old, archive.read_line(
            0, 'The newspaper front page told of the sinking.', old))]
        self.assertIn('ia', paper)


class Yield(unittest.TestCase):
    """More real pictures without lowering safety: thumbnails, the category tree, batched lookups, a shared cache
    and the time shared by all lines."""

    def test_thumbnails_of_a_standard_width(self):
        self.assertEqual(archive.thumb_step(1920), 1920)
        self.assertEqual(archive.thumb_step(2560), 1920)
        self.assertEqual(archive.thumb_step(4000), 3840)
        self.assertEqual(archive.thumb_step(10), 960)
        seen = []
        source = CommonsSource(routed_http({'commons': 'commons_search.json'}, seen), width=2560)
        source.search('Dyatlov tent')
        self.assertIn('iiurlwidth=1920', seen[0][0])
        tree, subs = CommonsSource(routed_http({'categorymembers': 'commons_category_tree.json'})).tree('Dyatlov Pass incident')
        self.assertEqual(subs, ["Category:Dyatlov's team grave"])
        self.assertEqual(len(tree), 8)
        pages = [item for item in tree if 'Page 384' in item.title]
        self.assertTrue(pages[0].fetch_url.split('?')[0].endswith('1920px-Dyatlov.Volume_1.Page_384.jpg'))

    def test_the_story_category_comes_from_the_article_links(self):
        seen = []
        http = routed_http({'iwlinks': 'wikipedia_commons_links.json', 'categorymembers': 'commons_category_tree.json',
                            'generator=images': '{"query": {"pages": []}}'}, seen)
        source = CommonsSource(http)
        self.assertEqual(source.linked_categories('Dyatlov Pass incident'), ['Dyatlov Pass incident'])
        finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=[source], matcher=FakeMatcher())
        lines = [archive.read_line(0, 'Searchers found the tent cut open.', PLAN)]
        pool = finder.gather(PLAN, lines)
        queries = ' | '.join(finder.report['queries'])
        self.assertIn('wikipedia commons links: Dyatlov Pass incident (1)', queries)
        self.assertIn('commons category tree: Dyatlov Pass incident (8 files, 1 subcategories)', queries)
        self.assertGreaterEqual(len(pool), 8)
        trees = [url for url, _ in seen if 'categorymembers' in url]
        self.assertIn('gcmtype=file%7Csubcat', trees[0])   # Files and subcategories in one request.

    def test_searches_go_round_the_lines(self):
        asked = []

        class Recorder(archive.Source):
            name = 'commons'

            def search(self, query, limit=20):
                asked.append(query)
                return []
        http = routed_http({})
        plan = {**PLAN, 'people': [{'name': name, 'role': 'subject', 'living': 'no'} for name in
                                   ('Igor Dyatlov', 'Zinaida Kolmogorova', 'Lyudmila Dubinina')]}
        lines = [archive.read_line(index, text, plan) for index, text in enumerate((
            'Igor Dyatlov led the group from Ivdel.', 'Zinaida Kolmogorova wrote in her diary at Vizhay.',
            'Lyudmila Dubinina was found in the ravine.'))]
        finder = ArchiveFinder(cache_dir=Path(tempfile.mkdtemp()), http=http, sources=[Recorder(http)],
                               matcher=FakeMatcher())
        finder.gather(plan, lines)
        self.assertEqual(asked[:3], ['Igor Dyatlov', 'Zinaida Kolmogorova', 'Lyudmila Dubinina'])
        self.assertEqual(len(asked), len(set(query.casefold() for query in asked)))   # No search twice.

    def test_refusals_are_remembered_across_videos(self):
        with tempfile.TemporaryDirectory() as folder:
            memory, now = Path(folder) / 'hosts.json', [1000.0]
            calls = []

            def challenge(url, headers, timeout, limit):
                calls.append(url)
                return 403, {}, b'<html>Just a moment... challenge-platform</html>'
            first = Polite(fetch=challenge, sleep=lambda seconds: None, memory=memory, wall=lambda: now[0])
            with self.assertRaises(RateLimited):
                first.get('https://www.loc.gov/photos/?q=x')
            second = Polite(fetch=challenge, sleep=lambda seconds: None, memory=memory, wall=lambda: now[0])
            with self.assertRaises(RateLimited):
                second.get('https://www.loc.gov/photos/?q=y')
            self.assertEqual(len(calls), 1)   # The next video does not ask again.
            now[0] += archive.CHALLENGE_REST + 1
            third = Polite(fetch=challenge, sleep=lambda seconds: None, memory=memory, wall=lambda: now[0])
            with self.assertRaises(RateLimited):
                third.get('https://www.loc.gov/photos/?q=z')
            self.assertEqual(len(calls), 2)   # Later it is asked again.

    def test_a_429_slows_that_host_and_thumbnails_share_it(self):
        clock, answers = Clock(), [(429, {'Retry-After': '3'}, b''), (200, {}, b'x'), (200, {}, b'y')]

        def fetch(url, headers, timeout, limit):
            return answers.pop(0)
        http = Polite(fetch=fetch, sleep=clock.sleep, clock=clock)
        http.get('https://upload.wikimedia.org/a.jpg', accept='image/*')
        self.assertGreater(http.gaps['upload.wikimedia.org'], archive.HOST_GAPS['upload.wikimedia.org'])
        http.get('https://thumb.wikimedia.org/b.jpg', accept='image/*')
        self.assertGreaterEqual(clock.slept[-1], archive.HOST_GAPS['upload.wikimedia.org'])   # One gap for both.
        http.blocked['upload.wikimedia.org'] = 'asked to wait (429)'
        with self.assertRaises(RateLimited):
            http.get('https://thumb.wikimedia.org/c.jpg', accept='image/*')

    def test_a_host_gets_the_rest_it_asked_for_and_is_then_asked_again_more_slowly(self):
        clock, calls, refusing = Clock(), [], [True]

        def fetch(url, headers, timeout, limit):
            calls.append(url)
            return (429, {'Retry-After': '10'}, b'') if refusing[0] else (200, {}, b'x')
        http = Polite(fetch=fetch, sleep=clock.sleep, clock=clock)
        with self.assertRaises(RateLimited):
            http.get('https://upload.wikimedia.org/a.jpg', accept='image/*')
        self.assertEqual([wait for wait in clock.slept if wait >= 10], [10.0, 30.0])   # Longer with every refusal.
        refused = len(calls)
        self.assertEqual(http.resting(), {'upload.wikimedia.org': archive.COOL_DOWN})
        clock.now += archive.COOL_DOWN - 1
        self.assertEqual(http.wake(), [])   # Not a second sooner than it wanted.
        with self.assertRaises(RateLimited):
            http.get('https://upload.wikimedia.org/a.jpg', accept='image/*')
        self.assertEqual(len(calls), refused)
        clock.now, refusing[0] = clock.now + 1, False
        self.assertEqual((http.wake(), http.resting()), (['upload.wikimedia.org'], {}))
        self.assertEqual(http.get('https://upload.wikimedia.org/a.jpg', accept='image/*')[0], 200)
        self.assertGreaterEqual(http.gaps['upload.wikimedia.org'], archive.MAX_GAP / 2)

    def test_a_rest_from_an_earlier_video_ends_when_that_host_said(self):
        with tempfile.TemporaryDirectory() as folder:
            clock, memory = Clock(), Path(folder) / 'hosts.json'
            memory.write_text(json.dumps({'upload.wikimedia.org': {'until': 1300.0, 'why': 'asked to wait (429)'}}), encoding='utf-8')
            http = Polite(fetch=lambda *args: (200, {}, b'x'), sleep=clock.sleep, clock=clock, memory=memory, wall=lambda: 1000.0 + clock.now)
            with self.assertRaises(RateLimited):
                http.get('https://upload.wikimedia.org/a.jpg', accept='image/*')
            self.assertEqual(http.resting(), {'upload.wikimedia.org': 300.0})
            clock.now = 301.0
            self.assertEqual(http.wake(), ['upload.wikimedia.org'])
            self.assertEqual(http.get('https://upload.wikimedia.org/a.jpg', accept='image/*')[0], 200)

    def test_a_refused_photo_does_not_use_up_the_photos_of_the_video(self):
        """25 December 2026: the first refusal burned all 90 downloads of a video on photos nobody had even asked for, so
        the search came back empty after every wait although the site was serving again."""
        clock, refusing, asked = Clock(), [True], []
        items = [candidate(n, f'File:Dyatlov Pass {n}.jpg', year=1959, description='Dyatlov Pass 1959') for n in range(1, 7)]
        bodies = {item.key: noise_jpeg(n) for n, item in enumerate(items, 1)}

        def fetch(url, headers, timeout, limit):
            asked.append(url)
            return (429, {'Retry-After': '10'}, b'') if refusing[0] else (200, {'Content-Type': 'image/jpeg'}, bodies[url])
        with tempfile.TemporaryDirectory() as folder:
            http = Polite(fetch=fetch, sleep=clock.sleep, clock=clock, budget=5)
            finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[], matcher=FakeMatcher(), downloads=4)
            self.assertEqual([finder.check(item) for item in items], [None] * 6)
            self.assertEqual(finder.downloads_left, 4)   # Nothing was downloaded, so nothing was used up.
            clock.now, refusing[0] = clock.now + archive.COOL_DOWN, False
            self.assertEqual(finder.wake(), ['upload.wikimedia.org'])
            got = [finder.check(item) is not None for item in items]
            self.assertEqual(got, [True] * 4 + [False] * 2)   # The limit itself still holds.

    def test_a_topic_picture_must_pass_the_clip_check(self):
        plan = {'title': 'How the pyramids were built', 'niche': 'history facts', 'subject': 'pyramids',
                'genre': 'explainer'}
        self.assertFalse(archive.is_story(plan))
        items = [candidate(1, 'File:Great Pyramid of Giza 1880.jpg', year=1880, description='The Great Pyramid, Egypt')]
        lines = [{'line': 'The Great Pyramid of Giza was built about 4500 years ago.', 'picture': 'great pyramid giza'}]
        for own, used in ((-2.0, True), (-6.0, False)):
            with self.subTest(own=own), tempfile.TemporaryDirectory() as folder:
                finder = finder_for(items, {items[0].key: noise_jpeg(1)}, folder, matcher=FakeMatcher(own=own))
                self.assertEqual(finder.plan_video(plan, lines)[0] is not None, used)
                self.assertEqual(finder.report['kind'], 'history')
                self.assertFalse(finder.report['story'])
        row = {'meta': {'score': 1.0}, 'era': 0.0, 'size': 0.0}
        self.assertTrue(archive.combine(row, None, have_matcher=False, need_clip=True)[1])
        self.assertFalse(archive.combine(row, None, have_matcher=False)[1])


if __name__ == '__main__':
    unittest.main()
