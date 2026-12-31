"""youtuber/places.py: which place each name of the narration is, for the map. Offline: the pages below are Wikipedia's own
answers of 22 December 2026 (title, short description, coordinates), the articles are cut down to a few of their links."""
from __future__ import annotations

import json
import logging
import unittest
import urllib.parse
from unittest import mock

import topicbank
from youtuber import cards_map, cards_plan, places

# title: (description, lat, lon, type, dim, country)
PAGES = {
    'Dyatlov Pass incident': ('1959 unsolved deaths in the Soviet Union', 61.75444444, 59.445, 'event', '5000', 'RU'),
    'Yekaterinburg': ('City in Sverdlovsk Oblast, Russia', 56.83555556, 60.61277778, 'city', '10000', 'RU'),
    'École Polytechnique Fédérale de Lausanne': ('Public university in Lausanne, Switzerland', 46.52027778, 6.56555556, 'edu', '1000', 'CH'),
    'Ural State Technical University': ('University in Yekaterinburg, Russia', 56.844, 60.6539, 'edu', '1000', 'RU'),
    'Serov (town)': ('Town in Sverdlovsk Oblast, Russia', 59.6, 60.56666667, None, '1000', None),
    'Ivdel': ('Town in Sverdlovsk Oblast, Russia', 60.68333333, 60.41666667, None, '1000', None),
    'Kholat Syakhl': ('Mountain in Russia', 61.755, 59.4225, 'mountain', '10000', None),
    'Ural Mountains': ('Mountain range in Eurasia', 60, 59, None, '1250000', 'RU'),
    'Mary Celeste': ('Ship found abandoned in the Atlantic Ocean in 1872', None, None, None, None, None),
    'Azores': ('Portuguese archipelago in the North Atlantic', 38.66, -28.07, 'adm1st', '100000', 'PT'),
    'Nova Scotia': ('Province of Canada', 45, -63, 'adm1st', '3000000', 'CA'),
    'New York City': ('Most populous city in the United States', 40.7128, -74.0061, 'city', '10000', 'US'),
    'Gibraltar': ('British Overseas Territory in Iberia', 36.14, -5.35, 'city', '10000', 'GI'),
    'Genoa': ('Largest city in Liguria, Italy', 44.40722222, 8.93388889, 'city', '10000', 'IT'),
    'Flannan Isles Lighthouse': ('Lighthouse off the northwest coast of Scotland', 58.28805556, -7.58805556, 'landmark', '1000', 'GB'),
    'Flannan Isles': ('Islands in the Outer Hebrides, Scotland', 58.28333333, -7.58333333, 'isle', '10000', 'GB'),
    'Breasclete': ('Village in the Outer Hebrides, Scotland', 58.21833333, -6.74305556, None, '1000', None),
    'Isle of Lewis': ('Region of Lewis and Harris island, Scotland', 58.2, -6.6, None, '1000', None),
    'Scotland': ('Country within the United Kingdom', 57, -4, 'country', '1000000', 'GB'),
    'Philadelphia': ('Most populous city in Pennsylvania, US', 39.9528, -75.1636, 'city', '10000', 'US'),
    'Hinterkaifeck murders': ('Unsolved 1922 killings in Germany', 48.59444444, 11.32222222, 'landmark', '1000', 'DE'),
    'Munich': ('Capital of Bavaria, Germany', 48.1375, 11.575, None, '1000', None),
    'Bavaria': ('State in Germany', 49, 11.5, 'adm1st', '100000', 'DE'),
    'Ingolstadt': ('City in Bavaria, Germany', 48.76305556, 11.425, 'city', '10000', 'DE'),
    'Waidhofen, Bavaria': ('Municipality in Bavaria, Germany', 48.57916667, 11.33888889, None, '1000', None),
    'Gröbern': ('Ortsteil of Muldestausee in Saxony-Anhalt, Germany', 51.68333333, 12.45, None, '1000', None),
    'Villisca axe murders': ('1912 killing spree in Iowa, US', 40.9308091, -94.9739235, None, '1000', None),
    'Villisca, Iowa': ('City in Iowa, United States', 40.92916667, -94.98111111, 'city', '10000', 'US'),
    'Clarinda, Iowa': ('City in Iowa, United States', 40.74611111, -95.03583333, 'city', '10000', 'US'),
    'Red Oak, Iowa': ('City in Iowa, United States', 41.01416667, -95.225, 'city', '10000', 'US'),
    'Paris, Texas': ('City in Texas, United States', 33.63888889, -95.54611111, None, '1000', 'US'),
    'Moscow': ('Capital and most populous city of Russia', 55.75583333, 37.61777778, None, '1000', 'RU'),
}
REDIRECTS = {'Dyatlov Pass': 'Dyatlov Pass incident', 'EPFL': 'École Polytechnique Fédérale de Lausanne', 'Villisca': 'Villisca, Iowa',
             'Hinterkaifeck': 'Hinterkaifeck murders'}
DISAMBIGUATION = {'Sverdlovsk', 'New York', 'Red Oak'}

DYATLOV = ('[[Kholat Syakhl]] in the [[Ural Mountains#Northern Ural|Northern Urals]]<ref>{{cite|location=[[Moscow]]}}</ref> '
           '[[Ural State Technical University|Ural Polytechnical Institute]] [[Yekaterinburg|Sverdlovsk]] to [[Ivdel]] and '
           '[[Serov (town)|Serov]] [[Ural Mountains]] [[EPFL]] [[File:Dyatlov Pass 02.jpg|thumb|A view]]')
DYATLOV_CASE = 'The Dyatlov group left Sverdlovsk city by train. They took a lorry to Vizhai, a village.\nIgor Dyatlov led them to Ivdel.'


class Wikipedia:
    """Answers as the Action API does; keeps what was asked."""

    def __init__(self, wikitext: str = '', pages=None, fail_at: int = 0, status: int = 200, redirects=None):
        self.wikitext, self.pages, self.fail_at, self.status = wikitext, {**PAGES, **(pages or {})}, fail_at, status
        self.redirects = {**REDIRECTS, **(redirects or {})}
        self.asked, self.headers = [], []

    def __call__(self, url: str, headers: dict):
        params = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        self.asked.append(params)
        self.headers.append(headers)
        if len(self.asked) == self.fail_at:
            if self.status == 200:
                raise OSError('no network')
            return self.status, b'', 5.0
        moved, rows = [], {}
        for title in params['titles'].split('|'):
            end = self.redirects.get(title, title)
            fragment = isinstance(end, tuple)
            if fragment:
                end = end[0]
            if end != title:
                moved.append({'from': title, 'to': end, **({'tofragment': 'Places'} if fragment else {})})
            row = rows.setdefault(end, {'title': end})
            if end in DISAMBIGUATION:
                row.update(description='Topics referred to by the same term', pageprops={'disambiguation': ''})
            elif end not in self.pages:
                row['missing'] = True
            else:
                what, lat, lon, kind, dim, country = self.pages[end]
                row['description'] = what
                if lat is not None:
                    spot = {'lat': lat, 'lon': lon, 'primary': True, 'dim': dim, 'globe': 'earth', 'type': kind, 'country': country}
                    row['coordinates'] = [{key: value for key, value in spot.items() if value is not None}]
                if 'revisions' in params['prop']:
                    row['revisions'] = [{'slots': {'main': {'content': self.wikitext}}}]
        return 200, json.dumps({'query': {'redirects': moved, 'pages': list(rows.values())}}).encode()


def script(*lines: str) -> list[dict]:
    return [{'segments': [{'beat': 'open', 'lines': list(lines[:1])}, {'beat': 'story', 'lines': list(lines[1:])}]}]


def names(answer) -> list[str]:
    return [place['name'] for place in answer[0]]


class FiveStories(unittest.TestCase):
    def test_dyatlov_pass(self):
        wikipedia = Wikipedia(DYATLOV)
        found, note = places.story_places(DYATLOV_CASE, 'Dyatlov Pass incident', script(
            'It stood on Kholat Syakhl, in the northern Urals.', 'The hikers were from the Ural Polytechnical Institute.',
            'The group boarded a train out of Sverdlovsk.', 'A lorry carried them north to Vizhai.', 'They had slept in Ivdel.',
            'In Serov they waited.', 'Dyatlov had promised a telegram.', 'Researchers at EPFL modelled the slab.',
            'The slope of Kholat Syakhl is bare.', 'Today it is called Dyatlov Pass.', 'Moscow kept silent.'), fetch=wikipedia)
        # Sverdlovsk is the town the article links by that name; Vizhai has no article; the pass is a mile from the mountain.
        self.assertEqual([place['name'] for place in found], ['Kholat Syakhl', 'Sverdlovsk', 'Ivdel', 'Serov'])
        self.assertAlmostEqual(found[1]['lat'], 56.8356, 3)
        self.assertTrue(all(set(place) == {'name', 'lat', 'lon'} for place in found))
        self.assertIn('Sverdlovsk', note)
        self.assertEqual(len(wikipedia.asked), 2)
        self.assertNotIn('Moscow', wikipedia.asked[1]['titles'])  # Only a publisher's town, in a footnote.

    def test_the_pass_itself_when_the_mountain_is_not_named(self):
        found = places.story_places(DYATLOV_CASE, 'Dyatlov Pass incident', script(
            'Nine hikers died near the Dyatlov Pass.', 'They came from Ivdel.'), fetch=Wikipedia(DYATLOV))
        self.assertEqual(names(found), ['Dyatlov Pass', 'Ivdel'])

    def test_mary_celeste_is_a_ship(self):
        text = '[[Azores]] [[Genoa]] [[Gibraltar]] [[Spencers Island]] [[Mary Celeste]]'
        case = 'The ship had left New York City for Genoa on November 7.'
        found = places.story_places(case, 'Mary Celeste', script(
            'The Mary Celeste left New York for Genoa.', 'Nobody was found in Mary Celeste.', 'She drifted near the Azores.',
            'The hearing was in Gibraltar.'), fetch=Wikipedia(text))
        self.assertEqual(names(found), ['Genoa', 'Gibraltar'])  # New York is 5,800 km from both: nothing vouches for it.
        ship = {'Mary Celeste': ('Ship found abandoned in the Atlantic Ocean in 1872', 18.6, -73.2, None, '1000', 'HT')}
        found = places.story_places(case, 'Mary Celeste', script('Nobody was found in Mary Celeste.'), fetch=Wikipedia(text, ship))
        self.assertEqual(found[0], [])

    def test_flannan_isles(self):
        text = '[[Flannan Isles]] [[Scotland]] [[Breasclete]] [[Isle of Lewis|Lewis]] [[Philadelphia]]'
        found = places.story_places('', 'Flannan Isles Lighthouse', script(
            'Three keepers vanished from the Flannan Isles.', 'The Flannan Isles Lighthouse was dark.',
            'The boat left Breasclete, on Lewis, in Scotland.', 'A ship from Philadelphia had passed.'), fetch=Wikipedia(text))
        self.assertEqual(names(found), ['Flannan Isles', 'Breasclete'])

    def test_hinterkaifeck(self):
        text = '[[Munich]] [[Bavaria]] [[Waidhofen, Bavaria|Waidhofen]] [[Ingolstadt]]'
        case = 'The farmstead is known as Hinterkaifeck. It lay near Gröbern.\nAndreas Gruber was the farmer.'
        wikipedia = Wikipedia(text)
        found = places.story_places(case, 'Hinterkaifeck', script(
            'Six people were killed at Hinterkaifeck.', 'It is north of Munich, in Bavaria.', 'He was seen in Gröbern.',
            'The dead of Hinterkaifeck were buried in Waidhofen.', 'She came from Ingolstadt.'), fetch=wikipedia)
        # Wikipedia's Gröbern is another one, 340 km away.
        self.assertIn('Gröbern', wikipedia.asked[1]['titles'])
        self.assertEqual(names(found), ['Hinterkaifeck', 'Munich', 'Ingolstadt'])

    def test_villisca(self):
        text = '[[Villisca, Iowa]] [[Clarinda, Iowa|Clarinda]] [[Illinois]]'
        case = 'The murders happened in Villisca, Iowa. The trial was held in Red Oak, Iowa.\nJosiah Moore was well liked.'
        found = places.story_places(case, 'Villisca axe murders', script(
            'Eight people died in Villisca, Iowa.', 'Josiah Moore locked the door.', 'The Villisca Axe Murder House still stands.',
            'The trial opened in Red Oak.', 'Dogs were sent to Clarinda.'), fetch=Wikipedia(text))
        self.assertEqual(names(found), ['Villisca', 'Red Oak', 'Clarinda'])


class WrongPlaces(unittest.TestCase):
    def find(self, wikitext, *lines, case='', pages=None, redirects=None):
        with self.subTest(lines=lines):
            return names(places.story_places(case, 'Dyatlov Pass incident', script(*lines),
                                             fetch=Wikipedia(wikitext, pages, redirects=redirects)))

    def test_a_person_with_the_name_of_a_town(self):
        self.assertEqual(self.find('[[Serov (town)|Serov]] [[Ivdel]]', 'Ivan Serov lived in Ivdel.', 'They asked Serov.'), ['Ivdel'])
        self.assertEqual(self.find('[[Serov (town)|Serov]] [[Ivdel]]', 'They took Serov Petrov to Ivdel.'), ['Ivdel'])
        self.assertEqual(self.find('[[Serov (town)|Serov]] [[Ivdel]]', 'They asked Serov in Ivdel.', case='Ivan Serov signed it.'),
                         ['Ivdel'])
        self.assertEqual(self.find('[[Serov (town)|Serov]] [[Valentin Serov|Serov]] [[Ivdel]]', 'From Ivdel to Serov.'), ['Ivdel'])

    def test_another_town_of_the_same_name(self):
        far = {'Ivdel': ('Town in Oregon, United States', 44.0, -120.0, 'city', '10000', 'US')}
        self.assertEqual(self.find('[[Ivdel]]', 'They slept in Ivdel.', pages=far), [])
        two = {'Ivdel, Perm': ('Village in Perm Krai, Russia', 59.0, 57.0, None, '1000', 'RU')}
        self.assertEqual(self.find('[[Ivdel]] [[Ivdel, Perm]]', 'They slept in Ivdel.', pages=two), [])
        # The article links Paris, the voice says which Paris it means.
        near = {'Paris': ('Town in Russia', 61.0, 60.0, 'city', '10000', 'RU')}
        self.assertEqual(self.find('[[Paris]]', 'He wrote from Paris, Texas.', pages=near), [])
        self.assertEqual(self.find('[[Paris]]', 'He wrote from Paris.', pages=near), ['Paris'])

    def test_a_name_the_article_does_not_link(self):
        near = {'Burmantovo': ('Settlement in Russia', 61.3, 60.4, None, '1000', 'RU')}
        line = 'They drove to Burmantovo.'
        self.assertEqual(self.find('', line, case='They stayed in Burmantovo.', pages=near), ['Burmantovo'])
        self.assertEqual(self.find('', line, pages=near), [])  # The article does not know it.
        self.assertEqual(self.find('', line, case='They met Burmantovo.', pages=near), [])  # Never said as a place.
        other = {'Burmantovo': ('Settlement in Kazakhstan', 61.3, 60.4, None, '1000', 'KZ')}
        self.assertEqual(self.find('', line, case='They stayed in Burmantovo.', pages=other), [])
        # It leads to an article called something else, or to a part of one.
        self.assertEqual(self.find('', line, case='They stayed in Burmantovo.', redirects={'Burmantovo': 'Ivdel'}), [])
        self.assertEqual(self.find('[[Burmantovo]]', line, redirects={'Burmantovo': ('Ivdel', 'Places')}), [])

    def test_wide_areas_and_things_are_no_dot(self):
        pages = {'Komi': ('Republic of Russia', 62, 59, None, '1000', 'RU'), 'Lozva': ('River in Russia', 61, 60, None, '1000', 'RU'),
                 'Vostok': ('Ship built in Russia', 61, 60, None, '1000', 'RU'), 'Ural': ('Region', 61, 60, None, '900000', 'RU')}
        text = '[[Komi]] [[Lozva]] [[Vostok]] [[Ural]] [[Ural Mountains]] [[Ural State Technical University]]'
        self.assertEqual(self.find(text, 'They went to Komi.', 'They reached Lozva.', 'They sailed in Vostok.', 'It was in Ural.',
                                   'In the Ural Mountains it snowed.', 'He was at Ural State Technical University.', pages=pages), [])

    def test_a_person_named_in_the_title(self):
        page = {'Disappearance of Frederick Valentich': ('1978 disappearance in Australia', -39.0, 143.5, None, '1000', 'AU')}
        found = places.story_places('', 'Disappearance of Frederick Valentich', script(
            'Nothing came from Frederick Valentich.', 'Something was wrong near Frederick Valentich.'), fetch=Wikipedia('', page))
        self.assertEqual(found[0], [])


class Requests(unittest.TestCase):
    LINES = script('They slept in Ivdel.')

    def test_two_requests_with_the_generic_agent(self):
        wikipedia = Wikipedia(DYATLOV)
        places.story_places('', 'Dyatlov Pass incident', self.LINES, fetch=wikipedia)
        self.assertEqual(len(wikipedia.asked), 2)
        for asked, headers in zip(wikipedia.asked, wikipedia.headers):
            self.assertEqual((asked['action'], asked['redirects'], asked['colimit']), ('query', '1', 'max'))
            self.assertIn('coordinates', asked['prop'])
            self.assertEqual(headers['User-Agent'], topicbank.USER_AGENT)

    def test_at_most_fifty_titles(self):
        towns = [f'Town{chr(97 + one)}{chr(97 + two)}' for one in range(8) for two in range(10)]
        wikipedia = Wikipedia(' '.join(f'[[{town}]]' for town in towns))
        places.story_places('', 'Dyatlov Pass incident', script(*(f'They went to {town}.' for town in towns)), fetch=wikipedia)
        self.assertEqual(len(wikipedia.asked), 2)
        self.assertEqual(len(wikipedia.asked[1]['titles'].split('|')), 50)

    def test_any_failure_gives_no_places_and_a_note(self):
        logging.getLogger('youtuber.places').setLevel(logging.CRITICAL)
        self.addCleanup(logging.getLogger('youtuber.places').setLevel, logging.NOTSET)
        broken = lambda url, headers: (200, b'<html>')
        for fetch in (Wikipedia(DYATLOV, fail_at=1), Wikipedia(DYATLOV, fail_at=2), Wikipedia(DYATLOV, fail_at=1, status=429),
                      Wikipedia(DYATLOV, fail_at=2, status=503), broken):
            found, note = places.story_places('', 'Dyatlov Pass incident', self.LINES, fetch=fetch)
            self.assertEqual(found, [])
            self.assertTrue(note.startswith('No map:'), note)
        for case, wiki, chapters in (('', '', self.LINES), (None, None, None), ('', 'Dyatlov Pass incident', []),
                                     ('', 'No such article', self.LINES), ('', 'Dyatlov Pass incident', script('Nobody spoke.'))):
            wikipedia = Wikipedia(DYATLOV)
            found, note = places.story_places(case, wiki, chapters, fetch=wikipedia)
            self.assertEqual((found, note[:7]), ([], 'No map:'))
            self.assertLess(len(wikipedia.asked), 2)

    def test_the_live_way_waits_between_its_requests_and_has_a_time_limit(self):
        wikipedia, waits = Wikipedia(DYATLOV), []

        def live(url, headers, timeout):
            waits.append(('asked', timeout))
            return wikipedia(url, headers)
        with mock.patch.object(topicbank, 'wiki_fetch', live), mock.patch.object(places.time, 'sleep', waits.append):
            found, _ = places.story_places('', 'Dyatlov Pass incident', self.LINES)
        self.assertEqual([place['name'] for place in found], ['Ivdel'])
        self.assertEqual(waits, [('asked', places.TIMEOUT), topicbank.FEAR_WIKI_GAP, ('asked', places.TIMEOUT)])


class OnTheMap(unittest.TestCase):
    def test_the_planner_takes_them(self):
        from youtuber import editstyle
        text = 'The group boarded a train out of Sverdlovsk and reached Ivdel in the night, tired and cold.'
        found, _ = places.story_places('', 'Dyatlov Pass incident', script(text), fetch=Wikipedia(DYATLOV))
        self.assertEqual(len(cards_map._checked(found)), 2)
        rows = cards_plan.candidates([{'text': text, 'start': 0.0, 'end': 9.0}], [], editstyle.load('unsolved_mystery'),
                                     places=found, maps=True)
        card = next(row for row in rows if row['type'] == 'map')
        self.assertEqual([place['name'] for place in card['args']['places']], ['Sverdlovsk', 'Ivdel'])


if __name__ == '__main__':
    unittest.main()
