"""Fear ideas in the idea bank (PLAN 8): Wikipedia seeds, the hard safety gate, fear ranking and the case file.

A fake Claude, a fake Wikipedia and a fake clock: no network, no credits, nothing really waits.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.parse

import topicbank
from topicbank import (CASE_FILE_CHARS, EXPLAINER_FORMATS, FEAR_FORMATS, FEAR_TOPIC_SCHEMA, FEAR_TOPIC_SYSTEM, FORMATS,
                       IDEA_SCHEMA, TOPIC_SCHEMA, TOPIC_SYSTEM, USER_AGENT, TopicBank, clean_idea, fear_score,
                       fear_site_for, fear_views, in_season, trim_case_file, wiki_contact)
from test_topicbank import FakeClock, FakeEngine

SEPTEMBER = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
MARCH = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
NICHE = 'ghost stories and unsolved mysteries'


def months(base, **special):
    """Twelve monthly view counts of `base`, with some months (m1 to m12) set apart."""
    return [special.get(f'm{month}', base) for month in range(1, 13)]


# Fixture articles. Mary Celeste's short description and categories are as the live API gave them (2026-12-20).
ARTICLES = {
    'Mary Celeste': {
        'about': 'Ship found abandoned in the Atlantic Ocean in 1872', 'class': 'FA', 'length': 62_848,
        'cats': ['1861 establishments in Nova Scotia', '1861 ships', '1870s missing person cases', 'Ghost ships',
                 'Maritime folklore', 'Maritime incidents in December 1872', 'Maritime incidents in January 1885',
                 'Mass disappearances', 'Missing person cases in the United States', 'Unexplained disappearances'],
        'living': [('Brian Dunning (author)', 'American writer, producer and podcaster (born 1965)')],
        'views': months(60_000)},
    'Murder of Ada Example': {
        'about': '1995 murder in Ohio, United States', 'class': 'B', 'length': 30_000,
        'cats': ['1995 murders in the United States', 'Unsolved murders in the United States'], 'views': months(20_000)},
    'Example Hall': {
        'about': 'Country house in Norfolk, England', 'class': 'C', 'length': 25_000,
        'cats': ['Child murder in England', 'Reportedly haunted locations in England'], 'views': months(9_000)},
    'Killing of Tom Sample': {
        'about': 'Unsolved 1962 killing in Kent, England', 'class': 'GA', 'length': 40_000,
        'cats': ['1962 murders in the United Kingdom', 'Unsolved murders in England'],
        'living': [('John Sample', 'English man acquitted of the 1962 killing')], 'views': months(15_000)},
    'Flannan Isles Lighthouse': {
        'about': 'Lighthouse in the Outer Hebrides, Scotland', 'class': 'B', 'length': 31_000,
        'cats': ['1900 in Scotland', 'Missing person cases in Scotland', 'Unexplained disappearances'],
        'views': months(25_000, m12=40_000)},
    'Bell Witch': {
        'about': 'Poltergeist legend from Tennessee', 'class': 'C', 'length': 28_000,
        'cats': ['American ghosts', 'Tennessee folklore'], 'views': months(30_000, m10=60_000)},
    'Lantern Road': {
        'about': 'Reportedly haunted road in Ohio', 'class': 'C', 'length': 28_000,
        'cats': ['American ghosts', 'Ohio folklore'], 'views': months(30_000)},
    'The Amityville Horror': {
        'about': '1977 book by Jay Anson', 'class': 'C', 'length': 42_663,
        'cats': ['American ghosts', 'Amityville, New York'], 'views': months(50_000)},
}
REDIRECTS = {'Amityville Horror': 'The Amityville Horror'}
SEARCH = {'flannan keepers mystery': 'Flannan Isles Lighthouse'}
SEEDS = {
    'List of ghosts': [('Bell Witch', 'Poltergeist legend from Tennessee', 'C', 28_000),
                       ('Haunted Child Doll', 'Doll said to be haunted by a child', 'Start', 9_000),
                       ('Ghost', 'Soul of a dead person', 'B', 90_000),
                       ('Charles Example', 'English novelist (1812–1870)', 'FA', 120_000),   # A list links to anything.
                       ('Ghost Town Gazette', 'Newspaper about ghosts', 'Start', 1_200)],    # Too short for a story.
    'Category:Ghosts': [('Lantern Road', 'Reportedly haunted road in Ohio', 'C', 28_000),
                        ('Category:Ghosts by country', None, None, None),
                        ('Category:2010s ghost sightings', None, None, None)],
    'List of unsolved murders (before 1900)': [('Murder of Ada Example', '1995 murder in Ohio, United States', 'B', 30_000),
                                               ('Hinterkaifeck murders', 'Unsolved 1922 killings in Germany', 'GA', 40_000),
                                               ('List of things', 'Wikimedia list article', 'List', 9_000)],
}


def idea(topic, wikipedia, *, pillar='hauntings and haunted places', form='haunted_place', hook=8, **extra):
    row = {'topic': topic, 'angle': f'The record of {topic}', 'pillar': pillar, 'format': form, 'lane': 'core',
           'timing': 'evergreen', 'month': 0, 'hook_promise': 'A detail', 'payoff': 'The open question',
           'evidence': [], 'wikipedia': wikipedia, 'fit': 8, 'hookability': hook, 'demand_guess': 6, 'sensitive': True}
    row.update(extra)
    return row


GATE_IDEAS = [
    idea('The ship found sailing with nobody aboard', 'Mary Celeste', pillar='disappearances', form='disappearance'),
    idea('The Ohio murder nobody solved', 'Murder of Ada Example', pillar='unsolved murders', form='unsolved_case'),
    idea('The house with a dark past', 'Example Hall'),
    idea('The Kent killing of 1962', 'Killing of Tom Sample', pillar='unsolved murders', form='unsolved_case'),
    idea('Three keepers gone from a lighthouse', 'Flannan Isles Lighthouse', pillar='disappearances', form='disappearance'),
]


class FakeWiki:
    """Answers the Action API and the pageviews API like Wikipedia, and records every request with its time."""

    def __init__(self, clock, articles=None, *, statuses=None, down=False):
        self.clock, self.articles = clock, dict(ARTICLES if articles is None else articles)
        self.statuses = {key: list(value) for key, value in (statuses or {}).items()}  # Text in URL -> answers in turn.
        self.down, self.calls = down, []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers), self.clock()))
        if self.down:
            raise OSError('offline')
        for key, answers in self.statuses.items():
            if key in url and answers:
                return answers.pop(0)
        if 'wikimedia.org/api/rest_v1/metrics/pageviews' in url:
            return self.pageviews(url)
        if url.startswith('https://api.stackexchange.com/'):
            return 200, b'{"items": []}'
        assert url.startswith('https://en.wikipedia.org/w/api.php?'), url
        query = dict(urllib.parse.parse_qsl(url.split('?', 1)[1]))
        assert query['action'] == 'query' and query['format'] == 'json' and query['formatversion'] == '2', query
        if query.get('list') == 'search':
            hit = SEARCH.get(query['srsearch'].casefold())
            return self.answer({'search': [{'ns': 0, 'title': hit}] if hit else []})
        if query.get('generator') == 'links' and 'clcategories' in query:
            return self.living(query['titles'])
        if query.get('generator') in ('links', 'categorymembers'):
            return self.seeds(query.get('titles') or query.get('gcmtitle'))
        if query.get('prop') == 'extracts':
            return self.extract(query['titles'])
        return self.meta(query['titles'].split('|'))

    @staticmethod
    def answer(part):
        return 200, json.dumps({'batchcomplete': True, 'query': part}).encode()

    def page(self, title):
        row = self.articles[title]
        return {'ns': 0, 'title': title, 'length': row['length'],
                'pageprops': {'wikibase-shortdesc': row['about']},
                'pageassessments': {'Paranormal': {'class': row['class'], 'importance': 'Mid'}},
                'categories': [{'ns': 14, 'title': f'Category:{name}'} for name in row['cats']]}

    def meta(self, titles):
        redirects = [{'from': title, 'to': REDIRECTS[title]} for title in titles if title in REDIRECTS]
        pages = []
        for title in titles:
            title = REDIRECTS.get(title, title)
            pages.append(self.page(title) if title in self.articles else {'ns': 0, 'title': title, 'missing': True})
        return self.answer({'redirects': redirects, 'pages': pages})

    def living(self, title):
        people = self.articles.get(title, {}).get('living', [])
        pages = [{'ns': 0, 'title': 'Some Town', 'pageprops': {'wikibase-shortdesc': 'Town in England'}}]
        pages += [{'ns': 0, 'title': name, 'categories': [{'ns': 14, 'title': 'Category:Living people'}],
                   'pageprops': {'wikibase-shortdesc': about}} for name, about in people]
        return self.answer({'pages': pages})

    def seeds(self, source):
        pages = []
        for title, about, quality, length in SEEDS.get(source, []):
            if title.startswith('Category:'):
                pages.append({'ns': 14, 'title': title})
            else:
                pages.append({'ns': 0, 'title': title, 'length': length, 'pageprops': {'wikibase-shortdesc': about},
                              'pageassessments': {'Paranormal': {'class': quality}}})
        return self.answer({'pages': pages})

    def extract(self, title):
        title = REDIRECTS.get(title, title)
        if title not in self.articles:
            return self.answer({'pages': [{'ns': 0, 'title': title, 'missing': True}]})
        body = '\n\n'.join(f'Paragraph {n} of the record. ' + 'The keepers kept a log. ' * 30 for n in range(40))
        text = f'{title} is a case.\n\n{body}\n\n\nSee also\nAnother article\n\nReferences\nA book'
        return self.answer({'pages': [{'ns': 0, 'title': title, 'extract': text}]})

    def pageviews(self, url):
        title = urllib.parse.unquote(url.split('/user/', 1)[1].split('/monthly/', 1)[0]).replace('_', ' ')
        if title not in self.articles:
            return 404, b''
        items = [{'timestamp': f'2026{month:02d}0100', 'views': views}
                 for month, views in enumerate(self.articles[title]['views'], 1)]
        return 200, json.dumps({'items': items}).encode()

    def to(self, part):
        return [call for call in self.calls if part in call[0]]

    def wiki_calls(self):
        return [call for call in self.calls if 'wikipedia.org' in call[0] or 'wikimedia.org' in call[0]]


class FearBankCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / 'topics'
        self.clock = FakeClock(SEPTEMBER)
        self.wiki = FakeWiki(self.clock)
        self.bank = self.new_bank()
        # Nothing here may touch the network.
        for target in ('topicbank.http_fetch', 'topicbank.wiki_fetch', 'urllib.request.urlopen'):
            blocker = patch(target, side_effect=AssertionError('a test tried to use the network'))
            blocker.start()
            self.addCleanup(blocker.stop)

    def new_bank(self, contact=''):
        return TopicBank(self.folder, clock=self.clock, sleep=self.clock.sleep, contact=contact)

    def refresh(self, ideas=GATE_IDEAS, niche=NICHE, **options):
        self.engine = FakeEngine({'pillars': ['hauntings and haunted places'], 'ideas': ideas})
        return self.bank.refresh(niche, self.engine, None, self.wiki, **options)

    def saved(self, niche=NICHE):
        return json.loads(self.bank.path(niche).read_text(encoding='utf-8'))

    def stored(self, title, niche=NICHE):
        return next(row for row in self.saved(niche)['ideas'] if title in (row['wiki_title'], row['wikipedia']))

    def offered(self, niche=NICHE):
        return [card['topic'] for card in self.bank.payload(niche, shown=500)['ideas']]


class ReadersTests(FearBankCase):
    def test_a_story_that_is_on_no_list_is_counted_once(self):
        # 29 December 2026: a second version of the Lady Be Good was rated as a story nobody had counted.
        self.assertEqual(self.bank.readers('Mary Celeste', self.wiki), 60_000)
        asked = len(self.wiki.wiki_calls())
        self.assertEqual((self.bank.readers('Mary Celeste', self.wiki), len(self.wiki.wiki_calls())), (60_000, asked))   # Remembered.
        self.assertIsNone(self.bank.readers('', self.wiki))
        self.assertEqual(len(self.wiki.wiki_calls()), asked)

    def test_without_a_network_nobody_can_say(self):
        self.wiki.down = True
        self.assertIsNone(self.bank.readers('Mary Celeste', self.wiki))


class YearTests(unittest.TestCase):
    def test_the_year_a_wreck_was_found_is_not_the_year_it_was_lost(self):
        # 29 December 2026: the USS Indianapolis (1945) was refused as "less than 40 years old".
        record = {'title': 'USS Indianapolis (CA-35)', 'about': 'Portland-class heavy cruiser of the United States Navy', 'living': False,
                  'cats': ['1931 ships', '2017 archaeological discoveries', 'Maritime incidents in July 1945', 'Shipwreck discoveries by Paul Allen']}
        self.assertEqual(topicbank.event_year(record), 1945)
        self.assertEqual(topicbank.gate_reason({'pillar': 'unexplained deaths and survival'}, record, 1986), '')
        # With no other year it still counts, and a recent death stays refused whatever was found when.
        self.assertEqual(topicbank.event_year({**record, 'cats': ['2017 archaeological discoveries']}), 2017)
        recent = {**record, 'cats': ['1995 murders in the United States', '2017 archaeological discoveries']}
        self.assertEqual(topicbank.gate_reason({'pillar': 'unsolved murders'}, recent, 1986), 'less than 40 years old')


class KindOfStoryTests(unittest.TestCase):
    """1 January 2027: "horror crime" was typed, found the article "Horror fiction" and was told as a true story."""

    def reason(self, about, title='Example'):
        record = {'title': title, 'about': about, 'living': False, 'cats': []}
        return topicbank.gate_reason({'pillar': 'hauntings and haunted places'}, record, 1986)

    def test_an_article_about_a_kind_of_story_is_refused(self):
        for about in ('Literary genre', 'Genre of fiction', 'Film genre', 'Non-fiction literary, podcast, and film genre',
                      'Genre of speculative fiction', 'Subgenre of horror', 'Form of modern folklore', 'Type of folklore',
                      'Kinds of ghost story', 'Wikimedia list article', 'Overview of hauntings in England'):
            with self.subTest(about=about):
                self.assertEqual(self.reason(about), topicbank.KIND_OF_STORY)

    def test_one_story_one_place_and_one_person_pass(self):
        for about in ('Ship found abandoned in the Atlantic Ocean in 1872', 'Japanese urban legend', 'Poltergeist legend from Tennessee',
                      '1977 book by Jay Anson', 'Lighthouse in the Outer Hebrides, Scotland', 'Dutch genre painter (1629-1684)',
                      'Unsolved 1922 killings in Germany', 'Supernatural being originating in folklore', ''):
            with self.subTest(about=about):
                self.assertEqual(self.reason(about), '')


class GateTests(FearBankCase):
    def test_the_gate_drops_a_recent_murder_a_child_category_and_a_living_suspect_and_keeps_mary_celeste(self):
        result = self.refresh()
        kept = {row['wiki_title'] for row in self.saved()['ideas']}
        self.assertEqual(kept, {'Mary Celeste', 'Flannan Isles Lighthouse'})
        self.assertEqual(result['added'], 2)
        self.assertEqual(result['notes'][-1], '3 ideas left out by the safety rules: less than 40 years old (1), '
                                              'a child victim or a sexual crime (1), a living person (1).')
        mary = self.stored('Mary Celeste')
        self.assertEqual((mary['checked'], mary['thin'], mary['year'], mary['genre']), (True, False, 1872, 'fear'))
        self.assertEqual(mary['doc'], 1.0)            # FA and long.
        self.assertEqual(mary['about'], 'Ship found abandoned in the Atlantic Ocean in 1872')
        self.assertEqual(mary['evidence']['wiki']['median'], 60_000)
        self.assertEqual(sorted(self.offered()), sorted(['The ship found sailing with nobody aboard',
                                                         'Three keepers gone from a lighthouse']))

    def test_the_request_is_the_fear_one_and_offers_wikipedia_cases(self):
        self.refresh()
        self.assertEqual(self.engine.systems, [FEAR_TOPIC_SYSTEM])
        self.assertIs(self.engine.schemas[0], FEAR_TOPIC_SCHEMA)
        self.assertEqual(self.engine.labels, ['Topic ideas'])
        prompt = self.engine.prompts[0]
        self.assertIn('<wikipedia_cases>', prompt)
        self.assertIn('Use at least 4\ndifferent formats', prompt)
        for word in ('misconception', 'mistakes', 'x_vs_y'):
            self.assertNotIn(word, prompt + FEAR_TOPIC_SYSTEM + json.dumps(FEAR_TOPIC_SCHEMA))
        self.assertEqual(self.saved()['genre'], 'fear')
        self.assertEqual(self.bank.payload(NICHE)['genre'], 'fear')

    def test_a_true_crime_idea_with_no_article_is_dropped_and_a_legend_is_thin_and_ranked_lower(self):
        ideas = [idea('A murder nobody wrote down', 'No Such Murder Article', pillar='unsolved murders',
                      form='unsolved_case'),
                 idea('The lantern on the old road', 'Lantern Road'),
                 idea("The light seen on Miller's hill", 'No Such Hill Legend')]
        result = self.refresh(ideas)
        rows = {row['topic']: row for row in self.saved()['ideas']}
        self.assertNotIn('A murder nobody wrote down', rows)
        self.assertIn('no Wikipedia article (1)', result['notes'][-1])
        thin, real = rows["The light seen on Miller's hill"], rows['The lantern on the old road']
        self.assertEqual((thin['thin'], thin['checked'], thin['wiki_title']), (True, True, ''))
        self.assertGreater(real['score'], thin['score'])
        self.assertEqual(self.offered()[0], 'The lantern on the old road')

    def test_a_missing_title_is_found_by_search_and_a_redirect_is_followed(self):
        ideas = [idea('The lighthouse keepers', 'Flannan Keepers Mystery', pillar='disappearances', form='disappearance'),
                 idea('The Amityville story', 'Amityville Horror')]
        self.refresh(ideas)
        titles = sorted(row['wiki_title'] for row in self.saved()['ideas'])
        self.assertEqual(titles, ['Flannan Isles Lighthouse', 'The Amityville Horror'])
        self.assertEqual(len(self.wiki.to('list=search')), 1)
        # Pageviews do not follow redirects, so they are asked for the article itself.
        self.assertTrue(self.wiki.to('/user/The_Amityville_Horror/monthly/'))
        self.assertFalse(self.wiki.to('/user/Amityville_Horror/monthly/'))

    def test_an_unrelated_search_hit_is_no_match(self):
        SEARCH['a crime with no page'] = 'Bell Witch'
        self.addCleanup(SEARCH.pop, 'a crime with no page')
        result = self.refresh([idea('A crime with no page', '', pillar='unsolved murders', form='unsolved_case')] +
                              GATE_IDEAS[:1])
        self.assertEqual([row['wiki_title'] for row in self.saved()['ideas']], ['Mary Celeste'])
        self.assertIn('no Wikipedia article (1)', result['notes'][-1])

    def test_two_ideas_on_one_article_are_one_idea(self):
        self.refresh([idea('The Mary Celeste mystery', 'Mary Celeste', pillar='disappearances'),
                      idea('A brig with its table still set', 'Mary Celeste', pillar='disappearances')])
        self.assertEqual(len(self.saved()['ideas']), 1)

    def test_a_suicide_site_is_dropped(self):
        articles = {**ARTICLES, 'Dark Forest': {'about': 'Forest in Japan', 'class': 'B', 'length': 30_000,
                                                'cats': ['Suicide in Japan', 'Reportedly haunted locations'],
                                                'views': months(10_000)}}
        self.wiki = FakeWiki(self.clock, articles)
        result = self.refresh([idea('The forest at the mountain', 'Dark Forest')])
        self.assertEqual(result['added'], 0)
        self.assertIn('a suicide (1)', ' '.join(result['notes']))


class PacingTests(FearBankCase):
    def test_at_most_one_wikipedia_request_every_6_5_seconds_without_a_contact(self):
        self.refresh()
        calls = self.wiki.wiki_calls()
        self.assertGreater(len(calls), 8)
        gaps = [(later[2] - earlier[2]).total_seconds() for earlier, later in zip(calls, calls[1:])]
        self.assertTrue(all(gap >= 6.5 for gap in gaps), gaps)
        for _, headers, _ in calls:
            self.assertEqual(headers, {'User-Agent': USER_AGENT, 'Accept': 'application/json'})
        # The pace holds across jobs: the case file right after a refresh waits too.
        self.bank.case_file('Mary Celeste', self.wiki)
        self.assertGreaterEqual((self.wiki.calls[-1][2] - calls[-1][2]).total_seconds(), 6.5)

    def test_a_contact_in_env_speeds_lookups_up_and_names_itself(self):
        self.bank = self.new_bank(contact='https://www.youtube.com/@examplechannel')
        self.refresh()
        calls = self.wiki.wiki_calls()
        gaps = [(later[2] - earlier[2]).total_seconds() for earlier, later in zip(calls, calls[1:])]
        self.assertTrue(all(gap >= 0.4 for gap in gaps), gaps)
        self.assertLess(max(gaps), 6.5)
        self.assertEqual(calls[0][1]['User-Agent'], 'yt_shorts-topicbank/1.0 (https://www.youtube.com/@examplechannel)')

    def test_retry_after_is_obeyed_once(self):
        self.wiki = FakeWiki(self.clock, statuses={'prop=pageprops%7Cpageassessments%7Cinfo%7Ccategories':
                                                   [(429, b'', '20')]})
        self.refresh(GATE_IDEAS[:1])
        first, second = self.wiki.to('prop=pageprops%7Cpageassessments%7Cinfo%7Ccategories')[:2]
        self.assertEqual(first[0], second[0])
        self.assertGreaterEqual((second[2] - first[2]).total_seconds(), 20)
        self.assertEqual([row['wiki_title'] for row in self.saved()['ideas']], ['Mary Celeste'])

    def test_wikipedia_that_stays_busy_leaves_ideas_waiting_never_offered(self):
        self.wiki = FakeWiki(self.clock, statuses={'clcategories': [(429, b''), (429, b'')]})
        result = self.refresh(GATE_IDEAS[:1])
        row = self.saved()['ideas'][0]
        self.assertEqual((row['checked'], row['wiki_title']), (False, 'Mary Celeste'))
        self.assertEqual(self.offered(), [])
        self.assertIsNone(self.bank.next(NICHE))
        self.assertIn('Wikipedia is busy. Some ideas wait for their safety check', result['notes'][-1])
        # The next pass finishes from what it remembers: one lookup for the links, one for the readers.
        before = len(self.wiki.calls)
        outcome = self.bank.check(NICHE, self.wiki)
        self.assertEqual((outcome['checked'], outcome['waiting'], outcome['dropped']), (1, 0, 0))
        self.assertEqual(len(self.wiki.calls) - before, 2)
        self.assertEqual(self.offered(), ['The ship found sailing with nobody aboard'])

    def test_no_network_offers_nothing_unchecked(self):
        self.wiki = FakeWiki(self.clock, down=True)
        result = self.refresh(GATE_IDEAS[:2])
        self.assertEqual(self.offered(), [])
        self.assertTrue(all(not row['checked'] for row in self.saved()['ideas']))
        self.assertTrue(any('Wikipedia could not be reached' in note for note in result['notes']))

    def test_a_refresh_stops_at_its_lookup_budget(self):
        with patch.object(topicbank, 'FEAR_WIKI_CALLS', 3):
            result = self.refresh()
        self.assertLessEqual(result['wikipedia_calls'], 3 + 2 * topicbank.SEED_CALLS)
        self.assertTrue(any(not row['checked'] for row in self.saved()['ideas']))

    def test_the_gate_stops_after_its_time_so_the_page_never_waits_too_long(self):
        with patch.object(topicbank, 'FEAR_WIKI_SECONDS', 10):
            result = self.refresh()
        self.assertIn('The Wikipedia lookups for this time ran out.', ' '.join(result['notes']))
        gate = [call for call in self.wiki.wiki_calls() if 'generator=' not in call[0] or 'clcategories' in call[0]]
        self.assertLessEqual(len(gate), 3)
        self.assertEqual(len(self.offered()), 1)      # The one whose check finished in time.
        self.assertTrue(any(not row['checked'] for row in self.saved()['ideas']))


class SeedTests(FearBankCase):
    SOURCES = (('List of ghosts', 'hauntings and haunted places'), ('Category:Ghosts', 'hauntings and haunted places'),
               ('List of unsolved murders (before 1900)', 'unsolved murders'))

    def walks(self, calls):
        return [call[0] for call in calls if 'generator=' in call[0] and 'clcategories' not in call[0]]

    def test_lists_and_categories_become_wikipedia_cases_gated_and_remembered(self):
        with patch.object(topicbank, 'SEED_SOURCES', self.SOURCES):
            self.refresh([idea('A witch in Tennessee', '', evidence=['W1'])])
            prompt = self.engine.prompts[0]
            cases = json.loads(prompt.split('<wikipedia_cases>\n', 1)[1].split('\n</wikipedia_cases>', 1)[0])
            titles = [row['title'] for row in cases]
            self.assertEqual(set(titles), {'Bell Witch', 'Ghost', 'Lantern Road', 'Hinterkaifeck murders'})
            self.assertEqual(cases[0]['id'], 'W1')
            # A cited case names the article Claude left out.
            self.assertEqual(self.saved()['ideas'][0]['wikipedia'], cases[0]['title'])
            walked = self.walks(self.wiki.calls)
            self.assertEqual(len(walked), 4)   # Three sources and one subcategory; the 2010s one is never walked.
            self.assertTrue(any('Ghosts+by+country' in url for url in walked))
            self.assertFalse(any('2010s' in url for url in walked))
            # A second refresh remembers the walks: nothing is left to walk.
            self.clock.forward(minutes=11)
            before = len(self.wiki.calls)
            self.refresh([idea('A road with a lantern', 'Lantern Road')])
            self.assertEqual(self.walks(self.wiki.calls[before:]), [])

    def test_a_refresh_walks_at_most_four_new_pages(self):
        self.refresh(GATE_IDEAS[:1])
        walked = self.walks(self.wiki.calls)
        self.assertEqual(len(walked), topicbank.SEED_CALLS)
        self.assertTrue(all('gpllimit=max' in url or 'gcmlimit=max' in url for url in walked))


class RankingTests(FearBankCase):
    def test_an_october_lift_topic_ranks_higher_in_a_september_run(self):
        ideas = [idea('The witch that talked back', 'Bell Witch'), idea('The lantern on the old road', 'Lantern Road')]
        self.refresh(ideas)
        witch, road = self.stored('Bell Witch'), self.stored('Lantern Road')
        self.assertEqual(witch['evidence']['wiki']['october'], 2.0)
        self.assertGreater(witch['score'], road['score'])
        self.assertEqual(self.offered()[0], 'The witch that talked back')
        # In March the same two ideas are level: the lift is a season, not a better story.
        self.assertEqual(fear_score(witch, today=MARCH), fear_score(road, today=MARCH))

    def test_fear_weights(self):
        row = clean_idea(idea('A case', 'A case'), 'refresh', 'fear', keep_check=True)
        row.update(doc=1.0, evidence={'youtube': None, 'questions': None,
                                      'wiki': {'median': 100_000, 'peak_month': 0, 'october': 1.0, 'spike': False}})
        self.assertEqual(fear_score(row, today=MARCH), round(100 * (0.35 + 0.20 + 0 + 0.15 * 0.8 + 0.15)))
        row['evidence']['wiki']['median'] = 1_000
        self.assertEqual(fear_score(row, today=MARCH), round(100 * (0.20 + 0.15 * 0.8 + 0.15)))
        row['thin'] = True
        self.assertEqual(fear_score(row, today=MARCH), round(100 * (0.20 + 0.15 * 0.8 + 0.15)) - 15)

    def test_a_pillar_over_a_third_of_the_last_ten_videos_is_rested(self):
        row = clean_idea(idea('A haunting', 'A haunting'), 'refresh', 'fear', keep_check=True)
        fresh = fear_score(row, today=MARCH, pillars=['disappearances'] * 7 + ['hauntings and haunted places'] * 3)
        tired = fear_score(row, today=MARCH, pillars=['disappearances'] * 6 + ['hauntings and haunted places'] * 4)
        self.assertEqual(fresh - tired, round(100 * 0.15 * 0.5))

    def test_pageviews_give_demand_lift_anniversary_and_spike(self):
        def body(views):
            return json.dumps({'items': [{'timestamp': f'2026{m:02d}0100', 'views': v}
                                         for m, v in enumerate(views, 1)]}).encode()

        self.assertEqual(fear_views(body(months(1000, m10=2000))),
                         {'median': 1000, 'october': 2.0, 'peak_month': 10, 'spike': False})
        self.assertEqual(fear_views(body(months(1000, m1=1600))),
                         {'median': 1000, 'october': 1.0, 'peak_month': 1, 'spike': False})
        news = fear_views(body(months(1000, m10=9000)))
        self.assertEqual((news['spike'], news['peak_month']), (True, 0))
        row = clean_idea(idea('A case', 'A case'), 'refresh', 'fear', keep_check=True)
        row['evidence']['wiki'] = {'median': 1000, **{key: news[key] for key in ('october', 'peak_month', 'spike')}}
        calm = dict(row, evidence={**row['evidence'], 'wiki': {**row['evidence']['wiki'], 'october': 1.0, 'spike': False}})
        self.assertEqual(fear_score(row, today=SEPTEMBER), fear_score(calm, today=SEPTEMBER))  # News, not a season.
        self.assertTrue(in_season(10, SEPTEMBER))
        self.assertTrue(in_season(1, datetime(2026, 12, 1, tzinfo=timezone.utc)))
        self.assertFalse(in_season(10, MARCH))
        self.assertFalse(in_season(10, datetime(2026, 11, 2, tzinfo=timezone.utc)))


class PendingTests(FearBankCase):
    def test_ideas_from_a_fear_plan_wait_for_the_gate_then_carry_their_article(self):
        self.bank.add(NICHE, [idea('The ship with nobody aboard', 'Mary Celeste', pillar='disappearances'),
                              idea('The 1995 Ohio murder', 'Murder of Ada Example', pillar='unsolved murders')],
                      source='plan', genre='fear')
        self.assertEqual(self.offered(), [])
        self.assertIsNone(self.bank.next_and_reserve(NICHE, 'run1'))
        self.assertEqual(self.wiki.calls, [])   # Adding is instant: the gate runs later.
        outcome = self.bank.check(NICHE, self.wiki)
        self.assertEqual((outcome['checked'], outcome['dropped'], outcome['waiting']), (1, 1, 0))
        card = self.bank.next_and_reserve(NICHE, 'run1')
        self.assertEqual((card['topic'], card['wiki_title'], card['genre'], card['thin']),
                         ('The ship with nobody aboard', 'Mary Celeste', 'fear', False))
        self.assertEqual(len(self.saved()['ideas']), 1)

    def test_a_refresh_also_checks_ideas_that_were_waiting(self):
        self.bank.add(NICHE, [idea('Three keepers gone', 'Flannan Isles Lighthouse', pillar='disappearances')],
                      source='plan', genre='fear')
        self.refresh(GATE_IDEAS[:1])
        self.assertEqual(sorted(self.offered()), ['The ship found sailing with nobody aboard', 'Three keepers gone'])

    def test_a_typed_idea_the_creator_chose_gets_its_article_before_the_run_writes(self):
        # Review before the Dyatlov Pass run: an idea added and chosen by hand kept wiki_title "" (no case file).
        added = self.bank.add(NICHE, [idea('The ship with nobody aboard', 'Mary Celeste', pillar='disappearances')],
                              source='plan', genre='fear')
        held = self.bank.reserve(NICHE, added[0]['id'], 'run1')
        self.assertEqual(held['wiki_title'], '')
        checked = self.bank.check_held(NICHE, 'run1', self.wiki)
        self.assertEqual((checked['wiki_title'], checked['thin'], checked['status']), ('Mary Celeste', False, 'reserved'))
        self.assertTrue(self.stored('Mary Celeste')['checked'])
        calls = len(self.wiki.calls)
        self.assertEqual(self.bank.check_held(NICHE, 'run1', self.wiki)['wiki_title'], 'Mary Celeste')
        self.assertEqual(len(self.wiki.calls), calls)  # checked once
        self.assertIsNone(self.bank.check_held(NICHE, 'no-such-run', self.wiki))

    def spare(self, topic):
        """A spare idea of an explainer's plan in the same niche, held by a story run."""
        added = self.bank.add(NICHE, [{'topic': topic, 'angle': 'The record of it'}], source='plan', genre='explainer')
        self.bank.reserve(NICHE, added[0]['id'], 'run1')

    def test_an_explainers_spare_idea_gets_its_article_when_a_story_is_told_from_it(self):
        # 1 January 2027: such an idea was handed to a story run unchecked, and the run stopped twice without an article.
        self.spare('The Mary Celeste')
        with patch.dict(SEARCH, {'the mary celeste': 'Mary Celeste'}):
            self.assertNotIn('wiki_title', self.bank.check_held(NICHE, 'run1', self.wiki))   # An explainer needs none.
            held = self.bank.check_held(NICHE, 'run1', self.wiki, story=True)
        self.assertEqual((held['genre'], held['wiki_title'], held['thin'], held['checked'], held['status']),
                         ('fear', 'Mary Celeste', False, True, 'reserved'))
        kept = self.stored('Mary Celeste')
        self.assertEqual((kept['genre'], kept['checked'], kept['run_id']), ('fear', True, 'run1'))

    def test_a_story_idea_with_no_article_says_wikipedia_was_asked(self):
        self.spare('A doll nobody ever heard of')
        held = self.bank.check_held(NICHE, 'run1', self.wiki, story=True)
        self.assertEqual((held['wiki_title'], held['thin'], held['checked']), ('', True, True))

    def test_a_story_idea_is_not_called_checked_when_wikipedia_is_down(self):
        self.spare('The Mary Celeste')
        self.wiki.down = True
        held = self.bank.check_held(NICHE, 'run1', self.wiki, story=True)
        self.assertEqual((held['wiki_title'], held['checked']), ('', False))

    def test_a_typed_idea_the_gate_refuses_is_never_made(self):
        added = self.bank.add(NICHE, [idea('The 1995 Ohio murder', 'Murder of Ada Example', pillar='unsolved murders')],
                              source='plan', genre='fear')
        self.bank.reserve(NICHE, added[0]['id'], 'run1')
        with self.assertRaises(topicbank.TopicError):
            self.bank.check_held(NICHE, 'run1', self.wiki)

    def test_an_idea_cannot_claim_it_was_checked(self):
        sneaky = idea('A sneaky one', 'Mary Celeste', checked=True, wiki_title='Mary Celeste')
        self.bank.add(NICHE, [sneaky], source='plan', genre='fear')
        self.assertEqual(self.offered(), [])
        self.assertFalse(self.saved()['ideas'][0]['checked'])


class CaseFileTests(FearBankCase):
    def test_the_case_file_is_at_most_12000_characters_cut_at_a_paragraph_and_cached(self):
        text = self.bank.case_file('https://en.wikipedia.org/wiki/Mary_Celeste', self.wiki)
        self.assertLessEqual(len(text), CASE_FILE_CHARS)
        self.assertGreater(len(text), CASE_FILE_CHARS // 2)
        self.assertTrue(text.startswith('Mary Celeste is a case.'))
        self.assertTrue(text.endswith('The keepers kept a log.'))
        self.assertNotIn('References', text)
        self.assertEqual(len(self.wiki.calls), 1)
        url = self.wiki.calls[0][0]
        for part in ('prop=extracts', 'explaintext=1', 'exsectionformat=plain', 'titles=Mary+Celeste', 'redirects=1'):
            self.assertIn(part, url)
        self.assertEqual(self.bank.case_file('Mary Celeste', self.wiki), text)
        self.assertEqual(self.new_bank().case_file('Mary Celeste', self.wiki), text)   # Kept on disk.
        self.assertEqual(len(self.wiki.calls), 1)
        self.clock.forward(days=31)
        self.bank.case_file('Mary Celeste', self.wiki)
        self.assertEqual(len(self.wiki.calls), 2)   # A month later it is read again.

    def test_no_article_or_no_network_gives_no_case_file(self):
        self.assertEqual(self.bank.case_file('No Such Article', self.wiki), '')
        self.assertEqual(self.bank.case_file('', self.wiki), '')
        self.assertEqual(self.bank.case_file('Mary Celeste', FakeWiki(self.clock, down=True)), '')
        self.assertFalse((self.folder / topicbank.CASE_FILES).exists())

    def test_the_module_level_case_file_uses_a_bank_on_the_folder(self):
        text = topicbank.case_file('Bell Witch', self.wiki, folder=self.folder)
        self.assertTrue(text.startswith('Bell Witch is a case.'))

    def test_trimming(self):
        self.assertEqual(trim_case_file('Intro.\n\n\n\nBody.\n\nSee also\nOther\n\nReferences\nBook'), 'Intro.\n\nBody.')
        cut = trim_case_file('A sentence here. ' * 1000)
        self.assertLessEqual(len(cut), CASE_FILE_CHARS)
        self.assertTrue(cut.endswith('here.'))


class ExplainerTests(FearBankCase):
    def test_an_explainer_niche_is_asked_and_saved_as_before(self):
        engine = FakeEngine({'pillars': ['Saving'], 'ideas': [
            {'topic': 'Why savings lose money', 'angle': 'Inflation', 'pillar': 'Saving', 'format': 'hidden_cost',
             'hookability': 8, 'wikipedia': 'Inflation'}]})
        result = self.bank.refresh('personal finance', engine, None, self.wiki)
        self.assertEqual(engine.systems, [TOPIC_SYSTEM])
        self.assertIs(engine.schemas[0], TOPIC_SCHEMA)
        self.assertFalse(self.wiki.to('w/api.php'))          # No seeds, no gate.
        self.assertEqual(result['added'], 1)
        saved = self.saved('personal finance')
        self.assertEqual(saved['genre'], 'explainer')
        row = saved['ideas'][0]
        for key in ('genre', 'wiki_title', 'checked', 'thin', 'doc', 'year', 'about'):
            self.assertNotIn(key, row)
        page = self.bank.payload('personal finance')
        self.assertNotIn('genre', page)
        self.assertNotIn('wiki_title', page['ideas'][0])

    def test_an_old_explainer_file_reads_the_same(self):
        self.bank.add('personal finance', [{'topic': 'What a credit score measures', 'format': 'how_it_works'}])
        before = self.saved('personal finance')
        del before['genre']
        self.bank.path('personal finance').write_text(json.dumps(before), encoding='utf-8')
        again = self.new_bank().payload('personal finance')
        self.assertEqual(again['ideas'][0]['topic'], 'What a credit score measures')
        self.assertEqual(self.saved('personal finance')['ideas'], before['ideas'])

    def test_formats_and_schemas(self):
        self.assertEqual(FORMATS, EXPLAINER_FORMATS + FEAR_FORMATS)
        self.assertEqual(len(FEAR_FORMATS), 10)
        self.assertEqual(IDEA_SCHEMA['properties']['format']['enum'], EXPLAINER_FORMATS)
        self.assertEqual(FEAR_TOPIC_SCHEMA['properties']['ideas']['items']['properties']['format']['enum'], FEAR_FORMATS)
        self.assertEqual(clean_idea({'topic': 'A case', 'format': 'vlog'}, 'plan', 'fear')['format'], 'unsolved_case')
        self.assertEqual(clean_idea({'topic': 'A case', 'format': 'vlog'})['format'], 'explainer')
        self.assertEqual(clean_idea({'topic': 'A case', 'format': 'haunted_place'})['format'], 'explainer')

    def test_question_sites_for_fear(self):
        self.assertEqual(fear_site_for('ghost stories'), ('skeptics', 'ghosts'))
        self.assertEqual(fear_site_for('haunted places'), ('skeptics', 'ghosts'))
        self.assertEqual(fear_site_for('creepy legends'), ('mythology', 'folklore'))
        self.assertIsNone(fear_site_for('true crime / unsolved murders'))
        questions = {'items': [{'title': 'Is the Brown Lady photo real?', 'view_count': 6500}]}
        seen = []

        def fetch(url, headers):
            seen.append(url)
            if 'stackexchange' in url:
                return 200, json.dumps(questions).encode()
            return self.wiki(url, headers)

        self.engine = FakeEngine({'pillars': [], 'ideas': GATE_IDEAS[:1]})
        self.bank.refresh('ghost stories', self.engine, None, fetch)
        self.assertIn('https://api.stackexchange.com/2.3/questions?order=desc&sort=votes&site=skeptics&pagesize=30'
                      '&tagged=ghosts', seen)
        self.assertIn('Is the Brown Lady photo real?', self.engine.prompts[0])

    def test_the_contact_comes_only_from_its_own_line_of_env(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=False):
            os.environ.pop('WIKI_CONTACT', None)
            env = Path(folder) / '.env'
            env.write_text('ANTHROPIC_API_KEY=not-this\nWIKI_CONTACT="me@example.com"\n', encoding='utf-8')
            self.assertEqual(wiki_contact(env), 'me@example.com')
            env.write_text('WIKI_CONTACT=bad\x07value\n', encoding='utf-8')
            self.assertEqual(wiki_contact(env), '')
            self.assertEqual(wiki_contact(Path(folder) / 'missing.env'), '')
            self.assertNotIn('WIKI_CONTACT', os.environ)



class InterestTests(unittest.TestCase):
    def test_the_pull_of_a_story_is_its_readers(self):
        import topicbank as bank
        self.assertAlmostEqual(bank.pull({'readers': 100_000}), 1.25)
        self.assertAlmostEqual(bank.pull({'readers': 1_000}), 0.25)
        self.assertAlmostEqual(bank.pull({'readers': 0}), 0.25)
        self.assertAlmostEqual(bank.pull({}), 0.65)  # Nobody counted: neither wanted nor unwanted.
        self.assertEqual([bank.well_known(row) for row in ({'readers': 33_128}, {'readers': 5_339}, {}, None)], [True, False, None, None])

    def test_the_idea_worth_most_is_the_one_wanted_that_can_be_shown(self):
        import topicbank as bank
        self.assertEqual(bank.best_idea([0.6, 1.0], [31, 15]), 1)
        self.assertEqual(bank.best_idea([0.6, 1.2], [31, 1]), 0)
        self.assertEqual(bank.best_idea([0.65, 0.65], [40, 82]), 0)  # Worth the same: the list's order.
        self.assertIsNone(bank.best_idea([], []))

if __name__ == '__main__':
    unittest.main()
