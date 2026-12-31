"""The edit track's fixes after the first real long video (Dyatlov Pass, 2026-12-21).

1. The AI-run guard: the real run showed 10 painted pictures in a row although the guard allows 4. It only searched
   segments not searched yet, and the first search had searched them all, so it never broke a run. Now it also
   tries a clip the first search found for the sentence but never tried (mixer.take_spare), and as a last resort
   gives one sentence of the run to the host (guard_hosts), never in a fear video's cold open.
2. The description's chapter list starts '0:00 Intro', so its lines agree with the on-screen 'CHAPTER n' cards.
3. A fear title always says the case's name ("Dyatlov Pass: ..."), the package or not.
4. Thumbnails: what the story says was empty shows nobody; a person in an object or place picture is turned down;
   the strongest honest idea leads; a real archive picture is preferred.
5. The narration voice gets the plan's say_as respellings, whatever engine voice.make_voice chose.

Offline: no network, no Claude, no graphics card (SigLIP is never loaded; fit_ready is patched off).
"""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import archive  # noqa: E402
import autopilot  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
import longform  # noqa: E402
import mixer  # noqa: E402
import presenter  # noqa: E402
import thumbs  # noqa: E402
import voice as voices  # noqa: E402

ERA, REGION = 'February 1959', 'Northern Urals'
FEAR_PLAN = {'title': 'The tent on Kholat Syakhl was cut from inside', 'genre': 'fear', 'era': ERA, 'region': REGION}
# What each chapter of the real run showed (shots1.json, run 34a0f272...): A a painted picture, S a stock clip,
# D a real archive page. Every chapter after the first opens on the host (not in shots1.json, which lists pictures).
REAL_RUN = ['AAAAAAAADAASAAAAAAAAAA', 'AAAAAAAAAASAAASAAA', 'AAASAAASAAAAA', 'AAAAAAAAASAAAASSA',
            'AAAASSSAAAAAASSAAA', 'AAADSAAAAAAASAAAAAA', 'AAAAAAAA']
WORDS = 'the hikers walked down the snowy slope toward the dark trees'.split()  # 11 words: about 3.9 s spoken.


def done(value) -> Future:
    future = Future()
    future.set_result(value)
    return future


class FakePainter:
    def __init__(self):
        self.calls = []

    def paint(self, prompts, *, seeds=None, look='', negative='', on_picture=None, stop=None):
        self.calls.append(list(prompts))
        for position, _ in enumerate(prompts):
            if on_picture is not None:
                on_picture(position, Image.new('RGB', (64, 48), (10 + position % 200, 20, 30)))


def real_match(folder: Path, name: str, index: int) -> archive.Match:
    path = Path(folder) / f'{name}.jpg'
    Image.new('RGB', (300, 200), (120, 120, 120)).save(path)
    licence = {'title': name, 'licence': 'Public domain', 'source_url': f'https://upload.example/{name}.jpg',
               'thumbnail_allowed': True, 'modification_allowed': True}
    return archive.Match(index=index, path=str(path), kind='document', is_person=False, victim=False, grayscale=True,
                         licence=licence, score=0.6, scores={}, reason='test')


def real_chapter(pattern: str, opens_on_host: bool) -> tuple[dict, list[str]]:
    """A chapter shaped like one of the real run's: four sentences a segment, each sentence its own picture."""
    kinds = (['H'] if opens_on_host else []) + list(pattern)
    lines = [' '.join(WORDS[:-1] + [f'{WORDS[-1]}{number}.']) for number in range(len(kinds))]
    segments = [{'lines': lines[start:start + 4], 'pictures': [f'picture of sentence {start + place}'
                                                               for place in range(len(lines[start:start + 4]))],
                 'visual': 'snowy slope'} for start in range(0, len(lines), 4)]
    return {'title': 'A chapter', 'segments': segments}, kinds


def kinds_of(files, hosted) -> list:
    """What each sentence shows: 'ai' a painting, 'stock', 'archive', None the host."""
    return [None if index in hosted or item is None else 'archive' if index in files.real
            else 'stock' if isinstance(item, dict) else 'ai' for index, item in enumerate(files)]


def longest(kinds: list) -> int:
    best = run = 0
    for kind in kinds:
        run = run + 1 if kind == 'ai' else 0
        best = max(best, run)
    return best


# ----- 1. the AI-run guard -------------------------------------------------------------------------------------

class AiRunGuardTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(autopilot, 'fit_ready', lambda: False))
        self.searched = []

        def find(library, chapter_, used, lock, **options):
            self.searched.append(options)
            return {}, []

        self.enterContext(patch.object(AutopilotService, '_find_stock', staticmethod(find)))

    def paint(self, number: int, pattern: str, **options):
        count = len(REAL_RUN)
        chapter, kinds = real_chapter(pattern, number > 1)
        real = [real_match(self.work, f'page{number}-{index}', index) if kind == 'D' else None
                for index, kind in enumerate(kinds)]
        stock = {index: {'id': f'clip{number}-{index}', 'file': f'{index}.mp4'} for index, kind in enumerate(kinds)
                 if kind == 'S'}
        # Every segment was searched by the first search, as in the real run: no segment is left for a new one.
        report = [{'segment': segment, 'queries': ['snowy slope'], 'found': 9, 'passed': 0, 'used': 0}
                  for segment in range(len(chapter['segments']))]
        hosted = autopilot.host_lines(chapter, number - 1, count, False, 'fear')
        files = AutopilotService._paint_chapter(FakePainter(), chapter, self.work, number, library='lib', real=real,
                                                found=done((stock, report)), plan=FEAR_PLAN, hosted=hosted, **options)
        return chapter, kinds, files, hosted

    def test_the_real_runs_long_painted_runs_are_broken(self):
        before = []
        for number, pattern in enumerate(REAL_RUN, 1):
            chapter, kinds, files, hosted = self.paint(number, pattern)
            before.append(longest(['ai' if kind == 'A' and index not in hosted else None
                                   for index, kind in enumerate(kinds)]))
            after = kinds_of(files, hosted)
            self.assertEqual(self.searched, [], 'every segment was searched already: no new search')
            # The real material stays where it was; only paintings give way to the host.
            self.assertEqual({index for index, kind in enumerate(kinds) if kind == 'S'},
                             {index for index, kind in enumerate(after) if kind == 'stock'})
            self.assertEqual({index for index, kind in enumerate(kinds) if kind == 'D'}, set(files.real))
            self.assertTrue(all(kinds[index] == 'A' for index in files.breaks))
            if number == 1:
                # The cold open (presenter.COLD_OPEN + HIDDEN_MARGIN, about 4 sentences here) keeps its pictures.
                said = [index * len(WORDS) / mixer.WORDS_PER_SECOND for index in range(len(kinds))]
                hidden = presenter.host_hidden_until('fear', True) + autopilot.HIDDEN_MARGIN
                self.assertTrue(all(said[index] >= hidden for index in files.breaks))
                opening = sum(start < hidden for start in said)
                self.assertLessEqual(longest(after[opening:]), mixer.MAX_AI_RUN)
                self.assertLessEqual(longest(after), opening + 1)
            else:
                self.assertEqual(mixer.run_breaks(after), [], f'chapter {number}: {after}')
        self.assertEqual(max(before), 10)  # As in the real run (run.json: longest_ai_run 10).

    def test_on_screen_no_more_than_four_paintings_follow_each_other(self):
        for number, pattern in enumerate(REAL_RUN[1:], 2):
            chapter, kinds, files, hosted = self.paint(number, pattern)
            owners = [place for place, segment in enumerate(chapter['segments']) for _ in segment['lines']]
            seconds = len(WORDS) / mixer.WORDS_PER_SECOND
            lines = [{'start': index * seconds, 'end': (index + 1) * seconds - 0.3} for index in range(len(kinds))]
            plan = {'card': 2.0, 'duration': 2.0 + len(kinds) * seconds}
            shots = presenter.studio_shots(plan, lines, owners, list(files), first=False,
                                           last=number == len(REAL_RUN), genre='fear')
            shots = [{**shot, 'real': files.real[shot['line']]} if shot.get('line') in files.real
                     and shot['kind'] == 'picture' else shot for shot in shots]
            self.assertLessEqual(autopilot.painted_run(shots), mixer.MAX_AI_RUN, f'chapter {number}')

    def test_a_host_sentence_is_never_painted(self):
        chapter, kinds, files, hosted = self.paint(2, REAL_RUN[1])
        self.assertTrue(files.breaks)
        for index in files.breaks:
            self.assertIsNone(files[index])
        painted = {Path(item).name for index, item in enumerate(files)
                   if index not in hosted and isinstance(item, str) and item.endswith('.png')}
        self.assertEqual(len(painted), sum(kind == 'ai' for kind in kinds_of(files, hosted)))

    def test_a_rehearsal_gets_no_host_breaks(self):
        chapter, kinds, files, hosted = self.paint(2, REAL_RUN[1], rehearsal=True)
        self.assertEqual(files.breaks, [])

    def test_old_films_are_chosen_when_the_photos_are_known(self):
        # 26 December 2026: the search ran ahead of the photos, a line that got a photo held the storm film, and the huge wave was painted.
        wanted = ['the harbour', 'a violent storm at sea, huge waves', 'men in a boat on the sea', 'a coat on a hook', '']
        library, asked = types.SimpleNamespace(films=lambda: 'films'), []

        def find(films, chapter, used, lock, *, only=None, edit=None, **options):
            asked.append((films, sorted(only), edit))
            return {min(only): {'id': f'film{min(only)}'}}, [{'segment': 0}]
        own = types.SimpleNamespace(fault=lambda *args: 'the style says no')
        with patch.object(AutopilotService, '_find_stock', staticmethod(find)):
            films, report = AutopilotService._old_films(library, {}, wanted, {0}, False, set(), threading.Lock(), edit=own)
            self.assertEqual((sorted(films), len(report)), ([1, 2], 2))
            self.assertEqual([row[:2] for row in asked], [('films', [1]), ('films', [2, 3])])   # The storm line first; line 0 has a photo, 4 no picture.
            self.assertEqual([row[2].fault({}, {'about': 'Rough sea'}) for row in asked], ['the style says no'] * 2)
            AutopilotService._old_films(library, {}, wanted, {0}, True, set(), threading.Lock(), edit=own)
            storm, other = asked[2][2], asked[3][2]
            self.assertEqual(storm.fault({}, {'about': 'archive film, 1900: Rough sea'}), 'the style says no')
            self.assertIn('storm', other.fault({}, {'about': 'archive film, 1900: Rough sea'}))   # The photos are late: it may be needed later.
            self.assertEqual(other.fault({}, {'about': 'archive film, 1910: A harbour'}), 'the style says no')
            del asked[:]
            self.assertEqual(AutopilotService._old_films(library, {}, wanted, {0, 1, 2, 3}, False, set(), threading.Lock()), ({}, []))
            self.assertEqual(AutopilotService._old_films('no films here', {}, wanted, set(), False, set(), threading.Lock()), ({}, []))
            self.assertEqual(asked, [])

    def test_the_searches_ahead_leave_the_films_alone(self):
        from footage import FootageMix
        web, disk = types.SimpleNamespace(source='pixabay', label='Pixabay'), types.SimpleNamespace(source='oldfilm', label='Old film', by_sight=lambda *a: [])
        both = FootageMix([web, disk])
        self.assertEqual((list(both.online().sources), list(both.films().sources)), (['pixabay'], ['oldfilm']))
        self.assertIsNone(FootageMix([web]).films())
        self.assertIsNone(FootageMix([disk]).online())

    def test_a_spare_clip_breaks_the_run_before_the_host(self):
        chapter, kinds = real_chapter(REAL_RUN[1], True)
        stock = {index: {'id': f'clip{index}', 'file': f'{index}.mp4'} for index, kind in enumerate(kinds) if kind == 'S'}
        report = [{'segment': segment, 'spare': [{'line': 4 * segment + 1, 'score': 3.0, 'clip': {'id': f'spare{segment}'}}]}
                  for segment in range(len(chapter['segments']))]
        asked = []

        def take(library, matcher, chapter_, report_, places, used, lock, **options):
            asked.append(list(places))
            spare = [item for row in report_ for item in row.get('spare') or () if item['line'] in places]
            return {spare[0]['line']: {**spare[0]['clip'], 'file': 'spare.mp4'}} if spare else {}

        with patch.object(autopilot, 'fit_ready', lambda: True), patch.object(autopilot, 'fit_matcher', lambda: 'checker'), \
                patch.object(mixer, 'take_spare', take):
            files = AutopilotService._paint_chapter(FakePainter(), chapter, self.work, 2, library='lib', real=None,
                                                    found=done((stock, report)), plan=FEAR_PLAN, hosted={0})
        self.assertTrue(asked)
        spares = [index for index, item in enumerate(files) if isinstance(item, dict) and item['id'].startswith('spare')]
        self.assertTrue(spares)
        self.assertEqual(mixer.run_breaks(kinds_of(files, {0})), [])

    def test_guard_hosts_keeps_off_the_cold_open(self):
        chapter, _ = real_chapter('A' * 12, False)
        his = autopilot.guard_hosts(['ai'] * 12, chapter, 1, 'fear')
        seconds = len(WORDS) / mixer.WORDS_PER_SECOND
        self.assertTrue(his)
        self.assertTrue(all(index * seconds >= presenter.COLD_OPEN for index in his))
        # In a later chapter, or an explainer, he may take any sentence of the run.
        self.assertEqual(mixer.run_breaks(['host' if index in autopilot.guard_hosts(['ai'] * 12, chapter, 2, 'fear')
                                           else 'ai' for index in range(12)]), [])
        self.assertEqual(autopilot.guard_hosts(['ai'] * 4, chapter, 2), set())

    def test_guard_hosts_leaves_the_chill_payoff_its_picture(self):
        # The gate rehearsal's chapter 2: he opens it, then seven paintings; its middle one is the strongest beat's
        # payoff ("Nine barrels in the hold held no alcohol."), and the guard gave exactly that one to the host.
        def chapter(chill):
            return {'segments': [{'lines': [WORDS, WORDS]}, {'lines': [WORDS] * 3, 'chill': chill},
                                 {'lines': [WORDS] * 3}]}
        kinds = [None] + ['ai'] * 7
        self.assertEqual(autopilot.guard_hosts(kinds, chapter(0), 2, 'fear'), {4})
        his = autopilot.guard_hosts(kinds, chapter(2), 2, 'fear')
        self.assertEqual(his, {5})  # Not the payoff (4), nor the sentence before it (3).
        self.assertEqual(mixer.run_breaks(['host' if n in his else kind for n, kind in enumerate(kinds)]), [])
        self.assertEqual(autopilot.guard_hosts(kinds, chapter(2), 2), {4})  # An explainer has no picture holds.
        # With nothing but beats to choose from, the run is still broken.
        only = {'segments': [{'lines': [WORDS, WORDS], 'chill': n} for n in (1, 2, 3)]}
        his = autopilot.guard_hosts(['ai'] * 6, only, 2, 'fear')
        self.assertEqual(mixer.run_breaks(['host' if n in his else 'ai' for n in range(6)]), [])


class SpareClipTests(unittest.TestCase):
    class Library:
        def __init__(self):
            self.downloaded = []

        def search(self, query):
            return [{'id': f'{query}-{number}', 'duration': 30, 'about': query} for number in range(6)]

        def thumbnail(self, clip):
            return clip['id']

        def download(self, clip):
            self.downloaded.append(clip['id'])
            return clip['id']

    class Matcher:
        def __init__(self, fits=True):
            self.fits = fits

        def logits(self, pictures, texts):
            return np.asarray([[5.0] + [-9.0] * (len(texts) - 1) for _ in pictures])

        def judge(self, description, frames, tags=''):
            return {'fits': self.fits}

    def chapter(self):
        return {'segments': [{'lines': ['The host.', 'The slope.', 'The forest.', 'The ravine.'],
                              'pictures': ['the host', 'a bare snowy mountain slope', 'a snowy forest of cedar trees',
                                           'a deep ravine full of snow'], 'visual': 'snowy slope'}]}

    def test_the_first_search_keeps_what_passed_but_was_not_tried(self):
        report = []
        with patch.object(mixer, 'frames_from', lambda file, start, seconds: [file, file, file]):
            chosen = mixer.pick_stock(self.Library(), self.Matcher(), self.chapter(), set(), threading.Lock(), share=1.0,
                                      per_segment=1, report=report)
        self.assertEqual(len(chosen), 1)
        spare = report[0]['spare']
        self.assertTrue(spare)
        self.assertTrue(all(item['line'] not in chosen or item['clip']['id'] != chosen[item['line']]['id']
                            for item in spare))
        self.assertLessEqual(len(spare), mixer.SPARE)
        self.assertTrue({item['line'] for item in spare} - set(chosen))  # Other sentences' fits are kept too.

    def test_take_spare_checks_the_frames_and_skips_used_clips(self):
        report = [{'segment': 0, 'spare': [{'line': 2, 'score': 4.0, 'clip': {'id': 'a', 'duration': 30}},
                                           {'line': 2, 'score': 6.0, 'clip': {'id': 'b', 'duration': 30}},
                                           {'line': 3, 'score': 9.0, 'clip': {'id': 'c', 'duration': 30}}]}]
        library = self.Library()
        with patch.object(mixer, 'frames_from', lambda file, start, seconds: [file, file, file]):
            got = mixer.take_spare(library, self.Matcher(), self.chapter(), report, [2, 1], {'b'}, threading.Lock())
            self.assertEqual(list(got), [2])
            self.assertEqual(got[2]['id'], 'a')  # 'b' fits better but is shown elsewhere already.
            self.assertEqual(got[2]['file'], 'a')
            self.assertEqual(mixer.take_spare(library, self.Matcher(fits=False), self.chapter(), report, [3], set(),
                                              threading.Lock()), {})
            self.assertEqual(mixer.take_spare(library, self.Matcher(), self.chapter(), [], [2], set(),
                                              threading.Lock()), {})


# ----- 2. the chapter list agrees with the chapter cards -------------------------------------------------------

class ChapterNumberTests(unittest.TestCase):
    TITLES = ['Cut open from the inside', 'Ten students bound for Otorten', 'Fire under the Siberian pine',
              'Three facing back uphill', 'The ravine, 4 May 1959', 'A compelling natural force',
              'What no theory explains']
    STARTS = [0.0, 111.73, 191.33, 273.83, 361.47, 453.27, 555.53]

    def test_the_list_starts_with_the_intro_and_counts_like_the_cards(self):
        listed = autopilot.chapter_list({'chapters': [{'title': title} for title in self.TITLES]}, self.STARTS)
        rows = listed.split('\n')
        self.assertEqual(rows[0], '0:00 Intro')
        self.assertEqual(rows[1], '1:51 Ten students bound for Otorten')
        for number in range(2, len(self.TITLES) + 1):  # Chapter 1 has no card (card 0): the cold open.
            kicker = longform.chapter_kicker(number, len(self.TITLES))
            self.assertEqual(int(kicker.split()[-1]), number - 1)
            self.assertTrue(rows[number - 1].endswith(self.TITLES[number - 1]))
            self.assertEqual(rows.index(rows[number - 1]), int(kicker.split()[-1]))  # 'CHAPTER 3' is line 3 after Intro.

    def test_the_description_uses_it(self):
        plan = {'chapters': [{'title': title} for title in self.TITLES], 'description': 'About the case.',
                'pinned_comment': '', 'disclaimer': '', 'hashtags': ['#DyatlovPass'], 'topic': 'Dyatlov Pass incident',
                'keyword': 'Dyatlov Pass incident', 'tags': ['dyatlov pass'], 'title': 'Dyatlov Pass: the tent',
                'thumbnail_text': 'NO BOOTS'}
        seo = autopilot.long_seo(plan, self.STARTS, 'The tent was empty.')
        self.assertIn('CHAPTERS\n0:00 Intro\n1:51 Ten students bound for Otorten\n', seo['description'])


# ----- 3. the case name is always in a fear title -----------------------------------------------------------------

class TitleTests(unittest.TestCase):
    PLAN = {'keyword': 'Dyatlov Pass incident', 'wiki_title': 'Dyatlov Pass incident',
            'topic': 'The Dyatlov Pass incident: the empty tent found on Kholat Syakhl in February 1959',
            'title': 'The tent on Kholat Syakhl was cut from inside'}

    def test_the_real_runs_title_gets_the_case_name(self):
        self.assertEqual(autopilot.case_name(self.PLAN), 'Dyatlov Pass')
        self.assertEqual(autopilot.named_title(self.PLAN), 'Dyatlov Pass: The tent on Kholat Syakhl was cut from inside')

    def test_a_title_that_says_it_stays(self):
        plan = {**self.PLAN, 'title': 'What really happened at Dyatlov Pass in 1959'}
        self.assertEqual(autopilot.named_title(plan), plan['title'])

    def test_a_long_title_takes_a_package_candidate_or_is_cut_at_a_word(self):
        plan = {**self.PLAN, 'title': 'The night nine experienced ski hikers cut their way out of a tent and walked into '
                                      'a storm without boots'}
        self.assertEqual(autopilot.named_title(plan, ['Nine hikers, one tent', 'The Dyatlov Pass tent, explained']),
                         'The Dyatlov Pass tent, explained')
        # A package title, written from the finished script, is better than a prefix even when the prefix fits.
        self.assertEqual(autopilot.named_title(self.PLAN, ['The Dyatlov Pass tent, explained']),
                         'The Dyatlov Pass tent, explained')
        cut = autopilot.named_title(plan, [])
        self.assertTrue(cut.startswith('Dyatlov Pass: The night'))
        self.assertLessEqual(len(cut), autopilot.TITLE_ROOM)
        self.assertTrue(plan['title'].startswith(cut.split(': ', 1)[1]))

    def test_names_from_the_topic_or_a_lower_case_keyword(self):
        self.assertEqual(autopilot.case_name({'keyword': 'mary celeste mystery', 'topic': 'The Mary Celeste: ghost ship'}),
                         'Mary Celeste')
        self.assertEqual(autopilot.case_name({'topic': 'The Flannan Isles lighthouse keepers: three men vanish'}),
                         'Flannan Isles')
        self.assertEqual(autopilot.named_title({'title': 'A plain title'}), 'A plain title')  # No name: as it is.


class StoryTitleTests(unittest.TestCase):
    """29 December 2026: Claude's first titles were for strangers, and the app put "Lady Be Good:" in front of them."""
    TITLES = ['They jumped over the sea and landed on sand', 'He radioed for help over an empty desert',
              'Lady Be Good: the bomber that asked where its base was']
    PLAN = {'title': TITLES[0], 'wiki_title': 'Lady Be Good (aircraft)', 'topic': 'Lady Be Good (aircraft)'}

    def test_a_story_hardly_anybody_knows_opens_with_the_odd_thing(self):
        title, others = autopilot.story_title(self.PLAN, self.TITLES, False)
        self.assertEqual((title, others), (self.TITLES[0], self.TITLES[1:]))  # The one with the name is tried against it.

    def test_the_name_goes_first_when_most_people_know_it_or_nobody_counted(self):
        for known in (True, None):
            title, others = autopilot.story_title(self.PLAN, self.TITLES, known)
            self.assertEqual((title, others), (self.TITLES[2], self.TITLES[:2]))

    def test_titles_that_all_say_the_name_stay_and_a_bare_name_is_no_title(self):
        named = ['Lady Be Good: nine men, one bomber', 'Lady Be Good: half a canteen']
        self.assertEqual(autopilot.story_title({**self.PLAN, 'title': named[0]}, named, False), (named[0], named[1:]))
        self.assertEqual(autopilot.story_title({**self.PLAN, 'title': 'Lady Be Good (aircraft)'}, [], False)[0], 'Lady Be Good (aircraft)')

    def test_names_that_were_cut_in_the_middle(self):
        for wiki, name in (('Lady Be Good (aircraft)', 'Lady Be Good'), ('St. Francis Dam', 'St Francis Dam'),
                           ('June 1962 Alcatraz escape attempt', 'Alcatraz escape'), ('Dyatlov Pass incident', 'Dyatlov Pass'),
                           ('Flannan Isles Lighthouse', 'Flannan Isles'), ('Cleveland Torso Murderer', 'Cleveland Torso')):
            self.assertEqual(autopilot.case_name({'wiki_title': wiki}), name)


# ----- 4. thumbnails ----------------------------------------------------------------------------------------------

class ThumbnailTests(unittest.TestCase):
    TENT_IDEA = {'style': 'clue', 'text': 'FEB 1959', 'highlight': '1959', 'chapter': 1,
                 'payoff': 'Investigators say the tent was cut open from the inside.',
                 'scene': 'February 1959, northern Urals a small section of snow-dusted canvas tent wall with one '
                          'long slit, on near-black under one hard cold light, no people.', 'bound': ''}

    def test_the_story_says_the_tent_was_empty(self):
        said = thumbs.empty_things('Mikhail Sharavin dug at the snow along the canvas and found the tent empty. '
                                   'Their boots were still inside.')
        self.assertIn('tent', said)
        idea = thumbs.fear_ideas({'thumbnail_ideas': [self.TENT_IDEA], 'era': ERA, 'region': REGION}, 7)[0]
        self.assertEqual(thumbs.empty_subject(idea, said), 'tent')
        marked = {**idea, 'empty': 'tent'}
        self.assertTrue(thumbs._empty_scene(marked))
        self.assertEqual(thumbs.people_texts(marked), ('a dark photo of a tent with people in it',
                                                       'a dark photo of an empty tent'))

    def test_a_layout_note_is_no_empty_place(self):
        self.assertEqual(thumbs.empty_things('A bare snowy slope at dusk, empty space left.'), set())
        idea = {'thing': 'a dark photo of a bare snowy slope', 'scene': 'a bare snowy slope at dusk, empty space left'}
        self.assertFalse(thumbs._empty_scene(idea))
        self.assertTrue(thumbs._empty_scene({**idea, 'scene': 'an abandoned cabin at dusk'}))

    def test_fear_ideas_for_marks_the_empty_subject(self):
        plan = {'thumbnail_ideas': [self.TENT_IDEA], 'era': ERA, 'region': REGION, 'genre': 'fear',
                'title': 'The tent on Kholat Syakhl', 'keyword': 'Dyatlov Pass incident',
                'chapters': [{'title': 'One'}]}
        chapters = [{'segments': [{'lines': ['On 26 February 1959 a searcher found the tent empty.',
                                             'Investigators say the tent was cut open from the inside.']}]}]
        kept = thumbs.fear_ideas_for(plan, chapters)
        self.assertEqual(kept[0]['text'], 'FEB 1959')
        self.assertEqual(kept[0].get('empty'), 'tent')

    def test_a_person_in_an_object_or_place_picture_is_turned_down(self):
        picture = Image.new('RGB', (1280, 720), (40, 40, 40))

        def small_face(image, threshold=0.6):  # Found only in a crop, and only above the crop threshold.
            return [(1, 1, 5, 5, 0.9)] if image.shape[1] < 1280 and threshold >= thumbs.PERSON_TILE_FACE else []

        with patch.object(thumbs, 'faces', small_face):
            self.assertTrue(thumbs.person_in(thumbs.Source(picture, 'paint')))
            self.assertFalse(thumbs.person_in(thumbs.Source(picture, 'host')))
            self.assertFalse(thumbs.person_in(thumbs.Source(picture, 'archive')))
        with patch.object(thumbs, 'faces', lambda image, threshold=0.6: [(1, 1, 5, 5, 0.8)] if threshold <= 0.8 else []):
            # A crop's weak face (an ornament on a crown) is no person; the same score on the whole picture still is.
            self.assertTrue(thumbs.person_in(thumbs.Source(picture, 'paint')))
        with patch.object(thumbs, 'faces', lambda image, threshold=0.6: [(1, 1, 5, 5, 0.8)]
                          if image.shape[1] < 1280 and threshold <= 0.8 else []):
            self.assertFalse(thumbs.person_in(thumbs.Source(picture, 'paint')))

    def test_a_small_figure_in_a_tent_the_story_says_was_empty_is_seen_in_a_crop(self):
        class Matcher:
            """The whole picture fits 'with people' by 0.5 (under EMPTY_MARGIN); the doorway crop by 1.3."""

            def logits(self, pictures, texts):
                rows = [[0.5, 0.0]] if len(pictures) == 1 else [[1.3 if index == 12 else -2.0, 0.0]
                                                                for index in range(len(pictures))]
                return np.asarray(rows)

        idea = {'thing': 'a dark photo of a canvas tent wall', 'scene': 'a canvas tent wall with a slit', 'style': 'clue'}
        with patch.object(thumbs, 'faces', lambda image, threshold=0.6: []):
            source = thumbs.Source(Image.new('RGB', (640, 360)), 'paint')
            self.assertFalse(thumbs._peopled(source, {**idea, 'scene': idea['scene'] + ', nobody'}, Matcher()))
            source = thumbs.Source(Image.new('RGB', (640, 360)), 'paint')
            self.assertTrue(thumbs._peopled(source, {**idea, 'empty': 'tent'}, Matcher()))
            self.assertFalse(thumbs._peopled(thumbs.Source(Image.new('RGB', (640, 360)), 'paint'), idea, Matcher()))

    def test_which_ideas_must_show_nobody(self):
        self.assertTrue(thumbs.no_person_idea(self.TENT_IDEA))
        self.assertTrue(thumbs.no_person_idea({'style': 'host_evidence', 'scene': 'a pair of felt boots on snow'}))
        self.assertFalse(thumbs.no_person_idea({'style': 'silhouette', 'scene': 'a lone pine'}))
        self.assertFalse(thumbs.no_person_idea({'style': 'place', 'scene': 'a lone keeper on the rocks'}))

    def make(self, text, rank, score, kind='paint', style='clue'):
        source = thumbs.Source(Image.new('RGB', (64, 36)), kind, clip_id=f'{text}-{kind}')
        c = thumbs.Composite(image=Image.new('RGB', (64, 36)), text_mask=np.zeros((36, 64), np.uint8),
                             text_box=(0, 0, 1, 1), face_box=None, source=source,
                             idea={'style': style, 'text': text, 'rank': rank}, layout='picture')
        c.checks, c.score, c.notes = {'passed': True, 'contrast': 9.0}, score, {'genre': 'fear', 'text': text}
        return c

    def test_the_strongest_honest_idea_leads_when_close(self):
        date, boots = self.make('FEB 1959', 2, 0.96), self.make('NO BOOTS', 0, 0.67)
        self.assertIs(thumbs.fear_pick([date, boots], 3)[0], boots)
        far = self.make('NO BOOTS', 0, 0.96 - thumbs.FIRST_IDEA_MARGIN - 0.05)
        self.assertIs(thumbs.fear_pick([date, far], 3)[0], date)

    def test_a_real_archive_picture_is_preferred_for_a_clue(self):
        self.assertGreater(thumbs.REAL_BONUS, 0)
        page = self.make('FEB 1959', 1, 0.0, kind='archive')
        paint = self.make('FEB 1959', 1, 0.0)
        for c in (page, paint):
            c.checks.update(cap_small=40, cap_first=40)
        with patch.object(thumbs, 'small_clarity', lambda c: 0.5):
            thumbs.score([page, paint])
        self.assertAlmostEqual(page.score - paint.score, thumbs.REAL_BONUS, places=3)


# ----- 5. the narration voice gets the plan's say_as --------------------------------------------------------------

class SayAsTests(unittest.TestCase):
    PLAN = {'say_as': {'Kholat Syakhl': 'KHO-lat SYAH-kul'}}

    def test_any_engine_with_use_say_as_gets_them(self):
        class Engine:
            table = None

            def use_say_as(self, table):
                self.table = table

        engine = Engine()
        self.assertTrue(autopilot.give_say_as(engine, self.PLAN))
        self.assertEqual(engine.table, self.PLAN['say_as'])

    def test_without_voice_apply_plan_the_engine_is_asked_directly(self):
        class Engine:
            table = None

            def use_say_as(self, table):
                self.table = table

        engine = Engine()
        with patch.object(voices, 'apply_plan', None, create=True):
            self.assertTrue(autopilot.give_say_as(engine, self.PLAN))
        self.assertEqual(engine.table, self.PLAN['say_as'])

    def test_nothing_to_give_or_an_engine_that_takes_none(self):
        self.assertFalse(autopilot.give_say_as(object(), {}))
        self.assertFalse(autopilot.give_say_as(None, self.PLAN))
        with patch.object(voices, 'apply_plan', None, create=True):
            self.assertFalse(autopilot.give_say_as(object(), self.PLAN))

    def test_the_long_video_records_through_make_voice(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        service = AutopilotService(Path(folder), engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None)
        self.addCleanup(service.close)
        self.assertIs(service.voice_factory, autopilot.make_voice)


if __name__ == '__main__':
    unittest.main()
