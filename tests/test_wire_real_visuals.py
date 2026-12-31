"""Real visuals first in every long video (owner rule 11, 2026-12-21): archive -> fit-checked stock -> AI painting.

Offline, with a fake archive finder, a fake stock search, a fake painter and fake checkers. Nothing here asks the
network, Claude or the graphics card: SigLIP is never loaded (fit_ready is patched off where it would be).
"""
from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import archive  # noqa: E402
import autopilot  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
import fit  # noqa: E402
import imagegen  # noqa: E402
import longedit  # noqa: E402
import mixer  # noqa: E402
import thumbs  # noqa: E402

ERA, REGION = 'February 1959', 'Northern Urals'
SEA_ERA, SEA_REGION = 'December 1872', 'North Atlantic'


def picture(colour=(90, 90, 90), size=(64, 48)) -> Image.Image:
    return Image.new('RGB', size, colour)


def licence(title: str, name: str = 'Public domain', **more) -> dict:
    record = {'title': title, 'author': 'Unknown author', 'source': 'Wikimedia Commons',
              'source_url': f'https://upload.example/{title}.jpg', 'file_page': f'https://commons.example/File:{title}',
              'short_page': f'https://commons.example/?curid={abs(hash(title)) % 10 ** 6}', 'licence': name,
              'licence_url': '', 'attribution_required': name.startswith('CC BY'),
              'share_alike': name.startswith('CC BY-SA'), 'thumbnail_allowed': True, 'modification_allowed': True}
    record.update(more)
    return record


def match(folder: Path, name: str, *, kind='photo', person=False, victim=False, grayscale=True, index=0,
          licence_name='Public domain', **more) -> archive.Match:
    path = Path(folder) / f'{name}.jpg'
    picture((120, 120, 120), (300, 200)).save(path)
    return archive.Match(index=index, path=str(path), kind=kind, is_person=person, victim=victim,
                         grayscale=grayscale, licence=licence(name, licence_name, **more), score=0.8, scores={},
                         reason='test')


def chapter(*sentences, pictures=None) -> dict:
    pictures = pictures or [f'picture of {text}' for text in sentences]
    return {'title': 'A chapter', 'segments': [{'lines': list(sentences), 'pictures': list(pictures),
                                                'visual': 'snowy slope'}]}


class FakePainter:
    """Paints a plain picture per prompt, its red channel the prompt's number in the call; records every call."""

    def __init__(self, colour_of=None):
        self.calls, self.colour_of = [], colour_of or (lambda prompt, position: (10 + position, 20, 30))

    def paint(self, prompts, *, seeds=None, look='', negative='', on_picture=None, stop=None):
        self.calls.append({'prompts': list(prompts), 'seeds': list(seeds or []), 'negative': negative})
        for position, prompt in enumerate(prompts):
            if on_picture is not None:
                on_picture(position, picture(self.colour_of(prompt, position)))


def done(value) -> Future:
    future = Future()
    future.set_result(value)
    return future


# ----- 1. the archive is asked once per video, in the painter's order, and never breaks a video ------------

class FakeFinder:
    def __init__(self, answer=None, *, error=None, wait=0.0):
        self.answer, self.error, self.wait, self.asked = answer, error, wait, []
        self.report = {'requests': 3, 'seconds': 1.5, 'blocked': [], 'blocked_keys': ['https://blocked'],
                       'rejected': [], 'errors': []}

    def plan_video(self, plan, lines):
        self.asked.append((plan, list(lines)))
        if self.wait:
            time.sleep(self.wait)
        if self.error:
            raise self.error
        return self.answer(lines) if callable(self.answer) else list(self.answer or [])


class ArchiveSearchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.chapters = [chapter('One.', 'Two.', 'Three.'), chapter('Four.', 'Five.')]
        self.plan = {'title': 'The Dyatlov Pass incident', 'genre': 'fear', 'resolution': 'unsolved', 'era': ERA,
                     'region': REGION, 'people': [{'name': 'Igor Dyatlov', 'role': 'subject', 'living': 'no'}]}

    def service(self, factory) -> AutopilotService:
        service = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, thumb_matcher_factory=lambda: None,
                                   archive_factory=factory)
        self.addCleanup(service.close)
        return service

    def test_the_lines_are_asked_once_in_the_painters_order(self):
        self.assertEqual(autopilot.picture_lines(self.chapters),
                         [[{'line': 'One.', 'picture': 'picture of One.'}, {'line': 'Two.', 'picture': 'picture of Two.'},
                           {'line': 'Three.', 'picture': 'picture of Three.'}],
                          [{'line': 'Four.', 'picture': 'picture of Four.'}, {'line': 'Five.', 'picture': 'picture of Five.'}]])
        found = FakeFinder(lambda lines: [index if index in (1, 3) else None for index in range(len(lines))])
        made = []

        def factory(**options):
            made.append(options)
            return found

        service = self.service(factory)
        state = service._start_archive({'id': 'r', 'niche': 'mysteries'}, self.plan, self.chapters,
                                       wiki='Dyatlov Pass incident', matcher='checker', hosted=[{0}, set()])
        self.assertEqual(state['real'](0), [None, 1, None])
        self.assertEqual(state['real'](1), [3, None])
        self.assertEqual(len(found.asked), 1)  # Once per video, every line at once.
        story, lines = found.asked[0]
        self.assertEqual(story['wiki_title'], 'Dyatlov Pass incident')
        self.assertEqual(lines[0], {'line': '', 'picture': ''})  # The host's sentence: no picture is spent on it.
        self.assertEqual(made[0]['matcher'], 'checker')
        self.assertEqual(made[0]['time_limit'], autopilot.ARCHIVE_SECONDS)
        self.assertFalse(made[0]['rehearsal'])
        summary = service._archive_summary(state)
        self.assertEqual((summary['asked'], summary['matched'], summary['requests']), (True, 2, 3))

    def test_a_failing_archive_gives_every_line_none(self):
        service = self.service(lambda **options: FakeFinder(error=OSError('offline')))
        state = service._start_archive({'id': 'r'}, self.plan, self.chapters, matcher='checker')
        self.assertEqual(state['real'](0), [None, None, None])
        self.assertEqual(state['real'](1), [None, None])
        self.assertIn('offline', ' '.join(service._archive_summary(state)['errors']))

    def test_a_broken_factory_gives_every_line_none(self):
        def broken(**options):
            raise RuntimeError('no finder')

        state = self.service(broken)._start_archive({'id': 'r'}, self.plan, self.chapters, matcher='checker')
        self.assertEqual(state['real'](1), [None, None])

    def test_a_slow_archive_is_not_waited_for(self):
        finder = FakeFinder([1, 2, 3, 4, 5], wait=1.5)
        service = self.service(lambda **options: finder)
        with patch.object(autopilot, 'ARCHIVE_SECONDS_PLAIN', 0.1), patch.object(autopilot, 'ARCHIVE_CHECKS', 0.1):
            state = service._start_archive({'id': 'r'}, self.plan, self.chapters, matcher='checker')
            started = time.monotonic()
            self.assertEqual(state['real'](0), [])
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(service._archive_summary(state)['late'])

    def test_a_stopped_run_does_not_wait(self):
        halt = threading.Event()
        service = self.service(lambda **options: FakeFinder([1, 2, 3, 4, 5], wait=1.5))
        state = service._start_archive({'id': 'r'}, self.plan, self.chapters, matcher='checker', halt=halt)
        halt.set()
        started = time.monotonic()
        self.assertEqual(state['real'](0), [])
        self.assertLess(time.monotonic() - started, 1.0)

    def test_nothing_is_asked_without_the_checker_or_for_a_legend(self):
        asked = []
        service = self.service(lambda **options: asked.append(options) or FakeFinder([]))
        for plan, checker in ((self.plan, None), ({**self.plan, 'resolution': 'legend'}, 'checker')):
            state = service._start_archive({'id': 'r'}, plan, self.chapters, matcher=checker)
            self.assertFalse(state['asked'])
            self.assertEqual(state['real'](0), [None, None, None])
        self.assertEqual(asked, [])

    def test_every_genre_is_asked(self):
        asked = []
        service = self.service(lambda **options: asked.append(options) or FakeFinder([]))
        state = service._start_archive({'id': 'r', 'niche': 'space facts'}, {'title': 'Apollo 11'}, self.chapters,
                                       matcher='checker')
        self.assertTrue(state['asked'])
        state['real'](0)
        self.assertEqual(asked[0]['time_limit'], autopilot.ARCHIVE_SECONDS_PLAIN)  # No article to start from.

    def test_a_rehearsal_asks_the_archive_almost_nothing(self):
        made = []
        service = self.service(lambda **options: made.append(options) or FakeFinder([]))
        state = service._start_archive({'id': 'r', 'rehearsal': True}, self.plan, self.chapters, matcher='checker')
        state['real'](0)
        self.assertTrue(made[0]['rehearsal'])
        self.assertEqual(made[0]['time_limit'], autopilot.ARCHIVE_REHEARSAL['time_limit'])
        real = fit.Matcher.__new__(fit.Matcher)  # A real checker's type, never loaded.
        with patch.object(archive, 'ArchiveFinder', lambda **options: options):
            options = AutopilotService._default_archive(matcher=real, time_limit=240.0, rehearsal=True)
            self.assertEqual({key: options[key] for key in ('budget', 'downloads', 'time_limit')},
                             autopilot.ARCHIVE_REHEARSAL)
            self.assertEqual(AutopilotService._default_archive(matcher=real, time_limit=240.0)['time_limit'], 240.0)
            # A stand-in checker (a test's fake) can vouch for nothing: the real archive is never asked with it.
            self.assertIsNone(AutopilotService._default_archive(matcher='fake', time_limit=240.0))


# ----- 2. archive -> stock -> painting, per sentence --------------------------------------------------------

class OrderTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(autopilot, 'fit_ready', lambda: False))  # SigLIP is never loaded here.

    def test_archive_then_stock_then_painting(self):
        lines = ['The tent stood.', 'The slope was bare.', 'They walked down.', 'The forest was near.']
        real = [None, match(self.work, 'tent', index=1), None, None]
        stock = {1: {'id': 'clipA', 'file': 'a.mp4'}, 2: {'id': 'clipB', 'file': 'b.mp4'}}  # 1 loses to the archive.
        painter = FakePainter()
        files = AutopilotService._paint_chapter(painter, chapter(*lines), self.work, 1, real=real,
                                                found=done((stock, [{'segment': 0}])), plan={'title': 'x'})
        self.assertTrue(str(files[1]).endswith('archive1-2.jpg'))
        self.assertTrue(Path(files[1]).is_file())
        self.assertEqual(files[2], stock[2])
        self.assertTrue(str(files[0]).endswith('picture1-1.png') and str(files[3]).endswith('picture1-2.png'))
        self.assertTrue(Path(files[0]).is_file() and Path(files[3]).is_file())
        self.assertEqual(painter.calls[0]['prompts'][0].split(',')[0], 'picture of The tent stood.')
        painted = ' '.join(painter.calls[0]['prompts'])
        self.assertNotIn('The slope was bare', painted)  # A matched sentence is never painted (GPU time saved).
        self.assertNotIn('They walked down', painted)
        self.assertEqual(len(painter.calls[0]['prompts']), 2)
        self.assertEqual(set(files.real), {1})
        self.assertEqual(files.real[1]['kind'], 'photo')

    def test_the_stock_search_skips_the_real_pictures_and_the_hosts_lines(self):
        asked = []

        def find(library, chapter_, used, lock, **options):
            asked.append(options)
            return {}, []

        real = [None, None, match(self.work, 'map', index=2, kind='map')]
        with patch.object(AutopilotService, '_find_stock', staticmethod(find)):
            AutopilotService._paint_chapter(FakePainter(), chapter('a.', 'b.', 'c.'), self.work, 2, library='lib',
                                            real=real, hosted={0}, plan={'title': 'x'})
        self.assertEqual(asked[0]['skip'], {0, 2})

    def test_an_offline_archive_leaves_stock_and_painting_as_before(self):
        painter = FakePainter()
        files = AutopilotService._paint_chapter(painter, chapter('a.', 'b.'), self.work, 1, real=lambda: [None, None],
                                                found=done(({}, [])), plan={'title': 'x'})
        self.assertEqual(len(painter.calls[0]['prompts']), 2)
        self.assertEqual(files.real, {})

    def test_a_real_picture_whose_file_is_gone_is_painted(self):
        gone = match(self.work, 'gone')
        Path(gone.path).unlink()
        painter = FakePainter()
        files = AutopilotService._paint_chapter(painter, chapter('a.'), self.work, 1, real=[gone], found=done(({}, [])))
        self.assertEqual(len(painter.calls[0]['prompts']), 1)
        self.assertTrue(str(files[0]).endswith('.png'))

    def test_the_ai_run_guard_asks_stock_for_a_long_run_of_paintings(self):
        lines = [f'Sentence {number}.' for number in range(9)]
        real = [match(self.work, 'first', index=0)] + [None] * 8
        asked = []

        def find(library, chapter_, used, lock, **options):
            asked.append(options)
            only = options.get('only') or set()
            return {place: {'id': f'clip{place}', 'file': f'{place}.mp4'} for place in sorted(only)[:1]}, []

        with patch.object(AutopilotService, '_find_stock', staticmethod(find)):
            files = AutopilotService._paint_chapter(FakePainter(), {'segments': [
                {'lines': lines[:3], 'pictures': lines[:3]}, {'lines': lines[3:6], 'pictures': lines[3:6]},
                {'lines': lines[6:], 'pictures': lines[6:]}]}, self.work, 1, library='lib', real=real,
                found=done(({}, [{'segment': 0}])), plan={'title': 'x'})
        kinds = ['archive' if index in files.real else 'stock' if isinstance(item, dict) else 'ai'
                 for index, item in enumerate(files)]
        self.assertEqual((kinds.count('stock'), kinds.count('ai')), (2, 6))  # Looked at again after each break.
        self.assertEqual(mixer.run_breaks(kinds), [])  # No more than MAX_AI_RUN paintings in a row.
        self.assertTrue(all(options['per_segment'] == 1 for options in asked))

    def test_run_breaks(self):
        self.assertEqual(mixer.run_breaks(['ai'] * 4), [])
        self.assertEqual(mixer.run_breaks(['ai'] * 5), [[2, 1, 3, 0, 4]])
        self.assertEqual(len(mixer.run_breaks(['ai'] * 12)), 2)
        self.assertEqual(mixer.run_breaks(['ai', 'ai', None, 'ai', 'ai', 'ai']), [])


# ----- 3. the stock search: concrete words, more candidates, the same fit check, no today in a 1959 story ----

class StockTests(unittest.TestCase):
    def test_queries_are_concrete_and_era_neutral(self):
        queries = mixer.line_queries('February 1959, Northern Urals, footprints in the snow leading down a mountain '
                                     'slope at night', ERA, REGION)
        self.assertEqual(queries[0], 'footprints snow mountain slope')
        self.assertTrue(all('1959' not in query and 'Urals' not in query for query in queries))
        self.assertEqual(mixer.line_queries('a tall cedar tree at the edge of a snowy forest', ERA, REGION)[0],
                         'cedar tree snowy forest')
        self.assertEqual(mixer.line_queries('a deep ravine in the taiga filled with snow', ERA, REGION)[0],
                         'deep ravine taiga snow')
        self.assertEqual(mixer.line_queries('Igor Dyatlov', ERA, REGION), [])

    def test_more_candidates_the_same_fit_check_and_no_modern_clip_in_a_1959_story(self):
        class Library:
            def __init__(self):
                self.queries = []

            def search(self, query):
                self.queries.append(query)
                return [{'id': f'{query}-{number}', 'duration': 30, 'about': query} for number in range(10)]

            def thumbnail(self, clip):
                return clip['id']

            def download(self, clip):
                return clip['id']

        class Matcher:
            """Every preview fits its sentence; the ones whose id ends in 0-4 look like today."""

            def logits(self, pictures, texts):
                if texts[0] == mixer.MODERN_SIGHTS[0]:  # The remote-place check: nothing modern in any of them.
                    return np.full((len(pictures), len(texts)), -12.0)
                if texts[0] == mixer.PEAK_SIGHTS[0]:  # Low rounded hills, as in the Urals.
                    return np.asarray([[-12.0, -4.0]] * len(pictures))
                rows = []
                for item in pictures:
                    modern = isinstance(item, str) and item[-1] in '01234'
                    rows.append([5.0] + [-9.0] * (len(texts) - 3) + ([0.0, 3.0] if modern else [4.0, 0.0]))
                return np.asarray(rows)

            def judge(self, description, frames, tags=''):
                return {'fits': True}

        library = Library()
        plan = chapter('Intro.', 'The slope.', 'The forest.', 'The ravine.',
                       pictures=['the host', 'a bare snowy mountain slope in winter', 'a snowy forest of cedar trees',
                                 'a deep ravine full of snow'])
        with patch.object(mixer, 'frames_from', lambda file, start, seconds: [file, file, file]), \
                patch.object(mixer, 'in_period', lambda matcher, pictures, twins: {'fits': not pictures[0][-1] in '01234'}):
            report = []
            chosen = mixer.pick_stock(library, Matcher(), plan, set(), threading.Lock(), share=1.0, era=ERA,
                                      region=REGION, per_segment=None, recent=True, report=report, genre='fear')
        self.assertEqual(sorted(chosen), [1, 2, 3])  # One clip for every sentence it fits (not one per segment).
        self.assertTrue(all(clip['id'][-1] not in '01234' for clip in chosen.values()))  # Never a modern-looking one.
        self.assertGreater(len(library.queries), 2)  # The segment's own search and the sentences' own searches.
        self.assertGreater(report[0]['found'], 16)  # More candidates than the 16 of before are looked at.
        self.assertLessEqual(report[0]['found'], 10 * len(library.queries))
        self.assertEqual(mixer.CANDIDATES, 24)

    def test_the_fit_floor_is_unchanged(self):
        self.assertEqual((fit.FLOOR, fit.MARGIN, mixer.PERIOD_GAP), (-4.6, 1.0, 1.0))

    def test_a_1959_story_is_checked_against_today(self):
        twins = imagegen.period_twins('a snowy forest', ERA, imagegen.RECENT_BEFORE)
        self.assertIn('smartphones', twins[1])
        self.assertIsNone(imagegen.period_twins('a snowy forest', ERA))  # As before, without recent.


# ----- 4. paintings: no body shapes, no motif over and over, no anachronism ----------------------------------

class PaintingSafetyTests(unittest.TestCase):
    BELONGINGS = "the captain's and the crew's belongings under blankets on the forecastle floor"

    def test_the_rehearsal_line_is_painted_again_as_its_concrete_things(self):
        flagged = []

        def safety(pictures):
            flags = [item.getpixel((0, 0))[1] == 99 for item in pictures]
            flagged.append(flags)
            return flags

        def colour(prompt, position):
            return (10, 99, 30) if 'blankets' in prompt else (10, 20, 30)  # Only the blankets read as bodies.

        painter, kept = FakePainter(colour), {}
        reports = imagegen.paint_sentences(painter, [self.BELONGINGS, 'a sounding rod lying on a wooden deck'],
                                           genre='fear', era=SEA_ERA, region=SEA_REGION, safety=safety,
                                           keep=lambda index, item: kept.__setitem__(index, item))
        self.assertEqual(len(painter.calls), 2)
        again = painter.calls[1]['prompts'][0]
        self.assertIn('sea chests', again)
        self.assertIn('Bible', again)
        self.assertNotIn('blanket', again)
        self.assertIn('corpse', painter.calls[1]['negative'])
        self.assertLessEqual(imagegen.clip_tokens(painter.calls[1]['negative']), imagegen.CLIP_LIMIT)
        self.assertEqual(sorted(kept), [0, 1])
        self.assertEqual((reports[0]['unsafe'], reports[0]['dropped']), (1, False))

    def test_flagged_twice_gets_no_picture(self):
        painter, kept = FakePainter(), {}
        reports = imagegen.paint_sentences(painter, [self.BELONGINGS, 'a ship at sea'], genre='fear', era=SEA_ERA,
                                           safety=lambda pictures: [item.getpixel((0, 0))[0] == 10 for item in pictures],
                                           keep=lambda index, item: kept.__setitem__(index, item))
        self.assertEqual(sorted(kept), [1])
        self.assertTrue(reports[0]['dropped'])
        self.assertEqual(reports[0]['unsafe'], 2)

    def test_with_the_sentence_check_too(self):
        class Matcher:
            def logits(self, pictures, texts):
                return np.zeros((len(pictures), len(texts)))  # Every picture fits its sentence.

        painter, kept = FakePainter(lambda prompt, position: (10 + position, 120, 130)), {}  # Light enough to see (imagegen.murky).
        imagegen.paint_sentences(painter, [self.BELONGINGS, 'a ship at sea'], genre='fear', era=SEA_ERA,
                                 matcher=Matcher(), safety=lambda pictures: [False] * len(pictures),
                                 keep=lambda index, item: kept.__setitem__(index, item))
        self.assertEqual(sorted(kept), [0, 1])
        self.assertEqual(len(painter.calls), 1)

    def test_a_failing_safety_check_keeps_the_pictures(self):
        def broken(pictures):
            raise RuntimeError('out of memory')

        kept = {}
        imagegen.paint_sentences(FakePainter(), ['a ship at sea'], genre='fear', safety=broken,
                                 keep=lambda index, item: kept.__setitem__(index, item))
        self.assertEqual(list(kept), [0])

    def test_body_flags_reads_archives_body_labels(self):
        class Matcher:
            def __init__(self):
                self.texts = []

            def logits(self, pictures, texts):
                self.texts.append(list(texts))
                return np.asarray([[-3.0 if item.getpixel((0, 0))[0] == 1 else -9.0 for _ in texts] for item in pictures])

        checker = Matcher()
        self.assertEqual(imagegen.body_flags(checker, [picture((1, 0, 0)), picture((2, 0, 0))]), [True, False])
        self.assertTrue(all(label in archive.UNSAFE_LABELS for label in checker.texts[0]))
        self.assertIn('a photo of a body in a morgue', checker.texts[0])
        self.assertNotIn('a photo of a naked person', checker.texts[0])

    def test_a_painting_flagged_twice_gets_stock_or_the_host(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(autopilot, 'fit_ready', lambda: False))
        flags = patch.object(imagegen, 'body_flags', lambda checker, pictures: [item.getpixel((0, 0))[0] == 11
                                                                                 for item in pictures])
        asked = []

        def find(library, chapter_, used, lock, **options):
            asked.append(options)
            return ({place: {'id': 'snow', 'file': 's.mp4'} for place in options.get('only') or ()}, [{'segment': 0}])

        class Checker:
            def logits(self, pictures, texts):
                return np.zeros((len(pictures), len(texts)))

        def colour(prompt, position):  # Read as a body: the belongings, and their concrete things painted again.
            return (11, 90, 90) if any(word in prompt for word in ('belongings', 'trunk', 'chests')) else (10, 90, 90)

        lines = chapter('The hut.', 'Their belongings were there.', 'The pass.')
        fear = {'title': 'x', 'genre': 'fear'}  # The body check is for fear paintings only.
        with flags, patch.object(AutopilotService, '_find_stock', staticmethod(find)):
            files = AutopilotService._paint_chapter(FakePainter(colour), lines, work, 1, library='lib',
                                                    matcher=Checker(), found=done(({}, [])), plan=fear)
        self.assertEqual(files[1], {'id': 'snow', 'file': 's.mp4'})
        self.assertEqual(files.unsafe, [1])
        self.assertEqual(asked[-1]['only'], {1})
        self.assertIn('could read as a body', files.note)
        with flags:
            files = AutopilotService._paint_chapter(FakePainter(colour), lines, work, 2, matcher=Checker(),
                                                    found=done(({}, [])), plan=fear)
        self.assertIsNone(files[1])  # No stock: the host has the screen.
        self.assertTrue(str(files[0]).endswith('.png') and str(files[2]).endswith('.png'))


class MotifTests(unittest.TestCase):
    def test_a_striking_motif_at_most_three_times_a_video(self):
        motifs, painter = {}, FakePainter()
        boats = ['a small empty rowing boat on a dark sea'] * 6
        decks = ['the empty deck of a wooden brigantine at sea'] * 8
        for batch in (boats, decks):  # Two chapters share one video's count.
            imagegen.paint_sentences(painter, batch, genre='fear', era=SEA_ERA, region=SEA_REGION, motifs=motifs)
        prompts = [prompt for call in painter.calls for prompt in call['prompts']]
        moons = [prompt for prompt in prompts if imagegen.MOTIFS['moon'].search(prompt)]
        boats_shown = [prompt for prompt in prompts if 'boat' in prompt and 'shot' not in prompt]
        self.assertLessEqual(len(moons), imagegen.MOTIF_LIMIT)
        self.assertEqual(len(boats_shown), imagegen.MOTIF_LIMIT)  # The rest are framed otherwise.
        self.assertTrue(any('close detail shot' in prompt for prompt in prompts))
        self.assertTrue(any('wide establishing shot' in prompt for prompt in prompts))
        self.assertTrue(any(light in prompt for prompt in prompts for light in imagegen.MOTIF_LIGHTS['outside']))
        self.assertTrue(all(imagegen.clip_tokens(prompt) <= imagegen.CLIP_LIMIT for prompt in prompts))

    def test_a_said_moon_is_left_out_once_it_was_shown_enough(self):
        self.assertEqual(imagegen.without_moon('a small boat on a dark sea under a bright full moon'),
                         'a small boat on a dark sea')
        prompt = imagegen.sentence_prompt('a ship drifting on a calm sea under a full moon', genre='fear', era=SEA_ERA,
                                          avoid=frozenset({'moon'}))
        self.assertNotIn('moon', prompt)
        self.assertTrue(any(light in prompt for light in imagegen.MOTIF_LIGHTS['outside']))

    def test_moonlight_through_a_window_is_not_the_moon(self):
        self.assertEqual(imagegen.motifs_in('a cabin, lit by a shaft of cold moonlight through a window', inside=True),
                         set())
        self.assertEqual(imagegen.motifs_in('a ship under a full moon'), {'moon'})

    def test_explainer_prompts_are_not_touched(self):
        painter = FakePainter()
        imagegen.paint_sentences(painter, ['a jar of coins under a full moon'] * 5, style='style', motifs={})
        self.assertEqual(painter.calls[0]['prompts'], [imagegen.sentence_prompt('a jar of coins under a full moon',
                                                                                style='style')] * 5)
        self.assertEqual(painter.calls[0]['negative'], imagegen.NEGATIVE)


class PeriodPaintingTests(unittest.TestCase):
    def test_a_period_fear_batch_rules_out_a_modern_ship(self):
        painter = FakePainter()
        imagegen.paint_sentences(painter, ['a sounding rod lying on the deck'], genre='fear', era=SEA_ERA,
                                 region=SEA_REGION)
        negative = painter.calls[0]['negative']
        self.assertTrue(negative.startswith(imagegen.NEGATIVE))
        for word in ('modern ship', 'steel hull', 'engine', 'power lines', 'cars', 'monochrome'):
            self.assertIn(word, negative)
        self.assertLessEqual(imagegen.clip_tokens(negative), imagegen.CLIP_LIMIT)

    def test_a_painted_story_picture_is_never_black_and_white_unless_asked(self):
        # Without colour it looks like an old photograph, which a viewer takes for a real one.
        for description, wanted in (('a kitchen with pots and pans', True), ('an old black-and-white photograph on a table', False)):
            painter = FakePainter()
            imagegen.paint_sentences(painter, [description], genre='fear', era='2019', region=SEA_REGION)
            self.assertEqual('monochrome' in painter.calls[0]['negative'], wanted, description)

    def test_a_1959_story_rules_out_todays_things_and_a_story_of_today_nothing(self):
        self.assertEqual(imagegen.period_negative(['a tent in the snow'], ERA, 'fear'), imagegen.RECENT_NEGATIVE)
        self.assertEqual(imagegen.period_negative(['a tent in the snow'], '2019', 'fear'), '')
        self.assertEqual(imagegen.period_negative(['a street in the 1790s'], '', 'explainer'), '')
        both = imagegen.negative_for(imagegen.negative_for(imagegen.NEGATIVE, imagegen.PERIOD_NEGATIVE),
                                     imagegen.SAFE_NEGATIVE)
        self.assertLessEqual(imagegen.clip_tokens(both), imagegen.CLIP_LIMIT)
        self.assertTrue(both.startswith(imagegen.NEGATIVE))


# ----- 5. editing real stills -------------------------------------------------------------------------------

class EditTests(unittest.TestCase):
    PERSON = {'kind': 'photo', 'is_person': True, 'victim': True, 'grayscale': True}
    PAGE = {'kind': 'document', 'grayscale': True}
    PLACE = {'kind': 'photo', 'grayscale': True}
    COLOUR = {'kind': 'photo', 'grayscale': False}

    def test_grades_per_kind(self):
        self.assertEqual(longedit.real_grade(self.PLACE, 'fear'), longedit.fear_grade(archival=True))
        self.assertEqual(longedit.real_grade(self.COLOUR, 'fear'), longedit.fear_grade())
        self.assertEqual(longedit.real_grade(self.PERSON, 'fear'), longedit.PLAIN_GRADE)  # No horror grade on a person.
        looks = [longedit.shot_look(shot) for shot in (
            {'kind': 'picture'}, {'kind': 'presenter'}, {'kind': 'clip'}, {'kind': 'clip', 'real': self.PLACE},
            {'kind': 'clip', 'real': self.COLOUR}, {'kind': 'clip', 'real': self.PERSON})]
        self.assertEqual(looks, ['painted', 'painted', 'footage', 'archival', 'footage', 'plain'])
        painted = [{'start': 0.0, 'end': 2.0, 'kind': 'picture'}, {'start': 2.0, 'end': 4.0, 'kind': 'presenter'}]
        self.assertEqual(longedit.studio_grade(painted), longedit.fear_grade(painted=True))  # As before.

    def test_the_mixed_grade_switches_per_shot(self):
        shots = [{'start': 0.0, 'end': 1.0, 'kind': 'picture'}, {'start': 1.0, 'end': 2.0, 'kind': 'clip', 'real': self.PLACE},
                 {'start': 2.0, 'end': 3.0, 'kind': 'clip'}, {'start': 3.0, 'end': 4.0, 'kind': 'clip', 'real': self.PERSON}]
        grade = longedit.studio_grade(shots)
        self.assertIn("eq=contrast=1.08:brightness=-0.04:enable='between(t,1.000,1.999)'", grade)  # Archival.
        self.assertIn("eq=saturation=0.72:contrast=1.08:brightness=-0.04:enable='between(t,2.000,2.999)'", grade)
        self.assertIn("vignette=PI/6:enable='not(between(t,3.000,3.999))'", grade)  # No vignette on a person.
        ffmpeg = shutil.which('ffmpeg') or self.tool()
        if ffmpeg is None:
            self.skipTest('FFmpeg is not installed')
        done_ = subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
                                'testsrc=size=160x90:rate=10:duration=4', '-vf', grade + ',format=yuv420p', '-f', 'null',
                                '-'], capture_output=True, text=True, timeout=120)
        self.assertEqual(done_.returncode, 0, done_.stderr)

    @staticmethod
    def tool():
        try:
            from local_runtime import executable
            return executable('ffmpeg')
        except Exception:  # noqa: BLE001
            return None

    def test_no_zoom_into_a_persons_face(self):
        self.assertEqual(longedit.real_move(self.PERSON, 0), 'drift')
        self.assertEqual(longedit.real_move(self.PERSON, 2), 'drift')
        chain = longedit.real_still_filter('0:v:0', self.PERSON, 6.0, (1500, 1000))
        zoom = chain.split('zoompan=z=')[1].split(':')[0]
        self.assertNotIn('on/', zoom)  # A constant crop: the camera drifts sideways, it never pushes in.
        self.assertIn("x=(iw-iw/zoom)*on/", chain)

    def test_a_slow_push_of_two_to_four_percent(self):
        self.assertEqual(longedit.real_amount(2.0), 0.02)
        self.assertEqual(longedit.real_amount(20.0), 0.04)
        self.assertEqual(longedit.real_move(self.PLACE, 0), 'push_in')
        self.assertIn('zoompan=z=1+0.0200*on/', longedit.real_still_filter('0:v:0', self.PLACE, 3.0, (1920, 1080)))

    def test_a_page_is_shown_whole_on_a_blurred_copy_and_held_longer(self):
        chain = longedit.real_still_filter('0:v:0', self.PAGE, 4.0, (800, 1100), tag='p')
        self.assertIn('gblur', chain)  # The dark blurred copy behind it.
        self.assertIn('[pc][pd]overlay', chain)
        self.assertIn('y=(ih-ih/zoom)/3', chain)  # Toward the heading, never a crop into the middle.
        self.assertNotIn('crop=3840:2160', chain)
        self.assertEqual(longedit.real_shortest(self.PAGE), 3.5)
        self.assertEqual(longedit.real_shortest(self.PERSON), 2.5)

    def test_a_short_real_shot_takes_time_from_the_painting_after_it(self):
        shots = [{'start': 0.0, 'end': 1.0, 'kind': 'picture', 'real': self.PAGE},
                 {'start': 1.0, 'end': 6.0, 'kind': 'picture'}]
        held = autopilot.hold_real(shots)
        self.assertEqual((held[0]['end'], held[1]['start']), (3.5, 3.5))

    def test_the_presenter_look_films_each_real_still_gently(self):
        filmed = []

        def still_clip(source, output, seconds, real, *, seed=0):
            filmed.append((Path(source).name, round(seconds, 3), real['kind']))
            return Path(output)

        reals = {1: {'file': 'archive1-2.jpg', 'kind': 'document', 'is_person': False, 'victim': False,
                     'grayscale': True, 'uses': 1}}
        shots = [{'start': 0.0, 'end': 2.0, 'kind': 'presenter', 'line': 0},
                 {'start': 2.0, 'end': 3.0, 'kind': 'picture', 'file': 'archive1-2.jpg', 'line': 1},
                 {'start': 3.0, 'end': 9.0, 'kind': 'picture', 'file': 'picture1-1.png', 'line': 2}]
        with patch.object(autopilot, 'still_clip', still_clip):
            made = AutopilotService._film_stills(shots, reals, Path('.'), 1)
        self.assertEqual(filmed, [('archive1-2.jpg', 3.5, 'document')])  # A page is held 3.5 s at least.
        self.assertEqual([(shot['kind'], shot['start'], shot['end']) for shot in made],
                         [('presenter', 0.0, 2.0), ('clip', 2.0, 5.5), ('picture', 5.5, 9.0)])
        self.assertEqual(made[1]['picture'], 'archive1-2.jpg')
        self.assertEqual(longedit.shot_look(made[1]), 'archival')
        self.assertEqual(autopilot.shot_seconds(made)['archive'], 3.5)
        with patch.object(autopilot, 'still_clip', side_effect=OSError('ffmpeg failed')):
            kept = AutopilotService._film_stills(shots, reals, Path('.'), 1)
        self.assertEqual((kept[1]['kind'], kept[1]['move']), ('picture', 1))  # Shown still, with the gentlest move.

    def test_stills_are_placed_over_stock_footage(self):
        scenes = [{'start': 0.0, 'end': 4.0, 'kind': 'shot', 'clip': {'id': 'a'}, 'at': 0.0},
                  {'start': 4.0, 'end': 8.0, 'kind': 'shot', 'clip': {'id': 'b'}, 'at': 0.0}]
        still = {'start': 2.0, 'end': 6.0, 'clip': {'id': 'archive', 'file': 'x.jpg', 'real': self.PLACE}}
        placed = longedit.place_stills(scenes, [still])
        self.assertEqual([(scene['start'], scene['end']) for scene in placed], [(0.0, 2.0), (2.0, 6.0), (6.0, 8.0)])
        self.assertEqual(placed[1]['clip']['id'], 'archive')
        self.assertEqual(placed[2]['at'], 2.0)  # The stock shot carries on where it was left.

    def test_no_jump_scare_on_a_victims_photo(self):
        events = [{'time': 10.2, 'kind': 'boom', 'file': 'boom_1.wav'}, {'time': 10.4, 'kind': 'swell', 'file': 'swell.wav'},
                  {'time': 20.0, 'kind': 'boom', 'file': 'boom_2.wav'}]
        kept = longedit.quiet_cuts(events, [10.0])
        self.assertEqual([event['time'] for event in kept], [10.4, 20.0])


# ----- 6. credits, shares, thumbnails -----------------------------------------------------------------------

PLAN = {'title': 'The Dyatlov Pass incident', 'topic': 'Dyatlov Pass', 'keyword': 'dyatlov pass',
        'description': 'Nine hikers left their tent in the night. ' * 20, 'pinned_comment': 'What do you think?',
        'disclaimer': 'Sources in the description.', 'hashtags': ['#mystery'], 'tags': ['dyatlov'],
        'thumbnail_text': 'THE TENT', 'chapters': [{'title': 'The tent'}, {'title': 'The slope'}]}


def records(count: int, name: str = 'Public domain') -> list[dict]:
    return [{'licence': licence(f'Archive photo number {number} of the search in the snow', name), 'key': str(number)}
            for number in range(count)]


class CreditTests(unittest.TestCase):
    def test_credits_follow_the_description_within_the_limit(self):
        seo = autopilot.long_seo(PLAN, [0.0, 60.0], 'script', reading='Further reading: x', real=records(3))
        self.assertLessEqual(len(seo['description']), autopilot.DESCRIPTION_LIMIT)
        self.assertTrue(seo['description'].startswith(PLAN['description'].strip()[:200]))
        self.assertIn(archive.CREDIT_HEADER, seo['description'])
        self.assertTrue(seo['description'].endswith('Further reading: x'))  # Still last.
        self.assertFalse(seo['credits_in_pinned'])

    def test_credits_never_push_out_the_description(self):
        seo = autopilot.long_seo(PLAN, [0.0, 60.0], 'script', real=records(60))
        self.assertLessEqual(len(seo['description']), autopilot.DESCRIPTION_LIMIT)
        self.assertIn(PLAN['description'].strip(), seo['description'])
        self.assertTrue(seo['credits_in_pinned'])
        self.assertIn('Archive photo number 59', seo['pinned_comment'])
        self.assertTrue(seo['pinned_comment'].startswith('What do you think?'))

    def test_required_attribution_stays_in_the_description(self):
        seo = autopilot.long_seo(PLAN, [0.0, 60.0], 'script', real=records(3, 'CC BY-SA 4.0') + records(50))
        self.assertLessEqual(len(seo['description']), autopilot.DESCRIPTION_LIMIT)
        self.assertIn('CC BY-SA 4.0', seo['description'])
        self.assertIn('Archive photo number 2 ', seo['description'])

    def test_without_real_pictures_the_description_is_as_before(self):
        before = autopilot.long_seo(PLAN, [0.0, 60.0], 'script', 'Videos by Coverr')
        self.assertEqual(autopilot.long_seo(PLAN, [0.0, 60.0], 'script', 'Videos by Coverr', real=()), before)
        self.assertNotIn('archive_credit', before)

    def test_a_cc_by_sa_thumbnail_is_credited(self):
        thumb = {'licence': licence('The tent as found', 'CC BY-SA 4.0'), 'key': 'tent'}
        seo = autopilot.long_seo(PLAN, [0.0, 60.0], 'script', thumb=thumb)
        self.assertIn('Thumbnail adapted from "The tent as found"', seo['description'])


class ShareTests(unittest.TestCase):
    def test_screen_time_by_kind(self):
        shots = [{'start': 0.0, 'end': 4.0, 'kind': 'presenter'}, {'start': 4.0, 'end': 7.0, 'kind': 'picture'},
                 {'start': 7.0, 'end': 10.0, 'kind': 'clip', 'real': {'kind': 'photo'}},
                 {'start': 10.0, 'end': 16.0, 'kind': 'clip', 'stock': {}}]
        seconds = autopilot.shot_seconds(shots)
        self.assertEqual((seconds['host'], seconds['ai'], seconds['archive'], seconds['stock']), (4.0, 3.0, 3.0, 6.0))
        visuals = autopilot.visuals_of([{'screen': seconds, 'real': [{}], 'stock_scenes': 1, 'pictures': 1, 'ai_run': 1}])
        self.assertEqual(visuals['share'], {'archive': 0.188, 'stock': 0.375, 'ai': 0.188, 'host': 0.25, 'other': 0.0})
        self.assertEqual(visuals['ai_of_pictures'], 0.25)
        self.assertTrue(visuals['within_target'])
        self.assertEqual(autopilot.painted_run([{'kind': 'picture'}] * 3 + [{'kind': 'clip'}, {'kind': 'picture'}]), 3)

    def test_the_post_kit_says_nothing_new_for_a_video_without_real_pictures(self):
        visuals = autopilot.visuals_of([{'screen': {'stock': 10.0}}])
        self.assertEqual(autopilot.pictures_text({'visuals': visuals}), '')
        self.assertIn('real archive pictures 50%', autopilot.pictures_text(
            {'visuals': autopilot.visuals_of([{'screen': {'stock': 5.0, 'archive': 5.0}}]), 'real_pictures': 2}))


class ThumbnailTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def rows(self) -> list[dict]:
        made = []
        for name, more in (('person', {'is_person': True}), ('victim', {'victim': True}), ('page', {'kind': 'document'}),
                           ('blocked', {}), ('restricted', {'restricted': True}), ('place', {})):
            path = self.folder / f'{name}.jpg'
            picture((100, 100, 100), (320, 200)).save(path)
            record = {'path': str(path), 'file': str(path), 'kind': more.get('kind', 'photo'),
                      'is_person': more.get('is_person', False), 'victim': more.get('victim', False),
                      'key': 'https://blocked' if name == 'blocked' else name, 'chapter': 1,
                      'licence': licence(name, thumbnail_allowed=not more.get('restricted'))}
            made.append(record)
        return made

    def test_only_a_free_picture_without_a_person(self):
        allowed = autopilot.thumbnail_reals(self.rows(), ['https://blocked'])
        self.assertEqual([row['key'] for row in allowed], ['page', 'place'])

    def test_a_clue_puts_a_real_document_first(self):
        sources = thumbs.real_sources(autopilot.thumbnail_reals(self.rows(), ['https://blocked']))
        self.assertEqual([source.kind for source in sources], ['archive', 'archive'])
        painted = thumbs.Source(picture(), 'paint', ai=True)
        first = thumbs.page_first([painted], sources)
        self.assertEqual(first[0].record['key'], 'page')
        self.assertIs(first[1], painted)

    def test_a_thumbnail_on_a_real_picture_carries_its_licence(self):
        allowed = autopilot.thumbnail_reals(self.rows(), ['https://blocked'])
        source = thumbs.real_sources(allowed)[1]
        made = thumbs.Composite(image=picture(size=(1280, 720)), text_mask=np.zeros((1, 1)), text_box=(0, 0, 1, 1),
                                face_box=None, idea={'style': 'place', 'text': ''}, layout='picture', source=source)
        with patch.object(thumbs, 'long_candidates', lambda **options: [made]), \
                patch.object(thumbs, 'choose', lambda cands, n, face_first=False: cands):
            rows = thumbs.make_long_thumbnails(plan={}, chapters=[], starts=[], studio=True, work=self.folder,
                                               folder=self.folder, shown=[], cover=None, real=allowed)
        self.assertEqual(rows[0]['source'], 'archive')
        self.assertEqual(rows[0]['licence']['title'], 'place')
        self.assertFalse(rows[0]['ai'])


# ----- 7. a whole footage-look fear run with real pictures (every render faked) -----------------------------

class RunTests(unittest.TestCase):
    def test_a_long_run_shows_real_pictures_credits_them_and_records_the_shares(self):
        import test_autopilot_fear as harness
        from test_autopilot import FakeVoice
        import longform
        import voice as voice_module

        engine = harness.LabelEngine([harness.fear_fixtures.fear_item()], harness.fear_chapter)
        bank = harness.FakeBank(harness.FEAR_IDEA)
        scenes_seen, thumbs_asked = [], []
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        stills = folder / 'stills'
        stills.mkdir()

        def answer(lines):
            return [match(stills, f'photo{index}', index=index, kind='document' if index == 2 else 'photo',
                          licence_name='CC BY-SA 4.0' if index == 2 else 'Public domain')
                    if index in (1, 2, 5) and lines[index]['line'] else None for index in range(len(lines))]

        finder = FakeFinder(answer)

        def render(*, work, number, scenes, **options):
            scenes_seen.append(deepcopy(scenes))
            return harness.fake_render_chapter(work=work, number=number, scenes=scenes, **options)

        def thumbnailer(*, folder, real=(), **options):
            thumbs_asked.append(list(real))
            (Path(folder) / 'thumb1.jpg').write_bytes(b'jpg')
            first = real[0] if real else {}
            return [{'file': 'thumb1.jpg', 'style': 'clue', 'text': 'THE TENT', 'source': 'archive' if real else 'paint',
                     'licence': first.get('licence'), 'key': first.get('key', '')}]

        with patch.object(autopilot, 'render_chapter', render), \
                patch.object(autopilot, 'assemble_checked', harness.fake_assemble), \
                patch.object(autopilot, 'check_video', lambda path, duration: {'duration': 600.0, 'size_mb': 1.0}), \
                patch.object(autopilot, 'effects_track', lambda path, duration, events: path), \
                patch.object(autopilot, 'music_score', harness.fake_music_score), \
                patch.object(autopilot, 'timestamp', lambda: harness.STAMP), \
                patch.object(autopilot, 'fit_ready', lambda: False), \
                patch.object(longform, 'datetime', harness.FrozenDateTime), \
                patch.object(AutopilotService, '_fetch_chapter', staticmethod(harness.no_footage)), \
                patch.object(longform, 'opening_model', return_value=''):
            service = AutopilotService(folder, engine_factory=lambda: engine, youtube_factory=lambda: None,
                                       pexels_factory=lambda: None, long_pexels_factory=lambda: object(),
                                       voice_factory=lambda voice_id, speed=None: FakeVoice(),
                                       sound_pack=lambda: harness.SOUNDS, topics=bank, thumbnailer=thumbnailer,
                                       thumb_matcher_factory=lambda: 'checker', archive_factory=lambda **options: finder)
            try:
                run = service.submit('ghost stories', kind='long', minutes=10, look='footage')
                deadline = time.monotonic() + 90
                while service.snapshot(run['id'])['status'] not in autopilot.TERMINAL:
                    self.assertLess(time.monotonic(), deadline, 'The fake long run did not finish.')
                    time.sleep(0.05)
                run = service.snapshot(run['id'])
                out = folder / 'autopilot' / run['id']
                saved = json.loads((out / 'run.json').read_text(encoding='utf-8'))
                credits = (out / 'credits.txt').read_text(encoding='utf-8') if (out / 'credits.txt').is_file() else ''
                kit = (out / 'post1.txt').read_text(encoding='utf-8')
            finally:
                service.close()
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(len(finder.asked), 1)
        video = saved['shorts'][0]
        shown = [scene for chapter_ in scenes_seen for scene in chapter_ if longedit.real_of(scene.get('clip'))]
        self.assertTrue(shown)
        self.assertGreater(video['visuals']['share']['archive'], 0)
        self.assertEqual(set(video['visuals']['share']), set(autopilot.SCREEN_KINDS))
        self.assertGreaterEqual(video['real_pictures'], 1)
        self.assertTrue(video['archive']['search']['asked'])
        self.assertTrue(all(row['credit'] for row in video['archive']['pictures']))
        description = video['seo']['description']
        self.assertLessEqual(len(description), autopilot.DESCRIPTION_LIMIT)
        self.assertIn(archive.CREDIT_HEADER, description)
        self.assertIn(archive.CREDIT_HEADER, credits)
        self.assertIn('real archive picture', kit)
        self.assertTrue(thumbs_asked[0])
        self.assertNotIn('https://blocked', [row['key'] for row in thumbs_asked[0]])
        self.assertTrue(any('real archive photos' in note for note in saved['notes']))


if __name__ == '__main__':
    unittest.main()
