"""The review round of the real-visuals wiring (owner rule 11): the painter never waits on the archive, the body
check is for fear paintings only, two real stills in a row are both shown, every archive thumbnail is credited,
the attribution lines always fit, rehearsals spend little stock, shorts get archive pictures, fit-checked stock,
credits and shares through the autopilot itself, and a short never shows a near-miss clip.

Offline: fake finders, libraries, painters and checkers. No network, no graphics card, no Claude, no SigLIP.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import archive  # noqa: E402
import autopilot  # noqa: E402
from autopilot import AutopilotService, Pictures  # noqa: E402
import imagegen  # noqa: E402
import longedit  # noqa: E402
import mixer  # noqa: E402
import shortmaker  # noqa: E402
from test_autopilot import PACK, FakeVoice, ScriptEngine, fake_editor, short_item  # noqa: E402
from test_wire_real_visuals import PLAN, FakePainter, chapter, done, licence, match  # noqa: E402
import test_wire_shorts_real as shorts  # noqa: E402

FEAR = {'title': 'The Dyatlov Pass incident', 'genre': 'fear', 'resolution': 'unsolved', 'era': 'February 1959',
        'region': 'Northern Urals'}


# ----- archive.py: the two things autopilot and imagegen asked for --------------------------------------------

class ArchiveRequests(unittest.TestCase):
    def test_body_labels_are_named_and_all_unsafe(self):
        self.assertTrue(archive.BODY_LABELS)
        self.assertTrue(set(archive.BODY_LABELS) <= set(archive.UNSAFE_LABELS))

        class Checker:
            texts = None

            def logits(self, pictures, texts):
                Checker.texts = list(texts)
                return np.full((len(pictures), len(texts)), -9.0)

        imagegen.body_flags(Checker(), [shorts.Image.new('RGB', (8, 8))])
        self.assertEqual(Checker.texts, list(archive.BODY_LABELS))

    def test_stop_before_the_search_asks_nothing(self):
        calls = []

        def fetch(url, headers, timeout, limit):
            calls.append(url)
            raise AssertionError('no request may be made')

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        finder = archive.ArchiveFinder(cache_dir=folder, sources=[], matcher=object(),
                                       http=archive.Polite(fetch, sleep=lambda seconds: None))
        finder.stop()
        self.assertTrue(finder.stopped)
        found = finder.plan_video({**FEAR, 'wiki_title': 'Dyatlov Pass incident'},
                                  [{'line': 'The tent was cut open.', 'picture': 'a tent in the snow'}])
        self.assertEqual(found, [None])
        self.assertEqual(calls, [])
        self.assertTrue(any('stopped' in error for error in finder.report['errors']))
        self.assertIsNotNone(finder.http.deadline)  # Still stopped afterwards.

    def test_autopilot_stops_a_search_through_the_finder(self):
        class Finder:
            stopped = False

            def stop(self):
                Finder.stopped = True

        AutopilotService._stop_archive({'finder': Finder(), 'done': threading.Event()})
        self.assertTrue(Finder.stopped)
        Finder.stopped = False
        finished = threading.Event()
        finished.set()
        AutopilotService._stop_archive({'finder': Finder(), 'done': finished})
        self.assertFalse(Finder.stopped)  # A finished search is left alone.


# ----- the painter never waits on the archive ------------------------------------------------------------------

class PainterNeverWaits(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.work = self.root / 'work'
        self.work.mkdir()
        self.enterContext(patch.object(autopilot, 'fit_ready', lambda: False))

    def search(self, answer, gate: threading.Event):
        class Finder:
            report = {'requests': 1, 'seconds': 1.0}

            def plan_video(self, plan, lines):
                gate.wait(10)
                return answer(lines)

        service = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, thumb_matcher_factory=lambda: None,
                                   archive_factory=lambda **options: Finder())
        self.addCleanup(service.close)
        return service

    def test_paintings_start_at_once_and_real_pictures_are_swapped_in_later(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        photo = match(self.root, 'Tent on the slope')
        service = self.search(lambda lines: [None, photo, None], gate)
        lines = chapter('One.', 'Two.', 'Three.')
        state = service._start_archive({'id': 'r', 'niche': 'mysteries'}, FEAR, [lines], wiki='Dyatlov Pass incident',
                                       matcher='checker', hosted=[set()])
        painter = FakePainter()
        used, lock = {'snow-clip'}, threading.Lock()
        started = time.monotonic()
        files = AutopilotService._paint_chapter(painter, lines, self.work, 1, used=used, lock=lock, plan=FEAR,
                                                real=partial(state['real'], 0),
                                                found=done(({2: {'id': 'snow-clip', 'file': 's.mp4'}}, [])))
        self.assertLess(time.monotonic() - started, 5.0)  # Not the archive's 390 s.
        self.assertFalse(state['done'].is_set())
        self.assertEqual(len(painter.calls), 1)  # Painted while the archive is still searching.
        self.assertTrue(str(files[1]).endswith('.png'))
        self.assertEqual(files[2], {'id': 'snow-clip', 'file': 's.mp4'})
        self.assertIsNotNone(files.late)
        self.assertEqual(files.real, {})

        gate.set()  # The archive answers: line 2 has a real photo.
        swapped = AutopilotService._late_reals(files, self.work, 1)
        self.assertIsInstance(swapped, Pictures)
        self.assertTrue(str(swapped[1]).endswith('archive1-2.jpg'))
        self.assertEqual(set(swapped.real), {1})
        self.assertIsNone(swapped.late)
        self.assertEqual(swapped[2], {'id': 'snow-clip', 'file': 's.mp4'})  # Stock stays where no real one is.
        self.assertTrue(str(swapped[0]).endswith('.png'))
        self.assertIn('snow-clip', used)

    def test_a_real_picture_that_takes_a_stock_line_gives_the_clip_back(self):
        gate = threading.Event()
        gate.set()
        photo = match(self.root, 'Cedar tree')
        lines = chapter('One.', 'Two.', 'Three.')
        files = Pictures(['a.png', 'b.png', {'id': 'cedar-clip', 'file': 'c.mp4'}])
        used, lock = {'cedar-clip', 'other'}, threading.Lock()
        files.release = partial(AutopilotService._free_clips, used, lock)
        files.late = lambda: [None, None, photo]
        swapped = AutopilotService._late_reals(files, self.work, 3)
        self.assertTrue(str(swapped[2]).endswith('archive3-3.jpg'))
        self.assertEqual(used, {'other'})
        self.assertEqual(lines['title'], 'A chapter')

    def test_an_answer_already_in_is_used_while_painting(self):
        gate = threading.Event()
        gate.set()
        photo = match(self.root, 'Search party')
        service = self.search(lambda lines: [photo, None], gate)
        lines = chapter('One.', 'Two.')
        state = service._start_archive({'id': 'r', 'niche': 'mysteries'}, FEAR, [lines], wiki='Dyatlov Pass incident',
                                       matcher='checker', hosted=[set()])
        self.assertTrue(state['done'].wait(5))
        self.assertIsNotNone(state['real'](0, wait=False))
        painter = FakePainter()
        files = AutopilotService._paint_chapter(painter, lines, self.work, 1, plan=FEAR, real=partial(state['real'], 0),
                                                found=done(({}, [])))
        self.assertIsNone(files.late)
        self.assertEqual(set(files.real), {0})
        self.assertEqual(painter.calls[0]['prompts'].__len__(), 1)  # Only the other line is painted.

    def test_the_studio_edit_swaps_before_the_shots_are_cut(self):
        seen = []

        class Cut(Exception):
            pass

        def shots(plan, lines, owners, pictures, **options):
            seen.append(pictures)
            raise Cut()

        photo = match(self.root, 'The tent')
        files = Pictures(['a.png', 'b.png'])
        files.late = lambda: [photo, None]
        service = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, thumb_matcher_factory=lambda: None)
        self.addCleanup(service.close)
        run = {'id': 'r', 'notes': [], 'genre': 'fear'}
        with patch.object(autopilot, 'studio_shots', shots), self.assertRaises(Cut):
            service._studio_chapter(run, {}, 1, 2, chapter('One.', 'Two.'), {'card': 0.0, 'duration': 4.0}, [],
                                    done(files), {'lines': [], 'words': []}, [0, 0], self.work, {})
        self.assertTrue(str(seen[0][0]).endswith('archive1-1.jpg'))
        self.assertEqual(set(seen[0].real), {0})


# ----- the body check is for fear paintings only ----------------------------------------------------------------

class SafetyFearOnly(unittest.TestCase):
    def paint(self, plan: dict) -> dict:
        asked = {}

        def paint_sentences(painter, prompts, **options):
            asked.update(options)
            return []

        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.object(autopilot, 'fit_ready', lambda: False), \
                patch.object(imagegen, 'paint_sentences', paint_sentences):
            AutopilotService._paint_chapter(FakePainter(), chapter('A man asleep in bed.', 'The alarm rings.'), work,
                                            1, plan=plan, matcher=object(), found=done(({}, [])))
        return asked

    def test_an_explainer_painting_gets_no_body_check(self):
        asked = self.paint({'title': 'Why we sleep', 'genre': 'explainer'})
        self.assertNotIn('safety', asked)
        self.assertEqual(asked['genre'], 'explainer')
        self.assertNotIn('safety', self.paint({'title': 'Why we sleep'}))  # A plan saved before genres.

    def test_a_fear_painting_gets_it(self):
        self.assertIn('safety', self.paint(FEAR))


# ----- two real stills in a row (footage look) -------------------------------------------------------------------

class StillsInARow(unittest.TestCase):
    @staticmethod
    def scenes(*cuts):
        return [{'start': start, 'end': end, 'clip': {'id': f'c{number}'}, 'kind': 'shot', 'reuse': 0, 'at': 0.0}
                for number, (start, end) in enumerate(cuts)]

    @staticmethod
    def still(start, end, name, kind='photo'):
        return {'start': start, 'end': end, 'clip': {'id': name, 'real': {'kind': kind}}}

    def test_the_next_still_is_not_lost_when_the_first_reaches_a_cut(self):
        placed = longedit.place_stills(self.scenes((9, 13.5), (13.5, 14.6), (14.6, 20), (20, 24)),
                                       [self.still(10, 14, 'A'), self.still(14, 18, 'B')])
        shown = [(scene['start'], scene['end'], scene['clip']['id']) for scene in placed]
        self.assertIn((10, 14, 'A'), shown)
        self.assertIn((14, 18, 'B'), shown)
        self.assertEqual(shown[0], (9, 10, 'c0'))
        self.assertAlmostEqual(sum(scene['duration'] for scene in placed), 15.0, places=3)

    def test_a_page_held_longer_pushes_the_next_still_back(self):
        placed = longedit.place_stills(self.scenes((0, 6), (6, 20)),
                                       [self.still(2, 4, 'page', 'document'), self.still(4, 9, 'B')])
        shown = {scene['clip']['id']: (scene['start'], scene['end']) for scene in placed}
        self.assertEqual(shown['page'], (2, 5.5))  # A page is held 3.5 s.
        self.assertEqual(shown['B'], (5.5, 9))

    def test_a_still_left_with_too_little_time_is_dropped(self):
        placed = longedit.place_stills(self.scenes((0, 6), (6, 20)),
                                       [self.still(2, 4, 'page', 'document'), self.still(4, 6, 'B')])
        self.assertNotIn('B', [scene['clip']['id'] for scene in placed])

    def test_a_single_still_still_takes_the_short_rest_of_its_shot(self):
        placed = longedit.place_stills(self.scenes((0, 5), (5, 10)), [self.still(1, 4.5, 'A')])
        shown = {scene['clip']['id']: (scene['start'], scene['end']) for scene in placed}
        self.assertEqual(shown['A'], (1, 5))


# ----- credits ---------------------------------------------------------------------------------------------------

class Credits(unittest.TestCase):
    def test_every_archive_thumbnail_is_credited_by_its_file(self):
        rows = [{'file': 'thumb2.jpg', 'source': 'archive', 'key': 'a',
                 'licence': licence('Tent A', 'CC BY-SA 4.0', author='Ann Author')},
                {'file': 'thumb3.jpg', 'source': 'archive', 'key': 'b',
                 'licence': licence('Tent B', 'CC BY-SA 4.0', author='Bo Author')},
                {'file': 'thumb1.jpg', 'source': 'archive', 'key': 'c', 'licence': licence('Old map')}]
        said = autopilot.thumbnail_credit(rows)
        self.assertIn('Thumbnail (thumb2.jpg) adapted from "Tent A" by Ann Author', said)
        self.assertIn('Thumbnail (thumb3.jpg) adapted from "Tent B" by Bo Author', said)
        self.assertNotIn('Old map', said)  # Public domain: no notice needed.
        seo = autopilot.long_seo(PLAN, [0.0, 60.0], 'script', thumb=rows)
        self.assertIn('adapted from "Tent A"', seo['description'])
        self.assertIn('adapted from "Tent B"', seo['description'])
        self.assertLessEqual(len(seo['description']), autopilot.DESCRIPTION_LIMIT)
        # One row still works as before.
        self.assertTrue(autopilot.thumbnail_credit(rows[0]).startswith('Thumbnail (thumb2.jpg) adapted from'))
        self.assertTrue(autopilot.thumbnail_credit({'licence': rows[0]['licence']}).startswith('Thumbnail adapted from'))
        self.assertEqual(autopilot.thumbnail_credit(None), '')

    def test_attribution_always_fits_even_when_the_cut_falls_inside_a_word(self):
        pictures = [{'licence': licence(f'Search party photo {number} on the slope', 'CC BY-SA 4.0',
                                        author=f'Photographer {number}'), 'key': str(number)} for number in range(15)]
        body = 'word ' * 700  # No sentence end anywhere: every cut is at a word, with '...'.
        failed = []
        for overhead in range(330, 400):
            block, more, text = autopilot.archive_credits(pictures, None, body, lambda part: len(part) + overhead)
            if not block.startswith(archive.CREDIT_HEADER) or len(text) + overhead + 2 + len(block) > 5000:
                failed.append(overhead)
            self.assertTrue(more)
        self.assertEqual(failed, [])


# ----- rehearsals spend little stock -------------------------------------------------------------------------------

class RehearsalStock(unittest.TestCase):
    def test_a_rehearsal_searches_as_before_the_rule(self):
        asked = []

        def pick(library, matcher, chapter_, used, lock, **options):
            asked.append(options)
            return {}

        with patch.object(autopilot, 'fit_ready', lambda: True), patch.object(autopilot, 'fit_matcher', object), \
                patch.object(autopilot, 'pick_stock', pick):
            AutopilotService._find_stock('lib', chapter('One.', 'Two.'), set(), threading.Lock(), plan=FEAR,
                                         rehearsal=True)
            AutopilotService._find_stock('lib', chapter('One.', 'Two.'), set(), threading.Lock(), plan=FEAR)
        self.assertEqual((asked[0]['share'], asked[0]['per_segment']), (mixer.SHARE, 1))
        self.assertEqual((asked[1]['share'], asked[1]['per_segment']), (mixer.REAL_SHARE, None))

    def test_a_rehearsal_makes_no_guard_searches(self):
        calls = []

        def find(library, chapter_, used, lock, **options):
            calls.append(options)
            return {}, []

        lines = chapter(*[f'Line {number}.' for number in range(8)])
        stock = {1: {'id': 'clip', 'file': 'c.mp4'}}
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.object(autopilot, 'fit_ready', lambda: False), \
                patch.object(AutopilotService, '_find_stock', staticmethod(find)):
            AutopilotService._paint_chapter(FakePainter(), lines, work, 1, library='lib', plan=FEAR,
                                            found=done((dict(stock), [{'segment': 9}])), rehearsal=True)
            self.assertEqual(calls, [])
            AutopilotService._paint_chapter(FakePainter(), lines, work, 2, library='lib', plan=FEAR,
                                            found=done((dict(stock), [{'segment': 9}])))
        self.assertTrue(calls)  # A real run tries to break the long painted run.


# ----- shorts: never a near-miss clip; unchecked stock is not real ---------------------------------------------------

class ShortStock(unittest.TestCase):
    def test_unchecked_stock_is_not_counted_as_real(self):
        self.assertEqual(shortmaker.clip_kind({'file': 'a.mp4', 'kind': 'stock', 'fit': None}), 'unchecked')
        self.assertEqual(shortmaker.clip_kind({'file': 'a.mp4', 'kind': 'stock', 'fit': {'fits': True}}), 'stock')
        shares = shortmaker.visual_shares([{'duration': 2.0}, {'duration': 2.0}],
                                          [{'file': 'a.mp4', 'kind': 'stock', 'fit': None}, {'kind': 'archive'}])
        self.assertEqual(shares['real_share'], 0.5)
        self.assertEqual(shares['shares']['unchecked'], 0.5)

    def explainer(self, answers: dict) -> dict:
        folder = self.enterContext(tempfile.TemporaryDirectory())
        short = {'title': 'Stronger legs', 'keyword': 'calf raises', 'mood': 'chill',
                 'lines': [{'say': 'Your calf muscles carry you all day.', 'visual': 'calf muscles'}]}
        return shortmaker.find_visuals(short, 'fitness', library=shorts.Library(folder, answers), genre='explainer',
                                       matcher=shorts.Checker(), archive=False)

    def test_a_near_miss_of_the_lines_own_words_is_never_shown(self):
        found = self.explainer({'calf muscles': ['cow']})
        self.assertEqual(found['clips'], [None])

    def test_an_explainer_may_show_its_niches_background_as_a_filler(self):
        found = self.explainer({'calf muscles': ['cow'], 'fitness': ['gym']})
        self.assertEqual(found['clips'][0]['id'], 'gym')
        self.assertTrue(found['clips'][0]['filler'])
        self.assertEqual(found['report']['kinds'], ['filler'])


# ----- shorts through the autopilot ------------------------------------------------------------------------------------

class ShortsWired(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.edits, self.covers = [], []
        self.enterContext(patch('mixer.frames_from', shorts.frames_of))

    def run_short(self, photo_match, clips=tuple(f'p{number}' for number in range(12))):
        library = shorts.Library(self.root, {'piggy bank!': list(clips), 'piggy bank': list(clips)})
        finder = shorts.Finder([photo_match])
        made = []

        def factory(**options):
            made.append(options)
            return finder

        def cover(**options):
            self.covers.append(options)
            return None

        engine = ScriptEngine({'shorts': [short_item(1)]})
        service = AutopilotService(self.root, engine_factory=lambda: engine, youtube_factory=lambda: None,
                                   pexels_factory=lambda: library, voice_factory=lambda voice_id: FakeVoice(),
                                   editor=fake_editor(self.edits), sound_pack=lambda: PACK, cover_maker=cover,
                                   thumb_matcher_factory=lambda: shorts.Checker(good=set(clips)),
                                   archive_factory=factory)
        self.addCleanup(service.close)
        run = service.submit('personal finance', 1)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            run = service.snapshot(run['id'])
            if run['status'] in ('ready', 'error'):
                break
            time.sleep(0.05)
        self.assertEqual(run['status'], 'ready', run)
        return service, run, finder, made

    def test_a_short_gets_archive_pictures_checked_stock_credits_and_shares(self):
        photo = shorts.picture(self.root / 'piggy.jpg', (1200, 800))
        service, run, finder, made = self.run_short(
            shorts.match(photo, licence='CC BY-SA 4.0', author='Jane Doe', title='Old savings bank 1900'))
        self.assertEqual(len(finder.asked), 1)
        self.assertEqual(made[0]['time_limit'], shortmaker.ARCHIVE_SECONDS)
        clips = self.edits[0]['clips']
        self.assertEqual(clips[0]['kind'], 'archive')
        self.assertTrue(all(clip and clip['kind'] in ('archive', 'stock') for clip in clips), [clip and (clip.get('kind'), clip.get('id'), clip.get('fit')) for clip in clips])
        self.assertTrue(all(clip['fit'] for clip in clips if clip['kind'] == 'stock'))
        short = run['shorts'][0]
        self.assertEqual(short['real_pictures'], 1)
        self.assertGreater(short['visuals']['shares']['archive'], 0)
        self.assertEqual(short['visuals']['shares']['ai'], 0)
        self.assertIn('Jane Doe', short['seo']['description'])
        self.assertIn('CC BY-SA 4.0', short['seo']['description'])
        self.assertTrue(all(name.startswith('Author p') for name in short['credits']))  # Stock videos only.
        self.assertEqual(short['footage_sources'], ['Pexels'])
        self.assertEqual(short['archive']['requests'], 3)
        post = (service.root / run['id'] / 'post1.txt').read_text(encoding='utf-8')
        self.assertIn('Stock video from Pexels', post)
        self.assertIn('REAL PICTURES', post)
        self.assertIn('1 of', ' '.join(run['notes']))
        # The cover sees the archive picture framed for 9:16, as the short shows it.
        cover_clip = self.covers[0]['clips'][0]
        self.assertEqual(cover_clip['kind'], 'archive')
        self.assertNotEqual(cover_clip['file'], str(photo))
        self.assertFalse(Path(cover_clip['file']).exists())  # Its framing was tidied away.

    def test_a_person_of_the_story_is_never_the_cover(self):
        photo = shorts.picture(self.root / 'face.jpg', (800, 1000))
        self.run_short(shorts.match(photo, person=True, victim=True, title='A victim 1900'))
        self.assertEqual(self.edits[0]['clips'][0]['kind'], 'archive')
        self.assertIsNone(self.covers[0]['clips'][0])

    def test_post_text_names_the_libraries_and_keeps_the_old_line_without_them(self):
        run = {'niche': 'finance'}
        short = {'seo': {'title': 'T', 'description': 'D', 'tags': ['a'], 'pinned_comment': 'P'}, 'index': 1,
                 'check_facts': [], 'credits': ['Ann']}
        self.assertIn('Stock video from Pexels (free', autopilot.post_text(run, short))
        short['footage_sources'] = ['Pexels', 'Pixabay']
        self.assertIn('Stock video from Pexels and Pixabay (free', autopilot.post_text(run, short))


if __name__ == '__main__':
    unittest.main()
