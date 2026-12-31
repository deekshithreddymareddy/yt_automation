"""The owner's 70% rule (2026-12-22): in every long video at least 70% of the picture time is real photos, real documents
or real footage, and AI pictures are only the fill.

1. The target: one number (archive.REAL_TARGET), read by the run's record, the post kit and the edit check (K15, K37).
2. The gate: a chapter planned under the target gets one more round of real material before it is rendered, never a
   loop; a video still under it is finished and marked so that nobody posts it by mistake.

Offline: fakes only. No Claude request, no network, no model, and no video is encoded.
"""
from __future__ import annotations

import logging
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

import archive  # noqa: E402
import autopilot  # noqa: E402
from autopilot import AutopilotService, Pictures  # noqa: E402
import longform  # noqa: E402
import test_autopilot_fear as harness  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402
import test_wire_real_visuals as wire  # noqa: E402
from youtuber import editcheck, editstyle  # noqa: E402


def setUpModule():  # Some failures below are made on purpose.
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


def screen(real: float, painted: float, host: float = 0.0) -> list[dict]:
    """One chapter's result that showed `real` seconds of archive pictures and `painted` seconds of paintings."""
    return [{'screen': {'archive': real, 'stock': 0.0, 'ai': painted, 'host': host, 'other': 0.0}}]


# ----- 1. the target ---------------------------------------------------------------------------------------------

class TargetTests(unittest.TestCase):
    def test_one_number_sets_the_real_and_the_painted_share(self):
        self.assertEqual(autopilot.REAL_TARGET, getattr(archive, 'REAL_TARGET', 0.70))
        self.assertEqual(autopilot.REAL_TARGET, 0.70)
        self.assertAlmostEqual(autopilot.AI_TARGET, 0.30)
        self.assertAlmostEqual(autopilot.AI_TARGET + autopilot.REAL_TARGET, 1.0)

    def test_a_video_at_75_percent_passes(self):
        visuals = autopilot.visuals_of(screen(75.0, 25.0, host=40.0))
        self.assertEqual((visuals['real_of_pictures'], visuals['real_target'], visuals['real_enough']), (0.75, 0.7, True))
        self.assertEqual((visuals['ai_of_pictures'], visuals['ai_target'], visuals['within_target']), (0.25, 0.3, True))

    def test_a_video_at_60_percent_does_not(self):
        visuals = autopilot.visuals_of(screen(60.0, 40.0, host=40.0))
        self.assertEqual((visuals['real_of_pictures'], visuals['real_enough'], visuals['within_target']), (0.6, False, False))

    def test_the_line_is_exactly_70_percent(self):
        self.assertTrue(autopilot.visuals_of(screen(70.0, 30.0))['real_enough'])
        self.assertFalse(autopilot.visuals_of(screen(69.0, 31.0))['real_enough'])  # No slack: 69% is not 70%.

    def test_stock_video_is_real_and_the_host_is_no_picture(self):
        visuals = autopilot.visuals_of([{'screen': {'archive': 10.0, 'stock': 60.0, 'ai': 30.0, 'host': 500.0}}])
        self.assertEqual((visuals['real_of_pictures'], visuals['real_enough']), (0.7, True))

    def test_a_video_without_pictures_has_nothing_painted(self):
        visuals = autopilot.visuals_of([{'screen': {'host': 30.0, 'other': 5.0}}])
        self.assertEqual((visuals['real_of_pictures'], visuals['real_enough']), (1.0, True))

    def test_the_record_keeps_what_it_had(self):
        visuals = autopilot.visuals_of(screen(75.0, 25.0))
        for key in ('seconds', 'share', 'ai_of_pictures', 'ai_target', 'within_target', 'archive_pictures', 'stock_clips',
                    'ai_pictures', 'longest_ai_run', 'host_breaks'):
            self.assertIn(key, visuals)

    def test_the_post_kit_says_real_in_the_owners_words(self):
        text = autopilot.pictures_text({'visuals': autopilot.visuals_of(screen(60.0, 40.0))})
        self.assertIn('Real pictures and real footage fill only 60% of the picture time (the rule is 70% or more)', text)
        self.assertNotIn('a third', text)
        self.assertEqual(autopilot.pictures_text({'visuals': autopilot.visuals_of(screen(75.0, 25.0))}), '')

    def test_the_share_is_never_rounded_up_to_the_rule(self):
        video = {'visuals': autopilot.visuals_of(screen(69.6, 30.4))}
        self.assertFalse(video['visuals']['real_enough'])
        self.assertTrue(autopilot.few_real(video, autopilot.FEW_REAL_NOTE).startswith('Only 69% real pictures (the rule is 70%)'))


class EditCheckTests(unittest.TestCase):
    """K15 warns and K37 fails above 30% AI pictures (they were 33% and 45%)."""

    def rows(self, share: float, soft: bool = True) -> dict:
        metric = 'ai_share_of_picture_time'
        measures = {'value': {metric: share}, 'basis': {metric: 'measured'}, 'where': {metric: []}, 'missing': {}}
        return {row['id']: row for row in editcheck.verdict(measures, editstyle.load('fear'), soft=soft)}

    def test_both_rules_read_the_owners_number(self):
        rules = {row['id']: row for row in editcheck.checks_of(editstyle.load('fear'))}
        self.assertEqual((rules['K15']['value'], rules['K15']['gate']), (0.3, 'warn'))
        self.assertEqual((rules['K37']['value'], rules['K37']['gate']), (0.3, 'hard'))
        self.assertAlmostEqual(editcheck.ai_share_max(), autopilot.AI_TARGET)

    def test_above_30_percent_fails_even_for_a_first_video(self):
        rows = self.rows(0.31)
        self.assertEqual((rows['K15']['status'], rows['K37']['status']), ('warn', 'fail'))
        self.assertIn('should be at most 30%', rows['K37']['text'])

    def test_30_percent_and_under_passes(self):
        for share in (0.30, 0.25, 0.0):
            rows = self.rows(share)
            self.assertEqual((rows['K15']['status'], rows['K37']['status']), ('pass', 'pass'), share)

    def test_what_passed_before_at_40_percent_now_fails(self):
        self.assertEqual(self.rows(0.40)['K37']['status'], 'fail')

    def test_the_number_follows_the_archive_module_and_has_a_fallback(self):
        with mock.patch.object(archive, 'REAL_TARGET', 0.8, create=True):
            self.assertAlmostEqual(editcheck.ai_share_max(), 0.2)
        with mock.patch.object(archive, 'REAL_TARGET', 'broken', create=True):
            self.assertEqual(editcheck.ai_share_max(), 0.30)
        with mock.patch.dict(sys.modules, {'archive': NS()}):  # An archive.py without the target.
            self.assertEqual(editcheck.ai_share_max(), 0.30)

    def test_the_other_real_picture_rules_are_as_they_were(self):
        rules = {row['id']: row for row in editcheck.checks_of(editstyle.load('fear'))}
        style = editstyle.load('fear')
        self.assertEqual(rules['K38']['value'], editstyle.get(style, 'long.broll.ai_run_shots_max'))
        self.assertEqual(rules['K39']['value'], editstyle.get(style, 'long.broll.ai_run_seconds_max'))
        self.assertEqual(editcheck.SOFT_AT_FIRST, ('K37', 'K38', 'K39', 'K40'))


# ----- 2a. one more round before a chapter is rendered -------------------------------------------------------------

EQUAL = ['One two three four.', 'Five six seven eight.', 'Nine ten eleven twelve.', 'Thirteen and so on.',
         'Seventeen and so on.']


def clip(name: str) -> dict:
    return {'id': name, 'file': f'{name}.mp4', 'skip': 0.5, 'duration': 60.0, 'author': 'Someone', 'source': 'pixabay',
            'about': 'sea'}


class Round:
    """Stand-ins for the three sources of the extra round, each recording what it was asked."""

    def __init__(self, spare=(), stock=None, reuse=()):
        self.spare, self.stock, self.reuse = list(spare), stock, list(reuse)
        self.asked: list[tuple] = []

    def take_spare(self, library, chapter, report, places, used, lock, **options):
        self.asked.append(('spare', list(places)))
        return {places[0]: self.spare.pop(0)} if self.spare and places else {}

    def find_stock(self, library, chapter, used, lock, **options):
        self.asked.append(('stock', sorted(options.get('only') or ()), options.get('share'), options.get('per_segment')))
        found = self.stock(options) if callable(self.stock) else {}
        return found, [{'segment': 0, 'queries': ['sea'], 'found': len(found), 'passed': len(found), 'used': len(found)}]

    def reuse_real(self, reals, places, wanted):
        self.asked.append(('reuse', list(places)))
        return self.reuse.pop(0) if self.reuse else None

    def patched(self):
        stack = mock.patch.multiple(AutopilotService, _take_spare=staticmethod(self.take_spare),
                                    _find_stock=staticmethod(self.find_stock), _reuse_real=staticmethod(self.reuse_real))
        return stack


class RoundCase(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def pictures(self, kinds: str, searched=(0,)) -> Pictures:
        """One picture per letter: r a real archive picture, s a stock clip, a a painting, h nothing (the host)."""
        files, reals = Pictures(), {}
        for place, kind in enumerate(kinds):
            if kind == 'r':
                record = autopilot.real_record(wire.match(self.work, f'real{place}', index=place))
                reals[place] = {**record, 'file': record['path']}
                files.append(record['path'])
            else:
                files.append({'s': clip(f'first{place}'), 'a': str(self.work / f'picture{place}.png'), 'h': None}[kind])
        files.real = reals
        files.stock_report = [{'segment': segment, 'queries': ['sea'], 'found': 1, 'passed': 0, 'used': 0}
                              for segment in searched]
        return files

    def round(self, files: Pictures, gate: dict, sources: Round, *, sentences=None, hosted=(), stop=None, chapter=None):
        chapter = chapter or wire.chapter(*(sentences or EQUAL[:len(files)]))
        with sources.patched():
            return AutopilotService._real_round(files, 3, library='lib', chapter=chapter, used=set(),
                                                lock=threading.Lock(), plan=wire.PLAN, stop=stop, hosted=frozenset(hosted),
                                                edit=None, gate=gate)


class ChapterRoundTests(RoundCase):
    def test_a_chapter_is_planned_a_little_over_the_rule(self):
        self.assertEqual(autopilot.GATE_AIM, 0.75)  # Planned by the words, measured by the seconds on screen.
        files, gate, sources = self.pictures('rrrrrrraaa'), {'seconds': 60.0, 'chapters': []}, Round(spare=[clip('more')])
        after = self.round(files, gate, sources, sentences=EQUAL * 2)
        self.assertEqual((gate['chapters'][0]['planned'], gate['chapters'][0]['after']), (0.7, 0.8))
        self.assertEqual(after[7]['id'], 'more')

    def test_a_chapter_at_75_percent_is_left_alone(self):
        files, gate, sources = self.pictures('rrra'), {'seconds': 60.0, 'chapters': []}, Round(spare=[clip('more')])
        after = self.round(files, gate, sources)
        self.assertEqual(list(after), list(files))
        self.assertEqual((sources.asked, gate), ([], {'seconds': 60.0, 'chapters': []}))
        self.assertIsNone(after.fill)

    def test_a_chapter_at_60_percent_gets_the_round_and_stops_at_the_target(self):
        files, gate = self.pictures('rrraa'), {'seconds': 60.0, 'chapters': []}
        sources = Round(spare=[clip('more1'), clip('more2')])
        after = self.round(files, gate, sources)
        self.assertEqual(after[3]['id'], 'more1')  # A stock clip took the painting's sentence...
        self.assertEqual(after[4], files[4])  # ...and at 80% nothing more is asked for.
        self.assertEqual(sources.asked, [('spare', [3, 4])])
        self.assertEqual(sources.spare, [clip('more2')])
        row = gate['chapters'][0]
        self.assertEqual((row['chapter'], row['planned'], row['after'], row['added']), (3, 0.6, 0.8, 1))
        self.assertLessEqual(gate['seconds'], 60.0)
        self.assertEqual(list(files)[3], str(self.work / 'picture3.png'))  # The input is unchanged.

    def test_the_share_goes_by_the_words_and_the_longest_painted_sentence_is_tried_first(self):
        sentences = ['Short one.', 'A much longer sentence that takes a good while to say aloud here.', 'Tiny.', 'Small one.']
        files, gate, sources = self.pictures('raar'), {'seconds': 60.0, 'chapters': []}, Round(spare=[clip('more')])
        after = self.round(files, gate, sources, sentences=sentences)
        self.assertEqual(sources.asked[0], ('spare', [1, 2]))
        self.assertEqual(after[1]['id'], 'more')
        self.assertLess(gate['chapters'][0]['planned'], 0.3)  # Two real pictures of four, yet little of the time.
        self.assertGreater(gate['chapters'][0]['after'], 0.9)

    def test_every_source_is_tried_once_when_nothing_is_found(self):
        chapter = {'title': 'A chapter', 'segments': [{'lines': EQUAL[:3], 'pictures': ['a', 'b', 'c'], 'visual': 'sea'},
                                                      {'lines': EQUAL[3:], 'pictures': ['d', 'e'], 'visual': 'cliff'}]}
        files, gate, sources = self.pictures('rraaa'), {'seconds': 60.0, 'chapters': []}, Round()
        after = self.round(files, gate, sources, chapter=chapter)
        # A spare clip, then the segment the first search never reached (as widely as the guard searches), then a
        # real photo from nearby: one try each, and that is all.
        self.assertEqual(sources.asked, [('spare', [2, 3, 4]), ('stock', [3, 4], 1.0, None), ('reuse', [2, 3, 4])])
        self.assertEqual(list(after), list(files))
        self.assertEqual((gate['chapters'][0]['planned'], gate['chapters'][0]['after'], gate['chapters'][0]['added']),
                         (0.4, 0.4, 0))
        self.assertTrue(after.stock_report[-1]['gate'])

    def test_a_segment_searched_already_is_not_searched_again(self):
        files, gate, sources = self.pictures('rraaa'), {'seconds': 60.0, 'chapters': []}, Round()
        self.round(files, gate, sources)
        self.assertEqual([row[0] for row in sources.asked], ['spare', 'reuse'])

    def test_a_search_of_new_segments_and_a_second_showing_count_too(self):
        chapter = {'title': 'A chapter', 'segments': [{'lines': EQUAL[:2], 'pictures': ['a', 'b'], 'visual': 'sea'},
                                                      {'lines': EQUAL[2:], 'pictures': ['c', 'd', 'e'], 'visual': 'cliff'}]}
        files, gate = self.pictures('raaaa'), {'seconds': 60.0, 'chapters': []}
        sources = Round(stock=lambda options: {2: clip('found2')}, reuse=[(1, 0), (3, 0)])
        after = self.round(files, gate, sources, chapter=chapter)
        self.assertEqual(after[2]['id'], 'found2')
        self.assertEqual((after[1], after[3]), (files[0], files[0]))  # The real photo, shown again.
        self.assertTrue(after.real[1]['again'])
        self.assertEqual(gate['chapters'][0]['after'], 0.8)
        self.assertNotIn(1, files.real)

    def test_it_never_loops(self):
        sentences = [f'Sentence number {n} of the chapter.' for n in range(40)]
        files, gate = self.pictures('r' + 'a' * 39), {'seconds': 60.0, 'chapters': []}
        sources = Round(spare=[clip(f'more{n}') for n in range(40)])
        after = self.round(files, gate, sources, sentences=sentences)
        self.assertEqual(len(sources.asked), autopilot.GATE_TRIES)
        self.assertEqual(sum(isinstance(item, dict) for item in after), autopilot.GATE_TRIES)
        self.assertLess(gate['chapters'][0]['after'], autopilot.REAL_TARGET)  # Still short: the video gets the flag.

    def test_no_time_left_or_a_stopped_run_tries_nothing(self):
        for gate, stop in (({'seconds': 0.0, 'chapters': []}, None), ({'seconds': 60.0, 'chapters': []}, threading.Event())):
            if stop is not None:
                stop.set()
            sources = Round(spare=[clip('more')])
            after = self.round(self.pictures('raaaa'), gate, sources, stop=stop)
            self.assertEqual((sources.asked, gate['chapters']), ([], []))
            self.assertIsNone(after.fill)

    def test_the_videos_seconds_are_shared_by_its_chapters(self):
        gate, sources = {'seconds': 0.05, 'chapters': []}, Round()
        slow = sources.take_spare

        def take(*args, **options):
            time.sleep(0.1)
            return slow(*args, **options)

        sources.take_spare = take
        self.round(self.pictures('raaaa'), gate, sources)
        self.assertEqual(gate['seconds'], 0.0)
        self.assertEqual([row[0] for row in sources.asked], ['spare'])  # The time was up: nothing after it.
        again = Round(spare=[clip('more')])
        self.round(self.pictures('raaaa'), gate, again)
        self.assertEqual(again.asked, [])

    def test_the_hosts_sentences_are_not_counted(self):
        files, gate, sources = self.pictures('arrra'), {'seconds': 60.0, 'chapters': []}, Round(spare=[clip('more')])
        self.round(files, gate, sources, hosted={0})  # He has the screen for the first sentence: 3 of 4 are real.
        self.assertEqual((sources.asked, gate['chapters']), ([], []))

    def test_a_chapter_without_pictures_needs_nothing(self):
        sources = Round(spare=[clip('more')])
        self.round(self.pictures('hhh'), {'seconds': 60.0, 'chapters': []}, sources)
        self.assertEqual(sources.asked, [])


class WiringTests(RoundCase):
    def test_the_painter_hands_the_round_to_the_editor(self):
        gate = {'seconds': 60.0, 'chapters': []}
        files = AutopilotService._paint_chapter(wire.FakePainter(), wire.chapter('a.', 'b.'), self.work, 1, gate=gate)
        self.assertTrue(callable(files.fill))
        self.assertIs(files.fill.keywords['gate'], gate)
        files.late = lambda: []  # The archive answer came in after the chapter was painted.
        swapped = AutopilotService._late_reals(files, self.work, 1)
        self.assertIsNot(swapped, files)
        self.assertTrue(callable(swapped.fill))  # Kept when the late answer is swapped in.

    def test_no_gate_and_a_rehearsal_get_no_round(self):
        plain = AutopilotService._paint_chapter(wire.FakePainter(), wire.chapter('a.', 'b.'), self.work, 1)
        rehearsed = AutopilotService._paint_chapter(wire.FakePainter(), wire.chapter('a.', 'b.'), self.work, 2,
                                                    rehearsal=True, gate={'seconds': 60.0, 'chapters': []})
        self.assertEqual((plain.fill, rehearsed.fill), (None, None))

    def test_the_editor_makes_the_round_once_and_a_failure_costs_nothing(self):
        files, seen = self.pictures('ra'), []

        def fill(pictures, number):
            seen.append(number)
            done = Pictures(pictures).carry(pictures)
            done.fill = None
            return done

        files.fill = fill
        after = AutopilotService._gate_chapter(files, 4)
        self.assertEqual((seen, after.fill), ([4], None))
        self.assertIs(AutopilotService._gate_chapter(after, 4), after)
        files.fill = lambda pictures, number: 1 / 0
        self.assertIs(AutopilotService._gate_chapter(files, 4), files)
        self.assertEqual(AutopilotService._gate_chapter(['plain list'], 1), ['plain list'])


# ----- 2a. the archive's own fill round, in its thread ------------------------------------------------------------

class TwoPassFinder(wire.FakeFinder):
    """A finder whose first pass was cut short (an archive was busy) and whose second one finds `more`."""

    def __init__(self, answer, more=None, *, seconds=1.5, errors=('commons search: busy',), error=None):
        super().__init__(answer)
        self.more, self.second_error, self.time_limit, self.limits = more, error, autopilot.ARCHIVE_SECONDS, []
        self.report.update(seconds=seconds, errors=list(errors), blocked_keys=['https://blocked'])

    def plan_video(self, plan, lines):
        self.limits.append(self.time_limit)
        if len(self.limits) == 1:
            return super().plan_video(plan, lines)
        self.report = {'requests': 2, 'seconds': 4.0, 'blocked': [], 'blocked_keys': ['https://other'],
                       'rejected': [], 'errors': []}
        if self.second_error:
            raise self.second_error
        return list(self.more or [])


class ArchiveRoundTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.chapters = [wire.chapter(*EQUAL)]
        self.lines = autopilot.picture_lines(self.chapters)[0]

    def search(self, finder, run=None, **options) -> dict:
        service = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, thumb_matcher_factory=lambda: None,
                                   archive_factory=lambda **made: finder)
        self.addCleanup(service.close)
        state = service._start_archive(run or {'id': 'r', 'niche': 'mysteries'}, wire.PLAN, self.chapters,
                                       matcher='checker', **options)
        state['real'](0)
        return state

    def test_a_plan_at_60_percent_that_was_cut_short_gets_a_second_pass_in_the_time_left(self):
        finder = TwoPassFinder(['a', 'b', 'c', None, None], ['a', 'x', 'c', 'd', None])
        state = self.search(finder, wiki='Flannan Isles')
        self.assertEqual(state['rows'], [['a', 'x', 'c', 'd', None]])  # The better pass, whole: never a mix of two.
        self.assertEqual(state['gate'], {'planned': 0.6, 'second_round': True, 'after': 0.8})
        self.assertEqual(finder.limits, [autopilot.ARCHIVE_SECONDS, autopilot.ARCHIVE_SECONDS - 1.5])
        self.assertEqual(finder.time_limit, autopilot.ARCHIVE_SECONDS)
        self.assertEqual(len(finder.asked), 1)  # (The stand-in counts its first pass only.)
        # What either pass blocked stays blocked, and the record counts both passes.
        self.assertEqual(state['report']['blocked_keys'], ['https://other', 'https://blocked'])
        self.assertEqual((state['report']['seconds'], state['report']['requests']), (5.5, 5))

    def test_a_second_pass_that_finds_less_changes_nothing(self):
        finder = TwoPassFinder(['a', 'b', 'c', None, None], ['a', None, None, None, None])
        state = self.search(finder)
        self.assertEqual(state['rows'], [['a', 'b', 'c', None, None]])
        self.assertEqual(state['gate'], {'planned': 0.6, 'second_round': True, 'after': 0.6})
        self.assertEqual(state['report']['errors'], ['commons search: busy'])  # The record of the pass that is used.
        self.assertEqual(state['report']['blocked_keys'], ['https://blocked', 'https://other'])

    def test_a_plan_at_80_percent_needs_no_second_pass(self):
        finder = TwoPassFinder(['a', 'b', 'c', 'd', None], ['x'] * 5)
        state = self.search(finder)
        self.assertEqual((len(finder.limits), state['rows']), (1, [['a', 'b', 'c', 'd', None]]))
        self.assertEqual(state['gate'], {'planned': 0.8, 'second_round': False})

    def test_a_clean_first_pass_is_not_asked_again(self):
        # Nothing failed and nothing was cut short: the same search would only give the same answer.
        finder = TwoPassFinder(['a', None, None, None, None], ['x'] * 5, errors=())
        state = self.search(finder)
        self.assertEqual((len(finder.limits), state['rows']), (1, [['a', None, None, None, None]]))
        self.assertEqual(state['gate'], {'planned': 0.2, 'second_round': False})
        plain = self.search(wire.FakeFinder(['a', None, None, None, None]))
        self.assertEqual(plain['gate'], {'planned': 0.2, 'second_round': False})

    def test_no_time_left_a_rehearsal_and_a_list_chosen_by_hand_get_no_second_pass(self):
        late = TwoPassFinder([None] * 5, ['x'] * 5, seconds=autopilot.ARCHIVE_SECONDS_PLAIN - 1.0)
        self.assertEqual((self.search(late)['gate']['second_round'], len(late.limits)), (False, 1))
        rehearsed = TwoPassFinder([None] * 5, ['x'] * 5)
        self.search(rehearsed, {'id': 'r', 'niche': 'mysteries', 'rehearsal': True})
        self.assertEqual(len(rehearsed.limits), 1)
        by_hand = TwoPassFinder([None] * 5, ['x'] * 5)
        state = {'halt': None}
        found = AutopilotService._fill_round(state, by_hand, {'real_matches': {'0': {}}}, self.lines, [None] * 5, 240.0, False)
        self.assertEqual((found, by_hand.limits), ([None] * 5, []))
        waited = TwoPassFinder([None] * 5, ['x'] * 5)  # The chapters stop waiting in a moment: no second pass.
        state = {'halt': None, 'until': time.monotonic() + autopilot.ARCHIVE_CHECKS + 5.0}
        AutopilotService._fill_round(state, waited, {}, self.lines, [None] * 5, 240.0, False)
        self.assertEqual((state['gate']['second_round'], waited.limits), (False, []))

    def patient(self, answers, rests, **state):
        """_patient_rounds with a finder that plans `answers` in turn and whose sites rest for `rests` seconds."""
        class Finder:
            time_limit, limits, woken = 600.0, [], 0
            report = {'seconds': 1.0, 'requests': 2, 'blocked': [], 'blocked_keys': ['https://first'], 'errors': ['wait']}

            def resting(self):
                return {'upload.wikimedia.org': rests[0]} if rests else {}

            def wake(self):
                self.woken += 1
                rests.pop(0)

            def plan_video(self, plan, lines):
                self.limits = [*self.limits, self.time_limit]
                self.report = {'seconds': 3.0, 'requests': 4, 'blocked': [], 'blocked_keys': ['https://later'], 'errors': []}
                return answers.pop(0)
        finder = Finder()
        state = {'halt': None, 'gate': {}, 'until': time.monotonic(), 'patience': time.monotonic() + 2400.0, **state}
        now, slept = [time.monotonic()], []

        def sleep(seconds):
            slept.append(seconds)
            now[0] += seconds
        clock = NS(monotonic=lambda: now[0], sleep=sleep, time=time.time)
        with mock.patch.object(autopilot, 'time', clock):
            found = AutopilotService._patient_rounds(state, finder, {}, self.lines, ['a', None, None, None, None], 600.0, False)
        return finder, state, found, sum(slept)

    def test_a_video_short_of_real_pictures_waits_as_long_as_the_site_asks_and_goes_on(self):
        finder, state, found, slept = self.patient([['a', 'b', None, None, None], ['a', 'b', 'c', 'd', None]], [600.0, 600.0, 600.0])
        self.assertEqual(found, ['a', 'b', 'c', 'd', None])
        self.assertEqual((finder.woken, [row['after'] for row in state['gate']['waits']]), (2, [0.4, 0.8]))  # Then it is enough.
        self.assertGreaterEqual(slept, 1200.0)
        self.assertEqual((finder.time_limit, finder.limits), (600.0, [600.0, 600.0]))
        self.assertGreater(state['until'], state['patience'])  # The chapters wait with it.
        self.assertEqual(set(finder.report['blocked_keys']), {'https://first', 'https://later'})
        self.assertEqual(finder.report['requests'], 10)

    def test_it_never_waits_for_nothing(self):
        for rests, more in ([], {}), ([80000.0], {}), ([600.0], {'patience': time.monotonic() + 300.0}):
            finder, _, found, slept = self.patient([], rests, **more)
            self.assertEqual((finder.woken, found, slept), (0, ['a', None, None, None, None], 0))
        halt = threading.Event()
        halt.set()
        self.assertEqual(self.patient([], [600.0], halt=halt)[3], 0)

    def test_a_worse_round_changes_nothing(self):
        _, state, found, _ = self.patient([[None] * 5], [600.0])
        self.assertEqual((found, state['gate']['waits'][0]['after']), (['a', None, None, None, None], 0.2))

    def test_a_failing_second_pass_keeps_what_was_planned(self):
        finder = TwoPassFinder(['a', None, None, None, None], error=RuntimeError('busy'))
        state = self.search(finder)
        self.assertEqual(state['rows'], [['a', None, None, None, None]])
        self.assertEqual(finder.time_limit, autopilot.ARCHIVE_SECONDS)
        self.assertEqual(state['report']['errors'], ['commons search: busy'])  # The first pass's own record.
        self.assertTrue(state['done'].is_set())

    def test_the_planned_share_is_the_archives_own_count(self):
        lines = [{'line': 'One two three.', 'picture': 'x'}, {'line': 'Four.', 'picture': 'y'}, {'line': '', 'picture': ''}]
        self.assertEqual(autopilot.planned_share(['m', None, None], lines), 0.75)  # By the words: 3 of 4.
        self.assertEqual(autopilot.planned_share([], []), 1.0)
        with mock.patch.object(archive, 'real_share', lambda matches, lines: 0.42, create=True):
            self.assertEqual(autopilot.planned_share(['m', None, None], lines), 0.42)
        with mock.patch.object(archive, 'real_share', lambda matches, lines: 1 / 0, create=True):
            self.assertEqual(autopilot.planned_share(['m', None, None], lines), 0.75)


# ----- 2b. a video still under the target is finished, and marked ---------------------------------------------------

def made(real_line, *, sources: Round | None = None, engine_class=None, after=None) -> dict:
    """One long fear video in the presenter look, every render faked. real_line(place) says which sentences of a
    chapter show a real archive picture; the others are painted. Returns the run, its post kit and the sources, and what
    after(service, run) gave while the service was still open."""
    sources = sources or Round()
    engine = (engine_class or harness.LabelEngine)([fear_fixtures.fear_item()], harness.fear_chapter)
    lengths = {}

    def render_studio(**options):
        lengths[str(options['output'])] = options['duration']
        return {'file': str(options['output']), 'encoder': 'fake', 'duration': options['duration'], 'scenes': 1}

    def paint(painter, chapter, work, number, *more, **options):
        count = sum(len(segment['lines']) for segment in chapter['segments'])
        files, reals = Pictures(), {}
        for place in range(count):
            if real_line(place):
                record = autopilot.real_record(wire.match(Path(work), f'real{number}-{place}', index=place))
                reals[place] = {**record, 'file': record['path']}
                files.append(record['path'])
            else:
                files.append(str(Path(work) / f'picture{number}-{place + 1}.png'))
        files.real, files.stock_report = reals, [{'segment': 0, 'queries': ['sea'], 'found': 0, 'passed': 0, 'used': 0}]
        if options.get('gate') is not None and not options.get('rehearsal'):  # As _paint_chapter does.
            files.fill = autopilot.partial(AutopilotService._real_round, library='lib', chapter=chapter, used=set(),
                                           lock=threading.Lock(), plan=options.get('plan'), stop=None,
                                           hosted=frozenset(options.get('hosted') or ()), edit=None, gate=options['gate'])
        return files

    bank = harness.FakeBank(harness.FEAR_IDEA)
    with tempfile.TemporaryDirectory() as folder, sources.patched(), \
            mock.patch.object(autopilot, 'host_ready', lambda: True), \
            mock.patch.object(autopilot, 'render_studio', render_studio), \
            mock.patch.object(autopilot, 'host_schedule', lambda *args, **options: []), \
            mock.patch.object(autopilot, 'still_clip', mock.Mock(side_effect=RuntimeError('no ffmpeg here'))), \
            mock.patch.object(autopilot, 'probe', lambda path: {'format': {'duration': str(lengths[str(path)])}}), \
            mock.patch.object(autopilot, 'assemble_checked', harness.fake_assemble), \
            mock.patch.object(autopilot, 'check_video', lambda path, duration: {'duration': 600.0, 'size_mb': 1.0}), \
            mock.patch.object(autopilot, 'effects_track', lambda path, duration, events: path), \
            mock.patch.object(autopilot, 'music_score', harness.fake_music_score), \
            mock.patch.object(AutopilotService, '_paint_chapter', staticmethod(paint)), \
            mock.patch.object(AutopilotService, '_edit_plan', lambda self, *args: None), \
            mock.patch.object(AutopilotService, '_enlarge_photos', staticmethod(lambda *args: None)), \
            mock.patch.object(longform, 'opening_model', return_value=''):
        service = AutopilotService(Path(folder), engine_factory=lambda: engine, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, long_pexels_factory=lambda: None,
                                   painter_factory=lambda: NS(close=lambda: None),
                                   voice_factory=lambda voice_id, speed=None: harness.FakeVoice(),
                                   sound_pack=lambda: harness.SOUNDS, topics=bank,
                                   thumbnailer=harness.fake_thumbnailer, thumb_matcher_factory=lambda: None)
        try:
            started = service.submit('ghost stories', kind='long', minutes=10, look='presenter')
            deadline = time.monotonic() + 120
            while service.snapshot(started['id'])['status'] not in autopilot.TERMINAL:
                if time.monotonic() > deadline:
                    raise AssertionError('The fake long run did not finish.')
                time.sleep(0.02)
            run = service.snapshot(started['id'])
            post = Path(folder, 'autopilot', run['id'], 'post1.txt')
            kit = post.read_text(encoding='utf-8') if post.is_file() else ''
            later = after(service, run) if after else None
        finally:
            service.close()
    return {'run': run, 'kit': kit, 'sources': sources, 'engine': engine, 'bank': bank, 'after': later, 'video': (run.get('shorts') or [{}])[0]}


class EnoughRealTests(unittest.TestCase):
    """Most sentences show a real picture: an ordinary ready video, and no extra round."""

    @classmethod
    def setUpClass(cls):
        cls.made = made(lambda place: place % 6 != 5, sources=Round(spare=[clip('never')]))
        cls.run_, cls.video = cls.made['run'], cls.made['video']

    def test_it_is_an_ordinary_ready_video(self):
        self.assertEqual((self.run_['status'], self.video['status']), ('ready', 'ready'), self.run_.get('error'))
        visuals = self.video['visuals']
        self.assertGreaterEqual(visuals['real_of_pictures'], 0.70)
        self.assertEqual((visuals['real_target'], visuals['real_enough'], visuals['within_target']), (0.7, True, True))
        self.assertTrue(self.run_['message'].endswith('video is ready to upload.'), self.run_['message'])
        self.assertNotIn('needs_review', self.video)
        self.assertFalse([note for note in self.run_['notes'] if 'real pictures (the rule' in note])
        self.assertNotIn('DO NOT UPLOAD', self.made['kit'])

    def test_no_chapter_over_the_target_asked_for_more(self):
        rounds = self.video['real_gate']['chapter_rounds']
        self.assertTrue(all(row['planned'] < autopilot.GATE_AIM for row in rounds))
        self.assertTrue(self.video['real_gate']['passed'])


class TooFewRealTests(unittest.TestCase):
    """About 60% real and nothing more to be found: the second round runs, then the video is marked."""

    @classmethod
    def setUpClass(cls):
        cls.made = made(lambda place: place % 5 < 3)
        cls.run_, cls.video = cls.made['run'], cls.made['video']
        cls.real = cls.video['visuals']['real_of_pictures']

    def test_the_video_is_finished_all_the_same(self):
        self.assertEqual((self.run_['status'], self.video['status']), ('ready', 'ready'), self.run_.get('error'))
        self.assertTrue(self.video['video_url'].endswith('long1.mp4'))
        self.assertIsNone(self.run_['error'])

    def test_every_chapter_under_the_target_got_one_more_round(self):
        rounds = self.video['real_gate']['chapter_rounds']
        self.assertTrue(rounds)
        self.assertEqual(len({row['chapter'] for row in rounds}), len(rounds))  # Once a chapter, never again.
        self.assertTrue(all(row['planned'] < autopilot.GATE_AIM and row['added'] == 0 for row in rounds))
        asked = self.made['sources'].asked
        self.assertEqual(sum(row[0] == 'spare' for row in asked), len(rounds))
        self.assertLessEqual(len(asked), autopilot.GATE_TRIES * len(rounds))
        self.assertFalse(self.video['real_gate']['passed'])

    def test_the_record_says_it_is_short_of_real_pictures(self):
        visuals = self.video['visuals']
        self.assertLess(self.real, 0.70)
        self.assertGreater(self.real, 0.40)
        self.assertEqual((visuals['real_enough'], visuals['within_target'], visuals['real_target']), (False, False, 0.7))
        self.assertAlmostEqual(visuals['real_of_pictures'] + visuals['ai_of_pictures'], 1.0, places=3)
        self.assertIs(self.video['needs_review'], True)

    def test_the_first_note_and_the_message_say_do_not_post(self):
        percent = int(100 * self.real + 1e-6)
        self.assertEqual(self.run_['notes'][0],
                         f'Only {percent}% real pictures (the rule is 70%): do not post before adding real pictures.')
        self.assertIn(f'only {percent}% of its picture time is real (the rule is 70%)', self.run_['message'])
        self.assertTrue(self.run_['message'].endswith('Do not upload it yet.'))
        self.assertNotIn('ready to upload', self.run_['message'])

    def test_the_post_kit_says_it_before_anything_else(self):
        kit = self.made['kit']
        self.assertTrue(kit.startswith('DO NOT UPLOAD YET: only '), kit[:120])
        self.assertNotIn('READY TO UPLOAD', kit)
        self.assertIn('- FIRST: Only ', kit)
        self.assertIn('Real pictures and real footage fill only', kit)


class RoundSavesTests(unittest.TestCase):
    """The same video, but the second round finds stock clips that fit: it passes after all."""

    @classmethod
    def setUpClass(cls):
        cls.made = made(lambda place: place % 5 < 3, sources=Round(spare=[clip(f'more{n}') for n in range(200)]))
        cls.run_, cls.video = cls.made['run'], cls.made['video']

    def test_the_round_lifts_the_video_over_the_target(self):
        self.assertEqual(self.run_['status'], 'ready', self.run_.get('error'))
        rounds = self.video['real_gate']['chapter_rounds']
        self.assertTrue(any(row['added'] for row in rounds))
        self.assertTrue(all(row['after'] >= row['planned'] for row in rounds))
        self.assertTrue(all(row['after'] >= autopilot.GATE_AIM for row in rounds))
        self.assertGreaterEqual(self.video['visuals']['real_of_pictures'], 0.70)
        self.assertGreater(self.video['visuals']['stock_clips'], 0)
        self.assertTrue(self.video['visuals']['real_enough'])
        self.assertNotIn('needs_review', self.video)
        self.assertTrue(self.run_['message'].endswith('video is ready to upload.'), self.run_['message'])


class RehearsalTests(unittest.TestCase):
    def test_a_rehearsal_gets_no_round_and_keeps_its_own_words(self):
        class Rehearsal(harness.LabelEngine):
            rehearsal = True

        result = made(lambda place: False, engine_class=Rehearsal)
        run, video = result['run'], result['video']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertFalse(video['visuals']['real_enough'])
        self.assertEqual((result['sources'].asked, video['real_gate']['chapter_rounds']), ([], []))
        self.assertNotIn('needs_review', video)
        self.assertIn('rehearsal', run['message'])
        self.assertTrue(result['kit'].startswith('REHEARSAL, DO NOT UPLOAD'))


class KitTests(unittest.TestCase):
    def video(self, **more) -> dict:
        return {'seo': {'title': 'The Lighthouse', 'description': 'd', 'tags': ['t'], 'pinned_comment': 'p'},
                'check_facts': [], 'visuals': autopilot.visuals_of(screen(58.0, 42.0)), **more}

    def test_the_fact_warning_stays_under_the_real_picture_warning(self):
        run = {'niche': 'personal finance', 'genre': 'explainer', 'facts_checked': False}
        kit = autopilot.long_post_text(run, self.video(needs_review=True))
        first, second = kit.splitlines()[:2]
        self.assertEqual(first, 'DO NOT UPLOAD YET: only 58% real pictures (the rule is 70%). Add real pictures first.')
        self.assertTrue(second.startswith('CHECK BEFORE UPLOAD: the facts were NOT checked'))

    def test_a_video_over_the_target_reads_as_before(self):
        kit = autopilot.long_post_text({'niche': 'personal finance', 'genre': 'explainer'}, self.video())
        self.assertTrue(kit.startswith('READY TO UPLOAD: The Lighthouse'))

    def test_a_marked_video_kept_at_a_crash_still_says_do_not_upload(self):
        import json
        run = {'id': 'a' * 32, 'kind': 'long', 'status': 'running', 'niche': 'ghost stories', 'genre': 'fear',
               'shorts': [{'kind': 'long', 'status': 'ready', 'needs_review': True, 'duration': 612.0,
                           'visuals': autopilot.visuals_of(screen(58.0, 42.0))}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, run['id'], 'run.json')
            path.parent.mkdir()
            path.write_text(json.dumps(run), encoding='utf-8')
            service = AutopilotService.__new__(AutopilotService)
            service._save = lambda run: None
            read = service._read(path)
        self.assertEqual(read['status'], 'ready')
        self.assertIn('only 58% of its picture time is real', read['message'])
        self.assertNotIn('ready to upload', read['message'])


if __name__ == '__main__':
    unittest.main()
