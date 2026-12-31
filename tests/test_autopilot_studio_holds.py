"""The presenter look holds the picture through every chill beat (CHILL-BEATS: zero cuts from P-2 to P+4), as the
footage look already did (longedit.hold_windows). Found in the Mary Celeste rehearsal: the studio cut to the next
sentence's picture 1.4 s after the payoff line, in the middle of the held silence.

No GPU, no Claude: studio_holds is plain data, and _studio_chapter runs with its renderer faked.
"""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import autopilot  # noqa: E402
from autopilot import studio_holds  # noqa: E402
import longedit  # noqa: E402


def shot(start, end, kind='picture', **more):
    return {'start': start, 'end': end, 'kind': kind, 'file': f'p{start}.png', **more}


def cuts(shots):
    return [row['start'] for row in shots[1:]]


class StudioHoldsTests(unittest.TestCase):
    def setUp(self):
        # Sentence pictures: the payoff line's picture is on screen 20-24.5, P = 24.0, the next sentence at 25.4.
        self.shots = [shot(0.0, 2.4, 'presenter'), shot(2.4, 20.0), shot(20.0, 25.4), shot(25.4, 30.0), shot(30.0, 36.0)]

    def test_no_cut_inside_the_window_and_the_next_shot_starts_at_its_end(self):
        held = studio_holds(self.shots, [(22.0, 28.0)])
        self.assertEqual(cuts(held), [2.4, 20.0, 28.0, 30.0])
        self.assertFalse(any(22.0 < at < 28.0 for at in cuts(held)))
        self.assertTrue(held[2]['chill'])
        self.assertEqual(held[2]['file'], 'p20.0.png')  # The payoff's own picture is the one held.

    def test_shots_stay_gapless_and_cover_the_chapter(self):
        held = studio_holds(self.shots, [(22.0, 28.0)])
        for one, two in zip(held, held[1:]):
            self.assertEqual(one['end'], two['start'])
        self.assertEqual((held[0]['start'], held[-1]['end']), (0.0, 36.0))

    def test_a_shot_entirely_inside_the_window_is_not_shown(self):
        shots = [shot(0.0, 20.0), shot(20.0, 23.0), shot(23.0, 26.0), shot(26.0, 40.0)]
        held = studio_holds(shots, [(21.0, 27.0)])
        self.assertEqual(cuts(held), [20.0, 27.0])
        self.assertNotIn('p23.0.png', [row['file'] for row in held])

    def test_a_short_leftover_is_held_through(self):
        shots = [shot(0.0, 20.0), shot(20.0, 25.0), shot(25.0, 28.5), shot(28.5, 40.0)]
        held = studio_holds(shots, [(22.0, 28.0)])  # 25.0-28.5 would keep only 0.5 s after the window.
        self.assertEqual(cuts(held), [20.0, 28.5])

    def test_a_stock_clip_plays_on_from_where_it_would_have_been(self):
        shots = [shot(0.0, 20.0), shot(20.0, 25.0), shot(25.0, 34.0, 'clip', skip=0.5)]
        held = studio_holds(shots, [(22.0, 28.0)])
        self.assertEqual(held[-1]['start'], 28.0)
        self.assertAlmostEqual(held[-1]['skip'], 3.5)

    def test_the_window_is_cut_at_the_chapter_end(self):
        shots = [shot(0.0, 20.0), shot(20.0, 23.0), shot(23.0, 24.5)]
        held = studio_holds(shots, [(22.0, 28.0)])  # The last beat of a video: P+4 is past its end.
        self.assertEqual(cuts(held), [20.0])
        self.assertEqual(held[-1]['end'], 24.5)

    def test_nothing_changes_without_windows_or_without_a_cut_inside(self):
        self.assertEqual(studio_holds(self.shots, ()), self.shots)
        # No cut inside: the cuts stay, only the held picture loses his corner window (the chill beat's own screen).
        held = studio_holds(self.shots, [(3.0, 9.0)])
        self.assertEqual([{key: value for key, value in row.items() if key != 'corner'} for row in held], self.shots)
        self.assertEqual([row.get('corner') for row in held if row['start'] <= 3.0 < row['end']], [False])
        self.assertEqual(studio_holds(self.shots, [(10.0, 10.2)]), self.shots)  # Too short to be a hold.

    def test_the_input_is_not_changed(self):
        before = [dict(row) for row in self.shots]
        studio_holds(self.shots, [(22.0, 28.0)])
        self.assertEqual(self.shots, before)

    def test_two_windows_in_one_chapter(self):
        shots = [shot(float(n * 4), float(n * 4 + 4)) for n in range(10)]
        held = studio_holds(shots, [(5.0, 11.0), (21.0, 27.0)])
        self.assertFalse(any(5.0 < at < 11.0 or 21.0 < at < 27.0 for at in cuts(held)))
        self.assertEqual(sum(bool(row.get('chill')) for row in held), 2)

    def after_hold(self, held):
        # The first shot after each held one: how long it stays on screen.
        return [two['end'] - two['start'] for one, two in zip(held, held[1:]) if one.get('chill')]

    def test_no_picture_flashes_right_after_a_hold(self):
        # A 1.0-1.5 s leftover used to stay as its own shot: a picture flashed for about 1 s after the hold.
        shots = [shot(0.0, 20.0), shot(20.0, 25.0), shot(25.0, 29.2), shot(29.2, 40.0)]
        held = studio_holds(shots, [(22.0, 28.0)])  # 25.0-29.2 would keep only 1.2 s after the window.
        self.assertEqual(cuts(held), [20.0, 29.2])
        self.assertTrue(all(length >= 1.5 for length in self.after_hold(held)))

    def test_a_short_sentence_picture_after_the_hold_joins_it(self):
        # The hold ends exactly on a cut, but the next sentence's own picture is only 1.1 s, then another 0.8 s.
        shots = [shot(0.0, 20.0), shot(20.0, 28.0), shot(28.0, 29.1), shot(29.1, 29.9), shot(29.9, 40.0)]
        held = studio_holds(shots, [(22.0, 28.0)])
        self.assertEqual(cuts(held), [20.0, 29.9])
        self.assertEqual(held[1]['file'], 'p20.0.png')
        for one, two in zip(held, held[1:]):
            self.assertEqual(one['end'], two['start'])
        self.assertEqual(held[-1]['end'], 40.0)

    def test_a_shot_of_exactly_the_minimum_stays(self):
        shots = [shot(0.0, 20.0), shot(20.0, 25.0), shot(25.0, 29.5), shot(29.5, 40.0)]
        self.assertEqual(cuts(studio_holds(shots, [(22.0, 28.0)])), [20.0, 28.0, 29.5])

    def test_a_short_last_shot_after_the_hold_joins_it(self):
        shots = [shot(0.0, 20.0), shot(20.0, 28.0), shot(28.0, 29.0)]
        held = studio_holds(shots, [(22.0, 28.0)])
        self.assertEqual(cuts(held), [20.0])
        self.assertEqual(held[-1]['end'], 29.0)

    def test_every_shot_after_a_hold_is_at_least_the_minimum(self):
        import random
        rng = random.Random(7)
        for _ in range(300):
            edges, at = [0.0], 0.0
            while at < 60.0:
                at = round(at + rng.uniform(0.6, 6.0), 2)
                edges.append(at)
            shots = [shot(a, b) for a, b in zip(edges, edges[1:])]
            p = rng.uniform(5.0, 55.0)
            windows = [(p - 2.0, p + 4.0)]
            held = studio_holds(shots, windows)
            for one, two in zip(held, held[1:]):
                self.assertAlmostEqual(one['end'], two['start'])
            self.assertEqual((held[0]['start'], held[-1]['end']), (0.0, edges[-1]))
            self.assertTrue(all(length >= 1.5 - 1e-6 for length in self.after_hold(held)), (edges, windows))
            # Cut times are rounded to the millisecond.
            self.assertFalse(any(windows[0][0] + 1e-3 < at < windows[0][1] - 1e-3 for at in cuts(held)))

    def test_the_last_chapter_drops_a_beat_in_the_fade_out_before_its_hold_is_made(self):
        # Mary Celeste rehearsal: the last beat at 166.2 s of 167.7 s; its held picture and dip sat in the fade-out.
        moments = [{'n': 2, 'P': 124.5}, {'n': 3, 'P': 166.2}]
        self.assertEqual(longedit.before_end(moments, 167.7), [{'n': 2, 'P': 124.5}])
        self.assertEqual(longedit.before_end(moments, 186.2), moments)  # Exactly 20 s before the end: kept.
        import inspect
        source = inspect.getsource(autopilot.AutopilotService._make_long)
        self.assertIn("found = before_end(found, elapsed + timeline['duration'])", source)
        self.assertLess(source.index('before_end(found'), source.index('picture_holds(found'))

    def test_the_window_matches_the_footage_looks(self):
        moments = [{'P': 124.0}]
        self.assertEqual(longedit.picture_holds(moments, 100.0, 40.0), [(22.0, 28.0)])


class StudioChapterTests(unittest.TestCase):
    """_studio_chapter applies the holds it is given, and nothing changes when it is given none."""

    def run_chapter(self, holds, genre='fear'):
        seen = {}

        def render_studio(**options):
            seen['shots'] = options['shots']
            seen['grade'] = options.get('grade')
            return {'file': str(options['output']), 'encoder': 'fake'}

        shots = [shot(0.0, 2.4, 'presenter'), shot(2.4, 20.0, line=0), shot(20.0, 25.4, line=1),
                 shot(25.4, 30.0, line=2)]
        paint = Future()
        paint.set_result([None, None, None])
        lines = [{'start': 0.0, 'end': 1.0}] * 3
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(autopilot, 'studio_shots', return_value=shots), \
                patch.object(autopilot, 'render_studio', render_studio), \
                patch.object(autopilot, 'host_schedule', return_value=[]), \
                patch.object(autopilot, 'chapter_ass', return_value=''), \
                patch.object(autopilot, 'overlay_times', return_value=[]), \
                patch.object(autopilot, 'probe', return_value={'format': {'duration': '30.0'}}):
            service = autopilot.AutopilotService(Path(folder), engine_factory=lambda: None, youtube_factory=lambda: None,
                                                 pexels_factory=lambda: None, long_pexels_factory=lambda: None,
                                                 thumb_matcher_factory=lambda: None)
            try:
                run = {'id': 'f' * 32, 'genre': genre, 'notes': [], 'subtitles': True, 'completed_steps': 0}
                chapter = {'title': 'The hold', 'segments': [{'lines': ['a', 'b', 'c']}]}
                service._studio_chapter(run, {'timings': {}}, 2, 3, chapter, {'card': 2.4, 'duration': 30.0}, [],
                                        paint, {'lines': lines, 'words': []}, [0, 0, 0], Path(folder), {},
                                        holds=holds)
            finally:
                service.close()
        self.seen = seen
        return seen['shots']

    def test_the_holds_reach_the_render(self):
        # The 17.6 s picture is cut up too: the host takes its middle third (presenter.cap_holds).
        shots = self.run_chapter([(22.0, 28.0)])
        self.assertEqual(cuts(shots), [2.4, 8.2667, 14.1333, 20.0, 28.0])
        self.assertEqual([row['kind'] for row in shots[1:4]], ['picture', 'presenter', 'picture'])

    def test_no_holds_leaves_the_shots_as_they_were(self):
        self.assertEqual(cuts(self.run_chapter(())), [2.4, 8.2667, 14.1333, 20.0, 25.4])

    def test_a_fear_studio_chapter_gets_the_painted_grade(self):
        self.run_chapter(())
        grade = self.seen['grade']
        self.assertEqual(grade, longedit.FEAR_GRADE_PAINTED)
        self.assertNotIn('brightness=-', grade)  # The night pictures are not darkened again.
        self.assertIn('vignette', grade)
        self.assertIn('colorbalance', grade)

    def test_an_explainer_studio_chapter_gets_no_grade(self):
        self.run_chapter((), genre='explainer')
        self.assertIsNone(self.seen['grade'])


if __name__ == '__main__':
    unittest.main()
