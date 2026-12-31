"""The fear presenter look after the review of the Mary Celeste rehearsal (before the Dyatlov Pass run): each still's
levels are set (no flat grey fog), the closing lines stay on their pictures, the video ends on its last picture
with room for the end screen, and a fear story is read slower.

No Claude request, no network, no GPU: pictures are made with numpy, nothing is rendered.
"""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np

import longform
import presenter
from presenter import stretch_levels, studio_shots


def lines(*starts):
    return [{'index': index, 'text': f'Sentence {index}.', 'start': start, 'end': start + 2.6}
            for index, start in enumerate(starts)]


def picture(low: int, high: int) -> np.ndarray:
    """A 160x90 BGR picture whose grey runs from low to high, left to right."""
    row = np.linspace(low, high, 160).astype(np.uint8)
    return np.repeat(np.repeat(row[None, :, None], 90, axis=0), 3, axis=2)


class LevelsTests(unittest.TestCase):
    def test_a_flat_grey_foggy_picture_gets_real_blacks_and_highlights(self):
        foggy = picture(40, 115)  # the rehearsal's typical still: p1 about 20-40, p99 about 110
        out = stretch_levels(foggy)
        self.assertLessEqual(int(np.percentile(out, 0.5)), presenter.LEVELS_BLACK + 2)
        self.assertGreater(int(np.percentile(out, 99.5)), 160)
        self.assertGreater(float(out.std()), float(foggy.std()) * 1.8)

    def test_the_gain_is_capped_so_a_dark_picture_is_lifted_not_blown_out(self):
        dark = picture(5, 45)
        out = stretch_levels(dark)
        self.assertLessEqual(int(out.max()), int(round((45 - 5) * presenter.LEVELS_GAIN + presenter.LEVELS_BLACK)) + 1)
        self.assertGreater(float(out.mean()), float(dark.mean()))

    def test_a_picture_with_highlights_or_one_flat_colour_is_left_alone(self):
        bright = picture(10, 230)
        self.assertIs(stretch_levels(bright), bright)
        flat = np.full((90, 160, 3), 18, np.uint8)  # a uniformly dark frame must not turn black
        self.assertIs(stretch_levels(flat), flat)

    def test_a_pale_hazy_picture_gets_blacks_and_highlights_but_is_not_made_brighter(self):
        # gate 2: the plain stretch turned a pale hazy brigantine (mean luma 100) into bright daylight (mean 153).
        pale = picture(60, 140)
        out = stretch_levels(pale)
        self.assertLessEqual(float(out.mean()), float(pale.mean()) + 1.5)
        self.assertLessEqual(int(np.percentile(out, 0.5)), presenter.LEVELS_BLACK + 2)
        self.assertGreater(int(np.percentile(out, 99.5)), 175)
        self.assertGreater(float(out.std()), float(pale.std()) * 1.5)

    def test_the_hue_is_kept(self):
        tinted = picture(40, 110).astype(np.int16)
        tinted[:, :, 0] += 20  # bluer
        out = stretch_levels(np.clip(tinted, 0, 255).astype(np.uint8)).astype(np.int16)
        self.assertTrue(np.all(out[:, 40:120, 0] >= out[:, 40:120, 2]))


class ClosingShotsTests(unittest.TestCase):
    timed = lines(0.0, 3.0, 6.0, 9.0, 12.0)
    owners = [0, 0, 1, 1, 1]
    files = ['a.png', 'b.png', 'c.png', 'd.png', 'e.png']

    def shots(self, genre, plan=None):
        return studio_shots(plan or {'card': 2.4, 'duration': 18.0}, self.timed, self.owners, self.files, first=False,
                            last=True, genre=genre)

    def test_a_fear_video_keeps_its_closing_lines_on_their_pictures(self):
        fear = self.shots('fear')
        self.assertEqual([shot.get('file') for shot in fear if shot['kind'] == 'picture'],
                         ['b.png', 'c.png', 'd.png'])  # sentence 0 opens on him, only the last is his again
        self.assertEqual(fear[-1]['kind'], 'presenter')
        explainer = self.shots('explainer')  # unchanged: the whole last segment is his
        self.assertEqual([shot.get('file') for shot in explainer if shot['kind'] == 'picture'], ['b.png'])

    def test_the_end_tail_holds_the_last_picture_full_screen(self):
        plan = {'card': 2.4, 'duration': 30.0, 'tail': 12.0}
        shots = self.shots('fear', plan)
        last = shots[-1]
        self.assertEqual((last['kind'], last['file'], last['corner'], last['tail']), ('picture', 'd.png', False, True))
        self.assertAlmostEqual(last['start'], 2.4 + 12.0 + 2.6 + 0.5, delta=0.05)  # after the last word
        self.assertEqual(last['end'], 30.0)
        self.assertIsNone(presenter.presence(shots, 29.0, len(shots) - 1))  # no corner window over it
        self.assertFalse(any(shot.get('tail') for shot in self.shots('explainer', plan)))


class PaceTests(unittest.TestCase):
    def test_a_fear_story_is_read_slower_and_written_shorter(self):
        self.assertLess(longform.voice_speed('fear'), longform.voice_speed('explainer'))
        self.assertEqual(longform.voice_speed('explainer'), longform.VOICE_SPEED)
        self.assertGreater(longform.FEAR_SENTENCE_PAUSE, longform.SENTENCE_PAUSE)
        self.assertGreater(longform.FEAR_SEGMENT_PAUSE, longform.SEGMENT_PAUSE)
        self.assertEqual(longform.words_per_minute('presenter', 'fear'), longform.FEAR_PRESENTER_WPM)
        self.assertTrue(140 <= longform.FEAR_PRESENTER_WPM <= 150)
        self.assertEqual(longform.words_per_minute('presenter'), longform.PRESENTER_WPM)  # explainer as before
        fear = sum(longform.chapter_words(10, 7, wpm=longform.words_per_minute('presenter', 'fear')))
        plain = sum(longform.chapter_words(10, 7, wpm=longform.PRESENTER_WPM))
        self.assertLess(fear, plain * 0.9)


class ColdOpenDefaultTests(unittest.TestCase):
    def test_the_cold_open_is_pictures_only_unless_the_owner_asks(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('FEAR_HOST_FROM_START', None)
            self.assertEqual(presenter.host_hidden_until('fear', True), presenter.COLD_OPEN)
        with patch.dict(os.environ, {'FEAR_HOST_FROM_START': '1'}):
            self.assertEqual(presenter.host_hidden_until('fear', True), 0.0)


if __name__ == '__main__':
    unittest.main()
