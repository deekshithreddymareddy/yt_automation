"""fit.py: whether a stock clip shows what a sentence needs. The rule is tested here with made-up scores; the model
itself (SigLIP 2) is not loaded."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fit  # noqa: E402

GOOD, POOR = fit.FLOOR + 1.0, fit.FLOOR - 1.0     # A frame's own score: over and under the floor.
FAR = GOOD - fit.MARGIN - 1.0                     # A near miss that is beaten clearly.
CLOSE = GOOD - fit.MARGIN + 0.5                   # A near miss that is not.


def matcher(rows) -> fit.Matcher:
    """A Matcher without its model: logits() answers the table given, one row a frame, the description first."""
    made = fit.Matcher.__new__(fit.Matcher)
    made.asked = []

    def logits(frames, texts):
        made.asked.append((len(frames), list(texts)))
        return np.asarray(rows, dtype=np.float64)

    made.logits = logits
    return made


class WordTests(unittest.TestCase):
    def test_a_description_is_made_plain_for_the_model(self):
        self.assertEqual(fit.clean('A Man, RUNNING!  Fast.'), 'a man running fast')
        self.assertEqual(fit.clean("the keeper's lamp"), 'the keeper s lamp')
        self.assertEqual(fit.clean('  José \n at  Ålesund  '), 'josé at ålesund')
        self.assertEqual(fit.clean(None), 'none')

    def test_a_near_miss_is_the_same_scene_with_another_action(self):
        misses = fit.near_misses('A man running on a beach.')
        self.assertEqual(misses, ['a man walking on a beach', 'a man standing still on a beach', 'a man sitting on a beach',
                                  'a man lying down on a beach', 'a man cycling on a beach', 'a man swimming on a beach'])

    def test_a_scene_without_an_action_has_no_near_miss(self):
        self.assertEqual(fit.near_misses('A lighthouse at night, waves below'), [])

    def test_every_form_of_the_action_is_swapped_and_nothing_comes_twice(self):
        misses = fit.near_misses('people sit and others are sitting')
        self.assertIn('people walking and others are walking', misses)
        self.assertEqual(len(misses), len(set(misses)))
        self.assertFalse(any('sit' in miss.split() or 'sitting' in miss.split() for miss in misses))

    def test_tags_that_name_another_action_refuse_the_clip(self):
        self.assertTrue(fit.tag_veto('a man running on a beach', 'man, walking, beach, sunset'))
        self.assertTrue(fit.tag_veto('A woman sitting at a desk', 'Woman Standing Office'))

    def test_tags_are_no_reason_to_refuse_otherwise(self):
        self.assertFalse(fit.tag_veto('a man running on a beach', 'man, running, beach'))            # the wanted action
        self.assertFalse(fit.tag_veto('a man running on a beach', 'jogging, walking, beach'))        # both: it may be either
        self.assertFalse(fit.tag_veto('a man running on a beach', 'man, beach, sunset'))             # no action named
        self.assertFalse(fit.tag_veto('a lighthouse at night', 'walking, people'))                   # nothing was wanted
        self.assertFalse(fit.tag_veto('a man running on a beach', ''))


class JudgeTests(unittest.TestCase):
    WANTED = 'a man running on a beach'

    def row(self, score, miss=FAR):
        return [score] + [miss] * len(fit.near_misses(self.WANTED))

    def test_a_clip_whose_frames_all_show_it_fits(self):
        made = matcher([self.row(GOOD)] * 3)
        verdict = made.judge(self.WANTED, ['thumbnail', 'frame', 'frame'])
        self.assertEqual(verdict, {'fits': True, 'score': GOOD, 'margin': GOOD - FAR, 'frames_passed': 1.0, 'vetoed': False})
        self.assertEqual(made.asked, [(3, [self.WANTED, *fit.near_misses(self.WANTED)])])

    def test_two_frames_of_three_are_enough(self):
        verdict = matcher([self.row(GOOD), self.row(GOOD), self.row(POOR)]).judge(self.WANTED, [1, 2, 3])
        self.assertTrue(verdict['fits'])
        self.assertEqual(verdict['frames_passed'], 0.67)

    def test_one_frame_of_three_is_not(self):
        verdict = matcher([self.row(GOOD), self.row(POOR), self.row(POOR)]).judge(self.WANTED, [1, 2, 3])
        self.assertFalse(verdict['fits'])
        self.assertEqual(verdict['frames_passed'], 0.33)

    def test_the_thumbnail_must_show_it_whatever_the_rest_shows(self):
        verdict = matcher([self.row(POOR), self.row(GOOD), self.row(GOOD)]).judge(self.WANTED, [1, 2, 3])
        self.assertFalse(verdict['fits'])
        self.assertEqual(verdict['frames_passed'], 0.67)

    def test_a_frame_that_could_as_well_be_another_action_does_not_count(self):
        verdict = matcher([self.row(GOOD, CLOSE)] * 3).judge(self.WANTED, [1, 2, 3])
        self.assertFalse(verdict['fits'])
        self.assertEqual(verdict['frames_passed'], 0.0)
        self.assertAlmostEqual(verdict['margin'], GOOD - CLOSE)

    def test_the_limits_themselves_pass(self):
        verdict = matcher([[fit.FLOOR] + [fit.FLOOR - fit.MARGIN] * 6] * 2).judge(self.WANTED, [1, 2])
        self.assertTrue(verdict['fits'])

    def test_a_scene_without_an_action_is_judged_by_its_score_alone(self):
        made = matcher([[GOOD], [GOOD]])
        verdict = made.judge('a lighthouse at night', [1, 2])
        self.assertTrue(verdict['fits'])
        self.assertIsNone(verdict['margin'])
        self.assertEqual(made.asked, [(2, ['a lighthouse at night'])])
        self.assertFalse(matcher([[POOR], [POOR]]).judge('a lighthouse at night', [1, 2])['fits'])

    def test_tags_that_name_another_action_refuse_a_clip_that_scores_well(self):
        verdict = matcher([self.row(GOOD)] * 3).judge(self.WANTED, [1, 2, 3], tags='man, walking, beach')
        self.assertFalse(verdict['fits'])
        self.assertTrue(verdict['vetoed'])
        self.assertEqual(verdict['frames_passed'], 1.0)

    def test_the_caller_may_give_its_own_near_misses(self):
        made = matcher([[GOOD, FAR]] * 2)
        verdict = made.judge(self.WANTED, [1, 2], misses=['a dog running on a beach', '', None])
        self.assertTrue(verdict['fits'])
        self.assertEqual(made.asked, [(2, [self.WANTED, 'a dog running on a beach'])])


class ReadyTests(unittest.TestCase):
    def test_the_checker_is_there_only_with_both_of_its_files(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.assertFalse(fit.fit_ready(folder))
            (folder / 'config.json').write_text('{}', encoding='utf-8')
            self.assertFalse(fit.fit_ready(folder))
            (folder / 'model.safetensors').write_bytes(b'')
            self.assertTrue(fit.fit_ready(folder))


if __name__ == '__main__':
    unittest.main()
