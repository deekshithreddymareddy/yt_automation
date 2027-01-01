"""scripts/run_tests.py: which files it runs, and how it reads what a file printed."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import run_tests  # noqa: E402

PASSED = '....\n----------------------------------------------------------------------\nRan 4 tests in 0.512s\n\nOK\n'
SKIPPED = '..s.\n-------\nRan 4 tests in 1.250s\n\nOK (skipped=1)\n'
FAILED = '..F.\n=====\nFAIL: test_x (test_a.T.test_x)\n-----\nRan 4 tests in 0.100s\n\nFAILED (failures=1)\n'


class ReadTests(unittest.TestCase):
    def test_a_file_that_passed(self):
        self.assertEqual(run_tests.read(PASSED, 0), {'ok': True, 'tests': 4, 'seconds': 0.512, 'note': ''})
        self.assertEqual(run_tests.read(SKIPPED, 0), {'ok': True, 'tests': 4, 'seconds': 1.25, 'note': 'skipped=1'})

    def test_a_file_that_failed_says_how(self):
        self.assertEqual(run_tests.read(FAILED, 1), {'ok': False, 'tests': 4, 'seconds': 0.1, 'note': 'failures=1'})

    def test_no_test_at_all_is_not_a_pass(self):
        # A wrong file name makes unittest print "Ran 0 tests ... OK" (or "NO TESTS RAN"): that must never count as passed.
        self.assertFalse(run_tests.read('\n-----\nRan 0 tests in 0.000s\n\nOK\n', 0)['ok'])
        self.assertEqual(run_tests.read('\n-----\nRan 0 tests in 0.000s\n\nNO TESTS RAN\n', 5)['note'], 'failed')

    def test_a_file_that_cannot_be_imported_or_hangs(self):
        self.assertEqual(run_tests.read('Traceback (most recent call last):\n  ...\nImportError: no\n', 1)['note'], 'it could not be started')
        self.assertEqual(run_tests.read('..', None), {'ok': False, 'tests': 0, 'seconds': 0.0, 'note': 'stopped: it took too long'})

    def test_the_word_ok_inside_the_output_is_not_the_verdict(self):
        self.assertFalse(run_tests.read('OK\nprinted by a test\n' + FAILED, 1)['ok'])


class ChosenTests(unittest.TestCase):
    def setUp(self):
        self.tests = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ('test_seo.py', 'test_potential.py', 'test_story_voice.py', 'helper.py'):
            (self.tests / name).write_text('', encoding='utf-8')

    def test_every_test_file_and_no_helper(self):
        self.assertEqual(run_tests.chosen([], tests=self.tests), ['test_potential', 'test_seo', 'test_story_voice'])

    def test_words_pick_by_name(self):
        self.assertEqual(run_tests.chosen(['SEO', 'voice'], tests=self.tests), ['test_seo', 'test_story_voice'])

    def test_a_list_picks_its_files_and_a_wrong_name_is_said(self):
        listed = self.tests / 'ci.txt'
        listed.write_text('# the light ones\ntest_seo.py\n\ntest_potential\n', encoding='utf-8')
        self.assertEqual(run_tests.chosen([], listed, tests=self.tests), ['test_potential', 'test_seo'])
        listed.write_text('test_seo.py\ntest_gone.py\n', encoding='utf-8')
        with self.assertRaises(SystemExit) as stopped:
            run_tests.chosen([], listed, tests=self.tests)
        self.assertIn('test_gone', str(stopped.exception))

    def test_the_slow_and_the_unknown_start_first(self):
        self.assertEqual(run_tests.slowest_first(['a', 'b', 'c'], {'a': 2.0, 'c': 90.0}), ['b', 'c', 'a'])

    def test_one_real_file_runs_and_leaves_its_log(self):
        logs = self.tests / 'logs'
        logs.mkdir()
        row = run_tests.run_one('test_kinds_of_things_that_do_not_exist', logs, 60.0)
        self.assertFalse(row['ok'])                       # Nothing ran: not a pass.
        self.assertTrue((logs / 'test_kinds_of_things_that_do_not_exist.log').is_file())


if __name__ == '__main__':
    unittest.main()
