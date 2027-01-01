"""tools/recheck.py: a finished video judged again with today's rules keeps the new answer."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import recheck  # noqa: E402
from pipeline import pipeline_lock  # noqa: E402
from youtuber import editcheck  # noqa: E402

READY = 'Your 10:00 video is ready to upload.'


def found(fails: int, longest=66.27) -> dict:
    rows = [{'status': 'fail'}] * fails + [{'status': 'warn'}, {'status': 'pass'}]
    return {'rows': rows, 'before_posting': [f'thing {number}' for number in range(fails)], 'report': 'the report',
            'measures': {'value': {'first_30s_longest_s': longest}}}


class RecheckTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'autopilot' / ('a' * 32)
        self.folder.mkdir(parents=True)

    def write(self, **run) -> None:
        video = {'index': 1, 'kind': 'long', 'status': 'ready', 'title': 'One house for a minute', 'duration': 600.533,
                 'edit_counts': {'fail': 0, 'warn': 6}, **run.pop('video', {})}
        record = {'id': 'a' * 32, 'kind': 'long', 'status': 'ready', 'message': READY, 'shorts': [video],
                  'notes': ['A note of the day it was made.', 'Before posting: an old line'], **run}
        (self.folder / 'run.json').write_text(json.dumps(record), encoding='utf-8')

    def read(self) -> dict:
        return json.loads((self.folder / 'run.json').read_text(encoding='utf-8'))

    def test_a_video_that_fails_todays_rules_is_no_longer_ready(self):
        self.write()
        answer = recheck.recheck(self.folder, check=lambda *a, **k: found(2))
        self.assertEqual((answer['before'], answer['after'], answer['changed']),
                         ({'fail': 0, 'warn': 6}, {'fail': 2, 'warn': 1, 'longest': 66.3}, True))
        run = self.read()
        self.assertEqual(run['shorts'][0]['edit_counts'], {'fail': 2, 'warn': 1, 'longest': 66.3})
        self.assertEqual(run['message'], 'Your 10:00 video is made, but the check of the edit found 2 things to put right. '
                                         'Do not upload it yet (see the notes).')
        self.assertEqual(run['notes'], ['A note of the day it was made.', 'Before posting: thing 0', 'Before posting: thing 1'])
        self.assertEqual((self.folder / 'edit-check1.txt').read_text(encoding='utf-8'), 'the report')

    def test_a_video_that_passes_now_is_ready_again(self):
        self.write(message='Your 10:00 video is made, but the check of the edit found 1 thing to put right. Do not upload it yet (see the notes).',
                   video={'edit_counts': {'fail': 1, 'warn': 0}})
        recheck.recheck(self.folder, check=lambda *a, **k: found(0, longest=None))
        run = self.read()
        self.assertEqual((run['message'], run['shorts'][0]['edit_counts']), (READY, {'fail': 0, 'warn': 1}))
        self.assertEqual(run['notes'], ['A note of the day it was made.'])

    def test_what_another_check_said_stays(self):
        kept = 'Your 10:00 video is made, but only 52% of its picture time is real (the rule is 70%). Do not upload it yet.'
        self.write(message=kept)
        recheck.recheck(self.folder, check=lambda *a, **k: found(0))
        self.assertEqual(self.read()['message'], kept)

    def test_dry_writes_nothing_and_unfinished_runs_are_left(self):
        self.write()
        before = (self.folder / 'run.json').read_bytes()
        self.assertTrue(recheck.recheck(self.folder, check=lambda *a, **k: found(3), dry=True)['changed'])
        self.assertEqual((self.folder / 'run.json').read_bytes(), before)
        self.assertFalse((self.folder / 'edit-check1.txt').exists())
        for run in ({'status': 'error'}, {'kind': 'shorts'}, {'video': {'status': 'error'}}):
            self.write(**run)
            self.assertIsNone(recheck.recheck(self.folder, check=lambda *a, **k: self.fail('It was checked.')))

    def test_it_does_not_run_beside_the_website(self):
        root = self.folder.parent.parent
        self.write()
        before = (self.folder / 'run.json').read_bytes()
        with pipeline_lock(root / '.website.lock'):
            self.assertEqual(recheck.main(['--root', str(root)]), 2)
        self.assertEqual((self.folder / 'run.json').read_bytes(), before)

    def test_the_counts_are_the_ones_the_app_keeps(self):
        self.assertEqual(editcheck.counts(found(1)), {'fail': 1, 'warn': 1, 'longest': 66.3})
        self.assertEqual(editcheck.counts(None), {'fail': 0, 'warn': 0})
        self.assertEqual(editcheck.counts({'rows': [], 'measures': {}}), {'fail': 0, 'warn': 0})


if __name__ == '__main__':
    unittest.main()
