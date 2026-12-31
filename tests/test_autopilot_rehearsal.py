"""A rehearsal run (an engine with rehearsal=True: a stand-in for Claude, as the end-to-end render check uses) makes
its video but is marked in run.json and is never remembered: no channel-ledger record, the idea goes back to the
list, and a music bank gets its tracks back. A real run is remembered exactly as before.

No Claude request, no network, no GPU: the harness is test_autopilot_fear's, with every render faked.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import autopilot  # noqa: E402
import test_autopilot_fear as harness  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402


class RecordingBank(harness.FakeBank):
    """The fake idea list, also recording what the run remembered, finished and released."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.remembered, self.finished, self.released = [], [], []

    def remember(self, run, index=None, *, script=None):
        self.remembered.append((run['id'], index))
        return []

    def finish(self, niche, run_id, title):
        self.finished.append((niche, run_id, title))

    def release(self, niche, run_id):
        self.released.append((niche, run_id))


class RehearsalEngine(harness.LabelEngine):
    rehearsal = True


class NotQuiteRehearsal(harness.LabelEngine):
    rehearsal = 'yes'  # Only True itself marks a rehearsal: a stray truthy attribute never hides a real video.


def fear_made(engine_class):
    engine = engine_class([fear_fixtures.fear_item()], harness.fear_chapter)
    bank = RecordingBank(harness.FEAR_IDEA)
    return bank, harness.make_long(engine, bank, 'ghost stories')


class RehearsalRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.made = fear_made(RehearsalEngine)
        cls.record = cls.made['run']

    def test_the_video_is_still_made(self):
        self.assertEqual(self.record['status'], 'ready', self.record.get('error'))
        self.assertEqual(self.record['shorts'][0]['status'], 'ready')

    def test_run_json_says_it_is_a_rehearsal(self):
        self.assertIs(self.record['rehearsal'], True)
        self.assertIn(autopilot.REHEARSAL_NOTE, self.record['notes'])

    def test_the_post_kit_says_do_not_upload(self):
        self.assertTrue(self.made['kit'].startswith('REHEARSAL, DO NOT UPLOAD'))
        self.assertNotIn('READY TO UPLOAD', self.made['kit'])

    def test_the_status_message_says_do_not_upload(self):
        self.assertIn('rehearsal', self.record['message'])
        self.assertIn('Do not upload', self.record['message'])
        self.assertNotIn('ready to upload', self.record['message'])

    def test_nothing_is_remembered_and_the_idea_goes_back(self):
        self.assertEqual(self.bank.remembered, [])
        self.assertEqual(self.bank.finished, [])
        self.assertEqual(self.bank.released, [('ghost stories', self.record['id'])])


class RealRunTests(unittest.TestCase):
    def test_a_real_run_is_remembered_and_its_idea_finished_as_before(self):
        bank, made = fear_made(harness.LabelEngine)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertNotIn('rehearsal', run)
        self.assertNotIn(autopilot.REHEARSAL_NOTE, run['notes'])
        self.assertEqual(bank.remembered, [(run['id'], 1)])
        self.assertEqual(len(bank.finished), 1)
        # Its engine answers no fact check, so the kit says to check the facts before anything else.
        self.assertFalse(run['facts_checked'])
        self.assertTrue(made['kit'].startswith('CHECK BEFORE UPLOAD: the facts were NOT checked'), made['kit'][:200])
        self.assertTrue(run['message'].endswith('video is ready to upload.'), run['message'])

    def test_only_true_marks_a_rehearsal(self):
        bank, made = fear_made(NotQuiteRehearsal)
        self.assertNotIn('rehearsal', made['run'])
        self.assertEqual(len(bank.remembered), 1)


class FakeMusicBank:
    def __init__(self):
        self.calls = []

    def pick(self, plan, run_id, title='', kind='long'):
        return {}

    def commit(self, run_id, title=''):
        self.calls.append(('commit', run_id))

    def release(self, run_id):
        self.calls.append(('release', run_id))


class MusicBankTests(unittest.TestCase):
    def service(self, folder):
        return autopilot.AutopilotService(Path(folder), engine_factory=lambda: None, youtube_factory=lambda: None,
                                          pexels_factory=lambda: None, long_pexels_factory=lambda: None,
                                          sound_pack=lambda: harness.SOUNDS, topics=RecordingBank(None),
                                          thumb_matcher_factory=lambda: None, music_bank=FakeMusicBank())

    def test_a_rehearsal_short_gives_its_bed_back_and_a_real_one_keeps_it(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            service = self.service(folder)
            try:
                short = {'index': 1, 'music_source': 'bank', 'title': 'x'}
                service._bank_music({'id': 'r1', 'rehearsal': True}, short, True)
                service._bank_music({'id': 'r2'}, short, True)
                self.assertEqual(service.music_bank.calls, [('release', 'r1-1'), ('commit', 'r2-1')])
            finally:
                service.close()

    def test_remember_skips_a_rehearsal(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            service = self.service(folder)
            try:
                service._remember({'id': 'a', 'rehearsal': True}, 1)
                service._remember({'id': 'b'}, 1)
                self.assertEqual(service.topics.remembered, [('b', 1)])
            finally:
                service.close()


if __name__ == '__main__':
    unittest.main()
