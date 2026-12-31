"""A second version of a finished long video (again.py): the same script and voice, new pictures, no Claude, no cost.

Offline: fakes only, as in test_real_gate.py. No Claude request, no network, no model, and no video is encoded.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

from fastapi.testclient import TestClient  # noqa: E402

import again  # noqa: E402
import autopilot  # noqa: E402
from autopilot import AutopilotError  # noqa: E402
from main import create_app  # noqa: E402
import test_real_gate as gate  # noqa: E402


def setUpModule():  # Some failures below are made on purpose.
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


def wait(service, run_id: str) -> dict:
    deadline = time.monotonic() + 120
    while service.snapshot(run_id)['status'] not in autopilot.TERMINAL:
        if time.monotonic() > deadline:
            raise AssertionError('The second version did not finish.')
        time.sleep(0.02)
    return service.snapshot(run_id)


class SecondVersionTests(unittest.TestCase):
    """The first version finds real photos for 3 lines of 5 (the sites refuse); the second for almost all of them."""

    @classmethod
    def setUpClass(cls):
        serving = {'now': False}

        def after(service, first):
            root = service.root
            seen = {'offered': first.get('can_try_photos'), 'script_left': (root / first['id'] / 'script1.json').exists(),
                    'first_bytes': (root / first['id'] / 'run.json').read_bytes()}
            serving['now'] = True
            with mock.patch.object(autopilot, 'narrate', side_effect=AssertionError('The voice was recorded again.')), \
                    mock.patch.object(type(service), '_engine', side_effect=AssertionError('Claude was called.')), \
                    mock.patch.object(type(service), '_remember', side_effect=AssertionError('It was remembered twice.')):
                started = service.photos_again(first['id'])
                try:
                    service.photos_again(first['id'])
                    seen['twice'] = None
                except AutopilotError as error:
                    seen['twice'] = error.status_code if hasattr(error, 'status_code') else getattr(error, 'status', True)
                seen['second'] = wait(service, started['id'])
            seen['first'] = service.snapshot(first['id'])
            seen['same_file'] = (root / first['id'] / 'run.json').read_bytes() == seen['first_bytes']
            seen['kept'] = {run: json.loads((root / run / 'again' / 'script.json').read_text(encoding='utf-8'))
                            for run in (first['id'], started['id'])}
            seen['voices'] = {run: [path.read_bytes() for path in sorted((root / run / 'again').glob('voice*.wav'))]
                              for run in (first['id'], started['id'])}
            return seen

        cls.made = gate.made(lambda place: place % 6 != 5 if serving['now'] else place % 5 < 3, after=after)
        cls.first, cls.seen = cls.made['run'], cls.made['after']
        cls.second = cls.seen['second']

    def test_a_video_short_of_real_photos_offers_it_and_says_so(self):
        self.assertIs(self.seen['offered'], True)
        self.assertIn(autopilot.AGAIN_HINT, self.first['notes'])
        self.assertFalse(self.seen['script_left'])

    def test_the_second_version_is_finished_without_claude_or_a_new_voice(self):
        self.assertEqual(self.second['status'], 'ready', self.second.get('error'))
        self.assertEqual(self.second['again_of'], self.first['id'])
        self.assertFalse((self.second.get('ai') or {}).get('estimated_cost_usd'))
        self.assertEqual(len(self.made['engine'].plan_requests()), 1)  # Only the first version's.
        self.assertIn(autopilot.AGAIN_NOTE, self.second['notes'])
        self.assertEqual(self.second['completed_steps'], self.second['total_steps'])

    def test_it_has_the_same_script_and_voice(self):
        one, two = self.first['shorts'][0], self.second['shorts'][0]
        self.assertEqual(one['title'], two['title'])
        self.assertEqual(one.get('script'), two.get('script'))
        kept, voices = self.seen['kept'], self.seen['voices']
        self.assertEqual(kept[self.first['id']]['parts']['chapters'], kept[self.second['id']]['parts']['chapters'])
        self.assertTrue(voices[self.first['id']])
        self.assertEqual(voices[self.first['id']], voices[self.second['id']])

    def test_it_has_more_real_photos_and_says_how_many(self):
        before, now = (run['shorts'][0]['visuals']['real_of_pictures'] for run in (self.first, self.second))
        self.assertLess(before, 0.70)
        self.assertGreaterEqual(now, 0.70)
        self.assertTrue(self.second['shorts'][0]['real_gate']['passed'])
        self.assertNotIn('needs_review', self.second['shorts'][0])
        self.assertIn(autopilot.AGAIN_RESULT.format(now=int(100 * now + 1e-6), before=int(100 * before + 1e-6)), self.second['notes'])
        self.assertFalse([note for note in self.second['notes'] if 'do not post' in note])
        self.assertIs(self.second['can_try_photos'], False)  # It has enough.

    def test_the_first_version_stays_as_it_is(self):
        self.assertTrue(self.seen['same_file'])
        self.assertEqual(self.seen['first']['shorts'], self.first['shorts'])

    def test_two_at_once_are_refused(self):
        self.assertTrue(self.seen['twice'])


class RefusedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def after(service, run):
            seen = {'offered': run['can_try_photos']}
            for name, act in (('unknown', lambda: service.photos_again('0' * 32)),
                              ('gone', lambda: (shutil.rmtree(service.root / run['id'] / 'again'), service.photos_again(run['id'])))):
                try:
                    act()
                    seen[name] = ''
                except AutopilotError as error:
                    seen[name] = str(error)
            seen['runs'] = len(service.runs)
            return seen
        cls.made = gate.made(lambda place: place % 6 != 5, after=after)

    def test_a_video_with_enough_real_photos_does_not_offer_it(self):
        self.assertIs(self.made['after']['offered'], False)
        self.assertNotIn(autopilot.AGAIN_HINT, self.made['run']['notes'])

    def test_a_missing_video_or_script_is_refused_and_nothing_is_queued(self):
        seen = self.made['after']
        self.assertIn('not found', seen['unknown'])
        self.assertIn('not kept', seen['gone'])
        self.assertEqual(seen['runs'], 1)


class PageTests(unittest.TestCase):
    def test_the_page_has_the_button_and_the_app_its_address(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder).resolve()
            service = autopilot.AutopilotService(root, engine_factory=lambda: None, youtube_factory=lambda: None, pexels_factory=lambda: None)
            client = stack.enter_context(TestClient(create_app(runner=lambda *args: {}, output_root=root, autopilot=service),
                                                    base_url='http://127.0.0.1'))
            page = client.get('/').text
            self.assertIn('Look for real photos again', page)
            self.assertIn('can_try_photos', page)
            answer = client.post('/api/autopilot/' + '0' * 32 + '/photos', json={})
            self.assertEqual(answer.status_code, 404, answer.text)
            self.assertIn('not found', answer.text)


class KeepTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.work = self.folder / 'work'
        self.work.mkdir()
        for number in (1, 2):
            (self.work / f'voice{number}.wav').write_bytes(b'sound' * number)
        self.text = again.script_text({'video': {'title': 'T'}, 'count': 2}, {'notes': ['n'], 'other': 1}, ('notes',))
        self.narrations = [{'file': 'old', 'duration': 1.5, 'lines': [], 'words': []}, {'file': 'old', 'duration': 2.5, 'lines': [], 'words': []}]

    def test_what_is_kept_comes_back(self):
        self.assertFalse(again.possible(self.folder))
        self.assertTrue(again.keep(self.folder, self.text, self.work, self.narrations, 'A voice'))
        self.assertTrue(again.possible(self.folder))
        kept = again.load(self.folder)
        self.assertEqual((kept['parts']['count'], kept['run'], kept['voice'], kept['chapters']), (2, {'notes': ['n']}, 'A voice', 2))
        target = self.folder / 'new.wav'
        told = again.narration(self.folder, 2, target)
        self.assertEqual((told['duration'], told['file'], target.read_bytes()), (2.5, str(target), b'soundsound'))

    def test_words_that_were_heard_stay_heard(self):
        import storyvoice
        import voice
        from youtuber import edit_run
        text = "It's twelve minutes past midnight, April 1943, and a sergeant they call Rip is on a bomber."
        shared = [{**word, 'line': 0} for word in voice.time_words(text, 0.0, 6.0)]
        true = [{**word, 'start': word['start'] - .2 * (n > 4), 'line': 1} for n, word in enumerate(voice.time_words(text, 6.0, 12.0))]
        told = {'voice_label': storyvoice.LABEL, 'words': shared + true, 'lines': [{'index': 0, 'start': 0.0, 'end': 6.0}, {'index': 1, 'start': 6.0, 'end': 12.0}]}
        marked = again.heard(told)['words']
        self.assertEqual({word['line'] for word in marked if word.get('exact')}, {1})   # The first line's were never heard: only shared out.
        self.assertEqual([{key: value for key, value in word.items() if key != 'exact'} for word in marked], told['words'])
        self.assertEqual(again.heard({**told, 'voice_label': 'Kokoro'})['words'], told['words'])
        self.assertEqual([('exact' in word, 'estimate' in word) for word in edit_run._in_video([marked[0], marked[-1]], 5.0)], [(False, True), (True, False)])

    def test_a_missing_recording_keeps_nothing_and_never_raises(self):
        (self.work / 'voice2.wav').unlink()
        self.assertFalse(again.keep(self.folder, self.text, self.work, self.narrations, ''))
        self.assertFalse(again.possible(self.folder))
        self.assertFalse((self.folder / 'again.part').exists())
        self.assertFalse(again.keep(self.folder, '', self.work, self.narrations, ''))

    def test_a_lost_file_is_noticed(self):
        again.keep(self.folder, self.text, self.work, self.narrations, '')
        (self.folder / 'again' / 'voice1.json').unlink()
        self.assertFalse(again.possible(self.folder))
        with self.assertRaises(again.CannotAgain):
            again.load(self.folder)

    def test_claude_cannot_be_asked(self):
        with self.assertRaises(again.CannotAgain):
            again.NoClaude().ask_json('anything', schema={})


class WhenToLookAgainTests(unittest.TestCase):
    def test_the_note_says_from_when_the_photo_sites_may_be_asked(self):
        import types
        at = time.mktime((2026, 12, 26, 8, 45, 0, 0, 0, -1))
        note = autopilot.AutopilotService._again_when({'finder': types.SimpleNamespace(resting_until=lambda: at)})
        self.assertEqual(note, ['Look for real photos again after 08:45 on 26 December: until then the photo sites asked to be left alone.'])
        for state in (None, {}, {'finder': None}, {'finder': object()}, {'finder': types.SimpleNamespace(resting_until=lambda: None)}):
            self.assertEqual(autopilot.AutopilotService._again_when(state), [])

    def test_the_finder_reads_it_from_what_the_sites_asked(self):
        import types
        import archive
        with tempfile.TemporaryDirectory() as name:
            memory = Path(name) / 'hosts.json'
            finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
            finder.http = types.SimpleNamespace(memory=memory, wall=lambda: 1000.0)
            self.assertIsNone(finder.resting_until())  # No file: nobody asked.
            memory.write_text(json.dumps({'a.org': {'until': 900.0, 'why': 'over'}, 'b.org': {'until': 4000.0, 'why': '429'},
                                          'c.org': {'until': 2500.0, 'why': '429'}}), encoding='utf-8')
            self.assertEqual(finder.resting_until(), 4000.0)
            memory.write_text(json.dumps({'a.org': {'until': 900.0}}), encoding='utf-8')
            self.assertIsNone(finder.resting_until())


if __name__ == '__main__':
    unittest.main()
