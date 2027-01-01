"""A script Claude was paid for always becomes a video: whatever the edit modules (youtuber/) do, the long-video path of
autopilot.py goes on without them. Whole presenter-look runs with a fake Claude, voice, painter and renderer, and an edit
plan that breaks in the places its own guards cannot see: a planned chapter that cannot be rendered, sounds that cannot be
mixed, a playbook that raises, a check that fails after the video is finished. No Claude request, no network, no GPU."""
from __future__ import annotations

from collections import Counter
import logging
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import autopilot  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
import longform  # noqa: E402
import test_autopilot_fear as harness  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402
from youtuber import cards_map, gate, writer  # noqa: E402


def setUpModule():  # The failures below are made on purpose.
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


class Edit:
    """An edit plan whose every answer is well formed, and unusable: what it makes breaks the renderer or the mixer."""

    def __init__(self, service=None):
        self.rows, self.labels, self.words, self.said, self.uncounted = [], [], [], [], False
        self.checked = []

    def note(self, text):
        self.said.append(text)

    def notes(self):
        return self.said

    def hosted(self, place, today):
        return today

    def pauses(self, chapter, today):
        return today

    def tail(self, narration, today):
        return today

    def hear(self, number, narration, samples, rate):
        return narration

    def cues(self, cues, words, card):
        return cues

    def chapter(self, number, count, chapter, plan, narration, owners, cues, files, work, *, moments, offset, turn):
        if number == 3:
            return None
        self.rows.append({'start': offset, 'end': offset + 1.0, 'number': number})
        shots = [{'start': 0.0, 'end': plan['duration'], 'kind': 'presenter', 'file': '', 'line': 0,
                  **({'bad': True} if number == 2 else {})}]
        return {'shots': shots, 'schedule': [], 'cues': cues, 'burned': cues, 'labels': [], 'accents': [], 'tag': 6.0,
                'rows': [{'start': 0.0, 'end': plan['duration'], 'say': '', 'planned': number}]}

    def voice(self, path, moments):
        return None

    def beds(self, beds, moods, folder):
        return beds

    def effects(self, effects, folder):
        return effects

    def design(self, design, **options):
        return design

    def ambience(self, effects, *more):
        return effects

    def safe_dips(self, *more):
        return None

    def mix(self, speech):
        return {'duck': 'nonsense'}

    def supply(self):
        return {}

    def check(self, folder, *, about, run, events):
        self.checked.append((about['status'], (Path(folder) / 'post1.txt').is_file()))
        raise RuntimeError('the check broke')


class Painter:
    def close(self):
        pass


def make(edit, *, assemble=harness.fake_assemble, paid=None):
    """One whole fear video in the presenter look: (its run as saved, the engine, the shots of every render)."""
    renders, lengths = [], {}

    def render_studio(**options):
        renders.append([dict(shot) for shot in options['shots']])
        if any(shot.get('bad') for shot in options['shots']):
            raise RuntimeError('ffmpeg could not draw this')
        lengths[str(options['output'])] = options['duration']
        return {'file': str(options['output']), 'encoder': 'fake', 'duration': options['duration'], 'scenes': 1}

    def paint(painter, chapter, work, number, *more, **options):
        return autopilot.Pictures([None] * sum(len(segment['lines']) for segment in chapter['segments']))

    engine = harness.LabelEngine([fear_fixtures.fear_item()], harness.fear_chapter)
    with tempfile.TemporaryDirectory() as folder, \
            patch.object(autopilot, 'host_ready', lambda: True), \
            patch.object(autopilot, 'render_studio', render_studio), \
            patch.object(autopilot, 'host_schedule', lambda *args, **options: []), \
            patch.object(autopilot, 'probe', lambda path: {'format': {'duration': str(lengths[str(path)])}}), \
            patch.object(autopilot, 'assemble_checked', assemble), \
            patch.object(autopilot, 'check_video', lambda path, duration: {'duration': 600.0, 'size_mb': 1.0}), \
            patch.object(autopilot, 'effects_track', lambda path, duration, events: path), \
            patch.object(autopilot, 'music_score', harness.fake_music_score), \
            patch.object(AutopilotService, '_paint_chapter', staticmethod(paint)), \
            patch.object(AutopilotService, '_edit_plan', lambda self, *args: edit), \
            patch.object(longform, 'opening_model', return_value=''):
        service = AutopilotService(Path(folder), engine_factory=lambda: engine, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, long_pexels_factory=lambda: None,
                                   painter_factory=Painter, voice_factory=lambda voice_id, speed=None: harness.FakeVoice(),
                                   sound_pack=lambda: harness.SOUNDS, topics=harness.FakeBank(harness.FEAR_IDEA),
                                   thumbnailer=harness.fake_thumbnailer, thumb_matcher_factory=lambda: None)
        try:
            run = service.submit('ghost stories', kind='long', minutes=10, look='presenter')
            deadline = time.monotonic() + 120
            while service.snapshot(run['id'])['status'] not in autopilot.TERMINAL:
                if time.monotonic() > deadline:
                    raise AssertionError('The fake long run did not finish.')
                time.sleep(0.02)
            return service.snapshot(run['id']), engine, renders
        finally:
            service.close()


class BrokenEditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mixes = []

        def assemble(*, mix=None, **options):
            cls.mixes.append(mix)
            if mix:
                raise RuntimeError('ffmpeg failed while mixing')
            return harness.fake_assemble(**options)

        cls.edit = Edit()
        cls.run_, cls.engine, cls.renders = make(cls.edit, assemble=assemble)

    def test_the_video_is_made(self):
        self.assertEqual(self.run_['status'], 'ready', self.run_.get('error'))
        self.assertEqual(self.run_['shorts'][0]['status'], 'ready')
        self.assertTrue(self.run_['message'].endswith('video is ready to upload.'))

    def test_a_planned_chapter_that_cannot_be_rendered_is_cut_the_old_way_and_forgotten(self):
        chapters = len(self.run_['shorts'][0]['chapters'])
        self.assertEqual(len(self.renders), chapters + 1)  # Only chapter 2 was rendered twice.
        self.assertTrue(self.renders[1][0]['bad'])
        self.assertFalse([shot for shot in self.renders[2] if shot.get('bad')])
        self.assertNotIn(2, [row['number'] for row in self.edit.rows])
        self.assertIn(1, [row['number'] for row in self.edit.rows])
        self.assertTrue(self.edit.uncounted)
        self.assertIn('Chapter 2 was cut the old way', ' '.join(self.edit.said))

    def test_a_soundtrack_that_cannot_be_mixed_is_made_once_more_without_the_edit(self):
        self.assertEqual(self.mixes, [{'duck': 'nonsense'}, None])
        self.assertIn(autopilot.OLD_SOUND_NOTE, self.run_['notes'])

    def test_the_check_comes_when_the_video_is_saved_as_ready(self):
        self.assertEqual(self.edit.checked, [('ready', True)])

    def test_nothing_was_asked_of_claude_twice(self):
        asked = Counter(row['options'].get('label') for row in self.engine.asked)
        self.assertEqual(asked['Long video plan'], 1)
        # Chapter 1 is written as two candidates side by side (longform.opening_candidates), each with one retry: 2 to 4
        # requests, by which candidate is finished first. One limit of 3 for every label failed on a slower machine.
        opening = asked.pop('Long video chapter 1')
        self.assertIn(opening, (2, 3, 4), asked)
        self.assertLessEqual(max(asked.values()), 3, asked)  # Any other chapter: one retry, one repeat fix.


class WithoutAnEditTests(unittest.TestCase):
    def test_a_failure_of_the_plain_edit_is_still_a_failure(self):
        def assemble(**options):
            raise RuntimeError('ffmpeg failed while mixing')
        run, _, _ = make(None, assemble=assemble)
        self.assertEqual((run['status'], run['shorts'][0]['status']), ('error', 'error'))

    def test_a_broken_playbook_only_costs_the_playbook(self):
        broken = RuntimeError('no such file')
        with patch.object(writer, 'start', side_effect=broken), patch.object(writer, 'saved', side_effect=broken), \
                patch.object(autopilot.naturalness, 'chapter_check', side_effect=broken):
            run, engine, _ = make(None)
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertNotIn('youtuber', run)
        self.assertNotIn('<youtuber>', engine.plan_requests()[0]['system'])


class VoiceGateTests(unittest.TestCase):
    def gate(self, engine, jdg):
        service = SimpleNamespace(_update=lambda run, **more: None)
        weak = {'chapters': ['as written'], 'action': 'voice_fix', 'targets': []}
        with patch.object(gate, 'run', return_value=weak), patch.object(gate, 'voice_fix_request', return_value=('', '', {})):
            return AutopilotService._voice_gate(service, {}, engine, jdg, {}, ['x'], '')

    def test_a_judge_or_an_engine_that_raises_leaves_the_lines_as_written(self):
        def fail(*args, **options):
            raise RuntimeError('x')
        self.assertEqual(self.gate(SimpleNamespace(ask_json=fail), SimpleNamespace(allow=lambda item: True)), ['as written'])
        self.assertEqual(self.gate(SimpleNamespace(), SimpleNamespace(allow=fail)), ['as written'])


class PlacesTests(unittest.TestCase):
    CHAPTERS = [{'title': 'One', 'segments': [{'lines': ['They left Vizhay.']}]}]

    def find(self, finder, wiki='Dyatlov Pass incident', ready=True):
        run = {'id': 'a' * 32, 'notes': []}
        with tempfile.TemporaryDirectory() as folder, patch.object(cards_map, 'map_ready', return_value=ready):
            service = AutopilotService(Path(folder), engine_factory=lambda: None, youtube_factory=lambda: None,
                                       pexels_factory=lambda: None, long_pexels_factory=lambda: None,
                                       topics=harness.FakeBank(None), thumb_matcher_factory=lambda: None, places_finder=finder)
            try:
                with patch.object(service, '_save'):
                    return service._story_places(run, self.CHAPTERS, 'The case.', wiki), run['notes']
            finally:
                service.close()

    def test_the_places_and_the_note_are_passed_on(self):
        asked, spot = [], {'name': 'Vizhay', 'lat': 60.9, 'lon': 60.3}

        def finder(*args):
            asked.append(args)
            return [spot], 'One place was left out.'
        self.assertEqual(self.find(finder), ([spot], ['One place was left out.']))
        self.assertEqual(asked, [('The case.', 'Dyatlov Pass incident', self.CHAPTERS)])

    def test_no_article_no_map_data_or_any_failure_means_no_map(self):
        def never(*args):
            raise AssertionError('nothing is asked')
        self.assertEqual(self.find(never, wiki=''), ([], []))
        self.assertEqual(self.find(never, ready=False), ([], []))
        self.assertEqual(self.find(lambda *args: None), ([], []))
        with patch.object(threading, 'excepthook', lambda args: None):
            self.assertEqual(self.find(never), ([], []))

    def test_a_slow_answer_is_not_waited_for(self):
        done = threading.Event()
        self.addCleanup(done.set)
        with patch.object(autopilot, 'PLACES_SECONDS', 0.05):
            self.assertEqual(self.find(lambda *args: done.wait(30)), ([], []))

    def test_the_edit_plan_gets_them(self):
        from youtuber import edit_run
        spot, seen = {'name': 'Vizhay', 'lat': 60.9, 'lon': 60.3}, {}
        service = SimpleNamespace(_story_places=lambda *args: [spot], _note=lambda run, notes: None)
        with patch.object(edit_run, 'start', side_effect=lambda *args, **options: seen.update(options) or 'the edit'), \
                patch.object(autopilot, 'host_clips', return_value={}), \
                patch.object(autopilot, 'host_from_start', return_value=False):
            made = AutopilotService._edit_plan(service, {'id': 'a'}, {}, self.CHAPTERS, (), 'The case.', 'Dyatlov Pass incident')
        self.assertEqual((made, seen['places']), ('the edit', [spot]))


if __name__ == '__main__':
    unittest.main()
