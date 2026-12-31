"""A told story through the presenter look with the real edit rules (youtuber/edit_run.py): what the story engine hands over is
what the pictures, the cuts and the cards are made from. Fake Claude, voice, painter and renderer: no money, network or GPU."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image

import autopilot
from autopilot import AutopilotService
import test_autopilot_fear as harness
from test_story_fixture import FakeTeller, PLAN
from test_story_run import Bank
from youtuber import edit_run, lookover, story


class Painter:
    def close(self):
        pass


class PresenterStoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renders, cls.painted, cls.edits, cls.asses, cls.critics, lengths = [], [], [], [], [], {}
        real_ass, real_plan = autopilot.chapter_ass, AutopilotService._edit_plan

        def render_studio(**options):
            cls.renders.append([dict(shot) for shot in options['shots']])
            lengths[str(options['output'])] = options['duration']
            return {'file': str(options['output']), 'encoder': 'fake', 'duration': options['duration'], 'scenes': 1}

        def paint(painter, chapter, work, number, *more, **options):
            cls.painted.append(deepcopy(chapter))
            cls.critics.append(options.get('critic'))
            files = []
            for index in range(sum(len(segment['lines']) for segment in chapter['segments'])):
                files.append(Path(work) / f'picture{number}_{index}.png')
                Image.new('RGB', (64, 36), ((number * 40) % 256, (index * 20) % 256, 90)).save(files[-1])
            return autopilot.Pictures(files)

        def edit_plan(service, run, plan, *more):
            cls.edits.append((deepcopy(plan), real_plan(service, run, plan, *more)))
            return cls.edits[-1][1]

        def chapter_ass(*args, **options):
            cls.asses.append(real_ass(*args, **options))
            return cls.asses[-1]

        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(os.environ, {'STORY_MODE': '1', 'STORY_APPROVAL': '0', 'STORY_HOST': 'none'}), \
                patch.object(autopilot, 'host_ready', lambda: True), \
                patch.object(autopilot, 'render_studio', render_studio), \
                patch.object(autopilot, 'host_schedule', lambda *args, **options: []), \
                patch.object(autopilot, 'probe', lambda path: {'format': {'duration': str(lengths[str(path)])}}), \
                patch.object(autopilot, 'assemble_checked', harness.fake_assemble), \
                patch.object(autopilot, 'check_video', lambda path, duration: {'duration': 600.0, 'size_mb': 1.0}), \
                patch.object(autopilot, 'effects_track', lambda path, duration, events: path), \
                patch.object(autopilot, 'music_score', harness.fake_music_score), \
                patch.object(autopilot, 'chapter_ass', chapter_ass), \
                patch.object(AutopilotService, '_paint_chapter', staticmethod(paint)), \
                patch.object(AutopilotService, '_edit_plan', edit_plan):
            cls.engine = FakeTeller()
            service = AutopilotService(Path(folder), engine_factory=lambda: cls.engine, youtube_factory=lambda: None,
                                       pexels_factory=lambda: None, long_pexels_factory=lambda: None, painter_factory=Painter,
                                       voice_factory=lambda voice_id, speed=None: harness.FakeVoice(), sound_pack=lambda: harness.SOUNDS,
                                       topics=Bank(), thumbnailer=harness.fake_thumbnailer, thumb_matcher_factory=lambda: None)
            try:
                run = service.submit('ghost stories', kind='long', minutes=10, look='presenter')
                deadline = time.monotonic() + 120
                while service.snapshot(run['id'])['status'] not in autopilot.TERMINAL:
                    if time.monotonic() > deadline:
                        raise AssertionError('The fake story run did not finish.')
                    time.sleep(0.02)
                cls.run_ = service.snapshot(run['id'])
            finally:
                service.close()

    def test_the_video_is_made_by_the_story_edit(self):
        self.assertEqual(self.run_['status'], 'ready', self.run_.get('error'))
        plan, edit = self.edits[0]
        self.assertIsNotNone(edit)
        told = edit_run.story_of(plan)
        self.assertEqual([scene['id'] for scene in told['scenes']], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(told['last_detail'], PLAN['last_detail'])
        self.assertIsNotNone(edit.story_told)
        self.assertTrue(edit.marks)
        notes = ' '.join(self.run_['notes'])
        failed = set(re.findall(r'could not be used for ([^;]+);', notes))
        self.assertLessEqual(failed, {'the sound of the voice', 'the edit check'}, notes)  # Those two need the app's own ffmpeg.
        self.assertNotIn('cut the old way', notes)
        self.assertEqual(len(self.renders), 7)
        self.assertNotIn('a figure the story never gives', notes)  # "A hundred and sixty steps" is what "160 STEPS" says.

    def test_every_spoken_line_has_its_picture_words(self):
        self.assertEqual(len(self.painted), 7)
        for chapter in self.painted:
            for segment in chapter['segments']:
                self.assertEqual(len(segment['pictures']), len(segment['lines']))
                self.assertTrue(all(segment['pictures']))
        self.assertNotIn('[pause', json.dumps(self.painted))

    def test_claude_is_given_to_the_painter_to_look_at_what_it_painted(self):
        self.assertEqual(len(self.critics), 7)
        self.assertTrue(all(critic.func is lookover.look_at_painted and critic.args[1]['story'] for critic in self.critics))
        self.engine.answers['Painting check'] = {'wrong': [{'number': 1, 'why': 'a car', 'paint': 'a lamp'}]}
        rows = [{'number': 1, 'path': 'none.png', 'say': 'It was dark.', 'want': 'a stair'}]
        self.assertEqual(self.critics[0](rows), {1: {'why': 'a car', 'paint': 'a lamp'}})

    def test_no_card_and_no_chapter_title_is_shown(self):
        shown = '\n'.join(str(text) for text in self.asses).lower()
        self.assertTrue(shown)
        self.assertNotIn('pause', shown)
        for chapter in self.run_['shorts'][0]['chapters']:
            self.assertNotIn(f",{chapter['title'].lower()}\n", shown)
        self.assertFalse([shot for shots in self.renders for shot in shots if shot.get('card')])
        self.assertFalse([shot for shots in self.renders for shot in shots if shot.get('kind') == 'presenter'])

    def test_the_pictures_run_from_the_first_second_to_the_last(self):
        for shots in self.renders:
            self.assertEqual(shots[0]['start'], 0.0)
            for before, after in zip(shots, shots[1:]):
                self.assertAlmostEqual(before['end'], after['start'], places=2)


if __name__ == '__main__':
    unittest.main()
