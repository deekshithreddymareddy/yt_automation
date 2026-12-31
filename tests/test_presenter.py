"""The presenter look: the filmed host, a picture for every sentence, and the long video made from them."""
from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import autopilot
from autopilot import AutopilotError, AutopilotService
import imagegen
import longedit
import longform
from longform import clean_chapter, write_chapter
import presenter
from presenter import MOVE, gesture_beats, presence, studio_shots
from render import probe
import voice

from test_longform import (LongEngine, REAL_PACK, WELCOME, chapter_item, opening_chapter_item, opening_plan_item, plan_item,
                           said_words, tiny_targets)
from test_autopilot import FakeVoice
from test_host import FakeLibrary, FakeMatcher, use_host


class FakePainter:
    """Paints flat pictures at once, and records what it was asked for."""

    def __init__(self, fail: bool = False):
        self.asked, self.closed, self.fail = [], False, fail

    def paint(self, prompts, *, seeds=None, on_picture=None, stop=None, **_):
        from PIL import Image
        if self.fail:
            raise imagegen.ImageError('Making pictures needs an NVIDIA graphics card, and none was found.')
        pictures = []
        for index, prompt in enumerate(prompts):
            if stop is not None and stop.is_set():
                break
            self.asked.append(prompt)
            shade = 40 + 30 * (len(self.asked) % 6)
            picture = Image.new('RGB', (1344, 768), (shade, 90, 200 - shade))
            pictures.append(picture)
            if on_picture:
                on_picture(index, picture)
        return pictures

    def close(self):
        self.closed = True


class LightThumbnails:
    """Stands in for the thumbnail designer (tested in test_thumbs.py): a full-size thumb1.jpg at once, nothing painted."""

    def __init__(self):
        self.calls = []

    def __call__(self, *, folder, painter=None, **options):
        from PIL import Image
        self.calls.append({**options, 'painter': painter, 'open': painter is not None and not painter.closed})
        Image.new('RGB', (1920, 1080), (40, 40, 60)).save(Path(folder) / 'thumb1.jpg', quality=90)
        return [{'file': 'thumb1.jpg', 'style': 'face', 'text': 'STOP THE LEAK', 'layout': 'host', 'source': 'host',
                 'chapter': 1, 'clock': '0:00', 'payoff': 'Where the money goes.', 'score': 0.0, 'ai': True}]


class ScriptTests(unittest.TestCase):
    def test_pictures_are_cleaned_and_never_outnumber_the_sentences(self):
        item = chapter_item()
        item['segments'][0]['pictures'] = ['a tired man <b>sitting</b> on his bed at dawn; "alarm" {clock}', 'x', 7,
                                           'an old miser counting gold coins by candlelight', 'a third picture for two sentences']
        chapter = clean_chapter(item, 40, 'money')
        self.assertEqual(chapter['segments'][0]['pictures'],
                         ['a tired man b sitting b on his bed at dawn alarm clock', 'an old miser counting gold coins by candlelight'])
        self.assertEqual(chapter['segments'][1]['pictures'], [])  # None described: the editor falls back.

    def test_pictures_are_asked_for_only_in_the_presenter_look(self):
        seen = []

        class Engine:
            def ask_json(self, system, prompt, schema, **options):
                seen.append((prompt, schema, options['max_tokens']))
                return chapter_item()

        plan = longform.clean_plan(plan_item(7), 'personal finance', 10)
        write_chapter(Engine(), plan, 1, 40, 'money')
        write_chapter(Engine(), plan, 1, 40, 'money', True)
        self.assertNotIn('pictures:', seen[0][0])
        self.assertIs(seen[0][1], longform.CHAPTER_SCHEMA)
        self.assertIn('- pictures: one photograph for each sentence', seen[1][0])
        self.assertIn('pictures', seen[1][1]['properties']['segments']['items']['properties'])
        self.assertGreater(seen[1][2], seen[0][2])  # Room for the descriptions.


class StagingTests(unittest.TestCase):
    def words(self, *spans):
        return [{'word': word, 'start': start, 'end': end} for word, start, end in spans]

    def test_he_gestures_as_he_talks_and_rests_in_pauses(self):
        spoken = self.words(('Your', 0.5, 0.7), ('brain', 0.7, 1.0), ('lies.', 1.0, 1.5), ('Every', 1.8, 2.1), ('single', 2.1, 2.5),
                            ('morning,', 2.5, 3.0), ('it', 3.1, 3.2), ('talks', 3.2, 3.5), ('and', 3.5, 3.6), ('talks', 3.6, 3.9),
                            ('and', 3.9, 4.0), ('talks', 4.0, 4.4), ('on', 4.4, 4.6), ('and', 4.6, 4.8), ('on.', 4.8, 5.2),
                            ('Then', 7.5, 7.8), ('stop.', 7.8, 8.2))
        beats = gesture_beats(spoken, 9.0)
        self.assertEqual(beats[0], (0.0, 'rest'))
        self.assertEqual(beats[-1][1], 'rest')
        talking = [(at, pose) for at, pose in beats if pose != 'rest']
        self.assertAlmostEqual(talking[0][0], 0.42)  # His hands move just before the first word.
        self.assertTrue(all(pose in presenter.POSES for _, pose in beats))
        self.assertTrue(all(b[1] != a[1] for a, b in zip(beats, beats[1:])), beats)  # Never the same pose twice running.
        gaps = [b[0] - a[0] for a, b in zip(talking, talking[1:]) if b[0] < 6]
        self.assertTrue(all(1.4 <= gap <= 3.1 for gap in gaps), gaps)
        self.assertIn((5.45, 'rest'), beats)  # The two-second pause: hands down.
        self.assertEqual(gesture_beats([], 5.0), [(0.0, 'rest')])

    def lines(self, count, each=3.0):
        return [{'index': index, 'text': f'Sentence {index}.', 'start': index * each, 'end': index * each + each - 0.3}
                for index in range(count)]

    def test_he_has_the_hook_the_chapter_openings_and_the_goodbye(self):
        files = [f'p{index}.png' for index in range(6)]
        owners = [0, 0, 1, 1, 2, 2]
        hook = studio_shots({'card': 0.0, 'duration': 18.0}, self.lines(6), owners, files, first=True, last=False)
        self.assertEqual([shot['kind'] for shot in hook], ['presenter'] + ['picture'] * 4)
        self.assertEqual(hook[1]['file'], 'p2.png')
        self.assertEqual((hook[0]['start'], hook[0]['end'], hook[-1]['end']), (0.0, hook[1]['start'], 18.0))
        middle = studio_shots({'card': 2.4, 'duration': 20.4}, self.lines(6), owners, files, first=False, last=False)
        self.assertEqual([shot['kind'] for shot in middle], ['presenter'] + ['picture'] * 5)
        self.assertAlmostEqual(middle[1]['start'], 2.4 + 3.0 - 0.08, places=1)  # The title, then his opening sentence.
        goodbye = studio_shots({'card': 2.4, 'duration': 20.4}, self.lines(6), owners, files, first=False, last=True)
        self.assertEqual([shot['kind'] for shot in goodbye], ['presenter'] + ['picture'] * 3 + ['presenter'])
        for shots in (hook, middle, goodbye):
            self.assertTrue(all(a['end'] == b['start'] for a, b in zip(shots, shots[1:])))
            self.assertTrue(all(abs(shot['start'] * 30 - round(shot['start'] * 30)) < 0.01 for shot in shots))  # On frames.

    def test_in_a_planned_opening_he_has_only_the_sentences_named(self):
        files = [f'p{index}.png' for index in range(6)]
        owners = [0, 0, 1, 1, 2, 2]
        stage = {'card': 0.0, 'duration': 18.0}
        shots = studio_shots(stage, self.lines(6), owners, files, first=True, last=False, hosts={0, 4})
        self.assertEqual([shot['kind'] for shot in shots], ['presenter', 'picture', 'picture', 'picture', 'presenter', 'picture'])
        self.assertEqual([shot.get('file') for shot in shots], [None, 'p1.png', 'p2.png', 'p3.png', None, 'p5.png'])
        self.assertEqual((shots[0]['start'], shots[-1]['end']), (0.0, 18.0))
        self.assertAlmostEqual(shots[4]['start'], 12.0 - 0.08, places=1)  # He is back as the turn is said.
        self.assertTrue(all(a['end'] == b['start'] for a, b in zip(shots, shots[1:])))
        self.assertTrue(all(abs(shot['start'] * 30 - round(shot['start'] * 30)) < 0.01 for shot in shots))  # On frames.
        # The other rules stay: a stock clip takes its sentence, a missing picture and the goodbye are his.
        clip = {'id': 7, 'file': 'c.mp4'}
        shots = studio_shots(stage, self.lines(6), owners, ['a', clip, None, 'd', 'e', 'f'], first=True, last=True, hosts={0})
        self.assertEqual([shot['kind'] for shot in shots], ['presenter', 'clip', 'presenter', 'picture', 'presenter'])
        self.assertIs(shots[1]['stock'], clip)
        # Naming no sentence gives him none; not naming any at all is the old rule, the whole first segment.
        none = studio_shots(stage, self.lines(6), owners, files, first=True, last=False, hosts=set())
        self.assertEqual([shot['kind'] for shot in none], ['picture'] * 6)
        old = studio_shots(stage, self.lines(6), owners, files, first=True, last=False, hosts=None)
        self.assertEqual(old, studio_shots(stage, self.lines(6), owners, files, first=True, last=False))
        self.assertEqual([shot['kind'] for shot in old], ['presenter'] + ['picture'] * 4)

    def test_a_sentence_without_a_picture_is_his_and_a_tiny_one_keeps_the_picture_before(self):
        owners = [0, 0, 1, 1, 2, 2]
        shots = studio_shots({'card': 2.4, 'duration': 20.4}, self.lines(6), owners, ['a', 'b', None, 'd', 'e', 'f'],
                             first=False, last=False)
        self.assertEqual([shot['kind'] for shot in shots], ['presenter', 'picture', 'presenter', 'picture', 'picture', 'picture'])
        none = studio_shots({'card': 2.4, 'duration': 20.4}, self.lines(6), owners, [], first=False, last=False)
        self.assertEqual([(shot['kind'], shot['start'], shot['end']) for shot in none], [('presenter', 0.0, 20.4)])
        quick = self.lines(4)
        quick[2]['start'] = quick[1]['start'] + 0.4
        shots = studio_shots({'card': 0.0, 'duration': 12.0}, quick, [0, 1, 1, 1], ['a', 'b', 'c', 'd'], first=True, last=False)
        self.assertEqual([shot.get('file') for shot in shots], [None, 'b', 'd'])

    def test_he_glides_between_the_full_screen_and_his_corner(self):
        shots = [{'start': 0.0, 'end': 4.0, 'kind': 'presenter'}, {'start': 4.0, 'end': 8.0, 'kind': 'picture', 'corner': True},
                 {'start': 8.0, 'end': 12.0, 'kind': 'picture', 'corner': True}, {'start': 12.0, 'end': 14.0, 'kind': 'presenter'},
                 {'start': 14.0, 'end': 16.0, 'kind': 'picture', 'corner': False}]
        self.assertEqual(presence(shots, 2.0, 0), 1.0)
        self.assertAlmostEqual(presence(shots, 4.0 + MOVE / 2, 1), 0.5)
        self.assertEqual(presence(shots, 6.0, 1), 0.0)
        self.assertEqual(presence(shots, 8.1, 2), 0.0)  # Between two pictures he stays in his corner.
        self.assertAlmostEqual(presence(shots, 12.0 - MOVE / 4, 2), 0.75)
        self.assertIsNone(presence(shots, 15.0, 4))

    def test_long_titles_sit_on_two_lines_beside_him(self):
        self.assertEqual(longedit.wrap_title('The Energy Trap'), 'The Energy Trap')
        self.assertEqual(longedit.wrap_title('Why your emergency fund keeps running dry'), 'Why your emergency\nfund keeps running dry')
        plan = {'card': 2.4, 'duration': 12.0, 'segments': [{'index': 0, 'start': 2.4, 'end': 12.0}]}
        segments = [{'headline': 'Pay yourself first', 'bullets': []}]
        ass = longedit.chapter_ass(plan, segments, [], number=2, total=5, title='Why your emergency fund keeps {running} dry',
                                   footage={0}, subtitles=True, studio=True)
        card = next(line for line in ass.splitlines() if ',Card,' in line)
        self.assertIn(r'\an1\pos(110,872)', card)  # Bottom left: never across his mask.
        self.assertIn(r'Why your emergency fund\Nkeeps ｛running｝ dry', card)
        self.assertIn(longedit.STUDIO_RED, ass)
        self.assertNotIn(longedit.YELLOW, ass.split('[Events]')[1])
        plain = longedit.chapter_ass(plan, segments, [], number=2, total=5, title='Short', footage={0}, subtitles=True)
        self.assertIn(r'\pos(960,560)', plain)

    def test_the_voice_of_the_presenter_is_listed_and_deep(self):
        self.assertIn(autopilot.PRESENTER_VOICE, voice.VOICES)
        self.assertIn(autopilot.PRESENTER_VOICE, voice.BLENDS)
        tone = np.sin(2 * np.pi * 3000 * np.arange(24000) / 24000).astype(np.float32) * 0.1
        rumble = np.sin(2 * np.pi * 30 * np.arange(24000) / 24000).astype(np.float32) * 0.1
        self.assertGreater(np.abs(voice.clarify(tone)).max(), 0.15)  # Presence is lifted,
        self.assertLess(np.abs(voice.clarify(rumble)[2000:-2000]).max(), 0.03)  # rumble is removed,
        self.assertEqual(len(voice.clarify(tone)), len(tone))  # and the timing is untouched.


@unittest.skipUnless(presenter.presenter_ready(), 'the presenter pictures are not installed')
class DrawingTests(unittest.TestCase):
    def test_he_is_drawn_full_screen_in_his_corner_and_for_the_thumbnail(self):
        stage = presenter.Stage([(0.0, 'rest'), (1.0, 'open')])
        self.assertEqual(stage.pose(0.5), ('rest', 'rest', 1.0))
        before, now, mix = stage.pose(1.1)
        self.assertEqual((before, now), ('rest', 'open'))
        self.assertTrue(0 < mix < 1)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        stage.place(frame, 0.5, 1.0)
        self.assertGreater(frame.mean(), 5)
        still = np.full((1080, 1920, 3), 200, np.uint8)
        stage.place(still, 0.5, 0.0)
        x, y, width, height = presenter.CORNER
        self.assertTrue((still[:y - 40] == 200).all())  # Only his corner is touched.
        self.assertLess(still[y + 20:y + height - 20, x + 20:x + width - 20].mean(), 120)
        red = still[y - 2, x + width // 2]
        self.assertGreater(int(red[2]), int(red[0]) + 60)  # The red frame of his window.
        with tempfile.TemporaryDirectory() as folder:
            picture = presenter.thumbnail_picture(Path(folder) / 'p.png')
            self.assertEqual(probe(picture)['streams'][0]['width'], 1280)

    def test_a_still_is_filmed_by_a_moving_camera(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'p.png'
            noise = np.random.default_rng(3).integers(0, 255, (768, 1344, 3), dtype=np.uint8)
            Image.fromarray(noise).resize((1344, 768)).save(path)
            still = presenter.Still(str(path), 0, 4.0)
            first, later = still.frame(0.0), still.frame(3.9)
            self.assertEqual(first.shape, (1080, 1920, 3))
            self.assertGreater(np.abs(first.astype(int) - later.astype(int)).mean(), 5)
            short = presenter.Still(str(path), 0, 1.0)  # A short picture barely moves.
            self.assertLess(short.reach, still.reach)

    def test_his_size_never_jumps_between_two_full_screen_shots(self):
        shots = [{'start': 0.0, 'end': 4.0, 'kind': 'presenter', 'zoom': 1.12}, {'start': 4.0, 'end': 6.0, 'kind': 'picture'},
                 {'start': 6.0, 'end': 9.0, 'kind': 'presenter', 'zoom': 1.0}, {'start': 9.0, 'end': 12.0, 'kind': 'picture'}]
        self.assertEqual([presenter._his_zoom(shots, at, index) for at, index in ((3.9, 0), (4.1, 1), (5.9, 1), (6.1, 2), (9.1, 3))],
                         [1.12, 1.12, 1.0, 1.0, 1.0])
        for shot in shots:
            shot.pop('zoom', None)  # Without an edit plan nobody sets a size: as always.
        self.assertEqual({presenter._his_zoom(shots, at, index) for at, index in ((3.9, 0), (4.1, 1), (9.1, 3))}, {1.0})

    def test_a_planned_camera_that_fails_gives_todays_still(self):
        from PIL import Image
        import logging
        from youtuber import moves
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'p.png'
            Image.fromarray(np.random.default_rng(3).integers(0, 255, (9, 16, 3), dtype=np.uint8)).resize((1344, 768)).save(path)
            shot = {'start': 0.0, 'end': 0.2, 'kind': 'picture', 'file': str(path), 'move': 1, 'corner': False}
            move = {'kind': 'pull_out', 'speed': 3.0, 'seconds': 0.2, 'framing': 1.3, 'anchor': [0.3, 0.3], 'second': None, 'ease': 'none'}

            def film(name, row):
                presenter.render_studio(shots=[row], duration=0.2, output=Path(folder) / name, encoder='libx264')
                return (Path(folder) / name).read_bytes()
            today = film('today.mp4', shot)
            planned = {**shot, 'camera': move}
            self.assertNotEqual(film('planned.mp4', planned), today)
            for target, name in ((moves, 'camera_for'), (moves.Camera, 'frame')):  # It cannot start; it breaks while filming.
                with patch.object(target, name, side_effect=ValueError('broken')):
                    self.assertEqual(film(f'{name}.mp4', planned), today)


class PresenterServiceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(autopilot, 'chapter_words', tiny_targets))
        self.host = use_host(self)

    def service(self, engine, painter, library=None):
        self.thumbs = LightThumbnails()
        return AutopilotService(self.root, engine_factory=lambda: engine, youtube_factory=lambda: None,
                                pexels_factory=lambda: None, long_pexels_factory=lambda: library,
                                voice_factory=lambda voice_id, speed=None: FakeVoice(), sound_pack=lambda: REAL_PACK,
                                painter_factory=lambda: painter, thumbnailer=self.thumbs, thumb_matcher_factory=lambda: None)

    def wait(self, service, run_id, seconds=240):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            run = service.snapshot(run_id)
            if run['status'] in ('ready', 'error'):
                return run
            time.sleep(0.05)
        self.fail('The long video did not finish.')

    def test_the_look_is_checked_before_anything_starts(self):
        service = self.service(LongEngine(), None)
        self.addCleanup(service.close)
        self.assertFalse(service.options()['presenter'])
        self.assertEqual(service.options()['presenter_voice'], 'am_shadow')
        with self.assertRaisesRegex(AutopilotError, 'download_models.py --pictures'):
            service.submit('finance', kind='long', minutes=10, look='presenter')
        with self.assertRaisesRegex(AutopilotError, 'presenter look or stock footage'):
            service.submit('finance', kind='long', minutes=10, look='cartoon')
        painted = self.service(LongEngine(), FakePainter())
        self.addCleanup(painted.close)
        self.assertTrue(painted.options()['presenter'])
        with patch.object(presenter, 'HOST_CLIPS', self.root / 'nothing'):
            self.assertFalse(painted.options()['presenter'])
            with self.assertRaisesRegex(AutopilotError, 'hostgen.py'):
                painted.submit('finance', kind='long', minutes=10, look='presenter')
        self.assertEqual(service.runs, {})
        self.assertEqual(painted.runs, {})

    def test_a_presenter_video_needs_no_footage_key_and_shows_a_picture_per_sentence(self):
        chapter = chapter_item()
        chapter['segments'][0]['pictures'] = ['a glass jar of coins on a kitchen table in morning light',
                                              'hands putting a banknote into a small metal box']
        engine, painter = LongEngine(plan_item(5), chapter), FakePainter()
        service = self.service(engine, painter)
        self.addCleanup(service.close)
        self.assertTrue(service.options()['presenter'])
        run = service.submit('personal finance', voice='am_shadow', kind='long', minutes=10, look='presenter')
        run = self.wait(service, run['id'])
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(run['notes'], [note for note in run['notes'] if 'picture' not in note.lower()
                                        or note.startswith('Only 0% real pictures (the rule is 70%)')])  # Every picture here is painted.
        self.assertFalse(any(label.startswith('Footage') for label in engine.labels))  # No stock search, no paid check.
        video = run['shorts'][0]
        self.assertEqual((video['footage'], video['look'], video['stock_clips'], video['credits']), ('pictures', 'presenter', 0, []))
        # Per chapter: the described pictures and the segment's own subject for the part without descriptions.
        self.assertEqual(len(painter.asked), 5 * 3)
        self.assertTrue(painter.asked[0].startswith('a glass jar of coins on a kitchen table in morning light, cinematic'))
        self.assertTrue(painter.asked[2].startswith('piggy bank, cinematic'))
        self.assertTrue(painter.closed)  # The graphics card is given back.
        self.assertGreaterEqual(video['pictures'], 5 * 2)
        folder = service.root / run['id']
        metadata = probe(folder / 'long1.mp4')
        streams = {stream['codec_type']: stream for stream in metadata['streams']}
        self.assertEqual((streams['video']['width'], streams['video']['height'], streams['video']['codec_name']), (1920, 1080, 'h264'))
        self.assertAlmostEqual(float(metadata['format']['duration']), video['duration'], delta=0.05)
        self.assertEqual(probe(folder / 'thumb1.jpg')['streams'][0]['width'], 1920)
        # The designer is given the painter while it is still loaded, and the look; then the card is freed.
        self.assertEqual(len(self.thumbs.calls), 1)
        self.assertIs(self.thumbs.calls[0]['painter'], painter)
        self.assertTrue(self.thumbs.calls[0]['open'])
        self.assertTrue(self.thumbs.calls[0]['studio'])
        self.assertIsNone(self.thumbs.calls[0]['matcher'])
        self.assertEqual([row['file'] for row in video['thumbs']], ['thumb1.jpg'])
        post = (folder / 'post1.txt').read_text(encoding='utf-8')
        self.assertIn('The presenter and the pictures were made by AI', post)
        self.assertIn('thumb1.jpg', post)
        self.assertNotIn('FOOTAGE\n', post)
        self.assertFalse(list(folder.glob('.long-*')))

    def test_in_a_planned_opening_he_fills_the_screen_for_the_hook_and_the_turn_only(self):
        class Engine(LongEngine):
            # Chapter 1 greets the viewer both times it is asked for: the better answer is used and noted.
            def ask_json(self, system, prompt, schema, **options):
                answer = super().ask_json(system, prompt, schema, **options)
                return opening_chapter_item(WELCOME) if options['label'] == 'Long video chapter 1' else answer

        engine, painter = Engine(opening_plan_item(5)), FakePainter()
        asked, staged = [], []
        real = autopilot.studio_shots

        def targets(minutes, count, **options):
            asked.append(options)
            return [said_words(WELCOME)] + [40] * (count - 1)

        def shots(plan, lines, owners, pictures, **options):
            result = real(plan, lines, owners, pictures, **options)
            staged.append({'hosts': options.get('hosts'), 'owners': owners, 'lines': lines, 'shots': result})
            return result

        self.enterContext(patch.object(autopilot, 'chapter_words', targets))
        self.enterContext(patch.object(autopilot, 'studio_shots', shots))
        service = self.service(engine, painter)
        self.addCleanup(service.close)
        run = self.wait(service, service.submit('personal finance', voice='am_shadow', kind='long', minutes=10,
                                                look='presenter')['id'])
        self.assertEqual(run['status'], 'ready', run.get('error'))
        # His deep voice reads slower, so fewer words fill the time: 171 a minute over a whole video (napoleon fix 8).
        self.assertEqual(asked, [{'wpm': longform.PRESENTER_WPM, 'genre': 'explainer'}])
        self.assertLess(longform.PRESENTER_WPM, longform.WORDS_PER_MINUTE)
        # A failed opening is sent back once, never more, and the run goes on. The fake body chapter has no
        # picture descriptions and says one sentence four times: each body chapter is sent back once (napoleon
        # fix 5, and the script ledger names the repeats in the same retry), then the whole-script repeat check
        # rewrites the 2 chapters that repeat the most (owner rule 4). The rewrites are no better, so they are
        # not kept, and the run still finishes.
        self.assertEqual(sorted(engine.labels), ['Long video chapter 1', 'Long video chapter 1',
                                                 'Long video chapter 2', 'Long video chapter 2',
                                                 'Long video chapter 3', 'Long video chapter 3',
                                                 'Long video chapter 4', 'Long video chapter 4',
                                                 'Long video chapter 4 rewrite',
                                                 'Long video chapter 5', 'Long video chapter 5',
                                                 'Long video chapter 5 rewrite',
                                                 'Long video plan'])
        video = run['shorts'][0]
        self.assertEqual(len(video['opening_notes']), 2)
        self.assertTrue(video['opening_notes'][0].startswith('The first sentence starts with a greeting'))
        for note in video['opening_notes']:
            self.assertIn(f'Check the opening before posting: {note}', run['notes'])
        # Chapter 1: he has the hook (its first sentence is said in under 2.5 s, so the next one too) and the
        # first sentence of the turn. Every other sentence of the opening is a picture with him in the corner.
        first = staged[0]
        turn = first['owners'].index(3)
        self.assertEqual(first['hosts'], {0, 1, turn})
        # (The AI-run guard may give him more sentences, between pictures: no run of painted pictures over the limit.)
        starts = {round(first['lines'][line]['start'] - 0.08, 1) for line in (turn,)} | {0.0}
        his = [shot for shot in first['shots'] if shot['kind'] == 'presenter' and round(shot['start'], 1) in starts]
        self.assertEqual(len(his), 2)
        self.assertLessEqual(autopilot.painted_run(first['shots']), autopilot.mixer.MAX_AI_RUN)
        self.assertEqual(his[0]['start'], 0.0)
        self.assertLess(his[0]['end'], first['lines'][2]['end'])
        self.assertAlmostEqual(his[1]['start'], first['lines'][turn]['start'] - 0.08, delta=0.04)
        self.assertLess(his[1]['end'], first['lines'][turn + 1]['end'])
        self.assertAlmostEqual(video['opening_timing']['turn_start'], first['lines'][turn]['start'], delta=0.006)
        self.assertGreater(sum(shot['kind'] == 'picture' for shot in first['shots']), 4)
        self.assertEqual([stage['hosts'] for stage in staged[1:]], [None] * 4)  # The other chapters are as before.
        self.assertEqual(staged[1]['shots'][0]['kind'], 'presenter')

    def test_where_a_stock_clip_truly_fits_it_replaces_the_picture_and_is_credited(self):
        chapter = chapter_item(segments=2, sentences_per_segment=3)
        for number, segment in enumerate(chapter['segments']):
            segment['pictures'] = [f'a glass jar of coins number {number}', f'a hand dropping a coin into jar {number}',
                                   f'a piggy bank on shelf {number}']
        engine, painter = LongEngine(plan_item(5), chapter), FakePainter()
        clips = {'piggy bank': [{'id': number, 'shade': 100 + number, 'duration': 12.0, 'author': f'Filmer {number}',
                                  'about': 'coins jar', 'source': 'pixabay'} for number in range(1, 6)]}
        library = FakeLibrary(self.root, clips)
        matcher = FakeMatcher({100 + number: 5.0 for number in range(1, 6)})
        self.enterContext(patch.object(autopilot, 'fit_ready', lambda: True))
        self.enterContext(patch.object(autopilot, 'fit_matcher', lambda: matcher))
        service = self.service(engine, painter, library)
        self.addCleanup(service.close)
        run = self.wait(service, service.submit('personal finance', kind='long', minutes=10, look='presenter')['id'])
        self.assertEqual(run['status'], 'ready', run.get('error'))
        video = run['shorts'][0]
        # Owner rule 11 (2026-12-21): real footage first, so a clip for every sentence one truly fits
        # (mixer.REAL_SHARE), never for a sentence the host speaks full screen: all five clips of the library are
        # shown. Only what is shown is credited.
        self.assertEqual(video['stock_in_presenter'], 5)
        self.assertEqual(video['stock_clips'], 5)
        self.assertEqual(len(video['credits']), 5)
        self.assertTrue(all(name.startswith('Filmer ') for name in video['credits']))
        # The sentence a clip took is not painted, nor one the host takes to break a run of painted pictures.
        breaks = video['visuals']['host_breaks']
        self.assertEqual(len(painter.asked), 5 * 6 - 5 - breaks)
        self.assertLessEqual(video['visuals']['longest_ai_run'], autopilot.mixer.MAX_AI_RUN)
        post = (service.root / run['id'] / 'post1.txt').read_text(encoding='utf-8')
        self.assertIn('Stock video from Pixabay', post)
        self.assertIn('made by AI', post)

    def test_without_pictures_he_presents_the_video_himself(self):
        engine, painter = LongEngine(plan_item(5)), FakePainter(fail=True)
        service = self.service(engine, painter)
        self.addCleanup(service.close)
        run = self.wait(service, service.submit('personal finance', kind='long', minutes=10, look='presenter')['id'])
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertIn('Making pictures needs an NVIDIA graphics card, and none was found.', run['notes'])
        self.assertEqual(run['shorts'][0]['pictures'], 0)


if __name__ == '__main__':
    unittest.main()
