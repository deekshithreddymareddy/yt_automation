"""The picture side of a told story: depth on real photos (youtuber/parallax.py), their one look (scene_look.py), the shots that follow
the scenes (cutplan.story_shots), the camera that stops in a held silence, the map that goes along, the host who stays away and the
quiet ending. Offline, CPU, synthetic pictures; no video is encoded."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import longedit
import presenter
from youtuber import cards_map, cutplan, edit_run, editstyle, host_plan, moves, parallax, scene_look

STYLE = editstyle.load('unsolved_mystery')
PHOTO = {'kind': 'photo', 'title': 'A coast', 'key': 'coast', 'score': 0.6, 'licence': {}}
PERSON = {**PHOTO, 'kind': 'portrait', 'is_person': True}
PAGE = {**PHOTO, 'kind': 'document'}
SKYLINE, TOWER = 420, slice(760, 800)  # Of the coast below, in its own pixels.


def coast(wide: int = 1280, high: int = 720, tower: bool = True) -> np.ndarray:
    """An even sky over rough ground, with a tower standing on it."""
    rng = np.random.default_rng(3)
    down = np.linspace(0, 1, high, dtype=np.float32)[:, None]
    picture = np.repeat(np.stack([205 - 25 * down, 185 - 15 * down, 165 - 5 * down], axis=2), wide, axis=1)
    rough = cv2.resize(rng.integers(15, 105, (high // 6, wide // 6, 3), dtype=np.uint8), (wide, high), interpolation=cv2.INTER_NEAREST)
    line = round(high * SKYLINE / 720)
    picture[line:] = rough[line:]
    if tower:
        left, right, top = (round(value * wide / 1280) for value in (TOWER.start, TOWER.stop, 250))
        picture[top:line + 4, left:right] = (232, 236, 238)
        picture[top:top + 30, left - 6:right + 6] = 25
    return np.uint8(np.clip(picture, 0, 255))


def room(wide: int = 1280, high: int = 720) -> np.ndarray:
    """A picture with no sky: detail everywhere."""
    rng = np.random.default_rng(8)
    return cv2.resize(rng.integers(0, 255, (high // 5, wide // 5, 3), dtype=np.uint8), (wide, high), interpolation=cv2.INTER_NEAREST)


class DepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.picture = coast()
        cls.layers = parallax.split(cls.picture)

    def test_a_clean_skyline_is_split_and_the_tower_belongs_to_the_ground(self):
        self.assertIsNotNone(self.layers)
        land = self.layers['land']
        self.assertEqual(land.shape, self.picture.shape[:2])
        self.assertLess(land[60:200, 100:600].mean(), 10)
        self.assertGreater(land[500:, :].mean(), 250)
        self.assertGreater(land[300:400, TOWER].mean(), 200)  # Else it would slide off its island.

    def test_no_sky_means_no_depth(self):
        layers, why = parallax.look(room())
        self.assertIsNone(layers)
        self.assertTrue(why)

    def test_a_grey_plate_is_not_taken_apart(self):
        self.assertIsNone(parallax.split(np.full((720, 1280, 3), 128, np.uint8)))

    def test_the_near_ground_moves_and_the_far_ground_hardly(self):
        depth = parallax.Depth(self.picture, self.layers)
        whole = (0.0, 0.0, 1280.0)
        still, moved = depth.view(whole), depth.view(whole, side=24.0)
        self.assertEqual(still.shape, (scene_look.HEIGHT, scene_look.WIDTH, 3))

        def shift(top: int, bottom: int) -> float:
            one, two = (np.float32(cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2GRAY)) for frame in (still, moved))
            return abs(cv2.phaseCorrelate(one, two)[0][0])
        self.assertGreater(shift(980, 1076), 2 * shift(640, 700))
        rows = depth.near(np.array([0.0, SKYLINE, 560.0, 719.0]))
        self.assertAlmostEqual(rows[0], rows[1], delta=0.02)  # A tower is one distance away: it never bends.
        self.assertLess(rows[1], rows[2])
        self.assertLess(rows[2], rows[3])

    def test_no_ghost_of_the_tower_stays_in_the_sky(self):
        behind = parallax.carried_on(self.picture, self.layers['land'])[290:400]
        beside = behind[:, 560:640].reshape(-1, 3).mean(axis=0)
        self.assertLess(np.abs(behind[:, TOWER].reshape(-1, 3).mean(axis=0) - beside).max(), 12)


class AirTest(unittest.TestCase):
    def test_the_words_put_the_weather_in_the_picture_and_nothing_else_does(self):
        self.assertEqual(scene_look.weather_of('It rained all night.'), 'rain')
        self.assertEqual(scene_look.weather_of('He walked on.', 'the cliffs in thick fog'), 'mist')
        self.assertEqual(scene_look.weather_of('He walked on.', 'the pier'), '')
        self.assertEqual(scene_look.weather_of('The sky was clear.', 'the cliffs in thick fog'), '')

    def camera(self, picture, real, line='The fog came in and it was misty.', seconds=6.0):
        with tempfile.TemporaryDirectory() as box:
            path = Path(box) / 'p.png'
            cv2.imwrite(str(path), picture)
            size = (picture.shape[1], picture.shape[0])
            person, page = longedit.real_person(real), longedit.real_page(real)
            move = moves.story_move(size, seconds, line=line, person=person, page=page, face=(0.5, 0.3) if person else None,
                                    face_high=0.2 if person else 0.0, rng=random.Random(1), seed=5)
            return scene_look.StoryCamera(path, move, seconds, real=real)

    def test_mist_lies_over_a_coast_but_never_in_a_room_on_a_page_or_a_person(self):
        self.assertIsNotNone(self.camera(coast(), PHOTO).veil)
        self.assertIsNone(self.camera(room(), PHOTO).veil)
        for real in (PERSON, PAGE):
            shot = self.camera(coast(), real)
            self.assertIsNone(shot.veil)
            self.assertIsNone(shot.lamp)
            self.assertIsNone(shot.depth)

    def test_the_air_is_faint(self):
        frame = np.full((scene_look.HEIGHT, scene_look.WIDTH, 3), 110, np.uint8)
        for veil in (scene_look.Mist(coast(), 3), scene_look.Rain(3)):
            changed = np.abs(np.int16(veil.over(frame.copy(), 2.0)) - 110)
            self.assertGreater(changed.max(), 0)
            self.assertLess(changed.mean(), 30)

    def test_a_person_keeps_his_picture_and_all_photos_come_near_one_brightness(self):
        dark, light = np.uint8(coast() * 0.45), np.uint8(np.clip(coast() * 1.05 + 10, 0, 255))
        before = abs(float(light.mean()) - float(dark.mean()))
        after = abs(float(scene_look.grade(light, PHOTO).mean()) - float(scene_look.grade(dark, PHOTO).mean()))
        self.assertLess(after, before)
        self.assertTrue(np.array_equal(scene_look.grade(light.copy(), PERSON, person=True), light))


class CameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.wide, cls.tall = Path(cls.box.name) / 'wide.png', Path(cls.box.name) / 'tall.png'
        cv2.imwrite(str(cls.wide), coast())
        cv2.imwrite(str(cls.tall), coast(900, 1350))

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def film(self, path, size, seconds, **more):
        move = moves.story_move(size, seconds, rng=random.Random(2), seed=5, **more)
        return move, scene_look.StoryCamera(path, move, seconds, real=PHOTO)

    def test_nothing_moves_in_a_held_silence(self):
        _, shot = self.film(self.wide, (1280, 720), 8.0, line='The fog came in.', locks=[[4.0, 5.0]])
        self.assertIsNotNone(shot.veil)
        self.assertTrue(np.array_equal(shot.frame(4.1), shot.frame(4.9)))
        self.assertFalse(np.array_equal(shot.frame(1.0), shot.frame(2.0)))
        self.assertFalse(np.array_equal(shot.frame(4.9), shot.frame(7.0)))

    def test_the_camera_never_jumps_into_or_out_of_the_silence(self):
        along = scene_look.clock({'locks': [[4.0, 5.0]], 'settle': True}, 9.0)
        steps = np.diff(along)
        self.assertGreaterEqual(steps.min(), 0)
        self.assertLess(np.abs(np.diff(steps)).max(), 0.15 * steps.max())
        self.assertAlmostEqual(along[-1], 1.0)

    def test_a_shot_that_is_all_silence_is_a_still(self):
        self.assertEqual(float(scene_look.clock({'locks': [[0.0, 3.0]]}, 3.0).max()), 0.0)

    def test_a_tall_photo_fills_the_screen_and_is_travelled_over(self):
        move, shot = self.film(self.tall, (900, 1350), 7.0)
        self.assertIn(move['kind'], ('tilt_up', 'tilt_down'))
        first, last = shot.window(0.0), shot.window(1.0)
        for left, top, across in (first, last):
            self.assertAlmostEqual(across, 900, delta=1)  # Its whole width: no bars beside it.
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(top + across * 9 / 16, 1350.01)
        self.assertGreater(abs(first[1] - last[1]), 60)
        self.assertEqual(shot.frame(3.0).shape, (scene_look.HEIGHT, scene_look.WIDTH, 3))

    def test_a_persons_head_is_never_cut_off(self):
        close = moves.story_move((800, 1000), 6.0, person=True, face=(0.5, 0.4), face_high=0.5, rng=random.Random(1))
        self.assertEqual(close['stage'], 'print')
        unknown = moves.story_move((800, 1000), 6.0, person=True, rng=random.Random(1))
        self.assertEqual(unknown['stage'], 'print')
        wide = moves.story_move((1600, 1000), 6.0, person=True, face=(0.4, 0.3), face_high=0.2, rng=random.Random(1))
        self.assertNotIn('depth', wide)
        self.assertNotIn(wide['kind'], ('push_in', 'pull_out'))  # Nobody's face is zoomed into.

    def test_the_big_scene_is_slower_than_the_walk(self):
        def way(mode):
            move = moves.story_move((1280, 720), 8.0, mode=mode, last='pull_out', rng=random.Random(9), seed=4, line='')
            return max(abs(move['depth']['forward'][1] - move['depth']['forward'][0]), abs(move['depth']['side'][1] - move['depth']['side'][0]))
        self.assertLess(way('big'), way(''))
        self.assertLess(way(''), way('moving'))

    def test_the_end_grows_quiet_on_the_same_place(self):
        move = moves.story_move((1280, 720), 12.0, rng=random.Random(2), seed=5)
        shot = scene_look.StoryCamera(self.wide, {**move, 'ending': {'at': 5.0}}, 12.0, real=PHOTO)
        before, after = shot.frame(4.9), shot.frame(11.0)
        self.assertLess(after.mean(), 0.75 * before.mean())
        self.assertGreater(after.mean(), 0.3 * before.mean())
        self.assertGreater(after.std(), 8)  # Still a place, not a plate.

    def test_moves_gives_the_shot_this_camera(self):
        shot = {'file': str(self.wide), 'kind': 'picture', 'real': PHOTO, 'start': 0.0, 'end': 4.0}
        shot['camera'] = moves.story_move((1280, 720), 4.0, rng=random.Random(2), seed=5)
        self.assertIsInstance(moves.camera_for(shot), scene_look.StoryCamera)


def tell(rows) -> tuple[dict, list[dict]]:
    """A story and its narration from (scene, where, seconds, text); [pause] in a text is a silence of 1.1 s before the next line."""
    scenes, lines, at, script = {}, [], 0.0, []
    for scene, where, seconds, text in rows:
        script.append(text)
        said = text.replace('[pause]', '').strip()
        scenes.setdefault(scene, {'id': scene, 'where': where, 'when': '', 'pictures': [], 'text': ''})
        scenes[scene]['text'] = f"{scenes[scene]['text']} {text}".strip()
        if '[pause]' in text:
            at += 1.0
        lines.append({'text': said, 'start': round(at, 3), 'end': round(at + seconds - 0.2, 3)})
        at += seconds
    return {'fact_sheet': {}, 'plan': {}, 'scenes': list(scenes.values()), 'script': ' '.join(script), 'last_detail': rows[-1][3], 'report': {}}, lines


ROWS = [(1, 'the pier', 4.0, 'Joseph Moore waited on the pier that morning.'),
        (1, 'the pier', 4.0, 'He had packed bread and two clean shirts.'),
        (2, 'the open sea', 4.0, 'The boat left before it was light.'),
        (2, 'the open sea', 4.0, 'He walked up and down the deck to stay warm.'),
        (3, 'the island', 4.0, 'Nobody stood at the landing.'),
        (3, 'the island', 5.0, 'He climbed the steps on his own.'),
        (4, 'the kitchen', 6.0, 'The clock on the kitchen wall had stopped.'),
        (4, 'the kitchen', 6.0, 'One chair lay on the floor beside the table.'),
        (4, 'the kitchen', 6.0, 'The beds were empty and the fire had been out for days.'),
        (4, 'the kitchen', 6.0, 'He called their names up the stairs.'),
        (4, 'the kitchen', 6.0, '[pause] Nobody answered him in the whole house.'),
        (5, 'the pier', 5.0, 'Weeks later he stood on that pier once more.'),
        (6, 'the island', 5.0, '[pause] Three coats were missing and one still hung on its peg.')]


class ShotsTest(unittest.TestCase):
    def setUp(self):
        self.story, self.lines = tell(ROWS)
        self.marks = cutplan.story_marks(self.story, [[line['text'] for line in self.lines]])[0]
        self.duration = self.lines[-1]['end'] + 1.0

    def shots(self, files, reals=None, state=None, **more):
        reals = {index: PHOTO for index, file in enumerate(files) if file} if reals is None else reals
        return cutplan.story_shots(self.lines, files, self.marks, reals=reals, duration=self.duration, state={} if state is None else state, **more)

    def test_a_film_a_little_too_short_comes_in_later_in_its_sentence(self):
        # 26 December 2026: the storm film of the huge wave was 12 s, the sentence and the silence after it 16, and the photo before was held.
        files = [f'{index}.jpg' if index in (0, 3, 6, 11) else None for index in range(len(self.lines))]
        start, until = self.lines[8]['start'] - 0.1, self.lines[11]['start'] - 0.1

        def told(seconds):
            pictures = [*files[:8], {'file': 'storm.mp4', 'duration': seconds, 'skip': 0.0}, *files[9:]]
            return self.shots(pictures, reals={index: PHOTO for index, file in enumerate(files) if file})
        long, half = until - start, (self.lines[8]['end'] - self.lines[8]['start']) / 2
        whole = next(shot for shot in told(long + 1.0) if shot['file'] == 'storm.mp4')
        self.assertAlmostEqual(whole['start'], start, delta=0.05)
        short = min(1.5, half - 0.2)
        shots = told(long - short)
        place = next(place for place, shot in enumerate(shots) if shot['file'] == 'storm.mp4')
        film = shots[place]
        self.assertAlmostEqual(film['start'], start + short + 0.15, delta=0.06)
        self.assertAlmostEqual(film['end'], until, delta=0.05)
        self.assertLessEqual(film['end'] - film['start'], long - short)   # It never runs past its own end.
        self.assertEqual(shots[place - 1]['end'], film['start'])           # The picture before it stays until then.
        for shot in told(long - half - 1.5):                               # Far too short: it would come in after half the sentence.
            self.assertFalse(shot['file'] == 'storm.mp4' and shot['start'] > start + half)

    def test_every_sentence_knows_its_scene(self):
        self.assertEqual([self.story['scenes'][mark['scene']]['id'] for mark in self.marks], [row[0] for row in ROWS])
        self.assertEqual([index for index, mark in enumerate(self.marks) if mark['pause']], [10, 12])
        self.assertTrue(self.marks[-1]['last'])
        self.assertTrue(self.marks[8]['big'])
        self.assertTrue(self.marks[5]['moving'])
        self.assertFalse(self.marks[0]['big'])

    def test_a_rewritten_sentence_still_finds_its_scene(self):
        lines = [row[3].replace('[pause]', '').strip() for row in ROWS]
        lines[7] = 'And one chair was on the floor, right by the table.'
        marks = cutplan.story_marks(self.story, [lines[:5], lines[5:]])
        self.assertEqual([self.story['scenes'][mark['scene']]['id'] for part in marks for mark in part], [row[0] for row in ROWS])

    def test_the_plans_own_big_scenes_come_first(self):
        story = {**self.story, 'plan': {'scenes': [{'id': 2, 'words': 90, 'big': True}, {'id': 4, 'words': 60, 'big': False}]}}
        self.assertIn(1, cutplan.biggest_scenes(story, 1))

    def test_a_silence_is_only_held_when_the_voice_held_it(self):
        held = cutplan.held_silences(self.lines, self.marks)
        self.assertEqual(len(held), 2)
        for start, end in held:
            self.assertGreaterEqual(end - start, 1.0)
        close = [dict(line) for line in self.lines]
        close[10]['start'] = close[9]['end'] + 0.2
        self.assertEqual(len(cutplan.held_silences(close, self.marks)), 1)

    def test_the_shots_cover_the_chapter_and_no_picture_comes_twice(self):
        files = [f'p{index % 9}.jpg' for index in range(len(ROWS))]
        shots = self.shots(files)
        self.assertEqual(shots[0]['start'], 0.0)
        self.assertAlmostEqual(shots[-1]['end'], self.duration, delta=0.05)
        for one, two in zip(shots, shots[1:]):
            self.assertAlmostEqual(one['end'], two['start'], places=4)
        names = [shot['file'] for shot in shots]
        self.assertEqual(len(names), len(set(names)))

    def test_the_big_scene_is_held_and_the_way_there_is_quicker(self):
        files = [f'p{index}.jpg' for index in range(len(ROWS))]

        def lengths(real):
            shots = self.shots(files, reals={index: PHOTO for index in real})
            return tuple([shot['end'] - shot['start'] for shot in shots if self.marks[shot['line']]['big'] == big] for big in (True, False))
        big, rest = lengths([0, 1, 2, 4, 5, 6, 9, 11])
        self.assertGreater(np.mean(big), 1.4 * np.mean(rest))
        self.assertGreater(max(big), 10.0)
        # Every sentence with a new real photo of its own: they are all shown, still slower than on the way there (30 December 2026: one empty
        # dune stood for seventeen seconds while the crew's own photos waited).
        big, rest = lengths(range(len(ROWS)))
        self.assertGreater(np.mean(big), 1.1 * np.mean(rest))
        self.assertLess(max(big), 9.0)

    def test_a_picture_returns_only_with_its_place(self):
        """Shown in scene 1 on the pier: allowed again when the story is back at that pier much later, never anywhere else."""
        state: dict = {}
        self.shots(['pier.jpg'] + [None] * 3 + ['b.jpg'] + [None] * 8, state=state)
        for where, back in (('the pier', True), ('the kitchen', False)):
            marks = [{**mark, 'scene': 9, 'where': where} for mark in self.marks]
            again = cutplan.story_shots(self.lines, ['pier.jpg', 'new.jpg'] + [None] * 11, marks, duration=self.duration,
                                        state={key: list(value) if isinstance(value, list) else value for key, value in state.items()}, offset=400.0)
            self.assertEqual('pier.jpg' in [shot['file'] for shot in again], back, where)
            self.assertEqual(any(shot.get('callback') for shot in again), back)

    def test_a_photo_shown_before_gives_its_sentence_to_the_view_that_came_with_it(self):
        dune = {'file': 'dune.jpg', 'key': 'dune', 'kind': 'photo'}
        views = [{'file': 'lent.jpg', 'key': 'lent', 'kind': 'photo', 'lent': True}, {'file': 'seen.jpg', 'key': 'seen', 'kind': 'photo'}, {'file': 'ridge.jpg', 'key': 'ridge', 'kind': 'photo'}]
        files = ['pier.jpg', None, None, None, None, 'dune.jpg'] + [None] * 7
        state = {'story_seen': [{'file': 'dune.jpg', 'sig': None, 'at': 0.0, 'where': 'elsewhere', 'scene': 99}], 'views_shown': {'seen'}}
        fresh = lambda: {key: list(value) if isinstance(value, list) else set(value) for key, value in state.items()}  # noqa: E731
        reals = {0: PHOTO, 5: {**dune, 'more': views, 'faces': [{'file': 'rip.jpg', 'said': 'rip'}]}}
        shown = {shot['file']: shot for shot in self.shots(files, reals=reals, state=fresh())}
        self.assertEqual(set(shown), {'pier.jpg', 'ridge.jpg'})          # Not the lent one, not the one the video has had.
        self.assertEqual((shown['ridge.jpg']['line'], shown['ridge.jpg']['real']['key']), (5, 'ridge'))   # Its own record: the credits name it.
        self.assertEqual(shown['ridge.jpg']['real']['faces'][0]['said'], 'rip')
        self.assertEqual(reals[5]['file'], 'dune.jpg')                   # The chapter's own records are left alone.
        self.assertEqual({shot['file'] for shot in self.shots(files, reals={0: PHOTO, 5: dune}, state=fresh())}, {'pier.jpg'})
        crew = {**dune, 'is_person': True, 'more': [views[2]]}           # A photo of people never turns into a hill, unless one was chosen for it.
        self.assertEqual({shot['file'] for shot in self.shots(files, reals={0: PHOTO, 5: crew}, state=fresh())}, {'pier.jpg'})
        crew['more'] = [{**views[2], 'cutaway': True}]
        self.assertIn('ridge.jpg', {shot['file'] for shot in self.shots(files, reals={0: PHOTO, 5: crew}, state=fresh())})
        self.assertIn('dune.jpg', {shot['file'] for shot in self.shots(files, reals=reals)})   # New: the photo itself.

    def test_a_painted_picture_gives_way_to_a_real_one(self):
        files = [f'p{index}.jpg' for index in range(len(ROWS))]
        some = {index: PHOTO for index in range(0, len(ROWS), 2)}
        shots = self.shots(files, reals=some)
        real = sum(shot['end'] - shot['start'] for shot in shots if shot.get('real'))
        self.assertGreater(real / self.duration, 0.7)

    def test_no_picture_at_all_is_no_plan(self):
        self.assertEqual(self.shots([None] * len(ROWS)), [])


class HostTest(unittest.TestCase):
    CHAPTERS = [['A short first line.', 'Second line.'], ['Third line.', 'The short last line.']]

    def test_he_is_not_in_a_story_or_only_at_its_ends(self):
        self.assertEqual(host_plan.story_turns(self.CHAPTERS), {1: set(), 2: set()})
        self.assertEqual(host_plan.story_turns(self.CHAPTERS, ends=True), {1: {0}, 2: {1}})
        long = [[' '.join(['word'] * 60)], ['Fine.']]
        self.assertEqual(host_plan.story_turns(long, ends=True), {1: set(), 2: {0}})

    def test_the_setting(self):
        for value, said in (('', 'none'), ('ends', 'ends'), ('all', 'none')):
            with mock.patch.dict('os.environ', {'STORY_HOST': value}):
                self.assertEqual(edit_run.story_host(), said)

    def test_his_sentence_is_cut_into_the_pictures(self):
        shots = [{'start': 0.0, 'end': 9.0, 'kind': 'picture', 'file': 'a', 'line': 0, 'ending': {'at': 6.0}}]
        lines = [{'start': 0.0, 'end': 2.8}, {'start': 3.1, 'end': 5.0}]
        out = edit_run.Edit._story_host(shots, lines, {0}, 0.0)
        self.assertEqual([shot['kind'] for shot in out], ['presenter', 'picture'])
        self.assertAlmostEqual(out[1]['start'] + out[1]['ending']['at'], 6.0, delta=0.01)


class Files(list):
    real: dict = {}


class ChapterTest(unittest.TestCase):
    """A whole told chapter through edit_run, the way autopilot.py asks for it."""

    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.work = Path(cls.box.name)
        cls.names = []
        rng = np.random.default_rng(11)
        for number in range(len(ROWS)):
            small = rng.integers(30, 225, (9, 16, 3), dtype=np.uint8)
            cls.names.append(str(cls.work / f'p{number}.png'))
            cv2.imwrite(cls.names[-1], cv2.resize(small, (1280, 720), interpolation=cv2.INTER_CUBIC))

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def edit(self, story, places=(), **env):
        chapter = {'title': 'A title nobody sees', 'segments': [{'lines': [row[3].replace('[pause]', '').strip()], 'pictures': ['x']} for row in ROWS]}
        plan = {'genre': 'fear', 'youtuber': {'genre': 'unsolved_mystery'}, **({'story': story} if story else {})}
        with mock.patch.dict('os.environ', {'STORY_HOST': 'none', **env}):
            return edit_run.start({'id': 'r', 'look': 'presenter', 'genre': 'fear'}, plan, [chapter], places=places, clips=7), chapter

    def made(self, places=(), tail=10.0, real=None, names=None, **env):
        story, lines = tell(ROWS)
        edit, chapter = self.edit(story, places, **env)
        words = []
        for number, line in enumerate(lines):
            said = line['text'].split()
            each = (line['end'] - line['start']) / len(said)
            words += [{'word': word, 'start': line['start'] + place * each, 'end': line['start'] + (place + 0.9) * each, 'line': number}
                      for place, word in enumerate(said)]
        files = Files(names or self.names)
        files.real = {index: {**(real or PHOTO), 'file': name, 'key': f'k{index}'} for index, name in enumerate(files) if name}
        duration = round((lines[-1]['end'] + tail) * 30) / 30
        plan = {'card': 0.0, 'duration': duration, 'tail': tail}
        return edit, edit.chapter(1, 1, chapter, plan, {'lines': lines, 'words': words}, list(range(len(ROWS))), [], files, self.work, offset=0.0), lines

    def test_pictures_only_no_titles_no_labels_no_points(self):
        edit, out, lines = self.made()
        self.assertEqual((out['labels'], out['accents'], out['tag']), ([], {}, 0.0))
        self.assertEqual({shot['kind'] for shot in out['shots']}, {'picture'})
        self.assertFalse([shot for shot in out['shots'] if shot.get('card') or shot.get('corner')])
        self.assertTrue(all(shot['camera']['look'] == 'story' for shot in out['shots']))
        self.assertTrue(all(longedit.shot_look(shot) == 'plain' for shot in out['shots']))
        self.assertEqual(edit.hosted(0, {0, 5}), set())

    def test_the_camera_is_locked_in_both_silences(self):
        _, out, lines = self.made()
        locked = [(shot['start'] + a, shot['start'] + b) for shot in out['shots'] for a, b in shot['camera']['locks']]
        for line in (10, 12):
            middle = (lines[line - 1]['end'] + lines[line]['start']) / 2
            self.assertTrue(any(a <= middle <= b for a, b in locked), line)

    def test_a_new_scene_comes_up_through_the_last_one(self):
        _, out, _ = self.made()
        self.assertTrue(any(shot.get('dissolve') for shot in out['shots'][1:]))
        self.assertNotIn('dissolve', out['shots'][0])

    def test_it_ends_on_its_last_real_picture_going_quiet(self):
        _, out, lines = self.made()
        final = out['shots'][-1]
        self.assertGreater(final['start'] + final['ending']['at'], lines[-1]['end'] + 0.5)
        self.assertIsNotNone(final['camera'].get('ending'))
        self.assertEqual(final['credit']['key'], final['real']['key'])
        self.assertEqual([bool(row.get('end_bed')) for row in out['rows']][-2:], [False, True])  # The check reads it as the end.

    def test_without_room_after_the_voice_it_simply_ends(self):
        _, out, _ = self.made(tail=1.0)
        self.assertNotIn('ending', out['shots'][-1])

    def test_the_host_at_the_ends_when_asked(self):
        _, out, _ = self.made(STORY_HOST='ends')
        his = [shot for shot in out['shots'] if shot['kind'] == 'presenter']
        self.assertLessEqual(len(his), 2)
        self.assertTrue(his)
        self.assertEqual(out['shots'][0]['kind'], 'presenter')

    def test_the_map_goes_along_between_known_places_only(self):
        places = [{'name': 'Pier', 'lat': 58.2, 'lon': -6.7}, {'name': 'Island', 'lat': 58.3, 'lon': -7.6}]
        asked = []

        def card(stops, route, seconds, style, output, **more):
            asked.append(([stop['name'] for stop in stops], more.get('travel')))
            return None
        with mock.patch.object(edit_run, '_map_ready', return_value=True), mock.patch.object(edit_run.cards, 'map_card', side_effect=card):
            _, out, _ = self.made(places=places)
            self.assertIn((['Pier', 'Island'], True), asked)
            self.assertTrue(out['shots'])
            asked.clear()
            self.made()
            self.assertEqual(asked, [])

    def test_no_story_is_edited_the_older_way(self):
        edit, _ = self.edit(None)
        self.assertIsNone(edit_run.story_of({'story': {'scenes': []}}))
        self.assertIsNone(edit.story_told)
        self.assertFalse(edit.host.once)
        self.assertTrue(any(edit.turns.values()))  # He keeps his turns there.


class TitlesTest(unittest.TestCase):
    def drawn(self, tag):
        cues = [{'start': 3.0, 'end': 5.0, 'text': 'He waited.', 'words': []}]
        plan = {'card': 2.4, 'duration': 12.0, 'segments': [{'index': 0, 'start': 2.4, 'end': 12.0}]}
        return longedit.chapter_ass(plan, [{'beat': 'x', 'lines': ['He waited.'], 'caption': ''}], cues, number=2, total=3, title='The empty house',
                                    footage={0}, subtitles=False, studio=True, genre='fear', labels=[], accents={}, tag=tag).upper()

    def test_a_told_chapter_has_no_title_card(self):
        self.assertIn('EMPTY HOUSE', self.drawn(6.0))
        self.assertNotIn('EMPTY HOUSE', self.drawn(0.0))


class MapTest(unittest.TestCase):
    def test_without_the_map_data_there_is_no_map(self):
        with tempfile.TemporaryDirectory() as box:
            places = [{'name': 'Pier', 'lat': 58.2, 'lon': -6.7, 'at': 0.2}, {'name': 'Island', 'lat': 58.3, 'lon': -7.6, 'at': 4.0}]
            self.assertIsNone(cards_map.map_card(places, [0, 1], 6.0, STYLE, Path(box) / 'm.mp4', folder=Path(box) / 'none', travel=True))


if __name__ == '__main__':
    unittest.main()
