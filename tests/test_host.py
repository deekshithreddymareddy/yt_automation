"""The filmed host and the stock clips mixed in between the pictures."""
from __future__ import annotations

import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import mixer
import presenter
from presenter import HostStage, host_ready, host_schedule, studio_shots


def make_clip(path: Path, seconds: float, shade: int, size=(320, 184), fps: int = 30) -> Path:
    """A tiny video whose brightness rises frame by frame, so a frame can be told from the next."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    frames = int(round(seconds * fps))
    for number in range(frames):
        frame = np.full((size[1], size[0], 3), (shade + number) % 256, np.uint8)
        writer.write(frame)
    writer.release()
    return path


def fake_host(folder: Path) -> Path:
    """Four talking clips, two idle ones and the host's photograph."""
    clips = folder / 'clips'
    clips.mkdir(parents=True, exist_ok=True)
    for number in range(4):
        make_clip(clips / f'talk-{number}.mp4', 1.5, 20 + 40 * number)
    for number in range(2):
        make_clip(clips / f'idle-{number}.mp4', 1.5, 180 + 20 * number)
    cv2.imwrite(str(folder / 'master.png'), np.full((480, 832, 3), 90, np.uint8))
    return folder


def use_host(test: unittest.TestCase) -> Path:
    folder = fake_host(Path(test.enterContext(tempfile.TemporaryDirectory())))
    test.enterContext(patch.object(presenter, 'HOST', folder))
    test.enterContext(patch.object(presenter, 'HOST_CLIPS', folder / 'clips'))
    return folder


def words(*spans):
    return [{'word': 'word', 'start': start, 'end': end} for start, end in spans]


class HostTests(unittest.TestCase):
    def setUp(self):
        self.folder = use_host(self)

    def test_he_is_ready_only_with_enough_clips(self):
        self.assertTrue(host_ready())
        with tempfile.TemporaryDirectory() as empty:
            self.assertFalse(host_ready(Path(empty)))
            with self.assertRaisesRegex(RuntimeError, 'not installed'):
                host_schedule([], 5.0, folder=Path(empty))

    def test_he_talks_while_speaking_rests_in_pauses_and_never_repeats_a_clip(self):
        spoken = words(*[(at / 10, at / 10 + 0.25) for at in range(0, 60, 3)]) + words((9.0, 9.3))  # Talk, then a pause.
        plan = host_schedule(spoken, 12.0, seed=1)
        self.assertEqual(plan[0][0], 0.0)
        self.assertGreaterEqual(plan[-1][0] + 1.5, 12.0 - 0.05)  # Back to back to the end.
        kinds = [Path(path).name.split('-')[0] for _, path in plan]
        self.assertEqual(kinds[0], 'talk')
        self.assertIn('idle', kinds[4:7])  # 6 to 9 s: silence.
        self.assertTrue(all(a[1] != b[1] for a, b in zip(plan, plan[1:])), plan)
        self.assertNotEqual(plan, host_schedule(spoken, 12.0, seed=2))  # Each chapter its own order.

    def test_his_clips_play_in_turn_and_the_last_frame_is_held(self):
        clips = sorted((self.folder / 'clips').glob('talk-*.mp4'))
        stage = HostStage([(0.0, str(clips[0])), (1.0, str(clips[1]))])
        self.addCleanup(stage.close)
        start, later = stage.draw(0.0, (640, 360)), stage.draw(0.5, (640, 360))
        self.assertEqual(start.shape, (360, 640, 3))
        self.assertGreater(int(later.mean()), int(start.mean()) + 5)  # The video moves on.
        second = stage.draw(1.0, (640, 360))
        self.assertAlmostEqual(float(second.mean()), 60, delta=6)  # The next clip from its first frame.
        held = stage.draw(2.9, (640, 360)).mean()  # Past the clip's end (2.5 s): its last frame stays.
        self.assertAlmostEqual(float(held), 60 + 44, delta=6)
        corner = np.zeros((1080, 1920, 3), np.uint8)
        stage.place(corner, 2.9, 0.0)
        x, y, width, height = presenter.CORNER
        self.assertGreater(corner[y + 20:y + height - 20, x + 20:x + width - 20].mean(), 60)

    def test_the_thumbnail_uses_his_photograph(self):
        output = presenter.host_thumbnail(self.folder / 'thumb.png')
        self.assertEqual(cv2.imread(str(output)).shape, (720, 1280, 3))
        with tempfile.TemporaryDirectory() as empty, self.assertRaisesRegex(RuntimeError, 'master.png'):
            presenter.host_thumbnail(Path(empty) / 'thumb.png', folder=Path(empty))

    def test_a_stock_clip_takes_its_sentence_in_the_shot_list(self):
        plan = {'card': 0.0, 'duration': 12.0}
        lines = [{'index': index, 'text': f'Sentence {index}.', 'start': index * 3.0, 'end': index * 3.0 + 2.7}
                 for index in range(4)]
        clip = {'id': 7, 'file': 'clip.mp4', 'skip': 0.5, 'author': 'Someone'}
        shots = studio_shots(plan, lines, [0, 0, 1, 1], ['a.png', clip, 'c.png', 'd.png'], first=False, last=False)
        kinds = {shot.get('line'): shot['kind'] for shot in shots}
        self.assertEqual(kinds[1], 'clip')
        self.assertEqual(next(shot for shot in shots if shot['kind'] == 'clip')['stock'], clip)


def jpeg(shade: int) -> bytes:
    data = io.BytesIO()
    Image.new('RGB', (64, 36), (shade, shade, shade)).save(data, 'JPEG')
    return data.getvalue()


class FakeLibrary:
    def __init__(self, folder: Path, results: dict):
        self.folder, self.results, self.searched, self.downloaded = folder, results, [], []

    def search(self, query):
        self.searched.append(query)
        return [dict(clip) for clip in self.results.get(query, [])]

    def thumbnail(self, clip):
        return jpeg(clip['shade'])

    def download(self, clip):
        self.downloaded.append(clip['id'])
        return make_clip(self.folder / f'{clip["id"]}.mp4', clip['duration'], clip['shade'])


class FakeMatcher:
    """A thumbnail's shade says how well it fits; clips listed in bad_frames fail the check on their frames."""

    def __init__(self, scores: dict, bad_frames=()):
        self.scores, self.bad_frames, self.judged = scores, set(bad_frames), []

    def logits(self, pictures, texts):
        if mixer.SIGHTS[0][0] in texts:  # What the clip shows (mixer.other_thing): nothing in particular.
            return np.full((len(pictures), len(texts)), -15.0)
        rows = []
        for picture in pictures:
            shade = int(np.asarray(Image.open(io.BytesIO(picture))).mean() + 0.5)
            rows.append([self.scores.get(shade, -20.0)] + [-15.0] * (len(texts) - 1))
        return np.array(rows)

    def judge(self, description, frames, tags='', misses=None):
        shade = int(np.asarray(Image.open(io.BytesIO(frames[0]))).mean() + 0.5)
        self.judged.append(shade)
        return {'fits': shade not in self.bad_frames, 'score': self.scores.get(shade, -20.0)}


def stock_chapter():
    def segment(visual):
        return {'lines': ['One two three four five.', 'Six seven eight nine ten.', 'Eleven twelve thirteen.'],
                'pictures': [f'{visual} one', f'{visual} two', f'{visual} three'], 'visual': visual, 'shots': []}
    return {'segments': [segment('piggy bank'), segment('coins jar')]}


class MixerTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def clip(self, number, shade, duration=6.0):
        return {'id': number, 'shade': shade, 'duration': duration, 'author': f'Author {number}', 'about': 'stock'}

    def test_a_clip_is_used_only_where_it_fits_on_its_thumbnail_and_its_frames(self):
        library = FakeLibrary(self.folder, {'piggy bank': [self.clip(1, 100), self.clip(2, 50)],
                                            'coins jar': [self.clip(3, 150), self.clip(4, 200, duration=1.0)]})
        matcher = FakeMatcher({100: 5.0, 50: -12.0, 150: 6.0, 200: 9.0}, bad_frames={150})
        used = {99}
        chosen = mixer.pick_stock(library, matcher, stock_chapter(), used, threading.Lock(), share=0.5)
        self.assertEqual(list(chosen), [1])  # Never the first sentence: the host opens the chapter.
        self.assertEqual(chosen[1]['id'], 1)
        self.assertTrue(Path(chosen[1]['file']).is_file())
        self.assertEqual(chosen[1]['skip'], mixer.SKIP)
        self.assertEqual(library.downloaded, [1, 3])  # 2 scored too low; 4 is too short for its sentence.
        self.assertEqual(matcher.judged, [100, 150])  # 3 failed on its frames, so its sentence keeps its picture.
        self.assertEqual(used, {99, 1, 3})  # Even the rejected one is not tried again.

    def test_at_most_a_share_of_the_sentences_and_never_a_used_clip(self):
        library = FakeLibrary(self.folder, {'piggy bank': [self.clip(1, 100)], 'coins jar': [self.clip(5, 120)]})
        matcher = FakeMatcher({100: 5.0, 120: 5.0})
        chosen = mixer.pick_stock(library, matcher, stock_chapter(), set(), threading.Lock(), share=0.2)
        self.assertEqual(len(chosen), 1)  # 6 sentences x 0.2.
        none = mixer.pick_stock(library, matcher, stock_chapter(), {1, 5}, threading.Lock(), share=0.5)
        self.assertEqual(none, {})

    def test_a_told_story_may_open_on_real_footage(self):
        clips = {'piggy bank': [self.clip(1, 100), self.clip(2, 100), self.clip(3, 100)]}
        ask = lambda **more: mixer.pick_stock(FakeLibrary(self.folder, clips), FakeMatcher({100: 5.0}), stock_chapter(), set(),  # noqa: E731
                                              threading.Lock(), share=1.0, per_segment=None, **more)
        self.assertNotIn(0, ask())  # The host has the screen there.
        self.assertIn(0, ask(first=True))

    def test_a_shot_of_the_film_library_must_look_like_the_picture(self):
        # Nobody tagged an old film, so its fit is all there is: at -1.5 steam passed for cold ashes (mixer.FILM_FLOOR).
        clips = {'piggy bank': [{**self.clip(1, 100), 'real_film': True}, self.clip(2, 100)]}
        ask = lambda score: mixer.pick_stock(FakeLibrary(self.folder, clips), FakeMatcher({100: score}), stock_chapter(), set(),  # noqa: E731
                                             threading.Lock(), share=0.5)
        self.assertEqual(ask(-1.5)[1]['id'], 2)
        self.assertEqual(ask(0.5)[1]['id'], 1)

    def test_a_huge_wave_on_a_cliff_may_be_a_huge_wave(self):
        row = [-20.0] * len(mixer.SIGHTS)
        row[[label for label, _ in mixer.SIGHTS].index('waves breaking on a shore')] = 1.0
        self.assertEqual(mixer.other_thing('one huge wave rising up a sea cliff', -0.4, row), '')
        self.assertIn('no cliff', mixer.other_thing('a man standing on a sea cliff', 0.5, row))

    def test_a_storm_line_takes_real_storm_film_and_nothing_wetter(self):
        # "A violent storm at sea, huge waves" scored its own film "Rough sea" -3.0 and got a painting (26 December 2026).
        names = [label for label, _ in mixer.SIGHTS]
        def row(**seen):  # noqa: E306
            return [seen.get(label.replace(' ', '_'), -9.0) for label in names]
        storm = 'a violent storm at sea, huge waves'
        sea = row(a_stormy_sea=-0.1, a_steamship_at_sea=-7.0)
        flood = row(a_stormy_sea=-2.7, a_flooded_street=-4.9)
        self.assertEqual(mixer.film_floor(storm, sea), mixer.STORM_FLOOR)
        self.assertEqual(mixer.film_floor(storm, flood), mixer.FILM_FLOOR)
        self.assertEqual(mixer.film_floor(storm, None), mixer.FILM_FLOOR)
        for want in ('men waiting in an open boat on a heavy sea', 'a stormy night in a village', 'an empty sea', 'a steamship in a storm at sea'):
            self.assertEqual(mixer.film_floor(want, sea), mixer.FILM_FLOOR, want)

    def test_a_failing_search_leaves_the_pictures(self):
        class Broken(FakeLibrary):
            def search(self, query):
                raise RuntimeError('offline')
        chosen = mixer.pick_stock(Broken(self.folder, {}), FakeMatcher({}), stock_chapter(), set(), threading.Lock())
        self.assertEqual(chosen, {})

    def test_frames_come_from_the_part_that_is_shown(self):
        path = make_clip(self.folder / 'f.mp4', 3.0, 0)
        frames = mixer.frames_from(str(path), 1.0, 1.0, count=4)
        self.assertEqual(len(frames), 4)
        shades = [frame.mean() for frame in frames]
        self.assertTrue(all(a < b for a, b in zip(shades, shades[1:])))
        self.assertAlmostEqual(shades[0], 34, delta=4)  # 1.125 s in.


if __name__ == '__main__':
    unittest.main()
