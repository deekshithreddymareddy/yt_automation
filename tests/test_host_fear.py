"""The host in fear videos: a grave narrator's clips only, and (when asked) kept off the cold open."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import presenter
from presenter import FEAR_EXCLUDE, FEAR_FAVOUR, host_clips, host_hidden_until, host_schedule, presence, studio_shots

# The clips the real host set has (assets/host/clips), with lengths close to the real ones.
LENGTHS = {'talk-count': 4.0, 'talk-lean': 5.2, 'talk-left': 4.1, 'talk-nod': 3.9, 'talk-open': 3.8, 'talk-right': 4.3,
           'talk-shape': 4.6, 'idle-breathe': 4.4, 'idle-nod': 3.0, 'idle-shift': 3.6}


def words(*spans):
    return [{'word': 'word', 'start': start, 'end': end} for start, end in spans]


def speech(seconds: float) -> list[dict]:
    """He talks for 8 s, pauses for 4 s, and so on: both kinds of clip are needed."""
    spans, at = [], 0.0
    while at < seconds:
        if at % 12 < 8:
            spans.append((at, at + 0.3))
        at += 0.4
    return words(*spans)


def lines(*starts):
    return [{'index': index, 'text': f'Sentence {index}.', 'start': start, 'end': start + 2.6}
            for index, start in enumerate(starts)]


class HostFolder(unittest.TestCase):
    """A folder of empty clip files named like the real set; their lengths come from LENGTHS."""

    names = tuple(LENGTHS)

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in self.names:
            (self.folder / f'{name}.mp4').write_bytes(b'')
        self.enterContext(patch.object(presenter, '_length', lambda path: LENGTHS[Path(path).stem]))

    def schedule(self, seed: int, genre: str | None = None, seconds: float = 120.0) -> list[str]:
        options = {} if genre is None else {'genre': genre}
        plan = host_schedule(speech(seconds), seconds, seed=seed, folder=self.folder, **options)
        return [Path(path).stem for _, path in plan]


class FearClipTests(HostFolder):
    def test_a_fear_schedule_never_plays_the_teaching_clips(self):
        for seed in range(40):
            played = self.schedule(seed, 'fear')
            self.assertTrue(played)
            self.assertFalse(set(played) & set(FEAR_EXCLUDE), (seed, played))
            self.assertEqual({name.split('-')[0] for name in played}, {'talk', 'idle'})

    def test_the_lean_and_the_breathing_are_favoured(self):
        counts = Counter(name for seed in range(40) for name in self.schedule(seed, 'fear'))
        talk = [name for name in LENGTHS if name.startswith('talk') and name not in FEAR_EXCLUDE + FEAR_FAVOUR]
        self.assertGreater(counts['talk-lean'], 1.5 * max(counts[name] for name in talk), counts)
        self.assertGreater(counts['idle-breathe'], 1.5 * counts['idle-shift'], counts)

    def test_it_still_never_repeats_a_clip_and_fills_the_chapter(self):
        plan = host_schedule(speech(90.0), 90.0, seed=5, folder=self.folder, genre='fear')
        self.assertEqual(plan[0][0], 0.0)
        self.assertGreaterEqual(plan[-1][0] + LENGTHS[Path(plan[-1][1]).stem], 90.0 - 0.05)
        self.assertTrue(all(a[1] != b[1] for a, b in zip(plan, plan[1:])), plan)
        self.assertNotEqual(plan, host_schedule(speech(90.0), 90.0, seed=6, folder=self.folder, genre='fear'))

    def test_the_explainer_schedule_is_unchanged(self):
        for seed in range(10):
            default = self.schedule(seed)
            self.assertEqual(default, self.schedule(seed, 'explainer'))
            self.assertEqual(default, self.schedule(seed, 'something else'))
        everything = Counter(name for seed in range(20) for name in self.schedule(seed))
        self.assertTrue(set(FEAR_EXCLUDE) <= set(everything), everything)  # Explainers keep every clip.
        self.assertEqual(host_clips(self.folder), host_clips(self.folder, exclude=()))

    def test_clips_can_be_left_out_by_name(self):
        clips = host_clips(self.folder, exclude=FEAR_EXCLUDE)
        self.assertEqual([path.stem for path in clips['idle']], ['idle-breathe', 'idle-shift'])
        self.assertNotIn('talk-count', [path.stem for path in clips['talk']])
        self.assertEqual(len(clips['talk']), 5)


class OnlyTeachingIdleTests(HostFolder):
    names = ('talk-count', 'talk-lean', 'talk-open', 'talk-left', 'idle-nod')

    def test_a_set_with_only_a_nod_to_rest_on_rests_on_a_calm_talk_clip(self):
        played = self.schedule(2, 'fear')
        self.assertFalse(set(played) & set(FEAR_EXCLUDE), played)
        self.assertIn('idle-nod', self.schedule(2))  # The explainer still uses it.

    def test_with_no_clips_left_he_is_not_installed(self):
        with tempfile.TemporaryDirectory() as empty:
            (Path(empty) / 'talk-count.mp4').write_bytes(b'')
            (Path(empty) / 'idle-nod.mp4').write_bytes(b'')
            with self.assertRaisesRegex(RuntimeError, 'not installed'):
                host_schedule(speech(10.0), 10.0, folder=Path(empty), genre='fear')


class ColdOpenTests(unittest.TestCase):
    plan = {'card': 0.0, 'duration': 30.0}
    timed = lines(0.0, 3.0, 6.0, 9.0, 12.5, 15.0, 18.0, 21.0, 24.0, 27.0)
    owners = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    files = ['a.png', 'b.png', None, {'file': 'clip.mp4', 'skip': 0.5}, 'e.png', 'f.png', 'g.png', None, 'i.png', 'j.png']

    def shots(self, genre: str, *, first: bool = True, hosts=frozenset({0, 4}), files=None):
        return studio_shots(self.plan, self.timed, self.owners, files or self.files, first=first, last=False,
                            hosts=set(hosts), genre=genre)

    def on_screen(self, shots, at: float) -> float | None:
        index = max(number for number, shot in enumerate(shots) if shot['start'] <= at + 1e-6)
        return presence(shots, at, index)

    def test_by_default_the_cold_open_is_pictures_only_and_the_setting_brings_him_back(self):
        # Review of the rehearsal: its first 6 s were a static man at a desk. The default is now 0.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('FEAR_HOST_FROM_START', None)
            self.assertFalse(presenter.host_from_start())
            self.assertEqual(host_hidden_until('fear', True), presenter.COLD_OPEN)
            self.assertNotEqual(self.shots('fear')[0]['kind'], 'presenter')
        with patch.dict(os.environ, {'FEAR_HOST_FROM_START': '1'}):
            self.assertTrue(presenter.host_from_start())
            self.assertEqual(host_hidden_until('fear', True), 0.0)
            self.assertEqual(self.shots('fear'), self.shots('explainer'))
            self.assertEqual(self.shots('fear')[0]['kind'], 'presenter')

    def test_with_the_setting_off_he_never_appears_in_the_first_12_seconds(self):
        with patch.dict(os.environ, {'FEAR_HOST_FROM_START': '0'}):
            self.assertEqual(host_hidden_until('fear', True), presenter.COLD_OPEN)
            shots = self.shots('fear')
            self.assertEqual(shots[0]['start'], 0.0)
            for tenth in range(120):
                self.assertIsNone(self.on_screen(shots, tenth / 10), (tenth / 10, shots))
            early = [shot for shot in shots if shot['start'] < presenter.COLD_OPEN]
            self.assertTrue(all(shot['kind'] != 'presenter' and not shot['corner'] for shot in early), early)
            # The sentence without a picture keeps the one before; the stock clip still takes its sentence.
            self.assertEqual([shot.get('line') for shot in early], [0, 1, 3])
            # From the hook segment's end on he is back: in his corner, and full screen for the sentence named.
            self.assertIsNotNone(self.on_screen(shots, 15.5))
            self.assertIn('presenter', [shot['kind'] for shot in shots if shot['start'] >= presenter.COLD_OPEN])
            self.assertEqual(shots[-1]['end'], 30.0)

    def test_only_the_first_chapter_of_a_fear_video_hides_him(self):
        with patch.dict(os.environ, {'FEAR_HOST_FROM_START': '0'}):
            self.assertEqual(host_hidden_until('fear', False), 0.0)
            self.assertEqual(host_hidden_until('explainer', True), 0.0)
            self.assertEqual(self.shots('fear', first=False), self.shots('explainer', first=False))
            self.assertEqual(self.shots('explainer'), studio_shots(self.plan, self.timed, self.owners, self.files,
                                                                   first=True, last=False, hosts={0, 4}))

    def test_a_cold_open_starting_without_a_picture_starts_on_the_first_one(self):
        files = [None, None, 'c.png', 'd.png'] + self.files[4:]
        with patch.dict(os.environ, {'FEAR_HOST_FROM_START': '0'}):
            shots = self.shots('fear', files=files)
        self.assertEqual((shots[0]['start'], shots[0]['kind'], shots[0]['file'], shots[0]['corner']),
                         (0.0, 'picture', 'c.png', False))

    def test_a_cold_open_with_no_picture_at_all_still_has_something_on_screen(self):
        files = [None] * 4 + self.files[4:]
        with patch.dict(os.environ, {'FEAR_HOST_FROM_START': '0'}):
            shots = self.shots('fear', files=files)
        self.assertEqual(shots[0]['start'], 0.0)
        self.assertEqual(shots[-1]['end'], 30.0)


if __name__ == '__main__':
    unittest.main()
