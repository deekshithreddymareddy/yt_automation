"""Fear sound beds and effects (PLAN.md 6.1 and 6.2): made on this computer, measured here.

The whole pack is made once for the class (that is also the timing test), then every check reads the WAV files
it wrote, the same files a video would use.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
import wave
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sounds  # noqa: E402
from voice import write_wav  # noqa: E402

RATE = sounds.RATE
EXPLAINER_MOODS = ('upbeat', 'chill', 'dramatic', 'inspiring', 'mysterious')
EXPLAINER_SFX = ['ding', 'impact', 'pop', 'riser', 'whoosh']
FEAR_SFX = ['boom', 'swell', 'heartbeat', 'static', 'roomtone', 'wind']


def read(path: Path) -> np.ndarray:
    """A 16-bit WAV as float frames (n, channels), kept in stereo."""
    with wave.open(str(path), 'rb') as stream:
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float64) / 32768
        return data.reshape(-1, stream.getnchannels())


def db(power: float) -> float:
    return 10 * np.log10(power + 1e-15)


def windows_db(audio: np.ndarray, seconds: float = 0.05) -> np.ndarray:
    """Level of each 50 ms window of the mono mix, in dB."""
    size = int(seconds * RATE)
    mono = audio.mean(axis=1)
    frames = mono[:len(mono) // size * size].reshape(-1, size)
    return db(np.mean(frames ** 2, axis=1))


def low_share(audio: np.ndarray, cutoff: float = 200.0) -> float:
    power = np.abs(np.fft.rfft(audio.mean(axis=1))) ** 2
    return float(power[np.fft.rfftfreq(len(audio), 1 / RATE) < cutoff].sum() / power.sum())


def seam_ratio(audio: np.ndarray) -> float:
    """The step from the last sample back to the first, against the biggest step inside: above 1 is a click."""
    return float(np.abs(audio[0] - audio[-1]).max() / np.abs(np.diff(audio, axis=0)).max())


class FearPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name) / 'generated'
        cls.user = Path(cls.temp.name) / 'assets'
        started = time.perf_counter()
        cls.pack = sounds.ensure_pack(cls.folder, force=True, user=cls.user)
        cls.seconds = time.perf_counter() - started
        cls.beds = {mood: [read(path) for path in cls.pack['fear']['music'][mood]] for mood in sounds.FEAR_MOODS}
        cls.sfx = {name: read(paths[0]) for name, paths in cls.pack['fear']['sfx'].items()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_a_full_pack_is_made_in_under_a_minute_on_the_cpu(self):
        self.assertLess(self.seconds, 60)
        names = {path.name for path in (self.folder / 'music').iterdir()}
        for mood in sounds.FEAR_MOODS:
            self.assertLessEqual({f'{mood}-{n}.wav' for n in (1, 2, 3)}, names)
        self.assertLessEqual({f'{mood}.wav' for mood in EXPLAINER_MOODS}, names)
        self.assertEqual(sorted(self.pack['fear']['sfx']), sorted(FEAR_SFX))
        for name in FEAR_SFX:
            self.assertEqual(self.pack['fear']['sfx'][name], [self.folder / 'sfx' / f'{name}_1.wav'])

    def test_explainer_part_of_the_pack_is_as_before(self):
        self.assertEqual(sorted(self.pack['sfx']), EXPLAINER_SFX)
        self.assertEqual(list(self.pack['music'])[:5], list(EXPLAINER_MOODS))
        for mood in EXPLAINER_MOODS:
            self.assertEqual(self.pack['music'][mood], self.folder / 'music' / f'{mood}.wav')
        for mood in sounds.FEAR_MOODS:  # A fear mood used the old way still finds a bed.
            self.assertEqual(self.pack['music'][mood], self.folder / 'music' / f'{mood}-1.wav')

    def test_explainer_beds_are_byte_identical(self):
        snapshot = json.loads((ROOT / 'tests' / 'fixtures' / 'explainer_snapshot.json').read_text(encoding='utf-8'))
        for mood in EXPLAINER_MOODS:
            with self.subTest(mood=mood):
                samples = np.round(np.clip(sounds.music(mood), -1.0, 1.0) * 32767).astype('<i2').tobytes()
                self.assertEqual(hashlib.md5(samples).hexdigest(), snapshot['sounds']['beds'][mood])
        self.assertEqual(sounds.MOODS[:5], EXPLAINER_MOODS)
        self.assertEqual(sounds.MOODS[5:], sounds.FEAR_MOODS)

    def test_beds_are_64_second_stereo_loops_with_no_click_at_the_loop_point(self):
        for mood, variants in self.beds.items():
            for number, audio in enumerate(variants, 1):
                with self.subTest(bed=f'{mood}-{number}'):
                    self.assertEqual(audio.shape, (64 * RATE, 2))
                    self.assertLessEqual(seam_ratio(audio), 1.0)
                    self.assertLess(float(np.abs(audio).max()), 0.9)

    def test_beds_sit_at_the_same_loudness_as_the_explainer_beds(self):
        from longedit import BED_LOUDNESS, loudness  # Only here: longedit is a big module.
        for mood, variants in self.beds.items():
            for number, audio in enumerate(variants, 1):
                with self.subTest(bed=f'{mood}-{number}'):
                    left, right = (loudness(audio[:, side], RATE) for side in (0, 1))
                    stereo_lufs = 10 * np.log10(10 ** (left / 10) + 10 ** (right / 10))
                    self.assertAlmostEqual(stereo_lufs, BED_LOUDNESS, delta=0.5)

    def test_dread_is_low_and_has_no_drums(self):
        for number, audio in enumerate(self.beds['dread'], 1):
            with self.subTest(variant=number):
                self.assertGreater(low_share(audio), 0.6)
                levels = windows_db(audio)
                overall = db(float(np.mean(audio.mean(axis=1) ** 2)))
                self.assertLess(levels.max() - overall, 6.0)  # No 50 ms window stands 6 dB over the bed.
                before = np.array([db(float(np.mean(10 ** (levels[i - 10:i] / 10)))) for i in range(10, len(levels))])
                self.assertLess(float(np.max(levels[10:] - before)), 6.0)  # Nor jumps 6 dB over the 0.5 s before it.

    def test_a_drum_bed_would_fail_the_drum_check(self):
        levels = windows_db(sounds.music('chill', bars=4))
        before = np.array([db(float(np.mean(10 ** (levels[i - 10:i] / 10)))) for i in range(10, len(levels))])
        self.assertGreater(float(np.max(levels[10:] - before)), 6.0)

    def test_variants_differ(self):
        for mood, variants in self.beds.items():
            for a, b in ((0, 1), (0, 2), (1, 2)):
                with self.subTest(mood=mood, pair=(a + 1, b + 1)):
                    correlation = np.corrcoef(variants[a].mean(axis=1), variants[b].mean(axis=1))[0, 1]
                    self.assertLess(abs(float(correlation)), 0.9)

    def test_suspense_pulses_and_eerie_is_high(self):
        audio = self.beds['suspense'][0].mean(axis=1)
        count = round(64 / 2.2)
        step = len(audio) / count
        after = np.mean([db(float(np.mean(audio[int(k * step):int(k * step) + 14400] ** 2))) for k in range(count)])
        before = np.mean([db(float(np.mean(audio[int(k * step) - 14400:int(k * step)] ** 2))) for k in range(1, count)])
        self.assertGreater(after - before, 1.5)  # The tritone pulse every ~2.2 s can be heard.
        eerie = np.abs(np.fft.rfft(self.beds['eerie'][0].mean(axis=1))) ** 2
        frequencies = np.fft.rfftfreq(64 * RATE, 1 / RATE)
        self.assertGreater(eerie[(frequencies > 1400) & (frequencies < 3000)].sum() / eerie.sum(), 0.05)
        self.assertLess(low_share(self.beds['eerie'][0]), low_share(self.beds['dread'][0]))

    def test_music_keeps_one_entry_point_per_mood(self):
        for mood in sounds.FEAR_MOODS:
            with self.subTest(mood=mood):
                short = sounds.music(mood, bars=2)
                self.assertEqual(len(short), int(round(2 * 4 * 60 / sounds.MUSIC[mood]['bpm'] * RATE)))
                self.assertLessEqual(seam_ratio(short), 1.0)
        np.testing.assert_array_equal(sounds.music('eerie', bars=1), sounds.fear_bed('eerie', 1, 4.0))

    def test_effects_are_clean_and_as_specified(self):
        lengths = {'boom': 1.2, 'swell': 2.0, 'static': 0.6, 'roomtone': 60.0, 'wind': 60.0}
        for name, audio in self.sfx.items():
            with self.subTest(effect=name):
                self.assertEqual(audio.ndim, 2)
                self.assertEqual(audio.shape[1], 2)
                self.assertTrue(np.isfinite(audio).all())
                self.assertLess(float(np.abs(audio).max()), 0.95)
                if name in lengths:
                    self.assertAlmostEqual(len(audio) / RATE, lengths[name], places=2)
                if name in ('roomtone', 'wind'):
                    self.assertLessEqual(seam_ratio(audio), 1.0)  # Ambience loops under any length of silence.
                else:  # One-shots start and stop at silence: no click.
                    self.assertLess(float(np.abs(audio[[0, -1]]).max()), 0.01)
        roomtone = db(float(np.mean(self.sfx['roomtone'] ** 2)))
        self.assertAlmostEqual(roomtone, -45, delta=1.0)
        self.assertGreater(low_share(self.sfx['roomtone'], 250), 0.85)

    def test_boom_falls_from_55_to_30_hz(self):
        mono = sounds.boom().mean(axis=1)

        def pitch(part: np.ndarray) -> float:
            spectrum = np.abs(np.fft.rfft(part * np.hanning(len(part)), 8 * len(part)))
            return float(np.fft.rfftfreq(8 * len(part), 1 / RATE)[np.argmax(spectrum)])

        self.assertGreater(pitch(mono[:int(0.15 * RATE)]), 42)
        self.assertLess(pitch(mono[int(0.6 * RATE):]), 36)

    def test_heartbeat_is_four_double_thumps(self):
        levels = windows_db(self.sfx['heartbeat'], 0.02)
        loud = levels > levels.max() - 12
        onsets = np.flatnonzero(loud[1:] & ~loud[:-1]) + 1
        self.assertEqual(len(onsets) + int(loud[0]), 8)
        starts = np.concatenate([[0] if loud[0] else [], onsets]) * 0.02
        gaps = np.diff(starts)
        self.assertTrue(np.allclose(gaps[::2], 0.28, atol=0.04), gaps)


class UserFilesTests(unittest.TestCase):
    """Your own files in assets/music/<mood>/ and assets/sfx/<effect>/ come first."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / 'generated'
        self.user = Path(self.temp.name) / 'assets'
        # Tiny stand-ins for the made files, so ensure_pack finds them and makes nothing.
        quiet = np.zeros((480, 2))
        (self.folder / 'sfx').mkdir(parents=True)
        (self.folder / 'music').mkdir(parents=True)
        for name in [*sounds.EFFECTS, *sounds.FEAR_EFFECTS]:
            write_wav(self.folder / 'sfx' / f'{name}.wav', quiet, RATE)
        for mood in sounds.MOODS:
            for path in sounds.bed_files(self.folder / 'music', mood):
                write_wav(path, quiet, RATE)

    def own(self, relative: str, rate: int = RATE) -> Path:
        path = self.user / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(path, np.zeros((480, 2)), rate)
        return path

    def test_a_file_in_the_boom_folder_is_listed_before_the_made_boom(self):
        mine = self.own('sfx/boom/door slam.wav')
        (self.user / 'sfx' / 'boom' / 'notes.txt').write_text('where I got it', encoding='utf-8')  # Not audio.
        pack = sounds.ensure_pack(self.folder, user=self.user)
        self.assertEqual(pack['fear']['sfx']['boom'], [mine, self.folder / 'sfx' / 'boom_1.wav'])
        self.assertEqual(pack['fear']['sfx']['swell'], [self.folder / 'sfx' / 'swell_1.wav'])

    def test_own_music_comes_first_and_is_the_bed_used(self):
        ready = self.own('music/dread/a.wav')
        self.own('music/dread/b.wav', rate=44100)  # The mixer reads only 48 kHz: this one is converted once.
        (self.user / 'music' / 'dread' / 'c.mp3').write_bytes(b'not really audio')  # FFmpeg fails: left out.
        pack = sounds.ensure_pack(self.folder, user=self.user)
        copy = self.folder / 'own' / 'music' / 'dread' / 'b.wav.wav'
        made = sounds.bed_files(self.folder / 'music', 'dread')
        self.assertEqual(pack['fear']['music']['dread'], [ready, copy, *made])
        with wave.open(str(copy), 'rb') as stream:
            self.assertEqual((stream.getframerate(), stream.getsampwidth(), stream.getnchannels()), (RATE, 2, 2))
        self.assertEqual(pack['music']['dread'], made[0])  # The old mapping keeps a bed of known loudness.
        picks = {sounds.bed_for(pack, 'dread', f'Case {n}') for n in range(20)}
        self.assertEqual(picks, {ready, copy})
        stamp = copy.stat().st_mtime_ns
        sounds.ensure_pack(self.folder, user=self.user)
        self.assertEqual(copy.stat().st_mtime_ns, stamp)  # Converted once, not on every video.

    def test_explainer_sounds_ignore_the_fear_folders(self):
        self.own('music/chill/mine.wav')
        self.own('sfx/whoosh/mine.wav')
        pack = sounds.ensure_pack(self.folder, user=self.user)
        self.assertEqual(pack['music']['chill'], self.folder / 'music' / 'chill.wav')
        self.assertEqual(pack['sfx']['whoosh'], sorted((self.folder / 'sfx').glob('whoosh_*.wav')))
        self.assertEqual(sounds.bed_for(pack, 'chill', 'any title'), self.folder / 'music' / 'chill.wav')

    def test_the_title_picks_a_variant_the_same_way_every_time(self):
        pack = sounds.ensure_pack(self.folder, user=self.user)
        made = sounds.bed_files(self.folder / 'music', 'eerie')
        title = 'The Lighthouse Keepers Who Vanished in 1900'
        self.assertIn(sounds.bed_for(pack, 'eerie', title), made)
        self.assertEqual(sounds.bed_for(pack, 'eerie', title), sounds.bed_for(pack, 'eerie', title))
        self.assertEqual({sounds.bed_for(pack, 'eerie', f'Case {n}') for n in range(30)}, set(made))
        # crc32, not hash(): the same title gets the same bed in every process.
        self.assertEqual(sounds.bed_for(pack, 'eerie', 'Case 1'), made[zlib.crc32(b'Case 1') % 3])

    def test_the_licence_rules_are_written_beside_your_folders(self):
        sounds.ensure_pack(self.folder, user=self.user)
        text = (self.user / 'README-licences.txt').read_text(encoding='utf-8')
        for rule in ('Attribution not required', 'CC0', 'Pixabay', 'BBC Sound Effects', 'CC BY-NC', 'Sonniss',
                     'AI training', 'licences.csv', 'assets/sfx/boom/', 'assets/music/dread/'):
            self.assertIn(rule, text)
        pack = sounds.ensure_pack(self.folder, user=None)  # No user folder: nothing of yours, nothing written.
        self.assertEqual(pack['fear']['sfx']['boom'], [self.folder / 'sfx' / 'boom_1.wav'])


if __name__ == '__main__':
    unittest.main()
