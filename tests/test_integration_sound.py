"""One soundtrack for every genre (owner rules 8 and 10, napoleon fixes 6 and 8, CHILL-BEATS.md).

- Music plays from the first second to the last: no gap, no digital silence, no restart; cue changes cross-fade
  over 3-6 s centred on a pause between sentences; a song that is not a seamless loop loops without a seam.
- Reveals, chill beats and cuts keep the SAME music playing, 15-18 dB down, then eased back; builds swell the same
  bed, darker. Nothing ever drops to silence.
- Effects sit only in the pauses between sentences, never on a word.
- Chill beats: build, dip, held shot with a slow push-in, pause, low boom (or tone) in the pause; devices rotate;
  density follows the plan.
- The final mix: -14 LUFS, true peak at or under -1 dBTP through a real (oversampled) true-peak limiter, checked
  through a 200 Hz phone high-pass.
- Music families: one niche/genre map (longform.MUSIC_FAMILIES), a mood per chapter inside the family, and a bed
  for every mood of every family.
Every render here runs on the CPU (libx264 / FFmpeg audio only); nothing calls Claude or the GPU."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import audio_mix  # noqa: E402
import longedit  # noqa: E402
import longform  # noqa: E402
from local_runtime import executable  # noqa: E402
import sounds  # noqa: E402

RATE = longedit.MIX_RATE
# A 60-second mix must be made in under a minute on the PC the app is for. GitHub's shared machine runs four test
# files at once on four slow cores (it once needed 60.5 s): there the mix gets three minutes.
MIX_SECONDS = 180 if os.environ.get('CI') else 60


# ----- helpers ---------------------------------------------------------------------------------------------

def ffmpeg(*args):
    subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *args], check=True,
                   capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def decoded(path: Path) -> np.ndarray:
    done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(path),
                           '-f', 'f32le', '-ac', '2', '-ar', str(RATE), '-'], check=True, capture_output=True,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return np.frombuffer(done.stdout, '<f4').reshape(-1, 2).astype(np.float64)


def to_int16(audio: np.ndarray) -> np.ndarray:
    audio = audio if audio.ndim == 2 else np.stack([audio, audio], axis=1)
    return np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16)


def write_mono(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(np.round(np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())


def band_noise(seconds, low, high, seed):
    rng = np.random.default_rng(seed)
    count = round(seconds * RATE)
    spectrum = np.fft.rfft(rng.standard_normal(count))
    freqs = np.fft.rfftfreq(count, 1 / RATE)
    spectrum[(freqs < low) | (freqs > high)] = 0
    noise = np.fft.irfft(spectrum, count)
    return noise / np.sqrt(np.mean(noise ** 2))


def speech_like(seconds, phrases, seed=1):
    """Noise shaped like speech inside the given (start, end) phrases, silence between them."""
    t = np.arange(round(seconds * RATE)) / RATE
    syllables = (0.5 + 0.5 * np.sin(2 * np.pi * 4.1 * t)) ** 2
    spoken = np.zeros_like(t, dtype=bool)
    for start, end in phrases:
        spoken |= (t >= start) & (t < end)
    return 0.05 * band_noise(seconds, 150, 4000, seed) * syllables * spoken


def drone(seconds, seed=2, base=110.0):
    """A bed at -20 dBFS RMS with energy above 200 Hz too (so the phone check hears it)."""
    t = np.arange(round(seconds * RATE)) / RATE
    sides = []
    for side in (0, 1):
        tone = (np.sin(2 * np.pi * base * t) + 0.5 * np.sin(2 * np.pi * 220 * t + side)
                + 0.4 * np.sin(2 * np.pi * 233.1 * t) + 0.3 * band_noise(seconds, 60, 2000, seed + side))
        sides.append(tone)
    bed = np.stack(sides, axis=1)
    return bed * 10 ** (-20 / 20) / np.sqrt(np.mean(bed ** 2))


def rms_db(audio: np.ndarray) -> float:
    audio = np.asarray(audio, dtype=np.float64)
    return 10 * np.log10(np.mean(audio ** 2) + 1e-20)


def constant_bed(path: Path, value: int, seconds: float = 1.0) -> Path:
    longedit.write_stereo(path, np.full((round(seconds * RATE), 2), value, np.int16))
    return path


def ramp_bed(path: Path, seconds: float = 1.0) -> Path:
    """A bed whose sample value tells where in the bed it is (one step of 50 every 1/10 s). Under 10 s, so it is
    played as it is (no level match, no loop cross-fade)."""
    count = round(seconds * RATE)
    values = (np.arange(count) // (RATE // 10)).astype(np.int16) * 50 + 100
    longedit.write_stereo(path, np.stack([values, values], axis=1))
    return path


SPEECH = [(0.5, 4.0), (4.3, 9.0), (9.3, 14.0), (17.0, 21.0), (21.4, 25.0), (28.0, 33.0), (33.3, 38.0)]


# ----- continuous music --------------------------------------------------------------------------------------

class ContinuousMusicTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.work = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_music_runs_from_the_first_sample_with_no_digital_silence(self):
        bed = self.work / 'bed.wav'
        longedit.write_stereo(bed, to_int16(drone(8.0)))
        track = longedit.music_score(self.work / 'music.wav', 30.0, [(4.0, bed)])
        music = longedit.read_stereo(track['file'])
        self.assertEqual(len(music), 30 * RATE)
        self.assertGreater(rms_db(music[:RATE // 10].astype(float) / 32768), -40)  # Already playing at 0 s.
        self.assertGreater(rms_db(music[-RATE // 10:].astype(float) / 32768), -40)  # Still playing at the end.
        self.assertEqual(track['silent'], [])
        self.assertEqual(longedit.silent_spans(music), [])

    def test_silent_spans_finds_digital_silence(self):
        audio = np.full((10 * RATE, 2), 3000, np.int16)
        audio[2 * RATE:4 * RATE] = 0
        audio[6 * RATE:6 * RATE + RATE // 5] = 0  # 0.2 s: shorter than half a second, not counted.
        self.assertEqual(longedit.silent_spans(audio), [(2.0, 4.0)])
        self.assertEqual(longedit.silent_spans(np.zeros((RATE, 2), np.float32)), [(0.0, 1.0)])

    def test_a_made_seamless_bed_tiles_exactly_as_before(self):
        bed = self.work / 'chill.wav'
        made = to_int16(sounds.music('chill'))
        longedit.write_stereo(bed, made)
        longedit.music_track(self.work / 'music.wav', 120.0, [(0.0, bed)])
        music = longedit.read_stereo(self.work / 'music.wav')
        self.assertTrue(np.array_equal(music, np.resize(made, (120 * RATE, 2))))

    def test_the_same_bed_twice_in_a_row_plays_on(self):
        bed = ramp_bed(self.work / 'ramp.wav')
        once = longedit.read_stereo(longedit.music_track(self.work / 'a.wav', 6.0, [(0.0, bed)]))
        twice = longedit.read_stereo(longedit.music_track(self.work / 'b.wav', 6.0, [(0.0, bed), (3.0, bed)]))
        self.assertTrue(np.array_equal(once, twice))

    def test_a_bed_that_comes_back_carries_on_where_it_left_off(self):
        first, other = ramp_bed(self.work / 'ramp.wav', 9.0), constant_bed(self.work / 'b.wav', 3000)
        ramp = longedit.read_stereo(first)[:, 0].astype(int)
        music = longedit.read_stereo(longedit.music_track(self.work / 'm.wav', 30.0,
                                                          [(0.0, first), (8.0, other), (20.0, first)], fade=4.0))
        # The first bed played 0..8 s; it comes back at 16 s (its cross-fade starts there) from 8 s into itself,
        # not from its start: at 18 s it is 10 s in (1 s into its second time round), at 22 s 14 s in.
        self.assertAlmostEqual(int(music[18 * RATE][0]), ramp[1 * RATE] * np.sin(np.pi / 4) + 3000 * np.cos(np.pi / 4),
                               delta=3)
        self.assertEqual(int(music[22 * RATE][0]), ramp[5 * RATE])
        self.assertNotEqual(ramp[5 * RATE], ramp[2 * RATE])  # Restarting would have given this one.

    def test_a_cue_change_is_an_equal_power_cross_fade_of_the_given_length(self):
        low, high = constant_bed(self.work / 'a.wav', 1000), constant_bed(self.work / 'b.wav', 3000)
        music = longedit.read_stereo(longedit.music_track(self.work / 'm.wav', 20.0, [(0.0, low), (10.0, high)]))
        value = lambda at: int(music[round(at * RATE)][0])  # noqa: E731
        fade = longedit.CUE_FADE
        self.assertEqual(value(10.0 - fade - 0.1), 1000)
        self.assertEqual(value(10.05), 3000)
        middle = value(10.0 - fade / 2)
        self.assertAlmostEqual(middle, 1000 * np.cos(np.pi / 4) + 3000 * np.sin(np.pi / 4), delta=3)
        self.assertTrue(3.0 <= fade <= 6.0)

    def test_cue_sections_centre_each_change_on_the_nearest_sentence_break(self):
        a, b, c = Path('a.wav'), Path('b.wav'), Path('c.wav')
        speech = [(0.5, 50.0), (51.0, 58.5), (63.0, 120.0), (121.0, 178.0), (181.5, 240.0)]
        sections = longedit.cue_sections([0.0, 60.0, 120.0, 180.0], [a, b, b, c], speech, 240.0, fade=4.0)
        self.assertEqual([bed for _, bed in sections], [a, b, c])  # b runs on through the third chapter.
        self.assertEqual(sections[0][0], 0.0)
        self.assertAlmostEqual(sections[1][0], (58.5 + 63.0) / 2 + 2.0)  # Centred on the card's pause.
        self.assertAlmostEqual(sections[2][0], (178.0 + 181.5) / 2 + 2.0)
        # Without speech the cross-fade is centred on the chapter start; a chapter with no bed keeps the last.
        plain = longedit.cue_sections([0.0, 60.0, 90.0], [a, None, b], fade=4.0)
        self.assertEqual(plain, [(0.0, a), (92.0, b)])
        # The cross-fade is kept to 3-6 s.
        wide = longedit.cue_sections([0.0, 60.0], [a, b], fade=20.0)
        self.assertEqual(wide[1][0], 60.0 + longedit.CUE_FADE_RANGE[1] / 2)

    def test_sentence_break_prefers_the_pause_holding_the_moment(self):
        speech = [(0.0, 10.0), (10.4, 20.0), (23.0, 30.0)]
        self.assertAlmostEqual(longedit.sentence_break(speech, 21.0, 40.0), 21.5)
        self.assertAlmostEqual(longedit.sentence_break(speech, 9.0, 40.0), 10.2)  # 1 s away, the nearest.
        self.assertEqual(longedit.sentence_break(speech, 5.0, 40.0, within=1.0), 5.0)  # Nothing near: unchanged.
        self.assertEqual(longedit.speech_pauses(speech, 40.0), [(10.0, 10.4), (20.0, 23.0), (30.0, 40.0)])

    def test_chapter_speech_places_lines_in_the_video(self):
        narration = {'lines': [{'start': 0.0, 'end': 2.5}, {'start': 2.74, 'end': 5.0}]}
        self.assertEqual(longedit.chapter_speech(narration, 102.4), [(102.4, 104.9), (105.14, 107.4)])

    def test_a_song_that_ends_loops_without_a_gap_or_a_seam(self):
        # 30 s of "song": a tone that fades out over its last 6 s and then 2 s of silence.
        t = np.arange(32 * RATE) / RATE
        song = 0.25 * np.sin(2 * np.pi * 220 * t) * np.clip((30 - t) / 6, 0, 1) * (t < 30)
        path = self.work / 'song.wav'
        longedit.write_stereo(path, to_int16(song))
        music = longedit.read_stereo(longedit.music_track(self.work / 'm.wav', 90.0, [(0.0, path)]))
        self.assertEqual(longedit.silent_spans(music), [])
        frame = RATE // 10
        levels = [rms_db(music[n:n + frame].astype(float) / 32768) for n in range(0, len(music) - frame, frame)]
        self.assertGreater(min(levels), max(levels) - 8.0)  # Never a hole: the tail fades into the start.
        steps = np.abs(np.diff(music[:, 0].astype(np.int32)))
        self.assertLess(int(steps.max()), 1500)  # No click at the loop point (a 220 Hz tone steps up to ~1100).

    def test_a_given_loop_point_is_where_the_repeat_starts(self):
        t = np.arange(40 * RATE) / RATE
        intro = 0.3 * np.sin(2 * np.pi * 440 * t) * (t < 10)
        body = 0.3 * np.sin(2 * np.pi * 220 * t) * (t >= 10)
        path = self.work / 'cue.wav'
        longedit.write_stereo(path, to_int16(intro + body))
        music = longedit.read_stereo(longedit.music_track(
            self.work / 'm.wav', 100.0, [(0.0, {'mix_path': str(path), 'loop_point': 10.0})])).astype(float)

        def pitch(at):
            piece = music[round(at * RATE):round(at * RATE) + RATE // 2, 0]
            spectrum = np.abs(np.fft.rfft(piece))
            return np.fft.rfftfreq(len(piece), 1 / RATE)[int(np.argmax(spectrum))]

        self.assertAlmostEqual(pitch(2.0), 440, delta=4)  # The intro plays once...
        self.assertAlmostEqual(pitch(50.0), 220, delta=4)  # ...and every repeat starts at the loop point.
        self.assertAlmostEqual(pitch(80.0), 220, delta=4)

    def test_a_loud_track_is_brought_to_the_bed_level(self):
        path = self.work / 'loud.wav'
        longedit.write_stereo(path, to_int16(drone(30.0) * 10 ** (10 / 20)))  # About 10 dB over the beds.
        track = longedit.music_score(self.work / 'm.wav', 30.0, [(0.0, path)])
        level = longedit.loudness(longedit.read_stereo(track['file']).astype(float) / 32768, RATE)
        self.assertAlmostEqual(level, longedit.BED_LOUDNESS, delta=0.3)
        self.assertAlmostEqual(track['lufs'], longedit.BED_LOUDNESS, delta=0.01)


# ----- dips and builds: the same music, never silence -------------------------------------------------------

class DipAndBuildTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.work = Path(self.folder.name)
        self.bed = constant_bed(self.work / 'bed.wav', 2000)

    def tearDown(self):
        self.folder.cleanup()

    def music(self, **options):
        track = longedit.music_score(self.work / 'music.wav', 40.0, [(0.0, self.bed)], **options)
        music = longedit.read_stereo(track['file'])
        return (lambda at: int(music[round(at * RATE)][0])), music, track

    def test_a_reveal_keeps_the_same_music_playing_16_db_down_then_eases_back(self):
        value, music, track = self.music(dips=[(18.5, 22.8)])
        low = round(2000 * 10 ** (longedit.DIP_DB / 20))
        self.assertEqual(value(10.0), 2000)
        self.assertTrue(low < value(18.5 - longedit.DIP_RAMP / 2) < 2000)  # Easing down.
        for at in (18.5, 20.0, 22.8):
            self.assertAlmostEqual(value(at), low, delta=1)  # Low, never silent.
        self.assertTrue(low < value(22.8 + longedit.DIP_RETURN / 2) < 2000)  # Easing back.
        self.assertEqual(value(22.8 + longedit.DIP_RETURN + 0.1), 2000)
        self.assertEqual(track['silent'], [])
        self.assertTrue(-18.0 <= longedit.DIP_DB <= -15.0)

    def test_a_dip_can_be_15_to_18_db(self):
        value, _, _ = self.music(dips=[(5.0, 8.0, -18.0), (20.0, 24.0, -15.0)])
        self.assertAlmostEqual(value(6.0), 2000 * 10 ** (-18 / 20), delta=1)
        self.assertAlmostEqual(value(22.0), 2000 * 10 ** (-15 / 20), delta=1)

    def test_overlapping_dips_take_the_deeper_one(self):
        value, _, _ = self.music(dips=[(5.0, 10.0, -15.0), (8.0, 12.0, -18.0)])
        self.assertAlmostEqual(value(9.0), 2000 * 10 ** (-18 / 20), delta=1)
        self.assertAlmostEqual(value(6.0), 2000 * 10 ** (-15 / 20), delta=1)

    def test_a_build_swells_the_same_bed_and_the_dip_that_follows_is_exact(self):
        tension = constant_bed(self.work / 'tension.wav', 6000)
        value, _, _ = self.music(dips=[(18.5, 22.8)], builds=[(10.0, 18.0)], suspense=tension)
        self.assertEqual(value(9.0), 2000)
        self.assertGreater(value(17.5), 2000)  # The bed itself is louder (and the quiet suspense layer is in).
        for at in (18.5, 20.0):
            self.assertAlmostEqual(value(at), round(2000 * 10 ** (longedit.DIP_DB / 20)), delta=2)

    def test_a_build_without_suspense_never_sinks_the_bed_and_turns_darker(self):
        bed = drone(40.0) + 0.02 * band_noise(40.0, 2000, 12000, 5)[:, None]  # A bed with a little shimmer on top.
        longedit.write_stereo(self.bed, to_int16(bed))
        _, music, _ = self.music(builds=[(10.0, 20.0, 5.0)])
        before = music[2 * RATE:8 * RATE].astype(float) / 32768
        peak = music[17 * RATE:20 * RATE].astype(float) / 32768
        self.assertGreater(longedit.loudness(peak, RATE), longedit.loudness(before, RATE) + 3.0)  # Swelling.
        self.assertGreater(rms_db(peak), rms_db(before) + 3.0)

        def centroid(piece):
            spectrum = np.abs(np.fft.rfft(piece[:, 0])) ** 2
            frequencies = np.fft.rfftfreq(len(piece), 1 / RATE)
            return float((spectrum * frequencies).sum() / spectrum.sum())

        self.assertLess(centroid(peak), 0.6 * centroid(before))  # Dark: brighter builds give fewer chills.

    def test_a_swell_over_a_loud_bed_is_rounded_off_not_clipped(self):
        longedit.write_stereo(self.bed, np.full((RATE, 2), 30000, np.int16))
        _, music, _ = self.music(builds=[(5.0, 15.0, 6.0)])
        self.assertLessEqual(int(np.abs(music.astype(np.int32)).max()), 32767)
        self.assertLess(int((np.abs(music.astype(np.int32)) >= 32767).sum()), 10)

    def test_the_fear_track_from_sound_design_never_goes_silent(self):
        reveals = [(20.0, 24.0), (50.0, 53.0)]
        design = longedit.sound_design_fear(80.0, [], reveals, {}, opening=False)
        for duck in design['ducks']:
            self.assertEqual(len(duck), 2)  # Same windows as before: (start - 1.5, end + 0.8).
        longedit.write_stereo(self.bed, to_int16(drone(64.0)))
        track = longedit.fear_music_track(self.work / 'fear.wav', 80.0, [(0.0, self.bed)], ducks=design['ducks'],
                                          builds=design['builds'])
        music = longedit.read_stereo(track['file']).astype(float) / 32768
        self.assertEqual(track['silent'], [])
        bed_level = rms_db(music[2 * RATE:8 * RATE])
        inside = rms_db(music[21 * RATE:23 * RATE])
        self.assertAlmostEqual(inside, bed_level + longedit.DIP_DB, delta=1.0)


# ----- effects only in the pauses ----------------------------------------------------------------------------

class EffectsInPausesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        work = Path(cls.folder.name)
        cls.files = {}
        for name, seconds in (('boom', 1.2), ('swell', 2.0), ('heartbeat', 3.3), ('cluster', 4.0), ('pop', 0.12),
                              ('roomtone', 60.0), ('wind', 60.0), ('static', 0.6)):
            path = work / f'{name}_1.wav'
            longedit.write_stereo(path, np.full((round(seconds * RATE), 2), 8000, np.int16))
            cls.files[name] = path

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def event(self, name, at, gain=0.5):
        return {'file': self.files[name], 'time': at, 'gain': gain}

    def spans(self, events):
        for event in events:
            length = event.get('length') or longedit.sound_seconds(event['file']) - event.get('skip', 0)
            yield longedit.effect_name(event), event['time'], event['time'] + length

    def assert_clear_of_speech(self, events, speech):
        for name, start, end in self.spans(events):
            if name in longedit.AMBIENT:
                continue
            for word_start, word_end in speech:
                self.assertFalse(start < word_end - 1e-6 and end > word_start + 1e-6,
                                 f'{name} {start:.2f}-{end:.2f} is on the words {word_start}-{word_end}')

    def test_an_effect_on_a_word_moves_into_the_next_pause_and_ends_before_the_next_word(self):
        speech = [(0.0, 5.0), (6.0, 10.0)]
        events, report = longedit.fit_to_pauses([self.event('boom', 4.6)], speech, 20.0)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]['time'], 5.0 + longedit.EFFECT_GAP)
        self.assertAlmostEqual(events[0]['time'] + events[0]['length'], 6.0 - longedit.EFFECT_GAP)
        self.assertEqual((report['moved'], report['trimmed'], report['dropped']), (1, 1, []))
        self.assert_clear_of_speech(events, speech)

    def test_an_effect_with_no_pause_near_is_dropped(self):
        speech = [(0.0, 5.0), (5.1, 20.0), (20.1, 30.0)]
        events, report = longedit.fit_to_pauses([self.event('boom', 8.0)], speech, 40.0)
        self.assertEqual(events, [])
        self.assertEqual(report['dropped'], ['boom'])

    def test_a_swell_keeps_its_landing_and_loses_its_head(self):
        speech = [(0.0, 99.3), (102.7, 110.0)]  # The card's pause: 99.3 .. 102.7.
        events, _ = longedit.fit_to_pauses([self.event('swell', 100.0 - 2.0)], speech, 120.0)
        swell = events[0]
        self.assertAlmostEqual(swell['time'] + swell['length'], 100.0)  # Still peaks as the card lands.
        self.assertAlmostEqual(swell['time'], 99.3 + longedit.EFFECT_GAP)
        self.assertAlmostEqual(swell['skip'], swell['time'] - 98.0)

    def test_air_stays_and_nothing_changes_without_speech(self):
        events = [self.event('roomtone', 0.0), self.event('wind', 3.0), self.event('boom', 9.0)]
        fitted, report = longedit.fit_to_pauses(events, [(0.0, 10.0)], 20.0)
        self.assertEqual([longedit.effect_name(event) for event in fitted], ['roomtone', 'wind', 'boom'])
        self.assertEqual(fitted[0], events[0])  # Room tone and wind are air under the words: untouched.
        self.assertEqual(fitted[1], events[1])
        self.assertAlmostEqual(fitted[2]['time'], 10.0 + longedit.EFFECT_GAP)  # 1.08 s later: within reach.
        self.assertEqual(report['moved'], 1)
        far = longedit.fit_to_pauses([self.event('boom', 4.0)], [(0.0, 10.0)], 20.0)
        self.assertEqual(far[1]['dropped'], ['boom'])  # 6 s from a pause: better none than one on a word.
        self.assertEqual(longedit.fit_to_pauses(events, [], 20.0)[0], events)

    def test_the_effects_track_plays_a_trimmed_effect_with_soft_edges(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            longedit.effects_track(work / 'fx.wav', 4.0, [{**self.event('boom', 1.0, 1.0), 'skip': 0.2, 'length': 0.5}])
            audio = longedit.read_stereo(work / 'fx.wav')[:, 0].astype(int)
        at = lambda seconds: audio[round(seconds * RATE)]  # noqa: E731
        self.assertEqual(at(0.99), 0)
        self.assertLess(at(1.005), 8000)  # Faded in.
        self.assertEqual(at(1.2), 8000)
        self.assertLess(at(1.49), 2000)  # Faded out.
        self.assertEqual(at(1.6), 0)  # Cut after 0.5 s.

    def test_fear_sound_design_with_speech_puts_no_effect_on_a_word(self):
        effects = {name: [path] for name, path in self.files.items()}
        speech = [(start, end) for start, end in SPEECH]
        design = longedit.sound_design_fear(40.0, [15.0], [(9.3, 14.0), (28.0, 33.0)], effects, opening=True,
                                            best=1, statics=[12.0], speech=speech)
        self.assert_clear_of_speech(design['events'], speech)
        self.assertIn('fitted', design)
        names = [longedit.effect_name(event) for event in design['events']]
        self.assertIn('roomtone', names)
        for banned in ('whoosh', 'pop', 'riser', 'impact'):
            self.assertNotIn(banned, names)


# ----- chill beats ------------------------------------------------------------------------------------------

def beats_15min():
    """Five planned beats over a 15-minute story (P = end of the payoff line), the strongest in chapter 5."""
    return [{'n': 1, 'P': 70.0, 'start': 67.0, 'device': 'D1'}, {'n': 2, 'P': 260.0, 'start': 257.5, 'device': 'D1'},
            {'n': 3, 'P': 450.0, 'start': 447.0, 'device': 'D4'},
            {'n': 4, 'P': 600.0, 'start': 597.0, 'device': 'D1', 'strongest': True},
            {'n': 5, 'P': 860.0, 'start': 857.0, 'device': 'D3'}]


class ChillBeatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        work = Path(cls.folder.name)
        cls.effects = {}
        for name in ('boom', 'heartbeat', 'cluster', 'wind', 'roomtone', 'swell'):
            path = work / f'{name}_1.wav'
            longedit.write_stereo(path, np.full((RATE, 2), 4000, np.int16))
            cls.effects[name] = [path]

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_beat_count_follows_the_plan(self):
        self.assertEqual([longedit.beat_count(minutes) for minutes in (8, 10, 13, 16, 20)], [3, 3, 4, 5, 6])

    def test_devices_rotate_and_keep_their_limits(self):
        for planned in ([None] * 9, ['D1'] * 9, ['D3', 'D3', 'D3', 'D2', 'D2', 'D2', 'D5', 'D4', 'D4'],
                        ['D9', 'D1', None, 'D2', 'D1', 'D1', 'D1', 'D1', 'D1']):
            chosen = longedit.assign_devices([{'device': device} for device in planned])
            self.assertEqual(len(chosen), len(planned))
            for first, second in zip(chosen, chosen[1:]):
                self.assertNotEqual(first, second, chosen)
            self.assertLessEqual(chosen.count('D1'), 3, chosen)
            if len(chosen) <= 11:  # 3 + 2 * 4: room for every device within its limit.
                for device in ('D2', 'D3', 'D4', 'D5'):
                    self.assertLessEqual(chosen.count(device), 2, chosen)
            self.assertTrue(set(chosen) <= set(longedit.CHILL_DEVICES))

    def test_a_legal_planned_device_is_kept_and_the_strongest_prefers_the_deep_dip(self):
        chosen = longedit.assign_devices([{'device': 'D2'}, {'device': 'D4'}, {'strongest': True}, {'device': 'D5'}])
        self.assertEqual(chosen, ['D2', 'D4', 'D1', 'D5'])
        self.assertEqual(longedit.assign_devices([{'device': 'D3'}] * 3, longedit.WOW_DEVICES)[:2], ['D1', 'D2'])

    def test_a_15_minute_video_gets_five_full_beats_each_with_its_five_parts(self):
        design = longedit.chill_design(900.0, beats_15min(), self.effects, minutes=15, opening=True)
        beats = design['beats']
        self.assertEqual([beat['full'] for beat in beats], [True] * 5)
        devices = [beat['device'] for beat in beats]
        for first, second in zip(devices, devices[1:]):
            self.assertNotEqual(first, second)
        self.assertLessEqual(devices.count('D1'), 3)
        ducks = {round(duck[1] - longedit.CHILL_RELEASE, 3): duck for duck in design['ducks']}
        for beat in beats:
            point = beat['P']
            duck = ducks[point]
            self.assertTrue(-18.0 <= duck[2] <= -15.0)  # The same music, low; never silence.
            self.assertAlmostEqual(duck[0], point if beat['device'] == 'D2' else point - longedit.CHILL_DIP_LEAD)
            self.assertIn((point - 2.0, point + 4.0), design['holds'])  # Zero cuts P-2 .. P+4.
            build = next(build for build in design['builds'] if build[1] <= point + 1e-6 and build[1] > point - 3)
            self.assertAlmostEqual(build[1], point if beat['device'] == 'D2' else point - longedit.CHILL_BUILD_END)
            self.assertTrue(4.0 <= build[2] <= 6.0)
            self.assertEqual(beat['pause'], 2.0 if beat.get('strongest') else 1.5)
        depths = [ducks[beat['P']][2] for beat in beats]
        self.assertEqual(min(depths), ducks[600.0][2])  # The strongest beat dips deepest...
        self.assertEqual(ducks[600.0][2], -18.0)
        self.assertGreaterEqual(depths[0], -15.0)  # ...and the first only lightly.
        self.assertEqual(len(design['voice']), 5)  # Every payoff line is voiced close and dry.
        names = [longedit.effect_name(event) for event in design['events']]
        self.assertLessEqual(names.count('heartbeat'), 1)
        booms = [event for event in design['events'] if event['kind'] == 'boom']
        self.assertTrue(all(event['time'] - longedit.CHILL_BOOM_DELAY in [beat['P'] for beat in beats] for event in booms))
        self.assertNotIn(70.0 + longedit.CHILL_BOOM_DELAY, [event['time'] for event in booms])  # Not on the opening.
        loud = [event for event in booms if event['gain'] >= longedit.CHILL_GAINS['boom_strongest']]
        self.assertLessEqual(len(loud), 1)  # At most one loud hit a video.

    def test_d4_puts_a_low_tone_in_the_pause_and_d5_stops_the_wind_before_the_line(self):
        design = longedit.chill_design(600.0, [{'P': 100.0, 'device': 'D4'}, {'P': 300.0, 'device': 'D5'}],
                                       self.effects, minutes=10)
        kinds = {event['kind']: event for event in design['events']}
        self.assertAlmostEqual(kinds['cluster']['time'], 100.0 + longedit.CHILL_TONE_DELAY)
        wind = kinds['wind']
        self.assertAlmostEqual(wind['time'] + wind['length'], 300.0 - longedit.CHILL_STOP)
        no_wind = {name: files for name, files in self.effects.items() if name != 'wind'}
        fallback = longedit.chill_design(600.0, [{'P': 300.0, 'device': 'D5'}], no_wind, minutes=10)
        self.assertEqual(fallback['beats'][0]['device'], 'D1')

    def test_the_strongest_beat_with_d4_gets_the_one_heartbeat(self):
        design = longedit.chill_design(600.0, [{'P': 400.0, 'device': 'D4', 'strongest': True}], self.effects)
        self.assertEqual([event['kind'] for event in design['events']], ['heartbeat'])

    def test_crowded_beats_get_only_a_light_dip_and_the_count_is_capped(self):
        beats = [{'P': 100.0}, {'P': 130.0}, {'P': 300.0}, {'P': 500.0}, {'P': 700.0, 'strongest': True},
                 {'P': 800.0}, {'P': 950.0}]
        design = longedit.chill_design(1000.0, beats, self.effects, minutes=10)
        full = [beat['P'] for beat in design['beats'] if beat['full']]
        self.assertNotIn(130.0, full)  # 30 s after a full beat: it would land on a numb viewer.
        self.assertIn(700.0, full)  # The strongest always gets the full treatment.
        self.assertEqual(len(full), longedit.beat_count(10))
        light = next(duck for duck in design['ducks'] if abs(duck[0] - (130.0 - longedit.CHILL_DIP_LEAD)) < 1e-6)
        self.assertEqual(light[2], longedit.DIP_RANGE[1])

    def test_an_explainer_wow_beat_only_dips_or_swells(self):
        design = longedit.chill_design(600.0, [{'P': 100.0, 'device': 'D4'}, {'P': 300.0}], self.effects,
                                       genre='explainer', minutes=10)
        self.assertTrue({beat['device'] for beat in design['beats']} <= set(longedit.WOW_DEVICES))
        self.assertEqual((design['events'], design['voice'], design['holds']), ([], [], []))
        self.assertEqual(len(design['ducks']), 2)

    def test_chill_moments_find_each_payoff_on_the_voice(self):
        segments = [{'lines': ['a', 'b']}, {'lines': ['c', 'd'], 'chill': 2}, {'lines': ['e'], 'chill': -1},
                    {'lines': ['f'], 'chill': 0}]
        narration = {'lines': [{'start': 0.0, 'end': 2.0}, {'start': 2.3, 'end': 4.0}, {'start': 4.5, 'end': 6.0},
                               {'start': 6.3, 'end': 8.0}, {'start': 9.6, 'end': 11.0}, {'start': 11.6, 'end': 13.0}]}
        owners = [0, 0, 1, 1, 2, 3]
        plan_beats = [{'n': 2, 'device': 'D2', 'strongest': True, 'family': 'QUOTE', 'chapter': 3}]
        moments = longedit.chill_moments(segments, narration, owners, 100.0, plan_beats)
        self.assertEqual(moments, [{'n': 2, 'P': 108.0, 'start': 106.3, 'next': 109.6, 'device': 'D2', 'strongest': True,
                                    'family': 'QUOTE', 'chapter': 3}])
        self.assertEqual(longedit.picture_holds(moments, 97.6), [(8.4, 14.4)])
        self.assertEqual(longedit.picture_holds(moments, 97.6, 12.0), [(8.4, 12.0)])
        self.assertEqual(longedit.chill_pause(segments[1], plan_beats), longedit.CHILL_PAUSE_STRONGEST)
        self.assertEqual(longedit.chill_pause({'chill': 1}, plan_beats), longedit.CHILL_PAUSE)
        self.assertEqual(longedit.chill_pause(segments[2]), longedit.MICRO_PAUSE)
        self.assertIsNone(longedit.chill_pause(segments[3]))
        self.assertIsNone(longedit.chill_pause({'chill': True}))

    def test_sound_design_fear_with_beats_treats_plain_reveals_lightly(self):
        beats = [{'P': 100.0, 'start': 97.0, 'device': 'D1'}, {'P': 400.0, 'start': 397.0, 'strongest': True}]
        reveals = [(97.0, 100.0), (250.0, 253.0)]
        design = longedit.sound_design_fear(600.0, [200.0], reveals, self.effects, beats=beats, minutes=10)
        self.assertEqual(len(design['beats']), 2)
        plain = [duck for duck in design['ducks'] if abs(duck[0] - (250.0 - longedit.DUCK_BEFORE)) < 1e-6]
        self.assertEqual(plain, [(248.5, 253.8, longedit.DIP_RANGE[1])])
        self.assertFalse(any(build[1] > 240 and build[1] < 255 for build in design['builds']))  # No build: light.
        self.assertEqual(len([duck for duck in design['ducks'] if 95 < duck[0] < 101]), 1)  # The beat, once.
        for key in ('voice', 'holds'):
            self.assertEqual(len(design[key]), 2)

    def test_no_fear_beat_lands_in_the_last_20_seconds(self):
        # The Mary Celeste rehearsal: the last beat at 166.2 s of 167.7 s, inside the music's fade-out.
        beats = [{'n': 1, 'P': 73.9, 'start': 71.5}, {'n': 2, 'P': 124.5, 'start': 121.8, 'strongest': True},
                 {'n': 3, 'P': 166.2, 'start': 164.1}]
        design = longedit.chill_design(167.7, beats, self.effects, minutes=3)
        self.assertEqual([beat['n'] for beat in design['beats']], [1, 2])
        self.assertFalse(any(duck[1] > 167.7 - longedit.CHILL_END_GUARD for duck in design['ducks']), design['ducks'])
        self.assertFalse(any(hold[0] > 140.0 for hold in design['holds']))
        self.assertFalse(any(event['time'] > 140.0 for event in design['events']))
        edge = longedit.chill_design(600.0, [{'n': 1, 'P': 580.0}], self.effects, minutes=10)
        self.assertEqual(len(edge['beats']), 1)  # Exactly 20 s before the end is still allowed.
        late = longedit.chill_design(600.0, [{'n': 1, 'P': 580.5, 'strongest': True}], self.effects, minutes=10)
        self.assertEqual((late['beats'], late['ducks'], late['holds'], late['events']), ([], [], [], []))

    def test_sound_design_fear_drops_a_beat_in_the_fade_out(self):
        beats = [{'P': 100.0, 'start': 97.0}, {'P': 590.0, 'start': 587.0, 'strongest': True}]
        design = longedit.sound_design_fear(600.0, [], [], self.effects, beats=beats, minutes=10)
        self.assertEqual([beat['P'] for beat in design['beats']], [100.0])
        self.assertEqual(len(design['holds']), 1)

    def test_an_explainer_wow_beat_near_the_end_is_unchanged(self):
        design = longedit.chill_design(600.0, [{'P': 595.0}], self.effects, genre='explainer', minutes=10)
        self.assertEqual(len(design['beats']), 1)

    def test_chill_moments_drop_a_beat_in_the_last_chapters_last_20_seconds(self):
        segments = [{'lines': ['a']}, {'lines': ['b'], 'chill': 3}, {'lines': ['c']}]
        narration = {'lines': [{'start': 0.0, 'end': 5.0}, {'start': 5.5, 'end': 9.0}, {'start': 10.5, 'end': 14.0}]}
        moments = longedit.chill_moments(segments, narration, [0, 1, 2], 100.0, [{'n': 3}])
        self.assertEqual([moment['P'] for moment in moments], [109.0])  # Without the video's end: kept.
        self.assertEqual(longedit.chill_moments(segments, narration, [0, 1, 2], 100.0, [{'n': 3}], end=128.0), [])
        kept = longedit.chill_moments(segments, narration, [0, 1, 2], 100.0, [{'n': 3}], end=129.0)
        self.assertEqual([moment['P'] for moment in kept], [109.0])


class ChillPictureTests(unittest.TestCase):
    def test_a_chill_window_has_no_cut_and_one_slow_push_in(self):
        timeline = {'card': 2.4, 'duration': 40.0, 'segments': [{'index': 0, 'start': 2.4, 'end': 20.0},
                                                               {'index': 1, 'start': 20.0, 'end': 40.0}]}
        clips = [{'id': n, 'file': f'c{n}.jpg', 'duration': 30.0} for n in range(6)]
        pools = {0: clips[:3], 1: clips[3:]}
        segments = [{'beat': 'tension'}, {'beat': 'calm'}]
        plain = longedit.fear_scenes(timeline, pools, segments, seed=1)
        window = (16.0, 22.0)  # P = 18: P-2 .. P+4, across the segment change.
        held = longedit.fear_scenes(timeline, pools, segments, seed=1, holds_at=[window])
        cuts = [scene['start'] for scene in held[1:]]
        self.assertFalse(any(window[0] < cut < window[1] for cut in cuts), cuts)
        self.assertTrue(any(window[0] < scene['start'] < window[1] for scene in plain[1:]))  # There were cuts.
        hold = next(scene for scene in held if scene['start'] <= window[0] < scene['end'])
        self.assertEqual((hold['kind'], hold['move']), ('hold', 'push_in'))
        self.assertTrue(hold['chill'])
        self.assertTrue(longedit.CHILL_PUSH[0] <= hold['amount'] <= longedit.CHILL_PUSH[1])
        self.assertGreaterEqual(hold['end'], window[1])
        self.assertAlmostEqual(sum(scene['duration'] for scene in held), 40.0, places=3)  # Nothing lost.
        for first, second in zip(held, held[1:]):
            self.assertAlmostEqual(first['end'], second['start'])

    def test_a_window_on_the_card_or_without_cuts_changes_nothing_but_the_mark(self):
        timeline = {'card': 2.4, 'duration': 12.0, 'segments': [{'index': 0, 'start': 2.4, 'end': 12.0}]}
        clips = [{'id': 1, 'file': 'c1.mp4', 'duration': 30.0}]
        scenes = longedit.chapter_scenes(timeline, {0: clips}, shot_seconds=20.0, longest=20.0)
        held = longedit.hold_windows(scenes, [(0.0, 2.0), (4.0, 8.0)])
        self.assertEqual([(scene['start'], scene['end']) for scene in held],
                         [(scene['start'], scene['end']) for scene in scenes])
        self.assertEqual(held[0]['kind'], 'card')


# ----- the mix: -14 LUFS, true peak <= -1 dBTP, the phone check ------------------------------------------------

class MixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.work = work = Path(cls.folder.name)
        ffmpeg('-f', 'lavfi', '-i', 'color=c=black:s=320x180:r=30:d=40', '-c:v', 'libx264', '-preset', 'ultrafast',
               '-pix_fmt', 'yuv420p', str(work / 'chapter1.mp4'))
        cls.voice = speech_like(40.0, SPEECH)
        write_mono(work / 'narration.wav', cls.voice)
        cls.gain = longedit.VOICE_LUFS - longedit.loudness(cls.voice, RATE)
        longedit.write_stereo(work / 'bed.wav', to_int16(drone(64.0)))
        t = np.arange(round(1.2 * RATE)) / RATE
        longedit.write_stereo(work / 'boom_1.wav', to_int16(0.95 * np.sin(2 * np.pi * (55 - 10 * t) * t) * np.exp(-3 * t)))
        longedit.write_stereo(work / 'cluster_1.wav', to_int16(sounds.cluster()))
        rng = np.random.default_rng(4)
        brown = np.cumsum(rng.standard_normal(40 * RATE))
        brown -= np.convolve(brown, np.ones(4801) / 4801, mode='same')
        longedit.write_stereo(work / 'roomtone_1.wav', to_int16(brown / np.sqrt(np.mean(brown ** 2)) * 10 ** (-45 / 20)))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def commands(self, **options):
        found = []
        with patch.object(longedit, 'run', lambda command, **_: found.append(command)):
            longedit.assemble(work=self.work, chapters=['chapter1.mp4'], duration=40.0, narration='n.wav', gain_db=0.0,
                              music=Path('m.wav'), **options)
        return found[0][found[0].index('-filter_complex') + 1]

    def test_every_mix_ends_in_an_oversampled_true_peak_limiter(self):
        for genre in ('explainer', 'fear'):
            graph = self.commands(genre=genre, bed_lufs=-20.0)
            self.assertIn('aresample=192000,alimiter=limit=0.84:level=false:latency=true,aresample=48000', graph)
            self.assertNotIn('alimiter=limit=0.891', graph)
        # The voice stays clear: the explainer's compressor as before; a fear bed without sentence times gets the
        # gentle one, with them a steady duck from the sentences (no compressor following every syllable).
        self.assertIn('sidechaincompress=threshold=0.04:ratio=4:attack=15:release=400', self.commands(bed_lufs=-20.0))
        self.assertIn(longedit.GENTLE_SIDECHAIN, self.commands(genre='fear', bed_lufs=-20.0))
        graph = self.commands(genre='fear', bed_lufs=-20.0, speech=[(1.0, 4.0), (4.5, 9.0), (14.0, 18.0)])
        self.assertNotIn('sidechaincompress', graph)
        self.assertIn(f'{longedit.DUCK_BAND},asetnsamples=n=480,volume=', graph)
        self.assertIn("clip((t-1.000)/0.15+1,0,1)*clip((9.000-t)/0.7+1,0,1)", graph)  # one span for a short gap
        self.assertNotIn('sidechaincompress', graph)
        self.assertIn('sidechaincompress=threshold=0.04:ratio=4:attack=15:release=400',
                      self.commands(bed_lufs=-20.0, speech=[(1.0, 4.0)]))  # the explainer ignores it
        self.assertIn('alimiter=limit=0.7:', self.commands(limit=0.7))
        self.assertIn('volume=-2.50dB,aresample=192000', self.commands(master_db=-2.5))
        self.assertNotIn('volume=0.00dB,aresample', self.commands())

    def test_the_fear_duck_is_steady_inside_sentences_and_eases_between_them(self):
        spans = longedit.duck_spans([(5.0, 6.0), (1.0, 2.0), (2.5, 4.0), (9.0, 9.0)])
        self.assertEqual(spans, [(1.0, 6.0)])  # sorted, joined across gaps under DUCK_JOIN, empty ones dropped
        self.assertEqual(longedit.duck_spans([(1.0, 2.0), (4.0, 5.0)]), [(1.0, 2.0), (4.0, 5.0)])
        self.assertGreater(longedit.DUCK_JOIN, longedit.DUCK_DOWN + longedit.DUCK_UP)  # ramps never overlap
        self.assertEqual(longedit.speech_duck([]), '')
        expression = longedit.speech_duck([(1.0, 2.0), (4.0, 5.0)])
        gain = expression.split("'")[1]

        def at(t):
            return eval(gain.replace('pow', 'POW').replace('clip', 'CLIP'),
                        {'POW': pow, 'CLIP': lambda v, low, high: max(low, min(high, v)), 't': t})
        self.assertAlmostEqual(at(0.5), 1.0)
        self.assertAlmostEqual(at(1.5), 10 ** (-longedit.DUCK_DEPTH / 20))
        self.assertAlmostEqual(at(1.0 - longedit.DUCK_DOWN), 1.0)
        self.assertAlmostEqual(at(2.0 + longedit.DUCK_UP), 1.0)
        self.assertLess(at(2.35), at(2.6))  # easing back up
        self.assertEqual(longedit.speech_duck([(n, n + 0.5) for n in range(0, 30000, 3)]), '')  # too long: compressor

    def test_the_clip_mixer_uses_the_same_true_peak_limiter(self):
        _, options = audio_mix.audio_mix({'events': []}, 5.0, 'anull', 'low')
        self.assertIn(audio_mix.TRUE_PEAK_LIMITER, options[1])
        self.assertIn('aresample=192000,alimiter=limit=0.84', audio_mix.TRUE_PEAK_LIMITER)

    def test_a_payoff_line_is_voiced_close_and_dry_only_in_its_window(self):
        graph = self.commands(voice_windows=[(10.0, 12.5), (30.0, 31.0)])
        when = "between(t,10.000,12.500)+between(t,30.000,31.000)"
        self.assertIn(f"equalizer=f=3000:t=q:w=1:g=1.5:enable='{when}',volume=-1.5dB:enable='{when}',apad", graph)
        self.assertEqual(longedit.presence_filter([]), '')
        self.assertEqual(longedit.presence_filter([(5.0, 5.0)]), '')

    def mix(self, name, *, genre='fear', gain=None, music=True, effects=True, beats=True, checked=False):
        work = self.work
        speech = SPEECH
        effect_files = {'boom': [work / 'boom_1.wav'], 'cluster': [work / 'cluster_1.wav'],
                        'roomtone': [work / 'roomtone_1.wav']}
        moments = [{'P': 14.0, 'start': 9.3, 'device': 'D4'}, {'P': 25.0, 'start': 21.4, 'strongest': True}]
        design = longedit.sound_design_fear(40.0, [], [], effect_files, opening=False,
                                            beats=moments if beats else None, speech=speech, minutes=10)
        fx = longedit.effects_track(work / f'{name}.fx.wav', 40.0, design['events']) if effects else None
        track = longedit.music_score(work / f'{name}.music.wav', 40.0, [(0.0, work / 'bed.wav')],
                                     dips=design['ducks'], builds=design['builds'])
        options = dict(work=work, chapters=['chapter1.mp4'], duration=40.0, narration='narration.wav',
                       gain_db=self.gain if gain is None else gain, music=track['file'] if music else None,
                       effects=fx, output=name, genre=genre, bed_lufs=track['lufs'],
                       voice_windows=design.get('voice', ()), speech=speech)
        if checked:
            return longedit.assemble_checked(**options), design, track
        longedit.assemble(**options)
        return longedit.measure_mix(work / name), design, track

    def test_a_fear_mix_is_minus_14_lufs_under_minus_1_dbtp_with_no_silence(self):
        started = time.perf_counter()
        report, _, _ = self.mix('fear.mp4')
        self.assertAlmostEqual(report['lufs'], -14.0, delta=1.0)
        self.assertLessEqual(report['true_peak'], -1.0)
        self.assertEqual(report['silent'], [])
        self.assertTrue(report['ok'])
        self.assertGreater(report['phone_lufs'], report['lufs'] - 12.0)  # Still heard through a phone.
        self.assertAlmostEqual(report['phone_drop'], report['lufs'] - report['phone_lufs'], places=2)
        self.assertLess(time.perf_counter() - started, MIX_SECONDS)

    def test_an_explainer_mix_keeps_the_true_peak_under_minus_1_dbtp(self):
        report, _, _ = self.mix('explainer.mp4', genre='explainer', beats=False)
        self.assertLessEqual(report['true_peak'], -1.0)
        self.assertAlmostEqual(report['lufs'], -14.0, delta=1.0)

    def test_the_loudness_before_the_limiter_follows_the_gain(self):
        options = dict(work=self.work, chapters=['chapter1.mp4'], duration=40.0, narration='narration.wav',
                       music=None, genre='fear')
        plain = longedit.premix_loudness(**options, gain_db=self.gain)
        hot = longedit.premix_loudness(**options, gain_db=self.gain + 9.0)
        moved = longedit.premix_loudness(**options, gain_db=self.gain + 9.0, master_db=-9.0)
        self.assertAlmostEqual(hot - plain, 9.0, delta=0.2)  # Unlimited: nothing squashes it.
        self.assertAlmostEqual(moved, plain, delta=0.2)
        self.assertFalse((self.work / 'video.mp4').exists())  # Measured only: nothing encoded.

    def test_a_hot_mix_is_corrected_in_one_more_encode(self):
        # 9 dB too hot: the limiter squashes it to about -10 LUFS, so moving by what the file measures would
        # fall short; the move is measured before the limiter instead.
        report, _, _ = self.mix('hot.mp4', gain=self.gain + 9.0, checked=True)
        self.assertEqual(report['passes'], 2)
        self.assertAlmostEqual(report['lufs'], -14.0, delta=1.0)
        self.assertLessEqual(report['true_peak'], -1.0)
        self.assertLess(report['master_db'], -3.0)
        self.assertEqual(Path(report['file']).name, 'hot.mp4')

    def test_a_quiet_mix_is_brought_up(self):
        report, _, _ = self.mix('quiet.mp4', gain=self.gain - 6.0, checked=True)
        self.assertEqual(report['passes'], 2)
        self.assertAlmostEqual(report['lufs'], -14.0, delta=1.0)
        self.assertLessEqual(report['true_peak'], -1.0)
        self.assertGreater(report['master_db'], 3.0)

    def test_a_good_mix_is_measured_once(self):
        report, _, _ = self.mix('good.mp4', checked=True)
        self.assertEqual((report['passes'], report['master_db']), (1, 0.0))

    def test_no_digital_silence_even_when_the_voice_pauses_without_music(self):
        report, _, _ = self.mix('voice-only.mp4', music=False, effects=False, beats=False)
        self.assertTrue(report['silent'])  # Without music or room tone the pauses are digital silence...
        self.assertFalse(report['ok'])
        report, _, _ = self.mix('with-room.mp4', music=False)
        self.assertEqual(report['silent'], [])  # ...room tone alone fills them.

    def test_the_phone_check_hears_tones_and_builds_but_not_a_bare_sub(self):
        t = np.arange(4 * RATE) / RATE
        sub = to_int16(0.3 * np.sin(2 * np.pi * 40 * t))
        rows = longedit.phone_check([(0.0, 4.0)], sub)
        self.assertFalse(rows[0]['ok'])
        self.assertGreater(rows[0]['drop'], longedit.PHONE_DROP)
        tone = longedit.phone_check([(0.0, 4.0)], to_int16(sounds.cluster()))
        self.assertTrue(tone[0]['ok'], tone)
        _, design, track = self.mix('phone.mp4')
        # Each beat's build and the held moment after its payoff (P+1.5 .. P+6: the low tone, the dipped bed).
        windows = [(build[0], build[1]) for build in design['builds']] + [(beat['P'] + 1.5, beat['P'] + 6.0)
                                                                          for beat in design['beats']]
        rows = longedit.phone_check(windows, track['file'], self.work / 'phone.mp4.fx.wav')
        self.assertEqual(len(rows), len(windows))
        self.assertTrue(all(row['ok'] for row in rows), rows)
        quiet = longedit.phone_check([(0.0, 1.0)], np.zeros((RATE, 2), np.int16))
        self.assertFalse(quiet[0]['ok'])


# ----- music families (owner rule 10) -----------------------------------------------------------------------

class MusicFamilyTests(unittest.TestCase):
    def test_the_family_comes_from_the_genre_then_the_niche(self):
        cases = {('ghost stories', 'fear'): 'fear', ('personal finance', 'fear'): 'fear',
                 ('personal finance', 'explainer'): 'finance_tech', ('space facts', 'explainer'): 'science',
                 ('sleep science', 'explainer'): 'sleep', ('tragic history', 'explainer'): 'sad',
                 ('ancient rome', 'explainer'): 'history', ('motivation for students', 'explainer'): 'motivation',
                 ('top 10 lists', 'explainer'): 'fun', ('knitting patterns', 'explainer'): 'general',
                 ('', 'explainer'): 'general'}
        for (niche, genre), family in cases.items():
            self.assertEqual(sounds.music_family(niche, genre), family, niche)
        self.assertEqual(sounds.music_family('unsolved murders'), 'fear')  # No genre: detected from the niche.
        self.assertEqual(sounds.music_family('cooking'), 'general')

    def test_the_map_lives_in_longform_only(self):
        self.assertFalse(hasattr(sounds, 'MUSIC_FAMILIES'))
        self.assertFalse(hasattr(longedit, 'MUSIC_FAMILIES'))
        self.assertEqual(sounds.family_moods('fear'), tuple(longform.MUSIC_FAMILIES['fear']))
        self.assertEqual(sounds.family_moods('nope'), ())

    def test_every_mood_of_every_family_has_a_bed(self):
        moods = {mood for family in longform.MUSIC_FAMILIES.values() for mood in family}
        for mood in moods:
            self.assertTrue(mood in sounds.MOODS or mood in sounds.FAMILY_MUSIC or mood in sounds.TEXTURES, mood)

    def test_a_crime_story_moves_through_its_family(self):
        plan = {'genre': 'fear', 'mood': 'dread', 'topic': 'The unsolved murder of a night clerk', 'best_chapter': 5,
                'chapters': [{} for _ in range(7)]}
        self.assertEqual(sounds.section_moods(plan, niche='true crime'),
                         ['eerie', 'case_file', 'dread', 'case_file', 'suspense', 'case_file', 'cold'])
        legend = {**plan, 'resolution': 'legend', 'topic': 'The witch of the moor'}
        self.assertIn('folk_ritual', sounds.section_moods(legend, niche='folklore'))
        haunting = {**plan, 'topic': 'The lighthouse that went dark'}
        self.assertEqual(sounds.section_moods(haunting, niche='ghost stories')[1:4], ['dread', 'eerie', 'dread'])

    def test_a_chapter_brief_wins_inside_the_family_only(self):
        plan = {'genre': 'fear', 'mood': 'dread', 'chapters': [{'music': {'mood': 'suspense'}},
                                                               {'music': {'mood': 'upbeat'}}, {}]}
        moods = sounds.section_moods(plan, niche='ghost stories')
        self.assertEqual(moods[0], 'suspense')
        self.assertNotEqual(moods[1], 'upbeat')
        self.assertTrue(set(moods) <= set(longform.MUSIC_FAMILIES['fear']))

    def test_other_families_alternate_two_moods_and_end_on_the_main_one(self):
        plan = {'mood': 'upbeat', 'chapters': [{} for _ in range(5)]}
        self.assertEqual(sounds.section_moods(plan, niche='personal finance', genre='explainer'),
                         ['tech_pulse', 'curious_light', 'tech_pulse', 'curious_light', 'tech_pulse'])
        self.assertEqual(sounds.section_moods({'mood': 'upbeat'}, 2, niche='top 10 lists', genre='explainer'),
                         ['upbeat', 'upbeat'])
        self.assertEqual(sounds.section_moods({'mood': 'inspiring'}, 3, niche='motivation', genre='explainer'),
                         ['inspiring'] * 3)
        with patch.object(sounds, '_music_map', lambda: ({}, ())):
            self.assertEqual(sounds.section_moods({'mood': 'chill'}, 3, niche='x', genre='explainer'), ['chill'] * 3)

    def test_music_cues_join_chapters_with_one_mood(self):
        self.assertEqual(sounds.music_cues(['eerie', 'dread', 'dread', 'cold']),
                         [{'cue': 'C1', 'chapters': [1], 'mood': 'eerie'},
                          {'cue': 'C2', 'chapters': [2, 3], 'mood': 'dread'},
                          {'cue': 'C3', 'chapters': [4], 'mood': 'cold'}])

    def test_effects_for_each_genre(self):
        pack = {'sfx': {'whoosh': ['w']}, 'fear': {'sfx': {'boom': ['b']}}, 'chill': {'cluster': ['c']}}
        self.assertEqual(sounds.effects_for(pack, 'fear'), {'boom': ['b'], 'cluster': ['c']})
        self.assertEqual(sounds.effects_for(pack), {'whoosh': ['w']})


class FamilyBedTests(unittest.TestCase):
    """Every made family bed: a seamless loop at the beds' loudness, never silent, heard on a phone."""

    @classmethod
    def setUpClass(cls):
        cls.beds = {mood: sounds.family_bed(mood) for mood in (*sounds.FAMILY_MUSIC, *sounds.TEXTURES)}

    def test_family_beds_loop_seamlessly_at_the_bed_loudness(self):
        for mood, audio in self.beds.items():
            with self.subTest(mood):
                frames = to_int16(audio)
                self.assertTrue(longedit._seamless(frames))
                self.assertAlmostEqual(longedit.loudness(audio, RATE), longedit.BED_LOUDNESS, delta=0.3)
                self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)
                self.assertEqual(longedit.silent_spans(frames), [])
                self.assertGreater(len(audio) / RATE, 30.0)
                self.assertTrue(longedit.phone_check([(0.0, len(audio) / RATE)], frames)[0]['ok'], mood)

    def test_beds_differ_from_each_other(self):
        names = sorted(self.beds)
        for first in names:
            for second in names:
                if first < second:
                    size = min(len(self.beds[first]), len(self.beds[second]), 20 * RATE)
                    a, b = self.beds[first][:size, 0], self.beds[second][:size, 0]
                    self.assertLess(abs(float(np.corrcoef(a, b)[0, 1])), 0.5, (first, second))

    def test_the_cluster_tone_sits_where_a_phone_plays(self):
        audio = sounds.cluster()
        spectrum = np.abs(np.fft.rfft(audio[:, 0])) ** 2
        frequencies = np.fft.rfftfreq(len(audio), 1 / RATE)
        share = spectrum[(frequencies >= 150) & (frequencies <= 500)].sum() / spectrum.sum()
        self.assertGreater(share, 0.7)
        self.assertEqual(len(audio), 4 * RATE)
        self.assertLess(float(np.abs(audio[0]).max()), 0.01)  # Starts silent: no click.

    def test_explainer_beds_are_unchanged(self):
        import hashlib
        import json
        snapshot = json.loads((ROOT / 'tests' / 'fixtures' / 'explainer_snapshot.json').read_text(encoding='utf-8'))
        for mood in sounds.EXPLAINER_MOODS:
            made = np.round(np.clip(sounds.music(mood), -1, 1) * 32767).astype('<i2').tobytes()
            self.assertEqual(hashlib.md5(made).hexdigest(), snapshot['sounds']['beds'][mood], mood)


class BedChoiceTests(unittest.TestCase):
    def test_a_family_mood_is_made_once_next_to_the_pack_and_the_users_file_comes_first(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            beds = work / 'generated' / 'music'
            beds.mkdir(parents=True)
            chill = constant_bed(beds / 'chill.wav', 100)
            pack = {'music': {'chill': chill}, 'fear': {'music': {'dread': [beds / 'dread-1.wav']}}}
            made = sounds.bed_for_mood(pack, 'emotional_piano', 'A title', user=work / 'user')
            self.assertEqual(made, beds / 'emotional_piano.wav')
            self.assertTrue(made.is_file())
            stamp = made.stat().st_mtime_ns
            self.assertEqual(sounds.bed_for_mood(pack, 'emotional_piano', 'Other', user=None), made)
            self.assertEqual(made.stat().st_mtime_ns, stamp)  # Made once.
            own = work / 'user' / 'music' / 'emotional_piano'
            own.mkdir(parents=True)
            mine = constant_bed(own / 'mine.wav', 500)
            self.assertEqual(sounds.bed_for_mood(pack, 'emotional_piano', 'A title', user=work / 'user'), mine)
            self.assertEqual(sounds.bed_for_mood(pack, 'chill', 'x'), chill)
            self.assertEqual(sounds.bed_for_mood(pack, 'dread', 'x'), beds / 'dread-1.wav')
            self.assertIsNone(sounds.bed_for_mood(pack, 'polka', 'x'))
            self.assertEqual(sounds.synth_beds('cold', beds), [beds / 'cold.wav'])
            self.assertEqual(sounds.synth_beds('polka', beds), [])

    def test_a_fake_pack_never_makes_files(self):
        pack = {'sfx': {}, 'music': {'chill': None}}
        with patch.object(sounds, 'family_bed_file', side_effect=AssertionError('made a file')):
            self.assertIsNone(sounds.bed_for_mood(pack, 'wonder', 'x'))


# ----- napoleon fix 6: the studio card no longer covers the first headline ----------------------------------

class StudioCardTests(unittest.TestCase):
    def test_the_studio_title_leaves_just_after_its_card(self):
        timeline = {'card': 2.4, 'duration': 20.0, 'segments': [{'index': 0, 'start': 2.4, 'end': 20.0}]}
        segments = [{'headline': 'First point', 'bullets': [], 'caption': '1871, Paris'}]
        for genre in ('explainer', 'fear'):
            ass = longedit.chapter_ass(timeline, segments, [], number=2, total=5, title='The chapter', footage={0},
                                       subtitles=False, studio=True, genre=genre)
            card_lines = [line for line in ass.splitlines() if ',Kicker,' in line or ',Card,' in line]
            self.assertEqual(len(card_lines), 2)
            for line in card_lines:
                self.assertIn(',0:00:02.50,', line, genre)  # card + 0.1, not card + 1.2.
            if genre == 'explainer':
                head = next(line for line in ass.splitlines() if ',Head,' in line)
                self.assertGreaterEqual(head.split(',')[1], '0:00:02.52')  # The headline starts after the card left.
        self.assertEqual(longedit.STUDIO_CARD_TAIL, 0.1)
        plain = longedit.chapter_ass(timeline, segments, [], number=2, total=5, title='t', footage={0}, subtitles=False)
        self.assertIn('Dialogue: 2,0:00:00.00,0:00:02.40,Kicker', plain)  # The footage look is unchanged.


if __name__ == '__main__':
    unittest.main()
