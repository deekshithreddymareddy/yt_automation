"""The fear edit and mix (PLAN 5.3 and 6.3): grade, slower shots, reveal holds, typewriter captions, quiet
reveals and the 9 LU bed. Explainer videos are locked by test_explainer_unchanged.py; the checks here that touch
the explainer path only show that the fear additions leave it alone. Every render runs on the CPU (libx264)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import types
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import longedit  # noqa: E402
from local_runtime import executable  # noqa: E402
from youtuber import edit_run, editstyle, soundstyle  # noqa: E402
from render import probe  # noqa: E402

RATE = longedit.MIX_RATE
# A 60-second mix must be made in under a minute on the PC the app is for. GitHub's shared machine runs four test
# files at once on four slow cores (it once needed 60.5 s): there the mix gets three minutes.
MIX_SECONDS = 180 if os.environ.get('CI') else 60


def plan_of(*spans, card=0.0):
    """A chapter timeline: spans are (start, end) per segment, in order."""
    segments = [{'index': index, 'start': start, 'end': end} for index, (start, end) in enumerate(spans)]
    return {'card': card, 'duration': spans[-1][1], 'segments': segments}


def clips(count, prefix='c', suffix='.mp4'):
    return [{'id': f'{prefix}{n}', 'file': f'{prefix}{n}{suffix}', 'duration': 30.0} for n in range(count)]


def stems(events):
    return [Path(event['file']).stem.split('_')[0] for event in events]


def ffmpeg(*args):
    subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *args], check=True,
                   capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def decoded(path: Path) -> np.ndarray:
    """A file's audio as float stereo frames at 48 kHz."""
    done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(path),
                           '-f', 'f32le', '-ac', '2', '-ar', str(RATE), '-'], check=True, capture_output=True,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return np.frombuffer(done.stdout, '<f4').reshape(-1, 2).astype(np.float64)


def write_mono(path: Path, audio: np.ndarray) -> None:
    import wave
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(np.round(np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())


def to_int16(audio: np.ndarray) -> np.ndarray:
    audio = audio if audio.ndim == 2 else np.stack([audio, audio], axis=1)
    return np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16)


def band_noise(seconds, low, high, seed):
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(round(seconds * RATE)))
    freqs = np.fft.rfftfreq(round(seconds * RATE), 1 / RATE)
    spectrum[(freqs < low) | (freqs > high)] = 0
    noise = np.fft.irfft(spectrum, round(seconds * RATE))
    return noise / np.sqrt(np.mean(noise ** 2))


def speech_like(seconds, seed=1):
    """Noise shaped like speech: voice band, syllables at about 4 a second, a breath between phrases."""
    t = np.arange(round(seconds * RATE)) / RATE
    syllables = (0.5 + 0.5 * np.sin(2 * np.pi * 4.1 * t)) ** 2
    phrases = (t % 3.5) < 3.0
    return 0.05 * band_noise(seconds, 150, 4000, seed) * syllables * phrases


def drone(seconds, seed=2, base=41.0):
    """A low dread-like bed at -20 dBFS RMS: a sub, a minor-second pair and soft low noise, a little different per
    side."""
    t = np.arange(round(seconds * RATE)) / RATE
    sides = []
    for side in (0, 1):
        tone = (np.sin(2 * np.pi * base * t) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.1 * t))
                + 0.4 * np.sin(2 * np.pi * 220 * t + side) + 0.4 * np.sin(2 * np.pi * 233.1 * t)
                + 0.3 * band_noise(seconds, 30, 400, seed + side))
        sides.append(tone)
    bed = np.stack(sides, axis=1)
    return bed * 10 ** (-20 / 20) / np.sqrt(np.mean(bed ** 2))


class FearScenesTests(unittest.TestCase):
    def test_a_reveal_holds_one_picture_with_a_slow_push_in(self):
        plan = plan_of((0.0, 12.0), (12.0, 26.0), (26.0, 40.0))
        segments = [{'beat': 'calm'}, {'beat': 'reveal'}, {'beat': 'tension'}]
        scenes = longedit.fear_scenes(plan, {0: clips(3, 'a'), 1: clips(3, 'b'), 2: clips(3, 'c')}, segments)
        holds = [scene for scene in scenes if scene['kind'] == 'hold']
        self.assertEqual(len(holds), 1)
        hold = holds[0]
        self.assertEqual((hold['start'], hold['move']), (12.0, 'push_in'))
        self.assertTrue(6.0 <= hold['duration'] <= 10.0, hold['duration'])
        self.assertTrue(0.03 <= hold['amount'] <= 0.08, hold['amount'])
        self.assertAlmostEqual(sum(scene['duration'] for scene in scenes), 40.0, places=3)
        # Elsewhere the picture changes about every 6 s (4.5 s in an explainer), never above 9 s.
        shots = [scene for scene in scenes if scene['kind'] == 'shot']
        self.assertTrue(all(scene['duration'] <= longedit.LONGEST_SHOT + 1 / 30 for scene in shots))
        self.assertTrue(all(5.0 <= scene['duration'] <= 7.0 for scene in shots if scene['start'] < 12.0), shots)

    def test_a_short_reveal_is_held_whole_and_no_reveal_no_hold(self):
        plan = plan_of((0.0, 6.0), (6.0, 10.5))
        held = longedit.fear_scenes(plan, {0: clips(2), 1: clips(2, 'b')}, [{'beat': 'calm'}, {'beat': 'reveal'}])
        self.assertEqual([(s['kind'], s['start'], s['end']) for s in held if s['start'] >= 6.0], [('hold', 6.0, 10.5)])
        calm = longedit.fear_scenes(plan, {0: clips(2), 1: clips(2, 'b')}, [{}, {'beat': 'tension'}])
        self.assertNotIn('hold', [scene['kind'] for scene in calm])

    def test_moves_vary_and_one_shot_in_five_is_still(self):
        plan = plan_of(*[(start, start + 12.0) for start in range(0, 120, 12)])
        segments = [{'beat': 'reveal' if index in (3, 7) else 'calm'} for index in range(10)]
        scenes = longedit.fear_scenes(plan, {index: clips(4, f'p{index}-') for index in range(10)}, segments, seed=3)
        moves = [scene['move'] for scene in scenes if 'move' in scene]
        self.assertGreater(len(moves), 15)
        self.assertTrue(all(a != b for a, b in zip(moves, moves[1:])), moves)
        held = sum(scene['kind'] == 'hold' for scene in scenes)
        self.assertEqual(held, 2)
        self.assertEqual(moves.count('static'), (len(moves) - held) // longedit.STILL_EVERY)
        self.assertTrue({'push_in', 'pull_out', 'pan', 'tilt'} <= set(moves))

    def test_the_opening_cuts_faster_but_holds_up_to_8_s(self):
        plan = plan_of((0.0, 12.0), (12.0, 32.0))
        quick = longedit.fear_scenes(plan, {0: clips(8), 1: clips(8, 'b')}, [{}, {}], opening=True)
        self.assertTrue(all(scene['duration'] <= 3.0 + 1 / 30 for scene in quick), quick)
        held = longedit.fear_scenes(plan, {0: clips(1)}, [{}, {}], opening=True)
        self.assertLessEqual(max(scene['duration'] for scene in held), longedit.FEAR_OPENING_LONGEST + 1 / 30)

    def test_without_holds_the_cut_is_the_explainer_cut(self):
        plan = plan_of((2.4, 20.4), (20.4, 30.0), card=2.4)
        pools = {0: clips(2)}
        self.assertEqual(longedit.chapter_scenes(plan, pools), longedit.chapter_scenes(plan, pools, holds={}))
        self.assertEqual(longedit.chapter_scenes(plan, pools), longedit.chapter_scenes(plan, pools, holds=None))


class FearPictureFilterTests(unittest.TestCase):
    def commands(self, genre):
        calls = []

        def encode(before, after, **options):
            calls.append(before)
            return {'encoder': 'libx264'}

        plan = plan_of((0.0, 8.0), (8.0, 18.0))
        scenes = longedit.fear_scenes(plan, {0: clips(2), 1: clips(2, 'b', '.png')}, [{}, {'beat': 'reveal'}])
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(longedit, 'encode_video', encode), \
                patch.object(longedit, 'probe', lambda path: {'format': {'duration': '18.000'}}):
            longedit.render_chapter(work=Path(folder), number=1, scenes=scenes, ass='', duration=18.0, mood='dread',
                                    genre=genre)
        return calls[0][calls[0].index('-filter_complex') + 1]

    def test_the_fear_filter_grades_every_picture_once(self):
        graph = self.commands('fear')
        self.assertIn('saturation=0.72', graph)
        self.assertIn('vignette', graph)
        self.assertEqual(graph.count('vignette'), 1)  # One grade for the chapter, not one per shot.
        self.assertLess(graph.index('vignette'), graph.index('ass=chapter1.ass'))  # The captions stay white.
        self.assertNotIn('saturation=1.08', graph)  # The explainer's shot grade is not stacked on top.
        self.assertIn('zoompan', graph)  # The reveal's held picture moves slowly.
        self.assertIn(f'scale={2 * longedit.WIDTH}:{2 * longedit.HEIGHT}', graph)  # Doubled first: no judder.

    def test_the_explainer_filter_has_no_fear_grade(self):
        graph = self.commands('explainer')
        self.assertNotIn('saturation=0.72', graph)
        self.assertNotIn('vignette', graph)

    def test_archive_pictures_skip_the_desaturation(self):
        self.assertNotIn('saturation', longedit.fear_grade(archival=True))
        self.assertIn('vignette', longedit.fear_grade(archival=True))

    def test_the_footage_grade_is_unchanged(self):
        self.assertEqual(longedit.fear_grade(), longedit.FEAR_GRADE)
        self.assertEqual(longedit.fear_grade(painted=False), longedit.FEAR_GRADE)
        self.assertIn('brightness=-0.04', longedit.fear_grade())

    def test_the_painted_grade_keeps_the_look_without_darkening(self):
        grade = longedit.fear_grade(painted=True)
        self.assertEqual(grade, longedit.FEAR_GRADE_PAINTED)
        self.assertNotIn('brightness', grade)
        self.assertNotIn('contrast', grade)  # Contrast pushes dark paint down to black.
        # No shadow lift any more (gamma turned the new pictures' blacks grey): a gentle S-curve, after each still's
        # levels were set (presenter.stretch_levels).
        self.assertNotIn('gamma', grade)
        for part in ('saturation=0.78', "curves=m='", 'colorbalance=bs=0.06:bm=0.02', 'vignette', 'noise'):
            self.assertIn(part, grade)
        self.assertNotIn('ms=', grade)  # colorbalance has no ms option.

    def test_painted_archive_pictures_also_skip_the_desaturation(self):
        grade = longedit.fear_grade(archival=True, painted=True)
        self.assertNotIn('saturation', grade)
        self.assertIn("curves=m='", grade)
        self.assertIn('vignette', grade)

    def mean_luma(self, grade, level):
        """The mean luma (0-255) of a flat grey picture at level after grade, measured in the middle."""
        command = [executable('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i',
                   f'color=c=0x{level:02x}{level:02x}{level:02x}:s=320x180:d=0.1', '-vf',
                   f'format=yuv420p,{grade},crop=80:46:120:67,format=gray', '-frames:v', '1', '-f', 'rawvideo', '-']
        data = subprocess.run(command, capture_output=True, check=True).stdout
        return float(np.frombuffer(data, dtype=np.uint8).mean())

    def test_the_painted_grade_keeps_a_dark_picture_readable(self):
        # The Mary Celeste rehearsal's darkest painted picture had a mean luma of about 18: FEAR_GRADE took it to
        # about 5 (black on a phone). The painted grade must not darken it.
        for level in (18, 30, 60):
            painted = self.mean_luma(longedit.FEAR_GRADE_PAINTED, level)
            footage = self.mean_luma(longedit.FEAR_GRADE, level)
            self.assertGreaterEqual(painted, level * 0.9 - 1, level)  # the S-curve deepens shadows only a little
            self.assertGreater(painted, footage + 5, level)

    def test_the_painted_grade_does_not_blow_out_a_bright_picture(self):
        self.assertLess(self.mean_luma(longedit.FEAR_GRADE_PAINTED, 200), 225)

    def test_a_fear_chapter_really_renders_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=640x360:r=30:d=3', '-pix_fmt', 'yuv420p', str(work / 'a.mp4'))
            ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=800x600', '-frames:v', '1', str(work / 'b.png'))
            plan = plan_of((0.0, 2.0), (2.0, 4.0))
            pools = {0: [{'id': 1, 'file': str(work / 'a.mp4'), 'duration': 3.0}],
                     1: [{'id': 2, 'file': str(work / 'b.png'), 'duration': 0.0}]}
            segments = [{'caption': 'December 1900', 'beat': 'calm'}, {'caption': '', 'beat': 'reveal'}]
            scenes = longedit.fear_scenes(plan, pools, segments)
            ass = longedit.chapter_ass(plan, segments, [], number=1, total=3, title='The lamp', footage={0, 1},
                                       subtitles=False, genre='fear')
            result = longedit.render_chapter(work=work, number=1, scenes=scenes, ass=ass, duration=4.0, mood='dread',
                                             encoder='libx264', genre='fear')
            self.assertAlmostEqual(float(probe(Path(result['file']))['format']['duration']), 4.0, delta=0.05)


class FearCaptionTests(unittest.TestCase):
    def setUp(self):
        self.plan = plan_of((2.4, 12.0), (12.0, 20.0), (20.0, 30.0), card=2.4)
        self.segments = [{'caption': 'Flannan Isles, December 1900', 'headline': 'A HEADLINE', 'bullets': ['a point']},
                         {'caption': '', 'bullets': ['another point']},
                         {'caption': '"Storm ended, sea calm"'}]

    def ass(self, **options):
        return longedit.chapter_ass(self.plan, self.segments, [{'start': 3.0, 'end': 4.0, 'text': 'Spoken words.'}],
                                    number=options.pop('number', 2), total=5, title='The empty lighthouse',
                                    footage={0, 1, 2}, subtitles=True, genre='fear', **options)

    def test_captions_are_typed_lower_thirds_with_a_red_rule_and_no_bullets(self):
        ass = self.ass()
        self.assertIn('Style: Type,Consolas', ass)
        typed = [line for line in ass.splitlines() if ',Type,' in line and r'\p1' not in line]
        self.assertEqual(len(typed), 2)  # Only the segments that have a caption.
        self.assertIn(r'\alpha&HFF&\t(', typed[0])  # Letter by letter.
        self.assertIn(r'\fad(0,300)', typed[0])
        rules = [line for line in ass.splitlines() if ',Type,' in line and r'\p1' in line]
        self.assertTrue(rules and all(longedit.STUDIO_RED in line for line in rules))
        self.assertNotIn('a point', ass)
        self.assertNotIn('A HEADLINE', ass)
        self.assertNotIn('•', ass)
        self.assertIn('Spoken words.', ass)  # Subtitles stay.

    def test_captions_wait_for_the_card_and_leave_the_picture_clear(self):
        rows = longedit.fear_captions(self.plan, self.segments)
        self.assertGreaterEqual(rows[0]['start'], self.plan['card'] + 1.2)
        self.assertTrue(all(row['end'] - row['start'] <= longedit.HOLD_CAPTION + 2.0 for row in rows))

    def test_the_card_is_red_and_quiet_and_the_last_one_keeps_its_number(self):
        ass = self.ass()
        self.assertIn('CHAPTER 1', ass)
        self.assertNotIn(r'\t(0,320', ass)  # No pop-in on the title.
        # Napoleon fix 7 (owner decision): the last chapter is 'CHAPTER 4' like any other, never announced as the end.
        for studio in (False, True):
            last = self.ass(number=5, studio=studio)
            self.assertIn('CHAPTER 4', last)
            self.assertIn('4 · The empty lighthouse', last)  # The corner tag too: no end-of-video star.
            for word in ('FINAL', 'WRAP-UP', 'LAST', '★'):
                self.assertNotIn(word, last)
        studio = self.ass(studio=True)
        self.assertIn(r'\pos(110,872)', studio)  # Beside the host, as in the explainer studio look.

    def test_the_explainer_captions_are_untouched(self):
        plain = longedit.chapter_ass(self.plan, self.segments, [], number=2, total=5, title='t', footage={0},
                                     subtitles=False)
        self.assertEqual(plain, longedit.chapter_ass(self.plan, self.segments, [], number=2, total=5, title='t',
                                                     footage={0}, subtitles=False, genre='explainer'))
        self.assertNotIn('Style: Type', plain)


EFFECTS = {name: [Path(f'{name}_1.wav')] for name in
           ('riser', 'impact', 'whoosh', 'pop', 'ding', 'boom', 'swell', 'heartbeat', 'static', 'roomtone', 'wind')}


class FearSoundDesignTests(unittest.TestCase):
    def setUp(self):
        # Nine reveals: the opening's wrong detail at 70 s, then one per chapter.
        self.reveals = [(70.0, 74.0)] + [(150.0 + 100 * n, 153.5 + 100 * n) for n in range(8)]
        self.design = longedit.sound_design_fear(1000.0, [118.0, 220.0, 320.0], self.reveals, EFFECTS, best=5,
                                                 statics=[400.0])

    def test_no_whoosh_pop_riser_or_impact(self):
        names = stems(self.design['events'])
        for banned in ('whoosh', 'pop', 'riser', 'impact', 'ding'):
            self.assertNotIn(banned, names)

    def test_every_reveal_lands_in_a_silent_bed(self):
        ducks = self.design['ducks']
        self.assertEqual(len(ducks), len(self.reveals))
        for (start, end), (quiet_from, quiet_to) in zip(self.reveals, ducks):
            self.assertAlmostEqual(quiet_from, start - longedit.DUCK_BEFORE)
            self.assertAlmostEqual(quiet_to, end + longedit.DUCK_AFTER)
        # The suspense bed builds for 10 s before each reveal and stops where the silence starts.
        for build, duck in zip(self.design['builds'], ducks):
            self.assertAlmostEqual(build[1], duck[0])
            self.assertLessEqual(build[1] - build[0], longedit.BUILD_SECONDS)

    def test_booms_on_a_third_of_reveals_at_most_and_one_heartbeat(self):
        events = self.design['events']
        booms = [event['time'] for event, name in zip(events, stems(events)) if name == 'boom']
        self.assertLessEqual(len(booms), len(self.reveals) / 3)
        self.assertEqual(booms, [round(self.reveals[n][1] + longedit.BOOM_DELAY, 3) for n in (1, 4, 7)])
        self.assertEqual(stems(events).count('heartbeat'), 1)
        beat = next(event['time'] for event, name in zip(events, stems(events)) if name == 'heartbeat')
        self.assertTrue(self.reveals[5][0] - 10 < beat < self.reveals[5][0])  # In the best chapter's build.

    def test_the_opening_reveal_gets_only_silence_and_a_swell(self):
        events = self.design['events']
        near = [(name, event['time']) for event, name in zip(events, stems(events))
                if 60 < event['time'] < 80 and name != 'roomtone']
        self.assertEqual(near, [('swell', 74.0 + longedit.OPENING_SWELL)])

    def test_cards_get_a_soft_swell_and_room_tone_never_stops(self):
        events = self.design['events']
        swells = [event['time'] for event, name in zip(events, stems(events)) if name == 'swell']
        for card in (118.0, 220.0, 320.0):
            self.assertIn(card - longedit.SWELL_LEAD, swells)
        tone = [event['time'] for event, name in zip(events, stems(events)) if name == 'roomtone']
        self.assertEqual(tone[0], 0.0)
        self.assertGreaterEqual(tone[-1] + 60.0, 1000.0)  # The fake file is unreadable: 60 s is assumed.
        self.assertIn(('static', 400.0), [(name, event['time']) for event, name in zip(events, stems(events))])

    def test_no_reveals_means_no_ducks_and_missing_effects_are_skipped(self):
        quiet = longedit.sound_design_fear(300.0, [100.0], [], {})
        self.assertEqual(quiet, {'events': [], 'ducks': [], 'builds': []})

    def test_explainer_sound_design_ignores_the_fear_effects(self):
        usual = {name: EFFECTS[name] for name in ('riser', 'impact', 'whoosh', 'pop')}
        arguments = ([0, 60, 120], [60, 120], [30.0, 90.0], [10.0, 70.0])
        self.assertEqual(longedit.sound_design(*arguments, EFFECTS), longedit.sound_design(*arguments, usual))

    def test_the_fear_beds_alternate_dread_and_eerie(self):
        self.assertEqual((longedit.COMPANION['dread'], longedit.COMPANION['eerie']), ('eerie', 'dread'))
        self.assertNotIn(longedit.COMPANION['suspense'], ('dramatic', 'upbeat'))
        self.assertEqual(longedit.COMPANION['chill'], 'inspiring')  # The explainer pairs are kept.


class FearMixTests(unittest.TestCase):
    def test_the_music_dips_but_keeps_playing_around_a_reveal_and_suspense_builds_before_it(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            longedit.write_stereo(work / 'bed.wav', np.full((RATE, 2), 2000, np.int16))
            longedit.write_stereo(work / 'tension.wav', np.full((RATE, 2), 6000, np.int16))
            track = longedit.fear_music_track(work / 'music.wav', 30.0, [(0.0, work / 'bed.wav')],
                                              ducks=[(18.5, 22.8)], builds=[(10.0, 18.5)],
                                              suspense=work / 'tension.wav')
            music = longedit.read_stereo(track['file'])
            value = lambda at: int(music[round(at * RATE)][0])  # noqa: E731
            self.assertEqual(value(5.0), 2000)  # Untouched before the build.
            self.assertGreater(value(17.0), 2000)  # The suspense bed has come in.
            # Owner rule 8: the same bed keeps playing through the reveal, DIP_DB (-16 dB) under its level, never
            # silence. 2000 at -16 dB is about 317.
            dipped = round(2000 * 10 ** (longedit.DIP_DB / 20))
            for at in (18.6, 20.0, 22.7):
                self.assertGreater(value(at), 0, f'The music must not stop at {at} s.')
                self.assertAlmostEqual(value(at), dipped, delta=3)
            self.assertTrue(-18.0 <= longedit.DIP_DB <= -15.0)
            self.assertTrue(dipped < value(23.5) < 2000)  # Coming back slowly.
            self.assertEqual(value(27.0), 2000)
            self.assertLess(abs(track['lufs'] - longedit.bed_loudness([(0.0, work / 'bed.wav')], 30.0)), 0.01)

    def test_bed_loudness_weights_each_bed_by_its_time(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            longedit.write_stereo(work / 'loud.wav', to_int16(drone(8.0)))
            longedit.write_stereo(work / 'soft.wav', to_int16(drone(8.0) * 0.1))
            loud = longedit.bed_loudness([(0.0, work / 'loud.wav')], 60.0)
            soft = longedit.bed_loudness([(0.0, work / 'soft.wav')], 60.0)
            self.assertAlmostEqual(loud - soft, 20.0, delta=0.2)
            mixed = longedit.bed_loudness([(0.0, work / 'loud.wav'), (30.0, work / 'soft.wav')], 60.0)
            self.assertAlmostEqual(mixed, loud - 3.0, delta=0.2)  # Half the time at full power: 3 dB less.

    def test_stereo_loudness_sums_both_sides(self):
        tone = 0.1 * np.sin(2 * np.pi * 997 * np.arange(RATE * 5) / RATE)
        mono = longedit.loudness(tone, RATE)
        self.assertAlmostEqual(longedit.loudness(np.stack([tone, tone], axis=1), RATE), mono + 3.01, delta=0.05)
        # FFmpeg plays a mono voice at -3 dB per side: the same loudness as the mono measure.
        half = tone / np.sqrt(2)
        self.assertAlmostEqual(longedit.loudness(np.stack([half, half], axis=1), RATE), mono, delta=0.05)

    def test_a_60_s_fear_mix_is_minus_14_lufs_with_the_bed_9_lu_under_the_voice(self):
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            ffmpeg('-f', 'lavfi', '-i', 'color=c=black:s=320x180:r=30:d=60', '-c:v', 'libx264', '-preset', 'ultrafast',
                   '-pix_fmt', 'yuv420p', str(work / 'chapter1.mp4'))
            voice = speech_like(60.0)
            write_mono(work / 'narration.wav', voice)
            write_mono(work / 'silence.wav', np.zeros(60 * RATE))
            gain = longedit.VOICE_LUFS - longedit.loudness(voice, RATE)
            longedit.write_stereo(work / 'dread.wav', to_int16(drone(64.0)))
            longedit.write_stereo(work / 'suspense.wav', to_int16(drone(64.0, seed=9, base=55.0)))
            effects = {'roomtone': [work / 'roomtone_1.wav'], 'boom': [work / 'boom_1.wav'],
                       'swell': [work / 'swell_1.wav'], 'heartbeat': [work / 'heartbeat_1.wav']}
            rng = np.random.default_rng(4)
            brown = np.cumsum(rng.standard_normal(60 * RATE))
            brown -= np.convolve(brown, np.ones(4801) / 4801, mode='same')
            longedit.write_stereo(effects['roomtone'][0], to_int16(brown / np.sqrt(np.mean(brown ** 2)) * 10 ** (-45 / 20)))
            t = np.arange(round(1.2 * RATE)) / RATE
            longedit.write_stereo(effects['boom'][0], to_int16(0.8 * np.sin(2 * np.pi * (55 - 10 * t) * t) * np.exp(-3 * t)))
            longedit.write_stereo(effects['swell'][0], to_int16(0.3 * band_noise(2.0, 200, 3000, 5) / 4 * np.linspace(0, 1, 2 * RATE)))
            longedit.write_stereo(effects['heartbeat'][0], to_int16(0.5 * np.sin(2 * np.pi * 55 * t) * np.exp(-12 * (t % 0.28))))
            design = longedit.sound_design_fear(60.0, [], [(30.0, 33.0), (50.0, 52.0)], effects, opening=False, best=1)
            fx = longedit.effects_track(work / 'effects.wav', 60.0, design['events'])
            track = longedit.fear_music_track(work / 'music.wav', 60.0, [(0.0, work / 'dread.wav')],
                                              ducks=design['ducks'], builds=design['builds'],
                                              suspense=work / 'suspense.wav')

            def mix(name, narration, music, gain_db, bed_lufs=None, effects_file=None):
                longedit.assemble(work=work, chapters=['chapter1.mp4'], duration=60.0, narration=narration,
                                  gain_db=gain_db, music=music, effects=effects_file, output=name, genre='fear',
                                  bed_lufs=bed_lufs)
                return decoded(work / name)

            final = mix('final.mp4', 'narration.wav', track['file'], gain, track['lufs'], fx)
            level = longedit.loudness(final, RATE)
            self.assertAlmostEqual(level, -14.0, delta=1.0)
            self.assertLessEqual(float(np.max(np.abs(final))), 10 ** (-1 / 20) + 0.01)  # About -1 dBTP or below.
            # The voice alone, and the bed alone before ducking (silent narration: the sidechain never ducks).
            spoken = longedit.loudness(mix('voice.mp4', 'narration.wav', None, gain), RATE)
            bed = longedit.loudness(mix('bed.mp4', 'silence.wav', work / 'dread.wav', 0.0,
                                        longedit.bed_loudness([(0.0, work / 'dread.wav')], 60.0)), RATE)
            self.assertAlmostEqual(spoken, longedit.VOICE_LUFS, delta=0.5)
            self.assertTrue(8.0 <= spoken - bed <= 11.0, (spoken, bed))
            # Without bed_lufs, assemble measures the music itself and lands in the same place.
            measured = longedit.loudness(mix('bed2.mp4', 'silence.wav', work / 'dread.wav', 0.0), RATE)
            self.assertAlmostEqual(measured, bed, delta=0.3)
        self.assertLess(time.perf_counter() - started, MIX_SECONDS)

    def test_the_fear_mix_command_keeps_the_sidechain_and_leaves_true_peak_room(self):
        commands = []
        with tempfile.TemporaryDirectory() as folder, patch.object(longedit, 'run', lambda command, **_: commands.append(command)):
            longedit.assemble(work=Path(folder), chapters=['chapter1.mp4'], duration=60.0, narration='n.wav', gain_db=0.0,
                              music=Path('m.wav'), genre='fear', bed_lufs=-20.0)
            longedit.assemble(work=Path(folder), chapters=['chapter1.mp4'], duration=60.0, narration='n.wav', gain_db=0.0,
                              music=Path('m.wav'))
        fear, plain = (command[command.index('-filter_complex') + 1] for command in commands)
        # Without the voice's sentence times a fear bed gets the gentle compressor (with them: longedit.speech_duck).
        self.assertIn(longedit.GENTLE_SIDECHAIN, fear)
        self.assertIn('sidechaincompress=threshold=0.04:ratio=4:attack=15:release=400', plain)
        self.assertIn(f'alimiter=limit={longedit.FEAR_LIMIT}', fear)
        wanted = 10 ** ((longedit.VOICE_LUFS - longedit.BED_GAP + 20.0) / 20)
        self.assertIn(f'volume={wanted:.4f}', fear)
        # The style's level really reaches the command: its 7.8 was only used in estimates while every mix went on at 9 (29 December 2026).
        style = editstyle.load('fear')
        gap = soundstyle.mix_options(style)['bed_gap']
        self.assertNotEqual(gap, longedit.BED_GAP)
        told = types.SimpleNamespace(style=style, note=lambda text: None)
        mix = edit_run.Edit.mix.__wrapped__(told, [(0.0, 5.0)]) if hasattr(edit_run.Edit.mix, '__wrapped__') else edit_run.Edit.mix(told, [(0.0, 5.0)])
        with tempfile.TemporaryDirectory() as folder, patch.object(longedit, 'run', lambda command, **_: commands.append(command)), \
                patch.object(longedit, 'measure_mix', lambda path: {'lufs': -14.0, 'true_peak': -1.5, 'ok': True}):
            longedit.assemble_checked(mix=mix, work=Path(folder), chapters=['chapter1.mp4'], duration=60.0, narration='n.wav', gain_db=0.0,
                                      music=Path('m.wav'), genre='fear', bed_lufs=-20.0, speech=[(0.0, 5.0)])
        self.assertIn(f'volume={10 ** ((longedit.VOICE_LUFS - gap + 20.0) / 20):.4f}', commands[-1][commands[-1].index('-filter_complex') + 1])
        # Napoleon fix 8: every genre gets the oversampled true-peak limiter at -1.5 dBFS (0.84).
        self.assertIn('aresample=192000,alimiter=limit=0.84', plain)
        self.assertNotIn('alimiter=limit=0.891', plain)


if __name__ == '__main__':
    unittest.main()
