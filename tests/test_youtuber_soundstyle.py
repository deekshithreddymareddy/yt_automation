"""The sound of the edit (youtuber/soundstyle.py, hooks H5, H6, H12, H13). Offline: no network, no GPU, no Claude.

The style here is edit_style.json resolved the way EDIT_HOOKS.md H0 says. Every function is also checked with style=None:
it must hand back what it got, or what the project does today.
"""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import longedit
import sounds
from youtuber import budget
from youtuber import soundstyle as snd
from youtuber.editstyle import load

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / 'outputs' / 'voice_test' / 'A_kokoro_now.wav'
RATE = 48000


def merged(base, over):
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for key, value in over.items():
            out[key] = merged(base[key], value) if key in base else value
        return out
    return over


def style_of(genre='true_crime'):
    data = json.loads((ROOT / 'youtuber' / 'edit_style.json').read_text(encoding='utf-8'))
    row = data['genres'][genre]
    return merged(merged(data['defaults'], data['parents'].get(row['parent'], {})), row)


STYLE = style_of()


def bursts(seconds=30.0, spans=((1, 6), (6.5, 12), (12.3, 18), (20.2, 28)), rate=RATE):
    """A stand-in voice: a tone with syllables, only inside the spans."""
    t = np.arange(round(seconds * rate)) / rate
    on = sum(((t >= a) & (t < b)).astype(float) for a, b in spans)
    tone = np.sin(2 * np.pi * 180 * t) * 0.5 + np.sin(2 * np.pi * 900 * t) * 0.3 + np.sin(2 * np.pi * 2600 * t) * 0.1
    return (tone * on * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)) * 0.3).astype(np.float32), spans


class Pauses(unittest.TestCase):
    CALM = ['The tent stood on a bare slope above the trees.', 'One of the searchers walked over and pulled at the canvas.',
            'It was frozen stiff.', 'And it was empty.', 'Nobody had touched the food laid out inside the tent.',
            'The boots were lined up along one wall, side by side.', 'But the front was still buttoned shut that night.',
            'Somebody had cut the side wall open with a knife.']

    def chapter(self):
        return [{'lines': self.CALM, 'beat': 'calm'},
                {'lines': ['They went down the hill together.', 'He was barefoot.', 'Nobody ran at any point down there.'],
                 'beat': 'tension'},
                {'lines': ['The searchers looked at the cut again.', 'It was made from inside.'], 'beat': 'reveal', 'chill': 1},
                {'lines': ['That changes the whole story.', 'So where did they go?'], 'beat': 'calm'}]

    def today(self):
        return [0.3] * 7 + [0.7] + [0.45, 0.45, 0.7] + [0.45, 1.5] + [0.3, 0.7]

    def pauses(self, seed='run', **more):
        return snd.chapter_pauses(self.chapter(), self.today(), STYLE, seed=seed, **more)

    def test_no_style_changes_nothing(self):
        self.assertEqual(snd.chapter_pauses(self.chapter(), self.today()), self.today())
        self.assertEqual(snd.voice_speed(0.93), 0.93)
        self.assertEqual(snd.inner_pause(0.7, 'And then... nothing.'), 0.7)

    def test_same_run_same_pauses(self):
        self.assertEqual(self.pauses(), self.pauses())
        self.assertNotEqual(self.pauses(), self.pauses(seed='another'))

    def test_pauses_follow_the_meaning(self):
        for seed in map(str, range(30)):
            out = self.pauses(seed)
            self.assertEqual(len(out), 15)
            self.assertTrue(0.18 <= out[1] <= 0.30 and 0.18 <= out[2] <= 0.30, out)  # Short, then 'And'.
            self.assertTrue(0.45 <= out[4] <= 0.75, out)
            self.assertTrue(0.70 <= out[7] <= 1.0, out)
            for value in out[8:10]:  # 'He was barefoot.' is short, but a build is never hurried.
                self.assertTrue(0.55 <= value <= 0.85, out)
            self.assertGreaterEqual(out[11], 0.45)  # The line before a payoff.
            self.assertTrue(1.1 <= out[12] <= 1.8, out)  # Replaced, not added to today's 1.5.
            self.assertGreaterEqual(out[14], 0.7)

    def test_payoff_kinds(self):
        self.assertTrue(1.7 <= self.pauses(beats=[{'n': 1, 'strongest': True}])[12] <= 2.6)
        self.assertEqual(self.pauses(reveals={1: {'pause': 1.33}})[12], 1.33)
        self.assertLessEqual(self.pauses(reveals={1: {'pause': None}})[12], 1.0)
        rows = budget.treat_reveals([{'at': 60, 'strongest': True}], 10, load('true_crime'), seed='run')  # A list, as it comes.
        self.assertEqual(self.pauses(beats=[{'n': 1, 'strongest': True}], reveals=rows)[12], rows[0]['pause'])

    def test_edges(self):
        self.assertEqual(snd.chapter_pauses([], [], STYLE), [])
        for seed in map(str, range(40)):  # The last pause holds the 0.6 s card swell and its air whole.
            self.assertGreaterEqual(self.pauses(seed)[-1], 0.6 + 2 * longedit.EFFECT_GAP)
        chapter = [{'lines': ['And then...', 'the whole search party went quiet at once out there.', 'Nobody spoke.'], 'beat': 'tension'}]
        self.assertGreaterEqual(snd.chapter_pauses(chapter, [1.05, 0.45, 0.7], STYLE, seed='run')[0], 0.99)

    def test_a_longer_story_pause_is_kept_once(self):
        today = self.today()
        today[9], today[14] = 1.05, 1.2  # After a burst of short lines in a build; before a card.
        out = snd.chapter_pauses(self.chapter(), today, STYLE, seed='run')
        self.assertTrue(0.99 <= out[9] <= 1.11, out)
        self.assertTrue(1.2 <= out[14] <= 1.38, out)

    def test_not_a_metronome(self):
        out = [value for seed in 'abcdefgh' for value in self.pauses(seed)]
        stats = snd.pause_stats(out)
        self.assertLessEqual(stats['top3'], 0.6)
        self.assertGreater(snd.pause_stats([0.45, 0.65, 0.9] * 20 + [1.5])['top3'], 0.9)

    def test_speed_is_absolute(self):
        self.assertEqual(snd.voice_speed(0.89, STYLE), 0.89)  # Already slow: not slowed twice.
        self.assertEqual(snd.voice_speed(0.93, STYLE), 0.90)
        self.assertEqual(snd.voice_speed(1.0, load('explainer')), 1.0)  # Its scripts are written for that speed.

    def test_wrong_length(self):
        with self.assertRaises(ValueError):
            snd.chapter_pauses(self.chapter(), [0.3], STYLE)


class Music(unittest.TestCase):
    SPEECH = [(1.0, 5.0), (5.4, 9.0), (11.0, 14.0)]

    def test_no_style_is_todays_mix(self):
        self.assertEqual(snd.mix_options(None), {})
        self.assertEqual(snd.speech_duck(self.SPEECH), longedit.speech_duck(self.SPEECH))
        self.assertEqual(snd.style_dips([(1, 2, -18.0), (3, 4)]), [(1, 2, -18.0), (3, 4)])
        self.assertEqual(snd.style_builds([(1, 9, 6.0)]), [(1, 9, 6.0)])
        self.assertEqual(snd.master_step(-15.8, -15.4), 1.4)
        self.assertEqual(snd.phone_bed('x.wav', 'nowhere'), 'x.wav')
        self.assertEqual(snd.fresh_bed('cold', 'x.wav', 'run', 'nowhere'), 'x.wav')

    def test_duck_numbers(self):
        text = snd.speech_duck(self.SPEECH, STYLE)
        self.assertIn('pow(10,-0.2000*', text)
        self.assertEqual(text.count('clip((t-'), 2)  # 0.4 s keeps the duck down, 2 s lets the bed come up.
        self.assertIn('/0.3+1', text)
        options = snd.mix_options(STYLE)
        self.assertEqual(snd.mix_options(style_of('history'))['dip_db'], -6.0)  # Inside the genre's own range.
        self.assertGreater(options['duck']['join'], options['duck']['down'] + options['duck']['up'])

    def test_dips_are_shallow_and_keep_their_order(self):
        dips = snd.style_dips([(1, 5, -15.0), (9, 12, -18.0), (20, 25), (30, 31, -7.0)], STYLE)
        self.assertEqual([dip[2] for dip in dips], [-6.0, -9.0, -8.0, -7.0])
        self.assertEqual(snd.style_dips(dips, STYLE), dips)  # Twice is once.

    def test_the_musics_own_quiet_moments_are_lifted_and_nothing_else_is(self):
        """A bar of rest in the music fell in a pause of the voice: on a phone the music seemed to stop."""
        t = np.arange(40 * RATE) / RATE
        tone, bass = np.sin(2 * math.pi * 500 * t), np.sin(2 * math.pi * 45 * t)
        size = np.full(len(t), 0.1)
        size[10 * RATE:13 * RATE] = 0.02  # 14 dB down.
        size[20 * RATE:23 * RATE] = 0.2  # A swell.
        sound = tone * size
        sound[30 * RATE:33 * RATE] = 0.1 * bass[30 * RATE:33 * RATE]  # As loud as ever, but a phone plays little of it.
        before = np.repeat((sound * 32767).astype(np.int16)[:, None], 2, axis=1)
        after = longedit.fill_lulls(before.copy(), RATE)
        level = lambda frames, a, b: snd.level_db(frames[:, 0].astype(np.float64) / 32768, a, b)  # noqa: E731
        change = lambda a, b: level(after, a, b) - level(before, a, b)  # noqa: E731
        self.assertGreater(change(10.5, 12.5), 7.0)
        self.assertLess(level(after, 10.5, 12.5), level(before, 5, 8) - 3.0)  # Still the quieter moment it was.
        for quiet in ((2, 8), (20.5, 22.5), (36, 39)):
            self.assertAlmostEqual(change(*quiet), 0.0, delta=0.2)
        self.assertLess(change(30.5, 32.5), 1.6)  # Not louder than usual for someone with headphones.
        flat = np.zeros((40 * RATE, 2), dtype=np.int16)
        self.assertEqual(int(np.abs(longedit.fill_lulls(flat, RATE)).max()), 0)

    def test_safe_dips(self):
        """A dip in a short pause, where the duck stays on too, is raised to what a phone can still play."""
        t = np.arange(40 * RATE) / RATE
        bed = np.sin(2 * np.pi * 70 * t) * 0.3 + np.sin(2 * np.pi * 400 * t) * 0.05
        flat = np.stack([bed, bed], axis=1)
        speech = [(1.0, 10.0), (11.2, 20.0), (22.2, 38.0)]
        dips = [(8.5, 16.0, -9.0), (18.5, 21.0, -6.0)]
        out = np.round(flat * 32767).astype(np.int16)
        longedit._shape_music(out, dips, [])
        level = longedit.loudness(flat, RATE)
        safe = snd.safe_dips(out / 32768, dips, speech, STYLE, level)
        self.assertGreater(safe[0][2], -8.5)
        self.assertLessEqual(safe[0][2], snd.DIP_LEAST)
        self.assertEqual(safe[1], dips[1])  # 2.2 s: the bed comes up, the dip is fine as it is.
        self.assertEqual(snd.safe_dips(out / 32768, dips, speech), dips)
        self.assertEqual(snd.safe_dips(out / 32768, dips, [], STYLE, level), dips)

    def test_the_floor_is_heard_in_mono(self):
        t = np.arange(4 * RATE) / RATE
        side = np.sin(2 * np.pi * 500 * t) * 0.1
        wide = np.stack([side, -side], axis=1).astype(np.float32)  # Gone on one speaker.
        self.assertFalse(snd.pause_floor(wide, [(0, 1), (3, 4)])[0]['ok'])
        both = np.stack([side, side], axis=1).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            file = snd._write_wav(Path(folder) / 'both.wav', both)
            self.assertAlmostEqual(snd.pause_floor(file, [(0, 1), (3, 4)])[0]['db'],
                                   snd.pause_floor(both, [(0, 1), (3, 4)])[0]['db'], delta=0.3)

    def test_the_build_stays_off_the_voice(self):
        self.assertEqual(snd.style_builds([(1, 9, 5.0), (20, 30, 2.0)], STYLE), [(1, 9, 3.0), (20, 30, 2.0)])

    def test_master_step(self):
        self.assertEqual(snd.master_step(-14.3, -14.1, STYLE), 0.0)
        self.assertTrue(1.2 <= snd.master_step(-15.2, -15.1, STYLE) <= 1.4)
        self.assertEqual(snd.master_step(-13.0, -9.0, STYLE), -5.0)  # Squashed by the limiter: down by the premix.

    def test_gap_and_phone_floor(self):
        """The bed as assemble makes it (9 LU, then the duck) sits 12-14 LU under the voice, and a dip is no dropout."""
        voice, spans = bursts()
        voice = np.stack([voice, voice], axis=1)
        voice *= 10 ** ((-14.5 - longedit.loudness(voice, RATE)) / 20)
        bed = sounds.dread(30.0, np.random.default_rng(3))
        bed *= 10 ** ((-23.5 - longedit.loudness(bed, RATE)) / 20)
        out = np.round(np.clip(bed, -1, 1) * 32767).astype(np.int16)
        flat = out.copy()
        longedit._shape_music(out, snd.style_dips([(16.5, 23.0, -18.0)], STYLE), [])
        depth = snd.level_db(out / 32768, 18.2, 20) - snd.level_db(flat / 32768, 18.2, 20)
        self.assertAlmostEqual(depth, -9.0, delta=0.2)
        t = np.arange(len(out)) / RATE
        duck = np.zeros(len(t))
        settings = snd.mix_options(STYLE)['duck']
        for start, end in longedit.duck_spans(spans, settings['join']):
            duck += np.clip((t - start) / settings['down'] + 1, 0, 1) * np.clip((end - t) / settings['up'] + 1, 0, 1)
        gain = 10 ** (-settings['depth'] * duck / 20)[:, None]
        self.assertTrue(12 <= snd.heard_gap(voice, flat / 32768 * gain, spans) <= 14.5)
        mix = voice + out / 32768 * gain
        rows = snd.pause_floor(mix.astype(np.float32), spans, style=STYLE)
        self.assertEqual([row['start'] for row in rows], [6.0, 18.0, 28.0])
        self.assertTrue(all(row['ok'] for row in rows), rows)
        self.assertFalse(longedit.silent_spans(out))
        mix[round(18 * RATE):round(20.2 * RATE)] = 0
        self.assertFalse(snd.pause_floor(mix.astype(np.float32), spans, style=STYLE)[1]['ok'])

    def test_phone_bed(self):
        with tempfile.TemporaryDirectory() as folder:
            t = np.arange(RATE * 8) / RATE
            dull = np.sin(2 * np.pi * 80 * t) * 0.3 + np.sin(2 * np.pi * 400 * t) * 0.12
            source = snd._write_wav(Path(folder) / 'dull.wav', np.stack([dull, dull], axis=1))
            made = snd.phone_bed(source, folder, STYLE)
            self.assertNotEqual(made, source)
            before, after = snd._read_wav(source)[0], snd._read_wav(made)[0]
            self.assertGreaterEqual(snd._band_share(after, 200, 1500), 0.35)
            self.assertAlmostEqual(longedit.loudness(before, RATE), longedit.loudness(after, RATE), delta=0.2)
            self.assertEqual(len(before), len(after))
            self.assertLess(float(np.abs(after[0] - after[-1]).max()), 0.05)  # It still loops.
            self.assertEqual(snd.phone_bed(made, folder, STYLE), made)
            self.assertEqual(snd.phone_bed((source, 2.5), folder, STYLE), (made, 2.5))  # A music bank bed and its loop point.
            pair = (made, None)
            self.assertIs(snd.phone_bed(pair, folder, STYLE), pair)

    def test_fresh_bed_only_replaces_our_own(self):
        with tempfile.TemporaryDirectory() as folder:
            own = Path(folder) / 'assets' / 'music' / 'cold' / 'mine.wav'
            self.assertEqual(snd.fresh_bed('cold', own, 'run', folder, STYLE), own)
            ours = Path(folder) / 'generated' / 'music' / 'case_file.wav'
            one, two = (snd.fresh_bed('case_file', ours, run, folder, STYLE) for run in ('run1', 'run2'))
            self.assertNotEqual(one, two)
            self.assertEqual(one, snd.fresh_bed('case_file', ours, 'run1', folder, STYLE))
            self.assertAlmostEqual(longedit.loudness(snd._read_wav(one)[0], RATE), longedit.BED_LOUDNESS, delta=1.0)


class Voice(unittest.TestCase):
    def test_no_style(self):
        self.assertEqual(snd.voice_filters(None), '')
        self.assertIsNone(snd.process_voice('missing.wav', 'missing.wav'))
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            snd.process_voice(snd._write_wav(Path(folder) / 'empty.wav', np.zeros(0), 24000), Path(folder) / 'x.wav', STYLE)
        audio = np.ones(10, dtype=np.float32)
        self.assertIs(snd.add_room(audio, 24000), audio)

    def test_only_what_the_voice_needs(self):
        bright = {'mud': 88.0, 'body': 90.0, 'presence': 81.0, 'sibilance': 76.0}
        text = snd.voice_filters(STYLE, bright)
        self.assertEqual([part.split('=')[0] for part in text.split(',')], ['highpass', 'acompressor'])
        dull = {'mud': 94.0, 'body': 90.0, 'presence': 70.0, 'sibilance': 69.0}
        text = snd.voice_filters(STYLE, dull, payoffs=[(2, 4)])
        for part in ('f=300', 'deesser', "f=3500:t=q:w=1:g=1.5:enable='not(between(t,2.000,4.000))'"):
            self.assertIn(part, text)

    def test_room(self):
        click = np.zeros(4800, dtype=np.float32)
        click[100] = 1.0
        out = snd.add_room(click, 24000, STYLE)
        self.assertEqual((len(out), out[100]), (4800, 1.0))
        self.assertAlmostEqual(float(out[100 + 264 - 1:100 + 264 + 2].sum()), 0.10, places=4)
        self.assertEqual(float(np.abs(out[100 + 720:]).max()), 0.0)  # No tail after 30 ms.
        dry = snd.add_room(click, 24000, STYLE, payoffs=[(0.0, 0.19)])
        self.assertLess(float(np.abs(dry[101:]).max()), 1e-3)

    @unittest.skipUnless(VOICE.is_file(), 'the voice test file is not here')
    def test_the_chain_on_the_real_voice(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'narration.wav'
            report = snd.process_voice(VOICE, target, STYLE, payoffs=[(14.6, 19.5)])
            before, rate = snd._read_wav(VOICE)
            after, new_rate = snd._read_wav(target)
            self.assertEqual((len(before), rate), (len(after), new_rate))
            self.assertAlmostEqual(longedit.loudness(after[:, 0], rate), report['lufs'], delta=0.1)
            self.assertLess(report['crest'], report['crest_before'] - 1.5)
            self.assertLess(float(np.abs(after).max()), 0.9)
            # In time: the two waveforms line up without a shift.
            a, b = before[:rate * 5, 0], after[:rate * 5, 0]
            at = [float(np.dot(a[500:-500], b[500 + lag:len(b) - 500 + lag])) for lag in range(-40, 41)]
            self.assertLessEqual(abs(int(np.argmax(at)) - 40), 2)


class PictureSounds(unittest.TestCase):
    def kind(self, line, picture='', kind=''):
        found = snd.ambience_for(line, picture, kind, STYLE)
        return found and found[0]

    def test_words(self):
        for want, line, picture in (
                ('wind', 'It was minus thirty, in a storm.', ''), ('wind', 'They left.', 'blizzard, snow, mountain'),
                ('fire', 'They sat down.', 'a camp fire in a snowy forest at night'), ('train', 'They reached Ivdel by train.', ''),
                ('rain', 'Nobody came.', 'heavy rain on a window'), ('sea', '', 'waves breaking on rocks'),
                ('forest_night', '', 'a pine forest at night'), ('wind', '', 'a snowy mountain slope'),
                (None, 'He was trained to train others.', ''), (None, 'It was nine o\'clock.', ''),
                (None, 'There was no wind that night.', ''), (None, 'These were the remains of a small fire.', ''),
                (None, 'Radio waves carried the call.', ''), (None, 'The police opened fire.', ''),
                (None, 'A winding road led there.', ''), (None, 'The searchers looked again.', 'a searcher with a map'),
                ('room', 'The storm hit that night.', 'an investigator in his office')):
            self.assertEqual(self.kind(line, picture), want, (line, picture))
        self.assertEqual(self.kind('A storm.', 'blizzard', 'map'), None)
        self.assertEqual(self.kind('A storm.', '', 'document'), 'paper')
        self.assertIsNone(snd.ambience_for('A storm.', 'blizzard'))
        self.assertIsNone(snd.ambience_for('The rain fell.', '', '', style_of('true_crime') | {'sound': {'sfx': {'ambience': {'kinds': ['wind']}}}}))

    def test_only_what_really_sounds(self):
        for line in ('A fire took the north wing in 1962.', 'There was no evidence of a storm.', 'The storm had not started yet.',
                     'Why would nine hikers leave their boots behind in a storm?', 'The clock in the photo had stopped.',
                     'The storms were only the official reason.', 'The camp fire was cold.', 'They missed the train.',
                     'The forest offered shelter from the wind.', 'A sea of people filled the square.'):
            self.assertIsNone(self.kind(line), line)
        for want, line in (('wind', 'Wind scours it bare.'), ('train', 'The group boarded a train.'), ('sea', 'They vanished at sea.'),
                           ('fire', 'He found it empty, with the fire still lit.'), ('crowd', 'A crowd gathered outside.')):
            self.assertEqual(self.kind(line), want, line)
        plain = load('explainer')  # Figures of speech: there only the picture counts.
        self.assertIsNone(snd.ambience_for('The bank was caught in a storm.', 'an office tower at noon', '', plain))
        self.assertEqual(snd.ambience_for('The bank failed.', 'storm over a city', '', plain), ('wind', True))
        for picture in ('solar wind and the Earth', 'gravitational waves', 'fire station at night', 'an atomic clock', 'sea of clouds'):
            self.assertIsNone(self.kind('', picture), picture)

    SHOTS = [{'start': 0, 'end': 4, 'say': 'A storm was coming.', 'about': ''}, {'start': 4, 'end': 5, 'say': 'He waited.', 'about': ''},
             {'start': 5, 'end': 11, 'say': 'So did they.', 'about': 'blizzard'}, {'start': 20, 'end': 21, 'say': 'Rain.', 'about': ''},
             {'start': 30, 'end': 36, 'say': 'The file.', 'kind': 'document'}, {'start': 40, 'end': 50, 'about': 'a campfire'}]

    def test_rows(self):
        self.assertEqual(snd.ambience_rows(self.SHOTS), [])
        rows = snd.ambience_rows(self.SHOTS, STYLE, seed='run')
        self.assertEqual([row['kind'] for row in rows], ['wind', 'paper', 'fire'])  # One storm; one second of rain is a blip.
        fire = rows[2]
        self.assertTrue(6 / 30 - 0.001 <= 40 - fire['start'] <= 12 / 30 + 0.001 and 0.199 <= fire['end'] - 50 <= 0.501)
        self.assertTrue(all(15 <= row['under'] <= 20 for row in rows))
        self.assertEqual(rows, snd.ambience_rows(self.SHOTS, STYLE, seed='run'))
        cut = snd.ambience_rows(self.SHOTS, STYLE, seed='run', quiet=[(43, 46)])
        self.assertEqual([(row['start'], row['end']) for row in cut if row['kind'] == 'fire'],
                         [(fire['start'], 43.0), (46.0, fire['end'])])

    def test_mix_in(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'effects.wav'
            self.assertIsNone(snd.add_ambience(path, 20, [], folder))
            t = np.arange(RATE * 20) / RATE
            old = np.round(np.stack([np.sin(2 * np.pi * 100 * t) * 300] * 2, axis=1)).astype(np.int16)
            longedit.write_stereo(path, old)
            row = {'kind': 'wind', 'start': 5.0, 'end': 15.0, 'fade_in': 0.5, 'fade_out': 0.5, 'under': 17.0}
            snd.add_ambience(path, 20, [row], folder, STYLE, seed='run')
            new = longedit.read_stereo(path)
            self.assertTrue(np.array_equal(new[:RATE * 5 - 10], old[:RATE * 5 - 10]))
            self.assertTrue(np.array_equal(new[RATE * 15 + 10:], old[RATE * 15 + 10:]))
            added = (new[RATE * 5:RATE * 15].astype(float) - old[RATE * 5:RATE * 15]) / 32768
            self.assertAlmostEqual(longedit.loudness(added, RATE), -31.5, delta=0.7)
            self.assertLess(float(np.abs(added[:48]).max()), 0.002)  # Faded in, no click.
            for seed in 'abc':  # Whatever part of the loop it gets, a wave or a lull: 15-20 LU under the voice.
                path.unlink()
                snd.add_ambience(path, 20, [{**row, 'kind': 'forest_night'}], folder, STYLE, seed=seed)
                made = longedit.read_stereo(path)[RATE * 5:RATE * 15] / 32768
                self.assertAlmostEqual(-14.5 - longedit.loudness(made, RATE), 17.0, delta=1.0)

    def test_made_sounds(self):
        for kind in ('rain', 'fire', 'train', 'sea', 'clock', 'room', 'forest_night'):
            audio = snd._made(kind, 8.0, 5)
            self.assertEqual(audio.shape, (8 * RATE, 2), kind)
            step = float(np.percentile(np.abs(np.diff(audio, axis=0)), 99.9))
            self.assertLessEqual(float(np.abs(audio[0] - audio[-1]).max()), step * 1.5 + 1e-6, kind)
            self.assertTrue(np.isfinite(audio).all())
        tone = snd.roomtone(10.0, 3, STYLE)
        self.assertAlmostEqual(snd.level_db(tone, 0, 10), -58, delta=1)
        self.assertGreater(snd._band_share(tone, 200, 24000), 0.7)
        self.assertTrue(np.array_equal(snd.roomtone(2.0, 29), sounds.roomtone(2.0, 29)))
        boom = snd.boom(3, STYLE)
        loss = snd.level_db(boom, 0, 0.8) - snd.level_db(snd.highpass(boom, 200), 0, 0.8)
        self.assertLess(loss, 9.6)  # At least a third of its level on a phone.
        self.assertGreater(int(np.argmax(np.abs(boom[:, 0]) > 0.9 * np.abs(boom[:, 0]).max())), 0.03 * RATE)
        self.assertTrue(np.array_equal(snd.boom(17), sounds.boom()))
        beat = snd.heartbeat(STYLE)
        self.assertLess(snd.level_db(beat, 0, 2) - snd.level_db(snd.highpass(beat, 200), 0, 2), 10.5)  # Was 18.
        self.assertLess(float(np.abs(beat[:round(0.01 * RATE)]).max()), 0.3)  # It swells in, it does not strike.
        self.assertTrue(np.array_equal(snd.heartbeat(), sounds.heartbeat()))
        self.assertTrue(np.array_equal(snd.static(), sounds.static()))
        self.assertLess(float(np.abs(snd.static(STYLE)[:240]).max()), 0.05)


class RealSounds(unittest.TestCase):
    def test_the_recordings_take_turns_between_videos_and_stay_in_one(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('sea-1', 'sea-2', 'sea-3', 'horses-1'):
                (Path(folder) / f'{name}.wav').write_bytes(b'x')
            first = [snd.real_sounds(seed, folder)['sea'][0].name for seed in 'abcdefghij']
            self.assertGreater(len(set(first)), 1)
            self.assertEqual(snd.real_sounds('a', folder), snd.real_sounds('a', folder))
            self.assertEqual(snd.ambience_file('sea', folder, snd.real_sounds('a', folder)).parent, Path(folder))
            self.assertEqual(snd.real_sounds('a', Path(folder) / 'none'), {})

    def test_a_storm_at_sea_is_wind_and_waves(self):
        shot = {'start': 10.0, 'end': 18.0, 'say': '', 'kind': 'stock'}
        kinds = lambda about: sorted(row['kind'] for row in snd.ambience_rows([{**shot, 'about': about}], load('unsolved_mystery')))  # noqa: E731
        self.assertEqual(kinds('a violent storm at sea, huge waves'), ['sea', 'wind'])
        self.assertEqual(kinds('a storm over a small town'), ['wind'])
        self.assertEqual(kinds('horses pulling a cart through a village street'), ['horses'])

    def test_every_recording_here_is_a_clean_loop(self):
        for files in snd.real_sounds().values():
            for file in files:
                audio, rate = snd._read_wav(file)
                with self.subTest(file=file.name):
                    self.assertEqual((rate, audio.shape[1]), (snd.RATE, 2))
                    self.assertGreaterEqual(len(audio), 6 * rate)
                    self.assertLess(float(np.abs(audio).max()), 10 ** (-11.9 / 20))
                    joined = np.concatenate([audio[-rate // 2:], audio[:rate // 2]])[:, 0]  # Across the join, no click.
                    steps = np.abs(np.diff(joined))
                    self.assertLess(float(steps[rate // 2 - 3:rate // 2 + 2].max()), 0.02 + 3 * float(np.percentile(steps, 99.5)))


class Accents(unittest.TestCase):
    def event(self, name, at, gain=0.3, **more):
        return {'file': self.files[name], 'time': at, 'gain': gain, **more}

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.files = {}
        for name, make in (('swell', sounds.swell), ('boom', sounds.boom), ('whoosh', sounds.whoosh), ('roomtone', lambda: np.zeros((RATE, 2)))):
            self.files[name] = snd._write_wav(Path(self.folder.name) / f'{name}_1.wav', make())

    def test_rules(self):
        events = [self.event('roomtone', 0), self.event('swell', 98.0, skip=1.1, length=0.9), self.event('boom', 200.0, 0.5),
                  self.event('boom', 230.0), self.event('swell', 202.0), self.event('whoosh', 250.0), self.event('boom', 300.0),
                  self.event('boom', 400.0)]
        self.assertEqual(snd.style_events(events, 600), (events, {}))
        out, report = snd.style_events(events, 600, STYLE, cards=[99.0], folder=self.folder.name, quiet=[400.5], seed='run')
        kinds = [(snd._kind(event), event['time']) for event in out]
        self.assertEqual(kinds, [('roomtone', 0), ('cardswell', 98.3), ('boom', 200.0), ('boom', 300.0)])
        self.assertEqual(round(98.3 + longedit.sound_seconds(out[1]['file']), 2), 98.9)  # It ends where the old one did.
        self.assertEqual(report['accents'], 3)
        self.assertTrue(all(Path(event['file']).is_file() for event in out))

    def test_the_cap_keeps_the_strongest(self):
        events = [self.event('swell', 10.0), self.event('boom', 40.0, 0.5)]
        out, _ = snd.style_events(events, 60, STYLE, seed='run')
        self.assertEqual([event['time'] for event in out], [40.0])

    def test_pack(self):
        effects = {'boom': [Path('assets/generated/sfx/boom_1.wav')], 'roomtone': [Path('mine/roomtone.wav')],
                   'heartbeat': [Path('assets/generated/sfx/heartbeat_1.wav')], 'static': [Path('mine/static.wav')]}
        self.assertIs(snd.fear_effects(effects, self.folder.name), effects)
        out = snd.fear_effects(effects, self.folder.name, STYLE, 'run')
        self.assertEqual(longedit.effect_name({'file': out['boom'][0]}), 'boom')
        self.assertEqual(longedit.effect_name({'file': out['heartbeat'][0]}), 'heartbeat')
        self.assertTrue(out['heartbeat'][0].is_file())
        self.assertEqual(out['static'], effects['static'])
        self.assertEqual(out['roomtone'], effects['roomtone'])  # The owner's own file stays.
        out = snd.fear_effects({}, self.folder.name, STYLE, 'run')
        self.assertIn(longedit.effect_name({'file': out['roomtone'][0]}), longedit.AMBIENT)  # Never cut at a pause.


if __name__ == '__main__':
    unittest.main()
