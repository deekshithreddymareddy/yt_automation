"""The melody of the voice (melody.py): made as large as a person's, and nothing else about the voice changed."""
import unittest

import numpy as np

import melody
import storyvoice

RATE = 24000


def spoken(reach: float, seconds: float = 4.0, base: float = 98.0) -> np.ndarray:
    """A voice-like sound: pulses through two resonances, a melody that swings `reach` semitones, a short stop every second."""
    time = np.arange(int(seconds * RATE)) / RATE
    hertz = base * 2 ** (reach / 2 * np.sin(2 * np.pi * 0.7 * time) / 12)
    phase = np.cumsum(hertz) / RATE
    sound = np.zeros(len(time))
    for harmonic in range(1, 30):
        tone = harmonic * hertz
        level = 1 / (1 + ((tone - 520) / 180) ** 2) + 0.5 / (1 + ((tone - 1500) / 250) ** 2) + 0.05
        sound += level * np.cos(2 * np.pi * harmonic * phase)
    gate = np.clip(np.minimum(time % 1.0, 1.0 - time % 1.0) / 0.02 - 2, 0, 1)
    return (0.25 * sound / np.abs(sound).max() * gate).astype(np.float32)


def bands(sound: np.ndarray) -> np.ndarray:
    power = np.abs(np.fft.rfft(sound)) ** 2
    where = np.fft.rfftfreq(len(sound), 1 / RATE)
    return np.array([10 * np.log10(power[(where >= low) & (where < high)].sum()) for low, high in ((300, 800), (800, 1200), (1200, 1800))])


class Melody(unittest.TestCase):
    def test_the_track_reads_the_melody(self):
        times, hertz = melody.track(spoken(6.0), RATE)
        self.assertGreater((hertz > 0).mean(), 0.6)
        self.assertAlmostEqual(float(np.median(hertz[hertz > 0])), 98, delta=5)
        self.assertAlmostEqual(melody.reach(hertz), 5.7, delta=0.8)

    def test_a_flat_line_gets_a_melody(self):
        flat = spoken(4.0)
        done, what = melody.livelier(flat, RATE)
        self.assertGreater(what['factor'], 1.3)
        before, after = (melody.reach(melody.track(sound, RATE)[1]) for sound in (flat, done))
        self.assertGreater(after, before * 1.25)

    def test_the_words_stay_where_they_are_and_the_voice_stays_itself(self):
        flat = spoken(4.0)
        done, _ = melody.livelier(flat, RATE)
        self.assertEqual(len(done), len(flat))
        self.assertLess(np.abs(bands(done) - bands(flat)).max(), 2.5)
        loud = [np.sqrt((sound[:len(sound) // 1920 * 1920].reshape(-1, 1920) ** 2).mean(1)) for sound in (flat, done)]
        self.assertGreater(np.corrcoef(*loud)[0, 1], 0.95)

    def test_nothing_moved_is_the_same_recording(self):
        flat = spoken(4.0)
        times, hertz = melody.track(flat, RATE)
        same = melody.moved(flat, RATE, times, hertz, np.zeros(len(times)))
        self.assertLess(((same - flat) ** 2).mean(), 0.01 * (flat ** 2).mean())

    def test_a_lively_line_is_left_alone(self):
        lively = spoken(11.0)
        done, what = melody.livelier(lively, RATE)
        self.assertEqual(what['factor'], 1.0)
        self.assertIs(done.dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(done, lively)

    def test_silence_noise_and_a_blip_do_no_harm(self):
        noise = np.random.default_rng(1).normal(0, 0.05, RATE * 2).astype(np.float32)
        for sound in (np.zeros(RATE, np.float32), noise, np.zeros(200, np.float32), np.zeros(0, np.float32)):
            done, _ = melody.livelier(sound, RATE, lift=0.4)
            self.assertEqual(len(done), len(sound))
            self.assertTrue(np.isfinite(done).all())


class Told(unittest.TestCase):
    def test_he_is_flatter_when_he_is_close_and_livelier_when_something_happens(self):
        lines = ['It is a quiet morning at the station and they are in no hurry.', 'And then the engine explodes over the water.',
                 'He never came home.', 'The boat goes on along the coast for an hour.']
        rows = storyvoice.delivery(lines, [0.4, 0.4, 0.4, 0.4])
        self.assertGreater(rows[1]['reach'], rows[0]['reach'])
        self.assertLess(rows[2]['reach'], rows[0]['reach'])

    def test_a_finished_line_is_as_long_as_the_recording(self):
        sound = spoken(4.0)
        take = storyvoice.Take('He walks to the door and he waits there for a while.', sound, [{'word': 'He', 'start': 0.1, 'end': 3.8, 'sure': 1.0}], 1)
        take.pace = None
        out, _ = take.finished(None, {'gain': 0.0, 'pitch': 0.4, 'tempo': 1.0, 'reach': 7.8})
        self.assertEqual(len(out), len(sound))


def said(line: str, stops: dict[str, float], word: float = 0.3) -> tuple[np.ndarray, list[dict]]:
    """A made-up recording: a tone for every word, a quiet of so many seconds after the words named in `stops`."""
    pieces, heard, clock = [], [], 0.0
    time = np.arange(int(word * RATE)) / RATE
    tone = (0.2 * np.sin(2 * np.pi * 110 * time) + 0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    for token in line.split():
        heard.append({'word': token, 'start': clock, 'end': clock + word, 'sure': 1.0})
        quiet = stops.get(token, 0.0)
        pieces += [tone, np.zeros(int(quiet * RATE), np.float32)]
        clock += word + quiet
    return np.concatenate(pieces), heard


class Flow(unittest.TestCase):
    def test_a_comma_soon_after_the_start_is_talked_through(self):
        line = 'It is dry, flat, open desert and nothing else is there tonight.'
        sound, heard = said(line, {'dry,': 0.4, 'flat,': 0.4})
        self.assertEqual(len(storyvoice.quiets(sound)), 2)
        done, words = storyvoice.flowing(sound, line, heard)
        self.assertEqual(len(storyvoice.quiets(done)), 0)
        self.assertAlmostEqual(len(sound) - len(done), 0.53 * RATE, delta=0.06 * RATE)
        self.assertAlmostEqual(words[-1]['end'], len(done) / RATE, delta=0.05)
        self.assertEqual([word['word'] for word in words], line.split())

    def test_a_comma_after_a_long_run_keeps_its_stop(self):
        line = 'They walk the whole night through the cold sand without a word, and the sun comes up.'
        sound, heard = said(line, {'word,': 0.4})
        done, _ = storyvoice.flowing(sound, line, heard)
        self.assertEqual(len(done), len(sound))

    def test_a_full_stop_inside_a_line_and_a_planned_silence_stay(self):
        for line, stops in (('He waits. Nobody comes back to him that night.', {'waits.': 0.6}),
                            ('He opens it... and there is nothing in there.', {'it...': 0.9})):
            sound, heard = said(line, stops)
            done, words = storyvoice.flowing(sound, line, heard)
            self.assertEqual(len(done), len(sound), line)
            self.assertEqual(words, heard)

    def test_without_heard_words_nothing_is_cut(self):
        sound, _ = said('It is dry, flat, open desert.', {'dry,': 0.4})
        self.assertIs(storyvoice.flowing(sound, 'It is dry, flat, open desert.', [])[0], sound)

    def test_the_time_won_goes_to_the_words(self):
        line = 'It is dry, flat, open desert and nothing else is there tonight.'
        sound, heard = said(line, {'dry,': 0.3, 'flat,': 0.3})
        take = storyvoice.Take(line, sound, heard, 1)
        take.pace = None
        out, times = take.finished(None, {'gain': 0.0, 'pitch': 0.0, 'tempo': 1.0})
        self.assertGreater(len(out), len(storyvoice.flowing(sound, line, heard)[0]))
        self.assertLessEqual(len(out), len(sound) * 1.01)
        self.assertAlmostEqual(times.spans[-1][2], len(out) / RATE, delta=0.08)


if __name__ == '__main__':
    unittest.main()
