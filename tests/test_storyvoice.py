"""The open story voice: what is said in one breath, what counts as a wrong word, when a line is recorded again, word times."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import autopilot  # noqa: E402
import storyvoice  # noqa: E402
import voice  # noqa: E402
from storyvoice import Take, breaths, cut_apart, match, plain, wrong_words  # noqa: E402

RATE = voice.SAMPLE_RATE
WORD, GAP, STOP = 0.29, 0.05, 0.3  # Seconds of a pretend word, between words, and after a sentence.


def speak(text: str, word: float = WORD) -> tuple[np.ndarray, list[dict]]:
    """A pretend recording: a tone for every word, quiet between sentences. And what a perfect listener hears in it."""
    pieces, words, at = [np.zeros(round(0.05 * RATE), np.float32)], [], 0.05
    for token in text.split():
        tone = 0.3 * np.sin(np.arange(round(word * RATE)) * 0.05).astype(np.float32)
        after = STOP if token[-1] in '.!?' else GAP
        pieces += [tone, np.zeros(round(after * RATE), np.float32)]
        words.append({'word': token, 'start': round(at, 3), 'end': round(at + word, 3), 'sure': 0.9})
        at += word + after
    return np.concatenate(pieces), words


class Bridge:
    """Chatterbox, pretended: writes speak()'s sound for every text and remembers what it was asked."""

    def __init__(self):
        self.asked = []

    def request(self, message, timeout, step_timeout=None):
        if message['op'] == 'speak':
            for item in message['items']:
                self.asked.append((message['settings']['seed'], item['text']))
                voice.write_wav(Path(item['out']), speak(item['text'])[0])
        return {'ok': True, 'device': 'cuda'}

    def close(self, kill=False):
        pass


def engine(listener, bridge=None) -> storyvoice.StoryVoice:
    settings = {**voice.chatterbox_settings(), 'reference': str(storyvoice.REFERENCE), 'device': 'cpu', **storyvoice.SETTINGS}
    fallback = NS(name='kokoro', label='Kokoro', delivery='plain', prepare=lambda: None, synthesize=lambda lines: [])
    return storyvoice.StoryVoice('am_shadow', 0.9, fallback=fallback, settings=settings, bridge=bridge or Bridge(), listener=listener)


class WordTests(unittest.TestCase):
    def test_numbers_and_dates_sound_the_same_however_they_are_written(self):
        for one, other in (('110 miles', 'a hundred and ten miles'), ('On the 15th of December', 'on the fifteenth of December'),
                           ('1,500 feet', '1500 feet'), ('the 29th', 'the twenty-ninth'), ('It was 9 at night.', 'it was nine at night')):
            self.assertEqual(wrong_words(plain(one), plain(other)), 0, (plain(one), plain(other)))

    def test_a_name_spelled_another_way_is_not_wrong_but_a_changed_word_is(self):
        self.assertEqual(wrong_words(plain('Donald McArthur and James Ducat'), plain('Donald MacArthur and James Duckett')), 0)
        self.assertEqual(wrong_words(plain('the lighthouse'), plain('the light house')), 0)
        self.assertEqual(wrong_words(plain('The door was open.'), plain("The door wasn't open.")), 1)
        self.assertEqual(wrong_words(plain("The last thing he'd put on it"), plain('The last thing he put on it')), 0)
        self.assertEqual(wrong_words(plain('Nobody answered him.'), plain('Nobody answered.')), 1)
        self.assertEqual(wrong_words(plain('Nobody answered.'), plain('Nobody answered, no.')), 1)

    def test_a_name_said_by_its_respelling_is_right(self):
        names = {'Eilean Mor': 'Ellen More'}
        heard = [{'word': word, 'start': n * .3, 'end': n * .3 + .2, 'sure': .9} for n, word in enumerate('They came to Ellen Moore at noon.'.split())]
        self.assertEqual(Take('They came to Eilean Mor at noon.', np.zeros(RATE * 3, np.float32), heard, 1, names).wrong, 0)


class BreathTests(unittest.TestCase):
    def test_short_neighbours_are_said_together_up_to_a_held_silence(self):
        lines = ['He worked there.', 'It was December.', 'He was forty-three.', 'And then... nothing.', 'A new place.']
        self.assertEqual(breaths(lines, [.4, .5, .9, .4, .4]), [[0, 1, 2], [3], [4]])
        self.assertEqual(breaths(lines[:3], [.4, 1.6, .4]), [[0, 1], [2]])
        self.assertEqual(breaths(['word ' * 20 + 'end.', 'word ' * 12 + 'end.'], [.4, .4]), [[0], [1]])

    def test_a_breath_is_cut_in_the_quiet_between_its_lines(self):
        lines = ['He worked there.', 'It was December.']
        sound, words = speak(' '.join(lines))
        (one, first), (two, second) = cut_apart(sound, lines, words)
        self.assertEqual(([w['word'] for w in first], [w['word'] for w in second]), (lines[0].split(), lines[1].split()))
        self.assertAlmostEqual(len(one) + len(two), len(sound), delta=2)
        self.assertLess(abs(one[-200:]).max() + abs(two[:200]).max(), 0.01)  # The cut is in silence on both sides.
        self.assertGreaterEqual(second[0]['start'], 0)

    def test_without_quiet_between_them_the_lines_are_not_cut(self):
        lines = ['He worked there', 'it was December']  # No stop: the words run into each other.
        sound, words = speak(' '.join(lines))
        self.assertIsNone(cut_apart(sound, lines, words))


class TimeTests(unittest.TestCase):
    def test_every_word_gets_the_time_it_was_heard_at(self):
        text = 'In 1900 the light went out.'
        heard = [{'word': word, 'start': n * .5, 'end': n * .5 + .4, 'sure': .9} for n, word in enumerate('In nineteen hundred the light went out.'.split())]
        spans = match(text.split(), heard, 3.6)
        self.assertEqual(sum(count for count, _, _ in spans), 6)
        self.assertEqual(spans[2][1:], (1.5, 1.9))  # "the", after a number said as two words.
        self.assertIsNone(match(text.split(), heard[:1], 3.6))

    def test_a_rushed_line_is_slowed_and_its_times_with_it(self):
        text = 'He ran down to the landing as fast as he could go.'
        sound, words = speak(text, word=0.18)
        take = Take(text, sound, words, 1)
        self.assertGreater(take.pace, storyvoice.FAST)
        out, times = take.finished(None)
        stretch = len(out) / len(sound)
        self.assertTrue(1.0 < stretch <= 1 / storyvoice.SLOWEST + 0.03)
        self.assertAlmostEqual(times.spans[-1][2], words[-1]['end'] * stretch, delta=0.06)


class VoiceTests(unittest.TestCase):
    LINES = ['He worked there.', 'It was December.', 'Nobody answered the door that night.']

    def test_a_wrong_line_is_recorded_again_by_itself_and_the_best_take_stays(self):
        bridge, rounds = Bridge(), []

        def listener(sounds):
            texts = [text for seed, text in bridge.asked[-len(sounds):]]
            rounds.append(texts)
            answers = [{'words': speak(text)[1]} for text in texts]
            if len(rounds) == 1:
                for word in answers[-1]['words']:
                    word['word'] = word['word'].replace('door', 'dog')
            return answers
        made = engine(listener, bridge)
        with tempfile.TemporaryDirectory() as folder:
            info = voice.narrate(made, self.LINES, Path(folder) / 'a.wav', [.4, 1.5, .4])
        self.assertEqual(rounds, [[' '.join(self.LINES[:2]), self.LINES[2]], [self.LINES[2]]])
        self.assertEqual([seed for seed, _ in bridge.asked], [1960, 1960, 1961])
        self.assertEqual(([take.wrong for take in made.kept], made.notes, info['engine']), ([0, 0, 0], [], 'chatterbox'))
        self.assertEqual([word['word'] for word in info['words']], ' '.join(self.LINES).split())
        self.assertEqual([line['text'] for line in info['lines']], self.LINES)

    def test_a_line_that_stays_wrong_is_named_for_the_owner(self):
        bridge = Bridge()
        made = engine(lambda sounds: [{'words': speak(text.replace('door', 'dog'))[1]} for _, text in bridge.asked[-len(sounds):]], bridge)
        made.synthesize(self.LINES, [.4, 1.5, .4])
        self.assertEqual(len([seed for seed, text in bridge.asked if 'door' in text]), storyvoice.TAKES)
        self.assertEqual(len(made.notes), 1)
        self.assertIn('Nobody answered the door', made.notes[0])

    def test_a_deaf_listener_never_stops_the_video(self):
        def listener(sounds):
            raise voice.VoiceError('The recordings could not be heard back: full')
        made = engine(listener)
        self.assertEqual(len(made.synthesize(self.LINES, [.4, .4, .4])), 3)
        self.assertIsNone(made.failed)
        self.assertIn('listen to it before you post', made.notes[0])
        self.assertEqual(len(made.synthesize(self.LINES[:1], [.4])), 1)

    def test_switched_off_or_not_installed_the_channel_speaks(self):
        with mock.patch.object(voice, 'voice_setting', lambda name, default='': 'channel' if name == 'STORY_VOICE' else default):
            self.assertIsNone(storyvoice.make('am_shadow', 0.9))
        with mock.patch.object(voice, 'chatterbox_ready', return_value=False):
            self.assertIsNone(storyvoice.make('am_shadow', 0.9))


class AutopilotTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.made = mock.patch.object(storyvoice, 'make', side_effect=lambda voice_id, speed: NS(voice=voice_id)).start()
        self.addCleanup(mock.patch.stopall)

    def service(self, **more):
        service = autopilot.AutopilotService(Path(self.folder.name), engine_factory=lambda: None, youtube_factory=lambda: None, pexels_factory=lambda: None,
                                             thumb_matcher_factory=lambda: None, **more)
        self.addCleanup(service.close)
        return service

    def test_only_a_told_story_with_the_usual_voice_gets_it(self):
        service = self.service()
        run = {'id': 'a', 'kind': 'long', 'niche': 'ghost stories', 'story': True, 'voice': autopilot.PRESENTER_VOICE}
        self.assertIsNotNone(service._story_voice(run))
        for change in ({'story': False}, {'voice': 'bm_george'}, {'rehearsal': True}):
            self.assertIsNone(service._story_voice({**run, **change}), change)
        self.assertIsNone(self.service(voice_factory=lambda *args: None)._story_voice(run))
        self.made.side_effect = OSError('broken')
        self.assertIsNone(service._story_voice(run))



class HeardWords(unittest.TestCase):
    def test_a_word_with_its_own_time_is_known_as_heard(self):
        import voice
        self.assertTrue(voice.heard_words(voice.LineWeights([1, 1, 2, 1], [(1, 0, .2), (1, .2, .5), (2, .5, 1.1)])))
        self.assertFalse(voice.heard_words(voice.LineWeights([1] * 8, [(4, 0, 1.0), (4, 1.2, 2.0)])))   # Kokoro knows its parts, not its words.
        self.assertFalse(voice.heard_words([1, 1, 1]))
        self.assertFalse(voice.heard_words(None))


class TheTimesOfAPlainVoice(unittest.TestCase):
    """Kokoro does not tell when it said a word: the captions were a share of the line and came 0.15 to 0.19 seconds late (29 December 2026)."""

    def rows(self, *lengths):
        return [(np.full(round(seconds * voice.SAMPLE_RATE), .1, np.float32), [1.0] * words) for seconds, words in lengths]

    def test_every_word_gets_the_time_it_was_heard(self):
        lines, asked = ['Nobody came back.', 'The radio still worked.'], []

        def listener(sounds):
            asked.append([round(len(sound) / voice.SAMPLE_RATE, 2) for sound in sounds])
            word = lambda text, start, end: {'word': text, 'start': start, 'end': end, 'sure': .9}  # noqa: E731
            second = 2.0 + storyvoice.BETWEEN   # Both lines are in one window.
            return [{'text': '', 'words': [word('Nobody', .1, .5), word('came', .9, 1.2), word('back.', 1.3, 1.9),
                                           word('The', second + .05, second + .2), word('radio', second + .2, second + .7), word('still', second + .7, second + 1.0), word('worked.', second + 1.1, second + 1.5)]}]
        got = storyvoice.timed(lines, self.rows((2.0, 3), (1.6, 4)), listener)
        self.assertEqual(asked, [[round(2.0 + 1.6 + 2 * storyvoice.BETWEEN, 2)]])
        self.assertTrue(all(voice.heard_words(weights) for _, weights in got))
        self.assertEqual([word['start'] for word in voice.time_words(lines[0], 0.0, 2.0, got[0][1])], [.1, .9, 1.3])
        self.assertEqual([word['start'] for word in voice.time_words(lines[1], 0.0, 1.6, got[1][1])], [.05, .2, .7, 1.1])

    def test_no_window_is_longer_than_the_ears(self):
        sizes = []

        def listener(sounds):
            sizes.extend(len(sound) / voice.SAMPLE_RATE for sound in sounds)
            return [{'text': '', 'words': []} for _ in sounds]
        rows = self.rows(*[(8.0, 2)] * 7)
        self.assertEqual(storyvoice.timed(['One two.'] * 7, rows, listener), rows)   # Nothing understood: the estimates stay.
        self.assertEqual(len(sizes), 3)
        self.assertLessEqual(max(sizes), 30.0)

    def test_a_line_that_was_heard_already_is_left_alone(self):
        known = voice.LineWeights([1.0, 1.0], [(1, .1, .4), (1, .5, .9)])
        rows = [(np.zeros(voice.SAMPLE_RATE, np.float32), known)]
        self.assertIs(storyvoice.timed(['One two.'], rows, lambda sounds: self.fail('asked again')), rows)

    def test_the_narration_asks_only_when_it_may(self):
        """And a listener that fails costs nothing but the exact times."""
        class Engine:
            name, voice, label, notes = 'plain', 'x', 'X', []

            def synthesize(self, lines):
                return [(np.full(voice.SAMPLE_RATE, .1, np.float32), [1.0] * len(line.split())) for line in lines]
        engine, calls = Engine(), []
        exact = voice.LineWeights([1.0, 1.0], [(1, .1, .4), (1, .5, .9)])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(storyvoice, 'timed', lambda lines, rows: calls.append(lines) or [(sound, exact) for sound, _ in rows]):
            told = voice.narrate(engine, ['One two.'], Path(folder) / 'a.wav')
            self.assertEqual((calls, any('exact' in word for word in told['words'])), ([], False))
            engine.hears = True
            told = voice.narrate(engine, ['One two.'], Path(folder) / 'a.wav')
            self.assertEqual((calls, all(word.get('exact') for word in told['words'])), ([['One two.']], True))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(storyvoice, 'timed', side_effect=voice.VoiceError('no ears')), self.assertLogs(level='WARNING'):
            told = voice.narrate(engine, ['One two.'], Path(folder) / 'a.wav')
            self.assertEqual([word['word'] for word in told['words']], ['One', 'two.'])

    def test_it_can_be_switched_off_and_needs_its_model(self):
        with mock.patch.object(storyvoice, 'QUICK_MODEL', Path(__file__)), mock.patch.object(voice, 'voice_setting', lambda name, default='': 'estimate' if name == 'VOICE_WORD_TIMES' else default):
            self.assertFalse(storyvoice.times_ready())
        with mock.patch.object(voice, 'voice_setting', lambda name, default='': default):
            with mock.patch.object(storyvoice, 'QUICK_MODEL', Path(__file__)):
                self.assertTrue(storyvoice.times_ready())
            with mock.patch.object(storyvoice, 'QUICK_MODEL', Path(__file__).with_name('nothing.bin')):
                self.assertFalse(storyvoice.times_ready())



if __name__ == '__main__':
    unittest.main()
