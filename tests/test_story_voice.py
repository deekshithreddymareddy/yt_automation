"""[pause] as a held silence, and the storyteller's delivery. Offline: a fake Kokoro that hums, no model, no GPU."""
from __future__ import annotations

from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from caption_rules import caption_text
from caption_sync import check_caption_sync
import longedit
import voice
from voice import HELD_PAUSE, SAMPLE_RATE, KokoroVoice, narrate, tell_story
from youtuber import soundstyle
from youtuber.editstyle import load

STYLE = load('unsolved_mystery')
COMMA = 0.4  # The fake's stop at a comma, as long as Kokoro's own.


class FakeKokoro:
    """0.25 s of tone per word at speed 1, COMMA seconds of silence at each comma, 0.3 s between two sentences."""

    def __init__(self):
        self.said, self.speeds = [], []
        self.tokenizer = SimpleNamespace(phonemize=lambda words, lang: words.lower())

    def get_voice_style(self, name):
        return np.zeros((510, 1, 256), dtype=np.float32)

    def create(self, phonemes, style, speed=1.0, lang='en-us', is_phonemes=False):
        self.said.append(phonemes)
        self.speeds.append(speed)
        parts = [np.zeros(2400, dtype=np.float32)]
        words = phonemes.split()
        for at, word in enumerate(words):
            count = round(0.25 / speed * SAMPLE_RATE)
            parts.append((0.5 * np.sin(2 * np.pi * 110 * np.arange(count) / SAMPLE_RATE)).astype(np.float32))
            if at < len(words) - 1 and word[-1] in ',.':
                parts.append(np.zeros(round((COMMA if word[-1] == ',' else 0.3) * SAMPLE_RATE), dtype=np.float32))
        return np.concatenate([*parts, parts[0]]), SAMPLE_RATE


class Humming(unittest.TestCase):
    def setUp(self):
        self.model = FakeKokoro()
        for change in (patch.object(voice, 'kokoro_model', lambda: self.model), patch.object(voice, 'ENV_FILE', Path('none')),
                       tempfile.TemporaryDirectory()):
            entered = change.__enter__()
            self.addCleanup(change.__exit__, None, None, None)
            if isinstance(entered, str):
                self.wav = Path(entered) / 'voice.wav'

    def tell(self, lines, pauses=None, story=False):
        engine = KokoroVoice('am_michael', 1.0, workers=1)
        if story:
            tell_story(engine)
        return narrate(engine, lines, self.wav, pauses)

    def silent(self, start, end):
        audio = voice.read_wav(self.wav)[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
        return float(np.max(np.abs(audio), initial=0.0)) < 0.001


ONE = 'She knocked on the green door twice.'
TWO = 'Nobody came to open it that night.'


class HeldPause(Humming):
    FORMS = {'at the start of the next line': [ONE, '[pause] ' + TWO], 'at the end of the line': [ONE + ' [pause]', TWO],
             'as its own line': [ONE, '[pause]', TWO], 'inside a line': [ONE + ' [pause] ' + TWO],
             'typed loosely': [ONE + ' [ Pause ].', TWO], 'on its own row': [ONE + '\n[PAUSE]\n' + TWO],
             'twice': [ONE + ' [pause]', '[pause] ' + TWO]}

    def test_it_is_a_silence_of_about_a_second_wherever_the_mark_stands(self):
        for form, lines in self.FORMS.items():
            for story in (False, True):
                with self.subTest(form, story=story):
                    made = self.tell(lines, story=story)
                    words = made['words']
                    last = next(at for at, word in enumerate(words) if word['word'] == 'twice.')
                    gap = words[last + 1]['start'] - words[last]['end']
                    self.assertGreaterEqual(gap, HELD_PAUSE[0] - 0.002)
                    self.assertLessEqual(gap, HELD_PAUSE[1] + 0.002)
                    self.assertTrue(self.silent(words[last]['end'] + 0.001, words[last + 1]['start'] - 0.001))

    def test_it_is_never_said_and_never_comes_back_as_a_word(self):
        for form, lines in self.FORMS.items():
            with self.subTest(form):
                self.model.said.clear()
                made = self.tell(lines)
                self.assertNotIn('pause', ' '.join(self.model.said))
                self.assertEqual([word['word'] for word in made['words']], (ONE + ' ' + TWO).split())
                shown = longedit.subtitle_cues(made['words'])
                self.assertNotRegex(' '.join([row['text'] for row in made['lines'] + shown]), r'(?i)pause|\[')
                self.assertEqual(len(made['lines']), len(lines))  # One row per line, so their owners still fit.
                self.assertTrue(all(0 <= row['start'] <= row['end'] <= made['duration'] for row in made['lines']))

    def test_the_other_engines_never_see_it_either(self):
        heard = []

        class Other:
            name, voice, label = 'other', 'x', 'x'

            def synthesize(self, lines):
                heard.extend(lines)
                return [(0.5 * np.sin(np.arange(12000, dtype=np.float32) / 30), None) for _ in lines]
        narrate(Other(), [ONE + ' [pause] ' + TWO], self.wav)
        self.assertEqual(heard, [ONE, TWO])
        self.assertEqual(voice.spoken_form(f'{ONE} [pause] {TWO}'), f'{ONE} {TWO}')

    def test_it_takes_the_place_of_the_planned_pause_and_the_last_one_keeps_its_room(self):
        made = self.tell([ONE + ' [pause]', TWO + ' [pause]'], [2.4, 2.0])
        first, second = made['lines']
        self.assertLessEqual(second['start'] - first['end'], HELD_PAUSE[1] + 0.002)
        self.assertAlmostEqual(made['duration'] - second['end'], 2.0, delta=0.01)
        made = self.tell([ONE, '[pause]'], [0.5, 1.9])
        self.assertAlmostEqual(made['duration'] - made['lines'][0]['end'], 1.9, delta=0.01)

    def test_the_word_pause_in_a_sentence_is_a_word(self):
        made = self.tell(['There was a pause, and then a knock.'])
        self.assertIn('pause,', [word['word'] for word in made['words']])

    def test_a_script_of_marks_alone_is_refused(self):
        with self.assertRaises(voice.VoiceError):
            self.tell(['[pause]'])

    def test_without_a_mark_the_narration_is_what_it_was(self):
        made = self.tell([ONE, 'It was late... very late.', TWO], [0.3, 0.7, 1.4])
        gaps = [two['start'] - one['end'] for one, two in zip(made['lines'], made['lines'][1:])]
        self.assertAlmostEqual(gaps[0], 0.3, delta=0.002)
        self.assertAlmostEqual(gaps[1], 0.7, delta=0.002)
        self.assertEqual([row['text'] for row in made['lines']], [ONE, 'It was late... very late.', TWO])


class Music(Humming):
    def level(self, filter_text, at):
        """The gain in dB that the duck's own expression gives at one moment."""
        depth, terms = re.search(r"pow\(10,(-[\d.]+)\*\((.*)\)\)", filter_text).groups()
        value = eval(terms, {'clip': lambda x, a, b: max(a, min(b, x)), 't': at})  # noqa: S307 - our own expression
        return 20 * float(depth) * value

    def test_a_held_pause_can_be_heard_among_the_others(self):
        """The marked silences once lay between the ordinary ones (0.92-1.2 s against up to 1.12 s): nobody heard the difference."""
        ordinary = [voice.story_gap(f'{number} ' + 'word ' * count, f'{start} went on.', before, scene) for number in range(40)
                    for count in (2, 9, 16) for start in ('And', 'The') for before in (None, 0.4, 0.8, 0.9) for scene in (False, True)]
        self.assertLessEqual(max(ordinary), voice.STORY_LONGEST)
        held = [voice.held_pause(f'line {number}', 'next') for number in range(200)]
        self.assertGreaterEqual(min(held) - max(ordinary), 0.245)
        self.assertLess(max(held) + 0.12, 1.5)

    def test_the_longest_one_stands_before_the_last_detail(self):
        lines = [ONE + ' [pause]', TWO, 'She came home late...', 'The kettle was still warm, and nobody lived there. [pause]', ONE]
        for detail, expected in ((TWO, HELD_PAUSE[1]), ('', voice.held_pause(ONE, TWO))):
            plan = {'delivery': 'story', 'story': {'last_detail': detail, 'person': 'x'}}
            told = []

            class Plain:
                name, voice, label = 'other', 'x', 'x'

                def synthesize(self, texts):
                    told.extend(texts)
                    return [(0.5 * np.sin(np.arange(12000, dtype=np.float32) / 30), None) for _ in texts]
            speaker = Plain()
            voice.apply_plan(speaker, plan)
            made = narrate(speaker, lines, self.wav, [0.5] * 5)['lines']
            self.assertAlmostEqual(made[1]['start'] - made[0]['end'], expected, delta=0.002)
            self.assertLessEqual(made[3]['start'] - made[2]['end'], voice.STORY_LONGEST + 0.002)  # An ellipsis is no held pause.

    def test_the_music_stays_down_through_a_held_pause(self):
        many = [f'The lamp in window {number} was out.' for number in range(12)]  # Twelve marks: every length there is.
        lines = [many[0]] + ['[pause] ' + line for line in many[1:]]
        for pauses in (None, [2.6] * len(lines)):  # Also where a payoff's long pause was planned.
            speech = longedit.chapter_speech(self.tell(lines, pauses))
            for duck in (soundstyle.speech_duck(speech, STYLE), longedit.speech_duck(speech)):
                whole = self.level(duck, speech[0][0] + 0.3)
                self.assertLess(whole, -3)
                for (_, before), (after, _) in zip(speech, speech[1:]):
                    for share in (0.05, 0.5, 0.95):
                        self.assertAlmostEqual(self.level(duck, before + share * (after - before)), whole, delta=0.01)

    def test_the_edit_plans_the_same_silence_the_voice_makes(self):
        lines = [ONE, '[pause] ' + TWO, 'So she walked round to the back of the house.', 'It was open. [pause]', 'She went in.']
        segments = [{'lines': lines[:3], 'beat': 'calm'}, {'lines': lines[3:], 'beat': 'reveal', 'chill': 1}]
        planned = soundstyle.chapter_pauses(segments, [0.4, 0.4, 2.0, 2.4, 0.9], STYLE, seed='s')
        self.assertEqual(planned[0], voice.held_pause(ONE, TWO))
        self.assertEqual(planned[3], voice.held_pause('It was open.', 'She went in.'))
        clean = [caption_text(line) for line in lines]
        without = soundstyle.chapter_pauses([{'lines': clean[:3], 'beat': 'calm'}, {**segments[1], 'lines': clean[3:]}],
                                            [0.4, 0.4, 2.0, 2.4, 0.9], STYLE, seed='s')
        self.assertEqual([planned[1], planned[2]], [without[1], without[2]])  # The other pauses are not touched.


class Captions(unittest.TestCase):
    def ass(self, folder, text):
        path = Path(folder) / 'captions.ass'
        path.write_text(f'Dialogue: 0,0:00:00.00,0:00:01.00,Default,g0,0,0,0,,{text}\n', encoding='utf-8')
        return check_caption_sync(path, [{'start': 0.0, 'end': 1.0}], 5.0)['status']

    def test_a_mark_on_the_screen_fails_the_caption_check(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.ass(folder, r'{\k20}She went in.'), 'passed')
            self.assertEqual(self.ass(folder, r'She went in. {\b1}[pause]{\b0}'), 'failed')

    def test_text_without_a_mark_is_left_exactly_as_it_was(self):
        for text in ('Two  spaces\nand a line.', ' [paused] ', 'The [red] door.'):
            self.assertEqual(caption_text(text), text)


LONG = ('He locked the hut, and walked along the wall, and counted the boats as he went, because he liked to know that '
        'all of them were home before it got dark.')


class Storyteller(Humming):
    def test_a_long_sentence_runs_on_through_its_commas(self):
        # The stops of 0.4 s at the commas become short ones; nothing that was said is lost.
        self.tell([LONG])
        plain = voice.quiet_stretches(voice.read_wav(self.wav))
        self.tell([LONG], story=True)
        audio = voice.read_wav(self.wav)
        told = voice.quiet_stretches(audio, shortest=0.05)
        stops = [(end - start) / SAMPLE_RATE for start, end in told]
        self.assertEqual((len(plain), len(stops)), (3, 3))
        self.assertTrue(all((end - start) / SAMPLE_RATE > 0.35 for start, end in plain))
        self.assertEqual(sum(stop <= voice.RUN_COMMA[1] + 0.02 for stop in stops), 2)
        self.assertEqual(sum(stop >= voice.RUN_BREATH[0] - 0.02 for stop in stops), 1)  # The one breath near the middle.
        self.assertGreater(len(set(np.round(stops, 2))), 1)
        heard = float((np.abs(audio) > 0.01).sum()) / SAMPLE_RATE
        self.assertAlmostEqual(heard, len(LONG.split()) * 0.25 / self.model.speeds[-1], delta=0.25)

    def test_its_captions_follow_the_shorter_stops(self):
        made = self.tell([LONG], story=True)
        audio = voice.read_wav(self.wav)
        for start, end in voice.quiet_stretches(audio, shortest=0.05):
            after = min(made['words'], key=lambda word: abs(word['start'] - end / SAMPLE_RATE))
            before = made['words'][made['words'].index(after) - 1]
            self.assertAlmostEqual(after['start'], end / SAMPLE_RATE, delta=0.02)
            self.assertAlmostEqual(before['end'], start / SAMPLE_RATE, delta=0.02)
            self.assertTrue(before['word'].endswith(','))

    def test_dates_do_not_move_the_captions(self):
        # "1959" is one written word and three spoken ones.
        made = self.tell(['It was 26 February 1959. Nobody had come back, and the lamp was still on. Then he heard the door.'], story=True)
        audio = voice.read_wav(self.wav)
        ends = [end / SAMPLE_RATE for _, end in voice.quiet_stretches(audio, shortest=0.2)]
        for word in ('Nobody', 'Then'):
            at = next(row['start'] for row in made['words'] if row['word'] == word)
            self.assertLess(min(abs(at - end) for end in ends), 0.09)

    def test_a_short_sentence_is_left_alone(self):
        short = 'He liked the quiet.'
        self.assertEqual(voice.story_pace(short), 1.0)
        audio = np.concatenate([np.ones(9000), np.zeros(9000), np.ones(9000)]).astype(np.float32)
        same, _ = voice.run_on(audio, 'No, he said.')
        self.assertIs(same, audio)

    def test_it_is_a_little_slower_than_last_night_and_never_faster_than_asked(self):
        engine = KokoroVoice('am_michael', 0.89)
        old = [engine.pace_of(text) for text in (ONE, LONG, 'It rained.')]
        tell_story(engine)
        for before, text in zip(old, (ONE, LONG, 'It rained.')):
            self.assertLess(engine.pace_of(text), before)
            self.assertGreater(engine.pace_of(text), 0.85 * before)
        slow = KokoroVoice('am_michael', 0.75)
        tell_story(slow)
        self.assertLessEqual(slow.pace_of(ONE), 0.76)

    def test_the_gaps_are_not_a_machines(self):
        lengths = [4, 22, 9, 6, 15, 30, 5, 12, 18, 3, 26, 8] * 8
        openers = ['The', 'And', 'He', 'A', 'But', 'When', 'Nobody', 'She']
        lines = [' '.join([openers[at % 8], str(at), *['word'] * (count - 2)]) + '.' for at, count in enumerate(lengths)]
        gaps = voice.story_pauses(lines, [0.6] * len(lines))[:-1]
        found = soundstyle.pause_stats(gaps)
        self.assertLessEqual(found['top3'], 0.45)
        self.assertGreater(found['spread'], 0.14)
        self.assertGreaterEqual(min(abs(one - two) for one, two in zip(gaps, gaps[1:])), voice.STORY_ALIKE - 0.002)
        self.assertTrue(all(0.2 <= gap < HELD_PAUSE[1] for gap in gaps))
        self.assertEqual(gaps, voice.story_pauses(lines, [0.6] * len(lines))[:-1])  # The same story, the same telling.

    def test_a_scene_end_is_longer_than_a_sentence_that_carries_on(self):
        scene = [voice.story_gap(f'He walked home number {n}.', 'And he slept.', scene=True) for n in range(30)]
        carried = [voice.story_gap(f'He walked home number {n}.', 'And he slept.') for n in range(30)]
        self.assertGreater(min(scene), max(carried))

    def test_only_a_plan_that_tells_a_story_turns_it_on(self):
        for plan, wanted in (({}, 'plain'), ({'story': {}}, 'plain'), ({'story': 'a word'}, 'plain'), (None, 'plain'),
                             ({'story': {'script': 'x'}}, 'story'), ({'delivery': 'story'}, 'story')):
            engine = KokoroVoice('am_michael')
            voice.apply_plan(engine, plan)
            self.assertEqual(engine.delivery, wanted, plan)

    def test_the_voice_behind_chatterbox_tells_it_the_same_way(self):
        fallback = KokoroVoice('am_michael')
        engine = voice.ChatterboxVoice('am_michael', fallback=fallback, bridge=object(), settings={'reference': ''})
        tell_story(engine)
        self.assertEqual((engine.delivery, fallback.delivery), ('story', 'story'))
        tell_story(engine, False)
        self.assertEqual((engine.delivery, fallback.delivery), ('plain', 'plain'))


class BackToTheCard(unittest.TestCase):
    def test_a_full_card_costs_one_line_and_not_the_chapter(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('bridge_31d', Path(__file__).resolve().parents[1] / 'tools' / 'chatterbox_bridge.py')
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        said, full = [], [False, True, True, False, False]   # The second line finds the card full, twice.

        class Voice(bridge.ChatterboxBackend):
            def load(self, settings, device=None):
                self.device = device or self.device or 'cuda'

            def condition(self, settings):
                pass

            def room(self, settings):
                return 'cuda'

            def tidy(self):
                pass

            def speak(self, text, out, settings, seed):
                if self.device == 'cuda' and full and full.pop(0):
                    raise RuntimeError('CUDA out of memory')
                said.append((text, self.device))
                return 1.0

        one = bridge.Bridge()
        one.backends['chatterbox'] = Voice()
        reply = one.handle({'op': 'speak', 'items': [{'text': t, 'out': ''} for t in 'abcd'], 'settings': {}})
        self.assertEqual(said, [('a', 'cuda'), ('b', 'cpu'), ('c', 'cuda'), ('d', 'cuda')])
        self.assertEqual(reply['device'], 'cuda')
        said.clear()
        one.handle({'op': 'speak', 'items': [{'text': 'a', 'out': ''}], 'settings': {'device': 'cpu'}})
        one.backends['chatterbox'].device = 'cpu'
        self.assertFalse(one.back_to_card(one.backends['chatterbox'], {'device': 'cpu'}))   # Asked for the processor: it stays there.


if __name__ == '__main__':
    unittest.main()
