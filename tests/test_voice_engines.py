"""The voice engines: the setting, the Chatterbox bridge (faked, and a real tone run), names said right, and pacing.

Everything here runs offline and never imports chatterbox or torch into the app's process. One optional check
talks to the real Chatterbox install when .tools/tts-venv and its model are there and YT_SHORTS_REAL_TTS=1.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import voice
from voice import (BREAK_PAUSE, ELLIPSIS_PAUSE, REVEAL_PAUSE, SAMPLE_RATE, STOP_PAUSE, ChatterboxBridge,
                   ChatterboxVoice, Pronouncer, VoiceError, narrate, pace, plan_say_as, segments, split_sentences,
                   time_words, write_wav)


def tone(seconds: float, pitch: float = 220.0) -> np.ndarray:
    count = int(SAMPLE_RATE * seconds)
    return (0.5 * np.sin(2 * np.pi * pitch * np.arange(count) / SAMPLE_RATE)).astype(np.float32)


class FakeFallback:
    """Stands in for Kokoro behind Chatterbox."""

    name, voice, label = 'kokoro', 'am_shadow', 'Kokoro (fake)'

    def __init__(self):
        self.prepared, self.calls, self.say_as = False, [], None

    def prepare(self):
        self.prepared = True

    def use_say_as(self, extra):
        self.say_as = extra

    def synthesize(self, lines):
        self.calls.append(list(lines))
        return [(tone(0.05 * len(line.split())), None) for line in lines]


class FakeBridge:
    """The bridge without a process: writes a tone per item (0.04 s per character) and records every request."""

    def __init__(self, fail_on: set[str] | None = None, fail_times: int = 10**6):
        self.requests, self.closed = [], 0
        self.fail_on, self.fail_times = fail_on or set(), fail_times

    def request(self, message, timeout, step_timeout=None):
        self.requests.append(message)
        if message['op'] in self.fail_on and self.fail_times > 0:
            self.fail_times -= 1
            raise VoiceError('Chatterbox stopped (fake).')
        if message['op'] == 'load':
            return {'ok': True, 'device': 'cuda', 'load_seconds': 0.1}
        for item in message['items']:
            write_wav(Path(item['out']), tone(0.04 * len(item['text'])), 24000)
        return {'ok': True, 'device': 'cuda', 'items': [{'out': item['out']} for item in message['items']]}

    def close(self, kill=False):
        self.closed += 1


def chatterbox(bridge, **options):
    settings = {'backend': 'chatterbox', 'python': 'python', 'model': 'standard', 'model_dir': 'x',
                'device': 'auto', 'min_free_gb': 3.0, 'reference': '', 'exaggeration': 0.6, 'cfg_weight': 0.4,
                'temperature': 0.8, 'seed': 1959}
    settings.update(options.pop('settings', {}))
    return ChatterboxVoice('am_shadow', 1.0, fallback=options.pop('fallback', FakeFallback()), bridge=bridge,
                           settings=settings, reference_maker=lambda name: Path(__file__), **options)


class SettingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = self.folder / '.env'
        self.enterContext(patch.object(voice, 'ENV_FILE', self.env))
        for key in [key for key in os.environ if key.startswith(('VOICE_', 'CHATTERBOX_'))]:
            self.enterContext(patch.dict(os.environ, {key: ''}))

    def test_the_engine_defaults_to_kokoro_and_reads_env_files_and_the_environment(self):
        self.assertEqual(voice.voice_engine_setting(), 'kokoro')
        self.env.write_text('VOICE_ENGINE="chatterbox"\nCHATTERBOX_EXAGGERATION=0.7\nCHATTERBOX_SEED=7\n'
                            'ANTHROPIC_API_KEY=not-read-here\n', encoding='utf-8')
        self.assertEqual(voice.voice_engine_setting(), 'chatterbox')
        settings = voice.chatterbox_settings()
        self.assertEqual((settings['exaggeration'], settings['seed'], settings['cfg_weight']), (0.7, 7, 0.5))
        self.assertNotIn('ANTHROPIC_API_KEY', voice._dotenv(self.env))  # Only voice settings are read.
        with patch.dict(os.environ, {'VOICE_ENGINE': 'kokoro'}):
            self.assertEqual(voice.voice_engine_setting(), 'kokoro')  # The real environment wins.
        with patch.dict(os.environ, {'VOICE_ENGINE': 'something-else'}):
            self.assertEqual(voice.voice_engine_setting(), 'kokoro')

    def test_settings_are_clamped_and_turbo_picks_its_own_model_folder(self):
        with patch.dict(os.environ, {'CHATTERBOX_EXAGGERATION': '9', 'CHATTERBOX_CFG': 'loud',
                                     'CHATTERBOX_MODEL': 'Turbo'}):
            settings = voice.chatterbox_settings()
        self.assertEqual((settings['exaggeration'], settings['cfg_weight'], settings['model']), (2.0, 0.5, 'turbo'))
        self.assertTrue(settings['model_dir'].endswith('turbo'))

    def test_make_voice_uses_chatterbox_only_when_asked_and_installed(self):
        base = FakeFallback()
        with patch.object(voice, 'base_voice', lambda *args: base):
            self.assertIs(voice.make_voice('am_shadow', 1.0), base)
            with patch.object(voice, 'chatterbox_ready', lambda settings: False):
                self.assertIs(voice.make_voice('am_shadow', 1.0, engine='chatterbox'), base)
            with patch.object(voice, 'chatterbox_ready', lambda settings: True):
                made = voice.make_voice('am_shadow', 0.95, engine='chatterbox')
                self.assertIsInstance(made, ChatterboxVoice)
                self.assertIs(made.fallback, base)
                self.assertEqual((made.voice, made.speed, made.name), ('am_shadow', 0.95, 'chatterbox'))
                with patch.dict(os.environ, {'VOICE_ENGINE': 'chatterbox'}):
                    self.assertIsInstance(voice.make_voice('am_shadow'), ChatterboxVoice)

    def test_chatterbox_ready_needs_the_separate_environment_and_the_model(self):
        settings = voice.chatterbox_settings()
        self.assertFalse(voice.chatterbox_ready({**settings, 'python': str(self.folder / 'none.exe')}))
        self.assertTrue(voice.chatterbox_ready({**settings, 'python': sys.executable, 'model_dir': str(self.folder)}))
        self.assertFalse(voice.chatterbox_ready({**settings, 'python': sys.executable,
                                                 'model_dir': str(self.folder / 'missing')}))


class PronunciationTests(unittest.TestCase):
    def test_built_in_names_are_respelled_for_every_engine_and_captions_keep_the_spelling(self):
        said = Pronouncer().respell("Dyatlov's group left Ivdel for Otorten; DYATLOV, Thibeaux-Brignolles and "
                                    "Zolotaryov died near Kholat Syakhl.")
        self.assertEqual(said, "Dyatloff's group left Eev-del for Oh-torten; Dyatloff, Teeboh Breen-yol and "
                               "Zolota-ryoff died near Kholat See-yakhl.")
        self.assertEqual(Pronouncer().respell('The Dyatlovsky file.'), 'The Dyatlovsky file.')  # Whole words only.
        for name in ('Kolmogorova', 'Krivonischenko', 'Sverdlovsk', 'Doroshenko', 'Slobodin', 'Dubinina',
                     'Kolevatov', 'Yudin'):
            self.assertIn(name, voice.SAY_AS)

    def test_the_plan_adds_and_overrides_names(self):
        self.assertEqual(plan_say_as({'say_as': {'Mansi': 'Mahn-see', ' ': 'x'}}), {'Mansi': 'Mahn-see'})
        self.assertEqual(plan_say_as({'say_as': [{'name': 'Yeti', 'say': 'Yetty'}, {'word': 'Lake', 'as': 'Layk'},
                                                 'junk']}), {'Yeti': 'Yetty', 'Lake': 'Layk'})
        self.assertEqual(plan_say_as({}), {})
        self.assertEqual(plan_say_as(None), {})
        mixed = Pronouncer({'Mansi': 'Mahn-see', 'Dyatlov': 'Dyat-lof'})
        # A built-in name keeps its tested phonemes: the plan's guess ("dyat-lov") made Kokoro say DIE-at-luv.
        self.assertEqual(mixed.respell('The Mansi and Dyatlov.'), 'The Mahn-see and Dyatloff.')
        said = Pronouncer({'dyatlov': 'dyat-lov', 'Kolmogorova': 'kolmo-gorova'}).phonemes("Dyatlov.", lambda text: text)
        self.assertIn('djˈɑːtlɔf', said)

    def test_kokoro_gets_exact_phonemes_for_known_names_and_the_words_around_them(self):
        calls = []

        def phonemize(text):
            calls.append(text)
            return text.upper()

        result = Pronouncer({'Mansi': 'Mahnsee'}).phonemes("Dyatlov's tent near Kholat Syakhl, said the Mansi.",
                                                           phonemize)
        self.assertEqual(result, 'djˈɑːtlɔfs TENT NEAR xˈoʊlɑːt sjˈɑːxəl, SAID THE MAHNSEE.')
        self.assertEqual(calls, ['tent near', ', said the Mahnsee.'])
        self.assertEqual(Pronouncer().phonemes('No names here.', phonemize), 'NO NAMES HERE.')

    def test_every_built_in_phoneme_is_in_kokoros_vocabulary(self):
        try:
            from kokoro_onnx.config import DEFAULT_VOCAB
        except ImportError:
            self.skipTest('kokoro_onnx is not installed')
        for name, (_said, ipa) in voice.SAY_AS.items():
            self.assertEqual([mark for mark in ipa if mark not in DEFAULT_VOCAB and mark != ' '], [], name)
            self.assertEqual(len(ipa.split()), len(name.split()), name)  # Keeps the per-word caption timing.

    def test_apply_plan_reaches_the_voice_and_its_fallback(self):
        fallback = FakeFallback()
        engine = chatterbox(FakeBridge(), fallback=fallback)
        voice.apply_plan(engine, {'say_as': {'Mansi': 'Mahn-see'}})
        self.assertEqual(engine.say_as.respell('Mansi'), 'Mahn-see')
        self.assertEqual(fallback.say_as, {'Mansi': 'Mahn-see'})
        voice.apply_plan(object(), {'say_as': {'Mansi': 'Mahn-see'}})  # Any voice is accepted.


class SpokenFormTests(unittest.TestCase):
    """The Dyatlov voice check: dates, years and acronyms as a narrator says them, for the voice only."""

    def test_dates_and_years_are_said_the_way_people_say_them(self):
        for written, said in {
                'On 26 February 1959, they looked.': 'On February twenty-sixth, nineteen fifty-nine, they looked.',
                'On February 26, 1959.': 'On February twenty-sixth, nineteen fifty-nine.',
                'On 1 February they camped.': 'On February first they camped.',
                'The night of 1-2 February 1959.': 'The night of February first to second, nineteen fifty-nine.',
                'The night of February 1-2, 1959.': 'The night of February first to second, nineteen fifty-nine.',
                'Until May 1959.': 'Until May nineteen fifty-nine.',
                'In 1900 and 1905.': 'In nineteen hundred and nineteen oh five.',
                'The 1960s and the mid-1990s.': 'The nineteen sixties and the mid-nineteen nineties.',
                'The winter of 1959-1960.': 'The winter of nineteen fifty-nine to nineteen sixty.',
                'The war of 1941–45.': 'The war of nineteen forty-one to forty-five.',
                'From 1999-2005.': 'From nineteen ninety-nine to 2005.',
                'The 2019 inquiry, and in 2021.': 'The twenty nineteen inquiry, and in twenty twenty-one.'}.items():
            self.assertEqual(voice.spoken_form(written), said)

    def test_amounts_measures_and_times_are_left_alone(self):
        for text in ('It is 1500 metres high.', 'About 1,079 people.', 'Before 2050 people came.', 'She was 23.', 'It held 1200 men.',
                     'Then I left.', 'The IV drip.', 'Did he live? No. 14 men died.'):
            self.assertEqual(voice.spoken_form(text), text)

    def test_money_times_titles_and_numerals_are_said_not_spelled(self):
        for written, said in {
                'They paid $1,959.': 'They paid 1,959 dollars.',
                'It cost $2.5 million, or £1.': 'It cost 2.5 million dollars, or 1 pound.',
                'He had $19.99 on him.': 'He had 19 dollars and 99 cents on him.',
                'A $500 reward and a $200-a-month room.': 'A 500 dollar reward and a 200 dollar-a-month room.',
                'At 3:15 a.m. the phone rang.': 'At three fifteen AM the phone rang.',
                'It rang at 11:05 p.m.': 'It rang at eleven oh five PM.',
                'By 4:00 it was dark.': "By four o'clock it was dark.",
                'Dr. Ivanov and Mt. Otorten.': 'Doctor Ivanov and Mount Otorten.',
                'He took bus No. 14 at -30°C.': 'He took bus number 14 at -30 degrees Celsius.',
                'World War II, and World War I.': 'World War two, and World War one.',
                'Under Nicholas II of Russia.': 'Under Nicholas the second of Russia.',
                'The U.S. Army left the U.S. They took D.B. Cooper.': 'The US Army left the US. They took D B Cooper.',
                'John F. Kennedy and J. Edgar Hoover.': 'John F Kennedy and J. Edgar Hoover.',
                'Room 1046 was locked.': 'Room ten forty-six was locked.'}.items():
            self.assertEqual(voice.spoken_form(written), said)

    def test_acronyms_are_spelled_and_word_acronyms_and_shouting_are_not(self):
        self.assertEqual(voice.spoken_form("The EPFL team and the GRU's file."), "The E P F L team and the G R U's file.")
        self.assertEqual(voice.spoken_form('A NASA study, World War II and WWII.'), 'A NASA study, World War two and World War Two.')
        self.assertEqual(voice.spoken_form('DO NOT OPEN THE DOOR'), 'DO NOT OPEN THE DOOR')
        self.assertEqual(voice.spoken_form('He was NOT alone.'), 'He was NOT alone.')

    def test_a_dates_words_share_the_time_it_really_takes(self):
        weights = voice.spoken_weights('In 1959 they left.')
        self.assertEqual(len(weights), 4)
        self.assertGreater(weights[1], 3 * weights[0])


class EdgeTests(unittest.TestCase):
    def test_every_line_starts_and_ends_at_silence(self):
        class Abrupt:
            name, voice, label = 'fake', 'af_heart', 'Fake'

            def synthesize(self, lines):
                return [(np.full(SAMPLE_RATE // 2, 0.5, np.float32), None) for _ in lines]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'v.wav'
            result = narrate(Abrupt(), ['One line.', 'Another line.'], path, pauses=[0.3, 0.3])
            audio = voice.read_wav(path)
        self.assertLess(float(np.abs(np.diff(audio)).max()), 0.02)  # No step anywhere: no tick.
        self.assertAlmostEqual(result['lines'][1]['start'] - result['lines'][0]['end'], 0.3, places=2)

    def test_sentences_read_in_one_breath_are_cut_only_at_real_silences(self):
        gap = np.zeros(round(0.3 * SAMPLE_RATE), np.float32)
        cuts = voice.find_splits(np.concatenate([tone(1.0), gap, tone(1.0)]), [10, 10])
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0] / SAMPLE_RATE, 1.15, delta=0.03)
        self.assertIsNone(voice.find_splits(tone(2.3), [10, 10]))  # No silence: voiced one by one instead.


class PacingTests(unittest.TestCase):
    def test_ellipses_and_line_breaks_become_pauses_longer_before_a_short_reveal(self):
        self.assertEqual(segments('And then... nothing.'), [('And then,', REVEAL_PAUSE, False), ('nothing.', 0.0, True)])
        self.assertEqual(segments('They waited… and the search parties found the tent cut open from inside.'),
                         [('They waited,', ELLIPSIS_PAUSE, False),
                          ('and the search parties found the tent cut open from inside.', 0.0, False)])
        self.assertEqual(segments('First line.\nSecond line.'), [('First line.', BREAK_PAUSE, False),
                                                                ('Second line.', 0.0, False)])
        self.assertEqual(segments('They found the tent...'), [('They found the tent…', 0.0, False)])
        self.assertEqual(segments('Plain line.'), [('Plain line.', 0.0, False)])
        self.assertEqual(segments('... and then'), [('and then', 0.0, False)])

    def test_sentences_are_not_cut_at_abbreviations_or_initials(self):
        self.assertEqual(split_sentences('Igor A. Dyatlov led them. Dr. Ivanov said no! Why? Because.'),
                         ['Igor A. Dyatlov led them.', 'Dr. Ivanov said no!', 'Why?', 'Because.'])

    def test_the_pace_varies_slightly_and_is_the_same_every_time(self):
        lines = ['Nothing.', 'They left at night and never came back.', 'Why?',
                 'The tent was cut open from the inside, and they walked out into minus thirty in their socks.']
        speeds = [pace(line) for line in lines]
        self.assertEqual(speeds, [pace(line) for line in lines])
        self.assertTrue(all(0.95 <= speed <= 1.03 for speed in speeds), speeds)
        self.assertGreater(len(set(speeds)), 2)  # Not one flat speed.
        self.assertLess(pace('Nothing.'), pace(lines[3]))  # Short and punchy is slower than a long run.
        self.assertLessEqual(pace('Empty.', reveal=True), pace('Empty.'))
        self.assertEqual(pace('Anything.', amount=0), 1.0)

    def test_word_times_leave_room_for_held_pauses_and_plain_lines_are_unchanged(self):
        words = time_words('And then... nothing.', 0.0, 2.0)
        self.assertAlmostEqual(words[2]['start'] - words[1]['end'], REVEAL_PAUSE, places=2)
        # The timing of a line without ellipses or breaks is exactly what it was.
        plain = time_words('One two, three. Four five six.', 1.0, 4.0)
        self.assertEqual([word['word'] for word in plain], ['One', 'two,', 'three.', 'Four', 'five', 'six.'])
        self.assertAlmostEqual(plain[2]['start'] - plain[1]['end'], 0.1, places=2)
        self.assertAlmostEqual(plain[3]['start'] - plain[2]['end'], STOP_PAUSE, places=2)
        broken = time_words('First line.\nSecond line.', 0.0, 3.0)
        self.assertAlmostEqual(broken[2]['start'] - broken[1]['end'], BREAK_PAUSE, places=2)

    def test_a_line_ending_in_an_ellipsis_is_held_before_the_next(self):
        class Plain:
            name, voice, label = 'fake', 'af_heart', 'Fake'

            def synthesize(self, lines):
                return [(tone(0.5), None) for _ in lines]

        with tempfile.TemporaryDirectory() as folder:
            result = narrate(Plain(), ['They opened the tent...', 'Empty.', 'Then the search began.'],
                             Path(folder) / 'v.wav', pauses=[0.2, 0.2, 0.2])
        lines = result['lines']
        self.assertAlmostEqual(lines[1]['start'] - lines[0]['end'], REVEAL_PAUSE, places=2)
        self.assertAlmostEqual(lines[2]['start'] - lines[1]['end'], 0.2, places=2)


class ChatterboxVoiceTests(unittest.TestCase):
    def test_lines_go_through_the_bridge_respelled_with_settings_and_come_back_with_real_pauses(self):
        bridge = FakeBridge()
        engine = chatterbox(bridge)
        engine.prepare()
        self.assertEqual(bridge.requests[0]['op'], 'load')
        self.assertEqual(engine.device, 'cuda')
        with tempfile.TemporaryDirectory() as folder:
            result = narrate(engine, ["Dyatlov's tent... empty.", 'Nobody came back.'], Path(folder) / 'v.wav')
        speak = bridge.requests[-1]
        self.assertEqual([item['text'] for item in speak['items']], ["Dyatloff's tent,", 'empty.', 'Nobody came back.'])
        settings = speak['settings']
        self.assertEqual((settings['seed'], settings['exaggeration'], settings['cfg_weight']), (1959, 0.6, 0.4))
        self.assertEqual(settings['reference'], str(Path(__file__).resolve()))
        self.assertNotIn('python', settings)
        # The captions keep the real spelling; the reveal pause is in the audio.
        self.assertEqual(result['lines'][0]['text'], "Dyatlov's tent... empty.")
        self.assertEqual((result['engine'], result['voice']), ('chatterbox', 'am_shadow'))
        first = len("Dyatloff's tent,") * 0.04 + REVEAL_PAUSE + len('empty.') * 0.04
        self.assertAlmostEqual(result['lines'][0]['end'], first, delta=0.08)
        self.assertEqual(engine.timings[-1]['lines'], 2)

    def test_long_pieces_are_sent_in_sentence_groups_with_a_glitch_limit(self):
        bridge = FakeBridge()
        engine = chatterbox(bridge)
        sentence = 'The search party climbed the slope and found the tent half buried in the snow. '
        engine.synthesize([sentence * 6])
        items = bridge.requests[-1]['items']
        self.assertGreater(len(items), 1)
        self.assertTrue(all(len(item['text']) <= voice.CHATTERBOX_CHUNK for item in items))
        self.assertTrue(all(item['max_seconds'] >= 4.0 for item in items))

    def test_the_builtin_voice_needs_no_reference_clip(self):
        bridge = FakeBridge()
        engine = chatterbox(bridge, settings={'reference': 'builtin'})
        engine.prepare()
        self.assertEqual(bridge.requests[0]['settings']['reference'], '')
        self.assertIn('own voice', engine.label)

    def test_a_bridge_that_fails_to_start_hands_over_to_kokoro(self):
        fallback = FakeFallback()
        engine = chatterbox(FakeBridge(fail_on={'load'}), fallback=fallback)
        engine.prepare()
        self.assertTrue(fallback.prepared)
        self.assertEqual(engine.name, 'kokoro')
        self.assertIn('Kokoro voice is used instead', engine.notes[-1])
        results = engine.synthesize(['One line.'])
        self.assertEqual(len(results), 1)
        self.assertEqual(fallback.calls, [['One line.']])

    def test_a_failure_mid_run_restarts_the_bridge_once_before_kokoro_takes_over(self):
        bridge, fallback = FakeBridge(fail_on={'speak'}, fail_times=1), FakeFallback()
        engine = chatterbox(bridge, fallback=fallback)
        engine.prepare()
        engine.synthesize(['First.'])  # Fails once, restarts, then works.
        self.assertEqual(engine.name, 'chatterbox')
        self.assertEqual(fallback.calls, [])
        self.assertEqual([request['op'] for request in bridge.requests], ['load', 'speak', 'load', 'speak'])
        bridge.fail_times = 2
        engine.synthesize(['Second.'])  # Fails twice: Kokoro takes over for good.
        self.assertEqual(engine.name, 'kokoro')
        self.assertEqual(fallback.calls, [['Second.']])
        engine.synthesize(['Third.'])
        self.assertEqual(fallback.calls, [['Second.'], ['Third.']])

    def test_a_missing_reference_clip_falls_back(self):
        fallback = FakeFallback()
        engine = chatterbox(FakeBridge(), fallback=fallback, settings={'reference': 'C:/no/such/clip.wav'})
        engine.prepare()
        self.assertEqual(engine.name, 'kokoro')

    def test_the_app_never_imports_chatterbox_or_torch_for_it(self):
        engine = chatterbox(FakeBridge())
        engine.prepare()
        engine.synthesize(['A line.'])
        self.assertNotIn('chatterbox', sys.modules)
        source = Path(voice.__file__).read_text(encoding='utf-8')
        self.assertNotIn('import chatterbox', source)
        self.assertNotIn('import torch', source)


class BridgeProcessTests(unittest.TestCase):
    """The real bridge script over a real pipe, with its tone backend (no torch, no model)."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bridge = ChatterboxBridge(sys.executable, log_path=self.folder / 'bridge.log')
        self.addCleanup(self.bridge.close)

    def test_load_and_speak_over_the_pipe(self):
        settings = {'backend': 'tone', 'seed': 3}
        loaded = self.bridge.request({'op': 'load', 'settings': settings}, timeout=60)
        self.assertEqual(loaded['device'], 'test')
        items = [{'text': 'Hello there.', 'out': str(self.folder / 'a.wav')},
                 {'text': 'A second line, a bit longer.', 'out': str(self.folder / 'b.wav'), 'max_seconds': 0.5}]
        reply = self.bridge.request({'op': 'speak', 'settings': settings, 'items': items}, timeout=60)
        self.assertEqual([item['retried'] for item in reply['items']], [False, True])
        self.assertAlmostEqual(len(voice.read_wav(self.folder / 'a.wav')) / SAMPLE_RATE, 0.6, places=2)
        with self.assertRaises(VoiceError):  # A bad request answers with an error and the bridge keeps serving.
            self.bridge.request({'op': 'speak', 'settings': {'backend': 'nope'}, 'items': items}, timeout=60)
        self.assertTrue(self.bridge.alive())
        self.bridge.close()
        self.assertFalse(self.bridge.alive())

    def test_progress_keeps_a_long_job_alive_and_a_stuck_item_is_caught(self):
        items = [{'text': f'Line {index}.', 'out': str(self.folder / f'{index}.wav')} for index in range(4)]
        began = time.monotonic()
        reply = self.bridge.request({'op': 'speak', 'settings': {'backend': 'tone', 'delay': 0.7}, 'items': items},
                                    timeout=2.0, step_timeout=2.0)  # 2.8 s in all, never 2 s without news.
        self.assertEqual(len(reply['items']), 4)
        self.assertGreater(time.monotonic() - began, 2.5)
        with self.assertRaisesRegex(VoiceError, 'too long'):
            self.bridge.request({'op': 'speak', 'settings': {'backend': 'tone', 'delay': 5}, 'items': items[:1]},
                                timeout=1.0, step_timeout=1.0)
        self.assertFalse(self.bridge.alive())  # A stuck bridge is stopped; the next request starts a new one.

    def test_a_dead_bridge_is_reported_not_waited_for(self):
        broken = ChatterboxBridge(sys.executable, script=self.folder / 'missing.py', log_path=self.folder / 'b.log')
        self.addCleanup(broken.close)
        began = time.monotonic()
        with self.assertRaises(VoiceError):
            broken.request({'op': 'load', 'settings': {}}, timeout=60)
        self.assertLess(time.monotonic() - began, 30)

    def test_a_missing_environment_is_a_voice_error(self):
        with self.assertRaises(VoiceError):
            ChatterboxBridge(self.folder / 'none.exe').request({'op': 'load'}, timeout=5)

    def test_the_chatterbox_voice_works_end_to_end_through_the_tone_bridge(self):
        settings = {'backend': 'tone', 'python': sys.executable, 'reference': 'builtin', 'seed': 1}
        engine = ChatterboxVoice('am_shadow', 1.0, fallback=FakeFallback(), settings=settings,
                                 bridge=self.bridge)
        with tempfile.TemporaryDirectory() as folder:
            result = narrate(engine, ['Picture this.', 'It was February... and freezing.'], Path(folder) / 'v.wav')
        self.assertEqual(result['engine'], 'chatterbox')
        self.assertGreater(result['duration'], 1.0)


@unittest.skipUnless(os.environ.get('YT_SHORTS_REAL_TTS') == '1' and voice.chatterbox_ready(),
                     'set YT_SHORTS_REAL_TTS=1 with Chatterbox installed in .tools/tts-venv')
class RealChatterboxTests(unittest.TestCase):
    def test_two_real_lines(self):
        engine = ChatterboxVoice('am_shadow', 1.0, fallback=FakeFallback())
        began = time.monotonic()
        engine.prepare()
        loaded = time.monotonic() - began
        self.assertIsNone(engine.failed, engine.notes)
        with tempfile.TemporaryDirectory() as folder:
            result = narrate(engine, ["Picture this. It's February 1959, and Igor Dyatlov's group is heading "
                                      'for Otorten.', 'They found the tent... empty.'], Path(folder) / 'v.wav')
        engine.close()
        timing = engine.timings[-1]
        print(f"\nChatterbox on {timing['device']}: load {loaded:.1f} s, {timing['speech_seconds']:.1f} s of speech "
              f"in {timing['seconds']:.1f} s ({timing['speech_seconds'] / max(timing['seconds'], 1e-6):.2f}x real time)")
        self.assertEqual(result['engine'], 'chatterbox')
        self.assertGreater(result['duration'], 4.0)


if __name__ == '__main__':
    unittest.main()
