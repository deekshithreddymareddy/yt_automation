"""tools/voice_sample: the owner's recording turned into the voice sample, and into clips. Offline, with a fake Whisper."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import voice

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'voice_sample' / 'voice_sample.py'
spec = importlib.util.spec_from_file_location('voice_sample_tool', SCRIPT)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

STORY = ("So I was, um, walking home, and it's late, and there's nobody around at all. It rained. And I see this cat, you know, "
         "just sitting there on the wall, uh, and it doesn't move when I come up to it. I stopped. Then the light went out, but I "
         "wasn't scared, because the cat wasn't either. ")


def spoken(text: str, rate: int = 24000):
    """(audio, words): 0.2 s of tone a word, 0.1 s of nothing between words, 0.6 s after a full stop, 0.3 s at a comma."""
    audio, words, at = [np.zeros(rate // 2)], [], 0.5
    for word in text.split():
        audio.append(0.4 * np.sin(2 * np.pi * 150 * np.arange(rate // 5) / rate))
        words.append({'word': word, 'start': round(at, 3), 'end': round(at + 0.2, 3), 'probability': 0.95})
        rest = 0.6 if word[-1] in '.!?' else 0.3 if word[-1] == ',' else 0.1
        audio.append(np.zeros(round(rest * rate)))
        at += 0.2 + rest
    return np.concatenate(audio).astype(np.float32), words


class FakeWhisper:
    def __init__(self, words, language='en'):
        self.words, self.language, self.calls = words, language, 0

    def transcribe(self, audio, **options):
        self.calls += 1
        rows = [SimpleNamespace(word=' ' + word['word'], start=word['start'], end=word['end'], probability=word['probability'])
                for word in self.words]
        return iter([SimpleNamespace(words=rows)]), SimpleNamespace(language=self.language)


class Tool(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.wav, self.target = self.folder / 'my story.wav', self.folder / 'voice_sample.txt'

    def run_tool(self, text, *options, answer='yes', language='en', files=None):
        audio, words = spoken(text)
        voice.write_wav(self.wav, audio)
        self.model = FakeWhisper(words, language)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = tool.main([*map(str, files or [self.wav]), '--out', str(self.target), *options], ask=lambda _: answer, model=self.model)
        return code, said.getvalue()


class Sample(Tool):
    def test_it_saves_200_to_300_words_as_they_were_said(self):
        code, said = self.run_tool(STORY * 9)
        self.assertEqual(code, 0, said)
        text = self.target.read_text(encoding='utf-8')
        self.assertTrue(200 <= len(text.split()) <= 300, len(text.split()))
        self.assertIn("it's late, and there's nobody around", text)  # Contractions and joining words stay.
        self.assertIn('you know,', text)
        self.assertNotRegex(text, r'\b(?:um|uh)\b')
        self.assertTrue(text.strip().endswith('.'))

    def test_the_fillers_stay_when_asked_for(self):
        self.run_tool(STORY * 4, '--keep-fillers')
        self.assertIn('um,', self.target.read_text(encoding='utf-8'))

    def test_a_no_stops_it_before_the_recording_is_heard(self):
        for answer in ('no', '', 'maybe'):
            code, said = self.run_tool(STORY * 5, answer=answer)
            self.assertEqual((code, self.model.calls, self.target.exists()), (1, 0, False))
            self.assertIn('nothing was saved', said)

    def test_too_few_words_saves_nothing_and_says_how_much_more(self):
        code, said = self.run_tool(STORY)
        self.assertEqual((code, self.target.exists()), (1, False))
        self.assertRegex(said, r'Record about \d+ seconds more')

    def test_two_short_recordings_make_one_sample(self):
        code, _ = self.run_tool(STORY * 2, files=[self.wav, self.wav])
        self.assertEqual(code, 0)

    def test_another_language_is_not_saved(self):
        code, said = self.run_tool(STORY * 5, language='te')
        self.assertEqual((code, self.target.exists()), (1, False))
        self.assertIn('--language en', said)

    def test_the_sample_before_is_kept(self):
        self.target.write_text('older words\n', encoding='utf-8')
        self.run_tool(STORY * 5)
        self.assertEqual((self.folder / 'voice_sample.previous.txt').read_text(encoding='utf-8'), 'older words\n')

    def test_a_wrong_file_is_said_plainly(self):
        for name, wanted in (('gone.m4a', 'There is no file'), ('notes.txt', 'not a kind of recording')):
            (self.folder / 'notes.txt').write_text('x', encoding='utf-8')
            code, said = self.run_tool(STORY, files=[self.folder / name])
            self.assertEqual(code, 1)
            self.assertIn(wanted, said)
        (self.folder / 'broken.mp3').write_bytes(b'not sound')
        code, said = self.run_tool(STORY, files=[self.folder / 'broken.mp3'])
        self.assertIn('could not be read', said)

    def test_the_report_counts_what_was_said(self):
        audio, words = spoken(STORY * 5)
        found = tool.style(words, tool.rests(audio, 24000), words[-1]['end'] - words[0]['start'])
        size = found['sentence_words']
        self.assertEqual((size['shortest'], size['short_share']), (2, 0.4))
        self.assertGreaterEqual(size['longest'], 20)
        self.assertEqual(dict(found['joining_words'])['and'], 20)
        self.assertEqual(dict(found['contractions'])["wasn't"], 10)
        self.assertEqual((found['um_and_uh'], dict(found['habits'])['you know']), (10, 5))
        self.assertAlmostEqual(found['pauses']['longest'], 0.6, delta=0.05)
        self.assertEqual(found['pauses']['count'], sum(word['word'][-1] in '.,' for word in words[:-1]))
        self.assertTrue(150 < found['words_a_minute'] < found['words_a_minute_without_pauses'] < 260)
        self.assertEqual(len(tool.report_lines(found)), 9)

    def test_a_word_whisper_cut_in_two_is_one_word(self):
        rows = [SimpleNamespace(word=text, start=at, end=at + 0.2, probability=0.9) for at, text in enumerate((' seven', ' o', "'clock"))]
        model = SimpleNamespace(transcribe=lambda audio, **_: (iter([SimpleNamespace(words=rows)]), SimpleNamespace(language='en')))
        self.assertEqual([word['word'] for word in tool.transcribe(model, None)[0]], ['seven', "o'clock"])

    def test_a_word_heard_twice_at_a_window_edge_is_kept_once(self):
        rows = [SimpleNamespace(word=text, start=start, end=start + 0.2, probability=sure) for text, start, sure in (
            (' funny', 1.0, 0.99), (' Funny', 1.2, 0.4), (' I,', 1.6, 0.9), (' I', 1.8, 0.9))]
        model = SimpleNamespace(transcribe=lambda audio, **_: (iter([SimpleNamespace(words=rows)]), SimpleNamespace(language='en')))
        self.assertEqual([word['word'] for word in tool.transcribe(model, None)[0]], ['funny', 'I,', 'I'])

    def test_a_possessive_is_not_a_contraction(self):
        words = [{'word': word, 'start': n, 'end': n + 0.2, 'probability': 1} for n, word in enumerate("My cousin's dog isn't there, it's gone.".split())]
        self.assertEqual(dict(tool.style(words, [], 7.0)['contractions']), {"isn't": 1, "it's": 1})


class Clips(Tool):
    def test_a_long_recording_becomes_clean_clips_with_their_words(self):
        audio, words = spoken(STORY * 12)
        out = self.folder / 'clips'
        self.run_tool(STORY * 12, '--clips', '--out', str(out))
        rows = [line.split('|') for line in (out / 'metadata.csv').read_text(encoding='utf-8').splitlines()]
        self.assertGreater(len(rows), 8)
        self.assertEqual(' '.join(text for _, text in rows), (STORY * 12).strip())  # Every word once, "um" and all.
        for name, text in rows:
            clip = voice.read_wav(out / name)
            seconds = len(clip) / 24000
            self.assertTrue(2.9 <= seconds <= 12.1, seconds)
            self.assertLess(float(np.max(np.abs(np.concatenate([clip[:700], clip[-700:]])))), 0.01)  # Cut in a silence.
        self.assertTrue((out / 'PRIVATE.txt').is_file())
        self.assertEqual((out / '.gitignore').read_text(encoding='utf-8'), '*\n')
        self.assertIn('confirmed', json.loads((out / 'my_story.json').read_text(encoding='utf-8'))['agreed'])
        self.run_tool(STORY * 12, '--clips', '--out', str(out))  # Cut again: replaced, not doubled.
        self.assertEqual(len((out / 'metadata.csv').read_text(encoding='utf-8').splitlines()), len(rows))

    def test_a_clip_that_would_teach_noise_is_left_out(self):
        clean, _ = spoken(STORY)
        rng = np.random.default_rng(3)
        self.assertIsNone(tool.clip_problem(clean, 0.9))
        self.assertIn('certain', tool.clip_problem(clean, 0.3))
        self.assertIn('noise', tool.clip_problem(clean + rng.normal(0, 0.1, len(clean)), 0.9))
        self.assertIn('loud', tool.clip_problem(np.clip(clean * 6, -1, 1), 0.9))
        self.assertIn('quiet', tool.clip_problem(clean * 0.005, 0.9))

    def test_the_default_folder_is_never_published(self):
        ignored = (tool.ROOT / '.gitignore').read_text(encoding='utf-8').split()
        self.assertIn(tool.CLIPS_DIR.relative_to(tool.ROOT).parts[0] + '/', ignored)


if __name__ == '__main__':
    unittest.main()
