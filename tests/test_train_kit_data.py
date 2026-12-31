"""The dataset builder of the training kit: only people's own words as targets, a licence on every row, whole speakers held out.

The talk in these tests is made up for the tests and is never training data. No network: the archive is a small zip in memory.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'train'))

import build_dataset as data
import guard

TALK = ("Um, so my dad woke me up and he said, \"Get your boots, the river's up.\" And I, I didn't believe him, but I went out there and, uh, "
        "the water was already at the fence. We had two dogs back then, and the old one wouldn't come out of the barn, so my dad went in "
        "after him and I stood there with the lamp. It was probably four in the morning. And then the gate just went, it floated right "
        "past me, and I heard the dog before I saw him. My dad was carrying him like a baby. We got back up to the house and my mom had "
        "the stove going, and nobody said anything for a long time.")
SOURCE = {'name': 'Test talk', 'url': 'https://example.org/talk', 'licence': 'CC0 1.0', 'licence_url': 'https://example.org/licence', 'made_by': 'human'}


def turned(name: str, animal: str) -> str:
    """Another person's story: other words, so it is not thrown out as told before."""
    return (f"So {name} worked nights at the mill, and one night the lights went out and he couldn't find the door. He had a {animal} with him, and it "
            f"started pulling on his sleeve, so he followed it. They went down past the big saw and he put his hand out and there wasn't any "
            f"floor, the {animal} had stopped right there at the edge. And he stood there till it got light. He told my uncle about it, and my "
            f"uncle said the {animal} was never any good at anything else. {name} kept it for eleven years.")


class Folder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patch = mock.patch.object(data, 'VOICE_SAMPLE', self.root / 'no_sample.txt')
        patch.start()
        self.addCleanup(patch.stop)

    def source(self, name: str, files: dict, **changes) -> Path:
        folder = self.root / 'sources' / name
        folder.mkdir(parents=True)
        for file, text in files.items():
            (folder / file).write_text(text, encoding='utf-8')
        (folder / 'source.json').write_text(json.dumps({**SOURCE, **changes}), encoding='utf-8')
        return folder


class Cleaning(unittest.TestCase):
    def test_only_takes_words_out(self):
        said = data.clean(TALK)
        self.assertNotRegex(said.lower(), r'\bu[hm]\b|\bi, i\b')
        left = iter(guard._tokens(TALK.lower().replace('"', ' ')))
        words = [word for word in guard._tokens(said.lower().replace('"', ' ')) if word[0].isalpha()]
        self.assertTrue(all(any(word == other for other in left) for word in words), 'a word was added or moved')

    def test_restarts_and_notes(self):
        self.assertEqual(data.clean('And I ra, I ran home [laughter]. It was, it was late--'), 'And I ran home. It was late.')

    def test_no_word_is_changed_inside_a_longer_one(self):
        self.assertIn('took', data.flatten('And then he took me home.'))

    def test_the_flat_version_is_stiff_and_keeps_the_facts(self):
        said = data.clean(TALK)
        plain = data.flatten(said)
        self.assertEqual(guard.check(plain, said), [])
        self.assertIn('did not believe', plain)
        self.assertIn('father', plain)
        self.assertGreater(len(guard.sentences(plain)), len(guard.sentences(said)))
        self.assertIn('"Get your boots, the river\'s up."', plain, 'a quote is a fact and stays word for word')


class Stories(unittest.TestCase):
    def test_what_is_not_a_story_stays_out(self):
        self.assertTrue(data.story(data.clean(TALK)))
        self.assertFalse(data.story('I like that. It is nice. ' * 15), 'nothing happens')
        self.assertFalse(data.story(data.clean(TALK) + ' My name is Pat Smith.'), 'private')
        self.assertFalse(data.story('He ran.'), 'too short')


class Licences(Folder):
    def test_every_row_says_where_it_is_from(self):
        self.source('talk', {'one.txt': TALK})
        rows = data.rows_of(self.root / 'sources' / 'talk', set(), {})
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]['source'], rows[0]['licence'], rows[0]['licence_url']), ('Test talk', 'CC0 1.0', 'https://example.org/licence'))
        self.assertEqual(rows[0]['spoken'], data.clean(TALK), 'the target is the person\'s own words')

    def test_folders_that_may_not_be_used(self):
        for name, changes, about in (('ai', {'made_by': 'Claude'}, 'not said by a person'), ('nc', {'licence': 'CC BY-NC 4.0'}, 'does not allow'),
                                     ('nd', {'licence': 'CC BY-ND 3.0'}, 'does not allow'), ('yt', {'url': 'https://youtube.com/x'}, 'does not allow'),
                                     ('none', {'licence': ''}, 'does not say licence')):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, about):
                    data.source_of(self.source(name, {'one.txt': TALK}, **changes))
        (self.root / 'sources' / 'bare').mkdir()
        with self.assertRaisesRegex(ValueError, 'no source.json'):
            data.source_of(self.root / 'sources' / 'bare')
        report = data.build(self.root)
        self.assertEqual((sum(report['rows'].values()), len(report['refused_sources'])), (0, 6))
        self.assertFalse((self.root / 'dataset').exists())

    def test_the_owner_can_leave_a_row_out(self):
        folder = self.source('talk', {'one.txt': TALK})
        (folder / 'skip.txt').write_text(data.rows_of(folder, set(), {})[0]['id'], encoding='utf-8')
        why = {}
        self.assertEqual(data.rows_of(folder, set(), why), [])
        self.assertEqual(why, {'you put it in skip.txt': 1})

    def test_a_story_told_twice_counts_once(self):
        self.source('talk', {'one.txt': TALK, 'two.txt': TALK})
        report = data.build(self.root, write=False)
        self.assertEqual((sum(report['rows'].values()), report['dropped']), (1, {'told before': 1}))


class Split(Folder):
    def test_nobody_is_on_both_sides(self):
        rows = [{'group': f't/{person}', 'speaker': f't/{person}'} for person in range(30) for _ in range(3)]
        parts = data.split(rows)
        people = {name: {row['speaker'] for row in part} for name, part in parts.items()}
        self.assertEqual({name: len(who) for name, who in people.items()}, {'train': 24, 'check': 3, 'test': 3})
        self.assertFalse(people['train'] & people['check'] | people['train'] & people['test'] | people['check'] & people['test'])
        self.assertEqual(parts, data.split(rows), 'the same people every time')

    def test_the_owner_is_held_out_by_story(self):
        rows = [{'group': f'owner/{story}.txt', 'speaker': 'owner/owner'} for story in range(10)]
        self.assertEqual({name: len(part) for name, part in data.split(rows).items()}, {'train': 8, 'check': 1, 'test': 1})

    def test_clips_of_the_voice_sample_tool(self):
        """A clip that was thrown out leaves a hole, and nothing is glued together over it."""
        made = self.root / 'clips'
        made.mkdir()
        (made / 'PRIVATE.txt').write_text('Never share.', encoding='utf-8')
        (made / 'river.json').write_text(json.dumps({'clips': [
            {'text': TALK, 'start': 0, 'end': 40}, {'text': 'We slept.', 'start': 41, 'end': 42},
            {'text': turned('Walt', 'mule'), 'start': 60, 'end': 99}]}), encoding='utf-8')
        folder = self.root / 'sources' / 'owner'
        self.assertEqual(data.add_owner(made, folder), 1)
        self.assertEqual({file.name for file in folder.iterdir()}, {'river.txt', 'source.json'})
        rows = data.rows_of(folder, set(), {})
        self.assertEqual([('We slept.' in row['spoken'], 'mule' in row['spoken']) for row in rows], [(True, False), (False, True)])
        self.assertEqual({row['speaker'] for row in rows}, {'owner/owner'})

    def test_the_whole_way_with_the_owners_sample(self):
        self.source('talk', {f'{name}.txt': turned(name, animal) for name, animal in
                             (('Walt', 'mule'), ('Orrin', 'dog'), ('Edgar', 'goat'), ('Silas', 'pony'))})
        data.VOICE_SAMPLE.write_text(TALK, encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()) as out:
            data.main(['--data', str(self.root)])
        rows = [json.loads(line) for part in ('train', 'check', 'test')
                for line in (self.root / 'dataset' / f'{part}.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertIn('owner/owner', {row['speaker'] for row in rows})
        self.assertTrue(all(row['licence'] and row['source'] for row in rows))
        self.assertTrue(all(guard.check(row['plain'], row['spoken']) == [] for row in rows))
        self.assertIn('not to change how the model talks', out.getvalue(), 'a handful of rows is said to be too few')


LOGIC = '''<?xml version="1.0"?><cesAna xmlns="http://www.xces.org/schema/2003" version="1.0.4">{}</cesAna>'''


def logic_of(turns: list[tuple[str, str]]) -> tuple[str, str]:
    text, structs = '', ''
    for who, said in turns:
        structs += f'<struct type="turn" from="{len(text)}" to="{len(text) + len(said)}"><feat name="who" value="{who}"/></struct>'
        text += said + '\n'
    return text, LOGIC.format(structs)


class Charlotte(Folder):
    def archive(self) -> bytes:
        first, second = TALK.split(' It was probably')
        text, logic = logic_of([('IV', 'Tell me about the flood that you had when you were small.'), ('XX', first), ('IV', 'Uh-huh.'),
                                ('XX', 'It was probably' + second), ('IV', 'And did you ever go back there again after that?'), ('XX', 'No.')])
        out = io.BytesIO()
        with zipfile.ZipFile(out, 'w') as archive:
            base = 'OANC/data/spoken/face-to-face/charlotte/'
            archive.writestr(base + 'PersonA.txt', text)
            archive.writestr(base + 'PersonA-logical.xml', logic)
            archive.writestr(base + 'PersonA-np.xml', 'not needed')
            archive.writestr('OANC/data/written/slate/other.txt', 'not talk')
            archive.writestr('OANC/license.txt', 'the licence')
        return out.getvalue()

    def test_only_the_talk_the_turns_and_the_licence_are_taken(self):
        content = self.archive()
        asked = []

        def fetch(start, end):
            asked.append((start, end))
            return content[start:end + 1]
        folder = self.root / 'sources' / 'charlotte'
        with mock.patch.object(data.Ranged, 'BLOCK', 100):
            self.assertEqual(data.get_charlotte(folder, data.Ranged(len(content), fetch)), 1)
        self.assertEqual({file.name for file in folder.iterdir()}, {'PersonA.txt', 'PersonA-logical.xml', 'license.txt', 'source.json'})
        self.assertTrue(all(end - start < 100 for start, end in asked))
        rows = data.rows_of(folder, set(), {})
        self.assertEqual(len(rows), 1, 'a short "Uh-huh" does not break the story')
        self.assertNotIn('Tell me', rows[0]['spoken'])
        self.assertIn('commercial', rows[0]['licence'])

    def test_a_server_that_sends_too_little_is_an_error(self):
        with self.assertRaises(OSError):
            data.Ranged(50, lambda start, end: b'').read(10)


class AgreementTests(unittest.TestCase):
    def test_nothing_is_copied_or_fetched_without_a_typed_yes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'mine').mkdir()
            (root / 'mine' / 'a.txt').write_text('So I went down to the shop and nobody was there.', encoding='utf-8')
            for option in (['--add-owner', str(root / 'mine')], ['--get-charlotte']):
                with mock.patch('builtins.input', return_value='no'), mock.patch.object(data, 'get_charlotte', side_effect=AssertionError('fetched')), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                    data.main(['--data', str(root / 'data'), *option])
                self.assertFalse((root / 'data' / 'sources').exists())
            self.assertIn('answered yes on', data.agree('Yours?', ask=lambda question: ' YES '))

    def test_the_answer_and_the_speaker_go_with_the_texts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'clips').mkdir()
            (root / 'clips' / 'one.json').write_text(json.dumps({'agreed': 'Confirmed on Monday.', 'speaker': 'Ada', 'clips': [
                {'start': 0, 'end': 4, 'text': 'So I went home.'}]}), encoding='utf-8')
            data.add_owner(root / 'clips', root / 'owner', 'Yes on Tuesday.', outputs=root / 'none')
            source = json.loads((root / 'owner' / 'source.json').read_text(encoding='utf-8'))
            self.assertEqual((source['agreed'], source['speaker']), ('Yes on Tuesday. Confirmed on Monday.', 'Ada'))

    def test_a_script_of_this_app_is_not_the_owners_talk(self):
        script = 'He went down to the landing with the lamp in his hand and the gate was shut behind him before the rain came in from the west that night.'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'outputs' / 'autopilot' / 'r').mkdir(parents=True)
            (root / 'outputs' / 'autopilot' / 'r' / 'run.json').write_text(json.dumps({'shorts': [{'script': script}]}), encoding='utf-8')
            (root / 'mine').mkdir()
            (root / 'mine' / 'a.txt').write_text('Well. ' + script, encoding='utf-8')
            with self.assertRaises(SystemExit):
                data.add_owner(root / 'mine', root / 'owner', outputs=root / 'outputs')
            self.assertFalse((root / 'owner').exists())


if __name__ == '__main__':
    unittest.main()
