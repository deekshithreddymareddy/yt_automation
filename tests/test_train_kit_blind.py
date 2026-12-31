"""The blind test of the training kit: refused answers never reach the page, the page does not give the answer away, wins are counted."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'train'))

import blind_test as blind

SCENES = [f'The keeper climbed the stairs with a lamp. He opened the door and the room was empty. There were {n} chairs, and a cup was still on '
          f'the table.' for n in (12, 13, 14, 15)]


def good(messages, attempt):
    return 'So ' + messages[-1]['content'].replace('The keeper', 'the keeper').replace('. He opened', ', and he opened')


def other(messages, attempt):
    return messages[-1]['content'].replace('. There were', ', and there were')


def liar(messages, attempt):
    return good(messages, attempt).replace('12', '20')


class Pairs(unittest.TestCase):
    def test_both_questions_are_asked_and_the_side_is_random(self):
        pairs, report = blind.make_pairs(SCENES, good, other, random.Random(3))
        self.assertEqual(sorted(pair['against'] for pair in pairs), ['no rewrite'] * 4 + ['untrained'] * 4)
        self.assertEqual({pair['trained_is'] for pair in pairs}, {'a', 'b'})
        self.assertTrue(all(pair[pair['trained_is']].startswith('So the keeper') for pair in pairs))
        self.assertEqual(report['refused'], {'trained': 0, 'untrained': 0})

    def test_an_answer_that_changed_a_fact_is_not_shown(self):
        pairs, report = blind.make_pairs(SCENES, liar, other, random.Random(3))
        self.assertEqual(report['refused']['trained'], 1)
        self.assertFalse(any('20 chairs' in pair['a'] + pair['b'] for pair in pairs))
        self.assertIn('number lost: 12', ' '.join(report['reasons']))

    def test_two_equal_texts_are_not_a_question(self):
        self.assertEqual(blind.make_pairs(SCENES, lambda m, a: m[-1]['content'], other, random.Random(3))[0][0]['against'], 'untrained')

    def test_the_page_does_not_say_which_is_which(self):
        pairs, _ = blind.make_pairs(SCENES, good, other, random.Random(3))
        pairs[0]['a'] += ' </script><b>'
        text = blind.page(pairs, 'abc')
        for word in ('trained', 'against', 'http', 'no rewrite'):
            self.assertNotIn(word, text)
        self.assertEqual(text.count('</script>'), 2, 'a text cannot end the block')
        shown = text.split('type="application/json">')[1].split('</script>')[0]
        self.assertEqual([(row['a'], row['b']) for row in json.loads(shown)], [(pair['a'], pair['b']) for pair in pairs])


class Counting(unittest.TestCase):
    KEY = {'test': 'abc', 'report': {'scenes': 20, 'refused': {'trained': 2, 'untrained': 5}},
           'pairs': [{'id': n, 'against': 'no rewrite', 'trained_is': 'a' if n % 2 else 'b'} for n in range(1, 21)]}

    def picks(self, won: int, lost: int) -> dict:
        right = {str(pair['id']): pair['trained_is'] for pair in self.KEY['pairs']}
        wrong = {name: 'b' if side == 'a' else 'a' for name, side in right.items()}
        return {'test': 'abc', 'picks': {str(n): (right if n <= won else wrong)[str(n)] for n in range(1, won + lost + 1)}}

    def test_wins_and_the_verdict(self):
        table = blind.count(self.KEY, self.picks(15, 3))
        self.assertEqual(table['no rewrite'], {'trained_won': 15, 'trained_lost': 3, 'no_difference': 0, 'not_answered': 2, 'chance_if_equal': 0.004})
        self.assertIn('worth switching on', blind.verdict(table))
        self.assertIn('Leave it off', blind.verdict(blind.count(self.KEY, self.picks(10, 9))))
        self.assertIn('Too few', blind.verdict(blind.count(self.KEY, self.picks(6, 0))))
        with self.assertRaises(ValueError):
            blind.count(self.KEY, {'test': 'other', 'picks': {}})

    def test_no_picks_is_not_a_win(self):
        self.assertEqual((blind.chance(0, 0), blind.chance(1, 0)), (1.0, 0.5))

    def test_from_scenes_to_the_result(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(blind, 'ollama', lambda model: good if model == 'yt-story' else other):
            root = Path(folder)
            (root / 'scenes.txt').write_text('\n\n'.join(SCENES), encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(blind.main(['--out', str(root), 'make', '--scenes', str(root / 'scenes.txt')]), 0)
                key = json.loads((root / 'key.json').read_text(encoding='utf-8'))
                answers = {'test': key['test'], 'picks': {str(pair['id']): pair['trained_is'] for pair in key['pairs']}}
                (root / 'answers.json').write_text(json.dumps(answers), encoding='utf-8')
                self.assertEqual(blind.main(['--out', str(root), 'count', str(root / 'answers.json')]), 0)
            self.assertIn('"trained_won": 4', out.getvalue())
            self.assertNotIn('chairs', (root / 'key.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
