"""The checker's separation on the example library and on ordinary story sentences: good text passes, stiff text fails,
the hard gates stay quiet on normal sentences, and the free autofix never writes broken English. Free and offline."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from youtuber import naturalness as nat  # noqa: E402

FOLDER = ROOT / 'youtuber' / 'examples'
FILES = ('fear.json', 'mystery_history.json', 'other.json')
KIND = {'opening': 'opening', 'cold_open': 'opening', 'ending': 'ending', 'short': 'short'}
GOOD = ("Ellen's at the station by six, and you know why. She's got a bag with two oranges in it. The guard remembers "
        "her, because she asked if the heating was working. It wasn't. He told her to try the next carriage. Eleven "
        "minutes later the train pulls in at Wexcombe, and Ellen isn't on it. ")


def library():
    for name in FILES:
        doc = json.loads((FOLDER / name).read_text(encoding='utf-8'))
        for value in doc.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                yield from value


def hard(text, kind='chapter', genre='true_crime'):
    return {h['code'] for h in nat.check(text, genre, kind, examples=[])['hard_fails']}


def codes(text, kind='chapter', genre='true_crime'):
    return {c for f in nat.check(text, genre, kind, examples=[])['flags'] for c in f['codes']}


class LibraryCalibration(unittest.TestCase):
    def test_every_spoken_text_passes(self):
        seen = 0
        for item in library():
            if item['kind'] == 'cta':
                continue
            text = item['lines'] if item['kind'] == 'short' else item['after'] if item['kind'] == 'pair' else item['text']
            result = nat.check(text, item['genre'], KIND.get(item['kind'], 'chapter'), examples=[],
                               **({'seconds': item['seconds']} if item['kind'] == 'short' else {}))
            self.assertEqual(result['hard_fails'], [], item['id'])
            self.assertTrue(result['passed'], item['id'])
            seen += 1
        self.assertGreater(seen, 450)

    def test_stiff_side_scores_lower(self):
        pairs = [i for i in library() if i['kind'] == 'pair']
        lower = sum(nat.check(p['before'], p['genre'], 'chapter', examples=[])['score']
                    < nat.check(p['after'], p['genre'], 'chapter', examples=[])['score'] for p in pairs)
        self.assertGreaterEqual(lower / len(pairs), 0.95)

    def test_joined_stiff_text_fails(self):
        for genre in ('unsolved_mystery', 'true_crime', 'ghost_legend', 'creepy_history', 'history', 'science'):
            joined = ' '.join(i['before'] for i in library() if i['kind'] == 'pair' and i['genre'] == genre)
            self.assertFalse(nat.check(joined, genre, 'long', examples=[])['passed'], genre)


class HardGates(unittest.TestCase):
    def test_ordinary_sentences_do_not_fail(self):
        for line in ('That night she heard footsteps coming up the stairs.',
                     'Later on that night, the phone at the station rang again.',
                     "So let's look at what the police actually had.", 'The worst of it was still ahead.',
                     'At first, though, nobody noticed.', 'They sent her to the county insane asylum.',
                     'It was too graphic to print.', 'The first bell rang at six.'):
            self.assertEqual(hard(GOOD + line), set(), line)

    def test_claimed_work_and_amusement_fail(self):
        for line, code in (("I've read the inquiry papers twice.", 'CLAIMED_ACTION'),
                           ('I spent weeks in the archive.', 'CLAIMED_ACTION'),
                           ("Here's the part you'll enjoy.", 'FUN_TONE'), ('More on that later.', 'STALL'),
                           ("You'll hear his sentence in a moment.", 'STALL')):
            self.assertIn(code, hard(GOOD + line), line)
        self.assertNotIn('FUN_TONE', hard(GOOD + "Here's the part you'll enjoy.", genre='science'))

    def test_style_tics_are_flagged_but_never_pay_for_a_rewrite(self):
        self.assertIn('OPENER_TIC', codes("So the train pulls in. So the guard walks back. So he looks at the rack. "
                                          "Now he calls the station. It's six. She isn't there. You know that by now."))
        self.assertIn('EXPECT_TIC', codes(GOOD + "You'd expect a note. There wasn't one. You'd think he'd call. He didn't."))
        self.assertIn('REVEAL_NOT_LAST', codes("It was locked... from the inside. He'd left the key on the hook.\nShe waits."))
        self.assertTrue(nat.FREE_ONLY <= nat.FIXABLE)


class AutofixEnglish(unittest.TestCase):
    def test_no_broken_contractions(self):
        for line in ('The guards would not let us into the building at all.', 'They know exactly who you are and where you live.',
                     'Nobody could say what it is or where it came from.', 'He asked how far away they are now on the map.'):
            fixed = nat.autofix(line)[0]
            for wrong in ("let's into", "you're and", "it's or", "they're now"):
                self.assertNotIn(wrong, fixed)
        self.assertEqual(nat.autofix('It is a small town and they did not talk.')[0], "It's a small town and they didn't talk.")


if __name__ == '__main__':
    unittest.main()
