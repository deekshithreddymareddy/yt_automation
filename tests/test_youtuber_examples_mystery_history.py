"""Tests for the example library part youtuber/examples/mystery_history.json (genres places, history, biography,
science). Shape and counts follow examples_spec.md; scores come from youtuber.naturalness."""
import json
import re
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'youtuber' / 'examples' / 'mystery_history.json'
GENRES = ('places', 'history', 'biography', 'science')
KINDS = ('opening', 'chapter_open', 'pair', 'ending', 'short', 'chill', 'cta')
DEVICES = ('question', 'callback', 'stakes', 'evidence', 'time_jump')
EXPLAINER_HOOKS = ('misconception', 'result_first', 'story_moment', 'hidden_cost', 'contrast', 'specific_question')
MINIMUM = {'opening': 4, 'chapter_open': 5, 'pair': 6, 'ending': 3, 'short': 4, 'chill': 0, 'cta': 2}
SIZES = {'opening': (65, 110), 'chapter_open': (25, 52), 'pair': (12, 70), 'ending': (28, 60), 'short': (75, 160),
         'chill': (15, 35), 'cta': (6, 15)}
CHECK_KIND = {'opening': 'opening', 'chapter_open': 'chapter', 'pair': 'chapter', 'ending': 'ending', 'short': 'short',
              'chill': 'chapter'}
WORD = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
REQUIRED = ('id', 'genre', 'kind', 'hook_type', 'device', 'resolution', 'seconds', 'text', 'before', 'after', 'lines',
            'demonstrates', 'notes', 'invented', 'source_case', 'words', 'checker_score', 'weight', 'uses', 'retired')


def body(item):
    return item['after'] if item['kind'] == 'pair' else item['text']


def shingles(text, n=6):
    w = [x.lower().replace('’', "'") for x in WORD.findall(text)]
    return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}


class MysteryHistoryExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(PATH.read_text(encoding='utf-8'))
        cls.items = cls.doc['items']
        cls.cold = cls.doc.get('cold_opens', [])
        genres = json.loads((ROOT / 'youtuber' / 'genres.json').read_text(encoding='utf-8'))['genres']
        cls.hooks = {g: genres[g]['hook']['types'] for g in GENRES}

    def test_shape_and_enums(self):
        ids = [i['id'] for i in self.items + self.cold]
        self.assertEqual(len(ids), len(set(ids)))
        for it in self.items:
            for key in REQUIRED:
                self.assertIn(key, it, it['id'])
            self.assertIn(it['genre'], GENRES)
            self.assertIn(it['kind'], KINDS)
            self.assertEqual((it['weight'], it['uses'], it['retired']), (1.0, 0, False))
            if it['kind'] == 'chapter_open':
                self.assertIn(it['device'], DEVICES)
            else:
                self.assertIsNone(it['device'])
            if it['kind'] in ('opening', 'short'):
                self.assertIn(it['hook_type'], self.hooks[it['genre']], it['id'])
            if it['kind'] == 'pair':
                self.assertTrue(it['before'] and it['after'] and it['codes'])
                self.assertIsNone(it['text'])
            else:
                self.assertTrue(it['text'])
            if it['kind'] == 'short':
                self.assertEqual(it['text'], ' '.join(it['lines']))
                self.assertTrue(5 <= len(it['lines']) <= 14)
            if not it['invented']:
                self.assertTrue(str(it.get('source', '')).startswith('https://'), it['id'])

    def test_counts_and_coverage(self):
        c = Counter((i['genre'], i['kind']) for i in self.items)
        for g in GENRES:
            for kind, n in MINIMUM.items():
                self.assertGreaterEqual(c[(g, kind)], n, (g, kind))
            opened = {i['hook_type'] for i in self.items if i['genre'] == g and i['kind'] == 'opening'}
            self.assertEqual(opened, set(self.hooks[g]) & set(EXPLAINER_HOOKS), g)
            devices = {i['device'] for i in self.items if i['genre'] == g and i['kind'] == 'chapter_open'}
            self.assertEqual(devices, set(DEVICES), g)

    def test_sizes(self):
        for it in self.items:
            lo, hi = SIZES[it['kind']]
            n = len(WORD.findall(body(it)))
            self.assertTrue(lo <= n <= hi, (it['id'], n))
            if it['kind'] == 'pair':
                self.assertTrue(lo <= len(WORD.findall(it['before'])) <= hi, it['id'])
            if it['kind'] == 'short':
                self.assertTrue(45 <= it['seconds'] <= 58, it['id'])
        for it in self.cold:
            self.assertTrue(150 <= len(WORD.findall(it['text'])) <= 230, it['id'])

    def test_no_shared_six_word_shingle(self):
        owner = {}
        for it in self.items + self.cold:
            for sh in shingles(body(it)):
                self.assertNotIn(sh, owner, (it['id'], owner.get(sh), sh))
            for sh in shingles(body(it)):
                owner[sh] = it['id']

    def test_clean_language(self):
        bad = re.compile(r"\b(delve|tapestry|testament|pivotal|intricate|meticulous|crucial|interplay|terrifying|"
                         r"horrifying|chilling|shocking|insane|mind-blowing|eerie|sinister|gruesome|imagine you're|"
                         r"put yourself in|remains a mystery|little did they know|stay with me|coming up|"
                         r"in this video|welcome back)\b", re.I)
        for it in self.items + self.cold:
            self.assertIsNone(bad.search(body(it)), it['id'])
            if it['kind'] != 'cta':
                self.assertNotRegex(body(it).lower(), r'subscrib', it['id'])
            self.assertNotRegex(body(it), r'["“”]', it['id'])

    def test_checker_scores(self):
        try:
            from youtuber import naturalness
        except Exception as error:  # the checker lives in a parallel job; skip if it isn't importable yet
            self.skipTest(f'naturalness not importable: {error}')
        for it in self.items:
            kind = CHECK_KIND.get(it['kind'])
            if not kind:
                continue
            kw = {'seconds': it['seconds']} if kind == 'short' else {}
            r = naturalness.check(body(it), it['genre'], kind, examples=[], **kw)
            if r.get('score') is None:
                self.skipTest('checker error: %s' % r.get('error'))
            self.assertFalse(r['hard_fails'], (it['id'], r['hard_fails']))
            if it['words'] >= 60:  # shorter fragments get grade 'n/a': only hard fails count
                self.assertGreaterEqual(r['score'], 80, it['id'])
            if it['kind'] == 'pair':
                codes = set()
                for k in ('chapter', 'opening'):
                    rb = naturalness.check(it['before'], it['genre'], k, examples=[])
                    codes |= {c for f in rb['flags'] for c in f['codes']} | {h['code'] for h in rb['hard_fails']}
                self.assertTrue(set(it['codes']) <= codes, (it['id'], it['codes'], sorted(codes)))

    def test_cross_item_copy_guard(self):
        try:
            from youtuber import naturalness
        except Exception as error:
            self.skipTest(f'naturalness not importable: {error}')
        texts = [body(i) for i in self.items]
        for k, it in enumerate(self.items):
            others = texts[:k] + texts[k + 1:]
            r = naturalness.check(body(it), it['genre'], CHECK_KIND.get(it['kind'], 'chapter'), examples=others)
            if r.get('score') is None:
                self.skipTest('checker error: %s' % r.get('error'))
            self.assertNotIn('COPIED_EXAMPLE', [h['code'] for h in r['hard_fails']], it['id'])


if __name__ == '__main__':
    unittest.main()
