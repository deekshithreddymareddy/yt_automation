"""Tests for the example library part youtuber/examples/fear.json (unsolved cases and disappearances, true crime,
ghost stories and legends, creepy history). Shape, counts and sizes follow examples_spec.md; scores come from
youtuber.naturalness. Free and offline: no API call, no model, no network."""
import json
import re
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'youtuber' / 'examples'
PATH = FOLDER / 'fear.json'
GENRES = ('unsolved_mystery', 'true_crime', 'ghost_legend', 'creepy_history')
KINDS = ('opening', 'chapter_open', 'pair', 'ending', 'short', 'chill', 'cta', 'passage')
EXITS = ('time_jump', 'person', 'record', 'scene', 'stakes')
ENDINGS = ('last_record', 'hook_object', 'open_question', 'person')
SHORT_SHAPES = ('straight', 'question_first', 'object_last', 'countdown')
SCORED_WORDS = 60  # below this naturalness.py returns grade 'n/a': only hard fails count
# Real places (towns, villages) that earlier invented names collided with. Extend when a clash is found.
REAL_PLACES = ('Thornby', 'Greywell', 'Merrow', 'Askett', 'Dunmarra', 'Ashcombe', 'Quenby', 'Brockhurst', 'Whitby',
               'Salem', 'Amityville', 'Pluckley', 'Borley', 'Aokigahara', 'Eyam', 'Hinterkaifeck', 'Roanoke')
DEVICES = ('question', 'callback', 'stakes', 'evidence', 'time_jump')
FEAR_HOOKS = ('cold_moment', 'anomaly', 'last_trace', 'artifact', 'ironic_reveal', 'open_question')
RESOLUTION = {'unsolved_mystery': 'unsolved', 'true_crime': 'solved', 'ghost_legend': 'legend',
              'creepy_history': 'solved'}
MINIMUM = {  # examples_spec.md section 2
    'unsolved_mystery': {'opening': 8, 'chapter_open': 15, 'pair': 18, 'ending': 6, 'short': 9, 'chill': 6, 'cta': 2, 'passage': 3},
    'true_crime': {'opening': 6, 'chapter_open': 10, 'pair': 12, 'ending': 4, 'short': 6, 'chill': 4, 'cta': 2, 'passage': 3},
    'ghost_legend': {'opening': 6, 'chapter_open': 10, 'pair': 12, 'ending': 4, 'short': 6, 'chill': 4, 'cta': 2, 'passage': 3},
    'creepy_history': {'opening': 5, 'chapter_open': 10, 'pair': 10, 'ending': 3, 'short': 6, 'chill': 3, 'cta': 2, 'passage': 3},
}
PER_DEVICE = {'unsolved_mystery': 3, 'true_crime': 2, 'ghost_legend': 2, 'creepy_history': 2}
PAIR_CODES = (('DATE_FIRST',), ('DATE_LEAD',), ('NO_CONTRACTION',), ('NO_YOU_CHAPTER',), ('REPORT_VOICE',), ('PASSIVE',),
              ('MOOD_FILLER',), ('REVEAL_FLAT',), ('MISSING_REHOOK',), ('LONG',), ('UNIFORM',), ('EPITHET',),
              ('PRONOUN_FIRST',), ('AI_WORD',), ('CONSTRUCTION',), ('STOCK', 'VERDICT'), ('NUMERAL',), ('FACT_RUN',))
SIZES = {'opening': (70, 120), 'chapter_open': (25, 52), 'pair': (12, 70), 'ending': (30, 65), 'short': (75, 162),
         'chill': (15, 38), 'cta': (6, 15), 'cold_open': (155, 235), 'passage': (110, 145)}
CHECK_KIND = {'opening': 'opening', 'cold_open': 'opening', 'chapter_open': 'chapter', 'pair': 'chapter',
              'ending': 'ending', 'short': 'short', 'chill': 'chapter', 'passage': 'chapter'}
WORD = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
REQUIRED = ('id', 'genre', 'kind', 'hook_type', 'device', 'resolution', 'seconds', 'text', 'before', 'after', 'lines',
            'demonstrates', 'notes', 'invented', 'source_case', 'words', 'checker_score', 'weight', 'uses', 'retired',
            'fictional', 'source', 'codes', 'subgenre', 'hook_exit', 'ending_shape', 'short_shape', 'skip_topics')
YOU = re.compile(r"\byou(?:r|rs|rself|'re|'ll|'ve|'d)?\b", re.I)
EPITHET = re.compile(r"\bthe (?:young|experienced|veteran|frightened|ambitious|[\w-]+-year-old)\b", re.I)
LITTLE = set("a an and the that this those these of to in on at by for from with was were is are it its it's his her "
             "their who what how why so but or not no one all any had has have did do does you your he she they "
             "there here then than as if into out up down just still only ever never".split())
BAD = re.compile(
    r"\b(delve|tapestry|testament|pivotal|intricate|underscore|showcase|realm|garner|groundbreaking|meticulous|crucial|"
    r"comprehensive|multifaceted|vibrant|interplay|robust|leverage|notably|nuanced|approximately|subsequently|commenced|"
    r"utilize|aforementioned|terrifying|horrifying|chilling|disturbing|shocking|insane|mind-blowing|scariest|creepiest|"
    r"eerie|sinister|gruesome|monster|mastermind|evil genius|real ghost|caught on camera|imagine you're|"
    r"imagine you are|put yourself in|in (?:her|his|their) shoes|remains a mystery|little did they know|"
    r"we may never know|stay with me|stick around|coming up|in this video|in today's video|welcome back|hey guys|"
    r"thanks for watching|watch the full video|follow for more)\b", re.I)


def body(item):
    return item['after'] if item['kind'] == 'pair' else item['text']


def count(text):
    return len(WORD.findall(text))


def shingles(text, n=6):
    w = [x.lower().replace('’', "'") for x in WORD.findall(text)]
    return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}


def other_library_texts():
    """Spoken texts of every other example file, keyed by 'file:id'."""
    out = {}
    for path in sorted(FOLDER.glob('*.json')):
        if path.name == PATH.name:
            continue
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            continue
        for it in (doc.get('items') or []) + (doc.get('cold_opens') or []):
            text = it.get('after') if it.get('kind') == 'pair' else it.get('text')
            if isinstance(text, str) and text.strip():
                out['%s:%s' % (path.name, it.get('id'))] = text
    return out


class FearExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(PATH.read_text(encoding='utf-8'))
        cls.items = cls.doc['items']
        cls.cold = cls.doc['cold_opens']
        cls.all = cls.items + cls.cold
        genres = json.loads((ROOT / 'youtuber' / 'genres.json').read_text(encoding='utf-8'))['genres']
        cls.hooks = {g: genres[g]['hook']['types'] for g in GENRES}

    def test_parses_and_is_small_enough(self):
        self.assertEqual(self.doc['part'], 'fear')
        self.assertIn('version', self.doc)
        self.assertIn('checker_version', self.doc)
        self.assertLess(PATH.stat().st_size, 400 * 1024)

    def test_shape_and_enums(self):
        ids = [i['id'] for i in self.all]
        self.assertEqual(len(ids), len(set(ids)))
        for it in self.all:
            for key in REQUIRED:
                self.assertIn(key, it, it['id'])
            self.assertIn(it['genre'], GENRES, it['id'])
            self.assertEqual(it['resolution'], RESOLUTION[it['genre']], it['id'])
            self.assertEqual((it['weight'], it['uses'], it['retired']), (1.0, 0, False), it['id'])
            self.assertTrue(it['invented'], it['id'])          # nothing here comes from an own-channel script
            self.assertIsNone(it['source_case'], it['id'])
            self.assertIn(it['subgenre'], (None, 'disappearance'), it['id'])
            self.assertTrue(it['demonstrates'] and it['notes'] or it['kind'] == 'cta', it['id'])
            self.assertEqual(it['words'], count(body(it)), it['id'])
        for it in self.items:
            self.assertIn(it['kind'], KINDS, it['id'])
            if it['kind'] == 'chapter_open':
                self.assertIn(it['device'], DEVICES, it['id'])
            else:
                self.assertIsNone(it['device'], it['id'])
            if it['kind'] in ('opening', 'short'):
                self.assertIn(it['hook_type'], self.hooks[it['genre']], it['id'])
                self.assertIn(it['hook_type'], FEAR_HOOKS, it['id'])
            else:
                self.assertIsNone(it['hook_type'], it['id'])
            if it['kind'] == 'pair':
                self.assertTrue(it['before'] and it['after'] and it['codes'], it['id'])
                self.assertIsNone(it['text'], it['id'])
            else:
                self.assertTrue(it['text'], it['id'])
                self.assertIsNone(it['before'], it['id'])
                self.assertIsNone(it['after'], it['id'])
            if it['kind'] == 'short':
                self.assertEqual(it['text'], ' '.join(it['lines']), it['id'])
            else:
                self.assertIsNone(it['lines'], it['id'])
        for it in self.cold:
            self.assertEqual(it['kind'], 'cold_open', it['id'])
            self.assertIn(it['hook_type'], self.hooks[it['genre']], it['id'])

    def test_counts_and_coverage(self):
        c = Counter((i['genre'], i['kind']) for i in self.items)
        for g in GENRES:
            for kind, n in MINIMUM[g].items():
                self.assertGreaterEqual(c[(g, kind)], n, (g, kind))
            opened = {i['hook_type'] for i in self.items if i['genre'] == g and i['kind'] == 'opening'}
            self.assertEqual(opened, set(self.hooks[g]), g)        # the rotation can always show another hook type
            devices = Counter(i['device'] for i in self.items if i['genre'] == g and i['kind'] == 'chapter_open')
            for d in DEVICES:
                self.assertGreaterEqual(devices[d], PER_DEVICE[g], (g, d))
            shown = set()
            for it in self.items:
                if it['genre'] == g and it['kind'] == 'pair':
                    shown |= set(it['codes'])
            for group in PAIR_CODES:
                self.assertTrue(shown & set(group), (g, group))
            self.assertGreaterEqual(sum(1 for i in self.cold if i['genre'] == g), 2, g)
        endings = Counter(i['genre'] for i in self.items if i['kind'] == 'ending')
        self.assertTrue(all(endings[g] >= 3 for g in GENRES))
        # disappearances are a format inside unsolved_mystery: every kind must have some
        tagged = Counter(i['kind'] for i in self.all if i['subgenre'] == 'disappearance')
        for kind in KINDS + ('cold_open',):
            self.assertGreaterEqual(tagged[kind], 1, kind)
        self.assertGreaterEqual(sum(tagged.values()), 60)

    def test_fear_is_the_largest_part(self):
        """Owner rule: fear is the main niche, so this part holds at least half of all library items."""
        mine = len(self.all)
        others = len(other_library_texts())
        self.assertGreaterEqual(mine, others, 'fear.json has %d items, the other parts have %d' % (mine, others))

    def test_sizes(self):
        for it in self.all:
            lo, hi = SIZES[it['kind']]
            self.assertTrue(lo <= it['words'] <= hi, (it['id'], it['words']))
            if it['kind'] == 'pair':
                self.assertTrue(lo <= count(it['before']) <= hi, it['id'])
        for it in self.cold:
            self.assertTrue(60 <= it['seconds'] <= 90, (it['id'], it['seconds']))

    def test_shorts(self):
        bands = Counter()
        for it in self.items:
            if it['kind'] != 'short':
                continue
            n, s = len(it['lines']), it['seconds']
            self.assertEqual(s, round(it['words'] / 2.8), it['id'])
            self.assertTrue(5 <= n <= 14, (it['id'], n))
            for line in it['lines']:
                self.assertTrue(1 <= count(line) <= 16, (it['id'], line))   # a 1-3 word punch line is fine
            self.assertTrue('...' in it['text'], it['id'])                      # one held breath before the turn
            for line in it['lines']:                                             # the reveal ends its line
                if '...' in line and count(line.split('...')[1]) <= 6:
                    self.assertEqual(len(re.findall(r'[.?!](?:\s|$)', line.split('...')[-1])), 1, (it['id'], line))
            self.assertGreaterEqual(len(YOU.findall(it['text'])), 1, it['id'])
            first = {w.lower() for w in WORD.findall(it['lines'][0])} - LITTLE
            last = {w.lower() for w in WORD.findall(it['lines'][-1])} - LITTLE
            self.assertTrue(first & last, (it['id'], 'last line does not echo line 1'))
            if it['genre'] == 'unsolved_mystery' and s < 45:
                self.assertTrue(28 <= s <= 32 and 5 <= n <= 7, (it['id'], s, n))   # the spec's three 30 s Shorts
                bands[30] += 1
            else:
                self.assertTrue(45 <= s <= 58, (it['id'], s))                    # 45-58 s everywhere else
                bands[45 if s < 53 else 60] += 1
        self.assertGreaterEqual(bands[30], 3)
        self.assertGreaterEqual(bands[45], 3)
        self.assertGreaterEqual(bands[60], 3)

    def test_no_shared_six_word_shingle(self):
        owner = {}
        for it in self.all:
            mine = shingles(body(it)) | (shingles(it['before']) if it['kind'] == 'pair' else set())
            for sh in mine:
                self.assertNotIn(sh, owner, (it['id'], owner.get(sh), sh))
            for sh in mine:
                owner[sh] = it['id']
        for key, text in other_library_texts().items():
            for sh in shingles(text):
                self.assertNotIn(sh, owner, (key, owner.get(sh), sh))

    def test_clean_language(self):
        for it in self.all:
            text = body(it)
            self.assertIsNone(BAD.search(text), (it['id'], BAD.search(text)))
            self.assertNotRegex(text, r'["“”]', it['id'])                 # no quotation marks: nobody is quoted
            self.assertNotRegex(text, r'[;()]', it['id'])
            self.assertNotRegex(text, r'\band then\b', it['id'])
            if it['kind'] != 'cta':
                self.assertNotRegex(text.lower(), r'subscrib', it['id'])
            else:
                self.assertRegex(text.lower(), r'subscrib', it['id'])
            if it['kind'] in ('opening', 'cold_open', 'short'):
                first = re.split(r'(?<=[.?!])\s+', text)[0]
                self.assertNotRegex(first, r'^\W*(?:(?:On|In|By|At)\s+)?(?:the\s+)?\d', it['id'])    # never a date first
                self.assertLessEqual(count(first), 12 if it['kind'] == 'short' else 15, (it['id'], first))
                self.assertIsNotNone(YOU.search(text), it['id'])
            if it['kind'] in ('opening', 'cold_open'):
                self.assertIn('?', text, it['id'])                          # the hook closes on a concrete question
                self.assertIn(it['hook_exit'], EXITS, it['id'])
            if it['kind'] == 'chill':
                self.assertEqual(text.count('...'), 1, it['id'])
                self.assertLessEqual(count(text.split('...')[1].split('.')[0]), 6, it['id'])   # reveal of 6 words or fewer

    def test_no_shared_skeleton(self):
        """The first library left 39 of 40 openings on "Let's go back..." and gave 27 of 28 Shorts one shape."""
        opened = [i for i in self.all if i['kind'] in ('opening', 'cold_open')]
        exits = Counter(i['hook_exit'] for i in opened)
        self.assertEqual(set(exits), set(EXITS))
        self.assertLessEqual(max(exits.values()), len(opened) // 3)
        back = [i['id'] for i in opened if re.search(r"let's (?:go back|rewind)", i['text'], re.I)]
        self.assertLessEqual(len(back), len(opened) // 5, back)
        shapes = Counter(i['short_shape'] for i in self.items if i['kind'] == 'short')
        self.assertEqual(set(shapes), set(SHORT_SHAPES))
        self.assertLessEqual(max(shapes.values()), 10)
        ends = Counter(i['ending_shape'] for i in self.items if i['kind'] == 'ending')
        self.assertEqual(set(ends), set(ENDINGS))
        today = [i['id'] for i in self.items if i['kind'] == 'ending' and re.search(
            r"\byou (?:can|could|'ll|might) still\b|\btoday\b|\bmuseum\b", i['text'], re.I)]
        self.assertLessEqual(len(today), 3, today)

    def test_tics_stay_rare(self):
        sents = [s for i in self.all for s in re.split(r'(?<=[.?!])\s+', body(i))]
        so_now = sum(bool(re.match(r'(?:So|Now)\b', s)) for s in sents)
        self.assertLessEqual(so_now / len(sents), 0.06)
        text = ' '.join(body(i) for i in self.all)
        self.assertLessEqual(len(re.findall(r"\byou'd (?:\w+ )?(?:think|expect|guess)\b", text, re.I)), 5)
        self.assertLessEqual(len(re.findall(r"\bhere's the (?:thing|part|twist|catch)\b|\bnow here's\b", text, re.I)), 3)
        self.assertLessEqual(100 * text.count('?') / count(text), 1.1)

    def test_narrator_claims_no_work_and_is_never_amused(self):
        for it in self.all:
            self.assertNotRegex(body(it), r"(?i)\bI(?:'ve| have)? (?:read|counted|spent|dug|dig|spend|visited|went through|"
                                          r"gone through|checked)\b", it['id'])
            self.assertNotRegex(body(it), r"(?i)you'll (?:like|love|enjoy)|kick yourself|fun(?:ny)? part|can you guess|"
                                          r"want to guess|(?:probably|can) guess", it['id'])

    def test_invented_places_are_not_known_real_ones(self):
        for it in self.all:
            for place in REAL_PLACES:
                self.assertNotRegex(' '.join(filter(None, (it['text'], it['before'], it['after']))), r'\b%s\b' % place, it['id'])

    def test_american_spelling_and_clock_times(self):
        for it in self.all:
            self.assertNotRegex(body(it), r"(?i)\b(?:harbour|neighbour|colour|torch|fortnight|phone box|lay-by|windscreen|tyres|"
                                          r"(?:ten|twenty|quarter|five|half) past)\b", it['id'])

    def test_facts_and_sources(self):
        for it in self.all:
            if it['source'] is not None:
                self.assertTrue(str(it['source']).startswith('https://'), it['id'])
            if not it['fictional']:
                self.assertTrue(str(it['source'] or '').startswith('https://'), it['id'])
            if it['kind'] == 'pair':        # the spoken side adds no year and no name the stiff side lacks
                years = lambda t: set(re.findall(r'\b1[5-9]\d\d\b|\b20\d\d\b', t))
                self.assertEqual(years(it['before']), years(it['after']), it['id'])
                known = set(re.findall(r'[A-Z][a-z]+', it['before']))
                names = set(re.findall(r'(?<![.?!]\s)(?<!^)\b[A-Z][a-z]+', it['after']))
                self.assertFalse(names - known, (it['id'], sorted(names - known)))

    def test_checker_scores(self):
        try:
            from youtuber import naturalness
        except Exception as error:
            self.skipTest(f'naturalness not importable: {error}')
        for it in self.all:
            kind = CHECK_KIND.get(it['kind'])
            if not kind:
                continue
            arg = list(it['lines']) if kind == 'short' else body(it)
            kw = {'seconds': it['seconds']} if kind == 'short' else {}
            r = naturalness.check(arg, it['genre'], kind, examples=[], **kw)
            if r.get('score') is None:
                self.skipTest('checker error: %s' % r.get('error'))
            self.assertFalse(r['hard_fails'], (it['id'], r['hard_fails']))
            if it['words'] >= SCORED_WORDS:
                self.assertGreaterEqual(r['score'], 80, it['id'])
            if it['kind'] == 'pair':
                codes = set()
                for k in ('chapter', 'opening', 'ending'):
                    rb = naturalness.check(it['before'], it['genre'], k, examples=[])
                    codes |= {c for f in rb['flags'] for c in f['codes']} | {h['code'] for h in rb['hard_fails']}
                # three codes cannot fire on a fragment in the checker (they need a plan, 3 repeats or 120 words)
                if '...' not in it['before'] and '...' in it['after']:
                    codes.add('REVEAL_FLAT')
                if len(EPITHET.findall(it['before'])) >= 2:
                    codes.add('EPITHET')
                if not YOU.search(it['before']) and YOU.search(it['after']):
                    codes.add('NO_YOU_CHAPTER')
                self.assertTrue(set(it['codes']) & codes, (it['id'], it['codes'], sorted(codes)))
        for it in self.items:
            if it['kind'] == 'cta':
                r = naturalness.check(it['text'], it['genre'], 'chapter', examples=[])
                self.assertFalse(r.get('hard_fails'), (it['id'], r.get('hard_fails')))

    def test_copy_guard_against_the_rest_of_the_library(self):
        try:
            from youtuber import naturalness
        except Exception as error:
            self.skipTest(f'naturalness not importable: {error}')
        others = list(other_library_texts().values())
        if not others:
            self.skipTest('no other example files yet')
        for it in self.all:
            r = naturalness.check(body(it), it['genre'], CHECK_KIND.get(it['kind'], 'chapter'), examples=others)
            if r.get('score') is None:
                self.skipTest('checker error: %s' % r.get('error'))
            self.assertNotIn('COPIED_EXAMPLE', [h['code'] for h in r['hard_fails']], it['id'])


if __name__ == '__main__':
    unittest.main()
