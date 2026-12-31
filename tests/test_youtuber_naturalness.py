"""The free naturalness checker (youtuber/naturalness.py): the first long video (Dyatlov, run 34a0f272) reads like a
documentary and fails; its 25-line gap rewrite passes and scores at least 20 points higher; the hard gates, the
autofix fact lock, the write-time adapters, robustness, speed and determinism. Offline: no network, no GPU, no Claude.
"""
import json
import os
from pathlib import Path
import statistics
import time
import unittest

from youtuber import naturalness as nat

ROOT = Path(__file__).resolve().parents[1]
SRT = ROOT / 'outputs' / 'autopilot' / '34a0f2721d3d4928a7022377190e6946' / 'captions1.srt'
PAIRS = ROOT / 'youtuber' / 'data' / 'dyatlov_before_after.json'
EXAMPLES = ROOT / 'youtuber' / 'data' / 'examples.json'

# An original passage written for this test (an invented lighthouse case, not any creator's script): the voice the
# checker should reward. 'you', contractions, a question, signposts, a held pause, short and long lines mixed.
GOOD = """The lamp was still turning when the supply boat pulled up to the rock. Nobody was there to catch the rope.

Now, you'd expect a note, or a broken window, or at least a coat missing from the hook. There's nothing like that. \
The kettle's cold. The logbook's open on the table, and the last entry is just the weather, written in the keeper's \
usual neat hand.

So where do three grown men go on an island you can walk across in four minutes?

Here's what we actually know. The relief crew searched every room, then the shed, then the landing stage. Two of the \
oilskin coats were gone. The third was still hanging by the door. And that matters, because nobody walked out into a \
winter gale without one.

Let's go back two weeks, to the day the last boat left them there. The skipper said all three looked fine. Tired, \
maybe. A little short with each other. But fine.

Hold on to that coat, because it's going to come back.

The crew climbed down to the west landing next. The iron railing was bent. Ropes that should've been coiled in a box \
were hanging over the rocks... soaked through.

Think about what that means. Something came up over a landing that sits forty metres above the water. Was it a wave? \
That's the answer most people land on. But it doesn't explain the third coat, and it doesn't explain why the lamp \
kept burning for days with nobody there to trim it."""


def codes(result):
    return {code for flag in result['flags'] for code in flag['codes']}


def hard(result):
    return {item['code'] for item in result['hard_fails']}


def pairs():
    path = PAIRS if PAIRS.exists() else None
    if path is None:
        raise unittest.SkipTest('dyatlov_before_after.json not present')
    return json.loads(path.read_text(encoding='utf-8'))


class DyatlovIsDocumentary(unittest.TestCase):
    """Acceptance test 1: the first real video's narration fails as a documentary read."""

    @classmethod
    def setUpClass(cls):
        if not SRT.exists():
            raise unittest.SkipTest('Dyatlov captions1.srt not present')
        cls.text = nat.from_srt(SRT)
        cls.minutes = nat.srt_minutes(SRT)
        cls.result = nat.check(cls.text, 'unsolved_mystery', 'long', minutes=cls.minutes, examples=[])

    def test_documentary_numbers(self):
        r, m = self.result, self.result['metrics']
        self.assertIsNone(r.get('error'))
        self.assertEqual(m['you_per_100w'], 0)
        self.assertLess(m['contractions_per_100w'], 0.5)
        self.assertIn('DATE_FIRST', hard(r))
        self.assertIn('DOCUMENTARY', hard(r))
        self.assertLess(r['score'], 55)
        self.assertIn(r['grade'], ('stiff', 'documentary'))
        self.assertFalse(r['passed'])
        self.assertEqual(r['verdict'], 'fail')

    def test_srt_parsing_and_pace(self):
        self.assertNotIn('-->', self.text)
        self.assertTrue(self.text.startswith('On 26 February 1959'))
        self.assertGreater(self.result['metrics']['words'], 1200)
        self.assertTrue(9 < self.minutes < 11)
        self.assertTrue(130 < self.result['metrics']['wpm_estimate'] < 170)

    def test_flags_name_the_sentences_to_fix(self):
        r = self.result
        for flag in r['flags']:
            self.assertTrue({'sentence', 'problem', 'hint', 'codes', 'i', 'chapter'} <= set(flag))
            self.assertTrue(flag['sentence'] and flag['problem'] and flag['hint'])
        found = codes(r)
        for expected in ('REPORT_VOICE', 'PASSIVE', 'DATE_LEAD', 'MOOD_FILLER', 'NO_YOU_CHAPTER'):
            self.assertIn(expected, found)
        self.assertTrue(r['rewrite']['needed'])
        self.assertLessEqual(len(r['rewrite']['brief']), 1500)
        self.assertTrue(r['rewrite']['brief'].endswith('Keep every name, number, date and quote exactly; add nothing new.'))
        self.assertLessEqual(len(r['rewrite']['targets']), 25)
        self.assertTrue(r['summary'].startswith('checker: '))

    def test_the_quote_in_single_quotes_is_not_narration(self):
        quoted = [s for s in nat.sentences(self.text) if s.quoted_spans]
        self.assertTrue(quoted)
        self.assertTrue(any('did not want' in q for s in quoted for q in s.quoted_spans))
        flagged = [f for f in self.result['flags'] if 'did not want' in f['sentence']]
        self.assertFalse(any('NO_CONTRACTION' in f['codes'] for f in flagged))


class GapRewriteIsBetter(unittest.TestCase):
    """Acceptance test 2 (and the calibration rule): the 25 'before' lines fail, the 25 'after' lines pass."""

    @classmethod
    def setUpClass(cls):
        data = pairs()
        cls.before = nat.check(' '.join(p['before'] for p in data), 'unsolved_mystery', 'chapter', examples=[])
        cls.after = nat.check(' '.join(p['after'] for p in data), 'unsolved_mystery', 'chapter', examples=[])

    def test_after_beats_before(self):
        b, a = self.before, self.after
        self.assertGreaterEqual(a['score'], b['score'] + 20)
        self.assertEqual(a['hard_fails'], [])
        self.assertGreaterEqual(a['metrics']['contractions_per_100w'], 2.0)
        self.assertGreater(a['metrics']['questions_per_300w'], b['metrics']['questions_per_300w'])

    def test_before_fails_after_passes(self):
        self.assertFalse(self.before['passed'])
        self.assertIn('DOCUMENTARY', hard(self.before))
        self.assertTrue(self.after['passed'])
        self.assertGreaterEqual(self.after['score'], 70)

    def test_same_as_long_kind(self):
        data = pairs()
        before = nat.check(' '.join(p['before'] for p in data), 'fear', 'long', examples=[])
        after = nat.check(' '.join(p['after'] for p in data), 'fear', 'long', examples=[])
        self.assertFalse(before['passed'])
        self.assertTrue(after['passed'])
        self.assertEqual(before['genre'], 'unsolved_mystery')

    def test_report_lines_are_flagged_before_not_after(self):
        before_report = sum('REPORT_VOICE' in f['codes'] for f in self.before['flags'])
        after_report = sum('REPORT_VOICE' in f['codes'] for f in self.after['flags'])
        self.assertGreater(before_report, after_report)
        self.assertIn('MOOD_FILLER', codes(self.before))
        self.assertNotIn('MOOD_FILLER', codes(self.after))


class GoodVoicePasses(unittest.TestCase):
    def test_original_good_passage_scores_high(self):
        for kind in ('long', 'opening', 'chapter'):
            r = nat.check(GOOD, 'unsolved_mystery', kind, examples=[])
            self.assertEqual(r['hard_fails'], [], kind)
            self.assertGreaterEqual(r['score'], 80, kind)
            self.assertTrue(r['passed'], kind)

    def test_every_genre_key_runs(self):
        for genre in ('fear', 'explainer', 'true_crime', 'ghost_legend', 'history', 'listicle', 'space', 'nonsense'):
            r = nat.check(GOOD, genre, 'long', examples=[])
            self.assertIsNone(r.get('error'), genre)
            self.assertIsInstance(r['score'], int)


class Units(unittest.TestCase):
    """Acceptance test 3."""

    def test_date_first(self):
        self.assertIn('DATE_FIRST', hard(nat.check('On 26 February 1959, a student found a tent.', 'fear', 'long',
                                                   examples=[])))
        # a date behind "It's" is still a date-led hook (playbook H1 and H9)
        self.assertIn('DATE_FIRST', hard(nat.check("It's February 26th, 1959, and a student has just found a "
                                                   "tent.", 'fear', 'long', examples=[])))
        for fine in ('At 3 a.m., the phone rang.', 'April Denholm was eight years old.',
                     'The 911 call lasted eleven seconds.', 'The first bell rang at six.'):
            self.assertNotIn('DATE_FIRST', hard(nat.check(fine, 'fear', 'long', examples=[])), fine)
        self.assertNotIn('DATE_FIRST', hard(nat.check('Marcus found the tent first.', 'fear', 'long', examples=[])))

    def test_greeting(self):
        self.assertIn('GREETING', hard(nat.check("Hey guys, welcome back. Today we're looking at a tent.", 'fear',
                                                 'opening', examples=[])))
        self.assertNotIn('GREETING', hard(nat.check('History has a way of hiding things.', 'history', 'opening',
                                                    examples=[])))

    def test_invented_quote(self):
        text = 'Then the radio crackled. "We are leaving the tent now," the last message said.'
        r = nat.check(text, 'fear', 'chapter', sources='The group never used a radio.', examples=[])
        self.assertIn('INVENTED_QUOTE', hard(r))
        ok = nat.check(text, 'fear', 'chapter', sources='Log: "We are leaving the tent now," it said.', examples=[])
        self.assertNotIn('INVENTED_QUOTE', hard(ok))
        unverified = nat.check(text, 'fear', 'chapter', examples=[])
        self.assertNotIn('INVENTED_QUOTE', hard(unverified))
        self.assertIn('QUOTE_UNVERIFIED', codes(unverified))

    def test_copied_example(self):
        example = 'The search team counted the footprints in the frozen crust that morning.'
        text = 'So here we are. The search team counted the footprints in the frozen crust before noon.'
        self.assertIn('COPIED_EXAMPLE', hard(nat.check(text, 'fear', 'chapter', examples=[example])))
        self.assertNotIn('COPIED_EXAMPLE', hard(nat.check(text, 'fear', 'chapter', examples=[])))

    def test_signposts_are_not_copies(self):
        example = 'And this is the part that bothers me about the ferry.'
        text = 'And this is the part that bothers me about the night shift. Nobody signed out.'
        self.assertNotIn('COPIED_EXAMPLE', hard(nat.check(text, 'fear', 'chapter', examples=[example])))

    def test_short_emphasis_keeps_full_form(self):
        r = nat.check('They did not come back.', 'fear', 'chapter', examples=[])
        self.assertNotIn('NO_CONTRACTION', codes(r))
        r = nat.check('The searchers did not find the last four hikers until May.', 'fear', 'chapter', examples=[])
        self.assertIn('NO_CONTRACTION', codes(r))

    def test_autofix(self):
        fixed, log = nat.autofix('He did not know it is late.')
        self.assertEqual(fixed, "He didn't know it's late.")
        self.assertEqual(len(log), 2)
        text = ('In conclusion, it is approximately 30 kilometres from Vizhai. They did not come back. That is what '
                'it is. "We are not lost," Igor wrote on 2 February.')
        fixed, log = nat.autofix(text)
        self.assertTrue(fixed.startswith("It's about 30 kilometres from Vizhai."))
        self.assertIn('They did not come back.', fixed)           # emphasis kept
        self.assertIn('That is what it is.', fixed)               # 'it is' ends the sentence: kept
        self.assertIn('"We are not lost," Igor wrote on 2 February.', fixed)  # quotes untouched
        for word in ('30', 'Vizhai', 'Igor', '2', 'February'):
            self.assertIn(word, fixed)
        self.assertEqual(nat.autofix(['It is cold.', 'We are not done yet, it is clear.'])[0],
                         ['It is cold.', "We're not done yet, it's clear."])

    def test_autofix_is_idempotent_and_safe(self):
        once, _ = nat.autofix(GOOD)
        twice, log = nat.autofix(once)
        self.assertEqual(once, twice)
        self.assertEqual(log, [])
        self.assertEqual(nat.autofix('')[0], '')

    def test_cta_early(self):
        text = ('Before we start, subscribe so you never miss a case. A tent was cut open from the inside, and nine '
                'people walked away from it into the dark.')
        self.assertIn('CTA_EARLY', hard(nat.check(text, 'fear', 'long', examples=[])))

    def test_short_cta(self):
        short = {'lines': [{'say': 'Nine hikers cut their own tent open from the inside.'},
                           {'say': "Nobody's ever explained why they walked out without boots."},
                           {'say': 'Watch the full video to find out what happened next.'}]}
        self.assertIn('SHORT_CTA', hard(nat.check(short, 'fear', 'short', examples=[])))
        self.assertIn('SHORT_CTA', hard(nat.check(['Line one is here.', 'Follow for more stories like this.'],
                                                  'fear', 'short', examples=[])))

    def test_end_signal_and_stall(self):
        self.assertIn('END_SIGNAL', hard(nat.check('So that was the pass. In conclusion, nobody knows.', 'fear',
                                                   'ending', examples=[])))
        self.assertIn('STALL', hard(nat.check('Stay with me, because it gets worse. The tent was empty.', 'fear',
                                              'chapter', examples=[])))

    def test_ai_words_and_hype(self):
        text = ('This pivotal night would delve into a rich tapestry of fear. It was a terrifying scene for '
                'everyone there.')
        r = nat.check(text, 'fear', 'chapter', examples=[])
        self.assertIn('AI_WORDS', hard(r))
        self.assertIn('HYPE', hard(r))
        self.assertNotIn('HYPE', hard(nat.check('It was a shocking result for the market.', 'finance', 'chapter',
                                                examples=[])))

    def test_verdict_ending_in_fear(self):
        r = nat.check('And so the case remains a mystery to this day.', 'unsolved_mystery', 'ending', examples=[])
        self.assertIn('VERDICT', hard(r))

    def test_documentary_needs_enough_words(self):
        self.assertNotIn('DOCUMENTARY', hard(nat.check('The tent was found.', 'fear', 'chapter', examples=[])))

    def test_ellipsis_inside_a_line_is_a_pause_not_an_end(self):
        found = nat.sentences('It had been cut open... From the inside. Nobody knew why.')
        self.assertEqual(len(found), 2)
        r = nat.check('It had been cut open... from the inside. Nobody knew why.', 'fear', 'chapter', examples=[])
        self.assertEqual(r['metrics']['reveal_pauses'], 1)

    def test_chapters_split(self):
        text = "## One\nThe tent's empty. Why?\n\n## Two\nRemember the boots? They're still there.\n"
        found = nat.sentences(text)
        self.assertEqual({s.chapter for s in found}, {0, 1})
        r = nat.check(text, 'fear', 'long', examples=[])
        self.assertEqual(len(r['chapters']), 2)
        r = nat.check(['First chapter here.', 'Second chapter here.'], 'fear', 'long', examples=[])
        self.assertEqual(len(r['chapters']), 2)


class NoRepeats(unittest.TestCase):
    """Owner rule: scripts never repeat, inside one script or against earlier ones."""

    def test_repeat_against_previous_scripts(self):
        old = ('The relief crew searched every room, then the shed, then the landing stage below the light. Two of '
               'the oilskin coats were gone from the hooks beside the kitchen door that morning.')
        new = ('Here we go again. The relief crew searched every room, then the shed, then the landing stage below '
               'the light. And two of the oilskin coats were gone from the hooks beside the kitchen door that '
               'morning.')
        r = nat.check(new, 'fear', 'chapter', previous=[old], examples=[])
        self.assertIn('REPEATS_PREVIOUS', hard(r))
        self.assertGreater(r['metrics']['previous_overlap'], 0.3)
        self.assertNotIn('REPEATS_PREVIOUS', hard(nat.check(GOOD, 'fear', 'chapter', previous=[old[:60]],
                                                            examples=[])))

    def test_repeat_inside_the_script(self):
        line = 'Their boots were still lined up inside the tent by the door.'
        r = nat.check(f'{line} Nobody moved them. But why? {line}', 'fear', 'chapter', examples=[])
        self.assertEqual(r['metrics']['repeat_self'], 1)
        self.assertIn('REPEAT_SELF', codes(r))


class Thresholds(unittest.TestCase):
    def test_bounds_clamp_overrides(self):
        th = nat.thresholds_for('fear', {'you_per_100w': [0.0, 99], 'words_between_turns_max': 500,
                                         'questions_per_300w_min': 0.01, 'unknown': 3})
        self.assertEqual(th['you_per_100w'], [0.6, 5.0])
        self.assertEqual(th['words_between_turns_max'], 200)
        self.assertEqual(th['questions_per_300w_min'], 0.5)
        self.assertNotIn('unknown', th)

    def test_genre_card_override(self):
        self.assertEqual(nat.thresholds_for('listicle')['words_between_turns_max'], 120)
        self.assertEqual(nat.thresholds_for('true_crime')['you_per_100w'], [1.0, 3.5])

    def test_hard_gates_are_not_tunable(self):
        r = nat.check('On 26 February 1959, a student found a tent.', 'fear', 'long', examples=[],
                      thresholds={'DATE_FIRST': False, 'hard': []})
        self.assertIn('DATE_FIRST', hard(r))


class Adapters(unittest.TestCase):
    PLAN = {'genre': 'fear', 'resolution': 'unsolved', 'title': 'Cut From The Inside',
            'chapters': [{'title': 'The tent'}, {'title': 'The route'}, {'title': 'The end'}]}

    def test_chapter_check_opening_date_first_is_hard(self):
        chapter = {'title': 'The tent', 'segments': [{'lines': ['On 26 February 1959, a student found a tent.',
                                                                'It stood on a slope.']}]}
        run = nat.chapter_check(self.PLAN, examples=[])
        hard_notes, soft = run(chapter, self.PLAN, 300)
        self.assertTrue(any('DATE_FIRST' in note for note in hard_notes))
        self.assertTrue(all(isinstance(note, str) for note in hard_notes + soft))
        self.assertLessEqual(len(soft), 4)

    def test_chapter_check_body_chapter_ignores_date_first(self):
        chapter = {'title': 'The route', 'segments': [{'lines': ['On 25 January they reached Ivdel.']}]}
        hard_notes, _ = nat.chapter_check(self.PLAN, examples=[])(chapter, self.PLAN, 300)
        self.assertFalse(any('DATE_FIRST' in note for note in hard_notes))

    def test_chapter_check_good_chapter_passes(self):
        paragraphs = [p for p in GOOD.split('\n\n')]
        chapter = {'title': 'The route', 'segments': [{'lines': [p]} for p in paragraphs]}
        hard_notes, _ = nat.chapter_check(self.PLAN, examples=[])(chapter, self.PLAN, 300)
        self.assertEqual(hard_notes, [])

    def test_chapter_check_documentary_is_hard(self):
        data = pairs()
        chapter = {'title': 'The route', 'segments': [{'lines': [p['before'] for p in data]}]}
        hard_notes, _ = nat.chapter_check(self.PLAN, examples=[])(chapter, self.PLAN, 600)
        self.assertTrue(any('DOCUMENTARY' in note for note in hard_notes))

    def test_short_check(self):
        run = nat.short_check('fear', examples=[])
        bad = {'lines': [{'say': 'Nine hikers cut their own tent open.'}, {'say': 'Follow for more.'}]}
        self.assertTrue(any('SHORT_CTA' in p for p in run(bad, [bad])))
        good = {'lines': [{'say': "You'd think nine hikers would stay inside their tent."},
                          {'say': "But they didn't... they cut it open."}]}
        self.assertEqual(run(good, [good]), [])
        twin = {'lines': [{'say': "You'd think nine hikers would stay inside their tent."},
                          {'say': "But they didn't... they cut it open."}]}
        self.assertTrue(any('REPEATS_PREVIOUS' in p for p in run(twin, [good, twin])))

    def test_genre_key_of(self):
        self.assertEqual(nat.genre_key_of({'resolution': 'solved'}), 'true_crime')
        self.assertEqual(nat.genre_key_of({'youtuber': {'genre': 'space'}}), 'space')
        self.assertEqual(nat.genre_key_of({'genre': 'fear'}), 'fear')
        self.assertEqual(nat.genre_key_of({}), 'explainer')


class Robustness(unittest.TestCase):
    """Acceptance test 4: never raises, whatever comes in."""

    def test_odd_inputs(self):
        big = ' '.join(['The tent was empty and nobody knew why.'] * 1250)  # 10,000 words
        for text in ('', 'Word', '👻👻 ghost?! 🔦', '“Curly quotes,” she said. ‘Single’ ones too… right?', big, None,
                     123, [], [''], {}, {'segments': []}, {'lines': []}, [{'segments': [{'lines': None}]}],
                     'a' * 5000, '... ... ...', '"unclosed quote and more words here', '## \n## \n'):
            for kind in ('long', 'opening', 'chapter', 'ending', 'short', 'weird'):
                r = nat.check(text, 'fear', kind, examples=[])
                self.assertIn('score', r)
                self.assertIsNone(r.get('error'), (repr(text)[:40], kind, r.get('error')))
        r = nat.check('Some words here.', 'fear', 'long', minutes=0, target_words=0, seconds=0, plan={},
                      title=None, thumbnail=None, sources=[], previous=[None, ''], examples=[None])
        self.assertIsNone(r.get('error'), r.get('error'))

    def test_srt_helpers(self):
        raw = '1\n00:00:00,000 --> 00:00:02,500\nHello there.\n\n2\n00:00:02,500 --> 00:01:30,000\nSecond cue.\n'
        self.assertEqual(nat.from_srt(raw), 'Hello there. Second cue.')
        self.assertAlmostEqual(nat.srt_minutes(raw), 1.5, places=2)
        self.assertIsNone(nat.srt_minutes('no timestamps'))
        self.assertEqual(nat.from_srt('missing_file.srt'), '')


class SpeedAndDeterminism(unittest.TestCase):
    def test_speed(self):
        """Acceptance test 5: 3,000 words in under 50 ms (median of 5), scaled when the machine is under load."""
        if os.environ.get('CI'):
            self.skipTest('speed is not measured on CI')
        source = nat.from_srt(SRT) if SRT.exists() else GOOD
        words = (source + ' ') * (3000 // max(1, len(source.split())) + 1)
        text = ' '.join(words.split()[:3000])
        nat.check(text, 'unsolved_mystery', 'long', examples=[])  # warm caches
        times = []
        for _ in range(5):
            start = time.perf_counter()
            nat.check(text, 'unsolved_mystery', 'long', examples=[])
            times.append(time.perf_counter() - start)
        start = time.perf_counter()
        sum(range(1_000_000))
        load = max(1.0, (time.perf_counter() - start) / 0.015)  # ~15 ms on this machine when idle
        median_ms = statistics.median(times) * 1000
        self.assertLess(median_ms, 50 * load, f'{median_ms:.1f} ms (load factor {load:.1f})')

    def test_determinism(self):
        """Acceptance test 6."""
        data = pairs()
        text = ' '.join(p['after'] for p in data)
        self.assertEqual(nat.check(text, 'fear', 'long', examples=[]), nat.check(text, 'fear', 'long', examples=[]))


class ExampleLibraryCalibration(unittest.TestCase):
    """When the example library exists (youtuber/data/examples.json), its originals carry no hard fail and every
    repair pair's 'after' beats its 'before'. Skipped until the library is built."""

    KINDS = {'opening': 'opening', 'chapter_open': 'chapter', 'pair': 'chapter', 'ending': 'ending',
             'short': 'short', 'chill': 'chapter', 'cta': 'chapter'}

    def test_examples(self):
        if not EXAMPLES.exists():
            self.skipTest('youtuber/data/examples.json not built yet')
        data = json.loads(EXAMPLES.read_text(encoding='utf-8'))
        items = data.get('items', []) if isinstance(data, dict) else data
        for item in items:
            kind = self.KINDS.get(item.get('kind'), 'chapter')
            genre = item.get('genre') or 'fear'
            if item.get('kind') == 'pair' and item.get('before') and item.get('after'):
                b = nat.check(item['before'], genre, kind, examples=[])
                a = nat.check(item['after'], genre, kind, examples=[])
                self.assertGreaterEqual(a['score'], b['score'], item.get('id'))
                continue
            text = item.get('lines') if item.get('kind') == 'short' and item.get('lines') else item.get('text')
            if not text:
                continue
            r = nat.check(text, genre, kind, examples=[])
            blocking = hard(r) - {'DOCUMENTARY'} if len(str(text).split()) < 60 else hard(r)
            self.assertEqual(blocking, set(), (item.get('id'), r['hard_fails']))


if __name__ == '__main__':
    unittest.main()
