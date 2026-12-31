"""Napoleon fixes 1-4 on the picture side (imagegen.py, mixer.py): the period first in the painter's prompt, an
artwork's own style instead of "RAW photo", the picture-to-sentence check with one repaint, and stock clips in the
right period. Fakes only: no graphics card, no picture model, no clip checker, no stock library, no Claude."""
from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import imagegen
from imagegen import (ART_LOOKS, ART_NEGATIVE, FEAR_ASK, FEAR_LOOK, LOOK, MODERN_TELLS, NEGATIVE, PHOTO_ASK,
                      REPAINT_SEED, SENTENCE_CLOSE, SENTENCE_FIT, SENTENCE_MARGIN, art_kind, check_pictures, is_past,
                      paint_sentences, period_of, period_twins, picture_thing, repaint_text, sentence_note,
                      sentence_prompt, time_and_place)
import mixer

ROOT = Path(__file__).resolve().parent.parent
# autopilot.PICTURE_STYLE as the explainer uses it (autopilot is not imported here: it is a large module).
STYLE = 'cinematic film still, moody low-key lighting, dark background'
FEAR_STYLE = 'cinematic documentary still, low-key light, dark surroundings'
ERA, REGION = 'December 1900', 'Outer Hebrides, Scotland'


class Stop(Exception):
    pass


def encoded(prompts: list[str], **options) -> list[str]:
    """What Painter.paint hands to the text encoders for these prompts, with the model and the card faked away."""
    asked = []
    painter = imagegen.Painter()
    painter.pipe = object()

    def read(texts, negative):
        asked.extend(texts)
        raise Stop

    fake_torch = types.SimpleNamespace(no_grad=lambda: None, cuda=types.SimpleNamespace(empty_cache=lambda: None))
    with patch.dict(sys.modules, {'torch': fake_torch}), patch.object(painter, 'load', lambda: None), \
            patch.object(painter, '_read', read):
        try:
            painter.paint(prompts, **options)
        except Stop:
            pass
    return asked


# ----- fix 1: the period first -------------------------------------------------------------------------------

class PeriodTests(unittest.TestCase):
    def test_the_period_a_description_names_is_found_as_written(self):
        cases = {
            'a British print shop in the early 1800s, crowds at the window': 'early 1800s',
            'an 1810s Paris street market': '1810s',
            'an 18th-century sailing ship in a storm': '18th-century',
            'soldiers on the march in the nineteenth century': 'nineteenth century',
            'Victorian London street at night': 'Victorian',
            'an 1803 satirical print': '1803',
            'a knight in medieval armour': 'medieval',
            'a factory floor during the Industrial Revolution': 'Industrial Revolution',
            'troops landing on a beach in World War II': 'World War II',
        }
        for text, period in cases.items():
            with self.subTest(text):
                self.assertEqual(period_of(text), period)

    def test_counts_measures_amounts_and_modern_scenes_name_no_period(self):
        for text in ('1500 soldiers marching across a field', 'a 1500-page book on a desk', 'a price tag of $1800',
                     'a tired man switching off an alarm clock', 'a woman counting coins into a glass jar', ''):
            with self.subTest(text):
                self.assertEqual(period_of(text), '')

    def test_a_period_said_late_goes_first(self):
        text = 'a British print shop in the early 1800s, crowds peering at caricatures in the window'
        prompt = sentence_prompt(text, style=STYLE)
        self.assertTrue(prompt.startswith('early 1800s, a British print shop'), prompt)
        self.assertEqual(prompt, f'early 1800s, {text}, {STYLE}, {LOOK}')

    def test_a_period_already_said_first_is_not_said_twice(self):
        for text in ('an 1810s Paris street market, merchants selling bread', 'In the early 1800s, a tailor at work',
                     '1812, soldiers marching through snow'):
            with self.subTest(text):
                self.assertEqual(time_and_place(text), '')
                self.assertTrue(sentence_prompt(text, style=STYLE).startswith(text))

    def test_a_fear_story_puts_its_era_first_and_its_region_after_the_description(self):
        """Mary Celeste rehearsal: the era and region (16 tokens) before the description pushed the look past the
        painter's 77 tokens. The era stays first; the region follows what must be shown (imagegen.fear_prompt)."""
        prompt = sentence_prompt('a lighthouse lamp room with an overturned chair', style=FEAR_STYLE, genre='fear',
                                 era=ERA, region=REGION)
        self.assertTrue(prompt.startswith(f'{ERA}, a lighthouse lamp room with an overturned chair, {REGION}, '), prompt)
        self.assertIn(FEAR_LOOK, prompt)
        self.assertLessEqual(imagegen.clip_tokens(prompt), imagegen.CLIP_LIMIT)

    def test_a_fear_scene_already_stamped_by_scene_safe_gets_the_same_prompt(self):
        scene = f'{ERA}, {REGION}, a meal left on a kitchen table'
        self.assertEqual(time_and_place(scene, ERA, REGION), '')
        stamped = sentence_prompt(scene, style=FEAR_STYLE, genre='fear', era=ERA, region=REGION)
        self.assertEqual(stamped, sentence_prompt('a meal left on a kitchen table', style=FEAR_STYLE, genre='fear',
                                                  era=ERA, region=REGION))
        self.assertTrue(stamped.startswith(f'{ERA}, a meal left on a kitchen table, {REGION}, '), stamped)

    def test_the_era_says_a_year_more_fully_and_a_flashback_keeps_its_own_period(self):
        self.assertEqual(time_and_place('a lighthouse keeper in 1900', ERA, REGION), f'{ERA}, {REGION}, ')
        self.assertEqual(time_and_place('a sailing ship in the 1850s', ERA, REGION), '1850s, ')
        self.assertEqual(time_and_place('a lamp room in the Outer Hebrides, Scotland', ERA, REGION), f'{ERA}, ')

    def test_the_period_comes_before_the_painters_77_token_cut(self):
        text = ('a short man in a long grey coat standing beside a much taller grenadier in a bearskin hat on a '
                'parade ground in the early 1800s')
        self.assertTrue(sentence_prompt(text, style=STYLE).startswith('early 1800s, '))


# ----- fix 2: the description's own art style ----------------------------------------------------------------

class ArtStyleTests(unittest.TestCase):
    def test_an_artwork_asked_for_is_recognised(self):
        cases = {
            'a classical oil painting of Napoleon crossing the Alps': 'painting',
            'a portrait painting of a stern general': 'painting',
            'an 1803 hand-coloured satirical print by James Gillray showing a tiny emperor': 'caricature',
            'a satirical cartoon of a tiny emperor having a tantrum': 'caricature',
            'a political caricature of two kings carving up a pudding': 'caricature',
            'an antique engraving of a busy harbour': 'engraving',
            'a period print of the battle of Austerlitz': 'engraving',
            'a lithograph of a Paris boulevard': 'engraving',
            'a woodcut of a medieval plague doctor': 'woodcut',
            'a watercolour of a quiet canal': 'watercolour',
            '1803, a satirical print of the emperor': 'caricature',
            'December 1900, Outer Hebrides, a painting of the lighthouse': 'painting',
        }
        for text, kind in cases.items():
            with self.subTest(text):
                self.assertEqual(art_kind(text), kind)

    def test_an_artwork_inside_a_photographed_scene_stays_a_photograph(self):
        for text in ('a British print shop in the early 1800s, a crowd peering at caricatures in the window',
                     'a museum visitor looking at an oil painting of an emperor',
                     'a man holding an engraving up to the light',
                     'a soldier in a tent, a small oil painting on the wall',
                     'a printing press in a workshop', 'a fingerprint on a glass', 'footprints in the snow',
                     'a print-out on a desk', 'a tired man switching off an alarm clock'):
            with self.subTest(text):
                self.assertEqual(art_kind(text), '')

    def test_an_artwork_gets_its_own_look_and_never_the_photo_words(self):
        text = 'an 1803 hand-coloured satirical print by James Gillray showing a tiny emperor stamping his feet'
        prompt = sentence_prompt(text, style=STYLE)
        self.assertEqual(prompt, f'{text}, {ART_LOOKS["caricature"]}')  # "an 1803 ...": its year is said first.
        later = 'a satirical print by James Gillray showing a tiny emperor, 1803'
        self.assertEqual(sentence_prompt(later, style=STYLE), f'1803, {later}, {ART_LOOKS["caricature"]}')
        for photo_word in ('RAW photo', '35mm', STYLE, 'cinematic film still'):
            self.assertNotIn(photo_word, prompt)
        oil = sentence_prompt('a classical oil painting of Napoleon crossing the Alps', style=STYLE)
        self.assertTrue(oil.endswith(ART_LOOKS['painting']))
        self.assertNotIn('RAW photo', oil)

    def test_a_fear_artwork_drops_the_night_photo_look_too(self):
        prompt = sentence_prompt('an engraving of the lighthouse', style=FEAR_STYLE, genre='fear', era=ERA, region=REGION)
        self.assertNotIn(FEAR_LOOK, prompt)
        self.assertNotIn(FEAR_STYLE, prompt)
        self.assertTrue(prompt.startswith(f'{ERA}, an engraving of the lighthouse, {REGION}, '), prompt)
        self.assertTrue(prompt.endswith(ART_LOOKS['engraving']), prompt)

    def test_every_art_kind_has_a_look_and_a_question_for_the_checker(self):
        for kind, _ in imagegen.ART_KINDS:
            self.assertIn(kind, ART_LOOKS)
            self.assertIn(kind, imagegen.ART_ASK)
            self.assertNotIn('photo', ART_LOOKS[kind].lower())

    def test_the_art_negative_prompt_does_not_rule_art_out(self):
        for word in ('painting', 'illustration', 'drawing', 'cartoon'):
            self.assertIn(word, NEGATIVE)
            self.assertNotIn(word, ART_NEGATIVE)


# ----- explainer pictures where no fix applies --------------------------------------------------------------

class UnchangedTests(unittest.TestCase):
    TEXTS = ['a man counting coins at a kitchen table', 'a steel safe on a desk',
             'a tired man sitting on the edge of his bed at dawn, switching off an alarm clock']

    def test_a_description_with_no_period_and_no_artwork_reaches_the_encoders_exactly_as_before(self):
        before = encoded([f'{text}, {STYLE}' for text in self.TEXTS])  # autopilot._paint_chapter until now.
        now = encoded([sentence_prompt(text, style=STYLE) for text in self.TEXTS], look='')
        self.assertEqual(now, before)

    def test_paint_sentences_without_a_matcher_paints_once_and_keeps_each_picture_as_it_comes(self):
        painter = FakePainter()
        kept = []
        reports = paint_sentences(painter, self.TEXTS, seeds=[3000, 3001, 3002], style=STYLE,
                                  keep=lambda index, picture: kept.append((index, picture.text)))
        self.assertEqual(len(painter.calls), 1)
        call = painter.calls[0]
        self.assertEqual(call['prompts'], [f'{text}, {STYLE}, {LOOK}' for text in self.TEXTS])
        self.assertEqual(call['seeds'], [3000, 3001, 3002])
        self.assertEqual(call['look'], '')
        self.assertEqual(call['negative'], NEGATIVE)
        self.assertEqual([index for index, _ in kept], [0, 1, 2])
        self.assertTrue(all(report['kept'] and not report['checked'] for report in reports))

    def test_default_seeds_are_the_painters_own(self):
        painter = FakePainter()
        paint_sentences(painter, self.TEXTS[:2])
        self.assertEqual(painter.calls[0]['seeds'], [1000, 1001])

    def test_nothing_to_paint_paints_nothing(self):
        painter = FakePainter()
        self.assertEqual(paint_sentences(painter, [], matcher=FakeMatcher({})), [])
        self.assertEqual(painter.calls, [])


# ----- fix 3: the picture-to-sentence check ------------------------------------------------------------------

class ThingTests(unittest.TestCase):
    def test_the_thing_leaves_out_light_place_and_period(self):
        cases = {
            'a black bicorne hat on a wooden table lit by a single candle': 'a photo of a bicorne hat',
            'a black bicorne hat resting on a wooden desk beside a single burning candle, early 1800s':
                'a photo of a bicorne hat',
            'a pocket watch lying open on an old wooden table, 1800s': 'a photo of a pocket watch',
            'an 1810s Paris street market, merchants in long coats selling bread': 'a photo of a paris street market',
            'a British print shop in the early 1800s, a crowd peering at caricatures': 'a photo of a british print shop',
            'a rocky island under storm clouds in the South Atlantic, early 1800s': 'a photo of a rocky island',
        }
        for text, thing in cases.items():
            with self.subTest(text):
                self.assertEqual(picture_thing(text), thing)

    def test_a_persons_whole_clause_is_asked_so_what_they_do_is_checked(self):
        self.assertEqual(picture_thing('a doctor in a frock coat writing in a ledger by lamplight, 1821'),
                         'a photo of a doctor in a frock coat writing in a ledger')
        self.assertEqual(picture_thing("a French tailor in the 1810s measuring a man's height against a door frame"),
                         "a photo of a french tailor measuring a man's height against a door frame")
        self.assertEqual(picture_thing('a tiny toy soldier figure of an emperor standing on an open palm'),
                         'a photo of a tiny toy soldier figure of an emperor standing on an open palm')

    def test_a_fear_thing_is_asked_dark_without_its_era_and_region(self):
        self.assertEqual(picture_thing(f'{ERA}, {REGION}, a lighthouse lamp room with an overturned chair',
                                       genre='fear', era=ERA, region=REGION),
                         FEAR_ASK + 'lighthouse lamp room')
        self.assertEqual(picture_thing("1872, the Atlantic, a ship's logbook open on a captain's desk", genre='fear',
                                       era='1872', region='the Atlantic'), FEAR_ASK + "ship's logbook open")

    def test_an_artwork_is_asked_about_what_it_shows(self):
        self.assertEqual(picture_thing('a classical oil painting of Napoleon crossing the Alps on a rearing horse'),
                         'a painting of napoleon crossing the alps')
        self.assertEqual(picture_thing('an 1803 hand-coloured satirical print by James Gillray showing a tiny angry '
                                       'emperor stamping his feet'),
                         'a caricature of tiny angry emperor stamping his feet')

    def test_a_description_that_only_says_when_and_where_has_no_thing(self):
        self.assertEqual(picture_thing('Paris, 1812'), '')
        self.assertEqual(picture_thing(''), '')

    def test_the_thing_reader_does_not_import_thumbs(self):
        """thumbs.py is large, imports imagegen and is often being changed: the check must not depend on it."""
        done = subprocess.run([sys.executable, '-c', 'import sys, imagegen; imagegen.picture_thing("a hat on a desk"); '
                               'print("thumbs" in sys.modules)'], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.strip(), 'False', done.stderr)

    def test_the_repaint_says_the_thing_first(self):
        self.assertEqual(repaint_text('a black bicorne hat on a desk beside a candle', 'a photo of a bicorne hat'),
                         'bicorne hat, a black bicorne hat on a desk beside a candle')
        self.assertEqual(repaint_text('a lamp room', FEAR_ASK + 'lamp room'), 'lamp room, a lamp room')
        self.assertEqual(repaint_text('an engraving of a harbour', 'an engraving of busy harbour'),
                         'an engraving of busy harbour, an engraving of a harbour')
        self.assertEqual(repaint_text('a hat', ''), 'a hat')


class Picture:
    """A stand-in for a PIL picture: the fake matcher reads what it shows from .text."""

    def __init__(self, text: str, seed: int):
        self.text, self.seed = text, seed


class FakePainter:
    """Paints Picture objects; shows maps (prompt, seed) or a prompt to what the picture really shows."""

    def __init__(self, shows=None, fail_after: int | None = None, fail_call: int | None = None):
        self.calls, self.shows, self.fail_after, self.fail_call = [], shows or {}, fail_after, fail_call

    def paint(self, prompts, *, seeds=None, look=None, negative=None, on_picture=None, stop=None, size=None):
        self.calls.append({'prompts': list(prompts), 'seeds': list(seeds or []), 'look': look, 'negative': negative})
        if self.fail_call is not None and len(self.calls) - 1 == self.fail_call:
            raise RuntimeError('CUDA out of memory')
        pictures = []
        for index, prompt in enumerate(prompts):
            if stop is not None and stop.is_set():
                break
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError('CUDA out of memory')
            seed = (seeds or [1000 + index for index in range(len(prompts))])[index]
            shown = self.shows.get((prompt, seed), self.shows.get(prompt, prompt))
            picture = Picture(shown, seed)
            pictures.append(picture)
            if on_picture:
                on_picture(index, picture)
        return pictures


class FakeMatcher:
    """logits: scores[(picture text, asked text)], else a high score when the asked thing's words are all in the
    picture's text, else -12."""

    def __init__(self, scores: dict, fail: bool = False):
        self.scores, self.fail, self.asked = scores, fail, []

    def logits(self, pictures, texts):
        if self.fail:
            raise RuntimeError('checker failed')
        self.asked.append((len(pictures), list(texts)))
        rows = []
        for picture in pictures:
            row = []
            for text in texts:
                if (picture.text, text) in self.scores:
                    row.append(self.scores[(picture.text, text)])
                else:
                    words = set(text.replace(PHOTO_ASK, '').replace(FEAR_ASK, '').split())
                    row.append(3.0 if words and words <= set(picture.text.lower().split()) else -12.0)
            rows.append(row)
        return np.array(rows, np.float64)


HAT = 'a black bicorne hat on a wooden desk beside a candle'
WATCH = 'a pocket watch lying open on a wooden table'
CANDLE = 'a candle burning on a wooden desk'


class CheckTests(unittest.TestCase):
    def test_the_gate_and_the_close_call(self):
        pictures = [Picture('a', 1), Picture('b', 2), Picture('c', 3), None, Picture('e', 5)]
        things = ['thing a', 'thing b', 'thing c', 'thing d', '']
        scores = {('a', 'thing a'): SENTENCE_FIT, ('a', 'thing b'): -9.0, ('a', 'thing c'): -9.0,
                  # Under the gate but well clear of the batch's other things: a close call.
                  ('b', 'thing b'): SENTENCE_FIT - SENTENCE_CLOSE, ('b', 'thing a'): -20.0,
                  ('b', 'thing c'): SENTENCE_FIT - SENTENCE_CLOSE - SENTENCE_MARGIN,
                  # Under the gate and as close to another thing: no.
                  ('c', 'thing c'): SENTENCE_FIT - 0.5, ('c', 'thing a'): SENTENCE_FIT - 1.0, ('c', 'thing b'): -20.0}
        matcher = FakeMatcher(scores)
        verdicts = check_pictures(matcher, pictures, things)
        self.assertEqual([verdict['fits'] for verdict in verdicts], [True, True, False, False, True])
        self.assertEqual([verdict['close_call'] for verdict in verdicts], [False, True, False, False, False])
        self.assertEqual(verdicts[0]['score'], SENTENCE_FIT)
        self.assertIsNone(verdicts[3]['score'])
        self.assertIsNone(verdicts[4]['score'])  # Nothing checkable: kept as before.
        self.assertEqual(len(matcher.asked), 1)  # One checker call for the batch.
        self.assertEqual(matcher.asked[0][0], 3)
        # Every thing of the batch is asked, for the close calls, even that of a picture that was not painted.
        self.assertEqual(sorted(matcher.asked[0][1]), ['thing a', 'thing b', 'thing c', 'thing d'])

    def test_a_lone_picture_has_no_close_call(self):
        verdict = check_pictures(FakeMatcher({('a', 'thing a'): SENTENCE_FIT - 0.1}), [Picture('a', 1)], ['thing a'])
        self.assertFalse(verdict[0]['fits'])

    def test_the_calibrated_gate_is_the_thumbnails_one_with_a_closer_close_call(self):
        self.assertEqual(SENTENCE_FIT, -2.5)
        self.assertEqual((SENTENCE_CLOSE, SENTENCE_MARGIN), (1.0, 3.0))

    def test_a_wrong_picture_far_under_the_gate_is_no_close_call_however_unrelated_the_rest_is(self):
        """Measured end to end: a beret-like cap painted for the bicorne scored -4.77 against the hat and -12 against
        the chapter's unrelated pictures; it must not pass as a close call."""
        scores = {('cap', 'a photo of a bicorne hat'): -4.77, ('cap', 'a photo of a pocket watch'): -12.0,
                  ('cap', 'a painting of napoleon crossing the alps'): -12.0}
        verdict = check_pictures(FakeMatcher(scores), [Picture('cap', 1), None, None],
                                 ['a photo of a bicorne hat', 'a photo of a pocket watch',
                                  'a painting of napoleon crossing the alps'])
        self.assertFalse(verdict[0]['fits'])
        self.assertFalse(verdict[0]['close_call'])


class PaintSentencesTests(unittest.TestCase):
    def test_a_picture_that_shows_something_else_is_repainted_once_with_another_seed(self):
        hat = sentence_prompt(HAT, style=STYLE)
        again = sentence_prompt(repaint_text(HAT, picture_thing(HAT)), style=STYLE)
        # The first hat is a flat cap; the repaint, its thing said first, is a bicorne.
        painter = FakePainter({(hat, 500): 'a flat cap beside a candle', (again, 500 + REPAINT_SEED): 'a bicorne hat'})
        kept = {}
        reports = paint_sentences(painter, [HAT, WATCH], seeds=[500, 501], style=STYLE, matcher=FakeMatcher({}),
                                  keep=lambda index, picture: kept.setdefault(index, picture.text))
        self.assertEqual(len(painter.calls), 2)
        self.assertEqual(painter.calls[1]['prompts'], [again])
        self.assertTrue(again.startswith('bicorne hat, ' + HAT))
        self.assertEqual(painter.calls[1]['seeds'], [500 + REPAINT_SEED])
        self.assertEqual(kept, {0: 'a bicorne hat', 1: WATCH + ', ' + STYLE + ', ' + LOOK})
        self.assertTrue(reports[0]['repainted'] and reports[0]['fits'] and reports[0]['kept'])
        self.assertFalse(reports[1]['repainted'])
        self.assertEqual(reports[0]['thing'], 'a photo of a bicorne hat')
        self.assertTrue(all(report['checked'] for report in reports))

    def test_a_sentence_whose_two_pictures_fail_takes_another_picture_that_shows_it_or_none(self):
        painter = FakePainter({sentence_prompt(HAT, style=STYLE): 'a flat cap',
                               sentence_prompt(repaint_text(HAT, picture_thing(HAT)), style=STYLE): 'a flat cap',
                               sentence_prompt(CANDLE, style=STYLE): 'a bicorne hat and a candle burning',
                               sentence_prompt(WATCH, style=STYLE): 'a pocket watch'})
        kept = {}
        reports = paint_sentences(painter, [HAT, CANDLE, WATCH], style=STYLE, matcher=FakeMatcher({}),
                                  keep=lambda index, picture: kept.setdefault(index, picture.text))
        self.assertEqual(kept[0], 'a bicorne hat and a candle burning')  # The candle's picture shows the hat too.
        self.assertEqual(reports[0]['reused'], 1)
        self.assertFalse(reports[0]['fits'])
        painter = FakePainter({sentence_prompt(HAT, style=STYLE): 'a flat cap',
                               sentence_prompt(repaint_text(HAT, picture_thing(HAT)), style=STYLE): 'a flat cap'})
        kept = {}
        reports = paint_sentences(painter, [HAT, WATCH], style=STYLE, matcher=FakeMatcher({}),
                                  keep=lambda index, picture: kept.setdefault(index, picture.text))
        self.assertNotIn(0, kept)  # No picture: the host has that sentence.
        self.assertFalse(reports[0]['kept'])
        self.assertIsNone(reports[0]['reused'])
        self.assertIn(1, kept)

    def test_the_picture_right_beside_it_is_only_taken_when_no_other_fits(self):
        painter = FakePainter({sentence_prompt(HAT, style=STYLE): 'a flat cap',
                               sentence_prompt(repaint_text(HAT, picture_thing(HAT)), style=STYLE): 'a flat cap',
                               sentence_prompt(CANDLE, style=STYLE): 'a bicorne hat and a candle burning',
                               sentence_prompt(WATCH, style=STYLE): 'a bicorne hat and a pocket watch'})
        reports = paint_sentences(painter, [HAT, CANDLE, WATCH], style=STYLE, matcher=FakeMatcher({}), keep=lambda index, picture: None)
        self.assertEqual(reports[0]['reused'], 2)

    def test_when_the_checker_fails_the_pictures_are_used_unchecked(self):
        painter = FakePainter({sentence_prompt(HAT, style=STYLE): 'a flat cap'})
        kept = []
        with self.assertLogs('imagegen', 'WARNING') as said:
            reports = paint_sentences(painter, [HAT, WATCH], style=STYLE, matcher=FakeMatcher({}, fail=True),
                                      keep=lambda index, picture: kept.append(index))
        self.assertIn('used unchecked', said.output[0])
        self.assertEqual(sorted(kept), [0, 1])
        self.assertEqual(len(painter.calls), 1)
        self.assertFalse(any(report['checked'] for report in reports))

    def test_a_painter_failure_keeps_the_checked_pictures_made_before_it_and_is_raised(self):
        painter = FakePainter(fail_after=1)
        kept = []
        with self.assertRaises(RuntimeError):
            paint_sentences(painter, [WATCH, CANDLE], style=STYLE, matcher=FakeMatcher({}),
                            keep=lambda index, picture: kept.append(index))
        self.assertEqual(kept, [0])
        kept = []
        with self.assertRaises(RuntimeError):
            paint_sentences(FakePainter(fail_after=1), [WATCH, CANDLE], style=STYLE,
                            keep=lambda index, picture: kept.append(index))
        self.assertEqual(kept, [0])

    def test_a_failed_repaint_leaves_the_first_round_standing(self):
        painter = FakePainter({sentence_prompt(HAT, style=STYLE): 'a flat cap'}, fail_call=1)
        kept = []
        with self.assertLogs('imagegen', 'WARNING') as said:
            reports = paint_sentences(painter, [HAT, WATCH], style=STYLE, matcher=FakeMatcher({}),
                                      keep=lambda index, picture: kept.append(index))
        self.assertIn('could not be repainted', said.output[0])
        self.assertEqual(kept, [1])
        self.assertTrue(reports[0]['repainted'])
        self.assertFalse(reports[0]['kept'])

    def test_a_stopped_run_is_not_repainted(self):
        stop = threading.Event()
        painter = FakePainter({sentence_prompt(HAT, style=STYLE): 'a flat cap'})
        original = painter.paint

        def paint_then_stop(*args, **options):
            result = original(*args, **options)
            stop.set()
            return result

        painter.paint = paint_then_stop
        paint_sentences(painter, [HAT, WATCH], style=STYLE, matcher=FakeMatcher({}), stop=stop)
        self.assertEqual(len(painter.calls), 1)

    def test_a_fear_batch_is_checked_dark_and_painted_with_its_era_first(self):
        painter = FakePainter()
        matcher = FakeMatcher({})
        paint_sentences(painter, ['a lighthouse lamp room with an overturned chair'], style=FEAR_STYLE, genre='fear',
                        era=ERA, region=REGION, matcher=matcher)
        self.assertTrue(painter.calls[0]['prompts'][0].startswith(f'{ERA}, a lighthouse lamp room'))
        self.assertIn(REGION, painter.calls[0]['prompts'][0])
        self.assertIn(FEAR_LOOK, painter.calls[0]['prompts'][0])
        self.assertEqual(matcher.asked[0][1], [FEAR_ASK + 'lighthouse lamp room'])

    def test_a_batch_with_an_artwork_uses_the_art_negative_and_checks_it_as_art(self):
        painter = FakePainter()
        matcher = FakeMatcher({})
        reports = paint_sentences(painter, ['a classical oil painting of Napoleon crossing the Alps', WATCH],
                                  style=STYLE, matcher=matcher)
        self.assertEqual(painter.calls[0]['negative'], ART_NEGATIVE)
        self.assertEqual(reports[0]['kind'], 'painting')
        self.assertEqual(reports[0]['thing'], 'a painting of napoleon crossing the alps')
        self.assertNotIn('RAW photo', painter.calls[0]['prompts'][0])
        self.assertIn('RAW photo', painter.calls[0]['prompts'][1])

    def test_the_run_note_says_what_the_check_did(self):
        def report(repainted=False, reused=None, kept=True, checked=True):
            return {'repainted': repainted, 'reused': reused, 'kept': kept, 'checked': checked}

        self.assertEqual(sentence_note([report(), report()], 2), '')
        self.assertEqual(sentence_note([report(checked=False, kept=True)], 2), '')
        self.assertEqual(sentence_note([report(repainted=True)], 3),
                         'Chapter 3: 1 picture did not show its sentence and was painted again.')
        self.assertEqual(sentence_note([report(repainted=True), report(repainted=True, reused=0),
                                        report(repainted=True, kept=False)], 4),
                         'Chapter 4: 3 pictures did not show their sentence and were painted again; 1 then used '
                         'another picture of the chapter; the host is shown for 1 that still did not.')

    def test_the_napoleon_failures_are_turned_down(self):
        """The two pictures seen in the Napoleon video: a candle flame burning out of the bicorne (3:42) and bare
        toddler legs for "pocket-sized emperor" (5:34). Each is painted wrong twice here: neither is kept."""
        toy = 'a tiny toy soldier figure of an emperor in a bicorne standing on an open palm'
        wrong = {sentence_prompt(HAT, style=STYLE): 'a candle flame burning out of a black felt cap',
                 sentence_prompt(repaint_text(HAT, picture_thing(HAT)), style=STYLE): 'a candle flame in a felt cap',
                 sentence_prompt(toy, style=STYLE): 'bare toddler legs on a carpet',
                 sentence_prompt(repaint_text(toy, picture_thing(toy)), style=STYLE): 'bare toddler legs'}
        kept = []
        paint_sentences(FakePainter(wrong), [HAT, toy], style=STYLE, matcher=FakeMatcher({}),
                        keep=lambda index, picture: kept.append(index))
        self.assertEqual(kept, [])


# ----- fix 4: stock clips in the right period ----------------------------------------------------------------

class PeriodTwinsTests(unittest.TestCase):
    def test_the_twins_say_the_description_in_its_period_and_with_todays_tells(self):
        self.assertEqual(period_twins('a busy street market in the 1790s'),
                         ('1790s a busy street market', f'a busy street market {MODERN_TELLS}'))
        self.assertEqual(period_twins('an 1810s Paris street market, merchants selling bread'),
                         ('1810s Paris street market, merchants selling bread',
                          f'Paris street market, merchants selling bread {MODERN_TELLS}'))
        self.assertEqual(period_twins('a lighthouse at night', ERA), (f'{ERA} a lighthouse at night',
                                                                      f'a lighthouse at night {MODERN_TELLS}'))

    def test_no_period_or_a_modern_one_has_no_twins(self):
        for text, era in (('a man jogging in a park', ''), ('a stock chart on a screen in 2023', ''),
                          ('a jazz club in the 1920s', ''), ('a city street', '1959'), ('Paris', '')):
            with self.subTest(text):
                self.assertIsNone(period_twins(text, era))

    def test_what_counts_as_the_past(self):
        for period in ('1810s', ERA, '18th-century', 'nineteenth century', 'Victorian', 'medieval', 'early 1900s'):
            self.assertTrue(is_past(period), period)
        for period in ('1920s', '2023', '20th century', 'World War II', 'Edwardian', '2020s', ''):
            self.assertFalse(is_past(period), period)


def jpeg(shade: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.full((90, 160, 3), shade, np.uint8)).save(out, 'JPEG', quality=95)
    return out.getvalue()


def make_clip(path: Path, seconds: float, shade: int, size=(320, 184), fps: int = 30) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    for _ in range(int(round(seconds * fps))):
        writer.write(np.full((size[1], size[0], 3), shade, np.uint8))
    writer.release()
    return path


def shade_of(picture) -> int:
    if isinstance(picture, (bytes, bytearray)):
        picture = np.asarray(Image.open(io.BytesIO(picture)))
    return int(np.asarray(picture).mean() + 0.5)


class FakeLibrary:
    def __init__(self, folder: Path, results: dict, frame_shades: dict | None = None):
        self.folder, self.results, self.frame_shades = folder, results, frame_shades or {}
        self.downloaded, self.thumbs = [], []

    def search(self, query):
        return [dict(clip) for clip in self.results.get(query, [])]

    def thumbnail(self, clip):
        self.thumbs.append(clip['id'])
        return jpeg(clip['shade'])

    def download(self, clip):
        self.downloaded.append(clip['id'])
        shade = self.frame_shades.get(clip['id'], clip['shade'])
        return make_clip(self.folder / f'{clip["id"]}.mp4', clip['duration'], shade)


class StockMatcher:
    """A picture's shade says what it looks like: every clip fits its sentence (score 5); shades in modern look
    like today (the period twin loses by 3), the rest are timeless (the period twin wins by 3)."""

    def __init__(self, modern=()):
        self.modern, self.asked, self.judged = set(modern), [], []

    def logits(self, pictures, texts):
        if mixer.SIGHTS[0][0] in texts:  # What the clip shows (mixer.other_thing): nothing in particular.
            return np.full((len(pictures), len(texts)), -15.0)
        self.asked.append(list(texts))
        rows = []
        for picture in pictures:
            shade = shade_of(picture)
            now = any(abs(shade - modern) <= 6 for modern in self.modern)  # A video frame drifts a little.
            rows.append([(3.0 if now else -3.0) if text.endswith(MODERN_TELLS) else
                         (-3.0 if now else 3.0) if text.startswith(PERIODS) else 5.0 for text in texts])
        return np.array(rows, np.float64)

    def judge(self, description, frames, tags='', misses=None):
        self.judged.append(description)
        return {'fits': True, 'score': 5.0}


PERIODS = ('1790s', '1810s', ERA)


def chapter(*pictures):
    lines = ['One two three four five.', 'Six seven eight nine ten.', 'Eleven twelve thirteen fourteen.']
    return {'segments': [{'lines': lines, 'pictures': list(pictures), 'visual': 'market', 'shots': []}]}


class PickStockTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def clip(self, number, shade, about='stock', duration=6.0):
        return {'id': number, 'shade': shade, 'duration': duration, 'author': 'Someone', 'about': about}

    def test_a_modern_clip_is_not_used_for_a_sentence_set_in_the_past(self):
        library = FakeLibrary(self.folder, {'market': [self.clip(1, 60), self.clip(2, 180)]})
        matcher = StockMatcher(modern={60})
        chosen = mixer.pick_stock(library, matcher, chapter('a host at a desk', 'a busy street market in the 1790s',
                                                            'a market stall'), set(), threading.Lock(), share=1.0)
        self.assertEqual(list(chosen), [1])
        self.assertEqual(chosen[1]['id'], 2)  # The timeless clip, though the modern one came first.
        self.assertTrue(chosen[1]['fit']['period']['fits'])
        self.assertGreaterEqual(chosen[1]['fit']['period']['gap'], mixer.PERIOD_GAP)
        self.assertEqual(library.downloaded, [2])
        self.assertIn(f'a busy street market {MODERN_TELLS}', matcher.asked[0])

    def test_the_frames_are_checked_for_the_period_too(self):
        # The preview looks timeless, the part that would be shown does not (tourists walk in after the opening).
        library = FakeLibrary(self.folder, {'market': [self.clip(1, 180)]}, frame_shades={1: 60})
        chosen = mixer.pick_stock(library, StockMatcher(modern={60}),
                                  chapter('a host', 'a busy street market in the 1790s', 'a stall'), set(),
                                  threading.Lock(), share=1.0)
        self.assertEqual(chosen, {})
        self.assertEqual(library.downloaded, [1])

    def test_a_failing_period_check_keeps_the_clip_out(self):
        class Breaks(StockMatcher):
            def logits(self, pictures, texts):
                if len(pictures) > 1:  # The frames' check.
                    raise RuntimeError('checker failed')
                return super().logits(pictures, texts)

        library = FakeLibrary(self.folder, {'market': [self.clip(1, 180)]})
        chosen = mixer.pick_stock(library, Breaks(), chapter('a host', 'a busy street market in the 1790s', 'a stall'),
                                  set(), threading.Lock(), share=1.0)
        self.assertEqual(chosen, {})

    def test_a_sentence_about_today_is_checked_exactly_as_before(self):
        library = FakeLibrary(self.folder, {'market': [self.clip(1, 60)]})
        matcher = StockMatcher(modern={60})
        chosen = mixer.pick_stock(library, matcher, chapter('a host', 'a busy street market', 'a stall'), set(),
                                  threading.Lock(), share=1.0)
        self.assertEqual(list(chosen), [1])
        self.assertNotIn('period', chosen[1]['fit'])
        self.assertEqual(matcher.asked[0], ['a busy street market'])  # No twins: the request is unchanged.

    def test_a_fear_storys_era_is_the_period_of_every_sentence_that_names_none(self):
        library = FakeLibrary(self.folder, {'market': [self.clip(1, 60), self.clip(2, 180)]})
        matcher = StockMatcher(modern={60})
        chosen = mixer.pick_stock(library, matcher, chapter('a host', 'a lighthouse on a rock', 'a stall'), set(),
                                  threading.Lock(), share=1.0, genre='fear', era=ERA)
        self.assertEqual([clip['id'] for clip in chosen.values()], [2])
        self.assertIn(f'{ERA} a lighthouse on a rock', matcher.asked[0])

    def test_a_fear_video_skips_clips_its_tags_rule_out(self):
        library = FakeLibrary(self.folder, {'market': [self.clip(1, 180, about='halloween, pumpkin, party'),
                                                       self.clip(2, 120, about='fog, road, night')]})
        chosen = mixer.pick_stock(library, StockMatcher(), chapter('a host', 'a foggy road at night', 'a gate'), set(),
                                  threading.Lock(), share=1.0, genre='fear')
        self.assertEqual([clip['id'] for clip in chosen.values()], [2])
        self.assertNotIn(1, library.thumbs)  # Never even looked at.
        explainer = mixer.pick_stock(FakeLibrary(self.folder, {'market': [self.clip(1, 180, about='halloween party')]}),
                                     StockMatcher(), chapter('a host', 'a party', 'a gate'), set(), threading.Lock(),
                                     share=1.0)
        self.assertEqual([clip['id'] for clip in explainer.values()], [1])  # Explainers rule nothing out.

    def test_in_period_needs_the_preview_and_two_thirds_of_the_frames(self):
        twins = period_twins('a busy street market in the 1790s')
        matcher = StockMatcher(modern={60})
        self.assertTrue(mixer.in_period(matcher, [jpeg(180), jpeg(180), jpeg(180), jpeg(60)], twins)['fits'])
        self.assertFalse(mixer.in_period(matcher, [jpeg(60), jpeg(180), jpeg(180), jpeg(180)], twins)['fits'])
        self.assertFalse(mixer.in_period(matcher, [jpeg(180), jpeg(60), jpeg(60), jpeg(180)], twins)['fits'])
        self.assertEqual(mixer.in_period(matcher, [jpeg(60)], None), {'fits': True, 'gap': None, 'frames_passed': 1.0})

    def test_the_calibrated_gap(self):
        self.assertEqual(mixer.PERIOD_GAP, 1.0)


if __name__ == '__main__':
    unittest.main()
