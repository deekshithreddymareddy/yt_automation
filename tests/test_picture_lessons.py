"""One test for each picture fault of the first real long video (Dyatlov Pass): today's code refuses it or repairs it.

The checker's answers used here are the ones SigLIP really gave (fit.Matcher) for that video's own frames and for paintings
made by this PC's painter, so each test also says that the real picture would be caught. Offline, no graphics card."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import imagegen  # noqa: E402
import mixer  # noqa: E402
import shortmaker  # noqa: E402
from youtuber import editstyle, pictures  # noqa: E402

ERA, REGION = 'February 1959', 'Northern Urals'
STYLE = editstyle.load('unsolved_mystery')
TENT_LINE, TENT = 'One end had collapsed under the snow.', 'a canvas tent on a bare snowy slope'


class Checker:
    """Scores every text -14 for every picture except those given; a list gives one score per call, the last one stays."""

    def __init__(self, scores=None, fits=True):
        self.scores, self.fits, self.asked = dict(scores or {}), fits, []

    def logits(self, shown, texts):
        self.asked.append(list(texts))
        row = []
        for text in texts:
            score = self.scores.get(text, 5.0 if text.startswith((imagegen.FEAR_ASK, imagegen.PHOTO_ASK)) and ' people in it' not in text
                                    and 'an empty' not in text and self.fits else -14.0)
            row.append((score.pop(0) if len(score) > 1 else score[0]) if isinstance(score, list) else score)
        return np.asarray([row for _ in shown])

    def judge(self, description, frames, tags=''):
        return {'fits': True}


class Painter:
    def __init__(self, *levels):
        self.levels, self.calls = list(levels) or [90], []

    def paint(self, prompts, *, on_picture, **options):
        self.calls.append(list(prompts))
        for index in range(len(prompts)):
            level = self.levels.pop(0) if len(self.levels) > 1 else self.levels[0]
            on_picture(index, Image.new('RGB', (64, 36), (level,) * 3))


def paint(description, checker, painter=None, **options):
    painter, kept = painter or Painter(), {}
    options = {'genre': 'fear', 'era': ERA, 'region': REGION, **options}
    reports = imagegen.paint_sentences(painter, [description], matcher=checker, keep=kept.__setitem__, **options)
    return painter, reports[0], kept


def grey(level=90):
    return np.full((90, 160, 3), level, np.uint8)


def stock(line, picture, scores, level=90, about='', genre='fear'):
    """The clip mixer would show for a sentence, or None."""
    sentence = {**mixer._sentences({'segments': [{'lines': [line], 'pictures': [picture]}]}, ERA, True, genre, REGION)[0], 'twins': None}
    with patch.object(mixer, 'frames_from', lambda *a: [grey(level)] * 4):
        return mixer._try_clip(SimpleNamespace(download=lambda clip: 'a.mp4'), Checker(scores), sentence, {'id': 1, 'about': about}, b'')


class StockLessons(unittest.TestCase):
    def test_a_good_clip_passes(self):
        self.assertIsNotNone(stock('The slope was bare.', 'a bare snowy mountain slope', {}))

    def test_the_ski_resort(self):
        self.assertIsNone(stock('Nothing grew on that open slope.', 'a bare snowy mountain slope', {'a ski resort with buildings': -5.0}))
        terms = pictures.veto_terms(STYLE, era=ERA, region=REGION, story='The tent')
        self.assertIn('ski resort', pictures.stock_fault({'about': 'alps, ski resort, snow'}, STYLE, terms))

    def test_the_road_with_headlights(self):
        self.assertIsNone(stock('It was like a car crash.', 'a dark forest at night', {'car headlights on a road': -4.1}))
        # The sentence itself says "car crash", and its picture names a road: a clip of today's cars is still refused.
        terms = pictures.veto_terms(STYLE, era=ERA, region=REGION, story='The force of a car crash, a forest road at night')
        self.assertTrue(pictures.stock_fault({'about': 'road, cars, night, drone'}, STYLE, terms))

    def test_alpine_peaks_for_the_urals(self):
        # Shot 113 of the video, by its real scores: under the old rule (peaks higher than hill) it passed.
        self.assertIsNone(stock('It stood on Kholat Syakhl.', 'a bare mountain at dusk',
                                {'jagged rocky alpine mountain peaks': -6.4, 'a low rounded snowy hill': -6.3}))
        self.assertIsNotNone(stock('It stood on Kholat Syakhl.', 'a bare mountain at dusk',
                                   {'jagged rocky alpine mountain peaks': -10.2, 'a low rounded snowy hill': -0.1}))

    def test_puffer_jackets(self):
        coats = {'people in modern puffer jackets': -4.3}
        self.assertIsNone(stock('Two of them were found there.', 'two hikers in the snow', coats))
        self.assertIsNotNone(stock('Two of them were found there.', 'two hikers in the snow', coats, genre='explainer'))

    def test_a_near_black_clip(self):
        self.assertIsNone(stock('The sky was clear.', 'a night sky over a slope', {}, level=5))
        self.assertIn('too dark', pictures.stock_fault({'about': 'night, stars'}, STYLE, (), frames=[grey(5)] * 3))

    def test_a_whole_tent_or_people_in_it(self):
        whole, crowd = {'a tent standing upright': -3.0}, {mixer.TENT_SIGHTS[0]: 0.6, mixer.TENT_SIGHTS[1]: -0.9}
        self.assertIsNone(stock(TENT_LINE.replace('One end', 'The tent'), TENT, whole))
        self.assertIsNotNone(stock('The tent stood on the slope.', TENT, whole))
        self.assertIsNone(stock('They found the tent empty.', TENT, crowd))
        self.assertIsNone(stock('The tent stood on the slope.', TENT, crowd))
        self.assertIsNotNone(stock('Two men sat in the tent.', 'two men in a canvas tent', crowd))


class ShortLessons(unittest.TestCase):
    """A fear Short refuses the same clips; any other Short is made as before."""

    def fault(self, scores, say='The tent had collapsed.', want=TENT, level=90, genre='fear'):
        check = shortmaker._stock_fault({'era': ERA, 'region': REGION, 'title': 'The tent'}, genre)
        return check and check({'want': want, 'line': say}, {'id': 1, 'about': 'snow'}, [grey(level)] * 4, Checker(scores))

    def test_the_same_clips_are_refused(self):
        self.assertEqual(self.fault({}), '')
        self.assertTrue(self.fault({'a tent standing upright': -3.0}))
        self.assertTrue(self.fault({}, level=5))
        self.assertTrue(self.fault({'jagged rocky alpine mountain peaks': -6.4}, 'It stood there.', 'a bare mountain'))
        self.assertTrue(self.fault({'a road with cars': -4.0}, 'It snowed.', 'a snowy forest'))

    def test_other_shorts_have_no_new_check(self):
        self.assertIsNone(self.fault({}, genre='explainer'))


class PaintedLessons(unittest.TestCase):
    def assertRepaired(self, description, scores, fault, painter=None):
        """The first painting has the fault and is painted again; the second is shown. With the fault again: nothing is shown."""
        still = {text: (score[0] if isinstance(score, list) else score) for text, score in scores.items()}
        fresh = {text: (list(score) if isinstance(score, list) else score) for text, score in scores.items()}
        painter, report, kept = paint(description, Checker(fresh), painter)
        self.assertEqual((len(painter.calls), report['repainted'], list(kept)), (2, True, [0]))
        if fault:
            _, report, kept = paint(description, Checker(still))
            self.assertEqual((report['fault'], kept), (fault, {}))
        return painter

    def test_a_good_painting_is_painted_once(self):
        for text in ('a bare snowy slope at night', 'a wooden crate in a storeroom', TENT, 'two hikers in the snow'):
            painter, report, kept = paint(text, Checker())
            self.assertEqual((len(painter.calls), report['fault'], list(kept)), (1, '', [0]), text)

    def test_alpine_peaks(self):
        painter = self.assertRepaired('a bare mountain at dusk', {'jagged rocky alpine mountain peaks': [-6.4, -12.0]}, 'alpine peaks')
        self.assertNotIn('mountain', painter.calls[0][0])
        self.assertIn('long smooth treeless hill', painter.calls[0][0])
        painter, report, _ = paint('a bare mountain at dusk', Checker({'jagged rocky alpine mountain peaks': -6.4}), region='Swiss Alps')
        self.assertEqual((len(painter.calls), report['fault']), (1, ''))
        self.assertIn('mountain', painter.calls[0][0])

    def test_high_ground_is_reworded_only_where_it_should_be(self):
        scene = imagegen.fear_scene
        self.assertEqual(scene('a snowy mountain slope at night', ERA, REGION), 'a smooth snowy treeless hillslope at night')
        self.assertEqual(scene('a mountain pass', ERA, REGION), 'a low saddle between rounded treeless hills')
        for text in ('a mountain hut in the snow', 'a forest at night', TENT):
            self.assertEqual(scene(text, ERA, REGION), text)

    def test_puffer_jackets(self):
        painter = self.assertRepaired('two hikers facing each other', {'people in modern puffer jackets': [-4.3, -9.0]}, 'modern puffer jackets')
        self.assertIn('wool coats', painter.calls[1][0])
        self.assertEqual(paint('two hikers', Checker({'people in modern puffer jackets': -4.3}), era='2014')[1]['fault'], '')

    def test_a_near_black_painting(self):
        self.assertRepaired('a bare slope at night', {}, '', Painter(5, 90))
        self.assertEqual(paint('a bare slope at night', Checker(), Painter(5))[2], {})

    def test_a_collapsed_tent_is_never_a_whole_one(self):
        described = imagegen.match_state('The tent had collapsed under the snow.', TENT)
        painter = self.assertRepaired(described, {'a tent standing upright': [-1.9, -9.0]}, 'a tent standing whole')
        for prompt in (call[0] for call in painter.calls):
            self.assertNotRegex(prompt, r'\btents?\b')
            self.assertIn('canvas lying under drifted snow', prompt)
        self.assertEqual(paint(TENT, Checker({'a tent standing upright': -1.9}))[1]['fault'], '')

    def test_two_men_in_a_tent_nobody_is_said_to_be_in(self):
        people, empty = 'a dark photo of a tent with people in it', 'a dark photo of an empty tent'
        for line in ('They found the tent empty.', 'The tent stood on the slope.'):
            self.assertRepaired(imagegen.match_state(line, TENT), {people: [0.6, -3.0], empty: -0.9}, '')
            self.assertEqual(paint(imagegen.match_state(line, TENT), Checker({people: 0.6, empty: -0.9}))[2], {})
        self.assertEqual(len(paint('two men in a canvas tent', Checker({people: 0.6, empty: -0.9}))[0].calls), 1)

    def test_gibberish_letters_on_a_box(self):
        letters = {'a box with printed letters on it': [-1.6, -5.4]}
        self.assertRepaired('a cardboard box of case files on a shelf', letters, 'writing')
        for text in ('a man with a newspaper at a table', 'a letter in a box'):  # What is written on is asked for.
            self.assertEqual(paint(text, Checker({'a box with printed letters on it': -1.6}))[1]['fault'], '')
        safe = 'a note in a box, with no readable writing'
        self.assertEqual(paint(safe, Checker({'a box with printed letters on it': -1.6}))[1]['fault'], '')

    def test_a_newspaper_has_no_nonsense_masthead(self):
        scene = imagegen.fear_scene('an old newspaper on a table, with no readable writing', ERA, REGION)
        self.assertEqual(scene, 'a bundle of old folded papers tied with string on a table, seen edge-on')
        for text in ('a man reading a newspaper', 'a typed letter on a desk'):
            self.assertEqual(imagegen.fear_scene(text, ERA, REGION), text)

    def test_a_checker_that_says_yes_to_everything_finds_no_fault(self):
        yes = SimpleNamespace(logits=lambda shown, texts: np.full((len(shown), len(texts)), 5.0))
        self.assertEqual(paint(TENT, yes)[1]['fault'], '')

    def test_explainers_are_painted_as_before(self):
        scores = {'a box with printed letters on it': -1.0, 'people in modern puffer jackets': -1.0, 'a tent standing upright': 0.0}
        painter, report, _ = paint('a man at a collapsed tent on a mountain', Checker(scores), Painter(5), genre='explainer', era='', region='')
        self.assertEqual((len(painter.calls), report['fault']), (1, ''))
        self.assertIn('a man at a collapsed tent on a mountain', painter.calls[0][0])

    def test_one_forest_five_times(self):
        noise = np.random.default_rng(1).integers(40, 200, (6, 8, 3), np.uint8)
        forest = Image.fromarray(noise).resize((320, 240), Image.Resampling.BICUBIC)
        painter = SimpleNamespace(calls=[], paint=None)

        def same(prompts, *, on_picture, **options):
            painter.calls.append(len(prompts))
            for index in range(len(prompts)):
                on_picture(index, forest)
        painter.paint = same
        texts = [f'a dark pine forest, view {n}' for n in range(5)]
        reports = imagegen.paint_sentences(painter, texts, genre='fear', era=ERA, region=REGION, matcher=Checker(), keep=lambda *a: None, seen=[])
        self.assertEqual((painter.calls, [row['twin'] for row in reports]), ([5, 4], [False] + [True] * 4))
        # And what is still the same forest after that loses its place in the video.
        book, sig = pictures.Lookbook(STYLE), pictures.signature(forest)
        rows = [{'text': text, 'sig': sig, 'at': 5.0 * n} for n, text in enumerate(texts)]
        again, _ = pictures.repaint_plan(rows, book, chapter=3)
        self.assertEqual(len(again), 4)
        _, given_up = pictures.repaint_plan([{**row, 'sig': sig} for row in again], book, chapter=3, last=True)
        self.assertEqual(len(given_up), 4)


if __name__ == '__main__':
    unittest.main()
