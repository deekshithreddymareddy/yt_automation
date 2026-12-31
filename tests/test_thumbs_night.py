"""Fear thumbnails after the Mary Celeste rehearsal (one thumbnail of three, and that one wordless): a night
picture's subject is judged against the night around it, a bare lamp or glare is no lit subject, a scene's thing is
never its era and region, an empty scene shows nobody, a wordless idea also gets the video's words, and three
thumbnails are made whenever three pictures can be. Nothing here loads a model: the painter and the checker are fakes."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import thumbs
from thumbs import Source
from test_fear_thumbs import (MISSING, FakeMatcher, Scored, candle_room, dark_lit, fear_idea, fear_plan, muddy,
                              told)

WIDTH, HEIGHT = thumbs.SIZE
ERA, REGION = 'December 1872', 'North Atlantic, between the Azores and Portugal'


def foggy_ship(size: tuple = thumbs.SIZE, left: bool = False, seed: int = 11) -> Image.Image:
    """A ship at dusk against a grey sky: pale, textured sails (luma 96-116) and a dark hull, nothing above luma
    120 (the old LIT_LEVEL) anywhere. The rehearsal's brigantine at dusk was turned down for that."""
    rng = np.random.default_rng(seed)
    width, height = size
    rows = np.arange(height, dtype=np.float32)[:, None]
    pixels = np.repeat(np.where(rows < 0.62 * height, 58 + 12 * rows / (0.62 * height), 44).astype(np.float32), width, axis=1)
    x0 = 0.08 if left else 0.60
    sails = cv2.resize(rng.integers(96, 117, (8, 8)).astype(np.float32), (int(0.28 * width), int(0.36 * height)),
                       interpolation=cv2.INTER_NEAREST)
    top = int(0.22 * height)
    pixels[top:top + sails.shape[0], int(x0 * width):int(x0 * width) + sails.shape[1]] = sails
    for offset in (0.07, 0.14, 0.21):  # The masts.
        x = int((x0 + offset) * width)
        cv2.line(pixels, (x, int(0.12 * height)), (x, int(0.60 * height)), 30.0, 5)
    cv2.rectangle(pixels, (int((x0 - 0.02) * width), int(0.58 * height)), (int((x0 + 0.30) * width), int(0.66 * height)), 26.0, -1)
    pixels = np.clip(pixels + rng.normal(0, 2.5, pixels.shape), 0, 116)
    return Image.fromarray(np.repeat(pixels[..., None], 3, axis=2).astype(np.uint8))


def dim_barrels(size: tuple = thumbs.SIZE, seed: int = 12) -> Image.Image:
    """Barrels in a dim hold by one lantern: very dark (mean luma about 15), the barrels at 27-40, nothing near
    luma 120. Lifted as graded (seen_grey), they stand out; unlifted, and to the old gate, nothing is lit."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = np.clip(rng.normal(12, 3, (height, width)), 0, 255).astype(np.float32)
    for index in range(3):
        centre = (int((0.60 + 0.10 * index) * width), int(0.58 * height))  # Side by side, touching.
        cv2.ellipse(pixels, centre, (int(0.055 * width), int(0.22 * height)), 0, 0, 360, 27.0 + 3 * index, -1)
        for band in (-0.12, 0.0, 0.12):  # The hoops catch the light.
            y = int((0.58 + band) * height)
            cv2.line(pixels, (centre[0] - int(0.05 * width), y), (centre[0] + int(0.05 * width), y), 40.0, 6)
    return Image.fromarray(np.repeat(pixels[..., None], 3, axis=2).astype(np.uint8))


def flat_fog(size: tuple = thumbs.SIZE, seed: int = 13) -> Image.Image:
    """Grey fog with nothing in it (an empty grey sea, masts lost in fog): soft shading from 55 to 80, no subject."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = cv2.resize(rng.uniform(55, 80, (9, 16)).astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
    pixels = np.clip(pixels + rng.normal(0, 2.0, pixels.shape), 0, 255)
    return Image.fromarray(np.repeat(pixels[..., None], 3, axis=2).astype(np.uint8))


def bare_light(size: tuple = thumbs.SIZE, axes: tuple = (0.09, 0.18)) -> Image.Image:
    """A bare bulb or lamp globe, blown to white, in a dark room it does not light."""
    width, height = size
    pixels = np.full((height, width), 22.0, np.float32)
    cv2.ellipse(pixels, (int(0.72 * width), int(0.45 * height)), (int(axes[0] * width), int(axes[1] * height)), 0, 0, 360,
                255.0, -1)
    return Image.fromarray(np.repeat(pixels[..., None], 3, axis=2).astype(np.uint8))


def grey(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert('L'))


class PeopleMatcher:
    """A clip checker that sees people in every picture (or in none): "with people in it" fits by 3 more than
    "an empty" one; everything else fits a little."""

    def __init__(self, people: bool = True):
        self.people = people
        self.texts = []

    def logits(self, pictures, texts):
        self.texts.append(list(texts))
        row = [(3.0 if self.people else -2.0) if text.endswith('with people in it') else
               -1.0 if ' an empty ' in f' {text}' else 0.0 for text in texts]
        return np.array([row for _ in pictures], np.float64)


class MurkPainter:
    """Paints only flat fog: every painted picture fails the lit gate."""

    def __init__(self):
        self.calls = []

    def paint(self, prompts, *, seeds=None, size=None, look=None, negative=None, stop=None):
        self.calls.append(list(prompts))
        return [flat_fog(size=(1344, 768), seed=20 + index) for index, _ in enumerate(prompts)]


class NightLightTests(unittest.TestCase):
    def setUp(self):
        thumbs.font(64)
        patcher = patch.object(thumbs, 'YUNET', MISSING)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_night_subject_with_nothing_above_the_old_level_passes(self):
        luma = grey(foggy_ship())
        self.assertEqual(int((luma > thumbs.LIT_LEVEL).sum()), 0)  # The old gate saw nothing lit.
        self.assertGreaterEqual(float(thumbs.standout(thumbs._at_width(luma)).mean()), thumbs.STANDOUT_BLOB)
        self.assertEqual(thumbs.light_reasons(luma, 'fear'), [])
        made = thumbs.settle(Source(foggy_ship(), 'paint', ai=True), fear_idea('NO ONE ABOARD', 'place', 'NO'), 'picture',
                             genre='fear')
        self.assertNotIn('lit', made.checks['reasons'])
        self.assertTrue(made.checks['passed'], made.checks)

    def test_a_dim_lantern_lit_subject_is_judged_as_it_is_seen(self):
        picture = dim_barrels()
        self.assertLess(float(grey(picture).mean()), 30)
        self.assertIn('lit', thumbs.light_reasons(grey(picture), 'fear'))  # Unlifted, it is too dim to stand out.
        self.assertNotIn('lit', thumbs.light_reasons(grey(picture), 'fear', picture=thumbs.seen_grey(picture)))
        made = thumbs.settle(Source(picture, 'paint', ai=True), fear_idea('9 BARRELS', 'clue', '9'), 'card', genre='fear')
        self.assertNotIn('lit', made.checks['reasons'])
        self.assertEqual(made.notes['picture'].shape[1], 480)

    def test_flat_fog_and_murk_still_fail(self):
        self.assertIn('lit', thumbs.light_reasons(grey(flat_fog()), 'fear'))
        for picture in (flat_fog(), muddy()):
            made = thumbs.compose(Source(picture, 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'), 'picture', genre='fear')
            self.assertIn('lit', thumbs.check(made)['reasons'])
            # The shade for the words is not part of what is measured: it would make the free side stand out.
            self.assertLess(float(thumbs.standout(made.notes['picture']).mean()), thumbs.STANDOUT_BLOB)

    def test_a_bare_lamp_or_glare_is_no_lit_subject(self):
        bulb = grey(bare_light())
        # It is bright enough for the old LIT_SHARE rule, but what is bright is the light itself.
        self.assertGreaterEqual(float((bulb > thumbs.LIT_LEVEL).mean()), thumbs.LIT_SHARE)
        self.assertEqual(thumbs.light_reasons(bulb, 'fear'), ['lit'])
        glare = grey(bare_light(axes=(0.16, 0.30)))
        self.assertGreaterEqual(float((glare > thumbs.BLOWN).mean()), thumbs.BLOWN_MOST)
        self.assertEqual(thumbs.light_reasons(glare, 'fear'), ['lit'])
        # A candle that lights the room around it, and a lit subject, still pass.
        self.assertEqual(thumbs.light_reasons(grey(candle_room()), 'fear'), [])
        self.assertEqual(thumbs.light_reasons(grey(dark_lit()), 'fear'), [])

    def test_a_night_subject_under_the_words_fails(self):
        luma = grey(foggy_ship(left=True))
        self.assertEqual(thumbs.light_reasons(luma, 'fear'), [])
        self.assertEqual(thumbs.light_reasons(luma, 'fear', text_box=(0, 0, 0.55 * WIDTH, 0.7 * HEIGHT)), ['lit'])

    def test_the_explainer_light_gate_is_unchanged(self):
        self.assertEqual(thumbs.light_reasons(grey(foggy_ship()), 'explainer'), [])
        self.assertEqual(thumbs.light_reasons(grey(dim_barrels()), 'explainer'), ['luma'])
        made = thumbs.compose(Source(foggy_ship(), 'frame'), {'style': 'object', 'text': 'THE SHIP', 'highlight': 'SHIP'},
                              'picture')
        self.assertNotIn('picture', made.notes)


class SceneThingTests(unittest.TestCase):
    def test_the_thing_is_never_the_era_and_region(self):
        scene = f'{ERA}, {REGION}, nine empty wooden barrels in a dim ship hold lit by one lantern'
        thing = thumbs.fear_thing(scene, ERA, REGION)
        self.assertEqual(thing, 'a dark photo of a wooden barrels')
        dyatlov = ('February 1959', 'Kholat Syakhl, northern Urals')
        for scene, (era, region), wanted in (
                (f'{ERA}, {REGION}, a small empty rowing boat on a dark night sea under moonlight', (ERA, REGION),
                 'a dark photo of a small rowing boat'),
                (f'{ERA}, {REGION}, a two-masted brigantine under partial sail on a grey sea at dusk, empty deck', (ERA, REGION),
                 'a dark photo of a two-masted brigantine'),
                ('February 1959, Kholat Syakhl, northern Urals, a torn canvas tent half buried in snow lit by a torch', dyatlov,
                 'a dark photo of a torn canvas tent'),
                ('February 1959, Kholat Syakhl, northern Urals, nine pairs of boots left by the tent in deep shadow', dyatlov,
                 'a dark photo of a pairs of boots')):
            self.assertEqual(thumbs.fear_thing(scene, era, region), wanted)
        # A scene that names only its light has no thing: the stamp is not one, and the words stand in.
        self.assertEqual(thumbs.fear_thing(f'{ERA}, {REGION}, lit only by moonlight', ERA, REGION), '')
        idea = {'text': 'NO ONE ABOARD', 'payoff': 'Nobody was on her.', 'scene': f'{ERA}, {REGION}, under moonlight', 'thing': ''}
        self.assertEqual(thumbs._wanted(idea), 'NO ONE ABOARD Nobody was on her.')

    def test_a_plan_idea_is_checked_on_its_own_thing(self):
        plan = fear_plan({'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'chapter': 1,
                          'scene': 'three oilskin coats on hooks in a dim hut lit by one lantern'})
        idea = thumbs.fear_ideas_for(plan, told(), [])[0]
        self.assertIn('oilskin coats', idea['thing'])
        self.assertNotIn('1900', idea['thing'])
        self.assertNotIn('hebrides', idea['thing'])


class EmptySceneTests(unittest.TestCase):
    def setUp(self):
        thumbs.font(64)
        patcher = patch.object(thumbs, 'YUNET', MISSING)
        patcher.start()
        self.addCleanup(patcher.stop)

    def boat(self) -> dict:
        scene = f'{ERA}, {REGION}, a small empty rowing boat on a dark night sea under moonlight'
        return {**fear_idea('', 'silhouette'), 'scene': scene, 'thing': thumbs.fear_thing(scene, ERA, REGION)}

    def test_a_picture_with_people_is_turned_down_for_an_empty_scene(self):
        idea, source = self.boat(), Source(dark_lit(), 'paint', ai=True)
        self.assertTrue(thumbs._empty_scene(idea))
        self.assertEqual(thumbs.people_texts(idea), ('a dark photo of a small rowing boat with people in it',
                                                     'a dark photo of an empty small rowing boat'))
        self.assertTrue(thumbs._peopled(source, idea, PeopleMatcher(people=True)))
        self.assertFalse(thumbs._peopled(Source(dark_lit(), 'paint', ai=True), idea, PeopleMatcher(people=False)))
        # Not asked of a scene that is not empty, of an explainer idea, or without a checker.
        self.assertFalse(thumbs._peopled(Source(dark_lit(), 'paint', ai=True), fear_idea('3 KEEPERS', 'clue'), PeopleMatcher()))
        explainer = {'style': 'object', 'text': 'EMPTY ROOM', 'scene': 'an empty classroom'}
        self.assertFalse(thumbs._peopled(Source(dark_lit(), 'paint', ai=True), explainer, PeopleMatcher()))
        self.assertFalse(thumbs._peopled(Source(dark_lit(), 'paint', ai=True), idea, None))
        for empty in ('nobody aboard the ship', 'an abandoned tent on the slope', 'the deck with no crew', 'a deserted camp'):
            self.assertTrue(thumbs._empty_scene({**idea, 'scene': empty}), empty)
        self.assertFalse(thumbs._empty_scene({**idea, 'scene': 'a lifeboat on the sea'}))

    def test_painted_people_in_an_empty_boat_are_painted_again_and_never_used(self):
        idea = self.boat()
        painter = MurkPainter()
        with patch.object(thumbs, '_faces_of', return_value=[]):
            kept = thumbs.paint_sources(painter, [idea], [0], matcher=PeopleMatcher(people=True), genre='fear')
        self.assertEqual(kept, [])
        self.assertEqual(len(painter.calls), 2)  # Painted, then painted again.
        self.assertTrue(all(prompt.startswith('empty small rowing boat, ') for prompt in painter.calls[1]))
        with patch.object(thumbs, '_faces_of', return_value=[]):
            kept = thumbs.paint_sources(MurkPainter(), [idea], [0], matcher=PeopleMatcher(people=False), genre='fear')
        self.assertTrue(kept)

    def test_fear_candidates_skip_the_video_pictures_with_people_in_an_empty_scene(self):
        plan = fear_plan({'style': 'object', 'text': 'THE LAMP', 'chapter': 1,
                          'scene': 'a small empty rowing boat on a dark sea'})
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'host_sources', return_value=[]):
            dark_lit(seed=5).save(Path(folder) / 'picture1-1.png')
            made = thumbs.fear_candidates(plan=plan, chapters=told(), starts=[0, 90, 180], studio=True, work=Path(folder),
                                          shown=[], cover=None, painter=None, matcher=PeopleMatcher(people=True))
        self.assertFalse(any(c.source.kind == 'gallery' for c in made))


class WordsAndThreeTests(unittest.TestCase):
    def setUp(self):
        thumbs.font(64)
        patcher = patch.object(thumbs, 'YUNET', MISSING)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_wordless_idea_is_also_drawn_with_the_video_words_and_those_lead(self):
        plan = fear_plan({'style': 'silhouette', 'text': '', 'chapter': 1, 'scene': 'a house under the moon'},
                         thumbnail_text='Never found')
        ideas = thumbs.fear_ideas_for(plan, told(), [])
        self.assertEqual((ideas[0]['text'], ideas[0]['lent']), ('', 'NEVER FOUND'))
        painter = type('Painter', (), {'paint': lambda self, prompts, **_: [dark_lit(seed=index + 1, size=(1344, 768))
                                                                            for index, _ in enumerate(prompts)]})()
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'host_sources', return_value=[]):
            made = thumbs.fear_candidates(plan=plan, chapters=told(), starts=[0, 90, 180], studio=True, work=Path(folder),
                                          shown=[], cover=None, painter=painter, matcher=FakeMatcher())
        texts = {c.notes.get('text') or '' for c in made if c.checks['passed']}
        self.assertIn('', texts)
        self.assertIn('NEVER FOUND', texts)
        chosen = thumbs.choose(made, 3)
        self.assertEqual(chosen[0].notes['text'], 'NEVER FOUND')
        # A wordless thumbnail never leads while one with words is strong, whatever their scores.
        wordless, worded = Scored('', 0.9, clip='p1'), Scored('NEVER FOUND', 0.2, clip='p2')
        wordless.notes['wordless'] = True
        self.assertEqual(thumbs.fear_pick([wordless, worded], 3), [worded, wordless])

    def test_three_thumbnails_when_the_painted_pictures_fail(self):
        plan = fear_plan({'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'chapter': 1, 'scene': 'three coats'},
                         {'style': 'object', 'text': 'THE LAMP', 'chapter': 2, 'scene': 'a lamp'},
                         {'style': 'place', 'text': 'NEVER FOUND', 'chapter': 3, 'scene': 'a jetty'})
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'host_sources', return_value=[]):
            for chapter in (1, 2, 3):  # Each chapter's first pictures are fog; its third is a lit subject.
                flat_fog(seed=30 + chapter).save(Path(folder) / f'picture{chapter}-1.png')
                flat_fog(seed=40 + chapter).save(Path(folder) / f'picture{chapter}-2.png')
                dark_lit(seed=50 + chapter).save(Path(folder) / f'picture{chapter}-3.png')
            with self.assertLogs('thumbs', 'INFO') as said:
                rows = thumbs.make_long_thumbnails(plan=plan, chapters=told(), starts=[0, 90, 180], studio=True,
                                                   work=Path(folder), folder=Path(folder), shown=[], cover=None,
                                                   painter=MurkPainter(), matcher=FakeMatcher())
        self.assertEqual(len(rows), 3, rows)
        self.assertEqual(len({row['text'] for row in rows}), 3)
        self.assertTrue(all(row['source'] == 'gallery' for row in rows))
        self.assertTrue(any('more of the video\'s pictures are tried' in line for line in said.output))

    def test_a_picture_that_failed_only_on_its_looks_fills_a_place_left_empty(self):
        passed = Scored('3 KEEPERS', 0.5, clip='p1', style='clue')

        def failed(text, clip, reasons, style='object'):
            c = Scored(text, 0.0, clip=clip, style=style)
            c.checks = {'passed': False, 'reasons': reasons, 'contrast': 8.0, 'cap_small': 20}
            return c

        murky, blurred = failed('THE LAMP', 'p2', ['lit']), failed('NEVER FOUND', 'p3', ['sharpness', 'lit'], 'place')
        misplaced, same = failed('ROOM 9', 'p4', ['badge']), failed('THE LAMP', 'p1', ['lit'])
        with self.assertLogs('thumbs', 'WARNING') as said:
            chosen = thumbs.choose([passed, murky, blurred, misplaced, same], 3)
        self.assertEqual(chosen, [passed, murky, blurred])
        self.assertEqual(len(said.output), 2)
        # Never a thumbnail whose words do not read or sit in the wrong place, nor a picture used already.
        self.assertEqual(thumbs.choose([passed, misplaced, same], 3), [passed])
        # The explainer's choice is unchanged: only what passed.
        plain = Scored('A', 0.5, clip='p1')
        plain.notes = {'text': 'A'}
        self.assertEqual(thumbs.choose([plain, failed('B', 'p2', ['lit'])], 3), [plain])

    def test_a_run_left_short_says_why(self):
        plan = fear_plan({'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'chapter': 1, 'scene': 'three coats'})
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'host_sources', return_value=[]), \
                self.assertLogs('thumbs', 'WARNING') as said:
            rows = thumbs.make_long_thumbnails(plan=plan, chapters=told(), starts=[0, 90, 180], studio=True,
                                               work=Path(folder), folder=Path(folder), shown=[], cover=None,
                                               painter=MurkPainter(), matcher=FakeMatcher())
        self.assertLess(len(rows), 3)
        self.assertTrue(any('of 3 fear thumbnails made' in line and 'lit' in line for line in said.output), said.output)


if __name__ == '__main__':
    unittest.main()
