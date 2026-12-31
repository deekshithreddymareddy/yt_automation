"""Fear thumbnails (build plan 7.2): the recipes, the red word, the dark-but-lit gates, wordless pictures, the
duotone silhouette and the honesty hooks. Nothing here loads a model: the painter and the clip checker are fakes."""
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

WIDTH, HEIGHT = thumbs.SIZE
MISSING = Path('no-such-folder') / 'missing.file'
SCRIPT = ('In December 1900 the relief boat reached the lighthouse on Eilean Mor. Three keepers were gone. '
          'The clock had stopped at 3:17. The log, according to the records, ended on the fifteenth of December. '
          'The three men were never found.')


def dark_lit(seed: int = 1, size: tuple = thumbs.SIZE, box: tuple = (0.60, 0.22, 0.30, 0.52)) -> Image.Image:
    """A night picture: about 85% of it below luma 30, one lit, textured subject on the right."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = np.clip(rng.normal(15, 4, (height, width, 3)), 0, 255).astype(np.uint8)
    thing = rng.integers(130, 245, (12, 12, 3)).astype(np.uint8)
    wide, tall = round(box[2] * width), round(box[3] * height)
    thing = cv2.resize(thing, (wide, tall), interpolation=cv2.INTER_NEAREST)
    left, top = round(box[0] * width), round(box[1] * height)
    pixels[top:top + tall, left:left + wide] = thing
    return Image.fromarray(pixels)


def muddy(seed: int = 2, size: tuple = thumbs.SIZE) -> Image.Image:
    """A murky picture with detail but nothing lit: its thing's texture (30-75) barely rises from the murk around
    it (20-70). Its thing once ran to luma 110, which is a dim subject standing out of the night: the fear gate
    judges a subject against the night around it since the Mary Celeste rehearsal (thumbs.standout)."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = cv2.resize(rng.integers(20, 70, (9, 16, 3)).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
    thing = cv2.resize(rng.integers(30, 75, (12, 12, 3)).astype(np.uint8), (round(0.3 * width), round(0.5 * height)),
                       interpolation=cv2.INTER_NEAREST)
    pixels[round(0.22 * height):round(0.22 * height) + thing.shape[0], round(0.6 * width):round(0.6 * width) + thing.shape[1]] = thing
    return Image.fromarray(pixels)


def mid_grey(seed: int = 4, size: tuple = thumbs.SIZE) -> Image.Image:
    """A mid-grey picture with a bright subject: red letters cannot reach 3:1 on it."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = np.clip(rng.normal(120, 6, (height, width, 3)), 0, 255).astype(np.uint8)
    thing = cv2.resize(rng.integers(150, 250, (12, 12, 3)).astype(np.uint8), (round(0.3 * width), round(0.5 * height)),
                       interpolation=cv2.INTER_NEAREST)
    pixels[round(0.22 * height):round(0.22 * height) + thing.shape[0], round(0.6 * width):round(0.6 * width) + thing.shape[1]] = thing
    return Image.fromarray(pixels)


def night_house(size: tuple = thumbs.SIZE) -> Image.Image:
    """A painted-looking night scene: a dim sky, a black house and trees, lit windows and a moon."""
    width, height = size
    rng = np.random.default_rng(6)
    sky = np.linspace(70, 35, height, dtype=np.float32)[:, None, None] * np.float32((0.9, 0.95, 1.1))
    pixels = np.repeat(np.repeat(sky, width, axis=1), 1, axis=2) + rng.normal(0, 4, (height, width, 3))
    pixels[int(0.62 * height):] = 12  # The ground.
    pixels[int(0.35 * height):int(0.65 * height), int(0.38 * width):int(0.62 * width)] = 10  # The house.
    for x in (0.12, 0.85):  # Two trees.
        pixels[int(0.2 * height):, int(x * width):int(x * width) + 40] = 8
    for x in (0.42, 0.52):  # Lit windows.
        pixels[int(0.45 * height):int(0.52 * height), int(x * width):int(x * width) + 60] = (235, 200, 140)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    cv2.circle(pixels, (int(0.78 * width), int(0.14 * height)), 70, (230, 230, 225), -1)
    return Image.fromarray(pixels)


def fear_idea(text: str, style: str = 'object', highlight: str = '', chapter: int = 1, **more) -> dict:
    words = text.split()
    return {'style': style, 'text': text, 'highlight': highlight or (max(words, key=len) if words else ''),
            'chapter': chapter, 'payoff': '', 'scene': 'December 1900, a lighthouse lamp room at night', **more}


def fear_plan(*ideas, resolution: str = 'unsolved', **more) -> dict:
    plan = {'genre': 'fear', 'title': 'Three keepers lit the lamp and were never seen again', 'mood': 'dread',
            'thumbnail_text': 'Still open', 'resolution': resolution, 'era': 'December 1900',
            'region': 'Outer Hebrides, Scotland', 'people': [],
            'chapters': [{'title': f'Chapter {n + 1}', 'beats': []} for n in range(3)], 'thumbnail_ideas': list(ideas)}
    plan.update(more)
    return plan


def told(*lines) -> list[dict]:
    return [{'segments': [{'lines': [line]}]} for line in (lines or (SCRIPT, 'The boat crew searched the island.', 'Nobody knows.'))]


def reddish(image: Image.Image) -> int:
    pixels = np.asarray(image.convert('RGB')).astype(int)
    return int(((abs(pixels[..., 0] - thumbs.RED[0]) < 30) & (pixels[..., 1] < 60) & (pixels[..., 2] < 60)).sum())


def dominant_share(image: Image.Image, k: int = 3, near: float = 40.0) -> float:
    """The share of pixels within near (RGB distance) of the k colours that explain the picture best."""
    small = np.asarray(image.convert('RGB').resize((160, 90)), np.float32).reshape(-1, 3)
    cv2.setRNGSeed(3)
    _, labels, centres = cv2.kmeans(small, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 4,
                                    cv2.KMEANS_PP_CENTERS)
    distance = np.linalg.norm(small - centres[labels.ravel()], axis=1)
    return float((distance <= near).mean())


class FakePainter:
    """Stands in for imagegen.Painter: records what it was asked and paints dark, lit pictures."""

    def __init__(self):
        self.calls = []

    def paint(self, prompts, *, seeds=None, size=None, look=None, negative=None, stop=None):
        self.calls.append({'prompts': list(prompts), 'seeds': list(seeds or []), 'look': look})
        return [dark_lit(seed=index + 1, size=(1344, 768)) for index, _ in enumerate(prompts)]


class FakeMatcher:
    """Stands in for fit.Matcher: every picture fits every text a little; it records the texts it was asked."""

    def __init__(self):
        self.texts = []

    def logits(self, pictures, texts):
        self.texts.append(list(texts))
        return np.zeros((len(pictures), len(texts)))


def synthetic_host() -> Source:
    rng = np.random.default_rng(9)
    picture = Image.fromarray(np.clip(rng.normal(60, 20, (1080, 1920, 3)), 0, 255).astype(np.uint8))
    return Source(picture, 'host', clip_id='master.png', ai=True, face_box=(900.0, 150.0, 260.0, 320.0))


class FearThumbTests(unittest.TestCase):
    def setUp(self):
        thumbs.font(64)
        patcher = patch.object(thumbs, 'YUNET', MISSING)
        patcher.start()
        self.addCleanup(patcher.stop)

    # ----- the explainer is untouched -----------------------------------------------------------------

    def test_explainer_constants_and_defaults_are_unchanged(self):
        self.assertEqual(thumbs.LIFT_TO, 92)
        self.assertEqual(thumbs.DARK_SHARE, 0.25)
        self.assertEqual(thumbs.LUMA, (50, 200))
        self.assertEqual((thumbs.FEAR_LIFT_TO, thumbs.FEAR_DARK_SHARE, thumbs.FEAR_LUMA), (58, 0.55, (30, 200)))
        self.assertEqual(thumbs.RED, (200, 24, 24))
        # An idea with no words is still no explainer thumbnail.
        self.assertIsNone(thumbs.compose(Source(dark_lit(), 'frame'), fear_idea('', 'place'), 'picture'))

    # ----- the light gates -----------------------------------------------------------------------------

    def test_a_dark_picture_with_a_lit_subject_passes_fear_and_fails_explainer(self):
        luma = np.asarray(dark_lit().convert('L'))
        self.assertGreaterEqual(float((luma < 30).mean()), 0.70)
        self.assertEqual(thumbs.light_reasons(luma, 'fear'), [])
        self.assertEqual(thumbs.light_reasons(luma, 'explainer'), ['luma'])
        made = thumbs.settle(Source(dark_lit(), 'paint', ai=True), fear_idea('3 KEEPERS', 'clue', '3'), 'picture', genre='fear')
        self.assertTrue(made.checks['passed'], made.checks)

    def test_a_muddy_picture_with_nothing_lit_fails_the_fear_gates(self):
        luma = np.asarray(muddy().convert('L'))
        self.assertEqual(int((luma > 120).sum()), 0)
        self.assertIn('lit', thumbs.light_reasons(luma, 'fear'))
        made = thumbs.compose(Source(muddy(), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'), 'picture', genre='fear')
        self.assertIn('lit', thumbs.check(made)['reasons'])

    def test_the_light_must_not_sit_under_the_words(self):
        luma = np.asarray(dark_lit(box=(0.05, 0.10, 0.40, 0.45)).convert('L'))
        self.assertEqual(thumbs.light_reasons(luma, 'fear'), [])
        self.assertEqual(thumbs.light_reasons(luma, 'fear', text_box=(0, 0, 0.55 * WIDTH, 0.6 * HEIGHT)), ['lit'])

    # ----- the red word ---------------------------------------------------------------------------------

    def test_the_highlight_is_red_in_fear_and_yellow_or_teal_in_explainer(self):
        source = Source(dark_lit(), 'paint', ai=True)
        fear = thumbs.compose(source, fear_idea('ROOM 9', 'object', 'ROOM'), 'picture', genre='fear')
        self.assertEqual(fear.notes['accent'], thumbs.RED)
        self.assertGreater(reddish(fear.image), 2000)
        explainer = thumbs.compose(Source(dark_lit(), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'), 'picture')
        self.assertIn(explainer.notes['accent'], (thumbs.YELLOW, thumbs.TEAL))
        self.assertLess(reddish(explainer.image), 200)

    def test_red_that_would_not_read_becomes_white_with_a_red_bar(self):
        made = thumbs.compose(Source(mid_grey(), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'), 'picture',
                              genre='fear', alpha=0)
        self.assertTrue(made.notes.get('underline'))
        self.assertEqual(made.notes['fills'], [thumbs.WHITE])  # Every letter white now.
        self.assertGreater(reddish(made.image), 1000)  # The bar.
        # The bar sits under the word: below every capital of its line.
        red = np.argwhere(np.all(np.abs(np.asarray(made.image).astype(int) - thumbs.RED) < 30, axis=2))
        self.assertGreater(red[:, 0].min(), made.notes['rows'][0][1])

    def test_red_over_red_light_becomes_white_with_a_bar(self):
        picture = np.asarray(dark_lit()).copy()
        for top in range(60, 1080, 160):  # Red light strips behind the words, as in the host's studio.
            picture[top:top + 50, :1000] = (225, 30, 30)
        made = thumbs.compose(Source(Image.fromarray(picture), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'),
                              'picture', genre='fear', alpha=0)
        self.assertTrue(made.notes.get('underline'))
        # On plain darkness the same word stays red.
        dark = thumbs.compose(Source(dark_lit(), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'), 'picture',
                              genre='fear')
        self.assertFalse(dark.notes.get('underline'))
        self.assertIn(thumbs.RED, dark.notes['fills'])

    def test_the_card_sets_its_figure_large_with_no_box(self):
        # A white figure on a red rounded box looked like YouTube's logo: the figure is large and red, no box.
        made = thumbs.settle(Source(dark_lit(), 'paint', ai=True), fear_idea('11 DAYS', 'clue', '11'), 'card', genre='fear')
        self.assertTrue(made.checks['passed'], made.checks)
        self.assertIsNone(made.notes['box'])
        self.assertIn(thumbs.RED, made.notes['fills'])
        first, second = made.notes['rows'][:2]
        self.assertGreater(first[1] - first[0], 1.5 * (second[1] - second[0]))  # The figure is the big line.
        # Words before the figure go on a line above it, in order.
        bound = thumbs.settle(Source(dark_lit(), 'paint', ai=True), fear_idea('UP TO 9 DAYS ADRIFT', 'clue', '9'), 'card',
                              genre='fear')
        self.assertEqual(bound.notes['text'], 'UP TO 9 DAYS ADRIFT')
        self.assertEqual(len(bound.notes['rows']), 3)
        self.assertTrue(bound.checks['passed'], bound.checks)
        # The explainer's card keeps its box.
        explainer = thumbs.compose(Source(dark_lit(), 'paint', ai=True), fear_idea('11 DAYS', 'number', '11'), 'card')
        self.assertIsNotNone(explainer.notes['box'])

    # ----- wordless and silhouette ---------------------------------------------------------------------

    def test_an_empty_text_place_idea_renders(self):
        made = thumbs.settle(Source(dark_lit(), 'paint', ai=True), fear_idea('', 'place'), 'picture', genre='fear')
        self.assertIsNotNone(made)
        self.assertTrue(made.notes['wordless'])
        self.assertTrue(made.checks['passed'], made.checks)
        self.assertEqual(int(made.text_mask.max()), 0)
        ideas = thumbs.fear_ideas_for(fear_plan({'style': 'place', 'text': '', 'scene': 'a lighthouse at dusk'}), told(), [0, 100, 200])
        self.assertEqual([(idea['style'], idea['text'], idea['highlight']) for idea in ideas], [('place', '', '')])
        # Only place and silhouette may be wordless.
        ideas = thumbs.fear_ideas_for(fear_plan({'style': 'object', 'text': '', 'scene': 'a lamp'},
                                                {'style': 'place', 'text': '', 'scene': 'a lighthouse'}), told(), [])
        self.assertEqual([idea['style'] for idea in ideas], ['place'])

    def test_a_silhouette_has_at_most_three_dominant_colours(self):
        photo = night_house()
        for variant in range(len(thumbs.DUOTONES)):
            toned = thumbs.duotone(photo, variant)
            self.assertGreaterEqual(dominant_share(toned), 0.95)
            made = thumbs.settle(thumbs.duotone_source(Source(photo, 'paint', ai=True, owner=0), variant),
                                 fear_idea('', 'silhouette'), 'picture', genre='fear')
            self.assertTrue(made.checks['passed'], made.checks)
            self.assertGreaterEqual(dominant_share(made.image), 0.95)
            # Its colours are the variant's: near-black, the tone and the highlight.
            self.assertLess(np.linalg.norm(np.float32(toned.getpixel((960, 700))) - thumbs.DUOTONES[variant][0]), 12)
            self.assertLess(np.linalg.norm(np.float32(toned.getpixel((200, 200))) - thumbs.DUOTONES[variant][1]), 12)
            self.assertLess(np.linalg.norm(np.float32(toned.getpixel((1500, 150))) - thumbs.DUOTONES[variant][2]), 12)
        # Even blurred noise, which has every level, keeps to a few colours.
        rng = np.random.default_rng(5)
        noise = Image.fromarray(cv2.GaussianBlur(rng.integers(0, 255, (54, 96, 3)).astype(np.uint8), (0, 0), 2)).resize(
            thumbs.SIZE, Image.Resampling.BICUBIC)
        self.assertGreaterEqual(dominant_share(thumbs.duotone(noise, 0)), 0.85)

    def test_duotone_keeps_what_the_checker_measured(self):
        source = Source(dark_lit(), 'paint', ai=True, owner=2, clip_id='paint1')
        source.seen['logits'] = {'a photo of a house': 1.5}
        toned = thumbs.duotone_source(source, 1)
        self.assertEqual(toned.seen['logits'], {'a photo of a house': 1.5})
        self.assertEqual((toned.owner, toned.kind), (2, 'paint'))
        self.assertNotIn('interest', toned.seen)

    # ----- honesty and safety --------------------------------------------------------------------------

    def test_real_ghost_without_a_recording_is_rejected(self):
        plan = fear_plan({'style': 'object', 'text': 'REAL GHOST', 'scene': 'a lamp'},
                         {'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'scene': 'a lighthouse'})
        ideas = thumbs.fear_ideas_for(plan, told(), [])
        self.assertEqual([idea['text'] for idea in ideas], ['3 KEEPERS'])

    def test_claims_the_story_does_not_back_are_dropped(self):
        cases = {'UNSOLVED': fear_plan(resolution='solved'), 'TERRIFYING': fear_plan(), 'NEVER FOUND': fear_plan(),
                 'CAUGHT ON CAMERA': fear_plan(), 'DEC 1901': fear_plan(), 'JAMES DUCAT': fear_plan(
                     people=[{'name': 'James Ducat', 'role': 'suspect_never_charged'}])}
        for text, plan in cases.items():
            with self.subTest(text):
                plan['thumbnail_ideas'] = [{'style': 'object', 'text': text, 'scene': 'a lamp'},
                                           {'style': 'place', 'text': 'ROOM 9', 'scene': 'a room'}]
                lines = told('The three men vanished from the island.') if text == 'NEVER FOUND' else told()
                self.assertNotIn(text, [idea['text'] for idea in thumbs.fear_ideas_for(plan, lines, [])])
        plan = fear_plan({'style': 'object', 'text': 'NEVER FOUND', 'scene': 'a lamp'})
        self.assertEqual([idea['text'] for idea in thumbs.fear_ideas_for(plan, told(), [])], ['NEVER FOUND'])

    def test_every_scene_is_made_safe_and_checked_on_its_thing(self):
        plan = fear_plan({'style': 'object', 'text': 'THE LAMP', 'scene': "a woman's body on the kitchen floor, 1947"},
                         {'style': 'place', 'text': '', 'scene': 'a little girl at the window'})
        first, second = thumbs.fear_ideas_for(plan, told(), [])
        self.assertNotRegex(first['scene'], r'(?i)\bbody\b|woman')
        self.assertTrue(first['scene'].startswith('December 1900'))
        self.assertNotRegex(second['scene'], r'(?i)\bgirl')
        self.assertTrue(first['safety'] and second['safety'])
        self.assertNotIn('1900', first['thing'])
        self.assertTrue(first['thing'].startswith(thumbs.FEAR_ASK))
        self.assertEqual(thumbs._wanted(first), first['thing'])

    def test_fear_styles_and_words(self):
        plan = fear_plan({'style': 'face', 'text': 'still open?', 'scene': 'a lighthouse door ajar'},
                         {'style': 'number', 'text': 'stopped at 3:17 am', 'highlight': '3:17', 'scene': 'a clock'},
                         {'style': 'mystery', 'text': 'the lamp', 'scene': 'a lamp'})
        ideas = thumbs.fear_ideas_for(plan, told(), [0, 90, 180])
        self.assertEqual([idea['style'] for idea in ideas], ['host_evidence', 'clue', 'object'])
        self.assertEqual(ideas[0]['text'], 'STILL OPEN')  # No question mark.
        self.assertEqual(ideas[1]['text'], 'STOPPED AT 3:17 AM')  # Three words, or four short ones; the clock keeps its colon.
        self.assertEqual(ideas[1]['highlight'], '3:17')
        self.assertEqual(thumbs.fear_words('a very long clue that goes on'), 'A VERY LONG')

    def test_with_nothing_usable_the_host_carries_the_thumbnail_text(self):
        ideas = thumbs.fear_ideas_for(fear_plan({'style': 'object', 'text': 'SHOCKING', 'scene': 'x'}), told(), [])
        self.assertEqual((ideas[0]['style'], ideas[0]['text']), ('host_evidence', 'STILL OPEN'))
        ideas = thumbs.fear_ideas_for(fear_plan(thumbnail_text='real ghost'), told(), [])
        self.assertEqual(ideas[0]['text'], '')

    # ----- the whole designer ---------------------------------------------------------------------------

    def test_the_people_of_a_painted_thumbnail_wear_what_was_worn_then(self):
        """The airman of 1943 had a combat helmet and a rucksack: thumbnails never went through the video's own clothing rule."""
        painter = FakePainter()
        idea = {'style': 'silhouette', 'text': '80 MILES ON', 'chapter': 1, 'scene': 'One airman in a 1943 flight suit seen from behind, walking up a dune', 'thing': '', 'payoff': ''}
        old = {**idea, 'scene': 'one man at the top of a cliff path', 'era': 'December 1900'}
        thumbs.paint_sources(painter, [idea, old], [0, 1], genre='fear')
        asked = ' '.join(str(prompt) for call in painter.calls for prompt in (call[0] if isinstance(call, (tuple, list)) else call['prompts']))
        self.assertIn('leather flying jacket', asked)
        self.assertNotIn('flight suit', asked)
        self.assertIn('wool coats', asked)

    def test_paint_sources_paints_every_fear_recipe_in_the_fear_look(self):
        ideas = thumbs.fear_ideas_for(fear_plan(
            {'style': 'host_evidence', 'text': 'STILL OPEN', 'scene': 'a lighthouse door ajar'},
            {'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'scene': 'three oilskin coats on hooks'},
            {'style': 'silhouette', 'text': '', 'scene': 'a lighthouse with one lit window'}), told(), [])
        painter, matcher = FakePainter(), FakeMatcher()
        made = thumbs.paint_sources(painter, ideas, [0, 1, 2], matcher=matcher, subject='Mary', genre='fear')
        first = painter.calls[0]
        self.assertEqual(first['look'], thumbs.FEAR_THUMB_LOOK)
        self.assertEqual(len(first['prompts']), thumbs.MAX_PAINTS)
        self.assertEqual({source.owner for source in made}, {0, 1, 2})  # Every recipe got a picture in round one.
        self.assertFalse(any('Mary' in prompt for call in painter.calls for prompt in call['prompts']))
        # The explainer's order and look are unchanged.
        painter = FakePainter()
        thumbs.paint_sources(painter, ideas, [0, 1, 2])
        self.assertEqual(painter.calls[0]['look'], thumbs.THUMB_LOOK)
        self.assertEqual(painter.calls[0]['prompts'][:2], [ideas[0]['scene']] * 2)

    def test_fear_jobs_use_the_recipes_layouts(self):
        host = synthetic_host()
        pictures = [Source(dark_lit(seed), 'paint', ai=True) for seed in (1, 2, 3)]
        ideas = [fear_idea('STILL OPEN', 'host_evidence'), fear_idea('3 KEEPERS', 'clue', '3'), fear_idea('', 'silhouette')]
        jobs = thumbs._fear_jobs(ideas, [[pictures[0]], [pictures[1]], [pictures[2]]], [host], True, 'dread')
        layouts = [(idea['style'], layout) for _, idea, layout, _ in jobs]
        self.assertEqual(layouts[:3], [('host_evidence', 'split'), ('clue', 'card'), ('silhouette', 'picture')])
        # With evidence to show, the host is first beside it: the next layout in turn, the evidence by itself,
        # and only last the host alone, full frame (r6 review: beside a grey picture he read smaller and flatter).
        self.assertIn(('host_evidence', 'mirror'), layouts)
        self.assertIn(('host_evidence', 'picture'), layouts)
        self.assertEqual(layouts[-1], ('host_evidence', 'host'))
        self.assertEqual(layouts.count(('host_evidence', 'host')), 1)
        for layout in thumbs.HOST_LAYOUTS:
            chosen = thumbs._fear_jobs(ideas, [[pictures[0]], [pictures[1]], [pictures[2]]], [host], True, 'dread', layout)
            self.assertEqual((chosen[0][2], chosen[0][3]), (layout, host))
        # With none, he carries the words alone.
        alone = thumbs._fear_jobs(ideas[:1], [[]], [host], True, 'dread')
        self.assertEqual([(layout, source.kind) for source, _, layout, _ in alone], [('host', 'host')])
        footage = thumbs._fear_jobs(ideas, [[pictures[0]], [pictures[1]], [pictures[2]]], [], False, 'dread')
        self.assertTrue(all(host_ is None for *_, host_ in footage))
        self.assertEqual(footage[1][2], 'card')

    def test_footage_look_uses_no_stock_face(self):
        frames = [Source(dark_lit(1), 'frame', clip_id='a'), Source(dark_lit(2), 'frame', clip_id='b')]
        frames[0].seen['faces'] = [(100.0, 100.0, 200.0, 200.0, 0.9)]
        frames[1].seen['faces'] = []
        plan = fear_plan({'style': 'host_evidence', 'text': 'STILL OPEN', 'scene': 'a lighthouse door'})
        with patch.object(thumbs, 'frames_from_clips', return_value=frames), patch.object(thumbs, '_finder', return_value=True):
            made = thumbs.long_candidates(plan=plan, chapters=told(), starts=[0, 90, 180], studio=False, work=Path('.'),
                                          shown=[], cover=None)
        self.assertTrue(made)
        self.assertTrue(all(c.source.clip_id == 'b' for c in made if c.source.kind == 'frame'))
        self.assertTrue(all(c.idea['style'] == 'place' for c in made))

    def test_a_fear_video_gets_three_fear_thumbnails(self):
        plan = fear_plan(
            {'style': 'host_evidence', 'text': 'STILL OPEN', 'highlight': 'OPEN', 'scene': 'a lighthouse door left ajar'},
            {'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'chapter': 1, 'scene': 'three oilskin coats on hooks'},
            {'style': 'place', 'text': '', 'scene': 'the island landing stage at dusk, footprints going one way'})
        matcher = FakeMatcher()
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'host_sources', return_value=[synthetic_host()]):
            rows = thumbs.make_long_thumbnails(plan=plan, chapters=told(), starts=[0, 90, 180], studio=True, work=Path(folder),
                                               folder=Path(folder), shown=[], cover=None, painter=FakePainter(),
                                               matcher=matcher)
            self.assertEqual(len(rows), 3, rows)
            for row in rows:
                with Image.open(Path(folder) / row['file']) as saved:
                    self.assertGreaterEqual(saved.size, (1920, 1080))
        self.assertEqual({row['style'] for row in rows}, {'host_evidence', 'clue', 'place'})
        self.assertTrue(any(thumbs.FEAR_GOOD in texts for texts in matcher.texts))  # The fear scoring words.
        self.assertFalse(any('a sharp, bright photo of one clear subject' in texts for texts in matcher.texts))



def candle_room(seed: int = 3, size: tuple = thumbs.SIZE, glow: bool = True) -> Image.Image:
    """A dark room lit by one small flame on the right: a tiny white core and a warm glow around it, about 2% of
    the picture above luma 120 (less than LIT_SHARE), the rest textured shadow."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = np.clip(rng.normal(34, 6, (height, width, 3)), 0, 255).astype(np.float32)
    x, y = int(0.72 * width), int(0.55 * height)
    if glow:
        rows, columns = np.mgrid[0:height, 0:width]
        distance = np.hypot(columns - x, rows - y) / (0.11 * width)
        pixels += (np.exp(-distance ** 2) * 150)[..., None] * np.float32((1.0, 0.75, 0.45))
    cv2.ellipse(pixels, (x, y), (int(0.016 * width), int(0.04 * height)), 0, 0, 360, (255, 250, 235), -1)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


class Scored:
    """A stand-in for a checked and scored Composite, for fear_pick."""

    def __init__(self, text, score, kind='paint', layout='picture', clip='a', style='object'):
        self.idea = {'style': style, 'text': text}
        self.notes = {'genre': 'fear', 'text': text}
        self.score, self.layout = score, layout
        self.source = Source(Image.new('RGB', (8, 8)), kind, clip_id=clip)
        self.checks = {'passed': True}


class FearReviewTests(unittest.TestCase):
    """What the review of batch r5 asked for: an honest figure, no famous names, a lit gate for a small flame,
    no plain card or second host among the picks, the host beside evidence in varied layouts, a silhouette as
    painted, and a picture that keeps the story's sizes."""

    def setUp(self):
        thumbs.font(64)
        patcher = patch.object(thumbs, 'YUNET', MISSING)
        patcher.start()
        self.addCleanup(patcher.stop)

    # ----- honest figures ------------------------------------------------------------------------------

    def test_years_are_rounded_down_to_what_the_dates_prove(self):
        story = 'On the first of December 1948 a man was found. In July 2022 DNA named him.'
        self.assertEqual(thumbs.honest_years('74 YEARS', story), '73 YEARS')
        self.assertEqual(thumbs.honest_years('74 YEARS LATER', 'December 1948. In 2022 he was named.'), '73 YEARS LATER')
        # Proven by the months and days, or unknowable without months: the words stay.
        self.assertEqual(thumbs.honest_years('74 YEARS', 'On 1 December 1948 he was found; on 3 December 2022 named.'),
                         '74 YEARS')
        self.assertEqual(thumbs.honest_years('4 YEARS', 'It began in 1817 and lasted until 1821.'), '4 YEARS')
        self.assertEqual(thumbs.honest_years('ROOM 9', story), 'ROOM 9')
        self.assertEqual(thumbs._dates('the 3rd of May, 1901 and June 7, 1902 and 1903'),
                         [(1901, 5, 3), (1902, 6, 7), (1903, None, None)])

    def test_a_planned_year_count_is_shown_as_the_record_has_it(self):
        lines = told('On the first of December 1948 a man was found on the beach.',
                     'In July 2022 DNA named him. Seventy-three years after he was found, he was identified.', 'Nobody knows.')
        plan = fear_plan({'style': 'clue', 'text': '74 YEARS', 'highlight': '74', 'chapter': 2, 'scene': 'a suitcase'},
                         era='December 1948')
        ideas = thumbs.fear_ideas_for(plan, lines, [0, 100, 200])
        self.assertEqual([(idea['text'], idea['highlight']) for idea in ideas], [('73 YEARS', '73')])

    def test_a_maximum_is_said_as_one(self):
        plan = fear_plan({'style': 'clue', 'text': '9 DAYS ADRIFT', 'highlight': '9', 'chapter': 1, 'bound': 'max',
                          'scene': 'a logbook'})
        lines = told('The last log entry was nine days before she was found.', 'Nobody knows.', 'Nobody knows.')
        self.assertEqual([idea['text'] for idea in thumbs.fear_ideas_for(plan, lines, [])], ['UP TO 9 DAYS ADRIFT'])
        # Without the plan's mark, the story's own words decide; the unit must be the same.
        story = 'She may have drifted for up to nine days. It took more than 70 years. He waited over 3 hours.'
        self.assertEqual(thumbs.bound_of({}, '9 DAYS ADRIFT', story), 'max')
        self.assertEqual(thumbs.bound_of({}, '70 YEARS', story), 'min')
        self.assertEqual(thumbs.bound_of({}, '3 KEEPERS', story), '')
        self.assertEqual(thumbs.bound_of({'bound': 'minimum'}, '3 KEEPERS', ''), 'min')
        self.assertEqual(thumbs.bounded('70 YEARS', 'min'), 'OVER 70 YEARS')
        self.assertEqual(thumbs.bounded('UP TO 9 DAYS', 'max'), 'UP TO 9 DAYS')  # Said already.
        self.assertEqual(thumbs.bounded('9 DAYS LOST AT SEA', 'max'), 'UP TO 9 DAYS LOST')  # Trimmed to fit.
        self.assertLessEqual(len(thumbs.bounded('9 DAYS ADRIFT', 'max')), thumbs.FEAR_CHARS)

    # ----- famous names --------------------------------------------------------------------------------

    def test_words_that_name_a_famous_show_are_replaced_by_the_next_idea(self):
        self.assertTrue(thumbs.famous('The Voice'))
        self.assertTrue(thumbs.famous('THE LOST'))
        self.assertFalse(thumbs.famous('THE VOICE KNEW'))
        self.assertFalse(thumbs.famous('LOST AT SEA'))
        plan = fear_plan({'style': 'host_evidence', 'text': 'THE VOICE', 'scene': 'a farmhouse'},
                         {'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'scene': 'three coats'},
                         {'style': 'object', 'text': 'FRIENDS', 'scene': 'a lamp'},
                         {'style': 'place', 'text': '', 'scene': 'a landing stage'},
                         {'style': 'host_evidence', 'text': 'THE LAMP', 'scene': 'a lamp room'},
                         thumbnail_text='The voice')
        ideas = thumbs.fear_ideas_for(plan, told(), [])
        self.assertEqual([idea['text'] for idea in ideas], ['3 KEEPERS', 'THE LAMP', ''])  # Words before none.
        # Nothing left but a famous name: the host carries no words rather than the show's.
        only = thumbs.fear_ideas_for(fear_plan({'style': 'object', 'text': 'LOST', 'scene': 'x'}, thumbnail_text='Lost'),
                                     told(), [])
        self.assertEqual(only[0]['text'], '')

    # ----- the lit gate --------------------------------------------------------------------------------

    def test_a_small_flame_lights_its_subject(self):
        luma = np.asarray(candle_room().convert('L'))
        self.assertLess(float((luma > thumbs.LIT_LEVEL).mean()), thumbs.LIT_SHARE)
        self.assertEqual(thumbs.light_reasons(luma, 'fear'), [])
        # Its core is what is placed: under the words it does not count.
        self.assertEqual(thumbs.light_reasons(luma, 'fear', text_box=(0.6 * WIDTH, 0.4 * HEIGHT, 0.85 * WIDTH, 0.7 * HEIGHT)),
                         ['lit'])
        # A pin-point with nothing lit around it, and a murky picture, are still not a lit subject.
        self.assertEqual(thumbs.light_reasons(np.asarray(candle_room(glow=False).convert('L')), 'fear'), ['lit'])
        self.assertIn('lit', thumbs.light_reasons(np.asarray(muddy().convert('L')), 'fear'))
        made = thumbs.settle(Source(candle_room(), 'paint', ai=True), fear_idea('4 YEARS', 'clue', '4'), 'card', genre='fear')
        self.assertNotIn('lit', made.checks['reasons'])

    # ----- picking ----------------------------------------------------------------------------------------

    def test_a_plain_or_negative_thumbnail_never_wins_over_a_real_one(self):
        cands = [Scored('ONE BOAT GONE', 0.97, clip='paint3'),
                 Scored('STILL OPEN', 0.75, layout='split', clip='paint1', style='host_evidence'),
                 Scored('STILL OPEN', 0.41, layout='split', clip='paint4', style='host_evidence'),
                 Scored('STILL OPEN', 0.06, kind='host', layout='host', clip='master.png', style='host_evidence'),
                 Scored('STILL OPEN', 0.30, clip='paint4', style='host_evidence'),
                 Scored('9 DAYS ADRIFT', -0.10, kind='gradient', layout='card', clip='', style='clue')]
        chosen = thumbs.fear_pick(cands, 3, face_first=True)
        self.assertEqual([(c.notes['text'], c.source.clip_id) for c in chosen],
                         [('ONE BOAT GONE', 'paint3'), ('STILL OPEN', 'paint1'), ('STILL OPEN', 'paint4')])
        self.assertEqual(chosen[2].layout, 'picture')  # Its evidence alone: the host is on one already.
        self.assertEqual(sum(thumbs.with_host(c) for c in chosen), 1)  # The host once at most.
        self.assertFalse(any(thumbs.weak(c) for c in chosen))
        # A plain background never takes a later place: fewer are returned. With nothing strong at all, the best
        # weak one alone.
        self.assertEqual(len(thumbs.fear_pick(cands[:1] + cands[5:], 3)), 1)
        self.assertEqual(thumbs.fear_pick(cands[5:], 3), cands[5:])
        # A real picture with a negative score waits for every strong one, then may take a place left empty.
        negative = Scored('ROOM 9', -0.2, clip='paint9')
        self.assertEqual(thumbs.fear_pick(cands[:2] + [cands[4], negative], 3), [cands[0], cands[1], cands[4]])
        self.assertEqual(thumbs.fear_pick(cands[:1] + [negative] + cands[5:], 3), [cands[0], negative])
        # pick and choose hand a fear video to fear_pick.
        self.assertEqual(thumbs.pick(cands, 3, face_first=True), chosen)

    # ----- the host beside the evidence -----------------------------------------------------------------

    def test_the_host_layouts_put_him_and_the_words_in_different_places(self):
        host, evidence = synthetic_host(), Source(dark_lit(box=(0.30, 0.55, 0.25, 0.35)), 'paint', ai=True)
        idea = fear_idea('STILL OPEN', 'host_evidence', 'OPEN')
        made = {layout: thumbs.compose(evidence, idea, layout, host=host, genre='fear') for layout in thumbs.HOST_LAYOUTS}
        centre = {layout: (c.face_box[0] + c.face_box[2]) / 2 / WIDTH for layout, c in made.items()}
        words = {layout: c.text_box for layout, c in made.items()}
        self.assertGreater(centre['split'], 0.6)
        self.assertGreater(centre['blend'], 0.6)
        self.assertLess(centre['mirror'], 0.35)
        self.assertGreater(words['mirror'][0], 0.45 * WIDTH)  # Over the evidence on the right.
        self.assertGreater(words['mirror'][1], 0.12 * HEIGHT)  # Clear of the hover icons.
        self.assertGreater(words['blend'][1], 0.45 * HEIGHT)  # At the bottom.
        self.assertLessEqual(words['blend'][3], 0.88 * HEIGHT)  # Above the progress bar.
        self.assertLess(words['split'][3], 0.6 * HEIGHT)  # At the top.
        for layout, c in made.items():
            with self.subTest(layout):
                self.assertNotIn('face', thumbs.check(c)['reasons'])
                self.assertTrue(thumbs.with_host(c))
        # He is framed only as wide as his side: the photograph is enlarged less than for the explainer's split.
        explainer = thumbs.compose(evidence, idea, 'split', host=host)
        self.assertLess(made['split'].face_box[3] - made['split'].face_box[1],
                        explainer.face_box[3] - explainer.face_box[1])

    def test_each_video_draws_its_host_and_accent_its_own_way(self):
        titles = [f'Case number {n}' for n in range(30)]
        layouts = {thumbs.host_layout_for({'title': title}) for title in titles}
        self.assertEqual(layouts, set(thumbs.HOST_LAYOUTS))
        self.assertEqual(thumbs.host_layout_for({'keyword': 'Mary Celeste'}), thumbs.host_layout_for({'keyword': 'Mary Celeste'}))
        accents = {thumbs.accent_of({'title': title}, {'style': 'clue', 'text': 'ROOM 9'}) for title in titles}
        self.assertEqual(accents, set(thumbs.FEAR_ACCENTS))
        made = thumbs.compose(Source(dark_lit(), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM', accent=thumbs.EMBER),
                              'picture', genre='fear')
        self.assertEqual(made.notes['accent'], thumbs.EMBER)
        self.assertIn(thumbs.EMBER, made.notes['fills'])

    def test_the_host_is_graded_towards_his_evidence(self):
        studio = np.full((200, 300, 3), 30, np.uint8)
        studio[40:60] = (230, 30, 30)  # A red light strip.
        sea = Image.fromarray(np.full((90, 160, 3), (30, 50, 90), np.uint8))
        toned = np.asarray(thumbs.match_tone(Image.fromarray(studio), sea)).astype(int)
        strip = toned[50, 150]
        self.assertLess(strip[0] - strip[2], 230 - 30 - 100)  # Far less red than it was.
        self.assertGreater(toned[100, 150, 2], toned[100, 150, 0])  # The shadows take the sea's blue.

    def test_fear_pictures_are_sharpened_gently(self):
        edge = np.zeros((200, 400, 3), np.uint8)
        edge[:, 200:] = 160
        picture = Image.fromarray(edge)
        fear = np.asarray(thumbs.grade(picture, alpha=0, lift_to=0, sharpen=thumbs.FEAR_SHARPEN, grain=0.0001))[:, :, 1]
        explainer = np.asarray(thumbs.grade(picture, alpha=0, lift_to=0))[:, :, 1]
        self.assertLess(int(fear[100, 195:215].max()), int(explainer[100, 195:215].max()))  # Less of a halo.

    # ----- the silhouette and sizes ----------------------------------------------------------------------

    def test_a_silhouette_is_painted_as_one_and_drawn_as_painted(self):
        self.assertFalse(thumbs.FEAR_DUOTONE)
        plan = fear_plan({'style': 'silhouette', 'text': '', 'scene': 'a farmhouse on a hill under a full moon'})
        painter = FakePainter()
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'host_sources', return_value=[]):
            made = thumbs.fear_candidates(plan=plan, chapters=told(), starts=[0, 90, 180], studio=True, work=Path(folder),
                                          shown=[], cover=None, painter=painter, matcher=FakeMatcher())
        self.assertTrue(all(thumbs.FEAR_SILHOUETTE_CUE in prompt for call in painter.calls for prompt in call['prompts']))
        self.assertTrue(made)
        self.assertFalse(any(c.source.seen.get('duotone') for c in made))
        # A murky picture drawn as a silhouette is held to the lit gate; a duotone is not.
        murky = thumbs.compose(Source(muddy(), 'paint', ai=True), fear_idea('', 'silhouette'), 'picture', genre='fear')
        self.assertIn('lit', thumbs.check(murky)['reasons'])
        toned = thumbs.duotone_source(Source(night_house(), 'paint', ai=True), 1)
        self.assertNotIn('lit', thumbs.check(thumbs.compose(toned, fear_idea('', 'silhouette'), 'picture', genre='fear'))['reasons'])

    def test_a_size_in_the_scene_is_kept_and_checked(self):
        plan = fear_plan({'style': 'object', 'text': 'TAMAM SHUD', 'chapter': 1,
                          'scene': 'December 1948, Adelaide, a tiny torn scrap of paper lying on a dark wooden table'},
                         region='Adelaide, South Australia', era='December 1948')
        idea = thumbs.fear_ideas_for(plan, told('A tiny scrap of paper read Tamam Shud.'), [])[0]
        self.assertEqual(idea['thing'], thumbs.FEAR_ASK + 'tiny torn scrap of paper')
        self.assertEqual(thumbs.opposite_size(idea['thing']), thumbs.FEAR_ASK + 'large torn scrap of paper')
        self.assertEqual(thumbs.opposites_of(idea['thing']), [thumbs.FEAR_ASK + 'large torn scrap of paper',
                                                             thumbs.FEAR_ASK + 'large piece of paper'])
        self.assertEqual(thumbs.opposites_of(thumbs.FEAR_ASK + 'oak door'), [])

        class SizeMatcher:  # Sees a large sheet: the thing fits, the opposite size fits better.
            def logits(self, pictures, texts):
                return np.array([[1.0 if 'tiny' in text else 3.0 if 'large' in text else 0.0 for text in texts]
                                 for _ in pictures])

        painter = FakePainter()
        kept = thumbs.paint_sources(painter, [idea], [0], matcher=SizeMatcher(), genre='fear')
        # Every picture showed the wrong size: only the smallest is kept, as a last resort, marked to score lower.
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].seen.get('size_miss'))
        self.assertTrue(all(thumbs.SMALL_CUE in prompt for call in painter.calls for prompt in call['prompts']))
        # Fitting its size, it must also look small: a lit area of a seventh of the frame (a sheet) is too large.
        self.assertGreater(thumbs.lit_area(dark_lit(size=(1344, 768))), thumbs.SMALL_AREA)
        too_large = thumbs.paint_sources(FakePainter(), [idea], [0], matcher=FakeMatcher(), genre='fear')
        self.assertEqual([source.seen.get('size_miss') for source in too_large], [True])

        class SmallPainter(FakePainter):
            def paint(self, prompts, **options):
                super().paint(prompts, **options)
                return [dark_lit(seed=n + 1, size=(1344, 768), box=(0.62, 0.45, 0.10, 0.14)) for n, _ in enumerate(prompts)]

        self.assertLess(thumbs.lit_area(dark_lit(size=(1344, 768), box=(0.62, 0.45, 0.10, 0.14))), thumbs.SMALL_AREA)
        self.assertTrue(thumbs.paint_sources(SmallPainter(), [idea], [0], matcher=FakeMatcher(), genre='fear'))
        # A thing with no size is not measured.
        unsized = {**idea, 'thing': thumbs.FEAR_ASK + 'torn scrap of paper'}
        self.assertTrue(thumbs.paint_sources(FakePainter(), [unsized], [0], matcher=FakeMatcher(), genre='fear'))
        # The explainer's thing still leaves sizes out.
        self.assertEqual(thumbs.scene_thing('a tiny brass key on a table'), 'a photo of a brass key')


    def test_a_rare_word_is_a_close_call_when_the_picture_shows_no_other_thing_of_the_story(self):
        self.assertEqual(thumbs.head_of("a dark photo of a ship's logbook"), 'a dark photo of a logbook')
        plan = fear_plan({'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'scene': "a ship's logbook on a table"},
                         {'style': 'object', 'text': 'THE ROPE', 'scene': 'a frayed rope over a rail'})
        ideas = thumbs.fear_ideas_for(plan, told(), [])

        class RareWord:  # Unsure of "a ship's logbook", sure it is no rope; rival is how well the rope fits.
            def __init__(self, rival):
                self.rival = rival

            def logits(self, pictures, texts):
                values = {"a dark photo of a ship's logbook": -4.6, 'a dark photo of a logbook': -3.0,
                          'a dark photo of a frayed rope': self.rival}
                return np.array([[values.get(text, 0.0) for text in texts] for _ in pictures])

        sources = [Source(dark_lit(), 'paint', ai=True, owner=0, clip_id='paint1')]
        self.assertEqual(thumbs._shows_scene(sources, ideas, RareWord(-9.0)), [True])
        sources = [Source(dark_lit(), 'paint', ai=True, owner=0, clip_id='paint1')]
        self.assertEqual(thumbs._shows_scene(sources, ideas, RareWord(-4.0)), [False])  # Could as well be the rope.
        self.assertFalse(thumbs._close_call(-6.0, [-12.0]))  # Too far under the gate.
        self.assertFalse(thumbs._close_call(-3.0, []))  # Nothing to tell it from.



class FearR6ReviewTests(unittest.TestCase):
    """What the review of batch r6 asked for: no false famous-name hits, words before none, a figure with a
    noun, things where the scene puts them, three kinds of shot, readable host thumbnails, a saturated accent,
    a lit host, a scrap that can bear words and no lamp put in every picture."""

    def setUp(self):
        thumbs.font(64)
        patcher = patch.object(thumbs, 'YUNET', MISSING)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_phrase_the_story_says_or_the_video_is_about_is_no_famous_name(self):
        story = 'Locals say the voice knew things nobody had told it.'
        self.assertFalse(thumbs.famous('THE VOICE', story))
        self.assertTrue(thumbs.famous('THE VOICE', 'Locals say a voice spoke.'))  # Not the phrase itself.
        self.assertTrue(thumbs.famous('LOST', 'The crew were lost at sea.'))  # One word stays famous.
        self.assertFalse(thumbs.famous('TITANIC', about='Titanic | The ship that sank'))
        self.assertFalse(thumbs.famous('ZODIAC', about='Zodiac Killer | The letters'))
        self.assertTrue(thumbs.famous('ZODIAC', about='Somerton Man | A beach'))
        plan = fear_plan({'style': 'host_evidence', 'text': 'THE VOICE', 'scene': 'a farmhouse'},
                         {'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'scene': 'three coats'})
        ideas = thumbs.fear_ideas_for(plan, told(SCRIPT, story, 'Nobody knows.'), [])
        self.assertEqual([idea['text'] for idea in ideas], ['THE VOICE', '3 KEEPERS'])

    def test_an_idea_with_words_comes_before_one_without(self):
        plan = fear_plan({'style': 'silhouette', 'text': '', 'scene': 'a house under the moon'},
                         {'style': 'clue', 'text': '3 KEEPERS', 'highlight': '3', 'scene': 'three coats'},
                         {'style': 'object', 'text': 'THE LAMP', 'scene': 'a lamp'},
                         {'style': 'host_evidence', 'text': 'NEVER FOUND', 'highlight': 'FOUND', 'scene': 'a jetty'})
        self.assertEqual([idea['text'] for idea in thumbs.fear_ideas_for(plan, told(), [])],
                         ['3 KEEPERS', 'THE LAMP', 'NEVER FOUND'])
        self.assertEqual([idea['text'] for idea in thumbs.fear_ideas_for(fear_plan(*plan['thumbnail_ideas'][:3]), told(), [])],
                         ['3 KEEPERS', 'THE LAMP', ''])

    def test_a_bare_figure_loses_to_a_figure_with_a_noun(self):
        for text in ('4 YEARS', '73 YEARS', 'UP TO 9 DAYS', 'OVER 70 YEARS'):
            self.assertTrue(thumbs.bare_figure(text), text)
        for text in ('9 DAYS ADRIFT', '3 KEEPERS', '3:17 AM', 'DEC 1900', 'ROOM 9', 'NEVER FOUND', ''):
            self.assertFalse(thumbs.bare_figure(text), text)
        made = [thumbs.settle(Source(dark_lit(seed), 'paint', ai=True, clip_id=text), fear_idea(text, 'clue', text.split()[0]),
                              'picture', genre='fear') for seed, text in ((1, '4 YEARS'), (2, '4 KEEPERS'))]
        thumbs.score(made)
        with_penalty = [c.score for c in made]
        with patch.object(thumbs, 'BARE_FIGURE', 0.0):
            thumbs.score(made)
        self.assertAlmostEqual(made[0].score - with_penalty[0], thumbs.BARE_FIGURE, places=3)
        self.assertAlmostEqual(made[1].score, with_penalty[1], places=4)

    def test_a_thing_must_stand_where_the_scene_puts_it(self):
        idea = {'thing': thumbs.FEAR_ASK + 'candle burning',
                'scene': '1817, Tennessee, a single candle burning on a bedside table in a dark log cabin bedroom, '
                         'a quilt on an empty bed, deep shadow'}
        own, others = thumbs.placement(idea)
        self.assertEqual(own, thumbs.FEAR_ASK + 'candle on a bedside table')
        self.assertEqual(others, [thumbs.FEAR_ASK + 'candle on a bed'])
        # A scene that puts nothing else on anything, or its thing on nothing, is not measured.
        self.assertEqual(thumbs.placement({**idea, 'scene': 'a candle on a bedside table, one oil lamp'}), ('', []))
        self.assertEqual(thumbs.placement({**idea, 'scene': 'a candle burning, a quilt on a bed'}), ('', []))

        class Placed:  # Sees the candle on its table, or (rival) on the bed.
            def __init__(self, rival):
                self.rival = rival

            def logits(self, pictures, texts):
                return np.array([[self.rival if text == others[0] else 1.0 if text == own else 0.0 for text in texts]
                                 for _ in pictures])

        ideas = [{**idea, 'style': 'clue', 'chapter': 1}]
        for rival, shown in ((1.0 + thumbs.PLACE_MARGIN + 0.5, False), (1.0 + thumbs.PLACE_MARGIN - 0.5, True)):
            with self.subTest(rival=rival):
                sources = [Source(dark_lit(), 'paint', ai=True, owner=0, clip_id='paint1')]
                self.assertEqual(thumbs._shows_scene(sources, ideas, Placed(rival)), [shown])

    def test_each_thumbnail_is_another_kind_of_shot(self):
        def shot(text, score, kind, clip):
            c = Scored(text, score, clip=clip)
            c.notes['shot'] = kind
            return c

        lamp, lamp_too, wide = shot('9 DAYS', 0.9, 'lamp', 'p1'), shot('IT KNEW', 0.8, 'lamp', 'p2'), shot('THE HOUSE', 0.4, 'wide', 'p3')
        self.assertEqual(thumbs.fear_pick([lamp, lamp_too, wide], 3), [lamp, wide, lamp_too])
        self.assertEqual(thumbs.fear_pick([lamp, lamp_too], 3), [lamp, lamp_too])  # With nothing else, the same kind.
        # The same words again only on another kind of shot: a second candle still life is the same thumbnail.
        again, again_wide = shot('9 DAYS', 0.7, 'lamp', 'p4'), shot('9 DAYS', 0.6, 'wide', 'p5')
        self.assertEqual(thumbs.fear_pick([lamp, again], 3), [lamp])
        self.assertEqual(thumbs.fear_pick([lamp, again, again_wide], 3), [lamp, again_wide])

        class Kinds:  # The first picture is a lamp still life, the second a wide place.
            def logits(self, pictures, texts):
                return np.array([[1.0 if (row == 0) == (text == thumbs.SHOT_KINDS['lamp']) else 0.0 for text in texts]
                                 for row, _ in enumerate(pictures)])

        made = [thumbs.compose(Source(dark_lit(seed), 'paint', ai=True, clip_id=f'p{seed}'), fear_idea('ROOM 9', 'object', 'ROOM'),
                               'picture', genre='fear') for seed in (1, 2)]
        made.append(thumbs.compose(Source(dark_lit(3), 'paint', ai=True), fear_idea('ROOM 9', 'host_evidence', 'ROOM'), 'split',
                                   host=synthetic_host(), genre='fear'))
        thumbs.shot_kinds(made, Kinds())
        self.assertEqual([c.notes['shot'] for c in made], ['lamp', 'wide', 'host'])
        thumbs.shot_kinds(made[:1], None)  # Without a checker nothing is measured.

    def test_flat_words_are_picked_after_readable_ones(self):
        flat, clear = Scored('NAMED AT LAST', 0.5, clip='p1'), Scored('TAMAM SHUD', 0.3, clip='p2')
        flat.checks['contrast'], clear.checks['contrast'] = 10.5, 19.5
        self.assertTrue(thumbs.weak(flat))
        self.assertFalse(thumbs.weak(clear))
        self.assertEqual(thumbs.fear_pick([flat, clear], 2), [clear, flat])
        wordless = Scored('', 0.5, clip='p3')
        wordless.notes['wordless'], wordless.checks['contrast'] = True, 7.0
        self.assertFalse(thumbs.weak(wordless))

    def test_the_other_accent_comes_before_a_white_word(self):
        rng = np.random.default_rng(4)
        pixels = np.clip(rng.normal((110, 16, 16), 4, (HEIGHT, WIDTH, 3)), 0, 255).astype(np.uint8)
        pixels[250:750, 1150:1700] = rng.integers(150, 250, (500, 550, 3))
        made = thumbs.compose(Source(Image.fromarray(pixels), 'paint', ai=True), fear_idea('ROOM 9', 'object', 'ROOM'),
                              'picture', genre='fear', alpha=0)
        self.assertEqual(made.notes['accent'], thumbs.EMBER)  # Red on dark red does not read; ember does.
        self.assertFalse(made.notes.get('underline'))
        self.assertIn(thumbs.EMBER, made.notes['fills'])

    def test_the_host_is_never_darkened_towards_his_evidence(self):
        rng = np.random.default_rng(2)
        person = Image.fromarray(np.clip(rng.normal(110, 40, (200, 300, 3)), 0, 255).astype(np.uint8))
        night = Image.fromarray(np.clip(rng.normal(25, 8, (90, 160, 3)), 0, 255).astype(np.uint8))
        lightness = lambda image: float(np.asarray(image.convert('L'), np.float32).mean())  # noqa: E731
        self.assertGreaterEqual(lightness(thumbs.match_tone(person, night)), lightness(person) - 2)
        bright = Image.fromarray(np.full((90, 160, 3), 200, np.uint8))
        self.assertGreater(lightness(thumbs.match_tone(person, bright)), lightness(person) + 10)

    def test_a_thing_that_bears_words_is_painted_without_the_writing_negative(self):
        class Recording(FakePainter):
            def paint(self, prompts, *, seeds=None, size=None, look=None, negative=None, stop=None):
                self.negatives = getattr(self, 'negatives', []) + [(list(prompts), negative)]
                return super().paint(prompts, seeds=seeds, size=size, look=look, negative=negative, stop=stop)

        ideas = [fear_idea('TAMAM SHUD', scene='a scrap of paper with two printed words on a table'),
                 fear_idea('ROOM 9', scene='a lighthouse lamp room at night')]
        painter = Recording()
        made = thumbs.paint_sources(painter, ideas, [0, 1], genre='fear')
        self.assertEqual(len(made), 4)
        written = [negative for prompts, negative in painter.negatives if 'printed' in prompts[0]]
        plain = [negative for prompts, negative in painter.negatives if 'printed' not in prompts[0]]
        self.assertTrue(written and plain)
        self.assertNotIn('writing', written[0])
        self.assertIn('writing', plain[0])
        self.assertEqual(sorted(source.owner for source in made), [0, 0, 1, 1])

    def test_a_thing_at_the_wrong_size_scores_lower_but_beats_nothing(self):
        made = [thumbs.settle(Source(dark_lit(seed), 'paint', ai=True, clip_id=f'p{seed}'), fear_idea('TAMAM SHUD'), 'picture',
                              genre='fear') for seed in (1, 1)]
        made[1].source.seen['size_miss'] = True
        thumbs.score(made)
        self.assertAlmostEqual(made[0].score - made[1].score, thumbs.MISFIT, places=3)

    def test_a_light_named_only_for_its_light_is_painted_once(self):
        ideas = [{'text': 'A', 'thing': thumbs.FEAR_ASK + 'deck', 'scene': 'the empty deck of a ship, one lantern hanging from the mast'},
                 {'text': 'B', 'thing': thumbs.FEAR_ASK + "ship's logbook", 'scene': "a ship's logbook on a table, one oil lamp, deep shadow"},
                 {'text': 'C', 'thing': thumbs.FEAR_ASK + 'candle', 'scene': 'a single candle on a bedside table, deep shadow'},
                 {'text': 'D', 'thing': thumbs.FEAR_ASK + 'house', 'scene': 'a house with one candle in a window, a fence'}]
        scenes = [idea['scene'] for idea in thumbs.one_light(ideas)]
        self.assertEqual(scenes, ['the empty deck of a ship, one lantern hanging from the mast',
                                  f"a ship's logbook on a table, deep shadow, {thumbs.MOONLIGHT}",  # Only light: moonlight.
                                  'a single candle on a bedside table, deep shadow',  # The candle is its thing.
                                  'a house with one candle in a window, a fence'])  # Part of its thing.
        self.assertEqual(thumbs.one_light(ideas[1:2])[0]['scene'], ideas[1]['scene'])  # The first keeps its light.

    def test_the_fear_look_puts_no_lamp_in_every_picture(self):
        self.assertNotIn('practical', thumbs.FEAR_THUMB_LOOK)
        self.assertIn('night', thumbs.FEAR_THUMB_LOOK)
        self.assertIn('empty dark space on the left', thumbs.FEAR_THUMB_LOOK)


if __name__ == '__main__':
    unittest.main()
