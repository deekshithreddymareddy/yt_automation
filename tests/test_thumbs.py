"""The automatic thumbnails: ideas checked against the script, the words, the checks, the choice and the files."""
from __future__ import annotations

import datetime
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

import autopilot
from autopilot import AutopilotService, thumbnail_kit
import download_models
from fit import FLOOR
from local_runtime import executable
import longedit
import longform
from longform import clean_plan, clean_thumbnail_ideas, thumb_words
import thumbs
from thumbs import Composite, Source, ThumbError

from test_autopilot import PACK, FakeVoice, ScriptEngine, fake_editor, short_item
from test_host import use_host
from test_longform import REAL_PACK, FakePexels, LongEngine, plan_item, tiny_targets

WIDTH, HEIGHT = thumbs.SIZE
MISSING = Path('no-such-folder') / 'missing.file'
KEYS = {'style', 'text', 'highlight', 'chapter', 'payoff', 'scene'}


def plate(seed: int = 1, size: tuple = thumbs.SIZE, shade: int = 115) -> Image.Image:
    """A made-up photograph: soft colour everywhere and one crisp thing to look at on the right."""
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = cv2.resize(rng.integers(shade - 45, shade + 45, (9, 16, 3)).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
    thing = rng.integers(20, 235, (12, 12, 3)).astype(np.uint8)
    thing = cv2.resize(thing, (round(0.26 * width), round(0.5 * height)), interpolation=cv2.INTER_NEAREST)
    left, top = round(0.62 * width), round(0.22 * height)
    pixels[top:top + thing.shape[0], left:left + thing.shape[1]] = thing
    return Image.fromarray(pixels)


def noise(seed: int = 3, size: tuple = thumbs.SIZE) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3)).astype(np.uint8))


def frame(seed: int = 1, **more) -> Source:
    return Source(plate(seed), 'frame', **more)


def idea(text: str, style: str = 'object', highlight: str = '', chapter: int = 1, **more) -> dict:
    words = [word for word in text.split() if word != '->']
    return {'style': style, 'text': text, 'highlight': highlight or max(words, key=len), 'chapter': chapter,
            'payoff': 'What the video shows.', 'scene': 'a steel safe on a desk', **more}


def overlap(first: tuple, second: tuple) -> float:
    return max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))


def written(*lines_per_chapter) -> list[dict]:
    """Chapters as write_chapter leaves them: each one's spoken lines."""
    return [{'segments': [{'lines': list(lines)}]} for lines in lines_per_chapter]


def thumb_plan(*ideas, chapters: int = 3, **more) -> dict:
    plan = {'title': 'Why your emergency fund keeps disappearing', 'thumbnail_text': 'Stop the leak', 'mood': 'chill',
            'promise': 'You will know how to build a fund that lasts.',
            'chapters': [{'title': f'Chapter {n + 1}', 'beats': ['one point', 'another point']} for n in range(chapters)],
            'thumbnail_ideas': list(ideas)}
    plan.update(more)
    return plan


def test_clip(path: Path, size: str = '1080x1920', seconds: int = 8) -> Path:
    """A moving colour test picture, upright like a short's source clip unless another size is asked for."""
    subprocess.run([executable('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc2=size={size}:rate=5:duration={seconds}',
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path)], check=True, timeout=120)
    return path


test_clip.__test__ = False  # A helper, not a test.


class FixedMatcher:
    """Stands in for fit.Matcher: every picture fits every text the same, or as its first pixel's red says."""

    def __init__(self, value: float = -2.0, by_red: dict | None = None):
        self.value, self.by_red, self.calls = value, by_red or {}, 0

    def logits(self, pictures, texts):
        self.calls += 1
        table = np.full((len(pictures), len(texts)), self.value, np.float32)
        for row, picture in enumerate(pictures):
            table[row, 0] = self.by_red.get(picture.getpixel((0, 0))[0], self.value)
        return table


class PlatePainter:
    """Stands in for imagegen.Painter: paints made-up photographs at once and records what it was asked for."""

    def __init__(self):
        self.asked, self.options, self.closed = [], [], 0

    def paint(self, prompts, *, seeds=None, stop=None, **options):
        self.options.append({'seeds': seeds, **options})
        pictures = []
        for prompt in prompts:
            if stop is not None and stop.is_set():
                break
            self.asked.append(prompt)
            pictures.append(plate(40 + len(self.asked), (1344, 768)))
        return pictures

    def close(self):
        self.closed += 1


class ThumbCase(unittest.TestCase):
    """No model is loaded in these tests: the face finder is switched off, as on a machine without it."""

    def setUp(self):
        self.enterContext(patch.object(thumbs, 'YUNET', MISSING))


class PlanFieldTests(unittest.TestCase):
    def test_a_plan_without_ideas_gets_one_from_its_thumbnail_text(self):
        plan = clean_plan(plan_item(7), 'personal finance', 10)
        self.assertEqual(plan['thumbnail_text'], 'Stop the leak')
        self.assertEqual(plan['thumbnail_ideas'], [{'style': 'face', 'text': 'STOP THE LEAK', 'highlight': 'STOP', 'chapter': 0,
                                                    'payoff': '', 'scene': ''}])

    def test_a_garbage_field_never_raises_and_keeps_at_most_three_valid_ideas(self):
        good = {'style': 'number', 'text': 'Save $4,400 now', 'highlight': '$4,400', 'chapter': 3, 'payoff': 'The sum is worked out.',
                'scene': 'a brass key on a dark desk'}
        for garbage in ('three ideas', None, 7, {'text': 'x'}, [None, 5, 'words', [], {}, {'text': 5}, {'text': ''}]):
            ideas = clean_plan(plan_item(7, thumbnail_ideas=garbage), 'personal finance', 10)['thumbnail_ideas']
            self.assertEqual([entry['text'] for entry in ideas], ['STOP THE LEAK'], garbage)
        mixed = [good, dict(good), {'style': 'loud', 'text': 'the box they hide', 'highlight': 'safe', 'chapter': 99},
                 {'style': 'face', 'text': 'Why it fails', 'highlight': 'FAILS', 'chapter': '2', 'payoff': 9, 'scene': ['x']},
                 {'style': 'face', 'text': 'One more idea', 'chapter': -4}, {'style': 'face', 'text': 'And a sixth'}]
        ideas = clean_plan(plan_item(7, thumbnail_ideas=mixed), 'personal finance', 10)['thumbnail_ideas']
        self.assertEqual([entry['text'] for entry in ideas], ['SAVE $4,400 NOW', 'THE BOX THEY HIDE', 'WHY IT FAILS'])
        for entry in ideas:
            self.assertEqual(set(entry), KEYS)
            self.assertIn(entry['style'], longform.THUMB_STYLES)
            self.assertIn(entry['highlight'], entry['text'].split())
            self.assertTrue(0 <= entry['chapter'] <= 7)
            self.assertIsInstance(entry['payoff'], str)
            self.assertIsInstance(entry['scene'], str)
        self.assertEqual((ideas[0]['highlight'], ideas[0]['chapter']), ('$4,400', 3))
        # A style that is not one of the three is an object; a chapter past the end is the last one.
        self.assertEqual((ideas[1]['style'], ideas[1]['chapter']), ('object', 7))
        self.assertEqual(ideas[2]['chapter'], 0)  # '2' is not a number: any chapter.
        self.assertEqual(ideas[2]['highlight'], 'FAILS')

    def test_a_number_is_never_called_an_object_and_hype_is_left_out(self):
        ideas = clean_thumbnail_ideas({'thumbnail_ideas': [{'style': 'object', 'text': '90% quit here', 'highlight': 'QUIT'},
                                                           {'style': 'face', 'text': 'Banks exposed'}]}, 'Stop the leak', 5)
        self.assertEqual([(entry['style'], entry['text']) for entry in ideas], [('number', '90% QUIT HERE')])
        kept = clean_thumbnail_ideas({'thumbnail_ideas': [{'style': 'face', 'text': 'Banks exposed'}]}, '', 5, keep_hype=True)
        self.assertEqual(kept[0]['text'], 'BANKS EXPOSED')  # thumbs.ideas_for checks it against the script.
        self.assertEqual(clean_thumbnail_ideas(None, '', 0)[0]['text'], 'WATCH THIS')

    def test_the_words_are_short_capitals_and_keep_numbers_whole(self):
        self.assertEqual(thumb_words('  the $4,400 "fee" they... hide from you!  '), 'THE $4,400 FEE THEY')
        self.assertEqual(thumb_words('$0 => $10k'), '$0 -> $10K')
        self.assertEqual(thumb_words('-> stop.'), 'STOP')
        self.assertLessEqual(len(thumb_words('extraordinarily overcomplicated retirement arrangements')), 22)
        self.assertEqual(thumb_words(None), '')

    def test_the_schema_asks_for_closed_ideas_with_every_field(self):
        from claude_ai import strict_schema
        items = strict_schema(longform.PLAN_SCHEMA)['properties']['thumbnail_ideas']['items']
        self.assertIs(items['additionalProperties'], False)
        self.assertEqual(set(items['required']), KEYS)
        self.assertEqual(len(items['required']), 6)
        self.assertEqual(items['properties']['style']['enum'], list(longform.THUMB_STYLES))
        self.assertIn('thumbnail_ideas', strict_schema(longform.PLAN_SCHEMA)['required'])

    def test_the_prompt_asks_for_them_right_after_the_thumbnail_text(self):
        lines = longform.plan_prompt('personal finance', 10, [], datetime.date(2026, 12, 1)).splitlines()
        at = next(number for number, line in enumerate(lines) if line.startswith('- thumbnail_text:'))
        after = next(line for line in lines[at + 1:] if line.startswith('- '))
        self.assertTrue(after.startswith('- thumbnail_ideas: exactly 3'), after)
        for expected in ("'face'", "'number'", "'object'", 'highlight', 'payoff', 'scene'):
            self.assertIn(expected, '\n'.join(lines))


class IdeaTests(ThumbCase):
    NUMBER = {'style': 'number', 'text': '$10K MISTAKE', 'highlight': '$10K', 'chapter': 2, 'payoff': 'The sum is worked out.',
              'scene': 'a torn receipt on a desk'}
    FACE = {'style': 'face', 'text': 'STOP PAYING THIS', 'highlight': 'STOP', 'chapter': 1, 'payoff': 'The fee is named.',
            'scene': ''}

    def test_a_number_stays_only_when_the_video_says_it(self):
        for line in ('That one choice cost them 10,000 dollars.', 'It adds up to ten thousand dollars.', 'A $10k hole.'):
            ideas = thumbs.ideas_for(thumb_plan(self.NUMBER, self.FACE), written(['Hello.'], [line], ['Bye.']))
            self.assertEqual([entry['text'] for entry in ideas], ['$10K MISTAKE', 'STOP PAYING THIS'], line)
            self.assertEqual(ideas[0]['chapter'], 2)
        ideas = thumbs.ideas_for(thumb_plan(self.NUMBER, self.FACE), written(['Hello.'], ['It cost 9,000 dollars.'], ['Bye.']))
        self.assertEqual([entry['text'] for entry in ideas], ['STOP PAYING THIS'])
        self.assertEqual(ideas[0]['rank'], 0)  # The next idea moves up.

    def test_a_number_said_in_another_chapter_points_there(self):
        ideas = thumbs.ideas_for(thumb_plan(self.NUMBER), written(['Hello.'], ['Nothing here.'], ['Ten thousand dollars, gone.']),
                                 [0.0, 95.0, 200.0])
        self.assertEqual((ideas[0]['text'], ideas[0]['chapter'], ideas[0]['clock']), ('$10K MISTAKE', 3, '3:20'))

    def test_the_plans_beats_count_as_said(self):
        plan = thumb_plan(self.NUMBER)
        plan['chapters'][1]['beats'] = ['the 10,000 dollar mistake']
        self.assertEqual(thumbs.ideas_for(plan, [])[0]['text'], '$10K MISTAKE')

    def test_hype_is_dropped_unless_the_script_says_it(self):
        hype = {'style': 'face', 'text': 'BANK FEES EXPOSED', 'highlight': 'EXPOSED', 'chapter': 1}
        quiet = written(['Banks charge a fee.'], ['More.'], ['Bye.'])
        self.assertEqual([entry['text'] for entry in thumbs.ideas_for(thumb_plan(hype, self.FACE), quiet)], ['STOP PAYING THIS'])
        loud = written(['The report exposed the fee.'], ['More.'], ['Bye.'])
        self.assertEqual(thumbs.ideas_for(thumb_plan(hype, self.FACE), loud)[0]['text'], 'BANK FEES EXPOSED')

    def test_with_every_idea_dropped_the_title_gives_the_words(self):
        hype = {'style': 'face', 'text': 'INSANE SECRET', 'highlight': 'SECRET', 'chapter': 1}
        ideas = thumbs.ideas_for(thumb_plan(self.NUMBER, hype), written(['Hello.'], ['Nothing.'], ['Bye.']), [0.0, 60.0, 120.0])
        self.assertEqual(len(ideas), 1)
        self.assertEqual((ideas[0]['text'], ideas[0]['style'], ideas[0]['rank'], ideas[0]['clock']),
                         ('WHY YOUR EMERGENCY', 'face', 0, ''))
        self.assertIn(ideas[0]['highlight'], ideas[0]['text'].split())

    def test_the_clock_is_the_chapters_start(self):
        ideas = thumbs.ideas_for(thumb_plan(self.FACE, {**self.NUMBER, 'chapter': 3}),
                                 written(['Hi.'], ['More.'], ['Ten thousand.']), [0.0, 95.0, 3725.0])
        self.assertEqual([(entry['rank'], entry['clock']) for entry in ideas], [(0, '0:00'), (1, '1:02:05')])
        self.assertEqual(thumbs.ideas_for(thumb_plan(self.FACE), written(['Hi.']))[0]['clock'], '')

    def test_a_name_the_video_never_says_is_taken_out_of_the_words(self):
        named = {'style': 'object', 'text': 'THE VANGUARD TRAP', 'highlight': 'TRAP', 'chapter': 1,
                 'payoff': 'Why a fund from Vanguard can still cost you.', 'scene': 'a steel trap on a desk'}
        unsaid = thumbs.ideas_for(thumb_plan(named), written(['A fund can be a trap.'], ['More.'], ['Bye.']))
        self.assertEqual(unsaid[0]['text'], 'THE TRAP')
        said = thumbs.ideas_for(thumb_plan(named), written(['Vanguard runs the fund.'], ['More.'], ['Bye.']))
        self.assertEqual(said[0]['text'], 'THE VANGUARD TRAP')

    def test_words_that_repeat_the_title_are_marked(self):
        echo = {'style': 'face', 'text': 'EMERGENCY FUND DISAPPEARING', 'highlight': 'FUND', 'chapter': 1}
        ideas = thumbs.ideas_for(thumb_plan(echo, self.FACE), written(['Hi.'], ['More.'], ['Bye.']))
        self.assertEqual([entry['title_overlap'] for entry in ideas], [True, False])

    def test_nothing_usable_still_gives_one_idea(self):
        for plan, chapters in (({}, None), ({'thumbnail_ideas': 'x', 'chapters': 'y'}, 'z'), ({'title': 5}, [None, 4])):
            ideas = thumbs.ideas_for(plan, chapters)
            self.assertEqual(len(ideas), 1, plan)
            self.assertTrue(ideas[0]['text'])
            self.assertEqual(ideas[0]['rank'], 0)

    def test_numbers_are_read_the_same_however_they_are_written(self):
        for first, second in (('$10K', 'ten thousand dollars'), ('10,000', '10k'), ('90%', 'ninety percent'),
                              ('$4,400', 'forty-four hundred'), ('250', 'two hundred and fifty')):
            self.assertTrue(thumbs.numbers(first) & thumbs.numbers(second), (first, second, thumbs.numbers(second)))
        self.assertFalse(thumbs.numbers('four hundred; nineteen left') & thumbs.numbers('419'))
        self.assertFalse(thumbs.numbers('90%') & thumbs.numbers('90 dollars'))  # A share is not a sum.
        self.assertEqual(thumbs.numbers('no figures here at all', words=False), set())


class ComposeTests(ThumbCase):
    def placed(self, c: Composite) -> None:
        """The words are inside their column and clear of everything YouTube draws on a thumbnail."""
        x0, y0, x1, y1 = c.text_box
        self.assertGreaterEqual(x0, 0.04 * WIDTH)
        self.assertLessEqual(x1, 0.53 * WIDTH)
        self.assertGreaterEqual(y0, 0.04 * HEIGHT)
        self.assertLessEqual(y1, 0.88 * HEIGHT)  # Never in the bottom 12%.
        self.assertEqual(overlap(c.text_box, (0.80 * WIDTH, 0.83 * HEIGHT, WIDTH, HEIGHT)), 0)

    def test_four_words_with_a_long_one_are_set_large_on_two_lines(self):
        words = idea('OVERSPENDING IS A LIE', highlight='OVERSPENDING')
        self.assertEqual(len('OVERSPENDING'), 12)
        for source in (Source(noise(), 'frame'), thumbs.gradient_source('chill'), frame(2)):
            c = thumbs.compose(source, words, 'picture')
            self.assertIsNotNone(c)
            self.assertEqual(c.notes['text'], 'OVERSPENDING IS A LIE')
            self.assertLessEqual(len(c.notes['rows']), 2)
            for top, bottom in c.notes['rows']:
                self.assertGreaterEqual(bottom - top, 0.13 * HEIGHT - 1)
            self.assertEqual(c.image.size, thumbs.SIZE)
            self.assertEqual(c.text_mask.shape, (HEIGHT, WIDTH))
            self.placed(c)

    def test_the_words_never_touch_the_hosts_face(self):
        host = Source(plate(5, (1664, 960)), 'host', ai=True)
        host.face_box = tuple(share * side for share, side in zip(thumbs.HOST_FACE, (1664, 960, 1664, 960)))
        c = thumbs.compose(host, idea('STOP PAYING THIS', 'face', 'STOP'), 'host')
        self.placed(c)
        self.assertIsNotNone(c.face_box)
        self.assertEqual(overlap(c.text_box, c.face_box), 0)
        self.assertGreater((c.face_box[0] + c.face_box[2]) / 2, 0.6 * WIDTH)  # He is on the right, the words on the left.
        self.assertNotIn('face', thumbs.check(c)['reasons'])

    def test_one_word_is_set_larger(self):
        c = thumbs.compose(frame(), idea('BROKE'), 'picture')
        (top, bottom), = c.notes['rows']
        self.assertGreaterEqual(bottom - top, 0.20 * HEIGHT)
        self.placed(c)

    def test_words_that_cannot_be_read_give_nothing(self):
        self.assertIsNone(thumbs.compose(frame(), idea('INCOMPREHENSIBILITIES'), 'picture'))
        self.assertIsNone(thumbs.compose(frame(), {'style': 'face', 'text': '', 'highlight': ''}, 'picture'))
        # Words too long together fall back to the one that matters, never to small print.
        c = thumbs.compose(frame(), idea('EXTRAORDINARILY OVERCOMPLICATED RETIREMENTS', highlight='RETIREMENTS'), 'picture')
        self.assertEqual(c.notes['text'], 'RETIREMENTS')
        self.assertGreaterEqual(c.notes['rows'][0][1] - c.notes['rows'][0][0], 0.13 * HEIGHT - 1)

    def test_a_number_goes_in_a_yellow_box(self):
        c = thumbs.compose(frame(), idea('$4,400 IN INTEREST', 'number', '$4,400'), 'card')
        self.assertEqual(thumbs.YELLOW, (0xFF, 0xD2, 0x1F))
        self.assertEqual(c.notes['accent'], thumbs.YELLOW)
        box = cv2.erode(c.notes['box'], np.ones((9, 9), np.uint8)) > 250
        self.assertGreater(int(box.sum()), 20000)
        plain = box & (cv2.dilate(c.text_mask, np.ones((9, 9), np.uint8)) == 0)
        self.assertEqual(tuple(int(value) for value in np.median(np.asarray(c.image)[plain], axis=0)), thumbs.YELLOW)
        self.assertEqual(len(c.notes['rows']), 2)  # The number, and the other words on one line under it.
        self.assertGreater(c.notes['rows'][0][1] - c.notes['rows'][0][0], c.notes['rows'][1][1] - c.notes['rows'][1][0])
        self.placed(c)
        self.assertTrue(thumbs.check(c)['passed'], c.checks)

    def test_an_arrow_is_drawn_and_stays_with_its_numbers(self):
        c = thumbs.compose(frame(), idea('$0 -> $10K', 'number', '$10K'), 'card')
        self.assertEqual(len(c.notes['rows']), 1)
        self.assertEqual(c.notes['text'], '$0 -> $10K')
        self.placed(c)

    def test_the_accent_is_yellow_or_teal_and_never_the_studios_red(self):
        red = tuple(int(longedit.STUDIO_RED[index:index + 2], 16) for index in (8, 6, 4))
        self.assertEqual(red, (0xF0, 0x2A, 0x3A))
        flat = {name: Image.new('RGB', (320, 180), colour) for name, colour in
                (('red', red), ('yellow', (250, 200, 30)), ('orange', (240, 140, 20)), ('blue', (20, 60, 200)), ('grey', (90, 90, 90)))}
        seen = {name: thumbs.accent_for(picture) for name, picture in flat.items()}
        self.assertEqual({seen['yellow'], seen['orange']}, {thumbs.TEAL})
        self.assertEqual({seen['red'], seen['blue'], seen['grey']}, {thumbs.YELLOW})
        self.assertNotIn(red, (thumbs.YELLOW, thumbs.TEAL, thumbs.WHITE))


class CheckTests(ThumbCase):
    def test_a_good_thumbnail_passes_and_reads_small(self):
        c = thumbs.compose(frame(), idea('STOP PAYING THIS', 'face', 'STOP'), 'picture')
        checks = thumbs.check(c)
        self.assertTrue(checks['passed'], checks)
        self.assertGreaterEqual(checks['cap_small'], thumbs.SMALL_CAP)
        self.assertGreaterEqual(checks['contrast'], thumbs.CONTRAST)
        self.assertIs(c.checks, checks)

    def test_white_on_white_fails_until_the_picture_is_darkened(self):
        white = Source(Image.new('RGB', thumbs.SIZE, (255, 255, 255)), 'frame')
        words = idea('STOP PAYING THIS', 'face', 'STOP')
        bare = thumbs.compose(white, words, 'picture', stroke=False, alpha=0)
        self.assertIn('contrast', thumbs.check(bare)['reasons'])
        self.assertLess(bare.checks['contrast'], 2.0)
        again = thumbs.compose(white, words, 'picture', stroke=False, alpha=thumbs.STRONG_ALPHA, reach=thumbs.STRONG_REACH)
        self.assertNotIn('contrast', thumbs.check(again)['reasons'])
        self.assertGreaterEqual(again.checks['contrast'], thumbs.CONTRAST)

    def test_only_a_contrast_failure_is_drawn_again_darker_then_boxed(self):
        source, words = frame(), idea('STOP PAYING THIS', 'face', 'STOP')
        with patch.object(thumbs, 'CONTRAST', 99.0), patch.object(thumbs, 'compose', wraps=thumbs.compose) as compose:
            made = thumbs.settle(source, words, 'picture')
        self.assertEqual(made.checks['reasons'], ['contrast'])
        tries = [call.kwargs for call in compose.call_args_list]
        self.assertEqual([(options.get('alpha'), options.get('reach'), bool(options.get('boxed'))) for options in tries],
                         [(None, None, False), (thumbs.STRONG_ALPHA, thumbs.STRONG_REACH, False),
                          (thumbs.STRONG_ALPHA, thumbs.STRONG_REACH, True)])
        self.assertIsNotNone(made.notes['box'])  # The last try put the key word on a box.
        with patch.object(thumbs, 'compose', wraps=thumbs.compose) as compose:
            made = thumbs.settle(source, words, 'picture')
        self.assertTrue(made.checks['passed'], made.checks)
        self.assertEqual(compose.call_count, 1)

    def test_small_print_fails(self):
        c = thumbs.compose(frame(), idea('STOP PAYING THIS', 'face', 'STOP'), 'picture', cap=60)
        checks = thumbs.check(c, relaxed=True)
        self.assertIn('cap', checks['reasons'])  # 60 px is 5 px at 168x94, and no second try makes it larger.
        self.assertLess(checks['cap_small'], thumbs.SMALL_CAP)

    def test_a_black_picture_gets_an_edge_that_shows_on_a_dark_page(self):
        black = Source(Image.new('RGB', thumbs.SIZE, (0, 0, 0)), 'frame')
        c = thumbs.compose(black, idea('STOP PAYING THIS', 'face', 'STOP'), 'picture')
        luma = np.asarray(c.image.convert('L'), np.float32)
        thin_y, thin_x = round(0.02 * HEIGHT), round(0.02 * WIDTH)
        ring = np.concatenate([luma[:thin_y].ravel(), luma[-thin_y:].ravel(), luma[:, :thin_x].ravel(), luma[:, -thin_x:].ravel()])
        self.assertGreaterEqual(float(ring.mean()), 18.0)
        checks = thumbs.check(c)
        self.assertNotIn('edge', checks['reasons'])
        self.assertGreaterEqual(checks['edge'], 17.5)
        lifted = thumbs.lift_edges(np.zeros((270, 480, 3), np.uint8))
        self.assertGreaterEqual(float(lifted[:4].mean()), 18.0)
        self.assertLess(float(lifted[100:170, 200:280].mean()), 4.0)  # Only the rim is lifted.
        bright = np.full((270, 480, 3), 150, np.uint8)
        np.testing.assert_array_equal(thumbs.lift_edges(bright), bright)

    def test_words_under_youtubes_badges_are_turned_down(self):
        words = idea('NOW')
        badge = thumbs.compose(frame(), words, 'picture', cap=140, at=(0.82 * WIDTH, 0.84 * HEIGHT))
        self.assertGreater(overlap(badge.text_box, (0.80 * WIDTH, 0.83 * HEIGHT, WIDTH, HEIGHT)), 0)
        reasons = thumbs.check(badge, relaxed=True)['reasons']
        self.assertIn('badge', reasons)
        self.assertIn('bar', reasons)
        icons = thumbs.compose(frame(), words, 'picture', cap=90, at=(0.87 * WIDTH, 0.05 * HEIGHT))
        self.assertIn('icons', thumbs.check(icons)['reasons'])
        edge = thumbs.compose(frame(), words, 'picture', cap=140, at=(0.01 * WIDTH, 0.3 * HEIGHT))
        self.assertIn('margin', thumbs.check(edge)['reasons'])

    def test_a_blurred_or_washed_out_picture_is_turned_down(self):
        flat = Source(Image.new('RGB', thumbs.SIZE, (120, 120, 130)), 'frame')
        self.assertIn('sharpness', thumbs.check(thumbs.compose(flat, idea('STOP PAYING THIS'), 'picture'))['reasons'])
        white = Source(Image.fromarray(np.clip(np.asarray(plate(), np.int16) + 190, 0, 255).astype(np.uint8)), 'frame')
        self.assertIn('luma', thumbs.check(thumbs.compose(white, idea('STOP PAYING THIS'), 'picture', alpha=0))['reasons'])
        # A plain coloured background has nothing to be sharp, and is fine.
        plain = thumbs.check(thumbs.compose(thumbs.gradient_source('inspiring'), idea('STOP PAYING THIS'), 'picture'))
        self.assertNotIn('sharpness', plain['reasons'])

    def test_contrast_is_wcags(self):
        self.assertAlmostEqual(thumbs.contrast_ratio((255, 255, 255), (0, 0, 0)), 21.0, places=1)
        self.assertAlmostEqual(thumbs.contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=1)
        self.assertAlmostEqual(thumbs.contrast_ratio((119, 119, 119), (255, 255, 255)), 4.48, places=1)
        self.assertAlmostEqual(thumbs.contrast_ratio((90, 90, 90), (90, 90, 90)), 1.0, places=3)


def made_up(text: str, layout: str, source: Source, red: int, rank: int = 0, passed: bool = True, **checks) -> Composite:
    """A finished thumbnail without the drawing: only what scoring and picking look at."""
    picture = Image.new('RGB', (480, 270), (red, 90, 120))
    marks = {'passed': passed, 'reasons': [] if passed else ['contrast'], 'contrast': 9.0, 'cap_small': 16, **checks}
    return Composite(image=picture, text_mask=np.zeros((270, 480), np.uint8), text_box=(24, 40, 240, 160), face_box=None,
                     idea={**idea(text), 'rank': rank}, layout=layout, source=source, checks=marks, plate=picture,
                     notes={'text': text})


class PickTests(ThumbCase):
    def six(self) -> list[Composite]:
        first, second = Source(Image.new('RGB', (64, 36)), 'gallery'), Source(Image.new('RGB', (64, 36)), 'gallery')
        return [made_up(text, layout, source, red, rank)
                for rank, (text, layout) in enumerate((('STOP PAYING THIS', 'picture'), ('$4,400 IN INTEREST', 'card'),
                                                       ('THE BOX THEY HIDE', 'picture')))
                for source, red in ((first, 10 + 40 * rank), (second, 30 + 40 * rank))]

    def different(self, picks: list[Composite]) -> None:
        self.assertEqual(len({c.idea['text'] for c in picks}), len(picks))
        self.assertEqual(len({(c.layout, id(c.source)) for c in picks}), len(picks))

    def test_the_matcher_decides_and_three_different_ideas_are_picked(self):
        cands = self.six()
        matcher = FixedMatcher(-3.0, by_red={110: 6.0})  # The third idea's second picture fits by far the best.
        thumbs.score(cands, matcher)
        self.assertEqual(matcher.calls, 1)
        self.assertEqual(max(cands, key=lambda c: c.score), cands[5])
        # Everything else being the same, Claude's first idea beats its second, and its second its third.
        self.assertGreater(cands[0].score, cands[2].score)
        self.assertGreater(cands[2].score, cands[4].score)
        picks = thumbs.pick(cands)
        self.assertEqual(len(picks), 3)
        self.assertIs(picks[0], cands[5])
        self.different(picks)

    def test_two_frames_of_one_clip_are_not_tested_against_each_other(self):
        beach = [Source(Image.new('RGB', (64, 36)), 'frame', clip_id='beach', at=at) for at in (2.0, 6.0)]
        palms = Source(Image.new('RGB', (64, 36)), 'frame', clip_id='palms')
        cands = [made_up('$4,400 IN INTEREST', 'frame', beach[0], 10), made_up('THE BOX THEY HIDE', 'frame-zoom', beach[1], 20),
                 made_up('STOP PAYING THIS', 'frame-zoom', palms, 30)]
        for c, value in zip(cands, (0.9, 0.85, 0.6)):
            c.score = value
        self.assertEqual([c.source.clip_id for c in thumbs.pick(cands)], ['beach', 'palms', 'beach'])
        self.assertEqual(len(thumbs.pick(cands[:2])), 2)  # With no other clip, the same one is still used.

    def test_without_a_matcher_three_are_still_picked(self):
        cands = self.six()
        thumbs.score(cands, None)
        picks = thumbs.pick(cands)
        self.assertEqual(len(picks), 3)
        self.assertEqual(picks[0].idea['rank'], 0)
        self.different(picks)

        class Broken:
            def logits(self, pictures, texts):
                raise RuntimeError('out of memory')

        again = self.six()
        with self.assertLogs(thumbs.log, 'ERROR'):
            thumbs.score(again, Broken())  # A matcher that fails is the same as none.
        self.assertEqual([c.score for c in again], [c.score for c in cands])

    def test_fewer_survivors_give_fewer_picks(self):
        cands = self.six()
        thumbs.score(cands[:1], None)
        self.assertEqual(thumbs.pick(cands[:1]), cands[:1])
        self.assertEqual(thumbs.pick([]), [])
        thumbs.score(cands[:4], None)
        self.assertEqual(len(thumbs.pick(cands[:4])), 2)  # Two ideas: never the same words twice.
        thumbs.score([], FixedMatcher())

    def test_a_readable_small_thumbnail_scores_higher(self):
        cands = self.six()[:2]
        cands[1].checks.update(contrast=4.6, cap_small=12)
        thumbs.score(cands, None)
        self.assertGreater(cands[0].score, cands[1].score)

    def test_the_host_wins_a_near_tie_in_the_presenter_look(self):
        host = made_up('STOP PAYING THIS', 'host', Source(Image.new('RGB', (64, 36)), 'host'), 10)
        host.idea['style'] = 'face'
        other = made_up('THE BOX THEY HIDE', 'picture', Source(Image.new('RGB', (64, 36)), 'paint'), 50)
        host.score, other.score = 0.80, 0.86
        self.assertIs(thumbs.pick([host, other], face_first=True)[0], host)
        self.assertIs(thumbs.pick([host, other])[0], other)
        other.score = 0.95
        self.assertIs(thumbs.pick([host, other], face_first=True)[0], other)

    def test_only_what_passed_is_chosen_and_else_the_most_readable_one(self):
        cands = self.six()
        for c in cands[2:]:
            c.checks.update(passed=False, reasons=['contrast'])
        thumbs.score(cands[:2], None)
        self.assertEqual(len(thumbs.choose(cands)), 1)  # Both that passed say the same words.
        for c in cands:
            c.checks.update(passed=False, reasons=['contrast'], contrast=3.0)
        cands[3].checks['contrast'] = 4.2
        self.assertEqual(thumbs.choose(cands), [cands[3]])
        for c in cands:
            c.checks['reasons'] = ['cap']  # Too small to read is never saved.
        self.assertEqual(thumbs.choose(cands), [])


class ExportTests(ThumbCase):
    def test_the_file_is_a_full_size_jpeg_under_youtubes_limit(self):
        c = thumbs.compose(frame(), idea('STOP PAYING THIS', 'face', 'STOP'), 'picture')
        with tempfile.TemporaryDirectory() as folder:
            path = thumbs.save_jpeg(c.image, Path(folder) / 'thumb1.jpg')
            self.assertLessEqual(path.stat().st_size, 1_900_000)
            with Image.open(path) as saved:
                self.assertEqual((saved.format, saved.size, saved.mode), ('JPEG', (1920, 1080), 'RGB'))
                self.assertEqual(JpegImagePlugin.get_sampling(saved), 0)  # 4:4:4: the letters' edges keep their colour.
            # A picture that is hard to pack is saved at a lower quality, and still with full colour detail.
            easy = thumbs.save_jpeg(c.image, Path(folder) / 'easy.jpg', max_bytes=10 ** 9).stat().st_size
            self.assertEqual(easy, path.stat().st_size)
            hard = thumbs.save_jpeg(c.image, Path(folder) / 'hard.jpg', max_bytes=int(0.8 * easy))
            self.assertLessEqual(hard.stat().st_size, 0.8 * easy)
            with Image.open(hard) as saved:
                self.assertEqual((saved.size, JpegImagePlugin.get_sampling(saved)), ((1920, 1080), 0))
            with self.assertLogs(thumbs.log, 'WARNING'):  # At the lowest quality it is saved anyway.
                thumbs.save_jpeg(c.image, Path(folder) / 'huge.jpg', max_bytes=1000)
            self.assertLess((Path(folder) / 'huge.jpg').stat().st_size, hard.stat().st_size)

    def test_a_picture_pillow_cannot_pack_in_one_piece_is_still_saved(self):
        real = Image.Image.save

        def fussy(picture, target, *args, **options):
            if options.get('optimize'):
                raise OSError('broken data stream when writing image file')
            return real(picture, target, *args, **options)

        with tempfile.TemporaryDirectory() as folder, patch.object(Image.Image, 'save', fussy):
            path = thumbs.save_jpeg(plate(size=(640, 360)), Path(folder) / 'thumb1.jpg')
            with Image.open(path) as saved:
                self.assertEqual((saved.format, saved.size, JpegImagePlugin.get_sampling(saved)), ('JPEG', (640, 360), 0))


PLAN_IDEAS = (
    {'style': 'face', 'text': 'STOP PAYING THIS', 'highlight': 'STOP', 'chapter': 1, 'payoff': 'The fee is named.',
     'scene': 'a hand holding a bank statement'},
    {'style': 'number', 'text': '$4,400 IN INTEREST', 'highlight': '$4,400', 'chapter': 2, 'payoff': 'The sum is worked out.',
     'scene': 'a stack of bills on a kitchen table'},
    {'style': 'object', 'text': 'THE BOX THEY HIDE', 'highlight': 'BOX', 'chapter': 3, 'payoff': 'Where the fee is printed.',
     'scene': 'a small steel safe on a dark desk'})
SCRIPT = written(['Stop paying this fee.'], ['Over ten years that is 4,400 dollars in interest.'], ['It sits in a small box they hide.'])


class PresenterTests(ThumbCase):
    def setUp(self):
        super().setUp()
        self.host = use_host(self)
        plate(9, (1664, 960)).save(self.host / 'master.png')  # A flat grey host has nothing to look at.
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for number, name in enumerate(('picture1-1.png', 'picture2-1.png', 'picture2-2.png', 'picture3-1.png')):
            plate(20 + number, (1344, 768)).save(self.work / name)
        (self.work / 'picture9-9.png').write_bytes(b'not a picture')
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def make(self, painter, matcher=None, **more) -> list[dict]:
        options = {'plan': thumb_plan(*PLAN_IDEAS), 'chapters': SCRIPT, 'starts': [0.0, 95.0, 200.0], 'studio': True,
                   'work': self.work, 'folder': self.folder, 'shown': [], 'cover': None, 'painter': painter, 'matcher': matcher}
        return thumbs.make_long_thumbnails(**{**options, **more})

    def saved(self, rows: list[dict], count: int = 3) -> None:
        self.assertEqual([row['file'] for row in rows], [f'thumb{number}.jpg' for number in range(1, count + 1)])
        for row in rows:
            with Image.open(self.folder / row['file']) as picture:
                self.assertEqual(picture.size, (1920, 1080))
            self.assertEqual(set(row), {'file', 'style', 'text', 'layout', 'source', 'chapter', 'clock', 'payoff', 'score', 'ai',
                                        'people', 'clear', 'face'})
            self.assertTrue(row['ai'])  # The host and every picture here are AI-made: the disclosure line stays.
        self.assertFalse((self.folder / f'thumb{count + 1}.jpg').exists())

    def test_three_thumbnails_with_two_new_pictures_for_the_object_idea(self):
        painter, matcher = PlatePainter(), FixedMatcher(thumbs.SCENE_FIT + 1.0)  # Every picture shows its scene.
        rows = self.make(painter, matcher)
        self.saved(rows)
        self.assertEqual(painter.asked, ['a small steel safe on a dark desk'] * 2)
        options = painter.options[0]
        self.assertEqual(options['seeds'], [thumbs.PAINT_SEED, thumbs.PAINT_SEED + 1])
        self.assertEqual(options['look'], thumbs.THUMB_LOOK)
        self.assertIn('face', options['negative'])
        self.assertEqual({row['style'] for row in rows}, {'face', 'number', 'object'})
        self.assertEqual({row['text']: row['clock'] for row in rows},
                         {'STOP PAYING THIS': '0:00', '$4,400 IN INTEREST': '1:35', 'THE BOX THEY HIDE': '3:20'})
        self.assertIn('host', {row['source'] for row in rows})
        self.assertGreater(matcher.calls, 0)
        # The painter belongs to the caller, who closes it; closing it again later is harmless.
        self.assertEqual(painter.closed, 0)
        painter.close()
        painter.close()

    def test_pictures_that_fit_nothing_bring_at_most_four_new_ones_twice_and_none_is_used(self):
        painter = PlatePainter()
        with self.assertLogs(thumbs.log, 'WARNING'):
            rows = self.make(painter, FixedMatcher(FLOOR - 3.0))
        self.saved(rows)
        # Four in one call (the model is asked once for all of them), then once more for the ideas none of
        # whose pictures showed their scene: never more than that.
        self.assertEqual(len(painter.options), 2)
        self.assertEqual(len(painter.asked), 2 * thumbs.MAX_PAINTS)
        self.assertEqual(painter.asked[:2], ['a small steel safe on a dark desk'] * 2)  # The object idea first.
        self.assertEqual(painter.asked[4:6], ['steel safe, a small steel safe on a dark desk'] * 2)
        self.assertEqual(painter.options[1]['seeds'][:2], [thumbs.REPAINT_SEED, thumbs.REPAINT_SEED + 1])
        self.assertNotIn('paint', {row['source'] for row in rows})  # Nothing that missed its scene is shown.
        self.assertNotIn('a hand holding a bank statement', painter.asked)  # The host carries the face idea.

    def test_without_a_painter_the_videos_own_pictures_are_used(self):
        rows = self.make(object())  # Something that cannot paint.
        self.saved(rows)
        self.assertEqual(len({row['text'] for row in rows}), 3)
        self.assertFalse({row['source'] for row in rows} & {'paint'})

    def test_a_painter_that_fails_or_is_stopped_costs_nothing(self):
        class Broken(PlatePainter):
            def paint(self, prompts, **options):
                self.asked += list(prompts)
                raise RuntimeError('CUDA out of memory')

        broken = Broken()
        with self.assertLogs(thumbs.log, 'ERROR'):
            self.saved(self.make(broken))
        self.assertEqual(len(broken.asked), 2)
        stop = threading.Event()
        stop.set()
        painter = PlatePainter()
        self.saved(self.make(painter, stop=stop))
        self.assertEqual(painter.asked, [])

    def test_with_no_pictures_and_no_host_there_is_still_a_thumbnail(self):
        with tempfile.TemporaryDirectory() as empty, patch.object(thumbs.presenter, 'HOST', Path(empty)), \
                patch.object(thumbs.presenter, 'HOST_CLIPS', Path(empty) / 'clips'):
            rows = self.make(None, work=Path(empty))
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(rows[0]['file'], 'thumb1.jpg')
        self.assertEqual({row['source'] for row in rows}, {'gradient'})
        self.assertFalse(rows[0]['ai'])

    def test_the_gallery_reads_the_videos_pictures_with_their_chapter(self):
        shots = thumbs.gallery(self.work)
        self.assertEqual([(source.chapter, source.clip_id, source.kind, source.ai) for source in shots],
                         [(1, 'picture1-1.png', 'gallery', True), (2, 'picture2-1.png', 'gallery', True),
                          (2, 'picture2-2.png', 'gallery', True), (3, 'picture3-1.png', 'gallery', True)])
        self.assertTrue(all(0 < source.pre <= 1 for source in shots))
        self.assertEqual([source.clip_id for source in thumbs.gallery(self.work, wanted={3}, limit=2)],
                         ['picture1-1.png', 'picture3-1.png'])
        self.assertEqual(thumbs.gallery(self.folder), [])

    def test_the_host_is_his_photograph_and_tiny_clip_frames_are_left_out(self):
        hosts = thumbs.host_sources()
        self.assertEqual([(source.kind, source.clip_id) for source in hosts], [('host', 'master.png')])
        x, y, wide, tall = hosts[0].face_box
        self.assertAlmostEqual(x / 1664, thumbs.HOST_FACE[0], places=3)
        self.assertAlmostEqual(tall / 960, thumbs.HOST_FACE[3], places=3)
        self.assertEqual(thumbs.host_sources(self.folder), [])


class FontTests(ThumbCase):
    def test_without_anton_a_windows_font_is_used(self):
        fallback = [path for path in thumbs.FONTS[1:] if Path(path).is_file()]
        if not fallback:
            self.skipTest('This machine has no Segoe UI Black or Impact.')
        with tempfile.TemporaryDirectory() as empty, \
                patch.object(thumbs, 'FONTS', [Path(empty) / 'Anton-Regular.ttf', *thumbs.FONTS[1:]]):
            self.assertEqual(Path(thumbs.font(64).path), fallback[0])
            c = thumbs.compose(frame(), idea('STOP PAYING THIS', 'face', 'STOP'), 'picture')
            self.assertIsNotNone(c)
            checks = thumbs.check(c)
            self.assertNotIn('cap', checks['reasons'])
            self.assertLessEqual(c.text_box[2], 0.53 * WIDTH)

    def test_with_no_font_at_all_the_caller_is_told(self):
        with tempfile.TemporaryDirectory() as empty, patch.object(thumbs, 'FONTS', [Path(empty) / 'Anton-Regular.ttf']):
            with self.assertRaisesRegex(ThumbError, 'download_models.py --thumbs'):
                thumbs.font(64)
            with self.assertRaises(ThumbError):
                thumbs.make_long_thumbnails(plan=thumb_plan(*PLAN_IDEAS), chapters=SCRIPT, starts=[0.0], studio=False,
                                            work=Path(empty), folder=Path(empty), shown=[], cover=None)
            with self.assertRaises(ThumbError):
                thumbs.make_short_cover(clips=[], scenes=[], hook='Stop paying this fee', output=Path(empty) / 'cover1.jpg')
            self.assertEqual(list(Path(empty).iterdir()), [])

    def test_the_download_never_fails_the_caller_and_asks_only_its_two_sources(self):
        asked = []

        def offline(url, target, **_):
            asked.append(url)
            raise OSError('no network')

        with tempfile.TemporaryDirectory() as empty, patch.object(thumbs, 'FONT_DIR', Path(empty) / 'fonts'), \
                patch.object(thumbs, 'YUNET', Path(empty) / 'yunet' / 'face.onnx'), \
                patch.object(download_models, 'fetch', offline), patch('builtins.print') as said:
            download_models.download_thumbs()
            self.assertEqual(list(Path(empty).iterdir()), [])
        self.assertEqual(len(asked), 3)
        self.assertTrue(all(url.startswith(('https://github.com/google/fonts/raw/main/ofl/anton/',
                                            'https://github.com/opencv/opencv_zoo/raw/main/')) for url in asked), asked)
        self.assertIn('Windows font', ' '.join(str(call.args[0]) for call in said.call_args_list))


class FootageTests(ThumbCase):
    @classmethod
    def setUpClass(cls):
        cls.clips = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.clip = test_clip(cls.clips / 'clip.mp4')

    def test_a_short_gets_an_upright_cover_with_the_hook_on_top(self):
        made = []
        real = thumbs.settle

        def watched(*args, **options):
            made.append(real(*args, **options))
            return made[-1]

        clips = [{'id': 'a', 'file': str(self.clip)}, {'id': 'b', 'file': str(self.clip)}]
        scenes = [{'start': 0.0, 'end': 3.0}, {'start': 3.0, 'end': 7.5}]
        with tempfile.TemporaryDirectory() as folder, patch.object(thumbs, 'settle', watched):
            result = thumbs.make_short_cover(clips=clips, scenes=scenes, hook='Stop wasting 90% of your paycheck',
                                             output=Path(folder) / 'cover1.jpg')
            self.assertIsNotNone(result, [c.checks for c in made if c is not None])
            self.assertEqual(result['file'], 'cover1.jpg')
            self.assertIn(result['at'], range(1, 7))
            with Image.open(Path(folder) / 'cover1.jpg') as cover:
                self.assertEqual(cover.size, (1080, 1920))
        c = made[-1]
        self.assertEqual(c.layout, 'cover')
        self.assertEqual(c.notes['text'], 'STOP WASTING 90%')  # At most four words, never ending on "OF".
        self.assertLessEqual(len(c.notes['rows']), 3)
        self.assertGreaterEqual(c.text_box[1], 0.15 * 1920)
        self.assertLessEqual(c.text_box[3], 0.85 * 1920)
        self.assertFalse(c.text_mask[round(0.75 * 1920):].any())  # Nothing under the buttons and the caption.
        self.assertGreaterEqual(c.text_box[0], 0.04 * 1080)
        self.assertLessEqual(c.text_box[2], 0.96 * 1080)
        self.assertGreaterEqual(c.checks['cap_small'], thumbs.SMALL_CAP_SHORT)

    def test_a_short_without_a_usable_frame_has_no_cover(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'cover1.jpg'
            scenes = [{'start': 0.0, 'end': 6.0}]
            for clips, hook in (([None], 'Stop paying this fee'), ([{'id': 'x', 'file': str(Path(folder) / 'gone.mp4')}], 'Stop'),
                                ([], 'Stop paying'), ([{'id': 'a', 'file': str(self.clip)}], ' ... ')):
                self.assertIsNone(thumbs.make_short_cover(clips=clips, scenes=scenes, hook=hook, output=output), (clips, hook))
            self.assertFalse(output.exists())

    def test_the_footage_look_uses_real_frames_of_the_clips_shown(self):
        wide = test_clip(self.clips / 'wide.mp4', '1280x720', 12)
        shown = [{'id': 'pexels-1', 'file': str(wide)}, {'id': 'gone', 'file': str(self.clips / 'gone.mp4')}, {'id': 'none'}]
        frames = thumbs.frames_from_clips(shown, per_clip=2)
        self.assertEqual(len(frames), 2)
        for source in frames:
            self.assertEqual((source.kind, source.clip_id, source.ai, source.image.size), ('frame', 'pexels-1', False, thumbs.SIZE))
            self.assertTrue(0 < source.at < 12)
        self.assertEqual(thumbs.frames_from_clips([]), [])
        with tempfile.TemporaryDirectory() as folder:
            rows = thumbs.make_long_thumbnails(plan=thumb_plan(*PLAN_IDEAS), chapters=SCRIPT, starts=[0.0, 95.0, 200.0],
                                               studio=False, work=Path(folder), folder=Path(folder), shown=shown, cover=None)
            self.assertGreaterEqual(len(rows), 1)
            self.assertEqual(rows[0]['file'], 'thumb1.jpg')
            self.assertFalse(any(row['ai'] for row in rows))  # Real footage: nothing to disclose.
            with Image.open(Path(folder) / 'thumb1.jpg') as picture:
                self.assertEqual(picture.size, (1920, 1080))


class ReviewTests(ThumbCase):
    """Faults found in review, each with the case that showed it."""

    def test_a_short_number_with_two_lines_under_it_still_clears_the_progress_bar(self):
        for text in ('90% LOSE THEIR HOMES', '90% QUIT THEIR HOMES', '$4,400 LOST EVERY YEAR'):
            c = thumbs.compose(Source(noise(), 'frame'), idea(text, 'number', text.split()[0]), 'card')
            self.assertIsNotNone(c, text)
            self.assertIsNotNone(c.notes['box'], text)  # Still the data card.
            self.assertLessEqual(c.text_box[3], 0.88 * HEIGHT, text)
            self.assertNotIn('bar', thumbs.check(c)['reasons'], text)

    def test_a_comma_never_runs_into_the_next_line(self):
        c = thumbs.compose(frame(), idea('$4,400 IN INTEREST', 'number', '$4,400'), 'frame')
        (_, first_feet), (second_top, _) = c.notes['rows']
        inked = list(c.text_mask[round(first_feet):round(second_top) + 4].max(axis=1) > 127)
        self.assertTrue(inked[0])  # The comma hangs below the first line...
        start = inked.index(False)
        gap = inked.index(True, start) - start
        self.assertGreaterEqual(gap, c.notes['stroke'] - 1)  # ...and its outline's width stays clear of the next one.
        plain = thumbs._steps([['STOP'], ['PAYING', 'THIS']], 200)
        self.assertAlmostEqual(plain[0] / (thumbs.cap_ratio() * 200), thumbs.LEADING, delta=0.03)

    def test_the_data_card_is_scored_by_its_number(self):
        source = frame(4)
        card = thumbs.settle(source, idea('$4,400 IN INTEREST', 'number', '$4,400'), 'card')
        plain = thumbs.settle(source, idea('$4,400 IN INTEREST', 'number', '$4,400'), 'frame')
        self.assertTrue(card.checks['passed'] and plain.checks['passed'], (card.checks, plain.checks))
        self.assertGreater(card.checks['cap_first'], card.checks['cap_small'])  # The words under the number are smaller.
        thumbs.score([card, plain], None)
        self.assertGreaterEqual(card.score, plain.score)

    def test_a_dim_picture_is_brightened_but_black_stays_black(self):
        pixels = np.full((1080, 1920, 3), 30, np.uint8)
        pixels[:, 1300:1500] = (10, 13, 14)  # A black shirt.
        pixels[:, 1600:1800] = (60, 60, 60)
        graded = np.asarray(thumbs.grade(Image.fromarray(pixels), alpha=0), np.float32)
        shirt = graded[100:900, 1320:1480].reshape(-1, 3).mean(axis=0)
        self.assertLessEqual(float(shirt.max()), 20.0)
        self.assertLessEqual(float(shirt.max() - shirt.min()), 4.0)  # Neutral: no blue or teal cast.
        self.assertGreaterEqual(float(graded[100:900, 1620:1780].mean()), 100.0)  # The mid-tones come up.
        curve = thumbs.lift_curve(thumbs.LIFT_MOST)
        self.assertTrue(all(curve[level] - level <= 4 for level in range(20)))
        self.assertEqual(curve[255], 255)
        self.assertEqual(curve, sorted(curve))

    def test_the_split_keeps_its_words_off_the_pictures_subject_and_faces(self):
        host = Source(plate(5, (1664, 960)), 'host', ai=True)
        host.face_box = tuple(share * side for share, side in zip(thumbs.HOST_FACE, (1664, 960, 1664, 960)))
        words = idea('STOP PAYING THIS', 'face', 'STOP')
        low = np.full((768, 1344, 3), 110, np.uint8)
        low[520:740, 500:840] = np.random.default_rng(2).integers(0, 255, (220, 340, 3))  # A subject low in the picture.
        c = thumbs.compose(Source(Image.fromarray(low), 'gallery', ai=True), words, 'split', host=host)
        self.assertLessEqual(c.text_box[3], 0.56 * HEIGHT)  # The words stay in the top half.
        self.assertLess(c.notes['under'], thumbs.UNDER)
        self.assertNotIn('subject', thumbs.check(c)['reasons'])
        middle = np.full((768, 1344, 3), 110, np.uint8)
        middle[200:420, 420:900] = np.random.default_rng(2).integers(0, 255, (220, 480, 3))  # Its subject behind the words.
        c = thumbs.compose(Source(Image.fromarray(middle), 'gallery', ai=True), words, 'split', host=host)
        self.assertIn('subject', thumbs.check(c)['reasons'])
        with patch.object(thumbs, 'faces', lambda image, threshold=0.6: [(560.0, 60.0, 260.0, 300.0, 0.9)]):
            c = thumbs.compose(Source(Image.fromarray(low), 'gallery', ai=True), words, 'split', host=host)
        self.assertIn('face', thumbs.check(c)['reasons'])  # A face in the picture under the words.
        self.assertEqual(c.face_box[0], c.notes['faces'][0][0])  # The host's face is the one kept clear of the badges.

    def test_a_picture_with_no_subject_is_turned_down(self):
        canopy = Source(noise(5), 'frame')  # Detail everywhere and nothing to look at.
        self.assertGreaterEqual(thumbs.evenness(canopy), thumbs.EVEN)
        self.assertIn('subject', thumbs.check(thumbs.compose(canopy, idea('THE BOX THEY HIDE'), 'frame'))['reasons'])
        self.assertLess(thumbs.evenness(frame()), thumbs.EVEN)
        # The data card's number is a subject of its own.
        self.assertNotIn('subject', thumbs.check(thumbs.compose(canopy, idea('$4,400 IN INTEREST', 'number', '$4,400'), 'card'))['reasons'])

    def test_a_face_idea_in_the_footage_look_needs_a_face(self):
        person = plate(6)
        person.putpixel((0, 0), (1, 2, 3))
        frames = [Source(plate(seed), 'frame', clip_id=f'clip{seed}', pre=0.9 - seed / 10) for seed in (1, 2)]
        face = (900.0, 200.0, 240.0, 300.0, 0.95)
        finder = lambda image, threshold=0.6: [face] if image[0, 0].tolist() == [3, 2, 1] else []  # noqa: E731
        options = {'plan': thumb_plan(*PLAN_IDEAS), 'chapters': SCRIPT, 'starts': [0.0, 95.0, 200.0], 'studio': False,
                   'work': Path('.'), 'shown': [], 'cover': None}
        with patch.object(thumbs, '_finder', lambda: True), patch.object(thumbs, 'faces', finder):
            with patch.object(thumbs, 'frames_from_clips', lambda *_, **__: [*frames, Source(person, 'frame', clip_id='person', pre=0.1)]):
                made = thumbs.long_candidates(**options)
            self.assertEqual({c.source.clip_id for c in made if c.idea['style'] == 'face'}, {'person'})
            with patch.object(thumbs, 'frames_from_clips', lambda *_, **__: list(frames)):
                made = thumbs.long_candidates(**options)
        styles = {c.idea['text']: c.idea['style'] for c in made}
        self.assertEqual(styles['STOP PAYING THIS'], 'object')  # Nobody in the footage: tried as an object.

    def test_the_host_is_his_photograph_and_a_resting_clip_comes_last(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plate(9, (1664, 960)).save(folder / 'master.png')
            (folder / 'clips').mkdir()
            for name in ('idle-breathe.mp4', 'talk-count.mp4'):
                test_clip(folder / 'clips' / name, '1280x720', 2)
            self.assertEqual([source.clip_id for source in thumbs.host_sources(folder)],
                             ['master.png', 'talk-count.mp4', 'idle-breathe.mp4'])
            self.assertEqual([source.clip_id for source in thumbs.host_sources(folder, limit=1)], ['master.png'])
        hosts = [Source(plate(seed), 'host', clip_id=name) for seed, name in ((1, 'master.png'), (2, 'talk-count.mp4'))]
        jobs = thumbs._jobs([{**PLAN_IDEAS[0], 'rank': 0}], [[frame()]], hosts, True, 'chill')
        self.assertEqual([source.clip_id for source, _, layout, _ in jobs if layout == 'host'], ['master.png'])

    def test_a_number_points_at_the_chapter_that_works_it_out_not_the_opening_tease(self):
        number = {'style': 'number', 'text': '$4,400 IN INTEREST', 'highlight': '$4,400', 'chapter': 0}
        chapters = written(['You will see why people pay $4,400 in interest.'], ['First, the fee.'],
                           ['Here is the math: 4,400 dollars in interest.'], ['More.'], ['So: $4,400 in interest. Bye.'])
        starts = [0.0, 120.0, 240.0, 360.0, 480.0]
        plan = thumb_plan(number, chapters=5)
        self.assertEqual((thumbs.ideas_for(plan, chapters, starts)[0]['chapter'], thumbs.ideas_for(plan, chapters, starts)[0]['clock']),
                         (3, '4:00'))
        self.assertEqual(thumbs.ideas_for({**plan, 'best_chapter': 5}, chapters, starts)[0]['chapter'], 5)
        loops = [{'question': 'Why?', 'opened_in': 1, 'paid_in': 5}]
        self.assertEqual(thumbs.ideas_for({**plan, 'open_loops': loops}, chapters, starts)[0]['chapter'], 5)
        only_tease = written(['You will see why people pay $4,400 in interest.'], ['More.'], ['Bye.'])
        self.assertEqual(thumbs.ideas_for(thumb_plan(number), only_tease)[0]['chapter'], 1)

    def test_hype_in_any_form_is_left_out(self):
        self.assertTrue(all(longform.thumb_hype(word) for word in ('SECRET', 'SECRETS', "SECRET'S", 'BANNED', 'EXPOSED')))
        self.assertFalse(any(longform.thumb_hype(word) for word in ('SECRETARY', 'BANK', 'STOP', 'FEES')))
        secrets = {'style': 'object', 'text': 'BANK SECRETS', 'highlight': 'BANK', 'chapter': 2}
        face = {'style': 'face', 'text': 'STOP PAYING THIS', 'highlight': 'STOP', 'chapter': 1}
        self.assertEqual([entry['text'] for entry in clean_thumbnail_ideas({'thumbnail_ideas': [secrets, face]}, 'x', 3)],
                         ['STOP PAYING THIS'])
        quiet = written(['Stop paying it.'], ['Banks charge a fee.'], ['Bye.'])
        self.assertEqual([entry['text'] for entry in thumbs.ideas_for(thumb_plan(secrets, face), quiet)], ['STOP PAYING THIS'])
        said = written(['Stop paying it.'], ['Two secrets banks keep.'], ['Bye.'])
        self.assertEqual(thumbs.ideas_for(thumb_plan(secrets, face), said)[0]['text'], 'BANK SECRETS')

    def test_a_short_cover_says_a_whole_phrase_of_at_most_four_words(self):
        for hook, words in (('Stop doing this with your money if you want to retire early', 'STOP DOING THIS'),
                            ('Why most people never save their first $10,000', 'SAVE THEIR FIRST $10,000'),
                            ('Your brain lies to you every single morning', 'YOUR BRAIN LIES'),
                            ('The 5 minute rule that fixes procrastination', 'THE 5 MINUTE RULE'),
                            ('Stop wasting 90% of your paycheck', 'STOP WASTING 90%'), ('Stop', 'STOP'), (' ... ', '')):
            self.assertEqual(thumbs.cover_words(hook), words, hook)
        # Even words that fit never end on a link word.
        block = thumbs._block({'text': 'STOP DOING THIS WITH YOUR MONEY IF'}, 'cover', thumbs.SHORT_SIZE)
        self.assertEqual(block['text'], 'STOP DOING THIS WITH YOUR MONEY')

    def test_a_figure_counts_only_as_what_it_is(self):
        self.assertEqual(thumbs.numbers('twenty twenty four'), {(2024.0, False)})
        self.assertEqual(thumbs.numbers('nineteen ninety nine'), {(1999.0, False)})
        self.assertIn((24.0, False), thumbs.numbers('24 hours in twenty twenty four'))
        self.assertEqual(thumbs.numbers('ten twenty'), {(10.0, False), (20.0, False)})  # Not a year.
        self.assertFalse(thumbs._stated(thumbs.numbers('$90 FEE', words=False), thumbs.numbers('ninety percent')))
        self.assertTrue(thumbs._stated(thumbs.numbers('90%', words=False), thumbs.numbers('ninety percent')))
        self.assertEqual(thumbs.numbers('Your 401(k) match is free money'), set())
        self.assertEqual(thumbs.numbers('MAX YOUR 401K', words=False), set())
        self.assertEqual(thumbs.numbers('$401K'), {(401000.0, False)})  # A sum is still a sum.
        plan = thumb_plan({'style': 'object', 'text': 'MAX YOUR 401K', 'highlight': '401K', 'chapter': 1})
        self.assertEqual(thumbs.ideas_for(plan, written(['Your 401(k) match is free money.']))[0]['text'], 'MAX YOUR 401K')
        year = thumb_plan({'style': 'number', 'text': '24 HOURS', 'highlight': '24', 'chapter': 1})
        self.assertNotEqual(thumbs.ideas_for(year, written(['Back in twenty twenty four, rates rose.']))[0]['text'], '24 HOURS')

    def test_a_name_with_an_s_is_still_a_name(self):
        named = {'style': 'object', 'text': "CHASE'S TRAP", 'highlight': 'TRAP', 'chapter': 1}
        plan = thumb_plan(named, promise='Why Chase keeps the minimum low')
        self.assertEqual(thumbs.ideas_for(plan, written(['The minimum is a trap.']))[0]['text'], 'TRAP')


def broken(**_):
    raise RuntimeError('the designer broke')


class WiringTests(ThumbCase):
    """The designer inside Autopilot: what a long video and a short get, and that a thumbnail never fails a video."""

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.work = self.root / 'work'
        self.work.mkdir()
        self.folder = self.root / 'run'
        self.folder.mkdir()

    def service(self, root: Path | None = None, **options) -> AutopilotService:
        options = {'engine_factory': lambda: None, 'youtube_factory': lambda: None, 'pexels_factory': lambda: None,
                   'thumb_matcher_factory': lambda: None, **options}
        service = AutopilotService(root or self.root, **options)
        self.addCleanup(service.close)
        return service

    def thumbnails(self, service, studio: bool = False, **more) -> tuple[list, dict]:
        run = {'id': 'f' * 32, 'notes': []}
        options = {'run': run, 'plan': thumb_plan(*PLAN_IDEAS), 'chapters': SCRIPT, 'starts': [0.0, 95.0, 200.0],
                   'studio': studio, 'work': self.work, 'folder': self.folder, 'results': [], 'cover': None,
                   'painter': None, 'halt': threading.Event()}
        return service._thumbnails(**{**options, **more}), run

    def test_the_designers_files_are_used_in_order(self):
        seen = []

        def designer(*, folder, **options):
            seen.append(options)
            for number in (1, 2):
                plate(number).save(folder / f'thumb{number}.jpg')
            return [{'file': 'thumb1.jpg', 'style': 'face'}, {'file': 'thumb2.jpg', 'style': 'number'},
                    {'file': 'thumb3.jpg', 'style': 'object'}]  # Said, but never written: not offered.

        matcher = FixedMatcher()
        service = self.service(thumbnailer=designer, thumb_matcher_factory=lambda: matcher)
        shown = [{'id': 1, 'file': 'a.mp4'}, {'id': 2, 'file': 'b.mp4'}]
        rows, run = self.thumbnails(service, results=[{'shown': shown}, {'shown': shown[:1]}], painter='painter')
        self.assertEqual([row['file'] for row in rows], ['thumb1.jpg', 'thumb2.jpg'])
        self.assertEqual(run['notes'], [])
        self.assertEqual([clip['id'] for clip in seen[0]['shown']], [1, 2])  # Each clip once.
        self.assertIs(seen[0]['matcher'], matcher)
        self.assertEqual(seen[0]['painter'], 'painter')
        self.assertIsInstance(seen[0]['stop'], autopilot.Budget)
        self.assertFalse(seen[0]['stop'].is_set())

    def test_a_broken_designer_gives_the_simple_thumbnail_and_a_note(self):
        def half_done(*, folder, **_):
            plate().save(folder / 'thumb2.jpg')
            raise ThumbError('no font')

        for designer in (broken, half_done, lambda **_: [], lambda **_: [{'file': 'thumb1.jpg'}]):
            for name in ('thumb1.jpg', 'thumb2.jpg'):
                (self.folder / name).unlink(missing_ok=True)
            rows, run = self.thumbnails(self.service(thumbnailer=designer))
            self.assertEqual([(row['file'], row['style'], row['source'], row['text']) for row in rows],
                             [('thumb1.jpg', 'simple', 'gradient', 'STOP THE LEAK')])
            self.assertEqual(probe_width(self.folder / 'thumb1.jpg'), 1280)  # longedit.thumbnail, as before.
            self.assertFalse((self.folder / 'thumb2.jpg').exists())  # Nothing half made is offered.
            self.assertEqual(run['notes'], [autopilot.THUMB_NOTE])

    def test_a_broken_clip_checker_only_means_plain_measurements(self):
        seen = []

        def designer(**options):
            seen.append(options['matcher'])
            return []

        def checker():
            raise RuntimeError('out of memory')

        self.thumbnails(self.service(thumbnailer=designer, thumb_matcher_factory=checker))
        self.assertEqual(seen, [None])

    def test_the_presenter_look_falls_back_to_the_hosts_photograph_in_studio_red(self):
        use_host(self)
        asked = []

        def simple(**options):
            asked.append(options)
            Image.new('RGB', (1280, 720)).save(options['output'])
            return options['output']

        with patch.object(autopilot, 'thumbnail', simple):
            rows, run = self.thumbnails(self.service(thumbnailer=broken), studio=True)
        self.assertEqual(asked[0]['accent'], longedit.STUDIO_RED)
        self.assertTrue(Path(asked[0]['picture']).is_file())
        self.assertEqual([(row['source'], row['ai']) for row in rows], [('host', True)])
        self.assertEqual(run['notes'], [autopilot.THUMB_NOTE])

    def test_when_nothing_can_be_made_the_kit_says_to_pick_a_frame(self):
        def failing(**options):
            Path(options['output']).write_bytes(b'half')
            raise RuntimeError('ffmpeg failed')

        with patch.object(autopilot, 'thumbnail', failing):
            rows, run = self.thumbnails(self.service(thumbnailer=broken))
        self.assertEqual(rows, [])
        self.assertFalse((self.folder / 'thumb1.jpg').exists())
        self.assertEqual(run['notes'], [autopilot.NO_THUMB_NOTE])
        files, step, hooks = thumbnail_kit({'thumbs': []})
        self.assertEqual((files, hooks), ('', ''))
        self.assertIn('Pick a frame in Studio', step)

    def test_the_post_kit_names_each_thumbnail_and_where_its_hook_is_paid_off(self):
        rows = [{'file': 'thumb1.jpg', 'style': 'face', 'text': 'STOP PAYING THIS', 'chapter': 1, 'clock': '0:00',
                 'payoff': 'The fee is named.'},
                {'file': 'thumb2.jpg', 'style': 'number', 'text': '$4,400 IN INTEREST', 'chapter': 2, 'clock': '1:35',
                 'payoff': 'The sum is worked out.'},
                {'file': 'thumb3.jpg', 'style': 'object', 'text': 'THE BOX THEY HIDE', 'chapter': 0, 'clock': '', 'payoff': ''}]
        files, step, hooks = thumbnail_kit({'thumbs': rows})
        self.assertEqual(files, ', thumb1.jpg (main thumbnail), thumb2.jpg and thumb3.jpg (for Test & compare)')
        self.assertTrue(step.startswith('Thumbnail: Upload file > thumb1.jpg'))
        self.assertIn('Test & compare > add thumb2.jpg and thumb3.jpg', step)
        self.assertIn('THUMBNAIL HOOKS (check each is paid off before posting)', hooks)
        self.assertIn('- thumb2.jpg "$4,400 IN INTEREST" (number): pays off at 1:35, chapter 2 - The sum is worked out.', hooks)
        self.assertIn('- thumb3.jpg "THE BOX THEY HIDE" (object): check that the video pays it off', hooks)
        # A video made before there were three thumbnails, and the plain stand-in: thumb1.jpg alone, no hooks.
        for video in ({}, {'thumbs': [{'file': 'thumb1.jpg', 'style': 'simple', 'text': 'STOP'}]}):
            files, step, hooks = thumbnail_kit(video)
            self.assertEqual((files, hooks), (', thumb1.jpg (thumbnail)', ''))
            self.assertNotIn('Test & compare', step)

    def long_run(self, **options) -> tuple[dict, AutopilotService]:
        self.enterContext(patch.object(autopilot, 'chapter_words', tiny_targets))
        engine, pexels = LongEngine(plan_item(5)), FakePexels(self.root)
        service = self.service(engine_factory=lambda: engine, long_pexels_factory=lambda: pexels,
                               voice_factory=lambda voice_id, speed=None: FakeVoice(), sound_pack=lambda: REAL_PACK, **options)
        run = service.submit('personal finance', voice='af_heart', kind='long', minutes=10)
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            run = service.snapshot(run['id'])
            if run['status'] in ('ready', 'error'):
                return run, service
            time.sleep(0.05)
        self.fail('The long video did not finish.')

    def test_a_long_video_with_a_broken_designer_is_still_ready_with_the_simple_thumbnail(self):
        run, service = self.long_run(thumbnailer=broken)
        self.assertEqual(run['status'], 'ready', run.get('error'))
        video, folder = run['shorts'][0], service.root / run['id']
        self.assertIn(autopilot.THUMB_NOTE, run['notes'])
        self.assertEqual([row['file'] for row in video['thumbs']], ['thumb1.jpg'])
        self.assertEqual(probe_width(folder / 'thumb1.jpg'), 1280)
        self.assertEqual(video['thumb_url'], f'/autopilot/{run["id"]}/thumb1.jpg')
        post = (folder / 'post1.txt').read_text(encoding='utf-8')
        self.assertIn('thumb1.jpg (thumbnail)', post)
        self.assertNotIn('Test & compare', post)
        self.assertEqual(set(video['timings']), {'plan', 'script', 'voice', 'edit', 'join', 'seo'})

    def test_a_long_video_with_no_thumbnail_at_all_is_still_ready(self):
        def failing(**_):
            raise RuntimeError('ffmpeg failed')

        self.enterContext(patch.object(autopilot, 'thumbnail', failing))
        run, service = self.long_run(thumbnailer=broken)
        self.assertEqual(run['status'], 'ready', run.get('error'))
        video, folder = run['shorts'][0], service.root / run['id']
        self.assertEqual((video['thumbs'], video['thumb_urls']), ([], []))
        self.assertNotIn('thumb_url', video)
        self.assertFalse(list(folder.glob('thumb*.jpg')))
        self.assertIn(autopilot.NO_THUMB_NOTE, run['notes'])
        post = (folder / 'post1.txt').read_text(encoding='utf-8')
        self.assertIn('Pick a frame in Studio', post)
        self.assertNotIn('thumb1.jpg', post)

    def short_run(self, cover_maker) -> tuple[dict, str]:
        engine, root = ScriptEngine({'shorts': [short_item(1)]}), Path(self.enterContext(tempfile.TemporaryDirectory()))
        service = self.service(root, engine_factory=lambda: engine, voice_factory=lambda voice_id: FakeVoice(),
                               editor=fake_editor([]), sound_pack=lambda: PACK, cover_maker=cover_maker)
        run = service.submit('personal finance', 1, 'af_heart')
        deadline = time.monotonic() + 30
        while service.snapshot(run['id'])['status'] not in ('ready', 'error'):
            self.assertLess(time.monotonic(), deadline, 'The short did not finish.')
            time.sleep(0.02)
        run = service.snapshot(run['id'])
        self.cover = service.root / run['id'] / 'cover1.jpg'
        return run, (service.root / run['id'] / 'post1.txt').read_text(encoding='utf-8')

    def test_a_short_gets_its_cover_and_the_kit_says_how_to_use_it(self):
        asked = []

        def cover_maker(**options):
            asked.append(options)
            Image.new('RGB', (1080, 1920)).save(options['output'])
            return {'file': options['output'].name, 'at': 2}

        run, post = self.short_run(cover_maker)
        self.assertEqual(run['status'], 'ready', run)
        short = run['shorts'][0]
        self.assertEqual(asked[0]['output'].name, 'cover1.jpg')
        self.assertEqual(asked[0]['hook'], short['hook_text'])
        self.assertIsNone(asked[0]['matcher'])  # Never loaded for a cover.
        self.assertEqual((short['cover_at'], short['cover_url']), (2, f'/autopilot/{run["id"]}/cover1.jpg'))
        self.assertTrue(short['cover_download_url'].endswith('cover1.jpg?download=true'))
        self.assertIn('upload cover1.jpg', post)
        self.assertIn('pick the frame at 0:02', post)

    def test_a_broken_cover_never_touches_the_short(self):
        def half_done(**options):
            options['output'].write_bytes(b'half')
            raise RuntimeError('the cover broke')

        for cover_maker in (half_done, lambda **_: None, lambda **_: {'file': 'cover1.jpg', 'at': 1}):
            run, post = self.short_run(cover_maker)
            self.assertEqual(run['status'], 'ready', run)
            short = run['shorts'][0]
            self.assertNotIn('cover_url', short)
            self.assertNotIn('cover_at', short)
            self.assertFalse(self.cover.exists())
            self.assertIn('Cover: in the YouTube app you can pick a frame', post)
            self.assertNotIn('cover1.jpg', post)

    def test_the_page_shows_every_thumbnail_and_the_cover_safely(self):
        page = (Path(__file__).resolve().parents[1] / 'static' / 'index.html').read_text(encoding='utf-8')
        for expected in ('Download thumbnail', 'thumb-tiles', 'phone-preview', 'pays off at', 'Download cover',
                         'video.thumbs || []'):
            self.assertIn(expected, page)
        self.assertNotIn('innerHTML', page)


BICORNE = ('A black bicorne military hat resting on a dark wooden table, dramatic side light, plain dark background, '
           'empty space on left')
HAT = 'a photo of a bicorne military hat'
CAP, HATS, NAPOLEON = 10, 20, 30  # The red of a picture's first pixel: a flat cap, a bicorne, a picture of Napoleon.


def marked(red: int, seed: int = 1, size: tuple = (1344, 768)) -> Image.Image:
    picture = plate(seed, size)
    picture.putpixel((0, 0), (red, 0, 0))
    return picture


class SceneMatcher:
    """Stands in for fit.Matcher: a picture shows a text when its first pixel's red is one of the reds given
    for that text (hit), and not otherwise (miss). It records every text it was asked about."""

    def __init__(self, shows: dict, hit: float = 2.0, miss: float = -6.0):
        self.shows, self.hit, self.miss, self.asked = shows, hit, miss, []

    def logits(self, pictures, texts):
        self.asked.append(list(texts))
        return np.array([[self.hit if picture.getpixel((0, 0))[0] in self.shows.get(text, ()) else self.miss
                          for text in texts] for picture in pictures], np.float32)


class MarkedPainter(PlatePainter):
    """Paints a flat cap for any prompt, and a bicorne when the prompt names the title's subject (as the real
    painter did in the run that showed the problem: four caps for the bicorne scene)."""

    def paint(self, prompts, *, seeds=None, stop=None, **options):
        pictures = super().paint(prompts, seeds=seeds, stop=stop, **options)
        return [marked(HATS if "Napoleon's" in prompt else CAP, len(self.asked) + number)
                for number, (prompt, _) in enumerate(zip(prompts, pictures))]


NAPOLEON_PLAN = {
    'title': "Napoleon's Height: How a 200-Year Myth Shrank Him", 'keyword': 'Napoleon height', 'mood': 'mysterious',
    'thumbnail_text': 'AVERAGE, NOT SHORT', 'promise': "You will know Napoleon's real height.",
    'chapters': [{'title': f'Chapter {number}', 'beats': []} for number in (1, 2, 3)],
    'thumbnail_ideas': [
        {'style': 'face', 'text': 'AVERAGE NOT SHORT', 'highlight': 'AVERAGE', 'chapter': 1, 'payoff': 'His real height.',
         'scene': 'A calm, intense man in an early-1800s military coat, dramatic side light, dark blurred background'},
        {'style': 'number', 'text': '5 INCHES LOST', 'highlight': '5', 'chapter': 2, 'payoff': 'The French inch.',
         'scene': 'An antique brass folding ruler lying on dark weathered wood, dramatic side light'},
        {'style': 'object', 'text': 'PROPAGANDA WON', 'highlight': 'PROPAGANDA', 'chapter': 3,
         'payoff': 'British cartoons shrink him.', 'scene': BICORNE}]}
NAPOLEON_SCRIPT = written(["Napoleon wasn't short. So here is how Napoleon's height lost five inches."],
                          ['A French inch was longer, so the 5 inches were lost in translation.'],
                          ['British cartoonists drew Napoleon as a tiny man, and propaganda won.'])


class SceneTests(ThumbCase):
    """A painted picture must show its idea's scene, and who the title is about is shown when he can be."""

    def test_the_checker_is_asked_about_the_scenes_thing_alone(self):
        self.assertEqual(thumbs.scene_thing(BICORNE), HAT)
        self.assertEqual(thumbs.scene_thing('a tall stack of gold coins on a dark wooden table, hard side light'),
                         'a photo of a gold coins')
        self.assertEqual(thumbs.scene_thing('A calm, intense man in an early-1800s military coat, dramatic side light'),
                         'a photo of a calm intense man')
        self.assertEqual(thumbs.scene_thing('dramatic side light, plain dark background'), '')
        self.assertEqual(thumbs.scene_thing(''), '')
        self.assertEqual(thumbs.repaint_prompt(BICORNE, 'Napoleon'), "Napoleon's bicorne military hat")
        self.assertEqual(thumbs.repaint_prompt(BICORNE), f'bicorne military hat, {BICORNE}')
        self.assertEqual(thumbs.repaint_prompt('dramatic side light', 'Napoleon'), 'dramatic side light')

    def test_the_title_subject_is_a_name_the_video_uses(self):
        self.assertEqual(thumbs.title_subject(NAPOLEON_PLAN, NAPOLEON_SCRIPT), 'Napoleon')
        self.assertEqual(thumbs.title_subject(thumb_plan(*PLAN_IDEAS, keyword='emergency fund'), SCRIPT), '')
        # A capitalised title word the script writes small is no name: "Height" is not who the video is about.
        self.assertEqual(thumbs.title_subject({**NAPOLEON_PLAN, 'keyword': 'height myth'}, NAPOLEON_SCRIPT), 'Napoleon')
        self.assertEqual(thumbs.title_subject({'keyword': 7, 'chapters': 'garbage'}, [None]), '')

    def test_a_painted_picture_that_misses_its_scene_is_painted_again_and_the_miss_is_never_used(self):
        ideas = thumbs.ideas_for(NAPOLEON_PLAN, NAPOLEON_SCRIPT)
        painter, matcher = MarkedPainter(), SceneMatcher({HAT: {HATS}})
        with self.assertLogs(thumbs.log, 'INFO') as logs:
            made = thumbs.paint_sources(painter, ideas, [2], matcher=matcher, subject='Napoleon')
        # The one idea without a picture gets the whole repaint round: four tries.
        self.assertEqual(painter.asked, [BICORNE] * 2 + ["Napoleon's bicorne military hat"] * 4)
        self.assertEqual([options['seeds'] for options in painter.options],
                         [[thumbs.PAINT_SEED, thumbs.PAINT_SEED + 1], [thumbs.REPAINT_SEED + number for number in range(4)]])
        self.assertEqual([(source.kind, source.owner, source.image.getpixel((0, 0))[0]) for source in made],
                         [('paint', 2, HATS)] * 4)
        self.assertTrue(all(source.clip_id.startswith('repaint') for source in made))
        self.assertIn('does not show "a photo of a bicorne military hat"', '\n'.join(logs.output))
        # The checker was asked about the hat, never the whole scene, whose table and light fit any picture.
        self.assertTrue(all(BICORNE not in texts for texts in matcher.asked))
        self.assertIn(HAT, matcher.asked[0])

    def test_a_first_picture_that_shows_its_scene_is_not_painted_again(self):
        ideas = thumbs.ideas_for(NAPOLEON_PLAN, NAPOLEON_SCRIPT)
        painter = MarkedPainter()
        made = thumbs.paint_sources(painter, ideas, [2], matcher=SceneMatcher({HAT: {CAP}}), subject='Napoleon')
        self.assertEqual(len(painter.options), 1)
        self.assertEqual([source.clip_id for source in made], ['paint1', 'paint2'])

    def test_the_pictures_that_show_the_scene_come_best_first(self):
        class ByRed:  # The redder the first pixel, the better a picture fits.
            def logits(self, pictures, texts):
                return np.array([[picture.getpixel((0, 0))[0] / 10 - 3 for _ in texts] for picture in pictures])

        class Reds(PlatePainter):
            def paint(self, prompts, *, seeds=None, stop=None, **options):
                super().paint(prompts, seeds=seeds, stop=stop, **options)
                return [marked(red, red) for red in (10, 50)][:len(prompts)]

        made = thumbs.paint_sources(Reds(), thumbs.ideas_for(NAPOLEON_PLAN, NAPOLEON_SCRIPT), [2], matcher=ByRed())
        self.assertEqual([source.image.getpixel((0, 0))[0] for source in made], [50, 10])  # Painted 10 first, 50 fits best.

    def test_with_no_picture_that_shows_the_scene_the_idea_gets_none(self):
        ideas = thumbs.ideas_for(NAPOLEON_PLAN, NAPOLEON_SCRIPT)
        painter = MarkedPainter()
        with self.assertLogs(thumbs.log, 'WARNING') as logs:
            made = thumbs.paint_sources(painter, ideas, [2], matcher=SceneMatcher({}), subject='Napoleon')
        self.assertEqual(made, [])
        self.assertEqual(len(painter.asked), 6)  # Two, then four more: one repaint, never a third round.
        self.assertIn('even painted twice', '\n'.join(logs.output))
        # A person is never painted "as" the subject: a real person's likeness.
        painter = MarkedPainter()
        with self.assertLogs(thumbs.log, 'WARNING'):
            thumbs.paint_sources(painter, ideas, [0], matcher=SceneMatcher({}), subject='Napoleon')
        self.assertEqual(painter.asked[2:], [f'calm intense man, {ideas[0]["scene"]}'] * 4)

    def test_without_a_working_checker_the_pictures_are_used_as_painted(self):
        ideas = thumbs.ideas_for(NAPOLEON_PLAN, NAPOLEON_SCRIPT)
        painter = MarkedPainter()
        self.assertEqual(len(thumbs.paint_sources(painter, ideas, [2])), 2)

        class Broken:
            def logits(self, pictures, texts):
                raise RuntimeError('out of memory')

        with self.assertLogs(thumbs.log, 'ERROR'):
            self.assertEqual(len(thumbs.paint_sources(painter, ideas, [2], matcher=Broken())), 2)
        self.assertEqual(len(painter.options), 2)  # Once each: nothing to repaint against.

    def test_a_measured_miss_loses_and_a_picture_of_the_subject_wins(self):
        idea_ = {**idea('PROPAGANDA WON'), 'scene': BICORNE, 'rank': 2}
        cands = []
        for red in (CAP, HATS, NAPOLEON):
            source = Source(marked(red, size=(64, 36)), 'paint')
            source.seen['logits'] = {HAT: -6.0 if red == CAP else 2.0,
                                     'a photo of Napoleon': -3.0 if red == NAPOLEON else -9.0}
            c = made_up('PROPAGANDA WON', 'picture', source, 90)
            c.idea = idea_
            cands.append(c)
        thumbs.score(cands, FixedMatcher(-2.0), 'Napoleon')
        cap, hat, napoleon = (c.score for c in cands)
        self.assertAlmostEqual(hat - cap, thumbs.MISFIT, places=3)
        self.assertAlmostEqual(napoleon - hat, thumbs.SUBJECT_BONUS, places=3)
        thumbs.score(cands, FixedMatcher(-2.0))  # Without a subject, only the miss counts.
        self.assertEqual(cands[1].score, cands[2].score)

    def test_pictures_of_the_subject_come_first_among_those_that_show_the_scene(self):
        pool = [Source(marked(red, seed, (64, 36)), 'gallery') for seed, red in enumerate((CAP, HATS, NAPOLEON, 40))]
        matcher = SceneMatcher({HAT: {HATS, NAPOLEON}, 'a photo of Napoleon': {NAPOLEON, 40}})
        ranked, best = thumbs._ranked(pool, {'scene': BICORNE}, matcher, 0, text=HAT, subject='Napoleon')
        self.assertEqual([source.image.getpixel((0, 0))[0] for source in ranked], [NAPOLEON, HATS, 40, CAP])
        self.assertEqual(best, 2.0)
        ranked, _ = thumbs._ranked(pool, {'scene': BICORNE}, matcher, 0, text=HAT)
        self.assertEqual({source.image.getpixel((0, 0))[0] for source in ranked[:2]}, {NAPOLEON, HATS})
        self.assertEqual(len(matcher.asked), 1)  # The second ranking used what was measured on the first.

    def test_the_subject_is_found_in_chapters_the_gallery_left_out(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            for chapter in range(1, 6):
                for number in range(1, 4):
                    red = NAPOLEON if (chapter, number) == (5, 2) else 50
                    marked(red, chapter * 10 + number, (320, 180)).save(work / f'picture{chapter}-{number}.png')
            shots = thumbs.gallery(work, wanted={1}, limit=3)
            self.assertNotIn('picture5-2.png', [source.clip_id for source in shots])
            matcher = SceneMatcher({'a photo of Napoleon': {NAPOLEON}})
            found = thumbs.subject_sources(work, shots, matcher, 'Napoleon')
            self.assertEqual([(source.clip_id, source.chapter, source.kind) for source in found], [('picture5-2.png', 5, 'gallery')])
            self.assertGreater(found[0].pre, 0)
            self.assertEqual(thumbs.subject_sources(work, shots, None, 'Napoleon'), [])
            self.assertEqual(thumbs.subject_sources(work, shots, matcher, ''), [])

    def test_the_run_that_showed_a_flat_cap_for_a_bicorne_now_shows_the_bicorne_and_napoleon(self):
        self.enterContext(patch.object(thumbs.presenter, 'HOST', use_host(self)))
        host = thumbs.presenter.HOST
        plate(9, (1664, 960)).save(host / 'master.png')
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for chapter in (1, 2, 3, 4):
            for number in (1, 2):
                red = NAPOLEON if (chapter, number) == (4, 2) else 60 + 10 * chapter + number
                marked(red, chapter * 10 + number).save(work / f'picture{chapter}-{number}.png')
        matcher = SceneMatcher({HAT: {HATS}, 'a photo of Napoleon': {NAPOLEON},
                                'a photo of a calm intense man': {NAPOLEON, 71, 72},
                                'a photo of a brass folding ruler': {81, 82}})
        painter = MarkedPainter()
        with self.assertLogs(thumbs.log, 'INFO'):
            made = thumbs.long_candidates(plan=NAPOLEON_PLAN, chapters=NAPOLEON_SCRIPT, starts=[0.0, 109.8, 194.3],
                                          studio=True, work=work, shown=[], cover=None, painter=painter, matcher=matcher)
        painted = {c.source.image.getpixel((0, 0))[0] for c in made if c.source.kind == 'paint'}
        self.assertEqual(painted, {HATS})  # The caps were painted, turned down and never drawn on.
        chosen = thumbs.choose(made, 3, face_first=True)
        self.assertEqual(len(chosen), 3)
        reds = {c.source.image.getpixel((0, 0))[0] for c in chosen if c.source.kind != 'host'}
        self.assertIn(HATS, reds)
        # The one picture of Napoleon, in a chapter no idea pays off, stands behind the face idea's second layout.
        self.assertIn(NAPOLEON, {c.source.image.getpixel((0, 0))[0] for c in made if c.idea['style'] == 'face'
                                 and c.source.kind == 'gallery'})

    def test_the_host_beside_a_picture_of_the_subject_counts_as_the_channels_face(self):
        host = made_up('AVERAGE NOT SHORT', 'host', Source(Image.new('RGB', (64, 36)), 'host'), 10)
        split = made_up('AVERAGE NOT SHORT', 'split', Source(Image.new('RGB', (64, 36)), 'gallery'), 20)
        other = made_up('PROPAGANDA WON', 'picture', Source(Image.new('RGB', (64, 36)), 'paint'), 50)
        for c in (host, split):
            c.idea['style'] = 'face'
        host.score, split.score, other.score = 0.70, 0.85, 0.90
        picks = thumbs.pick([host, split, other], face_first=True)
        self.assertIs(picks[0], split)  # His face is in it too, beside the subject.
        self.assertEqual(len(picks), 2)  # The host alone says the same words: it is not tested against it.


def probe_width(path: Path) -> int:
    with Image.open(path) as picture:
        return picture.size[0]


if __name__ == '__main__':
    unittest.main()


class FearReviewLeavesExplainerAloneTests(unittest.TestCase):
    """The r5 review's fear changes (fear_pick, the boxless figure, the host layouts, gentler sharpening) never
    reach an explainer thumbnail."""

    def test_explainer_card_split_and_pick_are_unchanged(self):
        thumbs.font(64)
        rng = np.random.default_rng(3)
        picture = Image.fromarray(np.clip(rng.normal(110, 30, (1080, 1920, 3)), 0, 255).astype(np.uint8))
        idea = {'style': 'number', 'text': '11 DAYS', 'highlight': '11', 'chapter': 1}
        card = thumbs.compose(thumbs.Source(picture, 'paint', ai=True), idea, 'card')
        self.assertIsNotNone(card.notes['box'])  # The yellow box stays.
        self.assertNotIn('genre', card.notes)
        self.assertNotEqual(card.notes['accent'], thumbs.EMBER)
        # The explainer's grade keeps its sharpening and grain: the same pixels with its defaults spelled out.
        same = thumbs.grade(picture, sharpen=(2, 80, 3), grain=2.0)
        self.assertTrue(np.array_equal(np.asarray(thumbs.grade(picture)), np.asarray(same)))
        # pick is not fear_pick for an explainer: a plain card may still take the third place.
        made = []
        for text, score, kind in (('A', 0.9, 'paint'), ('B', 0.5, 'paint'), ('C', -0.2, 'gradient')):
            c = thumbs.compose(thumbs.Source(picture, kind, clip_id=text), {**idea, 'text': f'{text} 11'}, 'picture')
            c.score = score
            made.append(c)
        self.assertEqual(len(thumbs.pick(made)), 3)


class FearR6ReviewLeavesExplainerAloneTests(unittest.TestCase):
    """The r6 review's fear changes (the bare figure, the shot kinds, the contrast floor, the written negative,
    the accent fallback) never reach an explainer thumbnail."""

    def test_explainer_scoring_painting_and_picking_are_unchanged(self):
        thumbs.font(64)
        rng = np.random.default_rng(5)
        picture = Image.fromarray(np.clip(rng.normal(110, 30, (1080, 1920, 3)), 0, 255).astype(np.uint8))
        made = [thumbs.settle(thumbs.Source(picture, 'paint', ai=True, clip_id=text), {'style': 'number', 'text': text,
                              'highlight': text.split()[0], 'chapter': 1}, 'picture') for text in ('4 YEARS', '4 KEEPERS')]
        thumbs.score(made)
        before = [c.score for c in made]
        with patch.object(thumbs, 'BARE_FIGURE', 5.0):
            thumbs.score(made)
        self.assertEqual([c.score for c in made], before)  # No bare-figure penalty for an explainer.
        self.assertNotIn('shot', made[0].notes)
        for c in made:  # A low contrast is no reason to pass an explainer over.
            c.checks['contrast'] = 5.0
            c.score = 0.5
        self.assertFalse(any(thumbs.weak(c) for c in made))

        class Recording:
            def __init__(self):
                self.negatives = []

            def paint(self, prompts, *, seeds=None, size=None, look=None, negative=None, stop=None):
                self.negatives.append(negative)
                return [picture for _ in prompts]

        painter = Recording()
        thumbs.paint_sources(painter, [{'style': 'object', 'text': 'THE NOTE', 'chapter': 1,
                                        'scene': 'a note with two printed words on a desk'}], [0])
        self.assertEqual(len(painter.negatives), 1)
        self.assertIn('writing', painter.negatives[0])  # The explainer's negative keeps "writing".
