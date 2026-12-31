"""Fear picture prompts (imagegen.fear_prompt, fear_thing_words, paint_sentences' lamp limit), from the Mary Celeste
rehearsal and for the Dyatlov Pass video: every prompt fits the painter's 77 CLIP tokens, what the line says comes
first, the region never contradicts the picture's own place, a light is chosen that is not a lamp, and the checker
is asked about the real thing. Fakes only: no graphics card and no picture model (the CLIP tokenizer is read from
the model folder when it is there)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fearcheck  # noqa: E402
import imagegen  # noqa: E402
from imagegen import (CLIP_LIMIT, FEAR_ASK, FEAR_LIGHTS, FEAR_LOOK, art_kind, clip_tokens, estimated_tokens,  # noqa: E402
                      fear_thing_words, lit_by_lamp, own_place, paint_sentences, picture_thing, repaint_text,
                      sentence_prompt)

# autopilot.FEAR_PICTURE_STYLE (autopilot is a large module: not imported here).
FEAR_STYLE = 'cinematic documentary still, low-key light, dark surroundings'
MC_ERA, MC_REGION = 'December 1872', 'North Atlantic, between the Azores and Portugal'
MC_SCRIPT = 'In 1885 her last captain ran her onto a reef off Haiti. When the cargo was unloaded in Genoa, nine were empty.'
# The 37 picture descriptions of the Mary Celeste rehearsal, as the stand-in for Claude wrote them.
MARY_CELESTE = [
    '1872 North Atlantic, a two-masted brigantine under partial sail on a grey sea at dusk, no one on deck',
    'torn canvas sails half set on wooden masts, flapping in the wind under low storm clouds',
    'an empty wet wooden ship deck at dusk, coiled ropes and an open hatch, nobody there',
    'a wooden brigantine leaving a busy 1870s New York harbour, sailing ships and brick warehouses behind her',
    'sailors in 1870s wool coats on a ship deck pointing at a distant sail on the horizon, seen from behind',
    'a bearded 1870s sea captain seen from behind, holding a brass telescope at a ship rail at sea',
    'three sailors rowing a small wooden boat across a rough grey sea towards a silent sailing ship',
    'the sturdy wooden hull of an 1870s sailing ship, sound and dry above the waterline',
    'two tall wooden masts with rigging against a pale overcast sky, seen from the deck looking up',
    'barrels, sacks of flour and water casks stacked in a dim ship store room lit by one lantern',
    'rows of wooden barrels stacked in the dark hold of a sailing ship, lantern light on the staves',
    "sailors' sea chests, folded wool coats and boots in a cramped ship forecastle, lit by a lamp",
    'dark sea water sloshing around barrels in the lower hold of a wooden ship, lantern light',
    'an empty brass instrument box open on a captain cabin table, its velvet lining bare, lamplight',
    'an old leather ship logbook lying closed on a captain cabin table beside an unlit lamp',
    'a green volcanic island with cliffs seen from the sea in grey 1870s weather, a ship far off',
    'empty wooden davits and loose ropes at the rail of a sailing ship where a lifeboat once hung',
    'a brigantine pulling away from a New York pier in November 1872, grey sky, gulls',
    'a wooden sailing ship on the slipway of a small 1860s Nova Scotia shipyard beside pine woods',
    'a sea captain seen from behind standing at the stern of a ship, his crew working ropes in the distance',
    'a classical oil painting of an 1870s merchant captain at a chart table, shown from behind by lamplight',
    'a small wooden rowing boat alone on a vast grey Atlantic swell under a low dark sky',
    'a ladder leading down into the black hold of a wooden ship, one lantern at the bottom',
    'an 1870s courtroom with dark wood panelling and tall windows, gentlemen in frock coats seen from behind',
    'a wooden ship rail and deck planks examined by lantern light, clean and unmarked',
    'dock workers rolling wooden barrels down a gangway on an 1870s Genoa quay at dawn, seen from behind',
    'close view of two old wooden barrels side by side, one pale oak, one darker reddish oak, in dim light',
    'nine empty wooden barrels standing apart in a dim ship hold, their bungs open, one lantern',
    'a disassembled iron ship pump and a long sounding rod lying on wet deck planks at dusk',
    'ten small figures in 1870s clothes climbing down into a rowing boat beside a ship, seen from far away in fog',
    'a lone sailing ship drifting in thick sea fog at dawn, sails slack, no one on deck',
    'an old brigantine under full sail on a calm sea in the 1880s, seen far away at sunset',
    'a wooden sailing ship stranded on a coral reef off a tropical coast at dusk, waves breaking',
    'empty grey Atlantic waves stretching to the horizon under a pale overcast sky',
    'a ship lantern hanging in an empty wooden cabin, swaying slightly, night outside the porthole',
    'a small empty wooden rowing boat drifting on a dark night sea under moonlight, far from land',
    'moonlight on a calm black Atlantic sea, a faint island outline on the far horizon',
]
DY_ERA, DY_REGION = 'February 1959', 'Northern Ural Mountains, Soviet Union'
DY_SCRIPT = 'Nine hikers died on the slope in February 1959. The tent was cut from the inside.'
# Lines as Claude writes them for the Dyatlov Pass video (FEAR_PICTURE_RULES: era and region first).
DYATLOV = [f'{DY_ERA}, {DY_REGION}, {text}' for text in (
    'a bare snowy mountain slope at night under a vast dark sky, wind blowing snow',
    'a torn canvas tent half-buried in snow on a dark mountain slope',
    'the canvas wall of a tent slit open from the inside, snow on the fabric',
    'a line of footprints in deep snow leading downhill towards a dark forest',
    'a 1959 search party in fur coats and felt boots climbing a snowy slope, seen from behind',
    'a tall cedar tree at the edge of a snowy forest, the remains of a small fire at its foot',
    'a pair of wooden skis standing upright in the snow beside a tent',
    'a small wooden village of log houses in deep snow at dusk, smoke from one chimney',
    'a deep snow-filled ravine between dark fir trees',
    'an old Soviet flashlight lying switched on in the snow',
    'inside a dark canvas tent, rucksacks, boots and frozen bread left behind',
    'a steam locomotive at a small snowy railway station at night, its lamp glowing',
    'a Soviet investigator in a long coat writing in a notebook in a cold wooden office, by lamplight',
    'a granite memorial plaque on a rock in the snow, with no readable writing',
    'a classical oil painting of nine young hikers on skis crossing a frozen river',
    'a helicopter flying low over a snowy ridge in grey morning light',
    'a frozen river winding through a silent birch forest',
    'the lid of a small tin stove lying in the snow beside a dark canvas wall, the tent poles bent and snapped '
    'under the weight of snow, a pair of felt boots half-hidden in a drift',
)] + [f'{DY_ERA}, a university dormitory corridor in Sverdlovsk at night, one door left ajar']


def real_tokenizers():
    """The painter's own two CLIP tokenizers, or None when the picture model is not installed."""
    try:
        from transformers import CLIPTokenizer
        return [CLIPTokenizer.from_pretrained(str(imagegen.MODEL_DIR / name), local_files_only=True)
                for name in ('tokenizer', 'tokenizer_2')]
    except Exception:  # noqa: BLE001 - not installed: the estimate is checked instead
        return None


def every_fear_prompt() -> list[str]:
    """Every shape a fear sentence picture is painted with: after fearcheck.scene_safe, with the era and region,
    each light (shot), with and without its lamp, and the repaint (its thing said first)."""
    prompts = []
    for texts, era, region, script in ((MARY_CELESTE, MC_ERA, MC_REGION, MC_SCRIPT),
                                       (DYATLOV, DY_ERA, DY_REGION, DY_SCRIPT)):
        for text in texts:
            safe = fearcheck.scene_safe(text, script, era, region)[0]
            thing = picture_thing(safe, genre='fear', era=era, region=region)
            for described in (safe, repaint_text(safe, thing)):
                for shot in range(len(FEAR_LIGHTS['outside'])):
                    for lamp in (True, False):
                        prompts.append(sentence_prompt(described, style=FEAR_STYLE, genre='fear', era=era,
                                                       region=region, shot=shot, lamp=lamp))
    return list(dict.fromkeys(prompts))


class TokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = every_fear_prompt()
        cls.tokenizers = real_tokenizers()

    def test_every_fear_prompt_fits_the_painters_77_tokens(self):
        """The rehearsal's 37 prompts ran to 83-102 tokens: the end of the look was never read."""
        self.assertGreater(len(self.prompts), 250)
        if self.tokenizers is None:
            for prompt in self.prompts:
                self.assertLessEqual(estimated_tokens(prompt), CLIP_LIMIT, prompt)
            self.skipTest('The picture model is not installed: checked with the estimate only.')
        for tokenizer in self.tokenizers:
            for prompt in self.prompts:
                with self.subTest(prompt=prompt[:80]):
                    self.assertLessEqual(len(tokenizer(prompt).input_ids), CLIP_LIMIT, prompt)

    def test_the_count_is_the_painters_and_the_estimate_is_never_too_low(self):
        for prompt in self.prompts[:120]:
            self.assertGreaterEqual(estimated_tokens(prompt), clip_tokens(prompt), prompt)
        if self.tokenizers is not None:
            for prompt in self.prompts[:60]:
                self.assertEqual(clip_tokens(prompt), len(self.tokenizers[0](prompt).input_ids))
        self.assertEqual(estimated_tokens('1959'), 6)  # Every digit is a token, with the start and end marks.

    def test_the_description_is_never_cut_and_the_look_comes_after_it(self):
        long = DYATLOV[-2]
        prompt = sentence_prompt(long, style=FEAR_STYLE, genre='fear', era=DY_ERA, region=DY_REGION)
        self.assertIn(long.split(f'{DY_REGION}, ', 1)[1], prompt)
        self.assertLessEqual(clip_tokens(prompt), CLIP_LIMIT)
        for text in MARY_CELESTE:
            safe = fearcheck.scene_safe(text, MC_SCRIPT, MC_ERA, MC_REGION)[0]
            prompt = sentence_prompt(safe, style=FEAR_STYLE, genre='fear', era=MC_ERA, region=MC_REGION)
            if art_kind(safe, MC_ERA, MC_REGION):
                continue
            body = ', '.join(clause for clause in imagegen._clauses(safe) if not imagegen._ours(clause, MC_ERA, MC_REGION))
            self.assertIn(body, prompt)
            self.assertLess(prompt.index(body), prompt.index('RAW photo'))


class PromptTests(unittest.TestCase):
    def prompt(self, text, era=DY_ERA, region=DY_REGION, script=DY_SCRIPT, **options):
        return sentence_prompt(fearcheck.scene_safe(text, script, era, region)[0], style=FEAR_STYLE, genre='fear',
                               era=era, region=region, **options)

    def test_the_era_first_then_the_description_then_the_region(self):
        prompt = self.prompt(DYATLOV[3])
        self.assertTrue(prompt.startswith(f'{DY_ERA}, a line of footprints in deep snow leading downhill towards a '
                                          f'dark forest, {DY_REGION}, '), prompt)
        self.assertEqual(prompt.count('1959'), 1)

    def test_a_year_said_twice_by_scene_safe_is_said_once(self):
        prompt = self.prompt(MARY_CELESTE[0], MC_ERA, MC_REGION, MC_SCRIPT)
        self.assertTrue(prompt.startswith(f'{MC_ERA}, a two-masted brigantine'), prompt)

    def test_a_place_of_its_own_drops_the_story_region(self):
        """'cargo unloaded in Genoa' and 'ran her onto a reef off Haiti' were painted under "North Atlantic, between
        the Azores and Portugal": a ship at sea, a dark room."""
        for text in ('dock workers rolling wooden barrels down a gangway on an 1870s Genoa quay at dawn, seen from behind',
                     'a wooden sailing ship stranded on a coral reef off a tropical coast at dusk, waves breaking'):
            with self.subTest(text):
                self.assertTrue(own_place(text, MC_REGION))
                self.assertNotIn('Azores', self.prompt(text, MC_ERA, MC_REGION, MC_SCRIPT))
        self.assertNotIn('Ural', self.prompt(DYATLOV[-1]))  # A dormitory in Sverdlovsk.
        for text in ('a torn canvas tent on a dark mountain slope', 'grey Atlantic waves under a low sky',
                     'a Soviet investigator in a cold wooden office'):
            self.assertFalse(own_place(text, f'{MC_REGION}, {DY_REGION}'), text)

    def test_what_the_line_says_happened_is_said_first(self):
        reef = self.prompt('a wooden sailing ship stranded on a coral reef off a tropical coast at dusk', MC_ERA,
                           MC_REGION, MC_SCRIPT)
        self.assertTrue(reef.startswith(f'{MC_ERA}, a wrecked ship lying heeled over'), reef)
        tent = self.prompt(DYATLOV[1])
        self.assertTrue(tent.startswith(f'{DY_ERA}, mostly buried under drifted snow, ripped open'), tent)
        self.assertNotIn('drifted snow', self.prompt('a coffin buried in a churchyard at night', '1890', 'Yorkshire'))
        self.assertNotIn('wrecked', self.prompt(DYATLOV[3]))

    def test_a_light_is_chosen_where_none_is_said_and_it_is_never_a_lamp(self):
        lights = [light for options in FEAR_LIGHTS.values() for light in options]
        for light in lights:
            self.assertFalse(lit_by_lamp(f'a room, {light}'), light)
            for word in ('lamp', 'lantern', 'candle', 'torch', 'sunset', 'glow', 'doorway', 'bulb', 'fog'):
                self.assertNotIn(word, light)
        outside = [self.prompt(DYATLOV[3], shot=shot) for shot in range(3)]
        self.assertEqual([any(light in prompt for prompt in outside) for light in FEAR_LIGHTS['outside']],
                         [True, True, True])  # Neighbouring pictures are lit differently.
        inside = self.prompt(DYATLOV[10])
        self.assertTrue(any(light in inside for light in FEAR_LIGHTS['inside']), inside)
        for said in (DYATLOV[0], DYATLOV[7], 'dock workers rolling barrels on a quay at dawn'):
            prompt = self.prompt(said)
            self.assertFalse(any(light in prompt for light in lights), prompt)  # Its own night, dusk or dawn.

    def test_the_look_is_contrast_and_a_lit_subject_never_fog_or_a_lamp(self):
        for words in ('high contrast', 'deep black shadows', 'subject picked out by cold light'):
            self.assertIn(words, FEAR_LOOK)
        for words in ('fog', 'practical', 'lamp', 'lantern', 'candle', 'night or dusk', 'natural light'):
            self.assertNotIn(words, FEAR_LOOK)
        prompt = self.prompt(DYATLOV[1])
        self.assertIn('high contrast, deep black shadows', prompt)

    def test_an_artwork_after_the_story_stamp_keeps_its_art_look(self):
        safe = fearcheck.scene_safe(MARY_CELESTE[20], MC_SCRIPT, MC_ERA, MC_REGION)[0]
        self.assertEqual(art_kind(safe), '')  # Without the era and region: read as a photo (the rehearsal's miss).
        self.assertEqual(art_kind(safe, MC_ERA, MC_REGION), 'painting')
        prompt = sentence_prompt(safe, style=FEAR_STYLE, genre='fear', era=MC_ERA, region=MC_REGION)
        self.assertIn(imagegen.ART_LOOKS['painting'], prompt)
        self.assertNotIn('RAW photo', prompt)
        self.assertEqual(picture_thing(safe, genre='fear', era=MC_ERA, region=MC_REGION),
                         'a painting of merchant captain at a chart table')

    def test_the_explainer_prompt_is_untouched(self):
        text = 'a man counting coins at a kitchen table'
        style = 'cinematic film still, moody low-key lighting, dark background'
        self.assertEqual(sentence_prompt(text, style=style, shot=2, lamp=False), f'{text}, {style}, {imagegen.LOOK}')
        self.assertEqual(sentence_prompt('a miser counting coins, lit by one candle', style=style, lamp=False),
                         f'a miser counting coins, lit by one candle, {style}, {imagegen.LOOK}')


class LampTests(unittest.TestCase):
    LIT = ['barrels and sacks stacked in a dim ship store room lit by one lantern',
           'rows of wooden barrels in the dark hold of a sailing ship, lantern light on the staves',
           "sailors' sea chests in a cramped ship forecastle, lit by a lamp",
           'an empty brass instrument box open on a cabin table, its velvet lining bare, lamplight']

    def test_a_lamp_that_only_lights_the_scene_is_found(self):
        for text in self.LIT:
            self.assertTrue(lit_by_lamp(text), text)
        for text in ('a ship lantern hanging in an empty wooden cabin', 'a ladder into the hold, one lantern at the bottom',
                     'a logbook on a table beside an unlit lamp', 'a frozen river at night'):
            self.assertFalse(lit_by_lamp(text), text)

    def test_one_lamp_lit_picture_per_video_the_others_get_another_light(self):
        painter, shared = Painter(), []
        paint_sentences(painter, self.LIT[:2], genre='fear', era=MC_ERA, region=MC_REGION, lamp_lit=shared)
        paint_sentences(painter, self.LIT[2:], genre='fear', era=MC_ERA, region=MC_REGION, lamp_lit=shared)
        prompts = [prompt for call in painter.calls for prompt in call]
        self.assertIn('lit by one lantern', prompts[0])
        for prompt in prompts[1:]:
            self.assertNotRegex(prompt, r'lantern|lamp')
            self.assertTrue(any(light in prompt for light in FEAR_LIGHTS['inside']), prompt)
        self.assertEqual(shared, [self.LIT[0]])
        alone = Painter()  # Without a shared list the limit is per call.
        paint_sentences(alone, self.LIT[2:], genre='fear', era=MC_ERA)
        self.assertIn('lit by a lamp', alone.calls[0][0])


class DaylightTests(unittest.TestCase):
    """The first told story had noon painted as night, a fire in a hearth the text calls cold, and a flag where none flew."""
    ERA, REGION = 'December 1900', 'Scotland'

    def asked(self, text, line='', when=''):
        scene = imagegen.fear_scene(imagegen.by_day(text, line, when, 1), self.ERA, self.REGION)
        return scene, imagegen.fear_prompt(scene, style='cinematic documentary still, low-key light', era=self.ERA, region=self.REGION, shot=1)

    def test_what_happens_by_day_is_painted_by_day(self):
        for text in ('December 1900, waves breaking against black rocks at the foot of a cliff', 'December 1900, a dark narrow corridor in an old house'):
            scene, prompt = self.asked(text, when='26 December 1900, noon')
            self.assertIn('daylight', scene)
            self.assertNotRegex(prompt, 'at night|low-key|black shadows')

    def test_a_night_stays_a_night(self):
        for text, line, when in (('December 1900, the empty lighthouse buildings', 'That night nobody lit the lamp.', ''),
                                 ('December 1900, sailors climbing out of a rowing boat', '', '26 December 1900, evening'),
                                 ("December 1900, a man's hand writing a letter by lamplight", '', '')):
            self.assertNotIn('daylight', self.asked(text, line, when)[0], text)

    def test_a_cold_hearth_has_no_fire_and_a_bare_pole_no_flag(self):
        self.assertIn(imagegen.COLD_HEARTH, self.asked('December 1900, an old stone fireplace, cold and empty')[0])
        self.assertNotIn(imagegen.COLD_HEARTH, self.asked('December 1900, a fire burning in a stone fireplace')[0])
        scene = self.asked('December 1900, an empty flagpole against a grey sky')[0]
        self.assertIn(imagegen.BARE_POLE, scene)
        self.assertNotIn('flag', scene)

    def test_people_and_lamps_are_of_their_time(self):
        self.assertIn('wool coats', self.asked('December 1900, men in a rowing boat close to sea cliffs')[0])
        self.assertIn('oil lamp', self.asked('December 1900, an old office desk with papers and a lamp')[0])
        now = imagegen.fear_scene('June 2004, men in a rowing boat close to sea cliffs', 'June 2004', self.REGION)
        self.assertNotIn('wool', now)
        suit = imagegen.period_dress('One airman in a 1943 flight suit seen from behind, walking up a tall dune')
        self.assertEqual(suit, f'One airman in {imagegen.FLYING_JACKET} seen from behind, walking up a tall dune')
        self.assertIn('leather flying jacket', self.asked('April 1943, an airman asleep under a wing')[0])
        for same in ("April 1943, a B-24 pilot's seat, empty", 'June 2004, a pilot on a runway', 'April 1943, an empty desert', 'April 1943, an airman in a heavy coat'):
            self.assertEqual(imagegen.period_dress(same), same)


class Painter:
    def __init__(self):
        self.calls = []

    def paint(self, prompts, **options):
        self.calls.append(list(prompts))
        return []


class WholeAskTests(unittest.TestCase):
    """Good paintings were thrown away because the checker was asked for "a photo of a block of stone" (25 December 2026)."""
    ERA, REGION = 'December 1900', 'Eilean Mor, Flannan Isles, Scotland'

    def ask(self, text):
        return imagegen.whole_ask(text, self.ERA, self.REGION)

    def test_it_says_everything_but_date_light_and_place_names(self):
        day = imagegen.by_day('December 1900, a big block of stone lying on a concrete path')
        self.assertNotEqual(day, 'December 1900, a big block of stone lying on a concrete path')
        self.assertEqual(self.ask(day), 'a photo of a big block of stone lying on a concrete path')
        self.assertEqual(self.ask('December 1900, the west side of Eilean Mor, high cliffs and white water'),
                         'a dark photo of the west side, high cliffs and white water')
        self.assertEqual(self.ask('December 1900, a clock'), '')  # Nothing more to ask than the thing itself.

    def test_a_painting_that_shows_its_whole_description_is_kept(self):
        class Matcher:
            def __init__(self, whole):
                self.whole = whole

            def logits(self, pictures, texts):
                return np.array([[self.whole if text.startswith('a dark photo of a big block of stone lying') else -9.0 for text in texts]
                                 for _ in pictures])

        class Brush:
            def __init__(self):
                self.painted = 0

            def paint(self, prompts, on_picture=None, **options):
                for position, _ in enumerate(prompts):
                    self.painted += 1
                    on_picture(position, Image.new('RGB', (64, 36), (90, 90, 90)))

        for whole, kept, painted in ((1.0, True, 1), (-9.0, False, 2)):
            brush, got = Brush(), {}
            report = imagegen.paint_sentences(brush, ['December 1900, a big block of stone lying on a concrete path'], genre='fear', era=self.ERA,
                                              region=self.REGION, matcher=Matcher(whole), keep=got.__setitem__)[0]
            self.assertEqual((bool(got), report['kept'], brush.painted), (kept, kept, painted))

    def test_a_face_that_looks_at_the_viewer_is_painted_again_from_behind(self):
        blank = Image.new('RGB', (64, 36), (90, 90, 90))
        self.assertFalse(imagegen.clear_face(blank))
        self.assertFalse(imagegen.clear_face('no picture'))

        class Matcher:
            def logits(self, pictures, texts):
                return np.full((len(pictures), len(texts)), -20.0)

        with mock.patch.object(imagegen, 'clear_face', lambda picture: True):
            faults = imagegen.picture_faults(Matcher(), [blank], ['December 1900, men in a rowing boat'], era=self.ERA, region=self.REGION)
        self.assertEqual(faults, ['a clear face'])
        self.assertIn('from behind', imagegen.FAULT_CURES['a clear face'])

    def test_a_picture_that_is_dark_all_over_is_a_fault_and_a_lamp_in_the_dark_is_not(self):
        night = Image.new('RGB', (64, 36), (18, 24, 34))
        lamp = night.copy()
        lamp.paste((210, 150, 70), (28, 12, 40, 24))
        self.assertEqual([imagegen.murky(picture) for picture in (night, lamp, Image.new('RGB', (64, 36), (90, 90, 90)), 'no picture')],
                         [True, False, False, False])

        class Matcher:
            def logits(self, pictures, texts):
                return np.full((len(pictures), len(texts)), -20.0)

        self.assertEqual(imagegen.picture_faults(Matcher(), [night, lamp], ['men in a rowing boat'] * 2, era=self.ERA, region=self.REGION),
                         ['too dark to see', ''])
        self.assertIn('too dark to see', imagegen.SOFT_FAULTS)
        self.assertIn('lit', imagegen.FAULT_CURES['too dark to see'])

    def test_a_picture_without_colour_is_painted_again_once_and_then_kept(self):
        # Black-and-white between coloured pictures looks like a real old photograph, which it is not.
        grey = Image.fromarray(np.dstack([np.tile(np.linspace(20, 220, 64, dtype=np.uint8), (36, 1))] * 3))
        blue = Image.fromarray(np.dstack([np.tile(np.linspace(20, 120, 64, dtype=np.uint8), (36, 1)) + shift for shift in (0, 10, 30)]).astype(np.uint8))
        flat = Image.new('RGB', (64, 36), (90, 90, 90))
        self.assertEqual([imagegen.colourless(picture) for picture in (grey, blue, flat, 'no picture')], [True, False, False, False])

        class Matcher:
            def logits(self, pictures, texts):
                return np.full((len(pictures), len(texts)), 3.0 if len(texts) == 1 else -20.0)

        self.assertEqual(imagegen.picture_faults(Matcher(), [grey, grey], ['a kitchen with pots', 'an old black-and-white photograph'],
                                                 era=self.ERA, region=self.REGION), ['no colour', ''])

        class Brush:
            def __init__(self):
                self.prompts = []

            def paint(self, prompts, on_picture=None, **options):
                self.prompts.append(list(prompts))
                for position, _ in enumerate(prompts):
                    on_picture(position, grey)

        brush, got = Brush(), {}
        report = imagegen.paint_sentences(brush, ['December 1900, old pots and pans hanging in a kitchen'], genre='fear', era=self.ERA,
                                          region=self.REGION, matcher=Matcher(), keep=got.__setitem__)[0]
        self.assertEqual(len(brush.prompts), 3)
        self.assertTrue(all('colour photograph' in prompts[0] for prompts in brush.prompts[1:]))
        self.assertTrue(got and report['kept'] and report['repainted'])

        class Lucky(Brush):
            def paint(self, prompts, on_picture=None, **options):
                self.prompts.append(list(prompts))
                on_picture(0, blue if len(self.prompts) == self.good else grey)

        for good, tries in ((2, 2), (3, 3)):  # It stops as soon as there is colour, and the third takes the second's place.
            brush, got = Lucky(), {}
            brush.good = good
            imagegen.paint_sentences(brush, ['December 1900, old pots and pans hanging in a kitchen'], genre='fear', era=self.ERA,
                                     region=self.REGION, matcher=Matcher(), keep=got.__setitem__)
            self.assertEqual((len(brush.prompts), got[0] is blue), (tries, True))


class ThingTests(unittest.TestCase):
    def thing(self, text, era=MC_ERA, region=MC_REGION):
        return picture_thing(text, genre='fear', era=era, region=region)

    def test_the_rehearsals_weak_things_are_read_right(self):
        cases = {
            'torn canvas sails half set on wooden masts, flapping in the wind': 'torn canvas sails',
            "sailors' sea chests, folded wool coats and boots in a cramped ship forecastle": "sailors' sea chests",
            'a wooden sailing ship stranded on a coral reef off a tropical coast at dusk, waves breaking':
                'wooden sailing ship stranded on a coral reef',
            'moonlight on a calm black Atlantic sea, a faint island outline': 'moonlight on a calm atlantic sea',
            'close view of two old wooden barrels side by side, one pale oak': 'wooden barrels',
            'a wooden brigantine leaving a busy 1870s New York harbour': 'wooden brigantine leaving a busy new york harbour',
            "1872, the Atlantic, a ship's logbook open on a captain's desk": "ship's logbook open",
        }
        for text, thing in cases.items():
            with self.subTest(text):
                self.assertEqual(self.thing(text, era='1872' if text.startswith('1872') else MC_ERA,
                                            region='the Atlantic' if text.startswith('1872') else MC_REGION),
                                 FEAR_ASK + thing)

    def test_dyatlov_things(self):
        cases = {1: 'torn canvas tent half-buried in snow', 3: 'line of footprints',
                 4: 'search party in fur coats and felt boots climbing a snowy slope', 15: 'helicopter flying low',
                 -1: 'university dormitory corridor'}
        for index, thing in cases.items():
            with self.subTest(DYATLOV[index]):
                self.assertEqual(self.thing(DYATLOV[index], DY_ERA, DY_REGION), FEAR_ASK + thing)

    def test_the_story_stamp_is_never_the_thing(self):
        for text in MARY_CELESTE + DYATLOV:
            thing = self.thing(text, *((DY_ERA, DY_REGION) if text.startswith(DY_ERA) else (MC_ERA, MC_REGION)))
            for word in ('december', 'february', '1872', '1959', 'azores', 'ural'):
                self.assertNotIn(word, thing.lower(), text)
            self.assertTrue(thing, text)

    def test_the_explainer_thing_is_untouched(self):
        self.assertEqual(picture_thing('a black bicorne hat on a wooden table lit by a single candle'),
                         'a photo of a bicorne hat')
        self.assertEqual(fear_thing_words(''), '')


if __name__ == '__main__':
    unittest.main()


class AnEraWithProse(unittest.TestCase):
    """30 December 2026, the Earhart video: the fact sheet's era was "1897 to 1939, disappearance in July 1937". Put whole in
    front of every description, it made the checker ask each painting for "a dark photo of a to": all 65 were thrown out and
    one photo stood on the screen for 66 seconds."""
    ERA = '1897 to 1939, disappearance in July 1937'
    REGION = 'United States, Toronto, and the central Pacific Ocean near Howland Island'

    def test_only_what_says_when_is_the_stamp(self):
        self.assertEqual(imagegen.era_stamp(self.ERA), '1897 to 1939')
        for plain in ('1943', 'December 1900', 'April 1943, World War II', 'the 1920s', 'after the war', ''):
            self.assertEqual(imagegen.era_stamp(plain), plain)

    def test_the_thing_is_the_scene_not_the_era(self):
        import fearcheck
        for scene, thing in (('Early 1920s, Toronto, a small red biplane diving steeply out of a darkening cloudy sky', 'red biplane'),
                             ('1890s, Kansas, an empty dirt road running through tall prairie grass toward a far horizon', 'dirt road'),
                             ('a closed cloth-bound scrapbook tied with ribbon on a wooden desk beside a burning oil lamp', 'scrapbook')):
            safe = fearcheck.scene_safe(scene, '', self.ERA, self.REGION)[0]
            self.assertNotIn('disappearance', safe)
            asked = imagegen.picture_thing(imagegen.fear_scene(safe, self.ERA, self.REGION), genre='fear', era=self.ERA, region=self.REGION)
            self.assertIn(thing, asked)
            self.assertNotRegex(asked, r'\bto\b|disappearance|1939')

    def test_a_scene_with_its_own_year_is_not_stamped_with_the_span(self):
        import fearcheck
        safe = fearcheck.scene_safe('Early 1920s, Toronto, two women in long coats seen from behind in a grass clearing', '', self.ERA, self.REGION)[0]
        self.assertTrue(safe.startswith('Early 1920s'), safe)
        self.assertNotIn('1897', safe)

    def test_a_story_of_one_year_is_stamped_as_before(self):
        import fearcheck
        safe = fearcheck.scene_safe('April 1943, a four-engine bomber lying on its belly in an empty stony desert', '', '1943', 'Libya')[0]
        self.assertTrue(safe.startswith('1943, Libya'), safe)
