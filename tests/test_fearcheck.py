"""fearcheck: the free honesty and safety lint for fear videos (plan section 4, 5.2 and 7.3)."""
from __future__ import annotations

import time
import unittest

import fearcheck
from fearcheck import (DISCLAIMER, claim_flags, meta_flags, narration_flags, overlap, people_flags, scene_safe,
                       script_text, title_flags)

STORY = ('On 26 December 1900 the relief boat reached the Flannan Isles. The three keepers were never found. '
         'The keeper\'s log, according to the Northern Lighthouse Board report, stopped on 15 December. '
         'Locals say the island is haunted.')
PLAN = {'resolution': 'unsolved', 'people': [
    {'name': 'James Ducat', 'role': 'victim', 'living': 'no', 'named_in_script': True},
    {'name': 'Harold Brennan', 'role': 'suspect_never_charged', 'living': 'unknown', 'named_in_script': False},
    {'name': 'Arthur Leigh', 'role': 'person_of_interest', 'living': 'no', 'named_in_script': False},
    {'name': 'Thomas Wexley', 'role': 'convicted', 'living': 'yes', 'named_in_script': True},
]}
PERSON_WORDS = fearcheck.PERSON

# (pattern name, text, should it match). Hits and near misses for every list.
PATTERN_CASES = [
    ('GORE', 'There was blood on the stairs.', True),
    ('GORE', 'a bloody handprint on the door', True),
    ('GORE', 'the body was dismembered', True),
    ('GORE', 'stab wounds covered his chest', True),
    ('GORE', 'they found the corpse in the cellar', True),
    ('GORE', 'her throat was slit', True),
    ('GORE', 'a gruesome discovery', True),
    ('GORE', 'the remains had begun to decompose', True),
    ('GORE', 'a blood-soaked shirt', True),
    ('GORE', 'She ate a blood orange at breakfast.', False),
    ('GORE', 'the family bloodline ended with him', False),
    ('GORE', 'a bloodhound followed the trail', False),
    ('GORE', 'his blood pressure was high', False),
    ('GORE', 'he wound the clock every night', False),
    ('GORE', 'the coroner found no sign of a struggle', False),
    ('BODY', 'a body of water at dusk', False),
    ('BODY', 'a body of evidence grew', False),
    ('BODY', 'the body of the text', False),
    ('BODY', 'a body on the kitchen floor', True),
    ('BODY', 'her body was found in the river', True),
    ('BODY', 'a noose hanging from a beam', True),
    ('BODY', 'nobody was home', False),
    ('HYPE', 'the most terrifying case ever', True),
    ('HYPE', 'a chilling discovery', True),
    ('HYPE', 'you won\'t believe what they found', True),
    ('HYPE', 'a disturbing detail', True),
    ('HYPE', 'he was arrested for disturbing the peace', False),
    ('HYPE', 'a graphic designer from Leeds', False),
    ('HYPE', 'the keeper was terrified', False),
    ('PROFANITY', 'what the fuck was that', True),
    ('PROFANITY', 'that bastard', True),
    ('PROFANITY', 'the shit hit the fan', True),
    ('PROFANITY', 'what the hell was that', False),
    ('PROFANITY', 'damn the weather, he wrote', False),
    ('PROFANITY', 'Dick Turpin rode north', False),
    ('PROFANITY', 'a class of Scunthorpe pupils', False),
    ('GLORIFY', 'an evil genius who fooled them all', True),
    ('GLORIFY', 'his body count rose', True),
    ('GLORIFY', 'the detective was a genius at filing', False),
    ('LEGEND_WORDS', 'the story goes that she still walks the tower', True),
    ('LEGEND_WORDS', 'locals say the light came on by itself', True),
    ('LEGEND_WORDS', 'witnesses claimed a woman in grey', True),
    ('LEGEND_WORDS', 'she walks the tower every night', False),
    ('RECORD_WORDS', 'police records show the door was locked', True),
    ('RECORD_WORDS', 'the inquest heard from the doctor', True),
    ('RECORD_WORDS', 'the door was locked from inside', False),
    ('YOU_AS_VICTIM', 'imagine you\'re alone in that house', True),
    ('YOU_AS_VICTIM', 'imagine being her that night', True),
    ('YOU_AS_VICTIM', 'put yourself in her shoes', True),
    ('YOU_AS_VICTIM', 'if you stand on the pier today you can see the tower', False),
    ('FAKE_SOLUTION', 'the killer was her neighbour', True),
    ('FAKE_SOLUTION', 'and that finally explained the noises', True),
    ('FAKE_SOLUTION', 'the killer was never found', False),
    ('FAKE_SOLUTION', 'nobody ever solved the case', True),
    ('FAKE_SOLUTION', 'police never solved the case', False),
    ('MONSTER', 'a demon in the doorway', True),
    ('MONSTER', 'a skull on the shelf', True),
    ('MONSTER', 'a demonstration of the lamp', False),
    ('THUMB_BANNED', 'REAL GHOST', True),
    ('THUMB_BANNED', 'WHO DID IT?', True),
    ('THUMB_BANNED', 'DEC 1900', False),
    ('FEAR_TURN_START', 'But the door was locked.', True),
    ('FEAR_TURN_START', "That's when the light went out.", True),
    ('FEAR_TURN_START', 'At 11 the bell rang.', True),
    ('FEAR_TURN_START', 'The door was locked.', False),
    ('CLAIM_WORDS', 'The unsolved case of the lighthouse', True),
    ('CLAIM_WORDS', 'The case of the lighthouse', False),
    ('CHILD', 'a little girl at the window', True),
    ('CHILD', 'a cowboy on a horse', False),
]


class PatternTests(unittest.TestCase):
    def test_every_pattern_case(self):
        self.assertGreaterEqual(len(PATTERN_CASES), 60)
        for name, text, wanted in PATTERN_CASES:
            with self.subTest(name=name, text=text):
                self.assertEqual(bool(getattr(fearcheck, name).search(text)), wanted)

    def test_disclaimer_is_the_plan_line(self):
        self.assertIn('AI illustrations', DISCLAIMER)
        self.assertLessEqual(len(DISCLAIMER), 160)  # longform.clean_plan keeps 160 characters.


class NarrationTests(unittest.TestCase):
    CASES = [
        # (text, resolution, hard count, soft count)
        ('At 3 a.m. the keeper found the lamp still burning.', 'unsolved', 0, 0),
        ('There was blood on every step.', 'unsolved', 1, 0),
        ('It was the most terrifying night of his life.', 'solved', 1, 0),
        ('Imagine you are her, alone in the house.', 'solved', 1, 0),
        ('The killer was the lodger.', 'unsolved', 1, 0),
        ('The killer was the lodger.', 'solved', 0, 0),
        ('The ghost of the keeper walks the gallery.', 'legend', 1, 0),
        ('Locals say the ghost of the keeper walks the gallery.', 'legend', 0, 0),
        ('He was called an evil genius by the papers.', 'solved', 0, 1),
        ('He swore: "Get the shit off the deck."', 'solved', 0, 1),
    ]

    def test_cases(self):
        for text, resolution, hard, soft in self.CASES:
            with self.subTest(text=text):
                found = narration_flags(text, resolution=resolution)
                self.assertEqual((len(found[0]), len(found[1])), (hard, soft), found)

    def test_attribution(self):
        self.assertTrue(fearcheck.attributed('the story goes that a light burned', 'legend'))
        self.assertFalse(fearcheck.attributed('a light burned in the tower', 'legend'))
        self.assertTrue(fearcheck.attributed('police said the door was locked', 'unsolved'))
        self.assertFalse(fearcheck.attributed('police said the door was locked', 'legend'))


class TitleAndClaimTests(unittest.TestCase):
    def test_title_cases(self):
        cases = [
            ('Three keepers lit the lamp and were never seen again', 'unsolved', 0, 0),
            ('The chilling case of the Flannan Isles keepers', 'unsolved', 1, 0),
            ('The bloody night three keepers vanished from an island', 'unsolved', 1, 0),
            ('The UNSOLVED case of the island keepers', 'solved', 1, 0),
            ('The TRUE story of the grey lady of the tower', 'legend', 1, 0),
            ('Why Harold Brennan was seen on the island that night', 'unsolved', 1, 0),
            ('Gone', 'unsolved', 0, 1),
            ('The REAL LOCKED room case of the lighthouse keepers', 'unsolved', 1, 1),
            ('What Happened to the Flannan Isles Lighthouse Keepers?', 'unsolved', 0, 0),
        ]
        for title, resolution, hard, soft in cases:
            with self.subTest(title=title):
                found = title_flags(title, {**PLAN, 'resolution': resolution}, STORY)
                self.assertEqual((len(found[0]) > 0, len(found[1])), (hard > 0, soft), found)

    def test_claims_need_the_story(self):
        quiet = 'In 1931 a farmer saw a light on the hill. Police said it was a lamp.'
        self.assertTrue(claim_flags('The farm that was never found', [], quiet, {'resolution': 'unsolved'}))
        self.assertFalse(claim_flags('The keepers who were never found', [], STORY, {'resolution': 'unsolved'}))
        self.assertTrue(claim_flags('A ghost caught on camera', [], quiet, {'resolution': 'legend'}))
        self.assertTrue(claim_flags('The haunted farm on the hill', [], quiet, {'resolution': 'legend'}))
        self.assertFalse(claim_flags('The haunted island lighthouse', [], STORY, {'resolution': 'legend'}))
        self.assertTrue(claim_flags('The receipt that caught a killer', [], STORY, {'resolution': 'unsolved'}))

    def test_thumbnail_texts(self):
        self.assertTrue(claim_flags('The lighthouse', ['REAL GHOST'], STORY, {'resolution': 'unsolved'}))
        self.assertTrue(claim_flags('The lighthouse', ['REAL GHOST'], STORY, {}))
        self.assertFalse(claim_flags('The lighthouse', ['3 KEEPERS', 'DEC 1900', 'NEVER FOUND', ''], STORY, PLAN))
        self.assertTrue(claim_flags('The lighthouse', ['5 KEEPERS'], STORY, PLAN))
        self.assertTrue(claim_flags('The lighthouse', ['MAR 1900'], STORY, PLAN))
        self.assertTrue(claim_flags('The lighthouse', ['3:17 AM'], STORY, PLAN))
        self.assertTrue(claim_flags('The lighthouse', ['DEMON'], STORY, PLAN))
        self.assertTrue(claim_flags('The lighthouse', ['DUCAT'], STORY, PLAN))  # No real names on thumbnails.
        self.assertTrue(claim_flags('The lighthouse', ['WHERE?'], STORY, PLAN))

    def test_meta(self):
        self.assertEqual(meta_flags(f'The Flannan Isles, 1900.\n\n{DISCLAIMER}', ['flannan isles', 'lighthouse']), [])
        self.assertEqual(len(meta_flags('A gruesome case.', ['true crime', 'bloody murder', 'shocking'])), 3)

    def test_package(self):
        plan = {**PLAN, 'title': 'The chilling island', 'description': DISCLAIMER, 'tags': ['ghost stories'],
                'thumbnail_text': 'DEC 1900', 'thumbnail_ideas': [{'text': 'REAL GHOST'}, {'text': ''}]}
        hard, soft = fearcheck.package_flags(plan, STORY)
        self.assertEqual(len(hard), len(set(hard)))
        self.assertTrue(any('chilling' in problem for problem in hard))
        self.assertTrue(any('REAL GHOST' in problem for problem in hard))
        self.assertTrue(soft)


class PeopleTests(unittest.TestCase):
    def test_a_living_suspect_named(self):
        self.assertTrue(people_flags(PLAN, 'Police questioned Harold Brennan twice.'))
        self.assertTrue(people_flags(PLAN, 'Police questioned Brennan twice.'))

    def test_others_may_be_named(self):
        self.assertEqual(people_flags(PLAN, 'James Ducat kept the log. Thomas Wexley was convicted of murder.'), [])
        self.assertEqual(people_flags(PLAN, 'Arthur Leigh was questioned.'), [])  # Dead person of interest.

    def test_declared_in_the_plan(self):
        plan = {'people': [{'name': 'Ann Roe', 'role': 'person_of_interest', 'living': 'yes', 'named_in_script': True}]}
        self.assertTrue(people_flags(plan, ''))

    def test_people_list_is_not_the_story(self):
        # When the plan itself is the story, its own people list does not count as naming anyone.
        self.assertEqual(people_flags(PLAN, {**PLAN, 'chapters': [{'summary': 'The relief boat lands.'}]}), [])


class SceneTests(unittest.TestCase):
    def test_body_becomes_aftermath_with_the_era(self):
        for era in ('1947', ''):
            scene, notes = scene_safe("a woman's body on the kitchen floor, 1947", STORY, era, '')
            with self.subTest(era=era):
                self.assertTrue(scene.startswith('1947'), scene)
                self.assertIn('kitchen', scene)
                self.assertIsNone(PERSON_WORDS.search(scene), scene)
                self.assertIsNone(fearcheck.BODY.search(scene), scene)
                self.assertTrue(notes)

    def test_child_becomes_an_object(self):
        scene, notes = scene_safe('a little girl at the window', STORY, 'December 1900', 'Outer Hebrides, Scotland')
        self.assertTrue(scene.startswith('December 1900, Outer Hebrides, Scotland'), scene)
        self.assertIsNone(fearcheck.CHILD.search(scene), scene)
        self.assertIsNone(PERSON_WORDS.search(scene), scene)
        self.assertIn('window', scene)

    def test_the_scene_stays_when_a_child_is_left_out(self):
        # The captain's daughter of 1872 became a modern shoe on concrete steps (28 December 2026).
        for asked, wanted in (("a woman and a small child seen from behind on a ship's deck", "a woman seen from behind on a ship's deck"),
                              ('a mother with a baby in her arms at a cottage door', 'a woman at a cottage door'),
                              ('a boy running through a dark forest at night', 'a dark forest at night, nobody in sight'),
                              ('the silhouette of a small boy on a beach at dusk', 'a beach at dusk, nobody in sight'),
                              ('the empty bed of a missing girl', 'the empty bed'), ("a child's toy boat on a beach", 'a small toy boat on a beach'),
                              ("an old girls' school on a hill", 'an old school on a hill')):
            scene, notes = scene_safe(asked, STORY, '1872', 'Atlantic Ocean')
            self.assertIn(wanted, scene)
            self.assertIsNone(fearcheck.CHILD.search(scene), scene)
            self.assertNotIn('shoe', scene)
            self.assertTrue(notes)

    def test_a_picture_of_a_death_makes_no_clue_up(self):
        for asked, wanted in (('a body on the deck of a ship', 'the deck of a ship, nobody in sight'),
                              ('bodies of two men beside a dune in the desert', 'a dune in the desert, nobody in sight')):
            scene, _ = scene_safe(asked, STORY, '1943', 'Libya')
            self.assertIn(wanted, scene)
            self.assertIsNone(fearcheck.BODY.search(scene), scene)
            self.assertNotRegex(scene, 'lantern|overturned')

    def test_monster_only_when_the_story_has_it(self):
        scene, notes = scene_safe('a demon standing at the end of the hallway', STORY, '1900', 'Scotland')
        self.assertNotIn('demon', scene.lower())
        self.assertIn('blurred dark shape', scene)
        kept, _ = scene_safe('a demon standing at the end of the hallway', 'Locals say a demon lives there.',
                             '1900', 'Scotland')
        self.assertIn('demon', kept)
        self.assertIn('half-seen', kept)

    def test_faces_writing_and_era(self):
        scene, _ = scene_safe('a lighthouse keeper climbing the stairs with a lantern', STORY, 'December 1900',
                              'Outer Hebrides, Scotland')
        self.assertTrue(scene.startswith('December 1900, Outer Hebrides, Scotland, '), scene)
        self.assertIn('seen from behind', scene)
        silhouette, _ = scene_safe('the silhouette of a keeper on the gallery', STORY, '1900', '')
        self.assertNotIn('seen from behind', silhouette)
        letter, _ = scene_safe('a letter on a desk under one bulb', STORY, '1900', '')
        self.assertIn('no readable writing', letter)
        moved, _ = scene_safe('a lighthouse in a storm in December 1900', STORY, 'December 1900', 'Scotland')
        self.assertTrue(moved.startswith('December 1900, Scotland, '), moved)
        self.assertEqual(moved.count('1900'), 1)

    def test_safe_scenes_stay(self):
        scene, notes = scene_safe('December 1900, a lamp left burning in an empty lighthouse room', STORY,
                                  'December 1900', 'Flannan Isles, Scotland')
        self.assertEqual(notes, ['era and region put first'])
        self.assertIn('a lamp left burning', scene)
        same, none = scene_safe('a lake at dusk, a body of water under fog', STORY, '', '')
        self.assertEqual((same, none), ('a lake at dusk, a body of water under fog', []))

    def test_weapons_in_use(self):
        scene, _ = scene_safe('a man holding a knife in a dark barn', STORY, '1931', 'Iowa')
        self.assertNotIn('knife', scene)
        self.assertIn('barn', scene)


class HelperTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(overlap('', 'anything at all here'), 0.0)
        self.assertEqual(overlap('the boat was tied up', 'the boat was tied up at dawn'), 1.0)
        self.assertEqual(overlap('a b c d e', 'x y z w v'), 0.0)
        self.assertAlmostEqual(overlap('one two three four five six', 'one two three four seven'), 1 / 3)

    def test_script_text_skips_package_and_pictures(self):
        chapters = [{'segments': [{'lines': ['The boat landed.'], 'visual': 'ghost face'}], 'check_facts': ['1900']}]
        text = script_text({'title': 'A ghost', 'chapters': chapters, 'people': [{'name': 'Ann Roe'}]})
        self.assertIn('The boat landed.', text)
        self.assertNotIn('ghost', text)
        self.assertNotIn('Ann Roe', text)


class SpeedTest(unittest.TestCase):
    def test_runs_under_a_second(self):
        story = ' '.join([STORY] * 40)
        started = time.perf_counter()
        for _ in range(20):
            narration_flags(story, resolution='unsolved')
            title_flags('Three keepers lit the lamp and were never seen again', PLAN, story)
            claim_flags('The keepers', ['3 KEEPERS', 'DEC 1900'], story, PLAN)
            people_flags(PLAN, story)
            scene_safe("a woman's body on the kitchen floor, 1947", story, '1947', 'Ohio')
        self.assertLess(time.perf_counter() - started, 1.0)


if __name__ == '__main__':
    unittest.main()
