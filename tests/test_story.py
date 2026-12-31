"""The story engine's own parts (youtuber/story.py): the owner's words, the fact sheet, the plan, the free checks, the repair,
the pauses, and the way from a story to the chapters the voice and the pictures expect. No Claude, no network, no GPU."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import longform
from test_story_fixture import CASE, FACTS, FakeTeller, LAST_DETAIL, NAME, PLAN, SCENES
from youtuber import story

PROMPT = Path(__file__).resolve().parents[1] / 'docs' / 'STORY_PROMPT.md'


def sheet() -> dict:
    return story.clean_facts(FACTS, CASE, NAME)[0]


def plan(**changes) -> dict:
    return story.clean_plan({**deepcopy(PLAN), **changes}, sheet(), 1100)


def whys(line: str, scene: int = 1, **options) -> list[str]:
    """What the free checks say about one line put into the good story."""
    scenes = list(SCENES)
    scenes[scene - 1] = f'{line} {scenes[scene - 1]}' if options.pop('first', False) else f'{scenes[scene - 1]} {line}'
    script = story.Script(scenes)
    said = story.split(line)
    return [row['why'] for row in story.faults(script.rows, plan(), sheet(), name=NAME, **options) if script.rows[row['line']][1] in said]


class OwnersWordsTests(unittest.TestCase):
    def test_the_five_steps_are_the_owners_word_for_word(self):
        told = PROMPT.read_text(encoding='utf-8')
        for number, text in story.STEPS.items():
            self.assertIn(text, told, f'Step {number}')

    def test_setup_without_a_voice_sample_asks_for_none(self):
        with patch.object(story, 'SAMPLE_FILE', Path('no such file')):
            self.assertEqual(story.voice_sample(), '')
            text = story.setup()
        self.assertNotIn('[PASTE', text)
        self.assertNotIn('voice sample', text)
        self.assertIn("any YouTuber's catchphrases, intro or wording.", text)

    def test_setup_with_a_voice_sample_carries_it(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, 'voice_sample.txt')
            file.write_text('So my uncle had this old van. ' * 40, encoding='utf-8')
            with patch.object(story, 'SAMPLE_FILE', file):
                self.assertIn('So my uncle had this old van.', story.setup())
            file.write_text('Too short.', encoding='utf-8')
            with patch.object(story, 'SAMPLE_FILE', file):
                self.assertEqual(story.voice_sample(), '')

    def test_the_two_switches(self):
        # Not set: the story is told this way, and nobody is waited for (the owner's word of 28 December 2026).
        for value, on, waits in (('', True, False), ('1', True, True), ('0', False, False), ('off', False, False)):
            with patch.dict(os.environ, {'STORY_MODE': value, 'STORY_APPROVAL': value}):
                self.assertEqual((story.enabled(), story.waits()), (on, waits))


class NumbersAndNamesTests(unittest.TestCase):
    def test_numbers_said_in_words_are_the_figures_of_the_sheet(self):
        known = story.known_numbers('15 December 1900, 10:30, 1905, 160 steps, 43 years, 3,400 men, 1948')
        for said in ('the fifteenth', 'nineteen hundred', 'ten thirty', 'nineteen oh five', 'a hundred and sixty', 'one hundred and sixty steps',
                     'forty-three', 'three thousand four hundred', 'nineteen forty-eight', 'two of them', 'the first one'):
            self.assertEqual(story.new_numbers(said, known), [], said)

    def test_a_number_the_sheet_does_not_have_is_found(self):
        known = story.known_numbers('15 December 1900, three men')
        for said, value in (('the sixteenth', '16'), ('forty steps', '40'), ('in 1901', '1901'), ('five men', '5'), ('a hundred and seventy steps', '170')):
            self.assertEqual(story.new_numbers(said, known), [value], said)

    def test_names(self):
        known = story.word_set('Joseph Moore sailed to Scotland in December.')
        self.assertEqual(story.new_names('Then Moore waited for a Scottish boat in December.', known), [])
        self.assertEqual(story.new_names('He met William there. When he left, Peter Ross waved.', known), ['William', 'Peter', 'Ross'])


class FactSheetTests(unittest.TestCase):
    def test_lines_the_sources_do_not_hold_are_dropped(self):
        made, dropped = story.clean_facts(FACTS, CASE, NAME)
        text = story.sheet_text(made)
        self.assertNotIn('1901', text)
        self.assertNotIn('William Ross', text)
        self.assertNotIn('God rest them', text)
        self.assertEqual(len(dropped), 3)
        self.assertIn('- DISPUTED: A chair lay overturned', text)
        self.assertIn('"A dreadful accident has happened at Flannans." - Captain Harvie', text)

    def test_nobody_of_1900_is_alive_so_every_name_may_be_said(self):
        self.assertNotIn('do not say this name', story.sheet_text(sheet()))

    def test_a_living_suspect_is_marked_and_may_not_be_named(self):
        recent = {**deepcopy(FACTS), 'timeline': [{'when': '1999', 'text': f'Event {word}.', 'status': 'SURE'} for word in ('here', 'there', 'after')],
                  'era': '1999', 'people': [{'name': 'Karl Berg', 'text': 'He was questioned.', 'status': 'SURE', 'role': 'suspect_never_charged', 'living': 'unknown'}]}
        made, _ = story.clean_facts(recent, 'In 1999 Karl Berg was questioned.', 'Case')
        self.assertIn('Karl Berg (do not say this name)', story.sheet_text(made))
        script = story.Script(['Somebody said Karl Berg was there.'] * 7)
        self.assertIn('the name Karl Berg may not be said', [row['why'] for row in story.faults(script.rows, plan(), made)])

    def test_a_sheet_with_nothing_the_sources_hold_is_refused(self):
        with self.assertRaises(ValueError):
            story.clean_facts(FACTS, 'A story about something else.', 'Else')


class PlanTests(unittest.TestCase):
    def test_the_two_biggest_scenes_get_about_forty_percent(self):
        made = plan(scenes=[{**scene, 'words': 150} for scene in PLAN['scenes']])
        big = sum(scene['words'] for scene in made['scenes'] if scene['big'])
        self.assertAlmostEqual(big / made['total'], 0.40, delta=0.03)
        self.assertAlmostEqual(made['total'], 1100, delta=30)

    def test_the_opening_is_two_sentences_and_the_theories_are_few_and_short(self):
        made = plan(opening='One came. Two came. Three came.', theories=[{'theory': f'Theory {word}', 'words': 90} for word in ('one', 'two', 'three')])
        self.assertEqual(made['opening'], 'One came. Two came.')
        self.assertEqual(len(made['theories']), 2)
        self.assertLess(sum(row['words'] for row in made['theories']), 150)

    def problems(self, **changes) -> str:
        return '; '.join(story.plan_problems(plan(**changes), sheet(), NAME))

    def test_a_good_plan_has_no_problems(self):
        self.assertEqual(self.problems(), '')

    def test_what_code_can_see_is_wrong(self):
        scenes = deepcopy(PLAN['scenes'])
        self.assertIn('one person', self.problems(person={'name': 'Joseph Moore and Jim Harvie'}))
        self.assertIn('6-8 are needed', self.problems(scenes=scenes[:5]))
        self.assertIn('goes back in time', self.problems(scenes=[*scenes[:5], {**scenes[5], 'at': '1900-12-01'}, scenes[6]]))
        self.assertIn('opening gives away the last detail', self.problems(opening=LAST_DETAIL))
        self.assertIn('scene 4 already tells the last detail', self.problems(scenes=[*scenes[:3], {**scenes[3], 'what': LAST_DETAIL}, *scenes[4:]]))
        self.assertIn('which is held back until scene 5', self.problems(
            scenes=[scenes[0], {**scenes[1], 'what': 'The three keepers have disappeared from the island.'}, *scenes[2:]]))
        self.assertIn('not on the fact sheet', self.problems(opening='In 1931 Moore opened the door.'))

    def test_the_card_has_the_whole_plan_in_plain_words(self):
        card = story.plan_card(plan(), NAME)
        self.assertEqual([scene['number'] for scene in card['scenes']], list(range(1, 8)))
        self.assertIn('Until scene 5', card['held_back'][0])


class FaultTests(unittest.TestCase):
    def assertFault(self, words: str, line: str, scene: int = 1, **options):
        self.assertTrue(any(words in why for why in whys(line, scene, **options)), (line, whys(line, scene, **options)))

    def test_the_never_list(self):
        for line, words in (('Remember this for later on tonight.', 'remember this'), ('Now keep that in mind, because it matters.', 'keep that in mind'),
                            ("We'll come back to that in a moment.", 'come back'), ('The answer was simple enough for them.', 'was simple'),
                            ("But here's the thing about that rock.", "here's the thing"), ('Little did they know the sea was rising.', 'little did they know'),
                            ('What happened next is hard to say.', 'what happened next'), ("Here's what we know about the men.", 'what we know'),
                            ('According to the log it was calm.', 'a source'), ('Historians still argue about the box.', 'a source'),
                            ('Records show that the light was out.', 'a source'), ('Please subscribe for more of these.', 'subscribe'),
                            ('In conclusion, the sea took them.', 'a summary')):
            self.assertFault(words, line)

    def test_plain_words_near_the_list_are_let_through(self):
        for line in ('He must have tried to remember the last thing they said.', 'The report in his pocket was wet.', 'He probably knew it then.',
                     'A simple coat hung there, probably his.'):
            self.assertEqual(whys(line), [], line)

    def test_a_question_that_opens_a_section(self):
        self.assertFault('question', 'So why did nobody come down?', 3)
        self.assertFault('question', 'Where were the three men?', 4, first=True)
        self.assertEqual([why for why in whys('He called out, was anybody there?', 3) if 'question' in why], [])

    def test_facts_nobody_has_checked(self):
        self.assertFault('the number 1931', 'It happened again in 1931, they say.')
        self.assertFault('the name Hamish', 'He waved to Hamish on the shore.')
        self.assertFault('the quote', 'He said "I will never go back there" and sat down.')

    def test_a_feeling_told_as_a_fact(self):
        self.assertFault('a guess told as a fact', 'He felt a cold fear in his chest.')
        self.assertEqual(whys('He must have felt cold up there.'), [])

    def test_nothing_is_told_early(self):
        self.assertFault('gives away the last detail', "McArthur's oilskins were on their peg, he was in his shirt sleeves in the storm.", 3)
        self.assertFault('held back until scene 5', 'The three keepers had disappeared from the island.', 2)

    def test_repeats_and_rhythm(self):
        self.assertFault('already said in line', 'Nobody came down.' + ' ' + SCENES[2].split('. ')[0] + '.', 4)
        self.assertFault('third short sentence', 'He stopped. It was cold. Nobody moved.', 3)
        self.assertFault('starts with "the"', 'The wind dropped a little then. The birds kept on going round it.', 3)
        self.assertFault('an earlier video', 'The wind went on and on around the tower.', copied=['The wind went on and on around the tower.'])


    def test_what_the_first_review_got_past_the_checks(self):
        for line in ('Lindqvist walked over to the window and looked out.', 'Angus had told him about the storm the night before.'):
            self.assertFault('the name', line, 3)
        for line in ('His heart was pounding.', 'A chill ran down his spine.', 'He knew something was wrong.', 'He was frightened.',
                     'Moore missed his wife.', 'He loved that house.'):
            self.assertFault('a guess told as a fact', line, 3)
        for line in ('The official report does not mention it.', 'A newspaper of the time wrote that the men had drowned.',
                     'An investigation later concluded a wave took them.', 'One author later wrote a poem about it.',
                     'The logbook records that the wind dropped.'):
            self.assertFault('a source', line, 7)
        for line in ("And that's when everything changed.", 'Nothing could have prepared him for what he saw.', 'The strangest part was the clock.'):
            self.assertFault('filler', line, 3)
        for line in ('The three men on that rock were already dead.', 'None of the keepers was ever seen again.', 'All three men had vanished eleven days before.',
                     'The sea had already taken all three of them.'):
            self.assertFault('how the story ends', line, 2)
        self.assertFault('third short sentence', 'He walked up to the gate. The gate was shut quite tight. Moore looked at the wall.', 1)

    def test_ordinary_first_words_are_no_names(self):
        for line in ('Dinner was over by then, probably, and the plates were washed.', 'Everything stopped for a while after that, even the birds.',
                     'Standing had been hard work on that deck.', 'His hands turned the key slowly and it gave.'):
            self.assertEqual(whys(line, 5), [], line)

    def test_a_name_no_source_has_does_not_stay_on_the_sheet_by_standing_first(self):
        facts = deepcopy(FACTS)
        facts['people'].append({'name': 'Lindqvist', 'text': 'The cook.', 'status': 'SURE', 'role': 'witness', 'living': 'no'})
        facts['senses'].append({'text': 'Angus had lit a lantern on the pier.', 'status': 'SURE'})
        made, dropped = story.clean_facts(facts, CASE, NAME)
        text = story.sheet_text(made)
        self.assertNotIn('Lindqvist', text)
        self.assertNotIn('Angus', text)
        self.assertEqual(len(dropped), 5)

    def test_the_story_must_end_on_its_last_detail_and_stop_there(self):
        def found(scenes):
            return [(row['kind'], row['hard']) for row in story.faults(story.Script(scenes).rows, plan(), sheet(), name=NAME)]
        self.assertIn(('ending', True), found([*SCENES[:6], SCENES[6].split(story.PAUSE)[0]]))
        tail = (' When you think about all of this you see how the sea can take anybody at any time. It makes you wonder about those men and '
                'their families. Nobody ever got an answer to it. And the lighthouse still stands there today, up on that rock.')
        self.assertEqual(found([*SCENES[:6], SCENES[6] + tail]).count(('tail', True)), 2)


class SettleTests(unittest.TestCase):
    """After the one paid repair nothing false may only be a note: it is put right for free, or the video is not voiced."""

    def settle(self, scenes, draft=SCENES):
        check = lambda rows: story.faults(rows, plan(), sheet(), name=NAME, sources=CASE)
        rows, notes, wrong = story.settle(story.Script(scenes).rows, plan(), list(draft), check)
        return ' '.join(row[1] for row in rows), notes, wrong

    def test_what_was_added_goes_and_what_was_changed_comes_back(self):
        changed = SCENES[3].replace('It had stopped.', 'It had stopped. There was a letter from Peter Lindqvist on the table.')
        changed = changed.replace('The beds were unmade, with the blankets', 'The forty beds were unmade, with the blankets')
        text, notes, wrong = self.settle([*SCENES[:3], changed, *SCENES[4:]])
        self.assertEqual(wrong, [])
        self.assertNotIn('Lindqvist', text)
        self.assertNotIn('forty beds', text)
        self.assertIn('The beds were unmade, with the blankets', text)
        self.assertEqual(len(notes), 2)

    def test_a_feeling_becomes_a_guess(self):
        text, _, wrong = self.settle([*SCENES[:2], SCENES[2] + ' He knew something was wrong in that house. His heart was pounding.', *SCENES[3:]])
        self.assertIn('He probably knew something was wrong', text)
        self.assertIn('His heart was probably pounding', text)
        self.assertEqual(wrong, [])

    def test_a_held_moment_that_is_false_brings_its_first_version_back(self):
        bad = SCENES[3].replace('The grate was full of cold ashes.', 'The grate held a letter signed by Peter Lindqvist.')
        text, _, wrong = self.settle([*SCENES[:3], bad, *SCENES[4:]])
        self.assertEqual(wrong, [])
        self.assertIn('The grate was full of cold ashes.', text)

    def test_what_nothing_can_mend_is_reported_and_not_passed_over(self):
        bad = SCENES[3].replace('The grate was full of cold ashes.', 'The grate held a letter signed by Peter Lindqvist.')
        scenes = [*SCENES[:3], bad, *SCENES[4:]]
        self.assertTrue(self.settle(scenes, scenes)[2])

    def test_a_lost_ending_comes_back_and_a_tail_goes(self):
        text, _, wrong = self.settle([*SCENES[:6], SCENES[6].split(story.PAUSE)[0]])
        self.assertEqual(wrong, [])
        self.assertTrue(text.endswith('He must have run out into that storm in his shirt sleeves.'))
        tail = ' So that was all of it, more or less. The sea can take anybody at any time out there. The light still stands today on its rock.'
        text, _, wrong = self.settle([*SCENES[:6], SCENES[6] + tail])
        self.assertNotIn('still stands today', text)


class PauseTests(unittest.TestCase):
    def test_marks_are_at_most_four_and_one_stands_before_the_last_detail(self):
        scenes = [f'{story.PAUSE} {text.replace(story.PAUSE, "")} {story.PAUSE}' for text in SCENES]
        script = story.Script(scenes)
        story.hold_marks(script, plan())
        text = ' '.join(script.scenes())
        self.assertEqual(text.count(story.PAUSE), story.MAX_PAUSES)
        self.assertIn(f"{story.PAUSE} McArthur's oilskins were still hanging", text)
        self.assertFalse(text.startswith(story.PAUSE))

    def test_a_script_without_marks_gets_the_one_before_the_last_detail(self):
        script = story.Script([story.plain(text) for text in SCENES])
        story.hold_marks(script, plan())
        self.assertEqual(sum(row[2] for row in script.rows), 1)
        self.assertIn(f"{story.PAUSE} McArthur's oilskins", script.scenes()[-1])

    def test_a_scene_comes_back_as_it_was(self):
        self.assertEqual(story.Script(SCENES).scenes(), [' '.join(text.split()) for text in SCENES])


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.script = story.Script([f'{SCENES[0]} He stopped. It was cold. Nobody moved.', *SCENES[1:]])
        self.check = lambda rows: story.faults(rows, plan(), sheet(), name=NAME)
        self.lines = [row[1] for row in self.script.rows]
        self.at = self.lines.index('Nobody moved.')

    def test_two_lines_joined_are_one_change(self):
        answer = {'lines': [{'line': self.at, 'text': 'The air was cold and nobody moved.'}, {'line': self.at + 1, 'text': ''}]}
        rows, taken = story.apply_fixes(self.script.rows, answer, {self.at}, self.check)
        self.assertEqual(taken, 2)
        self.assertEqual(len(rows), len(self.script.rows) - 1)
        self.assertEqual(self.check(rows), [])

    def test_a_fix_that_brings_a_new_fault_is_not_taken(self):
        answer = {'lines': [{'line': self.at + 1, 'text': 'In 1931 nobody moved, not one of them.'}]}
        rows, taken = story.apply_fixes(self.script.rows, answer, {self.at}, self.check)
        self.assertEqual((taken, [row[1] for row in rows]), (0, self.lines))

    def test_a_line_nobody_asked_about_is_left_alone(self):
        rows, taken = story.apply_fixes(self.script.rows, {'lines': [{'line': 30, 'text': 'Something else.'}]}, {self.at}, self.check)
        self.assertEqual((taken, [row[1] for row in rows]), (0, self.lines))

    def teller(self, answers=None) -> story.Storyteller:
        engine = FakeTeller(answers)
        self.engine = engine
        return story.Storyteller(engine, longform.ask, story.Desk(None), name=NAME, sources=CASE, total=1100)

    def test_a_clean_script_asks_for_no_repair(self):
        teller = self.teller()
        teller.plan()
        made = teller.finish()
        self.assertNotIn('Story repair', self.engine.labels())
        self.assertEqual(made['report']['faults_left'], 0)
        self.assertEqual(set(made), {'fact_sheet', 'plan', 'scenes', 'script', 'last_detail', 'report'})

    def test_a_faulty_script_gets_one_repair_and_then_a_plain_note(self):
        bad = {'scenes': [{'id': number, 'text': text + (' Remember this for later on.' if number == 2 else '')}
                          for number, text in enumerate(SCENES, 1)]}
        teller = self.teller({'Story human pass': bad})
        teller.plan()
        made = teller.finish()
        self.assertEqual(self.engine.labels().count('Story repair'), 1)
        self.assertTrue(any('Remember this for later on.' in note and 'Never list' in note for note in made['report']['notes']))

    def test_a_human_pass_that_lost_the_story_is_not_used(self):
        teller = self.teller({'Story human pass': {'scenes': [{'id': 1, 'text': 'He went home.'}, {'id': 2, 'text': 'So did they.'}]
                                                   + [{'id': number, 'text': 'It was over.'} for number in range(3, 8)]}})
        teller.plan()
        self.assertIn('hundred and sixty steps', teller.finish()['script'])

    def told_twice(self, second=None, hard=4.0, answers=None):
        """A story whose video may cost `hard` dollars; the second telling is the first with one line more, unless given."""
        from claude_ai import Budget
        other = second or [text + (' And the kettle was still there.' if number == 3 else '') for number, text in enumerate(SCENES, 1)]
        other = [f'{PLAN["opening"]} {other[0]}', *other[1:]]
        teller = self.teller({'Story second telling': {'scenes': [{'id': number, 'text': text} for number, text in enumerate(other, 1)]}, **(answers or {})})
        self.engine.budget = Budget(hard * .75, hard)
        teller.plan()
        return teller

    def test_a_story_is_told_twice_and_the_listener_keeps_one(self):
        first = sum(map(ord, NAME)) % 2 == 1   # Which of the two is shown first turns with the story's name.
        for answer, kept in (('2', not first), ('1', first)):
            with self.subTest(answer=answer):
                teller = self.told_twice(answers={'Story pick': {'better': answer, 'why': 'I could see it.'}})
                self.assertEqual('the kettle was still there' in teller.finish()['script'], kept)
                self.assertEqual(teller.desk['picked'], {'better': 'second' if kept else 'first', 'why': 'I could see it.'})
                self.assertEqual([self.engine.labels().count(label) for label in ('Story second telling', 'Story pick')], [1, 1])

    def test_a_small_purse_or_a_lost_answer_keeps_the_first_telling(self):
        from claude_ai import AIError
        poor = self.told_twice(hard=2.0)
        self.assertNotIn('kettle was still there', poor.finish()['script'])
        self.assertNotIn('Story second telling', self.engine.labels())
        for label in ('Story second telling', 'Story pick'):
            with self.subTest(label=label), self.assertLogs(story.log, 'WARNING'):
                teller = self.told_twice(answers={label: [AIError('the connection dropped')]})
                self.assertNotIn('kettle was still there', teller.finish()['script'])

    def test_a_second_telling_that_lost_the_story_or_its_facts_is_never_offered(self):
        short = ['He went home.'] * len(SCENES)
        free = [text + (' In 1931 it burned. In 1942 it burned. In 1953 it burned. In 1964 it burned. In 1975 it burned.' if number == 4 else '')
                for number, text in enumerate(SCENES, 1)]
        for second in (short, free):
            with self.subTest(second=second[3][-30:]):
                teller = self.told_twice(second)
                teller.finish()
                self.assertEqual(teller.desk['picked']['better'], 'first')
                self.assertNotIn('Story pick', self.engine.labels())

    def test_a_choice_made_before_a_stop_is_kept(self):
        teller = self.told_twice()
        told = [text + (' And the kettle was still there.' if number == 3 else '') for number, text in enumerate(SCENES, 1)]
        teller.desk.put(telling=told, picked={'better': 'second', 'why': 'x'})
        self.assertEqual(teller.better(list(SCENES)), told)
        self.assertNotIn('Story pick', self.engine.labels())

    def test_a_plan_with_a_fault_is_asked_for_once_more_and_the_better_one_kept(self):
        teller = self.teller({'Story plan': [{**PLAN, 'opening': LAST_DETAIL}, PLAN]})
        self.assertEqual(teller.plan()['opening'], PLAN['opening'])
        self.assertIn('the opening gives away the last detail', self.engine.asked[-1]['prompt'])
        self.assertEqual(teller.desk.get('plan_problems'), [])


    def test_a_name_the_human_pass_made_up_is_not_voiced_when_the_repair_fails(self):
        from claude_ai import AIError
        bad = {'scenes': [{'id': number, 'text': text + (' There was a letter from Peter Lindqvist on the table.' if number == 4 else '')}
                          for number, text in enumerate(SCENES, 1)]}
        teller = self.teller({'Story human pass': bad, 'Story repair': [AIError('the connection dropped')]})
        teller.plan()
        with self.assertRaises(AIError):
            teller.finish()
        self.assertNotIn('fixed', teller.desk)  # "Go on" asks for the repair again,
        made = teller.finish()  # ...and what it leaves is put right for free.
        self.assertEqual(self.engine.labels().count('Story repair'), 2)
        self.assertNotIn('Lindqvist', made['script'])
        self.assertTrue(any('Lindqvist' in note for note in made['report']['notes']))

    def test_a_usable_first_try_survives_a_failed_second_one(self):
        from claude_ai import AIError
        teller = self.teller({'Story scene 2': [{'text': 'He went out to sea and the island was there, and nobody came down.'}],
                              'Story scene 2 again': [AIError('the connection dropped')],
                              'Story plan': [{**PLAN, 'opening': LAST_DETAIL}, AIError('the connection dropped')]})
        self.assertEqual(teller.plan()['opening'].split()[0], 'McArthur')
        self.assertTrue(teller.desk.get('plan_problems'))
        teller.scenes()
        self.assertIn('He went out to sea', teller.desk['scenes']['2'])

    def test_what_a_failed_request_cost_is_written_down(self):
        from claude_ai import AIError

        class Lost(FakeTeller):
            def ask_json(self, *args, **options):
                self.calls.append({'label': options['label'], 'step': options.get('step'), 'cost_usd': 0.27})
                raise AIError('cut off')
        with tempfile.TemporaryDirectory() as folder:
            desk = story.Desk(Path(folder))
            with self.assertRaises(AIError):
                story.Storyteller(Lost(), longform.ask, desk, name=NAME, sources=CASE, total=1100).facts()
            self.assertEqual(story.Desk(Path(folder)).spent(), 0.27)

    def test_the_scenes_of_the_human_pass_are_matched_or_refused(self):
        made, draft = plan(), [f'{PLAN["opening"]} {SCENES[0]}', *SCENES[1:]]
        apart = {'scenes': [{'id': 0, 'text': PLAN['opening']}, *({'id': number, 'text': text} for number, text in enumerate(SCENES, 1))]}
        self.assertEqual(story.told_scenes(apart, made, draft)[0], story.told_scenes({'scenes': [
            {'id': number, 'text': text} for number, text in enumerate(draft, 1)]}, made, draft)[0])
        merged = {'scenes': [{'id': number, 'text': text} for number, text in enumerate([*draft[:2], f'{draft[2]} {draft[3]}', *draft[4:]], 1)]}
        self.assertIsNone(story.told_scenes(merged, made, draft))
        without = {'scenes': [{'id': number, 'text': text} for number, text in enumerate(SCENES, 1)]}
        self.assertTrue(story.told_scenes(without, made, draft)[0].startswith(PLAN['opening']))  # The approved opening is never lost.

    def test_a_scene_reads_what_was_told_and_only_its_own_theory(self):
        made = plan(theories=[{'theory': 'A great wave swept them from the west landing.', 'words': 60, 'scene': 6}])
        prompt = story.scene_prompt(sheet(), made, 5, SCENES[:5])
        self.assertIn("He'd been ashore for two weeks", prompt)
        self.assertIn('This scene also tells, in plain words and as a guess only: A great wave', prompt)
        self.assertNotIn('This scene also tells', story.scene_prompt(sheet(), made, 4, SCENES[:4]))
        self.assertIn('DISPUTED may only be told', story.setup())


class ChapterTests(unittest.TestCase):
    def setUp(self):
        self.story = story.make_story(sheet(), plan(), list(SCENES), {})
        self.chapters, self.beats = story.chapters_of(self.story, longform.sentences)

    def test_one_scene_is_one_chapter_with_every_word_in_it(self):
        self.assertEqual(len(self.chapters), 7)
        said = ' '.join(line for chapter in self.chapters for segment in chapter['segments'] for line in segment['lines'])
        self.assertEqual(said, story.plain(' '.join(SCENES)))
        for chapter in self.chapters:
            self.assertGreaterEqual(len(chapter['segments']), 2)
            self.assertFalse(any(len(segment['lines']) > 4 for segment in chapter['segments']))

    def test_a_held_line_is_a_segment_of_its_own_with_its_beat(self):
        self.assertEqual([beat['n'] for beat in self.beats], [1, 2, 3, 4])
        self.assertEqual(sum(beat['strongest'] for beat in self.beats), 1)
        for beat in self.beats:
            [segment] = [segment for segment in self.chapters[beat['chapter'] - 1]['segments'] if segment.get('chill') == beat['n']]
            self.assertEqual((segment['lines'], segment['beat'], segment['pause_before']), ([beat['payoff_line']], 'reveal', True))

    def test_the_marks_come_back_for_the_voice_only(self):
        marked = [line for chapter in self.chapters for segment in story.spoken(chapter)['segments'] for line in segment['lines']]
        self.assertEqual(sum(line.count(story.PAUSE) for line in marked), 4)
        self.assertNotIn(story.PAUSE, json.dumps(self.chapters))

    def test_a_mark_at_the_start_of_a_scene_is_the_end_of_the_one_before(self):
        scenes = list(SCENES)
        scenes[2] = f'{story.PAUSE} {scenes[2]}'
        made = story.make_story(sheet(), plan(), scenes, {})
        chapters, _ = story.chapters_of(made, longform.sentences)
        self.assertNotIn('pause_before', chapters[2]['segments'][0])
        self.assertTrue(story.spoken(chapters[1])['segments'][-1]['lines'][-1].endswith(story.PAUSE))
        self.assertEqual(story.retold(made, chapters)['script'].count(story.PAUSE), 5)

    def test_every_line_gets_one_picture_also_when_the_answer_misses_some(self):
        total = sum(len(segment['lines']) for chapter in self.chapters for segment in chapter['segments'])
        missing = story.add_pictures(self.story, self.chapters, {'pictures': [{'line': 1, 'picture': 'a grey harbour in December 1900'}], 'scenes': []})
        self.assertEqual(missing, total - 1)
        for scene, chapter in zip(self.story['scenes'], self.chapters):
            self.assertEqual(len(scene['pictures']), sum(len(segment['lines']) for segment in chapter['segments']))
            for segment in chapter['segments']:
                self.assertEqual(len(segment['pictures']), len(segment['lines']))
                self.assertTrue(segment['visual'])

    def test_corrections_keep_the_storys_voice(self):
        import autopilot
        rows = [{'chapter': 3, 'part': 'script', 'verdict': 'contradicted', 'claim': "From there it's a hundred and sixty steps to the top.",
                 'fix': "From there it's a long flight of steps to the top."},
                {'chapter': 2, 'part': 'script', 'verdict': 'contradicted', 'claim': 'the captain fired a flare, and it went up over the tower and burned out',
                 'fix': 'The official report says the captain fired a rocket.'}]
        held = {'title': 'x', 'chapters': [], 'chill_beats': self.beats}
        chapters, mended, cut = story.correct(held, self.chapters, rows, autopilot.fix_lines)
        said = ' '.join(line for chapter in chapters for segment in chapter['segments'] for line in segment['lines'])
        self.assertIn('a long flight of steps', said)
        self.assertNotIn('According to', said)
        self.assertEqual((len(mended), len(cut)), (1, 1))
        self.assertNotIn('fired a flare', said)

    def judged(self, rows):
        import autopilot
        teller = story.Storyteller(FakeTeller(), longform.ask, story.Desk(None), name=NAME, sources=CASE, total=1100)
        teller.desk.put(facts=sheet(), plan=plan())
        held = {'title': 'x', 'chapters': [], 'chill_beats': self.beats}
        made = story.correct(held, self.chapters, rows, autopilot.fix_lines, teller.weigh)
        return (teller, *made, ' '.join(line for chapter in made[0] for segment in chapter['segments'] for line in segment['lines']))

    def test_a_correction_may_not_bring_in_a_new_name_or_tell_the_ending(self):
        rows = [{'chapter': 1, 'part': 'script', 'verdict': 'contradicted', 'claim': "He probably didn't mind too much, not at first.",
                 'fix': 'McArthur left his oilskins on their peg and ran out into the storm in his shirt sleeves.'},
                {'chapter': 2, 'part': 'script', 'verdict': 'contradicted', 'claim': 'It took them until around noon to get there.',
                 'fix': 'Captain Sorensen brought them in at 4 in the afternoon with 12 men aboard.'}]
        _, _, mended, cut, said = self.judged(rows)
        self.assertEqual((len(mended), len(cut)), (0, 2))
        for words in ('shirt sleeves and', 'Sorensen', "didn't mind too much", 'around noon'):
            self.assertNotIn(words, said)

    def test_a_source_named_first_is_only_left_out(self):
        rows = [{'chapter': 2, 'part': 'script', 'verdict': 'contradicted', 'claim': 'It took them until around noon to get there.',
                 'fix': 'According to the log, it took them most of the morning to get there.'}]
        _, _, mended, _, said = self.judged(rows)
        self.assertEqual(len(mended), 1)
        self.assertIn('It took them most of the morning to get there.', said)

    def test_a_line_that_tells_too_much_too_early_goes(self):
        rows = [{'chapter': 2, 'part': 'script', 'verdict': 'too_early', 'claim': 'Nobody came down.', 'fix': ''},
                {'chapter': 7, 'part': 'script', 'verdict': 'too_early', 'claim': 'Two of the pegs were empty.', 'fix': ''}]
        _, _, _, cut, said = self.judged(rows)
        self.assertEqual([row['chapter'] for row in cut], [2])
        self.assertIn('Two of the pegs were empty.', said)

    def test_a_wrong_line_that_is_held_is_known_and_can_be_said_again(self):
        rows = [{'chapter': 4, 'part': 'script', 'verdict': 'contradicted', 'claim': 'The grate was full of cold ashes.', 'evidence': 'it was empty',
                 'fix': 'The official report says the grate was empty.'}]
        teller, chapters, mended, cut, said = self.judged(rows)
        [wrong] = story.still_wrong(chapters, rows, mended, cut)
        self.assertEqual((wrong['held'], wrong['last'], wrong['line']), (True, False, 'The grate was full of cold ashes.'))
        lines = [line for chapter in chapters for segment in chapter['segments'] for line in segment['lines']]
        number = lines.index(wrong['line']) + 1
        teller.engine.answers['Story line repair'] = {'lines': [{'line': number, 'text': 'There was nothing in the grate at all.'}]}
        changed = teller.mend(chapters, [wrong])
        self.assertEqual(changed, [('The grate was full of cold ashes.', 'There was nothing in the grate at all.')])
        kit = {'chill_beats': self.beats}
        self.assertEqual(story.still_wrong(story.change_lines(kit, chapters, changed), rows, mended, cut, changed), [])
        self.assertIn('There was nothing in the grate at all.', [beat['payoff_line'] for beat in kit['chill_beats']])

    def test_the_upload_copy_may_not_give_the_story_away(self):
        from test_story_fixture import PACKAGE
        answer = {**deepcopy(PACKAGE), 'titles': ['Flannan Isles: why McArthur left his oilskins on the peg', *PACKAGE['titles']],
                  'description': f'{LAST_DETAIL} A ship reached a lighthouse, and nobody came down.',
                  'thumbnail_ideas': [{**PACKAGE['thumbnail_ideas'][0], 'text': 'NO OILSKINS'}, *PACKAGE['thumbnail_ideas']]}
        kept, gone = story.without_spoilers(answer, self.story)
        self.assertEqual(kept['titles'], PACKAGE['titles'])
        self.assertEqual(kept['description'], 'A ship reached a lighthouse, and nobody came down.')
        self.assertEqual([idea['text'] for idea in kept['thumbnail_ideas']], [idea['text'] for idea in PACKAGE['thumbnail_ideas']])
        self.assertEqual(len(gone), 3)
        self.assertEqual(story.without_spoilers(PACKAGE, self.story)[1], [])

    def test_the_fact_check_also_looks_for_what_is_told_early(self):
        prompt = longform.fact_prompt({'title': 'x', 'chapters': [], 'genre': 'fear', 'story': self.story}, self.chapters, CASE)
        self.assertIn('verdict too_early', prompt)
        self.assertIn(LAST_DETAIL, prompt)

    def test_the_fact_check_is_told_how_a_story_speaks(self):
        made = {'title': 'x', 'chapters': [], 'genre': 'fear'}
        self.assertNotIn(story.FACT_RULE.strip(), longform.fact_prompt(made, self.chapters, CASE))
        self.assertIn(story.FACT_RULE.strip(), longform.fact_prompt({**made, 'story': self.story}, self.chapters, CASE))


class DeskTests(unittest.TestCase):
    def test_what_is_paid_is_on_disk_and_counts_after_a_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = SimpleNamespace(calls=[{'label': 'x', 'cost_usd': 0.4}])
            story.Desk(Path(folder)).put(engine, facts={'a': 1})
            again = story.Desk(Path(folder))
            self.assertEqual((again['facts'], again.spent()), ({'a': 1}, 0.4))
            booked = []
            fresh = SimpleNamespace(calls=[], budget=SimpleNamespace(book=booked.append))
            again.restore(fresh)
            self.assertEqual((fresh.calls, booked), ([{'label': 'x', 'cost_usd': 0.4}], [0.4]))
            self.assertNotIn('plan', again)
            again.put(None, facts=None)
            self.assertNotIn('facts', story.Desk(Path(folder)))

    def test_a_broken_file_is_an_empty_desk(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, story.Desk.NAME).write_text('{', encoding='utf-8')
            with self.assertLogs(story.log):
                self.assertEqual(story.Desk(Path(folder)).data, {})


if __name__ == '__main__':
    unittest.main()
