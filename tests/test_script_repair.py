"""The app repairs its own script (youtuber/repair.py): chapters that retell each other, a sentence the fact-check correction
said twice, the ending told a chapter early, and a chapter that reads like a documentary, before anything is voiced.

fixtures/flannan_script.json is the first real script as the app wrote it. Every engine is a fake: no Claude request, no network.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import autopilot
from autopilot import AutopilotService
import claude_ai
import judge
import longform
import test_integration_autopilot as whole
import test_judge
from youtuber import gate, naturalness as nat, repair

REAL = json.loads((HERE / 'fixtures' / 'flannan_script.json').read_text(encoding='utf-8'))
QUESTION = 'Would a man racing to warn his friends stop to close both?'
# What a good answer to the repair request looks like: the old line -> (the new one, its new picture). No real answer.
ANSWER = {
    'James Ducat had a wife and four children waiting ashore.':
        ('Before we go back to that empty lighthouse, you need to picture the rock it stands on.', ''),
    'Donald McArthur had a wife and two.':
        ('', ''),
    'Thomas Marshall made the third man on the rock, with a fourth keeper rotating onto land for his leave.':
        ('Three keepers were on the rock at a time, and a fourth had his leave on land.', ''),
    'Getting anything up there was the hard part.':
        ('But getting anything up there was the hard part.', ''),
    'Every brick and every tin of oil came up cliffs about 148 feet high.':
        ("Every brick and every tin of oil had to come up cliffs about 148 feet high, and there wasn't an easy way.", ''),
    'Where the track split, the men called it Clapham Junction.':
        ('And where the track split, the men had a name for it: Clapham Junction.', ''),
    'The Archtor docked at Leith, and on December 18th its report of a dark light reached the Northern Lighthouse Board.':
        ("So why didn't the Northern Lighthouse Board send help the moment it heard?", ''),
    'The relief boat, the Hesperus, was already due out on the 20th.':
        ('It did have a boat ready, the Hesperus.', ''),
    "That day the weather was too rough, and she couldn't sail from Breasclete.":
        ("But the weather was too rough, and she couldn't sail from Breasclete.", ''),
    "If you're wondering why help took eleven days, that's the record's plain answer.":
        ("If you're wondering why help took eleven days, that's the record's plain answer.", ''),
    'Moore found the gate shut and the main door shut.':
        ("It's something small, and it's been there since Moore first climbed up from the landing.", 'December 1900, Flannan Isles, Scotland, worn stone steps climbing a dark cliff toward a lighthouse, no one in sight'),
    "Would a man racing to warn his friends stop to close both? Nobody knows, and the record doesn't say.":
        ("Nobody has settled it, and the record doesn't say why.", ''),
}


def real():
    made = copy.deepcopy(REAL)
    return made['plan'], made['chapters'], made['case_file']


def whole_check(plan, chapters, sources):
    return nat.check(chapters, nat.genre_key_of(plan), 'long', sources=sources, title=plan['title'])


def body(*segments, **more):
    return {'title': 'T', 'segments': [{'lines': list(lines), 'pictures': [f'a picture of line {s}.{n}' for n in range(len(lines))]}
                                       for s, lines in enumerate(segments)], **more}


def lines_of(chapters):
    return [line for chapter in chapters for segment in chapter['segments'] for line in segment['lines']]


def freed():
    plan, chapters, sources = real()
    chapters, _ = repair.free(repair.hook_date_last(chapters, plan), plan)
    return plan, gate.run(chapters, plan)['chapters'], sources


def answer_for(plan, chapters, found, changes=ANSWER):
    ids = {row[3]: key for key, row in repair._ids(chapters, found['targets']).items()}
    return {'lines': [{'id': ids[old], 'text': new, 'picture': picture} for old, (new, picture) in changes.items()]}


class RealScriptTests(unittest.TestCase):
    def test_the_script_as_it_was_written_has_the_faults(self):
        plan, chapters, sources = real()
        self.assertEqual(whole_check(plan, chapters, sources)['score'], 49)
        self.assertEqual(sorted((pair['chapter'], pair['first_chapter']) for pair in longform.script_repeats(chapters)),
                         [(2, 1)] * 4 + [(6, 6)])
        self.assertEqual([(row['chapter'], row['text']) for row in repair.spoilers(chapters, plan)],
                         [(6, 'Moore found the gate shut and the main door shut.')])

    def test_the_free_repairs_alone(self):
        plan, chapters, sources = real()
        before = copy.deepcopy(chapters)
        done, gone = repair.free(repair.hook_date_last(chapters, plan), plan)
        self.assertEqual(chapters, before)  # the script given is not changed
        self.assertEqual(sorted(gone), sorted([
            QUESTION, 'It was first lit on December 7th, 1899, barely a year before it went dark.']))
        self.assertEqual(' '.join(lines_of(done)).count(QUESTION), 1)
        # They carry a new fact, the chapter opens on them, or the next line counts on them ("the third man").
        self.assertEqual(len(longform.script_repeats(done)), 3)
        self.assertEqual(lines_of([done[1]])[:3], lines_of([before[1]])[:3])
        self.assertGreaterEqual(whole_check(plan, done, sources)['score'], 75)
        # The date as it is spoken, behind the line that says who "She" is.
        self.assertEqual(done[0]['segments'][0]['lines'][:2], [
            'A passing steamer saw no light where a lighthouse stood.',
            'She was the Archtor, bound from Philadelphia to Leith. It was December 15th, 1900.'])
        for old, new in zip(before, done):
            self.assertTrue(all(len(one['lines']) == len(one['pictures']) > 0 for one in new['segments']))
            self.assertEqual(new['words'], len(longform.chapter_text(new).split()))
            for one, other in zip(old['segments'], new['segments']):  # a line that stays keeps its own picture
                pairs = list(zip(one['lines'], one['pictures']))
                self.assertTrue(all((line, picture) in pairs for line, picture in zip(other['lines'], other['pictures'])
                                    if 'It was December 15th' not in line and not line.startswith('A passing steamer')))
        for beat in plan['chill_beats']:
            self.assertIn(beat['payoff_line'], ' '.join(lines_of(done)).replace('someone', 'Someone'))
        self.assertEqual(repair.free(done, plan), (done, []))  # and once is enough

    def test_the_request_sees_the_whole_script_and_locks_the_payoffs(self):
        plan, chapters, sources = freed()
        found = repair.faults(chapters, plan, sources=sources)
        self.assertEqual(found['targets'], [1, 5])  # the documentary that repeats first, then the early ending
        system, prompt, schema = repair.request(chapters, plan, found)
        for chapter in chapters:
            for line in lines_of([chapter]):
                self.assertIn(line, prompt)
        self.assertRegex(prompt, r'\d+ LOCKED: Nobody has kept that light since 1971\.')
        self.assertIn(plan['pitch']['ending'], prompt)
        self.assertIn('tells the ending', prompt)
        self.assertIn('retells chapter 1', prompt)
        # The question about the same clue is named too, and so are the chapter's opening line and its length.
        self.assertIn(f'- "{QUESTION} Nobody knows, and the record doesn\'t say." asks about the same detail', prompt)
        self.assertIn('its first line is one of them', prompt)
        asked = repair.request(chapters, plan, found, targets=[222] * 7)[1]
        self.assertIn(f'it has {len(longform.chapter_text(chapters[1]).split())} words now: keep it between 176 and 244', asked)
        size = (len(system) + len(prompt)) / 3.5
        self.assertLess(size, claude_ai.STEP_TOKENS['repair'][0])

    def test_a_good_answer_is_used_and_leaves_nothing_to_repair(self):
        plan, chapters, sources = freed()
        found = repair.faults(chapters, plan, sources=sources)
        result = repair.apply(chapters, plan, found, answer_for(plan, chapters, found), sources=sources,
                              finish=lambda one, index: longform.refresh_chapter(one, plan, index, one['words']))
        self.assertEqual((result['repaired'], result['refused']), ([1, 5], {}))
        done = result['chapters']
        self.assertEqual([repair.repeats(done), repair.spoilers(done, plan)], [[], []])
        self.assertGreaterEqual(whole_check(plan, done, sources)['score'], 85)
        self.assertTrue(all(len(one['lines']) == len(one['pictures']) for chapter in done for one in chapter['segments']))
        moved = done[5]['segments'][3]
        self.assertTrue(moved['pictures'][1].endswith('no one in sight'))  # the new line brought its own picture
        self.assertEqual(done[5]['chills'][0]['found'], True)
        self.assertEqual(done[6], chapters[6])  # the ending is not touched

    def test_what_cannot_be_trusted_is_not_used(self):
        plan, chapters, sources = freed()
        found = repair.faults(chapters, plan, sources=sources)
        ids = {row[3]: key for key, row in repair._ids(chapters, found['targets']).items()}

        def tried(*rows):
            return repair.apply(chapters, plan, found, {'lines': [dict(id=ids[old], text=new, picture='') for old, new in rows]},
                                sources=sources)
        gate_line = 'Moore found the gate shut and the main door shut.'
        for text in ('Moore told Captain Hallam that one thing was still wrong.', 'And 37 hours later one thing was still wrong.',
                     'Moore said "I saw them go," and then he stopped.'):
            result = tried((gate_line, text))
            self.assertEqual((result['repaired'], 5 in result['refused']), ([], True), text)
        # Only the flagged line: the next one still says "close both", so the ending would still be told.
        for text in ('', 'It has to do with the way up from the landing.'):
            result = tried((gate_line, text))
            self.assertEqual((result['repaired'], 'the line after it' in result['refused'].get(5, '')), ([], True), text)
        # A locked payoff stays word for word, whatever the answer says.
        self.assertEqual(tried(('Nobody has kept that light since 1971.', 'It has been empty for years.'))['chapters'], chapters)
        # Not better: the documentary chapter with one line said another way.
        result = tried(('The light they kept was new.', "The light they kept was new, and that's worth knowing."))
        self.assertIn(1, result['refused'])
        self.assertEqual(result['chapters'], chapters)
        # Better in one place, but most of the chapter is gone.
        keep = {'Getting anything up there was the hard part.'}
        rows = [(row[3], '') for row in repair._ids(chapters, [1]).values() if row[3] not in keep]
        self.assertIn(1, tried(*rows)['refused'])
        # One line loses its "may": that line stays, the rest of the repair is still used.
        old = "The last theory is a fight, and it rests only on McArthur's alleged temper."
        result = tried(*((line, new) for line, (new, _) in ANSWER.items() if line == gate_line or line.startswith(QUESTION)),
                       (old, "The last theory is a fight, and it rests only on McArthur's temper."))
        self.assertEqual(result['repaired'], [5])
        self.assertIn(old, lines_of(result['chapters']))
        for junk in (None, {}, {'lines': 'x'}, {'lines': [{'id': 'a'}, 3]}):
            self.assertEqual(repair.apply(chapters, plan, found, junk)['repaired'], [])

    def test_the_first_requests_now_say_which_facts_belong_to_another_chapter(self):
        plan, _, _ = real()
        prompts = [longform.fear_chapter_prompt(plan, index, 200, 142) for index in range(7)]
        tails = [prompt.split(claude_ai.CACHE_PREFIX_END)[1] for prompt in prompts]
        self.assertEqual(len({prompt.split(claude_ai.CACHE_PREFIX_END)[0] for prompt in prompts}), 1)  # still one cached prefix
        self.assertIn('Chapter 2 is written at the same moment and tells these facts', tails[0])
        self.assertIn('Ducat had a wife and four children', tails[0])
        self.assertIn('has just told the viewer', tails[1])
        self.assertIn('hint at most', tails[5])
        for index in (2, 3, 4):  # written at the same moment: a hint allowed in each would be the same tease four times
            self.assertNotIn('hint at most', tails[index])
        self.assertIn('may still name what it names', tails[2])  # its own re-hook opens on "that shut door"
        for index in (2, 3, 4, 5):
            self.assertIn('Chapter 7 is kept for the detail it ends on ("Moore found the compound gate and the main door both '
                          'closed.")', tails[index])
        self.assertNotIn('is kept for', tails[1])  # the plan plants the closed gate in chapter 2
        self.assertNotIn('is kept for', tails[6])
        # The ending may call back the fact another chapter is told to reveal: that chapter gets no ban.
        plan['youtuber']['retention']['plants'] = [{'detail': plan['held_back'], 'planted_in': 2, 'paid_in': 7}]
        self.assertEqual(longform.shared_facts(plan, 3), [])
        self.assertIn('is kept for', ' '.join(longform.shared_facts(plan, 4)))
        self.assertLess(sum(len(' '.join(longform.shared_facts(plan, index))) for index in range(7)) / 3.5 * 4 / 1e6, 0.005)


class FreeRepairTests(unittest.TestCase):
    PLAN = {'title': 'T', 'opening': {}, 'chill_beats': [{'chapter': 1, 'payoff_line': 'The door was locked from the inside.'}]}

    REST = 'Everything on the rock had come up the cliffs by hand, tin after tin, for a whole summer.'

    def doubled(self, *segments):
        chapters, gone = repair.drop_doubles([body(*segments, words=0)], self.PLAN)
        return [one['lines'] for one in chapters[0]['segments']], gone, chapters

    def test_a_sentence_said_twice_in_a_row_goes_with_its_picture(self):
        said = 'Nobody in the village saw him leave that night.'
        lines, gone, chapters = self.doubled(['He left.', said, f'{said} And nobody asked.'])
        self.assertEqual((lines, gone), ([['He left.', f'{said} And nobody asked.']], [said]))
        self.assertEqual(chapters[0]['segments'][0]['pictures'], ['a picture of line 0.0', 'a picture of line 0.2'])
        # Nearly the same words, over a segment's end.
        lines, _, _ = self.doubled(['He left.', said], ['And nobody in the village saw him leave that night.', 'It rained.'])
        self.assertEqual(sum('village' in line for one in lines for line in one), 1)
        # Both lines say more: only the sentence goes, no picture is lost.
        lines, _, chapters = self.doubled([f'He left. {said}', f'{said} And nobody asked.'])
        self.assertEqual(lines, [[f'He left. {said}', 'And nobody asked.']])
        self.assertEqual(len(chapters[0]['segments'][0]['pictures']), 2)
        self.assertEqual(self.doubled([said, said, said])[0], [[said]])

    def test_two_facts_an_echo_and_a_planned_line_stay(self):
        for lines in (['The east door of the old stone house was shut.', 'The west door of the old stone house was shut.'],
                      ['The first boat never came back that night.', 'The second boat never came back that night.'],
                      ['He said the lamp was lit that night.', 'He said the lamp was not lit that night.'],
                      ['Nobody came.', 'Nobody came.']):
            self.assertEqual(self.doubled(lines)[1], [], lines)
        payoff = 'The door was locked from the inside.'
        # Of two near-copies the one that says more stays.
        self.assertEqual(self.doubled(['The door of the old stone house was shut.', 'The west door of the old stone house was shut.'])[0],
                         [['The west door of the old stone house was shut.']])
        lines, gone, _ = self.doubled([payoff, f'{payoff} And nobody had a key.'])
        self.assertIn(payoff, [line for one in lines for line in one][0])

    def test_a_retold_line_goes_only_when_the_chapter_reads_on(self):
        first = body(['Ducat had a wife and four children waiting ashore.', 'The Hesperus was due to sail on December 20th.'])
        told, end = 'Ducat had a wife and four children waiting ashore.', body(['It is quiet there now.'])
        for after, goes in (('The weather turned that week.', True), ('She was told by letter.', False), ('That day it rained.', False),
                            ('Not one person wrote to them.', False), ('Except nobody had told his family.', False),
                            ('No letter came that week.', False), ('Wrong.', False), ('Marshall made the third man.', False),
                            ('The other two were single men.', False), ('Marshall had grown up there.', False)):
            chapters, gone = repair.drop_retold([first, body(['The rock is bare.', told, after, self.REST]), end], self.PLAN)
            self.assertEqual(bool(gone), goes, after)
        # A new fact, or a question before it that it answers, keeps it.
        chapters, gone = repair.drop_retold([first, body(['The rock is bare.', f'{told[:-1]} in Breasclete.', 'It rained.', self.REST]), end], self.PLAN)
        self.assertEqual(gone, [])
        chapters, gone = repair.drop_retold([first, body(['Who was waiting for him?', told, 'The weather turned.', self.REST]), end], self.PLAN)
        self.assertEqual(gone, [])
        chapters, gone = repair.drop_retold([first, body([told], ['The weather turned.', self.REST]), end], self.PLAN)
        self.assertEqual(gone, [])  # a segment is never emptied
        chapters, gone = repair.drop_retold([first, body([told, 'The weather turned.', self.REST]), end], self.PLAN)
        self.assertEqual(gone, [])  # the line a chapter opens on

    def test_who_did_it_to_whom_is_another_fact(self):
        first = body(['Ducat had warned Marshall about the west landing.', 'It rained.'])
        for said, goes in (('Marshall had warned Ducat about the west landing.', False), ('Ducat had warned Marshall about the west landing.', True)):
            made = [first, body(['The rock is bare.', said, 'The weather turned.', self.REST]), body(['It is quiet there now.'])]
            self.assertEqual(bool(repair.free(made, self.PLAN)[1]), goes)
        self.assertEqual(self.doubled(['Marshall went down first and Ducat followed Marshall down.',
                                       'Ducat went down first and Marshall followed Ducat down.'])[1], [])
        self.assertEqual(self.doubled(['The door was locked from the inside.', 'The door was locked from the inside?'])[1], [])

    def test_a_line_said_again_on_purpose_is_never_taken_out_for_free(self):
        plan, chapters, _ = real()
        chapters = repair.free(chapters, plan)[0]
        lines = lines_of([chapters[0]])
        for line in lines:  # an ending that calls the opening back, whatever line it takes
            made = copy.deepcopy(chapters)
            made[-1]['segments'].append({'lines': [line], 'pictures': ['x']})
            self.assertEqual(repair.free(made, plan)[1], [], line)
        for index, at, line in ((3, 1, 'One set of oilskins still hung inside.'), (5, 2, 'A rock weighing over a ton had moved.'),
                                (6, 1, 'The Flannan Isles light was dark.'),
                                (6, 0, "Ducat and Marshall had taken their oilskins, and McArthur's coat stayed on its peg.")):
            made = copy.deepcopy(chapters)
            made[index]['segments'][at]['lines'].insert(1, line)
            made[index]['segments'][at]['pictures'].insert(1, 'x')
            self.assertEqual(repair.free(made, plan)[1], [], line)

    def test_after_the_fact_check_only_a_sentence_said_twice_goes(self):
        fixed = 'The logbook said a storm battered the island for three days.'
        first = body(['A steamer passed the island that night.', fixed])
        middle = body(['Lewis is twenty miles away, and people there could see the light.', fixed, 'Not one person on Lewis saw it.',
                       'The relief ship waited below.'])
        end = body(['It is quiet there now.'])
        for clean in (repair.free, repair.free_doubles):
            chapters, gone = clean([first, middle, end], self.PLAN)
            self.assertEqual((chapters, gone), ([first, middle, end], []))
        self.assertTrue(repair.notes([first, middle, end], self.PLAN))  # it is said instead
        near = ['Nobody on that island ever came home again.', 'Nobody on that island ever came home.']
        self.assertEqual(repair.free_doubles([body(['He left.', *near])], self.PLAN)[1], [])
        self.assertEqual(repair.free_doubles([body(['He left.', near[0], near[0]])], self.PLAN)[1], [near[0]])

    def test_only_a_plain_date_moves_behind_the_hook(self):
        for hook, line in (('In December 1900, three men left a lighthouse.', 'Three men left a lighthouse. It was December 1900.'),
                           ('On December 26th, 1900, a boat found nobody there.', 'A boat found nobody there. It was December 26th, 1900.'),
                           ('A boat found nobody there.', None), ('In the end, nobody came to the door.', None)):
            plan = {'title': 'T', 'opening': {'hook_line': hook}}
            done = repair.hook_date_last([body([hook, 'The rain came later.'])], plan)
            self.assertEqual(' '.join(done[0]['segments'][0]['lines']), f'{line or hook} The rain came later.')
            self.assertTrue(longform.starts_with_hook(done[0]['segments'][0]['lines'][0], plan['opening']['hook_line']))


class PaidRepairTests(unittest.TestCase):
    """What the paid request asks for, and what of its answer is used, on scripts made from the real one."""

    def with_line(self, chapters, index, at, line):
        made = copy.deepcopy(chapters)
        made[index]['segments'][at]['lines'].insert(1, line)
        made[index]['segments'][at]['pictures'].insert(1, 'A wide grey sea at dusk')
        return made

    def test_a_fact_told_twice_has_one_owner(self):
        plan, chapters, sources = freed()
        found = repair.faults(chapters, plan, sources=sources)
        clean = repair.apply(chapters, plan, found, answer_for(plan, chapters, found), sources=sources)['chapters']
        line = 'Muirhead believed the men had gone down in heavy seas to secure a box of mooring ropes.'
        made = self.with_line(clean, 6, 0, line)
        found = repair.faults(made, plan, sources=sources)
        self.assertEqual((found['targets'], found['spoilers']), ([6], []))  # the ending retells it, chapter 4 owns it
        ids = {row[3]: key for key, row in repair._ids(made, [6]).items()}
        done = repair.apply(made, plan, found, {'lines': [{'id': ids[line], 'text': '', 'picture': ''}]}, sources=sources)
        self.assertEqual((done['repaired'], done['chapters']), ([6], clean))
        # When nobody else tells it any more, it is not cut.
        alone = copy.deepcopy(made)
        at = next((s, n) for s, n, text in gate._lines(made[3]) if 'mooring ropes' in text)
        alone[3]['segments'][at[0]]['lines'][at[1]] = 'The men had gone down there for one reason.'
        self.assertIn(6, repair.apply(alone, plan, found, {'lines': [{'id': ids[line], 'text': '', 'picture': ''}]}, sources=sources)['refused'])

    def test_an_ending_that_calls_back_evidence_does_not_blame_the_evidence(self):
        plan, chapters, _ = freed()
        for line in ('And Marshall and Ducat had taken their oilskins with them.', 'The Flannan Isles light was dark.'):
            found = repair.faults(self.with_line(chapters, 6, 1, line), plan)
            self.assertEqual([row['chapter'] for row in found['spoilers']], [6], line)
        self.assertEqual(found['counts'][6], 0)  # one callback to the opening is what the playbook asks for
        # The closing line is not in the paid answer's hands either.
        rows = repair._rows(chapters)
        self.assertTrue(repair._locked(chapters, {'title': 'T'}, rows[-1]))
        # The chapter that holds held_back is not told to hide it when the ending names it.
        plan['youtuber']['retention']['plants'] = [{'detail': plan['held_back'], 'planted_in': 2, 'paid_in': 7}]
        plan['pitch']['ending'] = ''
        made = self.with_line(self.with_line(chapters, 6, 0, plan['held_back']), 3, 0, plan['held_back'])
        self.assertEqual(repair.spoilers(made, plan), [])

    def test_a_chapter_keeps_its_length_and_its_names(self):
        plan, chapters, sources = freed()
        found = repair.faults(chapters, plan, sources=sources)

        def tried(more, targets=(222,) * 7):
            return repair.apply(chapters, plan, found, answer_for(plan, chapters, found, {**ANSWER, **more}), sources=sources, targets=targets)
        self.assertEqual(tried({})['repaired'], [1, 5])
        short = tried({}, targets=(330,) * 7)  # measured on the plan, and a short chapter keeps 90% of what it has
        self.assertEqual(short['repaired'], [1, 5])
        ship = 'The relief boat, the Hesperus, was already due out on the 20th.'
        self.assertIn('nobody says who "she" is', tried({ship: ('', '')})['refused'][1])
        # A fact told nowhere else is not cut: the line stays as it was.
        rail = 'A cable railway ran from the top down to two landings, one east and one west.'
        self.assertIn(rail, lines_of(tried({rail: ('', '')})['chapters']))
        # The opening line may not count on the lines that went.
        opening = {'James Ducat had a wife and four children waiting ashore.': ('', ''),
                   'Thomas Marshall made the third man on the rock, with a fourth keeper rotating onto land for his leave.':
                       ('Thomas Marshall made the third man, and a fourth keeper was on land for his leave.', '')}
        self.assertIn('it opens on a line that needs the one before it', tried(opening, targets=(200,) * 7)['refused'][1])


class ServiceTests(unittest.TestCase):
    """AutopilotService._repair_script and its place in the run."""

    def repaired(self, *, effort='medium', answer=None, error=None, chapters=None):
        plan, made, sources = real()
        made = made if chapters is None else chapters
        asked, notes, settled = [], [], []

        class Engine:
            def ask_json(self, system, prompt, schema, **options):
                asked.append(options)
                if error:
                    raise error
                ready = freed()
                return answer or answer_for(plan, ready[1], repair.faults(ready[1], ready[0], sources=sources))
        service = AutopilotService.__new__(AutopilotService)
        service._note = lambda run, more: notes.extend(more)
        service._update = lambda run, **more: None
        jdg = NS(guard=NS(repair_effort=lambda: effort, settle_repair=lambda: settled.append(1)))
        out = service._repair_script({'id': 'r'}, Engine(), jdg, plan, made, [one['words'] for one in made], lambda index: None,
                                     sources)
        self.assertEqual(settled, [1])
        return plan, out, asked, notes, sources

    def test_one_request_repairs_the_real_script(self):
        plan, out, asked, notes, sources = self.repaired()
        self.assertEqual([(row['step'], row['effort'], row['max_tokens']) for row in asked],
                         [('repair', 'medium', claude_ai.REPAIR_TOKENS['medium'])])
        self.assertEqual((repair.notes(out, plan), notes), ([], [autopilot.HOOK_TURNED_NOTE.format(plan['opening']['hook_line'])]))
        self.assertGreaterEqual(whole_check(plan, out, sources)['score'], 85)
        self.assertEqual(plan['opening']['hook_line'], 'A passing steamer saw no light where a lighthouse stood.')
        # A script with nothing left to repair is not paid for again.
        self.assertEqual(self.repaired(chapters=out)[2], [])

    def test_without_room_or_with_a_broken_answer_the_free_repairs_stay(self):
        with self.assertLogs('autopilot', 'WARNING'):
            _, broken, asked, _, _ = self.repaired(error=claude_ai.AIError('the answer was cut off'))
        plan, out, unasked, notes, _ = self.repaired(effort=None)
        self.assertEqual((len(asked), unasked), (1, []))
        self.assertEqual(notes[1:], [autopilot.REPAIR_CUT_NOTE.format(claude_ai.RUN_HARD_CAP)])
        for chapters in (out, broken):
            self.assertEqual(len(longform.script_repeats(chapters)), 3)
        self.assertEqual(len(repair.notes(out, plan)), 5)  # what is left is said, once
        fresh = repair.fresh_notes(REAL['chapters'])
        self.assertFalse(any(longform.REPEAT_SAID.search(note) for one in fresh for note in one.get('chapter_notes') or []))

    def test_the_repair_comes_before_the_fact_check_and_only_lines_go_after_it(self):
        order, seen, kept = [], [], []

        def spy(name):
            real_one = getattr(AutopilotService, name)

            def call(self, *args, **options):
                order.append(name)
                return real_one(self, *args, **options)
            return mock.patch.object(AutopilotService, name, call)

        def facts(engine, plan, chapters, **options):
            # As on the real run: the correction ends on what the next line says.
            seen.append(lines_of(chapters))
            index, lines = next((n, part['lines']) for n, one in enumerate(chapters) if n for part in one['segments']
                                if len(part['lines']) > 1 and all(len(line.split()) > 4 for line in part['lines'][:2]))
            seen.append((index, lines[1]))
            return [{'chapter': index + 1, 'part': 'script', 'claim': lines[0], 'verdict': 'unsupported', 'evidence': '',
                     'fix': lines[1]}]

        def written(index, rewrite=False):
            made = whole.fear_chapter(index, rewrite)
            if index:
                made['segments'][0]['say'] += f' The {("first", "second", "third", "fourth", "fifth", "last")[index - 1]} page was still wet when they opened it.'
            return made

        def keep(self, run, parts, tries=0):
            kept.append(copy.deepcopy(parts['chapters']))
        with spy('_repair_script'), spy('_review'), spy('_voice_gate'), spy('_history_gate'), spy('_fact_check'), \
                mock.patch.object(AutopilotService, '_keep_script', keep):
            made = whole.run_long(whole.RecordingEngine([whole.fear_fixtures.fear_item()], written), whole.FakeBank([whole.FEAR_IDEA]), facts=facts)
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertEqual(order, ['_repair_script', '_review', '_voice_gate', '_history_gate', '_fact_check'])
        checked, (index, sentence) = seen
        voiced = lines_of(kept[0])
        self.assertLessEqual(set(voiced), set(checked))  # nothing reaches the voice that the fact check has not read
        self.assertEqual(lines_of([kept[0][index]]).count(sentence), 1)


class BudgetTests(unittest.TestCase):
    CALLS = [{'step': 'pitch', 'label': 'p'}, {'step': 'plan', 'label': 'plan'}, {'step': 'opening', 'label': 'o'},
             *[{'step': 'chapter', 'label': f'Long video chapter {n}'} for n in range(2, 7)], {'step': 'wrapup', 'label': 'w'}]

    def guard(self, spent=0.0):
        engine = NS(calls=list(self.CALLS), budget=claude_ai.Budget(1.5, 2.0), prefix_cache=False, routes=dict(claude_ai.ROUTES),
                    model=claude_ai.MODEL)
        engine.budget.spent = spent
        guard = judge.Guard(engine, minutes=10, hard=2.0)
        guard.gates_done.update({'pitch_judge', 'opening_judge'})
        guard.openings_k = 1
        return guard

    def test_its_room_is_kept_from_the_start_and_given_back(self):
        guard = self.guard()
        plain = guard.mandatory_left()
        guard.expect_repair()
        self.assertAlmostEqual(guard.mandatory_left() - plain, guard.repair_reserve())
        # A retry for a repeat, which the repair fixes for less, may not take it. Any other fault has only this chance.
        guard.engine.budget.spent = 2.0 - plain - judge.SAFETY_USD - guard.price('chapter') - 0.01
        self.assertFalse(longform.may_retry(NS(may_retry=guard.may_retry), 'chapter', repairable=True))
        self.assertTrue(longform.may_retry(NS(may_retry=guard.may_retry), 'chapter'))
        guard.retries_open.clear()
        guard.settle_repair()
        self.assertAlmostEqual(guard.mandatory_left(), plain)
        self.assertTrue(guard.may_retry_repairable('chapter'))

    def test_only_a_chapter_that_just_repeats_leaves_the_repair_its_room(self):
        said = 'The lamp was lit on December 7th, 1899, on a bare rock.'
        for hard, repairable in (([], True), (['it has 90 words; write 200-240'], False)):
            asked, ledger = [], longform.ScriptLedger()
            ledger.add(0, body([said]))

            def allowed(engine, step, *, repairable=False):
                asked.append(repairable)
                return False
            plan = {'title': 'T', 'genre': 'fear', 'youtuber': {'x': 1}, 'chapters': [{'title': 'A'}, {'title': 'B'}, {'title': 'C'}]}
            with mock.patch.object(longform, 'may_retry', allowed), mock.patch.object(longform, 'ask', return_value={}), \
                    mock.patch.object(longform, 'chapter_prompt', return_value=''), \
                    mock.patch.object(longform, 'chapter_system', return_value=''), \
                    mock.patch.object(longform, 'clean_chapter', return_value=body([said, 'It rained.'])):
                longform.ask_chapter(None, plan, 1, 200, 'horror', check=lambda *_: (hard, []), ledger=ledger)
            self.assertEqual(asked, [repairable])

    def test_other_faults_get_the_retries_they_had_before_the_repair(self):
        for minutes, longer, retries, allowed in ((10, 1.0, 2, 2), (10, 1.1, 1, 1), (15, 1.0, 1, 1)):
            with self.subTest(minutes=minutes, longer=longer):
                engine, _ = self.video(minutes, retries, longer)
                bodies = [call for call in engine.calls if call['step'] == 'chapter']
                self.assertEqual(len(bodies) - judge.BODY_CHAPTERS[minutes], allowed)
                self.assertEqual([call['step'] for call in engine.calls].count('factcheck'), 1)
                self.assertLessEqual(engine.budget.spent, 2.0)

    def test_the_fact_check_wins(self):
        guard = self.guard()
        guard.expect_repair()
        others = guard.mandatory_left(skip='repair')
        price = claude_ai.projected_cost('factcheck', claude_ai.MODEL, 'medium')
        for left, effort in (('medium', 'medium'), ('low', 'low'), (None, None)):
            worst = guard._repair_worst(left) if left else guard._repair_worst('low') - 0.002
            guard.engine.budget.spent = 2.0 - others - judge.SAFETY_USD - worst - 0.001
            self.assertEqual(guard.repair_effort(), effort)
            if effort:  # even an answer that runs to its limit leaves the fact check's room
                self.assertGreaterEqual(2.0 - guard.engine.budget.spent - guard._repair_worst(effort), price)
        self.assertEqual(guard.retries_refused, ['repair'])

    def test_the_router_sends_it_at_the_effort_the_guard_chose(self):
        with mock.patch.dict(os.environ, {'CLAUDE_RUN_BUDGET': '1.5', 'CLAUDE_RUN_HARD_CAP': '2.0', 'CLAUDE_ROUTES': ''}):
            engine = claude_ai.ClaudeEngine(kind='long')
        engine.routes, engine.routes_on, engine.budget = dict(claude_ai.ROUTES), True, claude_ai.Budget(1.5, 2.0)
        engine.upgrade = judge.Guard(engine, minutes=10, hard=2.0).upgrade
        for spent, effort in ((0.4, 'medium'), (1.7, 'medium'), (1.7, 'low')):
            engine.budget.spent = spent
            route = engine.route_for('repair', effort=effort, max_tokens=claude_ai.REPAIR_TOKENS[effort])
            self.assertEqual((route.model, route.effort, route.max_tokens),
                             (claude_ai.MODEL, effort, claude_ai.REPAIR_TOKENS[effort]))

    def test_whole_videos_with_a_repair_stay_under_the_cap_with_their_fact_check(self):
        for minutes, retries, longer in ((10, 0, 1.0), (10, 2, 1.0), (10, 2, 1.25), (15, 0, 1.0), (15, 2, 1.0), (15, 1, 1.15)):
            with self.subTest(minutes=minutes, retries=retries, longer=longer):
                engine, guard = self.video(minutes, retries, longer, repeats=True)
                self.assertLessEqual(engine.budget.spent, 2.0)
                steps = [call['step'] for call in engine.calls]
                self.assertEqual(steps.count('factcheck'), 1)
                if longer == 1.0:
                    self.assertEqual(steps.count('repair'), 1)

    def video(self, minutes, retries, longer, repeats=False):
        """The run as autopilot makes it, on the real router and guard, every answer longer times its measured size. repeats: the
        chapters that ask for a retry only repeat another one."""
        sdk = test_judge.SimSDK(NS(minutes=minutes, judge_answer=lambda prompt: {}))
        create = sdk.create

        def answer(**request):
            made = create(**request)
            made.usage.output_tokens = int(made.usage.output_tokens * longer)
            return made
        sdk.beta.messages.create = answer
        with mock.patch.dict(os.environ, {'CLAUDE_RUN_BUDGET': '1.5', 'CLAUDE_RUN_HARD_CAP': '2.0', 'CLAUDE_ROUTES': ''}), \
                mock.patch.object(claude_ai, '_sdk_client', return_value=sdk), mock.patch.object(claude_ai, '_fast_rejected', set()):
            engine = claude_ai.ClaudeEngine(max_parallel=2, kind='long')
            jdg = judge.Judge(engine, 'fear', {'case_file': 'case ' * 2400}, minutes=minutes)
            guard = jdg.guard
            engine.ahead, engine.may_retry = guard.ahead, guard.may_retry
            guard.expect_repair()

            def write(step, label='', effort='medium', **more):
                start = test_judge.SIM_PLAN if step in claude_ai.CACHED_STEPS else ''
                engine.ask_json('s', f'{start}STEP:{step}', {'type': 'object', 'properties': {}}, effort=effort, step=step,
                                label=label or step, **more)
            write('pitch')
            engine.budget.spent += guard.judge_cost()  # gate 1
            guard.gates_done.add('pitch_judge')
            write('plan')
            for _ in range(guard.opening_count()):
                write('opening', model=guard.opening_writer())
            guard.gates_done.add('opening_judge')
            for number in range(judge.BODY_CHAPTERS[minutes]):
                write('chapter', f'Long video chapter {number + 2}')
                if number < retries and longform.may_retry(engine, 'chapter', repairable=repeats):
                    write('chapter', f'Long video chapter {number + 2}')
            write('wrapup')
            effort = guard.repair_effort()
            if effort:
                write('repair', effort=effort, max_tokens=claude_ai.REPAIR_TOKENS[effort])
            guard.settle_repair()
            if guard.package_fits():
                write('package', max_tokens=4000)
            if guard.allow('voice_fix'):
                write('voice_fix', effort='low', max_tokens=4000)
            write('factcheck', effort='low', max_tokens=8000)
        return engine, guard


if __name__ == '__main__':
    unittest.main()
