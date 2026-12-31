"""youtuber/edit_run.py, the one door between autopilot.py and the edit modules, and the places where those modules meet:
one picture list, one set of word times, no pause or hit twice, one budget. Offline, CPU, no video is encoded."""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import longedit
from youtuber import budget, cards, cards_plan, cutplan, edit_run, editcheck, editstyle, moves, soundstyle

ROOT = Path(__file__).resolve().parent.parent
VIDEO = json.loads((ROOT / 'youtuber' / 'data' / 'dyatlov_cuts.json').read_text(encoding='utf-8'))
STYLE = editstyle.load('unsolved_mystery')


def setUpModule():  # The failures below are made on purpose.
    logging.getLogger('youtuber.edit_run').setLevel(logging.CRITICAL)


def tearDownModule():
    logging.getLogger('youtuber.edit_run').setLevel(logging.NOTSET)


class Files(list):
    real: dict = {}


def script() -> tuple[dict, list[dict]]:
    """The first real video's script in the app's own form."""
    chapters = []
    for row in VIDEO['chapters']:
        segments = []
        for number, segment in enumerate(row['segments']):
            lines = [line['text'] for line, owner in zip(row['lines'], row['owners']) if owner == number]
            segments.append({'beat': segment['beat'], 'lines': lines, 'pictures': [f'a picture of: {line}' for line in lines]})
        for moment in row['moments']:
            segments[row['owners'][moment['line']]]['chill'] = moment['n']
        segments[0]['caption'] = 'Kholat Syakhl, 26 February 1959' if row is VIDEO['chapters'][0] else ''
        chapters.append({'segments': segments})
    beats = [{'n': moment['n'], 'strongest': moment['strongest']} for row in VIDEO['chapters'] for moment in row['moments']]
    plan = {'title': 'The tent on Kholat Syakhl was cut from inside', 'topic': 'The Dyatlov Pass incident', 'genre': 'fear',
            'resolution': 'unsolved', 'era': 'January to May 1959', 'region': 'northern Ural Mountains', 'chill_beats': beats,
            'people': [{'name': 'Lyudmila Dubinina', 'role': 'victim'}, {'name': 'Yuri Yudin', 'role': 'witness'}]}
    return plan, chapters


def words_of(row: dict) -> list[dict]:
    return [dict(zip(('word', 'start', 'end', 'line'), word)) for word in row['words']]


def timeline(row: dict) -> dict:
    spans, at = [], [row['card'] + next(line['start'] for line, owner in zip(row['lines'], row['owners']) if owner == number)
                     for number in range(len(row['segments']))]
    for number, start in enumerate(at):
        spans.append({'index': number, 'start': 0.0 if not number and not row['card'] else start - 0.05,
                      'end': at[number + 1] - 0.05 if number + 1 < len(at) else row['duration']})
    return {'card': row['card'], 'duration': row['duration'], 'segments': spans, **({'tail': row['tail']} if row['tail'] else {})}


class Made(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.work = Path(cls.box.name)
        rng = np.random.default_rng(5)
        cls.files = []
        for number in range(24):  # Different enough not to be taken for each other.
            small = Image.fromarray(rng.integers(20, 235, (9, 16, 3), dtype=np.uint8))
            cls.files.append(str(cls.work / f'p{number}.png'))
            small.resize((1280, 720), Image.BICUBIC).save(cls.files[-1])
        cls.plan, cls.chapters = script()
        cls.run_row = {'id': 'run-1', 'look': 'presenter', 'genre': 'fear', 'niche': 'mysteries'}

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def start(self, **more):
        return edit_run.start({**self.run_row, **more}, self.plan, self.chapters, beats=self.plan['chill_beats'],
                              case_file=more.get('case_file', ''), wiki='Dyatlov Pass incident', clips=7)

    def pictures(self, row: dict, his=(), real=()):
        files = Files(None if index in his else self.files[index % len(self.files)] for index in range(len(row['lines'])))
        files.real = {index: {'file': files[index], 'kind': 'photo', 'title': f'Photo {index}', 'key': f'k{index}', 'score': 0.5,
                              'is_person': False, 'victim': False, 'licence': {}} for index in real if index < len(files) and files[index]}
        return files

    def chapter(self, edit, number: int, **more):
        row = VIDEO['chapters'][number - 1]
        narration = {'lines': row['lines'], 'words': words_of(row), 'duration': row['duration'] - row['card']}
        edit.quiet[number] = [tuple(span) for span in row['quiet']]
        moments = [{**moment, 'start': moment['start'] + row['offset'], 'P': moment['P'] + row['offset']} for moment in row['moments']]
        plan = timeline(row)
        cues = longedit.subtitle_cues(narration['words'], plan['card'])
        files = more.pop('files', None) or self.pictures(row, edit.turns.get(number, ()), real=(4, 9))
        work = self.work / f'w{number}'
        work.mkdir(exist_ok=True)
        with mock.patch.object(moves, 'locked_off', return_value=False):
            return edit.chapter(number, len(VIDEO['chapters']), self.chapters[number - 1], plan, narration, row['owners'], cues,
                                files, work, moments=moments, offset=row['offset'], turn=VIDEO['turn_start'], **more), plan


class StartTest(Made):
    def test_who_gets_the_new_edit(self):
        self.assertIsNotNone(self.start())
        self.assertIsNone(self.start(look='footage'))
        self.assertIsNone(edit_run.start(self.run_row, {**self.plan, 'genre': 'explainer'}, self.chapters))
        with mock.patch.dict('os.environ', {'EDIT_STYLE': '0'}):
            self.assertIsNone(self.start())

    def test_a_broken_style_means_as_before_with_a_note(self):
        notes = []
        with mock.patch.object(edit_run.editstyle, 'load_or_none', return_value=(None, 'The style file is broken.')):
            self.assertIsNone(edit_run.start(self.run_row, self.plan, self.chapters, note=notes.extend))
        self.assertEqual(notes, ['The style file is broken.'])
        with mock.patch.object(edit_run, 'Edit', side_effect=RuntimeError('x')):
            self.assertIsNone(edit_run.start(self.run_row, self.plan, self.chapters, note=notes.extend))
        self.assertEqual(len(notes), 2)

    def test_the_genre_of_the_playbook_comes_first(self):
        plan = {**self.plan, 'youtuber': {'genre': 'true_crime'}}
        self.assertEqual(edit_run.start(self.run_row, plan, self.chapters).style['genre'], 'true_crime')
        self.assertEqual(self.start().style['genre'], 'unsolved_mystery')

    def test_the_host_has_no_payoff(self):
        edit = self.start()
        payoffs = {(number + 1, index) for number, index in edit.payoffs}
        self.assertEqual(len(payoffs), 3)
        self.assertFalse(payoffs & {(number, index) for number, lines in edit.turns.items() for index in lines})
        self.assertEqual(edit.hosted(0, {7}), edit.turns[1])

    def test_a_reveal_row_belongs_to_its_beat_by_number(self):
        edit = self.start()
        self.assertEqual(set(edit.reveals), {1, 2, 3})
        self.assertEqual(edit.reveals[2]['treatment'], 'full')  # The strongest one.
        self.assertTrue(edit.reveals[2]['victim'])
        self.assertFalse(edit.reveals[2]['burst'])


class ChapterTest(Made):
    def setUp(self):  # What a card looks like is tests/test_youtuber_cards.py's: here nothing is drawn.
        def cards_of(rows, folder, style, *, voice_start=0.0, **more):
            return [cards.card_shot({'seconds': row['end'] - row['start'], 'file': self.files[0], 'card': f"{row['type']}_card",
                                     'reason': row['type']}, voice_start + row['start'], row['line']) for row in rows]
        bed = {'file': self.files[1], 'card': 'end_bed', 'reason': 'end', 'seconds': 14.5}
        for target, name, fake in ((cards_plan, 'make_cards', cards_of), (cards, 'end_bed', lambda *a, **k: dict(bed))):
            patch = mock.patch.object(target, name, side_effect=fake)
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_whole_first_video(self):
        edit = self.start()
        for number, row in enumerate(VIDEO['chapters'], 1):
            made, plan = self.chapter(edit, number)
            self.assertIsNotNone(made, edit.said_notes)
            shots = made['shots']
            edit_run.check_shots(shots, plan['duration'])
            self.assertTrue(all(shot.get('zoom') for shot in shots if shot['kind'] == 'presenter'))
            for shot in shots:  # A drawn card moves by itself, everything still gets a move.
                self.assertEqual('camera' in shot, shot['kind'] == 'picture', shot)
            self.assertEqual(len(made['rows']), len(shots))
            self.assertTrue(all(at < plan['duration'] and Path(file).is_file() for at, file in made['schedule']))
            self.assertEqual(' '.join(cue['text'] for cue in made['cues']).split(),
                             ' '.join(word[0] for word in row['words']).split())
            json.dumps(made['rows'])  # shots1.json
        self.assertTrue(shots[-1].get('end_bed'))
        self.assertAlmostEqual(shots[-1]['end'], plan['duration'], places=3)
        self.assertTrue(all(row.get('estimate') for row in edit.words))
        self.assertFalse([note for note in edit.notes() if 'old way' in note])

    def test_the_same_run_is_edited_the_same_way(self):
        first, second = (self.chapter(self.start(), 1)[0] for _ in range(2))
        self.assertEqual(json.dumps(first, default=str), json.dumps(second, default=str))

    def test_a_failed_chapter_leaves_no_trace(self):
        edit = self.start()
        before = json.dumps(edit._remember(), default=str, sort_keys=True)
        with mock.patch.object(edit_run.host_plan, 'place_box', side_effect=RuntimeError('broken')):
            self.assertIsNone(self.chapter(edit, 1)[0])
        self.assertEqual(json.dumps(edit._remember(), default=str, sort_keys=True), before)
        self.assertIn('Chapter 1 was cut the old way', ' '.join(edit.notes()))
        edit.supply()  # Its real pictures were not counted: no note may say there were none.
        self.assertNotIn('were shown', ' '.join(edit.notes()))
        self.assertIsNotNone(self.chapter(edit, 1)[0])

    def test_a_missing_picture_file_is_found_before_the_render(self):
        row = VIDEO['chapters'][1]
        files = self.pictures(row)
        files[5] = str(self.work / 'gone.png')
        with mock.patch.object(moves, 'plan_moves', side_effect=lambda shots, *a, **k: shots):
            self.assertIsNone(self.chapter(self.start(), 2, files=files)[0])

    def test_no_label_over_a_card_and_no_card_over_a_reveal(self):
        edit = self.start()
        made, plan = self.chapter(edit, 1)
        over = [shot for shot in made['shots'] if shot.get('card')]
        for row in made['labels']:
            self.assertFalse([shot for shot in over if row['start'] < shot['end'] and row['end'] > shot['start']])
        for shot in made['shots']:
            if shot.get('reason') == 'reveal':
                self.assertIsNone(shot.get('card'))
                self.assertFalse(shot.get('corner'))

    def test_a_label_the_budget_drops_is_not_counted_as_shown(self):
        edit = self.start()
        drop = lambda events, style, **more: ([event for event in events if 'label' not in event],  # noqa: E731
                                              [{**event, 'why': 'test'} for event in events if 'label' in event])
        with mock.patch.object(edit_run.budget, 'edit_budget', side_effect=drop):
            made, _ = self.chapter(edit, 1)
        self.assertEqual((made['labels'], edit.shown), ([], {}))
        made, _ = self.chapter(self.start(), 1)
        self.assertTrue(made['labels'])


class RepeatsTest(Made):
    def edit_list(self, *names):
        files = Files(names)
        files.real = {}
        return files

    def test_a_repeat_is_painted_once_more_and_else_given_up(self):
        a, b, c = self.files[:3]
        for made, wanted in (([c], [a, None, c]), ([a], [a, None, None]), ([None], [a, None, None])):
            edit = self.start()
            files = self.edit_list(a, None, str(self.work / 'again.png'))
            Image.open(a).save(files[2])
            asked = []
            edit.repeats(files, ['one', None, 'three'], 1, lambda prompts, seeds: asked.append(prompts) or made)
            self.assertEqual(list(files), wanted)
            self.assertEqual(len(asked), 1)
            self.assertTrue(asked[0][0].endswith('three'))

    def test_a_failure_keeps_every_picture(self):
        edit, files = self.start(), self.edit_list(self.files[0], self.files[1])
        with mock.patch.object(edit_run.pictures, 'repaint_plan', side_effect=RuntimeError('x')):
            edit.repeats(files, ['one', 'two'], 1, None)
        self.assertEqual(list(files), self.files[:2])

    def test_a_clip_from_our_time_is_refused_and_a_plain_one_kept(self):
        edit = self.start()
        self.assertIn('ski resort', edit.fault({'want': 'a bare slope in snow'}, {'about': 'snow, ski resort, mountain'}))
        self.assertEqual(edit.fault({'want': 'a bare slope in snow'}, {'about': 'snow, mountain, wind'}), '')
        with mock.patch.object(edit_run.pictures, 'stock_fault', side_effect=RuntimeError('x')):
            self.assertEqual(edit.fault({'want': 'x'}, {}), '')


class ShortsTest(unittest.TestCase):
    def test_a_fear_short_refuses_what_does_not_belong(self):
        short = {'title': 'The empty tent', 'era': '1959', 'region': 'northern Ural Mountains', 'mood': 'dread'}
        fault = edit_run.short_fault(short, 'fear')
        self.assertIn('ski resort', fault({'want': 'snowy slope'}, {'about': 'ski resort, snow'}))
        self.assertEqual(fault({'want': 'snowy slope'}, {'about': 'snow, slope'}), '')
        self.assertIsNone(edit_run.short_fault(short, 'explainer'))


class OneSourceTest(Made):
    """Where the modules meet."""

    def test_word_times_moved_twice_do_not_move_again(self):
        for row in VIDEO['chapters']:  # hear() moves them once, cut_plan asks again.
            once = cutplan.retime(words_of(row), row['quiet'])
            self.assertEqual(once, cutplan.retime(once, row['quiet']))

    def test_one_pause_a_line_and_the_treatment_decides(self):
        edit = self.start()
        for number, chapter in enumerate(self.chapters):
            today = [0.6] * len(edit_run.chapter_lines(chapter))
            pauses = edit.pauses(chapter, today)
            self.assertEqual(len(pauses), len(today))
            index = -1
            for segment in chapter['segments']:
                index += len(segment['lines'])
                row = edit.reveals.get(segment.get('chill'))
                if row and row['pause'] and index + 1 < len(today):
                    self.assertAlmostEqual(pauses[index], row['pause'], places=2)
        self.assertEqual(edit.pauses(self.chapters[0], [0.6]), [0.6])  # The wrong length: today's list, and a note.
        self.assertIn('the pauses', ' '.join(edit.notes()))

    def test_the_ending_is_counted_once(self):
        edit = self.start()
        for closing in (0.6, 1.4):
            narration = {'lines': [{'start': 0.0, 'end': 50.0}], 'duration': 50.0 + closing}
            self.assertAlmostEqual(narration['duration'] + edit.tail(narration, 12.0), cards.end_times(50.0, STYLE)['duration'], places=2)
        self.assertEqual(edit.tail({'lines': []}, 12.0), 12.0)

    def test_a_card_keeps_its_own_motion(self):
        card = cards.card_shot({'seconds': 3.0, 'file': self.files[0], 'card': 'number_card', 'reason': 'number'}, 2.0, 0)
        shots = [{'start': 0.0, 'end': 2.0, 'kind': 'picture', 'file': self.files[1], 'line': 0}, card]
        with mock.patch.object(moves, 'locked_off', side_effect=AssertionError('a card is not looked at')):
            made = moves.plan_moves(shots, ['One.'], STYLE)
        self.assertIn('camera', made[0])
        self.assertNotIn('camera', made[1])
        self.assertIsNone(moves.camera_for(made[1]))

    def test_every_card_the_planner_proposes_has_a_place_in_the_budget(self):
        known = set(budget.TEXT) | set(budget.KEPT) | set(editstyle.get(STYLE, 'long.budget.heavy'))
        self.assertLessEqual(set(cards_plan.EVENTS.values()), known)
        for name in ('number_card', 'quote_card', 'timeline_card', 'document_card', 'map_card'):
            self.assertIn(name, editcheck.CARDS)
            self.assertIn(name, edit_run.CARD_KINDS)

    def test_the_rows_say_how_a_shot_was_filmed(self):
        shot = {'start': 0.0, 'end': 2.0, 'kind': 'picture', 'file': 'a.png', 'line': 0, 'camera': {'kind': 'push_in'}, 'zoom': 1.0}
        row = editcheck.shot_rows([shot], ['One.'], 5.0)[0]
        self.assertEqual((row['move'], row['camera'], row['start']), ('push_in', {'kind': 'push_in'}, 5.0))


class TreatedSoundTest(unittest.TestCase):
    """soundstyle.treat_design: the sound of a beat follows the same row as its picture and its pause."""
    EFFECTS = {name: [str(ROOT / 'assets' / 'generated' / f'{name}.wav')] for name in ('boom', 'cluster', 'wind', 'heartbeat')}

    def design(self, *points, strongest=0):
        beats = [{'n': n, 'P': at, 'start': at - 3.0, 'strongest': n == strongest} for n, at in enumerate(points, 1)]
        return longedit.chill_design(900.0, beats, self.EFFECTS, minutes=15)

    def near(self, design, point):
        return ([event for event in design['events'] if point - 12.5 < event['time'] < point + 3], [duck for duck in design['ducks']
                if point - 2 <= duck[0] <= point], [build for build in design['builds'] if point - 13 < build[0] < point])

    def rows(self, **rows):
        return {int(key[1:]): row for key, row in rows.items()}

    FULL = {'treatment': 'full', 'elements': budget.FULL, 'boom_delay': 0.4}

    def test_a_light_beat_is_quiet_and_a_full_one_whole(self):
        design = self.design(100.0, 300.0, 500.0, strongest=2)
        light = {'treatment': 'light', 'elements': ('hold',), 'boom_delay': None}
        thin = {'treatment': 'light', 'elements': ('thin_music',), 'boom_delay': None}
        before = copy.deepcopy(design)
        made = soundstyle.treat_design(design, self.rows(n1=light, n2=self.FULL, n3=thin), STYLE, effects=self.EFFECTS)
        self.assertEqual(design, before)
        self.assertEqual(self.near(made, 100.0), ([], [], []))
        events, ducks, builds = self.near(made, 300.0)
        self.assertEqual([event['time'] for event in events if event['kind'] == 'boom'], [300.4])
        self.assertEqual((len(ducks), len(builds)), (1, 1))
        events, ducks, builds = self.near(made, 500.0)
        self.assertEqual((events, builds, ducks), ([], [], [(498.5, 503.0, -4.0)]))
        self.assertEqual(made['voice'], [(297.0, 300.0)])
        self.assertEqual(soundstyle.style_dips(made['ducks'], STYLE)[-1][2], -4.0)

    def test_no_boom_beside_a_victim_whatever_the_old_turn_says(self):
        made = soundstyle.treat_design(self.design(100.0, 300.0, strongest=2), self.rows(n2={**self.FULL, 'boom_delay': None}),
                                       STYLE, effects=self.EFFECTS)
        self.assertFalse([event for event in self.near(made, 300.0)[0] if event['kind'] == 'boom'])

    def test_a_full_beat_the_old_rules_found_crowded_is_whole_again(self):
        design = self.design(100.0, 150.0, 400.0, strongest=3)
        self.assertEqual(self.near(design, 150.0)[2], [])
        light = {'treatment': 'light', 'elements': ('plain',), 'boom_delay': None}
        made = soundstyle.treat_design(design, self.rows(n1=light, n2=self.FULL, n3=self.FULL), STYLE, effects=self.EFFECTS)
        _, ducks, builds = self.near(made, 150.0)
        self.assertEqual((len(ducks), len(builds)), (1, 1))
        self.assertAlmostEqual(ducks[0][1], 156.0)

    def test_without_a_style_or_rows_nothing_changes(self):
        design = self.design(100.0, 300.0)
        self.assertIs(soundstyle.treat_design(design, {1: self.FULL}, None), design)
        self.assertIs(soundstyle.treat_design(design, {}, STYLE), design)
        same = soundstyle.treat_design(design, {9: self.FULL}, STYLE, effects=self.EFFECTS)
        self.assertEqual((same['events'], same['ducks'], same['builds']), (design['events'], design['ducks'], design['builds']))


if __name__ == '__main__':
    unittest.main()
