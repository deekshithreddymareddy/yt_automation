"""The cut of a told story after its first review: no photo stands still for twenty seconds, no double image of one place, the map
goes along while the going is told, and the check judges a story by a story's rules."""
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

from youtuber import cutplan, edit_run, editcheck, editstyle, moves, scene_look  # noqa: E402
import test_story_look as look  # noqa: E402

PHOTO, STYLE = look.PHOTO, look.STYLE


def said(text: str, start: float, each: float = 0.4) -> list[dict]:
    return [{'word': word, 'start': start + place * each, 'end': start + (place + 0.85) * each} for place, word in enumerate(text.split())]


LONG = ('He walked down from the light that morning, with the wind at his back, past the two sheds and the wall, and he counted every '
        'step of it, all one hundred and sixty, because nobody else was there to do it')


class CloserLookTests(unittest.TestCase):
    def cut(self, end=20.0, mark=None, offset=60.0, held=(), may=None, spoken=None, **more):
        shot = {'start': 0.0, 'end': end, 'kind': 'picture', 'file': 'a.jpg', 'line': 0, 'reason': None, **more}
        return cutplan.closer_looks([shot], [mark or {}], said(LONG, 0.1), spoken=spoken or end, offset=offset, held=held, may=may)

    def test_a_long_line_is_not_one_still(self):
        """One sentence of 20 s once stood on one photo for 20 s."""
        parts = self.cut(15.4)
        self.assertGreaterEqual(len(parts), 2)
        self.assertEqual((parts[0]['start'], parts[-1]['end']), (0.0, 15.4))
        for one, two in zip(parts, parts[1:]):
            self.assertEqual(one['end'], two['start'])
            self.assertNotEqual(one.get('closer'), two.get('closer'))  # Clearly another framing, never the same one again.
        self.assertLessEqual(max(part['end'] - part['start'] for part in parts), cutplan.STORY_LONGEST[''] + 1.5)
        self.assertGreaterEqual(min(part['end'] - part['start'] for part in parts), cutplan.STORY_PART)

    def test_it_is_cut_on_a_breath_and_never_in_a_word(self):
        words = said(LONG, 0.1)
        for part in self.cut(15.4)[1:]:
            self.assertFalse([word for word in words if word['start'] < part['start'] - 0.01 and word['end'] > part['start'] + 0.03])
            before = max((word for word in words if word['end'] <= part['start'] + 0.03), key=lambda word: word['end'])
            self.assertTrue(before['word'].endswith(','), before)

    def test_a_long_line_goes_on_to_other_photos_of_the_place(self):
        # The fifth trial showed 60 pictures in ten minutes, 32 of them for nine seconds or more, and left 48 real photos unused.
        shot = {'start': 0.0, 'end': 15.4, 'kind': 'picture', 'file': 'a.jpg', 'line': 0, 'reason': None, 'dissolve': 0.7, 'real': {'file': 'a.jpg'}}
        others = [{'file': 'b.jpg', 'key': 'b', 'licence': {'author': 'B'}}, {'file': 'c.jpg', 'key': 'c', 'licence': {'author': 'C'}}]
        asked = []
        def views(one, count):  # noqa: E306
            asked.append(count)
            return others[:count]
        parts = cutplan.closer_looks([shot], [{}], said(LONG, 0.1), spoken=15.4, offset=60.0, may=lambda one: False, views=views)
        self.assertEqual([part['file'] for part in parts], ['a.jpg', 'b.jpg', 'c.jpg'][:len(parts)])
        self.assertGreaterEqual(len(parts), 2)
        self.assertEqual(asked, [2])
        for part, other in zip(parts[1:], others):
            self.assertEqual(part['real'], other)      # Its own maker is credited.
            self.assertNotIn('closer', part)
            self.assertNotIn('dissolve', part)
            self.assertFalse(part.get('callback'))
        self.assertEqual((parts[0]['start'], parts[-1]['end']), (0.0, 15.4))
        short = cutplan.closer_looks([{**shot, 'end': 5.0}], [{}], said(LONG, 0.1), spoken=5.0, offset=60.0, views=views)
        self.assertEqual((len(short), asked), (1, [2]))  # A short line asks for none.

    def test_the_other_views_are_real_ones_of_its_place_and_each_is_shown_once(self):
        with tempfile.TemporaryDirectory() as folder:
            def record(name, **more):
                path = Path(folder) / f'{name}.jpg'
                path.write_bytes(b'x')
                return {'file': str(path), 'key': name, 'kind': 'photo', 'is_person': False, 'victim': False, **more}
            cliff, person = record('cliff', more=[record('steps'), record('rail')]), record('him', is_person=True, more=[record('hill')])
            edit = SimpleNamespace(cuts={})
            views = edit_run.Edit._other_views(edit, {0: cliff, 2: person}, ['the cliffs', 'a ship on a grey sea', 'a man', 'a bed in a room'])
            names = lambda shot, count: [row['key'] for row in views(shot, count)]  # noqa: E731
            self.assertEqual(names({'line': 2, 'real': person}, 2), [])          # Nobody's portrait turns into a hill.
            walked = record('crew', is_person=True, more=[record('dune', cutaway=True), record('rock')])
            self.assertEqual(names({'line': 2, 'real': walked}, 2), ['dune'])   # ...but the crew cuts to the ground they walked on.
            self.assertEqual(names({'line': 0, 'real': cliff}, 1), ['steps'])
            self.assertEqual(names({'line': 3}, 1), [])                          # A painted bed stays: its room is not the cliff.
            self.assertEqual(names({'line': 1}, 2), ['rail', 'hill'])            # A painted ship gives way to the real place.
            self.assertEqual(names({'line': 0, 'real': cliff}, 2), [])

    def test_the_first_picture_of_the_video_goes_sooner(self):
        self.assertEqual(len(self.cut(6.2)), 1)
        first = self.cut(6.2, offset=0.0)
        self.assertEqual(len(first), 2)
        self.assertLessEqual(first[0]['end'], 5.6)

    def test_the_biggest_scene_may_hold_longer_and_a_silence_is_left_alone(self):
        self.assertEqual(len(self.cut(8.6, {'big': True})), 1)
        self.assertGreater(len(self.cut(8.6)), 1)
        for part in self.cut(15.4, held=[(2.0, 12.5)])[1:]:
            self.assertGreater(part['start'], 12.5)

    def test_a_painted_picture_moves_closer_once_and_only_a_little(self):
        """The first told story kept painted pictures of 1344 pixels on screen for up to 23 seconds."""
        parts = self.cut(15.4, may=lambda shot: 'little')
        self.assertEqual([part.get('closer') for part in parts], [None, cutplan.STORY_LITTLE[0]])
        with tempfile.TemporaryDirectory() as box:
            painted = Path(box) / 'painted.png'
            cv2.imwrite(str(painted), look.coast(1344, 768))
            self.assertEqual(edit_run.Edit._has_detail(None, {'file': str(painted)}), 'little')
            self.assertFalse(edit_run.Edit._has_detail(None, {'file': str(painted), 'real': {'kind': 'photo'}}))

    def test_what_may_not_be_shown_closer_stays_whole(self):
        self.assertEqual(len(self.cut(15.4, may=lambda shot: False)), 1)
        self.assertEqual(len(self.cut(15.4, kind='clip')), 1)

    def test_only_a_large_photo_without_a_face_is_shown_closer(self):
        with tempfile.TemporaryDirectory() as box:
            large, small = Path(box) / 'large.png', Path(box) / 'small.png'
            cv2.imwrite(str(large), look.coast(1920, 1080))
            cv2.imwrite(str(small), look.coast(1280, 720))
            may = lambda path, **real: edit_run.Edit._has_detail(None, {'file': str(path), 'real': real})
            self.assertTrue(may(large))
            self.assertFalse(may(small))
            self.assertFalse(may(large, is_person=True))
            with mock.patch.object(edit_run.moves, '_face_of', return_value=((0.5, 0.5), 0.2)):
                self.assertFalse(may(large))

    def test_the_video_ends_on_the_whole_place(self):
        parts = self.cut(28.0, spoken=15.4)
        self.assertGreater(len(parts), 1)
        self.assertNotIn('closer', parts[-1])
        self.assertIn('closer', parts[-2])

    def test_a_third_part_is_the_whole_picture_again_and_not_the_closer_look_a_little_wider(self):
        """A dawn over the desert was cut from 1.45 to 1.22 times nearer: the same view twice, with a jump between them."""
        parts = self.cut(19.6)
        self.assertEqual([part.get('closer') for part in parts], [None, 1.45, None])

    def test_two_views_of_one_place_are_cut_not_mixed(self):
        lines = [{'text': f'Line number {number} is said here.', 'start': number * 5.0, 'end': number * 5.0 + 4.7} for number in range(4)]
        def dissolves(places):
            marks = [{'scene': number, 'where': place, 'opens': True, 'big': False, 'moving': False} for number, place in enumerate(places)]
            shots = cutplan.story_shots(lines, [f'{number}.jpg' for number in range(4)], marks, reals={number: PHOTO for number in range(4)}, duration=20.0, state={})
            self.assertEqual(len(shots), 4)
            return [bool(shot.get('dissolve')) for shot in shots]
        self.assertEqual(dissolves(['the pier', 'The pier', 'the hill', 'the hill']), [False, False, True, False])


class CloserCameraTests(unittest.TestCase):
    def move(self, size, spot, closer=1.45, **more):
        whole = moves.story_move(size, 6.0, rng=random.Random(3), seed=4, **more)
        return whole, moves.closer_move(whole, size, closer, spot, whole['kind'])

    def test_it_is_closer_and_stays_inside_the_photo(self):
        for size in ((1920, 1080), (1600, 1200), (3000, 900), (1500, 2000)):
            for spot in ((0.5, 0.5), (0.02, 0.9), (0.98, 0.05)):
                whole, near = self.move(size, spot)
                wide = scene_look.fit_path(whole, *size)
                rows = scene_look.fit_path(near, *size)
                self.assertLess(rows[:, 2].max(), 0.75 * wide[:, 2].max())
                for left, top, across in rows:
                    self.assertGreaterEqual(min(left, top), -0.01)
                    self.assertLessEqual(left + across, size[0] + 0.01)
                    self.assertLessEqual(top + across * 9 / 16, size[1] + 0.01)
                self.assertNotIn('depth', near)
                self.assertGreater(abs(rows[0][2] - rows[1][2]), 20)  # It moves too.

    def test_no_photo_looks_frozen(self):
        """At the edge of the screen a big scene moved under 4 pixels a second."""
        for mode in ('big', '', 'moving'):
            for number in range(12):
                move = moves.story_move((1920, 1080), 10.0, mode=mode, rng=random.Random(number), seed=number)
                first, last = scene_look.fit_path(move, 1920, 1080)
                scale = 1920 / first[2]
                way = max(abs((first[0]) - (last[0])), abs((first[0] + first[2]) - (last[0] + last[2]))) * scale
                self.assertGreaterEqual(way / 10.0, 5.0, (mode, move['kind']))


class WholeChapterTests(look.ChapterTest):
    """The same chapter as test_story_look's, looked at for this review's findings (its own tests are not run twice)."""

    def test_a_held_moment_has_no_swell_no_boom_and_no_quick_cuts(self):
        edit, _ = self.edit(look.tell(look.ROWS)[0])
        edit.beats = [{'n': 1, 'strongest': True}]
        edit.chapters[0]['segments'][8]['chill'] = 1
        self.assertEqual([(row['treatment'], row['elements'], row['burst'], row['boom_delay'], row['pause']) for row in edit._reveals().values()],
                         [('light', ('thin_music',), False, None, None)])

    def test_no_seconds_are_counted_for_cards_a_story_does_not_have(self):
        story = look.tell(look.ROWS)[0]
        chapters = [{'title': 'x', 'segments': [{'lines': ['One two three four.'], 'pictures': ['x']}]} for _ in range(3)]
        plan = {'genre': 'fear', 'youtuber': {'genre': 'unsolved_mystery'}, 'story': story}
        with mock.patch.dict('os.environ', {'STORY_HOST': 'none'}):
            edit = edit_run.start({'id': 'r', 'look': 'presenter', 'genre': 'fear'}, plan, chapters, clips=7)
        self.assertAlmostEqual(edit.at[2, 0], 8 / edit_run.WPS, delta=0.01)

    def test_the_camera_stands_still_in_the_silence_that_ends_a_chapter(self):
        """A [pause] before a scene's first line is spoken as the end of the chapter before it."""
        for pause in (True, False):
            whole = edit_run.Edit._story_chapter

            def with_next(edit, *args, pause=pause, **options):
                edit.marks = [*edit.marks, [{'pause': pause, 'where': '', 'opens': True}]]
                return whole(edit, *args, **options)
            with mock.patch.object(edit_run.Edit, '_story_chapter', with_next):
                _, out, lines = self.made(tail=1.2)
            middle = lines[-1]['end'] + 0.6
            locked = any(shot['start'] + a <= middle <= shot['start'] + b for shot in out['shots'] for a, b in shot['camera']['locks'])
            self.assertEqual(locked, pause)

    def test_the_map_goes_with_the_words_that_say_he_goes(self):
        places = [{'name': 'Pier', 'lat': 58.2, 'lon': -6.7}, {'name': 'Island', 'lat': 58.3, 'lon': -7.6}]
        asked = []

        def card(stops, route, seconds, style, output, **more):
            asked.append((stops, seconds, Path(output).name))
            return None
        with mock.patch.object(edit_run, '_map_ready', return_value=True), mock.patch.object(edit_run.cards, 'map_card', side_effect=card):
            self.made(places=places)
        self.assertTrue(asked)
        for stops, seconds, name in asked:
            self.assertLessEqual(seconds, edit_run.STORY_MAP_SECONDS[1])
            self.assertLess(stops[-1]['at'], seconds - 1.0)
            line = int(name.split('travel')[1].split('.')[0])
            self.assertRegex(look.ROWS[line][3], cutplan.MOVING)
        still = [(scene, where, seconds, text.replace('He walked up and down the deck', 'He sat on the deck').replace('The boat left before', 'It was over before')
                  .replace('He climbed the steps', 'He stood there')) for scene, where, seconds, text in look.ROWS]
        asked.clear()
        with mock.patch.object(look, 'ROWS', still), mock.patch.object(edit_run, '_map_ready', return_value=True), \
                mock.patch.object(edit_run.cards, 'map_card', side_effect=card):
            self.made(places=places)
        self.assertEqual(asked, [])  # Nobody says that he goes: no map stops the story.


for name in [name for name in dir(look.ChapterTest) if name.startswith('test_')]:
    setattr(WholeChapterTests, name, None)


class StoryCheckTests(unittest.TestCase):
    def test_a_video_without_pictures_is_said_and_does_not_break_the_check(self):
        note = editcheck.Notes()
        editcheck._moves(note, [{'start': 0.0, 'end': 9.0, 'kind': 'unknown'}], {'keys': False}, True)
        editcheck._moves(note, [{'start': 0.0, 'end': 9.0, 'kind': 'host'}], {'keys': False}, True)
        self.assertEqual(note.missing['share_of_shots_with_no_motion'], 'no pictures are shown')

    def rows(self, story, **values):
        measures = {'value': values, 'basis': {key: 'measured' for key in values}, 'where': {key: [] for key in values}, 'missing': {}}
        return {row['metric']: row['status'] for row in editcheck.verdict(measures, editstyle.load('fear'), story=story)}

    def test_a_story_is_not_failed_for_what_it_leaves_out_on_purpose(self):
        values = {'host_full_frame_share': 0.0, 'longest_framing_s': 14.0, 'first_shot_s': 5.2, 'shot_median_s': 6.5, 'runtime_in_holds_of_8s_or_more': 0.4}
        told, other = self.rows(True, **values), self.rows(False, **values)
        for metric in values:
            self.assertIn(told[metric], ('pass', 'skip'), metric)
            self.assertIn(other[metric], ('fail', 'warn'), metric)
        self.assertEqual(self.rows(True, longest_framing_s=21.0)['longest_framing_s'], 'fail')

    def test_the_owners_share_of_real_pictures_counts_for_a_story_too(self):
        rows = {row['id']: row['status'] for row in editcheck.verdict({'value': {'ai_share_of_picture_time': 0.4}, 'basis': {'ai_share_of_picture_time': 'measured'},
                                                                       'where': {'ai_share_of_picture_time': []}, 'missing': {}}, editstyle.load('fear'), story=True)}
        self.assertEqual(rows['K37'], 'fail')

    def test_a_second_move_on_a_held_picture_is_the_one_the_next_picture_follows(self):
        rows = [{'start': 0.0, 'end': 4.0, 'source': 'ai', 'picture': 'a.png', 'move': 'push_in'},
                {'start': 4.0, 'end': 9.0, 'source': 'ai', 'picture': 'a.png', 'move': 'pull_out'},
                {'start': 9.0, 'end': 14.0, 'source': 'ai', 'picture': 'b.png', 'move': 'push_in'},
                {'start': 14.0, 'end': 19.0, 'source': 'ai', 'picture': 'c.png', 'move': 'push_in'}]
        note = editcheck.Notes()
        editcheck._moves(note, editcheck.normal_shots(rows), None, True)
        self.assertEqual(note.value['same_move_twice_in_a_row'], 1)  # b then c, not a then b.
        self.assertIn('0:09', note.where['same_move_twice_in_a_row'][0])
        ending = editcheck.Notes()  # The last picture goes on moving while it grows dark: one move, not two.
        editcheck._moves(ending, editcheck.normal_shots([rows[2], {**rows[2], 'start': 14.0, 'end': 27.0, 'end_bed': True}]), None, True)
        self.assertEqual(ending.value['same_move_twice_in_a_row'], 0)

    def test_strangers_are_never_shown_as_a_person_of_the_story(self):
        """Three men of an American oyster boat were on the screen for "McCormack and his men"."""
        story = SimpleNamespace(names=['Joseph Moore', 'McCormack'])
        ask = lambda line, **clip: edit_run.Edit._stranger(story, line, clip)  # noqa: E731
        self.assertTrue(ask('McCormack and his men had been sitting there all that time.', people=True, real_film=True))
        self.assertTrue(ask("It was in Moore\u2019s letter.", about='man, writing, letter'))
        self.assertFalse(ask('The men had been sitting there all that time.', people=True, real_film=True))
        self.assertFalse(ask('McCormack looked at the sea.', real_film=True, about='archive film, 1922: Men of the sea'))
        self.assertFalse(ask('McCormack looked at the sea.', about='sea, waves, storm'))

    def test_the_last_picture_going_dark_is_the_room_for_the_end_screen(self):
        shots = [{'start': 0.0, 'end': 20.0, 'kind': 'archive', 'picture': 'a.jpg'}, {'start': 20.0, 'end': 34.0, 'kind': 'archive', 'picture': 'a.jpg', 'end_bed': True}]
        for story, room in ((True, 14.0), (False, 0.0)):
            note = editcheck.Notes()
            editcheck._ending(note, [dict(shot) for shot in shots], 19.0, 34.0, editstyle.load('fear'), story=story)
            self.assertEqual(note.value['end_bed_s'], room)
        # The shot list names the end as a row of its own with the same picture: it stays its own shot.
        rows = [{'start': 0.0, 'end': 9.0, 'source': 'ai', 'picture': 'a.png'}, {'start': 9.0, 'end': 20.0, 'source': 'ai', 'picture': 'a.png'},
                {'start': 20.0, 'end': 34.0, 'source': 'ai', 'picture': 'a.png', 'end_bed': True}]
        self.assertEqual([(shot['start'], shot['end'], bool(shot.get('end_bed'))) for shot in editcheck.normal_shots(rows)],
                         [(0.0, 20.0, False), (20.0, 34.0, True)])


class TestCloserLookKeepsItsSubject(unittest.TestCase):
    """29 December 2026: over "the last flight" the camera went closer to the smoke, and the small bomber above it was gone."""

    class Look:
        """A clip checker that sees an airplane where the picture is white, and a landscape elsewhere."""

        def __init__(self, thing='an airplane'):
            self.thing, self.asked = thing, 0

        def logits(self, pictures, texts):
            self.asked += 1
            rows = np.full((len(pictures), len(texts)), -12.0)
            for row, picture in zip(rows, pictures):
                row[next(n for n, text in enumerate(texts) if self.thing in text)] = -2.0 if (picture > 250).sum() > 300 else -9.0
            return rows

    def picture(self):
        picture = np.full((900, 1600, 3), 90, np.uint8)
        picture[60:110, 1300:1420] = 255
        return picture

    def test_the_camera_goes_to_the_thing_the_old_spot_leaves_out(self):
        from youtuber import moves
        x, y = moves.subject_spot(self.picture(), 1.45, (0.34, 0.62), self.Look())
        self.assertGreater(x, 0.6)
        self.assertLess(y, 0.4)

    def test_a_man_on_his_parachute_is_a_subject(self):
        """Over "they all believe they're over the sea" the camera went to the houses far below, and the parachute was out of the picture."""
        from youtuber import moves
        x, y = moves.subject_spot(self.picture(), 1.45, (0.34, 0.62), self.Look('a parachute'))
        self.assertGreater(x, 0.6)
        self.assertLess(y, 0.4)
        self.assertEqual(moves.SUBJECTS[moves.SUBJECTS_KEPT], 'a mountain')  # What follows is only there so that a landscape is called one.

    def test_a_view_that_shows_it_already_a_landscape_and_no_checker_stay(self):
        from youtuber import moves
        self.assertEqual(moves.subject_spot(self.picture(), 1.45, (0.66, 0.38), self.Look()), (0.66, 0.38))
        self.assertEqual(moves.subject_spot(self.picture(), 1.45, (0.34, 0.62), self.Look('an empty landscape')), (0.34, 0.62))
        self.assertEqual(moves.subject_spot(self.picture(), 1.45, (0.34, 0.62)), (0.34, 0.62))


if __name__ == '__main__':
    unittest.main()
