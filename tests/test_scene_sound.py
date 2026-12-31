"""What a told story sounds like (youtuber/scene_sound.py). The faults of 29 December 2026: waves under the desert, a quiet room under flying bombers, and
no engine and no step in nine minutes. Offline: words only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from youtuber import editstyle, scene_sound, soundstyle  # noqa: E402

STYLE = {}
DESERT, BOMBER, DIARY = 'Sand dunes of the Great Sand Sea in Libya', 'A B-24 bomber in flight over the sea, 1943', 'A page of a diary'


def shot(start, end, want, say='', chapter=0.0, **more):
    return {'start': start, 'end': end, 'want': want, 'say': say, 'chapter': chapter, 'kind': 'picture', **more}


def kinds(rows):
    return [row['kind'] for row in rows]


class Places(unittest.TestCase):
    def test_where_a_description_is_set(self):
        for want, sound in ((DESERT, 'wind'), (BOMBER, 'plane'), ('archive film: B-24 bombers in formation', 'plane'), ('Waves breaking on a beach', 'sea'),
                            ('Dense jungle in Brazil', 'jungle'), ('The parlour of the house, 1892', 'room'), ('A mountain stream', 'stream'),
                            ('A street in Fall River, 1892', 'horses'), ('A street in Chicago, 1935', 'traffic')):
            self.assertEqual((scene_sound.place(want) or ('none',))[0], sound, want)

    def test_what_only_sounds_like_a_place(self):
        for want, wrong in ((DESERT, 'sea'), ('Smooth sand shimmering like a calm open sea', 'sea'), ('A lantern left burning on a table', 'fire'),
                            ('The wreck of the bomber on the sand', 'plane'), ('Soluch Field at night', 'forest_night'), ('A portrait of the pilot', 'plane')):
            self.assertNotEqual((scene_sound.place(want) or ('none',))[0], wrong, want)

    def test_a_label_of_old_film_is_no_quiet_room(self):
        self.assertIsNone(scene_sound.place('archive film: a map is unrolled'))


class Deeds(unittest.TestCase):
    def test_steps_on_the_ground_they_walk_on(self):
        for want, sound in ((DESERT, 'steps'), ('Deep snow on the slope', 'steps_snow'), ('A forest path', 'steps_leaves'), ('The stairs of the house', 'steps_wood')):
            self.assertEqual(scene_sound.deed('They start walking north.', want), sound, want)

    def test_no_steps_where_nobody_walks(self):
        for say, want in (("They can't walk on.", DESERT), ('Let me walk you through it.', DESERT), ('He walks to the back.', BOMBER), ('The plane climbs into the sky.', DESERT)):
            self.assertIsNone(scene_sound.deed(say, want), say)

    def test_the_radio(self):
        self.assertEqual(scene_sound.deed('He calls the tower and asks for a bearing.', BOMBER), 'radio')


class Rows(unittest.TestCase):
    def test_a_place_is_held_until_the_story_leaves_it(self):
        found = scene_sound.rows([shot(0, 8, BOMBER), shot(8, 14, DIARY), shot(14, 20, BOMBER), shot(20, 30, DESERT)], STYLE)
        self.assertEqual(kinds(found), ['plane', 'wind'])
        self.assertAlmostEqual(found[0]['end'], 20.35, places=2)

    def test_a_new_chapter_begins_anew(self):
        self.assertEqual(kinds(scene_sound.rows([shot(0, 8, DESERT), shot(8, 16, DESERT, chapter=8.0)], STYLE)), ['wind', 'wind'])

    def test_every_sound_lies_well_under_the_voice(self):
        for row in scene_sound.rows([shot(0, 9, BOMBER, 'He calls the tower.'), shot(9, 30, DESERT, 'They start walking.')], STYLE):
            self.assertGreaterEqual(row['under'], 14.5)
            self.assertGreater(min(row['fade_in'], row['fade_out']), 0.3)

    def test_steps_are_short_and_not_always(self):
        found = [row for row in scene_sound.rows([shot(at, at + 10, DESERT, f'They start walking, day {at}.') for at in range(0, 60, 10)], STYLE) if row['kind'] == 'steps']
        self.assertEqual(len(found), 2)
        for row in found:
            self.assertLessEqual(row['end'] - row['start'], scene_sound.DEED_LONGEST + 0.01)

    def test_no_chatting_crowd_under_the_dead(self):
        crowd = next(want for want in ('A crowd of people at the pier', 'A large crowd') if (scene_sound.place(want) or ('',))[0] == 'crowd')
        self.assertEqual(kinds(scene_sound.rows([shot(0, 9, crowd, 'People come to look.')], STYLE)), ['crowd'])
        self.assertEqual(scene_sound.rows([shot(0, 9, crowd, 'All of them died that morning.')], STYLE), [])

    def test_only_what_there_is_a_recording_of(self):
        self.assertEqual(kinds(scene_sound.rows([shot(0, 9, BOMBER), shot(9, 20, DESERT)], STYLE, kinds={'wind'})), ['wind'])

    def test_the_silence_before_a_reveal_stays(self):
        for row in scene_sound.rows([shot(0, 60, DESERT)], STYLE, quiet=[(20.0, 30.0)]):
            self.assertTrue(row['end'] <= 20.0 or row['start'] >= 30.0, row)

    def test_nothing_without_a_style(self):
        self.assertEqual(scene_sound.rows([shot(0, 60, DESERT)], None), [])

    def test_the_share_counts_places_only(self):
        self.assertAlmostEqual(scene_sound.share([{'kind': 'wind', 'start': 0, 'end': 5}, {'kind': 'steps', 'start': 5, 'end': 10}], 10.0), 0.5, delta=0.02)


class OldRules(unittest.TestCase):
    def test_a_sand_sea_and_a_film_label_are_heard_right_there_too(self):
        text = soundstyle.NOT_THAT.sub(' ', 'archive film Great Sand Sea')
        self.assertIsNone(dict(soundstyle.SOUND_WORDS)['sea'].search(text))
        self.assertIsNone(soundstyle.INDOORS.search(text))


class Engines(unittest.TestCase):
    def test_four_engines_are_as_long_and_not_louder_than_one(self):
        from tools import sound_library_build as build
        one = np.random.default_rng(5).normal(0, 0.1, (build.RATE * 2, 2)).astype(np.float32)
        four = build.engines(one, 4)
        self.assertEqual(four.shape, one.shape)
        self.assertAlmostEqual(float(four.std() / one.std()), 1.0, delta=0.25)


class SlowRises(unittest.TestCase):
    def test_the_music_comes_up_before_each_held_moment(self):
        beats = [{'P': 200.0}, {'P': 100.0, 'strongest': True}, {'P': 212.0}, {'P': None}]
        self.assertEqual(soundstyle.slow_rises(beats), [(65.0, 98.5, 4.0), (165.0, 198.5, 2.5)])   # Twelve seconds after another: level.
        self.assertEqual(soundstyle.slow_rises([{'P': 12.0}]), [])
        self.assertEqual(soundstyle.slow_rises(None), [])

    def test_it_is_thin_when_the_moment_lands_and_never_near_the_voice(self):
        import longedit
        rows = soundstyle.style_builds(soundstyle.slow_rises([{'P': 60.0, 'strongest': True}]), editstyle.load('unsolved_mysteries'))
        self.assertLessEqual(max(row[2] for row in rows), 4.0)
        out = np.full((100 * longedit.MIX_RATE, 2), 4000, np.int16)
        longedit._shape_music(out, [(58.5, 60.0 + soundstyle.THIN_RELEASE, -5.0)], rows)
        level = lambda at: 20 * np.log10(np.abs(out[int(at * longedit.MIX_RATE)]).max() / 4000)  # noqa: E731
        self.assertAlmostEqual(level(10), 0.0, delta=.1)
        self.assertLess(level(59.8), -4.0)
        self.assertGreater(level(57.0), level(40.0))


if __name__ == '__main__':
    unittest.main()
