"""What a line is about is what is shown (29 December 2026): boots with the toes pointing north and a parachute held down with stones were told over empty
dunes, and "TOES POINTING NORTH" stood on a thumbnail over bombers above the clouds. Offline: no network, no graphics card, no Claude."""
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive  # noqa: E402
import imagegen  # noqa: E402
import longedit  # noqa: E402
import longform  # noqa: E402
import storyvoice  # noqa: E402
import thumbs  # noqa: E402
from youtuber import edit_run, editstyle, scene_look, screen_text  # noqa: E402
from tests.test_machine_story import line  # noqa: E402

BOOTS = 'April 1943, Libyan Desert, an empty pair of sheepskin flight boots placed neatly together on open sand at dusk'
ARROW = 'April 1943, Libyan Desert, white parachute cloth laid out as an arrowhead on the ground, weighted with small stones'
DUNES = 'April 1943, Calanscio Sand Sea, Libya, first towering dunes with sand streaming off their crests'


class WhatAPictureIsOf(unittest.TestCase):
    def test_a_thing_is_found(self):
        for text, thing in ((BOOTS, 'an empty pair of sheepskin flight boots'), (ARROW, 'white parachute cloth'),
                            ('1960, Libyan Desert, a tangled, partly opened parachute lying faded on gravel', 'a tangled partly opened parachute'),
                            ('April 1943, Libyan sand sea, one line of deep footprints climbing a steep dune face', 'one line of deep footprints'),
                            ('April 1943, Libyan Desert, eight distant airmen in single file walking across a plain', 'eight distant airmen')):
            self.assertEqual(archive.thing_of(text), thing)

    def test_scenery_is_none(self):
        for text in (DUNES, 'April 1943, Libyan sand sea, pale cold sunrise breaking over a long ridge', 'Thick jungle at night, Brazil', '', 'April 1943, Libyan Desert at night'):
            self.assertEqual(archive.thing_of(text), '', text)

    def test_what_is_painted_badly_stays_real(self):
        for text in ('1959, Libya, the wreck of Lady Be Good, fuselage broken in two', "1943, Libya, a sergeant's hands holding a diary", 'April 1943, inside a B-24 bomber, a wristwatch',
                     'April 1943, Libyan Desert, a lone airman looking into the camera', "1892, Fall River, a child's shoe on a stair"):
            self.assertEqual(archive.thing_of(text), '', text)


class Looks:
    """A picture check that sees empty sand in every photo but the one named full."""
    def __init__(self, full=()):
        self.full = set(full)

    def logits(self, pictures, texts):
        return np.array([[-9.0, -2.0] if picture.getpixel((0, 0))[0] in self.full else [-3.0, -15.0] for picture in pictures])


class ThingsFirst(unittest.TestCase):
    def run_it(self, pictures, says=None, full=(), **scores):
        lines = [line(says[number] if says else f'This is what they say here, number {number}.', picture, index=number) for number, picture in enumerate(pictures)]
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.report = {}
        with mock.patch.object(archive.ArchiveFinder, 'matcher', Looks(full)), tempfile.TemporaryDirectory() as folder:
            chosen, uses, notes = {}, [], {}
            for number in range(len(lines)):
                path = Path(folder) / f'{number}.png'
                Image.new('RGB', (64, 40), (number, 0, 0)).save(path)
                match = archive.Match(number, str(path), 'photo', False, False, False, {}, 0.5, {'fill': True, **scores}, '')
                chosen[number] = match
                uses.append([number, 1, [match]])
            finder._things_first(lines, chosen, uses, notes)
        return chosen, uses, notes, finder.report

    def test_boots_are_painted_and_dunes_stay(self):
        chosen, uses, notes, report = self.run_it([DUNES] * 5 + [BOOTS] + [DUNES] * 4)
        self.assertEqual(report['things_first'], [5])
        self.assertNotIn(5, chosen)
        self.assertEqual(len(uses), 9)
        self.assertIn('flight boots', notes[5])

    def test_a_photo_that_shows_something_stays(self):
        self.assertEqual(self.run_it([DUNES] * 5 + [BOOTS] + [DUNES] * 4, full={5})[3]['things_first'], [])

    def test_a_photo_its_title_named_stays(self):
        self.assertEqual(self.run_it([DUNES] * 5 + [BOOTS] + [DUNES] * 4, fill=False)[3]['things_first'], [])

    def test_enough_stays_real_and_never_three_in_a_row(self):
        chosen = self.run_it([BOOTS] * 20)[0]
        self.assertGreaterEqual(len(chosen) / 20, archive.THINGS_FLOOR)
        painted = [number not in chosen for number in range(20)]
        self.assertFalse(any(all(painted[at:at + 3]) for at in range(18)))

    def test_what_the_voice_names_goes_first_the_short_before_the_long(self):
        says = [f'Something is said here, number {number}.' for number in range(12)]
        says[2], says[9] = 'And they leave a parachute there, cut and laid out in the shape of an arrowhead, so everybody can see it.', "There's a pair of flight boots."
        pictures = [DUNES] * 12
        pictures[2], pictures[5], pictures[9] = ARROW, 'April 1943, Libyan dunes, a crumpled leather cap resting on sand', BOOTS
        self.assertIn(9, self.run_it(pictures, says)[3]['things_first'])


class ThumbnailWords(unittest.TestCase):
    def test_words_are_not_cut_into_nonsense(self):
        for text, words in (('80 MILES ON FOOT', '80 MILES ON FOOT'), ('TOES POINTING NORTH', 'TOES POINTING NORTH'), ('HALF A CANTEEN LEFT FOR EIGHT', 'HALF A CANTEEN'), ('NOBODY IN THE HOUSE', 'NOBODY IN THE HOUSE')):
            self.assertEqual(thumbs.fear_words(text), words)
        self.assertNotIn(thumbs.fear_words('NOBODY IN THE HOUSE THAT NIGHT').split()[-1].lower(), thumbs.TAIL)

    def test_the_plan_does_not_cut_them_either(self):
        for text, words in (('80 miles on foot', '80 MILES ON FOOT'), ('No one on the ice', 'NO ONE'), ('3:17 AM', '3:17 AM')):
            self.assertEqual(longform.fear_thumb_words(text), words)

    def test_worn_boots_are_worn_by_nobody(self):
        alone = 'two abandoned empty scuffed old leather boots, standing alone, open at the top, nothing in them, on gravel'
        self.assertEqual(imagegen.Painter.unworn('A pair of worn leather boots on gravel'), alone)
        self.assertEqual(imagegen.Painter.unworn('World War II, a pair of worn leather boots on gravel'), alone)
        for text in ('two worn leather wallets', 'a man in a pair of boots', 'a soldier wearing a pair of old boots', 'World War II, a bomber',
                     'a pair of glasses beside the boots'):
            self.assertEqual(imagegen.Painter.unworn(text), text)

    def test_a_page_is_painted_without_the_hands_that_write_on_it(self):
        self.assertEqual(imagegen.Painter.unworn("April 1943, a co-pilot's hands writing in a small diary by torchlight"),
                         'April 1943, an open small diary lying flat with a pencil across it, nobody there by torchlight')
        self.assertEqual(imagegen.Painter.unworn("December 1900, a man's hand writing a letter with a pen at a table"),
                         'December 1900, an open letter lying flat with a pen across it, nobody there at a table')
        for text in ("a sergeant's hands holding a small closed diary", 'a letter in a hand'):
            self.assertEqual(imagegen.Painter.unworn(text), text)

    def test_boots_on_legs_are_painted_again(self):
        made = [thumbs.Source(None, 'paint', clip_id=str(turn), owner=0) for turn in range(2)]
        ideas = [{'text': 'TOES POINTING NORTH', 'scene': 'a pair of boots on gravel'}]

        def logits(sources, texts, matcher):
            return np.array([[-1.3 if text == thumbs.LEGS and row == 0 else -5.4 if text == thumbs.LEGS else 0.0 for text in texts] for row in range(len(sources))])

        with mock.patch.object(thumbs, '_logits', logits):
            self.assertEqual(thumbs._shows_scene(made, ideas, object()), [False, True])


class Captions(unittest.TestCase):
    """Where the captions of the free test of 29 December broke, and where they should."""
    def broken(self, text):
        words, at = [], 0.0
        for word in text.split():
            words.append({'word': word, 'start': at, 'end': at + .06 * (len(word) + 1)})
            at = words[-1]['end']
        cues = [{'start': 0.0, 'end': at, 'text': text}]
        return [cue['text'] for cue in screen_text.tidy_cues(cues, editstyle.load('unsolved_mysteries'), words=words)]

    def test_no_line_ends_on_a_word_that_needs_the_next(self):
        for text in ('April 1943, and a sergeant they call Rip is on a bomber flying back to Libya, all alone in the dark.',
                     'So when they jumped they were about four hundred miles inland.',
                     'They go north, because north is where the Mediterranean is, and they believe they are fairly close to it.'):
            rows = self.broken(text)
            self.assertEqual(' '.join(rows), text)
            for row in rows[:-1]:
                self.assertNotIn(screen_text._clean(row.split()[-1]) if not row.endswith(',') else '', screen_text.OPEN_ENDED, rows)
            for row in rows[1:]:
                self.assertFalse(row.split()[0].endswith(','), rows)

    def test_a_town_and_its_state_stay_together(self):
        rows = self.broken("he's a technical sergeant from Saginaw, Michigan, and he's the flight engineer, so he looks after the engines.")
        self.assertTrue(any('Saginaw, Michigan,' in row for row in rows), rows)


class Names(unittest.TestCase):
    def test_what_somebody_was_comes_from_the_fact_sheet(self):
        for text, job in (('Technical sergeant and flight engineer, from Saginaw, Michigan, nicknamed "Rip". He was found in 1960.', 'Technical sergeant and flight engineer'),
                          ('Staff sergeant, gunner and assistant flight engineer, from New Cumberland.', 'Staff sergeant, gunner'),
                          ('British oil surveyor who spotted the wreck on February 27, 1959.', 'British oil surveyor'),
                          ('Captain of the Mary Celeste, from Marion', 'Captain of the Mary Celeste'),
                          ('The last person to see him alive', ''), ('Suspect in the case', ''), ('Missing since 1900', ''), ('', '')):
            self.assertEqual(screen_text.job_of(text), job, text)

    def test_the_name_is_large_and_stays_beside_the_portrait(self):
        rows = longedit.name_label({'name': 'Harold J. Ripslinger', 'job': 'Technical sergeant and flight engineer', 'start': 1.0, 'end': 4.0})
        self.assertIn('Harold J. Ripslinger', rows[1][4])
        self.assertEqual(' '.join(re.sub(r'\{.*?\}', '', row[4]) for row in rows[2:]), 'Technical sergeant and flight engineer')
        self.assertTrue(all(row[1] >= 1.0 and row[2] == 4.0 for row in rows))
        tight = longedit.name_label({'name': 'Robert E. LaMotte', 'job': 'Technical sergeant and radio operator', 'start': 1.0, 'end': 4.0, 'room': 440})
        self.assertEqual([re.sub(r'\{.*?\}', '', row[4]) for row in tight[2:]], ['Technical sergeant', 'and radio operator'])   # It ran into his photo.
        ends = [int(re.search(r'move\(94,(\d+)', row[4])[1]) + int(re.search(r'fs(\d+)', row[4])[1]) for row in tight[1:]]
        self.assertEqual(ends, sorted(ends))
        self.assertLess(ends[-1], 975)   # The subtitles stand under it.
        for row in tight[1:]:
            text, size = re.sub(r'\{.*?\}', '', row[4]), int(re.search(r'fs(\d+)', row[4])[1])
            self.assertLessEqual(longedit._text_width(text, size) * (1 if row is tight[1] else .95), 445)
        pair = [row for row in longedit.name_label({'name': 'Bonnie Parker and Clyde Barrow', 'job': '', 'start': 0, 'end': 3}) if row[4].endswith(('Parker', 'Barrow'))]
        self.assertEqual([row[4].split('}')[-1] for row in pair], ['Bonnie Parker', 'and Clyde Barrow'])   # Two names on one line were 37 pixels high.
        self.assertTrue(all(r'\fs66' in row[4] for row in pair))
        long = longedit.name_label({'name': 'Maximilian Featherstonehaugh-Cholmondeley', 'job': '', 'start': 0, 'end': 3})
        self.assertEqual(len(long), 2)
        self.assertLess(int(re.search(r'fs(\d+)', long[1][4])[1]), longedit.NAME_SIZE)


class EveryIdeaGetsATry(unittest.TestCase):
    def test_an_idea_without_a_picture_is_found(self):
        boots, midnight, wordless = {'text': 'TOES POINTING NORTH'}, {'text': '12 PAST MIDNIGHT'}, {'text': ''}
        made = [types.SimpleNamespace(idea=boots, checks={'passed': True}), types.SimpleNamespace(idea=midnight, checks={'passed': False})]
        self.assertEqual(thumbs.ideas_without([boots, midnight, wordless], made), [midnight])


class SnowAndViews(unittest.TestCase):
    def test_low_winter_light_is_not_snow(self):
        line = lambda picture, say='': types.SimpleNamespace(picture=picture, say=say)  # noqa: E731
        self.assertFalse(archive.snow_told([line('a diary half buried in sand, low winter light'), line('', 'They fly back to Libya.')]))
        self.assertTrue(archive.snow_told([line('a tent on a slope'), line('', 'The snow is up to their knees.')]))
        self.assertTrue(archive.snow_told([line('the Ural mountains in the winter of 1959')]))

    def test_a_view_that_was_shown_is_no_other_view(self):
        me = str(Path(__file__).resolve())
        used = set()
        real = {'kind': 'photo', 'more': [{'file': me, 'key': 'b'}, {'file': me, 'key': 'c', 'lent': True}]}
        self.assertEqual([one['key'] for one in edit_run.unseen(edit_run.own_views(real), used)], ['b'])
        used.add('b')
        self.assertEqual(edit_run.unseen(edit_run.own_views(real), used), [])
        self.assertEqual(edit_run.own_views({**real, 'is_person': True}), [])


class CaptionsKeepTogether(unittest.TestCase):
    def test_what_belongs_together_stays_on_one_line(self):
        from youtuber import screen_text
        for text, whole in (("That's when Hatton comes on, William Hatton, he's a lieutenant and he's the pilot,", 'comes on,'),
                            ('and the men start coming in out of the dark, one at a time,', 'coming in'),
                            ("broken in two pieces, and there's nobody in it, and no parachutes either.", 'nobody in it,'),
                            ('spot a plane sitting out in the Calanscio Sand Sea, four hundred and forty miles southeast of Soluch,', 'four hundred and forty')):
            words = [{'word': word, 'start': 0.32 * at, 'end': 0.32 * at + 0.3} for at, word in enumerate(text.split())]
            rows = screen_text._breaks(words, 42, 0.83, 7.0, 20, screen_text.WEAK)
            lines = [' '.join(word['word'] for word in words[a:b + 1]) for a, b in rows]
            self.assertTrue(any(whole in line for line in lines), lines)
            self.assertEqual(' '.join(lines), text)


class Refill(unittest.TestCase):
    def test_a_mood_that_runs_low_gets_new_tracks(self):
        import musicbank
        asked, stock = [], {'eerie': 3, 'cold': 2, 'suspense': 40, 'dread': 40, 'case_file': 40}
        bank = types.SimpleNamespace(stock=lambda: stock)
        start = lambda command, **more: asked.append(command)  # noqa: E731
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(musicbank, 'ROOT', Path(folder).resolve()):
            root = Path(folder).resolve()
            (root / 'outputs').mkdir()
            self.assertEqual(musicbank.refill(root / 'outputs', bank, start), [])   # No builder on this PC.
            (root / '.tools/music-venv/Scripts').mkdir(parents=True)
            (root / '.tools/music-venv/Scripts/python.exe').write_text('')
            self.assertEqual(musicbank.refill(root / 'elsewhere', bank, start), [])   # A test's folder.
            with mock.patch.dict('os.environ', {'MUSIC_REFILL': '0'}):
                self.assertEqual(musicbank.refill(root / 'outputs', bank, start), [])
            self.assertEqual(asked, [])
            self.assertEqual(musicbank.refill(root / 'outputs', bank, start), ['eerie', 'cold'])
            self.assertIn('eerie,cold', asked[0])
            stock.update(eerie=40, cold=40)
            self.assertEqual(musicbank.refill(root / 'outputs', bank, start), [])
            self.assertEqual(len(asked), 1)


class MusicSetting(unittest.TestCase):
    def test_the_music_knows_where_a_chapter_plays(self):
        import sounds
        plane = 'The engines are still running when the bomber turns, and in the cockpit the pilot asks for the runway.'
        march = 'They walk across the desert, and there is only sand, and half a canteen of water. By noon the desert is burning.'
        cues = sounds.music_cues(['suspense', 'eerie', 'eerie'], [plane, march, 'Sand. More sand, and the dunes.'])
        self.assertEqual([(cue['mood'], cue.get('setting')) for cue in cues], [('suspense', 'industrial'), ('eerie', 'desert')])
        self.assertEqual(sounds.setting_of('He says nothing for a while.', ''), '')
        self.assertNotIn('setting', sounds.music_cues(['dread'], ['He says nothing.'])[0])

    def test_the_bank_prefers_a_track_made_for_the_place(self):
        import musicbank
        want = musicbank.cues_from_plan({'music': [{'mood': 'cold', 'setting': 'desert'}]})[0]['want']
        desert, snow = (musicbank._tags({'setting': name, 'palette': ['glass']}) for name in ('desert', 'snow'))
        self.assertGreater(musicbank.score(want, desert), musicbank.score(want, snow))


class Wars(unittest.TestCase):
    def test_a_thing_of_another_war(self):
        for title, years, named in (('Mae West life preserver, Korean War - Oregon Air and Space Museum', [1943, 1959], 'Korean War'),
                                    ('B-24, World War II', [1943], ''), ('World War II life vest', [1915], 'World War II'),
                                    ('Trench, World War I', [1943], 'World War I'), ('Life vest', [1943], ''), ('Korean War', [], '')):
            self.assertEqual(archive.another_war(title, years), named, title)


class Delivery(unittest.TestCase):
    """How the lines of one chapter are told (storyvoice.delivery)."""
    LINES = ["Then it's two in the morning, and the fuel's critically low, and they've got to get out.", 'So the men go out of the plane one after another.',
             'They all believe they are over the sea, or right near it.', "And then he lands, and it isn't water.", 'So Rip probably died first, out there in the dunes.',
             "It's dry, flat, open desert, and he's down on it safe.", 'Some people say it looked like open water.', "Now the plane's gone, and the others are somewhere out there.",
             "And then there's a shot, somebody's firing a revolver into the air."]

    def test_a_thought_sinks_and_the_held_moment_is_close(self):
        rows = storyvoice.delivery(self.LINES, [.5, .4, 1.2, .7, .6, .5, .5, .4])
        gains = [row['gain'] for row in rows]
        self.assertGreater(gains[0], gains[2] + .5)
        self.assertEqual(rows[3]['tempo'], .94)
        self.assertEqual(min(gains), gains[3])
        self.assertLess(gains[4], -storyvoice.ROOM_ABOVE)   # Not bright again right after it.
        self.assertGreater(gains[7], .8 - storyvoice.ROOM_ABOVE)   # A new thought.
        self.assertEqual(rows[8]['tempo'], 1.03)
        self.assertEqual(rows, storyvoice.delivery(self.LINES, [.5, .4, 1.2, .7, .6, .5, .5, .4]))
        for row in rows:
            self.assertTrue(abs(row['pitch']) < 1.0 and -4.5 <= row['gain'] + storyvoice.ROOM_ABOVE <= 4.3, row)

    def test_the_times_of_the_words_follow_the_tempo(self):
        sound = np.sin(np.arange(storyvoice.SAMPLE_RATE * 2) * .05).astype(np.float32) * .3
        heard = [{'word': word, 'start': at, 'end': at + .3, 'sure': 1.0} for word, at in (('He', .2), ('lands', .8), ('here', 1.4))]
        take = storyvoice.Take('He lands here', sound, heard, 1)
        made, weights = take.finished(storyvoice.loudness(sound), {'gain': -2.2, 'pitch': -.5, 'tempo': .94})
        self.assertAlmostEqual(len(made) / len(sound), 1 / .94, delta=.01)
        self.assertAlmostEqual(20 * np.log10(storyvoice.loudness(made) / storyvoice.loudness(sound)), -2.2, delta=.3)
        self.assertIsNotNone(weights)


class NightFilm(unittest.TestCase):
    def test_film_made_night_is_not_darkened_again(self):
        self.assertEqual(longedit.shot_look({'kind': 'clip', 'night': True}), 'plain')
        self.assertEqual(longedit.shot_look({'kind': 'clip'}), 'footage')

    def test_a_bomber_stands_out_from_its_clouds_and_a_flat_sky_stays_calm(self):
        def shown(picture):
            film = mock.Mock()
            film.frame.return_value = picture
            made = scene_look.NightFilm(film).frame(0.0)[..., 1].astype(float)
            return made

        clouds = np.full((180, 320, 3), 90, np.uint8)
        clouds[60:120] = 170
        made = shown(clouds)
        self.assertGreater(made[90].mean(), 2.2 * made[30].mean())
        self.assertTrue(35 <= made.mean() <= 60, made.mean())
        grain = np.uint8(np.clip(150 + np.random.default_rng(1).normal(0, 6, (180, 320, 1)), 0, 255)).repeat(3, 2)
        self.assertLess(shown(grain)[100].std(), 1.15 * grain[100, :, 0].std())   # Hardly more grain than the film has.


class RunOn(unittest.TestCase):
    def test_a_sentence_is_one_breath(self):
        from tests.test_story_fixture import CASE, FACTS, NAME, PLAN, SCENES
        from youtuber import story
        sheet, _ = story.clean_facts(FACTS, CASE, NAME)
        plan = story.clean_plan(PLAN, sheet, 1100)
        long = 'So they go on, and it is dark, and it is late, and they are tired, and so they stop, but nobody sleeps.'
        script = story.Script([f'{PLAN["opening"]} {SCENES[0]} {long}', *SCENES[1:]])
        found = [row for row in story.faults(script.rows, plan, sheet, name=NAME) if 'runs on' in row['why']]
        self.assertEqual([script.rows[row['line']][1] for row in found], [long])
        self.assertFalse(found[0]['hard'])

    def test_the_last_detail_stands_alone(self):
        from tests.test_story_fixture import CASE, FACTS, NAME, PLAN, SCENES
        from youtuber import story
        sheet, _ = story.clean_facts(FACTS, CASE, NAME)
        plan = story.clean_plan(PLAN, sheet, 1100)
        buried = f"And they went on looking all that day and through the next one too, up and down the whole of the island, and {plan['last_detail'][0].lower()}{plan['last_detail'][1:]}"
        script = story.Script([*SCENES[:-1], f'{SCENES[-1]} {buried}'])
        self.assertTrue(any('buried' in row['why'] for row in story.faults(script.rows, plan, sheet, name=NAME)))


class NoPictureForHalfAMinute(unittest.TestCase):
    """29 December 2026: painted dials stood for 28.7 seconds under two long sentences, because the second painting failed and took the first."""

    @staticmethod
    def words(seconds):
        return [{'word': 'word,' if number % 5 == 4 else 'word', 'start': number * 0.5, 'end': number * 0.5 + 0.4} for number in range(int(seconds * 2))]

    def shots(self, **real):
        return [{'kind': 'picture', 'file': 'plane.jpg', 'line': 0, 'start': 0.0, 'end': 6.0, 'real': {'kind': 'photo', **real}},
                {'kind': 'picture', 'file': 'dials.png', 'line': 1, 'start': 6.0, 'end': 36.0}]

    def test_it_is_left_once_for_an_earlier_photo(self):
        from youtuber import cutplan
        got = cutplan.looks_back(self.shots(), self.words(36), spoken=36.0)
        self.assertEqual([shot['file'] for shot in got], ['plane.jpg', 'dials.png', 'plane.jpg', 'dials.png'])
        self.assertTrue(all(one['end'] == two['start'] for one, two in zip(got, got[1:])))
        self.assertEqual((got[-1]['end'], got[2]['line'], got[2]['callback']), (36.0, 1, True))
        self.assertLessEqual(got[2]['end'] - got[2]['start'], cutplan.BACK_STAYS[2])
        self.assertGreaterEqual(got[2]['start'] - 6.0, cutplan.BACK_REST)

    def test_a_face_a_page_or_a_later_picture_is_never_brought_in(self):
        from youtuber import cutplan
        for real in ({'is_person': True}, {'kind': 'document'}, {'victim': True}, {'kind': 'portrait'}):
            self.assertEqual(len(cutplan.looks_back(self.shots(**real), self.words(36), spoken=36.0)), 2, real)
        dials, later = self.shots()[1], {**self.shots()[0], 'start': 36.0, 'end': 40.0}
        self.assertEqual(len(cutplan.looks_back([dials, later], self.words(40), spoken=40.0)), 2)

    def test_an_earlier_photo_is_asked_with_the_whole_sentence(self):
        from youtuber import edit_run
        said = 'In February of 1959 an oil surveyor and two geologists spot a plane, broken in two pieces.'
        chapter = {'segments': [{'lines': ['Years go by.', said], 'pictures': ['1950s, sand', '1959, Libya, the wreck of a bomber on sand']}]}
        lines, asked = [{'text': 'Years go by.', 'start': 0.0, 'end': 1.7}, {'text': said, 'start': 2.0, 'end': 9.0}], []

        class Look:
            @staticmethod
            def logits(pictures, texts):
                asked.append(list(texts))
                return [[-2.1 if text.startswith('In February') else -11.0 for text in texts]]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(edit_run.fit, '_shared', Look, create=True):
            file = Path(folder) / 'plane.jpg'
            file.write_bytes(b'x')
            suits = edit_run.Edit._suits(chapter, lines, 0.0)
            self.assertEqual((suits({'file': file}, 5.0), suits({'file': file}, 0.5)), (-2.1, None))
        self.assertEqual(asked[0][0], said)
        self.assertTrue(asked[0][1].endswith('the wreck of a bomber on sand'))

    def test_a_photo_of_an_earlier_chapter_that_fits_what_is_said(self):
        """The sunset of "nearly sixteen years go by" stood for 19.6 seconds, over the men who find the plane too."""
        from youtuber import cutplan
        sunset = [{'kind': 'picture', 'file': 'sunset.jpg', 'line': 0, 'start': 0.0, 'end': 20.0, 'real': {'kind': 'photo'}}]
        far, near = {**self.shots()[0], 'gone': -300.0}, {**self.shots()[0], 'file': 'new.jpg', 'gone': -4.0}
        page = {**far, 'file': 'page.jpg', 'real': {'kind': 'document'}}
        asked = []

        def suits(shot, at):
            asked.append(shot['file'])
            return {'plane.jpg': -2.1, 'dune.jpg': -3.0}.get(shot['file'])
        rows = dict(spoken=20.0, earlier=[{**far, 'file': 'dune.jpg'}, far, near, page, {**far, 'file': 'street.jpg'}], suits=suits)
        got = cutplan.looks_back(sunset, self.words(20), **rows)
        self.assertEqual([shot['file'] for shot in got], ['sunset.jpg', 'plane.jpg', 'sunset.jpg'])
        self.assertEqual((got[1]['callback'], 'gone' in got[1], got[-1]['end']), (True, False, 20.0))
        self.assertFalse({'new.jpg', 'page.jpg'} & set(asked))     # Seen four seconds ago; a page is for reading.
        self.assertEqual(len(cutplan.looks_back(sunset, self.words(20), **{**rows, 'suits': lambda shot, at: None})), 1)
        self.assertEqual(len(cutplan.looks_back(sunset, self.words(20), **{**rows, 'suits': None})), 1)

    def test_a_shorter_shot_and_a_held_silence_stay(self):
        from youtuber import cutplan
        short = self.shots()
        short[1]['end'] = 20.0
        self.assertEqual(len(cutplan.looks_back(short, self.words(20), spoken=20.0)), 2)
        self.assertEqual(len(cutplan.looks_back(self.shots(), self.words(36), spoken=36.0, held=[(6.0, 36.0)])), 2)


class FilmStartsSharp(unittest.TestCase):
    """The first frame of a video was two pictures of an old film blended into a grey blur."""

    @staticmethod
    def clip(path, blend, seconds=5.0):
        import cv2
        import numpy as np
        noise = np.random.default_rng(3).integers(0, 255, (45, 80), np.uint8)
        sharp = cv2.cvtColor(cv2.resize(noise, (640, 360), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        soft = np.full_like(sharp, 128)
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 360))
        for number in range(int(seconds * 30)):
            share = min(1.0, number / 30 / blend) if blend else 1.0
            out.write(cv2.addWeighted(sharp, share, soft, 1 - share, 0))
        out.release()

    def test_the_blend_is_left_out_and_a_sharp_start_stays(self):
        import tempfile
        from pathlib import Path
        import mixer
        with tempfile.TemporaryDirectory() as folder:
            for name, blend, low, high in (('blend.mp4', 1.0, 0.6, 1.0), ('sharp.mp4', 0, 0.0, 0.0)):
                path = Path(folder) / name
                self.clip(path, blend)
                self.assertTrue(low <= mixer.sharp_from(path) <= high, (name, mixer.sharp_from(path)))
            short = Path(folder) / 'short.mp4'
            self.clip(short, 1.0, seconds=1.5)
            self.assertEqual(mixer.sharp_from(short), 0.0)   # Too short to give anything away.
            self.assertEqual(mixer.sharp_from(Path(folder) / 'none.mp4'), 0.0)


class ThumbnailInTheRightPlace(unittest.TestCase):
    """"80 MILES ON", a walk through the Sahara, stood over a wet beach."""

    class Eye:
        def __init__(self, table):
            self.table = table

        def logits(self, images, texts):
            return [[self.table[image.getpixel((0, 0))[0]].get(next(name for name in ('desert', 'sea', 'snow', 'forest', 'town') if name in text), -15.0)
                     for text in texts] for image in images]

    def sources(self, *shades):
        from PIL import Image
        import thumbs
        return [thumbs.Source(Image.new('RGB', (64, 36), (shade, 0, 0)), 'archive') for shade in shades]

    def test_a_beach_is_not_a_desert_and_a_thing_may_stay(self):
        import thumbs
        eye = self.Eye({1: {'desert': -13.0, 'sea': -6.6}, 2: {'desert': -0.3, 'sea': -9.0}, 3: {'desert': -12.0, 'sea': -13.0}})
        beach, dunes, dials = self.sources(1, 2, 3)
        idea = {'scene': 'One airman seen from behind, walking up a tall dune in the Libyan sand sea.'}
        self.assertEqual(thumbs.elsewhere([beach, dunes, dials], idea, eye), {id(beach)})
        self.assertEqual(thumbs.elsewhere([beach, dunes, dials], {'scene': 'A ship alone on the open sea.'}, eye), {id(dunes)})

    def test_without_a_place_or_a_checker_nothing_is_left_out(self):
        import thumbs
        beach, = self.sources(1)
        eye = self.Eye({1: {'desert': -13.0, 'sea': -6.6}})
        self.assertEqual(thumbs.elsewhere([beach], {'scene': 'A brass key on a table.'}, eye), set())
        self.assertEqual(thumbs.elsewhere([beach], {'scene': 'A dune at dawn.'}, None), set())
        self.assertEqual(thumbs.elsewhere([beach], {'scene': 'A dune at dawn.'}, object()), set())


if __name__ == '__main__':
    unittest.main()
