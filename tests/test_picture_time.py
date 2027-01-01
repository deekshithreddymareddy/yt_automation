"""What the third Lady Be Good remake got wrong (26 December 2026): a painted flare for 31 seconds, jeeps and houses in a desert of 1943, a forest under a
bomber over Libya, a man named without his face, and "ready to upload" over a failed check."""
import random
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
from tests.test_machine_story import PLAN, line, photo  # noqa: E402
from youtuber import cutplan, edit_run, moves  # noqa: E402

CREW, PLACE = {'kind': 'photo', 'is_person': True, 'file': 'crew.jpg'}, {'kind': 'photo', 'is_person': False, 'file': 'place.jpg'}


def said(text, start, step=0.5):
    return [{'word': word, 'start': start + number * step, 'end': start + number * step + step - 0.1} for number, word in enumerate(text.split())]


def shot(start, end, index, **more):
    return {'kind': 'picture', 'file': f'{index}.jpg', 'start': start, 'end': end, 'line': index, 'move': index, 'part': 0, 'section': 'story', **more}


class PicturesComeBack(unittest.TestCase):
    def shots(self, real, at, reals_kind='photo'):
        """A chapter of two sentences whose second picture was shown before, at second 20 of the video; the chapter begins at `at`."""
        lines = [{'text': 'A signal flare goes up.', 'start': 0.0, 'end': 9.0}, {'text': "There's eight of them together.", 'start': 10.0, 'end': 19.0}]
        marks = [{'scene': 3, 'where': 'the plain'}, {'scene': 3, 'where': 'the plain'}]
        state = {'story_seen': [{'file': 'crew.jpg', 'sig': None, 'where': 'the field', 'scene': 0, 'at': 20.0, 'back': False}]}
        return cutplan.story_shots(lines, ['flare.png', 'crew.jpg'], marks, reals={1: real}, duration=19.5, state=state, offset=at), state

    def test_the_crew_comes_back_after_a_minute(self):
        shots, state = self.shots(CREW, 200.0)
        self.assertEqual([row['file'] for row in shots], ['flare.png', 'crew.jpg'])
        self.assertTrue(shots[1]['callback'])
        self.assertTrue(state['story_seen'][-1]['back'])   # Once: not a third time.

    def test_not_at_once_and_never_a_place(self):
        self.assertEqual([row['file'] for row in self.shots(CREW, 40.0)[0]], ['flare.png'])
        self.assertEqual([row['file'] for row in self.shots(PLACE, 200.0)[0]], ['flare.png'])

    def test_a_painted_beginning_stays_when_the_next_photo_would_stand_too_long(self):
        def first(second_ends):
            lines = [{'text': 'A sandstorm.', 'start': 0.0, 'end': 3.8}, {'text': 'The plane leaves.', 'start': 4.0, 'end': second_ends - 0.3}]
            marks = [{'scene': 1, 'where': 'the field'}] * 2
            return cutplan.story_shots(lines, ['storm.png', 'plane.jpg'], marks, reals={1: PLACE}, duration=second_ends, state={})[0]['file']
        self.assertEqual(first(14.0), 'storm.png')
        self.assertEqual(first(8.0), 'plane.jpg')


class Faces(unittest.TestCase):
    def test_the_last_name_gets_its_face(self):
        words = said('Guy Shelley and then the other one Vernon Moore. Toner writes it in the diary like this and more', 0.0)
        lines = [{'text': 'x', 'start': 0.0, 'end': 4.4}, {'text': 'y', 'start': 4.5, 'end': 14.0}]
        real = {'kind': 'photo', 'is_person': True, 'file': 'crew.jpg', 'faces': [{'file': 'shelley.jpg', 'said': 'shelley'}, {'file': 'moore.jpg', 'said': 'moore'}]}
        shots = [shot(0.0, 4.4, 0, real=real), shot(4.4, 14.0, 1)]
        cut = cutplan.faces_on_names(shots, words, reals={0: real}, lines=lines)
        moore = next(row for row in cut if row['file'] == 'moore.jpg')
        self.assertGreaterEqual(moore['end'] - moore['start'], 1.4)
        self.assertAlmostEqual(moore['end'], cut[-1]['start'])
        self.assertEqual((cut[-1]['file'], cut[-1]['end'], shots[1]['start']), ('1.jpg', 14.0, 4.4))   # What came in is unchanged.

    def test_a_short_next_picture_lends_nothing(self):
        words = said('Then they find the other gunner Vernon Moore. Nobody knows', 0.0)
        real = {'kind': 'photo', 'is_person': True, 'file': 'crew.jpg', 'faces': [{'file': 'moore.jpg', 'said': 'moore'}]}
        cut = cutplan.faces_on_names([shot(0.0, 4.2, 0, real=real), shot(4.2, 7.0, 1)], words, reals={0: real}, lines=[{'text': 'x', 'start': 0.0, 'end': 4.1}])
        self.assertEqual([row['file'] for row in cut], ['0.jpg', '1.jpg'])

    def test_one_face_then_the_lines_own_picture_again(self):
        words = said('It is midnight and a sergeant they call Rip is on a bomber flying back to Libya, all alone in the dark.', 0.0)
        real = {**PLACE, 'faces': [{'file': 'rip.jpg', 'said': 'rip'}]}
        cut = cutplan.faces_on_names([shot(0.0, 12.0, 0, real=real)], words, reals={0: real}, lines=[{'text': 'x', 'start': 0.0, 'end': 11.0}])
        self.assertEqual([row['file'] for row in cut], ['0.jpg', 'rip.jpg', '0.jpg'])
        self.assertLessEqual(cut[1]['end'] - cut[1]['start'], 4.8)
        self.assertGreaterEqual(cut[1]['end'] - cut[1]['start'], 2.5)

    def test_the_whole_name_waits_until_it_is_said(self):
        his = {'who': 'Harold J. Ripslinger', 'is_person': True}
        words = said('A sergeant they call Rip flies.', 0.0) + said("His real name's Harold Ripslinger, he's a sergeant.", 10.0)
        run = types.SimpleNamespace(cuts={}, style=edit_run.editstyle.load('fear'), jobs={})
        names = edit_run.StoryEdit._story_names if hasattr(edit_run, 'StoryEdit') else next(
            vars(one)['_story_names'] for one in vars(edit_run).values() if isinstance(one, type) and '_story_names' in vars(one))
        rows = names(run, [shot(2.0, 5.0, 0, real=his), shot(9.5, 16.0, 1, real=his)], words)
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]['start'], 9.4)
        # 29 December 2026: a story that says "Clyde" and never "Barrow", and a photo of two.
        run.cuts = {}
        words = said('It is late in May and the car comes fast and then Clyde slows down. Buck Barrow is dead.', 0.0)
        at = next(word['start'] for word in words if word['word'] == 'Clyde')
        rows = names(run, [shot(0.0, at + 4.0, 0, real={'who': 'Clyde Barrow', 'is_person': True})], words)
        self.assertAlmostEqual(rows[0]['start'], at - 0.25, delta=0.02)
        run.cuts = {}
        rows = names(run, [shot(0.0, at - 0.5, 0, real={'who': 'Bonnie Parker and Clyde Barrow', 'is_person': True})], words)
        self.assertEqual([(row['name'], row['start']) for row in rows], [('Bonnie Parker and Clyde Barrow', 0.1)])

    def test_one_man_after_another_is_not_the_same_move(self):
        kinds, last = [], None
        for number in range(3):
            last = moves.story_move((600, 800), 4.0, person=True, last=last, rng=random.Random(1))['kind']
            kinds.append(last)
        self.assertEqual(kinds, ['push_in', 'pull_out', 'push_in'])


class TodaysDesert(unittest.TestCase):
    def test_measured_photos(self):
        for looks, seen in (((2.1, -7.7, -5.3, -18.0, -6.2, -12, -12), 'cars'), ((-2.1, -4.4, -6.4, -16.8, -6.1, -12, -12), 'cars'), ((-3.3, -7.5, -3.5, -17.1, -9.0, -12, -12), 'tyre tracks'),
                            ((-3.9, -9.6, -6.0, -12.6, -2.6, -12, -12), 'houses and rubbish'), ((-7.3, -11.7, -10.1, -14.5, -0.2, -13, -12), 'houses'),
                            ((-9, -9, -9, -20, -9, -5.5, -13), 'people'), ((-9, -9, -9, -20, -9, -11.4, -5.2), 'ruins'),
                            ((-10.5, -13.1, -8.6, -20.0, -9.5, -15.1, -13.7), ''), ((-3.7, -11.0, -7.8, -16.0, -2.6, -11.6, -9.5), '')):
            found = archive.desert_today(looks)
            self.assertEqual(bool(found), bool(seen), looks)

    def test_only_photos_of_our_time_in_an_old_story(self):
        finder = types.SimpleNamespace(_refused={}, matcher=types.SimpleNamespace(logits=lambda pictures, labels: np.array([[3.0, -9, -9, -20, -9, -12, -12]] * len(pictures))))
        ready = [(photo('Dunes', '2025'), {'picture': None}), (photo('Search party with a jeep', '1959'), {'picture': None}), (photo('A B-24', '1943', type=True), {'picture': None})]
        kept = archive.ArchiveFinder._no_desert_of_today(finder, ready, [1943])
        self.assertEqual([one.key for one, _ in kept], ['Search party with a jeep', 'A B-24'])
        self.assertEqual(len(archive.ArchiveFinder._no_desert_of_today(finder, ready, [1996])), 3)


    def test_a_pond_is_no_dry_desert(self):
        self.assertTrue(archive.wet_ground((-1.2, -8.0, -9.0, -12.0, -6.2)))
        self.assertFalse(archive.wet_ground((-0.6, -8.4, -11.9, -13.0, -17.2)))
        self.assertTrue(archive.oasis((-1.2, -8.0, -9.0, -12.0, -6.2, -12.3)))
        self.assertTrue(archive.oasis((0.1, -8.0, -9.0, -12.0, -14.2, -4.9)))
        self.assertFalse(archive.oasis((-0.6, -8.4, -11.9, -13.0, -17.2, -9.4)))

    def test_who_uploaded_it_is_nobody_in_the_picture(self):
        self.assertFalse(archive.says_group('great sand sea16 egypt wikimedians user group uploads'))
        self.assertTrue(archive.says_group('a group of hikers on the pass'))


class UnderThePlane(unittest.TestCase):
    def test_a_parked_plane_stays_on_the_field(self):
        parked = photo('A B-24', '1943', type=True, parked=True)
        self.assertTrue(archive.wrong_ground(parked, line('They keep flying.', 'inside a B-24 bomber in the night')))
        self.assertFalse(archive.wrong_ground(parked, line('A new bomber gets there.', 'Soluch Field, a B-24 parked on packed sand')))
        self.assertFalse(archive.wrong_ground(photo('Dunes', '2025', parked=True), line('They keep flying.')))
        self.assertTrue(archive.wrong_ground(parked, line('And the pilot asks where the base is.', 'a dark bomber cockpit')))

    def test_alone_until_the_story_speaks_of_others(self):
        told = ["It's just Rip's plane, flying alone.", 'He asks for a bearing.', 'The base answers him.', 'The other bombers have landed long ago.', 'Nobody sleeps.']
        self.assertEqual(sorted(archive.flown_alone([line(say, index=number) for number, say in enumerate(told)])), [0, 1, 2])

    def test_several_planes_wait_while_one_flies_alone(self):
        three = photo('Three B-24s', '1943', type=True, several=True, alone=frozenset({1}))
        self.assertTrue(archive.wrong_ground(three, line('He asks for a bearing.', index=1)))
        self.assertFalse(archive.wrong_ground(three, line('Nobody sleeps.', index=4)))

    def test_no_snowy_mountains_under_a_plane_over_libya(self):
        self.assertTrue(archive.wrong_ground(photo('A B-24 over the Alps', '1943', type=True, snowy=True), line('He flies south.', index=1)))
        self.assertFalse(archive.wrong_ground(photo('A B-24', '1943', type=True, snowy=False), line('He flies south.', index=1)))

    def test_one_plane_alone_is_not_shown_as_several(self):
        three, one = photo('Three B-24s', '1943', type=True, several=True), photo('A B-24', '1943', type=True)
        for say in ("Now there's no formation anymore, it's just Rip's plane, flying alone.", "It's still just the one plane with Rip riding along in it."):
            self.assertTrue(archive.wrong_ground(three, line(say)), say)
            self.assertFalse(archive.wrong_ground(one, line(say)), say)
        self.assertFalse(archive.wrong_ground(three, line('They catch up with the formation.')))

    def test_no_woods_once_they_have_jumped(self):
        woods = photo('A B-24', '1943', type=True, green_until=16)
        self.assertFalse(archive.wrong_ground(woods, line('They keep flying.', index=10)))
        self.assertTrue(archive.wrong_ground(woods, line('They go out one after another.', index=17)))

    def test_a_line_that_introduces_him(self):
        import re
        self.assertTrue(re.search(archive.INTRODUCED.format('rip'), 'and a sergeant they call rip is on a bomber'))
        self.assertFalse(re.search(archive.INTRODUCED.format('rip'), 'so rip walks and rests'))
        self.assertEqual(len(PLAN['people']), 3)


class Night(unittest.TestCase):
    def test_when_it_is_night(self):
        from youtuber import scene_look
        for text, when in (("It's twelve minutes past midnight, April 1943.", 'March 18 to early April 1943'), ('They keep flying.', 'Just after midnight, the night of the return flight'),
                           ('And then he lands.', '2 a.m., the night of the return flight'), ("And that night, back at the base, they'd fired flares.", 'February 1959 to August 1960')):
            self.assertTrue(scene_look.is_night(text, when), text)
        for text, when in (('On Thursday they reach the dunes.', 'Monday, April 5 to Thursday, April 8, 1943'), ('They catch up.', 'April 4, 1943, afternoon and evening'),
                           ('He walks.', 'Friday, April 9, 1943'), ('They leave.', 'the morning after the night of the storm')):
            self.assertFalse(scene_look.is_night(text, when), text)

    def test_noon_becomes_moonlight(self):
        from youtuber import scene_look
        noon = np.full((270, 480, 3), (150, 190, 220), np.uint8)
        noon[:110] = (230, 190, 150)
        dark = scene_look.night(noon)
        self.assertEqual(dark.shape, noon.shape)
        self.assertLess(float(dark.mean()), 55)
        self.assertGreater(float(dark.mean()), 30)
        self.assertGreater(float(dark[..., 0].mean()), float(dark[..., 2].mean()))   # Cold, though the sand was warm.

    def test_what_is_bright_shines_at_night(self):
        from youtuber import scene_look
        ground = np.full((270, 480, 3), 90, np.uint8)
        ground[:, 240:] = 60
        ground[60:100, 380:420] = 235   # A white parachute over dark fields: 89 of 255 in the video, as grey as they were.
        dark = scene_look.night(ground).astype(float) @ [0.114, 0.587, 0.299]
        self.assertGreater(dark[70:90, 390:410].mean(), 100)
        self.assertGreater(dark[70:90, 390:410].mean(), 1.8 * dark[60:100, 20:200].mean())
        sand = np.full((270, 480, 3), 150, np.uint8) + np.random.default_rng(2).integers(0, 14, (270, 480, 1), np.uint8)
        self.assertLess((scene_look.night(sand).astype(float) @ [0.114, 0.587, 0.299])[200].std(), 6)   # An even sheet of sand stays even.

    def test_only_a_real_place_is_darkened(self):
        import cv2
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            file = str(Path(folder) / 'a.jpg')
            cv2.imwrite(file, np.random.default_rng(1).integers(90, 220, (720, 1280, 3), np.uint8))
            marks = [{'when': '2 a.m., the night of the return flight', 'where': 'the desert'}]
            def dark(real):
                row = {'kind': 'picture', 'file': file, 'start': 0.0, 'end': 5.0, 'line': 0, 'real': real}
                return bool(moves.story_moves([row], [{'text': 'He lands.'}], marks, None)[0]['camera'].get('night'))
            self.assertTrue(dark(PLACE))
            self.assertFalse(dark(CREW))
            self.assertFalse(dark({**PLACE, 'kind': 'document'}))
            self.assertFalse(dark(None))


class LentToAPaintedLine(unittest.TestCase):
    CLOTH = 'April 1943, Libyan Desert, white parachute cloth laid out as an arrowhead on the ground'
    NIGHT = 'April 1943, Libyan Desert at night, huddled airmen resting on bare ground under freezing stars'

    def test_the_ground_of_a_scene(self):
        for scene, open_ in ((self.CLOTH, True), (self.NIGHT, True), ('1943, a desert airfield, inside a tent, one lantern', False), ('a storm over the desert', False),
                             ('a kitchen at night', False), ('a street at night', False), ('a gravel plain at dawn', True)):
            self.assertEqual(archive.on_open_ground(scene), open_, scene)

    def views(self, scene, *more):
        from youtuber import edit_run
        crew = {'file': __file__, 'key': 'crew', 'kind': 'photo', 'is_person': True, 'more': list(more)}
        views = edit_run.Edit._other_views(types.SimpleNamespace(cuts={}), {0: crew}, ['a crew', scene])
        return [row['key'] for row in views({'kind': 'picture', 'line': 0, 'real': crew}, 2)], [row['key'] for row in views({'kind': 'picture', 'line': 1}, 2)]

    def test_only_the_painted_line_gets_it(self):
        lent, own = {'file': __file__, 'key': 'dune', 'lent': True}, {'file': __file__, 'key': 'field'}
        self.assertEqual(self.views(self.CLOTH, own, lent), ([], ['dune']))
        self.assertEqual(self.views(self.NIGHT, own, lent), ([], ['dune']))
        self.assertEqual(self.views('a kitchen at night', own, lent), ([], []))
        self.assertEqual(self.views('a gravel plain at dawn', own, lent), ([], ['dune', 'field']))

    def test_only_a_story_of_open_ground_ends_on_it(self):
        for place, given in (('1900, the cliffs of an island by day', 2), ('1943, dunes at noon', 2), ('1893, a large victorian house on a hill street with a carriage', 0), ('1905, a street of wooden houses', 0),
                             ('August 1892, a street of wooden houses in Fall River Massachusetts', 0), ('1893, a large victorian house on a hill in Fall River', 0),
                             ('1900, a lighthouse on an island', 2)):
            lines, asked = [line('It was here.', place, index=0), line('They are buried together.', '1927, a family gravestone in a cemetery', index=1)], []
            match = lambda index: archive.Match(index=index, path=f'{index}.jpg', kind='photo', is_person=False, victim=False, grayscale=False, licence={'title': str(index)}, score=.6, scores={}, reason='')  # noqa: E731
            finder = types.SimpleNamespace(_plan=PLAN, _scene_of={}, report={}, _as_view=lambda row, *found: match(row.index + 10),
                                           _unshown=lambda rows, uses, chosen, floor: asked.append(rows[0].picture) or {rows[0].index: ('photo', {}, -2.0)})
            chosen = {1: match(1)}
            archive.ArchiveFinder._people_views(finder, lines, [], {}, chosen, [])
            self.assertEqual(len(chosen[1].more), min(given, archive.MORE_VIEWS), place)
            self.assertEqual(bool(asked), bool(given), place)

    def test_it_is_lent_inside_its_own_chapter(self):
        long = 'and they walk and they rest ' * 5
        lines = [line('The crew.', 'a crew', index=0), line(long, self.CLOTH, index=1), line(long, self.NIGHT, index=2)]
        def match(index):
            return archive.Match(index=index, path=f'{index}.jpg', kind='photo', is_person=False, victim=False, grayscale=False, licence={'title': str(index)}, score=.6, scores={}, reason='')
        for scenes, given in (({0: 'a', 1: 'a', 2: 'b'}, 1), ({0: 'a', 1: 'a', 2: 'a'}, 2), ({0: 'a', 1: 'b', 2: 'b'}, 0)):
            chosen, asked = {0: match(0)}, []
            finder = types.SimpleNamespace(_plan=PLAN, _scene_of=scenes, report={}, _as_view=lambda row, *found: match(row.index + 10),
                                           _unshown=lambda rows, uses, chosen, floor: asked.append(floor) or {row.index: ('photo', {}, -9.0) for row in rows})
            archive.ArchiveFinder._people_views(finder, lines, [], {}, chosen, [])
            self.assertEqual([view.scores.get('lent') for view in chosen[0].more], [True] * given)
            self.assertEqual(asked, [archive.OPEN_SAND_FLOOR] * given)

    def test_a_building_project_is_a_modern_thing(self):
        self.assertTrue(archive.MODERN_SIGHT.search('Projet Nouvelle Vallée (15)'))   # A blue hut in the middle of 1943.
        self.assertFalse(archive.MODERN_SIGHT.search('Great Sand Sea43'))

    def test_the_whole_category_of_a_desert_is_read(self):
        asked = []
        finder = types.SimpleNamespace(_searching_time=lambda: True, report={'queries': []}, _tree=None,
                                       _safe_call=lambda what, call, name, pages, *_, source: asked.append((name, pages)) or ([], []))
        for name, tier in (('Great Sand Sea', 'neighbour'), ('Dunes of Libya', 'neighbour'), ('Coasts of Lewis', 'neighbour'), ('Desert Museum', 'named')):
            archive.ArchiveFinder._list(finder, name, lambda *found: None, tier)
        self.assertEqual(asked, [('Great Sand Sea', 2), ('Dunes of Libya', 2), ('Coasts of Lewis', 1), ('Desert Museum', 1)])

    def test_it_is_asked_for_the_ground_not_for_the_thing_on_it(self):
        asked, floor = archive.ground_of(line('They leave things behind.', 'April 1943, Libyan Desert, an abandoned life vest lying on gravel'))
        self.assertEqual((archive.fill_text(asked), floor), ('a photo of empty sand dunes in the open desert', archive.OPEN_SAND_FLOOR))
        ship = line('They look down.', 'a sailing ship on a calm sea')
        self.assertEqual(archive.ground_of(ship), (ship, archive.CUTAWAY_FLOOR))


class TheThingItself(unittest.TestCase):
    def test_a_flare_is_no_empty_dune(self):
        flare = line('A signal flare goes up.', 'April 1943, Libyan Desert, a red signal flare hanging in the night sky, casting glow over empty sand')
        dune, light = photo('Great Sand Sea52', '2009', tier='neighbour'), photo('Signal flare over the desert', '1943', tier='neighbour')
        self.assertFalse(archive.ArchiveFinder._fill_pair(dune, flare, PLAN))
        self.assertTrue(archive.ArchiveFinder._fill_pair(light, flare, PLAN))
        self.assertTrue(archive.ArchiveFinder._fill_pair(dune, archive.ground_of(flare)[0], PLAN))   # Its second view, after the flare.

    def test_a_thing_of_the_shelf_is_found_by_its_whole_name(self):
        def shelf(*things):
            one = photo('Flying Boots', '2010', seen=True, things=list(things))
            one.extra['tier'] = 'stock'
            return one
        boots = line('A pair of flight boots set down.', 'April 1943, Libyan Desert, an empty pair of sheepskin flight boots placed neatly together on open sand at dusk')
        engine = line('The fuel is low.', 'April 1943, night sky over Libya, close view of a B-24 engine with its propeller standing still in moonlight')
        self.assertTrue(archive.ArchiveFinder._fill_pair(shelf('flight boots'), boots, PLAN))
        self.assertTrue(archive.ArchiveFinder._fill_pair(shelf('b-24 engine'), engine, PLAN))
        self.assertFalse(archive.ArchiveFinder._fill_pair(shelf('steam engine', 'boots of iron'), boots, PLAN))
        under_glass = shelf('flight boots')
        under_glass.extra['when_said'] = True
        lands = line("And then he lands, and it isn't water.", 'April 1943, Libyan Desert at night, flight boots pressed into dry gravel')
        self.assertTrue(archive.ArchiveFinder._fill_pair(shelf('flight boots'), lands, PLAN))
        self.assertFalse(archive.ArchiveFinder._fill_pair(under_glass, lands, PLAN))   # Under glass in a museum.
        self.assertTrue(archive.ArchiveFinder._fill_pair(under_glass, boots, PLAN))

    def test_the_crew_comes_back_once_for_a_line_about_them_all(self):
        def match(title, index, person):
            return archive.Match(index=index, path=f'{title}.jpg', kind='photo', is_person=person, victim=False, grayscale=False, licence={'title': title}, score=.6, scores={}, reason='')
        lines = [line('It flies.', 'a bomber', index=index) for index in range(24)]
        lines[12] = line("Until there's eight of them.", 'eight airmen standing close together', index=12)
        for far, picture, kept in ((12, 'crew', True), (12, 'dune', False), (4, 'crew', False)):
            lines[far] = line("Until there's eight of them.", 'eight airmen standing close together', index=far)
            first, again = match(picture, 0, picture == 'crew'), match(picture, far, picture == 'crew')
            chosen, asked = {0: first, far: again}, []
            finder = types.SimpleNamespace(_second_showings=archive.ArchiveFinder._second_showings, _plan=PLAN, _hashes={}, report={},
                                           _unshown=lambda rows, uses, chosen, floor=0: asked.extend(row.index for row in rows) or {})
            archive.ArchiveFinder._fresh(finder, lines, chosen, [[1, 2, [first, again]]])
            self.assertEqual(far not in asked, kept, (far, picture))

    def test_who_is_named_keeps_his_own_portrait(self):
        """30 December 2026: "Howard's eight." had the title page of a book, because "Nellie and Howard" had shown Howard's portrait two lines before."""
        def match(index, hits):
            return archive.Match(index=index, path='howard.jpg', kind='portrait', is_person=True, victim=True, grayscale=True, licence={'title': 'Howard Pitezel'},
                                 score=.9, scores={'hits': hits}, reason='')
        plan = {'wiki_title': 'H. H. Holmes', 'topic': 'H. H. Holmes and the Pitezel children', 'era': '1894', 'region': 'Philadelphia', 'genre': 'fear', 'story': True,
                'people': [{'name': name, 'role': 'victim', 'living': 'no', 'named_in_script': True} for name in ('Howard Pitezel', 'Nellie Pitezel')]}
        says = ['He gets two more of the children, Nellie and Howard.', "Nellie's eleven.", "Howard's eight.", 'He rents a house for them.']
        lines = [archive.read_line(index, {'line': say, 'picture': '1894, a portrait', 'when': '1894'}, plan) for index, say in enumerate(says)]
        for hits, kept in ((['Howard Pitezel', 'howard'], True), (['portrait'], False)):
            first, again = match(0, hits), match(2, hits)
            chosen, asked = {0: first, 2: again}, []
            finder = types.SimpleNamespace(_second_showings=archive.ArchiveFinder._second_showings, _plan=plan, _hashes={}, report={},
                                           _unshown=lambda rows, uses, chosen, floor=0: asked.extend(row.index for row in rows) or {})
            archive.ArchiveFinder._fresh(finder, lines, chosen, [[1, 2, [first, again]]])
            self.assertEqual((2 not in asked, chosen[2] is again), (kept, True), hits)

    def test_through_the_night_is_night(self):
        from youtuber import scene_look
        self.assertTrue(scene_look.is_night("Rip walks and rests, even through the night, and it's freezing."))
        self.assertFalse(scene_look.is_night('They walk all day.'))


class TheLastLine(unittest.TestCase):
    def match(self, title, index, **more):
        return archive.Match(index=index, path=f'{title}.jpg', kind='photo', is_person=False, victim=False, grayscale=False, licence={'title': title}, score=0.6, scores={'fill': True}, reason='', **more)

    def test_the_story_ends_on_the_real_thing(self):
        wheel, dune = self.match('Lady Be Good nosewheel and tire', 0), self.match('Dunes', 2)
        blade = self.match('Lady Be Good propeller', 0, more=[wheel])
        lines = [line('They find it.', 'the wreck', index=0), line('Years go by.', 'dunes', index=1), line('And a radio that still worked.', 'inside the wrecked Lady Be Good', index=2)]
        chosen, uses = {0: blade, 2: dune}, [[1, 1, [blade]], [2, 1, [dune]]]
        finder = types.SimpleNamespace(_plan=PLAN, _hashes={id(wheel): 3})
        archive.ArchiveFinder._last_part(finder, lines, chosen, uses)
        self.assertEqual([chosen[0].licence['title'], chosen[2].licence['title'], chosen[2].more[0].licence['title']],
                         ['Lady Be Good nosewheel and tire', 'Lady Be Good propeller', 'Dunes'])
        self.assertEqual((chosen[2].index, uses[0][2][0] is chosen[2], uses[-1][0]), (2, True, 3))
        before = dict(chosen)
        archive.ArchiveFinder._last_part(finder, lines, chosen, uses)   # It is there already.
        self.assertEqual(before, chosen)

    def test_the_last_line_brings_no_picture_shown_before(self):
        wheel, dune, again = self.match('Lady Be Good nosewheel and tire', 0), self.match('Dunes', 1), self.match('Dunes', 2)
        blade = self.match('Lady Be Good propeller', 0, more=[wheel])
        lines = [line('They find it.', 'the wreck', index=0), line('Years go by.', 'dunes', index=1), line('And a radio that still worked.', 'inside the wrecked Lady Be Good', index=2)]
        chosen, uses = {0: blade, 1: dune, 2: again}, [[1, 1, [blade]], [2, 2, [dune, again]]]
        archive.ArchiveFinder._last_part(types.SimpleNamespace(_plan=PLAN, _hashes={}), lines, chosen, uses)
        self.assertEqual((chosen[2].licence['title'], chosen[2].more, chosen[1] is dune), ('Lady Be Good propeller', [], True))


class TheWreckIsShownWhenItIsFound(unittest.TestCase):
    """29 December 2026: "two geologists spot a plane ... broken in two pieces" was said over an empty desert and a bombing photo: one picture
    for seventeen seconds was too dear, although the wreck's photo had two other views to cut to."""
    LINES = [line_ for line_ in ({'text': 'Nearly sixteen years go by.', 'start': 0.0, 'end': 1.7}, {'text': 'Two geologists spot a plane.', 'start': 2.25, 'end': 18.6},
                                 {'text': 'The diary is with them.', 'start': 19.7, 'end': 29.0})]

    def shown(self, wreck: dict) -> list:
        marks = [{'scene': 0, 'where': 'the sand sea', 'opens': not number} for number in range(3)]
        reals = {0: {'kind': 'photo', 'file': 'dune.jpg'}, 1: {'kind': 'photo', 'file': 'wreck.jpg', **wreck}, 2: {'kind': 'document', 'file': 'diary.jpg'}}
        return [shot['file'] for shot in cutplan.story_shots(self.LINES, ['dune.jpg', 'wreck.jpg', 'diary.jpg'], marks, reals=reals, duration=30.0, offset=400.0, state={})]

    def test_a_photo_with_other_views_may_stay_longer(self):
        views = [{'kind': 'photo', 'file': f'view{number}.jpg', 'key': f'view{number}'} for number in range(2)]
        self.assertEqual(self.shown({'more': views}), ['dune.jpg', 'wreck.jpg', 'diary.jpg'])

    def test_the_storys_own_thing_is_not_passed_over_for_a_landscape(self):
        self.assertEqual(self.shown({'tier': 'own'}), ['dune.jpg', 'wreck.jpg', 'diary.jpg'])
        # Any other photo too, since 30 December 2026: one landscape for twenty seconds is worse than its own two seconds under its own sentence.
        self.assertEqual(self.shown({'tier': 'place'}), ['dune.jpg', 'wreck.jpg', 'diary.jpg'])


class ReadyOnlyWhenItIs(unittest.TestCase):
    def test_the_check_says_how_much_is_wrong(self):
        app = types.SimpleNamespace(_update=mock.Mock(), _note=mock.Mock(), lock=mock.MagicMock())
        edit = types.SimpleNamespace(supply=mock.Mock(), notes=list, check=mock.Mock(return_value={'before_posting': ['a', 'b']}))
        self.assertEqual(AutopilotService._check_edit(app, {}, {}, edit, Path('.'), []), 2)
        edit.check.return_value = {'before_posting': []}
        self.assertEqual(AutopilotService._check_edit(app, {}, {}, edit, Path('.'), []), 0)
        # The longest picture of the first half minute is kept with the counts: the view potential reads it.
        video = {}
        edit.check.return_value = {'before_posting': [], 'rows': [{'status': 'fail'}, {'status': 'warn'}, {'status': 'pass'}],
                                   'measures': {'value': {'first_30s_longest_s': 66.27}, 'where': {}}}
        AutopilotService._check_edit(app, {}, video, edit, Path('.'), [])
        self.assertEqual(video['edit_counts'], {'fail': 1, 'warn': 1, 'longest': 66.3})
        edit.check.return_value = {'before_posting': [], 'rows': [], 'measures': {}}
        AutopilotService._check_edit(app, {}, video, edit, Path('.'), [])
        self.assertEqual(video['edit_counts'], {'fail': 0, 'warn': 0})
        edit.check.side_effect = RuntimeError('no')  # Said in the log only.
        self.assertEqual(AutopilotService._check_edit(app, {}, {}, edit, Path('.'), []), 0)


if __name__ == '__main__':
    unittest.main()
