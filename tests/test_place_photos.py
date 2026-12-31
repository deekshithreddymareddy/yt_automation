"""The real place under the lines that happen there, and what may not be in such a photo (archive.py, 26 December 2026): a helicopter
pad or a hiker in a story of 1900, a seal while the captain speaks, a calm island under a storm; and the shelf of photos kept
on this computer. Offline: the fakes of test_real_photos.py only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive  # noqa: E402
from archive import ArchiveFinder, Polite, PixabayPhotos, CommonsSource  # noqa: E402
from test_real_photos import PLAN, YEARS, BusySearch, Library, Looks, Wiki, hit, noise, photo  # noqa: E402

CALM = [{'line': 'The ship blew her whistle and waited.', 'picture': 'an empty flagpole against a grey sky'},
        {'line': 'Nobody came.', 'picture': 'a big block of stone on a path'},
        {'line': 'The wind had grown to a huge gale.', 'picture': 'a violent storm at sea, huge waves'},
        {'line': 'The clock had stopped.', 'picture': 'an old wall clock in a dim room'},
        {'line': 'The lamp was dark that night.', 'picture': 'a dark headland at night'},
        {'line': 'They looked out from Breasc.', 'picture': 'Breasc, Scotland people on a shore'}]


def low(text):   # Nothing looks like its line: only a place shot can be given (over PLACE_SHOT_FLOOR, under every other floor).
    return -11.0


class PlaceShots(unittest.TestCase):
    def test_only_lines_out_of_doors_by_day_at_the_storys_own_place(self):
        got, _, _, _ = BusySearch.run_plan(self, CALM, matcher=Looks(low))
        given = [bool(match) and bool(match.scores.get('place_shot')) for match in got]
        self.assertEqual(given, [True, True, False, False, False, False])
        self.assertEqual(len({match.licence['title'] for match in got if match}), sum(bool(match) for match in got))  # Each once.
        self.assertIn("own place", got[0].reason)

    def test_a_photo_too_unlike_its_line_is_not_given(self):
        got, _, _, _ = BusySearch.run_plan(self, CALM, matcher=Looks(lambda text: archive.PLACE_SHOT_FLOOR - 1))
        self.assertFalse(any(match and match.scores.get('place_shot') for match in got))

    def test_they_end_when_enough_of_the_video_is_real(self):
        with mock.patch.object(archive, 'REAL_TARGET', -1.0):
            got, _, _, _ = BusySearch.run_plan(self, CALM, matcher=Looks(low))
        self.assertFalse(any(match and match.scores.get('place_shot') for match in got))


class MoreViews(unittest.TestCase):
    ROWS = [{'line': 'The cliffs stood over the sea and he looked at them for a long time.', 'picture': 'sheer grey cliffs over the sea'},
            {'line': 'The clock had stopped.', 'picture': 'an old wall clock in a dim room'}]

    def test_a_line_brings_the_photos_of_its_place_that_no_line_shows(self):
        got, report, _, _ = BusySearch.run_plan(self, self.ROWS)
        self.assertTrue(got[0].more)
        self.assertLessEqual(len(got[0].more), archive.MORE_VIEWS)
        self.assertEqual(report['more_views'], sum(len(match.more) for match in got if match))
        titles = [got[0].licence['title'], *[view.licence['title'] for view in got[0].more]]
        self.assertEqual(len(set(titles)), len(titles))
        for view in got[0].more:
            self.assertTrue(view.licence['author'] and view.licence['licence'] and view.path)
        self.assertEqual(json.loads(json.dumps(got[0].to_dict()))['more'][0]['licence'], got[0].more[0].licence)


class NotOfThatTime(unittest.TestCase):
    def finder(self, years, look):
        finder = ArchiveFinder.__new__(ArchiveFinder)
        finder._years, finder._matcher = years, Looks(look)
        return finder

    def test_what_the_picture_shows_counts_not_only_its_title(self):
        pad = lambda text: -7.1 if 'helicopter' in text else -12.0  # noqa: E731
        view, shot = photo('Rona Isles, southward view from the lighthouse'), noise(1)
        self.assertEqual(self.finder(YEARS, pad)._modern_seen(view, shot), 'a helicopter landing pad')
        self.assertEqual(self.finder(YEARS, lambda text: -12.0)._modern_seen(view, shot), '')
        self.assertEqual(self.finder(YEARS, lambda text: -3.7 if 'asphalt' in text else -7.9)._modern_seen(view, shot), 'a modern road')
        self.assertEqual(self.finder(YEARS, lambda text: -4.3 if 'asphalt' in text else -8.0)._modern_seen(view, shot), '')   # Dirt, or a road of 1929.
        self.assertEqual(self.finder([1987], pad)._modern_seen(view, shot), '')      # A story of 1987 may show it.
        self.assertEqual(self.finder([], pad)._modern_seen(view, shot), '')
        self.assertEqual(self.finder(YEARS, pad)._modern_seen(photo('Rona Isles', year=1912), shot), '')   # Taken then.

    def test_an_animal_is_what_the_viewer_looks_at(self):
        lines = archive.read_line(0, {'line': 'x', 'picture': 'x'}, PLAN)
        self.assertTrue(lines is not None)
        for title in ('Seals on the Rona Isles', 'Rona Isles, puffins', 'Sheep, Rona Isles'):
            self.assertTrue(archive.ANIMALS.search(archive.clean_title(photo(title).title)), title)
        for title in ('Rona Isles, the lighthouse', 'Rona Isles, view west'):
            self.assertFalse(archive.ANIMALS.search(archive.clean_title(photo(title).title)), title)

    def test_christmas_is_not_a_place(self):
        line = archive.read_line(0, {'line': 'On Christmas Eve nobody came.', 'picture': 'Christmas Eve, an empty landing'}, PLAN)
        self.assertEqual([place for place in line.places if 'hristmas' in str(place)], [])


class Shelf(unittest.TestCase):
    ROWS = [{'line': 'He sent word at once.', 'picture': 'December 1900, Scotland a brass telegraph key on a wooden desk'}]

    def videos(self, *libraries):
        """The same story made once for each library, with one folder on the computer."""
        out = []
        with tempfile.TemporaryDirectory() as folder:
            for library in libraries:
                wiki, now = Wiki(stock=library), [0.0]
                wiki.FILES = {}
                http = Polite(fetch=wiki, sleep=lambda seconds: now.__setitem__(0, now[0] + seconds), clock=lambda: now[0])
                finder = ArchiveFinder(cache_dir=Path(folder), http=http, sources=[CommonsSource(http), PixabayPhotos(http, 'k', Path(folder) / 'pixabay')],
                                       matcher=Looks(lambda text: 0.0 if 'telegraph' in text else -9.0))
                out.append(finder.plan_video(PLAN, self.ROWS)[0])
        return out

    def test_a_photo_downloaded_once_is_offered_to_the_next_video(self):
        empty = Library([])
        first, second = self.videos(Library([hit(1, 'telegraph, key, wooden desk')]), empty)
        self.assertEqual(first.licence['source_url'], 'https://pixabay.com/photos/p-1/')
        self.assertIsNotNone(second)
        self.assertEqual((second.licence['source_url'], second.licence['user']), ('https://pixabay.com/photos/p-1/', 'Ann'))
        self.assertFalse([call for call in empty.calls if call[0] == 'download'])

    def shelf(self, review, title='Old Wall Clock', **extra):
        """What the shelf offers of one Commons photo of an old clock, with this review by eye."""
        kept = photo(title, tier='stock', width=2000, height=1500, wide=1280, things=['wall clock', 'clock'])
        kept.extra.update(extra)
        with tempfile.TemporaryDirectory() as folder:
            finder = ArchiveFinder(cache_dir=Path(folder), http=Polite(fetch=Wiki()), sources=[], matcher=Looks())
            finder._pool, finder._refused = {}, {}
            image, side = finder.cache.paths(kept.key)
            image.parent.mkdir(parents=True, exist_ok=True)
            noise(3, (1500, 1125)).save(image)
            side.write_text(json.dumps({'stock': {**vars(kept)}}), encoding='utf-8')
            path = Path(folder) / 'review.json'
            path.write_text(json.dumps(review), encoding='utf-8')
            with mock.patch.object(archive, 'SHELF_REVIEW', path), \
                    mock.patch.object(finder.cache, 'load', lambda key: ({'picture': 1}, None)):
                return [candidate.page_url for candidate, _ in finder._shelf(PLAN, {})]

    def test_a_photo_of_the_builder_waits_until_somebody_looked_at_it(self):
        # "Old Wall Clock" on Commons was a plastic quartz clock.
        page = 'https://commons.wikimedia.org/wiki/Old Wall Clock'
        self.assertEqual(self.shelf({}), [])
        self.assertEqual(self.shelf({'good': {page: ['wall clock']}}), [page])
        self.assertEqual(self.shelf({'good': {page: ['wall clock']}, 'wrong': {page: 'plastic'}}), [])

    def test_the_notice_before_a_thing_is_cut_away(self):
        """29 December 2026: a yellow life vest stood behind its museum's framed notice, and for ten seconds the camera read the notice."""
        from PIL import Image
        vest = photo('Mae West life preserver', tier='stock', width=1280, height=1751)
        picture = Image.new('RGB', (1280, 1751))
        self.assertIs(archive.cut_by_eye(picture, vest), picture)
        vest.extra['cut'] = '0.02,0.06,0.98,0.57'
        self.assertEqual(archive.cut_by_eye(picture, vest).size, (1228, 893))
        for wrong in ('', 'half', '0.5,0,0.2,1', '0,0,2,1'):
            vest.extra['cut'] = wrong
            self.assertIs(archive.cut_by_eye(picture, vest), picture, wrong)
        vest.extra['cut'] = '0.02,0.06,0.98,0.57'
        with tempfile.TemporaryDirectory() as folder:
            finder = ArchiveFinder(cache_dir=Path(folder), http=Polite(fetch=Wiki()), sources=[], matcher=Looks())
            finder.cache.paths(vest.key)[0].parent.mkdir(parents=True, exist_ok=True)
            path, made = finder._frame(vest, {'picture': picture, 'path': 'whole.jpg'})
            self.assertTrue(made['cropped'])
            with Image.open(path) as shown:
                self.assertAlmostEqual(shown.width / shown.height, 1228 / 893, delta=.45)   # No taller than what was cut out.
        words = json.loads(archive.SHELF_REVIEW.read_text(encoding='utf-8'))['good']
        self.assertTrue(any(word.startswith('cut:') for page, shows in words.items() if 'Mae_West' in page for word in shows))
        self.assertEqual(self.shelf({'good': {'https://commons.wikimedia.org/wiki/Old Wall Clock': ['wall clock', 'cut:0,0,1,0.5']}}),
                         ['https://commons.wikimedia.org/wiki/Old Wall Clock'])

    def test_a_cliff_stair_is_outside_and_dark_clouds_are_not_the_night(self):
        for scene in ('a steep stair going down a cliff to the sea', 'the lighthouse tower against dark clouds', 'an empty grassy hilltop'):
            self.assertTrue(archive.by_day_outside(scene), scene)
        for scene in ('', 'a stair in an old house', 'a dark hallway', 'a lighthouse at night', 'storm clouds over an island', 'an iron gate'):
            self.assertFalse(archive.by_day_outside(scene), scene)

    def test_no_line_shows_a_photo_a_second_time_while_another_fits(self):
        # The sixth trial: 14 lines had a photo the video had shown before, and the edit held the picture before it instead.
        def match(index):
            return archive.Match(index=index, path=f'{index}.jpg', kind='photo', is_person=False, victim=False, grayscale=False, licence={},
                                 score=0.5, scores={'tier': 'own'}, reason='')
        lines = [archive.read_line(index, {'line': '', 'picture': picture}, PLAN) for index, picture in
                 enumerate(('the island', 'the sea', 'the stairs on the cliff', 'a violent storm, huge waves', 'the island again'))]
        chosen = {index: match(index) for index in range(5)}
        fresh = match(2)
        chosen[2].more = [fresh]
        finder = ArchiveFinder(http=Polite(fetch=Wiki()), sources=[], matcher=Looks())
        finder._hashes = {id(fresh): 77}
        first, second = [1, 3, [chosen[0], chosen[2], chosen[4]]], [2, 2, [chosen[1], chosen[3]]]
        uses = [first, second]
        finder._fresh(lines, chosen, uses)
        self.assertIs(chosen[2], fresh)               # Another photo of the place.
        self.assertNotIn(3, chosen)                   # The storm is left to film of a storm.
        self.assertIn(4, chosen)                      # Nothing else fits: it keeps the one it has.
        self.assertEqual([len(entry[2]) for entry in uses], [2, 1, 1])

    def test_a_library_photo_is_offered_again_after_a_video_used_it(self):
        # Its row was kept with the mark "via the shelf", and the next video took that for "offered already".
        page = 'https://commons.wikimedia.org/wiki/Old Wall Clock'
        self.assertEqual(self.shelf({'good': {page: ['wall clock']}}, via='shelf', seen=True), [page])
        self.assertEqual(self.shelf({}, via='shelf', seen=True), [])   # ...and "seen" is said by the list, never by the row.

    def test_the_bed_of_a_museum_is_a_bed(self):
        # 28 approved photos were refused as "another museum than the story's": their titles say where they were taken.
        page = 'https://commons.wikimedia.org/wiki/Kinnaird Head Lighthouse Museum lens'
        self.assertEqual(self.shelf({'good': {page: ['lighthouse lens']}}, title='Kinnaird Head Lighthouse Museum lens'), [page])

    def test_no_burning_fire_stands_under_there_was_no_fire(self):
        # The kitchen was cold when he opened the door, and the photo for it had a peat fire glowing.
        def may(things, say, picture):
            seen = photo('Old Range', tier='stock', width=2000, height=1500, wide=1280, things=things)
            seen.extra['seen'] = True
            return ArchiveFinder._fill_pair(seen, archive.read_line(0, {'line': say, 'picture': picture}, PLAN), PLAN)
        ashes = ('There was no fire in it, and nobody had lit one for some days.', 'cold grey ashes in an old iron grate')
        self.assertFalse(may(['peat fire', 'ashes', 'fire'], *ashes))
        self.assertTrue(may(['kitchen range', 'iron grate'], *ashes))
        self.assertTrue(may(['peat fire', 'ashes', 'fire'], 'They sat by it all evening.', 'glowing ashes in an old iron grate'))

    def test_a_photo_of_one_storys_own_house_is_for_that_story_only(self):
        page = 'https://commons.wikimedia.org/wiki/Old Wall Clock'
        self.assertEqual(self.shelf({'good': {page: ['shore station', 'only:Rona']}}), [page])
        self.assertEqual(self.shelf({'good': {page: ['shore station', 'only:Flannan']}}), [])

    def test_a_room_stays_in_its_own_country(self):
        # 26 December 2026: a jail in Iowa stood under "a block of stone was lying on the path" of a Scottish island.
        page = 'https://commons.wikimedia.org/wiki/Old Wall Clock'
        self.assertEqual(self.shelf({'good': {page: ['kitchen', 'in:Britain']}}), [page])
        self.assertEqual(self.shelf({'good': {page: ['kitchen', 'in:America']}}), [])
        self.assertEqual(self.shelf({'good': {page: ['kitchen', 'in:America', 'in:Britain']}}), [page])
        for region, title, lands in (('Villisca, Iowa', '', 'America'), ('New England', '', 'America'), ('Salem, Massachusetts, United States', '', 'America'),
                                     ('Whitechapel, London', '', 'Britain'), ('Eilean Mor, Flannan Isles, Scotland', '', 'Britain'),
                                     ('Bavaria, Germany', '', ''), ('', 'The Villisca axe murders of Iowa', 'America'), ('', 'Why we sleep', 'America Britain')):
            plan = {'region': region, 'title': title}
            self.assertEqual([land for land in ('America', 'Britain') if archive.at_home([land], plan)], lands.split(), (region, title))
            self.assertTrue(archive.at_home([], plan))   # A lighthouse lens looks the same everywhere.

    def test_the_lens_itself_goes_before_a_weak_view_of_the_island(self):
        # 26 December 2026: "he climbed all the way to the lamp" showed the outside of the tower, with a real lens of such a lamp at hand.
        lens = photo('Old lens', tier='stock', width=2000, height=1500, wide=1280, things=['lighthouse lens', 'lens'], seen=True)
        island = photo('The island from the sea', tier='own', width=2000, height=1500, wide=1280)
        line = archive.read_line(0, {'line': 'He climbed to the lamp.', 'picture': 'a large old lighthouse lens with brass fittings'}, PLAN)
        ready = [(island, {'hash': 1, 'picture': noise(1, (1500, 1125)), 'safety': {}}), (lens, {'hash': 2 ** 60 - 1, 'picture': noise(2, (1500, 1125)), 'safety': {}})]
        finder = ArchiveFinder(http=Polite(fetch=Wiki()), sources=[], matcher=Looks())
        for look, shown in ((-4.3, 1), (-0.5, 0)):   # The island only when it truly looks like the line.
            placed = finder._place(ready, np.array([[look, look], [-9.8, -9.8]]), [line], {0: line}, PLAN, [])
            self.assertEqual(placed[0][0], shown, look)

    def test_a_tag_does_not_refuse_what_somebody_looked_at(self):
        # The tags of a lens of the 1880s said "technology".
        lens = photo('Old lens technology', tier='stock', width=2000, height=1500, wide=1280, things=['lens'])
        finder = ArchiveFinder(http=Polite(fetch=Wiki()), sources=[], matcher=Looks())
        with mock.patch.object(archive, 'modern_sight', lambda candidate, plan: 'technology'):
            self.assertIn('modern thing', finder._fill_refusal(lens, PLAN, YEARS))
            lens.extra['seen'] = True
            self.assertNotIn('modern thing', finder._fill_refusal(lens, PLAN, YEARS))

    def runs(self, *says, more=False, rows=2):
        """What _break_runs shows on lines without a picture, with this many photos of the place left (more: they are second views of a line before)."""
        lines = [archive.read_line(index, {'line': say, 'picture': picture}, PLAN) for index, (say, picture) in enumerate(says)]
        finder = ArchiveFinder(http=Polite(fetch=Wiki()), sources=[], matcher=Looks())
        ready = [(photo(f'The island {row}', tier='own', width=2000, height=1500, wide=1280),
                  {'hash': (2 ** 60 - 1) if row else 0, 'picture': noise(row + 1, (1500, 1125)), 'safety': {}}) for row in range(rows)]
        finder._lines, finder._hashes, chosen, uses = lines, {}, {}, []
        owner = mock.Mock(more=[])
        if more:
            views = [mock.Mock() for _ in ready]
            finder._hashes, owner.more, chosen[99] = {id(view): got['hash'] for view, (_, got) in zip(views, ready)}, list(views), owner
            uses = [[got['hash'], 1, []] for _, got in ready]

        def show(candidate, got, line, uses, chosen, *rest):
            chosen[line.index] = mock.Mock(scores={}, more=[], title=candidate.title)
            uses.append([got['hash'], 1, [chosen[line.index]]])
        with mock.patch.object(finder, '_show', show):
            finder._break_runs(ready, np.zeros((rows, 2 * len(lines))), lines, uses, chosen, YEARS)
        return sorted(index for index in chosen if index != 99), len(owner.more)

    def test_a_long_run_of_paintings_is_broken_by_the_place(self):
        # 32 seconds of paintings in a row: a buoy, a lamp, a slate, chalk, a calendar.
        slate, boat = ('There was a slate in the house.', 'an old school slate'), ('That was before he jumped off the boat.', 'a calendar page')
        self.assertEqual(self.runs(slate, slate, slate, slate, boat), ([4], 0))
        self.assertEqual(self.runs(slate, slate, slate, boat), ([], 0))                         # Four are allowed.
        self.assertEqual(self.runs(slate, slate, slate, slate, slate), ([], 0))                 # Nothing is said out of doors.
        self.assertEqual(self.runs(boat, slate, boat, slate, slate, slate), ([2], 0))           # The one that parts the run best.
        storm = ('The boat went out.', 'a violent storm at sea, huge waves')
        self.assertEqual(self.runs(slate, slate, boat, storm, slate, slate), ([], 0))           # A storm is left to film: two short runs.
        self.assertEqual(self.runs(slate, slate, slate, slate, boat, more=True), ([4], 1))      # Only second views are left: one is taken back.
        self.assertEqual(self.runs(slate, slate, slate, slate, boat, rows=0), ([], 0))
        said = ('The boat had a calendar in it.', 'a calendar page')
        self.assertEqual(self.runs(slate, slate, slate, slate, said), ([], 0))                  # The thing itself is spoken of: it must be seen.

    def test_what_was_said_by_eye_decides_the_line(self):
        # A Highland box bed scored under the floor for "an old bunk bed with a grey blanket" and a painting was made.
        bed = photo('Highland cottage bed', tier='stock', width=2000, height=1500, wide=1280, things=['box bed', 'bunk bed', 'bedroom'], seen=True)
        pair = lambda text: ArchiveFinder._fill_pair(bed, archive.read_line(0, {'line': 'x', 'picture': text}, PLAN), PLAN)  # noqa: E731
        self.assertTrue(pair('an old bunk bed with a grey blanket in a small room'))
        self.assertTrue(pair('an empty old bedroom with an iron bed'))
        self.assertTrue(pair('a wooden chair in a bedroom'))              # Its room is right.
        self.assertFalse(pair('an old wall clock in a dim room'))
        bed.extra['things'] = ['iron grate', 'box bed']
        self.assertFalse(pair('an iron bed'))                             # "iron" of one thing and "bed" of another are not an iron bed.
        bed.extra['things'] = ['box bed', 'bunk bed', 'bedroom']
        finder = ArchiveFinder.__new__(ArchiveFinder)
        line = archive.read_line(0, {'line': 'The beds were empty.', 'picture': 'an old bunk bed with a grey blanket'}, PLAN)
        got = {'picture': noise(1, (1280, 960)), 'hash': '0' * 16, 'safety': {}}
        table = np.array([[-9.0, -12.0]])
        self.assertIn(0, finder._place([(bed, got)], table, [line], {0: line}, PLAN, []))
        bed.extra.pop('seen')
        self.assertEqual(finder._place([(bed, got)], table, [line], {0: line}, PLAN, []), {})


if __name__ == '__main__':
    unittest.main()
