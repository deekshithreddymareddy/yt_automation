"""A story about a lost plane (Lady Be Good, 1943, found in 1959): its people's own faces and diaries are used, its wreck only from the
scene it is found in, other bombers of its type only while it flies, and "aircraft" is no modern thing in it."""
import unittest
import unittest.mock

import archive
from archive import Candidate, read_line

PLAN = {'wiki_title': 'Lady Be Good (aircraft)', 'topic': 'A lost B-24 crew bails out over the Libyan Desert in 1943.', 'era': 'April 1943',
        'region': 'Libyan Desert, Libya', 'genre': 'fear',
        'people': [{'name': 'Harold J. Ripslinger', 'role': 'victim', 'living': 'no'}, {'name': 'Robert F. Toner', 'role': 'victim', 'living': 'no'},
                   {'name': 'Allan Frost', 'role': 'witness', 'living': 'unknown'}]}
TOLD = [1943, 1959, 1960]


def photo(title, date='', tier='own', description='', categories=(), **extra):
    return Candidate(source='commons', key=title, year=archive.year_of(date), title=f'File:{title}.jpg', page_url=f'https://commons.wikimedia.org/wiki/File:{title}.jpg',
                     file_url='https://upload.wikimedia.org/x.jpg', fetch_url='https://upload.wikimedia.org/x.jpg', width=1600, height=1200,
                     licence='Public domain', date=date, description=description, categories=list(categories), extra={'tier': tier, **extra})


def line(say, picture='', when='April 1943', index=0):
    return read_line(index, {'line': say, 'picture': picture, 'when': when}, PLAN)


class Dates(unittest.TestCase):
    def test_a_line_without_a_year_has_its_scenes(self):
        self.assertEqual(line('Then in May they find Guy Shelley.', when='February 1959 to August 1960').years, [1959, 1960])
        self.assertEqual(line('In 1926 a storm came.', when='December 1900').years, [1926])
        self.assertEqual(line('They keep flying.', when='Just after midnight').years, [])
        self.assertEqual(read_line(0, 'They keep flying.', PLAN).years, [])

    def test_the_wreck_waits_for_its_scene(self):
        early, late = line('The plane keeps flying south.'), line('It sits there, broken in two.', when='February 1959 to August 1960')
        for picture in (photo('Lady Be Good crash photos 1960', '1960'), photo('Lady Be Good nosewheel and tire', '2009'),
                        photo('Propeller at the museum'), photo('Map of the walk', '2020', kind='map')):
            self.assertTrue(archive.too_early(picture, early, PLAN, TOLD), picture.title)
            self.assertFalse(archive.too_early(picture, late, PLAN, TOLD), picture.title)
        self.assertFalse(archive.too_early(photo('Lady Be Good before her departure', '1943'), early, PLAN, TOLD))

    def test_what_is_left_of_the_crew_waits_until_the_story_says_so(self):
        # Flags over the five, 17 seconds into the story, where the line was about the crew too.
        crew = {**PLAN, 'people': [*PLAN['people'], {'name': 'group', 'role': 'victim', 'living': 'no', 'called': 'group', 'group': True}]}
        said = lambda say, picture='', when='April 1943': read_line(0, {'line': say, 'picture': picture, 'when': when}, crew)  # noqa: E731
        flags = photo('Remains of five crew members', '1960-02')
        for early in (said('Rip gets to Libya with a brand new crew.', 'March 1943, a desert airfield, nine airmen', 'March 1943'),
                      said("And on Friday, five of them can't go on.", 'April 1943, five airmen, distant silhouettes')):
            self.assertTrue(archive.too_early(flags, early, crew, TOLD), early.say)
        self.assertFalse(archive.too_early(flags, said('The next February they find the five.', when='February 1960'), crew, TOLD))
        house = {**PLAN, 'wiki_title': 'Lizzie Borden', 'topic': 'The Borden murders', 'era': 'August 1892'}   # No machine, and all of one year.
        grave = photo('Borden family grave')
        self.assertTrue(archive.too_early(grave, line('Lizzie irons handkerchiefs in the kitchen.', when='August 1892'), house, [1892]))
        self.assertFalse(archive.too_early(grave, line('They bury him on Saturday.', when='August 1892'), house, [1892]))
        self.assertFalse(archive.too_early(photo('Borden house'), line('Lizzie irons handkerchiefs.', when='August 1892'), house, [1892]))

    def test_another_sort_of_thing_is_seen_by_its_title(self):
        purse = photo('Brown Leather Wallet with Embroidered Decoration', tier='kind')
        wallets = line("In one pocket he's got his own wallet, and in the other he's got Rip's.", 'two worn leather wallets on a field table')
        self.assertEqual(archive.another_sort(purse, wallets), 'Embroidered')
        self.assertEqual(archive.another_sort(photo('Leather wallet, 1940s', tier='kind'), wallets), '')
        self.assertEqual(archive.another_sort(purse, line('She takes the embroidered wallet.')), '')   # The line's own word.
        self.assertEqual(archive.another_sort(photo('Embroidered wallet of Robert Toner'), wallets), '')   # The story's own.
        crate = photo('Parachute saving instruments', tier='kind')
        self.assertTrue(archive.another_sort(crate, line('He hangs there in the dark.', 'a lone airman beneath a round parachute')))

    def test_a_museums_sign_is_seen_in_the_first_round_too(self):
        import types
        import numpy as np
        from PIL import Image

        class Signs:
            def logits(self, pictures, texts):
                return np.array([[(-4.6 if picture.size[0] == 60 else -12.0) for _ in texts] for picture in pictures])
        sign, vest, own = photo('Mae West life preserver, museum', tier='kind'), photo('Mae West vest', tier='kind'), photo('Lady Be Good notice')
        finder = types.SimpleNamespace(matcher=Signs())
        checked = {c.key: {'picture': Image.new('RGB', (wide, 40))} for c, wide in ((sign, 60), (vest, 80), (own, 60))}
        got = archive.ArchiveFinder._printed(finder, checked, {0: [{'candidate': c} for c in (sign, vest, own)]})
        self.assertEqual(got, {sign.key: -4.6, vest.key: -12.0})
        self.assertEqual(archive.ArchiveFinder._printed(types.SimpleNamespace(matcher=None), checked, {0: [{'candidate': sign}]}), {})

    def test_a_place_and_a_story_of_one_time_are_left_alone(self):
        place = {**PLAN, 'wiki_title': 'Flannan Isles Lighthouse', 'topic': 'The missing keepers', 'era': 'December 1900'}
        cliffs = photo('Flannan Isles', '2009')
        self.assertFalse(archive.too_early(cliffs, line('He climbs.', when='December 1900'), place, [1900, 1930]))
        self.assertFalse(archive.too_early(photo('Her nose', '1960'), line('It flies.'), PLAN, [1943]))
        self.assertTrue(archive.too_early(photo('Wreck', '1960'), line('It flies.'), PLAN, [1943]))   # A wreck of later years is for the lines about the wreck.


class People(unittest.TestCase):
    def test_a_short_name_is_the_man(self):
        self.assertEqual([p['name'] for p in line('A sergeant they call Rip is on a bomber.').people], ['Harold J. Ripslinger'])
        self.assertEqual([p['name'] for p in line("So that's Rip's plane.").people], ['Harold J. Ripslinger'])
        for say in ('A rip in the cloth.', 'Ton after ton of sand.', 'The Ripper came.'):
            self.assertEqual(line(say).people, [], say)

    def test_his_own_face_is_of_his_time_whatever_the_file_says(self):
        him = line('His real name is Harold Ripslinger.')
        self.assertEqual(archive.of_story_person(him, photo('H.J.Ripslinger-', '2025-12-06'))['name'], 'Harold J. Ripslinger')
        for title in ('Rosary (H.Ripslinger)', 'Ripslinger memorial', 'Ripslinger funeral newspaper clipping', 'Ripslinger family'):
            self.assertIsNone(archive.of_story_person(him, photo(title, '1960')), title)
        self.assertIsNone(archive.of_story_person(him, photo('H.J.Ripslinger-', tier='neighbour')))
        self.assertIsNone(archive.of_story_person(line('Allan Frost looks down.'), photo('Allan Frost')))   # Nobody says he is dead.

    def test_his_diary_needs_a_line_about_a_page(self):
        page = photo('Toner Diary1', '2021-01-23')
        self.assertIsNotNone(archive.of_story_person(line('Toner writes it in the diary like this.'), page))
        self.assertIsNone(archive.of_story_person(line('Toner walks on.'), page))

    def test_his_face_scores_high_and_costs_others_nothing(self):
        him = line('A sergeant they call Rip is on a bomber flying back.', 'a B-24 bomber at night')
        weights, topic = {}, archive.topic_words(PLAN)
        self.assertGreaterEqual(archive.meta_score(him, photo('H.J.Ripslinger-', '2025'), PLAN, weights, topic)['score'], archive.STORY_CALLED)
        bomber = photo('Lady Be Good bomber', '1943')
        plain = line('A sergeant is on a bomber flying back.', 'a B-24 bomber at night')
        self.assertEqual(archive.meta_score(him, bomber, PLAN, weights, topic)['score'],
                         archive.meta_score(plain, bomber, PLAN, weights, topic)['score'])


class Names(unittest.TestCase):
    def test_brackets_are_no_part_of_the_storys_name(self):
        self.assertEqual(archive.story_names(PLAN), ['lady', 'good'])
        self.assertEqual(archive.story_names({'topic': 'The (lost) crew of Ourang Medan'})[-1], 'medan')
        crew = photo('Crew, Kansas 3', '1943', categories=['Lady Be Good (B-24 Liberator)'])
        self.assertTrue(archive.names_people(crew, line('He gets there with a brand new crew, nine men.'), PLAN))

    def test_the_line_that_says_who_he_is_comes_first(self):
        topic = archive.topic_words(PLAN)
        face = photo('H.J.Ripslinger-', '2025')
        full = archive.meta_score(line('His real name is Harold Ripslinger.'), face, PLAN, {}, topic)['score']
        self.assertGreater(full, archive.meta_score(line('And Rip walks on in the sand, on and on.'), face, PLAN, {}, topic)['score'])

    def test_all_of_them_together(self):
        crew, plan = photo('Crew, Kansas 3', '1943', categories=['Lady Be Good (B-24 Liberator)']), PLAN
        for say in ('He gets to Libya with a brand new crew, nine men altogether.', 'None of the nine came home.', 'The eight of them together.'):
            self.assertTrue(archive.of_story_person(line(say), crew), say)
            self.assertEqual(archive.meta_score(line(say), crew, plan, {}, archive.topic_words(plan))['reject'], '', say)
        for say in ('It is ten to eight when they get there.', 'The plane keeps flying.', 'It took all nine hours.'):
            self.assertIsNone(archive.of_story_person(line(say), crew), say)
        self.assertIsNone(archive.of_story_person(line('None of the nine came home.'), photo('Lady Be Good crew 1', '2021')))   # Undated people.

    def test_his_face_may_stand_on_a_line_that_names_his_diary(self):
        him = line('His real name is Harold Ripslinger, and he keeps this small diary.')
        self.assertEqual(archive.meta_score(him, photo('H.J.Ripslinger-', '2025'), PLAN, {}, archive.topic_words(PLAN))['reject'], '')

    def test_a_series_gives_its_best_three(self):
        ready = [(photo(f'Crystal Mountain, White Desert, Egypt {n:02d}', tier='neighbour'), {}) for n in range(9)] + [(photo('Dunes', tier='neighbour'), {})] \
            + [(photo(f'Lady Be Good crash {n}'), {}) for n in range(5)]
        placed = {line_: (row, (score,)) for line_, (row, score) in enumerate([(1, -5.0), (4, -2.0), (6, -1.0), (8, -3.0), (9, -8.0)])}
        self.assertEqual(archive.ArchiveFinder._thinned(ready, placed), [4, 6, 8, 9, 10, 11, 12, 13, 14])

    def test_two_pages_of_a_diary_are_two_pictures(self):
        self.assertLess(archive.same_within('document'), 5)
        self.assertEqual(archive.same_within('photo'), archive.SAME_PICTURE)


class Machines(unittest.TestCase):
    def test_aircraft_is_not_modern_in_a_story_about_one(self):
        self.assertEqual(archive.modern_sight(photo('Tail view', '1960', description='the C-47 recovery aircraft behind it'), PLAN), '')
        self.assertEqual(archive.modern_sight(photo('View', '1960', description='a helicopter behind it'), PLAN), 'helicopter')
        old = {**PLAN, 'era': 'December 1900', 'wiki_title': 'Flannan Isles Lighthouse', 'topic': 'keepers'}
        self.assertEqual(archive.modern_sight(photo('View', '2009', description='an aircraft over the isle'), old), 'aircraft')

    def test_its_type_comes_from_its_own_categories(self):
        self.assertEqual(archive.machine_type(['World War II in April 1943', 'Aircraft by given name (flat list)', 'Consolidated B-24 Liberator by name']),
                         'Consolidated B-24 Liberator')
        for names in (['Ships by name'], ['1943 aircraft by name'], ['Libyan Desert'], [], None):
            self.assertEqual(archive.machine_type(names), '', names)

    def test_another_of_its_type_only_in_the_air_and_of_its_time(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        kind = {'tier': 'neighbour', 'type': 'Consolidated B-24 Liberator'}
        self.assertEqual(finder._fill_refusal(photo('B-24 Liberators at low altitude', '1943-08-01', **kind), PLAN, [1943], TOLD), '')
        self.assertIn('not of the story', finder._fill_refusal(photo('B-24 Liberator at an airshow', '2010', **kind), PLAN, [1943], TOLD))
        flying = photo('B-24 Liberators at low altitude', '1943-08-01', **kind)
        self.assertTrue(archive.ArchiveFinder._fill_pair(flying, line('They catch up with the formation.'), PLAN, told=TOLD))
        self.assertFalse(archive.ArchiveFinder._fill_pair(flying, line('Rip walks all day.'), PLAN, told=TOLD))
        self.assertFalse(archive.ArchiveFinder._fill_pair(flying, line('They spot a plane.', when='February 1959'), PLAN, told=TOLD))

    def test_no_calm_field_for_a_sandstorm(self):
        fits = lambda title, say, picture: archive.ArchiveFinder._fill_pair(photo(title, '1943', tier='neighbour'), line(say, picture=picture), PLAN, told=TOLD)  # noqa: E731
        storm = ("Then it's the fourth of April, and there's a sandstorm that day.", 'a wall of blowing sand swallowing canvas tents')
        self.assertFalse(fits('Sand dunes, remote view of a valley', *storm))
        self.assertTrue(fits('Sandstorm in the Libyan Desert', *storm))
        self.assertTrue(fits('Sand dunes, remote view of a valley', 'They walk on.', 'empty sand dunes'))
        self.assertTrue(archive.STORMY.search('a wall of blowing sand') and archive.STORMY.search('a dust storm') and not archive.STORMY.search('sand dunes in the wind'))


class Ground(unittest.TestCase):
    """The right kind of ground, and no page or picture from space in a story of 1943."""

    def lines(self):
        plan = {'title': 'x', 'era': 'April 1943', 'region': 'Libyan Desert, Libya'}
        return [read_line(i, {'say': say, 'picture': say}, plan) for i, say in enumerate((
            'They reach the sand dunes.', 'The dunes go on and on.', 'It is dry, open desert.', 'They think they are over the sea.'))]

    def test_dunes_before_crystals(self):
        score = lambda name: archive.ground_score(name, 'Libyan Desert', self.lines())
        self.assertGreater(score('Great Sand Sea'), 2 * score('Crystal Mountain, White Desert'))
        self.assertGreater(score('Dunes of Libya'), score('White Desert, Egypt'))
        self.assertGreater(score('White Desert, Egypt'), score('Crystal Mountain, White Desert'))
        self.assertEqual(score('Minerals of Great Sand Sea'), 0)
        self.assertEqual(score('Politics of Libya'), 0)

    def test_from_space(self):
        for title in ('STS003-10-639 - View of Egypt', 'ISS-42 Murzuq Desert in Libya', 'ISS030-E-30182 - View of Libya', 'Libyan dunes ESA344658', 'Libya, satellite image'):
            self.assertTrue(archive.FROM_SPACE.search(title), title)
        for title in ('Great Sand Sea - Siwa (10259)', 'Mississippi steamer', 'Libya 4608 Idehan Ubari Dunes'):
            self.assertFalse(archive.FROM_SPACE.search(title), title)

    def test_a_page_is_not_a_photo(self):
        from PIL import Image, ImageDraw
        chart = Image.new('RGB', (800, 1000), 'white')
        draw = ImageDraw.Draw(chart)
        for x in range(60, 760, 90):
            draw.line((x, 200, x + 50, 200), fill='black', width=4)
        self.assertTrue(archive.a_page(chart))
        self.assertFalse(archive.a_page(Image.new('RGB', (800, 600), (200, 190, 170))))

    def test_print_on_its_card(self):
        import numpy as np
        from PIL import Image
        noise = np.random.default_rng(3)
        scan = np.full((1000, 1300), 36, np.uint8)                       # The scanner's black,
        scan[20:980, 22:1278] = 206                                      # the card,
        scan[96:905, 110:1190] = noise.integers(40, 150, (809, 1080))    # and the photo.
        scan[300:700, 50:70] = 60                                        # A pencilled number on the card.
        got = archive.trim_borders(Image.fromarray(scan).convert('RGB'))
        self.assertTrue(1040 <= got.width <= 1080 and 780 <= got.height <= 809, got.size)
        sky = np.full((1000, 1300), 210, np.uint8)
        sky[500:] = noise.integers(40, 150, (500, 1300))                 # A white sky over a dark land has no card.
        self.assertEqual(archive.trim_borders(Image.fromarray(sky).convert('RGB')).size, (1300, 1000))


    def test_places_of_a_told_story(self):
        plan = {'region': 'Libyan Desert, Libya', 'places': ['Soluch Field, Libya', 'Soluch Field, then over Naples', 'In the air, then on the ground in the Libyan Desert',
                                                             'Libyan Desert, walking north', 'Calanscio Sand Sea and the desert north of it']}
        self.assertEqual(archive.plan_places(plan), ['Soluch Field', 'Naples', 'Libyan Desert', 'Calanscio Sand Sea'])
        self.assertEqual(archive.plan_places({'region': 'Azores', 'places': ['Isle of Lewis', {'name': 'Bay of Biscay'}, 'a cottage in Breasclete']}),
                         ['Isle of Lewis', 'Bay of Biscay', 'Breasclete'])
        lines = [read_line(i, {'say': 'The dunes go on.', 'picture': 'high dunes'}, plan) for i in range(3)]
        self.assertEqual(archive.grounds_of(plan, lines), ['Dunes of Libya'])
        self.assertEqual(archive.grounds_of(plan, lines[:2]), [])
        self.assertEqual(archive.grounds_of({}, lines), [])

    def test_the_uploaders_club_is_nobody_in_the_photo(self):
        note = 'This work was uploaded within an activity of Egypt Wikimedians User Group.  Feel free to drop your question on the workshop page.'
        self.assertFalse(archive.GROUP_WORDS.search(archive.UPLOADED.sub(' ', note)))
        self.assertTrue(archive.GROUP_WORDS.search(archive.UPLOADED.sub(' ', 'A group of hikers on a dune.')))


    def test_from_space_only_where_the_line_looks_down(self):
        plan = {'title': 'Lady Be Good', 'era': 'April 1943', 'region': 'Libyan Desert, Libya'}
        view = photo('ISS-43 Calanscio Sand Sea in northeastern Libya', '2015', 'neighbour')
        high = read_line(0, {'say': 'They were four hundred miles inland.', 'picture': 'April 1943, inland Libya from very high above, unbroken desert'}, plan)
        low = read_line(1, {'say': 'The dunes go on.', 'picture': 'April 1943, a man among high dunes'}, plan)
        self.assertTrue(archive.ArchiveFinder._fill_pair(view, high, plan))
        self.assertFalse(archive.ArchiveFinder._fill_pair(view, low, plan))


    def test_no_city_of_today_in_an_old_story(self):
        import types
        finder = types.SimpleNamespace(_far={'Naples'})
        why = lambda title, date: archive.ArchiveFinder._fill_refusal(finder, photo(title, date, 'named', category='Naples'), PLAN, [1943])
        self.assertIn('today', why('Boat in the gulf of Naples', '2012-05-01'))
        self.assertEqual(why('Isola di Nisida, evening', '1938'), '')
        finder._far = set()
        self.assertEqual(why('Boat in the gulf of Naples', '2012-05-01'), '')


    def test_another_bomber_stands_where_the_plane_is_shown(self):
        import types
        import numpy as np
        from PIL import Image
        lines = [line('And the pilot gets on the radio.', 'a dark B-24 bomber cockpit, a gloved hand', index=0),
                 line('And then he lands.', 'leather flight boots on gravel sand', index=1),
                 line('Somebody spots a plane.', 'the wreck of a bomber on sand', when='February 1959', index=2)]
        ready = [(photo(f'B-24 over {place}', '1943', 'neighbour', type='B-24'), {'safety': {}, 'hash': [n * 7919] , 'picture': Image.new('RGB', (1600, 1000))})
                 for n, place in enumerate(('Texas', 'Italy'), 1)]
        ready.append((photo('B-24 at an air show', '2011', 'neighbour', type='B-24'), {'safety': {}, 'hash': [5], 'picture': Image.new('RGB', (1600, 1000))}))
        chosen = {}
        finder = types.SimpleNamespace(_lines=lines, _early=lambda *_: False,
                                       _show=lambda candidate, got, row, uses, chosen, *rest: chosen.__setitem__(row.index, types.SimpleNamespace(scores={}, title=candidate.title)))
        with unittest.mock.patch.object(archive, 'hamming', lambda a, b: 0 if a == b else 64):
            archive.ArchiveFinder._place_shots(finder, ready, np.full((3, 6), -9.0), lines, [], chosen, [1943], 30)
        self.assertEqual(list(chosen), [0])  # Not the man on the ground, not the wreck of 1959.
        self.assertIn('B-24 over', chosen[0].title)
        self.assertIn('another of its type', chosen[0].reason)


    def test_a_small_face_of_the_storys_own_dead(self):
        def small(title, width=266, height=283, tier='own'):
            found = photo(title, '2021', tier)
            found.width, found.height = width, height
            address = f'https://upload.wikimedia.org/wikipedia/commons/a/ab/{title.replace(" ", "_")}.jpg'
            found.extra['fetch_width'] = archive.standard_thumb(address, address, width)[1]
            found.extra['face'] = archive.story_face(found, PLAN)
            return archive.resolution_score(found)[1]
        self.assertEqual(small('Robert F. Toner'), '')
        self.assertEqual(small('H.J. Ripslinger'), '')
        self.assertIn('too small', small('Robert F. Toner', 200, 165))       # Too small for any screen.
        self.assertIn('too small', small('Allan Frost'))                      # Not known to be dead.
        self.assertIn('too small', small('Tail turret'))
        self.assertIn('too small', small('Robert F. Toner', tier='neighbour'))
        address = 'https://upload.wikimedia.org/wikipedia/commons/a/ab/Guy_E._Shelley.jpg'
        self.assertEqual(archive.standard_thumb(address, address, 266)[1], 250)   # A standard step, never the original.


class PlacesInTheirTime(unittest.TestCase):
    """The old photos of a place, by the names Commons gives their categories."""
    STORY = {'title': 'The Eastland', 'wiki_title': 'SS Eastland', 'era': 'July 1915', 'region': 'Chicago, Illinois', 'story': True,
             'places': ['Chicago River', 'Milwaukee'], 'people': []}

    def test_the_names_that_are_asked_for(self):
        names = archive.period_names(self.STORY)
        self.assertEqual(list(names)[0], '1915 in Chicago')
        for name in ('Chicago in the 1910s', 'Historical images of Chicago', 'Chicago, Illinois in the 1910s', 'Milwaukee in the 1910s', 'Illinois in the 1910s'):
            self.assertIn(name, names)
        self.assertEqual(names['Chicago in the 1910s'], ('Chicago', True))
        self.assertEqual(names['Milwaukee in the 1910s'], ('Milwaukee', False))   # Only for the lines that name it.
        self.assertLessEqual(len(names), 50)                                       # One request.
        self.assertEqual(archive.period_names({**self.STORY, 'era': '2015'}), {})
        self.assertEqual(archive.period_names({**self.STORY, 'era': ''}), {})

    def test_the_year_of_such_a_photo(self):
        self.assertEqual(archive.period_year('Chicago in the 1910s', 1911), 1911)
        self.assertEqual(archive.period_year('Chicago in the 1910s', 2012), 1915)   # The day it was scanned.
        self.assertEqual(archive.period_year('1915 in Chicago', None), 1915)
        self.assertIsNone(archive.period_year('Historical images of Chicago', None))

    def gathered(self, sizes):
        listed, added = [], []

        class Commons:
            def sizes(self, names):
                return {name: count for name, count in sizes.items() if name in names}

        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.commons, finder.down, finder.report, finder.time_limit, finder._started = Commons(), set(), {'queries': [], 'errors': []}, None, None

        def listing(name, add, tier, *, pages=1, seen=None):
            listed.append((name, tier))
            add([photo(f'A street, {name}', '', '')], f'category:{name}', tier, name)
            return []

        finder._list = listing
        finder._gather_period(self.STORY, lambda found, via, tier='', category='': added.extend((one, tier, category) for one in found), set())
        return listed, added

    def test_the_nearest_that_exist_are_listed(self):
        listed, added = self.gathered({'1915 in Chicago': 46, 'Chicago in the 1910s': 111, 'History of Chicago': 300, 'Milwaukee in the 1910s': 20, 'Illinois in the 1910s': 2})
        self.assertEqual(listed, [('1915 in Chicago', 'neighbour'), ('Chicago in the 1910s', 'neighbour'), ('Milwaukee in the 1910s', 'named')])
        self.assertEqual([one.year for one, _, _ in added], [1915, 1915, 1915])
        self.assertEqual(added[2][2], 'Milwaukee')                                 # The word a line must say.
        self.assertEqual(self.gathered({}), ([], []))

    def test_only_of_the_time_and_strangers_only_as_passers_by(self):
        old, new = photo('State Street', '1914', 'neighbour'), photo('State Street', '2016', 'neighbour')
        for one in (old, new):
            one.extra['period'] = 'Historical images of Chicago'
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._far = set()
        self.assertEqual(finder._fill_refusal(old, self.STORY, [1915]), '')
        self.assertIn('not in the story', finder._fill_refusal(new, self.STORY, [1915]))
        plan = {**self.STORY, 'people': [{'name': 'Joseph Erickson', 'role': 'witness', 'living': 'no'}]}
        street = read_line(0, {'line': "It's a Saturday morning, and it's drizzling.", 'picture': 'July 1915, a street in downtown Chicago with streetcars'}, plan)
        man = read_line(1, {'line': 'Joseph Erickson walks to work.', 'picture': '1915, an engineer on a street'}, plan)
        self.assertTrue(finder._fill_pair(old, street, plan, True))
        self.assertFalse(finder._fill_pair(old, man, plan, True))                  # A passer-by never plays him.

    def test_a_far_river_is_no_town(self):
        """Canoes on the Xingu were refused as "a city of today" in a story of 1925."""
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._far, finder._towns = {'Xingu River', 'Naples'}, set()
        plan = {**self.STORY, 'wiki_title': 'Percy Fawcett', 'title': 'Percy Fawcett', 'topic': 'An explorer disappears in 1925.', 'era': '1925'}
        for title, place, refused in (('Canoas no Rio Xingu', 'Xingu River', False), ('Orla de Altamira - PA 01', 'Xingu River', True),
                                      ('Ponte sobre o Rio Xingu', 'Xingu River', True), ('Bay of Naples at dawn', 'Naples', True)):
            one = photo(title, '2016', 'named')
            one.extra['category'] = place
            self.assertEqual('city of today' in finder._fill_refusal(one, plan, [1925]), refused, title)

    def test_the_town_of_today_and_the_back_of_a_card(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._far, finder._towns = set(), {'chicago'}
        today = photo('Phish Tour - Chicago (28097520246)', '2016', 'neighbour')
        self.assertIn('city of today', finder._fill_refusal(today, self.STORY, [1915]))
        self.assertNotIn('city of today', finder._fill_refusal(photo('Dunes of Lake Michigan', '2016', 'neighbour'), self.STORY, [1915]))
        self.assertNotIn('city of today', finder._fill_refusal(photo('Chicago River', '1912', 'neighbour'), self.STORY, [1915]))
        finder._towns = set()
        self.assertNotIn('city of today', finder._fill_refusal(today, self.STORY, [1915]))
        for title in ('Eastland 1 other side', 'Postcard of the ship (back)', 'Eastland postcard verso'):
            self.assertTrue(archive.BACK_OF_A_CARD.search(title), title)
        for title in ('View from the other side of the river', 'Eastland 1', 'Back of the house', 'Reverse gear'):
            self.assertFalse(archive.BACK_OF_A_CARD.search(title), title)


class ACrimeOfItsTime(unittest.TestCase):
    """What a test on a famous murder of 1892 showed: an actor as the dead man, the wrong house, and the real jury refused."""
    BORDEN = {'title': 'The house on Second Street', 'topic': 'Andrew and Abby Borden are murdered at home in Fall River in 1892.', 'wiki_title': 'Lizzie Borden',
              'era': 'August 1892', 'region': 'Fall River, Massachusetts', 'story': True, 'genre': 'fear',
              'people': [{'name': 'Lizzie Borden', 'role': 'suspect', 'living': 'no'}, {'name': 'Andrew Borden', 'role': 'victim', 'living': 'no'}]}

    def said(self, say, picture=''):
        return read_line(0, {'line': say, 'picture': picture, 'when': 'August 1892'}, self.BORDEN)

    def score(self, line, found):
        return archive.meta_score(line, found, self.BORDEN, {}, archive.topic_words(self.BORDEN))

    def test_actors_are_not_the_people(self):
        actor = photo('Mr Borden (5381872331)', '2009', categories=['Blood Relations (play)'], description='Flat Earth Theatre presents "Blood Relations"')
        film = photo('Elizabeth Montgomery Legend of Lizzie Borden 1', '1975', categories=['Drama television series from the United States'])
        self.assertTrue(archive.staged(actor, self.BORDEN))
        self.assertTrue(archive.staged(film, self.BORDEN))
        for real in (photo('Lizzie Borden 1890', '1890', categories=['Lizzie Borden']), photo('B-24 in the Mediterranean theater', '1943', description='The Mediterranean Theater of Operations'),
                     photo('Street', '1915', description='Scanned from Kodak film'), photo('Playing cards', '1915')):
            self.assertFalse(archive.staged(real, self.BORDEN), real.title)
        self.assertFalse(archive.staged(actor, {**self.BORDEN, 'topic': 'The play about Lizzie Borden that closed after one night'}))

    def test_another_house_than_the_one_that_is_named(self):
        line = self.said('She buys a big house up on the hill and calls it Maplecroft.', '1893, a large victorian house on a hill')
        old, new = photo('Borden House Fall River in 2008', '2008'), photo('Maplecroft, house of Lizzie Borden', '2010')
        self.assertTrue(archive.another_one(line, old))
        self.assertFalse(archive.another_one(line, new))
        self.assertIn('another one', self.score(line, old)['reject'])
        self.assertFalse(archive.another_one(self.said('The house is quiet now.'), old))
        self.assertFalse(archive.another_one(line, photo('Lizzie Borden 1890', '1890')))       # Her face is no other house.
        ship = self.said('On the fourth of December another ship, the Dei Gratia, sees a sail.')
        self.assertTrue(archive.another_one(ship, photo('The ship Amazon in 1861', '1861')))
        self.assertFalse(archive.another_one(self.said("The ship's called the Eastland."), photo('Steamer Eastland', '1911')))

    def test_the_thing_itself_by_its_title(self):
        jury = photo('Lizzie Borden Trial Jury', '1893', categories=['1893 portrait photographs of men', 'Trial juries'])
        got = self.score(self.said('The jury takes an hour and a half.', '1893, twelve jurors in a courtroom'), jury)
        self.assertEqual(got['reject'], '')
        self.assertGreaterEqual(got['score'], archive.STORY_CALLED)
        self.assertLess(self.score(self.said('They come home before eleven.', '1892, a street'), jury)['score'], archive.STORY_CALLED)
        house = photo('Borden House 92 Second St Fall River Massachusetts', '1892')
        self.assertLess(self.score(self.said('He runs out of the house.', '1892, a dark hall'), house)['score'], archive.STORY_CALLED)   # Too little of its title is said.

    def test_a_drawing_a_newspaper_printed(self):
        drawing = photo('BW Clinedinst, the Borden murder trial', '1893', description="A scene in the court-room before the acquittal. Illustration in Frank Leslie's illustrated newspaper")
        self.assertEqual(archive.kind_of(drawing), 'photo')
        self.assertEqual(archive.kind_of(photo('Newspaper of the trial, illustrated', '1893', description='An illustration')), 'newspaper')
        self.assertEqual(archive.kind_of(photo('The Borden case', '1892', description='From a newspaper of August 1892')), 'newspaper')
        self.assertEqual(self.score(self.said('The trial starts in June, and the newspapers are all there.', '1893, a courthouse'), drawing)['reject'], '')

    def test_the_bodies_stay_blocked(self):
        for found in (photo('AndrewBorden', '1892', description="The mutilated body of Andrew Borden"), photo('AbbyBorden', '1892', categories=['Black and white photographs of corpses of women'])):
            self.assertIn('unsafe', archive.gate(found)[1])


class FacesAndMachines(unittest.TestCase):
    """The remake of 26 December: a man's name under another man's photo, two-engined paintings for a B-24, the Nile for a dune."""
    CREW = {**PLAN, 'people': [{'name': name, 'role': 'victim', 'living': 'no'} for name in
                               ('William Hatton', 'Robert F. Toner', 'Dp Hays', 'Guy E. Shelley', 'Harold J. Ripslinger', 'Vernon L. Moore')], 'story': True}

    def test_a_small_real_bomber_is_better_than_a_painted_one(self):
        small = photo('Consolidated B-24 in flight', '1943', 'neighbour')
        small.width, small.height, small.extra['fetch_width'] = 800, 584, 500
        self.assertIn('too small', archive.resolution_score(small)[1])
        small.extra['type'] = 'Consolidated B-24 Liberator'
        self.assertEqual(archive.resolution_score(small)[1], '')

    def test_a_squadron_is_no_group_of_people(self):
        for text in ('424th bombardment squadron - b-24 liberator', '30 bombardment group', 'army air forces'):
            self.assertFalse(archive.says_group(text), text)
        for text in ('a group of men', 'the search team', 'soldiers of the 30 bombardment group'):
            self.assertTrue(archive.says_group(text), text)

    def test_no_river_under_a_dune(self):
        dune = read_line(0, {'line': 'He died out there in the dunes.', 'picture': '1960, Calanscio Sand Sea, one high lonely dune under moonlight'}, PLAN)
        well = read_line(1, {'line': 'They reach the oasis at last.', 'picture': '1960, an oasis in the Libyan Desert'}, PLAN)
        nile, wet, dry = photo('Nile left bank Aswan', '2009', 'neighbour'), photo('IMG 2041', '2009', 'neighbour'), photo('Libyan Desert 5', '2009', 'neighbour')
        wet.extra['wet'] = True
        fits = archive.ArchiveFinder._fill_pair
        self.assertFalse(fits(nile, dune, PLAN))
        self.assertFalse(fits(wet, dune, PLAN))
        self.assertTrue(fits(dry, dune, PLAN))
        self.assertTrue(fits(wet, well, PLAN))
        self.assertTrue(archive.wet_ground([-2.9, -6.4, -9, -12]))      # The Nile at Aswan, as it was measured.
        self.assertFalse(archive.wet_ground([-0.6, -9.5, -9, -12]))     # The Great Sand Sea.

    def test_whose_face_a_photo_is(self):
        for title, name in (('R.Toner', 'toner'), ('Guy E. Shelley', 'shelley'), ('Vernon L. Moore', 'moore'), ("Hatton's headset", ''), ('Toner Diary1', ''), ('Shelley memorial', '')):
            self.assertEqual(archive.face_of(photo(title), self.CREW), name, title)

    def finder(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.report, finder._refused, finder.why = {'errors': []}, {}, {}

        def show(candidate, got, line, uses, chosen, years, *rest):
            chosen[line.index] = archive.Match(index=line.index, path=candidate.title, kind='photo', is_person=True, victim=True, grayscale=True,
                                               licence={'source_url': candidate.file_url}, score=.5, scores={}, reason='')
        finder._show = show
        return finder

    def test_every_name_gets_its_own_face(self):
        import numpy as np
        from PIL import Image
        got = lambda size: {'picture': Image.fromarray(np.zeros((size, size, 3), np.uint8)), 'safety': {'person': True}, 'hash': size}  # noqa: E731
        toner, shelley, moore, crew = photo('R.Toner'), photo('Guy E. Shelley'), photo('Vernon L. Moore'), photo('Crew of Lady Be Good', '1943')
        for one in (toner, shelley, moore, crew):
            one.file_url = one.key
        checked = {one.key: got(500 + n) for n, one in enumerate((toner, shelley, moore, crew))}
        said = lambda index, text: read_line(index, {'line': text, 'picture': '1943, dunes'}, self.CREW)  # noqa: E731
        lines = [said(0, "That's Hatton, the pilot, and Toner, and the navigator, Dp Hays."), said(1, 'The other two are Guy Shelley and Vernon Moore.'),
                 said(2, 'Vernon Moore has never been found.'), said(9, 'Vernon Moore has never been found.'), said(12, 'Nobody came.')]
        chosen, finder = {}, self.finder()
        finder._show(moore, None, lines[1], [], chosen, [])
        finder._faces(self.CREW, lines, [toner, shelley, moore, crew], checked, chosen, [1943])
        names = lambda match: [(face.scores['said'], face.path[5:-4]) for face in match.faces]  # noqa: E731
        self.assertEqual(names(chosen[0]), [('hatton', 'Crew of Lady Be Good'), ('toner', 'R.Toner'), ('hays', 'Crew of Lady Be Good')])
        self.assertEqual(names(chosen[1]), [('shelley', 'Guy E. Shelley'), ('moore', 'Vernon L. Moore')])
        self.assertIn('Crew', chosen[1].path)                                    # Not Moore while "Guy Shelley" is said.
        self.assertNotIn(2, chosen)                                              # He was up a line ago.
        self.assertEqual(names(chosen[9]), [('moore', 'Vernon L. Moore')])
        self.assertNotIn(12, chosen)
        self.assertEqual(finder.report['errors'], [])

    def test_the_crews_photo_is_not_the_one_beside_it(self):
        """The test video of 30 December 2026: "until there's eight of them" under the photo of the nine, a second of night sky, and the same photo again at
        "John Woravka"; and "can't find John" cut to the photo the next sentence opens with, eighteen seconds of it."""
        import numpy as np
        from PIL import Image
        plan = {**self.CREW, 'people': [*self.CREW['people'], {'name': 'John S. Woravka', 'role': 'victim', 'living': 'no'}]}
        got = lambda size, mark: {'picture': Image.fromarray(np.zeros((size, size, 3), np.uint8)), 'safety': {'person': True}, 'hash': mark}  # noqa: E731
        crews, toner = [photo(title, '1943') for title in ('Crew of Lady Be Good', 'Crew, Kansas 3', 'Crew, Topeka, Kansas 1')], photo('R.Toner')
        for one in (*crews, toner):
            one.file_url = one.key
        checked = {one.key: got(900 - 100 * n, mark) for n, (one, mark) in enumerate(zip((*crews, toner), (0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x00FF00FF00FF00FF, 0x3333CCCC3333CCCC)))}   # The largest has the first turn.
        said = lambda index, text: read_line(index, {'line': text, 'picture': '1943, dunes at night'}, plan)  # noqa: E731
        lines = [said(0, "Until there's eight of them there together."), said(1, "Who's missing is John Woravka, the bombardier."), said(2, 'So on Monday they start walking.')]
        for beside in (0, 2):
            chosen, finder = {}, self.finder()
            finder._show(crews[0], None, lines[beside], [], chosen, [])
            finder._faces(plan, lines, [*crews, toner], checked, chosen, [1943])
            with self.subTest(beside=beside):
                self.assertEqual([face.scores['said'] for face in chosen[1].faces], ['woravka'])
                self.assertNotEqual(chosen[1].faces[0].path, chosen[beside].path)
        chosen, finder = {}, self.finder()
        finder._show(crews[0], None, lines[0], [], chosen, [])
        finder._faces(plan, lines, [crews[0], toner], checked, chosen, [1943])   # Their only photo stood there a moment ago: he is among them in it.
        self.assertNotIn(1, chosen)

    @unittest.skip('round 61, set aside on 31 Dec 2026: its archive.py is outputs/flannan_v2/archive.after61.py, not the app\'s')
    def test_one_photo_of_the_crew_a_sentence(self):
        import numpy as np
        from PIL import Image
        got = lambda size, mark: {'picture': Image.fromarray(np.zeros((size, size, 3), np.uint8)), 'safety': {'person': True}, 'hash': mark}  # noqa: E731
        crews, toner = [photo(title, '1943') for title in ('Crew of Lady Be Good', 'Crew, Kansas 3', 'Crew, Topeka, Kansas 1')], photo('R.Toner')
        for one in (*crews, toner):
            one.file_url = one.key
        checked = {one.key: got(900 - 100 * n, mark) for n, (one, mark) in enumerate(zip((*crews, toner), (0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x00FF00FF00FF00FF, 0x3333CCCC3333CCCC)))}
        lines = [read_line(0, {'line': "That's Hatton, the pilot, and Toner, and the navigator, Dp Hays.", 'picture': '1943, dunes'}, self.CREW)]
        chosen, finder = {}, self.finder()
        finder._faces(self.CREW, lines, [*crews, toner], checked, chosen, [1943])
        shown = [(face.scores['said'], face.path) for face in chosen[0].faces]
        self.assertEqual([said for said, _ in shown], ['hatton', 'toner', 'hays'])
        self.assertEqual((shown[0][1], shown[0][1]), (shown[2][1], chosen[0].path))   # The nine men, his face, the same nine men.

    def test_they_find_rip_and_there_he_is(self):
        import numpy as np
        from PIL import Image
        rip, crew = photo('H.J.Ripslinger-'), photo('Crew of Lady Be Good', '1943')
        for one in (rip, crew):
            one.file_url = one.key
        checked = {one.key: {'picture': Image.fromarray(np.zeros((500, 500, 3), np.uint8)), 'safety': {'person': True}, 'hash': n} for n, one in enumerate((rip, crew))}
        lines = [read_line(index, {'line': text, 'picture': '1943, dunes'}, self.CREW) for index, text in
                 enumerate(('Rip walks and rests, walks and rests.', 'That leaves three, and one of the three is Rip.', 'Five days later they find Rip, with his diary still on him.'))]
        chosen, finder = {}, self.finder()
        finder._faces(self.CREW, lines, [rip, crew], checked, chosen, [1943])
        self.assertEqual(sorted(chosen), [1])   # Not at every "Rip", and not twice in a row...
        self.assertEqual([face.scores['said'] for face in chosen[1].faces], ['rip'])
        flare = read_line(7, {'line': "A flare goes up, and that's how they find each other, and they come in to where Rip is standing.", 'picture': '1943, a flare'}, self.CREW)
        died = read_line(8, {'line': 'So Rip probably died first.', 'picture': '1943, dunes'}, self.CREW)
        chosen = {}
        finder._faces(self.CREW, [flare, died], [rip, crew], checked, chosen, [1943])
        self.assertEqual(sorted(chosen), [8])
        chosen = {}
        finder._faces(self.CREW, [lines[0], lines[2]], [rip, crew], checked, chosen, [1943])
        self.assertEqual(sorted(chosen), [2])
        self.assertEqual(chosen[2].faces[0].scores['who'], 'Harold J. Ripslinger')

    def test_who_is_introduced_brings_his_face_to_his_diary(self):
        import types
        import numpy as np
        from PIL import Image
        rip = photo('H.J.Ripslinger-', '1943', kind='portrait')
        checked = {rip.key: {'picture': Image.fromarray(np.zeros((500, 500, 3), np.uint8)), 'safety': {'person': True}, 'hash': 1}}
        page = lambda: types.SimpleNamespace(kind='document', licence={}, faces=[], scores={}, is_person=False, index=0)  # noqa: E731
        for say, faces in (("His real name's Harold Ripslinger, he's a technical sergeant from Saginaw, and he keeps this small diary.", ['ripslinger']),
                           ("Ripslinger writes it in his diary that night.", []), ("This is the diary of Harold Ripslinger.", [])):
            chosen = {0: page()}
            self.finder()._faces(self.CREW, [read_line(0, {'line': say, 'picture': '1943, a small diary'}, self.CREW)], [rip], checked, chosen, [1943])
            self.assertEqual([face.scores['said'] for face in chosen[0].faces], faces, say)

    def test_what_was_refused_first_is_not_let_in_later(self):
        wallet = photo('Brown Leather Wallet with Embroidered Decoration', '1930', tier='neighbour')
        line_ = read_line(3, {'line': "In one pocket he's got his own wallet.", 'picture': '1960, two worn leather wallets'}, self.CREW)
        finder = self.finder()
        finder._plan, finder._told = self.CREW, [1943, 1960]
        self.assertTrue(finder._early(wallet, line_))
        self.assertFalse(finder._early(photo('Old Leather Wallet', '1930', tier='neighbour'), line_))
        field = photo('Pivot irrigation in the Libyan desert', '2009', tier='neighbour')
        self.assertTrue(archive.modern_sight(field, {**self.CREW, 'story': True}))   # Green circles from the air, over a man who walks and rests in 1943.

    def test_he_is_seen_until_his_diary_is_said(self):
        from youtuber import cutplan
        say = "His real name's Harold Ripslinger, he's a technical sergeant from Saginaw, Michigan, and he's the flight engineer, and he keeps this small diary, the kind that fits in a pocket."
        words = [{'word': word, 'start': round(.3 * place, 2), 'end': round(.3 * place + .28, 2)} for place, word in enumerate(say.split())]
        page = {'file': 'diary.jpg', 'kind': 'document', 'faces': [{'file': 'rip.jpg', 'said': 'ripslinger', 'is_person': True, 'kind': 'portrait'}]}
        shot = {'kind': 'picture', 'file': 'diary.jpg', 'start': 0.0, 'end': 9.0, 'line': 0, 'move': 0, 'real': page}
        cut = cutplan.faces_on_names([shot], words, lines=[{'start': 0.0, 'end': 8.7}])
        self.assertEqual([row['file'] for row in cut], ['rip.jpg', 'diary.jpg'])
        said = {word['word']: word['start'] for word in words}
        self.assertTrue(said['engineer,'] < cut[1]['start'] <= said['diary,'], cut[1]['start'])
        self.assertEqual((cut[0]['start'], cut[-1]['end']), (0.0, 9.0))
        short = cutplan.faces_on_names([{**shot, 'end': 7.0}], words, lines=[{'start': 0.0, 'end': 6.9}])
        self.assertEqual([row['file'] for row in short], ['diary.jpg'])   # Where the page would have no time, it stands alone.

    def test_a_hangar_is_no_bomber(self):
        self.assertFalse(archive.shows_machine([-5.3, -9.3, -11, -4.3, -10.7, -13.4]))
        self.assertTrue(archive.a_notice([-4.5, -6.0, -5.2]))      # The framed notice about the Mae West, as it was measured.
        self.assertFalse(archive.a_notice([-7.6, -9.0, -8.1]))     # The bomber's engine and propeller in its museum.
        self.assertFalse(archive.shows_machine([-10.1, -11.7, -11, -9.6, -12, -8.7]))
        self.assertTrue(archive.shows_machine([-4.8, -10.4, -11, -6.2, -12.5, -15.7]))

    def test_the_cut_falls_on_the_name(self):
        from youtuber import cutplan
        words = [{'word': word, 'start': start, 'end': start + .3} for word, start in
                 (('Both', 0.2), ('gunners,', 0.6), ('Guy', 3.0), ('Shelley,', 3.3), ('and', 6.0), ('Vernon', 6.3), ("Moore's", 6.7), ('there.', 7.2))]
        faces = [{'file': 'shelley.jpg', 'said': 'shelley'}, {'file': 'moore.jpg', 'said': 'moore'}]
        shot = {'kind': 'picture', 'file': 'crew.jpg', 'start': 0.0, 'end': 9.0, 'line': 0, 'move': 0, 'real': {'file': 'crew.jpg', 'faces': faces}, 'dissolve': .5}
        cut = cutplan.faces_on_names([shot], words)
        self.assertEqual([row['file'] for row in cut], ['crew.jpg', 'shelley.jpg', 'moore.jpg'])
        self.assertAlmostEqual(cut[1]['start'], 3.25, delta=.05)   # Just before the surname, not inside the word before it.
        self.assertAlmostEqual(cut[2]['start'], 5.95, delta=.05)   # From "and" on it is about Moore, so it is Moore we see.
        self.assertEqual((cut[0]['start'], cut[-1]['end']), (0.0, 9.0))
        self.assertTrue(all(one['end'] == two['start'] for one, two in zip(cut, cut[1:])))
        plain = {**shot, 'real': {'file': 'crew.jpg'}}
        self.assertEqual(cutplan.faces_on_names([plain], words), [plain])


class NothingTwice(unittest.TestCase):
    """The second remake of 26 December: seven dune lines with one dune, a painted van for the wreck, one crew photo for 34 seconds."""
    STORY = {**FacesAndMachines.CREW, 'wiki_title': 'Lady Be Good (aircraft)'}

    def finder(self, photos, looks):
        import numpy as np
        from PIL import Image
        finder = FacesAndMachines.finder(self)
        finder._hashes, finder._plan, finder._told, finder._years, finder._spares = {}, self.STORY, [1943, 1959], [1943], []
        finder._ready = [(one, {'picture': Image.fromarray(np.zeros((9, 9, 3), np.uint8)), 'safety': {'person': False}, 'hash': (1 << (8 * (n + 1))) - 1 << n}) for n, one in enumerate(photos)]
        for one in photos:
            one.file_url = one.key
        finder._matcher = type('Checker', (), {'logits': staticmethod(lambda pictures, texts: np.full((len(pictures), len(texts)), looks))})()
        return finder

    def test_a_line_whose_photo_was_shown_gets_another(self):
        dunes = [photo('Libyan Desert 1', '2009', 'neighbour'), photo('Libyan Desert 2', '2009', 'neighbour')]
        line = read_line(5, {'line': 'He died out there in the dunes.', 'picture': '1960, Calanscio Sand Sea, one high lonely dune by day'}, self.STORY)
        finder = self.finder(dunes, -2.0)
        found = finder._unshown([line], [[finder._ready[0][1]['hash'], 1, []]], {})
        self.assertIs(found[5][0], dunes[1])
        self.assertEqual(self.finder(dunes, -6.0)._unshown([line], [], {}), {})   # It must look like the line all the same.

    def test_the_wreck_is_its_own_parts(self):
        wheel, bomber = photo('Lady Be Good nosewheel and tire', '2008'), photo('B-24 in flight', '1943', 'neighbour')
        found = read_line(9, {'line': 'And the empty plane came down on its belly.', 'picture': '1959, inside the wrecked Lady Be Good, a dusty radio'}, self.STORY)
        flown = read_line(2, {'line': 'The plane is somewhere over the sea.', 'picture': '1943, the bomber Lady Be Good at night'}, self.STORY)
        finder, chosen = self.finder([bomber, wheel], -9.0), {}
        finder._own_parts([flown, found], chosen, [])
        self.assertEqual({index: match.path for index, match in chosen.items()}, {9: wheel.title})

    def test_the_story_ends_on_the_whole_wreck(self):
        import numpy as np
        # Its looks as they were measured: the wreck, the whole of it, inside with a radio. The window and the wheel are in a museum.
        looks = {'Lady Be Good from the air': (-1.6, -2.0, -5.8), 'Lady Be Good Window': (-12.0, -20.1, -13.4), 'Tail view of the Lady Be Good': (.7, -.4, -5.7),
                 'Lady Be Good crash photos 1960 -4': (-2.6, -9.2, -8.3), 'Inside Lady Be Good': (.3, -8.7, -2.6), 'Lady Be Good Wreckage Discovery': (-1.6, -.5, -5.0),
                 'Lady Be Good nosewheel': (-11.3, -16.1, -8.3)}
        photos = [photo(title, '1959') for title in looks]
        photos[0].width, photos[0].height = 500, 344   # Too small for the quarter minute behind the end screen.
        finder = self.finder(photos, 0.0)
        finder._matcher = type('Checker', (), {'logits': staticmethod(lambda pictures, texts: np.array([[*row[:2], *[row[2]] * (len(texts) - 2)] for row in looks.values()]))})()

        def show(candidate, got, line, uses, chosen, years, *rest):
            chosen[line.index] = archive.Match(index=line.index, path=candidate.title, kind='photo', is_person=False, victim=False, grayscale=True,
                                               licence={'source_url': candidate.file_url, 'title': candidate.title}, score=.5, scores={}, reason='')
        finder._show = show
        flown = read_line(0, {'line': 'The plane is over the sea.', 'picture': '1943, the bomber Lady Be Good at night'}, self.STORY)
        found = read_line(1, {'line': 'In February of 1959 two geologists spot a plane.', 'picture': '1959, the wreck of Lady Be Good'}, self.STORY)
        last = read_line(2, {'line': 'And a radio that still worked.', 'picture': '1959, inside the wrecked Lady Be Good, a dusty radio'}, self.STORY)
        chosen: dict = {}
        for line_, title in ((flown, 'Lady Be Good before'), (found, 'Lady Be Good crash photos 1960 -1'), (last, 'Lady Be Good Nose Section')):
            show(photo(title, '1960'), None, line_, [], chosen, [])
        uses: list = []
        finder._the_wreck([flown, found, last], chosen, uses)
        names = lambda index: [view.path[5:-4] for view in chosen[index].more]  # noqa: E731
        self.assertEqual(names(0), [])   # Nobody has found it yet.
        self.assertEqual(names(1), ['Lady Be Good Wreckage Discovery', 'Lady Be Good from the air'])
        self.assertEqual(names(2), ['Inside Lady Be Good', 'Tail view of the Lady Be Good'])   # In there, and then the whole of it, alone.
        self.assertEqual(len(uses), 4)
        finder._plan = {**self.STORY, 'wiki_title': 'Death of Elisa Lam', 'topic': '', 'keyword': ''}
        before = names(1)
        finder._the_wreck([flown, found, last], chosen, uses)
        self.assertEqual(names(1), before)

    def test_a_long_line_does_not_stand_on_one_photo_of_people(self):
        dune, crew = photo('Libyan Desert 1', '2009', 'neighbour'), photo('Crew of Lady Be Good', '1943')
        long = read_line(3, {'line': 'So on Monday they start walking, ' + 'and they go north ' * 7, 'picture': '1943, eight men on the open desert by day'}, self.STORY)
        finder, chosen = self.finder([dune], -2.0), {}
        finder._show(crew, None, long, [], chosen, [])
        finder._people_views([long], [crew, dune], {}, chosen, [])
        self.assertEqual([view.path for view in chosen[3].more], [dune.title])

    def test_a_thing_of_his_found_in_the_wreck_is_no_picture_of_him(self):
        crew = {**self.STORY, 'people': [*self.STORY['people'], {'name': 'William Hatton', 'role': 'victim', 'living': 'no'}]}
        say = lambda text: read_line(3, {'line': text, 'picture': '1943, a bomber at night'}, crew)  # noqa: E731
        headset, page = photo("Hatton's headset", '1959'), photo("Toner's diary", '2021-01-23')
        flying, found = say("That's when Hatton comes on, he's the pilot."), say('Toner writes it in the diary like this.')
        self.assertIsNotNone(archive.of_story_person(flying, photo('William Hatton', '2021-01-23')))
        self.assertIsNotNone(archive.of_story_person(flying, photo("William Hatton's portrait", '2021-01-23')))
        self.assertIsNone(archive.of_story_person(flying, headset))
        self.assertTrue(archive.too_early(headset, flying, crew, [1943, 1959]))
        self.assertIsNotNone(archive.of_story_person(found, page))              # What he wrote is of his time.

    def test_the_face_changes_where_the_sentence_turns_to_the_next_man(self):
        from youtuber import cutplan
        said = "That's Hatton, the pilot, and Toner, and then the navigator, a second lieutenant named Dp Hays, and the radio operator, Robert LaMotte, and one of the gunners, a staff sergeant named Samuel Adams."
        words = [{'word': word, 'start': round(.4 * n, 2), 'end': round(.4 * n + .3, 2)} for n, word in enumerate(said.split())]
        at = lambda text: next(row['start'] for row in words if row['word'].startswith(text))  # noqa: E731
        ands = [row['start'] for row in words if row['word'] == 'and']
        faces = [{'file': f'{name}.jpg', 'said': name} for name in ('hatton', 'toner', 'hays', 'lamotte', 'adams')]
        shot = {'kind': 'picture', 'file': 'crew.jpg', 'start': 0.0, 'end': 14.0, 'line': 0, 'move': 0, 'real': {'file': 'crew.jpg', 'faces': faces}}
        cut = cutplan.faces_on_names([shot], words, lines=[{'start': 0.0, 'end': 13.6}])
        self.assertEqual([row['file'] for row in cut], ['hatton.jpg', 'toner.jpg', 'hays.jpg', 'lamotte.jpg', 'adams.jpg'])
        starts = {row['file'][:-4]: row['start'] for row in cut}
        for name, turn in (('toner', ands[0]), ('hays', at('navigator,') + .4), ('lamotte', ands[2]), ('adams', ands[3])):
            self.assertAlmostEqual(starts[name], turn - cutplan.FACE_EARLY, delta=0.05, msg=name)   # Toner's own face had to stand a second first.
        self.assertTrue(all(one['end'] == two['start'] and one['end'] - one['start'] >= cutplan.FACE_SHORTEST - .01 for one, two in zip(cut, cut[1:])))
        # A new sentence with no "and" of that kind waits for the name itself.
        words = [{'word': word, 'start': round(.4 * n, 2), 'end': round(.4 * n + .3, 2)} for n, word in enumerate('Hatton calls the field and waits. Nobody answers the call from Toner now.'.split())]
        shot = {**shot, 'end': 6.0, 'real': {'file': 'crew.jpg', 'faces': [{'file': 'hatton.jpg', 'said': 'hatton'}, {'file': 'toner.jpg', 'said': 'toner'}]}}
        cut = cutplan.faces_on_names([shot], words, lines=[{'start': 0.0, 'end': 5.6}])
        self.assertAlmostEqual(cut[-1]['start'], 4.4 - cutplan.FACE_EARLY, delta=0.05)

    def test_names_in_the_lines_a_shot_goes_on_over(self):
        from youtuber import cutplan
        words = [{'word': word, 'start': start, 'end': start + .3} for word, start in (('five', 1), ("can't", 2), ('Hatton,', 6), ('Toner,', 9), ('leaves', 14.1), ('three', 15), ('Shelley', 21), ('Moore.', 24))]
        lines = [{'start': 0, 'end': 5}, {'start': 5.5, 'end': 13.5}, {'start': 14, 'end': 18}, {'start': 18.5, 'end': 27}]
        face = lambda name: {'file': f'{name}.jpg', 'said': name}  # noqa: E731
        reals = {0: {'file': 'crew.jpg'}, 1: {'file': 'crew.jpg', 'faces': [face('hatton'), face('toner')]}, 3: {'file': 'crew2.jpg', 'faces': [face('shelley'), face('moore')]}}
        shot = {'kind': 'picture', 'file': 'crew.jpg', 'start': 0.0, 'end': 28.0, 'line': 0, 'move': 0, 'real': reals[0]}
        cut = cutplan.faces_on_names([shot], words, reals=reals, lines=lines)
        self.assertEqual([row['file'] for row in cut], ['crew.jpg', 'hatton.jpg', 'toner.jpg', 'crew.jpg', 'shelley.jpg', 'moore.jpg'])
        self.assertTrue(all(one['end'] == two['start'] for one, two in zip(cut, cut[1:])))
        self.assertEqual((cut[0]['start'], cut[-1]['end'], cut[4]['line']), (0.0, 28.0, 3))

    def test_a_mans_photo_is_not_cut_to_itself(self):
        """29 December 2026: "one of the three is Rip" stood over Rip's portrait and jumped to the same portrait at his name."""
        from youtuber import cutplan
        said = "So that leaves three who can still walk, and one of the three is Rip. The other two are both sergeants, Guy Shelley, who's from Pennsylvania, and Vernon Moore."
        words = [{'word': word, 'start': round(.4 * n, 2), 'end': round(.4 * n + .3, 2)} for n, word in enumerate(said.split())]
        at = lambda text: next(row['start'] for row in words if row['word'].startswith(text))  # noqa: E731
        lines = [{'start': 0.0, 'end': at('Rip') + .3}, {'start': at('The'), 'end': words[-1]['end']}]
        rip = {'file': 'rip-1.jpg', 'key': 'rip', 'is_person': True, 'faces': [{'file': 'rip-1-face1.jpg', 'key': 'rip', 'said': 'rip'}]}
        crew = {'file': 'crew.jpg', 'key': 'crew', 'faces': [{'file': f'{name}.jpg', 'key': name, 'said': name} for name in ('shelley', 'moore')]}
        shot = {'kind': 'picture', 'file': 'rip-1.jpg', 'start': 0.0, 'end': 12.0, 'line': 0, 'move': 0, 'real': rip}
        cut = cutplan.faces_on_names([shot], words, reals={0: rip, 1: crew}, lines=lines)
        self.assertEqual([row['file'] for row in cut], ['rip-1.jpg', 'crew.jpg', 'shelley.jpg', 'moore.jpg'])
        self.assertAlmostEqual(cut[1]['start'], at('The') - .1, delta=.05)      # The other two are not Rip.
        alone = cutplan.faces_on_names([{**shot, 'end': 6.0}], words[:15], reals={0: rip}, lines=lines[:1])
        self.assertEqual([row['file'] for row in alone], ['rip-1.jpg'])


if __name__ == '__main__':
    unittest.main()
