"""Stories about people (Bonnie and Clyde, 29 December 2026): who a sentence is about, whose photo a picture is, and that no face ever stands
under another name."""
import io
import tempfile
import unittest
from pathlib import Path

import archive
import cast
import numpy as np
from PIL import Image

PEOPLE = [{'name': name, 'role': role, 'living': 'no'} for name, role in (
    ('Bonnie Parker', 'subject'), ('Clyde Barrow', 'convicted'), ('Buck Barrow', 'convicted'), ('Blanche Barrow', 'convicted'), ('Frank Hamer', 'investigator'),
    ('Eugene Moore', 'victim'))]
PLAN = {'wiki_title': 'Bonnie and Clyde', 'topic': 'Bonnie Parker and Clyde Barrow, 1930 to 1934', 'era': '1930 to 1934', 'region': 'Texas, United States', 'genre': 'fear', 'people': PEOPLE}


def photo(title, year=1933, tier='own', categories=(), description='', **extra):
    return archive.Candidate(source='commons', key=title, year=year, title=f'File:{title}.jpg', page_url=f'https://commons.wikimedia.org/wiki/File:{title}.jpg', file_url=title,
                             fetch_url=title, width=1600, height=1200, licence='Public domain', date=str(year or ''), description=description, categories=list(categories),
                             extra={'tier': tier, **extra})


def line(say, picture='', index=0, about=None, plan=PLAN):
    row = archive.read_line(index, {'line': say, 'picture': picture}, plan)
    row.about = about if about is not None else archive.story_cast(plan).about([say], [picture])[0][0]
    return row


class Sentences(unittest.TestCase):
    def about(self, *says, pictures=None):
        return [names for names, _ in cast.Cast(PEOPLE).about(list(says), pictures, PLAN['topic'])]

    def test_he_she_and_they(self):
        self.assertEqual(self.about('A waitress called Bonnie Parker is at a friend\'s house.', 'She writes poems.', "There's a boy called Clyde Barrow.", 'They send him to Eastham.',
                                    'He comes home on crutches.', 'From then on they live in the car.'),
                         [['Bonnie Parker'], ['Bonnie Parker'], ['Clyde Barrow'], ['Clyde Barrow'], ['Clyde Barrow'], ['Bonnie Parker', 'Clyde Barrow']])

    def test_who_is_not_certain_is_nobody(self):
        self.assertEqual(self.about('Bonnie laughs, and she waves.', "Buck's wife Blanche is there, and she cooks.", 'It rains.', 'It rains.', 'It rains.', 'She was joking.')[-1], [])
        self.assertEqual(self.about('Clyde and Bonnie drive on.', 'Six men are lying in the bushes.', "They've been there since the night before.")[-1], [])
        self.assertEqual(self.about('It rains.', 'They wait.'), [[], []])

    def test_the_killer_and_his_victim_are_not_they(self):
        self.assertEqual(self.about('Clyde sits in the car with a drink.', 'The deputy, Eugene Moore, never walks back.', 'In April they rent an apartment.')[-1], ['Bonnie Parker', 'Clyde Barrow'])

    def test_what_is_to_be_seen_names_her(self):
        self.assertEqual(self.about('Buck and Blanche play cards.', 'And there she is, with a cigar.', pictures=['', '1933, Bonnie Parker with a cigar'])[-1], ['Bonnie Parker'])

    def test_an_ordinary_word_is_no_first_name(self):
        who = cast.Cast(['Will Purvis', 'Grace Budd', 'May Ellison'])
        self.assertEqual(who.named('Will it rain? It will.'), [])
        self.assertEqual(who.named('In May it rained.'), [])
        self.assertEqual([name for _, name, _ in who.named('He takes Grace by the hand.')], ['Grace Budd'])


class SameSurname(unittest.TestCase):
    def test_a_shared_surname_is_nobodys(self):
        who = cast.Cast(PEOPLE)
        self.assertEqual((who.key('Clyde Barrow'), who.key('Bonnie Parker')), ('clyde barrow', 'parker'))
        self.assertEqual([name for _, name, _ in who.named('Barrow is driving.')], [])
        self.assertEqual([name for _, name, _ in who.named("Clyde's brother Buck is there with his wife Blanche.")], ['Clyde Barrow', 'Buck Barrow', 'Blanche Barrow'])

    def test_one_man_listed_twice_and_two_with_one_surname(self):
        self.assertEqual(len(cast.Cast(['Hatton', 'William Hatton']).people), 1)
        self.assertEqual(len(cast.Cast(['H. Ripslinger', 'Harold Ripslinger']).people), 1)
        self.assertEqual(len(cast.Cast(['W. D. Jones', 'Mary Jones']).people), 2)

    def test_the_middle_of_a_longer_name_is_somebody_else(self):
        borden = {'wiki_title': 'Lizzie Borden', 'topic': 'Lizzie Borden, 1892', 'era': '1892', 'region': 'Massachusetts, United States', 'genre': 'fear',
                  'people': [{'name': name, 'role': 'subject', 'living': 'no'} for name in ('Lizzie Borden', 'Andrew Borden', 'Emma Borden')]}
        face = lambda title, **more: archive.face_of(photo(title, year=None, **more), borden)  # noqa: E731
        self.assertEqual(face('Elizabeth Andrew Borden'), 'lizzie borden')
        self.assertEqual(face('Lizzie Andrew Borden'), 'lizzie borden')
        self.assertEqual(face('Andrew Borden'), 'andrew borden')
        self.assertEqual(face('Andrew J. Borden 1880'), 'andrew borden')
        self.assertEqual(face('Lizzie Borden by B.W. Clinedinst', description='The Borden murder trial, a scene in the court-room before the acquittal'), '')
        hers = photo('Elizabeth Andrew Borden', year=None, categories=['Lizzie Borden'])
        score = lambda say: archive.meta_score(line(say, plan=borden), hers, borden, {}, archive.topic_words(borden))  # noqa: E731
        self.assertNotIn('Andrew Borden', score('Andrew Borden comes home and lies down on the sofa.')['hits'])
        self.assertIn('Lizzie Borden', score('Lizzie Borden sits there with a fan.')['hits'])

    def test_a_first_name_beside_another_persons(self):
        who = cast.Cast(PEOPLE)
        self.assertEqual(who.shown('Bonnieclyde f'), ['Bonnie Parker', 'Clyde Barrow'])
        self.assertEqual(who.shown('Bonnie Clyde Barrow 1933'), ['Bonnie Parker', 'Clyde Barrow'])
        self.assertEqual(who.shown('Outlaw Clyde Barrow'), ['Clyde Barrow'])
        self.assertEqual(cast.Cast(['Bill Hatton', 'Robert Hatton']).full_name_in('Lt William Hatton'), [])
        self.assertEqual(cast.Cast(['Billy Hatton', 'Robert Hatton']).full_name_in('Lt William Hatton'), ['Billy Hatton'])

    def test_whose_face(self):
        face = lambda title, *categories: archive.face_of(photo(title, categories=categories), PLAN)  # noqa: E731
        self.assertEqual(face('BlancheBarrowMug1933'), 'blanche barrow')
        self.assertEqual(face('Clyde Barrow'), 'clyde barrow')
        self.assertEqual(face('Clyde foto senyalització', 'Clyde Barrow'), 'clyde barrow')
        self.assertEqual(face('BonnieParkerCigar1933', 'Bonnie Elizabeth Parker'), 'parker')
        self.assertEqual(face('Barrow in 1933'), '')                                 # Which one?
        self.assertEqual(face('Bonnie Parker and Clyde Barrow'), '')                 # Two people are not the face of the first.
        self.assertEqual(face('Bonnie Parker and Clyde Barrow posse (1934)', 'Frank Hamer'), '')
        self.assertEqual(face('WDJonesAndBarrow1933', 'Clyde Barrow', 'W. D. Jones'), '')
        self.assertEqual(archive.pair_of(photo('Bonnie Parker and Clyde Barrow'), PLAN), 'Bonnie Parker and Clyde Barrow')
        self.assertEqual(archive.pair_of(photo('Bonnie Parker and Clyde Barrow posse (1934)'), PLAN), '')

    def test_the_name_on_the_screen_is_the_right_one(self):
        """Clyde's face had the name of whichever Barrow stood last in the plan."""
        clyde, blanche = photo('Clyde Barrow'), photo('BlancheBarrowMug1933')
        checked = {one.key: {'picture': Image.fromarray(np.zeros((900, 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': n} for n, one in enumerate((clyde, blanche))}
        finder = finder_for()
        chosen, lines = {}, [line('Clyde slows down.', index=0), line('And Blanche has glass in her eyes.', index=6)]
        finder._faces(PLAN, lines, [clyde, blanche], checked, chosen, [1933])
        self.assertEqual({index: match.scores['who'] for index, match in chosen.items()}, {0: 'Clyde Barrow', 6: 'Blanche Barrow'})
        self.assertEqual([row.scores['said'] for match in chosen.values() for row in match.faces], ['clyde', 'blanche'])


def finder_for():
    finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
    finder.report = {'errors': [], 'rejected': [], 'blocked': [], 'blocked_keys': []}
    finder._refused, finder._hashes = {}, {}
    finder._frame = lambda candidate, got, person=False: (f'{candidate.key}.jpg', {})
    return finder


class ThePeople(unittest.TestCase):
    def test_a_line_about_them_gets_their_photo(self):
        clyde, both, jones, poster, late = (photo('Clyde Barrow'), photo('Bonnie i Clyde en el camp', categories=['Clyde Barrow', 'Bonnie Elizabeth Parker']),
                                            photo('WDJonesAndGuns1933', categories=['W. D. Jones']), photo('Bonnie Parker poster'), photo('Clyde Barrow at the show', 1968))
        pool = [clyde, both, jones, poster, late]
        checked = {one.key: {'picture': Image.fromarray(np.zeros((900, 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': 1 << (12 * n) | (0xfff << 12 * n)}
                   for n, one in enumerate(pool)}
        lines = [line('He comes home on crutches.', index=0, about=['Clyde Barrow']), line('He is not the same.', index=1, about=['Clyde Barrow']),
                 line('It rains.', index=2, about=[]), line('They live in the car.', index=3, about=['Bonnie Parker', 'Clyde Barrow']),
                 line('They rob a store.', index=6, about=['Bonnie Parker', 'Clyde Barrow'])]
        chosen, finder, uses = {}, finder_for(), []
        finder._the_people(PLAN, lines, pool, checked, chosen, uses, [1930, 1934])
        self.assertEqual({index: match.path for index, match in chosen.items()}, {0: 'Clyde Barrow.jpg', 3: 'Bonnie i Clyde en el camp.jpg'})   # Not two in a row, none twice.
        self.assertTrue(all(match.is_person and match.victim for match in chosen.values()))
        self.assertEqual(finder.report['the_people'], [0, 3])

    def test_a_strangers_photo_is_not_theirs(self):
        jones = photo('WDJonesAndGuns1933', categories=['W. D. Jones', 'Bonnie and Clyde Joplin photos'], description='W. D. Jones of the Barrow gang, photo by Bonnie Parker')
        self.assertFalse(archive.names_people(jones, line('Nobody calls out to them.', '1934, the Ford of Bonnie and Clyde'), PLAN))
        both = photo('Bonnieclyde f', categories=['Clyde Barrow', 'Bonnie Elizabeth Parker'])
        self.assertTrue(archive.names_people(both, line('Nobody calls out to them.', '1934, the Ford of Bonnie and Clyde'), PLAN))
        self.assertFalse(archive.names_people(photo('Clyde Barrow'), line('Hamer doesn\'t chase them.'), PLAN))


class Titles(unittest.TestCase):
    def test_a_file_name_without_spaces(self):
        for title, apart in (('RedCrownBarrowHideout1933', 'Red Crown Barrow Hideout 1933'), ('WDJonesAndBarrow1933', 'WD Jones And Barrow 1933'), ('McDonald', 'McDonald'),
                             ('YouTube', 'YouTube'), ('DeForest', 'DeForest'), ('IMG20190304', 'IMG20190304'), ('LaSalle Street in 1915', 'LaSalle Street in 1915'),
                             ('McKinley1901', 'McKinley1901')):
            self.assertEqual(cast.unglued(title), apart)
        self.assertEqual(archive.title_year('File:RedCrownBarrowHideout1933.jpg'), 1933)
        self.assertIn('red crown', photo('RedCrownBarrowHideout1933').text())

    def test_the_very_place_of_the_line_need_not_look_like_the_painting(self):
        cabins = line('In July they take two brick cabins at the Red Crown, outside Platte City, Missouri.', 'July 1933, the Red Crown tavern and its cabins')
        self.assertTrue(archive.its_own_name(cabins, photo('RedCrownBarrowHideout1933'), PLAN))
        self.assertFalse(archive.its_own_name(cabins, photo('RedCrownBarrowHideout1933', tier='neighbour'), PLAN))
        self.assertFalse(archive.its_own_name(line('He is back in Texas.'), photo('A road in Texas'), PLAN))


class TheEnd(unittest.TestCase):
    def test_the_car_they_died_in_waits(self):
        says = ['The police take him away for stolen cars.', 'It rains.', 'Two officers are dying in the driveway.', 'He goes home.', 'It rains.', 'It rains.', 'It rains.', 'It rains.',
                'Six men are lying in the bushes.', 'They hear a car.', "It's over in sixteen seconds.", 'Her mother said no.']
        pictures = [''] * 10 + ['1934, a Ford riddled with bullet holes', 'a gravestone']
        lines = [line(say, picture, index) for index, (say, picture) in enumerate(zip(says, pictures))]
        plan = {**PLAN, 'ends_at': archive.ending_line(lines)}
        self.assertEqual(plan['ends_at'], 10)
        early = lambda one, index: archive.too_early(one, lines[index], plan, [1930, 1934])  # noqa: E731
        for car in (photo('The Bonnie and Clyde car', 2013), photo('Clydemobile (6432629437)', 2011), photo('BarrowDeathCarArsenal1934', 1934)):
            self.assertTrue(early(car, 0), car.title)
            self.assertTrue(early(car, 9), car.title)
            self.assertFalse(early(car, 10), car.title)
        site = photo('BarrowAmbushSite1934', 1934)
        self.assertEqual([early(site, index) for index in (0, 8, 10)], [True, False, False])   # The road and the bushes may be seen while they wait there.
        self.assertFalse(early(photo('Clyde Barrow'), 0))

    def test_no_end_without_an_ending(self):
        self.assertIsNone(archive.ending_line([line('It rains.', index=index) for index in range(9)]))

    def test_a_film_poster_is_not_her(self):
        poster = photo('BonnieParkerStory-poster', 1958, categories=['1958 film posters of the United States', 'Film posters by Reynold Brown'])
        self.assertTrue(archive.staged(poster, PLAN))
        self.assertFalse(archive.staged(photo('Bonnie & Clyde wanted poster, 1934', 1934, categories=['Wanted posters']), PLAN))


class Shapes:
    """SigLIP stand-in: how much a picture looks like a line is told by its shape (width / height), {shape: logit}."""

    def __init__(self, looks):
        self.looks = looks

    def logits(self, pictures, texts):
        table = np.full((len(pictures), len(texts)), -14.0)
        for row, data in enumerate(pictures):
            picture = data if hasattr(data, 'size') and not isinstance(data, (bytes, np.ndarray)) else Image.open(io.BytesIO(data))
            shape = round(picture.size[0] / picture.size[1], 1)
            for column, text in enumerate(texts):
                table[row, column] = -15.0 if text in archive.UNSAFE_LABELS else -4.0 if text in archive.SAFE_LABELS else self.looks.get(shape, -14.0)
        return table


def scene(seed, shape):
    """A picture that is like no other one, 900 high."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (9, max(4, round(9 * shape)), 3), np.uint8))
    out = io.BytesIO()
    small.resize((round(900 * shape), 900), Image.Resampling.BICUBIC).save(out, 'JPEG', quality=92)
    return out.getvalue()


def choose(rows, photos, looks, plan=PLAN):
    """The whole choosing step on [(say, picture)] and [(candidate, shape)]: {line: title}."""
    lines = [line(say, picture, index, plan=plan) for index, (say, picture) in enumerate(rows)]
    for row, (about, _) in zip(lines, archive.story_cast(plan).about([row.say for row in lines], [row.picture for row in lines], plan['topic'])):
        row.about = about
    plan = {**plan, 'ends_at': archive.ending_line(lines)}
    data = {}
    for number, (one, shape) in enumerate(photos):
        one.key = one.file_url = one.fetch_url = f'https://upload.wikimedia.org/x/{number}.jpg'
        one.width, one.height, one.author, one.resolved = *(one.extra.pop('size', None) or (round(900 * shape), 900)), 'Unknown author', True
        data[one.key] = scene(number, shape)
    with tempfile.TemporaryDirectory() as folder:
        http = archive.Polite(fetch=lambda url, headers, timeout, limit: (200, {'Content-Type': 'image/jpeg'}, data[url]), sleep=lambda seconds: None)
        finder = archive.ArchiveFinder(cache_dir=Path(folder), http=http, sources=[], matcher=Shapes(looks))
        finder._refresh = lambda found: []
        found = finder.assign(plan, lines, [one for one, _ in photos])
        titles = {one.file_url: archive.clean_title(one.title) for one, _ in photos}
        return {row.index: titles[match.licence['source_url']] for row, match in zip(lines, found) if match}


class TheRightPhoto(unittest.TestCase):
    def test_the_newspaper_develops_it_and_there_she_is(self):
        """Her cigar photo was refused as "not a newspaper" and stood under the sentence about her leg."""
        told = line('The newspaper develops it, and there she is, with a cigar in her mouth.', '1933, Bonnie Parker leaning on a car with a cigar and a pistol')
        cigar, plain = photo('BonnieParkerCigar1933', categories=['Bonnie Elizabeth Parker']), photo('Bonnie Parker BC10', categories=['Bonnie Elizabeth Parker'])
        score = lambda one, row=told: archive.meta_score(row, one, PLAN, {}, archive.topic_words(PLAN))  # noqa: E731
        self.assertEqual(score(cigar)['reject'], '')
        self.assertGreater(score(cigar)['score'], score(plain)['score'])
        self.assertTrue(archive.tells_more(told, cigar))
        self.assertFalse(archive.tells_more(told, plain))
        page = line('By the end of the week everybody knows her face.', 'April 1933, a newspaper front page with a photo of Bonnie Parker')
        self.assertEqual(score(cigar, page)['reject'], 'not a newspaper')   # There the page is what is to be seen.

    def test_the_car_itself(self):
        end = line("It's over in about sixteen seconds.", '1934, the Ford V8 of Bonnie and Clyde riddled with bullet holes', 40)
        early = line('They live in the car.', '1932, a Ford on a dirt road', 5)
        plan = {**PLAN, 'ends_at': 40}
        itself = lambda one, row=end: archive.the_car_itself(row, one, plan)  # noqa: E731
        for title in ('Clydemobile (6432629437)', 'The Bonnie and Clyde car', 'BarrowDeathCarArsenal1934'):
            self.assertTrue(itself(photo(title)), title)
            self.assertFalse(itself(photo(title), early), title)
        self.assertFalse(itself(photo('CCB V8', categories=['Clyde Barrow'])))                                 # He himself, alive, before another car.
        self.assertFalse(itself(photo('BarrowAmbushSite1934', categories=['Ford automobiles'])))               # The road.
        self.assertFalse(itself(photo('Clydemobile', tier='neighbour')))
        self.assertFalse(archive.the_car_itself(end, photo('Clydemobile'), PLAN))                              # A story without an ending.

    def test_the_holes_and_not_the_glass_box(self):
        """Of all photos of the car itself the one with its bullet holes, a small one, and not the first four by size."""
        rows = [('It rains.', '')] * 9 + [('Nobody calls out to them.', 'May 1934, the Ford V8 of Bonnie and Clyde riddled with bullet holes')]
        box, holes = photo('The Bonnie and Clyde car', 2013, categories=['Bonnie and Clyde'], size=(1920, 1080)), photo('Clydemobile (6432629437)', 2011, categories=['Bonnie and Clyde'], size=(500, 400))
        others = [photo(f'Car of Bonnie and Clyde {word}', 2012, categories=['Bonnie and Clyde'], size=(1600, 1200)) for word in ('front', 'side', 'back', 'wheel')]
        shapes = list(zip((box, *others, holes), (1.8, 1.1, 1.2, 1.4, 1.5, 1.3)))
        self.assertEqual(choose(rows, shapes, {1.8: -3.0, 1.3: 1.5}).get(9), 'Clydemobile (6432629437)')   # ...though it is the sixth on the list.

    def test_a_grave_is_his_own(self):
        his, stranger, stone = photo('Clyde barrow grave', 2009), photo('William Barrow tombstone, London', 2009), photo('Bonnie and clyde', 2008, categories=['Taken with Canon EOS 20D'])
        end = line("He's across town, next to Buck.", 'the gravestone of Clyde Barrow in Dallas')
        self.assertTrue(archive.its_own_name(end, his, PLAN))
        self.assertFalse(archive.its_own_name(end, stranger, PLAN))
        self.assertTrue(archive.taken_lately(stone))
        self.assertEqual((archive.face_of(stone, PLAN), archive.pair_of(stone, PLAN)), ('', ''))   # The stone where they died is no photo of the two.
        self.assertFalse(archive.taken_lately(photo('Bonnie Parker and Clyde Barrow', categories=['1933 in Texas'])))

    def test_a_cinema_advertisement_is_not_her(self):
        self.assertTrue(archive.staged(photo('The Bonnie Parker Story at the Rialto', 1958, categories=['Advertisements for theaters in the United States']), PLAN))

    def test_the_house_as_it_was_then(self):
        """The Borden story began in 1892 with the house of 2017 and the dustbins before it."""
        rows = [("It's 1933, and it's hot in Joplin, where the house is.", 'the house of Bonnie and Clyde in Joplin, 1933')]
        now, then = (photo(f'House of Bonnie and Clyde, Joplin, {year}', year, categories=['Bonnie and Clyde']) for year in (2017, 1933))
        self.assertTrue(archive.timeless(now))
        self.assertEqual(choose(rows, [(now, 1.5), (then, 1.2)], {1.5: 1.4, 1.2: 1.0}), {0: 'House of Bonnie and Clyde, Joplin, 1933'})
        self.assertEqual(choose(rows, [(now, 1.5)], {1.5: 1.4}), {0: 'House of Bonnie and Clyde, Joplin, 2017'})

    def test_a_tool_of_today(self):
        axe = lambda title='Axe and beer', year=2015, **more: photo(title, year, tier='neighbour', category='Axes', **more)  # noqa: E731
        finder = finder_for()
        kept = lambda one, gray=False: bool(finder._no_room_of_today([(one, {'grayscale': gray, 'safety': {}, 'picture': Image.new('RGB', (90, 90))})], [1930, 1934]))  # noqa: E731
        self.assertFalse(kept(axe()))
        self.assertEqual(list(finder._refused.values()), ['a thing of today in an old story'])
        self.assertTrue(kept(axe(year=1931)))
        self.assertTrue(kept(axe(), gray=True))
        self.assertTrue(kept(axe('Axe, 19th century, in the museum of Lund')))


class OnePhotoTwice(unittest.TestCase):
    def test_two_scans_of_one_photo(self):
        first = Image.open(io.BytesIO(scene(7, .8))).convert('RGB')
        crop = first.crop((round(first.width * .08), round(first.height * .06), round(first.width * .93), round(first.height * .95)))
        other = Image.open(io.BytesIO(scene(8, .8))).convert('RGB')
        grey, gap = archive._small_grey, lambda a, b: archive.hamming(archive.dhash(a), archive.dhash(b))
        self.assertTrue(archive.same_shot(grey(first), grey(crop), gap(first, crop)))
        self.assertFalse(archive.same_shot(grey(first), grey(other), gap(first, other)))
        blank = grey(Image.new('RGB', (600, 800), (120, 120, 120)))
        self.assertFalse(archive.same_shot(blank, blank, 40))   # A wall of fog is like every other.

    def test_the_second_scan_has_the_first_ones_hash(self):
        first = Image.open(io.BytesIO(scene(7, .8))).convert('RGB')
        crop = first.crop((round(first.width * .08), round(first.height * .06), round(first.width * .93), round(first.height * .95)))
        finder = finder_for()
        self.assertEqual(finder._twin(photo('a'), first, 11), 11)
        self.assertEqual(finder._twin(photo('b'), crop, 22), 11)
        self.assertEqual(finder._twin(photo('c'), Image.open(io.BytesIO(scene(8, .8))), 33), 33)

    def test_her_only_photo_not_two_lines_in_a_row(self):
        blanche = photo('BlancheBarrowMug1933')
        checked = {blanche.key: {'picture': Image.fromarray(np.zeros((900, 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': 5}}
        says = ('Blanche pays in small change.', "Buck's been hit in the head, and Blanche has glass in her eyes.")
        chosen = {}
        finder_for()._faces(PLAN, [line(say, index=index) for index, say in enumerate(says)], [blanche], checked, chosen, [1933])
        self.assertEqual(sorted(chosen), [0])

    def test_the_faces_of_one_man_take_turns(self):
        three = [photo(title, categories=['Clyde Barrow']) for title in ('Clyde Barrow', 'CCB V8', 'Clyde foto')]
        checked = {one.key: {'picture': Image.fromarray(np.zeros((900, 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': 0xffff << (16 * n)} for n, one in enumerate(three)}
        chosen = {}
        finder_for()._faces(PLAN, [line('Clyde slows down.', index=9 * n) for n in range(3)], three, checked, chosen, [1933])
        shown = [match.licence['source_url'] for match in chosen.values()]
        self.assertEqual(len(shown), len(set(shown)))
        self.assertGreaterEqual(len(shown), 2)


class ALetterAndASpade(unittest.TestCase):
    """H. H. Holmes, 29 December 2026: the first story with pictures from a book of its time (bookplates.py)."""
    HOLMES = {'wiki_title': 'H. H. Holmes', 'topic': 'H. H. Holmes, 1894 to 1896', 'era': '1894 to 1896', 'region': 'Philadelphia, United States', 'genre': 'fear', 'story': True,
              'people': [{'name': name, 'role': 'victim', 'living': 'no'} for name in ('H. H. Holmes', 'Alice Pitezel', 'Nellie Pitezel', 'Howard Pitezel')]}

    def test_the_spade_where_he_borrows_it(self):
        spade = photo('The Spade with which Holmes Buried Alice and Nellie the Cellar', 1896)
        early = lambda say: archive.too_early(spade, line(say, index=12, plan=self.HOLMES), self.HOLMES, [1894, 1896])  # noqa: E731
        self.assertFalse(early('In Toronto he asks the man next door if he can borrow a spade.'))
        self.assertTrue(early('He takes the two girls to Toronto.'))
        self.assertTrue(archive.too_early(photo('Grave of Alice Pitezel', 1896), line('He asks for a spade.', index=12, plan=self.HOLMES), self.HOLMES, [1894, 1896]))

    def test_a_letter_stays_while_it_is_read(self):
        says = ('Alice writes a letter to her grandparents.', "She says it's cold, and she says Howard is not with us now.", 'The train is late.', 'He asks for a room.')
        rows = [line(say, index=index, plan=self.HOLMES) for index, say in enumerate(says)]
        self.assertEqual([archive.one_thought(first, second) for first, second in zip(rows, rows[1:])], [True, False, True])
        self.assertFalse(archive.one_thought(line('Alice waits.', index=0, plan=self.HOLMES), line('She says Howard is not with us now.', index=1, plan=self.HOLMES)))

    def test_nobody_elses_letter(self):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder._refused = {}
        own, german = photo('Fac Simile of Letter from Alice to her Grandparents', 1896, kind='document'), photo('Ernst Schlote handschriftlicher Brief', 1906, tier='neighbour', categories=['Handwritten letters'])
        house = photo('The Poplar Street House', 1896)
        self.assertEqual(finder._no_strangers_hand([(own, {}), (german, {}), (house, {})], [own, house]), [(own, {}), (house, {})])
        self.assertIn('letter', finder._refused[german.key])
        self.assertEqual(finder._no_strangers_hand([(german, {}), (house, {})], [house]), [(german, {}), (house, {})])   # Without one of its own any old letter may do.


class WhoComesWhere(unittest.TestCase):
    """The photo pool of a real search of 29 December 2026, one fault each."""

    def test_we_meet_him_with_his_own_face(self):
        """"There's a boy called Clyde Barrow" came with a wanted poster of the two: his portrait was the fifth of sixteen that name him."""
        rows = [('It rains.', '')] * 2 + [("And in the kitchen there's a boy called Clyde Barrow.", '1930, Clyde Barrow, a slim young man in a hat')] + [('It rains.', '')] * 6
        both = [photo(f'Bonnie and Clyde {word}', categories=['Clyde Barrow', 'Bonnie Elizabeth Parker'], size=(1920, 2400)) for word in ('DOJ ID Order', 'laughing', 'at camp', 'by the car', 'in a field')]
        shapes = list(zip((*both, photo('Clyde foto', categories=['Clyde Barrow'], size=(660, 928))), (1.8, 1.1, 1.2, 1.4, 1.5, .7)))
        self.assertEqual(choose(rows, shapes, {1.8: -3.0, .7: -9.0}).get(2), 'Clyde foto')

    def test_nobody_is_seen_before_the_story_meets_him(self):
        both = photo('Bonnie i Clyde en el camp', categories=['Clyde Barrow', 'Bonnie Elizabeth Parker'])
        checked = {both.key: {'picture': Image.fromarray(np.zeros((900, 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': 5}}
        lines = [line("There's a waitress called Bonnie Parker.", index=0), line("She writes poems, and her husband's in prison.", index=1, about=['Bonnie Parker']),
                 line("There's a boy called Clyde Barrow.", index=2), line('From then on they live in the car.', index=6, about=['Bonnie Parker', 'Clyde Barrow'])]
        chosen, finder = {0: None, 2: None}, finder_for()
        finder._the_people(PLAN, [lines[1], *lines[:1], *lines[2:]], [both], checked, chosen, [], [1930, 1934])
        self.assertNotIn(1, chosen)

    def test_the_two_of_them_where_it_is_about_both(self):
        both = photo('Bonnie i Clyde en el camp', categories=['Clyde Barrow', 'Bonnie Elizabeth Parker'])
        checked = {both.key: {'picture': Image.fromarray(np.zeros((900, 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': 5}}
        lines = [line("He's out there in the heat.", index=0, about=['Clyde Barrow']), line('From then on they live in the car.', index=1, about=['Bonnie Parker', 'Clyde Barrow'])]
        chosen, finder = {}, finder_for()
        finder._the_people(PLAN, lines, [both], checked, chosen, [], [1930, 1934])
        self.assertEqual(list(chosen), [1])

    def test_the_place_of_a_shoot_out_in_its_own_scene(self):
        crown = photo('RedCrownBarrowHideout1933', description='The Red Crown Tourist Court, site of the shootout of July 20, 1933')
        plan = {**PLAN, 'ends_at': 38}
        cabins = line('In July they take two brick cabins at the Red Crown, outside Platte City, Missouri.', 'July 1933, the Red Crown tavern', 24)
        self.assertFalse(archive.too_early(crown, cabins, plan, [1930, 1934]))
        self.assertTrue(archive.too_early(crown, line('They live in the car.', index=10), plan, [1930, 1934]))

    def test_the_road_where_they_wait(self):
        site, plan = photo('BarrowAmbushSite1934', 1934), {**PLAN, 'ends_at': 38}
        wait = line('So there are six men lying in the bushes beside a road near Gibsland.', 'a road through pine woods', 34)
        self.assertEqual(archive.its_own_name(wait, site, plan), 'the spot')
        self.assertEqual(archive.meta_score(wait, site, plan, {}, archive.topic_words(plan))['reject'], '')
        self.assertEqual(archive.its_own_name(line('They rob a store beside a road.', index=11), site, plan), '')     # Long before.
        self.assertEqual(archive.its_own_name(line('One of them was going to get married.', index=35), site, plan), '')

    def test_the_actors_of_the_film(self):
        for title, more in (('Bonnie and Clyde (1967 promo photo - Dunaway)', ''), ('Faye Dunaway (1967 Bonnie and Clyde promo)', 'Promo photo of Faye Dunaway as Bonnie Parker'),
                            ('Bonnie Parker', 'A publicity still')):
            self.assertTrue(archive.staged(photo(title, 1967, description=more), PLAN), title)
        self.assertFalse(archive.staged(photo('Clyde Barrow', description='He was promoted to nothing'), PLAN))

    def test_the_dead_in_their_car_are_not_shown(self):
        self.assertFalse(archive.gate(photo('1934 Ford V-8 containing the remains of Bonnie Parker and Clyde Barrow', 1934))[0])
        self.assertTrue(archive.gate(photo('The Bonnie and Clyde car', 2013))[0])

    def test_the_photo_seen_longest_ago(self):
        two = [photo(title, categories=['Bonnie Elizabeth Parker']) for title in ('Bonnie Parker Cigar', 'Bonnie Parker BC10')]
        checked = {one.key: {'picture': Image.fromarray(np.zeros((900 + 90 * (n == 0), 900, 3), np.uint8)), 'grayscale': True, 'safety': {'person': True}, 'hash': 0xffff << (16 * n)} for n, one in enumerate(two)}
        shown = lambda one, index: archive.Match(index=index, path='x.jpg', kind='photo', is_person=True, victim=True, grayscale=True, licence={'source_url': one.file_url}, score=1.0, scores={}, reason='')  # noqa: E731
        chosen = {0: shown(two[1], 0), 20: shown(two[0], 20)}
        finder_for()._faces(PLAN, [line("It breaks open over Bonnie's leg.", index=23)], two, checked, chosen, [1933])
        self.assertEqual(chosen[23].licence['source_url'], 'Bonnie Parker BC10')   # Not the cigar again after three lines.


if __name__ == '__main__':
    unittest.main()
