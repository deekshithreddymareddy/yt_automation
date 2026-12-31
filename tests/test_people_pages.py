"""What the photo search for the Titanic showed on 30 December 2026: her wireless man filed as a place, her captain painted, dogs for a man, the
same drawing twice, and nothing of her own archive category read. Offline: no network, no graphics card, no Claude."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive  # noqa: E402
from tests.test_machine_story import photo, read_line  # noqa: E402

PLAN = {'wiki_title': 'Titanic', 'topic': 'The two wireless men of the Titanic', 'era': 'April 1912', 'region': 'North Atlantic Ocean', 'genre': 'fear', 'story': True,
        'resolution': 'solved', 'people': [{'name': name, 'role': 'victim', 'living': 'no', 'named_in_script': True} for name in
                                           ('Harold Bride', 'Jack Phillips', 'Edward Smith', 'Bruce Ismay')]}
LINKS = ['Belfast', 'Harold Bride', 'Jack Phillips (wireless operator)', 'Edward Smith (sea captain)', 'Statue of Edward Smith', 'J. Bruce Ismay', 'Smith Island']


def line(index, say, picture='1912, a ship at sea'):
    return read_line(index, {'line': say, 'picture': picture, 'when': 'April 1912'}, PLAN)


class Wiki:
    """Answers like Wikipedia's server; keeps what was asked."""
    last_cached = False

    def __init__(self):
        self.asked = []

    def json(self, url, params=None, **_):
        self.asked.append(params)
        if params['prop'] == 'links':
            if 'plcontinue' not in params:
                return {'continue': {'plcontinue': 'x|0|M', 'continue': '||'}, 'query': {'pages': [{'title': 'Titanic', 'links': [{'title': t} for t in LINKS[:3]]}]}}
            return {'query': {'pages': [{'title': 'Titanic', 'links': [{'title': t} for t in LINKS[3:]]}]}}
        if params['prop'].startswith('iwlinks'):
            return {'query': {'pages': [{'title': 'Titanic', 'iwlinks': [{'prefix': 'wikt', 'title': 'Category:English words'}, {'prefix': 'c', 'title': 'Category:Titanic_(ship,_1912)'}]}]}}
        its = lambda title, image, category, **more: {'title': title, 'pageimage': image, 'iwlinks': [{'prefix': 'commons', 'title': f'Category:{category}'}], **more}  # noqa: E731
        return {'query': {'pages': [its('Harold Bride', 'BrideTitanic2.jpg', 'Harold_Bride'), its('Edward Smith (sea captain)', 'EJ_Smith2.jpg', 'Edward_Smith'),
                                    its('Jack Phillips (wireless operator)', 'Jack.jpg', 'Jack_Phillips', pageprops={'disambiguation': ''}),
                                    its('J. Bruce Ismay', 'Ismay.jpg', 'J._Bruce_Ismay', categories=[{'title': 'Category:Living people'}])]}}


class TheRightPage(unittest.TestCase):
    def test_the_articles_own_links_say_who_is_meant(self):
        for name, page in (('Edward Smith', 'Edward Smith (sea captain)'), ('Bruce Ismay', 'J. Bruce Ismay'), ('Harold Sydney Bride', 'Harold Bride'), ('Captain', ''), ('Mary Smith', '')):
            self.assertEqual(archive.own_page(name, LINKS), page, name)
        self.assertEqual(archive.own_page('John Smith', ['John Smith (farmer)', 'John Smith (judge)']), '')   # Either could be he: neither.
        self.assertEqual(archive.own_page('Charles de Gaulle', ['Charles de Gaulle']), 'Charles de Gaulle')

    def test_his_portrait_and_his_category(self):
        wiki = Wiki()
        found = archive.CommonsSource(wiki).person_pages('Titanic', ['Harold Bride', 'Edward Smith', 'Jack Phillips', 'Bruce Ismay', 'Arthur Rostron'])
        self.assertEqual(found, {'Harold Bride': {'title': 'Harold Bride', 'image': 'BrideTitanic2.jpg', 'categories': ['Harold Bride']},
                                 'Edward Smith': {'title': 'Edward Smith (sea captain)', 'image': 'EJ Smith2.jpg', 'categories': ['Edward Smith']}})   # No list of names, nobody living.
        self.assertEqual(len(wiki.asked), 3)

    def test_the_short_link_to_the_ships_own_category(self):
        self.assertEqual(archive.CommonsSource(Wiki()).linked_categories('Titanic'), ['Titanic (ship, 1912)'])


class HisPhotosAreHis(unittest.TestCase):
    def gathered(self):
        lead, carried = photo('EJ Smith2', '1911', tier=''), photo('Harold Bride being carried up ramp', '1912', tier='')
        asked = []

        class Commons:
            person_pages = staticmethod(lambda article, names: asked.append(names) or {
                'Edward Smith': {'title': 'Edward Smith (sea captain)', 'image': 'EJ Smith2.jpg', 'categories': ['Edward Smith']},
                'Harold Bride': {'title': 'Harold Bride', 'image': '', 'categories': ['Harold Bride']}})
            files = staticmethod(lambda titles=(): [lead])
            tree = staticmethod(lambda name: ([carried] if name == 'Harold Bride' else [], []))
        finder = archive.ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=archive.Polite(fetch=None), sources=[], matcher=None)
        finder.commons, finder._safe_call, finder._refused, finder._pool = Commons(), lambda what, call, *args, **options: call(*args), {}, {}

        def add(found, via, tier='', category=''):
            for one in found:
                one.extra.update(via=via, tier=tier, category=category)
        lines = [line(0, 'On the tenth of April Harold Bride walks onto the ship.'), line(1, 'Then the captain, Edward Smith, puts his head in the door.')]
        with mock.patch.object(archive.ArchiveFinder, '_searching_time', lambda self: True):
            finder._gather_people(PLAN, 'Titanic', lines, add)
        return lead, carried, asked, lines

    def test_they_are_the_storys_own_and_never_a_places(self):
        lead, carried, asked, lines = self.gathered()
        self.assertEqual(asked, [['Harold Bride', 'Edward Smith']])   # Whom the lines name, in the order they do.
        self.assertEqual((archive.tier_of(lead), archive.tier_of(carried)), ('own', 'own'))
        self.assertEqual(archive.face_of(lead, PLAN), 'smith')   # "EJ Smith2": his own page opens with it.
        self.assertEqual((archive.of_story_person(lines[1], lead) or {}).get('name'), 'Edward Smith')
        self.assertIsNone(archive.of_story_person(lines[0], lead))

    def test_the_photo_of_the_very_moment_wins_its_line(self):
        _, carried, _, _ = self.gathered()
        ashore = line(14, 'Four days later two men carry Bride down to the pier, because his feet are frozen.', 'April 1912, Harold Bride carried ashore with bandaged feet')
        dogs = photo('Dogs being looked after by members of the crew of Titanic', '1912')
        score = lambda one: archive.meta_score(ashore, one, PLAN, {}, archive.topic_words(PLAN))  # noqa: E731
        self.assertEqual(score(carried)['reject'], '')
        self.assertTrue(score(dogs)['reject'])

    def test_he_is_no_place(self):
        self.assertTrue(archive.a_person('Harold Bride', PLAN))
        for place in ('Southampton', 'Bride', 'Smith Island', 'New York City'):
            self.assertFalse(archive.a_person(place, PLAN), place)


class TheGroup(unittest.TestCase):
    def test_who_is_one_of_two_is_not_all_of_them(self):
        crew, dogs = photo('Crew of the Titanic', '1912'), photo('Dogs being looked after by members of the crew of Titanic', '1912')
        shown = lambda one, say: bool(archive.of_story_person(line(1, say), one))  # noqa: E731
        self.assertTrue(shown(crew, 'The whole crew stays on board.'))
        self.assertTrue(shown(crew, 'With him are nine men.'))
        self.assertFalse(shown(crew, "He's one of the nine men who work below."))
        self.assertFalse(shown(crew, 'Two men carry him down.'))
        self.assertFalse(shown(dogs, 'The whole crew stays on board.'))


class OncePerPicture(unittest.TestCase):
    def test_one_drawing_from_two_files_is_one(self):
        def sized(title, width, height, **more):
            one = photo(title, '1912', **more)
            one.width, one.height = width, height
            return one
        page, plain_ = sized('Luxuries versus lifeboats - Kep. LCCN2011649145', 5786, 8645), sized('Luxuries Versus Lifeboats Puck Magazine 1912', 5239, 7805)
        crew = [sized(f'Crew, Topeka, Kansas {n}', 1000, 800) for n in (1, 2)]
        factory = [sized(f'23 00863{n} Convair Negative Image', 1000, 800) for n in ('08', '10')]
        wide, tall = sized('Titanic leaving Southampton harbour', 1000, 800), sized('Titanic leaving Southampton harbour cropped', 800, 1000)
        kept, out = archive.one_of_each([plain_, page, *crew, *factory, wide, tall])
        self.assertEqual(kept, [page, *crew, *factory, wide, tall])
        self.assertEqual(out, [plain_])


class NoDiagram(unittest.TestCase):
    def test_flat_colours_are_no_photo(self):
        scheme = Image.new('RGB', (900, 600), 'white')
        draw = ImageDraw.Draw(scheme)
        draw.rectangle((500, 0, 900, 600), fill=(190, 190, 190))
        draw.polygon([(250, 0), (480, 0), (480, 500)], fill=(60, 130, 200))
        self.assertTrue(archive.drawn_by_computer(scheme))
        rng = np.random.default_rng(3)
        sky = np.clip(np.linspace(90, 210, 600)[:, None, None] + rng.normal(0, 4, (600, 900, 3)), 0, 255).astype(np.uint8)
        self.assertFalse(archive.drawn_by_computer(Image.fromarray(sky)))


class TheOtherShip(unittest.TestCase):
    def test_the_sunken_ship_does_not_stand_for_the_one_that_came(self):
        lines = [line(9, "A ship called the Carpathia answers, and she's fifty-eight miles away.", '1912, the steamship Carpathia at sea'),
                 line(13, 'The Carpathia gets there at about four in the morning, and by then there are only boats.', 'April 1912, a lifeboat with survivors on a calm sea at dawn')]
        plan = {**PLAN, 'other_ships': archive.other_ships(lines, PLAN)}
        self.assertEqual(plan['other_ships'], ['carpathia'])
        wrong = lambda title, at=1: archive.wrong_ship(lines[at], photo(title, '1912'), plan)  # noqa: E731
        self.assertTrue(wrong('RMS Titanic 2'))
        self.assertTrue(wrong('RMS Titanic 2', 0))
        self.assertTrue(wrong('Steam Boat, Titanic'))   # A boat is what she is, and no lifeboat.
        for title in ('Carpathia at Pier 54', 'Titanic lifeboat with survivors', 'Carpathia with boats of the Titanic', 'Dawn over the Atlantic'):
            self.assertFalse(wrong(title), title)
        self.assertFalse(archive.wrong_ship(line(0, 'He walks onto the Titanic.'), photo('RMS Titanic 2', '1912'), plan))


class OneMoment(unittest.TestCase):
    ASHORE = 'Four days later two men carry Bride down to the pier, because his feet are frozen.'

    def test_the_end_is_not_in_the_first_sentence(self):
        lines = [line(0, 'On the tenth of April 1912 Harold Bride walks onto the biggest ship in the world.', 'April 1912, the Titanic at the dock in Southampton'),
                 line(14, self.ASHORE, 'April 1912, Harold Bride carried ashore with bandaged feet')]
        carried, face = photo('Harold Bride being carried up ramp', '1912'), photo('Harold Bride', '1911')
        plan = {**PLAN, 'moments': archive.their_moments(lines, [carried, face], PLAN)}
        self.assertEqual(plan['moments'], {carried.key: 14})
        self.assertEqual([archive.too_early(one, each, plan, [1912]) for one in (carried, face) for each in lines], [True, False, False, False])


class TheShipFirst(unittest.TestCase):
    WALKS = 'On the tenth of April 1912 Harold Bride walks onto the biggest ship in the world.'

    def test_a_line_whose_picture_is_the_ship_shows_the_ship(self):
        plan, dock = {**PLAN, 'of_ship': True, 'turns_at': 5}, 'April 1912, the Titanic at the dock in Southampton'
        itself = lambda title, at=0, picture=dock, year='1912': archive.the_ship_itself(line(at, self.WALKS, picture), photo(title, year), plan)  # noqa: E731
        for title in ('RMS Titanic 3 (cropped to ship)', 'Steamship Titanic', 'Titanic leaving Southampton'):
            self.assertTrue(itself(title), title)
        for title in ('Titanic paperboy', 'Titanic model', "Titanic's first class gymnasium", 'Titanic lifeboat', 'Harold Bride', 'RMS Titanic boat deck plan'):
            self.assertFalse(itself(title), title)
        self.assertFalse(itself('RMS Titanic 2', at=9))   # She has sunk.
        self.assertFalse(itself('RMS Titanic 2', picture='1912, the wireless cabin of the Titanic'))
        self.assertFalse(itself('Titanic 2', year='2016'))
        self.assertFalse(archive.the_ship_itself(line(0, self.WALKS, dock), photo('RMS Titanic 2', '1912'), {**plan, 'of_ship': False}))
        score = lambda title: archive.meta_score(line(0, self.WALKS, dock), photo(title, '1912'), plan, {}, archive.topic_words(plan))['score']  # noqa: E731
        self.assertGreater(score('RMS Titanic 2'), score('Harold Bride'))


class NoFalseThings(unittest.TestCase):
    def test_a_verb_a_ship_and_an_ice_sculpture(self):
        plan, topic = {**PLAN, 'of_ship': True}, archive.topic_words(PLAN)
        thing = lambda say, title: archive.names_the_thing(line(5, say), photo(title, '1912'), topic, plan)  # noqa: E731
        self.assertEqual(thing('The Carpathia gets there at four.', 'Time To Get Busy'), '')
        self.assertEqual(thing('On Sunday other ships start sending warnings about ice.', 'Enhanced ship photo'), '')
        self.assertEqual(thing('On Sunday other ships start sending warnings about ice.', 'Titanic Ice Sculpture'), '')
        self.assertEqual(thing('The jury takes an hour and a half.', 'Trial Jury'), 'jury')
        self.assertEqual(thing('They find a hatchet in the cellar.', 'Hatchet of the case'), 'hatchet')


class FoundElsewhere(unittest.TestCase):
    def test_the_storys_own_photo_in_a_citys_category(self):
        plan = {**PLAN, 'other_ships': ['carpathia']}
        self.assertTrue(archive.names_the_story(photo('Carpathia - Titanic lifeboats', '1912', tier='named'), plan))
        self.assertTrue(archive.names_the_story(photo('Carpathia New York', '1912', tier='named'), plan))
        for title, year in (('Broadway at night', '1912'), ('Pub Titanic', '2012'), ('Carpathia mountains', '1990')):
            self.assertFalse(archive.names_the_story(photo(title, year, tier='named'), plan), title)

    def test_a_medal_by_another_man_of_his_name(self):
        medal, captain = photo('Masonic School Medal MET', '1912', tier='', description='Irish; Medals and Plaquettes'), photo('Smith no uniform', '1909', tier='')

        class Commons:
            person_pages = staticmethod(lambda article, names: {'Edward Smith': {'title': 'Edward Smith (sea captain)', 'image': '', 'categories': ['Edward Smith']}})
            tree = staticmethod(lambda name: ([medal, captain], []))
        finder = archive.ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=archive.Polite(fetch=None), sources=[], matcher=None)
        finder.commons, finder._safe_call = Commons(), lambda what, call, *args, **options: call(*args)
        tiers = {}
        with mock.patch.object(archive.ArchiveFinder, '_searching_time', lambda self: True):
            finder._gather_people(PLAN, 'Titanic', [line(0, 'The captain is Edward Smith.')], lambda found, via, tier='', category='': tiers.update({one.title: tier for one in found}))
        self.assertEqual(tiers, {medal.title: '', captain.title: 'own'})


class NotAnyRoom(unittest.TestCase):
    def test_who_died_is_shown_and_no_strangers_chair(self):
        room = archive.Match(15, 'x.jpg', 'photo', False, False, False, {'title': 'chair, fireplace, empty, abandoned, interior, room'}, .5, {'tier': 'stock'}, '')
        any_room = lambda say, match=room: archive.ArchiveFinder._any_room(match, line(15, say), frozenset({'Jack Phillips'}))  # noqa: E731
        self.assertTrue(any_room("Phillips didn't make it."))
        for say in ('Phillips sits down on a chair.', "Phillips isn't in the room.", "He didn't make it."):
            self.assertFalse(any_room(say), say)
        room.scores['tier'] = 'own'
        self.assertFalse(any_room("Phillips didn't make it."))


class TwoScansOfOnePhoto(unittest.TestCase):
    @staticmethod
    def scene(seed, turn=0):
        rng = np.random.default_rng(seed)
        picture = Image.new('L', (960, 640), 120)
        draw = ImageDraw.Draw(picture)
        for _ in range(90):
            x, y, wide, high = rng.integers(0, 900), rng.integers(0, 600), rng.integers(12, 130), rng.integers(12, 110)
            (draw.rectangle if rng.random() < .6 else draw.ellipse)((x, y, x + wide, y + high), fill=int(rng.integers(10, 245)))
        return picture

    def test_a_newspapers_crop_is_the_same_photo_and_another_one_is_not(self):
        import cv2
        photo_, other = self.scene(1), self.scene(2)
        crop = np.asarray(photo_.crop((130, 60, 900, 520)).resize((640, 382)), dtype=np.float32)
        raster = 14 * np.sin(np.arange(640) * 1.6)[None, :] * np.sin(np.arange(382) * 1.6)[:, None]
        printed = Image.fromarray(np.clip(cv2.GaussianBlur(crop, (3, 3), 0) * .7 + 60 + raster, 0, 255).astype(np.uint8))
        points = archive._points
        self.assertGreaterEqual(archive.the_same_scan(points(photo_), points(printed)), archive.SAME_SCAN)
        self.assertLess(archive.the_same_scan(points(photo_), points(other)), archive.SAME_SCAN)
        self.assertEqual(archive.the_same_scan(points(photo_), points(Image.new('L', (400, 300), 90))), 0)
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        first, second, third = photo('The deck'), photo('Scheepvaart'), photo('Her bow')
        rgb = [one.convert('RGB') for one in (photo_, printed, other)]
        hashes = [finder._twin(one, picture, archive.dhash(picture)) for one, picture in zip((first, second, third), rgb)]
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0], hashes[2])


class TheWreckIsLater(unittest.TestCase):
    def test_the_bottom_of_the_sea_is_not_the_night_she_sank(self):
        plan = {**PLAN, 'of_ship': True}
        bath = photo("Captain Smith's bathroom", '2004')
        bath.categories = ['Wreck of the RMS Titanic']
        early = lambda say, picture='1912, the sea at night': archive.too_early(bath, line(12, say, picture), plan, [1912])  # noqa: E731
        self.assertTrue(early("Bride ends up under a boat that's floating upside down."))
        self.assertFalse(early('They find the wreck in 1985.'))
        self.assertFalse(early('Nobody has touched it since.', 'the shipwreck on the sea floor'))
        self.assertFalse(archive.too_early(photo('Her deck', '1912'), line(12, 'He walks up on deck.'), plan, [1912]))


class APhotoBeforeADrawing(unittest.TestCase):
    def test_what_is_drawn_and_what_is_only_an_idea(self):
        for title, drawn in (('Sketch of the US Senate Titanic inquiry', True), ('Bruce Ismay testifying, lithograph', True), ('Bruce Ismay testifying', False),
                             ('Drawing room, first class', False), ('A drawing of her bow', True), ('Withdrawn from service', False)):
            self.assertEqual(archive.drawn(photo(title)), drawn, title)
        for title, idea in (('A grim teacher, cartoon', True), ('The Death Reaper and the ship', True), ('Death of a ship', False), ('Cartoonish', False)):
            self.assertEqual(bool(archive.AN_IDEA.search(title)), idea, title)
        self.assertLess(archive.PHOTO_FIRST, .2)   # A drawing of the very moment still wins over a photo of something else.


class WhoIsGone(unittest.TestCase):
    def shown(self, say, last_line=2, match=None, crowd=False):
        his = photo('Jack George Phillips')
        his.extra['of_person'] = 'Jack Phillips'
        the_line, chosen, asked = line(15, say), {15: match}, []
        the_line.about = ['Jack Phillips']
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        entry = [0, 1, [mock.Mock(index=last_line)]]

        def show(candidate, got, at, uses, into, *_):
            asked.append(archive.clean_title(candidate.title))
            into[at.index] = mock.Mock(is_person=False)
        finder._show = show
        with mock.patch.object(archive, 'a_crowd', return_value=crowd):
            finder._who_is_gone(PLAN, [the_line], [his], {his.key: {'picture': None, 'hash': 0}}, chosen, [entry], [1912])
        return asked

    def test_we_see_him_once_more(self):
        self.assertEqual(self.shown("Phillips didn't make it."), ['Jack George Phillips'])
        self.assertEqual(self.shown('Phillips sits down.'), [])
        self.assertEqual(self.shown("Phillips didn't make it.", last_line=13), [])   # He was there a moment ago.
        self.assertEqual(self.shown("Phillips didn't make it.", crowd=True), [])

    def test_a_photo_of_what_the_sentence_says_stays(self):
        found = mock.Mock(is_person=False, scores={'tier': 'own'})
        self.assertEqual(self.shown("Phillips didn't make it.", match=found), [])
        self.assertEqual(self.shown("Phillips didn't make it.", match=mock.Mock(is_person=False, scores={'tier': 'stock'}, index=15)), ['Jack George Phillips'])


class TheTitleIsTheThing(unittest.TestCase):
    ICE = ('On Sunday other ships start sending warnings about ice.', 'April 1912, a large iceberg in the North Atlantic')

    def score(self, title, description=''):
        plan, the_line = {**PLAN, 'of_ship': True}, line(5, *self.ICE)
        one = photo(title, '1912')
        one.description = description
        return archive.meta_score(the_line, one, plan, {noun: 1.0 for noun in the_line.nouns}, archive.topic_words(plan))['score']

    def test_the_iceberg_comes_before_a_cartoon_about_ice(self):
        cartoon = self.score('Luxuries versus lifeboats', 'An ocean liner of the Titanic kind meets a large iceberg, and the ship has no boats')
        for title in ('Titanic iceberg', 'Titanic Iceberg 1912', 'Possible Titanic iceberg from SS Birma'):
            self.assertGreaterEqual(self.score(title), archive.TITLED, title)
            self.assertGreater(self.score(title), cartoon)
        self.assertLess(self.score('Titanic model with paper ice and glass'), archive.TITLED)

    def test_the_danger_is_not_the_end(self):
        plan = {**PLAN, 'of_ship': True, 'turns_at': 12}
        early = lambda title, description, say=self.ICE: archive.too_early(photo(title, '1912', description=description), line(5, *say), plan, [1912])  # noqa: E731
        self.assertFalse(early('Titanic iceberg', 'The iceberg suspected of having sunk the RMS Titanic'))
        self.assertTrue(early('Titanic iceberg', 'The iceberg, a day after the sinking'))
        self.assertTrue(early('The sinking Titanic and the iceberg', ''))
        self.assertTrue(early('Titanic iceberg', 'The iceberg suspected of having sunk the RMS Titanic', ('He walks onto the ship.', '1912, a crowd at the dock')))


class KnownByInitials(unittest.TestCase):
    PLAN = {'wiki_title': 'H. H. Holmes', 'topic': 'H. H. Holmes and the Pitezel children', 'era': '1894 to 1896', 'region': 'Philadelphia', 'genre': 'fear', 'story': True, 'resolution': 'solved',
            'people': [{'name': name, 'role': role, 'living': 'no', 'named_in_script': True} for name, role in
                       (('H. H. Holmes', 'convicted'), ('Howard Pitezel', 'victim'), ('Frank Geyer', 'investigator'))]}

    def said(self, say, picture='', when='1894'):
        return read_line(0, {'line': say, 'picture': picture, 'when': when}, self.PLAN)

    def score(self, the_line, title, **more):
        return archive.meta_score(the_line, photo(title, '1896', **more), self.PLAN, {noun: 1.0 for noun in the_line.nouns}, archive.topic_words(self.PLAN))

    def test_who_he_is_and_who_he_is_not(self):
        for title in ('H. H. Holmes', 'H.H.Holmes', 'H H Holmes 1895', 'Dr. Henry Howard Holmes (Herman Webster Mudgett)', 'Portrait of H. H. Holmes'):
            self.assertEqual(archive.face_of(photo(title, '1894'), self.PLAN), 'holmes', title)
        for title in ('H. H. Holmes Castle', 'Execution of H H Holmes (Philadelphia 1896)', 'Burton Holmes', 'Sherlock Holmes', 'Oliver Wendell Holmes', 'Full confession of H. H. Holmes'):
            self.assertEqual(archive.face_of(photo(title, '1894'), self.PLAN), '', title)
        self.assertEqual(archive.face_of(photo('Howard Pitezel', '1894'), self.PLAN), 'pitezel')
        self.assertTrue(archive.by_initials({'name': 'D. B. Cooper'}, 'FBI sketch of D.B. Cooper'))
        self.assertFalse(archive.by_initials({'name': 'Harold Bride'}, 'Harold Bride'))

    def test_we_meet_him_with_his_portrait(self):
        meet = self.said("The man who says he's a friend of the family is called H. H. Holmes.", '1894, a portrait of H. H. Holmes with a moustache')
        him = self.score(meet, 'Dr. Henry Howard Holmes (Herman Webster Mudgett)', categories=['H. H. Holmes', 'Men wearing hats in the United States'])
        self.assertFalse(him['reject'])
        self.assertGreaterEqual(him['score'], archive.STORY_PERSON)
        self.assertTrue(self.score(meet, 'H. H. Holmes Castle')['reject'])

    def test_his_execution_waits_for_its_sentence(self):
        drawing = photo('Execution of H H Holmes (Philadelphia Moyamensing Prison 1896)', '1896')
        early = lambda say, picture='': archive.too_early(drawing, self.said(say, picture), self.PLAN, [1894, 1896])  # noqa: E731
        self.assertTrue(early('The man is called H. H. Holmes.', 'a portrait of H. H. Holmes'))
        self.assertFalse(early('They hang Holmes in May of 1896 at Moyamensing Prison.'))

    def test_the_house_where_he_did_it_is_not_him(self):
        hang = self.said('They hang Holmes in May of 1896 at Moyamensing Prison.', '', '1896')
        self.assertIsNone(archive.of_story_person(hang, photo('No. 1316 Callowhill St., Philadelphia. Where Holmes murdered Pitezel', '1896')))
        self.assertIsNotNone(archive.of_story_person(hang, photo('H. H. Holmes', '1896')))


class ASecondLook(unittest.TestCase):
    def test_no_hotel_in_chicago_for_a_house_in_cincinnati(self):
        house = read_line(7, {'line': 'He rents a house for them in Cincinnati, on Poplar Street.', 'picture': 'October 1894, a house in Cincinnati', 'when': 'October 1894'}, KnownByInitials.PLAN)
        house.places = ['cincinnati', 'poplar street']
        castle = photo('H. H. Holmes Castle', '1890', categories=['Chicago in the 1890s', 'Murder in the United States', 'Hotels in Chicago'])
        self.assertTrue(archive.another_town(castle, house))
        self.assertFalse(archive.another_town(photo('The back of the house', '1894', categories=['Houses in Cincinnati']), house))
        self.assertFalse(archive.another_town(photo('The back of the house', '1894', categories=['Murder in the United States', 'H. H. Holmes']), house))
        house.places = []
        self.assertFalse(archive.another_town(castle, house))

    def test_out_in_the_open_no_town_is_asked_for(self):
        """The test video of 30 December 2026: the dunes of the Great Sand Sea are filed under "Safari in Siwa", and half of every pool under "... in" or
        "... of" something. That is another town only for a sentence that shows a house or a street of its own."""
        plan = {'wiki_title': 'Lady Be Good (aircraft)', 'topic': 'The bomber Lady Be Good is lost in the Libyan desert in 1943', 'era': 'April 1943', 'region': 'Libya', 'genre': 'fear',
                'story': True, 'people': [{'name': 'Harold Ripslinger', 'role': 'victim', 'living': 'no', 'named_in_script': True}]}
        dunes = photo('Great Sand Sea47', '2025', categories=['Siwa', 'Dunes of Egypt', 'Great Sand Sea', 'Safari in Siwa'])
        walk = read_line(46, {'line': 'The three of them walk off into the dunes of the Calanscio Sand Sea.', 'when': 'April 1943',
                              'picture': 'April 1943, Calanscio Sand Sea, three tiny figures crossing endless dune ridges'}, plan)
        self.assertIn('calanscio sand sea', walk.places)
        self.assertFalse(archive.another_town(dunes, walk))
        street = read_line(46, {'line': 'They carry him to a house in Benghazi.', 'picture': 'April 1943, a street of white houses in Benghazi', 'when': 'April 1943'}, plan)
        self.assertTrue(archive.another_town(photo('An old street', '1940', categories=['Streets in Tripoli']), street))
        self.assertFalse(archive.another_town(dunes, street))
        spade = read_line(12, {'line': 'In Toronto he asks the man next door if he can borrow a spade.', 'picture': 'October 1894, a spade leaning in a cellar', 'when': '1894'}, KnownByInitials.PLAN)
        castle = photo('H. H. Holmes Castle', '1890', categories=['Chicago in the 1890s', 'Murder in the United States', 'Hotels in Chicago'])
        self.assertEqual((spade.places, archive.another_town(castle, spade)), (['toronto'], True))   # The first try at this let the castle in.

    def test_whose_it_is_names_no_place(self):
        plan = {'wiki_title': 'Lady Be Good (aircraft)', 'topic': 'The bomber Lady Be Good is lost in the Libyan desert in 1943', 'era': 'April 1943', 'region': 'Libya', 'genre': 'fear',
                'story': True, 'people': [{'name': name, 'role': 'victim', 'living': 'no', 'named_in_script': True} for name in ('Harold Ripslinger', 'Robert Toner', 'William Hatton')]}
        first = read_line(0, {'line': 'A sergeant they call Rip is on a bomber flying back to Soluch Field.', 'picture': 'April 1943, a bomber at night', 'when': 'April 1943'}, plan)
        self.assertEqual(first.places, ['soluch field'])
        for say in ("Rip's plane is one of the last to leave Soluch Field.", "That's Hatton, the pilot, and Toner.", "They find the five, and Toner's diary is with them at Soluch Field."):
            with self.subTest(say=say):
                self.assertFalse({"rip's", "that's", "toner's"} & set(read_line(1, {'line': say, 'picture': 'April 1943, the desert', 'when': 'April 1943'}, plan).places))

    def test_a_book_is_no_view_of_a_house(self):
        self.assertTrue(archive.A_BOOK.search('1896 books from the United States') and archive.A_BOOK.search('Books published in Philadelphia'))
        self.assertFalse(archive.A_BOOK.search('Bookshops in Philadelphia | Harbour'))

    def test_nothing_built_since(self):
        post = photo('Englewood Post Office - 63rd and Wallace', '2016', description='The U. S. Post Office of the Englewood neighborhood, overlapping the site of the hotel')
        self.assertTrue(archive.built_since(post, KnownByInitials.PLAN, [1894, 1896]))
        self.assertFalse(archive.built_since(photo('Hotel on 63rd Street', '1894'), KnownByInitials.PLAN, [1894, 1896]))
        flannan = {'wiki_title': 'Flannan Isles Lighthouse', 'topic': 'The missing keepers'}
        self.assertFalse(archive.built_since(photo('Flannan Isles Lighthouse', '2009'), flannan, [1900]))
        self.assertFalse(archive.built_since(photo('The west landing', '2009', description='Cliffs and sea'), flannan, [1900]))


class ANewPhotoBeforeARepeat(unittest.TestCase):
    def test_the_other_boats_are_shown_and_not_the_same_boat_again(self):
        from tests.test_archive import candidate, finder_for, noise_jpeg
        items = [candidate(1, 'File:Titanic lifeboat.jpg', year=1912, categories=['Titanic']),
                 candidate(2, 'File:Rescued.jpg', year=1912, categories=['Titanic'], description='The Titanic, a lifeboat beside a pier')]
        for item in items:
            item.extra['tier'] = 'own'
        plan = {'wiki_title': 'Titanic', 'topic': 'The Titanic', 'era': 'April 1912', 'story': True, 'genre': 'fear', 'resolution': 'solved', 'people': []}
        says = ['The women get into a lifeboat.', 'It is cold.', 'It is dark.', 'Nobody talks.', 'It gets light.', 'It is quiet.', 'Then they see another lifeboat.']
        lines = [{'line': say, 'picture': '1912, a lifeboat at sea' if 'lifeboat' in say else '', 'when': 'April 1912'} for say in says]
        with tempfile.TemporaryDirectory() as folder:
            finder = finder_for(items, {item.key: noise_jpeg(number) for number, item in enumerate(items)}, folder, confident=0.3)
            finder._fill_on = False
            found = finder.plan_video(plan, lines)
        self.assertEqual({found[0].licence['title'], found[6].licence['title']}, {'Titanic lifeboat', 'Rescued'})


class TheStorysOtherPages(unittest.TestCase):
    SHIP = ['Animals aboard the Titanic', 'Back to Titanic', 'Cultural legacy of the Titanic', 'First-class facilities of the Titanic', 'Iceberg that sank the Titanic',
            'Lifeboats of the Titanic', 'List of films about the Titanic', 'Raise the Titanic (film)', 'Replica Titanic', 'Saved from the Titanic', 'Search for the Titanic',
            'Secrets of the Titanic', 'Sinking of the Titanic', 'The Sinking of the Titanic (poem)', 'Harold Bride', 'Musicians of the Titanic']

    def test_what_the_script_talks_about_is_read(self):
        lines = [line(0, 'The rooms in first class look like a hotel.'), line(1, 'Other ships warn about ice.', '1912, an iceberg at sea'),
                 line(2, 'The women get into the lifeboats.'), line(3, 'He has a secret, and he is saved.')]
        got = archive.story_pages('Titanic', self.SHIP, lines)
        self.assertEqual(got[0], 'Sinking of the Titanic')   # What happened comes first.
        self.assertEqual(set(got), {'Sinking of the Titanic', 'First-class facilities of the Titanic', 'Iceberg that sank the Titanic', 'Lifeboats of the Titanic', 'Search for the Titanic'})
        self.assertEqual(got[-1], 'Search for the Titanic')
        self.assertEqual(archive.story_pages('RMS Titanic', self.SHIP, lines), got)

    def test_from_what_happened_to_the_thing(self):
        self.assertEqual(archive.story_pages('Sinking of the RMS Lusitania', ['RMS Lusitania', 'Lusitania (disambiguation)', 'Lusitania Medal'], []), ['RMS Lusitania'])

    def test_a_house_and_no_film(self):
        links = ['Lizzie Borden (opera)', 'Lizzie Borden House', 'Lizzie Borden Took an Ax', 'The Legend of Lizzie Borden', 'Monster: The Lizzie Borden Story']
        said = [line(0, 'She finds him in the house.'), line(1, 'He took an ax.')]
        self.assertEqual(archive.story_pages('Lizzie Borden', links, said), ['Lizzie Borden House'])
        self.assertEqual(archive.story_pages('Lizzie Borden', links, [line(1, 'He took an ax.')]), [])
        self.assertEqual(archive.story_pages('Bonnie and Clyde', ['Bonnie & Clyde Garage Apartment', 'A Day in the Life of Bonnie and Clyde'],
                                             [line(0, 'They rent an apartment over a garage.'), line(1, 'One day of their life.')]), ['Bonnie & Clyde Garage Apartment'])

    def test_their_pictures_come_with_the_articles(self):
        class Commons:
            def __init__(self):
                self.read = []

            def article_images(self, article):
                self.read.append(article)
                return [photo(f'{article} photo')] if article != 'Titanic' else [photo('Titanic')]

            def article_links(self, article):
                return TheStorysOtherPages.SHIP
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.commons, finder.report, added = Commons(), {'queries': [], 'errors': []}, []
        finder.down = set()
        with mock.patch.object(archive.ArchiveFinder, '_searching_time', side_effect=[True] + [False] * 40):
            finder._gather_story('Titanic', {'titanic'}, [line(1, 'Other ships warn about ice.', '1912, an iceberg at sea')],
                                 lambda found, source, tier, query: added.append((source, tier, [archive.clean_title(one.title) for one in found])), dict(PLAN))
        self.assertEqual(finder.commons.read, ['Titanic', 'Sinking of the Titanic', 'Iceberg that sank the Titanic', 'Search for the Titanic'])
        self.assertIn('Iceberg that sank the Titanic photo', [title for source, tier, titles in added if (source, tier) == ('article', 'own') for title in titles])


class OffTheCard(unittest.TestCase):
    def test_a_postcard_loses_its_card_and_the_writing_on_it(self):
        rng = np.random.default_rng(5)
        card = np.full((800, 1200, 3), 218, np.uint8)
        card[40:700, 60:1140] = np.clip(rng.normal(90, 22, (660, 1080, 3)), 0, 255)
        card[730:750, 200:420] = 60   # "Jan 8"
        left, top, right, bottom = archive.card_print(Image.fromarray(card))
        self.assertTrue(60 <= left <= 70 and 40 <= top <= 50 and 1130 <= right <= 1140 and 690 <= bottom <= 700)
        self.assertEqual(archive.trim_borders(Image.fromarray(card)).size, (right - left, bottom - top))
        card[:, :60] = 90   # No card on the left: a picture with a light sky and a road.
        self.assertIsNone(archive.card_print(Image.fromarray(card)))


if __name__ == '__main__':
    unittest.main()
