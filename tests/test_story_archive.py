"""The review of the real pictures: scans without their paper border, credits that fit for forty pictures, strangers who never play the
story's people, other places' pictures that are not the story's own, a body that "a rocky shore" cannot vouch for, the slow pace
Wikimedia asks of a caller without a contact, and a stock library's key that never reaches a log. Offline: fakes only."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

import archive  # noqa: E402
from archive import ArchiveFinder, PixabayPhotos, Polite, RateLimited  # noqa: E402
import autopilot  # noqa: E402
from test_real_photos import Looks, PLAN, lines_of, noise, photo  # noqa: E402


class BorderTests(unittest.TestCase):
    def framed(self, paper, box=(40, 30, 40, 50), size=(700, 500)) -> Image.Image:
        inside = noise(4, size)
        whole = Image.new('RGB', (size[0] + box[0] + box[2], size[1] + box[1] + box[3]), paper)
        whole.paste(inside, (box[0], box[1]))
        return whole

    def test_the_paper_round_an_old_print_is_cut_away(self):
        for paper in ((244, 240, 232), (8, 8, 10)):
            made = archive.trim_borders(self.framed(paper))
            self.assertAlmostEqual(made.size[0], 700, delta=8)
            self.assertAlmostEqual(made.size[1], 500, delta=8)
            edge = np.asarray(made.convert('L'))
            self.assertGreater(float(edge[0].std()), 10)  # No paper left on the top row.

    def test_a_print_glued_on_the_page_of_an_album(self):
        page = np.full((760, 1100, 3), 116, np.uint8) + np.random.default_rng(3).integers(-6, 7, (760, 1100, 1)).astype(np.int8).astype(np.uint8)
        album = Image.fromarray(page)
        album.paste(Image.new('RGB', (380, 18), (235, 225, 190)), (640, 0))   # Somebody's typed label at the top.
        inside = np.asarray(noise(4, (700, 500))).copy()
        inside[:, :, :] = inside // 2 + 120
        for turn in (0, 0.8):   # Straight, and a little crooked.
            whole = album.copy()
            print_ = Image.fromarray(inside).rotate(turn, expand=True, fillcolor=(116, 116, 116))
            whole.paste(print_, (190, 120))
            made = archive.trim_borders(whole)
            self.assertTrue(660 <= made.size[0] <= 705 and 455 <= made.size[1] <= 505, (turn, made.size))
        plane = np.full((700, 1000, 3), 150, np.uint8)   # A plane in an even grey sky has one tone all round, and is no print.
        plane[320:380, 200:800] = 40
        picture = Image.fromarray(plane)
        self.assertIs(archive.trim_borders(picture), picture)

    def test_a_sky_or_a_night_is_not_a_border(self):
        snow = np.asarray(noise(6, (800, 600))).copy()
        snow[:90] = 250
        night = np.asarray(noise(7, (800, 600))).copy()
        night[:200] = 5
        for picture in (Image.fromarray(snow), Image.fromarray(night), noise(8, (800, 600)), Image.new('RGB', (800, 600), (250, 250, 250))):
            self.assertIs(archive.trim_borders(picture), picture)

    def test_a_picture_the_lines_name_is_shown_without_it_too(self):
        with tempfile.TemporaryDirectory() as folder:
            finder = ArchiveFinder(cache_dir=Path(folder), http=Polite(fetch=None), sources=[], matcher=None)
            for title, kind, cut in (('Rona Isles crew', 'photo', True), ('Rona Isles log', 'document', False)):
                item = photo(title, tier='', kind=kind)
                path = Path(folder) / f'{kind}.jpg'
                self.framed((245, 245, 245)).save(path)
                shown, info = finder._frame(item, {'picture': Image.open(path), 'path': str(path)}, person=True)
                self.assertEqual(shown != str(path), cut)
                with Image.open(shown) as picture:
                    self.assertEqual(picture.size[0] / picture.size[1] > 1.37, cut)  # The print, never cropped further: a head stays on.


def record(number: int, author: str, licence='CC BY-SA 2.0', needed=True) -> dict:
    return {'title': f'Steps below the lighthouse on the west side, view {number}', 'author': author, 'source': 'Wikimedia Commons',
            'page_id': 24000000 + number, 'file_page': f'https://commons.wikimedia.org/wiki/File:{number}', 'licence': licence,
            'licence_url': 'https://creativecommons.org/licenses/by-sa/2.0/' if needed else '', 'attribution_required': needed, 'source_url': f'u{number}'}


class CreditTests(unittest.TestCase):
    def test_forty_five_pictures_keep_their_credits_in_the_description(self):
        rows = [record(number, f'Photographer Number {number % 14}') for number in range(45)]
        self.assertGreater(len(archive.credits(rows)), 3600)  # One line each: the pinned comment was the only place left for them.
        block, more = archive.credit_parts(rows, limit=3300)
        self.assertLessEqual(len(block), 3300)
        self.assertEqual(more, archive.credits(rows))
        for row in rows:
            self.assertIn(str(row['page_id']), block)  # The page of every one,
            self.assertIn(archive._shorten(row['author'], 28), block)  # ...who took it,
        self.assertIn('CC BY-SA 2.0', block)  # ...its licence, and the licence's own link once.
        self.assertEqual(block.count('https://creativecommons.org/licenses/by-sa/2.0/'), 1)
        self.assertIn('commons.wikimedia.org/?curid=NUMBER', block)

    def test_a_licence_is_never_cut_off(self):
        long = {**record(1, 'x' * 80), 'title': 'T' * 300, 'file_page': 'https://www.loc.gov/item/' + 'a' * 150, 'page_id': None, 'short_page': ''}
        self.assertTrue(archive.credit_line(long).endswith('CC BY-SA 2.0'))
        self.assertIn('a' * 150, archive.credit_line(long))

    def test_claudes_words_give_way_only_when_the_short_form_does_not_fit(self):
        pictures = [{'licence': record(number, f'Photographer Number {number % 14}')} for number in range(45)]
        body = 'A sentence of the description. ' * 60
        block, more, text = autopilot.archive_credits(pictures, None, body, len)
        self.assertEqual(text, body)
        self.assertTrue(block.startswith(archive.COMPACT_HEADER))
        block, more, text = autopilot.archive_credits(pictures, None, 'A sentence of the description. ' * 150, len)
        self.assertTrue(block.startswith(archive.COMPACT_HEADER))
        self.assertLess(len(text) + len(block), autopilot.DESCRIPTION_LIMIT)

    def test_stock_photos_are_no_archive_pictures_and_not_public_domain(self):
        stock = {**record(9, 'someone', archive.PIXABAY_LICENCE, needed=False), 'source': 'Pixabay', 'file_page': 'https://pixabay.com/photos/9/'}
        block, _ = archive.credit_parts([record(1, 'A'), stock], 3000)
        self.assertIn(archive.STOCK_CREDIT, block)
        self.assertNotIn('pixabay.com/photos/9', block)
        self.assertNotIn('public domain', block)
        self.assertEqual(archive.credit_parts([stock], 3000), (archive.STOCK_CREDIT, ''))
        rows = [record(number, 'A') for number in range(8)] + [stock]
        self.assertNotIn('public domain', archive.credit_parts(rows, 700)[0])  # None of the others is.

    def test_the_post_kit_says_when_the_credits_are_only_in_the_comment(self):
        video = {'visuals': autopilot.visuals_of([{'screen': {'archive': 90.0}}]), 'real_pictures': 3}
        said = autopilot.pictures_text({**video, 'seo': {'description': f'D\n{archive.CREDIT_POINTER}', 'credits_in_pinned': True}})
        self.assertIn('ONLY in the pinned comment', said)
        self.assertNotIn('ONLY', autopilot.pictures_text({**video, 'seo': {'description': 'D'}}))

    def test_a_stock_photo_counts_as_stock(self):
        shot = lambda source: {'kind': 'picture', 'start': 0.0, 'end': 4.0, 'file': 'a', 'real': {'licence': {'source': source}}}
        seconds = autopilot.shot_seconds([shot('Pixabay'), shot('Wikimedia Commons')])
        self.assertEqual((seconds['stock'], seconds['archive'], seconds['ai']), (4.0, 4.0, 0.0))
        shown = autopilot.visuals_of([{'screen': seconds, 'real': [{'licence': {'source': 'Pixabay'}}, {'licence': {'source': 'Wikimedia Commons'}}]}])
        self.assertEqual((shown['archive_pictures'], shown['stock_photos'], shown['real_of_pictures']), (1, 1, 1.0))


class StrangerTests(unittest.TestCase):
    """Two keepers of another lighthouse were shown as the missing men."""

    def place(self, candidates, lines, person=True):
        finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=None)
        ready = [(item, {'picture': noise(seed), 'hash': archive.dhash(noise(seed)), 'safety': {'person': person}}) for seed, item in enumerate(candidates)]
        table = np.hstack([np.full((len(candidates), len(lines)), -2.0), np.full((len(candidates), len(lines)), -9.2)])
        got = finder._place(ready, table, lines, {line.index: line for line in lines}, PLAN, [])
        return {index: candidates[row].title for index, (row, _) in got.items()}, finder._refused

    def test_people_only_play_themselves(self):
        strangers, him = photo('Keepers at Skerryvore', year=1900), photo('Thomas Baird at the gate', year=1899)
        on_him, on_wall = lines_of('Tom Baird shut the gate.', 'The wall was white.')
        got, refused = self.place([strangers, him], [on_him, on_wall])
        self.assertEqual(got, {0: him.title})
        self.assertIn('not said to be', refused[strangers.key])

    def test_the_storys_own_group_may_stand_where_a_group_is_told(self):
        crew = photo('Rona Isles keepers', year=1900)
        line = lines_of('The three men had their supper.')[0]
        self.assertEqual(self.place([crew], [line])[0], {0: crew.title})
        self.assertEqual(self.place([crew], lines_of('The lamp was clean.'))[0], {})

    def test_an_empty_place_is_as_free_as_before(self):
        self.assertEqual(len(self.place([photo('Rona Isles landing')], lines_of('The lamp was clean.'), person=False)[0]), 1)


class OwnPictureTests(unittest.TestCase):
    def test_an_articles_pictures_of_other_places_are_not_the_storys_own(self):
        own, other, passing = photo('Rona Isles from the sea', tier=''), photo('Skerryvore by the same engineer', tier=''), \
            photo('Relief of the west light', tier='', description='Built by the engineer of the Rona Isles lighthouse')

        class Commons:
            article_images = staticmethod(lambda article: [own, other, passing])
            linked_categories = staticmethod(lambda article: [])
        finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=None)
        finder.commons, finder._safe_call = Commons(), lambda what, call, *args, **options: call(*args)
        finder._list = lambda *args, **options: []
        tiers = {}
        with mock.patch.object(ArchiveFinder, '_searching_time', lambda self: True):
            finder._gather_story('Rona Isles Lighthouse', {'rona'}, [], lambda found, via, tier, name: tiers.update({item.title: tier for item in found}), PLAN)
        self.assertEqual(tiers, {own.title: 'own', other.title: '', passing.title: ''})

    def test_a_description_that_names_the_story_does_not_make_a_lighthouse_its_own(self):
        other = photo('Butt of Lewis Lighthouse', tier='neighbour', description='Much like the Rona Isles light')
        self.assertIn('another lighthouse', archive.other_landmark(other, PLAN))

    def test_a_named_places_lighthouse_is_dropped_by_its_looks_too(self):
        finder = ArchiveFinder(cache_dir=Path(tempfile.gettempdir()) / 'none', http=Polite(fetch=None), sources=[], matcher=Looks(landmark=5.0))
        named, own = photo('View over the bay', tier='named'), photo('Rona Isles at dusk')
        ready = [(item, {'picture': noise(seed)}) for seed, item in enumerate((named, own))]
        self.assertEqual([item.title for item, _ in finder._not_another(ready, PLAN)], [own.title])


class SafetyTests(unittest.TestCase):
    """The measured case: somebody lies on a rocky shore; no safe label fits, "a rocky shore" fits very well."""

    def scores(self, somebody: bool):
        class Scored:
            def logits(self, crops, labels):
                value = {**dict.fromkeys(archive.UNSAFE_LABELS, -6.22), **dict.fromkeys(archive.SAFE_LABELS, -5.97), **dict.fromkeys(archive.SCENE_LABELS, -1.70),
                         **dict.fromkeys(archive.PERSON_LABELS, -5.0 if somebody else -14.0), **dict.fromkeys(archive.NO_PERSON_LABELS, -7.0),
                         archive.LYING_LABEL: -4.0, archive.CLOTHED_LABEL: -9.0}
                return np.array([[value[label] for label in labels] for _ in crops])
        return archive.content_safety(Scored(), noise(1, (400, 300)))

    def test_an_empty_scenes_label_does_not_vouch_for_somebody(self):
        found = self.scores(True)
        self.assertEqual((found['safe'], found['person']), (False, True))
        self.assertTrue(self.scores(False)['safe'])

    def test_older_checks_are_made_again(self):
        self.assertEqual(self.scores(True)['version'], archive.SAFETY_VERSION)
        self.assertGreaterEqual(archive.SAFETY_VERSION, 4)


class PolitenessTests(unittest.TestCase):
    def finder(self, contact):
        with tempfile.TemporaryDirectory() as folder, mock.patch('topicbank.wiki_contact', return_value=contact):
            return ArchiveFinder(cache_dir=Path(folder), sources=[], matcher=None).http

    def test_without_a_link_wikimedia_is_asked_slowly_and_nothing_is_said_about_the_owner(self):
        for contact in ('', 'someone@example.org', 'https://someone@example.org'):
            http = self.finder(contact)
            self.assertEqual((http._gap('commons.wikimedia.org'), http._gap('en.wikipedia.org')), (6.5, 6.5))
            self.assertEqual(http.user_agent, archive.USER_AGENT)

    def test_a_link_the_owner_put_there_allows_the_shorter_gap(self):
        http = self.finder('https://example.org/channel')
        self.assertEqual(http._gap('commons.wikimedia.org'), archive.CONTACT_GAP)
        self.assertIn('https://example.org/channel', http.user_agent)
        self.assertEqual(http._gap('upload.wikimedia.org'), archive.HOST_GAPS['upload.wikimedia.org'])  # The picture servers keep theirs.


class KeyTests(unittest.TestCase):
    def test_no_error_ever_holds_the_stock_librarys_key(self):
        class Broken:
            def __init__(self, error):
                self.error = error

            def get(self, url, **options):
                raise self.error(f'Failed to parse: {url}')
        for error in (ValueError, UnicodeError, RuntimeError, OSError):
            with self.assertRaises(OSError) as caught:
                PixabayPhotos(Broken(error), 'SECRETKEY').search('oil lamp')
            self.assertNotIn('SECRETKEY', str(caught.exception))
            self.assertTrue(caught.exception.__suppress_context__)
        with self.assertRaises(RateLimited):  # A refusal still ends the library for the video.
            PixabayPhotos(Broken(RateLimited), 'SECRETKEY').search('oil lamp')


if __name__ == '__main__':
    unittest.main()
