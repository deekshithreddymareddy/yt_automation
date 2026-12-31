"""Pictures from the books of the time (bookplates.py), without the internet: a small book is made here, page by page."""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive
import bookplates

PLAN = {'wiki_title': 'H. H. Holmes', 'topic': 'H. H. Holmes, 1894 to 1896', 'era': '1894 to 1896', 'region': 'Philadelphia, United States', 'genre': 'fear', 'story': True,
        'people': [{'name': name, 'role': 'subject', 'living': 'no'} for name in ('H. H. Holmes', 'Benjamin Pitezel', 'Alice Pitezel')]}
STORY = 'From where Holmes went the detective went, and the letter of Alice Pitezel was in the possession of Holmes when he came to the house. Where was the letter? Where was Holmes? '
PAGES = ['colour card 12 34', 'THE HOLMES CASE BY A DETECTIVE Philadelphia Publishing Company', STORY * 3, 'ALICE PITKZEL.', STORY * 3, "Wliere Holmes lived", STORY * 3,
         'Fac-Simile of Letter from Alice.', '(Found in Holmes Posession.)', '|| ~ ;;', STORY * 3]
NAMES = ['holmes', 'pitezel']


def a_page(kind: str) -> Image.Image:
    """A yellowed page: with a picture and its caption, with print, with handwriting, or with nothing."""
    page = Image.new('RGB', (1000, 1500), (238, 226, 196))
    draw = ImageDraw.Draw(page)
    if kind == 'picture':
        noise = np.random.default_rng(3).integers(40, 170, (90, 62), dtype=np.uint8)
        page.paste(Image.fromarray(noise).resize((620, 900), Image.BICUBIC).convert('RGB'), (190, 260))
        draw.text((420, 1230), 'ALICE PITEZEL.', fill=(40, 34, 30))
    elif kind == 'print':
        for row in range(120, 1400, 34):
            for column in range(110, 880, 60):
                draw.rectangle((column, row, column + 42, row + 9), fill=(60, 50, 44))
    elif kind == 'letter':
        for row in range(420, 1000, 60):
            draw.line([(150 + step * 12, row + (step % 3) * 9) for step in range(58)], fill=(20, 16, 16), width=6)
    return page


class Library:
    """The Internet Archive, with one book in it."""

    def __init__(self, scandata: bool = True, **book) -> None:
        self.asked: list[str] = []
        self.scandata = scandata
        self.book = {'identifier': 'holmescase00', 'title': 'The Holmes-Pitezel case', 'mediatype': 'texts', 'date': '1896-01-01T00:00:00Z', 'creator': 'Geyer, Frank P., 1853-1918',
                     'collection': ['library_of_congress', 'americana'], 'imagecount': 210, 'downloads': 900, 'possible-copyright-status': 'NOT_IN_COPYRIGHT', **book}
        text, index = '', []
        for page in PAGES:
            index.append([len(text), len(text) + len(page), 0, 0])
            text += page + '\n'
        self.files = {'_hocr_pageindex.json.gz': gzip.compress(json.dumps(index).encode()), '_hocr_searchtext.txt.gz': gzip.compress(text.encode()),
                      '_scandata.xml': ('<book><pageData>' + ''.join(f'<page leafNum="{leaf}"><addToAccessFormats>{"false" if leaf == 0 else "true"}</addToAccessFormats></page>'
                                                                     for leaf in range(len(PAGES))) + '</pageData></book>').encode()}

    def json(self, url, *_, **__):
        self.asked.append(url)
        if 'advancedsearch' in url:
            return {'response': {'docs': [self.book]}}
        return {'metadata': {'imagecount': str(len(PAGES) - 1)}, 'files': [{'name': 'holmescase00' + ending, 'size': str(len(body))} for ending, body in self.files.items()]}

    def get(self, url, **_):
        self.asked.append(url)
        body = next((body for ending, body in self.files.items() if url.endswith(ending)), b'')
        return (500, {}, b'') if url.endswith('_scandata.xml') and not self.scandata else (200, {}, body)


class Captions(unittest.TestCase):
    def test_a_misread_name_is_set_right(self) -> None:
        self.assertEqual(bookplates.caption("Benjamin' F. Pitkzel.", NAMES), 'Benjamin F. Pitezel')
        self.assertEqual(bookplates.caption('ALICE PITEZEL.', NAMES), 'Alice Pitezel')
        self.assertEqual(bookplates.caption('The House OF THE Holmes Family', NAMES), 'The House of the Holmes Family')

    def test_strokes_of_the_pen_and_half_sentences_are_left_out(self) -> None:
        self.assertEqual(bookplates.caption('X Fac-Simile of Letter from Alice', NAMES), 'Fac-Simile of Letter from Alice')
        self.assertEqual(bookplates.caption('of Letter from Jim to Holmes. X', NAMES), 'Letter from Jim to Holmes')

    def test_what_is_no_caption(self) -> None:
        for text in ('could a tale unfold, whose lightest word would harrow up thy soul, freeze thy young blood', 'Copyrighted, JAMES M. PLACE, 1889', 'California San Diego College', 'The New York Public Library Astor Lenox and Tilden Foundations L',
                     'UNDER MILITARY AUTHORITY. 283 the last week. Twelve hoisting engines, carpenters, blacksmiths and others', 'Philadelphia Publishing Company 1896', 'LIST OF ILLUSTRATIONS', 'Entered according to Act of Congress', '|| ~ ;;', '', 'Library of the University'):
            self.assertEqual(bookplates.caption(text, NAMES), '', text)
        self.assertEqual(bookplates.caption('280 GEYER GOES TO PHILADELPHIA. ing in Indianapolis and vicinity, and if not success- ful there, then among the towns', NAMES), '')

    def test_words_are_put_right_from_the_rest_of_the_book(self) -> None:
        from collections import Counter
        said = Counter({'where': 60, 'wliere': 4, 'possession': 9, 'callowhill': 5})
        self.assertEqual(bookplates._set_right('Wliere it was, in his Posession, Akricsted', said), 'Where it was, in his Possession, Akricsted')
        self.assertEqual(bookplates._set_right('CALLOWHILL ST. Kokomo', said), 'CALLOWHILL ST. Kokomo')


class TheCatalogue(unittest.TestCase):
    def test_what_is_asked(self) -> None:
        titanic = {'wiki_title': 'Sinking of the Titanic', 'people': [{'name': 'Edward Smith'}, {'name': 'Thomas Andrews'}]}
        self.assertEqual(bookplates.queries(titanic), ['title:(Titanic)', 'Sinking of the Titanic', 'Smith Andrews', '"Edward Smith"', '"Thomas Andrews"'])
        self.assertEqual(bookplates.queries({'wiki_title': 'Donner Party', 'people': [{'name': 'George Donner'}]}), ['Donner Party', '"George Donner"'])
        self.assertEqual(bookplates.queries(PLAN)[0], 'H H Holmes')   # No title:(Holmes): that is half a library.


class ABook(unittest.TestCase):
    def found(self, library, plan=PLAN, folder=None):
        return bookplates.find(library, plan, folder)

    def test_the_picture_pages_and_their_numbers(self) -> None:
        for scandata in (True, False):   # The list of the pages is sometimes not to be had.
            found, notes = self.found(Library(scandata))
            self.assertEqual([(candidate.title, candidate.fetch_url.split('/')[-1]) for candidate in found],
                             [('Alice Pitezel', 'n2_w1600.jpg'), ('Where Holmes lived', 'n4_w1600.jpg'), ('Fac-Simile of Letter from Alice', 'n6_w1600.jpg'),
                              ('Fac-Simile of Letter from Alice (Found in Holmes Possession.)', 'n7_w1600.jpg')])
            self.assertEqual([candidate.extra.get('kind') for candidate in found], [None, None, 'document', 'document'])
            self.assertIn('1896, 4 pictures', notes[0])

    def test_the_credit_and_the_licence(self) -> None:
        first = self.found(Library())[0][0]
        self.assertEqual((first.year, first.source, first.licence), (1896, 'ia', 'Public domain'))
        self.assertIn('Geyer, Frank P.', first.author)
        self.assertNotIn('1853', first.author)
        self.assertEqual(archive.gate(first), (True, ''))
        first.extra['tier'] = 'own'   # As the search files it.
        self.assertEqual(archive.face_of(first, PLAN), 'alice pitezel')

    def test_the_second_time_nothing_of_the_book_is_asked(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            first = [candidate.title for candidate in self.found(Library(), folder=Path(folder))[0]]
            library = Library()
            self.assertEqual([candidate.title for candidate in self.found(library, folder=Path(folder))[0]], first)
            self.assertTrue(all('advancedsearch' in url for url in library.asked), library.asked)

    def test_a_book_that_may_not_be_used_or_is_about_something_else(self) -> None:
        self.assertEqual(self.found(Library(title='Letters of an Aunt', description=''))[0], [])
        self.assertEqual(self.found(Library(date='1951-01-01T00:00:00Z'))[0], [])

    def test_a_book_about_another_man_of_that_name(self) -> None:
        """Captain Edward Smith of the Titanic: a life of another Edward Smith says Smith on every page, and nobody else of the story."""
        other = {**PLAN, 'people': [{'name': name, 'role': 'subject', 'living': 'no'} for name in ('H. H. Holmes', 'Carrie Fischer', 'Anna Bergstrom')]}
        self.assertEqual(self.found(Library(), other)[0], [])
        self.assertEqual(len(self.found(Library())[0]), 4)

    def test_a_newspaper_is_no_book(self) -> None:
        """The Titanic had three numbers of the Lowell Sun for its books."""
        self.assertEqual(self.found(Library(title='The Holmes Sun Tuesday April 16, 1896'))[0], [])
        self.assertEqual(len(self.found(Library(title='The Holmes case, 1896'))[0]), 4)

    def test_poems_are_no_account_and_the_title_goes_first(self) -> None:
        library = Library()
        books = [{**library.book, 'identifier': name, 'title': title, 'description': about, 'downloads': got} for name, title, about, got in (
            ('a', 'Rogues of the century', 'Holmes, Pitezel and others', 9000), ('b', 'The Holmes case, and other poems', '', 5000), ('c', 'The Holmes-Pitezel case', '', 12))]
        library.json = lambda url, *_, **__: {'response': {'docs': books}}
        self.assertEqual([book.extra['identifier'] for book in bookplates._books(library, PLAN, [1894])], ['c', 'a'])

    def test_a_stamp_is_no_caption(self) -> None:
        with mock.patch.dict(globals(), PAGES=[*PAGES, 'Kiont, Leullsn of Circumpolv Slitign']):
            self.assertEqual(len(self.found(Library())[0]), 4)

    def test_a_story_of_our_time_asks_nothing(self) -> None:
        for era in ('1959', '1700 to 1702'):
            library = Library()
            self.assertEqual(self.found(library, {**PLAN, 'era': era, 'topic': 'A story'}), ([], []))
            self.assertEqual(library.asked, [])


class AnIdea(unittest.TestCase):
    """The books count when the app chooses its next story."""
    IDEA = {'wiki_title': 'H. H. Holmes', 'topic': 'H. H. Holmes kills Benjamin Pitezel and takes his children with him', 'year': 1894}

    def test_how_many_pictures_an_old_case_has(self) -> None:
        self.assertEqual(bookplates.count(Library(), self.IDEA), 4)

    def test_nothing_is_asked_without_a_second_name_or_for_another_time(self) -> None:
        for idea in ({**self.IDEA, 'topic': 'A doctor and his hotel'}, {**self.IDEA, 'year': 1959}, {**self.IDEA, 'year': None}, {}):
            library = Library()
            self.assertEqual(bookplates.count(library, idea), 0)
            self.assertEqual(library.asked, [])


class APage(unittest.TestCase):
    def test_the_picture_is_taken_out_of_the_page(self) -> None:
        width, height = bookplates.crop(a_page('picture')).size
        self.assertTrue(560 <= width <= 625 and 830 <= height <= 905, (width, height))

    def test_a_page_without_a_picture(self) -> None:
        for kind in ('print', 'letter', 'empty'):
            self.assertIsNone(bookplates.crop(a_page(kind)), kind)

    def test_a_letter_keeps_its_page_without_the_empty_paper(self) -> None:
        width, height = bookplates.sheet(a_page('letter')).size
        self.assertTrue(700 <= width <= 1000 and 560 <= height <= 760, (width, height))
        self.assertIsNone(bookplates.sheet(a_page('empty')))


class Cartoons(unittest.TestCase):
    def test_a_newspapers_cartoon_is_no_picture_of_the_story(self) -> None:
        for text in ('- Toledo News-Bee (t Nearer, My God, to Theem', '154 WRECK OF THE TITANIC - St. Louis Globe-Democrat This Tragedy of the Titanic', 'WRECK OF THE TITANIC 315 ^-Cincinnati Post',
                     'A cartoon of the time'):
            self.assertEqual(bookplates.caption(text, ['titanic']), '', text)
        for text in ('LAUNCHING THE S.S. TITANIC', 'Photo Underwood & Underwood, N. Y. HOISTING TITANIC LIFEBOAT FILLED WITH RESCUED ABOARD THE CARPATHIA', 'J. BRUCE ISMAY White Star Line Manager',
                     'The Post Office at Johnstown', 'The World at her feet, Titanic'):
            self.assertTrue(bookplates.caption(text, ['titanic', 'johnstown', 'ismay']), text)


class HowItStands(unittest.TestCase):
    """Wide photos were printed sideways, to fill the page: the Titanic stood on her stern (30 December 2026)."""
    @staticmethod
    def printed(*pictures, caption=True, size=(1600, 2300)):
        """A page with these pictures (left, top, width, height), each dark with a white mark in its upper left corner, and a caption under it."""
        import cv2
        import numpy as np
        rng = np.random.default_rng(4)
        page = np.full((size[1], size[0]), 226, np.uint8)
        for left, top, width, height in pictures:
            page[top:top + height, left:left + width] = rng.integers(40, 130, (height, width))
            page[top + 40:top + 160, left + 40:left + 160] = 250
            if caption:
                cv2.putText(page, 'LAUNCHING THE STEAMSHIP', (left + 60, top + height + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 30, 3)
        return cv2.GaussianBlur(page, (0, 0), 1)

    @staticmethod
    def corner(picture) -> str:
        import numpy as np
        grey = np.asarray(picture.convert('L')).astype(float)
        size = 190
        places = {'upper left': grey[:size, :size], 'upper right': grey[:size, -size:], 'lower left': grey[-size:, :size], 'lower right': grey[-size:, -size:]}
        return max(places, key=lambda name: places[name].mean())

    def test_a_page_printed_sideways_is_turned_upright(self) -> None:
        import numpy as np
        upright = self.printed((200, 300, 1900, 1050), size=(2300, 1600))
        for turns in (0, 1, 3):   # As it is, and turned to either side.
            made = bookplates.crop(Image.fromarray(np.rot90(upright, turns)).convert('RGB'))
            self.assertGreater(made.width, made.height, turns)
            self.assertEqual(self.corner(made), 'upper left', turns)

    def test_an_upright_one_and_one_without_a_caption_stay(self) -> None:
        for caption in (True, False):
            made = bookplates.crop(Image.fromarray(self.printed((250, 250, 1100, 1650), caption=caption)).convert('RGB'))
            self.assertGreater(made.height, made.width)
            self.assertEqual(self.corner(made), 'upper left')

    def test_of_two_pictures_the_upper_one_has_the_first_caption(self) -> None:
        page = self.printed((250, 200, 1100, 800), (250, 1200, 1150, 850))   # An iceberg, and the dining saloon under it.
        page[260:900, 300:1300] = 180
        made = bookplates.crop(Image.fromarray(page).convert('RGB'))
        self.assertLess(made.height, 830)
        self.assertGreater(float(made.convert('L').resize((1, 1)).getpixel((0, 0))), 150)

    def test_a_drawing_that_fills_the_page_with_its_heading_is_none(self) -> None:
        import numpy as np
        page = np.random.default_rng(2).integers(60, 150, (2300, 1600)).astype(np.uint8)
        self.assertIsNone(bookplates.crop(Image.fromarray(page).convert('RGB')))


class InTheSearch(unittest.TestCase):
    def fetched(self, kind: str, page: str):
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.report, finder.downloads_left = {'rejected': [], 'errors': []}, 5
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        finder.cache = archive.Cache(folder.name)
        body = io.BytesIO()
        a_page(page).save(body, 'JPEG', quality=92)
        candidate = archive.Candidate(source='ia', key='k', year=1896, title='Alice Pitezel', page_url='p', file_url='https://archive.org/x.jpg', fetch_url='https://archive.org/x.jpg',
                                      width=1300, height=1700, licence='Public domain', resolved=True, extra={'plate': True, 'kind': kind})
        finder.http = type('Http', (), {'get': lambda *_, **__: (200, {'content-type': 'image/jpeg'}, body.getvalue())})()
        return finder, finder._download(candidate)

    def test_a_page_comes_as_its_picture(self) -> None:
        _, found = self.fetched('', 'picture')
        self.assertLess(found[0].size[0], 640)

    def test_a_page_of_print_is_refused(self) -> None:
        finder, found = self.fetched('', 'print')
        self.assertIsNone(found)
        self.assertIn('without a picture', finder.report['rejected'][0]['reason'])


if __name__ == '__main__':
    unittest.main()
