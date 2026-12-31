"""A line about a thing gets the real photo of that thing when the shelf has one (30 December 2026): a pair of flight boots and a canteen were painted while real
ones lay on this computer, because their lines already had a photo, of empty sand. Offline: no network, no graphics card, no Claude."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive  # noqa: E402
from tests.test_machine_story import line  # noqa: E402
from tests.test_things_first import BOOTS, DUNES  # noqa: E402

CANTEEN = 'April 1943, Libyan Desert, one dented army canteen standing on sand, long shadow, low morning sun'
SAYS = {5: "At one spot there's a pair of flight boots set down close together.", 8: "What they've got for water is one canteen, half full, for eight men."}


class Looks:
    """Every photo of a line is empty sand; a picture of the shelf fits the thing whose number is its red."""
    def logits(self, pictures, texts):
        if texts[0] == archive.EMPTY_LABEL:
            return np.array([[-3.0, -15.0]] * len(pictures))
        return np.array([[1.0 if 'boots' in text and picture.getpixel((0, 0))[0] == 201 or 'canteen' in text and picture.getpixel((0, 0))[0] == 202 else -9.0
                          for text in texts] for picture in pictures])


def shelf_photo(name: str, red: int, things: list[str]):
    candidate = archive.Candidate(source='commons', key=name, title=f'File:{name}.jpg', page_url=f'https://commons.wikimedia.org/wiki/File:{name}.jpg',
                                  file_url=f'https://upload.wikimedia.org/{name}.jpg',
                                  fetch_url=f'https://upload.wikimedia.org/{name}.jpg', width=1280, height=960, licence='CC BY-SA 4.0')
    candidate.extra.update(tier='stock', kind='photo', things=things, seen=True, when_said=True)
    return candidate, Image.new('RGB', (64, 40), (red, 0, 0))


class TheThingItself(unittest.TestCase):
    def run_it(self, shelf, hashes=None, person=False, stock=True, says=SAYS):
        pictures = [DUNES] * 5 + [BOOTS] + [DUNES] * 2 + [CANTEEN] + [DUNES] * 12
        lines = [line(says.get(number, f'This is what they say here, number {number}.'), picture, index=number) for number, picture in enumerate(pictures)]
        finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
        finder.report, finder._refused, finder._plan = {'errors': []}, {row[0].key: 'no open line\'s best look (its preview)' for row in shelf}, {'era': '1943', 'region': 'Libya'}
        finder.stock = object() if stock else None
        finder._looked = {row[0].key: row for row in shelf}
        hashes = hashes or {row[0].key: 0xF0F0F0F0F0F0F0F0 ^ (0xFFFF << 16 * place) for place, row in enumerate(shelf)}
        finder.check = lambda candidate: {'picture': None, 'path': f'{candidate.key}.jpg', 'hash': hashes[candidate.key], 'grayscale': False, 'safety': {'person': person}}
        finder._cached = lambda candidate: True
        finder._frame = lambda candidate, got, person=False: (got['path'], {'from_size': [64, 40], 'cropped': False, 'upscaled': False, 'enlarged': 1.0})
        finder._facts = lambda *_: {}
        with mock.patch.object(archive.ArchiveFinder, 'matcher', Looks()), tempfile.TemporaryDirectory() as folder:
            chosen, uses = {}, []
            for number in range(len(lines)):
                path = Path(folder) / f'{number}.png'
                Image.new('RGB', (64, 40), (number, 0, 0)).save(path)
                chosen[number] = archive.Match(number, str(path), 'photo', False, False, False, {}, 0.5, {'fill': True}, '')
                uses.append([number, 1, [chosen[number]]])
            notes = {}
            finder._things_first(lines, chosen, uses, notes, [1943])
        return chosen, uses, notes, finder

    def test_boots_and_a_canteen_get_their_own_photos(self):
        chosen, uses, _, finder = self.run_it([shelf_photo('Boots', 201, ['flight boots']), shelf_photo('Canteen', 202, ['army canteen', 'canteen'])])
        self.assertEqual((chosen[5].path, chosen[8].path), ('Boots.jpg', 'Canteen.jpg'))
        self.assertEqual(finder.report['the_things'], [5, 8])
        self.assertEqual(finder.report['things_first'], [])
        self.assertEqual(finder._refused, {})          # They are shown: the report does not call them refused.
        self.assertEqual(len(uses), 21)
        self.assertTrue(all(any(kept is match for entry in uses for kept in entry[2]) for match in chosen.values()))

    def test_what_the_shelf_does_not_have_is_painted(self):
        chosen, _, notes, finder = self.run_it([shelf_photo('Boots', 201, ['flight boots'])])
        self.assertEqual(chosen[5].path, 'Boots.jpg')
        self.assertNotIn(8, chosen)
        self.assertIn('canteen', notes[8])
        self.assertEqual(finder.report['things_first'], [8])

    def test_another_thing_is_never_taken(self):
        self.assertEqual(self.run_it([shelf_photo('Jug', 90, ['jug'])])[3].report['things_first'], [5, 8])            # It looks like neither.
        self.assertEqual(self.run_it([shelf_photo('Wallet', 201, ['wallet'])])[3].report['things_first'], [5, 8])     # Its words say what it is.

    def test_nobody_is_in_it_and_the_video_does_not_show_it_already(self):
        boots = shelf_photo('Boots', 201, ['flight boots'])
        self.assertNotIn(5, self.run_it([boots], person=True)[0])
        self.assertNotIn(5, self.run_it([boots], hashes={'Boots': 3})[0])

    def test_without_a_library_everything_is_as_before(self):
        self.assertEqual(self.run_it([shelf_photo('Boots', 201, ['flight boots'])], stock=False)[3].report['things_first'], [5, 8])

    def test_a_second_look_changes_nothing(self):
        chosen, uses, notes, finder = self.run_it([shelf_photo('Boots', 201, ['flight boots']), shelf_photo('Canteen', 202, ['canteen'])])
        with mock.patch.object(archive.ArchiveFinder, 'matcher', Looks()):
            self.assertEqual(finder._the_things([], chosen, uses, [1943]), [])
        self.assertEqual(chosen[5].path, 'Boots.jpg')

    def test_a_shelf_that_breaks_costs_nothing(self):
        with mock.patch.object(archive.ArchiveFinder, '_cached', side_effect=OSError('the disk'), create=True):
            finder = archive.ArchiveFinder.__new__(archive.ArchiveFinder)
            finder.report, finder.stock, finder._plan, finder._looked = {'errors': []}, object(), {}, {'Boots': shelf_photo('Boots', 201, ['flight boots'])}
            rows = [(2, -9, -5, line(SAYS[5], BOOTS, index=5), 'flight boots')]
            self.assertEqual(finder._the_things(rows, {}, [], [1943]), rows)
        self.assertIn('the things: OSError', finder.report['errors'][0])


if __name__ == '__main__':
    unittest.main()
