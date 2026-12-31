"""Small archive photos made larger (hdphotos.py): which ones may be, and that nothing ever gets worse or lost."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import autopilot
import hdphotos


class Photos(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def photo(self, name, width=640, height=480, grey=False, **record):
        noise = np.random.default_rng(1).integers(40, 200, (height // 16, width // 16, 1 if grey else 3), np.uint8)
        picture = Image.fromarray(np.repeat(noise, 3, 2) if grey else noise).resize((width, height), Image.BICUBIC)
        picture.save(self.root / name)
        return {'file': str(self.root / name), 'kind': 'photo', **record}

    def test_only_small_photos_of_places_and_things(self):
        small, wide = self.photo('small.jpg'), self.photo('wide.jpg', 1920, 1080)
        others = [self.photo(f'{kind}.jpg', kind=kind) for kind in hdphotos.LEAVE]
        others += [self.photo('victim.jpg', victim=True), self.photo('person.jpg', is_person=True), self.photo('tiny.jpg', 160, 120)]
        rows = [small, small, wide, *others, {'file': str(self.root / 'gone.jpg'), 'kind': 'photo'}]
        self.assertEqual(hdphotos.wanted(rows, autopilot.picture_size), [Path(small['file'])])

    def test_a_photo_with_a_face_in_it_is_left_alone(self):
        rows = [self.photo('street.jpg'), self.photo('keeper.jpg')]
        self.assertEqual(hdphotos.wanted(rows, autopilot.picture_size, lambda path: path.name == 'keeper.jpg'), [Path(rows[0]['file'])])

    def test_only_what_is_shown_is_made(self):
        reals = {0: self.photo('a.jpg'), 1: self.photo('b.jpg')}
        with patch.object(hdphotos, 'ready', lambda: True), patch.object(hdphotos, 'enlarge') as enlarge:
            autopilot.AutopilotService._enlarge_photos(reals, [{'kind': 'picture', 'file': reals[1]['file']}], 1)
            enlarge.assert_called_once_with([Path(reals[1]['file'])])
            autopilot.AutopilotService._enlarge_photos(None, None, 1)
            autopilot.AutopilotService._enlarge_photos({}, [], 1)
            enlarge.assert_called_once()

    def test_a_failure_leaves_the_photo_as_it_was(self):
        row = self.photo('a.jpg')
        before = Path(row['file']).read_bytes()
        with patch.object(hdphotos, 'ready', lambda: True), patch.object(hdphotos, 'PYTHON', self.root / 'no-python.exe'), self.assertLogs(hdphotos.log, 'WARNING'):
            self.assertEqual(hdphotos.enlarge([Path(row['file'])]), 0)
        self.assertEqual(Path(row['file']).read_bytes(), before)

    @unittest.skipUnless(hdphotos.ready(), 'the enlarger is not installed')
    def test_a_real_one_is_larger_and_the_same_picture(self):
        rows = [self.photo('colour.jpg', 320, 240), self.photo('grey.png', 480, 360, grey=True)]
        small = [Image.open(row['file']).convert('RGB').copy() for row in rows]
        broken = self.root / 'broken.jpg'
        broken.write_bytes(b'not a picture')
        with self.assertLogs(hdphotos.log, 'WARNING'):
            self.assertEqual(hdphotos.enlarge([broken, *(Path(row['file']) for row in rows)]), 2)
        self.assertEqual([autopilot.picture_size(row['file']) for row in rows], [(1280, 960), (1920, 1440)])
        for row, before in zip(rows, small):
            after = np.asarray(Image.open(row['file']).convert('RGB').resize(before.size, Image.LANCZOS)).astype(int)
            self.assertLess(np.abs(after - np.asarray(before)).mean(), 5)
        grey = np.asarray(Image.open(rows[1]['file']).convert('RGB')).astype(int)
        self.assertEqual(int((grey.max(2) - grey.min(2)).max()), 0)
        self.assertEqual(broken.read_bytes(), b'not a picture')
        self.assertFalse(list(self.root.glob('*.large*')))


if __name__ == '__main__':
    unittest.main()
