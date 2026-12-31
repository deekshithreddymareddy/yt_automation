"""A told story's edit: a name over a real face, a few seconds of old film where a long sentence begins, a small portrait as a print."""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mixer  # noqa: E402
from autopilot import AutopilotService, Pictures, real_record  # noqa: E402
from youtuber import cutplan, edit_run  # noqa: E402

LINES = [{'text': 'one', 'start': 0.0, 'end': 9.0}, {'text': 'two', 'start': 9.4, 'end': 19.0}]
WORDS = [{'word': 'w', 'start': at / 2, 'end': at / 2 + .4} for at in range(0, 38)]


def shot(start, end, line, **more):
    return {'kind': 'picture', 'file': f'{line}.jpg', 'start': start, 'end': end, 'line': line, 'move': line, 'part': 0, 'section': 'story', 'corner': False,
            'framing': 1.0, 'burst': False, **more}


def clip(seconds=5.0):
    return {'id': 'f1', 'file': 'film.mp4', 'duration': seconds, 'skip': 0.0, 'real_film': True}


class FilmOpenings(unittest.TestCase):
    def whole(self, before, after):
        self.assertEqual((before[0]['start'], before[-1]['end']), (after[0]['start'], after[-1]['end']))
        for one, two in zip(after, after[1:]):
            self.assertAlmostEqual(one['end'], two['start'])
            self.assertGreater(one['end'], one['start'])

    def test_a_film_opens_a_painted_sentence(self):
        shots = [shot(0.0, 9.3, 0), shot(9.3, 19.0, 1, dissolve=.5)]
        cut = cutplan.film_openings(shots, {1: clip()}, LINES, WORDS)
        self.whole(shots, cut)
        self.assertEqual([row['file'] for row in cut], ['0.jpg', 'film.mp4', '1.jpg'])
        self.assertLessEqual(cut[1]['end'] - cut[1]['start'], 4.91)
        self.assertEqual(cut[1]['dissolve'], .5)
        self.assertNotIn('dissolve', cut[2])

    def test_a_real_photo_comes_first_and_ends_on_the_film(self):
        shots = [shot(0.0, 9.3, 0, real={'file': '0.jpg'}), shot(9.3, 19.0, 1)]
        cut = cutplan.film_openings(shots, {0: clip()}, LINES, WORDS)
        self.whole(shots, cut)
        self.assertEqual([row['file'] for row in cut][:2], ['0.jpg', 'film.mp4'])

    def test_never_a_flash_nor_over_a_silence_or_a_face(self):
        shots = [shot(0.0, 9.3, 0), shot(9.3, 19.0, 1)]
        self.assertEqual(cutplan.film_openings(shots, {1: clip(1.9)}, LINES, WORDS), shots)
        self.assertEqual(cutplan.film_openings(shots, {1: clip()}, LINES, WORDS, held=[(9.0, 11.0)]), shots)
        faces = [shot(0.0, 9.3, 0, real={'file': '0.jpg', 'faces': [{'file': 'a.jpg'}]}), shots[1]]
        self.assertEqual(cutplan.film_openings(faces, {0: clip()}, LINES, WORDS), faces)
        for row in cutplan.film_openings([shot(0.0, 19.0, 0)], {0: clip(), 1: clip()}, LINES, WORDS):
            self.assertGreaterEqual(row['end'] - row['start'], 2.3)

    def test_only_long_sentences_of_a_story_ask_for_one(self):
        long, short = ' '.join(['word'] * 24), 'Four words are short.'
        chapter = {'segments': [{'lines': [long, short, long, long]}]}
        library = types.SimpleNamespace(films=lambda: 'the films')
        with mock.patch.object(AutopilotService, '_find_stock', return_value=({0: clip()}, [])) as asked:
            got = AutopilotService._film_cuts(library, chapter, ['a', 'b', 'c', 'd'], {3: clip()}, {2: {'file': 'x', 'faces': [1]}}, set(), set(), None,
                                              plan={'story': True})
            self.assertEqual(list(got), [0])
            self.assertEqual(asked.call_args.kwargs['only'], {0})
            self.assertLess(asked.call_args.kwargs['most'], 4)
            fault = asked.call_args.kwargs['edit'].fault
            self.assertTrue(fault({}, clip()))  # A telegraph clerk's hands for a sergeant's diary.
            self.assertEqual(fault({}, {**clip(), 'subject': True}), '')
            self.assertEqual(AutopilotService._film_cuts(library, chapter, ['a'] * 4, {}, {}, set(), set(), None, plan={}), {})
        self.assertIn('most', mixer.pick_stock.__kwdefaults__)

    def test_no_paper_of_another_story(self):
        from autopilot import other_paper
        telegraph = {**clip(), 'about': 'archive film, 1946: Telephone and Telegraph'}
        self.assertTrue(other_paper("1960, a small worn diary on the sand", telegraph))
        self.assertFalse(other_paper("1960, a small worn diary on the sand", {**telegraph, 'subject': True}))
        self.assertFalse(other_paper("1912, a telegram on a desk", {**telegraph, 'about': 'archive film, 1946: How a telegram is sent'}))
        self.assertFalse(other_paper("1960, dunes at dusk", telegraph))

    def test_the_films_stay_with_the_pictures(self):
        first = Pictures(['a'])
        first.films = {0: clip()}
        self.assertEqual(Pictures(['a']).carry(first).films, first.films)


class Names(unittest.TestCase):
    def edit(self):
        edit = edit_run.Edit.__new__(edit_run.Edit)
        edit.cuts, edit.style, edit.jobs = {}, None, {'Guy E. Shelley': 'Staff sergeant'}
        return edit

    def test_a_name_comes_once_and_only_over_his_own_photo(self):
        edit = self.edit()
        shots = [shot(0, 3, 0, real={'file': 'crew.jpg'}), shot(3, 6, 0, real={'file': 'a.jpg', 'who': 'Guy E. Shelley'}), shot(6, 9, 1),
                 shot(9, 14, 1, real={'file': 'a.jpg', 'who': 'Guy E. Shelley'}), shot(14, 15.2, 1, real={'file': 'b.jpg', 'who': 'Vernon L. Moore'})]
        rows = edit._story_names(shots)
        self.assertEqual([row['text'] for row in rows], ['GUY E. SHELLEY'])  # Moore's photo is too short to read a name.
        self.assertEqual((rows[0]['name'], rows[0]['job']), ('Guy E. Shelley', 'Staff sergeant'))
        self.assertGreaterEqual(rows[0]['start'], 3)
        self.assertLessEqual(rows[0]['end'], 6)
        self.assertEqual([row['text'] for row in edit._story_names([shot(0, 5, 0, real={'file': 'b.jpg', 'who': 'Vernon L. Moore'})])], ['VERNON L. MOORE'])

    def test_the_name_comes_when_it_is_said(self):
        rows = self.edit()._story_names([shot(10, 18, 0, real={'file': 'a.jpg', 'who': 'Robert F. Toner'})],
                                        [{'word': 'co-pilot,', 'start': 10.4}, {'word': 'Robert', 'start': 12.6}, {'word': "Toner's", 'start': 13.0}])
        self.assertAlmostEqual(rows[0]['start'], 12.75, places=2)

    def test_the_record_keeps_who_it_is(self):
        me = str(Path(__file__).resolve())
        face = {'path': me, 'scores': {'said': 'moore', 'who': 'Vernon L. Moore'}}
        record = real_record({'path': me, 'scores': {}, 'faces': [face]})
        self.assertEqual((record['faces'][0]['said'], record['faces'][0]['who']), ('moore', 'Vernon L. Moore'))


class Prints(unittest.TestCase):
    def test_a_small_portrait_is_a_print_with_a_white_edge(self):
        import random
        import numpy as np
        from youtuber import moves, scene_look
        for size, printed in (((250, 275), True), ((500, 330), True), ((1600, 1100), False)):
            move = moves.story_move(size, 4.0, face=(0.5, 0.4), face_high=0.2, person=True, rng=random.Random(1))
            self.assertEqual(move.get('stage') == 'print', printed, size)
        table = scene_look.as_print(np.full((275, 250, 3), 90, np.uint8))
        self.assertEqual(table.shape[:2], (1080, 1920))
        photo = (table == 90).all(axis=2)
        rows = np.flatnonzero(photo.any(axis=1))
        self.assertLessEqual(rows[-1] - rows[0] + 1, 2.7 * 275 + 2)  # Not blown up to mush.
        self.assertGreater(int((table[:, :, 0] == 206).sum()), 2000)
        self.assertLess(int(table[5, 5].max()), 30)

    def test_a_wide_portrait_leaves_its_label_less_room(self):
        import tempfile
        import cv2
        import numpy as np
        from youtuber import edit_run, scene_look
        move = {'stage': 'print', 'from': [0.5, 0.5, 1.0], 'to': [0.5, 0.5, 0.92]}
        with tempfile.TemporaryDirectory() as folder:
            rooms = []
            for size in ((640, 900), (900, 960)):
                file = Path(folder) / f'{size[0]}.png'
                cv2.imwrite(str(file), np.full((size[1], size[0], 3), 200, np.uint8))
                room = edit_run._label_room({'file': str(file), 'camera': move})['room']
                camera = scene_look.StoryCamera(file, move, 3.0, real={'is_person': True, 'kind': 'portrait'})
                edge = int(np.flatnonzero(camera.frame(2.99)[500].max(axis=1) > 120)[0])
                camera.close()
                self.assertAlmostEqual(room + 112 + 26, edge, delta=6)
                rooms.append(room)
            self.assertGreater(rooms[0], rooms[1])
            self.assertEqual(edit_run._label_room({'file': str(file), 'camera': {'kind': 'push_in'}}), {})

    def shot(self, kind, start, end, file, **more):
        return {'kind': kind, 'start': start, 'end': end, 'file': file, **more}

    def test_a_face_lies_over_the_scene_before_it(self):
        from youtuber import moves
        face = lambda a, b, name: self.shot('photo', a, b, name, real={'is_person': True}, camera={'stage': 'print'})  # noqa: E731
        page = self.shot('photo', 12, 14, 'page.jpg', real={'kind': 'newspaper'}, camera={})
        shots = [face(0, 2, 'first.jpg'), self.shot('clip', 2, 7, 'sky.mp4', skip=1.5, night=True), face(7, 10, 'a.jpg'), face(10, 12, 'b.jpg'),
                 page, face(14, 16, 'c.jpg'), self.shot('photo', 16, 20, 'camp.jpg', real={'kind': 'photo'}, camera={'kind': 'push_in'}), face(20, 22, 'd.jpg')]
        out = moves.grounded(shots)
        sky = {'file': 'sky.mp4', 'at': 4.5, 'night': True}
        self.assertEqual([out[i]['camera'].get('ground') for i in (0, 2, 3, 5, 7)], [sky, sky, sky, sky, {'file': 'camp.jpg'}])
        self.assertNotIn('ground', page['camera'])
        self.assertNotIn('ground', moves.grounded([face(0, 2, 'only.jpg')])[0]['camera'])

    def test_the_scene_behind_a_face_is_soft_and_dark_and_the_face_stays_as_it_is(self):
        import random
        import tempfile
        import cv2
        import numpy as np
        from youtuber import moves, scene_look
        with tempfile.TemporaryDirectory() as folder:
            face, scene = Path(folder) / 'face.png', Path(folder) / 'scene.png'
            cv2.imwrite(str(face), np.full((900, 640, 3), 150, np.uint8))
            stripes = np.zeros((720, 1280, 3), np.uint8)
            stripes[:, 640:] = 255
            cv2.imwrite(str(scene), stripes)
            move = moves.story_move((640, 900), 4.0, face=(0.5, 0.4), face_high=0.5, person=True, rng=random.Random(1))
            real = {'is_person': True, 'kind': 'portrait'}
            plain = scene_look.StoryCamera(face, move, 4.0, real=real)
            over = scene_look.StoryCamera(face, {**move, 'ground': {'file': str(scene)}}, 4.0, real=real)
            a, b = plain.frame(1.0), over.frame(1.0)
            self.assertEqual(b.shape, (1080, 1920, 3))
            np.testing.assert_allclose(a[300:600, 850:1070].astype(int), b[300:600, 850:1070].astype(int), atol=2)
            self.assertLess(b[540, 60:400].mean() + 15, b[540, 1520:1800].mean())  # The scene is there...
            self.assertLess(b[540, 1520:1800].mean(), 90)                         # ...and never brighter than the face.
            for at in (0.0, 3.99):   # The whole print stays clear of the subtitles under it.
                rows = np.flatnonzero((over.frame(at)[:, 960] > 100).all(axis=1))
                self.assertLess(rows[-1], 0.90 * 1080)
            lost = scene_look.StoryCamera(face, {**move, 'ground': {'file': str(Path(folder) / 'gone.png')}}, 4.0, real=real)
            np.testing.assert_array_equal(lost.frame(1.0), a)   # No scene to read: the dark table.
            for camera in (plain, over, lost):
                camera.close()


if __name__ == '__main__':
    unittest.main()
