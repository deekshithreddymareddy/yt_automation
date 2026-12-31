"""What the free test video of 30 December 2026 got wrong: an almost empty dune for 16.7 seconds in one of the story's biggest scenes, four cuts in the
middle of a word, and a man's face that came at his surname, half a second after his first name."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_picture_time import said, shot  # noqa: E402
from youtuber import cutplan, editcheck, pictures  # noqa: E402


def dune(things: bool = False) -> np.ndarray:
    """Sand under a sky, one a little lighter than the other; with things, forty dark rocks on it."""
    made = np.full((900, 1600, 3), 170, np.uint8)
    made[380:] = 158
    made = cv2.GaussianBlur(made, (0, 0), 9)
    for number in range(40 if things else 0):
        at = (80 + number % 10 * 160, 480 + number // 10 * 110)
        cv2.rectangle(made, at, (at[0] + 60, at[1] + 40), (40, 40, 40), -1)
    return made


class AnEmptyPhotoIsOnlyForAMoment(unittest.TestCase):
    LINES = [{'text': "Then it's Friday.", 'start': 0.0, 'end': 2.6}, {'text': "They've been on their feet since Monday.", 'start': 3.0, 'end': 11.8},
             {'text': "And on Friday, five of them can't go on.", 'start': 12.2, 'end': 16.6}]
    MARKS = [{'scene': 5, 'where': 'the sand sea', 'big': True, 'opens': not number} for number in range(3)]

    def shown(self, bare, *, first=None, count=3) -> list[tuple]:
        files = ['dune.jpg', 'men.jpg', 'crew.jpg'][:count] + [None] * (3 - count)
        reals = {number: {'kind': 'photo', 'file': file, 'tier': 'place'} for number, file in enumerate(files) if file}
        reals[0].update(first or {})
        return [(row['file'], round(row['end'] - row['start'], 1)) for row in
                cutplan.story_shots(self.LINES, files, self.MARKS, reals=reals, duration=16.7, offset=300.0, state={}, bare=bare)]

    def test_the_next_photo_comes_as_soon_as_its_sentence_does(self):
        # "Then it's Friday" lasts under three seconds, and its picture was held for all three sentences because a biggest scene keeps its pictures.
        for bare in (None, lambda file: file == 'dune.jpg'):
            self.assertEqual(self.shown(bare), [('dune.jpg', 2.9), ('men.jpg', 9.2), ('crew.jpg', 4.6)])

    def test_an_empty_one_leaves_where_a_full_one_stays(self):
        lines = [{'text': 'One.', 'start': 0.0, 'end': 4.4}, {'text': 'Two.', 'start': 4.8, 'end': 8.0}]
        files, reals = ['dune.jpg', 'men.jpg'], {number: {'kind': 'photo', 'file': file, 'tier': 'place'} for number, file in enumerate(('dune.jpg', 'men.jpg'))}
        shown = lambda bare: [row['file'] for row in cutplan.story_shots(lines, files, self.MARKS[:2], reals=reals, duration=8.2, offset=300.0, state={}, bare=bare)]  # noqa: E731
        self.assertEqual(shown(None), ['dune.jpg'])
        self.assertEqual(shown(lambda file: file == 'dune.jpg'), ['dune.jpg', 'men.jpg'])

    def test_the_storys_own_thing_is_never_called_empty(self):
        self.assertEqual(self.shown(lambda file: file == 'dune.jpg', first={'tier': 'own'}), self.shown(None, first={'tier': 'own'}))
        self.assertEqual(self.shown(lambda file: file == 'dune.jpg', first={'is_person': True}), self.shown(None, first={'is_person': True}))

    def test_without_another_picture_it_stays(self):
        self.assertEqual(self.shown(lambda file: True, count=1), [('dune.jpg', 16.7)])

    def test_what_empty_looks_like(self):
        self.assertLess(pictures.seen_in(dune()), pictures.BARE)
        self.assertGreater(pictures.seen_in(dune(things=True)), 2 * pictures.BARE)
        self.assertEqual(pictures.seen_in(np.full((900, 600, 3), 90, np.uint8)), 1.0)   # A tall picture stands whole on the screen.
        self.assertFalse(pictures.bare('no such file.jpg'))


class CutsFallBetweenWords(unittest.TestCase):
    WORDS = said('and that is when the light goes out for good', 0.0)   # A word every half second, 0.4 long.

    def cut(self, at, one=None, two=None, held=()):
        first, second = shot(0.0, at, 0, **(one or {})), shot(at, 5.0, 1, **(two or {}))
        shots = cutplan.between_words([first, second], self.WORDS, held=held)
        self.assertEqual(shots[0]['end'], shots[1]['start'])
        return shots[1]['start']

    def test_a_cut_inside_a_word_moves_to_the_nearest_gap(self):
        self.assertAlmostEqual(self.cut(2.1), 1.95, delta=.04)
        self.assertAlmostEqual(self.cut(2.3), 2.45, delta=.04)
        self.assertEqual(self.cut(2.45), 2.45)   # Between two words already.

    def test_a_film_is_never_asked_for_more_than_it_has(self):
        film = {'kind': 'clip', 'skip': 0.5, 'stock': {'duration': 2.9}}   # 2.3 seconds of it can be shown.
        self.assertAlmostEqual(self.cut(2.3, one=film), 1.95, delta=.04)
        self.assertAlmostEqual(self.cut(2.1, two={'kind': 'clip', 'skip': 0.0, 'stock': {'duration': 2.9}}), 2.45, delta=.04)

    def test_no_flash_and_no_cut_in_a_silence(self):
        self.assertEqual(self.cut(2.2, held=[(1.9, 2.0), (2.4, 2.5)]), 2.2)
        self.assertAlmostEqual(self.cut(1.3), 1.45, delta=.04)
        self.assertGreaterEqual(self.cut(1.2), 1.1)

    def test_the_measure_agrees(self):
        shots = [shot(0.0, 2.2, 0), shot(2.2, 5.0, 1)]
        count = lambda rows: cutplan.measure(rows, [0.0], words=self.WORDS)['cuts_inside_a_word']  # noqa: E731
        self.assertEqual((count(shots), count(cutplan.between_words(shots, self.WORDS))), (1, 0))


class NothingIsCalledARepeatThatIsNone(unittest.TestCase):
    def test_a_photo_comes_back_after_its_film_on_purpose(self):
        words, lines = said('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen', 0.0), [{'text': 'x', 'start': 0.0, 'end': 8.9}]
        shots = cutplan.film_openings([shot(0.0, 13.0, 0, real={'kind': 'photo'})], {0: {'file': 'film.mp4', 'duration': 6.0, 'skip': 0.5}}, lines, words)
        self.assertEqual([row['kind'] for row in shots], ['picture', 'clip', 'picture'])
        self.assertTrue(shots[2]['callback'])
        self.assertNotIn('callback', shots[0])

    def test_captions_do_not_flash_by(self):
        from youtuber import editstyle, screen_text
        text = "So they turn around and start back for Libya, and now there's no formation anymore."
        at, words = 88.12, []
        for word, long in zip(text.split(), (.12, .13, .24, .27, .3, .29, .29, .24, .27, .3, .3, .3, .2, .5, .5)):
            words.append({'word': word, 'start': round(at, 2), 'end': round(at + long, 2)})
            at += long
        cues = screen_text.tidy_cues([{'start': words[0]['start'], 'end': words[-1]['end'], 'text': text}], editstyle.load('fear'), words=words)
        self.assertGreaterEqual(min(cue['end'] - cue['start'] for cue in cues), 0.825, cues)   # "So they turn around" was there for 0.76 s.


class NoSliverBeforeTheFirstFace(unittest.TestCase):
    """The free test video of 30 December 2026, 09:06: the night sky for 1.2 seconds and then the crew at "John Woravka", sky again after it."""
    def cut(self, text, real, end=9.0):
        return cutplan.faces_on_names([shot(0.0, end, 0, real=real)], said(text, 0.0), reals={0: real}, lines=[{'text': 'x', 'start': 0.0, 'end': end - 0.1}])

    def test_who_is_named_within_two_seconds_is_there_from_the_first_word(self):
        crew = {'file': 'crew.jpg', 'said': 'woravka', 'who': 'John S. Woravka', 'is_person': True, 'kind': 'photo'}
        cut = self.cut("Who's missing is John Woravka, a second lieutenant, the bombardier, and he just is not there at all with them",
                       {'kind': 'photo', 'file': 'sky.jpg', 'is_person': False, 'faces': [crew]}, 10.0)
        self.assertEqual([(row['file'], row['start']) for row in cut[:1]], [('crew.jpg', 0.0)])
        self.assertEqual([row['file'] for row in cut], ['crew.jpg', '0.jpg'])   # Then the line's own picture, once.
        self.assertTrue(all(row['end'] - row['start'] >= cutplan.FACE_LEAD for row in cut), cut)

    def test_a_later_name_keeps_what_stood_there(self):
        toner = {'file': 'toner.jpg', 'said': 'toner', 'who': 'Robert F. Toner', 'is_person': True, 'kind': 'portrait'}
        cut = self.cut('There is a second lieutenant, Robert Toner, and he has got a diary on him now', {'file': 'crew.jpg', 'is_person': True, 'faces': [toner]}, 8.0)
        self.assertEqual([row['file'] for row in cut[:2]], ['0.jpg', 'toner.jpg'])

    def test_not_cut_to_the_photo_that_stood_there_until_now(self):
        crew = {'file': 'crew.jpg', 'said': 'woravka', 'who': 'John S. Woravka', 'is_person': True, 'kind': 'photo'}
        nine, sky = {'kind': 'photo', 'file': 'crew.jpg', 'is_person': True}, {'kind': 'photo', 'file': 'sky.jpg', 'is_person': False, 'faces': [crew]}
        words = said('Until there are eight of them there together now.', 0.0) + said("Who's missing is John Woravka, a second lieutenant, the bombardier, and he just is not there", 5.0)
        cut = cutplan.faces_on_names([shot(0.0, 5.0, 0, real=nine), shot(5.0, 13.0, 1, real=sky)], words, reals={0: nine, 1: sky},
                                     lines=[{'text': 'x', 'start': 0.0, 'end': 4.9}, {'text': 'y', 'start': 5.0, 'end': 12.9}])
        self.assertEqual([(row['file'], row['start'], row['end']) for row in cut], [('0.jpg', 0.0, 5.0), ('1.jpg', 5.0, 13.0)])

    def test_not_the_second_man_under_the_first_ones_name(self):
        faces = [{'file': 'crew.jpg', 'said': 'hatton', 'who': 'William J. Hatton'}, {'file': 'toner.jpg', 'said': 'toner', 'who': 'Robert F. Toner'}]
        cut = self.cut("That's Hatton and Toner, and then the navigator of the crew they call Dp", {'kind': 'photo', 'file': 'crew.jpg', 'is_person': True, 'faces': faces}, 7.0)
        his = next(row for row in cut if row['file'] == 'toner.jpg')
        self.assertGreater(his['start'], 1.0)


class HisFaceComesWithHisFirstName(unittest.TestCase):
    def test_at_robert_not_at_toner(self):
        words = said('There is a second lieutenant, Robert Toner, and he has got a diary on him now', 0.0)
        face = {'file': 'toner.jpg', 'said': 'toner', 'who': 'Robert F. Toner', 'is_person': True, 'kind': 'portrait'}
        cut = cutplan.faces_on_names([shot(0.0, 8.0, 0, real={'file': 'crew.jpg', 'is_person': True, 'faces': [face]})], words)
        self.assertEqual(cut[1]['file'], 'toner.jpg')
        self.assertAlmostEqual(cut[1]['start'], 2.45, delta=.04)

    def test_another_robert_before_a_comma_is_not_him(self):
        words = said('Then he looks at Robert, Toner looks away and says nothing more to him', 0.0)
        face = {'file': 'toner.jpg', 'said': 'toner', 'who': 'Robert F. Toner', 'is_person': True, 'kind': 'portrait'}
        cut = cutplan.faces_on_names([shot(0.0, 7.0, 0, real={'file': 'crew.jpg', 'is_person': True, 'faces': [face]})], words)
        self.assertAlmostEqual(cut[1]['start'], 2.45, delta=.04)

    def test_a_name_under_his_own_face_may_be_read_before_it_is_said(self):
        words = said('and the radio operator of the crew Robert LaMotte', 0.0)

        def off(label_at, cut_at):
            notes = editcheck.Notes()
            editcheck._labels(notes, [{'start': cut_at, 'end': 9.0, 'kind': 'archive'}], [{'text': 'ROBERT E. LAMOTTE', 'start': label_at, 'end': 5.0}], [], words, {}, {})
            return notes.value['labels_outside_in_time_tolerance']
        self.assertEqual(off(2.1, 2.0), 0)
        self.assertEqual(off(2.1, 0.0), 1)   # Over a picture that was there already it is early.
        self.assertEqual(off(0.3, 0.2), 1)   # Three seconds early is early.


if __name__ == '__main__':
    unittest.main()
