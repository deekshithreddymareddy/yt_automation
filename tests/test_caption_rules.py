"""caption_rules: which spoken words are shown larger, and how a [pause] mark leaves the shown text."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from caption_rules import caption_text, important_word  # noqa: E402


class ImportantWordTests(unittest.TestCase):
    def all_are(self, expected: bool, words):
        for word in words:
            with self.subTest(word=word):
                self.assertIs(important_word(word), expected)

    def test_strong_words_numbers_names_and_capitals_are(self):
        self.all_are(True, ['secret', 'Never', 'MILLION', '3am', '1900', 'Flannan', 'NASA', 'అద్భుతం', 'करोड़'])

    def test_ordinary_words_are_not(self):
        self.all_are(False, ['the', 'and', 'a', 'I', 'it', 'keepers', 'island', 'చెప్పండి', ''])

    def test_the_marks_of_a_typewriter_do_not_hide_a_word(self):
        self.all_are(True, ['secret.', 'never!', '"best"', '(NASA)', "'never'", 'million,', 'worst?', '[huge]'])

    def test_the_marks_of_a_printed_script_do_not_hide_it_either(self):
        # A script written by Claude has curly quotes, real dashes and the one-sign ellipsis.
        self.all_are(True, ['\u201csecret\u201d', 'secret\u2026', 'never\u2014', '\u2018never\u2019', 'best\u2013', '\u00abhuge\u00bb'])
        self.all_are(False, ['\u201cthe\u201d', 'and\u2026', '\u2014', '\u2026'])

    def test_a_space_around_a_word_does_not_hide_it(self):
        # A transcript keeps the space in front of each word.
        self.all_are(True, [' secret', ' Flannan', ' 1900 ', ' NASA,'])
        self.all_are(False, [' the', ' years,'])

    def test_a_name_with_an_accent_counts_like_one_without(self):
        self.all_are(True, ['Jose', 'Jos\u00e9', '\u00c5lesund', '\u00c9mile', 'Z\u00fcrich'])

    def test_a_short_or_mixed_word_is_not_taken_for_a_name(self):
        self.all_are(False, ['It', 'He', 'iPhone', 'don\u2019t', "it's"])


class CaptionTextTests(unittest.TestCase):
    def test_a_pause_mark_is_never_shown(self):
        self.assertEqual(caption_text('He opened the door. [pause] Nobody was there.'), 'He opened the door. Nobody was there.')
        self.assertEqual(caption_text('And then [PAUSE...] it stopped.'), 'And then it stopped.')
        self.assertEqual(caption_text('[pause] Three men.'), 'Three men.')
        self.assertEqual(caption_text('Gone. [ pause ]'), 'Gone.')

    def test_text_without_a_mark_comes_back_exactly(self):
        for text in ('Three men vanished.', '  two  spaces  kept  ', 'He paused [for a while].', ''):
            self.assertEqual(caption_text(text), text)


if __name__ == '__main__':
    unittest.main()
