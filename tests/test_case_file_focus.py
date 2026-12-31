"""Of a long Wikipedia article the case file holds the sections that tell the idea's own story (topicbank.focused_case_file).

30 December 2026: the case file was the first 12,000 characters of the article. For Amelia Earhart that is her childhood: the
script never reached the radio room of the Itasca and told the disappearance in 280 words. Fakes only, no network."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import topicbank  # noqa: E402
from topicbank import CASE_FILE_CHARS, article_units, focus_words, focused_case_file  # noqa: E402

FILL = 'She went to school and then to another school and nothing of the flight is said here. '
LIFE = '\n\n'.join(FILL * 12 for _ in range(9))                      # About 9,000 characters of childhood.
LAST = ('The cutter Itasca waited at Howland Island. Her radio calls were heard on the Itasca, and the radio men could not '
        'make her hear them. ') * 12
ARTICLE = ('Jane Doe was a flyer who was lost in 1937.\n\n\n== Early life ==\n' + LIFE + '\n\n\n== Records ==\n' + LIFE
           + '\n\n\n== World flight ==\nShe set out in 1937.\n\n\n=== Disappearance ===\n' + LAST
           + '\n\n\n== See also ==\nA list of things.\n\n\n== References ==\nBook one.')
IDEA = "Jane Doe's last flight, lost near Howland Island. Tell it through the radio men of the cutter Itasca, who heard her calls."


class TheSectionsOfAnArticle(unittest.TestCase):
    def test_a_section_stands_under_its_chapter_and_the_references_are_left_out(self):
        units = article_units(ARTICLE)
        self.assertEqual([unit['heading'] for unit in units],
                         ['', 'Early life', 'Records', 'World flight', 'World flight: Disappearance'])
        self.assertNotIn('Book one', ' '.join(unit['text'] for unit in units))

    def test_small_words_are_no_focus(self):
        words = focus_words(IDEA)
        self.assertIn('itasca', words)
        self.assertIn('call', words)   # "calls", as its singular.
        self.assertFalse({'the', 'of', 'her', 'who', 'through', 'tell'} & set(words))


class TheIdeasOwnSections(unittest.TestCase):
    def test_the_usual_case_file_never_reaches_the_story(self):
        self.assertGreater(len(ARTICLE), CASE_FILE_CHARS)
        self.assertNotIn('Itasca', topicbank.trim_case_file(ARTICLE.replace('=', '')))

    def test_the_lead_and_the_section_the_idea_is_about_are_kept_in_order(self):
        text = focused_case_file(ARTICLE, IDEA)
        self.assertLessEqual(len(text), CASE_FILE_CHARS)
        self.assertTrue(text.startswith('Jane Doe was a flyer'))
        self.assertIn('World flight: Disappearance\nThe cutter Itasca waited', text)
        self.assertEqual(text.count('could not make her hear them'), 12)   # The whole section, not a stump.
        self.assertLess(text.index('Early life'), text.index('World flight: Disappearance'))   # The room left over: from the start.
        self.assertNotIn('==', text)

    def test_an_article_that_fits_is_given_whole(self):
        short = 'A man.\n\n\n== One ==\nHe did this.\n\n\n== Two ==\nHe did that.\n\n\n== Three ==\nThe end.'
        self.assertEqual(focused_case_file(short, 'that end'), 'A man.\n\nOne\nHe did this.\n\nTwo\nHe did that.\n\nThree\nThe end.')

    def test_an_idea_without_words_gets_the_start(self):
        self.assertTrue(focused_case_file(ARTICLE, 'the of and').startswith('Jane Doe was a flyer'))
        self.assertNotIn('Itasca', focused_case_file(ARTICLE, ''))


class TheBankReadsForTheIdea(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.bank = topicbank.TopicBank(Path(self.folder.name))
        self.asked = []

        def query(params, lookup):
            self.asked.append(params['exsectionformat'])
            text = ARTICLE if params['exsectionformat'] == 'wiki' else ARTICLE.replace('=', '').replace('  ', '')
            return [{'pages': [{'title': 'Jane Doe', 'extract': text}]}], None

        self.bank._query = query

    def test_with_an_idea_the_story_is_in_the_case_file_and_the_article_is_asked_for_once(self):
        text = self.bank.case_file('Jane Doe', focus=IDEA)
        self.assertIn('Itasca', text)
        self.assertEqual(self.bank.case_file('Jane Doe', focus=IDEA), text)
        self.assertEqual(self.asked, ['wiki'])

    def test_without_an_idea_it_is_the_start_as_before(self):
        text = self.bank.case_file('Jane Doe')
        self.assertTrue(text.startswith('Jane Doe was a flyer'))
        self.assertNotIn('Itasca', text)
        self.assertEqual(self.asked, ['plain'])

    def test_when_the_sections_cannot_be_chosen_the_usual_case_file_is_used(self):
        self.bank._focused = lambda *args: (_ for _ in ()).throw(RuntimeError('broken'))
        with self.assertLogs('topicbank', level='WARNING'):
            text = self.bank.case_file('Jane Doe', focus=IDEA)
        self.assertTrue(text.startswith('Jane Doe was a flyer'))


class TheRunAsksWithItsIdea(unittest.TestCase):
    def test_the_idea_goes_to_a_bank_that_takes_it_and_not_to_one_that_does_not(self):
        import autopilot
        seen = {}

        class New:
            def case_file(self, wiki, fetch=None, focus=''):
                seen['new'] = focus
                return 'file'

        class Old:
            def case_file(self, wiki):
                seen['old'] = True
                return 'file'

        for bank in (New(), Old()):
            service = autopilot.AutopilotService.__new__(autopilot.AutopilotService)
            service.topics = bank
            service._ideas = lambda call, default=None, bank=bank: call(bank)
            service._update = lambda run, **changes: None
            service._note = lambda run, notes: None
            wiki, text = service._case_file({'niche': 'n', 'id': 'r'}, {'wiki_title': 'Jane Doe', 'topic': 'last flight', 'angle': 'the Itasca'}, True)
            self.assertEqual((wiki, text), ('Jane Doe', 'file'))
        self.assertEqual(seen, {'new': 'last flight the Itasca', 'old': True})


if __name__ == '__main__':
    unittest.main()
