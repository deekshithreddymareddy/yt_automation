"""The owner's 70% rule (2026-12-22), before a script is paid for: stories that can be shown.

3. The story choice: the free pictures of the leading ideas are counted (archive.photo_supply), an idea with enough is
   preferred, one with almost none is passed over unless they all are, a count is kept with the idea, a chosen topic is
   never passed over, and a count that cannot be made changes nothing. Shorts are not touched.
4. The script writer is asked to show the story's real places and objects by their real names.

Offline: fakes only. No Claude request, no network, no model.
"""
from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

import archive  # noqa: E402
import autopilot  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
import longform  # noqa: E402
from market import brain  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402
import test_market_brain as market  # noqa: E402
import test_topicbank_fear as fear_bank  # noqa: E402
import topicbank  # noqa: E402
from topicbank import PHOTOS_DAYS, PHOTOS_ENOUGH, PHOTOS_FEW, photos_of, showable  # noqa: E402

NICHE = fear_bank.NICHE


def setUpModule():  # Some failures below are made on purpose.
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


# ----- 3a. which idea, by the counts --------------------------------------------------------------------------------

class ShowableTests(unittest.TestCase):
    def test_the_numbers_are_the_archives(self):
        self.assertEqual((PHOTOS_ENOUGH, PHOTOS_FEW), (25, 5))
        self.assertEqual(autopilot.SUPPLY_ENOUGH, getattr(archive, 'SUPPLY_ENOUGH', 25))
        self.assertLessEqual(autopilot.SUPPLY_IDEAS, 6)
        self.assertLessEqual(autopilot.SUPPLY_SECONDS, 360.0)   # A few minutes at most, before a video of over an hour.

    def test_a_look_has_time_for_all_its_requests(self):
        # At 15 seconds a count was cut short at Commons' pace and thrown away: the first idea was paid for unseen.
        needed = autopilot.SUPPLY_REQUESTS * archive.HOST_GAPS['commons.wikimedia.org']
        self.assertGreaterEqual(autopilot.SUPPLY_EACH, needed)
        self.assertGreaterEqual(brain.PHOTO_EACH, needed)
        self.assertLess(brain.PHOTO_SECONDS + brain.PHOTO_EACH, 300)   # A click may be waiting for it.
        self.assertGreaterEqual(autopilot.SUPPLY_SECONDS, 5 * autopilot.SUPPLY_EACH)

    def test_the_best_idea_is_made_when_it_has_enough(self):
        self.assertEqual(showable([30, 2, 40]), (0, ''))
        self.assertEqual(showable([25]), (0, ''))

    def test_an_idea_with_enough_is_preferred(self):
        self.assertEqual(showable([12, 30]), (1, 'preferred'))
        self.assertEqual(showable([3, 30, 40]), (1, 'preferred'))

    def test_an_idea_with_almost_none_is_passed_over(self):
        self.assertEqual(showable([3, 12]), (1, 'preferred'))  # 12 is not enough, but it is not almost none.
        self.assertEqual(showable([4, 5]), (1, 'preferred'))
        self.assertEqual(showable([12, 3]), (0, ''))

    def test_when_every_idea_has_almost_none_the_best_is_taken(self):
        self.assertEqual(showable([3, 4, 0]), (0, 'few'))
        self.assertEqual(showable([0]), (0, 'few'))

    def test_a_count_nobody_has_never_moves_an_idea_down(self):
        self.assertEqual(showable([None, None, None]), (0, ''))
        self.assertEqual(showable([None, 30]), (0, ''))
        self.assertEqual(showable([3, None, 30]), (1, 'preferred'))
        self.assertEqual(showable([]), (None, ''))

    def test_the_bars_can_be_set(self):
        self.assertEqual(showable([12, 30], enough=10), (0, ''))
        self.assertEqual(showable([12, 30], enough=40, few=20), (1, 'preferred'))


# ----- 3b. the count is kept with the idea --------------------------------------------------------------------------

THREE = [fear_bank.idea('The witch that talked back', 'Bell Witch'),
         fear_bank.idea('The lantern on the old road', 'Lantern Road'),
         fear_bank.idea('Three keepers gone from a lighthouse', 'Flannan Isles Lighthouse', pillar='disappearances',
                        form='disappearance')]


class BankTests(fear_bank.FearBankCase):
    def setUp(self):
        super().setUp()
        self.refresh(THREE)
        self.ids = [card['id'] for card in self.bank.leading(NICHE)]

    def test_leading_starts_with_the_lists_own_next_idea_and_holds_nothing(self):
        self.assertEqual(len(self.ids), 3)
        self.assertEqual(self.ids[0], self.bank.next(NICHE)['id'])
        self.assertEqual([card['id'] for card in self.bank.leading(NICHE, 2)], self.ids[:2])
        self.assertEqual({row['status'] for row in self.saved()['ideas']}, {'new'})
        self.assertTrue(all('photos' not in card for card in self.bank.leading(NICHE)))

    def test_an_idea_that_was_never_counted_keeps_its_file_as_it_was(self):
        self.assertTrue(all('photos' not in row for row in self.saved()['ideas']))
        self.assertIsNone(photos_of(self.saved()['ideas'][0]))

    def test_a_count_is_kept_and_read_back(self):
        card = self.bank.set_photos(NICHE, self.ids[1], 31)
        self.assertEqual(card['photos'], 31)
        row = next(row for row in self.saved()['ideas'] if row['id'] == self.ids[1])
        self.assertEqual(row['photos']['pictures'], 31)
        self.assertEqual(photos_of(row, self.clock()), 31)
        self.assertEqual(photos_of(card), 31)  # A card carries the number alone.
        again = self.new_bank()  # Read from the file by another bank: still there.
        self.assertEqual(next(card for card in again.leading(NICHE) if card['id'] == self.ids[1])['photos'], 31)
        self.assertIsNone(self.bank.set_photos(NICHE, 'no such idea', 5))

    def test_a_count_older_than_30_days_is_asked_again(self):
        self.bank.set_photos(NICHE, self.ids[0], 2)
        self.clock.forward(days=PHOTOS_DAYS + 1)
        row = next(row for row in self.saved()['ideas'] if row['id'] == self.ids[0])
        self.assertIsNone(photos_of(row, self.clock()))
        cards = self.bank.leading(NICHE)
        self.assertEqual(cards[0]['id'], self.ids[0])  # No longer known to have almost none: back in its place.
        self.assertNotIn('photos', cards[0])

    def test_an_idea_known_to_have_almost_none_comes_after_the_others(self):
        self.bank.set_photos(NICHE, self.ids[0], PHOTOS_FEW - 1)
        self.assertEqual([card['id'] for card in self.bank.leading(NICHE)], [self.ids[1], self.ids[2], self.ids[0]])
        self.bank.set_photos(NICHE, self.ids[0], PHOTOS_FEW)  # Not many, but not almost none.
        self.assertEqual([card['id'] for card in self.bank.leading(NICHE)], self.ids)

    def test_an_idea_autopilot_chose_counts_as_a_pick_and_one_the_creator_chose_does_not(self):
        before = self.saved()['picks']
        self.bank.reserve(NICHE, self.ids[1], 'run-1', automatic=True)
        self.assertEqual(self.saved()['picks'], before + 1)
        self.bank.reserve(NICHE, self.ids[2], 'run-2')
        self.assertEqual(self.saved()['picks'], before + 1)
        self.assertEqual([card['id'] for card in self.bank.leading(NICHE)], [self.ids[0]])  # Held ideas are not offered.

    def test_an_empty_list_has_no_leading_ideas(self):
        self.assertEqual(self.bank.leading('a niche with no list'), [])


# ----- 3c. autopilot: the next idea of a long video ------------------------------------------------------------------

def idea(number: int, case: str, **more) -> dict:
    return {'id': f'idea{number}', 'topic': f'The {case} case', 'genre': 'fear', 'wiki_title': case, 'status': 'new',
            **more}


class ListOfIdeas:
    """The idea list as autopilot uses it: the ideas in order, the counts it is told, and a record of what was taken."""

    def __init__(self, *ideas):
        self.ideas, self.kept, self.reserved, self.taken = [deepcopy(row) for row in ideas], [], [], []

    def waiting(self):
        return [row for row in self.ideas if row['status'] == 'new']

    def leading(self, niche, count=3):
        return [deepcopy(row) for row in self.waiting()[:count]]

    def next(self, niche):
        return deepcopy(self.waiting()[0]) if self.waiting() else None

    def next_and_reserve(self, niche, run_id):
        if not self.waiting():
            return None
        row = self.waiting()[0]
        row['status'] = 'reserved'
        self.taken.append(row['id'])
        return deepcopy(row)

    def reserve(self, niche, idea_id, run_id, *, automatic=False):
        row = next(row for row in self.ideas if row['id'] == idea_id and row['status'] == 'new')
        row['status'] = 'reserved'
        self.reserved.append((idea_id, automatic))
        return deepcopy(row)

    def set_photos(self, niche, idea_id, pictures):
        self.kept.append((idea_id, pictures))
        for row in self.ideas:
            if row['id'] == idea_id:
                row['photos'] = pictures

    def release(self, niche, run_id):
        return None

    def release_orphans(self, active):
        return None


class Supply:
    """archive.photo_supply as a fake: how many pictures each title has, and a record of what was asked."""

    def __init__(self, counts=None, *, error=None, wait=0.0):
        self.counts, self.error, self.wait, self.asked = dict(counts or {}), error, wait, []

    def __call__(self, title, article=None, *, finder=None, budget=6, time_limit=20.0):
        self.asked.append({'title': title, 'article': article, 'budget': budget, 'time_limit': time_limit})
        if self.wait:
            time.sleep(self.wait)
        if self.error:
            raise self.error
        answer = self.counts.get(title)
        if isinstance(answer, dict):
            return answer
        if answer is None:
            return {'pictures': 0, 'categories': [], 'enough': False, 'asked': False, 'error': 'offline'}
        return {'pictures': answer, 'categories': [title], 'enough': answer >= 25, 'asked': True, 'error': ''}


CASES = [idea(1, 'Mary Celeste'), idea(2, 'Flannan Isles Lighthouse'), idea(3, 'Borley Rectory')]


class IdeaCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def service(self, ideas=CASES, supply=None, **more) -> AutopilotService:
        self.bank = ListOfIdeas(*ideas)
        if supply is None:  # A stand-in for the archives: nothing is asked on the network.
            more.setdefault('archive_factory', lambda *args, **kwargs: None)
        made = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None,
                                pexels_factory=lambda: None, thumb_matcher_factory=lambda: None, topics=self.bank,
                                photo_supply=supply, **more)
        self.addCleanup(made.close)
        return made

    @staticmethod
    def run_of(kind='long', **more) -> dict:
        return {'id': 'run-1', 'kind': kind, 'niche': NICHE, 'notes': [], 'minutes': 10, 'idea': None,
                'completed_steps': 0, **more}


class NextIdeaTests(IdeaCase):
    def test_the_best_idea_with_enough_pictures_is_made_and_nothing_else_is_asked(self):
        supply = Supply({'Mary Celeste': 40, 'Flannan Isles Lighthouse': 82})
        service, run = self.service(supply=supply), self.run_of()
        chosen = service._next_idea(run, NICHE)
        self.assertEqual((chosen['id'], chosen['photos']), ('idea1', 40))
        self.assertEqual([asked['title'] for asked in supply.asked], ['Mary Celeste'])
        self.assertEqual(supply.asked[0]['article'], 'Mary Celeste')
        self.assertLessEqual(supply.asked[0]['time_limit'], autopilot.SUPPLY_EACH)
        self.assertEqual((self.bank.taken, self.bank.reserved), (['idea1'], []))  # The list's own pick, its own way.
        self.assertEqual(run['notes'], [])
        self.assertEqual(run['idea']['id'], 'idea1')
        self.assertEqual((run['photo_supply']['chosen'], run['photo_supply']['why']), ('idea1', ''))

    def test_an_idea_with_enough_pictures_is_preferred_and_a_note_says_so(self):
        supply = Supply({'Mary Celeste': 3, 'Flannan Isles Lighthouse': 82, 'Borley Rectory': 50})
        service, run = self.service(supply=supply), self.run_of()
        chosen = service._next_idea(run, NICHE)
        self.assertEqual((chosen['id'], chosen['photos']), ('idea2', 82))
        self.assertEqual([asked['title'] for asked in supply.asked], ['Mary Celeste', 'Flannan Isles Lighthouse'])
        self.assertEqual(self.bank.reserved, [('idea2', True)])
        self.assertEqual(self.bank.kept, [('idea1', 3), ('idea2', 82)])  # Kept with the ideas: not asked twice.
        self.assertEqual(len(run['notes']), 1)
        for words in ('Flannan Isles Lighthouse', '82', 'Mary Celeste', '(3)'):
            self.assertIn(words, run['notes'][0])
        self.assertEqual(run['photo_supply']['why'], 'preferred')
        self.assertEqual([row['pictures'] for row in run['photo_supply']['ideas']], [3, 82])
        self.assertEqual(self.bank.ideas[0]['status'], 'new')  # The idea passed over stays in the list.

    def test_some_pictures_lose_to_enough_but_are_not_passed_over_for_nothing(self):
        supply = Supply({'Mary Celeste': 12, 'Flannan Isles Lighthouse': 9, 'Borley Rectory': 11})
        service, run = self.service(supply=supply), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')
        self.assertEqual((len(supply.asked), run['notes']), (3, []))

    def test_a_story_of_a_time_with_much_film_may_have_fewer_pictures_of_its_own(self):
        # 29 December 2026: the film library shows police, courts, newsrooms and hospitals of the 1940s and 50s.
        ideas = [{**idea(1, 'Mary Celeste'), 'topic': 'The night watchman of 1947'}, idea(2, 'Flannan Isles Lighthouse')]
        supply = Supply({'Mary Celeste': 18, 'Flannan Isles Lighthouse': 82})
        with mock.patch.object(autopilot.oldfilm, 'of_the_time', side_effect=lambda year: 1900 if year == 1947 else 0):
            service, run = self.service(ideas=ideas, supply=supply), self.run_of()
            chosen = service._next_idea(run, NICHE)
        self.assertEqual((chosen['id'], chosen['photos'], len(supply.asked)), ('idea1', 18, 1))   # The number told is the true one.
        # The same count in a year without film, and almost no pictures at all, are no help.
        for topic, count in (('The night watchman of 1590', 18), ('The night watchman of 1947', 7)):
            with mock.patch.object(autopilot.oldfilm, 'of_the_time', side_effect=lambda year: 1900 if year == 1947 else 0):
                service = self.service(ideas=[{**ideas[0], 'topic': topic}, ideas[1]],
                                       supply=Supply({'Mary Celeste': count, 'Flannan Isles Lighthouse': 82}))
                self.assertEqual(service._next_idea(self.run_of(), NICHE)['id'], 'idea2', topic)

    def test_when_every_idea_has_almost_none_the_best_is_made_with_a_note(self):
        supply = Supply({'Mary Celeste': 2, 'Flannan Isles Lighthouse': 0, 'Borley Rectory': 4})
        service, run = self.service(supply=supply), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')
        self.assertEqual(len(supply.asked), 3)  # Never more than three ideas.
        self.assertEqual(len(run['notes']), 1)
        self.assertIn('No idea at the top of the list has real pictures to show', run['notes'][0])
        self.assertEqual(run['photo_supply']['why'], 'few')

    def wanted(self, counts: dict, **interest):
        """The choice when the list also knows how many read each article (topicbank.TopicBank.interest)."""
        service, run = self.service(supply=Supply(counts)), self.run_of()
        self.bank.interest = lambda niche, idea_id: dict(interest.get(idea_id) or {})
        return service._next_idea(run, NICHE), run

    def test_a_story_many_more_people_read_about_beats_one_with_more_photos(self):
        # 29 December 2026: the Lady Be Good (31 photos, 5,339 readers a month) was made while the Mary Celeste waited.
        counts = {'Mary Celeste': 31, 'Flannan Isles Lighthouse': 14, 'Borley Rectory': 3}
        chosen, run = self.wanted(counts, idea1={'readers': 5_339}, idea2={'readers': 33_128}, idea3={'readers': 5_394})
        self.assertEqual((chosen['id'], run['photo_supply']['why']), ('idea2', 'wanted'))
        self.assertIn('about 6.2 times as many people read about it', run['notes'][0])
        # One nearly nobody can show loses however many read about it.
        chosen, run = self.wanted({**counts, 'Flannan Isles Lighthouse': 1}, idea1={'readers': 5_339}, idea2={'readers': 90_000},
                                  idea3={'readers': 5_394})
        self.assertEqual(chosen['id'], 'idea1')

    def test_no_more_is_asked_when_nothing_left_can_be_worth_more(self):
        chosen, run = self.wanted({'Mary Celeste': 40}, idea1={'readers': 90_000}, idea2={'readers': 20_000}, idea3={'readers': 5_000})
        self.assertEqual((chosen['id'], len(run['photo_supply']['ideas'])), ('idea1', 1))

    def test_drawings_of_a_time_before_photographs_are_not_enough_pictures(self):
        same = {'readers': 40_000}
        chosen, _ = self.wanted({'Mary Celeste': 102, 'Flannan Isles Lighthouse': 30}, idea1={**same, 'year': 1590},
                                idea2={**same, 'year': 1900}, idea3=same)
        self.assertEqual(chosen['id'], 'idea2')

    def test_a_wanted_story_far_down_the_list_is_looked_at_too(self):
        # 29 December 2026: Amelia Earhart (139,342 readers a month, 38 photos) stood ninth, behind six that nobody can show.
        many = [idea(number, f'Case {number}') for number in range(1, 10)]
        supply = Supply({f'Case {number}': 38 if number == 9 else 6 for number in range(1, 10)})
        service, run = self.service(many, supply), self.run_of()
        self.bank.interest = lambda niche, idea_id: {'readers': 139_342 if idea_id == 'idea9' else 20_000, 'year': 1937}
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea9')
        self.assertLessEqual(len(supply.asked), autopilot.SUPPLY_IDEAS)
        self.assertEqual(run['photo_supply']['why'], 'preferred')

    def test_at_most_six_ideas_are_looked_at(self):
        many = [idea(number, f'Case {number}') for number in range(1, 10)]
        supply = Supply({f'Case {number}': 1 for number in range(1, 10)})
        service, run = self.service(many, supply), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')
        self.assertEqual(len(supply.asked), autopilot.SUPPLY_IDEAS)

    def test_a_count_kept_with_the_idea_is_not_asked_again(self):
        supply = Supply({'Flannan Isles Lighthouse': 82})
        ideas = [idea(1, 'Mary Celeste', photos=4), idea(2, 'Flannan Isles Lighthouse')]
        service, run = self.service(ideas, supply), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea2')
        self.assertEqual([asked['title'] for asked in supply.asked], ['Flannan Isles Lighthouse'])
        again, second = Supply(), self.run_of(id='run-2')
        other = self.service([idea(1, 'Mary Celeste', photos=60)], again)
        self.assertEqual(other._next_idea(second, NICHE)['id'], 'idea1')
        self.assertEqual(again.asked, [])

    def test_an_explainer_idea_without_an_article_is_not_counted(self):
        supply = Supply({'How compound interest works': 0})
        plain = {'id': 'idea1', 'topic': 'How compound interest works', 'status': 'new'}
        service, run = self.service([plain], supply), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')  # Stock video carries it: nothing to count.
        self.assertEqual((supply.asked, run['notes']), ([], []))

    def test_a_fear_idea_without_an_article_is_counted_by_its_topic(self):
        supply = Supply({'The Lantern Road case': 30})
        service, run = self.service([idea(1, 'Lantern Road', wiki_title='')], supply), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['photos'], 30)
        self.assertEqual((supply.asked[0]['title'], supply.asked[0]['article']), ('The Lantern Road case', None))


class NothingChangesTests(IdeaCase):
    """photo_supply failing, answering nothing or taking too long: the list's own next idea, no note, no count kept."""

    def unchanged(self, supply, asked=1):
        service, run = self.service(supply=supply), self.run_of()
        chosen = service._next_idea(run, NICHE)
        self.assertEqual(chosen['id'], 'idea1')
        self.assertNotIn('photos', chosen)
        self.assertEqual((run['notes'], self.bank.kept, self.bank.reserved), ([], [], []))
        self.assertEqual(self.bank.taken, ['idea1'])
        self.assertEqual(len(supply.asked), asked)  # An idea nobody could count is made: nothing more is asked.
        return run

    def test_a_supply_that_raises(self):
        self.unchanged(Supply(error=RuntimeError('boom')))

    def test_no_network(self):
        self.unchanged(Supply())  # {'pictures': 0, 'asked': False}: not a count of nought.

    def test_a_busy_archive_that_counted_only_a_part(self):
        busy = {'pictures': 4, 'categories': [], 'enough': False, 'asked': True, 'error': 'time limit reached'}
        self.unchanged(Supply({'Mary Celeste': busy}))

    def test_a_part_of_a_count_that_is_already_enough_is_used(self):
        part = {'pictures': 30, 'categories': [], 'enough': True, 'asked': True, 'error': 'time limit reached'}
        service, run = self.service(supply=Supply({'Mary Celeste': part})), self.run_of()
        self.assertEqual(service._next_idea(run, NICHE)['photos'], 30)

    def test_an_answer_that_is_no_answer(self):
        self.unchanged(Supply({'Mary Celeste': {'pictures': 'many'}}))

    def test_a_supply_that_takes_too_long(self):
        slow = Supply({'Mary Celeste': 2, 'Flannan Isles Lighthouse': 82}, wait=4.0)
        begun = time.monotonic()
        with mock.patch.object(autopilot, 'SUPPLY_EACH', 1.0):
            run = self.unchanged(slow, asked=1)
        self.assertEqual(slow.asked[0]['time_limit'], 1.0)  # The archive is told the limit...
        self.assertLess(time.monotonic() - begun, 3.5)  # ...and one that does not keep it is waited for a second more.
        self.assertLessEqual(run['photo_supply']['seconds'], 3.0)

    def test_the_looks_of_one_run_share_their_time(self):
        supply = Supply({'Mary Celeste': 2, 'Flannan Isles Lighthouse': 3, 'Borley Rectory': 4})
        service, run = self.service(supply=supply), self.run_of(photo_supply={'seconds': autopilot.SUPPLY_SECONDS - 0.5, 'ideas': []})
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')  # The time is used up: nothing is asked.
        self.assertEqual((supply.asked, run['notes']), ([], []))

    def test_without_a_way_to_count_the_list_is_used_as_before(self):
        service, run = self.service(), self.run_of()  # A stand-in for the archives: nothing is asked on the network.
        self.assertIsNone(service._photo_supply())
        with mock.patch.object(archive, 'photo_supply', side_effect=AssertionError('asked'), create=True):
            self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')
        self.assertEqual((self.bank.taken, run['notes']), (['idea1'], []))
        self.assertNotIn('photo_supply', run)

    def test_the_archives_own_count_is_used_only_with_the_real_archive_and_a_checker(self):
        made = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None,
                                pexels_factory=lambda: None, thumb_matcher_factory=lambda: None, topics=ListOfIdeas())
        self.addCleanup(made.close)
        ask = mock.Mock()
        with mock.patch.object(archive, 'photo_supply', ask, create=True):
            with mock.patch.object(autopilot, 'fit_ready', lambda: True):
                self.assertIs(made._photo_supply(), ask)
            with mock.patch.object(autopilot, 'fit_ready', lambda: False):
                self.assertIsNone(made._photo_supply())  # No picture could be checked: a count would decide nothing.
        ask.assert_not_called()

    def test_a_list_without_leading_ideas_is_used_as_before(self):
        class OldList:
            def next_and_reserve(self, niche, run_id):
                return {'id': 'old', 'topic': 'An old idea'}

        supply = Supply({'An old idea': 1})
        service, run = self.service(supply=supply), self.run_of()
        service.topics = OldList()
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'old')
        self.assertEqual(supply.asked, [])

    def test_a_rehearsal_asks_nothing(self):
        supply = Supply({'Mary Celeste': 1, 'Flannan Isles Lighthouse': 82})
        service, run = self.service(supply=supply), self.run_of(rehearsal=True)
        self.assertEqual(service._next_idea(run, NICHE)['id'], 'idea1')
        self.assertEqual(supply.asked, [])

    def test_photo_count_never_raises(self):
        service = self.service(supply=Supply({'Mary Celeste': 40}))
        self.assertIsNone(service.photo_count(NICHE, None))
        self.assertIsNone(service.photo_count(NICHE, 'not an idea'))
        self.assertIsNone(service.photo_count(NICHE, {'id': 'x', 'topic': ''}))
        self.bank.set_photos = mock.Mock(side_effect=RuntimeError('disk full'))
        self.assertEqual(service.photo_count(NICHE, idea(1, 'Mary Celeste')), 40)


# ----- 3d. a topic somebody chose is never passed over ---------------------------------------------------------------

class NamedTopicTests(IdeaCase):
    def scripted(self, service, run):
        """_script_with_switch with the script writer replaced: which idea the script is written from."""
        seen = []

        def script(run, engine, hot, idea, started, **options):
            seen.append(idea)
            return {'title': 'made'}

        with mock.patch.object(service, '_long_script', script):
            service._script_with_switch(run, None, [], 0.0)
        return seen[0]

    def test_a_chosen_topic_with_almost_no_pictures_is_made_with_a_note(self):
        supply = Supply({'Mary Celeste': 2, 'Flannan Isles Lighthouse': 82})
        service = self.service(supply=supply)
        run = self.run_of(idea=idea(1, 'Mary Celeste'))  # topic_id: held for this run when it was accepted.
        self.assertEqual(self.scripted(service, run)['id'], 'idea1')
        self.assertEqual([asked['title'] for asked in supply.asked], ['Mary Celeste'])  # Only the chosen one.
        self.assertEqual((self.bank.taken, self.bank.reserved), ([], []))  # No other idea is taken instead.
        self.assertEqual(len(run['notes']), 1)
        for words in ('Mary Celeste', '2 found', 'It is made because it was chosen'):
            self.assertIn(words, run['notes'][0])
        self.assertTrue(run['chosen_idea'])
        self.assertEqual(self.bank.kept, [('idea1', 2)])

    def test_a_chosen_topic_with_pictures_gets_no_note(self):
        service = self.service(supply=Supply({'Mary Celeste': 40}))
        run = self.run_of(idea=idea(1, 'Mary Celeste'))
        self.assertEqual(self.scripted(service, run)['id'], 'idea1')
        self.assertEqual(run['notes'], [])

    def test_a_chosen_topic_is_made_when_the_count_fails(self):
        for supply in (Supply(error=RuntimeError('boom')), Supply(), None):
            with self.subTest(supply=supply):
                service = self.service(supply=supply)
                run = self.run_of(idea=idea(1, 'Mary Celeste'))
                self.assertEqual(self.scripted(service, run)['id'], 'idea1')
                self.assertEqual(run['notes'], [])
        self.assertNotIn('photo_supply', run)  # Nothing to count with: the record is as it always was.

    def test_a_typed_topic_added_to_the_list_and_chosen_is_never_passed_over(self):
        typed = {'id': 'typed', 'topic': 'The night the lamp went out', 'genre': 'fear', 'wiki_title': '',
                 'status': 'reserved', 'source': 'creator'}
        supply = Supply({'The night the lamp went out': 0})
        service = self.service(supply=supply)
        run = self.run_of(idea=typed)
        self.assertEqual(self.scripted(service, run)['id'], 'typed')
        self.assertIn('It is made because it was chosen', run['notes'][0])

    def test_without_a_chosen_topic_the_next_idea_is_looked_at(self):
        supply = Supply({'Mary Celeste': 3, 'Flannan Isles Lighthouse': 82})
        service, run = self.service(supply=supply), self.run_of()
        self.assertEqual(self.scripted(service, run)['id'], 'idea2')
        self.assertFalse(run.get('chosen_idea'))


# ----- Shorts are not touched ---------------------------------------------------------------------------------------

class ShortsTests(IdeaCase):
    def test_a_shorts_run_asks_nothing_and_notes_nothing(self):
        supply = Supply({'Mary Celeste': 1, 'Flannan Isles Lighthouse': 82})
        service, run = self.service(supply=supply), self.run_of('shorts')
        self.assertIsNone(service._showable_idea(run, NICHE))
        service._named_idea(run, NICHE, idea(1, 'Mary Celeste'))
        self.assertEqual((supply.asked, run['notes'], self.bank.kept), ([], [], []))
        self.assertNotIn('photo_supply', run)

    def test_the_shorts_maker_never_reads_the_count(self):
        import shortmaker
        source = Path(shortmaker.__file__).read_text(encoding='utf-8')
        for name in ('photo_supply', 'photo_count', '_showable_idea', 'needs_review'):
            self.assertNotIn(name, source)


# ----- 3e. the market brain decides with the same count --------------------------------------------------------------

class CountingAutopilot(market.MarketAutopilot):
    """The brain's autopilot with photo_count: how many free pictures each case has."""

    def __init__(self, clock, counts=None, error=None, **options):
        super().__init__(clock, **options)
        self.counts, self.count_error, self.counted = dict(counts or {}), error, []

    def photo_count(self, niche, idea, *, seconds=15.0):
        self.counted.append((idea.get('wiki_title'), seconds))
        if self.count_error:
            raise self.count_error
        return self.counts.get(idea.get('wiki_title'))


class BrainTests(market.BrainCase):
    def brain(self, counts=None, rows=None, **more):
        auto = CountingAutopilot(self.clock, counts, **more)
        return self.make_brain(market.FakeBank(rows if rows is not None else market.six_rows()), autopilot=auto)

    def test_the_best_case_with_enough_pictures_is_decided_and_its_count_is_recorded(self):
        brain = self.brain({'Mary Celeste': 40})
        decision = brain.decide(spend=True)
        self.assertTrue(decision['ok'])
        self.assertEqual((decision['kind'], decision['idea_id'], decision['photos']), ('long', f'{1:012x}', 40))
        self.assertEqual([title for title, _ in self.auto.counted], ['Mary Celeste'])

    def test_a_case_with_almost_no_pictures_is_passed_over_for_one_that_can_be_shown(self):
        baseline = self.brain({}).decide(spend=True)
        first = baseline['idea_id']
        rows = market.six_rows()
        title = next(row['wiki_title'] for row in rows if row['id'] == first)
        counts = {row['wiki_title']: 60 for row in rows}
        counts[title] = 2
        self.folder = self.root / 'market2'
        decision = self.brain(counts).decide(spend=True)
        self.assertTrue(decision['ok'])
        self.assertNotEqual(decision['idea_id'], first)
        self.assertEqual(decision['photos'], 60)
        self.assertEqual(len(self.auto.counted), 2)
        self.assertIn('passed over (2)', ' '.join(decision.get('notes') or []))

    def test_when_no_case_can_be_shown_the_best_is_decided_with_a_note(self):
        first = self.brain({}).decide(spend=True)['idea_id']
        self.folder = self.root / 'market2'
        decision = self.brain({row['wiki_title']: 1 for row in market.six_rows()}).decide(spend=True)
        self.assertEqual((decision['idea_id'], decision['photos']), (first, 1))
        self.assertEqual(len(self.auto.counted), 6)
        self.assertIn('No leading idea has real pictures to show', ' '.join(decision.get('notes') or []))

    def test_a_count_that_fails_changes_nothing(self):
        first = self.brain({}).decide(spend=True)
        self.assertNotIn('photos', first)
        self.folder = self.root / 'market2'
        failed = self.brain(error=RuntimeError('boom')).decide(spend=True)
        self.assertEqual((failed['ok'], failed['idea_id']), (True, first['idea_id']))
        self.assertNotIn('photos', failed)

    def test_an_autopilot_without_the_count_changes_nothing(self):
        brain = self.make_brain(market.FakeBank(market.six_rows()))  # The stage-4 autopilot: no photo_count.
        self.assertTrue(brain.decide(spend=True)['ok'])

    def test_a_preview_asks_nothing(self):
        brain = self.brain({row['wiki_title']: 1 for row in market.six_rows()})
        brain.preview()
        self.assertEqual(self.auto.counted, [])

    def test_a_count_kept_with_the_case_is_read_without_asking(self):
        rows = market.six_rows()
        for row in rows:
            row['photos'] = {'pictures': 55, 'at': self.clock().isoformat()}
        decision = self.brain({}, rows).decide(spend=True)
        self.assertEqual((decision['photos'], self.auto.counted), (55, []))

    def test_a_video_short_of_real_pictures_is_marked_in_the_posting_order(self):
        brain = self.brain({})
        flagged, fine = self.auto.add_ready('long'), self.auto.add_ready('long', days_ago=2)
        self.auto.runs[flagged]['shorts'][0]['needs_review'] = True
        order = {entry['run_id']: entry for entry in brain.stock()['order']}
        self.assertTrue(order[flagged]['needs_review'])
        self.assertTrue(order[flagged]['note'].startswith('Do not post yet: too few real pictures (the 70% rule)'))
        self.assertNotIn('needs_review', order[fine])
        self.assertNotIn('Do not post yet', order[fine]['note'])


# ----- 4. the script writer is asked for lines a real photograph can show --------------------------------------------

class PromptTests(unittest.TestCase):
    SENTENCE = 'The video shows a real photograph wherever one exists.'

    def test_the_fear_picture_rules_ask_for_the_storys_real_places_by_name(self):
        rules = longform.picture_rules(fear_fixtures.fear_plan())
        self.assertIn(self.SENTENCE, rules)
        self.assertIn('give its real name', ' '.join(rules.split()))
        self.assertIn('Keep invented scenes for what no camera could have recorded', ' '.join(rules.split()))

    def test_it_is_one_cheap_sentence(self):
        rule = longform.REAL_PHOTO_RULE  # A rule of its own: the older fear rules stay word for word what they were.
        self.assertTrue(rule.startswith('- ' + self.SENTENCE))
        self.assertLess(len(rule), 420)  # About 100 tokens a chapter request: under two cents a video.

    def test_the_explainer_rules_are_as_they_were(self):
        self.assertNotIn(self.SENTENCE, longform.PICTURE_RULES)


if __name__ == '__main__':
    unittest.main()
