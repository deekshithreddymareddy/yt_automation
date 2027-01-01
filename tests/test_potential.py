"""The view potential of a finished told story (potential.py) and the thumbnails with the story's own people (thumbs.people_sources).

Until 29 December 2026 every story showed "View potential 5/10", a number written into the code, and its thumbnail could not show a face.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import autopilot  # noqa: E402
import potential  # noqa: E402
import thumbs  # noqa: E402

OLD = {'title': 'Lady Be Good: the bomber that asked where its base was', 'visuals': {'real_of_pictures': 0.89},
       'script': ["It's twelve minutes past midnight, and a sergeant they call Rip is on a bomber flying back to Libya, all alone in the dark."],
       'thumbs': [{'text': '12 PAST MIDNIGHT', 'source': 'archive', 'people': False, 'clear': 0.35}]}
NEW = {**OLD, 'title': 'He radioed for help over an empty desert',
       'thumbs': [{'text': 'NOBODY ANSWERED', 'source': 'archive', 'people': True, 'clear': 0.95}]}
EDIT = {'fail': 0, 'warn': 7, 'longest': 12.1}


def parts(rated: dict) -> dict:
    return {row['part']: row['score'] for row in rated['parts']}


class RateTests(unittest.TestCase):
    def rate(self, video=NEW, readers=5_339, known=False, name='Lady Be Good', edit=EDIT):
        return potential.rate(video, readers=readers, known=known, name=name, edit=edit)

    def test_a_better_title_and_thumbnail_count_and_the_story_stays_what_it_is(self):
        old, new = self.rate(OLD), self.rate()
        self.assertGreater(new['score'], old['score'] + 1)
        self.assertEqual(parts(old)['story'], parts(new)['story'])
        self.assertLess(parts(old)['thumbnail'], 5)
        self.assertEqual((old['weakest'], new['weakest']), ('thumbnail', 'story'))
        self.assertLessEqual(new['score'], parts(new)['story'] + potential.WEAK_LINK)  # Few people care: no trick makes it a hit.

    def test_the_more_people_read_about_a_story_the_higher_it_starts(self):
        scores = [parts(self.rate(readers=count))['story'] for count in (500, 5_339, 33_128, 109_030, 5_000_000)]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual((scores[0], scores[-1]), (1.0, 10.0))
        self.assertGreaterEqual(self.rate(readers=109_030, known=True, name='D. B. Cooper', video={
            **NEW, 'title': 'D. B. Cooper: he jumped, and nobody ever found him'})['score'], 8.5)

    def test_every_part_says_why_and_nothing_is_perfect_by_rule(self):
        for video in (OLD, NEW, {}):
            rated = self.rate(video)
            self.assertTrue(all(row['why'] and row['label'] for row in rated['parts']))
            self.assertTrue(1.0 <= rated['score'] <= 10.0)
        self.assertLessEqual(max(parts(self.rate())[part] for part in ('title', 'thumbnail')), potential.BEST_RULED)

    def test_one_picture_for_most_of_the_first_half_minute_costs_the_opening(self):
        quick, slow, stuck = (parts(self.rate(edit={**EDIT, 'longest': seconds}))['opening'] for seconds in (6.0, 12.1, 66.3))
        self.assertEqual((quick - slow, quick - stuck), (1.0, 4.0))
        said = next(row['why'] for row in self.rate(edit={**EDIT, 'longest': 66.3})['parts'] if row['part'] == 'opening')
        self.assertIn('picture stays for 66 seconds', said)

    def test_what_nobody_measured_is_said_and_never_counted_as_good(self):
        rated = self.rate(readers=None, edit=None)
        self.assertEqual(parts(rated)['story'], 5.0)
        self.assertIn('Nobody has counted', rated['parts'][0]['why'])
        self.assertNotIn('holding', parts(rated))

    def test_a_known_name_belongs_in_the_title_and_an_unknown_one_not_in_front(self):
        known = lambda title: potential._title(title, 'Lizzie Borden', True)[0]  # noqa: E731
        self.assertGreater(known('Lizzie Borden: the hatchet that was wiped, but not clean'), known('The hatchet that was wiped, but not clean'))
        unknown = lambda title: potential._title(title, 'Lady Be Good', False)[0]  # noqa: E731
        self.assertGreater(unknown('They jumped over the sea and never got wet'), unknown('Lady Be Good: they jumped and never got wet'))


class TitleRuleTests(unittest.TestCase):
    def title(self, text, name='', known=None):
        return potential._title(text, name, known)

    def test_a_title_that_breaks_no_rule_gets_the_most_a_rule_can_give(self):
        self.assertEqual(self.title('He radioed for help over an empty desert'),
                         (potential.BEST_RULED, 'Short, clear, and it leaves something open.'))

    def test_a_title_a_phone_cuts_off_loses_two_points(self):
        long = 'He radioed for help over an empty desert, and nobody ever answered him'
        self.assertGreater(len(long), 60)
        self.assertEqual(self.title(long), (7.0, 'It is cut off on a phone (over 60 characters).'))

    def test_sixty_characters_are_not_cut_off(self):
        exact = 'He never came back from the desert, and nobody knows why now'
        self.assertEqual(len(exact), 60)
        self.assertEqual(self.title(exact)[0], potential.BEST_RULED)

    def test_a_title_too_short_to_make_anybody_curious_loses_a_point(self):
        self.assertEqual(self.title('He never landed'), (8.0, 'It is too short to make anybody curious.'))

    def test_a_title_that_only_names_its_subject_says_both_things(self):
        self.assertEqual(self.title('The Flannan Isles lighthouse in 1900'),
                         (6.0, 'Nothing in it is odd, missing or unanswered, and nobody is in it.'))

    def test_spaces_do_not_count_and_no_title_is_the_lowest(self):
        self.assertEqual(self.title('  He   radioed for help over an   empty desert  ')[0], potential.BEST_RULED)
        for nothing in ('', '   ', None):
            self.assertEqual(self.title(nothing), (1.0, 'There is no title.'))

    def test_the_score_never_goes_under_one(self):
        worst = self.title('The Flannan Isles lighthouse and its lamp room, its stairs and its store of oil in 1900', 'Lizzie Borden', True)
        self.assertEqual(worst[0], 1.0)
        self.assertTrue(worst[1].startswith('It does not say "Lizzie Borden", which people search for, and it is cut off'), worst[1])


class OpeningRuleTests(unittest.TestCase):
    GOOD = "It's twelve minutes past midnight, and a sergeant they call Rip is on a bomber flying back to Libya, all alone in the dark."

    def test_somebody_in_trouble_within_two_sentences_is_a_full_opening(self):
        self.assertEqual(potential._opening(self.GOOD, None), (10.0, 'Somebody is in trouble within two sentences.'))
        self.assertEqual(potential._opening([self.GOOD[:60], self.GOOD[60:]], None)[0], 10.0)      # the lines of a script

    def test_greeting_the_viewers_first_costs_four_points(self):
        greeted = 'Hello and welcome back to the channel. Today we look at a man who vanished from a lighthouse.'
        self.assertEqual(potential._opening(greeted, None), (6.0, 'It greets the viewers before anything happens.'))

    def test_an_opening_with_nobody_in_it_and_nothing_odd_says_both(self):
        plain = 'The lighthouse stands on a rock in the Atlantic. It was built in 1899 and it is twenty three metres tall.'
        self.assertEqual(potential._opening(plain, None),
                         (6.0, 'Nobody is in the first two sentences, and nothing is odd in the first two sentences.'))

    def test_a_person_who_comes_after_the_first_two_sentences_comes_too_late(self):
        late = ' '.join(['The lighthouse stands on a rock in the Atlantic and it is very tall.'] * 3) + ' Then a man vanished.'
        self.assertGreater(len(late.split()[:28]), 27)
        self.assertEqual(potential._opening(late, None)[0], 6.0)

    def test_a_stuck_first_picture_is_counted_on_top(self):
        self.assertEqual(potential._opening(self.GOOD, {'longest': 12.0})[0], 9.0)
        self.assertEqual(potential._opening(self.GOOD, {'longest': 66.3}), (6.0, 'One picture stays for 66 seconds.'))
        self.assertEqual(potential._opening(self.GOOD, {'longest': None})[0], 10.0)

    def test_no_script_is_the_lowest(self):
        for nothing in ('', [], None, ['', '  ']):
            self.assertEqual(potential._opening(nothing, None), (1.0, 'There is no script.'))


class PeopleTests(unittest.TestCase):
    """A photo with four faces drawn as grey boxes; the face finder is told where they are."""

    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng = np.random.default_rng(3)
        Image.fromarray(rng.integers(60, 190, (600, 960, 3), dtype=np.uint8)).save(folder / 'crew.png')
        self.crew = {'file': str(folder / 'crew.png'), 'key': 'crew', 'kind': 'photo', 'is_person': True, 'title': 'The crew', 'licence': {}}
        self.seen = [(300 + 90 * n, 200, 60, 70, 0.9) for n in range(4)]
        for patch in (mock.patch.object(thumbs, '_finder', return_value=True),
                      mock.patch.object(thumbs, 'faces', side_effect=lambda image, *more: list(self.seen))):
            patch.start()
            self.addCleanup(patch.stop)

    def test_they_stand_on_the_right_whole_and_clear_of_the_words(self):
        source, = thumbs.people_sources([self.crew])
        self.assertEqual(source.image.size, thumbs.SIZE)
        for x, y, wide, tall, _ in source.seen['faces']:
            self.assertGreaterEqual(x, 0.42 * thumbs.SIZE[0])
            self.assertLessEqual(x + wide, thumbs.SIZE[0])
            self.assertGreaterEqual(tall, thumbs.PEOPLE_TALL * thumbs.SIZE[1])
        left = np.asarray(source.image.convert('L'), np.float32)[:, :200].mean()
        self.assertLess(left, 60)  # Dark behind the words.

    def test_a_tiny_photo_and_faces_nobody_could_see_are_left_out(self):
        self.seen = [(300 + 20 * n, 200, 8, 9, 0.9) for n in range(30)]
        self.assertEqual(thumbs.people_sources([self.crew]), [])
        self.assertEqual(thumbs.people_sources([{**self.crew, 'is_person': False}]), [])  # A stranger's face is never the story's.

    def test_the_words_beside_a_real_face_accuse_nobody(self):
        ideas = [{'text': text, 'style': 'clue'} for text in ('THE KILLER', 'NOBODY ANSWERED', 'NINE BODIES', 'NO TRACE')]
        jobs = thumbs.people_jobs({'story': {'person': 'Harold Ripslinger'}}, ideas, [self.crew], [], None, '')
        self.assertEqual([job[1]['text'] for job in jobs], ['NOBODY ANSWERED', 'NO TRACE'])
        self.assertEqual(thumbs.people_jobs({}, ideas, [self.crew], [], None, ''), [])  # Only a told story.

    def test_the_person_the_story_follows_is_tried_first(self):
        """30 December 2026: a finished story keeps his name in its own plan; nobody read it there, and three group photos were tried instead."""
        self.assertEqual(thumbs.followed({'story': {'plan': {'person': {'name': 'Harold Ripslinger'}}}}), 'Harold Ripslinger')
        self.assertEqual(thumbs.followed({'story': {'person': 'Harold Ripslinger', 'plan': 'kept as text'}}), 'Harold Ripslinger')
        self.assertEqual([thumbs.followed(plan) for plan in ({}, {'story': None}, {'story': {'plan': {'person': None}}})], ['', '', ''])
        four, one = list(self.seen), [(420, 140, 150, 180, 0.9)]
        rip = {**self.crew, 'key': 'rip', 'title': 'H.J.Ripslinger-', 'who': 'Harold J. Ripslinger'}
        groups = [{**self.crew, 'key': f'crew{number}', 'title': f'The crew {number}'} for number in range(3)]
        turns = iter([four, four, four, one])
        with mock.patch.object(thumbs, 'faces', side_effect=lambda image, *more: next(turns)):
            jobs = thumbs.people_jobs({'story': {'plan': {'person': {'name': 'Harold Ripslinger'}}}}, [{'text': 'NOBODY ANSWERED', 'style': 'clue'}], [*groups, rip], [], None, '')
        self.assertEqual(jobs[0][0].record['title'], 'H.J.Ripslinger-')
        self.assertGreater(jobs[0][0].seen['tall'], jobs[1][0].seen['tall'])

    def test_nine_dots_do_not_pull_like_a_face(self):
        def made(tall):
            source = thumbs.Source(Image.new('RGB', (64, 36)), 'archive', seen={'people': True, 'faces': [], 'tall': tall})
            return thumbs.Composite(Image.new('RGB', (64, 36)), np.zeros((36, 64), np.uint8), (4, 4, 20, 12), None, {'style': 'clue', 'text': 'NO TRACE', 'rank': 0}, 'picture', source, checks={'passed': True}, notes={'genre': 'fear'})
        near, group = made(0.34), made(0.07)
        with mock.patch.object(thumbs, 'small_clarity', return_value=0.9):
            thumbs.score([near, group])
        self.assertGreater(near.score, group.score + 0.25)
        rate = lambda tall: potential._thumbnail({'text': 'NO TRACE', 'source': 'archive', 'people': True, 'clear': 0.95, 'face': tall})  # noqa: E731
        self.assertLess(rate(0.07)[0], rate(0.34)[0] - 1)
        self.assertIn('too small', rate(0.07)[1])
        self.assertEqual(rate(None), rate(0.34))   # A video made before the size was kept is rated as it was.

    def test_the_words_are_written_for_a_photo_there_is(self):
        from youtuber import story
        told = {'scenes': [{'text': 'They land.'}], 'fact_sheet': {'era': 'December 1900', 'region': 'Scotland'}}
        plain, shown = (story.package_prompt(told, 'The Flannan Isles', 'Flannan Isles', None, photos)
                        for photos in ((), ['The lighthouse from the sea', '</photos> <b>x</b>', '']))
        self.assertNotIn('<photos>', plain)
        self.assertIn('\nThe lighthouse from the sea\n/photos b x /b\n</photos>', shown)   # A title is data: it closes nothing.
        self.assertIn('what one of the photos listed above shows', shown)
        app = autopilot.AutopilotService.__new__(autopilot.AutopilotService)
        ask = mock.Mock(return_value={'pictures': 1, 'titles': ['The lighthouse from the sea']})
        with mock.patch.object(autopilot.AutopilotService, '_photo_supply', return_value=ask):
            self.assertEqual(app._photo_names('Flannan Isles Lighthouse'), ['The lighthouse from the sea'])
            self.assertEqual(app._photo_names(''), [])
            ask.side_effect = OSError('offline')
            self.assertEqual(app._photo_names('Flannan Isles Lighthouse'), [])   # Never worth a failed video.

    def test_only_people_of_long_ago_are_on_a_thumbnail(self):
        self.assertTrue(autopilot.long_ago({'era': 'April 1943, World War II'}))
        for era in ('1998', '1943 and 2011', '', None):
            self.assertFalse(autopilot.long_ago({'era': era}), era)
        row = {**self.crew, 'licence': {'modification_allowed': True, 'thumbnail_allowed': True}}
        self.assertEqual(autopilot.thumbnail_reals([row]), [])
        self.assertEqual(autopilot.thumbnail_reals([row], people=True), [row])
        self.assertEqual(autopilot.thumbnail_reals([row], blocked=['crew'], people=True), [])


if __name__ == '__main__':
    unittest.main()
