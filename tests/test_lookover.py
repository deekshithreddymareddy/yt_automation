"""The app's own look at its real pictures (youtuber/lookover.py, autopilot._looked_over): it only ever takes pictures away."""
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import archive  # noqa: E402
import autopilot  # noqa: E402
from claude_ai import AIError  # noqa: E402
from youtuber import lookover, story  # noqa: E402

LINES = [{'line': f'Sentence number {n} of the story is said here.', 'picture': f'1872, view {n}'} for n in range(4)]


def match(index, name, **more):
    return archive.Match(index=index, path=str(more.pop('path', f'{name}.jpg')), kind='photo', is_person=False, victim=False, grayscale=False,
                         licence={'licence': 'Public domain', 'title': name, 'file_page': f'https://p/{name}'}, score=.7, scores={}, reason='', **more)


class Engine:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask_json(self, system, prompt, schema, **options):
        self.asked.append((prompt, options))
        answer = self.answers.pop(0) if self.answers else {'wrong': []}
        if isinstance(answer, Exception):
            raise answer
        return answer


class Finder:
    time_limit, stopped = 1200.0, False

    def __init__(self, again):
        self.again, self.plans, self.report = again, [], {'blocked': [1], 'seconds': 5.0, 'requests': 3}

    def plan_video(self, plan, lines):
        self.plans.append((plan.get('looked_out'), self.time_limit))
        self.report = {'blocked': [2], 'seconds': 2.0, 'requests': 1}
        return self.again


class LookedOver(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.notes = []

    def look(self, engine, finder, found, **more):
        self.state = {'engine': engine, 'halt': threading.Event(), 'until': time.monotonic(), 'cache_dir': self.folder, 'note': self.notes.append}
        return autopilot.AutopilotService._looked_over(self.state, finder, {'story': {'script': 'x'}, 'title': 'Mary Celeste', **more}, LINES, found, 1200.0, False)

    def titles(self, found):
        return [one and one.licence['title'] for one in found]

    def test_what_a_viewer_would_stumble_over_goes_and_its_replacement_is_looked_at_too(self):
        found = [match(0, 'ship'), match(1, 'car park'), match(2, 'museum sign'), None]
        engine = Engine({'wrong': [{'number': 2, 'grade': 3, 'why': 'parked cars'}, {'number': 3, 'grade': 2, 'why': 'a sign'}, {'number': 1, 'grade': 1, 'why': 'plain'}]},
                        {'wrong': [{'number': 2, 'grade': 3, 'why': 'a cruise ship'}]})
        finder = Finder([match(0, 'ship'), match(1, 'harbour'), match(2, 'cruise ship'), match(3, 'sea')])
        got = self.look(engine, finder, found)
        self.assertEqual(self.titles(got), ['ship', 'harbour', None, 'sea'])   # The second wrong one is left to the painter.
        self.assertEqual(finder.plans, [({'never': ['https://p/car park'], 'pairs': [['https://p/car park', 1], ['https://p/museum sign', 2]]}, autopilot.LOOK_AGAIN)])
        self.assertEqual(finder.time_limit, 1200.0)
        self.assertEqual((finder.report['blocked'], finder.report['requests']), ([2, 1], 4))   # What was blocked stays blocked.
        self.assertNotIn('says: "Sentence number 0', engine.asked[1][0])      # Looked at once.
        self.assertEqual([options['step'] for _, options in engine.asked], ['look', 'look'])
        for _, options in engine.asked:   # Two tries end before the chapters stop waiting, or the video would lose every real picture.
            self.assertLess(2 * options['timeout'] * (1 + options['retries']), autopilot.LOOK_SECONDS)
        self.assertGreater(self.state['until'], time.monotonic() + 300)
        self.assertIn('left out 3', self.notes[0])

    def test_a_good_plan_is_not_planned_again_and_not_paid_for_twice(self):
        found, finder, engine = [match(0, 'ship'), None, None, None], Finder([]), Engine()
        self.assertIs(self.look(engine, finder, found), found)
        self.assertEqual((len(engine.asked), finder.plans), (1, []))
        second = Engine()
        self.look(second, finder, found)
        self.assertEqual(second.asked, [])

    def test_what_is_known_from_before_needs_no_claude(self):
        found = [match(0, 'ship'), match(1, 'car park'), None, None]
        self.look(Engine({'wrong': [{'number': 2, 'grade': 3, 'why': 'cars'}]}), Finder([match(0, 'ship'), None, None, None]), found)
        got = self.look(None, Finder([match(0, 'ship'), match(1, 'harbour'), None, None]), [match(0, 'ship'), match(1, 'car park'), None, None])
        self.assertEqual(self.titles(got), ['ship', 'harbour', None, None])

    def test_a_failed_look_leaves_the_plan(self):
        found = [match(0, 'ship'), match(1, 'car park'), None, None]
        with self.assertLogs('autopilot', 'WARNING'):
            self.assertIs(self.look(Engine(AIError('over the limit')), Finder([]), found), found)
        with self.assertLogs('autopilot', 'WARNING'):   # The second look fails: nothing unseen is shown, and nothing wrong either.
            got = self.look(Engine({'wrong': [{'number': 2, 'grade': 3, 'why': 'cars'}]}, AIError('gone')), Finder([match(0, 'x'), match(1, 'y'), None, None]), found)
        self.assertEqual(self.titles(got), ['ship', None, None, None])

    def test_nothing_is_asked_without_a_story_or_for_pictures_chosen_by_hand(self):
        found = [match(0, 'ship'), None, None, None]
        for more in ({'story': None}, {'real_matches': {'0': {}}}):
            engine = Engine()
            self.assertIs(self.look(engine, Finder([]), found, **more), found)
            self.assertEqual(engine.asked, [])

    def test_a_good_second_view_takes_the_place_of_a_wrong_first_one(self):
        first = match(0, 'car park', more=[match(0, 'steps'), match(0, 'bad view')])
        out = {'never': ['https://p/car park'], 'pairs': [['https://p/car park', 0], ['https://p/bad view', 0]]}
        got = lookover.without([first, None], out)
        self.assertEqual((self.titles(got), got[0].more), (['steps', None], []))


class SheetsAndAnswers(unittest.TestCase):
    def test_nine_to_a_sheet_and_a_broken_file_is_a_grey_field(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.jpg'
            Image.new('RGB', (900, 600), (200, 0, 0)).save(path)
            rows = lookover.find([match(n, f'p{n}', path=path if n else Path(folder) / 'gone.jpg') for n in range(4)] * 3, LINES)
            made = lookover.sheets(rows)
        self.assertEqual([caption for caption, _ in made], ['Pictures 1 to 9', 'Pictures 10 to 12'])
        sizes = [Image.open(io.BytesIO(data)).size for _, data in made]
        self.assertEqual(sizes, [(1536, 1152), (1536, 384)])

    def test_a_strange_answer_does_no_harm(self):
        rows = lookover.find([match(0, 'a'), match(1, 'b')], LINES)
        got = lookover.read({'wrong': [{'number': 9, 'grade': 3}, 'x', {'number': 2, 'grade': 'bad'}, {'number': 1, 'grade': 7, 'why': 'w'}]}, rows)
        self.assertEqual(got, {('https://p/a', 0): (3, 'w'), ('https://p/b', 1): (0, '')})
        self.assertEqual(lookover.read(None, rows)[('https://p/a', 0)], (0, ''))

    def test_the_request_names_each_picture_with_its_sentence(self):
        rows = lookover.find([match(0, 'a', more=[match(0, 'b')]), None, match(2, 'c')], LINES)
        text = lookover.prompt(rows, {'wiki_title': 'Mary Celeste', 'era': '1872'})
        for words in ('Mary Celeste, 1872', '1. says: "Sentence number 0', '2. (a second view for) says:', '3. says: "Sentence number 2', 'calls it: c'):
            self.assertIn(words, text)


class PaintingsAreLookedAt(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = []
        for place in range(4):
            self.paths.append(str(self.folder / f'picture1-{place}.png'))
            Image.new('RGB', (160, 90), (place * 50, 0, 0)).save(self.paths[-1])
        # Line 0 a real photo, lines 1 and 2 one painting, line 3 another, line 4 nothing.
        self.files = ['photo.jpg', self.paths[0], self.paths[0], self.paths[1], None]
        self.wanted = [None, 'a brig at sea', 'a brig at sea', 'an empty cabin', 'a rope']
        self.said = ['He had a photo.', 'The ship came closer.', 'Nobody answered.', 'The cabin was empty.', 'A rope hung there.']
        self.asked, self.painted = [], []

    def judge(self, *answers, made=None):
        answers = list(answers)

        def critic(rows):
            self.asked.append(rows)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        def again(texts, seeds):
            self.painted.append(texts)
            return made if made is not None else [self.paths[2 + place] for place in range(len(texts))]
        return autopilot.AutopilotService._judge_painted(critic, self.files, self.wanted, self.said, 1, again)

    def test_a_wrong_one_is_painted_again_from_the_better_words_and_stands_everywhere_the_old_one_did(self):
        note = self.judge({1: {'why': 'a steamer', 'paint': 'a two-masted sailing ship at sea, 1872'}}, {})
        self.assertEqual([(row['number'], row['say'], row['want']) for row in self.asked[0]],
                         [(1, 'The ship came closer.', 'a brig at sea'), (2, 'The cabin was empty.', 'an empty cabin')])
        self.assertEqual(self.painted, [['a two-masted sailing ship at sea, 1872']])
        self.assertEqual([row['path'] for row in self.asked[1]], [self.paths[2]])   # The new one is looked at too.
        self.assertEqual(self.files, ['photo.jpg', self.paths[2], self.paths[2], self.paths[1], None])
        self.assertIn('painted 1 again.', note)

    def test_wrong_twice_or_not_painted_at_all_goes(self):
        note = self.judge({1: {'why': 'x', 'paint': ''}, 2: {'why': 'y', 'paint': 'a bunk'}}, {1: {'why': 'x', 'paint': ''}}, made=[self.paths[2], None])
        self.assertEqual(self.painted, [['a brig at sea', 'a bunk']])   # No better words: the old ones once more.
        self.assertEqual(self.files, ['photo.jpg', None, None, None, None])
        self.assertIn('2 of them stayed wrong', note)

    def test_nothing_wrong_or_a_look_that_fails_changes_nothing(self):
        before = list(self.files)
        self.assertEqual(self.judge({}), '')
        self.assertEqual(self.judge(autopilot.AIError('CLAUDE_RUN_HARD_CAP')), '')
        self.assertEqual((self.files, self.painted), (before, []))
        self.assertIn('painted 1 again.', self.judge({2: {'why': 'x', 'paint': 'a bunk'}}, autopilot.AIError('down')))
        self.assertEqual(self.files[3], self.paths[2])   # The second look failed: the new one stays.

    def test_claude_is_shown_the_paintings_with_their_sentences(self):
        rows = [{'number': 1, 'path': self.paths[0], 'say': 'The ship came closer.', 'want': 'a brig at sea'}]
        engine = Engine({'wrong': [{'number': 1, 'why': 'a  steamer', 'paint': 'a sailing ship'}, {'number': 9, 'why': 'x', 'paint': 'y'}, {'number': True}, 'x']})
        self.assertEqual(lookover.look_at_painted(engine, {'title': 'Mary Celeste', 'era': '1872', 'story': True}, rows),
                         {1: {'why': 'a steamer', 'paint': 'a sailing ship'}})
        text, options = engine.asked[0]
        self.assertIn('The ship came closer.', text)
        self.assertEqual((options['step'], len(options['images'])), ('painted', 1))


class FilmsFetchedAlone(unittest.TestCase):
    def setUp(self):
        import json
        from PIL import Image
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ('old', 'new'):
            (self.folder / 'index').mkdir(exist_ok=True)
            (self.folder / 'thumbs' / name).mkdir(parents=True)
            shots = [{'start': n * 5.0, 'end': n * 5.0 + 4.0} for n in range(3)]
            for n in range(3):
                Image.new('RGB', (160, 120), (n * 60, 0, 0)).save(self.folder / 'thumbs' / name / f'{n}.jpg')
            (self.folder / 'index' / f'{name}.json').write_text(json.dumps({'id': name, 'title': name, 'year': 1921, 'theme': 'story', 'file': f'{name}.mp4', 'shots': shots}))
        (self.folder / 'review.json').write_text(json.dumps({'old': {'drop': []}}))

    def test_every_shot_is_looked_at_once_and_the_bad_ones_are_written_down(self):
        import json
        self.assertEqual([film['id'] for film in lookover.unseen_films(self.folder)], ['new'])
        engine = Engine({'drop': [{'number': 2, 'why': 'a title card'}, {'number': 40, 'why': 'x'}], 'later': [{'film': 'new', 'year': 1935}, {'film': 'old', 'year': 1950}]})
        self.assertEqual(lookover.look_at_films(engine, self.folder), {'new': 1})
        note = json.loads((self.folder / 'looked.json').read_text(encoding='utf-8'))
        self.assertEqual((note['new']['drop'], note['new']['year'], list(note)), ([5.0], 1935, ['new']))
        self.assertEqual(engine.asked[0][1]['step'], 'look')
        self.assertEqual(lookover.look_at_films(Engine(), self.folder), {})   # Nothing is left to look at, and nothing is asked.

    def test_film_of_what_a_sentence_says_is_done(self):
        import json
        import numpy as np
        import oldfilm
        np.savez(self.folder / 'index' / 'old.npz', vectors=np.eye(3, 8, dtype=np.float32))
        (self.folder / 'old.mp4').write_bytes(b'x')
        (self.folder / 'review.json').write_text(json.dumps({'old': {'drop': [5.0], 'only': 'parachut', 'act': 'jump.*plane', 'order': [10.0, 5.0, 0.0]}}))
        shelf = lambda year: oldfilm.OldFilm(self.folder / 'cache', folder=self.folder, year=year)  # noqa: E731
        self.assertEqual([clip['shot'] for clip in shelf(1922).acts('They jump from the plane.')], [2, 0])   # In a person's order, without what they dropped.
        self.assertEqual(shelf(1922).acts('They walk home.'), [])
        self.assertEqual(shelf(1850).acts('They jump from the plane.'), [])

    def test_the_jump_in_the_library_is_for_a_jump(self):
        import json
        import re
        notes = json.loads((Path(__file__).resolve().parents[1] / 'assets/film_library/review.json').read_text(encoding='utf-8'))
        act = notes['1944-6_Battle_For_Rome']['act']
        for said, does in (('So the men go out of the plane one after another with their parachutes, and Rip goes too.', True), ('The crew bailed out at two in the morning.', True),
                           ('He put on a parachute and jumped.', True), ('His brother bailed him out of jail.', False), ('She bailed out her son for ten dollars.', False),
                           ("His parachute hadn't fully opened.", False), ('He goes out to buy bread.', False), ('So when they jumped they were four hundred miles inland.', False)):
            self.assertEqual(bool(re.search(act, said, re.I)), does, said)

    def test_what_nobody_looked_at_is_not_shown(self):
        import json
        import numpy as np
        import oldfilm
        for name in ('old', 'new'):
            np.savez(self.folder / 'index' / f'{name}.npz', vectors=np.eye(3, 8, dtype=np.float32))
            (self.folder / f'{name}.mp4').write_bytes(b'x')
        films = lambda: (lambda shelf: (shelf.load(), sorted(shelf.films))[1])(oldfilm.OldFilm(self.folder / 'cache', folder=self.folder, year=1921))  # noqa: E731
        self.assertEqual(films(), ['old'])
        self.assertEqual(lookover.look_at_films(None, self.folder), {})
        self.assertEqual(films(), ['old'])
        (self.folder / 'looked.json').write_text(json.dumps({'new': {'drop': [5.0]}}))
        self.assertEqual(films(), ['new', 'old'])
        shelf = oldfilm.OldFilm(self.folder / 'cache', folder=self.folder, year=1921)
        shelf.load()
        self.assertEqual([shot['off'] for shot in shelf.films['new']['shots']], [False, True, False])


class TheFinderListens(unittest.TestCase):
    def test_a_pair_that_did_not_belong_is_not_made_again(self):
        candidate = NS(page_url='https://p/a')
        self.assertFalse(archive.ArchiveFinder._fill_pair(candidate, NS(index=3), {'looked_out': {'pairs': [['https://p/a', 3]]}}))

    def test_a_story_goes_on_alone_unless_the_owner_wants_to_see_the_plan(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {'STORY_APPROVAL': ''}):
            self.assertFalse(story.waits())
        with patch.dict(os.environ, {'STORY_APPROVAL': '1'}):
            self.assertTrue(story.waits())


if __name__ == '__main__':
    unittest.main()
