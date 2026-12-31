"""What a told story shows and says about itself: its real share is honest, its edit is the story's own, the archive is told
where and when every sentence plays, and a legend shows no person or page as if it were proof."""
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

import autopilot  # noqa: E402
from autopilot import AutopilotService, visuals_of  # noqa: E402
import longform  # noqa: E402
from test_story_run import StoryRunCase  # noqa: E402


def screen(**seconds) -> list[dict]:
    return [{'screen': seconds}]


class HonestShareTests(unittest.TestCase):
    def test_a_story_without_any_picture_never_passes(self):
        """178 s of the host alone once counted as 100% real pictures."""
        for bare in (('host',), ('other',), ()):
            shown = visuals_of(screen(host=178.0), bare)
            self.assertEqual((shown['real_of_pictures'], shown['real_enough'], shown['within_target']), (0.0, False, False))

    def test_the_host_nobody_planned_is_a_missing_picture(self):
        shown = visuals_of(screen(archive=60.0, host=40.0), ('host',))
        self.assertEqual((shown['real_of_pictures'], shown['real_enough']), (0.6, False))
        self.assertEqual(visuals_of(screen(archive=60.0, host=40.0), ())['real_of_pictures'], 1.0)  # Planned (STORY_HOST=ends).

    def test_coloured_backgrounds_count_and_a_drawn_map_does_not(self):
        self.assertFalse(visuals_of(screen(archive=60.0, other=40.0), ('other',))['real_enough'])
        self.assertTrue(visuals_of(screen(archive=90.0, other=12.0), ('host',))['real_enough'])

    def test_every_other_video_is_counted_as_before(self):
        self.assertEqual(visuals_of(screen(host=30.0, other=5.0))['real_of_pictures'], 1.0)


class PostKitTests(unittest.TestCase):
    PLAN = {'chapters': [{'title': 'The lamp that was not lit'}, {'title': 'The landing'}]}

    def test_a_story_has_no_intro_in_its_chapter_list(self):
        self.assertEqual(autopilot.chapter_list({**self.PLAN, 'story': {'person': 'x'}}, [0.0, 65.0]),
                         '0:00 The lamp that was not lit\n1:05 The landing')
        self.assertTrue(autopilot.chapter_list(self.PLAN, [0.0, 65.0]).startswith('0:00 Intro'))

    def kit(self, **seconds) -> str:
        video = {'seo': {'title': 'T', 'description': 'D', 'tags': [], 'hashtags': [], 'pinned_comment': 'P'}, 'check_facts': [],
                 'look': 'presenter', 'real_pictures': 9, 'visuals': visuals_of(screen(**seconds), ()), 'duration': 60.0}
        try:
            return autopilot.long_post_text({'id': 'a', 'niche': 'ghost stories', 'genre': 'fear', 'minutes': 10}, video)
        except KeyError as exc:  # The kit reads more of the record than this test cares about.
            self.fail(f'the test video lacks {exc}')

    def test_only_what_is_in_the_video_is_called_made_by_ai(self):
        text = self.kit(archive=60.0, ai=0.0, host=0.0)
        self.assertNotIn('presenter', text.lower().replace('the presenter look', ''))
        self.assertIn('The voice was made by AI (9 pictures are real archive pictures)', text)
        self.assertIn('answer Yes', text)
        self.assertIn('choose Yes. The voice is made by AI.', text)
        self.assertNotIn('pictures are made by AI', text)
        mixed = self.kit(archive=60.0, ai=10.0, host=0.0)
        self.assertIn('The voice and some pictures were made by AI', mixed)
        self.assertNotIn('The presenter', mixed)
        # With the host in it the line is the one it always was (explainers).
        self.assertIn('The presenter and some pictures were made by AI', self.kit(archive=60.0, ai=10.0, host=5.0))


class PictureTimeTests(unittest.TestCase):
    def test_the_record_says_whether_a_picture_is_of_the_storys_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.jpg'
            path.write_bytes(b'x')
            match = {'path': str(path), 'kind': 'photo', 'scores': {'tier': 'own', 'of_the_time': False, 'modern': True, 'label_year': None, 'fit': 0.4}}
            row = autopilot.real_record(match)
            self.assertEqual((row['of_the_time'], row['modern'], row['label_year'], row['tier']), (False, True, None, 'own'))
            self.assertNotIn('of_the_time', autopilot.real_record({**match, 'scores': {}}))

    def test_the_description_says_that_the_photos_are_modern(self):
        plan = {'title': 'T', 'description': 'D.', 'hashtags': [], 'tags': [], 'pinned_comment': 'P', 'thumbnail_text': 'x', 'disclaimer': autopilot.fearcheck.DISCLAIMER,
                'chapters': [{'title': 'One'}], 'genre': 'fear', 'topic': 'x', 'keyword': 'x', 'story': {'person': 'x'}}
        record = {'kind': 'photo', 'path': 'a.jpg', 'title': 'A coast', 'key': 'k', 'of_the_time': False, 'licence': {
            'title': 'A coast', 'author': 'Somebody', 'licence': 'CC0', 'file_page': 'https://example.org/a', 'source': 'Wikimedia Commons'}}
        for old, there in ((False, True), (True, False)):
            text = autopilot.long_seo(plan, [0.0], 'He went down.', '', '', [{**record, 'of_the_time': old}], ())['description']
            self.assertEqual(autopilot.fearcheck.MODERN_PHOTOS in text, there)


class Finder:
    """The archive, which remembers what it was asked and gives a fixed answer."""

    def __init__(self, found):
        self.found, self.story, self.lines, self.report = found, None, None, {}

    def plan_video(self, story, lines):
        self.story, self.lines = story, lines
        return (self.found * len(lines))[:len(lines)]


CHAPTERS = [{'segments': [{'lines': ['He went down.', 'The gate was shut.'], 'pictures': ['a landing', 'a gate']}], 'where': 'Eilean Mor',
             'when': '26 December 1900'}]


class ArchiveAskedTests(unittest.TestCase):
    def ask(self, plan: dict, found: list, wiki: str = 'Flannan Isles'):
        finder = Finder(found)
        app = AutopilotService.__new__(AutopilotService)
        asked = {}

        def factory(**options):
            asked.update(options)
            return finder

        with tempfile.TemporaryDirectory() as folder:
            app.root, app.archive_factory = Path(folder) / 'autopilot', factory
            state = app._start_archive({'id': 'a', 'niche': 'ghost stories'}, {'genre': 'fear', **plan}, CHAPTERS, wiki=wiki, matcher=object())
            self.assertTrue(state['done'].wait(10))
        return finder, state, asked

    def test_every_sentence_carries_its_scenes_place_and_time(self):
        rows = autopilot.picture_lines(CHAPTERS)[0]
        self.assertEqual({(row['where'], row['when']) for row in rows}, {('Eilean Mor', '26 December 1900')})
        plain = autopilot.picture_lines([{'segments': [{'lines': ['One.'], 'visual': 'x'}]}])
        self.assertEqual(plain, [[{'line': 'One.', 'picture': 'x'}]])
        finder, _, _ = self.ask({'story': {'person': 'x'}, 'places': ['Eilean Mor']}, [None])
        self.assertEqual(finder.lines[0]['where'], 'Eilean Mor')
        self.assertEqual(finder.story['places'], ['Eilean Mor'])

    def test_a_story_gets_the_longer_search(self):
        self.assertEqual(self.ask({'story': {'person': 'x'}}, [None])[2]['time_limit'], autopilot.ARCHIVE_SECONDS_STORY)
        self.assertEqual(self.ask({}, [None])[2]['time_limit'], autopilot.ARCHIVE_SECONDS)
        self.assertEqual(self.ask({'story': {'person': 'x'}}, [None], wiki='')[2]['time_limit'], autopilot.ARCHIVE_SECONDS_PLAIN)

    def test_a_legend_shows_its_places_and_nothing_that_looks_like_proof(self):
        place = {'path': 'a.jpg', 'kind': 'photo'}
        for other in ({**place, 'is_person': True}, {**place, 'victim': True}, {**place, 'kind': 'newspaper'},
                      {**place, 'scores': {'person': True}}):
            finder, state, _ = self.ask({'story': {'person': 'x'}, 'resolution': 'legend', 'people': [{'name': 'Mary Moon'}]}, [place, other])
            self.assertEqual(state['rows'], [[place, None]])
            self.assertEqual(finder.story['people'], [])
        finder, state, _ = self.ask({'resolution': 'legend'}, [place])  # The older script: nothing is asked, as before.
        self.assertIsNone(finder.story)


class StoryLookTests(StoryRunCase):
    def look(self, painter, hosted, look='footage', voice='af_heart', niche='ghost stories'):
        app = self.start()
        app.painter_factory = lambda: painter
        run = {'id': 'a' * 32, 'kind': 'long', 'niche': niche, 'genre': 'fear' if 'ghost' in niche else 'explainer', 'look': look,
               'voice': voice, 'notes': [], 'shorts': []}
        with patch.object(autopilot, 'host_ready', lambda: hosted), patch.object(app, '_save', lambda run: None):
            app._story_look(run)
        return run

    def test_stock_footage_becomes_the_story_edit(self):
        run = self.look(object(), True)
        self.assertEqual((run['look'], run['asked_look'], run['voice']), ('presenter', 'footage', autopilot.PRESENTER_VOICE))
        self.assertIn(autopilot.STORY_LOOK_NOTE, run['notes'])
        self.assertEqual(self.look(object(), True, voice='bm_george')['voice'], 'bm_george')  # A chosen voice stays.

    def test_without_the_picture_model_it_stays_and_says_so(self):
        for painter, hosted in ((None, True), (object(), False)):
            run = self.look(painter, hosted)
            self.assertEqual((run['look'], run['voice']), ('footage', 'af_heart'))
            self.assertIn(autopilot.STORY_FOOTAGE_NOTE, run['notes'])

    def test_other_videos_keep_the_look_they_asked_for(self):
        run = self.look(object(), True, niche='how bridges work')
        self.assertEqual((run['look'], run['notes']), ('footage', []))


if __name__ == '__main__':
    unittest.main()
