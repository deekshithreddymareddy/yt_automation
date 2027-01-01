"""What the creator types (a topic or a small prompt) and the History page. Fakes only: no network, no credits."""
import json
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_topicbank_fear as fear
from autopilot import AutopilotService
import main
from main import JOB_FILE
from scriptwriter import wish_block, write_shorts
from test_autopilot import ScriptEngine, WebAutopilotTests as WebCase, short_item
import topicbank
from topicbank import TopicError

PAGE = (Path(__file__).resolve().parent.parent / 'static' / 'index.html').read_text(encoding='utf-8')


class TypedTopicTests(fear.FearBankCase):
    def typed(self, text, genre='fear', **found):
        with patch.dict(fear.SEARCH, {query.replace('_', ' '): title for query, title in found.items()}):
            return self.bank.typed(fear.NICHE, text, genre, self.wiki)

    def test_a_true_story_gets_its_article_and_passes_the_gate(self):
        idea = self.typed('Tell the story of the Mary Celeste', mary_celeste='Mary Celeste', the_mary_celeste='Mary Celeste')['idea']
        self.assertEqual((idea['topic'], idea['wiki_title']), ('The Mary Celeste', 'Mary Celeste') if idea['topic'].startswith('The') else ('Tell the story of the Mary Celeste', 'Mary Celeste'))
        self.assertTrue(self.bank.reserve(fear.NICHE, idea['id'], 'a' * 32))

    def test_a_long_prompt_is_a_topic_and_how_to_tell_it(self):
        text = ('The keepers who vanished from the Flannan Isles Lighthouse, through the captain of the relief ship who found the '
                'door closed and had to tell their families what he saw')
        idea = self.typed(text, flannan_isles_lighthouse='Flannan Isles Lighthouse')['idea']
        self.assertEqual(idea['topic'], 'The keepers who vanished from the Flannan Isles Lighthouse')
        self.assertTrue(idea['angle'].startswith('through the captain of the relief ship'))

    def test_the_same_story_typed_twice_is_the_same_idea(self):
        first = self.typed('The Mary Celeste', the_mary_celeste='Mary Celeste')['idea']
        again = self.typed('The Mary Celeste', the_mary_celeste='Mary Celeste')['idea']
        self.assertEqual(first['id'], again['id'])

    def test_no_article_and_an_unsafe_story_are_refused_in_words(self):
        with self.assertRaisesRegex(TopicError, 'No Wikipedia article'):
            self.typed('a doll nobody ever heard of')
        with self.assertRaisesRegex(TopicError, 'cannot be made'):
            self.typed('Example Hall', example_hall='Example Hall')  # A child victim.
        self.assertEqual(self.saved()['ideas'], [])

    def test_a_kind_of_story_is_not_a_story_to_tell(self):
        # 1 January 2027: "horror crime" found "Horror fiction" (a literary genre) and a true story was written from it.
        self.wiki.articles['Horror fiction'] = {'about': 'Literary genre', 'class': 'B', 'length': 60_000,
                                                'cats': ['Horror fiction', 'Horror genres'], 'views': fear.months(15_000)}
        with self.assertRaisesRegex(TopicError, '"Horror fiction" is a kind of story, not one story. Name the person, place or case'):
            self.typed('horror crime', horror_crime='Horror fiction')
        self.assertEqual(self.saved()['ideas'], [])

    def test_a_kind_of_story_that_passed_before_the_rule_is_refused_too(self):
        # The list still held it as checked, so the same words went through once more.
        self.wiki.articles['Horror fiction'] = {'about': 'Japanese legend', 'class': 'B', 'length': 60_000, 'cats': [], 'views': fear.months(15_000)}
        self.typed('horror crime', horror_crime='Horror fiction')
        path = next(path for path in self.bank.folder.glob('*.json') if not path.name.startswith('_'))
        path.write_text(path.read_text(encoding='utf-8').replace('Japanese legend', 'Literary genre'), encoding='utf-8')
        cache = self.bank.folder / topicbank.FEAR_CACHE
        cache.write_text(cache.read_text(encoding='utf-8').replace('Japanese legend', 'Literary genre'), encoding='utf-8')
        with self.assertRaisesRegex(TopicError, '"Horror fiction" is a kind of story, not one story'):
            self.typed('horror crime', horror_crime='Crime')   # Whatever the search finds this time.
        self.assertEqual(self.saved()['ideas'], [])

    def test_the_article_that_bears_the_name_is_taken_before_one_that_shares_a_word(self):
        answers = {'The Green Man of Pennsylvania': ['Shields Green', 'Green Man'], 'The vanishing hitchhiker': ['Vanishing Point (1971 film)'],
                   'Winchester Mystery House: ghost maze?': ['Ghost maze (film)', 'House', 'List of ghosts', 'Winchester Mystery House']}

        def query(params, lookup, pages=1):
            return [{'search': [{'title': title} for title in answers.get(params['srsearch'], [])]}], False

        with patch.object(self.bank, '_query', query):
            self.assertEqual(self.bank.find_article('The Green Man of Pennsylvania'), 'Green Man')
            self.assertEqual(self.bank.find_article('Winchester Mystery House: ghost maze?'), 'Winchester Mystery House')
            self.assertEqual(self.bank.find_article('The vanishing hitchhiker'), 'Vanishing Point (1971 film)')   # Typed: shown to the creator.
            self.assertEqual(self.bank._find_article('The vanishing hitchhiker', named=True), '')   # Picked by the app: not taken.

    def test_an_explainer_needs_no_article(self):
        idea = self.bank.typed('personal finance', '5 money habits that keep people poor', 'explainer', self.wiki)['idea']
        self.assertEqual(idea['topic'], '5 money habits that keep people poor')
        self.assertEqual(self.wiki.calls, [])


class WishTests(unittest.TestCase):
    def test_the_wish_reaches_the_writer_and_nothing_changes_without_one(self):
        plain, wished = ScriptEngine({'shorts': [short_item(1)]}), ScriptEngine({'shorts': [short_item(1)]})
        write_shorts(plain, 'space facts', 1, [])
        write_shorts(wished, 'space facts', 1, [], wish='why Venus spins <b>backwards</b>')
        self.assertNotIn('creator_request', plain.prompts[0][1])
        self.assertTrue(wished.prompts[0][1].startswith(plain.prompts[0][1]))
        self.assertIn('<creator_request>\nwhy Venus spins b backwards /b\n</creator_request>', wished.prompts[0][1])
        self.assertEqual(wish_block('  '), '')


class HistoryTests(WebCase):
    # Only the tests below: the parent's own run in test_autopilot.
    test_start_follow_download_and_mark_posted = test_bad_requests_are_explained = None

    def finished(self, client, **body):
        response = client.post('/api/autopilot', json={'niche': 'space facts', 'count': 1, 'voice': 'af_heart', **body})
        self.assertEqual(response.status_code, 202, response.text)
        deadline = time.monotonic() + 10
        while (run := client.get(f'/api/autopilot/{response.json()["id"]}').json())['status'] not in ('ready', 'error'):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)
        return run

    def test_a_typed_short_is_about_the_topic_and_is_listed(self):
        client = self.client()
        run = self.finished(client, topic='  why Venus   spins backwards ')
        self.assertEqual((run['status'], run['wish'], run['genre']), ('ready', 'why Venus spins backwards', 'explainer'))
        data = client.get('/api/history').json()
        self.assertEqual((len(data['runs']), data['clips'], data['jobs']), (1, [], []))
        row = data['runs'][0]
        self.assertEqual((row['id'], row['kind'], row['status'], row['ready'], row['posted']), (run['id'], 'shorts', 'ready', 1, False))
        self.assertEqual(row['title'], run['shorts'][0]['seo']['title'])
        self.assertNotIn('shorts', row)  # Light rows: the whole run is asked for when it is opened.
        self.assertEqual(row['edit_faults'], 0)

    def test_a_typed_long_video_becomes_its_idea(self):
        client, asked = self.client(), {}
        # Whether Claude is on is said here, not left to the machine: the test once passed only on a PC with a key in its environment.
        with patch.object(self.service, 'typed_idea', return_value='0123456789ab') as typed, \
                patch.object(self.service, 'submit', side_effect=lambda *args, **options: asked.update(options) or {'id': 'x'}) as submit:
            with patch.object(main, 'claude_allowed', return_value=False):
                refused = client.post('/api/autopilot', json={'niche': 'stories', 'kind': 'long', 'topic': 'The Mary Celeste'})
            self.assertEqual((refused.status_code, refused.json()['detail']), (503, 'Making a video uses Claude, which is off here'))
            typed.assert_not_called()   # Nothing is looked up and nothing is started without Claude.
            submit.assert_not_called()
            with patch.object(main, 'claude_allowed', return_value=True):
                response = client.post('/api/autopilot', json={'niche': 'stories', 'kind': 'long', 'topic': 'The Mary Celeste'})
        self.assertEqual(response.status_code, 202, response.text)
        typed.assert_called_once_with('stories', 'The Mary Celeste', 'fear')  # The topic's own words set the style.
        self.assertEqual((asked['topic_id'], asked['wish'], asked['genre']), ('0123456789ab', 'The Mary Celeste', 'fear'))

    def test_a_short_topic_is_refused(self):
        self.assertEqual(self.client().post('/api/autopilot', json={'niche': 'space', 'topic': 'x'}).status_code, 422)

    def test_clips_from_before_a_restart_are_listed(self):
        client = self.client()
        root = client.app.state.jobs.media_root
        old, new = root / ('a' * 32), root / ('b' * 32)
        for folder in (old, new, root / 'not-a-job', root / ('c' * 32)):
            folder.mkdir(parents=True)
        (old / 'clip1.mp4').write_bytes(b'one'); (old / 'clip1_title.txt').write_text('A title', encoding='utf-8')
        (new / 'clip1.mp4').write_bytes(b'two')
        (new / JOB_FILE).write_text(json.dumps({'source_name': 'My podcast', 'created_at': '2099-01-01T00:00:00+00:00', 'clips': [{'title': 'Kept', 'url': 'u'}]}), encoding='utf-8')
        clips = client.get('/api/history').json()['clips']
        self.assertEqual([(row['title'], row['clips'][0]['title']) for row in clips], [('My podcast', 'Kept'), ('A title', 'A title')])
        self.assertEqual(client.get(clips[1]['clips'][0]['url']).content, b'one')
        self.assertEqual(client.get(f'/outputs/{"b" * 32}/{JOB_FILE}').status_code, 404)  # Never served.

    def test_a_shared_link_sees_no_history(self):
        response = self.client(public_origin='https://test-8000.inc1.devtunnels.ms').get('/api/history')
        self.assertEqual(response.status_code, 403, response.text)


class NotReadyTests(unittest.TestCase):
    def test_a_video_that_failed_the_edit_check_is_not_listed_as_ready(self):
        run = {'id': 'a' * 32, 'kind': 'long', 'status': 'ready', 'niche': 'stories',
               'shorts': [{'status': 'ready', 'title': 'One house for a minute', 'edit_counts': {'fail': 2, 'warn': 3}}]}
        self.assertEqual(AutopilotService._history_row(run)['edit_faults'], 2)
        for counts in (None, {}, {'fail': 0}, {'fail': None}, 'two'):
            run['shorts'][0]['edit_counts'] = counts
            self.assertEqual(AutopilotService._history_row(run)['edit_faults'], 0, counts)
        self.assertIn("run.edit_faults ? ['warn', 'Needs a fix']", PAGE)
        self.assertIn('Not ready yet: the check of the edit found', PAGE)


class PageTests(unittest.TestCase):
    def test_long_videos_shorts_history_and_settings_are_separate_pages(self):
        for link in ('href="#long"', 'href="#shorts"', 'href="#history"', 'href="#settings"', 'href="/seo"'):
            self.assertIn(link, PAGE)
        self.assertIn("request('/api/history'", PAGE)
        self.assertIn('(data.runs || []).filter(isWorking)', PAGE)  # Finished videos stay off the making pages.
        self.assertNotIn('innerHTML', PAGE)

    def test_the_page_can_be_used_without_a_mouse_or_eyes(self):
        # A link past the menu that moves the focus and leaves the address (the hash is the page) alone.
        self.assertIn('<a class="skip-link" href="#main" id="skip-link">Skip to the page</a>', PAGE)
        self.assertIn('<main id="main" tabindex="-1">', PAGE)
        self.assertIn("event.preventDefault(); document.getElementById('main').focus();", PAGE)
        # Every page names itself in the tab, and a "ready" count is not wiped by a change of page.
        self.assertIn('function pageTitle() { return `${pages[page][0]} · Local Shorts`; }', PAGE)
        self.assertIn('if (!readyCount) document.title = pageTitle();', PAGE)
        # Every player says what it plays; a still beside its own title is hidden from a screen reader.
        players = [line for line in PAGE.splitlines() if "element('video')" in line]
        self.assertEqual(len(players), 5)
        self.assertEqual(PAGE.count("player.setAttribute('aria-label'"), 4)   # Clips, Shorts, the long video, the one with the host.
        self.assertIn("still.setAttribute('aria-hidden', 'true')", PAGE)

    def test_the_topic_travels_with_both_kinds(self):
        self.assertIn('wish ? {topic:wish} : {}', PAGE)
        self.assertEqual(PAGE.count('...about}'), 2)


if __name__ == '__main__':
    unittest.main()
