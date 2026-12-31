"""A story video from the idea to the post kit, with every render and every Claude answer faked: the plan waits for the owner,
nothing is paid for twice, no card, caption or picture ever sees a [pause], and the edit gets one picture for every line."""
from copy import deepcopy
import json
from pathlib import Path
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import autopilot
from autopilot import AutopilotError, AutopilotService
from claude_ai import AIError
import longform
import test_autopilot_fear as fear_runs
from test_autopilot_fear import FakeBank, FakeVoice, SOUNDS
from test_story_fixture import CASE, FakeTeller, NAME, PLAN
import voice as voice_module
from youtuber import story

IDEA = {'id': 'abcdefabcdef', 'topic': 'The missing keepers of the Flannan Isles', 'angle': '', 'format': 'unsolved', 'genre': 'fear',
        'wiki_title': NAME}
WRITING = [f'Story scene {number}' for number in range(1, 8)]


class Bank(FakeBank):
    """The idea list, which also remembers who holds the idea."""

    def __init__(self, idea=IDEA, case_text=CASE):
        super().__init__(idea, case_text)
        self.held, self.log = '', []

    def next_and_reserve(self, niche, run_id):
        if self.idea is None or self.held:
            return None
        self.held = run_id
        return deepcopy(self.idea)

    def reserve(self, niche, idea_id, run_id, **options):
        if self.held and self.held != run_id:
            raise autopilot.TopicError('That idea is no longer in the list. Choose another one.', 409)
        self.held = run_id
        return deepcopy(self.idea)

    def release(self, niche, run_id):
        self.log.append(('release', run_id))
        self.held = '' if self.held == run_id else self.held

    def release_orphans(self, active):
        self.log.append(('orphans', set(active)))
        self.held = self.held if self.held in active else ''


class StoryRunCase(unittest.TestCase):
    """The app's own long-video path (fear niche, stock-footage look), with the renders faked as in test_autopilot_fear."""

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {'STORY_MODE': '1', 'STORY_APPROVAL': '1'}))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.voiced, self.asses, self.fetched, real_narrate, real_ass = [], [], [], voice_module.narrate, autopilot.chapter_ass

        def narrate(engine, lines, path, pauses=None):
            made = real_narrate(engine, lines, path, pauses)
            self.voiced.append({'given': list(lines), 'pauses': list(pauses or []), 'lines': made['lines'], 'words': made['words'],
                                'delivery': getattr(engine, 'delivery', 'plain')})
            return made

        def chapter_ass(*args, **options):
            text = real_ass(*args, **options)
            self.asses.append((deepcopy(args), deepcopy(options), text))
            return text

        def fetch(engine, pexels, chapter, *args, **options):
            self.fetched.append(deepcopy(chapter))
            return fear_runs.no_footage()

        for target, value in ((autopilot, {'render_chapter': fear_runs.fake_render_chapter, 'assemble_checked': fear_runs.fake_assemble,
                                           'check_video': lambda path, duration: {'duration': duration, 'size_mb': 1.0},
                                           'effects_track': lambda path, duration, events: path,
                                           'music_score': fear_runs.fake_music_score, 'narrate': narrate, 'chapter_ass': chapter_ass,
                                           # On a PC with the picture models installed the real ones would paint for minutes.
                                           'painter_ready': lambda *args: False, 'fit_ready': lambda *args: False}),
                              (AutopilotService, {'_fetch_chapter': staticmethod(fetch)})):
            for name, fake in value.items():
                self.enterContext(patch.object(target, name, fake))
        self.bank, self.engines, self.answers = Bank(), [], {}
        self.app = None

    def tearDown(self):
        if self.app is not None:
            self.app.close()

    def engine(self):
        self.engines.append(FakeTeller(self.answers))
        return self.engines[-1]

    def start(self) -> AutopilotService:
        """The app, or the app started again on the same folder."""
        if self.app is not None:
            self.app.close()
        self.app = AutopilotService(self.folder, engine_factory=self.engine, youtube_factory=self.no_youtube, pexels_factory=lambda: None,
                                    long_pexels_factory=lambda: object(), voice_factory=lambda voice_id, speed=None: FakeVoice(),
                                    sound_pack=lambda: SOUNDS, topics=self.bank, thumbnailer=fear_runs.fake_thumbnailer,
                                    thumb_matcher_factory=lambda: None)
        return self.app

    def no_youtube(self):
        raise AssertionError('A story comes from the idea list: YouTube is not asked.')

    def until(self, run_id: str, *wanted) -> dict:
        deadline = time.monotonic() + 60
        while (run := self.app.snapshot(run_id))['status'] not in wanted:
            if time.monotonic() > deadline or (run['status'] in ('ready', 'error', 'waiting')):
                raise AssertionError(f'{run["status"]} instead of {wanted}: {run["message"]}')
            time.sleep(0.02)
        return run

    def begin(self) -> dict:
        self.start()
        return self.until(self.app.submit('ghost stories', kind='long', minutes=10, look='footage')['id'], 'waiting')

    def asked(self) -> list[str]:
        return [label for engine in self.engines for label in engine.labels()]


class WaitingPlanTests(StoryRunCase):
    def test_the_run_stops_at_the_plan_and_shows_it_in_plain_words(self):
        run = self.begin()
        self.assertEqual(self.asked(), ['Story fact sheet', 'Story plan'])
        self.assertIsNone(run['error'])
        self.assertIsNone(run['finished_at'])
        self.assertEqual(run['shorts'], [])
        card = run['approval']['plan']
        self.assertEqual((card['person'], card['last_detail'], len(card['scenes'])), ('Joseph Moore', PLAN['last_detail'], 7))
        self.assertEqual(sum(scene['big'] for scene in card['scenes']), 2)
        self.assertGreater(run['approval']['changes_left'], 0)
        self.assertEqual(self.bank.held, run['id'])  # The idea stays with it: no other run makes it.
        time.sleep(0.2)
        self.assertEqual(self.asked(), ['Story fact sheet', 'Story plan'])  # Nothing more is spent.

    def test_a_waiting_run_does_not_hold_up_the_queue(self):
        first = self.begin()
        self.bank.idea = {**IDEA, 'id': 'bbbbbbbbbbbb'}
        self.bank.held = ''
        second = self.app.submit('ghost stories', kind='long', minutes=10, look='footage')
        self.assertEqual(self.until(second['id'], 'waiting')['status'], 'waiting')
        self.assertEqual(self.app.snapshot(first['id'])['status'], 'waiting')

    def test_a_restart_leaves_it_waiting_and_approval_pays_for_nothing_twice(self):
        run = self.begin()
        self.start()  # The app was closed and opened again.
        again = self.app.snapshot(run['id'])
        self.assertEqual((again['status'], again['approval']['plan']), ('waiting', run['approval']['plan']))
        self.assertEqual(self.bank.held, run['id'])
        self.app.answer_plan(run['id'], 'approve')
        done = self.until(run['id'], 'ready')
        labels = self.asked()
        for label in ('Story fact sheet', 'Story plan', 'Story human pass', 'Story package', 'Story pictures', 'Long video fact check', *WRITING):
            self.assertEqual(labels.count(label), 1, label)
        # What was paid before the restart is part of this video's cost, and of its cap.
        self.assertAlmostEqual(done['ai']['estimated_cost_usd'], 0.1 * len(labels), places=3)

    def test_forty_later_runs_do_not_push_a_waiting_plan_out(self):
        run = self.begin()
        self.app.close()
        for number in range(45):
            made = self.folder / 'autopilot' / f'{number:032x}'
            made.mkdir()
            (made / 'run.json').write_text(json.dumps({'id': made.name, 'niche': 'x', 'status': 'ready', 'shorts': [], 'notes': [],
                                                       'created_at': f'2099-01-01T00:00:{number:02d}+00:00'}), encoding='utf-8')
        self.start()
        self.assertEqual(self.app.snapshot(run['id'])['status'], 'waiting')
        self.assertEqual(self.bank.held, run['id'])

    def test_a_change_is_one_new_plan_and_waits_again(self):
        run = self.begin()
        self.answers['Story plan'] = {**PLAN, 'opening': 'Joseph Moore stopped at the gate. It was shut.'}
        self.app.answer_plan(run['id'], 'change', 'Start at the gate instead.')
        changed = self.until(run['id'], 'waiting')
        self.assertEqual(self.asked(), ['Story fact sheet', 'Story plan', 'Story plan'])
        self.assertIn('Start at the gate instead.', self.engines[-1].asked[0]['prompt'])
        self.assertEqual(changed['approval']['plan']['opening'], 'Joseph Moore stopped at the gate. It was shut.')
        self.assertEqual(changed['approval']['round'], 1)

    def test_a_change_that_fails_keeps_the_plan_he_has_read(self):
        run = self.begin()
        self.answers['Story plan'] = {'person': {}, 'scenes': []}
        self.app.answer_plan(run['id'], 'change', 'Tell it from the sea.')
        kept = self.until(run['id'], 'waiting')
        self.assertEqual(kept['approval']['plan'], run['approval']['plan'])
        self.assertIn('The plan is as it was', kept['approval']['problem'])

    def test_changes_have_an_end_and_wrong_answers_are_refused(self):
        run = self.begin()
        for _ in range(story.CHANGE_ROUNDS):
            self.app.answer_plan(run['id'], 'change', 'Again, please.')
            self.until(run['id'], 'waiting')
        with self.assertRaises(AutopilotError):
            self.app.answer_plan(run['id'], 'change', 'Once more.')
        for action, text in (('change', ''), ('sing', ''), ('go_on', '')):
            with self.assertRaises(AutopilotError):
                self.app.answer_plan(run['id'], action, text)
        self.app.answer_plan(run['id'], 'approve')
        with self.assertRaises(AutopilotError):
            self.app.answer_plan(run['id'], 'approve')
        self.until(run['id'], 'ready')

    def test_a_dropped_plan_gives_the_idea_back(self):
        run = self.begin()
        dropped = self.app.answer_plan(run['id'], 'drop')
        self.assertEqual((dropped['status'], self.bank.held), ('error', ''))

    def test_without_approval_the_run_goes_on_alone(self):
        with patch.dict(os.environ, {'STORY_APPROVAL': '0'}):
            self.start()
            run = self.until(self.app.submit('ghost stories', kind='long', minutes=10, look='footage')['id'], 'ready')
        self.assertTrue(run['approval']['approved'])

    def test_a_failure_in_the_middle_goes_on_from_the_last_finished_step(self):
        run = self.begin()
        self.answers['Story scene 4'] = [AIError('Story scene 4: the connection dropped.')]
        self.app.answer_plan(run['id'], 'approve')
        failed = self.until(run['id'], 'error')
        self.assertTrue(failed['can_go_on'])
        self.assertEqual(self.bank.held, '')
        self.app.answer_plan(run['id'], 'go_on')
        self.until(run['id'], 'ready')
        self.assertEqual([label for label in self.asked() if label in WRITING],
                         ['Story scene 1', 'Story scene 2', 'Story scene 3', 'Story scene 4', *WRITING[3:]])
        self.assertEqual(self.bank.held, run['id'])

    def test_no_source_stops_the_run_before_any_money(self):
        self.bank.case_text = ''
        self.start()
        run = self.until(self.app.submit('ghost stories', kind='long', minutes=10, look='footage')['id'], 'error')
        self.assertIn('Nothing was spent', run['error'])
        self.assertEqual(self.asked(), [])


WRONG = {'part': 'script', 'verdict': 'contradicted', 'evidence': 'the sources say otherwise', 'fix': ''}


class WrongFactTests(StoryRunCase):
    """What the fact check calls wrong is mended, taken out, or the video is not voiced. It is never only a note."""

    def told(self, answer, *, until='ready'):
        run = self.begin()
        self.answers['Long video fact check'] = answer
        self.app.answer_plan(run['id'], 'approve')
        return self.until(run['id'], until)

    def go_on(self, run, until='ready'):
        self.app.answer_plan(run['id'], 'go_on')
        return self.until(run['id'], until)

    def test_a_fact_check_that_fails_stops_the_run_and_go_on_asks_for_it_alone(self):
        failed = self.told([AIError('the connection dropped'), AIError('the connection dropped')], until='error')
        self.assertEqual((failed['can_go_on'], self.voiced), (True, []))
        before = len(self.asked())
        done = self.go_on(failed)
        self.assertEqual(self.asked()[before:], ['Long video fact check', 'Story pictures'])
        self.assertTrue(done['facts_checked'])

    def test_a_wrong_ending_stops_the_run_before_the_voice(self):
        row = {**WRONG, 'chapter': 7, 'claim': "McArthur's oilskins were still hanging on their peg."}
        self.answers['Story line repair'] = {'lines': []}
        failed = self.told({'claims': [row]}, until='error')
        self.assertIn('the end of this story is wrong', failed['error'])
        self.assertEqual((failed['can_go_on'], self.voiced), (True, []))
        # "Go on" is his word that the line may be said again. An answer that changes nothing keeps the video unvoiced.
        again = self.go_on(failed, 'error')
        self.assertIn('could not be corrected', again['error'])
        self.assertEqual((self.voiced, self.asked().count('Long video fact check')), ([], 1))

    def test_a_wrong_held_moment_is_said_again_in_one_small_request(self):
        def mended(prompt):
            number = next(line.split('.')[0] for line in prompt.splitlines() if 'The grate was full of cold ashes.' in line)
            return {'lines': [{'line': int(number), 'text': 'There was nothing in the grate at all.'}]}
        real = FakeTeller.ask_json

        def ask_json(engine, system, prompt, schema, **options):
            if options.get('label') == 'Story line repair':
                engine.answers['Story line repair'] = mended(prompt)
            return real(engine, system, prompt, schema, **options)
        with patch.object(FakeTeller, 'ask_json', ask_json):
            done = self.told({'claims': [{**WRONG, 'chapter': 4, 'claim': 'The grate was full of cold ashes.'}]})
        script = done['shorts'][0]['script']
        self.assertIn('There was nothing in the grate at all.', script)
        self.assertNotIn('cold ashes', script)
        self.assertEqual(done['shorts'][0]['check_first'], [])
        self.assertTrue(any('Said again' in note for note in done['notes']))

    def test_a_wrong_line_that_stays_is_said_first_everywhere(self):
        """A claim about the title that no candidate can replace: the page and the post kit do not say "ready to upload"."""
        done = self.told({'claims': [{**WRONG, 'part': 'chapter_title', 'chapter': 0, 'claim': '160 steps'}]})
        self.assertEqual(len(done['shorts'][0]['check_first']), 1)
        self.assertNotIn('ready to upload', done['message'])
        kit = (self.folder / 'autopilot' / done['id'] / 'post1.txt').read_text(encoding='utf-8')
        # No picture at all was found in this fake run, and that is said before it: the first two lines are the warnings.
        self.assertTrue(kit.startswith('DO NOT UPLOAD YET: only 0% real pictures'))
        self.assertTrue(kit.splitlines()[1].startswith('CHECK BEFORE UPLOAD'))


class RepeatedStoryTests(StoryRunCase):
    def test_a_story_already_told_is_not_paid_for_twice(self):
        class Ledger:
            def check_script(self, *args, **options):
                return {'verdict': 'block', 'reason': 'the same story as "The empty lighthouse"', 'near_copies': []}
        run = self.begin()
        dropped = []
        with patch.object(AutopilotService, '_ledger', lambda app: Ledger()), \
                patch.object(AutopilotService, '_drop_idea', lambda app, run, niche, idea: dropped.append(idea['id'])):
            self.app.answer_plan(run['id'], 'approve')
            failed = self.until(run['id'], 'error')
        self.assertEqual(dropped, [IDEA['id']])
        self.assertFalse(failed['can_go_on'])
        self.assertNotIn('Story package', self.asked())


class FinishedStoryTests(StoryRunCase):
    def setUp(self):
        super().setUp()
        missing = patch.object(story, 'SAMPLE_FILE', Path(self.id()) / 'no_sample.txt')  # Whatever this PC has in youtuber/data.
        missing.start()
        self.addCleanup(missing.stop)
        run = self.begin()
        self.app.answer_plan(run['id'], 'approve')
        self.run_ = self.until(run['id'], 'ready')
        self.video = self.run_['shorts'][0]
        self.kept = json.loads((self.folder / 'autopilot' / run['id'] / 'story.json').read_text(encoding='utf-8'))

    def test_the_pause_marks_reach_the_voice_and_nothing_else(self):
        given = ' '.join(line for row in self.voiced for line in row['given'])
        self.assertEqual(given.count(story.PAUSE), 4)
        for row in self.voiced:
            self.assertNotIn('[', ' '.join(line['text'] for line in row['lines']) + ' '.join(word['word'] if 'word' in word else str(word)
                                                                                              for word in row['words']))
        for thing in (self.video['script'], json.dumps(self.video['seo']), json.dumps(self.fetched), json.dumps([ass for _, _, ass in self.asses], default=str)):
            self.assertNotIn('[pause', thing.lower())
        captions = (self.folder / 'autopilot' / self.run_['id'] / 'captions1.srt').read_text(encoding='utf-8')
        self.assertNotIn('pause', captions.lower())

    def test_the_held_silence_is_really_there(self):
        """About a second before the marked line, more than between any two other lines."""
        held = []
        for row in self.voiced:
            for number, line in enumerate(row['given']):
                if line.startswith(story.PAUSE) and number:
                    held.append(row['lines'][number]['start'] - row['lines'][number - 1]['end'])
        self.assertEqual(len(held), 4)
        for silence in held:
            self.assertGreaterEqual(silence, 0.9)
            self.assertLessEqual(silence, 1.35)

    def test_no_card_interrupts_the_story_and_no_chapter_is_spoken(self):
        starts = [chapter['start'] for chapter in self.video['chapters']]
        self.assertEqual(len(starts), 7)
        for title in (chapter['title'] for chapter in self.video['chapters'][1:]):
            self.assertIn(title, self.video['seo']['description'])  # The list in the description stays.
        for args, options, text in self.asses:
            self.assertNotIn('CHAPTER', str(text))
        # Without cards the video is as long as its narration: nothing is added where a chapter begins.
        spoken = sum(max(line['end'] for line in row['lines']) + row['pauses'][-1] for row in self.voiced)
        self.assertLess(self.video['duration'] - spoken, 2.0)

    def test_every_line_has_a_picture_and_every_segment_its_searches(self):
        parts = json.loads(next(self.folder.glob('autopilot/*/script1.json')).read_text(encoding='utf-8'))['parts'] if list(
            self.folder.glob('autopilot/*/script1.json')) else None
        chapters = parts['chapters'] if parts else self.fetched
        for chapter in chapters:
            for segment in chapter['segments']:
                self.assertEqual(len(segment['pictures']), len(segment['lines']))
                self.assertTrue(segment['visual'])
                self.assertEqual((segment['headline'], segment['bullets'], segment['caption']), ('', [], ''))

    def test_the_older_playbook_is_not_asked(self):
        for label in self.asked():
            self.assertTrue(label.startswith('Story') or label == 'Long video fact check', label)
        for engine in self.engines:
            for row in engine.asked:
                self.assertNotIn('<youtuber>', row['system'])
        self.assertNotIn('youtuber', self.run_)
        self.assertEqual((self.video['open_loops'], self.video['promises'], self.video['opening']), ([], [], {}))
        self.assertNotIn('ubscribe', self.video['script'])

    def test_the_story_is_kept_with_its_report(self):
        self.assertEqual(self.video['story']['last_detail'], PLAN['last_detail'])
        self.assertEqual(self.video['story']['pauses'], 4)
        self.assertEqual(self.video['story']['faults_left'], 0)
        self.assertIn(story.NO_SAMPLE_NOTE, self.run_['notes'])
        self.assertTrue(self.video['chill_beats'] and all(row['found'] for row in self.video['chill_beats']))
        self.assertIn('Flannan Isles', self.video['title'])

    def test_the_whole_sheet_is_in_every_writing_request_and_the_scenes_follow_each_other(self):
        rows = {row['label']: row['prompt'] for engine in self.engines for row in engine.asked}
        for number in range(1, 8):
            prompt = rows[f'Story scene {number}']
            self.assertIn('A canary in its cage was still alive.', prompt)
            self.assertNotIn('William Ross', prompt)  # Thrown away: no source has him.
        self.assertIn('He asked for the boat, and he said he\'d go up by himself.', rows['Story scene 3'])
        self.assertIn('do not tell it or hint at it', rows['Story scene 4'])
        first = [row['prompt'].split('</video_plan>')[0] for engine in self.engines for row in engine.asked if row['label'].startswith('Story scene')]
        self.assertEqual(len(set(first)), 1)  # One cached prefix.


class OlderWayTests(StoryRunCase):
    def test_story_mode_off_is_the_older_way(self):
        with patch.dict(os.environ, {'STORY_MODE': '0'}):
            engine, bank, made = fear_runs.fear_run()
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertTrue(engine.plan_requests())


if __name__ == '__main__':
    unittest.main()
