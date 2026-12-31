"""The faults the last review of the long fear video found, each with a small test: money (nothing over the cap, nothing paid
twice), facts (no line changes after the fact check, wrong lines are corrected), credits, maps, pictures on their own sentence.
Offline: fakes only, no Claude request, no video is encoded."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path[:0] = [str(HERE.parent), str(HERE)]

import autopilot  # noqa: E402
from autopilot import AutopilotService, fix_lines  # noqa: E402
import claude_ai  # noqa: E402
import fearcheck  # noqa: E402
import judge  # noqa: E402
import longform  # noqa: E402
import test_autopilot_fear as harness  # noqa: E402
import test_integration_autopilot as whole  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402
import test_youtuber_cards as cards_test  # noqa: E402
import test_youtuber_edit_run as edit_test  # noqa: E402
from youtuber import cards, cards_plan, cutplan, edit_run, gate, screen_text  # noqa: E402

SCHEMA = {'type': 'object', 'properties': {}}


def setUpModule():  # Many failures below are made on purpose.
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


def answer(text='{"ok": 1}'):
    return NS(content=[NS(type='text', text=text)], stop_reason='end_turn', model=claude_ai.MODEL,
              usage=NS(input_tokens=9000, output_tokens=4000, cache_read_input_tokens=0, cache_creation_input_tokens=0))


class SDK:
    """The SDK's streaming client: each entry of script is an answer, or an error raised while it streams."""

    def __init__(self, *script):
        self.script, self.asked = list(script), 0
        self.beta = NS(messages=NS(stream=lambda **body: self))

    def with_options(self, **options):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *more):
        return False

    def __next__(self):
        return 1

    def get_final_message(self):
        self.asked += 1
        row = self.script.pop(0)
        if isinstance(row, Exception):
            raise row
        return row


class MoneyTests(unittest.TestCase):
    def engine(self, *script, spent=0.0):
        self.sdk = SDK(*script)
        self.enterContext(mock.patch.object(claude_ai, '_sdk_client', return_value=self.sdk))
        self.enterContext(mock.patch.object(claude_ai, '_env_loaded', True))
        engine = claude_ai.ClaudeEngine(kind='long')
        engine.budget.spent = spent
        return engine

    @staticmethod
    def dropped():
        import httpx2
        return httpx2.ReadError('gone')

    def test_an_answer_lost_on_the_way_is_booked_and_asked_once_more(self):
        engine = self.engine(self.dropped(), answer())
        self.assertEqual(engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter', max_tokens=11000), {'ok': 1})
        self.assertEqual([call['stop_reason'] for call in engine.calls], ['lost', 'end_turn'])
        self.assertGreater(engine.calls[0]['cost_usd'], 0.05)
        self.assertAlmostEqual(engine.budget.spent, sum(call['cost_usd'] for call in engine.calls), places=5)
        self.assertAlmostEqual(engine.budget.reserved, 0.0)

    def test_an_answer_lost_twice_is_an_ordinary_claude_error(self):
        engine = self.engine(self.dropped(), self.dropped())
        with self.assertRaises(claude_ai.AIError):
            engine.ask_json('s', 'p', SCHEMA, effort='medium', step='chapter', max_tokens=11000)
        self.assertEqual((self.sdk.asked, len(engine.calls)), (2, 2))

    def test_a_lost_chapter_is_still_ahead_for_the_budget_guard(self):
        engine = self.engine(spent=0.5)
        guard = judge.Guard(engine, minutes=10)
        before = guard.mandatory_left()
        engine.calls.append({'step': 'chapter', 'label': 'Long video chapter 2', 'stop_reason': 'lost', 'output_tokens': 4250,
                             'model': claude_ai.MODEL, 'effort': 'medium', 'cost_usd': 0.12})
        self.assertAlmostEqual(guard.mandatory_left(), before, places=6)

    def test_a_call_without_a_step_may_not_cross_the_cap_of_a_guarded_video(self):
        engine = self.engine(answer(), spent=claude_ai.RUN_HARD_CAP - 0.05)
        engine.ahead = lambda step: 0.0
        with self.assertRaisesRegex(claude_ai.AIError, 'CLAUDE_RUN_HARD_CAP'):
            engine.ask_json('s', 'p', SCHEMA, max_tokens=3000, label='Footage picks 1')
        self.assertEqual(self.sdk.asked, 0)
        engine.budget.spent = 0.5
        self.assertEqual(engine.ask_json('s', 'p', SCHEMA, max_tokens=3000), {'ok': 1})

    def test_the_most_one_request_can_end_above_the_cap(self):
        # A request near the cap keeps a least number of tokens, so an answer that uses all of them ends a little above it.
        for step, tokens in (('factcheck', 8000), ('voice_fix', 4000), ('chapter', 11000), ('package', 4000)):
            engine = self.engine()
            cap = round(claude_ai.RUN_HARD_CAP * 100)
            for cents in range(cap - 100, cap):
                engine.budget.spent = cents / 100
                try:
                    route = engine.route_for(step, effort='low' if step in ('factcheck', 'voice_fix') else 'medium', max_tokens=tokens)
                except claude_ai.AIError:
                    continue
                total = engine.budget.spent + claude_ai.worst_cost(step, route.model, route.max_tokens)
                self.assertLessEqual(total, claude_ai.RUN_HARD_CAP + 0.07, (step, cents))

    def test_the_second_fear_plan_asks_the_guard(self):
        guard = NS(may_retry=lambda step: False)
        self.assertFalse(longform.may_retry(autopilot.NotedEngine(guard, 'note'), 'plan'))
        self.assertTrue(longform.may_retry(autopilot.NotedEngine(NS(), 'note'), 'plan'))

    def test_the_edit_switch_is_read_from_the_env_file(self):
        self.assertIn('EDIT_STYLE', claude_ai.ENV_KEYS)


def chapter(*lines, caption=''):
    return {'segments': [{'lines': list(lines), 'caption': caption}], 'words': sum(len(line.split()) for line in lines)}


class FactTests(unittest.TestCase):
    def test_wrong_and_unsupported_lines_take_the_checks_own_version(self):
        hook = 'Ten students cut their tent open from outside.'
        plan = {'opening': {'hook_line': hook}, 'chill_beats': [{'payoff_line': 'Nobody can explain the missing tongue.'}]}
        before = [chapter(hook, 'It was cold.', caption='10 students'), chapter('Nobody can explain the missing tongue.')]
        rows = [{'part': 'script', 'chapter': 1, 'claim': 'Ten students cut the tent open from outside', 'verdict': 'contradicted',
                 'fix': 'nine hikers cut their tent open from the inside'},
                {'part': 'script', 'chapter': 2, 'claim': 'Nobody can explain the missing tongue', 'verdict': 'unsupported',
                 'fix': 'Investigators still disagree about the missing tongue.'},
                {'part': 'script', 'chapter': 2, 'claim': 'The moon rose at four', 'verdict': 'contradicted', 'fix': 'It rose later that night.'}]
        after, mended = fix_lines(plan, before, rows)
        self.assertEqual(after[0]['segments'][0]['lines'], ['Nine hikers cut their tent open from the inside.', 'It was cold.'])
        self.assertEqual(after[1]['segments'][0]['lines'], ['Investigators still disagree about the missing tongue.'])
        self.assertEqual(plan['opening']['hook_line'], 'Nine hikers cut their tent open from the inside.')  # The edit looks for it.
        self.assertEqual(plan['chill_beats'][0]['payoff_line'], 'Investigators still disagree about the missing tongue.')
        self.assertEqual([row['claim'] for row in mended], [rows[0]['claim'], rows[1]['claim']])
        self.assertEqual(after[0]['words'], 12)
        self.assertEqual(before[0]['segments'][0]['lines'][0], hook)

    def test_an_instruction_is_never_said_aloud(self):
        rows = [{'part': 'script', 'chapter': 1, 'claim': 'The door was locked from inside', 'verdict': 'contradicted',
                 'fix': 'Say that the door was found open.'}]
        after, mended = fix_lines({}, [chapter('The door was locked from inside.')], rows)
        self.assertEqual((after[0]['segments'][0]['lines'], mended), (['The door was locked from inside.'], []))

    def test_wrong_text_on_the_screen_is_taken_off(self):
        rows = [{'part': 'script', 'chapter': 1, 'claim': 'on screen: 26 January 1959', 'verdict': 'contradicted',
                 'fix': 'The tent was found on 26 February 1959.'}]
        after, _ = fix_lines({}, [chapter('They found the tent.', caption='26 January 1959')], rows)
        self.assertEqual(after[0]['segments'][0]['caption'], '')

    def test_the_checker_reads_the_screen_and_lists_only_what_is_doubtful(self):
        plan = {'title': 'T', 'genre': 'fear', 'chapters': [{'title': 'One'}], 'wiki_title': 'Flannan Isles'}
        prompt = longform.fact_prompt(plan, [chapter('They found the tent.', caption='26 January 1959')], 'The case file text.')
        self.assertIn('They found the tent. [on screen: 26 January 1959]', prompt)
        self.assertIn('leave out what is supported', prompt)
        self.assertIn('secondary source', prompt)
        plain = longform.fact_prompt({**plan, 'genre': 'explainer'}, [chapter('A line.', caption='26 January 1959')])
        self.assertNotIn('on screen', plain)
        self.assertIn('At most 20 claims in all.', plain)

    def test_a_fact_check_that_was_cut_off_is_asked_again_only_with_room(self):
        plan = {'title': 'T', 'genre': 'fear', 'chapters': [{'title': 'One'}]}
        for room, asked in ((True, 2), (False, 1)):
            calls = []

            def ask_json(*args, **options):
                calls.append(options)
                if len(calls) == 1:
                    raise claude_ai.AIError('the response was cut off at max_tokens.')
                return {'claims': []}
            engine = NS(ask_json=ask_json, name='claude', may_retry=lambda step: room)
            if room:
                self.assertEqual(longform.fact_check(engine, plan, [chapter('A line.')], strict=True), [])
            else:
                with self.assertRaises(claude_ai.AIError):
                    longform.fact_check(engine, plan, [chapter('A line.')], strict=True)
            self.assertEqual(len(calls), asked)

    def test_a_correction_with_a_new_figure_or_name_is_not_trusted(self):
        self.assertEqual(gate.new_facts('Nine men left in 1959.', 'Nine men left Ivdel in 1959, 14 days late.', 'Ivdel is a town.'), {'14'})
        self.assertEqual(gate.new_facts('It held 1,701 barrels.', 'It held 1701 barrels.'), set())
        self.assertEqual(gate.new_facts('The man left.', 'The man, said Captain Morehouse, left.'), {'Captain', 'Morehouse'})

    def test_no_line_changes_after_the_fact_check(self):
        order = []

        def spy(name):
            real = getattr(AutopilotService, name)

            def call(self, *args, **options):
                order.append(name)
                return real(self, *args, **options)
            return mock.patch.object(AutopilotService, name, call)
        with spy('_review'), spy('_voice_gate'), spy('_history_gate'), spy('_fact_check'):
            made = whole.run_long(whole.fear_engine(), whole.FakeBank([whole.FEAR_IDEA]))
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertEqual(order, ['_review', '_voice_gate', '_history_gate', '_fact_check'])

    def history(self, verdicts, room=True, copies=()):
        """_history_gate over three chapters: (the chapters rewritten, the final chapters)."""
        service, asked = AutopilotService.__new__(AutopilotService), []
        chapters = [chapter(f'This is line {number}.') for number in range(3)]
        verdicts = iter(verdicts)
        service._ledger = lambda: NS(check_script=lambda text, kind, exclude_run: next(verdicts))
        service._note = lambda run, notes: None

        def rewrite(engine, plan, index, *more, **options):
            asked.append(index)
            return chapter('A new line.')
        with mock.patch.object(autopilot, 'rewrite_chapter', rewrite), \
                mock.patch.object(autopilot.voice_gate, 'copies_example', lambda one, plan, index, count: index in copies and
                                  'new' not in one['segments'][0]['lines'][0]):
            out, _ = service._history_gate({'id': 'r', 'genre': 'fear'}, NS(may_retry=lambda step: room), {'genre': 'fear'}, chapters,
                                           [9, 9, 9], 'n', True, 150, lambda index: None)
        return asked, [one['segments'][0]['lines'][0] for one in out]

    def test_one_sentence_of_an_older_video_is_rewritten_while_there_is_room(self):
        warn = {'verdict': 'warn', 'reason': '1 sentence', 'near_copies': [{'sentence': 'This is line 1.'}]}
        fine = {'verdict': 'pass', 'near_copies': []}
        self.assertEqual(self.history([warn, fine]), ([1], ['This is line 0.', 'A new line.', 'This is line 2.']))
        self.assertEqual(self.history([warn, warn], room=False)[0], [])  # The fact check's room comes first.
        self.assertEqual(self.history([fine]), ([], ['This is line 0.', 'This is line 1.', 'This is line 2.']))

    def test_a_chapter_that_copied_an_example_is_rewritten(self):
        fine = {'verdict': 'pass', 'near_copies': []}
        self.assertEqual(self.history([fine, fine], copies=(2,))[0], [2])


class PaidOnceTests(unittest.TestCase):
    """A script whose video failed is used by the next run of the same kind."""

    def test_the_script_of_a_failed_video_is_used_again(self):
        engine = harness.LabelEngine([fear_fixtures.fear_item()], harness.fear_chapter)
        broken = [True]

        def assemble(**options):
            if broken[0]:
                raise RuntimeError('ffmpeg failed')
            return harness.fake_assemble(**options)
        lengths = {}

        def render_studio(**options):
            lengths[str(options['output'])] = options['duration']
            return {'file': str(options['output']), 'encoder': 'fake', 'duration': options['duration'], 'scenes': 1}

        def paint(painter, one, *more, **options):
            return autopilot.Pictures([None] * sum(len(segment['lines']) for segment in one['segments']))
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(autopilot, 'host_ready', lambda: True), \
                mock.patch.object(autopilot, 'render_studio', render_studio), \
                mock.patch.object(autopilot, 'host_schedule', lambda *args, **options: []), \
                mock.patch.object(autopilot, 'probe', lambda path: {'format': {'duration': str(lengths[str(path)])}}), \
                mock.patch.object(autopilot, 'assemble_checked', assemble), \
                mock.patch.object(autopilot, 'check_video', lambda path, duration: {'duration': 600.0, 'size_mb': 1.0}), \
                mock.patch.object(autopilot, 'effects_track', lambda path, duration, events: path), \
                mock.patch.object(autopilot, 'music_score', harness.fake_music_score), \
                mock.patch.object(AutopilotService, '_paint_chapter', staticmethod(paint)), \
                mock.patch.object(AutopilotService, '_edit_plan', lambda self, *args: None), \
                mock.patch.object(longform, 'opening_model', return_value=''):
            service = AutopilotService(Path(folder), engine_factory=lambda: engine, youtube_factory=lambda: None,
                                       pexels_factory=lambda: None, long_pexels_factory=lambda: None,
                                       painter_factory=lambda: NS(close=lambda: None),
                                       voice_factory=lambda voice_id, speed=None: harness.FakeVoice(),
                                       sound_pack=lambda: harness.SOUNDS, topics=harness.FakeBank(harness.FEAR_IDEA),
                                       thumbnailer=harness.fake_thumbnailer, thumb_matcher_factory=lambda: None)

            def run(**options):
                started = service.submit('ghost stories', **{'kind': 'long', 'minutes': 10, 'look': 'presenter', **options})
                deadline = time.monotonic() + 120
                while service.snapshot(started['id'])['status'] not in autopilot.TERMINAL:
                    self.assertLess(time.monotonic(), deadline, 'The fake long run did not finish.')
                    time.sleep(0.02)
                return service.snapshot(started['id'])
            try:
                first = run()
                self.assertEqual(first['status'], 'error')
                self.assertTrue((service.root / first['id'] / 'script1.json').is_file())
                asked = len(engine.asked)
                self.assertGreater(asked, 5)
                broken[0] = False
                other = run(minutes=15)  # Another length: this script does not fit it.
                self.assertGreater(len(engine.asked), asked)
                self.assertNotIn(autopilot.KEPT_SCRIPT_NOTE, other['notes'])
                asked = len(engine.asked)
                second = run()
                self.assertEqual(second['status'], 'ready', second.get('error'))
                self.assertEqual(len(engine.asked), asked)  # Claude was not asked for anything.
                self.assertIn(autopilot.KEPT_SCRIPT_NOTE, second['notes'])
                self.assertEqual(second['shorts'][0]['title'], first['shorts'][0]['title'])
                self.assertFalse(list(service.root.glob('*/script1.json')))  # Made: nobody may use it a second time.
                run()
                self.assertGreater(len(engine.asked), asked)  # So the next video gets a script of its own.
            finally:
                service.close()

    def test_a_long_video_kept_at_a_crash_says_so(self):
        run = {'id': 'a' * 32, 'kind': 'long', 'status': 'running', 'niche': 'ghost stories', 'genre': 'fear',
               'shorts': [{'kind': 'long', 'status': 'ready'}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, run['id'], 'run.json')
            path.parent.mkdir()
            path.write_text(json.dumps(run), encoding='utf-8')
            service = AutopilotService.__new__(AutopilotService)
            service._save = lambda run: None
            read = service._read(path)
        self.assertEqual(read['status'], 'ready')
        self.assertIn('Your video is ready to upload.', read['message'])


class CreditTests(edit_test.Made):
    def test_the_disclaimer_fits_what_is_shown(self):
        for text in (fearcheck.DISCLAIMER, fearcheck.REAL_DISCLAIMER):
            self.assertIn('AI illustrations', text)
            self.assertLessEqual(len(text), 160)
        self.assertNotIn('not photos of the real', fearcheck.REAL_DISCLAIMER)

    def test_a_real_page_inside_a_card_keeps_its_credit(self):
        edit, seen = self.start(), []
        real = next(index for index in (4, 9) if index not in edit.turns.get(1, ()))  # The host has no picture.

        def make(rows, folder, style, **options):
            row = edit_test.VIDEO['chapters'][0]
            line = row['lines'][real]
            seen.append(line)
            made = {'file': self.files[0], 'seconds': 4.0, 'card': 'document_card', 'reason': 'document'}
            return [cards.card_shot(made, row['card'] + line['start'], real)]
        propose = [{'type': 'document', 'event': 'document', 'start': 1.0, 'end': 5.0, 'line': real, 'args': {}}]
        with mock.patch.object(cards_plan, 'plan_interrupts', lambda *args, **options: propose), \
                mock.patch.object(cards_plan, 'make_cards', make):
            made, _ = self.chapter(edit, 1)
        card = [shot for shot in made['shots'] if shot.get('card')]
        self.assertTrue(seen and card)
        self.assertEqual(card[0]['credit']['title'], f'Photo {real}')

    def test_a_chapter_cut_the_old_way_keeps_its_words_for_the_check(self):
        edit = self.start()
        with mock.patch.object(edit_run.host_plan, 'place_box', side_effect=RuntimeError('broken')):
            self.assertIsNone(self.chapter(edit, 2)[0])
        row = edit_test.VIDEO['chapters'][1]
        self.assertEqual(len(edit.missed), len(row['words']))
        self.assertAlmostEqual(edit.missed[0]['start'], row['offset'] + row['card'] + row['words'][0][1], places=2)

    def test_a_painting_of_our_own_time_never_stays(self):
        edit, files = self.start(), edit_test.Files([self.files[0], self.files[1]])
        with mock.patch.object(edit_run.pictures, 'modern_look', lambda matcher, frames, terms, era: ['', 'a puffer jacket']):
            edit.repeats(files, ['one', 'two'], 1, lambda prompts, seeds: [None] * len(prompts), matcher=object())
        self.assertEqual(list(files), [self.files[0], None])

    def test_the_first_label_of_a_chapter_survives_its_card(self):
        edit, seen = self.start(case_file='Captain Briggs'), {}

        def rows(plan, segments, words, style, **options):
            seen.update(options)
            return [{'index': 0, 'text': 'IVDEL', 'start': plan['card'] + 2.0, 'end': plan['card'] + 5.0, 'step': 40, 'said': (4.0, 5.0)}], []
        with mock.patch.object(screen_text, 'label_rows', rows), mock.patch.object(cards_plan, 'plan_interrupts', lambda *a, **k: []):
            made, plan = self.chapter(edit, 2)
        self.assertGreater(plan['card'], 0)
        self.assertEqual([row['text'] for row in made['labels']], ['IVDEL'])
        self.assertIn('sources', seen)


class PictureTests(unittest.TestCase):
    def test_no_pictures_at_all_is_no_crash(self):
        row = edit_test.VIDEO['chapters'][1]
        lines, words = row['lines'], edit_test.words_of(row)
        cuts = cutplan.cut_plan(lines, words, row['owners'], row['segments'], card=row['card'], duration=row['duration'],
                                style=edit_test.STYLE, seed='x')
        shots = cutplan.shots_from_cuts(cuts, {'card': row['card'], 'duration': row['duration']}, lines, [], style=edit_test.STYLE)
        self.assertTrue(shots)

    def test_a_picture_waits_for_its_own_sentence(self):
        lines = [{'text': 'One.', 'start': 0.0, 'end': 3.0}, {'text': 'Two.', 'start': 5.0, 'end': 8.0}, {'text': 'Three.', 'start': 8.2, 'end': 11.0}]
        cut = lambda start, end, line, mode: {'start': start, 'end': end, 'line': line, 'part': 0, 'section': 'setup', 'mode': mode,  # noqa: E731
                                              'reason': '', 'burst': False}
        shots = cutplan.shots_from_cuts([cut(0.0, 3.4, 0, 'on_line'), cut(3.4, 8.1, 0, 'phrase'), cut(8.1, 11.0, 2, 'on_line')],
                                        {'card': 0.0, 'duration': 11.0}, lines, ['a.png', 'b.png', 'c.png'], style=edit_test.STYLE)
        second = next(shot for shot in shots if shot['file'] == 'b.png')
        self.assertAlmostEqual(second['start'], 4.9, delta=0.05)
        self.assertAlmostEqual(shots[0]['end'], second['start'], places=6)

    def test_places_an_ocean_apart_do_not_share_a_map(self):
        places = [{'name': 'New York', 'lat': 40.7, 'lon': -74.0}, {'name': 'Genoa', 'lat': 44.4, 'lon': 8.9},
                  {'name': 'Gibraltar', 'lat': 36.1, 'lon': -5.35}]
        self.assertFalse(cards_plan._one_map(places[0], places[1]))
        self.assertTrue(cards_plan._one_map(places[1], places[2]))
        rows = [row for row in cards_plan.candidates(*cards_test.spoken('She left New York for Genoa that month.', cards_test.Planner.FILL),
                                                     cards_test.STYLE, places=places, maps=True) if row['type'] == 'map']
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(len(row['args']['places']), 1)

    def test_a_caption_does_not_break_after_a_word_that_leans_on_the_next(self):
        words = [{'word': word, 'start': number * 0.32, 'end': number * 0.32 + 0.3} for number, word in enumerate(
            "And when they went on board her deck, there wasn't a single person to be seen anywhere at all.".split())]
        cues = screen_text.tidy_cues([{'text': ' '.join(word['word'] for word in words), 'start': 0.0, 'end': words[-1]['end']}],
                                     edit_test.STYLE, words=words)
        self.assertGreater(len(cues), 1)
        for cue in cues[:-1]:
            self.assertNotIn(cue['text'].split()[-1].lower(), ('there', 'a', 'to', 'at'))


if __name__ == '__main__':
    unittest.main()
