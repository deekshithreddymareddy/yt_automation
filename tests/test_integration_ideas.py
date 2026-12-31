"""Integration of ideas and shorts with the model router, the channel ledger and the continuous-music rule.

- Router: topic ideas go out as the 'idea' step and shorts scripts as the 'short' step (claude_ai.ROUTES).
- Never twice, in any niche: topicbank asks the channel ledger (history.py) before it ranks or hands out an idea
  (a block drops the idea, a warn lowers it), remember() records a finished video, and write_shorts' check=
  (scriptwriter.repeat_check) sends a repeated short back to Claude.
- Continuous music in shorts: one bed from the first frame to the last (never from or to digital silence), a fear
  short's payoff dips the same bed about 16 dB instead of stopping it, and effects play only in pauses.

Everything is local: fake Claude engines, temporary ledgers, and FFmpeg on the CPU for audio only (no video, no
GPU). Nothing reads or writes the app's real ledger in outputs/history.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import claude_ai  # noqa: E402
import history  # noqa: E402
import scriptwriter  # noqa: E402
import shortmaker  # noqa: E402
import topicbank  # noqa: E402
from topicbank import TopicBank, TopicError  # noqa: E402
import voice  # noqa: E402

START = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
TODAY = datetime(2026, 12, 20, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now=START):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)


class Recorder:
    """A Claude engine that hands out answers in order and records every request."""
    name = 'claude'

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask_json(self, system, prompt, schema, **options):
        self.asked.append({'system': system, 'prompt': prompt, 'schema': schema, 'options': options})
        return self.answers[min(len(self.asked), len(self.answers)) - 1]


def made_run(run_id: str, niche: str, topic: str, title: str, *, kind: str = 'long', script: str = '',
             genre: str | None = None, wiki_title: str = '', keyword: str = '') -> dict:
    """A finished run as autopilot saves it, with one ready video."""
    video = {'index': 1, 'status': 'ready', 'topic': topic, 'title': title, 'keyword': keyword,
             'script': script or f'{title}. ' * 3, 'finished_at': '2026-12-01T10:00:00+00:00'}
    run = {'id': run_id, 'niche': niche, 'kind': kind, 'shorts': [video], 'created_at': '2026-12-01T09:00:00+00:00'}
    if genre:
        run['genre'] = video['genre'] = genre
    if wiki_title:
        run['idea'] = {'wiki_title': wiki_title}
    return run


class CountingHistory(history.History):
    """A real ledger that counts how often it is asked about a topic."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.topic_calls = 0

    def check_topic(self, *args, **kwargs):
        self.topic_calls += 1
        return super().check_topic(*args, **kwargs)


class FakeLedger:
    """A ledger with fixed verdicts by topic; no records() method, so the bank never caches its answers."""

    def __init__(self, verdicts=None, rows=(), error=None):
        self.verdicts, self.rows, self.error = dict(verdicts or {}), list(rows), error
        self.asked, self.recorded = [], []

    def check_topic(self, topic, title='', kind='short', **options):
        self.asked.append({'topic': topic, 'title': title, 'kind': kind, **options})
        if self.error:
            raise self.error
        action = self.verdicts.get(topic, 'pass')
        return history.verdict(action, f'{action} for {topic}', score=0.5,
                               closest={'title': 'An earlier video', 'topic': 'earlier'} if action != 'pass' else None)

    def record(self, run, index=None, *, script=None):
        if self.error:
            raise self.error
        self.recorded.append((run, index, script))
        return [{'key': f'{run["id"]}-{index or 1}'}]

    def made_rows(self, limit=60, genre=None):
        if self.error:
            raise self.error
        return self.rows[:limit]


def ideas(*topics, hookability=8) -> list[dict]:
    return [{'topic': topic, 'angle': '', 'hookability': hookability, 'fit': 8, 'demand_guess': 6} for topic in topics]


class BankCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clock = FakeClock()

    def bank(self, **options) -> TopicBank:
        return TopicBank(self.root / 'topics', clock=self.clock, sleep=self.clock.sleep, **options)


# ----- the model router ---------------------------------------------------------------------------------------

class RouterStepTests(unittest.TestCase):
    def test_both_steps_exist_in_the_route_table(self):
        self.assertEqual(claude_ai.check_step('idea'), 'idea')
        self.assertEqual(claude_ai.check_step('short'), 'short')

    def short_item(self, number=1):
        return {'topic': f'Money habit {number}', 'why_now': 'January budgets.', 'keyword': 'money habit',
                'title': f'The money habit number {number}', 'hook_text': 'Stop doing this',
                'lines': [{'say': f'Line {n} of short {number} explains one simple money habit clearly.',
                           'visual': 'hands counting cash'} for n in range(8)],
                'description': 'A habit.', 'hashtags': ['#Shorts'], 'tags': ['money'], 'pinned_comment': 'Which?',
                'mood': 'chill', 'check_facts': [], 'disclaimer': '', 'predicted': 6}

    def test_shorts_scripts_are_the_short_step_at_medium_effort(self):
        engine = Recorder({'shorts': [self.short_item(1), self.short_item(2)]})
        shorts = scriptwriter.write_shorts(engine, 'personal finance', 2, [], now=TODAY)
        self.assertEqual(len(shorts), 2)
        options = engine.asked[0]['options']
        self.assertEqual((options['step'], options['effort'], options['label']), ('short', 'medium', 'Autopilot scripts'))
        claude_ai.check_step(options['step'])

    def test_the_retry_is_the_short_step_too(self):
        broken = {'shorts': [{'topic': 'x', 'lines': []}]}
        engine = Recorder(broken, {'shorts': [self.short_item(1)]})
        scriptwriter.write_shorts(engine, 'personal finance', 1, [], now=TODAY)
        self.assertEqual([row['options']['step'] for row in engine.asked], ['short', 'short'])

    def test_explainer_topic_ideas_are_the_idea_step(self):
        answer = {'pillars': ['saving'], 'ideas': ideas('Why your savings account loses money')}
        engine = Recorder(answer)
        with tempfile.TemporaryDirectory() as folder:
            bank = TopicBank(Path(folder) / 'topics', clock=FakeClock(), sleep=lambda seconds: None)
            bank.refresh('personal finance', engine, youtube=None, fetch=lambda url, headers: (404, b''))
        options = engine.asked[0]['options']
        self.assertEqual((options['step'], options['effort'], options['label']), ('idea', 'medium', 'Topic ideas'))

    def test_fear_topic_ideas_are_the_idea_step(self):
        answer = {'pillars': ['disappearances'], 'ideas': [{'topic': 'The Flannan Isles keepers', 'hookability': 8,
                                                             'pillar': 'disappearances', 'wikipedia': 'Flannan Isles'}]}
        engine = Recorder(answer)
        with tempfile.TemporaryDirectory() as folder:
            bank = TopicBank(Path(folder) / 'topics', clock=FakeClock(), sleep=lambda seconds: None, contact='')
            with patch.object(bank, '_seeds', lambda *args: []), \
                    patch.object(bank, '_fear_questions', lambda *args: []), \
                    patch.object(bank, '_fear_check', lambda found, *args: (found, __import__('collections').Counter())):
                bank.refresh('ghost stories', engine, youtube=None, fetch=lambda url, headers: (404, b'', None))
        options = engine.asked[0]['options']
        self.assertIs(engine.asked[0]['system'], topicbank.FEAR_TOPIC_SYSTEM)
        self.assertEqual((options['step'], options['effort'], options['label']), ('idea', 'medium', 'Topic ideas'))


# ----- which ledger a bank uses --------------------------------------------------------------------------------

class LedgerChoiceTests(BankCase):
    def test_a_bank_outside_the_app_keeps_a_private_ledger(self):
        bank = self.bank()
        self.assertIsInstance(bank.ledger, history.History)
        self.assertEqual(bank.ledger.folder, self.root / topicbank.LEDGER_FOLDER)
        self.assertIsNot(bank.ledger, history.ledger())
        self.assertFalse((self.root / topicbank.LEDGER_FOLDER).exists())  # Nothing is written until a video is.

    def test_the_apps_own_bank_uses_the_shared_ledger(self):
        bank = TopicBank(topicbank.DEFAULT_FOLDER)  # Only constructed: nothing is read or written.
        self.assertEqual(bank.runs_folder.resolve(), Path(history.RUNS).resolve())
        self.assertIs(bank.ledger, history.ledger())

    def test_a_given_ledger_or_none(self):
        fake = FakeLedger()
        self.assertIs(self.bank(ledger=fake).ledger, fake)
        off = self.bank(ledger=False)
        self.assertIsNone(off.ledger)
        self.assertEqual(off.add('personal finance', ideas('Why your savings account loses money'))[0]['topic'],
                         'Why your savings account loses money')
        self.assertEqual(off.remember(made_run('r1', 'x', 'y', 'z')), [])
        self.assertEqual(off.check_repeat('anything')['verdict'], 'pass')

    def test_the_private_ledger_folder_is_not_taken_for_a_run(self):
        bank = self.bank()
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink'))
        self.assertTrue((self.root / topicbank.LEDGER_FOLDER / 'videos' / 'r1-1.json').is_file())
        self.assertEqual(bank.made_topics('money tips'), [])  # The ledger folder holds no run.json.


# ----- never twice, in any niche ------------------------------------------------------------------------------

class CrossNicheTests(BankCase):
    def test_an_idea_made_in_another_niche_is_never_added(self):
        bank = self.bank()
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Your savings are shrinking'))
        added = bank.add('personal finance', ideas('Why your savings account loses money',
                                                   'The snowball method against the avalanche'))
        self.assertEqual([card['topic'] for card in added], ['The snowball method against the avalanche'])

    def test_a_listed_idea_leaves_the_list_once_another_niche_makes_it(self):
        bank = self.bank()
        bank.add('personal finance', ideas('Why your savings account loses money',
                                           'The snowball method against the avalanche'))
        self.assertEqual(bank.payload('personal finance')['new'], 2)
        written = bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink'))
        self.assertEqual([row['key'] for row in written], ['r1-1'])
        payload = bank.payload('personal finance')
        self.assertEqual([card['topic'] for card in payload['ideas']], ['The snowball method against the avalanche'])
        saved = json.loads(bank.path('personal finance').read_text(encoding='utf-8'))
        self.assertNotIn('Why your savings account loses money', [idea['topic'] for idea in saved['ideas']])

    def test_next_never_hands_out_a_made_case(self):
        bank = self.bank()
        bank.add('personal finance', ideas('Why your savings account loses money', hookability=10)
                 + ideas('The snowball method against the avalanche', hookability=5))
        self.assertEqual(bank.next('personal finance')['topic'], 'Why your savings account loses money')
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink'))
        picked = bank.next_and_reserve('personal finance', 'run-2')
        self.assertEqual(picked['topic'], 'The snowball method against the avalanche')
        self.assertIsNone(bank.next_and_reserve('personal finance', 'run-3'))

    def test_a_fear_case_made_in_another_niche_is_blocked_by_its_article(self):
        bank = self.bank()
        with bank._bank('true crime stories') as (slug, data):
            bank._merge(slug, data, [{'topic': 'The ghost ship found drifting', 'wiki_title': 'Mary Celeste',
                                      'checked': True, 'hookability': 9, 'doc': 0.9},
                                     {'topic': 'The keepers who vanished', 'wiki_title': 'Flannan Isles Lighthouse',
                                      'checked': True, 'hookability': 7, 'doc': 0.9}], 'refresh', checked=True)
        self.assertEqual(bank.payload('true crime stories')['new'], 2)
        bank.remember(made_run('r1', 'sea mysteries', 'Mary Celeste', 'The Mary Celeste: the ship found empty',
                               genre='fear', wiki_title='Mary Celeste'))
        self.assertEqual([card['wiki_title'] for card in bank.payload('true crime stories')['ideas']],
                         ['Flannan Isles Lighthouse'])

    def test_reserving_a_blocked_idea_is_refused(self):
        fake = FakeLedger()
        bank = self.bank(ledger=fake)
        card = bank.add('personal finance', ideas('Why your savings account loses money'))[0]
        fake.verdicts['Why your savings account loses money'] = 'block'
        with self.assertRaises(TopicError) as caught:
            bank.reserve('personal finance', card['id'], 'run-1')
        self.assertEqual(caught.exception.status, 409)
        self.assertEqual(bank.payload('personal finance')['reserved'], [])

    def test_pick_asks_the_ledger_right_before_handing_out(self):
        fake = FakeLedger()
        bank = self.bank(ledger=fake)
        bank.add('personal finance', ideas('Why your savings account loses money', hookability=10)
                 + ideas('The snowball method against the avalanche', hookability=5))
        with bank._bank('personal finance') as (_, data):
            fake.verdicts['Why your savings account loses money'] = 'block'  # Recorded after the list was tidied.
            idea, _ = bank._pick(data)
            self.assertEqual(idea['topic'], 'The snowball method against the avalanche')
            self.assertNotIn('Why your savings account loses money', [other['topic'] for other in data['ideas']])

    def test_a_warn_lowers_the_rank_and_names_the_close_video(self):
        plain = self.bank(ledger=False)
        cards = plain.add('personal finance', ideas('How savings account interest works', 'Why budgets fail in March'))
        scores = {card['topic']: idea['score'] for card in cards
                  for idea in json.loads(plain.path('personal finance').read_text(encoding='utf-8'))['ideas']
                  if idea['id'] == card['id']}
        fake = FakeLedger({'How savings account interest works': 'warn'})
        warned = TopicBank(self.root / 'warned', clock=self.clock, sleep=self.clock.sleep, ledger=fake)
        warned.add('personal finance', ideas('How savings account interest works', 'Why budgets fail in March'))
        saved = {idea['topic']: idea for idea in
                 json.loads(warned.path('personal finance').read_text(encoding='utf-8'))['ideas']}
        self.assertEqual(saved['How savings account interest works']['score'],
                         scores['How savings account interest works'] - topicbank.REPEAT_PENALTY)
        self.assertEqual(saved['Why budgets fail in March']['score'], scores['Why budgets fail in March'])
        self.assertEqual(saved['How savings account interest works']['close_to'], 'An earlier video')
        self.assertEqual(saved['How savings account interest works']['status'], 'new')  # Still offered.

    def test_a_real_warn_from_the_ledger_keeps_the_idea_lower(self):
        bank = self.bank()
        bank.add('personal finance', ideas('How savings account interest works', 'Why budgets fail in March'))
        before = {card['topic']: card['label'] for card in bank.payload('personal finance')['ideas']}
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink'))
        verdict = bank.check_repeat('How savings account interest works', '', 'long', niche='personal finance')
        self.assertEqual(verdict['verdict'], 'warn')
        cards = bank.payload('personal finance')['ideas']
        self.assertEqual({card['topic'] for card in cards}, set(before))
        warned = next(card for card in cards if card['topic'] == 'How savings account interest works')
        self.assertEqual(warned['close_to'], 'Savings shrink')

    def test_the_ledger_is_asked_once_per_idea_until_it_changes(self):
        ledger = CountingHistory(self.root / 'ledger', self.root)
        bank = self.bank(ledger=ledger)
        bank.add('personal finance', ideas('How savings account interest works', 'Why budgets fail in March'))
        asked = ledger.topic_calls
        for _ in range(3):
            bank.payload('personal finance')
            bank.next('personal finance')
        self.assertEqual(ledger.topic_calls, asked)
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink'))
        bank.payload('personal finance')
        self.assertEqual(ledger.topic_calls, asked + 2)

    def test_ideas_are_judged_as_long_videos_with_their_article(self):
        fake = FakeLedger()
        bank = self.bank(ledger=fake)
        with bank._bank('true crime stories') as (slug, data):
            bank._merge(slug, data, [{'topic': 'The keepers who vanished', 'wiki_title': 'Flannan Isles Lighthouse',
                                      'checked': True, 'hookability': 7}], 'refresh', checked=True)
        row = fake.asked[-1]
        self.assertEqual((row['topic'], row['title'], row['kind'], row['niche'], row['subject']),
                         ('The keepers who vanished', '', 'long', 'true crime stories', 'Flannan Isles Lighthouse'))

    def test_a_broken_ledger_never_stops_the_bank(self):
        fake = FakeLedger(error=RuntimeError('disk on fire'))
        bank = self.bank(ledger=fake)
        with self.assertLogs('topicbank', 'ERROR'):
            cards = bank.add('personal finance', ideas('Why your savings account loses money'))
        self.assertEqual(len(cards), 1)
        with self.assertLogs('topicbank', 'ERROR'):
            self.assertEqual(bank.next_and_reserve('personal finance', 'run-1')['topic'],
                             'Why your savings account loses money')
        with self.assertLogs('topicbank', 'ERROR'):
            self.assertEqual(bank.remember(made_run('r1', 'x', 'y', 'z')), [])
        with self.assertLogs('topicbank', 'ERROR'):
            self.assertEqual(bank.check_repeat('y')['verdict'], 'pass')
        with self.assertLogs('topicbank', 'ERROR'):
            self.assertEqual(bank.made_titles('personal finance'), [])


class RememberTests(BankCase):
    def test_remember_records_only_finished_videos(self):
        bank = self.bank()
        run = made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink')
        run['shorts'].append({'index': 2, 'status': 'error', 'topic': 'Failed', 'title': 'Failed one'})
        self.assertEqual([row['key'] for row in bank.remember(run)], ['r1-1'])
        self.assertEqual(bank.remember(run, 2), [])
        record = json.loads((self.root / topicbank.LEDGER_FOLDER / 'videos' / 'r1-1.json').read_text(encoding='utf-8'))
        self.assertEqual((record['kind'], record['niche'], record['topic']),
                         ('long', 'money tips', 'Why your savings account loses money'))

    def test_remember_passes_the_index_and_script_through(self):
        fake = FakeLedger()
        bank = self.bank(ledger=fake)
        run = made_run('r1', 'money tips', 'a', 'b')
        self.assertEqual(bank.remember(run, 1, script='Spoken words.'), [{'key': 'r1-1'}])
        self.assertEqual(fake.recorded, [(run, 1, 'Spoken words.')])

    def test_check_repeat_blocks_a_case_for_a_run_gate(self):
        bank = self.bank()
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink'))
        found = bank.check_repeat('Why your savings account loses money', '', 'long', niche='personal finance')
        self.assertEqual(found['verdict'], 'block')
        self.assertFalse(found['ok'])
        self.assertEqual(found['closest']['run_id'], 'r1')
        self.assertTrue(bank.check_repeat('Why your savings account loses money', '', 'long',
                                          niche='personal finance', exclude_run='r1')['ok'])


class MadeEverywhereTests(BankCase):
    def test_made_titles_add_other_niches_of_the_same_genre(self):
        bank = self.bank()
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink',
                               genre='explainer'))
        bank.remember(made_run('r2', 'ghost stories', 'Flannan Isles', 'The keepers who vanished', genre='fear'))
        (self.root / 'run3').mkdir()
        (self.root / 'run3' / 'run.json').write_text(json.dumps(
            {'niche': 'personal finance', 'created_at': '2026-12-02', 'shorts': [
                {'status': 'ready', 'topic': 'Credit score basics', 'title': 'What your score ignores'}]}),
            encoding='utf-8')
        rows = bank.made_titles('personal finance')
        self.assertEqual(rows, ['Credit score basics | What your score ignores',
                                'Why your savings account loses money | Savings shrink'])
        self.assertEqual(bank.made_titles('personal finance', everywhere=False),
                         ['Credit score basics | What your score ignores'])
        self.assertEqual(bank.made_titles('ghost stories'), ['Flannan Isles | The keepers who vanished'])
        self.assertEqual(bank.made_titles('personal finance', 1), ['Credit score basics | What your score ignores'])

    def test_each_subject_is_named_once(self):
        bank = self.bank()
        run = made_run('run3', 'personal finance', 'Credit score basics', 'What your score ignores', genre='explainer')
        (self.root / 'run3').mkdir()
        (self.root / 'run3' / 'run.json').write_text(json.dumps(run), encoding='utf-8')
        bank.remember(run)
        self.assertEqual(bank.made_titles('personal finance'), ['Credit score basics | What your score ignores'])

    def test_a_refresh_tells_claude_what_other_niches_made(self):
        bank = self.bank()
        bank.remember(made_run('r1', 'money tips', 'Why your savings account loses money', 'Savings shrink',
                               genre='explainer'))
        engine = Recorder({'pillars': ['debt'], 'ideas': ideas('The snowball method against the avalanche')})
        bank.refresh('personal finance', engine, youtube=None, fetch=lambda url, headers: (404, b''))
        self.assertIn('Why your savings account loses money | Savings shrink', engine.asked[0]['prompt'])

    def test_an_empty_ledger_changes_no_prompt(self):
        answer = {'pillars': ['debt'], 'ideas': ideas('The snowball method against the avalanche')}
        with_ledger, without = Recorder(answer), Recorder(answer)
        self.bank().refresh('personal finance', with_ledger, youtube=None, fetch=lambda url, headers: (404, b''))
        TopicBank(self.root / 'off', clock=FakeClock(), sleep=lambda seconds: None, ledger=False).refresh(
            'personal finance', without, youtube=None, fetch=lambda url, headers: (404, b''))
        self.assertEqual(with_ledger.asked[0]['prompt'], without.asked[0]['prompt'])


# ----- shorts: never twice -------------------------------------------------------------------------------------

FIRST = 'Just after midnight on the Flannan Isles, the lighthouse lamp went dark and nobody relit it.'
LAST = 'And just after midnight on the Flannan Isles, the lighthouse lamp went dark again, and nobody relit it.'
MIDDLE = ['Records show the station had three keepers in December 1900, newspapers reported.',
          'A relief boat arrived on 26 December, and nobody came down to meet it.',
          'The gate was shut, and the beds inside were unmade.',
          'Two oilskin coats were gone, and one still hung by the door.',
          'The kitchen clock had stopped, and a chair lay on its side.']


MONEY_LINES = {
    'The 50/30/20 budget rule': [
        'Most budgets fail because they track every coffee instead of the big picture.',
        'The fifty thirty twenty rule splits income into three simple buckets.',
        'Half of take-home pay covers needs like rent, groceries and insurance.',
        'Thirty percent goes to wants, from dinners out to streaming services.',
        'The final twenty percent builds savings or pays down debt faster.',
        'Senator Elizabeth Warren popularized the split in a book about family finances.',
        'Try sorting last month of spending into those buckets tonight.'],
    'Paying yourself first': [
        'Waiting to save whatever remains at month end rarely leaves anything behind.',
        'Paying yourself first flips that order completely around.',
        'An automatic transfer moves savings out on payday itself.',
        'Spending then adjusts to the smaller balance without much pain.',
        'Even five percent compounds into a real cushion over a decade.',
        'Raises can feed the transfer before lifestyle costs creep upward.',
        'Set the transfer once and let habit handle the rest.'],
}


def money_short(topic: str, title: str, lines=None, keyword='') -> dict:
    says = lines or MONEY_LINES[topic]
    return {'topic': topic, 'why_now': 'January.', 'keyword': keyword or topic.lower(), 'title': title,
            'hook_text': 'Stop this',
            'lines': [{'say': say, 'visual': 'hands counting cash'} for say in says], 'description': 'A habit.',
            'hashtags': ['#Shorts'], 'tags': ['money'], 'pinned_comment': 'Which one?', 'mood': 'chill',
            'check_facts': [], 'disclaimer': '', 'predicted': 6}


class ShortsRepeatTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ledger = history.History(self.root / 'history', self.root)

    def test_a_short_on_a_made_subject_is_sent_back_and_rewritten(self):
        self.ledger.record(made_run('r1', 'money tips', 'The 50/30/20 budget rule', 'The budget rule that works',
                                    kind='shorts'))
        engine = Recorder({'shorts': [money_short('The 50/30/20 budget rule', 'The budget rule that works')]},
                          {'shorts': [money_short('Paying yourself first', 'Pay yourself before anything else')]})
        shorts = scriptwriter.write_shorts(engine, 'personal finance', 1, [], now=TODAY,
                                           check=scriptwriter.repeat_check('personal finance', self.ledger))
        self.assertEqual([short['topic'] for short in shorts], ['Paying yourself first'])
        self.assertEqual(len(engine.asked), 2)
        note = engine.asked[1]['prompt'][len(engine.asked[0]['prompt']):]
        self.assertIn('short 1: it repeats an earlier video', note)
        self.assertIn('The budget rule that works', note)

    def test_two_shorts_of_one_batch_are_checked_against_each_other(self):
        first = money_short('The 50/30/20 budget rule', 'The budget rule that works')
        twin = money_short('The 50/30/20 budget rule', 'The budget rule that really works')
        other = money_short('Paying yourself first', 'Pay yourself before anything else')
        engine = Recorder({'shorts': [first, twin]}, {'shorts': [first, other]})
        shorts = scriptwriter.write_shorts(engine, 'personal finance', 2, [], now=TODAY,
                                           check=scriptwriter.repeat_check('personal finance', self.ledger))
        self.assertEqual([short['topic'] for short in shorts], ['The 50/30/20 budget rule', 'Paying yourself first'])
        self.assertIn('short 2: it repeats an earlier video', engine.asked[1]['prompt'])

    def test_sentences_said_in_an_earlier_video_are_named(self):
        old = ['Most people check their bank balance only when something feels wrong with money.',
               'Automatic transfers move savings before you can spend the paycheck on anything else.',
               'Interest on credit card debt grows faster than almost any savings account can.']
        self.ledger.record(made_run('r1', 'money tips', 'Bank balance checks', 'Check your balance weekly',
                                    kind='shorts', script=' '.join(old + ['Different words follow here today.'] * 2)))
        lines = [old[1], 'An emergency fund covers rent when a job disappears without warning.',
                 'Three months of basic costs is the usual starting target.',
                 'Keep it in a separate account so it is never spent by accident.',
                 'A broken car or a dental bill then stops being a crisis.',
                 'Rebuild the fund first whenever you have to dip into it.',
                 'Start with one week of costs and grow from there.']
        found = scriptwriter.repeat_check('personal finance', self.ledger)(
            scriptwriter.clean_short(money_short('Emergency funds', 'Why you need an emergency fund', lines),
                                     'personal finance'), [])
        self.assertEqual(len(found), 1, found)
        self.assertIn('already said in an earlier video, rewrite them', found[0])
        self.assertIn(old[1], found[0])

    def test_saying_one_thing_twice_is_sent_back_but_the_loop_echo_is_not(self):
        check = scriptwriter.repeat_check('ghost stories', self.ledger)
        looped = {'topic': 'Flannan Isles', 'title': 'The Flannan Isles keepers', 'keyword': 'Flannan Isles',
                  'lines': [{'say': say} for say in [FIRST] + MIDDLE + [LAST]]}
        looped['script'] = ' '.join(line['say'] for line in looped['lines'])
        self.assertTrue(history.repeats_within(looped['script']))  # The echo itself is a repeat to history.py...
        self.assertEqual(check(looped, []), [])                    # ...but it is the planned loop.
        twice = dict(looped, lines=[{'say': say} for say in [FIRST] + MIDDLE + [MIDDLE[1], LAST]])
        twice['script'] = ' '.join(line['say'] for line in twice['lines'])
        found = check(twice, [])
        self.assertEqual(len(found), 1, found)
        self.assertIn('it says the same thing twice', found[0])
        self.assertIn('A relief boat arrived on 26 December', found[0])

    def test_loop_echo_needs_the_first_and_the_last_line(self):
        short = {'lines': [{'say': 'One. Two.'}, {'say': 'Three.'}, {'say': 'Four. Five.'}],
                 'script': 'One. Two. Three. Four. Five.'}
        self.assertTrue(scriptwriter.loop_echo({'first': 2, 'second': 4}, short))
        self.assertTrue(scriptwriter.loop_echo({'first': 1, 'second': 5}, short))
        self.assertFalse(scriptwriter.loop_echo({'first': 3, 'second': 5}, short))
        self.assertFalse(scriptwriter.loop_echo({'first': 1, 'second': 3}, short))
        self.assertFalse(scriptwriter.loop_echo({'first': 1, 'second': 2}, {'lines': [{'say': 'a. b.'}], 'script': 'a. b.'}))

    def test_the_check_asks_the_ledger_as_a_short_of_this_niche(self):
        fake = FakeLedger()
        fake.check_script = lambda text, kind='short', **options: fake.asked.append(
            {'script': text, 'kind': kind, **options}) or history.verdict('pass', 'new', near_copies=[])
        accepted = {'topic': 'A', 'title': 'B', 'keyword': 'k', 'script': 'Earlier words.'}
        short = {'topic': 'The 50/30/20 rule', 'title': 'The rule', 'keyword': 'budget rule', 'script': 'Words.',
                 'lines': [{'say': 'Words.'}]}
        self.assertEqual(scriptwriter.repeat_check('personal finance', fake, exclude_run='run9')(short, [accepted]), [])
        topic, script = fake.asked
        self.assertEqual((topic['topic'], topic['title'], topic['kind'], topic['niche'], topic['keyword'],
                          topic['exclude_run']), ('The 50/30/20 rule', 'The rule', 'short', 'personal finance',
                                                  'budget rule', 'run9'))
        self.assertEqual(topic['also'], [{**accepted, 'kind': 'short', 'niche': 'personal finance'}])
        self.assertEqual((script['script'], script['kind'], script['also']), ('Words.', 'short', topic['also']))

    def test_a_warn_passes(self):
        fake = FakeLedger({'The 50/30/20 rule': 'warn'})
        fake.check_script = lambda text, kind='short', **options: history.verdict('warn', 'close', near_copies=[])
        short = {'topic': 'The 50/30/20 rule', 'title': 'T', 'script': 'Words.', 'lines': [{'say': 'Words.'}]}
        self.assertEqual(scriptwriter.repeat_check('personal finance', fake)(short, []), [])

    def test_a_broken_check_keeps_the_short(self):
        def check(short, batch):
            raise RuntimeError('ledger unreadable')
        engine = Recorder({'shorts': [money_short('Paying yourself first', 'Pay yourself first')]})
        with self.assertLogs('scriptwriter', 'ERROR'):
            shorts = scriptwriter.write_shorts(engine, 'personal finance', 1, [], now=TODAY, check=check)
        self.assertEqual(len(shorts), 1)

    def test_without_a_check_the_ledger_is_never_read(self):
        engine = Recorder({'shorts': [money_short('Paying yourself first', 'Pay yourself first')]})
        with patch.object(history, 'check_topic', side_effect=AssertionError('read')), \
                patch.object(history, 'check_script', side_effect=AssertionError('read')):
            self.assertEqual(len(scriptwriter.write_shorts(engine, 'personal finance', 1, [], now=TODAY)), 1)

    def test_the_default_check_uses_the_apps_ledger(self):
        short = {'topic': 'T', 'title': 'U', 'script': 'Words.', 'lines': [{'say': 'Words.'}]}
        with patch.object(history, 'check_topic', return_value=history.verdict('block', 'made')) as topic, \
                patch.object(history, 'check_script', return_value=history.verdict('pass', 'new', near_copies=[])):
            found = scriptwriter.repeat_check('personal finance')(short, [])
        self.assertEqual(topic.call_count, 1)
        self.assertEqual(found, ['it repeats an earlier video (made); write about a subject no earlier video covered'])

    def test_after_two_blocked_answers_no_short_comes_back(self):
        self.ledger.record(made_run('r1', 'money tips', 'The 50/30/20 budget rule', 'The budget rule that works',
                                    kind='shorts'))
        same = {'shorts': [money_short('The 50/30/20 budget rule', 'The budget rule that works')]}
        engine = Recorder(same, same)
        with self.assertRaises(claude_ai.AIError):
            scriptwriter.write_shorts(engine, 'personal finance', 1, [], now=TODAY,
                                      check=scriptwriter.repeat_check('personal finance', self.ledger))


# ----- shorts: continuous music, effects only in pauses ----------------------------------------------------------

EFFECTS = {category: [f'fx/{category}_1.wav'] for category in ('pop', 'whoosh', 'ding', 'impact', 'boom', 'swell')}


def voiced_lines(seconds: list[float], pauses: list[float], keep: float = 0.03) -> tuple[list[dict], float]:
    """Line times the way voice.narrate makes them: speech, then a pause, each line trimmed with keep seconds."""
    lines, cursor = [], 0.0
    for index, (length, pause) in enumerate(zip(seconds, pauses)):
        lines.append({'index': index, 'start': round(cursor + 0.0, 3), 'end': round(cursor + length, 3)})
        cursor += length + pause
    return lines, round(cursor, 3)


def narrate_like(count: int) -> tuple[list[dict], float]:
    """A short as voice.narrate times it: the hook pause after line 1, short pauses, a longer end pause."""
    pauses = [voice.HOOK_PAUSE] + [voice.LINE_PAUSE] * (count - 2) + [voice.END_PAUSE]
    lines, duration = voiced_lines([2.4, 2.1, 2.7, 1.9, 2.5, 2.2, 2.8][:count], [pause + 0.06 for pause in pauses])
    # Speech starts 0.03 s into each line and ends 0.03 s before its end (trim_silence keeps 0.03 s).
    return lines, duration


def spoken(lines: list[dict]) -> list[tuple[float, float]]:
    return [(line['start'] + 0.03, line['end'] - 0.03) for line in lines]


class EffectPlacementTests(unittest.TestCase):
    def assert_in_pauses(self, events, lines, duration):
        for event in events:
            start, end = event['time'], event['time'] + event['length']
            self.assertGreaterEqual(event['length'], shortmaker.EFFECT_MIN, event)
            self.assertLessEqual(end, duration + 1e-6, event)
            for line in lines:
                overlap = min(end, line['end']) - max(start, line['start'])
                self.assertLessEqual(overlap, 1e-6, f'{event} plays over line {line}')

    def test_pauses_of(self):
        lines = [{'start': 0.0, 'end': 1.5}, {'start': 1.7, 'end': 3.0}, {'start': 3.05, 'end': 5.0}]
        self.assertEqual(shortmaker.pauses_of(lines, 5.6), [(1.5, 1.7), (5.0, 5.6)])  # 3.0-3.05 is too short.
        self.assertEqual(shortmaker.pauses_of([{'start': 0.5, 'end': 1.0}], 1.0), [(0.0, 0.5)])
        self.assertEqual(shortmaker.pauses_of([{'start': 0.0}], 3.0), [])  # Unknown ends: nothing may be placed.
        self.assertEqual(shortmaker.pauses_of([], 3.0), [])

    def test_explainer_accents_move_into_pauses(self):
        lines, duration = narrate_like(5)
        scenes = [{'start': 0.0}] + [{'start': line['start'] - 0.05} for line in lines[1:]]
        planned = shortmaker.plan_effects(scenes, lines, EFFECTS, 'chill')
        self.assertEqual([event['category'] for event in planned], ['pop', 'whoosh', 'whoosh', 'whoosh', 'whoosh', 'ding'])
        events = shortmaker.fit_effects(planned, lines, duration)
        self.assert_in_pauses(events, lines, duration)
        categories = [event['category'] for event in events]
        self.assertNotIn('pop', categories)  # The hook's first word starts at 0: no room before it.
        self.assertEqual(categories, ['whoosh', 'whoosh', 'whoosh', 'ding'])
        self.assertEqual(events[-1]['time'], lines[-2]['end'])  # The payoff cue right before the last line.
        self.assertEqual(len({event['time'] for event in events}), len(events))  # One effect per pause.

    def test_fear_swell_before_the_payoff_and_the_hit_after_it(self):
        lines, duration = narrate_like(7)
        planned = shortmaker.plan_effects([{'start': 0.0}], lines, EFFECTS, 'dread')
        events = shortmaker.fit_effects(planned, lines, duration)
        self.assert_in_pauses(events, lines, duration)
        self.assertEqual([(event['category'], event['time']) for event in events],
                         [('swell', lines[-2]['end']), ('boom', lines[-1]['end'])])
        swell, boom = events
        self.assertTrue(swell['tail'])
        self.assertAlmostEqual(swell['length'], lines[-1]['start'] - lines[-2]['end'], places=3)
        self.assertAlmostEqual(boom['length'], duration - lines[-1]['end'], places=3)
        self.assertNotIn('tail', boom)

    def test_a_hit_wins_a_shared_pause(self):
        lines = [{'start': 0.0, 'end': 2.0}, {'start': 2.2, 'end': 4.0}, {'start': 4.2, 'end': 6.0}]
        events = [{'category': 'whoosh', 'time': 3.9, 'file': 'w'}, {'category': 'ding', 'time': 4.2, 'file': 'd'}]
        self.assertEqual([event['category'] for event in shortmaker.fit_effects(events, lines, 6.0)], ['ding'])

    def test_an_effect_far_from_any_pause_is_left_out(self):
        lines = [{'start': 0.0, 'end': 4.0}, {'start': 4.2, 'end': 8.0}]
        self.assertEqual(shortmaker.fit_effects([{'category': 'whoosh', 'time': 2.0, 'file': 'w'}], lines, 8.0), [])

    def test_random_layouts_never_put_a_sound_over_a_word(self):
        rng = random.Random(7)
        for _ in range(300):
            count = rng.randint(3, 10)
            lines, duration = voiced_lines([rng.uniform(0.4, 4.0) for _ in range(count)],
                                           [rng.choice([0.0, 0.05, 0.12, 0.18, 0.3, 0.6, 1.2]) for _ in range(count)])
            duration = shortmaker.snap(duration) if hasattr(shortmaker, 'snap') else duration
            scenes = [{'start': 0.0}] + [{'start': max(0.0, line['start'] - 0.05)} for line in lines[1:]]
            mood = rng.choice(['chill', 'dramatic', 'dread', 'eerie'])
            planned = shortmaker.plan_effects(scenes, lines, EFFECTS, mood)
            events = shortmaker.fit_effects(planned, lines, max(duration, lines[-1]['end']))
            self.assert_in_pauses(events, lines, max(duration, lines[-1]['end']))
            self.assertLessEqual(len(events), shortmaker.MAX_EFFECTS)

    def test_without_line_ends_no_effect_is_placed(self):
        lines = [{'start': 0.0}, {'start': 3.1}, {'start': 5.6}]
        planned = shortmaker.plan_effects([{'start': 0.0}, {'start': 3.0}, {'start': 5.5}], lines, EFFECTS, 'dread')
        self.assertEqual([event['category'] for event in planned], ['swell', 'boom'])  # What S3 planned, unchanged.
        self.assertEqual(shortmaker.fit_effects(planned, lines, 9.5), [])

    def test_effect_cut_filters(self):
        self.assertEqual(shortmaker.effect_cut({'category': 'pop', 'time': 1.0}), '')
        cut = shortmaker.effect_cut({'category': 'whoosh', 'time': 1.0, 'length': 0.18})
        self.assertEqual(cut, 'atrim=duration=0.180,asetpts=PTS-STARTPTS,afade=t=out:st=0.120:d=0.060,')
        tail = shortmaker.effect_cut({'category': 'swell', 'time': 1.0, 'length': 0.24, 'tail': True})
        self.assertTrue(tail.startswith('areverse,atrim=duration=0.240,asetpts=PTS-STARTPTS,areverse,'))


def evaluate(expression: str, t: float) -> float:
    """An FFmpeg volume expression of t, evaluated the same way in Python."""
    python = expression.replace('if(', '_if(').replace('lt(', '_lt(')
    return eval(python, {'_if': lambda c, a, b: a if c else b, '_lt': lambda a, b: a < b, 't': t})  # noqa: S307


class MusicEnvelopeTests(unittest.TestCase):
    def test_the_music_is_heard_from_the_first_frame_to_the_last(self):
        lines, duration = narrate_like(7)
        for genre in ('explainer', 'fear'):
            with self.subTest(genre):
                points = shortmaker.music_envelope(lines, duration, genre)
                self.assertEqual(points[0], (0.0, shortmaker.MUSIC_EDGE_GAIN))
                self.assertEqual(points[-1], (round(duration, 3), shortmaker.MUSIC_EDGE_GAIN))
                self.assertGreater(shortmaker.MUSIC_EDGE_GAIN, 0.2)  # About -10 dB: clearly audible, not silence.
                times = [time for time, _ in points]
                self.assertEqual(times, sorted(times))
                expression = shortmaker.envelope_expression(points)
                for step in range(int(duration * 50) + 1):
                    gain = evaluate(expression, step / 50)
                    self.assertGreater(gain, 0.1, f'{genre} at {step / 50}')
                    self.assertLessEqual(gain, 1.0 + 1e-9)

    def test_the_fear_payoff_dips_the_same_bed_and_it_comes_back_up(self):
        lines, duration = narrate_like(7)
        points = shortmaker.music_envelope(lines, duration, 'fear')
        expression = shortmaker.envelope_expression(points)
        low = 10 ** (shortmaker.DIP_DB / 20)
        payoff = lines[-1]
        middle = (payoff['start'] + payoff['end']) / 2
        self.assertAlmostEqual(evaluate(expression, middle), low, places=3)
        self.assertTrue(-18 <= 20 * np.log10(evaluate(expression, middle)) <= -15)
        self.assertAlmostEqual(evaluate(expression, lines[2]['start'] + 0.5), 1.0)
        # It glides down (no cut) over DIP_RAMP before the payoff, and eases back up after it.
        before = payoff['start'] - shortmaker.DIP_RAMP / 2
        self.assertTrue(low < evaluate(expression, before) < 1.0)
        self.assertGreater(evaluate(expression, duration), evaluate(expression, payoff['end']))

    def test_an_explainer_never_dips(self):
        lines, duration = narrate_like(7)
        expression = shortmaker.envelope_expression(shortmaker.music_envelope(lines, duration, 'explainer'))
        for step in range(int(0.5 * 50), int((duration - shortmaker.MUSIC_OUT) * 50)):
            self.assertAlmostEqual(evaluate(expression, step / 50), 1.0)

    def test_a_very_short_or_two_line_fear_short_has_no_dip(self):
        lines, duration = voiced_lines([1.0, 1.0], [0.2, 0.6])
        self.assertEqual(shortmaker.music_envelope(lines, duration, 'fear'),
                         shortmaker.music_envelope(lines, duration, 'explainer'))

    def test_the_bed_filter_is_one_looped_track_with_the_envelope(self):
        lines, duration = narrate_like(5)
        narration = {'file': 'voice.wav', 'duration': duration, 'lines': lines, 'words': []}
        scenes = [{'start': 0.0, 'duration': shortmaker.snap(duration)}]
        events = [{'category': 'whoosh', 'time': lines[0]['end'], 'length': 0.2, 'file': 'w.wav'}]
        inputs, (_, audio), snapped = shortmaker.build_command(scenes, [None], narration, music=Path('bed.wav'),
                                                               events=events, mood='dread')
        self.assertEqual(inputs.count('bed.wav'), 1)
        self.assertEqual(inputs[inputs.index('bed.wav') - 3:inputs.index('bed.wav') - 1], ['-stream_loop', '-1'])
        self.assertNotIn('afade=t=in:st=0:d=0.5', audio)  # The bed no longer fades up from silence...
        self.assertNotIn(f'afade=t=out:st={max(0.0, snapped - 1.2):.3f}', audio)  # ...or down to it.
        envelope = shortmaker.envelope_expression(shortmaker.music_envelope(lines, snapped, 'fear'))
        self.assertIn(f"volume='{envelope}':eval=frame[bed]", audio)
        self.assertIn('volume=0.2845,', audio)
        self.assertIn('sidechaincompress', audio)
        self.assertIn('atrim=duration=0.200,asetpts=PTS-STARTPTS,afade=t=out', audio)
        self.assertIn(f'adelay={round(lines[0]["end"] * 1000)}:all=1', audio)

    def test_short_bed_always_finds_music(self):
        beds = {'chill': Path('chill.wav'), 'mysterious': Path('m.wav')}
        self.assertEqual(shortmaker.short_bed(beds, 'dread', 'A title'), Path('m.wav'))
        self.assertEqual(shortmaker.short_bed(beds, 'upbeat', 'A title'), Path('chill.wav'))  # Any bed beats none.
        self.assertEqual(shortmaker.short_bed({'dread-1': Path('d1.wav'), 'dread-2': Path('d2.wav')}, 'upbeat', 'x'),
                         shortmaker.music_for({'dread-1': Path('d1.wav'), 'dread-2': Path('d2.wav')}, 'dread', 'x'))
        self.assertIsNone(shortmaker.short_bed({}, 'chill'))
        self.assertIsNone(shortmaker.short_bed(None, 'chill'))


class MakeShortTests(unittest.TestCase):
    def run_make(self, **options):
        commands = []

        def encode(command, tail, *, cwd, **kwargs):
            commands.append(command)
            (Path(cwd) / 'short.mp4').write_bytes(b'video')
            return {'encoder': 'fake'}

        lines, duration = narrate_like(5)
        words = [{'word': 'w', 'start': line['start'], 'end': line['end'], 'line': line['index']} for line in lines]
        narration = {'file': 'voice.wav', 'duration': duration, 'lines': lines, 'words': words}
        scenes = [{'start': 0.0, 'duration': shortmaker.snap(duration), 'lines': [0]}]
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(shortmaker, 'encode_video', encode), \
                patch.object(shortmaker, 'executable', lambda name: name), \
                patch.object(shortmaker, 'check_render', lambda path, length: {'duration': length}):
            settings = dict(narration=narration, scenes=scenes, clips=[None], hook='Hook', mood='dread',
                            music=Path('bed.wav'), effects=EFFECTS, output=Path(folder) / 'short1.mp4')
            settings.update(options)
            report = shortmaker.make_short(**settings)
        return report, ' '.join(commands[0]), lines, duration

    def test_the_report_lists_fitted_effects(self):
        report, command, lines, _ = self.run_make()
        self.assertEqual([(event['category'], event['time']) for event in report['effects']],
                         [('swell', lines[-2]['end']), ('boom', lines[-1]['end'])])
        self.assertTrue(all(event['length'] for event in report['effects']))
        self.assertIn('areverse', command)

    def test_a_short_without_music_takes_a_bed_from_the_pack(self):
        report, command, _, _ = self.run_make(music=None, beds={'chill': Path('chill.wav')}, key='A title')
        self.assertEqual(report['music'], 'chill.wav')
        self.assertIn('chill.wav', command)

    def test_given_music_wins_over_the_pack(self):
        report, _, _, _ = self.run_make(beds={'chill': Path('chill.wav')})
        self.assertEqual(report['music'], 'bed.wav')


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as stream:
        rate, channels, width = stream.getframerate(), stream.getnchannels(), stream.getsampwidth()
        raw = stream.readframes(stream.getnframes())
    kind = {2: np.int16, 4: np.int32}[width]
    audio = np.frombuffer(raw, kind).astype(np.float64).reshape(-1, channels).mean(axis=1)
    return audio / np.iinfo(kind).max, rate


def band_db(audio: np.ndarray, rate: int, frequency: float, start: float, end: float) -> float:
    piece = audio[int(start * rate):int(end * rate)]
    spectrum = np.abs(np.fft.rfft(piece * np.hanning(len(piece)))) / len(piece)
    freqs = np.fft.rfftfreq(len(piece), 1 / rate)
    near = (freqs > frequency - 30) & (freqs < frequency + 30)
    return float(20 * np.log10(spectrum[near].max() + 1e-12))


class RenderedMixTests(unittest.TestCase):
    """The real FFmpeg audio graph (no video, CPU only) on test tones: voice 200 Hz, bed 1 kHz, boom 3 kHz,
    swell 5 kHz. Each sound can then be measured on its own in the mix."""
    VOICE, BED, BOOM, SWELL = 200, 1000, 3000, 5000

    @classmethod
    def setUpClass(cls):
        try:
            cls.ffmpeg = shortmaker.executable('ffmpeg')
        except RuntimeError:
            raise unittest.SkipTest('FFmpeg is not installed.')
        cls.folder = Path(tempfile.mkdtemp(prefix='mix-'))
        rate = voice.SAMPLE_RATE

        def tone(frequency, seconds, amplitude):
            t = np.arange(int(seconds * rate)) / rate
            return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)

        cls.lines, pieces, cursor = [], [], 0.0
        for index, (seconds, pause) in enumerate([(2.0, 0.25), (2.3, 0.25), (2.3, 0.25), (2.3, 0.7)]):
            pieces += [tone(cls.VOICE, seconds, 0.5), np.zeros(int(pause * rate), np.float32)]
            cls.lines.append({'index': index, 'start': round(cursor, 3), 'end': round(cursor + seconds, 3)})
            cursor += seconds + pause
        voice.write_wav(cls.folder / 'voice.wav', np.concatenate(pieces))
        voice.write_wav(cls.folder / 'bed.wav', tone(cls.BED, 30, 0.25))
        voice.write_wav(cls.folder / 'boom.wav', tone(cls.BOOM, 1.5, 0.8))
        voice.write_wav(cls.folder / 'swell.wav', tone(cls.SWELL, 2.0, 0.8))
        cls.duration = cursor
        cls.mixes = {genre: cls.render(genre) for genre in ('fear', 'explainer')}

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.folder, ignore_errors=True)

    @classmethod
    def render(cls, genre: str):
        narration = {'file': str(cls.folder / 'voice.wav'), 'duration': cls.duration, 'lines': cls.lines, 'words': []}
        effects = {'boom': [str(cls.folder / 'boom.wav')], 'swell': [str(cls.folder / 'swell.wav')],
                   'ding': [str(cls.folder / 'boom.wav')], 'whoosh': [str(cls.folder / 'swell.wav')]}
        mood = 'dread' if genre == 'fear' else 'chill'
        scenes = [{'start': 0.0, 'duration': 1.0}] + [{'start': line['start'] - 0.05} for line in cls.lines[1:]]
        duration = shortmaker.snap(cls.duration)
        events = shortmaker.fit_effects(shortmaker.plan_effects(scenes, cls.lines, effects, mood, genre),
                                        cls.lines, duration)
        inputs, (_, audio), _ = shortmaker.build_command([{'start': 0.0, 'duration': duration}], [None], narration,
                                                         music=cls.folder / 'bed.wav', events=events, mood=mood,
                                                         genre=genre)
        output = cls.folder / f'{genre}.wav'
        subprocess.run([cls.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *inputs,
                        '-filter_complex', audio, '-map', '[mixed]', '-ar', '48000', str(output)],
                       check=True, capture_output=True, timeout=120)
        measured = subprocess.run([cls.ffmpeg, '-hide_banner', '-nostats', '-i', str(output), '-af',
                                   'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True, timeout=120)
        summary = measured.stderr[measured.stderr.rfind('Summary'):]
        loudness = float(re.search(r'I:\s+(-?[\d.]+) LUFS', summary).group(1))
        peak = float(re.search(r'Peak:\s+(-?[\d.]+) dBFS', summary).group(1))
        audio_data, rate = read_mono(output)
        return {'audio': audio_data, 'rate': rate, 'events': events, 'loudness': loudness, 'peak': peak}

    def test_no_digital_silence_from_the_first_frame_to_the_last(self):
        for genre, mix in self.mixes.items():
            audio, rate = mix['audio'], mix['rate']
            window = int(0.02 * rate)
            for start in range(0, len(audio) - window + 1, window):
                level = 20 * np.log10(np.sqrt(np.mean(audio[start:start + window] ** 2)) + 1e-12)
                self.assertGreater(level, -60, f'{genre}: silence at {start / rate:.2f} s')
            # The bed itself plays in the first and the last tenth of a second.
            for start, end in ((0.0, 0.1), (len(audio) / rate - 0.1, len(audio) / rate)):
                self.assertGreater(band_db(audio, rate, self.BED, start, end), -60, f'{genre} {start}')

    def test_effects_sound_only_in_pauses(self):
        fear = self.mixes['fear']
        audio, rate = fear['audio'], fear['rate']
        self.assertEqual([event['category'] for event in fear['events']], ['swell', 'boom'])
        for frequency, (start, end) in ((self.SWELL, (self.lines[-2]['end'], self.lines[-1]['start'])),
                                        (self.BOOM, (self.lines[-1]['end'], self.duration))):
            heard = band_db(audio, rate, frequency, start + 0.02, end - 0.02)
            for line in self.lines:
                inside = band_db(audio, rate, frequency, line['start'] + 0.05, line['end'] - 0.05)
                self.assertLess(inside, heard - 40, f'{frequency} Hz over line {line}')

    def test_the_payoff_dips_the_same_bed_about_16_db(self):
        def drop(genre):
            mix = self.mixes[genre]
            line, payoff = self.lines[1], self.lines[-1]
            normal = band_db(mix['audio'], mix['rate'], self.BED, line['start'] + 0.4, line['end'] - 0.2)
            dipped = band_db(mix['audio'], mix['rate'], self.BED, payoff['start'] + 0.4, payoff['end'] - 0.2)
            return normal - dipped
        self.assertTrue(14 <= drop('fear') <= 18.5, drop('fear'))
        self.assertLess(abs(drop('explainer')), 2.0)

    def test_loudness_and_true_peak(self):
        for genre, mix in self.mixes.items():
            self.assertLessEqual(abs(mix['loudness'] + 14), 1.5, genre)
            self.assertLessEqual(mix['peak'], -1.0, genre)


if __name__ == '__main__':
    unittest.main()
