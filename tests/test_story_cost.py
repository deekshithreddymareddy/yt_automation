"""What a 10-minute story costs, step by step, through the app's own router, prices, prompt cache and hard cap: the real
ClaudeEngine with a fake SDK. The input of every request is counted from the request itself (3.6 characters a token), a cached
prefix is priced as the API does, and the output is what claude_ai.STEP_TOKENS expects of the step, thinking included, times a
factor for answers that run long. Run this file alone to see the table. Nothing is sent."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import claude_ai
import longform
from test_story_fixture import CASE, NAME, text_of
from youtuber import story

FABLE, OPUS = claude_ai.FABLE_MODEL, claude_ai.MODEL
CHARS = 3.6
LABELS = {'facts': 'Story fact sheet', 'story_plan': 'Story plan', 'human': 'Story human pass', 'telling': 'Story second telling', 'pick': 'Story pick', 'story_fix': 'Story repair',
          'package': 'Story package', 'pictures': 'Story pictures', 'factcheck': 'Long video fact check'}


class CountingSDK:
    """Answers from the fixture and reports the usage a real answer of the expected size would have."""

    def __init__(self, longer: float = 1.0):
        self.longer, self.cached, self.requests = longer, set(), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def with_options(self, **options):
        return self

    def create(self, **body):
        content = body['messages'][0]['content']
        blocks = content if isinstance(content, list) else [{'type': 'text', 'text': content}]
        prompt = ''.join(block['text'] for block in blocks)
        system = body['system'] if isinstance(body['system'], str) else ''.join(block['text'] for block in body['system'])
        step, number = self.step_of(prompt, system)
        read = write = 0
        plain = len(system) + len(json.dumps(body.get('output_config') or {}))
        for block in blocks:
            if block.get('cache_control'):
                key = (body['model'], system, block['text'])
                size, plain = plain + len(block['text']), 0  # The system prompt before the mark is cached with it.
                read, write = (size, 0) if key in self.cached else (0, size)
                self.cached.add(key)
            else:
                plain += len(block['text'])
        output = claude_ai.expected_output(step, body['model'], body['output_config']['effort']) * self.longer
        assert output <= body['max_tokens'], (step, output, body['max_tokens'])
        self.requests.append(step)
        label = f'Story scene {number}' if step == 'scene' else LABELS[step]
        usage = SimpleNamespace(input_tokens=int(plain / CHARS), output_tokens=int(output), cache_read_input_tokens=int(read / CHARS),
                                cache_creation_input_tokens=int(write / CHARS))
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=json.dumps(text_of(label, prompt)))],
                               stop_reason='end_turn', usage=usage, model=body['model'])

    @staticmethod
    def step_of(prompt: str, system: str) -> tuple[str, int]:
        if '\nNow scene ' in prompt:
            return 'scene', int(prompt.split('\nNow scene ')[1].split(' ')[0])
        for step, words in (('facts', '<sources>'), ('human', 'Take the full script'), ('telling', 'This time do not write scene by scene'), ('pick', '<telling_1>'), ('story_fix', 'Only these lines still need'),
                            ('story_plan', 'Show me the plan and wait'), ('pictures', 'pictures: for every line'),
                            ('package', 'thumbnail_ideas: 4 concepts'), ('factcheck', '<claims>')):
            if words in prompt:
                return step, 0
        raise AssertionError(prompt[:200])


def tell(longer: float = 1.0, *, changes: int = 0, minutes: int = 10) -> tuple:
    """Every request of one video, as autopilot._story_script sends them: (engine, the steps in order)."""
    # Never read the real .env, and hide any real Claude setting of this process.
    clean = {key: value for key, value in os.environ.items() if not key.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_'))}
    sdk = CountingSDK(longer)
    with patch.object(claude_ai, '_env_loaded', True), patch.dict(os.environ, clean, clear=True), \
            patch.object(claude_ai, '_sdk_client', return_value=sdk):
        engine = claude_ai.ClaudeEngine(kind='long')
        teller = story.Storyteller(engine, longform.ask, story.Desk(None), name=NAME, sources=CASE + '\n' + CASE,  # 1,900 words.
                                   total=143 * minutes, minutes=minutes)
        # The free checks always find something in a real draft: the one repair is part of the price.
        real, teller.check = teller.check, lambda rows: real(rows) or [{'line': 1, 'why': 'it is stiff', 'hard': False}]
        teller.plan()
        for _ in range(changes):
            teller.budget()
            if not teller.purse.fits('story_plan'):
                break
            teller.plan('Start at the gate.')
        told = teller.finish()
        chapters, _ = story.chapters_of(told, longform.sentences)
        plan = {'title': NAME, 'topic': NAME, 'genre': 'fear', 'era': 'December 1900', 'region': 'Scotland', 'wiki_title': NAME, 'story': told,
                'description': 'x' * 500, 'chapters': [{'title': 'The kitchen'}] * 7, 'thumbnail_ideas': []}
        teller.budget()
        photos = [f'Eilean Mor and its lighthouse from the west landing, {1900 + number}, photograph by the Board' for number in range(24)]   # As long as they get.
        teller.ask('package', story.package_prompt(told, NAME, 'Flannan Isles', False, photos), story.package_schema(
            longform.FEAR_MOODS, longform.THUMB_STYLES_FEAR, longform.THUMB_BOUNDS), 'Story package', max_tokens=6000, system=story.PACKAGE_SYSTEM)
        teller.desk.put(engine, package={})
        teller.budget()
        teller.desk.put(engine, fact_rows=longform.fact_check(engine, plan, chapters, case_file=CASE + '\n' + CASE, strict=True))
        teller.budget()
        lines = sum(len(segment['lines']) for chapter in chapters for segment in chapter['segments'])
        teller.ask('pictures', story.pictures_prompt(told, chapters, longform.picture_rules(plan), longform.music_family('x', 'fear')[1]),
                   story.PICTURES_SCHEMA, 'Story pictures', max_tokens=min(16000, 10000 + 60 * lines), system='You choose pictures.')
    return engine, sdk.requests


def table(engine) -> list[tuple]:
    rows: dict = {}
    for call in engine.calls:
        row = rows.setdefault((call['step'], call['model']), [0, 0, 0, 0, 0.0])
        for place, key in enumerate(('input_tokens', 'cache_read_input_tokens', 'output_tokens')):
            row[place + 1] += call[key] + (call['cache_creation_input_tokens'] if key == 'input_tokens' else 0)
        row[0] += 1
        row[4] += call['cost_usd']
    return [(*key, *row) for key, row in rows.items()]


class StoryCostTests(unittest.TestCase):
    def test_a_ten_minute_story_fits_under_the_cap_with_its_fact_check(self):
        engine, steps = tell()
        self.assertEqual(steps, ['facts', 'story_plan', *['scene'] * 7, 'human', 'telling', 'pick', 'story_fix', 'package', 'factcheck', 'pictures'])
        self.assertLess(engine.budget.spent, 3.00)  # 5 cents of it: every scene reads the scenes before it.
        models = {(call['step'], call['model']) for call in engine.calls}
        for step in ('story_plan', 'human', 'telling', 'pick', 'package'):
            self.assertIn((step, FABLE), models)
        self.assertEqual({model for step, model in models if step == 'scene'}, {FABLE})  # Every spoken word by one writer.
        self.assertGreater(sum(call['cache_read_input_tokens'] for call in engine.calls if call['step'] == 'scene'), 8000)

    def test_answers_that_run_long_or_changes_of_the_plan_never_cross_the_cap(self):
        for longer, changes in ((1.0, 1), (1.0, 3), (1.25, 0), (1.25, 2), (1.4, 0)):
            with self.subTest(longer=longer, changes=changes):
                engine, steps = tell(longer, changes=changes)
                self.assertLessEqual(engine.budget.spent, engine.budget.hard)
                for step in ('human', 'package', 'factcheck', 'pictures'):  # What the video cannot do without is still there.
                    self.assertEqual(steps.count(step), 1, step)
                self.assertEqual(steps.count('scene'), 7)

    def test_the_expected_input_sizes_are_those_of_the_real_requests(self):
        """STEP_TOKENS decides what the router thinks a request costs. The fixture's fact sheet and script are shorter than a real
        10-minute one, so the expectation lies above what is measured here, but not far."""
        engine, _ = tell()
        sizes: dict = {}
        for call in engine.calls:
            sizes.setdefault(call['step'], []).append(
                call['input_tokens'] + call['cache_read_input_tokens'] + call['cache_creation_input_tokens'])
        for step in ('facts', 'story_plan', 'scene', 'human', 'telling', 'pick', 'story_fix', 'pictures'):
            size, expected = sum(sizes[step]) / len(sizes[step]), claude_ai.STEP_TOKENS[step][0]  # Scene 7 reads six more than scene 1.
            self.assertTrue(size <= expected <= 1.7 * size, (step, size, expected))


# The app no longer cuts an answer short (1 January 2027): the only limit left is the model's own, and an answer that
# really writes that much is the one thing that can take a video past its cap. This is what one such answer costs.
ONE_FULL_ANSWER = max(claude_ai.worst_cost('human', model, size) for model, size in claude_ai.MODEL_MAX_OUTPUT.items())


class CutOff(CountingSDK):
    """The first answers of the human pass stop at max_tokens (all the model can write): paid for, and thrown away."""

    def __init__(self, cuts: int):
        super().__init__()
        self.cuts = cuts

    def create(self, **body):
        answer = super().create(**body)
        if self.requests[-1] == 'human' and self.cuts:
            self.cuts -= 1
            answer.usage.output_tokens, answer.stop_reason = body['max_tokens'], 'max_tokens'
        return answer


class PaidForNothingTests(unittest.TestCase):
    def test_answers_that_were_cut_off_count_when_the_owner_presses_go_on(self):
        """An answer cut off at its limit is paid for. "Go on" starts a new engine from story.json: it has to know that money, or
        the cap starts again lower and request after request is sent past it. One full answer can cross the cap; nothing is
        started after it."""
        clean = {key: value for key, value in os.environ.items() if not key.startswith(('ANTHROPIC_', 'LOCAL_SHORTS_', 'CLAUDE_'))}
        for cuts in (1, 2, 4):
            with self.subTest(cuts=cuts), tempfile.TemporaryDirectory() as folder, patch.object(claude_ai, '_env_loaded', True), \
                    patch.dict(os.environ, clean, clear=True), patch.object(claude_ai, '_sdk_client', return_value=CutOff(cuts)):
                really, told = 0.0, None
                for press in range(6):
                    engine, desk = claude_ai.ClaudeEngine(kind='long'), story.Desk(Path(folder))
                    before = desk.restore(engine)
                    self.assertAlmostEqual(before, really, places=3)  # Nothing that was paid is forgotten.
                    teller = story.Storyteller(engine, longform.ask, desk, name=NAME, sources=CASE, total=1430)
                    try:
                        teller.plan()
                        told = teller.finish()
                    except claude_ai.AIError:
                        pass
                    really += engine.budget.spent - before
                    self.assertLessEqual(really, engine.budget.hard + ONE_FULL_ANSWER)
                    if told is not None:
                        break
                self.assertIsNotNone(told)  # And there is still a story: the scenes as first written, when no room is left.
                self.assertTrue(cuts < 4 or any('no room left' in note for note in told['report']['notes']), told['report']['notes'])


if __name__ == '__main__':
    for longer, changes in ((1.0, 0), (1.25, 0), (1.0, 2)):
        made, _ = tell(longer, changes=changes)
        print(f'\nanswers x{longer}, {changes} change(s) of the plan: ${made.budget.spent:.2f} of ${made.budget.hard:.2f}')
        for step, model, count, fresh, read, out, cost in table(made):
            print(f'  {step:<11} {model:<17} x{count}  in {fresh:>6}  cached {read:>6}  out {out:>6}  ${cost:.3f}')
