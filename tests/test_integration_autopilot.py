"""The real run path, wired end to end (stage S9b and the music/judge/no-repeat integration).

Every run here is a full long video (or a batch of shorts) through AutopilotService with every render, voice and
Claude request faked: nothing is sent to the real Claude API, nothing is rendered by ffmpeg, the shared channel
ledger is never touched (each test brings its own ledger), and no GPU is used.

What is checked:
- the Claude engine is made for the run's kind (ClaudeEngine(kind='long'|'short'));
- the judge flow: pitches -> gate 1 -> the plan built on the chosen pitch -> openings (gate 2) -> chapters ->
  gate 3 review with its targeted rewrites kept only after an A/B, the package and the fact check; below the
  bar, autopilot changes topic once (an idea it chose, under SWITCH_SPEND spent), a creator's own idea carries
  on and is flagged "below bar"; the run's hard cap ends it cleanly;
- the never-repeat rule: an idea already made is skipped, a finished script that copies an earlier video is
  rewritten once and else the topic changes (or the run stops for a creator's idea), a made video is recorded,
  the ledger is filled once at startup, shorts get the ledger's check;
- the music: family and moods from niche, genre and the plan, one continuous score for the whole video, the
  music bank hook (pick, commit, release) for long videos and shorts, and the made beds without it;
- chill beats: the narration pause after a payoff, the held pictures (zero cuts) and the dips in the score;
- fear media: footage asked in the fear genre, the fear look of the pictures (style, era, region, safety
  rewrite), the fear grade and scenes in the edit;
- the mix report on the run and its note when the mix misses -14 LUFS / -1 dBTP;
- the page shows the cost by step and the judge's flags.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import autopilot  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
from claude_ai import AIError  # noqa: E402
import judge  # noqa: E402
import longform  # noqa: E402
from test_autopilot import FakeVoice  # noqa: E402
import test_autopilot_fear as fear_run_fixtures  # noqa: E402
from test_autopilot_fear import (CASE_TEXT, FEAR_IDEA, FIXED_LENGTH, STAMP, fake_render_chapter,  # noqa: E402
                                 fake_thumbnailer, no_footage)
import test_explainer_unchanged as explainer_fixtures  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402
import voice as voice_module  # noqa: E402

MODEL = 'claude-opus-5-6'
SOUNDS = {'sfx': {}, 'music': {}}
# Six body chapters, each with its own sentences: the script ledger and the repeat checks have nothing to send back.
BODY_LINES = [
    ('The relief crew tied up at the east landing and shouted for the keepers.',
     'Nobody answered, and the lamp room windows stayed dark.',
     'The supply boxes from the last visit were still stacked by the steps.'),
    ('Joseph Moore found the kitchen table set for a meal that was never eaten.',
     'A chair lay on its side, as if someone had stood up in a hurry.',
     'The fire in the range had been cold for days.'),
    ('The log book was the next thing the board looked at.',
     'Its last entries described a fierce gale on the fifteenth.',
     'After that date the pages were blank.'),
    ('Investigator Robert Muirhead arrived on the island a week later.',
     'He walked the paths with Moore and wrote down every detail.',
     'His report blamed the weather and closed the case.'),
    ('On the west landing the railings were twisted and bent.',
     'A box of ropes kept high on the cliff had been torn away.',
     'Turf had been ripped from the clifftop far above the water.'),
    ('Some on the mainland whispered about a curse on the islands.',
     'Others pointed to a quarrel between the three men.',
     'The record supports only the storm, and leaves the rest unanswered.'),
]
REWRITTEN = 'The rewritten chapter now ends on the twisted railings above the sea.'
COPIED = 'This exact sentence was already said in an earlier video of the channel.'


def fear_chapter(index: int, rewrite: bool = False) -> dict:
    if index == 0:
        rows = [{'say': say, 'visual': 'lighthouse storm', 'shots': ['empty stone steps'], 'visual_alt': 'rain window night',
                 'headline': '', 'beat': 'tension' if number in (1, 2) else 'calm', 'caption': ''}
                for number, say in enumerate(fear_fixtures.GOOD)]
        return {'segments': rows, 'check_facts': ['The relief boat arrived on 26 December 1900.']}
    lines = list(BODY_LINES[(index - 1) % len(BODY_LINES)])
    if rewrite:
        lines[2] = REWRITTEN
    beats = ('tension', 'reveal', 'calm')
    return {'segments': [{'say': say, 'visual': visual, 'beat': beat, 'caption': ''}
                         for say, visual, beat in zip(lines, ('empty stone steps', 'coat on a hook', 'lighthouse storm'),
                                                      beats)],
            'check_facts': ['The light was seen dark on 15 December 1900.']}


def explainer_chapter(index: int, rewrite: bool = False) -> dict:
    if index == 0:
        return explainer_fixtures.opening_item()
    item = deepcopy(explainer_fixtures.chapter_item(4))
    for number, segment in enumerate(item['segments']):  # Each chapter says new things.
        segment['say'] = f'Chapter {index + 1} point {number + 1}: ' + segment['say']
    return item


class RecordingEngine:
    """A Claude engine that answers by request label and keeps calls like ClaudeEngine (label, model, step, cost)."""
    name = 'claude'

    def __init__(self, plans, chapter, *, cost: float = 0.01, copied_chapter: int | None = None,
                 rewrite_clean: bool = True, spent: float = 0.0):
        self.plans, self.chapter, self.cost = list(plans), chapter, cost
        self.copied_chapter, self.rewrite_clean = copied_chapter, rewrite_clean
        self.calls, self.lock = [], threading.Lock()
        if spent:  # Money already spent before the pitches (the cost guard reads engine.calls).
            self.calls.append({'label': 'earlier', 'model': MODEL, 'step': 'other', 'cost_usd': spent, 'prompt': ''})

    def ask_json(self, system, prompt, schema, **options):
        label = options.get('label', '')
        with self.lock:
            self.calls.append({'label': label, 'model': options.get('model') or MODEL, 'step': options.get('step'),
                               'cost_usd': self.cost, 'prompt': prompt})
            if label == 'Long video plan':
                return deepcopy(self.plans.pop(0) if len(self.plans) > 1 else self.plans[0])
        found = re.fullmatch(r'Long video chapter (\d+)( rewrite)?', label)
        if not found:
            raise AIError(f'This fake engine has no answer for "{label}".')
        index, rewrite = int(found.group(1)) - 1, bool(found.group(2))
        chapter = self.chapter(index, rewrite)
        if index == self.copied_chapter and not (rewrite and self.rewrite_clean):
            chapter['segments'][-1]['say'] = COPIED
        return deepcopy(chapter)

    def labels(self) -> list[str]:
        return [call['label'] for call in self.calls]

    def summary(self):
        steps: dict = {}
        for call in self.calls:
            row = steps.setdefault(call['step'] or 'other', {'calls': 0, 'cost_usd': 0.0})
            row['calls'] += 1
            row['cost_usd'] = round(row['cost_usd'] + call['cost_usd'], 4)
        return {'engine': 'claude', 'calls': len(self.calls), 'by_step': steps,
                'estimated_cost_usd': round(sum(call['cost_usd'] for call in self.calls), 4),
                'budget': {'hard_cap_usd': 2.0}}


class FakeLedger:
    """The channel ledger (history.History) as the run path uses it. A script with COPIED in it repeats an earlier
    video; topics in blocked repeat an earlier video."""

    def __init__(self, blocked=(), records=(), backfill_error=False):
        self.blocked, self._records, self.backfill_error = set(blocked), list(records), backfill_error
        self.scripts, self.topics, self.backfilled, self.recorded = [], [], [], []

    def check_script(self, text, kind, exclude_run='', **options):
        self.scripts.append(text)
        if COPIED in text:
            return {'verdict': 'block', 'ok': False, 'reason': 'it copies "An old video"', 'closest': 'An old video',
                    'near_copies': [{'number': 1, 'sentence': COPIED}]}
        return {'verdict': 'pass', 'ok': True, 'reason': '', 'near_copies': []}

    def check_topic(self, topic, title='', kind='long', **options):
        self.topics.append((topic, title, kind, options))
        if topic in self.blocked:
            return {'verdict': 'block', 'ok': False, 'reason': f'"{topic}" was already made'}
        return {'verdict': 'pass', 'ok': True, 'reason': ''}

    def made_rows(self, limit, genre=None):
        return [{'title': 'An old video', 'genre': genre}]

    def records(self):
        return list(self._records)

    def backfill(self, force=False):
        if self.backfill_error:
            raise OSError('disk trouble')
        self.backfilled.append(force)
        return 3


class FakeBank:
    """The idea list with a channel ledger behind it: ideas handed out in order, and what the run told it."""

    def __init__(self, ideas, ledger=None, case_text=CASE_TEXT):
        self.ideas, self.ledger, self.case_text = [deepcopy(idea) for idea in ideas], ledger, case_text
        self.statuses, self.finished, self.remembered, self.released, self.added = {}, [], [], [], []

    def made_titles(self, niche):
        return []

    def next_and_reserve(self, niche, run_id):
        for idea in self.ideas:
            if self.statuses.get(idea['id']) not in ('skipped', 'held', 'made'):
                self.statuses[idea['id']] = 'held'
                return deepcopy(idea)
        return None

    def reserve(self, niche, idea_id, run_id):
        idea = next(idea for idea in self.ideas if idea['id'] == idea_id)
        self.statuses[idea_id] = 'held'
        return deepcopy(idea)

    def release(self, niche, run_id):
        self.released.append(run_id)
        for key, status in self.statuses.items():
            if status == 'held':
                self.statuses[key] = 'new'

    def set_status(self, niche, idea_id, status):
        self.statuses[idea_id] = status
        return {}

    def check_repeat(self, topic, title='', kind='long', **options):
        if self.ledger is None:
            return {'verdict': 'pass', 'ok': True, 'reason': ''}
        return self.ledger.check_topic(topic, title, kind, **options)

    def remember(self, run, index=None):
        self.remembered.append((run['id'], index))
        return [{'run': run['id']}]

    def add(self, niche, ideas, source='plan', **options):
        self.added.append(len(ideas))
        return []

    def case_file(self, title, fetch=None):
        return self.case_text

    def finish(self, niche, run_id, title):
        self.finished.append(title)
        for key, status in self.statuses.items():
            if status == 'held':
                self.statuses[key] = 'made'

    def release_orphans(self, active):
        return None


def verdict(stage: str, status: str, best: int | None = 0, lacks: str = '') -> judge.Verdict:
    return judge.Verdict(stage=stage, genre='fear', rubric_version='test', status=status, best=best, lacks=lacks,
                         reasons=['the hook is flat'] if status == 'below_bar' else [],
                         judge_substituted=status == 'substituted')


class FakeJudge:
    """judge.Judge with scripted answers (set with FakeJudge.reset before the run; the answers are shared by
    the judges of one run, one per topic); every call is recorded."""
    script: dict = {}
    made: list = []
    pitch_answers: list = []
    opening_answers: list = []

    @classmethod
    def reset(cls, script: dict) -> None:
        cls.script, cls.made = dict(script), []
        cls.pitch_answers = list(script.get('pitches', ['pick']))
        cls.opening_answers = list(script.get('openings', ['pick']))

    def __init__(self, engine, genre, context=None, *, minutes=15, wpm=None):
        self.genre, self.context, self.asked = genre, context, []
        FakeJudge.made.append(self)

    def _next(self, answers: list, default='pick'):
        return answers.pop(0) if len(answers) > 1 else (answers[0] if answers else default)

    def pitches(self, candidates, *, retry=False):
        self.asked.append(('pitches', [pitch.get('title') for pitch in candidates], retry))
        answer = self._next(self.pitch_answers)
        if isinstance(answer, Exception):
            raise answer
        return verdict('pitch', answer, best=self.script.get('pitch_best', 1), lacks='a concrete first image')

    def openings(self, candidates, plan=None, *, retry=False):
        self.asked.append(('openings', len(candidates), retry, [candidate.get('writer') for candidate in candidates]))
        return verdict('opening', self._next(self.opening_answers), best=self.script.get('opening_best', 0))

    def allow(self, item):
        self.asked.append(('allow', item))
        return item not in self.script.get('cut', ())

    def opening_writer(self):
        return MODEL

    def rewrites_allowed(self, weak):
        return list(weak)[:2]

    def ab(self, old, new, *, number=None, plan=None, before='', after=''):
        self.asked.append(('ab', number))
        return judge.ABResult(keep_new=self.script.get('keep_new', True), verdict=verdict('chapter', 'pick'))

    def review(self, plan, chapters, *, notes=(), titles=(), **options):
        self.asked.append(('review', len(chapters), list(titles)))
        self.weakest_first = options.get('weakest_first')
        weak = self.script.get('weak', [])
        return judge.Review(genre=self.genre, rubric_version='test', chapter_rubric_version='test', status='ok',
                            weak=list(weak), title=self.script.get('title'),
                            chapters=[{'index': index, 'number': index + 1, 'problem': 'the middle sags',
                                       'fix': 'end on the twisted railings'} for index in weak])

    def summary(self):
        return {'genre': self.genre, 'gates': [list(row) for row in self.asked],
                'below_bar': [], 'judge_substituted': False, 'cost_usd': 0.0}


def fake_assemble_checked(report: dict | None):
    def assemble(*, work, output, **options):
        if report is None:
            raise RuntimeError('ffmpeg failed while mixing')
        (Path(work) / output).write_bytes(b'video')
        return {'file': str(Path(work) / output), **report}
    return assemble


GOOD_MIX = {'lufs': -14.1, 'true_peak': -1.4, 'ok': True, 'passes': 1, 'master_db': 0.0, 'limit': -1.0,
            'silent': [], 'phone_lufs': -20.0, 'phone_drop': 3.0}


class Recorder:
    """Wraps a function and keeps every call's arguments; calls through unless an answer is given."""

    def __init__(self, real=None, answer=None):
        self.real, self.answer, self.calls = real, answer, []

    def __call__(self, *args, **options):
        self.calls.append((args, options))
        if self.real is not None:
            return self.real(*args, **options)
        return self.answer(*args, **options) if callable(self.answer) else self.answer


def pitches_writer(log: list):
    """write_pitches: three pitches; a retry (told what to avoid) brings three new ones."""
    def write(engine, niche, minutes, hot, *, k=3, avoid=(), judge_note='', **options):
        log.append({'avoid': list(avoid), 'judge_note': judge_note, **options})
        round_ = len(log)
        return [{'title': f'Pitch {round_}.{number}', 'angle': f'angle {number}', 'hook_type': 'cold_moment',
                 'hook_line': f'Hook {round_}.{number}', 'topic': f'topic {round_}.{number}'} for number in range(1, k + 1)]
    return write


def run_long(engine, bank, niche='ghost stories', *, judge_script=None, pitches=None, package=None, facts=None,
             mix=GOOD_MIX, music_bank=None, plan_extra=None, chill=None, submit=None, record=None, beds=None):
    """One long run through the real run path, with renders, voice and Claude faked. Returns the run, the post kit
    and the recorders (record) of the media calls."""
    record = record if record is not None else {}
    FakeJudge.reset(judge_script or {})
    pitch_log = record.setdefault('pitches', [])
    real_plan = longform.write_plan

    def write_plan(*args, **options):
        record.setdefault('plan', []).append(options)
        plan = real_plan(*args, **options)
        return {**plan, **(plan_extra or {})}

    record['fear_scenes'] = Recorder(autopilot.fear_scenes)
    record['sound_design_fear'] = Recorder(autopilot.sound_design_fear)
    # A bed per mood, named for it (sounds.bed_for_mood makes or finds the real ones): no audio is made here.
    record['beds'] = Recorder(answer=beds if beds is not None else
                              (lambda pack, mood, title, **options: Path(f'{mood}-bed.wav')))
    record['music_score'] = Recorder(answer=lambda path, duration, sections, **options: {'file': path, 'lufs': -30.0,
                                                                                          'silent': []})
    record['assemble'] = Recorder(fake_assemble_checked(mix))
    record['phone'] = Recorder(answer=[{'start': 1.0, 'end': 2.0, 'ok': True}])
    record['render'] = Recorder(fake_render_chapter)
    record['fetch'] = Recorder(answer=lambda *args, **options: no_footage())

    def fetch(self, *args, **options):  # _fetch_chapter as a method: the genre reaches the footage search.
        return record['fetch'](*args, **options)

    def targets(minutes, count, **options):  # Each chapter's target is what its fake answer says: never too short.
        return [max(20, sum(len(str(segment.get('say', '')).split()) for segment in engine.chapter(index)['segments']))
                for index in range(count)]

    patches = [patch.object(autopilot, 'render_chapter', record['render']),
               patch.object(autopilot, 'assemble_checked', record['assemble']),
               patch.object(autopilot, 'music_score', record['music_score']),
               patch.object(autopilot, 'phone_check', record['phone']),
               patch.object(autopilot, 'fear_scenes', record['fear_scenes']),
               patch.object(autopilot, 'sound_design_fear', record['sound_design_fear']),
               patch.object(autopilot, 'check_video', lambda path, duration: {'duration': FIXED_LENGTH, 'size_mb': 1.0}),
               patch.object(autopilot, 'effects_track', lambda path, duration, events: path),
               patch.object(autopilot, 'timestamp', lambda: STAMP),
               patch.object(autopilot, 'chapter_words', targets),
               patch.object(autopilot, 'bed_for_mood', record['beds']),
               patch.object(autopilot, 'write_plan', write_plan),
               patch.object(autopilot, 'write_pitches', pitches or pitches_writer(pitch_log)),
               patch.object(autopilot, 'write_package', Recorder(answer=package if package is not None else [
                   {'title': 'A package title', 'thumbnail_text': 'GONE', 'highlight': '', 'why': ''}])),
               patch.object(autopilot, 'fact_check', Recorder(answer=facts if facts is not None else [])),
               patch.object(judge, 'Judge', FakeJudge),
               patch.object(AutopilotService, '_fetch_chapter', fetch),
               patch.object(longform, 'opening_model', return_value=''),
               patch.dict(os.environ, {'JUDGE_EXPLAINER': '0', 'STORY_MODE': '0'})]  # The older way's long videos.
    if chill is not None:
        patches.append(patch.object(autopilot, 'chill_moments', chill))
    with tempfile.TemporaryDirectory() as folder:
        for one in patches:
            one.start()
        try:
            service = AutopilotService(Path(folder), engine_factory=lambda: engine, youtube_factory=lambda: None,
                                       pexels_factory=lambda: None, long_pexels_factory=lambda: object(),
                                       voice_factory=lambda voice_id, speed=None: FakeVoice(),
                                       sound_pack=lambda: SOUNDS, topics=bank, thumbnailer=fake_thumbnailer,
                                       thumb_matcher_factory=lambda: None, music_bank=music_bank)
            try:
                run = service.submit(niche, kind='long', minutes=10, look='footage', **(submit or {}))
                deadline = time.monotonic() + 60
                while service.snapshot(run['id'])['status'] not in autopilot.TERMINAL:
                    if time.monotonic() > deadline:
                        raise AssertionError('The fake long run did not finish.')
                    time.sleep(0.02)
                run = service.snapshot(run['id'])
                post = Path(folder, 'autopilot', run['id'], 'post1.txt')
                kit = post.read_text(encoding='utf-8') if post.is_file() else ''
                made = Path(folder, 'autopilot', run['id'], 'long1.mp4').is_file()
            finally:
                service.close()
        finally:
            for one in reversed(patches):
                one.stop()
    return {'run': run, 'kit': kit, 'made': made, 'record': record, 'judges': list(FakeJudge.made)}


def fear_engine(**options) -> RecordingEngine:
    return RecordingEngine([fear_fixtures.fear_item()], fear_chapter, **options)


IDEA_B = {'id': 'mary', 'topic': 'The Mary Celeste', 'angle': 'A ship found sailing with nobody aboard',
          'format': 'disappearance', 'pillar': 'disappearances', 'genre': 'fear', 'wiki_title': 'Mary Celeste'}


# ----- the engine ----------------------------------------------------------------------------------------------------

class EngineKindTests(unittest.TestCase):
    def service(self, factory):
        return AutopilotService(Path(self.enterContext(tempfile.TemporaryDirectory())), engine_factory=factory,
                                youtube_factory=lambda: None, pexels_factory=lambda: None)

    def test_a_factory_that_takes_kind_gets_long_or_short(self):
        asked = []
        service = self.service(lambda kind='long': asked.append(kind) or object())
        self.addCleanup(service.close)
        service._engine({'kind': 'long'})
        service._engine({'kind': 'shorts'})
        self.assertEqual(asked, ['long', 'short'])

    def test_an_old_factory_without_kind_still_works(self):
        engine = object()
        service = self.service(lambda: engine)
        self.addCleanup(service.close)
        self.assertIs(service._engine({'kind': 'long'}), engine)

    def test_the_default_factory_makes_a_claude_engine_for_the_kind(self):
        made = []
        with patch.object(autopilot, 'claude_allowed', return_value=True), \
                patch.object(autopilot, 'ClaudeEngine', side_effect=lambda kind='long': made.append(kind) or object()):
            service = AutopilotService(Path(self.enterContext(tempfile.TemporaryDirectory())),
                                       youtube_factory=lambda: None, pexels_factory=lambda: None)
            self.addCleanup(service.close)
            service._engine({'kind': 'long'})
            service._engine({'kind': 'shorts'})
        self.assertEqual(made[-2:], ['long', 'short'])

    def test_no_claude_key_means_no_engine(self):
        with patch.object(autopilot, 'claude_allowed', return_value=False):
            service = AutopilotService(Path(self.enterContext(tempfile.TemporaryDirectory())),
                                       youtube_factory=lambda: None, pexels_factory=lambda: None)
            self.addCleanup(service.close)
            self.assertIsNone(service._engine({'kind': 'long'}))


# ----- the judge's gates ---------------------------------------------------------------------------------------------

class JudgeFlowTests(unittest.TestCase):
    def test_the_plan_is_built_on_the_pitch_the_judge_picked(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, judge_script={'pitch_best': 2})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        plan_call = made['record']['plan'][0]
        self.assertEqual(plan_call['pitch']['title'], 'Pitch 1.3')  # best=2: the third pitch.
        self.assertEqual(run['shorts'][0]['pitch']['title'], 'Pitch 1.3')
        self.assertEqual(len(made['record']['pitches']), 1)  # No retry: the pick passed the bar.
        self.assertEqual(made['record']['pitches'][0]['genre'], 'fear')
        self.assertIn(CASE_TEXT, made['record']['pitches'][0]['case_file'])
        self.assertNotIn('below_bar', run)
        self.assertIn('judge', run)
        self.assertEqual(engine.labels().count('Long video plan'), 1)

    def test_gate_2_compares_two_openings_from_one_writer_and_gate_3_reviews_the_script(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank)
        asked = made['judges'][0].asked
        openings = [row for row in asked if row[0] == 'openings']
        self.assertEqual(openings[0][1], 2)
        self.assertEqual(openings[0][3], [MODEL, MODEL])  # Both written by the judge's chosen writer.
        self.assertEqual([call['model'] for call in engine.calls if call['label'] == 'Long video chapter 1'],
                         [MODEL, MODEL])
        review = next(row for row in asked if row[0] == 'review')
        self.assertEqual(review[1], 7)
        self.assertIn('A package title', review[2])  # The package's titles are offered to the review.
        # The plan's own title comes first; it gains the case's name when nobody picked one that has it.
        self.assertEqual(f'Flannan Isles: {review[2][0]}', made['run']['shorts'][0]['title'])

    def test_gate_3_gets_the_local_weakest_first_ranking(self):
        # When the budget shrinks the review, the judge reads the chapters the free local checks rank weakest.
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank)
        ranked = made['judges'][0].weakest_first
        self.assertEqual(sorted(ranked), list(range(7)))

    def test_a_weak_chapter_is_rewritten_and_kept_only_when_the_judge_prefers_it(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, judge_script={'weak': [3], 'title': 'A sharper title from the review'})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertIn('Long video chapter 4 rewrite', engine.labels())
        rewrite = next(call for call in engine.calls if call['label'] == 'Long video chapter 4 rewrite')
        self.assertIn('the middle sags', rewrite['prompt'])
        self.assertIn('end on the twisted railings', rewrite['prompt'])
        self.assertIn(REWRITTEN, run['shorts'][0]['script'])
        self.assertIn(('ab', 4), made['judges'][0].asked)
        # The judge's pick, with the case's name viewers search for (named_title).
        self.assertEqual(run['shorts'][0]['title'], 'Flannan Isles: A sharper title from the review')
        self.assertEqual(run['shorts'][0]['seo']['title'], 'Flannan Isles: A sharper title from the review')

    def test_a_rewrite_the_judge_does_not_prefer_is_thrown_away(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, judge_script={'weak': [3], 'keep_new': False})
        self.assertIn('Long video chapter 4 rewrite', engine.labels())
        self.assertNotIn(REWRITTEN, made['run']['shorts'][0]['script'])

    def test_below_the_bar_the_pitches_are_written_again_once_told_what_was_missing(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, judge_script={'pitches': ['below_bar', 'pick']})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        first, second = made['record']['pitches']
        self.assertEqual(first['avoid'], [])
        self.assertEqual(len(second['avoid']), 3)
        self.assertEqual(second['judge_note'], 'a concrete first image')
        retry = [row for row in made['judges'][0].asked if row[0] == 'pitches'][1]
        self.assertTrue(retry[2])
        self.assertEqual(len(retry[1]), 4)  # Three new pitches and the best of the first three.
        self.assertNotIn('below_bar', run)

    def test_still_below_the_bar_autopilot_changes_its_own_topic_once(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA, IDEA_B])
        made = run_long(engine, bank, judge_script={'pitches': ['below_bar', 'below_bar', 'pick']})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(bank.statuses['flannan'], 'skipped')  # Never handed out again.
        self.assertEqual(bank.statuses['mary'], 'made')
        self.assertTrue(any(note.startswith('Changed the topic once: "The Flannan Isles keepers"')
                            for note in run['notes']), run['notes'])
        self.assertIn('below the script judge', run['topic_switched'])
        self.assertEqual(run['idea']['id'], 'mary')
        self.assertEqual(run['shorts'][0]['idea_id'], 'mary')
        self.assertEqual(len(made['judges']), 2)  # One judge per topic.
        self.assertEqual(engine.labels().count('Long video plan'), 1)  # The first topic never got a plan.
        self.assertEqual(run['completed_steps'], run['total_steps'])

    def test_the_topic_changes_only_once(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA, IDEA_B])
        made = run_long(engine, bank, judge_script={'pitches': ['below_bar']})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(sum(note.startswith('Changed the topic once') for note in run['notes']), 1)
        self.assertEqual(run['below_bar'], ['story pitch'])
        self.assertTrue(any(note.startswith('Below bar:') and 'already been changed once' in note
                            for note in run['notes']))

    def test_no_switch_once_too_much_was_spent(self):
        engine, bank = fear_engine(spent=0.6), FakeBank([FEAR_IDEA, IDEA_B])
        made = run_long(engine, bank, judge_script={'pitches': ['below_bar']})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertFalse(any(note.startswith('Changed the topic') for note in run['notes']))
        self.assertEqual(run['below_bar'], ['story pitch'])

    def test_a_creators_own_idea_is_never_swapped_and_is_flagged_below_bar(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA, IDEA_B])
        made = run_long(engine, bank, judge_script={'pitches': ['below_bar']}, submit={'topic_id': 'flannan'})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertTrue(run['chosen_idea'])
        self.assertEqual(run['idea']['id'], 'flannan')
        self.assertNotIn('mary', bank.statuses)
        self.assertEqual(run['below_bar'], ['story pitch'])
        self.assertIn('Below bar: the script judge rated the best story pitch below its bar, and the video was made '
                      'anyway because you chose this idea. Watch it before posting.', run['notes'])

    def test_a_judge_that_breaks_never_fails_the_video(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, judge_script={'pitches': [RuntimeError('judge down')]})
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertIn(autopilot.JUDGE_FAILED_NOTE.format('story pitches'), run['notes'])
        self.assertEqual(made['record']['plan'][0]['pitch']['title'], 'Pitch 1.1')  # The code tie-break chose.

    def test_no_pitch_at_all_means_the_plan_is_written_as_before(self):
        def no_pitches(*args, **options):
            raise AIError('Claude returned no usable pitch.')
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, pitches=no_pitches)
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertNotIn('pitch', made['record']['plan'][0])

    def test_the_hard_cap_stops_the_run_cleanly(self):
        def capped(*args, **options):
            raise AIError('Long video pitches: this run has about $1.95 of Claude spent or in progress, and the '
                          '"pitch" step (about $0.10) would cross the $2.00 limit. Raise CLAUDE_RUN_HARD_CAP in the '
                          '.env file to allow more.')
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, pitches=capped)
        run = made['run']
        self.assertEqual(run['status'], 'error')
        self.assertTrue(run['hard_cap'])
        self.assertIn('CLAUDE_RUN_HARD_CAP', run['error'])
        self.assertNotIn('Something went wrong', run['error'])
        self.assertFalse(made['made'])
        self.assertNotIn('Long video plan', engine.labels())  # Nothing more was asked.
        self.assertEqual(bank.statuses['flannan'], 'new')  # The idea goes back in the list.

    def test_the_fact_check_rewrites_the_worst_chapter_and_notes_the_rest(self):
        facts = [{'chapter': 3, 'claim': 'The log ended on the twentieth.', 'verdict': 'contradicted',
                  'evidence': 'It ended on the fifteenth.', 'fix': 'the fifteenth'},
                 {'chapter': 5, 'claim': 'Muirhead found a body.', 'verdict': 'unsupported', 'evidence': '', 'fix': ''}]
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, facts=facts)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        rewrite = next(call for call in engine.calls if call['label'] == 'Long video chapter 3 rewrite')
        self.assertIn('The log ended on the twentieth.', rewrite['prompt'])
        self.assertEqual(run['shorts'][0]['fact_check'], facts)
        self.assertTrue(any('Muirhead found a body.' in note for note in run['notes']))
        self.assertIn('Chapter 3 was rewritten to correct a claim the fact check found wrong: check it before '
                      'posting.', run['notes'])

    def test_an_explainer_has_no_judge_unless_the_owner_turns_it_on(self):
        engine = RecordingEngine([explainer_fixtures.plan_item()], explainer_chapter)
        bank = FakeBank([{'id': 'credit', 'topic': 'What a credit score really measures', 'angle': 'Five things',
                          'format': 'how_it_works', 'pillar': 'credit'}])
        made = run_long(engine, bank, 'personal finance')
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertEqual(made['judges'], [])
        self.assertEqual(made['record']['pitches'], [])
        self.assertNotIn('judge', made['run'])


# ----- never repeat --------------------------------------------------------------------------------------------------

class NoRepeatTests(unittest.TestCase):
    def test_an_idea_already_made_is_skipped_before_anything_is_written(self):
        ledger = FakeLedger(blocked={'The Flannan Isles keepers'})
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA, IDEA_B], ledger)
        made = run_long(engine, bank)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(bank.statuses['flannan'], 'skipped')
        self.assertEqual(run['idea']['id'], 'mary')
        self.assertIn('Skipped an idea already made: "The Flannan Isles keepers" was already made', run['notes'])

    def test_a_creators_idea_that_was_already_made_stops_the_run(self):
        ledger = FakeLedger(blocked={'The Flannan Isles keepers'})
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA], ledger)
        made = run_long(engine, bank, submit={'topic_id': 'flannan'})
        run = made['run']
        self.assertEqual(run['status'], 'error')
        self.assertIn('This idea was already made', run['error'])
        self.assertEqual(bank.statuses['flannan'], 'skipped')
        self.assertEqual(engine.calls, [])

    def test_pitches_and_plan_are_checked_against_the_ledger(self):
        ledger = FakeLedger()
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA], ledger)
        made = run_long(engine, bank)
        gate = made['record']['pitches'][0]['check']
        self.assertIs(made['record']['plan'][0]['check'], gate)
        verdict_ = gate({'topic': 'The Flannan Isles keepers', 'title': 'Gone', 'keyword': 'flannan'})
        self.assertEqual(verdict_['verdict'], 'pass')
        topic, title, kind, options = ledger.topics[-1]
        self.assertEqual((topic, title, kind), ('The Flannan Isles keepers', 'Gone', 'long'))
        self.assertEqual(options['niche'], 'ghost stories')
        self.assertEqual(options['subject'], FEAR_IDEA['wiki_title'])
        self.assertEqual(options['exclude_run'], made['run']['id'])

    def test_the_finished_script_is_checked_and_the_video_recorded(self):
        ledger = FakeLedger()
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA], ledger)
        made = run_long(engine, bank)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(run['shorts'][0]['history']['verdict'], 'pass')
        self.assertEqual(bank.remembered, [(run['id'], 1)])
        whole = [text for text in ledger.scripts if BODY_LINES[0][0] in text and BODY_LINES[5][0] in text]
        self.assertTrue(whole)  # The whole script, not only each chapter.

    def test_a_copied_script_is_rewritten_once_and_then_passes(self):
        ledger = FakeLedger()
        engine, bank = fear_engine(copied_chapter=4, rewrite_clean=True), FakeBank([FEAR_IDEA], ledger)
        made = run_long(engine, bank)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        rewrite = next(call for call in engine.calls if call['label'] == 'Long video chapter 5 rewrite')
        self.assertIn(COPIED, rewrite['prompt'])
        self.assertNotIn(COPIED, run['shorts'][0]['script'])
        self.assertEqual(bank.remembered, [(run['id'], 1)])

    def test_a_script_that_still_copies_changes_the_topic_then_stops(self):
        ledger = FakeLedger()
        engine, bank = fear_engine(copied_chapter=4, rewrite_clean=False), FakeBank([FEAR_IDEA, IDEA_B], ledger)
        made = run_long(engine, bank)
        run = made['run']
        self.assertEqual(run['status'], 'error')
        self.assertIn('This script repeats an earlier video, so it was not made', run['error'])
        self.assertTrue(any(note.startswith('Changed the topic once') and 'repeated an earlier video' in note
                            for note in run['notes']), run['notes'])
        self.assertEqual((bank.statuses['flannan'], bank.statuses['mary']), ('skipped', 'skipped'))
        self.assertEqual(engine.labels().count('Long video plan'), 2)
        self.assertFalse(made['made'])
        self.assertEqual(bank.remembered, [])

    def test_a_creators_idea_whose_script_copies_is_not_swapped(self):
        ledger = FakeLedger()
        engine, bank = fear_engine(copied_chapter=4, rewrite_clean=False), FakeBank([FEAR_IDEA, IDEA_B], ledger)
        made = run_long(engine, bank, submit={'topic_id': 'flannan'})
        self.assertEqual(made['run']['status'], 'error')
        self.assertEqual(engine.labels().count('Long video plan'), 1)
        self.assertNotIn('mary', bank.statuses)

    def test_the_judge_reads_recent_titles_from_this_ledger_only(self):
        ledger = FakeLedger()
        captured = []
        real = judge.context_for

        def context_for(genre, **options):
            captured.append(options)
            return real(genre, **options)
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA], ledger)
        with patch.object(judge, 'context_for', context_for):
            run_long(engine, bank)
        self.assertEqual(captured[0]['recent_titles'], [{'title': 'An old video', 'genre': 'fear'}])


class BackfillTests(unittest.TestCase):
    def service(self, ledger):
        service = AutopilotService(Path(self.enterContext(tempfile.TemporaryDirectory())),
                                   engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, topics=FakeBank([], ledger))
        self.addCleanup(service.close)
        return service

    def test_an_empty_ledger_is_filled_from_the_saved_runs(self):
        ledger = FakeLedger()
        self.assertEqual(self.service(ledger).backfill_history(), 3)
        self.assertEqual(ledger.backfilled, [True])

    def test_a_ledger_with_records_is_only_topped_up(self):
        ledger = FakeLedger(records=[{'run': 'old'}])
        self.service(ledger).backfill_history()
        self.assertEqual(ledger.backfilled, [False])

    def test_a_ledger_problem_never_stops_the_app(self):
        with self.assertLogs('autopilot', level='WARNING'):
            self.assertEqual(self.service(FakeLedger(backfill_error=True)).backfill_history(), 0)

    def test_no_ledger_means_nothing_to_do(self):
        self.assertEqual(self.service(None).backfill_history(), 0)

    def test_the_server_fills_the_ledger_once_at_startup(self):
        from fastapi.testclient import TestClient
        import main

        class Service:
            topics = None
            filled = 0

            def backfill_history(self):
                Service.filled += 1
                return 0

            def close(self):
                return None
        with TestClient(main.create_app(runner=lambda *args: {}, output_root=Path(
                self.enterContext(tempfile.TemporaryDirectory())), autopilot=Service())):
            pass
        self.assertEqual(Service.filled, 1)


class ShortsLedgerTests(unittest.TestCase):
    def test_shorts_are_written_with_the_ledgers_check_and_each_finished_one_is_recorded(self):
        from test_autopilot import PACK, ScriptEngine, fake_editor, short_item
        ledger = FakeLedger()
        bank = FakeBank([], ledger)
        seen = {}
        real = autopilot.write_shorts

        def write_shorts(engine, niche, count, hot, **options):
            seen.update(options)
            return real(engine, niche, count, hot, **options)
        engine = ScriptEngine({'shorts': [short_item(1), short_item(2)]})
        with tempfile.TemporaryDirectory() as folder, patch.object(autopilot, 'write_shorts', write_shorts):
            service = AutopilotService(Path(folder), engine_factory=lambda: engine, youtube_factory=lambda: None,
                                       pexels_factory=lambda: None, voice_factory=lambda voice_id: FakeVoice(),
                                       editor=fake_editor([]), sound_pack=lambda: PACK, topics=bank)
            try:
                run = service.submit('personal finance', 2)
                deadline = time.monotonic() + 20
                while service.snapshot(run['id'])['status'] not in autopilot.TERMINAL and time.monotonic() < deadline:
                    time.sleep(0.02)
                run = service.snapshot(run['id'])
            finally:
                service.close()
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertTrue(callable(seen['check']))
        self.assertEqual(bank.remembered, [(run['id'], 1), (run['id'], 2)])
        self.assertTrue(any('Most people keep their rainy day cash' in text for text in ledger.scripts))


# ----- music ---------------------------------------------------------------------------------------------------------

class FakeMusicBank:
    def __init__(self, folder: Path, *, fail=False):
        self.folder, self.fail = folder, fail
        self.picked, self.committed, self.released = [], [], []

    def pick(self, plan, run_id, title='', kind='long'):
        self.picked.append({'plan': plan, 'run_id': run_id, 'title': title, 'kind': kind})
        if self.fail:
            raise OSError('bank offline')
        if kind == 'short':
            return {'cues': [{'cue': 1, 'chapters': [1], 'mood': 'calm', 'path': str(self.folder / 'short.wav')}],
                    'description': '', 'report': []}
        return {'cues': [{'cue': 1, 'chapters': [1, 2, 3], 'mood': 'dread', 'path': str(self.folder / 'a.wav'),
                          'mix_path': str(self.folder / 'a-mix.wav')}],
                'description': 'Music: "Night Shore" by A Composer (CC BY 4.0)', 'report': ['bank: 1 cue from the bank']}

    def commit(self, run_id, title=''):
        self.committed.append((run_id, title))

    def release(self, run_id):
        self.released.append(run_id)


class MusicTests(unittest.TestCase):
    def test_one_score_plays_the_whole_video_with_moods_from_the_plan(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        music = run['shorts'][0]['music']
        self.assertEqual(music['family'], 'fear')
        self.assertEqual(len(music['moods']), 7)
        self.assertEqual(music['source'], 'synth')
        scores = made['record']['music_score'].calls
        self.assertEqual(len(scores), 1)  # One track, the first second to the last.
        (path, duration, sections), options = scores[0]
        self.assertEqual(Path(path).name, 'music.wav')
        self.assertGreater(duration, 0)
        self.assertEqual(sections[0][0], 0.0)
        self.assertIn('dips', options)
        assembled = made['record']['assemble'].calls[0][1]
        self.assertEqual(assembled['music'], path)
        self.assertEqual(assembled['genre'], 'fear')
        self.assertEqual(assembled['bed_lufs'], -30.0)

    def test_without_beds_on_disk_the_video_is_mixed_without_music_and_still_made(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        with patch.object(autopilot, 'short_bed', return_value=None):
            made = run_long(engine, bank, beds=lambda *args, **options: None)
        self.assertEqual(made['run']['status'], 'ready')
        self.assertEqual(made['record']['music_score'].calls, [])
        self.assertIsNone(made['record']['assemble'].calls[0][1]['music'])

    def test_the_music_bank_picks_the_beds_and_keeps_them_once_the_video_is_made(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        music_bank = FakeMusicBank(folder)
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, music_bank=music_bank)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        picked = music_bank.picked[0]
        self.assertEqual((picked['kind'], picked['run_id']), ('long', run['id']))
        self.assertEqual(picked['plan']['music'][0]['chapters'][0], 1)  # The chapter moods, as cues.
        music = run['shorts'][0]['music']
        self.assertEqual(music['source'], 'bank')
        self.assertEqual(music['beds'][:3], ['a-mix.wav'] * 3)
        self.assertNotEqual(music['beds'][3], 'a-mix.wav')  # A chapter the bank left gets a made bed.
        self.assertEqual(music_bank.committed, [(run['id'], run['shorts'][0]['title'])])
        self.assertIn('Night Shore', run['shorts'][0]['seo']['description'])
        self.assertIn('bank: 1 cue from the bank', run['notes'])

    def test_a_failed_run_gives_the_banks_music_back(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        music_bank = FakeMusicBank(folder)
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, music_bank=music_bank, mix=None)  # The fake mix breaks: the run fails.
        self.assertEqual(made['run']['status'], 'error')
        self.assertEqual(music_bank.committed, [])
        self.assertEqual(music_bank.released, [made['run']['id']])

    def test_a_broken_bank_falls_back_to_the_made_beds(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, music_bank=FakeMusicBank(folder, fail=True))
        self.assertEqual(made['run']['status'], 'ready')
        self.assertEqual(made['run']['shorts'][0]['music']['source'], 'synth')

    def test_a_short_gets_a_bank_bed_or_else_the_pack_bed_for_its_mood(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        music_bank = FakeMusicBank(folder)
        service = AutopilotService(folder / 'runs', engine_factory=lambda: None, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, music_bank=music_bank)
        self.addCleanup(service.close)
        short = {'index': 2, 'mood': 'calm', 'title': 'A short'}
        self.assertEqual(service._short_music({'id': 'run1'}, short, {'music': {}}), folder / 'short.wav')
        self.assertEqual(music_bank.picked[0]['run_id'], 'run1-2')
        self.assertEqual(short['music_source'], 'bank')
        service._bank_music({'id': 'run1'}, short, True)
        self.assertEqual(music_bank.committed, [('run1-2', 'A short')])
        service._bank_music({'id': 'run1'}, short, False)
        self.assertEqual(music_bank.released, ['run1-2'])
        plain = AutopilotService(folder / 'plain', engine_factory=lambda: None, youtube_factory=lambda: None,
                                 pexels_factory=lambda: None)
        self.addCleanup(plain.close)
        beds = {'chill': folder / 'chill.wav', 'dramatic': folder / 'dramatic.wav'}
        self.assertEqual(plain._short_music({'id': 'r'}, {'index': 1, 'mood': 'dramatic', 'title': 't'}, {'music': beds}),
                         folder / 'dramatic.wav')
        self.assertIsNotNone(plain._short_music({'id': 'r'}, {'index': 1, 'mood': 'nope', 'title': 't'},
                                                {'music': beds}))

    def test_an_explainer_gets_its_family_music_effects_in_pauses_and_wow_dips(self):
        engine = RecordingEngine([explainer_fixtures.plan_item()], explainer_chapter)
        bank = FakeBank([{'id': 'credit', 'topic': 'What a credit score really measures', 'angle': 'Five things',
                          'format': 'how_it_works', 'pillar': 'credit'}])
        fitted = Recorder(autopilot.fit_to_pauses)
        with patch.object(autopilot, 'fit_to_pauses', fitted):
            made = run_long(engine, bank, 'personal finance')
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(run['shorts'][0]['music']['family'], 'finance_tech')
        self.assertEqual(made['record']['sound_design_fear'].calls, [])
        self.assertEqual(len(fitted.calls), 1)  # Every effect is moved into a pause between sentences.
        self.assertEqual(made['record']['assemble'].calls[0][1]['genre'], 'explainer')


# ----- chill beats ---------------------------------------------------------------------------------------------------

BEATS = [{'n': 1, 'kind': 'chill', 'family': 'object', 'device': 'D1', 'strongest': True, 'chapter': 3,
          'payoff_line': BODY_LINES[1][1], 'fact': 'A chair lay on its side.'}]


class ChillTests(unittest.TestCase):
    def test_a_payoff_line_is_followed_by_silence_in_fear_only(self):
        chapter = {'segments': [{'lines': ['One.', 'Two.'], 'beat': 'tension', 'chill': 1},
                                {'lines': ['Three.'], 'beat': 'calm', 'chill': 2},
                                {'lines': ['Four.'], 'beat': 'calm'}]}
        beats = [{'n': 1, 'strongest': True}, {'n': 2}]
        _, pauses, _ = AutopilotService._chapter_lines(chapter, 'fear', False, beats)
        self.assertEqual(pauses[1], 2.0)  # The strongest beat.
        self.assertEqual(pauses[2], 1.5)
        _, plain, _ = AutopilotService._chapter_lines(chapter, 'explainer', False, beats)
        self.assertNotIn(2.0, plain)
        self.assertNotIn(1.5, plain)

    def test_a_chill_beat_holds_its_picture_dips_the_music_and_is_reported(self):
        def chill(segments, narration, owners, offset, beats):
            if not any(BODY_LINES[1][1] in ' '.join(segment.get('lines') or []) for segment in segments):
                return []
            return [{'n': 1, 'P': round(offset + 1.0, 3), 'strongest': True, 'device': 'D1', 'family': 'object',
                     'chapter': 3}]
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, plan_extra={'chill_beats': BEATS}, chill=chill)
        run = made['run']
        self.assertEqual(run['status'], 'ready', run.get('error'))
        holds = [call[1]['holds_at'] for call in made['record']['fear_scenes'].calls]
        self.assertEqual(sum(bool(windows) for windows in holds), 1)  # Only chapter 3 holds a picture.
        design = made['record']['sound_design_fear'].calls[0][1]
        self.assertEqual(len(design['beats']), 1)
        dips = made['record']['music_score'].calls[0][1]['dips']
        self.assertTrue(dips)  # The same music dips under the payoff: never silence.
        beat = run['shorts'][0]['chill_beats'][0]
        self.assertEqual(beat['n'], 1)
        self.assertIn('at', beat)
        self.assertIn('clock', beat)
        self.assertTrue(made['record']['phone'].calls)  # The dips and builds are checked through a phone speaker.


# ----- fear media ----------------------------------------------------------------------------------------------------

class FearMediaTests(unittest.TestCase):
    def test_footage_is_searched_in_the_fear_genre_and_the_edit_uses_fear_scenes(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank)
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        fetches = made['record']['fetch'].calls
        self.assertEqual(len(fetches), 7)
        self.assertTrue(all(options['genre'] == 'fear' for _, options in fetches))
        self.assertEqual(len(made['record']['fear_scenes'].calls), 7)
        reveals = made['record']['sound_design_fear'].calls[0][0][2]
        self.assertEqual(len(reveals), 7)  # The opening's turn, then one reveal in each body chapter.
        self.assertTrue(made['record']['sound_design_fear'].calls[0][1]['opening'])  # Only a dip on the opening's.
        self.assertTrue(all(start < end for start, end in reveals))

    def test_an_explainer_keeps_its_own_footage_and_edit(self):
        engine = RecordingEngine([explainer_fixtures.plan_item()], explainer_chapter)
        bank = FakeBank([{'id': 'credit', 'topic': 'What a credit score really measures', 'angle': 'Five things',
                          'format': 'how_it_works', 'pillar': 'credit'}])
        made = run_long(engine, bank, 'personal finance')
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertTrue(all('genre' not in options or options['genre'] == 'explainer'
                            for _, options in made['record']['fetch'].calls))
        self.assertEqual(made['record']['fear_scenes'].calls, [])

    def test_fear_pictures_get_the_fear_look_era_region_and_the_safety_rewrite(self):
        painted = Recorder(answer=lambda painter, prompts, **options: [])
        safe = Recorder(answer=lambda text, script, era, region: (f'SAFE {text}', []))
        chapter = {'segments': [{'lines': ['The keeper climbed the steps.', 'The door was open.'],
                                 'pictures': ['stone steps at night', 'an open door']}]}
        plan = {'genre': 'fear', 'era': '1900s', 'region': 'Outer Hebrides'}
        with patch.object(autopilot.imagegen, 'paint_sentences', painted), \
                patch.object(autopilot.fearcheck, 'scene_safe', safe), \
                patch.object(autopilot.imagegen, 'sentence_note', return_value='1 picture repainted'):
            files = AutopilotService._paint_chapter(object(), chapter, Path('.'), 2, plan=plan, matcher='matcher')
        (painter, prompts), options = painted.calls[0]
        self.assertEqual(prompts, ['SAFE stone steps at night', 'SAFE an open door'])
        self.assertEqual((options['genre'], options['era'], options['region']), ('fear', '1900s', 'Outer Hebrides'))
        self.assertEqual(options['style'], autopilot.FEAR_PICTURE_STYLE)
        self.assertEqual(options['matcher'], 'matcher')
        self.assertEqual(options['seeds'], [2000, 2001])
        self.assertEqual(safe.calls[0][0][2:], ('1900s', 'Outer Hebrides'))
        self.assertEqual(files.note, '1 picture repainted')

    def test_explainer_pictures_keep_their_style_and_skip_the_fear_rewrite(self):
        painted = Recorder(answer=lambda painter, prompts, **options: [])
        chapter = {'segments': [{'lines': ['Money grows.'], 'pictures': ['a jar of coins']}]}
        with patch.object(autopilot.imagegen, 'paint_sentences', painted), \
                patch.object(autopilot.fearcheck, 'scene_safe', side_effect=AssertionError('not for explainers')):
            AutopilotService._paint_chapter(object(), chapter, Path('.'), 1, plan={'title': 'Money'})
        (_, prompts), options = painted.calls[0]
        self.assertEqual(prompts, ['a jar of coins'])
        self.assertEqual(options['style'], autopilot.PICTURE_STYLE)
        self.assertEqual((options['genre'], options['era'], options['region']), ('explainer', '', ''))


# ----- the mix report ------------------------------------------------------------------------------------------------

class MixReportTests(unittest.TestCase):
    def test_the_mix_is_reported_on_the_video(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank)
        mix = made['run']['shorts'][0]['mix']
        self.assertEqual((mix['lufs'], mix['true_peak'], mix['ok']), (-14.1, -1.4, True))
        self.assertEqual(mix['phone'], [{'start': 1.0, 'end': 2.0, 'ok': True}])
        self.assertFalse(any('sound mix measured' in note for note in made['run']['notes']))

    def test_a_mix_off_target_is_a_note(self):
        engine, bank = fear_engine(), FakeBank([FEAR_IDEA])
        made = run_long(engine, bank, mix={**GOOD_MIX, 'lufs': -16.2, 'true_peak': -0.4, 'ok': False})
        self.assertEqual(made['run']['status'], 'ready')
        self.assertIn(autopilot.MIX_NOTE.format(lufs=-16.2, peak=-0.4), made['run']['notes'])


# ----- the page ------------------------------------------------------------------------------------------------------

class PageTests(unittest.TestCase):
    def test_the_page_shows_the_cost_by_step_and_the_judges_flags(self):
        page = (Path(__file__).resolve().parents[1] / 'static' / 'index.html').read_text(encoding='utf-8')
        for text in ('function runFlags(run)', 'function showCosts(box, ai)', 'Claude cost by step', 'ai.by_step',
                     'Below bar:', 'judge.judge_substituted', 'run.topic_switched', 'run.hard_cap',
                     'showCosts(entry.costs, run.ai)'):
            self.assertIn(text, page)
        self.assertNotIn('innerHTML', page[page.index('function runFlags'):page.index('async function updateRun')])


if __name__ == '__main__':
    unittest.main()
