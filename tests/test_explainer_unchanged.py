"""Explainer videos stay exactly as they are while the fear genre pack is built (PLAN.md 1.3).

tests/fixtures/explainer_snapshot.json was rendered from the code as it was before any fear work, with the fixed
inputs below: every prompt Claude is sent for an explainer (plan, chapters, pictures, shorts, ideas, the clip
director), the schemas, the cleaned answers, the free checks of the opening, the post kit, the thumbnail checks,
the sound design, the edit's FFmpeg filters, the picture look, the music beds and the host's clip schedule.
This test renders them again and asks for the same bytes.

Fear work adds its own tables beside the explainer ones, so it never changes anything here. A module constant
that is a dict may gain new keys (a fear mood, a fear effect); every key it had keeps its value. A plan or a
run may gain genre='explainer' and nothing else. A few names are left out on purpose: see LEFT_OUT.

When an explainer change is really wanted, the lead renders the snapshot again, on purpose:
    .venv/Scripts/python.exe tests/test_explainer_unchanged.py --write
"""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import difflib
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audio_mix  # noqa: E402
import autopilot  # noqa: E402
import director  # noqa: E402
import footage  # noqa: E402
import imagegen  # noqa: E402
from local_runtime import executable  # noqa: E402
import longedit  # noqa: E402
import longform  # noqa: E402
import presenter  # noqa: E402
import scriptwriter  # noqa: E402
import shortmaker  # noqa: E402
import sounds  # noqa: E402
import thumbs  # noqa: E402
import topicbank  # noqa: E402

SNAPSHOT = HERE / 'fixtures' / 'explainer_snapshot.json'
TODAY = datetime(2026, 12, 20, 9, 30, tzinfo=timezone.utc)
NICHE = 'personal finance'
MODULES = {'longform': longform, 'scriptwriter': scriptwriter, 'topicbank': topicbank, 'thumbs': thumbs,
           'sounds': sounds, 'longedit': longedit, 'audio_mix': audio_mix, 'director': director,
           'imagegen': imagegen, 'footage': footage, 'presenter': presenter, 'shortmaker': shortmaker}
# autopilot's own constants that shape an explainer video (the rest of the file is threading and storage).
AUTOPILOT_NAMES = ('PICTURE_STYLE', 'PRESENTER_VOICE', 'QUICK_HOOK', 'OPENING_HIT', 'TURN_HIT', 'LOOKS', 'KINDS',
                   'MAX_SHORTS', 'STEPS', 'THUMB_SECONDS', 'THUMB_NOTE', 'NO_THUMB_NOTE', 'FILE_NAME')
# Names the plan itself changes for every niche, so they cannot be locked. What Claude is sent for an
# explainer (the schemas and prompts) is still locked below.
LEFT_OUT = {
    'longform.FORMATS': 'PLAN 8.1: becomes the union of explainer and fear formats (the explainer schema stays)',
    'topicbank.FORMATS': 'PLAN 8.1: becomes the union of explainer and fear formats (the explainer schema stays)',
    'topicbank.USER_AGENT': 'PLAN 8.2: Wikipedia etiquette for every niche (optional WIKI_CONTACT)',
    'topicbank.WIKI_GAP': 'PLAN 8.2: at least 6.5 s between Wikipedia calls without a contact',
    'topicbank.WIKI_BACKOFF': 'PLAN 8.2: obeys Retry-After',
}
# Tuples a stage may extend with fear entries at the end; the explainer entries keep their places.
GROWING = {'sounds.MOODS'}
CONSTANT = re.compile(r'[A-Z][A-Z0-9_]*')


# ----- turning values into plain JSON --------------------------------------------------------------------

def digest(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def plain(value):
    """value as JSON data that can be compared byte for byte (pictures and sounds as checksums)."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, re.Pattern):
        return {'regex': value.pattern, 'flags': int(value.flags)}
    if isinstance(value, Path):
        path = value if not value.is_absolute() else value.resolve()
        try:
            return 'ROOT/' + path.relative_to(ROOT).as_posix()
        except ValueError:
            return path.as_posix()
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {'array': digest(array.tobytes()), 'shape': list(array.shape), 'dtype': str(array.dtype)}
    if isinstance(value, Image.Image):
        return {'image': digest(value.tobytes()), 'size': list(value.size), 'mode': value.mode}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if callable(value):
        return '<callable>'
    raise TypeError(f'cannot snapshot {type(value).__name__}')


def constants(module, names=None) -> dict:
    """A module's constants (NAMES IN CAPITALS) that can be written as data."""
    found = {}
    for name in names or sorted(vars(module)):
        value = getattr(module, name)
        if not CONSTANT.fullmatch(name) or isinstance(value, (types.ModuleType, type)) or inspect.isroutine(value):
            continue
        if f'{module.__name__}.{name}' in LEFT_OUT:
            continue
        try:
            found[name] = plain(value)
        except TypeError:
            continue  # A lock, a logger or a model: not a setting.
    return found


def sound(audio: np.ndarray) -> str:
    """A sound as it is written to its WAV file (16-bit), so float noise in the last bit does not count."""
    return digest(np.round(np.clip(audio, -1.0, 1.0) * 32767).astype('<i2').tobytes())


def tool(command: list) -> list:
    """An FFmpeg command without this PC's install path."""
    ffmpeg = executable('ffmpeg')
    return ['ffmpeg' if part == ffmpeg else part for part in command]


# ----- fixed inputs --------------------------------------------------------------------------------------

HOOK = 'Your emergency fund is not shrinking because you spend too much.'
LOOPS = [{'question': 'Which account rule stops the leak for good?', 'opened_in': 1, 'paid_in': 5},
         {'question': 'How do you keep savings ahead of rising prices?', 'opened_in': 1, 'paid_in': 2},
         {'question': 'What do you do when the fund is empty?', 'opened_in': 4, 'paid_in': 6}]
MORE_IDEAS = [{'topic': topic, 'angle': angle, 'pillar': pillar, 'format': form, 'hook_promise': 'A promise',
               'payoff': 'A payoff', 'sensitive': True}
              for topic, angle, pillar, form in (
                  ('Index funds against picking stocks', 'Why most stock pickers lose', 'investing', 'x_vs_y'),
                  ('What a credit score really measures', 'The five things lenders look at', 'credit', 'how_it_works'),
                  ('How inflation shrinks a pension', 'Rising prices over thirty years', 'retirement', 'hidden_cost'),
                  ('The true cost of a car loan', 'Interest, fees and a longer term', 'debt', 'mistakes'),
                  ('Why renters insurance is cheap', 'What it covers and never does', 'insurance', 'vlog'),
                  ('How compound interest grows a deposit', 'Time beats the amount', 'saving', 'myth_vs_truth'))]
THUMB_IDEAS = [
    {'style': 'face', 'text': 'STOP THE LEAK', 'highlight': 'LEAK', 'chapter': 2, 'payoff': 'The one setting to change.',
     'scene': 'a worried woman looking at a bank statement at a kitchen table, side light'},
    {'style': 'number', 'text': '3% A YEAR', 'highlight': '3%', 'chapter': 3, 'payoff': 'What three percent removes.',
     'scene': 'a glass jar of coins on a dark table, dramatic side light, empty space on the left'},
    {'style': 'object', 'text': 'NO CARD', 'highlight': 'CARD', 'chapter': 5, 'payoff': 'Why a card-free account works.',
     'scene': 'a steel safe on a desk, hard light from the right, plain dark background'}]
OPENING = {'hook_options': [{'type': 'misconception', 'line': HOOK},
                            {'type': 'hidden_cost', 'line': 'A quiet monthly fee eats a slice of your emergency fund.'},
                            {'type': 'result_first', 'line': 'One small change made this emergency fund last three times longer.'}],
           'hook_type': 'misconception', 'hook_line': HOOK,
           'stakes': 'Every month it leaks, you are one repair bill away from debt.',
           'objection': 'I already budget carefully, but a budget does not stop this leak.',
           'roadmap_line': 'By the end you will know the one account rule that stops the leak for good.',
           'first_payoff': 'Keep the fund in a separate account that has no card.',
           'second_hook': 'But money that sits still loses value to rising prices.',
           'rehook': 'At three percent a year, prices double in about twenty-four years.'}


def plan_item(chapters: int = 7, **overrides) -> dict:
    """A plan as Claude returns it for a 10-minute explainer."""
    item = {'topic': 'Emergency funds', 'why_now': 'People plan savings in December.', 'keyword': 'emergency fund',
            'title': 'Why your emergency fund keeps disappearing', 'thumbnail_text': 'Stop the leak',
            'promise': 'You will know how to build a fund that lasts.',
            'description': 'Your emergency fund could last longer.\nWhere do you keep yours?',
            'hashtags': ['#money', 'finance', '#Shorts', 'savings'],
            'tags': ['emergency fund', 'savings', 'budgeting', 'high yield savings', 'rainy day fund'],
            'pinned_comment': 'Where do you keep yours?', 'mood': 'chill', 'disclaimer': 'Not financial advice.',
            'predicted': 7,
            'chapters': [{'title': 'Intro' if n == 0 else f'Chapter idea {n}', 'summary': 'What it covers.',
                          'beats': ['one point', 'another point']} for n in range(chapters)],
            'opening': OPENING, 'open_loops': [dict(loop) for loop in LOOPS], 'best_chapter': 5,
            'thumbnail_ideas': THUMB_IDEAS, 'more_ideas': MORE_IDEAS}
    item.update(overrides)
    return item


OPENING_SAYS = [
    f'{HOOK} It leaks through one account setting that almost nobody ever checks.',
    'That leak costs you real money every single month, and it grows quietly. Careful budgeting feels like '
    'protection, but a budget never touches this. One simple account rule stops it for good, and few banks mention it.',
    'Here is the fix you can use today. Move the fund into a separate savings account with no card attached. '
    'When the money takes a full day to reach you, small impulse spending simply stops. '
    'A bank transfer takes one working day, and that pause is the whole trick. It costs nothing and takes ten minutes. '
    'Most people never notice the difference in a normal week.',
    'But that fix creates a new problem. Money that sits still loses value to rising prices every year. '
    'Ten years at three percent removes about a quarter of what cash can buy. '
    'Would you notice if a tenth of your savings quietly vanished?',
    'The answer is a rule about where savings sit, and almost no bank explains it. '
    'At three percent a year, prices double in about twenty-four years. '
    'So we need to see how fast rising prices really eat your cash.']
BAD_OPENINGS = {
    'welcome': ['Welcome back to the channel, friends. ' + OPENING_SAYS[0]] + OPENING_SAYS[1:],
    'subscribe': OPENING_SAYS[:2] + [OPENING_SAYS[2] + ' Subscribe so you never miss a tip.'] + OPENING_SAYS[3:],
    'stall': OPENING_SAYS[:4] + ['Stay with me, because coming up is the rule. ' + OPENING_SAYS[4]],
    'history': [OPENING_SAYS[0], 'The history of banking dates back thousands of years. ' + OPENING_SAYS[1]]
               + OPENING_SAYS[2:],
    'short': OPENING_SAYS[:3],
}
OPEN_WORDS = 220
SAY = 'Saving a little every week builds a calm habit that lasts.'


def chapter_item(segments: int = 3, pictures: bool = False) -> dict:
    rows = [{'say': f'{SAY} A transfer each payday keeps the fund growing. Three percent interest adds up.',
             'visual': 'piggy bank!', 'shots': ['office desk typing!', 'coins jar table', 5, 'a b'],
             'visual_alt': 'coins jar table', 'headline': 'Pay yourself first', 'bullets': ['Automate it', 'Start small']}
            for _ in range(segments)]
    if pictures:
        for row in rows:
            row['pictures'] = ['a man dropping coins into a glass jar on a kitchen table at dawn'] * 3
    return {'segments': rows, 'check_facts': ['High-yield accounts pay more than regular ones.']}


def opening_item(says=None, pictures: bool = False) -> dict:
    rows = [{'say': say, 'visual': 'piggy bank', 'shots': ['bank card wallet'], 'visual_alt': 'coins jar table',
             'headline': 'Stop the leak', 'bullets': []} for say in says or OPENING_SAYS]
    if pictures:
        for row in rows:
            row['pictures'] = ['a tired man reading a bank letter at a kitchen table, morning light'] * 4
    return {'segments': rows, 'check_facts': ['A bank transfer takes one working day.']}


class Recorder:
    """A Claude engine that hands out answers in order and records every request."""
    name = 'claude'

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask_json(self, system, prompt, schema, **options):
        self.asked.append({'system': system, 'prompt': prompt, 'schema': schema, 'options': options})
        return self.answers[min(len(self.asked), len(self.answers)) - 1]


def explainer(value):
    """A plan or run as an explainer reads it: genre='explainer' (added by the genre switch) is not a change."""
    if isinstance(value, dict):
        return {key: explainer(item) for key, item in value.items()
                if not (key == 'genre' and item == 'explainer')}
    if isinstance(value, list):
        return [explainer(item) for item in value]
    return value


# ----- the renders ---------------------------------------------------------------------------------------

def render_longform() -> dict:
    out = {'constants': constants(longform)}
    out['schemas'] = {'PLAN_SCHEMA': plain(longform.PLAN_SCHEMA), 'CHAPTER_SCHEMA': plain(longform.CHAPTER_SCHEMA),
                      'PICTURE_SCHEMA': plain(longform.PICTURE_SCHEMA)}
    out['texts'] = {'PLAN_SYSTEM': longform.PLAN_SYSTEM, 'CHAPTER_SYSTEM': longform.CHAPTER_SYSTEM,
                    'PICTURE_RULES': longform.PICTURE_RULES}
    out['helpers'] = {
        'words_per_minute': [longform.words_per_minute(look) for look in ('footage', 'presenter', None)],
        'chapter_words': {f'{minutes}-{wpm}': longform.chapter_words(minutes, longform.BODY_CHAPTERS[minutes] + 2, wpm=wpm)
                          for minutes in longform.MINUTES for wpm in (155, 180)},
        'beat_seconds': longform.beat_seconds(), 'beat_words_297': longform.beat_words(297),
        'beat_words_345': longform.beat_words(345), 'beat_clocks': longform.beat_clocks(),
        'hook_stats_line': longform.hook_stats_line({'misconception': {'n': 4, 'intro': 71.5},
                                                     'story_moment': {'n': 3, 'intro': 64}, 'contrast': {'n': 1, 'intro': 90}}),
    }
    hot = [{'title': 'I saved $10,000 in a year', 'channel': 'Money Mike', 'views_per_day': 52000, 'age_days': 3},
           {'title': 'Stop doing this with your savings', 'channel': 'Coach Ann', 'views_per_day': 31000, 'age_days': 5}]
    idea = {'topic': 'Why emergency funds disappear', 'angle': 'The leak nobody checks', 'format': 'hidden_cost',
            'hook_promise': 'One setting drains your fund', 'payoff': 'The rule that stops it'}
    made = [{'topic': 'Budget apps', 'title': 'Do budget apps save money?'}, 'Credit cards | The 0% trap']
    stats = {'misconception': {'n': 5, 'intro': 70}, 'hidden_cost': {'n': 3, 'intro': 66}}
    out['plan_prompts'] = {
        'plain_155': longform.plan_prompt(NICHE, 10, [], TODAY, wpm=155),
        'plain_180': longform.plan_prompt(NICHE, 10, [], TODAY),
        'hot_15': longform.plan_prompt(NICHE, 15, hot, TODAY, made=made, hook_stats=stats),
        'idea_20': longform.plan_prompt(NICHE, 20, [], TODAY, idea=idea, made=made, wpm=155),
        'idea_hot': longform.plan_prompt(NICHE, 10, hot, TODAY, idea=idea, wpm=155),
    }
    # The plan request with one retry: the first answer has no title.
    engine = Recorder(plan_item(title=''), plan_item())
    plan = longform.write_plan(engine, NICHE, 10, [], now=TODAY, wpm=155)
    out['write_plan'] = {'asked': plain(engine.asked), 'plan': plain(plan)}
    engine = Recorder(plan_item(9))
    longform.write_plan(engine, NICHE, 15, hot, now=TODAY, idea=idea, made=made, hook_stats=stats)
    out['write_plan_full'] = {'asked': plain(engine.asked)}
    words = longform.chapter_words(10, len(plan['chapters']), wpm=155)
    out['chapter_prompts'] = {str(index): longform.chapter_prompt(plan, index, words[index], 155)
                              for index in range(len(plan['chapters']))}
    out['opening_role'] = longform.opening_role(plan, words[0])
    out['duty_lines'] = {str(number): longform.duty_lines(plan, number) for number in range(1, len(plan['chapters']) + 1)}
    # Chapter 1 in the presenter look, checked: a greeting first, then the good opening. The fixture opening is
    # 207 words, so it is asked for at a length it meets: then each check shows its own problem.
    engine = Recorder(opening_item(BAD_OPENINGS['welcome'], pictures=True), opening_item(pictures=True))
    first = longform.write_chapter(engine, plan, 0, OPEN_WORDS, NICHE, True, wpm=155, check=longform.opening_problems)
    out['write_chapter_opening'] = {'asked': plain(engine.asked), 'chapter': plain(first)}
    written = [first]
    for index in range(1, len(plan['chapters'])):
        engine = Recorder(chapter_item(2 if index == len(plan['chapters']) - 1 else 3))
        written.append(longform.write_chapter(engine, plan, index, words[index], NICHE, False, wpm=155))
        if index in (1, 3, len(plan['chapters']) - 1):
            out[f'write_chapter_{index}'] = {'asked': plain(engine.asked), 'chapter': plain(written[-1])}
    engine = Recorder(chapter_item(3, pictures=True))
    longform.write_chapter(engine, plan, 2, words[2], NICHE, True, wpm=155)
    out['write_chapter_pictures'] = {'asked': plain(engine.asked)}
    checks = {}
    for name, says in {'good': OPENING_SAYS, **BAD_OPENINGS}.items():
        chapter = {'title': 'Opening', **longform.clean_chapter(opening_item(says), OPEN_WORDS, NICHE, low=0.3, high=3.0)}
        hard, soft = longform.opening_problems(chapter, plan, OPEN_WORDS)
        checks[name] = {'hard': hard, 'soft': soft, 'passes': longform.opening_passes(hard, soft),
                        'notes': longform.opening_notes(hard, soft), 'turn': longform.turn_segment(chapter)}
    out['opening_problems'] = checks
    lines = [{'start': 0.0, 'end': 4.2}, {'start': 4.5, 'end': 9.0}, {'start': 9.4, 'end': 20.0}, {'start': 20.5, 'end': 31.0},
             {'start': 31.4, 'end': 50.0}, {'start': 50.5, 'end': 70.0}, {'start': 70.4, 'end': 88.0}, {'start': 88.5, 'end': 112.0}]
    out['opening_timing'] = {'planned': longform.opening_timing(lines, [0, 0, 1, 1, 2, 3, 4, 4]),
                             'late': longform.opening_timing([(0, 9.5), (10, 45), (46, 80), (81, 100), (101, 150)],
                                                             [0, 1, 2, 3, 4], turn=3)}
    starts = [0.0, 118.0, 196.5, 280.25, 362.0, 451.75, 560.0]
    notes, rows = longform.promise_notes(plan, written, starts)
    out['promises'] = {'notes': notes, 'rows': rows, 'text': longform.promise_text(rows)}
    out['thumbs_ideas_for'] = plain(thumbs.ideas_for(plan, written, starts))
    out['title_subject'] = thumbs.title_subject(plan, written)
    return out, plan, written, starts


def render_scriptwriter() -> dict:
    hot = [{'title': 'Three money rules', 'channel': 'Coach Ann', 'views_per_day': 9000, 'age_days': 2}]
    made = ['Budget apps | Do budget apps save money?', 'Credit cards | The 0% trap']
    short = {'topic': 'The 50/30/20 rule', 'why_now': 'Budgets reset in January.', 'keyword': 'budget rule',
             'title': 'The budget rule that actually works', 'hook_text': 'Your budget is backwards',
             'lines': [{'say': f'Line number {n} explains one simple money habit clearly.', 'visual': 'hands counting cash!'}
                       for n in range(8)],
             'description': 'A simple budget rule.\nWhich rule do you use?', 'hashtags': ['money', '#Shorts', 'budget'],
             'tags': ['budget rule', 'budgeting', 'saving money'], 'pinned_comment': 'Which rule do you use?',
             'mood': 'upbeat', 'check_facts': ['The rule splits income 50/30/20.'], 'disclaimer': 'Not financial advice.',
             'predicted': 6}
    engine = Recorder({'shorts': [short, short | {'title': 'Second budget rule that works'}]})
    shorts = scriptwriter.write_shorts(engine, NICHE, 2, hot, now=TODAY, made=made)
    return {'constants': constants(scriptwriter),
            'prompts': {'plain': scriptwriter.build_prompt(NICHE, 3, [], 40, TODAY),
                        'hot_made': scriptwriter.build_prompt(NICHE, 2, hot, 45, TODAY, made)},
            'write_shorts': {'asked': plain(engine.asked), 'shorts': plain(shorts)},
            'clean_short_mysterious': plain(scriptwriter.clean_short(short | {'mood': 'mysterious'}, NICHE))}


class Ids:
    def __init__(self):
        self.count = 0

    def __call__(self):
        self.count += 1
        return types.SimpleNamespace(hex=f'{self.count:032x}')


def render_topicbank() -> dict:
    answer = {'pillars': ['saving', 'debt', 'investing', 'credit'], 'ideas': [
        {'topic': 'Why your savings account loses money', 'angle': 'Inflation against interest', 'pillar': 'saving',
         'format': 'hidden_cost', 'lane': 'core', 'timing': 'evergreen', 'month': 0, 'hook_promise': 'Show the yearly loss',
         'payoff': 'Where to keep cash', 'evidence': ['Q1'], 'wikipedia': 'Inflation', 'fit': 8, 'hookability': 8,
         'demand_guess': 7, 'sensitive': True},
        {'topic': 'The snowball method against the avalanche', 'angle': 'Which pays debt faster', 'pillar': 'debt',
         'format': 'x_vs_y', 'lane': 'core', 'timing': 'seasonal', 'month': 0, 'hook_promise': 'Two people, same debt',
         'payoff': 'The faster plan', 'evidence': ['Q2'], 'wikipedia': 'Debt snowball method', 'fit': 7,
         'hookability': 7, 'demand_guess': 6, 'sensitive': True},
        {'topic': 'What a credit score ignores', 'angle': 'Income is not in it', 'pillar': 'credit',
         'format': 'myth_vs_truth', 'lane': 'experiment', 'timing': 'timely', 'month': 1, 'hook_promise': 'A rich person with bad credit',
         'payoff': 'The five factors', 'evidence': [], 'wikipedia': '', 'fit': 6, 'hookability': 6, 'demand_guess': 5,
         'sensitive': False},
        {'topic': 'A weak idea', 'format': 'vlog', 'hookability': 2},
    ]}
    questions = {'items': [{'title': 'Is it worth keeping cash in savings?', 'view_count': 120000},
                           {'title': 'Snowball or avalanche &amp; why?', 'view_count': 45000}]}

    def fetch(url, headers):
        if 'stackexchange' in url:
            return 200, json.dumps(questions).encode()
        if 'pageviews' in url and 'Inflation' in url:
            return 200, json.dumps({'items': [{'timestamp': f'2026{month:02d}0100', 'views': 30000 + month * 10}
                                              for month in range(1, 13)]}).encode()
        if 'pageviews' in url:
            return 200, json.dumps({'items': [{'timestamp': f'2026{month:02d}0100', 'views': 900 if month != 1 else 5000}
                                              for month in range(1, 13)]}).encode()
        return 404, b''

    engine = Recorder(answer)
    with tempfile.TemporaryDirectory() as folder, patch.object(topicbank, 'uuid4', Ids()):
        bank = topicbank.TopicBank(Path(folder) / 'topics', clock=lambda: TODAY, sleep=lambda seconds: None)
        result = bank.refresh(NICHE, engine, youtube=None, fetch=fetch)
        saved = json.loads(bank.path(NICHE).read_text(encoding='utf-8'))
        added = bank.add(NICHE, MORE_IDEAS, source='plan')
        payload = bank.payload(NICHE)
    return {'constants': constants(topicbank),
            'texts': {'TOPIC_SYSTEM': topicbank.TOPIC_SYSTEM, 'TOPIC_TASK': topicbank.TOPIC_TASK},
            'schemas': {'IDEA_SCHEMA': plain(topicbank.IDEA_SCHEMA), 'TOPIC_SCHEMA': plain(topicbank.TOPIC_SCHEMA)},
            'topic_prompt': topicbank.topic_prompt(NICHE, TODAY, [{'title': 'Saving money fast', 'age_days': 40}],
                                                   [{'title': 'How to save?'}], ['Budget apps | Do budget apps save money?']),
            'refresh': {'asked': plain(engine.asked), 'result': plain(result), 'file': plain(saved),
                        'added': plain(added), 'payload': plain(payload)},
            'site_for': [topicbank.site_for(name) for name in (NICHE, 'fitness at home', 'ocean mysteries')]}


def plate(seed: int, shade: int = 115, size: tuple = thumbs.SIZE) -> Image.Image:
    """A made-up photograph: soft colour everywhere and one crisp thing on the right."""
    import cv2
    rng = np.random.default_rng(seed)
    width, height = size
    pixels = cv2.resize(rng.integers(shade - 45, shade + 45, (9, 16, 3)).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
    thing = cv2.resize(rng.integers(20, 235, (12, 12, 3)).astype(np.uint8), (round(0.26 * width), round(0.5 * height)),
                       interpolation=cv2.INTER_NEAREST)
    left, top = round(0.62 * width), round(0.22 * height)
    pixels[top:top + thing.shape[0], left:left + thing.shape[1]] = thing
    return Image.fromarray(pixels)


def render_thumbs() -> dict:
    out = {'constants': constants(thumbs)}
    flats = {name: Image.new('RGB', (320, 180), colour) for name, colour in
             (('red', (240, 42, 58)), ('yellow', (250, 200, 30)), ('orange', (240, 140, 20)), ('blue', (20, 60, 200)),
              ('grey', (90, 90, 90)), ('black', (8, 8, 8)))}
    out['accent_for'] = {name: list(thumbs.accent_for(picture)) for name, picture in flats.items()}
    out['lift_curve'] = {str(gain): thumbs.lift_curve(gain) for gain in (1.0, 1.6, 2.6)}
    out['grade'] = {name: plain(thumbs.grade(picture)) for name, picture in
                    (('bright', plate(1)), ('dark', plate(2, shade=50)), ('flat', Image.new('RGB', (640, 360), (40, 40, 40))))}
    out['gradient_source'] = {mood: plain(thumbs.gradient_source(mood).image) for mood in ('chill', 'mysterious', None)}
    out['scene_thing'] = [thumbs.scene_thing(scene) for scene in
                          ('A black bicorne military hat resting on a dark wooden table, dramatic side light',
                           'a tall stack of gold coins on a desk', 'dramatic light, dark background')]
    out['repaint_prompt'] = thumbs.repaint_prompt('a steel safe on a desk, hard light', 'Napoleon')
    made = {}
    with patch.object(thumbs, 'YUNET', Path('no-such-folder') / 'missing.file'):
        cases = (('picture', thumbs.Source(plate(1), 'frame'), {'style': 'face', 'text': 'STOP PAYING THIS', 'highlight': 'STOP'}),
                 ('card', thumbs.Source(plate(3), 'frame'), {'style': 'number', 'text': '$4,400 IN INTEREST', 'highlight': '$4,400'}),
                 ('frame-zoom', thumbs.Source(plate(4, shade=60), 'frame'), {'style': 'object', 'text': 'NO CARD', 'highlight': 'CARD'}),
                 ('picture-dark', thumbs.Source(plate(5, shade=30), 'frame'), {'style': 'object', 'text': 'THE LEAK', 'highlight': 'LEAK'}),
                 ('picture-gradient', thumbs.gradient_source('inspiring'), {'style': 'face', 'text': 'STOP PAYING THIS', 'highlight': 'STOP'}))
        for name, source, idea in cases:
            layout = name.split('-')[0] if name.startswith('picture') else name
            idea = {**idea, 'chapter': 1, 'payoff': 'What the video shows.', 'scene': 'a steel safe on a desk'}
            composite = thumbs.compose(source, idea, layout)
            checks = thumbs.check(composite)
            settled = thumbs.settle(source, idea, layout)
            made[name] = {'image': plain(composite.image), 'checks': plain(checks), 'text_box': plain(composite.text_box),
                          'settled': plain(settled.checks), 'settled_image': plain(settled.image)}
        cands = [thumbs.settle(source, {**idea, 'chapter': 1, 'payoff': '', 'scene': ''},
                               name.split('-')[0] if name.startswith('picture') else name) for name, source, idea in cases]
        thumbs.score(cands)
        made['scores'] = [round(c.score, 6) for c in cands]
        made['pick'] = [cands.index(c) for c in thumbs.pick(cands)]
    out['compose'] = made
    return out


def render_sounds() -> dict:
    return {'constants': constants(sounds),
            'beds': {mood: sound(sounds.music(mood)) for mood in ('upbeat', 'chill', 'dramatic', 'inspiring', 'mysterious')},
            'effects': {name: sound(make()) for name, make in sounds.EFFECTS.items()
                        if name in ('whoosh_1', 'whoosh_2', 'pop_1', 'ding_1', 'impact_1', 'riser_1')}}


EFFECTS = {category: [Path(f'fx/{category}_{n}.wav') for n in (1, 2)] for category in ('whoosh', 'riser', 'impact', 'pop', 'ding')}


def narration(sentences: list[str], gap: float = 0.4) -> dict:
    """A voiced chapter: its lines and words with times."""
    lines, words, at = [], [], 0.0
    for number, sentence in enumerate(sentences):
        start = at
        for word in sentence.split():
            words.append({'word': word, 'start': round(at, 3), 'end': round(at + 0.32, 3), 'line': number})
            at += 0.36
        lines.append({'text': sentence, 'start': round(start, 3), 'end': round(at, 3)})
        at += gap
    return {'lines': lines, 'words': words, 'duration': round(at, 3)}


def render_longedit(plan: dict, written: list[dict], starts: list[float]) -> dict:
    out = {'constants': constants(longedit)}
    out['sound_design'] = {
        'plain': plain(longedit.sound_design(starts, [118.0, 196.5, 280.25], [20.0, 60.5, 140.0, 141.0],
                                             [22.0, 25.5, 150.0], EFFECTS)),
        'accents': plain(longedit.sound_design(starts, [118.0, 196.5], [0.1, 61.0, 61.1, 90.0], [22.0],
                                               EFFECTS, accents=[(0.0, 0.2), (61.0, 0.24)])),
        'no_impact': plain(longedit.sound_design(starts, [118.0], [20.0], [22.0],
                                                 {key: value for key, value in EFFECTS.items() if key != 'impact'})),
    }
    sentences = [line for segment in written[1]['segments'] for line in segment['lines']]
    voiced = narration(sentences)
    owners = [number for number, segment in enumerate(written[1]['segments']) for _ in segment['lines']]
    timing = longedit.plan_chapter(voiced, owners, longedit.CARD_SECONDS)
    clip = {'id': 7, 'file': 'clips/7.mp4', 'duration': 12.0}
    other = {'id': 8, 'file': 'clips/8.mp4', 'duration': 5.0}
    pools = {0: [clip], 1: [], 2: [other, clip]}
    scenes = longedit.chapter_scenes(timing, pools)
    fast = longedit.chapter_scenes(timing, pools, shot_seconds=longform.OPENING_SHOT_SECONDS, longest=longform.OPENING_LONGEST)
    cues = longedit.subtitle_cues(voiced['words'], offset=longedit.CARD_SECONDS)
    out['timing'] = plain(timing)
    out['scenes'] = plain([{key: value for key, value in scene.items() if key != 'clip'} | {'clip': (scene['clip'] or {}).get('id')}
                           for scene in scenes])
    out['scenes_fast'] = plain([[scene['start'], scene['end'], (scene['clip'] or {}).get('id')] for scene in fast])
    out['cues'] = plain(cues)
    out['srt'] = longedit.srt(cues)
    out['overlay_times'] = plain(longedit.overlay_times(timing, written[1]['segments'], {0, 2}))
    out['ass'] = {'footage': longedit.chapter_ass(timing, written[1]['segments'], cues, number=2, total=7, title='Chapter idea 1',
                                                  footage={0, 2}, subtitles=True),
                  'studio': longedit.chapter_ass(timing, written[1]['segments'], cues, number=7, total=7,
                                                 title='A much longer chapter title here', footage=set(), subtitles=False,
                                                 studio=True)}
    out['scene_input'] = {kind: plain(longedit.scene_input(index, scene, 'chill'))
                          for index, (kind, scene) in enumerate((
                              ('gradient', {'duration': 3.0, 'clip': None, 'kind': 'gradient'}),
                              ('card_gradient', {'duration': 2.4, 'clip': None, 'kind': 'card'}),
                              ('card', {'duration': 2.4, 'clip': clip, 'kind': 'card'}),
                              ('shot', {'duration': 4.5, 'clip': clip, 'kind': 'shot', 'at': 2.7}),
                              ('short_clip', {'duration': 4.5, 'clip': other, 'kind': 'shot'})))}
    out['wide_gradient'] = [longedit.wide_gradient(index, mood, 3.0) for index, mood in enumerate(('chill', 'mysterious', 'nope'))]
    calls = []

    def encode(command, output, **options):
        calls.append({'command': tool(command), 'output': output,
                      **{key: value for key, value in options.items() if key != 'cwd'}})
        return {'encoder': options.get('encoder') or 'libx264'}

    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        stack.enter_context(patch.object(longedit, 'encode_video', encode))
        stack.enter_context(patch.object(longedit, 'probe', lambda path: {'format': {'duration': f'{timing["duration"]:.3f}'}}))
        stack.enter_context(patch.object(longedit, 'run', lambda command, **options: calls.append(
            {'command': tool(command), **{key: value for key, value in options.items() if key != 'cwd'}})))
        work = Path(folder)
        longedit.render_chapter(work=work, number=2, scenes=scenes, ass='ass', duration=timing['duration'], mood='chill')
        longedit.assemble(work=work, chapters=['chapter1.mp4', 'chapter2.mp4'], duration=600.0, narration='voice.wav',
                          gain_db=1.5, music=Path('music.wav'), effects=Path('effects.wav'))
        longedit.assemble(work=work, chapters=['chapter1.mp4'], duration=60.0, narration='voice.wav', gain_db=-2.0,
                          music=None, reencode=True)
    out['ffmpeg'] = plain(calls)
    return out


def render_audio_mix() -> dict:
    plan = {'music_file': 'C:/fixture/music/chill.wav',
            'events': [{'file': 'C:/fixture/sfx/whoosh_1.wav', 'time': 1.25, 'duration': 0.5},
                       {'file': 'C:/fixture/sfx/pop_1.wav', 'time': 3.0, 'status': 'skipped'},
                       {'file': 'C:/fixture/sfx/impact_1.wav', 'time': 7.5}]}
    return {'constants': constants(audio_mix),
            'mix': {level: plain(audio_mix.audio_mix(plan, 10.0, 'loudnorm=I=-14', level)) for level in audio_mix.SFX_GAIN},
            'no_music': plain(audio_mix.audio_mix({'events': []}, 5.0, 'volume=1', 'low'))}


class Library:
    """A stock library that answers every search with the same three clips."""
    scarce = False

    def __init__(self):
        self.searched = []

    def search(self, query):
        self.searched.append(query)
        return [{'id': f'{query}-{n}', 'about': f'{query} clip {n}', 'duration': 8 + n} for n in range(3)]

    def download(self, item):
        return Path('clips') / f'{item["id"]}.mp4'


def render_director() -> dict:
    segments = [{'lines': ['Money that sits still loses value.', 'Prices rise every year.'], 'visual': 'coins jar table',
                 'shots': ['shopping receipt', 'price tag store'], 'alternatives': ['wallet cash']},
                {'lines': ['A separate account stops impulse spending.'], 'visual': 'bank card wallet', 'shots': []}]
    candidates = [[{'id': 1, 'about': 'coins in a jar', 'duration': 9.6}, {'id': 2, 'about': 'receipt <b>close</b>', 'duration': 4}],
                  [{'id': 3, 'about': '', 'duration': 12}, {'id': 1, 'about': 'coins in a jar', 'duration': 9.6}]]
    engine = Recorder({'parts': [{'part': 1, 'clips': [1, 2]}, {'part': 2, 'clips': [3]}]})
    picks = director.choose(engine, 'Why your emergency fund keeps disappearing', 'Chapter idea 1', segments, candidates,
                            [2, 1], 'Footage picks 2')
    library = Library()
    import threading
    gathered, notes = director.gather(library, segments, NICHE, set(), threading.Lock(), needs=[2, 1])
    return {'constants': constants(director),
            'texts': {'PICK_SYSTEM': director.PICK_SYSTEM, 'LOOK_SYSTEM': director.LOOK_SYSTEM},
            'schemas': {'PICK_SCHEMA': plain(director.PICK_SCHEMA), 'LOOK_SCHEMA': plain(director.LOOK_SCHEMA)},
            'choose': {'asked': plain(engine.asked), 'picks': plain(picks)},
            'gather': {'searched': sorted(library.searched), 'candidates': plain(gathered), 'notes': notes}}


def render_footage() -> dict:
    scenes = footage.plan_scenes([{'start': 0.0}, {'start': 1.0}, {'start': 2.6}, {'start': 6.0}],
                                 ['hands counting cash', 'piggy bank', 'bank card wallet'], 9.0)
    for scene in scenes:
        scene['alternatives'] = ['coins jar table']

    class Empty(Library):
        def search(self, query):
            self.searched.append(query)
            return [] if query != NICHE else super().search(query)

    library = Empty()
    chosen, notes = footage.fetch_footage(library, scenes, NICHE, workers=1)
    return {'constants': constants(footage), 'plan_scenes': plain(scenes),
            'fetch': {'searched': library.searched, 'chosen': plain(chosen), 'notes': notes},
            'gradient': [footage.gradient(index, mood, 4.0) for index, mood in enumerate(('upbeat', 'mysterious', 'nope'))]}


class Stop(Exception):
    pass


def render_imagegen() -> dict:
    asked = []
    painter = imagegen.Painter()
    painter.pipe = object()

    def read(prompts, negative):
        asked.append({'prompts': list(prompts), 'negative': negative})
        raise Stop

    fake_torch = types.SimpleNamespace(no_grad=lambda: None, cuda=types.SimpleNamespace(empty_cache=lambda: None))
    with patch.dict(sys.modules, {'torch': fake_torch}), patch.object(painter, 'load', lambda: None), \
            patch.object(painter, '_read', read):
        for options in ({}, {'look': ''}, {'look': thumbs.THUMB_LOOK, 'negative': imagegen.NEGATIVE + thumbs.THUMB_NEGATIVE_EXTRA}):
            try:
                painter.paint(['a man counting coins at a kitchen table', 'a steel safe on a desk'], **options)
            except Stop:
                pass
    # What a call that names no look gets (a stage may add keywords of its own).
    parameters = inspect.signature(imagegen.Painter.paint).parameters
    defaults = {name: plain(parameters[name].default) for name in ('size', 'look', 'negative')}
    return {'constants': constants(imagegen), 'paint': asked, 'paint_defaults': defaults,
            'painter_defaults': [painter.steps, painter.guidance]}


def render_presenter() -> dict:
    lengths = {'talk-count': 4.0, 'talk-lean': 5.2, 'talk-shape': 4.6, 'talk-open': 3.8, 'idle-nod': 3.0, 'idle-breathe': 4.4}
    voiced = narration(['Your emergency fund is not shrinking because you spend too much.',
                        'It leaks through one account setting.', 'Here is the fix you can use today.'], gap=1.6)
    out = {'constants': constants(presenter)}
    with tempfile.TemporaryDirectory() as folder, patch.object(presenter, '_length', lambda path: lengths[Path(path).stem]):
        for name in lengths:
            (Path(folder) / f'{name}.mp4').write_bytes(b'')
        out['host_clips'] = {kind: [path.name for path in paths] for kind, paths in presenter.host_clips(Path(folder)).items()}
        out['host_schedule'] = {str(seed): [(start, Path(path).name) for start, path in
                                            presenter.host_schedule(voiced['words'], voiced['duration'] + 6, seed=seed,
                                                                    folder=Path(folder))]
                                for seed in (0, 3)}
        out['host_ready'] = presenter.host_ready(Path(folder))
    out['gesture_beats'] = plain(presenter.gesture_beats(voiced['words'], voiced['duration']))
    timing = longedit.plan_chapter(voiced, [0, 1, 1], longedit.CARD_SECONDS)
    pictures = ['pictures/1.png', None, {'file': 'clips/3.mp4', 'skip': 0.8}]
    out['studio_shots'] = {
        'first': plain(presenter.studio_shots(timing, voiced['lines'], [0, 1, 1], pictures, first=True, last=False)),
        'last': plain(presenter.studio_shots(timing, voiced['lines'], [0, 1, 1], pictures, first=False, last=True)),
        'hosts': plain(presenter.studio_shots(timing, voiced['lines'], [0, 1, 1], pictures, first=True, last=False, hosts={1}))}
    return out


def render_shortmaker() -> dict:
    scenes = [{'start': 0.0, 'duration': 3.0}, {'start': 3.0, 'duration': 2.5}, {'start': 5.5, 'duration': 4.0}]
    lines = [{'start': 0.0}, {'start': 3.1}, {'start': 5.6}]
    return {'constants': constants(shortmaker),
            'plan_effects': {mood: plain(shortmaker.plan_effects(scenes, lines, EFFECTS, mood))
                             for mood in ('chill', 'upbeat', 'dramatic', 'mysterious', 'inspiring')},
            'two_lines': plain(shortmaker.plan_effects(scenes[:2], lines[:2], EFFECTS, 'chill')),
            'scene_input': [plain(shortmaker.scene_input(0, {'duration': 3.0}, None, 'chill')),
                            plain(shortmaker.scene_input(1, {'duration': 3.0}, {'file': 'clips/1.mp4', 'duration': 9}, 'chill'))]}


def render_autopilot(plan: dict, written: list[dict], starts: list[float]) -> dict:
    script = ' '.join(line for chapter in written for segment in chapter['segments'] for line in segment['lines'])
    seo = autopilot.long_seo(plan, starts, script)
    credited = autopilot.long_seo(plan, starts, script, footage.COVERR_CREDIT)
    rows = longform.promise_notes(plan, written, starts)[1]
    video = {'seo': seo, 'check_facts': ['A bank transfer takes one working day.'], 'credits': ['Ann (Pexels)', 'Bo (Coverr)'],
             'footage_sources': ['Pexels', 'Coverr'], 'look': 'presenter', 'promises': rows,
             'thumbs': [{'file': 'thumb1.jpg', 'text': 'STOP THE LEAK', 'style': 'face', 'chapter': 2, 'clock': '1:58',
                         'payoff': 'The one setting.'},
                        {'file': 'thumb2.jpg', 'text': '3% A YEAR', 'style': 'number', 'chapter': 3},
                        {'file': 'thumb3.jpg', 'text': 'Stop the leak', 'style': 'simple'}],
             'finished_at': '2026-12-20T10:00:00+00:00', 'duration': 612.4}
    run = {'niche': NICHE}
    short = {'topic': 'The 50/30/20 rule', 'keyword': 'budget rule', 'title': 'The budget rule that actually works',
             'description': 'A simple budget rule.\n\nWhich rule do you use?', 'disclaimer': 'Not financial advice.',
             'hashtags': ['#money', '#Shorts'], 'tags': ['budget rule', 'budgeting'], 'pinned_comment': 'Which rule?',
             'script': 'Line one. Line two.', 'check_facts': [], 'index': 1, 'duration': 41.2,
             'finished_at': '2026-12-20T10:00:00+00:00', 'cover_at': 1.0, 'credits': ['Ann']}
    short['seo'] = autopilot.seo_package(short)
    plain_video = {key: value for key, value in video.items() if key not in ('credits', 'look', 'promises', 'thumbs')}
    return {'constants': constants(autopilot, AUTOPILOT_NAMES),
            'long_seo': plain(seo), 'long_seo_credit': plain(credited),
            'thumbnail_kit': {'full': list(autopilot.thumbnail_kit(video)), 'old': list(autopilot.thumbnail_kit({})),
                              'none': list(autopilot.thumbnail_kit({'thumbs': []}))},
            'long_post_text': {'full': autopilot.long_post_text(run, video), 'plain': autopilot.long_post_text(run, plain_video)},
            'post_text': autopilot.post_text(run, short), 'seo_package': plain(short['seo'])}


def render() -> dict:
    """Every explainer render, as plain JSON data."""
    longform_part, plan, written, starts = render_longform()
    return {'longform': longform_part, 'scriptwriter': render_scriptwriter(), 'topicbank': render_topicbank(),
            'thumbs': render_thumbs(), 'sounds': render_sounds(), 'longedit': render_longedit(plan, written, starts),
            'audio_mix': render_audio_mix(), 'director': render_director(), 'footage': render_footage(),
            'imagegen': render_imagegen(), 'presenter': render_presenter(), 'shortmaker': render_shortmaker(),
            'autopilot': render_autopilot(plan, written, starts)}


def normal(value):
    """value as it reads back from the JSON file (tuples become lists, keys become text)."""
    return json.loads(json.dumps(value, ensure_ascii=False))


# ----- the test ------------------------------------------------------------------------------------------

class ExplainerUnchangedTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
        cls.now = normal(render())

    def same(self, where: str, old, new):
        """old and new are the same, or a readable difference is shown."""
        if isinstance(old, str) and isinstance(new, str) and old != new:
            diff = '\n'.join(difflib.unified_diff(old.splitlines(), new.splitlines(), 'snapshot', 'now', lineterm=''))
            self.fail(f'{where} changed for explainer videos:\n{diff}')
        self.assertEqual(old, new, f'{where} changed for explainer videos')

    def constant(self, where: str, old, new):
        """A constant keeps its value. A dict may gain keys; a GROWING tuple may gain entries at its end."""
        if isinstance(old, dict) and isinstance(new, dict) and set(old) <= set(new):
            for key in old:
                self.same(f'{where}[{key!r}]', old[key], new[key])
            return
        if where in GROWING and isinstance(old, list) and isinstance(new, list):
            self.same(where, old, new[:len(old)])
            return
        self.same(where, old, new)

    def test_every_render_is_unchanged(self):
        for module, parts in self.saved.items():
            for part, old in parts.items():
                with self.subTest(f'{module}.{part}'):
                    self.assertIn(part, self.now[module])
                    new = self.now[module][part]
                    if part == 'constants':
                        for name, value in old.items():
                            with self.subTest(f'{module}.{name}'):
                                self.assertIn(name, new, f'{module}.{name} is gone')
                                self.constant(f'{module}.{name}', value, new[name])
                    else:
                        self.same(f'{module}.{part}', explainer(old), explainer(new))

    def test_the_snapshot_covers_every_module_the_fear_stages_touch(self):
        self.assertEqual(set(self.saved), {*MODULES, 'autopilot'})
        for name in ('PLAN_SYSTEM', 'CHAPTER_SYSTEM', 'PICTURE_RULES'):
            self.assertIn(name, self.saved['longform']['texts'])
        for name in ('LIFT_TO', 'DARK_SHARE', 'LUMA', 'YELLOW', 'TEAL', 'WHITE'):
            self.assertIn(name, self.saved['thumbs']['constants'])
        self.assertIn('SHOT_SECONDS', self.saved['longedit']['constants'])
        self.assertIn('LOOK', self.saved['imagegen']['constants'])
        self.assertIn('PICTURE_STYLE', self.saved['autopilot']['constants'])


if __name__ == '__main__':
    if '--write' in sys.argv:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(normal(render()), ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                            encoding='utf-8', newline='\n')
        print(f'Wrote {SNAPSHOT}')
    else:
        unittest.main()
