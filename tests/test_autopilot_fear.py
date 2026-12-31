"""Autopilot for fear videos, script side (fear PLAN, stage S9a).

A whole long run is made with a fake Claude, a fake idea list, a fake voice and fake renders: the genre reaches
the plan, the case file reaches the plan request, the package lint retries the plan once, the narration gets the
story pauses, and the post kit gets the fear checklist. An explainer run makes exactly the requests it made before.
No Claude request, no network, no GPU: every render, join and thumbnail here is a stand-in.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import autopilot  # noqa: E402
from autopilot import AutopilotService  # noqa: E402
import fearcheck  # noqa: E402
import longform  # noqa: E402
import voice as voice_module  # noqa: E402
from test_autopilot import FakeVoice  # noqa: E402
import test_explainer_unchanged as explainer_fixtures  # noqa: E402
import test_longform_fear as fear_fixtures  # noqa: E402

# The long fear videos here (and in every file that uses this harness) are made the older way. Told stories: test_story_run.py.
os.environ.setdefault('STORY_MODE', '0')

CASE_TEXT = ('The Flannan Isles Lighthouse stands on Eilean Mor. On 26 December 1900 the relief vessel Hesperus '
             'found the station empty. The three keepers, James Ducat, Thomas Marshall and Donald MacArthur, were '
             'never found.\n\nThe Northern Lighthouse Board sent Robert Muirhead to investigate.')
WIKI_TITLE = 'Flannan Isles Lighthouse'
FEAR_IDEA = {'id': 'flannan', 'topic': 'The Flannan Isles keepers', 'angle': 'Three keepers vanish from a rock',
             'format': 'disappearance', 'pillar': 'disappearances', 'genre': 'fear', 'wiki_title': WIKI_TITLE}
SOUNDS = {'sfx': {}, 'music': {}}
STAMP = '2026-12-20T10:00:00+00:00'
FIXED_LENGTH = 600.0


class LabelEngine:
    """A Claude engine that answers by request label and records every request (chapters are asked in parallel)."""
    name = 'claude'

    def __init__(self, plans: list[dict], chapter):
        self.plans, self.chapter, self.asked, self.lock = list(plans), chapter, [], threading.Lock()

    def ask_json(self, system, prompt, schema, **options):
        label = options.get('label', '')
        with self.lock:
            self.asked.append({'system': system, 'prompt': prompt, 'schema': schema, 'options': options})
            if label == 'Long video plan':
                return deepcopy(self.plans.pop(0) if len(self.plans) > 1 else self.plans[0])
        return deepcopy(self.chapter(int(label.rsplit(' ', 1)[1]) - 1))

    def plan_requests(self) -> list[dict]:
        return [row for row in self.asked if row['options'].get('label') == 'Long video plan']

    def summary(self):
        return {'engine': 'claude', 'calls': len(self.asked), 'estimated_cost_usd': 0.0}


class FakeBank:
    """The idea list: one idea waiting, a case file for its article, and a record of what was asked."""

    def __init__(self, idea: dict | None, case_text: str = CASE_TEXT):
        self.idea, self.case_text, self.added, self.case_asked = idea, case_text, [], []

    def made_titles(self, niche):
        return []

    def next_and_reserve(self, niche, run_id):
        return deepcopy(self.idea)

    def add(self, niche, ideas, source='plan', **options):
        self.added.append({'niche': niche, 'count': len(ideas), 'source': source, **options})
        return []

    def case_file(self, title, fetch=None):
        self.case_asked.append(title)
        return self.case_text

    def finish(self, niche, run_id, title):
        return None

    def release(self, niche, run_id):
        return None

    def release_orphans(self, active):
        return None


def fake_render_chapter(*, work, number, scenes, ass, duration, mood, encoder=None, **options):
    return {'file': str(Path(work) / f'chapter{number}.mp4'), 'encoder': 'fake', 'duration': duration,
            'scenes': len(scenes), 'stock_scenes': 0}


def fake_assemble(*, work, output, **options):
    (Path(work) / output).write_bytes(b'video')
    return {'file': str(Path(work) / output), 'lufs': -14.0, 'true_peak': -1.5, 'ok': True, 'passes': 1,
            'master_db': 0.0, 'limit': -1.0, 'silent': [], 'phone_lufs': None, 'phone_drop': None}


def fake_music_score(path, duration, sections, **options):
    return {'file': path, 'lufs': -30.0, 'silent': []}


def fake_thumbnailer(*, folder, **options):
    (Path(folder) / 'thumb1.jpg').write_bytes(b'jpg')
    return [{'file': 'thumb1.jpg', 'style': 'place', 'text': '', 'chapter': 5, 'clock': '6:00', 'payoff': 'The landing.'}]


class FrozenDateTime(datetime):
    """datetime with now() fixed at STAMP: the plan prompt names today's date, and the explainer lock must not
    change from one day to the next."""

    @classmethod
    def now(cls, tz=None):
        stamp = cls.fromisoformat(STAMP)
        return stamp.astimezone(tz) if tz is not None else stamp.replace(tzinfo=None)


def no_footage(*args, **options):
    return {'pools': {}, 'notes': [], 'cover': None, 'stats': {}, 'shots': []}


def make_long(engine, bank, niche: str, **submit) -> dict:
    """One long run from niche to post kit, with every render faked. Returns what the run asked and made."""
    voiced, real_narrate = [], voice_module.narrate

    def narrate(engine_, lines, path, pauses=None):
        result = real_narrate(engine_, lines, path, pauses)
        voiced.append({'lines': list(lines), 'pauses': list(pauses or []), 'timeline': result['lines']})
        return result

    with tempfile.TemporaryDirectory() as folder, \
            patch.object(autopilot, 'render_chapter', fake_render_chapter), \
            patch.object(autopilot, 'assemble_checked', fake_assemble), \
            patch.object(autopilot, 'check_video', lambda path, duration: {'duration': FIXED_LENGTH, 'size_mb': 1.0}), \
            patch.object(autopilot, 'effects_track', lambda path, duration, events: path), \
            patch.object(autopilot, 'music_score', fake_music_score), \
            patch.object(autopilot, 'narrate', narrate), \
            patch.object(autopilot, 'timestamp', lambda: STAMP), \
            patch.object(longform, 'datetime', FrozenDateTime), \
            patch.object(AutopilotService, '_fetch_chapter', staticmethod(no_footage)), \
            patch.object(longform, 'opening_model', return_value=''):
        service = AutopilotService(Path(folder), engine_factory=lambda: engine, youtube_factory=lambda: None,
                                   pexels_factory=lambda: None, long_pexels_factory=lambda: object(),
                                   voice_factory=lambda voice_id, speed=None: FakeVoice(), sound_pack=lambda: SOUNDS,
                                   topics=bank, thumbnailer=fake_thumbnailer, thumb_matcher_factory=lambda: None)
        try:
            run = service.submit(niche, kind='long', minutes=10, look='footage', **submit)
            deadline = time.monotonic() + 60
            while service.snapshot(run['id'])['status'] not in autopilot.TERMINAL:
                if time.monotonic() > deadline:
                    raise AssertionError('The fake long run did not finish.')
                time.sleep(0.02)
            run = service.snapshot(run['id'])
            post = Path(folder, 'autopilot', run['id'], 'post1.txt')
            kit = post.read_text(encoding='utf-8') if post.is_file() else ''
        finally:
            service.close()
    return {'run': run, 'voiced': voiced, 'kit': kit}


# ----- the two runs ----------------------------------------------------------------------------------------

def explainer_chapter(index: int) -> dict:
    return explainer_fixtures.opening_item() if index == 0 else explainer_fixtures.chapter_item(4)


def explainer_run() -> tuple[LabelEngine, FakeBank, dict]:
    engine = LabelEngine([explainer_fixtures.plan_item()], explainer_chapter)
    bank = FakeBank({'id': 'credit', 'topic': 'What a credit score really measures', 'angle': 'Five things lenders read',
                     'format': 'how_it_works', 'pillar': 'credit'})
    return engine, bank, make_long(engine, bank, 'personal finance')


FEAR_SEGMENTS = [  # A body chapter: a build, the chapter's one reveal, then a quiet line.
    {'say': fear_fixtures.GOOD[2], 'visual': 'empty stone steps', 'beat': 'tension', 'caption': ''},
    {'say': fear_fixtures.GOOD[3], 'visual': 'coat on a hook', 'beat': 'reveal', 'caption': ''},
    {'say': fear_fixtures.GOOD[4], 'visual': 'lighthouse storm', 'beat': 'calm', 'caption': ''}]


def fear_chapter(index: int) -> dict:
    if index == 0:
        rows = [{'say': say, 'visual': 'lighthouse storm', 'shots': ['empty stone steps'], 'visual_alt': 'rain window night',
                 'headline': '', 'beat': 'tension' if number in (1, 2) else 'calm', 'caption': ''}
                for number, say in enumerate(fear_fixtures.GOOD)]
        return {'segments': rows, 'check_facts': ['The relief boat arrived on 26 December 1900.']}
    return {'segments': deepcopy(FEAR_SEGMENTS), 'check_facts': ['The light was seen dark on 15 December 1900.']}


def fear_run(plans=None, idea=FEAR_IDEA, case_text=CASE_TEXT) -> tuple[LabelEngine, FakeBank, dict]:
    engine = LabelEngine(plans or [fear_fixtures.fear_item()], fear_chapter)
    bank = FakeBank(idea, case_text)
    return engine, bank, make_long(engine, bank, 'ghost stories')


# ----- the explainer lock ----------------------------------------------------------------------------------

def explainer_record(engine: LabelEngine, bank: FakeBank, made: dict) -> dict:
    """Everything an explainer run sends to Claude and writes for the creator, as plain data."""
    asked = sorted(engine.asked, key=lambda row: row['options'].get('label', ''))  # Chapters are written in parallel.
    requests = [{'system': row['system'], 'prompt': row['prompt'],
                 'schema': json.dumps(row['schema'], sort_keys=True),
                 'options': json.dumps(row['options'], sort_keys=True)} for row in asked]
    video = made['run']['shorts'][0]
    return {'requests': requests, 'pauses': [row['pauses'] for row in made['voiced']], 'kit': made['kit'],
            'description': video['seo']['description'], 'added': bank.added,
            # Chapters are written side by side: whether chapter 3 was already compared with chapter 2 depends on which came first
            # (longform.ScriptLedger). The check of the whole script afterwards compares them all, and its notes are in here.
            'notes': [note for note in made['run']['notes'] if not re.search(r'" repeats chapter \d+ \("', note)],
            'status': made['run']['status']}


def digests(record: dict) -> dict:
    return {key: hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()[:20]
            for key, value in record.items()}


# Rendered from autopilot.py as it was before stage S9a (the full record is in the fear build notes).
# Changed on purpose 2026-12-22, after the first real long video (each diff was read): requests carry the spoken style
# without shared catchphrases, one stock link a chapter at most, 5-20 word sentences, say_as and the compact earlier
# lines; notes gain "reads a little stiff"; kit and description have chapter times about a second later (a trimmed line
# keeps 60 ms at its edges) and the kit says to skip the SRT when the subtitles are in the picture.
EXPLAINER_DIGESTS = {'added': 'c0ebe33823d5bb81f7db', 'description': '2da7815a2c74e999d330', 'kit': 'c84442e5e2e66b41eaa6',
                     # notes and requests changed on purpose (owner rule 4): the script ledger sends a chapter that
                     # repeats itself back once, the whole-script check rewrites the 2 worst chapters, and what is
                     # left is noted. Every request the run sent before is sent unchanged.
                     'notes': '79520ccfd9da40bf5cff', 'pauses': '179ac8b3bf142135f7f3', 'requests': 'e574847c25db2716f66c',
                     'status': '40ec7f71ea684c8b976e'}


class ExplainerRunTests(unittest.TestCase):
    maxDiff = None

    def test_an_explainer_run_sends_and_writes_exactly_what_it_did_before(self):
        engine, bank, made = explainer_run()
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        self.assertEqual(digests(explainer_record(engine, bank, made)), EXPLAINER_DIGESTS, made['run']['notes'])
        self.assertEqual(bank.case_asked, [])  # No Wikipedia request for an explainer.


# ----- fear runs -------------------------------------------------------------------------------------------

class FearRunTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.engine, cls.bank, cls.made = fear_run()
        cls.made_run = cls.made["run"]
        cls.video = cls.made_run['shorts'][0]

    def test_a_ghost_stories_run_is_planned_as_a_fear_story_on_its_case_file(self):
        self.assertEqual((self.made_run['status'], self.made_run['genre']), ('ready', 'fear'), self.made_run.get('error'))
        self.assertEqual({key: self.video[key] for key in ('genre', 'resolution', 'era', 'region', 'wiki_title')},
                         {'genre': 'fear', 'resolution': 'unsolved', 'era': 'December 1900',
                          'region': 'Flannan Isles, Outer Hebrides, Scotland', 'wiki_title': WIKI_TITLE})
        self.assertEqual(self.bank.case_asked, [WIKI_TITLE])
        [asked] = self.engine.plan_requests()  # A clean package: no second plan.
        self.assertIn('<youtuber>', asked['system'])  # the playbook block at the end of the fear plan's own rules
        self.assertIn('retention_map', asked['schema']['properties'])
        self.assertEqual({**asked['schema'], 'properties': {k: v for k, v in asked['schema']['properties'].items()
                                                            if k != 'retention_map'}}, longform.plan_schema('fear'))
        self.assertIn(f'<case_file source="Wikipedia: {WIKI_TITLE}">\n{CASE_TEXT}\n</case_file>', asked['prompt'])
        chapters = [row for row in self.engine.asked if row['options']['label'].startswith('Long video chapter')]
        self.assertTrue(chapters)
        self.assertEqual(len({row['system'] for row in chapters}), 1)  # one cached prefix
        self.assertIn('<youtuber>', chapters[0]['system'])
        # Its new ideas are fear ideas: they wait for the idea list's safety check.
        self.assertEqual(self.bank.added, [{'niche': 'ghost stories', 'count': 2, 'source': 'plan', 'genre': 'fear'}])

    def test_the_narration_holds_its_breath_after_the_cold_open_and_every_reveal(self):
        opening, body = self.made['voiced'][0], self.made['voiced'][1]
        # Chapter 1: the cold open (two sentences, calm), grounding and first answer (builds), the wrong detail.
        self.assertAlmostEqual(opening['pauses'][0], longform.FEAR_SENTENCE_PAUSE, delta=0.081)
        self.assertEqual(opening['pauses'][1], 0.8)
        self.assertGreaterEqual(opening['pauses'][2], longform.FEAR_TENSION_PAUSE - 0.1)
        self.assertIn(1.2, opening['pauses'])
        # A body chapter: its build is read slower, never at one fixed gap, and its reveal is followed by silence.
        self.assertTrue(all(pause >= longform.FEAR_TENSION_PAUSE - 0.1 for pause in body['pauses'][:3]))
        self.assertGreater(len(set(body['pauses'][:3])), 1)
        self.assertEqual(body['pauses'].count(1.2), 1)
        for row in self.made['voiced']:  # The recorded timeline has exactly those silences.
            gaps = [round(after['start'] - before['end'], 2) for before, after in zip(row['timeline'], row['timeline'][1:])]
            for gap, pause in zip(gaps, row['pauses'], strict=False):
                self.assertAlmostEqual(gap, pause, delta=0.011)

    def test_the_post_kit_has_the_fear_checklist_disclaimer_and_further_reading(self):
        kit, description = self.made['kit'], self.video['seo']['description']
        self.assertIn('- AI use in YouTube Studio: Yes.', kit)
        self.assertIn('Violence: "non-graphic discussion"; Shocking content: "none"', kit)
        self.assertIn('7. "Altered or synthetic content": choose Yes.', kit)
        self.assertIn(fearcheck.DISCLAIMER, description)
        self.assertTrue(description.endswith('Further reading: https://en.wikipedia.org/wiki/Flannan_Isles_Lighthouse'),
                        description[-200:])
        self.assertIn('against that article. Further reading: https://en.wikipedia.org/wiki/Flannan_Isles_Lighthouse', kit)

    def test_the_finished_package_is_checked_against_what_the_video_says(self):
        # The case file backs "never seen again" at plan time; the narration never says it, so the creator is told.
        # No package was written in this run, so the plan's title gained the case's name (autopilot.named_title).
        self.assertEqual(self.video['title'], 'Flannan Isles: Three keepers lit the lamp and were never seen again')
        self.assertIn(autopilot.PACKAGE_NOTE.format(
            '"Flannan Isles: Three keepers lit the lamp and were never seen again" says never found, but the story '
            'never says so'), self.made_run['notes'])


class FearPackageTests(unittest.TestCase):
    def test_a_package_that_breaks_a_rule_is_planned_once_more_with_the_problems_named(self):
        bad = fear_fixtures.fear_item(title='The terrifying night three keepers were never seen again')
        with patch.object(autopilot, 'may_retry', return_value=False):  # No room for a second plan: the words are taken out in code.
            engine, bank, made = fear_run([bad, fear_fixtures.fear_item()])
        [asked] = engine.plan_requests()
        self.assertEqual(made['run']['shorts'][0]['title'], 'Flannan Isles: The night three keepers were never seen again')
        engine, bank, made = fear_run([bad, fear_fixtures.fear_item()])  # The owner's $4 has room for a second plan (the real guard).
        first, second = engine.plan_requests()
        self.assertEqual((first['options'], first['system']), (second['options'], second['system']))
        self.assertEqual(second['options']['label'], 'Long video plan')
        self.assertTrue(second['prompt'].startswith(first['prompt']))
        self.assertIn('Fix only these: the title says "terrifying"', second['prompt'])
        self.assertEqual(made['run']['shorts'][0]['title'],
                         'Flannan Isles: Three keepers lit the lamp and were never seen again')

    def test_words_still_wrong_after_the_retry_are_taken_out_and_noted(self):
        bad = fear_fixtures.fear_item(title='The terrifying night three keepers were never seen again',
                                      tags=['Flannan Isles mystery', 'chilling lighthouse story', 'Eilean Mor'])
        with patch.object(autopilot, 'may_retry', return_value=True):
            engine, bank, made = fear_run([bad, bad])
        self.assertEqual(len(engine.plan_requests()), 2)  # One retry, never more.
        video = made['run']['shorts'][0]
        self.assertEqual(video['title'], 'Flannan Isles: The night three keepers were never seen again')
        self.assertEqual(video['seo']['tags'], ['Flannan Isles mystery', 'Eilean Mor'])
        self.assertIn(autopilot.PACKAGE_NOTE.format('these words broke the channel rules and were taken out: '
                                                    '"terrifying", "chilling"'), made['run']['notes'])

    def test_a_failed_retry_keeps_the_first_plan(self):
        bad = fear_fixtures.fear_item(title='The terrifying night three keepers were never seen again')
        calls = []

        def write(asker):
            calls.append(asker)
            raise autopilot.AIError('Long video plan: Claude rate limit reached.')

        service = AutopilotService.__new__(AutopilotService)
        service.lock, run = threading.RLock(), {'notes': []}
        plan = longform.clean_plan(bad, 'ghost stories', 10, wpm=155, genre='fear')
        with self.assertLogs('autopilot', 'WARNING'):
            kept = AutopilotService._fear_package(service, run, object(), plan, CASE_TEXT, write)
        self.assertEqual(len(calls), 1)
        self.assertEqual(kept['title'], 'The night three keepers were never seen again')
        self.assertTrue(any('"terrifying"' in note for note in run['notes']), run['notes'])

    def test_scrub_mends_the_text_it_takes_words_from(self):
        self.assertEqual(autopilot.scrub('Terrifying: the night the light went out'), 'The night the light went out')
        self.assertEqual(autopilot.scrub('A chilling, true story.\nWhat happened?'), 'A, true story.\nWhat happened?')
        plan, removed = autopilot.scrub_package({'title': 'A shocking case', 'tags': ['ok tag', 'gory'], 'hashtags': [],
                                                 'thumbnail_text': 'REAL GHOST', 'description': 'Fine.',
                                                 'thumbnail_ideas': [{'text': 'THE REAL KEEPER', 'highlight': 'REAL'}]})
        self.assertEqual((plan['title'], plan['thumbnail_text'], plan['thumbnail_ideas'][0]),
                         ('A case', 'GHOST', {'text': 'THE KEEPER', 'highlight': ''}))
        self.assertEqual(removed, ['shocking', 'gory', 'real'])

    def test_further_reading_is_a_real_wikipedia_link(self):
        self.assertEqual(autopilot.further_reading('Flannan Isles Lighthouse'),
                         'Further reading: https://en.wikipedia.org/wiki/Flannan_Isles_Lighthouse')
        self.assertEqual(autopilot.further_reading("Murder of Mary O'Brien (1888)"),
                         "Further reading: https://en.wikipedia.org/wiki/Murder_of_Mary_O'Brien_(1888)")
        self.assertEqual(autopilot.further_reading('Hinterkaifeck murders?'),
                         'Further reading: https://en.wikipedia.org/wiki/Hinterkaifeck_murders%3F')
        self.assertEqual(autopilot.further_reading(''), '')


class FearWithoutCaseFileTests(unittest.TestCase):
    def test_no_article_means_no_case_file_no_link_and_a_note(self):
        idea = {key: value for key, value in FEAR_IDEA.items() if key != 'wiki_title'}
        engine, bank, made = fear_run(idea=idea)
        run, video = made['run'], made['run']['shorts'][0]
        self.assertEqual(run['status'], 'ready', run.get('error'))
        self.assertEqual(bank.case_asked, [])
        self.assertNotIn('<case_file', engine.plan_requests()[0]['prompt'])
        self.assertIn(autopilot.NO_CASE_FILE, run['notes'])
        self.assertNotIn('Further reading', video['seo']['description'])
        self.assertEqual(video['wiki_title'], '')
        self.assertIn('There was no Wikipedia article for this story', made['kit'])

    def test_an_empty_case_file_is_the_same_as_none(self):
        engine, bank, made = fear_run(case_text='')
        self.assertEqual(bank.case_asked, [WIKI_TITLE])
        self.assertNotIn('<case_file', engine.plan_requests()[0]['prompt'])
        self.assertIn(autopilot.NO_CASE_FILE, made['run']['notes'])
        self.assertNotIn('Further reading', made['run']['shorts'][0]['seo']['description'])

    def test_chapter_safety_notes_reach_the_run(self):
        def gory(index):
            chapter = fear_chapter(index)
            if index == 2:
                chapter['segments'][0]['say'] += ' The floor was soaked in blood.'
            return chapter

        engine = LabelEngine([fear_fixtures.fear_item()], gory)
        made = make_long(engine, FakeBank(FEAR_IDEA), 'ghost stories')
        notes = [note for note in made['run']['notes'] if note.startswith('Check chapter 3 before posting:')]
        self.assertTrue(notes and '"blood"' in notes[0], made['run']['notes'])


# ----- genre in the plan options, the shorts and the retention numbers ----------------------------------------

class GenreThreadingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def service(self, engine=None, **options):
        return AutopilotService(self.root, engine_factory=lambda: engine or LabelEngine([{}], dict),
                                youtube_factory=lambda: None, pexels_factory=lambda: None,
                                long_pexels_factory=lambda: object(), voice_factory=lambda voice_id, speed=None: FakeVoice(),
                                sound_pack=lambda: SOUNDS, thumb_matcher_factory=lambda: None, **options)

    def wait(self, service, run_id):
        deadline = time.monotonic() + 20
        while service.snapshot(run_id)['status'] not in autopilot.TERMINAL:
            if time.monotonic() > deadline:
                self.fail('The run did not finish.')
            time.sleep(0.02)
        return service.snapshot(run_id)

    def saved_run(self, number: int, hook: str, intro: float, genre: str | None):
        run_id = f'{number:032x}'
        (self.root / 'autopilot' / run_id).mkdir(parents=True)
        video = {'index': 1, 'kind': 'long', 'status': 'ready', 'hook_type': hook,
                 'finished_at': f'2026-12-{10 + number}T10:00:00+00:00', 'retention': {'intro': intro, 'hook_type': hook}}
        run = {'id': run_id, 'kind': 'long', 'niche': 'n', 'status': 'ready', 'notes': [],
               'created_at': f'2026-12-{10 + number}T09:00:00+00:00', 'shorts': [video]}
        if genre:
            run['genre'] = genre
        (self.root / 'autopilot' / run_id / 'run.json').write_text(json.dumps(run), encoding='utf-8')

    def test_hook_numbers_are_counted_per_genre_and_a_fear_plan_sees_only_its_own(self):
        self.saved_run(0, 'misconception', 70, None)  # Saved before genres existed: an explainer.
        self.saved_run(1, 'misconception', 60, 'explainer')
        self.saved_run(2, 'cold_moment', 50, 'fear')
        self.saved_run(3, 'cold_moment', 40, 'fear')
        service = self.service()
        self.addCleanup(service.close)
        self.assertEqual(service.hook_stats(), {'misconception': {'n': 2, 'intro': 65.0},
                                                'cold_moment': {'n': 2, 'intro': 45.0}})
        self.assertEqual(service.hook_stats('explainer'), {'misconception': {'n': 2, 'intro': 65.0}})
        self.assertEqual(service.hook_stats('fear'), {'cold_moment': {'n': 2, 'intro': 45.0}})
        asked = []

        def plan(engine, niche, minutes, hot, **options):
            asked.append(options)
            raise autopilot.AIError('stopped for the test')

        with patch.object(autopilot, 'write_plan', plan):
            self.wait(service, service.submit('ghost stories', kind='long', minutes=10)['id'])
            self.wait(service, service.submit('ghost stories', kind='long', minutes=10, genre='explainer')['id'])
        self.assertEqual((asked[0]['genre'], asked[0]['hook_stats']), ('fear', {'cold_moment': {'n': 2, 'intro': 45.0}}))
        self.assertEqual((asked[1]['genre'], asked[1]['hook_stats']), ('explainer', {'misconception': {'n': 2, 'intro': 65.0}}))
        self.assertNotIn('case_file', asked[0])  # No idea, so no article to read.

    def test_shorts_are_written_in_the_runs_genre(self):
        asked = []

        def shorts(engine, niche, count, hot, **options):
            asked.append((niche, options.get('genre')))
            raise autopilot.AIError('stopped for the test')

        service = self.service()
        self.addCleanup(service.close)
        with patch.object(autopilot, 'write_shorts', shorts):
            self.wait(service, service.submit('ghost stories', 1, 'af_heart')['id'])
            self.wait(service, service.submit('personal finance', 1, 'af_heart')['id'])
            self.wait(service, service.submit('personal finance', 1, 'af_heart', genre='fear')['id'])
        self.assertEqual(asked, [('ghost stories', 'fear'), ('personal finance', 'explainer'),
                                 ('personal finance', 'fear')])

    def test_chapter_lines_pause_by_beat_only_in_fear(self):
        chapter = {'segments': [{'lines': ['One.', 'Two.'], 'beat': 'calm'},
                                {'lines': ['Three.', 'Four.', 'Five.'], 'beat': 'tension'},
                                {'lines': ['Six.', 'Seven.'], 'beat': 'reveal'},
                                {'lines': ['Eight.', 'Nine.'], 'beat': 'reveal'}]}
        lines, pauses, owners = AutopilotService._chapter_lines(chapter, 'fear', True)
        def near(seconds, want):  # Fear breathes, and never like a metronome (longform.fear_pause).
            self.assertTrue(all(abs(one - two) <= 0.151 for one, two in zip(seconds, want)), seconds)
            self.assertEqual(len(seconds), len(want))
        near(pauses, [0.3, 0.8, 0.45, 0.45, 0.7, 0.45, 1.2, 0.45, 1.2])
        self.assertEqual((pauses[1], pauses[6], pauses[8]), (0.8, 1.2, 1.2))  # The cold open and the reveals.
        self.assertEqual(owners, [0, 0, 1, 1, 1, 2, 2, 3, 3])
        near(AutopilotService._chapter_lines(chapter, 'fear')[1][:2], [0.3, 0.7])  # A body chapter.
        self.assertEqual(AutopilotService._chapter_lines(chapter)[1], AutopilotService._chapter_lines(chapter, 'explainer', True)[1])
        self.assertEqual(AutopilotService._chapter_lines(chapter)[1], [0.24, 0.5, 0.24, 0.24, 0.5, 0.24, 0.5, 0.24, 0.7])


if __name__ == '__main__':
    if '--write' in sys.argv:
        engine, bank, made = explainer_run()
        record = explainer_record(engine, bank, made)
        target = Path(sys.argv[sys.argv.index('--write') + 1])
        target.write_text(json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True), encoding='utf-8')
        print(json.dumps(digests(record), indent=1, sort_keys=True))
    else:
        unittest.main()
