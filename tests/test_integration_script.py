"""The script integration in longform.py: budget routing, chill beats and wow moments, music briefs, repeats,
candidate pitches and openings for the judge, packaging, the fact check and napoleon fixes 5 and 7.

Every engine here is a fake: no Claude request, no network, no GPU, no video run.
"""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
import itertools
import threading
import unittest
from unittest.mock import patch

import claude_ai
from claude_ai import AIError, strict_schema
import longform
from longform import (ScriptLedger, chapter_kicker, chapter_step, chill_count, chill_marks, clean_chapter,
                      clean_chill_beats, clean_music, clean_pitches, clean_plan, combine_checks, fact_check, fact_notes,
                      fix_repeats, history_check, keep_pitch, locate_chills, music_family, opening_candidates,
                      opening_problems, payoff_concrete, picture_rows, plan_prompt, plan_schema, repeat_notes,
                      rewrite_chapter, route_step, script_repeats, sentence_groups, sentences, takes_step,
                      write_chapter, write_package, write_pitches, write_plan)

from test_longform import OPENING_SAYS, WELCOME, opening_plan_item, said_words
from test_longform_fear import NICHE as FEAR_NICHE, WPM, fear_item, valid

TODAY = datetime(2026, 12, 20, 9, 30, tzinfo=timezone.utc)
NICHE = 'personal finance'

# ----- fixtures -----------------------------------------------------------------------------------------------------

SYLLABLES = ('ka', 'lo', 'mi', 'ren', 'tu', 'sa', 'vor', 'pel', 'dun', 'gri', 'hal', 'zen', 'bo', 'fi', 'mar', 'quo')
WORDS = [''.join(parts) for parts in itertools.product(SYLLABLES, repeat=4)]


def unique(count: int, start: int = 0) -> list[str]:
    """count sentences that share no content word with each other (so no repeat check fires)."""
    said = []
    for number in range(start, start + count):
        a, b, c, d, e, f = WORDS[number * 6:number * 6 + 6]
        said.append(f'The {a} {b} crossed {c} {d} beside {e} {f}.')
    return said


def segment(say: str, *, pictures=None, chill: int = 0) -> dict:
    item = {'say': say, 'visual': 'piggy bank', 'shots': [], 'visual_alt': '', 'headline': '', 'bullets': [],
            'chill': chill}
    if pictures is not None:
        item['pictures'] = pictures
    return item


def chapter_answer(says: list[str], *, chills=None, pictures=False) -> dict:
    """A chapter as Claude returns it; pictures=True gives one correct picture per voiced line."""
    segments = []
    for number, say in enumerate(says):
        drawn = ([f'a quiet bank office with a ledger, picture {line}' for line in range(len(sentence_groups(say)))]
                 if pictures else None)
        segments.append(segment(say, pictures=drawn, chill=(chills or {}).get(number, 0)))
    return {'segments': segments, 'check_facts': []}


def words_in(says: list[str]) -> int:
    return sum(len(say.split()) for say in says)


def written(says: list[str], title: str = 'A chapter') -> dict:
    """A chapter as write_chapter returns it (for the ledger and the whole-script checks)."""
    return {'title': title, **clean_chapter(chapter_answer(says), words_in(says), NICHE)}


class Engine:
    """Hands out answers in order (an exception is raised instead of returned) and records every request.

    map() is there so opening_candidates' parallel path is used; it runs in order to keep the answers in order.
    """
    name = 'claude'

    def __init__(self, *answers):
        self.answers, self.asked, self.lock = list(answers), [], threading.Lock()

    def ask_json(self, system, prompt, schema, **options):
        with self.lock:
            self.asked.append({'system': system, 'prompt': prompt, 'schema': schema, 'options': options})
            answer = self.answers[min(len(self.asked), len(self.answers)) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def map(self, function, items):
        return [function(item) for item in items]

    @property
    def steps(self) -> list[str]:
        return [row['options'].get('step') for row in self.asked]

    @property
    def labels(self) -> list[str]:
        return [row['options'].get('label') for row in self.asked]


class OldEngine:
    """An engine from before the router: ask_json takes no step."""
    name = 'claude'

    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def ask_json(self, system, prompt, schema, effort='medium', max_tokens=4000, label='', model=None):
        self.asked.append(label)
        return self.answer


# A 10-minute explainer: 7 chapters, best_chapter 5; two wow moments (chill_count(10) == 2).
WOW = [
    {'n': 1, 'kind': 'scale', 'chapter': 2, 'setup_fact': 'Most people keep their savings in a checking account.',
     'payoff_line': 'Prices double in twenty-four years.', 'source': 'US Bureau of Labor Statistics',
     'strongest': False},
    {'n': 2, 'kind': 'reversal', 'chapter': 5, 'setup_fact': 'A careful budget feels like protection.',
     'payoff_line': 'The leak was the debit card.', 'source': 'Federal Reserve consumer survey', 'strongest': True}]

# A 10-minute fear story: 7 chapters, best_chapter 5; three chill beats (chill_count(10, 'fear') == 3).
CHILLS = [
    {'n': 1, 'family': 'ANOMALY', 'chapter': 1, 'setup_fact': 'Two sets of oilskins were gone from their hooks.',
     'payoff_line': 'One coat still hung on its hook.', 'source': 'Northern Lighthouse Board report',
     'device': 'D2', 'strongest': False},
    {'n': 2, 'family': 'COLD', 'chapter': 5, 'setup_fact': 'The west landing stood high above the sea.',
     'payoff_line': 'The damage reached two hundred feet.', 'source': 'Northern Lighthouse Board report',
     'device': 'D1', 'strongest': True},
    {'n': 3, 'family': 'PROXIMITY', 'chapter': 7, 'setup_fact': 'The light was made automatic in 1971.',
     'payoff_line': 'The lighthouse still flashes every night.', 'source': 'Scottish newspapers', 'device': 'D4',
     'strongest': False}]


def wow_item(beats=None, **overrides) -> dict:
    return opening_plan_item(wow_beats=[dict(beat) for beat in (WOW if beats is None else beats)], **overrides)


def wow_plan(beats=None, **overrides) -> dict:
    return clean_plan(wow_item(beats, **overrides), NICHE, 10, wpm=WPM)


def chill_item(beats=None, **overrides) -> dict:
    return fear_item(chill_beats=[dict(beat) for beat in (CHILLS if beats is None else beats)], **overrides)


def chill_plan(beats=None, case_file=None, **overrides) -> dict:
    return clean_plan(chill_item(beats, **overrides), FEAR_NICHE, 10, wpm=WPM, genre='fear', case_file=case_file)


def changed(beats, number, **fields) -> list[dict]:
    return [{**beat, **fields} if beat['n'] == number else dict(beat) for beat in beats]


# ----- routing ------------------------------------------------------------------------------------------------------

class RoutingTests(unittest.TestCase):
    def test_each_chapter_names_its_router_step(self):
        self.assertEqual([chapter_step(index, 7) for index in range(7)],
                         ['opening'] + ['chapter'] * 5 + ['wrapup'])
        self.assertEqual(chapter_step(0, 1), 'opening')

    def test_every_step_longform_sends_is_in_the_route_table(self):
        for step in ('plan', 'opening', 'chapter', 'wrapup', 'package', 'factcheck', 'pitch'):
            self.assertIn(route_step(step), claude_ai.ROUTES)
            claude_ai.check_step(route_step(step))

    def test_a_step_the_table_lacks_goes_as_its_stand_in_and_an_unknown_one_is_refused(self):
        routes = {key: value for key, value in claude_ai.ROUTES.items() if key != 'pitch'}
        with patch.object(claude_ai, 'ROUTES', routes):
            self.assertEqual(route_step('pitch'), 'plan')
            self.assertEqual(route_step('rewrite'), 'chapter')
        with self.assertRaises(ValueError):
            route_step('no_such_step')

    def test_step_is_sent_only_to_an_engine_that_takes_it(self):
        self.assertTrue(takes_step(Engine({})))

        class Named:
            def ask_json(self, system, prompt, schema, *, step=None, label=''):
                return {'step': step}

        self.assertTrue(takes_step(Named()))
        old = OldEngine({'ok': True})
        self.assertFalse(takes_step(old))
        self.assertEqual(longform.ask(old, 's', 'p', {}, step='plan', label='Old'), {'ok': True})
        self.assertEqual(longform.ask(Named(), 's', 'p', {}, step='plan'), {'step': 'plan'})

    def test_plan_chapters_package_and_fact_check_each_send_their_step(self):
        engine = Engine(wow_item())
        write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM)
        self.assertEqual(engine.steps, ['plan'])
        plan = wow_plan([])
        says = unique(6)
        for index, step in ((0, 'opening'), (3, 'chapter'), (6, 'wrapup')):
            engine = Engine(chapter_answer([' '.join(says[:3]), ' '.join(says[3:])]))
            write_chapter(engine, plan, index, words_in(says), NICHE, wpm=WPM)
            self.assertEqual(engine.steps, [step])
        chapters = [written(unique(4, start=10 * number)) for number in range(7)]
        engine = Engine({'candidates': []}, {'claims': []})
        write_package(engine, plan, chapters)
        fact_check(engine, plan, chapters)
        self.assertEqual(engine.steps, ['package', 'factcheck'])
        self.assertEqual(engine.labels, ['Long video package', 'Long video fact check'])

    def test_the_caller_effort_is_still_sent_for_the_soft_cap(self):
        engine = Engine(wow_item())
        write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM)
        self.assertEqual(engine.asked[0]['options']['effort'], 'medium')


# ----- music --------------------------------------------------------------------------------------------------------

class MusicTests(unittest.TestCase):
    def test_the_family_follows_the_genre_then_the_niche(self):
        cases = {('murder mysteries', 'fear'): 'fear', ('ancient history', 'explainer'): 'history',
                 ('space science', 'explainer'): 'science', ('personal finance', 'explainer'): 'finance_tech',
                 ('AI tech news', 'explainer'): 'finance_tech', ('motivation and discipline', 'explainer'): 'motivation',
                 ('sleep stories', 'explainer'): 'sleep', ('fun facts', 'explainer'): 'fun',
                 ('tragic love stories', 'explainer'): 'sad', ('cooking', 'explainer'): 'general'}
        for (niche, genre), family in cases.items():
            self.assertEqual(music_family(niche, genre)[0], family, niche)
        self.assertEqual(music_family('cooking')[1], longform.MUSIC_FAMILIES['general'])

    def test_the_owner_families_are_the_ones_in_the_rules(self):
        self.assertEqual(longform.MUSIC_FAMILIES['fear'],
                         ('dread', 'eerie', 'suspense', 'case_file', 'cold', 'folk_ritual'))
        self.assertEqual(longform.MUSIC_FAMILIES['history'], ('epic_history', 'dramatic'))
        self.assertEqual(longform.MUSIC_FAMILIES['sleep'], ('sleep_ambient', 'chill_lofi'))
        self.assertEqual(longform.MUSIC_FAMILIES['sad'], ('emotional_piano',))
        for moods in longform.MUSIC_FAMILIES.values():
            self.assertTrue(set(moods) <= set(longform.ALL_MUSIC_MOODS))

    def test_a_brief_stays_inside_its_family_and_never_names_an_artist(self):
        moods = longform.MUSIC_FAMILIES['fear']
        kept = clean_music({'mood': 'cold', 'brief': 'Low cello drones, slow, wide room.', 'energy': 9}, moods,
                           3, 7, 5, fear=True)
        self.assertEqual(kept, {'mood': 'cold', 'brief': 'Low cello drones, slow, wide room', 'energy': 4})
        outside = clean_music({'mood': 'upbeat', 'brief': 'in the style of a famous band', 'energy': 0}, moods,
                              5, 7, 5, fear=True)
        self.assertEqual(outside, {'mood': 'suspense', 'brief': '', 'energy': 1})
        self.assertEqual(clean_music(None, moods, 7, 7, 5, fear=True), {'mood': 'cold', 'brief': '', 'energy': 1})
        self.assertEqual(clean_music('odd', moods, 1, 7, 5, fear=True)['mood'], 'eerie')

    def test_every_chapter_of_a_plan_gets_music_in_its_family(self):
        item = wow_item()
        item['chapters'][4]['music'] = {'mood': 'curious_light', 'brief': 'Plucked synth, brighter pace',
                                        'energy': 3}
        item['chapters'][1]['music'] = {'mood': 'dread', 'brief': 'x', 'energy': 2}  # Not finance: the default.
        plan = clean_plan(item, NICHE, 10, wpm=WPM)
        self.assertEqual(plan['music_family'], 'finance_tech')
        self.assertEqual(plan['chapters'][4]['music']['mood'], 'curious_light')
        self.assertEqual(plan['chapters'][1]['music']['mood'], 'tech_pulse')
        for chapter in plan['chapters']:
            self.assertIn(chapter['music']['mood'], longform.MUSIC_FAMILIES['finance_tech'])
            self.assertTrue(1 <= chapter['music']['energy'] <= 4)

    def test_the_plan_schema_offers_only_the_family_moods(self):
        moods = music_family(NICHE)[1]
        schema = plan_schema('explainer', moods)
        enum = schema['properties']['chapters']['items']['properties']['music']['properties']['mood']['enum']
        self.assertEqual(enum, list(moods))
        self.assertIsNot(schema, longform.PLAN_SCHEMA)
        self.assertIs(plan_schema('fear', longform.MUSIC_FAMILIES['fear']), longform.FEAR_PLAN_SCHEMA)
        self.assertIs(plan_schema('explainer'), longform.PLAN_SCHEMA)

    def test_the_writer_never_sees_the_music_brief(self):
        item = wow_item()
        item['chapters'][2]['music'] = {'mood': 'tech_pulse', 'brief': 'Ticking hi-hats under a warm pad',
                                        'energy': 2}
        plan = clean_plan(item, NICHE, 10, wpm=WPM)
        prompt = longform.chapter_prompt(plan, 2, 400, WPM)
        self.assertNotIn('Ticking hi-hats', prompt)
        self.assertNotIn('"music"', prompt)

    def test_the_plan_request_asks_for_one_music_line_per_chapter(self):
        prompt = plan_prompt(NICHE, 10, [], TODAY, wpm=WPM)
        self.assertIn("each chapter's music (this video's music family is finance_tech)", prompt)
        self.assertIn('tech_pulse', prompt)
        self.assertNotIn('dread', prompt)


# ----- chill beats and wow moments ----------------------------------------------------------------------------------

class ChillCountTests(unittest.TestCase):
    def test_the_count_follows_the_length(self):
        self.assertEqual([chill_count(minutes, 'fear') for minutes in (10, 15, 20)], [3, 5, 6])
        self.assertEqual([chill_count(minutes) for minutes in (10, 15, 20)], [2, 3, 4])
        self.assertEqual(chill_count(13, 'fear'), 4)

    def test_the_requests_ask_for_that_many(self):
        self.assertIn('wow_beats: exactly 2 planned "wow" moments', plan_prompt(NICHE, 10, [], TODAY, wpm=WPM))
        self.assertIn('wow_beats: exactly 4', plan_prompt(NICHE, 20, [], TODAY, wpm=WPM))
        fear = plan_prompt(FEAR_NICHE, 15, [], TODAY, wpm=WPM, genre='fear')
        self.assertIn('chill_beats', fear)
        self.assertIn('5', fear)


class PayoffTests(unittest.TestCase):
    def test_a_payoff_ends_on_a_concrete_word(self):
        for line in ('One coat still hung on its hook.', 'Her family', 'It happened at midnight',
                     'The record says 1900', 'They found eleven', 'It came from the inside'):
            self.assertTrue(payoff_concrete(line), line)
        for line in ('It happened again', 'It was terrifying', 'He walked slowly', 'It stood there', '',
                     'Nobody ever came back', 'The silence was unbelievable'):
            self.assertFalse(payoff_concrete(line), line)


class FearChillBeatTests(unittest.TestCase):
    def hard(self, beats, **overrides) -> list[str]:
        return chill_plan(beats, **overrides)['chill_check']['hard']

    def test_a_good_set_passes_and_is_numbered_timed_and_given_devices(self):
        plan = chill_plan()
        self.assertEqual(plan['chill_check']['hard'], [])
        beats = plan['chill_beats']
        self.assertEqual([beat['n'] for beat in beats], [1, 2, 3])
        self.assertEqual([beat['strongest'] for beat in beats], [False, True, False])
        self.assertEqual(beats[1]['device'], 'D1')  # The strongest gets the deepest drop.
        self.assertEqual([beat['kind'] for beat in beats], ['chill'] * 3)
        self.assertTrue(beats[0]['time'] < beats[1]['time'] < beats[2]['time'] <= 600)
        self.assertEqual(set(beats[0]), {'n', 'kind', 'family', 'chapter', 'setup_fact', 'payoff_line', 'source',
                                         'device', 'strongest', 'time'})

    def test_the_payoff_line_rules_are_checked_in_code(self):
        cases = {
            'has 12 words': changed(CHILLS, 2, payoff_line='The damage on the landing reached two hundred feet above '
                                                           'the sea.'),
            'asks a question': changed(CHILLS, 2, payoff_line='Who climbed two hundred feet?'),
            'says "terrifying"': changed(CHILLS, 2, payoff_line='The damage was terrifying to see that day.'),
            'not "again"': changed(CHILLS, 2, payoff_line='Nobody saw the keepers again'),
        }
        for problem, beats in cases.items():
            self.assertTrue(any(problem in line for line in self.hard(beats)), problem)

    def test_a_source_must_be_one_of_the_plan_sources(self):
        self.assertTrue(any('the source "experts" is not one of sources' in line
                            for line in self.hard(changed(CHILLS, 2, source='experts'))))
        self.assertTrue(any('is not one of sources' in line
                            for line in self.hard(changed(CHILLS, 2, source='A ghost hunting forum'))))

    def test_a_quote_must_be_word_for_word_in_the_case_file(self):
        quote = changed(CHILLS, 2, family='QUOTE', payoff_line='"A dreadful accident has happened" he wrote.',
                        source='case file')
        refused = chill_plan(quote, case_file='The report says the men were gone.')['chill_check']['hard']
        self.assertTrue(any('QUOTE' in line for line in refused))
        case = 'Moore wrote to the board: A dreadful accident has happened here at Flannans. The men were gone.'
        plan = chill_plan(changed(quote, 2, payoff_line='"A dreadful accident has happened" at Flannans.'),
                          case_file=case)
        self.assertFalse(any('QUOTE' in line for line in plan['chill_check']['hard']))
        self.assertEqual(plan['chill_beats'][1]['device'], 'D1')  # Strongest wins over the close, dry read.

    def test_first_last_order_and_spacing_rules(self):
        not_proximity = changed(CHILLS, 3, family='COLD')
        self.assertTrue(any('must be PROXIMITY' in line for line in self.hard(not_proximity)))
        twice = changed(CHILLS, 2, family='ANOMALY')
        self.assertTrue(any('both ANOMALY' in line for line in self.hard(twice)))
        close = changed(CHILLS, 2, chapter=2, strongest=False)
        problems = self.hard(close)
        self.assertTrue(any('seconds apart' in line for line in problems))
        self.assertTrue(any('best_chapter' in line for line in problems))

    def test_beat_one_comes_from_the_opening_wrong_detail_when_missing(self):
        opening = dict(fear_item()['opening'], wrong_detail='The beds were unmade. One coat still hung on its hook.')
        plan = chill_plan(CHILLS[1:], opening=opening)
        first = plan['chill_beats'][0]
        self.assertEqual((first['chapter'], first['family'], first['payoff_line']),
                         (1, 'ANOMALY', 'One coat still hung on its hook.'))
        self.assertEqual(len(plan['chill_beats']), 3)
        self.assertFalse(any('chill beat 1' in line for line in plan['chill_check']['hard']))

    def test_too_few_too_many_and_two_in_one_chapter(self):
        self.assertTrue(any('plan exactly 3 chill beats' in line for line in self.hard(CHILLS[1:])))
        extra = CHILLS + [{**CHILLS[1], 'n': 4, 'chapter': 3, 'family': 'VIGILANCE', 'strongest': False,
                           'payoff_line': 'The lamp was cleaned and filled.'}]
        plan = chill_plan(extra)
        self.assertEqual([beat['chapter'] for beat in plan['chill_beats']], [1, 5, 7])  # First, best, last kept.
        double = CHILLS + [{**CHILLS[1], 'n': 4, 'strongest': False, 'payoff_line': 'The rail was bent flat.'}]
        plan = chill_plan(double)
        self.assertEqual([beat['chapter'] for beat in plan['chill_beats']], [1, 5, 7])
        self.assertIn('two chill beats were planned in chapter 5; one was kept', plan['chill_check']['soft'])

    def test_gore_is_refused_in_a_beat(self):
        gory = changed(CHILLS, 2, setup_fact='The landing was blood-soaked when they found it.')
        self.assertTrue(any(line.startswith('chill beat 2:') for line in self.hard(gory)))

    def test_devices_rotate_within_the_limits(self):
        beats = [{'family': family, 'device': 'D1', 'strongest': number == 3}
                 for number, family in enumerate(['ANOMALY', 'COLD', 'QUOTE', 'VIGILANCE', 'COLD', 'PROXIMITY',
                                                  'ANOMALY', 'COLD'])]
        longform.assign_devices(beats, fear=True)
        devices = [beat['device'] for beat in beats]
        self.assertTrue(all(one != two for one, two in zip(devices, devices[1:])), devices)
        self.assertLessEqual(devices.count('D1'), 3)
        for device in ('D2', 'D3', 'D4', 'D5'):
            self.assertLessEqual(devices.count(device), 2, devices)
        self.assertEqual(devices[3], 'D1')  # The strongest.
        self.assertEqual(devices[2], 'D3')  # A QUOTE is read close and dry.

    def test_the_answer_format_requires_the_new_fields(self):
        schema = strict_schema(plan_schema('fear', longform.MUSIC_FAMILIES['fear']))
        item = chill_item()
        for chapter in item['chapters']:
            chapter['music'] = {'mood': 'dread', 'brief': 'Low drones', 'energy': 2}
        self.assertNotIn('missing chill_beats', valid(item, schema))
        self.assertFalse([error for error in valid(item, schema) if 'music' in error or 'chill' in error])
        self.assertIn('missing chill_beats', valid(fear_item(), schema))


class WowMomentTests(unittest.TestCase):
    def test_a_good_set_passes_with_only_dip_or_swell_devices(self):
        plan = wow_plan()
        self.assertEqual(plan['chill_check']['hard'], [])
        beats = plan['chill_beats']
        self.assertEqual([(beat['kind'], beat['family'], beat['chapter']) for beat in beats],
                         [('wow', 'scale', 2), ('wow', 'reversal', 5)])
        self.assertEqual([beat['device'] for beat in beats], ['D2', 'D1'])  # The strongest gets D1.

    def test_a_vague_source_is_hard_and_the_same_kind_twice_is_only_a_note(self):
        plan = wow_plan(changed(WOW, 1, source='Studies'))
        self.assertTrue(any('specific, well-established source' in line for line in plan['chill_check']['hard']))
        plan = wow_plan(changed(WOW, 2, kind='scale'))
        self.assertEqual(plan['chill_check']['hard'], [])
        self.assertTrue(any('both scale' in line for line in plan['chill_check']['soft']))

    def test_an_answer_without_the_key_gets_no_beats_and_no_check(self):
        plan = clean_plan(opening_plan_item(), NICHE, 10, wpm=WPM)
        self.assertEqual(plan['chill_beats'], [])
        self.assertNotIn('chill_check', plan)


# ----- write_plan: the retry, the no-repeat gate and the chosen pitch -----------------------------------------------

PITCH = {'topic': 'Emergency funds', 'keyword': 'emergency fund', 'angle': 'The account setting that leaks money',
         'title': 'The one account rule that keeps your fund full', 'thumbnail_text': 'NO CARD',
         'hook_type': 'hidden_cost', 'hook_line': 'A quiet monthly fee eats a slice of your emergency fund.',
         'opening_moment': 'A bank letter on a kitchen table.', 'turn': 'But a budget never touches it.',
         'held_back': 'The leak was the debit card.', 'chills': ['The leak was the debit card.'],
         'music': 'tech_pulse, light', 'outline': ['The leak', 'The rule']}


class WritePlanTests(unittest.TestCase):
    def test_hard_wow_problems_are_sent_back_once(self):
        bad = wow_item(changed(WOW, 2, payoff_line='Is it the card?'))
        engine = Engine(bad, wow_item())
        plan = write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertIn('fix only these in wow_beats: wow moment 2: the payoff line asks a question',
                      engine.asked[1]['prompt'])
        self.assertEqual(plan['chill_check']['hard'], [])
        # Only the soft spacing note is left for the creator (273 s apart, best 150-270).
        self.assertEqual(plan['chill_notes'], ['Wow moments 1 and 2 are about 273 seconds apart (best 150-270).'])
        self.assertEqual(engine.steps, ['plan', 'plan'])

    def test_a_plan_is_never_lost_over_its_beats(self):
        worse = wow_item(changed(changed(WOW, 2, payoff_line='Is it the card?'), 1, source='experts'))
        bad = wow_item(changed(WOW, 2, payoff_line='Is it the card?'))
        engine = Engine(worse, bad)
        plan = write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertEqual(len(plan['chill_check']['hard']), 1)  # The better of the two.
        self.assertTrue(plan['chill_notes'])

    def test_the_no_repeat_gate_blocks_once_and_a_warning_becomes_a_note(self):
        verdicts = iter([{'ok': False, 'verdict': 'block', 'reason': 'An earlier video told this story.'},
                         {'ok': True, 'verdict': 'warn', 'reason': 'Close to an earlier video.'}])
        seen = []

        def gate(plan):
            seen.append(plan['title'])
            return next(verdicts)

        engine = Engine(wow_item(), wow_item())
        plan = write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM, check=gate)
        self.assertEqual(len(seen), 2)
        self.assertIn('An earlier video told this story. Choose a clearly different subject', engine.asked[1]['prompt'])
        self.assertEqual(plan['topic_note'], 'Close to an earlier video.')

    def test_a_broken_gate_counts_as_a_pass(self):
        def gate(plan):
            raise RuntimeError('ledger locked')

        engine = Engine(wow_item())
        with self.assertLogs('longform', 'WARNING'):
            plan = write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM, check=gate)
        self.assertEqual(len(engine.asked), 1)
        self.assertNotIn('topic_note', plan)

    def test_a_chosen_pitch_is_kept_word_for_word(self):
        engine = Engine(wow_item())
        plan = write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM, pitch=PITCH)
        self.assertIn('<chosen_pitch>', engine.asked[0]['prompt'])
        self.assertEqual(plan['title'], PITCH['title'])
        self.assertEqual(plan['thumbnail_text'], 'NO CARD')
        self.assertEqual(plan['opening']['hook_line'], PITCH['hook_line'])
        self.assertEqual(plan['opening']['hook_type'], 'hidden_cost')
        self.assertEqual(plan['pitch']['angle'], PITCH['angle'])

    def test_keep_pitch_refuses_a_clickbait_title_and_a_bad_hook(self):
        plan = wow_plan()
        kept = keep_pitch(plan, {**PITCH, 'title': 'Shocking bank secret', 'hook_line': 'Hello there friends, today'})
        self.assertEqual(kept['title'], plan['title'])
        self.assertEqual(kept['opening']['hook_line'], plan['opening']['hook_line'])

    def test_the_plan_request_carries_the_music_enum_and_the_beats(self):
        engine = Engine(wow_item())
        write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM)
        schema = engine.asked[0]['schema']
        self.assertIn('wow_beats', schema['properties'])
        enum = schema['properties']['chapters']['items']['properties']['music']['properties']['mood']['enum']
        self.assertEqual(enum, ['tech_pulse', 'curious_light'])


# ----- candidate pitches --------------------------------------------------------------------------------------------

def pitch(number: int, **overrides) -> dict:
    angles = ('The account setting that quietly leaks money', 'What inflation does to cash in a drawer',
              'Why a second bank beats a bigger budget', 'How a fee schedule hides inside a statement')
    titles = ('The account rule that keeps your fund full', 'Your savings are shrinking while they sit',
              'Two banks beat one careful budget', 'The fee line nobody reads on a statement')
    kinds = ('hidden_cost', 'misconception', 'contrast', 'specific_question')
    item = {'topic': f'Emergency funds {number}', 'keyword': 'emergency fund', 'angle': angles[number],
            'title': titles[number], 'thumbnail_text': 'no card', 'hook_type': kinds[number],
            'hook_line': 'A quiet monthly fee eats a slice of your emergency fund every year.',
            'opening_moment': 'A bank letter on a kitchen table.', 'turn': 'But a budget never touches it.',
            'held_back': 'The leak was the debit card.',
            'chills': ['The leak was the debit card.', 'It happened again'], 'music': 'tech_pulse, light',
            'outline': ['The leak', 'The rule', 'The fix', 'The end']}
    item.update(overrides)
    return item


class PitchTests(unittest.TestCase):
    def test_clean_pitches_keeps_different_honest_pitches_for_the_judge(self):
        found, problems = clean_pitches({'pitches': [pitch(0), pitch(1), pitch(2)]})
        self.assertEqual(problems, [])
        self.assertEqual([item['hook_type'] for item in found], ['hidden_cost', 'misconception', 'contrast'])
        for item in found:
            self.assertNotIn('n', item)  # The input order never reaches the judge.
            self.assertEqual(item['thumbnail_text'], 'NO CARD')
            self.assertEqual(item['soft_flags'], ['"It happened again" ends on a vague word'])
        try:
            import judge
        except Exception:  # noqa: BLE001 - judge.py is another engineer's work in progress
            return
        hidden = getattr(judge, 'HIDDEN_KEYS', frozenset())
        if hidden:
            self.assertIn('soft_flags', hidden)

    def test_clean_pitches_drops_copies_clickbait_greetings_and_earlier_videos(self):
        entries = [pitch(0), pitch(1, hook_type='hidden_cost'), pitch(2, title='Shocking bank secret revealed'),
                   pitch(3, hook_line='Hello and welcome back to the channel everyone'), pitch(0, hook_type='contrast'),
                   'junk']
        found, problems = clean_pitches({'pitches': entries}, k=5)
        self.assertEqual(len(found), 1)
        self.assertEqual(len(problems), 4)
        self.assertTrue(any('hook_type hidden_cost was already used' in line for line in problems))
        self.assertTrue(any('clickbait' in line for line in problems))
        self.assertTrue(any('greeting' in line for line in problems))
        self.assertTrue(any('same pitch as an earlier one' in line for line in problems))
        made = [{'topic': 'Emergency funds 0', 'title': pitch(0)['title']}]
        found, problems = clean_pitches({'pitches': [pitch(0)]}, made=made)
        self.assertEqual(found, [])
        self.assertIn('an earlier video already covered it', problems[0])
        found, problems = clean_pitches({'pitches': [pitch(0)]},
                                        check=lambda item: {'ok': False, 'reason': 'Told in March.'})
        self.assertEqual(problems, ['pitch 1: Told in March.'])
        self.assertEqual(clean_pitches(None), ([], []))

    def test_an_artist_in_the_music_line_is_dropped(self):
        found, _ = clean_pitches({'pitches': [pitch(0, music='sounds like a famous band')]})
        self.assertEqual(found[0]['music'], '')

    def test_write_pitches_sends_one_pitch_request_and_retries_when_too_few(self):
        engine = Engine({'pitches': [pitch(0), pitch(1, hook_type='hidden_cost')]},
                        {'pitches': [pitch(0), pitch(1), pitch(2)]})
        found = write_pitches(engine, NICHE, 10, [], k=3, now=TODAY, wpm=WPM, avoid=['An angle already tried'],
                              judge_note='The best one had no clear turn.')
        self.assertEqual(len(found), 3)
        self.assertEqual(engine.steps, ['pitch', 'pitch'])
        self.assertEqual(engine.labels, ['Long video pitches'] * 2)
        self.assertIn('An angle already tried', engine.asked[0]['prompt'])
        self.assertIn('<editor_note>', engine.asked[0]['prompt'])
        self.assertIn('hook_type hidden_cost was already used', engine.asked[1]['prompt'])

    def test_write_pitches_raises_only_when_nothing_is_usable(self):
        with self.assertRaises(AIError):
            write_pitches(Engine({'pitches': []}), NICHE, 10, [], now=TODAY, wpm=WPM)
        one = write_pitches(Engine({'pitches': [pitch(0)]}), NICHE, 10, [], now=TODAY, wpm=WPM)
        self.assertEqual(len(one), 1)
        with self.assertRaises(ValueError):
            write_pitches(Engine({}), NICHE, 12, [], now=TODAY)


# ----- napoleon fix 5: one picture per sentence, or a validation error ----------------------------------------------

class PictureTests(unittest.TestCase):
    TEXT = 'It was cold. Dr. Smith came at dawn with the brass key. The door was shut tight.'

    def test_sentence_groups_count_the_writer_sentences(self):
        self.assertEqual(sentence_groups(self.TEXT),
                         [('It was cold. Dr. Smith came at dawn with the brass key.', 2),
                          ('The door was shut tight.', 1)])
        self.assertEqual(sentences(self.TEXT), [line for line, _ in sentence_groups(self.TEXT)])

    def test_picture_rows_match_lines_or_writer_sentences_and_never_guess(self):
        groups = sentence_groups(self.TEXT)
        self.assertEqual(picture_rows(groups, ['a', 'b']), ['a', 'b'])
        self.assertEqual(picture_rows(groups, ['a', 'b', 'c']), ['a', 'c'])
        self.assertIsNone(picture_rows(groups, ['a']))
        self.assertIsNone(picture_rows(groups, ['a', 'b', 'c', 'd']))

    def item(self, count: int) -> dict:
        says = unique(6)
        pictures = [f'a quiet bank office with a ledger, picture {line}' for line in range(count)]
        return {'segments': [segment(' '.join(says[:3]), pictures=pictures),
                             segment(' '.join(says[3:]), pictures=pictures)], 'check_facts': []}

    def test_a_mismatch_is_a_validation_error_unless_lenient(self):
        with self.assertRaisesRegex(ValueError, 'segment 1 has 3 sentences but 2 picture descriptions'):
            clean_chapter(self.item(2), 50, NICHE, pictures=True)
        lenient = clean_chapter(self.item(2), 50, NICHE, pictures=True, strict_pictures=False)
        self.assertEqual([part['pictures'] for part in lenient['segments']], [[], []])
        self.assertEqual(len(lenient['picture_notes']), 2)
        matched = clean_chapter(self.item(3), 50, NICHE, pictures=True)
        self.assertEqual([len(part['pictures']) for part in matched['segments']], [3, 3])
        self.assertNotIn('picture_notes', matched)
        self.assertEqual(clean_chapter(self.item(2), 50, NICHE)['segments'][0]['pictures'][:1],
                         ['a quiet bank office with a ledger, picture 0'])  # No pictures asked: no check.

    def test_write_chapter_sends_a_mismatch_back_then_falls_back_to_footage(self):
        plan = wow_plan([])
        engine = Engine(self.item(2), self.item(3))
        chapter = write_chapter(engine, plan, 2, 50, NICHE, True, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertIn('picture descriptions; give exactly one picture for each sentence', engine.asked[1]['prompt'])
        self.assertNotIn('picture_notes', chapter)
        engine = Engine(self.item(2), self.item(4))
        chapter = write_chapter(engine, plan, 2, 50, NICHE, True, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertEqual([part['pictures'] for part in chapter['segments']], [[], []])
        self.assertTrue(chapter['picture_notes'])

    def test_a_picture_retry_still_names_the_opening_problems(self):
        plan = clean_plan(opening_plan_item(), NICHE, 10, wpm=WPM)
        wrong = chapter_answer(WELCOME)
        for part in wrong['segments']:
            part['pictures'] = ['a tired man reading a bank letter at a kitchen table']
        engine = Engine(wrong, chapter_answer(OPENING_SAYS, pictures=True))
        chapter = write_chapter(engine, plan, 0, said_words(), NICHE, True, wpm=WPM, check=opening_problems)
        retry = engine.asked[1]['prompt']
        self.assertIn('picture descriptions', retry)
        self.assertIn('also fix these:', retry)
        self.assertIn('welcome', retry.lower().split('also fix these:')[1])
        self.assertEqual(chapter['opening_notes'], [])


# ----- chill beats in the chapters ----------------------------------------------------------------------------------

class ChapterChillTests(unittest.TestCase):
    PAYOFF = WOW[1]['payoff_line']

    def says(self, payoff_at_end=True) -> list[str]:
        says = unique(8, start=40)
        first = ' '.join(says[:3]) + (f' {self.PAYOFF}' if payoff_at_end else '')
        return [first, ' '.join(says[3:6]), ' '.join(says[6:])]

    def test_the_chapter_request_names_its_beat_and_the_field(self):
        plan = wow_plan()
        prompt = longform.chapter_prompt(plan, 4, 400, WPM)
        self.assertIn('Wow moment 2 (reversal, the strongest of the video) lands in this chapter.', prompt)
        self.assertIn(f'"{self.PAYOFF}" Mark that segment chill 2.', prompt)
        self.assertIn("- chill: 0 for most segments; N when the segment ends on wow moment N's payoff line.", prompt)
        self.assertNotIn('Wow moment', longform.chapter_prompt(plan, 3, 400, WPM))
        fear = chill_plan()
        body = longform.chapter_prompt(fear, 4, 400, WPM)
        self.assertIn('Chill beat 2 (COLD, the strongest of the video)', body)
        self.assertIn('mark that segment chill -1', body)
        self.assertNotIn('chill -1.', longform.chapter_prompt(fear, 0, 400, WPM))
        self.assertIn('Say it in the present tense', longform.chapter_prompt(fear, 6, 400, WPM))

    def test_a_missing_payoff_is_sent_back_and_where_it_landed_is_kept(self):
        plan = wow_plan()
        missing, landed = self.says(payoff_at_end=False), self.says()
        engine = Engine(chapter_answer(missing), chapter_answer(landed, chills={0: 2}))
        chapter = write_chapter(engine, plan, 4, words_in(landed), NICHE, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertIn("wow moment 2's payoff line is missing", engine.asked[1]['prompt'])
        self.assertEqual(chapter['chills'], [{'n': 2, 'segment': 0, 'line': 3, 'found': True, 'score': 1.0,
                                              'last': True}])
        self.assertEqual(chapter['segments'][0]['chill'], 2)
        self.assertNotIn('chapter_notes', chapter)

    def test_a_payoff_that_is_not_last_is_a_note_not_a_retry(self):
        plan = wow_plan()
        says = self.says(payoff_at_end=False)
        says[0] = f'{self.PAYOFF} ' + says[0]
        engine = Engine(chapter_answer(says))
        chapter = write_chapter(engine, plan, 4, words_in(says), NICHE, wpm=WPM)
        self.assertEqual(len(engine.asked), 1)
        self.assertTrue(any('not the last sentence' in note for note in chapter['chapter_notes']))

    def test_a_marked_segment_stands_in_when_the_words_changed(self):
        plan = wow_plan()
        chapter = written(self.says(payoff_at_end=False))
        chapter['segments'][1]['chill'] = 2
        rows = locate_chills(chapter, plan, 4)
        self.assertEqual(rows[0]['segment'], 1)
        self.assertEqual(rows[0]['line'], 2)
        self.assertFalse(rows[0]['found'])

    def test_chill_marks_lists_every_planned_beat(self):
        plan = wow_plan()
        chapters = [written(unique(4, start=10 * number)) for number in range(7)]
        chapters[4] = written(self.says())
        rows = chill_marks(plan, chapters)
        self.assertEqual([(row['n'], row['chapter'], row['found']) for row in rows], [(1, 2, False), (2, 5, True)])
        self.assertEqual((rows[1]['segment'], rows[1]['line'], rows[1]['device']), (0, 3, 'D1'))
        self.assertIsNone(rows[0]['segment'])

    def test_only_a_valid_chill_mark_is_kept_by_clean_chapter(self):
        says = unique(6)
        item = chapter_answer([' '.join(says[:3]), ' '.join(says[3:])], chills={0: -1, 1: 9})
        chapter = clean_chapter(item, 50, NICHE)
        self.assertEqual(chapter['segments'][0]['chill'], -1)
        self.assertNotIn('chill', chapter['segments'][1])


# ----- repeats ------------------------------------------------------------------------------------------------------

REPEATED = 'Moving the fund to a separate savings account with no card attached stops the impulse spending.'


class RepeatTests(unittest.TestCase):
    def test_the_ledger_sends_a_repeat_of_an_earlier_chapter_back_in_the_one_retry(self):
        plan = wow_plan([])
        ledger = ScriptLedger()
        earlier = unique(6, start=100)
        ledger.add(1, written([' '.join(earlier[:3]) + f' {REPEATED}', ' '.join(earlier[3:])]))
        says = unique(6, start=120)
        repeat = [' '.join(says[:3]), ' '.join(says[3:]) + f' {REPEATED}']
        clean_says = [' '.join(says[:3]), ' '.join(says[3:])]
        engine = Engine(chapter_answer(repeat), chapter_answer(clean_says))
        chapter = write_chapter(engine, plan, 3, words_in(clean_says), NICHE, wpm=WPM, ledger=ledger)
        self.assertEqual(len(engine.asked), 2)
        self.assertIn('repeats chapter 2', engine.asked[1]['prompt'])
        self.assertNotIn('chapter_notes', chapter)
        self.assertEqual(len(ledger.chapters()), 2)
        self.assertEqual(ledger.repeats(), [])

    def test_a_repeat_inside_the_chapter_is_found_and_the_opening_is_never_checked_against_others(self):
        ledger = ScriptLedger()
        says = unique(4, start=200)
        chapter = written([' '.join(says[:2]) + f' {REPEATED}', ' '.join(says[2:]) + f' {REPEATED}'])
        problems = ledger.problems(2, chapter)
        self.assertEqual(len(problems), 1)
        self.assertIn('says again what', problems[0])
        ledger.add(3, chapter)
        self.assertEqual(ledger.others(0), [])
        self.assertEqual([number for number, _ in ledger.others(1)], [3])

    def test_a_repeat_that_survives_the_retry_becomes_a_chapter_note(self):
        plan = wow_plan([])
        ledger = ScriptLedger()
        says = unique(4, start=220)
        repeat = [' '.join(says[:2]) + f' {REPEATED}', ' '.join(says[2:]) + f' {REPEATED}']
        engine = Engine(chapter_answer(repeat))
        chapter = write_chapter(engine, plan, 3, words_in(repeat), NICHE, wpm=WPM, ledger=ledger)
        self.assertEqual(len(engine.asked), 2)
        self.assertTrue(any('says again what' in note for note in chapter['chapter_notes']))

    def test_the_whole_script_check_names_both_chapters(self):
        chapters = [written(unique(4, start=300)), written(unique(3, start=310) + [REPEATED]),
                    written(unique(3, start=320) + [REPEATED])]
        pairs = script_repeats(chapters)
        self.assertEqual([(pair['chapter'], pair['first_chapter']) for pair in pairs], [(3, 2)])
        notes = repeat_notes(pairs)
        self.assertEqual(len(notes), 1)
        self.assertTrue(notes[0].startswith('Chapter 3 repeats chapter 2: "Moving the fund'))
        self.assertEqual(script_repeats([written(unique(4, start=330)), written(unique(4, start=340))]), [])

    def test_fix_repeats_keeps_a_rewrite_only_when_it_repeats_less(self):
        plan = wow_plan([])
        chapters = [written(unique(4, start=400 + 10 * number)) for number in range(7)]
        chapters[3] = written(unique(3, start=480) + [REPEATED])
        chapters[5] = written(unique(3, start=490) + [REPEATED])
        targets = [chapter['words'] for chapter in chapters]
        fixed = unique(4, start=500)
        engine = Engine(chapter_answer([' '.join(fixed[:2]), ' '.join(fixed[2:])]))
        new, notes = fix_repeats(engine, plan, chapters, targets, NICHE, wpm=WPM)
        self.assertEqual(len(engine.asked), 1)
        self.assertEqual(engine.labels, ['Long video chapter 6 rewrite'])
        self.assertEqual(engine.steps, ['chapter'])
        self.assertIn('repeats chapter 4', engine.asked[0]['prompt'])
        self.assertIn('<previous_chapter>', engine.asked[0]['prompt'])
        self.assertEqual(notes, [])
        self.assertTrue(new[5]['rewritten'])
        self.assertIs(new[3], chapters[3])
        still = unique(3, start=510) + [REPEATED]
        engine = Engine(chapter_answer([' '.join(still[:2]), ' '.join(still[2:])]))
        same, notes = fix_repeats(engine, plan, chapters, targets, NICHE, wpm=WPM)
        self.assertIs(same[5], chapters[5])
        self.assertEqual(len(notes), 1)
        engine = Engine({})
        fix_repeats(engine, plan, chapters, targets, NICHE, wpm=WPM, max_rewrites=0)
        self.assertEqual(engine.asked, [])

    def test_rewrite_chapter_never_costs_the_old_chapter(self):
        plan = wow_plan([])
        old = written(unique(4, start=600))
        with self.assertLogs('longform', 'WARNING'):
            self.assertIsNone(rewrite_chapter(Engine(AIError('budget')), plan, 6, old, ['say it once'], 40, NICHE,
                                              wpm=WPM))
        with self.assertLogs('longform', 'WARNING'):
            self.assertIsNone(rewrite_chapter(Engine({'segments': []}), plan, 6, old, ['say it once'], 40, NICHE,
                                              wpm=WPM))
        engine = Engine({})
        self.assertIsNone(rewrite_chapter(engine, plan, 6, old, ['  '], 40, NICHE, wpm=WPM))
        self.assertEqual(engine.asked, [])
        says = unique(4, start=610)
        engine = Engine(chapter_answer([' '.join(says[:2]), ' '.join(says[2:])]))
        new = rewrite_chapter(engine, plan, 6, old, ['say it once'], words_in(says), NICHE, wpm=WPM)
        self.assertEqual(new['rewritten'], ['say it once'])
        self.assertEqual(engine.steps, ['wrapup'])


# ----- the check against earlier videos -----------------------------------------------------------------------------

class HistoryCheckTests(unittest.TestCase):
    def test_a_blocked_script_and_near_copies_are_hard_problems(self):
        calls = []

        def lookup(text, kind, exclude_run=''):
            calls.append((kind, exclude_run))
            return {'ok': False, 'verdict': 'block', 'reason': 'Too close to an earlier video.',
                    'near_copies': [{'sentence': 'The leak was the debit card.'}, 'odd']}

        check = history_check(exclude_run='run-7', lookup=lookup)
        hard, soft = check(written(unique(4)), {}, 40)
        self.assertEqual(calls, [('long', 'run-7')])
        self.assertEqual(hard, ['Too close to an earlier video.',
                                'this sentence repeats an earlier video, rewrite it: "The leak was the debit card."'])
        self.assertEqual(soft, [])

    def test_a_broken_ledger_never_stops_a_chapter(self):
        def lookup(text, kind, exclude_run=''):
            raise OSError('locked')

        with self.assertLogs('longform', 'WARNING'):
            self.assertEqual(history_check(lookup=lookup)(written(unique(4)), {}, 40), ([], []))
        self.assertEqual(history_check(lookup=lambda *args, **kwargs: None)(written(unique(4)), {}, 40), ([], []))

    def test_combine_checks_runs_each_in_order(self):
        def one(chapter, plan, words):
            return ['a'], ['b']

        def two(chapter, plan, words):
            return ['c'], []

        self.assertEqual(combine_checks(one, None, two)({}, {}, 1), (['a', 'c'], ['b']))
        self.assertIsNone(combine_checks(None))

    def test_a_body_chapter_that_copies_an_earlier_video_is_sent_back_once(self):
        plan = wow_plan([])
        verdicts = iter([{'ok': True, 'near_copies': [{'sentence': 'A copied line.'}]}, {'ok': True}])
        check = history_check(lookup=lambda text, kind, exclude_run='': next(verdicts))
        says = unique(6, start=700)
        answer = chapter_answer([' '.join(says[:3]), ' '.join(says[3:])])
        engine = Engine(answer, answer)
        chapter = write_chapter(engine, plan, 2, words_in(says), NICHE, wpm=WPM, check=check)
        self.assertEqual(len(engine.asked), 2)
        self.assertIn('this sentence repeats an earlier video', engine.asked[1]['prompt'])
        self.assertEqual(chapter['chapter_notes'], [])
        self.assertNotIn('opening_notes', chapter)


# ----- candidate openings for the judge -----------------------------------------------------------------------------

class OpeningCandidateTests(unittest.TestCase):
    def test_k_versions_are_written_marked_and_kept_out_of_the_ledger(self):
        plan = clean_plan(opening_plan_item(), NICHE, 10, wpm=WPM)
        ledger = ScriptLedger()
        engine = Engine(chapter_answer(OPENING_SAYS), chapter_answer(WELCOME), chapter_answer(OPENING_SAYS))
        found = opening_candidates(engine, plan, said_words(), NICHE, k=2, wpm=WPM, check=opening_problems,
                                   ledger=ledger, model='claude-fable-5-2')
        self.assertEqual([item['candidate'] for item in found], [1, 2])
        self.assertEqual(engine.steps, ['opening'] * 3)
        self.assertEqual({row['options'].get('model') for row in engine.asked}, {'claude-fable-5-2'})
        self.assertIn('This is version 1 of 2', engine.asked[0]['prompt'])
        self.assertIn('This is version 2 of 2', engine.asked[1]['prompt'])
        # Its 1st version has no contraction and no short sentence: a flag for the tie-break, not a retry.
        self.assertEqual([flag[:24] for flag in found[0]['soft_flags']], ['It reads a little stiff:'])
        first = sum(len(say.split()) for say in OPENING_SAYS[:2])
        self.assertEqual(found[0]['first_payoff'], round(first * 60 / WPM, 1))
        self.assertEqual(ledger.chapters(), [])
        ledger.add(0, found[0])
        self.assertEqual(len(ledger.chapters()), 1)

    def test_a_failed_candidate_is_left_out_and_none_usable_raises(self):
        plan = clean_plan(opening_plan_item(), NICHE, 10, wpm=WPM)
        engine = Engine(AIError('rate limit'), chapter_answer(OPENING_SAYS))
        with self.assertLogs('longform', 'WARNING'):
            found = opening_candidates(engine, plan, said_words(), NICHE, k=2, wpm=WPM)
        self.assertEqual([item['candidate'] for item in found], [1])
        with self.assertRaises(AIError), self.assertLogs('longform', 'WARNING'):
            opening_candidates(Engine(AIError('rate limit')), plan, said_words(), NICHE, k=2, wpm=WPM)

    def test_a_single_version_has_no_variant_note(self):
        self.assertEqual(longform.variant_note(0, 1), '')
        self.assertIn('version 2 of 3', longform.variant_note(1, 3))


# ----- packaging and the fact check ---------------------------------------------------------------------------------

class PackageTests(unittest.TestCase):
    def setUp(self):
        self.plan = wow_plan([])
        self.chapters = [written(unique(4, start=800 + 10 * number)) for number in range(7)]

    def test_candidates_are_honest_and_new(self):
        answer = {'candidates': [
            {'title': 'Your savings shrink while they sit still', 'thumbnail_text': 'cash shrinks',
             'highlight': 'SHRINKS', 'why': 'Loss.'},
            {'title': "You won't believe this bank trick", 'thumbnail_text': 'trick', 'highlight': '', 'why': ''},
            {'title': self.plan['title'], 'thumbnail_text': 'same', 'highlight': '', 'why': ''},
            {'title': 'Two banks beat one careful budget', 'thumbnail_text': 'two banks', 'highlight': 'nothing',
             'why': 'Contrast.'}]}
        engine = Engine(answer)
        found = write_package(engine, self.plan, self.chapters)
        self.assertEqual([item['title'] for item in found],
                         ['Your savings shrink while they sit still', 'Two banks beat one careful budget'])
        self.assertEqual(found[0]['highlight'], 'SHRINKS')
        self.assertEqual(found[1]['highlight'], 'BANKS')
        self.assertIn('<video>', engine.asked[0]['prompt'])
        self.assertNotIn('True crime', engine.asked[0]['system'])

    def test_packaging_never_stops_a_video(self):
        with self.assertLogs('longform', 'WARNING'):
            self.assertEqual(write_package(Engine(AIError('budget')), self.plan, self.chapters), [])
        self.assertEqual(write_package(Engine({'candidates': 'odd'}), self.plan, self.chapters), [])

    def test_a_fear_package_gets_the_fear_rules(self):
        engine = Engine({'candidates': []})
        write_package(engine, chill_plan(), self.chapters)
        self.assertIn('True crime, unsolved cases', engine.asked[0]['system'])

    def test_the_fact_check_sorts_worst_first_and_notes_only_the_bad(self):
        self.chapters[1]['check_facts'] = ['Prices double in twenty-four years at three percent.']
        answer = {'claims': [
            {'chapter': 2, 'claim': 'Prices double in 24 years.', 'verdict': 'supported', 'evidence': 'Rule of 72.',
             'fix': ''},
            {'chapter': 9, 'claim': 'Banks pay 10% on savings.', 'verdict': 'contradicted', 'evidence': 'No.',
             'fix': 'Most pay under 5%.'},
            {'chapter': 3, 'claim': 'A card fee is $5.', 'verdict': 'maybe', 'evidence': '', 'fix': ''},
            {'chapter': 4, 'claim': 'Fees rose in 2020.', 'verdict': 'unsupported', 'evidence': '', 'fix': ''},
            {'claim': ''}, 'odd']}
        engine = Engine(answer)
        rows = fact_check(engine, self.plan, self.chapters)
        self.assertIn('"claim": "Prices double in twenty-four years at three percent."', engine.asked[0]['prompt'])
        self.assertEqual([row['verdict'] for row in rows], ['contradicted', 'unsupported', 'unsure', 'supported'])
        self.assertEqual(rows[0]['chapter'], 0)
        self.assertEqual(fact_notes(rows), [
            'Check the script: "Banks pay 10% on savings." looks contradicted; a true version: Most pay under 5%..',
            'Check chapter 4: "Fees rose in 2020." looks unsupported.'])

    def test_a_fact_check_that_cannot_run_is_empty(self):
        with self.assertLogs('longform', 'WARNING'):
            self.assertEqual(fact_check(Engine(AIError('budget')), self.plan, self.chapters), [])


# ----- napoleon fix 7 -----------------------------------------------------------------------------------------------

class KickerTests(unittest.TestCase):
    def test_the_last_chapter_card_shows_its_number_not_wrap_up(self):
        self.assertEqual(chapter_kicker(7, 7), 'CHAPTER 6')
        self.assertEqual(chapter_kicker(2, 7), 'CHAPTER 1')
        self.assertEqual(chapter_kicker(1, 7), 'CHAPTER 1')
        self.assertNotIn('WRAP', ''.join(chapter_kicker(number, 7) for number in range(1, 8)))


# ----- the functions autopilot calls keep their shape ---------------------------------------------------------------

class ApiTests(unittest.TestCase):
    def test_the_autopilot_entry_points_take_the_new_keywords(self):
        wanted = {write_plan: {'check', 'pitch', 'case_file'}, write_chapter: {'ledger', 'check', 'model'},
                  write_pitches: {'k', 'avoid', 'judge_note', 'check'},
                  opening_candidates: {'k', 'ledger', 'check', 'model'}, fix_repeats: {'max_rewrites', 'check'},
                  write_package: {'k'}, fact_check: {'case_file'}}
        for function, names in wanted.items():
            self.assertTrue(names <= set(inspect.signature(function).parameters), function.__name__)



# ----- no chill beat in the video's last 20 s ------------------------------------------------------------------------

class ChillNotAtTheEndTests(unittest.TestCase):
    '''The Mary Celeste rehearsal's last chill beat landed 1.5 s before the end, in the music's fade-out. The plan and
    the last chapter's request ask for story after it, and a last chapter whose beat is still too close to the end
    is sent back with its one retry (the edit drops a beat that still lands there: test_integration_sound).'''
    LAST = CHILLS[2]['payoff_line']

    def chapter(self, after: int, payoff: str | None = None) -> dict:
        # Eight-word sentences: `after` of them follow the payoff line.
        before, tail = unique(4, start=200), unique(after, start=210)
        segments = [{'lines': before + [payoff or self.LAST]}, {'lines': tail}] if tail else \
            [{'lines': before + [payoff or self.LAST]}]
        return {'segments': segments}

    def test_the_plan_and_the_last_chapter_ask_for_story_after_the_last_beat(self):
        prompt = plan_prompt(FEAR_NICHE, 10, [], TODAY, wpm=WPM, genre='fear')
        self.assertIn("never the video's\n  closing line", prompt)
        self.assertIn(f'at least {longform.CHILL_TAIL_ASK} words of story follow it', prompt)
        plan = chill_plan()
        self.assertIn('It is not the end of the video', longform.chapter_prompt(plan, 6, 400, WPM))
        self.assertNotIn('It is not the end of the video', longform.chapter_prompt(plan, 4, 400, WPM))

    def test_a_last_beat_on_the_closing_line_is_sent_back(self):
        plan = chill_plan()
        retry, _ = longform.chill_problems(self.chapter(0), plan, 6)
        self.assertTrue(any('too close to the end of the video' in line for line in retry), retry)
        retry, _ = longform.chill_problems(self.chapter(5), plan, 6)  # 45 words: about 15 s.
        self.assertTrue(any('(45 words follow it)' in line for line in retry), retry)

    def test_enough_story_after_the_last_beat_passes(self):
        plan = chill_plan()
        retry, _ = longform.chill_problems(self.chapter(8), plan, 6)  # 72 words: past the 20 s guard.
        self.assertFalse(any('too close' in line for line in retry), retry)

    def test_only_the_last_chapter_of_a_fear_video_is_checked(self):
        plan = chill_plan()
        best = CHILLS[1]['payoff_line']
        retry, _ = longform.chill_problems(self.chapter(0, best), plan, 4)  # A body chapter: the story goes on.
        self.assertFalse(any('too close' in line for line in retry), retry)
        wow = wow_plan(changed(WOW, 2, chapter=7))
        self.assertIn(7, [beat['chapter'] for beat in wow['chill_beats']])
        retry, _ = longform.chill_problems(self.chapter(0, WOW[1]['payoff_line']), wow, 6)
        self.assertFalse(any('too close' in line for line in retry), retry)  # The explainer is unchanged.

    def test_the_retry_keeps_the_payoff_and_asks_for_more_after_it(self):
        plan = chill_plan()
        # The ending is about 30 s (85-115 words): the beat lands early in it.
        first = {'segments': [segment(' '.join(unique(5, start=300))),
                              segment(' '.join(unique(5, start=310)) + ' ' + self.LAST, chill=3)], 'check_facts': []}
        fixed = {'segments': [segment(' '.join(unique(3, start=300)) + ' ' + self.LAST, chill=3),
                              segment(' '.join(unique(4, start=320))), segment(' '.join(unique(4, start=330)))],
                 'check_facts': []}
        engine = Engine(first, fixed)
        with patch.object(longform, 'finish_fear_chapter', side_effect=lambda chapter, plan, index: chapter):
            chapter = write_chapter(engine, plan, 6, 100, FEAR_NICHE, wpm=WPM)
        self.assertEqual(len(engine.asked), 2)
        self.assertIn('too close to the end of the video', engine.asked[1]['prompt'])
        self.assertIn(self.LAST, engine.asked[1]['prompt'])
        self.assertEqual(chapter['chills'][0]['segment'], 0)

    def test_the_plan_estimates_the_last_beat_early_in_the_ending(self):
        spans = longform.chapter_spans(10, 7, WPM)
        self.assertEqual(longform.beat_time(7, spans, True), round(spans[-1][1] - 25, 1))
        self.assertEqual(longform.beat_time(7, spans, False), round(spans[-1][1] - 10, 1))  # The explainer as before.


if __name__ == '__main__':
    unittest.main()
