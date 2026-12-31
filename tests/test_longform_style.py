"""The STYLE fixes after the first real long video (Dyatlov Pass, 2026-12-21).

Natural YouTuber narration for every genre, pitch endings the judge can score, no repeats across chapters written
at the same time, chill beats 150-270 s apart, the upload copy in the fact check, the case name in the title, the
plan's say_as list for the voice and a shorter plan answer. Every engine here is a fake: no Claude request.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from claude_ai import strict_schema  # noqa: E402
import judge  # noqa: E402
import longform  # noqa: E402
import scriptwriter  # noqa: E402
from test_longform_fear import NICHE, WPM, scored_item  # noqa: E402

TODAY = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)


class Recorder:
    name = 'claude'

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask_json(self, system, prompt, schema, **options):
        self.asked.append({'system': system, 'prompt': prompt, 'schema': schema, 'options': options})
        return self.answers[min(len(self.asked), len(self.answers)) - 1]


def plan_with(chapters=None, **overrides) -> dict:
    """The fear fixture plan (10 minutes, 7 chapters) with its chill beats moved to these chapters."""
    item = scored_item(**overrides)
    for beat, chapter in zip(item['chill_beats'], chapters or ()):
        beat['chapter'] = chapter
    return longform.clean_plan(item, NICHE, 10, wpm=WPM, genre='fear')


class SpokenStyleTests(unittest.TestCase):
    def test_every_writer_is_told_to_talk_to_the_viewer_with_examples(self):
        for system in (longform.CHAPTER_SYSTEM, longform.FEAR_CHAPTER_SYSTEM):
            self.assertIn(longform.SPOKEN_STYLE, system)
        for phrase in ('"you"', 'contractions', 'names the thing ("Except the stove was still cold."', 'Stock links', '"..."',
                       'Stiff: "The station log and the inquest record what was found, but not why."',
                       'never an invented line of dialogue'):
            self.assertIn(phrase, longform.SPOKEN_STYLE)
        self.assertNotIn('"here\'s the thing"', longform.CHAPTER_SYSTEM)  # No longer a banned phrase.
        self.assertIn('like a YouTuber', longform.FEAR_PLAN_SYSTEM.replace('\n', ' ').replace('good YouTuber', 'like a YouTuber'))
        self.assertNotIn('calm, grave narrator', longform.FEAR_CHAPTER_SYSTEM)
        for system in (scriptwriter.SYSTEM, scriptwriter.SYSTEM_FEAR):
            self.assertIn('Spoken:', system)
            self.assertIn('"..."', system)
        self.assertNotIn('third person, a calm outside narrator', scriptwriter.SYSTEM_FEAR)

    def test_the_safety_lines_stay(self):
        # Talking to the viewer never puts the viewer in a real person's place, and the examples never trip the
        # free checks (stall words, hype, victim point of view).
        self.assertIn('never put the viewer in a real person\'s place', longform.FEAR_CHAPTER_SYSTEM)
        examples = ' '.join(line.split('Spoken: ', 1)[1] for line in longform.SPOKEN_STYLE.splitlines() if 'Spoken: ' in line)
        import fearcheck
        self.assertEqual(fearcheck.narration_flags(examples), ([], []))
        self.assertIsNone(longform.STALL.search(examples))

    def test_the_judge_rewards_natural_spoken_delivery(self):
        for genre in judge.GENRES:
            for stage in ('script', 'chapter'):
                keys = {c.key: c for c in judge.rubric(genre, stage).criteria}
                self.assertIn('voice', keys, f'{genre} {stage}')
                self.assertIn('documentary voice-over', keys['voice'].anchors[0])
                self.assertIn('contractions', keys['voice'].anchors[2])
            restraint = {c.key: c for c in judge.rubric(genre, 'opening').criteria}['restraint']
            self.assertIn('"you"', restraint.anchors[2])
            self.assertNotIn('dry documentary voice', restraint.anchors[2])
        self.assertIn('the way a YouTuber talks to viewers', judge.FEAR_CHANNEL_RULES.replace('\n', ' '))


class PitchEndingTests(unittest.TestCase):
    def test_the_pitch_asks_for_an_ending_the_rubric_scores_well(self):
        anchors = {c.key: c.anchors for c in judge.rubric('fear', 'pitch').criteria}['ending']
        self.assertIn('the debate remains open', anchors[0])
        self.assertIn('pays off the opening question', anchors[2])
        prompt = longform.pitch_prompt(NICHE, 10, [], TODAY, genre='fear')
        self.assertIn('- ending: the video\'s last beat', prompt)
        self.assertIn('Never "the debate remains open"', prompt)
        self.assertIn('ending', longform.pitch_schema('fear')['properties']['pitches']['items']['properties'])
        self.assertIn('ending', longform.PITCH_FIELDS)
        self.assertIn('ending', judge.PITCH_ORDER)  # The judge sees it.

    def test_a_vague_ending_is_a_tie_break_flag_and_the_plan_keeps_the_ending(self):
        pitch = {'topic': 'The Flannan Isles keepers', 'keyword': 'Flannan Isles', 'angle': 'The relief crew',
                 'title': 'The Flannan Isles keepers who left one coat behind', 'thumbnail_text': '3 KEEPERS',
                 'hook_type': 'cold_moment', 'hook_line': 'The relief boat reached Eilean Mor just after noon.',
                 'ending': 'The debate remains open to this day.', 'chills': ['One coat still hung on its hook.']}
        found, _ = longform.clean_pitches({'pitches': [pitch]}, 'fear')
        self.assertIn('its ending is a mood, not a checkable fact', found[0]['soft_flags'])
        good = dict(pitch, ending='The lighthouse still flashes every night, automatic since 1971.')
        found, _ = longform.clean_pitches({'pitches': [good]}, 'fear')
        self.assertEqual(found[0]['ending'], good['ending'])
        self.assertFalse([flag for flag in found[0]['soft_flags'] if 'ending' in flag])
        self.assertIn('close the last chapter on its ending', longform.pitch_block(found[0], 'fear'))
        no_name = dict(good, title='Three keepers lit the lamp and were never seen again')
        found, _ = longform.clean_pitches({'pitches': [no_name]}, 'fear')
        self.assertIn('its title does not say "Flannan Isles"', found[0]['soft_flags'])


class ChillSpacingTests(unittest.TestCase):
    def test_the_dyatlov_layout_is_placed_inside_its_chapters(self):
        # Chapters 1, 5 and 6 of a 10-minute story: the first real video's beats landed 338 s and 118 s apart.
        # The longer ending leaves less room for each chapter, so 5 and 6 no longer fit: the beat is moved in code.
        plan = longform.repair_spacing(plan_with([1, 5, 6]), 10, WPM)
        self.assertEqual(plan['chill_check']['hard'], [])
        self.assertTrue(any('was moved from chapter' in note for note in plan['chill_check']['soft']))
        times = [beat['time'] for beat in plan['chill_beats']]
        gaps = [two - one for one, two in zip(times, times[1:])]
        self.assertTrue(all(150 - 0.5 <= gap <= longform.CHILL_TOO_FAR for gap in gaps), gaps)

    def test_beats_too_close_or_too_far_are_sent_back_with_a_layout_that_fits(self):
        close = plan_with([1, 2, 7])['chill_check']['hard']
        self.assertTrue(any('only about' in line and 'at least 150' in line and 'a layout that fits' in line
                            for line in close), close)
        far = plan_with([1, 6, 7], best_chapter=6)['chill_check']['hard']
        self.assertTrue(any('chill beats 1 and 2 (chapters 1 and 6)' in line and 'at most 300' in line
                            for line in far), far)
        # Spacing alone never costs a second plan request (the $2 cap has no room for it): the beats are moved.
        engine = Recorder(scored_item(chill_beats=[dict(beat, chapter=chapter) for beat, chapter in
                                                   zip(scored_item()['chill_beats'], (1, 2, 7))]), scored_item())
        plan = longform.write_plan(engine, NICHE, 10, [], now=TODAY, wpm=WPM, genre='fear')
        self.assertEqual(len(engine.asked), 1)
        self.assertEqual(plan['chill_check']['hard'], [])
        chapters = [beat['chapter'] for beat in plan['chill_beats']]
        times = [beat['time'] for beat in plan['chill_beats']]
        self.assertTrue(all(149.5 <= two - one <= longform.CHILL_TOO_FAR for one, two in zip(times, times[1:])), times)
        self.assertIn(plan['best_chapter'], chapters)
        self.assertEqual([beat['chapter'] for beat in plan['chill_beats'] if beat['strongest']], [plan['best_chapter']])
        self.assertIn(f'it lands in chapter {chapters[1]}', plan['duties'][2])
        self.assertTrue(any('was moved from chapter 2' in note for note in plan['chill_notes']))

    def test_the_layout_fits_every_length_and_the_prompt_shows_the_clock(self):
        for minutes in longform.MINUTES:
            count = longform.BODY_CHAPTERS[minutes] + 2
            for wpm in (148, 155, 160, 180):
                chapters, best = longform.chill_layout(minutes, count, wpm)
                self.assertEqual(len(chapters), longform.chill_count(minutes, 'fear'))
                self.assertEqual(chapters[0], 1)
                self.assertIn(chapters[-1], (count - 1, count))
                self.assertIn(best, chapters[1:])
                times, _ = longform.place_beats(chapters, longform.chapter_spans(minutes, count, wpm), longform.CHILL_GAP)
                self.assertTrue(all(150 - 0.5 <= two - one <= 270 + 0.5 for one, two in zip(times, times[1:])))
        prompt = longform.plan_prompt(NICHE, 10, [], TODAY, wpm=148, genre='fear')
        self.assertIn('Chapter clock (estimated): 1 0:00-1:55, 2 1:55-3:21', prompt)
        self.assertIn('never under 150 and never over\n  300', prompt)
        self.assertIn('A layout that fits: chapters 1, 4 and 6, with best_chapter 4.', prompt)

    def test_a_body_chapter_is_told_how_far_in_its_beat_lands(self):
        plan = plan_with()
        self.assertEqual(len(plan['chill_clock']), len(plan['chapters']))
        lines = ' '.join(longform.chill_lines(plan, 4))
        self.assertRegex(lines, r'Land it about \d+ words into this chapter')
        self.assertNotIn('Land it about', ' '.join(longform.chill_lines(plan, 0)))


class RepeatTests(unittest.TestCase):
    def test_each_chapter_knows_what_came_before_and_who_was_introduced(self):
        item = scored_item()
        item['chapters'][3]['beats'] = ['Joseph Moore searched the tower.', 'The clock had stopped.']
        plan = longform.clean_plan(item, NICHE, 10, wpm=WPM, genre='fear')
        self.assertEqual(longform.first_named(plan), {'Donald MacArthur': 1, 'Joseph Moore': 4})
        words = longform.chapter_words(10, len(plan['chapters']), wpm=WPM)
        prompt = longform.chapter_prompt(plan, 4, words[4], WPM)
        self.assertIn('Chapters 1-4 come before this one', prompt)
        self.assertIn('("The search") covers: Joseph Moore searched the tower. The clock had stopped. Start after it.', prompt)
        self.assertIn('Already introduced earlier: Donald MacArthur, Joseph Moore.', prompt)
        self.assertNotIn('come before this one', longform.chapter_prompt(plan, 1, words[1], WPM))
        self.assertEqual(longform.earlier_lines(plan, 0), [])


class PackageAndFactTests(unittest.TestCase):
    def chapters(self, plan):
        return [{'title': chapter['title'], 'segments': [{'lines': ['Flannan Isles keepers vanished in December 1900.']}],
                 'check_facts': []} for chapter in plan['chapters']]

    def test_the_case_name_comes_from_the_wikipedia_title_or_the_keyword(self):
        self.assertEqual(longform.case_name({'wiki_title': 'Dyatlov Pass incident'}), 'Dyatlov Pass')
        self.assertEqual(longform.case_name({'wiki_title': 'Murder of Julia Wallace'}), 'Julia Wallace')
        self.assertEqual(longform.case_name({'keyword': 'dyatlov pass incident'}), '')  # Never guessed at.
        for wiki, name in (('Jack the Ripper', 'Jack the Ripper'), ('Flight 19', 'Flight 19'), ('Mary Celeste', 'Mary Celeste'),
                           ('Lead masks case', 'Lead masks'), ('Axeman of New Orleans', 'Axeman of New Orleans')):
            self.assertEqual(longform.case_name({'wiki_title': wiki}), name)
        self.assertEqual(longform.case_name({'keyword': 'what happened to elisa lam',
                                             'topic': 'The death of Elisa Lam at the Cecil Hotel'}), 'Elisa Lam')
        self.assertEqual(longform.case_name({'keyword': 'lost lighthouse keepers',
                                             'topic': 'Lost lighthouse keepers of the Flannan Isles'}), '')
        # Only a Wikipedia title makes the name a must: a name read from the keyword never throws titles away.
        plan = dict(plan_with(), keyword='elisa lam', topic='The death of Elisa Lam')
        answer = {'candidates': [{'title': 'The hotel elevator that never closed its doors', 'thumbnail_text': '',
                                  'highlight': '', 'why': ''}]}
        self.assertEqual(len(longform.write_package(Recorder(answer), plan, self.chapters(plan))), 1)
        self.assertTrue(longform.has_case_name("What happened at Dyatlov's pass", 'Dyatlov Pass'))
        self.assertFalse(longform.has_case_name('The tent on Kholat Syakhl was cut from inside', 'Dyatlov Pass'))

    def test_a_fear_package_keeps_the_case_name_in_every_title(self):
        plan = dict(plan_with(), wiki_title='Flannan Isles Lighthouse')
        prompt = longform.package_prompt(plan, self.chapters(plan))
        self.assertIn('it says "Flannan Isles"', prompt)
        answer = {'candidates': [
            {'title': 'The lighthouse where three keepers vanished', 'thumbnail_text': 'DEC 1900', 'highlight': '',
             'why': ''},
            {'title': 'The Flannan Isles keepers and the coat left behind', 'thumbnail_text': 'DEC 1900',
             'highlight': '', 'why': ''}]}
        found = longform.write_package(Recorder(answer), plan, self.chapters(plan))
        self.assertEqual([row['title'] for row in found], ['The Flannan Isles keepers and the coat left behind'])

    def test_the_fact_check_covers_the_upload_copy(self):
        plan = dict(plan_with(), description='Ten students set out.\nWhat happened?')
        chapters = self.chapters(plan)
        answer = {'claims': [
            {'part': 'description', 'chapter': 3, 'claim': 'Ten students set out.', 'verdict': 'contradicted',
             'evidence': 'One was an instructor.', 'fix': 'Nine hikers set out.'},
            {'part': 'chapter_title', 'chapter': 2, 'claim': 'Three men on a rock', 'verdict': 'supported',
             'evidence': '', 'fix': ''},
            {'part': 'odd', 'chapter': 2, 'claim': 'The keepers vanished in 1900.', 'verdict': 'unsupported',
             'evidence': '', 'fix': ''}]}
        engine = Recorder(answer)
        rows = longform.fact_check(engine, plan, chapters)
        prompt = engine.asked[0]['prompt']
        self.assertIn('<package>', prompt)
        package = json.loads(prompt.split('<package>\n')[1].split('\n</package>')[0])
        self.assertEqual(package['title'], plan['title'])
        self.assertEqual(package['description'], plan['description'])
        self.assertEqual(package['chapter_titles'], [chapter['title'] for chapter in plan['chapters']])
        self.assertIn('3 KEEPERS', package['thumbnail_texts'])
        self.assertIn('upload copy', engine.asked[0]['system'])
        self.assertEqual(engine.asked[0]['schema']['properties']['claims']['items']['properties']['part']['enum'],
                         list(longform.FACT_PARTS))
        self.assertEqual([(row['part'], row['chapter']) for row in rows], [('description', 0), ('script', 2),
                                                                           ('chapter_title', 0)])
        self.assertEqual(longform.fact_notes(rows), [
            'Check the description: "Ten students set out." looks contradicted; a true version: Nine hikers set out..',
            'Check chapter 2: "The keepers vanished in 1900." looks unsupported.'])
        # A plan title naming a case says it; the description's facts are exact.
        prompt = longform.plan_prompt(NICHE, 10, [], TODAY, wpm=WPM, genre='fear')
        self.assertIn('"Dyatlov Pass", "Flannan Isles", "Mary Celeste"), the title says it', prompt.replace('\n  ', ' '))
        self.assertIn('never\n  "ten students"', prompt)


class SayAsAndCompactTests(unittest.TestCase):
    def test_the_plan_returns_say_as_for_the_voice(self):
        say = [{'name': 'Kolmogorova', 'say': 'Kolmo-gorova'}, {'name': 'Eilean Mor', 'say': 'Ellan Moor'},
               {'name': 'kolmogorova', 'say': 'again'}, {'name': 'Zolotaryov', 'say': 'zolotaryov'},
               {'name': 'Ivdel', 'say': 'ˈiːvdɛl'}, {'name': '', 'say': 'x'}, 'odd']
        plan = longform.clean_plan(scored_item(say_as=say), NICHE, 10, wpm=WPM, genre='fear')
        self.assertEqual(plan['say_as'], [{'name': 'Kolmogorova', 'say': 'Kolmo-gorova'},
                                          {'name': 'Eilean Mor', 'say': 'Ellan Moor'}])
        self.assertEqual(longform.clean_plan(scored_item(), NICHE, 10, wpm=WPM, genre='fear')['say_as'], [])
        for genre in ('fear', 'explainer'):
            schema = strict_schema(longform.plan_schema(genre))
            self.assertIn('say_as', schema['required'])
            prompt = longform.plan_prompt(NICHE, 10, [], TODAY, wpm=WPM, genre=genre)
            self.assertIn('- say_as: at most 8 names', prompt)
            self.assertTrue(prompt.endswith(longform.COMPACT_NOTE))
        try:
            import voice
        except Exception:  # noqa: BLE001 - the voice is another track's module
            return
        self.assertEqual(voice.plan_say_as(plan), {'Kolmogorova': 'Kolmo-gorova', 'Eilean Mor': 'Ellan Moor'})

    def test_the_fear_plan_answer_leaves_out_what_code_works_out(self):
        schema = longform.plan_schema('fear')
        self.assertNotIn('thumbnail_text', schema['properties'])
        self.assertNotIn('sensitive', schema['properties']['more_ideas']['items']['properties'])
        beat = schema['properties']['chill_beats']['items']['properties']
        self.assertNotIn('n', beat)
        self.assertNotIn('strongest', beat)
        plan = longform.clean_plan({**scored_item(), 'thumbnail_text': ''}, NICHE, 10, wpm=WPM, genre='fear')
        self.assertEqual(plan['thumbnail_text'], plan['thumbnail_ideas'][0]['text'])
        self.assertTrue(all(idea['sensitive'] for idea in plan['more_ideas']))
        self.assertEqual([beat['n'] for beat in plan['chill_beats']], [1, 2, 3])
        self.assertEqual(sum(beat['strongest'] for beat in plan['chill_beats']), 1)


if __name__ == '__main__':
    unittest.main()
