"""The fixes made after the first real long video (Dyatlov Pass) and the review of the tracks' work."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import autopilot
import claude_ai
import imagegen
import longedit
import judge
import longform
import voice
import musicbank
import mixer
import presenter
from tests import test_integration_autopilot as runs
from tests.test_longform_style import NICHE, WPM, plan_with


def body(*says):
    return {'title': 'A chapter', 'segments': [{'lines': list(lines)} for lines in says]}


REPORT = ['The inquest file and the accounts of the searchers record what was found inside the tent on that slope.'] * 6


class SpokenScriptTests(unittest.TestCase):
    def test_every_stock_link_goes_to_one_chapter_at_most(self):
        plan = plan_with()
        links = [longform.stock_link(plan, index) for index in range(len(plan['chapters']))]
        given = [link for link in links if link]
        self.assertEqual(len(given), len(set(given)))
        self.assertEqual((links[0], links[-1]), ('', ''))
        for index in range(1, len(plan['chapters']) - 1):
            prompt = longform.chapter_prompt(plan, index, 200, WPM)
            self.assertEqual(sum(link in prompt for link in longform.STOCK_LINKS), 1 if links[index] else 0)
        for link in longform.STOCK_LINKS[1:]:
            self.assertNotIn(link, longform.SPOKEN_STYLE)

    def test_a_second_stock_link_is_taken_out_with_its_picture(self):
        link = longform.STOCK_LINKS[0]
        first = body([link, 'The stove was cold.'])
        second = {**body(['They went in.', link, 'The beds were made.', f'{link[:-1]}, nobody slept.'], [link]),
                  'chills': [{'n': 2, 'segment': 0, 'line': 2, 'found': True}], 'words': 99}
        second['segments'][0]['pictures'] = ['a', 'b', 'c', 'd']
        out = longform.drop_stock_links([first, second])
        self.assertIs(out[0], first)
        self.assertEqual(out[1]['segments'][0]['lines'], ['They went in.', 'The beds were made.', 'Nobody slept.'])
        self.assertEqual(out[1]['segments'][0]['pictures'], ['a', 'c', 'd'])
        self.assertEqual(out[1]['segments'][1]['lines'], [link])  # Never an empty segment.
        self.assertEqual(out[1]['chills'][0]['line'], 1)
        self.assertEqual(second['segments'][0]['lines'][1], link)  # The caller's chapter is not changed.

    def test_a_report_like_chapter_is_found_and_a_spoken_one_is_not(self):
        self.assertEqual(len(longform.stiff_problems(body(REPORT))), 3)
        spoken = REPORT[:5] + ["So why didn't they go back?"]
        self.assertEqual(longform.stiff_problems(body(spoken)), [])
        self.assertEqual(longform.stiff_problems(body(REPORT[:2])), [])  # Too short to judge.
        self.assertTrue(any('subsequently' in text for text in
                            longform.stiff_problems(body(spoken + ['Subsequently they left.']))))

    def test_the_pitched_ending_reaches_the_last_chapter_and_a_lost_one_is_noted(self):
        for genre in ('fear', 'explainer'):
            plan = dict(plan_with(), genre=genre, pitch={'ending': 'The lighthouse still flashes every night'},
                        pinned_comment='What do you think?')
            last = len(plan['chapters']) - 1
            self.assertIn('"The lighthouse still flashes every night."', longform.chapter_prompt(plan, last, 130, WPM))
            self.assertNotIn('still flashes every night.', longform.chapter_prompt(plan, last - 1, 130, WPM)
                             .split('</video_plan>')[1])
        self.assertEqual(longform.ending_notes(body(['And the lighthouse flashes every night, still.']), plan, last), [])
        self.assertTrue(longform.ending_notes(body(['Nobody knows.']), plan, last))
        self.assertEqual(longform.ending_notes(body(['Nobody knows.']), plan, last - 1), [])

    def test_the_market_brief_reaches_the_plan_request(self):
        class Engine:
            prompt = ''

            def ask_json(self, system, prompt, schema, **options):
                self.prompt = prompt
                raise longform.AIError('stop')

        for write in (longform.write_plan, longform.write_pitches):
            engine = Engine()
            with self.assertRaises(longform.AIError):
                write(engine, NICHE, 10, [], genre='fear', brief='\n<market_brief>{}</market_brief>')
            self.assertTrue(engine.prompt.endswith('<market_brief>{}</market_brief>'))

    def test_the_fact_check_ranks_sources_and_keeps_theories_as_told(self):
        for text in ('self-published', 'Primary records', 'as its proponents state it', '"Cannot'):
            self.assertIn(text, longform.FACT_SYSTEM)


def wrong(part, claim, fix=''):
    return {'part': part, 'chapter': 0, 'claim': claim, 'verdict': 'contradicted', 'evidence': '', 'fix': fix}


class RunTests(unittest.TestCase):
    """The real run path (Claude, voice and renders faked): tests/test_integration_autopilot.run_long."""

    def made(self, *, guard=None, idea=None, **options):
        engine = runs.fear_engine()
        ideas = [runs.FEAR_IDEA] if idea is None else idea
        with patch.object(runs.FakeJudge, 'guard', guard, create=True):
            made = runs.run_long(engine, runs.FakeBank(ideas), **options)
        self.assertEqual(made['run']['status'], 'ready', made['run'].get('error'))
        return engine, made

    def test_no_room_for_the_opening_judge_means_one_opening(self):
        engine, made = self.made(guard=SimpleNamespace(opening_count=lambda: 1, may_retry=lambda step: True,
                                                       ahead=lambda step: 0.0))
        self.assertEqual(engine.labels().count('Long video chapter 1'), 1)
        self.assertFalse([row for row in made['judges'][0].asked if row[0] == 'openings'])
        self.assertTrue(any('skipped the opening' in note and f'${claude_ai.RUN_HARD_CAP:.0f}' in note for note in made['run']['notes']))
        self.assertFalse(any('was not usable' in note for note in made['run']['notes']))
        self.assertTrue(made['run']['facts_checked'])

    def test_the_topic_is_changed_only_when_the_guard_has_room(self):
        for room, topics in ((False, 1), (True, 2)):
            guard = SimpleNamespace(opening_count=lambda: 1, may_retry=lambda step: True, ahead=lambda step: 0.0,
                                    can_restart=lambda room=room: room)
            _, made = self.made(guard=guard, idea=[runs.FEAR_IDEA, runs.IDEA_B],
                                judge_script={'pitches': ['below_bar'], 'cut': ('pitch_retry',)})
            self.assertEqual(len(made['judges']), topics)

    def test_the_package_title_with_the_case_name_is_used_when_the_review_picked_none(self):
        package = [{'title': 'The meal nobody finished', 'thumbnail_text': '', 'highlight': '', 'why': ''},
                   {'title': 'Flannan Isles: the meal nobody finished', 'thumbnail_text': '', 'highlight': '', 'why': ''}]
        _, made = self.made(package=package)
        self.assertEqual(made['run']['shorts'][0]['title'], 'Flannan Isles: the meal nobody finished')

    def test_a_wrong_description_is_corrected_and_what_is_left_is_said_first(self):
        facts = [wrong('description', 'Ten students set out', 'Nine hikers and one older guide set out.')]
        _, made = self.made(facts=facts, plan_extra={'description': 'Ten students set out. Nobody came back.'})
        self.assertNotIn('Ten students', made['run']['shorts'][0]['seo']['description'])
        self.assertIn('Nine hikers and one older guide set out. Nobody came back.', made['kit'])
        self.assertTrue(made['kit'].startswith('READY TO UPLOAD: '))
        _, made = self.made(facts=[wrong('thumbnail', 'FIVE KEEPERS', 'Three keepers')])
        self.assertTrue(made['kit'].startswith('CHECK BEFORE UPLOAD: "FIVE KEEPERS" (the thumbnail words) looks wrong; '
                                               'a true version: Three keepers'), made['kit'][:200])
        self.assertIn('- FIRST: "FIVE KEEPERS"', made['kit'])

    def test_the_market_decision_reaches_the_writer_and_skips_the_scan(self):
        market = {'decision_id': 'd1', 'keyword': 'Flannan Isles', 'angle': 'why', 'avoid_titles': ['x' * 300, 7],
                  'secret': 1}
        _, made = self.made(submit={'market': market, 'trends': False})
        run, options = made['run'], made['record']['plan'][0]
        self.assertIn('<market_brief>', options['brief'])
        self.assertIn('x' * 120, options['brief'])
        self.assertIn('<market_brief>', made['record']['pitches'][0]['brief'])
        self.assertEqual((run['trend_source'], run['youtube_units'], run['hot']), ('market', 0, []))
        self.assertNotIn('avoid_titles', run['market'])  # Competitor titles are not kept with the run.
        self.assertNotIn('secret', run['market'])
        _, made = self.made()
        self.assertNotIn('brief', made['record']['plan'][0])

    def test_burned_in_subtitles_are_not_uploaded_twice(self):
        _, made = self.made()
        self.assertIn('skip captions1.srt', made['kit'])
        _, made = self.made(submit={'subtitles': False})
        self.assertIn('With timing > captions1.srt', made['kit'])


class PackageFixTests(unittest.TestCase):
    PLAN = {'genre': 'fear', 'wiki_title': 'Dyatlov Pass incident', 'title': 'Ten students vanish on Dyatlov Pass',
            'description': 'One tent, cut open.\n\nTen students set out in 1959. What happened?', 'thumbnail_text': 'TEN GONE',
            'thumbnail_ideas': [{'text': 'TEN GONE', 'highlight': 'TEN'}, {'text': '-30 C', 'highlight': ''}],
            'chapters': [{'title': 'Intro'}, {'title': 'Ten students set out'}]}

    def test_each_part_of_the_upload_copy_is_corrected_in_place(self):
        rows = [wrong('description', 'Ten students set out in 1959', 'nine hikers set out in 1959.'),
                wrong('title', 'Ten students vanish', 'Nine hikers never came back from Dyatlov Pass.'),
                wrong('chapter_title', 'Ten students set out', 'Nine hikers set out.'),
                wrong('thumbnail', 'TEN GONE', 'Nine died.')]
        plan, fixed, left = autopilot.fix_package(self.PLAN, rows)
        self.assertEqual((len(fixed), left), (4, []))
        self.assertEqual(plan['description'], 'One tent, cut open.\n\nNine hikers set out in 1959. What happened?')
        self.assertEqual(plan['title'], 'Nine hikers never came back from Dyatlov Pass')
        self.assertEqual(plan['chapters'][1]['title'], 'Nine hikers set out')
        self.assertEqual(plan['thumbnail_text'], '-30 C')
        self.assertIn('Ten students', self.PLAN['description'])  # The caller's plan is not changed.

    def test_what_has_no_safe_fix_is_left_for_the_creator(self):
        rows = [wrong('title', 'Ten students vanish'), wrong('description', 'The yeti did it', 'No.'),
                {'part': 'script', 'claim': 'x', 'verdict': 'contradicted'}, dict(wrong('title', 'y'), verdict='unsure')]
        plan, fixed, left = autopilot.fix_package(self.PLAN, rows)
        self.assertEqual((fixed, left), ([], rows[:2]))
        self.assertEqual(plan, self.PLAN)
        plan, fixed, _ = autopilot.fix_package(self.PLAN, rows[:1], ['The night at Dyatlov Pass nobody can settle'])
        self.assertEqual(plan['title'], 'The night at Dyatlov Pass nobody can settle')


class ServiceTests(unittest.TestCase):
    def service(self, **options):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        service = autopilot.AutopilotService(Path(folder), engine_factory=lambda: None, youtube_factory=lambda: None,
                                             pexels_factory=lambda: None, **options)
        self.addCleanup(service.close)
        return service

    def test_the_app_gets_its_music_bank_and_a_broken_one_never_stops_it(self):
        bank = object()
        with patch.object(musicbank, 'for_app', return_value=bank) as asked:
            self.assertIs(self.service().music_bank, bank)
            self.assertEqual(asked.call_count, 1)
        with patch.object(musicbank, 'for_app', side_effect=OSError('disk')), self.assertLogs('autopilot', 'WARNING'):
            self.assertIsNone(self.service().music_bank)
        self.assertIsNone(self.service().music_bank)  # Any other folder has no bank.

    def test_a_beds_loop_point_is_kept_and_a_made_bed_is_not_the_banks(self):
        def picked(source):
            return SimpleNamespace(pick=lambda *a, **k: {'cues': [{'source': source, 'mix_path': 'a.wav', 'loop_point': 4.5,
                                                                    'chapters': [1]}]})
        with patch.object(autopilot, 'bed_for_mood', return_value=Path('made.wav')):
            for source, label in (('bank', 'bank'), ('synth', 'synth')):
                beds, name, _ = self.service(music_bank=picked(source))._music_beds({'id': 'r', 'notes': []}, {}, ['calm', 'dark'], {})
                self.assertEqual(beds, [(Path('a.wav'), 4.5), Path('made.wav')])
                self.assertEqual(name, label)

    def test_a_posted_videos_id_is_kept_when_it_is_one(self):
        service = self.service()
        service.runs['r'] = {'id': 'r', 'status': 'ready', 'shorts': [{'index': 1, 'status': 'ready'}]}
        with patch.object(service, '_save'):
            service.mark_posted('r', 1, True, 'not an id')
            self.assertNotIn('video_id', service.runs['r']['shorts'][0])
            service.mark_posted('r', 1, True, 'abcdefghi-_')
        self.assertEqual(service.runs['r']['shorts'][0]['video_id'], 'abcdefghi-_')


class JudgeViewTests(unittest.TestCase):
    def test_the_pitch_judge_sees_the_chill_lines_it_scores(self):
        shown = judge.render_candidate({'title': 'T', 'chills': ['The door was locked.']}, 'pitch')
        self.assertIn('chill_beats', shown)
        self.assertIn('The door was locked.', shown)
        chapter = {'segments': [{'say': 'A line.'}], 'chills': [{'n': 1, 'line': 0}]}
        self.assertNotIn('chill', judge.render_candidate(chapter, 'chapter'))
        self.assertNotIn('chill', judge.render_candidate({'text': 'x', 'chills': ['y']}, 'opening'))


class PauseTests(unittest.TestCase):
    def test_the_pauses_follow_the_story_and_vary(self):
        short, long = 'The door was open.', 'Inside they found the coat still hanging on its hook by the stove.'
        self.assertGreater(longform.fear_pause(short, long, 'tension'), 1)
        self.assertLess(longform.fear_pause(long, long), 0.4)
        self.assertGreaterEqual(longform.fear_pause(long, long, last=True), 0.55)
        calm = {longform.fear_pause(f'Line number {n} of the story went on and on.', long) for n in range(12)}
        self.assertGreater(len(calm), 6)
        self.assertEqual(longform.fear_pause(short, long), longform.fear_pause(short, long))


class SpokenFormTests(unittest.TestCase):
    def test_dates_years_and_acronyms_are_spelled_out_for_the_voice(self):
        for text, said in (('In 1959 they left.', 'nineteen fifty-nine'), ('By 1905 it was gone.', 'nineteen oh five'),
                           ('In the 1880s.', 'eighteen eighties'), ('In 2019 he spoke.', 'twenty nineteen'),
                           ('On 2 February 1959.', 'second')):
            self.assertIn(said, voice.spoken_form(text).lower().replace('-', ' ').replace('fifty nine', 'fifty-nine'))
        self.assertIn('1,959', voice.spoken_form('They paid $1,959 for 1,959 tins.'))  # An amount is not a year.

    def test_short_consecutive_sentences_are_read_in_one_go(self):
        lines = ['They tried the door.', 'It was locked.', 'From the inside.', 'So they waited for the boat to come back.']
        groups = voice.line_groups(lines, [0.3, 0.3, 0.3])
        self.assertEqual([number for group in groups for number in group], [0, 1, 2, 3])
        self.assertLessEqual(max(map(len, groups)), voice.GROUP_LINES)
        self.assertGreater(max(map(len, groups)), 1)


class Sights:
    """A clip checker that scores every text -12, except the ones given."""

    def __init__(self, **scores):
        self.scores = {key.replace('_', ' '): value for key, value in scores.items()}

    def logits(self, pictures, texts):
        return np.asarray([[self.scores.get(text, -12.0) for text in texts] for _ in pictures])


def grey(level):
    return np.full((90, 160, 3), level, np.uint8)


class StockSenseTests(unittest.TestCase):
    """A stock clip must not contradict its sentence (the first real video: a ski resort, headlights, lamps)."""

    def row(self, line, picture, genre='fear', era='1959', region='Northern Urals'):
        chapter = {'segments': [{'lines': [line], 'pictures': [picture]}]}
        return mixer._sentences(chapter, era, True, genre, region)[0]

    def test_only_natural_scenes_of_past_or_fear_stories_are_checked_for_modern_things(self):
        self.assertTrue(self.row('It snowed.', 'a bare snowy slope')['wild'])
        self.assertFalse(self.row('They drove.', 'a car on a forest road at night')['wild'])
        self.assertFalse(self.row('It snowed.', 'a bare snowy slope', 'explainer', '')['wild'])
        self.assertFalse(self.row('He sat.', 'a man at a kitchen table')['wild'])

    def test_a_modern_thing_a_black_frame_people_and_alpine_peaks_are_turned_down(self):
        slope = self.row('The slope.', 'a bare snowy mountain slope')
        empty = self.row('Nobody was there.', 'an empty snowy field', region='')
        frames = [grey(60)] * 3
        check = mixer.contradiction
        self.assertEqual(check(Sights(a_low_rounded_snowy_hill=-3.0), slope, grey(60), frames), '')
        self.assertIn('modern', check(Sights(a_road_with_cars=-3.0), slope, grey(60), frames))
        self.assertIn('modern', check(Sights(street_lamps=-9.0), slope, grey(60), frames))
        self.assertEqual(check(Sights(street_lamps=-9.0, an_empty_snowy_slope=-6.0, a_low_rounded_snowy_hill=-3.0),
                               slope, grey(60), frames), '')
        self.assertIn('black', check(Sights(), slope, grey(60), [grey(60), grey(5)]))
        self.assertIn('people', check(Sights(people_walking_in_the_landscape=-5.0), empty, grey(60), frames))
        self.assertEqual(check(Sights(), empty, grey(60), frames), '')
        self.assertIn('alpine', check(Sights(jagged_rocky_alpine_mountain_peaks=-6.0), slope, grey(60), frames))

    def test_the_clip_is_refused_after_its_frames_were_checked(self):
        class Matcher(Sights):
            def judge(self, description, frames, tags=''):
                return {'fits': True}
        clip, sentence = {'id': 1, 'about': ''}, {**self.row('The slope.', 'a bare snowy slope', region=''), 'twins': None}
        library = SimpleNamespace(download=lambda clip: 'clip.mp4')
        with patch.object(mixer, 'frames_from', lambda *args: [grey(60)] * 4):
            self.assertIsNotNone(mixer._try_clip(library, Matcher(), sentence, clip, b''))
            self.assertIsNone(mixer._try_clip(library, Matcher(street_lamps=-3.0), sentence, clip, b''))


class PictureStateTests(unittest.TestCase):
    def test_the_state_a_sentence_gives_a_thing_is_in_its_picture(self):
        state = imagegen.match_state
        tent = 'a canvas tent on a bare slope'
        self.assertEqual(state('The tent had collapsed under the snow.', tent), f'{tent}, the tent collapsed')
        self.assertEqual(state('They found the tent empty.', tent), f'{tent}, empty, with nobody there')
        for line in ('The tent had not collapsed.', 'Had the tent collapsed?', 'The tent stood on the slope.',
                     'His nerves had collapsed.'):
            self.assertEqual(state(line, tent), tent, line)
        self.assertEqual(state('The tent had collapsed.', 'a collapsed tent'), 'a collapsed tent')


class TwinTests(unittest.TestCase):
    """No near-duplicate paintings in one video."""

    @staticmethod
    def scene(seed):
        noise = np.random.default_rng(seed).integers(0, 255, (6, 8, 3), np.uint8)
        return Image.fromarray(noise).resize((320, 240), Image.Resampling.BICUBIC)

    class Painter:
        def __init__(self, rounds):
            self.rounds, self.calls = list(rounds), []

        def paint(self, prompts, *, seeds, on_picture, **options):
            self.calls.append((list(prompts), list(seeds)))
            for index, picture in enumerate(self.rounds.pop(0)):
                on_picture(index, picture)

    class Fits:
        def logits(self, pictures, texts):
            return np.full((len(pictures), len(texts)), 5.0)

    def test_a_near_duplicate_is_painted_once_more(self):
        first, other = self.scene(1), self.scene(2)
        copy = Image.fromarray(np.clip(np.asarray(first).astype(int) + 3, 0, 255).astype(np.uint8))
        self.assertTrue(imagegen.twin_of(imagegen.picture_print(first), imagegen.picture_print(copy)))
        self.assertFalse(imagegen.twin_of(imagegen.picture_print(first), imagegen.picture_print(other)))
        painter, kept, seen = self.Painter([[first, copy], [other]]), {}, []
        reports = imagegen.paint_sentences(painter, ['a pine forest', 'a dark forest'], matcher=self.Fits(),
                                           keep=kept.__setitem__, seen=seen)
        self.assertEqual([len(call[0]) for call in painter.calls], [2, 1])
        self.assertIs(kept[1], other)
        self.assertEqual([row['twin'] for row in reports], [False, True])
        self.assertEqual(len(seen), 2)
        self.assertIn('looked like an earlier one', imagegen.sentence_note(reports, 3))
        self.assertNotIn('did not show', imagegen.sentence_note(reports, 3))

    def test_a_second_near_duplicate_is_kept_and_a_later_chapter_is_compared_too(self):
        first = self.scene(1)
        kept, seen = {}, [imagegen.picture_print(first)]
        painter = self.Painter([[first], [first]])
        imagegen.paint_sentences(painter, ['a pine forest'], matcher=self.Fits(), keep=kept.__setitem__, seen=seen)
        self.assertEqual(len(painter.calls), 2)
        self.assertIs(kept[0], first)

    def test_a_picture_stands_in_for_one_other_sentence_at_most(self):
        shown = [self.scene(n) for n in range(4)]

        class Matcher:
            def logits(self, pictures, texts):  # Only the first picture shows anything: it would fit every line.
                return np.asarray([[5.0 if picture is shown[0] else -12.0] * len(texts) for picture in pictures])
        kept = {}
        reports = imagegen.paint_sentences(self.Painter([shown, shown[1:]]), ['a forest', 'a tent', 'a river', 'a stove'],
                                           matcher=Matcher(), keep=kept.__setitem__)
        self.assertEqual(sum(row['reused'] is not None for row in reports), 1)
        self.assertEqual(len(kept), 2)


class HoldTests(unittest.TestCase):
    def picture(self, start, end, file='a.png', **more):
        return {'start': start, 'end': end, 'kind': 'picture', 'file': file, 'move': 1, 'corner': True, 'line': 0, **more}

    def test_no_picture_is_held_much_longer_than_eight_seconds(self):
        shots = [self.picture(0.0, 5.0), self.picture(5.0, 24.0, 'b.png'), self.picture(24.0, 32.5, 'c.png')]
        capped = presenter.cap_holds(shots)
        self.assertEqual([row['kind'] for row in capped], ['picture', 'picture', 'presenter', 'picture', 'picture'])
        self.assertTrue(all(row['end'] - row['start'] <= 9.0 for row in capped))
        self.assertEqual([row['end'] for row in capped[:-1]], [row['start'] for row in capped[1:]])
        self.assertEqual(shots[1]['end'], 24.0)  # The input is unchanged.

    def test_one_picture_under_two_sentences_is_one_hold(self):
        capped = presenter.cap_holds([self.picture(0.0, 7.0), self.picture(7.0, 14.0)])
        self.assertEqual([row['kind'] for row in capped], ['picture', 'presenter'])

    def test_no_cut_falls_in_a_chill_beat(self):
        capped = presenter.cap_holds([self.picture(0.0, 14.0)], [(5.0, 11.0)])
        self.assertEqual([row['start'] for row in capped], [0.0, 11.0])

    def test_the_end_and_the_cold_open_never_show_the_host(self):
        end = presenter.cap_holds([self.picture(0.0, 5.0), self.picture(5.0, 10.0, 'b.png'),
                                   self.picture(10.0, 22.0, 'b.png', corner=False, tail=True)])
        self.assertEqual([row['file'] for row in end], ['a.png', 'b.png', 'a.png', 'b.png'])
        opening = presenter.cap_holds([self.picture(0.0, 14.0, corner=False)])
        self.assertEqual([row.get('tight', False) for row in opening], [False, True])
        self.assertEqual(autopilot.painted_run(opening), 1)  # A closer look is the same picture.

    def test_a_closer_look_can_be_filmed(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'p.png'
            cv2.imwrite(str(file), np.random.default_rng(1).integers(0, 255, (768, 1344, 3), np.uint8))
            wide, tight = presenter.Still(str(file), 0, 4.0), presenter.Still(str(file), 0, 4.0, tight=True)
            self.assertEqual(wide.frame(1.0).shape, tight.frame(1.0).shape)


class LabelAndCueTests(unittest.TestCase):
    def plan(self, texts, segments):
        said = [{'start': 1.0 + 4.0 * n, 'segment': owner, 'text': text}
                for n, (text, owner) in enumerate(zip(texts, segments))]
        spans = [{'index': owner, 'start': min(row['start'] for row in said if row['segment'] == owner)}
                 for owner in sorted(set(segments))]
        for one, two in zip(spans, spans[1:] + [None]):
            one['end'] = two['start'] if two else 40.0
        return {'card': 0.0, 'duration': 40.0, 'segments': spans, 'said': said}

    def test_a_label_waits_for_the_sentence_that_says_it(self):
        plan = self.plan(['No telegram came.', 'On 20 February the families asked for a search.', 'It began.'], [0, 0, 1])
        row = longedit.fear_captions(plan, [{'caption': '20 February 1959'}, {}])[0]
        self.assertAlmostEqual(row['start'], 5.1)
        self.assertGreater(row['end'] - row['start'], 4.0)
        # Said by the next segment's first sentence: a sentence early was the fault of the first real video.
        plan = self.plan(['The door was shut.', 'Mikhail Sharavin dug at the canvas.', 'It began.'], [0, 1, 1])
        self.assertAlmostEqual(longedit.fear_captions(plan, [{'caption': 'Mikhail Sharavin'}, {}])[0]['start'], 5.1)

    def test_a_label_nobody_says_keeps_its_place_and_two_never_overlap(self):
        plan = self.plan(['The door was shut.', 'It was cold in 1959.', 'Igor Dyatlov led them.'], [0, 0, 1])
        self.assertAlmostEqual(longedit.fear_captions(plan, [{'caption': 'Archive photo'}, {}])[0]['start'], 1.4)
        first, second = longedit.fear_captions(plan, [{'caption': '1959'}, {'caption': 'Igor Dyatlov'}])
        self.assertLessEqual(first['end'], second['start'] - 0.19)

    def words(self, *rows):
        return [{'word': word, 'start': start, 'end': end, 'line': line} for word, start, end, line in rows]

    def test_a_cue_too_short_to_read_joins_its_neighbour(self):
        cues = longedit.subtitle_cues(self.words(('They', 0.0, 0.3, 0), ('waited.', 0.3, 0.9, 0), ('No.', 1.1, 1.4, 1)))
        self.assertEqual([cue['text'] for cue in cues], ['They waited. No.'])
        long = [(f'word{n}xx', n * 0.4, n * 0.4 + 0.4, 0) for n in range(6)]
        cues = longedit.subtitle_cues(self.words(*long, ('end.', 2.4, 2.7, 0)))
        self.assertTrue(all(len(cue['text']) <= longedit.SUBTITLE_CHARS for cue in cues))
        self.assertTrue(all(cue['end'] - cue['start'] >= longedit.CUE_SHORTEST - 1e-6 for cue in cues))
        self.assertEqual(' '.join(cue['text'] for cue in cues).split()[-1], 'end.')

    def test_a_lone_short_cue_stays_long_enough(self):
        cues = longedit.subtitle_cues(self.words(('No.', 0.0, 0.3, 0), ('Then', 2.0, 2.4, 1), ('it', 2.4, 3.0, 1)))
        self.assertAlmostEqual(cues[0]['end'], 0.6)
