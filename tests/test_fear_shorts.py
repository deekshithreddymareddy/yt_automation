"""Fear shorts (fear build plan, stage S3): the story prompt, the honesty checks and a quiet edit.

Everything here is local: a fake Claude engine and a fake encoder, no network, no GPU.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fearcheck  # noqa: E402
from footage import PALETTES, gradient  # noqa: E402
from genre import FEAR_MOODS, MOOD_FALLBACK  # noqa: E402
import scriptwriter  # noqa: E402
import shortmaker  # noqa: E402

NICHE = 'ghost stories'
TODAY = datetime(2026, 9, 14, tzinfo=timezone.utc)
LINES = [
    'Just after midnight on 15 December 1900, a passing ship saw no light on the Flannan Isles.',
    'Records show the lighthouse had three keepers, and its lamp was lit every night.',
    'On 26 December, a relief boat arrived, and nobody came down to meet it.',
    'The gate was shut, and the beds inside were unmade.',
    'Two oilskin coats were gone. One still hung by the door.',
    'The kitchen clock had stopped, and a chair lay on its side.',
    'Investigators found no trace of the three men, only the empty landing.',
    'And just after midnight, the light on the Flannan Isles stayed dark.',
]
VISUALS = ['ship lights night sea', 'lighthouse storm', 'small boat rough sea', NICHE, 'oilskin coat hook',
           'old clock dark room', 'bloody rocks shore', 'lighthouse dark night']


def fear_item(**changes) -> dict:
    item = {'topic': 'The Flannan Isles keepers', 'why_now': 'Lighthouse mysteries rise in autumn.',
            'keyword': 'Flannan Isles mystery', 'title': 'The Flannan Isles keepers who vanished in 1900',
            'hook_text': 'Flannan Isles, December 1900',
            'lines': [{'say': say, 'visual': visual} for say, visual in zip(LINES, VISUALS)],
            'description': 'In December 1900 three keepers vanished from the Flannan Isles lighthouse. '
                           'This retelling follows the records of the search.',
            'hashtags': ['#Shorts', 'lighthouse', 'unsolvedmystery'],
            'tags': ['Flannan Isles', 'lighthouse mystery', 'Scottish history'],
            'pinned_comment': 'Which detail can you not explain?', 'check_facts': ['15 December 1900', '3 keepers'],
            'predicted': 7, 'resolution': 'unsolved', 'era': 'December 1900', 'region': 'Flannan Isles, Scotland',
            'people': [], 'mood': 'dread'}
    item.update(changes)
    return item


def with_line(index: int, say: str) -> list[dict]:
    lines = [{'say': text, 'visual': 'lighthouse storm'} for text in LINES]
    lines[index] = {'say': say, 'visual': 'lighthouse storm'}
    return lines


class Recorder:
    """A Claude engine that hands out answers in order and records every request."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask_json(self, system, prompt, schema, **options):
        self.asked.append({'system': system, 'prompt': prompt, 'schema': schema, 'options': options})
        return self.answers[min(len(self.asked), len(self.answers)) - 1]


EFFECTS = {category: [Path(f'fx/{category}_{n}.wav') for n in (1, 2)]
           for category in ('whoosh', 'riser', 'impact', 'pop', 'ding', 'boom', 'swell')}


def narration(lines: list[str], seconds: float = 4.0) -> dict:
    timed, words, cursor = [], [], 0.0
    for index, text in enumerate(lines):
        parts = text.split()
        step = seconds / len(parts)
        for number, word in enumerate(parts):
            words.append({'word': word, 'start': cursor + number * step, 'end': cursor + (number + 1) * step - 0.02,
                          'line': index})
        timed.append({'index': index, 'text': text, 'start': cursor, 'end': cursor + seconds})
        cursor += seconds + 0.2
    return {'file': 'voice1.wav', 'duration': cursor, 'lines': timed, 'words': words}


class PromptTests(unittest.TestCase):
    def test_the_fear_prompt_tells_a_story_with_its_source(self):
        prompt = scriptwriter.build_prompt(NICHE, 2, [], 40, TODAY, genre='fear')
        for rule in ('where the story comes from', '"police said"', '"the story goes"', '"locals say"',
                     'Line 1: inside the strangest moment', 'with a time and place', '2-4 concrete, checkable facts',
                     "echo line 1's words", 'Never "follow for more"', 'a year or month', 'people:',
                     'resolution: "solved", "unsolved" or "legend"', 'check_facts: every date, name, place'):
            self.assertIn(rule, prompt)
        self.assertNotIn('call to follow', prompt)
        self.assertNotIn('common mistakes', prompt)  # The explainer's evergreen wording.
        for rule in ('"the story goes"', '"police said"', 'Violence is implied', 'imagine being a real victim',
                     'never says "follow for more"', 'silhouettes, hands or from behind'):
            self.assertIn(rule.lower(), scriptwriter.SYSTEM_FEAR.lower())

    def test_trends_and_earlier_videos_stay_data(self):
        hot = [{'title': 'The lighthouse nobody left', 'channel': 'Night Files', 'views_per_day': 5000, 'age_days': 3}]
        prompt = scriptwriter.build_prompt(NICHE, 1, hot, 40, TODAY, ['Mary Celeste | The ship found empty'], 'fear')
        self.assertIn('<trending_videos>', prompt)
        self.assertIn('The lighthouse nobody left', prompt)
        self.assertIn('<already_made>', prompt)
        self.assertIn('never copy', scriptwriter.SYSTEM_FEAR)

    def test_explainer_prompt_is_the_default(self):
        plain = scriptwriter.build_prompt('personal finance', 3, [], 40, TODAY)
        self.assertEqual(plain, scriptwriter.build_prompt('personal finance', 3, [], 40, TODAY, genre='explainer'))
        self.assertEqual(plain, scriptwriter.build_prompt('personal finance', 3, [], 40, TODAY, genre='bogus'))
        self.assertNotEqual(plain, scriptwriter.build_prompt('personal finance', 3, [], 40, TODAY, genre='fear'))

    def test_fear_schema_has_fear_moods_and_the_record_fields(self):
        short = scriptwriter.SCHEMA_FEAR['properties']['shorts']['items']['properties']
        self.assertEqual(short['mood']['enum'], list(FEAR_MOODS))
        self.assertEqual(short['resolution']['enum'], ['solved', 'unsolved', 'legend'])
        for field in ('era', 'region', 'people', 'lines', 'title', 'hook_text', 'pinned_comment', 'check_facts'):
            self.assertIn(field, short)
        self.assertNotIn('disclaimer', short)
        self.assertIn('suspect_never_charged', short['people']['items']['properties']['role']['enum'])
        # The explainer schema keeps its own moods.
        self.assertEqual(scriptwriter.SCHEMA['properties']['shorts']['items']['properties']['mood']['enum'],
                         list(scriptwriter.MOODS))


class WriteTests(unittest.TestCase):
    def test_a_fake_engine_fear_short(self):
        engine = Recorder({'shorts': [fear_item(mood='mysterious')]})
        shorts = scriptwriter.write_shorts(engine, NICHE, 1, [], now=TODAY, genre='fear')
        self.assertEqual(len(engine.asked), 1)
        asked = engine.asked[0]
        self.assertIs(asked['system'], scriptwriter.SYSTEM_FEAR)
        self.assertIs(asked['schema'], scriptwriter.SCHEMA_FEAR)
        self.assertEqual(asked['options']['label'], 'Autopilot scripts')
        short = shorts[0]
        self.assertEqual((short['genre'], short['resolution'], short['mood']), ('fear', 'unsolved', 'dread'))
        self.assertEqual((short['era'], short['region']), ('December 1900', 'Flannan Isles, Scotland'))
        self.assertEqual(short['disclaimer'], scriptwriter.FEAR_DISCLAIMER['record'])
        self.assertIn('not the real people or places', short['disclaimer'])
        visuals = [line['visual'] for line in short['lines']]
        self.assertEqual(visuals[3], scriptwriter.FEAR_VISUALS[3])  # The niche is never a search.
        self.assertIn(visuals[6], scriptwriter.FEAR_VISUALS)  # "bloody rocks" is replaced.
        self.assertEqual(visuals[1], 'lighthouse storm')
        self.assertEqual(short['script'], ' '.join(LINES))

        # The same short through the editor: no pop on the hook, no whoosh on cuts, no ding at the end.
        voiced = narration([line['say'] for line in short['lines']])
        scenes = [{'start': line['start'], 'duration': 4.2, 'lines': [line['index']]} for line in voiced['lines']]
        events = shortmaker.plan_effects(scenes, voiced['lines'], EFFECTS, short['mood'])
        categories = [event['category'] for event in events]
        self.assertFalse({'pop', 'ding', 'whoosh'} & set(categories), categories)
        self.assertEqual(categories, ['swell', 'boom'])

    def test_a_legend_gets_the_legend_disclaimer(self):
        lines = with_line(1, 'Locals say the keepers still walk the gallery on stormy nights, the story goes.')
        short = scriptwriter.clean_short(fear_item(resolution='legend', lines=lines,
                                                   title='The Flannan Isles lighthouse legend of 1900'), NICHE,
                                         genre='fear')
        self.assertEqual(short['disclaimer'], scriptwriter.FEAR_DISCLAIMER['legend'])

    def test_a_broken_short_is_sent_back_once_with_the_reasons(self):
        bad = fear_item(lines=with_line(5, 'Blood covered the kitchen floor.'))
        engine = Recorder({'shorts': [bad]}, {'shorts': [fear_item()]})
        shorts = scriptwriter.write_shorts(engine, NICHE, 1, [], now=TODAY, genre='fear')
        self.assertEqual(len(shorts), 1)
        self.assertEqual(len(engine.asked), 2)
        note = engine.asked[1]['prompt']
        self.assertIn('Your previous answer could not be used', note)
        self.assertIn('violence is implied', note)

    def test_hard_problems_block_a_fear_short(self):
        suspect = [{'name': 'Thomas Marshall', 'role': 'suspect_never_charged', 'living': 'unknown'}]
        cases = [
            ('gore', {'lines': with_line(5, 'Blood covered the kitchen floor.')}, 'violence is implied'),
            ('hype', {'lines': with_line(4, 'What they found next was terrifying.')}, 'no hype words'),
            ('call to action', {'lines': with_line(7, 'Follow for more stories like this one.')}, 'pinned_comment'),
            ('subscribe', {'lines': with_line(7, 'Subscribe and the light stays on.')}, 'pinned_comment'),
            ('viewer as victim', {'lines': with_line(4, "Imagine you're the keeper alone on that rock.")},
             "real person's place"),
            ('fake solution', {'lines': with_line(6, 'The truth was finally clear: a wave took them.')},
             'invented answer'),
            ('no source', {'lines': with_line(1, 'The lighthouse had three keepers, and its lamp burned every night.')},
             'where the story comes from'),
            ('no date', {'lines': [{'say': text.replace(' on 15 December 1900', '').replace('On 26 December, a', 'A'),
                                    'visual': 'lighthouse storm'} for text in LINES]}, 'year or month'),
            ('living suspect', {'people': suspect,
                                'lines': with_line(5, 'Police questioned Thomas Marshall about the empty tower.')},
             'never charged'),
            ('legend as fact', {'resolution': 'legend', 'title': 'The Flannan Isles lighthouse legend of 1900',
                                'lines': with_line(5, 'The ghost of a keeper walks the tower every night.')},
             'tell a legend as a legend'),
            ('shouted title', {'title': 'REAL GHOST of the Flannan Isles lighthouse'}, 'supernatural as fact'),
            ('hook question', {'hook_text': 'Where did they go?'}, 'never on a fear thumbnail'),
            ('hook name', {'people': [{'name': 'James Ducat', 'role': 'historical', 'living': 'no'}],
                           'hook_text': 'James Ducat, December 1900'}, 'real person\'s name'),
            ('gory description', {'description': 'A grisly case from 1900, told from the records.'}, 'description'),
            ('gory tag', {'tags': ['Flannan Isles', 'gruesome mystery']}, 'tag'),
            ('unsupported claim', {'title': 'The Flannan Isles case was solved in 1900'}, 'says the case was solved'),
        ]
        for name, change, expected in cases:
            with self.subTest(name):
                with self.assertRaises(ValueError) as caught:
                    scriptwriter.clean_short(fear_item(**change), NICHE, genre='fear')
                self.assertIn(expected, str(caught.exception))

    def test_allowed_fear_wording_passes(self):
        cases = [
            ('a body of water', with_line(4, 'A body of water surrounded them on every side.')),
            ('cause of death in one plain line', with_line(5, 'The inquest later found the men had drowned.')),
            ('blood type', with_line(4, 'Nobody ever checked a blood type or a fingerprint.')),
            ('a "you" that only places the viewer', with_line(4, 'You can still see the landing from the boat.')),
        ]
        for name, lines in cases:
            with self.subTest(name):
                short = scriptwriter.clean_short(fear_item(lines=lines), NICHE, genre='fear')
                self.assertEqual(short['genre'], 'fear')

    def test_explainer_shorts_never_get_fear_checks(self):
        item = fear_item(lines=with_line(4, 'Follow for more money habits that work.'), mood='mysterious')
        short = scriptwriter.clean_short(item, 'personal finance')
        self.assertNotIn('genre', short)
        self.assertEqual(short['mood'], 'mysterious')
        self.assertEqual(short['lines'][0]['visual'], 'lighthouse storm')

    def test_people_are_cleaned(self):
        people = [{'name': ' James  Ducat ', 'role': 'historical', 'living': 'NO'},
                  {'name': 'Someone', 'role': 'wizard', 'living': 'maybe'}, {'name': ''}, 'text']
        self.assertEqual(scriptwriter.clean_people(people),
                         [{'name': 'James Ducat', 'role': 'historical', 'living': 'no'},
                          {'name': 'Someone', 'role': 'historical', 'living': 'unknown'}])


class VisualTests(unittest.TestCase):
    def test_fear_searches_are_places_and_objects(self):
        cases = [
            (NICHE, scriptwriter.FEAR_VISUALS[0]),
            ('', scriptwriter.FEAR_VISUALS[0]),
            ('bloody knife floor', scriptwriter.FEAR_VISUALS[0]),
            ('little girl window', scriptwriter.FEAR_VISUALS[0]),
            ('crime scene tape', scriptwriter.FEAR_VISUALS[0]),
            ('dead body river', scriptwriter.FEAR_VISUALS[0]),
            ('woman screaming dark', scriptwriter.FEAR_VISUALS[0]),
            ('woman walking night', 'woman walking night silhouette'),
            ('man silhouette doorway', 'man silhouette doorway'),
            ('hands holding lantern', 'hands holding lantern'),
            ('foggy forest road night', 'foggy forest road night'),
            ('dead leaves forest night', 'dead leaves forest night'),
        ]
        for visual, expected in cases:
            with self.subTest(visual):
                self.assertEqual(scriptwriter.fear_visual(visual, NICHE, 0), expected)
        self.assertEqual(scriptwriter.fear_visual(NICHE, NICHE, 10), scriptwriter.FEAR_VISUALS[1])


class EditTests(unittest.TestCase):
    scenes = [{'start': 0.0, 'duration': 3.0}, {'start': 3.0, 'duration': 2.5}, {'start': 5.5, 'duration': 4.0}]
    lines = [{'start': 0.0}, {'start': 3.1}, {'start': 5.6}]

    def categories(self, mood, effects=EFFECTS, genre=None, lines=None, scenes=None):
        events = shortmaker.plan_effects(scenes or self.scenes, lines or self.lines, effects, mood, genre)
        return [event['category'] for event in events]

    def test_fear_shorts_have_no_pop_whoosh_or_ding(self):
        for mood in FEAR_MOODS:
            with self.subTest(mood):
                self.assertEqual(self.categories(mood), ['swell', 'boom'])
        self.assertEqual(self.categories('mysterious', genre='fear'), ['swell', 'boom'])
        older = {key: value for key, value in EFFECTS.items() if key not in ('boom', 'swell')}
        self.assertEqual(self.categories('dread', older), ['impact'])  # Before sounds.py has the fear effects.
        self.assertEqual(self.categories('dread', lines=self.lines[:2], scenes=self.scenes[:2]), [])
        self.assertEqual(self.categories('dread', {}), [])

    def test_the_hit_lands_on_the_last_line_with_the_swell_before_it(self):
        events = shortmaker.plan_effects(self.scenes, self.lines, EFFECTS, 'dread')
        self.assertEqual([(event['category'], event['time']) for event in events], [('swell', 3.6), ('boom', 5.6)])

    def test_explainer_effects_are_untouched(self):
        self.assertEqual(self.categories('chill'), ['pop', 'whoosh', 'whoosh', 'ding'])
        self.assertEqual(self.categories('dread', genre='explainer'), ['pop', 'whoosh', 'whoosh', 'ding'])

    def test_fear_grade_and_palette(self):
        _, chain = shortmaker.scene_input(1, {'duration': 3.0}, {'file': 'clips/1.mp4', 'duration': 9}, 'dread')
        self.assertIn(shortmaker.FEAR_GRADE, chain)
        self.assertNotIn('saturation=1.1', chain)
        options, _ = shortmaker.scene_input(0, {'duration': 3.0}, None, 'dread')
        self.assertIn(shortmaker.palette_mood('dread'), PALETTES)
        self.assertEqual(options[-1], gradient(0, shortmaker.palette_mood('dread'), 3.0))
        self.assertNotEqual(options[-1], gradient(0, 'chill', 3.0))
        _, plain = shortmaker.scene_input(1, {'duration': 3.0}, {'file': 'clips/1.mp4', 'duration': 9}, 'chill')
        self.assertIn('eq=saturation=1.1:contrast=1.04:brightness=-0.04', plain)

    def test_music_falls_back_until_the_fear_beds_exist(self):
        beds = {'chill': Path('chill.wav'), 'mysterious': Path('mysterious.wav'), 'dramatic': Path('dramatic.wav')}
        self.assertEqual(shortmaker.music_for(beds, 'dread', 'A title'), Path('mysterious.wav'))
        self.assertEqual(shortmaker.music_for(beds, 'suspense'), Path(MOOD_FALLBACK['suspense'] + '.wav'))
        self.assertEqual(shortmaker.music_for(beds, 'chill'), Path('chill.wav'))
        self.assertIsNone(shortmaker.music_for(beds, 'upbeat'))
        variants = {**beds, **{f'dread-{n}': Path(f'dread-{n}.wav') for n in (1, 2, 3)}}
        titles = ('Flannan Isles', 'Mary Celeste', 'Dyatlov', 'Roanoke', 'Oakville Blobs')
        picks = {shortmaker.music_for(variants, 'dread', title) for title in titles}
        self.assertTrue(picks <= {Path(f'dread-{n}.wav') for n in (1, 2, 3)})
        self.assertGreater(len(picks), 1)
        self.assertEqual(shortmaker.music_for(variants, 'dread', 'Roanoke'),
                         shortmaker.music_for(variants, 'dread', 'Roanoke'))
        self.assertEqual(shortmaker.music_for({'eerie': [Path('e1.wav'), Path('e2.wav')]}, 'eerie', 'a'),
                         Path('e2.wav'))

    def test_the_fear_hook_fades_in_without_the_bounce(self):
        with tempfile.TemporaryDirectory() as folder:
            voiced = narration(LINES[:2])
            path = Path(folder) / 'c.ass'
            shortmaker.write_captions(path, voiced['words'], 'Flannan Isles, 1900', 2.0, centered=False, calm=True)
            hook = next(line for line in path.read_text(encoding='utf-8').splitlines() if ',Hook,' in line)
            self.assertIn(r'\fad(', hook)
            self.assertNotIn(r'\fscx106', hook)
            shortmaker.write_captions(path, voiced['words'], 'Stop this', 2.0, centered=False)
            hook = next(line for line in path.read_text(encoding='utf-8').splitlines() if ',Hook,' in line)
            self.assertIn(r'\fscx106', hook)

    def test_a_whole_fear_short_through_a_fake_encoder(self):
        commands = []

        def encode(command, tail, *, cwd, **options):
            commands.append(command)
            (Path(cwd) / 'short.mp4').write_bytes(b'video')
            return {'encoder': 'fake'}

        voiced = narration(LINES)
        scenes = [{'start': line['start'], 'duration': 4.2, 'lines': [line['index']]} for line in voiced['lines']]
        clips = [{'file': f'clips/{n}.mp4', 'duration': 9} for n in range(len(scenes) - 1)] + [None]
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(shortmaker, 'encode_video', encode), \
                patch.object(shortmaker, 'executable', lambda name: name), \
                patch.object(shortmaker, 'check_render', lambda path, duration: {'duration': duration}):
            output = Path(folder) / 'short1.mp4'
            report = shortmaker.make_short(narration=voiced, scenes=scenes, clips=clips, hook='Flannan Isles, 1900',
                                           mood='dread', music=Path('bed.wav'), effects=EFFECTS, output=output)
            captions = output.with_suffix('.ass').read_text(encoding='utf-8')
        categories = [event['category'] for event in report['effects']]
        self.assertFalse({'pop', 'ding', 'whoosh'} & set(categories), categories)
        self.assertEqual(categories, ['swell', 'boom'])
        command = ' '.join(commands[0])
        self.assertNotIn('pop_', command)
        self.assertNotIn('ding_', command)
        self.assertIn(shortmaker.FEAR_GRADE, command)
        self.assertNotIn(r'\fscx106', captions)


class GradesRunInFFmpeg(unittest.TestCase):
    """Every grade string really runs through FFmpeg: 'colorbalance=...:ms=0.02' (an option FFmpeg does not have)
    once failed every fear short at render. Only ever checks strings; renders a few tiny frames on the CPU."""

    @staticmethod
    def run_filter(source: Path, chain: str, *, graph: bool = False) -> None:
        import subprocess
        from local_runtime import executable
        option = ['-filter_complex', chain, '-map', '[out]'] if graph else ['-vf', chain]
        done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                               '-i', str(source), *option, '-frames:v', '2', '-f', 'null', '-'],
                              capture_output=True, text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if done.returncode:
            raise AssertionError(f'FFmpeg rejected {chain!r}: {done.stderr.strip()[-400:]}')

    def grades(self) -> dict:
        import longedit
        found = {}
        for module in (shortmaker, longedit):
            for name in dir(module):
                value = getattr(module, name)
                if 'GRADE' in name and isinstance(value, str) and '=' in value:
                    found[f'{module.__name__}.{name}'] = value
        for archival in (False, True):
            for painted in (False, True):
                found[f'longedit.fear_grade({archival}, {painted})'] = longedit.fear_grade(archival, painted)
        return found

    def test_every_grade_string_is_valid_ffmpeg(self):
        import subprocess
        from local_runtime import executable
        grades = self.grades()
        for name in ('shortmaker.FEAR_GRADE', 'longedit.FEAR_GRADE', 'longedit.FEAR_GRADE_PAINTED'):
            self.assertIn(name, grades)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'tiny.mp4'
            subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'lavfi',
                            '-i', 'testsrc2=s=160x90:r=30:d=0.2', '-pix_fmt', 'yuv420p', str(source)], check=True,
                           capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            for name, grade in grades.items():
                with self.subTest(name):
                    self.run_filter(source, f'format=yuv420p,{grade}')
            # The shot chains exactly as shortmaker builds them (fear and explainer), grade included.
            for mood in ('dread', 'chill'):
                with self.subTest(mood):
                    _, chain = shortmaker.scene_input(0, {'duration': 0.1}, {'file': str(source), 'duration': 0.2},
                                                      mood)
                    self.run_filter(source, chain.replace('[s0]', '[out]'), graph=True)

    def test_an_invalid_option_is_caught(self):
        with tempfile.TemporaryDirectory() as folder:
            import subprocess
            from local_runtime import executable
            source = Path(folder) / 'tiny.mp4'
            subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'lavfi',
                            '-i', 'testsrc2=s=160x90:r=30:d=0.2', '-pix_fmt', 'yuv420p', str(source)], check=True,
                           capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            with self.assertRaises(AssertionError):
                self.run_filter(source, 'colorbalance=bs=0.06:ms=0.02')

if __name__ == '__main__':
    unittest.main()
