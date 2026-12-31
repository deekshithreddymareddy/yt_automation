"""The edit style, the cut planner and the camera moves (youtuber/editstyle.py, cutplan.py, moves.py). Offline, CPU, seconds.

The planner is tried on the first real video's own lines and timings (youtuber/data/dyatlov_cuts.json)."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from youtuber import cutplan, editstyle, moves

ROOT = Path(__file__).resolve().parent.parent
VIDEO = json.loads((ROOT / 'youtuber' / 'data' / 'dyatlov_cuts.json').read_text(encoding='utf-8'))
for _chapter in VIDEO['chapters']:
    _chapter['words'] = [dict(zip(('word', 'start', 'end', 'line'), row)) for row in _chapter['words']]


def plan_video(seed='test', genre='unsolved_mystery', quiet=True, extras=None):
    """Every chapter's cuts, and all of them in video seconds."""
    style, state, chapters, whole = editstyle.load(genre), cutplan.new_state(), [], []
    for number, row in enumerate(VIDEO['chapters'], 1):
        cuts = cutplan.cut_plan(row['lines'], row['words'], row['owners'], row['segments'], card=row['card'],
                                duration=row['duration'], style=style, seed=seed, beats=row['moments'], first=number == 1,
                                number=number, offset=row['offset'], turn=VIDEO['turn_start'] if number == 1 else None,
                                sources=row['sources'], quiet=row['quiet'] if quiet else None, tail=row['tail'], state=state,
                                extras=extras)
        chapters.append(cuts)
        for cut in cuts:
            source = row['sources'][cut['line']]
            whole.append({**cut, 'start': cut['start'] + row['offset'], 'end': cut['end'] + row['offset'],
                          'source': 'ai_still' if source == 'host' and cut['part'] else source})
    return style, chapters, whole


STARTS = [row['offset'] + row['card'] + line['start'] for row in VIDEO['chapters'] for line in row['lines']]


class StyleTest(unittest.TestCase):
    def test_every_genre_resolves_with_ranges_low_to_high(self):
        genres = json.loads((ROOT / 'youtuber' / 'genres.json').read_text(encoding='utf-8'))
        keys = list(genres.get('genres', genres))
        keys = [key for key in keys if not key.startswith('_')] + ['fear', 'explainer']

        def walk(node, path=''):
            if isinstance(node, dict):
                for key, value in node.items():
                    self.assertFalse(key.startswith('_'), path)
                    walk(value, f'{path}.{key}')
            elif isinstance(node, list) and len(node) == 2 and all(type(value) in (int, float) for value in node) \
                    and not path.endswith(('_px', 'grid')):
                self.assertLessEqual(node[0], node[1], path)

        for key in keys:
            style = editstyle.load(key)
            self.assertIn(style['parent'], ('fear', 'explainer'))
            walk({name: style[name] for name in ('long', 'shorts', 'sound')}, key)
        self.assertEqual(editstyle.load('fear')['parent'], 'fear')
        self.assertEqual(editstyle.load('no such genre')['parent'], 'explainer')

    def test_get_and_a_missing_or_broken_file(self):
        style = editstyle.load('ghost_legend')
        self.assertEqual(editstyle.get(style, 'long.pace.sections.dread.cuts_per_min'), [6, 9])
        self.assertEqual(editstyle.get(None, 'long.pace', 7), 7)
        self.assertEqual(editstyle.get(style, 'long.nothing.here', 'x'), 'x')
        with tempfile.TemporaryDirectory() as folder, self.assertLogs('youtuber.editstyle', 'WARNING'):
            self.assertIsNone(editstyle.load_or_none('fear', Path(folder) / 'none.json')[0])
            broken = Path(folder) / 'broken.json'
            broken.write_text('{', encoding='utf-8')
            style, note = editstyle.load_or_none('fear', broken)
        self.assertIsNone(style)
        self.assertIn('old way', note)

    def test_a_loaded_style_is_the_callers_own(self):
        editstyle.load('fear')['long'].clear()
        self.assertTrue(editstyle.load('fear')['long'])


class CutPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.style, cls.chapters, cls.whole = plan_video()
        cls.numbers = cutplan.measure(cls.whole, STARTS, style=cls.style)

    def test_no_style_no_plan(self):
        row = VIDEO['chapters'][0]
        self.assertIsNone(cutplan.cut_plan(row['lines'], row['words'], row['owners'], row['segments'], card=0.0,
                                           duration=row['duration'], style=None))

    def test_no_gaps_and_on_the_frame_grid(self):
        for row, cuts in zip(VIDEO['chapters'], self.chapters):
            self.assertEqual(cuts[0]['start'], 0.0)
            self.assertAlmostEqual(cuts[-1]['end'], row['duration'], delta=0.02)
            for before, after in zip(cuts, cuts[1:]):
                self.assertEqual(before['end'], after['start'])
                self.assertGreater(after['start'], before['start'])
            for cut in cuts:
                self.assertAlmostEqual(cut['start'] * 30, round(cut['start'] * 30), delta=0.01)

    def test_same_seed_same_cuts(self):
        self.assertEqual(plan_video()[1], self.chapters)
        self.assertNotEqual(plan_video('another')[1], self.chapters)

    def test_the_first_video_meets_the_targets(self):
        for seed in ('test', '34a0f272', '7'):
            style, _, whole = plan_video(seed)
            got = cutplan.measure(whole, STARTS, style=style)
            with self.subTest(seed=seed, got=got):
                self.assertLessEqual(got['first_shot_s'], 4.0)  # K01
                self.assertLessEqual(got['first_30s_median_s'], 3.5)  # K02
                self.assertLessEqual(got['first_30s_longest_s'], 5.02)
                self.assertTrue(0.45 <= got['cuts_at_sentence_start'] <= 0.65)  # K03
                self.assertEqual(got['holds_over_cap_without_reason'], 0)  # K05
                self.assertLessEqual(got['longest_shot_s'], 12.0)  # K06
                self.assertGreaterEqual(got['lag1_autocorrelation'], 0.15)  # K07
                self.assertGreaterEqual(got['fastest_over_slowest_minute'], 1.5)  # K08
                self.assertTrue(3.8 <= got['shot_median_s'] <= 5.0)
                self.assertTrue(0.05 <= got['share_under_2s'] <= 0.16)
                self.assertLessEqual(got['runtime_in_holds_of_8s_or_more'], 0.18)
                self.assertGreaterEqual(got['planned_dread_holds'], 2)
                pace = got['cuts_per_min_by_section']
                self.assertGreater(pace['hook'], pace['setup'])
                self.assertGreater(pace['setup'], pace['dread'])
                self.assertGreater(pace['evidence'], pace['dread'])

    def test_every_inner_cut_is_in_a_quiet_moment(self):
        for row, cuts in zip(VIDEO['chapters'], self.chapters):
            for cut in cuts[1:]:
                at = cut['start'] - row['card']
                if cut['mode'] != 'end':
                    self.assertTrue(any(a - 0.03 <= at <= b + 0.03 for a, b in row['quiet']), (row['title'], cut))

    def test_a_payoff_line_is_one_held_picture(self):
        for row, cuts in zip(VIDEO['chapters'], self.chapters):
            for moment in row['moments']:
                held = [cut for cut in cuts if cut['reason'] == 'reveal' and cut['start'] <= moment['start'] <= cut['end']]
                self.assertEqual(len(held), 1)
                self.assertGreaterEqual(held[0]['end'] - moment['P'], 2.4)
                self.assertLessEqual(held[0]['end'] - held[0]['start'], 10.05)

    def test_one_run_up_and_never_before_a_victim(self):
        runs = [cut for cut in self.whole if cut['burst'] and cut['section'] == 'reveal']
        self.assertGreaterEqual(len(runs), 3)
        self.assertLess(max(cut['end'] for cut in runs), 82)  # Before the boots, not before Dubinina's clothes.
        for line in ("Dubinina was wearing Krivonishenko's trousers.", 'Dubinina had no tongue.', 'Her eyes were gone.',
                     'Four bodies lay in the ravine.'):
            self.assertTrue(cutplan.names_someone(line), line)
        for line in ('Their boots were still inside the tent.', 'Nothing was missing.', 'The tent was cut from the inside.'):
            self.assertFalse(cutplan.names_someone(line), line)

    def test_no_run_up_over_a_person_or_a_page_or_when_the_row_forgot_the_victim(self):
        row = VIDEO['chapters'][0]
        def runs(sources, moments):
            cuts = cutplan.cut_plan(row['lines'], row['words'], row['owners'], row['segments'], card=0.0, duration=row['duration'],
                                    style=self.style, seed='test', beats=moments, first=True, sources=sources, quiet=row['quiet'],
                                    extras={})
            return [cut for cut in cuts if cut['burst']]
        self.assertTrue(runs(row['sources'], row['moments']))
        for source in ('person', 'page', 'map', 'host'):
            self.assertFalse(runs([source] * len(row['lines']), row['moments']))
        full = [{**moment, 'victim': True, 'treatment': {'elements': ('hold',), 'burst': True}} for moment in row['moments']]
        self.assertFalse(runs(row['sources'], full))

    def test_lists(self):
        self.assertEqual(cutplan.list_items('The gap filled with theories: rockets, nuclear tests, spies, ball lightning.'),
                         ['rockets', 'nuclear tests', 'spies', 'ball lightning'])
        self.assertEqual(cutplan.list_items('He was cold, tired and hungry.'), [])
        self.assertEqual(cutplan.list_items('Nine trails left the tent, on foot, most without boots.'), [])
        self.assertEqual(cutplan.list_items('Missing: Lyudmila Dubinina, Semyon Zolotaryov, and Alexander Kolevatov.'), [])

    def test_a_list_without_pictures_of_its_own_is_no_burst(self):
        whole = plan_video(extras={})[2]
        self.assertFalse([cut for cut in whole if cut['burst'] and cut['section'] != 'reveal'])

    def test_no_cut_in_a_held_breath_or_right_after_a_question(self):
        lines = [{'text': 'They opened the door and found... an empty room.', 'start': 0.0, 'end': 5.6},
                 {'text': 'Who had locked it from the inside that night?', 'start': 6.2, 'end': 9.0},
                 {'text': 'Nobody in the village would say a word about it to the men.', 'start': 9.5, 'end': 13.5}]
        words = [{'word': word, 'start': 0.45 * n, 'end': 0.45 * n + 0.4, 'line': 0} for n, word in
                 enumerate('They opened the door and found...'.split())]
        words += [{'word': word, 'start': 4.0 + 0.5 * n, 'end': 4.4 + 0.5 * n, 'line': 0} for n, word in enumerate('an empty room.'.split())]
        for index in (1, 2):
            said = lines[index]['text'].split()
            step = (lines[index]['end'] - lines[index]['start']) / len(said)
            words += [{'word': word, 'start': lines[index]['start'] + step * n, 'end': lines[index]['start'] + step * (n + 0.9),
                       'line': index} for n, word in enumerate(said)]
        for seed in range(12):
            cuts = cutplan.cut_plan(lines, words, [0, 0, 1], [{'beat': 'calm'}, {'beat': 'calm'}], card=0.0, duration=14.0,
                                    style=self.style, seed=seed, number=3, first=False)
            for cut in cuts:
                self.assertFalse(2.7 < cut['start'] < 3.95, cut)
                self.assertFalse(9.0 < cut['start'] < 9.38, cut)

    @mock.patch.object(cutplan, 'VARIANTS', 40)
    def test_without_the_recording_and_for_every_genre(self):
        for genre in ('explainer', 'ghost_legend', 'listicle', 'space', 'true_crime'):
            style, chapters, whole = plan_video(genre=genre, quiet=False)
            got = cutplan.measure(whole, STARTS, style=style)
            with self.subTest(genre=genre, got=got):
                self.assertLessEqual(got['first_shot_s'], 4.0)
                self.assertEqual(got['holds_over_cap_without_reason'], 0)

    def test_broken_input_still_gives_a_whole_chapter(self):
        lines = [{'text': 'One.', 'start': 0.0, 'end': 0.4}]
        cuts = cutplan.cut_plan(lines, [], [0], [{'beat': 'calm'}], card=0.0, duration=30.0, style=self.style)
        self.assertEqual((cuts[0]['start'], cuts[-1]['end']), (0.0, 30.0))

    def test_long_sentences_without_words_or_quiet_moments_are_still_cut(self):
        text = ' '.join(['snow'] * 40) + '.'
        lines = [{'text': text, 'start': 17.0 * n, 'end': 17.0 * n + 16.0} for n in range(3)]
        words = [{'word': word, 'start': 17.0 * n + 0.4 * k, 'end': 17.0 * n + 0.4 * k + 0.39, 'line': n}
                 for n in range(3) for k, word in enumerate(text.split())]
        for said, quiet in ((None, None), ([], []), (words, []), (words, [(16.0, 17.0), (33.0, 34.0)])):
            cuts = cutplan.cut_plan(lines, said, [0, 0, 0], [{'beat': 'calm'}], card=0.0, duration=51.0, style=self.style, first=True,
                                    quiet=quiet)
            self.assertLessEqual(cuts[0]['end'], 4.0)
            self.assertLessEqual(max(cut['end'] - cut['start'] for cut in cuts), 6.01)

    def test_an_answer_that_comes_at_once_is_never_cut_inside_its_first_word(self):
        lines = [{'text': 'Who had locked it from the inside?', 'start': 0.0, 'end': 3.0},
                 {'text': 'Nobody in the village would say a word about it.', 'start': 3.25, 'end': 6.5}]
        for seed in range(12):
            for cut in cutplan.cut_plan(lines, None, [0, 0], [{'beat': 'calm'}], card=0.0, duration=7.0, style=self.style, seed=seed):
                self.assertFalse(3.28 < cut['start'] < 3.5 or 3.0 < cut['start'] < 3.23, cut)

    def test_a_payoff_line_longer_than_a_hold(self):
        text = ' '.join(['snow,' if n % 6 == 5 else 'snow' for n in range(40)]) + '.'
        lines = [{'text': text, 'start': 0.0, 'end': 16.0}, {'text': 'They walked on through the night.', 'start': 18.0, 'end': 21.0}]
        cuts = cutplan.cut_plan(lines, None, [0, 1], [{'beat': 'reveal'}, {'beat': 'calm'}], card=2.4, duration=24.0, style=self.style,
                                number=3, beats=[{'start': 2.4, 'P': 18.4}])
        held = [cut for cut in cuts if cut['reason'] == 'reveal']
        self.assertEqual(len(held), 1)
        self.assertLessEqual(held[0]['end'] - held[0]['start'], 10.05)
        self.assertTrue(held[0]['start'] <= 16.4 and held[0]['end'] >= 20.3)

    def test_a_clip_is_not_planned_past_its_end(self):
        row = VIDEO['chapters'][0]
        seconds = {n: 4.5 for n in range(len(row['lines']))}
        cuts = cutplan.cut_plan(row['lines'], row['words'], row['owners'], row['segments'], card=0.0, duration=row['duration'],
                                style=self.style, sources=['stock'] * len(seconds), quiet=row['quiet'], clip_seconds=seconds, extras={})
        long = [cut for cut in cuts if cut['part'] == 0 and not cut['reason'] and cut['end'] - cut['start'] > 4.52]
        self.assertFalse(long)

    def test_quiet_and_retime(self):
        rate = 16000
        rng = np.random.default_rng(1)
        sound = rng.normal(0, 0.2, rate * 4).astype(np.float32)
        sound[int(1.5 * rate):int(1.8 * rate)] *= 0.001
        spans = [span for span in cutplan.quiet_spans(sound, rate) if span[1] - span[0] > 0.1]
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 1.5, delta=0.05)
        self.assertAlmostEqual(spans[0][1], 1.8, delta=0.05)
        self.assertIsNone(cutplan.quiet_near(spans, 3.0))
        self.assertTrue(1.5 < cutplan.quiet_near(spans, 1.4) < 1.8)
        words = [{'word': word, 'start': n * 0.5, 'end': n * 0.5 + 0.5, 'line': 0} for n, word in enumerate('a b c, d e f g h'.split())]
        words[-1]['end'] = 4.0
        moved = cutplan.retime(words, spans)
        self.assertAlmostEqual(moved[3]['start'], spans[0][1], delta=0.02)
        self.assertEqual((moved[0]['start'], moved[-1]['end']), (0.0, 4.0))
        self.assertEqual(words[3]['start'], 1.5)  # The input is left alone.
        heard = [{**word, 'exact': True} for word in words]
        self.assertEqual(cutplan.retime(heard, spans), heard)  # What was heard at a time is there: moved, half the captions came late.


class ShotsTest(unittest.TestCase):
    def shots(self, number=0, **extra):
        style, chapters, _ = plan_video()
        row = VIDEO['chapters'][number]
        pictures, reals = [], {}
        for index, source in enumerate(row['sources']):
            pictures.append({'file': f's{index}.mp4', 'skip': 0.5, 'duration': 14.0} if source == 'stock' else f'p{index}.png')
            if source == 'page':
                reals[index] = {'kind': 'document', 'file': pictures[-1]}
        hosts = {index for index, source in enumerate(row['sources']) if source == 'host'}
        return cutplan.shots_from_cuts(chapters[number], {'card': row['card'], 'duration': row['duration']}, row['lines'],
                                       pictures, reals=reals, hosts=hosts, style=style, **extra), row

    def test_shots_cover_the_chapter_and_show_nothing_twice(self):
        for number in range(7):
            shots, row = self.shots(number)
            self.assertEqual(shots[0]['start'], 0.0)
            self.assertAlmostEqual(shots[-1]['end'], row['duration'], delta=0.02)
            for before, after in zip(shots, shots[1:]):
                self.assertAlmostEqual(before['end'], after['start'], places=6)
            looks = [(shot['file'], shot.get('framing'), shot.get('skip')) for shot in shots if shot['kind'] != 'presenter']
            self.assertEqual(len(looks), len(set(looks)))
            for before, after in zip(shots, shots[1:]):
                if before.get('file') and before.get('file') == after.get('file') and after['kind'] == 'picture':
                    self.assertGreaterEqual(max(after['framing'], before['framing']) / min(after['framing'], before['framing']), 1.3)

    def test_flags(self):
        shots, _ = self.shots(0, hidden=6.0)
        held = next(shot for shot in shots if shot['reason'] == 'reveal')
        self.assertTrue(held['chill'])
        self.assertFalse(held['corner'])
        self.assertFalse(shots[0]['corner'])
        self.assertTrue(all(shot['chill'] for shot in shots if shot['burst']))
        self.assertFalse(next(shot for shot in shots if shot.get('real'))['corner'])
        self.assertTrue(self.shots(6)[0][-1]['tail'])

    def test_the_host_is_no_patch(self):
        lines = [{'text': text, 'start': 4.0 * n, 'end': 4.0 * n + 3.5} for n, text in enumerate(('One.', 'Two.', 'Three.'))]
        cuts = [{'start': 4.0 * n, 'end': 4.0 * n + 4, 'line': n, 'part': 0, 'section': 'evidence', 'mode': 'on_line',
                 'reason': None, 'burst': False} for n in range(3)]
        shots = cutplan.shots_from_cuts(cuts, {'card': 0.0, 'duration': 12.0}, lines, ['a.png', None, 'c.png'],
                                        style=editstyle.load('fear'))
        self.assertNotIn('presenter', [shot['kind'] for shot in shots])
        self.assertEqual([shot['file'] for shot in shots], ['a.png', 'a.png', 'c.png'])
        self.assertGreater(shots[1]['framing'], 1.3)


    def test_real_first_no_return_and_no_host_in_a_run(self):
        lines = [{'text': 'x', 'start': 2.0 * n, 'end': 2.0 * n + 1.8} for n in range(6)]
        style = editstyle.load('fear')
        def cut(start, end, line, part=0, **more):
            return {'start': start, 'end': end, 'line': line, 'part': part, 'section': 'evidence', 'mode': 'on_line', 'reason': None,
                    'burst': False, **more}
        def shots(cuts, pictures, **more):
            return cutplan.shots_from_cuts(cuts, {'card': 0.0, 'duration': cuts[-1]['end']}, lines, pictures, style=style, **more)
        pictures = ['a.png', 'b.png', 'c.png', 'd.png', 'e.png', 'f.png']
        merged = shots([cut(0.0, 4.2, 0), cut(4.2, 6.0, 2)], pictures, reals={1: {'kind': 'photo', 'file': 'b.png'}})
        self.assertEqual([shot['file'] for shot in merged], ['b.png', 'c.png'])  # The archive photo, not the painting.
        back = shots([cut(0.0, 2.0, 0), cut(2.0, 4.0, 1), cut(4.0, 6.0, 0, 1, mode='clause')], pictures[:2] + [None] * 4)
        self.assertEqual([shot['file'] for shot in back], ['a.png', 'b.png'])  # Held, not a b a.
        run = shots([cut(0.0, 1.0, 0, burst=True), cut(1.0, 2.0, 0, 1, burst=True), cut(2.0, 3.0, 0, 2, burst=True)],
                    ['a.png'] + [None] * 5)
        self.assertNotIn('presenter', [shot['kind'] for shot in run])
        opening = shots([cut(0.0, 2.0, 0), cut(2.0, 4.0, 1)], [None, 'b.png'] + [None] * 4, hidden=6.0)
        self.assertEqual({shot['file'] for shot in opening}, {'b.png'})
        page = shots([cut(0.0, 2.0, 0), cut(2.0, 4.0, 1), cut(4.0, 8.0, 2)], pictures[:3] + [None] * 3,
                     reals={1: {'kind': 'document', 'file': 'b.png'}})
        self.assertNotIn('b.png', [shot['file'] for shot in page])  # Two seconds are too few to read a page.


class MovesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.style = editstyle.load('unsolved_mystery')

    def test_never_the_same_move_twice_and_never_static(self):
        rng, last, kinds = random.Random(5), None, []
        lines = [line['text'] for row in VIDEO['chapters'] for line in row['lines']] * 2
        for line in lines:
            move = moves.still_move(line, last, rng.uniform(1.0, 9.5), self.style, rng, dread=rng.random() < 0.3)
            self.assertNotEqual(move['kind'], last)
            self.assertIn(move['kind'], moves.KINDS)
            self.assertGreater(move['speed'], 0.0)
            last = move['kind']
            kinds.append(last)
        self.assertEqual(set(kinds), set(moves.KINDS))
        self.assertIsNone(moves.still_move('x', None, 4, None, rng))

    def test_words_choose_the_move(self):
        rng = random.Random(1)
        for line, kind in (('The boat was alone.', 'pull_out'), ('It lay below them.', 'tilt_down'), ('He found it.', 'push_in')):
            self.assertEqual(moves.still_move(line, None, 4, self.style, rng)['kind'], kind)
        self.assertTrue(moves.still_move('They walked north.', None, 4, self.style, rng)['kind'].startswith('pan'))

    def test_never_into_a_face(self):
        rng = random.Random(2)
        for _ in range(60):
            self.assertNotEqual(moves.still_move('Look closer.', None, 4, self.style, rng, face=(0.5, 0.4))['kind'], 'push_in')
            person = moves.still_move('Found closer.', None, 4, self.style, rng, person=True)
            self.assertTrue(person['kind'].startswith('pan'))
            reveal = moves.still_move('He found it.', rng.choice(moves.KINDS), 7, self.style, rng, face=(0.5, 0.4), reveal=True)
            self.assertNotEqual(reveal['kind'], 'push_in')
            self.assertNotEqual(reveal['second']['kind'], 'push_in')
            self.assertLessEqual(person['speed'], 0.8)

    def test_the_path_stays_inside_moves_every_frame_and_keeps_its_speed(self):
        rng = random.Random(3)
        for size in ((1344, 768), (3000, 1500), (1600, 1500)):
            for number in range(120):
                seconds = rng.uniform(0.8, 10.0)
                framing = rng.choice((1.0, 1.0, 1.32))
                move = moves.still_move('', None, seconds, self.style, rng, framing=framing, dread=number % 3 == 0)
                path = moves.camera_path(move, seconds, *size)
                left, top, wide = path[:, 0], path[:, 1], path[:, 2]
                self.assertEqual(len(path), round(seconds * 30) + 1)
                self.assertGreaterEqual(min(left.min(), top.min()), -1e-6)
                self.assertLessEqual((left + wide).max(), size[0] + 1e-6)
                self.assertLessEqual((top + wide * 9 / 16).max(), size[1] + 1e-6)
                # What the edge of the screen travels from one frame to the next, in screen pixels.
                corners = np.stack([left, top, left + wide, top + wide * 9 / 16], axis=1)
                step = np.abs(np.diff(corners, axis=0)).max(axis=1) / wide[1:] * 1920
                self.assertGreater(step.min(), 0.01, (move, seconds))
                self.assertLess(np.abs(np.diff(step)).max(), 0.35, (move, seconds))  # No jerk.
                if move['kind'] == 'push_in' and move['second'] is None and size[0] != 1600 and framing == 1.0:
                    self.assertAlmostEqual(wide[0] / wide[-1], 1 + move['speed'] / 100 * seconds, delta=0.012)

    def test_a_closer_framing_goes_into_a_real_photo_not_its_blurred_sides(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'photo.png'
            cv2.imwrite(str(file), np.full((1200, 1600, 3), 200, np.uint8))  # 4:3: dark strips left and right when whole.
            shot = {'start': 0.0, 'end': 5.0, 'kind': 'picture', 'file': str(file), 'line': 0, 'real': {'kind': 'photo'}}
            whole, closer = moves.plan_moves([shot, {**shot, 'framing': 1.32}], ['Then.'], self.style, seed=1)
            self.assertLess(moves.camera_for(whole).frame(2.0)[:, 5].mean(), 170)
            for at in (0.0, 4.9):
                frame = moves.camera_for(closer).frame(at)
                self.assertGreater(min(frame[:, 5].mean(), frame[:, -5].mean()), 195)

    def test_the_push_is_kept_for_the_reveal(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'still.png'
            cv2.imwrite(str(file), np.full((768, 1344, 3), 90, np.uint8))
            rows = [{'start': 0.0, 'end': 4.0, 'kind': 'picture', 'file': str(file), 'line': 0},
                    {'start': 4.0, 'end': 11.0, 'kind': 'picture', 'file': str(file), 'line': 1, 'reason': 'reveal'}]
            for seed in range(8):
                planned = moves.plan_moves(rows, ['He found it.', 'The tent was empty.'], self.style, seed=seed)
                self.assertNotEqual(planned[0]['camera']['kind'], 'push_in')
                self.assertEqual(planned[1]['camera']['kind'], 'push_in')

    def test_a_short_shot_is_moving_from_its_first_to_its_last_frame(self):
        move = moves.still_move('He found it.', None, 3.5, self.style, random.Random(4))
        wide = moves.camera_path(move, 3.5, 1344, 768)[:, 2]
        steps = -np.diff(wide)
        self.assertAlmostEqual(steps[0], steps[-1], delta=0.02 * steps.max())

    def test_a_long_hold_turns_and_settles(self):
        for seed in range(20):
            move = moves.still_move('Nothing.', None, 9.0, self.style, random.Random(seed))
            self.assertTrue(4.0 <= move['second']['at'] <= 5.0)
            path = moves.camera_path(move, 9.0, 1344, 768)
            step = np.abs(np.diff(path, axis=0)).max(axis=1)
            self.assertLess(step[-1], 0.45 * np.median(step))

    def test_a_camera_films_a_whole_moving_picture(self):
        rng = np.random.default_rng(0)
        picture = cv2.resize(rng.integers(40, 220, (48, 84, 3), dtype=np.uint8), (1344, 768), interpolation=cv2.INTER_CUBIC)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'still.png'
            cv2.imwrite(str(file), picture)
            for real in (None, {'kind': 'photo'}, {'kind': 'document'}):
                shot = {'start': 0.0, 'end': 3.0, 'kind': 'picture', 'file': str(file), 'line': 0, 'real': real}
                planned = moves.plan_moves([shot], ['They walked on.'], self.style, seed=1)[0]
                self.assertNotIn('camera', shot)
                camera = moves.camera_for(planned, levels=True)
                a, b = camera.frame(1.0), camera.frame(1.2)
                self.assertEqual(a.shape, (1080, 1920, 3))
                self.assertGreater(float(cv2.absdiff(a, b).mean()), 0.05)
                camera.close()
            self.assertIsNone(moves.camera_for(shot))

    def test_plan_moves_without_a_style_and_across_chapters(self):
        shots = [{'start': 0.0, 'end': 3.0, 'kind': 'presenter'}]
        self.assertIs(moves.plan_moves(shots, [''], None), shots)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'still.png'
            cv2.imwrite(str(file), np.full((768, 1344, 3), 90, np.uint8))
            rows = [{'start': 4.0 * n, 'end': 4.0 * n + 4, 'kind': 'picture', 'file': str(file), 'line': 0} for n in range(6)]
            state = cutplan.new_state()
            planned = moves.plan_moves(rows, ['He found it.'], self.style, seed=3, number=1, state=state)
            planned += moves.plan_moves(rows, ['He found it.'], self.style, seed=3, number=2, state=state)
        kinds = [shot['camera']['kind'] for shot in planned]
        self.assertTrue(all(a != b for a, b in zip(kinds, kinds[1:])))
        self.assertEqual(state['move'], kinds[-1])


if __name__ == '__main__':
    unittest.main()
