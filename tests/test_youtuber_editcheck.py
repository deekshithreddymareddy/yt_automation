"""The edit check (H16): the records it reads, the numbers it takes, the verdicts, and a small painted video."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from youtuber import editcheck, editscan
from youtuber.editstyle import load

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / 'outputs' / 'autopilot' / '34a0f2721d3d4928a7022377190e6946'
STYLE = load('unsolved_mystery')


def said(*rows):
    """Words with times from (start, end, text) rows."""
    words = []
    for start, end, text in rows:
        parts = text.split()
        step = (end - start) / len(parts)
        words += [{'word': part, 'start': start + n * step, 'end': start + (n + 1) * step} for n, part in enumerate(parts)]
    return words


def shots_of(lengths, kinds='ai', **more):
    rows, at = [], 0.0
    for n, length in enumerate(lengths):
        kind = kinds if isinstance(kinds, str) else kinds[n % len(kinds)]
        rows.append({'start': at, 'end': at + length, 'kind': kind, 'picture': f'p{n}', 'pops': [], **more})
        at += length
    return rows


def rows_of(shots, words=(), labels=None, events=None, about=None, style=STYLE, soft=False):
    measures = editcheck.measure(shots, list(words), [], labels, events, None, style=style, about=about)
    return {row['id']: row for row in editcheck.verdict(measures, style, soft=soft)}


class RecordTests(unittest.TestCase):
    def test_srt_words_and_sentences(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.srt'
            path.write_text('1\n00:00:01,000 --> 00:00:03,000\nMr. Yudin turned\nback.\n\n2\n01:00:00,500 --> 01:00:02,000\nHe lived.\n',
                            encoding='utf-8-sig')
            cues = editcheck.read_srt(path)
        self.assertEqual([(cue['start'], cue['text']) for cue in cues], [(1.0, 'Mr. Yudin turned back.'), (3600.5, 'He lived.')])
        words = editcheck.words_of(cues)
        self.assertTrue(all(word['estimate'] for word in words))
        self.assertAlmostEqual(words[3]['end'], 3.0)
        self.assertEqual([row['text'] for row in editcheck.sentences_of(words)], ['Mr. Yudin turned back.', 'He lived.'])

    def test_kinds(self):
        for row, kind in (({'source': 'ai_still'}, 'ai'), ({'source': 'person'}, 'archive'), ({'picture': 'picture03.png'}, 'ai'),
                          ({'archive': 'x', 'kind': 'map'}, 'map'), ({'stock': 'snow'}, 'stock'), ({'kind': 'presenter'}, 'host'), ({}, 'unknown')):
            self.assertEqual(editcheck.kind_of(row), kind, row)

    def test_shot_rows_keep_the_host_the_source_and_the_times(self):
        shots = [{'kind': 'presenter', 'start': 0.0, 'end': 4.0, 'line': 0},
                 {'kind': 'still', 'start': 4.0, 'end': 7.0, 'line': 1, 'picture': 'x/picture01.png', 'corner': True, 'reason': 'dread',
                  'move': 3, 'camera': {'kind': 'push_in', 'speed': 1.0}},
                 {'kind': 'clip', 'start': 7.0, 'end': 9.0, 'line': 1, 'file': 'c.mp4', 'stock': {'about': 'snow', 'fit': 7}, 'corner': False},
                 {'kind': 'still', 'start': 9.0, 'end': 12.0, 'line': 1, 'picture': 'archive1.jpg', 'corner': False}]
        real = lambda shot: {'title': 'The tent', 'kind': 'photo', 'licence': {'licence': 'PD'}} if 'archive1' in str(shot.get('picture')) else None
        rows = editcheck.shot_rows(shots, ['One.', 'Two.'], 100.0, real_of=real)
        self.assertEqual([row['source'] for row in rows], ['host', 'ai', 'stock', 'archive'])
        self.assertEqual([(row['start'], row['end']) for row in rows], [(100, 104), (104, 107), (107, 109), (109, 112)])
        self.assertEqual((rows[1]['corner'], rows[1]['reason'], rows[1]['say'], rows[2]['fit']), (True, 'dread', 'Two.', 7))
        self.assertEqual(rows[1]['move'], 'push_in')
        json.dumps(rows)
        self.assertEqual([shot['kind'] for shot in editcheck.normal_shots(rows)], ['host', 'ai', 'stock', 'archive'])

    def test_one_picture_in_two_rows_is_one_shot_unless_the_framing_changes(self):
        rows = [{'start': 0, 'end': 5, 'source': 'ai', 'picture': 'a'}, {'start': 5, 'end': 9, 'source': 'ai', 'picture': 'a'}]
        one = editcheck.normal_shots(rows)
        self.assertEqual([(shot['start'], shot['end'], shot['pops']) for shot in one], [(0, 9, [5.0])])

    def test_a_row_finds_its_sentence(self):
        sentences = [{'text': 'One.', 'start': 0}, {'text': 'Two two.', 'start': 2}, {'text': 'Three.', 'start': 4}]
        self.assertEqual(editcheck.spoken_from([{'say': 'One. Two two.'}, {'say': 'nobody says this'}, {'say': 'Three.'}], sentences),
                         [0, None, 4])


class VerdictTests(unittest.TestCase):
    def test_without_a_style_nothing_happens(self):
        result = editcheck.check('C:/no/such/folder', style=None)
        self.assertEqual((result['rows'], result['before_posting'], result['report']), ([], [], ''))
        self.assertEqual(editcheck.verdict({'value': {}}, None), [])

    def test_a_metronome_fails_and_an_uneven_edit_does_not(self):
        words = said(*[(n * 4.0, n * 4.0 + 3.6, 'The snow kept falling here.') for n in range(60)])
        bad = rows_of(shots_of([4.0] * 60), words)
        self.assertEqual((bad['K03']['value'], bad['K03']['status']), (1.0, 'warn'))
        self.assertEqual((bad['X06']['status'], bad['X05']['status'], bad['K08']['status']), ('warn',) * 3)
        # Half of the cuts inside a sentence, long and short ones in waves.
        lengths = [2.5, 3.5, 2.0, 4.0, 6.0, 5.0, 7.0, 4.0, 2.0, 1.7] * 6
        good = rows_of(shots_of(lengths, ('archive', 'ai', 'stock')), words)
        self.assertEqual((good['X06']['status'], good['X05']['status'], good['K01']['status'], good['K07']['status']), ('pass',) * 4)

    def test_long_holds(self):
        shots = shots_of([3, 18.8, 3, 7.5, 7.5, 3, 3], ('ai', 'ai', 'archive', 'archive', 'ai', 'ai', 'ai'))
        rows = rows_of(shots)
        self.assertEqual((rows['K06']['status'], rows['K06']['value']), ('fail', 18.8))
        self.assertEqual(rows['K05']['value'], 2)  # The archive photo may stay 7.5 s, the AI pictures may not.
        shots[4]['reason'] = 'dread'
        self.assertEqual(rows_of(shots)['K05']['value'], 1)

    def test_sources_count_the_ai_runs_and_the_real_pictures(self):
        rows = rows_of(shots_of([5.0] * 20, ['ai'] * 9 + ['archive']))
        self.assertEqual([rows[name]['status'] for name in ('K37', 'K38', 'K39', 'K40')], ['fail', 'fail', 'fail', 'pass'])
        self.assertEqual((rows['K38']['value'], rows['K39']['value'], round(rows['K37']['value'], 2)), (9, 45.0, 0.9))
        good = rows_of(shots_of([5.0] * 20, ['archive', 'ai', 'stock', 'archive']))
        self.assertEqual({good[name]['status'] for name in ('K37', 'K38', 'K39', 'K40', 'K42', 'K43')}, {'pass'})

    def test_unknown_sources_are_not_judged(self):
        rows = rows_of(shots_of([5.0] * 20, 'unknown'))
        self.assertEqual({rows[name]['status'] for name in ('K37', 'K38', 'K40', 'K42')}, {'skip'})

    def test_a_picture_that_stays_far_too_long_fails_even_in_the_first_videos(self):
        rows = rows_of(shots_of([66.0] + [6.0] * 60), soft=True)
        self.assertEqual((rows['K01']['status'], rows['K06']['status']), ('fail', 'fail'))
        self.assertTrue(rows['K01']['stuck'])
        rows = rows_of(shots_of([8.0] + [6.0] * 60), soft=True)
        self.assertNotIn('fail', (rows['K01']['status'], rows['K06']['status']))

    def test_soft_lets_only_the_real_picture_limits_fail(self):
        rows = rows_of(shots_of([9.5] + [18.0] * 20), soft=True)
        self.assertEqual((rows['K06']['status'], rows['K37']['status']), ('warn', 'fail'))
        self.assertEqual({row['id'] for row in rows.values() if row['status'] == 'fail'} - {'K37', 'K38', 'K39', 'K40'}, set())

    def test_an_estimate_never_fails(self):
        measures = {'value': {'longest_framing_s': 30.0}, 'basis': {'longest_framing_s': 'estimate'}, 'where': {'longest_framing_s': []}, 'missing': {}}
        rows = [row for row in editcheck.verdict(measures, STYLE) if row['metric'] == 'longest_framing_s']
        self.assertEqual([row['status'] for row in rows], ['warn'])

    def test_every_rule_is_there_once(self):
        ids = [row['id'] for row in editcheck.checks_of(STYLE)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue({f'K{n:02d}' for n in range(1, 52)} <= set(ids))
        for row in editcheck.checks_of(STYLE):
            self.assertIn(row['metric'], editcheck.SAYS)


class NewEditTests(unittest.TestCase):
    """Shot lists as the new edit modules write them (cutplan, cards, budget, screen_text): the good parts must pass."""
    words = said((0, 4, 'It was cold there.'), (4.5, 8, 'They ran on.'), (8.6, 14, 'Nobody ever came back.'))
    longer = words + said((15, 40, 'And the slope above them stayed as quiet as it had been all night.'))
    start = [{'start': 0, 'end': 4, 'source': 'archive', 'picture': 'a'}, {'start': 4, 'end': 8, 'source': 'stock', 'picture': 'b'},
             {'start': 8, 'end': 14.5, 'source': 'archive', 'picture': 'c'}]

    def rows(self, more=(), **options):
        return rows_of(editcheck.normal_shots(self.start + list(more)), options.pop('words', self.words), **options)

    def test_the_last_picture_and_then_the_end_bed(self):
        bed = {'end': 33.5, 'source': 'end_bed', 'picture': 'bed.mp4', 'reason': 'end_bed'}
        rows = self.rows([{'start': 14.5, 'end': 18.5, 'source': 'ai', 'picture': 'd', 'tail': True, 'reason': 'end_bed'}, {**bed, 'start': 18.5}])
        self.assertEqual((rows['K32']['value'], rows['K33']['value'], rows['K05']['value']), (15.0, 4.0, 0))
        under = editcheck.normal_shots([*self.start[:2], {**self.start[2], 'end': 12.0}, {**bed, 'start': 12.0, 'end': 30.0}])
        self.assertEqual(rows_of(under, self.words)['K32']['value'], 18.0)  # The voice runs over its first seconds.
        alone = self.rows([{'start': 14.5, 'end': 28.5, 'source': 'ai', 'picture': 'z', 'tail': True, 'reason': 'end_bed'}])
        self.assertEqual((alone['K32']['status'], alone['K05']['value']), ('pass', 0))

    def test_the_picture_just_seen_is_no_end_bed(self):
        rows = self.rows([{'start': 14.5, 'end': 15, 'source': 'ai', 'picture': 'z'}, {'start': 15, 'end': 30, 'source': 'archive', 'picture': 'c'}])
        self.assertEqual(rows['K32']['value'], 15.5)
        rows = self.rows([{'start': 14.5, 'end': 30, 'source': 'archive', 'picture': 'c', 'framing': 1.4}])
        self.assertEqual(rows['K32']['status'], 'warn')

    def test_nothing_to_measure_is_never_a_verdict(self):
        self.assertEqual({row['status'] for row in rows_of([]).values()}, {'skip'})
        rows = self.rows(words=())
        self.assertEqual({rows[name]['status'] for name in ('K03', 'K32', 'K33', 'K04')}, {'skip'})
        rows = self.rows(about={'chill_beats': [{'n': 1}]})  # Planned, but the record was read before they were timed.
        self.assertEqual({rows[name]['status'] for name in ('K45', 'K46', 'K49')}, {'skip'})

    def test_only_the_budgets_own_kinds_are_heavy(self):
        quotes = [{'start': 14.5 + 4 * n, 'end': 18.5 + 4 * n, 'source': 'quote', 'card': 'quote_card', 'picture': f'q{n}'} for n in range(4)]
        self.assertEqual(self.rows(quotes, words=self.longer, about={'chill_beats': []})['K46']['value'], 0)
        numbers = [{**row, 'source': 'number', 'card': 'number_card'} for row in quotes]
        self.assertEqual(self.rows(numbers, words=self.longer, about={'chill_beats': []})['K46']['value'], 4)

    def test_the_run_up_to_a_reveal_is_part_of_it(self):
        quick = [{'start': 14.5 + n, 'end': 15.5 + n, 'source': 'stock', 'picture': f'r{n}', 'burst': True, 'section': 'reveal'} for n in range(4)]
        about = {'chill_beats': [{'at': 21.0, 'treatment': 'full'}, {'at': 5.0, 'treatment': 'light'}]}
        self.assertEqual(self.rows(quick, words=self.longer, about=about)['K46']['value'], 1)
        self.assertEqual(self.rows([{**row, 'section': None} for row in quick], words=self.longer, about=about)['K46']['value'], 2)

    def test_a_cut_just_before_a_word_is_not_inside_the_one_before(self):
        # 29 December 2026: ten of thirteen "cuts inside a word" were cuts 0.02-0.08 s before the next one, in quick speech.
        words = [{'word': word, 'start': at, 'end': at + .5, 'exact': True} for word, at in (('they', 0.0), ('call', .5), ('Rip', 1.0), ('back.', 1.5))]
        def inside(cut):
            note = editcheck.Notes()
            editcheck._words_and_effects(note, [{'start': 0.0, 'end': cut}, {'start': cut, 'end': 2.0}], words, None, None, 2.0)
            return note.value['cuts_inside_a_word']
        self.assertEqual([inside(cut) for cut in (.93, .5, .75, .62)], [0, 0, 1, 1])

    def test_estimated_word_times_never_prove_a_cut_inside_a_word(self):
        shots = editcheck.normal_shots([{**self.start[0], 'end': 4.8}, {**self.start[1], 'start': 4.8}, self.start[2]])
        self.assertEqual(rows_of(shots, self.words)['K04']['status'], 'skip')
        self.assertEqual(rows_of(shots, [{**word, 'exact': True} for word in self.words])['K04']['status'], 'fail')
        rate = editscan.AUDIO_RATE
        voice = np.zeros(rate * 15, np.float32)
        for word in self.words:
            voice[round((word['start'] + 0.05) * rate):round((word['end'] - 0.05) * rate)] = 0.2
        voice *= np.sin(2 * np.pi * 800 * np.arange(len(voice)) / rate).astype(np.float32)
        music = 0.05 * np.sin(2 * np.pi * 500 * np.arange(len(voice)) / rate).astype(np.float32)  # Only 12 dB under him.
        for cut, status in ((4.5 + 3.5 / 3, 'pass'), (5.1, 'warn')):
            shots = shots_of([cut, 8 - cut, 7])
            measures = editcheck.measure(shots, self.words, [], None, None, {'audio': voice + music}, style=STYLE)
            row = next(row for row in editcheck.verdict(measures, STYLE) if row['id'] == 'K04')
            self.assertEqual(row['status'], status, cut)

    def test_cards_and_titles_are_no_repeats_but_a_file_name_is(self):
        chance = np.random.default_rng(3)
        picture = cv2.GaussianBlur(chance.integers(0, 255, (180, 320), np.uint8), (0, 0), 9) * 1.0
        mark = editscan.signature(np.clip((picture - picture.mean()) * 6 + 128, 0, 255).astype(np.uint8))
        shots = shots_of([4, 4, 4, 4], 'archive', signature=mark, luma=90.0)
        for shot, change in zip(shots, ({}, {'kind': 'quote', 'card': 'quote_card'}, {'kind': 'number', 'card': 'number_card'}, {'kind': 'map', 'card': 'map_card'})):
            shot.update(change)
        seen = {'duration': 16.0, 'width': 1920, 'height': 1080, 'keys': True, 'host_box': None}

        def repeats(shots, about=None):
            measures = editcheck.measure(shots, self.words, [], None, None, None, style=STYLE, seen=seen, about=about)
            return measures['value']['same_picture_reused_without_callback'], measures['value']['look_alike_pairs_closer_than_60s']

        self.assertEqual(repeats(shots), (0, 0))
        shots[3] = {**shots[3], 'kind': 'archive', 'card': None}
        self.assertEqual(repeats(shots), (1, 0))
        shots[3].update(start=12.0, end=14.4)
        self.assertEqual(repeats(shots, {'chapters': [{'start': 0}, {'start': 12.0}]}), (0, 0))
        named = shots_of([4, 4, 4], 'ai', luma=90.0)
        named[2]['picture'] = named[0]['picture']
        self.assertEqual(repeats(named), (1, 0))  # Not even looked at: the shot list says it.

    def test_a_video_without_a_host_is_not_blamed_for_it(self):
        self.assertEqual(self.rows()['K22']['status'], 'skip')
        self.assertEqual(self.rows(about={'look': 'presenter'})['K22']['status'], 'warn')

    def test_the_real_cut_planner_passes(self):
        from youtuber import cutplan
        video = json.loads((ROOT / 'youtuber' / 'data' / 'dyatlov_cuts.json').read_text(encoding='utf-8'))
        rows, words, state = [], [], cutplan.new_state()
        for number, row in enumerate(video['chapters'], 1):
            row['words'] = [dict(zip(('word', 'start', 'end', 'line'), word)) for word in row['words']]
            sources = [('real_photo', 'stock', 'ai_still')[n % 3] for n in range(len(row['lines']))]
            cuts = cutplan.cut_plan(row['lines'], row['words'], row['owners'], row['segments'], card=row['card'], duration=row['duration'],
                                    style=STYLE, seed='x', beats=row['moments'], first=number == 1, number=number, offset=row['offset'],
                                    turn=video['turn_start'] if number == 1 else None, sources=sources, quiet=row['quiet'],
                                    tail=row['tail'], state=state)
            names = [f'c{number}p{n}' + ('.mp4' if source == 'stock' else '.png') for n, source in enumerate(sources)]
            pictures = [{'file': name, 'skip': 0.5, 'duration': 14.0, 'about': 'snow'} if name.endswith('4') else name for name in names]
            reals = {n: {'kind': 'photo', 'title': 'T'} for n, source in enumerate(sources) if source == 'real_photo'}
            shots = cutplan.shots_from_cuts(cuts, {'card': row['card'], 'duration': row['duration']}, row['lines'], pictures,
                                            reals=reals, style=STYLE)
            rows += editcheck.shot_rows(shots, [line['text'] for line in row['lines']], row['offset'], real_of=lambda shot: shot.get('real'))
            late = row['offset'] + row['card']
            words += [{**word, 'start': word['start'] + late, 'end': word['end'] + late} for word in row['words']]
        json.dumps(rows)
        got = rows_of(editcheck.normal_shots(rows), words, [], [], {'chill_beats': []})
        self.assertEqual([row['text'] for row in got.values() if row['status'] == 'fail'], [])
        for name in ('K02', 'K03', 'K05', 'K07', 'K08', 'X05'):
            self.assertEqual(got[name]['status'], 'pass', got[name]['text'])


class LabelTests(unittest.TestCase):
    words = said((0, 4, 'Ten people left the city that week.'), (4, 8, 'On 1 February 1959 they put up the tent.'),
                 (8, 12, 'Yuri Yudin had gone home sick.'))

    def rows(self, *labels):
        shots = shots_of([4, 4, 4], ('ai', 'archive', 'ai'))
        return rows_of(shots, self.words, [{'start': a, 'end': b, 'text': text} for a, b, text in labels])

    def test_on_the_word_and_early(self):
        spoken = editcheck.spoken_at('1 February 1959', 4.0, self.words)
        good = self.rows((spoken[0], spoken[0] + 3, '1 February 1959'))
        self.assertEqual((good['K16']['value'], good['K17']['value']), (0, 0))
        bad = self.rows((0.5, 3.0, '1 February 1959'))
        self.assertEqual((bad['K16']['status'], bad['K17']['status']), ('fail', 'fail'))
        self.assertIn('early', bad['K16']['where'][0])

    def test_a_label_nobody_says_is_not_judged(self):
        self.assertEqual(self.rows((1.0, 3.0, 'Kholat Syakhl'))['K16']['value'], 0)

    def test_a_tag_says_what_the_picture_is_and_is_no_label(self):
        rows = self.rows((0.5, 3.0, 'ARCHIVE \u00b7 1959'), (0.5, 3.0, 'ILLUSTRATION'))
        self.assertEqual((rows['K16']['value'], rows['K17']['value'], rows['K47']['value']), (0, 0, 0))

    def test_no_labels_known_is_not_a_pass(self):
        self.assertEqual(rows_of(shots_of([4, 4, 4]), self.words, None)['K16']['status'], 'skip')

    def test_people_named_in_a_sentence(self):
        self.assertEqual(editcheck.named_people("The leader was Igor Dyatlov, and Yuri Yudin's leg hurt."), ['Igor Dyatlov', 'Yuri Yudin'])
        self.assertEqual(editcheck.named_people('Local Mansi hunters came from the Ural Polytechnic Institute in February 1959.'), [])
        self.assertEqual(editcheck.named_people('The ship left New York for San Francisco, and Benjamin Briggs was its captain.'), ['Benjamin Briggs'])
        self.assertFalse(editcheck._is_name('NEW YORK', ''))
        self.assertTrue(editcheck._is_name('BENJAMIN BRIGGS', ''))

    def test_a_label_is_read_letter_by_letter(self):
        if editscan._letters() is None:
            self.skipTest('Consolas is not on this computer')
        from PIL import Image, ImageDraw, ImageFont
        text, high = '1 February 1959', editscan.STRIP_HIGH
        strip = Image.new('L', (editscan.WIDE * editscan.STRIPS, high), 60)
        face, pen = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 38), ImageDraw.Draw(strip)
        for n, letter in enumerate(text):
            pen.text((round(editscan.LABEL_X - editscan.STRIP_X + n * editscan.LABEL_PITCH), 50 - editscan.BASELINE), letter, font=face,
                     fill=225, stroke_width=2, stroke_fill=16, anchor='ls')
        read, sure = editscan.read_label(np.asarray(strip), len(text))
        self.assertEqual(read, text)
        self.assertGreater(sure, 0.7)


class SoundTests(unittest.TestCase):
    def test_a_phone_does_not_play_the_low_hum(self):
        at = np.arange(editscan.AUDIO_RATE * 2) / editscan.AUDIO_RATE
        for hz, lost in ((50, 24.0), (200, 3.0), (2000, 0.0)):
            tone = (0.1 * np.sin(2 * np.pi * hz * at)).astype(np.float32)
            got = editscan.level(tone, 0.5, 1.5) - editscan.level(editscan.through_phone(tone), 0.5, 1.5)
            self.assertAlmostEqual(got, lost, delta=0.5)

    def test_an_effect_on_a_word(self):
        words = said((0, 2, 'Nobody knows why.'), (4, 6, 'Then it stopped.'), (8, 9, 'Really.'))
        on = rows_of(shots_of([4, 4, 4]), words, events=[{'time': 0.7, 'length': 0.4, 'name': 'hit'}])
        off = rows_of(shots_of([4, 4, 4]), words, events=[{'time': 2.8, 'length': 0.4, 'name': 'hit'}])
        self.assertEqual((on['K27']['value'], off['K27']['value']), (1, 0))

    def test_an_effect_without_a_length_is_as_long_as_its_file(self):
        import wave
        words = said((0, 2, 'Nobody knows why.'), (4, 6, 'Then it stopped.'))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'boom.wav')
            with wave.open(path, 'wb') as out:
                out.setparams((1, 2, 8000, 0, 'NONE', ''))
                out.writeframes(bytes(2 * 8000 * 3))
            rows = [rows_of(shots_of([4, 4]), words, events=[{'time': 2.2, 'file': path, 'kind': 'boom', **more}])['K27']
                    for more in ({}, {'length': 1.5}, {'skip': 2.0})]
        self.assertEqual([row['value'] for row in rows], [1, 0, 0])
        lost = rows_of(shots_of([4, 4]), words, events=[{'time': 2.2, 'file': path, 'kind': 'boom'}])['K27']
        self.assertEqual((lost['value'], lost['basis']), (0, 'estimate'))


class PictureTests(unittest.TestCase):
    """A 24-second video painted here: four pictures, the third one the first again, the fourth almost black."""

    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.box.name)
        chance = np.random.default_rng(7)
        pictures = [cv2.resize(chance.integers(0, 255, (9, 16), np.uint8), (640, 360), interpolation=cv2.INTER_CUBIC) for _ in range(3)]
        order = [(pictures[0], 5), (pictures[1], 7), (pictures[0], 5), ((pictures[2] * 0.06).astype(np.uint8), 7)]
        command = [editscan.executable('ffmpeg'), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '640x360', '-r', '30',
                   '-i', '-', '-f', 'lavfi', '-i', 'sine=f=440:d=24', '-shortest', '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '30',
                   '-pix_fmt', 'yuv420p', '-threads', '2', '-c:a', 'aac', str(cls.folder / 'long1.mp4')]
        writer = subprocess.Popen(command, stdin=subprocess.PIPE)
        for picture, seconds in order:
            for n in range(seconds * 30):
                turn = cv2.getRotationMatrix2D((320, 180), 0, 1.05 + 0.0006 * n)  # A slow push in.
                writer.stdin.write(cv2.warpAffine(picture, turn, (640, 360), borderMode=cv2.BORDER_REFLECT).tobytes())
        writer.stdin.close()
        assert writer.wait() == 0
        text = [(0, 4.6, 'The first thing was the tent.'), (5.08, 11.5, 'Then they saw the slope and went down.'),
                (12.08, 16.5, 'Nobody was inside the tent.'), (17.08, 22.0, 'It was already dark.')]
        stamp = lambda at: f'00:00:{at:06.3f}'.replace('.', ',')
        (cls.folder / 'captions1.srt').write_text('\n\n'.join(f'{n}\n{stamp(a)} --> {stamp(b)}\n{line}' for n, (a, b, line) in enumerate(text, 1)))
        cls.says = [line for _, _, line in text]
        (cls.folder / 'run.json').write_text(json.dumps({'kind': 'long', 'shorts': [{'index': 1, 'kind': 'long'}]}))

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def shots(self, *times):
        rows = [{'say': say, 'picture': f'picture{n}.png', 'kind': 'picture'} for n, say in enumerate(self.says)]
        for row, (start, end) in zip(rows, times):
            row.update(start=start, end=end)
        (self.folder / 'shots1.json').write_text(json.dumps([{'chapter': 'One', 'parts': rows}]))

    def test_the_cuts_the_repeat_and_the_black_shot_are_found_in_the_picture(self):
        self.shots()
        result = editcheck.check(self.folder, style=STYLE)
        self.assertEqual([round(shot['start'], 1) for shot in result['shot_list']], [0.0, 5.0, 12.0, 17.0])
        self.assertEqual([shot['kind'] for shot in result['shot_list']], ['ai'] * 4)
        rows = {row['id']: row for row in result['rows']}
        self.assertEqual((rows['K11']['value'], rows['K11']['where']), (1, ['0:00.0 = 0:12.0']))
        self.assertEqual((rows['K14']['status'], rows['K14']['value']), ('fail', 1))
        moves = [editscan.move_name(shot.get('camera')) for shot in result['shot_list'][:3]]
        self.assertGreaterEqual(moves.count('push_in'), 2, moves)  # None: not enough detail to follow. Never another move.
        self.assertLessEqual(set(moves), {'push_in', None})
        self.assertIn('Almost black shots', result['report'])
        self.assertTrue(any('Almost black' in text for text in result['before_posting']))

    def test_with_times_in_the_records_only_keyframes_are_read(self):
        self.shots((0, 5), (5, 12), (12, 17), (17, 24))
        read = editscan.scan
        with mock.patch.object(editscan, 'scan', side_effect=read) as scan:
            result = editcheck.check(self.folder, style=STYLE)
        self.assertTrue(scan.call_args.kwargs['keys'])
        rows = {row['id']: row for row in result['rows']}
        self.assertEqual((rows['K11']['value'], rows['K14']['value'], rows['K37']['value']), (1, 1, 1.0))
        self.assertEqual(rows['K10']['status'], 'skip')

    def test_the_records_of_a_run_still_going_on_count(self):
        self.shots()
        rows = {row['id']: row for row in editcheck.check(self.folder, style=STYLE)['rows']}
        self.assertEqual(rows['K36']['status'], 'skip')
        result = editcheck.check(self.folder, style=STYLE, about={'chill_beats': [{'at': 11.0, 'treatment': 'full'}]},
                                 post='"Altered or synthetic content": choose Yes.')
        rows = {row['id']: row for row in result['rows']}
        self.assertEqual((rows['K36']['status'], rows['K49']['where']), ('pass', ['0:11.0']))
        json.dumps(result['rows'])

    def test_a_card_that_cannot_decode_gives_way_to_the_processor(self):
        with self.assertLogs('youtuber.editscan', 'WARNING'):
            seen = editscan.scan(self.folder / 'long1.mp4', hwaccel='no_such_card')
        self.assertAlmostEqual(len(seen['at']) / editscan.RATE, 24, delta=0.5)

    def test_measure_reads_every_frame_when_keyframes_are_rare(self):
        shots = editcheck.normal_shots([{'start': n * 6, 'end': n * 6 + 6, 'source': 'ai', 'picture': str(n)} for n in range(4)])
        for apart, keys in (([0.0, 1.0, 2.0], True), ([0.0, 8.3, 16.7], False)):
            with mock.patch.object(editscan, 'key_times', return_value=apart), \
                    mock.patch.object(editscan, 'scan', side_effect=RuntimeError) as scan, self.assertRaises(RuntimeError):
                editcheck.measure(shots, [], [], None, None, None, self.folder / 'long1.mp4', style=STYLE)
            self.assertEqual(scan.call_args.kwargs['keys'], keys)

    def test_the_same_answer_twice(self):
        self.shots()
        first, second = (editcheck.check(self.folder, style=STYLE)['rows'] for _ in range(2))
        self.assertEqual(first, second)


@unittest.skipUnless(os.environ.get('EDITCHECK_FIRST_VIDEO') and FIRST.is_dir(), 'set EDITCHECK_FIRST_VIDEO=1 (reads ten minutes of video)')
class FirstVideoTests(unittest.TestCase):
    def test_the_known_problems(self):
        cache = os.environ['EDITCHECK_FIRST_VIDEO']
        result = editcheck.check(FIRST, style=STYLE, cache=cache if Path(cache).is_dir() else None)
        rows = {row['id']: row for row in result['rows']}
        self.assertEqual(result['shots'], 125)
        self.assertEqual({row for row in rows if rows[row]['status'] == 'fail'},
                         {'K01', 'K05', 'K06', 'K11', 'K12', 'K13', 'K14', 'K16', 'K17', 'K23', 'K26', 'K37', 'K38', 'K39', 'K40'})
        self.assertEqual((rows['K29']['status'], rows['K30']['status']), ('pass', 'pass'))
        self.assertGreater(rows['K03']['value'], 0.9)
        self.assertAlmostEqual(rows['K06']['value'], 18.8, delta=0.2)


if __name__ == '__main__':
    unittest.main()
