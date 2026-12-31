"""youtuber.pictures, screen_text, host_plan and budget (EDIT_HOOKS.md H2, H3, H4, H8, H10, H17) on the first real video's
own data (youtuber/data/first_video_pictures.json). Free and offline: the clip checker is replayed from saved scores."""
from pathlib import Path
import json
import random
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from youtuber import budget, editstyle, host_plan, pictures, screen_text  # noqa: E402

DATA = json.loads((ROOT / 'youtuber' / 'data' / 'first_video_pictures.json').read_text(encoding='utf-8'))
STYLE = editstyle.load('unsolved_mystery')
SHOTS = {shot['n']: shot for shot in DATA['shots']}
SKI, CRASH_ROAD, FOREST_ROAD, BLACK, PUFFERS = 47, 90, 108, 100, 80
STOCK = [shot for shot in DATA['shots'] if shot['kind'] == 'stock']


def sig(shot):
    raw = shot['sig']
    return {'d8': int(raw['d8'], 16), 'd16': int(raw['d16'], 16), 'thumb': raw['thumb'], 'hash': raw['d8']}


class Replay:
    """The clip checker's saved answers: a 'picture' is its row of scores."""

    def logits(self, rows, texts):
        asked = [look[1] for look in pictures.MODERN_LOOKS]
        return np.array([[row[asked.index(text)] for text in texts] for row in rows])


def terms(**more):
    return pictures.veto_terms(STYLE, **{'era': DATA['era'], 'region': DATA['region'], 'story': DATA['title'], **more})


class WrongPictures(unittest.TestCase):
    def test_the_tags_turn_down_the_resort_and_both_roads_and_nothing_else(self):
        self.assertEqual({shot['n'] for shot in STOCK if pictures.vetoed(shot['tags'], terms())},
                         {SKI, CRASH_ROAD, FOREST_ROAD})

    def test_the_picture_itself_shows_them_too(self):
        flags = pictures.modern_look(Replay(), [frame for shot in STOCK for frame in shot['looks_raw']], terms(), era=DATA['era'])
        seen = {STOCK[n // 3]['n'] for n, flag in enumerate(flags) if flag}
        self.assertEqual(seen, {SKI, CRASH_ROAD, FOREST_ROAD})

    def test_the_puffer_jackets_are_the_only_painting_turned_down(self):
        painted = [shot for shot in DATA['shots'] if shot['kind'] == 'ai']
        flags = pictures.modern_look(Replay(), [shot['looks'] for shot in painted], terms(), era=DATA['era'])
        self.assertEqual({shot['n']: flag for shot, flag in zip(painted, flags) if flag}, {PUFFERS: 'puffer jackets'})

    def test_the_black_shot_is_too_dark_and_good_stock_is_not(self):
        for shot in STOCK:
            self.assertEqual(bool(pictures.too_dark(shot['luma_raw'], STYLE)), shot['n'] in (BLACK, CRASH_ROAD), shot['say'])

    def test_all_guards_together_keep_eleven_of_fifteen(self):
        kept = [shot['n'] for shot in STOCK if not pictures.vetoed(shot['tags'], terms())
                and not pictures.too_dark(shot['luma_raw'], STYLE)]
        self.assertEqual(len(kept), 11)

    def test_stories_the_veto_leaves_alone(self):
        self.assertEqual(terms(era='2014', region='London'), ())
        self.assertEqual(terms(genre='explainer'), ())
        self.assertEqual(pictures.veto_terms(None, era='1959'), ())
        self.assertNotIn('road', terms(story='The lost road to Otorten'))
        self.assertIn('car', terms(story='The car on the mountain'))  # A stock car is a modern one.
        self.assertEqual(pictures.vetoed('mountain, snow, travel', terms()), [])  # A weak tag alone.

    def test_years(self):
        for era, year in (('January to May 1959', 1959), ('the 1790s', 1799), ('the 19th century', 1900), ('', None),
                          ('December 1948 to 2022', 1948), ('the nineteenth century', 1900), ('Victorian London', 1901)):
            self.assertEqual(pictures.story_year(era), year)

    def test_plurals_and_a_road_the_sentence_itself_is_about(self):
        self.assertEqual(pictures.vetoed('old map, cities, night', terms()), ['city'])
        farm = terms(story='The Hinterkaifeck murders, a farm road through the woods')
        self.assertEqual(pictures.vetoed('dirt road, forest, countryside', farm), [])
        self.assertEqual(pictures.vetoed('dirt road, forest, vehicle', farm), ['vehicle'])

    def test_explainers_keep_their_clips(self):
        dark = np.full((90, 160, 3), 10, np.uint8)
        self.assertEqual(pictures.stock_fault({'about': 'road, car'}, editstyle.load('explainer'), terms(), frames=[dark] * 3), '')

    def test_a_dark_and_a_light_clip(self):
        dark, light = (np.full((90, 160, 3), level, np.uint8) for level in (10, 90))
        clip = {'about': 'snow, forest'}
        self.assertIn('too dark', pictures.stock_fault(clip, STYLE, terms(), frames=[dark] * 3))
        self.assertEqual(pictures.stock_fault(clip, STYLE, terms(), frames=[light] * 3), '')
        self.assertEqual(pictures.stock_fault(clip, None, (), frames=[dark] * 3), '')


class NoPictureTwice(unittest.TestCase):
    rows = [{'name': shot['n'], 'at': shot['start'], 'chapter': shot['chapter'], 'sig': sig(shot),
             'source': shot['src'] if shot['kind'] == 'archive' else ''} for shot in DATA['shots'] if shot['kind'] != 'host']

    def test_every_repeat_of_the_first_video(self):
        found = {row['name']: row['relation'] for row in pictures.find_repeats(self.rows, STYLE)}
        same = {name for name, how in found.items() if how == 'same'}
        self.assertEqual(same, {17, 41, 46, 49, 52, 54, 107, 117, 120, 124})  # Four more showings of one forest among them.
        self.assertEqual(set(found) - same, {118})  # The same bare night slope, painted again.

    def test_seventeen_pairs_and_no_false_one(self):
        pairs = sum(pictures.relation(a['sig'], b['sig'], STYLE) == 'same'
                    for n, a in enumerate(self.rows) for b in self.rows[n + 1:])
        self.assertEqual(pairs, 17)

    def test_no_style_no_repeats(self):
        self.assertEqual(pictures.find_repeats(self.rows, None), [])

    def scene(self, seed):
        rng = np.random.default_rng(seed)
        return cv2.resize(rng.integers(0, 255, (9, 16, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)

    def test_zoom_and_jpeg_are_the_same_a_flip_is_not(self):
        first = self.scene(1)
        one = pictures.signature(first)
        zoom = cv2.resize(first[14:706, 26:1254], (1280, 720))
        jpeg = cv2.imencode('.jpg', first, [cv2.IMWRITE_JPEG_QUALITY, 40])[1].tobytes()
        self.assertEqual(pictures.relation(one, pictures.signature(zoom)), 'same')
        self.assertEqual(pictures.relation(one, pictures.signature(jpeg)), 'same')
        self.assertIsNone(pictures.relation(one, pictures.signature(first[:, ::-1].copy())))
        self.assertIsNone(pictures.relation(one, pictures.signature(self.scene(2))))

    def test_framings_of_one_real_photo(self):
        book, one = pictures.Lookbook(STYLE), pictures.signature(self.scene(3))
        for framing, fits in ((1.0, True), (1.1, False), (1.32, True), (1.75, True), (2.4, False)):
            clash = book.clash(one, source='photo', framing=framing, at=10, chapter=1)
            self.assertEqual(clash is None, fits, framing)
            if clash is None:
                book.add(one, f'photo {framing}', source='photo', framing=framing, at=10, chapter=1)
        self.assertIsNone(book.clash(one, callback=True))

    @staticmethod
    def page(seed):
        """A typed page on a dark table."""
        rng, page = np.random.default_rng(seed), np.full((720, 1280, 3), 40, np.uint8)
        page[20:700, 380:900] = 225
        for top in range(60, 680, 16):
            left = 410
            while left < 810:
                width = int(rng.integers(12, 60))
                page[top:top + 8, left:left + width] = 60
                left += width + 8
        return page

    def test_two_pages_of_one_file_are_two_pictures(self):
        one, two = pictures.signature(self.page(1)), pictures.signature(self.page(2))
        self.assertGreater(pictures.likeness(one, two), 0.99)
        book = pictures.Lookbook(STYLE)
        book.add(one, 'page 384', at=5, chapter=1, source='384')
        self.assertIsNone(book.clash(two, at=9, chapter=1, source='386'))
        copy = pictures.signature(cv2.imencode('.jpg', self.page(1), [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes())
        self.assertEqual(book.clash(copy, at=99, chapter=2, source='another archive')['relation'], 'same')

    def test_the_second_round_gives_up_and_costs_nothing(self):
        book, one = pictures.Lookbook(STYLE), pictures.signature(self.scene(4))
        again, _ = pictures.repaint_plan([{'text': 'a', 'sig': one}, {'text': 'b', 'sig': one}], book, chapter=1, seed='34a0f272')
        self.assertEqual([row['text'] for row in again], ['b'])
        self.assertEqual(pictures.repaint_plan([{'text': 'b', 'sig': one}], book, chapter=1, seed='34a0f272', last=True), ([], ['b']))
        self.assertEqual(book.repaints, 1)

    def test_repaints_are_capped_and_change_the_framing(self):
        book, one = pictures.Lookbook(STYLE), pictures.signature(self.scene(4))
        again, over = pictures.repaint_plan([{'text': f'forest {n}', 'sig': one, 'at': n} for n in range(16)], book, chapter=1)
        self.assertEqual((len(again), len(over), book.repaints), (12, 3, 12))
        self.assertEqual(again[0]['prompt'], 'a wide view from far away, forest 1')
        self.assertEqual(len({row['seed'] for row in again}), 12)

    def test_a_missing_picture_holds_the_one_before_up_to_its_cap(self):
        marks, left = pictures.same_marks(['a', None, None, 'b', 'c'], [0, 3, 5.5, 9, 12], 15, bad={4}, hosted={3})
        self.assertEqual((marks, left), ({1: 0}, [2, 4]))


class RealSupply(unittest.TestCase):
    def photos(self, count):
        return [{'title': f'Search party {chr(65 + n)}.jpg', 'kind': 'photo', 'key': str(n)} for n in range(count)]

    def test_the_gate(self):
        for count, action in ((2, 'next_topic'), (8, 'warn'), (14, 'go')):
            self.assertEqual(pictures.real_supply(self.photos(count), 10, STYLE)['action'], action)
        shorter = pictures.real_supply(self.photos(8), 10, STYLE, can_shorten=True)
        self.assertEqual((shorter['action'], shorter['minutes']), ('shorter', 6))
        self.assertEqual(pictures.real_supply(self.photos(8), 10, STYLE, better_waiting=True)['action'], 'next_topic')
        self.assertEqual(pictures.real_supply([], 10, STYLE, answered=False)['action'], 'retry')
        self.assertEqual(pictures.real_supply([], 10, None)['action'], 'go')

    def test_a_long_video_gets_the_length_its_pictures_carry(self):
        for count, action, minutes in ((24, 'go', None), (18, 'shorter', 15), (15, 'shorter', 10), (8, 'warn', None)):
            row = pictures.real_supply(self.photos(count), 20, STYLE)
            self.assertEqual((row['action'], row.get('minutes')), (action, minutes), count)

    def test_numbered_photos_and_one_newspaper_are_not_copies(self):
        rows = [{'title': 'Tent (1).jpg'}, {'title': 'Tent (2).jpg'}, {'title': 'The Evening Star', 'hash': 'ff00ff00ff00ff00'},
                {'title': 'The Evening Star', 'hash': '00ff13ff00ff00ff'}]
        self.assertEqual(len(pictures.distinct_real(rows)), 4)

    def test_copies_stock_and_paintings_do_not_count(self):
        rows = [{'title': 'Tent.jpg', 'key': 'a'}, {'title': 'Tent (cropped).png', 'key': 'b'}, {'title': 'Page 384', 'kind': 'document'},
                {'title': 'Page 386', 'kind': 'document'}, {'title': 'Snow', 'source': 'pixabay'}, {'title': 'Slope', 'ai': True},
                {'title': 'Camp', 'hash': 'ff00ff00ff00ff00'}, {'title': 'Another scan', 'hash': 'ff00ff00ff00ff01'}]
        self.assertEqual([row['title'] for row in pictures.distinct_real(rows)], ['Tent.jpg', 'Page 384', 'Page 386', 'Camp'])


WORDS = [word for start, end, text in DATA['cues'] for word in screen_text._cue_words({'start': start, 'end': end, 'text': text})]
CUES = [{'start': start, 'end': end, 'text': text} for start, end, text in DATA['cues']]


class Labels(unittest.TestCase):
    @staticmethod
    def rows(shift=0.0):
        """Each old label's segment is taken from the sentence it came up on to the next label (4 sentences at most)."""
        lines, shown, out = DATA['sentences'], {}, []
        for n, label in enumerate(DATA['labels']):
            at = max(k for k, line in enumerate(lines) if line[0] - 0.7 <= label['start'])
            later = [row['start'] - 0.5 for row in DATA['labels'][n + 1:n + 2]]
            end = max(min([lines[min(len(lines) - 1, at + 3)][1] + 0.3, *later]), lines[at][1])
            plan = {'card': shift, 'duration': DATA['duration'] + shift,
                    'segments': [{'index': 0, 'start': lines[at][0] - 0.05 + shift, 'end': end + shift}]}
            words = [{**word, 'start': word['start'] + shift, 'end': word['end'] + shift} for word in WORDS]
            out.append((label['text'], *screen_text.label_rows(plan, [{'caption': label['text']}], words, STYLE, shown=shown)))
        return out

    def test_each_label_comes_in_the_sentence_that_says_it(self):
        want = {'KHOLAT SYAKHL · 26 FEBRUARY 1959': 'On 26 February', 'SVERDLOVSK · 23 JANUARY 1959': 'Five weeks earlier',
                'VIZHAI · 26 JANUARY 1959': 'The next day', 'YURI YUDIN': 'On 28 January', '1 FEBRUARY 1959': 'On 1 February',
                '20 FEBRUARY 1959': 'On the twentieth', 'IVDEL': 'In Ivdel', 'THE RAVINE · 4 MAY 1959': 'On 4 May',
                'BORIS VOZROZHDENNY, FORENSIC EXAMINER': 'The forensic examiner', 'MAY 1959': 'In late May',
                'CASE REOPENED · 2019': 'In 2019', 'DYATLOV PASS': 'The pass that'}
        made = {row['text']: row for _, rows, _ in self.rows() for row in rows}
        self.assertEqual(set(made), set(want))
        for text, row in made.items():
            line = next(line for line in DATA['sentences'] if line[0] - 0.05 <= row['start'] <= line[1])
            self.assertTrue(line[3].startswith(want[text]), (text, line[3]))
            self.assertGreaterEqual(row['end'] - row['start'], 2.0)
            self.assertLessEqual(row['step'] * len(text), 1000)
            self.assertIsInstance(row['step'], int)

    def test_unsaid_and_repeated_labels_are_left_out_with_a_note(self):
        gone = [(text, notes) for text, rows, notes in self.rows() if not rows]
        self.assertEqual([text for text, _ in gone],
                         ['Sverdlovsk, 23 January 1959', 'Yuri Yudin', 'Kholat Syakhl, late February 1959'])
        self.assertTrue(all(notes for _, notes in gone))

    def test_a_title_card_moves_everything_with_it(self):
        plain, carded = self.rows(), self.rows(2.4)
        for (_, before, _), (_, after, _) in zip(plain[1:], carded[1:]):
            self.assertEqual([round(row['start'] + 2.4, 2) for row in before], [round(row['start'], 2) for row in after])

    def test_a_date_the_voice_contradicts_is_not_said(self):
        said = [('on', 0, 1), ('4', 1, 2), ('may', 2, 3), ('1960', 3, 4)]
        self.assertEqual(screen_text.date_said({'day': 4, 'month': 5, 'year': 1959}, said), [])
        self.assertTrue(screen_text.date_said({'day': 4, 'month': 5, 'year': 1960}, said))

    @staticmethod
    def said(label, text):
        """The spoken word a label comes up on, or None. The words are 0.35 s apart."""
        words = [{'word': word, 'start': n * 0.35, 'end': n * 0.35 + 0.3} for n, word in enumerate(text.split())]
        plan = {'card': 0, 'duration': len(words) * 0.35 + 4, 'segments': [{'index': 0, 'start': 0, 'end': len(words) * 0.35 + 1}]}
        rows, _ = screen_text.label_rows(plan, [{'caption': label}], words, STYLE)
        return next((n for n, word in enumerate(words) if rows and word['start'] >= rows[0]['start'] - 0.01), None)

    def test_words_that_only_look_like_a_date(self):
        for label, text, at in (
                ('May 1959', 'The storm may have hit them first. The case was closed in May 1959 for good.', 12),
                ('1 February 1959', 'In February it was the first time they slept high. On 1 February they climbed.', 11),
                ('2 February 1959', 'By February the second tent was gone and nobody knew.', None),
                ('19 May 1845', 'In May of the nineteenth century ships vanished. On 19 May 1845 they sailed.', 9),
                ('February 26, 1959', 'They found it on February 26, 1959 near the pass.', 4),
                ('26 Feb 1959', 'They found it on 26 February 1959 near the pass.', 4),
                ('12 February 1959', 'He promised a telegram by the twelfth of February at the latest.', 6),
                ('20 February 1959', 'It was already February. On the twentieth, the families asked for a search.', 6),
                ('Dyatlov Pass', 'It is Dyatlov\u2019s name that the pass has carried since.', 2)):
            self.assertEqual(self.said(label, text), at, text)

    def test_the_month_may_come_from_the_segment_before(self):
        text = 'It was already February in the city. On the twentieth, the families asked for a search.'
        words = [{'word': word, 'start': n * 0.35, 'end': n * 0.35 + 0.3} for n, word in enumerate(text.split())]
        plan = {'card': 0, 'duration': 12, 'segments': [{'index': 0, 'start': 0, 'end': 2.4}, {'index': 1, 'start': 2.4, 'end': 9}]}
        rows, _ = screen_text.label_rows(plan, [{}, {'caption': '20 February 1959'}], words, STYLE)
        self.assertEqual([row['start'] for row in rows], [3.15])

    def test_a_day_the_voice_never_says_is_left_off_the_stamp(self):
        plan = {'card': 0, 'duration': 20, 'segments': [{'index': 0, 'start': 0, 'end': 12}]}

        def shown(text):
            words = [{'word': word, 'start': n * 0.35, 'end': n * 0.35 + 0.3} for n, word in enumerate(text.split())]
            return screen_text.label_rows(plan, [{'caption': 'DECEMBER 4, 1872'}], words, STYLE)
        rows, notes = shown('In December 1872, a ship was found sailing the Atlantic with nobody aboard.')
        self.assertEqual([(row['text'], row['start']) for row in rows], [('DECEMBER 1872', 0.35)])
        self.assertIn('does not say the day', notes[0])
        self.assertEqual(shown('On 9 December 1872, a ship was found sailing with nobody aboard.')[0], [])
        self.assertEqual(shown('In December a ship was found sailing the Atlantic with nobody aboard.')[0], [])

    def test_a_label_says_nothing_the_voice_and_the_sources_do_not(self):
        plan = {'card': 0, 'duration': 20, 'segments': [{'index': 0, 'start': 0, 'end': 12}]}

        def shown(label, text, sources=None):
            words = [{'word': word, 'start': n * 0.35, 'end': n * 0.35 + 0.3} for n, word in enumerate(text.split())]
            return [row['text'] for row in screen_text.label_rows(plan, [{'caption': label}], words, STYLE, sources=sources)[0]]
        self.assertEqual(shown('Nine hikers missing', 'Then the hikers were missing for good.'), [])
        self.assertEqual(shown('9 hikers missing', 'Then nine hikers were missing for good.'), ['9 HIKERS MISSING'])
        self.assertEqual(shown('Captain Benjamin Briggs', 'Here Benjamin Briggs wrote his last entry.'), [])
        self.assertEqual(shown('Captain Benjamin Briggs', 'Here Benjamin Briggs wrote his last entry.', 'Its captain was Briggs.'),
                         ['CAPTAIN BENJAMIN BRIGGS'])
        line = 'On 25 November the last entry was made in the log.'
        self.assertEqual(shown('25 November 1872', line, 'The log ends on 25 November 1872.'), ['25 NOVEMBER 1872'])
        self.assertEqual(shown('25 November 1873', line, 'The log ends on 25 November 1872.'), ['25 NOVEMBER'])

    def test_without_word_times_the_caller_keeps_its_own(self):
        plan = {'card': 0, 'duration': 20, 'segments': [{'index': 0, 'start': 0, 'end': 8}]}
        self.assertIsNone(screen_text.label_rows(plan, [{'caption': '26 February 1959'}], [], STYLE))

    def test_no_style_and_held_reveals(self):
        plan = {'card': 0, 'duration': 20, 'segments': [{'index': 0, 'start': 0, 'end': 8}]}
        words, segments = WORDS[:20], [{'caption': '26 February 1959'}]
        self.assertIsNone(screen_text.label_rows(plan, segments, words, None))
        rows, _ = screen_text.label_rows(plan, segments, words, STYLE, quiet=[(3.0, 9.0)])
        self.assertLessEqual(rows[0]['end'], 3.0)

    def test_a_real_name_over_a_painting(self):
        rows = [{'text': 'YURI YUDIN', 'start': 1, 'end': 3}, {'text': 'IVDEL', 'start': 1, 'end': 3}]
        shots = [{'kind': 'picture', 'start': 0, 'end': 4}]
        self.assertEqual(screen_text.names_on_paintings(rows, shots, ['Yuri Yudin']), [0])
        self.assertEqual(screen_text.names_on_paintings(rows, [{**shots[0], 'real': {'kind': 'photo'}}], ['Yuri Yudin']), [])


class Captions(unittest.TestCase):
    cuts = [shot['start'] for shot in DATA['shots'][1:]]

    def test_no_flash_no_single_word_no_word_lost(self):
        made = screen_text.tidy_cues(CUES, STYLE, cuts=self.cuts)
        self.assertEqual(' '.join(cue['text'] for cue in made), ' '.join(cue['text'] for cue in CUES))
        for cue, after in zip(made, [*made[1:], None]):
            self.assertGreaterEqual(cue['end'] - cue['start'], 0.829, cue)
            self.assertGreater(len(cue['text'].split()), 1, cue)
            self.assertLessEqual(len(cue['text']), 42, cue)
            self.assertTrue(after is None or cue['end'] <= after['start'] + 1e-6, cue)
        weak = [cue['text'] for cue in made if screen_text._clean(cue['text'].split()[-1]) in screen_text.WEAK]
        self.assertEqual(weak, ['snow and poor visibility closed in.'])

    def test_no_style(self):
        self.assertIs(screen_text.tidy_cues(CUES, None), CUES)
        self.assertEqual(screen_text.emphasis(CUES, None), {})

    @staticmethod
    def spoken(lines, step=0.3, gap=0.35):
        words, at = [], 0.2
        for line in lines:
            for word in line.split():
                words.append({'word': word, 'start': at, 'end': at + step})
                at += step
            at += gap
        cue = {'start': 0.2, 'end': words[-1]['end'], 'text': ' '.join(word['word'] for word in words)}
        return screen_text.tidy_cues([cue], STYLE, words=words)

    def test_a_one_word_sentence_shares_a_caption(self):
        made = self.spoken(['The searchers looked for the others in the forest all through the night.', 'Nobody.',
                            'Then they went back down the slope to the river.'])
        self.assertTrue(all(len(cue['text'].split()) > 1 and cue['end'] - cue['start'] >= 0.829 for cue in made), made)

    def test_a_title_or_an_initial_ends_no_sentence(self):
        made = self.spoken(['Its branches were broken.', 'Dr. Boris Vozrozhdenny examined the four.', 'He came at 3 a.m. on the dot.'])
        self.assertFalse([cue for cue in made if cue['text'].endswith(('Dr.', 'a.m.'))], made)

    def test_a_caption_stays_half_a_second_when_nothing_follows(self):
        made = self.spoken(['They found the tent empty that day.', 'Nothing else was there to see.'], gap=2.0)
        self.assertAlmostEqual(made[0]['end'], 0.2 + 7 * 0.3 + 0.5, places=2)

    def test_emphasis_is_rare(self):
        chosen = screen_text.emphasis(CUES, STYLE, names=['Igor Dyatlov'])
        self.assertTrue(0 < len(chosen) <= 0.15 * len(CUES))
        self.assertIn('Dyatlov,', [CUES[number]['text'].split()[place] for number, place in chosen.items()])


CHAPTERS = [[line[3] for line in DATA['sentences'] if line[2] == number] for number in range(7)]


class Host(unittest.TestCase):
    def video(self, seed='34a0f272'):
        turns = host_plan.host_turns(CHAPTERS, STYLE, seed=seed)
        state = host_plan.HostState(STYLE, DATA['duration'] / 60, seed=seed, full_frame=host_plan.turn_seconds(turns, CHAPTERS))
        clips = {'talk': [f'talk-{n}' for n in range(4)], 'idle': [f'idle-{n}' for n in range(3)]}
        shown, plays = [], []
        for number, begin in enumerate(DATA['chapters'], 1):
            lines = [line for line in DATA['sentences'] if line[2] == number - 1]
            shots = []
            for shot in (shot for shot in DATA['shots'] if shot['chapter'] == number):
                place = max([n for n, line in enumerate(lines) if line[0] - 0.3 <= shot['start']] or [0])
                tail = 'tail' in shot['src']
                row = {'start': shot['start'] - begin, 'end': shot['end'] - begin, 'line': place,
                       'kind': 'presenter' if place in turns[number] and not tail else 'picture'}
                row.update({'real': {'kind': 'document'}} if shot['kind'] == 'archive' else {'chill': True} if 'chill' in shot['src']
                           else {'tail': True} if tail else {})
                shots.append(row)
            shots = host_plan.place_box(shots, STYLE, state, start=begin)
            words = [{'start': line[0] - begin, 'end': line[1] - begin} for line in lines]
            plays += [(begin + at, path) for at, path in host_plan.host_clips(shots, words, clips, STYLE, state, start=begin)]
            shown += [{**shot, 'start': shot['start'] + begin, 'end': shot['end'] + begin} for shot in shots]
        return turns, state, shown, plays

    def test_he_takes_only_lines_that_speak_to_the_viewer(self):
        turns = host_plan.host_turns(CHAPTERS, STYLE, seed='a')
        said = [CHAPTERS[number - 1][line] for number, lines in turns.items() for line in lines]
        self.assertEqual({line[:12] for line in said}, {'Why did nine', 'Why stop up ', 'Where were t', 'None of them'})
        self.assertIn('only 4 places', host_plan.turn_note(turns, 10, STYLE))
        self.assertIsNone(host_plan.host_turns(CHAPTERS, None))

    def test_what_counts_as_speaking_to_the_viewer(self):
        for line, kind in (('Imagine that cold.', 'address'), ("Now here's the thing.", 'address'), ('Would you stay?', 'address'),
                           ('Why stop up here?', 'question'), ("He asked: 'Where are you going?'", ''), ('They left at dawn.', '')):
            self.assertEqual(host_plan.host_line(line), kind, line)

    def test_a_long_line_is_cut_between_its_sentences(self):
        words = [{'word': word, 'start': 10 + n * 0.4, 'end': 10.35 + n * 0.4} for n, word in
                 enumerate('Where were they? And with no one else there, what would the investigators finally blame?'.split())]
        shots = [{'start': 9.9, 'end': 16.6, 'kind': 'presenter'}, {'start': 16.6, 'end': 20, 'kind': 'picture', 'corner': False}]
        made = host_plan.zooms(shots, STYLE, words=words)
        self.assertEqual([(shot['start'], shot.get('zoom')) for shot in made], [(9.9, 1.0), (11.1333, 1.12), (16.6, None)])
        clips = {'talk': ['a', 'b', 'c'], 'idle': ['d']}
        plays = host_plan.host_clips(made, words, clips, STYLE, host_plan.HostState(STYLE, 10))
        self.assertEqual([at for at, _ in plays[:2]], [9.9, 11.1333])
        self.assertEqual(len({path for _, path in plays}), len(plays))
        long = [['It was quiet that night.'] * 3 + ['You would have to walk for hours through the deep snow and the wind and the dark to get there.'],
                ['The end came later.']]
        self.assertEqual(host_plan.host_turns(long, STYLE)[1], set())  # Over one clip, and no place to cut.

    def test_the_box_keeps_off_the_best_real_photo(self):
        shots = [{'start': n * 4.0, 'end': n * 4.0 + 4, 'kind': 'clip', 'real': {'kind': 'photo', 'score': n == 7}} for n in range(40)]
        for seed in range(20):
            state = host_plan.HostState(STYLE, 10, seed=seed, full_frame=20)
            self.assertFalse(host_plan.place_box(shots, STYLE, state, start=60)[7]['corner'])

    def test_a_twenty_minute_video_still_has_him(self):
        shots = [{'start': n * 4.0, 'end': n * 4.0 + 4, 'kind': 'picture'} for n in range(300)]
        state = host_plan.HostState(STYLE, 20, full_frame=40)
        on = [shot for shot in host_plan.place_box(shots, STYLE, state) if shot['corner']]
        self.assertGreater(len(on) * 4 / 1200, 0.05)
        self.assertIn('only 7 clips', state.notes[0])

    def test_a_script_full_of_address_stays_within_the_share(self):
        chapters = [['You wake in the cold and the tent is dark.' if n % 3 == 0 else 'The wind moved over the empty slope all night.'
                     for n in range(24)] for _ in range(7)]
        turns = host_plan.host_turns(chapters, STYLE, seed='a')
        self.assertTrue(4 <= sum(map(len, turns.values())) <= 12)
        opened = [number for number, lines in turns.items() if 0 in lines]
        self.assertLessEqual(len(opened), 3)
        self.assertTrue(all(b - a > 1 for a, b in zip(opened, opened[1:])))
        self.assertNotIn(0, turns[1])  # The cold open is pictures.

    def test_the_box_visits_and_keeps_off_the_evidence(self):
        _, _, shown, _ = self.video()
        on = [shot for shot in shown if shot['kind'] != 'presenter' and shot['corner']]
        self.assertTrue(all(not host_plan.box_off(shot, STYLE) and shot['start'] >= 6.0 for shot in on))
        share = sum(shot['end'] - shot['start'] for shot in on) / DATA['duration']
        self.assertTrue(0.12 <= share <= 0.20, share)
        visits = []
        for shot in on:
            if visits and abs(visits[-1][1] - shot['start']) < 0.01:
                visits[-1][1] = shot['end']
            else:
                visits.append([shot['start'], shot['end']])
        self.assertTrue(4 <= len(visits) <= 9)
        self.assertTrue(all(8.0 - 1e-6 <= end - start <= 25 for start, end in visits), visits)

    def test_no_clip_more_than_four_times_and_the_same_seed_is_the_same_video(self):
        _, state, _, plays = self.video()
        self.assertLessEqual(max(state.uses.values()), 4)
        for seed in range(8):
            self.assertEqual(self.video(str(seed))[1].notes, [])  # No clip again within 60 s.
        self.assertEqual(plays, self.video()[3])
        self.assertNotEqual(plays, self.video('other')[3])

    def test_no_style(self):
        shots = [{'start': 0, 'end': 9, 'kind': 'picture', 'corner': True}]
        self.assertIs(host_plan.place_box(shots, None), shots)
        self.assertIsNone(host_plan.host_clips(shots, [], {}, None, None))
        self.assertIs(host_plan.zooms(shots, None), shots)


class Budget(unittest.TestCase):
    def events(self, seed):
        rng = random.Random(seed)
        return [{'kind': kind, 'at': rng.uniform(0, 600)} for kind, count in
                (('zoom_punch', 10), ('dissolve', 8), ('number_callout', 30), ('full_reveal', 2), ('boom', 20), ('stamp', 12),
                 ('burst', 3), ('document', 4)) for _ in range(count)]

    def test_everything_at_its_own_cap_comes_out_within_the_budget(self):
        heavy = set(STYLE['long']['budget']['heavy'])
        for seed in range(40):
            events = self.events(seed)
            kept, dropped = budget.edit_budget(events, STYLE, end=600)
            self.assertEqual(len(kept) + len(dropped), len(events))
            times = [event['at'] for event in kept if event['kind'] in heavy]
            self.assertLessEqual(len(times), 14)
            soft = [n for n in range(len(times) - 2) if times[n + 2] - times[n] < 30]
            self.assertEqual(soft, [])
            self.assertLessEqual(sum(event['kind'] == 'boom' for event in kept), 12)
            self.assertEqual({kind: sum(event['kind'] == kind for event in kept) for kind in ('full_reveal', 'document')},
                             {'full_reveal': 2, 'document': 4})

    def test_reveals_that_must_stay_do_not_stop_the_rest(self):
        events = [{'kind': 'full_reveal', 'at': at} for at in (40, 45, 50)] + [{'kind': 'zoom_punch', 'at': 300 + n} for n in range(6)]
        kept, _ = budget.edit_budget(events, STYLE, end=600)
        self.assertEqual([event['kind'] for event in kept].count('zoom_punch'), 2)

    def test_chapters_share_it(self):
        heavy, carry, kept = set(STYLE['long']['budget']['heavy']), {}, []
        for number in range(7):
            start, end = number * 600 / 7, (number + 1) * 600 / 7
            kept += budget.edit_budget([event for event in self.events(1) if start <= event['at'] < end], STYLE, start=start,
                                       end=end, carry=carry)[0]
        self.assertLessEqual(sum(event['kind'] in heavy for event in kept), 14)

    def test_no_style_or_no_budget_drops_nothing(self):
        for style in (None, editstyle.load('explainer')):
            self.assertEqual(budget.edit_budget(self.events(2), style, end=600)[1], [])

    def test_reveals_are_rationed_and_never_the_same(self):
        rng = random.Random(5)
        for seed in range(200):
            beats = [{'at': at, 'victim': rng.random() < 0.3, 'document': rng.random() < 0.4}
                     for at in sorted(rng.uniform(20, 560) for _ in range(rng.randint(1, 6)))]
            strongest = rng.randrange(len(beats))
            beats[strongest]['strongest'] = True
            rows = budget.treat_reveals(beats, 10, STYLE, seed=seed)
            full = [n for n, row in enumerate(rows) if row['treatment'] == 'full']
            self.assertLessEqual(len(full), 2)
            self.assertIn(strongest, full)
            light = [row['elements'] for row in rows if row['treatment'] == 'light']
            self.assertEqual(len(light), len(set(light)))
            self.assertLessEqual(sum(row['burst'] for row in rows), 1)
            self.assertFalse(any((row['burst'] or row['boom_delay']) and beat['victim'] for row, beat in zip(rows, beats)))
        self.assertIsNone(budget.treat_reveals([{'at': 1}], 10, None))


if __name__ == '__main__':
    unittest.main()
