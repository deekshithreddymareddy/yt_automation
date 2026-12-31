"""The cards of a long video and the bed it ends on (youtuber/cards.py, cards_map.py, cards_plan.py; hooks H9 and H11).

Offline, no model, no key. The drawing is checked on single frames (film is replaced); one card is really encoded. The map
is drawn from invented land in Natural Earth's file format, made here: the tests never read assets/map/."""
import copy
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import zipfile

import cv2
import numpy as np

from youtuber import cards, cards_map, cards_plan, editstyle
from youtuber.budget import edit_budget
from youtuber.editcheck import kind_of, shot_rows

STYLE = editstyle.load('unsolved_mystery')
# From the Wikipedia article "Dyatlov Pass incident" (CC BY-SA), shortened.
CASE = '''The temperature was low, about −25 to −30 °C (−13 to −22 °F) with a storm blowing. Yudin speculated, "Dyatlov probably
did not want to lose the altitude they had gained, or he decided to practice camping on the mountain slope." On 28 January
one member, Yuri Yudin, turned back.'''
QUOTE = 'Dyatlov probably did not want to lose the altitude they had gained, or he decided to practice camping on the mountain slope.'
SOURCE = 'Wikipedia, “Dyatlov Pass incident”'


def spoken(*texts, start=0.0, gap=0.6, pace=2.5):
    """Lines and words with times, as voice.narrate returns them."""
    lines, words, at = [], [], start
    for index, text in enumerate(texts):
        said = text.split()
        length = len(said) / pace
        lines.append({'index': index, 'text': text, 'start': round(at, 3), 'end': round(at + length, 3)})
        words += [{'text': word, 'start': at + place / pace, 'end': at + (place + 1) / pace, 'line': index}
                  for place, word in enumerate(said)]
        at += length + gap
    return lines, words


class Folder(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def frames(self, make, *times):
        """The frames a card would write, without the encoder."""
        seen = {}

        def film(output, seconds, frame_at):
            seen.update({at: frame_at(at).copy() for at in times or (0.0, seconds / 2, seconds)})
            return output

        with mock.patch.object(cards, 'film', film), mock.patch.object(cards_map, 'film', film):
            made = make()
        return made, list(seen.values())

    def photo(self, name='real.jpg', wide=1600, high=1000):
        y, x = np.mgrid[0:high, 0:wide]
        picture = np.stack([(x / 7 + y / 11) % 200 + 40, (x / 13) % 180 + 50, (y / 9) % 190 + 40], axis=-1).astype(np.uint8)
        path = self.folder / name
        cv2.imwrite(str(path), picture)
        return path

    def assertReadable(self, made, frames):
        self.assertGreaterEqual(made['contrast'], 4.5)
        for left, top, right, bottom in made['boxes']:
            self.assertGreaterEqual(left, 40)
            self.assertGreaterEqual(top, 50)
            self.assertLessEqual(right, cards.WIDTH - 40)
            self.assertLessEqual(bottom, cards.HEIGHT - 50 if made['captions'] == 'hide' else cards.CAPTION_TOP + 20)
        for frame in frames:
            self.assertEqual(frame.shape, (1080, 1920, 3))
            self.assertGreaterEqual(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean(), 22)  # GR3: never near-black.


class NoStyle(Folder):
    def test_without_a_style_nothing_is_drawn_or_changed(self):
        out = self.folder / 'x.mp4'
        self.assertIsNone(cards.number_card('9', 'hikers', 3, None, out))
        self.assertIsNone(cards.quote_card(QUOTE, '', '', None, None, out, sources=CASE, source_line=SOURCE))
        self.assertIsNone(cards.timeline_card([{'date': '1 May 1959'}], 0, 4, None, out))
        self.assertIsNone(cards.document_card('missing.jpg', '', 5, None, out))
        self.assertIsNone(cards.map_card([], None, 6, None, out))
        self.assertIsNone(cards.end_bed(None, 15, None, out))
        self.assertIsNone(cards.end_times(600.0, None))
        self.assertFalse(out.exists())
        lines, words = spoken('Minus thirty, in a storm.')
        self.assertEqual(cards_plan.plan_interrupts(lines, words, None, {}, None, sources=CASE), [])
        self.assertEqual(cards_plan.make_cards([{'type': 'number'}], self.folder, None), [])
        shots = [{'start': 0.0, 'end': 5.0, 'kind': 'picture', 'file': 'a.png', 'line': 0}]
        self.assertIs(cards.end_shots(shots, None, None), shots)
        self.assertEqual(cards.insert_cards(shots, None), shots)


class Drawing(Folder):
    def test_a_number_is_readable_moves_and_is_the_same_every_time(self):
        make = lambda: cards.number_card('-30', '°C', 3, STYLE, self.folder / 'n.mp4', note='on the slope', seed=4)
        made, frames = self.frames(make)
        self.assertReadable(made, frames)
        self.assertEqual(made['card'], 'number_card')
        self.assertGreater(np.abs(frames[1].astype(int) - frames[2]).mean(), 0.15)  # The plate never stands still.
        again = self.frames(make)[1]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(frames, again)))

    def test_a_number_stays_readable_on_a_white_picture(self):
        made, frames = self.frames(lambda: cards.number_card('1.5', 'km', 3, STYLE, self.folder / 'n.mp4', before='about',
                                                             picture=np.full((900, 1600, 3), 250, np.uint8)))
        self.assertReadable(made, frames)

    def test_only_a_number_goes_on_a_number_card(self):
        with self.assertRaises(cards.CardError):
            cards.number_card('many', 'hikers', 3, STYLE, self.folder / 'n.mp4')

    def test_a_quote_must_be_in_the_sources_and_print_its_source(self):
        out = self.folder / 'q.mp4'
        good = dict(sources=CASE, source_line=SOURCE)
        for quote, more in ((QUOTE.replace('probably', 'surely'), good), (QUOTE, {**good, 'source_line': ' '}),
                            (QUOTE, {**good, 'sources': ''}), ('It was empty.', good)):
            with self.assertRaises(cards.QuoteError):
                cards.quote_card(quote, '', '', None, STYLE, out, **more)
        with self.assertRaises(cards.QuoteError):
            cards.quote_card(QUOTE, 'Boris Nobody', '', None, STYLE, out, **good)

    def test_a_name_far_from_the_words_in_the_source_is_not_their_speaker(self):
        source = CASE + ' word' * 90 + ' Igor Dyatlov led the group.'
        self.assertTrue(cards.said_by(QUOTE, 'Yuri Yudin', source))
        self.assertFalse(cards.said_by(QUOTE, 'Boris Slobtsov', source))
        self.assertFalse(cards.said_by("one member, Yuri Yudin, turned back", 'Igor Kholat', {'text': source}))
        with self.assertRaises(cards.QuoteError):
            cards.quote_card(QUOTE, 'Igor Slobtsov', '', None, STYLE, self.folder / 'q.mp4', sources=source + ' Slobtsov', source_line=SOURCE)

    def test_nothing_comes_in_as_a_card_ends(self):
        out = self.folder / 'x.mp4'
        with self.assertRaises(cards.CardError):
            cards.quote_card(QUOTE, '', '', [0.0, 5.5], STYLE, out, sources=CASE, source_line=SOURCE, seconds=6)
        with self.assertRaises(cards.CardError):
            cards.timeline_card([{'date': '1 May 1959', 'at': 0}, {'date': '2 May 1959', 'at': 5.5}], 0, 6, STYLE, out)
        self.assertFalse(out.exists())

    def test_a_quote_comes_in_by_phrase(self):
        parts = cards.phrases(QUOTE)
        self.assertEqual(' '.join(parts), QUOTE)
        self.assertEqual(len(parts), 2)
        made, frames = self.frames(lambda: cards.quote_card(QUOTE, 'Yuri Yudin', '', [0.2, 4.0], STYLE, self.folder / 'q.mp4',
                                                            sources=CASE, source_line=SOURCE, seconds=9), 0.0, 3.0, 8.0)
        self.assertReadable(made, frames)
        self.assertEqual(made['captions'], 'hide')
        bright = [(frame[180:760] > 200).all(axis=2).sum() for frame in frames]
        self.assertLess(bright[0], 50)
        self.assertGreater(bright[2], bright[1] * 1.5)

    def test_phrase_times_follow_the_narration(self):
        lines, words = spoken('He could only guess.', "'" + QUOTE[:-1] + ".'")
        times = cards.phrase_times(QUOTE, words, lines[1]['start'])
        self.assertAlmostEqual(times[0], 0.0, places=2)
        self.assertAlmostEqual(times[1], 12 / 2.5, places=2)
        self.assertIsNone(cards.phrase_times(QUOTE, words[:6]))

    def test_a_timeline_never_shows_a_date_before_it_is_said(self):
        dates = [{'date': '23 January 1959', 'label': 'They leave Sverdlovsk', 'at': 0.2},
                 {'date': '28 January 1959', 'label': 'Yuri Yudin turns back', 'at': 4.0}]
        made, frames = self.frames(lambda: cards.timeline_card(dates, 0, 8, STYLE, self.folder / 't.mp4'), 2.5, 3.8, 7.5)
        self.assertReadable(made, frames)
        right = [(frame[400:800, 900:] > 190).all(axis=2).sum() for frame in frames]
        self.assertLess(right[1], 60)
        self.assertGreater(right[2], 1500)
        for bad in ([dates[1], dates[0]], [{'date': 'some day', 'label': ''}], []):
            with self.assertRaises(cards.CardError):
                cards.timeline_card(bad, 0, 8, STYLE, self.folder / 't.mp4')

    def test_a_page_is_whole_first_and_marked_only_where_told(self):
        page = np.full((1500, 1000, 3), (205, 232, 238), np.uint8)
        page[600:620, 120:880] = 30
        path = self.folder / 'page.png'
        cv2.imwrite(str(path), page)
        region = [(0.1, 0.39, 0.9, 0.425)]

        def yellow(frame):
            blue, green, red = (frame[..., n].astype(int) for n in range(3))
            return ((red - blue > 70) & (green > 120)).sum()

        def draw(**more):
            return self.frames(lambda: cards.document_card(path, 'The page named nothing', 7, STYLE, self.folder / 'd.mp4',
                                                           source_line='Case file, page 1', **more), 0.5, 6.8)
        made, frames = draw(regions=region, highlight=True)
        self.assertReadable(made, frames)
        self.assertGreater(yellow(frames[1]), 15000)
        self.assertLess(frames[0][500, 200].mean(), 90)  # The plate is seen around the whole page.
        self.assertLess(yellow(draw(regions=region)[1][1]), 500)  # The style's highlight is off until asked for.
        made, frames = draw()
        self.assertFalse(made['highlighted'])
        with self.assertRaises(cards.QuoteError):
            cards.document_card(path, 'Words', 7, STYLE, self.folder / 'd.mp4')  # No source to print.
        with self.assertRaises(cards.QuoteError):
            cards.document_card(path, 'Invented words here', 7, STYLE, self.folder / 'd.mp4', source_line='x', sources=CASE)

    def test_a_wide_page_stays_beside_its_line(self):
        path = self.folder / 'wide.png'
        cv2.imwrite(str(path), np.full((700, 1100, 3), 235, np.uint8))
        made, frames = self.frames(lambda: cards.document_card(path, 'The page named nothing', 10, STYLE, self.folder / 'd.mp4',
                                                               source_line='Case file'), 0.5, 10.0)
        left = min(box[0] for box in made['boxes'])
        self.assertLess(frames[1][200:900, left - 12:left - 2].mean(), 90)  # The plate, not the page, is at the text's edge.
        rows = np.flatnonzero(frames[1][:, 600].min(axis=1) > 150)
        self.assertTrue(abs((rows[0] + rows[-1]) / 2 - 540) < 25 and rows[0] > 60)  # Whole, and in the middle.

    def test_a_quote_is_found_on_a_page_or_not_at_all(self):
        printed = 'the deaths were caused by a compelling natural force which the group was unable to overcome'.split()
        words = [{'line': index // 6, 'text': word, 'box': (0.1 * (index % 6), 0.1 * (index // 6), 0.1 * (index % 6) + 0.08,
                                                            0.1 * (index // 6) + 0.05)} for index, word in enumerate(printed)]
        found = cards.locate_quote('a compelling natural force which the group', words)
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(found[0][0], 0.5)
        self.assertIsNone(cards.locate_quote('no one was ever charged with it', words))
        self.assertIsNone(cards.locate_quote('a compelling natural force', []))

    def test_a_letter_the_font_lacks_stops_the_card(self):
        with self.assertRaises(cards.CardError):
            cards.set_text('नमस्ते', cards.font('words', 40))
        self.assertEqual(cards.set_text("the group's", cards.font('words', 40)), 'the group’s')

    def test_the_file_plays_as_a_clip(self):
        from presenter import Clip
        made = cards.number_card('9', 'hikers', 0.5, STYLE, self.folder / 'n.mp4')
        video = cv2.VideoCapture(made['file'])
        self.assertEqual((video.get(3), video.get(4), video.get(5), video.get(7)), (1920, 1080, 30, round((0.5 + cards.SPARE) * 30)))
        video.release()
        clip = Clip(made['file'])
        self.assertEqual(clip.frame(0.4).shape, (1080, 1920, 3))
        clip.close()


class Ending(Folder):
    def test_the_times_leave_a_full_bed(self):
        for genre in ('unsolved_mystery', 'true_crime', 'fear', 'explainer'):
            times = cards.end_times(590.0, editstyle.load(genre))
            self.assertEqual(times['picture'][0], 590.5)
            self.assertTrue(3 <= times['picture'][1] - times['picture'][0] <= 6)
            self.assertTrue(12 <= times['bed_seconds'] <= 20)
            self.assertAlmostEqual(times['duration'], times['bed'][1])
        self.assertAlmostEqual(cards.end_times(590.0, STYLE)['duration'], 609.0)

    def test_the_bed_is_never_a_recent_picture_a_person_or_a_page(self):
        row = lambda name, **more: {'file': name, 'width': 1600, 'height': 1000, 'kind': 'photo', 'end': None, **more}
        pictures = [row('recent.jpg', end=570.0), row('old.jpg', end=100.0), row('face.jpg', person=True), row('page.jpg', kind='document'),
                    row('ai.png', painted=True), row('tall.jpg', height=2400), row('unused.jpg')]
        self.assertEqual(cards.end_source(pictures, 600.0)['file'], 'unused.jpg')
        self.assertEqual(cards.end_source(pictures[:6], 600.0)['file'], 'old.jpg')
        self.assertIsNone(cards.end_source(pictures[:1] + pictures[2:6], 600.0))
        self.assertEqual(cards.end_source(pictures, 600.0, final='unused.jpg')['file'], 'old.jpg')

    def test_the_bed_moves_to_its_last_frame_and_is_never_black(self):
        for source in (self.photo(), None):
            made, frames = self.frames(lambda: cards.end_bed(source, 15, STYLE, self.folder / 'b.mp4'), 0.0, 14.0, 15.0)
            self.assertGreater(np.abs(frames[1].astype(int) - frames[2]).mean(), 0.1)
            for frame in frames:
                self.assertTrue(30 <= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() <= 75)
        with self.assertRaises(cards.CardError):
            cards.end_bed(None, 9, STYLE, self.folder / 'b.mp4')

    def test_a_picture_that_cannot_be_read_gives_the_plain_bed(self):
        (self.folder / 'broken.jpg').write_bytes(b'no picture')
        for name in ('broken.jpg', 'missing.jpg'):
            made, frames = self.frames(lambda: cards.end_bed(self.folder / name, 15, STYLE, self.folder / 'b.mp4'))
            self.assertEqual((made['card'], made['picture'], len(frames)), ('end_bed', '', 3))

    def test_the_bed_follows_a_tail_that_cap_holds_cut_up(self):
        from presenter import cap_holds
        times = cards.end_times(20.0, STYLE)
        shots = cap_holds([{'start': 0.0, 'end': 5.0, 'kind': 'picture', 'file': 'a.png', 'line': 0},
                           {'start': 5.0, 'end': 20.5, 'kind': 'presenter'},
                           {'start': 20.5, 'end': times['duration'], 'kind': 'picture', 'file': 'b.png', 'line': 1, 'corner': False, 'tail': True}])
        done = cards.end_shots(shots, {'card': 'end_bed', 'file': 'bed.mp4', 'seconds': times['bed_seconds'], 'reason': 'end_bed'}, times)
        self.assertEqual([(shot['start'], shot['end']) for shot in done[-2:]], [(20.5, 24.5), (24.5, 39.0)])
        self.assertTrue(all(abs(a['end'] - b['start']) < 1e-6 for a, b in zip(done, done[1:])))

    def test_the_tail_becomes_a_picture_and_a_bed(self):
        times = cards.end_times(20.0, STYLE)
        bed = {'card': 'end_bed', 'file': 'bed.mp4', 'seconds': times['bed_seconds'], 'reason': 'end_bed'}
        shots = [{'start': 0.0, 'end': 15.0, 'kind': 'picture', 'file': 'a.png', 'line': 0, 'corner': True},
                 {'start': 15.0, 'end': 20.5, 'kind': 'presenter'},
                 {'start': 20.5, 'end': 39.0, 'kind': 'picture', 'file': 'b.png', 'line': 1, 'corner': False, 'tail': True}]
        before = copy.deepcopy(shots)
        done = cards.end_shots(shots, bed, times)
        self.assertEqual(shots, before)
        self.assertEqual([(shot['start'], shot['end']) for shot in done], [(0.0, 15.0), (15.0, 20.5), (20.5, 24.5), (24.5, 39.0)])
        self.assertEqual((done[-1]['card'], done[-1]['line'], done[-1]['corner']), ('end_bed', 1, False))
        self.assertEqual(kind_of(done[-1]), 'end_bed')
        done = cards.end_shots(shots[:2] + [{**shots[2], 'tail': False, 'start': 17.0}], bed, times)  # One shot to the end.
        self.assertEqual((done[-2]['start'], done[-2]['end'], done[-2]['corner']), (17.0, 24.5, False))


class ShotList(unittest.TestCase):
    def shots(self):
        return [{'start': 0.0, 'end': 5.0, 'kind': 'picture', 'file': 'a.png', 'line': 0},
                {'start': 5.0, 'end': 12.0, 'kind': 'clip', 'file': 'b.mp4', 'skip': 0.5, 'line': 1, 'stock': {'id': 1}},
                {'start': 12.0, 'end': 16.0, 'kind': 'picture', 'file': 'c.png', 'line': 2, 'chill': True}]

    def card(self, start, end):
        return cards.card_shot({'card': 'number_card', 'file': 'n.mp4', 'seconds': end - start, 'reason': 'number_callout'}, start, 1)

    def test_a_card_is_cut_in_without_gaps(self):
        for start, end in ((5.0, 12.0), (6.5, 9.0), (4.6, 11.5), (5.3, 9.0), (0.0, 3.0)):
            before = self.shots()
            done = cards.insert_cards(before, [self.card(start, end)])
            self.assertEqual(before, self.shots())
            self.assertEqual(sum('card' in shot for shot in done), 1)
            self.assertEqual((done[0]['start'], done[-1]['end']), (0.0, 16.0))
            self.assertTrue(all(abs(a['end'] - b['start']) < 1e-6 for a, b in zip(done, done[1:])))
            self.assertTrue(all(shot['end'] - shot['start'] >= 1.2 for shot in done))
        done = cards.insert_cards(self.shots(), [self.card(6.5, 9.0)])
        self.assertEqual(done[3]['skip'], 4.5)  # The stock clip goes on where it would have been.

    def test_a_held_reveal_and_another_card_are_never_cut(self):
        self.assertEqual(cards.insert_cards(self.shots(), [self.card(11.0, 14.0)]), self.shots())
        done = cards.insert_cards(self.shots(), [self.card(5.0, 9.0), self.card(8.0, 10.0)])
        self.assertEqual(sum('card' in shot for shot in done), 1)

    def test_a_picture_comes_back_closer_after_a_card(self):
        done = cards.insert_cards([{'start': 0.0, 'end': 10.0, 'kind': 'picture', 'file': 'a.png', 'line': 0}], [self.card(3.0, 6.0)])
        self.assertEqual([(shot['start'], shot.get('framing'), shot.get('tight')) for shot in done], [(0.0, None, None), (3.0, None, None), (6.0, 1.32, True)])
        page = [{'start': 0.0, 'end': 10.0, 'kind': 'picture', 'file': 'a.png', 'line': 0, 'real': {'kind': 'document'}}]
        self.assertEqual(cards.insert_cards(page, [self.card(3.0, 6.0)]), page)  # A page has one framing: it is not split.

    def test_only_a_quote_covers_a_person(self):
        shots = [{'start': 0.0, 'end': 9.0, 'kind': 'picture', 'file': 'p.jpg', 'line': 0, 'real': {'is_person': True, 'kind': 'portrait'}}]
        self.assertEqual(cards.insert_cards(shots, [self.card(2.0, 9.0)]), shots)
        done = cards.insert_cards(shots, [{**self.card(2.0, 9.0), 'card': 'quote_card'}])
        self.assertEqual([shot.get('card') for shot in done], [None, 'quote_card'])

    def test_a_stock_clip_never_goes_on_past_its_end(self):
        shots = [{'start': 0.0, 'end': 10.0, 'kind': 'clip', 'file': 's.mp4', 'skip': 0.5, 'line': 0, 'stock': {'duration': 8.0}}]
        later = cards.insert_cards(shots, [self.card(2.0, 6.0)])[-1]
        self.assertEqual((later['skip'], later['framing']), (3.9, 1.32))

    def test_a_card_kept_longer_does_not_freeze(self):
        done = cards.insert_cards([{'start': 0.0, 'end': 10.0, 'kind': 'picture', 'file': 'a.png', 'line': 0}], [self.card(3.0, 8.9)])
        self.assertEqual(done[-1]['end'], 10.0)
        self.assertLessEqual(done[-1]['end'] - 8.9, cards.SPARE)

    def test_the_edit_check_and_the_budget_know_the_cards(self):
        shot = self.card(5.0, 8.0)
        self.assertEqual(shot_rows([shot], ['a', 'b'])[0]['source'], 'number')
        self.assertEqual({kind_of({'card': name + '_card'}) for name in ('number', 'quote', 'timeline', 'document', 'map')},
                         {'number', 'quote', 'timeline', 'document', 'map'})
        events = [{'kind': kind, 'at': 100.0 * place} for place, kind in enumerate(cards_plan.EVENTS.values(), 1)]
        self.assertEqual(len(edit_budget(events, STYLE, end=600.0)[0]), 5)

    def test_captions_hide_only_under_their_own_words(self):
        quote = cards.card_shot({'card': 'quote_card', 'file': 'q.mp4', 'seconds': 8, 'reason': 'quote', 'text': QUOTE,
                                 'captions': 'hide'}, 10.0, 1)
        cues = [{'start': 8.0, 'end': 10.4, 'text': 'could offer only a guess.'}, {'start': 10.5, 'end': 13.0, 'text': "'Dyatlov probably did not want"},
                {'start': 20.0, 'end': 22.0, 'text': 'the mountain slope.'}]
        self.assertEqual(cards.hide_captions(cues, [quote]), [cues[0], cues[2]])
        self.assertEqual(cards.hide_captions(cues, None), cues)


class Reading(unittest.TestCase):
    def test_numbers(self):
        def get(line):
            found = cards_plan.spoken_number(line, CASE)
            return found and (found['before'], found['text'], found['unit'], found['note'])
        self.assertEqual(get('Minus thirty, in a storm.'), ('', '−30', '°C', ''))
        self.assertIsNone(cards_plan.spoken_number('Minus thirty, in a storm.', 'It was cold.'))  # No unit in the sources.
        self.assertIsNone(get('It was minus forty that night.'))  # Not the sources' number.
        self.assertEqual(get('The memorial stands 500 metres from the camp.'), ('', '500', 'metres', 'from the camp'))
        self.assertEqual(get('It was about a kilometre and a half below.'), ('about', '1.5', 'km', 'below'))
        self.assertEqual(get('Under nearly four metres of snow, they stopped.'), ('nearly', '4', 'metres', 'of snow'))
        self.assertEqual(get('The tent belonged to nine ski hikers.'), ('', '9', 'ski hikers', ''))
        for line in ('On 26 February 1959, a searcher found a tent.', 'In 2019 they reopened the case.', 'None of the nine came home.',
                     'Four bodies lay 75 metres away.', 'Around minus twenty-five to thirty degrees.', 'Five weeks earlier, they left.',
                     'Why did nine hikers leave?', 'At 630 metres they found Zinaida Kolmogorova.', 'He was 23 years old.'):
            self.assertIsNone(get(line), line)

    def test_a_number_is_whole_or_there_is_none(self):
        def get(line):
            found = cards_plan.spoken_number(line, CASE)
            return found and (found['text'], found['unit'])
        for line, want in (('The camp stood two hundred and fifty metres up.', ('250', 'metres')), ('It ran a hundred and fifty kilometres.', ('150', 'km')),
                           ('It rises two thousand five hundred metres.', ('2,500', 'metres')), ('It lay twenty five metres off.', ('25', 'metres')),
                           ('It ran five point two kilometres.', ('5.2', 'km')), ('It weighed one and a half tonnes.', ('1.5', 'tonnes')),
                           ('Winds of forty kilometres an hour hit them.', ('40', 'km/h')), ('Winds of 90 miles per hour.', ('90', 'mph')),
                           ('It was thirty degrees below zero.', ('−30', '°C')), ('It fell one thousand feet.', ('1,000', 'feet'))):
            self.assertEqual(get(line), want, line)
        for line in ('He walked ten kilometres a day.', 'They were not 9 hikers.', 'Nearly half of 20 kilometres was ice.', 'It was fifty by twenty metres.',
                     'It lay 3.5 million kilometres away.', 'The slope was only thirty degrees.', 'It was thirty degrees.',
                     'Under nearly four metres of snow, they found the last four of the nine.', 'In nineteen fifty nine hikers came.'):
            self.assertIsNone(get(line), line)

    def test_a_line_about_a_person_gets_no_number(self):
        lines, words = spoken('The probes reached Rustem Slobodin at about 480 metres.', 'Slobodin lay 480 metres away.', 'The camp was 500 metres away.')
        rows = cards_plan.candidates(lines, words, STYLE, sources=CASE)
        self.assertEqual([row['args']['text'] for row in rows], ['500'])
        self.assertEqual(cards_plan.named_people(['Nine from the Ural Polytechnical Institute', 'In May Ivdel', 'On Kholat Syakhl'],
                                                 places=[{'name': 'Kholat Syakhl'}]), set())

    def test_a_quote_with_an_apostrophe_is_whole(self):
        self.assertEqual(cards_plan.spoken_quote("They wrote 'the hikers' tent was cut open from the inside' and left."),
                         "the hikers' tent was cut open from the inside")
        self.assertEqual(cards_plan.spoken_quote("They wrote 'the hikers' tent was cut open from the inside'.", sources=CASE), '')

    def test_dates_and_their_labels(self):
        read = lambda line, year=1959: (lambda found: found and (found['text'], cards_plan.date_label(line, found)))(
            cards_plan.spoken_date(line, year))
        self.assertEqual(read('On 25 January they reached Ivdel by train.'), ('25 January 1959', 'They reached Ivdel by train'))
        self.assertEqual(read('On 27 January they left the road behind and set off on skis, into forest and deep snow.'),
                         ('27 January 1959', 'They left the road behind'))
        self.assertEqual(read('The tent was found on February 26, 1959.', 0), ('26 February 1959', 'The tent was found'))
        self.assertEqual(read('He would write by the twelfth of February.'), ('12 February 1959', ''))  # It did not happen then.
        self.assertIsNone(read('On 25 January they left.', 0))  # No year: no guess.
        self.assertIsNone(read('Through March and April, the search went on.'))

    def test_wikipedia_coordinates(self):
        answer = {'query': {'redirects': [{'from': 'Sverdlovsk', 'to': 'Yekaterinburg'}], 'pages': [
            {'title': 'Yekaterinburg', 'coordinates': [{'lat': 56.8356, 'lon': 60.6128, 'globe': 'earth'}]},
            {'title': 'Nowhere'}, {'title': 'Crater', 'coordinates': [{'lat': 1, 'lon': 1, 'globe': 'moon'}]}]}}
        self.assertEqual(cards_plan.places_from_answer(answer), [{'name': 'Sverdlovsk', 'lat': 56.8356, 'lon': 60.6128}])
        self.assertEqual(cards_plan.places_from_answer({}), [])


class OnlyWhatIsSaid(unittest.TestCase):
    """A card never shows what neither the voice nor the sources say, and never stays into the next sentence."""
    FILL = 'The search went on along the ridge while the wind pushed at the ropes and the men said little.'
    PLACES = [{'name': 'Ivdel', 'lat': 60.69, 'lon': 60.43}, {'name': 'Moscow', 'lat': 55.76, 'lon': 37.62},
              {'name': 'York', 'lat': 53.96, 'lon': -1.08}]

    def cards(self, *texts, **more):
        return cards_plan.candidates(*spoken(*texts), STYLE, **{'sources': CASE, 'source_line': SOURCE, **more})

    def test_a_number_is_gone_before_the_next_sentence(self):
        lines, words = spoken('The hut stood 90 metres from the camp.', 'The cargo was untouched.', 'It carried food for six months.', self.FILL)
        for row in cards_plan.candidates(lines, words, STYLE, sources=CASE):
            self.assertLess(row['end'], lines[row['line'] + 1]['start'])
            self.assertGreaterEqual(row['end'] - row['start'], 1.3)
        lines, words = spoken('It held six months.', self.FILL, gap=0.1)
        self.assertEqual(cards_plan.candidates(lines, words, STYLE), [])  # No time to read it: no card.

    def test_a_number_is_not_kept_longer_by_the_cut(self):
        card = lambda until: {**cards.card_shot({'card': 'number_card', 'file': 'n.mp4', 'seconds': 3, 'reason': 'number'}, 3.0, 0, 6.0), 'until': until}
        shots = lambda **more: [{'start': 0.0, 'end': 7.0, 'kind': 'picture', 'file': 'a.png', 'line': 0},
                                {'start': 7.0, 'end': 12.0, 'kind': 'picture', 'file': 'b.png', 'line': 1, **more}]
        ends = lambda done: [(shot['start'], shot['end']) for shot in done]
        self.assertEqual(ends(cards.insert_cards(shots(), [card(7.0)])), [(0.0, 3.0), (3.0, 7.0), (7.0, 12.0)])
        before = shots()
        self.assertEqual(ends(cards.insert_cards(before, [card(6.0)])), [(0.0, 3.0), (3.0, 6.0), (6.0, 12.0)])
        self.assertEqual(before, shots())
        for more in ({'kind': 'presenter'}, {'chill': True}, {'kind': 'clip', 'skip': 0.5, 'stock': {'duration': 5.6}}):
            self.assertEqual(cards.insert_cards(shots(**more), [card(6.0)]), shots(**more))
        done = cards.insert_cards(shots(kind='clip', skip=0.5, stock={'duration': 9.0}), [card(6.0)])
        self.assertEqual((done[-1]['start'], done[-1]['skip']), (6.0, 0.0))
        row = {'type': 'number', 'start': 3.0, 'end': 6.0, 'until': 6.0, 'line': 0, 'args': {'text': '9', 'unit': 'hikers'}}
        with mock.patch.object(cards_plan, 'make_card', return_value={'card': 'number_card', 'file': 'n.mp4', 'seconds': 3, 'reason': 'x'}):
            self.assertEqual(cards_plan.make_cards([row], '.', STYLE, voice_start=2.0)[0]['until'], 8.0)

    def test_a_claimed_or_loose_number_is_no_figure(self):
        for line in ('Some papers claimed the wave was 40 metres high.', 'If the ship lost 90 metres of rope, nobody saw it.', 'It lay 20 metres or more from the hut.',
                     'That figure is about one meter sixty-eight.', 'Popular accounts often mention around five thousand soldiers.'):
            self.assertIsNone(cards_plan.spoken_number(line, CASE), line)
        self.assertEqual(cards_plan.spoken_number('It lay approximately 20 metres from the hut.')['before'], 'approximately')

    def test_new_york_is_no_person(self):
        self.assertEqual(cards_plan.named_people(['They left New York in November', 'It reached Hong Kong', 'Benjamin Briggs left']), {'Briggs'})
        rows = self.cards('The ship left New York.', 'It lay 90 metres from New York harbour.')
        self.assertEqual([row['args']['text'] for row in rows], ['90'])

    def test_only_the_one_who_said_it_is_named(self):
        people = [{'name': 'Yuri Yudin', 'role': 'expedition member'}, {'name': 'Igor Dyatlov', 'role': ''}]
        source = CASE + ' Igor Dyatlov led them.'
        who = lambda *before, text=source: [row['args'] for row in self.cards(*before, "'" + QUOTE[:-1] + ".'", people=people, sources=text)
                                            if row['type'] == 'quote'][0]
        self.assertEqual(who('Yudin later speculated about Igor Dyatlov.')['name'], 'Yuri Yudin')
        self.assertEqual(who('According to Yuri Yudin, it was simple.', 'He put it this way.')['name'], '')
        self.assertEqual(who('They looked for Igor Dyatlov.', 'One man had a guess.')['name'], '')
        self.assertEqual(who('Yudin was told about it.')['name'], '')
        self.assertEqual(who('Yudin said so.')['role'], '')  # Nobody calls him that but the plan.
        self.assertEqual(who('Yudin said so.', text=source + ' Yudin was an expedition member.')['role'], 'expedition member')

    def test_a_date_keeps_to_its_own_sentence_and_a_known_year(self):
        read = lambda line: cards_plan.date_label(line, cards_plan.spoken_date(line, 1959))
        self.assertEqual(read('Nobody believed it, but the tent was found on 26 February 1959.'), 'The tent was found')
        self.assertEqual(read('He turned back on 28 January and went home.'), 'He turned back')
        self.assertEqual(read('It was 26 February. Nobody was inside.'), '')
        self.assertEqual(read('Until 28 January there were ten of them.'), '')
        texts = ('On 23 January they left home.', 'On 25 January they reached the town.', 'On 27 January they left the road.')
        dates = lambda sources: [row for row in self.cards(*texts, sources=sources, year=1949) if row['type'] == 'timeline']
        self.assertEqual(dates('It happened in the 1940s, and again in 1951.'), [])  # 1949 is only the end of 'the 1940s'.
        self.assertEqual(dates('They left on 23 January 1948. The book came out in 1949.'), [])
        self.assertEqual(len(dates('They left on 23 January 1949, and by January 27, 1949 they were on skis.')), 1)

    def test_a_map_draws_only_a_way_that_was_told(self):
        def way(*texts, **more):
            rows = [row for row in self.cards(*texts, self.FILL, places=self.PLACES, maps=True, **more) if row['type'] == 'map']
            return rows and [[place['name'] for place in rows[0]['args']['places']], rows[0]['args']['route']]
        self.assertEqual(way('They left Moscow at night.', 'Two days later they reached Ivdel by train.'), [['Moscow', 'Ivdel'], [0, 1]])
        self.assertEqual(way('The train reached Ivdel at last.', 'Moscow sent two investigators.')[1], None)
        self.assertEqual(way('They never travelled from Moscow to Ivdel that winter.')[1], None)
        self.assertEqual(way('The ship lay in New York for a week.'), [])
        self.assertEqual(way('A man called Moscow drove the truck.', people=['Peter Moscow']), [])
        self.assertEqual(way('The Moscow Times printed it.'), [])
        self.assertNotIn('line', self.cards('They left Moscow at night.', self.FILL, places=self.PLACES, maps=True)[0]['args']['places'][0])

    def test_a_translated_line_must_be_in_the_sources(self):
        row = {'type': 'document', 'start': 0.0, 'end': 6.0, 'line': 0, 'args': {
            'page': 'p.jpg', 'quote': 'one member turned back', 'regions': None, 'translated': 'Russian', 'source_line': 'Case file'}}
        with mock.patch.object(cards, 'document_card', return_value={}) as draw:
            cards_plan.make_card(row, 'o.mp4', STYLE, sources=CASE)
            self.assertEqual(draw.call_args.args[1], '')
            cards_plan.make_card(row, 'o.mp4', STYLE, sources='On 28 January one member turned back.')
            self.assertEqual(draw.call_args.args[1], 'one member turned back')


class Planner(unittest.TestCase):
    FILL = 'The search went on along the ridge while the wind pushed at the ropes and the men said little.'

    def story(self):
        return spoken(*[self.FILL] * 4, 'It stood on Kholat Syakhl, in the northern Urals.', *[self.FILL] * 6, 'Minus thirty, in a storm.',
                      *[self.FILL] * 6, 'On 25 January they reached Ivdel by train.', 'On 27 January they left the road behind.',
                      'On 28 January, Yuri Yudin could go no further.', *[self.FILL] * 6, 'Yuri Yudin could later offer only a guess.',
                      "'" + QUOTE[:-1] + ".'", *[self.FILL] * 7, 'The memorial stands 500 metres from the camp.', self.FILL)

    def known(self, **more):
        return {'sources': CASE, 'source_line': SOURCE, 'people': [{'name': 'Yuri Yudin', 'role': 'person_of_interest'}], 'year': 1959,
                'places': [{'name': 'Kholat Syakhl', 'lat': 61.75, 'lon': 59.44}], 'maps': True, **more}

    def test_a_story_gets_varied_cards_well_apart(self):
        lines, words = self.story()
        rows = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, **self.known())
        self.assertEqual([row['type'] for row in rows], ['map', 'number', 'timeline', 'quote', 'number'])
        self.assertTrue(25 <= rows[0]['start'] <= 35)
        for before, after in zip(rows, rows[1:]):
            self.assertNotEqual(before['type'], after['type'])
            self.assertTrue(40 <= after['start'] - before['start'] <= 90, (before['start'], after['start']))
        quote = next(row for row in rows if row['type'] == 'quote')
        self.assertEqual((quote['args']['name'], quote['args']['role']), ('Yuri Yudin', ''))  # A plan label is not printed.
        self.assertEqual(rows, cards_plan.plan_interrupts(lines, words, None, {}, STYLE, **self.known()))

    def test_no_map_without_map_data_and_no_quote_without_its_source(self):
        lines, words = self.story()
        for more, gone in (({'maps': False}, 'map'), ({'sources': '−30 °C'}, 'quote'), ({'source_line': ''}, 'quote')):
            rows = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, **self.known(**more))
            self.assertNotIn(gone, [row['type'] for row in rows])

    def test_a_bare_date_never_takes_the_wrong_year(self):
        lines, words = spoken('On 11 July 2020 the case was closed.', 'On 23 January the hikers left home.', 'On 25 January they reached the town.',
                              'On 27 January they left the road.')
        dates = lambda sources: [date['date'] for row in cards_plan.candidates(lines, words, STYLE, sources=sources, year=1959)
                                 if row['type'] == 'timeline' for date in row['args']['dates']]
        self.assertEqual(dates(CASE), [])  # No source tells the year: no timeline.
        self.assertEqual(dates('23 January 1959, 25 January 1959 and January 27, 1959'), ['23 January 1959', '25 January 1959', '27 January 1959'])

    def test_a_map_can_be_read_and_its_route_starts_where_they_did(self):
        places = [{'name': 'Ivdel', 'lat': 60.69, 'lon': 60.43}, {'name': 'Sverdlovsk', 'lat': 56.84, 'lon': 60.61}]
        def maps(*texts):
            return [row for row in cards_plan.candidates(*spoken(*texts), STYLE, places=places, maps=True) if row['type'] == 'map']
        self.assertEqual(maps('Ivdel.'), [])  # Under a second on the screen.
        self.assertEqual(maps("The town was called 'Ivdel'"), [])
        row = maps('They reached Ivdel by train from Sverdlovsk.', self.FILL)[0]
        self.assertEqual(([place['name'] for place in row['args']['places']], row['args']['route']), (['Sverdlovsk', 'Ivdel'], [0, 1]))
        for row in maps(self.FILL + ' ' + self.FILL[:-1] + " near 'Ivdel'.", self.FILL):
            self.assertTrue(5 <= row['end'] - row['start'] <= 12 and row['args']['places'][0]['at'] <= row['end'] - row['start'] - 1.5)

    def test_twenty_minutes_never_repeat_a_card_or_a_kind(self):
        import random
        places = [{'name': 'Ivdel', 'lat': 60.69, 'lon': 60.43}, {'name': 'Sverdlovsk', 'lat': 56.84, 'lon': 60.61}]
        for seed in range(12):
            rng, state, offset, seen = random.Random(seed), {}, 0.0, []
            for _ in range(8):
                pool = [self.FILL] * 12 + ['Minus thirty, in a storm.', 'On 25 January they reached Ivdel by train.', 'Yuri Yudin guessed.',
                                           "'" + QUOTE[:-1] + ".'", 'The hut was 90 metres from the camp.', 'They drove from Ivdel to Sverdlovsk.']
                lines, words = spoken(*[rng.choice(pool) for _ in range(24)])
                rows = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, state=state, offset=offset, **self.known(places=places))
                seen += [(row['type'], str(row['args'].get('quote') or row['args'].get('text') or row['start'])) for row in rows]
                offset += lines[-1]['end'] + 2
            self.assertTrue(all(a[0] != b[0] for a, b in zip(seen, seen[1:])), seen)
            self.assertEqual(len(seen), len(set(seen)))

    def test_odd_chapters_do_not_stop_a_video(self):
        for genre in ('explainer', 'history', 'true_crime'):
            style = editstyle.load(genre)
            self.assertEqual(cards_plan.plan_interrupts([], [], None, {}, style), [])
            for texts in (('Run.',), ('',), ('Minus thirty.', 'Ivdel.')):
                lines, _ = spoken(*texts)
                for words in (None, []):
                    self.assertIsInstance(cards_plan.plan_interrupts(lines, words, None, None, style, **self.known()), list)

    def test_other_changes_and_held_shots_are_respected(self):
        lines, words = self.story()
        free = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, **self.known())
        blocked = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, avoid=[(free[1]['start'] - 1, free[1]['end'] + 1)], **self.known())
        self.assertNotIn(free[1]['start'], [row['start'] for row in blocked])
        rows = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, others=[(free[1]['start'] - 5, 'host_full')], **self.known())
        self.assertNotIn(free[1]['start'], [row['start'] for row in rows])
        state = {}
        cards_plan.plan_interrupts(lines, words, None, {}, STYLE, state=state, **self.known())
        later = cards_plan.plan_interrupts(lines, words, None, {}, STYLE, state=state, offset=lines[-1]['end'] + 1, **self.known())
        self.assertNotIn('number', [row['type'] for row in later if row['args'].get('text') == '500'])  # Said once.

    def test_a_long_empty_stretch_is_reported(self):
        self.assertEqual(cards_plan.open_stretches([{'start': 30.0}, {'start': 100.0}], STYLE, end=250.0), [(100.0, 250.0)])
        self.assertEqual(cards_plan.open_stretches([], None, end=250.0), [])

    def test_a_page_gets_its_line_only_when_the_line_is_on_it(self):
        row = {'type': 'document', 'start': 0.0, 'end': 6.0, 'line': 0, 'args': {
            'page': 'p.jpg', 'quote': 'a compelling natural force', 'regions': None, 'translated': '', 'source_line': 'Case file'}}
        with mock.patch.object(cards, 'document_card', return_value={}) as draw:
            cards_plan.make_card(row, 'o.mp4', STYLE, read_page=lambda page: [])
            self.assertEqual((draw.call_args.args[1], draw.call_args.kwargs['highlight']), ('', False))
            seen = [{'line': 0, 'text': word, 'box': (0.1, 0.1, 0.2, 0.2)} for word in 'a compelling natural force'.split()]
            cards_plan.make_card(row, 'o.mp4', STYLE, read_page=lambda page: seen)
            self.assertEqual((draw.call_args.args[1], draw.call_args.kwargs['highlight']), ('a compelling natural force', True))

    def test_a_card_that_cannot_be_made_is_left_out(self):
        row = {'type': 'quote', 'start': 0.0, 'end': 6.0, 'line': 0, 'args': {
            'quote': 'Words that nobody in this case ever said to anyone', 'name': '', 'year': '', 'times': None, 'role': '', 'source_line': SOURCE}}
        self.assertIsNone(cards_plan.make_card(row, 'o.mp4', STYLE, sources=CASE))
        self.assertEqual(cards_plan.make_cards([row], '.', STYLE, sources=CASE), [])
        number = {'type': 'number', 'start': 0.0, 'end': 3.0, 'line': 0, 'args': {'text': '9', 'unit': 'hikers', 'note': '', 'before': ''}}
        with mock.patch.object(cards, 'number_card', side_effect=cv2.error('broken')):  # Any failure costs only the card.
            self.assertIsNone(cards_plan.make_card(number, 'o.mp4', STYLE))


def shapefile(shapes, kind):
    body = b''
    for number, points in enumerate(shapes, 1):
        points = np.asarray(points, '<f8')
        record = struct.pack('<i4d2ii', kind, *points.min(axis=0), *points.max(axis=0), 1, len(points), 0) + points.tobytes()
        body += struct.pack('>2i', number, len(record) // 2) + record
    return struct.pack('>7i', 9994, 0, 0, 0, 0, 0, (100 + len(body)) // 2) + struct.pack('<2i8d', 1000, kind, *[0.0] * 8) + body


class Map(Folder):
    PLACES = [{'name': 'Ivdel', 'lat': 60.69, 'lon': 60.43, 'at': 2.5}, {'name': 'Kholat Syakhl', 'lat': 61.75, 'lon': 59.44, 'at': 3.5}]

    def data(self):
        """Invented land: a rounded block with a hole (a sea) in it."""
        turn = np.linspace(0, 2 * np.pi, 400)[:-1]
        land = np.stack([60 + 24 * np.sin(turn), 58 + 9 * np.cos(turn)], axis=1)
        hole = np.stack([68 + 1.5 * np.cos(turn), 58 + 1.0 * np.sin(turn)], axis=1)
        with zipfile.ZipFile(self.folder / 'ne_10m_land.zip', 'w') as packed:
            packed.writestr('ne_10m_land.shp', shapefile([land, hole], 5))
        (self.folder / 'ne_10m_rivers_lake_centerlines.shp').write_bytes(shapefile([[(50, 60), (60, 61), (70, 60)]], 3))
        return self.folder

    def test_no_data_no_map(self):
        self.assertFalse(cards_map.map_ready(self.folder))
        self.assertIsNone(cards.map_card(self.PLACES, None, 8, STYLE, self.folder / 'm.mp4', folder=self.folder))
        self.assertIsNone(cards_plan.make_card({'type': 'map', 'start': 0, 'end': 8, 'line': 0, 'args': {'places': self.PLACES, 'route': None}},
                                               self.folder / 'm.mp4', STYLE, folder=self.folder))
        self.assertEqual({entry['url'].rsplit('/', 1)[1] for entry in cards_map.MAP_FILES.values()},
                         {entry['file'] + '.zip' for entry in cards_map.MAP_FILES.values()})

    def test_a_map_from_the_files(self):
        folder = self.data()
        self.assertTrue(cards_map.map_ready(folder))
        made, frames = self.frames(lambda: cards.map_card(self.PLACES, [0, 1], 8, STYLE, self.folder / 'm.mp4', folder=folder, year=1959),
                                   0.0, 7.0, 8.0)
        self.assertReadable(made, frames[1:])
        self.assertEqual(made['source'], 'Map: Natural Earth')
        self.assertGreater(np.abs(frames[0].astype(int) - frames[1]).mean(), 2)
        self.assertGreater(np.abs(frames[1].astype(int) - frames[2]).mean(), 0.1)
        words = [(frame[150:880, 200:1700] > 215).all(axis=2).sum() for frame in frames]
        self.assertGreater(words[1], words[0] + 1500)  # The names come with the voice.
        sea, land = frames[0][60, 300].mean(), frames[0][600, 960].mean()
        self.assertGreater(land, sea + 12)

    def test_a_map_of_the_sea_is_not_black(self):
        turn = np.linspace(0, 2 * np.pi, 60)[:-1]
        (self.folder / 'ne_10m_land.shp').write_bytes(shapefile([np.stack([60 + 0.6 * np.sin(turn), 10 + 0.6 * np.cos(turn)], axis=1)], 5))
        made, frames = self.frames(lambda: cards.map_card([{'name': 'Island', 'lat': 10, 'lon': 60, 'at': 2}], None, 7, STYLE,
                                                          self.folder / 'm.mp4', folder=self.folder))
        for frame in frames:
            self.assertGreaterEqual(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean(), 35)

    def test_places_need_coordinates(self):
        folder = self.data()
        for bad in ([{'name': 'Vizhai'}], [], self.PLACES * 2, [{'name': 'Far', 'lat': -40, 'lon': 170, 'at': 0}]):
            with self.assertRaises(cards.CardError):
                cards.map_card(bad, None, 8, STYLE, self.folder / 'm.mp4', folder=folder)

    def test_the_projection_goes_there_and_back(self):
        flat = cards_map.Flat(59.4, 61.7)
        points = np.array([[60.43, 60.69], [30.0, 50.0], [59.4, 61.7]])
        placed = flat.place(points)
        self.assertAlmostEqual(float(np.hypot(*placed[0])), 125.1, delta=1.0)  # The same by the haversine formula.
        lon, lat = flat.back(placed[:, 0], placed[:, 1])
        np.testing.assert_allclose(np.stack([lon, lat], axis=1), points, atol=1e-6)

    def test_a_reservoir_filled_later_is_left_out(self):
        def table(rows):
            fields = b''.join(name.ljust(11, b'\0') + b'C' + bytes(4) + bytes([size]) + bytes(15) for name, size in ((b'featurecla', 12), (b'year', 6)))
            body = b''.join(b' ' + kind.ljust(12) + year.rjust(6) for kind, year in rows)
            return b'\x03' + bytes(3) + struct.pack('<IHH', len(rows), 32 + len(fields) + 1, 19) + bytes(20) + fields + b'\r' + body
        rings = [[(at, 60), (at + 1, 60), (at + 1, 61), (at, 60)] for at in (50, 52, 54, 56)]
        path = self.folder / 'ne_10m_lakes.shp'
        path.write_bytes(shapefile(rings, 5))
        self.assertEqual(cards_map.later_reservoirs(path, 1959), frozenset())  # No table: nothing is left out.
        path.with_suffix('.dbf').write_bytes(table([(b'Lake', b'-99'), (b'Reservoir', b'1954'), (b'Reservoir', b'1963'), (b'Reservoir', b'-99')]))
        self.assertEqual(cards_map.later_reservoirs(path, 1959), {2, 3})
        self.assertEqual(cards_map.later_reservoirs(path, 2020), frozenset())
        self.assertEqual(cards_map.later_reservoirs(path, None), frozenset())
        self.assertEqual([shape[0][0] for shape in cards_map.read_shapes(path, {2, 3})], [50, 52])

    def test_a_disputed_border_is_never_drawn(self):
        name = b'featurecla'.ljust(11, b'\0') + b'C' + bytes(4) + bytes([32]) + bytes(15)
        rows = [b'International boundary (verify)', b'Disputed (please verify)', b'Line of control (please verify)']
        path = self.folder / 'ne_10m_admin_0_boundary_lines_land.shp'
        path.with_suffix('.dbf').write_bytes(b'\x03' + bytes(3) + struct.pack('<IHH', 3, 65, 33) + bytes(20) + name + b'\r'
                                             + b''.join(b' ' + row.ljust(32) for row in rows))
        self.assertEqual(cards_map.disputed_borders(path), {1, 2})

    def test_clipping_and_geojson(self):
        square = np.array([[0.0, 0.0], [10, 0], [10, 10], [0, 10]])
        cut = cards_map.clip_ring(square, (2, -5, 4, 5))
        self.assertEqual((cut.min(axis=0).tolist(), cut.max(axis=0).tolist()), ([2, 0], [4, 5]))
        self.assertEqual(len(cards_map.clip_ring(square, (20, 20, 30, 30))), 0)
        path = self.folder / 'ne_10m_land.geojson'
        path.write_text('{"features": [{"geometry": {"type": "MultiPolygon", "coordinates": [[[[1, 2], [3, 4], [5, 6], [1, 2]]]]}}]}')
        self.assertEqual(cards_map.read_shapes(path)[0].tolist(), [[1, 2], [3, 4], [5, 6], [1, 2]])


if __name__ == '__main__':
    unittest.main()
