"""Real visuals first in shorts (owner rule 11): archive picture -> fit-checked stock video -> AI picture as fill,
for every genre. Framing for 9:16, the slow push, the shares for run.json, the credits in the upload copy and the
archive's time cap. Offline: fake finders, libraries, matchers and encoders; FFmpeg only checks filter strings on a
few tiny frames on the CPU. No network, no graphics card, no Claude."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import archive  # noqa: E402
import scriptwriter  # noqa: E402
import mixer  # noqa: E402
import shortmaker  # noqa: E402
from tests.test_fear_shorts import EFFECTS, LINES, fear_item, narration  # noqa: E402


def picture(path: Path, size, colour=(120, 90, 60)) -> Path:
    Image.new('RGB', size, colour).save(path, 'JPEG', quality=85)
    return path


def match(path, *, kind='photo', person=False, victim=False, licence='Public domain',
          title='Flannan Isles lighthouse 1900', author='Unknown author') -> archive.Match:
    record = {'title': title, 'author': author, 'source': 'Wikimedia Commons',
              'source_url': f'https://upload.wikimedia.org/x/{title}.jpg',
              'file_page': f'https://commons.wikimedia.org/wiki/File:{title}.jpg', 'short_page': '',
              'page_id': None, 'licence': licence, 'licence_url': archive.licence_url(licence),
              'attribution_required': licence.startswith('CC BY'), 'share_alike': licence.startswith('CC BY-SA'),
              'thumbnail_allowed': True, 'modification_allowed': True}
    return archive.Match(index=0, path=str(path), kind=kind, is_person=person, victim=victim, grayscale=True,
                         licence=record, score=0.8, scores={}, reason='matched')


class Library:
    """A stock library: search answers per query, previews that name the clip, downloads into a folder."""

    def __init__(self, folder, answers: dict):
        self.folder, self.answers, self.searched, self.downloaded = Path(folder), answers, [], []

    def search(self, query):
        self.searched.append(query)
        return [{'id': clip, 'duration': 12, 'about': '', 'source': 'pexels', 'author': f'Author {clip}'}
                for clip in self.answers.get(query, [])]

    def thumbnail(self, item):
        return f'thumb:{item["id"]}'.encode()

    def download(self, item):
        self.downloaded.append(item['id'])
        path = self.folder / f'{item["id"]}.mp4'
        path.write_bytes(b'video')
        return path


class Checker:
    """fit.Matcher stand-in: a clip in good looks like any text it is checked against (and of its period, not
    modern); every other clip looks like nothing."""

    def __init__(self, good=()):
        self.good = set(good)

    @staticmethod
    def ident(item) -> str:
        return item.decode().split(':', 1)[1] if isinstance(item, (bytes, bytearray)) else ''

    def logits(self, pictures, texts):
        if texts[0] == mixer.MODERN_SIGHTS[0]:  # The remote-place check: nothing modern in any of them.
            return np.full((len(pictures), len(texts)), -12.0)
        rows = []
        for item in pictures:
            good = self.ident(item) in self.good
            row = []
            for column, text in enumerate(texts):
                if column == 0:
                    row.append(-1.0 if good else -9.0)
                elif 'modern people' in text:
                    row.append(-10.0 if good else 0.0)
                else:
                    row.append(0.0 if good else -10.0)
            rows.append(row)
        return np.asarray(rows, dtype=float)

    def judge(self, description, frames, tags='', misses=None):
        fits = all(self.ident(frame) in self.good for frame in frames)
        return {'fits': fits, 'score': -1.0 if fits else -9.0, 'margin': None, 'frames_passed': 1.0 if fits else 0.0}


def frames_of(path, start, seconds, count=4):
    """mixer.frames_from stand-in: the frames of a downloaded fake clip name the clip."""
    return [f'thumb:{Path(path).stem}'.encode()] * 3


class Finder:
    """archive.ArchiveFinder stand-in."""

    def __init__(self, matches, wait: threading.Event | None = None):
        self.matches, self.wait, self.asked = matches, wait, []
        self.report = {'kind': 'story', 'story': True, 'requests': 3, 'seconds': 1.0, 'errors': [],
                       'blocked_keys': [], 'lines': []}

    def plan_video(self, plan, lines):
        self.asked.append((plan, lines))
        if self.wait is not None:
            self.wait.wait(5)
        return list(self.matches) + [None] * (len(lines) - len(self.matches))


class Framing(unittest.TestCase):
    def test_a_landscape_photo_sits_whole_on_a_blurred_fill(self):
        with tempfile.TemporaryDirectory() as folder:
            source = picture(Path(folder) / 'wide.jpg', (1600, 1000), (200, 40, 40))
            made = shortmaker.still_canvas(source, Path(folder) / 'canvas.jpg')
            with Image.open(made['canvas']) as canvas:
                self.assertEqual(canvas.size, shortmaker.CANVAS)
                top, middle = canvas.getpixel((1080, 30)), canvas.getpixel((1080, int(3840 * 0.44)))
        self.assertEqual(made['layout'], 'fill')
        self.assertLess(sum(top), sum(middle) * 0.6)   # The fill is the same photo, darker.
        self.assertGreater(middle[0], 150)               # The photo itself, in full colour, above the middle.
        self.assertLess(made['focus'], 0.5)

    def test_a_document_is_whole_and_aims_at_its_heading(self):
        with tempfile.TemporaryDirectory() as folder:
            source = picture(Path(folder) / 'page.jpg', (1000, 1400), (230, 230, 220))
            made = shortmaker.still_canvas(source, Path(folder) / 'canvas.jpg', look='document')
        self.assertEqual(made['layout'], 'fill')   # Never cropped to fill the frame.
        self.assertLess(made['focus'], 0.5)

    def test_a_tall_picture_fills_the_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            made = shortmaker.still_canvas(picture(Path(folder) / 'tall.jpg', (900, 1600)), Path(folder) / 'c.jpg')
        self.assertEqual(made['layout'], 'cover')

    def test_the_push_is_slow_and_a_real_photo_keeps_its_colours(self):
        clip = {'file': 'x.jpg', 'canvas': 'c.jpg', 'kind': 'archive', 'still': True, 'focus': 0.3}
        options, chain = shortmaker.scene_input(2, {'duration': 3.0}, clip, 'dread', 'fear')
        self.assertEqual(options, ['-i', 'c.jpg'])
        self.assertIn('zoompan', chain)
        self.assertIn(f'{shortmaker.STILL_PUSH:.4f}', chain)
        self.assertIn(shortmaker.STILL_GRADE, chain)
        self.assertNotIn(shortmaker.FEAR_GRADE, chain)   # No horror grade on a real photograph.
        _, person = shortmaker.scene_input(2, {'duration': 3.0}, {**clip, 'is_person': True}, 'dread', 'fear')
        self.assertIn(f'{shortmaker.STILL_PUSH_PERSON:.4f}', person)
        _, painted = shortmaker.scene_input(2, {'duration': 3.0}, {**clip, 'kind': 'ai'}, 'dread', 'fear')
        self.assertIn(shortmaker.FEAR_GRADE, painted)
        self.assertLessEqual(shortmaker.STILL_PUSH, 0.04)

    def test_the_still_chain_runs_in_ffmpeg(self):
        from local_runtime import executable
        with tempfile.TemporaryDirectory() as folder:
            source = picture(Path(folder) / 'wide.jpg', (800, 500))
            made = shortmaker.still_canvas(source, Path(folder) / 'canvas.jpg')
            for kind in ('archive', 'ai'):
                with self.subTest(kind=kind):
                    clip = {'file': str(source), **made, 'kind': kind, 'still': True}
                    options, chain = shortmaker.still_input(0, {'duration': 0.1}, clip, 'dread', 'fear')
                    done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin',
                                           '-y', *options, '-filter_complex', chain.replace('[s0]', '[out]'),
                                           '-map', '[out]', '-frames:v', '2', '-f', 'null', '-'],
                                          capture_output=True, text=True,
                                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    self.assertEqual(done.returncode, 0, done.stderr[-400:])


class Pieces(unittest.TestCase):
    def test_an_archive_clip_carries_its_licence_and_the_cover_rule(self):
        clip = shortmaker.archive_clip(match('a.jpg', kind='newspaper'))
        self.assertEqual((clip['kind'], clip['look'], clip['source']), ('archive', 'document', 'archive'))
        self.assertTrue(shortmaker.is_still(clip))
        self.assertEqual(clip['licence']['licence'], 'Public domain')
        self.assertTrue(shortmaker.cover_allowed(clip))
        self.assertFalse(shortmaker.cover_allowed(shortmaker.archive_clip(match('a.jpg', victim=True))))
        self.assertFalse(shortmaker.cover_allowed(shortmaker.archive_clip(match('a.jpg', person=True))))
        self.assertTrue(shortmaker.cover_allowed({'file': 'x.mp4'}))

    def test_shares_of_picture_time(self):
        scenes = [{'duration': 3.0}, {'duration': 3.0}, {'duration': 3.0}, {'duration': 1.0}]
        clips = [{'kind': 'archive'}, {'file': 'a.mp4'}, {'kind': 'ai'}, None]
        shares = shortmaker.visual_shares(scenes, clips)
        self.assertEqual(shares['shares']['archive'], 0.3)
        self.assertEqual(shares['real_share'], 0.6)
        self.assertEqual(shares['ai_share'], 0.3)
        self.assertFalse(shares['ai_over_target'])
        self.assertEqual(shares['scenes'], {'archive': 1, 'stock': 1, 'ai': 1, 'filler': 0, 'plain': 1, 'unchecked': 0})
        many = shortmaker.visual_shares(scenes[:3], [{'kind': 'ai'}, {'kind': 'ai'}, {'file': 'a.mp4', 'filler': True}])
        self.assertTrue(many['ai_over_target'])
        self.assertEqual(many['longest_ai_run'], 6.0)
        self.assertEqual(many['real_share'], 0.0)   # A filler that failed the check is never counted as real.

    def test_no_hit_on_a_victims_photo(self):
        scenes = [{'start': 0.0, 'duration': 3.0}, {'start': 3.0, 'duration': 3.0}]
        events = [{'category': 'swell', 'time': 2.5}, {'category': 'boom', 'time': 4.0},
                  {'category': 'boom', 'time': 1.0}]
        quiet = shortmaker.quiet_for_victims(events, scenes, [None, {'kind': 'archive', 'victim': True}])
        self.assertEqual(quiet, [events[2]])

    def test_what_the_archive_is_asked(self):
        short = fear_item()
        plan = shortmaker.archive_plan(short, 'ghost stories', 'fear')
        self.assertEqual(plan['topic'], 'Flannan Isles')
        self.assertTrue(plan['strict_topic'])
        self.assertEqual(archive.topic_kind(plan), 'story')
        self.assertTrue(all(line['picture'] == '' for line in shortmaker.archive_lines(short, 'fear')))
        self.assertTrue(shortmaker.wants_archive(short, 'fear'))
        self.assertFalse(shortmaker.wants_archive(fear_item(resolution='legend'), 'fear'))
        self.assertFalse(shortmaker.wants_archive(fear_item(keyword='ghost story', title='the ghost in the attic',
                                                            topic='a haunted attic'), 'fear'))
        explainer = {'title': 'How the pyramids were built', 'keyword': 'pyramids', 'topic': 'the pyramids',
                     'lines': [{'say': 'The Great Pyramid took twenty years.', 'visual': 'great pyramid giza'}]}
        topic = shortmaker.archive_plan(explainer, 'history facts', 'explainer')
        self.assertFalse(archive.is_story(topic))
        self.assertEqual(shortmaker.archive_lines(explainer, 'explainer')[0]['picture'], 'great pyramid giza')

    def test_stock_searches_name_concrete_things(self):
        line = {'say': 'They pitched the tent on a snowy slope above the forest.', 'visual': 'tent snow slope night'}
        queries = shortmaker.stock_queries(line, 'ghost stories', 'fear', 'February 1959 winter night')
        self.assertEqual(queries[0], 'tent snow slope night')
        self.assertIn('tent snow slope winter', queries)
        self.assertIn('tent snow', queries)
        self.assertEqual(len(queries), len(set(queries)))
        self.assertNotIn('ghost stories', queries)   # A fear short never searches its niche's name.


class Stock(unittest.TestCase):
    def test_only_clips_that_pass_the_check_count_as_stock(self):
        with tempfile.TemporaryDirectory() as folder, patch('mixer.frames_from', frames_of):
            library = Library(folder, {'lighthouse storm': ['cow', 'tower'], 'calf': ['cow2']})
            clips, notes, rows = shortmaker.pick_stock(library, Checker(good={'tower'}),
                                                       [{'queries': ['lighthouse storm'], 'duration': 3},
                                                        {'queries': ['calf'], 'duration': 3}], 'x')
        self.assertEqual(clips[0]['id'], 'tower')
        self.assertTrue(clips[0]['fit']['fits'])
        self.assertIsNone(clips[1])
        self.assertEqual(rows[1]['spare']['clip']['id'], 'cow2')   # Kept only as a marked filler.
        self.assertNotIn('cow', library.downloaded)               # A failing preview is never downloaded.

    def test_frames_must_agree_with_the_preview(self):
        class Strict(Checker):
            def judge(self, description, frames, tags='', misses=None):
                return {'fits': False, 'score': -9.0}
        with tempfile.TemporaryDirectory() as folder, patch('mixer.frames_from', frames_of):
            library = Library(folder, {'lighthouse storm': ['a', 'b', 'c']})
            clips, _, rows = shortmaker.pick_stock(library, Strict(good={'a', 'b', 'c'}),
                                                   [{'queries': ['lighthouse storm'], 'duration': 3}], 'x')
        self.assertEqual(clips, [None])
        self.assertEqual(len(library.downloaded), shortmaker.STOCK_TRIES)

    def test_a_period_story_needs_a_clip_that_does_not_look_modern(self):
        class Modern(Checker):
            def logits(self, pictures, texts):
                table = super().logits(pictures, texts)
                table[:, -1] = 5.0   # Looks like today.
                return table
        with tempfile.TemporaryDirectory() as folder, patch('mixer.frames_from', frames_of):
            library = Library(folder, {'lighthouse storm': ['tower']})
            clips, _, _ = shortmaker.pick_stock(library, Modern(good={'tower'}),
                                                [{'queries': ['lighthouse storm'], 'duration': 3}], 'x',
                                                genre='fear', era='December 1900')
        self.assertEqual(clips, [None])


class FindVisuals(unittest.TestCase):
    @staticmethod
    def short():
        lines = [{'say': LINES[0], 'visual': 'ship lights night sea'}, {'say': LINES[1], 'visual': 'lighthouse storm'},
                 {'say': LINES[3], 'visual': 'oilskin coat hook'}, {'say': LINES[5], 'visual': 'old clock dark room'}]
        return fear_item(lines=lines, era='')

    def test_archive_then_stock_then_ai_then_never_a_filler_in_fear(self):
        with tempfile.TemporaryDirectory() as folder, patch('mixer.frames_from', frames_of):
            folder = Path(folder)
            photo = picture(folder / 'photo.jpg', (1200, 800))
            painted = picture(folder / 'ai.jpg', (1080, 1920))
            library = Library(folder, {'ship lights night sea': ['ship'], 'lighthouse storm': ['tower'],
                                       'oilskin coat hook': ['coat'], 'old clock dark room': ['clock']})
            finder = Finder([match(photo)])
            asked = []

            def painter(rows):
                asked.extend(row['index'] for row in rows)
                return {2: str(painted)}
            found = shortmaker.find_visuals(self.short(), 'ghost stories', library=library, genre='fear',
                                            matcher=Checker(good={'ship', 'tower'}), finder=finder, painter=painter)
        # A clip that failed the check is never shown in a fear short: the last line gets a gradient.
        self.assertEqual(found['report']['kinds'], ['archive', 'stock', 'ai', 'plain'])
        self.assertEqual(asked, [2, 3])                    # Only lines with no real picture or video are painted.
        self.assertIsNone(found['clips'][3])
        plan, lines = finder.asked[0]
        self.assertTrue(plan['strict_topic'])
        self.assertEqual(len(lines), 4)
        self.assertIn('1 of 4 pictures are real archive photos', ' '.join(found['notes']))
        self.assertTrue(found['report']['checked'])

    def test_every_genre_asks_the_archive(self):
        explainer = {'title': 'How the pyramids were built', 'keyword': 'pyramids', 'mood': 'chill',
                     'lines': [{'say': 'The Great Pyramid took twenty years.', 'visual': 'great pyramid giza'}]}
        with tempfile.TemporaryDirectory() as folder:
            photo = picture(Path(folder) / 'p.jpg', (1200, 800))
            finder = Finder([match(photo, title='Great Pyramid of Giza 1880')])
            found = shortmaker.find_visuals(explainer, 'history facts', library=None, matcher=Checker(), finder=finder)
        self.assertEqual(found['report']['kinds'], ['archive'])
        self.assertFalse(archive.is_story(finder.asked[0][0]))

    def test_the_archive_never_holds_a_short_up(self):
        release = threading.Event()
        try:
            with tempfile.TemporaryDirectory() as folder, patch('mixer.frames_from', frames_of):
                photo = picture(Path(folder) / 'photo.jpg', (1200, 800))
                library = Library(folder, {'ship lights night sea': ['ship']})
                started = time.monotonic()
                found = shortmaker.find_visuals(self.short(), 'ghost stories', library=library, genre='fear',
                                                matcher=Checker(good={'ship'}), finder=Finder([match(photo)], release),
                                                archive_wait=0.3)
                spent = time.monotonic() - started
        finally:
            release.set()
        self.assertLess(spent, 3.0)
        self.assertTrue(found['report']['archive'].get('timed_out'))
        self.assertEqual(found['report']['kinds'][0], 'stock')
        self.assertIn('took too long', ' '.join(found['notes']))
        self.assertLessEqual(shortmaker.ARCHIVE_WAIT, 60)
        self.assertLess(shortmaker.ARCHIVE_SECONDS, shortmaker.ARCHIVE_WAIT)

    def test_no_checker_means_no_archive_and_unchecked_stock(self):
        finder = Finder([])
        with tempfile.TemporaryDirectory() as folder:
            library = Library(folder, {'ship lights night sea': ['ship']})
            found = shortmaker.find_visuals(self.short(), 'ghost stories', library=library, genre='fear',
                                            matcher=None, finder=finder)
        self.assertEqual(finder.asked, [])
        self.assertEqual(found['clips'][0]['id'], 'ship')
        self.assertIsNone(found['clips'][0]['fit'])
        self.assertFalse(found['report']['checked'])

    def test_a_legend_is_never_looked_up(self):
        finder = Finder([])
        shortmaker.find_visuals(fear_item(resolution='legend'), 'ghost stories', library=None, genre='fear',
                                matcher=Checker(), finder=finder)
        self.assertEqual(finder.asked, [])

    def test_a_failing_archive_leaves_the_short_alone(self):
        class Broken(Finder):
            def plan_video(self, plan, lines):
                raise RuntimeError('boom')
        found = shortmaker.find_visuals(self.short(), 'ghost stories', library=None, genre='fear', matcher=Checker(),
                                        finder=Broken([]))
        self.assertEqual(found['report']['kinds'], ['plain'] * 4)
        self.assertIn('RuntimeError', ' '.join(found['report']['archive'].get('errors') or []))

    def test_the_real_finder_gets_a_small_budget(self):
        made = {}

        class Spy:
            def __init__(self, **options):
                made.update(options)
                self.report = {}

            def plan_video(self, plan, lines):
                return [None] * len(lines)
        with patch.object(archive, 'ArchiveFinder', Spy), tempfile.TemporaryDirectory() as folder:
            shortmaker.find_archive(self.short(), 'ghost stories', 'fear', matcher=Checker(), cache_dir=folder)
        self.assertEqual(made['time_limit'], shortmaker.ARCHIVE_SECONDS)
        self.assertEqual(made['downloads'], shortmaker.ARCHIVE_DOWNLOADS)
        self.assertEqual(made['budget'], shortmaker.ARCHIVE_REQUESTS)
        self.assertEqual(Path(made['cache_dir']), Path(folder))   # The cache shared with every video.


class MakeShort(unittest.TestCase):
    def test_a_short_with_real_and_ai_pictures(self):
        commands = []

        def encode(command, tail, *, cwd, **options):
            commands.append(command)
            (Path(cwd) / 'short.mp4').write_bytes(b'video')
            return {'encoder': 'fake'}
        voiced = narration(LINES[:4])
        scenes = [{'start': line['start'], 'duration': 4.2, 'lines': [line['index']]} for line in voiced['lines']]
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(shortmaker, 'encode_video', encode), \
                patch.object(shortmaker, 'executable', lambda name: name), \
                patch.object(shortmaker, 'check_render', lambda path, duration: {'duration': duration}):
            folder = Path(folder)
            photo = picture(folder / 'photo.jpg', (1200, 800))
            painted = picture(folder / 'ai.jpg', (1080, 1920))
            clips = [shortmaker.archive_clip(match(photo, victim=True)), {'file': 'clips/1.mp4', 'duration': 9},
                     shortmaker.ai_clip(painted), None]
            report = shortmaker.make_short(narration=voiced, scenes=scenes, clips=clips, hook='Flannan Isles, 1900',
                                           mood='dread', music=Path('bed.wav'), effects=EFFECTS,
                                           output=folder / 'short1.mp4', genre='fear')
        command = ' '.join(commands[0])
        self.assertEqual(command.count('zoompan'), 2)
        self.assertIn('still0.jpg', command)   # The framed canvas, not the raw photo.
        self.assertEqual((report['real_scenes'], report['ai_scenes'], report['stock_scenes']), (1, 1, 1))
        self.assertEqual(report['visuals']['shares']['archive'], 0.25)
        self.assertEqual(report['visuals']['real_share'], 0.5)


class UploadCopy(unittest.TestCase):
    def test_credits_land_in_the_description(self):
        short = {**fear_item(), 'genre': 'fear', 'disclaimer': scriptwriter.FEAR_DISCLAIMER['record']}
        clips = [shortmaker.archive_clip(match('a.jpg', licence='CC BY-SA 4.0', author='Jane Doe')),
                 shortmaker.archive_clip(match('b.jpg', title='Lighthouse keepers log 1900')),
                 {'file': 'x.mp4', 'kind': 'stock', 'source': 'coverr', 'author': 'Some Filmer'}, {'kind': 'ai'}]
        extra = scriptwriter.with_visuals(short, clips, {'real_share': 0.75})
        self.assertIn('The archive photographs are real', extra['disclaimer'])
        self.assertIn('AI pictures', extra['disclaimer'])
        self.assertIn(archive.CREDIT_HEADER, extra['disclaimer'])
        self.assertIn('Jane Doe', extra['disclaimer'])
        self.assertIn('CC BY-SA 4.0', extra['disclaimer'])
        self.assertIn(scriptwriter.COVERR_LINE, extra['disclaimer'])
        self.assertEqual(extra['real_pictures'], 2)
        self.assertEqual(extra['credits'], ['Some Filmer'])   # Stock videos only.
        self.assertEqual(extra['visuals'], {'real_share': 0.75})
        self.assertTrue(any('credit lines' in fact for fact in extra['check_facts']))
        description = '\n\n'.join((short['description'], extra['disclaimer'], ' '.join(short['hashtags'])))
        self.assertLessEqual(len(description), scriptwriter.DESCRIPTION_LIMIT)
        self.assertNotRegex(description, '[<>]')

    def test_a_tight_description_keeps_attribution_and_pins_the_rest(self):
        short = {**fear_item(), 'genre': 'fear', 'description': 'x' * 4600}
        clips = [shortmaker.archive_clip(match('a.jpg', licence='CC BY 4.0', author='Jane Doe', title='One'))]
        clips += [shortmaker.archive_clip(match(f'{n}.jpg', title=f'Public domain picture number {n}'))
                  for n in range(6)]
        extra = scriptwriter.with_visuals(short, clips)
        self.assertIn('Jane Doe', extra['disclaimer'])   # Attribution is the licence condition: never cut.
        self.assertIn('Public domain picture number 5', extra['pinned_comment'])
        self.assertNotIn('Public domain picture number 5', extra['disclaimer'])
        self.assertTrue(extra['description'].endswith('…'))   # The description gave way instead.
        description = '\n\n'.join((extra['description'], extra['disclaimer'], ' '.join(short['hashtags'])))
        self.assertLessEqual(len(description), scriptwriter.DESCRIPTION_LIMIT)
        roomy = scriptwriter.with_visuals({**short, 'description': 'Short.'}, clips)
        self.assertEqual(roomy['description'], 'Short.')
        self.assertIn('Public domain picture number 5', roomy['disclaimer'])
        self.assertEqual(scriptwriter.shorten_at_word('one two three four', 12), 'one two…')

    def test_an_explainer_without_real_pictures_is_unchanged(self):
        short = {'genre': 'explainer', 'description': 'About money.', 'disclaimer': 'Not financial advice.',
                 'hashtags': ['#Shorts'], 'pinned_comment': 'Hi', 'check_facts': []}
        extra = scriptwriter.with_visuals(short, [{'file': 'a.mp4', 'kind': 'stock', 'author': 'A'}, None])
        self.assertEqual(extra['disclaimer'], 'Not financial advice.')
        self.assertEqual(extra['pinned_comment'], 'Hi')
        self.assertEqual(extra['check_facts'], [])
        unchanged = scriptwriter.with_visuals({**fear_item(), 'genre': 'fear',
                                               'disclaimer': scriptwriter.FEAR_DISCLAIMER['record']},
                                              [{'file': 'a.mp4', 'kind': 'stock', 'author': 'A'}])
        self.assertEqual(unchanged['disclaimer'], scriptwriter.FEAR_DISCLAIMER['record'])


if __name__ == '__main__':
    unittest.main()
