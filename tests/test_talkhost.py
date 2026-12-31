"""The talking host (talkhost.py): where he speaks, what he is given to say, and his place in the app's queue.

Nothing is filmed here: the film engine and the graphics card are never asked for. The cut into the video is real FFmpeg work
on a short made-up video, to prove that it changes the pictures it should, no others, and never the sound or the length.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

import cv2
import numpy as np

import autopilot
from autopilot import AutopilotError, AutopilotService
import longedit
import talkhost


def story(count=60, each=4.4, gap=0.6):
    """Sentences of `each` seconds with `gap` seconds between them."""
    return [{'text': f'Sentence {n}.', 'start': round(n * (each + gap), 3), 'end': round(n * (each + gap) + each, 3)} for n in range(count)]


class WhereHeSpeaks(unittest.TestCase):
    def setUp(self):
        self.lines, self.duration = story(), 60 * 5.0 + 12

    def test_the_rhythm_is_ten_seconds_of_him_and_about_twenty_of_pictures(self):
        rows = talkhost.choose(self.lines, self.duration)
        self.assertGreater(len(rows), 7)
        self.assertGreaterEqual(rows[0]['on'], talkhost.FIRST_FROM)
        self.assertLess(rows[0]['on'], 25)
        for row in rows:
            self.assertLessEqual(row['end'] - row['start'], talkhost.LONGEST)
            self.assertGreaterEqual(row['end'] - row['start'], talkhost.SHORTEST)
        gaps = [after['on'] - before['off'] for before, after in zip(rows, rows[1:])]
        self.assertGreaterEqual(min(gaps), talkhost.FEWEST_PICTURES)
        self.assertTrue(14 <= sum(gaps) / len(gaps) <= 26, gaps)
        self.assertTrue(0.2 <= sum(row['off'] - row['on'] for row in rows) / self.duration <= 0.4)

    def test_he_says_whole_sentences_and_never_the_last_one(self):
        rows = talkhost.choose(self.lines, self.duration)
        for row in rows:
            self.assertEqual(row['start'], self.lines[row['first']]['start'])
            self.assertEqual(row['end'], self.lines[row['last']]['end'])
            self.assertLess(row['on'], row['start'])
            self.assertGreater(row['off'], row['end'])
            self.assertLessEqual(row['off'], self.lines[row['last'] + 1]['start'])
            self.assertLess(row['last'], len(self.lines) - 1)
        self.assertLessEqual(rows[-1]['off'], self.duration - talkhost.END_CLEAR)

    def test_he_never_covers_a_name_a_map_a_document_or_a_real_face(self):
        shots = [{'start': n * 10.0, 'end': n * 10.0 + 10, 'kind': kind, 'source': 'archive'}
                 for n, kind in enumerate(['photo', 'map', 'photo', 'photo', 'document', 'photo', 'portrait', 'photo'] * 4)]
        labels = [{'text': 'NOON', 'start': 23.0, 'end': 26.0}, {'text': 'A NAME', 'start': 152.0, 'end': 155.0}]
        rows = talkhost.choose(self.lines, self.duration, shots=shots, labels=labels)
        self.assertTrue(rows)
        for start, end in talkhost.protected(shots, labels):
            self.assertFalse([row for row in rows if row['on'] < end - 0.001 and row['off'] > start + 0.001], (start, end))

    def test_a_held_silence_belongs_to_a_picture(self):
        lines = [dict(line) for line in self.lines]
        for line in lines[20:]:  # Two and a half seconds of nothing before sentence 20.
            line['start'], line['end'] = line['start'] + 2.0, line['end'] + 2.0
        for row in talkhost.choose(lines, self.duration + 2):
            self.assertFalse(row['first'] < 20 <= row['last'])

    def test_a_painted_picture_gives_way_before_a_real_one(self):
        shots = [{'start': n * 5.0, 'end': n * 5.0 + 5, 'kind': 'photo', 'source': 'ai' if n in (12, 13) else 'archive'} for n in range(60)]
        rows = talkhost.choose(self.lines, self.duration, shots=shots)
        self.assertTrue([row for row in rows if row['on'] < 65 and row['off'] > 65], rows)

    def test_a_video_with_no_room_for_him_gets_nothing(self):
        self.assertEqual(talkhost.choose(self.lines, self.duration, labels=[{'start': 0, 'end': 999}]), [])
        self.assertEqual(talkhost.choose([], 100.0), [])


class WhatHeGets(unittest.TestCase):
    def test_a_film_has_room_for_his_words(self):
        for seconds in (3.0, 3.72, 3.73, 6.9, 9.8, 10.13, 12.9):
            windows = talkhost.windows_for(seconds)
            self.assertGreaterEqual(talkhost.film_seconds(windows), seconds - 1e-9)
            if windows > 1:
                self.assertLess(talkhost.film_seconds(windows - 1), seconds)
        self.assertEqual(talkhost.film_seconds(3), 10.12)

    def test_his_sound_is_his_sentences_then_silence(self):
        rate = 24000
        voice = np.full(rate * 30, 0.5, np.float32)
        piece = {'film_from': 10.0, 'end': 17.0, 'windows': 3}
        sound = talkhost.piece_sound(voice, rate, piece)
        self.assertEqual(len(sound), round(10.12 * rate))
        self.assertAlmostEqual(float(sound[rate * 3]), 0.5, places=5)
        self.assertEqual(float(np.abs(sound[round(7.07 * rate):]).max()), 0.0)
        self.assertEqual(float(sound[0]), 0.0)

    def test_the_chapters_captions_become_one_file_of_subtitles(self):
        def chapter(text, label):
            return longedit.chapter_ass({'card': 0.0, 'duration': 20.0}, [], [{'start': 1.5, 'end': 3.0, 'text': text}], number=1, total=2, title='T',
                                        footage=set(), subtitles=True, studio=True, genre='fear', labels=[{'start': 5, 'end': 8, 'text': label}],
                                        accents={}, tag=0)
        made = talkhost.only_subtitles([chapter('First, with a comma', 'NOON'), chapter('Second', 'NIGHT')], [0.0, 61.25])
        rows = [line for line in made.splitlines() if line.startswith('Dialogue:')]
        self.assertEqual(len(rows), 2)
        self.assertIn('0:00:01.50,0:00:03.00,Sub', rows[0])
        self.assertTrue(rows[0].endswith('First, with a comma'))
        self.assertIn('0:01:02.75,0:01:04.25,Sub', rows[1])
        self.assertIn('[V4+ Styles]', made)


class Folder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def video(self, folder: Path, seconds=30):
        """A finished video as the app leaves it: blue pictures, a tone, its voice, its times and its subtitles."""
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run([talkhost._tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', f'color=c=0x203040:s=1920x1080:r=30:d={seconds}', '-f', 'lavfi',
                        '-i', f'sine=frequency=220:duration={seconds}:sample_rate=48000', '-vf', 'scale=out_color_matrix=bt709,format=yuv420p',
                        '-colorspace', 'bt709', '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', str(folder / 'long1.mp4')], check=True)
        chapter = folder / 'chapter1.ass'
        chapter.write_text(longedit.ASS_HEADER.format(width=1920, height=1080) + longedit.FEAR_STYLES + longedit.EVENTS
                           + 'Dialogue: 3,0:00:10.00,0:00:14.00,Sub,,0,0,0,,Words\n', encoding='utf-8')
        talkhost.keep(folder, np.sin(np.arange(24000 * seconds) / 20).astype(np.float32) * 0.2, 24000, story(6, 4.4, 0.6), seconds, [0.0], [chapter])
        return folder


class TheCut(Folder):
    def test_he_is_on_the_screen_in_his_piece_and_nowhere_else(self):
        folder = self.video(self.root / 'run')
        plan = talkhost.make_plan(folder)
        self.assertEqual(len(plan['pieces']), 1)
        piece = plan['pieces'][0]
        for name, size in (('films', (832, 480)), ('sharp', (1920, 1108))):  # A stand-in for his film: his own picture, not moving.
            (folder / 'host1' / name).mkdir(parents=True, exist_ok=True)
            still = cv2.resize(cv2.imread(str(talkhost.STILL.parent / 'host_832x480.png')), size)
            cv2.imwrite(str(folder / 'still.png'), still)
            subprocess.run([talkhost._tool('ffmpeg'), '-v', 'error', '-y', '-loop', '1', '-r', '25', '-i', str(folder / 'still.png'), '-frames:v',
                            str(93 + 80 * (piece['windows'] - 1)), '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'ultrafast',
                            str(folder / 'host1' / name / f'{piece["name"]}.mp4')], check=True)
        made = talkhost.cut_in(folder, plan, say=lambda text: None)

        def frames(path):
            film = cv2.VideoCapture(str(path))
            while True:
                there, frame = film.read()
                if not there:
                    return
                yield cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA).astype(int)
        changed = [float(np.abs(a - b).mean()) > 12 for a, b in zip(frames(folder / 'long1.mp4'), frames(made))]
        self.assertEqual(len(changed), 900)
        self.assertEqual([n for n, new in enumerate(changed) if new], list(range(round(piece['on'] * 30), round(piece['off'] * 30))))

        def sound(path):
            return hashlib.sha256(subprocess.run([talkhost._tool('ffmpeg'), '-v', 'error', '-i', str(path), '-vn', '-c:a', 'copy', '-f', 'adts', '-'],
                                                 capture_output=True, check=True).stdout).hexdigest()
        self.assertEqual(sound(folder / 'long1.mp4'), sound(made))

    def test_an_older_video_says_why_it_cannot_have_him(self):
        with self.assertRaisesRegex(talkhost.HostError, 'long1.mp4'):
            talkhost.make_plan(self.root)

    def test_the_voice_is_kept_whole(self):
        folder = self.video(self.root / 'run', 12)
        with wave.open(str(folder / talkhost.VOICE)) as kept:
            self.assertEqual((kept.getframerate(), kept.getnframes()), (24000, 24000 * 12))
        self.assertTrue(talkhost.possible(folder) or talkhost.ready())

    def test_filming_can_be_stopped(self):
        with self.assertRaises(talkhost.Stopped):
            talkhost._run([talkhost.sys.executable, '-c', 'import time; time.sleep(60)'], self.root, 'the filming', self.root / 'book.log', stop=lambda: True)
        with self.assertRaisesRegex(talkhost.HostError, 'it broke'):
            talkhost._run([talkhost.sys.executable, '-c', 'raise SystemExit("it broke")'], self.root, 'the filming', self.root / 'book.log')


class InTheApp(Folder):
    RUN = 'a' * 32

    def service(self, **changes):
        folder = self.root / 'autopilot' / self.RUN
        folder.mkdir(parents=True, exist_ok=True)
        run = {'id': self.RUN, 'niche': 'ghost stories', 'kind': 'long', 'status': 'ready', 'count': 1, 'created_at': '2026-12-25T00:00:00+00:00',
               'message': 'Ready.', 'notes': [], 'shorts': [{'index': 1, 'kind': 'long', 'status': 'ready'}], **changes}
        (folder / 'run.json').write_text(json.dumps(run), encoding='utf-8')
        for name in (talkhost.VOICE, talkhost.TIMES, talkhost.SUBTITLES, 'long1.mp4'):
            (folder / name).write_bytes(b'x')
        service = AutopilotService(self.root, engine_factory=lambda: None, youtube_factory=lambda: None)
        self.addCleanup(service.close)
        return service

    def wait(self, service, *states):
        for _ in range(100):
            host = service.snapshot(self.RUN).get('host') or {}
            if host.get('status') in states:
                return host
            time.sleep(0.05)
        self.fail(f'The host never became {states}: {host}')

    def test_he_is_filmed_in_the_queue_and_the_video_stays_ready(self):
        service = self.service()
        with patch.object(talkhost, 'ready', lambda: ''), patch.object(talkhost, 'make', lambda folder, say, stop: say('Filming...')):
            self.assertTrue(service.snapshot(self.RUN)['can_film_host'])
            service.film_host(self.RUN)
            host = self.wait(service, 'ready')
        self.assertEqual(host['video_url'], f'/autopilot/{self.RUN}/long1_host.mp4')
        self.assertEqual(service.snapshot(self.RUN)['status'], 'ready')
        self.assertFalse(autopilot.made_elsewhere(self.root / 'autopilot' / self.RUN))
        self.assertTrue(autopilot.FILE_NAME.fullmatch('long1_host.mp4'))

    def test_a_failure_is_told_and_he_can_be_asked_for_again(self):
        service = self.service()

        def fails(folder, say, stop):
            raise talkhost.HostError('The card is full.')
        with patch.object(talkhost, 'ready', lambda: ''), patch.object(talkhost, 'make', fails):
            service.film_host(self.RUN)
            self.assertEqual(self.wait(service, 'error')['message'], 'The card is full.')
            service.film_host(self.RUN)

    def test_not_twice_and_not_for_an_unfinished_video(self):
        service = self.service(host={'status': 'ready', 'message': ''})
        with patch.object(talkhost, 'ready', lambda: ''), patch.object(service, 'start_worker'):
            service.film_host(self.RUN)
            with self.assertRaisesRegex(AutopilotError, 'already'):
                service.film_host(self.RUN)
        with self.assertRaises(AutopilotError):
            service.film_host('b' * 32)

    def test_a_restart_in_the_middle_offers_to_go_on(self):
        service = self.service(host={'status': 'making', 'message': 'Filming...'})
        with patch.object(talkhost, 'ready', lambda: ''):
            shown = service.snapshot(self.RUN)
        self.assertEqual(shown['host']['status'], 'stopped')
        self.assertTrue(shown['can_film_host'])


if __name__ == '__main__':
    unittest.main()
