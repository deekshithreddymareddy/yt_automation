"""Offline regression tests for YouTube URL handling and download-before-transcribe."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from yt_dlp import YoutubeDL

from download import BOT_CHECK_MESSAGE, FORMAT, download_video, reject_active_stream, verify_video, youtube_id
from transcribe import main as transcribe_main, transcribe_video

VIDEO_ID = 'AbCdEfGhI12'
URL = f'https://www.youtube.com/watch?v={VIDEO_ID}'


class DownloadTests(unittest.TestCase):
    def test_video_url_variants_share_one_id(self):
        urls = [URL, URL + '&list=PLtest&t=30', f'https://youtu.be/{VIDEO_ID}?si=test',
                f'https://www.youtube.com/live/{VIDEO_ID}?si=test',
                f'https://m.youtube.com/shorts/{VIDEO_ID}',
                f'https://www.youtube.com/embed/{VIDEO_ID}']
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(youtube_id(url), VIDEO_ID)

    def test_non_video_and_lookalike_urls_are_rejected(self):
        for url in ['https://youtube.com.evil.example/watch?v=' + VIDEO_ID,
                    'https://www.youtube.com/playlist?list=PLtest',
                    'file:///local.mp4', 'https://www.youtube.com/watch?v=../escape',
                    'https://127.0.0.1/video', 'https://user:pass@youtube.com/watch?v=' + VIDEO_ID]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                youtube_id(url)

    def test_cache_hit_skips_downloader_and_ffmpeg_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = Path(directory) / f'{VIDEO_ID}.mp4'
            cached.write_bytes(b'existing completed file')
            with patch('download.DOWNLOAD_DIR', Path(directory)), patch('yt_dlp.YoutubeDL') as ydl, \
                    patch('download.executable') as executable, redirect_stdout(io.StringIO()):
                self.assertEqual(download_video(URL), cached)
            ydl.assert_not_called()
            executable.assert_not_called()

    def test_partial_file_is_not_treated_as_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged = root / '.partial' / VIDEO_ID
            staged.mkdir(parents=True)
            (staged / f'{VIDEO_ID}.mp4.part').write_bytes(b'partial')
            deno = root / '.tools' / 'deno' / 'deno.exe'
            deno.parent.mkdir(parents=True)
            deno.touch()
            with patch('download.DOWNLOAD_DIR', root), patch('download.ROOT', root), \
                    patch('download.executable', return_value='ffmpeg.exe'), patch('yt_dlp.YoutubeDL') as ydl, \
                    redirect_stdout(io.StringIO()):
                ydl.return_value.__enter__.return_value.extract_info.side_effect = RuntimeError('network interrupted')
                with self.assertRaisesRegex(RuntimeError, 'network interrupted'):
                    download_video(URL)
            self.assertFalse((root / f'{VIDEO_ID}.mp4').exists())

    def test_running_and_upcoming_streams_are_rejected_but_archives_work(self):
        for status in ('is_live', 'is_upcoming'):
            with self.assertRaisesRegex(ValueError, 'completed video'):
                reject_active_stream({'live_status': status})
        reject_active_stream({'live_status': 'was_live'})

    def test_real_ytdlp_selector_caps_height_and_includes_audio(self):
        # No downloads: exercise yt-dlp's actual selector on known format metadata.
        info = {'id': VIDEO_ID, 'title': 'Original fixture', 'extractor': 'test',
                'formats': [
                    {'format_id': 'audio', 'url': 'https://example.invalid/a.m4a',
                     'ext': 'm4a', 'vcodec': 'none', 'acodec': 'mp4a.40.2', 'abr': 128},
                    *[{'format_id': str(height), 'url': f'https://example.invalid/{height}.mp4',
                       'ext': 'mp4', 'height': height, 'width': height * 16 // 9,
                       'vcodec': 'avc1.640028', 'acodec': 'none', 'tbr': height * 2}
                      for height in (720, 1080, 2160)],
                ]}
        with YoutubeDL({'format': FORMAT, 'quiet': True, 'cachedir': False}) as ydl:
            result = ydl.process_ie_result(info, download=False)
        self.assertEqual([f['format_id'] for f in result['requested_formats']], ['1080', 'audio'])


def probed(streams, container='mov,mp4,m4a,3gp,3g2,mj2', code=0, error=''):
    """What ffprobe answers about a downloaded file, in place of running it."""
    answer = type('Done', (), {'returncode': code, 'stdout': json.dumps({'streams': streams, 'format': {'format_name': container}}),
                               'stderr': error})()
    return patch('download.subprocess.run', return_value=answer), patch('download.executable', return_value='ffprobe.exe')


PICTURE, SOUND = {'codec_type': 'video', 'height': 1080}, {'codec_type': 'audio'}


class VerifyTests(unittest.TestCase):
    """A download is used only when it is complete: a picture of at most 1080 lines, sound, in an MP4."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.file = Path(self.folder.name) / f'{VIDEO_ID}.mp4'
        self.file.write_bytes(b'video')

    def refused(self, words, streams, **about):
        run, tool = probed(streams, **about)
        with run, tool, self.assertRaisesRegex(RuntimeError, words):
            verify_video(self.file)

    def test_a_complete_video_passes(self):
        for streams in ([PICTURE, SOUND], [{'codec_type': 'video', 'height': 360}, SOUND, {'codec_type': 'subtitle'}]):
            run, tool = probed(streams)
            with run as ran, tool:
                verify_video(self.file)
            self.assertIn(str(self.file), ran.call_args.args[0])
            self.assertEqual(ran.call_args.kwargs['timeout'], 60)     # a file ffprobe hangs on does not hold the queue

    def test_a_missing_or_empty_file_is_refused_before_it_is_read(self):
        empty = Path(self.folder.name) / 'empty.mp4'
        empty.touch()
        for path in (empty, Path(self.folder.name) / 'none.mp4', Path(self.folder.name)):
            with patch('download.subprocess.run') as ran, self.assertRaisesRegex(RuntimeError, 'did not produce a completed MP4'):
                verify_video(path)
            ran.assert_not_called()

    def test_a_file_without_picture_or_without_sound_is_refused(self):
        self.refused('both video and audio', [PICTURE])
        self.refused('both video and audio', [SOUND])
        self.refused('both video and audio', [])

    def test_a_picture_over_1080_lines_or_of_unknown_size_is_refused(self):
        self.refused('1080p height limit', [{'codec_type': 'video', 'height': 1440}, SOUND])
        self.refused('1080p height limit', [{'codec_type': 'video'}, SOUND])
        self.refused('1080p height limit', [PICTURE, {'codec_type': 'video', 'height': 2160}, SOUND])

    def test_another_container_is_refused(self):
        self.refused('not an MP4 container', [PICTURE, SOUND], container='matroska,webm')

    def test_a_file_ffprobe_cannot_read_says_why(self):
        self.refused('could not be read: moov atom not found', [], code=1, error='moov atom not found')


class DownloadEndTests(unittest.TestCase):
    """What happens after yt-dlp answers: the file appears under its final name only when it is the right, complete video."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        deno = self.root / '.tools' / 'deno' / 'deno.exe'
        deno.parent.mkdir(parents=True)
        deno.touch()

    def download(self, answer=None, error=None, verify=None, **options):
        def extract(url, download):
            self.asked = url
            (self.root / '.partial' / VIDEO_ID / f'{VIDEO_ID}.mp4').write_bytes(b'video')
            if error:
                raise error
            return answer

        with patch('download.DOWNLOAD_DIR', self.root), patch('download.ROOT', self.root), \
                patch('download.executable', return_value='ffmpeg.exe'), patch('yt_dlp.YoutubeDL') as ydl, \
                patch('download.verify_video', side_effect=verify) as checked, redirect_stdout(io.StringIO()):
            ydl.return_value.__enter__.return_value.extract_info.side_effect = extract
            self.options, self.checked = ydl, checked
            return download_video(URL + '&t=42s&list=PL123', **options)

    def test_a_good_download_gets_its_final_name(self):
        target = self.download({'id': VIDEO_ID})
        self.assertEqual(target, self.root / f'{VIDEO_ID}.mp4')
        self.assertEqual(target.read_bytes(), b'video')
        self.assertFalse((self.root / '.partial' / VIDEO_ID / f'{VIDEO_ID}.mp4').exists())
        self.assertEqual(self.asked, URL)                       # the timestamp and the playlist are left out
        self.checked.assert_called_once()

    def test_another_video_than_the_one_asked_for_is_not_kept(self):
        for answer in ({'id': 'zzzzzzzzzzz'}, None, {}):
            with self.assertRaisesRegex(RuntimeError, 'did not return the requested video'):
                self.download(answer)
            self.assertFalse((self.root / f'{VIDEO_ID}.mp4').exists())
            self.checked.assert_not_called()

    def test_a_download_that_fails_its_check_is_not_kept(self):
        with self.assertRaisesRegex(RuntimeError, 'both video and audio'):
            self.download({'id': VIDEO_ID}, verify=RuntimeError('Downloaded file must contain both video and audio.'))
        self.assertFalse((self.root / f'{VIDEO_ID}.mp4').exists())

    def test_youtubes_bot_check_is_explained_with_what_to_do(self):
        with self.assertRaises(RuntimeError) as failed:
            self.download(error=Exception("ERROR: [youtube] Sign in to confirm you\u2019re not a bot. Use --cookies"))
        self.assertEqual(str(failed.exception), BOT_CHECK_MESSAGE)
        self.assertIsNone(failed.exception.__cause__)           # yt-dlp's own words are not carried along

    def test_cookies_go_to_yt_dlp_and_only_one_kind_at_a_time(self):
        self.download({'id': VIDEO_ID}, cookies_from_browser='firefox')
        self.assertEqual(self.options.call_args.args[0]['cookiesfrombrowser'], ('firefox',))
        self.assertNotIn('cookiefile', self.options.call_args.args[0])
        with self.assertRaisesRegex(ValueError, 'firefox, chrome, or edge'):
            download_video(URL, cookies_from_browser='safari')
        with self.assertRaisesRegex(ValueError, 'Choose either'):
            download_video(URL, cookies_from_browser='chrome', cookies_file='cookies.txt')


class TranscriptionInputTests(unittest.TestCase):
    def test_cli_passes_url_unchanged(self):
        with patch('sys.argv', ['transcribe.py', URL]), patch('transcribe.transcribe_video') as transcribe:
            self.assertEqual(transcribe_main(), 0)
        self.assertEqual(transcribe.call_args.args[0], URL)

    def test_url_downloads_before_worker_and_uses_id_for_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ('model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json'):
                (root / name).touch()
            downloaded = (root / f'{VIDEO_ID}.mp4').resolve()
            downloaded.touch()

            def start_worker(command):
                self.assertEqual(Path(command[2]), downloaded)
                destination = Path(command[command.index('--output') + 1])
                destination.write_text(json.dumps({'duration': 1, 'segments': [], 'words': []}))
                from unittest.mock import Mock
                return Mock(wait=lambda: 0)

            with patch('transcribe.ROOT', root), patch('transcribe.MODEL_DIR', root), \
                    patch('download.download_video', return_value=downloaded) as download, \
                    patch('transcribe.subprocess.Popen', side_effect=start_worker), redirect_stdout(io.StringIO()):
                output = transcribe_video(URL)
            download.assert_called_once_with(URL)
            self.assertEqual(output, root / 'outputs' / VIDEO_ID / 'transcript.json')
            self.assertEqual(json.loads(output.read_text())['words'], [])


if __name__ == '__main__':
    unittest.main()
