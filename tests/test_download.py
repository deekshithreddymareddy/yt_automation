"""Offline regression tests for YouTube URL handling and download-before-transcribe."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from yt_dlp import YoutubeDL

from download import FORMAT, download_video, reject_active_stream, youtube_id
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
