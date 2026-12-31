"""Download one YouTube video (up to 1080p) to downloads/<video id>.mp4."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

from local_runtime import ROOT, executable

DOWNLOAD_DIR = ROOT / 'downloads'
# Prefer separate best video/audio; fall back to a combined stream. Both
# branches enforce the height limit. MP4 is a container, not a codec restriction.
FORMAT = 'bv[height<=1080]+ba/b[height<=1080]'
BOT_CHECK_MESSAGE = (
    "YouTube asked you to sign in to confirm you're not a bot. Try one of these options:\n"
    "1. Sign in to YouTube in Firefox, Chrome, or Edge, then run download.py for the same URL with "
    "--cookies-from-browser firefox (or chrome/edge); retry the pipeline after it downloads.\n"
    "2. Export your browser cookies to a Netscape cookies file and pass its path with "
    "--cookies-file PATH; retry the pipeline after it downloads. The file is read in place; "
    "its contents are not copied into the project or logged.\n"
    "3. Download the video in your browser and give pipeline.py the local video path, or upload the video "
    "in Local Shorts."
)
VIDEO_SUFFIXES = {
    '.3gp', '.avi', '.flv', '.m2ts', '.m4v', '.mkv', '.mov', '.mp4', '.mpeg',
    '.mpg', '.mts', '.ogv', '.ts', '.webm', '.wmv',
}


def identify_input(value: str | Path) -> tuple[str, str, Path | None]:
    """Return a stable job ID, canonical source text, and local path if applicable."""
    source = str(value).strip()
    try:
        video_id = youtube_id(source)
    except ValueError:
        path = Path(source).expanduser()
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Enter a valid YouTube video link or an existing, non-empty local video file path.') from None
        path = path.resolve()
        slug = re.sub(r'[^A-Za-z0-9_-]+', '-', path.stem).strip('-_').lower()[:40] or 'video'
        digest = hashlib.sha256(str(path).casefold().encode('utf-8')).hexdigest()[:10]
        return f'local-{slug}-{digest}', str(path), path
    return video_id, f'https://www.youtube.com/watch?v={video_id}', None


def is_bot_check_error(message: str) -> bool:
    lowered = message.lower().replace('’', "'")
    return any(phrase in lowered for phrase in (
        "sign in to confirm you're not a bot", "confirm you're not a bot",
        'confirm you are not a bot',
    ))


class _DownloadLogger:
    """Keep yt-dlp's diagnostics out of logs; the raised error is reported by the caller."""
    def debug(self, message: str) -> None:
        pass

    def warning(self, message: str) -> None:
        # Warnings can include request or cookie details, so do not echo them.
        pass

    def error(self, message: str) -> None:
        # Errors are surfaced from the exception path, where bot checks can be rewritten.
        pass


def youtube_id(url: str) -> str:
    """Parse supported single-video links locally, including cached/offline use."""
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or '').lower()
    if (parsed.scheme not in ('http', 'https') or parsed.username or parsed.password
            or parsed.port not in (None, 80, 443)):
        raise ValueError('Expected an http(s) YouTube video URL.')
    parts = parsed.path.strip('/').split('/')
    video_id = None
    if host in ('youtu.be', 'www.youtu.be') and len(parts) == 1:
        video_id = parts[0]
    elif host in ('youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com'):
        if parsed.path.rstrip('/') == '/watch':
            values = parse_qs(parsed.query).get('v', [])
            if len(values) == 1:
                video_id = values[0]
        elif len(parts) == 2 and parts[0] in ('shorts', 'live', 'embed'):
            video_id = parts[1]
    if video_id is None or not re.fullmatch(r'[A-Za-z0-9_-]{11}', video_id):
        raise ValueError('Use a YouTube watch, youtu.be, shorts, live archive, or embed link with a video ID.')
    return video_id


def reject_active_stream(info: dict, *, incomplete=False) -> None:
    if info.get('is_live') or info.get('live_status') in ('is_live', 'is_upcoming'):
        raise ValueError('This broadcast is live or upcoming. Use a completed video/live archive.')


def verify_video(path: Path) -> None:
    """Do not publish incomplete, audio-less, or over-limit downloads as cached files."""
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError('yt-dlp did not produce a completed MP4 file.')
    result = subprocess.run(
        [executable('ffprobe'), '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f'Downloaded video could not be read: {result.stderr[-2000:]}')
    metadata = json.loads(result.stdout)
    streams = metadata.get('streams', [])
    video = [s for s in streams if s.get('codec_type') == 'video']
    audio = [s for s in streams if s.get('codec_type') == 'audio']
    if not video or not audio:
        raise RuntimeError('Downloaded file must contain both video and audio.')
    if any(not 0 < s.get('height', 0) <= 1080 for s in video):
        raise RuntimeError('Downloaded video exceeds the 1080p height limit or has unknown dimensions.')
    if 'mp4' not in metadata.get('format', {}).get('format_name', '').split(','):
        raise RuntimeError('Downloaded file is not an MP4 container.')


def download_video(
    url: str,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | Path | None = None,
) -> Path:
    """Return a completed cached file, or download/merge it before publishing.

    Staging files live in downloads/.partial/<id>/ so an interrupted download
    is never mistaken for a completed MP4. yt-dlp resumes partial transfers.
    No GPU processing is done here. Optional browser or cookie-file authentication
    is passed directly to yt-dlp and is not copied into project files.
    """
    video_id = youtube_id(url)
    if cookies_from_browser not in (None, 'firefox', 'chrome', 'edge'):
        raise ValueError('cookies_from_browser must be firefox, chrome, or edge.')
    if cookies_from_browser and cookies_file:
        raise ValueError('Choose either --cookies-from-browser or --cookies-file.')
    target = DOWNLOAD_DIR / f'{video_id}.mp4'
    if target.is_file() and target.stat().st_size > 0:
        print(f'[DOWNLOAD] Already exists; skipping download: {target}', flush=True)
        return target
    if target.exists():
        raise RuntimeError(f'Cache path is empty or not a file: {target}. Remove it before retrying.')
    ffmpeg_dir = str(Path(executable('ffmpeg')).parent)
    deno = ROOT / '.tools' / 'deno' / 'deno.exe'
    if not deno.is_file():
        raise FileNotFoundError('Local Deno runtime missing. Rerun setup.ps1 for YouTube support.')
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise RuntimeError('yt-dlp is missing. Run setup.ps1 using the project .venv.') from exc
    staging = DOWNLOAD_DIR / '.partial' / video_id
    staging.mkdir(parents=True, exist_ok=True)
    options = {
        'format': FORMAT, 'noplaylist': True,
        'paths': {'home': str(staging)}, 'outtmpl': f'{video_id}.%(ext)s',
        'merge_output_format': 'mp4', 'ffmpeg_location': ffmpeg_dir,
        'postprocessors': [{'key': 'FFmpegVideoRemuxer', 'preferedformat': 'mp4'}],
        'js_runtimes': {'deno': {'path': str(deno)}},
        'cachedir': str(ROOT / '.tools' / 'yt-dlp-cache'),
        'match_filter': reject_active_stream, 'ignoreerrors': False,
        'continuedl': True, 'retries': 3, 'fragment_retries': 3, 'socket_timeout': 30,
        'noprogress': False, 'progress_delta': 1,
        'color': {'stdout': 'never', 'stderr': 'never'},
        'logger': _DownloadLogger(),
    }
    if cookies_from_browser:
        options['cookiesfrombrowser'] = (cookies_from_browser,)
    if cookies_file:
        # yt-dlp reads this path directly. Never copy, print, or serialize cookie data.
        options['cookiefile'] = str(Path(cookies_file).expanduser().resolve())
    print(f'[DOWNLOAD] Downloading {video_id} (best available up to 1080p)...', flush=True)
    # Reconstruct a canonical URL: drop tracking, timestamps, and playlist params.
    try:
        with YoutubeDL(options) as downloader:
            info = downloader.extract_info(f'https://www.youtube.com/watch?v={video_id}', download=True)
    except Exception as exc:
        if is_bot_check_error(str(exc)):
            raise RuntimeError(BOT_CHECK_MESSAGE) from None
        raise
    if not info or info.get('id') != video_id:
        raise RuntimeError('YouTube did not return the requested video.')
    completed = staging / f'{video_id}.mp4'
    verify_video(completed)
    completed.rename(target)  # Same volume; final filename appears only after successful merge.
    print(f'[DOWNLOAD] Saved: {target}', flush=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', help='YouTube video link you own or have permission to use.')
    cookies = parser.add_mutually_exclusive_group()
    cookies.add_argument('--cookies-from-browser', choices=('firefox', 'chrome', 'edge'),
                         help='Read the signed-in browser profile directly; cookies are not copied into the project.')
    cookies.add_argument('--cookies-file', type=Path,
                         help='Use an existing Netscape cookies file in place; its contents are not logged.')
    args = parser.parse_args()
    try:
        download_video(args.url, cookies_from_browser=args.cookies_from_browser, cookies_file=args.cookies_file)
    except KeyboardInterrupt:
        print('[DOWNLOAD] Cancelled. Partial data is retained for retry.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'[DOWNLOAD] ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
