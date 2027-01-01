"""Local-only FastAPI page and one-worker FIFO queue for pipeline.run."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
from contextlib import asynccontextmanager, ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
from queue import Full, Queue
import re
import shutil
import threading
import time
from typing import Literal
from uuid import uuid4
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from autopilot import MAX_SHORTS, AutopilotError, AutopilotService
from claude_ai import AIError, claude_allowed, status as ai_status
from config import SHARED_UPLOAD_LIMIT_GB, UPLOAD_DISK_RESERVE_GB
from discover import DiscoveryError, DiscoveryService
from download import BOT_CHECK_MESSAGE, VIDEO_SUFFIXES, identify_input, is_bot_check_error, youtube_id
from genre import resolve as resolve_genre
from local_runtime import ROOT
from market.brain import MarketBrain, MarketError, MarketTicker
import musicbank
from pipeline import PipelineBusyError, PipelineError, pipeline_lock, run
from seo.api import SEOService, install_seo
from topicbank import TopicBank, TopicError, wiki_contact

STAGES = ('download', 'transcribe', 'highlights', 'render')
# The market brain looks at the day every 10 minutes, the first time 1 minute after the app starts.
MARKET_TICK_SECONDS, MARKET_FIRST_TICK = 600, 60
TERMINAL = ('done', 'error')


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def size_words(count: int) -> str:
    """A number of bytes the way a person says it: 512 MB, 3.2 GB."""
    if count >= 1024 ** 3:
        return f'{count / 1024 ** 3:.1f} GB'
    return f'{max(1, round(count / 1024 ** 2))} MB'


def upload_problem(declared: str | None, limit: int | None, free: int, reserve: int) -> tuple[str, int] | None:
    """Why an upload is refused before a byte of it is kept, as (words, HTTP status), or None when it may come.

    declared is the request's Content-Length: the file and a little more. A browser always sends it."""
    if declared is None or not declared.isdigit():
        return 'The upload does not say how large it is.', 411
    size = int(declared)
    if limit is not None and size > limit:
        return f'This file is {size_words(size)}. A video file can be at most {size_words(limit)} here.', 413
    if size > free - reserve:
        return (f'There is not enough room on the disk for this file: it is {size_words(size)}, '
                f'and {size_words(max(0, free - reserve))} can be used.'), 507
    return None


def safe_upload_name(filename: str | None) -> str:
    name = (filename or '').replace('\\', '/').rsplit('/', 1)[-1]
    name = ''.join(character for character in name if character.isprintable()).strip()[:200]
    if not name or Path(name).suffix.lower() not in VIDEO_SUFFIXES:
        raise HTTPException(422, 'Choose a video file such as .mp4, .mov, .mkv, or .webm.')
    return name


class JobRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    url: str = Field(min_length=1, max_length=2048)
    language: Literal['en'] = 'en'  # English speech only; the audio is always transcribed as English.
    top: int = Field(default=5, ge=1, le=8, strict=True)

    @field_validator('url')
    @classmethod
    def validate_url(cls, value: str) -> str:
        try:
            video_id = youtube_id(value)
        except ValueError as exc:
            raise ValueError('Enter a valid YouTube video link (watch, youtu.be, shorts, or live archive).') from exc
        return f'https://www.youtube.com/watch?v={video_id}'


class DiscoverRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    topic: str = Field(min_length=2, max_length=80)
    source: Literal['creative_commons', 'channels'] = 'creative_commons'
    channels: list[str] = Field(default_factory=list, max_length=10)
    auto: bool = False
    refresh: bool = False
    top: int = Field(default=5, ge=1, le=8, strict=True)


class UseVideoRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    video_id: str = Field(pattern=r'^[A-Za-z0-9_-]{11}$')
    top: int = Field(default=5, ge=1, le=8, strict=True)


class AutopilotRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    niche: str = Field(min_length=2, max_length=80)
    count: int = Field(default=1, ge=1, le=MAX_SHORTS, strict=True)
    voice: str = Field(default='af_heart', pattern=r'^[a-z]{2}_[a-z]{2,20}$')
    kind: Literal['shorts', 'long'] = 'shorts'
    minutes: int = Field(default=10, ge=10, le=20, strict=True)
    subtitles: bool = True
    look: Literal['footage', 'presenter'] = 'footage'
    topic_id: str | None = Field(default=None, pattern=r'^[0-9a-f]{12}$')  # An idea chosen from the niche's list.
    topic: str | None = Field(default=None, min_length=3, max_length=300)  # What the creator typed: a topic or a small prompt.
    genre: Literal['auto', 'explainer', 'fear'] = 'auto'  # 'auto': the niche decides (genre.detect_genre).


class PostedRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    short: int = Field(ge=1, le=MAX_SHORTS, strict=True)
    posted: bool = True


class PlanAnswerRequest(BaseModel):
    """The owner's word on a waiting story plan, or "go on" for a story that stopped (autopilot.answer_plan)."""
    model_config = ConfigDict(extra='forbid')
    action: Literal['approve', 'change', 'drop', 'go_on']
    changes: str = Field(default='', max_length=2000)


class RetentionRequest(BaseModel):
    """The share of viewers still watching at 0:30, 1:00 and 2:00, as YouTube Studio shows it."""
    model_config = ConfigDict(extra='forbid')
    intro: float = Field(ge=0, le=100)
    at60: float | None = Field(default=None, ge=0, le=100)
    at120: float | None = Field(default=None, ge=0, le=100)


class TopicsRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    niche: str = Field(min_length=2, max_length=80)
    genre: Literal['auto', 'explainer', 'fear'] = 'auto'


class TypedTopicRequest(BaseModel):
    """An idea the owner typed (a case such as "Dyatlov Pass (1959)"): added to the niche's list and, for fear,
    put through the free Wikipedia safety gate at once, so a run made from it has its case file."""
    model_config = ConfigDict(extra='forbid')
    niche: str = Field(min_length=2, max_length=80)
    topic: str = Field(min_length=2, max_length=120)
    wikipedia: str = Field(default='', max_length=200)
    angle: str = Field(default='', max_length=200)
    genre: Literal['auto', 'explainer', 'fear'] = 'auto'


class TopicStatusRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['skipped', 'new']


class MarketGoRequest(BaseModel):
    """"Let the app decide": start today's decision (or a new one); idea_id picks one of its alternatives."""
    model_config = ConfigDict(extra='forbid')
    decision_id: str | None = Field(default=None, pattern=r'^[0-9a-f]{12}$')
    idea_id: str | None = Field(default=None, pattern=r'^[0-9a-f]{12}$')


class MarketSkipRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    idea_id: str = Field(pattern=r'^[0-9a-f]{12}$')
    lane: Literal['core', 'explore'] = 'core'


class MarketSettingsRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    auto_daily: bool | None = None
    auto_make: bool | None = None
    hour: int | None = Field(default=None, ge=0, le=23, strict=True)
    test_short_every_week: bool | None = None
    daily_dollars: float | None = Field(default=None, ge=0, le=5)
    channel: str | None = Field(default=None, min_length=2, max_length=200)


class MarketLinkRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    number: int = Field(ge=1, le=MAX_SHORTS, strict=True)
    url: str = Field(min_length=11, max_length=300)


class MarketConfirmRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    video_id: str = Field(pattern=r'^[A-Za-z0-9_-]{11}$')
    run_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    yes: bool


class MarketWinnerRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    decision_id: str = Field(pattern=r'^[0-9a-f]{12}$')
    angle: str = Field(min_length=2, max_length=60)
    thumb: str | None = Field(default=None, max_length=60)


JOB_FILE = 'job.json'  # Beside a job's clips: its source and their titles and descriptions. Never served.


class JobManager:
    """One dedicated thread owns all pipeline work; HTTP handlers stay responsive."""
    def __init__(self, runner, output_root: Path, queue_limit: int = 10):
        self.runner = runner
        self.output_root = output_root.resolve()
        self.media_root = self.output_root / '.web_jobs'
        self.media_root.mkdir(parents=True, exist_ok=True)
        self.queue = Queue(maxsize=queue_limit)
        self.lock = threading.RLock()
        self.jobs = {}
        self.sources = {}
        self.closing = False
        self.public = False
        self.thread = threading.Thread(target=self._work, name='shorts-pipeline-worker', daemon=False)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        with self.lock:
            self.closing = True
        # Finish the active job, then mark waiting jobs stopped. Waiting here
        # avoids orphaning a transcription subprocess or releasing the GPU lock
        # while it is still working. The lifespan runs this join off the event loop.
        self.queue.put(None)
        self.thread.join()

    def submit(self, request: JobRequest, *, source_name: str | None = None, credit: str | None = None) -> dict:
        video_id = youtube_id(request.url)
        return self._submit(request.url, video_id, source_name or video_id, request.language, request.top, credit)

    def submit_source(self, source: str | Path, source_name: str, language: str, top: int) -> dict:
        video_id, canonical_source, local_path = identify_input(source)
        return self._submit(str(local_path or canonical_source), video_id, source_name, language, top)

    def _submit(self, source: str, video_id: str, source_name: str, language: str, top: int,
                credit: str | None = None) -> dict:
        with self.lock:
            if self.closing:
                raise HTTPException(503, 'The local server is stopping. Start it again before submitting a job.')
            job_id = uuid4().hex
            job = {
                'id': job_id, 'video_id': video_id, 'source_name': source_name,
                'language': language, 'top': top, 'status': 'queued',
                'message': 'Waiting for the next available slot.', 'created_at': timestamp(),
                'started_at': None, 'finished_at': None, 'started_clock': None,
                'elapsed_seconds': 0.0, 'completed_stages': 0, 'total_stages': 4,
                'clips': [], 'error': None, 'failed_stage': None, 'resume_command': None, 'timings': {},
                'ai': None, 'credit': credit,
            }
            self.jobs[job_id] = job
            self.sources[job_id] = source
            try:
                self.queue.put_nowait(job_id)
            except Full:
                del self.jobs[job_id]
                del self.sources[job_id]
                raise HTTPException(429, 'The queue is full. Wait for a job to finish and try again.')
            return self.snapshot(job_id)

    def snapshot(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise HTTPException(404, 'Job not found. The server may have restarted; submit the source again to reuse saved work.')
            result = deepcopy(job)
            started = result.pop('started_clock')
            if started is not None and result['status'] not in TERMINAL:
                result['elapsed_seconds'] = round(time.monotonic() - started, 1)
            pending = [key for key, item in self.jobs.items() if item['status'] == 'queued']
            result['queue_position'] = pending.index(job_id) + 1 if job_id in pending else 0
            if self.public:
                result['resume_command'] = None
                # Shared-link visitors see the editor used, not the owner's usage or costs.
                result['ai'] = {'engine': result['ai'].get('engine')} if result.get('ai') else None
                result['timings'] = {stage: {key: value for key, value in details.items()
                                           if key in ('seconds', 'status')}
                                     for stage, details in result['timings'].items()}
                if result['status'] == 'error':
                    result['error'] = result['message'] = (BOT_CHECK_MESSAGE if is_bot_check_error(result['error'] or '')
                        else 'Video processing failed. Ask the host to check the local server log and retry.')
                elif result['status'] == 'done':
                    result['message'] = f"{len(result['clips'])} of {result['top']} requested clip(s) ready."
                    if any(clip.get('review_required') for clip in result['clips']):
                        result['message'] += ' Review draft clips before publishing.'
                elif result['status'] in STAGES:
                    result['message'] = f"Working on {result['status']}..."
            return result

    def _progress(self, job_id: str, event: dict) -> None:
        with self.lock:
            job = self.jobs[job_id]
            stage = event.get('stage')
            if stage in STAGES:
                job['status'] = stage
                job['completed_stages'] = int(event.get('completed_stages', 0))
                if event.get('status') == 'cached':
                    job['message'] = f'{stage.capitalize()} reused from the local cache.'
                else:
                    job['message'] = str(event.get('message', 'Working...'))
            if stage == 'pipeline' and event.get('status') == 'completed':
                job['completed_stages'] = 4
                job['message'] = 'Preparing your clips...'

    def active(self) -> list[dict]:
        """The clip jobs waiting or at work, so a refreshed page finds them again."""
        with self.lock:
            ids = [job_id for job_id, job in self.jobs.items() if job['status'] not in TERMINAL]
        return [self.snapshot(job_id) for job_id in ids]

    def saved(self) -> list[dict]:
        """Every finished set of clips on this PC, newest first (also from before the last restart)."""
        rows = []
        for directory in self.media_root.iterdir() if self.media_root.is_dir() else ():
            if not re.fullmatch(r'[0-9a-f]{32}', directory.name) or not directory.is_dir():
                continue
            files = sorted(directory.glob('clip*.mp4'), key=lambda path: int(re.sub(r'\D', '', path.stem) or 0))
            if not files:
                continue
            try:
                kept = json.loads((directory / JOB_FILE).read_text(encoding='utf-8'))
            except (OSError, ValueError):
                kept = {}
            clips = kept.get('clips') if isinstance(kept.get('clips'), list) else []
            if not clips:  # Made before the details were kept: the video and its title are.
                for path in files:
                    url, note = f'/outputs/{directory.name}/{path.name}', path.with_name(f'{path.stem}_title.txt')
                    try:
                        title = note.read_text(encoding='utf-8').strip()
                    except OSError:
                        title = ''
                    clips.append({'name': path.name, 'url': url, 'download_url': url + '?download=true', 'title': title or path.stem.replace('clip', 'Clip '),
                                  **({'title_download_url': f'/outputs/{directory.name}/{note.name}?download=true'} if title else {})})
            made = datetime.fromtimestamp(files[0].stat().st_mtime, timezone.utc).isoformat()
            rows.append({'id': directory.name, 'title': kept.get('source_name') or clips[0].get('title') or 'Clips', 'created_at': kept.get('created_at') or made,
                         'clips': clips})
        return sorted(rows, key=lambda row: row['created_at'], reverse=True)

    def _save_clips(self, job_id: str, paths: list[str], metadata: list[dict] | None = None) -> list[dict]:
        directory = self.media_root / job_id
        directory.mkdir()
        clips = []
        for index, value in enumerate(paths, 1):
            source = Path(value).resolve()
            if not source.is_relative_to(self.output_root) or source.suffix.lower() != '.mp4' or not source.is_file():
                raise ValueError('The pipeline returned a missing or invalid output clip.')
            name = f'clip{index}.mp4'
            destination = directory / name
            # Existing render.py publishes via os.replace. A hard link preserves
            # this job's exact video when another job replaces clip1.mp4 later.
            try:
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
            url = f'/outputs/{job_id}/{name}'
            details = metadata[index - 1] if metadata and index <= len(metadata) else {}
            title = details.get('title') or f'Clip {index}'
            title_name = f'clip{index}_title.txt'
            (directory / title_name).write_text(title + '\n', encoding='utf-8')
            clip = {'name': name, 'url': url, 'download_url': url + '?download=true',
                    'review_required': details.get('review_required', False),
                    'script': details.get('script', ''), 'language': details.get('language'),
                    'title': title, 'title_options': details.get('title_options', []),
                    'title_download_url': f'/outputs/{job_id}/{title_name}?download=true'}
            # Upload copy and the editor's assessment, when the AI editor provided them.
            for key in ('description', 'hashtags', 'score', 'reason', 'duration'):
                if details.get(key) not in (None, '', []):
                    clip[key] = details[key]
            clips.append(clip)
        return clips

    def _work(self) -> None:
        while True:
            job_id = self.queue.get()
            try:
                if job_id is None:
                    return
                with self.lock:
                    job = self.jobs[job_id]
                    if self.closing:
                        job.update(status='error', error='The server stopped before this job started.',
                                   message='The server stopped before this job started.', finished_at=timestamp())
                        continue
                    job.update(status='download', message='Starting your video...',
                               started_at=timestamp(), started_clock=time.monotonic())
                    arguments = (self.sources[job_id], job['top'], job['language'])
                musicbank.give_way(self.output_root)
                try:
                    result = self.runner(*arguments, lambda event: self._progress(job_id, event))
                    if result.get('status') != 'completed':
                        raise RuntimeError('The pipeline stopped without completing the job.')
                    if not result.get('clip_paths'):
                        reason = result.get('selection', {}).get('shortfall_reason')
                        raise RuntimeError('No suitable clips were selected. ' + (reason or
                                           'Try an English video with a complete spoken story.'))
                    clips = self._save_clips(job_id, result['clip_paths'], result.get('clips'))
                    if job.get('credit'):
                        # Reusing a Creative Commons video requires credit: put it in every upload description.
                        for clip in clips:
                            clip['description'] = '\n\n'.join(filter(None, [clip.get('description'), job['credit']]))
                    try:  # For the History page after a restart; a job without it still lists its videos.
                        (self.media_root / job_id / JOB_FILE).write_text(json.dumps({'source_name': job.get('source_name'), 'created_at': timestamp(), 'clips': clips},
                                                                                   ensure_ascii=False), encoding='utf-8')
                    except (OSError, TypeError, ValueError):
                        logging.getLogger(__name__).warning('The details of job %s could not be kept', job_id, exc_info=True)
                    message = f'{len(clips)} of {job["top"]} requested clip(s) ready.'
                    if len(clips) < job['top']:
                        message += ' ' + (result.get('selection', {}).get('shortfall_reason') or
                                         'Fewer complete, distinct moments met the quality requirements.')
                    if result.get('warnings'):
                        message += ' ' + ' '.join(result['warnings'])
                    with self.lock:
                        job.update(status='done', clips=clips, completed_stages=4,
                                   message=message, requested_count=job['top'], generated_count=len(clips),
                                   timings=result.get('stages', {}), ai=result.get('ai'))
                except (Exception, KeyboardInterrupt, SystemExit) as exc:
                    if self.public:
                        logging.getLogger(__name__).exception('Video job failed: %s', job_id)
                    with self.lock:
                        if is_bot_check_error(str(exc)):
                            message = BOT_CHECK_MESSAGE
                        else:
                            message = str(exc).split('\nResume:', 1)[0] or 'The pipeline was interrupted. Submit the video again to reuse saved work.'
                        job.update(status='error', error=message, message=message)
                        if isinstance(exc, PipelineError):
                            job['failed_stage'] = exc.stage
                            job['resume_command'] = exc.resume_command
                finally:
                    with self.lock:
                        job['finished_at'] = timestamp()
                        job['elapsed_seconds'] = round(time.monotonic() - job['started_clock'], 1)
            finally:
                self.queue.task_done()


def create_app(*, runner=None, output_root: Path | None = None, queue_limit: int = 10,
               public_origin: str = '', discovery: DiscoveryService | None = None,
               autopilot: AutopilotService | None = None, market: MarketBrain | None = None,
               upload_limit: int | None = None) -> FastAPI:
    output_root = (ROOT / 'outputs' if output_root is None else output_root).resolve()
    public_origin = public_origin.rstrip('/')
    if upload_limit is None and public_origin:
        upload_limit = int(SHARED_UPLOAD_LIMIT_GB * 1024 ** 3)   # A visitor cannot fill the owner's disk.
    public_host = None
    if public_origin:
        parsed = urlsplit(public_origin)
        if (parsed.scheme != 'https' or not parsed.hostname
                or not re.fullmatch(r'[a-z0-9-]+(?:\.[a-z0-9-]+)*\.devtunnels\.ms', parsed.hostname)
                or parsed.netloc != parsed.hostname or parsed.path or parsed.query or parsed.fragment):
            raise ValueError('Public origin must be one exact HTTPS Microsoft Dev Tunnels origin.')
        public_host = parsed.hostname
    # Shared visitors get a separate workspace, never the owner's saved SEO data.
    shared_root = output_root / '.public_share' if public_origin else output_root

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One queue consumer across server processes as well as within a process.
        # The pipeline retains its separate lock against simultaneous CLI runs.
        with ExitStack() as stack:
            try:
                stack.enter_context(pipeline_lock(output_root / '.website.lock'))
            except PipelineBusyError as exc:
                raise RuntimeError('A Local Shorts server is already running. Use one server with --workers 1.') from exc
            app.state.seo = SEOService(output_root, workspace_root=shared_root)
            manager = JobManager(run if runner is None else runner, output_root, queue_limit)
            if public_origin:
                manager.public = True
                manager.media_root = shared_root / '.web_jobs'
                manager.media_root.mkdir(parents=True, exist_ok=True)
            app.state.jobs = manager
            manager.start()
            # Once: an empty channel ledger learns every video made before it existed, so the never-repeat checks
            # (any niche, long or short) know them from the first run. A failure is logged, never fatal.
            backfill = getattr(app.state.autopilot, 'backfill_history', None)
            if backfill is not None:
                await asyncio.to_thread(backfill)
            # The market brain's daily look (free: it decides, and starts a video only when the owner turned
            # automatic making on). Never on a shared link, so a shared server can never spend Claude by itself.
            ticker = None
            if not public_origin:
                ticker = MarketTicker(app.state.market, MARKET_TICK_SECONDS, delay=MARKET_FIRST_TICK)
                ticker.start()
            app.state.market_ticker = ticker
            try:
                yield
            finally:
                if ticker is not None:
                    await asyncio.to_thread(ticker.stop)
                await asyncio.to_thread(app.state.autopilot.close)
                await asyncio.to_thread(manager.close)

    app = FastAPI(title='Local Shorts', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.public_origin = public_origin
    # A search's trending topics also go into the niche's idea list.
    app.state.discovery = discovery if discovery is not None else DiscoveryService(
        output_root, topic_sink=lambda topic, trending: app.state.topics.add(topic, trending, source='discover'))
    # The autopilot's worker starts with its first run, so an idle server never loads the voice model.
    app.state.autopilot = autopilot if autopilot is not None else AutopilotService(output_root)
    # The idea list is the owner's: it lives beside the autopilot runs, never in a shared visitor's workspace.
    # The page and the runs share one list, so two changes at once cannot overwrite each other.
    app.state.topics = (getattr(app.state.autopilot, 'topics', None)
                        or TopicBank(output_root / 'autopilot' / 'topics'))
    # A WIKI_CONTACT that looks like a personal e-mail is never sent to Wikipedia: the shared idea list then asks
    # with the generic User-Agent and slow pacing (the market card shows a banner about it).
    if '@' in wiki_contact():
        app.state.topics.contact = ''
    # The market brain ("Let the app decide") uses the same idea list and autopilot; it never makes a second list.
    service = app.state.autopilot
    app.state.market = market if market is not None else MarketBrain(
        output_root / 'autopilot' / 'market', app.state.topics, service, getattr(service, 'youtube_factory', None),
        engine_factory=getattr(service, 'engine_factory', None))
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=['127.0.0.1', 'localhost', '[::1]'] + ([public_host] if public_host else []))

    def unframed(response):
        # No other site may show a page of this app inside its own: a hidden frame could collect the clicks that start a video.
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Content-Security-Policy'] = "frame-ancestors 'none'"
        return response

    def refused(detail: str, status: int = 403):
        return unframed(JSONResponse({'detail': detail}, status_code=status))

    @app.middleware('http')
    async def local_requests(request: Request, call_next):
        # Same-origin APIs also work when the tunnel rewrites Host to localhost.
        # Never trust an arbitrary forwarded-host header or enable wildcard CORS.
        origin = request.headers.get('origin')
        allowed_origins = {str(request.base_url).rstrip('/')}
        if public_origin:
            allowed_origins.add(public_origin)
        if request.method in ('POST', 'PUT', 'DELETE', 'PATCH') and origin and origin not in allowed_origins:
            return refused('Open this page from the application URL to submit a job.')
        if public_origin and request.method in ('POST', 'PUT', 'DELETE', 'PATCH') and request.headers.get('sec-fetch-site') == 'cross-site':
            return refused('Cross-site requests are not permitted.')
        if request.method == 'POST' and request.url.path == '/api/jobs/upload':
            # Said here, before the file is read: once the form is parsed the whole file is already on the disk.
            problem = upload_problem(request.headers.get('content-length'), upload_limit, shutil.disk_usage(output_root).free,
                                     int(UPLOAD_DISK_RESERVE_GB * 1024 ** 3))
            if problem:
                return refused(*problem)
        if request.url.path.startswith('/api/seo/'):
            if request.headers.get('sec-fetch-site') == 'cross-site':
                return refused('Cross-site SEO requests are not permitted.')
            if request.method in ('POST', 'PUT', 'PATCH'):
                content = bytearray()
                async for chunk in request.stream():
                    content.extend(chunk)
                    if len(content) > 2_000_000:
                        return refused('SEO requests are limited to 2 MB.', 413)
                request._body = bytes(content)
        response = unframed(await call_next(request))
        if public_origin:
            response.headers['Referrer-Policy'] = 'no-referrer'
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        if request.url.path == '/seo' or request.url.path.startswith('/seo-assets/'):
            response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
            response.headers['Referrer-Policy'] = 'no-referrer'
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        messages = []
        for error in exc.errors():
            field = str(error['loc'][-1])
            message = error['msg'].removeprefix('Value error, ')
            messages.append(f'{field}: {message}')
        return JSONResponse({'detail': '; '.join(messages)}, status_code=422)

    @app.get('/')
    async def index():
        return FileResponse(ROOT / 'static' / 'index.html', media_type='text/html', headers={'Cache-Control': 'no-cache'})

    @app.post('/api/jobs', status_code=202)
    async def create_job(body: JobRequest, request: Request):
        return request.app.state.jobs.submit(body)

    @app.post('/api/jobs/upload', status_code=202)
    async def create_uploaded_job(
        request: Request,
        file: UploadFile = File(...),
        language: Literal['en'] = Form('en'),
        top: int = Form(default=5, ge=1, le=8),
    ):
        manager = request.app.state.jobs
        source_name = safe_upload_name(file.filename)
        upload_id = uuid4().hex
        upload_dir = manager.media_root / 'uploads' / upload_id
        upload_dir.mkdir(parents=True)
        source_path = upload_dir / f'input{Path(source_name).suffix.lower()}'
        try:
            def write_upload() -> None:
                with source_path.open('wb') as destination:
                    shutil.copyfileobj(file.file, destination, length=1024 * 1024)

            await asyncio.to_thread(write_upload)
            if source_path.stat().st_size == 0:
                raise HTTPException(422, 'The uploaded video file is empty.')
            return manager.submit_source(source_path, source_name, language, top)
        except BaseException:
            shutil.rmtree(upload_dir, ignore_errors=True)
            raise
        finally:
            await file.close()

    @app.get('/api/jobs/{job_id}')
    async def get_job(job_id: str, request: Request):
        return request.app.state.jobs.snapshot(job_id)

    def owner_only(feature: str = 'Finding videos') -> None:
        # Searches and autopilot runs spend the owner's YouTube quota and Claude credits.
        if public_origin:
            raise HTTPException(403, f"{feature} works only on the owner's computer, not through a shared link.")

    def queue_video(request: Request, video: dict, top: int) -> dict:
        job = request.app.state.jobs.submit(JobRequest(url=video['url'], top=top),
                                            source_name=video.get('title') or video['id'], credit=video.get('credit'))
        request.app.state.discovery.mark_used(video['id'])
        return job

    @app.post('/api/discover')
    async def discover_videos(body: DiscoverRequest, request: Request):
        owner_only()
        try:
            result = await asyncio.to_thread(request.app.state.discovery.discover, body.topic, body.source,
                                             body.channels, refresh=body.refresh)
        except DiscoveryError as exc:
            raise HTTPException(exc.status, str(exc)) from None
        result['job'] = None
        if body.auto:
            if result['picked'] is None:
                raise HTTPException(422, 'No suitable video was found to make shorts from. '
                                         'Try a broader topic or other channels.')
            result['job'] = queue_video(request, result['picked'], body.top)
        return result

    @app.post('/api/discover/use', status_code=202)
    async def use_discovered_video(body: UseVideoRequest, request: Request):
        owner_only()
        video = request.app.state.discovery.known_video(body.video_id)
        if video is None:
            raise HTTPException(404, 'This video is not in recent results. Run "Find best videos" again.')
        return queue_video(request, video, body.top)

    def autopilot_call(function, *args):
        try:
            return function(*args)
        except AutopilotError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @app.get('/api/autopilot')
    async def autopilot_overview(request: Request):
        owner_only('Autopilot')
        service = request.app.state.autopilot
        return {'options': await asyncio.to_thread(service.options), 'runs': service.recent(),
                'retention': await asyncio.to_thread(service.retention_summary)}

    @app.get('/api/history')
    async def history(request: Request):
        """The History page: every autopilot run and every finished set of clips, as light rows, and the clip jobs still at work."""
        owner_only('History')
        jobs = request.app.state.jobs
        return {'runs': await asyncio.to_thread(request.app.state.autopilot.history),
                'clips': await asyncio.to_thread(jobs.saved), 'jobs': jobs.active()}

    @app.post('/api/autopilot', status_code=202)
    async def start_autopilot(body: AutopilotRequest, request: Request):
        owner_only('Autopilot')
        service = request.app.state.autopilot
        chosen = {'topic_id': body.topic_id} if body.topic_id else {}  # Only a run made from the idea list names one.
        if body.genre != 'auto':  # Left out, the service lets the niche decide.
            chosen['genre'] = body.genre
        typed = ' '.join((body.topic or '').split())
        if typed and not body.topic_id:  # The words of the topic decide the style too, when it is left on Auto.
            chosen.update(genre=resolve_genre(body.genre, f'{typed} {body.niche}'), wish=typed)
            if body.kind == 'long':
                if not claude_allowed():
                    raise HTTPException(503, 'Making a video uses Claude, which is off here')
                chosen['topic_id'] = await asyncio.to_thread(autopilot_call, service.typed_idea, body.niche, typed, chosen['genre'])
        return autopilot_call(lambda: service.submit(body.niche, body.count, body.voice, kind=body.kind,
                                                     minutes=body.minutes, subtitles=body.subtitles, look=body.look,
                                                     **chosen))

    @app.get('/api/autopilot/{run_id}')
    async def autopilot_run(run_id: str, request: Request):
        owner_only('Autopilot')
        return autopilot_call(request.app.state.autopilot.snapshot, run_id)

    @app.post('/api/autopilot/{run_id}/posted')
    async def mark_posted(run_id: str, body: PostedRequest, request: Request):
        owner_only('Autopilot')
        return autopilot_call(request.app.state.autopilot.mark_posted, run_id, body.short, body.posted)

    @app.post('/api/autopilot/{run_id}/plan')
    async def answer_plan(run_id: str, body: PlanAnswerRequest, request: Request):
        owner_only('Autopilot')
        return autopilot_call(request.app.state.autopilot.answer_plan, run_id, body.action, body.changes)

    @app.post('/api/autopilot/{run_id}/host', status_code=202)
    async def film_host(run_id: str, request: Request):
        owner_only('Autopilot')
        return autopilot_call(request.app.state.autopilot.film_host, run_id)

    @app.post('/api/autopilot/{run_id}/photos', status_code=202)
    async def photos_again(run_id: str, request: Request):
        owner_only('Autopilot')
        return autopilot_call(request.app.state.autopilot.photos_again, run_id)

    @app.post('/api/autopilot/{run_id}/retention')
    async def save_retention(run_id: str, body: RetentionRequest, request: Request):
        owner_only('Autopilot')
        service = request.app.state.autopilot
        run = autopilot_call(service.set_retention, run_id, body.intro, body.at60, body.at120)
        return {'run': run, 'retention': await asyncio.to_thread(service.retention_summary)}

    async def market_call(function, *args, **options):
        # The brain reads files and may ask Wikipedia or YouTube: always off the event loop. Its errors carry a
        # status and words for the page; a full stock buffer also sends the posting order.
        try:
            return await asyncio.to_thread(function, *args, **options)
        except MarketError as exc:
            if exc.extra:
                return JSONResponse({'detail': str(exc), **exc.extra}, status_code=exc.status)
            raise HTTPException(exc.status, str(exc)) from None

    @app.get('/api/market')
    async def market_overview(request: Request):
        """The "Let the app decide" card: the next video and why (0 YouTube units, 0 Claude). Thin idea lists are
        topped up in the background for free (Wikipedia, one metered search a day; never Claude)."""
        owner_only('The market brain')
        brain = request.app.state.market

        def overview() -> dict:
            return {**brain.status(), 'preview': brain.preview(warm=True)}

        return await market_call(overview)

    @app.post('/api/market/go')
    async def market_go(body: MarketGoRequest, request: Request):
        """One click: the brain chooses niche, genre, format, length and topic, then starts the run."""
        owner_only('The market brain')
        if not claude_allowed():
            raise HTTPException(503, 'Making a video uses Claude, which is off here')
        brain = request.app.state.market

        def go() -> dict:
            brain.wait_warm()   # a free background top-up may be running: the click waits for it, never 'busy'
            return brain.make(body.decision_id, idea_id=body.idea_id)

        return await market_call(go)

    @app.post('/api/market/skip')
    async def market_skip(body: MarketSkipRequest, request: Request):
        owner_only('The market brain')
        return await market_call(request.app.state.market.skip, body.idea_id, body.lane)

    @app.post('/api/market/settings')
    async def market_settings(body: MarketSettingsRequest, request: Request):
        owner_only('The market brain')
        values = body.model_dump(exclude_none=True)
        return await market_call(request.app.state.market.save_settings, values)

    @app.post('/api/market/link')
    async def market_link(body: MarketLinkRequest, request: Request):
        owner_only('The market brain')
        return await market_call(request.app.state.market.link, body.run_id, body.number, body.url)

    @app.post('/api/market/confirm')
    async def market_confirm(body: MarketConfirmRequest, request: Request):
        owner_only('The market brain')
        return await market_call(request.app.state.market.confirm, body.video_id, body.run_id, body.yes)

    @app.post('/api/market/winner')
    async def market_winner(body: MarketWinnerRequest, request: Request):
        owner_only('The market brain')
        return await market_call(request.app.state.market.winner, body.decision_id, body.angle, body.thumb)

    async def topic_call(function, *args, **options):
        # The idea list reads the saved runs from disk, so it works off the event loop.
        try:
            return await asyncio.to_thread(function, *args, **options)
        except TopicError as exc:
            raise HTTPException(exc.status, str(exc)) from None
        except AIError as exc:
            raise HTTPException(502, str(exc)) from None

    @app.get('/api/topics')
    async def topic_ideas(request: Request, niche: str = Query(min_length=2, max_length=80)):
        owner_only('Topic ideas')
        return await topic_call(request.app.state.topics.payload, niche)

    @app.post('/api/topics/refresh')
    async def refresh_topics(body: TopicsRequest, request: Request):
        owner_only('Topic ideas')
        if not claude_allowed():
            raise HTTPException(503, 'Finding ideas uses Claude, which is off here')
        bank, service = request.app.state.topics, request.app.state.autopilot
        genre = resolve_genre(body.genre, body.niche)
        # The idea bank learns genres in its own stage (fear ideas); until then it is asked as before.
        options = {'genre': genre} if 'genre' in inspect.signature(bank.refresh).parameters else {}

        def find() -> dict:
            engine = service.engine_factory()
            if engine is None:
                raise TopicError('Finding ideas uses Claude, which is off here', 503)
            # One Claude request; the bank refuses a second one for the same niche within 10 minutes.
            result = bank.refresh(body.niche, engine, service.youtube_factory(), **options)
            ai = engine.summary() if hasattr(engine, 'summary') else None
            return {'added': result['added'], 'notes': result['notes'], 'ai': ai, 'topics': bank.payload(body.niche),
                    'genre': genre}

        return await topic_call(find)

    @app.post('/api/topics/add')
    async def add_topic(body: TypedTopicRequest, request: Request):
        owner_only('Topic ideas')
        bank = request.app.state.topics
        genre = resolve_genre(body.genre, f'{body.topic} {body.niche}')

        def add() -> dict:
            raw = {'topic': body.topic, 'angle': body.angle, 'wikipedia': body.wikipedia or body.topic,
                   'fit': 8, 'hookability': 8, 'lane': 'core'}
            kept = bank.add(body.niche, [raw], source='plan', genre=genre)
            if not kept:
                raise TopicError('That idea is already in the list, or a video about it was already made.', 409)
            notes = bank.check(body.niche)['notes'] if genre == 'fear' else []
            topics = bank.payload(body.niche)
            idea = next((item for item in topics['ideas'] + topics['reserved'] if item['id'] == kept[0]['id']), None)
            if idea is None:
                notes.append('The idea did not pass the safety check yet (Wikipedia), so it cannot be chosen now.')
            return {'idea': idea, 'notes': notes, 'genre': genre, 'topics': topics}

        return await topic_call(add)

    @app.post('/api/topics/{slug}/{idea_id}')
    async def set_topic_status(slug: str, idea_id: str, body: TopicStatusRequest, request: Request):
        owner_only('Topic ideas')
        if not re.fullmatch(r'[a-z0-9-]{1,80}', slug) or not re.fullmatch(r'[0-9a-f]{12}', idea_id):
            raise HTTPException(404, 'That idea is no longer in the list.')
        bank = request.app.state.topics
        await topic_call(bank.set_status, slug, idea_id, body.status)
        return await topic_call(bank.payload, slug)

    @app.api_route('/autopilot/{run_id}/{filename}', methods=['GET', 'HEAD'])
    async def autopilot_file(run_id: str, filename: str, request: Request, download: bool = False):
        owner_only('Autopilot')
        path = autopilot_call(request.app.state.autopilot.file_path, run_id, filename)
        types = {'.txt': 'text/plain; charset=utf-8', '.srt': 'text/plain; charset=utf-8', '.jpg': 'image/jpeg'}
        return FileResponse(path, media_type=types.get(path.suffix, 'video/mp4'),
                            filename=filename, content_disposition_type='attachment' if download else 'inline')

    @app.get('/api/status')
    async def service_status():
        # Display-safe: the engine and model name only, never credentials.
        ai = await asyncio.to_thread(ai_status)
        return {'ai': {'engine': ai['engine']} if public_origin else ai, 'upload': {'limit_bytes': upload_limit}}

    @app.api_route('/outputs/{job_id}/{filename}', methods=['GET', 'HEAD'])
    async def clip_file(job_id: str, filename: str, download: bool = False):
        if not re.fullmatch(r'[0-9a-f]{32}', job_id) or not re.fullmatch(r'clip[1-9][0-9]*(?:\.mp4|_title\.txt)', filename):
            raise HTTPException(404, 'Clip not found.')
        media_root = shared_root / '.web_jobs'
        path = (media_root / job_id / filename).resolve()
        if not path.is_relative_to(media_root.resolve()) or not path.is_file():
            raise HTTPException(404, 'Clip not found.')
        return FileResponse(path, media_type='text/plain; charset=utf-8' if filename.endswith('.txt') else 'video/mp4', filename=filename,
                            content_disposition_type='attachment' if download else 'inline')

    install_seo(app)
    return app


app = create_app(public_origin=os.environ.get('LOCAL_SHORTS_PUBLIC_ORIGIN', ''))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('main:app', host='127.0.0.1', port=8000, workers=1)
