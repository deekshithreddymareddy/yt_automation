"""Sequential video-to-shorts pipeline, usable from the CLI or as run(...)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable

import config
from claude_ai import engine_for
from download import download_video, identify_input
from highlights import MODEL as OLLAMA_MODEL, find_highlights, clip_text
from local_runtime import ROOT
from render import render_clips
from transcribe import MODELS, check_ollama_idle, transcription_options, transcribe_video, validate_transcript
from title_gen import generate_titles

STAGES = ('download', 'transcribe', 'highlights', 'render')


class PipelineBusyError(RuntimeError):
    """Another invocation holds this project's pipeline lock."""


class PipelineError(RuntimeError):
    def __init__(self, stage: str, message: str, resume_command: str, report_path: Path):
        self.stage = stage
        self.resume_command = resume_command
        self.report_path = report_path
        super().__init__(f'Stage {stage!r} failed: {message}\nResume: {resume_command}\nReport: {report_path}')


class PrerequisiteError(ValueError):
    def __init__(self, message: str, restart_stage: str):
        self.restart_stage = restart_stage
        super().__init__(message)


@contextmanager
def pipeline_lock(path: Path):
    """Non-blocking OS lock: shared by threads/processes, released after a crash.

    The small lock file intentionally stays on disk. Its existence is not the
    lock; ownership is managed by Windows (or flock on other platforms).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise PipelineBusyError('Another pipeline run is active. Wait for it to finish before starting another.') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def atomic_report(path: Path, report: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix='.pipeline-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def require_file(path: Path, name: str, stage: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise PrerequisiteError(f'{name} is missing or empty: {path}. Run the {stage} stage first.', stage)


def require_transcript(path: Path) -> dict:
    require_file(path, 'Transcript', 'transcribe')
    try:
        with path.open(encoding='utf-8-sig') as stream:
            data = json.load(stream)
        validate_transcript(data)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise PrerequisiteError(f'Invalid saved transcript: {path}. Rebuild it using --force. {exc}', 'transcribe') from exc
    return data


def resume_command(url: str, top: int, language: str | None, stage: str, *, force: bool, only: bool) -> str:
    # This is printed for PowerShell, never executed by the pipeline.
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"
    command = f'& {quote(sys.executable)} {quote(Path(__file__).resolve())} {quote(url)} --top {top}'
    if language is not None:
        command += f' --language {quote(language)}'
    command += f' {"--only-stage" if only else "--from-stage"} {stage}'
    if force or stage == 'transcribe':
        command += ' --force'
    return command


def print_summary(report: dict) -> None:
    print('[PIPELINE] Stage timings:', flush=True)
    print(f'  {"Stage":<14} {"Seconds":>10}  Status', flush=True)
    print('  ' + '-' * 40, flush=True)
    for stage, details in report['stages'].items():
        print(f'  {stage:<14} {details["seconds"]:>10.2f}  {details["status"]}', flush=True)
    print(f'[PIPELINE] Total: {report["total_seconds"]:.2f}s', flush=True)
    if report['status'] == 'completed':
        if report['stages']['render']['status'] == 'completed':
            print(f'[PIPELINE] Final clips: {len(report["clip_paths"])}', flush=True)
            for path in report['clip_paths']:
                print(f'  {path}', flush=True)
        else:
            print('[PIPELINE] Selected stage completed; rendering was not requested.', flush=True)


def run(
    url: str,
    top: int = 5,
    language: str | None = None,
    progress_callback: Callable[[dict], None] | None = None,
    *,
    force: bool = False,
    from_stage: str = 'download',
    only_stage: str | None = None,
    model: str = 'large-v3',
    caption_style: str = 'colorful',
    music: str = 'on',
    sfx: str = 'on',
    sfx_level: str = 'low',
    fast: bool = False,
    effects: str = 'on',
    debug_captions: bool = False,
    title_overlay: bool = False,
    ai: str = 'auto',
) -> dict:
    """Run synchronously and return a JSON-serializable result/status report.

    ai selects the editor model: 'claude' (Claude API; parallel requests),
    'ollama' (local model), or 'auto' (Claude when ANTHROPIC_API_KEY is set).

    callback(event) receives stage/status/message, video_id, elapsed_seconds,
    stage_seconds, completed_stages, and total_stages at stage boundaries.
    Exceptions from the progress callback warn once and disable the callback;
    they do not corrupt or abort media processing. No GPU stage runs in a
    background thread. A later UI should invoke this blocking function in its
    job worker, not in an HTTP request/event-loop thread.

    --force affects transcription only. Download caching is always retained;
    highlight selection and rendering always rerun when selected. from_stage
    runs a suffix of the stages; only_stage runs just that stage.
    """
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError('top must be a positive integer.')
    if language is not None and (not isinstance(language, str) or not language.strip()):
        raise ValueError('language must be a non-empty language code or None.')
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError('progress_callback must be callable or None.')
    if from_stage not in STAGES or (only_stage is not None and only_stage not in STAGES):
        raise ValueError(f'Stage must be one of: {", ".join(STAGES)}.')
    if only_stage is not None and from_stage != 'download':
        raise ValueError('Use either from_stage or only_stage, not both.')
    model, _ = transcription_options(model, language, fast)
    if effects not in ('on', 'off'):
        raise ValueError('effects must be on or off.')
    if caption_style not in ('classic', 'colorful', 'karaoke') or music not in ('on', 'off') or sfx not in ('on', 'off') or sfx_level not in ('low', 'medium', 'high'):
        raise ValueError('Invalid caption or audio option.')
    if ai not in ('auto', 'claude', 'ollama'):
        raise ValueError("ai must be 'auto', 'claude' or 'ollama'.")
    # One engine per job: it records this job's Claude calls, tokens and cost.
    engine = engine_for(ai)
    ai_client = {'client': engine} if engine is not None else {}
    video_id, canonical_url, local_source = identify_input(url)
    selected = (only_stage,) if only_stage else STAGES[STAGES.index(from_stage):]
    output_dir = ROOT / 'outputs' / video_id
    video = local_source if local_source is not None else ROOT / 'downloads' / f'{video_id}.mp4'
    transcript = output_dir / 'transcript.json'
    clips = output_dir / 'clips.json'
    report_path = output_dir / 'pipeline_report.json'
    with pipeline_lock(ROOT / 'outputs' / '.pipeline.lock'):
        output_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        report = {
            'schema_version': 1, 'video_id': video_id, 'url': canonical_url,
            'top': top, 'language': language, 'force': force,
            'options': {'model': model, 'caption_style': caption_style, 'music': music,
                        'sfx': sfx, 'sfx_level': sfx_level, 'fast': fast, 'effects': effects,
                        'debug_captions': debug_captions, 'title_overlay': title_overlay, 'ai': ai},
            'ai': ({'engine': 'claude', 'model': engine.model} if engine is not None
                   else {'engine': 'ollama', 'model': OLLAMA_MODEL}),
            'selected_stages': list(selected), 'status': 'running', 'current_stage': None,
            'started_at': datetime.now(timezone.utc).isoformat(),
            'stages': {name: {'status': 'pending' if name in selected else 'not_run',
                              'seconds': 0.0, 'output': None} for name in STAGES},
            'clip_paths': [], 'total_seconds': 0.0, 'report_path': str(report_path),
        }
        callback = progress_callback

        def notify(stage: str, status: str, message: str) -> None:
            nonlocal callback
            report['total_seconds'] = round(time.perf_counter() - started, 3)
            atomic_report(report_path, report)
            print(f'[PIPELINE] {message}', flush=True)
            if callback is not None:
                event = {
                    'video_id': video_id, 'stage': stage, 'status': status, 'message': message,
                    'elapsed_seconds': report['total_seconds'],
                    'stage_seconds': report['stages'].get(stage, {}).get('seconds', 0.0),
                    'completed_stages': sum(report['stages'][s]['status'] in ('completed', 'cached') for s in selected),
                    'total_stages': len(selected),
                }
                try:
                    callback(event)
                except Exception as exc:
                    report['callback_warning'] = str(exc)
                    callback = None
                    print(f'[WARNING] Progress callback disabled after error: {exc}', file=sys.stderr, flush=True)
                    atomic_report(report_path, report)

        def record_ai_usage() -> None:
            if engine is not None:
                report['ai'] = engine.summary()

        for stage in selected:
            stage_started = time.perf_counter()
            details = report['stages'][stage]
            details['status'] = 'running'
            report['current_stage'] = stage
            try:
                start_message = 'Preparing local video...' if stage == 'download' and local_source is not None else f'Starting {stage}...'
                notify(stage, 'running', start_message)
                status = 'completed'
                if stage == 'download':
                    cached = video.is_file() and video.stat().st_size > 0
                    if local_source is None:
                        video = download_video(canonical_url)
                    require_file(video, 'Downloaded video', 'download')
                    details['output'] = str(video)
                    status = 'cached' if cached else 'completed'
                elif stage == 'transcribe':
                    rebuild = force
                    if transcript.exists() and not force:
                        data = require_transcript(transcript)
                        options = data.get('options', {})
                        cached_fast = data.get('mode') == 'fast' or options.get('batched', False) or options.get('beam_size', 5) < 5
                        rebuild = (cached_fast != fast or data.get('model', model) != model
                                   or (language is not None and data.get('language') not in (None, language)))
                        if rebuild:
                            print('[PIPELINE] Cached transcription settings differ; rebuilding for requested accuracy/model/language.', flush=True)
                    if transcript.exists() and not rebuild:
                        data = require_transcript(transcript)
                        status = 'cached'
                        print(f'[TRANSCRIBE] Cached mode={"fast" if fast else "accurate"}; model={data.get("model", model)}; '
                              f'beam={data.get("options", {}).get("beam_size", 5)}.', flush=True)
                        if data.get('model', model) != model:
                            print(f'[PIPELINE] Reusing cached model {data.get("model")}; use --force for {model}.', flush=True)
                        if language is not None and data.get('language') not in (None, language):
                            print(f'[PIPELINE] Reusing cached language {data.get("language")!r}; '
                                  'use --force to transcribe with the requested language.', flush=True)
                    else:
                        require_file(video, 'Downloaded video', 'download')
                        check_ollama_idle()
                        transcribe_video(video, transcript, language=language, force=rebuild, model=model, fast=fast)
                        require_transcript(transcript)
                    details['output'] = str(transcript)
                elif stage == 'highlights':
                    require_transcript(transcript)
                    if engine is None:
                        check_ollama_idle()  # Only the local model needs the GPU here.
                    try:
                        find_highlights(transcript, top=top, allow_drafts=config.ALLOW_DRAFT_CLIPS,
                                        repair_boundaries=True, **ai_client,
                                        progress=lambda message: notify('highlights', 'running', message))
                    finally:
                        record_ai_usage()
                    require_file(clips, 'Highlight JSON', 'highlights')
                    audit_path = output_dir / 'candidates.json'
                    if audit_path.is_file():
                        audit = json.loads(audit_path.read_text(encoding='utf-8-sig'))
                        report['selection'] = {key: audit.get(key) for key in
                                               ('requested_count', 'selected_count', 'shortfall_reason', 'recovery_windows',
                                                'review_required', 'warning')}
                        if audit.get('warning'):
                            report.setdefault('warnings', []).append(audit['warning'])
                    if not json.loads(clips.read_text(encoding='utf-8-sig')):
                        raise PrerequisiteError(
                            'No suitable clips were selected. ' +
                            (report.get('selection', {}).get('shortfall_reason') or
                             'No complete spoken moments passed review.') +
                            ' Check the spoken language or try a video with a complete spoken story. '
                            'Selection details are in candidates.json beside the transcript.', 'highlights')
                    if 'render' not in selected:
                        report['titles'] = generate_titles(transcript, clips, **ai_client)
                        record_ai_usage()
                    details['output'] = str(clips)
                elif stage == 'render':
                    require_file(video, 'Downloaded video', 'download')
                    require_transcript(transcript)
                    require_file(clips, 'Highlight JSON', 'highlights')
                    if not json.loads(clips.read_text(encoding='utf-8-sig')):
                        raise PrerequisiteError('Saved highlight selection is empty. Run highlight selection again '
                                                'or try a different source video.', 'highlights')
                    if engine is None:
                        check_ollama_idle()  # The local model must not hold the GPU while encoding.
                    if title_overlay:
                        report['titles'] = generate_titles(transcript, clips, **ai_client)
                    try:
                        paths = render_clips(video, clips_path=clips, transcript_path=transcript,
                                             caption_style=caption_style, music=music, sfx=sfx, sfx_level=sfx_level,
                                             fast=fast, effects=effects, debug_captions=debug_captions,
                                             title_overlay=title_overlay, **({'ai': engine} if engine else {}))
                    finally:
                        record_ai_usage()
                    if not paths:
                        raise RuntimeError('Rendering produced no video files. Check clips.json and the render log.')
                    # Use this invocation's outputs, never glob potentially stale clip*.mp4 files.
                    report['clip_paths'] = [str(path) for path in paths]
                    details['output'] = list(report['clip_paths'])
                    if paths and not title_overlay:
                        notify('render', 'running', 'Videos rendered. Generating titles and emoji options...')
                        try:
                            report['titles'] = generate_titles(transcript, clips, **ai_client)
                        except (RuntimeError, ValueError) as exc:
                            # A title failure must not hide successfully rendered videos.
                            report['titles'] = {'status': 'failed', 'error': str(exc)}
                            report.setdefault('warnings', []).append('Automatic title generation failed; showing the selection titles. ' + str(exc))
                        finally:
                            record_ai_usage()
                    metadata = json.loads(clips.read_text(encoding='utf-8-sig'))
                    transcript_data = require_transcript(transcript)
                    report['clips'] = [
                        {'file': str(path), 'title': metadata[i].get('title', f'Clip {i + 1}'),
                         'script': clip_text(metadata[i], transcript_data['segments'], transcript_data.get('words', [])),
                         'language': transcript_data.get('language'),
                         'review_required': metadata[i].get('review_required', False),
                         'title_options': metadata[i].get('title_options', []),
                         # Upload copy and the editor's assessment (Claude selections).
                         **{key: metadata[i][key] for key in
                            ('description', 'hashtags', 'score', 'scores', 'reason', 'start', 'end')
                            if key in metadata[i]}}
                        if i < len(metadata) else {'file': str(path), 'title': f'Clip {i + 1}', 'title_options': []}
                        for i, path in enumerate(paths)]
                    try:
                        # Rendered length (pauses may be trimmed), from this run's render report.
                        rendered = json.loads((output_dir / 'render_report.json').read_text(encoding='utf-8'))
                        durations = {str(Path(c['file'])): c['duration'] for c in rendered.get('clips', [])}
                        for clip in report['clips']:
                            if clip['file'] in durations:
                                clip['duration'] = round(float(durations[clip['file']]), 1)
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                details['status'] = status
                details['seconds'] = round(time.perf_counter() - stage_started, 3)
                notify(stage, status, f'{stage}: {status} ({details["seconds"]:.2f}s)')
            except (Exception, KeyboardInterrupt) as exc:
                cancelled = isinstance(exc, KeyboardInterrupt)
                details['status'] = 'cancelled' if cancelled else 'failed'
                details['seconds'] = round(time.perf_counter() - stage_started, 3)
                details['error'] = 'Cancelled by user.' if cancelled else str(exc)
                report['status'] = details['status']
                restart = exc.restart_stage if isinstance(exc, PrerequisiteError) else stage
                # Missing upstream artifacts need the upstream stage plus its suffix,
                # even if the caller originally requested a single downstream stage.
                command = resume_command(canonical_url, top, language, restart, force=force,
                                         only=only_stage is not None and restart == stage)
                command += (f' --model {model} --caption-style {caption_style} --music {music}'
                            f' --sfx {sfx} --sfx-level {sfx_level} --effects {effects}')
                if fast:
                    command += ' --fast'
                if debug_captions:
                    command += ' --debug-captions'
                if title_overlay:
                    command += ' --title-overlay'
                if ai != 'auto':
                    command += f' --ai {ai}'
                report['resume_command'] = command
                report['error'] = details['error']
                notify(stage, details['status'], f'{stage} {details["status"]}: {details["error"]}')
                print_summary(report)
                if cancelled:
                    print(f'[PIPELINE] Resume: {command}', flush=True)
                    raise
                raise PipelineError(stage, str(exc), command, report_path) from exc
        report['status'] = 'completed'
        report['current_stage'] = None
        notify('pipeline', 'completed', 'Completed.')
        print_summary(report)
        print(f'[PIPELINE] Report: {report_path}', flush=True)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', help='YouTube video URL or local video file path you own or have permission to process.')
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--language', default='en', help='Spoken language code. Default: en (English).')
    parser.add_argument('--model', choices=MODELS, default='large-v3')
    parser.add_argument('--caption-style', choices=('classic', 'colorful', 'karaoke'), default='colorful')
    parser.add_argument('--music', choices=('on', 'off'), default='on')
    parser.add_argument('--sfx', choices=('on', 'off'), default='on')
    parser.add_argument('--sfx-level', choices=('low', 'medium', 'high'), default='low')
    parser.add_argument('--fast', action='store_true', help='Opt into batched inference and faster rendering.')
    parser.add_argument('--effects', choices=('on', 'off'), default='on')
    parser.add_argument('--debug-captions', action='store_true')
    parser.add_argument('--title-overlay', action='store_true')
    parser.add_argument('--ai', choices=('auto', 'claude', 'ollama'), default='auto',
                        help='Editor model: Claude API (needs ANTHROPIC_API_KEY in .env), local Ollama, or auto.')
    parser.add_argument('--force', action='store_true', help='Rebuild an existing transcript; keep the video cache.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--from-stage', choices=STAGES, default='download', help='Run this stage and all later stages.')
    selection.add_argument('--only-stage', choices=STAGES, help='Run exactly one stage using saved prerequisites.')
    args = parser.parse_args()
    try:
        run(args.url, args.top, args.language, force=args.force,
            from_stage=args.from_stage, only_stage=args.only_stage, model=args.model,
            caption_style=args.caption_style, music=args.music, sfx=args.sfx, sfx_level=args.sfx_level,
            fast=args.fast, effects=args.effects, debug_captions=args.debug_captions, title_overlay=args.title_overlay,
            ai=args.ai)
    except KeyboardInterrupt:
        print('[PIPELINE] Cancelled.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'[PIPELINE] ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
