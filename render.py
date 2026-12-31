"""Render saved highlight ranges as stable vertical, captioned H.264 clips."""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import config
from encoding import encode_video, gpu_decode_options
from caption_rules import important_word
from audio_mix import audio_mix
from sfx_plan import atomic_json, build_plan
from local_runtime import ROOT, executable
from edit_timeline import make_timeline, retime_words, retime_sfx, zoom_plan, media_graph, zoom_filter

WIDTH, HEIGHT = 1080, 1920
CAPTION_FONT = 'Nirmala UI'  # Windows font: Telugu, Devanagari (Hindi), Latin.
CAPTION_STYLES = ('classic', 'colorful', 'karaoke')
# ASS uses BGR, not RGB: yellow, green, cyan, orange, pink.
PALETTE = ('00FFFF', '50FF70', 'FFFF00', '0099FF', 'D080FF')
EMPHASIS_COLOR = '7070FF'
# Both sampling and encoding use FFmpeg's autorotation and the same SAR
# normalization. Detection coordinates therefore match the rendered image.
NORMALIZE = 'scale=w=trunc(iw*sar/2)*2:h=ih,setsar=1'
LOUDNORM = 'loudnorm=I=-16:TP=-1.5:LRA=11'
# Keyframe-only face sampling needs this many frames; otherwise frames are decoded.
MIN_KEYFRAME_SAMPLES = 5
# Faces are detected on plain arrays, which OpenCV never runs through OpenCL.
# Its automatic OpenCL setup still loads every GPU vendor's OpenCL driver into
# this process (over 150 MB with AMD and NVIDIA) and starts their threads;
# render processes with those drivers loaded sometimes hung at exit.
os.environ.setdefault('OPENCV_OPENCL_RUNTIME', 'disabled')


def run(command: list[str], *, cwd: Path | None = None, timeout: int = 180) -> str:
    result = subprocess.run(command, cwd=cwd, timeout=timeout, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError(f'{Path(command[0]).name} failed: {result.stderr[-4000:]}')
    return result.stdout


def probe(path: Path) -> dict:
    return json.loads(run([executable('ffprobe'), '-v', 'error', '-show_streams',
                           '-show_format', '-of', 'json', str(path)]))


def finite(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a number.')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f'{label} is too large.') from exc
    if not math.isfinite(result):
        raise ValueError(f'{label} must be finite.')
    return result


def read_json(path: Path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def resolve_inputs(video: str | Path, clips_path: str | Path | None,
                   transcript_path: str | Path | None) -> tuple[Path, Path, dict, list]:
    supplied = Path(video).expanduser()
    if supplied.is_file():
        source = supplied.resolve()
        default_dir = ROOT / 'outputs' / source.stem
    else:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', str(video)):
            raise FileNotFoundError(f'Video file not found: {video}')
        source = None
        default_dir = ROOT / 'outputs' / str(video)
    clips_file = Path(clips_path).expanduser().resolve() if clips_path else default_dir / 'clips.json'
    transcript_file = (Path(transcript_path).expanduser().resolve() if transcript_path
                       else clips_file.parent / 'transcript.json')
    transcript = read_json(transcript_file)
    clips = read_json(clips_file)
    if not isinstance(transcript, dict) or not isinstance(clips, list):
        raise ValueError('Expected a transcript object and a clips.json array.')
    if source is None:
        recorded = transcript.get('source')
        if isinstance(recorded, str) and recorded:
            recorded_path = Path(recorded).expanduser()
            if not recorded_path.is_absolute():
                recorded_path = ROOT / recorded_path
            if recorded_path.is_file():
                source = recorded_path.resolve()
        if source is None:
            source = ROOT / 'downloads' / f'{video}.mp4'
    if not source.is_file():
        raise FileNotFoundError(f'Video not found: {source}. Pass the local video path with --clips and --transcript.')
    return source.resolve(), clips_file.parent.resolve(), transcript, clips


def transcript_words(transcript: dict) -> list[dict]:
    words = transcript.get('words')
    if words is None:
        words = [w for s in transcript.get('segments', []) for w in s.get('words', [])]
    if not isinstance(words, list):
        raise ValueError('Transcript words must be an array.')
    cleaned = []
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get('word'), str):
            raise ValueError('Each transcript word needs word, start, and end.')
        start, end = finite(word.get('start'), 'word start'), finite(word.get('end'), 'word end')
        if not 0 <= start <= end:
            raise ValueError('Invalid transcript word interval.')
        text = ' '.join(word['word'].split())
        if text and end > start:
            cleaned.append({'word': text, 'start': start, 'end': end})
    return sorted(cleaned, key=lambda w: (w['start'], w['end']))


def caption_groups(words: list[dict], start: float, end: float) -> list[dict]:
    selected = [{**w, 'word': w['word'], 'start': max(start, w['start']) - start,
                 'end': min(end, w['end']) - start}
                for w in words if w['end'] > start and w['start'] < end]
    groups, current = [], []
    for word in selected:
        if current and (len(current) == 3 or word['start'] - current[-1]['end'] > 0.6
                        or word.get('section') != current[-1].get('section')):
            groups.append(current)
            current = []
        current.append(word)
    if current:
        groups.append(current)
    cues = [{'start': group[0]['start'], 'end': group[-1]['end'],
             'text': ' '.join(w['word'] for w in group), 'word_count': len(group),
             'words': group} for group in groups]
    return [c for c in cues if round(c['end'] * 100) > round(c['start'] * 100)]


def ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, rest = divmod(centiseconds, 360000)
    minutes, rest = divmod(rest, 6000)
    seconds, hundredths = divmod(rest, 100)
    return f'{hours}:{minutes:02d}:{seconds:02d}.{hundredths:02d}'


def ass_text(text: str) -> str:
    # ASS interprets braces and backslashes as styling/control syntax. Fullwidth
    # punctuation preserves their visible meaning without allowing override tags.
    return ' '.join(text.split()).replace('\\', '＼').replace('{', '｛').replace('}', '｝')


def caption_events(cue: dict, style: str, offset: int = 0):
    """Separate events at word boundaries, so silence never highlights a word."""
    words = cue.get('words', [])
    if style == 'classic' or not words:
        yield cue['start'], cue['end'], ass_text(cue['text'])
        return
    boundaries = sorted({cue['start'], cue['end'], *(
        max(cue['start'], min(cue['end'], w[key])) for w in words for key in ('start', 'end'))})
    for start, end in zip(boundaries, boundaries[1:]):
        if round(end * 100) <= round(start * 100):
            continue
        active = next((i for i, w in enumerate(words) if w['start'] <= start < w['end']), None)
        parts = []
        for i, word in enumerate(words):
            spoken = i == active
            emphasized = important_word(word['word'])
            color = EMPHASIS_COLOR if emphasized else PALETTE[(offset + i) % len(PALETTE)]
            if not spoken and not (style == 'karaoke' and word['end'] <= start):
                color = 'FFFFFF'
            size = 90 if emphasized else 80
            tags = f'\\c&H{color}&\\fs{size}'
            if style == 'karaoke' and spoken:
                tags += f'\\2c&HFFFFFF&\\kf{max(1, round((end - start) * 100))}'
            parts.append('{' + tags + '}' + ass_text(word['word']))
        yield start, end, ' '.join(parts)


def write_captions(path: Path, cues: list[dict], style: str = 'colorful') -> None:
    if style not in CAPTION_STYLES:
        raise ValueError(f'Unknown caption style: {style}')
    header = f'''[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{CAPTION_FONT},80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,430,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    events, offset = [], 0
    for index, cue in enumerate(cues):
        for start, end, text in caption_events(cue, style, offset):
            events.append(f'Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,g{index},0,0,0,,{text}')
        offset += cue.get('word_count', 0)
    path.write_text(header + '\n'.join(events) + '\n', encoding='utf-8')


def crop_box(width: int, height: int, centers: list[tuple[float, float]]) -> dict:
    # Exact 9:16, with even dimensions/offsets for YUV420. Choose the largest
    # fitting rectangle, then clamp its center to the visible source area.
    unit = int(min(width / 9, height / 16) // 2) * 2
    if unit < 2:
        raise ValueError('Source dimensions are too small for a 9:16 crop.')
    crop_w, crop_h = 9 * unit, 16 * unit
    cx = statistics.median(p[0] for p in centers) if centers else 0.5
    cy = statistics.median(p[1] for p in centers) if centers else 0.5
    x = int(max(0, min(width - crop_w, cx * width - crop_w / 2)) // 2) * 2
    y = int(max(0, min(height - crop_h, cy * height - crop_h / 2)) // 2) * 2
    return {'x': x, 'y': y, 'width': crop_w, 'height': crop_h,
            'source_width': width, 'source_height': height,
            'method': 'median_face' if centers else 'center', 'face_samples': len(centers)}


def detect_crop(source: Path, start: float, duration: float, work: Path, fast=False,
                decode: list[str] | tuple = ()) -> dict:
    """Median face position over frames spread evenly across the clip.

    ``decode`` holds FFmpeg's GPU decoding options (see gpu_decode_options). With
    them the GPU decodes the range and the same evenly spaced frames as a full CPU
    decode are sampled, several times faster. Without them only keyframes are
    decoded, unless the clip has too few keyframes.
    """
    import cv2

    detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'))
    if detector.empty():
        raise RuntimeError('OpenCV bundled face detector could not be loaded. Rerun setup.ps1.')
    # FFmpeg extracts native-size frames (including AV1 sources); OpenCV only
    # detects faces, avoiding Windows AV1 decoder gaps.
    samples = 12 if fast else 24
    interval = max(0.25, duration / samples)
    frames = work / 'frames'
    frames.mkdir()

    def clear():
        for leftover in frames.glob('*.png'):
            leftover.unlink()

    def evenly_spaced(options):
        run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *options,
             '-ss', str(start), '-i', str(source), '-t', str(duration), '-map', '0:v:0',
             '-vf', f'fps=1/{interval}:start_time=0,{NORMALIZE}', '-frames:v', str(samples),
             str(frames / 'frame%03d.png')], timeout=300)

    method = None
    if decode:
        try:
            evenly_spaced(list(decode))
            method = 'decoded_gpu'
        except Exception as exc:  # noqa: BLE001 - CPU sampling below is always available
            print(f'[FACES] GPU frame sampling failed, using the CPU: {str(exc)[-300:]}', flush=True)
            clear()
    if method is None:
        # CPU fast path: the demuxer passes only keyframes to the decoder, so no
        # other frame is decoded (decoder-level skip_frame is ignored by libdav1d).
        # select thins dense keyframes to an even spread across the whole clip.
        run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
             '-discard', 'nokey', '-ss', str(start), '-t', str(duration), '-i', str(source), '-map', '0:v:0',
             '-vf', f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval:.3f})',{NORMALIZE}",
             '-fps_mode', 'vfr', '-frames:v', str(samples), str(frames / 'key%03d.png')], timeout=300)
        method = 'keyframes'
        if len(list(frames.glob('key*.png'))) < MIN_KEYFRAME_SAMPLES:
            # Long keyframe intervals: decode the range and take evenly spaced frames.
            clear()
            evenly_spaced([])
            method = 'decoded'
    centers, dimensions, sampled = [], None, 0
    for filename in sorted(frames.glob('*.png')):
        frame = cv2.imread(str(filename))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        if dimensions is None:
            dimensions = (width, height)
        elif dimensions != (width, height):
            raise ValueError('Video dimensions change within a clip; use a constant-resolution source.')
        sampled += 1
        scale = min(1.0, 960 / max(width, height))
        small = cv2.resize(frame, (round(width * scale), round(height * scale)))
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        if len(faces):
            x, y, w, h = max(faces, key=lambda face: int(face[2]) * int(face[3]))
            centers.append(((float(x) + w / 2) / small.shape[1],
                            (float(y) + h / 2) / small.shape[0]))
    if dimensions is None:
        raise RuntimeError('No video frames could be decoded in this clip.')
    return {**crop_box(*dimensions, centers), 'sampled_frames': sampled, 'sampling': method}


def loudness_filter(source: Path, start: float, duration: float) -> tuple[str, dict]:
    """Measure the exact range, then use loudnorm's measured second pass."""
    result = subprocess.run(
        [executable('ffmpeg'), '-hide_banner', '-nostdin', '-ss', str(start),
         '-i', str(source), '-t', str(duration), '-map', '0:a:0', '-vn',
         '-af', f'atrim=duration={duration},asetpts=PTS-STARTPTS,{LOUDNORM}:print_format=json', '-f', 'null', '-'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300,
    )
    if result.returncode:
        raise RuntimeError(f'Audio loudness measurement failed: {result.stderr[-2000:]}')
    blocks = re.findall(r'\{[^{}]*\}', result.stderr)
    if not blocks:
        raise RuntimeError('FFmpeg did not return loudness measurements.')
    measured = json.loads(blocks[-1])
    parameters = {'measured_I': 'input_i', 'measured_TP': 'input_tp',
                  'measured_LRA': 'input_lra', 'measured_thresh': 'input_thresh', 'offset': 'target_offset'}
    values = {option: float(measured[key]) for option, key in parameters.items()}
    if not all(math.isfinite(value) for value in values.values()):
        # Silence has -inf integrated loudness. Never send inf to measured_I;
        # the normal filter preserves silence without synthesizing audio.
        return LOUDNORM, {'mode': 'silent_or_unmeasurable', 'measurements': measured}
    extra = ':'.join(f'{key}={value}' for key, value in values.items())
    return f'{LOUDNORM}:{extra}:linear=true', {'mode': 'measured_two_pass', 'measurements': measured}


def check_render(path: Path, duration: float) -> dict:
    metadata = probe(path)
    video = next((s for s in metadata['streams'] if s.get('codec_type') == 'video'), None)
    audio = next((s for s in metadata['streams'] if s.get('codec_type') == 'audio'), None)
    if not video or (video.get('width'), video.get('height'), video.get('codec_name')) != (WIDTH, HEIGHT, 'h264'):
        raise RuntimeError('Rendered video is not 1080x1920 H.264.')
    if not audio or audio.get('codec_name') != 'aac':
        raise RuntimeError('Rendered video has no AAC audio.')
    actual = float(metadata['format']['duration'])
    if abs(actual - duration) > 0.15:
        raise RuntimeError(f'Unexpected rendered duration: {actual}s, wanted {duration}s.')
    # Decode the entire short output, checking for corrupt frames/audio packets.
    run([executable('ffmpeg'), '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'], timeout=300)
    return {'duration': actual, 'width': WIDTH, 'height': HEIGHT, 'video_codec': 'h264', 'audio_codec': 'aac'}


def render_clips(video: str | Path, *, clips_path=None, transcript_path=None,
                 caption_style: str = 'colorful', music: str = 'on', sfx: str = 'on',
                 sfx_level: str = 'low', assets_dir: Path | None = None, fast=False,
                 effects='on', debug_captions=False, title_overlay=False, ai=None,
                 workers: int | None = None) -> list[Path]:
    """Render every clip. ai is an optional Claude engine for sound-effect planning;
    when given, planning runs while clips are being analysed instead of before them."""
    if caption_style not in CAPTION_STYLES or music not in ('on', 'off') or sfx not in ('on', 'off') or sfx_level not in ('low', 'medium', 'high'):
        raise ValueError('Invalid caption or audio option.')
    if effects not in ('on', 'off'):
        raise ValueError('effects must be on or off.')
    if effects == 'off':
        music = sfx = 'off'
    source, output_dir, transcript, clips = resolve_inputs(video, clips_path, transcript_path)
    if not clips:
        atomic_json(output_dir / 'sfx_plan.json', {'schema_version': 1, 'clips': [], 'music': music, 'sfx': sfx})
        atomic_json(output_dir / 'render_report.json', {'source': str(source), 'clips': [], 'seconds': 0.0, 'workers': 2})
        print('[RENDER] No clips selected; rendered 0 videos.', flush=True)
        return []
    words = transcript_words(transcript)
    metadata = probe(source)
    if not any(s.get('codec_type') == 'audio' for s in metadata.get('streams', [])):
        raise ValueError('Source video has no audio stream to normalize.')
    source_duration = float(metadata['format']['duration'])
    ranges = []
    for index, clip in enumerate(clips, 1):
        if not isinstance(clip, dict):
            raise ValueError(f'Clip {index} must be an object.')
        start, end = finite(clip.get('start'), 'clip start'), finite(clip.get('end'), 'clip end')
        if not 0 <= start < end <= source_duration + 0.1:
            raise ValueError(f'Clip {index} is outside the source video: {start}-{end}.')
        ranges.append((start, min(end, source_duration)))
    print(f'[RENDER] {len(clips)} clip(s) from {source.name}.', flush=True)
    render_started = time.perf_counter()
    video_stream = next((s for s in metadata.get('streams', []) if s.get('codec_type') == 'video'), {})
    decode = gpu_decode_options(source, video_stream.get('codec_name'))
    timelines = [make_timeline(words, a, b, effects == 'on') for a, b in ranges]
    plan_path = output_dir / 'sfx_plan.json'

    def make_plan():
        plan = build_plan(words, ranges, assets_dir or ROOT / 'assets', music=music, sfx=sfx,
                          sfx_level=sfx_level, client=ai)
        plan['clips'] = [retime_sfx(p, t, words) for p, t in zip(plan['clips'], timelines)]
        atomic_json(plan_path, plan)
        for warning in plan['warnings']:
            print(f'[AUDIO] {warning}', flush=True)
        return plan

    planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='audio-plan')
    from claude_ai import is_claude
    if is_claude(ai):
        # A remote planner (Claude) runs during face detection and loudness analysis.
        plan_future = planner.submit(make_plan)
    else:
        # A local LLM shares the GPU: finish it (and unload it) before any encode.
        plan_future = Future()
        plan_future.set_result(make_plan())

    def render_one(item):
        index, (start, end) = item
        clip_started = time.perf_counter()
        timings = {}
        timeline = timelines[index - 1]
        duration = timeline['duration']
        destination = output_dir / f'clip{index}.mp4'
        if destination == source:
            raise ValueError('Rendered output must not overwrite the source video.')
        print(f'[RENDER] Clip {index}/{len(clips)}: {start:.2f}-{end:.2f}s; finding face...', flush=True)
        with tempfile.TemporaryDirectory(prefix=f'.render-clip{index}-', dir=output_dir) as temp:
            work = Path(temp)
            crop = detect_crop(source, start, end - start, work, fast, decode)
            timings['face_detection'] = round(time.perf_counter() - clip_started, 3)
            phase = time.perf_counter()
            edited_words = retime_words(words, timeline)
            cues = caption_groups(edited_words, 0, duration)
            if debug_captions:
                for group, cue in enumerate(cues, 1):
                    print(f'[CAPTIONS] clip{index} group{group} {cue["start"]:.3f}-{cue["end"]:.3f}s: {cue["text"]}', flush=True)
            write_captions(work / 'captions.ass', cues, caption_style)
            timings['captions'] = round(time.perf_counter() - phase, 3)
            phase = time.perf_counter()
            audio_filter, loudness = loudness_filter(source, start, end - start)
            timings['loudness'] = round(time.perf_counter() - phase, 3)
            print(f'[RENDER] {crop["method"]} crop; faces in {crop["face_samples"]}/{crop["sampled_frames"]} '
                  f'frames; {len(cues)} caption groups. Encoding...', flush=True)
            if not cues:
                print(f'[WARNING] Clip {index} has no overlapping word timestamps; no captions will appear.', flush=True)
            filters = (f'{NORMALIZE},crop={crop["width"]}:{crop["height"]}:{crop["x"]}:{crop["y"]},'
                       'scale=1080:1920:flags=lanczos,setsar=1')
            graph = media_graph(timeline, filters)
            zooms = zoom_plan(edited_words, duration) if effects == 'on' else []
            graph.append(f'[edited_video]{zoom_filter(zooms)},ass=captions.ass[captioned]')
            phase = time.perf_counter()
            audio_plan = plan_future.result()['clips'][index - 1]
            timings['plan_wait'] = round(time.perf_counter() - phase, 3)
            extra_inputs, audio_options = audio_mix(audio_plan, duration, audio_filter, sfx_level,
                                                    source_label='[edited_audio]')
            graph.append(audio_options[1])
            video_label = '[captioned]'
            if title_overlay:
                from title_gen import title_image
                title_image(clips[index - 1].get('title', ''), work / 'title.png')
                image_index = 1 + sum(arg == '-i' for arg in extra_inputs)
                extra_inputs += ['-loop', '1', '-framerate', '30', '-i', 'title.png']
                graph.append(f"[captioned][{image_index}:v]overlay=x=0:y=80:enable='lt(t,2)':shortest=1[titled]")
                video_label = '[titled]'
            phase = time.perf_counter()

            def encode(decode_options):
                return encode_video(
                    [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *decode_options,
                     '-ss', str(start), '-accurate_seek', '-i', str(source), *extra_inputs, '-t', str(duration),
                     '-filter_complex', ';'.join(graph), '-map', video_label, '-map', '[mixed]'],
                    ['-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
                     '-ac', '2', '-threads', '4', '-movflags', '+faststart', 'rendered.mp4'], cwd=work, fast=fast,
                )
            try:
                encoded = {**encode(decode), 'decoder': 'nvdec' if decode else 'cpu'}
            except RuntimeError as exc:
                if not decode:
                    raise
                print(f'[RENDER] Clip {index}: GPU decoding failed; retrying with CPU decoding.', flush=True)
                encoded = {**encode([]), 'decoder': 'cpu', 'gpu_decode_error': str(exc)[-1500:]}
            timings['encode'] = round(time.perf_counter() - phase, 3)
            phase = time.perf_counter()
            checked = check_render(work / 'rendered.mp4', duration)
            from caption_sync import check_caption_sync
            sync = check_caption_sync(work / 'captions.ass', cues, duration)
            if sync['status'] == 'failed':
                raise RuntimeError(f'Caption sync check failed for clip {index}: {sync}')
            timings['verify'] = round(time.perf_counter() - phase, 3)
            os.replace(work / 'rendered.mp4', destination)
            shutil.copyfile(work / 'captions.ass', output_dir / f'clip{index}.ass')
        report = {'file': str(destination), 'start': start, 'end': end, 'crop': crop,
                  'caption_groups': len(cues), 'caption_style': caption_style,
                  'loudness': loudness, **encoded, **checked,
                  'timings': timings,
                  'timeline': timeline, 'zooms': zooms, 'caption_sync': sync,
                  'caption_cues': cues, 'title_overlay': title_overlay,
                  'seconds': round(time.perf_counter() - clip_started, 3)}
        print(f'[RENDER] Saved: {destination}', flush=True)
        print(f'[SYNC] clip{index}: {sync["status"]}; first/middle/last checked; '
              f'max ASS rounding error={sync["max_error_ms"]:.3f}ms.', flush=True)
        return destination, report

    # FFmpeg/OpenCV do the work outside Python, so clip jobs overlap well:
    # one decodes/encodes on the GPU while another runs CPU filters or checks.
    count = max(1, min(len(ranges), workers or config.RENDER_WORKERS))
    try:
        with ThreadPoolExecutor(max_workers=count, thread_name_prefix='render') as pool:
            results = list(pool.map(render_one, enumerate(ranges, 1)))
        plan = plan_future.result()
    finally:
        planner.shutdown(wait=True)
    rendered, reports = map(list, zip(*results))
    for clip in plan['clips']:
        clip['status'] = 'rendered'
        for event in clip['events']:
            if event['file']:
                event['status'] = 'mixed'
    atomic_json(plan_path, plan)
    report = {'source': str(source), 'clips': reports, 'workers': count,
              'decoder': 'nvdec' if decode else 'cpu',
              'mode': 'fast' if fast else 'accurate', 'effects': effects,
              'audio_plan': str(plan_path), 'audio_plan_seconds': plan['seconds'],
              'seconds': round(time.perf_counter() - render_started, 3)}
    report_path = output_dir / 'render_report.json'
    fd, temp_report = tempfile.mkstemp(prefix='.render-report-', suffix='.json', dir=output_dir)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        os.replace(temp_report, report_path)
    finally:
        Path(temp_report).unlink(missing_ok=True)
    print(f'[RENDER] Done: {len(rendered)} clip(s), 1080x1920, captions + normalized audio.', flush=True)
    print(f'[RENDER] Timing table (seconds; clip jobs overlap):\n  {"Stage":<18}'
          + ''.join(f'{"Clip " + str(i):>12}' for i in range(1, len(reports) + 1)), flush=True)
    for stage in ('face_detection', 'captions', 'loudness', 'plan_wait', 'encode', 'verify'):
        print(f'  {stage:<18}' + ''.join(f'{r["timings"].get(stage, 0):>12.2f}' for r in reports), flush=True)
    print(f'[RENDER] Audio planning: {plan["seconds"]:.2f}s; total wall time: {report["seconds"]:.2f}s', flush=True)
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', help='Video ID (e.g. Xg2C5Q10dQo) or local video path.')
    parser.add_argument('--clips', type=Path, help='Path to clips.json (default: outputs/<id>/clips.json).')
    parser.add_argument('--transcript', type=Path, help='Path to transcript.json (default: beside clips.json).')
    parser.add_argument('--caption-style', choices=CAPTION_STYLES, default='colorful')
    parser.add_argument('--music', choices=('on', 'off'), default='on')
    parser.add_argument('--sfx', choices=('on', 'off'), default='on')
    parser.add_argument('--sfx-level', choices=('low', 'medium', 'high'), default='low')
    parser.add_argument('--assets-dir', type=Path, help='Default: project assets directory.')
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--effects', choices=('on', 'off'), default='on')
    parser.add_argument('--debug-captions', action='store_true')
    parser.add_argument('--title-overlay', action='store_true')
    parser.add_argument('--workers', type=int, help=f'Clips rendered at once (default {config.RENDER_WORKERS}).')
    args = parser.parse_args()
    try:
        from claude_ai import default_engine
        render_clips(args.video, clips_path=args.clips, transcript_path=args.transcript,
                     caption_style=args.caption_style, music=args.music, sfx=args.sfx,
                     sfx_level=args.sfx_level, assets_dir=args.assets_dir, fast=args.fast,
                     effects=args.effects, debug_captions=args.debug_captions, title_overlay=args.title_overlay,
                     ai=default_engine(), workers=args.workers)
    except KeyboardInterrupt:
        print('[RENDER] Cancelled.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'[RENDER] ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
