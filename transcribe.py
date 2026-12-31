"""YouTube URL or local video -> transcript JSON, with offline CUDA transcription."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from local_runtime import ROOT, offline, prepare_cuda

MODEL_DIR = ROOT / 'models' / 'faster-whisper-large-v3'
MODELS = ('large-v3', 'medium', 'small', 'distil-large-v3')


def model_directory(name: str) -> Path:
    if name not in MODELS:
        raise ValueError(f'Unknown Whisper model: {name}')
    return MODEL_DIR if name == 'large-v3' else ROOT / 'models' / f'faster-whisper-{name}'


def required_model_files(name: str) -> tuple[str, ...]:
    # The official small/medium conversions use the default 80-bin extractor
    # and do not publish preprocessor_config.json. V3 models require 128 bins.
    files = ('model.bin', 'config.json', 'tokenizer.json')
    return files if name in ('small', 'medium') else files + ('preprocessor_config.json',)


def model_language(name: str, language: str | None) -> str | None:
    model_directory(name)
    return language


def transcription_options(model='large-v3', language=None, fast=False, beam_size=None):
    model_directory(model)
    # Auto-detection cannot establish that an English-only model is safe.
    if model == 'distil-large-v3' and (not fast or language != 'en'):
        print('[WARNING] distil-large-v3 requires --fast --language en; switching to large-v3.', flush=True)
        model = 'large-v3'
    beam = (1 if fast else 5) if beam_size is None else beam_size
    if isinstance(beam, bool) or not isinstance(beam, int) or beam < 1:
        raise ValueError('beam_size must be a positive integer.')
    if not fast and beam < 5:
        print('[WARNING] Beam sizes below 5 require --fast; using beam_size=5.', flush=True)
        beam = 5
    return model, beam


def accurate_records(model, audio, language, beam_size=5):
    segments, info = model.transcribe(
        audio, language=language, task='transcribe', beam_size=beam_size,
        word_timestamps=True, vad_filter=True,
        vad_parameters={'min_silence_duration_ms': 500}, condition_on_previous_text=False)
    try:
        return [segment_record(segment) for segment in segments], info, 1
    finally:
        if hasattr(segments, 'close'):
            segments.close()


def batched_records(model, audio, language, beam_size, batch_size, pipeline_class):
    """Retry ONLY allocation failures, discarding partial results on each retry."""
    while True:
        pipeline = pipeline_class(model=model)
        segments = None
        try:
            segments, info = pipeline.transcribe(
                audio, language=language, task='transcribe', beam_size=beam_size,
                batch_size=batch_size, word_timestamps=True, vad_filter=True,
                vad_parameters={'min_silence_duration_ms': 500},
                condition_on_previous_text=False)
            records = [segment_record(segment) for segment in segments]
            return records, info, batch_size
        except RuntimeError as exc:
            message = str(exc).lower()
            if batch_size <= 1 or not any(s in message for s in ('out of memory', 'cuda_error_out_of_memory')):
                raise
            batch_size = max(1, batch_size // 2)
            print(f'[TRANSCRIBE] VRAM allocation failed; retrying batch_size={batch_size}.', flush=True)
        finally:
            if segments is not None and hasattr(segments, 'close'):
                segments.close()
            pipeline = None
            gc.collect()


def check_ollama_idle() -> None:
    """A stopped server is fine; a resident model or unknown server state is not."""
    request = urllib.request.Request('http://127.0.0.1:11434/api/ps')
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=5) as response:
            resident = json.load(response)['models']
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return
        raise RuntimeError('Cannot check local Ollama state. Stop other GPU jobs and check localhost access.') from exc
    if resident:
        names = ', '.join(m.get('name', '<unknown>') for m in resident)
        raise RuntimeError(f'Ollama models are still loaded: {names}. Run ollama stop MODEL before transcription.')


def segment_record(segment) -> dict:
    """Keep word strings intact, including their spaces and punctuation."""
    return {
        'id': segment.id, 'start': float(segment.start), 'end': float(segment.end),
        'text': segment.text, 'avg_logprob': float(segment.avg_logprob),
        'no_speech_prob': float(segment.no_speech_prob),
        'words': [{'start': float(w.start), 'end': float(w.end), 'word': w.word,
                   'probability': float(w.probability)} for w in (segment.words or [])],
    }


def validate_transcript(data: dict) -> None:
    """Reject corrupt timestamps/JSON before publishing a successful result."""
    duration = data['duration']
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Audio duration must be finite and positive.')
    previous_segment = 0.0
    previous_word = 0.0
    for segment in data['segments']:
        start, end = segment['start'], segment['end']
        # Whisper timestamps are quantized; allow one small boundary rounding tolerance.
        if not (math.isfinite(start) and math.isfinite(end)
                and 0 <= start <= end <= duration + 0.1 and start >= previous_segment - 0.1):
            raise ValueError(f'Invalid or out-of-order segment timestamps: {start}, {end}')
        previous_segment = end
        if segment['text'].strip() and not segment['words']:
            raise ValueError('Speech segment has no word timestamps.')
        for word in segment['words']:
            a, b, probability = word['start'], word['end'], word['probability']
            if not (math.isfinite(a) and math.isfinite(b)
                    and 0 <= a <= b <= duration + 0.1
                    and a >= start - 0.1 and b <= end + 0.1 and a >= previous_word - 0.1):
                raise ValueError(f'Invalid or out-of-order word timestamps: {word}')
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError('Invalid word probability.')
            previous_word = b
    if 'words' in data:
        expected_words = [
            {key: word[key] for key in ('word', 'start', 'end')}
            for segment in data['segments'] for word in segment['words']
        ]
        if data['words'] != expected_words:
            raise ValueError('Top-level words do not match segment word timestamps.')
    # Also reject NaN/Infinity in metadata and segment confidence fields.
    json.dumps(data, allow_nan=False)


def worker(source: Path, destination: Path, language: str | None, beam_size: int | None,
           model_name: str = 'large-v3', batch_size: int = 8, fast: bool = False) -> None:
    model_name, beam_size = transcription_options(model_name, language, fast, beam_size)
    language = model_language(model_name, language)
    offline()
    check_ollama_idle()
    started = time.perf_counter()
    prepare_cuda()
    import ctranslate2
    from faster_whisper import BatchedInferencePipeline, WhisperModel, __version__ as whisper_version
    from faster_whisper.audio import decode_audio

    print('[TRANSCRIBE] Decoding audio locally...', flush=True)
    # Decode before loading weights so media errors do not allocate model VRAM.
    try:
        audio = decode_audio(str(source), sampling_rate=16000)
    except Exception as exc:
        raise ValueError(f'Input must contain a decodable audio stream: {exc}') from exc
    if len(audio) == 0:
        raise ValueError('Input has no decodable audio samples.')
    model = segments = None
    try:
        model_path = model_directory(model_name)
        mode = 'fast' if fast else 'accurate'
        print(f'[TRANSCRIBE] Mode={mode}; model={model_name}; beam={beam_size}; '
              f'batch={batch_size if fast else "off"}; language={language or "auto"}.', flush=True)
        model = WhisperModel(str(model_path), device='cuda', compute_type='int8_float16',
                             local_files_only=True, num_workers=1)
        if fast:
            records, info, actual_batch = batched_records(
                model, audio, language, beam_size, batch_size, BatchedInferencePipeline)
        else:
            records, info, actual_batch = accurate_records(model, audio, language, beam_size)
        words = sum(len(s['words']) for s in records)
        data = {
            'schema_version': 1,
            'source': str(source),
            'created_at': datetime.now(timezone.utc).isoformat(),
            'backend': 'faster-whisper', 'backend_version': whisper_version,
            'ctranslate2_version': ctranslate2.__version__,
            'model': model_name, 'model_path': str(model_path), 'mode': mode,
            'device': 'cuda', 'compute_type': 'int8_float16',
            'language': info.language, 'language_probability': float(info.language_probability),
            'duration': float(info.duration), 'duration_after_vad': float(info.duration_after_vad),
            'timestamp_unit': 'seconds', 'timestamp_reference': 'original_audio',
            'options': {'beam_size': beam_size, 'batch_size': actual_batch, 'batched': fast,
                        'requested_batch_size': batch_size, 'word_timestamps': True, 'vad_filter': True,
                        'vad_parameters': {'min_silence_duration_ms': 500},
                        'condition_on_previous_text': False},
            'segment_count': len(records), 'word_count': words,
            'text': ''.join(s['text'] for s in records).strip(), 'segments': records,
            'words': [{key: word[key] for key in ('word', 'start', 'end')}
                      for segment in records for word in segment['words']],
            'elapsed_seconds': round(time.perf_counter() - started, 3),
        }
        validate_transcript(data)
        with destination.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        print(f'[TRANSCRIBE] {len(records)} segments, {words} words; '
              f'{data["elapsed_seconds"]:.1f}s elapsed.', flush=True)
    finally:
        if segments is not None:
            segments.close()
        segments = None
        model = None
        audio = None
        gc.collect()
        # CTranslate2 manages its own CUDA allocations. Process exit below is
        # the definitive cleanup, including on native errors; empty_cache alone
        # would only affect Torch's allocator and is not a CT2 cleanup strategy.


def transcribe_video(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *, language: str | None = None, beam_size: int | None = None, force: bool = False,
    model: str = 'large-v3', batch_size: int = 8, fast: bool = False,
) -> Path:
    """Run a worker, wait for its exit/VRAM release, then atomically publish JSON.

    Safe to call from the later pipeline: the calling process never loads Torch
    or Whisper. An interrupted/failed run leaves any existing JSON unchanged.
    """
    model, beam_size = transcription_options(model, language, fast, beam_size)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 8:
        raise ValueError('batch_size must be 1-8 for the 8 GB VRAM budget.')
    language = model_language(model, language)
    model_path = model_directory(model)
    for name in required_model_files(model):
        if not (model_path / name).is_file():
            raise FileNotFoundError(f'Missing local model file: {model_path / name}. Run download_models.py --model {model} while online.')
    input_text = str(input_path).strip()
    if input_text.lower().startswith(('https://', 'http://')):
        from download import download_video
        source = download_video(input_text).resolve()
    else:
        source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f'Input file not found: {source}')
    output = (Path(output_path).expanduser() if output_path is not None
              else ROOT / 'outputs' / source.stem / 'transcript.json').resolve()
    if output == source:
        raise ValueError('Output cannot replace the input media.')
    if output.exists() and not force:
        raise FileExistsError(f'Output already exists: {output}. Use --force to replace it.')
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.transcript-', suffix='.json', dir=output.parent)
    os.close(fd)
    temporary = Path(temporary)
    command = [sys.executable, str(Path(__file__).resolve()), str(source),
               '--output', str(temporary), '--beam-size', str(beam_size), '--model', model,
               '--batch-size', str(batch_size), '--worker']
    if language is not None:
        command += ['--language', language]
    if fast:
        command += ['--fast']
    process = None
    try:
        process = subprocess.Popen(command)
        try:
            result = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        if result:
            raise RuntimeError(f'Transcription worker failed (exit {result}). See the error above. Output was not replaced.')
        # Verify a successful child produced complete, valid JSON before publishing.
        with temporary.open(encoding='utf-8') as stream:
            validate_transcript(json.load(stream))
        if force:
            os.replace(temporary, output)
        else:
            # Windows rename refuses an existing destination, including one
            # created by another process since the initial existence check.
            temporary.rename(output)
        print(f'[TRANSCRIBE] Saved: {output}', flush=True)
        print('[TRANSCRIBE] Worker exited; CUDA allocations released.', flush=True)
        return output
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Keep URL strings intact; Path would turn https:// into a Windows path.
    parser.add_argument('video', help='Local video/audio path or YouTube URL you have rights to process.')
    parser.add_argument('-o', '--output', type=Path, help='Default: outputs/<input stem>/transcript.json')
    parser.add_argument('--language', help='Language code, e.g. en or te. Default: detect automatically.')
    parser.add_argument('--beam-size', type=int, default=None, help='Default: 5 accurate, 1 with --fast.')
    parser.add_argument('--fast', action='store_true', help='Opt into batched beam-1 inference.')
    parser.add_argument('--model', choices=MODELS, default='large-v3')
    parser.add_argument('--batch-size', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--force', action='store_true', help='Replace an existing transcript only after success.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            worker(Path(args.video), args.output, args.language, args.beam_size, args.model, args.batch_size, args.fast)
        else:
            transcribe_video(args.video, args.output, language=args.language,
                             beam_size=args.beam_size, force=args.force, model=args.model, batch_size=args.batch_size, fast=args.fast)
    except KeyboardInterrupt:
        print('[TRANSCRIBE] Cancelled; worker stopped.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'[TRANSCRIBE] ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

