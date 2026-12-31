"""Offline setup gate. GPU work runs serially in subprocesses, releasing VRAM on exit."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from local_runtime import ROOT, executable, offline, prepare_cuda
from encoding import encode_video

OUT = ROOT / 'outputs' / 'setup'
MODEL = ROOT / 'models' / 'faster-whisper-large-v3'
OLLAMA = 'http://127.0.0.1:11434'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(args: list[str], timeout: int = 120, cwd: Path | None = None) -> str:
    result = subprocess.run(args, capture_output=True, text=True, encoding='utf-8',
                            errors='replace', timeout=timeout, cwd=cwd)
    if result.returncode:
        raise RuntimeError(f'Exit {result.returncode}: {args[0]}\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}')
    return result.stdout.strip()


def api(path: str, body: dict | None = None, timeout: int = 15) -> dict:
    data = None if body is None else json.dumps(body).encode('utf-8')
    request = urllib.request.Request(OLLAMA + path, data=data,
                                     headers={'Content-Type': 'application/json'})
    # Never send localhost traffic through an environment-configured proxy.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


def check_idle() -> str:
    try:
        resident = api('/api/ps').get('models', [])
    except Exception as exc:
        raise RuntimeError('Start start_ollama.ps1 first. Cannot verify that Ollama is idle.') from exc
    require(not resident, 'Ollama has resident models. Run ollama ps, then ollama stop MODEL for each before testing.')
    return 'Ollama is reachable with no resident models.'


def torch_check() -> dict:
    prepare_cuda()
    import torch
    require(torch.cuda.is_available(), 'Torch cannot access CUDA.')
    version = tuple(int(x) for x in (torch.version.cuda or '0.0').split('.')[:2])
    require(version >= (12, 8), f'Need a CUDA 12.8+ wheel, got {torch.version.cuda}.')
    device = torch.cuda.get_device_properties(0)
    x = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
    y = x @ x.T
    require(bool(torch.isfinite(y).all().item()), 'CUDA matrix multiplication produced non-finite values.')
    # Exercise cuDNN too, not only device enumeration/cuBLAS.
    conv = torch.nn.Conv1d(80, 128, 3, padding=1).cuda().half()
    z = conv(torch.randn(1, 80, 300, device='cuda', dtype=torch.float16))
    require(bool(torch.isfinite(z).all().item()), 'cuDNN convolution failed.')
    torch.cuda.synchronize()
    return {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'gpu': device.name,
            'compute_capability': f'{device.major}.{device.minor}',
            'vram_gib': round(device.total_memory / 2**30, 2)}


def whisper_check() -> dict:
    require((MODEL / 'model.bin').is_file(), 'Download large-v3 first using download_models.py.')
    prepare_cuda()
    import ctranslate2
    import numpy as np
    from faster_whisper import WhisperModel
    supported = ctranslate2.get_supported_compute_types('cuda', 0)
    require('int8_float16' in supported, f'int8_float16 not supported: {supported}')
    model = WhisperModel(str(MODEL), device='cuda', compute_type='int8_float16',
                         local_files_only=True, num_workers=1)
    # Created locally: no copyrighted test footage. Exhausting the generator
    # is essential: transcribe() alone does not execute the inference workload.
    samples = np.zeros(16000 * 3, dtype=np.float32)
    segments, info = model.transcribe(samples, language='en', beam_size=1,
                                      word_timestamps=True, vad_filter=False,
                                      no_speech_threshold=None, condition_on_previous_text=False)
    result = list(segments)
    return {'ctranslate2': ctranslate2.__version__, 'model': str(MODEL),
            'compute_type': 'int8_float16', 'duration': info.duration,
            'segments': len(result), 'note': 'Synthetic silence checks inference, not transcription accuracy.'}


def ffmpeg_check() -> dict:
    ffmpeg, ffprobe = executable('ffmpeg'), executable('ffprobe')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'test.srt').write_text('1\n00:00:00,000 --> 00:00:01,900\nLOCAL GPU TEST\n', encoding='utf-8')
    # Relative subtitle filename avoids FFmpeg filter escaping of Windows drive letters.
    encoding = encode_video([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
         '-f', 'lavfi', '-i', 'testsrc2=size=1080x1920:rate=30:duration=2',
         '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=2',
         '-vf', 'subtitles=test.srt', '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11'],
         ['-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ar', '48000',
          '-movflags', '+faststart', '-t', '2', 'nvenc_test.mp4'], cwd=OUT, timeout=180)
    probe = json.loads(run([ffprobe, '-v', 'error', '-show_streams', '-of', 'json', str(OUT / 'nvenc_test.mp4')]))
    video = next(s for s in probe['streams'] if s['codec_type'] == 'video')
    audio = next(s for s in probe['streams'] if s['codec_type'] == 'audio')
    require((video['width'], video['height'], video['codec_name']) == (1080, 1920, 'h264'), 'Unexpected encoded video format.')
    require(audio['codec_name'] == 'aac', 'Audio encoding failed.')
    run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-i', str(OUT / 'nvenc_test.mp4'), '-f', 'null', '-'])
    return {'version': run([ffmpeg, '-version']).splitlines()[0], 'file': str(OUT / 'nvenc_test.mp4'),
            'size': '1080x1920', **encoding,
            'checks': ['H.264 encode', 'libass subtitle burn', 'loudnorm', 'AAC', 'decode']}


def ollama_check() -> dict:
    tags = api('/api/tags').get('models', [])
    require(any(m.get('name') == 'qwen2.5:7b' for m in tags), 'Missing local model. Run: ollama pull qwen2.5:7b')
    try:
        reply = api('/api/generate', {'model': 'qwen2.5:7b', 'stream': False,
                    'prompt': 'Return exactly this JSON object: {"ok":true}', 'format': 'json',
                    'keep_alive': 0, 'options': {'temperature': 0, 'num_ctx': 2048, 'num_predict': 32}}, timeout=300)
        require(reply.get('done') is True, 'Ollama generation did not finish.')
        require(json.loads(reply['response']).get('ok') is True, 'Ollama did not return the expected JSON.')
    finally:
        # Also unload after malformed output; never overlap with a later GPU stage.
        api('/api/generate', {'model': 'qwen2.5:7b', 'keep_alive': 0}, timeout=60)
    deadline = time.monotonic() + 20
    while api('/api/ps').get('models', []):
        require(time.monotonic() < deadline, 'Ollama did not unload within 20 seconds.')
        time.sleep(0.5)
    return {'model': reply['model'], 'response': reply['response'], 'unloaded': True,
            'note': 'Local inference passed; GPU offload percentage is not asserted.'}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Skip model inference; cannot pass the full stage gate.')
    parser.add_argument('--worker', choices=['torch', 'whisper'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    offline()
    if args.worker:
        value = torch_check() if args.worker == 'torch' else whisper_check()
        print(json.dumps(value))
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    def check(name, function):
        started = time.perf_counter()
        try:
            detail = function()
            status = 'PASS'
        except Exception as exc:
            status, detail = 'FAIL', str(exc)
        results.append({'name': name, 'status': status, 'seconds': round(time.perf_counter() - started, 3), 'detail': detail})
        print(f'[{status}] {name}: {detail}', flush=True)
        return status == 'PASS'

    def python_check():
        require(sys.version_info[:2] == (3, 11), f'Expected Python 3.11, got {platform.python_version()}. Run setup.ps1 and use .venv\\Scripts\\python.exe.')
        require(platform.system() == 'Windows', 'This setup targets Windows.')
        return sys.version

    check('Python 3.11', python_check)
    check('NVIDIA driver', lambda: run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader']))
    idle = check('Ollama idle', check_idle)
    # Do not load CUDA models or encode while another Ollama model is resident.
    if idle:
        check('FFmpeg H.264 + captions + audio', ffmpeg_check)
        check('Torch CUDA + cuDNN', lambda: json.loads(run([sys.executable, str(Path(__file__).resolve()), '--worker', 'torch'], timeout=180)))
        if not args.quick:
            check('faster-whisper large-v3', lambda: json.loads(run([sys.executable, str(Path(__file__).resolve()), '--worker', 'whisper'], timeout=600)))
            check('Ollama qwen2.5:7b', ollama_check)
    else:
        results.append({'name': 'GPU tests', 'status': 'SKIP', 'detail': 'Cannot establish an idle Ollama server.'})
    passed = all(r['status'] == 'PASS' for r in results)
    report = {'stage': 1, 'mode': 'quick' if args.quick else 'full',
              'stage_passed': passed and not args.quick, 'checks': results}
    report_path = OUT / ('gpu_report_quick.json' if args.quick else 'gpu_report.json')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Report: {report_path}')
    print('STAGE 1 PASSED' if report['stage_passed'] else ('QUICK CHECK PASSED; full model test still required' if passed else 'STAGE 1 NOT READY'))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
