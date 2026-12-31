"""Shared FFmpeg encoder policy for setup tests and future clip rendering."""
from __future__ import annotations

from pathlib import Path
import subprocess
import threading

import config

# Codecs that are slow to decode on the CPU, mapped to FFmpeg's native decoder
# that can use NVDEC. libdav1d (FFmpeg's default AV1 decoder) cannot use the
# GPU, so the native 'av1' decoder must be named explicitly.
NVDEC_DECODERS = {'av1': 'av1', 'hevc': 'hevc', 'vp9': 'vp9'}
_nvdec_support: dict[str, bool] = {}
_nvdec_lock = threading.Lock()


def gpu_decode_options(source: Path | str, codec: str | None) -> list[str]:
    """FFmpeg input options that decode this source on an NVIDIA GPU, or [] for the CPU.

    The first source of each codec is test-decoded once; callers must still retry
    on the CPU when a GPU decode fails (for example an unsupported profile).
    """
    decoder = NVDEC_DECODERS.get(codec or '')
    if config.VIDEO_DECODER != 'auto' or decoder is None:
        return []
    options = ['-hwaccel', 'cuda', '-c:v', decoder]
    with _nvdec_lock:
        if codec not in _nvdec_support:
            from local_runtime import executable
            try:
                result = subprocess.run(
                    [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', *options,
                     '-i', str(source), '-map', '0:v:0', '-frames:v', '3', '-f', 'null', '-'],
                    capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
                _nvdec_support[codec] = result.returncode == 0
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                _nvdec_support[codec] = False
            print(f'[DECODER] {codec}: {"NVIDIA GPU (NVDEC)" if _nvdec_support[codec] else "CPU"}', flush=True)
    return options if _nvdec_support[codec] else []


def encode_video(
    before_encoder: list[str],
    after_encoder: list[str],
    *,
    cwd: Path | None = None,
    timeout: int | None = None,
    encoder: str | None = None,
    fast: bool = False,
) -> dict:
    """Run a complete encode, retrying once on CPU in auto mode.

    before_encoder includes the FFmpeg executable, inputs, filters and -y.
    after_encoder includes common output options and the destination. Both
    attempts overwrite the same destination, replacing any partial NVENC file.
    A successful result identifies the actual encoder and any failed attempts.
    """
    selected = config.VIDEO_ENCODER if encoder is None else encoder
    if selected not in ('auto', 'h264_nvenc', 'libx264'):
        raise ValueError(f'Unsupported VIDEO_ENCODER: {selected!r}')
    candidates = ['h264_nvenc', 'libx264'] if selected == 'auto' else [selected]
    failures = []
    for candidate in candidates:
        # NVENC's default is a 2 Mbps target, too low for 1080x1920: aim for a constant
        # quality instead (like libx264's CRF), capped so files stay a sensible size.
        options = (['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '21', '-b:v', '0',
                    '-maxrate', '14M', '-bufsize', '28M', '-spatial-aq', '1'] if candidate == 'h264_nvenc'
                   else ['-c:v', 'libx264', '-preset', 'ultrafast' if fast else 'veryfast', '-crf', '21'])
        try:
            result = subprocess.run(
                before_encoder + options + after_encoder, cwd=cwd, timeout=timeout,
                capture_output=True, text=True, encoding='utf-8', errors='replace',
            )
            if result.returncode == 0:
                print(f'[ENCODER] Using {candidate}', flush=True)
                return {'requested': selected, 'encoder': candidate, 'failed_attempts': failures}
            error = f'Exit {result.returncode}: {result.stderr[-4000:]}'
        except subprocess.TimeoutExpired:
            error = f'Encoding timed out after {timeout} seconds.'
        failures.append({'encoder': candidate, 'error': error})
        if selected == 'auto' and candidate == 'h264_nvenc':
            print(f'[ENCODER] h264_nvenc failed; retrying libx264 ({"ultrafast" if fast else "veryfast"}, CRF 21).\n{error}', flush=True)
    raise RuntimeError('Video encoding failed:\n' + '\n'.join(
        f"{item['encoder']}: {item['error']}" for item in failures))

