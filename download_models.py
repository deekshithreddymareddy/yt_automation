"""Explicit one-time ONLINE model download; never called by offline inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

from local_runtime import ROOT


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download_voice() -> None:
    """Kokoro narrator voice for Autopilot (about 350 MB, Apache-2.0), checked against known SHA-256 hashes."""
    from voice import KOKORO_DIR, KOKORO_FILES, KOKORO_URL
    KOKORO_DIR.mkdir(parents=True, exist_ok=True)
    for name, (size, expected) in KOKORO_FILES.items():
        target = KOKORO_DIR / name
        if target.is_file() and target.stat().st_size == size and file_sha256(target) == expected:
            print(f'Already downloaded and verified: {name}')
            continue
        # A partial download never takes the real name, so the app never loads a broken model.
        partial = target.with_name(target.name + '.part')
        request = urllib.request.Request(KOKORO_URL + name, headers={'User-Agent': 'LocalShorts/1.0'})
        digest, done, shown = hashlib.sha256(), 0, -1
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as stream:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    stream.write(chunk)
                    done += len(chunk)
                    percent = min(100, done * 100 // size)
                    if percent // 10 != shown:
                        shown = percent // 10
                        print(f'{name}: {percent}%', flush=True)
            if done != size or digest.hexdigest() != expected:
                raise RuntimeError(f'{name} did not match its published checksum. Run the command again.')
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        print(f'Downloaded and verified: {name}')
    from storyvoice import QUICK_MODEL
    if not QUICK_MODEL.is_file():   # The small listener (MIT, 145 MB): it hears when each word was said, for the captions.
        from huggingface_hub import snapshot_download
        snapshot_download('Systran/faster-whisper-base', local_dir=str(QUICK_MODEL.parent))
    print(f'Natural voice ready for Autopilot: {KOKORO_DIR}')


def download_pictures() -> None:
    """The picture model (about 7 GB) and its half-precision decoder, from Hugging Face. Free, no account."""
    from huggingface_hub import snapshot_download
    from imagegen import DECODER_DIR, DECODER_REPO, MODEL_DIR, MODEL_REPO
    print(f'Downloading {MODEL_REPO} (about 7 GB)...')
    snapshot_download(MODEL_REPO, local_dir=str(MODEL_DIR),
                      allow_patterns=['model_index.json', 'scheduler/*', 'tokenizer/*', 'tokenizer_2/*', '*/config.json',
                                      '*/*.fp16.safetensors'])
    print(f'Downloading {DECODER_REPO}...')
    snapshot_download(DECODER_REPO, local_dir=str(DECODER_DIR),
                      allow_patterns=['config.json', 'diffusion_pytorch_model.safetensors'])
    print('The picture model is ready.')


def fetch(url: str, target: Path, *, size: int | None = None, sha256: str | None = None) -> None:
    """Download one small file. It takes its real name only when it is complete and, if given, matches its hash."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'LocalShorts/1.0'})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(8 << 20)  # Nothing fetched this way is over a megabyte.
        if not data or (size is not None and len(data) != size) or (sha256 and hashlib.sha256(data).hexdigest() != sha256):
            raise RuntimeError(f'{target.name} did not arrive as published. Run the command again.')
        partial.write_bytes(data)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def download_thumbs() -> None:
    """The thumbnail font (Anton, SIL Open Font Licence, 170 KB) with its licence, and the optional face finder
    (YuNet, 232 KB). Without them thumbnails still work: a Windows font is used, and faces are not looked for."""
    from PIL import ImageFont
    from thumbs import FONT_DIR, FONT_FILES, FONT_SOURCE, YUNET, YUNET_SHA256, YUNET_SIZE, YUNET_URL
    problems = []
    for name in FONT_FILES:
        target = FONT_DIR / name
        if target.is_file() and target.stat().st_size > 1000:
            print(f'Already downloaded: {name}')
            continue
        try:
            fetch(FONT_SOURCE + name, target)
            if name.endswith('.ttf'):
                try:
                    ImageFont.truetype(str(target), 40)  # A web page saved by mistake is not a font.
                except OSError:
                    target.unlink(missing_ok=True)
                    raise RuntimeError(f'{name} is not a usable font file.') from None
            print(f'Downloaded: {name}')
        except (OSError, RuntimeError) as exc:
            problems.append(f'{name}: {exc}')
    if YUNET.is_file() and YUNET.stat().st_size == YUNET_SIZE and file_sha256(YUNET) == YUNET_SHA256:
        print(f'Already downloaded and verified: {YUNET.name}')
    else:
        try:
            fetch(YUNET_URL, YUNET, size=YUNET_SIZE, sha256=YUNET_SHA256)
            print(f'Downloaded and verified: {YUNET.name}')
        except (OSError, RuntimeError) as exc:
            problems.append(f'{YUNET.name} (optional): {exc}')
    for problem in problems:
        print(f'Not downloaded - {problem}')
    if (FONT_DIR / FONT_FILES[0]).is_file():
        print(f'The thumbnail font is ready: {FONT_DIR}')
    else:
        print('The thumbnail font is missing, so thumbnails will use a Windows font. Run this command again later.')


def main() -> None:
    from transcribe import MODELS, model_directory, required_model_files
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default='large-v3')
    parser.add_argument('--pictures', action='store_true',
                        help='Download the picture model used for the presenter videos (about 7 GB).')
    parser.add_argument('--voice', action='store_true',
                        help="Download only Autopilot's natural narrator voice (Kokoro, about 350 MB).")
    parser.add_argument('--thumbs', action='store_true',
                        help='Download the thumbnail font (Anton) and the small face finder (under 1 MB in all).')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError('Use .\\.venv\\Scripts\\python.exe (Python 3.11).')
    if args.pictures:
        download_pictures()
        return
    if args.voice:
        download_voice()
        return
    if args.thumbs:
        download_thumbs()
        return
    os.environ.pop('HF_HUB_OFFLINE', None)
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    from huggingface_hub import HfApi, snapshot_download

    repo = ('Systran/faster-distil-whisper-large-v3' if args.model == 'distil-large-v3'
            else f'Systran/faster-whisper-{args.model}')
    revision = HfApi().model_info(repo).sha
    target = model_directory(args.model)
    snapshot_download(repo_id=repo, revision=revision, local_dir=target,
                      allow_patterns=['*.json', '*.bin', '*.txt'])
    for name in required_model_files(args.model):
        if not (target / name).is_file():
            raise RuntimeError(f'Download incomplete: {name}')
    (target / 'download-manifest.json').write_text(
        json.dumps({'repo': repo, 'revision': revision}, indent=2), encoding='utf-8')
    print(f'Model ready for offline inference: {target}')
    print('With start_ollama.ps1 running, also run: ollama pull qwen2.5:7b')
    print("For Autopilot's natural voice, also run: .\\.venv\\Scripts\\python.exe download_models.py --voice")


if __name__ == '__main__':
    main()
