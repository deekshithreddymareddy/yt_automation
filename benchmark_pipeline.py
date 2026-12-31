"""Repeatable local benchmark; keeps all artifacts separate from real outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from local_runtime import ROOT, executable
from render import render_clips
from transcribe import transcribe_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    args = parser.parse_args()
    root = ROOT / 'outputs' / 'benchmarks'
    root.mkdir(exist_ok=True)
    source = ROOT / 'downloads' / 'PHSsdHu2Er0.mp4'
    audio = root / 'speech90.wav'
    if not audio.exists():
        subprocess.run([executable('ffmpeg'), '-v', 'error', '-y', '-i', str(source),
                        '-t', '90', '-vn', '-ac', '1', '-ar', '16000', str(audio)], check=True)
    dest = root / args.label
    dest.mkdir(exist_ok=True)
    clips = dest / 'clips.json'
    clips.write_text(json.dumps([{'start': 24.12, 'end': 32.12}, {'start': 40, 'end': 48}]))
    transcript = ROOT / 'outputs' / 'PHSsdHu2Er0' / 'transcript.json'
    measurements = {'fixture': {'audio_seconds': 90, 'clips_seconds': [8, 8],
                               'audio_sha256': hashlib.sha256(audio.read_bytes()).hexdigest()},
                    'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'seconds': {}}
    start = time.perf_counter()
    transcribe_video(audio, dest / 'transcript.json', language='en', force=True)
    measurements['seconds']['transcribe'] = round(time.perf_counter() - start, 3)
    start = time.perf_counter()
    # Disable creative additions for a like-for-like speed comparison.
    import inspect
    options = {'caption_style': 'classic', 'music': 'off', 'sfx': 'off'} if 'music' in inspect.signature(render_clips).parameters else {}
    render_clips(source, clips_path=clips, transcript_path=transcript, **options)
    measurements['seconds']['render'] = round(time.perf_counter() - start, 3)
    (dest / 'timings.json').write_text(json.dumps(measurements, indent=2), encoding='utf-8')
    print(json.dumps(measurements, indent=2))


if __name__ == '__main__':
    main()
