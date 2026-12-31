"""Integration test using only the locally generated speech.wav fixture."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_runtime import ROOT, executable
from transcribe import transcribe_video, validate_transcript


def run(arguments: list[str]) -> str:
    result = subprocess.run(arguments, check=True, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=120)
    return result.stdout.strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    directory = ROOT / 'outputs' / 'transcription-test'
    require((directory / 'speech.wav').is_file(), 'Run tests/create_speech_fixture.ps1 first.')
    ffmpeg = executable('ffmpeg')
    common = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y']
    # Exercise an actual video input, including a path with spaces.
    video = directory / 'owned speech test.mp4'
    run(common + ['-f', 'lavfi', '-i', 'color=c=blue:s=640x360:r=10',
                  '-i', str(directory / 'speech.wav'), '-c:v', 'libx264', '-preset', 'veryfast',
                  '-crf', '20', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(video)])
    silence = directory / 'silence.mp4'
    run(common + ['-f', 'lavfi', '-i', 'color=c=black:s=320x240:r=10',
                  '-f', 'lavfi', '-i', 'anullsrc=r=16000:cl=mono', '-t', '3',
                  '-c:v', 'libx264', '-preset', 'veryfast', '-c:a', 'aac', str(silence)])
    memory_command = ['nvidia-smi', '--id=0', '--query-gpu=memory.used', '--format=csv,noheader,nounits']
    before = int(run(memory_command))
    path = transcribe_video(video, directory / 'transcript.json', language='en', force=True)
    speech = json.loads(path.read_text(encoding='utf-8'))
    validate_transcript(speech)
    words = [w for s in speech['segments'] for w in s['words']]
    require(len(words) >= 15, f'Expected speech words, found {len(words)}.')
    require(all(term in speech['text'].lower() for term in ('offline', 'timestamp', 'silence')),
            f'Generated speech was not transcribed as expected: {speech["text"]}')
    max_gap = max(b['start'] - a['end'] for a, b in zip(words, words[1:]))
    require(max_gap >= 2.5, f'VAD lost the original silence gap: {max_gap}s.')
    require(speech['duration'] - speech['duration_after_vad'] >= 2,
            'Expected VAD to remove at least two seconds of generated silence.')
    silent_path = transcribe_video(silence, directory / 'silence.json', language='en', force=True)
    silent = json.loads(silent_path.read_text(encoding='utf-8'))
    require(silent['segments'] == [] and silent['word_count'] == 0,
            'Silence should produce an empty transcript, not hallucinated captions.')
    no_audio = directory / 'no-audio.mp4'
    run(common + ['-i', str(video), '-an', '-c:v', 'copy', str(no_audio)])
    original = path.read_bytes()
    try:
        transcribe_video(no_audio, path, force=True)
    except RuntimeError:
        pass
    else:
        raise RuntimeError('Video without audio should fail.')
    require(path.read_bytes() == original, 'Failed run replaced a successful transcript.')
    require(not list(directory.glob('.transcript-*.json')), 'Temporary output was not cleaned up.')
    time.sleep(2)
    after = int(run(memory_command))
    report = {'passed': True, 'source': 'Original text synthesized locally with a Windows voice',
              'speech_segments': speech['segment_count'], 'speech_words': speech['word_count'],
              'speech_seconds': speech['duration'], 'inference_seconds': speech['elapsed_seconds'],
              'largest_word_gap_seconds': round(max_gap, 3),
              'vad_removed_seconds': round(speech['duration'] - speech['duration_after_vad'], 3),
              'silence_words': silent['word_count'], 'no_audio_failure_preserved_output': True,
              'vram_mib_before': before, 'vram_mib_after': after}
    # WDDM/desktop allocations can vary, so record rather than assert whole-GPU usage.
    (directory / 'test_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('STAGE 2 SYNTHETIC TEST PASSED')


if __name__ == '__main__':
    main()
