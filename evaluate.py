"""Rate selected clip transcripts 1-5 and append a comparison run to ratings.csv."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

from highlights import clip_text, input_path, load_transcript, reject_json_constant
from local_runtime import ROOT

COLUMNS = ['rated_at', 'video_id', 'model', 'clip_count', 'average_rating', 'top', 'min_score',
           'selector_version', 'settings_json', 'ratings_json', 'clips_sha256', 'transcript_sha256']


def append_rating(path: Path, row: dict) -> None:
    """Preserve previous evaluations and publish a complete CSV atomically."""
    rows = []
    if path.exists() and path.stat().st_size:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != COLUMNS:
                raise ValueError('Existing ratings.csv has different columns. Use --ratings with a new filename.')
            rows = list(reader)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.ratings-', suffix='.csv', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow(row)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def evaluate(transcript: str | Path, *, ratings: Path | None = None, input_fn=None) -> float | None:
    input_fn = input if input_fn is None else input_fn
    path = input_path(transcript)
    clips_path, audit_path = path.with_name('clips.json'), path.with_name('candidates.json')
    if not clips_path.is_file() or not audit_path.is_file():
        raise ValueError('Run highlights.py first; evaluation needs matching clips.json and candidates.json.')
    raw_clips = clips_path.read_bytes()
    clips = json.loads(raw_clips, parse_constant=reject_json_constant)
    audit = json.loads(audit_path.read_text(encoding='utf-8-sig'), parse_constant=reject_json_constant)
    if not isinstance(clips, list) or not isinstance(audit, dict) or not isinstance(audit.get('settings'), dict):
        raise ValueError('Invalid highlights/evaluation metadata. Rerun highlights.py.')
    clip_hash = hashlib.sha256(raw_clips).hexdigest()
    transcript_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if audit.get('clips_sha256') != clip_hash or audit.get('transcript_sha256') != transcript_hash:
        raise ValueError('Clips/transcript do not match candidates.json. Rerun highlights.py before rating this run.')
    if not clips:
        print('[EVALUATE] No clips to rate; ratings.csv was not changed.')
        return None
    segments, words = load_transcript(path)
    settings = audit['settings']
    print(f'[EVALUATE] {len(clips)} clips; model={settings["model"]}; '
          f'top={settings["top"]}; min-score={settings["min_score"]}.')
    print('Rate the selected TEXT: 1=poor, 2=weak, 3=okay, 4=good, 5=excellent.\n'
          'Judge hook, context, emotion/surprise, and completeness. This does not rate rendering quality.\n'
          'Enter q to cancel without saving this run.')
    marks = []
    for index, clip in enumerate(clips, 1):
        print(f'\n--- Clip {index}/{len(clips)}: {clip["title"]} ---\n'
              f'{clip["start"]:.2f}-{clip["end"]:.2f}s; selector total={clip["total"]:.3f}\n'
              + clip_text(clip, segments, words))
        while True:
            try:
                answer = input_fn('Your rating (1-5, q to cancel): ').strip()
            except EOFError as exc:
                raise KeyboardInterrupt from exc
            if answer.casefold() == 'q':
                raise KeyboardInterrupt
            if answer in ('1', '2', '3', '4', '5'):
                marks.append({'start': clip['start'], 'end': clip['end'], 'title': clip['title'], 'rating': int(answer)})
                break
            print('Please enter a whole number from 1 to 5, or q.')
    average = round(statistics.mean(m['rating'] for m in marks), 3)
    destination = (ROOT / 'ratings.csv' if ratings is None else Path(ratings)).resolve()
    append_rating(destination, {
        'rated_at': datetime.now(timezone.utc).isoformat(), 'video_id': path.parent.name,
        'model': settings['model'], 'clip_count': len(clips), 'average_rating': average,
        'top': settings['top'], 'min_score': settings['min_score'], 'selector_version': settings['selector_version'],
        'settings_json': json.dumps(settings, ensure_ascii=False, sort_keys=True),
        'ratings_json': json.dumps(marks, ensure_ascii=False),
        'clips_sha256': clip_hash, 'transcript_sha256': transcript_hash,
    })
    print(f'\n[EVALUATE] Average: {average:.2f}/5 across {len(marks)} clips.\n[EVALUATE] Saved: {destination}')
    return average


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transcript', help='Video ID or transcript.json path beside the clips to rate.')
    parser.add_argument('--ratings', type=Path, help='CSV destination (default: project ratings.csv).')
    args = parser.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    try:
        evaluate(args.transcript, ratings=args.ratings)
    except KeyboardInterrupt:
        print('\n[EVALUATE] Cancelled; this run was not saved.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'[EVALUATE] ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
