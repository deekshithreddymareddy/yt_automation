"""Validate serialized ASS groups against the first and last mapped word times."""
from pathlib import Path
import re

from caption_rules import PAUSE_MARK


def seconds(value):
    hour, minute, second = value.split(':')
    return int(hour) * 3600 + int(minute) * 60 + float(second)


def check_caption_sync(path: Path, cues, duration):
    groups, marks = {}, {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.startswith('Dialogue: '):
            continue
        fields = line[10:].split(',', 9)
        a, b = seconds(fields[1]), seconds(fields[2])
        groups.setdefault(fields[4], []).append((a, b))
        # The storyteller's [pause] is a silence, never a word on the screen ({...} are ASS's own codes).
        if PAUSE_MARK.search(re.sub(r'\{[^}]*\}', '', fields[-1])):
            marks[fields[4]] = True
    checks = []
    for index, cue in enumerate(cues):
        words = cue.get('words', [])
        expected_start = words[0]['start'] if words else cue['start']
        expected_end = words[-1]['end'] if words else cue['end']
        events = groups.get(f'g{index}', [])
        actual_start = min((a for a, b in events), default=-1)
        actual_end = max((b for a, b in events), default=-1)
        error = max(abs(actual_start - expected_start), abs(actual_end - expected_end))
        passed = (bool(events) and f'g{index}' not in marks and 0 <= expected_start < expected_end <= duration + 1e-8
                  and abs(cue['start'] - expected_start) < 1e-8
                  and abs(cue['end'] - expected_end) < 1e-8 and error <= .005001)
        checks.append({'group': index + 1, 'expected_start': expected_start, 'expected_end': expected_end,
                       'ass_start': actual_start, 'ass_end': actual_end,
                       'error_ms': round(error * 1000, 6), 'passed': passed})
    sample = {}
    if checks:
        sample = {name: checks[i] for name, i in [('first', 0), ('middle', len(checks) // 2), ('last', len(checks) - 1)]}
    return {'status': ('passed' if all(c['passed'] for c in checks) else 'failed') if checks else 'no_captions',
            'checked_groups': len(checks), 'max_error_ms': max((c['error_ms'] for c in checks), default=0),
            'samples': sample, 'checks': checks,
            'scope': 'ASS vs mapped transcript word times; rendered frames quantize to 30 fps; not a speech-alignment accuracy score'}
