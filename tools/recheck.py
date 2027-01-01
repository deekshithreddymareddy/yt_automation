"""Judges finished long videos again with today's edit rules, and keeps the answer with each video.

    .venv\\Scripts\\python.exe tools\\recheck.py              every finished long video
    .venv\\Scripts\\python.exe tools\\recheck.py RUN_ID ...   only these
    .venv\\Scripts\\python.exe tools\\recheck.py --dry        say what would change, write nothing

A video keeps the counts of the day it was made. When a rule is added later (a picture that stands for a minute now fails,
1 January 2027), an older video would go on being called ready. This reads each finished file again, writes its
edit-check1.txt, and puts the new counts and the message into run.json, so the website shows it as it is.

Free: no model, no network, no Claude, the graphics card is not used. About a minute a video. The website must be closed
while this runs: it owns the records, and would write its own copy back over these.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NOTE = 'Before posting: '


def finished(run: dict) -> dict | None:
    """The long video of a run that is ready, or None."""
    if run.get('kind') != 'long' or run.get('status') != 'ready':
        return None
    return next((video for video in run.get('shorts') or () if video.get('status') == 'ready'), None)


def message(run: dict, video: dict, wrong: int) -> str | None:
    """The run's last message after a second look, or None when the one it has says more (too few real pictures, facts not
    checked, a rehearsal): those were found by other checks, and still hold."""
    said = str(run.get('message') or '')
    ours = 'is ready to upload' in said or 'the check of the edit found' in said
    if not ours:
        return None
    # The length as the app wrote it; for a message without one, the app's own way of writing it (whole seconds, never rounded up).
    written = re.match(r'Your (\d+:\d\d(?::\d\d)?) ', said)
    seconds = int(float(video.get('duration') or 0))
    length = written.group(1) if written else f'{seconds // 60}:{seconds % 60:02d}'
    if wrong:
        return (f'Your {length} video is made, but the check of the edit found {wrong} thing{"s" if wrong > 1 else ""} '
                'to put right. Do not upload it yet (see the notes).')
    return f'Your {length} video is ready to upload.'


def apply(run: dict, video: dict, result: dict, counts: dict) -> dict:
    """Puts one check's answer into the run's record. Returns {'before', 'after', 'changed'}."""
    before = dict(video.get('edit_counts') or {})
    video['edit_counts'] = counts
    lines = [NOTE + line for line in result.get('before_posting') or ()]
    notes = [note for note in run.get('notes') or () if not str(note).startswith(NOTE)]
    run['notes'] = notes + lines
    said = message(run, video, len(lines))
    if said:
        run['message'] = said
    return {'before': before, 'after': counts, 'changed': before != counts}


def save(path: Path, run: dict) -> None:
    fd, temp = tempfile.mkstemp(prefix='.run-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(run, stream, ensure_ascii=False, indent=2)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def recheck(folder: Path, *, check=None, dry: bool = False) -> dict | None:
    """One run's folder. None when it holds no finished long video. check: editcheck.check, or a stand-in for the tests."""
    from youtuber import editcheck, editstyle
    path = folder / 'run.json'
    try:
        run = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    video = finished(run)
    if video is None:
        return None
    number = int(video.get('index') or 1)
    style = editstyle.load(editcheck.key_of(video, run))
    result = (check or editcheck.check)(folder, style=style, number=number, soft=True)
    answer = apply(run, video, result, editcheck.counts(result))
    answer.update(title=str(video.get('title') or run.get('id') or folder.name), report=result.get('report') or '')
    if not dry:
        if answer['report']:
            (folder / f'edit-check{number}.txt').write_text(answer['report'], encoding='utf-8')
        save(path, run)
    return answer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='tools/recheck.py', description="Judges finished long videos again with today's edit rules.")
    parser.add_argument('runs', nargs='*', help='run ids (the folder names under outputs/autopilot); all when left out')
    parser.add_argument('--root', default=str(ROOT / 'outputs'), help='the outputs folder')
    parser.add_argument('--dry', action='store_true', help='write nothing')
    options = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    from pipeline import PipelineBusyError, pipeline_lock
    root = Path(options.root)
    folders = [root / 'autopilot' / name for name in options.runs] or sorted(path.parent for path in (root / 'autopilot').glob('*/run.json'))
    try:
        with pipeline_lock(root / '.website.lock'):
            changed = 0
            for folder in folders:
                try:
                    answer = recheck(folder, dry=options.dry)
                except Exception as exc:  # noqa: BLE001 - one video that cannot be read does not stop the others
                    print(f'{folder.name[:8]}  could not be checked: {type(exc).__name__}: {exc}')
                    continue
                if answer is None:
                    continue
                changed += answer['changed']
                faults = answer['after'].get('fail', 0)
                print(f"{folder.name[:8]}  {'NOT READY' if faults else 'ready    '}  {faults} to put right, {answer['after'].get('warn', 0)} small"
                      f"{'  (was ' + str(answer['before'].get('fail', '?')) + ')' if answer['changed'] else ''}  {answer['title'][:60]}")
            print(f"{changed} video{'' if changed == 1 else 's'} {'would change' if options.dry else 'changed'}.")
    except PipelineBusyError:
        print('The website is running. Close it first: it owns the records while it runs.')
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
