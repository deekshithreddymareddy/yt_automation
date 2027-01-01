"""Runs the test files side by side, each in a process of its own with its own log, and says what failed.

    .venv\\Scripts\\python.exe scripts\\run_tests.py                 every file of tests/
    .venv\\Scripts\\python.exe scripts\\run_tests.py seo potential   only the files with one of these words in their name
    .venv\\Scripts\\python.exe scripts\\run_tests.py --jobs 2        two at a time (4 when left out)
    .venv\\Scripts\\python.exe scripts\\run_tests.py --only tests/ci.txt   only the files named in that list

The whole set is over 130 files and about 3,700 tests: one after the other it takes half an hour, four at a time about
eleven minutes. Each file is its own process because several of them change settings that others read. The slowest files of
the last run start first, so the long ones do not all end up at the back. The logs are in outputs/testlogs, one per file.

The exit code is 0 when every file passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
RAN = re.compile(r'^Ran (\d+) tests? in ([\d.]+)s', re.M)
LAST = re.compile(r'^(OK|FAILED)(?: \((.*)\))?\s*$', re.M)


def chosen(words: list[str], only: Path | None = None, tests: Path = ROOT / 'tests') -> list[str]:
    """The names of the test files to run (without .py), in the order of the folder."""
    names = sorted(path.stem for path in tests.glob('test_*.py'))
    if only is not None:
        listed = {line.strip().removesuffix('.py') for line in only.read_text(encoding='utf-8').splitlines()
                  if line.strip() and not line.lstrip().startswith('#')}
        unknown = sorted(listed - set(names))
        if unknown:
            raise SystemExit(f'{only} names files that are not in tests/: {", ".join(unknown)}')
        names = [name for name in names if name in listed]
    if words:
        names = [name for name in names if any(word.lower() in name for word in words)]
    return names


def read(log: str, code: int | None) -> dict:
    """What one file's output says: {'ok', 'tests', 'seconds', 'note'}. code None: it was stopped for taking too long."""
    ran, last = RAN.search(log), None
    for last in LAST.finditer(log):
        pass
    tests, seconds = (int(ran.group(1)), float(ran.group(2))) if ran else (0, 0.0)
    if code is None:
        return {'ok': False, 'tests': tests, 'seconds': seconds, 'note': 'stopped: it took too long'}
    ok = code == 0 and last is not None and last.group(1) == 'OK' and tests > 0
    note = (last.group(2) or '') if last else ''
    if not ok and not note:
        note = 'no test ran' if code == 0 else 'it could not be started' if not ran else 'failed'
    return {'ok': ok, 'tests': tests, 'seconds': seconds, 'note': note}


def run_one(name: str, logs: Path, limit: float, python: str = sys.executable, cwd: Path = ROOT) -> dict:
    begun = time.perf_counter()
    try:
        done = subprocess.run([python, '-X', 'utf8', '-m', 'unittest', 'discover', '-s', 'tests', '-p', f'{name}.py'], cwd=cwd,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit)
        text, code = done.stdout.decode('utf-8', 'replace'), done.returncode
    except subprocess.TimeoutExpired as late:
        text, code = (late.stdout or b'').decode('utf-8', 'replace'), None
    (logs / f'{name}.log').write_text(text, encoding='utf-8')
    return {'name': name, **read(text, code), 'took': round(time.perf_counter() - begun, 1)}


def slowest_first(names: list[str], times: dict) -> list[str]:
    """A file nobody timed yet goes first: it may be the slow one."""
    return sorted(names, key=lambda name: -float(times.get(name, 1e9)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='scripts/run_tests.py', description='Runs the test files side by side.')
    parser.add_argument('words', nargs='*', help='only files with one of these words in their name')
    parser.add_argument('--jobs', type=int, default=4, help='how many files run at once (4)')
    parser.add_argument('--only', help='a text file with the test files to run, one a line')
    parser.add_argument('--logs', default=str(ROOT / 'outputs' / 'testlogs'), help='where each file\'s output goes')
    parser.add_argument('--limit', type=float, default=1500.0, help='seconds one file may take (1500)')
    options = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    names = chosen(options.words, Path(options.only) if options.only else None)
    if not names:
        print('No test file has that name.')
        return 1
    logs = Path(options.logs)
    logs.mkdir(parents=True, exist_ok=True)
    kept = logs / 'times.json'
    try:
        times = json.loads(kept.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        times = {}
    begun, rows = time.perf_counter(), []
    with ThreadPoolExecutor(max(1, options.jobs)) as pool:
        for row in pool.map(lambda name: run_one(name, logs, options.limit), slowest_first(names, times)):
            rows.append(row)
            if not row['ok']:
                print(f"FAILED  {row['name']}  ({row['note']}; {row['tests']} tests)  see {logs / (row['name'] + '.log')}", flush=True)
    times.update({row['name']: row['took'] for row in rows})
    kept.write_text(json.dumps(times, indent=1, sort_keys=True), encoding='utf-8')
    failed = [row for row in rows if not row['ok']]
    skipped = sum(int(found.group(1)) for row in rows if (found := re.search(r'skipped=(\d+)', row['note'])))
    print(f"{len(rows) - len(failed)} of {len(rows)} files passed, {sum(row['tests'] for row in rows)} tests"
          f"{f', {skipped} skipped' if skipped else ''}, in {time.perf_counter() - begun:.0f} s.")
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
