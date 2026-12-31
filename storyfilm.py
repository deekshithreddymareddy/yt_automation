"""Old film of one story's own places and things, fetched while its script is being written.

The film library (oldfilm.py) has a few hundred films; the lists it is made from name 3,400. For each new story the app now looks through
those lists for its places, its machine and the kinds of things its scenes are of (kinds.py), and fetches the few that suit it best:
Brazil from the air in 1921 for Fawcett, an excursion boat of 1916 for the Eastland. tools/film_library_build.py does the work, in a
process of its own with low priority, on the processor; it asks the Internet Archive politely and checks every shot as it does for
the library. Free. A story's video never waits long for it and never fails because of it. STORY_FILMS=0 in .env switches it off.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import kinds
import oldfilm

ROOT = Path(__file__).resolve().parent
log = logging.getLogger(__name__)
FILMS, MINUTES = 5, 12.0   # Films one story may fetch, and for how long.
WAIT = 240.0               # Seconds the picture search waits for a film that is still on its way.
MACHINE = re.compile(r'\b[A-Z]{1,3}-?\d{1,3}\b')   # B-24, DC-3, U-505.
PLACE = re.compile(r"\b[A-Z][\w\u00c0-\u024f'\u2019]{2,}(?: [A-Z][\w\u00c0-\u024f'\u2019]{2,}){0,2}\b")
OF_PLACE = re.compile(r' (?:River|Lake|County|City|Harbou?r|Field|Island|Bay|Street|Avenue|Courthouse|Station|Forest|Pass|Mountains?)$')
NO_PLACE = re.compile(r"^(?:the|then|back|when|after|before|north|south|east|west|january|february|march|april|may|june|july|august|september|october|november|december|"
                      r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|street|avenue|field|fall|new|second|third|first|harbou?r|hotel|house|church|station|camp)$", re.I)


def wants(plan: dict, title: str = '', year: int | None = None) -> dict:
    """What tools/film_library_build.py is told: {'year', 'names', 'kinds'}, from the plan of a story (its scenes: where, when, what)."""
    scenes = [row for row in (plan or {}).get('scenes') or [] if isinstance(row, dict)]
    text = [f'{row.get("where") or ""}. {row.get("what") or ""}' for row in scenes]
    if year is None:
        years = [int(found) for row in scenes for found in re.findall(r'\b(1[5-9]\d\d|20\d\d)\b', f'{row.get("at") or ""} {row.get("when") or ""}')]
        year = Counter(years).most_common(1)[0][0] if years else None
    count: Counter = Counter()
    for part in text:
        count.update(dict.fromkeys(kinds.kinds_in(part), 1))
    names: dict[str, None] = {}
    for found in MACHINE.findall(f'{title} {" ".join(text)}'):
        names[found] = None
    for row in scenes:
        for part in re.split(r'[,;:/()]| near | off | at | in | to | of ', str(row.get('where') or '')):
            for found in PLACE.findall(part):
                if not NO_PLACE.match(found):
                    names[found] = None
                    if bare := OF_PLACE.sub('', found):   # Chicago, of "Chicago River".
                        if bare != found and not NO_PLACE.match(bare):
                            names[bare] = None
    return {'year': year, 'names': list(names)[:14], 'kinds': [kind for kind, _ in count.most_common(10)]}


class Fetch:
    """The running fetch for one story."""

    def __init__(self, process, log_file=None):
        self.process, self.log_file, self.started = process, log_file, time.monotonic()

    def wait(self, seconds: float = WAIT, halted=lambda: False) -> bool:
        """True when it is done (or was); it is stopped when it takes longer than that."""
        until = time.monotonic() + seconds
        while self.process.poll() is None and time.monotonic() < until and not halted():
            time.sleep(0.25)
        done = self.process.poll() is not None
        self.stop()
        return done

    def stop(self) -> None:
        try:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)
        except Exception:  # noqa: BLE001 - it ends with its own time limit
            log.info('The film fetch could not be stopped', exc_info=True)
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None


def start(plan: dict, folder: Path, title: str = '', year: int | None = None, *, run=subprocess.Popen) -> Fetch | None:
    """Begin to fetch the films of a story; None when there is nothing to ask for. Never raises."""
    try:
        asked = wants(plan, title, year)
        if not asked['year'] or not (asked['names'] or asked['kinds']) or asked['year'] < oldfilm.OLDEST_STORY:
            return None
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'films_wanted.json').write_text(json.dumps(asked, ensure_ascii=False), encoding='utf-8')
        out = open(folder / 'films_fetched.txt', 'w', encoding='utf-8')
        flags = {'creationflags': subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
        return Fetch(run([sys.executable, '-X', 'utf8', str(ROOT / 'tools' / 'film_library_build.py'), '--story', str(folder / 'films_wanted.json'),
                          '--films', str(FILMS), '--minutes', str(MINUTES)], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), **flags), out)
    except Exception:  # noqa: BLE001 - the library has other films
        log.warning('The films of the story could not be asked for', exc_info=True)
        return None


def for_app(output_root) -> object | None:
    """start() for the app's own outputs folder; None for any other (a test's), without a film library or with STORY_FILMS=0."""
    try:
        import claude_ai
        if claude_ai.setting('STORY_FILMS', '1') == '0' or Path(output_root).resolve() != (ROOT / 'outputs').resolve() or not oldfilm.ready():
            return None
        return start
    except Exception:  # noqa: BLE001
        return None
