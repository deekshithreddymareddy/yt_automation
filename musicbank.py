"""Music for one video, picked from the tracks no earlier upload has used. Pure Python, CPU only, no model.

INTEGRATION (longedit / sounds / autopilot)
-------------------------------------------
    import musicbank

    picked = musicbank.pick(plan, run_id, title=title, kind='long')   # right after the plan is accepted
    for cue in picked['cues']:
        cue['cue']          # 'C1'..: the cue name from the plan (or 'all' for a plan with one mood)
        cue['chapters']     # chapter numbers this cue covers ([] = the whole video)
        cue['mood']         # the cue's mood as asked: a fear mood ('dread', 'eerie', 'suspense', 'case_file',
                            #   'cold', 'folk_ritual', 'ending') or any other family mood ('epic_history',
                            #   'wonder', 'chill_lofi', 'upbeat'... see longform.MUSIC_FAMILIES)
        cue['source']       # 'user' (assets/music/<mood>/), 'bank' (assets/music_bank/) or 'synth' (sounds.py)
        cue['path']         # the original file (FLAC, MP3, WAV...)
        cue['mix_path']     # a 48 kHz 16-bit WAV the long-video mixer reads (sounds.mixable), or the path itself
                            #   when prepare=False was passed
        cue['loop_point']   # seconds where a bed's seamless loop starts, or None (loop the whole file: every bed
                            #   the builder makes now IS its loop, so a bare path loops it right)
        cue['licence']      # one line for run.json, e.g. 'ACE-Step 1.5 weights MIT; ...'
    picked['description']   # the line(s) for the video description, '' when nothing needs saying
    picked['report']        # run-report lines: 'music bank low: ...', 'fell back to synthesized beds', ...

    musicbank.commit(run_id, title=title, video_id=video_id)   # the video rendered: its tracks are used for ever
    musicbank.release(run_id)                                  # the run failed: its tracks go back to the pool
    musicbank.mark_claimed(key, note)                          # Content ID claimed a track: never again
    musicbank.stock() / musicbank.report()                     # unused tracks per mood / low-stock lines

`plan` is either the long-video plan (its `music` list of cues, each `{cue, chapters, mood, setting, palette,
pulse, energy, tags}`; or per-chapter briefs in `chapters[i]['music'] = {mood, tags}`; or just `mood`), or a list
of cue dicts. Unknown fields and values are ignored; a missing mood falls back to plan['mood'], then 'dread'.

Where a cue's track comes from, first available wins (MUSIC_SOURCE_ORDER, default 'user,bank'):
  1. the user's own files in assets/music/<mood>/ (the owner's hand-picked YouTube Audio Library / CC0 pack;
     a row in assets/licences.csv marked NC (non-commercial) keeps a file out, one marked CC BY adds a credit);
  2. an unused bed of the ACE-Step music bank, assets/music_bank/index.json (built offline by
     tools/music_bank_build.py in the sidecar venv; this module never imports ACE-Step or torch);
  3. the beds sounds.py synthesizes (always there; these may repeat, they are the last resort and say so).
The exact mood is tried in every source before a related mood ('cold' -> eerie, dread) is tried in any.
Every mood of every music family (owner rule 10) takes bank beds when the bank has them; MUSIC_BANK_EXPLAINER=0
keeps the five old explainer moods (upbeat, chill, dramatic, inspiring, mysterious) on their synthesized beds.
One video never gets the same track twice (no two cues share a bed, a file or a sha256); its cues follow each
other in one continuous music track (longedit.music_track cross-fades them, dips instead of cuts). Bank beds are
stored at the app's bed level (-18.2 LUFS, like the synthesized beds), so cue changes do not jump in level.

The app uses the bank through for_app(output_root): the real app's output folder gets the shared bank, any other
(a test's temporary folder) gets None, so tests never touch the real used-list.

No reuse: a track picked for a run is reserved for that run_id in outputs/history/music_used.json; commit makes it
used, release frees it, and a reservation left by a crashed run frees itself after RESERVE_DAYS. A used, claimed or
reserved track is never picked again, by any niche, short or long. The file is written atomically (temp file +
os.replace) under a lock file that also works across processes, so two runs at once never get the same track.
If the used-list exists but cannot be read (and its backup neither), only synthesized beds are used until it is
fixed: a lost record must never turn into a reused track.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Callable, Iterable
import zlib

ROOT = Path(__file__).resolve().parent
USER_MUSIC = ROOT / 'assets' / 'music'
BANK = ROOT / 'assets' / 'music_bank'
USED = ROOT / 'outputs' / 'history' / 'music_used.json'
LICENCES_CSV = ROOT / 'assets' / 'licences.csv'
CACHE = ROOT / 'assets' / 'generated' / 'own'   # sounds.ensure_pack converts user files into own/music/<mood>/.

VERSION = 1
AUDIO_TYPES = ('.wav', '.mp3', '.m4a', '.aac', '.ogg', '.flac')
FEAR_MOODS = ('dread', 'eerie', 'suspense', 'case_file', 'cold', 'folk_ritual', 'ending')
# The moods the bank builder makes (tools/music_briefs.json): the low-stock report covers these.
BANK_FEAR_MOODS = ('dread', 'eerie', 'suspense', 'case_file', 'cold', 'folk_ritual')
EXPLAINER_MOODS = ('upbeat', 'chill', 'dramatic', 'inspiring', 'mysterious')  # sounds.py's old explainer beds
# A mood with no track left borrows from these, in order, before falling back to synthesized beds. A fear mood
# only borrows fear moods and every other mood stays inside its kind of music (owner rule 10).
RELATED = {
    'dread': ('suspense', 'eerie', 'case_file'),
    'eerie': ('dread', 'cold'),
    'suspense': ('dread', 'eerie'),
    'case_file': ('dread', 'suspense'),
    'cold': ('eerie', 'dread'),
    'folk_ritual': ('eerie', 'dread'),
    'ending': ('cold', 'dread', 'eerie'),
    'epic_history': ('dramatic',),
    'dramatic': ('epic_history', 'inspiring'),
    'wonder': ('curious_light', 'inspiring'),
    'curious_light': ('wonder', 'quirky'),
    'tech_pulse': ('curious_light',),
    'inspiring': ('dramatic', 'wonder'),
    'sleep_ambient': ('chill', 'chill_lofi'),
    'chill_lofi': ('chill', 'sleep_ambient'),
    'upbeat': ('quirky', 'curious_light'),
    'quirky': ('upbeat', 'curious_light'),
    'emotional_piano': ('dramatic', 'sleep_ambient'),
    'chill': ('chill_lofi', 'sleep_ambient'),
    'mysterious': ('wonder', 'curious_light'),
}
SYNTH_MOOD = {'cold': 'eerie', 'ending': 'dread', 'case_file': 'dread', 'folk_ritual': 'eerie'}  # when sounds.py
# has no bed of the mood itself (it makes dread/suspense/eerie variants and a bed for every family mood).
SOURCES = ('user', 'bank')
# A bank bed shorter than this loops too often under one cue. The builder stores each bed as its own seamless
# loop (60-140 s); the synthesized beds are 64 s loops.
MIN_SECONDS = {'long': 60.0, 'short': 45.0}
LOW_STOCK = 40               # Fewer unused bank beds than this for a mood: the report says to run the builder.
LOW_STOCK_OTHER = 10         # The same for a non-fear mood (they are made 10-20 at a time).
RECENT_VIDEOS = 10           # Ties go to beds whose palette none of the last 10 videos used.
RESERVE_DAYS = 3.0           # A reservation older than this (its run crashed without release) frees itself.
LOCK_STALE = 60.0            # A lock file older than this was left by a killed process.
LOCK_WAIT = 20.0
WRITE_TRIES = 12
WEIGHTS = {'setting': 3.0, 'palette': 2.0, 'pulse': 1.0, 'energy': 1.0, 'tag': 1.0}
UNAVAILABLE = {'used', 'claimed', 'rejected', 'bad', 'retired', 'reserved'}
BANK_LICENCE = 'ACE-Step 1.5 weights MIT; model card: generated music may be used commercially'
SYNTH_LICENCE = 'Synthesized by Local Shorts (sounds.py) from sine waves and noise; no licence or credit needed'
GENERATED_LINE = 'Music: original, generated locally for this video.'
NON_COMMERCIAL = re.compile(r'\bNC\b|non[- ]?commercial|personal use|educational use', re.I)
ATTRIBUTION = re.compile(r'\bCC[- ]?BY\b|attribution required|credit required', re.I)
NO_ATTRIBUTION = re.compile(r'attribution not required|no attribution|\bCC0\b|public domain', re.I)
WORD = re.compile(r'[a-z0-9]+')

_local = threading.RLock()


class Busy(RuntimeError):
    """The used-list lock could not be taken in LOCK_WAIT seconds."""


# ----- small helpers -------------------------------------------------------------------------------------------------

def give_way(output_root) -> bool:
    """A video starts: a music build on this PC (tools/music_bank_build.py) is asked to leave the graphics card. It ends after the
    piece it is making, about half a minute, and goes on from there when it is started again. Only for the app's own outputs, so
    that a test never stops a real build. True when one was asked; never raises."""
    try:
        if Path(output_root).resolve() != ROOT / 'outputs' or not (ROOT / 'assets' / '.gpu-music.lock').is_file():
            return False
        (BANK / 'STOP').write_text('', encoding='utf-8')
        return True
    except OSError:
        return False


REFILL_BELOW, REFILL_MINUTES, REFILL_TRIES = 10, 20, 12   # Fewer unused tracks of a mood than this: minutes of new ones, seeds a brief.
REFILL_MOODS = ('eerie', 'cold', 'suspense', 'dread', 'case_file')   # What told stories take, a mood or two of them every video.


def refill(output_root, bank=None, start=None) -> list[str]:
    """A video is done and nobody waits for the graphics card: the moods that run low get new tracks, REFILL_MINUTES of them, made on this
    PC in a program of their own (tools/music_bank_build.py; free). The next video stops it (give_way). The app only said that the bank
    was low and to run the builder, and three videos later it would have played the plain made beds. Returns the moods; [] when nothing was
    started (MUSIC_REFILL=0, enough of them, a build that runs already, no builder here). Never raises."""
    try:
        python, script = ROOT / '.tools' / 'music-venv' / 'Scripts' / 'python.exe', ROOT / 'tools' / 'music_bank_build.py'
        if os.environ.get('MUSIC_REFILL', '1').strip() == '0' or os.environ.get('MUSIC_BANK', '1').strip() == '0' \
                or Path(output_root).resolve() != ROOT / 'outputs' or (ROOT / 'assets' / '.gpu-music.lock').is_file() or not python.is_file():
            return []
        have = (bank or _bank()).stock()
        low = [mood for mood in REFILL_MOODS if have.get(mood, 0) < REFILL_BELOW]
        if low:
            (start or subprocess.Popen)([str(python), '-I', str(script), '--mood', ','.join(low), '--candidates', str(REFILL_TRIES), '--max-minutes', str(REFILL_MINUTES)],
                                        cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))
        return low
    except Exception:  # noqa: BLE001 - the next video says again that the bank is low
        return []


def _now() -> float:
    return time.time()


def _stamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _words(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [word for item in value for word in _words(item)]
    text = str(value).strip().casefold()
    return [text] if text else []


def _energy(value) -> int | None:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _tags(raw) -> dict:
    """{'setting': {...}, 'palette': {...}, 'pulse': {...}, 'energy': int|None, 'tag': {...}} from a cue, a bank
    entry's tags (dict or list) or file-name words. Values are case-folded; 'key:value' strings are understood."""
    out = {'setting': set(), 'palette': set(), 'pulse': set(), 'energy': None, 'tag': set()}
    if isinstance(raw, dict):
        for key in ('setting', 'palette', 'pulse'):
            out[key].update(_words(raw.get(key)))
        out['energy'] = _energy(raw.get('energy'))
        extra = raw.get('tags')
        if isinstance(extra, dict):
            nested = _tags(extra)
            for key in ('setting', 'palette', 'pulse', 'tag'):
                out[key] |= nested[key]
            out['energy'] = out['energy'] if out['energy'] is not None else nested['energy']
        else:
            for word in _words(extra):
                key, _, value = word.partition(':')
                if value and key in ('setting', 'palette', 'pulse'):
                    out[key].add(value)
                elif value and key == 'energy':
                    out['energy'] = _energy(value)
                else:
                    out['tag'].add(word)
    else:
        for word in _words(raw):
            key, _, value = word.partition(':')
            if value and key in ('setting', 'palette', 'pulse'):
                out[key].add(value)
            elif value and key == 'energy':
                out['energy'] = _energy(value)
            else:
                out['tag'].add(word)
    return out


def score(want: dict, have: dict) -> float:
    """Tag overlap of a cue (want) and a track (have): setting 3, each palette 2, pulse 1, energy 1 (0.5 when one
    step off), every free tag 1. A free tag also counts when the track has it as a setting or palette word."""
    total = WEIGHTS['setting'] * len(want['setting'] & have['setting'])
    total += WEIGHTS['palette'] * len(want['palette'] & have['palette'])
    total += WEIGHTS['pulse'] * len(want['pulse'] & have['pulse'])
    if want['energy'] is not None and have['energy'] is not None:
        gap = abs(want['energy'] - have['energy'])
        total += WEIGHTS['energy'] * (1.0 if gap == 0 else 0.5 if gap == 1 else 0.0)
    pool = have['tag'] | have['setting'] | have['palette'] | have['pulse']
    total += WEIGHTS['tag'] * len(want['tag'] & pool)
    return total


def cues_from_plan(plan) -> list[dict]:
    """The plan's music brief as a list of cues {cue, chapters, mood, want}. Accepts plan['music'] cues, per-chapter
    briefs (chapters[i]['music'], consecutive equal briefs become one cue), a bare list of cues, or plan['mood']."""
    if isinstance(plan, list):
        plan = {'music': plan}
    plan = plan if isinstance(plan, dict) else {}
    default = (_words(plan.get('mood')) or ['dread'])[0]
    raw = plan.get('music')
    cues: list[dict] = []
    if isinstance(raw, list) and raw:
        for number, cue in enumerate(raw, 1):
            if isinstance(cue, str):
                cue = {'mood': cue}
            if not isinstance(cue, dict):
                continue
            chapters = cue.get('chapters') or []
            chapters = [chapters] if isinstance(chapters, (int, str)) else list(chapters)
            cues.append({'cue': str(cue.get('cue') or f'C{number}'), 'chapters': chapters,
                         'mood': (_words(cue.get('mood')) or [default])[0], 'want': _tags(cue)})
    elif isinstance(plan.get('chapters'), list) and any(
            isinstance(chapter, dict) and isinstance(chapter.get('music'), dict) for chapter in plan['chapters']):
        last = None
        for number, chapter in enumerate(plan['chapters'], 1):
            brief = chapter.get('music') if isinstance(chapter, dict) else None
            brief = brief if isinstance(brief, dict) else {}
            mood = (_words(brief.get('mood')) or [last['mood'] if last else default])[0]
            want = _tags(brief) if brief else (last['want'] if last else _tags({}))
            label = chapter.get('number', number) if isinstance(chapter, dict) else number
            if last and last['mood'] == mood and last['want'] == want:
                last['chapters'].append(label)
                continue
            last = {'cue': f'C{len(cues) + 1}', 'chapters': [label], 'mood': mood, 'want': want}
            cues.append(last)
    if not cues:
        cues.append({'cue': 'all', 'chapters': [], 'mood': default, 'want': _tags({})})
    return cues


def _fingerprint(path: Path) -> str:
    """Size plus crc32 of the first 256 KB: a user file renamed or copied to another mood folder is still the same
    track, without hashing whole files on every pick."""
    try:
        size = path.stat().st_size
        with open(path, 'rb') as stream:
            head = stream.read(256 * 1024)
    except OSError:
        return ''
    return f'{size}:{zlib.crc32(head):08x}'


def _optional(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _inside(path: Path, folder: Path | str) -> bool:
    """path lies in folder, judged on the names alone ('..' and absolute paths are caught; no disk access, so a
    bank of hundreds of beds is checked in microseconds). folder may be given already as _base(folder)."""
    base = folder if isinstance(folder, str) else _base(folder)
    try:
        full = os.path.normcase(os.path.abspath(path))
        return os.path.commonpath([full, base]) == base
    except (OSError, ValueError):
        return False


def _base(folder: Path) -> str:
    return os.path.normcase(os.path.abspath(folder))


def _default_convert(path: Path, cache: Path) -> Path | None:
    import sounds  # noqa: PLC0415  (lazy: sounds pulls in voice and FFmpeg lookups)
    return sounds.mixable(path, cache)


def _default_synth(mood: str) -> list[Path]:
    """sounds.py's made beds for one mood: a fear mood's variants, an explainer mood's bed or a family mood's
    bed (sounds.synth_beds), made once if missing; [] for a mood nothing there makes."""
    import sounds  # noqa: PLC0415
    return list(sounds.synth_beds(mood, sounds.GENERATED / 'music'))


# ----- the lock ------------------------------------------------------------------------------------------------------

class _FileLock:
    """A lock file made with O_EXCL: works across processes on Windows and POSIX with the standard library only.
    A lock older than LOCK_STALE seconds was left by a killed process and is taken over."""

    def __init__(self, path: Path, wait: float | None = None, sleep=time.sleep):
        self.path, self.wait, self.sleep = Path(path), LOCK_WAIT if wait is None else wait, sleep

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.wait
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f'{os.getpid()} {_now():.0f}'.encode('ascii'))
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if _now() - self.path.stat().st_mtime > LOCK_STALE:
                        self.path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
            except PermissionError:  # Windows: the other holder is deleting the file right now.
                pass
            if time.monotonic() > deadline:
                raise Busy(f'music used-list is locked ({self.path})')
            self.sleep(0.02)

    def __exit__(self, *exc):
        for _ in range(WRITE_TRIES):
            try:
                self.path.unlink(missing_ok=True)
                return False
            except PermissionError:
                self.sleep(0.05)
        return False


# ----- the picker ----------------------------------------------------------------------------------------------------

class MusicBank:
    """All state lives in files; an instance only remembers where they are. Paths and the two callables (file
    conversion and synth beds) can be swapped for tests."""

    def __init__(self, root: Path | None = None, *, user_music: Path | None = None, bank: Path | None = None,
                 used: Path | None = None, licences: Path | None = None, cache: Path | None = None,
                 convert: Callable[[Path, Path], Path | None] | None = None,
                 synth: Callable[[str], list[Path]] | None = None, clock: Callable[[], float] | None = None):
        base = Path(root) if root else None
        self.user_music = Path(user_music) if user_music else (base / 'assets' / 'music' if base else USER_MUSIC)
        self.bank = Path(bank) if bank else (base / 'assets' / 'music_bank' if base else BANK)
        self.used_path = Path(used) if used else (base / 'outputs' / 'history' / 'music_used.json' if base else USED)
        self.licences = Path(licences) if licences else (base / 'assets' / 'licences.csv' if base else LICENCES_CSV)
        self.cache = Path(cache) if cache else (base / 'assets' / 'generated' / 'own' if base else CACHE)
        self.convert = convert or _default_convert
        self.synth = synth or _default_synth
        self.clock = clock or _now
        self.lock_path = self.used_path.with_name(self.used_path.name + '.lock')
        self.backup_path = self.used_path.with_name(self.used_path.name + '.bak')

    # ----- files ---------------------------------------------------------------------------------------------------

    def index(self) -> tuple[list[dict], str]:
        """The bank's beds, each checked and normalised, and a problem line ('' when fine). A missing index is an
        empty bank; a corrupt one is an empty bank with a report line, never an exception."""
        path = self.bank / 'index.json'
        if not path.is_file():
            return [], ''
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as error:
            return [], f'music bank index unreadable ({type(error).__name__}): using the other sources'
        entries = data.get('beds', data.get('tracks')) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            return [], 'music bank index has no list of beds: using the other sources'
        beds, seen, base = [], set(), _base(self.bank)
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            bed_id = str(entry.get('id') or entry.get('sha256') or '').strip()
            file = entry.get('file') or entry.get('path')
            mood = (_words(entry.get('mood')) or [''])[0]
            if not bed_id or not file or not mood or bed_id in seen:
                continue
            path = Path(file)
            path = path if path.is_absolute() else self.bank / path
            if not _inside(path, base):
                continue  # An index entry may not point outside the bank folder.
            licence = str(entry.get('licence') or entry.get('license') or BANK_LICENCE)
            if NON_COMMERCIAL.search(licence):
                continue
            try:
                duration = float(entry.get('duration') or 0.0)
            except (TypeError, ValueError):
                duration = 0.0
            loop = entry.get('loop_point')
            if isinstance(loop, (list, tuple)):
                loop = loop[0] if loop else None
            try:
                loop = None if loop is None else float(loop)
            except (TypeError, ValueError):
                loop = None
            try:
                clap = float(entry.get('clap', entry.get('clap_fit')) or 0.0)
            except (TypeError, ValueError):
                clap = 0.0
            seen.add(bed_id)
            beds.append({'id': bed_id, 'path': path, 'mood': mood, 'tags': _tags(entry.get('tags') or {}),
                         'duration': duration, 'loop_point': loop, 'clap': clap,
                         'lufs': _optional(entry.get('lufs')), 'dark': _optional(entry.get('dark')),
                         'sha256': str(entry.get('sha256') or ''), 'licence': licence,
                         'status': str(entry.get('status') or 'unused').casefold().split(':')[0]})
        return beds, ''

    def _read_json(self, path: Path):
        for attempt in range(3):
            try:
                return json.loads(path.read_text(encoding='utf-8-sig'))
            except FileNotFoundError:
                return None
            except PermissionError:
                time.sleep(0.02 * (attempt + 1))
            except (OSError, ValueError):
                return False
        return False

    def load_used(self) -> tuple[dict | None, str]:
        """(the used-list, problem). None means it exists but neither it nor its backup can be read: the caller
        must not hand out any track that could have been used before."""
        data = self._read_json(self.used_path)
        if data is None:
            return {'version': VERSION, 'tracks': {}}, ''
        if isinstance(data, dict) and isinstance(data.get('tracks'), dict):
            return data, ''
        backup = self._read_json(self.backup_path)
        if isinstance(backup, dict) and isinstance(backup.get('tracks'), dict):
            return backup, 'music used-list was unreadable: its backup was used'
        return None, (f'music used-list {self.used_path.name} is unreadable and has no good backup: only '
                      'synthesized beds until it is fixed')

    def _write_used(self, data: dict) -> None:
        self.used_path.parent.mkdir(parents=True, exist_ok=True)
        old = self._read_json(self.used_path)
        if isinstance(old, dict) and isinstance(old.get('tracks'), dict):
            self._atomic(self.backup_path, old)
        self._atomic(self.used_path, data)
        # Both are written compact (json's C encoder: a used-list of thousands of tracks in milliseconds).

    def _atomic(self, path: Path, data: dict) -> None:
        fd, temp = tempfile.mkstemp(prefix='.music-', suffix='.json', dir=path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                stream.write(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
            for attempt in range(WRITE_TRIES):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError:
                    if attempt == WRITE_TRIES - 1:
                        raise
                    time.sleep(min(0.05 * (attempt + 1), 0.5))
        finally:
            Path(temp).unlink(missing_ok=True)

    def _locked(self):
        return _Locked(self)

    def licence_rows(self) -> list[dict]:
        """assets/licences.csv rows (url, licence, author, date, optional file), keys case-folded; [] if none."""
        try:
            with open(self.licences, encoding='utf-8-sig', newline='') as stream:
                sample = stream.read(4096)
                stream.seek(0)
                header = sample.splitlines()[0].casefold() if sample else ''
                if 'licen' in header or 'url' in header:
                    rows = [{(key or '').strip().casefold(): (value or '').strip() for key, value in row.items()}
                            for row in csv.DictReader(stream)]
                else:
                    rows = [dict(zip(('url', 'licence', 'author', 'date', 'file'), (cell.strip() for cell in row)))
                            for row in csv.reader(stream)]
        except (OSError, csv.Error, UnicodeDecodeError):
            return []
        for row in rows:
            if 'license' in row and 'licence' not in row:
                row['licence'] = row['license']
        return rows

    def _licence_for(self, path: Path, rows: list[dict]) -> dict | None:
        name, stem = path.name.casefold(), path.stem.casefold()
        for row in rows:
            file = (row.get('file') or '').casefold()
            if file and (file == name or Path(file).name == name):
                return row
        for row in rows:
            url = (row.get('url') or '').casefold()
            if len(stem) >= 4 and stem in url:
                return row
        return None

    def user_tracks(self, mood: str, rows: list[dict]) -> tuple[list[dict], list[str]]:
        folder = self.user_music / mood
        if not folder.is_dir():
            return [], []
        tracks, notes = [], []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.name.startswith('.') or path.suffix.casefold() not in AUDIO_TYPES:
                continue
            row = self._licence_for(path, rows)
            licence = (row or {}).get('licence', '')
            if licence and NON_COMMERCIAL.search(licence):
                notes.append(f'music: skipped {mood}/{path.name}: its licence ({licence}) does not allow monetized use')
                continue
            credit = ''
            if row and ATTRIBUTION.search(licence) and not NO_ATTRIBUTION.search(licence):
                who = f' by {row["author"]}' if row.get('author') else ''
                where = f' {row["url"]}' if row.get('url') else ''
                credit = f'Music: "{path.stem}"{who} ({licence}){where}'
            tags = _tags(WORD.findall(path.stem.casefold()))
            tracks.append({'key': f'user:{mood}/{path.name}', 'path': path, 'mood': mood, 'tags': tags,
                           'fp': _fingerprint(path), 'licence': licence or 'own pack (see assets/licences.csv)',
                           'credit': credit, 'listed': bool(row)})
        return tracks, notes

    # ----- picking -------------------------------------------------------------------------------------------------

    def _taken(self, used: dict, own_run: str = '') -> tuple[set, set, set]:
        """Keys, fingerprints and sha256s nobody may pick: used, claimed, bad, and reservations still alive.
        own_run's reservations are left out: a resumed run may pick its own tracks again."""
        keys, prints, hashes = set(), set(), set()
        limit = self.clock() - RESERVE_DAYS * 86400
        for key, record in used.get('tracks', {}).items():
            if not isinstance(record, dict):
                keys.add(key)
                continue
            status = str(record.get('status') or 'used')
            if status == 'reserved' and (record.get('run_id') == own_run and own_run
                                         or _number(record.get('reserved_at')) < limit):
                continue
            keys.add(key)
            if record.get('fp'):
                prints.add(record['fp'])
            if record.get('sha256'):
                hashes.add(record['sha256'])
        return keys, prints, hashes

    def _recent_palettes(self, used: dict) -> set:
        done = sorted((record for record in used.get('tracks', {}).values()
                       if isinstance(record, dict) and record.get('status') == 'used'),
                      key=lambda record: _number(record.get('used_at')), reverse=True)
        runs, palettes = [], set()
        for record in done:
            if record.get('run_id') not in runs:
                if len(runs) == RECENT_VIDEOS:
                    break
                runs.append(record.get('run_id'))
            palettes.update(record.get('palette') or [])
        return palettes

    def pick(self, plan, run_id: str, *, title: str = '', kind: str = 'long', prepare: bool = True,
             sources: Iterable[str] | None = None) -> dict:
        """Choose and reserve one track per cue; see the module docstring for the result. Never raises for missing
        or corrupt files: the worst case is synthesized beds and a report line saying why."""
        run_id = str(run_id or '').strip()
        if not run_id:
            raise ValueError('pick needs a run_id')
        cues = cues_from_plan(plan)
        order = [name for name in (sources or _env_order()) if name in SOURCES]
        explainer_bank = os.environ.get('MUSIC_BANK_EXPLAINER', '1').strip() != '0'
        report: list[str] = []
        minimum = MIN_SECONDS.get(kind, MIN_SECONDS['long'])
        beds, problem = self.index()
        if problem:
            report.append(problem)
        rows = self.licence_rows()
        try:
            with self._locked():
                used, problem = self.load_used()
                if problem:
                    report.append(problem)
                chosen = self._choose(cues, used, beds, rows, order, explainer_bank, minimum, run_id, report)
                if used is not None:
                    self._reserve(used, run_id, chosen, title, kind)
        except Busy as error:
            report.append(f'{error}: only synthesized beds this time')
            chosen = self._choose(cues, None, beds, rows, order, explainer_bank, minimum, run_id, report)
        if prepare:
            for attempt in range(4):  # A file FFmpeg cannot read is marked bad and its cue picked again.
                broken = [cue for cue in chosen if cue['source'] != 'synth' and not self._prepare(cue)]
                if not broken:
                    break
                report.extend(f'music: {cue["key"]} could not be converted; picked again' for cue in broken)
                tries = order if attempt < 3 else []  # The last try settles for synthesized beds.
                briefs = [cue['brief'] for cue in broken]
                try:
                    with self._locked():
                        used, _ = self.load_used()
                        if used is None:
                            raise Busy('music used-list unreadable')
                        for cue in broken:
                            used['tracks'][cue['key']] = {'status': 'bad', 'source': cue['source'],
                                                          'file': str(cue['path']), 'at': _stamp(self.clock())}
                        retry = self._choose(briefs, used, beds, rows, tries, explainer_bank, minimum, run_id,
                                             report, avoid={cue['key'] for cue in chosen})
                        self._reserve(used, run_id, retry, title, kind, replace=False)
                except Busy:
                    retry = self._choose(briefs, None, beds, rows, tries, explainer_bank, minimum, run_id, report)
                swap = dict(zip((id(cue) for cue in broken), retry))
                chosen = [swap.get(id(cue), cue) for cue in chosen]
            for cue in chosen:
                if cue['source'] == 'synth':
                    cue['mix_path'] = cue['path']
        else:
            for cue in chosen:
                cue['mix_path'] = cue['path']
        if any(cue['mood'] in FEAR_MOODS for cue in chosen):
            report.extend(self.report(beds=beds))
        others = sorted({cue['mood'] for cue in chosen if cue['mood'] in RELATED and cue['mood'] not in FEAR_MOODS
                         and (explainer_bank or cue['mood'] not in EXPLAINER_MOODS)})
        if others:
            report.extend(self.report(beds=beds, moods=others))
        if any(cue['source'] == 'synth' for cue in chosen) and any(
                cue['mood'] in FEAR_MOODS for cue in chosen if cue['source'] == 'synth'):
            report.append('music: no unused bank or user track for '
                          + ', '.join(sorted({cue['mood'] for cue in chosen if cue['source'] == 'synth'}))
                          + ': fell back to synthesized beds (these may repeat)')
        result_cues = [{key: value for key, value in cue.items() if key != 'brief'} for cue in chosen]
        return {'run_id': run_id, 'cues': result_cues, 'description': self.description(result_cues),
                'report': list(dict.fromkeys(report))}

    def _choose(self, cues, used, beds, rows, order, explainer_bank, minimum, run_id, report, avoid=()) -> list:
        if used is not None:
            keys, prints, hashes = self._taken(used, run_id)
            recent = self._recent_palettes(used)
        else:
            keys, prints, hashes, recent = set(), set(), set(), set()
        taken = set(avoid)
        user_cache: dict = {}
        out = []
        for position, cue in enumerate(cues):
            # No readable used-list: synth only. The old explainer moods: synth only when switched off.
            allowed = [] if used is None or (cue['mood'] in EXPLAINER_MOODS and not explainer_bank) else order
            chain = (cue['mood'], *RELATED.get(cue['mood'], ()))
            blocked = keys | taken
            found = None
            for mood in chain:
                for source in allowed:
                    if source == 'user':
                        if mood not in user_cache:
                            user_cache[mood], notes = self.user_tracks(mood, rows)
                            report.extend(notes)
                        gone = prints | {other['fp'] for other in out if other.get('fp')}
                        candidates = [track for track in user_cache[mood]
                                      if track['fp'] and track['key'] not in blocked and track['fp'] not in gone]
                        found = self._best_user(cue, candidates, run_id)
                    else:
                        here = {other['sha256'] for other in out if other.get('sha256')}
                        candidates = [bed for bed in beds
                                      if bed['mood'] == mood and bed['status'] not in UNAVAILABLE
                                      and f'bank:{bed["id"]}' not in blocked
                                      and not (bed['sha256'] and (bed['sha256'] in hashes or bed['sha256'] in here))
                                      and (bed['duration'] >= minimum)
                                      and bed['path'].is_file()]
                        found = self._best_bed(cue, candidates, recent)
                    if found:
                        found['borrowed'] = mood != cue['mood']
                        break
                if found:
                    break
            if not found:
                found = self._synth(cue, run_id, position, out)
            found.update({'cue': cue['cue'], 'chapters': cue['chapters'], 'mood': cue['mood'], 'brief': cue})
            if found['source'] != 'synth':
                taken.add(found['key'])
            out.append(found)
        return out

    def _best_user(self, cue, tracks, run_id) -> dict | None:
        if not tracks:
            return None
        # Ties (most files have no tag words) rotate by run_id, the same way every time for one run.
        spin = zlib.crc32(run_id.encode('utf-8'))
        ranked = sorted(enumerate(tracks), key=lambda item: (-score(cue['want'], item[1]['tags']),
                                                             (item[0] - spin) % len(tracks)))
        track = ranked[0][1]
        return {'source': 'user', 'key': track['key'], 'path': track['path'], 'loop_point': None,
                'duration': None, 'licence': track['licence'], 'credit': track['credit'], 'fp': track['fp'],
                'sha256': '', 'palette': sorted(track['tags']['palette']),
                'score': score(cue['want'], track['tags']), 'listed': track['listed']}

    def _best_bed(self, cue, beds, recent) -> dict | None:
        if not beds:
            return None

        def rank(bed):
            fresh = 0 if bed['tags']['palette'] and not (bed['tags']['palette'] & recent) else 1
            return (-score(cue['want'], bed['tags']), -bed['clap'], fresh, bed['id'])

        bed = min(beds, key=rank)
        return {'source': 'bank', 'key': f'bank:{bed["id"]}', 'path': bed['path'], 'loop_point': bed['loop_point'],
                'duration': bed['duration'], 'licence': bed['licence'], 'credit': '', 'fp': '',
                'sha256': bed['sha256'], 'palette': sorted(bed['tags']['palette']),
                'score': score(cue['want'], bed['tags']), 'lufs': bed['lufs'], 'dark': bed['dark']}

    def _synth(self, cue, run_id, position, out) -> dict:
        """A synthesized bed: the mood's own (sounds.synth_beds makes one for every family mood), else its
        SYNTH_MOOD stand-in, else a related mood's, else (a fear mood) dread."""
        chain = [cue['mood'], SYNTH_MOOD.get(cue['mood']), *RELATED.get(cue['mood'], ())]
        if cue['mood'] in FEAR_MOODS:
            chain.append('dread')
        files, mood = [], cue['mood']
        for mood in dict.fromkeys(name for name in chain if name):
            try:
                files = list(self.synth(mood))
            except Exception:  # noqa: BLE001  (a synth failure must not stop the run; the caller still gets a dict)
                files = []
            if files:
                break
        path = None
        if files:
            # Different cues of one video get different variants while any are left.
            start = zlib.crc32(f'{run_id}:{cue["cue"]}'.encode('utf-8')) % len(files)
            used_here = {str(other['path']) for other in out}
            rotation = files[start:] + files[:start]
            path = next((item for item in rotation if str(item) not in used_here), rotation[0])
        return {'source': 'synth', 'key': f'synth:{path.name}' if path else 'synth:none', 'path': path,
                'loop_point': None, 'duration': None, 'licence': SYNTH_LICENCE, 'credit': '', 'fp': '',
                'sha256': '', 'palette': [], 'score': 0.0, 'borrowed': mood != cue['mood']}

    def _prepare(self, cue) -> bool:
        if cue['path'] is None:
            return False
        folder = self.cache / ('bank' if cue['source'] == 'bank' else Path('music') / cue['path'].parent.name)
        try:
            ready = self.convert(Path(cue['path']), folder)
        except Exception:  # noqa: BLE001
            ready = None
        cue['mix_path'] = ready
        return ready is not None

    def _reserve(self, used, run_id, chosen, title, kind, replace: bool = True) -> None:
        tracks = used.setdefault('tracks', {})
        for key in [key for key, record in tracks.items() if replace and isinstance(record, dict)
                    and record.get('status') == 'reserved' and record.get('run_id') == run_id]:
            del tracks[key]  # A re-pick for one run replaces that run's earlier reservations.
        now = self.clock()
        for cue in chosen:
            if cue['source'] == 'synth':
                continue
            tracks[cue['key']] = {'status': 'reserved', 'run_id': run_id, 'source': cue['source'],
                                  'mood': cue['mood'], 'cue': cue['cue'], 'file': str(cue['path']),
                                  'fp': cue.get('fp', ''), 'sha256': cue.get('sha256', ''),
                                  'palette': cue.get('palette', []), 'title': title, 'kind': kind,
                                  'reserved_at': now, 'reserved': _stamp(now)}
        used['version'] = VERSION
        self._write_used(used)

    # ----- lifecycle -----------------------------------------------------------------------------------------------

    def _update(self, change: Callable[[dict], int]) -> int:
        with self._locked():
            used, problem = self.load_used()
            if used is None:
                raise RuntimeError(problem)
            count = change(used)
            if count:
                self._write_used(used)
            return count

    def commit(self, run_id: str, *, title: str = '', video_id: str = '') -> int:
        """The video rendered: its reserved tracks become used for ever. Returns how many."""
        def change(used):
            now, count = self.clock(), 0
            for record in used['tracks'].values():
                if isinstance(record, dict) and record.get('run_id') == run_id and record.get('status') == 'reserved':
                    record.update({'status': 'used', 'used_at': now, 'used': _stamp(now)})
                    record.update({key: value for key, value in (('title', title), ('video_id', video_id)) if value})
                    count += 1
            return count
        return self._update(change)

    def release(self, run_id: str) -> int:
        """The run failed or was cancelled: its reservations are dropped. Used tracks stay used."""
        def change(used):
            keys = [key for key, record in used['tracks'].items()
                    if isinstance(record, dict) and record.get('run_id') == run_id
                    and record.get('status') == 'reserved']
            for key in keys:
                del used['tracks'][key]
            return len(keys)
        return self._update(change)

    def mark_claimed(self, key: str, note: str = '') -> int:
        """Content ID (or the owner) flagged this track: it is never picked again. key is 'bank:<id>',
        'user:<mood>/<file>' or a file path."""
        def change(used):
            found = key
            if key not in used['tracks']:
                for name, record in used['tracks'].items():
                    if isinstance(record, dict) and str(record.get('file')) == str(key):
                        found = name
                        break
            record = used['tracks'].setdefault(found, {})
            if not isinstance(record, dict):
                record = used['tracks'][found] = {}
            record.update({'status': 'claimed', 'claimed': _stamp(self.clock()), 'note': note})
            return 1
        return self._update(change)

    def stock(self, *, beds: list | None = None, kind: str = 'long') -> dict:
        """Unused, playable bank beds per mood (reservations count as taken): every fear mood, and every other
        mood the bank has beds for."""
        if beds is None:
            beds, _ = self.index()
        used, _ = self.load_used()
        keys, _, hashes = self._taken(used) if used is not None else (set(), set(), set())
        minimum = MIN_SECONDS.get(kind, MIN_SECONDS['long'])
        counts = {mood: 0 for mood in FEAR_MOODS}
        for bed in beds:
            if (bed['status'] in UNAVAILABLE or f'bank:{bed["id"]}' in keys
                    or (bed['sha256'] and bed['sha256'] in hashes) or bed['duration'] < minimum):
                continue
            counts[bed['mood']] = counts.get(bed['mood'], 0) + 1
        return counts

    def report(self, *, beds: list | None = None, moods: Iterable[str] | None = None) -> list[str]:
        """A 'music bank low' line when any of moods (default: the fear moods the builder makes) has fewer than
        LOW_STOCK unused beds (a non-fear mood: fewer than LOW_STOCK_OTHER)."""
        counts = self.stock(beds=beds)
        wanted = BANK_FEAR_MOODS if moods is None else tuple(moods)
        low = [f'{mood} {counts.get(mood, 0)}' for mood in wanted
               if counts.get(mood, 0) < (LOW_STOCK if mood in FEAR_MOODS else LOW_STOCK_OTHER)]
        want = ', '.join(dict.fromkeys(f'{LOW_STOCK}+ each fear mood' if mood in FEAR_MOODS
                                       else f'{LOW_STOCK_OTHER}+ each other mood' for mood in wanted))
        return [f'music bank low ({", ".join(low)} unused, want {want}): run the bank builder'] if low else []

    @staticmethod
    def description(cues: list[dict]) -> str:
        """The description line(s): a credit for each user track whose licence asks for one, and one line when any
        cue is original music made here (bank or synth). YouTube Audio Library 'no attribution' tracks add nothing."""
        lines = [cue['credit'] for cue in cues if cue.get('credit')]
        if any(cue['source'] in ('bank', 'synth') and cue.get('path') for cue in cues):
            lines.append(GENERATED_LINE)
        return '\n'.join(dict.fromkeys(lines))


class _Locked:
    """The in-process lock and the cross-process lock file, together."""

    def __init__(self, bank: MusicBank):
        self.file = _FileLock(bank.lock_path)

    def __enter__(self):
        _local.acquire()
        try:
            self.file.__enter__()
        except BaseException:
            _local.release()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.file.__exit__(*exc)
        finally:
            _local.release()
        return False


def _env_order() -> list[str]:
    raw = os.environ.get('MUSIC_SOURCE_ORDER', '')
    order = [part.strip().casefold() for part in raw.split(',') if part.strip()]
    return [name for name in order if name in SOURCES] or list(SOURCES)


# ----- module-level shortcuts on the project's real folders ------------------------------------------------------------

_default: MusicBank | None = None


def _bank() -> MusicBank:
    global _default
    if _default is None:
        _default = MusicBank()
    return _default


def for_app(output_root=None) -> MusicBank | None:
    """The music bank for an AutopilotService (its music_bank hook): the shared bank when output_root is the app's
    own outputs folder (or not given), None for any other folder (a test's), so only the real app reserves and
    uses tracks. MUSIC_BANK=0 switches the bank off: the beds sounds.py makes play, as before."""
    if os.environ.get('MUSIC_BANK', '1').strip() == '0':
        return None
    if output_root is not None:
        try:
            if Path(output_root).resolve() != (ROOT / 'outputs').resolve():
                return None
        except OSError:
            return None
    return _bank()


def pick(plan, run_id: str, *, title: str = '', kind: str = 'long', prepare: bool = True,
         sources: Iterable[str] | None = None) -> dict:
    return _bank().pick(plan, run_id, title=title, kind=kind, prepare=prepare, sources=sources)


def commit(run_id: str, *, title: str = '', video_id: str = '') -> int:
    return _bank().commit(run_id, title=title, video_id=video_id)


def release(run_id: str) -> int:
    return _bank().release(run_id)


def mark_claimed(key: str, note: str = '') -> int:
    return _bank().mark_claimed(key, note)


def stock(kind: str = 'long') -> dict:
    return _bank().stock(kind=kind)


def report() -> list[str]:
    return _bank().report()


if __name__ == '__main__':
    counts = stock()
    print('unused bank beds: ' + ', '.join(f'{mood} {count}' for mood, count in counts.items()))
    for line in report():
        print(line)
