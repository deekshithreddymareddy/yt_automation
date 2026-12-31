"""YouTube quota and Claude dollar ledger for the market brain, counted per Pacific day.

YouTube resets its free 10,000 units a day at midnight Pacific time. The .venv has no tzdata
(zoneinfo.ZoneInfo('America/Los_Angeles') fails), so Pacific and Eastern wall time come from the
hand-written US daylight-saving rule below (since 2007: second Sunday of March to first Sunday of
November, switching at 02:00 local time).

Ledger keeps, per Pacific day, the units and searches the market spent, whether YouTube said the
quota is used up, and the estimated Claude dollars per run. MeteredYouTube wraps any object with
get(endpoint, **params) -> dict (such as discover.YouTube) and refuses calls over the market caps
or the all-module ceiling before any network traffic. Standard library only. No key is ever stored,
logged or put in a message: only units, counts, endpoint names, run ids and dollar amounts.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time

from discover import DiscoveryError

log = logging.getLogger(__name__)

# Old costing (the probe was really billed 100 units per search). If the per-method search bucket is ever
# confirmed in the Cloud console, set SEARCH_COST = 1 (and raise brain.YT_CHECKS_PER_DAY).
SEARCH_COST = 100
MARKET_UNITS_PER_DAY = 1200
MARKET_SEARCHES_PER_DAY = 10
# The brain refuses a call when market + other modules today + request would pass this (YouTube gives 10,000).
GLOBAL_CEILING = 9000
KEEP_DAYS = 14
# A corrupt ledger file restarts the day empty but assumes the global ceiling is already half used: the other
# modules' units today count as at least this much (it is a floor, not an extra amount on top of them).
ASSUMED_AFTER_CORRUPT = GLOBAL_CEILING // 2
FILE_LOCK_SECONDS = 10.0   # how long a write waits for another process (the command line) holding the ledger
SEO_SEARCH_LIMIT_DEFAULT = 50
VERSION = 1
QUOTA_WORDS = ('quota is used up', 'quotaexceeded', 'dailylimitexceeded')

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


# --------------------------------------------------------------------------- time
def _utc(moment: datetime) -> datetime:
    """An aware UTC datetime; a naive one is taken as UTC already."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _nth_sunday(year: int, month: int, n: int) -> int:
    first = date(year, month, 1).weekday()  # Monday = 0 ... Sunday = 6
    return 1 + (6 - first) % 7 + 7 * (n - 1)


def _dst(moment_utc: datetime, start_hour_utc: int, end_hour_utc: int) -> bool:
    moment = _utc(moment_utc)
    year = moment.year
    start = datetime(year, 3, _nth_sunday(year, 3, 2), start_hour_utc, tzinfo=timezone.utc)
    end = datetime(year, 11, _nth_sunday(year, 11, 1), end_hour_utc, tzinfo=timezone.utc)
    return start <= moment < end


def us_dst(moment_utc: datetime) -> bool:
    """True while US Pacific daylight time is on: 2nd Sun Mar 10:00 UTC up to 1st Sun Nov 09:00 UTC."""
    return _dst(moment_utc, 10, 9)


def pacific(moment_utc: datetime) -> datetime:
    """Naive Pacific wall time (UTC-7 in daylight time, else UTC-8)."""
    moment = _utc(moment_utc)
    return (moment + timedelta(hours=-7 if us_dst(moment) else -8)).replace(tzinfo=None)


def pacific_date(moment_utc: datetime) -> str:
    """The Pacific calendar day, 'YYYY-MM-DD': the day YouTube counts quota in."""
    return pacific(moment_utc).date().isoformat()


def eastern(moment_utc: datetime) -> datetime:
    """Naive US Eastern wall time (UTC-4 from 2nd Sun Mar 07:00 UTC to 1st Sun Nov 06:00 UTC, else UTC-5)."""
    moment = _utc(moment_utc)
    return (moment + timedelta(hours=-4 if _dst(moment, 7, 6) else -5)).replace(tzinfo=None)


def ist(moment_utc: datetime) -> datetime:
    """Naive India Standard Time wall time (UTC+5:30, no daylight time)."""
    return (_utc(moment_utc) + timedelta(hours=5, minutes=30)).replace(tzinfo=None)


def seo_worst_case(environ=None) -> int:
    """Units SEO Studio may spend today at most: its SEO_YOUTUBE_DAILY_SEARCH_LIMIT searches (as seo/providers reads it)."""
    environ = os.environ if environ is None else environ
    try:
        limit = int(environ.get('SEO_YOUTUBE_DAILY_SEARCH_LIMIT', str(SEO_SEARCH_LIMIT_DEFAULT)))
    except (TypeError, ValueError):
        limit = SEO_SEARCH_LIMIT_DEFAULT
    return max(1, min(100, limit)) * SEARCH_COST


# --------------------------------------------------------------------------- errors
class BudgetError(DiscoveryError):
    """A YouTube call the market refused before sending it (cap, ceiling or quota used up). Never has a key."""

    def __init__(self, message: str, status: int = 429):
        super().__init__(message, status)


# --------------------------------------------------------------------------- ledger
def _path_lock(path: Path) -> threading.RLock:
    """One lock per ledger file, shared by every Ledger on it, so two instances never lose each other's writes."""
    key = os.path.normcase(str(path))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = threading.RLock()
        return lock


@contextmanager
def _file_lock(path: Path, timeout: float = FILE_LOCK_SECONDS):
    """An exclusive lock on '<ledger>.lock' shared by every process (the app and the command line), so a
    read-check-charge-write is never interleaved with another process's. Yields False when it timed out."""
    lock_path = path.with_name(path.name + '.lock')
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path, 'a+b')
    except OSError:
        yield False
        return
    locked = False
    try:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt  # noqa: PLC0415 - Windows only
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl  # noqa: PLC0415 - POSIX only
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
        yield locked
    finally:
        if locked:
            try:
                if os.name == 'nt':
                    import msvcrt  # noqa: PLC0415
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl  # noqa: PLC0415
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def _int(value, default: int = 0) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(0, number)


def _clean_day(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    methods = raw.get('by_method') if isinstance(raw.get('by_method'), dict) else {}
    return {'units': _int(raw.get('units')), 'searches': _int(raw.get('searches')),
            'by_method': {str(name)[:40]: _int(units) for name, units in methods.items()},
            'exhausted': raw.get('exhausted') is True, 'assumed': _int(raw.get('assumed'))}


def _empty() -> dict:
    return {'version': VERSION, 'days': {}, 'dollars': {}}


class Ledger:
    """Units, searches and dollars per Pacific day in one JSON file. Thread-safe; writes are atomic."""

    def __init__(self, path: Path, clock=None, others=None):
        self.path = Path(path)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        # others(date: str) -> int: units spent (or possibly spent) today by non-market modules.
        self.others = others
        self.lock = _path_lock(self.path)
        self._data = _empty()
        self._seen = None  # (file id, mtime_ns, size) of the file as last read or written.
        self._pending_assumed = False
        with self.lock:
            self._sync()

    # ----- file
    def _stat(self):
        try:
            info = self.path.stat()
        except OSError:
            return None
        # os.replace makes a new file each write, so the file id changes even when the clock tick does not.
        return info.st_ino, info.st_mtime_ns, info.st_size

    def _sync(self) -> None:
        """Read the file again when another writer (or a restart) changed it since we last saw it."""
        seen = self._stat()
        if seen == self._seen:
            return
        self._seen = seen
        if seen is None:
            return
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict) or not isinstance(raw.get('days', {}), dict):
                raise ValueError('not a ledger')
        except (OSError, ValueError, UnicodeDecodeError):
            self._corrupt()
            return
        data = _empty()
        for day, record in (raw.get('days') or {}).items():
            try:
                date.fromisoformat(str(day))
            except ValueError:
                continue
            data['days'][str(day)] = _clean_day(record)
        dollars = raw.get('dollars') if isinstance(raw.get('dollars'), dict) else {}
        for run_id, entry in dollars.items():
            if not isinstance(entry, dict):
                continue
            try:
                usd = float(entry.get('usd'))
                date.fromisoformat(str(entry.get('date')))
            except (TypeError, ValueError):
                continue
            if math.isfinite(usd) and usd >= 0:
                data['dollars'][str(run_id)[:64]] = {'usd': round(usd, 4), 'date': str(entry['date'])}
        self._data = data

    def _corrupt(self) -> None:
        bad = self.path.with_name(self.path.name + '.bad')
        try:
            os.replace(self.path, bad)
            log.warning('The market ledger was unreadable; it was renamed to %s and today starts empty.', bad.name)
        except OSError:
            log.warning('The market ledger was unreadable and could not be renamed; today starts empty.')
        self._data = _empty()
        self._seen = self._stat()
        self._pending_assumed = True

    def _save(self) -> None:
        self._prune()
        text = json.dumps(self._data, indent=1, sort_keys=True)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle, temp = tempfile.mkstemp(prefix=self.path.name + '.', suffix='.tmp', dir=str(self.path.parent))
            try:
                with os.fdopen(handle, 'w', encoding='utf-8') as file:
                    file.write(text)
                    file.flush()
                    os.fsync(file.fileno())
                for attempt in range(5):  # Windows: a virus scanner may hold the old file for a moment.
                    try:
                        os.replace(temp, self.path)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.05)
            except BaseException:
                try:
                    os.unlink(temp)
                except OSError:
                    pass
                raise
        except OSError as exc:
            # Keep counting in memory; the next successful write stores it.
            log.warning('Could not save the market ledger (%s); counts are kept in memory.', type(exc).__name__)
            return
        self._seen = self._stat()

    def _prune(self) -> None:
        cutoff = (date.fromisoformat(self._date()) - timedelta(days=KEEP_DAYS - 1)).isoformat()
        self._data['days'] = {day: record for day, record in self._data['days'].items() if day >= cutoff}
        self._data['dollars'] = {run_id: entry for run_id, entry in self._data['dollars'].items()
                                 if entry['date'] >= cutoff}

    # ----- helpers
    def _date(self) -> str:
        return pacific_date(self.clock())

    def _day(self, create: bool = False) -> dict:
        today = self._date()
        record = self._data['days'].get(today)
        if record is None:
            record = _clean_day({})
            if create:
                self._data['days'][today] = record
        if self._pending_assumed:
            record['assumed'] = max(record['assumed'], ASSUMED_AFTER_CORRUPT)
            self._data['days'][today] = record
            self._pending_assumed = False
        return record

    def _others(self, day: str) -> int:
        if self.others is None:
            return 0
        try:
            return _int(self.others(day))
        except Exception as exc:  # Unknown use elsewhere: assume half the ceiling is gone, never zero.
            log.warning('Could not count the other modules\' YouTube units (%s); assuming %d.',
                        type(exc).__name__, ASSUMED_AFTER_CORRUPT)
            return ASSUMED_AFTER_CORRUPT

    # ----- public
    def today(self) -> dict:
        day = self._date()
        others = self._others(day)  # Outside the lock: it may take another module's lock.
        with self.lock:
            self._sync()
            record = self._day()
            others = max(others, record['assumed'])
            return {'date': day, 'units': record['units'], 'searches': record['searches'],
                    'by_method': dict(record['by_method']), 'exhausted': record['exhausted'],
                    'others': others,
                    'all_modules': record['units'] + others,
                    'limit_units': MARKET_UNITS_PER_DAY, 'limit_searches': MARKET_SEARCHES_PER_DAY,
                    'ceiling': GLOBAL_CEILING,
                    'dollars_day': self._dollars(1), 'dollars_week': self._dollars(7)}

    @staticmethod
    def _why(record: dict, others: int, units: int, search: bool) -> str:
        if record['exhausted']:
            return 'The YouTube quota is used up for today. It resets at midnight Pacific time.'
        if record['units'] + units > MARKET_UNITS_PER_DAY:
            return f'The market brain used its {MARKET_UNITS_PER_DAY:,} YouTube units for today.'
        if search and record['searches'] + 1 > MARKET_SEARCHES_PER_DAY:
            return f'The market brain used its {MARKET_SEARCHES_PER_DAY} YouTube searches for today.'
        if record['units'] + max(others, record['assumed']) + units > GLOBAL_CEILING:
            return 'All app modules together are close to the YouTube daily quota; skipped for today.'
        return ''

    def refusal(self, units: int, search: bool) -> str:
        """'' when a call of this many units may go out now, else a plain reason (no numbers from YouTube).
        Only a look: MeteredYouTube uses reserve(), which checks and charges in one step."""
        units = _int(units)
        others = self._others(self._date())  # Outside the lock: it may take another module's lock.
        with self.lock:
            self._sync()
            return self._why(self._day(), others, units, search)

    def reserve(self, endpoint: str, units: int) -> str:
        """Check the caps and charge the call in ONE step (under this process's lock and the ledger's file lock,
        re-reading the file first), so two threads or two processes can never both pass the last unit.
        '' when charged, else the reason it was refused (nothing charged)."""
        units = _int(units)
        name = str(endpoint)[:40]
        search = name == 'search'
        others = self._others(self._date())  # Outside the lock: it may take another module's lock.
        with self.lock, _file_lock(self.path) as locked:
            if not locked:
                return 'The market ledger is busy in another window; YouTube was not asked this time.'
            self._sync()
            record = self._day()
            why = self._why(record, others, units, search)
            if why:
                return why
            self._charge(name, units)
            return ''

    def allow(self, units: int, search: bool) -> bool:
        return not self.refusal(units, search)

    def _charge(self, name: str, units: int) -> None:
        record = self._day(create=True)
        record['units'] += units
        record['searches'] += name == 'search'
        record['by_method'][name] = record['by_method'].get(name, 0) + units
        self._save()

    def spend(self, endpoint: str, units: int) -> None:
        units = _int(units)
        name = str(endpoint)[:40]
        with self.lock, _file_lock(self.path):   # counted even if the file lock timed out: never undercount
            self._sync()
            self._charge(name, units)

    def exhausted(self) -> bool:
        with self.lock:
            self._sync()
            return self._day()['exhausted']

    def mark_exhausted(self) -> None:
        with self.lock, _file_lock(self.path):
            self._sync()
            record = self._day(create=True)
            if not record['exhausted']:
                record['exhausted'] = True
                self._save()

    def add_dollars(self, run_id: str, usd: float) -> None:
        """Store a run's estimated Claude cost. Idempotent per run_id: a repeat replaces the amount, never adds."""
        run_id = str(run_id or '').strip()[:64]
        if not run_id:
            raise ValueError('add_dollars needs a run id.')
        try:
            usd = float(usd)
        except (TypeError, ValueError):
            raise ValueError('add_dollars needs a dollar amount.') from None
        if not math.isfinite(usd) or usd < 0:
            raise ValueError('add_dollars needs a dollar amount of 0 or more.')
        with self.lock, _file_lock(self.path):
            self._sync()
            self._day()  # Applies a pending corrupt-file assumption to today.
            entry = self._data['dollars'].get(run_id)
            first = entry['date'] if entry else self._date()
            new = {'usd': round(usd, 4), 'date': first}
            if entry != new:
                self._data['dollars'][run_id] = new
                self._save()

    def _dollars(self, days: int) -> float:
        days = max(1, int(days))
        cutoff = (date.fromisoformat(self._date()) - timedelta(days=days - 1)).isoformat()
        return round(sum(entry['usd'] for entry in self._data['dollars'].values() if entry['date'] >= cutoff), 4)

    def dollars(self, days: int = 1) -> float:
        """Estimated Claude dollars of the last `days` Pacific days, today included."""
        with self.lock:
            self._sync()
            return self._dollars(days)


# --------------------------------------------------------------------------- metered client
class MeteredYouTube:
    """discover.YouTube behind the market ledger. The inner client (and its key) is never exposed."""

    def __init__(self, inner, ledger: Ledger):
        self._inner = inner
        self.ledger = ledger
        self.units = 0
        self.searches = 0

    def __repr__(self) -> str:
        return f'MeteredYouTube(units={self.units}, searches={self.searches})'

    def get(self, endpoint: str, **params) -> dict:
        search = endpoint == 'search'
        cost = SEARCH_COST if search else 1
        # Google bills attempts, so the call is charged before it goes out: checked and charged in one step.
        why = self.ledger.reserve(endpoint, cost)
        if why:
            raise BudgetError(why)
        self.units += cost
        self.searches += search
        try:
            return self._inner.get(endpoint, **params)
        except DiscoveryError as exc:
            text = str(exc).lower()
            if any(word in text for word in QUOTA_WORDS):
                self.ledger.mark_exhausted()
            raise
