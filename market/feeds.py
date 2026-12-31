"""Free Wikipedia feeds for the market brain: what readers look up today, and round anniversaries ahead.

Titles only. Feed items never become video candidates here: the brain uses them only to flag timing on an idea
that already passed the TopicBank gate (same canonical title), or adds them through bank.add() so they wait for
check() like every other idea.

Every request carries the generic User-Agent below and nothing else about the user: WIKI_CONTACT and .env are
never read here. fetch is injectable, fetch(url, headers) -> (status, body[, retry_after]) as in topicbank, so
tests use no network. Answers are cached 24 hours in feeds.json (a failed answer for 1 hour, so a dead feed is
not asked again on every tick). Standard library only; any failure gives an empty answer, never an exception.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import html
import json
import logging
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from market.scan import path_lock, read_json, write_json

log = logging.getLogger(__name__)

USER_AGENT = 'yt_shorts-market/1.0 (local desktop app)'
FEED_ROOT = 'https://en.wikipedia.org/api/rest_v1/feed/'
CACHE_HOURS = 24
FAILED_HOURS = 1
MOSTREAD_KEEP_DAYS = 21           # the brain's "in the news" window
ROUND_YEARS = (50, 75, 100, 125, 150)
MIN_ANNIVERSARY_YEARS = 75        # anniversaries only for cases at least this old (design section 2)
AHEAD_DAYS = (14, 30)             # the two onthisday calls a day
WINDOW = (10, 40)                 # an anniversary counts when it falls this many days ahead
TITLE_CHARS = 120
SKIP_PREFIXES = ('Special:', 'Main Page', 'Wikipedia:', 'Portal:', 'File:', 'Category:', 'Help:', 'Talk:')


def _now() -> datetime:
    return datetime.now(timezone.utc)


def http_fetch(url: str, headers: dict, timeout: float = 15) -> tuple[int, bytes]:
    """GET a public feed: (status, body). An HTTP error gives its status and no body; no network raises OSError."""
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(5_000_000)
    except urllib.error.HTTPError as exc:
        return exc.code, b''


def _headers() -> dict:
    return {'User-Agent': USER_AGENT, 'Accept': 'application/json'}


def canonical(title) -> str:
    """A title for matching: underscores as spaces, spacing and case ignored."""
    return ' '.join(str(title or '').replace('_', ' ').split()).casefold()


def _title(page) -> str:
    """The readable article title of a feed page ('Mary Celeste', not 'Mary_Celeste'); '' when unusable."""
    if not isinstance(page, dict):
        return ''
    namespace = page.get('namespace')
    if isinstance(namespace, dict) and namespace.get('id') not in (0, None):
        return ''
    titles = page.get('titles') if isinstance(page.get('titles'), dict) else {}
    for value in (titles.get('normalized'), page.get('normalizedtitle'), titles.get('canonical'), page.get('title')):
        if isinstance(value, str) and value.strip():
            text = ' '.join(html.unescape(value).replace('_', ' ').split())[:TITLE_CHARS]
            return '' if text.startswith(SKIP_PREFIXES) else text
    return ''


class FeedCache:
    """feeds.json: {mostread: {YYYY-MM-DD: {at, titles}}, onthisday: {MM-DD: {at, items}},
    anniversary: {YYYY-MM-DD: [[title, year], ...]}} -- titles and years only. path=None keeps it in memory."""

    def __init__(self, path: Path | None, clock=None):
        self.path = Path(path) if path is not None else None
        self.clock = clock or _now
        self.lock = path_lock(self.path) if self.path is not None else path_lock(Path(f'<memory-{id(self)}>'))
        self._memory: dict = {}

    def now(self) -> datetime:
        moment = self.clock()
        return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)

    def load(self) -> dict:
        data = read_json(self.path, 'Wikipedia feed cache') if self.path is not None else self._memory
        return {name: dict(data.get(name)) if isinstance(data.get(name), dict) else {}
                for name in ('mostread', 'onthisday', 'anniversary')}

    def save(self, data: dict) -> None:
        today = self.now().date()
        keep = (today - timedelta(days=MOSTREAD_KEEP_DAYS)).isoformat()
        data['mostread'] = {day: entry for day, entry in data['mostread'].items() if str(day) >= keep}
        data['onthisday'] = {key: entry for key, entry in data['onthisday'].items() if self.fresh(entry)}
        data['anniversary'] = {day: rows for day, rows in data['anniversary'].items() if str(day) >= today.isoformat()}
        if self.path is None:
            self._memory = json.loads(json.dumps(data))
        else:
            write_json(self.path, {'version': 1, **data}, 'Wikipedia feed cache')

    def fresh(self, entry) -> bool:
        if not isinstance(entry, dict):
            return False
        try:
            at = datetime.fromisoformat(str(entry.get('at')))
        except ValueError:
            return False
        at = at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at
        hours = FAILED_HOURS if entry.get('failed') else CACHE_HOURS
        return timedelta(0) <= self.now() - at <= timedelta(hours=hours)


def _get(url: str, fetch) -> dict | None:
    """One feed request with the generic User-Agent; the JSON object, or None on any failure."""
    try:
        status, body, *_ = (fetch or http_fetch)(url, _headers())
    except Exception as exc:  # noqa: BLE001 - a feed must never break the brain
        log.info('Wikipedia feed unreachable (%s).', type(exc).__name__)
        return None
    if status != 200:
        log.info('Wikipedia feed answered status %s.', status)
        return None
    try:
        data = json.loads(body)
    except (ValueError, TypeError, UnicodeDecodeError):
        log.info('Wikipedia feed answer was unreadable.')
        return None
    return data if isinstance(data, dict) else None


def mostread(day: date, fetch=None, *, cache: FeedCache | None = None) -> list[str]:
    """Titles of the most-read English Wikipedia articles in the featured feed published for `day` (Wikipedia
    lists the previous day's readers there). Titles only, readable form, in rank order; [] on failure."""
    key = day.isoformat()
    cache = cache or FeedCache(None)
    with cache.lock:
        data = cache.load()
        entry = data['mostread'].get(key)
        if isinstance(entry, dict) and (cache.fresh(entry) or (entry.get('titles') and day < cache.now().date()
                                                               - timedelta(days=1))):
            return [str(title) for title in entry.get('titles') or []]
        answer = _get(f'{FEED_ROOT}featured/{day:%Y/%m/%d}', fetch)
        titles = []
        articles = ((answer or {}).get('mostread') or {}).get('articles') if answer else None
        for page in articles if isinstance(articles, list) else []:
            title = _title(page)
            if title and title not in titles:
                titles.append(title)
        record = {'at': cache.now().isoformat(timespec='seconds'), 'titles': titles}
        if answer is None:
            record['failed'] = True
        data['mostread'][key] = record
        cache.save(data)
        return titles


def recent_mostread(today: date, days: int = MOSTREAD_KEEP_DAYS, *, cache: FeedCache) -> set[str]:
    """Canonical titles seen in cached mostread lists of the last `days` days. No network."""
    start = (today - timedelta(days=days)).isoformat()
    with cache.lock:
        data = cache.load()
    return {canonical(title) for day, entry in data['mostread'].items()
            if start <= str(day) <= today.isoformat() and isinstance(entry, dict)
            for title in entry.get('titles') or []}


def onthisday(month: int, day: int, fetch=None, *, cache: FeedCache | None = None) -> list[tuple[str, int]]:
    """(title, year) for every article linked from Wikipedia's "on this day" events of that date; [] on failure.
    Births and deaths are not asked for: death anniversaries are not a reason to make a video."""
    key = f'{month:02d}-{day:02d}'
    cache = cache or FeedCache(None)
    with cache.lock:
        data = cache.load()
        entry = data['onthisday'].get(key)
        if cache.fresh(entry):
            return [(str(title), int(year)) for title, year in entry.get('items') or []]
        answer = _get(f'{FEED_ROOT}onthisday/events/{month:02d}/{day:02d}', fetch)
        items: list[tuple[str, int]] = []
        events = (answer or {}).get('events') if answer else None
        for event in events if isinstance(events, list) else []:
            if not isinstance(event, dict):
                continue
            year = event.get('year')
            if isinstance(year, bool) or not isinstance(year, int) or year <= 0:
                continue
            for page in event.get('pages') or []:
                title = _title(page)
                if title and (title, year) not in items:
                    items.append((title, year))
        record = {'at': cache.now().isoformat(timespec='seconds'), 'items': [list(item) for item in items]}
        if answer is None:
            record['failed'] = True
        data['onthisday'][key] = record
        cache.save(data)
        return items


def anniversary_hits(bank_titles: set[str], today: date, fetch=None, *,
                     cache: FeedCache | None = None) -> dict[str, tuple[int, date]]:
    """Bank titles with a round anniversary (75/100/125/150 years) 10-40 days ahead: title -> (years, date).

    Two calls a day at most: onthisday(today + 14) and onthisday(today + 30), each cached. The round ones are
    remembered in feeds.json until their date passes, so a date seen 30 days ahead still counts on later days.
    Keys are the bank's own spelling of the title."""
    cache = cache or FeedCache(None)
    for ahead in AHEAD_DAYS:
        target = today + timedelta(days=ahead)
        items = onthisday(target.month, target.day, fetch, cache=cache)
        rounds = sorted({(title, year) for title, year in items
                         if target.year - year in ROUND_YEARS and target.year - year >= MIN_ANNIVERSARY_YEARS})
        with cache.lock:
            data = cache.load()
            known = {tuple(row) for row in data['anniversary'].get(target.isoformat()) or [] if len(row) == 2}
            merged = sorted(known | set(rounds))
            if merged != sorted(known) or (merged and target.isoformat() not in data['anniversary']):
                data['anniversary'][target.isoformat()] = [list(row) for row in merged]
                cache.save(data)
    wanted = {canonical(title): title for title in bank_titles or () if canonical(title)}
    with cache.lock:
        data = cache.load()
    hits: dict[str, tuple[int, date]] = {}
    for day, rows in sorted(data['anniversary'].items()):
        try:
            when = date.fromisoformat(str(day))
        except ValueError:
            continue
        if not WINDOW[0] <= (when - today).days <= WINDOW[1]:
            continue
        for row in rows or []:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                continue
            title, year = row
            match = wanted.get(canonical(title))
            if match and match not in hits and isinstance(year, int):
                hits[match] = (when.year - year, when)
    return hits
