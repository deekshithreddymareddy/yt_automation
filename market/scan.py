"""YouTube "gap" scores for one topic: is there long-form demand, room for a small channel, and how crowded is it.

One check costs 1 search.list + 1 videos.list + 1 channels.list (about 102 units at the old costing). The
youtube object is anything with get(endpoint, **params) -> dict: discover.YouTube, or market.quota.MeteredYouTube
around it so the market caps hold. Errors from it (DiscoveryError, BudgetError) are raised to the caller unchanged.

gap_scores() is pure and turns the public numbers into five values only: demand_yt, room, crowd (0-1), saturated
and fad (bool). GapCache stores just those five plus checked_at, rounded, for at most 30 days (YouTube API policy
III.E.4): no views, no channel names or ids, no video ids. Nothing here is ever shown as a number or sent to Claude.
Standard library only. The API key never passes through this module.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import threading
import time

log = logging.getLogger(__name__)

YT_CACHE_DAYS = 7
KEEP_DAYS = 30
LONG_S, SHORT_S = 480, 180          # long: 8 minutes or more; short: 3 minutes or less
SMALL_SUBS = 100_000                # a "small" channel has fewer subscribers than this
WIN_VIEWS = 50_000                  # ... and a "small win" is a video of it with this many views
WIN_AGE_DAYS = 7                    # ... that is at least this old
MEGA_SUBS = 1_000_000               # crowd: share of the top 20 from channels this big
HIT_VIEWS = 10_000                  # saturation: uploads of the last 90 days with this many views
RECENT_DAYS = 90
SATURATED_UPLOADS, SATURATED_HIT_RATE = 25, 0.15
SATURATION_MIN_AGE = 14             # an upload younger than this has had no time to reach HIT_VIEWS: not a miss
FAD_LONG_MEDIAN, FAD_SHORTS_SHARE, FAD_SHORT_RATIO = 5_000, 0.65, 3
TOP_N = 20
MIN_LONG_ROWS = 2                   # fewer long results than this in the top 20: long median counts as 0
# YouTube changed what a view is on 2026-08-27 (counted on play). When enough of the top 20's long videos are
# newer than that, the medians use only those, so old and new view counts are not mixed. Only the top 20 count:
# young, low-ranked uploads further down say nothing about what ranks for the topic.
VIEW_CHANGE = '2026-08-27'
VIEW_CHANGE_ROWS = 10
SEARCH_DAYS = 730
QUERY_CHARS = 80
TITLES_KEPT, TITLE_CHARS = 5, 120     # competitor titles kept per check, so the writer does not copy them
VIDEO_ID = re.compile(r'[A-Za-z0-9_-]{11}')
CHANNEL_ID = re.compile(r'UC[A-Za-z0-9_-]{22}')
_DURATION = re.compile(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?')


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(moment: datetime) -> datetime:
    """An aware UTC datetime; a naive one is taken as UTC already."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _when(value) -> datetime | None:
    """A datetime from a datetime or an ISO 8601 text (YouTube's '...Z' form too); None when unreadable."""
    if isinstance(value, datetime):
        return _utc(value)
    if isinstance(value, str) and value.strip():
        try:
            return _utc(datetime.fromisoformat(value.strip().replace('Z', '+00:00')))
        except ValueError:
            return None
    return None


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _int(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def parse_duration(text) -> int:
    """YouTube's ISO 8601 duration (PT1H2M3S, P1DT2H) in seconds; 0 when unknown (same rule as discover)."""
    match = _DURATION.fullmatch(text or '') if isinstance(text, str) else None
    if not match:
        return 0
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


# --------------------------------------------------------------------------- query
def topic_query(idea: dict) -> str:
    """The YouTube search words for an idea: its Wikipedia title with spaces, else its topic; 80 characters at
    most. A trailing Wikipedia disambiguation such as ' (aircraft)' is dropped: viewers do not type it."""
    idea = idea if isinstance(idea, dict) else {}
    for name in ('wiki_title', 'wikipedia', 'topic'):
        value = idea.get(name)
        if not isinstance(value, str):
            continue
        text = value
        if '/wiki/' in text:
            text = text.split('/wiki/', 1)[1].split('#')[0].split('?')[0]
        text = ' '.join(text.replace('_', ' ').split())
        if name != 'topic':
            text = re.sub(r'\s*\([^()]*\)$', '', text).strip() or text
        if text:
            if len(text) > QUERY_CHARS:
                cut = text.rfind(' ', 0, QUERY_CHARS + 1)
                text = text[:cut if cut >= QUERY_CHARS // 2 else QUERY_CHARS].rstrip()
            return text
    return ''


def cache_key(query: str) -> str:
    """The GapCache key for a search: case and spacing do not matter."""
    return ' '.join(str(query or '').casefold().split())[:QUERY_CHARS]


# --------------------------------------------------------------------------- scores
def _rows(videos: list[dict], now: datetime) -> list[dict]:
    rows = []
    for video in videos or []:
        if not isinstance(video, dict):
            continue
        published = _when(video.get('published'))
        age = (now - published).total_seconds() / 86400 if published else None
        rows.append({'views': _int(video.get('views')) or 0, 'published': published,
                     'age': None if age is None else max(age, 0.0),
                     'duration': _int(video.get('duration_s')) or 0,
                     'channel': video.get('channel_id') if isinstance(video.get('channel_id'), str) else None})
    return rows


def _median(values: list[int]) -> float:
    return float(statistics.median(values)) if values else 0.0


def gap_scores(videos: list[dict], subs: dict[str, int | None], now: datetime) -> dict:
    """Five gap values from one search's results. Pure: no I/O, no clock.

    videos: [{views, published, duration_s, channel_id}] in relevance order (published: datetime or ISO text).
    subs: channel_id -> subscriber count, or None when hidden. A hidden or unknown count is neither "mega" nor
    "small". Max views is never used: one viral Short from a giant channel says nothing about a new channel.

    demand_yt = clamp((log10(long_median) - 3) / 2): long median 1k -> 0, 100k -> 1. long_median is the median
        views of the long (8 min+) results in the top 20 (0 with fewer than 2 of them). When 10 or more of the
        top 20's long results are newer than VIEW_CHANGE, the medians use only results that new.
    room      = clamp(small_wins / 5): videos (not Shorts) 7+ days old from channels under 100k subscribers with
        50k+ views. A viral Short says nothing about room for a long video.
    crowd     = share of the top 20 from channels with 1M+ subscribers.
    saturated = 25+ uploads aged 14-90 days, under 15% of them with 10k+ views (the Flannan pattern). Uploads
        younger than 14 days have not had time to reach 10k, so a topic in the news is not called saturated.
    fad       = long_median < 5,000 and (shorts_share >= 0.65 or short_median >= 3 x long_median). The second
        clause needs a real long median (2+ long results): missing long-form evidence is not a Shorts fad.
    """
    now = _utc(now)
    subs = subs if isinstance(subs, dict) else {}
    rows = _rows(videos, now)
    top = rows[:TOP_N]

    def size(row):
        value = subs.get(row['channel']) if row['channel'] else None
        return _int(value)

    change = _utc(datetime.fromisoformat(VIEW_CHANGE))
    longs_all = [row for row in rows if row['duration'] >= LONG_S]
    shorts_all = [row for row in rows if 0 < row['duration'] <= SHORT_S]
    fresh_longs = [row for row in top if row['duration'] >= LONG_S and row['published']
                   and row['published'] >= change]
    if len(fresh_longs) >= VIEW_CHANGE_ROWS:
        long_pool = fresh_longs
        short_pool = [row for row in shorts_all if row['published'] and row['published'] >= change]
    else:
        long_pool = [row for row in top if row['duration'] >= LONG_S]
        short_pool = shorts_all
    long_known = len(long_pool) >= MIN_LONG_ROWS
    long_median = _median([row['views'] for row in long_pool]) if long_known else 0.0
    short_median = _median([row['views'] for row in short_pool])

    demand = clamp((math.log10(long_median) - 3) / 2) if long_median > 0 else 0.0
    wins = 0
    for row in rows:
        count = size(row)
        if (row['age'] is not None and row['age'] >= WIN_AGE_DAYS and count is not None and count < SMALL_SUBS
                and row['views'] >= WIN_VIEWS and not 0 < row['duration'] <= SHORT_S):
            wins += 1
    room = clamp(wins / 5)
    mega = sum(1 for row in top if (size(row) or 0) >= MEGA_SUBS)
    crowd = mega / len(top) if top else 0.0

    recent = [row for row in rows if row['age'] is not None and SATURATION_MIN_AGE <= row['age'] <= RECENT_DAYS]
    hits = sum(1 for row in recent if row['views'] >= HIT_VIEWS)
    saturated = len(recent) >= SATURATED_UPLOADS and hits / len(recent) < SATURATED_HIT_RATE

    shorts_share = len(shorts_all) / len(rows) if rows else 0.0
    fad = bool(rows) and long_median < FAD_LONG_MEDIAN and (
        shorts_share >= FAD_SHORTS_SHARE
        or (long_known and short_median > 0 and short_median >= FAD_SHORT_RATIO * long_median))
    return {'demand_yt': demand, 'room': room, 'crowd': crowd, 'saturated': bool(saturated), 'fad': bool(fad)}


# --------------------------------------------------------------------------- YouTube
def _chunks(items: list, size: int = 50):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def yt_gap(youtube, query: str, now: datetime, *, titles: list | None = None) -> dict:
    """Search YouTube for one topic and return gap_scores(). Three calls: search.list (relevance, last 730 days,
    50 results, US, English), videos.list and channels.list (50 ids per call). Errors are raised unchanged, so a
    failed or refused check is never cached as a weak topic. titles: a list that receives the titles (text only)
    of the first TITLES_KEPT long videos in relevance order, which the script writer is told not to copy."""
    now = _utc(now)
    query = ' '.join(str(query or '').split())[:QUERY_CHARS]
    if not query:
        raise ValueError('empty query')
    since = (now - timedelta(days=SEARCH_DAYS)).strftime('%Y-%m-%dT%H:%M:%SZ')
    found = youtube.get('search', part='snippet', q=query, type='video', order='relevance', publishedAfter=since,
                        maxResults=50, regionCode='US', relevanceLanguage='en')
    ids = []
    for item in (found.get('items') if isinstance(found, dict) else None) or []:
        video_id = ((item.get('id') or {}) if isinstance(item, dict) else {}).get('videoId')
        if isinstance(video_id, str) and VIDEO_ID.fullmatch(video_id):
            ids.append(video_id)
    ids = list(dict.fromkeys(ids))
    if not ids:
        return gap_scores([], {}, now)

    facts, names = {}, {}
    for chunk in _chunks(ids):
        data = youtube.get('videos', part='snippet,statistics,contentDetails', id=','.join(chunk), maxResults=50)
        for item in (data.get('items') if isinstance(data, dict) else None) or []:
            if not isinstance(item, dict) or item.get('id') not in chunk:
                continue
            snippet, counts = item.get('snippet') or {}, item.get('statistics') or {}
            channel = snippet.get('channelId')
            names[item['id']] = snippet.get('title')
            facts[item['id']] = {
                'views': _int(counts.get('viewCount')) or 0, 'published': snippet.get('publishedAt'),
                'duration_s': parse_duration((item.get('contentDetails') or {}).get('duration')),
                'channel_id': channel if isinstance(channel, str) and CHANNEL_ID.fullmatch(channel) else None}
    videos = [facts[video_id] for video_id in ids if video_id in facts]  # keep relevance order
    if titles is not None:
        titles.extend(clean_titles(names.get(video_id) for video_id in ids
                                   if video_id in facts and facts[video_id]['duration_s'] >= LONG_S))

    channels = list(dict.fromkeys(video['channel_id'] for video in videos if video['channel_id']))
    subs: dict[str, int | None] = {}
    for chunk in _chunks(channels):
        data = youtube.get('channels', part='statistics', id=','.join(chunk), maxResults=50)
        for item in (data.get('items') if isinstance(data, dict) else None) or []:
            if not isinstance(item, dict) or item.get('id') not in chunk:
                continue
            stats = item.get('statistics') or {}
            subs[item['id']] = None if stats.get('hiddenSubscriberCount') else _int(stats.get('subscriberCount'))
    return gap_scores(videos, subs, now)


def clean_titles(values) -> list[str]:
    """At most TITLES_KEPT distinct titles as plain text (HTML entities undone, one line, 120 characters)."""
    kept, seen = [], set()
    for value in values:
        if not isinstance(value, str):
            continue
        text = ' '.join(html.unescape(value).split())[:TITLE_CHARS].strip()
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            kept.append(text)
        if len(kept) >= TITLES_KEPT:
            break
    return kept


# --------------------------------------------------------------------------- storage
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def path_lock(path: Path) -> threading.RLock:
    """One lock per file across every instance in this process."""
    key = os.path.normcase(os.path.abspath(str(path)))
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def read_json(path: Path, what: str) -> dict:
    """A JSON object from disk; {} when missing. An unreadable file is renamed to .bad and counts as empty."""
    try:
        text = Path(path).read_text(encoding='utf-8')
    except FileNotFoundError:
        return {}
    except OSError as exc:
        log.warning('Could not read the %s (%s); starting empty.', what, type(exc).__name__)
        return {}
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError('not an object')
        return data
    except (ValueError, UnicodeDecodeError):
        try:
            os.replace(path, Path(path).with_name(Path(path).name + '.bad'))
            log.warning('The %s was unreadable; it was renamed to %s.bad and starts empty.', what, Path(path).name)
        except OSError:
            log.warning('The %s was unreadable; it starts empty.', what)
        return {}


def write_json(path: Path, data: dict, what: str) -> bool:
    """Atomic write (temp file in the same folder, then os.replace). False, with a safe log line, on failure."""
    path = Path(path)
    text = json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
        try:
            with os.fdopen(handle, 'w', encoding='utf-8') as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            for attempt in range(5):  # Windows: a virus scanner may hold the old file for a moment.
                try:
                    os.replace(temp, path)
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
        log.warning('Could not save the %s (%s).', what, type(exc).__name__)
        return False
    return True


class GapCache:
    """ytcache.json: the five gap values per search, for 7 days of use and 30 days of keeping at most."""

    ALLOWED = {'demand_yt', 'room', 'crowd', 'saturated', 'fad', 'checked_at'}
    FRACTIONS = ('demand_yt', 'room', 'crowd')
    FLAGS = ('saturated', 'fad')

    def __init__(self, path: Path, clock=None):
        self.path = Path(path)
        self.clock = clock or _now
        self.lock = path_lock(self.path)

    def _now(self) -> datetime:
        return _utc(self.clock())

    @classmethod
    def clean(cls, scores) -> dict | None:
        """Only ALLOWED keys: fractions clamped to 0-1 and rounded to 2 places, flags as bools, checked_at as
        ISO text. None when a fraction is missing or not a number."""
        if not isinstance(scores, dict):
            return None
        entry = {}
        for name in cls.FRACTIONS:
            value = scores.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return None
            entry[name] = round(clamp(float(value)), 2)
        for name in cls.FLAGS:
            entry[name] = scores.get(name) is True
        checked = _when(scores.get('checked_at'))
        if checked is not None:
            entry['checked_at'] = checked.isoformat(timespec='seconds')
        return entry

    def _load(self) -> dict:
        """The stored entries, already purged of anything older than KEEP_DAYS or not in ALLOWED."""
        raw = read_json(self.path, 'YouTube gap cache')
        entries = raw.get('entries') if isinstance(raw.get('entries'), dict) else {}
        now, kept = self._now(), {}
        for key, value in entries.items():
            entry = self.clean(value)
            checked = _when(entry.get('checked_at')) if entry else None
            if checked is None or (now - checked).total_seconds() > KEEP_DAYS * 86400:
                continue
            kept[cache_key(key)] = entry
        if len(kept) != len(entries) or set(raw) - {'entries', 'version'}:
            self._save(kept)
        return kept

    def _save(self, entries: dict) -> None:
        write_json(self.path, {'version': 1, 'entries': entries}, 'YouTube gap cache')

    def get(self, key: str, max_days: float = YT_CACHE_DAYS) -> dict | None:
        """The stored values for a search no older than max_days, or None."""
        with self.lock:
            entry = self._load().get(cache_key(key))
        if not entry:
            return None
        age = (self._now() - _when(entry['checked_at'])).total_seconds()
        return dict(entry) if age <= max_days * 86400 else None

    def put(self, key: str, scores: dict) -> None:
        """Store a search's values (stamped now); every key not in ALLOWED is dropped, floats rounded to 2 dp."""
        entry = self.clean({**(scores if isinstance(scores, dict) else {}), 'checked_at': self._now()})
        key = cache_key(key)
        if entry is None or not key:
            return
        with self.lock:
            entries = self._load()
            entries[key] = entry
            self._save(entries)

    def purge(self) -> int:
        """Drop entries older than KEEP_DAYS (also done on every load); how many were dropped."""
        with self.lock:
            raw = read_json(self.path, 'YouTube gap cache')
            before = len(raw.get('entries') or {}) if isinstance(raw.get('entries'), dict) else 0
            return max(0, before - len(self._load()))


def checked_gap(youtube, query: str, now: datetime, cache: GapCache, *, max_days: float = YT_CACHE_DAYS,
                refresh: bool = False, titles: 'TitleCache | None' = None) -> dict | None:
    """Cached values when fresh enough (0 calls); else, with a youtube client, a new yt_gap() stored in the cache.
    None when there is no fresh entry and no client. YouTube errors are raised and nothing is stored.
    titles: a TitleCache that keeps the new check's competitor titles (text only, 30 days at most)."""
    if not refresh:
        hit = cache.get(query, max_days)
        if hit is not None:
            return hit
    if youtube is None:
        return None
    found: list[str] = []
    scores = yt_gap(youtube, query, now, titles=found)
    cache.put(query, scores)
    if titles is not None:
        titles.put(query, {'titles': found})
    stored = cache.get(query, max_days)
    return stored if stored is not None else GapCache.clean({**scores, 'checked_at': _utc(now)})


class TitleCache(GapCache):
    """titles.json: the titles of up to 5 long videos a gap check found for a search, as plain text (no video or
    channel ids, no channel names, no numbers), so the script writer can be told not to copy them. Same keeping
    rules as GapCache: used for 7 days, deleted after 30 (YouTube API policy III.E.4)."""

    ALLOWED = {'titles', 'checked_at'}

    @classmethod
    def clean(cls, scores) -> dict | None:
        if not isinstance(scores, dict) or not isinstance(scores.get('titles'), list):
            return None
        entry = {'titles': clean_titles(scores['titles'])}
        checked = _when(scores.get('checked_at'))
        if checked is not None:
            entry['checked_at'] = checked.isoformat(timespec='seconds')
        return entry

    def titles(self, key: str, max_days: float = KEEP_DAYS) -> list[str]:
        """The kept titles for a search no older than max_days ([] when none)."""
        entry = self.get(key, max_days)
        return list(entry['titles']) if entry else []
