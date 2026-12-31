"""The channel's own results: find its uploads, link them to runs, keep view snapshots, and turn them into rewards.

Everything here is the owner's own public channel, read with the YouTube Data API through the market's metered
client (``youtube_factory() -> MeteredYouTube | None``). It costs:

  resolve()  1 unit, once ever (channels.list forHandle / id / forUsername, part=contentDetails)
  uploads()  1 unit for the uploads playlist + 1 unit per 50 videos for videos.list

own.json keeps only the channel id and uploads playlist id (no channel name, handle or title) and one row per
linked video: {video_id, run_id, n, kind, genre, pillar, minutes, angle, series, thumb, idea_id, decision_id,
posted_at, snaps{d1..d28}, retention, promo, growth, bucket, views_r}. No video titles are stored.

Retention of YouTube numbers: each raw view snapshot is dropped 30 days after it was fetched (RAW_DAYS). When a
snapshot its day-7 views depend on goes, the row keeps only a bucket of its view reward (flop / ok / hit / big,
stored as the bucket midpoint); when day 7 and day 28 are both known the row keeps their ratio rounded to 0.1
(``growth``). The channel's typical day-7 views per kind (``base``: a median of the channel's own videos, rounded
to 2 significant figures, no per-video numbers) is kept as an aggregate so new videos are still compared with the
channel, not the prior, after a posting break. Typed retention is owner data and is kept.

Day-7 views: the d7 snapshot, or, when no fetch landed in its window (the app was closed those days), an estimate
between the nearest snapshots before and after day 7 (the later one at most 21 days old).

Reward per video (section 5 of the plan):
  r_views = clamp(log2(views_d7 / base(kind)), -2, 2)    base = prior until 3 videos of a kind, then their median
  r_ret   = clamp((intro_pct - 60) / 15, -2, 2)          long videos with typed retention only
  R       = 0.7 r_views + 0.3 r_ret, or r_views alone
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import threading
import urllib.parse

log = logging.getLogger(__name__)

VIDEO_URL = re.compile(r'(?:v=|youtu\.be/|shorts/)?([A-Za-z0-9_-]{11})')
HANDLE = re.compile(r'@?[A-Za-z0-9._-]{3,30}')
CHANNEL_ID = re.compile(r'UC[A-Za-z0-9_-]{22}')
PLAYLIST_ID = re.compile(r'[A-Za-z0-9_-]{10,64}')
RUN_ID = re.compile(r'[0-9a-f]{32}')
VIDEO_ID = re.compile(r'[A-Za-z0-9_-]{11}')
USERNAME = re.compile(r'[A-Za-z0-9._-]{1,40}')
YOUTUBE_HOSTS = {'youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com', 'youtu.be',
                 'www.youtu.be', 'youtube-nocookie.com', 'www.youtube-nocookie.com'}

PRIOR_D7 = {'long': 110, 'shorts': 1100}
RATIO = {'long': 1.6, 'shorts': 1.2}
RAW_DAYS = 30
UPLOAD_DAYS = 35            # uploads younger than this get a view fetch (day 28 plus a week of slack)
MIN_BASE = 3                # videos of a kind before the channel median replaces the prior
AUTO_LINK, ASK_LINK = 0.8, 0.6
SHORT_MAX_S = 180           # a video this long or shorter is a Short
PROMO_TIMES = 3.0
BATCH = 50                  # ids per videos.list call (the API maximum)
MAX_ROWS = 500
KINDS = ('long', 'shorts')
# Snapshot day -> the video ages (days) whose fetch counts for it; the fetch nearest the day wins.
SNAP_WINDOWS = (('d1', 1, 0.0, 2.0), ('d3', 3, 2.0, 5.0), ('d7', 7, 5.0, 10.5), ('d14', 14, 10.5, 21.0),
                ('d28', 28, 21.0, UPLOAD_DAYS))
D7_ESTIMATE_MAX_AGE = 21.0  # a day-7 estimate needs a snapshot after day 7 taken no later than this
# Bucket of the view reward kept after the raw numbers expire: (name, lower bound, midpoint), highest first.
BUCKETS = (('big', 1.5, 1.8), ('hit', 0.6, 0.9), ('ok', -0.5, 0.0), ('flop', -math.inf, -1.2))
WIN_BONUS, LOSE_PENALTY = 0.5, -0.25
META_KEYS = ('genre', 'pillar', 'minutes', 'angle', 'series', 'thumb', 'idea_id', 'decision_id', 'posted_at',
             'retention')


class OwnError(Exception):
    """A problem the page can show as is. Never contains a key (DiscoveryError text is already key-free)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def parse_time(text) -> datetime | None:
    if isinstance(text, datetime):
        moment = text
    else:
        try:
            moment = datetime.fromisoformat(str(text).replace('Z', '+00:00'))
        except (TypeError, ValueError):
            return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec='seconds')


def iso_seconds(text: str) -> int:
    """YouTube's ISO 8601 duration (PT1H2M3S) in seconds; 0 when unknown."""
    match = re.fullmatch(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?', text or '')
    if not match:
        return 0
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def count(value) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _host(url: str) -> tuple[str, urllib.parse.SplitResult] | None:
    text = url.strip()
    if '://' not in text:
        text = 'https://' + text
    try:
        parts = urllib.parse.urlsplit(text)
        host = (parts.hostname or '').lower()
    except ValueError:
        return None
    return host, parts


def video_id(url) -> str | None:
    """The 11-character id from a bare id, youtu.be/<id>, youtube.com/watch?v=<id>, /shorts/<id>, /live/<id> or
    /embed/<id>; None for anything else (other sites, junk, ids of the wrong length)."""
    if not isinstance(url, str):
        return None
    text = url.strip()
    if VIDEO_ID.fullmatch(text):
        return text
    if len(text) > 300 or not text:
        return None
    found = _host(text)
    if found is None or found[0] not in YOUTUBE_HOSTS:
        return None
    host, parts = found
    path = parts.path.strip('/').split('/')
    if host.endswith('youtu.be'):
        candidate = path[0] if path else ''
    elif path and path[0] == 'watch':
        candidate = (urllib.parse.parse_qs(parts.query).get('v') or [''])[0]
    elif len(path) >= 2 and path[0] in ('shorts', 'live', 'embed', 'v'):
        candidate = path[1]
    else:
        return None
    match = VIDEO_URL.fullmatch(candidate)
    return match.group(1) if match else None


def channel_query(handle_or_url) -> dict:
    """The channels.list filter for a pasted channel link, @handle or UC id:
    {'id': UC...} | {'forHandle': '@name'} | {'forUsername': name}. Raises OwnError for anything else."""
    text = handle_or_url.strip() if isinstance(handle_or_url, str) else ''
    problem = OwnError('Paste your public channel link (youtube.com/@yourname) or @handle.')
    if not text or len(text) > 200:
        raise problem
    if CHANNEL_ID.fullmatch(text):
        return {'id': text}
    if HANDLE.fullmatch(text) and ('@' in text or '.' not in text):
        return {'forHandle': '@' + text.lstrip('@')}
    found = _host(text)
    if found is None or found[0] not in YOUTUBE_HOSTS or found[0].endswith('youtu.be'):
        raise problem
    path = [urllib.parse.unquote(part) for part in found[1].path.strip('/').split('/') if part]
    if path and path[0].startswith('@') and HANDLE.fullmatch(path[0]):
        return {'forHandle': path[0]}
    if len(path) >= 2 and path[0] == 'channel' and CHANNEL_ID.fullmatch(path[1]):
        return {'id': path[1]}
    if len(path) >= 2 and path[0] == 'user' and USERNAME.fullmatch(path[1]):
        return {'forUsername': path[1]}
    raise problem


def kind_of(item: dict) -> str:
    return 'long' if item.get('kind') == 'long' else 'shorts'


def bucket_of(value: float) -> tuple[str, float]:
    for name, low, middle in BUCKETS:
        if value >= low:
            return name, middle
    return BUCKETS[-1][0], BUCKETS[-1][2]


def _similar(a: str, b: str) -> float:
    """topicbank.similar (token cosine) when importable, else seo.nlp.similarity: the same measure."""
    try:
        from topicbank import similar
    except Exception:  # noqa: BLE001 - topicbank is edited elsewhere; the plain measure is identical
        from seo.nlp import similarity as similar
    try:
        return float(similar(a, b))
    except Exception:  # noqa: BLE001
        return 0.0


def _intro(retention) -> float | None:
    value = retention.get('intro') if isinstance(retention, dict) else retention
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
        return None
    return float(value)


class OwnChannel:
    """own.json: the channel's ids, the linked uploads and their snapshots. Thread-safe; writes are atomic."""

    def __init__(self, path: Path, youtube_factory, clock=None):
        self.file = Path(path)
        self.youtube_factory = youtube_factory
        self.clock = clock or utc_now
        self.lock = threading.RLock()
        self.data = self._load()

    # ---------------------------------------------------------------- storage
    def _empty(self) -> dict:
        return {'version': 1, 'channel': {}, 'rows': [], 'extra': [], 'base': {}}

    def _load(self) -> dict:
        with self.lock:
            try:
                raw = json.loads(self.file.read_text(encoding='utf-8'))
            except FileNotFoundError:
                return self._empty()
            except (OSError, ValueError, UnicodeDecodeError):
                self._set_aside()
                return self._empty()
            if not isinstance(raw, dict) or not isinstance(raw.get('rows', []), list):
                self._set_aside()
                return self._empty()
            data = self._empty()
            channel = raw.get('channel') if isinstance(raw.get('channel'), dict) else {}
            if CHANNEL_ID.fullmatch(str(channel.get('channel_id', ''))) and \
                    PLAYLIST_ID.fullmatch(str(channel.get('uploads', ''))):
                data['channel'] = {'channel_id': channel['channel_id'], 'uploads': channel['uploads']}
            data['rows'] = [row for row in raw.get('rows', []) if isinstance(row, dict)
                            and VIDEO_ID.fullmatch(str(row.get('video_id', ''))) and row.get('kind') in KINDS]
            data['extra'] = [entry for entry in raw.get('extra', []) if isinstance(entry, dict)
                             and isinstance(entry.get('key'), list) and isinstance(entry.get('r'), (int, float))]
            bases = raw.get('base') if isinstance(raw.get('base'), dict) else {}
            for kind in KINDS:
                entry = bases.get(kind) if isinstance(bases.get(kind), dict) else {}
                median, n = count(entry.get('median')), count(entry.get('n'))
                if median and n and n >= MIN_BASE:
                    data['base'][kind] = {'median': median, 'n': n}
            self.data = data
            if self._bucketize(data):
                self._save(data)
            return data

    def _set_aside(self) -> None:
        try:
            os.replace(self.file, self.file.with_suffix(self.file.suffix + '.bad'))
            log.warning('own.json was unreadable; it was renamed to own.json.bad and a new one started.')
        except OSError:
            pass

    def _save(self, data: dict | None = None) -> None:
        data = self.data if data is None else data
        data['rows'] = data['rows'][-MAX_ROWS:]
        data['extra'] = data['extra'][-4 * MAX_ROWS:]
        self.file.parent.mkdir(parents=True, exist_ok=True)
        handle, temp = tempfile.mkstemp(prefix='.own-', suffix='.tmp', dir=self.file.parent)
        try:
            with os.fdopen(handle, 'w', encoding='utf-8') as out:
                json.dump(data, out, ensure_ascii=False, indent=1)
            os.replace(temp, self.file)
        except BaseException:
            try:
                os.unlink(temp)
            except OSError:
                pass
            raise

    def channel(self) -> dict:
        with self.lock:
            return dict(self.data['channel'])

    def rows(self) -> list[dict]:
        with self.lock:
            return json.loads(json.dumps(self.data['rows']))

    def row(self, video_id: str) -> dict | None:
        with self.lock:
            return next((row for row in self.data['rows'] if row['video_id'] == video_id), None)

    # ---------------------------------------------------------------- YouTube
    def _youtube(self):
        youtube = self.youtube_factory() if self.youtube_factory else None
        if youtube is None:
            raise OwnError('Reading your channel needs the YouTube API key (YOUTUBE_API_KEY in .env).', 503)
        return youtube

    def _get(self, youtube, endpoint: str, **params) -> dict:
        from discover import DiscoveryError  # read-only import; BudgetError is a DiscoveryError too
        try:
            data = youtube.get(endpoint, **params)
        except DiscoveryError as exc:
            raise OwnError(str(exc), getattr(exc, 'status', 502) or 502) from None
        if not isinstance(data, dict):
            raise OwnError('YouTube returned an unexpected response. Try again.', 502)
        return data

    def resolve(self, handle_or_url: str) -> dict:
        """Find the channel from a public link or @handle (1 unit) and keep only its UC id and uploads id."""
        query = channel_query(handle_or_url)
        data = self._get(self._youtube(), 'channels', part='contentDetails', maxResults=1, **query)
        items = data.get('items') or []
        item = items[0] if items and isinstance(items[0], dict) else {}
        channel_id = item.get('id')
        uploads = ((item.get('contentDetails') or {}).get('relatedPlaylists') or {}).get('uploads')
        if not isinstance(channel_id, str) or not CHANNEL_ID.fullmatch(channel_id) or \
                not isinstance(uploads, str) or not PLAYLIST_ID.fullmatch(uploads):
            raise OwnError('No YouTube channel was found for that link or handle.', 404)
        with self.lock:
            self.data['channel'] = {'channel_id': channel_id, 'uploads': uploads}
            self._save()
        return {'channel_id': channel_id, 'uploads': uploads}

    def uploads(self) -> list[dict]:
        """The channel's uploads of the last UPLOAD_DAYS days with views, newest first:
        [{video_id, title, published, views, duration_s, kind}]. One playlistItems call (1 unit) plus one
        videos.list call per 50 ids (linked videos still inside the window are fetched even when the playlist
        page no longer lists them). Linked videos get their view snapshot. [] when no channel is set."""
        with self.lock:
            uploads_id = self.data['channel'].get('uploads')
        if not uploads_id:
            return []
        youtube = self._youtube()
        now = self.clock()
        cutoff = now - timedelta(days=UPLOAD_DAYS)
        listing = self._get(youtube, 'playlistItems', part='snippet,contentDetails', playlistId=uploads_id,
                            maxResults=BATCH)
        order: list[str] = []
        for item in listing.get('items') or []:
            if not isinstance(item, dict):
                continue
            details, snippet = item.get('contentDetails') or {}, item.get('snippet') or {}
            vid = details.get('videoId') or (snippet.get('resourceId') or {}).get('videoId')
            published = parse_time(details.get('videoPublishedAt') or snippet.get('publishedAt'))
            if isinstance(vid, str) and VIDEO_ID.fullmatch(vid) and published and published >= cutoff \
                    and vid not in order:
                order.append(vid)
        with self.lock:
            for row in self.data['rows']:
                posted = parse_time(row.get('posted_at'))
                if row['video_id'] not in order and posted and posted >= cutoff:
                    order.append(row['video_id'])
        found: dict[str, dict] = {}
        for start in range(0, len(order), BATCH):
            chunk = order[start:start + BATCH]
            data = self._get(youtube, 'videos', part='statistics,snippet,contentDetails', id=','.join(chunk),
                             maxResults=BATCH)
            for item in data.get('items') or []:
                if not isinstance(item, dict) or item.get('id') not in chunk:
                    continue
                snippet = item.get('snippet') or {}
                published = parse_time(snippet.get('publishedAt'))
                views = count((item.get('statistics') or {}).get('viewCount'))
                if published is None or views is None:
                    continue
                seconds = iso_seconds((item.get('contentDetails') or {}).get('duration', ''))
                found[item['id']] = {
                    'video_id': item['id'], 'title': str(snippet.get('title') or '')[:200],
                    'published': stamp(published), 'views': views, 'duration_s': seconds,
                    'kind': '' if not seconds else ('shorts' if seconds <= SHORT_MAX_S else 'long')}
        with self.lock:
            for vid, upload in found.items():
                if self.row(vid) is not None:
                    self.snapshot(vid, upload['views'], save=False)
            self._save()
        return sorted(found.values(), key=lambda item: item['published'], reverse=True)

    # ---------------------------------------------------------------- matching and linking
    def match(self, uploads: list[dict], runs: list[dict]) -> tuple[list, list]:
        """Pair new uploads with finished run items by title similarity (topicbank.similar).

        Returns (auto, ask): auto holds pairs scoring AUTO_LINK or more, ask pairs from ASK_LINK up to AUTO_LINK;
        lower scores are ignored. Each upload and each run item is used once, best pairs first. Uploads and run
        items already linked are skipped, kinds must agree when the upload's length is known, and an upload
        published more than a day before its run was created is never paired. Each pair:
        {video_id, run_id, number, kind, score, title, run_title, published}."""
        with self.lock:
            linked_videos = {row['video_id'] for row in self.data['rows']}
            linked_items = {(row.get('run_id'), row.get('n')) for row in self.data['rows']}
        pairs = []
        for upload in uploads or []:
            vid = upload.get('video_id') if isinstance(upload, dict) else None
            title = str(upload.get('title') or '') if isinstance(upload, dict) else ''
            if not isinstance(vid, str) or not VIDEO_ID.fullmatch(vid) or vid in linked_videos or not title:
                continue
            published = parse_time(upload.get('published'))
            for run in runs or []:
                if not isinstance(run, dict) or not RUN_ID.fullmatch(str(run.get('id', ''))):
                    continue
                created = parse_time(run.get('created_at'))
                if published and created and published < created - timedelta(days=1):
                    continue
                for item in run.get('shorts') or []:
                    if not isinstance(item, dict) or item.get('status') != 'ready':
                        continue
                    number, kind = item.get('index'), kind_of(item)
                    if (run['id'], number) in linked_items or (upload.get('kind') and upload['kind'] != kind):
                        continue
                    texts = [item.get('title'), (item.get('seo') or {}).get('title'), item.get('topic')]
                    texts = [text for text in texts if isinstance(text, str) and text.strip()]
                    if not texts:
                        continue
                    best = max(_similar(title, text) for text in texts)
                    if best >= ASK_LINK:
                        run_title = (item.get('seo') or {}).get('title') or item.get('title') or texts[0]
                        pairs.append({'video_id': vid, 'run_id': run['id'], 'number': number, 'kind': kind,
                                      'score': round(best, 3), 'title': title, 'run_title': str(run_title)[:200],
                                      'published': stamp(published) if published else None})
        pairs.sort(key=lambda pair: (-pair['score'], pair['video_id'], pair['run_id'], pair['number']))
        auto, ask, used_videos, used_items = [], [], set(), set()
        for pair in pairs:
            item = (pair['run_id'], pair['number'])
            if pair['video_id'] in used_videos or item in used_items:
                continue
            used_videos.add(pair['video_id']); used_items.add(item)
            (auto if pair['score'] >= AUTO_LINK else ask).append(pair)
        return auto, ask

    def link(self, run_id: str, number: int, url: str, kind: str, meta: dict | None = None) -> dict:
        """Link an upload (any YouTube video URL form or bare id) to a run item and return the stored row.
        meta may carry genre, pillar, minutes, angle, series, thumb, idea_id, decision_id, posted_at (ISO time)
        and retention (intro % or {'intro': %}); views (int) records a first snapshot. Re-linking the same video
        or the same run item replaces the old row (snapshots are kept when the video is the same)."""
        vid = video_id(url)
        if vid is None:
            raise OwnError('Paste the video link (youtube.com/watch?v=..., youtu.be/... or /shorts/...).')
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise OwnError('That run was not found.', 404)
        if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= 3:
            raise OwnError('Choose video number 1, 2 or 3.')
        if kind not in KINDS:
            raise OwnError("kind must be 'long' or 'shorts'.")
        meta = meta if isinstance(meta, dict) else {}
        posted = parse_time(meta.get('posted_at')) or self.clock()
        row = {'video_id': vid, 'run_id': run_id, 'n': number, 'kind': kind}
        for key in META_KEYS:
            value = meta.get(key)
            if key == 'posted_at':
                value = stamp(posted)
            elif key == 'minutes':
                value = value if isinstance(value, int) and not isinstance(value, bool) else None
            elif key == 'retention':
                value = _intro(value)
            elif value is not None:
                value = str(value)[:120]
            row[key] = value
        with self.lock:
            old = self.row(vid)
            if old is not None:
                for key in ('snaps', 'promo', 'growth', 'bucket', 'views_r'):
                    if key in old:
                        row[key] = old[key]
                if row['retention'] is None:
                    row['retention'] = old.get('retention')
            row.setdefault('snaps', {})
            self.data['rows'] = [item for item in self.data['rows'] if item['video_id'] != vid
                                 and (item.get('run_id'), item.get('n')) != (run_id, number)]
            self.data['rows'].append(row)
            views = count(meta.get('views'))
            if views is not None:
                self.snapshot(vid, views, save=False)
            self._save()
            return json.loads(json.dumps(row))

    def set_retention(self, run_id: str, number: int, intro) -> bool:
        """Copy typed retention (intro %) onto the linked row of a run item; False when no row is linked."""
        value = _intro(intro)
        with self.lock:
            row = next((item for item in self.data['rows']
                        if item.get('run_id') == run_id and item.get('n') == number), None)
            if row is None or value is None:
                return False
            row['retention'] = value
            self._save()
            return True

    # ---------------------------------------------------------------- snapshots and rewards
    def snapshot(self, video_id: str, views: int, *, save: bool = True) -> None:
        """Record views for a linked video under d1/d3/d7/d14/d28: each fetch counts for the day whose window
        holds the video's age, and it replaces an earlier fetch only when it is nearer that day."""
        views = count(views)
        with self.lock:
            row = self.row(video_id)
            posted = parse_time(row.get('posted_at')) if row else None
            if row is None or posted is None or views is None:
                return
            now = self.clock()
            age = (now - posted).total_seconds() / 86400
            snaps = row.setdefault('snaps', {})
            for key, day, low, high in SNAP_WINDOWS:
                if low <= age < high:
                    old = snaps.get(key)
                    if not isinstance(old, dict) or abs(age - day) < abs(float(old.get('age', 1e9)) - day):
                        snaps[key] = {'views': views, 'age': round(age, 2), 'at': stamp(now)}
                    break
            if row['kind'] == 'shorts' and not row.get('promo'):
                early = [snaps[key]['views'] for key in ('d3', 'd7') if isinstance(snaps.get(key), dict)]
                if early and max(early) >= PROMO_TIMES * self.base('shorts'):
                    row['promo'] = True
            if isinstance(snaps.get('d7'), dict) and isinstance(snaps.get('d28'), dict) and snaps['d7']['views']:
                row['growth'] = round(clamp(snaps['d28']['views'] / snaps['d7']['views'], 1.0, 10.0), 1)
            self._remember_base(self.data)
            if save:
                self._save()

    @staticmethod
    def _d7(row: dict) -> int | None:
        """Day-7 views: the d7 snapshot, else an estimate between the nearest snapshots around day 7."""
        snaps = row.get('snaps') or {}
        snap = snaps.get('d7')
        if isinstance(snap, dict):
            return count(snap.get('views'))
        points = []
        for key, value in snaps.items():
            if key == 'd7' or not isinstance(value, dict):
                continue
            views, age = count(value.get('views')), value.get('age')
            if views is not None and isinstance(age, (int, float)) and not isinstance(age, bool):
                points.append((float(age), views))
        before = max((point for point in points if point[0] < 7), default=None)
        after = min((point for point in points if 7 < point[0] <= D7_ESTIMATE_MAX_AGE), default=None)
        if before is None or after is None or after[0] <= before[0]:
            return None
        share = (7 - before[0]) / (after[0] - before[0])
        return int(round(before[1] + max(0, after[1] - before[1]) * share))

    @classmethod
    def _raw_base(cls, rows: list[dict], kind: str) -> list[int]:
        return [views for row in rows if row.get('kind') == kind for views in [cls._d7(row)] if views is not None]

    def _remember_base(self, data: dict) -> None:
        """Keep the channel's median day-7 views per kind (2 significant figures) while MIN_BASE videos of it
        still hold raw numbers, so the base outlives them."""
        stored = data.setdefault('base', {})
        for kind in KINDS:
            values = self._raw_base(data['rows'], kind)
            if len(values) >= MIN_BASE:
                median = max(float(statistics.median(values)), 1.0)
                exponent = int(math.floor(math.log10(median)))
                stored[kind] = {'median': max(1, int(round(median, 1 - exponent))), 'n': len(values)}

    def base(self, kind: str) -> float:
        """The channel's median day-7 views for a kind once MIN_BASE videos of it have one; after their raw
        numbers expire, the median kept from then; else the prior."""
        with self.lock:
            values = self._raw_base(self.data['rows'], kind)
            stored = (self.data.get('base') or {}).get(kind)
        if len(values) >= MIN_BASE:
            return max(float(statistics.median(values)), 1.0)
        if isinstance(stored, dict) and count(stored.get('median')):
            return float(stored['median'])
        return float(PRIOR_D7.get(kind, PRIOR_D7['shorts']))

    def ratio(self, kind: str) -> float:
        """Day-28 views / day-7 views: the median of the channel's own once MIN_BASE videos have both, else the
        prior. For display only (d28 ~ d7 x ratio)."""
        with self.lock:
            values = [row['growth'] for row in self.data['rows'] if row.get('kind') == kind
                      and isinstance(row.get('growth'), (int, float))]
        if len(values) >= MIN_BASE:
            return round(float(statistics.median(values)), 2)
        return RATIO.get(kind, RATIO['shorts'])

    def views_reward(self, row: dict) -> float | None:
        if isinstance(row.get('views_r'), (int, float)):
            return float(row['views_r'])
        views = self._d7(row)
        if views is None:
            return None
        base = self.base(row.get('kind', 'shorts'))
        return clamp(math.log2(max(views, 1) / base), -2.0, 2.0) if views else -2.0

    def reward(self, row: dict) -> float | None:
        """R in [-2, 2] for one row; None until its day-7 views (or its bucket) are known."""
        r_views = self.views_reward(row)
        if r_views is None:
            return None
        intro = _intro(row.get('retention')) if row.get('kind') == 'long' else None
        if intro is None:
            return round(r_views, 4)
        r_ret = clamp((intro - 60) / 15, -2.0, 2.0)
        return round(0.7 * r_views + 0.3 * r_ret, 4)

    def rewards(self) -> dict:
        """Observations per arm: {('pillar', p, kind): [...], ('angle', a): [...], ('minutes', m): [...],
        ('series', s): [...], ('genre', g): [...], ('thumb', t): [...]}. Minutes arms are long videos only.
        Test & Compare results (winner()) add extra angle and thumb observations."""
        result: dict = {}
        with self.lock:
            rows = list(self.data['rows'])
            extra = list(self.data['extra'])
        for row in rows:
            value = self.reward(row)
            if value is None:
                continue
            keys = []
            if row.get('pillar'):
                keys.append(('pillar', row['pillar'], row['kind']))
            if row.get('angle'):
                keys.append(('angle', row['angle']))
            if row['kind'] == 'long' and isinstance(row.get('minutes'), int):
                keys.append(('minutes', row['minutes']))
            for name in ('series', 'genre', 'thumb'):
                if row.get(name):
                    keys.append((name, row[name]))
            for key in keys:
                result.setdefault(key, []).append(value)
        for entry in extra:
            key = tuple(entry['key'])
            result.setdefault(key, []).append(float(entry['r']))
        return result

    def outcomes(self) -> list[dict]:
        """[{decision_id, video_id, kind, r}] for rows with a reward: the brain's 'is learning helping?' input."""
        with self.lock:
            rows = list(self.data['rows'])
        return [{'decision_id': row.get('decision_id'), 'video_id': row['video_id'], 'kind': row['kind'], 'r': value}
                for row in rows for value in [self.reward(row)] if value is not None]

    def promo_ids(self) -> set[str]:
        """Idea ids of Shorts whose day-3 or day-7 views reached PROMO_TIMES x the Shorts base."""
        with self.lock:
            rows = list(self.data['rows'])
        base = self.base('shorts')
        ids = set()
        for row in rows:
            if row.get('kind') != 'shorts' or not row.get('idea_id'):
                continue
            snaps = row.get('snaps') or {}
            early = [snaps[key]['views'] for key in ('d3', 'd7') if isinstance(snaps.get(key), dict)]
            if row.get('promo') or (early and max(early) >= PROMO_TIMES * base):
                ids.add(row['idea_id'])
        return ids

    def _bucketize(self, data: dict) -> bool:
        now = self.clock()
        limit = now - timedelta(days=RAW_DAYS)
        expiring = []
        for row in data['rows']:
            snaps = row.get('snaps') or {}
            stale = [key for key, snap in snaps.items()
                     if not isinstance(snap, dict) or (parse_time(snap.get('at')) or now) < limit]
            if stale:
                expiring.append((row, snaps, stale))
        # Every bucket is taken against the same base before any raw number is dropped: dropping one row's
        # day-7 views first would move the median (or fall back to the prior) for the rows after it. A row is
        # bucketed as soon as any snapshot it holds expires, since its day-7 views may be an estimate from it.
        self._remember_base(data)
        buckets = [(row, self.views_reward(row)) for row, _, stale in expiring
                   if not isinstance(row.get('views_r'), (int, float))]
        for row, value in buckets:
            if value is not None:
                row['bucket'], row['views_r'] = bucket_of(value)
        for _, snaps, stale in expiring:
            for key in stale:
                snaps.pop(key, None)
        return bool(expiring)

    def bucketize(self) -> None:
        """Drop raw view snapshots fetched more than RAW_DAYS ago; the view reward survives as a bucket midpoint
        (flop -1.2, ok 0, hit 0.9, big 1.8) and day-28 growth as a ratio rounded to 0.1."""
        with self.lock:
            if self._bucketize(self.data):
                self._save()

    # ---------------------------------------------------------------- Test & Compare
    def winner(self, decision: dict, angle: str, thumb: str | None = None) -> None:
        """A Test & Compare result: the winning angle gets an extra +0.5 observation and every other angle of
        the decision (decision['angles'], else its own 'angle') gets -0.25; thumbnail recipes the same
        (decision['thumbs'], else 'thumb'). Saying it again for the same decision replaces the earlier result."""
        if not isinstance(decision, dict) or not isinstance(angle, str) or not angle.strip():
            raise OwnError('Choose the winning title angle.')
        decision_id = str(decision.get('id') or decision.get('decision_id') or '')
        entries = []

        def add(arm: str, won: str, options) -> None:
            options = [str(option) for option in options if isinstance(option, str) and option]
            if won:
                entries.append({'key': [arm, won], 'r': WIN_BONUS, 'decision_id': decision_id})
            for option in dict.fromkeys(options):
                if option != won:
                    entries.append({'key': [arm, option], 'r': LOSE_PENALTY, 'decision_id': decision_id})

        add('angle', angle.strip(), decision.get('angles') or [decision.get('angle')])
        if isinstance(thumb, str) and thumb.strip():  # no thumbnail result: no thumbnail arm is touched
            add('thumb', thumb.strip(), decision.get('thumbs') or [decision.get('thumb')])
        with self.lock:
            if decision_id:
                self.data['extra'] = [entry for entry in self.data['extra']
                                      if entry.get('decision_id') != decision_id]
            self.data['extra'].extend(entries)
            self._save()
