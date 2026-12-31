"""Background footage for generated videos: Pexels and Pixabay stock videos, or moving colour gradients.

Pexels and Pixabay videos are free to use, including in monetized videos, and
need no credit (https://www.pexels.com/license/, https://pixabay.com/service/license-summary/).
Their free keys (PEXELS_API_KEY and PIXABAY_API_KEY in .env) go only to their own
APIs: Pexels' in a header, Pixabay's in the query string, as its API requires (it
never appears in messages or logs). Coverr (COVERR_API_KEY, sent in a header) is a
third library: only real filmed footage is asked for, and its free plan asks for
one "Videos by Coverr" credit in the video description, which the post kit adds.
Without a key every scene gets an animated gradient instead, made by FFmpeg on
this computer.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from claude_ai import load_env, setting

SEARCH_URL = 'https://api.pexels.com/videos/search'
PIXABAY_URL = 'https://pixabay.com/api/videos/'
COVERR_URL = 'https://api.coverr.co/videos'
COVERR_CREDIT = 'Videos by Coverr: https://coverr.co'
PIXABAY_ID_OFFSET = 10 ** 12
THUMB_BYTES = 3_000_000  # Pixabay ids are shifted, so they never collide with Pexels ids.
FPS = 30
MAX_BYTES = 150 * 1024 * 1024
DOWNLOAD_HOSTS = ('pexels.com', 'vimeo.com', 'pixabay.com', 'coverr.co')
MIN_SCENE = 1.5
# Three colours per mood for FFmpeg's gradients source; scenes rotate through them.
PALETTES = {
    'upbeat': (('0xff512f', '0xdd2476', '0xf09819'), ('0x00b4db', '0x0083b0', '0x7f00ff'), ('0xf7971e', '0xffd200', '0xff6a00')),
    'chill': (('0x1d2b64', '0x4ca1af', '0x2c3e50'), ('0x355c7d', '0x6c5b7b', '0xc06c84'), ('0x134e5e', '0x71b280', '0x0f2027')),
    'dramatic': (('0x141e30', '0x8e0e00', '0x000000'), ('0x200122', '0x6f0000', '0x0f0c29'), ('0x000000', '0x434343', '0x8e0e00')),
    'inspiring': (('0x0f2027', '0x2c5364', '0xf7b733'), ('0x1a2a6c', '0xb21f1f', '0xfdbb2d'), ('0x11998e', '0x38ef7d', '0x0b486b')),
    'mysterious': (('0x0f0c29', '0x302b63', '0x24243e'), ('0x000428', '0x004e92', '0x1a1a2e'), ('0x232526', '0x414345', '0x4b134f')),
    # Fear moods: near-black to deep red, like the fear studio; eerie adds a cold moonlight grey.
    'dread': (('0x0b0b0d', '0x3a0a0c', '0x000000'), ('0x000000', '0x2a0708', '0x141416'), ('0x0b0b0d', '0x1c1c22', '0x3a0a0c')),
    'suspense': (('0x0b0b0d', '0x4a0b0e', '0x1a0405'), ('0x000000', '0x3a0a0c', '0x22252b'), ('0x120607', '0x0b0b0d', '0x5a0e10')),
    'eerie': (('0x0b0b0d', '0x1b2a33', '0x3a0a0c'), ('0x05080a', '0x24333b', '0x0b0b0d'), ('0x0b0b0d', '0x2e0a0c', '0x18242b')),
}
# What a fear video searches when a scene's own words found nothing. Never the niche: "ghost stories" or
# "true crime" return Halloween costumes, toy skeletons and TV crime sets, which look fake under a true story.
FEAR_FALLBACK = ('foggy forest road night', 'abandoned house interior', 'dark hallway flashlight', 'candle flicker dark',
                 'rain window night', 'old photographs table', 'empty road night', 'lighthouse storm', 'old farmhouse dusk')
# Library tags that rule a clip out of a fear video before anyone looks at it: staged horror, parties and
# gore (period costumes stay: Claude judges those). Blood is never shown, so losing "blood moon" is a fair price.
FEAR_UNFIT = re.compile(r"\b(?:halloween|cosplay|trick[- ]or[- ]treat\w*|zombies?|pumpkins?|jack[- ]o[- ]lanterns?|"
                        r"skeletons?|skulls?|fake blood|blood\w*|gore|gory|corpses?|dead bod(?:y|ies)|"
                        r"part(?:y|ies)|celebrat\w*|smil\w*|laugh\w*|cartoons?|animat\w*)\b", re.I)


class FootageError(RuntimeError):
    """A Pexels problem the page can show. Never contains the key."""


def coverr_key() -> str:
    key = setting('COVERR_API_KEY')
    if not key:
        load_env(force=True)
        key = setting('COVERR_API_KEY')
    return key


def pixabay_key() -> str:
    key = setting('PIXABAY_API_KEY')
    if not key:
        load_env(force=True)
        key = setting('PIXABAY_API_KEY')
    return key


def pexels_key() -> str:
    key = setting('PEXELS_API_KEY')
    if not key:
        load_env(force=True)  # The key may have been added to .env since the app started.
        key = setting('PEXELS_API_KEY')
    return key


def fallback_queries(niche: str, genre: str = 'explainer', key: str = '') -> list[str]:
    """The searches tried after a scene's own ones. An explainer falls back on its niche, as always; a fear
    video on two quiet night scenes, picked from key (the scene's words) so neighbouring scenes differ."""
    if genre != 'fear':
        return [niche]
    start = sum(map(ord, key or '')) % len(FEAR_FALLBACK)  # Stable between runs, unlike hash().
    turn = FEAR_FALLBACK[start:] + FEAR_FALLBACK[:start]
    return [query for query in turn if query != ' '.join(str(niche or '').lower().split())][:2]


def unfit(item: dict, genre: str = 'explainer') -> bool:
    """True when a clip's tags rule it out of a video of this genre (explainers rule nothing out)."""
    return genre == 'fear' and bool(FEAR_UNFIT.search(str(item.get('about') or '')))


def snap(seconds: float) -> float:
    """Round to the 30 fps frame grid, so every cut lands on a frame."""
    return round(round(seconds * FPS) / FPS, 4)


def plan_scenes(lines: list[dict], visuals: list[str], duration: float) -> list[dict]:
    """One scene per script line, cut just before the line starts; lines under 1.5 s join the scene before."""
    scenes: list[dict] = []
    for index, line in enumerate(lines):
        start = 0.0 if index == 0 else snap(max(0.0, line['start'] - 0.05))
        if scenes and start - scenes[-1]['start'] < MIN_SCENE:
            scenes[-1]['lines'].append(index)
            continue
        scenes.append({'start': start, 'query': visuals[index] if index < len(visuals) else '', 'lines': [index]})
    end = snap(duration)
    if len(scenes) > 1 and end - scenes[-1]['start'] < MIN_SCENE:
        scenes[-2]['lines'] += scenes.pop()['lines']
    for scene, following in zip(scenes, scenes[1:] + [None]):
        scene['end'] = following['start'] if following else end
        scene['duration'] = round(scene['end'] - scene['start'], 4)
    return scenes


def best_file(files: list, orientation: str = 'portrait') -> dict | None:
    """The MP4 closest to 1080x1920 (portrait) or 1920x1080 (landscape), without being much larger:
    small, sharp and quick to decode."""
    usable = []
    for item in files or []:
        if not isinstance(item, dict) or item.get('file_type') != 'video/mp4':
            continue
        width, height, link = item.get('width'), item.get('height'), item.get('link')
        if not (isinstance(width, int) and isinstance(height, int) and isinstance(link, str)):
            continue
        long_side, short_side = (height, width) if orientation == 'portrait' else (width, height)
        if long_side >= short_side and 900 <= long_side <= 2048:
            usable.append(item)
    if not usable:
        return None
    if orientation == 'portrait':
        return min(usable, key=lambda item: (abs(item['height'] - 1920), item['width']))
    return min(usable, key=lambda item: (abs(item['width'] - 1920), item['height']))


def about_text(*parts) -> str:
    """What a clip shows, in the library's own words (tags, title): one clean line for the director."""
    words = []
    for part in parts:
        if isinstance(part, (list, tuple)):
            part = ', '.join(str(item) for item in part if isinstance(item, str))
        if isinstance(part, str) and part.strip():
            words.append(' '.join(re.sub(r"[^\w\s,.'-]", ' ', part).split()))
    return re.sub(r'\s+,', ',', ', '.join(words))[:320]


class SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to an https address, and never carry an API key to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            new, old = urllib.parse.urlsplit(newurl), urllib.parse.urlsplit(req.full_url)
        except ValueError:
            raise urllib.error.HTTPError(req.full_url, code, 'Refused a malformed redirect.', headers, fp) from None
        keyed = any(name.lower() in ('authorization', 'x-api-key') for name in req.headers)
        if new.scheme != 'https' or (keyed and (new.hostname or '').lower() != (old.hostname or '').lower()):
            raise urllib.error.HTTPError(req.full_url, code, 'Refused a redirect.', headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


safe_open = urllib.request.build_opener(SafeRedirects).open


def allowed_url(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
    except (ValueError, TypeError, AttributeError):
        return False
    host = (parts.hostname or '').lower()
    return parts.scheme == 'https' and any(host == name or host.endswith('.' + name) for name in DOWNLOAD_HOSTS)


class Pexels:
    """A small Pexels video client with a download cache."""

    source, label, env, limit_note = 'pexels', 'Pexels', 'PEXELS_API_KEY', 'The Pexels hourly limit (200 searches) is used up.'
    rejected = (401, 403)
    key_header = 'Authorization'
    limit_pause = 300  # Seconds without searches after the library says its limit is used up.
    pace = None  # (searches, seconds): never send more than this many searches in this long.
    scarce = True  # Few searches an hour: a mix asks this library only for a scene's main search.

    def __init__(self, key: str, cache_dir: Path, opener=safe_open, *,
                 orientation: str = 'portrait', per_page: int = 12):
        if orientation not in ('portrait', 'landscape'):
            raise ValueError('orientation must be portrait or landscape')
        self.key, self.cache_dir, self.opener = key, Path(cache_dir), opener
        self.orientation, self.per_page = orientation, per_page
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.searches: dict[str, list[dict]] = {}
        self.pending: dict[str, threading.Event] = {}
        self.limited_until = 0.0
        self.sent: deque[float] = deque()

    def _open(self, url: str, *, api: bool, timeout: int, search: bool = True):
        """api adds the key header. search says the request is a search, which is what the limit counts."""
        headers = {'User-Agent': 'LocalShorts/1.0'}
        if api:
            headers.update({self.key_header: self.key, 'Accept': 'application/json'})
        try:
            return self.opener(urllib.request.Request(url, headers=headers), timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in self.rejected:
                raise FootageError(f'{self.label} rejected the API key. Check {self.env} in the .env file.') from None
            if exc.code == 429:
                if not search:
                    raise FootageError(f'{self.label} refused a download for now; other footage is used there.') from None
                self.limited_until = time.monotonic() + self.limit_pause
                raise FootageError(f'{self.limit_note} It is left out for a few minutes.') from None
            raise FootageError(f'{self.label} error {exc.code}.') from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError):
            raise FootageError(f'Cannot reach {self.label}. Check the internet connection.') from None

    def search(self, query: str) -> list[dict]:
        """Search once per query: callers asking for a query that is already being searched wait for that answer,
        so parallel footage workers never spend the 200-an-hour limit twice on the same words."""
        query = ' '.join(re.sub(r'[^\w\s-]', ' ', query).split())[:60]
        if not query:
            return []
        while True:
            with self.lock:
                if query in self.searches:
                    return self.searches[query]
                if time.monotonic() < self.limited_until:  # No request: it would only be refused again.
                    raise FootageError(f'{self.limit_note} It is left out for a few minutes.')
                waiting = self.pending.get(query)
                if waiting is None:
                    done = self.pending[query] = threading.Event()
                    break
            waiting.wait(60)  # Then use its answer, or search here if that search failed.
        try:
            self._wait_for_a_turn()
            return self._search(query)
        finally:
            with self.lock:
                self.pending.pop(query, None)
            done.set()

    def _wait_for_a_turn(self) -> None:
        """Stay under the library's rate limit by waiting, so a long video never runs into a refusal."""
        if not self.pace:
            return
        most, window = self.pace
        while True:
            with self.lock:
                now = time.monotonic()
                while self.sent and now - self.sent[0] >= window:
                    self.sent.popleft()
                if len(self.sent) < most:
                    self.sent.append(now)
                    return
                wait = self.sent[0] + window - now
            time.sleep(min(max(wait, 0.05), 5.0))

    def thumbnail(self, item: dict) -> bytes:
        """The clip's preview picture (JPEG bytes), for the director to look at. No key is sent."""
        link = item.get('thumb')
        if not isinstance(link, str) or not allowed_url(link):
            raise FootageError(f'{self.label} gave no preview picture for a clip.')
        with self._open(link, api=False, timeout=20, search=False) as response:
            try:
                data = response.read(THUMB_BYTES + 1)
            except (OSError, http.client.HTTPException):
                raise FootageError(f'A {self.label} preview picture could not be loaded.') from None
        if not data or len(data) > THUMB_BYTES:
            raise FootageError(f'A {self.label} preview picture was unusable.')
        return data

    def _search(self, query: str) -> list[dict]:
        url = SEARCH_URL + '?' + urllib.parse.urlencode(
            {'query': query, 'orientation': self.orientation, 'size': 'medium', 'per_page': self.per_page})
        with self._open(url, api=True, timeout=15) as response:
            try:
                data = json.loads(response.read(5_000_000))
            except ValueError:
                raise FootageError('Pexels returned an unreadable response.') from None
            except (OSError, http.client.HTTPException):
                raise FootageError(f'Cannot reach {self.label}. Check the internet connection.') from None
        results = []
        for video in (data.get('videos') if isinstance(data, dict) else None) or []:
            if not isinstance(video, dict) or not isinstance(video.get('id'), int):
                continue
            chosen = best_file(video.get('video_files'), self.orientation)
            if chosen is None or not allowed_url(chosen['link']):
                continue
            user = video.get('user') if isinstance(video.get('user'), dict) else {}
            results.append({'id': video['id'], 'source': self.source, 'duration': float(video.get('duration') or 0),
                            'url': chosen['link'], 'width': chosen['width'], 'height': chosen['height'],
                            'author': str(user.get('name') or 'Pexels')[:80],
                            'page': str(video.get('url') or 'https://www.pexels.com')[:300],
                            'about': about_text(re.sub(r'[-_/]+|\d+', ' ', urllib.parse.urlsplit(
                                str(video.get('url') or '')).path.replace('/video/', ' '))),
                            'thumb': video.get('image') if isinstance(video.get('image'), str) else ''})
        with self.lock:
            self.searches[query] = results
        return results

    def download(self, item: dict) -> Path:
        name = re.sub(r'[^0-9A-Za-z_-]', '', str(item['id']))[:60]  # Pexels and Pixabay ids are numbers; Coverr's are text.
        if not name:
            raise FootageError(f'{self.label} returned a clip without a usable id.')
        path = self.cache_dir / f'{self.source}-{name}-{int(item.get("width") or 0)}x{int(item["height"])}.mp4'
        if path.is_file() and path.stat().st_size > 0:
            try:
                os.utime(path)  # In use now: the cache tidy-up keeps recently used clips.
            except OSError:
                pass
            return path
        if not allowed_url(item['url']):
            raise FootageError(f'Refused a footage link outside {self.label}.')
        fd, temp = tempfile.mkstemp(prefix=f'.{self.source}-', suffix='.part', dir=self.cache_dir)
        try:
            with os.fdopen(fd, 'wb') as stream, self._open(item['url'], api=False, timeout=60, search=False) as response:
                size = 0
                try:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise FootageError(f'A {self.label} video was unexpectedly large; skipped.')
                        stream.write(chunk)
                except (OSError, http.client.HTTPException):
                    raise FootageError(f'A {self.label} download was interrupted; other footage is used there.') from None
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)
        return path


def best_rendition(videos: dict, orientation: str = 'landscape') -> dict | None:
    """Pixabay's rendition (large, medium, small, tiny) closest to Full HD in the wanted orientation."""
    usable = []
    for item in (videos or {}).values() if isinstance(videos, dict) else []:
        if not isinstance(item, dict) or not isinstance(item.get('url'), str) or not item['url']:
            continue
        width, height = item.get('width'), item.get('height')
        if not (isinstance(width, int) and isinstance(height, int)):
            continue
        long_side, short_side = (height, width) if orientation == 'portrait' else (width, height)
        if long_side >= short_side and 900 <= long_side <= 2048:
            usable.append(item)
    return min(usable, key=lambda item: abs(max(item['width'], item['height']) - 1920)) if usable else None


def preview(videos) -> str:
    """The smallest preview picture Pixabay offers for a clip ('' if none)."""
    for name in ('tiny', 'small', 'medium', 'large'):
        item = videos.get(name) if isinstance(videos, dict) else None
        link = item.get('thumbnail') if isinstance(item, dict) else None
        if isinstance(link, str) and allowed_url(link):
            return link
    return ''


class Pixabay(Pexels):
    """Pixabay's video API, with the same interface and cache as Pexels."""

    source, label, env, limit_note = 'pixabay', 'Pixabay', 'PIXABAY_API_KEY', 'The Pixabay limit (100 searches a minute) is reached.'
    rejected = (400, 401, 403)  # Pixabay answers a wrong key with 400.
    limit_pause = 60
    pace = (85, 60.0)  # Its limit is 100 searches a minute.
    scarce = False

    def _search(self, query: str) -> list[dict]:
        url = PIXABAY_URL + '?' + urllib.parse.urlencode(
            {'key': self.key, 'q': query[:100], 'per_page': max(3, min(200, self.per_page)), 'safesearch': 'true',
             'video_type': 'film'})
        with self._open(url, api=False, timeout=15) as response:
            try:
                data = json.loads(response.read(5_000_000))
            except ValueError:
                raise FootageError('Pixabay returned an unreadable response.') from None
            except (OSError, http.client.HTTPException):
                raise FootageError('Cannot reach Pixabay. Check the internet connection.') from None
        results = []
        for hit in (data.get('hits') if isinstance(data, dict) else None) or []:
            if not isinstance(hit, dict) or not isinstance(hit.get('id'), int):
                continue
            if hit.get('isAiGenerated') is True or hit.get('isLowQuality') is True:
                continue  # Only real, well-made footage: the video must not look AI-made.
            chosen = best_rendition(hit.get('videos'), self.orientation)
            if chosen is None or not allowed_url(chosen['url']):
                continue
            results.append({'id': PIXABAY_ID_OFFSET + hit['id'], 'source': self.source,
                            'duration': float(hit.get('duration') or 0), 'url': chosen['url'],
                            'width': chosen['width'], 'height': chosen['height'],
                            'author': str(hit.get('user') or 'Pixabay')[:80],
                            'page': str(hit.get('pageURL') or 'https://pixabay.com')[:300],
                            'about': about_text(hit.get('tags')), 'thumb': preview(hit.get('videos'))})
        with self.lock:
            self.searches[query] = results
        return results


class Coverr(Pexels):
    """Coverr's video API (free plan: 50 requests an hour), real filmed footage only."""

    source, label, env, limit_note = 'coverr', 'Coverr', 'COVERR_API_KEY', 'The Coverr hourly limit (50 searches) is used up.'
    key_header = 'x-api-key'
    limit_pause = 900

    def _search(self, query: str) -> list[dict]:
        vertical = 'true' if self.orientation == 'portrait' else 'false'
        url = COVERR_URL + '?' + urllib.parse.urlencode(
            {'query': query[:100], 'page_size': max(1, min(25, self.per_page)), 'urls': 'true',
             'filter': f'is_ai_generated:false,is_premium:false,is_vertical:{vertical}'})
        with self._open(url, api=True, timeout=15) as response:
            try:
                data = json.loads(response.read(5_000_000))
            except ValueError:
                raise FootageError('Coverr returned an unreadable response.') from None
            except (OSError, http.client.HTTPException):
                raise FootageError('Cannot reach Coverr. Check the internet connection.') from None
        results = []
        for hit in (data.get('hits') if isinstance(data, dict) else None) or []:
            if not isinstance(hit, dict) or not isinstance(hit.get('id'), str) or hit.get('is_ai_generated') is True:
                continue
            if hit.get('is_premium') is True:
                continue  # Premium files are watermarked on the free plan.
            urls = hit.get('urls') if isinstance(hit.get('urls'), dict) else {}
            link = urls.get('mp4') or urls.get('mp4_download')
            width, height = hit.get('max_width'), hit.get('max_height')
            if not (isinstance(link, str) and allowed_url(link) and isinstance(width, int) and isinstance(height, int)):
                continue
            # The API offers one file per clip and does not say its size: 4K masters are left out, as with
            # the other libraries, so no download is huge and slow to decode.
            if (width >= height) != (self.orientation == 'landscape') or not 900 <= max(width, height) <= 2048:
                continue
            results.append({'id': f'coverr-{hit["id"]}', 'source': self.source, 'duration': float(hit.get('duration') or 0),
                            'url': link, 'width': width, 'height': height, 'author': 'Coverr',
                            'page': 'https://coverr.co',
                            'about': about_text(hit.get('title'), hit.get('tags'), hit.get('description')),
                            'thumb': next((link for link in (hit.get('thumbnail'), hit.get('poster'))
                                           if isinstance(link, str) and allowed_url(link)), '')})
        with self.lock:
            self.searches[query] = results
        return results


class FootageMix:
    """Several stock libraries as one: results are interleaved (more variety), and one failing library
    leaves the others working."""

    def __init__(self, sources: list):
        if not sources:
            raise ValueError('FootageMix needs at least one source.')
        self.sources = {source.source: source for source in sources}

    @property
    def labels(self) -> list[str]:
        return [source.label for source in self.sources.values()]

    def search(self, query: str, extra: bool = False) -> list[dict]:
        """extra marks a scene's further searches: libraries with few searches an hour sit those out,
        so their allowance lasts the whole video."""
        sources = list(self.sources.values())
        if extra and any(not getattr(source, 'scarce', False) for source in sources):
            sources = [source for source in sources if not getattr(source, 'scarce', False)]
        lists, errors = [], []
        for source in sources:
            try:
                lists.append(source.search(query))
            except FootageError as exc:
                errors.append(exc)
        if errors and not lists:
            raise errors[0]
        mixed = []
        for row in range(max((len(items) for items in lists), default=0)):
            mixed += [items[row] for items in lists if row < len(items)]
        return mixed

    def by_sight(self, want: str, nobody: bool = False, seconds: float = 0.0) -> list[dict]:
        """The clips of the libraries on this PC that look most like a whole description (oldfilm.OldFilm.by_sight)."""
        return [clip for source in self.sources.values() if hasattr(source, 'by_sight') for clip in source.by_sight(want, nobody, seconds)]

    def takes(self, words: str, want: str, photo) -> list[dict]:
        """Shots of the story's kind of machine seen the way a photo shows it (oldfilm.OldFilm.takes)."""
        return [clip for source in self.sources.values() if hasattr(source, 'takes') for clip in source.takes(words, want, photo)]

    def like(self, want: str, photo, kind: str = '') -> list[dict]:
        """Shots of the same kind of thing a photo shows (oldfilm.OldFilm.like). films() hands out this class, so what the edit asks of
        a film library must be here too: without these two no photo was ever left for film (29 December 2026)."""
        return [clip for source in self.sources.values() if hasattr(source, 'like') for clip in source.like(want, photo, kind)]

    def acts(self, said: str) -> list[dict]:
        """Film of what a sentence says is done (oldfilm.OldFilm.acts)."""
        return [clip for source in self.sources.values() if hasattr(source, 'acts') for clip in source.acts(said)]

    def ships(self, want: str) -> list[dict]:
        """Shots of a real ship for a painted one (oldfilm.OldFilm.ships)."""
        return [clip for source in self.sources.values() if hasattr(source, 'ships') for clip in source.ships(want)]

    def films(self) -> 'FootageMix | None':
        """Only the libraries kept on this PC (by_sight): nothing is asked of a website, so they may be searched late."""
        kept = [source for source in self.sources.values() if hasattr(source, 'by_sight')]
        return FootageMix(kept) if kept else None

    def online(self) -> 'FootageMix | None':
        """All the others: their searches are made ahead, while the voice is recorded."""
        others = [source for source in self.sources.values() if not hasattr(source, 'by_sight')]
        return FootageMix(others) if others else None

    def download(self, item: dict) -> Path:
        return self.sources[item.get('source', 'pexels')].download(item)

    def thumbnail(self, item: dict) -> bytes:
        return self.sources[item.get('source', 'pexels')].thumbnail(item)

    def polish(self, item: dict, path):
        """A better copy of a clip that will be shown, where its library has one (oldfilm.OldFilm), else path."""
        better = getattr(self.sources[item.get('source', 'pexels')], 'polish', None)
        return better(item, path) if better is not None else path


def fetch_footage(pexels, scenes: list[dict], fallback_query: str, *, workers: int = 4,
                  used: set | None = None, lock=None, genre: str = 'explainer') -> tuple[list, list[str]]:
    """Pick and download a different stock clip for each scene, in parallel.

    pexels is a Pexels, Pixabay or FootageMix. Each scene's query is tried, then its 'alternatives', then
    fallback_query (for a fear video: night scenes instead, see fallback_queries). Returns one entry per scene
    (None means "use a gradient") and notes for the page.
    used (video ids) can be shared between calls, so a long video never repeats a clip; calls that run
    at the same time on one used set must share lock as well.
    """
    used, lock, notes = (set() if used is None else used), lock or threading.Lock(), []

    def choose(scene):
        for query in (scene['query'], *scene.get('alternatives', ()),
                      *fallback_queries(fallback_query, genre, str(scene.get('query') or ''))):
            try:
                results = pexels.search(query)
            except FootageError as exc:
                with lock:
                    if str(exc) not in notes:
                        notes.append(str(exc))
                return None
            with lock:
                fresh = [item for item in results if item['id'] not in used and not unfit(item, genre)]
                long_enough = [item for item in fresh if item['duration'] >= scene['duration'] + 0.5]
                item = (long_enough or fresh or [None])[0]
                if item is not None:
                    used.add(item['id'])
            if item is not None:
                try:
                    return {**item, 'file': str(pexels.download(item))}
                except FootageError as exc:
                    with lock:
                        notes.append(str(exc))
                    return None
        return None

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='footage') as pool:
        chosen = list(pool.map(choose, scenes))
    return chosen, notes


def gradient(index: int, mood: str, seconds: float) -> str:
    """An FFmpeg lavfi source: a slowly moving three-colour gradient, rendered small and scaled up."""
    c0, c1, c2 = PALETTES.get(mood, PALETTES['chill'])[index % 3]
    return (f'gradients=s=540x960:r={FPS}:d={seconds + 0.5:.3f}:c0={c0}:c1={c1}:c2={c2}:'
            f'nb_colors=3:speed=0.012:seed={index + 1}:type=linear')
