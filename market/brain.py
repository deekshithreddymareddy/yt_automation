"""The market brain: decides what to make next, and starts it through the app's own autopilot.

One button (make) or a daily tick decides topic, genre (fear or explainer), Short or long, length, title angle,
series and posting slot, from free evidence (the TopicBank's Wikipedia-backed scores, YouTube gap checks within a
hard quota, Wikipedia feeds) and the channel's own results (market.own). The brain itself makes 0 Claude calls:
the only money it spends is the video it starts, plus at most one idea refresh every 3 days when a lane runs dry.

Safety: candidates come only from TopicBank.ranked() (fear ideas there passed the bank's hard gate), and the brain
re-checks them (child/sexual and suicide words, crime cases at least 40 years old and dated). Any exception while
reading or gating is a reject. Shorts are pinned to one gated case: the niche passed to submit() is that case's
name, never a pillar phrase. Feed titles never become candidates directly; they go through bank.add() and wait for
check() like any idea. Never shown or stored: API keys, YouTube numbers as text, competitors' channel names.

Data folder (outputs/autopilot/market/): settings.json (settings + small state), ledger.json, ytcache.json,
feeds.json, own.json and decisions.jsonl (last 500, frozen scores). Standard library only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import threading
import time
from html import unescape as html_unescape
from uuid import uuid4

from discover import DiscoveryError
import topicbank
from market import brief as briefs, feeds, quota, scan, score
from market.own import OwnChannel, OwnError, parse_time, stamp
from market.quota import BudgetError, Ledger, MeteredYouTube
from market.scan import GapCache, TitleCache, path_lock, read_json

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------- settings
CORE_NICHE = 'true crime and unexplained mysteries'
EXPLORE_NICHE = 'strange science and history'
LANES = {'core': (CORE_NICHE, 'fear'), 'explore': (EXPLORE_NICHE, 'explainer')}

YT_CHECKS_PER_DAY = 8          # finalist YouTube checks a Pacific day (raise to 25 if search ever costs 1 unit)
TOP_K = 8                      # best bank ideas considered per slot
READY_TARGET = 5               # a lane with fewer ready ideas is topped up (check, then seeds)
REFRESH_BELOW = 3              # ... and refreshed with Claude only below this
REFRESH_EVERY_DAYS = 3
REFRESH_COST = 0.10
# The owner's budget: at most $4 of Claude per long video (autopilot enforces the cap per run). A day may hold one long video plus a
# Short and a refresh. The week's limit is still the old one: more than one such video a week is the owner's own decision.
# The owner's 70% rule (2026-12-22): a long video is at least 70% real pictures, so the case must have some. For a
# real decision the best ideas' free pictures are counted (autopilot.photo_count: archive.photo_supply, cached and
# time-boxed, 0 Claude); a preview reads only the counts the bank already keeps.
PHOTO_SECONDS = 200.0          # every look of one decision together: a click may be waiting for it, and a browser gives up after 300
PHOTO_EACH = 50.0              # one look (Commons is asked once every 6.5 seconds, six times)
DAILY_DOLLARS = 4.50
WEEKLY_DOLLARS = 5.00
MAX_RUNS_PER_DAY = {'long': 1, 'shorts': 1}
STOCK_LONG, STOCK_SHORTS, STOCK_DAYS = 2, 3, 21
FIFTEEN_UNTIL = score.FIFTEEN_UNTIL
TEASER_DAYS = 3                # a teaser Short is cut from a market long finished this recently
RECHECK_DAYS = 2               # a timely idea's YouTube check is redone before submit when older than this
# A slot is due (may be made) from 48 h before its post time until it posts. The tick runs once a day and makes
# the due slot that posts first, so with 48 h every slot gets two daily ticks: Wednesday's long and Thursday's
# teaser (21 h apart) are made on different days whatever the tick hour, a long is started a day or two before
# it posts, and a slot whose post time has passed is never made (no backlog).
DUE_HOURS = 48
TEASER_WAIT_HOURS = 24         # a teaser waits (for its long to finish) while a later tick can still make it
KEEP_DECISIONS = 500
YT_KEEP_DAYS = 30              # the YouTube-derived part of a decision is blanked after this (policy III.E.4)
RECENT_RUNS = 40
MIN_AGE_YEARS = topicbank.MIN_AGE_YEARS
NEWS_PER_DAY = 3               # most-read case titles added to the bank a day (they still wait for the gate)
NEWS_MEMORY_DAYS = 60          # a most-read title sent to the gate is not sent again for this long
WARM_MINUTES = 30              # a free background top-up (no Claude) at most this often
WIKI_SEED_HOURS = 6            # Wikipedia's documented-case lists are walked for a lane at most this often
HINT_TITLES = 50               # titles of popular long videos read from one search (kept in memory, one day)
HINT_DAYS = 60                 # ... uploaded in the last 60 days
# One search a Pacific day per lane, in turn, for what people watch now (titles only; costs 100 units).
HINT_QUERIES = {'core': ('unsolved mystery documentary', 'true crime documentary', 'haunted place true story',
                         'creepy legend explained', 'disappearance mystery documentary'),
                'explore': ('strange science mystery explained', 'unexplained history mystery')}
NEWS_SKIP = re.compile(r'^(?:deaths in\b|lists? of\b|\d{4}s? in\b|timeline of\b|\d{4}\b)', re.I)
# Real victims, suspects and violence: the explore (explainer) lane never runs the fear gate, so it never takes
# an idea with these words; such cases belong to the fear lane, where the gate checks age, people and victims.
VIOLENT_WORDS = re.compile(r'\b(?:dead|corpses?|victims?|suspects?|accused|killers?|shootings?|stabb\w*|'
                           r'assassinat\w*|massacres?|kidnap\w*|abduct\w*|hijack\w*|lynch\w*)\b', re.I)
EXPLAINER_DOC = 0.6            # explainer ideas have no article score: treated as enough for 15 minutes
COST = {'long': {10: 3.40, 15: 4.00, 20: 4.00}, 'shorts': 0.04}   # what a run may really cost (the $4 cap)
PRESENTER_VOICE = 'am_shadow'  # autopilot.PRESENTER_VOICE (not imported: autopilot is heavy)
DEFAULT_VOICE = 'af_heart'     # voice.DEFAULT_VOICE; options()['default_voice'] wins when given
TERMINAL = ('ready', 'error')
# A story plan that waits for the owner makes nothing and costs nothing: it holds up no other video. It is not finished either:
# its decision stays open until he has answered (lines that settle a decision keep using TERMINAL).
STILL = (*TERMINAL, 'waiting')
MAX_WAITING = 3  # Plans nobody has answered yet (each has cost about 25 cents): the automatic run starts no more.
DECISION_ID = re.compile(r'[0-9a-f]{12}')
IDEA_ID = re.compile(r'[0-9a-f]{12}')
LEARN_MIN = 6

DEFAULT_SETTINGS = {'auto_daily': True, 'auto_make': False, 'hour': 14, 'test_short_every_week': False,
                    'daily_dollars': DAILY_DOLLARS}

# Post days in US Eastern time; each slot is made in the 48 hours before it posts (DUE_HOURS), usually the day before.
# (name, kind, weekday Mon=0, post hour ET, alternate weeks only)
WEEK_PLAN = (
    ('long1', 'long', 2, 15, False),     # Wed 15:00 ET
    ('teaser', 'teaser', 3, 12, False),  # Thu 12:00 ET: a Short cut from Wednesday's long
    ('long2', 'long', 4, 15, False),     # Fri 15:00 ET
    ('test', 'test', 0, 12, True),       # Mon 12:00 ET, even ISO weeks (every week if the owner asks)
)


def _seed(topic, wikipedia, pillar, form, hook, demand, angle, hook_promise, payoff, *, sensitive=False):
    return {'topic': topic, 'wikipedia': wikipedia, 'pillar': pillar, 'format': form, 'hookability': hook,
            'demand_guess': demand, 'fit': 8, 'angle': angle, 'hook_promise': hook_promise, 'payoff': payoff,
            'lane': 'core', 'timing': 'evergreen', 'month': 0, 'sensitive': sensitive, 'evidence': []}


# Documented cases that start an empty fear bank. Known child-victim, gore and living-suspect cases are left out
# (Hinterkaifeck, Villisca, Zodiac, Black Dahlia, Lake Bodom, Elisa Lam); the bank's gate still decides each one.
SEED_CASES = [
    _seed('The Mary Celeste ghost ship', 'Mary Celeste', 'disappearances', 'disappearance', 9, 8,
          'A ship found sailing with nobody aboard', 'The lifeboat was gone and the cargo untouched',
          'What the record says happened to the crew'),
    _seed('The Dyatlov Pass incident', 'Dyatlov Pass incident', 'unexplained deaths and survival', 'unsolved_case',
          9, 9, 'Nine hikers and a tent cut open from inside', 'A tent slashed open from the inside in the snow',
          'What the investigations concluded and what is still argued', sensitive=True),
    _seed('The Flannan Isles lighthouse keepers', 'Flannan Isles Lighthouse', 'disappearances', 'disappearance', 8, 6,
          'Three keepers gone from a remote lighthouse', 'An unfinished log and a lighthouse with nobody in it',
          'The storm theory and the open questions'),
    _seed('The Bell Witch haunting', 'Bell Witch', 'hauntings and haunted places', 'legend_origin', 8, 7,
          'The legend that haunted a Tennessee farm', 'Knocking on the walls of a farmhouse at night',
          'How the legend grew and what the record shows'),
    _seed('The Somerton Man', 'Somerton Man', 'unexplained deaths and survival', 'solved_case_twist', 9, 8,
          'An unknown man on a beach and a scrap of paper', 'A torn scrap of paper reading Tamam Shud',
          'How he was finally identified decades later', sensitive=True),
    _seed('The Max Headroom broadcast intrusion', 'Max Headroom signal hijacking', 'legends and cryptids',
          'recording_or_letter', 8, 7, 'A masked figure took over a TV broadcast',
          'A strange masked figure on a TV broadcast signal', 'What investigators found and who was never caught'),
    _seed("Franklin's lost expedition", "Franklin's lost expedition", 'unexplained deaths and survival',
          'survival_ordeal', 8, 8, 'Two ships that sailed into the ice and never returned',
          'Two ships frozen into the Arctic ice', 'What the searchers and the wrecks revealed', sensitive=True),
    _seed('The lost colony of Roanoke', 'Roanoke Colony', 'disappearances', 'disappearance', 8, 8,
          'An entire colony that vanished', 'One word carved into a wooden post',
          'The theories the evidence supports'),
    _seed('The Oak Island money pit', 'Oak Island mystery', 'legends and cryptids', 'legend_origin', 7, 8,
          'Two centuries of digging for treasure', 'A pit that floods every time someone digs',
          'What has actually been found'),
    _seed('The D. B. Cooper hijacking', 'D. B. Cooper', 'disappearances', 'unsolved_case', 9, 9,
          'A man jumped from a plane with the ransom and vanished', 'A parachute jump into a night storm',
          'What the money found by a river tells us', sensitive=True),
    _seed('The Isdal Woman', 'Isdal Woman', 'unexplained deaths and survival', 'unsolved_case', 8, 7,
          'A woman with many identities found in a valley', 'Labels cut out of every piece of clothing',
          'What forensic work has revealed since', sensitive=True),
    _seed('The Axeman of New Orleans', 'Axeman of New Orleans', 'unsolved murders', 'unsolved_case', 8, 7,
          'A killer who wrote to the newspapers about jazz', 'A letter promising to spare houses playing jazz',
          'Why the case was never solved', sensitive=True),
    _seed('The dancing plague of 1518', 'Dancing plague of 1518', 'legends and cryptids', 'historical_mystery', 8, 7,
          'A town that could not stop dancing', 'People dancing in the street for days',
          'What historians think caused it'),
    _seed('The Carroll A. Deering ghost ship', 'Carroll A. Deering', 'disappearances', 'disappearance', 8, 6,
          'A schooner found aground with no crew', 'A meal laid out on a ship with nobody aboard',
          'The theories the inquiry looked at'),
    _seed('The SS Baychimo ghost ship', 'SS Baychimo', 'disappearances', 'disappearance', 8, 6,
          'An abandoned ship seen drifting for decades', 'A ship sighted again and again with no crew',
          'What became of it'),
    _seed('The Lady Be Good bomber', 'Lady Be Good (aircraft)', 'unexplained deaths and survival', 'survival_ordeal',
          8, 7, 'A bomber found in the desert sixteen years later', 'A plane found intact in the Libyan desert',
          'What the diaries found later revealed', sensitive=True),
    _seed("Amelia Earhart's last flight", 'Amelia Earhart', 'disappearances', 'disappearance', 8, 9,
          'The last flight over the Pacific', 'The last radio calls before the silence',
          'The leading theories and the evidence for each'),
    _seed('Borley Rectory', 'Borley Rectory', 'hauntings and haunted places', 'haunted_place', 8, 7,
          'The most haunted house in England', 'Writing that appeared on the walls',
          'What the investigations found'),
    _seed('The Mothman sightings', 'Mothman', 'legends and cryptids', 'legend_origin', 8, 8,
          'A winged creature seen in a small town', 'Red eyes in the headlights on a dark road',
          'How the legend began and what people really saw'),
    _seed('The Jersey Devil legend', 'Jersey Devil', 'legends and cryptids', 'legend_origin', 7, 7,
          'The creature of the Pine Barrens', 'Strange tracks in the snow across rooftops',
          'Where the legend comes from'),
]


def _explore(topic, wikipedia, form, hook, demand, angle, hook_promise, payoff):
    return {'topic': topic, 'wikipedia': wikipedia, 'pillar': 'strange science', 'format': form, 'hookability': hook,
            'demand_guess': demand, 'fit': 8, 'angle': angle, 'hook_promise': hook_promise, 'payoff': payoff,
            'lane': 'core', 'timing': 'evergreen', 'month': 0, 'sensitive': False, 'evidence': []}


EXPLORE_SEEDS = [
    _explore('The Tunguska event', 'Tunguska event', 'what_happens_if', 8, 8, 'A blast that flattened a forest',
             'Eighty million trees knocked flat in one morning', 'What hit Siberia in 1908'),
    _explore('The Wow! signal', 'Wow! signal', 'explainer', 8, 8, 'A radio signal from space never heard again',
             'One word circled on a printout', 'What it could and could not have been'),
    _explore('The Voynich manuscript', 'Voynich manuscript', 'myth_vs_truth', 8, 8, 'A book nobody can read',
             'Pages of an unknown script and strange plants', 'What the tests on it show'),
    _explore('The Antikythera mechanism', 'Antikythera mechanism', 'how_it_works', 8, 8,
             'An ancient computer from a shipwreck', 'Bronze gears pulled from the sea', 'How it worked'),
    _explore('The Carrington Event', 'Carrington Event', 'what_happens_if', 8, 7, 'The solar storm that hit 1859',
             'Telegraph wires that sparked on their own', 'What it would do today'),
    _explore('The year without a summer', 'Year Without a Summer', 'hidden_cost', 7, 7,
             'The year summer never came', 'Snow in June in New England', 'How one volcano caused it'),
    _explore('The Phaistos Disc', 'Phaistos Disc', 'myth_vs_truth', 7, 6, 'A clay disc nobody can decode',
             'Symbols stamped in a spiral', 'What scholars think it says'),
    _explore('The Bloop', 'Bloop', 'myth_vs_truth', 7, 7, 'The loudest sound in the ocean',
             'A sound picked up across the Pacific', 'What it really was'),
    _explore('The Hum', 'The Hum', 'explainer', 7, 6, 'A low sound only some people hear',
             'A hum some towns hear every night', 'What causes it'),
    _explore('The Baghdad Battery', 'Baghdad Battery', 'myth_vs_truth', 7, 6, 'An ancient jar called a battery',
             'A clay jar with a copper tube inside', 'What it was really used for'),
]


class MarketError(Exception):
    """A problem the page can show as is (never holds a key). extra may carry the posting order."""

    def __init__(self, message: str, status: int = 422, **extra):
        super().__init__(message)
        self.status = status
        self.extra = extra


# ----------------------------------------------------------------------------------------------- helpers
def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _system_local(moment: datetime) -> datetime:
    return _utc(moment).astimezone().replace(tzinfo=None)


def et_to_utc(day: date, hour: int, minute: int = 0) -> datetime:
    """The UTC moment of an Eastern wall time (the hand-written US DST rule of market.quota)."""
    wall = datetime(day.year, day.month, day.day, hour, minute)
    for offset in (4, 5):
        moment = (wall + timedelta(hours=offset)).replace(tzinfo=timezone.utc)
        if quota.eastern(moment) == wall:
            return moment
    return (wall + timedelta(hours=5)).replace(tzinfo=timezone.utc)  # inside the spring-forward gap


def _hour_words(wall: datetime) -> str:
    hour = wall.hour % 12 or 12
    minutes = f':{wall.minute:02d}' if wall.minute else ''
    return f"{wall:%a} {hour}{minutes} {'AM' if wall.hour < 12 else 'PM'}"


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        for attempt in range(5):  # Windows: a scanner may hold the old file for a moment.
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


def case_name(row: dict) -> str:
    """The case's name: its Wikipedia title without a trailing '(aircraft)', else the idea's topic."""
    title = str(row.get('wiki_title') or row.get('wikipedia') or '').strip()
    title = re.sub(r'\s*\([^()]*\)$', '', title).strip() or title
    name = ' '.join((title or str(row.get('topic') or '')).split())[:80]
    return name if len(name) >= 2 else ' '.join(str(row.get('topic') or 'Mystery case').split())[:80]


def _safe_text(exc: BaseException) -> str:
    """Words for the page: our own errors as written (key-free), anything else by type only."""
    if isinstance(exc, (MarketError, OwnError, BudgetError, topicbank.TopicError)):
        return str(exc)
    return f'it failed ({type(exc).__name__})'


# ----------------------------------------------------------------------------------------------- the brain
class MarketBrain:
    """Decides the next video and starts it. Thread-safe: one RLock (taken without waiting) serialises tick,
    decide(spend=True) and make; preview and status never take it and never spend quota or Claude.

    topics: the app's one shared TopicBank. autopilot: the AutopilotService (submit, snapshot, recent, options,
    mark_posted). youtube_factory() -> discover.YouTube | None; the brain wraps it in MeteredYouTube. fetch: the
    Wikipedia fetch for feeds and the bank's gate (None = the network). history: an object with check_topic()
    (None = import the history module when it exists, False = off). local(utc) -> naive local wall time."""

    FROZEN = ('id', 'made_at', 'final', 'market_only', 'parts', 'slot', 'idea_id')

    def __init__(self, folder: Path, topics, autopilot, youtube_factory, *, clock=None, fetch=None,
                 engine_factory=None, history=None, local=None):
        self.folder = Path(folder)
        self.topics = topics
        self.autopilot = autopilot
        self.youtube_factory = youtube_factory
        self.clock = clock or _utc_now
        self.fetch = fetch
        self.engine_factory = engine_factory or getattr(autopilot, 'engine_factory', None) or (lambda: None)
        self.history = history
        self.local = local or _system_local
        self.lock = threading.RLock()
        self.settings_path = self.folder / 'settings.json'
        self.decisions_path = self.folder / 'decisions.jsonl'
        self._settings_lock = path_lock(self.settings_path)
        self._decisions_lock = path_lock(self.decisions_path)
        self.ledger = Ledger(self.folder / 'ledger.json', clock=self._now, others=self._others)
        self.gaps = GapCache(self.folder / 'ytcache.json', clock=self._now)
        self.titles = TitleCache(self.folder / 'titles.json', clock=self._now)
        self._warm_guard = threading.Lock()
        self._warm_thread: threading.Thread | None = None
        self._hint_titles: dict[tuple, list[str]] = {}
        self.feed_cache = feeds.FeedCache(self.folder / 'feeds.json', clock=self._now)
        self.own = OwnChannel(self.folder / 'own.json', self._youtube, clock=self._now)
        self._guard_contact()

    def _guard_contact(self) -> None:
        """Privacy: a WIKI_CONTACT that looks like a personal e-mail is never sent to Wikipedia by requests the
        brain starts (check, refresh): the shared bank then uses the generic User-Agent and slow pacing."""
        bank = self.topics
        try:
            getter = getattr(bank, '_contact', None)
            contact = getter() if callable(getter) else getattr(bank, 'contact', '')
        except Exception:  # noqa: BLE001 - unknown contact: send none
            contact = '@'
        if '@' in str(contact or ''):
            try:
                bank.contact = ''
            except Exception as exc:  # noqa: BLE001
                log.warning('The Wikipedia contact could not be cleared (%s).', type(exc).__name__)

    # ------------------------------------------------------------------------------------------- basics
    def _now(self) -> datetime:
        return _utc(self.clock())

    @contextmanager
    def _hold(self):
        if not self.lock.acquire(blocking=False):
            raise MarketError('The market brain is busy right now. Try again in a minute.', 409)
        try:
            yield
        finally:
            self.lock.release()

    def _youtube(self):
        """discover.YouTube behind the market ledger, or None without a key."""
        try:
            inner = self.youtube_factory() if self.youtube_factory else None
        except DiscoveryError:
            return None
        except Exception as exc:  # noqa: BLE001 - a broken factory means no YouTube today
            log.warning('The YouTube client could not be made (%s).', type(exc).__name__)
            return None
        return MeteredYouTube(inner, self.ledger) if inner is not None else None

    def _engine(self):
        try:
            return self.engine_factory()
        except Exception as exc:  # noqa: BLE001
            log.warning('Claude could not be prepared (%s).', type(exc).__name__)
            return None

    def _options(self) -> dict:
        try:
            options = self.autopilot.options()
            return options if isinstance(options, dict) else {}
        except Exception as exc:  # noqa: BLE001
            log.warning('The autopilot options could not be read (%s).', type(exc).__name__)
            return {}

    def _runs(self) -> list[dict]:
        try:
            return [run for run in self.autopilot.recent(RECENT_RUNS) if isinstance(run, dict)]
        except Exception as exc:  # noqa: BLE001
            log.warning('The autopilot runs could not be read (%s).', type(exc).__name__)
            return []

    def _snapshot(self, run_id) -> dict | None:
        try:
            run = self.autopilot.snapshot(run_id)
            return run if isinstance(run, dict) else None
        except Exception:  # noqa: BLE001 - a run the autopilot no longer keeps
            return None

    def _others(self, day: str) -> int:
        """YouTube units other modules may spend today: autopilot runs created this Pacific day, plus SEO Studio
        at its worst case until it records real counts."""
        units = 0
        for run in self._runs():
            created = parse_time(run.get('created_at'))
            if created and quota.pacific_date(created) == day:
                units += int(_number(run.get('youtube_units')) or 0)
        return units + quota.seo_worst_case()

    # ------------------------------------------------------------------------------------------- settings
    def _file(self) -> dict:
        with self._settings_lock:
            data = read_json(self.settings_path, 'market settings')
        settings = data.get('settings') if isinstance(data.get('settings'), dict) else {}
        state = data.get('state') if isinstance(data.get('state'), dict) else {}
        return {'settings': settings, 'state': state}

    def _write_file(self, data: dict) -> None:
        with self._settings_lock:
            scan.write_json(self.settings_path, {'version': 1, **data}, 'market settings')

    def settings(self) -> dict:
        stored = self._file()['settings']
        result = dict(DEFAULT_SETTINGS)
        for key, default in DEFAULT_SETTINGS.items():
            value = stored.get(key)
            if isinstance(default, bool) and isinstance(value, bool):
                result[key] = value
            elif key == 'hour' and isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 23:
                result[key] = value
            elif key == 'daily_dollars' and _number(value) is not None and 0 <= value <= 5:
                result[key] = round(float(value), 2)
        result['weekly_dollars'] = WEEKLY_DOLLARS
        result['channel_set'] = bool(self.own.channel())
        return result

    def save_settings(self, values: dict) -> dict:
        """Change settings: auto_daily, auto_make, test_short_every_week (bool), hour (0-23), daily_dollars (0-5),
        channel (a public channel link or @handle: found with 1 YouTube unit, only its ids are kept)."""
        if not isinstance(values, dict):
            raise MarketError('Settings must be an object.', 422)
        unknown = set(values) - (set(DEFAULT_SETTINGS) | {'channel'})
        if unknown:
            raise MarketError('Unknown setting: ' + ', '.join(sorted(map(str, unknown)))[:120], 422)
        clean = {}
        for key, value in values.items():
            if key in ('auto_daily', 'auto_make', 'test_short_every_week'):
                if not isinstance(value, bool):
                    raise MarketError(f'{key} must be true or false.', 422)
                clean[key] = value
            elif key == 'hour':
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 23:
                    raise MarketError('Choose an hour from 0 to 23.', 422)
                clean[key] = value
            elif key == 'daily_dollars':
                if _number(value) is None or not 0 <= value <= 5:
                    raise MarketError('Choose a daily Claude limit from $0 to $5.', 422)
                clean[key] = round(float(value), 2)
        if 'channel' in values:
            channel = values['channel']
            if not isinstance(channel, str) or not channel.strip() or len(channel) > 200:
                raise MarketError('Paste your public channel link or @handle.', 422)
            try:
                self.own.resolve(channel.strip())
            except OwnError as exc:
                raise MarketError(str(exc), exc.status) from None
        if clean:
            data = self._file()
            data['settings'].update(clean)
            self._write_file(data)
        return self.settings()

    def _state(self) -> dict:
        return self._file()['state']

    def _set_state(self, **values) -> None:
        with self._settings_lock:
            data = self._file()
            data['state'].update(values)
            self._write_file(data)

    # ------------------------------------------------------------------------------------------- decisions file
    def _decisions(self) -> list[dict]:
        with self._decisions_lock:
            try:
                text = self.decisions_path.read_text(encoding='utf-8')
            except FileNotFoundError:
                return []
            except (OSError, UnicodeDecodeError) as exc:
                log.warning('The market decisions could not be read (%s).', type(exc).__name__)
                return []
            rows, bad = [], 0
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(row, dict) and DECISION_ID.fullmatch(str(row.get('id') or '')):
                    rows.append(row)
                else:
                    bad += 1
            if bad and not rows:
                try:
                    os.replace(self.decisions_path, self.decisions_path.with_name(self.decisions_path.name + '.bad'))
                    log.warning('decisions.jsonl was unreadable; it was renamed to decisions.jsonl.bad.')
                except OSError:
                    pass
                return []
            if self._expire(rows) or bad:
                self._write_decisions(rows)
            return rows

    def _expire(self, rows: list[dict]) -> bool:
        """Blank the YouTube-derived parts of decisions 30 days after that YouTube data was fetched (its
        query_checked time; the decision's own time when it has none). The frozen totals stay."""
        now, changed = self._now(), False
        for row in rows:
            fetched = parse_time(row.get('query_checked')) or parse_time(row.get('made_at'))
            if fetched is None or (now - fetched).total_seconds() <= YT_KEEP_DAYS * 86400:
                continue
            parts = row.get('parts') if isinstance(row.get('parts'), dict) else {}
            flags = row.get('flags') if isinstance(row.get('flags'), dict) else {}
            if (parts.get('yt') is not None or 'fad' in flags or 'saturated' in flags or row.get('query_checked')
                    or row.get('avoid_titles')):
                parts['yt'] = None
                row['avoid_titles'] = []
                flags.pop('fad', None)
                flags.pop('saturated', None)
                row['query_checked'] = None
                row['parts'], row['flags'] = parts, flags
                changed = True
        return changed

    def _write_decisions(self, rows: list[dict]) -> None:
        text = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows[-KEEP_DECISIONS:])
        try:
            _atomic_text(self.decisions_path, text)
        except OSError as exc:
            log.warning('Could not save the market decisions (%s).', type(exc).__name__)

    def _freeze(self, decision: dict) -> None:
        with self._decisions_lock:
            rows = self._decisions()
            rows.append(decision)
            self._write_decisions(rows)

    def _update(self, decision_id: str, **values) -> dict | None:
        """Change a decision's status fields. Its frozen scores are never rewritten."""
        values = {key: value for key, value in values.items() if key not in self.FROZEN}
        with self._decisions_lock:
            rows = self._decisions()
            found = next((row for row in rows if row.get('id') == decision_id), None)
            if found is None:
                return None
            found.update(values)
            self._write_decisions(rows)
            return dict(found)

    def _find(self, decision_id: str) -> dict | None:
        return next((row for row in self._decisions() if row.get('id') == decision_id), None)

    # ------------------------------------------------------------------------------------------- the bank
    def bank_rows(self, lane: str) -> list[dict]:
        """The lane's ranked new ideas with their scores and evidence, read-only (TopicBank.candidates once
        stage 4 adds it; until then the bank's own file under its lock, through saved_idea() and ranked())."""
        niche, genre = LANES[lane]
        bank = self.topics
        if hasattr(bank, 'candidates'):
            rows = bank.candidates(niche)
        else:
            try:
                bank.payload(niche, shown=1)  # the bank's own tidy: today's timing, ideas made since dropped
            except Exception as exc:  # noqa: BLE001 - still read what is saved
                log.info('The idea list could not be tidied (%s).', type(exc).__name__)
            with bank.lock:
                try:
                    raw = json.loads(bank.path(niche).read_text(encoding='utf-8'))
                except FileNotFoundError:
                    return []
            items = raw.get('ideas') if isinstance(raw, dict) and isinstance(raw.get('ideas'), list) else []
            rows = topicbank.ranked([idea for idea in map(topicbank.saved_idea, items) if idea])
        result = []
        for row in rows or []:
            if not isinstance(row, dict) or row.get('status', 'new') != 'new':
                continue
            row = dict(row)
            if genre == 'explainer':
                row.setdefault('genre', 'explainer')
                row.setdefault('doc', EXPLAINER_DOC)
            result.append(row)
        return result

    def _unsafe(self, row: dict, lane: str, now: datetime) -> str:
        """The brain's own belt-and-braces check after the bank's gate: '' when the idea may be used.

        Every lane: no child/sexual or suicide words. Only a checked fear idea may be about real deaths, crimes
        or violence: the explainer lane never runs the fear gate, so an idea there with such words is refused.
        Fear lane: checked by the gate, and a crime (by pillar or by its words) needs a year 40+ years ago."""
        try:
            if not IDEA_ID.fullmatch(str(row.get('id') or '')):
                return 'not an idea from the list'
            if lane == 'core':
                if row.get('genre') != 'fear':
                    return 'not a fear idea'
                if row.get('checked') is not True:
                    return 'waiting for its safety check'
            words = ' '.join(str(row.get(key) or '') for key in ('topic', 'about', 'angle', 'hook_promise',
                                                                  'payoff', 'wiki_title', 'wikipedia'))
            if topicbank.YOUNG.search(words):
                return 'a child victim or a sexual crime'
            if topicbank.SUICIDE.search(words):
                return 'a suicide'
            crime = bool(topicbank.CRIME_WORDS.search(words) or VIOLENT_WORDS.search(words))
            if lane != 'core' or row.get('genre') != 'fear' or row.get('checked') is not True:
                if crime:
                    return 'real deaths or crimes outside the checked fear list'
                return ''
            if crime or str(row.get('pillar') or '').casefold() in topicbank.CRIME_PILLARS:
                year = row.get('year')
                if isinstance(year, bool) or not isinstance(year, int) or year <= 0:
                    return 'no date in the record'
                if year > now.year - MIN_AGE_YEARS:
                    return f'less than {MIN_AGE_YEARS} years old'
            return ''
        except Exception:  # noqa: BLE001 - no pick is better than an unsafe pick
            return 'could not be checked'

    def _safe_rows(self, lane: str, now: datetime) -> tuple[list[dict], Counter]:
        reasons: Counter = Counter()
        try:
            rows = self.bank_rows(lane)
        except Exception as exc:  # noqa: BLE001 - any error while reading or gating is a reject
            log.warning('The %s idea list could not be read (%s).', lane, type(exc).__name__)
            reasons['the idea list could not be read'] += 1
            return [], reasons
        kept = []
        for row in rows:
            why = self._unsafe(row, lane, now)
            if why:
                reasons[why] += 1
            else:
                kept.append(row)
        return kept, reasons

    def _check(self, niche: str) -> str:
        self._guard_contact()
        try:
            result = self.topics.check(niche, self.fetch)
            return '; '.join(str(note) for note in (result or {}).get('notes') or [])[:300]
        except Exception as exc:  # noqa: BLE001 - unchecked ideas simply wait (never offered)
            log.warning('The safety check could not run (%s).', type(exc).__name__)
            return 'The safety check could not run; ideas wait for the next try.'

    def _ready(self, lane: str, now: datetime, kind: str, auto: bool, ctx: dict | None) -> int:
        """Ideas that could really fill this slot: safe, and (with ctx) passing the slot's guards. A long slot
        does not count ideas with documentation under 0.5, known Shorts fads or saturated topics (cached
        verdicts up to 30 days), so a lane holding only those is refreshed instead of left empty."""
        rows = self._safe_rows(lane, now)[0]
        if ctx is None:
            return len(rows)
        count = 0
        for row in rows:
            old = self._old_gap(row)
            if kind == 'long' and ((_number(row.get('doc')) or 0) < score.LONG_DOC
                                   or (old or {}).get('saturated') is True):
                continue
            if score.guard_ok(row, ctx['recent'], ctx['pillars10'], kind=kind, auto=auto,
                              fad=(old or {}).get('fad') is True) or self._made_why(row, kind, ctx):
                continue
            count += 1
        return count

    def top_up(self, lane: str, *, kind: str = 'long', auto: bool = False, ctx: dict | None = None,
               claude: bool = True) -> list[str]:
        """Make sure the lane has ideas, free sources first: the safety check, then unused seed cases, then (fear)
        documented cases from Wikipedia's lists, each checked by the gate. Popular YouTube titles of the day (one
        metered search) put the cases people watch now first. Only then, below 3 ready ideas, ONE Claude refresh
        (at most every 3 days, within the money caps; never when claude=False).
        'Ready' counts only ideas that could fill a `kind` slot now (see _ready); ctx is the decision context
        (None: every safe idea counts)."""
        niche, genre = LANES[lane]
        now, notes = self._now(), []
        hints: list[str] | None = None

        def popular() -> list[str]:
            nonlocal hints
            if hints is None:
                hints = self._hints(lane, now)
            return hints

        ready = self._ready(lane, now, kind, auto, ctx)
        if ready >= READY_TARGET:
            return notes
        if genre == 'fear':
            note = self._check(niche)
            if note:
                notes.append(note)
            ready = self._ready(lane, now, kind, auto, ctx)
        if ready < READY_TARGET:
            seeded = self._state().get('seeded')
            seeded = seeded if isinstance(seeded, dict) else {}
            done = set(seeded.get(lane) or [])
            pool = SEED_CASES if lane == 'core' else EXPLORE_SEEDS
            fresh = [dict(seed) for seed in pool if feeds.canonical(seed['wikipedia']) not in done]
            if fresh:
                titles = popular()
                for seed in fresh:
                    if titles and topicbank.named_in(seed['wikipedia'], titles):
                        seed['demand_guess'] = max(seed['demand_guess'], 9)
                fresh.sort(key=lambda seed: -seed['demand_guess'])
                try:
                    self.topics.add(niche, fresh, source='plan', genre=genre)
                    seeded[lane] = sorted(done | {feeds.canonical(seed['wikipedia']) for seed in fresh})
                    self._set_state(seeded=seeded)
                    notes.append(f'Added {len(fresh)} documented starter cases to the idea list.')
                except Exception as exc:  # noqa: BLE001
                    log.warning('Starter cases could not be added (%s).', type(exc).__name__)
                if genre == 'fear':
                    note = self._check(niche)
                    if note:
                        notes.append(note)
            ready = self._ready(lane, now, kind, auto, ctx)
        if ready < READY_TARGET and genre == 'fear':
            notes += self._wiki_seed(lane, now, popular)
            ready = self._ready(lane, now, kind, auto, ctx)
        if claude and ready < REFRESH_BELOW:
            note = self._maybe_refresh(lane, now)
            if note:
                notes.append(note)
        return notes

    def _wiki_seed(self, lane: str, now: datetime, popular) -> list[str]:
        """Free documented cases from Wikipedia's lists and categories (TopicBank.seed_from_wikipedia), at most
        every WIKI_SEED_HOURS per lane, then the safety check. popular() gives today's popular video titles."""
        niche, _ = LANES[lane]
        seeder = getattr(self.topics, 'seed_from_wikipedia', None)
        if not callable(seeder):
            return []
        state = self._state().get('wiki_seed')
        state = state if isinstance(state, dict) else {}
        last = parse_time(state.get(lane))
        if last is not None and timedelta(0) <= now - last < timedelta(hours=WIKI_SEED_HOURS):
            return []
        state[lane] = stamp(now)
        self._set_state(wiki_seed=state)
        self._guard_contact()
        try:
            result = seeder(niche, self.fetch, hints=popular())
        except Exception as exc:  # noqa: BLE001 - the lists wait for the next try
            log.warning("Wikipedia's case lists could not be read (%s).", type(exc).__name__)
            return ["Wikipedia's case lists could not be read now; they are tried again later."]
        added = len((result or {}).get('added') or [])
        if not added:
            return []
        notes = [f"Added {added} documented cases from Wikipedia's lists (free, no Claude)."]
        note = self._check(niche)
        if note:
            notes.append(note)
        return notes

    def _hints(self, lane: str, now: datetime) -> list[str]:
        """Titles of long videos people watched most in the last 60 days for the lane: ONE metered search a Pacific
        day per lane (100 units, inside the market caps), kept in memory only. [] without a key or quota."""
        day = quota.pacific_date(now)
        if (day, lane) in self._hint_titles:
            return self._hint_titles[(day, lane)]
        state = self._state().get('hint_day')
        state = state if isinstance(state, dict) else {}
        if state.get(lane) == day:
            return []
        youtube = self._youtube()
        if youtube is None:
            return []
        try:
            today = self.ledger.today()
        except Exception:  # noqa: BLE001
            return []
        if today['exhausted'] or today['searches'] >= YT_CHECKS_PER_DAY:
            return []
        state[lane] = day
        self._set_state(hint_day=state)
        queries = HINT_QUERIES[lane]
        query = queries[now.date().toordinal() % len(queries)]
        since = (now - timedelta(days=HINT_DAYS)).strftime('%Y-%m-%dT%H:%M:%SZ')
        try:
            found = youtube.get('search', part='snippet', q=query, type='video', order='viewCount',
                                publishedAfter=since, videoDuration='long', maxResults=HINT_TITLES,
                                regionCode='US', relevanceLanguage='en')
        except (BudgetError, DiscoveryError, OSError, ValueError) as exc:
            log.info('The popular-titles search failed (%s).', type(exc).__name__)
            return []
        titles = []
        for item in (found.get('items') if isinstance(found, dict) else None) or []:
            snippet = item.get('snippet') if isinstance(item, dict) else None
            title = snippet.get('title') if isinstance(snippet, dict) else None
            if isinstance(title, str) and title.strip():
                titles.append(' '.join(html_unescape(title).split())[:200])
        titles = titles[:HINT_TITLES]
        self._hint_titles = {(day, lane): titles, **{key: value for key, value in self._hint_titles.items()
                                                     if key[0] == day}}
        return titles

    # ------------------------------------------------------------------------------------------- warming
    def warm(self) -> dict:
        """Fill thin idea lists for free, never with Claude: the safety check, seed cases, Wikipedia's documented
        cases and one popular-titles search a day. Takes minutes (Wikipedia is asked slowly); run it off the
        request (warm_async). Raises MarketError 409 while the brain is busy."""
        with self._hold():
            self._set_state(last_warm=stamp(self._now()))
            notes = []
            for lane in LANES:
                try:
                    notes += self.top_up(lane, claude=False)
                except Exception as exc:  # noqa: BLE001 - one lane never stops the other
                    log.warning('Warming the %s ideas failed (%s).', lane, type(exc).__name__)
            return {'ok': True, 'notes': notes[-8:]}

    def warm_async(self) -> bool:
        """Start warm() on a daemon thread ('market-warm') unless one runs or one started in the last 30 minutes.
        True while a warm-up runs."""
        with self._warm_guard:
            if self._warm_thread is not None and self._warm_thread.is_alive():
                return True
            last = parse_time(self._state().get('last_warm'))
            now = self._now()
            if last is not None and timedelta(0) <= now - last < timedelta(minutes=WARM_MINUTES):
                return False
            self._warm_thread = threading.Thread(target=self._warm_quietly, name='market-warm', daemon=True)
            self._warm_thread.start()
            return True

    def _warm_quietly(self) -> None:
        try:
            self.warm()
        except MarketError:
            pass
        except Exception as exc:  # noqa: BLE001 - a background helper never raises
            log.warning('The idea warm-up failed (%s).', type(exc).__name__)

    def warming(self) -> bool:
        thread = self._warm_thread
        return bool(thread is not None and thread.is_alive())

    def wait_warm(self, timeout: float = 300) -> bool:
        """Wait (at most timeout seconds) for a running warm-up, so an owner's click is not refused as busy.
        True when none runs any more."""
        thread = self._warm_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(max(0.0, float(timeout)))
        return not self.warming()

    def _thin(self) -> bool:
        """True when a lane holds fewer ready ideas than READY_TARGET (cheap: the bank's own list)."""
        now = self._now()
        return any(len(self._safe_rows(lane, now)[0]) < READY_TARGET for lane in LANES)

    def _waiting(self) -> list[str]:
        try:
            getter = getattr(self.topics, 'pending_check', None)
            return [str(topic) for topic in getter(CORE_NICHE)][:8] if callable(getter) else []
        except Exception:  # noqa: BLE001
            return []

    def _maybe_refresh(self, lane: str, now: datetime) -> str:
        niche, genre = LANES[lane]
        done = self._state().get('last_refresh')
        done = done if isinstance(done, dict) else {}
        last = parse_time(done.get(lane))
        if last is not None and now - last < timedelta(days=REFRESH_EVERY_DAYS):
            return ''
        engine = self._engine()
        if engine is None:
            return 'Claude is off, so no new ideas were looked for.'
        why = self._money_why(REFRESH_COST)
        if why:
            return why
        done[lane] = stamp(now)
        self._set_state(last_refresh=done)
        self._guard_contact()
        try:
            self.topics.refresh(niche, engine, self._youtube(), self.fetch, genre=genre)
            return 'Looked for new ideas (one Claude request).'
        except Exception as exc:  # noqa: BLE001
            return f'Looking for new ideas failed: {_safe_text(exc)}'
        finally:
            try:
                self.ledger.add_dollars(f'refresh-{lane}-{now:%Y%m%d%H%M}', REFRESH_COST)
            except ValueError:
                pass

    # ------------------------------------------------------------------------------------------- money
    def _caps(self) -> tuple[float, float]:
        return self.settings()['daily_dollars'], WEEKLY_DOLLARS

    def _money_why(self, estimate: float) -> str:
        daily, weekly = self._caps()
        if self.ledger.dollars(1) + estimate > daily + 1e-9:
            return f"Today's Claude limit (${daily:.2f}) would be passed."
        if self.ledger.dollars(7) + estimate > weekly + 1e-9:
            return f"This week's Claude limit (${weekly:.2f}) would be passed."
        return ''

    @staticmethod
    def estimate(decision: dict) -> float:
        """Claude dollars a decision's video is expected to cost (replaced by the run's own figure later)."""
        if decision.get('kind') == 'long':
            return COST['long'].get(decision.get('minutes'), COST['long'][15])
        return COST['shorts']

    def _sync_costs(self) -> int:
        """Copy the real Claude estimate of market runs into the ledger and decisions; note finished runs."""
        now, updated = self._now(), 0
        for row in self._decisions():
            run_id = row.get('run_id')
            started = parse_time(row.get('started_at'))
            if not run_id or row.get('status') in TERMINAL or (started and now - started > timedelta(days=8)):
                continue
            run = self._snapshot(run_id)
            if run is None:
                continue
            values = {}
            ai = run.get('ai') if isinstance(run.get('ai'), dict) else {}
            cost = _number(ai.get('estimated_cost_usd'))
            if cost is not None and cost >= 0:
                try:
                    self.ledger.add_dollars(run_id, cost)
                except ValueError:
                    pass
                values['cost'] = round(cost, 4)
            if run.get('status') in TERMINAL:
                values.update(status=run['status'], finished_at=run.get('finished_at'))
            if values:
                self._update(row['id'], **values)
                updated += 1
        return updated

    # ------------------------------------------------------------------------------------------- stock and plan
    def stock(self) -> dict:
        """Finished videos not posted yet (those of the last 21 days count), with a posting order."""
        now = self._now()
        decisions = {row.get('run_id'): row for row in self._decisions() if row.get('run_id')}
        long_items, short_items, stale, titles = [], [], 0, {}
        for run in self._runs():
            for item in run.get('shorts') or []:
                if not isinstance(item, dict) or item.get('status') != 'ready':
                    continue
                seo = item.get('seo') if isinstance(item.get('seo'), dict) else {}
                title = str(seo.get('title') or item.get('title') or run.get('niche') or '')[:120]
                if item.get('kind') == 'long':
                    titles[run.get('id')] = title
                if item.get('posted'):
                    continue
                finished = parse_time(item.get('finished_at') or run.get('finished_at') or run.get('created_at'))
                if finished is not None and now - finished > timedelta(days=STOCK_DAYS):
                    stale += 1
                    continue
                kind = 'long' if item.get('kind') == 'long' else 'shorts'
                entry = {'run_id': run.get('id'), 'number': item.get('index', 1), 'kind': kind, 'title': title,
                         'finished_at': stamp(finished) if finished else None}
                if item.get('needs_review'):  # Under the 70% real-pictures rule: finished, but not to be posted yet.
                    entry['needs_review'] = True
                candidates = seo.get('titles') or item.get('titles')
                if kind == 'long' and isinstance(candidates, list):
                    entry['titles'] = score.rank_titles([str(text) for text in candidates])[:3]
                (long_items if kind == 'long' else short_items).append(entry)
        open_slots = [slot for slot in self.plan(21) if not slot.get('run_id')]
        order = []
        for entry in sorted(long_items + short_items, key=lambda item: item['finished_at'] or ''):
            decision = decisions.get(entry['run_id'])
            notes = []
            if decision:
                entry['post_at'], entry['post'] = decision.get('post_at'), decision.get('post_label')
                if decision.get('teaser_of'):
                    notes.append(f"Set Related video to: {titles.get(decision['teaser_of']) or 'the long video'}")
                if decision.get('series'):
                    notes.append(f"Add to playlist: {decision['series']}")
            else:
                want = ('long',) if entry['kind'] == 'long' else ('teaser', 'test')
                slot = next((slot for slot in open_slots if slot['kind'] in want), None)
                if slot is not None:
                    open_slots.remove(slot)
                    entry['post_at'], entry['post'] = slot['post_at'], slot['label']
            if entry.get('needs_review'):
                notes.insert(0, 'Do not post yet: too few real pictures (the 70% rule)')
            entry['note'] = ' · '.join(notes)
            order.append(entry)
        order.sort(key=lambda item: item.get('post_at') or '9999')
        result = {'long_waiting': len(long_items), 'shorts_waiting': len(short_items), 'stale': stale,
                  'order': order, 'banner': ''}
        if stale:
            result['banner'] = f"{stale} video{'s' if stale != 1 else ''} made but never posted."
        return result

    def _stock_why(self, kind: str, stock: dict | None = None) -> str:
        stock = stock or self.stock()
        if kind == 'long' and stock['long_waiting'] >= STOCK_LONG:
            return f"{stock['long_waiting']} long videos are ready but not posted yet: post them first."
        if kind == 'shorts' and stock['shorts_waiting'] >= STOCK_SHORTS:
            return f"{stock['shorts_waiting']} Shorts are ready but not posted yet: post them first."
        return ''

    def _slot(self, post_day: date, name: str, kind: str, hour: int, now: datetime) -> dict:
        post_at = et_to_utc(post_day, hour)
        due_at = post_at - timedelta(hours=DUE_HOURS)
        et, ist = quota.eastern(post_at), quota.ist(post_at)
        return {'id': f'{post_day.isoformat()}-{name}', 'name': name, 'kind': kind,
                'make_kind': 'long' if kind == 'long' else 'shorts',
                'post_at': stamp(post_at), 'due_at': stamp(due_at), 'make_on': quota.eastern(due_at).date().isoformat(),
                'post_et': f'{_hour_words(et)} ET', 'post_ist': f'{ist:%a %H:%M} IST',
                'label': f'post {_hour_words(et)} ET (schedule in Studio for {ist:%a %H:%M} IST)',
                'due': due_at <= now < post_at}

    def plan(self, days: int = 14) -> list[dict]:
        """The slots posting in the next `days` days, each with its decision once one is made. A slot is due
        (may be made) in the 48 hours before it posts; the tick makes one due slot a day, the one that posts
        first, so an app closed at slot time catches up at most one slot and never one already posted."""
        now = self._now()
        days = max(1, int(days))
        every_week = self.settings()['test_short_every_week']
        today = quota.eastern(now).date()
        filled = {}
        for row in self._decisions():
            if row.get('slot') and (row.get('run_id') or row.get('status') == 'decided'):
                if row.get('run_id') or not filled.get(row['slot'], {}).get('run_id'):
                    filled[row['slot']] = row
        slots = []
        for offset in range(0, days + 2):
            day = today + timedelta(days=offset)
            for name, kind, weekday, hour, alternate in WEEK_PLAN:
                if day.weekday() != weekday or (alternate and not every_week and day.isocalendar()[1] % 2):
                    continue
                slot = self._slot(day, name, kind, hour, now)
                post_at = parse_time(slot['post_at'])
                if post_at <= now or post_at > now + timedelta(days=days):
                    continue
                row = filled.get(slot['id'])
                if row:
                    slot.update(decision_id=row['id'], run_id=row.get('run_id'), topic=row.get('case') or row.get('topic'),
                                status=row.get('status'))
                    flags = row.get('flags') or {}
                    if flags.get('anniversary'):
                        slot['tag'] = f"{int(flags['anniversary'])} years on soon"
                    elif flags.get('spike'):
                        slot['tag'] = 'in the news'
                slots.append(slot)
        return sorted(slots, key=lambda slot: slot['post_at'])

    def _due_slots(self) -> list[dict]:
        """Slots due now and not started, the one that posts first first."""
        return [slot for slot in self.plan(3) if slot['due'] and not slot.get('run_id')]

    def _due_slot(self) -> dict | None:
        """The one slot to make now: due, not started, posting first. Never a backlog."""
        due = self._due_slots()
        return due[0] if due else None

    def _next_slot(self) -> dict:
        slots = self.plan(14)
        return next((slot for slot in slots if not slot.get('run_id')), slots[0])

    # ------------------------------------------------------------------------------------------- context
    def _context(self, now: datetime) -> dict:
        decisions = self._decisions()
        made = sorted((row for row in decisions if row.get('run_id')), key=lambda row: row.get('started_at') or '')
        recent = [{'pillar': row.get('pillar'), 'series': row.get('series'), 'kind': row.get('kind'),
                   'genre': row.get('genre')} for row in made if not row.get('teaser_of')]
        try:
            rewards = self.own.rewards()
            promo = self.own.promo_ids()
            uploads = len(self.own.rows())
        except Exception as exc:  # noqa: BLE001 - learning is optional
            log.warning('The channel results could not be read (%s).', type(exc).__name__)
            rewards, promo, uploads = {}, set(), 0
        long_made = sum(row.get('kind') == 'long' for row in made)
        ready_long = sum(1 for run in self._runs() for item in run.get('shorts') or []
                         if isinstance(item, dict) and item.get('kind') == 'long' and item.get('status') == 'ready')
        good_series = {key[1] for key, values in rewards.items()
                       if isinstance(key, tuple) and len(key) == 2 and key[0] == 'series' and len(values) >= 2
                       and statistics.median(values) > 0}
        try:
            news = feeds.recent_mostread(now.date(), cache=self.feed_cache)
        except Exception:  # noqa: BLE001
            news = set()
        made_ids: dict[str, set] = {'long': set(), 'shorts': set()}
        for row in made:
            kind = 'long' if row.get('kind') == 'long' else 'shorts'
            made_ids[kind].update(value for value in (row.get('idea_id'),
                                                      feeds.canonical(row.get('wiki_title') or row.get('case') or ''))
                                  if value)
        return {'decisions': decisions, 'made': made, 'made_ids': made_ids, 'today': now.date(),
                'recent': recent, 'pillars10': recent[-10:],
                'rewards': rewards, 'promo': promo, 'uploads': uploads,
                'fear_share': score.fear_share(rewards, uploads), 'long_index': long_made + 1,
                'long_count': max(long_made, ready_long),
                'angle_uses': Counter(row.get('angle') for row in made if row.get('angle')),
                'good_series': good_series, 'news': news, 'anniversaries': self._anniversaries(now.date()),
                'options': self._options()}

    def _anniversaries(self, today: date) -> dict[str, int]:
        """Canonical title -> years, for round anniversaries 10-40 days ahead already in the feed cache."""
        try:
            with self.feed_cache.lock:
                data = self.feed_cache.load()
        except Exception:  # noqa: BLE001
            return {}
        hits = {}
        for day, rows in (data.get('anniversary') or {}).items():
            try:
                when = date.fromisoformat(str(day))
            except ValueError:
                continue
            for row in rows or []:
                if not isinstance(row, (list, tuple)) or len(row) != 2 or not isinstance(row[1], int):
                    continue
                years = when.year - row[1]
                if score.anniversary_ok(years, (when - today).days):
                    hits.setdefault(feeds.canonical(row[0]), years)
        return hits

    def _flags(self, row: dict, kind: str, ctx: dict, gap: dict | None) -> dict:
        title = feeds.canonical(row.get('wiki_title') or row.get('wikipedia') or row.get('topic'))
        flags = {'kind': kind}
        if kind == 'long' and row.get('id') in ctx['promo']:
            flags['promo'] = True
        if score.series_of(row, score.genre_of(row)) in ctx['good_series']:
            flags['series'] = True
        if score.wiki_spike(row, ctx.get('today')) or (title and title in ctx['news']):
            flags['spike'] = True
        years = ctx['anniversaries'].get(title)
        if years:
            flags['anniversary'] = years
        if isinstance(gap, dict):
            flags['fad'] = gap.get('fad') is True
            flags['saturated'] = gap.get('saturated') is True
        return flags

    @staticmethod
    def _made_why(row: dict, kind: str, ctx: dict) -> str:
        """'' unless the market already made this case in this kind (a Short passes no topic_id, so the bank
        never marks its idea used: without this the same test Short could be made again and again)."""
        kind = 'long' if kind == 'long' else 'shorts'
        made = (ctx.get('made_ids') or {}).get(kind) or set()
        keys = {row.get('id'), feeds.canonical(row.get('wiki_title') or row.get('wikipedia') or '')} - {None, ''}
        if keys & made:
            return 'already made as a long video' if kind == 'long' else 'already made as a Short'
        return ''

    def _old_gap(self, row: dict) -> dict | None:
        """The newest cached YouTube verdict for an idea, up to 30 days old (scan.KEEP_DAYS): used only for the
        fad and saturated guards when no fresh check can run, never as a score."""
        query = scan.topic_query(row)
        try:
            return self.gaps.get(query, scan.KEEP_DAYS) if query else None
        except Exception:  # noqa: BLE001
            return None

    def _history_why(self, row: dict, niche: str, kind: str, teaser_of: str = '') -> str:
        """'' unless the global no-repeat ledger (history.check_topic, when present) blocks this case."""
        checker = self.history
        if checker is False:
            return ''
        if checker is None:
            try:
                import history as checker  # noqa: PLC0415 - optional, built separately
            except Exception:  # noqa: BLE001 - not there yet: the bank's made-list and _made_why still apply
                self.history = False
                return ''
            self.history = checker
        try:
            answer = checker.check_topic(str(row.get('topic') or ''), '', 'long' if kind == 'long' else 'short',
                                         niche=niche, subject=str(row.get('wiki_title') or ''),
                                         teaser_of=teaser_of or '')
        except Exception as exc:  # noqa: BLE001 - the ledger is a help; its own callers treat a crash as a pass
            log.info('The no-repeat check could not run (%s).', type(exc).__name__)
            return ''
        if isinstance(answer, dict) and answer.get('verdict') == 'block':
            return 'already made (no-repeat ledger)'
        return ''

    # ------------------------------------------------------------------------------------------- deciding
    PRIVATE = ('parts', 'final', 'market_only', 'query_checked', 'gap', 'avoid_titles')
    YT_FLAGS = ('fad', 'saturated')

    @classmethod
    def public(cls, decision: dict | None) -> dict | None:
        """A decision as the page may receive it: no scores and no YouTube-derived values (parts, final,
        market_only, fad/saturated flags, the alternatives' scores). The reason line carries the evidence in
        words. decisions.jsonl keeps the full frozen record."""
        if not isinstance(decision, dict):
            return decision
        shown = {key: value for key, value in decision.items() if key not in cls.PRIVATE}
        if isinstance(shown.get('flags'), dict):
            shown['flags'] = {key: value for key, value in shown['flags'].items() if key not in cls.YT_FLAGS}
        if isinstance(shown.get('alternatives'), list):
            shown['alternatives'] = [{key: value for key, value in item.items() if key not in cls.PRIVATE}
                                     if isinstance(item, dict) else item for item in shown['alternatives']]
        return shown

    def preview(self, *, warm: bool = False) -> dict:
        """What would be made next, from caches only: 0 YouTube units, 0 Claude, no network. Page-safe
        (public()): no scores, no YouTube-derived values.
        warm: when the idea lists are thin, start the free background top-up (warm_async: Wikipedia and one
        metered search a day, never Claude), so the card never stays empty; the answer then says so."""
        try:
            slot = self._next_slot()
            pending = self._pending(slot)
            if pending is not None:
                result = self.public({'ok': True, **pending, 'frozen': True})
            else:
                result = self.public(self._decide(spend=False, slot=slot, auto=False))
        except Exception as exc:  # noqa: BLE001 - never raises into the page
            log.warning('The market preview failed (%s).', type(exc).__name__)
            result = {'ok': False, 'reason': 'Nothing safe to make today: the market brain could not read its data.'}
        try:
            if warm and (not result.get('ok') or self._thin()):
                self.warm_async()
            result['warming'] = self.warming()
            if not result.get('ok'):
                waiting = self._waiting()
                result['waiting'] = waiting
                if result['warming']:
                    result['reason'] = ('Getting ideas ready: documented cases are being checked on Wikipedia (free, '
                                        'no Claude). This takes a few minutes; this card updates by itself.')
                elif waiting:
                    result['reason'] = (f'{len(waiting)} documented case(s) are waiting for their free safety check. '
                                        'Click "Let the app decide" to check them now and pick the best.')
        except Exception as exc:  # noqa: BLE001
            log.warning('The idea warm-up could not start (%s).', type(exc).__name__)
        return result

    def _pending(self, slot: dict | None) -> dict | None:
        """Today's frozen, not yet started decision for this slot."""
        if not slot:
            return None
        today = quota.pacific_date(self._now())
        for row in reversed(self._decisions()):
            made = parse_time(row.get('made_at'))
            if (row.get('slot') == slot['id'] and row.get('status') == 'decided' and not row.get('run_id')
                    and made is not None and quota.pacific_date(made) == today):
                return row
        return None

    def decide(self, *, spend: bool = True, slot: dict | None = None, auto: bool = False,
               only: str | None = None) -> dict:
        """Choose the next video for a slot (the next open one by default). spend=True may top up the idea list,
        use YouTube quota for finalist checks, and freezes the decision in decisions.jsonl; spend=False is
        preview(). auto: no owner click (sensitive ideas are skipped). only: restrict to one idea id.
        Never raises: {ok: False, reason} when nothing safe can be made."""
        try:
            if not spend:
                return self._decide(spend=False, slot=slot or self._next_slot(), auto=auto, only=only)
            with self._hold():
                return self._decide(spend=True, slot=slot or self._next_slot(), auto=auto, only=only)
        except MarketError as exc:
            return {'ok': False, 'busy': exc.status == 409, 'reason': str(exc)}
        except Exception as exc:  # noqa: BLE001
            log.warning('The market brain could not decide (%s).', type(exc).__name__)
            return {'ok': False, 'reason': 'Nothing safe to make today: the market brain hit an error.'}

    def _decide(self, *, spend: bool, slot: dict, auto: bool, only: str | None = None) -> dict:
        now = self._now()
        ctx = self._context(now)
        notes = []
        if slot['kind'] == 'teaser':
            decision = self._teaser(slot, ctx, now)
            if decision is not None:
                return self._finish(decision, spend)
            slot = {**slot, 'kind': 'test'}
            notes.append('No market long video finished in the last 3 days, so this is a test Short.')
        kind = 'long' if slot['kind'] == 'long' else 'shorts'
        if kind == 'long' and score.explore_due(ctx['long_index'], ctx['fear_share']):
            lanes = ['explore', 'core']
        else:
            lanes = ['core', 'explore']
        why: Counter = Counter()
        pick = None
        for lane in lanes:
            if spend:
                notes += self.top_up(lane, kind=kind, auto=auto, ctx=ctx)
            pick = self._pick(lane, slot, kind, ctx, now, spend=spend, auto=auto, why=why, notes=notes, only=only)
            if pick is not None:
                break
        if pick is None:
            reason = ', '.join(f'{text} ({count})' for text, count in why.most_common(3)) or 'the idea lists are empty'
            return {'ok': False, 'reason': f'Nothing safe to make today: {reason}.', 'slot': slot['id'],
                    'notes': notes[-5:]}
        decision = self._shape(pick, slot, ctx, now)
        decision['notes'] = (notes + decision['notes'])[-5:]
        return self._finish(decision, spend)

    def _finish(self, decision: dict, spend: bool) -> dict:
        decision['blocked'] = self._stock_why(decision['kind'])
        decision['id'] = None
        if spend:
            decision['id'] = uuid4().hex[:12]
            decision['status'] = 'decided'
            self._freeze(decision)
        return {'ok': True, **decision}

    def _pick(self, lane: str, slot: dict, kind: str, ctx: dict, now: datetime, *, spend: bool, auto: bool,
              why: Counter, notes: list, only: str | None) -> dict | None:
        niche, genre = LANES[lane]
        rows, reasons = self._safe_rows(lane, now)
        why.update(reasons)
        if only:
            rows = [row for row in rows if row['id'] == only]
        if not rows:
            return None
        # Every check that needs no YouTube runs first, so a blocked idea never takes one of the 8 places (or
        # a 102-unit check) from an eligible idea further down the list.
        candidates, old_fad = [], {}
        for row in rows:
            if len(candidates) >= TOP_K:
                break
            if kind == 'long' and (_number(row.get('doc')) or 0) < score.LONG_DOC:
                why['too little documented for a long video'] += 1
                continue
            old = self._old_gap(row)
            old_fad[row['id']] = (old or {}).get('fad') is True
            reason = score.guard_ok(row, ctx['recent'], ctx['pillars10'], kind=kind, auto=auto,
                                    fad=old_fad[row['id']])
            reason = reason or self._made_why(row, kind, ctx) or self._history_why(row, niche, kind)
            if reason:
                why[reason] += 1
                continue
            candidates.append(row)
        if not candidates:
            return None
        youtube = self._youtube() if spend and kind == 'long' else None
        left = 0
        if youtube is not None:
            today = self.ledger.today()
            left = 0 if today['exhausted'] else YT_CHECKS_PER_DAY - today['searches']
        gaps, yt_note = {}, ''
        for row in candidates:
            try:
                gap, asked = self._gap(row, youtube if left > 0 else None)
            except BudgetError as exc:
                yt_note, youtube, gap, asked = str(exc), None, None, False
            except (DiscoveryError, OSError, ValueError) as exc:
                log.info('A YouTube check failed (%s).', type(exc).__name__)
                yt_note, youtube, gap, asked = 'YouTube could not be checked today.', None, None, False
            gaps[row['id']] = gap
            left -= asked
        if yt_note:
            notes.append(yt_note)
        scored = []
        for row in candidates:
            gap = gaps.get(row['id'])
            fad = gap.get('fad') is True if isinstance(gap, dict) else old_fad.get(row['id'], False)
            if kind == 'long' and fad:
                why['a Shorts fad: never made long'] += 1
                continue
            flags = self._flags(row, kind, ctx, gap)
            final, market_only, parts = score.score_idea(row, gap, ctx['rewards'], flags)
            scored.append({'row': row, 'gap': gap, 'final': final, 'market_only': market_only, 'parts': parts,
                           'flags': flags, 'lane': lane, 'niche': niche, 'genre': genre, 'fad': fad})
        if not scored:
            return None
        scored.sort(key=lambda item: (-item['final'], -(_number(item['row'].get('score')) or 0), item['row']['id']))
        if kind == 'long':
            scored = self._showable_first(scored, niche, spend, why, notes)
        if slot['kind'] == 'test':
            chosen = self._test_choice(scored, rows)
            scored.remove(chosen)
            scored.insert(0, chosen)
        best = scored[0]
        best['alternatives'] = scored[1:4]
        return best

    def _showable_first(self, scored: list[dict], niche: str, spend: bool, why: Counter, notes: list) -> list[dict]:
        """Long videos: the best ideas (topicbank.PHOTOS_LOOKED_AT of them) by the free real pictures their stories
        have. One with enough is preferred; one with almost none is passed over unless they all are, and then the
        best is made with a note (topicbank.showable). A count nobody has changes nothing. An idea the owner picked
        (only=) is alone in the list, so it is never passed over. Each item gets its count as 'photos'. Never raises:
        the order then stays as scored."""
        try:
            now, deadline = self._now(), time.monotonic() + PHOTO_SECONDS
            counter = getattr(self.autopilot, 'photo_count', None) if spend else None
            head = scored[:topicbank.PHOTOS_LOOKED_AT]
            counts = []
            for item in head:
                count = topicbank.photos_of(item['row'], now)
                left = deadline - time.monotonic()
                if count is None and callable(counter) and left >= 1.0:
                    count = counter(niche, item['row'], seconds=min(PHOTO_EACH, left))
                count = int(count) if isinstance(count, (int, float)) and not isinstance(count, bool) else None
                item['photos'] = count
                counts.append(count)
                if count is None or count >= topicbank.PHOTOS_ENOUGH:
                    break  # The choice: an idea with enough, or one nobody could count (made as before).
            place, what = topicbank.showable(counts)
            if what == 'preferred':
                chosen = head[place]
                passed = sum(count is not None and count < topicbank.PHOTOS_FEW for count in counts[:place])
                if passed:
                    why['too few free real pictures for a long video'] += passed
                notes.append(f'{case_name(chosen["row"])} has real pictures to show ({counts[place]} free ones found); '
                             f'{case_name(head[0]["row"])} was passed over ({counts[0]}).')
                scored = [chosen, *(item for item in scored if item is not chosen)]
            elif what == 'few':
                notes.append(f'No leading idea has real pictures to show ({case_name(head[0]["row"])}: {counts[0]} free '
                             f'ones found, a long video wants {topicbank.PHOTOS_ENOUGH} or more): expect more AI '
                             'pictures than the 70% rule allows.')
        except Exception as exc:  # noqa: BLE001 - the count is a help, never a reason not to decide
            log.warning('The free pictures of the leading ideas could not be compared (%s).', type(exc).__name__)
        return scored

    @staticmethod
    def _test_choice(scored: list[dict], rows: list[dict]) -> dict:
        """A test Short: the best fad idea, else one of the bank's #2-#4 with no YouTube check yet, else the best."""
        fads = [item for item in scored if item.get('fad') or item['flags'].get('fad')]
        if fads:
            return fads[0]
        ranks = {row['id']: index for index, row in enumerate(rows)}
        unchecked = [item for item in scored if 1 <= ranks.get(item['row']['id'], 99) <= 3 and item['gap'] is None]
        if unchecked:
            return min(unchecked, key=lambda item: ranks[item['row']['id']])
        return scored[0]

    def _gap(self, row: dict, youtube) -> tuple[dict | None, bool]:
        """(gap values, whether YouTube was asked): the 7-day cache first; a new check only with a client."""
        query = scan.topic_query(row)
        if not query:
            return None, False
        hit = self.gaps.get(query)
        if hit is not None or youtube is None:
            return hit, False
        return scan.checked_gap(youtube, query, self._now(), self.gaps, titles=self.titles), True

    def _teaser(self, slot: dict, ctx: dict, now: datetime) -> dict | None:
        """A teaser Short of the latest market long video finished in the last 3 days, on that same case."""
        for row in reversed(ctx['made']):
            if row.get('kind') != 'long' or row.get('teaser_of'):
                continue
            run = self._snapshot(row['run_id'])
            finished = parse_time((run or {}).get('finished_at'))
            if not run or run.get('status') != 'ready' or finished is None or now - finished > timedelta(days=TEASER_DAYS):
                continue
            if any(other.get('teaser_of') == row['run_id'] and other.get('run_id') for other in ctx['decisions']):
                continue
            case = row.get('case') or row.get('topic')
            if self._history_why({'topic': row.get('topic'), 'wiki_title': row.get('wiki_title')}, case, 'shorts',
                                 teaser_of=row['run_id']):
                continue
            title = ''
            for item in run.get('shorts') or []:
                if isinstance(item, dict) and item.get('kind') == 'long':
                    seo = item.get('seo') if isinstance(item.get('seo'), dict) else {}
                    title = str(seo.get('title') or item.get('title') or '')[:120]
            voice = PRESENTER_VOICE if row.get('genre') == 'fear' else (
                ctx['options'].get('default_voice') or DEFAULT_VOICE)
            flags = {key: value for key, value in (row.get('flags') or {}).items() if key not in ('fad', 'saturated')}
            flags['kind'] = 'shorts'
            decision = {
                'made_at': stamp(now), 'slot': slot['id'], 'slot_kind': 'teaser', 'post_at': slot['post_at'],
                'post_label': slot['label'], 'lane': row.get('lane'), 'genre': row.get('genre'), 'niche': case,
                'idea_id': row.get('idea_id'), 'topic': row.get('topic'), 'case': case,
                'wiki_title': row.get('wiki_title'), 'pillar': row.get('pillar'), 'arm_pillar': row.get('arm_pillar'),
                'format': row.get('format'), 'series': row.get('series'), 'kind': 'shorts', 'minutes': None,
                'angle': row.get('angle'), 'angles': row.get('angles') or [], 'look': 'footage', 'voice': voice,
                'final': row.get('final'), 'market_only': row.get('market_only'), 'parts': dict(row.get('parts') or {}),
                'flags': flags, 'sensitive': row.get('sensitive') is True, 'alternatives': [],
                'teaser_of': row['run_id'], 'long_title': title, 'query': row.get('query'),
                # The copied yt part expires 30 days after the LONG's YouTube data was fetched, not from now.
                'query_checked': row.get('query_checked') or (row.get('made_at') if (row.get('parts') or {}).get('yt')
                                                              is not None else None),
                'wiki_median': row.get('wiki_median'), 'run_id': None, 'status': 'new',
                'notes': [f'Set Related video to: {title or "the long video"}'],
                'keyword': row.get('keyword') or briefs.title_keyword(row), 'avoid_titles': [],
                'why': [f'A teaser of our new long video on {case}: it sends Shorts viewers to the full story.']}
            decision['brief'] = briefs.compose(decision)
            decision['reason'] = score.reason_line({**decision, 'topic': case, 'slot': {'kind': 'teaser'}})
            return decision
        return None

    def _shape(self, pick: dict, slot: dict, ctx: dict, now: datetime) -> dict:
        row, gap, genre, lane = pick['row'], pick['gap'], pick['genre'], pick['lane']
        options = ctx['options']
        kind = 'long' if slot['kind'] == 'long' else 'shorts'
        notes = []
        look = 'footage'
        if kind == 'long':
            if options.get('presenter'):
                look = 'presenter'
            elif not options.get('long_footage'):
                kind = 'shorts'
                notes.append('No stock-footage key and no presenter: made as a Short only.')
        case = case_name(row)
        minutes = score.choose_minutes(row, gap, ctx['long_count'], ctx['rewards']) if kind == 'long' else None
        angle = score.choose_angle(row, ctx['rewards'], ctx['angle_uses'])
        angles = [angle] + [name for name in score.angles_for(row) if name != angle][:2]
        series = score.series_of(row, genre)
        voice = PRESENTER_VOICE if (genre == 'fear' or look == 'presenter') else (
            options.get('default_voice') or DEFAULT_VOICE)
        flags = dict(pick['flags'])
        flags['kind'] = kind
        decision = {
            'made_at': stamp(now), 'slot': slot['id'], 'slot_kind': slot['kind'], 'post_at': slot['post_at'],
            'post_label': slot['label'], 'lane': lane, 'genre': genre,
            'niche': pick['niche'] if kind == 'long' else case,
            'idea_id': row['id'], 'topic': row.get('topic'), 'case': case, 'wiki_title': row.get('wiki_title') or '',
            'pillar': row.get('pillar') or '', 'arm_pillar': score.arm_pillar(row, genre), 'format': row.get('format'),
            'series': series, 'kind': kind, 'minutes': minutes, 'angle': angle, 'angles': angles, 'look': look,
            'voice': voice, 'final': pick['final'], 'market_only': pick['market_only'], 'parts': pick['parts'],
            'flags': flags, 'sensitive': row.get('sensitive') is True, 'query': scan.topic_query(row),
            'query_checked': gap.get('checked_at') if isinstance(gap, dict) else None,
            'wiki_median': score.wiki_median(row), 'teaser_of': None, 'run_id': None, 'status': 'new',
            'notes': notes}
        decision['reason'] = score.reason_line({**decision, 'topic': case, 'slot': {'kind': slot['kind']}, 'gap': gap})
        if pick.get('photos') is not None:  # Free real pictures of the case (Wikimedia Commons), when counted.
            decision['photos'] = pick['photos']
        def alt_minutes(item):
            return score.choose_minutes(item['row'], item['gap'], ctx['long_count'], ctx['rewards']) \
                if kind == 'long' else None

        decision['alternatives'] = [
            {'idea_id': item['row']['id'], 'topic': case_name(item['row']), 'lane': item['lane'],
             'final': item['final'],
             'reason': score.reason_line({'topic': case_name(item['row']), 'kind': kind, 'minutes': alt_minutes(item),
                                          'slot': {'kind': slot['kind']}, 'parts': item['parts'],
                                          'flags': item['flags'], 'gap': item['gap'],
                                          'series': score.series_of(item['row'], item['genre']),
                                          'wiki_median': score.wiki_median(item['row'])})}
            for item in pick.get('alternatives') or []]
        decision['keyword'] = briefs.title_keyword(row)
        decision['avoid_titles'] = self._avoid_titles(decision['query']) if kind == 'long' else []
        decision['why'] = self._why(decision, gap, slot, ctx)
        decision['brief'] = briefs.compose(decision)
        return decision

    def _avoid_titles(self, query: str) -> list[str]:
        """Titles other channels used for this case (from the last YouTube check, 30 days at most)."""
        try:
            return self.titles.titles(query) if query else []
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _why(decision: dict, gap: dict | None, slot: dict, ctx: dict) -> list[str]:
        """Why this video, for the page: demand (Wikipedia readers, a number), competition on YouTube (words
        only, never YouTube numbers), timing and the channel's own results. At most 5 short lines."""
        lines = []
        median = _number(decision.get('wiki_median'))
        if median:
            lines.append(f'Demand: about {score.readers(median)} people read its Wikipedia page each month.')
        _, words = score._yt_words({**decision, 'gap': gap})
        if words:
            lines.append(f'Competition on YouTube: {words}.')
        elif decision.get('kind') == 'long' and score._yt_missing({**decision, 'gap': gap}):
            lines.append('Competition on YouTube: not checked today (no key or no quota left).')
        flags = decision.get('flags') or {}
        if flags.get('spike'):
            lines.append('Timing: people are reading about it right now.')
        if flags.get('anniversary'):
            lines.append(f"Timing: {int(flags['anniversary'])} years on soon.")
        if flags.get('promo'):
            lines.append('Our Short on it did 3x our usual views.')
        if flags.get('series'):
            lines.append(f"Our {decision.get('series')} videos beat the channel median.")
        lines.append(f"Slot: {slot.get('label') or 'the next one'}; never made on this channel before.")
        return lines[:5]

    # ------------------------------------------------------------------------------------------- making
    def request(self, decision: dict) -> dict:
        """The exact keyword arguments for AutopilotService.submit() for a decision (nothing is started here)."""
        long = decision.get('kind') == 'long'
        request = {'niche': decision['niche'], 'count': 1, 'voice': decision['voice'],
                   'kind': 'long' if long else 'shorts', 'minutes': decision.get('minutes') if long else 10,
                   'subtitles': True, 'look': decision.get('look') or 'footage',
                   'topic_id': decision.get('idea_id') if long else None, 'genre': decision['genre']}
        try:
            accepted = inspect.signature(self.autopilot.submit).parameters
        except (TypeError, ValueError):
            accepted = {}
        if 'market' in accepted:   # stage 4: the decision travels with the run, and no competitor scan runs
            request['market'] = briefs.market_record(decision)
        if 'trends' in accepted:
            request['trends'] = False
        return request

    def _active_market_runs(self) -> list[str]:
        active = []
        for row in self._decisions():
            if row.get('run_id') and row.get('status') not in TERMINAL:
                run = self._snapshot(row['run_id'])
                if run is not None and run.get('status') not in STILL:
                    active.append(row['run_id'])
        return active

    def _made_today(self, kind: str) -> int:
        today = quota.pacific_date(self._now())
        count = 0
        for row in self._decisions():
            started = parse_time(row.get('started_at'))
            if row.get('run_id') and row.get('kind') == kind and started and quota.pacific_date(started) == today:
                count += 1
        return count

    def make(self, decision_id: str | None = None, *, idea_id: str | None = None, auto: bool = False) -> dict:
        """Start a decision through autopilot.submit(): the given one, today's open one for the next slot, or a
        new one. idea_id picks one of its alternatives instead. Returns {ok, decision, run}. Raises MarketError:
        404 unknown decision; 409 busy, stock buffer full (extra['order'] holds the posting order), nothing safe
        or already made; 503 Claude off or over the money caps; 429 queue full or a market video still being made."""
        with self._hold():
            now = self._now()
            if decision_id is not None:
                decision = self._chosen(decision_id, idea_id, auto)
            else:
                slot = self._due_slot() if auto else self._next_slot()
                if slot is None:
                    raise MarketError('No posting slot is due now.', 409)
                decision = self._pending(slot) or self._decide(spend=True, slot=slot, auto=auto)
                if not decision.get('ok', True):
                    raise MarketError(decision.get('reason') or 'Nothing safe to make today.', 409)
            decision = {key: value for key, value in decision.items() if key not in ('ok', 'frozen')}
            if auto and decision.get('sensitive'):
                raise MarketError('This case is sensitive: the owner has to start it.', 409)
            self._sync_costs()
            stock = self.stock()
            why = self._stock_why(decision['kind'], stock)
            if why:
                self._update(decision['id'], note=why)
                raise MarketError(why, 409, order=stock['order'])
            if self._engine() is None:
                raise MarketError('Claude is off: add ANTHROPIC_API_KEY to the .env file to make videos.', 503)
            money = self._money_why(self.estimate(decision))
            if money:
                raise MarketError(money, 503)
            if self._made_today(decision['kind']) >= MAX_RUNS_PER_DAY[decision['kind']]:
                noun = 'long video' if decision['kind'] == 'long' else 'Short'
                raise MarketError(f"Today's market {noun} was already started. The next one can start tomorrow.", 503)
            if self._active_market_runs():
                raise MarketError('A market video is still being made. Try again when it is ready.', 429)
            if auto and any(run.get('status') not in STILL for run in self._runs()):
                raise MarketError('Autopilot is busy with another run; the market video waits for the next tick.', 429)
            if auto and sum(run.get('status') == 'waiting' for run in self._runs()) >= MAX_WAITING:
                raise MarketError(f'{MAX_WAITING} story plans are waiting for you: approve or drop one first.', 429)
            self._recheck(decision, now)
            repeat = self._history_why({'topic': decision.get('topic'), 'wiki_title': decision.get('wiki_title')},
                                       decision['niche'], decision['kind'], teaser_of=decision.get('teaser_of') or '')
            if repeat:
                self._update(decision['id'], status='blocked', note=repeat)
                raise MarketError('This case was already made: ' + repeat, 409)
            try:
                run = self.autopilot.submit(**self.request(decision))
            except Exception as exc:  # noqa: BLE001 - AutopilotError carries a status and safe text
                status = getattr(exc, 'status', None)
                if status == 429:
                    self._update(decision['id'], status='queue_full',
                                 note='Autopilot already had 5 runs waiting; nothing was started.')
                    raise MarketError('Autopilot already has runs waiting, so the video was not started. Try again '
                                      'once they finish.', 429) from None
                text = str(exc) if isinstance(status, int) else f'Autopilot could not start the video ({type(exc).__name__}).'
                self._update(decision['id'], status='unavailable' if status == 503 else 'failed', note=text[:300])
                raise MarketError(text, status if isinstance(status, int) else 500) from None
            run_id = str((run or {}).get('id') or '')
            self._update(decision['id'], run_id=run_id, status='queued', started_at=stamp(self._now()))
            if run_id:
                try:
                    self.ledger.add_dollars(run_id, self.estimate(decision))
                except ValueError:
                    pass
            decision.update(run_id=run_id, status='queued')
            return {'ok': True, 'decision': self.public(decision), 'run': run}

    def _chosen(self, decision_id: str, idea_id: str | None, auto: bool) -> dict:
        if not isinstance(decision_id, str) or not DECISION_ID.fullmatch(decision_id):
            raise MarketError('That decision was not found.', 404)
        decision = self._find(decision_id)
        if decision is None:
            raise MarketError('That decision was not found.', 404)
        if decision.get('run_id'):
            raise MarketError('That video was already started.', 409)
        if decision.get('status') in ('skipped', 'replaced', 'blocked'):
            raise MarketError('That decision is out of date. Look at the new suggestion.', 409)
        if idea_id is None or idea_id == decision.get('idea_id'):
            self._still_valid(decision)
            return decision
        if not isinstance(idea_id, str) or not IDEA_ID.fullmatch(idea_id):
            raise MarketError('That idea was not found.', 404)
        slot = next((slot for slot in self.plan(21) if slot['id'] == decision.get('slot')), None)
        if slot is None:
            raise MarketError('That posting slot has passed. Ask for a new decision.', 409)
        fresh = self._decide(spend=True, slot=slot, auto=auto, only=idea_id)
        if not fresh.get('ok'):
            raise MarketError(fresh.get('reason') or 'That idea cannot be made now.', 409)
        self._update(decision['id'], status='replaced')
        return fresh

    def _still_valid(self, decision: dict) -> None:
        """A frozen decision may start only while its slot has not posted and (except a teaser, whose idea the
        long already used) its idea is still offered and still passes the safety checks."""
        now = self._now()
        post_at = parse_time(decision.get('post_at'))
        if post_at is None or post_at <= now:
            self._update(decision['id'], status='expired')
            raise MarketError('That posting slot has passed. Ask for a new decision.', 409)
        if decision.get('teaser_of'):
            return
        lane = decision.get('lane') if decision.get('lane') in LANES else None
        rows = self._safe_rows(lane, now)[0] if lane else []
        if not any(row.get('id') == decision.get('idea_id') for row in rows):
            self._update(decision['id'], status='expired')
            raise MarketError('That idea is no longer on the list (made, skipped or failed its safety check). '
                              'Ask for a new decision.', 409)

    def _recheck(self, decision: dict, now: datetime) -> None:
        """A timely long idea (in the news, or an anniversary) is checked on YouTube again when its check is
        more than 2 days old (counted in the 8 a day); if it now reads as a Shorts fad it is not made long."""
        flags = decision.get('flags') or {}
        if decision.get('kind') != 'long' or not (flags.get('spike') or flags.get('anniversary')):
            return
        query = decision.get('query')
        if not query or self.gaps.get(query, RECHECK_DAYS) is not None:
            return
        youtube = self._youtube()
        if youtube is None:
            return
        today = self.ledger.today()
        if today['exhausted'] or today['searches'] >= YT_CHECKS_PER_DAY:
            return
        try:
            gap = scan.checked_gap(youtube, query, now, self.gaps, refresh=True, titles=self.titles)
        except (DiscoveryError, OSError, ValueError) as exc:
            log.info('The timely re-check failed (%s).', type(exc).__name__)
            return
        if isinstance(gap, dict) and gap.get('fad'):
            note = 'It now looks like a Shorts fad: never made long.'
            self._update(decision['id'], status='blocked', note=note)
            raise MarketError(note, 409)

    # ------------------------------------------------------------------------------------------- daily tick
    def tick(self) -> dict:
        """Once per Pacific day, after settings.hour (local time): sync the channel, costs and feeds, then decide
        the due slot (and start it when auto_make is on). Each step is isolated; logs hold safe text only."""
        if not self.lock.acquire(blocking=False):
            return {'ran': False, 'reason': 'busy'}
        try:
            now = self._now()
            settings = self.settings()
            day = quota.pacific_date(now)
            if self._state().get('last_tick') == day:
                return {'ran': False, 'reason': 'already ran today'}
            if not settings['auto_daily']:
                return {'ran': False, 'reason': 'daily decisions are off'}
            if self.local(now).hour < settings['hour']:
                return {'ran': False, 'reason': 'before the daily hour'}
            self._set_state(last_tick=day)   # first: a crash half-way never repeats a day's spending
            report = {'ran': True, 'date': day, 'steps': {}}
            self._step(report, 'own', self.sync_own)
            self._step(report, 'costs', self._sync_costs)
            self._step(report, 'feeds', lambda: self._feeds(now))
            decision = self._step(report, 'decide', lambda: self._tick_decide(settings))
            report['decision_id'] = decision.get('id') if isinstance(decision, dict) else None
            if settings['auto_make'] and isinstance(decision, dict) and decision.get('ok') and decision.get('id'):
                self._step(report, 'make', lambda: self.make(decision['id'], auto=True))
            return report
        finally:
            self.lock.release()

    @staticmethod
    def _step(report: dict, name: str, call):
        try:
            result = call()
        except MarketError as exc:
            report['steps'][name] = str(exc)
            return None
        except Exception as exc:  # noqa: BLE001 - one failed step never stops the others
            log.warning('Market tick step %s failed (%s).', name, type(exc).__name__)
            report['steps'][name] = f'failed ({type(exc).__name__})'
            return None
        if isinstance(result, dict) and isinstance(result.get('run'), dict):
            report['steps'][name] = 'started'
        elif isinstance(result, dict):
            report['steps'][name] = result.get('reason') or ('ok' if result.get('ok', True) else 'not ok')
        else:
            report['steps'][name] = 'ok'
        return result

    def _tick_decide(self, settings: dict) -> dict:
        """Decide the due slot that posts first. A slot the stock buffer blocks is passed over for the next due
        one; a teaser whose long video is not finished yet waits while a later tick can still make it."""
        now = self._now()
        reasons = []
        stock = self.stock()
        ctx = None
        for slot in self._due_slots():
            why = self._stock_why(slot['make_kind'], stock)
            if why:
                reasons.append(why)
                continue
            pending = self._pending(slot)
            if pending is not None:
                return {'ok': True, **pending}
            if slot['kind'] == 'teaser':
                ctx = ctx or self._context(now)
                left = parse_time(slot['post_at']) - now
                if self._teaser(slot, ctx, now) is None and left > timedelta(hours=TEASER_WAIT_HOURS):
                    reasons.append('the teaser waits for its long video to finish')
                    continue
            return self._decide(spend=True, slot=slot, auto=settings['auto_make'])
        return {'ok': False, 'reason': reasons[0] if reasons else 'no slot is due today'}

    def _feeds(self, now: datetime) -> dict:
        """Two or three free Wikipedia feed calls a day: most-read (yesterday) and round anniversaries ahead.
        Most-read titles that read as a case are added to the fear list, where they wait for the gate."""
        today = now.date()
        titles = feeds.mostread(today - timedelta(days=1), self.fetch, cache=self.feed_cache)
        rows, _ = self._safe_rows('core', now)
        feeds.anniversary_hits({str(row.get('wiki_title') or '') for row in rows} - {''}, today, self.fetch,
                               cache=self.feed_cache)
        known = {feeds.canonical(row.get('wiki_title') or row.get('topic')) for row in rows}
        # Titles sent to the gate before are remembered (the gate deletes what it rejects), so the same failing
        # most-read titles never take the day's places again; list pages ('Deaths in 2026') are never cases.
        seen = self._state().get('news_seen')
        seen = seen if isinstance(seen, dict) else {}
        cutoff = (today - timedelta(days=NEWS_MEMORY_DAYS)).isoformat()
        seen = {key: day for key, day in seen.items() if isinstance(day, str) and day >= cutoff}
        news = []
        for title in titles:
            if len(news) >= NEWS_PER_DAY:
                break
            key = feeds.canonical(title)
            if (key in known or key in seen or NEWS_SKIP.search(str(title).strip())
                    or not topicbank.CASE_WORDS.search(title)):
                continue
            seen[key] = today.isoformat()
            pillar, form = self._guess(title)
            news.append({'topic': title[:120], 'wikipedia': title, 'pillar': pillar, 'format': form,
                         'angle': f'What the record shows about {title}'[:200], 'hook_promise': '', 'payoff': '',
                         'timing': 'timely', 'lane': 'experiment', 'hookability': 6, 'demand_guess': 6, 'fit': 6,
                         'sensitive': True, 'evidence': []})
        self._set_state(news_seen=dict(sorted(seen.items(), key=lambda item: item[1])[-500:]))
        if news:
            self.topics.add(CORE_NICHE, news, source='discover', genre='fear')
            self._check(CORE_NICHE)
        return {'ok': True, 'reason': f'{len(titles)} most-read titles; {len(news)} sent to the safety check'}

    @staticmethod
    def _guess(title: str) -> tuple[str, str]:
        text = title.casefold()
        if re.search(r'murder|kill|homicid', text):
            return 'unsolved murders', 'unsolved_case'
        if re.search(r'disappear|missing|vanish', text):
            return 'disappearances', 'disappearance'
        if re.search(r'haunt|ghost|spirit|poltergeist', text):
            return 'hauntings and haunted places', 'haunted_place'
        if re.search(r'legend|myth|cryptid|creature|monster|folklore|curse', text):
            return 'legends and cryptids', 'legend_origin'
        return 'unexplained deaths and survival', 'historical_mystery'

    # ------------------------------------------------------------------------------------------- own channel
    def sync_own(self) -> dict:
        """Find new uploads on the owner's channel (2-3 units), link sure matches to their runs and mark them
        posted; keep the unsure ones as questions for the page."""
        if not self.own.channel():
            return {'ok': True, 'reason': 'no channel link set'}
        try:
            uploads = self.own.uploads()
        except OwnError as exc:
            return {'ok': False, 'reason': str(exc)}
        auto, ask = self.own.match(uploads, self._runs())
        views = {upload['video_id']: upload.get('views') for upload in uploads}
        for pair in auto:
            self._link_pair(pair, views.get(pair['video_id']))
        self._set_state(questions=[{key: pair.get(key) for key in ('video_id', 'run_id', 'number', 'kind', 'title',
                                                                    'run_title', 'published')} for pair in ask][:10])
        self.own.bucketize()
        return {'ok': True, 'reason': f'{len(auto)} upload(s) linked, {len(ask)} to confirm'}

    def _link_pair(self, pair: dict, views=None) -> dict:
        decision = next((row for row in self._decisions() if row.get('run_id') == pair['run_id']), None) or {}
        meta = {'genre': decision.get('genre'), 'pillar': decision.get('arm_pillar'), 'minutes': decision.get('minutes'),
                'angle': decision.get('angle'), 'series': decision.get('series'), 'idea_id': decision.get('idea_id'),
                'decision_id': decision.get('id'), 'posted_at': pair.get('published')}
        if views is not None:
            meta['views'] = views
        row = self.own.link(pair['run_id'], pair['number'], pair['video_id'], pair['kind'], meta)
        try:
            self.autopilot.mark_posted(pair['run_id'], pair['number'])
        except Exception as exc:  # noqa: BLE001 - linked anyway; the run may be gone from memory
            log.info('A linked run could not be marked posted (%s).', type(exc).__name__)
        return row

    def confirm(self, video_id: str, run_id: str, yes: bool) -> dict:
        """The owner's answer to 'Is this upload that run's video?'."""
        questions = self._state().get('questions') or []
        pair = next((item for item in questions if isinstance(item, dict) and item.get('video_id') == video_id
                     and item.get('run_id') == run_id), None)
        if pair is None:
            raise MarketError('That question was already answered.', 404)
        if yes:
            try:
                self._link_pair(pair)
            except OwnError as exc:
                raise MarketError(str(exc), exc.status) from None
        self._set_state(questions=[item for item in questions if item is not pair])
        return {'ok': True}

    def link(self, run_id: str, number: int, url: str) -> dict:
        """The owner pasted the upload link of a run's video: link it and mark it posted."""
        run = self._snapshot(run_id) if isinstance(run_id, str) else None
        item = next((item for item in (run or {}).get('shorts') or [] if isinstance(item, dict)
                     and item.get('index') == number), None)
        if item is None or item.get('status') != 'ready':
            raise MarketError('That video is not ready.', 404)
        kind = 'long' if item.get('kind') == 'long' else 'shorts'
        try:
            row = self._link_pair({'run_id': run_id, 'number': number, 'video_id': url, 'kind': kind})
        except OwnError as exc:
            raise MarketError(str(exc), exc.status) from None
        return {'ok': True, 'video_id': row.get('video_id')}

    # ------------------------------------------------------------------------------------------- page
    def learning(self) -> dict:
        """'Is learning helping?': Spearman of frozen final vs R against frozen market_only vs R (6+ outcomes)."""
        try:
            outcomes = self.own.outcomes()
            rewards = self.own.rewards()
        except Exception:  # noqa: BLE001
            outcomes, rewards = [], {}
        frozen = {row['id']: row for row in self._decisions()}
        pairs = [(frozen[item['decision_id']], item['r']) for item in outcomes
                 if item.get('decision_id') in frozen and _number(frozen[item['decision_id']].get('final')) is not None
                 and _number(frozen[item['decision_id']].get('market_only')) is not None]
        result = {'outcomes': len(pairs), 'helps': None, 'line': ''}
        if len(pairs) < LEARN_MIN:
            more = LEARN_MIN - len(pairs)
            result['text'] = f"Learning: {more} more posted video{'s' if more != 1 else ''} needed"
        else:
            r = [value for _, value in pairs]
            learned = score.spearman([row['final'] for row, _ in pairs], r)
            market = score.spearman([row['market_only'] for row, _ in pairs], r)
            helps = learned is not None and market is not None and learned >= market + 0.1
            result.update(helps=helps, text=f"Learning helps: {'yes' if helps else 'not yet'}")
        arms = {}
        for key, values in rewards.items():
            if isinstance(key, tuple) and len(key) == 3 and key[0] == 'pillar' and key[1]:
                arms.setdefault(str(key[1]).casefold(), []).extend(values)
        arms = {name: statistics.fmean(values) for name, values in arms.items() if len(values) >= 3}
        if len(arms) >= 2:
            best, worst = max(arms, key=arms.get), min(arms, key=arms.get)
            if arms[best] > arms[worst]:
                name = 'Strange science' if best == score.EXPLORE else best.capitalize()
                other = 'strange science' if worst == score.EXPLORE else worst
                result['line'] = f'{name} do better than {other} so far'
        return result

    def status(self) -> dict:
        """Everything the 'Let the app decide' card shows besides the preview, from local data only."""
        now = self._now()
        settings = self.settings()
        plan = self.plan(14)
        stock = self.stock()
        options = self._options()
        budget = self.ledger.today()
        daily, weekly = self._caps()
        banners = []
        if stock['banner']:
            banners.append(stock['banner'])
        claude = self._engine() is not None
        if not claude:
            banners.append('Claude is off: decisions are shown, but no video can be started.')
        if options and not options.get('presenter') and not options.get('long_footage'):
            banners.append('No stock-footage key and no presenter: only Shorts can be made.')
        if budget.get('exhausted'):
            banners.append('The YouTube quota is used up for today; ideas are not checked on YouTube until tomorrow.')
        try:
            if '@' in topicbank.wiki_contact():
                banners.append('WIKI_CONTACT looks like a personal e-mail: it is not sent. Use a channel link or '
                               'leave it empty.')
        except Exception:  # noqa: BLE001
            pass
        next_slot = next((slot for slot in plan if not slot.get('run_id')), None)
        why_not = 'Claude is off.' if not claude else ''
        if not why_not and next_slot is not None:
            why_not = self._stock_why(next_slot['make_kind'], stock)
        if not why_not:
            long = next_slot is not None and next_slot['make_kind'] == 'long'
            why_not = self._money_why(self.estimate({'kind': 'long' if long else 'shorts', 'minutes': 15}))
        done = [row for row in self._decisions() if row.get('status') == 'ready' and _number(row.get('cost')) is not None]
        cost = {'runs': len(done),
                'per_video': round(statistics.fmean(row['cost'] for row in done), 2) if done else None}
        cost['offer_auto_make'] = len(done) >= 3 and not settings['auto_make']
        return {'settings': settings, 'next': self.public(self._pending(next_slot)), 'plan': plan, 'stock': stock,
                'learning': self.learning(), 'banners': banners, 'questions': self._state().get('questions') or [],
                'channel_set': settings['channel_set'], 'can_make': not why_not, 'why_not': why_not, 'cost': cost,
                'budget': {'units': budget['units'], 'limit_units': budget['limit_units'],
                           'searches': budget['searches'], 'limit_searches': budget['limit_searches'],
                           'all_modules': budget['all_modules'], 'ceiling': budget['ceiling'],
                           'exhausted': budget['exhausted'], 'dollars_day': budget['dollars_day'],
                           'dollars_week': budget['dollars_week'], 'daily_dollars': daily,
                           'weekly_dollars': weekly},
                'warming': self.warming(), 'checked_at': stamp(now)}

    def skip(self, idea_id: str, lane: str) -> dict:
        """Skip an idea in its lane's list (it can be brought back on the ideas page), then a new preview."""
        if lane not in LANES:
            raise MarketError("lane must be 'core' or 'explore'.", 422)
        if not isinstance(idea_id, str) or not IDEA_ID.fullmatch(idea_id):
            raise MarketError('That idea was not found.', 404)
        try:
            self.topics.set_status(LANES[lane][0], idea_id, 'skipped')
        except topicbank.TopicError as exc:
            raise MarketError(str(exc), exc.status) from None
        for row in self._decisions():
            if row.get('idea_id') == idea_id and row.get('status') == 'decided' and not row.get('run_id'):
                self._update(row['id'], status='skipped')
        return self.preview()

    def winner(self, decision_id: str, angle: str, thumb: str | None = None) -> dict:
        """A Test & Compare result: the winning angle (and thumbnail recipe) learn +0.5, the others -0.25."""
        decision = self._find(decision_id) if isinstance(decision_id, str) else None
        if decision is None:
            raise MarketError('That decision was not found.', 404)
        try:
            self.own.winner({'id': decision['id'], 'angle': decision.get('angle'), 'angles': decision.get('angles'),
                             'thumb': decision.get('thumb'), 'thumbs': decision.get('thumbs')}, angle, thumb)
        except OwnError as exc:
            raise MarketError(str(exc), exc.status) from None
        return {'ok': True}


# ----------------------------------------------------------------------------------------------- ticker
class MarketTicker:
    """A daemon thread ('market-tick') that calls brain.tick() every `interval` seconds until stopped."""

    def __init__(self, brain: MarketBrain, interval: float = 600, delay: float = 0):
        """delay: seconds before the first tick (the app waits a minute after it starts)."""
        self.brain = brain
        self.interval = max(0.01, float(interval))
        self.delay = max(0.0, float(delay))
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self._stop.clear()
        self.thread = threading.Thread(target=self._run, name='market-tick', daemon=True)
        self.thread.start()

    def _run(self) -> None:
        if self.delay and self._stop.wait(self.delay):
            return
        while not self._stop.is_set():
            try:
                self.brain.tick()
            except Exception as exc:  # noqa: BLE001 - the ticker never dies
                log.warning('The market tick failed (%s).', type(exc).__name__)
            if self._stop.wait(self.interval):
                break

    def stop(self, timeout: float = 5) -> None:
        self._stop.set()
        thread = self.thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)


# ----------------------------------------------------------------------------------------------- command line
def cli_make(brain: MarketBrain) -> dict:
    """What `--make` does: an unattended start, so the same rules as the daily tick hold. It refuses unless
    the owner turned automatic making on, makes only the slot that is due, and never starts a sensitive case
    (make(auto=True))."""
    if not brain.settings()['auto_make']:
        raise MarketError('Automatic making is off. Turn on "Also start the video automatically" in the app, '
                          'or click Make there.', 409)
    return brain.make(auto=True)


def main(argv=None) -> int:
    """python -m market.brain [--decide] [--make]: for Windows Task Scheduler, only while the app is closed
    (the app's own ticker does this when it is open)."""
    parser = argparse.ArgumentParser(description='Let the market brain decide (and optionally make) the next video.')
    parser.add_argument('--decide', action='store_true', help='Decide the next video (may use YouTube quota).')
    parser.add_argument('--make', action='store_true', help='Also start it and wait until it is ready.')
    parser.add_argument('--warm', action='store_true',
                        help='First fill thin idea lists for free (Wikipedia, one search a day; never Claude).')
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    from autopilot import AutopilotService  # noqa: PLC0415 - heavy; only the command line needs it
    from local_runtime import ROOT  # noqa: PLC0415
    service = AutopilotService(ROOT / 'outputs')
    if '@' in topicbank.wiki_contact():   # a personal e-mail is never sent to Wikipedia
        service.topics.contact = ''
    brain = MarketBrain(service.root / 'market', service.topics, service, service.youtube_factory,
                        engine_factory=service.engine_factory)
    try:
        if args.warm:
            try:
                for note in brain.warm()['notes']:
                    print(f'[MARKET] {note}')
            except MarketError as exc:
                print(f'[MARKET] {exc}', file=sys.stderr)
        if args.make:
            try:
                result = cli_make(brain)
            except MarketError as exc:
                print(f'[MARKET] {exc}', file=sys.stderr)
                return 1
            print(f"[MARKET] Started: {result['decision'].get('reason')}")
            run_id = result['run']['id']
            while True:
                run = service.snapshot(run_id)
                if run['status'] in STILL:
                    break
                time.sleep(5)
            print(f"[MARKET] {run['message']}")
            return 0 if run['status'] in ('ready', 'waiting') else 1  # Waiting: the plan is on the website, ready to be read.
        decision = brain.decide(spend=True) if args.decide else brain.preview()
        print(f"[MARKET] {decision.get('reason')}")
        if not decision.get('ok') and not args.warm:
            print('[MARKET] Run again with --warm to fill the idea lists for free first.')
        return 0 if decision.get('ok') else 1
    finally:
        service.close()


if __name__ == '__main__':
    raise SystemExit(main())
