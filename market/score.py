"""The market brain's scoring (DESIGN section 2-5): pure functions, no I/O, no network, no RNG (deterministic).

Every part is a number from 0 to 1. A part that is missing (no key, no quota, too little own data) is None and
drops out, and the other weights renormalise, so a dead API never blocks a decision.

Own-channel rewards R are in [-2, 2] (market.own). Reward dicts may be keyed the way OwnChannel.rewards() keys
them, e.g. ('pillar', 'disappearances', 'long'), ('angle', 'what really happened'), ('minutes', 15),
('genre', 'fear'), or by the bare arm name ('what really happened', 15, 'fear'): both are read.

Nothing here turns a YouTube number into text: reason_line() quotes Wikipedia readers and the channel's own
results only, and describes YouTube evidence in words.
"""
from __future__ import annotations

import math
import re
import statistics

WEIGHTS = {'bank': .45, 'yt': .35, 'own': .20}
BONUS = {'promo': .10, 'series': .05, 'spike': .05, 'anniversary': .08}
OWN_BONUSES = ('promo', 'series')       # Made from the channel's own results: left out of market_only.
MIN_OWN = 3                             # Outcomes an arm needs before it counts as the 'own' part.
L_MIN, L_MAX, L_GAIN, L_PRIOR = 0.7, 1.3, 0.3, 3

FIFTEEN_UNTIL = 5                       # Long videos made before anything but 15 minutes is tried.
MINUTES = (10, 15, 20)
MINUTE_PREFERENCE = (15, 20, 10)        # Tie-break when arms are equal.
LONG_DOC, TWENTY_DOC, TWENTY_DEMAND, TWENTY_WIKI = 0.5, 0.8, 0.5, 30_000
ANGLE_TRIES = 2                         # An angle used fewer times than this is tried before learning decides.
FEAR_SHARE, FEAR_FLOOR, FEAR_CAP, FEAR_LEARN_AFTER = 0.8, 0.6, 0.9, 10
ANNIVERSARIES = (50, 75, 100, 125, 150)
ANNIVERSARY_DAYS = (10, 40)
ANNIVERSARY_MIN_AGE = 75
REASON_CHARS = 140
NOT_CHECKED = '(not checked on YouTube today)'

EXPLORE = 'explore'                     # The pillar key of the explainer lane (6 fear pillars + this = 7 arms).
RECORD_ANGLE = 'caught on record'
# Only an idea with a real recording behind it may promise one.
RECORD_WORDS = re.compile(r'\b(?:recordings?|recorded|tapes?|taped|broadcast\w*|signals?|photo(?:graph\w*|s)?|'
                          r'film\w*)\b', re.I)

# Title angles per format (a hint to the script writer; every promise must pay off). At most 6 each.
ANGLES: dict[str, list[str]] = {
    'unsolved_case': ['nobody knows', 'what really happened', RECORD_ANGLE],
    'disappearance': ['vanished without a trace', 'the last sighting', 'what really happened', RECORD_ANGLE],
    'haunted_place': ['inside the place', 'the truth behind', RECORD_ANGLE],
    'solved_case_twist': ['what really happened', 'solved after decades'],
    'legend_origin': ['the truth behind', 'the legend of'],
    'true_encounter': ['what really happened', 'the truth behind', RECORD_ANGLE],
    'recording_or_letter': [RECORD_ANGLE, 'nobody knows', 'what really happened'],
    'ranked_unexplained': ['nobody knows', 'the truth behind'],
    'survival_ordeal': ['the last sighting', 'what really happened'],
    'historical_mystery': ['nobody knows', 'what really happened', 'the truth behind'],
    'explainer': ['how', 'why'],
}
FEAR_FORMATS = frozenset(name for name in ANGLES if name != 'explainer')
FEAR_DEFAULT_FORMAT = 'unsolved_case'

# Playlist names: one per fear pillar, one for the explore lane.
SERIES: dict[str, str] = {
    'disappearances': 'Vanished Without a Trace',
    'unsolved murders': 'Unsolved Murders of the Past',
    'hauntings and haunted places': 'Haunted Places',
    'legends and cryptids': 'Legends Explained',
    'historical true crime (solved)': 'Solved After Decades',
    'unexplained deaths and survival': 'Unexplained Deaths',
    EXPLORE: 'Strange Science',
}
# A fear idea whose pillar is not one of the six still gets a playlist, from its format.
FORMAT_SERIES = {
    'disappearance': 'disappearances', 'haunted_place': 'hauntings and haunted places',
    'legend_origin': 'legends and cryptids', 'solved_case_twist': 'historical true crime (solved)',
    'survival_ordeal': 'unexplained deaths and survival', 'true_encounter': 'hauntings and haunted places',
}
FEAR_FALLBACK_PILLAR = 'unexplained deaths and survival'

PILLAR_WINDOW, PILLAR_EARLY = 10, 6      # No pillar over a third of the last 10 videos (this one included).

TITLE_WORDS, TITLE_CHARS = 5, 30
TITLE_YEAR = re.compile(r'(?<!\d)(?:1[5-9]\d\d|20\d\d)s?(?!\d)')
DIGIT = re.compile(r'\d')


# ----- small helpers ---------------------------------------------------------------------------------------

def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _number(value) -> float | None:
    """A finite number, or None (bools are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _values(rewards) -> list[float]:
    """The finite numbers of a reward list (anything else is ignored)."""
    if not isinstance(rewards, (list, tuple)):
        return []
    return [number for number in map(_number, rewards) if number is not None]


def _arm(table, *keys) -> list[float]:
    """The rewards of the first key the table holds (None for a table that is not a dict)."""
    if not isinstance(table, dict):
        return []
    for key in keys:
        if key in table:
            return _values(table[key])
    return []


def genre_of(row: dict) -> str:
    """'fear' or 'explainer' for a bank row."""
    if row.get('genre') in ('fear', 'explainer'):
        return row['genre']
    return 'fear' if row.get('format') in FEAR_FORMATS else 'explainer'


def arm_pillar(row: dict, genre: str | None = None) -> str:
    """The pillar arm of a row: the casefolded fear pillar, or EXPLORE for every explainer idea."""
    if (genre or genre_of(row)) != 'fear':
        return EXPLORE
    return str(row.get('pillar') or '').strip().casefold()


def wiki_median(row: dict) -> float | None:
    """Wikipedia readers a month from the bank's evidence (None when the gate has not measured it)."""
    evidence = row.get('evidence') if isinstance(row.get('evidence'), dict) else {}
    wiki = evidence.get('wiki') if isinstance(evidence.get('wiki'), dict) else {}
    return _number(wiki.get('median'))


def wiki_spike(row: dict, today=None) -> bool:
    """True only for a RECENT news spike in the bank's Wikipedia evidence. The bank's `spike` means one month of
    the last 12 had over 5x the median readers, which may be up to a year old, so on its own it is not news. It
    counts only when the evidence also names the spike's month (`spike_month`, 1-12) and that month is this one
    or the one before (`today`: a date or datetime; None = never)."""
    evidence = row.get('evidence') if isinstance(row.get('evidence'), dict) else {}
    wiki = evidence.get('wiki') if isinstance(evidence.get('wiki'), dict) else {}
    if wiki.get('spike') is not True or today is None:
        return False
    month = wiki.get('spike_month')
    if isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12:
        return False
    return month in (today.month, (today.month - 2) % 12 + 1)


# ----- parts -----------------------------------------------------------------------------------------------

def combine(parts: dict[str, float | None]) -> float:
    """The weighted mean of the parts that are present (WEIGHTS; other keys are ignored), from 0 to 1."""
    total = weight = 0.0
    for name, w in WEIGHTS.items():
        value = _number((parts or {}).get(name))
        if value is not None:
            total += w * clamp(value)
            weight += w
    return clamp(total / weight) if weight else 0.0


def yt_part(gap: dict | None) -> float | None:
    """(0.5 demand + 0.35 room + 0.15 (1 - crowd)), times 0.6 for a saturated topic; None with no scan."""
    if not isinstance(gap, dict):
        return None
    demand, room, crowd = (_number(gap.get(name)) for name in ('demand_yt', 'room', 'crowd'))
    if demand is None or room is None or crowd is None:
        return None
    value = 0.5 * clamp(demand) + 0.35 * clamp(room) + 0.15 * (1 - clamp(crowd))
    return clamp(value * (0.6 if gap.get('saturated') is True else 1.0))


def own_part(rewards: list[float]) -> float | None:
    """median(R) / 4 + 0.5 for an arm with at least 3 outcomes, else None."""
    values = _values(rewards)
    if len(values) < MIN_OWN:
        return None
    return clamp(statistics.median(values) / 4 + 0.5)


def arm_multiplier(rewards: list[float]) -> float:
    """1 + 0.3 tanh(mean R) n / (n + 3), within [0.7, 1.3]: one lucky video moves it by 7.5% at most."""
    values = _values(rewards)
    if not values:
        return 1.0
    n = len(values)
    return clamp(1 + L_GAIN * math.tanh(statistics.fmean(values)) * n / (n + L_PRIOR), L_MIN, L_MAX)


def pillar_rewards(row: dict, rewards, kind: str) -> list[float]:
    """The pillar x kind rewards of a row: `rewards` is that list itself, or a dict shaped like
    OwnChannel.rewards() (key ('pillar', pillar, kind)), or {'pillar_kind': [...]}."""
    if isinstance(rewards, (list, tuple)):
        return _values(rewards)
    pillar = arm_pillar(row)
    found = _arm(rewards, ('pillar', pillar, kind), (pillar, kind), 'pillar_kind')
    if found or not isinstance(rewards, dict) or not pillar:
        return found
    # Own rows store the pillar as written: match ('pillar', 'Disappearances', kind) too, merging casings.
    merged = []
    for key, values in rewards.items():
        if (isinstance(key, tuple) and len(key) == 3 and key[0] == 'pillar' and key[2] == kind
                and str(key[1] or '').strip().casefold() == pillar):
            merged += _values(values)
    return merged


def anniversary_ok(years: int, days_ahead: int) -> bool:
    """A round anniversary 10-40 days ahead, of a case at least 75 years old (documentary tone only)."""
    return (years in ANNIVERSARIES and years >= ANNIVERSARY_MIN_AGE
            and ANNIVERSARY_DAYS[0] <= days_ahead <= ANNIVERSARY_DAYS[1])


def bonuses(row: dict, flags: dict) -> list[str]:
    """The bonus names that apply, from the brain's flags. (The brain sets 'spike' from a recent most-read
    match or a recent bank spike, wiki_spike(row, today); a bank spike of unknown age is not news.)"""
    flags = flags if isinstance(flags, dict) else {}
    return [name for name in BONUS if flags.get(name)]


def score_idea(row: dict, gap: dict | None, rewards, flags: dict) -> tuple[float, float, dict]:
    """(final, market_only, parts) for one bank row.

    final = clamp(combine(bank, yt, own) * L_pillar_kind + bonus). market_only = clamp(combine(bank, yt) +
    the market bonuses), with L = 1 and no own-derived bonus (promo, series): both are frozen at decision time
    so 'is learning helping?' can be checked honestly later.

    flags: {'kind': 'long' | 'shorts', 'promo', 'series', 'spike', 'anniversary'} (truthy = applies)."""
    flags = flags if isinstance(flags, dict) else {}
    kind = 'shorts' if flags.get('kind') == 'shorts' else 'long'
    arm = pillar_rewards(row, rewards, kind)
    parts = {'bank': clamp((_number(row.get('score')) or 0.0) / 100), 'yt': yt_part(gap), 'own': own_part(arm)}
    multiplier = arm_multiplier(arm)
    names = bonuses(row, flags)
    bonus = sum(BONUS[name] for name in names)
    market_bonus = sum(BONUS[name] for name in names if name not in OWN_BONUSES)
    final = clamp(combine(parts) * multiplier + bonus)
    market_only = clamp(combine({'bank': parts['bank'], 'yt': parts['yt']}) + market_bonus)
    shown = {name: (None if value is None else round(value, 4)) for name, value in parts.items()}
    shown.update(L=round(multiplier, 4), bonus=round(bonus, 4), bonuses=names, n_own=len(arm))
    return round(final, 4), round(market_only, 4), shown


# ----- guardrails ------------------------------------------------------------------------------------------

def series_of(row: dict, genre: str) -> str:
    """The playlist for a row: by fear pillar, else by format; every explainer idea is Strange Science."""
    if genre != 'fear':
        return SERIES[EXPLORE]
    pillar = arm_pillar(row, 'fear')
    if pillar in SERIES and pillar != EXPLORE:
        return SERIES[pillar]
    return SERIES[FORMAT_SERIES.get(row.get('format'), FEAR_FALLBACK_PILLAR)]


def _entry_pillar(entry) -> str:
    if isinstance(entry, dict):
        if entry.get('genre') not in (None, '', 'fear'):
            return EXPLORE
        return str(entry.get('pillar') or '').strip().casefold()
    return str(entry or '').strip().casefold()


def guard_ok(row: dict, recent: list[dict], pillars10: list[str], *, kind: str = 'long', auto: bool = True,
             fad: bool | None = None) -> str:
    """'' when the row may fill this slot, else a short reason it was skipped.

    recent: the latest videos or decisions, oldest first, each {pillar, series, kind, genre}. pillars10: the
    pillars of the last 10 videos. kind: the slot being filled. auto: no owner click (sensitive ideas need one).
    fad: the YouTube fad flag (None reads row['fad'])."""
    recent = [entry for entry in (recent or []) if isinstance(entry, dict)]
    genre = genre_of(row)
    pillar = arm_pillar(row, genre)
    if row.get('close_to'):
        return 'too close to a video already made'
    if auto and row.get('sensitive') is True:
        return 'sensitive: the owner has to choose it'
    if kind == 'long':
        if (row.get('fad') is True) if fad is None else fad:
            return 'a Shorts fad: never made long'
        last_long = next((entry for entry in reversed(recent) if entry.get('kind', 'long') == 'long'), None)
        if last_long is not None and pillar and _entry_pillar(last_long) == pillar:
            return 'same pillar as the last long video'
    # The window AFTER this video: the last 9 plus this one. No pillar may hold more than a third of it (a short
    # history counts as 6 videos, so the first few may repeat a pillar twice, never three times).
    last9 = [_entry_pillar(entry) for entry in list(pillars10 or [])[-(PILLAR_WINDOW - 1):]]
    if pillar and 3 * (last9.count(pillar) + 1) > max(len(last9) + 1, PILLAR_EARLY):
        return 'pillar is over a third of the last 10 videos'
    series = row.get('series') or series_of(row, genre)
    if len(recent) >= 2 and all(entry.get('series') == series for entry in recent[-2:]):
        return 'third video in a row from this series'
    return ''


# ----- shape -----------------------------------------------------------------------------------------------

def choose_minutes(row: dict, gap: dict | None, long_count: int, minute_rewards: dict) -> int:
    """10, 15 or 20 minutes for a long video.

    A thin idea or one with documentation under 0.5 gets 10 (it cannot fill more). Otherwise 15 until 5 long
    videos are made. After that, once every bucket has 3 or more outcomes, the bucket with the best L wins;
    before that, 20 for a well documented idea with demand (YouTube demand >= 0.5, or with no scan at least 30k
    Wikipedia readers a month), else 15."""
    doc = _number(row.get('doc'))
    doc = 0.0 if doc is None else doc
    if row.get('thin') is True or doc < LONG_DOC:
        return 10
    if (long_count or 0) < FIFTEEN_UNTIL:
        return 15
    arms = {minutes: _arm(minute_rewards, minutes, ('minutes', minutes), str(minutes)) for minutes in MINUTES}
    if all(len(values) >= MIN_OWN for values in arms.values()):
        best = max(MINUTE_PREFERENCE, key=lambda m: (round(arm_multiplier(arms[m]), 9), -MINUTE_PREFERENCE.index(m)))
        return best
    demand = _number(gap.get('demand_yt')) if isinstance(gap, dict) else None
    if doc >= TWENTY_DOC:
        if demand is not None and demand >= TWENTY_DEMAND:
            return 20
        if demand is None and (wiki_median(row) or 0) >= TWENTY_WIKI:
            return 20
    return 15


def record_ok(row: dict) -> bool:
    """True when the idea's words name a real recording, tape, broadcast, signal, photograph or film."""
    words = ' '.join(str(row.get(name) or '') for name in ('about', 'angle', 'hook_promise'))
    return bool(RECORD_WORDS.search(words))


def angles_for(row: dict) -> list[str]:
    """The angles this row may use: its format's list (or its genre's default), 'caught on record' only with
    a real recording behind it."""
    genre = genre_of(row)
    names = ANGLES.get(row.get('format')) if genre == 'fear' else None
    if genre == 'fear' and not names:
        names = ANGLES[FEAR_DEFAULT_FORMAT]
    names = list(names or ANGLES['explainer'])
    if not record_ok(row):
        names = [name for name in names if name != RECORD_ANGLE]
    return names or list(ANGLES[FEAR_DEFAULT_FORMAT if genre == 'fear' else 'explainer'][:1])


def choose_angle(row: dict, angle_rewards: dict, uses: dict) -> str:
    """The least-used angle with fewer than 2 uses first (list order breaks ties); after that the best L."""
    names = angles_for(row)
    uses = uses if isinstance(uses, dict) else {}

    def used(name):
        count = _number(uses.get(name, uses.get(('angle', name), 0)))
        return int(count or 0)

    fresh = [name for name in names if used(name) < ANGLE_TRIES]
    if fresh:
        return min(fresh, key=lambda name: (used(name), names.index(name)))
    return max(names, key=lambda name: (round(arm_multiplier(_arm(angle_rewards, name, ('angle', name))), 9),
                                        -names.index(name)))


def explore_due(long_index: int, fear_share: float) -> bool:
    """True when long video number long_index (1, 2, 3 ...) belongs to the explore lane: every
    ceil(1 / (1 - fear_share))-th long; every 5th at 0.8. Rounding up means the explore share is never above
    1 - fear_share, so the fear floor (0.6: every 3rd long at most) always holds."""
    share = _number(fear_share)
    if share is None or not long_index or long_index < 1:
        return False
    share = clamp(share, FEAR_FLOOR, FEAR_CAP)
    every = max(1, math.ceil(1 / (1 - share) - 1e-9))
    return long_index % every == 0


def _genre_multiplier(table, genre: str) -> float:
    """The mean L of a genre's arms: the value is one reward list, or a list of reward lists (one per arm)."""
    keys = (genre, ('genre', genre)) + (('explore', ('genre', 'explore')) if genre == 'explainer' else ())
    value = next((table[key] for key in keys if isinstance(table, dict) and key in table), None)
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, (list, tuple)) for item in value):
        return statistics.fmean(arm_multiplier(item) for item in value)
    return arm_multiplier(value if isinstance(value, (list, tuple)) else [])


def fear_share(genre_rewards: dict, uploads: int) -> float:
    """0.8 until 10 own uploads, then 0.8 x mult(fear) / mult(explainer), within [0.6, 0.9]."""
    if (uploads or 0) < FEAR_LEARN_AFTER:
        return FEAR_SHARE
    fear, explore = _genre_multiplier(genre_rewards, 'fear'), _genre_multiplier(genre_rewards, 'explainer')
    return round(clamp(FEAR_SHARE * fear / explore, FEAR_FLOOR, FEAR_CAP), 4)


# ----- titles ----------------------------------------------------------------------------------------------

def title_tips(title: str) -> list[str]:
    """Local title rules (hypotheses from the 1of10 and vidIQ studies): 5 words or fewer, 30 characters or
    fewer, no question mark at the end, no digits except a year."""
    text = ' '.join(str(title or '').split())
    tips = []
    if len(text.split()) > TITLE_WORDS:
        tips.append(f'Use {TITLE_WORDS} words or fewer')
    if len(text) > TITLE_CHARS:
        tips.append(f'Keep it to {TITLE_CHARS} characters or fewer')
    if text.endswith('?'):
        tips.append('End without a question mark')
    if DIGIT.search(TITLE_YEAR.sub('', text)):
        tips.append('Use no numbers except a year')
    return tips


def rank_titles(titles: list[str]) -> list[str]:
    """The titles, best first: fewest broken rules, then shorter; equal ones keep their order. Blank and
    repeated titles are dropped."""
    seen, kept = set(), []
    for title in titles or []:
        text = ' '.join(str(title or '').split())
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            kept.append(text)
    return sorted(kept, key=lambda text: (len(title_tips(text)), len(text)))


# ----- words for the owner ---------------------------------------------------------------------------------

def readers(value: float) -> str:
    """35123 -> '35k', 812 -> '800', 1_250_000 -> '1.2M' (Wikipedia readers only)."""
    value = max(0.0, float(value))
    if value >= 1_000_000:
        return f'{value / 1_000_000:.1f}'.rstrip('0').rstrip('.') + 'M'
    if value >= 1000:
        return f'{round(value / 1000)}k'
    return str(int(round(value, -2) if value >= 100 else round(value)))


def _yt_words(decision: dict) -> tuple[int, str]:
    """(priority, YouTube evidence in words, never numbers). A warning (saturated, a Shorts fad, little demand)
    has priority 1, so it outlives the length cut; praise has 4. A Short never borrows the long-form check: its
    words come only from a gap given with it."""
    gap = decision.get('gap') if isinstance(decision.get('gap'), dict) else None
    if gap is not None:
        if gap.get('fad') is True:
            return 1, 'does better as a Short' if decision.get('kind') == 'shorts' else 'a Shorts fad on YouTube'
        if gap.get('saturated') is True:
            return 1, 'many recent videos, few hits'
        room, demand = _number(gap.get('room')), _number(gap.get('demand_yt'))
        if demand is not None and demand < 0.3:
            return 1, 'little demand on YouTube'
        if room is not None and room >= 0.6:
            return 4, 'small channels do well'
        if demand is not None and demand >= 0.7:
            return 4, 'long videos on it get watched'
        return 4, ''
    if decision.get('kind') == 'shorts':
        return 4, ''
    yt = _number((decision.get('parts') or {}).get('yt'))
    if yt is None:
        return 4, ''
    return (4, 'does well on YouTube') if yt >= 0.65 else (1, 'weak on YouTube') if yt <= 0.35 else (4, '')


def _yt_missing(decision: dict) -> bool:
    """A long video with no YouTube check today (Shorts are never checked, so they get no note)."""
    if decision.get('kind') == 'shorts':
        return False
    parts = decision.get('parts') if isinstance(decision.get('parts'), dict) else {}
    return _number(parts.get('yt')) is None and not isinstance(decision.get('gap'), dict)


def reason_line(decision: dict) -> str:
    """One plain line (140 characters or fewer) saying why: Wikipedia readers a month and the channel's own
    results only; YouTube evidence in words; '(not checked on YouTube today)' when there was no scan.

    decision: {topic, kind, minutes, series, angle, parts, flags, slot?, wiki_median?, evidence?, gap?}."""
    decision = decision if isinstance(decision, dict) else {}
    flags = decision.get('flags') if isinstance(decision.get('flags'), dict) else {}
    topic = ' '.join(str(decision.get('topic') or 'Next video').split())
    if decision.get('kind') == 'shorts':
        slot = decision.get('slot')
        slot = str(slot.get('kind') if isinstance(slot, dict) else slot or '').lower()
        shape = f'{slot} Short' if slot in ('teaser', 'test') else 'Short'
    else:
        minutes = _number(decision.get('minutes'))
        shape = f'long {int(minutes)} min' if minutes else 'long'
    head = ' · '.join(part for part in (topic, shape, str(decision.get('series') or '').strip()) if part)

    median = _number(decision.get('wiki_median'))
    if median is None:
        median = wiki_median(decision)
    clauses = []                                          # (priority, text), shown in this order
    if median is not None and median > 0:
        clauses.append((2, f'About {readers(median)} Wikipedia readers a month'))
    if flags.get('anniversary'):
        years = _number(flags.get('anniversary'))
        clauses.append((1, f'{int(years)} years on soon' if years and years > 1 else 'round anniversary soon'))
    if flags.get('spike'):
        clauses.append((1, 'in the news'))
    if flags.get('promo'):
        clauses.append((2, 'our Short on it did 3x our usual'))
    if flags.get('series'):
        clauses.append((3, 'this series beats our median'))
    rank, words = _yt_words(decision)
    if words:
        clauses.append((rank, words))
    if decision.get('angle'):
        clauses.append((3, f'trying "{decision["angle"]}"'))
    tail = f' {NOT_CHECKED}' if _yt_missing(decision) else ''

    limit = REASON_CHARS - len(tail)
    if len(head) + 1 > limit:                             # A very long topic: cut it, keep the note.
        head = head[:max(0, limit - 4)].rstrip() + '...'
    keep = list(clauses)
    while keep:
        line = f"{head}. {'; '.join(text for _, text in keep)}."
        if len(line) <= limit:
            return line + tail
        keep.remove(max(keep, key=lambda item: (item[0], clauses.index(item))))
    return f'{head}.{tail}'[:REASON_CHARS]


# ----- learning check --------------------------------------------------------------------------------------

def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    """Spearman's rank correlation (ties share their mean rank), over the pairs where both are numbers.
    None for fewer than 3 pairs or a side with no spread."""
    pairs = [(x, y) for x, y in zip(a or [], b or []) if _number(x) is not None and _number(y) is not None]
    if len(pairs) < 3:
        return None
    ra, rb = _ranks([x for x, _ in pairs]), _ranks([y for _, y in pairs])
    n = len(pairs)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if not va or not vb:
        return None
    return round(cov / (va * vb), 4)
