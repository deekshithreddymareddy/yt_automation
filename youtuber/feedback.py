"""The learning loop: what this channel's own viewers did with each video, turned into short, safe writer lessons.

Inputs (all optional; the loop uses whatever exists):
  * YouTube Studio CSV exports (Analytics > Advanced mode > Export current view > CSV, "Table data.csv"): views,
    watch time, average view duration, average percentage viewed, impressions, CTR, likes, subscribers. Headers are
    matched case- and punctuation-insensitively through an alias table (a few Studio languages included); the
    "Total" row and unknown columns are skipped. Pass files with --csv, or drop them into youtuber/data/studio/
    (those are moved to studio/imported/ and deleted after 30 days; files given with --csv are only read).
  * Public YouTube Data API statistics of the channel's own videos (views, likes, comments, publish time), read
    through discover.YouTube behind market.quota.MeteredYouTube: 1 unit per 50 videos, only when asked (--api) and
    only when YOUTUBE_API_KEY exists. The key is never printed, logged or stored.
  * The app's run records outputs/autopilot/*/run.json (title, genre, hook type, chapters, pacing, the script's
    voice metrics, typed retention) and the upload links in outputs/autopilot/market/own.json. Both are read only.

Outputs (atomic writes, only under youtuber/data/):
  * loop_rows.json: one row per known video: ids, kind, genre, features (enum labels and numbers) and outcomes.
  * lessons.json: per scope (kind:genre and kind:all) what worked and what did not for hooks, title patterns, title
    case, length, thumbnail style, the mid-video subscribe line and pacing; each with n, effect and a confidence that
    grows with sample size. Fewer than 3 videos on either side never makes a lesson.

Safety: lessons are rendered from fixed templates whose slots are enum labels and numbers only, so no title, comment
text or model output can ever reach the writer prompt. No titles, descriptions or names are stored anywhere.
Standard library only; no Claude calls, no installs, no GPU.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import unicodedata

log = logging.getLogger(__name__)

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DATA = PACKAGE / 'data'
GENRES_FILE = PACKAGE / 'genres.json'
VERSION = 1
RAW_DAYS = 30                 # imported raw CSVs are deleted after this many days (like market/own.py RAW_DAYS)
MIN_N = 3                     # videos needed on EACH side before any lesson exists
STRONG_N = 5                  # videos needed on the smaller side before a lesson can be "strong"
CONT_MIN_N = 8                # videos needed before a pacing (continuous) lesson
RHO_MIN = 0.5                 # |Spearman rho| needed for a pacing lesson
D_MIN = 0.3                   # |standardised effect| needed for a categorical lesson candidate
SHRINK = 4                    # confidence = n_min / (n_min + SHRINK) * min(1, |d| / D_FULL)
D_FULL = 0.8
CONF_ACTIVE = 0.3             # confidence a lesson needs to enter the prompt
MAX_ACTIVE = 5                # active lessons per scope
PROMPT_TOKENS_DEFAULT = 150   # ARCHITECTURE section 8: lessons <= 150 tokens
PROMPT_TOKENS_MAX = 250
TOKENS_PER_WORD = 1.35        # the owner's prompt budget measure
API_MAX_IDS = 200             # at most 4 units per update
SHORT_MAX_S = 180
KINDS = ('long', 'shorts')
VIDEO_ID = re.compile(r'[A-Za-z0-9_-]{11}')
RUN_ID = re.compile(r'[0-9a-f]{32}')
ENUM = re.compile(r'[a-z0-9_]{1,32}')
PROMPT_HEADER = "CHANNEL LESSONS (from this channel's own results; owner and safety rules always win):"

# ------------------------------------------------------------------------------------------------- Studio CSV
# Normalised header -> field. Normalising: accents removed, lower case, every non letter/digit run -> one space.
HEADER_ALIASES = {
    'video_id': ('content', 'video', 'video id', 'contenido', 'conteudo', 'inhalt', 'contenu', 'contenuto',
                 'id del video', 'id do video'),
    'title': ('video title', 'title', 'titulo del video', 'titulo do video', 'videotitel', 'titre de la video',
              'titolo del video'),
    'published': ('video publish time', 'publish time', 'published', 'upload date', 'video publish date',
                  'hora de publicacion del video', 'horario de publicacao do video',
                  'zeitpunkt der veroffentlichung des videos', 'heure de publication de la video'),
    'duration_s': ('duration', 'video duration', 'duracion', 'duracao', 'dauer', 'duree', 'durata'),
    'views': ('views', 'vistas', 'visualizaciones', 'visualizacoes', 'aufrufe', 'vues', 'visualizzazioni'),
    'watch_hours': ('watch time hours', 'watch time', 'tiempo de visualizacion horas', 'tempo de exibicao horas',
                    'wiedergabezeit stunden', 'duree de visionnage heures', 'tempo di visualizzazione ore'),
    'subs': ('subscribers', 'subscribers gained', 'net subscribers', 'suscriptores', 'inscritos', 'abonnenten',
             'abonnes', 'iscritti'),
    'avd_s': ('average view duration', 'avg view duration', 'duracion media de las visualizaciones',
              'duracion promedio de vistas', 'duracao media da visualizacao', 'durchschnittliche wiedergabedauer',
              'duree moyenne de visionnage', 'durata media di visualizzazione'),
    'avg_pct': ('average percentage viewed', 'avg percentage viewed', 'average percent viewed',
                'porcentaje medio visto', 'porcentaje promedio visto', 'porcentagem media visualizada',
                'durchschnittlich angesehener teil', 'durchschnittlich angesehener anteil',
                'pourcentage moyen regarde', 'percentuale media visualizzata'),
    'impressions': ('impressions', 'impresiones', 'impressoes', 'impressionen', 'impressioni'),
    'ctr': ('impressions click through rate', 'impressions ctr', 'ctr', 'click through rate',
            'porcentaje de clics de las impresiones', 'tasa de clics de las impresiones',
            'taxa de cliques de impressoes', 'klickrate der impressionen', 'taux de clics des impressions',
            'percentuale di clic sulle impressioni'),
    'likes': ('likes', 'me gusta', 'marcacoes gostei', 'mag ich', 'j aime', 'mi piace'),
    'comments': ('comments added', 'comments', 'comentarios anadidos', 'comentarios adicionados',
                 'hinzugefugte kommentare', 'commentaires ajoutes', 'commenti aggiunti'),
    'shares': ('shares', 'compartidos', 'compartilhamentos', 'geteilte inhalte', 'partages', 'condivisioni'),
}
ALIAS = {alias: field for field, aliases in HEADER_ALIASES.items() for alias in aliases}
UNIT_SUFFIXES = (' percent', ' pct', ' hours', ' horas', ' stunden', ' heures', ' ore')
TOTAL_WORDS = {'total', 'totals', 'gesamt', 'insgesamt', 'totale', 'totaal'}
MONTHS = {name: i for i, names in enumerate((
    ('jan', 'ene', 'janv', 'gen'), ('feb', 'fev', 'fevr'), ('mar', 'mars', 'marz'), ('apr', 'abr', 'avr'),
    ('may', 'mai', 'mayo', 'mag'), ('jun', 'juin', 'giu'), ('jul', 'juil', 'lug'), ('aug', 'ago', 'aout'),
    ('sep', 'sept', 'set'), ('oct', 'okt', 'out', 'ott'), ('nov',), ('dec', 'dic', 'dez')), start=1)
    for name in names}


def _norm(text) -> str:
    text = unicodedata.normalize('NFKD', str(text or '')).encode('ascii', 'ignore').decode('ascii')
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def header_field(header) -> str | None:
    """A Studio column header -> our field name, or None for a column we do not use."""
    key = _norm(header)
    if key in ALIAS:
        return ALIAS[key]
    for suffix in UNIT_SUFFIXES:
        if key.endswith(suffix) and key[:-len(suffix)] in ALIAS:
            return ALIAS[key[:-len(suffix)]]
    return None


def parse_number(text, decimal_comma: bool = False) -> float | None:
    """'1,234' -> 1234; '45.3%' -> 45.3; '45,3 %' -> 45.3; '1.234,5' -> 1234.5; '' / '-' -> None. decimal_comma
    (a semicolon CSV, as European Studio locales export): '1.234' -> 1234."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text) if math.isfinite(text) else None
    raw = str(text or '').strip()
    for mark in (' ', ' ', ' ', '%', "'"):
        raw = raw.replace(mark, '')
    if not raw or raw.lower() in {'-', '--', '—', '–', 'n/a', 'na'}:
        return None
    if ',' in raw and '.' in raw:
        raw = raw.replace(',', '') if raw.rfind('.') > raw.rfind(',') else raw.replace('.', '').replace(',', '.')
    elif '.' in raw and decimal_comma:
        head, _, tail = raw.rpartition('.')
        if len(tail) == 3 and head.lstrip('-').replace('.', '').isdigit():
            raw = raw.replace('.', '')
    elif ',' in raw:
        head, _, tail = raw.rpartition(',')
        thousands = len(tail) == 3 and head.lstrip('-').replace(',', '').isdigit()
        raw = raw.replace(',', '') if thousands else raw.replace(',', '.')
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_duration(text) -> float | None:
    """'4:07' / '0:04:07' -> seconds; a plain number is seconds already."""
    raw = str(text or '').strip()
    if re.fullmatch(r'\d{1,3}(:\d{1,2}){1,2}(\.\d+)?', raw):
        seconds = 0.0
        for part in raw.split(':'):
            seconds = seconds * 60 + float(part)
        return seconds
    return parse_number(raw)


def _month(word: str) -> int | None:
    key = _norm(word)
    return MONTHS.get(key[:4]) or MONTHS.get(key[:3])


def parse_date(text) -> str | None:
    """A Studio date ('Dec 21, 2026', '2026-12-21', '21 dic. 2026') -> 'YYYY-MM-DD', else None."""
    raw = str(text or '').strip()
    match = re.match(r'(\d{4})-(\d{1,2})-(\d{1,2})', raw)
    if match:
        year, month, day = map(int, match.groups())
    else:
        words = re.findall(r'[^\W\d_]+|\d+', raw)
        month = next((_month(word) for word in words if not word.isdigit() and _month(word)), None)
        numbers = [int(word) for word in words if word.isdigit()]
        year = next((n for n in numbers if n > 1900), None)
        day = next((n for n in numbers if 1 <= n <= 31), None)
        if not (month and year and day):
            return None
    try:
        return datetime(year, month, day).strftime('%Y-%m-%d')
    except ValueError:
        return None


def _decode(blob: bytes) -> str:
    if blob.startswith((b'\xff\xfe', b'\xfe\xff')):
        return blob.decode('utf-16')
    for encoding in ('utf-8-sig', 'cp1252'):
        try:
            return blob.decode(encoding)
        except UnicodeDecodeError:
            continue
    return blob.decode('latin-1')


def read_studio_csv(path) -> list[dict]:
    """Studio table rows as {field: value}. 'title' is kept in memory only, for joining. Never logs contents."""
    text = _decode(Path(path).read_bytes()[:20_000_000])
    first_line = text.split('\n', 1)[0]
    delimiter = max((',', ';', '\t'), key=first_line.count)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        header = next(reader)
    except StopIteration:
        return []
    fields = [header_field(name) for name in header]
    rows = []
    for cells in reader:
        if not any(cell.strip() for cell in cells):
            continue
        row = {}
        for field, cell in zip(fields, cells):
            if field and field not in row:
                row[field] = cell.strip()
        if _norm(cells[0]) in TOTAL_WORDS or _norm(row.get('video_id')) in TOTAL_WORDS:
            continue
        vid = row.get('video_id', '')
        out = {'video_id': vid if VIDEO_ID.fullmatch(vid) else '', 'title': row.get('title', '')[:300]}
        for field in ('views', 'watch_hours', 'subs', 'impressions', 'ctr', 'avg_pct', 'likes', 'comments',
                      'shares'):
            out[field] = parse_number(row.get(field), delimiter == ';')
        for field in ('avd_s', 'duration_s'):
            out[field] = parse_duration(row.get(field))
        out['published'] = parse_date(row.get('published'))
        rows.append(out)
    return rows


# ------------------------------------------------------------------------------------------------- small helpers
def _now(now=None) -> datetime:
    moment = now or datetime.now(timezone.utc)
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _stamp(moment: datetime) -> str:
    return _now(moment).astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _parse_time(text) -> datetime | None:
    raw = str(text or '').strip()
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _read_json(path: Path, default):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeDecodeError):
        return default
    return data if isinstance(data, type(default)) else default


def _write_json(path: Path, data) -> None:
    """Atomic: a temp file in the same folder, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=f'.{path.stem}-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as out:
            json.dump(data, out, ensure_ascii=False, indent=1)
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def _round(value, digits=1):
    return None if value is None else round(float(value), digits)


# ------------------------------------------------------------------------------------------------- run records
_GENRES_CACHE: dict = {}


def _genres() -> dict:
    if not _GENRES_CACHE:
        _GENRES_CACHE.update(_read_json(GENRES_FILE, {}))
    return _GENRES_CACHE


def _genre_table() -> dict:
    genres = _genres().get('genres')
    return genres if isinstance(genres, dict) else {}


def parent_genre(genre) -> str:
    """'fear' / 'explainer' from a parent name or a genre key ('unsolved_mystery' -> 'fear'); else 'all'."""
    key = _norm(genre).replace(' ', '_')
    if not key:
        return 'all'
    table = _genre_table()
    if isinstance(table.get(key), dict):
        return str(table[key].get('parent') or 'all')
    parents = {str(item.get('parent')) for item in table.values() if isinstance(item, dict)} or {'fear', 'explainer'}
    return key if key in parents else 'all'


def genre_key_of(run: dict, video: dict) -> str:
    """The playbook genre key: run['youtuber']['genre_key'] when the app saved one, else matched from genres.json."""
    block = run.get('youtuber') if isinstance(run.get('youtuber'), dict) else {}
    saved = str(block.get('genre_key') or '')
    if ENUM.fullmatch(saved):
        return saved
    table = _genre_table()
    parents = {str(item.get('parent')) for item in table.values() if isinstance(item, dict)}
    parent = str(video.get('genre') or run.get('genre') or '')
    if parent not in parents:  # old runs saved no genre: the hook type's genre tells, else fear (the main niche)
        hook = str(video.get('hook_type') or block.get('hook_type') or '')
        parent = next((str(item.get('parent')) for item in table.values() if isinstance(item, dict)
                       and hook in ((item.get('hook') or {}).get('types') or [])), 'fear')
    idea = run.get('idea') if isinstance(run.get('idea'), dict) else {}
    fmt = str(video.get('format') or idea.get('format') or '')
    resolution = str(video.get('resolution') or '')
    words = ' ' + _norm(' '.join(str(x or '') for x in (run.get('niche'), video.get('topic'), video.get('keyword'),
                                                        idea.get('topic')))) + ' '
    mine = [(key, item.get('match') if isinstance(item.get('match'), dict) else {})
            for key, item in table.items() if isinstance(item, dict) and item.get('parent') == parent]
    for key, match in mine:
        if (resolution and resolution in (match.get('resolution') or [])) or \
                (fmt and fmt in (match.get('formats') or [])):
            return key
    for key, match in mine:
        if any(_norm(word) and f' {_norm(word)} ' in words for word in (match.get('keywords') or [])):
            return key
    defaults = _genres().get('defaults') if isinstance(_genres().get('defaults'), dict) else {}
    return str(defaults.get(parent) or parent)


TITLE_PATTERNS = (  # first hit wins; the title itself is never stored, only this label
    ('list_number', re.compile(r'^\s*(\d+|three|four|five|six|seven|eight|nine|ten|twelve)\b', re.I)),
    ('question', re.compile(r'\?\s*$|^\s*(what|why|how|who|where|when|did|was|is|are|could|can)\b', re.I)),
    ('caught_on_record', re.compile(r'\b(caught on|camera|cctv|tapes?|taped|recorded|recording|footage|audio|'
                                    r'911 call|voicemail|photos?|photographs?|video)\b', re.I)),
    ('authority_discovers', re.compile(r'\b(police|detectives?|investigators?|fbi|scientists?|searchers?|divers?|'
                                       r'archaeologists?|coroners?|doctors?|nasa|researchers?)\b.*\b(found|finds?|'
                                       r'discover(ed|s)?|uncover(ed|s)?|noticed|realized|saw)\b', re.I)),
    ('dramatic_irony', re.compile(r"\b(nobody|no one|never|didn't know|thought|until|wasn't|weren't|turned out|"
                                  r"wrong)\b", re.I)),
    ('unsolved_word', re.compile(r'\b(unsolved|mystery|mysteries|mysterious|unexplained|strangest|creepiest)\b',
                                 re.I)),
    ('place_object', re.compile(r'^\s*(the|a|an)\s+\w+.*\b(on|in|at|under|beneath|inside|behind|of)\b', re.I)),
)


def title_pattern(title) -> str:
    """An enum label for a title's pattern (the title is never kept)."""
    text = str(title or '')
    if not text.strip():
        return ''
    return next((name for name, pattern in TITLE_PATTERNS if pattern.search(text)), 'other')


def title_case(title) -> str:
    words = [word for word in re.findall(r"[A-Za-z][A-Za-z'\-]*", str(title or '')) if len(word) > 3]
    if len(words) < 2:
        return ''
    capital = sum(word[0].isupper() for word in words[1:]) / (len(words) - 1)
    return 'title' if capital >= 0.6 else 'sentence'


CONTRACTION = re.compile(r"\b\w+(?:n't|'re|'ve|'ll|'m|'d)\b|\b(?:it|that|there|here|what|who|he|she|let|where)'s\b",
                         re.I)
DATE_LEAD = re.compile(r"^\W*(?:(?:on|in|by|at|from|during)\s+)?(?:the\s+)?(?:\d{1,2}(?:st|nd|rd|th)?\s+)?"
                       r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
                       r"\d{3,4}s?)\b", re.I)


def _srt_text(path: Path) -> str:
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return ''
    lines = [line.strip() for line in raw.splitlines()]
    return ' '.join(line for line in lines if line and not line.isdigit() and '-->' not in line)


def text_metrics(text: str) -> dict:
    """Light voice metrics of a narration, used when run.json has no checker metrics. Numbers only."""
    text = str(text or '').replace('’', "'")
    words = re.findall(r"[A-Za-z0-9']+", text)
    n = len(words)
    if n < 50:
        return {}
    sentences = [s for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    you = len(re.findall(r"\b(?:you|your|you're|you've|you'll|you'd|yourself)\b", text, re.I))
    return {
        'words': n,
        'you_per_100w': round(100 * you / n, 2),
        'contractions_per_100w': round(100 * len(CONTRACTION.findall(text)) / n, 2),
        'questions_per_300w': round(300 * text.count('?') / n, 2),
        'date_led_share': round(sum(bool(DATE_LEAD.match(s)) for s in sentences) / max(1, len(sentences)), 3),
        'reveal_pauses_per_1k': round(1000 * len(re.findall(r'\.\.\.|…', text)) / n, 2),
    }


CHECKER_METRICS = ('you_per_100w', 'contractions_per_100w', 'questions_per_300w', 'date_led_share',
                   'reveal_pauses_per_1k', 'turn_gap_max_w', 'rehooks_ok')
ENUM_FEATURES = ('hook_type', 'title_pattern', 'title_case', 'thumb_style', 'minutes', 'cta_mid_ask')


def features_of(run: dict, video: dict, run_dir: Path | None = None) -> dict:
    """Enum labels and numbers that describe how a video was made. Never a title or any script text."""
    block = run.get('youtuber') if isinstance(run.get('youtuber'), dict) else {}
    seo = video.get('seo') if isinstance(video.get('seo'), dict) else {}
    title = video.get('title') or seo.get('title') or ''
    duration = _num(video.get('duration'))
    chapters = [c for c in (video.get('chapters') or []) if isinstance(c, dict)]
    kind = 'long' if (video.get('kind') or run.get('kind')) == 'long' else 'shorts'
    thumbs = [t for t in (video.get('thumbs') or []) if isinstance(t, dict)]
    timing = video.get('opening_timing') if isinstance(video.get('opening_timing'), dict) else {}
    features = {
        'hook_type': str(block.get('hook_type') or video.get('hook_type') or ''),
        'title_pattern': str(block.get('title_pattern') or title_pattern(title)),
        'title_case': str(block.get('title_case') or title_case(title)),
        'thumb_style': str((thumbs[0].get('style') if thumbs else '') or ''),
        'voice': str(run.get('voice') or '')[:32],
        'look': str(run.get('look') or '')[:32],
        'duration_s': _round(duration),
        'chapters': len(chapters) or None,
        'payoff_s': _round(_num(timing.get('payoff_start'))),
        'score': _num(block.get('score')),
    }
    if 'cta_mid_ask' in block:
        features['cta_mid_ask'] = 'on' if block.get('cta_mid_ask') else 'off'
    if kind == 'long':
        minutes = _num(run.get('minutes')) or (duration / 60 if duration else None)
        features['minutes'] = str(min((10, 15, 20), key=lambda m: abs(m - minutes))) if minutes else ''
        if duration and len(chapters) > 1:
            features['chapter_s_avg'] = round(duration / len(chapters), 1)
    elif duration:
        features['minutes'] = ('under_30' if duration < 30 else '30_45' if duration < 45 else
                               '45_60' if duration <= 60 else 'over_60')
    metrics = block.get('metrics') if isinstance(block.get('metrics'), dict) else {}
    found = {key: _num(metrics.get(key)) for key in CHECKER_METRICS if _num(metrics.get(key)) is not None}
    if not found:
        text = str(video.get('script') or '')
        if not text and run_dir is not None:
            text = _srt_text(Path(run_dir) / f"captions{int(video.get('index') or 1)}.srt")
        found = text_metrics(text)
    words = found.pop('words', None) or _num(video.get('words'))
    features.update(found)
    if words and duration:
        features['wpm'] = round(words / (duration / 60), 1)
    for key in ENUM_FEATURES:
        if key in features and not ENUM.fullmatch(str(features[key] or '')):
            features[key] = ''
    return {key: value for key, value in features.items() if value not in (None, '')}


def load_runs(root: Path) -> list[dict]:
    """Every ready video of every run, oldest first: {run_id, n, kind, genre, genre_key, titles (normalised, memory
    only), retention, features}. Read only."""
    out = []
    for path in sorted((Path(root) / 'outputs' / 'autopilot').glob('*/run.json')):
        run = _read_json(path, {})
        run_id = str(run.get('id') or path.parent.name)
        if not RUN_ID.fullmatch(run_id):
            continue
        for i, video in enumerate(run.get('shorts') or [], start=1):
            if not isinstance(video, dict) or video.get('status') != 'ready':
                continue
            seo = video.get('seo') if isinstance(video.get('seo'), dict) else {}
            retention = video.get('retention') if isinstance(video.get('retention'), dict) else {}
            index = video.get('index')
            key = genre_key_of(run, video)
            out.append({
                'genre': str(video.get('genre') or run.get('genre') or '') or parent_genre(key),
                'run_id': run_id, 'n': index if isinstance(index, int) and not isinstance(index, bool) else i,
                'kind': 'long' if (video.get('kind') or run.get('kind')) == 'long' else 'shorts',
                'genre_key': key,
                'titles': {_norm(t) for t in (video.get('title'), seo.get('title')) if t},
                'created_at': str(run.get('created_at') or ''),
                'retention': {k: _num(retention.get(k)) for k in ('intro', 'at60', 'at120')
                              if _num(retention.get(k)) is not None},
                'features': features_of(run, video, path.parent),
            })
    out.sort(key=lambda item: item['created_at'])
    return out


def load_own(root: Path) -> list[dict]:
    """market/own.json links (video_id <-> run_id, n), read only, with day-7 views while that snapshot is kept."""
    data = _read_json(Path(root) / 'outputs' / 'autopilot' / 'market' / 'own.json', {})
    rows = []
    for row in data.get('rows') or []:
        if not isinstance(row, dict) or not VIDEO_ID.fullmatch(str(row.get('video_id', ''))):
            continue
        snaps = row.get('snaps') if isinstance(row.get('snaps'), dict) else {}
        d7 = snaps.get('d7') if isinstance(snaps.get('d7'), dict) else {}
        n = row.get('n')
        rows.append({'video_id': row['video_id'], 'run_id': str(row.get('run_id') or ''),
                     'n': n if isinstance(n, int) and not isinstance(n, bool) else 1,
                     'kind': row.get('kind') if row.get('kind') in KINDS else None,
                     'posted_at': str(row.get('posted_at') or ''),
                     'views_d7': _num(d7.get('views')), 'views_r': _num(row.get('views_r')),
                     'intro': _num(row.get('retention'))})
    return rows


# ------------------------------------------------------------------------------------------------- Data API
def _iso_seconds(text) -> float | None:
    match = re.fullmatch(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?', str(text or ''))
    if not match or not any(match.groups()):
        return None
    d, h, m, s = (int(x or 0) for x in match.groups())
    return float(d * 86400 + h * 3600 + m * 60 + s)


def default_youtube(root: Path = ROOT):
    """discover.YouTube behind the market ledger (market.quota.MeteredYouTube), or None without a key. The key is
    never exposed, printed or logged."""
    try:
        from discover import YouTube, youtube_key
        from market.quota import Ledger, MeteredYouTube
    except Exception as exc:  # noqa: BLE001 - the app modules may be unavailable
        log.warning('The YouTube client is not available (%s).', type(exc).__name__)
        return None
    try:
        key = youtube_key()
    except Exception:  # noqa: BLE001 - no key: no network, no quota spent
        return None
    if not key:
        return None
    ledger = Ledger(Path(root) / 'outputs' / 'autopilot' / 'market' / 'ledger.json')
    return MeteredYouTube(YouTube(key), ledger)


def fetch_api_stats(youtube, ids, now=None) -> dict:
    """{video_id: {views, likes, comments, duration_s, published, views_per_day}} for public stats of the channel's
    own videos: videos.list, 1 unit per 50 ids. Titles in the reply are ignored. An error stops the fetch quietly."""
    ids = [vid for vid in dict.fromkeys(ids) if VIDEO_ID.fullmatch(str(vid))][:API_MAX_IDS]
    moment = _now(now)
    out = {}
    for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        try:
            reply = youtube.get('videos', part='statistics,contentDetails,snippet', id=','.join(batch),
                                maxResults=50)
        except Exception as exc:  # noqa: BLE001 - quota, network or budget: keep what we have
            log.warning('YouTube statistics could not be read (%s).', type(exc).__name__)
            break
        for item in (reply or {}).get('items') or []:
            if not isinstance(item, dict) or item.get('id') not in batch:
                continue
            stats = item.get('statistics') if isinstance(item.get('statistics'), dict) else {}
            snippet = item.get('snippet') if isinstance(item.get('snippet'), dict) else {}
            details = item.get('contentDetails') if isinstance(item.get('contentDetails'), dict) else {}
            published = _parse_time(snippet.get('publishedAt'))
            views = parse_number(stats.get('viewCount'))
            row = {'views': views, 'likes': parse_number(stats.get('likeCount')),
                   'comments': parse_number(stats.get('commentCount')),
                   'duration_s': _iso_seconds(details.get('duration')),
                   'published': published.strftime('%Y-%m-%d') if published else None}
            if published and views is not None:
                row['views_per_day'] = round(views / max(1.0, (moment - published).total_seconds() / 86400), 2)
            out[item['id']] = {key: value for key, value in row.items() if value is not None}
    return out


# ------------------------------------------------------------------------------------------------- rows store
STUDIO_FIELDS = ('views', 'watch_hours', 'subs', 'impressions', 'ctr', 'avg_pct', 'likes', 'comments', 'shares',
                 'avd_s', 'duration_s', 'published')


def _empty_rows() -> dict:
    return {'version': VERSION, 'updated': None, 'videos': {}}


def import_studio_rows(store: dict, rows: list[dict], runs: list[dict], own: list[dict], now=None) -> dict:
    """Merge parsed Studio rows into the store. A row is matched by video id (own.json links it to a run), else by
    exact title against the runs (in memory; the title is not stored). Returns {'rows', 'matched', 'skipped'}."""
    by_title = {}
    for run in runs:
        for key in run['titles']:
            by_title.setdefault(key, run)
    linked = {row['video_id'] for row in own}
    stats = {'rows': 0, 'matched': 0, 'skipped': 0}
    day = _now(now).strftime('%Y-%m-%d')
    for row in rows:
        vid = row.get('video_id') or ''
        run = by_title.get(_norm(row.get('title'))) if row.get('title') else None
        if not vid and run is None:
            stats['skipped'] += 1
            continue
        stats['rows'] += 1
        if vid:
            key = vid
        else:
            twin = next((k for k, v in store['videos'].items() if v.get('video_id')
                         and (v.get('run_id'), v.get('n')) == (run['run_id'], run['n'])), None)
            key = twin or f"run:{run['run_id']}:{run['n']}"
        entry = store['videos'].setdefault(key, {'video_id': vid})
        if run is not None and not entry.get('run_id'):
            entry['run_id'], entry['n'] = run['run_id'], run['n']
        if entry.get('run_id') or vid in linked:
            stats['matched'] += 1
        entry['studio'] = {field: row[field] for field in STUDIO_FIELDS if row.get(field) is not None}
        entry['studio']['imported'] = day
    return stats


def _fold_title_rows(store: dict) -> None:
    """A row first known by title only folds into the video-id row of the same run item once that id is known."""
    for key in [k for k in store['videos'] if k.startswith('run:')]:
        entry = store['videos'][key]
        twin = next((k for k, v in store['videos'].items() if not k.startswith('run:')
                     and (v.get('run_id'), v.get('n')) == (entry.get('run_id'), entry.get('n'))), None)
        if twin:
            if 'studio' in entry and 'studio' not in store['videos'][twin]:
                store['videos'][twin]['studio'] = entry['studio']
            del store['videos'][key]


def _drop_folder(data_dir: Path) -> list[Path]:
    folder = Path(data_dir) / 'studio'
    return sorted(path for path in folder.glob('*.csv') if path.is_file()) if folder.is_dir() else []


def _archive_csv(path: Path, data_dir: Path, now=None) -> None:
    folder = Path(data_dir) / 'studio' / 'imported'
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    os.replace(path, folder / f"{_now(now).strftime('%Y-%m-%d')}-{digest}.csv")


def _purge_raw(data_dir: Path, now=None) -> int:
    folder = Path(data_dir) / 'studio' / 'imported'
    cutoff = (_now(now) - timedelta(days=RAW_DAYS)).strftime('%Y-%m-%d')
    removed = 0
    for path in (folder.glob('*.csv') if folder.is_dir() else []):
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', path.name[:10]) and path.name[:10] < cutoff:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed


# ------------------------------------------------------------------------------------------------- outcomes
FLOORS = {'avg_pct': 3.0, 'intro': 3.0, 'ctr': 0.5, 'log_vpd': 0.1, 'subs_per_1k': 0.3, 'likes_per_1k': 2.0,
          'R': 0.25}
REWARD_WEIGHTS = {'avg_pct': 0.3, 'intro': 0.15, 'ctr': 0.2, 'log_vpd': 0.25, 'subs_per_1k': 0.1}
METRIC_TEXT = {  # metric -> (verb, unit); used only inside fixed templates
    'intro': ('kept', '% at 0:30'), 'avg_pct': ('held', '% viewed'), 'ctr': ('got', '% click-through'),
    'subs_per_1k': ('won', ' subscribers per 1,000 views'), 'log_vpd': ('scored', ' on daily views (log)'),
    'R': ('scored', ' on our results index'),
}


def outcomes_of(entry: dict, now=None) -> dict:
    """Merged outcomes of one video: Studio wins over the API, typed retention over own.json."""
    studio = entry.get('studio') or {}
    api = entry.get('api') or {}
    own = entry.get('own') or {}
    out = {}
    views = studio.get('views') if studio.get('views') is not None else api.get('views')
    duration = studio.get('duration_s') or api.get('duration_s') or (entry.get('features') or {}).get('duration_s')
    if views is not None:
        out['views'] = views
    if studio.get('avg_pct') is not None:
        out['avg_pct'] = studio['avg_pct']
    elif studio.get('avd_s') and duration:
        out['avg_pct'] = round(100 * studio['avd_s'] / duration, 1)
    if studio.get('avd_s') is not None:
        out['avd_s'] = studio['avd_s']
    if studio.get('ctr') is not None:
        out['ctr'] = studio['ctr']
    retention = entry.get('retention') if isinstance(entry.get('retention'), dict) else {}
    intro = retention.get('intro') if retention.get('intro') is not None else own.get('intro')
    if intro is not None:
        out['intro'] = intro
    vpd = api.get('views_per_day')
    published = _parse_time(studio.get('published') or api.get('published') or own.get('posted_at'))
    if vpd is None and views is not None and published is not None:
        vpd = views / max(1.0, (_now(now) - published).total_seconds() / 86400)
    if vpd is None and own.get('views_d7') is not None:
        vpd = own['views_d7'] / 7
    if vpd is not None:
        out['views_per_day'] = round(vpd, 2)
        out['log_vpd'] = round(math.log10(1 + vpd), 3)
    likes = studio.get('likes') if studio.get('likes') is not None else api.get('likes')
    if views and views >= 20:
        if likes is not None:
            out['likes_per_1k'] = round(1000 * likes / views, 2)
        if studio.get('subs') is not None:
            out['subs_per_1k'] = round(1000 * studio['subs'] / views, 2)
    if own.get('views_r') is not None:
        out['views_r'] = own['views_r']
    return out


def _robust(values: list[float], floor: float) -> tuple[float, float]:
    median = statistics.median(values)
    mad = statistics.median(abs(v - median) for v in values) * 1.4826 if len(values) > 1 else 0.0
    return median, max(mad, floor)


def add_rewards(videos: list[dict]) -> None:
    """R per video: a weighted mean of robust z-scores of its outcomes against the channel's own videos of the same
    kind (median and MAD, clamped to +-3). A metric with fewer than 2 values in the kind is skipped."""
    for kind in KINDS:
        group = [v for v in videos if v['kind'] == kind]
        scales = {}
        for metric in REWARD_WEIGHTS:
            values = [v['outcomes'][metric] for v in group if v['outcomes'].get(metric) is not None]
            if len(values) >= 2:
                scales[metric] = _robust(values, FLOORS[metric])
        for video in group:
            total = weight = 0.0
            for metric, (median, scale) in scales.items():
                value = video['outcomes'].get(metric)
                if value is not None:
                    total += REWARD_WEIGHTS[metric] * max(-3.0, min(3.0, (value - median) / scale))
                    weight += REWARD_WEIGHTS[metric]
            if weight:
                video['outcomes']['R'] = round(total / weight, 3)
            elif video['outcomes'].get('views_r') is not None:
                video['outcomes']['R'] = video['outcomes']['views_r']


# ------------------------------------------------------------------------------------------------- lessons
FAMILIES = {  # family -> (metric priority: first with enough data wins, lesson kind when better, when worse)
    'hook_type': (('intro', 'avg_pct', 'R'), 'hook_pref', 'hook_avoid'),
    'title_pattern': (('ctr', 'R'), 'title_pref', 'title_avoid'),
    'title_case': (('ctr', 'R'), 'title_case', None),
    'minutes': (('log_vpd', 'R'), 'length', 'length_avoid'),
    'thumb_style': (('ctr', 'R'), 'thumb_pref', 'thumb_avoid'),
    'cta_mid_ask': (('subs_per_1k', 'R'), 'cta', 'cta'),
}
# Continuous pacing features -> research direction (+1 more is better, -1 less is better, 0 either way).
PACING = {'wpm': 0, 'payoff_s': -1, 'chapter_s_avg': 0, 'you_per_100w': 1, 'contractions_per_100w': 1,
          'questions_per_300w': 1, 'date_led_share': -1, 'reveal_pauses_per_1k': 1}
TEMPLATES = {
    'hook_pref': 'Open with {value} hook when the story allows: those videos {verb} {a}{unit} against {b} for '
                 'other hooks (n={n}).',
    'hook_avoid': 'Use {value} openings less for now: they {verb} {a}{unit} against {b} for other hooks (n={n}).',
    'title_pref': 'Prefer {value} titles: they {verb} {a}{unit} against {b} for other titles (n={n}).',
    'title_avoid': 'Avoid {value} titles for now: they {verb} {a}{unit} against {b} for others (n={n}).',
    'title_case': 'Write titles in {value} case: they {verb} {a}{unit} against {b} (n={n}).',
    'length': 'Aim for {value} videos when the story fills them: they {verb} {a}{unit} against {b} (n={n}).',
    'length_avoid': 'Avoid {value} videos for now: they {verb} {a}{unit} against {b} for other lengths (n={n}).',
    'thumb_pref': 'Prefer {value} thumbnails: they {verb} {a}{unit} against {b} (n={n}).',
    'thumb_avoid': 'Use {value} thumbnails less: they {verb} {a}{unit} against {b} (n={n}).',
    'cta': '{cta_text}: videos that did {verb} {a}{unit} against {b} (n={n}).',
    'pacing': '{pacing_text} (n={n}).',
}
PACING_TEXT = {  # (feature, direction of the better side) -> fixed text with one number slot {v}
    ('wpm', 1): 'Keep the pace brisk, about {v} words a minute: faster videos held viewers better here',
    ('wpm', -1): 'Slow down to about {v} words a minute: calmer videos held viewers better here',
    ('payoff_s', -1): 'Give the first real answer by about {v} seconds: faster payoffs kept more viewers',
    ('payoff_s', 1): 'Let the opening build for about {v} seconds before the first answer: it held viewers better',
    ('chapter_s_avg', -1): 'Keep chapters short, about {v} seconds: shorter chapters held viewers better',
    ('chapter_s_avg', 1): 'Give chapters room, about {v} seconds: longer chapters held viewers better',
    ('you_per_100w', 1): "Talk to the viewer ('you') about {v} times per 100 words: it held viewers better",
    ('contractions_per_100w', 1): 'Use contractions freely, about {v} per 100 words: it held viewers better',
    ('questions_per_300w', 1): 'Ask the viewer a question about {v} times per 300 words: it held viewers better',
    ('date_led_share', -1): 'Lead sentences with action, not dates: date-led scripts lost viewers here',
    ('reveal_pauses_per_1k', 1): "Hold a breath ('...') before reveals, about {v} per 1,000 words: it held viewers",
}
# The number a pacing lesson may name stays inside the checker's bounds (checker_spec section 5) and the genre
# ranges, so a small or odd sample can never push the writer to an extreme.
PACING_BOUNDS = {'wpm': (135, 175), 'payoff_s': (15, 60), 'chapter_s_avg': (60, 180), 'you_per_100w': (0.6, 5.0),
                 'contractions_per_100w': (1.5, 5.0), 'questions_per_300w': (0.5, 2.0),
                 'reveal_pauses_per_1k': (2.0, 12.5), 'date_led_share': (0.0, 0.1)}
CTA_TEXT = {'on': 'Keep one short subscribe line right after the first payoff',
            'off': 'Skip the mid-video subscribe line for now'}
LESSON_KINDS = frozenset(TEMPLATES)
PROMPT_KINDS = LESSON_KINDS - {'thumb_pref', 'thumb_avoid'}  # thumbnails are not the script writer's job
STATUSES = ('active', 'candidate', 'retired')


def _label(family: str, value: str) -> str:
    if family == 'minutes':
        return f'{value}-minute' if value.isdigit() else value.replace('_', '-') + ' second'
    if family == 'title_pattern' and value == 'place_object':
        return 'place-and-object'
    return value.replace('_', ' ')


def _fmt(value) -> str:
    value = float(value)
    return str(int(round(value))) if abs(value) >= 20 or value == int(value) else f'{value:.1f}'


def render(lesson: dict) -> str:
    """The lesson's text, rebuilt from its kind's template and validated slots (never from stored text): only enum
    labels and numbers can reach the prompt. '' when anything is off."""
    kind = lesson.get('kind') if isinstance(lesson, dict) else None
    slots = lesson.get('slots') if isinstance(lesson, dict) and isinstance(lesson.get('slots'), dict) else {}
    if kind not in TEMPLATES:
        return ''
    n = slots.get('n')
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        return ''
    metric = slots.get('metric') if slots.get('metric') in METRIC_TEXT else 'R'
    verb, unit = METRIC_TEXT[metric]
    family, value = str(slots.get('family') or ''), str(slots.get('value') or '')
    raw = {key: _num(slots.get(key)) for key in 'abv'}
    if raw['v'] is not None and family in PACING_BOUNDS:
        low, high = PACING_BOUNDS[family]
        raw['v'] = min(high, max(low, raw['v']))
    numbers = {key: (_fmt(value_) if value_ is not None else '?') for key, value_ in raw.items()}
    if kind == 'pacing':
        text = PACING_TEXT.get((family, slots.get('direction')))
        return TEMPLATES['pacing'].format(pacing_text=text.format(v=numbers['v']), n=n) if text else ''
    if family not in FAMILIES or not ENUM.fullmatch(value):
        return ''
    if kind == 'cta':
        if value not in CTA_TEXT:
            return ''
        return TEMPLATES['cta'].format(cta_text=CTA_TEXT[value], verb=verb, a=numbers['a'], unit=unit,
                                       b=numbers['b'], n=n)
    label = _label(family, value)
    if kind == 'hook_pref':
        label = ('an ' if label[0] in 'aeiou' else 'a ') + label
    return TEMPLATES[kind].format(value=label, verb=verb, a=numbers['a'], unit=unit,
                                  b=numbers['b'], n=n)


def confidence(n_min: int, d: float) -> float:
    """0 below MIN_N videos on the smaller side; then grows with n (n/(n+4)) and with the effect size."""
    if n_min < MIN_N:
        return 0.0
    return round(n_min / (n_min + SHRINK) * min(1.0, abs(d) / D_FULL), 3)


def level(n_min: int, conf: float) -> str:
    if n_min < MIN_N:
        return 'insufficient'
    if conf >= 0.5 and n_min >= STRONG_N:
        return 'strong'
    return 'moderate' if conf >= CONF_ACTIVE else 'weak'


def _pick_metric(videos: list[dict], priority) -> str | None:
    for metric in priority:
        have = sum(v['outcomes'].get(metric) is not None for v in videos)
        if have >= 2 * MIN_N and have >= 0.6 * len(videos):
            return metric
    return None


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


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(cov / var, 3) if var else None


def _lesson_id(scope: str, kind: str, family: str, value) -> str:
    return re.sub(r'[^a-z0-9_-]', '_', f'les-{scope}-{kind}-{family}-{value}')


def analyse_scope(videos: list[dict], scope: str, events: list) -> tuple[dict, list[dict]]:
    """Group stats and lesson candidates for one scope (e.g. 'long:fear'). Only videos with features take part."""
    videos = [v for v in videos if v.get('features') and v.get('outcomes')]
    groups, lessons = {}, []
    for family, (priority, better_kind, worse_kind) in FAMILIES.items():
        pool = [v for v in videos if v['features'].get(family)]
        metric = _pick_metric(pool, priority)
        if metric is None:
            counts = {}
            for video in pool:
                counts[video['features'][family]] = counts.get(video['features'][family], 0) + 1
            if counts:
                groups[family] = {'metric': None, 'values': {k: {'n': n, 'level': 'insufficient'}
                                                             for k, n in sorted(counts.items())}}
            continue
        pool = [v for v in pool if v['outcomes'].get(metric) is not None]
        spread = max(FLOORS.get(metric, 0.25), statistics.pstdev([v['outcomes'][metric] for v in pool]))
        family_stats = {}
        for value in sorted({v['features'][family] for v in pool}):
            mine = [v['outcomes'][metric] for v in pool if v['features'][family] == value]
            rest = [v['outcomes'][metric] for v in pool if v['features'][family] != value]
            entry = {'n': len(mine), 'mean': round(statistics.fmean(mine), 3)}
            family_stats[value] = entry
            if not rest:
                entry['level'] = 'insufficient'
                continue
            n_min = min(len(mine), len(rest))
            d = (statistics.fmean(mine) - statistics.fmean(rest)) / spread
            conf = confidence(n_min, d)
            entry.update(rest_mean=round(statistics.fmean(rest), 3), n_rest=len(rest), d=round(d, 3),
                         confidence=conf, level=level(n_min, conf))
            kind = better_kind if d > 0 else worse_kind
            if entry['level'] == 'insufficient' or not kind or abs(d) < D_MIN:
                continue
            shown = value
            if family == 'cta_mid_ask':
                if value not in CTA_TEXT:
                    continue
                shown = value if d > 0 else ('off' if value == 'on' else 'on')
                if shown != value:  # "the other choice did better": a, b swap so the text reads right
                    mine, rest = rest, mine
            lessons.append({
                'id': _lesson_id(scope, kind, family, shown), 'kind': kind, 'scope': scope,
                'polarity': 'worked' if d > 0 or family == 'cta_mid_ask' else 'did_not',
                'slots': {'family': family, 'value': shown, 'metric': metric, 'a': round(statistics.fmean(mine), 1),
                          'b': round(statistics.fmean(rest), 1), 'n': len(mine) + len(rest)},
                'evidence': {'effect': round(statistics.fmean(mine) - statistics.fmean(rest), 3),
                             'd': round(abs(d) if family == 'cta_mid_ask' else d, 3), 'unit': metric,
                             'n': len(mine), 'n_other': len(rest), 'confidence': conf, 'level': entry['level']},
            })
        groups[family] = {'metric': metric, 'values': family_stats}
    pacing = {}
    for feature, research in PACING.items():
        pool = [v for v in videos if _num(v['features'].get(feature)) is not None]
        metric = _pick_metric(pool, ('avg_pct', 'R'))
        if metric is None:
            continue
        pool = [v for v in pool if v['outcomes'].get(metric) is not None]
        rho = spearman([float(v['features'][feature]) for v in pool], [float(v['outcomes'][metric]) for v in pool])
        pacing[feature] = {'metric': metric, 'n': len(pool), 'rho': rho}
        if rho is None or len(pool) < CONT_MIN_N or abs(rho) < RHO_MIN:
            continue
        direction = 1 if rho > 0 else -1
        if research and direction != research:
            # Owner rules and research win over a small sample: log it for the report, never a lesson.
            events.append({'kind': 'contradiction', 'scope': scope, 'metric': feature, 'rho': rho, 'n': len(pool)})
            continue
        if (feature, direction) not in PACING_TEXT:
            continue
        ordered = sorted(pool, key=lambda v: v['outcomes'][metric], reverse=True)
        best = [float(v['features'][feature]) for v in ordered[:max(2, len(ordered) // 3)]]
        conf = confidence(len(pool) // 2, rho * 2)
        lessons.append({
            'id': _lesson_id(scope, 'pacing', feature, direction), 'kind': 'pacing', 'scope': scope,
            'polarity': 'worked',
            'slots': {'family': feature, 'direction': direction,
                      'v': round(min(PACING_BOUNDS[feature][1], max(PACING_BOUNDS[feature][0],
                                                                    statistics.median(best))), 1),
                      'metric': metric, 'n': len(pool)},
            'evidence': {'rho': rho, 'unit': metric, 'n': len(pool), 'confidence': conf,
                         'level': level(len(pool) // 2, conf)},
        })
    groups['pacing'] = pacing
    return groups, lessons


def build_arms(videos: list[dict]) -> dict:
    """Arms for the rotation, {'family:kind:parent': {value: {n, mean, m2}}} over R (Welford)."""
    arms = {}
    for video in videos:
        reward = video['outcomes'].get('R')
        if reward is None:
            continue
        parent = parent_genre(video.get('genre') or video.get('genre_key'))
        for family in ('hook_type', 'title_pattern', 'title_case', 'minutes', 'cta_mid_ask'):
            value = video['features'].get(family)
            if not value:
                continue
            arm = arms.setdefault(f"{family}:{video['kind']}:{parent}", {}).setdefault(
                value, {'n': 0, 'mean': 0.0, 'm2': 0.0})
            arm['n'] += 1
            delta = reward - arm['mean']
            arm['mean'] += delta / arm['n']
            arm['m2'] += delta * (reward - arm['mean'])
    for family in arms.values():
        for arm in family.values():
            arm['mean'], arm['m2'] = round(arm['mean'], 4), round(arm['m2'], 4)
    return arms


PRIORS = {('title_case', 'title'): 0.2, ('title_pattern', 'question'): -0.3,
          ('title_pattern', 'unsolved_word'): -0.4}


def choose_arm(family: str, values: list[str], seed: str, lessons: dict | None = None, kind: str = 'long',
               genre: str = 'fear') -> str:
    """Thompson draw (normal prior from research with weight MIN_N), deterministic per seed; a 20% uniform
    exploration while any arm has fewer than MIN_N videos."""
    if not values:
        raise ValueError('values must not be empty')
    lessons = lessons if isinstance(lessons, dict) else load_lessons()
    arms = (lessons.get('arms') or {}).get(f'{family}:{kind}:{parent_genre(genre)}') or {}
    rng = random.Random(hashlib.sha256(f'{family}|{seed}'.encode()).hexdigest())
    if any(int((arms.get(v) or {}).get('n', 0)) < MIN_N for v in values) and rng.random() < 0.2:
        return values[rng.randrange(len(values))]
    best, best_draw = values[0], -math.inf
    for value in values:
        arm = arms.get(value) if isinstance(arms.get(value), dict) else {}
        n = int(arm.get('n', 0))
        mean = (PRIORS.get((family, value), 0.0) * MIN_N + float(arm.get('mean', 0.0)) * n) / (MIN_N + n)
        draw = rng.gauss(mean, 1 / math.sqrt(MIN_N + n))
        if draw > best_draw:
            best, best_draw = value, draw
    return best


def _finalise(candidates: list[dict], previous: list[dict], now: datetime) -> list[dict]:
    """Status per lesson: active (top MAX_ACTIVE per scope with level moderate/strong), candidate, or retired (an
    earlier active lesson the latest data no longer supports). 'added' survives re-computation."""
    stamp = _stamp(now)
    old = {item.get('id'): item for item in previous if isinstance(item, dict)}
    by_scope, out, seen = {}, [], set()
    for lesson in candidates:
        if render(lesson):
            by_scope.setdefault(lesson['scope'], []).append(lesson)
    for scope in sorted(by_scope):
        items = by_scope[scope]
        items.sort(key=lambda item: (-item['evidence'].get('confidence', 0) *
                                     math.sqrt(item['evidence'].get('n', 0) + item['evidence'].get('n_other', 0)),
                                     item['id']))
        active = 0
        for item in items:
            if item['id'] in seen:  # e.g. cta 'on' better == cta 'off' worse: one lesson
                continue
            ok = item['evidence']['level'] in ('moderate', 'strong') and item['kind'] in PROMPT_KINDS
            status = 'active' if ok and active < MAX_ACTIVE else 'candidate'
            active += status == 'active'
            item.update(status=status, text=render(item), added=(old.get(item['id']) or {}).get('added') or stamp,
                        confirmed=stamp)
            out.append(item)
            seen.add(item['id'])
    retired = []
    for item in previous:
        if isinstance(item, dict) and item.get('id') not in seen and item.get('status') in ('active', 'retired') \
                and item.get('kind') in LESSON_KINDS and render(item):
            kept = {**item, 'text': render(item)}
            if kept['status'] == 'active':
                kept.update(status='retired', retired=stamp)
            retired.append(kept)
    return out + retired[-30:]


# ------------------------------------------------------------------------------------------------- update
def _usable(videos: list[dict]) -> int:
    return sum(bool(v.get('features')) and bool(v.get('outcomes')) for v in videos)


def update(root=None, *, csv_paths=(), use_api: bool = False, youtube_factory=None, now=None,
           data_dir=None) -> dict:
    """Join every source, write loop_rows.json and lessons.json, and return a summary (counts and lesson ids; no
    titles, no outside text). Missing sources give an empty but valid result. Network only with use_api=True."""
    root = Path(root or ROOT)
    data_dir = Path(data_dir or DATA)
    moment = _now(now)
    rows_path, lessons_path = data_dir / 'loop_rows.json', data_dir / 'lessons.json'
    store = _read_json(rows_path, _empty_rows())
    if not isinstance(store.get('videos'), dict):
        store = _empty_rows()
    runs, own = load_runs(root), load_own(root)
    summary = {'csv': {'files': 0, 'rows': 0, 'matched': 0, 'skipped': 0, 'unreadable': 0},
               'api': {'asked': bool(use_api), 'videos': 0}, 'runs': len(runs), 'own_links': len(own)}

    # own.json links first, so CSV rows without an id can find their video-id twin.
    for link in own:
        entry = store['videos'].setdefault(link['video_id'], {'video_id': link['video_id']})
        if RUN_ID.fullmatch(link['run_id']):
            entry['run_id'], entry['n'] = link['run_id'], link['n']
        entry['own'] = {k: link[k] for k in ('posted_at', 'views_d7', 'views_r', 'intro', 'kind')
                        if link.get(k) not in (None, '')}

    # Every ready run item has a row (features only until it has results): the baseline the loop learns from.
    linked = {(v.get('run_id'), v.get('n')) for v in store['videos'].values() if v.get('video_id')}
    for run in runs:
        if (run['run_id'], run['n']) not in linked:
            store['videos'].setdefault(f"run:{run['run_id']}:{run['n']}",
                                       {'video_id': '', 'run_id': run['run_id'], 'n': run['n']})

    (data_dir / 'studio').mkdir(parents=True, exist_ok=True)  # the owner's drop folder for Studio exports
    dropped = _drop_folder(data_dir)
    for path in [Path(p) for p in csv_paths] + dropped:
        try:
            parsed = read_studio_csv(path)
        except (OSError, csv.Error, UnicodeError) as exc:
            log.warning('A Studio CSV could not be read (%s).', type(exc).__name__)
            summary['csv']['unreadable'] += 1
            continue
        stats = import_studio_rows(store, parsed, runs, own, moment)
        summary['csv']['files'] += 1
        for key in ('rows', 'matched', 'skipped'):
            summary['csv'][key] += stats[key]
        if path in dropped:
            try:
                _archive_csv(path, data_dir, moment)
            except OSError as exc:
                log.warning('An imported CSV could not be moved (%s).', type(exc).__name__)
    _fold_title_rows(store)
    _purge_raw(data_dir, moment)

    if use_api:
        factory = youtube_factory or (lambda: default_youtube(root))
        try:
            youtube = factory()
        except Exception as exc:  # noqa: BLE001
            log.warning('The YouTube client could not be made (%s).', type(exc).__name__)
            youtube = None
        ids = [entry['video_id'] for entry in store['videos'].values() if entry.get('video_id')]
        if youtube is not None and ids:
            stats = fetch_api_stats(youtube, ids, moment)
            for vid, row in stats.items():
                if vid in store['videos']:
                    store['videos'][vid]['api'] = {**row, 'fetched': moment.strftime('%Y-%m-%d')}
            summary['api']['videos'] = len(stats)

    by_run = {(run['run_id'], run['n']): run for run in runs}
    videos = []
    for entry in store['videos'].values():
        run = by_run.get((entry.get('run_id'), entry.get('n')))
        if run is not None:
            entry.update(kind=run['kind'], genre=run['genre'], genre_key=run['genre_key'],
                         features=run['features'], retention=run['retention'])
        else:
            duration = (entry.get('studio') or {}).get('duration_s') or (entry.get('api') or {}).get('duration_s')
            entry.setdefault('kind', (entry.get('own') or {}).get('kind') or
                             ('shorts' if duration and duration <= SHORT_MAX_S else 'long'))
            entry.setdefault('features', {})
        entry['outcomes'] = outcomes_of(entry, moment)
        videos.append(entry)
    add_rewards(videos)
    store.update(version=VERSION, updated=_stamp(moment))
    _write_json(rows_path, store)

    previous = _read_json(lessons_path, {})
    events, groups, candidates = [], {}, []
    for kind in KINDS:
        of_kind = [v for v in videos if v['kind'] == kind]
        parents = sorted({parent_genre(v.get('genre') or v.get('genre_key')) for v in of_kind} - {'all'})
        for scope_genre in ['all'] + parents:
            pool = of_kind if scope_genre == 'all' else \
                [v for v in of_kind if parent_genre(v.get('genre') or v.get('genre_key')) == scope_genre]
            scope = f'{kind}:{scope_genre}'
            stats, found = analyse_scope(pool, scope, events)
            groups[scope] = {'n': len(pool), 'n_with_features': sum(bool(v.get('features')) for v in pool),
                             'n_with_outcomes': sum(bool(v.get('outcomes')) for v in pool), 'families': stats}
            if scope_genre != 'all' and len(parents) == 1 and _usable(pool) == _usable(of_kind):
                continue  # the genre scope is the 'all' scope: keep one copy of each lesson
            candidates.extend(found)
    lessons = _finalise(candidates, [les for les in previous.get('lessons') or [] if isinstance(les, dict)], moment)
    digest = hashlib.sha256(json.dumps([(les['id'], les['status'], les['text']) for les in lessons],
                                       sort_keys=True).encode()).hexdigest()[:12]
    live = [les for les in lessons if les['status'] != 'retired']
    data = {
        'version': VERSION, 'updated': _stamp(moment), 'lessons_version': digest,
        'n_videos': {kind: sum(v['kind'] == kind for v in videos) for kind in KINDS},
        'n_posted': {kind: sum(v['kind'] == kind and bool(v.get('video_id')) for v in videos) for kind in KINDS},
        'n_with_outcomes': {kind: sum(v['kind'] == kind and bool(v['outcomes']) for v in videos) for kind in KINDS},
        'rules': {'min_n_per_side': MIN_N, 'strong_n': STRONG_N, 'pacing_min_n': CONT_MIN_N,
                  'confidence': f'n_min/(n_min+{SHRINK}) * min(1, |d|/{D_FULL}); 0 when n_min < {MIN_N}',
                  'active_needs': f'level moderate (confidence >= {CONF_ACTIVE}) or strong (>= 0.5, n_min >= '
                                  f'{STRONG_N}); at most {MAX_ACTIVE} per scope'},
        'groups': groups,
        'arms': build_arms(videos),
        'lessons': lessons,
        'worked': [les['id'] for les in live if les.get('polarity') == 'worked'],
        'did_not': [les['id'] for les in live if les.get('polarity') == 'did_not'],
        'example_weights': previous.get('example_weights') if isinstance(previous.get('example_weights'), dict)
        else {},
        'events': ([e for e in previous.get('events') or [] if isinstance(e, dict)] + events)[-50:],
    }
    _write_json(lessons_path, data)
    summary.update(n_videos=data['n_videos'], n_posted=data['n_posted'], n_with_outcomes=data['n_with_outcomes'],
                   active=[les['id'] for les in lessons if les['status'] == 'active'],
                   candidates=sum(les['status'] == 'candidate' for les in lessons), lessons_version=digest)
    return summary


# ------------------------------------------------------------------------------------------------- reading
def load_lessons(path=None) -> dict:
    """lessons.json validated: unknown lesson kinds and statuses are dropped and every text is re-rendered from its
    template. Never raises; an empty default when the file is missing or broken."""
    data = _read_json(Path(path or DATA / 'lessons.json'), {})
    lessons = []
    for item in data.get('lessons') or []:
        if not isinstance(item, dict) or item.get('kind') not in LESSON_KINDS or item.get('status') not in STATUSES:
            continue
        text = render(item)
        if text:
            lessons.append({**item, 'text': text})
    return {'version': data.get('version', VERSION), 'lessons_version': str(data.get('lessons_version') or ''),
            'lessons': lessons, 'arms': data.get('arms') if isinstance(data.get('arms'), dict) else {},
            'example_weights': data.get('example_weights') if isinstance(data.get('example_weights'), dict) else {},
            'events': [e for e in data.get('events') or [] if isinstance(e, dict)],
            'n_videos': data.get('n_videos') if isinstance(data.get('n_videos'), dict) else {}}


def tokens(text: str) -> int:
    return math.ceil(len(str(text).split()) * TOKENS_PER_WORD)


def lessons_prompt(genre=None, kind: str = 'long', *, lessons: dict | None = None, path=None,
                   max_tokens: int = PROMPT_TOKENS_DEFAULT) -> str:
    """The CHANNEL LESSONS block for the writer prompt: active lessons of the genre's scope, then the kind's 'all'
    scope, best first, one per kind and family, cut to max_tokens (at most 250; words x 1.35). '' while nothing is
    learned yet, so the cached prompt stays unchanged until the channel has real evidence. Freeze it per video."""
    data = lessons if isinstance(lessons, dict) else load_lessons(path)
    kind = 'long' if kind == 'long' else 'shorts'
    parent = parent_genre(genre) if genre else 'all'
    cap = max(0, min(int(max_tokens), PROMPT_TOKENS_MAX))
    scopes = [f'{kind}:{parent}', f'{kind}:all'] if parent != 'all' else [f'{kind}:all']
    lines, used = [], set()
    for scope in scopes:
        items = [item for item in data.get('lessons') or [] if isinstance(item, dict)
                 and item.get('status') == 'active' and item.get('scope') == scope and item.get('kind') in PROMPT_KINDS]
        # Best evidence first; on a tie the positive instruction ("do X") beats the negative one ("avoid Y").
        items.sort(key=lambda item: (-float((item.get('evidence') or {}).get('confidence') or 0),
                                     item.get('polarity') != 'worked', str(item.get('id'))))
        for item in items:
            key = (item['kind'] if item['kind'] != 'pacing' else 'pacing', (item.get('slots') or {}).get('family'))
            family_key = ('family', (item.get('slots') or {}).get('family'))
            if key in used or family_key in used or len(lines) >= MAX_ACTIVE:
                continue
            text = render(item)
            if not text or tokens('\n'.join([PROMPT_HEADER] + lines + ['- ' + text])) > cap:
                continue
            used.update({key, family_key})
            lines.append('- ' + text)
    return '\n'.join([PROMPT_HEADER] + lines) if lines else ''


def report(path=None) -> dict:
    """For the UI: counts, active lessons and events (no titles, no outside text)."""
    data = load_lessons(path)
    return {'n_videos': data['n_videos'], 'lessons_version': data['lessons_version'],
            'active': [{'id': les['id'], 'scope': les.get('scope'), 'text': les['text'],
                        'confidence': (les.get('evidence') or {}).get('confidence')}
                       for les in data['lessons'] if les['status'] == 'active'],
            'candidates': sum(les['status'] == 'candidate' for les in data['lessons']),
            'events': data['events'][-10:]}


# ------------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m youtuber.feedback',
                                     description="Learn from the channel's own results and write lessons.json.")
    parser.add_argument('--csv', action='append', default=[], metavar='PATH',
                        help='a YouTube Studio "Table data" CSV export (repeatable; read only, never moved)')
    parser.add_argument('--api', action='store_true',
                        help='also read public view and like counts with the YouTube Data API (1 unit per 50 '
                             'videos, metered by the market ledger; needs YOUTUBE_API_KEY in .env)')
    parser.add_argument('--prompt', metavar='GENRE', nargs='?', const='all',
                        help='print the writer CHANNEL LESSONS block (fear, explainer or a genre key)')
    parser.add_argument('--kind', choices=KINDS, default='long')
    parser.add_argument('--root', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--data-dir', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(message)s')
    for path in args.csv:
        if not Path(path).is_file():
            print(f'No such CSV file: {Path(path).name}', file=sys.stderr)
            return 2
    summary = update(args.root, csv_paths=args.csv, use_api=args.api, data_dir=args.data_dir)
    print(json.dumps(summary, indent=1))
    data = load_lessons(Path(args.data_dir or DATA) / 'lessons.json')
    active = [les for les in data['lessons'] if les['status'] == 'active']
    print(f'Active lessons: {len(active)}' + ('' if active else
                                             f' (not enough evidence yet: {MIN_N}+ videos per side are needed)'))
    for item in active:
        print(f"  [{item['scope']}] {item['text']}")
    if args.prompt is not None:
        print('\n' + (lessons_prompt(args.prompt, args.kind, lessons=data) or '(empty: nothing learned yet)'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
