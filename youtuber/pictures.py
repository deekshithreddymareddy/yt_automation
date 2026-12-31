"""Which pictures may be shown: hooks H2 (wrong or too dark), H3 (never twice) and H17a (enough real ones).

Pure functions with the edit style (youtuber/editstyle.py) as an argument. style=None changes nothing: every check then
passes, every list comes back as it was. No network, no graphics card. Written against the first real video (Dyatlov
Pass, run 34a0f272): its ski resort, its two roads with cars, its puffer jackets and its black shot are turned down, its
17 repeated pictures are found, and none of its other stock clips is lost (tests/test_youtuber_pictures.py).

  H2   veto_terms, vetoed, luma, too_dark, modern_look
  H3   signature, relation, Lookbook, find_repeats, repaint_plan, same_marks
  H17a distinct_real, real_supply

The other hooks of this group: host_plan.py (H8), screen_text.py (H4, H10), budget.py (H17c).
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from pathlib import Path

import numpy as np

from .editstyle import get

BARE = 0.03  # Up to this share of the frame with an edge in it there is nothing to look at: dunes in haze 0.004-0.024; other deserts from 0.065, a wreck far off 0.036.
_BARE: dict = {}

# ----- H2: stock that does not belong in the story ----------------------------------------------------------------

HISTORIC_BEFORE = 1980
REMOTE = re.compile(r"\b(?:mountains?|ural|urals|pass|peak|glacier|arctic|antarctic|polar|siberia\w*|taiga|tundra|wilderness|"
                    r"forests?|jungle|desert|islands?|isles?|islet|atoll|lighthouse|moor|moors|swamp|canyon|caves?|ocean|"
                    r"at sea|remote|uninhabited)\b", re.I)
# Too common among library tags to turn a clip down alone ("travel" is on half of all good landscape clips): one of
# these counts only beside another veto term.
WEAK_TERMS = frozenset({'travel', 'tourism'})
# What a story may be about in any century. Named in its own title or topic, the term is not a fault ("The Hinterkaifeck
# road"); a car, a phone or a skyscraper in a story from before 1980 still is.
PLACE_TERMS = frozenset({'road', 'winding road', 'highway', 'city', 'hotel', 'resort', 'travel', 'tourism', 'street lamp',
                         'streetlight', 'apartment'})


def _plain(text) -> str:
    """Lower-case words with single spaces, accents dropped."""
    text = unicodedata.normalize('NFKD', str(text or '')).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


# The last year of an era that is named without a number.
NAMED_ERAS = (('ancient', 500), ('medieval', 1500), ('middle ages', 1500), ('georgian', 1837), ('victorian', 1901), ('edwardian', 1910),
              ('prohibition', 1933), ('great depression', 1939), ('world war', 1945), ('cold war', 1979))
CENTURIES = {'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19, 'twentieth': 20}


def story_year(era: str) -> int | None:
    """The year of a story: the first its era names (mixer's period check reads the same one). 'January to May 1959' 1959,
    'the 1790s' 1799, 'the 19th century' 1900, 'Victorian London' 1901; '1948 to 2022' 1948: a case reopened in our time is
    still an old story."""
    text = str(era or '')
    year = re.search(r"\b(1\d{3}|20\d{2})('?s)?\b", text)
    if year:
        return int(year[1]) + (9 if year[2] else 0)
    century = re.search(r'\b(?:(\d{1,2})(?:st|nd|rd|th)|(' + '|'.join(CENTURIES) + r'))[ -]century', text, re.I)
    if century:
        return 100 * (int(century[1]) if century[1] else CENTURIES[century[2].lower()])
    return next((last for name, last in NAMED_ERAS if name in text.lower()), None)


def veto_terms(style, *, genre: str = 'fear', era: str = '', region: str = '', story: str = '') -> tuple[str, ...]:
    """The library tags that rule a stock clip out of this story, () when none do: no style, not a fear story, or a story
    that is neither from before 1980 nor in a remote place. story: the video's title and topic, and for one sentence its picture
    description too; what it names itself is no fault (PLACE_TERMS; anything at all in a story of today)."""
    terms = get(style, 'long.broll.tag_veto.historical_or_remote') or ()
    if not terms or genre != 'fear':
        return ()
    year = story_year(era)
    old = year is not None and year < HISTORIC_BEFORE
    if not old and not REMOTE.search(str(region or '')):
        return ()
    said = f' {_plain(story)} '
    return tuple(term for term in terms if not ((not old or _plain(term) in PLACE_TERMS) and re.search(_whole(term), said)))


def _whole(term: str) -> str:
    """A pattern for a term as whole words, singular or plural ('city' also 'cities')."""
    plain = _plain(term)
    return rf' (?:{plain}(?:s|es)?|{plain[:-1]}ies) ' if plain.endswith('y') else rf' {plain}(?:s|es)? '


def vetoed(tags: str, terms) -> list[str]:
    """The veto terms among a clip's comma-separated tags (whole words, singular or plural, '-' read as a space), or []
    when only a weak one is there."""
    text = f' {_plain(tags)} '
    found = [term for term in terms or () if re.search(_whole(term), text)]
    return found if any(_plain(term) not in WEAK_TERMS for term in found) else []


# ----- H2: too dark to see ----------------------------------------------------------------------------------------

def _array(picture) -> np.ndarray:
    """Any picture (path, bytes, PIL picture, OpenCV frame) as a BGR or grey array."""
    if isinstance(picture, np.ndarray):
        return picture
    import cv2
    if isinstance(picture, (str, Path, bytes, bytearray)):
        data = np.frombuffer(picture, np.uint8) if isinstance(picture, (bytes, bytearray)) else np.fromfile(str(picture), np.uint8)
        made = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if made is None:
            raise ValueError('a picture could not be read')
        return made
    return np.asarray(picture.convert('RGB'))[..., ::-1]  # A PIL picture.


def _grey(picture, size: tuple[int, int]) -> np.ndarray:
    """The picture's brightness (0-255), averaged down to size (width, height)."""
    import cv2
    made = _array(picture)
    small = cv2.resize(made, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return small if small.ndim == 2 else small[..., :3] @ np.float32((0.114, 0.587, 0.299))  # A fourth channel is alpha.


def seen_in(picture) -> float:
    """The share of a photo's 16:9 frame that has an edge in it, at the size it is seen on a phone. A tall picture, which stands whole on
    the screen, counts as full: 1.0. An almost empty dune was on the screen for 16.7 seconds (30 December 2026)."""
    import cv2
    made = _array(picture)
    tall, wide = made.shape[:2]
    if wide <= tall * 1.05:
        return 1.0
    if wide * 9 > tall * 16:
        side = (wide - round(tall * 16 / 9)) // 2
        made = made[:, side:wide - side]
    else:
        side = (tall - round(wide * 9 / 16)) // 2
        made = made[side:tall - side]
    grey = _grey(made, (640, 360))
    soft = cv2.GaussianBlur(grey, (0, 0), 1.6)   # Grain is nothing to look at.
    edge = cv2.magnitude(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / max(float(grey.mean()), 20.0)
    return float((edge > 0.12).mean())


def bare(file) -> bool:
    """Whether a photo is so empty that it is only good for a moment. Never raises: what cannot be read is not called empty."""
    key = str(file)
    if key not in _BARE:
        try:
            _BARE[key] = Path(key).suffix.lower() not in ('.mp4', '.webm', '.mov') and seen_in(key) <= BARE
        except (ValueError, OSError):
            return False
    return _BARE[key]


def luma(frames, *, fear_grade: bool = False) -> dict:
    """{'mean', 'p95'} brightness (0-255) of the part of the picture that is watched (clear of captions, tag and the host's
    corner), over a clip's frames or one picture. fear_grade: as raw stock will look after longedit.studio_grade, which
    darkens it: contrast 1.08 about the middle, brightness -0.04, the vignette. On the first video's 15 clips this
    estimate is within 4 levels of the finished picture."""
    frames = list(frames) if isinstance(frames, (list, tuple)) else [frames]
    if not frames:
        return {'mean': 0.0, 'p95': 0.0}
    grey = np.stack([_grey(frame, (96, 54)) for frame in frames])
    if fear_grade:
        grey = np.clip((grey - 128.0) * 1.08 + 128.0 - 10.2, 0, 255) * _vignette(96, 54)
    grey = grey[:, 4:39, 8:72]
    return {'mean': round(float(grey.mean()), 1), 'p95': round(float(np.percentile(grey, 95)), 1)}


def _vignette(width: int, height: int, angle: float = np.pi / 6) -> np.ndarray:
    """FFmpeg's vignette=PI/6 (studio_grade's): cos(angle x distance from the centre, 1 at a corner) to the fourth."""
    x, y = np.meshgrid(np.arange(width) - (width - 1) / 2, np.arange(height) - (height - 1) / 2)
    away = np.hypot(x, y) / np.hypot((width - 1) / 2, (height - 1) / 2)
    return np.cos(angle * away).astype(np.float32) ** 4


def too_dark(level: dict, style) -> str:
    """Why a picture with this luma() cannot be shown, or '' when it can (always '' without a style). Mean 35 or more of
    255 is fine; a night shot may go to 28 when its brightest twentieth reaches 110 (a moon, a window, snow)."""
    floor = get(style, 'long.grade.mean_luma')
    if not floor:
        return ''
    mean, bright = float(level['mean']), float(level['p95'])
    night, spark = get(style, 'long.grade.night_shot_mean_luma_min', 28), get(style, 'long.grade.night_shot_p95_luma_min', 110)
    if mean >= floor[0] or (mean >= night and bright >= spark):
        return ''
    return f'too dark: mean brightness {mean:.0f} of 255 (needs {floor[0]:g}, or {night:g} with a bright point)'


# ----- H2: what the picture itself shows (paintings have no tags) -----------------------------------------------------

# (what it is called, the question for the clip checker, the score that means yes, the veto term it goes with or None).
# Scores of fit.Matcher.logits on the first video's 113 pictures and 45 raw stock frames: the puffer jackets -4.8, the
# next picture -7.5; the ski resort -4.7 to -5.5, the next good one -7.5; the two forest roads -3.0 to -6.6, the next good
# one -7.9. One video: check the lines again on the next two.
MODERN_LOOKS = (('puffer jackets', 'people in modern puffer jackets', -6.2, None),
                ('a ski resort', 'a ski resort with buildings', -6.5, 'ski resort'),
                ('a road through the forest', 'an aerial photo of a road through a forest', -7.2, 'road'))


def modern_look(matcher, pictures: list, terms, *, era: str = '', looks=MODERN_LOOKS) -> list[str]:
    """For each picture what gives today away in it ('puffer jackets'), or ''. matcher is the clip checker (fit.matcher());
    terms come from veto_terms, so without a style or for a story of today this asks nothing. Clothes count only in a
    story from before 1980. One checker call for all pictures."""
    pictures = list(pictures)
    year = story_year(era)
    old = year is not None and year < HISTORIC_BEFORE
    asked = [look for look in looks if terms and (old if look[3] is None else look[3] in terms)]
    if not pictures or not asked or matcher is None:
        return [''] * len(pictures)
    table = np.asarray(matcher.logits(pictures, [look[1] for look in asked]), np.float64).reshape(len(pictures), -1)
    out = []
    for row in table:
        over = [(score - look[2], look[0]) for score, look in zip(row, asked) if score >= look[2]]
        out.append(max(over)[1] if over else '')
    return out


def stock_fault(clip: dict, style, terms, *, frames=(), matcher=None, era: str = '') -> str:
    """Why a stock clip cannot be used, or ''. Before the download only its tags are known (clip['about']); after it, pass
    the frames that will be shown (OpenCV): their brightness, and what they show when a matcher is given. Always '' for a style
    that is not a fear one: explainers are graded lighter and keep the clips they have today."""
    if style is None or get(style, 'parent', 'fear') != 'fear':
        return ''
    found = vetoed(str((clip or {}).get('about') or ''), terms)
    if found:
        return 'its tags say ' + ', '.join(found)
    frames = list(frames)
    if not frames:
        return ''
    dark = too_dark(luma(frames, fear_grade=True), style)
    if dark:
        return dark
    seen = [look for look in modern_look(matcher, frames, terms, era=era) if look]
    return f'it shows {seen[0]}' if len(seen) * 2 > len(frames) else ''


# ----- H3: no picture twice -------------------------------------------------------------------------------------------

THUMB = (28, 14)
REPAINTS = 12  # Pictures painted again in one video because they repeat another.
FRAMINGS = ('a wide view from far away', 'a close detail', 'seen from above', 'seen from low on the ground')


def signature(picture) -> dict:
    """{'d8': int, 'd16': int, 'thumb': list, 'hash': 16 hex digits} of a picture (a path, a PIL picture or an array). The
    two difference hashes find the same picture under another move, name or compression; the small brightness picture
    finds look-alikes, which no hash does."""
    import cv2
    grey = _grey(picture, (272, 153))

    def dhash(size: int) -> int:
        small = cv2.resize(grey, (size + 1, size), interpolation=cv2.INTER_AREA)
        return int(''.join('1' if bit else '0' for bit in (small[:, 1:] > small[:, :-1]).ravel()), 2)

    thumb = cv2.resize(grey, THUMB, interpolation=cv2.INTER_AREA)
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    d8 = dhash(8)
    return {'d8': d8, 'd16': dhash(16), 'thumb': [round(float(value), 4) for value in thumb.ravel()], 'hash': f'{d8:016x}'}


def _apart(first: int, second: int) -> int:
    return bin(first ^ second).count('1')


def likeness(first: dict, second: dict) -> float:
    """The correlation of two signatures' small pictures: 1 the same, 0 nothing alike."""
    return float(np.dot(first['thumb'], second['thumb'])) / len(first['thumb'])


def _copies(first: dict, second: dict) -> bool:
    """True when two real pictures with different names are one picture. Two typed pages of one file have the same small
    picture (correlation 0.998), so only the hashes tell them apart, and both must agree: of 780 pairs of 40 drawn pages none did (23 bits at the least), of
    105 JPEG and size copies nearly all."""
    return _apart(first['d8'], second['d8']) <= 2 and _apart(first['d16'], second['d16']) <= 20


DETAIL = 0.7  # Two look-alikes agree this much once each picture's top-to-bottom brightness is taken out of it...
PLAIN = 0.3  # ...and neither is under this much detail: two empty skies are not one place.


def _detail(sig: dict) -> tuple[np.ndarray, float]:
    rows = np.asarray(sig['thumb'], np.float64).reshape(THUMB[1], THUMB[0])
    rows = rows - rows.mean(axis=1, keepdims=True)
    return rows, float(rows.std())


def relation(first: dict, second: dict, style=None) -> str | None:
    """'same' (the same picture), 'alike' (a viewer may take it for the same place) or None. Both the hash and the small
    picture must agree before two pictures are the same one: on two nearly plain pictures (snow, sky) the hash alone
    can agree by chance. A look-alike must also match in its shapes, not only in "dark above, light below": without that a
    yellow house and an open sky passed for look-alikes of other pictures in the first video."""
    rules = 'long.dedupe.same_picture.'
    close = likeness(first, second)
    near = (_apart(first['d8'], second['d8']) <= get(style, rules + 'dhash8_max', 2)
            or _apart(first['d16'], second['d16']) <= get(style, rules + 'dhash16_max', 20))
    alike = get(style, 'long.dedupe.look_alike.thumb_correlation_min', 0.86)
    if near and close >= alike or close >= get(style, rules + 'thumb_correlation_min', 0.975):
        return 'same'
    if close < alike:
        return None
    (one, much), (two, more) = _detail(first), _detail(second)
    if min(much, more) < PLAIN or float((one * two).mean()) / (much * more) < DETAIL:
        return None
    return 'alike'


class Lookbook:
    """Every picture a video has shown so far, one per video. Chapters are painted one after another (the artist has one
    worker), so it needs no lock.

        book = Lookbook(style)
        clash = book.clash(signature(path), at=212.0, chapter=3)   # None: show it
        book.add(signature(path), name, at=212.0, chapter=3)
    """

    def __init__(self, style=None):
        self.style, self.rows, self.repaints, self.pairs = style, [], 0, 0

    def add(self, sig: dict, name, *, at: float | None = None, chapter: int | None = None, source: str = '',
            framing: float = 1.0) -> None:
        self.rows.append({'sig': sig, 'name': name, 'at': at, 'chapter': chapter, 'source': source, 'framing': framing})

    def clash(self, sig: dict, *, at: float | None = None, chapter: int | None = None, source: str = '',
              framing: float = 1.0, callback: bool = False) -> dict | None:
        """{'relation', 'with' (its name), 'gap' (seconds or None)} when this picture may not be shown beside those already
        in the book, else None (always, without a style). Allowed: a planned callback; one real photo (source) in up to
        three framings 1.3 times apart; two different real pages; a look-alike in another chapter 60 s away or more, for two
        pairs a video. source names a real picture (its archive key); leave it out for stock and paintings."""
        if self.style is None or callback:
            return None
        gap_min = get(self.style, 'long.dedupe.look_alike.min_gap_s', 60)
        apart = get(self.style, 'long.cut.size_change_between_framings_min', 1.3)
        most = get(self.style, 'long.dedupe.framings_of_one_real_photo_max', 3)
        found, far = None, 0
        framings = [row['framing'] for row in self.rows if source and row['source'] == source]
        if framings:
            if len(framings) < most and all(max(framing, old) / min(framing, old) >= apart - 1e-6 for old in framings):
                return None
            last = next(row for row in reversed(self.rows) if row['source'] == source)
            return {'relation': 'same', 'with': last['name'], 'gap': _gap(at, last['at'])}
        for row in reversed(self.rows):
            how = relation(row['sig'], sig, self.style)
            if how is None or source and row['source'] and not _copies(row['sig'], sig):
                continue  # Two real pages, or two real photos, of one case look alike because they are real.
            if source and row['source']:
                how = 'same'
            gap = _gap(at, row['at'])
            answer = {'relation': how, 'with': row['name'], 'gap': gap}
            if how == 'same':
                return answer
            if (chapter is not None and chapter == row['chapter']) or gap is None or gap < gap_min:
                found = found or answer
            else:
                far += 1
                if self.pairs + far > get(self.style, 'long.dedupe.look_alike.max_pairs_per_video', 2):
                    found = found or answer
        if found is None:
            self.pairs += far
        return found


def _gap(first, second):
    return None if first is None or second is None else round(abs(float(first) - float(second)), 2)


def find_repeats(rows, style) -> list[dict]:
    """The check on a finished shot list: every picture that should not have been shown. rows, in order: {'name', 'sig',
    'at', 'chapter'} and optionally 'source', 'framing', 'callback'. Answers {'name', 'at', 'relation', 'with', 'gap'}."""
    book, out = Lookbook(style), []
    for row in rows:
        about = {'at': row.get('at'), 'chapter': row.get('chapter'), 'source': row.get('source') or '',
                 'framing': float(row.get('framing') or 1.0)}
        clash = book.clash(row['sig'], callback=bool(row.get('callback')), **about)
        if clash:
            out.append({'name': row['name'], 'at': row.get('at'), **clash})
        book.add(row['sig'], row['name'], **about)
    return out


def repaint_plan(painted, book: Lookbook, *, chapter: int, seed='', last: bool = False) -> tuple[list[dict], list]:
    """After a chapter's pictures are painted: which descriptions to paint once more, and which repeats must be given up.
    painted, in order: {'text' (the description), 'file' or 'sig', 'at' (estimated seconds, or None)}, one per file. Every
    picture that is kept goes into the book. seed is the run's id. Call it again with the repainted pictures and last=True: what
    still repeats is then given up (same_marks), and costs nothing of the budget.
    Returns ([{'text', 'prompt' (with another framing), 'seed', 'clash'}], [texts over the video's 12 repaints])."""
    again, over = [], []
    turn = seed if isinstance(seed, int) else zlib.crc32(str(seed).encode())
    for place, row in enumerate(painted):
        sig = row.get('sig') or signature(row['file'])
        clash = book.clash(sig, at=row.get('at'), chapter=chapter)
        if clash is None:
            book.add(sig, row['text'], at=row.get('at'), chapter=chapter)
        elif last or book.repaints >= REPAINTS:
            over.append(row['text'])
        else:
            framing = FRAMINGS[(turn + book.repaints) % len(FRAMINGS)]
            again.append({'text': row['text'], 'prompt': f"{framing}, {row['text']}", 'clash': clash,
                          'seed': 700000 + chapter * 1000 + place})
            book.repaints += 1
    return again, over


def same_marks(pictures, starts, end: float, *, bad=(), hosted=(), cap: float = 6.0) -> tuple[dict[int, int], list[int]]:
    """A sentence with no picture of its own (None) or with a repeat nothing could replace (bad) stays on the picture before
    it. Returns ({sentence: the earlier sentence whose picture goes on}, [sentences nothing can carry: that picture would be
    held over cap seconds, or the host or the start of the chapter comes before]). For those the order is a second framing
    of a real picture, a map or a card, and only then the host. starts are the sentences' start times, end the chapter's."""
    marks, open_, shown = {}, [], None
    bad, hosted = set(bad), set(hosted)
    for index, picture in enumerate(pictures):
        if index in hosted:
            shown = None
        elif picture and index not in bad:
            shown = index
        else:
            until = starts[index + 1] if index + 1 < len(starts) else end
            if shown is not None and until - starts[shown] <= cap + 1e-6:
                marks[index] = shown
            else:
                open_.append(index)
                shown = None
    return marks, open_


# ----- H17a: enough real pictures before the script is written ----------------------------------------------------------

REAL_KINDS = ('photo', 'portrait', 'document', 'newspaper', 'map', 'scan', 'drawing', 'print')


def distinct_real(records, *, bits: int = 6) -> list[dict]:
    """The story's own real pictures among the archive's records, each once: no stock, no painting, and one entry for two
    copies of a photo (the same page, the same title without its size or '(cropped)', or hashes within bits). A number or a
    year in brackets stays part of the title: 'Tent (1)' and 'Tent (2)' are two photos. So are two records with one title
    ('The Evening Star') whose hashes differ, unless one is a crop."""
    kept: list[dict] = []
    for record in records or ():
        if not isinstance(record, dict) or record.get('ai') or str(record.get('source') or '').lower() in ('stock', 'ai', 'pexels', 'pixabay', 'coverr'):
            continue
        if str(record.get('kind') or 'photo').lower() not in REAL_KINDS:
            continue
        title = str(record.get('title') or '')
        cropped = bool(re.search(r'\bcrop', title, re.I))
        name = re.sub(r'\.(?:jpe?g|png|tiff?|gif|webp|pdf|djvu)$|\(crop[^)]*\)|\b\d{3,5}\s?(?:px|x\s?\d{3,5})\b', ' ', title, flags=re.I)
        name = re.sub(r'\W+', ' ', name.lower()).strip()
        key, made = str(record.get('key') or ''), record.get('hash')
        made = int(made, 16) if isinstance(made, str) and made else made

        def copy(old: dict) -> bool:
            if key and key == old['key']:
                return True
            if made is not None and old['hash'] is not None:
                return _apart(int(made), old['hash']) <= bits or bool(name) and name == old['name'] and (cropped or old['cropped'])
            return bool(name) and name == old['name']

        if any(copy(old) for old in kept):
            continue
        kept.append({'key': key, 'name': name, 'hash': None if made is None else int(made), 'cropped': cropped, 'record': record})
    return [row['record'] for row in kept]


LENGTHS = (10, 15, 20)  # The video lengths the app has (longform.MINUTES).


def real_supply(records, minutes: float, style, *, answered: bool = True, can_shorten: bool = False,
                better_waiting: bool = False, lengths=LENGTHS) -> dict:
    """{'action', 'count', 'needed', 'note'} before a true story's script is written. action:
      'go'          enough (12 distinct real pictures for each 10 minutes), or a style without this gate, or no style
      'shorter'     enough for a shorter length the app has ('minutes': 15 pictures carry 10 minutes, not 20); else, 6 or more:
                    a 6-8 minute video, only when can_shorten, since the app has no such length yet
      'warn'        6 or more, at the length asked, with the note in run['notes']
      'next_topic'  fewer than 6, or 6-11 while a topic with enough is waiting (better_waiting)
      'retry'       the archives did not answer: that is not a count of 0"""
    per_ten = get(style, 'long.broll.supply.per_10min_min')
    if not per_ten:
        return {'action': 'go', 'count': None, 'needed': None, 'note': ''}
    needed = int(np.ceil(per_ten * float(minutes) / 10))
    if not answered:
        return {'action': 'retry', 'count': None, 'needed': needed,
                'note': 'The archives did not answer, so the real pictures of this story are not counted yet.'}
    count, few = len(distinct_real(records)), get(style, 'long.broll.supply.shorter_video_from', 6)
    row = {'count': count, 'needed': needed}
    found = f'{count} real pictures found for this story, {needed} needed for {minutes:g} minutes'
    if count >= needed:
        return {**row, 'action': 'go', 'note': f'{found}.'}
    if count < few:
        return {**row, 'action': 'next_topic', 'note': f'{found}: another topic is taken.'}
    fits = [length for length in lengths or () if length < minutes and count >= np.ceil(per_ten * length / 10)]
    if fits:
        return {**row, 'action': 'shorter', 'minutes': max(fits), 'note': f'{found}: made {max(fits)} minutes long.'}
    if better_waiting:
        return {**row, 'action': 'next_topic', 'note': f'{found}: a topic with enough is taken first.'}
    if can_shorten:
        low, high = get(style, 'long.broll.supply.shorter_video_min', (6, 8))
        length = int(min(high, minutes, max(low, count * 10 // per_ten)))
        return {**row, 'action': 'shorter', 'minutes': length, 'note': f'{found}: made {length} minutes long.'}
    return {**row, 'action': 'warn', 'note': f'{found}: it will lean on stock and painted pictures.'}
