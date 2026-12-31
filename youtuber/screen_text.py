"""Text on the picture: hooks H4 (a date, place or name appears as it is said) and H10 (captions without flashes).

Pure functions with the edit style (youtuber/editstyle.py) as an argument. label_rows answers None and tidy_cues the same
cues when style is None, so the caller goes on as today. Written against the first real video (Dyatlov Pass): 9 of its 15
labels came before the sentence that says them, and 33 of its 268 captions were on screen under 0.83 s
(tests/test_youtuber_pictures.py).
"""
from __future__ import annotations

import re
import unicodedata

from .editstyle import get

# ----- H4: labels on the spoken word -----------------------------------------------------------------------------------

MONTHS = ('january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november',
          'december')
SHORT_MONTHS = {name: number for number, month in enumerate(MONTHS, 1) for name in (month, month[:3])} | {'sept': 9}
_ONES = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh',
         'twelfth', 'thirteenth', 'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth', 'nineteenth')
ORDINALS = {**{word: n for n, word in enumerate(_ONES, 1)}, 'twentieth': 20, 'thirtieth': 30, 'thirtyfirst': 31,
            **{f'twenty{word}': 20 + n for n, word in enumerate(_ONES[:9], 1)}}
NUMBERS = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen '
           'eighteen nineteen twenty').split()
SMALL = frozenset('the of a an in on at to near by from and'.split())
TOGETHER = 10.0  # Seconds within which a label's place and date must both be said to be one stamp.


# 'New York', 'San Francisco', 'Fort Worth': two capitals running that begin like this are a place, never a person.
PLACE_STARTS = frozenset('new san santa los las saint st fort port cape great united hong puerto costa rio buenos tel el soviet '
                         'long rhode central upper lower'.split())
PLACE_ENDS = frozenset('states kingdom republic union city town county island islands beach springs falls heights hills creek '
                       'bay harbor harbour square bridge scotia columbia carolina dakota lanka africa korea'.split())


def place_name(words) -> bool:
    """True when capitalised words running ('New York', 'Long Beach') are a place and not a person."""
    plain = [_clean(word) for word in words]
    return len(plain) > 1 and (plain[0] in PLACE_STARTS or plain[-1] in PLACE_ENDS)


def _clean(word) -> str:
    text = str(word or '').replace('\u2019', "'")
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]', '', re.sub(r"'s\b", '', text))


def _date_of(part: str) -> dict | None:
    """{'day', 'month', 'year'} (None where not given) when a piece of a label is a date, else None."""
    words = [_clean(word) for word in re.split(r'[\s,]+', part) if _clean(word)]
    day = month = year = None
    for word in words:
        if word in SHORT_MONTHS:
            month = SHORT_MONTHS[word]
        elif re.fullmatch(r'(?:1\d|20)\d\d', word):
            year = int(word)
        elif re.fullmatch(r'\d{1,2}(?:st|nd|rd|th)?', word) and 1 <= int(re.match(r'\d+', word)[0]) <= 31:
            day = int(re.match(r'\d+', word)[0])
        elif word not in ('early', 'mid', 'late', 'around', 'circa', 'c'):
            return None
    if month is None and (year is None or day is not None):
        return None
    return {'day': day, 'month': month, 'year': year}


def label_parts(text: str) -> list[dict]:
    """The pieces of a label: [{'text', 'date' (or None)}]. 'Vizhai, 26 January 1959' is a place and a date."""
    pieces = [piece.strip() for piece in re.split(r'\s*(?:[·•|]|,|\s[-–—]\s)\s*', ' '.join(str(text or '').split())) if piece.strip()]
    parts: list[dict] = []
    for piece in pieces:
        date = _date_of(piece)
        before = parts[-1]['date'] if parts else None
        if date and before and before['year'] is None and date['month'] is None:  # 'May 26, 1959' was cut in two.
            parts[-1] = {'text': f"{parts[-1]['text']}, {piece}", 'date': {**before, 'year': date['year']}}
        else:
            parts.append({'text': piece, 'date': date})
    return parts


def _tokens(words, start: float, end: float) -> list[tuple]:
    """(the word in plain letters, start, end, the word as written)."""
    return [(_clean(word['word']), float(word['start']), float(word['end']), str(word['word'])) for word in words
            if start - 0.05 <= float(word['start']) < end]


def _month(entry: tuple) -> int | None:
    """The month a spoken word names. "may" and "march" without a capital are verbs."""
    if entry[0] not in MONTHS or len(entry) > 3 and entry[3].lstrip('"\'(\u2018\u201c')[:1].islower():
        return None
    return MONTHS.index(entry[0]) + 1


# After "on the twentieth" a sentence goes on with one of these; any other word is what is counted ("on the second floor").
AFTER_A_DAY = frozenset('the a an they he she it we i his her their nobody no one and but when after before with at in near'.split())


def _day_ends(said: list[tuple], at: int) -> bool:
    """True when the ordinal at this place stands alone ("on the twentieth, ..."), not before a noun ("the first tent")."""
    if at + 1 >= len(said) or len(said[at]) > 3 and re.search(r"[,.;:!?]['\"\u2019\u201d)]*$", said[at][3]):
        return True
    after = said[at + 1]
    return after[0] in AFTER_A_DAY or len(after) > 3 and after[3][:1].isupper()


def _day_at(said: list[tuple], at: int, month_now: int | None) -> tuple[int, int, float, float] | None:
    """(day, month, start, end) when a date is said at this place: '26 February', '4 and 5 May', 'the twelfth of February',
    'February 26', 'February the twelfth', or 'on the twentieth' in a sentence after one about February. '9 hikers' and
    'the first time' are no dates."""
    day, bare = _day(said[at][0])
    if day is None:
        return None
    first = at
    if said[at][0] in ORDINALS and day < 10 and at and said[at - 1][0] in ('twenty', 'thirty'):
        day, first = day + (20 if said[at - 1][0] == 'twenty' else 30), at - 1
    place = at + 1
    if place + 1 < len(said) and said[place][0] in ('and', 'or', 'to') and _day(said[place + 1][0])[0] is not None:
        place += 2
    if place < len(said) and said[place][0] == 'of':
        place += 1
    if place < len(said) and _month(said[place]):
        return day, _month(said[place]), said[first][1], said[place][2]
    before = first - 1 - (first > 1 and said[first - 1][0] == 'the')
    if before >= 0 and _month(said[before]) and (bare or _day_ends(said, at) or said[at][0][:1].isdigit()):
        return day, _month(said[before]), said[before][1], said[at][2]
    if not bare and month_now is not None and first > 1 and said[first - 1][0] == 'the' and _day_ends(said, at) \
            and said[first - 2][0] in ('on', 'by', 'until', 'till'):
        return day, month_now, said[first][1], said[at][2]
    return None


def _day(word: str) -> tuple[int | None, bool]:
    """(the day a spoken word gives, whether it needs its month beside it): '26' does, 'twentieth' does not."""
    if word in ORDINALS:
        return ORDINALS[word], False
    match = re.fullmatch(r'(\d{1,2})(st|nd|rd|th)?', word)
    return (int(match[1]), not match[2]) if match and 1 <= int(match[1]) <= 31 else (None, True)


def date_said(date: dict, said: list[tuple]) -> list[tuple[float, float]]:
    """When the voice gives this date: '26 February 1959' said in full or without its year; 'the twentieth' after a
    sentence about February; 'the next day' after the day before was named. Never when it says another month or year."""
    found, month_now, dated = [], None, None
    for at, entry in enumerate(said):
        word, start, end = entry[:3]
        years = [int(near[0]) for near in said[at:at + 5] if re.fullmatch(r'(?:1\d|20)\d\d', near[0])]
        clash = date['year'] is not None and years and years[0] != date['year']
        last = max([end, *(near[2] for near in said[at:at + 4] if _month(near) or near[0] == str(date['year']))])
        spoken = _day_at(said, at, month_now)
        if _month(entry):
            month_now = _month(entry)
            if date['day'] is None and date['month'] == month_now and not clash:
                found.append((start, last))
        elif date['month'] is None and word == str(date['year']):
            found.append((start, end))
        if spoken is not None:
            dated = spoken[:2]
            if (date['day'], date['month']) == dated and not clash:
                found.append((spoken[2], max(spoken[3], last)))
        elif word == 'day' and at and said[at - 1][0] in ('next', 'following') and dated:
            dated = (dated[0] + 1, dated[1])
            if (date['day'], date['month']) == dated and dated[0] <= 28:
                found.append((said[at - 1][1], end))
    return found


def text_said(text: str, said: list[tuple]) -> list[tuple[float, float]]:
    """When the voice says most (over half) of a label's own words: every shortest stretch of 14 words that holds as many
    of them as any does."""
    want = {_clean(word) for word in re.split(r'[\s/-]+', text)} - SMALL - {''}
    if not want:
        return []
    rows = []
    for at in range(len(said)):
        if said[at][0] not in want:
            continue
        seen: set = set()
        for stop in range(at, min(len(said), at + 14)):
            if said[stop][0] in want and said[stop][0] not in seen:
                seen.add(said[stop][0])
                rows.append((len(seen), stop - at, said[at][1], said[stop][2]))
    most = max((row[0] for row in rows), default=0)
    if most * 2 <= len(want):
        return []
    short = min(row[1] for row in rows if row[0] == most)
    return [(row[2], row[3]) for row in rows if row[0] == most and row[1] == short]


def label_hold(text: str, style=None) -> float:
    """Seconds a label stands still after it is typed: long enough to read twice (0.6 s a word, 2 to 7 s)."""
    rule = 'long.text.hold_s.'
    return min(get(style, rule + 'cap', 7.0),
               max(get(style, rule + 'floor', 1.5), get(style, rule + 'per_word', 0.6) * len(re.findall(r'\w+', text)))
               + get(style, rule + 'plus', 0.5))


def type_step(text: str, style=None) -> int:
    """Milliseconds a letter, a whole number (an ASS \\t tag takes no fractions), so that typing ends within a second."""
    return max(1, int(min(get(style, 'long.text.typewriter_step_ms_max', 45),
                          1000 * get(style, 'long.text.typewriter_max_s', 1.0) / max(1, len(text)))))


def _without_day(part: dict, told: list[tuple], start: float) -> dict:
    """'DECEMBER 4, 1872' over a voice that says only "In December 1872" is DECEMBER 1872: a stamp gives what is heard. The
    year must be said with the month; a voice that names another day of that month leaves the label out."""
    date = part['date']
    if not date or None in (date['day'], date['month'], date['year']):
        return part
    month = None
    for at, entry in enumerate(told):
        named = _day_at(told, at, month)
        if named is not None and named[1] == date['month'] and named[2] >= start - 0.05:
            return part
        month = _month(entry) or month
    years = [entry[1] for entry in told if entry[0] == str(date['year'])]
    times = [time for time in date_said({**date, 'day': None}, told) if time[0] >= start - 0.05
             and any(-0.05 <= year - time[0] <= 1.5 for year in years)]
    text = f"{MONTHS[date['month'] - 1].capitalize()} {date['year']}"
    return {**part, 'text': text, 'date': {**date, 'day': None}, 'times': times} if times else part


def _stamp(parts: list[dict], style) -> str:
    text = ', '.join(part['text'] for part in parts if not part['date'])
    dates = ' '.join(part['text'] for part in parts if part['date'])
    text = ' · '.join(piece for piece in (text, dates) if piece)
    return text.upper() if get(style, 'long.text.stamp.case') == 'upper' else text


def _number_words(word: str) -> str:
    """A number as digits, whether it is written '9' or 'nine', so that a label and the voice can be compared."""
    return str(ORDINALS.get(word) or (NUMBERS.index(word) if word in NUMBERS else word))


def _backed(part: dict, told: list[tuple], sources: str | None) -> dict | None:
    """The part as far as the voice or the sources bear it out, or None. Every word of a place or a name must be heard by then
    or stand in the sources, and a number must be heard; a year that neither gives is taken off the date."""
    heard, known = {_number_words(entry[0]) for entry in told}, None
    if sources:
        known = {_number_words(_clean(word)) for word in re.split(r'[\s/–—-]+', sources)}
    date = part['date']
    if date:
        year = str(date['year'])
        if known is None or date['year'] is None or date['month'] is None or year in heard or year in known:
            return part
        text = re.sub(r'[\s,]*\b' + year + r'\b', '', part['text']).strip(' ,')
        return {**part, 'text': text, 'date': {**date, 'year': None}} if text else None
    own = {_number_words(_clean(word)) for word in re.split(r'[\s/-]+', part['text'])} - SMALL - {''}
    for word in own - heard:
        same = len(word) >= 5 and any(entry[:5] == word[:5] for entry in heard | (known or set()))  # 'Reopened' over 'reopen'.
        if re.search(r'\d', word) or not (same or word in (known or ())):
            return None
    return part


def label_rows(plan: dict, segments: list[dict], words: list[dict], style, *, shown: dict | None = None, offset: float = 0.0,
               quiet=(), sources: str | None = None) -> tuple[list[dict], list[str]] | None:
    """(rows, notes) for a chapter's labels, or None without a style or without any word times (the caller keeps
    longedit.fear_captions' own times: nothing is known of what is said when).

    rows, in order: {'index' (segment), 'text', 'start', 'end', 'step' (ms a letter), 'said' (when the voice gives it)}, in
    chapter seconds, as fear_captions gives them. A label starts on the first spoken word of its date, place or name. The
    pieces the voice never says are left out ('Ivdel, Sverdlovsk Oblast' over "In Ivdel, prosecutors..." is IVDEL), and a
    label with none is not shown. words are in chapter time (card included). shown is one dict for the whole video: what was
    shown and when, so nothing is shown twice (a name again after 3 minutes); offset is the chapter's start in the video.
    quiet are windows that must stay free of labels (held reveals). sources is the case file: what a label says beyond the
    voice must stand there, and without it only what the voice says is shown."""
    if style is None or not words:
        return None
    shown = {} if shown is None else shown
    card, rows, notes = float(plan.get('card') or 0.0), [], []
    earliest, last = card + 1.3 if card > 0 else 0.0, float(plan['duration']) - 0.2
    again = get(style, 'long.text.name_card.reshow_after_s', 180)
    for span in plan['segments']:
        segment = segments[span['index']] if span['index'] < len(segments) else {}
        label = ' '.join(str(segment.get('caption') or '').split())
        if not label:
            continue
        said = _tokens(words, float(span['start']), float(span['end']))
        told = _tokens(words, 0.0, float(span['end']))  # "On the twentieth": the month was named in a segment before.
        parts = [{**part, 'times': [time for time in date_said(part['date'], told) if time[0] >= float(span['start']) - 0.05]
                  if part['date'] else text_said(part['text'], said)} for part in label_parts(label)]
        parts = [part if part['times'] else _without_day(part, told, float(span['start'])) for part in parts]
        parts = [part and _backed(part, told, sources) or {**part, 'times': []} for part in parts]
        spoken = [part for part in parts if part['times']]
        if not spoken:
            notes.append(f'Label "{label}" is not shown: the voice never says it.')
            continue
        lead = next((part for part in spoken if part['date']), spoken[0])['times'][0]
        kept = []
        for part in spoken:
            time = min(part['times'], key=lambda span_: abs(span_[0] - lead[0]))
            if abs(time[0] - lead[0]) <= TOGETHER:
                kept.append({**part, 'time': time})
        keys = [_clean(part['text']) for part in kept]
        if all(key in shown for key in keys) and (any(part['date'] for part in kept)
                                                  or offset + kept[0]['time'][0] - max(shown[key] for key in keys) < again):
            notes.append(f'Label "{label}" is not shown again.')
            continue
        text = _stamp(kept, style)
        begin, over = min(part['time'][0] for part in kept), max(part['time'][1] for part in kept)
        start = max(begin, earliest)
        step = type_step(text, style)
        typed = step * len(text) / 1000
        end = min(last, start + typed + get(style, 'long.text.hold_s.cap', 7.0),
                  max(start + typed + label_hold(text, style), over + 0.3))
        hold = next(((a, b) for a, b in quiet or () if a < end and b > start), None)
        if hold is not None:
            end = hold[0]
        if rows and start < rows[-1]['end'] + 0.3:
            rows[-1]['end'] = round(start - 0.3, 3)
            if rows[-1]['end'] - rows[-1]['start'] < 1.5:
                notes.append(f'Label "{rows[-1]["text"]}" is not shown: the next one follows at once.')
                rows.pop()
        if end - start - typed < 1.0:
            notes.append(f'Label "{label}" is not shown: there is no time to read it.')
            continue
        if any(part['times'] and part['text'] not in label for part in kept):
            notes.append(f'Label "{label}" is shown as "{text}": the voice does not say the day.')
        elif len(kept) < len(parts):
            missing = ', '.join(part['text'] for part in parts if not any(part['text'] == one['text'] for one in kept))
            notes.append(f'Label "{label}" is shown as "{text}": the voice does not say {missing}.')
        shown.update({key: offset + start for key in keys})
        rows.append({'index': span['index'], 'text': text, 'start': round(start, 3), 'end': round(end, 3), 'step': step,
                     'said': (round(begin, 3), round(over, 3))})
    return rows, notes


JOB_ENDS = re.compile(r"^(?:from|who|whose|on|in|at|with|nicknamed|called|born|aged|the one|his|her|he|she|they|and (?:he|she|they|one))\b|\d", re.I)
JOB_TELLS = re.compile(r"\b(?:died|dead|killed|found|missing|murder\w*|victims?|last|lost|never|bod(?:y|ies)|drowned|suspect\w*|accused|arrested|convicted|guilty|"
                       r"surviv\w+|disappear\w*|vanish\w*|remains|wreck\w*|sighted|spotted)\b", re.I)
JOB_LONGEST = 44


def job_of(text: str) -> str:
    """What somebody was, from the first words of the fact sheet's line about them: "Technical sergeant and flight engineer, from Saginaw,
    Michigan..." -> "Technical sergeant and flight engineer". '' when it is long, or tells what the story holds back."""
    first = re.split(r'[.;:(]|\s[-\u2013\u2014]\s|\b(?:who|whose|that|which)\b', ' '.join(str(text or '').split()), maxsplit=1)[0]
    kept = ''
    for piece in first.split(', '):
        piece = piece.strip(' ,')
        longer = f'{kept}, {piece}' if kept else piece
        if kept and len(longer) > JOB_LONGEST:
            longer = f"{kept}, {piece.split(' and ')[0]}"
        if not piece or JOB_ENDS.search(piece) or len(longer) > JOB_LONGEST:
            break
        kept = longer
    return '' if JOB_TELLS.search(kept) else kept[:1].upper() + kept[1:]


def names_on_paintings(rows: list[dict], shots: list[dict], people) -> list[int]:
    """The rows that put a real person's name over a painted picture (TX8, HN3: a real name on an invented face). people are
    the story's full names. The caller drops the label or shows the person's real photo there."""
    names = [{_clean(word) for word in str(person).split()} - {''} for person in people or ()]
    out = []
    for number, row in enumerate(rows):
        words = {_clean(word) for word in row['text'].split()}
        if any(name and name <= words for name in names) and any(
                shot['kind'] == 'picture' and not shot.get('real') and shot['start'] < row['end'] and shot['end'] > row['start']
                for shot in shots):
            out.append(number)
    return out


# ----- H10: captions ---------------------------------------------------------------------------------------------------

WEAK = frozenset('a an the of in on at to and but or his her their'.split())
BREAK_BEFORE = frozenset('and but or because when where while who which that as if so in on at from with into for to '
                         'under over after before by than about around between'.split())
# Words that lean on the next one: "there / wasn't", "nine / were red oak", "a new / bomber".
LEANS = frozenset('there between two three four five six seven eight nine ten eleven twelve both each every no '
                  'new old small little big long young whole same own few several many flight'.split())
# Words whose sense comes right after them: "and a sergeant they call Rip is / on a bomber", "and he / keeps walking".
OPEN_ENDED = frozenset('is are was were be been am isnt arent wasnt werent has have had can could will would should must may might do does did not '
                       'i you he she it we they im youre were theyre my your its our this these those very so about from with for by near past like than as '
                       'if because into onto over under'.split())   # As _clean gives them.
FRAME = 1 / 30


def _one_place(last: str, following: str) -> bool:
    """"Saginaw, / Michigan," is one name: a comma between two capitals with a comma or the end right after."""
    return last.endswith(',') and last[:1].isupper() and following[:1].isupper() and following.endswith((',', '.', '!', '?'))


def _cue_words(cue: dict) -> list[dict]:
    """A cue's words with times shared out by their length, as voice.time_words does within a line."""
    texts = str(cue['text']).split()
    total = sum(len(text) + 1 for text in texts) or 1
    at, span, out = float(cue['start']), float(cue['end']) - float(cue['start']), []
    for text in texts:
        until = at + span * (len(text) + 1) / total
        out.append({'word': text, 'start': at, 'end': until})
        at = until
    return out


# A full stop after one of these, or after a single capital ("J. Smith"), ends no sentence.
SHORTENED = frozenset('mr mrs ms dr st lt col gen capt sgt prof rev vs jr'.split())


def _ends(word: str, following: str = '') -> bool:
    bare = word.rstrip('"\'”’)')
    if bare.endswith('.') and (bare.lstrip('"\'“‘(')[:-1].lower() in SHORTENED or re.fullmatch(r'["\'“‘(]*[A-HJ-Z]\.', bare)):
        return not following
    if bare.lower() == 'no.' and following[:1].isdigit():
        return False
    if re.search(r'\b[a-z]\.[a-z]\.$', bare):  # "at 3 a.m. on": only a capital after it starts a sentence.
        return not following[:1].islower()
    return bare.endswith(('.', '!', '?', '…'))


def tidy_cues(cues: list[dict], style, *, words: list[dict] | None = None, cuts=()) -> list[dict]:
    """The same captions, broken by sense: none under 0.83 s or of one word where a sentence allows it, none ending on "the" or
    "of", none over 42 letters. Each sentence is broken anew at the cheapest places (after a comma, before "and", "from"...).
    The words, their order and the times of a sentence's first and last word stay. words (the narration's, in the cues' time)
    give exact breaks where there are some; without them a cue's time is shared out over its letters. cuts are the picture's
    cuts: a caption that would leave just before or come just after one is moved onto it. style=None: the cues as they are."""
    if style is None:
        return cues
    limit = get(style, 'long.captions.chars_per_line', 42)
    shortest, longest = get(style, 'long.captions.min_cue_s', 0.83), get(style, 'long.captions.max_cue_s', 7.0)
    fastest = get(style, 'long.captions.cps_max', 20)
    weak = frozenset(get(style, 'long.captions.never_end_a_cue_on') or WEAK)
    said = [dict(word) for word in words] if words else [word for cue in cues for word in _cue_words(cue)]
    if not said or ' '.join(word['word'] for word in said).split() != ' '.join(str(cue['text']) for cue in cues).split():
        said = [word for cue in cues for word in _cue_words(cue)]  # Other words than the captions': their own are used.
    sentences: list[list[dict]] = [[]]
    for word, after in zip(said, [*said[1:], None]):
        sentences[-1].append(word)
        if _ends(word['word'], after['word'] if after else ''):
            sentences.append([])
    sentences = _join_short([row for row in sentences if row], shortest)
    out = []
    for sentence in sentences:
        for first, last in _breaks(sentence, limit, shortest, longest, fastest, weak):
            out.append({'start': sentence[first]['start'], 'end': sentence[last]['end'],
                        'text': ' '.join(word['word'] for word in sentence[first:last + 1])})
    tail = get(style, 'long.captions.tail_after_speech_s', 0.5)
    for cue, after in zip(out, [*out[1:], None]):
        if after and after['start'] - cue['end'] < 0.4:
            cue['end'] = max(cue['end'], after['start'])  # As today: a short gap is no reason to blink.
            continue
        # Nothing follows at once: it stays half a second for slow readers (CP3), and is gone before the next one.
        room = after['start'] - get(style, 'long.captions.gap_frames', 2) * FRAME if after else float('inf')
        cue['end'] = max(cue['end'], min(room, max(cue['start'] + shortest, min(cue['end'] + tail, cue['start'] + longest))))
    out = _snap(out, sorted(float(cut) for cut in cuts or ()), get(style, 'long.captions.snap_to_cut_within_s', 0.5))
    return [{**cue, 'start': round(cue['start'], 3), 'end': round(cue['end'], 3)} for cue in out]


def _join_short(sentences: list[list[dict]], shortest: float) -> list[list[dict]]:
    """A sentence too short to be a caption ("Nobody.") is broken together with a neighbour close by, so that it can share a
    caption with the end or the start of it."""
    out: list[list[dict]] = []
    for row in sentences:
        before = out[-1] if out else None
        short = lambda one: len(one) == 1 or one[-1]['end'] - one[0]['start'] < shortest
        if before and (short(row) or short(before)) and row[0]['start'] - before[-1]['end'] < 0.7:
            before.extend(row)
        else:
            out.append(list(row))
    return out


GOES_WITH = frozenset('on off up down out back in over away along through around together'.split())
COUNTED = frozenset('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen '
                    'twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million'.split())
PRONOUNS = frozenset('it him her them me us you'.split())


def _torn(sentence: list[dict], stop: int) -> float:
    """What a break before this word tears apart: "That's when Hatton comes / on, William", "the men start coming / in out of the dark",
    "there's nobody / in it,", "four hundred / and forty miles". 0.0: nothing."""
    last, word = _clean(sentence[stop - 1]['word']), sentence[stop]['word']
    if sentence[stop - 1]['word'][-1:] in ',;:.!?':
        return 0.0
    after = sentence[stop + 1]['word'] if stop + 1 < len(sentence) else ''
    bare, then = _clean(word), _clean(after)
    number = lambda text: _clean(text.split('-')[0]) in COUNTED or text[:1].isdigit()  # noqa: E731
    if number(sentence[stop - 1]['word']) and (number(word) or bare == 'and' and number(after) and last in ('hundred', 'thousand')):
        return 3.0
    if bare in GOES_WITH and (word[-1:] in ',.!?' or then in BREAK_BEFORE - {'that', 'which', 'as'} or then == 'out'):
        return 2.4
    if last == 'one' and bare in ('after', 'by', 'at') and then in ('another', 'one', 'a') or last in ('after', 'by') and bare in ('another', 'one') \
            and stop > 1 and _clean(sentence[stop - 2]['word']) == 'one':
        return 2.4
    if (bare in GOES_WITH or bare in ('with', 'to', 'for', 'at', 'of', 'from', 'by')) and then in PRONOUNS and after[-1:] in ',.!?':
        return 2.0
    return 0.0


def _breaks(sentence: list[dict], limit: int, shortest: float, longest: float, fastest: float, weak) -> list[tuple[int, int]]:
    """Where one sentence is cut into captions: the way with the lowest cost."""
    count = len(sentence)
    best: list[tuple] = [(0.0, -1)] + [(float('inf'), -1)] * count
    for stop in range(1, count + 1):
        length = -1
        for start in range(stop - 1, -1, -1):
            length += len(sentence[start]['word']) + 1
            if length > limit and start < stop - 1:
                break
            seconds = sentence[stop - 1]['end'] - sentence[start]['start']
            cost = 1.0 + (length / limit - 0.75) ** 2  # Few captions, each about three quarters of a line.
            cost += 18.0 * max(0.0, shortest - seconds) + 3.0 * max(0.0, seconds - longest)
            cost += 0.05 * max(0.0, length / max(seconds, 0.1) - fastest)
            if stop < count and _ends(sentence[stop - 1]['word'], sentence[stop]['word']):
                cost -= 0.8  # Two sentences broken together (_join_short) still part where the first one ends.
            if stop - start == 1 and count > 1:
                cost += 4.0
            if stop < count:
                cost += _torn(sentence, stop)
                last, following = sentence[stop - 1]['word'], sentence[stop]['word']
                if _clean(last) in weak and not _ends(last, following):
                    cost += 3.0
                if last[:1].isupper() and last[-1:].isalpha() and following[:1].isupper():
                    cost += 1.5  # Never through a name: "Yuri / Yudin", "William / Hatton, he's".
                if _one_place(last, following):
                    cost += 1.0
                elif following.endswith((',', '.', '!', '?')) and not last.endswith((',', ';', ':')) and not _ends(last, following):
                    cost += 1.2  # The last word of a thought alone at the start of a line: "the Mediterranean / is, and".
                elif stop - start > 1 and sentence[stop - 2]['word'].endswith((',', ';', ':')) and not last.endswith((',', ';', ':')) and not _ends(last, following):
                    cost += 1.2  # And the first word of one alone at the end: "southeast of Soluch, broken / in two pieces".
                elif sentence[stop]['start'] - sentence[stop - 1]['end'] > 0.5 or last.endswith((',', ';', ':')):
                    cost -= 0.5
                elif _clean(last) in OPEN_ENDED and not _ends(last, following):
                    cost += 1.4
                elif _clean(following) in BREAK_BEFORE:
                    cost -= 0.2
                else:
                    cost += 0.6  # In the middle of a phrase.
                    if _clean(last) in LEANS:
                        cost += 1.5
            for place in range(start + 1, stop):  # A long pause inside a caption gives the next words away.
                if sentence[place]['start'] - sentence[place - 1]['end'] > 0.5:
                    cost += 1.5
            if best[start][0] + cost < best[stop][0]:
                best[stop] = (best[start][0] + cost, start)
    out, stop = [], count
    while stop > 0:
        start = best[stop][1]
        out.append((start, stop - 1))
        stop = start
    return out[::-1]


def _snap(cues: list[dict], cuts: list[float], within: float) -> list[dict]:
    """Captions that would flicker over a cut are moved onto it, as long as no caption overlaps another."""
    for number, cue in enumerate(cues):
        before = cues[number - 1]['end'] if number else 0.0
        after = cues[number + 1]['start'] if number + 1 < len(cues) else float('inf')
        cut = next((cut for cut in cuts if cue['end'] < cut <= cue['end'] + within), None)
        if cut is not None and after >= cut - 1e-6:
            cue['end'] = max(cue['end'], cut - 2 * FRAME)
        cut = next((cut for cut in cuts if cue['start'] - within <= cut < cue['start']), None)
        if cut is not None and cut >= before - 1e-6:
            cue['start'] = cut
    return cues


def emphasis(cues: list[dict], style, *, names=()) -> dict[int, int]:
    """{caption number: the word in it to set in the accent colour}: a name the first time it is said, else a number that is
    new; one word a caption, at most 15% of them (25% for an explainer), never two captions running. {} without a style."""
    if not get(style, 'long.captions.emphasis.enabled'):
        return {}
    most = int(get(style, 'long.captions.emphasis.share_of_cues_max', 0.15) * len(cues))
    last = {_clean(str(name).split()[-1]) for name in names or () if str(name).split()}
    seen, wanted = set(), []
    for number, cue in enumerate(cues):
        pick = None
        for place, word in enumerate(str(cue['text']).split()):
            plain = _clean(word)
            if not plain or plain in seen:
                continue
            name = plain in last
            if name or re.search(r'\d', plain):
                seen.add(plain)
                if pick is None or (name and not pick[0]):
                    pick = (name, place)
        if pick:
            wanted.append((not pick[0], number, pick[1]))
    chosen: dict[int, int] = {}
    for _, number, place in sorted(wanted):
        if len(chosen) < most and number - 1 not in chosen and number + 1 not in chosen:
            chosen[number] = place
    return dict(sorted(chosen.items()))
