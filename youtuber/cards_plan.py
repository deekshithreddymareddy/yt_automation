"""Which cards a chapter gets, and when (EDIT_HOOKS.md H9; PI1-PI3, TX7-TX9, MP1-MP4, DC1 of EDIT_STYLE.md).

plan_interrupts reads the spoken lines and proposes cards only for what is really there: a quote that stands in the
sources, a number said with its unit, dates close together, a scanned page, a place with known coordinates. It then keeps
one change of format every 45-90 s, never the same kind twice running. make_cards draws them (cards.py, cards_map.py) and
returns shots for cards.insert_cards. Nothing here asks the network or a model, and with style=None nothing is proposed.

A stretch longer than 90 s that no card can fill honestly is left alone: open_stretches lists it, so the host, a burst
or a run of real photos can take it.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
import re

from . import cards
from .cards import MONTHS, tokens
from .editstyle import get
from .screen_text import place_name

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- numbers in a line

ONES = {word: value for value, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen '
    'eighteen nineteen'.split())}
TENS = {word: 10 * value for value, word in enumerate('twenty thirty forty fifty sixty seventy eighty ninety'.split(), 2)}
ORDINALS = {word: value for value, word in enumerate(
    'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth '
    'sixteenth seventeenth eighteenth nineteenth twentieth'.split(), 1)} | {'thirtieth': 30}
UNITS = {'kilometres': 'km', 'kilometers': 'km', 'kilometre': 'km', 'kilometer': 'km', 'km': 'km', 'metres': 'metres',
         'meters': 'meters', 'metre': 'metre', 'meter': 'meter', 'miles': 'miles', 'mile': 'mile', 'feet': 'feet',
         'degrees': '°', 'percent': '%', 'hours': 'hours', 'days': 'days', 'weeks': 'weeks', 'months': 'months',
         'years': 'years', 'minutes': 'minutes', 'tonnes': 'tonnes', 'tons': 'tons', 'kilograms': 'kg'}
MEASURED = {'km', 'metres', 'meters', 'metre', 'meter', 'miles', 'mile', 'feet', '°', '%', 'tonnes', 'tons', 'kg'}
COUNTED = frozenset('hikers students people passengers sailors soldiers climbers children witnesses rooms ships planes '
                    'letters footprints searchers'.split())  # Never the dead: a death toll is not a graphic.
SHORTEST_NUMBER = 1.3  # Seconds: a number and its unit are read in that; one that is left less has no card.
BEFORE = ('about', 'around', 'roughly', 'nearly', 'almost', 'over', 'under', 'more than', 'less than', 'fewer than', 'up to',
          'at least', 'at most', 'approximately', 'some', 'maybe', 'perhaps', 'possibly', 'close to', 'just over', 'just under',
          'well over', 'as many as', 'as much as')
# A figure somebody only claims, or that never came true, is no fact for a card.
DOUBTED = re.compile(r"\b(?:claim\w*|alleg\w*|rumou?r\w*|supposed\w*|legend\w*|myths?|hoax\w*|false\w*|wrong\w*|if|might|"
                     r"(?:could|would|should) have)\b", re.I)
REPORTED = re.compile(r'\b(?:accounts?|says?|said|mention\w*|estimat\w*|exaggerat\w*|disput\w*|stories|tradition\w*|according)\b', re.I)
LINKS = frozenset('from below above beyond under of to north south east west away'.split())
# 'They found Igor Dyatlov', 'they found the last four of the nine': no figure over that.
FOUND = re.compile(r'\bfound (?:the )?(?:[A-Z]|(?:him|her|them|last|first|other|next|two|three|four|five|six|seven|eight|nine)\b)')
# What is said before a number that makes it another fact, or no fact: 'not nine', 'half of 20', 'fifty by twenty'.
TURNED = frozenset("not never no without isn't wasn't weren't didn't don't doesn't hadn't".split())
PART_OF = frozenset('half quarter quarters third thirds most some none one two three all part many few any each'.split())
RATES = {('km', 'hour'): 'km/h', ('miles', 'hour'): 'mph', ('metres', 'second'): 'm/s', ('meters', 'second'): 'm/s'}
SPANS = {'hours', 'days', 'weeks', 'months', 'years', 'minutes'}  # Said all the time: a card for one comes last.
SLOPE = re.compile(r'\b(?:slopes?|steep\w*|angles?|incline\w*|tilt\w*|latitude|longitude|gradient)\b', re.I)
# A run of capitals with one of these in it is a place or a body of people, not a person.
NO_PERSON = frozenset('Institute University College School Pass Mountain Mountains Mount River Lake Street Road Union Grade City Town '
                      'Police Party Island Islands Ocean Sea Bay County State States Hotel Airport North South East West Court '
                      'Department Army Navy Air Force Church Hospital Company Museum National Park Forest Valley The A An On In At '
                      'By From After Before Then When Why How What Under Over Through During Since Until Near Above Below '
                      'And But Of For To With'.split()) | set(MONTHS)
GRIM = re.compile(r'\b(?:bod(?:y|ies)|corpses?|dead|deaths?|died|killed|victims?|stabb\w*|wounds?|injur\w*|buried|graves?|funeral\w*|missing|hypothermia|years? old|aged)\b', re.I)


def _count(words: list[str], at: int) -> tuple[float, int, str] | None:
    """(value, how many words it takes, how it is written) of the whole number that starts at words[at]: '1,079', 'twenty
    five', 'two hundred and fifty', 'five point two', 'one and a half'. How it is written is '' when it cannot stand on a
    card ('3.5 million'). None when no number starts there."""
    word, size = words[at], len(words)
    digits = re.fullmatch(r'\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?', word)
    if digits:
        value, used, text = float(word.replace(',', '')), 1, word
        if at + 1 < size and words[at + 1] in ('hundred', 'thousand', 'million', 'billion'):
            return value, 2, ''
    else:
        total = now = 0
        place, some = at, False
        while place < size:
            word = words[place]
            tens, _, ones = word.partition('-')
            after = words[place + 1] if place + 1 < size else ''
            if word == 'a' and not some and after in ('hundred', 'thousand'):
                now = 1
            elif word in ONES and (not some or now % 100 == 0 or now % 10 == 0 and 20 <= now % 100 and ONES[word] < 10):
                now += ONES[word]
            elif word in TENS and now % 100 == 0:
                now += TENS[word]
            elif ones in ONES and tens in TENS and now % 100 == 0:
                now += TENS[tens] + ONES[ones]
            elif word == 'hundred' and some and 0 < now < 100:
                now *= 100
            elif word == 'thousand' and some and 0 < now < 1000 and not total:
                total, now = now * 1000, 0
            elif (word == 'and' and some and words[place - 1] in ('hundred', 'thousand')
                  and (after in ONES or after in TENS or after.partition('-')[0] in TENS)):
                pass
            else:
                break
            some, place = True, place + 1
        if not some or not total + now:
            return None
        value, used = float(total + now), place - at
        text = f'{total + now:,}'
        if place < size and words[place] in ('million', 'billion', 'dozen'):
            return value, used + 1, ''
        if place + 1 < size and words[place] == 'point' and words[place + 1] in ONES:
            tail = ''
            while place + 1 + len(tail) < size and words[place + 1 + len(tail)] in ONES and ONES[words[place + 1 + len(tail)]] < 10:
                tail += str(ONES[words[place + 1 + len(tail)]])
            return float(f'{int(value)}.{tail or 0}'), used + 1 + max(1, len(tail)), f'{text}.{tail}' if tail else ''
    if words[at + used:at + used + 3] == ['and', 'a', 'half'] and value < 100 and value == int(value):
        return value + 0.5, used + 3, f'{value + 0.5:g}'
    return value, used, text


def spoken_number(line: str, sources='') -> dict | None:
    """The one number in a line worth a card: {'text', 'unit', 'before', 'note', 'word': its place in the line's words}, or
    None. It needs a unit or something counted; questions, dates, years, ranges, ages, the dead and anything turned round
    ('not nine', 'half of 20') are left alone: no card is better than a wrong figure. Degrees need °C or °F next to that number
    in the sources: the voice says only 'minus thirty'."""
    raw = str(line).split()
    words = [re.sub(r"^[^\w−-]+|[^\w%]+$", '', word).lower() for word in raw]
    if any(rule.search(str(line)) for rule in (GRIM, FOUND, DOUBTED, REPORTED)) or str(line).rstrip().endswith('?'):
        return None
    best, free = None, 0
    for at in range(len(words)):
        found = _count(words, at) if at >= free else None
        if found is None:
            continue
        value, used, text = found
        joined, free = at > 0 and at == free, at + used  # 'nineteen fifty-nine' is two numbers running: neither is a figure.
        after, first = at + used, at
        minus = at > 0 and words[at - 1] == 'minus'
        if minus:
            first -= 1
        months = {month.lower() for month in MONTHS}
        ranged = lambda place: 0 <= place < len(words) and _count(words, place) is not None  # 'ten to twelve'
        if (after < len(words) and (words[after] in months or words[after] in ('to', 'or', 'and') and ranged(after + 1))
                or at > 0 and (words[at - 1] in months or words[at - 1] in ('to', 'or', 'and') and ranged(at - 2))):
            continue
        if (not text or joined or TURNED & set(words[max(0, first - 4):first]) or first and words[first - 1] == 'by'
                or first > 1 and words[first - 1] in ('of', 'the') and PART_OF & set(words[max(0, first - 3):first - 1])
                or after < len(words) and (words[after] == 'by' or _count(words, after) is not None)):
            continue
        unit, taken = '', 0
        following = words[after] if after < len(words) else ''
        half = words[after + 1:after + 4] == ['and', 'a', 'half'] and following in UNITS
        if re.fullmatch(r'\d{4}', text) and following not in UNITS:
            continue  # A year.
        frost = words[after:after + 3] == ['degrees', 'below', 'zero'] and not minus  # 'Thirty degrees below zero.'
        if minus or following == 'degrees':
            if following in ('to', 'or') or SLOPE.search(str(line)):
                continue
            minus = minus or frost
            body = cards.plain(sources if isinstance(sources, str) else ' '.join(str(source) for source in sources or ()))
            kind = re.search(rf'(?<![\d.{"" if minus else "-"}]){"-" if minus else ""}{re.escape(text)}\s*°\s*([cf])\b', body)
            if not kind:
                continue
            unit, taken = '°' + kind.group(1).upper(), 3 if frost else int(following == 'degrees')
            text = ('−' if minus else '') + text
        elif following in UNITS and UNITS[following] != '°':
            if after + 1 < len(words) and words[after + 1] in ('earlier', 'later', 'ago', 'before', 'after'):
                continue  # 'Five weeks earlier' is a way of telling the story, not a figure.
            unit, taken = UNITS[following], 1
            if half:
                text, taken = f'{value + 0.5:g}', 4
            rate = words[after + taken:after + taken + 2]  # 'Forty kilometres an hour' is a speed, not a way.
            if len(rate) == 2 and rate[0] in ('a', 'an', 'per', 'each', 'every') and rate[1] in ('second', 'minute', 'hour', 'day', 'week', 'month', 'year'):
                if (unit, rate[1]) not in RATES:
                    continue
                unit, taken = RATES[unit, rate[1]], taken + 2
        else:
            # 'nine ski hikers': the thing counted, with one word before it at most.
            noun = next((step for step in (0, 1) if after + step < len(words) and words[after + step] in COUNTED), None)
            if noun is None or value < 3 or (noun and re.search(r'\W$', raw[after])):
                continue
            unit, taken = ' '.join(words[after:after + noun + 1]), noun + 1
        end = after + taken
        if end + 1 < len(words) and words[end] == 'or' and words[end + 1] in ('so', 'more', 'less', 'fewer'):
            continue  # 'Ten metres or more' is not ten metres.
        if end < len(words) and not re.search(r'[,;:.!?]$', raw[end - 1]) and _count(words, end) is not None:
            continue  # Nor is 'one metre sixty-eight' one metre.
        note = []
        if end < len(raw) and not re.search(r'[,;:.!?]$', raw[end - 1]) and words[end] in LINKS:
            for word in raw[end:end + 7]:
                note.append(word.strip(',;:.!?'))
                if re.search(r'[,;:.!?]$', word):
                    break
            else:
                note = []
        lead = next((text_ for text_ in sorted(BEFORE, key=len, reverse=True)
                     if words[max(0, first - len(text_.split())):first] == text_.split()), '')
        score = (unit in MEASURED or unit in RATES.values() or unit.startswith('°'), bool(note), -at)
        if best is None or score > best[0]:
            best = (score, {'text': text, 'unit': unit, 'before': lead, 'note': ' '.join(note), 'word': first})
    for at in range(len(words) - 4):  # 'a kilometre and a half'
        if words[at] in ('a', 'one') and words[at + 1] in UNITS and words[at + 2:at + 5] == ['and', 'a', 'half']:
            rest = [word.strip(',;:.!?') for word in raw[at + 5:]]
            note = ' '.join(rest) if rest and rest[0].lower() in LINKS and len(rest) <= 6 and '.' not in raw[at + 4] else ''
            lead = next((text_ for text_ in sorted(BEFORE, key=len, reverse=True)
                         if words[max(0, at - len(text_.split())):at] == text_.split()), '')
            if TURNED & set(words[max(0, at - 4):at]):
                return None
            return {'text': '1.5', 'unit': UNITS[words[at + 1]], 'before': lead, 'note': note, 'word': at}
    return best[1] if best else None


def named_people(texts: list[str], people=(), places=()) -> set[str]:
    """The surnames a chapter says: those of `people`, and any two or three capitals running that are no place, month or
    institution. A line about one of them gets no figure over it: it may be the line that finds him."""
    known = {word for place in places or () for word in str(place.get('name') or '').split()}
    names = {name.split()[-1] for name in people if name.split()}
    for text in texts:
        for run in re.findall(r"\b[A-Z][\w’'-]+(?:\s+[A-Z][\w’'-]+){1,2}\b", str(text)):
            parts = re.sub(r"[’']s\b", '', run).split()
            while len(parts) > 2 and parts[0] in NO_PERSON:
                parts = parts[1:]
            if not NO_PERSON & set(parts) and not known & set(parts) and not place_name(parts):
                names.add(parts[-1])
    return names


# ---------------------------------------------------------------- dates, quotes, places

def spoken_date(line: str, year: int = 0) -> dict | None:
    """The first full date of a line ({'date': (year, month, day), 'text', 'from', 'to': its words}); year is the one last
    said, used when this line gives none. A month or a year alone is not enough for a timeline."""
    raw = str(line).split()
    words = [re.sub(r'\W', '', word).lower() for word in raw]
    months = {month.lower(): number for number, month in enumerate(MONTHS, 1)}
    for at, word in enumerate(words):
        if word not in months:
            continue
        day = first = last = None

        def number(text: str) -> int | None:
            plain = re.sub(r'(?<=\d)(st|nd|rd|th)$', '', text)
            return int(plain) if plain.isdigit() and 1 <= int(plain) <= 31 else ORDINALS.get(text)

        if at and number(words[at - 1]):
            day, first, last = number(words[at - 1]), at - 1, at
        elif at > 1 and words[at - 1] == 'of' and number(words[at - 2]):
            day, first, last = number(words[at - 2]), at - 2, at
            first -= int(first > 0 and words[first - 1] == 'the')
        elif at + 1 < len(words) and number(words[at + 1]) and len(words[at + 1]) < 5:
            day, first, last = number(words[at + 1]), at, at + 1
        if not day:
            continue
        said = int(words[last + 1]) if last + 1 < len(words) and re.fullmatch(r'1\d{3}|20\d\d', words[last + 1]) else 0
        if said:
            last += 1
        if not (said or year):
            return None
        date = (said or year, months[word], day)
        return {'date': date, 'text': f'{day} {MONTHS[date[1] - 1]} {date[0]}', 'from': first, 'to': last + 1}
    return None


def date_label(line: str, found: dict, most: int = 9) -> str:
    """What happened on that date in the line's own words: the clause after the date, else the one before it. '' when it is
    too long to be read on a timeline."""
    raw = str(line).split()

    def clause(words: list[str]) -> str:
        kept = []
        for word in words:
            kept.append(word)
            if re.search(r'[,;:.!?]$', word) and len(kept) >= 3:
                break
        if len(kept) > most:
            joins = [at for at, word in enumerate(kept) if word.lower() in ('and', 'but', 'with', 'then') and 3 <= at <= most]
            kept = kept[:joins[-1]] if joins else []
        text = ' '.join(kept).strip(' ,;:.!?"“”\'')
        return text[:1].upper() + text[1:] if len(kept) >= 2 else ''

    front = raw[:found['from']]
    lead = re.sub(r'\W', '', front[-1]).lower() if front else ''
    if lead in ('until', 'before', 'after', 'since', 'not') or lead == 'by' and len(front) > 1:
        return ''  # 'He promised a telegram by the twelfth' did not happen on the twelfth.
    while front and re.sub(r'\W', '', front[-1]).lower() in ('on', 'in', 'from', 'the', 'of', 'by'):
        front.pop()
    # What is said right before the date in the same breath happened then ('The tent was found on 26 February'); what stands
    # before a comma or a full stop did not have to.
    near = []
    for word in reversed(front):
        if re.search(r'[,;:.!?—–]["”’\')]*$', word):
            break
        near.insert(0, word)
    while near and near[0].lower() in ('and', 'but', 'so', 'then'):
        near.pop(0)
    if len(near) >= 3 and near[0].lower() not in ('when', 'where', 'while', 'who', 'which', 'that', 'because', 'if'):
        return clause(near) if len(near) <= most else ''
    if found['to'] < len(raw) and not re.search(r'[;:.!?]["”’\')]*$', raw[found['to'] - 1]):
        return clause(raw[found['to']:])
    return ''


def spoken_quote(line: str, low: int = 8, high: int = 30, sources=None) -> str:
    """The quoted words of a line when they are long enough for a card, else ''. With sources, the first that is in them. An
    apostrophe inside single marks ("the hikers' tent") does not end the quote."""
    line, found = str(line), re.findall(r'“([^”]+)”', str(line)) + re.findall(r'"([^"]+)"', str(line))
    opens = [match.end() for match in re.finditer(r"(?<!\w)[‘'](?=\w)", line)]
    for number, start in enumerate(opens):
        until = opens[number + 1] - 1 if number + 1 < len(opens) else len(line)
        found += [line[start:match.start()] for match in reversed(list(re.finditer(r"[’'](?!\w)", line[:until]))) if match.start() > start]
    for quote in found:
        if low <= len(quote.split()) <= high and (sources is None or cards.quote_in(quote, sources)):
            return quote.strip()
    return ''


SPEAKS = (r'(?:said|says|saying|wrote|writes|written|recall\w*|remember\w*|told|testif\w*|explain\w*|speculat\w*|guess\w*|insist\w*|'
          r'admit\w*|warn\w*|report\w*|stat(?:ed|es|ing)|declar\w*|not(?:ed|es)|add(?:ed|s)|describ\w*|answer\w*|repl(?:y|ied|ies)|ask(?:ed|s)|'
          r'conclud\w*|believ\w*|argu\w*|call(?:ed|s)|put it)')
WRITINGS = r'(?:words?|diary|letters?|notes?|reports?|statements?|testimony|log|journal|memoirs?|answer|account|guess|theory)'


def speaks(name: str, near: str) -> list[int]:
    """Where in the words before a quote this person is the one who says it: 'Yudin later said', 'according to Yudin', 'in
    Yudin's diary'. A name alone is no speaker: 'They found Dyatlov. A searcher wrote...'."""
    parts = '|'.join(re.escape(part) for part in dict.fromkeys((name, name.split()[-1])))
    found = []
    for number, pattern in enumerate((
            rf"\b(?:{parts})\b(?![’'])(?:,[^,.!?]{{1,60}},)?((?:\s+[a-z][\w’'-]*){{0,5}}?)\s+{SPEAKS}\b",
            rf"\b(?:[Aa]ccording to|(?i:words|account|diary|letter|report|statement) of|quot\w+)\s+(?:{parts})\b()(?![’'])",
            rf"\b(?:{parts})[’']s?(?:\s+[a-z]+)?\s+{WRITINGS}\b()")):
        for match in re.finditer(pattern, near):
            rest = near[match.end():]
            other = re.search(rf'\b{SPEAKS}\b', rest) and not re.search(r'\b(?:he|she|his|her)\b', rest, re.I)
            if other or number and re.search(r'[.!?]\s', rest):
                continue  # Somebody else speaks after him.
            if not re.search(r"\b(?:was|were|is|been|be|being|never|not|to|who|and)\b|n[’']t\b", match.group(1)):
                found.append(match.end())
    return found


def places_from_answer(answer: dict, names: list[str] | None = None) -> list[dict]:
    """Places with coordinates from Wikipedia's answer to action=query&prop=coordinates&titles=...&redirects=1&format=json&
    formatversion=2 (the article the app already reads). names: what the story calls them, by article title."""
    query = (answer or {}).get('query') or {}
    asked = {row['to']: row['from'] for row in (query.get('normalized') or []) + (query.get('redirects') or []) if row.get('to')}
    rows = []
    for page in query.get('pages') or ():
        spot = next(iter(page.get('coordinates') or ()), None)
        if spot and spot.get('globe', 'earth') == 'earth':
            title = asked.get(page['title'], page['title'])
            rows.append({'name': (names or {}).get(title, title) if isinstance(names, dict) else title,
                         'lat': float(spot['lat']), 'lon': float(spot['lon'])})
    return rows


# ---------------------------------------------------------------- the planner

EVENTS = {'number': 'number_callout', 'quote': 'quote_card', 'timeline': 'timeline', 'document': 'document', 'map': 'map'}
STYLE_TYPES = {'number': 'number_callout', 'quote': 'quote_card', 'timeline': 'timeline', 'document': 'document', 'map': 'map'}
TRAVEL = re.compile(r'\b(?:left|reach\w*|arriv\w*|train|lorry|truck|travel\w*|carried|drove|sailed|flew|walked|skied|marched|'
                    r'set off|set out|headed|moved|boarded)\b', re.I)


UNMADE = re.compile(r"\b(?:never|not|planned|plans?|meant|hoped|wanted|would|should|could|supposed|instead of)\b|n[’']t\b", re.I)
SAME_PEOPLE = re.compile(r'\b(?:they|them|their|he|him|his|she|her|it|we|then|from there)\b', re.I)


def place_said(name: str, text: str, people=()):
    """The match of a place's name in a line, or None: 'York' is not said in 'New York', nor 'Washington' in 'George
    Washington' or 'Washington Post'."""
    parts = {part for person in people or () for part in str(person).split()}
    if name in parts:
        return None
    for match in re.finditer(r'(?<![\w-])' + re.escape(name) + r'(?![\w-])', text):
        before = re.search(r"([A-Z][\w’'-]*)\s+$", text[:match.start()])
        after = re.match(r'\s+[A-Z][\w’\'-]*', text[match.end():])
        if after or before and (place_name([before[1], name]) or before[1] in parts
                                or before[1] in ('North', 'South', 'East', 'West', 'Mr', 'Mrs', 'Dr', 'Captain')):
            continue
        return match
    return None


def travelled(way: list[tuple[str, str, int]]) -> bool:
    """True when the voice says somebody went this way. way: (place, its line, the line's number), in the order they went. Every
    place but the first is reached in its own line, the first is left or reached, and it stays the same people."""
    if len(way) < 2:
        return False

    def to(name: str, text: str) -> bool:
        return bool(re.search(TRAVEL.pattern + r"(?:\s+[\w’'-]+){0,8}?\s+" + re.escape(name) + r'\b', text, re.I)) and not re.search(
            r'\b(?:left|from|leaving|departed)\s+' + re.escape(name) + r'\b', text, re.I)

    for place, (name, text, line) in enumerate(way):
        if UNMADE.search(text):
            return False
        if place == 0:
            if not (to(name, text) or re.search(r'\b(?:from|left|leaving|departed)\s+' + re.escape(name) + r'\b', text, re.I)):
                return False
        elif not to(name, text) or line != way[place - 1][2] and not SAME_PEOPLE.search(text):
            return False
    return True


def _word_time(words, line: int, place: int, rows: list[dict], line_words: int) -> float:
    """When the place-th word of a line is said (the narration's word times, else by its share of the line)."""
    mine = [word for word in words or () if word.get('line') == line]
    if len(mine) == line_words:
        return float(mine[place]['start'])
    start, end = float(rows[line]['start']), float(rows[line]['end'])
    return start + (end - start) * place / max(1, line_words)


def _until(rows: list[dict], line: int) -> float:
    """The end of a line's picture: just before the next line, or half a second after the last word."""
    return float(rows[line + 1]['start']) - 0.08 if line + 1 < len(rows) else float(rows[line]['end']) + 0.5


def candidates(lines: list[dict], words, style: dict | None, *, sources='', source_line: str = '', people=(), places=(),
               reals: dict | None = None, offset: float = 0.0, year: int = 0, maps: bool = False) -> list[dict]:
    """Every card the lines could honestly carry, in time order: {'type', 'event', 'start', 'end', 'line', 'args'}."""
    if style is None:
        return []
    rows, found = list(lines), []

    def add(kind: str, start: float, end: float, line: int, args: dict, **more) -> None:
        found.append({'type': kind, 'event': EVENTS[kind], 'start': round(start, 3), 'end': round(end, 3), 'line': line,
                      'args': args, **more})

    texts = [str(row['text']) for row in rows]
    # Quotes: only what the sources hold word for word.
    low, high = get(style, 'long.text.quote_card.words', [8, 30])
    names = [str(person.get('name') if isinstance(person, dict) else person).strip() for person in people or ()]
    roles = {str(person.get('name')).strip(): str(person.get('role') or '').strip() for person in people or () if isinstance(person, dict)}
    for index, text in enumerate(texts):
        quote = spoken_quote(text, low, high, sources) if source_line else ''
        if not quote:
            continue
        # Who said it: the last person named before the quote, in this line or the two before it.
        near = ' '.join(texts[max(0, index - 2):index] + [text.split(quote)[0]])
        said = [(at, name) for name in names if name for at in speaks(name, near)]
        name = max(said)[1] if said else ''
        if name and not cards.said_by(quote, name, sources):
            name = ''  # The source does not name him beside these words: the card then names only the source.
        start, end = float(rows[index]['start']) - 0.12, _until(rows, index)
        times = cards.phrase_times(quote, words, start, end + 0.2)
        role = roles.get(name, '')  # The plan's own labels ('victim', 'person_of_interest') are never printed.
        role = role if ' ' in role or role in ('witness', 'investigator', 'survivor') else ''
        if role and not (cards.quote_in(role, sources) or cards.quote_in(role, ' '.join(texts))):
            role = ''  # The plan's own words for him: only what the sources or the voice call him is printed.
        add('quote', start, end, index, {'quote': quote, 'name': name, 'year': '', 'times': times,
                                         'role': role if len(role.split()) <= 7 else '', 'source_line': source_line},
            strong=end - start > 6.0)
    # Numbers.
    low, high = get(style, 'long.text.number_callout.hold_s', [2.0, 4.0])
    surnames = named_people(texts, names, places)
    for index, text in enumerate(texts):
        number = spoken_number(text, sources)
        if number and any(re.search(r'\b' + re.escape(name) + r'\b', text) for name in surnames):
            continue  # A line about someone is about them: no figure over it.
        if number:
            start = _word_time(words, index, number.pop('word'), rows, len(text.split())) - 0.05
            end = min(start + high, _until(rows, index))  # Never into the next sentence: that one is about something else.
            if end - start >= min(low, SHORTEST_NUMBER):
                add('number', start, end, index, number, weak=number['unit'] in SPANS, until=round(_until(rows, index), 3))
    # Dates close together.
    dates, current, unsure = [], int(year or 0), False
    body = cards.plain(sources if isinstance(sources, str) else ' '.join(
        str(source.get('text') if isinstance(source, dict) else source) for source in sources or ()))
    printed = {int(found_) for found_ in re.findall(r'\b(?:1[5-9]|20)\d\d\b', body)}
    told: set[int] = set()  # The years said so far.
    for index, text in enumerate(texts):
        date = None if DOUBTED.search(text) or text.rstrip().endswith('?') else spoken_date(text, current)
        years = {int(found_) for found_ in re.findall(r'\b(?:1[5-9]|20)\d\d\b', text)}
        told |= years
        if date and date['date'][0] not in years:
            # The year is the story's, not the voice's: 'the 1940s' gave 1949, and no source says '25 January 1949'.
            day, month = date['date'][2], MONTHS[date['date'][1] - 1].lower()
            beside = {int(one or two) for one, two in re.findall(
                rf'\b{day}(?:st|nd|rd|th)? {month},? (\d{{4}})\b|\b{month} {day}(?:st|nd|rd|th)?,? (\d{{4}})\b', body)}
            if (not unsure and date['date'][0] not in beside) if beside else (printed and date['date'][0] not in printed | told):
                date = None
        if date and date['date'][0] in years:
            unsure = date['date'][0] != int(year or date['date'][0])
        elif years - {current}:
            unsure = True  # Another year was said: whose day a bare '1 February' is, only the sources can tell.
        if date and unsure and date['date'][0] not in years:
            day, month = date['date'][2], MONTHS[date['date'][1] - 1]
            fits = [one for one in dict.fromkeys((int(year or 0), current)) if one and any(
                cards.quote_in(form, sources) for form in (f'{day} {month} {one}', f'{month} {day} {one}'))]
            if len(fits) != 1:
                continue
            date = {**date, 'date': (fits[0], *date['date'][1:]), 'text': f'{day} {month} {fits[0]}'}
        if date:
            current = date['date'][0]
            label = date_label(text, date)
            at = _word_time(words, index, date['from'], rows, len(text.split()))
            if label and (not dates or date['date'] > dates[-1]['key']):
                dates.append({'key': date['date'], 'date': date['text'], 'label': label, 'time': at, 'line': index})
            elif dates and date['date'] < dates[-1]['key']:
                dates.append({'key': date['date'], 'date': date['text'], 'label': label, 'time': at, 'line': index, 'back': True})
    need = int(get(style, 'long.maps.timeline.when_dates_in_60s', 3))
    group: list[dict] = []
    for number, row in enumerate(dates + [None]):
        if row is not None and not row.get('back') and row['label']:
            near = [one for one in group if row['time'] - one['time'] <= 60]
            if len(near) == len(group) or len(group) < need:  # The minute slides on until there are enough dates in it.
                group = near + [row]
                continue
        if len(group) >= need:
            shown = group[-4:]
            live = len(shown) - 1
            end = max(_until(rows, shown[-1]['line']), shown[-1]['time'] + 3.0)
            while live > 0 and end - shown[live - 1]['time'] <= 10.0 and shown[live]['time'] - shown[live - 1]['time'] >= 1.6:
                live -= 1
            start = shown[live]['time'] - 0.35
            add('timeline', start, end, shown[live]['line'],
                {'dates': [{'date': one['date'], 'label': one['label'], 'at': round(max(0.0, one['time'] - start), 3)}
                           for one in shown], 'current': live})
        group = [row] if row is not None and row['label'] else []
    # Pages.
    low, high = get(style, 'long.documents.total_s', [5, 10])
    for index, real in sorted((reals or {}).items()):
        if not isinstance(real, dict) or real.get('kind') not in ('document', 'newspaper') or not 0 <= index < len(rows):
            continue
        start, last = float(rows[index]['start']) - 0.08, index
        line_quote = spoken_quote(texts[index], 3, int(get(style, 'long.documents.pull_quote.max_words', 18)), sources or None)
        beside = str(real.get('quote') or line_quote or '')  # The page, the move to the line, then time to read it (DC1).
        need = min(high, max(low, 2.6 + cards.read_seconds(beside, style))) if beside else low
        while _until(rows, last) - start < need and last + 1 < len(rows):
            last += 1
        end = min(_until(rows, last), start + high)
        if end - start >= low - 0.05:
            add('document', start, end, index, {'page': str(real['file']), 'quote': real.get('quote') or line_quote,
                                                'regions': real.get('regions'), 'translated': real.get('translated') or '',
                                                'source_line': str(real.get('source_line') or real.get('title') or '')})
    # The map: at the first place named, with whatever else is named in the same breath.
    if maps and places:
        low, high = get(style, 'long.maps.on_screen_s', [5, 12])
        most = int(get(style, 'long.maps.labels_max', 3))
        named = []
        for index, text in enumerate(texts):
            for place in places:
                match = place_said(str(place['name']), text, names)
                if match:
                    before = text[:match.start()].split()
                    at = len((text[:match.start()] + 'x').split()) - 1  # A mark that opens before the name is no word.
                    named.append((_word_time(words, index, at, rows, len(text.split())), index,
                                  {**place, 'origin': bool(before) and before[-1].lower() == 'from'}))
        named.sort(key=lambda item: item[0])
        for number, (at, index, place) in enumerate(named):
            start = max(float(rows[index]['start']) - 0.08, at - (high - 3.5))  # The name comes with 3 s or more left.
            together, last = [(at, {**place, 'line': index})], index
            for later, line, other in named[number + 1:]:
                if later - start > high - 3.0 or len(together) >= most:
                    break
                if all(other['name'] != known['name'] and _one_map(other, known) for _, known in together):
                    together.append((later, {**other, 'line': line}))
                    last = line
            while ((_until(rows, last) - start < max(low, 6.0) or together[-1][0] > _until(rows, last) - 1.5)
                   and last + 1 < len(rows)):  # A name at the end of its sentence still has to be read.
                last += 1
            end = min(_until(rows, last), start + high - 0.01)
            if end - start < low or together[-1][0] > end - 1.5:
                continue  # Gone before it can be read.
            # 'They reached Ivdel from Sverdlovsk': the way starts at the place after 'from', whatever is said first.
            together.sort(key=lambda item: not item[1].get('origin'))
            way = [(str(one['name']), texts[one['line']], one['line']) for _, one in together]
            route = list(range(len(together))) if travelled(way) else None
            add('map', start, end, index,
                {'places': [{**{key: value for key, value in one.items() if key not in ('origin', 'line')}, 'at': round(max(0.0, when - start), 3)}
                            for when, one in together], 'route': route},
                strong=offset + start <= float(get(style, 'long.maps.first_within_s', 90)), several=len(together) > 1)
    return sorted(found, key=lambda row: row['start'])


def _one_map(a: dict, b: dict) -> bool:
    """Two places that fit on one map (cards_map refuses a wider one, and the video then had no map at all)."""
    north, south = math.radians(float(a['lat'])), math.radians(float(b['lat']))
    across = math.radians(float(a['lon']) - float(b['lon']))
    turn = math.sin((north - south) / 2) ** 2 + math.cos(north) * math.cos(south) * math.sin(across / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(turn))) <= 3500 and abs(float(a['lat']) - float(b['lat'])) <= 18


def plan_interrupts(lines: list[dict], words, segments, reals, style: dict | None, *, owners=None, offset: float = 0.0,
                    state: dict | None = None, others=(), avoid=(), **known) -> list[dict]:
    """The cards of one chapter: the first at 25-35 s of the video, then a change of format every 45-90 s, on a script turn
    when one is near, never the same kind twice running. [] without a style.

    lines and words: the narration's (seconds of the chapter's voice). reals: {line: archive record}. owners: each line's
    segment (a new segment is a script turn). offset: where the voice starts in the video. state: one dict for the video.
    others: changes of format planned elsewhere, [(time, type)] in the same seconds as lines (host_full, burst...): they count
    and are never doubled. avoid: [(start, end)] no card may touch (reveal holds, host turns). known: sources, source_line,
    people, places, year, maps, as for candidates."""
    if style is None or not lines:
        return []
    state = {} if state is None else state
    rule = get(style, 'long.interrupts', {}) or {}
    low, high = rule.get('format_change_every_s', [45, 90])
    first_low, first_high = rule.get('first_at_s', [25, 35])
    prefer = {kind: rank for rank, kind in enumerate(rule.get('prefer') or ())}
    near = float(rule.get('snap_to_script_turn_within_s', 10))
    turns = [offset + float(line['start']) for number, line in enumerate(lines)
             if owners is not None and number and owners[number] != owners[number - 1]]
    options = [row for row in candidates(lines, words, style, reals=reals, offset=offset, **known)
               if not any(row['start'] < end and row['end'] > start for start, end in avoid)
               and not (offset + row['start'] < 6.0)]  # The cold open is the story's picture.
    fixed = sorted((offset + float(at), str(kind)) for at, kind in others)
    # Kept whatever the clock says: a quote too long for one picture (HD5) and the first map (MP1), 15 s apart.
    chosen: list[dict] = []
    said = state.setdefault('said', set())  # The same number, quote, page or map is not shown twice in a video (TX4).

    def key_of(row: dict) -> str:
        args = row['args']
        return row['type'] + ' ' + ' '.join(str(args.get(name) or '') for name in ('text', 'unit', 'quote', 'page')) \
            + ' '.join(str(date['date']) for date in args.get('dates') or ()) \
            + ' '.join(sorted(str(place['name']) for place in args.get('places') or ()))

    def clear(row: dict, gap: float) -> bool:
        return all(row['start'] - one['end'] >= gap or one['start'] - row['end'] >= gap for one in chosen)

    first_map = min((row for row in options if row['type'] == 'map' and row.get('strong')),
                    key=lambda row: (not row.get('several'), abs(offset + row['start'] - (first_low + first_high) / 2)), default=None)
    for row in ([first_map] if first_map and not state.get('map') else []) + [row for row in options if row['type'] == 'quote']:
        # Never two of a kind running (PI1): not after the last one of the chapter before, nor side by side in this one.
        beside = sorted([*fixed, *((offset + one['start'], STYLE_TYPES[one['type']]) for one in chosen),
                         (offset + row['start'], '*')] + ([(float(state['at']), state.get('type'))] if 'at' in state else []))
        place = [kind for _, kind in beside].index('*')
        if row.get('strong') and clear(row, 15.0) and key_of(row) not in said and STYLE_TYPES[row['type']] not in (
                beside[place - 1][1] if place else None, beside[place + 1][1] if place + 1 < len(beside) else None):
            chosen.append(row)
            said.add(key_of(row))
            state['map'] = state.get('map') or row['type'] == 'map'
    last_number = float(state.get('number', -1e9))
    gap_number = float(get(style, 'long.text.number_callout.min_gap_s', 20))

    def marks() -> list[tuple[float, str]]:
        return sorted(fixed + [(offset + row['start'], STYLE_TYPES[row['type']]) for row in chosen])

    cursor, kind_before = float(state.get('at', -1.0)), state.get('type')
    end_of_all = offset + float(lines[-1]['end'])
    while cursor < end_of_all:
        opens, closes = ((first_low, first_high) if cursor < 0 else (cursor + low, cursor + high))
        ahead = next((mark for mark in marks() if mark[0] > cursor + 1e-6), None)
        if ahead is not None and ahead[0] <= opens:
            cursor, kind_before = ahead
            continue
        limit = ahead[0] - 15.0 if ahead else end_of_all
        after = ahead[1] if ahead else None
        fit = [row for row in options if opens <= offset + row['start'] <= limit and row not in chosen and clear(row, 15.0)
               and STYLE_TYPES[row['type']] not in (kind_before, after) and key_of(row) not in said
               and (row['type'] != 'number' or offset + row['start'] - last_number >= gap_number)
               and not (row['type'] == 'map' and state.get('map') and not row.get('several'))]

        def cost(row: dict) -> tuple:
            at = offset + row['start']
            late = max(0.0, at - closes)
            turn = min((abs(at - turn) for turn in turns), default=99.0)
            return late, prefer.get(STYLE_TYPES[row['type']], 9) + (2.0 if row.get('weak') else 0.0) - (1.5 if turn <= near else 0.0), at

        pick = min(fit, key=cost, default=None)
        if pick is not None and (ahead is None or offset + pick['start'] <= max(closes, ahead[0])):
            chosen.append(pick)
            said.add(key_of(pick))
            cursor, kind_before = offset + pick['start'], STYLE_TYPES[pick['type']]
            state['map'] = state.get('map') or pick['type'] == 'map'
            if pick['type'] == 'number':
                last_number = state['number'] = cursor
        elif ahead is not None:
            cursor, kind_before = ahead
        else:
            break
    done = marks()
    if done:
        state['at'], state['type'] = done[-1]
    return sorted(chosen, key=lambda row: row['start'])


def open_stretches(rows: list[dict], style: dict | None, *, start: float = 0.0, end: float, others=()) -> list[tuple[float, float]]:
    """The stretches with no change of format for longer than the style allows: work for the host, a burst or a run of real
    photos. rows' and others' times in the same seconds as start and end."""
    if style is None:
        return []
    high = float((get(style, 'long.interrupts.format_change_every_s', [45, 90]))[1])
    points = [start] + sorted([row['start'] for row in rows] + [float(at) for at, _ in others]) + [end]
    return [(round(a, 3), round(b, 3)) for a, b in zip(points, points[1:]) if b - a > high]


# ---------------------------------------------------------------- drawing them

def make_card(row: dict, output, style: dict | None, *, sources='', picture=None, photo=None, seed: int = 0,
              year: int | None = None, folder=None, read_page=cards.page_words) -> dict | None:
    """Draw one planned card. None when it cannot be made as asked: the caller keeps the picture it has. picture: what may
    stand (dim, out of focus) behind a number; photo: a REAL picture of the speaker or place for a quote."""
    if style is None:
        return None
    if row['type'] not in EVENTS:
        raise ValueError(f'Unknown card {row["type"]!r}')
    args, seconds = dict(row['args']), row['end'] - row['start']
    try:
        if row['type'] == 'number':
            return cards.number_card(args.pop('text'), args.pop('unit'), seconds, style, output, picture=picture, seed=seed, **args)
        if row['type'] == 'quote':
            return cards.quote_card(args.pop('quote'), args.pop('name'), args.pop('year'), args.pop('times'), style, output,
                                    sources=sources, seconds=seconds, photo=photo, seed=seed, **args)
        if row['type'] == 'timeline':
            return cards.timeline_card(args['dates'], args['current'], seconds, style, output, seed=seed)
        if row['type'] == 'map':
            return cards.map_card(args['places'], args['route'], seconds, style, output, year=year, seed=seed, folder=folder)
        if row['type'] == 'document':
            quote, regions = args.pop('quote'), args.pop('regions')
            if quote and (regions or args.get('translated')) and not cards.quote_in(quote, sources):
                quote, regions = '', None  # Marked by hand or translated: then the sources must bear the line out.
            if quote and not regions and not args.get('translated'):
                regions = cards.locate_quote(quote, read_page(args['page']))
                if not regions:  # The page may not say this: it is shown without the line beside it (DC3).
                    quote = ''
            return cards.document_card(args.pop('page'), quote, seconds, style, output, regions=regions,
                                       highlight=bool(regions), seed=seed, **args)
    except Exception as exc:  # noqa: BLE001 - a broken picture or map file costs its card, never the video
        log.info('A %s card was left out: %s', row['type'], exc, exc_info=not isinstance(exc, cards.CardError))
        Path(output).unlink(missing_ok=True)
        return None
    return None


def make_cards(rows: list[dict], folder, style: dict | None, *, number: int = 1, voice_start: float = 0.0, seed: int = 0,
               pictures: dict | None = None, photos: dict | None = None, **options) -> list[dict]:
    """Draw the planned cards into folder and return them as shots (chapter seconds: voice_start is plan['card']) for
    cards.insert_cards. pictures and photos: by line, see make_card."""
    if style is None:
        return []
    shots = []
    for place, row in enumerate(rows, 1):
        made = make_card(row, Path(folder) / f'card{number}-{place}.mp4', style, seed=seed * 131 + number * 17 + place,
                         picture=(pictures or {}).get(row['line']), photo=(photos or {}).get(row['line']), **options)
        if made:
            shot = cards.card_shot(made, max(0.0, voice_start + row['start']), row['line'], voice_start + row['end'])
            shots.append({**shot, 'until': round(voice_start + row['until'], 3)} if 'until' in row else shot)
    return shots
