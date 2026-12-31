"""Where the story happens: the places the narration names, with coordinates, for the map card (cards_plan, cards_map).

story_places asks Wikipedia twice at most: once for the story's own article (its coordinates and its links), once for the
coordinates of the places that are really said. No model is asked. A wrong dot on a map is worse than no map, so a name is
only used when something says which place it is:
- the article links it ('[[Yekaterinburg|Sverdlovsk]]' tells which town 'Sverdlovsk' was), or gives its full name
  ('Macedonia, Iowa'); or
- it is a town or a mountain of that very name, named in the article, close to where the story happened.
Persons, ships, countries, states, ranges, rivers and seas are left out (the coordinates of a wide area are only its middle),
and so is any place far from the article's own coordinates. Whatever goes wrong, the answer is no places and a note.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
import unicodedata
import urllib.parse

log = logging.getLogger(__name__)

LINKED_KM = 1500.0  # A place the article links may be this far from where it happened (Moscow is 1,400 km from Dyatlov Pass).
NAMED_KM = 100.0    # A name that is only written there: Bavaria's Gröbern is a hamlet, Wikipedia's 'Gröbern' is 340 km away.
ALONE_KM = 3000.0   # An article with no coordinates (a ship): every place needs another one this near.
SAME_KM = 15.0      # Two dots closer than this fall on each other on the map (cards_map.CLOSE_KM is 620 km wide).
WIDEST_M = 60_000   # An article about something wider than this gives only its middle.
MOST_TITLES, MOST_PLACES = 50, 12  # 50 titles is Wikipedia's limit for one request.
TIMEOUT = 15.0

STATES = ('Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|'
          'Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|'
          'Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|'
          'Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|'
          'Wyoming|Ontario|Quebec|Nova Scotia|New Brunswick|Newfoundland|Manitoba|Saskatchewan|Alberta|British Columbia')
# Tiny enough for one dot, whatever they are called.
TINY = frozenset(('Gibraltar', 'Monaco', 'Vatican City', 'San Marino', 'Singapore', 'Hong Kong', 'Macau'))
# Islands as wide as a country: a dot in the middle says nothing.
WIDE_ISLANDS = frozenset(('Ireland', 'Great Britain', 'Greenland', 'Iceland', 'Madagascar', 'Borneo', 'Sumatra', 'Java', 'Honshu',
                          'Hokkaido', 'New Guinea', 'Cuba', 'Sicily', 'Sardinia', 'Tasmania', 'Hispaniola', 'Sri Lanka', 'Taiwan'))
AREA_TYPES = frozenset(('country', 'satellite', 'adm1st', 'adm2nd', 'river', 'waterbody', 'event'))
SPOT_TYPES = frozenset(('city', 'adm3rd', 'mountain', 'isle', 'pass', 'landmark', 'railwaystation', 'airport', 'forest', 'glacier'))
AREA = re.compile(r'\b(?:countr(?:y|ies)|sovereign|state|count(?:y|ies)|provinces?|regions?|oblast|krai|districts?|republic|'
                  r'territor(?:y|ies)|continent|ocean|oceanic|sea|gulf|strait|channel|bay|river|range|mountains|archipelago|'
                  r'department|prefecture|peninsula|division|subject|kingdom|empire|desert|largest island)\b', re.I)
SPOT = re.compile(r'\b(?:cit(?:y|ies)|towns?|villages?|hamlet|settlement|municipality|commune|capital|suburb|neighbou?rhood|locality|'
                  r'borough|burgh|township|parish|port|seaport|harbou?r|farm|farmstead|homestead|ranch|resort|community|islands?|'
                  r'islets?|isles?|mountain|hill|peak|summit|volcano|pass|cape|headland|lighthouse|castle|fort|fortress|hotel|inn|'
                  r'house|mansion|manor|building|prison|jail|asylum|hospital|sanatorium|monastery|abbey|church|cemetery|cave|'
                  r'station|airport|airfield|bridge|tunnel|mine|camp|museum|ghost town|place|site)\b', re.I)
THING = re.compile(r'\b(?:ships?|shipwreck|vessel|brigantine|brig|schooner|clipper|liner|steamer|steamship|submarine|yacht|boat|'
                   r'ferry|freighter|trawler|airliner|aircraft|airship|flight|film|series|novel|book|song|album|band|game|painting|'
                   r'surname|person|people|family|newspaper|company|battle|war)\b', re.I)
SPOT_NAME = re.compile(r'\b(?:Pass|Isles?|Islands?|Lighthouse|Lake|Loch|Mount|Mountain|Hill|Peak|Hotel|House|Castle|Forest|Woods|'
                       r'Farm|Prison|Asylum|Hospital|Point|Rock|Bridge|Cave|Valley|Canyon|Island)\b')
ABOUT_A_PERSON = re.compile(r'^(?:The )?(?:disappearance|murder|death|killing|assassination|kidnapping|abduction|execution|'
                            r'trial|suicide|case)s? of ', re.I)
MONTHS = 'January February March April May June July August September October November December'.split()
# Words that open a sentence or stand before a name without being part of it ('In Ivdel', 'Near Vizhai').
OPENERS = frozenset('a an the and but or nor so yet then when where while why how what who if as at by for from in into near of off on '
                    'onto out outside over past since through to toward towards under until up upon via with within without after '
                    'before behind beyond between around about above across along against inside beside besides leaving '
                    'reaching only even still not all both this that these those there here his her their its our my your'.split())
CAPITAL = r"[^\W\d_a-zß-öø-ÿ][\w’'.-]*"
NAME = re.compile(rf"\b(in|at|near|outside|inside|reached|reaching|left|leaving|to|toward|towards|from|into|through|around)\s+"
                  rf"({CAPITAL}(?:\s+(?:(?:of|the|an|am|der|den|de|la|le|sur|upon)\s+){{0,2}}{CAPITAL}){{0,3}})")
LINK = re.compile(r'\[\[([^\[\]|]+)(?:\|([^\[\]]*))?\]\]')


def _fold(text: str) -> str:
    """The text without accents, letter for letter, so a place in it is a place in the text ('Eilean Mòr', 'Eilean Mor')."""
    return ''.join((unicodedata.normalize('NFD', letter)[:1] or letter) for letter in text.replace('’', "'"))


def _head(title: str) -> str:
    """'Villisca, Iowa' and 'Serov (town)' as people say them."""
    return re.sub(r'\s*\(.*?\)\s*$', '', title).split(',')[0].strip()


def _km(one: dict, other: dict) -> float:
    a, b = math.radians(one['lat']), math.radians(other['lat'])
    across = math.radians(other['lon'] - one['lon'])
    half = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(across / 2) ** 2
    return 12742.0 * math.asin(min(1.0, math.sqrt(half)))


def spoken_lines(chapters) -> list[str]:
    """The narration, one sentence each, of the app's chapters ({'segments': [{'lines': [...]}]})."""
    lines = []
    for chapter in chapters or ():
        for segment in (chapter.get('segments') or ()) if isinstance(chapter, dict) else ():
            for line in (segment.get('lines') or ()) if isinstance(segment, dict) else ():
                text = line.get('text') if isinstance(line, dict) else line
                if text:
                    lines.append(' '.join(str(text).split()))
    return lines


def _said(name: str, lines: list[str]) -> list[tuple[int, int, int]]:
    """Where a name is said: (line, from, to), big and small letters as written, accents aside."""
    pattern = re.compile(r'(?<!\w)' + re.escape(_fold(name)) + r'(?!\w)')
    return [(number, match.start(), match.end()) for number, line in enumerate(lines) for match in pattern.finditer(_fold(line))]


def _of_a_person(name: str, lines: list[str], *, after: bool = False) -> bool:
    """A capital right before the name makes it another name ('Josiah Moore', 'West Berlin'). after: a capital right behind it
    does so too ('Florence Smith'), unless that says what is there ('Ivdel River', 'Villisca Axe Murder House')."""
    for number, start, end in _said(name, lines):
        words = lines[number][:start].split()
        if words and lines[number][start - 1] == ' ' and re.fullmatch(r"[^\W\d_][\w’'-]*\.?", words[-1]):
            word = words[-1]
            title = word in ('Mr.', 'Mrs.', 'Ms.', 'Dr.', 'St.', 'Capt.', 'Sgt.', 'Lt.') or re.fullmatch(r'[A-Z]\.', word)
            if title or (word[0].isupper() and word[-1] != '.' and word.lower() not in OPENERS
                         and not re.search(r"[’']s$|s[’']$", word)):
                return True
        if after and re.match(r"\s+[A-Z][a-z]+(?!\w)", _fold(lines[number][end:])):
            word = lines[number][end:].split()[0].strip(".,;:!?’'\"”")
            if word not in MONTHS and not SPOT.search(word) and not AREA.search(word) and not re.fullmatch(
                    r'Axe?|Murders?|Police|Railway|Road|Street|River|Lake|Pass|Isles?', word):
                return True
    return False


def _stands_at(name: str, texts: list[str]) -> bool:
    """Said as a place at least once: 'in Ivdel', 'at Hinterkaifeck'. Nobody is 'in' a person, and a ship has a 'the'."""
    return any(re.search(r'\b(?:in|at|outside|near|reached)\s+$', texts[number][:start], re.I) for number, start, _ in _said(name, texts))


def article_links(wikitext: str) -> dict[str, set[str]]:
    """{name as the article shows it, or as people say the title: the titles it links}. Links in footnotes (publishers) and to a
    part of an article (the place has none of its own) do not count."""
    body = re.sub(r'<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->', ' ', str(wikitext or ''), flags=re.S | re.I)
    names: dict[str, set[str]] = {}
    for target, shown in LINK.findall(body):
        target = ' '.join(target.replace('_', ' ').split())
        if not target or ':' in target or '#' in target:
            continue
        for name in {target, _head(target), ' '.join(re.sub(r"'{2,}|<[^>]*>", '', shown).split())}:
            if len(name) > 2 and name[0].isupper() and name not in MONTHS:
                names.setdefault(name, set()).add(target)
    return names


def _spot(page: dict) -> dict | None:
    """The main coordinates of a page, when they are on earth and make sense."""
    for row in page.get('coordinates') or ():
        if not isinstance(row, dict) or row.get('globe', 'earth') != 'earth' or row.get('primary') is False:
            continue
        lat, lon = float(row['lat']), float(row['lon'])
        if -85 <= lat <= 85 and -180 <= lon <= 180 and (abs(lat) > 0.01 or abs(lon) > 0.01):
            return {'lat': lat, 'lon': lon, 'type': str(row.get('type') or ''), 'country': str(row.get('country') or ''),
                    'dim': float(row.get('dim') or 0)}
    return None


def _is_spot(page: dict, spot: dict) -> bool:
    """A town, a mountain, a house: something one dot can stand for."""
    title = str(page.get('title') or '')
    if 'disambiguation' in (page.get('pageprops') or {}) or title in WIDE_ISLANDS:
        return False
    if title in TINY:
        return True
    text = str(page.get('description') or '')
    text = re.sub(r'\b(?:county (?:town|seat)|state capital|city[- ]state)\b', 'town', text, flags=re.I)
    what = re.split(r',| (?:in|of|off|on|near|at|from|that|which|between|within) ', text)[0]
    if spot['dim'] > WIDEST_M or spot['type'] in AREA_TYPES or AREA.search(what) or THING.search(what):
        return False
    return bool(SPOT.search(what)) or spot['type'] in SPOT_TYPES


def _ask(params: dict, fetch) -> dict:
    """One request, sent as the topic bank sends its own: the same address, helper and generic User-Agent."""
    import topicbank
    url = f'{topicbank.WIKI_ACTION}?' + urllib.parse.urlencode({
        'action': 'query', 'format': 'json', 'formatversion': 2, 'redirects': 1, 'colimit': 'max',
        'coprop': 'type|dim|country|region|globe', **params})
    status, body, _ = topicbank.fetched((fetch or topicbank.wiki_fetch)(
        url, {'User-Agent': topicbank.USER_AGENT, 'Accept': 'application/json'}, *(() if fetch else (TIMEOUT,))))
    if status != 200:
        raise OSError(f'Wikipedia answered {status}')
    query = json.loads(body).get('query')
    if not isinstance(query, dict):
        raise ValueError('Wikipedia gave no answer')
    return query


def _wanted(lines: list[str], links: dict[str, set[str]], case_file: str, wiki: str) -> dict[str, dict[str, bool]]:
    """{name as it is said: {title to ask for: is it sure which place that is}}."""
    wanted: dict[str, dict[str, bool]] = {}
    story = [' '.join(line.split()) for line in case_file.splitlines() if line.strip()]
    own = _fold(wiki)

    def other(name: str) -> bool:
        if re.search(r'(?<!\w)' + re.escape(_fold(name)) + r'(?!\w)', own):
            return False  # The article is named after it.
        return _of_a_person(name, lines, after=True) or (' ' not in name and _of_a_person(name, story))

    for name, titles in links.items():
        found = _said(name, lines)
        if found and not other(name):
            number, start, end = found[0]
            wanted.setdefault(lines[number][start:end], {}).update({title: True for title in titles})
    # Names the article does not link: its own ('Dyatlov Pass' of 'Dyatlov Pass incident') and any said after 'in', 'to'...
    names = []
    own_name = re.match(rf"(?:The )?({CAPITAL}(?:\s+(?:of\s+)?{CAPITAL})*)", _head(wiki))
    if own_name and not ABOUT_A_PERSON.match(wiki):
        names.append(own_name.group(1))
    for line in lines:
        for match in NAME.finditer(line):
            words = match.group(2).rstrip(".’'").split()
            names += [re.sub(r"[’']s$", '', ' '.join(words[:size])) for size in range(len(words), 0, -1) if words[size - 1][0].isupper()]
    for name in dict.fromkeys(names):
        if name in wanted or len(name) < 3 or name in MONTHS or not _said(name, lines) or other(name):
            continue
        if any(re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', known) for known in wanted if known != name):
            continue  # 'Red' of 'Red Oak' is no name of its own.
        titles = {}
        full = re.search(rf"(?<!\w){re.escape(name)}, ({STATES})(?!\w)", case_file)
        if full:
            titles[full.group(0)] = True
        elif re.search(rf"(?<!\w){re.escape(name)} City(?!\w)", case_file):
            titles[f'{name} City'] = True
        elif _said(name, story) and (_stands_at(name, lines) or _stands_at(name, story)) or own.startswith(_fold(name)):
            titles[name] = False
        if titles:
            wanted[name] = titles
    return wanted


def _choose(wanted: dict, query: dict, anchor: dict | None, about: dict, lines: list[str], texts: list[str]) -> list[dict]:
    """The names whose place is certain: {'name', 'lat', 'lon', 'page', 'count', 'first'}."""
    moved, partly = {}, set()
    for row in (query.get('normalized') or []) + (query.get('redirects') or []):
        moved[row['from']] = row['to']
        if row.get('tofragment'):
            partly.add(row['from'])  # The place has no article of its own: these are the coordinates of something else.
    pages = {page.get('title'): page for page in query.get('pages') or () if isinstance(page, dict)}
    rows = []
    for name, titles in wanted.items():
        found: dict[str, tuple[dict, bool]] = {}
        ends = set()
        for title, sure in titles.items():
            end, section = title, False
            for _ in range(3):
                section = section or end in partly
                end = moved.get(end, end)
            ends.add(end)
            page = pages.get(end) or {}
            spot = _spot(page) if not section else None
            if spot is None:
                continue
            if end == about['title']:
                # The article itself: only by a name in its title, and only when that is a place and not a ship or a person.
                if _fold(name) not in _fold(about['title']) or THING.search(re.split(r' (?:in|of|off|near) ', about['what'])[0]):
                    continue
                if not SPOT_NAME.search(name) and not _stands_at(name, texts):
                    continue
                found[end] = (spot, True)
            elif _is_spot(page, spot):
                if not sure and _fold(_head(end)) != _fold(name):
                    continue  # The name leads to an article called something else, and nothing says it is the same place.
                states = {match for line in lines for match in re.findall(rf'(?<!\w){re.escape(name)}, ({STATES})(?!\w)', line)}
                if any(state not in f"{end} {page.get('description') or ''}" for state in states):
                    continue  # 'Paris, Texas' is said and the article links Paris.
                found[end] = (spot, sure)
        if len(ends) > 1:  # One of them may be a person: it counts too.
            log.info('Map places: %r could be %s; left out', name, ' or '.join(sorted(ends)))
        if len(ends) > 1 or not found:
            continue
        (page, (spot, sure)), = found.items()
        if anchor and page != about['title']:
            far = _km(anchor, spot)
            if far > (LINKED_KM if sure else NAMED_KM) or not sure and '' not in (anchor['country'], spot['country']) \
                    and anchor['country'] != spot['country']:
                log.info('Map places: %s (%s) is %.0f km from the story; left out', name, page, far)
                continue
        said = _said(name, lines)
        rows.append({'name': name, 'lat': spot['lat'], 'lon': spot['lon'], 'page': page, 'sure': sure, 'count': len(said),
                     'first': said[0][:2]})
    if anchor is None:
        # Nothing says where the story is: only places the article is sure about, and none that stands alone.
        rows = [row for row in rows if row['sure']]
        rows = [row for row in rows if any(other['page'] != row['page'] and _km(row, other) <= ALONE_KM for other in rows)]
    kept: list[dict] = []
    for row in sorted(rows, key=lambda row: (-row['count'], row['first'])):  # Of two names for one dot, the one said most.
        if all(row['page'] != other['page'] and _km(row, other) >= SAME_KM for other in kept):
            kept.append(row)
    return sorted(kept, key=lambda row: row['first'])[:MOST_PLACES]


def story_places(case_file, wiki, chapters, *, fetch=None) -> tuple[list[dict], str]:
    """(places, note): the places the narration names, [{'name': as it is said, 'lat', 'lon'}] in the order they are first said
    (the form of cards_plan.places_from_answer, for edit_run.start(places=)), and one sentence for the run's notes.

    case_file is the article's text, wiki its title, chapters the final script. fetch(url, headers) -> (status, body), as for
    topicbank (tests). Two requests at most, no model; any failure gives ([], note)."""
    try:
        wiki, case_file = ' '.join(str(wiki or '').split()).replace('|', ' '), str(case_file or '')
        lines = spoken_lines(chapters)
        if not wiki or not lines:
            return [], 'No map: the story has no Wikipedia article to take its places from.'
        query = _ask({'titles': wiki, 'prop': 'coordinates|description|revisions', 'rvprop': 'content', 'rvslots': 'main'}, fetch)
        page = next(iter(query.get('pages') or ()), None) or {}
        if page.get('missing') or not page.get('revisions'):
            return [], 'No map: the story\'s Wikipedia article was not found.'
        wikitext = str(page['revisions'][0]['slots']['main']['content'])
        about = {'title': str(page.get('title') or wiki), 'what': str(page.get('description') or '')}
        wanted = _wanted(lines, article_links(wikitext), case_file, about['title'])
        if not wanted:
            return [], 'No map: the narration names no place whose position is certain.'
        said = sorted(wanted, key=lambda name: -len(_said(name, lines)))  # The most said first, should there be too many.
        titles = list(dict.fromkeys(title for name in said for title in wanted[name]))[:MOST_TITLES]
        for name in said:  # A name with a title that is not asked for could look certain when it is not.
            if not set(wanted[name]) <= set(titles):
                del wanted[name]
        if fetch is None:
            import topicbank
            time.sleep(topicbank.FEAR_WIKI_GAP)
        answer = _ask({'titles': '|'.join(titles), 'prop': 'coordinates|description|pageprops', 'ppprop': 'disambiguation'}, fetch)
        rows = _choose(wanted, answer, _spot(page), about, lines, lines + wikitext.splitlines())
        places = [{'name': row['name'], 'lat': row['lat'], 'lon': row['lon']} for row in rows]
        if not places:
            return [], 'No map: the narration names no place whose position is certain.'
        return places, f'Places known for the map, from Wikipedia: {", ".join(row["name"] for row in places)}.'
    except Exception as problem:  # noqa: BLE001 - a map is never worth a failed video
        log.warning('Map places: they could not be looked up (%s)', type(problem).__name__, exc_info=True)
        return [], 'No map: Wikipedia could not be asked where the places are.'
