"""Pictures from books of the time, for a story from before 1930.

A famous case has few photos on Wikimedia Commons, and the books that were printed about it then are full of them: "The Holmes-Pitezel Case"
(1896) has the real family, the real houses, their letters and the spade, each on a page of its own with its caption. The Internet Archive
has the scans, free of copyright, and the text of every page. A page with nothing but a few words is a picture with its caption.

find() needs about five small requests for a book; a page is only fetched when a line of the story may show it (archive.check), and crop()
takes the picture out of the page. Which books may be used is archive.ia_licence's: printed before 1930, scanned by an American library.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
import logging
from pathlib import Path
import re
import urllib.parse
from difflib import SequenceMatcher
from xml.etree import ElementTree

import archive

log = logging.getLogger(__name__)
LAST_YEAR = 1929
MOST_BOOKS, MOST_PLATES = 3, 40
LEAST_NAMED = 6            # So often a book must say two of the story's names to be about it: a book about another Smith has only the one.
ONLY_NAME = 20             # And so often the name of a story that has no other.
FEW_WORDS = 26             # A page with more is a page of text.
PAGE_WIDTH = 1600
PAGE = 'https://archive.org/download/{id}/page/n{n}_w' + str(PAGE_WIDTH) + '.jpg'
MOST_BYTES = 12_000_000
NOT_A_CAPTION = re.compile(r"\b(?:cop[yv].?.?ight\w*|entered according|illustrations?|contents|index|chapter|librar(?:y|ies)|presented (?:to|by)|price|publish\w*|press|printed|"
                           r"printers?|edition|volume|appendix|preface|introduction|dedicat\w*|the end|finis|digitized|google|university|college|san diego|new y\W?(?:ork|k)\W+pub\w*|astor|tilden|lenox|gift of|bound by|bindery|proceedings|senate|ex\.? doc)\b", re.I)
A_NEWSPAPER = re.compile(r"\b(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|daily|weekly|times|herald|tribune|gazette|journal|courier|chronicle)\b", re.I)
NO_ACCOUNT = re.compile(r"\b(?:poems?|poetry|verses?|odes?|plays?|dramas?|novels?|songs?|hymns?|sermons?|fiction|catalogue|dictionary|genealog\w*|futility)\b", re.I)
KNOWN_WORDS = .5           # This part of a caption's longer words must stand elsewhere in the book: "tntati College libtars" is a stamp.
A_DOCUMENT = re.compile(r"\b(?:fac.?simile|letters?|signature|autograph|telegram|note|will|warrant|handwriting|page (?:of|from)|diary)\b", re.I)
A_MAP = re.compile(r"\b(?:map|plan|diagram|chart)\b", re.I)
SMALL = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'by', 'and', 'with', 'from', 'for', 'as', 'or', 'his', 'her', 'where', 'which', 'st', 'no', 'mr', 'mrs', 'dr', 'miss'}


def _names(plan: dict) -> list[str]:
    """The surnames of the story's people and the proper words of its article, four letters or more."""
    out = [archive.fold(person['name']).split()[-1] for person in archive.plan_people(plan) if len(str(person.get('name') or '').split()) >= 2]
    title = re.sub(r'\([^)]*\)', ' ', str(plan.get('wiki_title') or ''))
    out += [archive.fold(word) for word in re.findall(r"[^\W\d_][\w'’-]+", title) if word[:1].isupper() and word.casefold() not in SMALL]
    return [name for name in dict.fromkeys(out) if len(name) >= 4]


ANY_STORY = {'sinking', 'wreck', 'loss', 'flood', 'fire', 'party', 'expedition', 'disaster', 'murder', 'murders', 'case', 'trial', 'massacre', 'explosion', 'affair', 'incident',
             'disappearance', 'mystery', 'theatre', 'theater', 'ship', 'steamship'}


def queries(plan: dict) -> list[str]:
    """What the catalogue is asked: books with the story's own word in their title ("Titanic", "Johnstown"; not a man's surname, there are too many
    books by a Holmes), the story's name, its first two surnames together, and its main people by their full names."""
    title = ' '.join(re.sub(r'[^\w\s]', ' ', re.sub(r'\([^)]*\)', ' ', str(plan.get('wiki_title') or ''))).split())
    people = [' '.join(re.sub(r'[^\w\s]', ' ', person['name']).split()) for person in archive.plan_people(plan) if len(str(person.get('name') or '').split()) >= 2]
    surnames = list(dict.fromkeys(name.split()[-1] for name in people if len(name.split()[-1]) >= 4))
    own = [word for word in title.split() if len(word) >= 5 and word[:1].isupper() and word.casefold() not in ANY_STORY and word not in surnames]
    out = [f'title:({" ".join(own[:2])})'] if own and not any(archive.fold(title) == archive.fold(name) for name in people) else []
    out += [title] if any(len(word) >= 4 for word in title.split()) else []
    if len(surnames) >= 2:
        out.append(' '.join(surnames[:2]))
    out += [f'"{name}"' for name in people[:2]]
    return list(dict.fromkeys(query for query in out if query))[:5]


def _books(http, plan: dict, years: list[int]) -> list[dict]:
    """The books about the story, the ones that say most of its names first."""
    names, found = _names(plan), {}
    for query in queries(plan):
        fields = [('q', f'({query}) AND mediatype:texts AND date:[{min(years)}-01-01 TO {LAST_YEAR}-12-31]'), *(('fl[]', name) for name in (*archive.IA_FIELDS, 'imagecount', 'downloads')),
                  ('rows', '40'), ('output', 'json')]   # The Library of Congress's own copy of "Sinking of the Titanic" was the 23rd.
        for doc in ((http.json(archive.IA_SEARCH + '?' + urllib.parse.urlencode(fields)) or {}).get('response') or {}).get('docs') or []:
            candidate = archive.ia_candidate(doc)
            if candidate is None or candidate.extra.get('refused') or candidate.extra.get('kind') == 'newspaper' or not candidate.licence \
                    or A_NEWSPAPER.search(candidate.title) and re.search(r'\b(?:1[89]\d\d|\d{1,2}-\d{1,2})\b', candidate.title):   # "The Lowell Sun Tuesday April 16, 1912"
                continue
            said = archive.fold(' '.join([candidate.title, candidate.description, *candidate.categories]))
            hits = sum(name in said for name in names)
            pages = archive._number(doc.get('imagecount'))
            if hits and (not pages or 16 <= pages <= 1100) and not NO_ACCOUNT.search(' '.join([candidate.title, *candidate.categories])):
                titled = sum(name in archive.fold(candidate.title) for name in names)
                found.setdefault(re.sub(r'\W', '', archive.fold(candidate.title))[:28], (titled, hits, bool(pages and pages >= 100), archive._number(doc.get('downloads')), candidate))
    return [row[-1] for row in sorted(found.values(), key=lambda row: tuple(-value for value in row[:-1]))[:MOST_BOOKS]]


# A newspaper's name under a picture of a book of the time: a cartoon from its pages ("Toledo News-Bee": Nearer, My God, to Thee), no photo.
A_CARTOON = re.compile(r"\bcartoons?\b|\bNews.?Bee\b|\bPlain Dealer\b|\b(?:Globe|Post|Times|Press|Free|Evening|Morning|Daily|Sunday)[- ](?:Democrat|Dispatch|Star|Intelligencer|Press|Union|"
                       r"Leader|News|World|Journal|Telegram|Post|American|Examiner|Inquirer|Enquirer)\b|"
                       r"\b(?!(?:White|Red|Black) )[A-Z][a-z]+ (?:Post|Press|Herald|Tribune|Times|Journal|Inquirer|Enquirer|Examiner|Gazette|Dispatch|World|Daily News)(?=\W*$)")


def caption(text: str, names: list[str]) -> str:
    """The caption a page of few words has, with the story's names set right ("Benjamin' F. Pitkzei." is Benjamin F. Pitezel), or '' for a
    title page, a signature that was read as letters, or a stamp."""
    text = ' '.join(str(text or '').split())
    many = len(text.split()) > 12
    if NOT_A_CAPTION.search(text) or A_CARTOON.search(text) or many and (re.match(r"\W*\d{1,3}\W+[A-Z][\w.'’]*(?: [A-Z.'’]{2,}){2,}", text) or re.match(r"\W*[A-Z.'’]{3,}(?: [A-Z.'’]{2,})+\W+\d{1,3}\b", text)
                                               or re.match(r"\W*[a-z]{3,}", text)):
        return ''   # A page number and the running title, or half a sentence: the last lines of a chapter, or a verse before it.
    out, good, bad = [], 0, 0
    for token in text.split():
        word = re.sub(r"[^\w.,'’()&-]|_", '', token)
        word = re.sub(r"(?<![sS])['’](?=\W*$)", '', word)   # "Benjamin' F.": a speck on the paper.
        core = re.sub(r"[^A-Za-z]", '', word)
        if not core:
            if re.fullmatch(r'\(?\d{1,4}(?:st|nd|rd|th)?[.,)]*', word):
                out.append(word)
            elif re.search(r'[^\s.,;:()-]', token):
                bad += 1
            continue
        right = next((name for name in names if len(core) >= 4 and abs(len(core) - len(name)) <= 1 and core[0].casefold() == name[0]
                      and SequenceMatcher(None, core.casefold(), name, autojunk=False).ratio() >= 0.7), '')
        if right:
            out.append((right.upper() if core.isupper() and len(core) > 1 else right.capitalize()) + ("'s" if re.search(r"['’]s\W*$", word) else '') + (word[-1] if word[-1] in '.,)' else ''))
            good += 2
        elif core.casefold() in SMALL or re.search(r'[aeiouy]', core, re.I) and re.fullmatch(r"\(?[A-Za-z][A-Za-z'’-]*[.,)]*", word) and re.fullmatch(r"[A-Za-z]?[a-z'’]*(?:-[A-Za-z]?[a-z'’]*)*|[A-Z'’-]+|Mc[A-Z]\w+", word.strip('().,')) \
                or re.fullmatch(r'\(?[A-Z]\.?,?', word):
            out.append(word)
            good += len(core) >= 3
        else:
            bad += 1
    if not good or bad > good or len(' '.join(out)) < 4:
        return ''
    while len(out) > 1 and (out[-1].strip('.,)') == 'X' or out[-1].strip('.,)').casefold() in SMALL - {'st'}):
        out.pop()
    while len(out) > 1 and (out[0] == 'X' or out[0].casefold() in {'of', 'and', 'to', 'by', 'or', 'as', 'with', 'from'}):
        out.pop(0)   # The page before it has the start of the sentence, or a stroke of the pen was read as a letter.
    line = ' '.join(out).strip(' ,;-')
    if line.count('(') != line.count(')'):
        line = re.sub(r'[()]', '', line)
    letters = re.sub(r'[^A-Za-z]', '', line)
    if letters.isupper():
        line = ' '.join(word if word.casefold() in SMALL and at else word.capitalize() for at, word in enumerate(line.split()))
    else:   # "The Destruction OF THE Titanic": small capitals.
        line = ' '.join(word.lower() if at and word.isupper() and len(word) > 1 and word.casefold() in SMALL else word for at, word in enumerate(line.split()))
    return re.sub(r'\s+([.,)])', r'\1', line).rstrip('.')[:140]


def _set_right(page: str, said: Counter) -> str:
    """A page's few words with the ones the scanner misread put right from the rest of the book: "Wliere" is Where, "Posession" is Possession.
    A word that nothing in the book is like stays: it may be a name."""
    def right(match) -> str:
        word = match.group(0)
        low = word.casefold()
        if len(low) < 4:
            return word
        for wrong, meant in (('li', 'h'), ('rn', 'm'), ('ii', 'n'), ('vv', 'w'), ('tli', 'th'), ('c', 'e'), ('1', 'l')):
            if wrong in low and said[low.replace(wrong, meant, 1)] >= max(3, 10 * said[low]):   # The same slip can be all over a book.
                low = low.replace(wrong, meant, 1)
                break
        else:
            if said[low] >= 2:
                return word
            near = [other for other, count in said.items() if count >= 2 and other[0] == low[0] and abs(len(other) - len(low)) <= 1 and len(low) >= 7
                    and SequenceMatcher(None, low, other, autojunk=False).ratio() >= .88]
            if not near:
                return word
            low = max(near, key=lambda other: (SequenceMatcher(None, low, other, autojunk=False).ratio(), said[other]))
        return low.upper() if word.isupper() else low.capitalize() if word[:1].isupper() else low
    return re.sub(r"[^\W_]+", right, page)


def _shown(scandata: bytes) -> dict[int, int]:
    """{leaf: its number for a reader}: the colour card and the empty leaves of a scan are counted in its text and not in its pages."""
    out, seen = {}, 0
    for leaf, page in enumerate(node for node in ElementTree.fromstring(scandata).iter() if node.tag.split('}')[-1] == 'page'):
        if next((child.text for child in page if child.tag.split('}')[-1] == 'addToAccessFormats'), 'true') != 'false':
            out[leaf] = seen
            seen += 1
    return out


def plates(http, identifier: str, names: list[str], folder: Path | None = None) -> list[tuple[int, str]]:
    """[(page number, caption)] of a book's picture pages. Kept in folder: the next video about it asks nothing."""
    kept = Path(folder) / f'{re.sub(r"[^A-Za-z0-9._-]", "_", identifier)}.json' if folder else None
    if kept is not None and kept.is_file():
        try:
            return [(int(number), caption(text, names)) for number, text in json.loads(kept.read_text(encoding='utf-8')) if caption(text, names)]
        except (OSError, ValueError, TypeError):
            pass
    quoted = urllib.parse.quote(identifier)
    record = http.json(archive.IA_METADATA.format(id=quoted)) or {}
    files = {str(entry.get('name')): archive._number(entry.get('size')) for entry in record.get('files') or [] if isinstance(entry, dict)}

    def load(ending: str) -> bytes:
        name = next((name for name, size in files.items() if name.endswith(ending) and size <= MOST_BYTES), '')
        if not name:
            return b''
        for _ in range(2):   # Its servers say 500 now and then, and give the file the next time (29 December 2026).
            status, _, body = http.get(archive.IA_FILE.format(id=quoted, name=urllib.parse.quote(name)), accept='*/*', limit=MOST_BYTES + 1)
            if status == 200:
                return body
            if status < 500:
                break
        return b''
    index = load('_hocr_pageindex.json.gz')
    words = load('_hocr_searchtext.txt.gz') if index else b''
    if not words:
        return []
    index, text = json.loads(gzip.decompress(index)), gzip.decompress(words).decode('utf-8', 'replace')
    try:
        shown = _shown(load('_scandata.xml'))
    except ElementTree.ParseError:   # The server would not give it (29 December 2026): then the colour card in front is the leaf that is not a page.
        pages = archive._number((record.get('metadata') or {}).get('imagecount'))
        first = 1 if pages and len(index) > pages else 0
        shown = {leaf: leaf - first for leaf in range(first, len(index))}
    said = archive.fold(text)
    few: list[tuple[int, str]] = []
    counted = Counter(re.findall(r"[^\W\d_]+", text.casefold()))
    often = sorted((len(re.findall(rf'\b{re.escape(name)}', said)) for name in names), reverse=True)
    if often and (often[1] >= LEAST_NAMED if len(often) > 1 else often[0] >= ONLY_NAME):
        for leaf, row in enumerate(index):
            page = ' '.join(text[row[0]:row[1]].split())
            if leaf in shown and 1 <= len(re.findall(r"[A-Za-z]{2,}", page)) <= FEW_WORDS and len(page) <= 260:
                page = _set_right(page, counted)
                longer = [word for word in re.findall(r"[^\W\d_]{4,}", page.casefold())]
                near = [word for word in longer if counted[word] >= 2 or any(abs(len(word) - len(name)) <= 1 and SequenceMatcher(None, word, name, autojunk=False).ratio() >= .7 for name in names)]
                if len(near) >= KNOWN_WORDS * len(longer):
                    few.append((shown[leaf], page))
    if kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(few, ensure_ascii=False), encoding='utf-8')
    return [(number, line) for number, page in few if (line := caption(page, names))]


def find(http, plan: dict, folder: Path | None = None, time_left=lambda: True) -> tuple[list, list[str]]:
    """The picture pages of the books about this story, as the story's own pictures, and what was asked for the report."""
    years = archive.story_years(plan)
    if not years or min(years) < 1840 or min(years) >= LAST_YEAR:
        return [], []
    names, out, notes = _names(plan), [], []
    for book in _books(http, plan, years) if names else []:
        if not time_left() or len(out) >= MOST_PLATES:
            break
        identifier = str(book.extra['identifier'])
        found = plates(http, identifier, names, folder)
        notes.append(f'book of the time: {book.title[:70]} ({book.year}, {len(found)} pictures)')
        writer = re.sub(r',?\s*\b\d{4}\s*-\s*(?:\d{4})?', '', book.author).strip(' ,')
        kinds: dict[int, tuple[str, str]] = {}
        for number, line in found:
            kind = 'map' if A_MAP.search(line) else 'document' if A_DOCUMENT.search(line) else ''
            if line.startswith('(') and number - 1 in kinds:   # The next page of the same letter: "(Found in Holmes' possession when arrested.)"
                kind, line = kinds[number - 1][0], f'{kinds[number - 1][1]} {line}'[:200]
            kinds[number] = kind, line
            address = PAGE.format(id=urllib.parse.quote(identifier), n=number)
            out.append(archive.Candidate(
                source='ia', key=address, title=line, page_url=f'{archive.IA_PAGE.format(id=urllib.parse.quote(identifier))}/page/n{number}', file_url=address, fetch_url=address,
                width=1300, height=1700, mime='image/jpeg', licence=book.licence, licence_link=book.licence_link, author=f'{writer + ", " if writer else ""}"{book.title[:80].strip()}" ({book.year})',
                credit='Internet Archive', date=str(book.year or ''), year=book.year, tags=[str(plan.get('wiki_title') or '')], resolved=True,
                extra={'plate': True, 'identifier': identifier, 'basis': book.extra.get('basis', ''), 'refused': '',
                       **({'kind': kind} if kind else {})}))
    return out[:MOST_PLATES], notes


def count(http, idea: dict, folder: Path | None = None, time_left=lambda: True) -> int:
    """How many picture pages the books about an idea of the list have, before its script is written. 0 for a story of another time, and for an
    idea that names nobody besides its title: there a book could be about anybody of that name."""
    year = archive._number(idea.get('year')) or 0
    if not 1840 <= year <= LAST_YEAR:
        return 0
    words = ' '.join(str(idea.get(key) or '') for key in ('topic', 'angle', 'hook_promise'))
    people = [name for name in dict.fromkeys(re.findall(r"\b[A-Z][a-z]+(?: [A-Z]\.)* [A-Z][a-z]{3,}\b", words)) if name.split()[0].casefold() not in SMALL]
    plan = {'wiki_title': idea.get('wiki_title') or '', 'topic': words, 'era': str(year), 'genre': 'fear', 'story': True, 'people': [{'name': name} for name in people[:6]]}
    return len(find(http, plan, folder, time_left)[0]) if len(_names(plan)) >= 2 else 0


def sheet(picture):
    """A letter or a map without the empty paper round it: the whole page, for it is the writing that is shown. None for an empty page."""
    import cv2
    import numpy as np
    grey = cv2.cvtColor(np.asarray(picture.convert('RGB')), cv2.COLOR_RGB2GRAY)
    high, wide = grey.shape
    paper = cv2.GaussianBlur(grey, (0, 0), wide / 40)
    ink = (grey.astype(np.int16) < paper.astype(np.int16) - 45).astype(np.uint8)
    edge = max(2, round(wide * .025))
    ink[:edge], ink[-edge:], ink[:, :edge], ink[:, -edge:] = 0, 0, 0, 0
    rows, columns = np.flatnonzero(ink.sum(axis=1) > wide * .004), np.flatnonzero(ink.sum(axis=0) > high * .004)
    if len(rows) < high * .05 or len(columns) < wide * .1:
        return None
    room = round(wide * .045)
    top, bottom = max(0, int(rows[0]) - room), min(high, int(rows[-1]) + room)
    left, right = (0, wide) if columns[-1] - columns[0] > .8 * wide else (max(0, int(columns[0]) - room), min(wide, int(columns[-1]) + room))
    return picture.crop((left, top, right, bottom))


def _letters(grey, top: int, bottom: int, left: int, right: int) -> int:
    """How many letters are printed in this part of a page."""
    import cv2
    import numpy as np
    wide = grey.shape[1]
    if min(bottom - top, right - left) < .012 * wide:
        return 0
    paper = cv2.GaussianBlur(grey, (0, 0), wide / 40)
    ink = (grey.astype(np.int16) < paper.astype(np.int16) - 28).astype(np.uint8)[top:bottom, left:right]
    marks = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:]
    long, short = np.maximum(marks[:, 2], marks[:, 3]), np.minimum(marks[:, 2], marks[:, 3])
    return int(np.count_nonzero((long >= .004 * wide) & (long <= .03 * wide) & (short >= .0015 * wide) & (marks[:, 4] >= .2 * long * short)))


BESIDE = 10   # Letters beside a picture and none under it: 16 to 79 on the pages printed sideways, 3 at most on the others (43 pages of four books).


def crop(picture):
    """The picture of a book page without the paper round it and the caption under it, upright, in even grey and without the dots of the print;
    None when the page has none. A wide photo was printed sideways, to fill the page: the Titanic stood on her stern (30 December 2026). The
    caption is always under a picture, so the side it stands on is the picture's bottom."""
    import cv2
    import numpy as np
    from PIL import Image
    page = np.asarray(picture.convert('RGB'))
    grey = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    high, wide = grey.shape
    smooth = cv2.GaussianBlur(grey, (0, 0), max(1.0, wide / 500))
    paper = float(np.percentile(smooth, 88))
    edge, size = max(2, round(wide * .012)), max(3, round(wide * .011)) | 1

    def largest(darker: float):
        dark = (smooth < paper - darker).astype(np.uint8)
        dark[:edge], dark[-edge:], dark[:, :edge], dark[:, -edge:] = 0, 0, 0, 0   # The shadow at the edge of the scan.
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
        rows = []
        for contour in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h >= .11 * wide * high and min(w, h) >= .22 * wide and cv2.contourArea(contour) >= .45 * w * h:
                rows.append((x, y, w, h))
        most = max((w * h for _, _, w, h in rows), default=0)
        return min((row for row in rows if row[2] * row[3] >= .6 * most), key=lambda row: row[1], default=None)   # Of two on a page the upper: its caption comes first.
    whole, best = None, None
    for darker in (16, 26, 38, 52):   # A yellowed page is as dark as a pale sky: then the picture is what is darker still.
        found = largest(darker)
        whole = whole or found
        if found and found[3] <= .86 * high and found[2] <= .97 * wide:
            best = found
            break
    if (best := best or whole) is None:
        return None
    x, y, w, h = best
    bare = smooth > paper - 14   # The caption under it and the paper beside it, when they were caught with it.
    while h > .5 * best[3] and bare[y + h - 1, x:x + w].mean() > .6:
        h -= 1
    while h > .5 * best[3] and bare[y, x:x + w].mean() > .6:
        y, h = y + 1, h - 1
    while w > .5 * best[2] and bare[y:y + h, x + w - 1].mean() > .6:
        w -= 1
    while w > .5 * best[2] and bare[y:y + h, x].mean() > .6:
        x, w = x + 1, w - 1
    if w >= .95 * wide and h >= .95 * high:
        return None   # A drawing in thin lines: the whole page was taken for it, with its heading.
    # Its caption came with it, where the page is as grey as the picture: from the first row of plain paper on, when what is under that is print.
    low = smooth[y + round(.65 * h):y + h, x:x + w]
    middle = np.median(low, axis=1)
    plain = np.flatnonzero((np.abs(low - middle[:, None]) <= 10).mean(axis=1) * (middle >= paper - 45) > .92)
    for row in plain[::max(1, len(plain) // 12)]:
        start = y + round(.65 * h) + int(row)
        if (smooth[start:y + h, x:x + w] >= paper - 45).mean() >= .7 and _letters(grey, start, y + h, x, x + w) >= 6:
            h = start - y
            break
    margin, room = round(wide * .025), round(wide * .006)
    across, along = (max(margin, x), min(wide - margin, x + w)), (max(margin, y), min(high - margin, y + h))
    under = _letters(grey, y + h + room, high - margin, *across)
    beside = {'right': _letters(grey, *along, x + w + room, wide - margin), 'left': _letters(grey, *along, margin, x - room)}
    side = max(beside, key=beside.get)
    if min(beside[side], under) >= 25:
        return None   # Print on two sides: a part of the drawing was left out.
    inside = max(3, round(min(w, h) * .012))   # The printed line round it goes too.
    if float((smooth[y + inside:y + h - inside, x + inside:x + w - inside] > paper - 10).mean()) > .6:
        return None   # Mostly bare paper: print or handwriting, no picture.
    cut = cv2.GaussianBlur(grey[y + inside:y + h - inside, x + inside:x + w - inside], (0, 0), 1.3)
    low, top = (float(value) for value in np.percentile(cut, (.5, 99.3)))
    cut = np.clip((cut.astype(np.float32) - low) * (242 - 8) / max(30.0, top - low) + 8, 0, 255).astype(np.uint8)
    if beside[side] >= BESIDE and under * 3 <= beside[side]:
        cut = cv2.rotate(cut, cv2.ROTATE_90_CLOCKWISE if side == 'right' else cv2.ROTATE_90_COUNTERCLOCKWISE)
    return Image.fromarray(cv2.cvtColor(cut, cv2.COLOR_GRAY2RGB))
