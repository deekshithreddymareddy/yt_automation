"""The channel's memory of every video it ever made, so no script and no case is made a second time.

topicbank.py keeps one idea list per niche and compares topic text only. This ledger is global: every finished
short and long video of every niche is one small JSON file in outputs/history/videos/, with its case key (a
normalised name of the main subject, such as 'mary celeste') and a compact fingerprint of its script. Before a
video is made, check_topic() asks whether its subject was already used, and once a script is written
check_script() asks whether it repeats an earlier script, sentence by sentence. repeats_within() finds the
places where one script says the same thing twice.

Everything is computed here, on this machine: no text is ever sent anywhere.
"""
from __future__ import annotations

import base64
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import unicodedata
import zlib

import numpy as np

from genre import GENRES, detect_genre
from seo.nlp import STOP, similarity

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / 'outputs' / 'history'
RUNS = ROOT / 'outputs' / 'autopilot'
VERSION = 1

# ----- thresholds (calibrated in tests/test_history.py; see the numbers there) ---------------------------------
SHINGLE = 5                # Word 5-grams: one changed word breaks only the five grams around it.
MAX_SHINGLES = 6000        # A 20-minute script has about 3000; past this a bottom-k sample is kept.
MIN_SHINGLES = 20          # Fewer grams than this (a one-line text) say nothing about copying.
COPY_BLOCK = 0.10          # Share of the smaller script's 5-grams found in the other: a light rewording keeps 0.4,
                           # two different scripts share at most 0.03 (stock phrases), even on one subject.
COPY_MIN_SENTENCES = 3     # ...spread over at least this many of the new script's sentences: one shared outro ('Follow
                           # for more true stories...') is a fifth of a short's grams but only one sentence.
COPY_CROSS_SENTENCES = 5   # A long video retelling a short's case blocks only when it reuses this many of the short's
                           # sentences; one or two borrowed facts are a warn, with the sentences named to rewrite.
NEAR_COPY_SHARE = 0.15     # Sentences that are near-copies of ONE past script, as a share of the sentences long
NEAR_COPY_MIN = 3          # enough to judge: a rewording that inserts words breaks the 5-grams but not this count.
NAMES_BLOCK = 0.4          # Share of the smaller script's names (people, places, ships, years) found in the other:
                           # one case told twice shares 0.67, two cases at most 0.16.
NAMES_MIN = 4              # ...and at least this many names shared: two ship mysteries both say "Atlantic".
TERMS_BLOCK = 0.50         # Cosine of the content words: one subject told twice in new words is 0.76-0.82 on
                           # the real long scripts, two subjects at most 0.22.
TOPIC_BLOCK = 0.55         # seo.nlp.similarity of topic/title text without GENERIC words and years (topicbank and
TOPIC_WARN = 0.40          # longform use 0.55 too): 'axe murders in Iowa 1912' vs 'Hinterkaifeck axe murders 1922'
                           # is 0.50 that way (a warn), not the 0.58 that 'axe' and 'murders' gave.
SENTENCE_COPY = 0.6        # Jaccard of a sentence's content words with one past sentence: a near-copy to rewrite.
SENTENCE_MIN_TERMS = 4     # Shorter sentences ('The lifeboat was gone.') are said in every sea story.
SENTENCE_MIN_SHARED = 3
MAX_LINES = 800            # Sentences remembered per script (a 20-minute script has about 200).
REPEAT_SAME = 0.5          # Content-word Jaccard of two sentences in one script that say the same thing.
REPEAT_MIN_SHARED = 4
FIGURE_SHARED = 2          # Two sentences giving one year or round figure and sharing this many words repeat it;
                           # a specific figure (2.71, 1701) needs only one shared word.
FIGURE_JACCARD = 0.2
KEY_WORDS = 5              # A case key longer than this is a sentence, not a name.
TEASER_OK = True           # A short marked as a clip/teaser of a long video may be about the same case.
LONG_AFTER_SHORT = 'warn'  # A long video telling in full a case a 60-second short told: allowed, with a note.
NAMES_KEPT, TERMS_KEPT = 40, 80
WRITE_TRIES = 12           # os.replace tries (about 4 s in all): a reader on Windows holds the file for a moment.
READ_TRIES = 3             # ...and a reader that opens it mid-swap gets PermissionError: try again, then keep the copy
                           # read last time rather than forget a made video.

# Words that dress a subject up without naming it: "The Mystery of the Mary Celeste" is the case 'mary celeste'.
GENERIC = set('''a an the of in on at to for from and or by with about into behind inside after before
mystery mysteries mysterious case cases file files disappearance disappearances vanishing vanished missing murder
murders murdered killing killings killer killed death deaths died haunting haunted hauntings ghost ghosts legend
legends legendary curse cursed story stories tale tales true real untold full whole strange strangest weird
unsolved unexplained solved incident incidents tragedy affair enigma riddle secret secrets truth horror horrors
dark darkest chilling creepy creepiest terrifying horrifying bizarre eerie famous infamous notorious history
what happened who why how when where really actually explained facts fact myth myths benefits tips guide lighthouse
keepers keeper crew hoax discovery finally ever still most greatest biggest scariest worst revealed theory
one two three four five six seven eight nine ten hundred thousand first last century centuries'''.split()) | set(STOP)

# Capitalised words that are not names: they start sentences or name things every story mentions.
COMMON = set(STOP) | set('''i i'm i've i'd he she they we you it its his her their our my me him them us yes no not
nobody nothing everyone everybody someone something anyone one two three four five six seven eight nine ten
first second third last next then now so but yet still just even only also because if while though although
there here where when what why how who whom whose which that this these those some every each all any most more
many much few other another such same both either neither let imagine think look picture remember maybe perhaps
today tonight tomorrow yesterday later soon once again never always sometimes often instead
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december mr mrs ms dr sir lord lady captain chief officer detective doctor professor
had has did got get not out off too way can own per via themselves himself herself itself
english british french american america europe european african asian atlantic pacific ocean god christmas
earth sun moon north south east west northern southern eastern western chapter part okay ok oh well
yourself yourselves probably really actually'''.split())
# Contractions, with and without the apostrophe (words() drops it): "You've probably felt this" is filler.
COMMON |= {form for word in '''i'm i've i'd i'll you've you're you'll you'd he's she's it's we're we've they're they've
that's there's here's what's who's let's don't doesn't didn't isn't wasn't weren't can't couldn't won't wouldn't
shouldn't haven't hasn't hadn't aren't'''.split() for form in (word, word.replace("'", ''))}

NUMBER_WORDS = {word: value for value, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
    'seventeen eighteen nineteen'.split())}
NUMBER_WORDS.update({word: 10 * value for value, word in enumerate(
    'twenty thirty forty fifty sixty seventy eighty ninety'.split(), 2)})
SCALES = {'hundred': 100, 'thousand': 1000, 'million': 10 ** 6, 'billion': 10 ** 9}

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
# "Dr. Smith", "St. Helena", "the U.S. Navy", "2.71": a full stop that does not end a sentence.
ABBREVIATION = re.compile(r'\b(?:Dr|Mr|Mrs|Ms|St|Mt|Jr|Sr|Prof|Capt|Lt|Col|Gen|Sgt|vs|No|etc|approx)\.'
                          r'|\b(?:[A-Za-z]\.){2,}|\d\.\d')
YEAR = re.compile(r'\b(?:1[0-9]|20)\d{2}s?\b|\b\d+(?:st|nd|rd|th)\b|\b\w+(?:teenth|tieth|th) century\b', re.I)


# ----- text -----------------------------------------------------------------------------------------------------

def plain(text) -> str:
    """One line, accents folded: 'Celeste’s' and "Celeste's" must hash alike."""
    text = unicodedata.normalize('NFKD', str(text or ''))
    return ' '.join(''.join(char for char in text if not unicodedata.combining(char)).split())


def words(text) -> list[str]:
    """Lower-case words, apostrophes dropped inside them ("napoleon's" is 'napoleons')."""
    return [re.sub(r"['’]", '', word) for word in WORD.findall(plain(text).casefold())]


def sentences(text) -> list[str]:
    """The sentences of a script. Abbreviations and decimals are shielded so 'Dr. Briggs' stays one sentence."""
    shielded = ABBREVIATION.sub(lambda found: found.group().replace('.', '\0'), plain(text))
    parts = re.split(r'(?<=[.!?])["”’)]*\s+', shielded)
    return [part.replace('\0', '.').strip() for part in parts if WORD.search(part)]


def stem(word: str) -> str:
    """A light stem so 'keepers' and 'keeper' count as one word ('christmas' and 'celsius' are left alone)."""
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if len(word) > 4 and word.endswith('s') and not word.endswith(('ss', 'us', 'is', 'as')):
        return word[:-1]
    return word


def content(text) -> list[str]:
    """The words that carry meaning: no stop words, no numbers (figures are compared apart), stemmed."""
    return [stem(word) for word in words(text)
            if len(word) > 2 and word not in COMMON and word not in NUMBER_WORDS and word not in SCALES
            and word != 'point' and not word.isdigit()]


def _hash(gram) -> int:
    return zlib.crc32(' '.join(gram).encode('utf-8'))


def grams(text, size: int = SHINGLE) -> np.ndarray:
    """The sorted, unique hashes of the text's word n-grams (all of them)."""
    said = words(text)
    if len(said) < size:
        return np.zeros(0, dtype=np.uint32)
    return np.unique(np.fromiter((_hash(said[i:i + size]) for i in range(len(said) - size + 1)), dtype=np.uint32))


def pack(hashes: np.ndarray) -> tuple[str, bool]:
    """The fingerprint as text: little-endian uint32s in base64, about 5 bytes a word. A text with more grams
    than MAX_SHINGLES keeps the smallest hashes (a bottom-k sample, still comparable with any other)."""
    capped = hashes.size > MAX_SHINGLES
    kept = hashes[:MAX_SHINGLES] if capped else hashes
    return base64.b64encode(kept.astype('<u4').tobytes()).decode('ascii'), capped


def unpack(text: str) -> np.ndarray:
    try:
        return np.frombuffer(base64.b64decode(text or ''), dtype='<u4').astype(np.uint32)
    except (ValueError, TypeError):
        return np.zeros(0, dtype=np.uint32)


def overlap(new: np.ndarray, old: np.ndarray, capped: bool = False) -> tuple[int, int, int]:
    """(shared, size of new, size of old) of two gram sets. A sampled set is compared only below its largest
    kept hash, where both sets are complete, so the shares stay honest."""
    if capped and old.size:
        limit = old[-1]
        new = new[new <= limit]
    return int(np.intersect1d(new, old, assume_unique=True).size), int(new.size), int(old.size)


def names(text) -> Counter:
    """The proper names a script uses (people, places, ships) and its years: a word written with a capital in the
    middle of a sentence at least once, never in lower case, and not a common word ('Meanwhile' only ever starts
    sentences). Two scripts on one case share many; two cases share a few at most."""
    found, lower, inside = Counter(), set(), set()
    said = [WORD.findall(sentence) for sentence in sentences(text)]
    for tokens in said:
        for place, token in enumerate(tokens):
            if token[0].islower():
                lower.add(token.casefold())
            elif place:
                inside.add(token.casefold())
    for tokens in said:
        for token in tokens:
            word = re.sub(r"['’]s?$", '', token)
            key = word.casefold()
            if word.isdigit():
                if len(word) == 4 and 1000 <= int(word) <= 2099:
                    found[word] += 1
            elif (word[:1].isupper() and len(word) > 1 and key not in lower and key not in COMMON
                  and (key in inside or token.casefold() in inside)):
                found[key] += 1
    return found


def cosine(a: dict, b: dict) -> float:
    size = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(v * b.get(k, 0) for k, v in a.items()) / size if size else 0.0


# ----- case keys --------------------------------------------------------------------------------------------------

def key_word(word: str) -> str:
    """One word of a case key. Five letters is enough to stem: 'Flannan Isles' and 'Flannan Isle' are one case."""
    return stem(word) if len(word) >= 5 else word


def case_key(text) -> str:
    """The normalised name of a subject: 'The Mystery of the Mary Celeste (1872)' -> 'mary celeste',
    "Napoleon's Height" -> 'napoleon height', 'Flannan Isles Lighthouse Keepers' -> 'flannan isle'."""
    text = YEAR.sub(' ', plain(text).casefold())
    return ' '.join(key_word(word) for word in words(text) if word not in GENERIC and not word.isdigit())


def rekey(key) -> str:
    """A key saved by an older version, stemmed the way case_key stems now (stem() leaves a stemmed word alone)."""
    return ' '.join(key_word(word) for word in str(key or '').split())


def topic_text(text) -> str:
    """A topic without the words that dress it up, for closeness: two 'axe murders' topics share only that dress.
    A topic made only of such words keeps them, so it can still match itself."""
    cleaned = YEAR.sub(' ', plain(text).casefold())
    kept = ' '.join(word for word in words(cleaned) if word not in GENERIC and not word.isdigit())
    return kept or str(text or '')


def head(text) -> str:
    """The naming part of a topic or title: what comes before its colon, dash, comma, question or first clause
    ('The Alcohol Theory That Explains...' -> 'The Alcohol Theory'; a leading 'What' is kept)."""
    return re.split(r'\s*(?:[:|;,(?!]|\s[-–—]\s)\s*|(?<=\w)\s+(?=(?:and|why|how|that|which|who|when|where)\b)',
                    plain(text), maxsplit=1, flags=re.I)[0]


def name_runs(text) -> list[str]:
    """Runs of capitalised words inside a sentence-case topic: 'The red oak theory of the Mary Celeste's
    abandonment' names 'Mary Celeste'. A Title Case title capitalises everything, so it gives nothing here."""
    tokens = WORD.findall(plain(text))
    if not tokens or sum(token[0].isupper() for token in tokens) > 0.6 * len(tokens):
        return []
    runs, current = [], []
    for token in tokens + ['.']:
        if token[0].isupper() or (current and token.casefold() in ('of', 'de', 'la', 'von', 'van')):
            current.append(token)
        elif current:
            runs.append(' '.join(current))
            current = []
    return runs


def keyed(*, subject='', keyword='', topic='', title='', niche='') -> list[tuple[str, bool]]:
    """Every case key a video can be known by, the surest first, each with whether the plan named it (subject or
    keyword) rather than a headline. The niche itself ('history facts') is never a key."""
    keys, niche_words = [], set(case_key(niche).split())

    def add(raw: str, sure: bool) -> None:
        key = case_key(raw)
        size = len(key.split())
        # One word is a key only when the plan named it (keyword 'Hinterkaifeck'): from a headline it is too often
        # 'napoleon' or 'soviet', which would block every later video about Napoleon.
        if (key and size <= KEY_WORDS and (size > 1 or sure) and not set(key.split()) <= niche_words
                and key not in (known for known, _ in keys)):
            keys.append((key, sure))

    for raw, sure in ((subject, True), (keyword, True), (head(topic), False), (head(title), False)):
        add(raw, sure)
    if not keys:
        # Names inside a topic are often only its setting ('south india'); they name the case only when nothing
        # surer does.
        for run in name_runs(topic):
            add(run, False)
    return keys


def aliases(**fields) -> list[str]:
    """The case keys of keyed(), without the flags."""
    return [key for key, _ in keyed(**fields)]


def name_words(*texts) -> set[str]:
    """The key words that are names in sentence-case texts ('Mystery of the Mary Celeste ghost ship' -> mary,
    celeste). A Title Case headline gives none (every word is capitalised there), nor does the first word."""
    found = set()
    for text in texts:
        tokens = WORD.findall(plain(text))
        if tokens and sum(token[0].isupper() for token in tokens) <= 0.6 * len(tokens):
            found.update(case_key(token) for token in tokens[1:] if token[0].isupper())
    return found - {''}


def same_case(ours: list[str], theirs: list[str], *, sure=(), names: set | None = None) -> str:
    """The key two videos share, or ''. Equal keys match; so does a key of two or more words found inside the other
    ('mary celeste' in 'mary celeste ghost ship'), or two keys that are mostly the same words. A one-word key the
    plan named (in sure: keyword 'Hinterkaifeck') matches inside a longer key too ('hinterkaifeck farm').

    names (fear stories only; None for explainers): a partial match needs a name word in the part the keys share.
    'abandoned hospital' inside 'abandoned hospital detroit' is two made-up stories, even when an SEO keyword
    says 'abandoned hospital'; 'villisca axe' inside 'villisca axe house' is one case. A one-word key the plan
    named is its own proof: with the dress words gone, 'Zodiac Killer' is the name 'zodiac'."""
    sure = set(sure)
    for a in ours:
        for b in theirs:
            x, y = set(a.split()), set(b.split())
            if x == y:
                return a
            small, big, key = (x, y, a) if len(x) <= len(y) else (y, x, b)
            # A one-word key inside a longer one only in fear stories: an explainer keyword 'budgeting' must not
            # block every later budgeting video, a fear keyword 'Hinterkaifeck' names one case.
            if len(small) == 1:
                inside = key in sure and names is not None
            else:
                inside = names is None or bool(small & names)
            if small <= big and inside:
                return key
            shared = x & y
            if len(shared) >= 2 and len(shared) / len(x | y) >= 0.6 and (names is None or shared & names):
                return ' '.join(word for word in a.split() if word in shared)
    return ''


def kind_of(value) -> str:
    return 'long' if value == 'long' else 'short'


def cross_kind(new_kind: str, old_kind: str, teaser: bool) -> str:
    """What one subject made twice means: 'block', 'warn' or 'pass'. The same kind twice is always a repeat."""
    if new_kind == old_kind:
        return 'block'
    if new_kind == 'short':
        return 'pass' if teaser and TEASER_OK else 'block'
    return LONG_AFTER_SHORT


# ----- fingerprints -------------------------------------------------------------------------------------------------

def line_sets(text) -> list[set[int]]:
    """Each sentence as the hashes of its content words. Word order is left out on purpose: 'Nine of the barrels
    were later found empty' and 'Nine of those barrels...' share no 5-gram but are one sentence."""
    return [{zlib.crc32(word.encode('utf-8')) for word in content(sentence)} for sentence in sentences(text)]


def fingerprint(text) -> dict:
    """What a script is remembered by: its 5-gram hashes, its sentences' word hashes, its names and its main content
    words. Small (no sentence of the script is kept), and enough to find a copy, a light rewording, a borrowed
    sentence or the same case told again."""
    shingles, capped = pack(grams(text))
    terms = Counter(content(text))
    lines = line_sets(text)[:MAX_LINES]
    flat = np.array([value for line in lines for value in sorted(line)], dtype='<u4')
    sizes = np.array([len(line) for line in lines], dtype='<u2')
    return {'words': len(words(text)), 'shingles': shingles, 'capped': capped,
            'lines': base64.b64encode(flat.tobytes()).decode('ascii'),
            'line_sizes': base64.b64encode(sizes.tobytes()).decode('ascii'),
            'names': dict(names(text).most_common(NAMES_KEPT)), 'terms': dict(terms.most_common(TERMS_KEPT))}


def line_index(record: dict) -> tuple[dict, list[int]]:
    """A remembered script's sentences as {word hash: [sentence numbers]} and their sizes, built once per record."""
    if '_index' not in record:
        try:
            flat = np.frombuffer(base64.b64decode(record.get('lines') or ''), dtype='<u4').tolist()
            sizes = np.frombuffer(base64.b64decode(record.get('line_sizes') or ''), dtype='<u2').tolist()
        except (ValueError, TypeError):
            flat, sizes = [], []
        index, start = {}, 0
        for number, size in enumerate(sizes):
            for value in flat[start:start + size]:
                index.setdefault(value, []).append(number)
            start += size
        record['_index'] = (index, sizes)
    return record['_index']


def line_grams(text) -> list[np.ndarray]:
    """Each sentence's own 5-gram hashes, to tell wording copied across a script from one shared stock line."""
    return [grams(sentence) for sentence in sentences(text)]


def copied_lines(lines: list[np.ndarray] | None, old: np.ndarray, capped: bool = False) -> int:
    """How many sentences share a 6-word run (two 5-grams) with the old script. Of a sampled script only one
    sampled gram can be seen, so one is enough there."""
    if not lines or not old.size:
        return 0
    need, limit = (1, old[-1]) if capped else (2, None)
    count = 0
    for line in lines:
        seen = line[line <= limit] if limit is not None else line
        if seen.size >= need and np.intersect1d(seen, old, assume_unique=True).size >= need:
            count += 1
    return count


def compare(text_print: dict, new_grams: np.ndarray, old: dict, lines: list[np.ndarray] | None = None) -> dict:
    """How alike a new script and a remembered one are, each measure 0-1, and copied_lines: how many of the new
    script's sentences (from line_grams) share wording with the old one."""
    shared, mine, theirs = overlap(new_grams, old['_grams'], old.get('capped', False))
    small = min(mine, theirs)
    copy = shared / small if small >= MIN_SHINGLES else 0.0
    ours, others = text_print['names'], old.get('names') or {}
    common_names = sorted(set(ours) & set(others), key=lambda name: -(ours[name] + others[name]))
    least = min(len(ours), len(others))
    name_share = len(common_names) / least if least >= NAMES_MIN else 0.0
    mine_terms, old_terms = text_print['terms'], old.get('terms') or {}
    common_terms = sorted(set(mine_terms) & set(old_terms), key=lambda term: -mine_terms[term] * old_terms[term])
    return {'copy': round(copy, 3), 'copied_lines': copied_lines(lines, old['_grams'], old.get('capped', False)),
            'names': round(name_share, 3), 'shared_names': common_names[:8],
            'terms': round(cosine(mine_terms, old_terms), 3), 'shared_terms': common_terms[:6]}


def subject_same(measures: dict) -> bool:
    return ((measures['names'] >= NAMES_BLOCK and len(measures['shared_names']) >= NAMES_MIN)
            or measures['terms'] >= TERMS_BLOCK)


# ----- repeats inside one script --------------------------------------------------------------------------------------

def number_value(run: list[str]) -> str:
    """'two point seven one' -> '2.71', 'eighteen seventy two' -> '1872', 'forty thousand' -> '40000'."""
    whole, part, digits, after = 0, 0, '', False
    for word in run:
        if after:
            digits += str(NUMBER_WORDS.get(word, word))
        elif word == 'point':
            after = True
        elif word in SCALES:
            whole += max(part, 1) * SCALES[word]
            part = 0
        else:
            value = NUMBER_WORDS[word]
            # 'eighteen seventy': a year said as two numbers.
            if part and value >= 10 and part % 100 >= 10 and part < 100:
                part = part * 100 + value
            else:
                part += value
    number = str(whole + part)
    return f'{number}.{digits}' if digits else number


def figures(sentence: str) -> set[str]:
    """The figures a sentence gives, said in digits or in words. 0-10 alone are left out: 'one man', 'two days'."""
    found, run = set(), []
    text = re.sub(r'(?<=\d),(?=\d{3})', '', plain(sentence).casefold().replace('-', ' '))  # 1,701 is one figure.
    # Digits are a figure each; a comma or any other mark ends a spoken number ('seventy-two, 1,701').
    for word in re.findall(r'\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]', text) + ['']:
        if word in NUMBER_WORDS or word in SCALES or (word == 'point' and run):
            run.append(word)
            continue
        values = [number_value(run)] if run else []
        if re.fullmatch(r'\d+(?:\.\d+)?', word):
            values.append(word)
        found.update(value for value in values if '.' in value or float(value) > 10)
        run = []
    return found


def specific(figure: str) -> bool:
    """A figure nobody says by chance twice: 2.71, 1701. Years and round numbers come back for other reasons."""
    whole = figure.split('.')[0]
    return '.' in figure or (len(whole) >= 3 and not (len(whole) == 4 and 1000 <= int(whole) <= 2099)
                             and not whole.endswith('00'))


def repeats_within(text, before: str = '') -> list[dict]:
    """Pairs of sentences in one script that say the same thing: near-identical wording, or the same figure
    explained again in much the same words. A test video explained one fact three times; this finds that.

    before: the chapters already written. Then only pairs whose second sentence is in text come back, so a fact
    told in chapter 2 and again in chapter 5 is found when chapter 5 is written, not after the voice is recorded.

    Each pair: {first, second (sentence numbers from 1, counted from the start of before), first_text,
    second_text, score, reason, earlier (True when the first sentence is in before)}."""
    start = len(sentences(before)) if before else 0
    said = (sentences(before) if before else []) + sentences(text)
    rows = [(set(content(sentence)), figures(sentence)) for sentence in said]
    pairs = []
    for i in range(len(said)):
        for j in range(max(i + 1, start), len(said)):
            (a, a_figures), (b, b_figures) = rows[i], rows[j]
            shared = a & b
            union = a | b
            jaccard = len(shared) / len(union) if union else 0.0
            same_figure = sorted(a_figures & b_figures, key=lambda figure: not specific(figure))
            if jaccard >= REPEAT_SAME and len(shared) >= REPEAT_MIN_SHARED:
                reason = f'say the same thing twice ({", ".join(sorted(shared)[:5])})'
            elif same_figure and specific(same_figure[0]) and shared:
                reason = f'explain the figure {same_figure[0]} twice ({", ".join(sorted(shared)[:4])})'
            elif same_figure and len(shared) >= FIGURE_SHARED and jaccard >= FIGURE_JACCARD:
                reason = f'give the figure {same_figure[0]} twice in much the same words ({", ".join(sorted(shared)[:4])})'
            else:
                continue
            pairs.append({'first': i + 1, 'second': j + 1, 'first_text': said[i], 'second_text': said[j],
                          'score': round(jaccard, 2), 'reason': f'Sentences {i + 1} and {j + 1} {reason}.',
                          'earlier': i < start})
    return pairs


# ----- the ledger ---------------------------------------------------------------------------------------------------------

def _clip(value, limit: int = 200) -> str:
    return ' '.join(str(value or '').split())[:limit]


def _safe(value) -> str:
    return re.sub(r'[^A-Za-z0-9_-]', '', str(value or ''))[:64]


def verdict(action: str, reason: str, *, score: float = 0.0, closest: dict | None = None, **extra) -> dict:
    return {'verdict': action, 'ok': action != 'block', 'reason': reason, 'score': round(float(score), 3),
            'closest': closest, **extra}


def summary(record: dict) -> dict:
    """The few fields of a past video a verdict names."""
    return {key: record.get(key) for key in ('key', 'run_id', 'index', 'kind', 'niche', 'genre', 'title', 'topic',
                                             'entity', 'at')}


def tidy(record) -> dict | None:
    """A saved record in the shape the checks expect, or None. One hand-edited file ('at': 5, names as a list)
    must not make every check crash, because the callers turn a crash into 'pass' for the whole ledger."""
    if not isinstance(record, dict):
        return None
    for field in ('key', 'run_id', 'kind', 'niche', 'genre', 'topic', 'title', 'keyword', 'entity', 'teaser_of', 'at'):
        value = record.get(field)
        record[field] = value if isinstance(value, str) else ('' if value is None else str(value))
    for field in ('names', 'terms'):
        value = record.get(field)
        record[field] = ({str(key): count for key, count in value.items()
                          if isinstance(count, (int, float)) and not isinstance(count, bool)}
                         if isinstance(value, dict) else {})
    for field in ('aliases', 'sure'):
        value = record.get(field)
        record[field] = [rekey(key) for key in value if isinstance(key, str) and key.strip()] if isinstance(value, list) else []
    if not record['sure'] and record['keyword']:
        # Saved before 'sure' was kept: the keyword was the only key a plan named.
        record['sure'] = [key for key in (case_key(record['keyword']),) if key in record['aliases']]
    record['capped'] = record.get('capped') is True
    shingles = record.get('shingles')
    record['_grams'] = np.unique(unpack(shingles if isinstance(shingles, str) else ''))
    return record


def proper(record: dict) -> set[str]:
    """The key words its script used as names (capitalised mid-sentence, never in lower case): 'hospital' in a
    ghost story is never one, 'celeste' always is."""
    return {key_word(name) for name in record.get('names') or {}}


def described(record: dict) -> str:
    when = (record.get('at') or '')[:10]
    return (f'the {record.get("kind", "short")} video "{record.get("title") or record.get("topic")}"'
            + (f' ({record.get("niche")}, {when})' if when else f' ({record.get("niche")})'))


class History:
    """Every finished video of every niche, one JSON file each in folder/videos. Safe from any thread, and from
    two runs finishing at once: each video has its own file, written whole or not at all.

    runs_folder holds the saved runs (<run id>/run.json) that backfill() reads.
    """

    def __init__(self, folder=FOLDER, runs_folder=RUNS, sleep=None):
        self.folder = Path(folder)
        self.videos = self.folder / 'videos'
        self.runs_folder = Path(runs_folder)
        self.sleep = sleep or time.sleep
        self.lock = threading.RLock()
        self._cache: dict = {}  # File name -> ((modified, size), record with its decoded grams).

    # ----- storage --------------------------------------------------------------------------------------------------

    def _write(self, path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix='.history-', suffix='.json', dir=path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(data, stream, ensure_ascii=False, separators=(',', ':'))
            for attempt in range(WRITE_TRIES):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError:  # Windows: a scanner, a reader or the other run has the file open.
                    if attempt == WRITE_TRIES - 1:
                        raise  # The old file (if any) is still whole: a re-record that fails keeps the video.
                    self.sleep(min(0.05 * (attempt + 1), 0.5))
        finally:
            Path(temp).unlink(missing_ok=True)

    def _read(self, path: Path):
        """A saved file's JSON, or None. Windows refuses the open while os.replace swaps the file: try again.
        utf-8-sig: a record re-saved in Notepad starts with a byte-order mark."""
        for attempt in range(READ_TRIES):
            try:
                return json.loads(path.read_text(encoding='utf-8-sig'))
            except PermissionError:
                if attempt < READ_TRIES - 1:
                    self.sleep(0.02 * (attempt + 1))
            except (OSError, ValueError):
                return None  # Gone, or half a file from a crash elsewhere: skipped, never fatal.
        return None

    def records(self) -> list[dict]:
        """Every remembered video, oldest first. Each file is read once, and again only when it changes."""
        with self.lock:
            try:
                with os.scandir(self.videos) as entries:
                    files = [(entry.name, entry.stat()) for entry in entries
                             if entry.name.endswith('.json') and not entry.name.startswith('.')]
            except OSError:
                files = []
            found = {}
            for name, stat in files:
                seen = (stat.st_mtime_ns, stat.st_size)
                old = self._cache.get(name)
                if old and old[0] == seen:
                    found[name] = old
                    continue
                record = tidy(self._read(self.videos / name))
                if record is not None:
                    found[name] = (seen, record)
                elif old:
                    found[name] = old  # Being replaced right now: the copy read last time is still a made video.
            self._cache = found
            return sorted((record for _, record in found.values()), key=lambda record: record.get('at') or '')

    # ----- adding -------------------------------------------------------------------------------------------------

    def record(self, run: dict, index: int | None = None, *, script: str | None = None) -> list[dict]:
        """Remember the finished videos of a run (all of them, or only number index). A video that failed was
        never made and is left out. script overrides the text read from the run (tests, or a rewritten one).
        Returns the records written, without their fingerprints."""
        if not isinstance(run, dict):
            return []
        written = []
        for video in run.get('shorts') if isinstance(run.get('shorts'), list) else []:
            if not isinstance(video, dict) or video.get('status') != 'ready':
                continue
            # The number entry() files it under: an old video saved without an index is number 1 there too.
            if index is not None and (video.get('index') if isinstance(video.get('index'), int) else 1) != index:
                continue
            row = self.entry(run, video, script)
            if row:
                self._write(self.videos / f'{row["key"]}.json', row)
                written.append({key: value for key, value in row.items()
                                if key not in ('shingles', 'lines', 'line_sizes', 'names', 'terms')})
        return written

    def entry(self, run: dict, video: dict, script: str | None = None) -> dict | None:
        """One video as the ledger keeps it."""
        run_id = _safe(run.get('id'))
        if not run_id:
            return None
        number = video.get('index') if isinstance(video.get('index'), int) else 1
        idea = run.get('idea') if isinstance(run.get('idea'), dict) else {}
        niche = _clip(run.get('niche'), 80)
        kind = kind_of(video.get('kind') or run.get('kind'))
        genre = next((value for value in (video.get('genre'), run.get('genre')) if value in GENRES), None)
        text = script if script is not None else self.script_of(run, video)
        topic, title = _clip(video.get('topic')), _clip(video.get('title'))
        found = keyed(subject=_clip(video.get('subject') or idea.get('wiki_title') or idea.get('subject'), 120),
                      keyword=_clip(video.get('keyword'), 80), topic=topic, title=title, niche=niche)
        keys = [key for key, _ in found]
        return {'version': VERSION, 'key': f'{run_id}-{number}', 'run_id': run_id, 'index': number, 'kind': kind,
                'niche': niche, 'genre': genre or detect_genre(niche), 'topic': topic, 'title': title,
                'keyword': _clip(video.get('keyword'), 80), 'entity': keys[0] if keys else '', 'aliases': keys,
                'sure': [key for key, sure in found if sure],
                'teaser_of': _safe(video.get('teaser_of') or run.get('teaser_of')),
                'at': _clip(video.get('finished_at') or run.get('finished_at') or run.get('created_at')
                            or datetime.now(timezone.utc).isoformat(), 40),
                **fingerprint(text)}

    def script_of(self, run: dict, video: dict) -> str:
        """The narration: the saved script, else the lines, else the captions file (old runs)."""
        if isinstance(video.get('script'), str) and video['script'].strip():
            return video['script']
        lines = video.get('lines') if isinstance(video.get('lines'), list) else []
        said = ' '.join(str(line.get('say') or '') for line in lines if isinstance(line, dict))
        if said.strip():
            return said
        captions = self.runs_folder / _safe(run.get('id')) / f'captions{video.get("index") or 1}.srt'
        try:
            blocks = captions.read_text(encoding='utf-8').split('\n')
        except OSError:
            return ''
        return ' '.join(line for line in blocks if line.strip() and not line.strip().isdigit() and '-->' not in line)

    def backfill(self, force: bool = False) -> int:
        """Remember every finished video already in the saved runs, once (a marker file says it was done).
        Returns how many videos were added. Videos already in the ledger are left as they are."""
        marker = self.folder / 'backfill.json'
        if marker.is_file() and not force:
            return 0
        with self.lock:
            known = {record.get('key') for record in self.records()}
            added = 0
            try:
                paths = sorted(self.runs_folder.glob('*/run.json'))
            except OSError:
                paths = []
            for path in paths:
                try:
                    run = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                if not isinstance(run, dict):
                    continue
                run.setdefault('id', path.parent.name)
                for video in run.get('shorts') if isinstance(run.get('shorts'), list) else []:
                    number = video.get('index') if isinstance(video, dict) and isinstance(video.get('index'), int) else 1
                    if f'{_safe(run["id"])}-{number}' not in known:
                        added += len(self.record(run, number))
            self._write(marker, {'done_at': datetime.now(timezone.utc).isoformat(), 'added': added})
            return added

    def drafts(self, items) -> list[dict]:
        """Videos of the running batch as records ('this run'), never written to disk."""
        rows = []
        for number, item in enumerate(items or (), 1):
            if isinstance(item, dict):
                video = {**item, 'index': number, 'status': 'ready'}
                row = self.entry({'id': 'thisrun', 'niche': item.get('niche', ''), 'kind': item.get('kind')}, video,
                                 str(item.get('script') or ''))
                row.update(_grams=unpack(row['shingles']), niche='this run', at='now')
                rows.append(row)
        return rows

    def made_rows(self, limit: int = 60, genre: str | None = None) -> list[str]:
        """'topic | title' of the newest videos of every niche (of one genre if given), newest first: for a prompt's
        list of subjects never to repeat. topicbank's list stops at the niche; this one does not."""
        rows = [' | '.join(part for part in (record.get('topic'), record.get('title')) if part)[:160]
                for record in reversed(self.records()) if genre is None or record.get('genre') == genre]
        return list(dict.fromkeys(row for row in rows if row))[:max(0, limit)]

    # ----- checks -------------------------------------------------------------------------------------------------

    def check_topic(self, topic: str, title: str = '', kind: str = 'short', *, niche: str = '', keyword: str = '',
                    subject: str = '', teaser_of: str | bool = '', exclude_run: str = '', also=()) -> dict:
        """Was this subject made before, in any niche? 'block' when its case was already used for this kind (or a
        short is about a long video's case without being marked its teaser), or when the topic/title reads the
        same as an earlier video's. subject is the surest name of the case (a fear idea's wiki_title).
        also: videos of this run not recorded yet (dicts with topic, title, keyword, script, kind), so two shorts
        written in one batch are checked against each other too."""
        kind = kind_of(kind)
        found = keyed(subject=subject, keyword=keyword, topic=topic, title=title, niche=niche)
        ours, our_sure = [key for key, _ in found], {key for key, sure in found if sure}
        texts = [topic_text(text) for text in dict.fromkeys((topic, title, f'{topic} {title}'.strip())) if text]
        fear = bool(niche) and detect_genre(niche) == 'fear'
        # The subject is a wiki article's title: a name. A keyword is often only an SEO phrase ('abandoned hospital').
        our_names = name_words(topic, title) | set(case_key(subject).split())
        best = verdict('pass', 'New: no earlier video is about this subject.', entity=ours[0] if ours else '')
        rank = {'pass': 0, 'warn': 1, 'block': 2}
        for record in self.records() + self.drafts(also):
            if exclude_run and record.get('run_id') == exclude_run:
                continue
            teaser = teaser_of is True or (teaser_of and record.get('run_id') == teaser_of)
            theirs, sure = record.get('aliases') or [], our_sure | set(record.get('sure') or [])
            scary = fear or record.get('genre') == 'fear'
            names = (our_names | name_words(record.get('topic'), record.get('title')) | proper(record)) if scary else None
            key = same_case(ours, theirs, sure=sure, names=names)
            old = [text for text in (record.get('topic'), record.get('title')) if text]
            near = max((similarity(a, topic_text(b)) for a in texts for b in old + [' '.join(old)]), default=0.0)
            if key:
                action = cross_kind(kind, record.get('kind', 'short'), bool(teaser))
                reason = (f'Same case "{key}" as {described(record)}.' + {
                    'block': ' Making it again would repeat that video.',
                    'warn': ' This long video must tell it far more fully than that short did.',
                    'pass': ' Allowed: this short is marked as its clip/teaser.'}[action])
                score = max(near, 1.0)
            elif near >= TOPIC_BLOCK and scary and ours and theirs:
                # Two named cases told in the genre's same words ('axe murders', 'ghost ship'): a different case,
                # unless the keys missed it. Explainers have no such dress, so there closeness still blocks.
                action, score = 'warn', near
                reason = (f'Reads like {described(record)} (closeness {near:.2f}) but names another case '
                          f'("{ours[0]}", not "{theirs[0]}"): make sure it is not the same story.')
            elif near >= TOPIC_BLOCK:
                action = cross_kind(kind, record.get('kind', 'short'), bool(teaser))
                action = 'block' if action == 'block' else 'warn'
                reason = f'Topic reads like {described(record)} (closeness {near:.2f}).'
                score = near
            elif near >= TOPIC_WARN:
                action, score = 'warn', near
                reason = f'Close to {described(record)} (closeness {near:.2f}): choose a clearly different angle.'
            else:
                continue
            if (rank[action], score) > (rank[best['verdict']], best['score']):
                best = verdict(action, reason, score=score, closest=summary(record), entity=ours[0] if ours else '')
        return best

    def check_script(self, text: str, kind: str = 'short', *, teaser_of: str | bool = '',
                     exclude_run: str = '', also=()) -> dict:
        """Does this script repeat an earlier one? 'block' when much of its wording is already in a past script
        (a copy or a light rewording), or when it tells the same case as a past script of the same kind (the
        same names and the same words). near_copies lists its sentences already said in a past script, so a
        rewrite can target only them. also: scripts of this run not recorded yet (see check_topic)."""
        kind = kind_of(kind)
        mine = fingerprint(text)
        new_grams, lines = grams(text), line_grams(text)
        best = verdict('pass', 'New: this script repeats no earlier script.', near_copies=[], measures={})
        rank = {'pass': 0, 'warn': 1, 'block': 2}
        kept = []
        for record in self.records() + self.drafts(also):
            if exclude_run and record.get('run_id') == exclude_run:
                continue
            teaser = teaser_of is True or (teaser_of and record.get('run_id') == teaser_of)
            if teaser and kind == 'short' and record.get('kind') == 'long' and TEASER_OK:
                continue  # A teaser is cut from its long video: sharing its words is the point.
            kept.append(record)
        near = self.near_copies(text, kept)
        per_script = Counter(row['key'] for row in near)
        judged = sum(len(line) >= SENTENCE_MIN_TERMS for line in line_sets(text))
        enough = max(NEAR_COPY_MIN, NEAR_COPY_SHARE * judged)
        for record in kept:
            measures = compare(mine, new_grams, record, lines)
            measures['near_copies'] = per_script[record.get('key')]
            worded = measures['copy'] >= COPY_BLOCK and measures['copied_lines'] >= COPY_MIN_SENTENCES
            if worded or measures['near_copies'] >= enough:
                action, score, reason = self.copy_verdict(kind, record, measures, worded)
            elif subject_same(measures):
                action = cross_kind(kind, record.get('kind', 'short'), False)
                by_names = measures['names'] >= NAMES_BLOCK and len(measures['shared_names']) >= NAMES_MIN
                reason = (f'Tells the same story as {described(record)} ('
                          + (f'both name {", ".join(measures["shared_names"][:5])}' if by_names else
                             f'{round(100 * measures["terms"])}% the same words: {", ".join(measures["shared_terms"][:5])}')
                          + ').')
                score = max(measures['names'], measures['terms'])
            else:
                continue
            if (rank[action], score) > (rank[best['verdict']], best['score']):
                best = verdict(action, reason, score=score, closest=summary(record), measures=measures, near_copies=[])
        best['near_copies'] = near
        if best['verdict'] == 'pass' and best['near_copies']:
            count = len(best['near_copies'])
            best.update(verdict='warn', reason=f'{count} sentence(s) were already said in an earlier script; '
                                               'rewrite them (see near_copies).')
        return best

    @staticmethod
    def copy_verdict(kind: str, record: dict, measures: dict, worded: bool) -> tuple[str, float, str]:
        """(action, score, reason) for a script that reuses a past script's sentences. The same kind twice is a
        copy. A long video after a short may tell that case (LONG_AFTER_SHORT) but in its own words: it blocks
        only when it reuses COPY_CROSS_SENTENCES of the short's sentences, else the borrowed ones are a warn."""
        reused = max(measures['copied_lines'], measures['near_copies'])
        action = cross_kind(kind, record.get('kind', 'short'), False)
        if action != 'block' and reused >= COPY_CROSS_SENTENCES:
            action = 'block'
        how = (f'{round(100 * measures["copy"])}% of its wording ({measures["copied_lines"]} sentences)' if worded
               else f'{measures["near_copies"]} of its sentences, lightly reworded,')
        if action == 'block':
            return 'block', 1.0 + measures['copy'], (f'{how} already in {described(record)}: it is a copy or a '
                                                     'light rewording.')
        return action, measures['copy'], (f'It reuses {reused} sentence(s) of {described(record)}: a long video may '
                                          'tell that case again, but in its own words (rewrite near_copies).')

    @staticmethod
    def near_copies(text: str, records: list[dict]) -> list[dict]:
        """Sentences of text that one past script already said in nearly the same words:
        {number (from 1), sentence, share (0-1), title, run_id, key, past_number}, so a rewrite can target only them."""
        found = []
        if not records:
            return found
        for number, (sentence, mine) in enumerate(zip(sentences(text), line_sets(text)), 1):
            if len(mine) < SENTENCE_MIN_TERMS:
                continue
            best, owner, where = 0.0, None, 0
            for record in records:
                index, sizes = line_index(record)
                counts = Counter(line for value in mine for line in index.get(value, ()))
                for line, shared in counts.items():
                    share = shared / (len(mine) + sizes[line] - shared)
                    if shared >= SENTENCE_MIN_SHARED and share > best:
                        best, owner, where = share, record, line + 1
            if owner is not None and best >= SENTENCE_COPY:
                found.append({'number': number, 'sentence': sentence, 'share': round(best, 2),
                              'title': owner.get('title') or owner.get('topic'), 'run_id': owner.get('run_id'),
                              'key': owner.get('key'), 'past_number': where})
        return found


# ----- the app's ledger ---------------------------------------------------------------------------------------------------

_shared: History | None = None
_shared_lock = threading.Lock()


def ledger() -> History:
    """The ledger in outputs/history, made once per process."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = History()
        return _shared


def backfill(force: bool = False) -> int:
    return ledger().backfill(force)


def record(run: dict, index: int | None = None, *, script: str | None = None) -> list[dict]:
    return ledger().record(run, index, script=script)


def check_topic(topic: str, title: str = '', kind: str = 'short', **options) -> dict:
    return ledger().check_topic(topic, title, kind, **options)


def check_script(text: str, kind: str = 'short', **options) -> dict:
    return ledger().check_script(text, kind, **options)


def made_rows(limit: int = 60, genre: str | None = None) -> list[str]:
    return ledger().made_rows(limit, genre)
