"""Turns recordings of real people telling things out loud into training rows: a plain, written version in, their own words out.

    python tools/train/build_dataset.py --add-owner FOLDER   # your own stories, one .txt per story
    python tools/train/build_dataset.py --get-charlotte      # 93 free transcripts (reads about 12 MB from the internet)
    python tools/train/build_dataset.py --check              # what is there and what would be made; writes nothing
    python tools/train/build_dataset.py                      # writes .tools/train-data/dataset/

THE RULE THIS FILE EXISTS FOR: the TARGET is always a person's own words. Rules (not an AI) clean the talk by only taking
things out ("um", a word said twice), and rules make the plain version on the INPUT side by flattening it. No text written by
Claude or another AI model is a target: Anthropic's terms do not allow it. No YouTube transcripts either.

Every folder of texts needs a source.json that says who made it, under which licence and where that is written. Without it, or
with a licence that forbids earning money or changing the work, the folder is refused. Every row carries that information.

Held-out rows are held out BY SPEAKER: "check" (when to stop training) and "test" (the blind test) are people the model never
heard. The owner is one speaker, so the owner's part is held out by story instead, and the report says so.

Everything lands in .tools/ (never in git, never shipped). Standard library only.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import difflib
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ElementTree
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard

APP = HERE.parents[1]
DATA = APP / '.tools' / 'train-data'
VOICE_SAMPLE = APP / 'youtuber' / 'data' / 'voice_sample.txt'

NEEDED = ('name', 'url', 'licence', 'licence_url', 'made_by')
# NC forbids earning money with it, ND forbids changed versions, and "unknown" is a no.
REFUSED = re.compile(r'non-?commercial|\bnc\b|no-?deriv|\bnd\b|research only|unknown|all rights reserved|youtube|personal use', re.I)
SHORT, LONG = 55, 170            # Words in one passage: about one spoken paragraph, and short enough for 8 GB.
HOLE = '***'                     # Alone on a line: words are missing here.
SAME = 0.94                      # A plain version this close to the talk teaches nothing.

CHARLOTTE_ZIP = 'https://github.com/nancyide/anc-website/releases/download/datasets-2026-09-25/OANC-1.0.1-UTF8.zip'
CHARLOTTE = {
    'name': 'Charlotte Narrative and Conversation Collection (Open American National Corpus)',
    'url': 'https://anc.org/data/oanc/contents/',
    'licence': 'Open ANC End User License (license.txt). Its download page says: "freely available for download and use for research and development, '
               'including commercial development"',
    'licence_url': 'https://anc.org/data/oanc/download/',
    'made_by': 'human',
    'format': 'oanc',
    'credit': 'Ide, Nancy, and Suderman, Keith (2007). The Open American National Corpus (OANC). http://www.AmericanNationalCorpus.org/OANC.',
    'conditions': 'Keep license.txt with the files. Do not distribute or reproduce a changed copy of the texts (section 2c, as we read it): the '
                  'training rows are made from changed text, so they stay on this PC, and whether even that is allowed is a question for ANC. Erase the texts when the project is over (section 3b).',
}
OWNER = {'name': 'The owner, recorded for this purpose', 'url': 'local', 'licence': "the owner's own words, used with their agreement",
         'licence_url': 'local', 'made_by': 'human', 'format': 'text', 'speaker': 'owner'}


# ----- getting the free transcripts --------------------------------------------------------------------------------------

class Ranged(io.RawIOBase):
    """A file on the web, read in pieces: the zip is 334 MB and we need 4 MB of it."""
    BLOCK = 2 ** 21

    def __init__(self, size: int, fetch):
        self.size, self.fetch, self.at, self.blocks = size, fetch, 0, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = {0: 0, 1: self.at, 2: self.size}[whence] + offset
        return self.at

    def read(self, count=-1):
        end = self.size if count is None or count < 0 else min(self.size, self.at + count)
        out = b''
        while self.at < end:
            block = self.at // self.BLOCK
            if block not in self.blocks:
                start = block * self.BLOCK
                self.blocks[block] = self.fetch(start, min(self.size, start + self.BLOCK) - 1)
            piece = self.blocks[block][self.at - block * self.BLOCK:end - block * self.BLOCK]
            if not piece:
                raise OSError('the server sent less than it promised')
            out += piece
            self.at += len(piece)
        return out


def _web(url: str) -> Ranged:
    from urllib.request import Request, urlopen
    head = {'User-Agent': 'Python-urllib/3'}

    def fetch(start, end):
        with urlopen(Request(url, headers={**head, 'Range': f'bytes={start}-{end}'}), timeout=60) as answer:
            if answer.status != 206:
                raise OSError('the server does not send parts of the file; nothing was downloaded')
            return answer.read()
    with urlopen(Request(url, headers=head, method='HEAD'), timeout=60) as answer:
        return Ranged(int(answer.headers['Content-Length']), fetch)


def get_charlotte(target: Path, opened=None) -> int:
    """Only the 93 Charlotte texts, who speaks when, and the licence. The rest of the archive stays where it is."""
    count = 0
    with zipfile.ZipFile(opened or _web(CHARLOTTE_ZIP)) as archive:
        target.mkdir(parents=True, exist_ok=True)
        for item in archive.infolist():
            name = item.filename.rsplit('/', 1)[-1]
            wanted = '/charlotte/' in item.filename and re.fullmatch(r"[\w'-]+(?:\.txt|-logical\.xml)", name)
            if wanted or item.filename in ('OANC/license.txt', 'OANC/readme.txt'):
                (target / name).write_bytes(archive.read(item))         # name has no folder part: nothing can land elsewhere.
                count += name.endswith('.txt') and bool(wanted)
    (target / 'source.json').write_text(json.dumps(CHARLOTTE, indent=2), encoding='utf-8')
    return count


def agree(question: str, ask=None) -> str:
    """A typed yes, with its date for source.json. Anything else stops the script before a file is read or fetched."""
    try:
        answer = (ask or input)(f'{question} Type yes or no: ').strip().lower()
    except EOFError:
        answer = ''
    if answer not in ('yes', 'y'):
        raise SystemExit('Stopped. Nothing was copied, fetched or saved.')
    return f'{question} The person at this computer answered yes on {datetime.now():%Y-%m-%d %H:%M}.'


def app_scripts(outputs: Path) -> set[str]:
    """The word runs of every script this app made (Claude wrote them): none of it may come back as the owner's talk."""
    grams: set[str] = set()
    for file in outputs.glob('*/*/run.json') if outputs.is_dir() else ():
        try:
            run = json.loads(file.read_text(encoding='utf-8'))
            for video in run.get('shorts') or []:
                grams |= _grams(str(video.get('script') or ''))
        except (OSError, ValueError, AttributeError):
            continue
    return grams


def add_owner(folder: Path, target: Path, agreed: str = '', outputs: Path | None = None) -> int:
    """Copies the owner's stories. A text that shares much with a script of this app is Claude's, not the owner's: the script stops."""
    made = app_scripts(APP / 'outputs' if outputs is None else outputs)
    files = [file for file in sorted(folder.glob('*.txt')) if file.name not in ('PRIVATE.txt', 'README.txt')]
    for file in [*files, *sorted(folder.glob('*.json'))]:
        grams = _grams(file.read_text(encoding='utf-8', errors='replace'))
        if made and grams and len(grams & made) > 0.1 * len(grams):
            raise SystemExit(f'Stopped: {file.name} is (partly) a script this app made, and text written by an AI may not be trained on. Nothing was copied.')
    target.mkdir(parents=True, exist_ok=True)
    speaker = ''
    for file in files:
        shutil.copyfile(file, target / file.name)
    for file in sorted(folder.glob('*.json')):                    # What tools/voice_sample wrote next to its sound clips.
        kept = json.loads(file.read_text(encoding='utf-8'))
        clips = kept.get('clips') or []
        agreed, speaker = ' '.join(dict.fromkeys(part for part in (agreed, str(kept.get('agreed') or '')) if part)), speaker or str(kept.get('speaker') or '')
        text, before = '', None
        for clip in clips:
            # A clip that was thrown out leaves a hole; the words on its two sides do not belong together.
            text += (' ' if before is None or clip['start'] - before < 3 else f'\n{HOLE}\n') + clip['text'].strip()
            before = clip['end']
        if text.strip():
            (target / f'{file.stem}.txt').write_text(text.strip(), encoding='utf-8')
            files.append(file)
    (target / 'source.json').write_text(json.dumps({**OWNER, **({'agreed': agreed} if agreed else {}), **({'speaker': speaker} if speaker else {})}, indent=2), encoding='utf-8')
    return len(files)


# ----- reading ---------------------------------------------------------------------------------------------------------

def source_of(folder: Path) -> dict:
    """The folder's source.json, or a ValueError that says why these texts may not be used."""
    file = folder / 'source.json'
    if not file.is_file():
        raise ValueError(f'{folder.name}: no source.json, so nobody knows if it may be used')
    source = json.loads(file.read_text(encoding='utf-8'))
    missing = [key for key in NEEDED if not str(source.get(key) or '').strip()]
    if missing:
        raise ValueError(f'{folder.name}: source.json does not say {", ".join(missing)}')
    if source['made_by'] != 'human':
        raise ValueError(f'{folder.name}: the words were not said by a person; only human talk may be a target')
    bad = REFUSED.search(f"{source['licence']} {source['url']}")
    if bad:
        raise ValueError(f'{folder.name}: the licence does not allow this ("{bad.group()}")')
    return source


def oanc_turns(text: str, logic: str) -> list[tuple[str, str]]:
    """(speaker, words) for each turn, from the file that says which characters are whose."""
    turns = []
    for struct in ElementTree.fromstring(re.sub(r'\sxmlns="[^"]+"', '', logic, count=1)).iter('struct'):
        if struct.get('type') == 'turn':
            who = next((feat.get('value') for feat in struct.iter('feat') if feat.get('name') == 'who'), '')
            turns.append((who or '?', text[int(struct.get('from')):int(struct.get('to'))]))
    return turns


def storyteller(turns: list[tuple[str, str]]) -> list[str]:
    """What the person who talks most says, in stretches. A short "Uh-huh" from the other person does not break one."""
    said: dict[str, int] = {}
    for who, text in turns:
        said[who] = said.get(who, 0) + len(text.split())
    if not said:
        return []
    main = max(said, key=said.get)
    stretches, open_ = [], False
    for who, text in turns:
        if who == main:
            if open_:
                stretches[-1] += ' ' + text
            else:
                stretches.append(text)
            open_ = True
        elif len(text.split()) > 4:
            open_ = False
    return stretches


def texts(folder: Path, source: dict) -> list[tuple[str, str, list[str]]]:
    """(speaker, file, stretches of talk) for every text in one source folder."""
    found = []
    for file in sorted(folder.glob('*.txt')):
        if file.name.lower() in ('license.txt', 'licence.txt', 'readme.txt'):
            continue
        text = file.read_text(encoding='utf-8', errors='replace')
        logic = file.with_name(file.stem + '-logical.xml')
        if source.get('format') == 'oanc':
            if logic.is_file():             # Without it we cannot tell the storyteller from the interviewer.
                found.append((file.stem, file.name, storyteller(oanc_turns(text, logic.read_text(encoding='utf-8')))))
        else:
            found.append((source.get('speaker') or file.stem, file.name, [part for part in re.split(r'\n\s*\n', text) if part.strip()]
                          if source.get('format') == 'paragraphs' else text.split(f'\n{HOLE}\n')))
    return found


# ----- cleaning: only ever takes words out ----------------------------------------------------------------------------------

UM = re.compile(r"(?:,\s*)?\b(?:u+[hm]+|er+m*|a+h|m+h*m+|hm+|uh[- ]?huh|um[- ]?hum?)\b(?:[- ]uh)?[,.]?", re.I)
TWICE = re.compile(r"\b((?:[\w']+\s+){0,3}[\w']+)(?:,|\s-)?\s+\1\b", re.I)
RESTART = re.compile(r"\b([^\W\d]{1,4}), (?=\1[^\W\d])|\b([\w']+) ([^\W\d]{1,3}), (?=\2 \3[^\W\d])", re.I)      # "ra, ran", "I ra, I ran"
KEEP_TWICE = {'had', 'that', 'very', 'no', 'yeah', 'really', 'bye'}


def clean(text: str) -> str:
    text = guard.unicodedata.normalize('NFC', text).translate({0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"', 0xfffd: "'"})
    text = re.sub(r'\[[^\]]*\]|\((?:laugh|inaudible|pause|unintell|cough|sigh)[^)]*\)|<[^>]*>', ' ', text, flags=re.I)
    text = re.sub(r'\s*(?:--+|\u2014|\u2013|\.{3,}|\u2026)\s*', ', ', text)
    text = UM.sub(lambda found: '.' if found.group().endswith('.') else ',' if found.group().startswith(',') else '', text)
    text = ' '.join(text.split())
    for _ in range(3):
        text = TWICE.sub(lambda found: found.group() if found[1].lower() in KEEP_TWICE or re.search(r'\d', found[1]) else found[1], text)
        text = RESTART.sub('', text)
    # "you know" is how people talk; five in a row is not how anyone wants to listen.
    seen = [0]

    def one_in_two(found):
        seen[0] += 1
        return found.group() if seen[0] % 3 == 1 else ','
    text = re.sub(r',? ?\byou know,', one_in_two, text, flags=re.I)
    text = re.sub(r'\s+([,.?!])', r'\1', text)
    text = re.sub(r'([,.?!])(?:\s*[,.])+', lambda found: re.search(r'[?!]', found.group()).group() if re.search(r'[?!]', found.group())
                  else '.' if '.' in found.group() else ',', text)
    text = re.sub(r',(?=[^\s"\d])', ', ', text)
    text = re.sub(r'(?:^|(?<=[.?!] ))[,.\s]+', '', text)
    text = re.sub(r', ([A-Z][a-z]+)\b', lambda found: found.group().lower() if found[1].lower() in guard.PLAIN else found.group(), text)
    text = re.sub(r',$', '.', text)
    text = re.sub(r'(^|(?<!\b[A-Z])[.?!]"? )([a-z])', lambda found: found[1] + found[2].upper(), text)
    return ' '.join(text.split())


PAST = re.compile(r"\b(?:was|were|had|did|went|came|got|took|said|told|saw|heard|knew|thought|left|ran|sat|stood|found|gave|made|"
                  r"put|fell|felt|kept|brought|held|woke|drove|grew|lost|met|[a-z]{3,}ed)\b", re.I)
PRIVATE = re.compile(r"\bmy name(?:'s| is)\b|\b\d{3}[- .]\d{3,4}\b|@|\bsocial security\b", re.I)
ROUGH_TALK = re.compile(r'\b(?:n[i1]gg|f+uck|sh[i1]t|b[i1]tch|cunt|fag)', re.I)


# Real speech, but not the voice this channel wants: the model copies whatever it is shown.
OTHER_VOICE = re.compile(r"\b(?:we|they|you) (?:was|is|ain't)\b|\bain't\b|\b(?:he|she|it) (?:know|go|come|stink|say|don't)\b|\bthem \w+ (?:was|were|start)\b|"
                         r"\bhad was\b|\b(when|the|a|to|if|where|because|before|my|in|at|like|of) [\w']+, \1 ", re.I)


def passages(text: str) -> list[str]:
    """Spoken paragraphs of whole sentences that tell what happened."""
    found, now = [], []
    size = lambda rows: sum(len(row.split()) for row in rows)
    for sentence in guard.sentences(text):
        if now and size(now) + len(sentence.split()) > LONG:
            found.append(now)
            now = []
        now.append(sentence)
    if now:
        if found and size(now) < SHORT and size(found[-1]) + size(now) <= LONG + 30:
            found[-1] += now
        else:
            found.append(now)
    # A stretch that was cut off ends on "and": the word goes, the sentence stays.
    whole = [re.sub(r"(?:,?\s+(?:and|but|so|or|because|then|like))+\.$", '.', ' '.join(rows)) for rows in found]
    return [text for text in whole if story(text)]


def story(text: str) -> bool:
    count = len(text.split())
    return (SHORT <= count <= LONG + 30 and len(PAST.findall(text)) >= 0.05 * count and text.count('?') <= 2
            and text.count(',') <= count / 6.5 and not PRIVATE.search(text) and not OTHER_VOICE.search(text) and not ROUGH_TALK.search(text) and text.count('"') % 2 == 0)


# ----- flattening: the written version a person would never say ----------------------------------------------------------------

FULL = {"n't": ' not', "'re": ' are', "'ve": ' have', "'ll": ' will', "'m": ' am'}
WRITTEN = [(re.compile(rf'\b(?:{talk})(?!\w)', re.I), written) for talk, written in (
    (r"(?:was|were) like,(?=\s*$)|goes,(?=\s*$)", 'said,'), ('gonna', 'going to'), ('wanna', 'want to'), ('gotta', 'must'),
    ("y'all", 'you'), ('kids', 'children'), ('kid', 'child'), ('mom|momma|mama', 'mother'), ('dad|daddy', 'father'), ('grandma', 'grandmother'),
    ('grandpa|granddaddy', 'grandfather'), ('guys', 'men'), ('guy', 'man'), ('a lot of|lots of', 'a great deal of'), ('big', 'large'),
    ('started', 'began'), ('ended up', 'finished by'), ('found out', 'discovered'), ('showed up', 'arrived'), ('went back', 'returned'),
    ('came back', 'returned'), ('figured', 'assumed'), ('looked at', 'observed'), ('picked up', 'collected'), ('got to', 'reached'),
    ('okay|ok', 'very well'), ('yeah', 'yes'), ('nope|nah', 'no'), ("cause|'cause", 'because'), ('help', 'assist'),
    ('tried', 'attempted'), ('about to', 'going to'))]
MARKERS = re.compile(r"(?:^|(?<=[.?!] )|,\s*)(?:well|so|you know|i mean|like|anyway|anyways|basically|actually|now|and then|and|but|then|or|oh|yeah)\b,?\s+(?=\S)", re.I)
INSIDE = re.compile(r",\s*(?:you know|i mean|i guess|like|kind of|sort of)\s*,|\b(?:just|really|kind of|sort of|pretty much|right there|out there)\s+", re.I)
# A new sentence may start where a new subject starts: "and he ran home", "but the door was open", not "cows and the bulls".
VERB = r"(?:is|are|was|were|had|has|have|did|does|do|could|would|will|can|couldn't|wasn't|didn't|said|went|came|got|[a-z]{3,}ed)"
JOIN = re.compile(rf",?\s+(?:and then|and so|and|but|so|then)\s+(?=(?:I|he|she|it|we|they|you|there)\s+\S+\s+\S+"
                  rf"|(?:the|my|his|her|our|their|a|an|this|that|[A-Z][a-z]+)\s+(?:\S+\s+){{0,2}}{VERB}\b)")


def _outside(text: str, change) -> str:
    """Changes everything except what stands in quotation marks: a quote is a fact."""
    parts = re.split(r'("[^"]*")', text)
    return ''.join(part if part.startswith('"') else change(part) for part in parts)


def flatten(talk: str) -> str:
    """The same facts as short, stiff, written sentences. This is the INPUT; it only has to be plain, not good."""
    def written(text: str) -> str:
        text = INSIDE.sub(lambda found: ' ' if not found.group().startswith(',') else ', ', text)
        for pattern, put in WRITTEN:
            text = pattern.sub(put, text)
        text = re.sub(r"\bcan't\b", 'cannot', text, flags=re.I)
        text = re.sub(r"\bwon't\b", 'will not', text, flags=re.I)
        text = re.sub(r"\b(it|he|she|that|there|what|who)'s (?=been\b|got\b|\w+ed\b)", r'\1 has ', text, flags=re.I)
        text = re.sub(r"\b(it|he|she|that|there|what|who|here)'s\b", r'\1 is', text, flags=re.I)
        text = re.sub(r"\b(i|he|she|it|we|they|you)'d (?=been\b|\w+ed\b|gone\b|had\b|got\b|seen\b)", r'\1 had ', text, flags=re.I)
        text = re.sub(r"\b(i|he|she|it|we|they|you)'d\b", r'\1 would', text, flags=re.I)
        text = re.sub(r"(?<=\w)(?<!\bai)(n't|'re|'ve|'ll|'m)\b", lambda found: FULL[found[1].lower()], text)
        return JOIN.sub('. ', text)
    text = _outside(talk, written)
    rows = []
    for sentence in guard.sentences(' '.join(text.split())):
        while True:
            shorter = MARKERS.sub(lambda found: '' if found.start() == 0 else found.group(), sentence, count=1)
            if shorter == sentence:
                break
            sentence = shorter
        sentence = sentence.strip(' ,')
        if sentence:
            rows.append(sentence[0].upper() + sentence[1:] + ('' if re.search(r'[.?!]"?$', sentence) else '.'))
    text = re.sub(r',"\.', '."', ' '.join(rows))
    text = re.sub(r'\s+([,.?!])', r'\1', text)
    return re.sub(r'\bi\b', 'I', ' '.join(text.split()))


# ----- rows --------------------------------------------------------------------------------------------------------------

def _grams(text: str, size: int = 8) -> set[str]:
    words = re.findall(r"[a-z']+", text.lower())
    return {' '.join(words[i:i + size]) for i in range(len(words) - size + 1)}


def rows_of(folder: Path, seen: set[str], why: dict) -> list[dict]:
    source = source_of(folder)
    skip = folder / 'skip.txt'                                   # Row ids a person read and did not like, one per line.
    unwanted = set(skip.read_text(encoding='utf-8').split()) if skip.is_file() else set()
    rows = []
    for speaker, file, stretches in texts(folder, source):
        for stretch in stretches:
            for number, spoken in enumerate(passages(clean(stretch))):
                plain = flatten(spoken)
                grams = _grams(spoken)
                if hashlib.sha1(spoken.encode()).hexdigest()[:12] in unwanted:
                    reason = 'you put it in skip.txt'
                elif difflib.SequenceMatcher(None, plain.lower().split(), spoken.lower().split(), autojunk=False).ratio() > SAME:
                    reason = 'the plain version was the same'
                elif len(grams & seen) > 0.4 * len(grams):
                    reason = 'told before'
                elif guard.check(plain, spoken):
                    # The model must never see a pair in which a fact comes or goes: it would learn to do that.
                    reason = 'the two versions do not hold the same facts: ' + guard.check(plain, spoken)[0].split(':')[0]
                else:
                    seen |= grams
                    # The same file name in two sources is two people; the owner is one speaker with many stories.
                    group = f"{folder.name}/{file if speaker == 'owner' else speaker}"
                    rows.append({'id': hashlib.sha1(spoken.encode()).hexdigest()[:12], 'group': group,
                                 'speaker': f'{folder.name}/{speaker}', 'plain': plain, 'spoken': spoken, 'words': len(spoken.split()),
                                 'source': source['name'], 'url': source['url'], 'licence': source['licence'],
                                 'licence_url': source['licence_url'], 'file': file})
                    continue
                why[reason] = why.get(reason, 0) + 1
    return rows


def split(rows: list[dict]) -> dict[str, list[dict]]:
    """Whole people are held out (whole stories for the owner), always the same ones, a tenth for each held-out part."""
    parts = {'train': [], 'check': [], 'test': []}
    for owner in (False, True):
        mine = [row for row in rows if row['speaker'].endswith('/owner') == owner]
        groups = sorted({row['group'] for row in mine}, key=lambda name: hashlib.sha1(name.encode()).hexdigest())
        held = max(1, round(len(groups) / 10)) if len(groups) >= 3 else 0
        place = {name: 'check' if index < held else 'test' if index < 2 * held else 'train' for index, name in enumerate(groups)}
        for row in mine:
            parts[place[row['group']]].append(row)
    return parts


def build(data: Path, write: bool = True) -> dict:
    sources = data / 'sources'
    if VOICE_SAMPLE.is_file() and VOICE_SAMPLE.read_text(encoding='utf-8').strip():
        (sources / 'owner').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(VOICE_SAMPLE, sources / 'owner' / 'voice_sample.txt')
        if not (sources / 'owner' / 'source.json').exists():
            (sources / 'owner' / 'source.json').write_text(json.dumps(OWNER, indent=2), encoding='utf-8')
    rows, refused, why, seen = [], [], {}, set()
    for folder in sorted(path for path in sources.glob('*') if path.is_dir()):
        try:
            rows += rows_of(folder, seen, why)
        except (ValueError, ElementTree.ParseError) as error:
            refused.append(str(error))
    parts = split(rows)
    report = {'rows': {name: len(part) for name, part in parts.items()}, 'words': sum(row['words'] for row in rows),
              'speakers': {name: len({row['speaker'] for row in part}) for name, part in parts.items()},
              'per_source': {name: sum(row['source'] == name for row in rows) for name in sorted({row['source'] for row in rows})},
              'held_out': 'by speaker; the owner is one speaker, so their part is held out by story',
              'refused_sources': refused, 'dropped': dict(sorted(why.items(), key=lambda item: -item[1]))}
    if write and rows:
        out = data / 'dataset'
        out.mkdir(parents=True, exist_ok=True)
        for name, part in parts.items():
            (out / f'{name}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in part), encoding='utf-8')
        (out / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--get-charlotte', action='store_true', help='download the free Charlotte transcripts')
    parser.add_argument('--add-owner', type=Path, metavar='FOLDER', help='your own stories (.txt, one per story), or the folder tools/voice_sample made')
    parser.add_argument('--check', action='store_true', help='only say what would be made')
    parser.add_argument('--show', type=int, metavar='N', help='print N rows to read; put the id of a bad one in the skip.txt of its source')
    options = parser.parse_args(argv)
    if options.get_charlotte:
        print(f'Licence: {CHARLOTTE["licence"]}\n  {CHARLOTTE["licence_url"]}\n  {CHARLOTTE["conditions"]}')
        agree('Have you read the licence at the address above, and do you accept its conditions?')
        print(f'{get_charlotte(options.data / "sources" / "charlotte")} transcripts saved.')
    if options.add_owner:
        agreed = agree('Are these the exact words of a person who spoke them (you, or a speaker who agreed to this use), and not written or improved by an AI?')
        print(f'{add_owner(options.add_owner, options.data / "sources" / "owner", agreed)} of your stories copied.')
    report = build(options.data, write=not options.check)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not sum(report['rows'].values()):
        print('No rows. Put texts with a source.json in', options.data / 'sources', 'or use --get-charlotte / --add-owner.')
        return 1
    if options.show and (options.data / 'dataset' / 'train.jsonl').is_file():
        for line in (options.data / 'dataset' / 'train.jsonl').read_text(encoding='utf-8').splitlines()[:options.show]:
            row = json.loads(line)
            print(f"\n[{row['id']}] {row['group']}\nIN:  {row['plain']}\nOUT: {row['spoken']}")
    if report['rows']['train'] < 200:
        print('This is enough to try the machinery, not to change how the model talks. Aim for 300 rows or more (an estimate).')
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
