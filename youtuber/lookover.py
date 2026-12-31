"""The app's own look at every real picture of a told story, before anything is rendered.

The archive finder chooses by titles, dates and a small vision model. That lets through what a viewer sees at once: a car park behind
an old church, a museum's sign, a cruise ship for a brig of 1872. Until 28 December 2026 a person went through the pictures of
each video and threw those out. Here Claude does it: it sees every chosen picture next to the sentence it stands under and says which
ones a viewer would stumble over; the finder then plans once more without them (archive.py, plan['looked_out']) and what it takes
instead is looked at too. It can only take pictures away. Nothing the finder's own safety check blocked can come back through it.

find(found, flat) -> rows; pages(rows) -> [(caption, JPEG)]; prompt(rows, plan); read(answer, rows) -> {(page, line): (grade, why)}
Verdicts are kept on this PC (looked.json), so a picture is paid for once per sentence.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)
ACROSS, DOWN, WIDE, HIGH = 3, 3, 512, 384  # A sheet of nine pictures, 1536 x 1152: small enough to be cheap, large enough to see a car.
MOST = 120       # Pictures looked at in one request, at most.
OUT = 2          # From this grade a picture goes: 1 could be better, 2 does not belong, 3 spoils the video.
KEEP = 4000      # Verdicts kept on this PC.
SCHEMA = {'type': 'object', 'properties': {'wrong': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'number': {'type': 'integer'}, 'grade': {'type': 'integer', 'enum': [1, 2, 3]}, 'why': {'type': 'string'}}}}}}
SYSTEM = ('You are the picture editor of a history channel with millions of subscribers. You see what a viewer sees in the few seconds a '
          'picture is on screen, and you are strict about what is wrong and calm about what is merely plain.')


def page_of(match) -> str:
    """The address of the picture's own page, which names it in the finder too."""
    get = match.get if isinstance(match, dict) else (lambda key: getattr(match, key, None))
    licence = get('licence') or {}
    return str(licence.get('file_page') or licence.get('source_url') or get('path') or '')


def find(found: list, flat: list) -> list[dict]:
    """Every real picture of the plan with its sentence, numbered from 1: each line's own, then its second views."""
    rows = []
    for index, match in enumerate(found or []):
        if match is None:
            continue
        entry = flat[index] if index < len(flat) else {}
        say, want = ((str(entry.get('line') or entry.get('say') or ''), str(entry.get('picture') or '')) if isinstance(entry, dict) else (str(entry or ''), ''))
        for place, one in enumerate([match, *(getattr(match, 'more', None) or [])]):
            licence = getattr(one, 'licence', None) or {}
            rows.append({'number': 0, 'index': index, 'page': page_of(one), 'path': str(getattr(one, 'path', '') or ''), 'say': say, 'want': want,
                         'title': str(licence.get('title') or '')[:110], 'date': str(licence.get('date') or '')[:30], 'view': place})
    for number, row in enumerate(rows, 1):
        row['number'] = number
    return rows


def sheets(rows: list[dict]) -> list[tuple[str, bytes]]:
    """The pictures as sheets of nine, each with its number in the corner. A picture that cannot be read is a grey field."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    try:
        font = ImageFont.truetype('arialbd.ttf', 40)
    except OSError:
        font = ImageFont.load_default()
    out = []
    for at in range(0, len(rows), ACROSS * DOWN):
        part = rows[at:at + ACROSS * DOWN]
        sheet = Image.new('RGB', (ACROSS * WIDE, -(-len(part) // ACROSS) * HIGH), (70, 70, 70))
        draw = ImageDraw.Draw(sheet)
        for place, row in enumerate(part):
            x, y = place % ACROSS * WIDE, place // ACROSS * HIGH
            try:
                with Image.open(row['path']) as picture:
                    small = ImageOps.contain(picture.convert('RGB'), (WIDE - 6, HIGH - 6))
                sheet.paste(small, (x + (WIDE - small.width) // 2, y + (HIGH - small.height) // 2))
            except (OSError, ValueError):
                log.info('A picture could not be shown to Claude: %s', row['path'])
            text = str(row['number'])
            draw.rectangle((x, y, x + 18 + 24 * len(text), y + 48), fill=(0, 0, 0))
            draw.text((x + 9, y + 1), text, fill=(255, 230, 0), font=font)
        data = io.BytesIO()
        sheet.save(data, 'JPEG', quality=84)
        out.append((f'Pictures {part[0]["number"]} to {part[-1]["number"]}', data.getvalue()))
    return out


def prompt(rows: list[dict], plan: dict) -> str:
    said = '\n'.join(f'{row["number"]}. {"(a second view for) " if row["view"] else ""}says: "{row["say"][:260]}" | asked for: {row["want"][:160] or "-"} | '
                     f'the archive calls it: {row["title"] or "-"}{" (" + row["date"] + ")" if row["date"] else ""}' for row in rows)
    name = str(plan.get('wiki_title') or plan.get('title') or plan.get('topic') or 'the story')
    return f'''These are the real pictures chosen for a video that tells a true story: {name}{", " + str(plan.get("era")) if plan.get("era") else ""}{", " + str(plan.get("region")) if plan.get("region") else ""}.
Each stands on the screen for about five seconds while its sentence is spoken.

<pictures>
{said}
</pictures>

Look at every one next to its sentence. List only those a viewer would stumble over, with a grade:
3 = it spoils the video: something plainly of today in a story of long ago (cars, plastic, tourists, power lines, modern clothes, signs or ships);
    another person, ship, plane, house or place than the sentence means, where a viewer would believe it is the real one; a dead or injured body.
2 = it does not belong: it has nothing to do with what is said or asked for; it shows something before the story has got there; it is mostly
    a caption, a museum's label, a frame, a stamp or a watermark; it cannot be made out at all.
1 = it fits, but plainly.
What is NOT wrong: an old, grey, scratched or plain photo; an engraving or a painting of the time; another one of the same kind (a brig like
hers, a street like that one) where the sentence is general; a landscape without anything of today in it.
wrong: one entry per picture you object to: number, grade, why (at most 12 words, what you see). An empty list is a good answer.'''


def read(answer: dict, rows: list[dict]) -> dict[tuple, tuple]:
    """{(page, line): (grade, why)} for every picture that was looked at; grade 0 where nothing was said against it."""
    by_number, out = {row['number']: row for row in rows}, {(row['page'], row['index']): (0, '') for row in rows}
    for entry in (answer or {}).get('wrong') or []:
        row = by_number.get(entry.get('number')) if isinstance(entry, dict) else None
        if row is None:
            continue
        try:
            grade = min(3, max(0, int(entry.get('grade') or 0)))
        except (TypeError, ValueError):
            continue
        key = (row['page'], row['index'])
        if grade > out[key][0]:
            out[key] = (grade, ' '.join(str(entry.get('why') or '').split())[:120])
    return out


class Memory:
    """The verdicts kept on this PC, by picture and sentence."""

    def __init__(self, path: Path):
        self.path, self.data = Path(path), {}
        try:
            data = json.loads(self.path.read_text(encoding='utf-8')) if self.path.is_file() else {}
            self.data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            log.warning('The kept looks at pictures could not be read', exc_info=True)

    @staticmethod
    def key(row: dict) -> str:
        return hashlib.sha1(f'{row["page"]}|{" ".join(row["say"].split()).casefold()}|{row["want"].casefold()}'.encode()).hexdigest()[:20]

    def split(self, rows: list[dict]) -> tuple[dict, list[dict]]:
        """(the verdicts known already, the rows nobody has looked at)."""
        known = {(row['page'], row['index']): tuple(self.data[self.key(row)]) for row in rows if self.key(row) in self.data}
        return known, [row for row in rows if (row['page'], row['index']) not in known]

    def add(self, rows: list[dict], verdicts: dict) -> None:
        for row in rows:
            if (row['page'], row['index']) in verdicts:
                self.data[self.key(row)] = list(verdicts[(row['page'], row['index'])])
        self.data = dict(list(self.data.items())[-KEEP:])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = self.path.with_suffix('.tmp')
            fresh.write_text(json.dumps(self.data, ensure_ascii=False), encoding='utf-8')
            os.replace(fresh, self.path)
        except OSError:
            log.warning('The looks at pictures could not be kept', exc_info=True)


PAINTED_MOST = 27   # Paintings of one chapter looked at, at most: three sheets.
PAINTED_SCHEMA = {'type': 'object', 'properties': {'wrong': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'number': {'type': 'integer'}, 'why': {'type': 'string'}, 'paint': {'type': 'string'}}}}}}


def painted_prompt(rows: list[dict], plan: dict) -> str:
    said = '\n'.join(f'{row["number"]}. says: "{row["say"][:260]}" | was asked for: {row["want"][:220]}' for row in rows)
    name = str(plan.get('wiki_title') or plan.get('title') or plan.get('topic') or 'the story')
    where = ', '.join(str(plan[key]) for key in ('era', 'region') if plan.get(key))
    return f'''These pictures were painted by a small picture program for a video that tells a true story: {name}{", " + where if where else ""}.
Each stands on the screen for about five seconds while its sentence is spoken, where no real photo exists.

<pictures>
{said}
</pictures>

Look at every one next to its sentence. List only those that would make a viewer say "this is fake" or "that is wrong":
- the wrong kind of thing for its time or its sentence (a steamer for a sailing ship, a jet for a bomber of 1943, a car in 1893);
- something broken that is seen at once: hands or faces that melted, a ship with two bows, a stair into a wall, things that float;
- letters or a page of nonsense writing seen large;
- something that has nothing to do with the sentence, or that shows what happens before the sentence has said it.
What is NOT wrong: dark, misty, plain or painterly pictures; a small oddity one has to look for; a scene that is simpler than what was asked for;
a child, a body or a weapon that was asked for and is not there: those are left out on purpose, and the place is shown empty.
wrong: one entry per picture you object to:
  number;
  why: at most 12 words, what you see;
  paint: what to paint in its place, at most 25 words. One simple thing or one empty place that belongs to the sentence and that such a
    program paints well, named plainly with its time. Never a face, hands, a crowd, writing, a body, a child, or anything the story does not say.
An empty list is a good answer.'''


def read_painted(answer: dict, rows: list[dict]) -> dict[int, dict]:
    """{number: {'why', 'paint'}} for the paintings Claude objects to."""
    known, out = {row['number'] for row in rows}, {}
    for entry in (answer or {}).get('wrong') or []:
        number = entry.get('number') if isinstance(entry, dict) else None
        if isinstance(number, bool) or number not in known:
            continue
        clean = lambda key, most: ' '.join(str(entry.get(key) or '').split())[:most]  # noqa: E731
        out[number] = {'why': clean('why', 120), 'paint': clean('paint', 240)}
    return out


def look_at_painted(engine, plan: dict, rows: list[dict]) -> dict[int, dict]:
    """What is wrong with these paintings ({number, path, say, want}); raises what the engine raises."""
    return read_painted(engine.ask_json(SYSTEM, painted_prompt(rows, plan), PAINTED_SCHEMA, step='painted', effort='medium', max_tokens=5000,
                                        label='Painting check', images=sheets(rows), timeout=120.0, retries=0), rows)


FILM_ACROSS, FILM_DOWN, FILM_WIDE, FILM_HIGH, FILM_MOST = 5, 6, 300, 225, 240   # Thirty shots a sheet, eight sheets at most.
FILM_SCHEMA = {'type': 'object', 'properties': {
    'drop': {'type': 'array', 'items': {'type': 'object', 'properties': {'number': {'type': 'integer'}, 'why': {'type': 'string'}}}},
    'later': {'type': 'array', 'items': {'type': 'object', 'properties': {'film': {'type': 'string'}, 'year': {'type': 'integer'}}}}}}


def unseen_films(folder: Path) -> list[dict]:
    """The films the app fetched for a story that nobody has looked at (oldfilm.OldFilm shows none of them), the newest first."""
    folder, known = Path(folder), set()
    for name in ('review.json', 'looked.json'):
        try:
            known |= set(json.loads((folder / name).read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass
    out = []
    for path in sorted((folder / 'index').glob('*.json'), key=lambda one: -one.stat().st_mtime):
        try:
            film = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if film.get('theme') == 'story' and film.get('shots') and film.get('id') not in known:
            out.append(film)
    return out


def film_prompt(films: list[dict], numbers: dict) -> str:
    listed = '\n'.join(f'- {film["id"]}: "{film.get("title")}", {film.get("year")}, shots {numbers[film["id"]][0]} to {numbers[film["id"]][1]}' for film in films)
    return f'''These sheets show one picture of every shot of some old public-domain films. A history channel wants to use the shots as moving pictures of
the time in videos that tell true, often sad stories, so what is in them must be fit to stand there.

{listed}

drop: the numbers of the shots that must never be used, each with why in a few words:
- a dead or badly injured person or animal, an execution, a fight, a naked person;
- people shown as a curiosity: a staged tribal or colonial show, blackface, a mocking scene;
- a close view of one private person's face, or of a child's;
- a title card, lettering that fills the picture, a brand's name, a flag or a politician in the middle of it, a cartoon, a stage set;
- a picture that is broken, black, blank or cannot be made out.
Everything else stays: plain streets, ships, machines, crowds from a distance, work, landscapes.
later: a film whose cars, clothes or signs show that it was made at least 8 years later than its year says: its name and the likely year.'''


def look_at_films(engine, folder: Path, films: list[dict] | None = None) -> dict:
    """Look at the shots of the films the app fetched alone, and write down which are never to be used (looked.json: only then does the library
    show the rest). Films that do not fit into one request wait for the next story. {film: shots left out}. Raises what the engine raises."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    folder, shots, numbers, taken = Path(folder), [], {}, []
    for film in unseen_films(folder) if films is None else films:
        if len(shots) + len(film['shots']) > FILM_MOST:
            continue
        numbers[film['id']] = (len(shots) + 1, len(shots) + len(film['shots']))
        shots += [(film['id'], place, shot) for place, shot in enumerate(film['shots'])]
        taken.append(film)
    if not taken or engine is None:
        return {}
    try:
        font = ImageFont.truetype('arialbd.ttf', 28)
    except OSError:
        font = ImageFont.load_default()
    sheets_, each = [], FILM_ACROSS * FILM_DOWN
    for at in range(0, len(shots), each):
        part = shots[at:at + each]
        sheet = Image.new('RGB', (FILM_ACROSS * FILM_WIDE, -(-len(part) // FILM_ACROSS) * FILM_HIGH), (70, 70, 70))
        draw = ImageDraw.Draw(sheet)
        for place, (name, number, _) in enumerate(part):
            x, y = place % FILM_ACROSS * FILM_WIDE, place // FILM_ACROSS * FILM_HIGH
            try:
                with Image.open(folder / 'thumbs' / name / f'{number}.jpg') as picture:
                    sheet.paste(ImageOps.contain(picture.convert('RGB'), (FILM_WIDE - 4, FILM_HIGH - 4)), (x + 2, y + 2))
            except (OSError, ValueError):
                log.info('A shot could not be shown to Claude: %s %s', name, number)
            text = str(at + place + 1)
            draw.rectangle((x, y, x + 12 + 17 * len(text), y + 34), fill=(0, 0, 0))
            draw.text((x + 6, y + 1), text, fill=(255, 230, 0), font=font)
        data = io.BytesIO()
        sheet.save(data, 'JPEG', quality=82)
        sheets_.append((f'Shots {at + 1} to {at + len(part)}', data.getvalue()))
    answer = engine.ask_json(SYSTEM, film_prompt(taken, numbers), FILM_SCHEMA, step='look', effort='medium', max_tokens=9000, label='Film check', images=sheets_)
    notes = {film['id']: {'drop': [], 'why': [], 'seen': len(film['shots'])} for film in taken}
    for row in (answer or {}).get('drop') or []:
        number = row.get('number') if isinstance(row, dict) else None
        if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= len(shots):
            name, _, shot = shots[number - 1]
            notes[name]['drop'].append(shot['start'])
            notes[name]['why'].append(' '.join(str(row.get('why') or '').split())[:60])
    for row in (answer or {}).get('later') or []:
        film = next((film for film in taken if isinstance(row, dict) and film['id'] == row.get('film')), None)
        year = row.get('year') if film else None
        if isinstance(year, int) and not isinstance(year, bool) and int(film.get('year') or 9999) < year <= 1998:   # Only ever later: an old film is not made older.
            notes[film['id']]['year'] = year
    path = folder / 'looked.json'
    try:
        before = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    except (OSError, ValueError):
        before = {}
    fresh = path.with_suffix('.tmp')
    fresh.write_text(json.dumps({**before, **notes}, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(fresh, path)
    return {name: len(note['drop']) for name, note in notes.items()}


def out_of(verdicts: dict, grade: int = OUT) -> dict:
    """What the finder is told (plan['looked_out']): 'never' (no sentence of this video gets the picture) and 'pairs' (not this one)."""
    return {'never': sorted({page for (page, _), (bad, _why) in verdicts.items() if bad >= 3}),
            'pairs': sorted([page, index] for (page, index), (bad, _why) in verdicts.items() if bad >= grade)}


def without(found: list, out: dict) -> list:
    """The plan with every picture the look threw out taken from its sentence; a good second view then takes the first one's place."""
    never, pairs, kept = set(out.get('never') or ()), {tuple(pair) for pair in out.get('pairs') or ()}, []
    bad = lambda match, index: page_of(match) in never or (page_of(match), index) in pairs  # noqa: E731
    for index, match in enumerate(found or []):
        if match is None:
            kept.append(None)
            continue
        more = [one for one in getattr(match, 'more', None) or [] if not bad(one, index)]
        if bad(match, index):
            match = more.pop(0) if more else None
            if match is not None:
                match.index = index
        if match is not None:
            match.more = more
        kept.append(match)
    return kept
