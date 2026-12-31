"""Fill the library of real old film (oldfilm.py). Free; run it once, and again whenever more films are wanted:

    .venv/Scripts/python.exe -X utf8 tools/film_library_build.py --films 60 [--minutes 90] [--dry]

catalogue.json (the Internet Archive's own list of three reviewed public-domain collections) and catalogue_early.json (films
from before 1930, most of them the Ford Motor Company's gift to the US National Archives) is ranked by what this
channel's stories need (THEMES), a film at a time is fetched politely (two at a time, a pause between films, stops at the
first refusal), cut into shots, checked and indexed on the processor. A film that is done is never fetched again. Create
assets/film_library/STOP to end it after the film it is on.
"""
from __future__ import annotations

import contextlib
import argparse
import collections
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import archive  # noqa: E402
import fit  # noqa: E402
import kinds  # noqa: E402
import oldfilm  # noqa: E402
from local_runtime import executable  # noqa: E402

FOLDER = oldfilm.FOLDER
AGENT = {'User-Agent': 'history-video-research/1.0'}
MOST_BYTES = 170_000_000
PAUSE, LINES = 4.0, 2  # Seconds between a line's films, and how many are fetched at a time.
KEEP_FREE = 60 * 2 ** 30  # The disk keeps at least this much room.

# What the stories need, as words of a film's title, subjects and description: (films wanted at most, words).
THEMES = {
    'sea': (10, r'\b(?:seas?|ocean|ships?|sailors?|sailing|lighthouses?|fishing|fishermen|harbou?r|coast guard|boats?|voyage|whal\w+|schooners?)\b'),
    'storm': (6, r'\b(?:storms?|hurricanes?|blizzards?|floods?|tornado\w*|gales?|disasters?)\b'),
    'snow': (6, r'\b(?:snow\w*|winter|arctic|antarctic|alaska|ski\w*|mountaineer\w*|glaciers?|sled\w*)\b'),
    'wild': (7, r'\b(?:mountains?|forests?|woods|wilderness|desert|canyon|national parks?|rivers?|lakes?|swamps?|caves?)\b'),
    'police': (9, r'\b(?:police\w*|detectives?|crimes?|criminals?|prisons?|jails?|courts?|trials?|robber\w*|gangsters?|fingerprints?|fbi|sheriffs?)\b'),
    'village': (7, r'\b(?:villages?|small towns?|rural|farm\w*|country life|scotland|england|ireland|wales|norway|europe|peasants?)\b'),
    'street': (8, r'\b(?:streets?|city|cities|downtown|new york|chicago|london|paris|san francisco|slums?|tenements?)\b'),
    'rail': (6, r'\b(?:railroads?|railways?|trains?|locomotives?|stations?|pullman)\b'),
    'air': (6, r'\b(?:aviation|airplanes?|aircraft|airlines?|pilots?|zeppelins?|dirigibles?|hindenburg|airports?|flights?)\b'),
    'home': (7, r'\b(?:houses?|homes?|famil(?:y|ies)|kitchens?|neighbou?rs?|housewi\w+|bedrooms?)\b'),
    'hospital': (6, r'\b(?:hospitals?|doctors?|nurses?|surgeons?|asylums?|mental|psychiatr\w+|epidemics?|tuberculosis)\b'),
    'fire': (5, r'\b(?:fires?|firemen|firefight\w+|explosions?|earthquakes?|rescue\w*)\b'),
    'press': (5, r'\b(?:newspapers?|reporters?|printing|telephones?|telegraph|radio|switchboards?|post office|mail)\b'),
    'work': (5, r'\b(?:min(?:e|es|ers|ing)|factor(?:y|ies)|mills?|lumber\w*|steel|oil fields?|dams?|bridges?)\b'),
    'faith': (4, r'\b(?:church\w*|cemeter\w+|funerals?|graves?|weddings?|religio\w+|monaster\w+)\b'),
    'school': (3, r'\b(?:schools?|college|universit\w+|librar\w+|laborator\w+|scientists?)\b'),
    'road': (4, r'\b(?:highways?|roads?|drivers?|driving|hitch-?hik\w+|motel|automobile accidents?)\b'),
}
NOT_FOR_US = re.compile(
    r"\b(?:cartoons?|animation|animated|puppets?|commercials?|screen ads?|soundies?|strip\w*|burlesque|nudi\w+|sex\w*|erotic|venereal|"
    r"pearl harbor|bombing|akron|kills \d+|air raids?|menstru\w+|birth|nazis?|atrocit\w+|holocaust|concentration camps?|murder mills|eichmann|hitler|beheaded|lynch\w*|minstrel|"
    r"blackface|trailers?|premiere|executions?|circumcis\w+|surgery|surgical|autops\w+|slaughter\w*|butcher\w*|dance|dancing|"
    r"war[- ]crimes?|nuremberg|churchill|roosevelt|f\.?d\.?r|willkie|nixon|kennedy|frigidaire|appliances?|space ship|sea route|"
    r"pathe|castle films|warner|paramount|movietone|march of time|disney|mgm|world'?s fairs?|"
    r"fashions?|etiquette|dating|toothpaste|cooking|slide show|webcast|c-span|hearing|lecture|powerpoint|seminar)\b", re.I)
YEAR = re.compile(r'\b(1[89]\d\d|19\d\d)\b')

GOOD = (*archive.SAFE_LABELS, *archive.SCENE_LABELS, 'a street with old cars', 'people walking on a street', 'a ship at sea',
        'a steam train', 'a farm', 'men at work', 'an old house', 'a policeman in uniform', 'an old aeroplane', 'a road through the country',
        'a crowd of people', 'a person walking away', 'hands holding something', 'a person at a desk', 'an old telephone', 'smoke and fire',
        'a church', 'a kitchen', 'a hospital ward', 'a car driving on a road', 'animals in a field', 'a machine in a factory')
# What the scenery is wanted for. Without these words fog among trees was thrown out as "a blurry picture with nothing in it".
WEATHER = ('fog among trees', 'thick fog over the sea', 'mist over hills', 'falling snow', 'rain falling', 'lightning in a dark sky',
           'the moon behind clouds', 'a dark cloudy sky', 'storm waves breaking on rocks', 'bare branches in the wind')
BAD = {
    'text': ('a title card with written words', 'film credits with text on a plain background', 'a sign with large printed words'),
    'drawn': ('a cartoon drawing', 'an animated cartoon', 'a diagram or a chart', 'a map with lines on it'),
    'face': ("a close-up of a person's face", 'a head and shoulders shot of a person talking to the camera'),
    'blank': ('a blank screen', 'a scratched film leader with a countdown number', 'a blurry picture with nothing in it'),
}
# The unsafe labels were measured on photographs of our time. In old black-and-white film any group of working men scores as
# "an execution" (75 of the 121 shots of a 1938 hurricane film, none of them unsafe), so film is judged against the same
# things said of an old black-and-white picture, and only by the labels that name what is seen: a body, a wound, nudity.
OLD = tuple(f'an old black and white photo of {what}' for what in (
    'men working', 'a crowd of people', 'people standing', 'fallen trees and wreckage', 'a river', 'the sea', 'a street', 'a wrecked house',
    'a train', 'people sitting at a table', 'a doctor with a patient', 'a nurse at a bed', 'a person sleeping in a bed', 'rocks and stones',
    'a field', 'people swimming', 'hands at work', 'a truck and men', 'smoke', 'an animal', 'a ship', 'a dark room', 'a policeman and a man', 'people in the snow', 'a dog sled on the ice', 'snow on the ground', 'a hunter in a fur coat',
    'a fire', 'an old machine'))
UNSAFE = tuple(label for label in archive.UNSAFE_LABELS if 'execution' not in label and 'hanged' not in label)
UNSAFE_FROM, UNSAFE_AHEAD = -6.0, 0.0  # An unsafe label blocks a shot from here on, unless a harmless one fits it better.
AHEAD = 5  # Films of each theme named with --first that come before all the others.
MOST_SECONDS = 480.0  # A download that takes longer than this has stalled: that film is left for another day.
# Scenery (catalogue_scenery.json, --scenery): public-domain footage of our own time of what has no date: sea, storm, fog, forest,
# snow, a graveyard. These labels find what does have one, or a country (oldfilm.allowed).
SCENERY = {
    'modern': ('a car or a truck', 'a paved road with painted lines', 'power lines and pylons', 'a street sign', 'tourists in modern clothes', 'a parking lot',
               'a modern building', 'a motor boat', 'a plastic object', 'a metal guard rail', 'an information sign in a park', 'a paved walkway with a handrail'),
    'built': ('a wooden house', 'a barn', 'a church', 'a stone building', 'a fort', 'a bridge', 'gravestones in a cemetery', 'a fence'),
    'desert': ('a desert with cactus and dry shrubs', 'a red rock canyon', 'palm trees'),
    'nature': ('waves on a shore', 'the open sea', 'a forest', 'fog over hills', 'dark storm clouds', 'the moon and clouds at night', 'rain falling', 'falling snow',
               'a river', 'a mountain', 'a grassy field', 'lightning in the sky', 'bare trees in winter', 'the inside of a cave', 'ice and snow', 'a tree in the wind'),
}
CITY = ('a big city with skyscrapers', 'the skyline of New York', 'a wide view over a big American city')


SPAN = re.compile(r'\b(1[89]\d\d)\s*(?:-|\u2013|\u2014|to)\s*(?:(?:ca?|circa)\b\.?\s*)?(1[89]\d\d)\b', re.I)


def last_year(film: dict, year: int) -> int | None:
    """The last year a film may be from, when its archive gives a span that starts in year ("1918-ca. 1938", "date unknown,
    ca. 1900-1942"), else None. Taking only the first year made a film of the 1930s a film of 1900."""
    about = film.get('description') or ''
    about = ' '.join(map(str, about)) if isinstance(about, list) else str(about)
    ends = [int(last) for start, last in SPAN.findall(f"{film.get('title') or ''} {about[:600]}") if int(start) == int(year)]
    return max(ends) if ends and max(ends) > int(year) else None


def mark_dates(catalogue: list[dict]) -> int:
    """Write last_year into the films indexed before it was read. How many were changed."""
    changed = 0
    for film in catalogue:
        path = FOLDER / 'index' / f"{film.get('identifier')}.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding='utf-8'))
        until = last_year(film, record['year']) if record.get('year') and not record.get('scenery') else None
        if until and record.get('until') != until:
            record['until'] = until
            path.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
            changed += 1
            print(record['id'], record['year'], 'to', until, flush=True)
    return changed


def with_early(catalogue: list[dict], early: list[dict]) -> list[dict]:
    """The reviewed collections and the films from before 1930 as one list. A later film picked by hand in the early list is only
    marked as picked where the reviewed collections have it too (its age does not make it free): ten films of police, newspapers
    and hospitals of the 1940s and 50s were silently left out for their year."""
    picks = {film['identifier'] for film in early if film.get('picked')}
    return [{**film, 'picked': True} if film.get('identifier') in picks else film for film in catalogue] \
        + [film for film in early if str(film.get('year') or '9999')[:4] < '1930']


def wanted(catalogue: list[dict], count: int, first=()) -> list[dict]:
    """The films to fetch, best first, the themes taking turns: those picked by hand, then the themes named in first."""
    lists = collections.defaultdict(list)
    picked = []
    for film in catalogue:
        subject = film.get('subject') or ''
        subject = ', '.join(subject) if isinstance(subject, list) else str(subject)
        about = film.get('description') or ''
        about = ' '.join(about) if isinstance(about, list) else str(about)
        title = str(film.get('title') or '')
        # A film picked by hand is looked at shot by shot before any video may use it: only the plainly unsafe titles stay out.
        if archive.unsafe_words(title) or not film.get('picked') and (NOT_FOR_US.search(f'{title} {subject}') or NOT_FOR_US.search(about[:240])):
            continue
        year = int(film['year']) if str(film.get('year') or '').isdigit() else None
        if year is None:
            found = YEAR.search(f'{title} {film["identifier"]}') or YEAR.search(about[:200])
            year = int(found.group(1)) if found else None
        if year is None or not 1890 <= year <= 1998:
            continue
        if film.get('picked'):
            picked.append({**film, 'year': year, 'theme': 'picked'})
            continue
        minutes = runtime(film.get('runtime'))
        if minutes and not 1.0 <= minutes <= 32:
            continue
        for theme, (_, words) in THEMES.items():
            score = 3 * len(set(re.findall(words, title, re.I))) + 2 * len(set(re.findall(words, subject, re.I))) \
                + 0.5 * min(3, len(re.findall(words, about[:500], re.I)))
            if score >= 2:
                early = 1.5 if year <= 1935 else 0.7 if year <= 1950 else 0.0  # Early film is the scarcest and the most useful.
                lists[theme].append((score + early, {**film, 'year': year, 'theme': theme}))
    chosen, taken = picked, {film['identifier'] for film in picked}
    for rows in lists.values():
        rows.sort(key=lambda row: -row[0])
    turn = 0
    while len(chosen) < count and turn < 400:
        for theme in [*(name for name in THEMES if name in first), *(name for name in THEMES if name not in first and (not first or turn >= AHEAD))]:
            place = turn if not first or theme in first else turn - AHEAD
            if place < min(THEMES[theme][0], len(lists[theme])):
                film = lists[theme][place][1]
                if film['identifier'] not in taken:
                    taken.add(film['identifier'])
                    chosen.append(film)
        turn += 1
    return chosen[:count]


WAR, WARS = re.compile(r'\b(?:wars?|wartime|army|navy|combat|military|defen[cs]e)\b', re.I), ((1914, 1918), (1939, 1945), (1950, 1953))  # No war film in a story of peace.


def same_film(first: str, second: str) -> bool:
    """Two titles of one film: "A Trip Down Market Street Before the Fire (uncompressed HD version)" and "Trip Down Market Street ..., A"."""
    words = [set(re.findall(r'[a-z0-9]{2,}', re.sub(r'\([^)]*\)|\[|\]', ' ', str(title).lower()))) - {'the', 'of', 'an', 'and', 'in'} for title in (first, second)]
    return min(map(len, words)) >= 2 and len(words[0] & words[1]) / len(words[0] | words[1]) >= 0.75


def of_story(catalogue: list[dict], story: dict, count: int, have: dict | None = None) -> list[dict]:
    """The films to fetch for one story ({'year', 'names': its places, 'kinds': the things its scenes are of (kinds.py)}), best first: an
    excursion boat of 1916 for the Eastland, Brazil of 1929 for Fawcett. Only films of its time (oldfilm.suits), and never one that
    merely has a common word in its description. have: {id: title} of
    the films in the library already: no film comes in twice under two names."""
    year = story.get('year')
    names = [re.compile(r'\b' + re.escape(name) + ('' if len(name) > 4 else r'\b'), re.I) for name in story.get('names') or () if len(name) > 2]   # Brazil: Brazilian.
    told = [(kind, kinds.TOLD[kind]) for kind in story.get('kinds') or () if kind in kinds.TOLD]
    rows = []
    for film in catalogue:
        text = {}
        for key in ('title', 'subject', 'description'):
            value = film.get(key) or ''
            text[key] = ' '.join(map(str, value)) if isinstance(value, list) else str(value)
        if NOT_FOR_US.search(f'{text["title"]} {text["subject"]}') or archive.unsafe_words(text['title']) or NOT_FOR_US.search(text['description'][:240]):
            continue
        found = str(film.get('year') or '') if str(film.get('year') or '').isdigit() else (YEAR.search(text['title']) or [''])[0]
        made = int(found) if found else None
        minutes = runtime(film.get('runtime'))
        if made is None or not year or not oldfilm.suits(made, year) or minutes and not 0.5 <= minutes <= 40:
            continue
        place = sum(4 * bool(name.search(text['title'])) + 2 * bool(name.search(text['subject'])) for name in names)
        things = sum(max(3.0 - .1 * turn, 2.0) * bool(words.search(text['title'])) + 1.5 * bool(words.search(text['subject'])) for turn, (_, words) in enumerate(told))
        if place + things < 2 or WAR.search(f'{text["title"]} {text["subject"]}') and not any(low <= year <= high for low, high in WARS):
            continue
        rows.append((place + things - abs(made - max(year, 1900)) / 15, film['identifier'], {**film, 'year': made, 'theme': 'story'}))
    rows.sort(key=lambda row: (-row[0], row[1]))
    out: list[dict] = []
    for _, _, film in rows:
        if len(out) == count:
            break
        others = {**(have or {}), **{one['identifier']: one.get('title') or '' for one in out}}
        if not any(name != film['identifier'] and same_film(film.get('title') or '', title) for name, title in others.items()):
            out.append(film)
    return out


def runtime(text) -> float:
    parts = [int(part) for part in re.findall(r'\d+', str(text or ''))][:3]
    if not parts:
        return 0.0
    return parts[0] + parts[1] / 60 if len(parts) == 2 else parts[0] * 60 + parts[1] + parts[2] / 60 if len(parts) == 3 else parts[0]


def copy_in_time(got, out) -> None:
    """The download, given up when it stalls: one trickling film once held the whole build for an hour."""
    until = time.monotonic() + MOST_SECONDS
    while piece := got.read(1 << 18):
        out.write(piece)
        if time.monotonic() > until:
            raise OSError('the download stalled')


def even_picture(path: Path, out: Path) -> None:
    """Footage of our time as the library keeps it: whole pictures (no interlacing), square pixels, H.264, at most 1080 lines."""
    subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(path), '-an', '-t', '420', '-vf',
                    "yadif=deint=interlaced,scale='trunc(iw*sar/2)*2':ih,setsar=1,scale=-2:'min(1080,ih)'", '-c:v', 'libx264', '-preset', 'veryfast',
                    '-crf', '17', '-g', '30', '-pix_fmt', 'yuv420p', '-f', 'mp4', str(out)], check=True, capture_output=True, timeout=900)


def fetch(film: dict) -> Path | None:
    """The film's 640x480 H.264 file. RuntimeError when the Archive refuses: the whole build stops then."""
    name = film['identifier']
    path = FOLDER / 'films' / f'{name}.mp4'
    if path.is_file():
        return path
    try:
        with urllib.request.urlopen(urllib.request.Request('https://archive.org/metadata/' + urllib.parse.quote(name), headers=AGENT), timeout=30) as got:
            files = json.load(got).get('files') or []
        best = None
        for row in files:
            size, high, wide = (int(row.get(key) or 0) for key in ('size', 'height', 'width'))
            if film.get('theme') == 'scenery':  # The maker's own file, whatever its kind.
                if str(row.get('name', '')).lower().endswith(('.mp4', '.mpg', '.mpeg', '.mov', '.m4v', '.avi')) and high >= 470 and 500_000 < size <= 450_000_000:
                    rank = (min(high, 1080), size)
                    best = max(best, (rank, row['name'], size)) if best else (rank, row['name'], size)
                continue
            if film.get('theme') == 'story' and str(row.get('name', '')).lower().endswith(('.mpg', '.mpeg')) and 400 <= high <= 1080 \
                    and 1_000_000 < size <= MOST_BYTES:   # The Edison films of 1901: their .mp4 has 240 lines, the Archive's own file 480.
                rank = (False, 0, size)
                best = max(best, (rank, row['name'], size)) if best else (rank, row['name'], size)
                continue
            if str(row.get('name', '')).lower().endswith('.mp4') and (400 <= high <= 1080 or high >= 340 and wide >= 600) \
                    and 1_000_000 < size <= MOST_BYTES * (1.6 if film.get('picked') or film.get('theme') == 'story' else 1):
                rank = (row.get('format') == 'h.264', high, size)
                best = max(best, (rank, row['name'], size)) if best else (rank, row['name'], size)
        if best is None:
            return None
        time.sleep(1.0)
        address = f'https://archive.org/download/{urllib.parse.quote(name)}/{urllib.parse.quote(best[1])}'
        part = path.with_suffix('.part')
        with urllib.request.urlopen(urllib.request.Request(address, headers=AGENT), timeout=60) as got, part.open('wb') as out:
            copy_in_time(got, out)
        if part.stat().st_size != best[2]:
            part.unlink(missing_ok=True)
            return None
        if film.get('theme') == 'scenery' or not best[1].lower().endswith('.mp4'):
            even = path.with_suffix('.even')
            even_picture(part, even)
            part.unlink(missing_ok=True)
            part = even
        part.replace(path)
        return path
    except subprocess.SubprocessError:
        path.with_suffix('.part').unlink(missing_ok=True)
        path.with_suffix('.even').unlink(missing_ok=True)
        return None
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429, 503):
            raise RuntimeError(f'The Internet Archive asked us to stop ({exc.code})') from None
        return None
    except (OSError, ValueError):
        with contextlib.suppress(OSError):  # Windows may still hold the file of a broken download: the next build takes it away.
            path.with_suffix('.part').unlink(missing_ok=True)
        return None


def cuts_of(path: Path) -> tuple[list[tuple[int, int]], float]:
    """[(first, last picture)] of the shots, and the pictures a second."""
    probe = cv2.VideoCapture(str(path))
    fps = probe.get(cv2.CAP_PROP_FPS) or 29.97
    probe.release()
    wide, high = 64, 48
    pipe = subprocess.Popen([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(path), '-an', '-vf',
                             f'scale={wide}:{high}:flags=area', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                            stdout=subprocess.PIPE)
    size, before, change = wide * high, None, []
    while len(data := pipe.stdout.read(size)) == size:
        now = np.frombuffer(data, np.uint8).astype(np.int16)
        change.append(0.0 if before is None else float(np.abs(now - before).mean()))
        before = now
    pipe.wait()
    change = np.array(change, np.float32)
    edges = [0]
    for at in range(1, len(change)):
        near = np.concatenate([change[max(0, at - 14):at], change[at + 1:at + 15]])
        if change[at] > 9.0 and change[at] > 3.2 * (np.median(near) + 0.8) and at - edges[-1] > 6:
            edges.append(at)
    edges.append(len(change))
    return [(a, b - 1) for a, b in zip(edges, edges[1:])], fps


def box_of(pictures: list[np.ndarray]) -> list[int]:
    """The film's own picture inside the black edges, a little inside them: [left, top, width, height]."""
    high, wide = pictures[0].shape[:2]
    light = np.percentile(np.stack([picture.max(axis=2) for picture in pictures]), 92, axis=0)
    across, down = np.percentile(light, 70, axis=0) > 26, np.percentile(light, 70, axis=1) > 26
    if across.sum() < wide * 0.5 or down.sum() < high * 0.5:
        return [int(wide * .03), int(high * .03), int(wide * .94), int(high * .94)]
    left, right = int(np.argmax(across)), int(wide - np.argmax(across[::-1]))
    top, bottom = int(np.argmax(down)), int(high - np.argmax(down[::-1]))
    shave_x, shave_y = int((right - left) * 0.025), int((bottom - top) * 0.025)
    return [left + shave_x, top + shave_y, right - left - 2 * shave_x, bottom - top - 2 * shave_y]


def scenery_box(pictures: list[np.ndarray]) -> list[int]:
    """The same for a clip of our own time. A night sky or dark ground is no black edge: an edge is black in every picture, as
    wide on the one side as on the other, and what is left has the shape of a film. Everything else is shown whole."""
    high, wide = pictures[0].shape[:2]
    light = np.max(np.stack([picture.max(axis=2) for picture in pictures]), axis=0)
    across, down = np.percentile(light, 99, axis=0) > 20, np.percentile(light, 99, axis=1) > 20
    side = top = 0
    if across.any() and down.any():
        left, right = int(np.argmax(across)), int(np.argmax(across[::-1]))
        upper, lower = int(np.argmax(down)), int(np.argmax(down[::-1]))
        side = max(left, right) if abs(left - right) <= 0.04 * wide else 0
        top = max(upper, lower) if abs(upper - lower) <= 0.04 * high else 0
    left_over = (wide - 2 * side) / max(1, high - 2 * top)
    cinema = not side and top and abs(upper - lower) <= 0.012 * high and 1.8 <= left_over <= 2.45  # A wide film has two equal bars.
    if (side or top) and not cinema and not any(abs(left_over - shape) < 0.08 for shape in (4 / 3, 1.5, 16 / 9)):
        side = top = 0
    side, top = side + int((wide - 2 * side) * 0.02), top + int((high - 2 * top) * 0.02)
    return [side, top, wide - 2 * side, high - 2 * top]


def levels_of(pictures: list[np.ndarray]) -> list[int]:
    """The darkest and the lightest grey the film really uses: an old scan is often a grey haze between 30 and 200."""
    grey = np.concatenate([cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)[::4, ::4].ravel() for picture in pictures])
    low, high = np.percentile(grey, [1.5, 99.3])
    return [int(min(low, 60)), int(max(high, 150))]


def face_in(pictures) -> bool:
    """A face a viewer can look at in one of these pictures (BGR). The words 'a close-up of a person's face' let through four
    fishermen at a rail and a shipyard crowd, and such a shot stood in a told story as "McCormack and his men": strangers with
    the names of the story's people. The face finder of the thumbnails sees them (imagegen.clear_face)."""
    from PIL import Image
    import imagegen
    return any(imagegen.clear_face(Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))) for picture in pictures)


def mark_faces() -> int:
    """The films that were indexed before faces were looked for: their shots are looked at once, by their kept picture."""
    marked = 0
    for path in sorted((FOLDER / 'index').glob('*.json')):
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if record.get('faces_seen') or not record.get('shots'):
            continue
        for number, shot in enumerate(record['shots']):
            picture = cv2.imread(str(FOLDER / 'thumbs' / record['id'] / f'{number}.jpg'))
            if picture is not None and face_in([picture]):
                shot['face'] = True
                marked += 1
        record['faces_seen'] = True
        part = path.with_suffix('.part')
        part.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
        part.replace(path)
    return marked


def one_tint(frames: list) -> bool:
    """A black and white film printed on tinted stock (yellow for a day, blue for a night) has one single colour in every picture: it is
    shown in grey like the others. Measured: 0.999 for the tinted film of 1928, 0.94 and less for every real colour film of the library."""
    like = []
    for frame in frames:
        hue, much, light = (part.astype(np.float32) for part in cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)))
        seen = (much > 40) & (light > 40)
        if seen.mean() >= 0.15:
            like.append(abs((much[seen] * np.exp(1j * hue[seen] * np.pi / 90)).sum() / much[seen].sum()))
    return len(like) >= 3 and float(np.median(like)) >= 0.985


def index_film(film: dict, path: Path, seen, words: dict) -> dict:
    """Cut, look at, sort and save one film. Returns the counts."""
    name = film['identifier']
    shots, fps = cuts_of(path)
    pad = oldfilm.EDGE * fps
    shots = [(a, b) for a, b in shots if (b - a) / fps >= oldfilm.SHORTEST]
    # A very long take is several offers: one every 14 seconds.
    pieces = []
    for a, b in shots:
        step = int(14 * fps)
        pieces += [(at, min(b, at + step)) for at in range(a, b, step) if min(b, at + step) - at >= oldfilm.SHORTEST * fps]
    need = {}
    for number, (a, b) in enumerate(pieces):
        for turn, share in enumerate((0.0, 0.5, 1.0)):
            need.setdefault(int(round(a + pad + share * (b - a - 2 * pad))), []).append((number, turn))
    grabbed: dict[int, dict] = collections.defaultdict(dict)
    video, at, last = cv2.VideoCapture(str(path)), 0, max(need, default=-1)
    while at <= last and video.grab():
        if at in need:
            fine, picture = video.retrieve()
            if fine:
                for number, turn in need[at]:
                    grabbed[number][turn] = picture
        at += 1
    video.release()
    whole = [number for number in range(len(pieces)) if len(grabbed[number]) == 3]
    counts = collections.Counter(shots=len(pieces))
    if not whole:
        return counts
    vectors = seen.picture_vectors([grabbed[number][turn] for number in whole for turn in range(3)]).numpy().reshape(len(whole), 3, -1)
    table = {key: vectors @ rows.T * seen.scale + seen.bias for key, rows in words.items()}
    keep, rows = [], []
    for row, number in enumerate(whole):
        frames = [grabbed[number][turn] for turn in range(3)]
        light = [float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) for frame in frames]
        good, nature = table['good'][row].max(axis=1), film.get('theme') == 'scenery'
        why = ''
        if nature:
            good = np.maximum(good, table['weather'][row].max(axis=1))
        if min(light) < (9 if nature else 16) or max(light) > 236:  # A night sky is dark, and wanted.
            why = 'dark'
        elif float(vectors[row][0] @ vectors[row][2]) < 0.80:
            why = 'changes'  # A dissolve inside it, or a fast pan: not one picture.
        else:
            for key in BAD:
                # A sign or "The End" over a landscape: the landscape is seen first, so the words count sooner.
                margin = -1.0 if key == 'face' else -3.5 if key == 'text' and nature else 0.0
                if (table[key][row].max(axis=1) > good + margin).sum() >= (1 if key == 'text' else 2):
                    why = key
                    break
        if not why:
            worst, best = table['unsafe'][row].max(axis=1), np.maximum(good, table['old'][row].max(axis=1))
            if ((worst >= UNSAFE_FROM) & (worst > best + UNSAFE_AHEAD)).any():
                why = 'unsafe'
        counts[why or 'kept'] += 1
        if why:
            continue
        a, b = pieces[number]
        mean = vectors[row].mean(axis=0)
        saturation = float(np.mean([cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean() for frame in frames]))
        people = bool((table['people'][row].max(axis=1) > table['nobody'][row].max(axis=1)).any())
        rows.append({'start': round(a / fps, 3), 'end': round(b / fps, 3), 'light': round(float(np.mean(light)), 1),
                     'colour': saturation > 38, 'people': people, **({'face': True} if face_in(frames) else {}),
                     **({key: bool((table[key][row].max(axis=1) > table['nature'][row].max(axis=1)).any()) for key in ('modern', 'built', 'desert')}
                        if film.get('theme') == 'scenery' else {}),
                     'city': bool(table['city'][row].max() > max(good.max() - 0.5, -6.0))})
        keep.append((mean / np.linalg.norm(mean), frames[1]))
    (FOLDER / 'index').mkdir(exist_ok=True)
    if len(rows) < (1 if film.get('theme') == 'scenery' else 3):
        path.unlink(missing_ok=True)  # Nothing in it for us: only its verdict stays, so it is not fetched again.
        rows, keep = [], []
    thumbs = FOLDER / 'thumbs' / name
    if rows:
        thumbs.mkdir(parents=True, exist_ok=True)
        for number, (_, picture) in enumerate(keep):
            size = (480, 360) if film.get('theme') != 'scenery' else (480, int(480 * picture.shape[0] / picture.shape[1]))
            cv2.imwrite(str(thumbs / f'{number}.jpg'), cv2.resize(picture, size, interpolation=cv2.INTER_AREA), [1, 82])
        np.savez_compressed(FOLDER / 'index' / f'{name}.npz', vectors=np.stack([vector for vector, _ in keep]).astype(np.float16))
    collection = film.get('collection') or []
    collection = collection if isinstance(collection, list) else [collection]
    record = {'id': name, 'title': str(film.get('title') or name).strip(' []')[:140], 'year': film['year'], 'theme': film.get('theme'),
              'file': f'films/{name}.mp4', 'page': f'https://archive.org/details/{name}', 'licence': 'Public domain',
              'licence_url': film.get('licenseurl') or '', 'fps': round(fps, 3),
              'from': 'Ford Motor Company film, US National Archives' if name.startswith('fc-fc-') else 'Early film' if film.get('theme') == 'picked' and 'prelinger' not in collection
                      else 'Universal Newsreels' if 'universal_newsreels' in collection else 'Prelinger Archives' if 'prelinger' in collection
                      else 'US government film',
              'levels': levels_of([grabbed[number][1] for number in whole[::max(1, len(whole) // 40)]]),
              'mono': bool(np.median([cv2.cvtColor(grabbed[number][1], cv2.COLOR_BGR2HSV)[..., 1].mean() for number in whole]) < 45)
                      or one_tint([grabbed[number][1] for number in whole[::max(1, len(whole) // 20)]]),
              'box': (scenery_box if film.get('theme') == 'scenery' else box_of)([grabbed[number][1] for number in whole[::max(1, len(whole) // 24)]]), 'counts': dict(counts), 'shots': rows,
              'faces_seen': True, 'until': last_year(film, film['year']),
              'look': True}   # No video uses it until somebody has looked at every shot (review.json): a slide show with claims in it came as a film of 1915.
    if film.get('theme') == 'scenery':  # No date and no story of its own: it is only what it shows. Its pixels are square.
        record.update(scenery=True, look=False, year=None, until=None, speed=1.0, shape=round(record['box'][2] / max(1, record['box'][3]), 4), mono=False,
                      **{'from': film.get('creator') or 'Public-domain footage'})
    (FOLDER / 'index' / f'{name}.json').write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
    return counts


def keep_by_hand(name: str, spans: list[str]) -> int:
    """Adds shots a person has looked at to a film that is here, by their start and end in seconds ("344.4-347.4"). The checks drop some of the best:
    men stepping out of a plane's door against the light were "dark", parachutes opening under it were "a blank screen"."""
    at = FOLDER / 'index' / f'{name}.json'
    record = json.loads(at.read_text(encoding='utf-8'))
    path, store = FOLDER / record['file'], at.with_suffix('.npz')
    vectors = list(np.load(store)['vectors'])
    seen, video, added = fit.Matcher(device='cpu'), cv2.VideoCapture(str(path)), 0
    people = seen.text_vectors(list(archive.PERSON_LABELS)).numpy()
    nobody = seen.text_vectors(list(archive.NO_PERSON_LABELS)).numpy()
    for span in spans:
        start, end = map(float, span.split('-'))
        if any(abs(shot['start'] - start) < 0.2 for shot in record['shots']):
            continue
        frames = []
        for share in (0.0, 0.5, 1.0):
            video.set(cv2.CAP_PROP_POS_MSEC, 1000 * (start + oldfilm.EDGE + share * (end - start - 2 * oldfilm.EDGE)))
            fine, picture = video.read()
            if fine:
                frames.append(picture)
        if len(frames) < 3:
            continue
        looks = seen.picture_vectors(frames).numpy()
        mean = looks.mean(axis=0)
        light = [float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) for frame in frames]
        saturation = float(np.mean([cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean() for frame in frames]))
        cv2.imwrite(str(FOLDER / 'thumbs' / name / f"{len(record['shots'])}.jpg"), cv2.resize(frames[1], (480, 360), interpolation=cv2.INTER_AREA), [1, 82])
        record['shots'].append({'start': start, 'end': end, 'light': round(float(np.mean(light)), 1), 'colour': saturation > 38,
                                'people': bool(((looks @ people.T).max(axis=1) > (looks @ nobody.T).max(axis=1)).any()), 'city': False, 'by_hand': True})
        vectors.append((mean / np.linalg.norm(mean)).astype(np.float16))
        added += 1
    video.release()
    np.savez_compressed(store, vectors=np.stack(vectors).astype(np.float16))
    at.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
    return added


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument('--films', type=int, default=60)
    ask.add_argument('--minutes', type=float, default=90)
    ask.add_argument('--only', default='', help='one theme')
    ask.add_argument('--first', default='', help='themes that come before the others, with commas')
    ask.add_argument('--scenery', action='store_true', help='the footage of our own time in catalogue_scenery.json instead of old films')
    ask.add_argument('--again', action='store_true')
    ask.add_argument('--faces', action='store_true', help='only look for faces in the films that are here, and fetch nothing')
    ask.add_argument('--dates', action='store_true', help='only read again how late the films that are here may be from')
    ask.add_argument('--story', default='', help='a file that says what one story needs (autopilot writes it): its films, and no others')
    ask.add_argument('--dry', action='store_true')
    ask.add_argument('--keep', nargs='+', default=[], metavar='FILM START-END', help='add shots a person looked at to a film that is here')
    given = ask.parse_args()
    if given.keep:
        print(keep_by_hand(given.keep[0], given.keep[1:]), 'shots added', flush=True)
        return
    if given.faces:
        print(mark_faces(), 'shots with a face marked', flush=True)
        return
    catalogue = json.loads((FOLDER / 'catalogue.json').read_text(encoding='utf-8'))
    early = FOLDER / 'catalogue_early.json'  # Films from before 1930: public domain in the United States by their age.
    if early.is_file():
        catalogue = with_early(catalogue, json.loads(early.read_text(encoding='utf-8')))
    if given.dates:
        print(mark_dates(catalogue), 'films with a later last year', flush=True)
        return
    chosen = wanted(catalogue, given.films, tuple(given.first.split(',')) if given.first else ())
    if given.story:
        have = {}
        for path in (FOLDER / 'index').glob('*.json'):
            with contextlib.suppress(OSError, ValueError):
                film = json.loads(path.read_text(encoding='utf-8'))
                have[film['id']] = str(film.get('title') or '')
        chosen = of_story(catalogue, json.loads(Path(given.story).read_text(encoding='utf-8')), given.films, have)
    if given.scenery:
        chosen = [{**film, 'theme': 'scenery', 'year': 2010} for film in json.loads((FOLDER / 'catalogue_scenery.json').read_text(encoding='utf-8'))][:given.films]
    if given.only:
        chosen = [film for film in chosen if film['theme'] == given.only]
    if given.dry:
        for film in chosen:
            print(film['theme'].ljust(9), film['year'], str(film.get('runtime') or '-').ljust(9), film['title'][:78])
        return
    for name in ('films', 'index', 'thumbs'):
        (FOLDER / name).mkdir(parents=True, exist_ok=True)
    stop, until = FOLDER / 'STOP', time.time() + given.minutes * 60
    if not given.story:   # A stop meant for the big build is not taken away by a story's few films.
        stop.unlink(missing_ok=True)
    done_before = lambda film: (FOLDER / 'index' / f"{film['identifier']}.json").is_file()  # noqa: E731
    todo = [film for film in chosen if not done_before(film)]
    if given.again:  # Look again at the films that are here (after a change of the checks); fetch nothing.
        todo = [film for film in chosen if (FOLDER / 'films' / f"{film['identifier']}.mp4").is_file()]
    print(f'{len(chosen)} films wanted, {len(chosen) - len(todo)} done before', flush=True)
    seen = fit.Matcher(device='cpu')  # The graphics card belongs to the painter, the voice and the music.
    words = {'good': GOOD, 'weather': WEATHER, **BAD, **SCENERY, 'city': CITY, 'unsafe': UNSAFE, 'old': OLD,
             'people': archive.PERSON_LABELS, 'nobody': archive.NO_PERSON_LABELS}
    words = {key: seen.text_vectors(list(texts)).numpy() for key, texts in words.items()}
    ready, refused = queue.Queue(maxsize=3), []

    waiting, turn = list(todo), threading.Lock()

    def bring():
        try:
            bring_all()
        finally:  # A line that dies must still say so: the build once waited for it without end.
            ready.put(None)

    def bring_all():
        while not refused and not stop.exists() and time.time() < until and shutil.disk_usage(FOLDER).free > KEEP_FREE:
            with turn:
                if not waiting:
                    break
                film = waiting.pop(0)
            started = time.time()
            try:
                path = fetch(film)
            except RuntimeError as exc:
                refused.append(str(exc))
                break
            ready.put((film, path, time.time() - started))
            time.sleep(PAUSE if not given.again else 0)

    for _ in range(LINES):
        threading.Thread(target=bring, daemon=True).start()
    ended = 0
    done, total = 0, collections.Counter()
    while ended < LINES:
        row = ready.get()
        if row is None:
            ended += 1
            continue
        film, path, took = row
        if path is None:
            print(f"--    {film['identifier']}: no usable file", flush=True)
            continue
        started = time.time()
        try:
            counts = index_film(film, path, seen, words)
        except Exception as exc:  # noqa: BLE001 - one broken film must not end the build
            print(f"--    {film['identifier']}: {type(exc).__name__}: {exc}", flush=True)
            continue
        done += 1
        total.update(counts)
        print(f"{done:3} {film['theme']:9} {film['year']} {film['title'][:46]:46} fetch {took:4.0f}s look {time.time() - started:4.0f}s "
              f"{dict(counts)}", flush=True)
    print('finished', dict(total), *refused, flush=True)


if __name__ == '__main__':
    main()
