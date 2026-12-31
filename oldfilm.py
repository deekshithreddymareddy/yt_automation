"""Real old film for the stories: a library of public-domain films on this computer, searchable shot by shot.

The stock libraries hold today's footage. A story of 1900 or 1959 needs film of its own time: the sea, ships, villages,
police, trains, snow, rooms, streets as they really looked. tools/film_library_build.py fetches such films once from two
reviewed public-domain collections of the Internet Archive (the Prelinger Archives and the Universal Newsreels, plus US
government films), cuts them into shots, drops title cards, cartoons, faces in close-up and anything unsafe, and keeps
what each shot shows as a SigLIP vector. OldFilm searches those vectors on this computer: no website can refuse a search,
and it costs nothing.

The library's own files are small and smeared, good for looking, not for showing. For a shot a video really uses, download
fetches just its few seconds of the Archive's original scan (about 3 MB, 20 seconds) and finds the same first picture in it;
when the Archive does not answer, the small file stands in.

OldFilm has the interface of footage.Pexels (search, thumbnail, download), so a footage.FootageMix can hold it and every
check of mixer.pick_stock (does it show what is said, does it look like its time, nothing modern) applies to it too.

Beside the old films stands the scenery (tools/film_library_build.py --scenery): public-domain footage of our own time of
what has no date, given away by the people who filmed it (C. E. Price; the US National Park Service): sea, storm, fog,
forest, snow, an old graveyard. A shot of it with people, a road or anything modern is offered to no story of the past, and
one with houses, graves or a desert only to American stories (allowed).

The rule about time (suits): a shot is offered only to a story whose year its film is near. for_story(library, plan) tells
the library the year; without a year it offers nothing, so a video about today never shows a film of 1935.
Film is atmosphere, not evidence: the page and the credits say it is archive film of its own year, never that it shows the
people of the story. That is why faces in close-up are left out.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from local_runtime import ROOT, executable

log = logging.getLogger('oldfilm')

FOLDER = ROOT / 'assets' / 'film_library'
SOURCE = 'oldfilm'
WIDE, HIGH, FPS = 1920, 1080, 30
EDGE = 0.12  # Seconds left out at both ends of a shot: a cut found one frame late must not flash.
SHORTEST = 2.6  # Seconds a shot must last to be kept.
SLOW = 0.75  # Old film runs at this speed: calmer, nearer to how the time felt, and a shot carries a whole sentence.
BONUS = 1.5  # Logits real film of the time gets over a modern stock clip of the same thing.
PATIENCE = 420.0  # Seconds one video may spend fetching original scans; after that the small files stand in.
LOOK_UP = 0.36  # Where the 16:9 window sits in a 4:3 picture (0 the top, 1 the bottom): heads are in the upper half.
AGENT = 'history-video-research/1.0'
AROUND = 1.4  # Seconds fetched before and after a shot: a jump into the original lands up to half a second off.
ALIKE = 9.0  # Mean difference (0-255) up to which two pictures of 64x48 are the same moment of the film.
OLDEST_STORY = 1870  # Film of 1900 can stand for a story of thirty years before, not for the plague of 1518.
EUROPE = re.compile(r'Lumi.re|Nederland|La Ciotat', re.I)  # The library's films from Europe; all the others are American.
# A film about one famous place: its canyon is no Scottish cliff.
LANDMARK = re.compile(r'\b(?:canyon|national park|mount(?:ain)?s?|niagara|yellowstone|yosemite|(?:boulder|hoover|grand coulee) dam|death valley|'
                      r'desert|alaska\w*|eskimos?|everglades|cyprus|florida|jamaica|bahamas|hawaii\w*|mississippi|southwest)\b', re.I)
SAME_CLIP = 0.985  # Scenery of two files this alike is one clip under two names, or looks like it: one of them in a video.
SAME_SCENE = 0.92  # Two neighbouring shots this alike (cosine of their vectors) are pieces of one take; other scenes stay under 0.90.
SUBJECT_SHOTS = 8  # A film of the story's own machine or place ('only') may offer this many: two a search left 40 good shots of a B-24 unseen.
REEL_SCENES, REEL_SHOTS = 25, 6  # A reel of many short films (picked by hand) may offer this many shots to one search.
CREDIT = 'Archive film: {names} (public domain), via the Internet Archive'  # The collections this video really used.
SCENERY_CREDIT = 'Landscape and weather footage: {names} (public domain), via the Internet Archive.'
SCENERY_BONUS = 0.5  # Logits real footage of nature gets over a stock clip: it was filmed by one person in one place, not for sale.
MODERN_FROM = 1995  # From this year on a road or a car in a landscape is no mistake.
BUILT_FROM = 1850  # A wooden church or a barn of Virginia stands for no older story,
AMERICA = re.compile(r"\b(?:u\.?s\.?a?\.?|united states|america\w*|new york|los angeles|chicago|san francisco|boston|philadelphia|new orleans|"
                     r"detroit|new england|alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|hawaii|idaho|illinois|"
                     r"indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|mississippi|missouri|montana|nebraska|"
                     r"nevada|new hampshire|new jersey|new mexico|north carolina|north dakota|ohio|oklahoma|oregon|pennsylvania|rhode island|"
                     r"south carolina|south dakota|tennessee|texas|utah|vermont|virginia|washington|wisconsin|wyoming)\b", re.I)


def ready(folder: Path = FOLDER) -> bool:
    """True when at least one film is in the library."""
    return any((Path(folder) / 'index').glob('*.npz'))


def suits(film_year: int | None, story_year: int | None) -> bool:
    """May a film of film_year stand in a story of story_year? Old stories take the earliest film there is (hardly any was
    shot before 1900, and a coast or a cottage of 1930 looks like one of 1900); later ones only film of about their time."""
    if not film_year or not story_year:
        return False
    if story_year < OLDEST_STORY:
        return False
    if story_year <= 1925:
        return 1890 <= film_year <= max(1942, story_year + 25)
    if story_year <= 1975:
        return story_year - 28 <= film_year <= story_year + 14
    return abs(film_year - story_year) <= 12


def of_the_time(story_year: int | None, folder: Path = FOLDER) -> int:
    """How many shots of the library a story of this year could use (scenery of our own time and films about one named thing not
    counted). A help to choose a story with: the search itself decides what is shown."""
    if not story_year or not ready(folder):
        return 0
    try:
        seen = json.loads((folder / 'review.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        seen = {}
    count = 0
    for path in (folder / 'index').glob('*.json'):
        try:
            film = json.loads(path.read_text(encoding='utf-8'))
            note = seen.get(film['id']) or {}
            if film.get('scenery') or note.get('only') or (film.get('look') or film.get('theme') in ('story', 'picked')) and not note:
                continue
            if suits(note.get('year') or film.get('year'), story_year):
                count += max(0, len(film.get('shots') or ()) - len(note.get('drop') or ()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return count


def dressed_right(film_year: int, story_year: int) -> bool:
    """May people of film_year stand in a story of story_year? A sea has no date, clothes and haircuts have: a woman of 1941
    in a kitchen of 1900 is simply wrong."""
    return film_year <= max(1922, story_year + 20) if story_year <= 1925 else abs(film_year - story_year) <= 12


LEAD_DATE = re.compile(r'^\W*(?:(?:in |on )?(?:[A-Z][a-z]+ )?\d{4}s?|[A-Z][a-z]+ \d{4}),\s*')  # As mixer.undated.


A_PLANE = re.compile(r'plane|bomber|aircraft', re.I)
# A line's picture that is of the plane itself, seen from outside: not its cockpit, a man's watch in it, its wreck or a field full of parked ones.
SEES_A_PLANE = re.compile(r"\b(?:(?:air)?planes?|aeroplanes?|aircraft|bombers?|b-?\d\d\w?|liberators?|airliners?)\b", re.I)
INSIDE_A_PLANE = re.compile(r"\b(?:inside|cockpits?|cabins?|panels?|gauges?|dials?|seats?|headsets?|wrists?|hands?|wreck\w*|crash\w*|broken|burn\w*|parked|hangars?|"
                            r"antennas?|flares?|crew(?:men|man)?|airm[ae]n|pilots?|parachut\w*|radio|window|nose art|painted)\b", re.I)
PLANE_LOOKS = ('a photo of an airplane flying in the sky', 'a photo of an airplane on a runway', 'a photo of an airplane parked on the ground',
               'a close photo of an airplane engine and propeller', 'a photo of one single airplane', 'a photo of several airplanes flying in formation',
               'a photo of smoke and fire')
PLANE_SURE, PLANE_SEEN = 1.5, -6.5  # One look must lead the others by this much, and be seen at all.
LIKE_KIND, LIKE_SAME, LIKE_NOBODY = 1.5, -4.5, -5.0  # A ship -3.5 and a carriage -3.8 as their kind, a flooded tram for a street -7.6, stones for mules -10.
LIKE_SECONDS, LIKE_FLOOR, LIKE_LESS = 3.0, -4.0, 0.3  # What a shot needs to stand in for a photo of the same kind of thing (like).
SMOKE_SEEN = -6.0  # A bomber over burning oil tanks -5.1, over clouds at most -9.
ALONE = re.compile(r"\b(?:alone|by itself|lone|single|just (?:the |that )?one|just \w+(?:'s|\u2019s) plane|no formation)\b", re.I)
BURNING = re.compile(r'\b(?:smok\w+|fires?|burn\w*|flames?|bombs|bombing|explo\w+)\b', re.I)

# The same for a ship: not its deck, its wheel, its wreck, a boat of its own, or a crowd that watches it.
SHIP_SEEN = -6.5  # Real steamers -1.9 to -6.6 as 'a ship' and always more ship than sea; bare waves -5.3 to -10 and more sea than ship.
SEES_A_SHIP = re.compile(r"\b(?:steam ?ships?|steamers?|liners?|ships?|vessels?|schooners?|brigantines?|barques?|freighters?|trawlers?)\b", re.I)
ABOARD_A_SHIP = re.compile(r"\b(?:inside|aboard|on board|decks?|cabins?|holds?|wheel ?houses?|wheels?|helms\w*|bridge|engine ?rooms?|boilers?|bunks?|lifeboats?|life ?belts?|rowing|"
                           r"bells?|log ?books?|figureheads?|lanterns?|hands?|wreck\w*|sink\w*|sank|sunk\w*|underwater|seabed|burn\w*|model|paintings?|port ?holes?|ship'?s)\b", re.I)


def has_face(thumb) -> bool:
    """A face in a shot's preview: the catalogue's own marks missed a man at his desk."""
    import cv2  # noqa: PLC0415
    import thumbs  # noqa: PLC0415
    picture = cv2.imdecode(np.fromfile(str(thumb), np.uint8), cv2.IMREAD_COLOR)
    return picture is not None and bool(thumbs.faces(cv2.resize(picture, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 0.7))


def plane_where(row) -> str:
    """'air', 'ground' or 'engine', from a picture's logits for PLANE_LOOKS; '' when it is not sure."""
    seen = {'air': float(row[0]), 'ground': max(float(row[1]), float(row[2])), 'engine': float(row[3])}
    first, second = sorted(seen, key=lambda name: -seen[name])[:2]
    return first if seen[first] >= PLANE_SEEN and seen[first] - seen[second] >= PLANE_SURE else ''


class OldFilm:
    """The library as a footage source. Thread-safe."""

    source, label, scarce = SOURCE, 'Public-domain film archive', False

    def __init__(self, cache_dir: Path, *, folder: Path = FOLDER, matcher=None, year: int | None = None, region: str = '',
                 per_page: int = 16):
        self.folder, self.cache_dir, self.per_page = Path(folder), Path(cache_dir), per_page
        self.year, self.region, self._matcher = year, region, matcher
        self.names: tuple[str, ...] = ()   # The proper words of the story's own name (for_story): a film that is about this very story.
        self.lock = threading.Lock()
        self.films: dict[str, dict] = {}
        self.shots: list[tuple[str, int]] = []
        self.vectors = np.zeros((0, 1), np.float32)
        self.same: dict[tuple[str, int], tuple[str, int]] = {}  # A scene of the scenery -> the scene of another file it repeats.
        self.searches: dict[tuple, list[dict]] = {}
        self.looks: dict[str, np.ndarray] = {}   # A preview -> what its plane does (PLANE_LOOKS).
        self.line = threading.Semaphore(2)  # Two requests at a time to the Archive, never more.
        self.refused, self.loaded, self.spent = False, False, 0.0

    def load(self) -> None:
        """Read the index, once, when it is first needed (the web page makes a library only to see that there is one)."""
        with self.lock:
            if not self.loaded:
                self._load()
                self.loaded = True

    def _load(self) -> None:
        parts = []
        try:  # What a person saw in these films: wrong years, shots that must not be used.
            seen = json.loads((self.folder / 'review.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            seen = {}
        try:  # What the app itself saw in the films it fetched for a story (youtuber/lookover.look_at_films).
            looked = json.loads((self.folder / 'looked.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            looked = {}
        for path in sorted((self.folder / 'index').glob('*.json')):
            try:
                film = json.loads(path.read_text(encoding='utf-8'))
                if not film.get('shots'):
                    continue  # Looked at, and nothing in it for us.
                if (film.get('look') or film.get('theme') in ('story', 'picked')) and film['id'] not in seen and film['id'] not in looked:
                    continue  # Fetched alone, and nobody has looked at it yet (a whale's slaughter came with the ships): none of it is shown.
                vectors = np.load(path.with_suffix('.npz'))['vectors'].astype(np.float32)
                if len(vectors) != len(film['shots']) or not len(vectors) or not (self.folder / film['file']).is_file():
                    continue
            except (OSError, ValueError, KeyError):
                log.warning('The film %s could not be read', path.stem, exc_info=True)
                continue
            # A long take was cut into pieces, and they look the same: one scene is one clip, so a video never shows it twice.
            tall = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
            scenes = [0]
            for number, like in enumerate((tall[1:] * tall[:-1]).sum(axis=1), 1):
                scenes.append(scenes[-1] if like >= SAME_SCENE else number)
            note, own = seen.get(film['id']) or {}, looked.get(film['id']) or {}
            if own:
                note = {**own, **note, 'drop': [*(own.get('drop') or ()), *(note.get('drop') or ())]}
            # Waves look the same to the picture model and are not: a person says where a new scene begins ('scenes', one number a shot).
            film['scenes'] = note['scenes'] if len(note.get('scenes') or ()) == len(vectors) else scenes
            span = 0 if note.get('year') else int(film.get('until') or 0)  # The archive itself is not sure: "1918 to ca. 1938".
            film['year'] = note.get('year') or film.get('year')
            film['only'] = note.get('only') or ''  # A film about one thing (a flood, a shipyard): only for the sentences that name it.
            film['act'], film['order'] = note.get('act') or '', note.get('order') or []   # What is done in it, and its shots in the order to show them (acts).
            if note.get('mono'):   # A black and white film on tinted stock (yellow for a day, blue for a night): shown in grey like the rest.
                film['mono'] = True
                for shot in film['shots']:
                    shot['colour'] = False
            for shot in film['shots']:
                for at, marks in (note.get('fix') or {}).items():  # What the picture model saw wrongly.
                    if at == 'all' or abs(shot['start'] - float(at)) < 0.2:
                        shot.update(marks)
            if film.get('scenery'):  # It has no date: nothing about its year is asked.
                film['until'] = None
                for shot in film['shots']:
                    shot['off'] = any(abs(shot['start'] - at) < 0.2 for at in note.get('drop') or ())
                self.films[film['id']] = film
                self.shots += [(film['id'], number) for number in range(len(vectors))]
                parts.append(vectors)
                continue
            for shot in film['shots']:
                shot['off'] = any(abs(shot['start'] - at) < 0.2 for at in note.get('drop') or ()) or bool(note.get('places_only') and shot.get('people'))
            film['until'] = film['year'] + 9 if film['year'] and film['year'] % 10 == 0 and not note.get('year') \
                and film.get('from') == 'Prelinger Archives' else film['year']
            if film['year'] and span > film['year']:
                film['until'], film['span'] = max(span, film['until']), f"{film['year']} to {span}"
            self.films[film['id']] = film
            self.shots += [(film['id'], number) for number in range(len(vectors))]
            parts.append(vectors)
        if parts:
            self.vectors = np.concatenate(parts)
            self._find_same()

    def _find_same(self) -> None:
        """The scenery has the same clip under several names, cut a little differently: a video shows only one of them."""
        rows = [index for index, (name, _) in enumerate(self.shots) if self.films[name].get('scenery')]
        if not rows:
            return
        tall = self.vectors[rows] / np.maximum(np.linalg.norm(self.vectors[rows], axis=1, keepdims=True), 1e-6)
        first: list[int] = []
        for place, index in enumerate(rows):
            name, number = self.shots[index]
            scene = (name, self.films[name]['scenes'][number])
            if scene in self.same:
                continue
            like = next((other for other in first if self.shots[rows[other]][0] != name and float(tall[other] @ tall[place]) >= SAME_CLIP), None)
            if like is None:
                first.append(place)
                self.same[scene] = scene
            else:
                twin, turn = self.shots[rows[like]]
                self.same[scene] = self.same[(twin, self.films[twin]['scenes'][turn])]

    def scene_of(self, name: str, number: int) -> tuple[str, int]:
        scene = (name, self.films[name]['scenes'][number])
        return self.same.get(scene, scene)

    def matcher(self):
        if self._matcher is None:
            import fit
            self._matcher = fit.matcher()
        return self._matcher

    def own(self, film: dict) -> bool:
        """The film is about this very story: its title holds the story's whole name (the Air Force's own film of the search for the
        Lady Be Good, 1960). It may be younger than any other film a story takes."""
        title = str(film.get('title') or '').casefold()
        return len(self.names) >= 2 and all(re.search(rf'\b{re.escape(name)}', title) for name in self.names)

    def allowed(self) -> np.ndarray:
        """Which shots may be offered to this story at all: of about its time (people nearer than places), and no famous
        place or city street of another country."""
        america = bool(AMERICA.search(self.region or ''))
        past = bool(self.year and self.year < MODERN_FROM)

        def timeless(shot: dict) -> bool:
            """A shot of the scenery: nothing in it that has another date or another country than the story."""
            return not (shot.get('off') or shot.get('people') or shot.get('face') or past and (shot.get('modern') or shot.get('city'))
                        or shot.get('desert') and not america or shot.get('built') and not (america and (self.year or 0) >= BUILT_FROM))
        # 'until': the Prelinger catalogue writes 1920 for "the 1920s", so such a film may be nine years younger than it says.
        fine = {name: film for name, film in self.films.items() if suits(film.get('year'), self.year) and suits(film['until'], self.year)
                and (america or not LANDMARK.search(str(film.get('title') or '')))}

        def may(name: str, number: int) -> bool:
            if self.films[name].get('scenery'):
                return bool(self.year) and timeless(self.films[name]['shots'][number])
            if self.own(self.films[name]):   # Its people only where the picture is of the film's own year (_search).
                shot = self.films[name]['shots'][number]
                return not (shot.get('off') or shot.get('face') or shot.get('people') and not self.films[name].get('faces_seen'))
            if name not in fine:
                return False
            film, shot = fine[name], fine[name]['shots'][number]
            if shot.get('off') or shot.get('face') or shot.get('people') and not film.get('faces_seen'):
                # A stranger's face beside the names of a story's people would read as one of them. A film nobody has looked
                # at for faces yet (tools/film_library_build.py --faces) offers its empty shots only.
                return False
            if shot.get('city') and america == bool(EUROPE.search(str(film.get('title') or ''))):
                return False
            return not shot.get('people') or (dressed_right(int(film['year']), int(self.year)) and dressed_right(int(film['until']), int(self.year)))
        return np.array([may(name, number) for name, number in self.shots], bool)

    def search(self, query: str) -> list[dict]:
        """The shots that look most like query, best first: one of a scene, two of a film, more of a reel of many short films."""
        words, key = ' '.join(str(query or '').split()), (str(query or ''), self.year, self.region)
        if not words or not self.year:
            return []
        try:
            self.load()
            return self._search(words, key) if len(self.shots) else []
        except Exception:  # noqa: BLE001 - the other libraries of the mix still have their clips
            log.warning('The film library could not be searched', exc_info=True)
            return []

    def by_sight(self, want: str, nobody: bool = False, seconds: float = 0.0) -> list[dict]:
        """The shots that look most like a sentence's whole picture description, best first. A keyword search ("steamship sea")
        cannot tell the washing on a ship from a ship that leaves; the library is on this PC, so asking for the picture itself
        costs nothing. nobody leaves out the shots with people in them. seconds: how long the sentence lasts, and only a shot that
        lasts as long is offered: of every scene one shot is, and the best-looking one of the rough sea was 5 seconds long under
        lines of 8, so the gale was painted while three shots of over 10 seconds were never asked for."""
        full = ' '.join(str(want or '').split())
        words = LEAD_DATE.sub('', full)  # A date cannot be seen, but it says which day of the story this is (_search, days).
        days = tuple(int(year) for year in re.findall(r'\b(?:18|19|20)\d\d', full))
        if not words or not self.year:
            return []
        try:
            self.load()
            return self._search(words, (words, self.year, self.region, nobody, round(seconds, 1), days), nobody, seconds, days) if len(self.shots) else []
        except Exception:  # noqa: BLE001 - the keyword searches still run
            log.warning('The film library could not be looked through', exc_info=True)
            return []

    def _search(self, words: str, key: tuple, nobody: bool = False, seconds: float = 0.0, days: tuple = ()) -> list[dict]:
        with self.lock:
            if key in self.searches:
                return self.searches[key]
        seen = self.matcher()
        if seen is None:
            return []
        scores = self.vectors @ seen.text_vectors([words]).numpy()[0]
        scores = np.where(self.allowed(), scores, -9.0)
        # A flooded Dutch village was shown for an island, a cliff path and a landing, a shipyard for a fireplace and a signal mast.
        beside = {name for name, film in self.films.items() if film.get('only') and not re.search(film['only'], words, re.I)}
        if beside:
            scores = np.where([name in beside for name, _ in self.shots], -9.0, scores)
        # The story's own film was made years later: its dunes are the men's dunes, its soldiers and trucks are not the men.
        asked = list(days) or [int(year) for year in re.findall(r'\b(?:18|19|20)\d\d', words)] or [int(self.year or 0)]
        late = {name for name, film in self.films.items() if self.own(film) and not any(abs(int(film.get('year') or 0) - year) <= 3 for year in asked)}
        if late:
            scores = np.where([name in late and any(self.films[name]['shots'][number].get(mark) for mark in ('people', 'later'))
                               for name, number in self.shots], -9.0, scores)
        if nobody:
            scores = np.where([bool(self.films[name]['shots'][number].get('people')) for name, number in self.shots], -9.0, scores)
        found, per_film, scenes = [], {}, set()
        for index in np.argsort(-scores)[:200]:
            if scores[index] <= -9.0 or len(found) >= self.per_page:
                break
            name, number = self.shots[index]
            film = self.films[name]
            scene = self.scene_of(name, number)
            if seconds and self.clip(name, number)['duration'] < seconds:
                continue
            if scene in scenes or per_film.get(name, 0) >= (SUBJECT_SHOTS if film.get('only') else REEL_SHOTS if film.get('theme') == 'picked' and len(set(film['scenes'])) >= REEL_SCENES else 2):
                continue
            scenes.add(scene)
            per_film[name] = per_film.get(name, 0) + 1
            found.append(self.clip(name, number))
        with self.lock:
            self.searches[key] = found
        return found

    def takes(self, words: str, want: str, photo) -> list[dict]:
        """The shots of a film about the story's kind of machine (the note's 'only', named by words) that show it the way photo does: in the
        air, on the ground, or its engine. Best first by want, the line's picture. A still of "another B-24" stood where a B-24 of that very
        year flew by on the shelf. A line about one plane alone gets no formation, and a quiet flight none over burning ground."""
        try:
            self.load()
            seen = self.matcher()
            rows = [(name, number) for (name, number), good in zip(self.shots, self.allowed()) if good and self.films[name].get('only')
                    and A_PLANE.search(self.films[name]['only']) and re.search(self.films[name]['only'], words, re.I)] if len(self.shots) else []
            if seen is None or not rows:
                return []
            clips = [self.clip(name, number) for name, number in rows]
            fresh = [clip for clip in clips if clip['thumb'] not in self.looks]
            if fresh:
                table = np.asarray(seen.logits([Path(clip['thumb']).read_bytes() for clip in fresh], list(PLANE_LOOKS)), np.float64)
                self.looks.update({clip['thumb']: row for clip, row in zip(fresh, table)})
            place = plane_where(np.asarray(seen.logits([Path(photo).read_bytes()], list(PLANE_LOOKS)), np.float64)[0])
            alone, burning = ALONE.search(words), BURNING.search(words)
            fits = [clip for clip in clips if place and plane_where(self.looks[clip['thumb']]) == place
                    and not (alone and self.looks[clip['thumb']][5] > self.looks[clip['thumb']][4])
                    and (burning or self.looks[clip['thumb']][6] < SMOKE_SEEN)]
            if not fits:
                return []
            text = LEAD_DATE.sub('', ' '.join(str(want or words).split()))
            order = np.asarray(seen.logits([Path(clip['thumb']).read_bytes() for clip in fits], [text]), np.float64)[:, 0]
            return [{**fits[place], 'fit': {'fits': True, 'score': round(float(order[place]), 3)}} for place in np.argsort(-order, kind='stable')]
        except Exception:  # noqa: BLE001 - the photo stays
            log.warning('The film of the story\'s machine could not be looked through', exc_info=True)
            return []

    def ships(self, want: str) -> list[dict]:
        """The shots that show the ship a painted line asks for, seen from outside and with nobody in front, best first, with how well they fit."""
        try:
            clips, seen = [clip for clip in self.by_sight(want, True, LIKE_SECONDS) if not has_face(clip['thumb'])], self.matcher()
            if seen is None or not clips:
                return []
            text = LEAD_DATE.sub('', ' '.join(str(want).split()))
            table = np.asarray(seen.logits([Path(clip['thumb']).read_bytes() for clip in clips], [text, 'a photo of a ship', 'a photo of the open sea']), np.float64)
            return [{**clips[place], 'fit': {'fits': True, 'score': round(float(table[place][0]), 3)}} for place in np.argsort(-table[:, 0], kind='stable')
                    if table[place][1] >= max(SHIP_SEEN, table[place][2])]   # Waves past a rail are no ship.
        except Exception:  # noqa: BLE001 - the painting stays
            log.warning('The film library could not be looked through for a ship', exc_info=True)
            return []

    def acts(self, said: str) -> list[dict]:
        """Film of the very thing a sentence says is done, in the order a person gave its shots (the note's 'act' and 'order' in review.json).
        "The men go out of the plane one after another with their parachutes" was said over the engine of another bomber, while real men step
        out of a real door in a newsreel of 1944. The story's year and every other rule of allowed() hold. Never raises."""
        try:
            self.load()
            fine = {shot for shot, good in zip(self.shots, self.allowed()) if good} if len(self.shots) else set()
            films = [film for film in self.films.values() if film.get('act') and re.search(film['act'], said or '', re.I)]
            out = []
            for film in sorted(films, key=lambda film: abs(int(film.get('year') or 0) - int(self.year or 0))):
                for start in film['order']:
                    number = next((number for number, shot in enumerate(film['shots']) if abs(shot['start'] - start) < 0.2), None)
                    if number is not None and (film['id'], number) in fine:
                        out.append({**self.clip(film['id'], number), 'fit': {'fits': True, 'score': 0.0}})
            return out
        except Exception:  # noqa: BLE001 - the line keeps its picture
            log.warning('The film library could not be asked for what is done', exc_info=True)
            return []

    def like(self, want: str, photo, kind: str = '') -> list[dict]:
        """The shots that show want, the line's picture, about as well as photo does, best first: for a photo that is only another one of its
        kind (kinds.py), a storm or a street that moves is the better stand-in. It must show that kind of thing as clearly as the photo (a flooded tram
        stood for men on a ship's hull), nobody may be in it (a face the catalogue missed too), and every rule of by_sight holds."""
        try:
            clips, seen = self.by_sight(want, True, LIKE_SECONDS), self.matcher()
            if seen is None or not clips:
                return []
            text = LEAD_DATE.sub('', ' '.join(str(want).split()))
            table = np.asarray(seen.logits([Path(photo).read_bytes(), *(Path(clip['thumb']).read_bytes() for clip in clips)],
                                           [text, f'a photo of a {kind}' if kind else text, 'a photo of a person']), np.float64)
            look, same = table[:, 0], table[:, 1]
            order = [place for place in np.argsort(-look[1:], kind='stable') if look[1 + place] >= max(LIKE_FLOOR, look[0] - LIKE_LESS)
                     and same[1 + place] >= max(LIKE_SAME, same[0] - LIKE_KIND) and table[1 + place][2] < LIKE_NOBODY and not has_face(clips[place]['thumb'])]
            return [{**clips[place], 'fit': {'fits': True, 'score': round(float(look[1 + place]), 3)}} for place in order]
        except Exception:  # noqa: BLE001 - the photo stays
            log.warning('The film library could not be looked through for a photo\'s line', exc_info=True)
            return []

    def clip(self, name: str, number: int) -> dict:
        film = self.films[name]
        shot = film['shots'][number]
        return {'id': '-'.join(map(str, (SOURCE, *self.scene_of(name, number)))), 'source': SOURCE, 'film': name, 'shot': number, 'year': film.get('year'),
                'duration': round((shot['end'] - shot['start'] - 2 * EDGE) / (film.get('speed') or SLOW), 3),
                'bonus': SCENERY_BONUS if film.get('scenery') else BONUS, 'url': '', 'width': WIDE, 'height': HIGH,
                'author': film.get('from') or 'Prelinger Archives', 'page': film.get('page') or '',
                'about': (f"landscape footage: {film.get('title')}" if film.get('scenery') else f"archive film, {film.get('span') or film.get('year')}: {film.get('title')}")[:160],
                'licence': film.get('licence') or '', **({'scenery': True} if film.get('scenery') else {}),
                **({'people': True} if shot.get('people') else {}), **({'subject': True} if film.get('only') or self.own(film) else {}),
                'thumb': str(self.folder / 'thumbs' / name / f'{number}.jpg'), 'real_film': True}

    def thumbnail(self, item: dict) -> bytes:
        return Path(item['thumb']).read_bytes()

    def _names(self, item: dict) -> tuple[Path, Path]:
        plain = f"{SOURCE}-{re.sub(r'[^0-9A-Za-z_-]', '', item['film'])[:60]}-{int(item['shot'])}"
        return self.cache_dir / f'{plain}-original.mp4', self.cache_dir / f'{plain}-small.mp4'

    def _times(self, item: dict) -> tuple[dict, float, float]:
        self.load()
        film = self.films[item['film']]
        shot = film['shots'][int(item['shot'])]
        return film, shot['start'] + EDGE, shot['end'] - shot['start'] - 2 * EDGE

    def download(self, item: dict) -> Path:
        """The shot as a clip ready for the edit: cut out of its film, black edges off, 16:9, 1080p, 30 pictures a second, a
        little slower, without sound. From the library's own small file: at once, for the checks (polish makes it good)."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for kept in self._names(item):
            if kept.is_file() and kept.stat().st_size > 0:
                os.utime(kept)
                return kept
        film, start, seconds = self._times(item)
        with tempfile.TemporaryDirectory(prefix='.oldfilm-', dir=self.cache_dir) as room:
            _cut(self.folder / film['file'], start, seconds, picture_filter(film), Path(room) / 'clip.mp4')
            os.replace(Path(room) / 'clip.mp4', self._names(item)[1])
        return self._names(item)[1]

    def polish(self, item: dict, path) -> Path:
        """The same shot from the Archive's original scan, for a shot that will really be shown; path when it cannot be had."""
        better = self._names(item)[0]
        if better.is_file() and better.stat().st_size > 0:
            return better
        if self.refused or self.spent > PATIENCE:
            return Path(path)
        film, start, seconds = self._times(item)
        if film.get('scenery'):
            return Path(path)  # The library keeps the maker's own file: there is no better one.
        began = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix='.oldfilm-', dir=self.cache_dir) as room:
                piece = Path(room) / 'original.mkv'
                found = self._original(film, start, seconds, self.folder / film['file'], piece)
                if found is None:
                    return Path(path)
                _cut(piece, found['at'], seconds, picture_filter({**film, 'box': found['box']}, grain=0), Path(room) / 'clip.mp4')
                os.replace(Path(room) / 'clip.mp4', better)
            return better
        except (OSError, subprocess.SubprocessError):
            log.info('The original of %s could not be cut; the small file is used', item['id'])
            return Path(path)
        finally:
            with self.lock:
                self.spent += time.monotonic() - began

    def _address(self, film: dict) -> str:
        """The web address of the film's best scan ('' when there is none better than the small file); asked once and kept."""
        note = self.folder / 'originals' / f"{film['id']}.json"
        try:
            return json.loads(note.read_text(encoding='utf-8'))['address']
        except (OSError, ValueError, KeyError):
            pass
        quoted = urllib.parse.quote(film['id'])
        with urllib.request.urlopen(urllib.request.Request(f'https://archive.org/metadata/{quoted}', headers={'User-Agent': AGENT}),
                                    timeout=25) as got:
            files = json.load(got).get('files') or []
        best = max(((int(row.get('height') or 0) >= 700, int(row.get('size') or 0), str(row['name'])) for row in files
                    if str(row.get('name', '')).lower().endswith(('.mpeg', '.mpg', '.mp4', '.mov', '.m4v'))
                    and int(row.get('height') or 0) >= 480 and int(row.get('size') or 0) < 6 * 2 ** 30), default=None)
        address = f'https://archive.org/download/{quoted}/{urllib.parse.quote(best[2])}' if best else ''
        note.parent.mkdir(exist_ok=True)
        note.write_text(json.dumps({'address': address}), encoding='utf-8')
        return address

    def _original(self, film: dict, start: float, seconds: float, small: Path, piece: Path) -> dict | None:
        """Fetch the shot's seconds of the original scan to piece: {'at': where the shot starts in it, 'box'}, or None."""
        if self.refused:
            return None
        try:
            with self.line:
                address = self._address(film)
                if not address:
                    return None
                begin = max(0.0, start - AROUND)
                done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-user_agent', AGENT,
                                       '-ss', f'{begin:.3f}', '-t', f'{start - begin + seconds + AROUND:.3f}', '-i', address, '-an',
                                       '-c:v', 'ffv1', '-vf', 'yadif=deint=interlaced', str(piece)],
                                      capture_output=True, text=True, errors='replace', timeout=100)
                time.sleep(0.5)
            if done.returncode:
                self.refused = any(code in done.stderr for code in ('403', '429', '503'))
                return None
            return same_moment(small, start, piece, seconds, film['box'])
        except urllib.error.HTTPError as exc:
            self.refused = exc.code in (403, 429, 503)
        except (OSError, ValueError, subprocess.SubprocessError):
            log.info('The original scan of %s could not be fetched', film['id'])
        return None


def _tiny(picture) -> np.ndarray:
    import cv2
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def same_moment(small: Path, start: float, piece: Path, seconds: float, box: list[int]) -> dict | None:
    """Where in piece (a stretch of the original scan) the shot starts that starts at start in the small file, and box in the
    original's own pixels. None when the two do not show the same film: a wrong picture is worse than a soft one."""
    import cv2
    video = cv2.VideoCapture(str(small))
    video.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    fine, first = video.read()
    video.release()
    if not fine:
        return None
    high, wide = first.shape[:2]
    goal, reader, best, number = _tiny(first), cv2.VideoCapture(str(piece)), None, 0
    fps = reader.get(cv2.CAP_PROP_FPS) or 29.97
    size = (int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    while True:
        fine, picture = reader.read()
        if not fine:
            break
        tiny = _tiny(picture)
        apart = float(np.abs((tiny - tiny.mean()) - (goal - goal.mean())).mean())
        if best is None or apart < best[0]:
            best = (apart, number)
        number += 1
    reader.release()
    if best is None or best[0] > ALIKE or (number - best[1]) / fps < seconds - 0.1:
        return None
    left, top, across, down = box
    return {'at': best[1] / fps, 'apart': round(best[0], 2),
            'box': [left * size[0] / wide, top * size[1] / high, across * size[0] / wide, down * size[1] / high],
            'size': size}


def _cut(source: Path, start: float, seconds: float, look: str, out: Path) -> None:
    subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-ss', f'{start:.3f}',
                    '-t', f'{seconds:.3f}', '-i', str(source), '-an', '-vf', look, '-c:v', 'libx264', '-preset', 'fast', '-crf', '17',
                    '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                    '-movflags', '+faststart', str(out)], check=True, capture_output=True, timeout=180)


def picture_filter(film: dict, grain: int = 7) -> str:
    """What makes an old scan ready for a 1080p video: its own picture without the black edges, 16:9 and larger, true black and
    white instead of a grey haze, no purple cast. grain covers the smear of a small file; an original has its own. The box may be
    in the narrow pixels of a DVD-like original: the film itself is always 4:3, so the window is cut by share, not by pixels."""
    left, top, wide, high = film['box']
    share = (film.get('shape') or 4 / 3) / (WIDE / HIGH)  # The part of a 4:3 picture's height a 16:9 window shows.
    window, x = high * min(1.0, share), left
    y = top + (high - window) * LOOK_UP
    if share > 1.0:  # Wider than the screen: the middle of it.
        x, wide = left + wide * (1 - 1 / share) / 2, wide / share
    even = lambda value: int(value // 2 * 2)  # noqa: E731
    low, light = film.get('levels') or (0, 255)
    levels = 'colorlevels=' + ':'.join(f'{c}imin={low / 255 * 0.85:.3f}:{c}imax={min(1.0, light / 255 * 1.02):.3f}' for c in 'rgb')
    steps = ['yadif=deint=interlaced', f'crop={even(wide)}:{even(window)}:{even(x)}:{even(y)}', 'hqdn3d=0.8:0.8:3:3',
             *(['hue=s=0'] if film.get('mono') else []), levels,
             f'scale={WIDE}:{HIGH}:flags=lanczos:out_color_matrix=bt709:out_range=tv', 'unsharp=7:7:0.45:7:7:0',
             f"setpts=PTS/{film.get('speed') or SLOW}",
             *([f'noise=alls={grain}:allf=t'] if grain else []), f'fps={FPS}', 'setsar=1']
    return ','.join(steps)


def credit(clips) -> str:
    """The line for the description when a video shows old film: which films, and that they are of their time, not of the case."""
    clips = [clip for clip in clips or () if isinstance(clip, dict) and clip.get('source') == SOURCE]
    nature = list(dict.fromkeys(str(clip.get('author') or '') for clip in clips if clip.get('scenery')))
    nature = SCENERY_CREDIT.format(names=', '.join(nature)) if nature else ''
    clips = [clip for clip in clips if not clip.get('scenery')]
    films = dict.fromkeys(re.sub(r'^archive film, ', '', str(clip.get('about') or '')) for clip in clips)
    if not films:
        return nature
    names = '; '.join(list(films)[:12])
    shelves = list(dict.fromkeys(str(clip.get('author') or 'Prelinger Archives') for clip in clips))
    shelves = ' and '.join([', '.join(shelves[:-1]), shelves[-1]] if len(shelves) > 1 else shelves)
    return f'{CREDIT.format(names=shelves)}. It shows the time, not the people of this story: {names}.' + (f' {nature}' if nature else '')


def for_story(library, plan: dict) -> None:
    """Tell the film library inside a footage mix (or alone) which year and place the video is about. Never raises."""
    try:
        from archive import story_names
        from youtuber.pictures import story_year
        parts = getattr(library, 'sources', None)
        for source in (parts.values() if isinstance(parts, dict) else [library]):
            if isinstance(source, OldFilm):
                year = plan.get('year') if isinstance(plan.get('year'), int) else story_year(str(plan.get('era') or ''))
                source.year, source.region = year or None, f"{plan.get('region') or ''} {plan.get('title') or ''}"
                source.names = tuple(story_names(plan))
    except Exception:  # noqa: BLE001 - without a year the library offers nothing, and the video is made as before
        log.warning('The film library could not be told the story', exc_info=True)
