"""Real stock video between the pictures, only where a clip truly shows what is being said.

For each segment of a chapter the library is searched with the segment's own search words and with searches built
from each sentence's picture description (line_queries: the thing, the place, the season and the time of day,
without names or dates); the thumbnails are scored against the picture each sentence needs (fit.py), the best
candidate is downloaded, and frames from the part that would be shown are checked again. A clip is used only when
every check passes; otherwise the sentence keeps its made picture. By default at most one clip per segment; a long
video asks for a clip for any sentence one fits (per_segment=None, REAL_SHARE: owner rule 11, real pictures
first and painted ones as fill).

A sentence set in the past (its description names a period, or a fear story's era) also needs a clip that does
not look like today (Napoleon fix 4): the description said in its period must beat the same description with
what gives today away by PERIOD_GAP (imagegen.period_twins), on the thumbnail and on the frames. Judged from the
description, not from the library's tags. With recent=True the stories from 1910 to 2000 are checked too (a 1959
story must not show today's cars, phones and sportswear). A fear video also skips the clips whose tags rule them
out (footage.unfit: Halloween props, parties).
"""
from __future__ import annotations

import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from fit import FLOOR, MARGIN, near_misses
from footage import FootageMix, unfit
import imagegen
from imagegen import period_twins
from youtuber.pictures import HISTORIC_BEFORE, MODERN_LOOKS

log = logging.getLogger('mixer')
WORDS_PER_SECOND = 2.85  # The presenter's voice over a whole video, measured: 171 words a minute (longform.PRESENTER_WPM).
SKIP = 0.5  # Seconds skipped at the start of a clip (fades, shaky first frames).
SHARE = 0.3  # At most this share of a chapter's sentences is stock video.
# Owner rule 11 (2026-12-21): real pictures first, painted ones as fill. A long video asks for this share, with a
# clip for any sentence one fits. The fit check is the same: the share is a ceiling, never a target to loosen it for.
REAL_SHARE = 0.6
CANDIDATES = 24  # Preview pictures looked at per segment (16 before the line searches were added).
TRIES = 3  # Clips of a segment that may be downloaded and fail their frame check before the segment is left.
FILM_NEAR = 1.5  # Old films whose fits differ by less than this fit a sentence equally well: the shortest one that lasts goes first.
SIGHT_BEST = 4  # Shots of the film library looked at for one sentence, the most alike first (OldFilm.by_sight).
LINE_QUERIES = 5  # Searches per segment built from its sentences' picture descriptions.
MAX_AI_RUN = 4  # More painted pictures than this in a row is a run to break with real material (run_breaks).
SPARE = 12  # Clips per segment that passed the preview check but were not tried, kept for the AI-run guard.
# By how much (SigLIP logits) a clip must fit its sentence's period better than today (imagegen.period_twins).
# Measured on 67 stock previews and Napoleon review frames judged by eye (the integration job scratchpad,
# pictures/period_final.py): the 29 timeless or period-looking ones scored 1.84 and up; 34 of the 38 modern ones scored
# under 1.0 (offices, neon streets, factories, the Napoleon video's market with backpacked tourists at -0.5 to
# -0.9). Missed: a decorated tourist carriage (2.95) and the ruler printed with a web address (3.3).
PERIOD_GAP = 1.0

# ----- a stock clip must not contradict a remote or historical story ---------------------------------------
# The first real video took a ski resort, a road with headlights and a park with street lamps for "a snowy slope"
# and "a forest at night": their words fit, their modern things do not. Each clip for a natural scene is also asked
# what is in it. Measured on 39 stock clips judged by eye (five frames each, highest logit per frame): roads, cars,
# lifts, lamps and airports score -3.3 to -9.0, wild places -7.9 and lower, so between the two floors a modern
# thing must also beat every wild label by MODERN_GAP.
MODERN_SIGHTS = ('a road with cars', 'car headlights on a road', 'a paved road through a forest',
                 'a ski resort with buildings', 'apartment buildings', 'ski lift towers and cables', 'street lamps',
                 'a modern city street', 'a parked vehicle', 'power lines and pylons', 'an airplane')
WILD_SIGHTS = ('an empty snowy slope', 'a wild forest with snow on the trees', 'a bare mountain landscape',
               'a calm sea and rocks', 'a night sky with stars', 'a meadow with trees', 'animals in nature',
               'a close view of ice or rock')
MODERN_FLOOR, MODERN_LOW, MODERN_GAP = -7.5, -9.5, 2.0
NATURE = re.compile(r'\b(?:mountains?|mountainsides?|slopes?|peaks?|ridges?|summits?|forests?|woods|woodland|taiga|pines?|'
                    r'cedars?|birch(?:es)?|trees?|ravines?|gorges?|canyons?|valleys?|rivers?|streams?|creeks?|lakes?|sea|'
                    r'ocean|coast|shore|beach|cliffs?|deserts?|meadows?|swamps?|marsh(?:es)?|hills?|hillsides?|glaciers?|'
                    r'tundra|wilderness|snowfields?|snowdrifts?|sky|stars)\b', re.I)
# A description that names one of these wants it (or a place that has them): no modern check then.
BUILT = re.compile(r'\b(?:roads?|streets?|highways?|cars?|trucks?|lorr(?:y|ies)|buses|bus|vans?|vehicles?|headlights?|lamp(?:s|posts?)?|'
                   r'street ?lights?|lanterns?|buildings?|houses?|cabins?|apartments?|city|town|villages?|harbou?r|ports?|docks?|piers?|railways?|'
                   r'railroads?|trains?|stations?|bridges?|tunnels?|planes?|aircraft|airplanes?|helicopters?|airports?|'
                   r'pylons?|power lines?|factor(?:y|ies)|resorts?|lighthouses?|modern)\b', re.I)
LUMA_FLOOR = 12.0  # A frame darker than this (mean grey, 0-255) is a black screen: a real night sky measured 20.
EMPTY = re.compile(r'\b(?:empty|abandoned|deserted|nobody|no[- ]one|no (?:people|persons?|humans?)|without (?:anyone|a soul))\b', re.I)
PEOPLE_SIGHTS = ('people walking in the landscape', 'a landscape with nobody in it', 'a person', 'an empty place with no people')
PEOPLE_GAP, PEOPLE_FLOOR = 0.9, -8.5  # The same clips: those with people in them pass both, the empty ones do not.
# Old, worn-down ranges: a clip of sharp alpine peaks is another country there.
ROUNDED = re.compile(r'\b(?:urals?|kholat|appalachians?|catskills?|ozarks?|adirondacks?|pennines?|cairngorms?|harz|'
                     r'black forest|vosges|smoky mountains)\b', re.I)
PEAK_SIGHTS = ('jagged rocky alpine mountain peaks', 'a low rounded snowy hill')
# The first video's alpine shots scored -6.4 to -9.2 on the peaks, yet no higher than on the hill (a gap of -0.1 at best).
PEAK_FLOOR = -9.3
TENT_SIGHTS = ('a dark photo of a tent with people in it', 'a dark photo of an empty tent')

# ----- searches built from a sentence's picture description ------------------------------------------------
# Stock libraries match loose keywords and know no names or dates: "the bare snowy slope of Kholat Syakhl, 1959"
# finds nothing, "snowy slope mountain" finds scenery. A description gives up to three searches: its first words
# that can be seen, its scenery (place, season or weather, time of day), and its first two words.
QUERY_STOP = frozenset('''a an the and or but of in on at to from by for with without into onto over under about after
before between through during against along across behind beside near off out up down as is are was were be been being
this that these those it its his her their our your my he she they them who whom whose which what where when while
very much many more most some any each every one two three four five six seven eight nine ten several few both all no
not only just still also then than so such there here led lay lies stood stands made left seen shown showing'''.split())
QUERY_NOISE = frozenset('''group party remains edge start end part side top middle front back kind piece pair view scene
shot photo photograph picture image portrait close-up closeup close wide angle background foreground left right centre
center light lighting shadow shadows lit dimly softly dramatic cinematic moody low-key eerie ominous distance distant
small large big tall single lone dark bare young little great long short huge tiny half half-buried partly page filled
covered inside outside open torn full empty'''.split())
PLACE_WORDS = frozenset('''mountain mountains mountainside slope peak ridge pass summit forest woods woodland taiga pine
pines cedar birch tree trees ravine gorge canyon valley river stream creek lake sea ocean coast shore beach cliff cliffs
desert field fields meadow road track trail path street alley village town city harbour harbor port railway railroad
train locomotive station platform bridge tunnel cave swamp marsh island hill hills glacier tundra cabin hut tent campfire
fire house farmhouse barn church cemetery graveyard castle ruins lighthouse ship boat dock pier footprints tracks sky
stars moon clouds truck lorry sled sledge skis wilderness countryside farm mine factory warehouse courtroom prison
hospital school library office kitchen bedroom cellar basement attic corridor hallway staircase window door'''.split())
WEATHER_WORDS = {'snow': 'snow', 'snowy': 'snow', 'snowbound': 'snow', 'snowdrift': 'snow', 'snowdrifts': 'snow',
                 'snowfall': 'snow', 'blizzard': 'blizzard', 'snowstorm': 'blizzard', 'winter': 'winter',
                 'wintry': 'winter', 'frozen': 'ice', 'ice': 'ice', 'icy': 'ice', 'frost': 'ice', 'frosty': 'ice',
                 'fog': 'fog', 'foggy': 'fog', 'mist': 'fog', 'misty': 'fog', 'rain': 'rain', 'rainy': 'rain',
                 'storm': 'storm', 'stormy': 'storm', 'autumn': 'autumn', 'summer': 'summer', 'windy': 'wind'}
TIME_WORDS = {'night': 'night', 'midnight': 'night', 'moonlit': 'night', 'moonlight': 'night', 'nighttime': 'night',
              'dusk': 'dusk', 'twilight': 'dusk', 'sunset': 'sunset', 'dawn': 'dawn', 'sunrise': 'dawn',
              'daybreak': 'dawn', 'evening': 'evening'}
QUERY_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def _seen_words(clause: str) -> list[str]:
    """The words of a clause a stock library can match: no names (capitals inside the clause), no fillers, no verbs."""
    words = []
    for position, found in enumerate(QUERY_WORD.finditer(clause)):
        word = found.group(0)
        if word[:1].isupper() and (position or word.casefold() in imagegen.MONTH_NAMES):
            continue  # A name. A capital that only starts the clause is read as a plain word.
        word = re.sub(r"'s$|'$", '', word.casefold()).strip("-'")
        if word.startswith('snow-'):
            word = 'snowy'  # "snow-covered", "snow-filled".
        if len(word) < 3 or word in QUERY_STOP or word in QUERY_NOISE:
            continue
        if word.endswith('ing') and word not in imagegen.NOT_A_PARTICIPLE and word not in PLACE_WORDS:
            continue  # "leading", "posing": what happens, which a search cannot find.
        words.append(word)
    return list(dict.fromkeys(words))


def line_queries(description: str, era: str = '', region: str = '') -> list[str]:
    """Stock searches for one picture description, most exact first, in words every era shares: 'February 1959,
    Northern Urals, footprints in the snow leading down a mountain slope at night' -> ['footprints snow mountain
    slope', 'footprints mountain slope snow night', 'footprints snow']. [] when the description names nothing
    a library could find."""
    text = imagegen.PERIOD_PHRASE.sub(' ', str(description or ''))
    clauses = [clause for clause in imagegen._clauses(text)
               if not imagegen._ours(clause, era, region) and not imagegen._is_stamp(clause)]
    seen = [_seen_words(clause) for clause in clauses]
    seen = [words for words in seen if words]
    if not seen:
        return []
    first = list(seen[0])
    for words in seen[1:]:
        if len(first) >= 2:
            break
        first += [word for word in words if word not in first]
    everything = list(dict.fromkeys(word for words in seen for word in words))
    places = [word for word in everything if word in PLACE_WORDS][:3]
    weather = list(dict.fromkeys(WEATHER_WORDS[word] for word in everything if word in WEATHER_WORDS))[:1]
    time = list(dict.fromkeys(TIME_WORDS[word] for word in everything if word in TIME_WORDS))[:1]
    scenery = list(dict.fromkeys([*places, *weather, *time]))
    queries = [' '.join(first[:4]), ' '.join(scenery) if len(scenery) >= 2 else '',
               ' '.join(first[:2]) if len(first) > 2 else '']
    return [query for query in dict.fromkeys(queries) if query]


def run_breaks(kinds: list, limit: int = MAX_AI_RUN) -> list[list[int]]:
    """Where painted pictures run on too long. kinds says what each sentence shows ('ai' for a painted picture;
    anything else, None included, ends a run). For every break a run longer than limit needs, the sentences to
    try real material for, the best placed first: a run of five gives [[2, 1, 3, 0, 4]], and a run of four none."""
    breaks, start = [], None
    for index, kind in enumerate([*kinds, None]):
        if kind == 'ai':
            start = index if start is None else start
            continue
        if start is not None and index - start > limit:
            length = index - start
            count = math.ceil((length - limit) / (limit + 1))
            for number in range(count):
                ideal = start + round((number + 1) * (length + 1) / (count + 1)) - 1
                near = sorted(range(start, index), key=lambda place: (abs(place - ideal), place))
                breaks.append([place for place in near if abs(place - ideal) <= limit // 2])
        start = None
    return breaks


def frames_from(path: str, start: float, seconds: float, count: int = 4) -> list[np.ndarray]:
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        for step in range(count):
            video.set(cv2.CAP_PROP_POS_MSEC, (start + seconds * (step + 0.5) / count) * 1000)
            good, frame = video.read()
            if good:
                frames.append(frame)
    finally:
        video.release()
    return frames


def in_period(matcher, pictures: list, twins: tuple[str, str] | None) -> dict:
    """Does a clip look like its sentence's period rather than today? pictures: the thumbnail first, then
    frames; twins: imagegen.period_twins of the sentence's description. {'fits' (the thumbnail and two thirds of
    all pass PERIOD_GAP), 'gap' (the median), 'frames_passed'}; a sentence with no period (twins None) always fits."""
    if not twins:
        return {'fits': True, 'gap': None, 'frames_passed': 1.0}
    table = np.asarray(matcher.logits(list(pictures), list(twins)), np.float64)
    gaps = table[:, 0] - table[:, 1]
    passed = gaps >= PERIOD_GAP
    return {'fits': bool(passed[0]) and float(passed.mean()) >= 2 / 3, 'gap': round(float(np.median(gaps)), 3),
            'frames_passed': round(float(passed.mean()), 2)}


def modern_sights(matcher, pictures: list) -> list[bool]:
    """For each picture of a natural scene: does it show something modern (MODERN_SIGHTS)?"""
    table = np.asarray(matcher.logits(list(pictures), [*MODERN_SIGHTS, *WILD_SIGHTS]), np.float64)
    modern, wild = table[:, :len(MODERN_SIGHTS)].max(axis=1), table[:, len(MODERN_SIGHTS):].max(axis=1)
    return [bool(top >= MODERN_FLOOR or (top >= MODERN_LOW and gap >= MODERN_GAP))
            for top, gap in zip(modern, modern - wild)]


def contradiction(matcher, sentence: dict, thumb, frames: list) -> str:
    """What in a clip's frames contradicts its sentence, or '': a black screen (LUMA_FLOOR), a modern thing in a
    remote or past place, people where the sentence says nobody is, a whole tent where it collapsed, puffer jackets in an
    old story, alpine peaks in a rounded range."""
    lumas = [float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) for frame in frames
             if isinstance(frame, np.ndarray) and frame.ndim == 3]
    if lumas and min(lumas) < LUMA_FLOOR:
        return f'nearly black ({min(lumas):.0f} of 255)'
    if sentence.get('wild') and any(modern_sights(matcher, [thumb, *frames])):
        return 'something modern in a remote or past place'
    if frames and sentence.get('want'):
        row = np.median(np.asarray(matcher.logits(list(frames), [sentence['want'], *(label for label, _ in SIGHTS)]), np.float64), axis=0)
        if wrong := other_thing(sentence['want'], float(row[0]), row[1:]):
            return wrong
    if sentence.get('empty'):
        table = np.asarray(matcher.logits(list(frames), list(PEOPLE_SIGHTS)), np.float64)
        gaps = np.maximum(table[:, 0] - table[:, 1], table[:, 2] - table[:, 3])
        if bool(((gaps >= PEOPLE_GAP) & (np.maximum(table[:, 0], table[:, 2]) >= PEOPLE_FLOOR)).any()):
            return 'people where the sentence says there are none'
    if sentence.get('fallen') or sentence.get('tent'):
        table = np.asarray(matcher.logits(list(frames), [imagegen.WHOLE_TENT, *TENT_SIGHTS]), np.float64)
        if sentence.get('fallen') and bool((table[:, 0] >= imagegen.WHOLE_TENT_FLOOR).any()):
            return 'a tent standing whole where the sentence says it collapsed'
        if sentence.get('tent') and bool((table[:, 1] - table[:, 2] > imagegen.EMPTY_MARGIN).any()):
            return 'people in a tent where the sentence names nobody'
    if sentence.get('old'):
        coats, floor = MODERN_LOOKS[0][1:3]
        blank, worn = np.median(np.asarray(matcher.logits(list(frames), [imagegen.BLANK, coats]), np.float64)[:, :2], axis=0)
        if worn >= floor and worn > blank:
            return 'modern puffer jackets in an old story'
    if sentence.get('rounded'):
        table = np.asarray(matcher.logits(list(frames), list(PEAK_SIGHTS)), np.float64)
        if float(np.median(table[:, 0] - table[:, 1])) > 0 or float(np.median(table[:, 0])) >= PEAK_FLOOR:
            return 'alpine peaks in a range of rounded hills'
    return ''


# ----- is the thing the sentence names really in the clip? ----------------------------------------------------
# The fit check asks how well a clip matches a description. It cannot see that something decisive is missing: an empty sea
# scored as well for "men in a rowing boat on a heavy sea" as the men in their boat did, and a tower full of tourists passed
# for a crate between rocks. So a clip is also asked what it shows (SIGHTS: a label and the things in it).
SIGHTS = (
    ('waves breaking on a shore', 'sea'), ('the open sea with nobody in sight', 'sea'), ('a stormy sea', 'sea'),
    ('a boat on the water', 'boat ship sea'), ('men in a rowing boat', 'boat people sea'), ('men standing beside a boat on the shore', 'boat people'),
    ('a steamship at sea', 'ship sea'), ('a sailing ship', 'ship sea'), ('a harbour with ships', 'ship boat sea'), ('people on the deck of a ship', 'ship people'),
    ('a lighthouse on a rock', 'lighthouse'), ('the lamp of a lighthouse at night', 'lighthouse'), ('a sea cliff', 'sea cliff'), ('a rocky coast with waves', 'sea'),
    ('a beach with wrecked houses', 'house'), ('a flooded street', 'house street'), ('trees standing in water', ''), ('a desert canyon of rock', ''),
    ('a mountain landscape', ''), ('a rocky slope with people climbing', 'people'), ('a forest', ''), ('a river between trees', ''), ('a waterfall', ''),
    ('a crowd of people on a wooden tower', 'people'), ('a lookout tower', ''), ('a crowd of people', 'people'), ('people walking in a street', 'people street'),
    ('a city street with cars', 'car street house'), ('a village street with old houses', 'house street'), ('a farm with animals', 'horse house'),
    ('men working with tools', 'people'), ('a factory with machines', ''), ('a steam train', 'train'), ('a railway station', 'train'),
    ('horses pulling a cart', 'horse'), ('an old house', 'house'), ('a church', 'church house'), ('an empty room', 'room'), ('a kitchen', 'room'),
    ('a bedroom', 'room'), ('an office with a desk', 'room'), ('a man at a desk', 'people room'), ('a person standing', 'people'),
    ('the face of a person', 'people'), ('hands holding something', 'people'), ('an old telephone', ''), ('hands writing on paper', 'people'),
    ('a fire with smoke', 'fire'), ('a burning building', 'fire house'), ('firemen at work', 'people fire'), ('snow on the ground', ''),
    ('a sledge in the snow', ''), ('a car on a road', 'car street'), ('an aeroplane', 'plane'), ('a hospital room', 'room'), ('policemen', 'people'),
    ('a courtroom', 'people room'), ('children playing', 'people'), ('a family at a table', 'people room'), ('soldiers marching', 'people'), ('a bridge', ''),
    ('a ship being built', 'ship people'), ('fishermen with nets', 'people boat'), ('a clock', ''), ('a bird in the sky', ''), ('clouds in the sky', ''),
    ('the dark night sky', ''),
    # 25 December 2026: washing on a ship passed for a steamship leaving, men at a brick oven for a cold fireplace, a house in
    # a flood for a grassy cliff and a shipyard tower for a signal on a mast. What such shots are, and what they should be.
    ('a fireplace in a room', 'hearth room'), ('a cold empty fireplace', 'hearth room'), ('a brick oven or furnace with workers', 'people'),
    ('a brick wall', ''), ('laundry hanging on lines', ''), ('a grassy cliff above the sea', 'cliff sea'), ('steep rocks by the sea', 'cliff sea'),
    ('a house standing in flood water', 'house'), ('the mast and ropes of a ship', 'mast ship'), ('a wooden tower or scaffolding', ''),
    ('an electric pylon', ''), ('stone steps', 'stairs'), ('a staircase in a house', 'stairs room'), ('a wooden door', 'door'),
    ('an iron gate', 'door'), ('an empty bed', 'bed room'))
THINGS = {
    'boat': r'(?:rowing |fishing |open |small |life)?boats?|dinghy|dinghies',
    'ship': r'ships?|steam(?:ships?|ers?)|vessels?|liners?|freighters?',
    'lighthouse': r"lighthouses?(?! (?:keeper|crew|board|log))",
    'train': r'trains?|locomotives?',
    'horse': r'horses?|(?<!railway )(?<!train )(?<!rail )carriages?|carts?(?! track)|(?<!station )wagons?',
    'car': r'(?<!railway )(?<!rail )(?<!cable )(?<!train )cars?|automobiles?|(?:trucks?|taxis?)(?! driver)|police cars?',
    'plane': r'(?:aero|air)?planes?|aircraft',
    'church': r'church(?:es)?|chapels?',
    'cliff': r'cliffs?|cliff[- ]?(?:edges?|tops?)',
    'hearth': r'fireplaces?|hearths?|grates?',
    'mast': r'masts?',
    'stairs': r'stairs?|staircases?|stairways?|steps(?= (?:cut|down|up|going|in|of|to|on)\b)',
    'bed': r'beds?|bunks?',
    'house': r'(?:houses?|cottages?|farmhouses?)(?! (?:of cards|kitchen|door|window|key|number|plan|phone))|villages?|(?:log|wooden|hunting) cabins?|huts?',
    'people': r'm[ae]n|wom[ae]n|people|crowds?|sailors?|fishermen|villagers|policem[ae]n|(?:police )?officers?|detectives?|soldiers?|child(?:ren)?|'
              r'boys?|girls?|keepers?|crew(?! (?:cabin|quarters|bunk|list|room))|passengers?|family(?! (?:photo|portrait|album|bible|home|house|car|grave|tree|name|farm))|'
              r'couple|searchers?|figures?|persons?|nurses?|doctors?|farmers?|workers?|priests?|guards?|strangers?|hunters?|hikers?|climbers?|students?|'
              r'mothers?|fathers?|widows?|drivers?|firem[ae]n|reporters?',
}
THINGS = {name: re.compile(rf"\b(?:{words})\b(?!['\u2019])", re.I) for name, words in THINGS.items()}
# "The empty bed of a missing girl", "footprints of two men": people after such a word are not in the picture, but in "a group of men" they are.
OF_SOMEONE = re.compile(r'\b(?!(?:groups?|crowds?|lines?|rows?|pairs?|part(?:y|ies)|crews?|bands?|dozens|hundreds|thousands|silhouettes?|shapes?|faces?|gangs?|teams?|'
                        r'famil(?:y|ies)) of\b)\w+ of (?=(?:(?:a|an|the|two|three|four|five|six|his|her|their|some) )?(?:\w+ ){0,2}$)', re.I)
# "Crowded decks of an excursion steamer" was asked for without people: the shot of a packed steamer of 1916 never came up (28 December 2026).
ALSO_PEOPLE = (r"\b(?:crowded|explorers?|expeditions?|mourners?|survivors?|jurors?|jury|audiences?|spectators?|onlookers?|bystanders?|tourists?|campers?|"
               r"volunteers?|rescuers?|divers?|relatives|stewards?|bearers?|processions?|parades?|marching|funerals?|weddings?|troops|teams?|(?:rescue|search|hunting) party|"
               r"dancers?|couples|neighbou?rs?|lawyers?|judges?|maids?|servants?|captains?|travell?ers?|miners?|bankers?|surgeons?|photographers?|"
               r"cowboys?|settlers?|lumberjacks?|porters?|clerks?|dockers?|firefighters?|pedestrians|shoppers)\b"
               r"(?!['\u2019]| (?:room|box|cabin|quarters|chair|bench|hat|stand|table|office|camp|tent|desk|house|home|suit|helmet|list|route|dress|car|train|boat|ship)\b)")
NAMES_PEOPLE = re.compile(rf"(?:{THINGS['people'].pattern})|{imagegen.ANYONE.pattern}|{ALSO_PEOPLE}", re.I)


# A clip of a snake round a branch was shown for "The iron railings were twisted": its tags said snake, and nobody read them.
BEASTS = re.compile(r'\b(?:animals?|wildlife|reptiles?|snakes?|serpents?|lizards?|insects?|spiders?|beetles?|butterfl(?:y|ies)|bees?|frogs?|fish|'
                    r'cats?|kittens?|dogs?|pupp(?:y|ies)|horses?|cows?|cattle|sheep|lambs?|goats?|pigs?|deer|fox(?:es)?|wol(?:f|ves)|bears?|rabbits?|'
                    r'squirrels?|monkeys?|elephants?|lions?|tigers?|seals?|penguins?|crabs?|swans?|ducks?|owls?|eagles?|chickens?)\b', re.I)


def uninvited(want: str, clip: dict) -> bool:
    """What the viewer would look at in a clip, and the sentence's picture does not have: people in a shot of an old film, an animal
    in the tags of a stock clip."""
    want = str(want or '')
    if clip.get('people') and not NAMES_PEOPLE.search(want):
        return True
    return not clip.get('real_film') and bool(BEASTS.search(str(clip.get('about') or ''))) and not BEASTS.search(want)


# What a description is about stands in its first words ("men in a rowing boat close to dark cliffs"). Seven left out the grate of
# "cold grey ashes in an old iron grate", the cliff of "rain and wind over an empty grassy cliff" and the mast of "a signal ball
# hanging from a ship's mast": steam, a bare tree and a pile driver were shown for them.
SUBJECT_WORDS = 8
THING_GAP = 2.5  # Logits the best label may be ahead of the best label that has the thing.
OTHER_GAP, OTHER_FLOOR = 5.0, 0.0  # A label this sure, this far ahead of the description itself: the clip shows something else.
# A shot of the film library must look like the sentence's picture, not only be near it: nobody tagged it, so the fit is all there
# is. In the third trial waves on rocks scored 0.7 and white water -0.2 (right), a bare tree for a grassy cliff -0.9, steam for
# cold ashes -1.5, a flood for an empty sea -1.8 and a pile driver for a signal mast -1.9 (all wrong or beside the point).
FILM_FLOOR = -0.6
# The frames that are really shown may fall this far short of the shot's middle picture, not further: a railway line passed its
# middle picture for "a narrow path up a grassy hill" and scored -2.1 over its frames; the right shots scored 1.6 and 0.5.
FILM_SLACK = 1.0
# A storm at sea is the exception: "a violent storm at sea, huge waves" scores its own film "Rough sea" -3.0, because words for a
# mood fit no picture well, and the line got a painting. There the shot must be a rough sea before all else: the labels of ROUGH
# lead every other label by ROUGH_LEAD. Over the whole library the storm seas led by 4.5 to 8.6, rivers, floods and waterfalls by
# at most 2.4, a white wash in fog by 3.4 (looked at by eye, 26 December 2026).
STORM_SEA = re.compile(r'\b(?:storm\w*|gales?|hurricane|tempest|surf|breakers?|(?:rough|heavy|raging|wild|angry) (?:\w+ )?seas?|(?:huge|big|giant|great|high|'
                       r'enormous|towering|violent|crashing|monstrous) (?:\w+ )?waves?|waves? (?:\w+ )?(?:crash|break|smash|pound|burst)\w*)\b', re.I)
SEA_WORD = re.compile(r'\b(?:seas?|oceans?|waves?|surf|breakers?|shores?|coast)\b', re.I)
ROUGH = ('a stormy sea', 'waves breaking on a shore', 'a rocky coast with waves')
NEAR_ROUGH = ('the open sea with nobody in sight', 'a sea cliff', 'steep rocks by the sea', 'a grassy cliff above the sea')
ROUGH_LEAD, STORM_FLOOR = 4.0, -4.5


def film_floor(want: str, row) -> float:
    """How well a shot of the film library must fit its sentence. row: its logits for the labels of SIGHTS, or None."""
    if row is None or not STORM_SEA.search(want or '') or not SEA_WORD.search(want) or set(subject(want)) - {'sea', 'cliff'}:
        return FILM_FLOOR
    names = [label for label, _ in SIGHTS]
    rough = max(float(row[names.index(label)]) for label in ROUGH)
    other = max(float(value) for label, value in zip(names, row) if label not in ROUGH and label not in NEAR_ROUGH)
    return STORM_FLOOR if rough - other >= ROUGH_LEAD else FILM_FLOOR


def undated(want: str) -> str:
    """A picture description without the date it begins with."""
    return re.sub(r'^\W*(?:(?:in |on )?(?:[A-Z][a-z]+ )?\d{4}s?|[A-Z][a-z]+ \d{4}),\s*', '', str(want or ''))


def subject(want: str) -> list[str]:
    """The things a description is about: 'December 1900, men in a rowing boat close to dark cliffs' -> boat, people."""
    words = undated(want)
    first = ' '.join(re.split(r'\bno (?:people|one)\b|\bwithout\b|\bnobody\b', words)[0].split()[:SUBJECT_WORDS])
    found = []
    for name, pattern in THINGS.items():
        places = [match.start() for match in pattern.finditer(first)]
        if name == 'people':
            places = [at for at in places if not OF_SOMEONE.search(first[:at])]
        if places:
            found.append(name)
    return found


def other_thing(want: str, fit_score: float, row) -> str:
    """Why a clip shows something else than its sentence, or ''. row: its logits for the labels of SIGHTS."""
    row = np.asarray(row, np.float64)
    top = int(row.argmax())
    if row[top] >= OTHER_FLOOR and row[top] - fit_score > OTHER_GAP:
        return f'it shows {SIGHTS[top][0]}'
    for thing in subject(want):
        with_it = max(row[index] for index, (_, things) in enumerate(SIGHTS) if thing in things.split())
        if thing == 'cliff' and SIGHTS[top][0] in ROUGH and STORM_SEA.search(want or ''):
            continue  # "One huge wave rising up a sea cliff" is about the wave: real breakers were refused for having no cliff.
        if row[top] - with_it > THING_GAP:
            return f'no {thing} in it, but {SIGHTS[top][0]}'
    return ''


def _search(library, query: str, extra: bool = False) -> list[dict]:
    """extra marks a search beyond the segment's own: in a mix, the libraries with few searches an hour sit it out."""
    if extra and isinstance(library, FootageMix):
        return library.search(query, extra=True)
    return library.search(query)


def _scarce(library) -> bool:
    """True when every library in use allows few searches an hour (Pexels or Coverr alone)."""
    sources = list(library.sources.values()) if isinstance(library, FootageMix) else [library]
    return all(getattr(source, 'scarce', False) for source in sources)


def pick_stock(library, matcher, chapter: dict, used: set, lock, *, stop=None, share: float = SHARE,
               genre: str = 'explainer', era: str = '', region: str = '', skip=(), only=None,
               per_segment: int | None = 1, tries: int = TRIES, recent: bool = False,
               report: list | None = None, fault=None, first: bool = False, most: float | None = None) -> dict[int, dict]:
    """{sentence number in the chapter: the downloaded clip} for the sentences a stock clip truly fits.

    genre ('explainer' or 'fear', genre.of(plan)) rules out unfit clips (footage.unfit); era (a fear plan's
    plan['era']) is the period of every sentence whose description names none, and region its place (left out of
    the searches). skip are sentences that have a real archive picture already; only, when given, are the only
    sentences looked at (a run of painted pictures to break). per_segment is how many clips one segment may get
    (None: one for any sentence a clip fits). recent also checks the periods from 1910 to 2000 against today
    (imagegen.RECENT_BEFORE). first lets the chapter's first sentence have a clip too. report, when given, gets one row per segment searched. fault(sentence, clip, frames, matcher)
    -> why the clip may not be used, or '' (youtuber/edit_run.Edit.fault), is asked besides every check here: with the
    clip's tags before the download, with its frames after it. most: a clip need only last this long, not the whole sentence (it
    opens the sentence, and the sentence's own picture follows)."""
    skip = set(skip or ())
    sentences = _sentences(chapter, era, recent, genre, region)
    if most is not None:
        sentences = [{**item, 'seconds': min(item['seconds'], most)} for item in sentences]
    allowed = max(0, int(len(sentences) * share))
    scarce = _scarce(library)
    chosen: dict[int, dict] = {}
    for number, segment in enumerate(chapter['segments']):
        if len(chosen) >= allowed or (stop is not None and stop.is_set()):
            break
        # Not the first sentence of the chapter: the host has the screen then anyway. A told story has none (first=True).
        options = [(index, item) for index, item in enumerate(sentences)
                   if item['segment'] == number and (first or index > 0) and item['want'] and index not in skip
                   and (only is None or index in only)]
        if not options:
            continue
        found: dict = {}
        if hasattr(library, 'by_sight'):  # What is on this PC is asked for the picture itself, sentence by sentence.
            for _, item in options:
                for clip in library.by_sight(item['want'], not NAMES_PEOPLE.search(item['want']), item['seconds'] + 0.3)[:SIGHT_BEST]:
                    found.setdefault(clip['id'], clip)
        own = [query for query in dict.fromkeys([segment.get('visual'), *(segment.get('shots') or [])[:1]]) if query]
        lists = [line_queries(item['want'], era, region) for _, item in options]
        more = [queries[turn] for turn in range(3) for queries in lists if turn < len(queries)]
        more = [query for query in dict.fromkeys(more) if query not in own][:LINE_QUERIES]
        asked = []
        for query, extra in [*((query, False) for query in own), *((query, True) for query in more)]:
            if extra and scarce and len(found) >= CANDIDATES // 2:
                break  # A library with few searches an hour: the sentence searches only where the main one found little.
            asked.append(query)
            try:
                for clip in _search(library, query, extra):
                    found.setdefault(clip['id'], clip)
            except Exception as exc:  # noqa: BLE001 - no stock for this segment: its pictures stay
                log.info('Stock search failed: %s', exc)
        row = {'segment': number, 'queries': asked, 'found': len(found), 'passed': 0, 'used': 0}
        if report is not None:
            report.append(row)
        with lock:
            fresh = [clip for clip in found.values() if clip['id'] not in used and not unfit(clip, genre)]
        if not fresh:
            continue
        thumbs = {}
        with ThreadPoolExecutor(max_workers=6, thread_name_prefix='stock-thumbs') as pool:
            for clip, data in zip(fresh[:CANDIDATES], pool.map(lambda clip: _thumbnail(library, clip), fresh[:CANDIDATES])):
                if data:
                    thumbs[clip['id']] = (clip, data)
        if not thumbs:
            continue
        pairs, odd = [], set()
        if any(item['wild'] for _, item in options):
            try:
                flags = modern_sights(matcher, [data for _, data in thumbs.values()])
                odd = {key for key, flag in zip(thumbs, flags) if flag}
            except Exception:  # noqa: BLE001 - the frames are checked again before a clip is used
                log.info('The stock previews could not be checked for modern things', exc_info=True)
        try:  # What each preview shows (other_thing), whatever it was searched for.
            sights = dict(zip(thumbs, np.asarray(matcher.logits([data for _, data in thumbs.values()], [label for label, _ in SIGHTS]), np.float64)))
        except Exception:  # noqa: BLE001 - the frames are checked again before a clip is used
            log.info('The stock previews could not be checked for what they show', exc_info=True)
            sights = {}
        for index, item in options:
            misses = near_misses(item['want'])
            twins = list(item['twins'] or ())
            table = matcher.logits([data for _, data in thumbs.values()], [item['want'], *misses, *twins])
            for scores, (clip, data) in zip(table, thumbs.values()):
                if item['wild'] and clip['id'] in odd or uninvited(item['want'], clip):
                    continue
                if fault is not None and fault(item, clip):
                    continue
                if clip['id'] in sights and other_thing(item['want'], float(scores[0]), sights[clip['id']]):
                    continue
                margin = scores[0] - scores[1:1 + len(misses)].max() if misses else MARGIN
                # A shot of an old film was cut to its own first and last picture: no shaky start, no fade.
                room = 0.3 if clip.get('real_film') else SKIP + 1.0
                long_enough = float(clip.get('duration') or 0) >= item['seconds'] + room
                period = not twins or scores[-2] - scores[-1] >= PERIOD_GAP  # Looks like its period, not today.
                if scores[0] >= (film_floor(item['want'], sights.get(clip['id'])) if clip.get('real_film') else FLOOR + 2.0) and margin >= MARGIN and long_enough and period:
                    pairs.append((float(scores[0]) + float(clip.get('bonus') or 0.0), index, clip, data))
        row['passed'] = len(pairs)
        pairs = in_order(pairs)  # The best fit first; equal fits in sentence and search order.
        limit = len(options) if per_segment is None else per_segment
        taken, failed, tried = set(), 0, set()
        for _, index, clip, data in pairs:
            if len(taken) >= limit or len(chosen) >= allowed or failed >= tries or (stop is not None and stop.is_set()):
                break
            if index in taken:
                continue
            with lock:
                if clip['id'] in used:
                    continue
                used.add(clip['id'])
            tried.add(clip['id'])
            made = _try_clip(library, matcher, sentences[index], clip, data, fault)
            if made is not None:
                chosen[index] = made
                taken.add(index)
            else:
                failed += 1
        row['used'] = len(taken)
        # What passed the preview check but was never tried (the share, the per-segment limit or the tries ran
        # out): the AI-run guard tries these first (take_spare), with no new search.
        row['spare'] = [{'line': index, 'score': round(fit_score, 3), 'clip': clip}
                        for fit_score, index, clip, _ in pairs
                        if index not in taken and clip['id'] not in tried][:SPARE]
    return chosen


def in_order(pairs: list[tuple]) -> list[tuple]:
    """(fit, sentence, clip, preview) rows, the best fit first. Of old films that fit a sentence about equally well (FILM_NEAR) the
    shortest goes first: the few long shots there are stay free for the long sentences. Two storm lines had used both long shots of
    the rough sea, and the huge wave of the story was painted."""
    best: dict = {}
    for fits, index, clip, _ in pairs:
        if clip.get('real_film'):
            best[index] = max(fits, best.get(index, fits))

    def key(pair) -> tuple[float, float]:
        fits, index, clip, _ = pair
        if clip.get('real_film') and fits > best[index] - FILM_NEAR:
            return -best[index], float(clip.get('duration') or 0.0)
        return -fits, float('inf')  # At the same fit a real film goes before a stock clip.
    return sorted(pairs, key=key)


def _sentences(chapter: dict, era: str = '', recent: bool = False, genre: str = 'explainer', region: str = '') -> list[dict]:
    """One row per sentence of a chapter: its segment, words, picture description, spoken seconds and period, and
    what a clip for it must not show (contradiction): wild (a natural scene in the past or in a fear story: nothing
    modern), empty (nobody in it), rounded (no alpine peaks)."""
    before = imagegen.RECENT_BEFORE if recent else imagegen.PAST_BEFORE
    sentences = []
    for number, segment in enumerate(chapter['segments']):
        described = segment.get('pictures') or []
        for position, line in enumerate(segment['lines']):
            want = described[min(position, len(described) - 1)] if described else segment.get('visual') or ''
            twins = period_twins(want, era, before) if recent else period_twins(want, era)
            sentences.append({'segment': number, 'line': line, 'want': want,
                              'seconds': len(line.split()) / WORDS_PER_SECOND, 'twins': twins,
                              **must_not_show(line, want, genre=genre, era=era, region=region, past=bool(twins))})
    return sentences


def must_not_show(line: str, want: str, *, genre: str = 'explainer', era: str = '', region: str = '', past: bool = False) -> dict:
    """What a clip for a sentence must not show, for contradiction: wild (nothing modern), empty (nobody), rounded (no alpine
    peaks); in a fear story also fallen (no whole tent), tent (nobody in it) and old (no puffer jackets)."""
    scene, fear = str(want or ''), genre == 'fear'
    nature, tent = bool(NATURE.search(scene)), fear and bool(imagegen.TENT.search(scene))
    return {'wild': nature and not BUILT.search(scene) and (past or fear),
            'empty': bool(EMPTY.search(scene)) or imagegen.said_empty(line, scene),
            'rounded': nature and bool(ROUNDED.search(f'{region} {scene}')),
            'fallen': tent and bool(imagegen.FALLEN.search(imagegen.match_state(line, scene))),
            'tent': tent and not imagegen.ANYONE.search(f'{line} {scene}'),
            'old': fear and imagegen.is_past(imagegen.period_of(scene) or era, HISTORIC_BEFORE)}


def _try_clip(library, matcher, sentence: dict, clip: dict, data: bytes, fault=None) -> dict | None:
    """Download a clip that passed the preview check and check the frames that would be shown (and its period):
    the clip ready to show, or None when it fails or cannot be downloaded."""
    try:
        file = str(library.download(clip))
    except Exception as exc:  # noqa: BLE001
        log.info('Stock download failed: %s', exc)
        return None
    skip = 0.0 if clip.get('real_film') else SKIP
    frames = frames_from(file, skip, sentence['seconds'])
    verdict = matcher.judge(sentence['want'], [data, *frames], tags=clip.get('about') or '')
    floor = FILM_FLOOR
    if clip.get('real_film') and STORM_SEA.search(sentence['want']):
        try:
            floor = film_floor(sentence['want'], np.median(np.asarray(matcher.logits(list(frames), [label for label, _ in SIGHTS]), np.float64), axis=0))
        except Exception:  # noqa: BLE001 - then the strict limit stays
            log.info('The frames of %s could not be checked for a rough sea', clip['id'], exc_info=True)
    if verdict['fits'] and clip.get('real_film') and verdict.get('score') is not None and float(verdict['score']) < floor - FILM_SLACK:
        verdict = {**verdict, 'fits': False, 'contradicts': 'its frames do not look like the picture'}
    if verdict['fits'] and len(frames) >= 3 and sentence['twins']:
        try:
            verdict = {**verdict, 'period': in_period(matcher, [data, *frames], sentence['twins'])}
        except Exception:  # noqa: BLE001 - a clip whose period cannot be checked is not used in a past story
            log.info('The period check of stock clip %s failed', clip['id'], exc_info=True)
            verdict = {**verdict, 'period': {'fits': False}}
        verdict['fits'] = verdict['period']['fits']
    if verdict['fits'] and len(frames) >= 3:
        try:
            wrong = contradiction(matcher, sentence, data, frames)
        except Exception:  # noqa: BLE001 - as with the period: what cannot be checked is not used
            log.info('Stock clip %s could not be checked against its sentence', clip['id'], exc_info=True)
            wrong = 'it could not be checked'
        if wrong:
            verdict = {**verdict, 'fits': False, 'contradicts': wrong}
    if verdict['fits'] and len(frames) >= 3 and fault is not None:
        wrong = fault(sentence, clip, frames, matcher)
        if wrong:
            verdict = {**verdict, 'fits': False, 'contradicts': wrong}
    if verdict['fits'] and len(frames) >= 3:
        file = polished(library, clip, file)
        return {**clip, 'file': file, 'skip': max(skip, sharp_from(file)) if clip.get('real_film') else skip, 'fit': verdict}
    log.info('Stock clip %s did not pass the frame check: %s', clip['id'], verdict)
    return None


def sharp_from(path, *, most: float = 1.5) -> float:
    """Seconds from the start of a clip until its picture is there. Old films go from scene to scene by blending: the first second of such
    a shot is two pictures at once, and one of them opened a video as a grey blur (29 December 2026). 0 when it starts sharp, or cannot be read."""
    video = cv2.VideoCapture(str(path))
    try:
        rate = video.get(cv2.CAP_PROP_FPS) or 30.0
        length = (video.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0) / rate
        detail, step = [], max(1, round(rate / 10))
        for number in range(int(min(length, most + 1.7) * rate)):
            if number % step:
                if not video.grab():
                    break
                continue
            good, picture = video.read()
            if not good:
                break
            high, wide = picture.shape[:2]
            small = cv2.cvtColor(cv2.resize(picture[high // 8:high - high // 8, wide // 8:wide - wide // 8], (360, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            detail.append(float(np.abs(cv2.Laplacian(small, cv2.CV_32F)).mean()))
    finally:
        video.release()
    first = int(most * rate / step)
    if len(detail) < first + 4 or detail[0] >= 0.8 * float(np.median(detail[first:])):
        return 0.0
    usual = float(np.median(detail[first:]))
    at = next((number for number, value in enumerate(detail[:first]) if value >= 0.8 * usual), first) * step / rate
    return round(at, 3) if at <= length / 3 else 0.0


def polished(library, clip: dict, file: str) -> str:
    """The better copy of a clip that is really going to be shown, where its library has one (oldfilm.OldFilm.polish: the
    original scan of an old film), else the file as it is."""
    try:
        polish = getattr(library, 'polish', None)
        return str(polish(clip, file)) if polish is not None else file
    except Exception:  # noqa: BLE001 - the copy that passed the check is good enough
        log.info('The better copy of clip %s could not be had', clip.get('id'), exc_info=True)
        return file


def take_spare(library, matcher, chapter: dict, report: list, places, used: set, lock, *, era: str = '',
               recent: bool = False, tries: int = TRIES, stop=None, genre: str = 'explainer',
               region: str = '', fault=None) -> dict[int, dict]:
    """{sentence: clip} for one sentence of places (the best placed first) from the clips the first search found
    for it that passed the preview check but were never tried (the report rows' 'spare'). No new search: the
    same frame and period checks as pick_stock, at most `tries` failures. {} when none passes."""
    places = list(places or ())
    if library is None or matcher is None or not places:
        return {}
    spare = {}
    for row in report or ():
        for item in row.get('spare') or ():
            if item.get('line') in places and isinstance(item.get('clip'), dict):
                spare.setdefault(item['line'], []).append(item)
    if not spare:
        return {}
    sentences = _sentences(chapter, era, recent, genre, region)
    failed = 0
    for place in places:
        for item in sorted(spare.get(place, ()), key=lambda item: -float(item.get('score') or 0.0)):
            if failed >= tries or (stop is not None and stop.is_set()):
                return {}
            clip = item['clip']
            with lock:
                if clip.get('id') in used:
                    continue
                used.add(clip.get('id'))
            data = _thumbnail(library, clip)
            made = (_try_clip(library, matcher, sentences[place], clip, data, fault)
                    if data and place < len(sentences) and not (fault is not None and fault(sentences[place], clip)) else None)
            if made is not None:
                return {place: made}
            failed += 1
    return {}


def _thumbnail(library, clip: dict) -> bytes | None:
    try:
        return library.thumbnail(clip)
    except Exception:  # noqa: BLE001 - a clip without a preview picture is simply not considered
        return None
