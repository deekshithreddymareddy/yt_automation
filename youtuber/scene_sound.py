"""What a told story sounds like: the place a scene plays in, and what is done there.

soundstyle.ambience_for hears one picture at a time, by its title. In the story of a lost bomber (29 December 2026) that gave ocean waves to
the desert, because a photo was called "Great Sand Sea", a quiet room to flying bombers, because their film is labelled "archive film", and no
engine and no step in nine minutes. A told story knows better: every sentence has a description of what is to be seen, with its place
and its time. So here the description says where we are (places: an engine, wind over open ground, the sea, a jungle), the sentence says what
is done (deeds: steps on that ground, a call on the radio), and a place is heard until the story leaves it, not until the next cut.

Only words, no audio: rows() answers what soundstyle.add_ambience mixes. The recordings are real ones (tools/sound_library_build.py).
"""
from __future__ import annotations

import re
import zlib

import numpy as np

from youtuber import soundstyle

HOLD = 16.0           # A place goes on under this many seconds of pictures that do not say where they are: a portrait, a page of the diary.
SHORTEST = 2.5        # Less than this is a blip, not a place.
DEED_LONGEST = 7.0    # Steps and static are heard as they begin, and then left alone: under a whole paragraph they are a nuisance.
DEED_APART = 35.0     # Seconds between two of the same deed.
FADES = (0.9, 1.6)    # A place comes and goes slowly.
UNDER = {'strong': (15.5, 17.5), 'faint': (17.5, 20.0), 'deed': (14.5, 16.5), 'radio': (17.0, 19.0)}   # LU under the voice.
PLACES = ('plane', 'wind', 'sea', 'jungle', 'stream', 'forest_night', 'room', 'rain', 'fire', 'train', 'horses', 'traffic', 'crowd', 'clock')
DEEDS = ('ship', 'steps', 'steps_snow', 'steps_leaves', 'steps_wood', 'radio')


def _rx(*words: str) -> re.Pattern:
    return re.compile(r'\b(?:' + '|'.join(words) + r')\b', re.I)


# "Smooth sand shimmering like a calm open sea" is no sea, a lantern left burning is no fire, and the Sand Sea is a desert.
NOT_THERE = re.compile(r"\b(?:like|as if|as though|resembling) [^,.;]*|\b(?:lamps?|lanterns?|candles?|torch(?:es)?)\b[^,.;]{0,24}\bburning\b"
                       r"|\bburning (?:\w+ )?(?:lamps?|lanterns?|candles?)\b", re.I)
SAND_SEA = re.compile(r'\bsand[- ]seas?\b|\bseas? of (?:sand|dunes)\b', re.I)
FILM_LABEL = re.compile(r'^\s*archive film\b[^:]*:?', re.I)

PLANE = _rx('bombers?', r'b-\d+\w*', 'aircraft', 'air ?planes?', 'aeroplanes?', 'planes?', 'airliners?', 'biplanes?', 'cockpits?', 'propellers?', 'seaplanes?')
ON_THE_GROUND = _rx('wreck\\w*', 'crash(?:ed|es)?', 'parked', 'hangars?', 'museum', 'broken', 'burnt[- ]out', 'nose (?:art|seen)', 'of the nose', 'arrived', 'abandoned',
                    'model', 'blueprints?', 'tickets?', 'engine parts?')
JUNGLE = _rx('jungles?', 'rain ?forests?', 'swamps?', 'mangroves?')
STREAM = _rx('streams?', 'brooks?', 'creeks?', 'rapids', 'waterfalls?')
OPEN = _rx('deserts?', 'dunes?', 'sand plains?', 'gravel plains?', 'moors?', 'moorland', 'tundra', 'prairies?', 'steppes?', 'plains?', 'ridges?', 'summits?', 'cliffs?',
           'mountain ?tops?', 'snowfields?', 'glaciers?', 'ice sheets?', 'slopes?', 'mountains?', 'airfields?', 'runways?', 'sand')
AFLOAT = _rx('decks?', 'holds?', 'cabins?', 'forecastle', 'below decks', 'berths?', 'bunks?', 'masts?', 'sails', 'rigging')
VESSEL = _rx('ships?', 'vessels?', 'brigs?', 'brigantines?', 'schooners?', 'barques?', 'whalers?', 'aboard', 'at sea')
MODERN_SHIP = _rx('steamers?', 'steamships?', 'liners?', 'submarines?', 'tankers?', 'trawlers?', 'destroyers?', 'warships?', 'yachts?')
HOMES = _rx('houses?', 'farms?', 'farmhouses?', 'cottages?', 'gardens?', 'villages?', 'graveyards?', 'churchyards?', 'cemeter(?:y|ies)', 'lanes?', 'orchards?', '(?-i:fields?)', 'country roads?')   # Not Soluch Field.
COLD_OR_DRY = _rx('snow\\w*', 'frozen', 'ice', 'winter', 'deserts?', 'dunes?', 'sand', 'sea', 'ocean')
WINDY = _rx('blowing', 'wind(?!ows?|ing)\\w*', 'gusts?', 'sandstorms?', 'dust storms?', '(?:beneath|under|hanging from) an? (?:\\w+ ){0,3}parachute')
UNDER_SAIL = _rx('under (?:full )?sail', 'rowing boats?', 'rowboats?', 'lifeboats?')
STREET = _rx('streets?', 'avenues?', 'carriages?', 'town squares?')
INSIDE = _rx('staircases?', 'stairwells?', 'parlou?rs?', 'sofas?', 'beds?', 'jail', 'prison cells?', 'chapel')
DEATH = _rx('died', 'dead', 'die', 'dies', 'killed', 'bodies', 'drowned', 'murdered')   # No chatting crowd under it.
YEAR = re.compile(r'\b(1[6-9]\d\d|20\d\d)(?:s\b|\b)')

NOT_DONE = r"(?<!to )(?<!can )(?<!can't )(?<!could )(?<!couldn't )(?<!didn't )(?<!not )(?<!never )(?<!won't )"
ON = '(?:off|out|up|down|on|back|across|along|through|into|towards?|over|past|away|for|in|north|south|east|west|home)'
WALKS = re.compile(rf"\b(?:starts?|started|keeps?|kept|begins?|began|goes|went|go) (?:on )?walking\b|{NOT_DONE}\b(?:walks?|walked|hikes?|hiked|march(?:es|ed)?|creeps?|crept) "
                   rf"(?:(?:slowly|quietly|straight) )?{ON}\b|{NOT_DONE}\b(?:climbs?|climbed) (?:up|down|over|the (?:stairs|steps|hill|dune|path))\b|\bwalks and rests\b|\bon foot\b|\bfootsteps\b", re.I)
NO_WALK = re.compile(r"\bwalk\w* (?:you|us|me) through\b|\bwalk\w* (?:out|away) (?:on|from|with|of (?:the|a) (?:deal|trial|court|marriage|job))\b|\bclimb\w* (?:to|into the) (?:power|charts?)\b", re.I)
CALLS = re.compile(r"\b(?:on|over|by) the radio\b|\bradio(?:s|ed)\b|\b(?:calls?|called) (?:the|a) (?:\w+ )?(?:station|tower|base|coast ?guard)\b|\bdistress (?:call|signal)s?\b|\bmayday\b|\bmorse\b"
                   r"|\basks? for (?:a|the) (?:\w+ )?(?:reading|bearing|location|position)\b", re.I)
RADIO_SEEN = _rx('radio operators?', "radio operator['’]s", 'receiver dials?', 'headphones', 'radio rooms?', 'morse keys?')


def seen(text: str) -> str:
    """A description without what only sounds like a place."""
    return SAND_SEA.sub('sand dunes', NOT_THERE.sub(' ', soundstyle.NOT_THAT.sub(' ', FILM_LABEL.sub(' ', text or ''))))


def place(want: str) -> tuple[str, bool] | None:
    """(the sound of the place this description is set in, whether it is loud there), or None: it does not say."""
    text = seen(want)
    if PLANE.search(text) and not ON_THE_GROUND.search(text):
        return 'plane', True
    if WINDY.search(text):
        return 'wind', True
    for name, words in soundstyle.SOUND_WORDS:
        if name not in ('wind', 'sea') and words.search(text):
            return name, True
    if JUNGLE.search(text):
        return 'jungle', True
    if dict(soundstyle.SOUND_WORDS)['wind'].search(text):
        return 'wind', True
    if dict(soundstyle.SOUND_WORDS)['sea'].search(text) or UNDER_SAIL.search(text) or AFLOAT.search(text) and VESSEL.search(text):
        return 'sea', True
    if STREAM.search(text):
        return 'stream', True
    if soundstyle.INDOORS.search(text) or INSIDE.search(text):
        return 'room', False
    year = YEAR.search(want or '')
    if STREET.search(text) and year and not soundstyle.NIGHT.search(text):   # What went by in such a street in those years.
        return ('horses', False) if int(year[1]) < 1915 else ('traffic', False) if 1920 <= int(year[1]) < 1956 else None
    if OPEN.search(text):
        return 'wind', False
    if soundstyle.NIGHT.search(text) and not COLD_OR_DRY.search(text) and (soundstyle.FOREST.search(text) or HOMES.search(text)):
        return 'forest_night', False
    return None


def ground(want: str) -> str:
    """Whose steps they are: what this scene's people walk on."""
    text = seen(want)
    if re.search(r'\b(?:snow\w*|ice|frozen|glaciers?)\b', text, re.I):
        return 'steps_snow'
    if soundstyle.FOREST.search(text) or JUNGLE.search(text) or re.search(r'\bleaves\b', text, re.I):
        return 'steps_leaves'
    if soundstyle.INDOORS.search(text) or re.search(r'\b(?:stairs?|staircases?|floors?|floorboards|halls?|decks?|house)\b', text, re.I):
        return 'steps_wood'
    return 'steps'


def deed(say: str, want: str) -> str | None:
    """What is heard being done in this sentence, or None. Nobody is heard walking in a plane."""
    text, where = say or '', place(want)
    flying = bool(where) and where[0] == 'plane'
    if CALLS.search(text) or RADIO_SEEN.search(seen(want)) and not ON_THE_GROUND.search(want or ''):
        return 'radio'
    if WALKS.search(text) and not NO_WALK.search(text) and not flying:
        return ground(want)
    if where and where[0] == 'sea' and AFLOAT.search(want or '') and VESSEL.search(want or '') and not MODERN_SHIP.search(want or ''):
        return 'ship'
    return None


def _between(seed: str, *key, low: float, high: float) -> float:
    return low + (high - low) * (zlib.crc32('|'.join(map(str, (seed, *key))).encode()) % 1000) / 999


def rows(shots: list[dict], style: dict | None, *, seed: str = '', quiet=(), kinds=None) -> list[dict]:
    """The sounds of a told story, in the form of soundstyle.ambience_rows. shots, in video seconds: {'start', 'end', 'say', 'want' (the
    description of what is to be seen), 'chapter', 'kind'}. kinds: the sounds there are recordings for (None: all). quiet: windows with none."""
    if style is None:
        return []
    have = lambda name: kinds is None or name in kinds  # noqa: E731
    places, deeds, papers, last_page = [], [], [], -1e9
    for shot in sorted(shots, key=lambda row: float(row['start'])):
        start, end, want, say = float(shot['start']), float(shot['end']), shot.get('want') or '', shot.get('say') or ''
        if end <= start or shot.get('kind') in soundstyle.SILENT_KINDS:
            continue
        if shot.get('kind') in soundstyle.PAGE_KINDS and start - last_page >= 20 and len(papers) < 6 and soundstyle.get(style, 'sound.sfx.document_paper.enabled', True):
            papers.append({'kind': 'paper', 'start': round(max(0.0, start - 0.1), 3), 'end': round(start + 0.65, 3), 'fade_in': 0.02, 'fade_out': 0.05, 'under': 16.0, 'strong': True})
            last_page = start
        found, chapter = place(want), shot.get('chapter')
        if found and found[0] == 'crowd' and DEATH.search(say):
            found = None
        if found and have(found[0]):
            last = places[-1] if places else None
            if last and last['kind'] == found[0] and last['chapter'] == chapter and start - last['end'] <= HOLD:
                last['end'], last['loud'] = max(last['end'], end), last['loud'] + (1 if found[1] else -1) * (end - start)
            else:
                if last and last['chapter'] == chapter and 0 < start - last['end'] <= HOLD:   # Until the story is somewhere else.
                    last['end'] = start
                places.append({'kind': found[0], 'start': start, 'end': end, 'loud': (1 if found[1] else -1) * (end - start), 'chapter': chapter})
        done = deed(say, want)
        same = next((row for row in reversed(deeds) if row['kind'] == done), None)
        if done and have(done) and (same is None or start - same['start'] >= DEED_APART) and (same is None or same['say'] != say):
            deeds.append({'kind': done, 'start': start, 'end': min(end, start + DEED_LONGEST), 'say': say})
        elif same is not None and same['say'] == say and same['end'] >= start - 0.05:   # The next picture of the same sentence.
            same['end'] = min(max(same['end'], end), same['start'] + DEED_LONGEST)
    out = []
    for row in places + deeds:
        if row['end'] - row['start'] < (SHORTEST if row in places else 1.5):
            continue
        name = 'radio' if row['kind'] == 'radio' else 'deed' if row in deeds else 'strong' if row['loud'] > 0 else 'faint'   # One gust does not make a storm of the whole scene.
        low, high = UNDER[name]
        fade = lambda side: round(_between(seed, side, row['kind'], round(row['start'], 1), low=FADES[0], high=FADES[1]) * (0.4 if name in ('deed', 'radio') else 1.0), 2)  # noqa: E731, B023
        lead = 0.0 if name in ('deed', 'radio') else 0.35   # The ear is there before the eye.
        out.append({'kind': row['kind'], 'start': round(max(0.0, row['start'] - lead), 3), 'end': round(row['end'] + lead, 3), 'fade_in': fade('in'), 'fade_out': fade('out'),
                    'under': round(_between(seed, row['kind'], round(row['start'], 1), low=low, high=high), 1), 'strong': name != 'faint'})
    return sorted(soundstyle.out_of(out + papers, quiet), key=lambda row: row['start'])


def share(found: list[dict], duration: float) -> float:
    """How much of the video has the sound of its place."""
    if not duration:
        return 0.0
    heard = np.zeros(int(duration * 10) + 1, bool)
    for row in found:
        if row['kind'] in PLACES:
            heard[int(row['start'] * 10):int(row['end'] * 10)] = True
    return float(heard.mean())
