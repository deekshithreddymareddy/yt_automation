"""Real pictures of the KINDS of things a story names: another brigantine, a kitchen of the 1890s, a dugout canoe, an oil lamp.

A lost bomber always had photos: the app knew to ask for other B-24s. The Mary Celeste had none: her lines asked Wikimedia Commons for
"Sarah", "Santa Maria" and "Dei Gratia" and got churches, singers and old maps, and nine of thirteen lines were painted (28 December
2026). Commons files its pictures by kind and time ("Carriages in the 1890s", "Historical images of sailing ships"), and one request
says which of fifty such names exist. This module only knows words: names(lines, years) is what to ask for, fits(...) whether a
picture found that way may stand on a line. archive.ArchiveFinder._gather_kinds does the asking and every check of a picture stays there.
"""
from __future__ import annotations

import re

WALK = 20        # Categories listed for a video, and
KEEP = 12        # pictures kept of each: chosen by words here, the best downloaded first; of old photos the picture check keeps out about half.
FEW = 3          # A category with fewer files is not worth a request.
BEFORE, AFTER = 45, 12   # A dated thing may be this much older than the story, or younger: a kitchen of 1870 in 1892, never one of 1930.
STREET_LIFE = {'street', 'crowd', 'harbour', 'streetcar', 'carriage', 'steamship', 'train'}   # People of that very day may be in these.
SHIPS = {'sailing ship', 'steamship', 'ship deck', 'ship cabin', 'lifeboat', 'rowing boat', 'submarine'}
ROOMS = {'staircase', 'hallway', 'kitchen', 'bedroom', 'parlour', 'ship cabin', 'courtroom', 'prison', 'hospital', 'cellar', 'attic'}   # In colour and without a date it is a room of today.
PAPERS = {'logbook', 'telegraph', 'letter'}   # A document IS the thing the line names.
LAST = 1975      # From here on everybody's own photos fill the categories, and the time is told by the picture check alone.

# (what the line's picture says, the plural names Commons may file it under, whether it has no date: a barrel is a barrel).
KINDS: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    ('sailing ship', r'\b(?:sailing ships?|sailing vessels?|brigantines?|schooners?|barques?|clippers?|brigs?|(?:two|three)[- ]masted|torn sails?|sails)\b',
     ('sailing ships', 'brigantines', 'barques', 'schooners'), False),
    ('steamship', r'\b(?:steamers?|steamships?|ocean liners?|passenger ships?|excursion (?:ship|boat)s?)\b', ('steamships', 'passenger ships', 'excursion boats'), False),
    ('ship deck', r"\b(?:ship(?:'s|\u2019s)? deck|decks? of|on deck|wooden deck|empty deck|(?:ship|vessel|boat)\w*\W+(?:\w+\W+){0,4}deck)\b", ('decks of sailing ships', 'forecastles', 'sailing ship elements'), True),
    ('ship cabin', r"\b(?:captain(?:'s|\u2019s) (?:cabin|quarters|table)|ship(?:'s|\u2019s)? cabins?|cabin (?:of|in|on) (?:a|the) (?:ship|vessel|brig\w*)|bunks?|below decks?)\b", ('ship cabins', 'ship interiors'), True),
    ('rowing boat', r'\b(?:row(?:ing)? ?boats?|small (?:wooden )?boats?|oars?|oarsm[ae]n|dinghy|whaleboats?)\b', ('rowing boats', 'rowboats', 'whaleboats'), True),
    ('lifeboat', r'\b(?:lifeboats?|davits?)\b', ('davits', 'lifeboats'), True),
    ('barrel', r'\b(?:barrels?|casks?|kegs?)\b', ('barrels',), True),
    ('logbook', r"\b(?:log ?books?|ship(?:'s|\u2019s) logs?)\b", ('logbooks',), True),
    ('navigation instrument', r'\b(?:compass(?:es)?|sextants?|chronometers?)\b', ('ship compasses', 'sextants', 'marine chronometers', 'compasses'), True),
    ('harbour', r'\b(?:harbou?rs?|wharf|wharves|quays?|docks?|dockside|piers?|seaports?)\b', ('ports and harbours in art', 'harbours', 'harbors', 'ports', 'docks', 'piers'), False),
    ('storm at sea', r'\b(?:storms? at sea|stormy seas?|heavy seas?|rough seas?|huge waves|(?:grey|gray) waves|gale)\b', ('sea storms', 'sea storms in art', 'seascapes'), True),
    ('open sea', r'\b(?:open (?:sea|ocean)|empty (?:\w+ )?(?:sea|ocean|horizon)|calm (?:sea|ocean)|(?:sea|ocean) horizon|atlantic|pacific)\b', ('seascapes', 'waves', 'sea'), True),
    ('street', r'\b(?:streets?|avenues?|cobbles\w*|sidewalks?|pavements?)\b', ('streets', 'street scenes'), False),
    ('carriage', r'\b(?:carriages?|hansom|buggy|buggies|horse[- ]drawn|wagons?|carts?)\b', ('carriages', 'horse-drawn carriages', 'horse-drawn vehicles', 'wagons'), False),
    ('streetcar', r'\b(?:streetcars?|trolley ?cars?|trams?|tramcars?)\b', ('trams', 'streetcars'), False),
    ('old car', r'\b(?:automobiles?|motor ?cars?|sedans?|old cars?|(?:police|parked|black) cars?|headlights?)\b', ('automobiles', 'cars'), False),
    ('train', r'\b(?:trains?|locomotives?|railway|railroad|rail(?:way|road) stations?|platform)\b', ('steam locomotives', 'trains', 'railway stations', 'rail transport'), False),
    ('parlour', r'\b(?:parlou?rs?|sitting rooms?|drawing rooms?|living rooms?|sofas?|settees?)\b', ('parlors', 'victorian interiors', 'drawing rooms', 'living rooms', 'antique furniture'), False),
    ('bedroom', r'\b(?:bedrooms?|iron beds?|unmade beds?|guest rooms?|nursery)\b', ('bedrooms', 'beds'), False),
    ('kitchen', r'\b(?:kitchens?|iron stoves?|cook(?:ing)? stoves?|dining (?:rooms?|tables?))\b', ('kitchens', 'dining rooms', 'kitchen stoves'), False),
    ('staircase', r'\b(?:stair\w*|banisters?|landing of)\b', ('wooden stairs', 'stairs', 'staircases'), True),
    ('hallway', r'\b(?:hallways?|corridors?|front door|doorways?|half-open door)\b', ('old doors', 'corridors', 'wooden doors'), True),
    ('hatchet', r'\b(?:axes?|hatchets?)\b', ('hatchets', 'axes'), True),
    ('courtroom', r'\b(?:courtrooms?|court ?room|jury|jurors?|witness stand|(?:judge|trial)\w*)\b', ('courtrooms', 'trials'), False),
    ('police', r'\b(?:police\w*|constables?|detectives?|squad room)\b', ('police', 'police stations', 'police officers'), False),
    ('prison', r'\b(?:prisons?|jails?|gaols?|prison cells?|cell doors?|barred windows?)\b', ('prison cells', 'prisons', 'jails'), False),
    ('cemetery', r'\b(?:cemeter\w+|graveyards?|churchyards?|headstones?|gravestones?)\b', ('gravestones', 'cemeteries', 'graveyards'), True),
    ('lamp', r'\b(?:oil lamps?|kerosene lamps?|lanterns?|gas ?lamps?|candles?|candlelight)\b', ('kerosene lamps', 'hurricane lamps', 'oil lamps', 'lanterns', 'candles'), True),
    ('telephone', r'\btelephones?\b', ('telephones', 'candlestick telephones', 'rotary dial telephones'), False),
    ('letter', r'\b(?:hand ?writ\w+|(?:old|a|the|her|his) letters?|writing a|manuscripts?|diar(?:y|ies)|notebooks?)\b', ('handwritten letters', 'handwriting', 'manuscripts'), True),
    ('engine room', r'\b(?:engine rooms?|boiler rooms?|boilers?|stokers?)\b', ('engine rooms', 'steam engines of ships'), False),
    ("ship's wheel", r"\b(?:ship(?:'s|\u2019s) wheel|helm|steering wheel of)\b", ("ship's wheels", 'helms'), True),
    ('smoke', r'\bsmoke\b', ('smoke',), True),
    ('telegraph', r'\b(?:telegraph|telegrams?|morse)\b', ('telegraph keys', 'telegraphy'), True),
    ('radio', r'\b(?:radio (?:sets?|receivers?|operators?|room|dials?)|receiver dial|wireless sets?|headphones?|headsets?)\b', ('radio receivers', 'radio equipment', 'military radios'), False),
    ('clock', r'\b(?:clocks?|pocket ?watch(?:es)?|wrist ?watch(?:es)?)\b', ('pocket watches', 'longcase clocks', 'wall clocks', 'wristwatches'), True),
    ('typewriter', r'\btypewriters?\b', ('typewriters',), True),
    ('revolver', r'\b(?:revolvers?|pistols?)\b', ('revolvers',), True),
    ('rifle', r'\b(?:rifles?|shotguns?|muskets?)\b', ('rifles', 'shotguns'), True),
    ('hospital', r'\b(?:hospitals?|hospital wards?|infirmary|asylums?|sanatori\w+)\b', ('hospitals', 'hospital wards', 'psychiatric hospitals'), False),
    ('fire', r'\b(?:firemen|firefighters?|fire (?:engine|brigade)s?|burning (?:building|house)s?)\b', ('firefighters', 'fire engines', 'fires'), False),
    ('crowd', r'\bcrowds?\b', ('crowds',), False),
    ('diver', r'\bdivers?\b|\bdiving (?:helmets?|suits?)\b', ('standard diving dress', 'diving helmets', 'divers'), False),
    ('telescope', r'\b(?:telescopes?|spyglass(?:es)?|binoculars)\b', ('spyglasses', 'telescopes', 'binoculars'), True),
    ('canoe', r'\b(?:canoes?|dugouts?|paddles?)\b', ('dugouts', 'canoes'), True),
    ('jungle', r'\b(?:jungles?|rain ?forests?)\b', ('rainforests', 'jungles'), True),
    ('campfire', r'\bcamp ?fires?\b|\bcamp (?:in|at|by|under|on)\b', ('campfires', 'campsites'), True),
    ('tent', r'\btents?\b', ('tents',), False),
    ('expedition', r'\b(?:expeditions?|explorers?)\b', ('expeditions', 'exploration'), False),
    ('mule', r'\b(?:mules?|pack animals?|pack horses?|donkeys?)\b', ('pack mules', 'mule trains', 'pack animals', 'mules'), True),
    ('sledge', r'\b(?:sledges?|sleds?|dog teams?|huskies)\b', ('dog sleds', 'dog sledding', 'sledges'), False),
    ('snow', r'\b(?:snow\w*|blizzards?)\b', ('snowstorms', 'blizzards', 'snowy landscapes', 'snow'), True),
    ('ice', r'\b(?:pack ice|icebergs?|glaciers?|sea ice|crevasses?)\b', ('icebergs', 'sea ice', 'pack ice', 'glaciers'), True),
    ('fog', r'\b(?:fog\w*|mists?|misty)\b', ('fog', 'fog at sea', 'mist'), True),
    ('forest', r'\b(?:forests?|woods|pine trees|tree line)\b', ('forests', 'coniferous forests', 'forest paths'), True),
    ('moonlight', r'\b(?:moonlit|moonlight|full moon|night sky|starry|stars)\b', ('moonlight', 'starry sky', 'night sky', 'full moon'), True),
    ('dirt road', r'\b(?:dirt roads?|dusty roads?|country roads?|gravel roads?|dusty tracks?|muddy (?:roads?|tracks?)|footpaths?)\b', ('dirt roads', 'unpaved roads', 'rural roads', 'footpaths'), True),
    ('cockpit', r'\bcockpits?\b', ('aircraft cockpits', 'cockpits'), False),
    ('airfield', r'\b(?:airfields?|airbases?|runways?|hangars?)\b', ('airfields', 'air bases', 'hangars'), False),
    ('parachute', r'\bparachut\w+\b', ('parachutes', 'parachuting', 'military parachuting'), False),
    ('submarine', r'\bsubmarines?\b', ('submarines',), False),
    ('mine', r'\b(?:mines?|mineshafts?|miners?|coal)\b', ('coal mining', 'mines', 'miners'), False),
    ('farm', r'\b(?:farms?|farmhouses?|barns?|haystacks?)\b', ('farms', 'barns', 'farmhouses'), False),
    # The small things a case turns on (30 December 2026: they were all painted). What carries somebody's own words or face (an album, a newspaper; a
    # diary has its own check, PAPERS) is not here: another man's page must never stand for his. Nor what tells whose side he was on or what he could pay (a cap, boots, a hat, a
    # wallet): among Wikimedia's peaked caps was one of a Nazi party, for an American lieutenant. Those come from the shelf, looked at by eye.
    ('footprints in snow', r'\bfoot ?prints?\b[^.]{0,40}\bsnow|\bsnow\w*\b[^.]{0,40}\bfoot ?prints?\b', ('footprints in snow',), True),
    ('suitcase', r'\b(?:suitcases?|valises?|(?:steamer|travell?ing|leather|wooden|old) trunks?)\b', ('suitcases', 'trunks (luggage)'), True),
    ('key', r'\b(?:(?:iron|brass|door|old|rusty|house|skeleton|cell) keys?|bunch of keys|ring of keys|keys? in (?:a|the|its) (?:lock|door))\b', ('keys', 'keys in locks'), True),
    ('padlock', r'\b(?:padlock\w*|door locks?|(?:iron|old|rusty|brass) locks?)\b', ('padlocks', 'door locks'), True),
    ('handcuffs', r'\b(?:handcuffs?|shackles?|manacles?|leg irons)\b', ('handcuffs', 'shackles'), True),
    ('medicine bottle', r"\b(?:(?:medicine|poison|pill|chloroform|apothecary|druggist'?s?|small glass|brown glass|green glass) (?:poison |medicine )?(?:bottles?|vials?)|vials?)\b",
     ('medicine bottles', 'apothecary bottles'), True),
    ('knife', r'\b(?:(?:kitchen|butcher|carving|hunting|pocket) ?kni(?:fe|ves)|straight razors?)\b', ('kitchen knives', 'straight razors'), True),
    ('shovel', r'\b(?:shovels?|spades?|pickaxes?)\b', ('shovels', 'spades', 'pickaxes'), True),
    ('doll', r'\bdolls?\b', ('porcelain dolls', 'dolls'), True),
    ('safe', r'\b(?:(?:iron|steel|bank|office|wall|open|heavy) safes?|strong ?box(?:es)?|bank vaults?)\b', ('safes', 'strongboxes', 'bank vaults'), True),
    ('candle', r'\bcandle(?:stick)?s?\b', ('candlesticks', 'candles'), True),
    ('cellar', r'\b(?:cellars?|basements?)\b', ('cellars', 'basements'), True),
    ('attic', r'\b(?:attics?|lofts?)\b', ('attics',), True),
    ('camp bed', r'\b(?:cots?|camp beds?|bunks?|bunk beds?)\b', ('camp beds', 'bunk beds'), True),
    ('well', r'\b(?:water|stone|old|deep|village|farm) wells?\b', ('water wells',), True),
    ('fireplace', r'\b(?:fireplaces?|hearths?)\b', ('fireplaces',), True),
)
TOLD = {name: re.compile(told, re.I) for name, told, _, _ in KINDS}
UNDATED = {name for name, _, _, any_time in KINDS if any_time}
CENTURY = re.compile(r'\b(1[5-9]|20)(?:th|st)[- ]century|\b(?:the )?(1[5-9]|20)(?:th|st) century', re.I)
OLD_BY_NAME = re.compile(r'^(?:Historical images|Engravings|Lithographs|Glass negatives|Daguerreotypes) of ', re.I)
# The word on which a page is shown: until the voice says it, the line is about whoever wrote it.
PAGE_SAID = re.compile(r"\b(?:diar(?:y|ies)|notebooks?|letters?|telegrams?|reports?|logs?|logbook|certificates?|testimony|confession|statement|pages?|postcards?|notes?)\b", re.I)
PAGE_WORDS = 8   # So many words before it are worth a cut to the man himself.
# What a category's own listing holds that is not the thing itself: a coat of arms with a ship on it, a model, a toy, a stamp.
# Things somebody holds or uses, which look different today; a photo that says the thing is old may stay (archive._no_room_of_today).
HAND_THINGS = re.compile(r"\b(?:axes?|hatchets?|hammers?|saws?|kni(?:fe|ves)|scissors|tools|shovels?|spades?|pitchforks?|guns?|pistols?|revolvers?|rifles?|cups|mugs?|bottles?|"
                         r"(?:tele)?phones?|cameras?|radios?|suitcases?|bags?|shoes|boots|hats?|coats?|dress(?:es)?|flashlights?|torches|cars|automobiles|trucks?|motorcycles?|"
                         r"bicycles?|televisions?|computers?|trunks|keys|(?:pad|door )locks|handcuffs|shackles|razors|pickaxes|dolls|safes|strongboxes|vaults|"
                         r"candles|candlesticks|camp beds|bunk beds|fireplaces|water wells)\b", re.I)
OLD_THING = re.compile(r"\b(?:museum\w*|antiques?|vintage|old|historic\w*|(?:1[5-9]|20)th[- ]century|1[5-9]\d\ds?|18\d\d|victorian|edwardian|medieval|traditional)\b", re.I)
NOT_IT = re.compile(r"\b(?:saving instruments|high[- ]speed|cargo parachutes?|air-?drop\w*|embroider\w*|beaded|beadwork|jewell?ed|gilded|ceremonial|models?|miniatures?|toys?|lego|stamps?|coins?|coats? of arms|logos?|icons?|diagrams?|drawings? of parts|plans?|maps?|signs?|menus?|tickets?|posters?|"
                    r"patents?|cross[- ]sections?|clip ?art|svg|charts?|museum guides?|re-?enact\w*|replicas?|cosplay|video game|screenshots?|contests?|festivals?|advertis\w*|adverts?|brochures?|bicycles?|bikes?|cars? park|reactors?|rockets?|facility|airports?|conferences?|cakes?|tattoos?|poker|cards?|book covers?|(?:graves?|tombs?|headstones?|gravestones?|mausoleum) of)\b", re.I)   # A stranger's name on the stone is not the family's.


# "Two worn leather wallets on a table under a lantern" is a picture of wallets: a lantern in the grass was shown for it.
ONLY_THE_LIGHT = re.compile(r"(?<=\w)[, ]+(?:(?:dimly |softly |faintly |barely |only )?(?:lit|lighted|illuminated|glowing) (?:only )?(?:by|with|from)|under|beneath|by|"
                            r"(?:in|by|against) the (?:\w+ )?(?:light|glow|flicker) of)\s+(?:(?:the|a|an|one|two|his|her|their|its|single) )?(?:[\w-]+ ){0,2}"
                            r"(?:oil lamps?|kerosene lamps?|lanterns?|gas ?lamps?|candles?|candlelight)\b", re.I)


def kinds_in(text: str) -> list[str]:
    """The kinds of things a line's picture names, in the order it names them: the first is what the picture is of. What only lights it
    is not one of them."""
    text = ONLY_THE_LIGHT.sub('', text or '')
    found = [(match.start(), name) for name, told in TOLD.items() if (match := told.search(text or ''))]
    return [name for _, name in sorted(found)]


def _name(noun: str) -> str:
    return noun[:1].upper() + noun[1:]


def names(pictures: list[str], years: list[int], most: int = 150) -> dict[str, str]:
    """{the name of a category: the kind it is for}, best first, for a video's picture descriptions. The kinds most lines name come first;
    of each, its own year, its ten years, its century, then old pictures of any date, and for a thing without a date the thing itself."""
    count: dict[str, float] = {}
    for text in pictures:
        for place, kind in enumerate(kinds_in(text)[:3]):
            count[kind] = count.get(kind, 0.0) + (1.0 if place == 0 else 0.4)
    first = min(years) if years else None
    rows: list[tuple[int, int, str, str]] = []
    for order, kind in enumerate(sorted(count, key=lambda name: -count[name])):
        nouns = next(names_ for name, _, names_, _ in KINDS if name == kind)
        for turn, noun in enumerate(nouns):
            asked = []
            if first and first < LAST:
                century = f'{(first - 1) // 100 + 1}th'
                asked += [f'{_name(noun)} in {first}', f'{_name(noun)} in the {first // 10 * 10}s', f'{century}-century {noun}', f'{_name(noun)} in the {century} century',
                          f'Historical images of {noun}', f'Black and white photographs of {noun}']
                if first < 1910:
                    asked += [f'Engravings of {noun}', f'Paintings of {noun}']
            asked.append(_name(noun))   # Of a thing with a date only its dated files are kept (in_time).
            rows += [(turn * 10 + place, order, name, kind) for place, name in enumerate(asked)]
    out: dict[str, str] = {}
    # Round by round: every kind gets its best names into the first request before any kind gets its third noun.
    for _, _, name, kind in sorted(rows, key=lambda row: (row[0] // 10, row[1], row[0])):
        out.setdefault(name, kind)
    return dict(list(out.items())[:most])


def worth(found: dict[str, int], asked: dict[str, str], walk: int = WALK) -> list[tuple[str, str]]:
    """Which of the categories that exist (found: name -> files) are listed: (name, kind). One of every kind first, then a second."""
    left = {kind: [name for name, for_kind in asked.items() if for_kind == kind and found.get(name, 0) >= FEW] for kind in dict.fromkeys(asked.values())}
    rows = []
    for turn in range(3):
        rows += [(names_[turn], kind) for kind, names_ in left.items() if len(names_) > turn]
    return rows[:walk]


def in_time(category: str, kind: str, year: int | None, years: list[int]) -> bool:
    """May a picture of this category, dated year (None: nobody says), stand in a story of years?"""
    if not years or min(years) >= LAST:
        return True
    low, high = min(years) - BEFORE, max(years) + AFTER
    decade = re.search(r'\b(1[5-9]\d\d)s?\b', category)
    if decade:
        return low <= int(decade.group(1)) <= high
    if kind in UNDATED:
        return True
    if year is not None:
        return low <= year <= high
    century = CENTURY.search(category)
    if century:
        return (min(years) - 1) // 100 + 1 == int(century.group(1) or century.group(2)) and min(years) % 100 >= 40
    return bool(OLD_BY_NAME.search(category)) and max(years) < 1940


def rank(title: str, kind: str, year: int | None, years: list[int], words, short_side: int) -> float:
    """How promising a picture of a category is by its words alone: what the lines talk about, near in time, large."""
    low = title.casefold()
    score = 1.5 * min(3, sum(1 for word in words if len(word) > 3 and re.search(rf'\b{re.escape(word.casefold())}', low)))
    score += 1.0 if TOLD[kind].search(title) else 0.0
    if year is not None and years:   # An old barrel before the one of a fair in 2016, in a story of long ago.
        score += max(0.0, 1.5 - abs(year - min(years)) / 40) if year < 1990 or min(years) >= 1990 else -0.5
    return score + min(1.0, short_side / 1600)


def fits(kind: str, picture: str) -> bool:
    """A picture of this kind may stand on a line only when its picture is OF such a thing: one of the first two things it names."""
    return kind in kinds_in(picture)[:2]
