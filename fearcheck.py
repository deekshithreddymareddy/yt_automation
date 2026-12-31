"""Free, local honesty and safety lint for fear videos (true crime, ghost stories, legends).

Claude is told the channel rules in the prompts; this module checks what came back, for free, before it is
voiced, painted or posted. Every check returns plain problems worded so they can be sent back to Claude once
and shown to the creator. Hard problems block (a retry, then the caller drops or fixes the item); soft ones are
notes. Nothing here reads files, calls the network or keeps state.

Why each rule exists is in the fear build plan, section 4: YouTube's ad-friendly, harassment, clickbait and
synthetic-content policies, and the risk of implying that a living, uncharged person did it.
"""
from __future__ import annotations

import re

# The description line for every fear video (plan rule 14: AI pictures must not pass for real photos).
DISCLAIMER = ('Based on public records. The pictures are AI illustrations and stock footage, '
              'not photos of the real people or places.')
# The same line for a video that also shows real archive pictures: the one above would be untrue there.
REAL_DISCLAIMER = ('Based on public records. Some pictures are AI illustrations or stock footage; '
                   'the real archive pictures are credited.')
# ...and when it shows photos taken long after the story: nobody may take today's landing steps for a photo of that day.
MODERN_PHOTOS = 'Photographs of the places are modern unless a date is given, and some show the country nearby.'
# ...and when another ship, plane or room of the same kind stands in for one nobody photographed.
SAME_KIND = 'Where no picture of the real thing is known, one of the same kind is shown.'

# Wound, body-condition and gore words. "blood orange", "bloodline" and "blood type" are not gore.
GORE = re.compile(
    r"\b(?:blood(?:y|ied|stain(?:s|ed)?|-?soaked|-?spattered|spatter|bath|shed)?\b"
    r"(?![ -](?:orange|oranges|type|types|test|tests|pressure|sugar|bank|donor|donors|cells?|vessels?|relatives?"
    r"|relations?|brothers?|oath|feud|moon|line))"
    r"|gore|gory|gruesome|grisly|mutilat\w*|dismember\w*|decapitat\w*|behead\w*|disembowel\w*|entrails|intestines"
    r"|severed (?:heads?|hands?|limbs?|arms?|legs?|fingers?)"
    r"|(?:stab|gunshot|knife|bullet|head|fatal|deep|open|gaping|bleeding) wounds?|wounds\b|gash(?:es)?\b"
    r"|slit (?:her|his|their) throats?|throats? (?:was |were )?(?:slit|cut)"
    r"|(?:skull|head) (?:was )?(?:crushed|caved in|smashed|split open)|bludgeon\w*|hacked (?:to death|apart)"
    r"|butcher(?:ed|ing)|carved up|decompos\w*|rotting|putrid|maggots?|charred (?:body|bodies|remains|corpses?)"
    r"|corpses?|cadavers?|torsos?|body parts|bled out|bleeding out|(?:brains?|guts) (?:blown|spilled|splattered)"
    r"|blew (?:his|her|their) brains out)", re.I)
# Shock and hype words: saturated in the niche and named in the ad guidelines' "shocking" row.
HYPE = re.compile(
    r"\b(?:terrifying|horrifying|horrific|(?:bone|spine)[- ]chilling|chilling|disturbing(?! the peace)|disturbingly"
    r"|scariest|creepiest|most terrifying|shocking|shockingly|insane|unbelievable|you won['’]?t believe"
    r"|mind[- ]blowing|jaw[- ]dropping|nightmare fuel|sickening|messed up|craziest|most evil|pure evil"
    r"|blood[- ]curdling|hair[- ]raising|petrifying|will haunt you|can['’]?t unsee"
    r"|graphic(?! (?:designers?|design|novels?)))\b", re.I)
# "hell" and "damn" are allowed (quoted historical text uses them), so they are not listed.
PROFANITY = re.compile(
    r"\b(?:fuck\w*|motherf\w*|shit(?:s|ty|ting|ted|head)?|bullshit|bitch(?:es|ing|y)?|bastards?|assholes?"
    r"|arseholes?|goddamn\w*|god-damn\w*|cunts?|dickheads?|wankers?|twats?|piss(?:ed|ing)?|crap(?:py)?|wtf"
    r"|frickin\w*|freakin\w*)\b", re.I)
# Words that make a killer sound admirable (plan rule 7).
GLORIFY = re.compile(
    r"\b(?:evil genius|criminal genius|genius (?:killer|murderer)|mastermind|legendary (?:killer|murderer|serial killer)"
    r"|kill count|body count|high score|badass|iconic (?:killer|murderer)|manifesto|(?:greatest|best|perfect) killer"
    r"|celebrity killer|the perfect murder)\b", re.I)
# Words in a title or thumbnail that promise something the video must back up (plan rule 13).
CLAIM_WORDS = re.compile(
    r"\b(?:true|real|actual|genuine|unsolved|never solved|still open|never (?:been )?found|never seen again"
    r"|haunted|haunting|cursed|possessed|caught on (?:camera|tape|film)|on camera|footage|recording|proof|proven"
    r"|solved|cracked|case closed)\b", re.I)
# How a legend is attributed: the supernatural is never stated as fact.
LEGEND_WORDS = re.compile(
    r"\b(?:the story goes|stories? (?:say|said|tell)|locals? (?:say|said|claim\w*|believe\w*|tell|told|swear)"
    r"|legends?|legendary|reportedly|witnesses (?:say|said|claim\w*|report\w*|describ\w*)|according to|folklore"
    r"|it is said|it was said|is said to|was said to|are said to|were said to|rumou?r\w*|some (?:say|said|claim)"
    r"|people (?:say|said|claim\w*)|tales?|so the story|as the story)\b", re.I)
# How a real case is attributed: the record the facts come from.
RECORD_WORDS = re.compile(
    r"\b(?:police|court|records?|newspapers?|papers reported|coroner|inquest|investigators?|detectives?|the log"
    r"|logbook|log book|according to|reported|reports?|prosecutors?|trial|testif\w*|testimony|archives?|inquiry"
    r"|sheriff|constables?|autopsy|post-mortem|official|documents?|census|diary|letters?|telegrams?)\b", re.I)
# Putting the viewer in a real victim's place (plan rule 4).
YOU_AS_VICTIM = re.compile(
    r"\b(?:imagine\s+(?:you\b|you['’]re\b|your\b|yourself\b|being\b)|put yourself|picture yourself"
    r"|you are (?:her|him|them|the victim)\b|you['’]re (?:her|him|the victim)\b|in (?:her|his|their) shoes"
    r"|if you were (?:her|him|them|the victim)\b)", re.I)
# An answer to a mystery the record leaves open.
FAKE_SOLUTION = re.compile(
    r"\b(?:the killer was\b(?! never| not| still| not)|(?<!never )(?<!not )(?<!n['’]t )solved the (?:case|mystery)"
    r"|the truth (?:is|was) finally|(?<!never )(?<!not )finally explained|the mystery (?:was|is) (?:finally )?solved"
    r"|case closed|here['’]?s what really happened|what really happened (?:was|is)|we now know (?:who|what))", re.I)
# Creatures that may not appear in a picture unless the narration has them (plan 5.1).
MONSTER_WORDS = (r"demons?|demonic|monsters?|zombies?|skeletons?|skulls?|creatures?|black eyes|black-eyed"
                 r"|ghost faces?|apparition faces?|devils?|ghouls?|werewol(?:f|ves)|vampires?|fangs|glowing red eyes")
MONSTER = re.compile(rf"\b(?:{MONSTER_WORDS})\b", re.I)
# Never on a fear thumbnail (plan 7.1): shock words, unprovable claims and question marks.
THUMB_BANNED = re.compile(
    r"\b(?:terrifying|horrifying|disturbing|shocking|real|proof|caught on camera|scariest|creepiest|chilling"
    r"|insane|exposed|unbelievable|graphic|gruesome|evil)\b|\?", re.I)
# How segment 4 of a fear opening turns (plan 2.4).
FEAR_TURN_START = re.compile(r"^\W*(?:(?:but|then|that['’]?s when|except|nobody|no one|until)\b|at \d)", re.I)
# A year or a month: the "when" a fear opening must give in its first 32 s (plan 2.4).
DATE_WORDS = re.compile(r"\b(?:1[5-9]\d\d|20[0-2]\d)s?\b|\b(?:January|February|March|April|May|June|July|August"
                        r"|September|October|November|December)\b")

# Picture-only patterns (section 5.2): violence in use, bodies, children, people, writing.
WEAPON_USE = re.compile(
    r"\b(?:stabb\w*|shot dead|shooting|strangl\w*|knife (?:raised|in)|gun (?:pointed|aimed)|axe (?:raised|swung)"
    r"|(?:holding|wielding|raising|pointing) (?:a|the) (?:knife|gun|axe|rifle|pistol|revolver|hatchet|shotgun)"
    r"|weapons? in use)\b", re.I)
# "a body of water" and "a body of evidence" are not bodies.
NOT_A_BODY = r"(?:water|work|evidence|knowledge|research|literature|law|opinion|proof|text|data)\b"
BODY = re.compile(
    r"\b(?:corpses?|dead (?:body|bodies|man|men|woman|women|girl|boy|child|children)|lying lifeless|lifeless body"
    rf"|bod(?:y|ies) (?:of (?!(?:the )?{NOT_A_BODY})|on\b|in\b|lying|was found|were found|floating)"
    rf"|(?:her|his|their|a|the) bod(?:y|ies)\b(?! of (?:the )?{NOT_A_BODY})"
    r"|noose|hanged|hanging body|crime[- ]scene photos?|autopsy|morgue|mortuary)", re.I)
CHILD = re.compile(r"\b(?:child|children|child['’]s|girls?|boys?|kids?|bab(?:y|ies)|toddlers?|infants?"
                   r"|schoolgirls?|schoolboys?)\b", re.I)
PERSON = re.compile(
    r"\b(?:wom[ae]n|m[ae]n|persons?|people|detectives?|officers?|figures?|keepers?|guards?|witness(?:es)?|lady|ladies"
    r"|gentlem[ae]n|sailors?|fisherm[ae]n|priests?|nuns?|soldiers?|farmers?|constables?|policem[ae]n|strangers?"
    r"|couples?|famil(?:y|ies)|crowds?|victims?|suspects?|killers?|murderers?|husbands?|wives|wife|maids?"
    r"|servants?|doctors?|nurses?|travell?ers?|hikers?|drivers?|miners?)\b", re.I)
FACELESS = re.compile(
    r"\b(?:silhouett\w*|from behind|back to (?:the )?camera|back turned|in shadow|shadowy|distant|in the distance"
    r"|far away|far off|far\b|hands?|faceless|face hidden|face unseen|outline|obscured|half-seen|blurred)", re.I)
TEXT_THINGS = re.compile(r"\b(?:newspapers?|headlines?|signs?|signposts?|letters?|note with|notes?|documents?"
                         r"|posters?|diary|diaries|telegrams?)\b", re.I)
NO_WRITING = re.compile(r"\bno (?:readable )?writing\b|\bblank\b", re.I)
SUPERNATURAL = re.compile(
    r"\b(?:ghosts?|ghostly|apparitions?|phantoms?|poltergeists?|spectres?|specters?|spectral|wraiths?|banshees?"
    r"|demons?|demonic|possessed|cursed|curse|evil spirits?|restless spirits?|spirits? of the dead|haunted"
    r"|haunting|haunts)\b", re.I)
RECORDING = re.compile(r"\b(?:recording|recorded|footage|tape|camera|photograph\w*|photos?|film\w*|video)\b", re.I)
NEVER_FOUND = re.compile(r"\b(?:never (?:been )?(?:found|seen again|recovered|located|identified|came back|returned)"
                         r"|without (?:a )?trace|no trace)\b", re.I)
YEAR = re.compile(r"\b(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                  r"\s+)?(?:1[5-9]\d\d|20[0-2]\d)s?\b", re.I)

# Plan and script fields that are not the story itself: the package, picture prompts and the people list.
NOT_STORY = frozenset(('title', 'thumbnail_text', 'thumbnail_ideas', 'description', 'tags', 'hashtags',
                       'pinned_comment', 'keyword', 'topic', 'promise', 'why_now', 'more_ideas', 'people',
                       'disclaimer', 'duties', 'visual', 'visual_alt', 'shots', 'pictures', 'alternatives',
                       'scene', 'genre', 'mood', 'resolution', 'wpm'))
# Who may not be named as if they did it: never convicted, and possibly alive.
UNCHARGED = ('suspect_never_charged', 'person_of_interest')
NUMBER_WORDS = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
                'sixteen seventeen eighteen nineteen').split()
TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()
MONTHS = ('january february march april may june july august september october november december').split()
# Thumbnail month words and the full month each stands for ("DEC 1900").
MONTH_OF = {**{name: name for name in MONTHS}, **{name[:3]: name for name in MONTHS}, 'sept': 'september'}
INDOOR = ('kitchen', 'bedroom', 'parlour', 'parlor', 'living room', 'hallway', 'corridor', 'attic', 'cellar',
          'basement', 'bathroom', 'study', 'office', 'cabin', 'farmhouse', 'house', 'hotel room', 'hotel',
          'church', 'chapel', 'lighthouse', 'barn', 'shed', 'garage', 'apartment', 'inn', 'tavern', 'hall', 'room')
OUTDOOR = ('forest road', 'forest', 'woods', 'road', 'lane', 'field', 'riverbank', 'river', 'lake', 'loch',
           'beach', 'shore', 'cliff', 'moor', 'alley', 'street', 'park', 'garden', 'yard', 'cemetery',
           'graveyard', 'bridge', 'quarry', 'cave', 'island', 'swamp', 'marsh', 'desert', 'dock', 'harbour',
           'harbor', 'pier')
# A child of the story is never painted, and nothing is made up for it either: "a woman and a small child on a ship's deck" was painted
# as a modern shoe on concrete steps, for the captain's daughter of 1872 (28 December 2026). The scene stays, the child is left out of it.
_YOUNG = r"(?:child|children|girls?|boys?|kids?|bab(?:y|ies)|toddlers?|infants?|schoolgirls?|schoolboys?|daughters?|sons?)"
_WHOSE = (r"(?:(?:an?|the|his|her|their|its|one|two|three|four|five|six|some|several|many|few|both)\s+)?"
          r"(?:(?!(?:and|with|in|on|at|by|near|of|to|from|a|an|the)\b)[\w-]+\s+){0,3}?")
_BESIDE = r"(?:and|with|holding|carrying|leading|beside|behind|next to|as well as)"
CHILDS_OWN = re.compile(rf"\b{_WHOSE}(?:child|girl|boy|kid|baby|toddler|infant|schoolgirl|schoolboy)['\u2019]s\s+", re.I)
SCHOOL_OF = re.compile(r"\b(?:children|girls|boys|kids)['\u2019]s?\s+", re.I)
OF_A_CHILD = re.compile(rf"(?<!group)(?<!crowd)(?<!line)(?<!row)(?<!pair)(?<!photo)(?<!photograph)(?<!portrait)(?<!picture)(?<!face)(?<!silhouette)"
                        rf"(?<!figure)(?<!shape)(?<!class)\s+of\s+{_WHOSE}{_YOUNG}\b(?!['\u2019])", re.I)
AND_A_CHILD = re.compile(rf",?\s+{_BESIDE}\s+{_WHOSE}{_YOUNG}\b(?!['\u2019])", re.I)
CHILD_AND = re.compile(rf"\b{_WHOSE}{_YOUNG}\s*,?\s+(?:and|with|beside|behind|next to|holding the hand of)\s+(?=(?:an?|the|his|her|their|two|three)\s)", re.I)
PARENT = {'mother': 'a woman', 'father': 'a man', 'parents': 'a man and a woman', 'grandmother': 'an old woman', 'grandfather': 'an old man'}
IN_ARMS = re.compile(r"\s+(?:in|on) (?:her|his|their) (?:arms?|lap|shoulders?|back|hip|knees?)\b", re.I)
WHERE_IT_IS = re.compile(r"\b(?:in|on|at|by|near|beside|inside|outside|through|along|under|across|towards?|over|of|down|up|behind|into|against)\s+"
                         r"(?=((?:an?|the|his|her|their)\s+.+)$)", re.I)   # Looked at from every such word on: "of a boy on a beach".
FACES_HIDDEN = ', seen from behind, face hidden in shadow'


def script_text(script) -> str:
    """The spoken story as one string, from a plain string, a chapter, a list of chapters or a plan.

    Picture prompts, the package (title, thumbnails, tags) and the people list are left out, so a claim in the
    title can never be "supported" by the title itself and a name in plan['people'] is not "said".
    """
    if script is None:
        return ''
    if isinstance(script, str):
        return script
    if isinstance(script, dict):
        return ' '.join(script_text(value) for key, value in script.items() if key not in NOT_STORY)
    if isinstance(script, (list, tuple)):
        return ' '.join(script_text(item) for item in script)
    return ''


def said(found: re.Match) -> str:
    return ' '.join(found.group(0).lower().split())


def attributed(text: str, resolution: str | None) -> bool:
    """True when the text says where the story comes from: "the story goes" for a legend, the record otherwise."""
    words = LEGEND_WORDS if resolution == 'legend' else RECORD_WORDS
    return bool(words.search(text or ''))


def narration_flags(text: str, *, resolution: str | None = None) -> tuple[list[str], list[str]]:
    """What spoken words break the channel rules: (hard problems, soft problems).

    The caller decides how hard to be: chapter 1 and shorts block on hard problems, later chapters may treat
    them as notes (plan rule 2).
    """
    text = text or ''
    hard, soft = [], []
    found = GORE.search(text)
    if found:
        hard.append(f'it says "{said(found)}"; violence is implied, never described: give the cause of death in '
                    'one short factual sentence at most and show the aftermath, never wounds, blood or the body')
    found = HYPE.search(text)
    if found:
        hard.append(f'it says "{said(found)}"; no hype words: let the facts unsettle')
    found = YOU_AS_VICTIM.search(text)
    if found:
        hard.append(f'it says "{said(found)}"; never put the viewer in a real person\'s place: tell it in the '
                    'third person, as an outside narrator')
    if resolution == 'unsolved':
        found = FAKE_SOLUTION.search(text)
        if found:
            hard.append(f'it says "{said(found)}" but the case is unsolved; give what the evidence shows, '
                        'never an invented answer')
    if resolution == 'legend':
        found = SUPERNATURAL.search(text)
        if found and not LEGEND_WORDS.search(text):
            hard.append(f'it says "{said(found)}" as if it were fact; tell a legend as a legend ("the story goes", '
                        '"locals say", "witnesses claimed")')
    found = PROFANITY.search(text)
    if found:
        soft.append(f'it says "{said(found)}"; no profanity outside quoted historical text')
    found = GLORIFY.search(text)
    if found:
        soft.append(f'it says "{said(found)}"; never make a killer sound admirable: keep them almost anonymous')
    return hard, soft


def names_of(person: dict) -> list[str]:
    """The ways a person can be named: the full name, and the surname when it is distinctive enough."""
    full = ' '.join(str(person.get('name') or '').split())
    if not full:
        return []
    parts = [part for part in full.split() if part[:1].isupper()]
    names = [full]
    if len(parts) >= 2 and len(parts[-1].strip('.,')) > 3:
        names.append(parts[-1].strip('.,'))
    return names


def named(text: str, person: dict) -> bool:
    # Names are matched with their capital letter: "Brown" the surname, not "brown" the colour.
    return any(re.search(rf'(?<![\w-]){re.escape(name)}(?![\w-])', text) for name in names_of(person))


def may_not_be_named(person: dict) -> bool:
    living = str(person.get('living') or 'unknown').strip().lower()
    return person.get('role') in UNCHARGED and living in ('yes', 'unknown', '')


def people_flags(plan: dict, script) -> list[str]:
    """Hard problems: a possibly living person who was never charged is named in the story (plan rule 5)."""
    text = script_text(script)
    hard = []
    for person in (plan or {}).get('people') or []:
        if not isinstance(person, dict) or not may_not_be_named(person):
            continue
        if named(text, person) or person.get('named_in_script') is True:
            role = str(person['role']).replace('_', ' ')
            hard.append(f'it names {person.get("name")}, a {role} who may be alive and was never charged; leave '
                        'the name out and never suggest they did it, in words or pictures')
    return hard


def resolution_of(plan: dict | None) -> str | None:
    value = (plan or {}).get('resolution')
    return value if value in ('solved', 'unsolved', 'legend') else None


def claims(text: str, told: str, resolution: str | None) -> list[str]:
    """Claim words in one package text that the story does not back up (plan rule 13).

    A missing resolution skips the checks that need it; the supernatural-as-fact check always runs.
    """
    hard = []
    lower = (text or '').lower()
    if re.search(r'\b(?:real|true|genuine|actual|proven)\b(?:\W+\w+){0,2}?\W+(?:ghosts?|spirits?|hauntings?|demons?'
                 r'|poltergeists?|apparitions?|monsters?|curses?|possessions?|cryptids?|creatures?)\b'
                 r'|\b(?:ghosts?|spirits?|curses?|hauntings?|demons?) (?:are|is|was|were) real\b'
                 r'|\bproof of (?:ghosts?|the afterlife|the supernatural|spirits?|demons?)', lower):
        hard.append(f'"{text}" states the supernatural as fact; a legend is told as a legend')
    if resolution == 'legend' and re.search(r'\b(?:true|real|actual|genuine|really happened)\b', lower):
        hard.append(f'"{text}" calls a legend true or real; say "legend" or "the story" instead')
    if resolution and resolution != 'unsolved' and re.search(r'\b(?:unsolved|never solved|still open|open case)\b',
                                                             lower):
        hard.append(f'"{text}" says unsolved or still open, but the plan\'s resolution is {resolution}')
    if resolution and resolution != 'solved' and re.search(
            r'(?<!un)(?<!never )(?<!not )\bsolved\b|\bcracked\b|\bcase closed\b|\bcaught (?:a|the|his|her) killer\b',
            lower):
        hard.append(f'"{text}" says the case was solved, but the plan\'s resolution is {resolution}')
    if re.search(r'\bnever (?:been )?found\b|\bnever seen again\b', lower) and not NEVER_FOUND.search(told):
        hard.append(f'"{text}" says never found, but the story never says so')
    if re.search(r'\b(?:caught on (?:camera|tape|film)|on camera|footage|recording)\b', lower) \
            and not RECORDING.search(told):
        hard.append(f'"{text}" promises a recording, but the story has none')
    for word in ('haunted', 'haunting', 'cursed', 'possessed'):
        if re.search(rf'\b{word}\b', lower):
            stem = word[:5] if word.startswith('haunt') else word[:-2]
            if not re.search(rf'\b{stem}', told, re.I) or not LEGEND_WORDS.search(told):
                hard.append(f'"{text}" says {word}, but the story does not attribute it ("locals say")')
    if re.search(r'\b(?:proof|proven)\b', lower) and (resolution != 'solved'
                                                      or not re.search(r'\b(?:proof|proved|proven|evidence)\b',
                                                                       told, re.I)):
        hard.append(f'"{text}" promises proof the story does not give')
    return hard


def number_forms(number: int) -> list[str]:
    forms = [str(number)]
    if 0 <= number < 20:
        forms.append(NUMBER_WORDS[number])
    elif 20 <= number < 100:
        tens = TENS[number // 10 - 2]
        forms += [tens] if number % 10 == 0 else [f'{tens}-{NUMBER_WORDS[number % 10]}',
                                                   f'{tens} {NUMBER_WORDS[number % 10]}']
    return forms


def figure_flags(text: str, told: str) -> list[str]:
    """Numbers, times and months on a thumbnail must be ones the story states."""
    hard, lower = [], told.lower()
    for clock in re.findall(r'\b(\d{1,2})[:.](\d{2})\b', text):
        hour, minute = (int(part) for part in clock)
        exact = re.search(rf'\b{hour}[:.]{minute:02d}\b', lower)
        spoken = any(re.search(rf'\b{re.escape(form)}\b', lower) for form in number_forms(hour)) and \
            any(re.search(rf'\b{re.escape(form)}\b', lower) for form in number_forms(minute))
        if not exact and not spoken:
            hard.append(f'the thumbnail says {clock[0]}:{clock[1]}, a time the story never gives')
    rest = re.sub(r'\b\d{1,2}[:.]\d{2}\b', ' ', text)
    for digits in re.findall(r'\b\d+\b', rest):
        if not any(re.search(rf'\b{re.escape(form)}\b', lower) for form in number_forms(int(digits))):
            hard.append(f'the thumbnail says {digits}, a figure the story never gives')
    for word in re.findall(r'[a-z]+', text.lower()):
        month = MONTH_OF.get(word)
        if month and not re.search(rf'\b(?:{month}|{month[:3]})\b', lower):
            hard.append(f'the thumbnail says {word.upper()}, a month the story never gives')
    return hard


def monster_stem(word: str) -> str:
    word = ' '.join(word.lower().split())
    if word.endswith('ic') and len(word) > 5:
        return word[:-2]
    if word.endswith('ves'):
        return word[:-3]
    if word.endswith('-eyed'):
        return word[:-5]
    return word[:-1] if word.endswith('s') else word


def in_story(word: str, told: str) -> bool:
    return bool(re.search(rf'\b{re.escape(monster_stem(word))}', told, re.I))


def claim_flags(title: str, thumb_texts, script, plan: dict) -> list[str]:
    """Hard problems in the package: claims, figures, monsters or names the video does not back up."""
    told, resolution = script_text(script), resolution_of(plan)
    hard = claims(title or '', told, resolution)
    people = [person for person in (plan or {}).get('people') or [] if isinstance(person, dict)]
    for text in [str(text) for text in thumb_texts or [] if text]:
        hard += claims(text, told, resolution)
        for pattern, why in ((THUMB_BANNED, 'is never on a fear thumbnail'), (GORE, 'is a gore word'),
                             (PROFANITY, 'is profanity'), (HYPE, 'is a hype word')):
            found = pattern.search(text)
            if found:
                hard.append(f'the thumbnail text "{text}" says "{said(found) or "?"}", which {why}')
        for found in MONSTER.finditer(text):
            if not in_story(found.group(0), told):
                hard.append(f'the thumbnail text "{text}" shows "{said(found)}", which the story never has')
        for person in people:
            if any(name.lower() in text.lower() for name in names_of(person)):
                hard.append(f'the thumbnail text "{text}" names {person.get("name")}; never put a real '
                            'person\'s name on a thumbnail')
        hard += figure_flags(text, told)
    return list(dict.fromkeys(hard))


def title_flags(title: str, plan: dict, script) -> tuple[list[str], list[str]]:
    """What is wrong with a fear title: (hard problems, soft problems), plan section 7.3."""
    title = ' '.join(str(title or '').split())
    told, resolution = script_text(script), resolution_of(plan)
    hard, soft = [], []
    for pattern, why in ((GORE, 'no gore words'), (HYPE, 'no hype or shock words'), (PROFANITY, 'no profanity')):
        found = pattern.search(title)
        if found:
            hard.append(f'the title says "{said(found)}"; {why} in the title')
    hard += claims(title, told, resolution)
    if re.search(r'\bREAL\b', title):  # The prompt bans it outright: shouted, it reads as "this is real footage".
        hard.append('the title shouts "REAL"; name the who, where or what instead')
    for person in (plan or {}).get('people') or []:
        if isinstance(person, dict) and (person.get('role') == 'suspect_never_charged' or may_not_be_named(person)) \
                and named(title, person):
            hard.append(f'the title names {person.get("name")}, who was never charged; leave the name out')
    if not 35 <= len(title) <= 55:
        soft.append(f'the title has {len(title)} characters; write 35-55')
    capitals = [word for word in re.findall(r"[A-Za-z']+", title) if len(word) > 1 and word.isupper()]
    if len(capitals) > 1:
        soft.append(f'the title has {len(capitals)} ALL-CAPS words; use at most one')
    if '?' in title and not re.match(r'\W*what happened to\b', title, re.I):
        soft.append('the title asks a question; name the who, where or what instead')
    return hard, soft


def meta_flags(description: str, tags) -> list[str]:
    """Hard problems in the description and tags: policies cover them as much as the video (plan rule 3)."""
    hard = []
    fields = [('the description', description or '')] + [(f'the tag "{tag}"', str(tag)) for tag in tags or []]
    for where, text in fields:
        for pattern, why in ((GORE, 'a gore word'), (HYPE, 'a hype word'), (PROFANITY, 'profanity')):
            found = pattern.search(text)
            if found:
                hard.append(f'{where} says "{said(found)}", {why}; remove it')
    return hard


def package_flags(plan: dict, script) -> tuple[list[str], list[str]]:
    """Every package check at once (title, description, tags, thumbnail texts, names), without repeats."""
    plan = plan or {}
    texts = [plan.get('thumbnail_text')] + [idea.get('text') for idea in plan.get('thumbnail_ideas') or []
                                            if isinstance(idea, dict)]
    hard, soft = title_flags(plan.get('title') or '', plan, script)
    hard = hard + meta_flags(plan.get('description') or '', plan.get('tags') or [])
    hard += claim_flags(plan.get('title') or '', [text for text in texts if text], script, plan)
    hard += people_flags(plan, script)
    return list(dict.fromkeys(hard)), soft


def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or '').lower().replace('’', "'"))


def overlap(a: str, b: str, n: int = 4) -> float:
    """Share of a's n-word sequences that also appear in b (0.0-1.0): how much of a was already said in b."""
    first, second = words_of(a), words_of(b)
    grams = {tuple(first[index:index + n]) for index in range(len(first) - n + 1)}
    if not grams:
        return 0.0
    theirs = {tuple(second[index:index + n]) for index in range(len(second) - n + 1)}
    return len(grams & theirs) / len(grams)


def tidy(text: str) -> str:
    text = re.sub(r'\s+([,.:;])', r'\1', ' '.join(text.split()))
    text = re.sub(r'([,:;])(?:\s*[,:;])+', r'\1', text)
    return text.strip(' ,;:')


def place_in(scene: str) -> tuple[str, bool]:
    """The first place named in a scene, and whether it is indoors."""
    for place in INDOOR + OUTDOOR:
        if re.search(rf'\b{place}s?\b', scene, re.I):
            return place, place in INDOOR
    return 'room', True


def opening(era: str, region: str) -> str:
    stamp = ', '.join(part for part in (era, region) if part)
    return f'{stamp}: ' if stamp else ''


def own_place(scene: str) -> str:
    """The place of a scene in its own words ("a ship's deck, grey daylight"), or '' when it names none."""
    lead = YEAR.sub(' ', str(scene or ''))
    for found in WHERE_IT_IS.finditer(lead):
        place = tidy(found.group(1))
        if not (CHILD.search(place) or PERSON.search(place) or BODY.search(place) or GORE.search(place) or WEAPON_USE.search(place)):
            place = re.sub(r'^(?:his|her|their)\b', 'the', place, flags=re.I)
            return re.sub(r'^(?:an?|the) window\b', 'a window in an empty room', place, flags=re.I)
    return ''


def aftermath(scene: str, era: str, region: str) -> str:
    # The scene's own place and nothing else: an overturned chair or a dropped lantern would be a clue nobody ever found.
    if own_place(scene):
        return f'{opening(era, region)}{own_place(scene)}, nobody in sight'
    place, indoors = place_in(scene)
    return f'{opening(era, region)}an empty {place}{", a single lamp burning" if indoors else ""}, nobody in sight'


def without_child(scene: str, era: str, region: str) -> str:
    """The scene without the child in it (plan 5.1: never children): the grown-ups or the child's thing where it has any, else its place,
    empty. Nothing is added that the story does not have."""
    text = AND_A_CHILD.sub('', OF_A_CHILD.sub('', SCHOOL_OF.sub('', CHILDS_OWN.sub('a small ', IN_ARMS.sub('', scene)))))
    text = CHILD_AND.sub('', text)
    text = re.sub(rf"\b(?:(?:an?|the|his|her|their)\s+)?({'|'.join(PARENT)})\b(?!['\u2019])", lambda found: PARENT[found.group(1).lower()], text, flags=re.I)
    text = re.sub(r'\ba small small\b', 'a small', tidy(text))
    if not CHILD.search(text) and len(re.findall(r'[a-z]{3,}', text.lower())) >= 2:
        return text
    place = own_place(scene)
    return f'{opening(era, region)}{place}, nobody in sight' if place else \
        f'{opening(era, region)}an empty wooden chair beside a window, soft daylight, nobody in sight'


def without_monsters(scene: str, told: str) -> tuple[str, list[str]]:
    gone = []

    def swap(found: re.Match) -> str:
        word = found.group('monster')
        if in_story(word, told):
            return found.group(0)
        gone.append(word.lower())
        where = 'far down the corridor' if re.search(r'\b(?:corridor|hall|hallway|passage)\b', scene, re.I) \
            else 'far off in the shadows'
        return f'a blurred dark shape {where}'

    pattern = re.compile(rf'\b(?:(?:an?|the|some)\s+(?:[\w-]+\s+){{0,2}}?)?(?P<monster>{MONSTER_WORDS})\b',
                         re.I)
    scene = pattern.sub(swap, scene)
    return scene, gone


def era_first(scene: str, era: str, region: str) -> str:
    """Era and region open every picture prompt, so the painter dresses the scene in its time and place."""
    from imagegen import PERIOD, era_stamp, spans_years  # Here, not at the top: imagegen is heavy and this module is read alone.
    era = era_stamp(era)
    if era and spans_years(era) and PERIOD.search(scene):
        era = ''  # A story of many years ("1897 to 1939"): the scene says its own ("Early 1920s, Toronto, ...").
    stamp = []
    if era and not scene.casefold().startswith(era.casefold()):
        scene = tidy(re.sub(rf'(?:\b(?:in|during|on|circa)\s+)?{re.escape(era)}', ' ', scene, flags=re.I))
        stamp.append(era)
    parts = [part.strip() for part in region.split(',') if part.strip()]
    if parts and not any(part.casefold() in scene.casefold() for part in parts):
        stamp.append(region)
    return f'{", ".join(stamp)}, {scene}' if stamp else scene


def scene_safe(scene: str, script, era: str = '', region: str = '') -> tuple[str, list[str]]:
    """Rewrite one picture prompt so it is safe to paint: (the scene, what changed), plan section 5.2.

    The local painter ignores negative prompts (imagegen.GUIDANCE = 1.0), so safety is done by rewriting the
    positive prompt: aftermath instead of violence, the scene without its child, faces hidden,
    monsters only when the story has them, no readable writing, and the era and region first.
    """
    text = ' '.join(str(scene or '').split())
    era, region = ' '.join(str(era or '').split()), ' '.join(str(region or '').split())
    told, notes = script_text(script), []
    if era:
        from imagegen import era_stamp
        era = era_stamp(era)  # "1897 to 1939, disappearance in July 1937" -> "1897 to 1939": the prose is no time.
    when = era or (YEAR.search(text).group(0) if YEAR.search(text) else '')
    if GORE.search(text) or WEAPON_USE.search(text) or BODY.search(text):
        text = aftermath(text, when, region)
        notes.append('violence or a body: replaced with an empty aftermath scene')
    if CHILD.search(text):
        text = without_child(text, when, region)
        notes.append('a child: left out of the picture')
    text, gone = without_monsters(text, told)
    if gone:
        notes.append(f'"{gone[0]}" is not in the story: replaced with a blurred dark shape')
    elif MONSTER.search(text) and not FACELESS.search(text):
        text += ', half-seen in shadow'
        notes.append('a creature the story has: kept half-seen')
    if PERSON.search(text) and not FACELESS.search(text):
        text += FACES_HIDDEN
        notes.append('a person: shown from behind, face hidden')
    if TEXT_THINGS.search(text) and not NO_WRITING.search(text):
        text += ', with no readable writing'
        notes.append('writing: asked for none that can be read')
    placed = era_first(text, era, region)
    if placed != text:
        notes.append('era and region put first')
    return tidy(placed), notes
