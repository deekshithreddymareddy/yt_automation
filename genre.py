"""Which kind of video a niche gets: an explainer (every niche so far) or a fear story (true crime, ghosts, legends).

The choice is made once, when a run is submitted, and saved as run['genre'] and plan['genre']. Every module
reads it with of(), so a run or plan saved before genres existed is an explainer, exactly as it was made.
Each module keeps its own fear tables keyed by the genre string; the explainer path never changes.
"""
from __future__ import annotations

import re

GENRES = ('explainer', 'fear')
FEAR_MOODS = ('dread', 'suspense', 'eerie')
# Until a module has its own version of a fear mood it maps it through this (so no stage can crash another).
MOOD_FALLBACK = {'dread': 'mysterious', 'suspense': 'dramatic', 'eerie': 'mysterious'}

_FEAR = re.compile(r"\b(?:murder\w*|homicides?|killers?|killings?|serial killer\w*|true[- ]crime|cold cases?|"
                   r"unsolved|missing persons?|disappearances?|vanished|vanishings?|ghosts?|ghostly|haunt\w*|"
                   r"paranormal|poltergeists?|demons?|demonic|possessions?|exorcisms?|creepy|creepypasta|scary|"
                   r"horror|spooky|urban legends?|folklore|cryptids?|dark history|occult|cursed|curses?)\b", re.I)
# "Mystery" alone is not fear ("ocean mysteries", "the mystery of sleep"): only with a dark word beside it.
_MYSTERY = re.compile(r"\bmyster(?:y|ies|ious)\b", re.I)
_DARK_CONTEXT = re.compile(r"\b(?:crime|death|deaths|died|dead|dark|unexplained|strange|sinister|legend|legends|"
                           r"incident|tragedy|tragic|hikers|expedition)\b", re.I)
# Deaths that nobody explained are fear on their own ("mysterious deaths" is caught above, these without "mystery").
_DEATHS = re.compile(r"\b(?:unexplained|unsolved|strange|bizarre|eerie|tragic) deaths?\b|\bfound dead\b", re.I)
# Famous fear cases a creator may type as the whole niche ("Dyatlov Pass", "The Mary Celeste"): no fear word in them,
# so without this list they were made as upbeat explainers (review before the Dyatlov Pass run).
_CASES = re.compile(r"\b(?:dyatlov|mary celeste|flannan isles?|jack the ripper|black dahlia|zodiac killer|elisa lam|"
                    r"cecil hotel|roanoke colony|lost colony|amityville|enfield haunting|bell witch|somerton man|"
                    r"tamam shud|taman shud|hinterkaifeck|villisca|lizzie borden|d\.? ?b\.? cooper|bermuda triangle|"
                    r"mothman|skinwalkers?|isdal woman|lake bodom|yuba county five|sodder children|ourang medan|"
                    r"carroll a\.? deering|hopkinsville goblins?|kelly[- ]hopkinsville|overtoun bridge|dybbuk box|"
                    r"annabelle doll|robert the doll|winchester (?:house|mansion)|borley rectory|lemp mansion|"
                    r"waverly hills|aokigahara|slender ?man|la llorona|wendigos?|chupacabras?|jersey devil)\b", re.I)


def detect_genre(niche: str) -> str:
    """'fear' for true crime / ghost / legend niches, else 'explainer'. Free and local."""
    text = niche or ''
    if _FEAR.search(text) or _DEATHS.search(text) or _CASES.search(text):
        return 'fear'
    if _MYSTERY.search(text) and _DARK_CONTEXT.search(text):
        return 'fear'
    return 'explainer'


def resolve(choice: str | None, niche: str) -> str:
    """The creator's choice when it is a genre; 'auto' or nothing means the niche decides."""
    return choice if choice in GENRES else detect_genre(niche)


def of(plan_or_run: dict | None) -> str:
    """The genre of a plan or run. Anything saved before genres existed, or unreadable, is an explainer."""
    value = (plan_or_run or {}).get('genre') if isinstance(plan_or_run, dict) else None
    return value if value in GENRES else 'explainer'
