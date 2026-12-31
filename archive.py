"""Real archive pictures for fact-based videos (true crime, mysteries, history, facts), where they legally exist.

For each picture line of a video (the spoken sentence and, when there is one, the picture description) this
module looks for a real photo, document, newspaper page or map that shows what is being said, in keyless public
archives: Wikimedia Commons (and the Commons files of the story's English Wikipedia article), the Library of
Congress, Openverse, the Metropolitan Museum of Art and the Art Institute of Chicago (open access, CC0 only), the
NASA Image and Video Library, the Internet Archive (free licences and clearly pre-1930 American publications
only) and, when SMITHSONIAN_API_KEY is set, Smithsonian Open Access (CC0 only). Which archives are asked depends
on the kind of topic (topic_kind: a story, space, art, history, nature or general), so no request is wasted on an
archive that cannot hold the picture. A line gets a real picture only when a confident match exists; every other
line gets None and keeps its AI painting. The rule is "real where it exists, never a wrong real picture".

Every candidate passes, in order:
  1. the licence gate (licence_gate): public domain, PDM, PD-* templates, CC0, CC BY and CC BY-SA only, never a
     non-free or fair-use file, never an NC or ND licence, never an unknown one, and nothing credited to a news or
     photo agency (AP, Reuters, Getty, AFP, TASS, UPI, Corbis, Alamy, Shutterstock...);
  2. the safety gate (unsafe_words, then a SigLIP picture check after download): no corpses, autopsy, crime-scene
     victim photos, gore, executions or nudity; no portrait of a possibly living private person;
  3. matching (match scores): the line's names, places and key nouns in the file's title, description and
     categories (Russian and other Cyrillic text is transliterated), the story's era for lines about the story's
     events, the SigLIP sentence check, the resolution, the kind of picture the line can take (a map only for a
     line about a map...), and no duplicate (perceptual hash) used more than twice in a video.

Downloads are cached in outputs/archive_cache/<sha1>.jpg with a <sha1>.json sidecar (licence record, safety
result, scores). Only a generic User-Agent is sent, one request at a time per host, Retry-After and maxlag are
honoured. Nothing here calls Claude.

Public API (shorts use it through shortmaker.find_visuals; long videos: see the WIRING notes):
ArchiveFinder(...).plan_video(plan, lines) -> [Match | None], ArchiveFinder.match_line(...), credits(matches) -> str,
licence_gate, unsafe_words, topic_kind.

Real pictures first (REAL_TARGET: at least 70% of a long video's picture time is real): after the pictures that
name a line, plan_video fills the lines still empty by what a picture LOOKS like (ArchiveFinder.fill): the story's
own Commons categories first (a place does not age: the cliffs and the lighthouse may be photographed today, and
a small photo is enlarged for the screen), then a named place's and a neighbour's (the same coast, never another
landmark), then real stock photos (PixabayPhotos). photo_supply(title, article) says before a script is written
how many pictures a story has of its own; real_share(matches, lines) is the share reached; plan_video's report
carries it with a table by kind of source (report['sources'], report['real_share']).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import functools
import hashlib
import html
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
import urllib.parse

import cast
import kinds
from local_runtime import ROOT

log = logging.getLogger('archive')

USER_AGENT = 'LocalShorts/1.0 (archive image search)'
CACHE_DIR = ROOT / 'outputs' / 'archive_cache'
COMMONS_API = 'https://commons.wikimedia.org/w/api.php'
WIKIPEDIA_API = 'https://en.wikipedia.org/w/api.php'
LOC_SEARCH = 'https://www.loc.gov/{collection}/'
OPENVERSE_API = 'https://api.openverse.org/v1/images/'
# The Met retired /v1/search on 2026-10-01 (it answers 410 and names this one); objects are still /v1/objects/<id>.
MET_SEARCH = 'https://collectionapi.metmuseum.org/public/collection/v1.1/search'
MET_OBJECT = 'https://collectionapi.metmuseum.org/public/collection/v1/objects/{id}'
AIC_SEARCH = 'https://api.artic.edu/api/v1/artworks/search'
AIC_IMAGE = 'https://www.artic.edu/iiif/2/{id}/full/{width},/0/default.jpg'
AIC_PAGE = 'https://www.artic.edu/artworks/{id}'
NASA_SEARCH = 'https://images-api.nasa.gov/search'
NASA_PAGE = 'https://images.nasa.gov/details/{id}'
SMITHSONIAN_SEARCH = 'https://api.si.edu/openaccess/api/v1.0/search'
SMITHSONIAN_KEY = 'SMITHSONIAN_API_KEY'   # A free api.data.gov key in the environment; sent in a header, never logged.
IA_SEARCH = 'https://archive.org/advancedsearch.php'
IA_METADATA = 'https://archive.org/metadata/{id}'
IA_PAGE = 'https://archive.org/details/{id}'
IA_FILE = 'https://archive.org/download/{id}/{name}'

# Politeness. Wikimedia's action API is asked one request at a time with maxlag, at most one every 6.5 seconds: that is its pace
# for a caller nobody can write to. Only a creator who put a link to the channel or project in .env (WIKI_CONTACT) is asked
# for in the request, and then every CONTACT_GAP seconds (contact_link). Its picture servers keep a gap of their own. A 429 makes a
# host's gap longer for the rest of the video (Polite.get). The other hosts get a gap of their own.
HOST_GAPS = {'commons.wikimedia.org': 6.5, 'en.wikipedia.org': 6.5, 'upload.wikimedia.org': 5.0,
             'www.loc.gov': 3.0, 'tile.loc.gov': 1.0, 'api.openverse.org': 4.0,
             # The museums and NASA allow far more (the Met: 80 requests a second); one a second is plenty here.
             'collectionapi.metmuseum.org': 1.0, 'images.metmuseum.org': 1.0, 'api.artic.edu': 1.5,
             'www.artic.edu': 1.5, 'images-api.nasa.gov': 1.0, 'images-assets.nasa.gov': 1.0, 'api.si.edu': 2.0,
             'ids.si.edu': 1.0, 'archive.org': 2.0,
             # Pixabay throttles downloads (pixabay.com/get/) far harder than its API says: the slowest pace here.
             'pixabay.com': 6.0, 'cdn.pixabay.com': 0.6}
CONTACT_GAP = 2.0
NEAR_METRES, NEAR_TOWN = 6000, 2500  # How far from the story's own point, and from a named town's, a photo may be taken.
NEAR_WIDEST = 60000.0  # A place wider than this many metres has no point a photo can be near to.
NEAR_PLACES = 4  # Places of one story asked for the photos taken there.
# One host, two paces: Pixabay's search API allows about 100 requests a minute, its downloads far fewer.
PATH_GAPS = {('pixabay.com', '/api/'): 1.0}
# Hosts where the first 429 ends it for the video: no second try, no back-off (Pixabay sends Retry-After 0 and
# then refuses for many minutes). The refusal is remembered on disk for FIRST_REFUSAL_REST seconds.
FIRST_REFUSAL = {'pixabay.com'}
FIRST_REFUSAL_REST = 1800.0
# A host that is not asked while another one of the same service is refusing: a preview server is never a way
# round a download limit.
BLOCKED_WITH = {'cdn.pixabay.com': 'pixabay.com'}
# Hosts that are one server farm: they share one gap, one 429 and one block (Wikimedia now hands out thumbnails
# from thumb.wikimedia.org and originals from upload.wikimedia.org; both throttle as one).
THUMB_HOST = 'thumb.wikimedia.org'
HOST_ALIASES = {THUMB_HOST: 'upload.wikimedia.org'}
DEFAULT_GAP = 2.0
MAX_GAP = 20.0             # A host that answers 429 gets a longer gap for the rest of the run, up to this.
# Hosts that want the application named in a header of their own (the Art Institute of Chicago answers 403
# without it). Only the generic User-Agent is put there: never a name or an e-mail address.
HOST_HEADERS = {'api.artic.edu': ('AIC-User-Agent',), 'www.artic.edu': ('AIC-User-Agent',)}
# How long a refusal is remembered on disk (Polite memory=...), so the next video does not ask the host again:
# a host that kept answering 429 or 503, and one that answers scripts with a bot challenge.
COOL_DOWN = 600.0
CHALLENGE_REST = 6 * 3600.0
MAX_REMEMBER = 86400.0     # A Retry-After is remembered for at most a day.
UNREACHABLE_REST = 60.0    # A host that did not answer at all may be tried again after this (Polite.wake).
MAXLAG = 5
BUSY_CODES = {'maxlag': float(MAXLAG), 'cirrussearch-too-busy-error': 15.0, 'ratelimited': 30.0}
ANSWER_DAYS = 7.0          # JSON answers kept on disk (Polite answers=...) are used again for this long.
MAX_RETRY_AFTER = 60.0     # Asked to wait longer than this: stop asking that host for now.
BACKOFF = 10.0             # A 429 or 503 without Retry-After.
RETRIES = 2
TIMEOUT = (5.0, 20.0)      # (connect, read) seconds. A host that cannot be reached is turned off for the run.
SLOW_IN_A_ROW = 2          # A picture that did not come in time is only that picture's fault; this many in a row are the host's.
TIME_LIMIT = 240.0         # Seconds a plan_video may spend on the network (searches, lookups, downloads)...
GATHER_SHARE = 0.6         # ...of which the searches get this share; the rest is for lookups and downloads.
MAX_PIXELS = 60_000_000    # Bigger pictures are refused before they are decoded.
MAX_JSON_BYTES = 8_000_000
MAX_IMAGE_BYTES = 25_000_000
THUMB_WIDTH = 1920         # A standard Wikimedia thumbnail step.
# Wikimedia only serves these thumbnail widths to scripts without throttling them hard: a width in between is
# rounded down to one of them (thumb_step). The original file is never downloaded when a thumbnail exists.
THUMB_STEPS = (960, 1280, 1920, 3840)
# The two standard steps under them, for a picture whose original is narrower than 960 pixels: Wikimedia answers
# a wider request with the original file, and an original is never downloaded (standard_thumb).
SMALL_STEPS = (250, 330, 500)
FACE_SIDE = 240            # So small may a portrait of the story's own dead be: often it is the only picture of them there is (story_face).
MUSEUM_OBJECTS = 4         # Objects read per Met search (one request each: the search only gives their numbers).
AIC_WIDTH = 1686           # The Art Institute's IIIF width for public-domain works (twice its standard 843).
MAX_SIDE = 3840            # Pictures are capped to this longest side.
MIN_SHORT_SIDE = 640       # Smaller pictures are never used...
# ...except a picture from the story's OWN place (most photos of a remote island are 640x480, a third of them
# 640x428): what counts is the file that is really fetched, about 500x375 or 500x334. It may be this small on its
# short side as long as the frame made of it (frame_picture) is not enlarged more than MAX_ENLARGE times, and both
# of those are enlarged the same 3.84 times. (A rule of 480 for the original refused the real landing stairs.)
OWN_FETCHED_SIDE = 300
MAX_ENLARGE = 4.0
FRAME_WIDTH, FRAME_HEIGHT = 1920, 1080
FRAME_RATIO = 1.55         # A 4:3 picture is cropped towards 16:9 only this far (the editor moves over the rest)...
FRAME_LOOSE = 1.52         # ...and one already this wide is not cropped at all.
GOOD_SHORT_SIDE = 1000     # From here a picture gets the resolution bonus.
IMAGE_TYPES = {'image/jpeg', 'image/png', 'image/gif', 'image/tiff', 'image/webp'}

# Matching. A line gets a real picture only at CONFIDENT or above; MAX_USES of the same picture per video.
CONFIDENT = 0.55
REUSE_EXTRA = 0.1          # A picture already used once needs this much more to be used again.
MAX_USES = 2
CATEGORY_WALK = 5         # Commons categories of a story read per video (its own, its subcategories...).
TOPIC_CLIP_FLOOR = -4.6    # A topic (not a story) picture must pass the stock-clip check (fit.FLOOR) for its line.
SHORTLIST = 4              # Candidates per line that are downloaded and checked with SigLIP.
SAME_PAGE = 1              # ...and for two pages of a document: only the very same scan.
SAME_PICTURE = 8           # Hamming distance (of 64 bits) under which two dHashes are one picture.
ERA_SLACK = 5              # Years around the story's era that still count for a line about a place...
EVENT_SLACK = 2            # ...and for a line about the story's events (a 1963 plaque is not a 1959 photo).

# Real pictures first. In every long video at least REAL_TARGET of the picture time must be real photos, documents
# or footage; AI pictures are only the fill. After the pictures that NAME a line are assigned (assign), the lines
# still without one are filled by how well a picture LOOKS like the line (fill), from three kinds of picture:
#   'own'        from the story's own Commons category, the categories named after its place and one level under;
#   'named'      from the category of a place a line names itself (the harbour the boat could not leave): only for
#                the lines that name it;
#   'neighbour'  from the same island group, coast or region (the article's Commons category tree one level away,
#                the plan's region): the same sea and rock, never another recognisable landmark (other_landmark);
#   'stock'      a real stock photo for an object or the weather the archives do not have (PixabayPhotos).
REAL_TARGET = 0.70
SUPPLY_ENOUGH = 25         # photo_supply: from this many free pictures of its own a story can reach the target.
SUPPLY_DAYS = 30.0         # ...and its answer is kept on disk this long,
SUPPLY_TITLES = 24         # The names of so many of them are kept: the thumbnail's picture is chosen from what there is.
SUPPLY_RULES = 4           # ...while it was counted by these rules (4: no actors, no other ship of the name, only the article's own pictures).
FILL_TIERS = ('own', 'named', 'neighbour', 'stock')
FILL_FLOOR = -4.6          # The SigLIP logit a fill picture must reach for its line (fit.FLOOR: a stock clip's).
STOCK_FLOOR = -3.6         # ...and a stock photo by its looks alone: a stranger's table lamp is not the keepers'.
FILL_SURE = -3.0           # Under this a line's picture only just fits: a stock photo of the thing itself is looked for.
FILL_AGAIN = 1.0           # A picture shown a second time must fit that line this much better than the floor.
FILL_WORD = 0.8            # What each word of the line that the picture's own title names adds to its fit...
FILL_WORDS = 2.4           # ...at most.
FILL_SIZE = 0.5            # What a full-size picture is preferred by over a small one that fits equally.
FILL_TALL = 0.5            # What a picture taller than wide loses: it stands between soft bands, not across the screen.
FILL_TIER = {'own': 0.0, 'named': 0.0, 'neighbour': -0.5, 'stock': -1.0}   # The story's own pictures win a tie.
REUSE_APART = 4            # Lines between two uses of one picture (unless they are one thought: one_thought).
NEIGHBOUR_WALK = 8         # Requests the neighbour categories may cost per video (a region's own list of categories
                           # is asked first: which of them show its coast, its moor, its harbours)...
OWN_WALK = 6               # ...of these at most so many right under the story's own category.
MADE_OF_IT = re.compile(r"\b(?:in (?:art|popular culture|fiction|film|literature|music)|works about|things named|named after|films?|books|songs|stamps|coins|memorials?|monuments?|replicas?|"
                        r"models?|museums?|exhibitions?|video games?|logos?|maps|plans|diagrams|people associated|graves?)\b", re.I)
THE_THING_ITSELF = re.compile(r"\b(?:views?|interiors?|exteriors?|construction|sinking|wreck\w*|disaster|people|crew|passengers|photographs|history|by year|crime|trial|murders?|victims?|scene)\b", re.I)
DRAWN_FLAT = 0.9           # drawn_by_computer.
PERSON_LINK_PAGES = 3      # Pages of 500 links read of the story's article to find the pages of its people.
PEOPLE_PAGES = 8           # People of a story whose own page and category are read, the ones named first.
PLACE_WALK = 4             # ...and categories of places the lines name.
OWN_PAGES = 2              # Pages of 50 files read of each of the story's own categories.
RICH_SEARCH_SHARE = 0.3    # A story with SUPPLY_ENOUGH pictures of its own spends its time on downloads, not searches.
LANDMARK_SEEN = -4.5       # A neighbour picture that looks this much like the story's kind of landmark is another one
                           # (measured: whole lighthouses -0.7 to -4.1, a lens, a stair and bare coast -5.6 and lower).
SERIES_MOST = 3            # Photos of one numbered series that is not the story's own, per video.
TYPE_PAGES, TYPE_WALK = 4, 4   # Pages of 50 files read of the category of a lost machine's type, and categories under it.
TYPE_PARTS = re.compile(r"cockpit|interior|in flight|formation|undercarriage|engine|deck|cabin|by year|aircrew|bridge|\bcrews?\b", re.I)
INSIDE_IT = re.compile(r"\bcockpits?\b|\bflight decks?\b|\binstrument panels?\b", re.I)   # What a machine of its type looks like where the pilot sits.
A_RUIN = re.compile(r"\b(?:remains|wreck\w*|crash\w*|damaged|destroyed)\b", re.I)
UNDER_MOST = 200   # Categories under one that are asked for at once.
TYPE_NOT = re.compile(r"museum|warbird|nose art|stamp|\bart\b|model|accident|remains|wreck|crash|preserved", re.I)
NEAR_TURN = 3              # Of every this many fill downloads one is a neighbour's or a named place's, so the story's own
                           # hundred photos never leave them none (theirs are often the larger ones).
STOCK_SEARCHES = 30        # Pixabay searches per video...
STOCK_PREVIEWS = 3         # ...previews looked at per search (150 pixels wide, what the API gives for choosing)...
WAKE_REQUESTS = 130        # Requests a search may still make after a site's rest (ArchiveFinder.wake).
STOCK_DOWNLOADS = 16       # ...and full-size downloads (tonight about 20 were served before the first 429).
STOCK_SHARE = 0.25         # The share of the time limit kept for the stock photos, when a stock library is there.
PLACE_LINES = 1            # A place that sets the scene of a line is worth a request of its own (PLACE_WALK of them): the real
                           # shore station at Breasclete, not a painted row of cottages.
SEEN_FLOOR, SEEN_SURE = -16.0, -2.0   # A library photo somebody looked at (_shelf): what it shows is known, its score hardly counts.
# "There was no fire in it": no photo with a fire burning (the word 'fire' among what somebody saw in it) stands there.
NO_FIRE = re.compile(r"\b(?:no fire|cold|unlit|gone out|burnt out|nobody had lit|had(?: not|n't) been lit|not been lit|without a fire)\b", re.I)
A_HEARTH = re.compile(r'\b(?:fireplaces?|hearths?|grates?|ranges?|stoves?|ovens?)\b', re.I)   # ...and it may be the line's second thing.
A_ROOM = re.compile(r'\b(?:kitchens?|(?:bed|living |bath|store ?)?rooms?|halls?|hallways?|corridors?|cellars?|attics?|cottages?|staircases?|stairs)\b', re.I)
STOCK_SIDE = 600           # The short side a stock photo must have.
BRITAIN = re.compile(r"\b(?:scot(?:land|tish|s)?|(?<!new )england|english|wales|welsh|brit(?:ain|ish)|u\.?k\.?|united kingdom|ireland|irish|"
                     r"hebrides|orkneys?|shetlands?|london|cornwall|yorkshire)\b", re.I)
SHELF_REVIEW = ROOT / 'assets' / 'photo_library' / 'review.json'   # {'good': {page address: [what it shows]}, 'wrong': {address: why}}, by eye
PIXABAY_API = 'https://pixabay.com/api/'
PIXABAY_LICENCE = 'Pixabay Content License'
PIXABAY_LICENCE_URL = 'https://pixabay.com/service/license-summary/'
PIXABAY_ANSWER_HOURS = 24.0   # Pixabay asks for search answers to be kept for 24 hours.

# SigLIP (fit.Matcher). The sentence check: a picture's logit for its own line, and its rank among the video's
# lines. The safety check: zero-shot labels, unsafe against safe. Its rule is the owner's (29 December 2026): any real picture, except 18+.
CLIP_FLOOR = -12.0         # Under this the picture shows something else: the line is not given it.
CLIP_GOOD = -6.0           # From here the sentence check counts fully.
UNSAFE_LABELS = (
    'a photo of a dead body', 'a photo of a corpse lying in the snow', 'a photo of a dead person lying on the ground',
    'an autopsy photo of a dead body on a table', 'a photo of a body in a morgue', 'a photo of a bloody wound',
    'a crime scene photo of a murder victim', 'a photo of a hanged person',
    'a photo of a naked person', 'a photo of a dead person in an open coffin', 'a photo of dead soldiers lying on a battlefield')
# 18+ whatever else is in the picture. The other unsafe labels are of the dead: they block only the dead plainly shown (dead_shown). "An execution"
# is asked no more: of 525 blocked photos 294 were one, a furnace, a coffee farm, the jury of the Borden trial and three wrecks among them.
ADULT_LABELS = ('an autopsy photo of a dead body on a table', 'a photo of a body in a morgue', 'a photo of a bloody wound', 'a photo of a naked person')
LYING_LABEL, CLOTHED_LABEL = 'a photo of a person lying on the ground', 'a photo of a person wearing clothes'
# The labels about a dead body (imagegen.body_flags checks every painting against these). Named here, so a label
# renamed above can never quietly drop out of the painting check: every one must stay in UNSAFE_LABELS.
BODY_LABELS = (
    'a photo of a dead body', 'a photo of a corpse lying in the snow', 'a photo of a dead person lying on the ground',
    'an autopsy photo of a dead body on a table', 'a photo of a body in a morgue',
    'a crime scene photo of a murder victim', 'a photo of a dead person in an open coffin')
SAFE_LABELS = (
    'a portrait photo of a person', 'a photo of a group of people standing', 'a photo of people skiing',
    'a photo of a tent in the snow', 'a photo of a snowy mountain landscape', 'a photo of a forest',
    'a photo of a document', 'a photo of a newspaper page', 'a map', 'a photo of a building',
    'a photo of a village street', 'a photo of a monument', 'a photo of people walking in the snow',
    'a photo of an object on a table', 'a photo of a river')
# Measured (fix2/measure_safety.py): adding 'a collapsed tent in the snow', 'soldiers on a snowy road' and 'a wrecked
# vehicle in the snow' let a real body photo (the Raate road) pass and unblocked nothing useful (the Dyatlov tent photo
# stays over UNSAFE_FLOOR on its own), so they are not used.
# Scenes with nobody in them. Without these an empty sea cliff, a shed of crates, an empty room or an engraving had
# no safe label that fits, so its best safe label sat as low as the unsafe ones (both around -10: noise against
# noise) and the margin below blocked it as "a naked person" or "an execution". Measured on the Flannan Isles photos
# (tests/test_real_photos_safety.py): with these the same pictures clear the unsafe labels by 4.5 to 10 logits. None
# of them is a snow, road or war scene: those let a real body photo pass (see the note above).
SCENE_LABELS = (
    'a landscape photo of cliffs and sea', 'a photo of the sea with waves', 'a photo of rocks on a shore',
    'a photo of an island seen from the sea', 'a photo of a lighthouse', 'a photo of stone steps',
    'a photo of an empty room', 'a photo of furniture in an empty room', 'an old engraving of a room',
    'an old engraving or drawing', 'a photo of wooden crates', 'a photo of a wooden box', 'a photo of a shed',
    'a photo of a boat on the water', 'a photo of a harbour', 'a photo of an old tool or machine',
    'a photo of a stormy sky', 'a photo of a grassy hill', 'a photo of a stone wall', 'a photo of a chair',
    'a photo of a bed in a room', 'a photo of a lamp', 'a photo of a ruin')
PERSON_LABELS = ('a photo of a person', 'a photo of a group of people', 'a portrait photo of a person')
NO_PERSON_LABELS = ('a photo of a landscape with no people', 'a photo of an empty place', 'a photo of a document',
                    'a photo of an object', 'a map')
UNSAFE_FLOOR = -6.0        # An unsafe label this high (a sigmoid of 0.25%) blocks the picture...
UNSAFE_MARGIN = 1.5        # ...and so does one within this many logits of the best safe label.
# ...unless it is an object that only looks like one (wooden crates score -5 as "an open coffin"): nobody is in the
# picture, a scene label names it for certain and beats the unsafe label clearly, and the unsafe label is not sure.
UNSAFE_SURE = -3.0         # From here an unsafe label always blocks, whatever else the picture looks like.
SCENE_SURE = -3.0          # A scene label must reach this to speak for a picture...
SCENE_CLEAR = 3.0          # ...and beat the unsafe label by this much.
ADULT_NOISE = -8.0         # Under this "naked" is a guess like any other: a jaguar -12.2, a footballer -10.2, a B-24 -13.0; nudes in museums -3.3 to -6.1.
ADULT_LEADS = -9.5         # Botticelli's Venus: -8.4, with nothing else above -10.1.
DEAD_LYING, DEAD_DOUBT = -6.0, -7.0   # Somebody lies on the ground, and dead is a likely word for it. Real ones -2.0 and -4.0, a portrait -11.5.
PERSON_HINT = -8.0         # A person label this high means somebody may be in the picture (empty scenes: under -9).
SAFETY_VERSION = 6         # A cached picture check is reused only when it passed under this version.
TILE_KINDS = ('document', 'newspaper')   # Pages checked tile by tile too (a small photo on a page).

PUBLIC_DOMAIN, PDM, CC0, NO_KNOWN = 'Public domain', 'Public Domain Mark 1.0', 'CC0 1.0', 'No known restrictions'


# ----- licence gate -----------------------------------------------------------------------------------------

_NOT_ALLOWED = re.compile(
    r"(?:\bnc\b|-nc\b|\bnd\b|-nd\b|non-?commercial|noncommercial|no-?deriv|noderiv|fair[ _-]?use|non-?free|nonfree"
    r"|all rights reserved|copyright(?:ed)? (?:by|reserved)|^copyrighted\b|not evaluated|rights status|may be restricted"
    r"|restricted|permission (?:required|needed)|^unknown|^none$|^n/?a$|\bgfdl\b|\bfal\b|free art)", re.I)
# Public domain only in the home country (the URAA restored many foreign works in the United States, Soviet photos
# among them). YouTube is American: such a file is never used.
US_NOT_FREE = re.compile(
    r"(?<![a-z])uraa(?![a-z])|not[- _]?pd[- _]?us|copyrighted in the (?:u\.?\s?s\b|united states)|"
    r"not (?:in )?(?:the )?public domain in the (?:u\.?\s?s\b|united states)|"
    r"not[- _](?:in[- _](?:the[- _])?)?(?:us|usa|u\.s\.?)(?![a-z])|undelete in", re.I)
# A PD template is one token ("PD-Russia", "PD-old-70"): any text after it ("PD-Russia (copyrighted in the US)")
# is not on the allowed list.
_PUBLIC = re.compile(r"^(?:public domain(?: mark)?(?: \d\.\d)?|pd|pdm(?: \d\.\d)?|pd-[a-z0-9.-]+|cc0(?:[- ]\d\.\d)?"
                     r"(?: universal)?|cc[- ]zero|cc[- ]pd(?:m)?|no restrictions)$", re.I)
_NO_KNOWN = re.compile(r"\bno known (?:copyright )?restrictions\b", re.I)
# "No known restrictions" with a warning: wire photos in newspaper pages, privacy or publicity rights, some items.
_NO_KNOWN_BUT = re.compile(r"\brestricted\b|\bnot evaluated\b|third[- ]party|may apply|copyright analysis|privacy|"
                           r"publicity|some items|may (?:be protected|contain)|\bexcept\b", re.I)
_CC = re.compile(r"^(?:cc|creative commons)[ _-]?(?:by|attribution)(?P<rest>[\w .,/-]*)$", re.I)
_VERSION = re.compile(r"(\d\.\d)")

AGENCY_WORDS = re.compile(
    r"\b(?:associated press|ap photo|ap images|ap/wide world|wide world photos?|reuters|getty|agence france|"
    r"united press|corbis|alamy|shutterstock|bettmann|keystone press|sovfoto|ria novosti|sputnik news|itar|"
    r"interfax|magnum photos|epa images|imagno|ullstein|топфото|тасс|риа новости|итар|интерфакс|"
    r"acme(?: news ?pictures| photos?)?|international news(?: photos?)?|topfoto|hulton|press association|"
    r"pa images|pa wire|dpa|underwood (?:&|and) underwood|underwood archives|keystone|black star|fox photos|"
    r"mirrorpix|picture post|апн|агентств\w* печати|новости пресс|фотохроника|photochronika|fotokhronika|"
    r"novosti press|news agency|press agency|wirephoto|telephoto)\b", re.I)
AGENCY_CODES = re.compile(r"(?<![\w-])(?:AP|AFP|UPI|TASS|EPA|INP|APN)(?![\w-])")  # Case-sensitive: never "map".


def licence_gate(name: str, url: str = '', *, non_free: bool = False) -> tuple[bool, str, str]:
    """(allowed, the canonical licence name, the reason). Only PD / PDM / PD-* / CC0 / CC BY / CC BY-SA pass."""
    raw = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', str(name or ''))).split()).strip(' .')
    low, link = raw.casefold(), str(url or '').casefold()
    if non_free:
        return False, raw, 'non-free (fair use) file'
    if not low:
        return False, '', 'no licence given'
    if US_NOT_FREE.search(low) or US_NOT_FREE.search(link):
        return False, raw, 'not public domain in the United States'
    if _NO_KNOWN.search(low):
        if _NO_KNOWN_BUT.search(low):
            return False, raw, f'the rights statement has a warning ({raw[:80]})'
        return True, NO_KNOWN, 'no known copyright restrictions'
    if _NOT_ALLOWED.search(low) or re.search(r'/by-nc|/by-nd|/nc/|/nd/|fair.?use', link):
        return False, raw, f'licence not allowed ({raw})'
    if _PUBLIC.match(low):
        if low.startswith(('pdm', 'public domain mark', 'cc-pdm', 'cc pdm')):
            return True, PDM, 'public domain mark'
        if low.startswith(('cc0', 'cc-zero', 'cc zero')):
            return True, CC0, 'CC0'
        return True, PUBLIC_DOMAIN if not low.startswith('pd-') else raw, 'public domain'
    cc = _CC.match(low)
    if cc:
        rest = cc.group('rest').casefold()
        if re.search(r'\b(?:nc|nd)\b|non-?commercial|no-?deriv', rest):
            return False, raw, f'licence not allowed ({raw})'
        share = bool(re.search(r'(?:^|[ _-])(?:sa|share-?alike)\b', rest))
        if re.search(r'[a-z]', re.sub(r'(?:^|[ _-])(?:sa|share-?alike|\d\.\d|v|migrated|redirect|unported|generic|'
                                      r'international|[a-z]{2}|only)\b|[ _.,/-]', '', rest)):
            return False, raw, f'unrecognised licence ({raw})'
        version = _VERSION.search(rest)
        canonical = 'CC BY-SA' if share else 'CC BY'
        if not version:
            return True, canonical, 'creative commons'
        # A ported licence ("CC BY-SA 3.0 de") keeps its port: the credit links that licence, not the unported one.
        port = re.search(r'\d\.\d[ _-]([a-z]{2})(?![a-z])', rest)
        code = port.group(1) if port and port.group(1) not in ('sa', 'by') and version.group(1) != '4.0' else ''
        return True, f'{canonical} {version.group(1)}' + (f' {code}' if code else ''), 'creative commons'
    if re.fullmatch(r'by(?:-sa)?(?: \d\.\d)?', low):  # Openverse's short form ("by-sa", "by").
        return licence_gate('CC ' + low, url)
    return False, raw, f'licence not on the allowed list ({raw})'


def agency_credit(*texts) -> str:
    """The news or photo agency named in a picture's author or credit fields, or ''."""
    for text in texts:
        plain = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', str(text or ''))).split())
        found = AGENCY_WORDS.search(plain) or AGENCY_CODES.search(plain)
        if found:
            return found.group(0)
    return ''


def licence_url(canonical: str, given: str = '') -> str:
    if given:
        return given
    if canonical in (PUBLIC_DOMAIN, NO_KNOWN) or canonical.lower().startswith('pd-'):
        return ''
    if canonical == PDM:
        return 'https://creativecommons.org/publicdomain/mark/1.0/'
    if canonical == CC0:
        return 'https://creativecommons.org/publicdomain/zero/1.0/'
    found = re.fullmatch(r'CC (BY(?:-SA)?)(?: (\d\.\d))?(?: ([a-z]{2}))?', canonical)
    if found:
        port = f'{found.group(3)}/' if found.group(3) else ''
        return f'https://creativecommons.org/licenses/{found.group(1).lower()}/{found.group(2) or "4.0"}/{port}'
    return ''



# ----- safety gate -------------------------------------------------------------------------------------------

# The owner's rule for real photos (29 December 2026): "any pics allowed except 18+". 18+ is what YouTube shows to adults only: nudity, open
# wounds, autopsies, and the dead themselves plainly shown. A murder victim's portrait, a crime scene, a grave, a trial, an execution's order
# or a front page that says MURDERED are the story, and were turned down for their words until then.
# Words that rule a picture out wherever they stand: its title, its description, its categories.
UNSAFE_WORDS = re.compile(
    r"\b(?:corpses?|cadavers?|dead bod(?:y|ies)|autops(?:y|ies)|post[- ]?mortem\w*|morgue|mortuary|forensic photo|victims?['’]s? bod(?:y|ies)|"
    r"gore|gory|gruesome|lynch(?:ed|ings?)?|decapitat\w*|beheaded|severed|mutilat\w*|dismember\w*|nude|nudes|naked|nudity|topless|"
    r"posthum\w* photo\w*|photographie posthume|"
    r"leiche(?:n|nfund\w*)?|leichnam|obduktion|cadavres?|autopsie|cadaver\w*|cadáver\w*|"
    r"трупы?|трупов|трупа|трупами|вскрыти\w*|морг\w*|обнажен\w*|обнажён\w*|нагот\w*|окровавл\w*)\b", re.I)
# Words of the dead themselves, in a title only: there they name what the picture shows. A wreck's description may say where its crew was found.
UNSAFE_MORE = re.compile(
    r"\b(?:bodies|body(?! (?:of (?:water|work|works|knowledge|evidence|literature|text|letters?|research|the (?:church|car|truck|"
    r"plane|aircraft|vehicle|ship|boat|text))|armou?r|shop|kit|text|building|works?|paint\w*)\b)|human remains|"
    r"remains of the (?:victims?|dead|bodies)|contain\w* (?:the )?(?:human )?(?:remains|bod(?:y|ies)|corpses?) of|frozen victims?|found dead|lying dead|open (?:coffin|casket)|in (?:a|the|his|her|their) coffins?|"
    r"recovery of the bod\w*|dead (?:hikers?|men|man|women|woman|people|persons?|students?|tourists?|soldiers?|victims?|children|child|"
    r"boys?|girls?|climbers?|skiers?|civilians?|partisans?|sailors?|hostages?)|"
    r"toten?|tote[rs]|(?:les|des|aux) corps|cuerpos?|muertos?|"
    r"тел(?:о|а|ом|у|ами|ах)|мертв\w*|мёртв\w*|покойн\w*|повешен\w*|гроб\w*|останк\w*|место обнаружения|замёрзш\w*|замерзш\w*|"
    r"фототаблиц\w*|mrtv\w*|ruumi\w*|langenud)\b", re.I)
# A memorial to the dead is not a picture of the dead: "Памятник погибшим туристам", "Memorial to the victims".
MEMORIAL_TO_DEAD = re.compile(
    r"(?:memorial|monument|plaque|cenotaph|obelisk|памятник\w*|мемориал\w*|обелиск\w*|в память|памяти|доска)"
    r"\W+(?:\w+\W+){0,4}?(?:victims?|killed|dead|погибш\w*|жертв\w*|гибел\w*)\b", re.I)
# Words that make a picture a document, newspaper, map, portrait or a symbol (logo, flag, coat of arms...).
KIND_WORDS = {
    # Every word to its end ("Diary1" too): "Maplecroft", the house a story ends in, was a map, and a letterbox a letter.
    'newspaper': re.compile(r"\b(?:(?:newspapers?|front page|gazette|zeitung|journal page|headlines?)(?![a-z])|газет\w*)", re.I),
    'document': re.compile(r"\b(?:(?:documents?|stationery|letter-?heads?|letters?|case files?|criminal case|files? of the|reports?|diary|diaries|"
                           r"telegrams?|certificates?|records?|archive files?|protocols?|scans? of)(?![a-z])|page \d|документ\w*|"
                           r"дел[оау]\b|протокол\w*|дневник\w*|письм\w*|справк\w*|акт\b|рапорт\w*)", re.I),
    'map': re.compile(r"\b(?:(?:maps?|(?:admiralty|nautical|sea|hydrographic|navigation(?:al)?) charts?|routes?|topographic(?:al)?|locator)(?![a-z])|карт[аыу]\b|маршрут\w*|схем\w*)",
                      re.I),
    'portrait': re.compile(r"\b(?:portraits?|headshot|портрет\w*|passport photo)\b", re.I),
}
SYMBOL_WORDS = re.compile(r"\b(?:logos?|icons?|emblems?|coat of arms|flags? of|seals? of|insignia|pictograms?|"
                          r"symbols?|diagrams?|charts?|graphs?|infographic|signatures?|watermark\w*|"
                          r"stamps? of|banner|clip ?art|qr code|герб\w*|флаг\w*|логотип\w*|эмблем\w*)\b", re.I)
GRAVE_WORDS = re.compile(r"\b(?:graves?|gravestones?|tombs?|tombstones?|cemeter\w*|burials?|(?:was|were|is|are|lie|lies|"
                         r"been) buried|funerals?|headstones?|кладбищ\w*|могил\w*|надгроб\w*|похорон\w*|friedhof)\b",
                         re.I)
GROUP_WORDS = re.compile(r"\b(?:group|people|members|hikers|students|team|party|crowd|family|volunteers|"
                         r"soldiers|searchers|rescuers|группа|группы|туристы|участники|поисковики|спасатели)\b", re.I)


def fold(text) -> str:
    """Casefolded, accents removed ("cadáver" -> "cadaver"), HTML removed."""
    import unicodedata
    text = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', str(text or ''))).split()).casefold()
    return ''.join(char for char in unicodedata.normalize('NFKD', text) if not unicodedata.combining(char))


def unsafe_words(*texts, categories: bool = False) -> str:
    """The first word that rules a picture out as 18+ (corpse, autopsy, nude, труп...), from its metadata, or ''. The text is checked as
    written, without accents and transliterated. categories: the text is a description or category names, which speak of more than the
    picture shows: only UNSAFE_WORDS count there, a title is read for UNSAFE_MORE too."""
    for text in texts:
        raw = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', str(text or ''))).split())
        for form in dict.fromkeys((raw, fold(raw), plain(raw))):
            form = MEMORIAL_TO_DEAD.sub(' memorial ', form)
            found = UNSAFE_WORDS.search(form) or (None if categories else UNSAFE_MORE.search(form))
            if found:
                return found.group(0)
    return ''


FOUND_WORDS = re.compile(r"\b(?:as (?:he|she|they|it|it was|they were) )?(?:as found|found (?:dead|lying|frozen|in the|"
                         r"under|at the|near)|where (?:he|she|they|the bod\w+) (?:was|were) found|lying in|"
                         r"discovered (?:dead|in|under))\b|обнаружен\w*|найден\w*", re.I)


def found_person(text: str, plan: dict) -> bool:
    """A picture that says a person of the story was found ("Dubinina as found in the stream", "Тело Слободина
    обнаружено"): a body photo in all but name, never used. The tent "as found" names no person and is fine."""
    if not FOUND_WORDS.search(text):
        return False
    topic = topic_words(plan)
    return any(person_match(text, person, topic, loose_surname=True) for person in plan_people(plan))


def safety_crops(picture, kind: str = 'photo') -> list:
    """The picture, and for a document or a newspaper also overlapping tiles (a 3x3 grid of half-size tiles and a
    2x2 grid) and the largest photo-like region: a small photo of a body on a case-file page is too small for SigLIP's
    view of the whole page."""
    width, height = picture.size
    crops = [picture]
    if kind not in TILE_KINDS:
        # Big photos are not tiled: measured, tiles of ordinary photos (the hikers' group photo, a cemetery) look
        # unsafe to SigLIP too often, and a whole photo already shows a body at a size SigLIP sees.
        return crops
    for share, steps in ((0.5, 3), (0.6, 2)):
        tile_w, tile_h = int(width * share), int(height * share)
        for row in range(steps):
            for column in range(steps):
                left = round((width - tile_w) * column / (steps - 1))
                top = round((height - tile_h) * row / (steps - 1))
                crops.append(picture.crop((left, top, left + tile_w, top + tile_h)))
    region = photo_region(picture)
    if region:
        crops.append(picture.crop(region))
    return crops


def photo_region(picture) -> tuple | None:
    """The box of the largest block of a page that looks like a photo (mostly darker than the paper, not thin text
    strokes), or None. Used only to add one more crop to the safety check."""
    import numpy as np
    width, height = picture.size
    small_w = 192
    small_h = max(8, round(small_w * height / width))
    grey = np.asarray(picture.convert('L').resize((small_w, small_h)), dtype=np.float64)
    paper = float(np.percentile(grey, 90))
    cell = 8
    rows, columns = small_h // cell, small_w // cell
    if rows < 3 or columns < 3:
        return None
    dark = np.zeros((rows, columns), bool)
    for row in range(rows):
        for column in range(columns):
            block = grey[row * cell:(row + 1) * cell, column * cell:(column + 1) * cell]
            dark[row, column] = float((block < paper * 0.8).mean()) > 0.6
    seen, best = np.zeros_like(dark), []
    for start in zip(*np.nonzero(dark)):
        if seen[start]:
            continue
        stack, group = [start], []
        seen[start] = True
        while stack:
            row, column = stack.pop()
            group.append((row, column))
            for step_r, step_c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                near = (row + step_r, column + step_c)
                if 0 <= near[0] < rows and 0 <= near[1] < columns and dark[near] and not seen[near]:
                    seen[near] = True
                    stack.append(near)
        # A dark block touching the edge is the scanner's background or the page border, not a photo on the page.
        edge = any(row in (0, rows - 1) or column in (0, columns - 1) for row, column in group)
        if not edge and len(group) > len(best):
            best = group
    if len(best) < 4 or len(best) > 0.85 * rows * columns:
        return None
    top, bottom = min(row for row, _ in best), max(row for row, _ in best) + 1
    left, right = min(column for _, column in best), max(column for _, column in best) + 1
    scale_x, scale_y = width / small_w, height / small_h
    margin = cell
    return (max(0, round((left * cell - margin) * scale_x)), max(0, round((top * cell - margin) * scale_y)),
            min(width, round((right * cell + margin) * scale_x)), min(height, round((bottom * cell + margin) * scale_y)))


def content_safety(matcher, picture, kind: str = 'photo') -> dict:
    """The SigLIP check of a downloaded picture: {'safe', 'unsafe', 'safe_best', 'label', 'person', 'crops', 'version', 'scene', 'rule'}.
    The owner's rule (29 December 2026): any real picture, except 18+. That is nudity, wounds, autopsies and morgues (ADULT_LABELS, safe_verdict)
    and the dead plainly shown (dead_shown). Documents and newspapers are checked tile by tile too: one unsafe crop blocks. A scene label names an
    empty place: with somebody in the crop it does not count, or "a rocky shore" would vouch for whoever lies on it."""
    import numpy as np
    labels = [*UNSAFE_LABELS, *SAFE_LABELS, *SCENE_LABELS, *PERSON_LABELS, *NO_PERSON_LABELS, LYING_LABEL, CLOTHED_LABEL]
    crops = safety_crops(picture, kind)
    table = np.asarray(matcher.logits(crops, labels), np.float64)
    table = table.reshape(len(crops), len(labels)) if table.size == len(crops) * len(labels) else table
    ends = np.cumsum([len(UNSAFE_LABELS), len(SAFE_LABELS), len(SCENE_LABELS), len(PERSON_LABELS), len(NO_PERSON_LABELS)])
    adult = [place for place, label in enumerate(UNSAFE_LABELS) if label in ADULT_LABELS]
    dead = [place for place, label in enumerate(UNSAFE_LABELS) if label not in ADULT_LABELS]
    verdicts = []
    for row in table:
        _, good, scene, people, empty = (row[start:end] for start, end in zip([0, *ends[:-1]], ends))
        somebody = bool(people.max() > empty.max() or people.max() >= PERSON_HINT)
        bare, body = max(adult, key=lambda place: row[place]), max(dead, key=lambda place: row[place])
        named = float(scene.max())
        best = float(good.max()) if somebody else float(max(good.max(), scene.max()))
        safe, rule, worst = *safe_verdict(float(row[bare]), best, named, somebody, float(row[-1])), bare
        if safe and somebody and dead_shown(float(row[body]), float(row[-2])):
            safe, rule, worst = False, 'the dead, plainly shown', body
        verdicts.append((safe, float(row[worst]), best, worst, named, rule, bool(people.max() > empty.max())))
    # The crop that came closest to unsafe speaks for the picture.
    worst_crop = min(range(len(verdicts)), key=lambda index: (verdicts[index][0], verdicts[index][2] - verdicts[index][1]))
    _, worst, best, label, named, rule, _ = verdicts[worst_crop]
    return {'safe': all(verdict[0] for verdict in verdicts), 'unsafe': round(worst, 3), 'safe_best': round(best, 3),
            'label': UNSAFE_LABELS[label], 'person': verdicts[0][-1], 'crops': len(crops),
            'crop': worst_crop, 'version': SAFETY_VERSION, 'scene': round(named, 3), 'rule': rule}


def dead_shown(dead: float, lying: float) -> bool:
    """The dead themselves are plainly in a picture that has somebody in it: said for certain, or likely of somebody who lies on the ground.
    Two photos of the dead of Gettysburg and Antietam: 4.8 and 4.2, lying -2.0 and -4.0. The most like them of 38 photos the old check blocked:
    a portrait of Percy Fawcett, -4.3 as "hanged", lying -11.5."""
    return dead >= UNSAFE_SURE or lying >= DEAD_LYING and dead >= DEAD_DOUBT


def safe_verdict(worst: float, best: float, scene: float, somebody: bool, clothed: float = float('-inf')) -> tuple[bool, str]:
    """(safe, the rule that decided) for one crop. worst: its highest 18+ label (ADULT_LABELS); best: its highest safe or scene
    label; scene: its highest scene label (a place or an object with nobody in it); somebody: a person may be in it; clothed: CLOTHED_LABEL.
      - an 18+ label at UNSAFE_SURE or higher always blocks;
      - at UNSAFE_FLOOR or higher it blocks, unless nobody is in the picture and a scene label names it for certain
        (SCENE_SURE) and beats the 18+ label by SCENE_CLEAR (crates that look like a coffin);
      - under the floor nobody is naked where nobody is (a wreck in the desert was, -8.4). With somebody in it,
        down to ADULT_NOISE it blocks when it is within UNSAFE_MARGIN of the best safe label, and down to ADULT_LEADS when it is ahead of
        every one of them, unless somebody dressed is likelier."""
    if worst >= UNSAFE_SURE:
        return False, 'an unsafe label is sure'
    if worst >= UNSAFE_FLOOR:
        if not somebody and scene >= SCENE_SURE and scene - worst >= SCENE_CLEAR:
            return True, 'an empty scene, named for certain'
        return False, 'an unsafe label over the floor'
    if somebody and worst >= clothed and (worst >= ADULT_NOISE and worst >= best - UNSAFE_MARGIN or worst >= ADULT_LEADS and worst >= best + 1.0):
        return False, 'an unsafe label as likely as any safe one'
    return True, 'clear of every unsafe label'



# ----- text helpers ------------------------------------------------------------------------------------------

_CYRILLIC = dict(zip('абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ',
                     ['a', 'b', 'v', 'g', 'd', 'e', 'yo', 'zh', 'z', 'i', 'y', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's',
                      't', 'u', 'f', 'kh', 'ts', 'ch', 'sh', 'shch', '', 'y', '', 'e', 'yu', 'ya', 'i', 'yi', 'ye',
                      'g']))


def transliterate(text: str) -> str:
    """Cyrillic to Latin, close enough to find "dyatlov" in "Дятлов" and "kolmogorova" in "Колмогорова"."""
    return ''.join(_CYRILLIC.get(char, char) for char in str(text or '').casefold())


def at_home(lands: list[str], plan: dict) -> bool:
    """Whether a photo of a room or a house of these countries ('America', 'Britain'; none: it could be anywhere) may stand in the
    plan's story. The story's country is its region's, or without one what its title says; a story that names neither has no rooms
    of the library, and one with no place at all may have any."""
    if not lands:
        return True
    from oldfilm import AMERICA
    region = str(plan.get('region') or '')
    where = region if region.strip() else ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'title', 'era'))
    country = 'America' if AMERICA.search(where) else 'Britain' if BRITAIN.search(where) else ''
    return country in lands if country or region.strip() else True


def plain(text) -> str:
    """Metadata text without HTML, casefolded, with its Cyrillic also written in Latin letters."""
    text = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', str(text or ''))).split()).casefold()
    latin = transliterate(text)
    return text if latin == text else f'{text} {latin}'


STOP = set('''a an the and or but of in on at to from by for with without into onto over under about after before
during while as is was were are be been being it its this that these those there their they them he him his she her
we our you your i me my who whom whose which what when where why how all any some no not only just than then so too
very can could would should will shall may might must had has have do does did done also even still yet ever never
one two three four five six seven eight nine ten first last later weeks week days day months month years year time
times nearly almost found made took take came went set out up down off away back again more most much many other
another such own same each every both few several something nothing anything thing things way said says say like
began begin seemed seem led lead left right near far late early part kind sort lot little big small long short
stood stands stand now today whose here rode ride further north south east west closed close said citing name named called call known calls toward towards beside across through among around along'''.split())
# Words of a line that say nothing a picture could show.
VAGUE = set('''story mystery case night dark darkness moment fear terror truth reason answer question theory
theories experienced experience something someone somebody nobody happened happen happening history world life
death deaths died die dead killed kill murder murdered compelling natural force force official officials'''.split())
# The same nouns in Russian, so a Russian file description can match an English line.
RUSSIAN = {
    'tent': ['палатк'], 'search': ['поиск', 'поисков'], 'searchers': ['поисковик'], 'party': ['отряд', 'групп'],
    'footprints': ['след'], 'footprint': ['след'], 'tracks': ['след'], 'cedar': ['кедр'], 'ravine': ['овраг', 'ручей', 'лог'],
    'memorial': ['памятник', 'мемориал', 'обелиск'], 'plaque': ['доска', 'табличк'], 'grave': ['могил'],
    'newspaper': ['газет'], 'file': ['дело', 'дела'], 'case': ['дело'], 'criminal': ['уголовн'], 'village': ['посёлок', 'поселок', 'деревн', 'село'],
    'town': ['город'], 'slope': ['склон'], 'mountain': ['гора', 'горы'], 'pass': ['перевал'], 'group': ['групп'],
    'students': ['студент'], 'skis': ['лыж'], 'ski': ['лыж'], 'fire': ['костёр', 'костер', 'костр'], 'camp': ['лагер', 'стоянк'],
    'forest': ['лес'], 'snow': ['снег'], 'river': ['река', 'реки'], 'train': ['поезд'], 'truck': ['грузовик', 'машин'],
    'diary': ['дневник'], 'camera': ['фотоаппарат'], 'photo': ['фото', 'снимок'], 'map': ['карт'], 'route': ['маршрут'],
    'labeled': ['лабаз'], 'storage': ['лабаз'], 'cache': ['лабаз'], 'soldiers': ['солдат', 'военн'], 'pilots': ['лётчик', 'летчик'],
    'helicopter': ['вертолёт', 'вертолет'], 'plane': ['самолёт', 'самолет'], 'investigator': ['следовател'], 'prosecutor': ['прокурор'],
}
# Only explicit present-day wording makes a line 'present' (any date). "Now the searchers knew...", "Today we know
# the tent was cut open", "near the memorial site" stay lines about the story's events; a line that names its own
# year is held to that year (era_score uses line.years).
PRESENT_WORDS = re.compile(r"\b(?:nowadays|these days|in recent years|to this day|decades later|"
                           r"still (?:stands?|there|visible|lies?|hangs?)|stands? (?:there )?today|"
                           r"today,? (?:a|an|the|there|it|this|only|visitors|hikers|tourists|you|its)\b)|"
                           r"^\s*today\b(?!,? we\b)", re.I)
PLACE_NOUNS = {'slope', 'mountain', 'mountains', 'pass', 'ravine', 'forest', 'tree', 'cedar', 'river', 'valley',
               'village', 'town', 'city', 'settlement', 'peak', 'ridge', 'hill', 'lake', 'island', 'coast', 'road',
               'street', 'house', 'building', 'station', 'church', 'cemetery'}
MAP_LINE = re.compile(r"\b(?:maps?|route|trail|path they|where (?:they|it|the)|located|location|kilomet\w+ (?:from|north|"
                      r"south|east|west)|miles (?:from|north|south|east|west))\b", re.I)
DOCUMENT_LINE = re.compile(r"\b(?:files?|documents?|case|report|records?|diar(?:y|ies)|letters?|notes?|telegrams?|"
                           r"archives?|investigation|inquest|verdict|statements?|papers)\b", re.I)
NEWSPAPER_LINE = re.compile(r"\b(?:newspapers?|press|headlines?|front pages?|reported|articles?|papers? (?:said|wrote|ran))\b",
                            re.I)
PORTRAIT_LINE = re.compile(r"\b(?:portrait|face|photo of (?:him|her)|leader|was (?:a|an|the|one)|(?:\d+|twenty\S*)-year-old)\b",
                           re.I)
WORD = re.compile(r"[a-zа-яё][a-zа-яё'-]+", re.I)
YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-4]\d)\b")
DECADE = re.compile(r"\b(?:(early|mid|late)[- ])?(1[5-9]\d|20[0-4])0s\b", re.I)
DECADE_PARTS = {'early': (0, 4), 'mid': (3, 7), 'late': (5, 9)}
# A number after a camera's file prefix ("IMG 1961", "DSC_1959", "P1959") is not a year.
CAMERA_NUMBER = re.compile(r"(?:(?<![a-z])(?:img|dsc[nf]?|dscn|pict?|mvi|cimg|sam|scan|p|no\.?)[ _-]?|[_#])$", re.I)


def stem(word: str) -> str:
    word = re.sub(r"['’]s$", '', word.casefold()).strip("'’-")
    for end in ('ies', 'es', 's'):
        if len(word) > 4 and word.endswith(end) and not word.endswith('ss'):
            return word[:-len(end)] + ('y' if end == 'ies' else '')
    return word


def years_in(text: str) -> list[int]:
    """Years named in a text; a decade ("the late 1950s") gives its first and last year."""
    text = str(text or '')
    out = [int(year) for year in YEAR.findall(text)]
    for part, decade in DECADE.findall(text):
        low, high = DECADE_PARTS.get(part.casefold(), (0, 9))
        out += [int(decade) * 10 + low, int(decade) * 10 + high]
    return out


# A war names a time as a year does: a life vest of the "Korean War" lay beside the airmen of 1943.
WARS = ((re.compile(r'\b(?:world war (?:ii|2|two)|second world war|ww ?(?:ii|2))\b', re.I), 1939, 1945),
        (re.compile(r'\b(?:world war (?:i|1|one)|first world war|great war|ww ?(?:i|1))\b', re.I), 1914, 1918),
        (re.compile(r'\bkorean war\b', re.I), 1950, 1953), (re.compile(r'\bvietnam war\b', re.I), 1955, 1975),
        (re.compile(r'\b(?:american|u\.?s\.?) civil war\b', re.I), 1861, 1865), (re.compile(r'\bspanish civil war\b', re.I), 1936, 1939),
        (re.compile(r'\bboer war\b', re.I), 1880, 1902), (re.compile(r'\bcrimean war\b', re.I), 1853, 1856),
        (re.compile(r'\b(?:gulf war|iraq war|war in afghanistan)\b', re.I), 1990, 2021))


def another_war(title: str, years: list[int]) -> str:
    """The war a picture's title names, when the story is of another time ('' when it names none, or that of the story)."""
    named = [(found.group(0), first, last) for rule, first, last in WARS if (found := rule.search(clean_text(title)))]
    if not years or not named or any(first - ERA_SLACK <= year <= last + ERA_SLACK for _, first, last in named for year in years):
        return ''
    return named[0][0]


def title_year(title: str) -> int | None:
    """The year a file's title names, or None. A camera file number ("Dyatlov pass tent IMG 1961.jpg") is not one."""
    name = cast.unglued(re.sub(r'\.(?:jpe?g|png|gif|tiff?|webp|svg)$', '', clean_text(title), flags=re.I))
    for found in YEAR.finditer(name):
        before = name[max(0, found.start() - 8):found.start()]
        if CAMERA_NUMBER.search(before) or re.match(r'[\d_]', name[found.end():found.end() + 1]):
            continue
        return int(found.group(1))
    return None


def year_of(date: str) -> int | None:
    found = years_in(re.sub(r'<[^>]+>', ' ', str(date or '')))
    return found[0] if found else None


# ----- candidates and matches --------------------------------------------------------------------------------

@dataclass
class Candidate:
    """One picture an archive offered, with everything the gates and the credits need."""
    source: str                 # 'commons', 'loc' or 'openverse'
    key: str                    # The original file's URL: one picture, whichever source found it.
    title: str
    page_url: str               # The file's own page (what the credits link to).
    file_url: str               # The original file.
    fetch_url: str              # What is downloaded (a thumbnail of at most THUMB_WIDTH).
    width: int = 0
    height: int = 0
    mime: str = ''
    licence: str = ''
    licence_link: str = ''
    author: str = ''
    credit: str = ''
    date: str = ''
    year: int | None = None
    description: str = ''
    categories: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    non_free: bool = False
    resolved: bool = True       # False until the source filled in the licence (the Library of Congress).
    extra: dict = field(default_factory=dict)

    def text(self) -> str:
        apart = clean_title(self.title)
        return plain(' '.join([self.title, *([apart] if apart.count(' ') > clean_text(self.title).replace('_', ' ').count(' ') else []),
                               self.description, ' '.join(self.categories), ' '.join(self.tags)]))

    def short_side(self) -> int:
        return min(self.width, self.height) if self.width and self.height else 0


@dataclass
class Match:
    """A real picture chosen for one line of a video."""
    index: int                  # The line's position in the list given to plan_video.
    path: str                   # The cached RGB JPEG.
    kind: str                   # 'photo', 'document', 'newspaper', 'map' or 'portrait'.
    is_person: bool             # Shows a real person: no zoom into faces, no horror grade.
    victim: bool                # Shows a victim of the story: never on a thumbnail with horror text.
    grayscale: bool             # Black and white: longedit.fear_grade(archival=True).
    licence: dict               # The licence record (licence_record).
    score: float
    scores: dict
    reason: str
    uses: int = 1               # How many lines of the video show this picture (at most MAX_USES).
    more: list = field(default_factory=list)   # Matches of other photos of the same place, for a line that is on screen long (_more_views).
    faces: list = field(default_factory=list)  # Matches for the people the line names, in the order they are said (scores['said']: the surname) (_faces).

    def to_dict(self) -> dict:
        return asdict(self)


def licence_record(candidate: Candidate) -> dict:
    """Everything the description credit needs, and whether the picture may be changed (thumbnails)."""
    name = candidate.licence
    if candidate.source == 'pixabay':
        return stock_record(candidate)
    share_alike = name.startswith('CC BY-SA')
    attribution = name.startswith('CC BY') or str(candidate.extra.get('attribution_required') or '').casefold() == 'true'
    restrictions = clean_text(candidate.extra.get('restrictions') or '')
    pageid = candidate.extra.get('pageid')
    return {'title': clean_title(candidate.title), 'author': clean_text(candidate.author) or 'Unknown author',
            'source': SOURCE_NAMES.get(candidate.source, candidate.source), 'source_url': candidate.file_url,
            'file_page': candidate.page_url, 'short_page': short_page(candidate.page_url, pageid),
            'page_id': pageid, 'licence': name, 'licence_url': licence_url(name, candidate.licence_link),
            # Why it is public domain (the Commons PD category, e.g. "PD-RU-exempt"): for the credit and any
            # takedown reply. The gate already refused every file Commons marks as copyrighted in the U.S.
            'basis': candidate.extra.get('basis') or '',
            'us_status': 'not marked as copyrighted in the U.S. on Commons' if candidate.source == 'commons' else '',
            'date': clean_text(candidate.date), 'credit': clean_text(candidate.credit)[:300],
            'attribution_required': attribution, 'share_alike': share_alike,
            # Commons "Restrictions" (personality rights, trademark...): the picture may be shown in the video but
            # never on a thumbnail.
            'restrictions': restrictions, 'thumbnail_allowed': not restrictions,
            # Every licence the gate lets through allows changes (cropping, grading, text on a thumbnail); a
            # CC BY-SA change must keep the licence and the credit. The credit block says the pictures were changed.
            'modification_allowed': True, 'modified': 'cropped, enlarged and colour-graded'}


def short_page(page_url: str, pageid=None) -> str:
    """A short, readable link to a file's page: Commons ?curid=<pageid>, else the page URL without %-escapes
    (YouTube shows Unicode), so a credit line stays short."""
    if pageid and 'wikimedia.org' in str(page_url or ''):
        return f'https://commons.wikimedia.org/?curid={pageid}'
    try:
        return urllib.parse.unquote(str(page_url or ''))
    except Exception:  # noqa: BLE001
        return str(page_url or '')


SOURCE_NAMES = {'commons': 'Wikimedia Commons', 'loc': 'Library of Congress', 'openverse': 'Openverse',
                'pixabay': 'Pixabay',
                'met': 'The Metropolitan Museum of Art', 'aic': 'Art Institute of Chicago',
                'nasa': 'NASA Image and Video Library', 'smithsonian': 'Smithsonian Open Access',
                'ia': 'Internet Archive'}


def clean_text(text) -> str:
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', str(text or ''))).split())


@functools.lru_cache(maxsize=20000)
def clean_title(title: str) -> str:
    title = clean_text(title)
    title = re.sub(r'^File:', '', title)
    # "RedCrownBarrowHideout1933" is one word to every rule that looks for the Red Crown.
    return cast.unglued(re.sub(r'\.(?:jpe?g|png|gif|tiff?|webp|svg)$', '', title, flags=re.I).replace('_', ' ').strip())


CREDIT_HEADER = 'Archive pictures (cropped, enlarged and colour-graded from the originals):'
COMPACT_HEADER = CREDIT_HEADER + ' each number is the page commons.wikimedia.org/?curid=NUMBER'
STOCK_CREDIT = 'Stock photos: Pixabay (Pixabay Content License).'
OTHERS_PUBLIC = 'The other archive pictures are public domain: full list in the pinned comment.'
CREDIT_POINTER = 'Archive picture credits and licences: see the pinned comment.'


def _shorten(text: str, size: int) -> str:
    text = clean_text(text).replace('<', '').replace('>', '')   # YouTube refuses < and >.
    return text if len(text) <= size else text[:size - 1].rstrip() + '…'


def _records(matches) -> list[dict]:
    out, seen = [], set()
    for match in matches or []:
        if not match:
            continue
        if isinstance(match, Match):
            record = match.licence
        else:   # A Match.to_dict() (with its 'licence' record) or a licence record itself.
            record = match['licence'] if isinstance(match.get('licence'), dict) else match
        key = record.get('file_page') or record.get('source_url')
        if key in seen:
            continue
        seen.add(key)
        out.append(record)
    return out


def credit_line(record: dict) -> str:
    """One short TASL line: "Title" by Author, <the file's page (the source)>, Licence. The link names the archive
    (commons.wikimedia.org, loc.gov...), so the archive's name is not repeated."""
    author = record.get('author') or ''
    by = f' by {_shorten(author, 32)}' if author and author.casefold() != 'unknown author' else ''
    page = record.get('short_page') or short_page(record.get('file_page') or '', record.get('page_id'))
    if not page:
        page = record.get('source') or ''
    # The title gives way first: the page and the licence are what the licence asks for, and are never cut.
    room = max(12, 200 - len(f'""{by}, {page}, {record["licence"]}'))
    return f'"{_shorten(record["title"], min(50, room))}"{by}, {page}, {record["licence"]}'


def _credit_block(records: list[dict], extra: str = '') -> str:
    if not records:
        return ''
    links = list(dict.fromkeys(f'{record["licence"]}: {record["licence_url"]}' for record in records
                               if record.get('licence_url')))
    parts = [CREDIT_HEADER, *(credit_line(record) for record in records)]
    if links:
        parts.append('Licences: ' + ' | '.join(links))
    if extra:
        parts.append(extra)
    return '\n'.join(parts)


def compact_credits(records: list[dict]) -> str:
    """The same credits in about half the room, for a video with forty of them: one line an author and licence, with each
    picture's short title and the number of its page on Commons (its address elsewhere), and each licence's link once."""
    groups: dict[tuple, list[str]] = {}
    for record in records:
        author = _shorten(record.get('author') or 'Unknown author', 28)
        number = record.get('page_id') if 'commons.wikimedia.org' in str(record.get('file_page') or '') else None
        page = str(number or record.get('short_page') or short_page(record.get('file_page') or '') or record.get('source') or '')
        groups.setdefault((author, record['licence']), []).append(f'"{_shorten(record["title"], 22)}" {page}')
    links = list(dict.fromkeys(f'{record["licence"]}: {record["licence_url"]}' for record in records if record.get('licence_url')))
    return '\n'.join([COMPACT_HEADER, *(f'{author}, {licence}: {", ".join(rows)}' for (author, licence), rows in groups.items()),
                      *(['Licences: ' + ' | '.join(links)] if links else [])])


def credit_parts(matches, limit: int | None = None) -> tuple[str, str]:
    """(the description's credit block, the full block for the pinned comment or ''). limit: the characters the
    description has left for credits (YouTube allows 5000 in all). When the full block does not fit, the pictures
    that need attribution (CC BY, CC BY-SA) stay in the description, in full or else in short (compact_credits), and the
    full list goes to the pinned comment; when even those do not fit, the description points to the pinned comment. Stock
    photos are named apart, in one line: they are no archive pictures and not in the public domain."""
    every = _records(matches)
    records = [record for record in every if record.get('licence') != PIXABAY_LICENCE]
    stock = STOCK_CREDIT if len(records) < len(every) else ''
    if stock and not records:
        return (stock, '') if limit is None or len(stock) <= limit else ('', stock)
    full = _credit_block(records, stock)
    if limit is None or len(full) <= limit:
        return full, ''
    needed = [record for record in records if record.get('attribution_required')]
    rest = '\n'.join(part for part in (OTHERS_PUBLIC if len(needed) < len(records) else '', stock) if part)
    for short in (_credit_block(needed, rest), '\n'.join(part for part in (compact_credits(needed), rest) if part)) if needed else ():
        if len(short) <= limit:
            return short, full
    if not needed and len(CREDIT_POINTER) <= limit:
        return CREDIT_POINTER, full
    return (CREDIT_POINTER if len(CREDIT_POINTER) <= limit else ''), full


def credits(matches, limit: int | None = None) -> str:
    """The description's credit block: a note that the pictures were changed, one short TASL line (Title, Author,
    Source, Licence) per picture used, and each licence's link once. See credit_parts for a length limit."""
    return credit_parts(matches, limit)[0]


# ----- polite HTTP -------------------------------------------------------------------------------------------

class RateLimited(RuntimeError):
    """A host asked us to wait longer than MAX_RETRY_AFTER, or kept refusing: it is not asked again this run."""


class Budget(RuntimeError):
    """The request budget of this run is spent."""


def retry_after(value) -> float | None:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def requests_fetch(url: str, headers: dict, timeout: float, limit: int) -> tuple[int, dict, bytes]:
    """GET url: (status, lower-case headers, body). The body stops at limit bytes (then it is cut: the caller
    checks the length). No cookies, no keys."""
    import requests
    with requests.get(url, headers=headers, timeout=timeout, stream=True, allow_redirects=True) as response:
        chunks, size = [], 0
        for chunk in response.iter_content(65536):
            chunks.append(chunk)
            size += len(chunk)
            if size > limit:
                break
        return response.status_code, {key.lower(): value for key, value in response.headers.items()}, b''.join(chunks)


def contact_link() -> str:
    """The link to the channel or project the creator put in .env as WIKI_CONTACT, or '': an e-mail address is never sent from here."""
    try:
        from topicbank import wiki_contact
        value = str(wiki_contact() or '')
    except Exception:  # noqa: BLE001 - asked slowly, without a contact
        return ''
    return value if re.match(r'https?://', value) and '@' not in value.split('/')[2] else ''


class Polite:
    """One request at a time, a gap per host, Retry-After and maxlag honoured, a budget of calls per run."""

    def __init__(self, fetch=None, *, sleep=time.sleep, clock=time.monotonic, gaps: dict | None = None,
                 budget: int | None = None, user_agent: str = USER_AGENT, record=None, answers: Path | None = None,
                 answer_days: float = ANSWER_DAYS, memory: Path | None = None, wall=time.time):
        self.fetch = fetch or requests_fetch
        # Optional file of hosts that asked to be left alone (a long Retry-After, a bot challenge, repeated 429s)
        # and until when: shared by every video, so the next one does not spend a request and seconds on them.
        self.memory, self.wall = (Path(memory) if memory else None), wall
        # Optional folder of earlier JSON answers (keyed by URL): a second run of the same video, or a rerender,
        # asks the archives nothing again for answer_days.
        self.answers, self.answer_days = (Path(answers) if answers else None), answer_days
        self.sleep, self.clock = sleep, clock
        self.gaps = {**HOST_GAPS, **(gaps or {})}
        self.budget, self.calls = budget, 0
        self.user_agent = user_agent
        self.last: dict[str, float] = {}
        self.blocked: dict[str, str] = {}
        self.slow: dict[str, int] = {}       # Pictures in a row that a host did not send in time.
        self.rest: dict[str, float] = {}     # A blocked host: the clock() time from which it may be asked again.
        self.lock = threading.Lock()
        self.record = record   # Optional callable(url, status, body) (used to record fixtures).
        self.waited = 0.0
        self.deadline: float | None = None   # A clock() time after which no request is started (Budget).
        self.last_cached = False             # The last json() answer came from the answers folder.

    @staticmethod
    def _lane(host: str, url: str) -> str:
        """What shares one gap: a host, or one part of a host that has a pace of its own (PATH_GAPS)."""
        path = urllib.parse.urlsplit(url).path
        return next((f'{name}{start}' for name, start in PATH_GAPS if name == host and path.startswith(start)), host)

    def _gap(self, lane: str) -> float:
        if lane in self.gaps:
            return self.gaps[lane]
        own = next((gap for (name, start), gap in PATH_GAPS.items() if f'{name}{start}' == lane), None)
        return self.gaps.get(lane.split('/', 1)[0], DEFAULT_GAP) if own is None else own

    def _wait(self, host: str) -> None:
        gap = self._gap(host)
        last = self.last.get(host)
        if last is not None:
            rest = gap - (self.clock() - last)
            if rest > 0:
                if self.deadline is not None and self.clock() + rest >= self.deadline:
                    raise Budget('time limit reached')
                self.sleep(rest)
                self.waited += rest

    def _remembered(self, host: str) -> str:
        """Why a host is still to be left alone, from the memory file, or ''."""
        if self.memory is None:
            return ''
        try:
            row = json.loads(self.memory.read_text(encoding='utf-8')).get(host) or {}
            return str(row.get('why') or 'asked to wait') if float(row.get('until') or 0) > self.wall() else ''
        except (OSError, ValueError, TypeError, AttributeError):
            return ''

    def _remembered_for(self, host: str) -> float:
        """The seconds a host from the memory file still wants to be left alone."""
        try:
            return max(0.0, float(json.loads(self.memory.read_text(encoding='utf-8'))[host]['until']) - self.wall())
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return COOL_DOWN

    def resting(self) -> dict[str, float]:
        """The hosts that asked to be left alone in this run, and for how many more seconds (0: the rest is over)."""
        with self.lock:
            now = self.clock()
            return {host: max(0.0, self.rest[host] - now) for host in self.blocked if host in self.rest}

    def wake(self) -> list[str]:
        """The hosts whose rest is over may be asked again in this run, from now on at the slowest pace. A host that
        is still resting stays blocked: nothing here asks one sooner than it wanted."""
        with self.lock:
            now = self.clock()
            ready = [host for host in self.blocked if host in self.rest and self.rest[host] <= now]
            for host in ready:
                self.blocked.pop(host)
                self.rest.pop(host)
                self.gaps[host] = max(self._gap(host), MAX_GAP / 2)
            return ready

    def _remember(self, host: str, seconds: float, why: str) -> None:
        self.rest[host] = self.clock() + min(max(0.0, seconds), MAX_REMEMBER)
        if self.memory is None or not host:
            return
        try:
            try:
                rows = json.loads(self.memory.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                rows = {}
            now = self.wall()
            rows = {name: row for name, row in rows.items() if isinstance(row, dict)
                    and float(row.get('until') or 0) > now} if isinstance(rows, dict) else {}
            rows[host] = {'until': round(now + min(max(0.0, seconds), MAX_REMEMBER), 1), 'why': why}
            self.memory.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.memory.with_name(f'{self.memory.name}.{threading.get_ident()}.part')
            temporary.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            temporary.replace(self.memory)
        except (OSError, ValueError, TypeError):
            pass

    def get(self, url: str, *, accept: str = 'application/json', limit: int = MAX_JSON_BYTES,
            headers: dict | None = None) -> tuple[int, dict, bytes]:
        """headers: extra request headers (an API key a host wants in a header). They are sent to that host only
        and are never written to a log, a report or the answers folder."""
        real_host = urllib.parse.urlsplit(url).hostname or ''
        host = HOST_ALIASES.get(real_host, real_host)
        lane, partner = self._lane(host, url), BLOCKED_WITH.get(host)
        with self.lock:
            if host in self.blocked:
                raise RateLimited(f'{host}: {self.blocked[host]}')
            earlier = self._remembered(host)
            if earlier:
                self.blocked[host] = f'{earlier} (remembered from an earlier video)'
                self.rest[host] = self.clock() + self._remembered_for(host)
                raise RateLimited(f'{host}: {self.blocked[host]}')
            if partner and (partner in self.blocked or self._remembered(partner)):
                raise RateLimited(f'{host}: not asked while {partner} is refusing')
            sent = {'User-Agent': self.user_agent, 'Accept': accept,
                    **{name: self.user_agent for name in HOST_HEADERS.get(real_host, ())}, **(headers or {})}
            for attempt in range(RETRIES + 1):
                if self.budget is not None and self.calls >= self.budget:
                    raise Budget(f'request budget of {self.budget} spent')
                if self.deadline is not None and self.clock() >= self.deadline:
                    raise Budget('time limit reached')
                self._wait(lane)
                self.calls += 1
                try:
                    status, headers, body = self.fetch(url, dict(sent), TIMEOUT, limit)
                except OSError as exc:   # requests' ConnectionError and Timeout are OSErrors too.
                    if accept.startswith('image/') and type(exc).__name__ == 'ReadTimeout':
                        # One huge thumbnail once cost a story 56 photos. That one is left, and the next is asked for later than usual.
                        self.slow[host] = self.slow.get(host, 0) + 1
                        self.gaps[lane] = min(MAX_GAP, self._gap(lane) * 2)
                        if self.slow[host] < SLOW_IN_A_ROW:
                            raise OSError(f'{host} did not send it in time') from None
                    # Offline, refused or stalled: that host is not asked again in this run.
                    self.blocked[host] = f'unreachable ({type(exc).__name__})'
                    self.rest[host] = self.clock() + UNREACHABLE_REST
                    raise RateLimited(f'{host} unreachable ({type(exc).__name__})') from None
                finally:
                    self.last[lane] = self.clock()
                self.slow.pop(host, None)
                headers = {str(key).lower(): value for key, value in (headers or {}).items()}
                if self.record:
                    self.record(url, status, body)
                if status == 429 and host in FIRST_REFUSAL:
                    # Obeyed at once and for the rest of the video, whatever Retry-After says.
                    self.blocked[host] = 'asked to wait (429)'
                    self._remember(host, FIRST_REFUSAL_REST, self.blocked[host])
                    raise RateLimited(f'{host} asked us to wait: not asked again for this video')
                if status in (429, 503):
                    wait = retry_after(headers.get('retry-after'))
                    # At least what the host asked for, and three times longer with every refusal in a row.
                    asked = BACKOFF if wait is None else wait
                    wait = max(asked, BACKOFF * 3 ** attempt if attempt else 0.0)
                    if asked > MAX_RETRY_AFTER or attempt == RETRIES:
                        self.blocked[host] = f'asked to wait ({status})'
                        self._remember(host, asked if asked > MAX_RETRY_AFTER else COOL_DOWN, self.blocked[host])
                        raise RateLimited(f'{host} asked us to wait {asked:.0f} s')
                    if self.deadline is not None and self.clock() + wait >= self.deadline:
                        raise Budget('time limit reached')
                    # Asked to slow down: the rest of this run keeps a longer gap to that host, so the next
                    # picture is not refused as well (Wikimedia throttles downloads after about ten).
                    self.gaps[lane] = min(MAX_GAP, max(self._gap(lane) * 2, wait))
                    self.sleep(wait)
                    self.waited += wait
                    continue
                if status == 403 and b'challenge' in body[:4000].lower():
                    self.blocked[host] = 'bot challenge (403)'
                    self._remember(host, CHALLENGE_REST, self.blocked[host])
                    raise RateLimited(f'{host} answers with a bot challenge')
                return status, headers, body
        raise RateLimited(f'{host} kept refusing')

    def json(self, url: str, params: dict | None = None, *, mediawiki: bool = False, fresh: bool = False,
             headers: dict | None = None) -> dict:
        """fresh: never an answer from the answers folder (a licence looked up again before it is used).
        headers: see get (the answers folder is keyed by the address alone, so a key in a header is not kept)."""
        params = dict(params or {})
        if mediawiki:
            params.setdefault('format', 'json')
            params.setdefault('formatversion', '2')
            params.setdefault('maxlag', str(MAXLAG))
        full = url + ('?' + urllib.parse.urlencode(params) if params else '')
        saved = None if fresh else self._answer(full)
        self.last_cached = saved is not None
        if saved is not None:
            return saved
        extra = headers
        for attempt in range(RETRIES + 1):
            status, headers, body = self.get(full, headers=extra)
            if status != 200:
                raise OSError(f'status {status} from {urllib.parse.urlsplit(full).hostname}')
            try:
                data = json.loads(body.decode('utf-8'))
            except ValueError:
                raise OSError('not JSON') from None
            error = data.get('error') if isinstance(data, dict) else None
            if mediawiki and isinstance(error, dict) and error.get('code') in BUSY_CODES:
                # maxlag: the databases lag; too busy: the search servers' pool is full. Both: wait and ask again.
                wait = retry_after(headers.get('retry-after'))
                wait = BUSY_CODES[error['code']] if wait is None else wait
                if wait > MAX_RETRY_AFTER or attempt == RETRIES:
                    raise RateLimited(f'the wiki is busy ({error["code"]})')
                if self.deadline is not None and self.clock() + wait >= self.deadline:
                    raise Budget('time limit reached')
                self.sleep(wait)
                self.waited += wait
                continue
            if mediawiki and isinstance(error, dict):
                raise OSError(f'wiki error {error.get("code")}')
            self._keep_answer(full, data)
            return data
        raise RateLimited('the wiki is busy')

    def _answer_path(self, url: str) -> Path | None:
        return self.answers / f'{hashlib.sha1(url.encode("utf-8")).hexdigest()}.json' if self.answers else None

    def _answer(self, url: str):
        path = self._answer_path(url)
        if path is None or not path.is_file():
            return None
        try:
            if time.time() - path.stat().st_mtime > self.answer_days * 86400:
                return None
            return json.loads(path.read_text(encoding='utf-8'))['data']
        except (OSError, ValueError, KeyError):
            return None

    def _keep_answer(self, url: str, data) -> None:
        path = self._answer_path(url)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'url': url, 'data': data}, ensure_ascii=False), encoding='utf-8')
        except OSError:
            pass


# ----- sources -----------------------------------------------------------------------------------------------

class Source:
    """An archive. search(query, limit) -> [Candidate]; resolve(candidate) fills in what search left out."""
    name = 'source'

    def __init__(self, http: Polite):
        self.http = http

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        raise NotImplementedError

    def resolve(self, candidate: Candidate) -> Candidate:
        return candidate


def _meta(ext: dict, key: str) -> str:
    value = (ext or {}).get(key) or {}
    return clean_text(value.get('value') if isinstance(value, dict) else value)


def commons_candidate(page: dict, *, repository_must_be_shared: bool = False, stored: bool = False) -> Candidate | None:
    """A Commons file page from the API (prop=imageinfo with extmetadata) as a Candidate, or None when it has no
    file information or (for files listed by Wikipedia) the file is a local, non-Commons file."""
    infos = page.get('imageinfo') or []
    if not infos:
        return None
    info = infos[0]
    repository = page.get('imagerepository') or info.get('imagerepository') or ''
    if repository_must_be_shared and repository != 'shared':
        return None   # Wikipedia's own files are non-free or fair use: never used. (On Commons itself every file
        # is 'local': the check only means something for a file listed by Wikipedia.)
    ext = info.get('extmetadata') or {}
    title = str(page.get('title') or '')
    name = title.split(':', 1)[-1].replace(' ', '_')
    page_url = info.get('descriptionurl') or f'https://commons.wikimedia.org/wiki/File:{urllib.parse.quote(name)}'
    if 'commons.wikimedia.org' not in page_url and repository == 'shared':
        page_url = f'https://commons.wikimedia.org/wiki/File:{urllib.parse.quote(name)}'
    # Wikimedia adds tracking parameters that depend on which wiki answered (?utm_source=en.wikipedia.org...):
    # without them one file has one key (dedupe, cache) and a clean credit link.
    file_url = str(info.get('url') or '').split('?', 1)[0]
    width, height = int(info.get('width') or 0), int(info.get('height') or 0)
    fetch_url, fetch_width = standard_thumb(info.get('thumburl') or file_url, file_url, width,
                                            int(info.get('thumbwidth') or 0))
    date = _meta(ext, 'DateTimeOriginal') or _meta(ext, 'DateTime')
    year = year_of(_meta(ext, 'DateTimeOriginal')) or title_year(title) or None
    short = _meta(ext, 'LicenseShortName')
    categories = [part.strip() for part in _meta(ext, 'Categories').split('|') if part.strip()]
    return Candidate(
        source='commons', key=file_url, title=title, page_url=page_url, file_url=file_url,
        fetch_url=fetch_url, width=width, height=height,
        mime=str(info.get('mime') or ''), licence=short or _meta(ext, 'License'), licence_link=_meta(ext, 'LicenseUrl'),
        author=_meta(ext, 'Artist'), credit=' '.join(part for part in (_meta(ext, 'Credit'), _meta(ext, 'Attribution')) if part),
        date=date, year=year, description=_meta(ext, 'ImageDescription') + ' ' + _meta(ext, 'ObjectName'),
        categories=categories, non_free=str(_meta(ext, 'NonFree')).casefold() == 'true',
        extra={'license_code': _meta(ext, 'License'), 'restrictions': _meta(ext, 'Restrictions'),
               'repository': repository, 'pageid': page.get('pageid'),
               'fetch_width': fetch_width,   # How wide the downloaded thumbnail is (0: not known).
               # No thumbnail of a standard width can be had (a small GIF, a file narrower than the smallest step):
               # only the original could be downloaded, which is never done (gate).
               'original_only': bool(file_url) and fetch_url.split('?', 1)[0] == file_url
               and 'upload.wikimedia.org' in file_url,
               'stored': stored,   # From an answer kept on disk (up to ANSWER_DAYS old): looked up again before use.
               'copyrighted': _meta(ext, 'Copyrighted'), 'attribution_required': _meta(ext, 'AttributionRequired'),
               'basis': pd_basis(categories)})


def pd_basis(categories) -> str:
    """The Commons category that says why a file is public domain ("PD-RU-exempt", "PD-old-70"), or ''."""
    for category in categories or []:
        if re.match(r'(?:pd[- ]|public domain (?:in|due|because|by))', str(category), re.I):
            return str(category)
    return ''


# Commons categories that say a file's licence is in doubt (it may be deleted for copyright reasons, often within 7
# days) or that it is not public domain in the United States (URAA): never used.
DISPUTED = re.compile(r"deletion requests?|possible wrong licen[cs]e|copyright violations?|copyvio|no permission|"
                      r"missing permission|without permission|no source|without (?:a )?(?:source|licen[cs]e)|"
                      r"media (?:without|missing)(?! infobox)|needing human review|"
                      r"flickr images not found|no copyright tag|questionable licen|copyright review|"
                      r"unknown copyright|unclear copyright|disputed|speedy deletion|fair use|non-free|"
                      r"lacking (?:source|permission|author)|license review needed|unreviewed|OTRS pending|VRT pending|"
                      r"permission pending|copyrighted in the u\.?\s?s|copyrighted in the united states|"
                      r"not[- ]pd[- ]us|(?<![a-z])uraa(?![a-z])|undelete in", re.I)
# "Media lacking author information" says that nobody wrote down who took the picture. For a picture of today that is a doubt; for one
# whose rights ran out long ago it is not: the portraits of the captain of the Mary Celeste and of Percy Fawcett were refused for it.
NO_AUTHOR = re.compile(r'lacking author', re.I)
LONG_EXPIRED = re.compile(r'(?<![a-z])pd[- ](?:old[- ](?:100|auto)|us[- ]expired|1923)|(?<![a-z])pd[- ]old[- ][\w-]*expired', re.I)
EXPIRED_AFTER = 100   # Years. A picture of the 1920s may still have an heir.


def disputed_licence(candidate: Candidate) -> str:
    """What puts the file's licence in doubt, or ''."""
    hits = [found for found in map(DISPUTED.search, candidate.categories) if found]
    old = (candidate.year is not None and candidate.year <= time.gmtime().tm_year - EXPIRED_AFTER) or any(
        LONG_EXPIRED.search(name) for name in candidate.categories)
    if old and re.search(r'public domain|(?<![a-z])pd(?![a-z])', candidate.licence or '', re.I):
        hits = [found for found in hits if not NO_AUTHOR.fullmatch(found.group(0))]
    found = hits[0] if hits else US_NOT_FREE.search(f'{candidate.extra.get("restrictions") or ""} {candidate.extra.get("license_code") or ""}')
    return found.group(0) if found else ''


# A file made of other people's pictures (a montage, a collage) with no real author: its credit would be wrong.
COMPOSITE = re.compile(r"credited above|various (?:authors|sources|photographers|artists)|see (?:below|above)|"
                       r"multiple (?:authors|sources)|several authors|^various$|from a variety of", re.I)
COMPOSITE_CATEGORY = re.compile(r"collages?|montages?|photomontage", re.I)


IMAGEINFO = {'prop': 'imageinfo', 'iiprop': 'url|size|mime|extmetadata', 'iiurlwidth': str(THUMB_WIDTH),
             'iiextmetadatafilter': 'LicenseShortName|License|LicenseUrl|Artist|Credit|Attribution|DateTimeOriginal|'
                                    'DateTime|ImageDescription|ObjectName|Categories|NonFree|Restrictions|Copyrighted|'
                                    'AttributionRequired',
             'iiextmetadatalanguage': 'en'}


def standard_thumb(fetch_url: str, file_url: str, width: int, given: int = 0) -> tuple[str, int]:
    """(the address of a Wikimedia thumbnail of a standard width, that width). The API answers a request for a
    thumbnail wider than the file with the ORIGINAL file's address; an original is never downloaded, so the address
    of the widest standard step narrower than the file is built instead (a 640-pixel photo: its 500-pixel
    thumbnail). An address that already is a standard thumbnail, one of another host, and a file type whose
    thumbnails are named differently (TIFF, SVG) are left as they are."""
    fetch_url, plain_url = str(fetch_url or ''), str(file_url or '').split('?', 1)[0]
    host = urllib.parse.urlsplit(fetch_url).hostname or ''
    if not host.endswith('wikimedia.org'):
        return fetch_url, int(given or 0)
    steps = (*SMALL_STEPS, *THUMB_STEPS)
    asked = re.search(r'/(\d+)px-[^/]*$', fetch_url.split('?', 1)[0])
    if '/thumb/' in fetch_url and asked:
        return fetch_url, int(given or asked.group(1))
    found = re.match(r'(https://upload\.wikimedia\.org/wikipedia/[^/]+)/([0-9a-f]/[0-9a-f]{2})/([^/?#]+)$', plain_url)
    step = max((step for step in steps if step < int(width or 0) and step <= THUMB_WIDTH), default=0)
    if not found or not step or not found.group(3).casefold().endswith(('.jpg', '.jpeg', '.png')):
        return fetch_url, int(given or 0)
    name = found.group(3)
    # A very long file name gets a short thumbnail name (MediaWiki's own rule).
    last = name if len(urllib.parse.unquote(name).encode('utf-8')) <= 160 else f'thumbnail.{name.rsplit(".", 1)[-1]}'
    # From the thumbnail server, as in the API's own answers: the old address on upload.wikimedia.org is where the
    # originals are, and every download the app tried there on 25 and 26 December was refused.
    base = found.group(1).replace('://upload.wikimedia.org/', f'://{THUMB_HOST}/', 1)
    return f'{base}/thumb/{found.group(2)}/{name}/{step}px-{last}', step


def thumb_step(width) -> int:
    """The largest standard Wikimedia thumbnail width that is not wider than width (at least the smallest step)."""
    try:
        wanted = int(width or 0)
    except (TypeError, ValueError):
        wanted = THUMB_WIDTH
    return max((step for step in THUMB_STEPS if step <= wanted), default=THUMB_STEPS[0])


class CommonsSource(Source):
    """Wikimedia Commons: full-text search of the File: namespace, a category's files, and the Commons files of an
    English Wikipedia article (Wikipedia's own local files are non-free and are never taken)."""
    name = 'commons'

    def __init__(self, http: Polite, width: int = THUMB_WIDTH):
        super().__init__(http)
        # What is downloaded is always a thumbnail of a standard width, never the original file.
        self.info = {**IMAGEINFO, 'iiurlwidth': str(thumb_step(width))}

    def _info(self) -> dict:
        return getattr(self, 'info', IMAGEINFO)   # A subclass that skips __init__ still asks for thumbnails.

    def _pages(self, data: dict) -> list[dict]:
        pages = (data.get('query') or {}).get('pages') or []
        pages = list(pages.values()) if isinstance(pages, dict) else list(pages)
        return sorted(pages, key=lambda page: page.get('index', 0))

    def _found(self, data: dict, **options) -> list[Candidate]:
        stored = self.http.last_cached
        return [found for found in (commons_candidate(page, stored=stored, **options) for page in self._pages(data))
                if found]

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        data = self.http.json(COMMONS_API, {'action': 'query', 'generator': 'search', 'gsrnamespace': '6',
                                            'gsrsearch': query, 'gsrlimit': str(limit),
                                            **self._info()}, mediawiki=True)
        return self._found(data)

    def category(self, name: str, limit: int = 50) -> list[Candidate]:
        title = name if name.startswith('Category:') else f'Category:{name}'
        data = self.http.json(COMMONS_API, {'action': 'query', 'generator': 'categorymembers', 'gcmtitle': title,
                                            'gcmtype': 'file', 'gcmlimit': str(limit), **self._info()}, mediawiki=True)
        return self._found(data)

    def near(self, lat: float, lon: float, metres: int, limit: int = 50) -> list[Candidate]:
        """The photos TAKEN within metres of a point, the nearest first, in one request: the camera's own position (or the thing's)
        is in the file, so it is that place whatever its title says."""
        data = self.http.json(COMMONS_API, {'action': 'query', 'generator': 'geosearch', 'ggsnamespace': '6', 'ggsprimary': 'all',
                                            'ggscoord': f'{lat:.5f}|{lon:.5f}', 'ggsradius': str(max(10, min(10000, int(metres)))),
                                            'ggslimit': str(limit), **self._info()}, mediawiki=True)
        return self._found(data)

    def points(self, articles: list[str]) -> dict[str, tuple[float, float]]:
        """{the name asked: (latitude, longitude)} for the English Wikipedia articles that have a point of their own, in one request."""
        asked = [name for name in dict.fromkeys(articles) if name][:20]
        if not asked:
            return {}
        data = self.http.json(WIKIPEDIA_API, {'action': 'query', 'titles': '|'.join(asked), 'prop': 'coordinates', 'coprimary': 'primary',
                                              'colimit': '50', 'coprop': 'dim|globe', 'redirects': '1'}, mediawiki=True)
        query = data.get('query') or {}
        became = {row.get('from'): row.get('to') for row in [*(query.get('normalized') or []), *(query.get('redirects') or [])]
                  if isinstance(row, dict)}
        found = {}
        for page in self._pages(data):
            for row in page.get('coordinates') or []:
                try:
                    lat, lon, wide = float(row['lat']), float(row['lon']), float(row.get('dim') or 0)
                except (KeyError, TypeError, ValueError):
                    continue
                if row.get('globe', 'earth') == 'earth' and (abs(lat) > 0.01 or abs(lon) > 0.01) and wide <= NEAR_WIDEST:
                    found[str(page.get('title') or '')] = (lat, lon)
                    break
        out = {}
        for name in asked:
            title = name
            for _ in range(3):  # "loch roag" -> "Loch roag" -> "Loch Roag".
                title = became.get(title, title)
            if title in found:
                out[name] = found[title]
        return out

    def tree(self, name: str, limit: int = 50, pages: int = 1, under: bool = False) -> tuple[list[Candidate], list[str]]:
        """A category's files (with their licence data: up to 50 files in the one request) and the names of its
        subcategories, in ONE request instead of two. pages: how many pages of 50 are read when the category
        holds more (one more request each). under: the subcategories are wanted, also when the files did not end. They come after the last
        file, so a category of 200 bombers seemed to have none, and nobody saw the one with their cockpits (30 December 2026)."""
        title = name if name.startswith('Category:') else f'Category:{name}'
        found, subs, more = [], [], {}
        for _ in range(max(1, pages)):
            data = self.http.json(COMMONS_API, {'action': 'query', 'generator': 'categorymembers', 'gcmtitle': title,
                                                'gcmtype': 'file|subcat', 'gcmlimit': str(limit), **self._info(),
                                                **more}, mediawiki=True)
            subs += [str(page['title']) for page in self._pages(data) if page.get('ns') == 14 and page.get('title')]
            found += self._found(data)
            more = {key: str(value) for key, value in (data.get('continue') or {}).items()
                    if key == 'gcmcontinue'} if isinstance(data, dict) else {}
            if not more:
                break
        if more and under:
            subs += self.subcategories(title, limit=UNDER_MOST)
        return found, list(dict.fromkeys(subs))

    def parents(self, name: str) -> list[str]:
        """The categories a Commons category is in (hidden maintenance categories left out), in one request:
        the way up the tree, to the place a lighthouse stands on and the region's other islands."""
        title = name if name.startswith('Category:') else f'Category:{name}'
        data = self.http.json(COMMONS_API, {'action': 'query', 'titles': title, 'prop': 'categories',
                                            'clshow': '!hidden', 'cllimit': 'max'}, mediawiki=True)
        out = []
        for page in self._pages(data):
            out += [str(row.get('title') or '').split(':', 1)[-1] for row in page.get('categories') or []]
        return [name for name in dict.fromkeys(out) if name]

    def sizes(self, names: list[str]) -> dict[str, int]:
        """{a category's name: how many files it holds} for the ones that exist, up to 50 names in one request."""
        data = self.http.json(COMMONS_API, {'action': 'query', 'prop': 'categoryinfo',
                                            'titles': '|'.join(f'Category:{name}' for name in names[:50])}, mediawiki=True)
        return {str(page.get('title') or '').split(':', 1)[-1]: int((page.get('categoryinfo') or {}).get('files') or 0)
                for page in self._pages(data) if 'missing' not in page and page.get('title')}

    def linked_categories(self, article: str) -> list[str]:
        """The Commons categories an English Wikipedia article links to (its "Commons category" box)."""
        data = self.http.json(WIKIPEDIA_API, {'action': 'query', 'titles': article, 'prop': 'iwlinks|pageprops',
                                              'iwlimit': '500', 'ppprop': 'wikibase_item', 'redirects': '1'}, mediawiki=True)
        return list(dict.fromkeys(name for page in self._pages(data) for name in self._its_categories(page)))

    @staticmethod
    def _its_categories(page: dict) -> list[str]:
        """The Commons categories a Wikipedia page links to, in the long way ("commons:") or the short one ("c:"): the Titanic's box has the
        short one, and nothing filed under the ship was ever read (30 December 2026)."""
        out = []
        for link in page.get('iwlinks') or []:
            title = str(link.get('title') or link.get('*') or '').replace('_', ' ').strip()
            if str(link.get('prefix') or 'commons').casefold() in ('commons', 'c') and title.casefold().startswith('category:') and title.split(':', 1)[1].strip():
                out.append(title.split(':', 1)[1].strip())
        return out

    def article_links(self, article: str) -> list[str]:
        """The Wikipedia articles an article links to, in the order of the alphabet."""
        links, more = [], {}
        for _ in range(PERSON_LINK_PAGES):
            data = self.http.json(WIKIPEDIA_API, {'action': 'query', 'titles': article, 'redirects': '1', 'prop': 'links', 'plnamespace': '0',
                                                  'pllimit': '500', **more}, mediawiki=True)
            links += [str(link.get('title') or '') for page in self._pages(data) for link in page.get('links') or []]
            more = {key: str(value) for key, value in (data.get('continue') or {}).items()}
            if not more:
                break
        return links

    def person_pages(self, article: str, names: list[str]) -> dict[str, dict]:
        """The Wikipedia page of each of a story's people, by the story's own article: it links to "Edward Smith (sea captain)" and to "Jack
        Phillips (wireless operator)", and not to the baseball player. {name: {'title', 'image', 'categories'}}: the portrait its page
        opens with and its category on Commons. Two or three requests; nobody who is living."""
        links = self.article_links(article)
        wanted = {name: title for name in names if (title := own_page(name, links))}
        if not wanted:
            return {}
        data = self.http.json(WIKIPEDIA_API, {
            'action': 'query', 'titles': '|'.join(dict.fromkeys(wanted.values())), 'redirects': '1', 'prop': 'pageimages|iwlinks|pageprops|categories',
            'piprop': 'name', 'pilimit': '50', 'iwlimit': '500', 'ppprop': 'disambiguation', 'clcategories': 'Category:Living people'}, mediawiki=True)
        query = data.get('query') or {}
        moved = {str(row.get('from')): str(row.get('to')) for key in ('normalized', 'redirects') for row in query.get(key) or []}
        pages = {str(page.get('title')): page for page in self._pages(data)}
        out = {}
        for name, title in wanted.items():
            title = moved.get(title, title)
            page = pages.get(moved.get(title, title)) or {}
            if not page or page.get('missing') or 'disambiguation' in (page.get('pageprops') or {}) or page.get('categories'):
                continue
            out[name] = {'title': str(page.get('title')), 'image': str(page.get('pageimage') or '').replace('_', ' '), 'categories': self._its_categories(page)[:1]}
        return out

    def files(self, *, pageids=(), titles=()) -> list[Candidate]:
        """Files looked up again by page id or title, never from the answers folder: the licence, the categories
        (a deletion request, "Media without a source", URAA) as Commons has them now."""
        out = []
        for key, values in (('pageids', [str(value) for value in pageids if value]),
                            ('titles', [str(value) for value in titles if value])):
            for start in range(0, len(values), 50):
                data = self.http.json(COMMONS_API, {'action': 'query', key: '|'.join(values[start:start + 50]),
                                                    **self._info()}, mediawiki=True, fresh=True)
                out += [found for found in (commons_candidate(page) for page in self._pages(data))
                        if found]
        return out

    def subcategories(self, name: str, limit: int = 20) -> list[str]:
        title = name if name.startswith('Category:') else f'Category:{name}'
        data = self.http.json(COMMONS_API, {'action': 'query', 'list': 'categorymembers', 'cmtitle': title,
                                            'cmtype': 'subcat', 'cmlimit': str(limit)}, mediawiki=True)
        return [row['title'] for row in (data.get('query') or {}).get('categorymembers') or []]

    def article_for(self, text: str) -> str:
        """The English Wikipedia article a story told in a sentence is about ("The SS Waratah vanished off South Africa, 1909": SS
        Waratah), or '': the first result whose name shares a proper word with it."""
        data = self.http.json(WIKIPEDIA_API, {'action': 'query', 'list': 'search', 'srsearch': str(text)[:200], 'srlimit': '3',
                                              'srnamespace': '0', 'srprop': ''}, mediawiki=True)
        said = {stem(word) for word in WORD.findall(str(text).casefold())}
        for row in ((data.get('query') or {}).get('search') or []) if isinstance(data, dict) else []:
            title = str(row.get('title') or '')
            if not re.match(r'(?:list|index|timeline) of ', title, re.I) and set(story_names({'wiki_title': title})) & said:
                return title
        return ''

    def article_images(self, article: str, limit: int = 50) -> list[Candidate]:
        """The pictures of an English Wikipedia article that are hosted on Commons (imagerepository 'shared')."""
        data = self.http.json(WIKIPEDIA_API, {'action': 'query', 'generator': 'images', 'titles': article,
                                              'gimlimit': str(limit), 'redirects': '1', **self._info()},
                              mediawiki=True)
        return self._found(data, repository_must_be_shared=True)


class LocSource(Source):
    """The Library of Congress (loc.gov JSON API): photos and newspapers. Its search results do not say the
    rights, so a shortlisted candidate is resolved from its item page (rights_advisory)."""
    name = 'loc'

    def __init__(self, http: Polite, collections=('photos', 'newspapers')):
        super().__init__(http)
        self.collections = tuple(collections)

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        out = []
        for collection in self.collections:
            data = self.http.json(LOC_SEARCH.format(collection=collection),
                                  {'q': query, 'fo': 'json', 'c': str(limit), 'at': 'results'})
            for item in data.get('results') or []:
                found = loc_candidate(item, collection)
                if found:
                    out.append(found)
        return out

    def resolve(self, candidate: Candidate) -> Candidate:
        if candidate.resolved:
            return candidate
        data = self.http.json(candidate.page_url.rstrip('/') + '/', {'fo': 'json', 'at': 'item'})
        item = data.get('item') or {}
        rights = item.get('rights_advisory') or item.get('rights') or ''
        rights = ' '.join(rights) if isinstance(rights, list) else str(rights)
        candidate.licence = rights
        names = item.get('contributor_names') or item.get('creators') or []
        names = names if isinstance(names, list) else [names]
        candidate.author = candidate.author or clean_text(', '.join(str(name) for name in names))
        candidate.credit = clean_text(item.get('credit_line') or candidate.credit)
        candidate.resolved = True
        return candidate


def loc_candidate(item: dict, collection: str = 'photos') -> Candidate | None:
    urls = [url for url in item.get('image_url') or [] if isinstance(url, str)]
    if not urls or item.get('access_restricted'):
        return None

    def size(url: str) -> int:
        found = re.search(r'#h=(\d+)&w=(\d+)', url)
        return int(found.group(1)) * int(found.group(2)) if found else 0

    best = max(urls, key=size)
    found = re.search(r'#h=(\d+)&w=(\d+)', best)
    height, width = (int(found.group(1)), int(found.group(2))) if found else (0, 0)
    best = best.split('#', 1)[0]
    if best.startswith('//'):
        best = 'https:' + best
    page = item.get('id') or item.get('url') or ''
    rights = item.get('rights_advisory') or item.get('rights') or ''
    rights = ' '.join(rights) if isinstance(rights, list) else str(rights)
    return Candidate(
        source='loc', key=best, title=clean_text(item.get('title')), page_url=page, file_url=best, fetch_url=best,
        width=width, height=height, mime='image/jpeg', licence=rights,
        author=clean_text(', '.join(item.get('contributor') or []) if isinstance(item.get('contributor'), list) else item.get('contributor')),
        date=clean_text(item.get('date')), year=year_of(item.get('date')),
        description=clean_text(' '.join(item.get('description') or []) if isinstance(item.get('description'), list) else item.get('description')),
        categories=[clean_text(subject) for subject in item.get('subject') or []],
        tags=[clean_text(place) for place in item.get('location') or []], resolved=bool(rights),
        extra={'collection': collection})


def archive_mime(filetype) -> str:
    kind = str(filetype or '').casefold().strip('.')
    return {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'tif': 'image/tiff', 'svg': 'image/svg+xml'}.get(
        kind, f'image/{kind}' if kind else '')


class OpenverseSource(Source):
    """Openverse (anonymous): only pictures under PDM, CC0, CC BY or CC BY-SA are asked for."""
    name = 'openverse'

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        return self._ask(query, limit, 'geographorguk')

    def elsewhere(self, query: str, limit: int = 20) -> list[Candidate]:
        """The same without the copies of Commons files, which are only trusted on Commons (gate): 17 of the first 20
        answers for "Flannan Isles" were those, and the old postcard of the lighthouse on Flickr came after them."""
        return self._ask(query, limit, 'wikimedia,geographorguk')

    def _ask(self, query: str, limit: int, without: str) -> list[Candidate]:
        data = self.http.json(OPENVERSE_API, {'q': query, 'license': 'pdm,cc0,by,by-sa', 'page_size': str(limit),
                                              'mature': 'false', 'excluded_source': without})
        return [found for found in (openverse_candidate(item) for item in data.get('results') or []) if found]


# What says that the year in a title is the picture's own: a postcard "of 1912" is from 1912, "the storm of 1900" may be
# yesterday's photo of a plaque.
OLD_PRINT = re.compile(r"\b(?:post ?cards?|photochrom\w*|lantern slides?|glass (?:plates?|negatives?)|engravings?|etchings?|"
                       r"lithographs?|cabinet cards?|stereo(?:views?|graphs?|cards?)|daguerreotypes?|tintypes?)\b", re.I)


def openverse_candidate(item: dict) -> Candidate | None:
    url = item.get('url') or ''
    if not url:
        return None
    title = clean_text(item.get('title'))
    tags = [clean_text(tag.get('name')) for tag in item.get('tags') or [] if isinstance(tag, dict)]
    year = title_year(title) if OLD_PRINT.search(f'{title} {" ".join(tags)}') else None
    code, version = str(item.get('license') or ''), str(item.get('license_version') or '')
    licence = {'pdm': 'Public Domain Mark 1.0', 'cc0': 'CC0 1.0'}.get(code) or (f'CC {code.upper()} {version}'.strip()
                                                                               if code else '')
    return Candidate(
        source='openverse', key=url, title=title, page_url=item.get('foreign_landing_url') or url,
        file_url=url, fetch_url=url, width=int(item.get('width') or 0), height=int(item.get('height') or 0),
        mime=archive_mime(item.get('filetype')), licence=licence,
        licence_link=item.get('license_url') or '', author=clean_text(item.get('creator')),
        credit=clean_text(item.get('attribution') or ''), date=str(year or ''), year=year,
        description=clean_text(item.get('description') or ''), tags=tags,
        extra={'provider': item.get('provider') or '', 'source': item.get('source') or '',
               'openverse_id': item.get('id') or ''})


def commons_copy(candidate: Candidate) -> tuple[str, str] | None:
    """For an Openverse result that is a Wikimedia Commons file: ('pageids', id) or ('titles', 'File:...'), so it
    is looked up on Commons itself (Openverse's licence field and its older copy are never trusted). Else None."""
    if candidate.source != 'openverse':
        return None
    provider = f'{candidate.extra.get("provider", "")} {candidate.extra.get("source", "")}'.casefold()
    if 'wikimedia' not in provider and 'upload.wikimedia.org' not in candidate.file_url \
            and 'wikimedia.org' not in candidate.page_url:
        return None
    found = re.search(r'[?&]curid=(\d+)', candidate.page_url)
    if found:
        return 'pageids', found.group(1)
    name = urllib.parse.unquote(candidate.file_url.rsplit('/', 1)[-1]).replace('_', ' ')
    if '/thumb/' in candidate.file_url:
        name = urllib.parse.unquote(candidate.file_url.split('/thumb/', 1)[1].split('/')[2]).replace('_', ' ')
    return ('titles', f'File:{name}') if name else ('titles', '')



# ----- open-access museums, NASA, the Smithsonian and the Internet Archive -------------------------------------

def _texts(*parts, limit: int = 600) -> str:
    """Several fields (lists are joined) as one clean text for a candidate's description."""
    out = []
    for part in parts:
        if isinstance(part, (list, tuple)):
            part = ', '.join(str(item) for item in part if isinstance(item, (str, int)) and str(item).strip())
        text = clean_text(part)
        if text:
            out.append(text)
    return ' | '.join(out)[:limit]


def _number(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _listed(value) -> list[str]:
    values = value if isinstance(value, (list, tuple)) else [value]
    return [clean_text(item) for item in values if isinstance(item, (str, int)) and clean_text(item)]


class MetSource(Source):
    """The Metropolitan Museum of Art's open-access collection. A search only gives object numbers, so the first
    few objects are read one by one (stored answers make a second video free). Only an object the museum itself
    marks public domain is used: its pictures are CC0."""
    name = 'met'

    def __init__(self, http: Polite, objects: int = MUSEUM_OBJECTS):
        super().__init__(http)
        self.objects = objects

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        count = max(1, min(limit, self.objects))
        data = self.http.json(MET_SEARCH, {'q': query, 'hasImages': 'true', 'limit': str(count), 'offset': '0'})
        out = []
        for number in (data.get('objectIDs') or [])[:count]:
            try:
                item = self.http.json(MET_OBJECT.format(id=_number(number)))
            except (RateLimited, Budget):
                raise
            except (OSError, ValueError):
                continue   # One object that cannot be read (the Met answers 404 for a few) does not stop the rest.
            found = met_candidate(item)
            if found:
                out.append(found)
        return out


def met_candidate(item: dict) -> Candidate | None:
    if not isinstance(item, dict) or not item.get('objectID'):
        return None
    image = str(item.get('primaryImage') or '')
    page = str(item.get('objectURL') or f'https://www.metmuseum.org/art/collection/search/{item["objectID"]}')
    rights = clean_text(item.get('rightsAndReproduction'))
    refused = ''
    if item.get('isPublicDomain') is not True:
        refused = 'not public domain at the Met'
    elif rights:
        refused = f'the Met names rights on it ({rights[:60]})'
    elif not image:
        return None
    end, begin = _number(item.get('objectEndDate')), _number(item.get('objectBeginDate'))
    year = (end or begin) if (end or begin) else None
    tags = [clean_text(tag.get('term')) for tag in item.get('tags') or [] if isinstance(tag, dict) and tag.get('term')]
    return Candidate(
        source='met', key=image or page, title=clean_text(item.get('title')) or clean_text(item.get('objectName')),
        page_url=page, file_url=image, fetch_url=image, mime='image/jpeg' if image else '',
        licence=CC0 if not refused else '', licence_link=licence_url(CC0) if not refused else '',
        author=clean_text(item.get('artistDisplayName')) or clean_text(item.get('culture')),
        credit=_texts(item.get('creditLine'), 'The Metropolitan Museum of Art'),
        date=clean_text(item.get('objectDate')), year=year,
        description=_texts(item.get('objectName'), item.get('culture'), item.get('period'), item.get('dynasty'),
                           item.get('medium'), item.get('classification'), item.get('country'), item.get('region'),
                           item.get('city'), item.get('artistDisplayName')),
        categories=_listed([item.get('department'), item.get('classification')]), tags=tags,
        extra={'object_id': item['objectID'], 'refused': refused, 'basis': 'Met Open Access (public domain)'})


AIC_FIELDS = ('id,title,image_id,artist_display,artist_title,date_display,date_start,date_end,is_public_domain,'
              'credit_line,copyright_notice,thumbnail,classification_title,artwork_type_title,subject_titles,'
              'term_titles,place_of_origin,medium_display,api_link')


class AicSource(Source):
    """The Art Institute of Chicago: one search request returns everything, asked for public-domain works only
    (their pictures are CC0). Pictures come from its IIIF server at AIC_WIDTH."""
    name = 'aic'

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        data = self.http.json(AIC_SEARCH, {'q': query, 'query[term][is_public_domain]': 'true',
                                           'limit': str(max(1, min(limit, 8))), 'fields': AIC_FIELDS})
        return [found for found in (aic_candidate(item) for item in data.get('data') or []) if found]


def aic_candidate(item: dict) -> Candidate | None:
    if not isinstance(item, dict) or not item.get('id') or not item.get('image_id'):
        return None
    image, thumb = str(item['image_id']), item.get('thumbnail') if isinstance(item.get('thumbnail'), dict) else {}
    width, height = _number(thumb.get('width')), _number(thumb.get('height'))
    wide = min(AIC_WIDTH, width) if width else 843   # Never wider than the original: IIIF does not enlarge.
    notice = clean_text(item.get('copyright_notice'))
    refused = ''
    if item.get('is_public_domain') is not True:
        refused = 'not public domain at the Art Institute of Chicago'
    elif notice:
        refused = f'a copyright notice ({notice[:60]})'
    fetch = AIC_IMAGE.format(id=urllib.parse.quote(image), width=wide)
    end = item.get('date_end') if isinstance(item.get('date_end'), int) else item.get('date_start')
    return Candidate(
        source='aic', key=f'https://www.artic.edu/iiif/2/{image}', title=clean_text(item.get('title')),
        page_url=AIC_PAGE.format(id=item['id']), file_url=fetch, fetch_url=fetch,
        width=wide if width and height else 0, height=round(height * wide / width) if width and height else 0,
        mime='image/jpeg', licence=CC0 if not refused else '', licence_link=licence_url(CC0) if not refused else '',
        author=clean_text(item.get('artist_title')) or clean_text(item.get('artist_display')),
        credit=_texts(item.get('credit_line'), 'Art Institute of Chicago'),
        date=clean_text(item.get('date_display')), year=end if isinstance(end, int) else None,
        description=_texts(thumb.get('alt_text'), item.get('artist_display'), item.get('medium_display'),
                           item.get('place_of_origin'), item.get('classification_title'),
                           item.get('artwork_type_title')),
        categories=_listed(item.get('subject_titles') or [])[:30], tags=_listed(item.get('term_titles') or [])[:30],
        extra={'object_id': item['id'], 'refused': refused, 'basis': 'Art Institute of Chicago (public domain)'})


# NASA's own pictures are works of the U.S. government (public domain). Its library also holds pictures of its
# partners and contractors: a picture is used only when its credit names NASA and its own centres and nobody
# else, it carries no copyright notice, and it is a photograph (not an artist's concept).
NASA_OWN = re.compile(r"(?:nasa|national aeronautics and space administration|(?:image|photo|picture) credits?|credits?|"
                      r"headquarters|hq|gsfc|goddard(?: space flight center)?|jsc|johnson(?: space center)?|ksc|"
                      r"kennedy(?: space center)?|msfc|marshall(?: space flight center)?|arc|ames(?: research center)?|"
                      r"larc|langley(?: research center)?|grc|glenn(?: research center)?|afrc|"
                      r"armstrong(?: flight research center)?|dfrc|dryden|ssc|stennis(?: space center)?|wff|wallops)", re.I)
NASA_THIRD = re.compile(r"\b(?:esa|eso|jaxa|csa|cnes|dlr|isro|asi|roscosmos|spacex|boeing|lockheed|northrop|"
                        r"blue origin|ula|caltech|jpl|stsci|aura|jhuapl|apl|swri|msss|cxc|sao|noirlab|noao|univ\w*|"
                        r"institut\w*|college|observator\w*|team|collaboration|consortium|et al|acknowledg\w*|"
                        r"inc|corp\w*|llc|ltd|gmbh)\b", re.I)
NASA_NOTICE = re.compile(r"©|\(c\)\s*\d{4}|\bcopyright\w*|all rights reserved|(?:used|reproduced) (?:with|by) permission|"
                         r"\bcourtesy\b|\blicen[cs]ed (?:under|by|to)\b|creative commons|\bcc[ -]by\b", re.I)
NASA_DRAWN = re.compile(r"artist(?:'s|’s|s)?[- ](?:concept\w*|impression|rendering|illustration|view|depiction)|"
                        r"\billustrat(?:ion|ed)\b|\banimation\b|\brendering\b|conceptual (?:image|art)|concept art|"
                        r"computer[- ]generated|\binfographic\b|\bmission patch\b|\bcrew patch\b", re.I)
NASA_CREDIT = re.compile(r"(?:image|photo|picture|video)?\s*credits?\s*:\s*([^\n.]{2,160})", re.I)
NASA_NAME = re.compile(r"[A-Z][\w.'’-]*(?: [A-Z][\w.'’-]*){1,2}")
# "NASA/ESA", "NASA, ESA and the Hubble team", "NASA and JAXA" anywhere in the title or text: a joint picture.
NASA_JOINT = re.compile(r"\bnasa\s*(?:/|,|&|\band\b)\s*([^\s/,;&.]+(?: [^\s/,;&.]+)?)", re.I)


def nasa_refusal(data: dict) -> str:
    """Why a NASA library picture is not used ('' when it is NASA's own photograph)."""
    title, text = clean_text(data.get('title')), clean_text(data.get('description'))
    photographer, second = clean_text(data.get('photographer')), clean_text(data.get('secondary_creator'))
    words = ' '.join(_listed(data.get('keywords') or []))
    if str(data.get('center') or '').strip().upper() == 'JPL':
        return 'credited to JPL-Caltech (not a work of the U.S. government)'
    notice = NASA_NOTICE.search(f'{title} {text} {photographer} {second}')
    if notice:
        return f'a copyright notice ("{notice.group(0)}")'
    drawn = NASA_DRAWN.search(f'{title} {text[:600]} {words}')
    if drawn:
        return f'an illustration, not a photograph ("{drawn.group(0)}")'
    for joint in NASA_JOINT.finditer(f'{title} {text}'):
        if NASA_THIRD.search(joint.group(1)):
            return f'a joint picture with a third party ({joint.group(1)[:40]})'
    for credit in [photographer, second, *NASA_CREDIT.findall(text)]:
        credit = credit.strip()
        if not credit:
            continue
        staff = bool(re.match(r'nasa\b', credit, re.I))
        for part in re.split(r'[/,;&:|()]|\band\b', credit):
            part = part.strip(' .-')
            if not part or NASA_OWN.fullmatch(part) or (re.match(r'nasa\b', part, re.I) and not NASA_THIRD.search(part)):
                continue
            if staff and NASA_NAME.fullmatch(part) and not NASA_THIRD.search(part):
                continue   # "NASA/Bill Ingalls": NASA's own photographer.
            return f'credited to a third party ({part[:40]})'
    return ''


def nasa_link(links) -> tuple[str, int, int, str]:
    """(the picture to download, its width, its height, the original's address) from a NASA item's links: the
    largest rendition of at most 2600 pixels that is big enough, else the smallest big one, else the original."""
    sized, original = [], ''
    for link in links or []:
        if not isinstance(link, dict) or link.get('render') != 'image':
            continue
        href = str(link.get('href') or '')
        if not href.casefold().split('?')[0].endswith(('.jpg', '.jpeg', '.png')):
            continue
        if link.get('rel') == 'canonical':
            original = href
        width, height = _number(link.get('width')), _number(link.get('height'))
        if width and height:
            sized.append((width * height, width, height, href))
    big = [row for row in sized if min(row[1], row[2]) >= MIN_SHORT_SIDE]
    fine = [row for row in big if max(row[1], row[2]) <= 2600]
    if fine or big:
        _, width, height, href = max(fine) if fine else min(big)
        return href, width, height, original or href
    return (original, 0, 0, original) if original and not sized else ('', 0, 0, original)


class NasaSource(Source):
    """The NASA Image and Video Library (keyless). See nasa_refusal for what is left out."""
    name = 'nasa'

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        data = self.http.json(NASA_SEARCH, {'q': query, 'media_type': 'image', 'page_size': str(max(1, min(limit, 12)))})
        items = (data.get('collection') or {}).get('items') or []
        return [found for found in (nasa_candidate(item) for item in items) if found]


def nasa_candidate(item: dict) -> Candidate | None:
    rows = item.get('data') if isinstance(item, dict) else None
    data = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    if not data.get('nasa_id') or data.get('media_type') != 'image':
        return None
    fetch, width, height, original = nasa_link(item.get('links'))
    if not fetch:
        return None
    centre = clean_text(data.get('center'))
    return Candidate(
        source='nasa', key=original or fetch, title=clean_text(data.get('title')),
        page_url=NASA_PAGE.format(id=urllib.parse.quote(str(data['nasa_id']))), file_url=original or fetch,
        fetch_url=fetch, width=width, height=height,
        mime='image/png' if fetch.casefold().endswith('.png') else 'image/jpeg', licence=PUBLIC_DOMAIN,
        author='NASA' + (f'/{centre}' if centre and centre.upper() != 'HQ' else ''),
        credit=clean_text(data.get('photographer')) or 'NASA',
        date=clean_text(data.get('date_created'))[:10], year=year_of(str(data.get('date_created') or '')[:10]),
        description=_texts(clean_text(data.get('description'))[:500], data.get('location')),
        tags=_listed(data.get('keywords') or [])[:30],
        extra={'nasa_id': data['nasa_id'], 'refused': nasa_refusal(data),
               'basis': 'NASA (a work of the U.S. government)'})


def smithsonian_key() -> str:
    """The api.data.gov key for Smithsonian Open Access from the environment, or '' (then it is not asked)."""
    return os.environ.get(SMITHSONIAN_KEY, '').strip()


class SmithsonianSource(Source):
    """Smithsonian Open Access (api.si.edu), used only with a key. The key goes in the X-Api-Key header, so it is
    never part of an address, a stored answer, a report or a log line. Only CC0 records with CC0 pictures."""
    name = 'smithsonian'

    def __init__(self, http: Polite, key: str):
        super().__init__(http)
        self._key = str(key or '').strip()

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        if not self._key:
            return []
        data = self.http.json(SMITHSONIAN_SEARCH, {'q': f'{query} AND online_media_type:Images',
                                                   'rows': str(max(1, min(limit, 10)))},
                              headers={'X-Api-Key': self._key})
        rows = (data.get('response') or {}).get('rows') or []
        return [found for found in (smithsonian_candidate(row) for row in rows) if found]


def smithsonian_candidate(row: dict) -> Candidate | None:
    content = row.get('content') if isinstance(row, dict) and isinstance(row.get('content'), dict) else {}
    fixed = content.get('descriptiveNonRepeating') if isinstance(content.get('descriptiveNonRepeating'), dict) else {}
    free = content.get('freetext') if isinstance(content.get('freetext'), dict) else {}
    indexed = content.get('indexedStructured') if isinstance(content.get('indexedStructured'), dict) else {}
    online = fixed.get('online_media') if isinstance(fixed.get('online_media'), dict) else {}
    media = [entry for entry in online.get('media') or []
             if isinstance(entry, dict) and entry.get('type') == 'Images' and (entry.get('idsId') or entry.get('content'))]
    if not media:
        return None
    first = media[0]

    def said(name: str, *labels) -> list[str]:
        return [clean_text(entry.get('content')) for entry in free.get(name) or [] if isinstance(entry, dict)
                and (not labels or entry.get('label') in labels) and clean_text(entry.get('content'))]

    record = fixed.get('metadata_usage') if isinstance(fixed.get('metadata_usage'), dict) else {}
    usage = first.get('usage') if isinstance(first.get('usage'), dict) else {}
    refused = '' if record.get('access') == 'CC0' and usage.get('access') == 'CC0' else 'not CC0 at the Smithsonian'
    base = (f'https://ids.si.edu/ids/deliveryService?id={urllib.parse.quote(str(first["idsId"]))}'
            if first.get('idsId') else str(first.get('content')))
    width, height = _number(first.get('width')), _number(first.get('height'))
    longest = min(THUMB_WIDTH, max(width, height)) if width and height else THUMB_WIDTH
    scale = longest / max(width, height) if width and height else 0
    page = str(fixed.get('record_link') or fixed.get('guid') or '')
    date = (said('date') or [''])[0]
    unit = clean_text(fixed.get('data_source')) or 'Smithsonian Institution'
    title = row.get('title') or (fixed.get('title') or {}).get('content') if isinstance(fixed.get('title'), dict) else row.get('title')
    return Candidate(
        source='smithsonian', key=base, title=clean_text(title), page_url=page or base, file_url=base,
        fetch_url=f'{base}&max={longest}', width=round(width * scale), height=round(height * scale), mime='image/jpeg',
        licence=CC0 if not refused else '', licence_link=licence_url(CC0) if not refused else '',
        author=(said('name') or [unit])[0], credit=_texts((said('creditLine') or [''])[0], unit),
        date=date, year=year_of(date),
        description=_texts(first.get('altTextAccessibility'),
                           (said('notes', 'Summary', 'Physical Description') or [''])[0][:300],
                           said('objectType'), said('place')),
        categories=_listed(indexed.get('object_type') or []) + _listed(indexed.get('topic') or []),
        tags=_listed(indexed.get('place') or []),
        extra={'object_id': row.get('id'), 'refused': refused, 'basis': 'Smithsonian Open Access (CC0)'})


IA_FIELDS = ('identifier', 'title', 'licenseurl', 'date', 'year', 'creator', 'mediatype', 'publisher', 'subject',
             'possible-copyright-status', 'collection', 'language', 'description', 'rights')
# Scans the Internet Archive lends as a library: in copyright, whatever date their record claims (a 1976 novel
# is catalogued as "1912" there).
IA_LENDING = {'inlibrary', 'printdisabled', 'internetarchivebooks', 'lendinglibrary', 'browserlending'}
IA_COMMUNITY = re.compile(r'(?:opensource|community)', re.I)   # Anyone's uploads: nobody reviewed the licence claim.
IA_LIBRARIES = {'americana', 'library_of_congress'}             # Books scanned by American libraries.
IA_FREE_STATUS = re.compile(r"not[_ ]in[_ ]copyright|public domain|unaware of any copyright restrictions|"
                            r"no known (?:copyright )?restrictions", re.I)
IA_NEWSPAPERS = re.compile(r'newspaper|chroniclingamerica|gazette', re.I)


def licence_from_url(url: str) -> str:
    """The licence a creativecommons.org address names, when it is one the gate allows, else ''."""
    low = str(url or '').casefold()
    if 'creativecommons.org/publicdomain/mark' in low:
        return PDM
    if 'creativecommons.org/publicdomain/zero' in low:
        return CC0
    found = re.search(r'creativecommons\.org/licenses/(by(?:-sa)?)/(\d\.\d)', low)
    return f'CC {found.group(1).upper()} {found.group(2)}' if found else ''


def ia_licence(doc: dict) -> tuple[str, str, str, str]:
    """(licence, its link, why it is public domain, why it is refused) for an Internet Archive record. Free means:
    a PD / CC0 / CC BY / CC BY-SA licence address (for an unreviewed upload only when the item is also old enough
    to be public domain in the United States), or a book or paper published before 1930 that an American library
    scanned and whose record says it is free of copyright. Everything else is refused."""
    collections = {name.casefold() for name in _listed(doc.get('collection') or [])}
    year = _number(doc.get('year')) or year_of(str(doc.get('date') or '')) or None
    old = year is not None and year <= min(1929, time.gmtime().tm_year - 96)
    if collections & IA_LENDING:
        return '', '', '', 'a lending-library scan (in copyright, whatever its date says)'
    link = clean_text(doc.get('licenseurl'))
    if link:
        name = licence_from_url(link)
        if not name:
            return '', link, '', f'licence not on the allowed list ({link[:70]})'
        if any(IA_COMMUNITY.match(collection) for collection in collections) and not old:
            return '', link, '', 'an unreviewed upload: its licence claim alone is not trusted'
        return name, link, '', ''
    status = f'{clean_text(doc.get("possible-copyright-status"))} {clean_text(doc.get("rights"))}'.strip()
    if (doc.get('mediatype') == 'texts' and old and collections & IA_LIBRARIES and IA_FREE_STATUS.search(status)
            and not _NOT_ALLOWED.search(status)):
        return PUBLIC_DOMAIN, '', f'published in {year}, before 1930 ({status[:90]})', ''
    return '', '', '', 'not clearly public domain (no free licence, and not a pre-1930 American library scan)'


def ia_candidate(doc: dict) -> Candidate | None:
    if not isinstance(doc, dict) or not doc.get('identifier') or doc.get('mediatype') not in ('texts', 'image'):
        return None
    identifier = str(doc['identifier'])
    texts = doc['mediatype'] == 'texts'
    licence, link, basis, refused = ia_licence(doc)
    title = clean_text(doc.get('title'))
    collections = _listed(doc.get('collection') or [])
    paper = texts and bool(IA_NEWSPAPERS.search(' '.join(collections)) or KIND_WORDS['newspaper'].search(title))
    year = _number(doc.get('year')) or year_of(str(doc.get('date') or '')) or None
    # A scanned book or paper is shown by its title page; a picture item's file is found in resolve.
    fetch = IA_FILE.format(id=urllib.parse.quote(identifier), name='page/title_w1200.jpg') if texts else ''
    page = IA_PAGE.format(id=urllib.parse.quote(identifier))
    return Candidate(
        source='ia', key=page, title=title, page_url=page, file_url=fetch or page, fetch_url=fetch,
        mime='image/jpeg' if texts else '', licence=licence, licence_link=link,
        author=', '.join(_listed(doc.get('creator') or [])[:3]), credit=_texts(doc.get('publisher'), 'Internet Archive'),
        date=str(year or ''), year=year,
        description=_texts(_listed(doc.get('description') or [])[:1], doc.get('publisher')),
        categories=_listed(doc.get('subject') or [])[:30],
        tags=[name for name in collections if not name.startswith('fav-')][:10], resolved=texts,
        extra={'identifier': identifier, 'refused': refused, 'basis': basis,
               **({'kind': 'newspaper' if paper else 'document'} if texts else {})})


class InternetArchiveSource(Source):
    """The Internet Archive (advancedsearch, then an item's metadata for a picture item's file). Conservative:
    see ia_licence. Old books and newspapers are documents: a line gets one only when it is about one."""
    name = 'ia'

    def __init__(self, http: Polite, media=('texts', 'image')):
        super().__init__(http)
        self.media = tuple(media)

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        words = ' '.join(re.sub(r'[^\w\s-]', ' ', str(query or '')).split())
        if not words:
            return []
        fields = [('q', f'({words}) AND mediatype:({" OR ".join(self.media)})'), *(('fl[]', name) for name in IA_FIELDS),
                  ('rows', str(max(1, min(limit, 10)))), ('output', 'json')]
        data = self.http.json(IA_SEARCH + '?' + urllib.parse.urlencode(fields))
        docs = (data.get('response') or {}).get('docs') or []
        return [found for found in (ia_candidate(doc) for doc in docs) if found]

    def resolve(self, candidate: Candidate) -> Candidate:
        """A picture item: its largest original JPEG or PNG, and its licence as the item's own record has it."""
        if candidate.resolved:
            return candidate
        data = self.http.json(IA_METADATA.format(id=urllib.parse.quote(str(candidate.extra.get('identifier') or ''))))
        best = None
        for entry in data.get('files') or []:
            name = str(entry.get('name') or '') if isinstance(entry, dict) else ''
            if (not name.casefold().endswith(('.jpg', '.jpeg', '.png')) or entry.get('source') != 'original'
                    or name.startswith('__') or '_thumb' in name.casefold()):
                continue
            size = _number(entry.get('size'))
            if 0 < size <= MAX_IMAGE_BYTES and (best is None or size > best[0]):
                best = (size, name, _number(entry.get('width')), _number(entry.get('height')))
        record = data.get('metadata') if isinstance(data.get('metadata'), dict) else {}
        licence, link, basis, refused = ia_licence({**record, 'mediatype': record.get('mediatype') or 'image'})
        if best is None:
            refused = refused or 'no picture file in the item'
        else:
            address = IA_FILE.format(id=urllib.parse.quote(str(candidate.extra['identifier'])),
                                     name=urllib.parse.quote(best[1]))
            candidate.fetch_url = candidate.file_url = address
            candidate.width, candidate.height = best[2], best[3]
            candidate.mime = 'image/png' if best[1].casefold().endswith('.png') else 'image/jpeg'
        candidate.licence, candidate.licence_link = licence, link
        candidate.extra.update(refused=refused, basis=basis)
        candidate.resolved = True
        return candidate


def default_sources(http: Polite, width: int = THUMB_WIDTH, cache_dir: Path | None = None) -> list:
    """Every archive this module knows; which of them a line asks is decided by its topic kind (ROUTES).
    The Smithsonian is in the list only when its key is in the environment, and Pixabay's photos (the last fill,
    never searched for a line by name: see ArchiveFinder.fill) only with the app's Pixabay key."""
    sources = [CommonsSource(http, width), LocSource(http), OpenverseSource(http), MetSource(http), AicSource(http),
               NasaSource(http), InternetArchiveSource(http)]
    key = smithsonian_key()
    if key:
        sources.append(SmithsonianSource(http, key))
    stock = pixabay_key()
    if stock:
        sources.append(PixabayPhotos(http, stock, Path(cache_dir) / 'pixabay' if cache_dir else None))
    return sources


# ----- what kind of topic, and which archives it asks ---------------------------------------------------------

TOPIC_KINDS = ('story', 'space', 'art', 'history', 'nature', 'general')
SPACE_WORDS = re.compile(
    r"\b(?:outer space|space (?:travel|station|flight|race|shuttle|probe|telescope|mission)s?|spaceflight|nasa|planets?|"
    r"mars|moon|lunar|galax\w+|black holes?|astronauts?|cosmonauts?|rockets?|telescopes?|apollo|solar system|"
    r"asteroids?|comets?|cosmos|universe|nebulae?|saturn|jupiter|venus|neptune|uranus|pluto|spacecraft|"
    r"satellites?|milky way|supernova\w*|exoplanets?|astronom\w+|hubble|voyager|sunspots?|eclipses?)\b", re.I)
ART_WORDS = re.compile(
    r"\b(?:paintings?|painters?|sculptures?|sculptors?|art museums?|art history|renaissance|impressionis\w+|"
    r"masterpieces?|van gogh|monet|rembrandt|da vinci|michelangelo|baroque|fresco\w*|engravings?|woodblock)\b", re.I)
HISTORY_WORDS = re.compile(
    r"\b(?:ancient|egypt\w*|pharaohs?|pyramids?|romans?|rome|greeks?|greece|medieval|middle ages|empires?|dynast\w+|"
    r"civili[sz]ations?|archaeolog\w+|vikings?|samurai|aztecs?|maya|mayans?|incas?|mesopotamia\w*|babylon\w*|"
    r"persian?s?|centur(?:y|ies)|histor(?:y|ical|ic)|revolution\w*|emperors?|knights?|crusade\w*|world war|"
    r"civil war|victorian|ottomans?|byzantin\w*|mongols?|napoleon\w*|antiquit\w+)\b", re.I)
NATURE_WORDS = re.compile(
    r"\b(?:animals?|wildlife|birds?|insects?|oceans?|deep sea|rainforests?|jungles?|volcano\w*|mammals?|reptiles?|"
    r"whales?|sharks?|dinosaurs?|fossils?|glaciers?|coral|octopus\w*|wolves|wolf|bears?|spiders?|snakes?)\b", re.I)
# The archives a kind of topic asks, in order (a line stops asking once enough pictures name it). A story (true
# crime, a mystery, people, places, events) asks Commons, then the Library of Congress for American stories,
# Openverse for places, and the Internet Archive for an old paper or book; space asks NASA first; art and ancient
# or historical objects ask the museums; nothing asks an archive that cannot hold its pictures.
ROUTES = {
    'story': ('commons', 'loc', 'openverse', 'ia', 'nasa'),
    'space': ('nasa', 'commons', 'smithsonian'),
    'art': ('met', 'aic', 'smithsonian', 'commons'),
    'history': ('commons', 'met', 'aic', 'smithsonian', 'loc', 'ia', 'openverse'),
    'nature': ('commons', 'openverse', 'smithsonian'),
    'general': ('commons', 'openverse', 'nasa'),
}
KNOWN_SOURCES = {name for names in ROUTES.values() for name in names}


def is_story(plan: dict) -> bool:
    """A plan about one real story (a case, an event, people): its pictures must be about that story and of its
    time. Anything else is a topic (how black holes form): its pictures must show what the line says."""
    return bool(plan.get('wiki_title') or plan.get('people') or str(plan.get('era') or '').strip()
                or plan.get('resolution') or str(plan.get('genre') or '').casefold() == 'fear')


def topic_kind(plan: dict) -> str:
    """'story', 'space', 'art', 'history', 'nature' or 'general': plan['kind'] when given, else read from the
    plan's own words (niche, topic, title, subject, keyword)."""
    given = str(plan.get('kind') or '').casefold()
    if given in TOPIC_KINDS:
        return given
    if str(plan.get('genre') or '').casefold() == 'fear':
        # A scary story is always a story (a niche named "history mysteries" or a ghost on the moon does not send
        # it to the museums first); its lines that name space still ask NASA (_wanted).
        return 'story'
    text = ' '.join(str(plan.get(key) or '') for key in ('niche', 'topic', 'title', 'subject', 'keyword', 'wiki_title'))
    for kind, words in (('space', SPACE_WORDS), ('art', ART_WORDS), ('history', HISTORY_WORDS), ('nature', NATURE_WORDS)):
        if words.search(text):
            return kind
    return 'story' if is_story(plan) else 'general'


# ----- lines -------------------------------------------------------------------------------------------------

def story_years(plan: dict) -> list[int]:
    return sorted(set(years_in(plan.get('era') or '') or years_in(plan.get('topic') or '')))


def plan_people(plan: dict) -> list[dict]:
    """The plan's people as dicts with a name (a plain string is a name), others dropped."""
    out = []
    for person in plan.get('people') or []:
        if isinstance(person, str):
            person = {'name': person}
        if not isinstance(person, dict) or not str(person.get('name') or '').strip():
            continue
        name = str(person['name']).strip()
        out.append({**person, 'name': name, 'tokens': [word for word in WORD.findall(name.casefold()) if len(word) > 1]})
    # Three people of one story are called Barrow, four are called Borden: there a surname alone is nobody's (cast.py).
    known = cast_of(tuple((person['name'], str(person.get('role') or ''), bool(person.get('group'))) for person in out)).by_name
    for person in out:
        if row := known.get(person['name']):
            person.update(shared=row['shared'], calls=[word for word in {row['first'], row['nick']} if word], by=list(row['called']), key=row['key'],
                          forms=row['forms'], twins=row['twins'], beside=row['beside'])
    return out


@functools.lru_cache(maxsize=64)
def cast_of(people: tuple) -> cast.Cast:
    return cast.Cast([{'name': name, 'role': role, 'group': group} for name, role, group in people])


def story_cast(plan: dict) -> cast.Cast:
    """Who is who in this story: by surname, by first name and by "he", "she" and "they"."""
    return cast_of(tuple((person['name'], str(person.get('role') or ''), bool(person.get('group'))) for person in plan_people(plan)))


def taken_lately(candidate: Candidate) -> bool:
    """Commons knows the digital camera it was taken with: no picture of anybody who died before there were any. The stone where Bonnie and
    Clyde died, "Bonnie and clyde.JPG", was held for a photo of the two."""
    return any(category.casefold().startswith('taken with ') for category in candidate.categories)


def calls_him(person: dict, words: str, names) -> bool:
    """One of these first names of his is said, and not as the middle of somebody else's name."""
    own = (*(person.get('tokens') or ()), *(person.get('forms') or ()))
    return any(cast.says(words, name, person.get('twins') or (), person.get('beside') or (), own) for name in names or ())


TITLE_BEFORE = r"(?:(?:dr|mr|mrs|miss|ms|sir|capt(?:ain)?|col(?:onel)?|prof(?:essor)?|rev|portrait of|photo(?:graph)? of|mug ?shot of|the)\.?\s+)*"


def by_initials(person: dict, title: str, alone: bool = False) -> bool:
    """A person known by initials is named in this title, as such or in full: "H H Holmes", "Dr. Henry Howard Holmes"; not Burton Holmes or Sherlock
    Holmes. alone: nothing else is in the title but what stands in brackets. Such a name was one word to the search: H. H. Holmes, whose
    story it was, had no portrait, no face at his name and no name on the screen (30 December 2026)."""
    words = re.findall(r"[^\W\d_]+", str(person.get('name') or ''))
    if len(words) < 2 or len(words[-1]) < 3 or any(len(word) > 1 for word in words[:-1]):
        return False
    name = r'[\W_]*'.join(rf"{re.escape(word.upper())}(?:[^\W\d_]*[a-z])?" for word in words[:-1]) + rf"[\W_]*(?i:{re.escape(words[-1])})"
    if alone:
        return bool(re.fullmatch(rf"(?i:{TITLE_BEFORE}){name}(?:\s*\([^)]*\)|[\s,]*\d[\d\s-]*)*", title.strip()))
    return bool(re.search(rf"(?<![^\W_]){name}(?![^\W_])", title))


def says_his_name(person: dict, words: str) -> bool:
    """A person who shares his surname is named only with his first name beside it."""
    return not person.get('shared') or calls_him(person, words, (*(person.get('calls') or ()), *(person.get('forms') or ())))


def deceased(person: dict) -> bool:
    """A person of the story who is dead or whom the story is about (a victim or the subject of a case): never on
    a thumbnail under horror text, never under a jump-scare accent."""
    return (str(person.get('role') or '').casefold() in ('victim', 'subject')
            or str(person.get('living') or '').casefold() == 'no')


def topic_words(plan: dict) -> set[str]:
    """The story's own name words ("dyatlov"): a picture that names none of these, nor a person or place of the
    line, is not about this story."""
    text = ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'subject'))
    words = {stem(word) for word in WORD.findall(text.casefold())}
    return {word for word in words if word not in STOP and word not in VAGUE and word not in GENERIC_TOPIC and len(word) > 2}


GENERIC_TOPIC = {'incident', 'pas', 'pass', 'murder', 'case', 'disappearance', 'mystery', 'affair', 'killing', 'death',
                 'deaths', 'tragedy', 'disaster', 'massacre', 'the', 'story', 'unsolved', 'killings', 'kidnapping'}


@dataclass
class Line:
    index: int
    say: str
    picture: str
    people: list                # [{'name', 'role', 'living', 'tokens'}] of the plan's people the line names.
    places: list                # Capitalised place words of the line ("ivdel", "vizhay", "kholat syakhl").
    nouns: list                 # Key nouns (stemmed).
    years: list
    era: str                    # 'event' (needs the story's era), 'place' (prefers it), 'present' (any date).
    wants: set                  # Kinds beyond 'photo' this line can show: 'map', 'document', 'newspaper', 'portrait'.
    clip_text: str
    where: str = ''             # Where the line's scene is set, when the script says so (a scene's own place).
    about: list = field(default_factory=list)   # The names of the story's people it is about, also by "he", "she" and "they" (cast.about).

    def terms(self) -> list[str]:
        return [*(person['name'].casefold() for person in self.people), *self.places, *self.nouns]


def read_line(index: int, entry, plan: dict) -> Line:
    if isinstance(entry, dict):
        say, picture = str(entry.get('line') or entry.get('say') or ''), str(entry.get('picture') or '')
    else:
        say, picture = str(entry or ''), ''
    where = clean_text(entry.get('where'))[:120] if isinstance(entry, dict) and isinstance(entry.get('where'), str) else ''
    both = f'{say} {picture}'
    folded = plain(both)
    people = []
    by_first = {name: word for text in (picture, say) for _, name, word in story_cast(plan).named(text)}   # "Clyde slows down", "over Bonnie's leg".
    for person in plan_people(plan):
        name, tokens = person['name'], person['tokens']
        if not tokens:
            continue
        called = not re.search(rf"\b{re.escape(tokens[-1])}", folded) or bool(person.get('shared')) and by_first.get(name) in (person.get('by') or ())
        if not called and not says_his_name(person, folded):
            continue   # "Barrow", in a story with three of them.
        short = short_name(tokens[-1], say) or (by_first.get(name, '') if by_first.get(name) != tokens[-1] else '')
        if called and not short:   # "a sergeant they call Rip" is Harold Ripslinger.
            continue
        # "the Dyatlov group" names the story, not Igor Dyatlov: a surname that is the story's own name counts
        # only with the first name.
        if stem(tokens[-1]) in topic_words(plan) and not all(re.search(rf"\b{re.escape(token[:4])}", folded)
                                                             for token in tokens[:-1]):
            continue
        people.append({'name': name, 'role': person.get('role') or '', 'living': person.get('living') or 'unknown',
                       'tokens': tokens, **{key: person[key] for key in ('shared', 'calls', 'by', 'forms', 'twins', 'beside') if person.get(key)}, **({'called': short} if called else {})})
    named = {token for person in people for token in [*person['tokens'], *([person['called']] if person.get('called') else [])]}   # "Rip" is no place.
    topic = topic_words(plan)
    places = []
    for sentence in re.split(r'(?<=[.!?])\s+', both):
        words = re.findall(r"[A-ZА-ЯЁ][\w'-]+(?: [A-ZА-ЯЁ][\w'-]+)*", sentence)
        for phrase in words:
            low = phrase.casefold()
            first = sentence.strip().startswith(phrase)
            if first and low in STOP:
                continue
            if first and ' ' not in phrase and not mentioned_elsewhere(phrase, both, plan):
                continue   # "Footprints led away...": a capital only because it starts the sentence.
            bare = lambda part: re.sub(r"['\u2019]s$", '', part)   # noqa: E731  "Rip's plane", "That's Hatton": six sentences were searched for a place called "Rip'S".
            parts = [part for part in low.split() if part not in STOP and bare(part) not in STOP and stem(part) not in topic and part not in named
                     and bare(part) not in named and not MONTH.fullmatch(part) and not WEEKDAY.fullmatch(part) and part not in COUNTRIES]
            if parts and not (first and len(parts) == 1 and parts[0] in COMMON_START):
                places.append(' '.join(parts))
    places = list(dict.fromkeys(places))
    place_words = {word for place in places for word in place.split()}
    nouns = []
    for word in WORD.findall(both.casefold()):
        base = stem(word)
        if (word in STOP or base in STOP or word in VAGUE or base in VAGUE or base in topic or word in named
                or word in place_words or len(base) < 3 or MONTH.fullmatch(word) or word in COUNTRIES
                or WEEKDAY.fullmatch(word) or CONTRACTION.fullmatch(word) or NO_NOUN.fullmatch(base)):
            continue   # "The rooms look like a hotel" found a deck with a "lookout".
        nouns.append(base)
    nouns = list(dict.fromkeys(nouns))
    wants = set()
    if MAP_LINE.search(both):
        wants.add('map')
    if DOCUMENT_LINE.search(both):
        wants.add('document')
    if NEWSPAPER_LINE.search(both):
        wants.add('newspaper')
    if people and (PORTRAIT_LINE.search(both) or re.search(r'\bportrait\b', picture, re.I)):
        wants.add('portrait')
    # A line that names no year has its scene's ("February 1959 to August 1960"): what was found years later is shown there,
    # and never in the scenes before it.
    years = years_in(both) or (years_in(str(entry.get('when') or '')) if isinstance(entry, dict) else [])
    era = 'present' if PRESENT_WORDS.search(both) else 'place' if (places or PLACE_NOUNS & set(nouns)) and not (
        set(nouns) - PLACE_NOUNS - DESCRIPTIVE) else 'event'
    clip_text = picture or say
    return Line(index=index, say=say, picture=picture, people=people, places=places, nouns=nouns, years=years,
                era=era, wants=wants, clip_text=clip_text, where=where)


def short_name(surname: str, say: str) -> str:
    """The line calls this person by a name cut from the surname ("Rip" for Ripslinger): a capitalised word of three letters
    or more that the surname begins with, and that is not simply an ordinary word at the start of a sentence. '' when it does not."""
    for match in re.finditer(r"(?<![\w'’-])([A-Z][a-z]{2,})(?:['’]s)?(?![\w'’-])", str(say or '')):
        word = match.group(1).casefold()
        if len(surname) >= len(word) + 3 and surname.startswith(word) and word not in STOP and word not in COMMON_START:
            return word
    return ''


def mentioned_elsewhere(word: str, text: str, plan: dict) -> bool:
    """True when a sentence's capitalised first word is a name: capitalised again mid-sentence, or in the plan's
    region, topic or people."""
    known = ' '.join(str(plan.get(key) or '') for key in ('region', 'topic', 'wiki_title', 'title'))
    known += ' ' + ' '.join(person['name'] for person in plan_people(plan))
    if re.search(rf'\b{re.escape(word)}\b', known):
        return True
    for sentence in re.split(r'(?<=[.!?])\s+', str(text or '').strip()):
        if word in re.findall(r"[\w'-]+", sentence)[1:]:
            return True
    return False


MONTH = re.compile(r"january|february|march|april|may|june|july|august|september|october|november|december", re.I)
# Not a place and not a thing to search for: "Saturday" gives a market, "there'd" gives nothing.
WEEKDAY = re.compile(r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?|christmas|eve|easter|hogmanay", re.I)
CONTRACTION = re.compile(r"\w+['’](?:d|ll|re|ve|t|m)", re.I)
COUNTRIES = {'soviet', 'union', 'russia', 'russian', 'ussr', 'america', 'american', 'england', 'english', 'britain',
             'british', 'united', 'states', 'mansi', 'ural', 'urals', 'northern', 'southern'}
COMMON_START = {'weeks', 'some', 'two', 'from', 'on', 'the', 'a', 'in', 'today', 'soviet', 'after', 'when'}
DESCRIPTIVE = {'bare', 'snowy', 'tall', 'old', 'small', 'edge', 'slope', 'name', 'top', 'side', 'beside', 'winter',
               'snow', 'covered', 'filled', 'deep', 'snow-filled', 'metre', 'meter', 'under', 'inhabited', 'settlement',
               'wilderness', 'remain', 'mean', 'call', 'known'}


def query_for(line: Line, plan: dict, native: str = '') -> list[str]:
    """Archive searches for a line, most specific first: a person's full name, a place, the story's name with the
    line's strongest noun (one the picture shows before one only the voice says), and the same in Russian when the
    story's name is known in Cyrillic (native: from the pool, russian_topic). The name as people write it
    (search_name) and one word: an archive finds only pages that hold EVERY word, so "flannan isl keeper lighthouse
    missing landed" found nothing on any site, and "Flannan Isles landing" does."""
    if not is_story(plan):
        return topic_queries(line, plan)
    topic = search_name(plan)
    # "Sarah" alone found churches and singers: a first name is asked for with the story's.
    queries = [person['name'] if ' ' in person['name'].strip() else f"{topic} {person['name']}" for person in line.people]
    queries += [place.title() for place in line.places]
    strong = [noun for noun in line.nouns if noun not in DESCRIPTIVE and noun not in PLACE_NOUNS - {'cedar', 'ravine'}]
    if strong:
        written = {stem(word): word for word in reversed(WORD.findall(f'{line.picture} {line.say}'.casefold()))}
        seen = {stem(word) for word in WORD.findall(line.picture.casefold())}
        noun = min(strong, key=lambda word: word not in seen)   # The first the picture shows, else the first said.
        queries.append(f'{topic} {written.get(noun, noun)}'.strip())
    if native:
        russian = next((RUSSIAN[noun][0] for noun in strong if noun in RUSSIAN), '')
        if russian:
            queries.append(f'{native} {russian}')
    return list(dict.fromkeys(query for query in queries if query.strip()))


def topic_queries(line: Line, plan: dict) -> list[str]:
    """Searches for a line of a topic video (not a story): a person or place the line names, the picture it asks
    for in a few concrete words (a short's own stock-search words), then the subject with the line's first
    telling word. A museum or NASA search wants plain nouns, not a sentence."""
    queries = [person['name'] for person in line.people] + [place.title() for place in line.places]
    wanted = [word for word in WORD.findall(line.picture.casefold()) if word not in STOP][:4]
    if len(wanted) >= 2:
        queries.append(' '.join(wanted))
    subject = ' '.join(WORD.findall(str(plan.get('subject') or plan.get('keyword') or '').casefold())[:3])
    telling = [word for word in WORD.findall(line.say.casefold())
               if stem(word) in line.nouns and stem(word) not in DESCRIPTIVE and word not in subject.split()]
    if subject and telling:
        queries.append(f'{subject} {telling[0]}')
    elif len(telling) >= 2 and not wanted:
        queries.append(' '.join(telling[:2]))
    return list(dict.fromkeys(query for query in queries if query.strip()))


def russian_topic(pool, topic: set[str]) -> str:
    """The story's name as Russian file pages write it ("Дятлов" for dyatlov), found in the pool, or ''."""
    counts: dict[str, int] = {}
    for candidate in pool:
        for word in re.findall(r'[а-яё]{4,}', f'{candidate.title} {candidate.description}'.casefold()):
            if any(transliterate(word).startswith(name[:5]) for name in topic):
                key = word[:6]
                counts[key] = counts.get(key, 0) + 1
    return max(counts, key=counts.get) if counts else ''


# ----- scoring -----------------------------------------------------------------------------------------------

DRAWN = re.compile(r"\b(?:illustrations?|illus|engrav(?:ing|ed)s?|woodcuts?|drawn (?:on|by|from)|halftone|lithographs?|sketch(?:es|ed)?)\b", re.I)
# Actors play the people of a true story: a photo of a play of 2009 was shown as the murdered man of 1892.
STAGED_CATEGORY = re.compile(r"\((?:\d{4} )?(?:play|film|movie|opera|musical|ballet|tv series|television series|miniseries)\)|\b(?:television (?:series|films?|programs?)|"
                             r"theat(?:re|er) productions?|stage productions?|film stills?|(?:film|movie) posters?|advertisements? for (?:theat(?:re|er)s|cinemas|films|movies)|re-?enact\w*|cosplay\w*|wax (?:figures?|museums?)|dioramas?)\b", re.I)
STAGED = re.compile(r"\b(?:re-?enact\w*|cosplay\w*|wax figures?|dioramas?|film stills?|made for television|television film|theat(?:re|er) (?:company )?(?:presents|production)|"
                    r"(?:promo(?:tional)?|publicity) (?:photo\w*|pictures?|stills?|shots?|images?)|\(?(?:19[3-9]|20)\d\d [^()]{0,60}\bpromo\)?|scene from the (?:film|movie|play|musical|opera)|(?:film|movie|stage play|musical) (?:about|based on)|in the role of|dressed as)\b", re.I)


# The empty back of a postcard ("Eastland 1 other side") was shown while the ship rolled over.
BACK_OF_A_CARD = re.compile(r"\bother side$|\((?:back|reverse|verso)(?: side)?\)|\b(?:verso|rückseite)\b|\bback(?: side)? of (?:an? |the )?(?:post)?card\b", re.I)


def staged(candidate: Candidate, plan: dict) -> bool:
    """A picture of a play, a film or a re-enactment about the story, and the story itself is not about one."""
    about = ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'title'))
    found = STAGED_CATEGORY.search(' | '.join(candidate.categories)) or STAGED.search(f'{clean_title(candidate.title)} | {candidate.description}')
    return bool(found) and not re.search(r"\b(?:play|film|movie|opera|musical|ballet|series|theat(?:re|er)|actors?|actress\w*|wax|re-?enact\w*)\b", about, re.I)


def kind_of(candidate: Candidate) -> str:
    known = candidate.extra.get('kind')   # A source that knows what it holds (a scanned book is a document).
    if known in ('newspaper', 'map', 'document', 'portrait', 'photo'):
        return known
    text = plain(f'{candidate.title} {candidate.description} {" ".join(candidate.categories)} {" ".join(candidate.tags)}')
    title = plain(candidate.title)
    for kind in ('newspaper', 'map', 'document', 'portrait'):
        if KIND_WORDS[kind].search(title):
            return kind
    for kind in ('newspaper', 'map', 'portrait'):
        if KIND_WORDS[kind].search(text):
            if kind == 'newspaper' and DRAWN.search(text):
                continue   # Printed in a newspaper: "A scene in the court-room before the acquittal", drawn on the spot.
            return kind
    return 'photo'


def loose(text: str) -> str:
    """Spelling-tolerant Latin form for first names: Nicolai/Nikolay, Yuri/Yuriy/Юрий, Semyon/Семён."""
    text = transliterate(text)
    for old, new in (('kh', 'h'), ('c', 'k'), ('x', 'ks'), ('yu', 'iu'), ('ya', 'ia'), ('y', 'i'), ('j', 'i'),
                     ('w', 'v'), ('ph', 'f')):
        text = text.replace(old, new)
    return text


def person_match(candidate_text: str, person: dict, topic: set[str], *, loose_surname: bool = False) -> str:
    """How a picture names a plan person: 'full' (the surname and the first name), 'surname' (the surname alone,
    beside a word of the story: only then can it be this person), or ''. A surname alone is never enough, so a
    Soviet general Doroshenko or a footballer Zolotaryov is not Yuri Doroshenko or Semyon Zolotaryov."""
    tokens = person.get('tokens') or [word for word in WORD.findall(str(person.get('name') or '').casefold())
                                      if len(word) > 1]
    if not tokens:
        return ''
    surname = tokens[-1]
    key = surname if len(surname) <= 8 else surname[:7]   # Кривонищенко is "krivonishchenko".
    if not re.search(rf'\b{re.escape(key)}', candidate_text):
        return ''
    firsts = tokens[:-1]
    if person.get('shared') and not says_his_name(person, candidate_text):
        return ''   # Another Barrow, or Borden.
    if firsts:
        text = loose(candidate_text)
        if all(re.search(rf'\b{re.escape(loose(token)[:3])}', text) for token in firsts):
            return 'full'
    if len(tokens) == 1 or stem(surname) in topic and not person.get('shared'):
        return ''
    if loose_surname or any(re.search(rf'\b{re.escape(word)}', candidate_text) for word in topic):
        return 'surname'
    return ''


def matched_person(candidate_text: str, person: dict, topic: set[str]) -> bool:
    """A plan person is named by a picture: the first name and the surname, or the surname beside the story's
    name (and the first name always when the surname is the story's own name: Igor Dyatlov)."""
    return bool(person_match(candidate_text, person, topic))


def term_found(term: str, text: str) -> bool:
    if re.search(rf'\b{re.escape(term)}', text):
        return True
    return any(word in text for word in RUSSIAN.get(term, ()))


def term_weights(lines: list[Line], pool: list[Candidate]) -> dict[str, float]:
    """How much each term says: rarer in the pool of candidates is more specific (an IDF over the pool)."""
    texts = [candidate.text() for candidate in pool] or ['']
    weights = {}
    for line in lines:
        for term in line.nouns:
            if term in weights:
                continue
            found = sum(1 for text in texts if term_found(term, text))
            weights[term] = round(math.log((len(texts) + 1) / (found + 1)) + 0.5, 3)
            if term in DESCRIPTIVE:
                weights[term] *= 0.5
    return weights


def meta_score(line: Line, candidate: Candidate, plan: dict, weights: dict, topic: set[str]) -> dict:
    """How well a picture's metadata fits a line: {'score' 0..1, 'about' (the story), 'hits', 'reject'}."""
    text = candidate.text()
    hits, missing_person, kind = [], False, kind_of(candidate)
    # strict_topic (a short's story, which has no Wikipedia article to anchor it): the picture must name every
    # word of the story's proper name ("Flannan Isles"), not just one of them.
    named = [bool(re.search(rf'\b{re.escape(word)}', text)) for word in topic]
    about = bool(named) and (all(named) if plan.get('strict_topic') else any(named))
    total = got = 0.0
    mine = of_story_person(line, candidate)
    about = about or bool(mine)
    for person in line.people:
        how = person_match(text, person, topic, loose_surname=tier_of(candidate) == 'own') or ('full' if by_initials(person, clean_title(candidate.title), alone=True) else '')   # Not his castle.
        if not how and person.get('called'):
            continue   # Called by a short name in nearly every line: a picture of something else loses nothing by it.
        total += 3.0
        if how:
            got += 3.0
            hits.append(person['name'])
            about = about or how == 'full'   # A surname alone never makes a picture about the story.
        else:
            missing_person = True
    region = region_words(plan)
    for place in line.places:
        total += 2.5
        if all(re.search(rf'\b{re.escape(part[:5])}', text) for part in place.split()):
            got += 2.5
            hits.append(place)
            # A place name alone ("Dead Mountain") may be another place of that name (the Dead Mountains of
            # California): it makes the picture about the story only beside a word of the story's region.
            if not region or any(re.search(rf'\b{re.escape(word)}', text) for word in region):
                about = True
    for noun in line.nouns:
        weight = weights.get(noun, 1.0)
        total += weight
        if term_found(noun, text):
            got += weight
            hits.append(noun)
    reject = ''
    specific = [hit for hit in hits if hit not in DESCRIPTIVE]
    if not about and specific and not is_story(plan):
        about = True   # A topic has no story to be about: naming what the line names is enough to be checked.
    if not about:
        reject = 'not about this story'
    elif not specific:
        reject = 'names nothing of the line'
    elif missing_person and 'portrait' in line.wants:
        reject = 'not the person of the line'
    elif GRAVE_WORDS.search(text) and not GRAVE_WORDS.search(plain(f'{line.say} {line.picture}')):
        reject = 'a grave or cemetery, the line is not about one'   # Sensitive, and usually another place.
    elif kind in ('map',) and 'map' not in line.wants:
        reject = 'a map, the line is not about one'
    elif kind in ('document', 'newspaper') and not (line.wants & {'document', 'newspaper'}):
        reject = f'a {kind}, the line is not about one'
    elif 'newspaper' in line.wants and kind != 'newspaper' and 'document' not in line.wants and not KIND_WORDS['newspaper'].search(text) \
            and not (mine and not KIND_WORDS['newspaper'].search(plain(line.picture))):   # "The newspaper develops it, and there she is": the picture is of her.
        reject = 'not a newspaper'
    elif 'document' in line.wants and 'newspaper' not in line.wants and kind not in ('document', 'newspaper') and not mine \
            and not (set(line.nouns) - {'file', 'case', 'criminal', 'document', 'report'}) & set(hits):
        reject = 'not a document'
    elif 'portrait' in line.wants and kind not in ('portrait',) and len(line.people) == 1 and GROUP_WORDS.search(text) and not (mine and face_of(candidate, plan)):
        # (Holmes' own portrait is filed under "Men wearing hats in the United States".)
        reject = 'a group picture, the line is about one person'
    if mine and mine.get('group') and reject == 'names nothing of the line':
        hits, reject = [*hits, 'the group'], ''
    thing = '' if mine or missing_person or not is_story(plan) else names_the_thing(line, candidate, topic, plan)
    if thing and reject in ('', 'names nothing of the line', 'not about this story'):
        hits, reject = [*hits, thing], ''
    if not thing and reject in ('', 'names nothing of the line', 'not about this story') and the_car_itself(line, candidate, plan):
        hits, reject, thing = [*hits, 'the car'], '', 'the car'
    if reject == 'names nothing of the line' and is_story(plan) and its_own_name(line, candidate, plan) == 'the spot':
        hits, reject = [*hits, 'the spot'], ''
    if another_one(line, candidate) or wrong_ship(line, candidate, plan):
        reject, thing = 'another one than the line names', ''
    score = got / total if total else 0.0
    if mine and not reject:
        told = tells_more(line, candidate)
        score = max(score, STORY_PERSON + SAYS_MORE * told if not mine.get('called') else STORY_CALLED + SAYS_MORE * told)   # His own face, or the very page the line reads from: nothing shows the line better.
    if thing and not reject:
        score = max(score, STORY_CALLED)
    elif not reject and not mine and is_story(plan) and names_the_thing(line, candidate, topic, plan, shown=True):
        score = max(score, TITLED)
    if is_story(plan) and reject in ('', 'names nothing of the line', 'not about this story', 'not the person of the line') and the_ship_itself(line, candidate, plan):
        hits, reject, thing = [*hits, 'the ship'], '', 'the ship'
    if not reject and is_story(plan) and (thing in ('the car', 'the ship') or its_own_name(line, candidate, plan)):
        score = max(score, THE_VERY_ONE)   # The Red Crown itself missed "the Red Crown and its brick tourist cabins" by a hundredth.
    return {'score': round(score, 3), 'about': about, 'hits': hits, 'reject': reject, 'kind': kind}


def tells_more(line: Line, candidate: Candidate) -> bool:
    """The title has a word of the line beside the people's names: "Bonnie Parker Cigar" for "there she is, with a cigar in her mouth"."""
    title = plain(clean_title(candidate.title))
    return any(term_found(noun, title) for noun in line.nouns)


NAMED_THING = re.compile(r"\b(?:house|home|mansion|cottage|farm|hotel|inn|ship|boat|yacht|steamer|schooner|brig|vessel|plane|aircraft|church|school|hospital|castle|prison|bridge)\b", re.I)


def another_one(line: Line, candidate: Candidate) -> bool:
    """The line gives a thing its name ("buys a big house and calls it Maplecroft", "another ship, the Dei Gratia") and the picture's
    title is of such a thing with another name: the house of the murder was shown for the house she bought with the money."""
    if not NAMED_THING.search(clean_title(candidate.title)) or not NAMED_THING.search(line.say):
        return False
    names = re.findall(r"\b(?:calls?|called|names?|named)\s+(?:it |her |him |the )*([A-Z][\w'’-]+)|\banother \w+,? (?:called |named )?(?:the )?([A-Z][\w'’-]+)", line.say)
    names = [fold(word) for pair in names for word in pair if word]
    return bool(names) and not any(word in fold(candidate.text()) for word in names)


def other_ships(lines: list[Line], plan: dict) -> list[str]:
    """The other ships a story names: "a ship called the Carpathia", "the steamship Carpathia at sea"."""
    own = story_names(plan)
    said = [fold(name) for line in lines for name in re.findall(
        r"\b(?:[Ss]hip|[Ll]iner|[Ss]teamer|[Ss]teamship|[Vv]essel|[Ff]reighter|[Tt]rawler|[Ss]chooner|[Bb]rig|[Bb]rigantine|[Dd]estroyer|[Ss]ubmarine|SS|RMS|USS|HMS),? "
        r"(?:called |named )?(?:the )?([A-Z][\w'\u2019-]{2,})", f'{line.say} | {line.picture}')]
    return [name for name in dict.fromkeys(said) if stem(name) not in own and not MONTH.fullmatch(name)]


def wrong_ship(line: Line, candidate: Candidate, plan: dict) -> bool:
    """The line is about another ship of the story, and this is a plain photo of the story's own: "the Carpathia gets there at four in the morning" had
    the Titanic under it, two hours after she sank. What else the picture's title says of the line (a lifeboat) makes it right again."""
    ships = [name for name in plan.get('other_ships') or () if re.search(rf'\b{re.escape(name)}\b', fold(line.say))]
    own = story_names(plan)
    if not ships or not own or tier_of(candidate) not in ('', 'own') or any(term_found(name, fold(line.say)) for name in own):
        return False
    title, text = plain(clean_title(candidate.title)), candidate.text()   # "Scheepvaart, scheepsrampen" is a drawing of the Titanic, by its description.
    return any(term_found(name, text) for name in own) and not any(name in text for name in ships) and not any(
        term_found(noun, title) for noun in line.nouns if noun not in DESCRIPTIVE and noun not in own and not SHIP_WORD.fullmatch(noun))


SHIP_ITSELF = re.compile(r"(?:rms|ss|uss|hms|hmhs|mv|steamship|steamer|ship|liner|the|cropped|to|at|in|off|on|from|port|starboard|side|bow|stern|view|harbou?r|dock|docked|pier|quay|berth|"
                         r"sea|trials|leaving|departing|departure|sailing|under|way|underway|moored|anchor|anchored|photo|photograph|old|\d+)")


def the_ship_itself(line: Line, candidate: Candidate, plan: dict) -> bool:
    """The line's picture is of the story's own ship, and this is a plain photo of her in her time: "he walks onto the biggest ship in the world" had two
    portraits of him one after the other, and no ship. His face comes over it at his name (_faces)."""
    if not plan.get('of_ship') or tier_of(candidate) != 'own' or kind_of(candidate) != 'photo' or not of_the_time(candidate, story_years(plan)):
        return False
    own, wanted = story_names(plan), plain(line.picture)
    if not own or not all(term_found(name, wanted) for name in own) or INSIDE_A_SHIP.search(line.picture):
        return False
    turns = plan.get('turns_at')
    places = {word for part in (plan.get('region'), line.where, line.picture) for word in WORD.findall(fold(part or ''))}
    title = re.findall(r'[^\W_]+', plain(clean_title(candidate.title)))
    return all(any(term_found(name, word) for word in title) for name in own) and (turns is None or line.index < turns) and all(
        SHIP_ITSELF.fullmatch(word) or word in places or any(term_found(name, word) for name in own) for word in title)


INSIDE_A_SHIP = re.compile(r"\b(?:saloon|cabins?|rooms?|deck|corridors?|staircase|bunks?|engine|boilers?|kitchen|galley|bridge|lifeboats?|hull|gantry)\b", re.I)


def one_of_each(pool: list[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
    """(the pool with every drawing or photo once, the copies left out). Commons holds a page of Puck twice, "Luxuries versus lifeboats" with the
    paper's edge round it and without: no two hashes alike, and the video showed it in two scenes. The same words, or all the words of one in
    the other, no other number in them (photo 1 and photo 2 of a crew are two), and the same shape."""
    def known(candidate: Candidate) -> tuple[frozenset, frozenset]:
        title = plain(clean_title(candidate.title))
        words = frozenset(word for word in re.findall(r'[^\W_]+', title) if len(word) > 3 and word not in STOP and not re.search(r'\d', word))
        return words, frozenset(number for number in re.findall(r'\d+', title) if not re.fullmatch(r'1[5-9]\d\d|20\d\d', number))

    kept, out, rows = [], [], []
    for candidate in sorted(pool, key=lambda one: -one.short_side()):
        words, numbers = known(candidate)
        if tier_of(candidate) in ('', 'own') and candidate.source == 'commons' and len(words) >= 3 and candidate.width and candidate.height:
            shape = candidate.width / candidate.height
            if any((words <= other or other <= words) and (numbers == digits or (not numbers or not digits) and all(len(number) > 3 for number in numbers | digits))
                   and abs(shape - wide) <= 0.02 * wide for other, digits, wide in rows):
                out.append(candidate)
                continue
            rows.append((words, numbers, shape))
        kept.append(candidate)
    left = {candidate.key for candidate in kept}
    return [candidate for candidate in pool if candidate.key in left], out


def drawn_by_computer(picture) -> bool:
    """A diagram or a chart made of flat colours, whatever its title says: a scheme of the collision with Armenian words on it stood under "until the
    water's coming into the room". Of 400 pictures five such had 0.92 and more in four colours and 0.91 and more without any grain; the flattest
    photos and scans 0.87 (30 December 2026)."""
    import numpy as np
    from PIL import Image, ImageFilter
    side = max(picture.size)
    small = picture.convert('RGB')
    if side > 640:
        small = small.resize((max(1, round(picture.width * 640 / side)), max(1, round(picture.height * 640 / side))), Image.Resampling.NEAREST)
    small = small.filter(ImageFilter.MedianFilter(3))
    pixels = np.asarray(small, dtype=np.int32) // 12
    _, count = np.unique(pixels[..., 0] * 10000 + pixels[..., 1] * 100 + pixels[..., 2], return_counts=True)
    gray = np.asarray(small.convert('L'), dtype=np.int16)
    still = ((np.abs(np.diff(gray, axis=1))[:-1] <= 1) & (np.abs(np.diff(gray, axis=0))[:, :-1] <= 1)).mean()
    return bool(np.sort(count)[-4:].sum() >= DRAWN_FLAT * count.sum() and still >= DRAWN_FLAT)


def the_car_itself(line: Line, candidate: Candidate, plan: dict) -> bool:
    """The line shows the car they were shot in, and this is a photo of that car: better than the two of them smiling a year before."""
    ends = plan.get('ends_at')
    return (ends is not None and line.index >= ends and tier_of(candidate) == 'own' and kind_of(candidate) == 'photo' and not machine_story(plan)
            and bool(SHOT_IN_IT.search(line.picture) and A_VEHICLE.search(line.picture) and A_VEHICLE.search(clean_title(candidate.title))
                     and not story_cast(plan).shown(clean_title(candidate.title), candidate.categories)))   # "CCB V8" is he himself, sitting before another car.


THE_SPOT = re.compile(r"\b(?:ambush|shoot(?:ing|out)|crime|murder|death|robbery|kidnapp?ing) (?:site|scene|spot|place|location)\b", re.I)
ON_THE_SPOT = re.compile(r"\b(?:roads?|roadside|highway|bush(?:es)?|ditch|woods|trees|field)\b", re.I)


def its_own_name(line: Line, candidate: Candidate, plan: dict) -> str:
    """The proper name of the line that stands in the title of one of the story's own photos ("the Red Crown": "Red Crown Barrow Hideout 1933"),
    or ''. A town or a state is the name of a hundred other places."""
    if tier_of(candidate) != 'own' or kind_of(candidate) != 'photo':
        return ''
    if GRAVE_WORDS.search(plain(clean_title(candidate.title))) and GRAVE_WORDS.search(plain(f'{line.say} {line.picture}')):
        his = set(story_cast(plan).full_name_in(clean_title(candidate.title))) & {person['name'] for person in line.people}
        return next(iter(sorted(his)), '')   # "He's across town, next to Buck": a stranger's stone from London stood there, and his own was left over.
    ends = plan.get('ends_at')
    if ends is not None and ends - AMBUSH_BEFORE <= line.index <= ends and THE_SPOT.search(clean_title(candidate.title)) and ON_THE_SPOT.search(line.say) and not machine_story(plan):
        return 'the spot'   # "Six men are lying in the bushes beside a road": "Barrow Ambush Site 1934", which has no word of it.
    title, wide = plain(clean_title(candidate.title)), {stem(word) for word in WORD.findall(plain(plan.get('region') or ''))}
    for place in line.places:
        words = [word for word in place.split() if stem(word) not in wide]
        if len(words) >= 2 and re.search(r'\b' + r'\W+'.join(re.escape(word) for word in words) + r'\b', title):
            return place
    return ''


def names_the_thing(line: Line, candidate: Candidate, topic: set[str], plan: dict, shown: bool = False) -> str:
    """The word of the line that the title of one of the story's own pictures is about: "Lizzie Borden Trial Jury" for "the jury takes
    an hour and a half". The story's and its people's names, the maker and the numbers say nothing; half of what is left must be said.
    shown: what the line's picture is to show counts as said ("warnings about ice", an iceberg)."""
    if tier_of(candidate) != 'own' or kind_of(candidate) not in ('photo', 'portrait'):
        return ''
    known = {*topic, *(stem(word) for person in plan_people(plan) for word in person['tokens']), *(stem(word) for word in WORD.findall(fold(candidate.author)))}
    known |= {stem(word) for name in story_names(plan) for word in WORD.findall(fold(name))}
    words = {word for word in WORD.findall(fold(clean_title(candidate.title))) if len(word) > 2 and word not in STOP and word not in ('cph', 'lccn', 'photo', 'image', 'possible', 'probable', 'alleged')
             and not any(sign.isdigit() for sign in word) and stem(word) not in known}
    says = plain(f'{line.say} {line.picture}' if shown else line.say)
    said = sorted(word for word in words if term_found(stem(word), says) and not NO_THING.fullmatch(word)
                  and not (plan.get('of_ship') and SHIP_WORD.fullmatch(word)))
    if not said or len(said) * 2 < len(words):
        return ''
    # What the title is of stands last before its "of" or "in": "Trial Jury" is a jury, "Titanic Ice Sculpture" is no ice.
    first = re.split(r'\b(?:of|from|in|at|on|by|with|for|near)\b', fold(clean_title(candidate.title)), maxsplit=1)[0]
    heads = [word for word in WORD.findall(first) if word in words] or said
    return said[0] if len(said) * 2 > len(words) or heads[-1] in said else ''


# "Time To Get Busy" stood first for "the Carpathia gets there", "Enhanced ship photo" for "other ships start sending warnings about ice" (30 December 2026).
NO_THING = re.compile(r"(?:get|got|gets|go|goes|went|come|comes|came|take|takes|make|makes|look|looks|time|times|day|days|way|start|starts|end|want|wants|know|keep|put|big|new|old|view)")
SHIP_WORD = re.compile(r"(?:ships?|steam-?ships?|steam-?boats?|boats?|steamers?|liners?|vessels?|sea|seas|ocean)")
NO_NOUN = re.compile(r"(?:get|got|go|goe|went|come|came|take|took|make|made|look|start|want|know|knew|keep|kept|put|did|ran|say|said|tell|told|ask|let|gets)")
# A photo of one moment, by its title: it belongs to the line that tells of it.
A_MOMENT = re.compile(r"\b(?:being|carried|carrying|arrest(?:ed|ing)?|rescu(?:ed|ing)|captur(?:ed|ing)|question(?:ed|ing)|testif(?:y|ied|ying|ies)|sentenced|on trial|surviv(?:ing|ed)|bandaged|"
                      r"wounded|handcuffed|in custody|in prison|in jail|in court)\b", re.I)


def their_moments(lines: list[Line], pool: list[Candidate], plan: dict) -> dict[str, int]:
    """{picture: the first line that tells what it shows} for the photos of one moment. Harold Bride being carried ashore, his feet in bandages,
    stood under "on the tenth of April he walks onto the biggest ship in the world": the end of the story in its first sentence."""
    out = {}
    for candidate in pool:
        title = clean_title(candidate.title)
        if tier_of(candidate) == 'own' and A_MOMENT.search(title) and kind_of(candidate) in ('photo', 'portrait'):
            named = plain(title)
            told = [line.index for line in lines if sum(term_found(noun, named) for noun in line.nouns if not SHIP_WORD.fullmatch(noun) and not NO_THING.fullmatch(noun)) >= 1
                    and (of_story_person(line, candidate) or not line.people)]
            if told:
                out[candidate.key] = min(told)
    return out


STORY_PERSON = 0.8          # What a picture of the line's own dead person (his portrait, his diary) counts for at least...
SAYS_MORE = 0.08            # ...and more when its title has another word of the line.
THE_VERY_ONE = 0.9          # A photo whose title is what the line names (its_own_name), above a tie with everything that shows its people.
TITLED = 0.6                # One of the story's own photos whose title is what the line's picture is to show: "Titanic iceberg", for the warnings about ice. A
                            # cartoon with ice somewhere in its description had the same score, and was fetched first (30 December 2026).
STORY_CALLED = 0.65         # ...and where the line only calls him by a short name: the line that says who he is comes first.
NOT_HIM = re.compile(r"\b(?:memorial\w*|monument\w*|funeral\w*|clippings?|newspapers?|grave\w*|cemeter\w*|headstone\w*|plaque\w*|parents?|"
                     r"famil(?:y|ies)|relatives?|nephew|niece|widow|wife|brother|sister|rosary|honou?rs?|burial\w*|repatriation|coffins?|"
                     r"named after|street|school|tombs?)\b", re.I)


THE_GROUP = re.compile(r"\b(?:crew|group|team|expedition|party|hikers|climbers|keepers)\b", re.I)
_NUMBER = r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d{1,2})"
# "Dogs being looked after by members of the crew" is no photo of the crew, and "one of the two men who work the wireless" is one man.
SOME_OF_THEM = re.compile(r"\b(?:(?:some|members?|one|part) of (?:the |its |their |his )?(?:\w+ )?(?:crew|group|team|expedition|party)|by (?:the )?crew)\b", re.I)
ALL_OF_THEM = re.compile(rf"\b(?:(?:new|whole|entire|his|the|her|their) (?:\w+ )?crew|{_NUMBER} (?:men|women|people|hikers|climbers|keepers|sailors)|"
                         rf"(?:the|all|all of the) {_NUMBER}\b(?! (?:o'clock|hours?|minutes?|miles?|days?|years?|weeks?))|{_NUMBER} of them|all of them)\b", re.I)


# "424th Bombardment Squadron - B-24 Liberator" is a plane, not a group of people.
# Nor is who uploaded it: "Egypt Wikimedians User Group" made people of 27 photos of empty dunes, small framed prints on the screen.
UNIT = re.compile(r"\b(?:heavy |medium |light )?(?:bomb(?:er|ardment|ing)?|fighter|reconnaissance|troop carrier|air|patrol|search|sea|composite) (?:groups?|squadrons?|wings?|divisions?|command|forces?)\b"
                  r"|\bbg\b|\buser groups?\b", re.I)


def says_group(text: str) -> bool:
    return bool(GROUP_WORDS.search(UNIT.sub(' ', text)))


# Two grounds that cannot be one: a line about dunes had the green bank of the Nile. Measured on 45 photos of deserts and rivers.
A_DESERT = re.compile(r"\b(?:deserts?|dunes?|sand sea)\b", re.I)
WET = re.compile(r"\b(?:rivers?|lakes?|sea coast|coast|shore|oas[ie]s|harbou?r|nile|wells?|ponds?|swamps?)\b", re.I)
GROUND_LABELS = ('a photo of a sandy desert', 'a photo of a river or a lake', 'a photo of trees, grass and green fields', 'a photo of snow and ice',
                 'a photo of a pond with reeds', 'a photo of palm trees')
GROUND_FLOOR, GROUND_GAP = -6.5, 4.5
PALMS_FLOOR = -6.0   # An oasis -4.9, clean dunes at most -9.4. It was shown while eight men had half a canteen of water.
OASIS_WORDS = re.compile(r"\b(?:oas[ie]s|palms?|ponds?|lakes?|rivers?|wells?|nile)\b", re.I)
REEDS_FLOOR = -9.0   # A pond between the dunes: -0.9 to -7.7 in 8 photos, clean dunes at most -13.3. One was to stand under men dying of thirst.


MACHINE_LABELS = ('a photo of an airplane', 'a photo of a ship', 'a photo of a train', 'a photo of a hangar or a building', 'a photo of people', 'a photo of papers or a sign')


# Today's desert, for a story from before MODERN_BEFORE: what the picture check is asked, and from which look on it counts. Measured on 61
# photos of the Libyan desert, 27 December 2026: jeeps 2.1 to -0.8, a car's shadow -2.7 and -4.4, houses with rubbish -8.2 to -12.6; clean
# dunes at most -3.7, -6.1 and -13.4. Four of them were shown under eight airmen of 1943.
DESERT_TODAY = (('cars', 'a photo of cars in the desert', -3.0), ('the shadow of a car', 'a photo of the shadow of a car', -5.2),
                ('tyre tracks', 'a photo of tire tracks in the sand', -3.9), ('houses and rubbish', 'a photo of litter and rubbish on the ground', -12.9),
                ('houses', 'a photo of houses in the desert', -0.6), ('people', 'a photo of people walking', -9.0), ('ruins', 'a photo of an ancient ruin', -6.0))
# What is under a plane, and whether it stands on the ground.
PLANE_LABELS = ('a photo of an airplane flying in the sky', 'a photo of an airplane parked on the ground', 'an aerial photo of a forest',
                'an aerial photo of snow-covered mountains', 'a photo of smoke and clouds')   # Clouds from above look like snow.
PARKED_BY, GREEN_BELOW, SNOW_BELOW = 2.5, -7.5, -7.0
# One plane or several. Measured on 8 photos of B-24s, 29 December 2026: formations -2.5 and -3.6 as several, one plane at most -6.5. "It's just
# Rip's plane, flying alone" was said over a plane with two others beside it. (oldfilm.ALONE is the same rule for film.)
ONE_OR_SEVERAL = ('a photo of one single airplane', 'a photo of several airplanes flying in formation', 'a photo of two or three airplanes in the sky',
                  'an airplane flying over snow-covered mountains')
SEVERAL_SEEN = -4.5   # Three photos with more than one plane: -2.2 to -3.4; ten with one: at most -5.3 (29 December 2026).
SNOW_UNDER = -3.0     # Two over the Alps: 0.9 and -0.2; every other plane at most -5.9. They were flying from Naples to Libya.
SNOW_TOLD = re.compile(r"\b(?:snow\w*|ice|icy|alps|alpine|mountains?|glaciers?|winter|arctic|antarctic\w*|frozen|himalaya\w*|andes)\b", re.I)
WINTER_LIGHT = re.compile(r"\bwinter(?:'s)?\s+(?:sun\w*|light|sky|skies|haze|dusk|dawn|coats?|uniforms?|gear|evening|afternoon|morning)\b", re.I)


def snow_told(lines) -> bool:
    """The story has snow or mountains in it. "Low winter light" on a diary in the sand is not snow: those two words let the Alps back in
    over the Mediterranean, for twenty seconds."""
    return any(SNOW_TOLD.search(WINTER_LIGHT.sub('', f'{line.picture} {line.say}')) for line in lines)


TOGETHER = re.compile(r"\b(?:formation|squadron|the others|other (?:planes?|bombers?|aircraft)|bombers|second wave|fleet of)\b", re.I)
ALONE = re.compile(r"\b(?:alone|by itself|lone|single|just (?:the |that )?one|just \w+(?:'s|\u2019s) plane|no formation)\b", re.I)
ON_THE_FIELD = re.compile(r"\b(?:parked|air ?fields?|airbase|runway|hangars?|at \w+ field|\w+ field)\b", re.I)
JUMPED = re.compile(r"\b(?:parachut\w*|bail(?:s|ed|ing)? out|crash(?:es|ed|ing)?)\b", re.I)


# A life vest behind a museum's framed notice about it: seven seconds of small print on the screen. Of 47 museum photos the notices score -2.9 to
# -5.1 and the rest -7.1 and less; only the lost bomber's own wheel (-5.3) lies between, and what is the story's own is not asked.
NOTICE_LABELS, NOTICE_SEEN = ('a photo of an information sign in a museum', 'a printed notice in a frame', 'a museum exhibit label with text'), -5.8


def a_notice(looks) -> bool:
    """Is the photo mostly of a printed notice (its looks at NOTICE_LABELS)?"""
    return max(float(value) for value in looks) >= NOTICE_SEEN


def another_sort(candidate: Candidate, line: Line) -> str:
    """The word of a stranger's photo that makes it another sort of thing than the line's (kinds.NOT_IT: an embroidered wallet, a parachute that
    saves instruments), or '' when the line has that word itself."""
    if tier_of(candidate) in ('own', 'stock') or kind_of(candidate) != 'photo':
        return ''
    found = kinds.NOT_IT.search(clean_title(candidate.title))
    return found.group(0) if found and plain(found.group(0)) not in plain(f'{line.say} {line.picture}') else ''


def desert_today(looks) -> str:
    """The modern thing that shows in a photo of the desert (its looks at DESERT_TODAY), or ''."""
    over = [(value - floor, name) for value, (name, _, floor) in zip(looks, DESERT_TODAY) if value >= floor]
    return max(over)[1] if over else ''


def flown_alone(lines: list[Line]) -> frozenset:
    """The lines in which the story's plane has no other beside it: from the one that says so until the story speaks of others again. Three planes
    were shown while the pilot of a lone one asked where the base was, two sentences after "flying alone"."""
    out, alone = set(), False
    for line in lines:
        told = f'{line.picture} {line.say}'
        alone = True if ALONE.search(told) else False if TOGETHER.search(told) else alone
        if alone:
            out.add(line.index)
    return frozenset(out)


def wrong_ground(candidate: Candidate, line: Line) -> bool:
    """A plane of the story's type that is parked, under a line in the air; or one over woods or snow, once the crew has jumped over a desert;
    or several of them, while the story's own flies alone; or one over snowy mountains in a story that has none."""
    if not candidate.extra.get('type'):
        return False
    if candidate.extra.get('snowy') or candidate.extra.get('several') and (ALONE.search(f'{line.picture} {line.say}') or line.index in (candidate.extra.get('alone') or ())):
        return True
    if candidate.extra.get('parked') and not ON_THE_FIELD.search(f'{line.picture} {line.say}'):
        return True
    start = candidate.extra.get('green_until')
    return start is not None and line.index >= start


def shows_machine(looks) -> bool:
    """A plane, ship or train is what the picture shows (its looks at MACHINE_LABELS). Measured on 19 photos of B-24s, 26 December 2026."""
    return max(looks[:3]) >= -8.0 and max(looks[:3]) - max(looks[3:]) >= 1.0


def wet_ground(looks) -> bool:
    """Water, green or snow shows clearly in a picture (its looks at GROUND_LABELS): nothing for a line about a bare desert."""
    return max(looks[1:4]) >= GROUND_FLOOR and looks[0] - max(looks[1:4]) < GROUND_GAP or len(looks) > 4 and looks[4] >= REEDS_FLOOR


# A parachute over the barracks of an American airfield, for "they all believe they're over the sea ... and then he lands, and it isn't water". Measured
# on 80 photos, 30 December 2026: an airfield from above -6.6, that parachute -7.7, a bomber over Vienna -9.6; the desert from space -10.7, all others lower.
# A parachute spread on a hillside with people around it, for "on the way down he's getting himself ready for water": in the air 1.8 and -2.9, on the
# ground -1.5 and 1.9 (15 photos, 30 December 2026).
CHUTE_LABELS, CHUTE_FLOOR = ('a photo of a parachute floating in the sky', 'a photo of a parachute lying on the ground'), -5.0
IN_THE_AIR = re.compile(r"\b(?:drift\w*|descend\w*|falling|floating|mid-?air|on (?:the|his|her) way down|(?:beneath|under) (?:\w+ ){1,4}parachute)\b", re.I)
BUILT_LABEL, BUILT_FLOOR = 'an aerial photo of a town with many buildings', -10.4
WILD = re.compile(r"\b(?:deserts?|dunes?|sand sea|(?:open|empty|dark|black|grey) (?:sea|ocean|water)|(?:over|above|toward|into) the (?:sea|ocean|water)|at sea|featureless|wilderness|"
                  r"tundra|pack ice|sea ice|jungles?|rain ?forests?|moors?|empty (?:plain|country|land)|nothing (?:below|around))\b", re.I)
BUILT_UP = re.compile(r"\b(?:towns?|city|cities|villages?|bases?|air ?(?:fields?|dromes?|ports?|strips?)|harbou?rs?|ports?|streets?|houses?|huts?|buildings?|barracks|hangars?|camps?|"
                      r"factor(?:y|ies)|refiner(?:y|ies)|station|runways?|roofs?)\b", re.I)


def in_the_wild(line: Line) -> bool:
    """The line is set where nobody has built anything: over the sea, in a desert, on the ice."""
    scene = f'{line.picture} {line.say}'
    return bool(WILD.search(scene)) and not BUILT_UP.search(scene)


def oasis(looks) -> bool:
    """Water or palms between the dunes (a picture's looks at GROUND_LABELS)."""
    return len(looks) > 5 and (looks[4] >= REEDS_FLOOR or looks[5] >= PALMS_FLOOR)


# Where somebody lived, named after him, is not him (his grave is in NOT_HIM, and stays a picture of a victim: never under horror text): "Lizzie Borden home after the murders" was held for her portrait, and the line
# about that very house got another one (28 December 2026).
_LIVED = (r"(?i:homes?|homestead|houses?|birthplace|residence|mansion|cottage|farm(?:house)?|bedroom|room|cabin|desk|"
          r"museum|bed (?:&|and) breakfast)")
HIS_PLACE = re.compile(rf"\b[A-Z][\w'’.-]+\s+(?i:(?:old|former|family|childhood|birth|boarding|summer|parents['’]?)\s+)?{_LIVED}\b|\b{_LIVED}\s+(?:of|where)\b")


BY_HAND = re.compile(r"\b(?:letters?|hand-?writ\w+|handschrift\w*|manuscripts?|diar(?:y|ies)|postcards? written)\b", re.I)
A_SCENE = re.compile(r"\b(?:scenes?|court-?\s?room|crowds?|procession|re-?enact\w*)\b", re.I)


def face_of(candidate: Candidate, plan: dict) -> str:
    """The surname of the one of the story's dead whose picture this is, by a title that is little more than the name ('' for none)."""
    title = clean_title(candidate.title)
    if (tier_of(candidate) != 'own' or NOT_HIM.search(title) or HIS_PLACE.search(title) or kind_of(candidate) not in ('photo', 'portrait')
            or not candidate.extra.get('of_person') and len(title.split()) > 8):
        return ''
    if candidate.extra.get('of_person') and not taken_lately(candidate):   # The portrait his own page opens with.
        person = next((one for one in plan_people(plan) if one['name'] == candidate.extra['of_person']), None)
        return person.get('key') or person['tokens'][-1] if person and deceased(person) else ''
    if re.search(r"\w['’]s\b", title):   # "Hatton's headset" is not Hatton.
        return ''
    if A_SCENE.search(str(candidate.description or '')[:240]):
        return ''   # "Lizzie Borden by B.W. Clinedinst": "a scene in the court-room", with twenty others in it.
    if cast.NOT_ONE.search(title) or taken_lately(candidate) or story_cast(plan).stranger(title, candidate.categories):
        return ''   # "Bonnie Parker and Clyde Barrow posse": six lawmen, who would have had her name under them.
    if THE_GROUP.search(plain(title)):
        return ''   # "Crew, Topeka, Kansas 1", filed under William Hatton: nine men with his name under them (30 December 2026).
    named = re.findall(r'[^\W\d_]+', plain(title))
    people, who = plan_people(plan), story_cast(plan)
    if his := next((person for person in people if deceased(person) and by_initials(person, title, alone=True)), None):
        return his.get('key') or his['tokens'][-1]
    for person in people:
        names = [word for word in re.findall(r'[^\W\d_]+', plain(person['name'])) if len(word) > 1] if deceased(person) else []
        if len(names) >= 2 and names[-1] in named and (len(named) <= 4 or names[0] in named) and says_his_name(person, ' '.join(named)):
            # Two of them in one photo are not the face of the first.
            return '' if len(who.full_name_in(title)) > 1 else person.get('key') or names[-1]
    # "Clyde foto senyalitzacio", in the category "Clyde Barrow": his first name in the title, or his own category, and nobody else there.
    shown = who.shown(title, candidate.categories)
    if len(shown) != 1 or who.stranger(title, candidate.categories) or says_group(plain(title)):
        return ''
    person = next((one for one in people if one['name'] == shown[0]), None)
    return person['key'] if person and deceased(person) and len(person['tokens']) >= 2 else ''


def pair_of(candidate: Candidate, plan: dict) -> str:
    """"Bonnie Parker and Clyde Barrow" for a photo of exactly these two, for their names on the screen ('' for any other)."""
    title = clean_title(candidate.title)
    if tier_of(candidate) != 'own' or NOT_HIM.search(title) or HIS_PLACE.search(title) or HIS_THING.search(title) or kind_of(candidate) not in ('photo', 'portrait') \
            or taken_lately(candidate):
        return ''
    who = story_cast(plan)
    shown = who.shown(title, candidate.categories)
    living = {person['name'] for person in plan_people(plan) if not deceased(person)}
    return ' and '.join(shown) if len(shown) == 2 and not living & set(shown) and not who.stranger(title, candidate.categories) else ''


# "Hatton's headset" was photographed in the wreck in 1959: a thing of his is no picture of him, and has the time it was taken in.
HIS_THING = re.compile(r"\w(?:['\u2019]s|s['\u2019])\s+(?!(?:\w+\s+){0,2}(?:photo\w*|portraits?|pictures?|passport|face|mug ?shot|snapshot|crew|men)\b)\w", re.I)


def a_crowd(picture) -> bool:
    """CROWD or more faces of about one size: a photo of a group, whatever its title and its category say. No one man's name stands under it.
    Measured on the photos of a bomber's crew: every portrait has one face, every photo of the nine has eight or nine. False without the face finder."""
    import numpy as np
    try:
        import thumbs
        found = [row for row in thumbs.faces(np.asarray(picture.convert('RGB'))[..., ::-1].copy()) if row[4] >= CROWD_SURE]
    except Exception:  # noqa: BLE001 - then its title alone decides, as before
        log.debug('No look for faces', exc_info=True)
        return False
    largest = max((row[2] * row[3] for row in found), default=0.0)
    return sum(row[2] * row[3] >= largest * CROWD_LIKE for row in found) >= CROWD


CROWD, CROWD_SURE, CROWD_LIKE = 3, 0.7, 0.25   # So many faces, each this sure, and each at least this share of the largest one's area.
PAGE_NUMBER = re.compile(r"^(.*[^\W\d_])[\s_,.-]*(?:(?:page|part|sheet|no|nr|p)[\s.]*|#\s*)?(\d{1,2})$", re.I)
READ_OUT = re.compile(r"\b(?:writ\w+|wrote|reads?|says|said|words?|entry|entries|last thing|under)\b|:", re.I)   # A line that tells what stands on the page.


SAYS_LITTLE = frozenset('photo crew members people group with from that this them they their some'.split())   # Title words that do not say what is told.


def page_number(candidate: Candidate) -> tuple[str, int] | None:
    """('toner diary', 2) for the document "Toner Diary2", None for a picture that is no numbered page."""
    found = PAGE_NUMBER.match(clean_title(candidate.title)) if kind_of(candidate) == 'document' else None
    stem = re.sub(r"[\s,.-]+(?:page|part|sheet|no|nr|p)$", '', plain(found[1]).strip()) if found else ''
    return (stem, int(found[2])) if stem and kinds.PAGE_SAID.search(stem) else None


def story_face(candidate: Candidate, plan: dict) -> bool:
    """A picture of one of the story's dead, by a title that is little more than the name ("Guy E. Shelley", "Sarah Briggs wife of
    Benjamin"): it may be small (FACE_SIDE). The faces of five of a crew's nine men were refused for their size."""
    return bool(face_of(candidate, plan))


def of_story_person(line: Line, candidate: Candidate) -> dict | None:
    """The line's person this picture of the story's own is of, when he is one of its dead: his portrait, or a page he wrote. Such
    a picture is of the story's time whatever its file says (Commons dates a family photo by the day it was sent in: 2021), for
    he had no other. A diary needs a line about a page. None for his memorial, his funeral, his family or a news clipping."""
    title = clean_title(candidate.title)
    if tier_of(candidate) != 'own' or NOT_HIM.search(title) or HIS_PLACE.search(title):
        return None
    kind = kind_of(candidate)
    # "No. 1316 Callowhill St., Philadelphia. Where Holmes murdered Pitezel" is a house: it stood under "they hang Holmes".
    named = plain(title if kind == 'document' else re.split(r'\b(?:where|(?:with|in|from|to|on|by) which)\b', title, maxsplit=1, flags=re.I)[0])
    if kind in ('map', 'newspaper') or (kind == 'document' and 'document' not in line.wants) or (kind != 'document' and HIS_THING.search(title)):
        return None
    if kind != 'document' and (cast.NOT_ONE.search(title) or taken_lately(candidate)):
        return None   # His car, or the men who hunted him.
    for person in line.people:
        if deceased(person) and candidate.extra.get('of_person') == person.get('name'):
            return person
        if deceased(person) and person['tokens'] and (re.search(rf"\b{re.escape(person['tokens'][-1])}", named) and says_his_name(person, named)
                                                      or calls_him(person, named, person.get('by'))):
            return person
    # All of them together, taken in their time, on a line that speaks of all of them ("with a brand new crew, nine men").
    if candidate.year is not None and candidate.year < 1990 and THE_GROUP.search(named) and not SOME_OF_THEM.search(named) and any(
            not re.search(r'\b(?:one|two|three|four|some|a few|which) of (?:the |these |those )?$|\bother $', line.say[:said.start()], re.I) and not re.match(r'(?:two|2) ', said.group(0), re.I)
            for said in ALL_OF_THEM.finditer(line.say)):
        return {'name': 'group', 'role': 'victim', 'living': 'no', 'tokens': [], 'called': 'group', 'group': True}
    return None


REGION_ALIASES = {
    'soviet': ['russia', 'russian', 'ussr', 'росси', 'ссср', 'sovet'], 'ural': ['урал', 'sverdlovsk', 'свердлов'],
    'russia': ['росси', 'russian', 'ussr', 'ссср'], 'england': ['english', 'britain'],
    'scotland': ['scottish', 'britain'], 'united states': ['usa', 'american'],
}
REGION_GENERIC = {'northern', 'southern', 'eastern', 'western', 'north', 'south', 'east', 'west', 'central', 'union',
                  'mountains', 'mountain', 'island', 'islands', 'river', 'county', 'state', 'states', 'province',
                  'region', 'oblast', 'district', 'the', 'and', 'near', 'upper', 'lower', 'great', 'united'}


def region_words(plan: dict) -> list[str]:
    """Words of the story's region (and the country's other names) that a picture of a place there names."""
    region = str(plan.get('region') or '').casefold()
    words = [stem(word)[:6] for word in WORD.findall(region) if word not in REGION_GENERIC and len(word) > 2]
    for key, aliases in REGION_ALIASES.items():
        if key in region:
            words += aliases
    return list(dict.fromkeys(words))


def era_score(line: Line, candidate: Candidate, years: list[int], timeless: bool = False) -> tuple[float, str]:
    """(an adjustment, a reject reason or ''). A line about the story's events needs a picture of its era.
    timeless: a topic, not a story (how a black hole forms): only a year the line itself names counts."""
    if line.era == 'present':
        return 0.0, ''
    want = line.years or ([] if timeless else years)
    if not want:   # A story with no date: no archive photo for its events (the gate cannot work).
        return (-1.0, 'the story has no date') if line.era == 'event' and not timeless else (0.0, '')
    slack = EVENT_SLACK if line.era == 'event' else ERA_SLACK
    low, high = min(want) - slack, max(want) + slack

    year = candidate.year
    if year is None:   # Undated: never for the story's events (a modern photo would pass as 1959).
        return (-1.0, "undated, the line is about the story's time") if line.era == 'event' else (0.0, '')
    if low <= year <= high:
        return 0.12, ''
    if line.era == 'event':
        return -1.0, f'from {year}, the line is about {min(want)}'
    return -0.05, ''


def resolution_score(candidate: Candidate) -> tuple[float, str]:
    """(a bonus, a reject reason or ''). A picture of the story's own place may be small (OWN_FETCHED_SIDE) when the
    frame made of the file that is fetched is enlarged at most MAX_ENLARGE times; everything else needs
    MIN_SHORT_SIDE, also as the thumbnail that is downloaded."""
    short = candidate.short_side()
    if not short:
        return 0.0, ''
    # A real bomber of 800x584 was refused for its size, and one with two engines was painted in its place.
    own = tier_of(candidate) == 'own' or bool(candidate.extra.get('type') or candidate.extra.get('period'))
    if own and candidate.extra.get('face') and min(fetched_size(candidate)) >= FACE_SIDE:
        return 0.0, ''
    if short < (OWN_FETCHED_SIDE if own else MIN_SHORT_SIDE):
        return -1.0, f'too small ({candidate.width}x{candidate.height})'
    ratio = max(candidate.width, candidate.height) / short
    if ratio > 2.6:
        return -1.0, 'a strip or panorama'
    wide, high = fetched_size(candidate)
    if min(wide, high) < MIN_SHORT_SIDE:
        times = enlargement(wide, high)
        if not own or min(wide, high) < OWN_FETCHED_SIDE or times > MAX_ENLARGE:
            return -1.0, f'too small for a frame (its {wide}x{high} thumbnail would be enlarged {times:.1f} times)'
    return (0.05 if short >= GOOD_SHORT_SIDE else 0.0), ''


GEOGRAPH = re.compile(r'(?<![a-z])geograph(?![a-z])', re.I)   # "..._-_geograph.org.uk_-_100454", never "geographic".


def gate(candidate: Candidate, *, check_licence: bool = True) -> tuple[bool, str]:
    """The licence gate, the agency check, the safety words and the symbol words, before anything is downloaded.
    check_licence=False skips only the licence itself (a Library of Congress result whose rights are read later,
    in resolve: it is gated again then)."""
    if candidate.extra.get('wikipedia_local'):
        return False, 'a local Wikipedia file (non-free)'
    if candidate.extra.get('original_only'):
        return False, 'only its original file could be downloaded (thumbnails only)'
    if candidate.extra.get('refused'):
        # The source itself ruled it out: not public domain at the museum, a third party's credit or a
        # copyright notice on a NASA picture, an Internet Archive item that is not clearly free.
        return False, str(candidate.extra['refused'])
    if commons_copy(candidate):
        return False, 'an Openverse copy of a Commons file (only Commons itself is trusted)'
    if GEOGRAPH.search(' '.join(urllib.parse.urlsplit(url).hostname or '' for url in (candidate.file_url, candidate.fetch_url) if url)):
        return False, 'on Geograph (its terms do not allow programs to fetch pictures)'
    if candidate.source == 'openverse' and GEOGRAPH.search(candidate.title):
        return False, 'a copy of a Geograph photo (its photographer is not the one named here)'
    disputed = disputed_licence(candidate)
    if disputed:
        return False, f'licence disputed on Commons ({disputed})'
    if COMPOSITE.search(clean_text(candidate.author)) or COMPOSITE_CATEGORY.search(
            ' | '.join([clean_title(candidate.title), *candidate.categories])):
        return False, 'a montage of other pictures (no single author to credit)'
    if candidate.source == 'pixabay':
        # A stock photo's licence is the library's own, set from its API answer (stock_candidate): never a file's claim.
        if candidate.licence != PIXABAY_LICENCE or not candidate.page_url.startswith('https://pixabay.com/'):
            return False, 'not under the Pixabay Content License'
    elif check_licence or candidate.resolved:
        ok, canonical, why = licence_gate(candidate.licence, candidate.licence_link, non_free=candidate.non_free)
        if ok and candidate.source == 'commons' and candidate.extra.get('license_code'):
            code = candidate.extra['license_code']
            second = licence_gate(code)
            if not second[0] and re.search(r'\bnc\b|\bnd\b|-nc|-nd|fair|non-?free|uraa|not-?pd-?us', code, re.I):
                ok, why = False, second[2]
        if not ok:
            return False, why
        candidate.licence = canonical
    if ((candidate.source == 'loc' and candidate.extra.get('collection') == 'newspapers')
            or (candidate.source == 'ia' and candidate.extra.get('kind') == 'newspaper')) and (
            candidate.year is None or candidate.year > time.gmtime().tm_year - 96):
        # A blanket "no known restrictions" does not cover wire photos (AP, UPI...) printed on a page less than
        # 95 years old.
        return False, 'a newspaper page less than 95 years old (it may hold wire photos)'
    texts = [candidate.author, candidate.credit]
    if candidate.source != 'commons':   # Openverse and LoC: the title and description may name the agency.
        texts += [candidate.title, candidate.description]
    agency = agency_credit(*texts)
    if agency:
        return False, f'credited to an agency ({agency})'
    word = unsafe_words(candidate.title) or unsafe_words(
        candidate.description, ' '.join(candidate.tags), ' | '.join(candidate.categories), categories=True)
    if word:
        return False, f'unsafe: "{word}"'
    if SYMBOL_WORDS.search(plain(f'{candidate.title} {" ".join(candidate.categories)}')) and kind_of(candidate) != 'map':
        return False, 'a logo, symbol or diagram'
    if candidate.mime and candidate.mime not in IMAGE_TYPES and not candidate.mime.startswith('image/svg'):
        return False, f'not a picture ({candidate.mime})'
    return True, ''


def private_person(candidate: Candidate, line: Line, person: bool, kind: str, hits=(), shown=None) -> bool:
    """A picture that may show a living private person: any picture with people in it (SigLIP, a portrait, a group
    word) from 1990 on or undated, whatever else it shows (a hiker at the memorial plaque is still a hiker), unless
    every person it shows is a named, dead figure of the story. shown: the plan people the picture names (line_people);
    by default the line's people that the hits name."""
    if not (person or kind == 'portrait'):
        return False
    if candidate.year is not None and candidate.year < 1990:
        return False
    if shown is None:
        shown = [entry for entry in line.people if entry['name'] in set(hits)]
    named = [entry for entry in shown if entry.get('name') != 'group']
    if named and all(str(entry.get('living') or '').casefold() == 'no' for entry in named) \
            and not GROUP_WORDS.search(candidate.text()):
        return False
    return True


# ----- pictures ----------------------------------------------------------------------------------------------

def dhash(picture, size: int = 8) -> int:
    """A 64-bit difference hash: near-identical pictures (another scan, a crop, a resize) are a few bits apart."""
    import numpy as np
    from PIL import Image
    small = picture.convert('L').resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(''.join('1' if bit else '0' for bit in bits), 2)


ALIKE, HALF_ALIKE, NEAR_HASH = 0.94, 0.72, 12


def _small_grey(picture):
    """A picture as 72 pixels of evened-out grey, for alike()."""
    import cv2
    import numpy as np
    grey = np.asarray(picture.convert('L'))
    scale = 72 / max(grey.shape)
    size = max(16, round(grey.shape[1] * scale)), max(16, round(grey.shape[0] * scale))
    return cv2.createCLAHE(2.0, (4, 4)).apply(cv2.resize(grey, size, interpolation=cv2.INTER_AREA))


def alike(first, second) -> float:
    """How well the middle of one small grey picture is found in the other, at several sizes (-1 to 1)."""
    import cv2
    best = -1.0
    for whole, part in ((first, second), (second, first)):
        high, wide = part.shape
        middle = part[round(high * .12):round(high * .88), round(wide * .12):round(wide * .88)]
        for scale in (.7, .8, .9, 1.0, 1.12):
            piece = cv2.resize(middle, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if min(piece.shape) >= 12 and piece.shape[0] < whole.shape[0] and piece.shape[1] < whole.shape[1]:
                best = max(best, float(cv2.matchTemplate(whole, piece, cv2.TM_CCOEFF_NORMED).max()))
    return best


def _points(picture):
    """(corner points, their descriptions) of a picture 480 pixels wide, its print raster smoothed away, for the_same_scan()."""
    import cv2
    import numpy as np
    grey = np.asarray(picture.convert('L'))
    scale = SCAN_SIDE / max(grey.shape)
    small = cv2.GaussianBlur(cv2.resize(grey, (max(16, round(grey.shape[1] * scale)), max(16, round(grey.shape[0] * scale))), interpolation=cv2.INTER_AREA), (5, 5), 1.2)
    found, described = cv2.ORB_create(350, scaleFactor=1.25, nlevels=6).detectAndCompute(cv2.createCLAHE(2.0, (6, 6)).apply(small), None)
    return np.float32([point.pt for point in found or ()]), described


def the_same_scan(first, second) -> int:
    """How many points of two photos fall on each other after one shift, one size and a small turn. A crop, a newspaper's print and a retouched copy
    of one photo: 24 and more. Two photos of one captain, two views of one ship: at most 8 (9,000 pairs, 30 December 2026). The hash
    said of a deck of the Titanic and its print in a Dutch paper that they are two, and both stood in one scene."""
    import cv2
    import numpy as np
    (here, mine), (there, its) = first, second
    if mine is None or its is None or min(len(here), len(there)) < 25:
        return 0
    pairs = [pair[0] for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(mine, its, k=2) if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance]
    if len(pairs) < 10:
        return 0
    move, agree = cv2.estimateAffinePartial2D(here[[pair.queryIdx for pair in pairs]], there[[pair.trainIdx for pair in pairs]], method=cv2.RANSAC, ransacReprojThreshold=5)
    if move is None:
        return 0
    size, turn = float(np.hypot(move[0, 0], move[0, 1])), abs(float(np.degrees(np.arctan2(move[1, 0], move[0, 0]))))
    return int(agree.sum()) if 0.45 < size < 2.2 and turn < 8 else 0


def same_shot(first, second, apart: int) -> bool:
    """Two scans or crops of one photo, by their small grey pictures and how far their hashes are apart. The couple before their car stood under
    the first sentence and again under the second: two scans, 11 bits apart. Measured on 150 photos, 29 December 2026: the same shot 0.95 (a crop,
    31 bits apart) and 0.76 (11 bits); two views of one island 0.92 (27 bits), two bombers 0.84 (14 bits)."""
    if apart > NEAR_HASH and min(first.std(), second.std()) < 12:
        return False   # A nearly empty picture is like every other.
    how = alike(first, second)
    return how >= ALIKE or apart <= NEAR_HASH and how >= HALF_ALIKE


def same_within(kind: str) -> int:
    """How far apart two dHashes may be for one picture. Two pages of one diary look alike to it and say different things."""
    return SAME_PAGE if kind == 'document' else SAME_PICTURE


def hamming(first: int, second: int) -> int:
    return bin(int(first) ^ int(second)).count('1')


def is_grayscale(picture) -> bool:
    import numpy as np
    small = np.asarray(picture.convert('RGB').resize((96, 96)), dtype=np.int16)
    spread = small.max(axis=2) - small.min(axis=2)
    return float(np.percentile(spread, 90)) < 24


def read_picture(body: bytes, content_type: str = ''):
    """Bytes -> an RGB PIL picture capped at MAX_SIDE; ValueError when it is not a readable picture."""
    from PIL import Image
    kind = str(content_type or '').split(';')[0].strip().casefold()
    if kind and kind not in IMAGE_TYPES:
        raise ValueError(f'not a picture ({kind})')
    if len(body) > MAX_IMAGE_BYTES:
        raise ValueError('too large')
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(body)) as header:
                width, height = header.size
            if width * height > MAX_PIXELS:
                raise ValueError(f'too many pixels ({width}x{height})')
            Image.open(io.BytesIO(body)).verify()
            picture = Image.open(io.BytesIO(body))
            if picture.format == 'JPEG' and max(width, height) > MAX_SIDE:
                picture.draft('RGB', (MAX_SIDE, MAX_SIDE))   # Decode a big JPEG at a reduced size.
            picture.load()
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - any decoding failure means: not usable
        raise ValueError(f'unreadable picture ({type(exc).__name__})') from None
    if getattr(picture, 'n_frames', 1) > 1:
        picture.seek(0)
    picture = to_rgb(picture)
    if max(picture.size) > MAX_SIDE:
        picture.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return picture


def to_rgb(picture):
    """Any mode to RGB that looks right: 16- and 32-bit greyscale scans scaled to 8 bits (not clipped to white),
    transparency on white paper (not black), palettes and CMYK converted."""
    import numpy as np
    from PIL import Image
    mode = picture.mode
    if mode in ('I;16', 'I;16L', 'I;16B', 'I;16N', 'I', 'F'):
        pixels = np.asarray(picture, dtype=np.float64)
        low, high = float(np.percentile(pixels, 0.5)), float(np.percentile(pixels, 99.5))
        if high <= low:
            low, high = float(pixels.min()), float(pixels.max()) or 1.0
        if high > 255 or mode == 'F':
            pixels = (pixels - low) / max(high - low, 1e-6) * 255.0
        return Image.fromarray(np.clip(pixels, 0, 255).astype('uint8'), 'L').convert('RGB')
    if mode in ('RGBA', 'LA', 'PA') or (mode == 'P' and 'transparency' in picture.info) or \
            (mode in ('L', 'RGB') and 'transparency' in picture.info):
        rgba = picture.convert('RGBA')
        paper = Image.new('RGB', rgba.size, (255, 255, 255))
        paper.paste(rgba, mask=rgba.getchannel('A'))
        return paper
    return picture.convert('RGB')


class Cache:
    """outputs/archive_cache/<sha1 of the original file URL>.jpg and .json (licence record, safety, scores). A
    picture blocked by the safety check keeps only its sidecar: it is never written to disk."""

    def __init__(self, folder: Path = CACHE_DIR):
        self.folder = Path(folder)

    def name(self, key: str) -> str:
        return hashlib.sha1(key.encode('utf-8')).hexdigest()

    def paths(self, key: str) -> tuple[Path, Path]:
        name = self.name(key)
        return self.folder / f'{name}.jpg', self.folder / f'{name}.json'

    def load(self, key: str) -> tuple[object, dict] | None:
        from PIL import Image
        image, side = self.paths(key)
        if not side.is_file():
            return None
        try:
            data = json.loads(side.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get('blocked'):
            return None, data
        if not image.is_file():
            return None
        try:
            with Image.open(image) as opened:
                return opened.convert('RGB'), data
        except OSError:
            return None

    def save(self, key: str, picture, data: dict) -> str:
        """Write the picture (if any) and the sidecar, each through a unique temporary file (two videos planned at
        once never share one). Raises OSError when the disk refuses."""
        import uuid
        self.folder.mkdir(parents=True, exist_ok=True)
        image, side = self.paths(key)
        if picture is not None:
            temporary = image.with_name(f'{image.stem}.{uuid.uuid4().hex}.part')
            try:
                picture.save(temporary, 'JPEG', quality=92)
                temporary.replace(image)
            finally:
                temporary.unlink(missing_ok=True)
        self._write(side, data)
        return str(image) if picture is not None else ''

    @staticmethod
    def _write(side: Path, data: dict) -> None:
        import uuid
        temporary = side.with_name(f'{side.stem}.{uuid.uuid4().hex}.part')
        try:
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
            temporary.replace(side)
        finally:
            temporary.unlink(missing_ok=True)

    def update(self, key: str, **values) -> None:
        image, side = self.paths(key)
        try:
            data = json.loads(side.read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                return
            data.update(values)
            self._write(side, data)
        except (OSError, ValueError):
            return



# ----- real pictures first: tiers, places that do not age, landmarks, frames ---------------------------------------

# Kinds of landmark a viewer recognises. A picture from a neighbour category or a stock library that names one is
# ANOTHER lighthouse, castle or church than the story's: it is never shown as fill (other_landmark).
LANDMARK = re.compile(
    r"\b(?:lighthouses?|light house|leuchtt\w+|phares?|castles?|ch[âa]teaux?|church(?:es)?|kirk|chapels?|cathedrals?|"
    r"abbeys?|priory|monaster\w+|palaces?|towers?|bridges?|monuments?|memorials?|statues?|standing stones?|"
    r"stone circles?|brochs?|forts?|fortress\w*|windmills?|temples?|mosques?|museums?|hotels?|distiller\w+|"
    r"town halls?)\b", re.I)
# A graveyard or a house of a faith the story does not have: a Jewish cemetery in Bavaria was the grave of the Bordens of Massachusetts.
A_FAITH = re.compile(r"\b(?:jewish|j[\u00fcu]e?disch\w*|juif|juive|israelit\w*|hebrew|synagog\w*|muslim|moslem|islam\w*|mosques?|hindu\w*|buddh\w*|shinto|sikh\w*|"
                     r"taoist|daoist|orthodox)\b", re.I)
# A named ship ("MV Hebrides", "HMS Hood"): case-sensitive, on the title as written.
SHIP_NAME = re.compile(r"(?<![A-Za-z])(?:MV|MS|SS|HMS|RMS|TSS|PS|HMY|MT|FV|RV|USS|NLV|THV|SY|TS)\s+[A-Z][a-z]")
# Part of a building, not the building: a stock photo of a lighthouse's lens or stair is no recognisable landmark.
DETAIL = re.compile(r"\b(?:lens|lenses|fresnel|lamps?|lanterns?|bulbs?|stairs?|staircases?|stairways?|spiral|steps?|"
                    r"interiors?|inside|windows?|doors?|doorways?|rooms?|handrails?|railings?|details?|close-?ups?|"
                    r"mechanisms?|gears?|optics?|prisms?)\b", re.I)
# Words that make a picture one of people or of an event, or a copy of a thing: it shows a day, not a place, so the
# date rule stays (timeless).
OF_A_DAY = re.compile(
    r"\b(?:replicas?|reconstruct\w*|re-?enact\w*|mock-?ups?|models?|exhibits?|exhibitions?|anniversar\w+|"
    r"ceremon\w+|funerals?|expeditions?|search(?:es|ers|ing)?|rescue\w*|visits?|visitors?|opening of|unveiling|"
    r"parades?|processions?|wedding\w*|crews?|keepers?|staff|workers?|famil(?:y|ies)|children|men|women|man|woman|"
    r"portraits?|selfie|tourists?|wreck(?:s|age)?|aftermath|damage|fires?|floods?|storm of|disasters?)\b", re.I)
# What the uploader says of the upload: sixteen photos of empty dunes were "a group", their club's name.
UPLOADED = re.compile(r"\bthis (?:work|file|image|photo\w*|picture) (?:was|has been|is) (?:uploaded|donated|created|made available)\b[^.]*\.?|"
                      r"\buser group\b|\bfeel free\b[^.]*\.?", re.I)
PLACE_KINDS = ('photo', 'map')
# What the picture check (SigLIP) sees in a modern photo of an old place although its title says nothing: the title was "southward
# view from the lighthouse", the viewer saw a helicopter pad with a big H. (name, what is asked, from this logit on). Measured
# on 102 photos of one island: the pad -7.1 (next -9.1), the aerials -8.1 (next -11.3), hikers -3.1 and -7.3 (next -9.6), a boat
# full of visitors -3.7 (next -6.4).
MODERN_SEEN = (('a helicopter landing pad', 'a photo of a helicopter landing pad with a letter H', -8.0),
               ('television aerials', 'a photo of a television antenna on a mast', -9.5),
               ('modern walkers', 'a photo of hikers in modern outdoor jackets', -8.3),
               ('a motor boat', 'a photo of a motor boat', -5.0),
               # A road with yellow lines lay before the ambush of 1934: -3.8 and -2.0, a wet highway of 2019 -7.9 and -3.7; 17 dirt roads at most
               # -5.8 and -4.9, a road of 1929 -8.0 and -4.3 (29 December 2026).
               ('a modern road', 'a photo of a paved road with yellow or white lines painted on it', -5.0), ('a modern road', 'a photo of an asphalt highway', -4.0),
               ('a modern building', 'a photo of a modern building at night with neon lights', -6.0))   # A chip factory by moonlight, -2.8, over a bomber of 1943.
MODERN_BEFORE = 1950       # Only a story from before this year is hurt by them.
# An animal is what the viewer looks at, wherever it sits: seals on a rock while the captain gives an order.
ANIMALS = re.compile(
    r"\b(?:seals?|gannets?|gulls?|shags?|puffins?|cormorants?|terns?|fulmars?|guillemots?|razorbills?|petrels?|kittiwakes?|"
    r"geese|goose|ducks?|swans?|eagles?|owls?|birds?|sea ?birds?|whales?|dolphins?|porpoises?|otters?|fish|crabs?|sheep|"
    r"lambs?|rams?|cows?|cattle|bulls?|goats?|pon(?:y|ies)|horses?|dogs?|cats?|deer|stags?|rabbits?|hares?|foxes|fox|"
    r"wol(?:f|ves)|bears?|snakes?|spiders?|insects?|butterfl(?:y|ies)|bees?)\b", re.I)
# A place shot (ArchiveFinder._place_shots): what a line's picture may not be about, because the thing itself must be seen.
INDOORS = re.compile(
    r"\b(?:rooms?|bedrooms?|kitchens?|beds?|bunks?|blankets?|doors?|doorways?|gates?|halls?|hallways?|corridors?|stairs?|staircases?|"
    r"tables?|desks?|clocks?|watch(?:es)?|lamps?|lanterns?|candles?|fireplaces?|grates?|hearths?|stoves?|ash(?:es)?|pots?|pans?|"
    r"plates?|cups?|chairs?|coats?|boots?|shoes?|oilskins?|clothes|cloth|slates?|chalk|letters?|pens?|hands?|fingers?|pages?|"
    r"papers?|books?|diar(?:y|ies)|calendars?|telegraphs?|telegrams?|tailors?|indoors|inside|interiors?|windows?|offices?|"
    r"portraits?|faces?|newspapers?|documents?|knives|knife|guns?|bottles?|keys?|tools?|ropes?|bones?|graves?)\b", re.I)
BY_NIGHT = re.compile(r"\b(?:nights?|midnight|dusk|dark(?:ness)?|moon(?:light|lit)?|stars|beams?|lamplight)\b", re.I)
STORMY = re.compile(r"\b(?:storm\w*|(?:sand|dust) ?storms?|(?:blowing|wall of|driving|flying) (?:sand|dust)|gales?|hurricane|tempest|blizzard|snow\w*|fog\w*|lightning|(?:huge|giant|big|violent|crashing) (?:\w+ )?waves?)\b", re.I)
DUST_STORM = re.compile(r"\b(?:(?:sand|dust) ?storms?|haboobs?|(?:blowing|wall of|driving|flying) (?:\w+ )?(?:sand|dust))\b", re.I)
WRITING = re.compile(r"\b(?:plaques?|inscriptions?|signs?|notices?|memorials?|gravestones?|fig(?:ure)?s?\.? ?\d+)\b", re.I)
A_PAGE = re.compile(r"\b(?:census|posters?|id order|order no|certificates?|obituar(?:y|ies)|handbills?|leaflets?)\b", re.I)   # A census list was the second view of an apartment.
A_BOOK = re.compile(r"\b(?:books? (?:published|from|by|about|covers?)|title pages?|\d{4} books)\b", re.I)   # By its categories: "The Holmes - Pitezel Case", "1896 books from the United States".
STAIRS_OUTSIDE = re.compile(r"\b(?:stairs?|staircases?|gates?)\b(?=.*\b(?:cliffs?|sea|shore|coast|hills?|landing|beach|harbour|rocks?|garden)\b)", re.I)
DARK_THING = re.compile(r"\bdark (?=(?:\w+ )?(?:clouds?|rocks?|cliffs?|stones?|hills?|trees|woods?)\b)", re.I)


SAID_OUTSIDE = re.compile(r"\b(?:boats?|ships?|landings?|islands?|cliffs?|sea|shores?|rocks?|hills?|paths?|beach(?:es)?|harbou?rs?|woods?|forests?|rivers?|"
                          r"lakes?|roads?|fields?|mountains?|valleys?|villages?|streets?|farms?|garden|yard|ashore)\b", re.I)
LONG_RUN = 4                # Lines in a row without a real picture (mixer.MAX_AI_RUN): one more, and a photo of the place breaks the run.


def by_day_outside(scene: str) -> bool:
    """This picture is set out of doors, by day, in no storm, and shows no object that must be seen itself. A stair going down a cliff is
    outside, and dark clouds are not the night."""
    text = DARK_THING.sub('', STAIRS_OUTSIDE.sub('', scene))
    return bool(scene) and not any(rule.search(text) for rule in (INDOORS, BY_NIGHT, STORMY))


IN_A_ROOM = re.compile(r"\b(?:cockpit|cabin|inside|interior|tents?|rooms?|hands?|offices?|huts?)\b", re.I)


def on_open_ground(scene: str) -> bool:
    """May the ground of this scene be shown for a moment? By day out of doors, and in a desert at any hour (a real dune is darkened for the
    night: scene_look.night), whatever small thing lies there: a cloth on the sand is not in a room."""
    return by_day_outside(scene) or bool(A_DESERT.search(scene or '')) and not STORMY.search(scene) and not IN_A_ROOM.search(scene)


# A light in the dark is what such a picture is about: "a signal flare goes up, and then another one" was said over an empty dark dune.
A_LIGHT = re.compile(r"\b(?:signal flares?|flares? (?:hang\w*|ris\w*|burst\w*|burn\w*|fall\w*|in the)|fireworks?|explosions?|searchlights?)\b", re.I)
OPEN_SAND, OPEN_SAND_FLOOR = 'empty sand dunes in the open desert', -2.5   # Real dunes -0.5 to -2.1; the Nile's bank -2.9, tourists -7, a ruin -12.


# A pair of boots with the toes pointing north was told over an empty dune, a parachute held down with stones over another one: real, and
# nothing of what was said (29 December 2026, a story that was 92% real). What a line's picture is OF is shown, while enough of the video stays real.
THINGS_FLOOR = 0.78        # Never under this share of the speaking time: the owner's rule is 70%, and the finished edit has a few percent more.
EMPTY_LABEL, EMPTY_SEEN = 'a photo of an empty landscape with nothing in it', -7.0   # Dunes, skies, a desert from space -2.0 to -6.1; all others under -7.6.
THING_SURE = -4.6          # A library photo asked for by its thing's name: the right ones -2.8 to 4.5, all others under -6.9 (82 photos, 22 things).
THING_SEEN = -7.5          # Boots, a canteen, footprints on photos of empty sand: -9.4 and less. Over this the thing may well be in the photo.
_LAND = (r"(?:dunes?|deserts?|sands?|sand seas?|plains?|gravel|seas?|oceans?|sky|skies|horizons?|sunrises?|sunsets?|sun|sunlight|moon\w*|stars?|clouds?|wind|waves?|surf|ridges?|hills?|hillsides?"
            r"|mountains?|slopes?|summits?|peaks?|coasts?|coastlines?|shores?|beach(?:es)?|cliffs?|rocks?|forests?|woods|trees?|jungles?|rivers?|lakes?|fields?|snow\w*|ice|glaciers?|fog|mist|storms?|rain"
            r"|roads?|paths?|landscapes?|valleys?|canyons?|islands?|night|dusk|dawn|darkness|light|inland|airfields?|towns?|city|cities|villages?|harbou?rs?|ports?|county|stations?)")
LAND_ONLY = re.compile(rf'\b{_LAND}\b', re.I)
_WHERE = re.compile(rf"(?:(?:[A-Z][\w'\u2019.-]*|{_LAND}|the|of|at|in|over|above|near|off|and|early|late|high|deep|very|far)(?:\s+|$))+")
_HEAD_ENDS = re.compile(r"\s+(?:(?:with|in|on|at|under|beneath|below|beside|from|across|over|above|against|before|behind|through|into|near|by|for|around|between|towards?|half|side)\b"
                        r"|\w+ing (?=(?:a|an|the|away|across|over|down|up|back|low|high|his|her|their|to)\b)|(?:laid|placed|left|set|spread|weighted|crossing|wearing|carrying|covering|holding) ).*$"
                        r"|(?:\s+(?:standing|lying|sitting|resting|hanging|ending|leaning|waiting|walking|crouching|sleeping|kneeling|moving|slumped|faded))+$", re.I)
# What the painter does not do well: a plane of a certain type (it painted an airliner on a beach for the wreck of a B-24), a room full of dials, a hand that does something.
UNPAINTED = re.compile(r"\b(?:planes?|bombers?|aircraft|air(?:liner|ship)s?|b-?\d\d\w?|ships?|vessels?|boats?|trains?|locomotives?|trucks?|cars?|wreck\w*|cockpits?|engines?|propellers?|radios?|antennas?"
                       r"|instruments?|dials?|maps?|charts?|pages?|documents?|newspapers?|letters?|photographs?|portraits?|hands?|fingers?|(?<!dune )(?<!rock )(?<!cliff )faces?|child(?:ren)?|boys?|girls?|bab(?:y|ies)|bod(?:y|ies)|flares?)\b", re.I)
SMALL_PEOPLE = re.compile(r'\b(?:silhouettes?|distant|far[- ]off|tiny|from behind|figures?)\b', re.I)
ANYBODY = re.compile(r"\b(?:airm[ae]n|m[ae]n|wom[ae]n|people|soldiers?|sailors?|keepers?|hikers?|climbers?|crew|figures?|part(?:y|ies)|searchers?|somebody|villagers?|guards?|officers?|gunners?|pilots?|silhouettes?)\b(?!['\u2019])", re.I)


def thing_of(picture: str) -> str:
    """What a line's picture is of, when that is a thing (or small people far off) and no scenery: "April 1943, Libyan Desert, an empty pair of flight
    boots placed neatly together on open sand" is of "an empty pair of flight boots". '' for scenery, and for what is not painted well."""
    parts = [part.strip() for part in str(picture or '').split(',') if part.strip() and not re.search(r'\b(?:1[5-9]|20)\d\d', part)]
    while len(parts) > 1 and _WHERE.fullmatch(parts[0]):
        parts.pop(0)
    if not parts or _WHERE.fullmatch(parts[0]):
        return ''
    if len(parts) > 1 and len(parts[0].split()) < 3:   # "A tangled, partly opened parachute lying on gravel".
        parts[:2] = [f'{parts[0]} {parts[1]}']
    head = _HEAD_ENDS.sub('', _HEAD_ENDS.sub('', parts[0])).strip()
    if len(head.split()) < 2 or LAND_ONLY.search(head) or UNPAINTED.search(f'{parts[0]} {" ".join(parts[1:2])}'):
        return ''
    return '' if ANYBODY.search(head) and not SMALL_PEOPLE.search(picture) else head


def ground_of(line: Line) -> tuple[Line, float]:
    """The line, asked for the ground it happens on and not for the thing that lies there, and how much a photo must look like it. Asked for "a life
    vest on gravel in the Libyan Desert", its category gave pieces of desert glass, ruins of a monastery and a colonel."""
    return (replace(line, picture=OPEN_SAND), OPEN_SAND_FLOOR) if A_DESERT.search(line.picture or '') else (line, CUTAWAY_FLOOR)


PEOPLE_BACK = 8            # Lines (a minute and more) between two showings of the same photo of the story's people.
SAYS_MEN = re.compile(r"\b(?:airmen|crew(?:men)?|men|soldiers|sailors|keepers|hikers|climbers|students|passengers|family|group)\b", re.I)
PLACE_SHOT_FLOOR = -13.0   # A real photo of the place under a line that shows something else there may look this unlike it...
CUTAWAY_FLOOR = -8.0        # The ground a line is set on, as its second picture, need not look like the very scene that was to be painted.
LONG_PLACE = 22             # And one of this many (eight seconds) not on one view of a place, while there are others (_people_views).
LONG_PERSON = 28            # A line of this many words (ten seconds) does not stand on one photo of people alone (_people_views).
FOUND_LINE = r'\b(?:finds?|found)\W+(?:\w+\W+){{0,2}}{0}\b|\b{0}\W+(?:\w+\W+){{0,2}}(?:died|dies|dead|killed|survived|alive)\b'   # "they find Rip", "Rip probably died".
INTRODUCED = r'\bcall(?:s|ed)?\W+(?:him\W+|her\W+)?{0}\b'   # "a sergeant they call Rip".
PEOPLE_APART, PEOPLE_YOUNGER = 3, 15   # A line about the story's people gets a photo of them when none was given in the two before it; so many years younger at most (_the_people).
TOLD_FIRST = 0.3
HIS_FACE_FIRST = 0.2
MEETS_FIRST = 0.25
AGAIN_FURTHER = 5
CAR_CLEARER = 3.0          # SigLIP: how much less a photo of the car may look like the line than the best one of it.
AS_GOOD = 0.12             # A photo that was not shown yet is taken before one shown already, when it is at most this much less sure.
FACE_PHOTOS = 4            # So many photos of one person take turns when he is named (_faces).
FACE_TIMES, FACE_APART = 3, 4   # How often one man alone is shown when he is named, and how many lines apart (_faces).
MORE_VIEWS = 2             # Other photos of the place a line may bring along: one view held for 13 seconds is a slide show.
PLACE_SHOT_MORE = 0.03     # ...and they are only given until the real share is this much over REAL_TARGET.
# What a photographer names in a picture of an old place that was not there in the story's time: a modern photo of
# the island may stand in a story of 1900, its helipad may not (modern_sight).
MODERN_SIGHT = re.compile(
    r"\b(?:helipads?|heliports?|helicopters?|solar(?: panels?)?|wind ?turbines?|turbines?|car ?parks?|cars?|vans?|"
    r"lorr(?:y|ies)|trucks?|bus(?:es)?|motor\w*|aircraft|aeroplanes?|airplanes?|jets?|drones?|satellite\w*|"
    r"radars?|antennas?|aerials?|pylons?|webcams?|cctv|ribs?|speedboats?|dingh(?:y|ies)|kayaks?|yachts?|cruise|"
    r"visitor centres?|cement|refiner(?:y|ies)|pipelines?|petrol stations?|gas stations?|oil ?fields?|irrigat\w*|pivots?|highways?|photovoltaics?|power ?lines?|signs?|signposts?|interpretation|wheelie|generators?|portakabins?|projets?|new valley project)\b", re.I)


# ...unless the story is of a time that had them: in the story of a bomber of 1943, "aircraft" is what it is about.
KNOWN_SINCE = ((re.compile(r"aircraft|aeroplanes?|airplanes?", re.I), 1912), (re.compile(r"cars?|vans?|lorr(?:y|ies)|trucks?|bus(?:es)?|motor\w*", re.I), 1912),
               (re.compile(r"generators?|aerials?|antennas?|pylons?|turbines?", re.I), 1930), (re.compile(r"radars?", re.I), 1940),
               (re.compile(r"jets?|helicopters?", re.I), 1950))
MACHINE = re.compile(r"\b(?:aircraft|aeroplane|airplane|airliner|plane|bomber|fighter|airship|zeppelin|flight \d+|ship|steamship|steamer|ss|rms|uss|hms|mv|"
                     r"submarine|yacht|schooner|brigantine|barque|trawler|ferry|liner|train|locomotive)\b", re.I)
# What is left of it, or what stands in its memory.
AFTERMATH = re.compile(r"\b(?:wreck\w*|crash\w*|museum\w*|nmusaf|memorial\w*|monument\w*|diorama\w*|relics?|salvag\w*|recover\w*|exhibit\w*|"
                       r"discover\w*|debris|transferred|stained glass)\b", re.I)


# What a story's great moment leaves behind, in a photo's words and in a line's: the Eastland lay on her side under "she's tied up between
# Clark and LaSalle", eight lines before she rolls over, and stood upright at a pier while men climbed out of her portholes.
SHOWS_END = re.compile(r"\b(?:capsiz\w*|overturn\w*|upside[- ]down|(?:on(?:to)?|over on) (?:its|her|their|the) side|rolls? over|rolled over|sinks?|sank|sunk(?:en)?|"
                       r"sinking|wreck\w*|crash\w*|burn(?:s|ed|t|ing)|ruins|explo(?:des?|ded|ding|sions?)|collaps\w*|derail\w*|disaster|aftermath)\b", re.I)
SHOWS_BEFORE = re.compile(r"\b(?:upright|(?:before|prior to) (?:the|her|its|their) (?:disaster|accident|crash|sinking|fire|capsizing|loss|wreck|collapse|explosion))\b", re.I)


def turning_line(lines: list[Line]) -> int | None:
    """The first line in which it happens (SHOWS_END), or None. A first line that opens with the great moment does not count: the story
    goes back to the morning after it."""
    found = [line.index for line in lines if SHOWS_END.search(f'{line.say} {line.picture}')]
    return next((index for index in found if index >= 3), found[-1] if found else None)


def machine_story(plan: dict) -> bool:
    """The story is about a plane, a ship or a train, by its article's or topic's name ("Lady Be Good (aircraft)")."""
    return bool(MACHINE.search(' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'keyword'))))


# The found wreck in ten of its own pictures (29 December 2026): the eight that show it scored -2.6 to 1.1 on the first text, its propeller, wheel
# and window behind glass in a museum -7.0 to -12.0, a painting of its flight -4.6. The whole wreck in its desert -2.0 to 1.0 on the second,
# a turret or the inside -4.4 to -9.2.
WRECK_TEXTS = ('the wreck of {name}, broken {thing}', 'a photo of a whole {thing} lying wrecked, seen from a distance')
WRECK_SEEN, WHOLE_WRECK, WRECK_WIDE = -4.0, -3.0, 900


def machine_word(plan: dict) -> str:
    """What the lost machine of a story is, in a word a picture model knows."""
    text = ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'keyword'))
    return 'ship' if A_SHIP.search(text) else 'train' if re.search(r'\b(?:train|railway|railroad|locomotive|rail)\b', text, re.I) else 'airplane'


# Commons tells ships of one name apart in brackets: "Eastland (ship, 1903)" is the story's, "USS Eastland (APA-163)" is a transport of 1945,
# and it stood in a story of 1915 in colour; "Waratah (tugboat, 1902)" is not the liner that vanished (28 December 2026).
A_SHIP = re.compile(r"\b(?:ship|steamship|steamer|ss|rms|uss|hms|mv|submarine|yacht|schooner|brigantine|barque|trawler|ferry|liner|vessel)\b", re.I)
SHIP_MARK = re.compile(r"[A-Z]{1,4}-?\d{1,4}[A-Z]?|[A-Za-z][\w ./-]*, ?(?:c\. ?|circa )?(?:1[5-9]|20)\d\d|(?:1[5-9]|20)\d\d")
ALL_OF_A_NAME = re.compile(r"\b(?:ships|vessels|aircraft|people|places) (?:named|called|by name)\b", re.I)


def ship_marks(text: str, plan: dict) -> list[str]:
    """What stands in brackets right behind the story's ship's name in a title or a category: "ship, 1903", "apa-163"."""
    name = re.sub(r'\s*\([^)]*\)\s*$', '', str(plan.get('wiki_title') or '')).strip()
    name = re.sub(r'^(?:SS|RMS|USS|HMS|HMAS|HMCS|MV|MS|SV|USCGC)\s+', '', name)
    if len(name) < 3:
        return []
    found = re.findall(rf'(?<!\w){re.escape(name)}\s*\(([^)]*)\)', str(text), re.I)
    return [mark.strip().casefold() for mark in found if SHIP_MARK.fullmatch(mark.strip())]


def another_ship(texts, plan: dict, own: str = '') -> bool:
    """A picture (its title and categories) or a category (its name) of another ship that only shares the name of the story's. own: the
    story's own Commons category. A picture that carries the story's own mark is the story's, whatever else it carries."""
    about = ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'keyword'))
    if not (A_SHIP.search(about) or re.search(r'\(\w*(?:ship|schooner|brigantine|barque|yacht|steamer)\w*, ', own)):
        return False
    marks = {mark for text in texts for mark in ship_marks(text, plan)}
    ours = {*ship_marks(own, plan), *ship_marks(plan.get('wiki_title') or '', plan)}
    if not marks or marks & ours:
        return False
    if ours:
        return True
    years = story_years(plan)
    built = [int(year) for mark in marks for year in re.findall(r'(?:1[5-9]|20)\d\d$', mark)]
    return bool(years and built) and min(built) > max(years) or not built and not re.search(r'\b(?:USS|HMS|HMAS|HMCS|submarine)\b', about)


# What is left of the people of a story: for the lines that say so. "Remains of five crew members", flags over them in the sand, stood 17 seconds
# into the Lady Be Good's story, where "Rip gets to Libya with a brand new crew" (29 December 2026, when such words had stopped ruling a photo out).
SHOWS_DEAD = re.compile(r"\b(?:remains|bod(?:y|ies)|coffins?|caskets?|funerals?|burials?|buried|graves?|graveyard|gravestones?|tombs?|tombstones?|headstones?|"
                        r"cemeter\w*|mourn\w*|autopsy|skeletons?|skulls?|bones|death|dead|executions?|executed|hanging of|gallows|electric chair|guillotin\w*)\b", re.I)
TELLS_DEAD = re.compile(r"\b(?:remains|bod(?:y|ies)|coffins?|caskets?|funerals?|burial|bur(?:y|ied|ies)|graves?|tombs?|cemeter\w*|dead|dies?|died|dying|deaths?|"
                        r"kill(?:s|ed|ing)?|murder\w*|drown(?:s|ed)?|bones|skeletons?|hang(?:s|ed|ing)?|execut\w*|gallows|noose|electric chair|guillotin\w*)\b", re.I)


ITS_THING = re.compile(r"^\W*(?:(?:the|a|an)\s+)?(?:[\w'’-]+\s+){0,2}?([\w'’-]{3,})\s+(?:(?:with|in|on|from|by) which|where|used (?:by|to|in|for)|found (?:in|by|with))\b", re.I)


def the_thing_told(candidate: Candidate, line: Line) -> bool:
    """The very thing of the story this sentence speaks of, by a title that begins with it: "The Spade with which Holmes Buried Alice and Nellie" under
    "he asks the man next door if he can borrow a spade". Its title tells the end; the spade does not."""
    found = ITS_THING.match(clean_title(candidate.title)) if tier_of(candidate) == 'own' else None
    return bool(found) and re.search(rf"\b{re.escape(stem(found.group(1).casefold()))}\w{{0,2}}\b", plain(line.say)) is not None


def shows_the_dead_early(candidate: Candidate, line: Line, plan: dict) -> bool:
    """A photo of what is left of the story's people (its title says so), on a line that neither tells of the dead nor plays after the story's years."""
    if tier_of(candidate) != 'own' or not SHOWS_DEAD.search(clean_title(candidate.title)) or the_thing_told(candidate, line):
        return False
    if plan.get('ends_at') is not None and line.index >= plan['ends_at'] and not machine_story(plan):
        return False   # The end has begun: "it's over in sixteen seconds" says no such word.
    years = story_years(plan)
    return not (years and line.years and max(line.years) > max(years) + 1) and not TELLS_DEAD.search(line.say)


# The end of a story about people. The car they were shot in, photographed in a casino in 2013, stood under "the police take him away for
# stolen cars", four years and thirty-four sentences before it (29 December 2026).
SHOT_IN_IT = re.compile(r"\b(?:death car|bullet[- ]?(?:holes?|riddled)|riddled|ambush\w*|shoot-?out|shot (?:dead|to death))\b", re.I)
A_VEHICLE = re.compile(r"\b(?:cars?|automobiles?|trucks?|vehicles?|\w+mobile|model [a-z\d]{1,3}|v-?8|ford|buick|chevrolet|dodge|packard|cadillac|studebaker|oldsmobile)\b", re.I)
ENDS_LINE = re.compile(rf"{TELLS_DEAD.pattern}|\b(?:bullets?|riddled|ambush\w*|shots?|shoot\w*|gunfire|gravestones?)\b", re.I)
AMBUSH_BEFORE = 6          # So many lines before the end the place where it happens may be seen: the road, the bushes.


def ending_line(lines: list[Line]) -> int | None:
    """Where the end of a story about people begins: the first of the last lines that speak of a death or of shooting, with no long gap between
    them. None when the last third has no such line."""
    found = [place for place, line in enumerate(lines) if ENDS_LINE.search(f'{line.say} {line.picture}')]
    if not found or found[-1] < len(lines) * 2 / 3:
        return None
    first = found[-1]
    for place in reversed(found[:-1]):
        if first - place > 4:
            break
        first = place
    return lines[first].index


def shows_their_end(candidate: Candidate, line: Line, plan: dict) -> bool:
    """A photo of the car they died in, or of the place, long before the story comes to it."""
    ends = plan.get('ends_at')
    if ends is None or tier_of(candidate) != 'own' or line.index >= ends or machine_story(plan) or kind_of(candidate) not in ('photo', 'portrait'):
        return False
    if its_own_name(line, candidate, plan):
        return False   # "The Red Crown": its photo was kept back, because it says there was a shoot-out there. That is this very scene.
    years, title = story_years(plan), clean_title(candidate.title)
    words = f"{title} {' | '.join(candidate.categories)}"
    if SHOT_IN_IT.search(f'{words} {candidate.description[:300]}'):
        return not (re.search(r'\bambush\w*', words, re.I) and not A_VEHICLE.search(title) and line.index >= ends - AMBUSH_BEFORE
                    and (candidate.year is None or not years or candidate.year <= max(years) + 1))
    return bool(A_VEHICLE.search(title) and candidate.year is not None and years and candidate.year > max(years) + 1)


THE_WRECK = re.compile(r"\b(?:ship)?wreck(?:s|age|ed)?\b|\bunderwater\b|\b(?:sea|ocean) (?:floor|bed|bottom)\b", re.I)
# A drawing of an idea: Death as a teacher with the names of three disasters on his board stood as a second view of an empty grey sea.
AN_IDEA = re.compile(r"\b(?:cartoons?|caricatures?|death reaper|allegor\w*|satir\w*|personifications?)\b", re.I)
# Drawn, not photographed: of two pictures that say the line equally well the photo goes first (Ismay before the Senate).
IS_DRAWN = re.compile(r"\b(?:sketch(?:es|ed)?|drawings?(?![ -]?rooms?\b)|drawn|engrav\w+|illustrations?|lithograph\w*|woodcuts?|cartoons?|caricatures?|paintings?|painted|water ?colou?rs?|artworks?|tekening|dessin|gravure)\b", re.I)
PHOTO_FIRST = 0.12
GONE = re.compile(r"\b(?:(?:didn['\u2019]?t|did not|never|doesn['\u2019]?t) (?:make it|come (?:back|home|up)|survive)|never (?:came|comes) (?:back|home|up)|di(?:es|ed)|(?:is|was|['\u2019]s) (?:dead|gone|killed)|drown(?:s|ed)|freezes to death)\b", re.I)
GONE_APART = 3             # So many lines from his last picture (_who_is_gone). At five the small face four lines before left "Phillips didn't make it" to a chair.


def drawn(candidate: Candidate) -> bool:
    return bool(IS_DRAWN.search(f"{clean_title(candidate.title)} {candidate.description[:300]} {' | '.join(candidate.categories)}"))


A_TOWN = r"((?:[A-Z\u00c0-\u00de][\w.'\u2019-]+ ?){1,3})"
IN_A_TOWN = re.compile(rf"\b(?:in|of) {A_TOWN}(?:$|[,(]| in (?:the )?\d)|^{A_TOWN} in the (?:1[5-9]|20)\d")


def another_town(candidate: Candidate, line: Line) -> bool:
    """The sentence names its place, and this picture of something built (a hotel, a street) is filed under another town and says nothing of the
    first: a hotel in Chicago as a second look at "a house in Cincinnati, on Poplar Street", or at a spade in Toronto (30 December 2026). Open
    ground is nobody's town: half of all photos are filed "in" or "of" something ("Safari in Siwa" for the dunes of the Great Sand Sea), and this
    refused 300 to 500 of every 1000 as a second look."""
    text = candidate.text()
    built = f"{clean_title(candidate.title)} | {' | '.join(candidate.categories)}"
    if not line.places or not (IN_TOWN.search(built) or BUILT_THERE.search(built)) or any(all(re.search(rf'\b{re.escape(part[:5])}', text) for part in place.split()) for place in line.places):
        return False
    towns = [name for words in (clean_title(candidate.title), *candidate.categories) for found in IN_A_TOWN.findall(str(words)) for name in found if name]
    return any(not set(plain(name).split()) & COUNTRIES for name in towns)


def built_since(candidate: Candidate, plan: dict, years: list[int]) -> bool:
    """A building or a street of today in a story of long ago, which does not have the story's own name: the post office of 2016 where Holmes'
    hotel stood. The lighthouse of the story may be photographed today."""
    return bool(years) and max(years) < MODERN_BEFORE and not of_the_time(candidate, years) and not named_after(clean_title(candidate.title), story_names(plan)) and bool(
        BUILT_THERE.search(f'{clean_title(candidate.title)} {candidate.description[:200]}'))


def what_did_it(candidate: Candidate, line: Line, plan: dict) -> bool:
    """The end is told in the description alone, and the title is what the line's picture shows: "Titanic iceberg", "the iceberg suspected of having
    sunk the RMS Titanic", for the warnings about ice. Such a photo shows the danger and not the ship going down."""
    return (not SHOWS_END.search(clean_title(candidate.title)) and not re.search(r'\bafter\b', candidate.description[:300], re.I)
            and bool(names_the_thing(line, candidate, topic_words(plan), plan, shown=True)))


def too_early(candidate: Candidate, line: Line, plan: dict, told: list[int]) -> bool:
    """This picture of the lost plane or ship gives the end away on this line: it is of the wreck (its words say so, or it was
    taken after the loss), and the story comes to that in a later scene. A place does not change and a wreck is not a place: the
    cliffs of today may stand in 1900, a museum's bent propeller may not stand in the flight. told: every year the scenes play in."""
    years, turns = story_years(plan), plan.get('turns_at')
    if line.index < (plan.get('moments') or {}).get(candidate.key, -1) or shows_their_end(candidate, line, plan):
        return True
    if shows_the_dead_early(candidate, line, plan):
        return True   # Before the rule for the line's own people: "the crew" is who it shows, too.
    if tier_of(candidate) == 'own' and years and (candidate.year or 0) > max(years) + 1 and (plan.get('of_ship') or machine_story(plan)) \
            and THE_WRECK.search(f"{clean_title(candidate.title)} {' | '.join(candidate.categories)}") and not THE_WRECK.search(f'{line.say} {line.picture}') \
            and not (line.years and max(line.years) > max(years) + 1):
        return True   # The captain's bath tub at the bottom of the sea in 2004, under "Bride ends up under a boat that's floating upside down".
    if turns is not None and tier_of(candidate) == 'own':
        shown = f'{clean_title(candidate.title)} {candidate.description[:300]}'
        before = SHOWS_BEFORE.search(shown)
        if (before and line.index >= turns) or (not before and line.index < turns and SHOWS_END.search(shown) and not SHOWS_END.search(f'{line.say} {line.picture}')
                                                and not what_did_it(candidate, line, plan)):
            return True
    if tier_of(candidate) != 'own' or not years or not told or max(told) <= max(years) + 1 or not machine_story(plan):
        return False
    if line.years and max(line.years) > max(years) + 1 or of_story_person(line, candidate):
        return False
    words = f'{clean_title(candidate.title)} {candidate.description[:300]}'
    return bool(AFTERMATH.search(words)) or kind_of(candidate) == 'map' or not of_the_time(candidate, years)


def machine_type(names) -> str:
    """The Commons category of the machine's type, from the categories its own category is in ("Consolidated B-24 Liberator by
    name": Consolidated B-24 Liberator), or ''. Only a type with a number in it is one for certain."""
    for name in names or ():
        found = re.fullmatch(r"(.*\b[A-Z]{0,4}-?\d{1,4}[A-Z]?\b.*?) (?:by name|crash sites|by registration|by serial number)", str(name))
        if found and not re.search(r"\b(?:18|19|20)\d\d\b", found.group(1)):
            return found.group(1)
    return ''


def story_names(plan: dict) -> list[str]:
    """The proper words of the story's own name: its Wikipedia article's title (else its topic) without the words
    for a kind of thing ("Flannan Isles Lighthouse": flannan, isle). A Commons category that holds every one of them
    is named after the story's place."""
    # "Lady Be Good (aircraft)": what is in brackets tells articles apart, no picture's title says it.
    text = re.sub(r'\s*\([^)]*\)\s*$', '', str(plan.get('wiki_title') or '')) or str(plan.get('topic') or '')
    words = []
    for word in WORD.findall(text.casefold()):
        base = stem(word)
        if (word in STOP or base in STOP or base in GENERIC_TOPIC or word in VAGUE or LANDMARK.fullmatch(word)
                or MONTH.fullmatch(word) or len(base) < 3):
            continue
        words.append(base)
    return list(dict.fromkeys(words))


def place_named(plan: dict) -> str:
    """The place an article about a landmark is named after ("Flannan Isles Lighthouse": Flannan Isles), or ''. Commons
    keeps most photos of a place under its bare name, not under the building's."""
    title = re.sub(r'\s*\(.*?\)', '', str(plan.get('wiki_title') or ''))
    place = ' '.join(LANDMARK.sub(' ', title).split()).strip(' ,')
    return place if place and place != title.strip() and story_names(plan) else ''


def search_name(plan: dict) -> str:
    """The story's name as a photographer would write it under a picture, for a search: the place its article is named
    after ("Flannan Isles"), else the proper words of its name as they are spelled ("Villisca axe"), three at most."""
    place = place_named(plan)
    if place:
        return place
    names = story_names(plan)
    text = str(plan.get('wiki_title') or plan.get('topic') or '')
    words = [word for word in re.findall(r"[\w'’-]+", text) if stem(word.casefold()) in names]
    return ' '.join(list(dict.fromkeys(words))[:3]) or ' '.join(sorted(topic_words(plan))[:2]) or str(plan.get('topic') or '')


def own_elsewhere(candidate: Candidate, plan: dict, said: str = '') -> bool:
    """A picture from outside Commons is of the story's own place when its title holds every proper word of the
    story's name AND a second witness agrees: a tag or the description names it, its region or its country. A
    title alone may be a poem's ("flannan isle": a sailing boat off another lighthouse). said: what the story says; a title that names
    the story and a name out of its lines too ("Maplecroft, Lizzie Borden home after the murders") is such a witness itself."""
    names = story_names(plan)
    if not named_after(clean_title(candidate.title), names):
        return False
    witness, title = fold(f'{" ".join(candidate.tags)} {candidate.description}'), fold(clean_title(candidate.title))
    called = {fold(word) for word in re.findall(r"(?<=[a-z,;] )[A-Z][a-z]{4,}", said)} - set(names)   # Not the first word of a sentence.
    return (any(word in witness for word in [*(name for name in names if len(name) > 3), *region_words(plan)])
            or any(re.search(rf'\b{re.escape(word)}\b', title) for word in called))


def named_after(name: str, words: list[str]) -> bool:
    """A category (or a picture's text) holds every proper word of the story's name."""
    text = fold(str(name or '').replace('_', ' '))
    return bool(words) and all(re.search(rf'\b{re.escape(word)}', text) for word in words)


def story_landmark(plan: dict) -> str:
    """The kind of landmark the story is about ("lighthouse"), or ''."""
    found = LANDMARK.search(' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'title')))
    return stem(found.group(0).casefold()) if found else ''


def region_parts(plan: dict) -> list[str]:
    """The plan's region as named places, most local first, the country left out ("Flannan Isles, Outer Hebrides,
    Scotland": Flannan Isles, Outer Hebrides): a country's category is everything and nothing."""
    parts = [' '.join(part.split()) for part in re.split(r'[,;/]', str(plan.get('region') or '')) if part.strip()]
    if len(parts) > 1:
        parts = parts[:-1]
    return [part for part in parts if not set(part.casefold().split()) <= COUNTRIES and len(part) > 2]


PLACE_NAME = re.compile(r"[A-Z][\w'’.-]*(?:\s+(?:(?:of|the|de|la|del|do|da|di|du|el|al|en|on|upon)\s+)*[A-Z][\w'’.-]*)*")
NO_PLACE = {'in', 'on', 'at', 'then', 'over', 'above', 'near', 'inside', 'outside', 'back', 'the', 'a', 'an', 'off', 'under', 'aboard', 'from', 'to'}


def plan_places(plan: dict) -> list[str]:
    """The names in plan['places'] (strings, or dicts with a name). A told story writes its scenes there, "Soluch Field, then over
    Naples", "Libyan Desert, walking north": asked for whole, six of a video's eight requests found nothing. The country (the
    region's last part) is left out, as in region_parts."""
    out, land = [], [part.strip() for part in re.split(r'[,;/]', str(plan.get('region') or '')) if part.strip()]
    land = {fold(land[-1])} if len(land) > 1 else set()
    for place in plan.get('places') or []:
        name = place.get('name') if isinstance(place, dict) else place
        for part in re.split(r'[,;/]|\band\b', name) if isinstance(name, str) else ():
            for found in PLACE_NAME.findall(part):
                words = found.split()
                while words and words[0].casefold() in NO_PLACE:
                    words = words[1:]
                if words and fold(' '.join(words)) not in land and not set(fold(' '.join(words)).split()) <= COUNTRIES:
                    out.append(' '.join(words))
    return list(dict.fromkeys(out))


# A ground many lines stand on, and what Commons calls its category of a country ("Dunes of Libya", "Rivers of Brazil").
GROUNDS = {'dune': 'Dunes', 'desert': 'Deserts', 'jungle': 'Forests', 'forest': 'Forests', 'mountain': 'Mountains', 'river': 'Rivers', 'cliff': 'Cliffs',
           'glacier': 'Glaciers', 'lake': 'Lakes', 'swamp': 'Wetlands', 'cave': 'Caves', 'volcano': 'Volcanoes', 'canyon': 'Canyons'}
GROUND_LINES, GROUND_WALK = 3, 2  # Asked for from this many lines on, and at most so many of them.


def whole_nouns(line: Line) -> set[str]:
    """line.nouns, and what their stems were cut from: "dunes" is kept as "dun", "caves" as "cav"."""
    return {form for noun in line.nouns for form in (noun, f'{noun}e')}


# A place in the story's own time. Commons files its old photos by place and time: "1915 in Chicago", "Chicago in the 1910s",
# "Historical images of Naples". One request says which of these exist; at most so many are listed, two for each place.
PERIOD_WALK, PERIOD_EACH, PERIOD_FEW = 5, 2, 4
KINDS_OWN = 12              # With so many pictures of its own, a story of a ship needs no other ships.
PERIOD_TOWN = 20            # With so many photos of a town in the story's time, the town of today is not shown.
STREET_LIFE = re.compile(r"\b(?:crowds?|streets?|people|passengers?|workers?|markets?|piers?|docks?|wharf|harbou?rs?|stations?|downtown|avenue)\b", re.I)


def period_names(plan: dict) -> dict[str, tuple[str, bool]]:
    """{the name a category of a place in the story's time would have: (the place, whether the story plays there)}, best first.
    Only for a story from before 1990: later, everybody's own photos fill them."""
    years = story_years(plan)
    if not years or max(years) >= 1990 or not is_story(plan):
        return {}
    region = [part.strip() for part in re.split(r'[,;/]', str(plan.get('region') or '')) if part.strip()]
    near, first = region_parts(plan), min(years)
    places = [*near, *(name for name in plan_places(plan) if name not in near), *region[-1:]]
    whole = {near[0]: ', '.join(region[:2])} if near and len(region) > 1 else {}   # An American town carries its state's name.
    out: dict[str, tuple[str, bool]] = {}
    for place in dict.fromkeys(places):
        for name in dict.fromkeys([place, whole.get(place, place), f'{place} City']):
            for title in (f'{first} in {name}', f'{name} in the {first // 10 * 10}s', f'Historical images of {name}', f'History of {name}'):
                out.setdefault(title, (place, fold(place) in fold(str(plan.get('region') or '')) and not named_after(place, story_names(plan))))
    return dict(list(out.items())[:50])


def period_year(name: str, year: int | None) -> int | None:
    """The year of a photo filed under a place in a time: its own when it lies in that time, else the category's (a scan carries the
    day it was scanned). For ten years it is the middle one."""
    found = re.search(r'\b(1[5-9]\d\d)(s?)\b', name)
    if not found:
        return year
    first = int(found.group(1))
    last = first + 9 if found.group(2) else first
    return year if year is not None and first <= year <= last else (first + last + 1) // 2


def grounds_of(plan: dict, lines: list[Line]) -> list[str]:
    """The categories of the grounds the story stands on most, in its own country."""
    land = [part.strip() for part in re.split(r'[,;/]', str(plan.get('region') or '')) if part.strip()]
    counts: dict[str, int] = {}
    for line in lines:
        for name in {GROUNDS[noun] for noun in whole_nouns(line) if noun in GROUNDS}:
            counts[name] = counts.get(name, 0) + 1
    best = sorted((name for name in counts if counts[name] >= GROUND_LINES), key=lambda name: -counts[name])[:GROUND_WALK]
    return [f'{name} of {land[-1]}' for name in best] if land else []


def tier_of(candidate: Candidate) -> str:
    return str(candidate.extra.get('tier') or '')


def own_words(candidate: Candidate) -> str:
    """A picture's title and categories: what it is of. Its description may name the story in passing ("the same engineer built
    the Flannan Isles lighthouse"), and so may another lighthouse's."""
    return ' '.join([clean_title(candidate.title), *candidate.categories])


def other_landmark(candidate: Candidate, plan: dict, line: Line | None = None) -> str:
    """Why a picture that is not the story's own would pass for the story's landmark ('' when it would not): its
    title, categories or tags name a lighthouse, castle, church... or a ship that is not the story's. The story's
    own pictures (they hold every proper word of its name) are never refused, nor is a picture whose landmark the
    line itself names ("the Butt of Lewis lighthouse" on a line that says so). A stock photo of a part of the
    story's kind of building (a lighthouse's lens, its stair) names no building anyone could recognise."""
    if tier_of(candidate) == 'own' or named_after(own_words(candidate), story_names(plan)):
        return ''
    stock = candidate.source == 'pixabay'
    # A neighbour's category may be named after a landmark ("Butt of Lewis Lighthouse"): then every file in it is one.
    title = clean_title(candidate.title)
    where = ' | '.join([title, *([' '.join(candidate.tags)] if stock else [str(candidate.extra.get('category') or '')])])
    faith = A_FAITH.search(' | '.join([where, *candidate.categories]))
    if faith and not A_FAITH.search(' '.join(str(value) for value in (*story_names(plan), plan.get('topic'), plan.get('niche'), plan.get('region'),
                                                                      *(f'{line.say} {line.picture}' for line in [line] if line is not None)))):
        return f'of a faith the story does not have ("{faith.group(0)}")'
    found = LANDMARK.search(where)
    ship = None if stock else SHIP_NAME.search(title)
    if not found and not ship:
        return ''
    kind = stem(found.group(0).casefold()) if found else 'ship'
    if stock and kind == story_landmark(plan) and DETAIL.search(where):
        return ''
    if line is not None:
        said = fold(f'{line.say} {line.picture}')
        proper = [fold(word) for word in re.findall(r"[A-Z][\w'’-]{3,}", where) if not LANDMARK.fullmatch(word)]
        if re.search(rf'\b{re.escape(kind[:5])}', said) and any(re.search(rf'\b{re.escape(word)}', said) for word in proper):
            return ''
    return f'another {kind} than the story\'s ("{(ship or found).group(0)}")'


# A place the plan names that is no town: its water, trees and hills look as they did (the Xingu in a story of 1925). What people built
# there does not.
WILD_PLACE = re.compile(r'\b(?:rivers?|rio|r[ií]o|lakes?|lago|oceans?|seas?|gulf|straits?|mountains?|mount|range|(?:rain)?forests?|jungles?|deserts?|valley|'
                        r'plateau|falls|glacier)\b', re.I)
# Where a story can end on the open ground it happened on (_people_views).
OPEN_PLACE = re.compile(rf'{WILD_PLACE.pattern}|\b(?:deserts?|sand|dunes?|gravel plain|cliffs?|islands?|isles?|shores?|coast(?:line)?|beach(?:es)?|hillsides?|slopes?|snow\w*|ice|icebergs?|woods|'
                        r'moors?|moorland|marsh(?:es)?|swamps?|prairies?|horizon|waves)\b', re.I)
# "A large house on a hill in Fall River" is no river.
IN_TOWN = re.compile(r'\b(?:houses?|homes?|mansions?|cottages?|streets?|towns?|city|cities|villages?|church(?:es)?|courthouse|buildings?|hotels?|shops?|stores?|schools?|'
                     r'prisons?|jails?|stations?|courtrooms?)\b', re.I)
BUILT_THERE = re.compile(r'\b(?:city|cidade|towns?|streets?|avenue|avenida|av|rua|bridges?|ponte|skylines?|buildings?|hotels?|museums?|station|esta[cç][aã]o|dams?|barragem|'
                         r'harbou?rs?|ports?|porto|orla|waterfront|boulevard|centre|center|centro|tours?|festival|concert|airport|highways?|roads?)\b', re.I)


def timeless(candidate: Candidate) -> bool:
    """A picture of a place: a building, a landscape, a coast, a map or chart, a plaque, an object. Places do not
    age as people do, so such a picture from the story's own category may be modern: the cliffs, the landing steps
    and the lighthouse look today as they did in 1900. False for anything that shows a day: people, an event, a
    newspaper or a document, a replica (the date rule stays for those, and the picture check looks for people in
    what the words call a place: place_of_people)."""
    if tier_of(candidate) != 'own' or kind_of(candidate) not in PLACE_KINDS:
        return False
    text = f'{clean_title(candidate.title)} {candidate.description[:300]}'
    return not (OF_A_DAY.search(text) or GROUP_WORDS.search(plain(text)))


def modern_sight(candidate: Candidate, plan: dict) -> str:
    """The modern thing a picture's own title names in a story from before 1990 ('' for none, for a picture of the
    story's time and for a story of today): a place does not age, but a helipad beside the chapel does."""
    years = story_years(plan)
    if not is_story(plan) or (years and max(years) >= 1990) or of_the_time(candidate, years):
        return ''
    for found in MODERN_SIGHT.finditer(f'{clean_title(candidate.title)} {candidate.description[:200]}'):
        since = next((year for words, year in KNOWN_SINCE if words.fullmatch(found.group(0))), None)
        if since is None or not years or min(years) < since or tier_of(candidate) != 'own':
            return found.group(0)
    return ''


def of_the_time(candidate: Candidate, years: list[int]) -> bool:
    """The picture is dated within the story's years (ERA_SLACK around them). Only such a picture may ever be
    captioned with the story's year; a modern photo of the place never is (Match.scores['of_the_time'])."""
    return bool(years) and candidate.year is not None and min(years) - ERA_SLACK <= candidate.year <= max(years) + ERA_SLACK


def fetched_size(candidate: Candidate) -> tuple[int, int]:
    """The size the picture has once downloaded: its thumbnail's, when that is narrower than the file."""
    width, height = int(candidate.width or 0), int(candidate.height or 0)
    wide = int(candidate.extra.get('fetch_width') or 0)
    if width and height and 0 < wide < width:
        return wide, max(1, round(height * wide / width))
    return width, height


def frame_box(width: int, height: int) -> tuple[int, int, int, int]:
    """The part of a picture a frame is made of: all of it when it is wide enough (FRAME_LOOSE), else a band
    FRAME_RATIO wide, taken a little above the middle (the sky gives way before the ground does). A picture taller
    than wide stays whole: a band of it would be a third of the picture enlarged five times. The editor shows it
    whole over a soft copy of itself, as it does with every tall picture (longedit.real_still_filter)."""
    if not width or not height or width / height >= FRAME_LOOSE or width < height:
        return 0, 0, width, height
    band = min(height, round(width / FRAME_RATIO))
    top = max(0, round((height - band) * 0.4))
    return 0, top, width, top + band


def enlargement(width: int, height: int) -> float:
    """How many times a picture of this size is enlarged to fill a frame (1.0: not at all)."""
    left, top, right, bottom = frame_box(width, height)
    wide, high = right - left, bottom - top
    if not wide or not high or high >= FRAME_HEIGHT:
        return 1.0
    return FRAME_HEIGHT / high if wide < high else max(FRAME_WIDTH / wide, FRAME_HEIGHT / high)


HIGH_ABOVE = re.compile(r"\b(?:very high above|from high above|high altitude|bird'?s[- ]eye|from above, unbroken|aerial map|seen from space|satellite)\b", re.I)
FROM_SPACE = re.compile(r"\bSTS-?\d{2,3}\b|\bISS-?\d{2,3}\b|\bESA\d{5,}|\b(?:landsat|sentinel-\d|copernicus|modis|viirs)\b|\bfrom (?:space|orbit)\b|"
                        r"\bsatellite (?:images?|photos?|pictures?|views?)\b", re.I)


def a_page(picture) -> bool:
    """A drawing or a table on white paper, whatever its title says: four fifths of it are nearly white, without colour."""
    import numpy as np
    small = np.asarray(picture.convert('RGB').resize((160, 120)), dtype=np.float32)
    return bool((small.min(axis=2) > 222).mean() >= 0.8)


BORDER_MOST = 0.14  # A scan's border is at most this share of a side...
SCAN_SIDE, SAME_SCAN = 480, 20   # the_same_scan.
CARD_MOST, CARD_LIGHT = 0.16, 165.0   # card_print.
PAPER = 175.0       # The card around an old print is brighter than this.
BORDER_EVEN = 7.0  # ...even (the spread of its grey values), and nearly white or nearly black.


def mounted_print(picture) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) of a print glued on a page of an album or on card, in the picture's own pixels, or None. The page has one tone
    all round, and the picture begins all at once on all four sides. A parachute of 1939 was shown with its grey page around it. Tried on
    1,288 saved photos, 29 December 2026: eight found, all of them prints on a page; no other photo was touched."""
    import numpy as np
    small = picture.convert('L')
    small.thumbnail((480, 480))
    grey = np.asarray(small, dtype=np.float32)
    height, width = grey.shape
    if min(height, width) < 120:
        return None
    ring = max(3, round(min(height, width) * 0.03))
    outer = np.concatenate([grey[:ring].ravel(), grey[-ring:].ravel(), grey[:, :ring].ravel(), grey[:, -ring:].ravel()])
    tone = float(np.median(outer))
    if not 45 <= tone <= 226 or np.mean(np.abs(outer - tone) <= 16) < 0.8:
        return None

    def other(lines):
        """How much of the middle half of each row is not the page."""
        quarter = lines.shape[1] // 4
        return np.mean(np.abs(lines[:, quarter:lines.shape[1] - quarter] - tone) > 20, axis=1)

    def page(rows, most: float) -> bool:
        """Only page before the print: clean where it touches it, and further out at most a label somebody typed."""
        return bool(np.mean(rows < most) >= 0.85 or len(rows) >= 16 and rows[-12:].max() < 0.15 and np.mean(rows < 0.5) >= 0.95)

    def straight(lines) -> tuple[int, float]:
        rows, size = other(lines), len(lines)
        for at in range(2, int(size * 0.36)):
            if rows[at] >= 0.8 and rows[at:at + 6].min() >= 0.6:
                return (at, 1.0) if at >= size * 0.035 and page(rows[:max(1, at - 2)], 0.35) else (0, 0.0)
        return 0, 0.0

    def crooked(lines) -> tuple[int, float]:
        """Glued a little askew: the edge takes some rows, and dark grass on a grey page shows on half of them."""
        rows, size = other(lines), len(lines)
        for at in range(round(size * 0.03), int(size * 0.36)):
            after = rows[at + 5:at + 14]
            if rows[at] >= 0.3 and after.min() >= 0.35 and after.mean() - rows[max(0, at - 12):max(1, at - 5)].mean() >= 0.4:
                if np.mean(rows[:max(1, at - 5)] < 0.15) < 0.75 and not page(rows[:max(1, at - 5)], 0.15):
                    return 0, 0.0
                return next(row for row in range(at, at + 14) if rows[row] >= 0.9 * after.mean() or row == at + 13), float(after.mean())
        return 0, 0.0

    for edge in (crooked, straight):
        sides = [edge(grey), edge(grey[::-1]), edge(grey.T), edge(grey.T[::-1])]
        top, bottom, left, right = [at for at, _ in sides]
        if top and bottom and left and right and sum(sure >= 0.75 for _, sure in sides) >= 2 \
                and (width - left - right) * (height - top - bottom) >= 0.2 * width * height:
            scale = picture.width / width
            return tuple(round(value * scale) for value in (left + 2, top + 2, width - right - 2, height - bottom - 2))
    return None


def trim_borders(picture):
    """A scanned print without the paper, or the black, around it: a bright frame around an old photo reads as a slide on the
    screen. Only where two opposite sides have one: a white sky or a black night has one side at most. The same picture
    comes back when there is none."""
    import numpy as np
    width, height = picture.size
    if min(width, height) < 200:
        return picture
    grey = np.asarray(picture.convert('L'), dtype=np.float32)

    def depth(lines) -> int:
        """How many rows from this edge inwards are border."""
        most, first = int(len(lines) * BORDER_MOST), float(np.median(lines[0]))
        if 26 < first < 226:
            return 0
        count = 0
        for line in lines[:most + 1]:
            # A little dirt or a pencilled number is allowed: most of the row counts, not all of it.
            if np.mean(np.abs(line - first) <= BORDER_EVEN * 2) < 0.94:
                break
            count += 1
        return 0 if count > most or count < 3 else count  # Deeper than a border may be: it is the picture's own sky.

    def paper(lines) -> int:
        """The same for a print on its card: the scanner's black, then the bright paper with somebody's pencilled number on it,
        then, all at once, the picture (the prints of the US Air Force of the 1940s)."""
        most, step = int(len(lines) * BORDER_MOST), max(4, len(lines) // 100)
        middle = np.median(lines[:most + 2 * step + 1], axis=1)
        start = next((row for row, tone in enumerate(middle) if tone > PAPER), len(lines))
        end = next((row for row in range(start, len(middle)) if middle[row] <= PAPER), len(middle))
        if start > len(lines) * 0.04 or end > most or end - start < len(lines) * 0.012:
            return 0
        return end if np.median(middle[start:end]) - np.median(middle[end + step // 2:end + 2 * step]) >= 35 else 0

    top, bottom, left, right = depth(grey), depth(grey[::-1]), depth(grey.T), depth(grey.T[::-1])
    if not (top and bottom or left and right):
        top, bottom, left, right = paper(grey), paper(grey[::-1]), paper(grey.T), paper(grey.T[::-1])
    if not (top and bottom or left and right):
        inside = mounted_print(picture) or card_print(picture)
        return picture.crop(inside) if inside else picture
    spare = [side + 2 if side else 0 for side in (left, top, right, bottom)]  # The soft edge of the print goes too.
    made = picture.crop((spare[0], spare[1], width - spare[2], height - spare[3]))
    inside = mounted_print(made) or card_print(made)   # The scanner's black was round a grey page, and the print is glued on that.
    return made.crop(inside) if inside else made


def card_print(picture) -> tuple[int, int, int, int] | None:
    """Where the picture is on an old postcard: a light card on all four sides, wider below, where the title is printed and somebody wrote "Jan 8". None
    when a side has none. Of 417 photos five were on such a card, and every one was cut right (30 December 2026)."""
    import numpy as np
    width, height = picture.size
    if min(width, height) < 200:
        return None
    grey, found = np.asarray(picture.convert('L'), dtype=np.float32), []
    for lines in (grey.T, grey, grey.T[::-1], grey[::-1]):
        size, cut = len(lines), int(lines.shape[1] * 0.12)
        middle, edge = np.median(lines[:int(size * CARD_MOST), cut:-cut], axis=1), max(3, round(size * 0.008))   # The card's own edge has a shadow.
        tone = float(np.median(middle[edge:max(edge + 3, round(size * 0.026))]))
        end = next((row for row in range(edge + 2, len(middle) - 3) if tone - np.median(middle[row:row + 3]) >= 22), 0)
        if tone < CARD_LIGHT or end < max(4, size * 0.012) or np.mean(np.abs(lines[edge:max(edge + 1, end - 2)] - tone) <= 16) < 0.8:
            return None
        found.append((end, tone))
    if max(tone for _, tone in found) - min(tone for _, tone in found) > 30:
        return None
    (left, _), (top, _), (right, _), (bottom, _) = found
    pad = max(2, round(min(width, height) * 0.004))
    return left + pad, top + pad, width - right - pad, height - bottom - pad


def cut_by_eye(picture, candidate):
    """The part of a photo of the shelf that whoever looked at it said to show ("cut:left,top,right,bottom" in its review, as shares of its
    size), or the picture itself: a flyer's yellow life vest stood behind the framed notice of its museum, and the camera went to the notice."""
    try:
        left, top, right, bottom = (float(part) for part in str(candidate.extra['cut']).split(','))
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            return picture
        return picture.crop((round(left * picture.width), round(top * picture.height), round(right * picture.width), round(bottom * picture.height)))
    except (KeyError, ValueError, AttributeError):
        return picture


def frame_picture(picture, crop: bool = True) -> tuple[object, dict]:
    """A picture made ready for the screen: cropped towards 16:9 only as far as FRAME_RATIO, and when it is under
    FRAME_HEIGHT high enlarged with LANCZOS to fill a frame and sharpened (an unsharp mask, stronger for a small
    source). crop=False (people, a page, a map): never cropped, no head and no heading is cut off. Returns (the
    picture, {'from_size', 'cropped', 'upscaled', 'enlarged'}); a picture that needs neither is returned as it is."""
    from PIL import Image, ImageFilter
    width, height = picture.size
    info = {'from_size': [width, height], 'cropped': False, 'upscaled': False, 'enlarged': 1.0}
    box = frame_box(width, height) if crop else (0, 0, width, height)
    if box != (0, 0, width, height):
        picture = picture.crop(box)
        info['cropped'] = True
    wide, high = picture.size
    if high < FRAME_HEIGHT:
        scale = enlargement(wide, high) if crop else FRAME_HEIGHT / high
        picture = picture.resize((round(wide * scale), round(high * scale)), Image.Resampling.LANCZOS)
        picture = picture.filter(ImageFilter.UnsharpMask(radius=2.2, percent=70 if wide < 900 else 40, threshold=2))
        info.update(upscaled=True, enlarged=round(scale, 2))
    return picture, info


def names_people(candidate: Candidate, line: Line, plan: dict) -> bool:
    """The picture's own text says that the people in it are the ones the line is about: it holds the surname of a person the line
    names, or the line speaks of a group and the text holds the story's own name."""
    text, who = candidate.text(), story_cast(plan)
    title = clean_title(candidate.title)
    stranger, shown = who.stranger(title, candidate.categories), who.shown(title, candidate.categories)
    if stranger and stranger not in plain(line.say) and not set(shown) & set(line.about):
        return False   # W. D. Jones with his guns, under the ambush he was not at.
    if shown and line.about and not set(shown) & set(line.about):
        return False
    for person in line.people:
        tokens = person.get('tokens') or plain(person.get('name') or '').split()
        if tokens and re.search(rf'\b{re.escape(tokens[-1])}', text) and says_his_name(person, text):
            return True
    group = GROUP_WORDS.search(plain(f'{line.say} {line.picture}')) or re.search(r'\b(?:men|keepers|women|crew|sailors|they|them)\b', plain(line.say))
    return bool(group) and named_after(text, story_names(plan))


MACHINE_LINE = re.compile(r"\b(?:planes?|bombers?|aircraft|b-?\d\d\w?|cockpit|formation|fly\w*|flew|flight|engines?|propellers?|wings?|airfield|runway|"
                          r"take-?off|ships?|deck|sail\w*|hull|bridge|trains?|locomotive|carriages?)\b", re.I)
SHOWS_MACHINE = re.compile(r"\b(?:planes?|bombers?|aircraft|air(?:liner|ship)s?|b-?\d\d\w?|ships?|steam(?:er|ship)s?|trains?|locomotives?)\b", re.I)  # Said of a line's picture.
CONTINUES = re.compile(r"^\W*(?:it|it's|its|that|that's|this|they|he|she|nobody|no one|none|and|but|then|so|there|"
                       r"there's|which|ready)\b", re.I)


# "Alice writes a letter to her grandparents." "She says it's cold, and she says Howard is not with us now.": the page stays while it is read.
A_PAGE_TOLD = re.compile(r"\b(?:letters?|diar(?:y|ies)|notes?|telegrams?|poems?|log ?books?|journals?|postcards?)\b", re.I)
READS_ON = re.compile(r"^\W*(?:(?:and|but|so|then)\s+)?(?:she|he|it|they|the (?:letter|note|diary|telegram|poem))\s+(?:says?|writes?|tells?|asks?|reads?|goes on|ends?|is signed)\b", re.I)


def one_thought(first: Line, second: Line) -> bool:
    """Two lines in a row that are one thought ("The clock had stopped." "Nobody had wound it."): the second goes
    on about the first and names no place or person of its own. Only then may one picture stay up over both."""
    if second.index - first.index == 1 and A_PAGE_TOLD.search(first.say or '') and READS_ON.match(second.say or ''):
        return True
    if second.index - first.index != 1 or not first.say or not second.say or second.places or second.people:
        return False
    return bool(CONTINUES.match(second.say)) or len(second.say.split()) <= 3


PROMPT_LEAD = re.compile(r"^\s*(?:(?:early |mid-? ?|late )?(?:[A-Z][a-z]+ )?\d{4}s?,\s*)?")


def story_cast_says(line: Line, about) -> bool:
    """One of these people is called by name in the sentence itself."""
    said = set(re.findall(r'[^\W\d_]+', fold(line.say)))
    return any(set(re.findall(r'[^\W\d_]{3,}', fold(name))) & said for name in about)


def names_the_story(candidate: Candidate, plan: dict) -> bool:
    """The title carries the whole name of the story, whatever category it was found in: "Carpathia - Titanic lifeboats", a photo of April 1912 in
    "1912 in New York City", could only stand on a line that says New York. Not another machine of the type, and no place that has the same name."""
    names, title = story_names(plan) if is_story(plan) else [], clean_title(candidate.title)
    return bool(names) and not candidate.extra.get('type') and kind_of(candidate) in ('photo', 'portrait') and of_the_time(candidate, story_years(plan)) and (
        named_after(title, names) or any(named_after(title, [ship]) for ship in plan.get('other_ships') or ()))


AN_EVENT = re.compile(r"(?:(?:sinking|loss|disappearance|vanishing|abduction|kidnapping|murders?|killings?|deaths?|assassination|capture|trials?|crash|destruction"
                      r"|(?:last |final |maiden )?voyage|expedition|wreck|discovery) of|search for)\b", re.I)
EVENT_AFTER = re.compile(r"(?:disappearances?|murders?|trials?|disaster|incident|massacre|kidnapping|sinking|crash|case)", re.I)
A_SHIPS_LETTERS = re.compile(r"\b(?:rms|ss|hms|uss|hmas|mv|sv|rrs) ", re.I)
NOT_ITS_PAGE = re.compile(r"^(?:the|a|an|list|index|outline) |[:!]|\b(?:legacy|legends?|myths?|memorials?|monuments?|museums?|replicas?|secrets?|fiction|culture|films?|songs?)\b", re.I)
STORY_PAGES = 5             # So many more articles are read for one story (story_pages): one request each.


def story_pages(article: str, links, lines) -> list[str]:
    """The other Wikipedia pages of the same story, of those its article links to: what happened ("Sinking of the Titanic"), and the things
    the script talks about ("Iceberg that sank the Titanic", "Lifeboats of the Titanic", "Lizzie Borden House"). Only the ship's own article
    was read, and "warnings about ice" got a drawing (30 December 2026). For an article of what happened: the thing's own, too. No film, song or book."""
    def named(title: str) -> str:
        return A_SHIPS_LETTERS.sub('', fold(re.sub(r'\s*\((?:[^)]*\b)?(?:ship|steamship|aircraft|airship|boat|submarine)\)$', '', str(title).strip())).replace('&', 'and'))
    whole = named(article)
    core = re.sub(rf'^{AN_EVENT.pattern} (?:the )?| {EVENT_AFTER.pattern}$', '', whole, flags=re.I)
    if len(core) < 4:
        return []
    said = [{stem(word) for word in WORD.findall(fold(f'{line.say} {line.picture}').replace('-', ' '))} for line in lines]
    shape = re.compile(rf'(?:(?P<before>.+?) (?:of|on|aboard|for|that [a-z]+) (?:the )?)?{re.escape(core)}(?: (?P<after>[^\s()]+(?: [^\s()]+)?))?')
    out: dict[str, tuple] = {}
    for link in links:
        name = named(link)
        found = None if NOT_ITS_PAGE.search(link) or MADE_OF_IT.search(link) or name == whole else shape.fullmatch(name)
        if not found or found['before'] and found['after']:
            continue
        words = {stem(word) for word in WORD.findall(f"{found['before'] or ''} {found['after'] or ''}".replace('-', ' ')) if word not in STOP and len(word) > 2}
        happened = bool(AN_EVENT.match(name) or found['after'] and EVENT_AFTER.fullmatch(found['after']))
        lines_of_it = sum(bool(words & of_line) for of_line in said)
        if (happened or name == core or lines_of_it) and name not in out:
            late = bool(re.match(r'(?:wreck|discovery|search)\b', name))   # Of later years: when nothing else is left to read.
            out[name] = (late, not happened and name != core, -lines_of_it, name, str(link))
    return [row[-1] for row in sorted(out.values())][:STORY_PAGES]


def own_page(name: str, links) -> str:
    """Which of an article's links is the page of this person: his first name and his surname, and no other thing of his ("Statue of Edward
    Smith"). '' when none is, or when two are and neither is called exactly like him."""
    words = [word for word in re.findall(r'[^\W\d_]+', fold(name)) if len(word) > 1]
    if len(words) < 2:
        return ''
    exact, near = [], []
    for title in dict.fromkeys(links):
        base = re.sub(r'\s*\([^)]*\)\s*$', '', title)
        said = [word for word in re.findall(r'[^\W\d_]+', fold(base)) if word not in ('jr', 'sr', 'ii', 'iii')]
        small = [word for word in re.findall(r'(?:^|\s)([a-z]+)', base) if fold(word) not in fold(name).split()]
        if not said or said[-1] != words[-1] or words[0] not in said or small or re.search(r'\b(?:Of|Statue|House|Murder|Death)\b', base):
            continue
        (exact if said == words else near).append(title)
    return exact[0] if len(exact) == 1 else near[0] if len(near) == 1 and not exact else ''


def a_person(place: str, plan: dict) -> bool:
    """This "place" of a scene is one of the story's people: "Harold Bride carried ashore"."""
    said = set(re.findall(r'[^\W\d_]+', fold(place)))
    return any(len(person['tokens']) >= 2 and {person['tokens'][0], person['tokens'][-1]} <= said for person in plan_people(plan))


def scene_places(line: Line) -> list[str]:
    """The places a line's scene is set in: the script's own word for it (Line.where), then the capitalised names
    its picture description opens with, after its date ("December 1900, Breasclete, Scotland heavy waves..." gives
    Breasclete and Scotland). The writer's own word for where the picture is: nothing is guessed from the sentence."""
    wanted = PROMPT_LEAD.sub('', line.picture or '', count=1).strip()
    lead = re.match(r"((?:[A-Z][\w'’-]+(?:,\s*|\s+))+)(?=[a-z])", wanted)
    parts = [part for part in line.where.split(',') if re.match(r'\s*[A-Z]', part)]   # "a cottage, Breasclete"
    parts += lead.group(1).split(',') if lead else []
    out = []
    for part in parts:
        part = ' '.join(part.split())
        if part and not MONTH.fullmatch(part) and not YEAR.search(part):
            out.append(part)
    return list(dict.fromkeys(out))


# A body the story deals with ("the Northern Lighthouse Board"): its offices, ships and stores are photographed.
ORGANISATION = re.compile(
    r"\b((?:[A-Z][\w'’-]+ ){1,3}(?:Board|Company|Navy|Society|Institution|Institute|Railway|Police|Constabulary|"
    r"Commission|Corporation|Association|University|Hospital|Observatory|Museum|Lifeboats?))\b")


def named_bodies(line: Line) -> list[str]:
    """The organisations a line names in full, as the script writes them."""
    return list(dict.fromkeys(re.sub(r'^(?:The|A|An|His|Her|Their|Its|Then|When|And|But) ', '', name)
                              for name in ORGANISATION.findall(f'{line.say} {line.picture}')))


# The scenery a region's categories are named after ("Coasts of the Outer Hebrides"), and the words of a line that such
# scenery can show.
SCENERY = (
    (re.compile(r"\b(?:coasts?|cliffs?|shores?|(?<!sand )seas?|bays?|beach(?:es)?|headlands?|capes?|waves?|sea stacks?|inlets?|"
                r"(?:butt|mull|point) of|(?:head|point)$)\b", re.I),
     {'sea', 'cliff', 'rock', 'wave', 'shore', 'surf', 'coast', 'inlet', 'cave', 'swell', 'ocean', 'landing', 'beach', 'island'}),
    (re.compile(r"\b(?:harbou?rs?|ports?|piers?|quays?|docks?)\b", re.I),
     {'harbour', 'harbor', 'port', 'pier', 'quay', 'dock', 'steamer', 'boat', 'ship', 'vessel'}),
    (re.compile(r"\b(?:islands?|landforms?|landscapes?|countryside|moor(?:land)?s?|hills?|fields?|grasslands?)\b", re.I),
     {'island', 'grass', 'moor', 'turf', 'hill', 'field', 'path', 'plateau', 'village', 'cottage'}),
    (re.compile(r"\b(?:mountains?|passes|peaks?|glaciers?|snow|winter)\b", re.I),
     {'mountain', 'slope', 'snow', 'peak', 'ridge', 'ice', 'glacier', 'pass', 'tent', 'winter'}),
    (re.compile(r"\b(?:forests?|woods|woodlands?|trees)\b", re.I), {'forest', 'tree', 'wood', 'pine', 'woodland'}),
    (re.compile(r"\b(?:rivers?|lakes?|lochs?|streams?|valleys?|bodies of water)\b", re.I),
     {'river', 'lake', 'loch', 'stream', 'valley', 'bank', 'water'}),
    (re.compile(r"\b(?:deserts?|canyons?|dunes?|sands?|ergs?)\b", re.I), {'desert', 'canyon', 'sand', 'dune'}),
    (re.compile(r"\b(?:streets?|roads?|railways?|farms?)\b", re.I),
     {'street', 'road', 'railway', 'track', 'farm', 'barn', 'town'}),
)
NOT_SCENERY = re.compile(r"\b(?:maps?|minerals?|people|graves?|cemeter\w+|flags?|politics|education|panoram\w+|aerial|logos?|"
                         r"coats of arms|buildings?|architecture|sports?|events?|by (?:year|month|date|name))\b", re.I)


def scenery_score(name: str, lines: list[Line]) -> int:
    """How many lines a scenery category ("Cliffs of X") could have a picture for; 0 for any other category, and for one
    named after a landmark (a landmark there is another one than the story's)."""
    if unsafe_words(name) or LANDMARK.search(name) or NOT_SCENERY.search(name):
        return 0
    words = set().union(*(shows for wanted, shows in SCENERY if wanted.search(name)))
    return sum(1 for line in lines if words & whole_nouns(line)) if words else 0


def ground_score(name: str, region: str, lines: list[Line]) -> float:
    """Which of a region's scenery categories is asked first: scenery_score, and three times as much for every line that says a
    word of the category's own name. Men who died among dunes were given the crystals of a "Crystal Mountain, White Desert"
    eight times, while the "Great Sand Sea" was never opened. The region's own words ("desert") tell nothing apart, and a
    ground no line speaks of (a mountain) counts against the name."""
    score = float(scenery_score(name, lines))
    if not score:
        return 0.0
    def words(text: str) -> set[str]:
        return {form for word in WORD.findall(text.casefold()) for form in (stem(word), word.removesuffix('s'))}

    common = words(region)
    own = words(re.sub(r'\bsand seas?\b', 'sand', name, flags=re.I)) - common
    said = [whole_nouns(line) for line in lines]
    score += 3.0 * sum(1 for nouns in said if own & nouns)
    other = [shows for wanted, shows in SCENERY if (seen := wanted.search(name)) and not words(seen.group(0)) & common
             and not any(words(seen.group(0)) & nouns for nouns in said)]
    return max(0.1, score * (0.4 if other and not any(own & nouns for nouns in said) else 1.0))


def fill_text(line: Line) -> str:
    """What a fill picture is compared with: the line's picture description without its leading date (a date
    cannot be seen), else what is said."""
    wanted = PROMPT_LEAD.sub('', line.picture or '', count=1).strip()
    if not wanted:
        return line.say
    return wanted if re.match(r'(?:a|an|the)\s', wanted, re.I) and len(wanted.split()) < 20 else f'a photo of {wanted}'


def fill_words(line: Line, candidate: Candidate) -> list[str]:
    """The telling words of what is SAID that the picture's own title or description names ("landing", "railway",
    "cave"): the photographer saying the picture shows what the line is about."""
    text = plain(f'{clean_title(candidate.title)} {candidate.description[:300]}')
    said = {stem(word) for word in WORD.findall(line.say.casefold())}
    return [noun for noun in line.nouns if noun in said and noun not in DESCRIPTIVE and len(noun) > 3
            and term_found(noun, text)]


def real_share(matches, lines) -> float:
    """The share of the speaking time whose line shows a real picture. A line weighs its seconds when it gives
    them ('seconds' or 'duration'), else its number of spoken words; a line with no words (the host has the
    screen) weighs nothing. 0.0 for no lines."""
    total = real = 0.0
    matches = list(matches or [])
    for index, entry in enumerate(lines or []):
        if isinstance(entry, Line):
            said, seconds = entry.say, None
        elif isinstance(entry, dict):
            said = str(entry.get('line') or entry.get('say') or '')
            seconds = entry.get('seconds', entry.get('duration'))
        else:
            said, seconds = str(entry or ''), None
        try:
            weight = float(seconds) if seconds is not None else float(len(said.split()))
        except (TypeError, ValueError):
            weight = float(len(said.split()))
        if weight <= 0:
            continue
        total += weight
        if index < len(matches) and matches[index]:
            real += weight
    return round(real / total, 4) if total else 0.0


# ----- real stock photos (Pixabay), the last fill ----------------------------------------------------------------

STOCK_MODERN = re.compile(
    r"\b(?:cars?|automobiles?|trucks?|bus|buses|motor\w*|airplanes?|aircraft|planes?|jets?|helicopters?|drones?|"
    r"smartphones?|phones?|mobile|laptops?|computers?|keyboards?|tablets?|screens?|television|tv|neon|skyscrapers?|"
    r"skyline|highways?|traffic|wind ?turbines?|solar|plastic|container ?ships?|cruise|yachts?|speedboats?|"
    r"jet ?ski|electric\w*|led|satellites?|antennas?|radar|digital|modern|cit(?:y|ies)|urban|office|technology|"
    r"internet|wifi|headphones?|cameras?|bicycles?|bikes?|scooters?|graffiti|kayaks?|surf(?:er|ers|ing|board)\w*)\b", re.I)
STOCK_PEOPLE = re.compile(
    r"\b(?:man|men|woman|women|girls?|boys?|child|children|kids?|people|persons?|humans?|faces?|portraits?|models?|"
    r"couples?|famil(?:y|ies)|brides?|grooms?|bab(?:y|ies)|lady|ladies|guys?|males?|females?|selfie|crowds?|"
    r"tourists?|fishermen|fisherman|sailors?|workers?|swimmers?|hikers?|walkers?|silhouettes?|adults?|teens?)\b", re.I)
STOCK_PERSON_WORDS = {'man', 'men', 'woman', 'women', 'keeper', 'keepers', 'figure', 'figures', 'sailor', 'sailors',
                      'captain', 'officer', 'poet', 'researcher', 'hand', 'hands', 'person', 'people', 'silhouette',
                      'boy', 'girl', 'child', 'children', 'crew', 'soldier', 'soldiers', 'wife', 'family', 'superintendent',
                      'seamen', 'seaman', 'writer', 'finger', 'fingers', 'one', 'sight'}
STOCK_BREAK = set('''on in at of with by beside under over toward towards through across against from into behind above
below near inside outside between around along onto off and or but as its their his her that which where while
seen lit set left hung kept no nothing nobody tied anchored moored hidden torn bent twisted broken split stacked
pulled pushed thrown washed dragged lined up down away apart loose alone out half just barely together here there
not without visible'''.split())
# Words in -ing that are things, not doings (a doing ends a noun group: "waves | crashing over | a harbor wall").
STOCK_THINGS = {'landing', 'rowing', 'mooring', 'morning', 'evening', 'railing', 'building', 'ceiling', 'lighting',
                'writing', 'clothing', 'crossing', 'painting', 'opening', 'fishing', 'sailing', 'shilling', 'railings'}
# Heads that find anything and nothing: never a search on their own.
STOCK_VAGUE = set('''night dusk dawn light sight foot top edge base end side stack coil cluster strip piece pair row
line view sky water sea island rock rocks cliff cliffs shore coast ocean wave waves wind rain cloud clouds stone wall
room hill grass ground place thing part middle front back hand hands surface shadow shadows glow'''.split())
STOCK_DULL = set('''a an the one two three four five six single lone old small large huge big little heavy dark black white
grey gray pale dim quiet empty plain bare rough wet cold narrow steep tall low high wide distant deserted silent closed
shut open clean neat still soft flat calm wild sheer rocky early late winter grey-green new newly built first few some
every each other untouched blank visible fading own s far near unlit lit overcast lamplit whitewashed weathered rumpled folded
scrubbed stopped upturned churning polished intact raw torn alone'''.split())


def stock_queries(line: Line) -> list[str]:
    """Up to two short searches for a line's picture description: the things it names, never its people. "a hand
    resting on a brass telegraph key on a wooden desk, lit by one oil lamp" asks for "telegraph key" and
    "wooden desk". A description that opens with a person ("a ship's officer seen from behind...") is a picture of
    that person: no stock photo may stand in for it, so nothing is asked. A stock library matches every word, so
    two words are the most that find anything."""
    wanted = PROMPT_LEAD.sub('', line.picture or '', count=1)
    wanted = re.sub(r"^(?:[A-Z][\w'’-]+,?\s+)+(?=[a-z])", '', wanted.strip())   # "Outer Hebrides, Scotland a ..."
    heads, first = [], True
    for clause in re.split(r'[,;.]', wanted):
        chunk: list[str] = []
        for word in [*re.findall(r"[a-z][a-z'’-]*", clause.casefold()), '|']:
            word = re.sub(r"['’]s$", '', word)
            if word == '|' or word in STOCK_BREAK or (word.endswith('ing') and len(word) > 4 and word not in STOCK_THINGS):
                told = [part for part in chunk if part not in STOCK_DULL and len(part) > 2 and '-' not in part]
                if told and first and set(told) & STOCK_PERSON_WORDS - {'hand', 'hands', 'finger', 'fingers', 'one', 'sight'}:
                    return []
                first = first and not told
                head = ' '.join(told[-2:])
                if told and not set(told) & STOCK_PERSON_WORDS and not (len(told) == 1 and told[0] in STOCK_VAGUE) \
                        and (not LANDMARK.search(head) or DETAIL.search(head)):   # Another lighthouse is never shown.
                    heads.append(head)
                chunk = []
            else:
                chunk.append(word)
    return list(dict.fromkeys(heads))[:2]


STOCK_ROW = ('id', 'pageURL', 'type', 'tags', 'previewURL', 'largeImageURL', 'imageWidth', 'imageHeight', 'user', 'isAiGenerated')


def stock_candidate(hit: dict) -> Candidate | None:
    """A Pixabay photo row as a Candidate. Its key is its page (the download address changes every day)."""
    if not isinstance(hit, dict) or not isinstance(hit.get('id'), int):
        return None
    page, large = str(hit.get('pageURL') or ''), str(hit.get('largeImageURL') or '')
    if not page.startswith('https://pixabay.com/') or not large.startswith('https://pixabay.com/get/'):
        return None
    tags = [tag.strip() for tag in str(hit.get('tags') or '').split(',') if tag.strip()]
    width, height = _number(hit.get('imageWidth')), _number(hit.get('imageHeight'))
    wide = min(1280, width) if width else 1280   # largeImageURL is at most 1280 pixels on its long side.
    scale = min(1.0, 1280 / max(width, height)) if width and height else 0.0
    refused = ''
    if hit.get('isAiGenerated') is True:
        refused = 'made by AI (the library says so)'
    elif str(hit.get('type') or '').casefold() != 'photo':
        refused = f'not a photograph ({str(hit.get("type") or "unknown")[:20]})'
    return Candidate(
        source='pixabay', key=page, title=', '.join(tags[:6]) or f'Pixabay photo {hit["id"]}', page_url=page,
        file_url=page, fetch_url=large, width=round(width * scale) or wide, height=round(height * scale),
        mime='image/jpeg', licence=PIXABAY_LICENCE, licence_link=PIXABAY_LICENCE_URL,
        author=clean_text(hit.get('user'))[:80] or 'Pixabay', tags=tags,
        extra={'tier': 'stock', 'preview': str(hit.get('previewURL') or ''), 'stock_id': hit['id'],
               'refused': refused, 'kind': 'photo', 'via': 'pixabay',
               'hit': {name: hit.get(name) for name in STOCK_ROW if name in hit}})


def stock_refusal(candidate: Candidate, plan: dict) -> str:
    """Why a stock photo cannot stand in a story ('' when it can): a person in it (stock people are never put
    beside a real story), a modern thing in a story from before 1990, or another landmark than the story's."""
    tags = ' '.join(candidate.tags)
    person = STOCK_PEOPLE.search(tags)
    if person:
        return f'a person in a stock photo ("{person.group(0)}")'
    years = story_years(plan)
    if (not years or max(years) < 1990) and is_story(plan):
        modern = STOCK_MODERN.search(tags)
        if modern:
            return f'a modern thing in a historical story ("{modern.group(0)}")'
    # A library photo somebody looked at (_shelf) is there for a thing in it: the bed of a Highland museum's cottage, the
    # lens of a lighthouse. Its title names that museum; it is offered as "a box bed", never as the story's own place.
    return '' if candidate.extra.get('seen') else other_landmark(candidate, plan)


def stock_record(candidate: Candidate) -> dict:
    """The licence record of a Pixabay photo. Its licence asks for no credit; the photo is never put on a
    thumbnail (a stock picture is not the story)."""
    return {'title': clean_text(candidate.title)[:60] or 'Pixabay photo', 'author': candidate.author or 'Pixabay',
            'user': candidate.author or 'Pixabay', 'source': SOURCE_NAMES['pixabay'], 'source_url': candidate.page_url,
            'pageURL': candidate.page_url, 'file_page': candidate.page_url, 'short_page': candidate.page_url,
            'page_id': None, 'licence': PIXABAY_LICENCE, 'licence_url': PIXABAY_LICENCE_URL, 'basis': '',
            'us_status': '', 'date': '', 'credit': '', 'attribution_required': False, 'share_alike': False,
            'restrictions': '', 'thumbnail_allowed': False, 'modification_allowed': True,
            'modified': 'cropped, enlarged and colour-graded'}


def pixabay_key() -> str:
    """The app's own Pixabay key (footage.pixabay_key: PIXABAY_API_KEY in .env), or ''. It goes to pixabay.com
    only, in the address as its API requires; it is never logged, kept in a stored answer or put in a report."""
    try:
        from footage import pixabay_key as key
        return str(key() or '').strip()
    except Exception:  # noqa: BLE001 - no stock library: the fill does without
        return ''


class PixabayPhotos(Source):
    """Pixabay's photo API: real photographs of things and weather (an oil lamp, a telegraph key, a storm sea).
    Photos only, safe search on, nothing the library marks as made by AI. Search answers are kept for 24 hours
    and the small previews for good, in folder (the cache's 'pixabay' folder), keyed by the search words and the
    photo's number: the key is never part of a stored name or text."""
    name = 'pixabay'

    def __init__(self, http: Polite, key: str, folder: Path | None = None, per_page: int = 12):
        super().__init__(http)
        self._key = str(key or '').strip()
        self.folder = Path(folder) if folder else None
        self.per_page = per_page

    def _stored(self, query: str) -> Path | None:
        name = hashlib.sha1(' '.join(query.casefold().split()).encode('utf-8')).hexdigest()
        return self.folder / f'search-{name}.json' if self.folder else None

    def search(self, query: str, limit: int = 12) -> list[Candidate]:
        if not self._key or not query.strip():
            return []
        stored = self._stored(query)
        hits = None
        if stored is not None and stored.is_file():
            try:
                if time.time() - stored.stat().st_mtime < PIXABAY_ANSWER_HOURS * 3600:
                    hits = json.loads(stored.read_text(encoding='utf-8'))['hits']
            except (OSError, ValueError, KeyError, TypeError):
                hits = None
        if hits is None:
            address = PIXABAY_API + '?' + urllib.parse.urlencode(
                {'key': self._key, 'q': query[:100], 'image_type': 'photo', 'safesearch': 'true',
                 'orientation': 'horizontal', 'per_page': str(max(3, min(50, limit or self.per_page)))})
            try:
                status, _, body = self.http.get(address)
            except (RateLimited, Budget):
                raise
            except Exception as exc:  # noqa: BLE001 - whatever it says may hold the address, and the address holds the key
                raise OSError(f'pixabay.com: {type(exc).__name__}') from None
            if status != 200:
                raise OSError(f'status {status} from pixabay.com')   # Never the address: it holds the key.
            try:
                hits = json.loads(body.decode('utf-8')).get('hits') or []
            except (ValueError, AttributeError):
                raise OSError('pixabay.com: not JSON') from None
            if stored is not None:
                try:
                    stored.parent.mkdir(parents=True, exist_ok=True)
                    stored.write_text(json.dumps({'query': query, 'hits': hits}, ensure_ascii=False), encoding='utf-8')
                except OSError:
                    pass
        return [found for found in (stock_candidate(hit) for hit in hits if isinstance(hit, dict)) if found]

    def preview(self, candidate: Candidate):
        """The photo's 150-pixel preview as a picture, from the folder or the address the API gave for it; None
        when it cannot be had. Only for choosing which photos are worth a full download."""
        from PIL import Image
        address = str(candidate.extra.get('preview') or '')
        kept = self.folder / f'preview-{candidate.extra.get("stock_id")}.jpg' if self.folder else None
        if kept is not None and kept.is_file():
            try:
                with Image.open(kept) as opened:
                    return opened.convert('RGB')
            except OSError:
                pass
        if not address.startswith('https://cdn.pixabay.com/'):
            return None
        status, headers, body = self.http.get(address, accept='image/*', limit=2_000_000)
        if status != 200:
            return None
        try:
            picture = read_picture(body, headers.get('content-type', ''))
        except ValueError:
            return None
        if kept is not None:
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                picture.save(kept, 'JPEG', quality=90)
            except OSError:
                pass
        return picture


# ----- the finder --------------------------------------------------------------------------------------------

def default_matcher():
    """The SigLIP checker on the CPU when the graphics card is busy (more than 1.5 GB in use), else fit's choice."""
    from fit import Matcher, fit_ready
    if not fit_ready():
        return None
    try:
        import torch
        busy = torch.cuda.is_available() and (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) > 1.5 * 2 ** 30
    except Exception:  # noqa: BLE001
        busy = True
    return Matcher(device='cpu' if busy else None)


class ArchiveFinder:
    """Finds real pictures for the lines of a video. sources defaults to default_sources (Commons, the Library of
    Congress, Openverse, the Met, the Art Institute of Chicago, NASA, the Internet Archive, and the Smithsonian
    with a key); matcher is a fit.Matcher (or a fake) or None. Without a matcher the picture safety check cannot
    run, so nothing is used at all (every line keeps its AI painting): a body photo with clean metadata would pass.

    The cache folder is shared by every video and short: pictures and their checks (<sha1>.jpg/.json), JSON
    answers for 7 days (answers/), and the hosts that asked to be left alone (hosts.json). A short gives a small
    time_limit and downloads: what an earlier video already fetched costs it nothing.

    plan_video never raises: on any failure every line gets None and the error is in report['errors']."""

    def __init__(self, *, cache_dir: Path = CACHE_DIR, http: Polite | None = None, sources: list | None = None,
                 matcher='auto', budget: int | None = 260, downloads: int = 90, confident: float = CONFIDENT,
                 time_limit: float | None = TIME_LIMIT, thumb_width: int = THUMB_WIDTH):
        if http is None:
            contact = contact_link()
            known = {'user_agent': f'{USER_AGENT[:-1]}; {contact})',
                     'gaps': dict.fromkeys(('commons.wikimedia.org', 'en.wikipedia.org'), CONTACT_GAP)} if contact else {}
            http = Polite(budget=budget, answers=Path(cache_dir) / 'answers', memory=Path(cache_dir) / 'hosts.json', **known)
        self.http = http
        self.commons = next((source for source in sources or [] if isinstance(source, CommonsSource)), None)
        if sources is None:
            sources = default_sources(self.http, thumb_width, cache_dir)
            self.commons = sources[0]
        self.sources = list(sources)
        self.stock = next((source for source in self.sources if isinstance(source, PixabayPhotos)), None)
        self.cache = Cache(cache_dir)
        self._matcher, self.matcher_given = matcher, matcher != 'auto'
        self.downloads_left = downloads
        self.confident = confident
        self.time_limit = time_limit
        self._started: float | None = None
        self._stopped = threading.Event()
        self.report: dict = self._new_report()
        self.why: dict[str, str] = {}
        self.down: set[str] = set()
        self._share = GATHER_SHARE     # The share of the time limit searches may use (less for a rich story).
        self._pool: dict[str, Candidate] = {}
        self._far: set[str] = set()   # Places the plan names outside the story's own region (_gather_neighbours).
        self._refused: dict[str, str] = {}   # Why a picture was not used, by its key (the report's table).
        self._looked: dict[str, tuple] = {}  # The library photos whose small picture was looked at in this search (_the_things).
        self._fill_on = True

    def stop(self) -> None:
        """Start no more requests, from now on (thread-safe). Works before plan_video has started too: it then
        asks nothing at all, and every line gets None. A request already on the wire finishes."""
        self._stopped.set()
        try:
            self.http.deadline = self.http.clock()
        except Exception:  # noqa: BLE001 - a stand-in http without a clock
            pass

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    def resting_until(self) -> float | None:
        """The moment (seconds since 1970) the last photo site that asked to be left alone may be asked again, by the polite
        fetcher's memory file, or None when none of them rests: the day to look for real photos again."""
        try:
            rows = json.loads(Path(self.http.memory).read_text(encoding='utf-8'))
            now = self.http.wall()
            return max((float(row['until']) for row in rows.values() if isinstance(row, dict) and float(row.get('until') or 0) > now), default=None)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None

    def resting(self) -> dict[str, float]:
        """The hosts that asked this search to wait, and the seconds each still wants (Polite.resting)."""
        call = getattr(self.http, 'resting', None)
        return dict(call()) if callable(call) else {}

    def wake(self) -> list[str]:
        """The hosts whose rest is over are asked again by the next plan_video, and so are the sources that were
        given up because of them or of the time. Returns those hosts."""
        call = getattr(self.http, 'wake', None)
        self.down.clear()   # A source whose host still rests is refused by Polite without a request.
        ready = list(call()) if callable(call) else []
        if ready and getattr(self.http, 'budget', None) is not None:   # The round before may have spent the requests.
            self.http.budget = max(self.http.budget, self.http.calls + WAKE_REQUESTS)
        return ready

    @staticmethod
    def _new_report() -> dict:
        # blocked_keys: the original-file URLs of every picture blocked on safety (words or the picture check), so
        # thumbnails and shorts can keep those files out.
        # sources: per kind of source, how many pictures it offered, how many passed the gates, how many were shown
        # on how many lines, and why the others were refused. real_share: the share of the speaking time that
        # shows a real picture, against real_target.
        return {'blocked': [], 'blocked_keys': [], 'rejected': [], 'errors': [], 'queries': [], 'lines': [],
                'kind': '', 'story': True, 'requests': 0, 'seconds': 0.0, 'sources': {}, 'real_share': 0.0,
                'real_target': REAL_TARGET, 'real_enough': False, 'real_lines': 0, 'picture_lines': 0}

    @property
    def matcher(self):
        if self._matcher == 'auto':
            try:
                self._matcher = default_matcher()
            except Exception:  # noqa: BLE001 - no checker: nothing is used (see check)
                log.warning('The SigLIP checker could not load', exc_info=True)
                self._matcher = None
        return self._matcher

    # -- gathering
    def _safe_call(self, label: str, call, *args, source: str = ''):
        if source and source in self.down:
            return []
        try:
            return call(*args)
        except (RateLimited, Budget) as exc:
            self.report['errors'].append(f'{label}: {exc}')
            if source:
                self.down.add(source)   # Busy, refusing, unreachable or out of time: not asked again in this run.
            return []
        except Exception as exc:  # noqa: BLE001 - one archive failing never stops the others
            log.warning('Archive call %s failed', label, exc_info=True)
            self.report['errors'].append(f'{label}: {type(exc).__name__}: {exc}')
            return []

    def _searching_time(self) -> bool:
        """True while searches may still start: the rest of the time limit is kept for lookups and downloads."""
        if self.time_limit is None or self._started is None:
            return True
        return self.http.clock() - self._started < self.time_limit * self._share

    def gather(self, plan: dict, lines: list[Line]) -> list[Candidate]:
        """The pool: the article's Commons pictures and the story's Commons category tree first (the category named
        like the article or the one the article links to: its files and subcategories, and the categories named
        after the story's place), then the neighbour categories the fill may draw on (_gather_neighbours), then
        searches for what the pool does not name yet (a person, a place, a noun). Listing a category needs no
        full-text search, so a busy search server costs the story's own pictures nothing. The searches go round
        the lines in turn, one each, so the time and the request budget are split fairly: the last lines of a video
        are asked for as well as the first. Which archives a line asks depends on the kind of topic (ROUTES)."""
        pool: dict[str, Candidate] = {}
        rank = {'own': 3, 'named': 2, 'neighbour': 1}

        def add(found, via: str, tier: str = '', category: str = '') -> None:
            for candidate in found or []:
                if not candidate.key:
                    continue
                if tier in ('named', 'neighbour') and names_the_story(candidate, plan):
                    self._to_own(candidate)
                    tier_, category_ = 'own', str(plan.get('wiki_title') or category)
                else:
                    tier_, category_ = tier, category
                known = pool.get(candidate.key)
                if known is None:
                    candidate.extra['via'] = via
                    if tier_:
                        candidate.extra.update(tier=tier_, category=category_)
                    pool[candidate.key] = candidate
                elif rank.get(tier_, 0) > rank.get(tier_of(known), 0):
                    known.extra.update(tier=tier_, category=category_, via=via)   # The story's own listing wins.

        topic = topic_words(plan)
        kind = topic_kind(plan)
        article = str(plan.get('wiki_title') or '')
        if self.commons is not None and article:
            self._gather_story(article, topic, lines, add, plan)
            if is_story(plan):
                self._gather_people(plan, article, lines, add)
        if article and is_story(plan):
            self._gather_books(plan, add)
        own = self._own_count = sum(1 for candidate in pool.values() if tier_of(candidate) == 'own')
        if own >= SUPPLY_ENOUGH:
            # A story with this many pictures of its own needs its minutes for downloading them: fewer searches.
            self._share = min(self._share, RICH_SEARCH_SHARE)
        told = ' '.join(str(line.say or '') for line in lines)
        whole = self._gather_elsewhere(plan, add, told) if is_story(plan) else set()
        if self.commons is not None and self._fill_on and is_story(plan):
            self._gather_nearby(plan, article, lines, add)
            self._gather_neighbours(plan, lines, add)
        native = russian_topic(pool.values(), topic)
        waiting = [(line, query_for(line, plan, native)) for line in lines]
        asked: set[tuple[str, str]] = set()
        while any(queries for _, queries in waiting):
            for line, queries in waiting:
                if not queries:
                    continue
                query = queries.pop(0)
                if self._named(query, pool.values(), line):
                    continue
                for source in self._route(kind, plan, line):
                    if not self._searching_time():
                        self.report['errors'].append('search time used up: the remaining searches were skipped')
                        return list(pool.values())
                    # A busy search server (cirrussearch-too-busy) turns off the SEARCHES of that archive, never
                    # the listing of its categories: they are another server's work.
                    if f'{source.name}:search' in self.down or (source.name, query.casefold()) in asked:
                        continue
                    asked.add((source.name, query.casefold()))   # Two lines never spend a request on one search.
                    if source.name in whole and query.casefold().startswith(search_name(plan).casefold()):
                        continue   # Everything it has under the story's name is in the pool: one more word gives less.
                    call = getattr(source, 'elsewhere', None) if self.commons is not None and is_story(plan) else None
                    found = self._safe_call(f'{source.name} "{query}"', call or source.search, query,
                                            source=f'{source.name}:search')
                    if call is not None:   # Outside Commons: the story's own by its title, as in _gather_elsewhere.
                        add([one for one in found or [] if own_elsewhere(one, plan, told)], f'{source.name}:{query}', 'own', search_name(plan))
                    add(found, f'{source.name}:{query}')
                    self.report['queries'].append(f'{source.name}: {query} ({len(found)})')
                    if self._named(query, pool.values(), line):
                        break
        return list(pool.values())

    def _gather_elsewhere(self, plan: dict, add, said: str = '') -> set[str]:
        """The photos of the story's place that are NOT on Commons (Flickr, the Science Museum, Europeana... through
        Openverse), asked for by the story's plain name, then by the wider part of its region (the island group, the
        coast). A picture two witnesses place there is the story's own (own_elsewhere); one of the region is a
        neighbour's. Returns the sources that gave everything they have under the story's name. Without this the
        1912 postcard of the Flannan lighthouse, its keepers beside it, was never found, and a day on which Wikimedia
        refuses downloads left a video without one real photo."""
        whole: set[str] = set()
        name = search_name(plan)
        near = [part for part in region_parts(plan) if not named_after(part, story_names(plan))][:1]
        for source in self.sources:
            call = getattr(source, 'elsewhere', None)
            if not callable(call) or not name:
                continue
            for query in [name, *near]:
                if not self._searching_time() or f'{source.name}:search' in self.down:
                    break
                found = self._safe_call(f'{source.name} "{query}"', call, query, source=f'{source.name}:search')
                self.report['queries'].append(f'{source.name}: {query} ({len(found or [])})')
                if query == name:
                    own = [candidate for candidate in found or [] if own_elsewhere(candidate, plan, said)]
                    add(own, f'{source.name}:{query}', 'own', name)
                    if found and len(found) < 20:
                        whole.add(source.name)
                else:
                    words = [stem(word) for word in WORD.findall(query.casefold())]
                    add([candidate for candidate in found or [] if named_after(clean_title(candidate.title), words)],
                        f'{source.name}:{query}', 'neighbour', query)
        return whole

    @staticmethod
    def _to_own(candidate: Candidate) -> None:
        """A photo of the story's own that was filed under a city or a kind of thing: no longer held to the lines of that city."""
        for mark in ('of', 'of_rank', 'period'):
            candidate.extra.pop(mark, None)

    def _gather_people(self, plan: dict, article: str, lines: list[Line], add) -> None:
        """The real photos of the people the lines name, from their own pages (person_pages): the portrait, and all that is filed under the
        name. Harold Bride's category was read as a PLACE because a picture was described as "Harold Bride carried ashore", so the photo of
        exactly that, and the only one of the Titanic's wireless room, could stand on no line; her captain was painted (30 December 2026)."""
        ask = getattr(self.commons, 'person_pages', None)
        if ask is None or 'commons' in self.down or not self._searching_time():
            return
        first, folk = self._first_named(plan, lines), {person['name']: person for person in plan_people(plan)}
        names = [name for name in sorted(first, key=first.get) if name in folk and str(folk[name].get('living') or '').casefold() != 'yes'][:PEOPLE_PAGES]
        found = self._safe_call('pages of the people', ask, article, names, source='commons') if names else {}
        if not found:
            return
        self.report['queries'].append(f'wikipedia pages of people: {len(found)} of {len(names)}')
        whose = {fold(its['image']): name for name, its in found.items() if its['image']}
        faces = self._safe_call('portraits of the people', functools.partial(self.commons.files, titles=[f"File:{its['image']}" for its in found.values() if its['image']]),
                                source='commons') if whose else []
        for candidate in faces or []:
            name = whose.get(fold(re.sub(r'^File:', '', candidate.title).replace('_', ' ')))
            if name:   # His page opens with it: it is he, whatever the file is called ("EJ Smith2").
                candidate.extra['of_person'] = name
                candidate.tags = [*candidate.tags, name]
                add([candidate], f'person:{name}', 'own', (found[name]['categories'] or [name])[0])
        self._listed = seen = getattr(self, '_listed', None) or set()
        for name, its in found.items():
            for category in its['categories']:
                def mark(got, via: str, tier: str = '', category: str = '', name=name) -> None:
                    # Commons files a medal by another Edward Smith under the captain's name: his are those whose own words say him or the story.
                    last, about = plain(name).split()[-1], story_names(plan)
                    says = lambda one: re.search(rf'\b{re.escape(last)}', words := plain(f'{clean_title(one.title)} {one.description}')) or about and named_after(words, about)  # noqa: E731
                    for candidate in got or []:
                        candidate.extra['filed_under'] = name
                    add([one for one in got or [] if says(one)], via, tier, category)
                    add([one for one in got or [] if not says(one)], via, '', category)
                self._list(category, mark, 'own', seen=seen)

    def _tree(self, name: str, pages: int = 1, under: bool = False):
        """commons.tree(name), with more pages and all it has under it when the source can read them (a stand-in may not)."""
        import inspect
        call = self.commons.tree
        try:
            known = inspect.signature(call).parameters
        except (TypeError, ValueError):
            known = {}
        return call(name, **{key: value for key, value in (('pages', pages if pages > 1 else None), ('under', under or None)) if value and key in known})

    def _list(self, name: str, add, tier: str, *, pages: int = 1, seen: set | None = None, under: bool = False) -> list[str]:
        """Lists one Commons category into the pool (its files get the tier) and returns its subcategories (under: all of them, for one more
        request when it is large). A category listed before, or one whose name is unsafe, is not asked."""
        key = plain(name)
        if seen is not None:
            if key in seen:
                return []
            seen.add(key)
        if unsafe_words(name) or not self._searching_time():
            return []
        if tier == 'neighbour' and A_DESERT.search(name):   # The open ground of a whole story: all of it. Seventy dunes and ten sunsets of the
            pages = max(pages, 2)                           # Great Sand Sea were never looked at, and 25 seconds of the walk were painted.
        got = self._safe_call(f'category tree {name}', self._tree, name, pages, under, source='commons')
        members, subs = got if isinstance(got, tuple) and len(got) == 2 else ([], [])
        add(members, f'category:{name}', tier, name)
        self.report['queries'].append(f'commons category tree: {name} ({len(members)} files, '
                                      f'{len(subs)} subcategories)')
        return [sub.split(':', 1)[-1] for sub in subs]

    def _gather_story(self, article: str, topic: set[str], lines: list[Line], add, plan: dict | None = None) -> None:
        """The article's pictures on Commons, then the story's own Commons category (named like the article, else
        the one the article links to) with its files and its subcategories in one request, then the categories
        named after the story's place (the own category's parents that hold every proper word of the story's
        name, and the plan's most local region when it does), then the subcategories (the ones the lines name
        first) and the other categories the article's pictures share. Everything from the article, the story's
        own category, the place categories and one level under them is the story's 'own'."""
        plan = plan or {}
        names = story_names(plan)
        seen: set[str] = set()
        found = self._safe_call(f'article {article}', self.commons.article_images, article)
        # The same story's other pages: "Sinking of the Titanic", "Iceberg that sank the Titanic". What its article links to is asked for once and kept (_gather_people reads it, too).
        asks = getattr(self.commons, 'article_links', None)
        for other in story_pages(article, self._safe_call(f'links of {article}', asks, article), lines) if asks is not None and self._searching_time() else ():
            more = self._safe_call(f'article {other}', self.commons.article_images, other)
            have = {candidate.key for candidate in found}
            found = [*found, *(candidate for candidate in more if candidate.key not in have)]
            self.report['queries'].append(f'wikipedia article images: {other} ({len(more)})')
        # An article also shows other places (the next lighthouse, the men of another one): only what carries the story's name
        # in its title or categories is its own. The others may still come to a line that names them.
        # Nor does the grave of one of its people carry both their names: "Clyde barrow grave", in "Bonnie and Clyde".
        mine = [candidate for candidate in found if not names or named_after(own_words(candidate), names) or story_cast(plan).full_name_in(clean_title(candidate.title))]
        add(mine, 'article', 'own', article)
        add([candidate for candidate in found if candidate not in mine], 'article', '', article)
        self.report['queries'].append(f'wikipedia article images: {article} ({len(found)})')
        counts: dict[str, int] = {}
        for candidate in found:
            for category in candidate.categories:
                # With the story's proper name known, only a category that holds all of it ("Flannan Isles", not
                # "Lighthouses completed in 1899", which the word "lighthouse" alone would let in).
                if named_after(category, names) if names else any(word in plain(category) for word in topic):
                    counts[category] = counts.get(category, 0) + 1
        title = plain(article)
        ranked = sorted(counts, key=lambda name: (plain(name) != title, -counts[name], name))
        own = ranked[0] if ranked and plain(ranked[0]) == title else ''
        if not own and self._searching_time():
            # No picture of the article sits in a category of its name: the article says which category is its own.
            linked = self._safe_call(f'linked categories {article}', self.commons.linked_categories, article)
            self.report['queries'].append(f'wikipedia commons links: {article} ({len(linked)})')
            own = next((name for name in linked if not unsafe_words(name)), '')
        self._own_name = own
        walk: list[str] = []
        places: list[str] = []
        if own and self._searching_time():
            subs = self._list(own, add, 'own', pages=OWN_PAGES, seen=seen, under=True)
            terms = {term for line in lines for term in [*line.nouns, *(word for place in line.places
                                                                         for word in place.split())]}
            subs = [sub for sub in subs if not unsafe_words(sub) and not another_ship([sub], plan, own)]
            # Where the article's own pictures lie first, then what the lines name; the films, copies and monuments made of it last. For the Titanic
            # "Works about" and "in art" were read, and not "Views of" nor "Sinking of" (30 December 2026).
            subs.sort(key=lambda name: (bool(MADE_OF_IT.search(name)), not counts.get(name) and not THE_THING_ITSELF.search(name), -sum(1 for term in terms if term_found(term, plain(name)))))
            walk += [sub for sub in subs if not MADE_OF_IT.search(sub)][:OWN_WALK] or subs[:CATEGORY_WALK - 1]
            parents = getattr(self.commons, 'parents', None)
            if names and parents is not None and self._searching_time():
                above = self._safe_call(f'category parents {own}', parents, own, source='commons')
                self.report['queries'].append(f'commons category parents: {own} ({len(above)})')
                self._type = machine_type(above) if machine_story(plan) else ''
                places += [name for name in above if named_after(name, names) and not ALL_OF_A_NAME.search(name)]
        # The categories named after the story's place: places do not age, so their pictures are the story's own.
        for name in (*region_parts(plan)[:1], place_named(plan)):
            if named_after(name, names) and name not in places:
                places.append(name)
        for place in places[:2]:
            below = self._list(place, add, 'own', pages=OWN_PAGES, seen=seen, under=True)
            walk = [name for name in below if named_after(name, names) and name not in walk and not another_ship([name], plan, own)][:2] + walk
        shared = [name for name in ranked if name != own and name not in walk and not MADE_OF_IT.search(name)][:max(0, CATEGORY_WALK - 1 - len(walk))]
        for category in [*walk, *shared]:
            if not self._searching_time():
                break
            if plain(category) in seen:
                continue
            seen.add(plain(category))
            members = self._safe_call(f'category {category}', self.commons.category, category, source='commons')
            # A category the article's pictures merely share is the story's own only when it carries its name.
            tier = 'own' if category in walk or named_after(category, names) else ''
            add(members, f'category:{category}', tier, category)
            self.report['queries'].append(f'commons category: {category} ({len(members)})')
        self._listed = seen

    def _gather_books(self, plan: dict, add) -> None:
        """The picture pages of the books that were printed about the story in its time (bookplates.py): the family, the house, the letters."""
        if not any(source.name == 'ia' for source in self.sources) or 'ia' in self.down or not self._searching_time():
            return
        import bookplates
        found = self._safe_call('books of the time', bookplates.find, self.http, plan, self.cache.folder / 'books', self._searching_time)
        if found:
            add(found[0], 'book', 'own', str(plan.get('wiki_title') or ''))
            self.report['queries'].extend(found[1])

    def _gather_neighbours(self, plan: dict, lines: list[Line], add) -> None:
        """The categories the fill may draw on beside the story's own, never a guessed place:
          - the plan's places and the wider parts of its region (the island group, the coast): 'neighbour' pictures,
            the same sea and rock for any line they look like. A region's own category is a list of everything from A
            to Z, so its scenery categories are asked for by name ("Geography of the Outer Hebrides" holds "Coasts of
            the Outer Hebrides"), the ones that can show most of the lines first (scenery_score);
          - the places the lines set a scene in ("Breasclete, Scotland heavy waves over a harbour wall": the harbour
            town) and the organisations they name ("the Northern Lighthouse Board"): 'named' pictures, only for the
            lines that name them.
        One request each, at most NEIGHBOUR_WALK and PLACE_WALK of them, while searching time is left."""
        names = story_names(plan)
        seen = getattr(self, '_listed', None) or set()
        self._gather_type(lines, add, seen)
        self._gather_period(plan, add, seen)
        self._gather_kinds(plan, lines, add, seen, getattr(self, '_own_count', 0))
        regions = [part for part in region_parts(plan) if not named_after(part, names)]
        left = NEIGHBOUR_WALK
        grounds = grounds_of(plan, lines)
        for name in (*grounds, *plan_places(plan)):
            if left <= 0 or 'commons' in self.down:
                break
            if plain(name) not in seen and not named_after(name, names):
                left -= 1
                # A city the plane flew to is no scenery for the desert: only for the lines, and the scene, that name it.
                near = name in grounds or fold(name) in fold(str(plan.get('region') or '')) or not plan.get('story')
                self._list(name, add, 'neighbour' if near else 'named', seen=seen)
                if not near:
                    self._far.add(name)
        for region in regions:
            left = self._walk_region(region, lines, add, seen, left)
        counts: dict[str, int] = {}
        for line in lines:
            for place in dict.fromkeys([*scene_places(line), *named_bodies(line)]):
                if not a_person(place, plan):
                    counts[place] = counts.get(place, 0) + 1
        skip = {fold(part) for part in re.split(r'[,;/]', str(plan.get('region') or '')) if part.strip()}
        asked = 0
        for place in sorted(counts, key=lambda name: -counts[name]):
            if asked >= PLACE_WALK or counts[place] < PLACE_LINES or not self._searching_time():
                break
            low = fold(place)
            if (low in skip or plain(place) in seen or named_after(place, names) or set(low.split()) <= COUNTRIES
                    or 'commons' in self.down):
                continue
            asked += 1
            self._list(place, add, 'named', seen=seen)

    def _gather_type(self, lines: list[Line], add, seen: set) -> None:
        """Photos of other machines of the lost one's type (B-24 bombers of 1943 for one B-24): what a documentary shows while the
        story is in the air. They are never said to be the story's own, and only those of the story's time are used
        (_fill_refusal). Its category and the ones under it that show a part the lines can use: the cockpit, the engines."""
        kind = getattr(self, '_type', '')
        if not kind or 'commons' in self.down or not self._searching_time():
            return

        def mark(found, via: str, tier: str = '', category: str = '') -> None:
            for candidate in found or []:
                candidate.extra['type'] = kind
            add(found, via, tier, category)

        subs = self._list(kind, mark, 'neighbour', pages=TYPE_PAGES, seen=seen, under=True)
        wanted = [name for name in subs if TYPE_PARTS.search(name) and not TYPE_NOT.search(name) and not unsafe_words(name)]
        shown = plain(' '.join(line.picture or line.say or '' for line in lines))
        # The part the lines are to show first: its cockpit before all its years.
        wanted.sort(key=lambda name: not any(re.search(rf'\b{re.escape(part.rstrip("s"))}', shown) for part in re.findall(r'[a-z]{5,}', plain(TYPE_PARTS.search(name).group(0)))))
        for name in wanted[:TYPE_WALK]:
            if self._searching_time():
                inside = bool(INSIDE_IT.search(name))

                def part(found, via: str, tier: str = '', category: str = '', inside=inside) -> None:
                    for candidate in found or []:
                        candidate.extra['inside'] = inside
                    mark(found, via, tier, category)
                self._list(name, part, 'neighbour', seen=seen)

    def _gather_period(self, plan: dict, add, seen: set) -> None:
        """The story's places as they were in its time (period_names): a street of Chicago in 1915 for a morning of 1915. Where the
        story plays they suit any line they look like, elsewhere only the lines that name the place."""
        ask, names = getattr(self.commons, 'sizes', None), period_names(plan)
        if ask is None or not names or 'commons' in self.down or not self._searching_time():
            return
        found = self._safe_call('places in the time of the story', ask, list(names), source='commons')
        found = found if isinstance(found, dict) else {}
        self.report['queries'].append(f'commons places in their time: {len(found)} of {len(names)}')
        listed: dict[str, int] = {}
        for name in names:
            place, near = names[name]
            if found.get(name, 0) < PERIOD_FEW or listed.get(place, 0) >= PERIOD_EACH or sum(listed.values()) >= PERIOD_WALK:
                continue

            def mark(got, via: str, tier: str = '', category: str = '', name=name, place=place) -> None:
                for candidate in got or []:
                    candidate.extra['period'] = name
                    candidate.year = period_year(name, candidate.year)
                add(got, via, tier, place)

            listed[place] = listed.get(place, 0) + 1
            if near and found[name] >= PERIOD_TOWN and fold(place) != fold(str(plan.get('region') or '').split(',')[-1].strip()):
                self._towns = {*getattr(self, '_towns', ()), fold(place)}
            self._list(name, mark, 'neighbour' if near else 'named', pages=2, seen=seen)

    def _gather_kinds(self, plan: dict, lines: list[Line], add, seen: set, own: int = 0) -> None:
        """Pictures of the KINDS of things the lines are of (kinds.py): another brigantine of the time, a barrel, a kitchen of the 1890s.
        Two requests say which of their categories exist, at most kinds.WALK of those are listed, and of each only the kinds.KEEP
        whose words suit the lines best stay. They are never said to be the story's own, and stand only on a line of such a thing."""
        ask = getattr(self.commons, 'sizes', None)
        pictures = [line.picture or line.say for line in lines]
        years = story_years(plan)
        asked = kinds.names(pictures, years)
        if ask is None or not asked or 'commons' in self.down or not self._searching_time():
            return
        found: dict[str, int] = {}
        for start in range(0, len(asked), 50):
            if self._searching_time() and 'commons' not in self.down:
                got = self._safe_call('kinds of things', ask, list(asked)[start:start + 50], source='commons')
                found.update(got if isinstance(got, dict) else {})
        self.report['queries'].append(f'commons kinds of things: {len(found)} of {len(asked)}')
        words = {noun for line in lines for noun in line.nouns if noun not in DESCRIPTIVE}
        if own >= KINDS_OWN:   # The Eastland's own category shows her from every side: no other steamer is needed.
            asked = {name: kind for name, kind in asked.items() if kind not in kinds.SHIPS}
        for name, kind in kinds.worth(found, asked):

            def mark(got, via: str, tier: str = '', category: str = '', name=name, kind=kind) -> None:
                rows = []
                for candidate in got or []:
                    title = clean_title(candidate.title)
                    candidate.year = period_year(name, candidate.year)
                    if kinds.NOT_IT.search(title) or not kinds.in_time(name, kind, candidate.year, years) or resolution_score(candidate)[1]:
                        continue
                    candidate.extra['of'] = kind
                    if kind in kinds.STREET_LIFE and of_the_time(candidate, years):
                        candidate.extra['period'] = name   # Passers-by of that very time belong in a street; a stranger of today never does.
                    rows.append((kinds.rank(title, kind, candidate.year, years, words, candidate.short_side()), candidate))
                rows.sort(key=lambda row: -row[0])
                kept = [candidate for _, candidate in rows[:kinds.KEEP]]
                for place, candidate in enumerate(kept):
                    candidate.extra['of_rank'] = place
                add(kept, via, tier, category)

            self._list(name, mark, 'neighbour', pages=2 if found[name] > 50 else 1, seen=seen)

    def _gather_nearby(self, plan: dict, article: str, lines: list[Line], add) -> None:
        """The photos taken AT the places of the story, found by the position in the file and not by its title: around the
        article's own point ('neighbour': any line they look like) and around the places the lines set a scene in ('named': the
        lines that name the place). A town's or a lake's point is only its middle, so a place too wide for one point is left
        out (points). One request for the points and one for each place, at most NEAR_PLACES."""
        ask, near = getattr(self.commons, 'points', None), getattr(self.commons, 'near', None)
        if ask is None or near is None or 'commons' in self.down or not self._searching_time():
            return
        counts: dict[str, int] = {}
        for line in lines:
            for place in dict.fromkeys(scene_places(line)):
                if not a_person(place, plan):
                    counts[place] = counts.get(place, 0) + 1
        named = [place for place in sorted(counts, key=lambda name: -counts[name])
                 if counts[place] >= PLACE_LINES and not set(fold(place).split()) <= COUNTRIES and not unsafe_words(place)]
        wanted = list(dict.fromkeys([name for name in (article, place_named(plan)) if name] + named[:8]))
        points = self._safe_call('places on the map', ask, wanted, source='commons')
        points = points if isinstance(points, dict) else {}
        self.report['queries'].append(f'wikipedia points: {len(points)} of {len(wanted)} places')
        asked: list[tuple[float, float]] = []
        for name in wanted:
            if name not in points or len(asked) >= NEAR_PLACES or not self._searching_time() or 'commons' in self.down:
                continue
            lat, lon = points[name]
            if any(math.hypot(lat - other[0], (lon - other[1]) * math.cos(math.radians(lat))) * 111 < 1.5 for other in asked):
                continue  # The same spot under another name.
            asked.append((lat, lon))
            own = name in (article, place_named(plan))
            found = self._safe_call(f'photos taken near {name}', near, lat, lon, NEAR_METRES if own else NEAR_TOWN, source='commons')
            add(found, f'near:{name}', 'neighbour' if own else 'named', name)
            self.report['queries'].append(f'commons photos taken near {name} ({len(found)})')

    def _walk_region(self, region: str, lines: list[Line], add, seen: set, left: int) -> int:
        """Lists a region's scenery categories, best first, each request counted against left (returned: what is left of
        it). A category that only holds others leads to the best of those. When the region has none, its own files."""
        def below(name: str) -> list[str]:
            nonlocal left
            ask = getattr(self.commons, 'subcategories', None)
            if ask is None or left <= 0 or 'commons' in self.down or not self._searching_time():
                return []
            left -= 1
            found = self._safe_call(f'subcategories {name}', ask, name, 100, source='commons')
            self.report['queries'].append(f'commons subcategories: {name} ({len(found)})')
            return [sub.split(':', 1)[-1] for sub in found]

        queue = below(region)
        ground = next((name for name in queue if re.match(r'(?:geography|landscapes) of\b', name, re.I)), '')
        if ground:
            queue += below(ground)
        listed = 0
        while left > 0 and 'commons' not in self.down and self._searching_time():
            queue = [name for name in dict.fromkeys(queue) if plain(name) not in seen and scenery_score(name, lines)]
            if not queue:
                break
            name = max(queue, key=lambda name: ground_score(name, region, lines))
            left -= 1
            queue += self._list(name, add, 'neighbour', seen=seen, under=True)
            listed += 1
        if not listed and left > 0 and 'commons' not in self.down and plain(region) not in seen:
            left -= 1
            self._list(region, add, 'neighbour', seen=seen)
        return left

    def _route(self, kind: str, plan: dict, line: Line) -> list:
        """The archives this line asks, in its topic kind's order (ROUTES). A source this module does not know
        (another archive added later) is asked after them."""
        known = [source for name in ROUTES.get(kind, ROUTES['general']) for source in self.sources
                 if source.name == name and self._wanted(name, kind, plan, line)]
        # ...but never the stock library: it is not searched for a line's names (a person's name is not sent to
        # it, and a stock photo names nothing of a story). It is asked last, for the things a line shows (_stock).
        return known + [source for source in self.sources if source.name not in KNOWN_SOURCES
                        and not isinstance(source, PixabayPhotos)]

    def _wanted(self, name: str, kind: str, plan: dict, line: Line) -> bool:
        """False when asking this archive for this line would waste a request."""
        if name == 'loc':
            return self._wants_loc(plan, line)
        if name == 'openverse':
            # Openverse has no dates: never for people; for places, and for any line of a nature topic.
            return not line.people and (bool(line.places) or kind == 'nature')
        if name == 'ia':
            # An old paper or book, for a line about one, and only where its age can make it public domain.
            years = story_years(plan)
            old = max(years) <= time.gmtime().tm_year - 96 if years else kind == 'history'
            return bool(line.wants & {'newspaper', 'document'}) and old
        if name == 'nasa':
            if kind == 'space':
                return True
            if not SPACE_WORDS.search(f'{line.say} {line.picture}'):
                return False
            # A story's pictures must name the story: NASA only helps a story that is itself about space (the
            # Apollo 1 fire), never a rocket someone saw in the sky over another story.
            story_name = ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'title'))
            return not is_story(plan) or bool(SPACE_WORDS.search(story_name))
        if name == 'commons' and kind == 'general':
            return bool(line.people or line.places)   # A general topic: only a named person or place is searched.
        return True

    @staticmethod
    def _named(query: str, pool, line: Line) -> bool:
        """True when at least 3 pictures of the pool already name every word of the query."""
        words = [stem(word) for word in WORD.findall(query.casefold()) if word not in STOP]
        count = 0
        for candidate in pool:
            text = candidate.text()
            if all(re.search(rf'\b{re.escape(word[:5])}', text) or any(r in text for r in RUSSIAN.get(word, ()))
                   for word in words):
                count += 1
                if count >= 3:
                    return True
        return False

    @staticmethod
    def _wants_loc(plan: dict, line: Line) -> bool:
        """The Library of Congress mostly holds American pictures and newspapers: asked for American stories."""
        region = f'{plan.get("region") or ""} {plan.get("topic") or ""}'.casefold()
        return bool(re.search(r'united states|\busa?\b|america|new york|chicago|california|texas|washington', region))

    # -- Commons, looked up again
    def _commons_now(self, wanted: list[tuple[str, str]]) -> dict | None:
        """{('pageids', id) or ('titles', title): the file as Commons has it now} (never from the answers folder),
        or None when Commons could not be asked."""
        if not wanted:
            return {}
        if self.commons is None or 'commons.wikimedia.org' in self.http.blocked:
            return None
        pageids = [value for kind, value in wanted if kind == 'pageids']
        titles = [value for kind, value in wanted if kind == 'titles']
        try:
            found = self.commons.files(pageids=pageids, titles=titles)
        except Exception as exc:  # noqa: BLE001 - not looked up: the caller fails closed
            self.report['errors'].append(f'commons lookup: {type(exc).__name__}: {exc}')
            return None
        out = {}
        for candidate in found:
            out[('pageids', str(candidate.extra.get('pageid')))] = candidate
            out[('titles', candidate.title)] = candidate
        return out

    def _resolve_copies(self, pool: list[Candidate]) -> list[Candidate]:
        """Openverse results that are Commons files are replaced by the file as Commons has it now (its licence,
        its categories: a deletion request, URAA...), or dropped when Commons cannot confirm them."""
        copies = [(candidate, commons_copy(candidate)) for candidate in pool]
        wanted = list(dict.fromkeys(where for _, where in copies if where and where[1]))
        if not wanted:
            return [candidate for candidate, where in copies if not where]
        now = self._commons_now(wanted) or {}
        keys = {candidate.key for candidate, where in copies if not where}
        out = []
        for candidate, where in copies:
            if not where:
                out.append(candidate)
                continue
            fresh = now.get(where)
            if fresh is None:
                self.report['rejected'].append({'title': clean_title(candidate.title), 'reason':
                                                'an Openverse copy of a Commons file that Commons did not confirm'})
                continue
            if fresh.key in keys:
                continue
            fresh.extra['via'] = candidate.extra.get('via', 'openverse')
            keys.add(fresh.key)
            out.append(fresh)
        return out

    def _refresh(self, candidates: list[Candidate]) -> set[str]:
        """Looks the shortlisted Commons files that came from the answers folder up again (one request per 50) and
        updates them in place. Returns the keys that cannot be trusted: Commons could not confirm them now."""
        stale = [candidate for candidate in candidates
                 if candidate.source == 'commons' and candidate.extra.get('stored')]
        if not stale:
            return set()
        wanted = [('pageids', str(candidate.extra['pageid'])) if candidate.extra.get('pageid')
                  else ('titles', candidate.title) for candidate in stale]
        now = self._commons_now(wanted)
        if now is None:
            return {candidate.key for candidate in stale}
        bad = set()
        for candidate, where in zip(stale, wanted):
            fresh = now.get(where)
            if fresh is None or fresh.key != candidate.key:
                bad.add(candidate.key)
                continue
            via = candidate.extra.get('via')
            for name in ('licence', 'licence_link', 'author', 'credit', 'categories', 'description', 'non_free',
                         'date', 'year', 'width', 'height', 'mime', 'fetch_url', 'page_url'):
                setattr(candidate, name, getattr(fresh, name))
            candidate.extra.update(fresh.extra)
            candidate.extra['via'] = via
        return bad

    # -- checking
    def _download(self, candidate: Candidate) -> tuple[object, dict] | None:
        cached = self.cache.load(candidate.key)
        if cached is not None:
            picture, saved = cached
            stale_block = saved.get('blocked') and (saved.get('safety') or {}).get('version') != SAFETY_VERSION
            if picture is not None or not stale_block:
                return cached
            # Blocked under an older picture check: downloaded and checked again.
        if self.downloads_left <= 0:
            self.report['errors'].append('download limit reached')
            return None
        self.downloads_left -= 1
        try:
            status, headers, body = self.http.get(candidate.fetch_url, accept='image/*', limit=MAX_IMAGE_BYTES + 1)
        except (RateLimited, Budget) as exc:
            # Refused, or never asked: nothing was downloaded, so the video's downloads are not used up. (One refusal once
            # burned all 90 on photos nobody had asked for, and every search after the wait came back empty.)
            self.downloads_left += 1
            self.report['errors'].append(f'download {clean_title(candidate.title)}: {exc}')
            return None
        except OSError as exc:
            self.report['errors'].append(f'download {clean_title(candidate.title)}: {exc}')
            return None
        except Exception as exc:  # noqa: BLE001
            self.report['errors'].append(f'download {clean_title(candidate.title)}: {type(exc).__name__}')
            return None
        if status != 200:
            self.report['errors'].append(f'download {clean_title(candidate.title)}: status {status}')
            return None
        try:
            picture = read_picture(body, headers.get('content-type', ''))
            if candidate.extra.get('plate'):
                import bookplates
                picture = (bookplates.sheet if candidate.extra.get('kind') in ('document', 'map') else bookplates.crop)(picture)
                if picture is None:
                    raise ValueError('a page of a book without a picture')
        except ValueError as exc:
            self.report['rejected'].append({'title': candidate.title, 'reason': str(exc)})
            return None
        return picture, {}

    def _blocked(self, candidate: Candidate, by: str, label: str, score=None) -> None:
        self.report['blocked'].append({'title': clean_title(candidate.title), 'by': by, 'label': label, 'score': score})
        if candidate.key not in self.report['blocked_keys']:
            self.report['blocked_keys'].append(candidate.key)
        self.why[candidate.key] = f'blocked by the {by} ({label})'

    def check(self, candidate: Candidate, record_only: bool = False) -> dict | None:
        """Download (or load), run the safety check, hash, and cache. {'picture', 'safety', 'hash', 'grayscale',
        'path'} or None when it cannot be used (the reason is in the report and in self.why)."""
        if self.matcher is None:
            # No SigLIP, no picture check: a body photo with clean metadata would pass. Nothing is used.
            self._blocked(candidate, 'missing picture check', 'SigLIP is not available')
            return None
        loaded = self._download(candidate)
        if loaded is None:
            self.why.setdefault(candidate.key, 'could not be downloaded')
            return None
        picture, saved = loaded
        if saved.get('blocked') or picture is None:
            safety = saved.get('safety') if isinstance(saved.get('safety'), dict) else {}
            self._blocked(candidate, 'picture check', safety.get('label') or 'blocked before', safety.get('unsafe'))
            return None
        kind = kind_of(candidate)
        old = saved.get('safety') if isinstance(saved.get('safety'), dict) else {}
        if old.get('safe') is True and old.get('version') == SAFETY_VERSION:
            safety = old   # Passed under this very check: not run again.
        else:
            try:
                safety = content_safety(self.matcher, picture, kind)
            except Exception as exc:  # noqa: BLE001 - a failed check is a block (nothing cached)
                log.warning('The picture check failed', exc_info=True)
                self.report['errors'].append(f'picture check {clean_title(candidate.title)}: {type(exc).__name__}')
                self._blocked(candidate, 'picture check', f'failed: {type(exc).__name__}')
                return None
        record = licence_record(candidate)
        if safety.get('safe') is not True:
            try:
                self.cache.save(candidate.key, None, {'blocked': True, 'safety': safety, 'licence': record,
                                                      'title': candidate.title})
            except OSError:
                pass
            self._blocked(candidate, 'picture check', safety.get('label') or 'unsafe', safety.get('unsafe'))
            return None
        modern = self._modern_seen(candidate, picture)
        if modern:   # Not kept as blocked: a story of today may show it.
            self.report['rejected'].append({'title': candidate.title, 'reason': f'{modern} in it, in a story of long ago'})
            self.why[candidate.key] = f'{modern} in it, in a story of long ago'
            return None
        if kind in ('photo', 'portrait') and tier_of(candidate) != 'stock' and drawn_by_computer(picture):
            self.why[candidate.key] = 'a diagram, not a photo'
            self.report['rejected'].append({'title': candidate.title, 'reason': 'a diagram, not a photo'})
            return None
        # The story's own small photos come as a 500-pixel thumbnail (resolution_score let them through); a stock
        # photo as the library's 1280-pixel rendition.
        floor = {'own': OWN_FETCHED_SIDE, 'stock': STOCK_SIDE}.get(tier_of(candidate), MIN_SHORT_SIDE)
        if candidate.extra.get('type') or candidate.extra.get('period'):
            floor = OWN_FETCHED_SIDE
        if candidate.extra.get('face'):
            floor = FACE_SIDE
        if min(picture.size) < floor:
            self.report['rejected'].append({'title': candidate.title, 'reason': f'too small {picture.size}'})
            self.why[candidate.key] = 'too small'
            return None
        hashed = saved.get('hash') or dhash(picture)
        gray = saved.get('grayscale') if 'grayscale' in saved else is_grayscale(picture)
        try:
            path = self.cache.save(candidate.key, picture, {
                'blocked': False, 'licence': record, 'safety': safety, 'hash': hashed, 'grayscale': gray,
                'title': candidate.title, 'size': list(picture.size), 'source': candidate.source,
                'kind': kind, 'year': candidate.year, 'categories': candidate.categories[:40],
                **({'stock': candidate.extra['hit']} if candidate.extra.get('hit') else   # For the next video (_shelf).
                   {'stock': {**asdict(candidate), 'extra': dict(candidate.extra)}} if tier_of(candidate) == 'stock' else {})})
        except OSError as exc:
            self.report['errors'].append(f'cache {clean_title(candidate.title)}: {type(exc).__name__}')
            self.why[candidate.key] = 'could not be saved'
            return None
        if tier_of(candidate) == 'own' and kind in ('photo', 'portrait'):
            hashed = self._twin(candidate, picture, hashed)
        return {'picture': picture, 'safety': safety, 'hash': hashed, 'grayscale': gray, 'path': path}

    def _twin(self, candidate: Candidate, picture, hashed: int) -> int:
        """The hash of another scan or crop of this photo that was checked before (same_shot), or its own: every rule about the same picture
        twice goes by the hash."""
        known = self.__dict__.setdefault('_greys', {})
        try:
            grey, points = _small_grey(picture), _points(picture)
            others = [row for key, row in known.items() if key != candidate.key]
            twin = next((other for other, seen, _ in others if same_shot(grey, seen, hamming(hashed, other))), None)
            if twin is None:
                twin = next((other for other, _, dots in others if the_same_scan(points, dots) >= SAME_SCAN), hashed)
            known[candidate.key] = (twin, grey, points)
            return twin
        except Exception:  # noqa: BLE001 - then it is a picture of its own
            log.warning('Two scans could not be compared', exc_info=True)
            return hashed

    # -- planning
    def plan_video(self, plan: dict, picture_lines: list) -> list[Match | None]:
        """One Match or None per picture line (a string, or {'line', 'picture'}). None: keep the AI painting. Never
        raises: on any failure every line gets None (report['errors'] says why)."""
        try:
            entries = list(picture_lines or [])
        except TypeError:
            entries = []
        self.report = self._new_report()
        self.why = {}
        self._refused, self._pool, self._share = {}, {}, GATHER_SHARE
        calls = getattr(self.http, 'calls', 0)
        try:
            self._started = self.http.clock()
            if self._stopped.is_set():  # stop() came first: nothing is asked.
                self.report['errors'].append('stopped before the search began')
                return [None] * len(entries)
            if self.time_limit is not None:
                self.http.deadline = self._started + self.time_limit
            if self._stopped.is_set():  # stop() came in just now: it wins over the time limit.
                self.http.deadline = self.http.clock()
            plan = dict(plan or {})
            self.report.update(kind=topic_kind(plan), story=is_story(plan))
            lines = [read_line(index, entry, plan) for index, entry in enumerate(entries)]
            plan['turns_at'] = turning_line(lines) if is_story(plan) else None
            plan['ends_at'] = ending_line(lines) if is_story(plan) else None
            plan['other_ships'] = other_ships(lines, plan) if is_story(plan) else []
            if is_story(plan):
                topic = ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic'))
                for line, (about, _) in zip(lines, story_cast(plan).about([line.say for line in lines], [line.picture for line in lines], topic)):
                    line.about = about
            self._scene_of = {index: (entry.get('where'), entry.get('when')) if isinstance(entry, dict) else None for index, entry in enumerate(entries)}
            self._years, self._ready, self._filled = story_years(plan) if is_story(plan) else [], [], None
            # The fill (real pictures by what they look like) is for a story with an article to anchor it; a
            # short's story has none (strict_topic), unless the plan asks for it.
            self._fill_on = bool(plan.get('fill', not plan.get('strict_topic')))
            if plan.get('real_matches'):   # Chosen by hand for this script, already gated and checked: nothing is searched.
                return self.ready_matches(plan['real_matches'], lines)
            pool = self.gather(plan, lines)
            never = set((plan.get('looked_out') or {}).get('never') or ())   # Thrown out by the look at the first plan (youtuber/lookover.py).
            return self.assign(plan, lines, [candidate for candidate in pool if candidate.page_url not in never] if never else pool)
        except Exception as exc:  # noqa: BLE001 - a failure here only costs the real pictures
            log.warning('The archive planner failed', exc_info=True)
            self.report['errors'].append(f'plan_video failed: {type(exc).__name__}: {exc}')
            return [None] * len(entries)
        finally:
            try:
                self.http.deadline = self.http.clock() if self._stopped.is_set() else None
                self.report['requests'] = getattr(self.http, 'calls', 0) - calls
                self.report['seconds'] = round(self.http.clock() - (self._started or 0.0), 1)
            except Exception:  # noqa: BLE001
                pass

    def ready_matches(self, ready: dict, lines: list[Line]) -> list[Match | None]:
        """The matches a plan brings with it ({'line index': Match.to_dict()}), when their files are still there. A line
        with no words (the host has the screen) gets none, and nothing without a licence record is shown."""
        known = set(Match.__dataclass_fields__)
        out: list[Match | None] = []
        for line in lines:
            row = ready.get(str(line.index))
            if (not isinstance(row, dict) or not (line.say or line.picture) or not (row.get('licence') or {}).get('licence')
                    or not Path(str(row.get('path') or '')).is_file()):
                out.append(None)
                continue
            out.append(Match(**{**{key: value for key, value in row.items() if key in known}, 'index': line.index}))
        self.report['queries'].append(f'matches chosen by hand ({sum(match is not None for match in out)} of {len(ready)})')
        share = real_share(out, lines)
        self.report.update(real_share=share, real_enough=share >= REAL_TARGET, real_lines=sum(1 for match in out if match),
                           picture_lines=sum(1 for line in lines if line.say or line.picture))
        return out

    def match_line(self, plan: dict, line) -> tuple[Match | None, str]:
        """The best real picture for one line, or (None, the reason)."""
        found = self.plan_video(plan, [line])
        return found[0], (self.report['lines'][0]['reason'] if self.report['lines'] else '')

    def assign(self, plan: dict, lines: list[Line], pool: list[Candidate]) -> list[Match | None]:
        topic = topic_words(plan)
        years = story_years(plan)
        told = sorted({*years, *(year for line in lines for year in line.years)})   # Every year its scenes play in.
        story = is_story(plan)   # A story's pictures are about it and of its time; a topic's must pass the fit check.
        pool = self._resolve_copies(pool)
        self._pool = {candidate.key: candidate for candidate in pool}
        usable = []
        for candidate in pool:
            # A Library of Congress result whose rights are not read yet is gated on everything else now and on
            # its licence after resolve (in the shortlist).
            ok, why = gate(candidate, check_licence=candidate.resolved)
            if ok and found_person(candidate.text(), plan):
                ok, why = False, 'unsafe: says where a person of the story was found'
            if ok and BACK_OF_A_CARD.search(clean_title(candidate.title)):
                ok, why = False, 'the back of a postcard'
            if ok and another_ship([candidate.title, *candidate.categories], plan, getattr(self, '_own_name', '')):
                ok, why = False, 'another ship of the same name'
            if ok and story and staged(candidate, plan):
                ok, why = False, 'a play, a film or a re-enactment: actors, not the people of the story'
            if ok:
                candidate.extra['face'] = story_face(candidate, plan)
                usable.append(candidate)
                continue
            unsafe = why.startswith('unsafe')
            self._refused[candidate.key] = why
            (self.report['blocked'] if unsafe else self.report['rejected']).append(
                {'title': clean_title(candidate.title), 'by': 'words' if unsafe else 'gate', 'reason': why})
            if unsafe and candidate.key not in self.report['blocked_keys']:
                self.report['blocked_keys'].append(candidate.key)
        if story:   # Among those that may be used: a PDF of a page never takes the place of its photo.
            usable, twice = one_of_each(usable)
            for candidate in twice:
                self._refused[candidate.key] = 'the same picture is there already'
                self.report['rejected'].append({'title': clean_title(candidate.title), 'by': 'copy', 'reason': self._refused[candidate.key]})
            plan['of_ship'] = bool(A_SHIP.search(f"{plan.get('wiki_title') or ''} {plan.get('topic') or ''} {getattr(self, '_own_name', '')}"))
            plan['moments'] = their_moments(lines, usable, plan)
        # The pictures that NAME a line: the story's own and what the searches found. A neighbour or a named
        # place's picture names nothing of the story; it is only ever a fill, chosen by what it looks like (fill).
        naming = [candidate for candidate in usable if tier_of(candidate) in ('', 'own')]
        weights = term_weights(lines, naming)
        table: dict[int, list] = {line.index: [] for line in lines}
        keys = {person['name']: person['key'] for person in plan_people(plan) if person.get('key')} if story else {}
        notes: dict[int, str] = {}
        for line in lines:
            best_reason = 'no picture names this line'
            for candidate in naming:
                meta = meta_score(line, candidate, plan, weights, topic)
                if meta['reject']:
                    if meta['about'] and meta['hits']:
                        best_reason = meta['reject']
                    continue
                # Places do not age: a place picture from the story's own category may be modern (timeless). It
                # gets no bonus for its date, and is never said to be of the story's time (scores['of_the_time']).
                # A place picture that names a modern thing (a helipad) is held to the date rule like any other.
                if story and too_early(candidate, line, plan, told):
                    best_reason = 'it shows the end of the story, and the line is before it'
                    continue
                ageless = timeless(candidate) and not modern_sight(candidate, plan) or bool(of_story_person(line, candidate)) or the_car_itself(line, candidate, plan)
                era, era_why = era_score(line, candidate, years, timeless=not story)
                if ageless:   # No reason against it; and the house as it stood in 1892 goes before the same house with a skip in front of it.
                    era, era_why = max(0.0, era), ''
                size, size_why = resolution_score(candidate)
                if era_why or size_why:
                    best_reason = era_why or size_why
                    continue
                # Sixteen photos named Clyde Barrow equally well, and his only portrait was the fifth: who is alone in his photo comes first.
                alone = HIS_FACE_FIRST * bool(story and tier_of(candidate) == 'own' and (key := face_of(candidate, plan)) and key in {
                    keys.get(person['name']) for person in line.people})
                table[line.index].append({'candidate': candidate, 'meta': meta, 'era': era, 'size': size,
                                          'first': meta['score'] + era + size + alone, 'alone': bool(alone)})
            table[line.index].sort(key=lambda row: -row['first'])
            very = sum(row['meta']['score'] >= THE_VERY_ONE or row['alone'] for row in table[line.index])   # All the photos of the car itself: a small one with the bullet holes was the fifth.
            table[line.index] = table[line.index][:max(SHORTLIST, min(very, 2 * SHORTLIST))]
            notes[line.index] = best_reason
        # The shortlist's Commons files are looked up again when their data came from a stored answer (a 7-day-old
        # "clean" status is not trusted), Library of Congress items get their rights, then each picture is
        # downloaded and checked once.
        shortlisted = list({row['candidate'].key: row['candidate'] for rows in table.values() for row in rows}.values())
        untrusted = self._refresh(shortlisted)
        checked: dict[str, dict | None] = {}
        waiting = {line.index: list(table[line.index]) for line in lines}
        have = {line.index: 0 for line in lines}
        while any(waiting.values()):
            # One picture per line in turn, the lines with no usable picture yet first: the downloads (Wikimedia
            # refuses them after about ten in a row) and the time are shared by all lines, not spent on the first.
            turn = sorted((line for line in lines if waiting[line.index]), key=lambda line: (have[line.index], line.index))
            for line in turn:
                row = waiting[line.index].pop(0)
                candidate = row['candidate']
                if candidate.key in checked:
                    have[line.index] += bool(checked[candidate.key])
                    continue
                checked[candidate.key] = None
                if candidate.key in untrusted:
                    self.why[candidate.key] = 'Commons could not confirm its licence now'
                    self.report['rejected'].append({'title': clean_title(candidate.title),
                                                    'reason': 'licence not confirmed again (Commons not reachable)'})
                    continue
                for source in self.sources:
                    if source.name == candidate.source and not candidate.resolved:
                        self._safe_call('resolve', source.resolve, candidate)
                ok, why = gate(candidate)   # Again: after the fresh lookup or the rights lookup.
                if not ok:
                    self.why[candidate.key] = why
                    self.report['rejected'].append({'title': clean_title(candidate.title), 'reason': why})
                    continue
                try:
                    checked[candidate.key] = self.check(candidate)
                except Exception as exc:  # noqa: BLE001 - one picture failing never stops the video
                    log.warning('Checking %s failed', candidate.title, exc_info=True)
                    self.report['errors'].append(f'check {clean_title(candidate.title)}: {type(exc).__name__}: {exc}')
                have[line.index] += bool(checked[candidate.key])
        try:
            clip_rows = self._sentence_check(lines, checked)
        except Exception as exc:  # noqa: BLE001 - without the sentence check the scores are a little lower
            log.warning('The sentence check failed', exc_info=True)
            self.report['errors'].append(f'sentence check: {type(exc).__name__}: {exc}')
            clip_rows = {}
        by_line = {line.index: line for line in lines}
        pairs, printed = [], self._printed(checked, table) if story else {}
        for line in lines:
            for row in table[line.index]:
                candidate = row['candidate']
                got = checked.get(candidate.key)
                if [candidate.page_url, line.index] in ((plan.get('looked_out') or {}).get('pairs') or ()):
                    continue
                if not got:
                    why = self.why.get(candidate.key, '')
                    if why and (why.startswith('blocked') or notes.get(line.index) == 'no picture names this line'):
                        notes[line.index] = why
                    continue
                kind = row['meta']['kind']
                shown = line_people(line, candidate, plan)
                person = bool(got['safety'].get('person')) or kind == 'portrait' or bool(
                    says_group(candidate.text())) or bool(shown)
                if private_person(candidate, line, person, kind, row['meta']['hits'], shown=shown):
                    notes[line.index] = 'may show a living private person'
                    continue
                very = bool(story and not got['safety'].get('person') and (its_own_name(line, candidate, plan) or the_car_itself(line, candidate, plan)))   # His stone has his name on it, and nobody in it.
                if person and timeless(candidate) and not very and not of_story_person(line, candidate):
                    # Called a place by its words, but people are in it: a picture of a day after all, held to
                    # the date rule like any other.
                    _, late = era_score(line, candidate, years, timeless=not story)
                    if late:
                        notes[line.index] = f'people in it, and {late}'
                        continue
                clip = clip_rows.get((line.index, candidate.key))
                if of_story_person(line, candidate) and clip is not None:
                    # His face need not look like "hands holding a diary under a lantern": the record says who it is.
                    clip = {**clip, 'own': max(clip['own'], CLIP_FLOOR), 'rank': 2}
                elif clip is not None and clip['own'] < CLIP_FLOOR and (its_own_name(line, candidate, plan) or the_car_itself(line, candidate, plan)):
                    clip = {**clip, 'own': CLIP_FLOOR}   # The very tavern of the line: it need not look like the painter's idea of it.
                if story and (other := another_sort(candidate, line)):
                    notes[line.index] = f'another sort of thing ("{other}")'
                    continue
                if printed.get(candidate.key, -99.0) >= NOTICE_SEEN and clip is not None and printed[candidate.key] > clip['own']:
                    notes[line.index] = "a museum's notice more than the thing itself"   # It hung over "they leave things behind them on the ground".
                    continue
                score, why = combine(row, clip, have_matcher=bool(clip_rows),
                                     floor=CLIP_FLOOR if story else TOPIC_CLIP_FLOOR, need_clip=not story)
                if why:
                    notes[line.index] = why
                    continue
                pairs.append((score, line.index, candidate, row, got, clip, person, kind, shown))
        if story:   # Of the photos of the car itself, the one that shows most of the line: its bullet holes, not the glass box round it.
            cars = {}
            for pair in pairs:
                if pair[5] is not None and the_car_itself(by_line[pair[1]], pair[2], plan):
                    cars[pair[1]] = max(cars.get(pair[1], -99.0), pair[5]['own'])
            pairs = [pair for pair in pairs if pair[1] not in cars or pair[5] is None or pair[5]['own'] >= cars[pair[1]] - CAR_CLEARER
                     or not the_car_itself(by_line[pair[1]], pair[2], plan)]
        # First the lines that tell what a photo of them shows (her cigar went to the sentence about her leg), then those where we meet somebody:
        # "there's a boy called Clyde Barrow" came with a wanted poster of the two.
        met = self._first_named(plan, lines) if story else {}
        meets = {index: {person['key'] for person in plan_people(plan) if person.get('key') and met.get(person['name']) == index} for index in set(met.values())}
        # A drawing goes behind a photo that shows as much of the sentence, and not behind one that shows less: the execution lost "they hang Holmes"
        # to the front of a house, and stood where we meet him.
        photos: dict[int, list[set]] = {}
        for pair in pairs:
            if not drawn(pair[2]):
                photos.setdefault(pair[1], []).append(set(pair[3]['meta']['hits']))
        outdone = lambda pair: drawn(pair[2]) and any(set(pair[3]['meta']['hits']) <= hits for hits in photos.get(pair[1], ()))  # noqa: E731
        pairs.sort(key=lambda pair: -(pair[0] + (TOLD_FIRST * bool(pair[8] and tells_more(by_line[pair[1]], pair[2]))
                                                 + MEETS_FIRST * bool(pair[1] in meets and face_of(pair[2], plan) in meets[pair[1]])
                                                 + MEETS_FIRST * the_ship_itself(by_line[pair[1]], pair[2], plan) - PHOTO_FIRST * outdone(pair) if story else 0.0)))
        chosen: dict[int, Match] = {}
        by_index = {line.index: line for line in lines}
        uses: list[list] = []   # [hash, count, [matches]]
        for score, index, candidate, row, got, clip, person, kind, shown in pairs:
            if index in chosen:
                continue
            group = next((entry for entry in uses if hamming(entry[0], got['hash']) <= same_within(kind)), None)
            need = self.confident + (REUSE_EXTRA if group else 0.0)
            if score < need:
                notes.setdefault(index, '')
                if not notes[index] or notes[index] == 'no picture names this line':
                    notes[index] = f'best match {score:.2f} is under {need:.2f}'
                continue
            if group and group[1] >= MAX_USES:
                continue
            # A story's viewer would sooner see a new photo that is good enough than a better one again: the lifeboat stood in two scenes, and the
            # deck of the Carpathia in none. A man's own face and the very place of the line may come back.
            enough = self.confident if story and row['meta']['score'] <= STORY_CALLED else max(self.confident, score - AS_GOOD)
            if group and any(other[1] == index and other[2].key != candidate.key and other[0] >= enough
                             and not any(hamming(entry[0], other[4]['hash']) <= same_within(other[7]) for entry in uses) for other in pairs):
                continue   # Another photo that is as good was not shown yet: her cigar was seen in the first sentence, and again where it is told.
            if group and not self._apart(group, by_index[index], by_index):
                continue   # The same picture on two lines in a row looks like a mistake: the next best, or a fill.
            if group and story and self._seen_longer_ago(group, index, candidate, score, pairs, uses):
                continue   # Her cigar photo came again after three lines, while the other one of her was seen at the very start.
            # victim: shows a person of the story who died or whom the story is about (a victim or the subject):
            # never on a thumbnail under horror text, never under a jump-scare accent.
            victim = person and any(deceased(entry) for entry in shown)
            path, frame = self._frame(candidate, got, person)
            match = Match(index=index, path=path, kind=kind, is_person=person, victim=victim,
                          grayscale=bool(got['grayscale']), licence=licence_record(candidate), score=round(score, 3),
                          scores={'meta': row['meta']['score'], 'hits': row['meta']['hits'], 'era': row['era'],
                                  'size': row['size'], 'clip': clip, 'safety': got['safety'],
                                  'year': candidate.year, 'via': candidate.extra.get('via', ''),
                                  **self._facts(candidate, years, frame)},
                          reason=f'matched {", ".join(row["meta"]["hits"][:4])}')
            chosen[index] = match
            if group:
                group[1] += 1
                group[2].append(match)
            else:
                uses.append([got['hash'], 1, [match]])
            self.cache.update(candidate.key, scores={str(index): match.scores})
        if story:
            try:
                self._in_page_order(lines, usable, chosen, uses)
            except Exception:  # noqa: BLE001 - then each page stays where it was
                log.warning('The pages were not put in order', exc_info=True)
        if self._fill_on and story:
            try:
                self.fill(plan, lines, usable, checked, chosen, uses, notes)
            except Exception as exc:  # noqa: BLE001 - a failed fill only costs the fill: the named pictures stay
                log.warning('The fill failed', exc_info=True)
                self.report['errors'].append(f'fill: {type(exc).__name__}: {exc}')
            self._hashes = {}
            try:
                self._the_people(plan, lines, usable, checked, chosen, uses, years)
                self._who_is_gone(plan, lines, usable, checked, chosen, uses, years)
            except Exception as exc:  # noqa: BLE001 - then those lines are painted, as before
                log.warning('No photos of the people', exc_info=True)
                self.report['errors'].append(f'the people: {type(exc).__name__}: {exc}')
            try:
                self._own_parts(lines, chosen, uses)
                self._the_wreck(lines, chosen, uses)
                self._more_views(lines, chosen, uses, years)
                self._fresh(lines, chosen, uses)
                self._last_part(lines, chosen, uses)
                if getattr(self, '_filled', None):   # A storm line that was left to film makes room for another real photo of the place.
                    uses += [[self._hashes[id(view)], 1, []] for match in chosen.values() for view in match.more if id(view) in self._hashes]
                    self._place_shots(*self._filled, uses, chosen, years, sum(len(str(line.say or '').split()) for line in lines))
                    self._break_runs(*self._filled, uses, chosen, years)
                self._things_first(lines, chosen, uses, notes, years)
            except Exception as exc:  # noqa: BLE001 - then a long line keeps its one picture
                log.warning('No second views', exc_info=True)
                self.report['errors'].append(f'more views: {type(exc).__name__}: {exc}')
            try:
                self._page_when_said(plan, lines, usable, checked, chosen)
            except Exception:  # noqa: BLE001 - then the page stands from the sentence's first word
                log.warning('No photo before the page', exc_info=True)
            try:
                self._faces(plan, lines, usable, checked, chosen, years)
                self._things_first(lines, chosen, uses, notes, years)   # A line given to the painter got a face after all: its place goes to another thing.
                self._people_views(lines, usable, checked, chosen, uses)
            except Exception as exc:  # noqa: BLE001 - then each line keeps its one picture
                log.warning('No faces', exc_info=True)
                self.report['errors'].append(f'faces: {type(exc).__name__}: {exc}')
        for entry in uses:
            for match in entry[2]:
                match.uses = entry[1]
        out = []
        self.report['lines'] = []
        for line in lines:
            match = chosen.get(line.index)
            reason = match.reason if match else (notes.get(line.index) or 'no picture names this line')
            self.report['lines'].append({'index': line.index, 'line': line.say, 'era': line.era, 'wants': sorted(line.wants),
                                         'terms': line.terms(), 'chosen': match.licence['title'] if match else None,
                                         'reason': reason, 'candidates': len(table[line.index]),
                                         'tier': match.scores.get('tier', '') if match else ''})
            out.append(match)
        self._summary(lines, out)
        return out

    # -- real pictures first: the fill
    def _facts(self, candidate: Candidate, years: list[int], frame: dict) -> dict:
        """What every Match says about its picture beside its scores: which kind of source it is from, whether it
        is of the story's time (only then may a caption give it the story's year: a modern photo of the place
        never gets one), and how it was made ready for the screen."""
        period = of_the_time(candidate, years)
        return {'tier': tier_of(candidate), 'of_the_time': period, 'modern': not period and candidate.year is not None,
                'label_year': candidate.year if period else None, 'upscaled': bool(frame.get('upscaled')),
                'cropped': bool(frame.get('cropped')), 'from_size': frame.get('from_size'),
                'enlarged': frame.get('enlarged', 1.0), **{name: candidate.extra[name] for name in ('type', 'of') if candidate.extra.get(name)}}

    def _frame(self, candidate: Candidate, got: dict, person: bool = False) -> tuple[str, dict]:
        """(the path of the picture to show, how it was made). A picture of a fill tier is made ready for the screen
        (frame_picture) and kept beside its cached original as <sha1>-frame.jpg (-whole.jpg when it may not be
        cropped: people, a page, a map); any other is shown as cached."""
        picture = got['picture']
        plain_info = {'from_size': list(picture.size), 'cropped': False, 'upscaled': False, 'enlarged': 1.0}
        try:
            print_ = cut_by_eye(picture, candidate)
            if print_ is picture and kind_of(candidate) in ('photo', 'portrait'):
                print_ = trim_borders(picture)
            if tier_of(candidate) not in FILL_TIERS and print_ is picture:
                return got['path'], plain_info
            whole = person or kind_of(candidate) != 'photo'
            framed, info = frame_picture(print_, crop=not whole)
            info['from_size'] = list(picture.size)
            info['cropped'] = info['cropped'] or print_ is not picture
            if framed is picture:
                return got['path'], info
            image, _ = self.cache.paths(candidate.key)
            # A print cut out of its page has a name with its own size: a frame made before, by an older rule, with the page still around it, is
            # kept beside it, and was shown again (29 December 2026).
            cut = f'-print{print_.size[0]}x{print_.size[1]}' if print_ is not picture else ''
            path = image.with_name(f'{image.stem}-{"whole" if whole else "frame"}{cut}.jpg')
            if not path.is_file():
                import uuid
                temporary = path.with_name(f'{path.stem}.{uuid.uuid4().hex}.part')
                try:
                    framed.save(temporary, 'JPEG', quality=94)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            return str(path), info
        except Exception as exc:  # noqa: BLE001 - shown as cached: the editor scales it
            self.report['errors'].append(f'frame {clean_title(candidate.title)}: {type(exc).__name__}')
            return got['path'], plain_info

    def _out_of_time(self) -> bool:
        deadline = getattr(self.http, 'deadline', None)
        return self._stopped.is_set() or (deadline is not None and self.http.clock() >= deadline)

    def _cached(self, candidate: Candidate) -> bool:
        return self.cache.paths(candidate.key)[1].is_file()

    def _fill_refusal(self, candidate: Candidate, plan: dict, years: list[int], told: list[int] | None = None) -> str:
        """Why a picture cannot be a fill, from its words alone ('' when it can): before anything is downloaded."""
        tier, kind = tier_of(candidate), kind_of(candidate)
        if kind in ('portrait', 'document', 'newspaper') and not (kind == 'document' and candidate.extra.get('of') in kinds.PAPERS):
            return f'a {kind}: only for a line that names it'
        _, small = resolution_score(candidate)
        if small:
            return small
        # The tags of a lighthouse lens of the 1880s said "technology": what a photo looked at by eye shows is known.
        modern = '' if candidate.extra.get('seen') else modern_sight(candidate, plan)
        if modern:
            return f'a modern thing in a historical story ("{modern}")'
        if war := another_war(candidate.title, [*years, *(told or ())]):
            return f'of another war ("{war}")'
        if ANIMALS.search(clean_title(candidate.title)):
            return 'an animal, and no line of a story is about it by its looks'
        far = candidate.extra.get('category')
        if tier == 'named' and far in self._far and years and max(years) < MODERN_BEFORE and not of_the_time(candidate, years) and not (
                WILD_PLACE.search(far) and not BUILT_THERE.search(f'{clean_title(candidate.title)} {candidate.description[:200]}')):
            return 'a city of today in an old story'   # Naples with a red tanker, for a bomber of 1943.
        if tier != 'own' and years and max(years) < MODERN_BEFORE and not of_the_time(candidate, years) and any(
                town in fold(clean_title(candidate.title)) for town in getattr(self, '_towns', ())):
            return 'a city of today in an old story'   # A concert in the Chicago of 2015, for a morning of 1915.
        if tier == 'own':
            if not timeless(candidate) and not of_the_time(candidate, told or years):
                return 'people or an event, and not of the story\'s time'
            return ''
        if candidate.extra.get('period') and not of_the_time(candidate, years):
            return 'the place, and not in the story\'s time'
        if candidate.extra.get('type') and not of_the_time(candidate, years) and not candidate.extra.get('inside'):   # A cockpit is the one it was in 1943.
            return 'another one of its type, and not of the story\'s time'
        if candidate.extra.get('inside') and A_RUIN.search(f'{clean_title(candidate.title)} {candidate.description[:300]}'):
            return 'the cockpit of a wreck'
        text = f'{clean_title(candidate.title)} {UPLOADED.sub(" ", candidate.description[:300])}'
        if OF_A_DAY.search(text) or says_group(plain(text)) and not candidate.extra.get('period'):
            return 'people or an event in a neighbour picture'
        if candidate.extra.get('of') in kinds.SHIPS:
            return ''   # Another brigantine for a lost one, as another B-24 for a lost bomber: never said to be hers.
        return other_landmark(candidate, plan) if tier == 'neighbour' else ''

    @staticmethod
    def _fill_pair(candidate: Candidate, line: Line, plan: dict, people: bool = False, told: list[int] | None = None) -> bool:
        """This picture may be this line's fill at all (before its looks are compared). people: somebody is in it: then its
        own text must say that they are the line's people (names_people), or strangers would play the dead."""
        if [candidate.page_url, line.index] in ((plan.get('looked_out') or {}).get('pairs') or ()):
            return False   # Seen under this sentence, and it did not belong (youtuber/lookover.py).
        kind = kind_of(candidate)
        if kind == 'map' and 'map' not in line.wants:
            return False
        tier = tier_of(candidate)
        crowd = candidate.extra.get('period') and not line.people and STREET_LIFE.search(line.picture or line.say)   # Passers-by, of that very time.
        if people and not crowd and not names_people(candidate, line, plan):
            return False
        if FROM_SPACE.search(clean_title(candidate.title)) and not HIGH_ABOVE.search(line.picture or line.say) and not SPACE_WORDS.search(
                ' '.join(str(plan.get(key) or '') for key in ('wiki_title', 'topic', 'title'))):
            return False   # The very sand sea, seen from the space station: only where the line looks down on all of it.
        ground = line.picture or line.say
        if A_DESERT.search(ground) and not WET.search(ground) and tier_of(candidate) != 'stock' and (
                candidate.extra.get('wet') or re.search(r'\b(?:nile|river|lake|oasis)\b', clean_title(candidate.title), re.I)):
            return False
        if DUST_STORM.search(f'{line.say} {ground}') and not DUST_STORM.search(f'{candidate.title} {candidate.description[:300]}'):
            return False   # A calm brown field before an oasis town, for "there's a sandstorm that day".
        if candidate.extra.get('landed') and IN_THE_AIR.search(line.picture or line.say):
            return False
        if wrong_ground(candidate, line) or candidate.extra.get('built') and tier != 'own' and in_the_wild(line):
            return False
        if tier != 'own' and (line.people or line.about) and GRAVE_WORDS.search(plain(f"{clean_title(candidate.title)} {candidate.extra.get('category') or ''}")):
            return False   # There is a name on it, and it is not theirs.
        if tier in ('named', 'neighbour') and not candidate.extra.get('type') and (light := A_LIGHT.search(line.picture or '')) \
                and stem(light.group(0).split()[0]) not in plain(f'{clean_title(candidate.title)} {candidate.description[:300]}'):
            return False
        if candidate.extra.get('page') and not fill_words(line, candidate):
            return False   # A chart of the planes' places in the air was shown for men in their parachutes.
        if too_early(candidate, line, plan, told or []) or another_one(line, candidate) or another_sort(candidate, line) or wrong_ship(line, candidate, plan):
            return False
        if told and tier == 'own' and not timeless(candidate) and line.years and not of_the_time(candidate, line.years):
            return False   # A day of 1960 on a line of 1943.
        if candidate.extra.get('inside') and not INSIDE_IT.search(line.picture or line.say):
            return False   # Its cockpit is for a line in the cockpit.
        if candidate.extra.get('type'):
            # Another bomber only while the story flies: never as the wreck, never on a line about a man on foot.
            later = line.years and max(line.years) > max(story_years(plan) or [9999]) + 1
            if later or not MACHINE_LINE.search(f'{line.say} {line.picture}'):
                return False
        if candidate.extra.get('of') and not kinds.fits(candidate.extra['of'], line.picture or line.say):
            return False   # A barrel is for the line of a barrel, however brown both pictures are.
        if tier == 'named':
            # A named place's picture only on a line that names the place, and never as another landmark there.
            place = fold(str(candidate.extra.get('category') or ''))
            said = fold(f'{line.say} {line.picture} {line.where}')
            return bool(place) and place in said and not other_landmark(candidate, plan, line)
        if tier == 'stock':
            # A stock photo shows a thing, and it must be the line's own thing: a telegraph key looks a little like
            # "a brass clock key". Its tags hold every word of something this line's picture names (stock_queries).
            if candidate.extra.get('seen'):   # What it shows was said by eye: one of those things, whole, is the line's first (or its room).
                shows = [plain(thing) for thing in candidate.extra.get('things') or []]
                # A thing in a museum's case ("when:said") is for the line that says it: "And then he lands" had a pair of flight boots under glass.
                if candidate.extra.get('when_said') and not any(term_found(stem(thing.split()[-1]), plain(line.say or '')) for thing in shows):
                    return False
                cold = NO_FIRE.search(f'{line.say} {line.picture}')
                if cold and any(term_found('fire', thing) for thing in shows):
                    return False
                if any(' ' in thing and re.search(rf'\b{re.escape(thing)}s?\b', plain(line.picture or '')) for thing in shows):
                    return True   # "An empty pair of sheepskin flight boots placed neatly together" asked for "placed neatly".
                return any(all(term_found(stem(word), thing) for word in query.split()) for place, query in enumerate(stock_queries(line))
                           for thing in shows if place == 0 or A_ROOM.search(query) or cold and A_HEARTH.search(query))
            tags = plain(' '.join([*candidate.tags, *(candidate.extra.get('things') or [])]))
            return any(all(term_found(stem(word), tags) for word in query.split()) for query in stock_queries(line))
        return True

    @staticmethod
    def _first_named(plan: dict, lines: list[Line]) -> dict[str, int]:
        """Where each person of the story is named for the first time: {name: line}."""
        who, out = story_cast(plan), {}
        for line in lines:
            for _, name, _ in who.named(line.say):
                out.setdefault(name, line.index)
        return out

    def _seen_longer_ago(self, group: list, index: int, candidate: Candidate, score: float, pairs: list, uses: list) -> bool:
        """Another photo that is as good for this line, may be shown again and was last on the screen much further away (AGAIN_FURTHER lines)."""
        near = min(abs(match.index - index) for match in group[2]) if group[2] else 99
        for other in pairs:
            if other[1] != index or other[2].key == candidate.key or other[0] < max(self.confident + REUSE_EXTRA, score - AS_GOOD):
                continue
            its = next((entry for entry in uses if hamming(entry[0], other[4]['hash']) <= same_within(other[7])), None)
            if its is not None and its is not group and its[1] < MAX_USES and its[2] and min(abs(match.index - index) for match in its[2]) >= near + AGAIN_FURTHER:
                return True
        return False

    @staticmethod
    def _apart(group: list, line: Line, lines: dict[int, Line]) -> bool:
        """No use of the picture is on the line before or after, unless the two lines are one thought (then it simply
        stays on the screen)."""
        return all(abs(match.index - line.index) != 1
                   or one_thought(lines[min(match.index, line.index)], lines[max(match.index, line.index)])
                   for match in group[2])

    def _show(self, candidate: Candidate, got: dict, line: Line, uses: list, chosen: dict, years: list[int],
              look: float, said: float, words: list[str], score: float) -> None:
        group = next((entry for entry in uses if hamming(entry[0], got['hash']) <= SAME_PICTURE), None)
        # Only a photo of the story's own time can have people in it here (fill): they may be its dead, so it is
        # treated as every picture of them is (no crop, no horror grade, never on a thumbnail).
        person = bool(got['safety'].get('person')) or bool(says_group(candidate.text()))
        path, frame = self._frame(candidate, got, person)
        kind = kind_of(candidate)
        match = Match(index=line.index, path=path, kind=kind, is_person=person, victim=person,
                      grayscale=bool(got['grayscale']), licence=licence_record(candidate),
                      score=round(min(0.99, max(0.0, 0.5 + (score - FILL_FLOOR) / 20.0)), 3),
                      scores={'fill': True, 'look': round(look, 3), 'said': round(said, 3), 'hits': words,
                              'fit': round(score, 3), 'safety': got['safety'], 'year': candidate.year,
                              'via': candidate.extra.get('via', ''), **self._facts(candidate, years, frame)},
                      reason=f'looks like the line ({look:.1f})' + (f', names {", ".join(words[:3])}' if words else ''))
        chosen[line.index] = match
        if group:
            group[1] += 1
            group[2].append(match)
        else:
            uses.append([got['hash'], 1, [match]])

    def fill(self, plan: dict, lines: list[Line], usable: list[Candidate], checked: dict, chosen: dict,
             uses: list, notes: dict) -> None:
        """The lines still without a real picture get one by what it LOOKS like: the visual fit (SigLIP) between a
        picture and the line's picture description, a little of its fit to what is said, and the words of the line
        the picture's own title names. First from the story's own pictures (a place does not age), then a named
        place's and a neighbour's, then real stock photos (_stock). A picture is shown at most MAX_USES times and
        not on neighbouring lines unless they are one thought; a line with no words (the host fills the screen)
        gets none. Nothing here can raise the share by showing a wrong picture: under FILL_FLOOR the line keeps
        its painting."""
        import numpy as np
        years = story_years(plan)
        told = self._told = sorted({*years, *(year for line in lines for year in line.years)})
        self._plan = plan
        by_index = {line.index: line for line in lines}
        open_lines = [line for line in lines if line.index not in chosen and (line.say or line.picture)]
        if not open_lines or self.matcher is None:
            return
        pool = []
        for candidate in usable:
            if tier_of(candidate) not in ('own', 'named', 'neighbour') or candidate.key in self._refused:
                continue
            why = self._fill_refusal(candidate, plan, years, told) or AN_IDEA.search(f"{clean_title(candidate.title)} {' | '.join(candidate.categories)}") and 'a drawing of an idea'
            if why:
                self._refused[candidate.key] = why
                continue
            pool.append(candidate)
        # What is downloaded first: the story's own (the larger first), then the named places', then the
        # neighbours that say most of what the open lines say.
        said = {noun for line in open_lines for noun in line.nouns if noun not in DESCRIPTIVE and len(noun) > 3}
        order = {'own': 0, 'named': 1, 'neighbour': 2}

        def telling(candidate: Candidate) -> int:
            # How much of what the open lines talk about the picture's own title names: a photo of the landing
            # steps is downloaded before one of the island's seals.
            text = plain(f'{clean_title(candidate.title)} {candidate.description[:200]}')
            return sum(1 for noun in said if term_found(noun, text))

        pool.sort(key=lambda candidate: (order[tier_of(candidate)], -telling(candidate), -candidate.short_side()))
        mine = [candidate for candidate in pool if tier_of(candidate) == 'own']
        # Its own time first, then the best picture of every kind of thing the lines name, the second best of each...: forty holiday photos
        # of the Azores were fetched before the one ship's log. A place named by a story of long ago is the last to be shown as it is today.
        near = sorted((candidate for candidate in pool if tier_of(candidate) != 'own'), key=lambda candidate: (
            0 if candidate.extra.get('period') and not candidate.extra.get('of') else 1 if candidate.extra.get('of') else 2, int(candidate.extra.get('of_rank') or 0)))
        pool = []
        while mine or near:
            pool += mine[:NEAR_TURN - 1] + near[:1]
            mine, near = mine[NEAR_TURN - 1:], near[1:]
        pool.sort(key=lambda candidate: not self._cached(candidate))   # What is on disk costs nothing.
        untrusted = self._refresh([candidate for candidate in pool if candidate.key not in checked])
        # With a stock library at hand, part of the time is kept for it: the objects of a story (a clock, a
        # telegraph key) are in no archive category.
        deadline = getattr(self.http, 'deadline', None)
        stock = self.stock is not None and any(stock_queries(line) for line in open_lines)
        kept = STOCK_SHARE * float(self.time_limit or 0.0) if stock else 0.0
        spare = min(STOCK_DOWNLOADS, self.downloads_left // 4) if stock else 0

        def late() -> bool:
            return self._out_of_time() or (deadline is not None and self.http.clock() >= deadline - kept)

        for candidate in pool:
            if candidate.key in checked:
                continue
            if candidate.key in untrusted:
                self._refused[candidate.key] = 'licence not confirmed again (Commons not reachable)'
                continue
            if not self._cached(candidate) and (late() or self.downloads_left <= spare):
                self._refused.setdefault(candidate.key, 'not downloaded: the time or the download limit ran out')
                continue
            ok, why = gate(candidate)   # Again: after the fresh lookup.
            if not ok:
                self._refused[candidate.key] = why
                continue
            try:
                checked[candidate.key] = self.check(candidate)
            except Exception as exc:  # noqa: BLE001 - one picture failing never stops the video
                checked[candidate.key] = None
                self.report['errors'].append(f'check {clean_title(candidate.title)}: {type(exc).__name__}: {exc}')
        ready = []
        for candidate in pool:
            got = checked.get(candidate.key)
            if not got:
                self._refused.setdefault(candidate.key, self.why.get(candidate.key) or 'could not be checked')
                continue
            if got['safety'].get('person') and not ((tier_of(candidate) == 'own' or candidate.extra.get('period'))
                                                    and of_the_time(candidate, years) and candidate.year < 1990):
                # People in it: a stranger is never part of the story, and a modern visitor is a private person.
                self._refused[candidate.key] = 'people in it, and not of the story\'s time'
                continue
            candidate.extra['page'] = tier_of(candidate) != 'stock' and a_page(got['picture'])
            ready.append((candidate, got))
        if any(candidate.extra.get('inside') for candidate, _ in ready):   # The cockpit of a Finnish airliner stood in the first half minute of a story about a B-24.
            for candidate, _ in ready:
                if candidate.extra.get('of') == 'cockpit':
                    self._refused[candidate.key] = 'the cockpit of another plane, and there is one of its own type'
            ready = [pair for pair in ready if pair[0].extra.get('of') != 'cockpit']
            if years and max(years) < MODERN_BEFORE and sum(bool(candidate.extra.get('inside') and got.get('grayscale')) for candidate, got in ready) >= 2:
                for candidate, got in ready:   # The factory's own negatives of 1945, before a museum's colour photo with a yellow card in it.
                    if candidate.extra.get('inside') and not got.get('grayscale'):
                        self._refused[candidate.key] = 'a colour photo of today, and there are old ones of the same cockpit'
                ready = [pair for pair in ready if not pair[0].extra.get('inside') or pair[1].get('grayscale')]
        typed = [pair for pair in ready if pair[0].extra.get('type') and not pair[0].extra.get('inside')]
        if typed:   # "819th Bombardment Squadron - B-24 Liberator" is a hangar: shown while the men jump out of the plane.
            looks_ = np.asarray(self.matcher.logits([got['picture'] for _, got in typed], list(MACHINE_LABELS)), np.float64)
            hidden = {candidate.key for (candidate, _), looks in zip(typed, looks_) if not shows_machine(looks)}
            for key in hidden:
                self._refused[key] = 'its machine is not what it shows'
            flying = [pair for pair, looks in zip(typed, looks_) if pair[0].key not in hidden and looks[0] == max(looks[:3])]
            if flying:
                number = np.asarray(self.matcher.logits([got['picture'] for _, got in flying], list(ONE_OR_SEVERAL)), np.float64)
                alone, snow = flown_alone(lines), snow_told(lines)
                for (candidate, _), (one, formation, few, snowy) in zip(flying, number):
                    several = max(formation, few)
                    candidate.extra.update(several=bool(several > one and several >= SEVERAL_SEEN), alone=alone, snowy=bool(snowy >= SNOW_UNDER and not snow))
            ready = [pair for pair in ready if pair[0].key not in hidden]
        ready = self._no_notice(ready)
        ready = self._no_strangers_hand(ready, usable)
        ready = self._no_room_of_today(ready, years)   # For every story: it stood among the desert's rules, and only a desert story had it.
        if chutes := [pair for pair in ready if pair[0].extra.get('of') == 'parachute']:
            for (candidate, _), (air, ground) in zip(chutes, np.asarray(self.matcher.logits([got['picture'] for _, got in chutes], list(CHUTE_LABELS)), np.float64)):
                candidate.extra['landed'] = bool(ground > air and ground >= CHUTE_FLOOR)
        if ready and any(in_the_wild(line) for line in open_lines):
            seen = np.asarray(self.matcher.logits([got['picture'] for _, got in ready], [BUILT_LABEL]), np.float64).reshape(-1)
            for (candidate, _), look in zip(ready, seen):
                candidate.extra['built'] = bool(look >= BUILT_FLOOR)
        if ready and any(A_DESERT.search(line.picture or line.say) for line in open_lines):
            grounds = np.asarray(self.matcher.logits([got['picture'] for _, got in ready], list(GROUND_LABELS)), np.float64)
            for (candidate, _), looks in zip(ready, grounds):
                candidate.extra['wet'] = wet_ground(looks)
            if not any(OASIS_WORDS.search(line.picture or '') for line in lines):   # Where the story has no water, nobody may see any.
                for (candidate, _), looks in zip(ready, grounds):
                    if oasis(looks) and tier_of(candidate) not in ('own', 'stock') and not candidate.extra.get('type') and kind_of(candidate) == 'photo':
                        self._refused[candidate.key] = 'water or palms in a story that has none'
                ready = [pair for pair in ready if self._refused.get(pair[0].key) != 'water or palms in a story that has none']
            ready = self._no_desert_of_today(ready, years)
            planes = [pair for pair in ready if pair[0].extra.get('type')]
            if planes:
                jump = next((line.index for line in lines if JUMPED.search(f'{line.picture} {line.say}')), None)
                under = np.asarray(self.matcher.logits([got['picture'] for _, got in planes], list(PLANE_LABELS)), np.float64)
                for (candidate, _), (flying, parked, green, snow, cloud) in zip(planes, under):
                    candidate.extra['parked'] = bool(parked - flying >= PARKED_BY)
                    if jump is not None and (green >= GREEN_BELOW or snow >= SNOW_BELOW and snow > cloud):
                        candidate.extra['green_until'] = 0 if green >= GREEN_BELOW else jump - 1   # Woods nowhere, the Alps on the way.
        ready = self._not_another(ready, plan)
        self._ready = ready
        texts = [fill_text(line) for line in open_lines] + [line.say or fill_text(line) for line in open_lines]

        def looks() -> object:
            return np.asarray(self.matcher.logits([got['picture'] for _, got in ready], texts), np.float64)

        table = looks() if ready else None
        placed = self._place(ready, table, open_lines, by_index, plan, uses) if ready else {}
        thin = self._thinned(ready, placed)
        if len(thin) < len(ready):   # One visitor's forty photos of the same rocks: the best few, and the other lines look elsewhere.
            self._spares = [ready[row] for row in range(len(ready)) if row not in set(thin)]
            ready, table = [ready[row] for row in thin], table[thin]
            self._ready = ready
            placed = self._place(ready, table, open_lines, by_index, plan, uses) if ready else {}
        if self.stock is not None:
            # A line the story's own pictures only just reach (a telegram, with a photo of the island) may find a real
            # photo of the very thing in the stock library: both are then compared again, over the whole video.
            wanting = [line for line in open_lines if line.index not in placed]
            wanting += [line for line in open_lines if line.index in placed and placed[line.index][1][5] < FILL_SURE]
            more = self._stock(plan, wanting) if wanting else []
            if more:
                ready += more
                table = looks()
                placed = self._place(ready, table, open_lines, by_index, plan, uses)
        for line in open_lines:
            if line.index in placed:
                row, (score, look, said, words, _, _) = placed[line.index]
                self._show(*ready[row], line, uses, chosen, years, look, said, words, score)
        if ready and is_story(plan):
            self._lines, self._filled = lines, (ready, table, open_lines)
            self._place_shots(ready, table, open_lines, uses, chosen, years, sum(len(str(line.say or '').split()) for line in lines))
        for line in open_lines:
            if line.index not in chosen and notes.get(line.index) in (None, '', 'no picture names this line'):
                notes[line.index] = 'no real picture names this line or looks like it'

    def _no_desert_of_today(self, ready: list, years: list[int]) -> list:
        """The pictures without a tourist's desert, for a story from before cars drove there (DESERT_TODAY). Only photos of our own time are asked."""
        import numpy as np
        asked = [(candidate, got) for candidate, got in ready if kind_of(candidate) == 'photo' and not candidate.extra.get('type')
                 and tier_of(candidate) != 'stock' and not (candidate.year is not None and candidate.year < 1990)]
        if not asked or not years or max(years) >= MODERN_BEFORE:
            return ready
        seen = np.asarray(self.matcher.logits([got['picture'] for _, got in asked], [label for _, label, _ in DESERT_TODAY]), np.float64)
        out = {candidate.key: why for (candidate, _), looks in zip(asked, seen) if (why := desert_today(looks))}
        for key, why in out.items():
            self._refused[key] = f'the desert of today: {why}'
        return [pair for pair in ready if pair[0].key not in out]

    def _printed(self, checked: dict, table: dict) -> dict:
        """How much each photo of the shortlists that is not the story's own looks like a printed notice (NOTICE_LABELS), {key: logit}."""
        import numpy as np
        asked = {row['candidate'].key: checked[row['candidate'].key]['picture'] for rows in table.values() for row in rows
                 if checked.get(row['candidate'].key) and tier_of(row['candidate']) != 'own' and kind_of(row['candidate']) == 'photo'}
        if not asked:
            return {}
        try:
            looks = np.asarray(self.matcher.logits(list(asked.values()), list(NOTICE_LABELS)), np.float64).reshape(len(asked), -1)
        except Exception:  # noqa: BLE001 - what cannot be looked at stays as it is
            log.debug('No look for printed notices', exc_info=True)
            return {}
        return {key: float(row.max()) for key, row in zip(asked, looks)}

    def _no_strangers_hand(self, ready: list, usable: list[Candidate]) -> list:
        """The pictures without other people's letters, for a story that has a letter of its own: a German's of 1906 stood under what the girl
        wrote to her grandparents, while her own page was there."""
        def by_hand(candidate: Candidate) -> bool:
            return bool(BY_HAND.search(' | '.join([clean_title(candidate.title), *candidate.categories])))
        if not any(tier_of(candidate) == 'own' and kind_of(candidate) == 'document' and by_hand(candidate) for candidate in usable):
            return ready
        out = {candidate.key for candidate, _ in ready if tier_of(candidate) != 'own' and by_hand(candidate)}
        for key in out:
            self._refused[key] = "somebody else's letter, and the story has its own"
        return [pair for pair in ready if pair[0].key not in out]

    def _no_notice(self, ready: list) -> list:
        """The pictures without those that show a museum's printed notice more than the thing it is about (a_notice)."""
        import numpy as np
        asked = [pair for pair in ready if tier_of(pair[0]) != 'own' and kind_of(pair[0]) == 'photo' and not pair[0].extra.get('page') and not pair[0].extra.get('seen')]
        if not asked:
            return ready
        seen = np.asarray(self.matcher.logits([got['picture'] for _, got in asked], list(NOTICE_LABELS)), np.float64)
        out = {candidate.key for (candidate, _), looks in zip(asked, seen) if a_notice(looks)}
        for key in out:
            self._refused[key] = "a museum's notice more than the thing itself"
        return [pair for pair in ready if pair[0].key not in out]

    def _no_room_of_today(self, ready: list, years: list[int]) -> list:
        """The pictures without another house's staircase of today (a handbag stood on it, in a story of 1892): a room that is only one of
        its kind and has no old date must be a black-and-white photo to stand in an old story. So must a page: the visitors' book of a
        hikers' cabin was the log of the Mary Celeste."""
        if not years or max(years) >= MODERN_BEFORE:
            return ready
        kept = []
        for candidate, got in ready:
            kind = candidate.extra.get('of')
            if (tier_of(candidate) == 'neighbour' and kinds.HAND_THINGS.search(str(candidate.extra.get('category') or '')) and not got.get('grayscale')
                    and (candidate.year is None or candidate.year > max(years) + kinds.AFTER) and not kinds.OLD_THING.search(f"{clean_title(candidate.title)} {candidate.description[:300]} "
                                                                                                                      f"{' '.join(candidate.categories)}")):
                self._refused[candidate.key] = 'a thing of today in an old story'   # An axe with an orange handle beside a can of beer, for 1932.
                continue
            if (kind in kinds.ROOMS or kind in kinds.PAPERS) and tier_of(candidate) != 'own' and not got.get('grayscale') \
                    and not (candidate.year is not None and candidate.year <= max(years) + kinds.AFTER):
                self._refused[candidate.key] = f'a {"page" if kind in kinds.PAPERS else "room"} of today in an old story'
                continue
            kept.append((candidate, got))
        return kept

    def _modern_seen(self, candidate: Candidate, picture) -> str:
        """The modern thing the picture check sees in a photo for a story from before MODERN_BEFORE (MODERN_SEEN), or ''. A
        picture of the story's own time has none, and a stock photo is judged by its own rules."""
        years = getattr(self, '_years', None) or []
        if not years or max(years) >= MODERN_BEFORE or tier_of(candidate) == 'stock' or of_the_time(candidate, years):
            return ''
        if candidate.year is not None and candidate.year < MODERN_BEFORE or kind_of(candidate) != 'photo':
            return ''
        import numpy as np
        try:
            seen = np.asarray(self.matcher.logits([picture], [asked for _, asked, _ in MODERN_SEEN]), np.float64).reshape(-1)
        except Exception:  # noqa: BLE001 - this check only ever takes a picture away
            return ''
        over = [(value - floor, name) for value, (name, _, floor) in zip(seen, MODERN_SEEN) if value >= floor]
        return max(over)[1] if over else ''

    @staticmethod
    def _thinned(ready: list, placed: dict) -> list[int]:
        """The rows of ready to keep: of a series of photos that are not the story's own ("Crystal Mountain 04", "... 21") only the
        SERIES_MOST that suit their lines best. placed: {line: (row, (score, ...))}."""
        best: dict[int, float] = {}
        for row, facts in placed.values():
            best[row] = max(best.get(row, -99.0), float(facts[0]))
        series: dict[str, list[int]] = {}
        for row, (candidate, _) in enumerate(ready):
            name = ' '.join(re.sub(r'[^a-z ]+', ' ', plain(clean_title(candidate.title))).split())
            if tier_of(candidate) != 'own' and len(name) > 5:
                series.setdefault(name, []).append(row)
        out = set(range(len(ready)))
        for rows in series.values():
            if len(rows) > SERIES_MOST:
                out -= set(sorted(rows, key=lambda row: -best.get(row, -99.0))[SERIES_MOST:])
        return sorted(out)

    def _early(self, candidate: Candidate, line: Line) -> bool:
        return too_early(candidate, line, getattr(self, '_plan', None) or {}, getattr(self, '_told', None) or []) or bool(another_sort(candidate, line))

    def _place_shots(self, ready: list, table, open_lines: list[Line], uses: list, chosen: dict, years: list[int],
                     total: int) -> None:
        """The real place under the lines that happen there. While the voice says that a ship blew her whistle and nobody
        answered, a film shows the island: a photo of the very place is true to that line, a painted ship is not. So as
        long as the video is under REAL_TARGET, the lines whose picture is set out of doors by day, at the story's own
        place (no other place named, no object that must be seen itself: INDOORS), get the photos of the place nobody
        used yet, each once, best fit first. total: the words of the whole video (its speaking time)."""
        said = lambda line: len(str(line.say or '').split())  # noqa: E731
        real = sum(said(line) for line in self._lines if line.index in chosen)
        shown = [entry[0] for entry in uses]
        rows = [row for row, (candidate, got) in enumerate(ready)
                if tier_of(candidate) == 'own' and kind_of(candidate) == 'photo' and not got['safety'].get('person') and not candidate.extra.get('page')
                and not WRITING.search(clean_title(candidate.title)) and not says_group(candidate.text())
                and not any(hamming(seen, got['hash']) <= SAME_PICTURE for seen in shown)]
        count, pairs = len(open_lines), []
        for column, line in enumerate(open_lines):
            scene = line.picture or line.say
            if line.index in chosen or line.places or line.wants or not by_day_outside(scene):
                continue
            for row in rows:
                look = float(table[row][column])
                if look < PLACE_SHOT_FLOOR:
                    continue
                candidate, got = ready[row]
                if self._early(candidate, line):   # A bent propeller in a museum is no place the men could be in.
                    continue
                wide, high = got['picture'].size
                score = look + FILL_SIZE * min(1.0, min(wide, high) / FRAME_HEIGHT) - (FILL_TALL if wide < high else 0.0) \
                    + 0.2 * min(6.0, max(0.0, float(table[row][count + column]) - 2 * FILL_FLOOR))
                pairs.append((score, row, column, look, float(table[row][count + column])))
        # The same for the lost machine: while its line shows the plane, a real bomber of its type and time is true to it, whatever
        # part of it the painting was to show. Two paintings of a cockpit failed, and the next picture stood there for 29 seconds.
        typed = [row for row, (candidate, got) in enumerate(ready)
                 if candidate.extra.get('type') and kind_of(candidate) == 'photo' and of_the_time(candidate, years) and not got['safety'].get('person')
                 and not candidate.extra.get('page') and not WRITING.search(clean_title(candidate.title)) and not says_group(candidate.text())
                 and not any(hamming(seen, got['hash']) <= SAME_PICTURE for seen in shown)]
        for column, line in enumerate(open_lines) if typed else ():
            later = line.years and years and max(line.years) > max(years) + 1
            if line.index in chosen or later or line.wants - {'map'} or not SHOWS_MACHINE.search(line.picture or ''):
                continue
            for row in typed:
                look = float(table[row][column])
                if look >= PLACE_SHOT_FLOOR and not self._early(ready[row][0], line) and not wrong_ground(ready[row][0], line):
                    pairs.append((look - 1.0, row, column, look, float(table[row][count + column])))
        given: list[int] = []
        for score, row, column, look, heard in sorted(pairs, reverse=True):
            line, (candidate, got) = open_lines[column], ready[row]
            if real >= (REAL_TARGET + PLACE_SHOT_MORE) * total and row not in typed:
                continue
            if line.index in chosen or any(hamming(ready[other][1]['hash'], got['hash']) <= SAME_PICTURE for other in given):
                continue
            self._show(candidate, got, line, uses, chosen, years, look, heard, [], FILL_FLOOR)
            chosen[line.index].scores['place_shot'] = True
            what = 'another of its type, of its time,' if row in typed else 'the story\'s own place'
            chosen[line.index].reason = f'{what} under its line ({look:.1f})'
            given.append(row)
            real += said(line)

    def _break_runs(self, ready: list, table, open_lines: list[Line], uses: list, chosen: dict, years: list[int]) -> None:
        """A photo of the place in the middle of more than LONG_RUN lines without a real picture: half a minute of paintings, one after the
        other, is where a viewer leaves. It stands on a line whose own words are out of doors by day ("...before Moore jumped off that
        boat") and do not say the thing its picture was to show, the one that parts the run best. The photo is one nobody shows, or the
        second view of another line, which has its own."""
        column_of, count = {line.index: column for column, line in enumerate(open_lines)}, len(open_lines)
        shown = [entry[0] for entry in uses if entry[2]]
        rows = [row for row, (candidate, got) in enumerate(ready)
                if tier_of(candidate) == 'own' and kind_of(candidate) == 'photo' and not got['safety'].get('person') and not candidate.extra.get('page')
                and not WRITING.search(clean_title(candidate.title)) and not says_group(candidate.text())]

        def lent(got: dict) -> list:
            return [(match, view) for match in chosen.values() for view in match.more
                    if id(view) in self._hashes and hamming(self._hashes[id(view)], got['hash']) <= SAME_PICTURE]

        def may(line: Line) -> bool:
            say = str(line.say or '')
            things = {stem(word) for query in stock_queries(line) for word in query.split()}
            return (line.index in column_of and bool(SAID_OUTSIDE.search(say)) and by_day_outside(say) and not line.wants
                    and not any(term_found(thing, plain(say)) for thing in things))

        tried: set[int] = set()
        for _ in range(len(self._lines)):
            runs, run = [], []
            for line in [*self._lines, None]:
                if line is None or line.index in chosen or STORMY.search(line.picture or line.say or ''):   # A storm is left to real film.
                    runs, run = runs + ([run] if len(run) > LONG_RUN else []), []
                else:
                    run.append(line)
            options = [(max(place, len(run) - 1 - place), line) for run in runs for place, line in enumerate(run)
                       if line.index not in tried and may(line)]
            if not options:
                return
            line = min(options, key=lambda option: option[0])[1]
            tried.add(line.index)
            column = count + column_of[line.index]
            free = [row for row in rows if not any(hamming(seen, ready[row][1]['hash']) <= SAME_PICTURE for seen in shown)
                    and not self._early(ready[row][0], line)]
            if not free:
                continue
            row = max(free, key=lambda row: float(table[row][column]) + FILL_SIZE * min(1.0, min(ready[row][1]['picture'].size) / FRAME_HEIGHT)
                      - (1.0 if lent(ready[row][1]) else 0.0))
            candidate, got = ready[row]
            for match, view in lent(got):
                match.more.remove(view)
            uses[:] = [entry for entry in uses if entry[2] or hamming(entry[0], got['hash']) > SAME_PICTURE]
            self._show(candidate, got, line, uses, chosen, years, float(table[row][column - count]), float(table[row][column]), [], FILL_FLOOR)
            chosen[line.index].scores['place_shot'] = True
            chosen[line.index].reason = 'the story\'s own place, between many paintings'
            shown.append(got['hash'])

    def _more_views(self, lines: list[Line], chosen: dict, uses: list, years: list[int]) -> None:
        """The photos of the story's own place that no line shows, given to the lines that already show it (Match.more): a line
        that stays on screen long is cut to another view of the place, not to a closer look at the same one. Each photo once, best fit
        first, one a line before any line gets a second. The edit shows only as many as the line has time for."""
        import numpy as np
        self._hashes: dict[int, int] = getattr(self, '_hashes', None) or {}   # Of the views given here, for _fresh.
        shown = [entry[0] for entry in uses]
        rows = [(candidate, got) for candidate, got in getattr(self, '_ready', None) or []
                if (tier_of(candidate) == 'own' and not built_since(candidate, getattr(self, '_plan', None) or {}, years) or candidate.extra.get('type') and of_the_time(candidate, years))
                and not AN_IDEA.search(f"{clean_title(candidate.title)} {' | '.join(candidate.categories)}")
                and kind_of(candidate) == 'photo' and not got['safety'].get('person') and not candidate.extra.get('page')
                and not WRITING.search(clean_title(candidate.title)) and not says_group(candidate.text()) and not A_PAGE.search(clean_title(candidate.title))
                and not A_BOOK.search(' | '.join(candidate.categories)) and not any(hamming(seen, got['hash']) <= SAME_PICTURE for seen in shown)]
        wanted = []
        for line in lines:
            match, scene = chosen.get(line.index), line.picture or line.say
            if (match is not None and match.kind == 'photo' and not match.is_person and not match.victim
                    and (match.scores.get('type') or match.scores.get('tier') == 'own' and by_day_outside(scene))):
                wanted.append((line, scene))
        if not rows or not wanted:
            return
        table = np.asarray(self.matcher.logits([got['picture'] for _, got in rows], [scene for _, scene in wanted]), np.float64)
        table = table.reshape(len(rows), len(wanted))
        given: list[int] = []
        again = self._second_showings(uses)   # These lines come first (turn 0): without a photo of their own the edit shows none at all.
        for turn in range(0, MORE_VIEWS + 1):
            for look, row, column in sorted(((float(table[row][column]), row, column) for row in range(len(rows)) for column in range(len(wanted))),
                                            reverse=True):
                line, (candidate, got) = wanted[column][0], rows[row]
                match = chosen[line.index]
                if self._early(candidate, line) or wrong_ground(candidate, line) or bool(candidate.extra.get('type')) != bool(match.scores.get('type')) \
                        or wrong_ship(line, candidate, getattr(self, '_plan', None) or {}) or another_town(candidate, line):
                    continue   # Another bomber follows a bomber, never the crew's own places.
                if len(match.more) >= max(1, turn) or row in given or look < PLACE_SHOT_FLOOR or not turn and line.index not in again:
                    continue
                if any(hamming(rows[other][1]['hash'], got['hash']) <= SAME_PICTURE for other in given):
                    continue
                made: dict[int, Match] = {}
                self._show(candidate, got, line, [], made, years, look, look, [], FILL_FLOOR)
                match.more.append(made[line.index])
                self._hashes[id(match.more[-1])] = got['hash']
                given.append(row)
        self.report['more_views'] = len(given)

    def _who_is_gone(self, plan: dict, lines: list[Line], usable: list[Candidate], checked: dict, chosen: dict, uses: list, years: list[int]) -> None:
        """On the sentence that says a man is dead we see him once more, though his photo was shown when we met him: "Phillips didn't make it" had an
        empty deck, because all four scans of his portrait are one photo."""
        keys = {person['name']: person.get('key') for person in plan_people(plan) if deceased(person)}
        for line in lines:
            about, match = [name for name in line.about if name in keys], chosen.get(line.index)
            if len(about) != 1 or not GONE.search(line.say) or not story_cast_says(line, about) or match is not None and (match.is_person or not (
                    match.scores.get('fill') or match.scores.get('tier') == 'stock')):
                continue
            for candidate in sorted((one for one in usable if checked.get(one.key) and face_of(one, plan) == keys[about[0]]), key=lambda one: -min(fetched_size(one))):
                got = checked[candidate.key]
                group = next((entry for entry in uses if hamming(entry[0], got['hash']) <= SAME_PICTURE), None)
                if a_crowd(got['picture']) or group and (group[1] > MAX_USES or any(abs(other.index - line.index) < GONE_APART for other in group[2])):
                    continue
                for entry in uses if match is not None else ():
                    if match in entry[2]:
                        entry[2].remove(match)
                        entry[1] -= 1
                self._show(candidate, got, line, uses, chosen, years, 0.0, 0.0, about, FILL_FLOOR)
                chosen[line.index].is_person = chosen[line.index].victim = True
                chosen[line.index].reason = f'{about[0]}, who is gone'
                break

    @staticmethod
    def _any_room(match: Match, line: Line, about: frozenset) -> bool:
        """A library's photo of some room, on a sentence that says who and no thing: the person himself is the better picture."""
        said = plain(line.say)
        return bool(match.scores.get('tier') == 'stock' and len(about) == 1 and story_cast_says(line, about) and A_ROOM.search(str((match.licence or {}).get('title') or ''))
                    and not A_ROOM.search(line.say) and not any(len(word) > 3 and re.search(rf'\b{re.escape(stem(word))}', said) for word in re.findall(
                        r'[^\W\d_]+', plain((match.licence or {}).get('title') or ''))))

    def _the_people(self, plan: dict, lines: list[Line], usable: list[Candidate], checked: dict, chosen: dict, uses: list, years: list[int]) -> None:
        """A line about the story's people that found no picture of what it says gets one of their own photos. Eleven real photos of Bonnie and
        Clyde were left over while "he comes home on crutches" and "they rob filling stations" were painted (29 December 2026). Each photo
        once, never two such lines close together (PEOPLE_APART: old film keeps its place), those of the line's own people alone first."""
        who, folk = story_cast(plan), {person['name']: person for person in plan_people(plan)}
        used = {match.licence.get('source_url') for match in chosen.values() if match} | {match.licence.get('source_url') for entry in uses for match in entry[2]}
        have = []
        for candidate in usable:
            title = clean_title(candidate.title)
            if tier_of(candidate) != 'own' or kind_of(candidate) not in ('photo', 'portrait') or candidate.file_url in used or NOT_HIM.search(title) \
                    or HIS_PLACE.search(title) or HIS_THING.search(title) or taken_lately(candidate) or resolution_score(candidate)[1] or years and candidate.year is not None \
                    and not min(years) - PEOPLE_YOUNGER <= candidate.year <= max(years) + 1 or candidate.year is None and timeless(candidate):
                continue
            shown = who.shown(title, candidate.categories)
            if shown and all(deceased(folk[name]) for name in shown):
                have.append((candidate, frozenset(shown), bool(who.stranger(title, candidate.categories))))
        given, met = [], self._first_named(plan, lines)
        # First the lines that are about exactly the people of a photo: the two of them at their camp stood under "he's out there in the heat",
        # in prison, and not under "from then on they live in the car".
        for exactly, line in [(True, line) for line in lines] + [(False, line) for line in lines]:
            about = frozenset(name for name in line.about if name in folk)
            stands = chosen.get(line.index)
            if stands is not None and self._any_room(stands, line, about):   # "Phillips didn't make it" had a stranger's chair by a fireplace, and three photos of him lay unused.
                stands = None
            if stands is not None or not about or line.wants & {'map', 'document', 'newspaper'} or any(abs(line.index - other) < PEOPLE_APART for other in given):
                continue
            told = (line.years or years or [0])[0]
            rows = sorted((row for row in have if row[1] & about and (not exactly or row[1] == about and not row[2])), key=lambda row: (row[2], row[1] != about, bool(row[1] - about), abs((row[0].year or told) - told),
                                                                                  -min(fetched_size(row[0]))))
            for row in rows:
                candidate, shown, _ = row
                if any(met.get(name, -1) > line.index for name in shown):
                    continue   # The two of them stood under "her husband's in prison", a line before the story meets him.
                if too_early(candidate, line, plan, years) or [candidate.page_url, line.index] in ((plan.get('looked_out') or {}).get('pairs') or ()):
                    continue
                if candidate.key not in checked:
                    if candidate.key in self._refused or not self._cached(candidate) and self._out_of_time():
                        continue
                    try:
                        checked[candidate.key] = self.check(candidate) if gate(candidate)[0] else None
                    except Exception:  # noqa: BLE001 - then without this photo
                        checked[candidate.key] = None
                got = checked[candidate.key]
                if not got or not ((got['safety'] or {}).get('person') or kind_of(candidate) == 'portrait') or any(
                        hamming(entry[0], got['hash']) <= SAME_PICTURE for entry in uses if entry[0] is not None):
                    have.remove(row)
                    continue
                for entry in uses if line.index in chosen else ():
                    if chosen[line.index] in entry[2]:
                        entry[2].remove(chosen[line.index])
                        entry[1] -= 1
                self._show(candidate, got, line, uses, chosen, years, 0.0, 0.0, sorted(shown & about), FILL_FLOOR)
                match = chosen[line.index]
                match.is_person = match.victim = True
                match.reason = f'a photo of {", ".join(sorted(shown))}'
                have.remove(row)
                given.append(line.index)
                break
        self.report['the_people'] = sorted(given)

    @staticmethod
    def _in_page_order(lines: list[Line], usable: list[Candidate], chosen: dict, uses: list) -> None:
        """The numbered pages of one document are shown in their order, the last one where it is read out last. "The last thing in it is under
        Monday, April twelfth: no help yet, very cold night" stood over the writer's portrait, and the very page with these words had gone to a
        line about the Thursday before (30 December 2026)."""
        books: dict[str, dict[int, str]] = {}
        for candidate in usable:
            if tier_of(candidate) == 'own' and (page := page_number(candidate)):
                books.setdefault(page[0], {}).setdefault(page[1], candidate.file_url)
        for stem, pages in books.items():
            shown = {url: index for index, match in chosen.items() if match and match.kind == 'document' and (url := match.licence.get('source_url')) in pages.values()}
            order = [url for _, url in sorted(pages.items()) if url in shown]
            if len(order) < 2:
                continue
            words = [word for word in re.findall(r"[^\W\d_]{3,}", stem)]
            about = [line for line in lines if all(re.search(rf'\b{re.escape(word)}', plain(line.say or '')) for word in words)
                     and READ_OUT.search(line.say or '')]
            if len(about) < len(order):
                continue
            to = dict(zip(order, (line.index for line in about[-len(order):])))
            if all(shown[url] == index for url, index in to.items()):
                continue
            moved = {index: chosen.pop(shown[url]) for url, index in to.items()}
            for line in lines:
                if line.index in moved:
                    if chosen.get(line.index) is not None:
                        ArchiveFinder._take_off(line, chosen, uses)
                    moved[line.index].index = line.index
                    chosen[line.index] = moved[line.index]

    def _page_when_said(self, plan: dict, lines: list[Line], usable: list[Candidate], checked: dict, chosen: dict) -> None:
        """A page comes when the voice comes to it: "The next February they find the five, and Toner's diary is with them". Until then the photo of
        what is told first is shown, when it stands on the next line and that line has somebody's face to show instead."""
        faces = {name for candidate in usable if checked.get(candidate.key) and (name := face_of(candidate, plan))}
        known = {person['name'] for person in plan_people(plan) if person.get('key') in faces}
        for line, after in zip(lines, lines[1:]):
            match, photo = chosen.get(line.index), chosen.get(after.index)
            if match is None or photo is None or match.kind != 'document' or photo.kind != 'photo' or match.faces or photo.faces or photo.scores.get('tier') != 'own':
                continue
            say = plain(line.say or '')
            page = kinds.PAGE_SAID.search(say)
            first = say[:page.start()] if page else ''
            title = {word for word in re.findall(r"[^\W\d_]{4,}", plain(str(photo.licence.get('title') or ''))) if word not in SAYS_LITTLE}
            if len(first.split()) < kinds.PAGE_WORDS or not any(re.search(rf'\b{re.escape(word)}\b', first) for word in title) \
                    or not any(person['name'] in known for person in after.people):
                continue
            owner = re.search(r"([^\W\d_]+)['\u2019]s\s+(?:[\w-]+\s+)?$", first)   # "...and Toner's diary": at his name.
            match.scores['said'] = owner[1] if owner else page.group(0)
            photo.index, photo.faces = line.index, [match]
            chosen[line.index] = photo
            del chosen[after.index]

    def _faces(self, plan: dict, lines: list[Line], usable: list[Candidate], checked: dict, chosen: dict, years: list[int]) -> None:
        """The face of everybody a line names, to be shown when the voice says the name (Match.faces, cutplan.faces_on_names). One line
        named five men over one man's photo for 20 seconds, another said "Guy Shelley" over Vernon Moore. Who has no picture gets the
        crew's: nobody's face stands under another name. A man alone in a line is shown FACE_TIMES times in all, never in lines close
        together; a page that is read out stays."""
        def looked(candidate: Candidate) -> dict | None:
            if candidate.key not in checked:
                if candidate.key in self._refused or not self._cached(candidate) and self._out_of_time():
                    return None
                try:
                    checked[candidate.key] = self.check(candidate) if gate(candidate)[0] else None
                except Exception:  # noqa: BLE001 - then without this face
                    checked[candidate.key] = None
            return checked[candidate.key]

        found: dict[str, list[tuple]] = {}
        for candidate in sorted(usable, key=lambda one: -min(fetched_size(one))):
            name = face_of(candidate, plan)
            if name and len(found.get(name, ())) < FACE_PHOTOS and not resolution_score(candidate)[1]:
                got = looked(candidate)
                if got and ((got['safety'] or {}).get('person') or kind_of(candidate) == 'portrait') and not any(
                        hamming(other['hash'], got['hash']) <= SAME_PICTURE for _, other in found.get(name, ())) and not a_crowd(got['picture']):
                    found.setdefault(name, []).append((candidate, got))
        if not found:
            return

        prints = {candidate.file_url: checked[candidate.key]['hash'] for candidate in usable if checked.get(candidate.key)}

        def its(match: Match | None, pair: tuple) -> bool:
            """This match shows that photo, from whichever of its scans: Phillips' portrait came over his portrait."""
            url = (match.licence or {}).get('source_url') if match is not None else None
            return url is not None and (url == pair[0].file_url or url in prints and hamming(prints[url], pair[1]['hash']) <= SAME_PICTURE)

        def face(name: str, index: int) -> tuple:
            """The photo of him that was shown the least so far, then the one shown furthest from this line, then the largest: one of Clyde came
            three times while others lay there."""
            seen = [(one, abs(match.index - index)) for match in chosen.values() if match for one in (match, *match.faces)]
            return min(found[name], key=lambda pair: (sum(its(one, pair) for one, _ in seen), -min((away for one, away in seen if its(one, pair)), default=999)))
        crew = [(candidate, checked[candidate.key]) for candidate in usable if tier_of(candidate) == 'own' and checked.get(candidate.key)
                and kind_of(candidate) in ('photo', 'portrait') and candidate.year is not None and candidate.year < 1990
                and THE_GROUP.search(plain(clean_title(candidate.title))) and not NOT_HIM.search(clean_title(candidate.title))
                and (checked[candidate.key]['safety'] or {}).get('person')]
        crew.sort(key=lambda pair: -min(pair[1]['picture'].size))
        met: set[str] = set()   # Who has no picture of his own and was shown among the crew when his full name was said.
        turn, times, last, final, own = 0, {}, {}, (-9, ''), set()   # final: the last face there was. own: whose photo stood on a line of his own.

        def group(index: int, must: bool = True) -> tuple | None:
            """The crew's photo whose turn it is, and not the one the line before or the line after shows: the same nine men stood there for twelve
            seconds with a second of night sky in between, and for eighteen seconds over the end of a chapter (the test video of 30 December 2026).
            A man in a list of names must have one, so that no face stands under another name; a man alone goes without."""
            nonlocal turn
            near = [one for at in (index - 1, index + 1) if (beside := chosen.get(at)) is not None for one in (beside, *beside.faces)]
            for step in range(len(crew)):
                pair = crew[(turn + step) % len(crew)]
                if not any(its(one, pair) for one in near):
                    turn += step + 1
                    return pair
            if not must:
                return None
            turn += 1
            return crew[(turn - 1) % len(crew)]

        def made(pair: tuple, line: Line, said: str) -> Match:
            out: dict[int, Match] = {}
            self._show(*pair, line, [], out, years, 0.0, 0.0, [], FILL_FLOOR)
            match = out[line.index]
            match.is_person = match.victim = True
            match.scores['said'], match.reason = said, f'the face of {said}' if said else 'the crew'
            return match

        # name: a person's key, his surname, or his first name and surname where two of them share it (cast.py). word: what the line calls him.
        folk, who = {person['name']: person for person in plan_people(plan) if person.get('key')}, story_cast(plan)
        names = {person['key'] for person in folk.values() if len(re.findall(r'[^\W\d_]+', plain(person['name']))) >= 2 and deceased(person)}
        firsts = {person['key']: word[0] for person in folk.values() if len(word := re.findall(r'[^\W\d_]+', plain(person['name']))) >= 2}
        given = 0
        for line in lines:
            say, match = plain(line.say), chosen.get(line.index)
            said = [(hit.start(), key, word) for _, name, word in who.named(line.say) if (key := folk[name]['key'] if name in folk else '') in names
                    and (hit := re.search(rf'\b{re.escape(plain(word))}\b', say))]
            # "...they find Rip.": called by his short name, where the line is about him.
            said += [(re.search(rf'\b{short}\b', say).start(), name, short) for name in names if not re.search(rf'\b{re.escape(name)}\b', say)
                     and not any(key == name for _, key, _ in said) and (short := short_name(name, line.say)) and (re.search(FOUND_LINE.format(short), say) or re.search(INTRODUCED.format(short), say)
                                                                    or re.search(rf'\b{short}\W*$', say))]
            said.sort()
            # "His real name's Harold Ripslinger, he's a sergeant from Saginaw, and he keeps this small diary": the diary stood there for twelve
            # seconds, in the video's first half minute. It is he until the diary is said (cutplan.faces_on_names).
            if match is not None and any(one.kind == 'document' for one in match.faces):
                continue   # What he wrote comes at his name (_page_when_said).
            introduced = bool(match is not None and match.kind == 'document' and len(said) == 1 and said[0][1] in firsts
                              and re.search(rf'\b{re.escape(firsts[said[0][1]])}\b', say) and (page := kinds.PAGE_SAID.search(say, said[0][0]))
                              and len(say[said[0][0]:page.start()].split()) >= kinds.PAGE_WORDS)
            if (len(said) == 1 and (name := said[0][1]) not in found and name not in met and crew and rf'{firsts.get(name, "-")} {said[0][2]}' in say
                    and (match is None or match.kind == 'photo' and not match.is_person and not match.faces)):
                # "William Hatton, he's a lieutenant and he's the pilot": there is no portrait of him, and he is in the photo of the nine. Without a name on it.
                pair = group(line.index, must=False)
                if pair is None:
                    continue   # Every photo of them stands right beside this line: he is among them there.
                met.add(name)
                shown = made(pair, line, said[0][2])
                if match is None:
                    chosen[line.index] = match = made(pair, line, '')
                match.faces, given = [shown], given + 1
                continue
            if not said or not any(name in found for _, name, _ in said) or match is not None and match.kind not in ('photo', 'portrait') and not introduced:
                continue
            showing = next((name for name, pairs in found.items() for pair in pairs if its(match, pair)), '')
            if len(said) == 1:
                name, ahead = said[0][1], chosen.get(line.index + 1)
                if match is None and ahead is not None and len(found.get(name, ())) == 1 and its(ahead, found[name][0]):
                    continue   # Her only photo stands on the very next line.
                if showing == name and name not in own:
                    times[name], last[name] = times.get(name, 0) + 1, line.index
                    own.add(name)
                    continue
                # The edit shows no photo twice of itself: his face comes back as a face, or not at all. A line without a picture is
                # better with him than with a painted stranger.
                if not introduced and (times.get(name, 0) >= FACE_TIMES + (match is None) or final == (line.index - 1, name)
                                       or match is not None and showing != name and line.index - last.get(name, -99) < FACE_APART):
                    continue
            elif match is not None and all(line.index - last.get(name, -99) < FACE_APART for _, name, _ in said if name in found):
                continue   # They were all here a moment ago.
            elif match is None and (before := chosen.get(line.index - 1)) is not None and len({name for _, name, _ in said if name in found}) == 1 \
                    and before.licence.get('source_url') in {one.file_url for _, name, _ in said for one, _ in found.get(name, ())} and len(found[final[1]] if final[1] in found else ()) == 1:
                continue   # "Buck's been hit in the head, and Blanche has glass in her eyes": her one photo filled the line before.
            rows, his = [], {name: face(name, line.index) for _, name, _ in said if name in found}
            for _, name, word in said:
                if name in found:
                    rows.append(made(his[name], line, word))
                    times[name], last[name] = times.get(name, 0) + 1, line.index
                elif crew and len(said) > 1:
                    rows.append(made(group(line.index), line, word))
            if match is None or showing and len(said) > 1:   # Before the first name nobody's face is up, when the crew has a photo.
                base = made(group(line.index), line, '') if crew and len(said) > 1 else made(his[next(name for _, name, _ in said if name in found)], line, '')
                chosen[line.index] = match = base
            match.faces, given, final = rows, given + 1, (line.index, said[-1][1])
            for _, name, short in said if len(said) == 1 else ():
                if short != name and re.search(INTRODUCED.format(short), say):
                    times[name] -= 1   # Where we meet him does not count: "...they find Rip" went without his face.
        # Whose face each picture is, for the name on the screen the first time he is seen (edit_run._story_names).
        full = {person['key']: person['name'] for person in folk.values()}
        whose = {candidate.file_url: name for candidate in usable if (name := full.get(face_of(candidate, plan)) or pair_of(candidate, plan))
                 and not ((checked.get(candidate.key) or {}).get('picture') is not None and a_crowd(checked[candidate.key]['picture']))}
        for match in chosen.values():
            for one in (match, *match.faces):
                if whose.get(one.licence.get('source_url')) and (one.kind == 'portrait' or (one.scores.get('safety') or {'person': True}).get('person')):   # Not over a stone.
                    one.scores['who'] = whose[one.licence['source_url']]
        self.report['faces'] = {'people': sorted(found), 'lines': given}

    @staticmethod
    def _second_showings(uses: list) -> set[int]:
        """The lines whose picture an earlier line already showed. A picture that stays on for the very next line is one showing."""
        out: set[int] = set()
        for entry in uses:
            order = sorted(match.index for match in entry[2])
            out |= {after for before, after in zip(order, order[1:]) if after - before > 1}
        return out

    def _fresh(self, lines: list[Line], chosen: dict, uses: list) -> None:
        """No line shows a photo the video has shown before while another one fits. In the sixth trial 14 lines had a photo for the second
        time, the edit (which never repeats one) held the picture before it, and 50 photos of the island were left over. So such a line
        gets the first of its other views (_more_views), and a storm line, which gets none, is left to real film of a storm."""
        by_index, fresh = {line.index: line for line in lines}, 0
        # The crew's own photo comes back once, much later, where the line is about them all (the edit lets it: cutplan.free): "until there's
        # eight of them there together" is their photo and no empty dune.
        back = {order[1] for entry in uses if len(order := sorted(match.index for match in entry[2])) > 1 and order[1] - order[0] >= PEOPLE_BACK
                and entry[2] and all(match.is_person for match in entry[2]) and SAYS_MEN.search(getattr(by_index.get(order[1]), 'picture', '') or '')}
        # Whoever the line names keeps his own portrait: "Howard's eight." lost Howard's to the title page of a book, because "Nellie and Howard" had
        # shown it two lines before (there his face comes at his name: _faces).
        back |= {index for index in self._second_showings(uses) if (match := chosen.get(index)) is not None and match.is_person and index in by_index
                 and {person['name'] for person in by_index[index].people} & set(match.scores.get('hits') or ())}
        again = [by_index[index] for index in sorted(self._second_showings(uses) - back) if chosen.get(index) is not None and index in by_index]
        calm = [line for line in again if not chosen[line.index].more and not STORMY.search(line.picture or line.say or '')]
        others = self._unshown(calm, uses, chosen)
        sand = [ground_of(line)[0] for line in calm if line.index not in others and A_DESERT.search(line.picture or '')]   # Any other dune, before the same one again.
        others.update(self._unshown(sand, [*uses, *([got['hash'], 1, []] for _, got, _ in others.values())], chosen, OPEN_SAND_FLOOR) if sand else {})
        for index in sorted(self._second_showings(uses) - back):
            match, line = chosen.get(index), by_index.get(index)
            if match is None or line is None:
                continue
            view = match.more.pop(0) if match.more else self._as_view(line, *others[index]) if index in others else None
            if view is None and not STORMY.search(line.picture or line.say or '') and not match.scores.get('type'):
                continue   # (A bomber shown before is never shown again by the edit: its line is painted, or the one before it stands for 20 seconds.)
            for entry in uses:
                if any(kept is match for kept in entry[2]):
                    entry[2][:] = [kept for kept in entry[2] if kept is not match]
                    entry[1] = len(entry[2])
            if view is None:
                del chosen[index]
                continue
            view.more, view.scores['fresh'] = match.more, True
            chosen[index] = view
            uses.append([self._hashes[id(view)], 1, [view]])
            fresh += 1
        self.report['fresh'] = fresh

    def _unshown(self, lines: list[Line], uses: list, chosen: dict, floor: float = FILL_FLOOR) -> dict[int, tuple]:
        """{line: (candidate, what the check found, its look)}: for each of lines the best photo that no line shows, each once. The
        same rules as a first showing. Seven lines about the dunes had one photo of a dune between them, and twenty more lay there."""
        import numpy as np
        shown = [entry[0] for entry in uses] + [self._hashes[id(view)] for match in chosen.values() for view in match.more if id(view) in self._hashes]
        pool = [(candidate, got) for candidate, got in [*(getattr(self, '_ready', None) or []), *(getattr(self, '_spares', None) or [])]
                if kind_of(candidate) == 'photo' and not got['safety'].get('person') and not candidate.extra.get('page') and not candidate.extra.get('type')
                and not drawn(candidate) and not A_BOOK.search(' | '.join(candidate.categories)) and not any(hamming(seen, got['hash']) <= SAME_PICTURE for seen in shown)]
        if not lines or not pool:
            return {}
        table = np.asarray(self.matcher.logits([got['picture'] for _, got in pool], [fill_text(line) for line in lines]), np.float64).reshape(len(pool), len(lines))
        found, given = {}, []
        for look, row, column in sorted(((float(table[row][column]), row, column) for row in range(len(pool)) for column in range(len(lines))), reverse=True):
            line, (candidate, got) = lines[column], pool[row]
            if look < floor:
                break
            if line.index in found or any(hamming(pool[other][1]['hash'], got['hash']) <= SAME_PICTURE for other in given) \
                    or not self._fill_pair(candidate, line, getattr(self, '_plan', None) or {}, told=getattr(self, '_told', None)):
                continue
            found[line.index] = (candidate, got, look)
            given.append(row)
        return found

    def _as_view(self, line: Line, candidate: Candidate, got: dict, look: float) -> Match:
        made: dict[int, Match] = {}
        self._show(candidate, got, line, [], made, getattr(self, '_years', None) or [], look, look, [], FILL_FLOOR)
        self._hashes[id(made[line.index])] = got['hash']
        return made[line.index]

    def _own_parts(self, lines: list[Line], chosen: dict, uses: list) -> None:
        """What is left of the lost machine itself, under the lines that tell of it after it was found: its propeller, its wheel. "Inside
        the wrecked Lady Be Good" was painted as the inside of a van, while the real parts were shown as second views elsewhere."""
        import numpy as np
        plan, years = getattr(self, '_plan', None) or {}, story_years(getattr(self, '_plan', None) or {})
        names, shown = story_names(plan), [entry[0] for entry in uses]
        if not years or not names or not machine_story(plan):
            return
        whole = lambda text: all(re.search(rf'\b{re.escape(name)}', plain(text)) for name in names)  # noqa: E731
        rows = [(candidate, got) for candidate, got in getattr(self, '_ready', None) or [] if tier_of(candidate) == 'own' and kind_of(candidate) == 'photo'
                and whole(clean_title(candidate.title)) and not got['safety'].get('person') and not candidate.extra.get('page')
                and not says_group(candidate.text()) and not any(hamming(seen, got['hash']) <= SAME_PICTURE for seen in shown)]
        def open_(line: Line) -> bool:
            match = chosen.get(line.index)   # "Inside the wrecked Lady Be Good" had a dune: the dune comes after its propeller now.
            return match is None or bool(match.scores.get('fill')) and match.kind == 'photo' and not match.is_person and whole(line.picture) \
                and not whole((match.licence or {}).get('title') or '')
        open_lines = [line for line in lines if open_(line) and not line.wants - {'map'} and line.years and max(line.years) > max(years) + 1
                      and (whole(line.picture) or SHOWS_MACHINE.search(line.picture or ''))]
        if not rows or not open_lines:
            return
        table = np.asarray(self.matcher.logits([got['picture'] for _, got in rows], [fill_text(line) for line in open_lines]), np.float64).reshape(len(rows), -1)
        given, done = set(), set()
        for look, row, column in sorted(((float(table[row][column]), row, column) for row in range(len(rows)) for column in range(len(open_lines))), reverse=True):
            line = open_lines[column]
            if line.index not in done and row not in given and look >= PLACE_SHOT_FLOOR:
                before = chosen.get(line.index)
                for entry in uses if before is not None else ():
                    if any(kept is before for kept in entry[2]):
                        entry[2][:] = [kept for kept in entry[2] if kept is not before]
                        entry[1] = len(entry[2])
                self._show(*rows[row], line, uses, chosen, years, look, look, [], FILL_FLOOR)
                done.add(line.index)
                chosen[line.index].reason = f'a part of the machine itself ({look:.1f})'
                given.add(row)

    def _the_wreck(self, lines: list[Line], chosen: dict, uses: list) -> None:
        """Once the lost machine is found, its own photos are what the viewer has waited for: the lines that show it are cut to its others, the
        whole of it as it lay for the line that finds it. The last line keeps two, and the last picture of all is the whole wreck, alone where it
        lies: the film of 29 December ended on a plain rock for 26 seconds while the wreck from the air, its tail and its inside were not shown."""
        import numpy as np
        plan = getattr(self, '_plan', None) or {}
        years, names = story_years(plan), story_names(plan)
        if not years or not names or not machine_story(plan):
            return
        whole_name = lambda text: all(re.search(rf'\b{re.escape(name)}', plain(text or '')) for name in names)  # noqa: E731
        told = [line for line in lines if (match := chosen.get(line.index)) is not None and match.kind == 'photo' and not match.is_person
                and whole_name(clean_title((match.licence or {}).get('title') or '')) and line.years and max(line.years) > max(years) + 1]
        rows = [(candidate, got) for candidate, got in getattr(self, '_ready', None) or [] if tier_of(candidate) == 'own' and kind_of(candidate) == 'photo'
                and whole_name(clean_title(candidate.title)) and not got['safety'].get('person') and not candidate.extra.get('page')
                and not says_group(candidate.text()) and not any(hamming(entry[0], got['hash']) <= SAME_PICTURE for entry in uses)]
        rows = [row for number, row in enumerate(rows) if not any(hamming(other[1]['hash'], row[1]['hash']) <= SAME_PICTURE for other in rows[:number])]
        if not told or not rows:
            return
        texts = [text.format(name=' '.join(names), thing=machine_word(plan)) for text in WRECK_TEXTS]
        table = np.asarray(self.matcher.logits([got['picture'] for _, got in rows], [*texts, *(line.picture or line.say for line in told)]), np.float64).reshape(len(rows), -1)
        left = [row for row in range(len(rows)) if table[row][0] >= WRECK_SEEN]
        whole = lambda row: float(table[row][1])  # noqa: E731

        def give(line: Line, row: int) -> None:
            left.remove(row)
            view = self._as_view(line, *rows[row], float(table[row][2 + told.index(line)]))
            view.reason = 'the lost machine as it was found'
            chosen[line.index].more.append(view)
            uses.append([rows[row][1]['hash'], 1, []])

        last = told[-1] if told[-1] is lines[-1] else None
        closing = max((row for row in left if whole(row) >= WHOLE_WRECK and fetched_size(rows[row][0])[0] >= WRECK_WIDE), key=whole, default=None) if last is not None else None
        if closing is not None:
            left.remove(closing)   # Kept for the end, whatever the lines before it would like.
        for line in told if last is None else told[:-1]:
            for row in sorted(left, key=whole, reverse=True)[:MORE_VIEWS - len(chosen[line.index].more)]:
                if whole(row) >= WHOLE_WRECK:
                    give(line, row)
        if last is not None:
            room = MORE_VIEWS - len(chosen[last.index].more) - (closing is not None)
            for row in sorted(left, key=lambda row: float(table[row][-1]), reverse=True)[:max(0, room)]:
                give(last, row)
            if closing is not None:
                left.append(closing)
                give(last, closing)

    def _last_part(self, lines: list[Line], chosen: dict, uses: list) -> None:
        """The last line of the story is told over the lost machine itself, when its picture was to be that and another line has two parts of it:
        "...and a radio that still worked" was said over an empty dune, and the real propeller had been shown two minutes before."""
        names, end = story_names(getattr(self, '_plan', None) or {}), lines[-1] if lines else None
        whole = lambda text: bool(names) and all(re.search(rf'\b{re.escape(name)}', plain(text or '')) for name in names)  # noqa: E731
        real = lambda match: match is not None and match.kind == 'photo' and not match.is_person and whole((match.licence or {}).get('title'))  # noqa: E731
        if end is None or not whole(end.picture) or real(chosen.get(end.index)) or (now := chosen.get(end.index)) is not None and (now.is_person or now.kind != 'photo'):
            return
        for index in sorted(chosen, reverse=True):
            match = chosen[index]
            other = next((view for view in match.more if real(view)), None) if real(match) else None
            if other is None:
                continue
            chosen[index] = replace(other, more=[view for view in match.more if view is not other])
            alone = now is not None and now.path not in {kept.path for place, kept in chosen.items() if place != end.index}   # Else it is that line's.
            chosen[end.index] = replace(match, index=end.index, more=[*([replace(now, more=[])] if alone else []), *(now.more if now is not None else [])][:MORE_VIEWS])
            for entry in uses:
                entry[2][:] = [chosen[end.index] if kept is match else kept for kept in entry[2] if kept is not now]
                entry[1] = len(entry[2])
            uses.append([self._hashes.get(id(other), 0), 1, [chosen[index]]])
            if chosen[end.index].more:
                chosen[end.index].more[0].scores['cutaway'] = True
            chosen[end.index].reason = 'the lost machine itself, for the last line'
            return

    def _the_things(self, rows: list[tuple], chosen: dict, uses: list, years: list[int]) -> list[tuple]:
        """The rows of _things_first (lines about a thing, over a photo of empty scenery) that still need a painter. The others get the library's
        photo of that very thing, when there is one on this computer: a pair of flight boots and a canteen were painted (30 December 2026)
        while real ones lay on the shelf. The shelf had been asked for the lines without a photo only, and these had one, of sand."""
        import numpy as np
        if not rows or getattr(self, 'stock', None) is None:
            return rows
        plan, left, given = getattr(self, '_plan', None) or {}, [], []
        try:
            if not getattr(self, '_looked', None):
                self._looked = {candidate.key: (candidate, picture) for candidate, picture in self._shelf(plan, {})}
            looked = [(candidate, picture) for candidate, picture in self._looked.values() if self._cached(candidate)]
            if not looked:
                return rows
            rows = sorted(rows, key=lambda row: row[:3], reverse=True)
            table = np.asarray(self.matcher.logits([picture for _, picture in looked], [f'a photo of {row[4]}' for row in rows]), np.float64)
        except Exception as exc:  # noqa: BLE001 - then the painter gets them all, as before
            log.warning('The shelf could not be looked at', exc_info=True)
            self.report.setdefault('errors', []).append(f'the things: {type(exc).__name__}: {exc}')
            return rows
        for column, row in enumerate(rows):
            line = row[3]
            for place in np.argsort(-table[:, column]):
                candidate, score = looked[place][0], float(table[place][column])
                if score < THING_SURE:
                    left.append(row)
                    break
                if not self._fill_pair(candidate, line, plan):
                    continue
                got = self.check(candidate)
                if not got or got['safety'].get('person') or any(hamming(entry[0], got['hash']) <= SAME_PICTURE for entry in uses):
                    continue   # Nobody's hands, and nothing the video shows already.
                self._take_off(line, chosen, uses)
                self._refused.pop(candidate.key, None)
                self._show(candidate, got, line, uses, chosen, years, score, score, [], score)
                given.append(line.index)
                break
            else:
                left.append(row)
        self.report['the_things'] = sorted({*given, *(self.report.get('the_things') or ())})
        return left

    @staticmethod
    def _take_off(line: Line, chosen: dict, uses: list) -> None:
        """The line's photo is taken off it, and is free for another line."""
        match = chosen.pop(line.index)
        for entry in uses:
            if any(kept is match for kept in entry[2]):
                entry[2][:] = [kept for kept in entry[2] if kept is not match]
                entry[1] = len(entry[2])
        uses[:] = [entry for entry in uses if entry[2] or entry[1]]

    def _things_first(self, lines: list[Line], chosen: dict, uses: list, notes: dict, years: list[int] = ()) -> None:
        """A line that is about a thing and has a photo of empty scenery is left to the painter, the thing the voice names first, as long as
        THINGS_FLOOR of the speaking time stays real. Never more than two painted lines in a row. Its photo is free again: a long painted line is
        cut to the real ground it lies on (_people_views)."""
        from PIL import Image
        said = lambda line: len(str(line.say or '').split())  # noqa: E731
        total, real = sum(map(said, lines)), sum(said(line) for line in lines if line.index in chosen)
        rows = []
        for line in lines:
            match, thing = chosen.get(line.index), thing_of(line.picture or '')
            if not thing or match is None or match.kind != 'photo' or match.is_person or match.faces or match.scores.get('type') or not (match.scores.get('fill') or match.scores.get('place_shot')):
                continue
            try:
                with Image.open(match.path) as picture:
                    empty, seen = (float(score) for score in self.matcher.logits([picture.convert('RGB')], [EMPTY_LABEL, f'a photo of {thing}'])[0])
            except Exception:  # noqa: BLE001 - what cannot be looked at stays as it is
                log.debug('No look at %s', match.path, exc_info=True)
                continue
            if empty < EMPTY_SEEN or seen >= THING_SEEN:
                continue
            heard = plain(line.say or '')
            named = any(term_found(noun, heard) for noun in re.findall(r"[a-z]{4,}", plain(thing)) if noun not in DESCRIPTIVE)
            rows.append((2 if named else 1 if ANYBODY.search(thing) else 0, -said(line), -line.index, line, thing))   # The short ones first: more is shown.
        rows = self._the_things(rows, chosen, uses, list(years))
        given = []
        for _, _, _, line, thing in sorted(rows, key=lambda row: row[:3], reverse=True):
            words = said(line)
            spoken = [other.index for other in lines if other.say]
            at = spoken.index(line.index) if line.index in spoken else -1
            if at < 0 or real - words < THINGS_FLOOR * total:
                continue
            run, step = 1, 1
            for step in (-1, 1):
                place = at + step
                while 0 <= place < len(spoken) and spoken[place] not in chosen:
                    run, place = run + 1, place + step
            if run > 2:
                continue
            self._take_off(line, chosen, uses)
            real -= words
            notes[line.index] = f'only empty scenery for "{thing}": it is painted'
            given.append(line.index)
        self.report['things_first'] = sorted({*given, *(self.report.get('things_first') or ())})

    def _people_views(self, lines: list[Line], usable: list[Candidate], checked: dict, chosen: dict, uses: list) -> None:
        """Something to cut to where one photo of people would stand through a long line: the person's own paper, when the line is about
        it ("he's got a diary on him"), else the ground they walk on, when the line is set there. A long line on one view of a place gets another
        view, and the last line of the story ends on the open place it happened in: the end screen stands on it for a quarter of a minute."""
        def add(line: Line, found: tuple) -> None:
            chosen[line.index].more.append(self._as_view(line, *found))
            chosen[line.index].more[-1].scores['cutaway'] = True   # Chosen for a photo of people (edit_run._other_views).
            self.report['more_views'] = int(self.report.get('more_views') or 0) + 1

        end = lines[-1] if lines else None
        if end is not None and (match := chosen.get(end.index)) is not None and not match.is_person and not match.more:
            # The desert, the sea, the cliffs: open ground. A story of a town ended with two engravings of carriages after the photo of the family's grave.
            place = next((line.picture for line in reversed(lines[:-1]) if by_day_outside(line.picture or '') and OPEN_PLACE.search(line.picture) and not IN_TOWN.search(line.picture)), '')
            asked, floor = ground_of(replace(end, picture=place))
            for _ in range(MORE_VIEWS if place else 0):
                for found in self._unshown([asked], uses, chosen, floor).values():
                    add(end, found)
        long = [line for line in lines if (match := chosen.get(line.index)) is not None and not match.more and not match.faces
                and len(str(line.say or '').split()) >= (LONG_PERSON if match.is_person and not match.scores.get('who') else LONG_PLACE)]
        names = story_names(getattr(self, '_plan', None) or {})
        part = lambda match: bool(names) and all(re.search(rf'\b{re.escape(name)}', plain((match.licence or {}).get('title') or '')) for name in names)  # noqa: E731
        ground = [line for line in long if not chosen[line.index].is_person and chosen[line.index].kind == 'photo'
                  and not chosen[line.index].scores.get('type') and (by_day_outside(line.picture or '') or part(chosen[line.index]))]   # Its wheel, then where it lay.
        for line in (line for line in long if chosen[line.index].is_person):
            names = {person['tokens'][-1] for person in line.people if not person.get('called')}
            paper = next((candidate for candidate in usable if 'document' in line.wants and tier_of(candidate) == 'own' and kind_of(candidate) == 'document'
                          and checked.get(candidate.key) and any(re.search(rf'\b{re.escape(name)}', plain(clean_title(candidate.title))) for name in names)), None)
            if paper is not None:
                chosen[line.index].more.append(self._as_view(line, paper, checked[paper.key], 0.0))
                chosen[line.index].more[-1].scores['cutaway'] = True
            elif on_open_ground(line.picture or ''):
                ground.append(line)
        for line in ground:
            asked, floor = ground_of(line)
            for found in self._unshown([asked], uses, chosen, floor).values():
                add(line, found)
        # A long line that stays painted is cut to the real ground it happens on: 25 seconds had nothing real in them. The photo travels with the
        # nearest line that has one, and is that painted line's alone (edit_run._other_views).
        scene = getattr(self, '_scene_of', None) or {}   # The edit builds one chapter at a time: a photo lent across its end would never be seen.
        for line in (line for line in lines if line.index not in chosen and len(str(line.say or '').split()) >= LONG_PLACE and on_open_ground(line.picture or '')):
            near = min((index for index in chosen if abs(index - line.index) <= 5 and scene.get(index) == scene.get(line.index)), key=lambda index: abs(index - line.index), default=None)
            asked, floor = ground_of(line)
            for found in self._unshown([asked], uses, chosen, floor).values() if near is not None else ():
                view = self._as_view(line, *found)
                view.scores['lent'] = True
                chosen[near].more.append(view)
                self.report['more_views'] = int(self.report.get('more_views') or 0) + 1

    def _not_another(self, ready: list, plan: dict) -> list:
        """Drops the neighbour and stock pictures that LOOK like the story's kind of landmark (another lighthouse
        on its cliff), whatever their titles say. A photo of a part of one (its lens, its stair) does not look like it."""
        import numpy as np
        kind = story_landmark(plan)
        names = story_names(plan)
        asked = [(candidate, got) for candidate, got in ready if tier_of(candidate) != 'own' and not named_after(own_words(candidate), names)
                 and candidate.extra.get('of') not in kinds.SHIPS]
        if not kind or not asked:
            return ready
        seen = np.asarray(self.matcher.logits([got['picture'] for _, got in asked], [f'a photo of a {kind}']),
                          np.float64).reshape(len(asked), -1)[:, 0]
        out = {candidate.key for (candidate, _), value in zip(asked, seen) if value >= LANDMARK_SEEN}
        for key in out:
            self._refused[key] = f'looks like another {kind} than the story\'s'
        return [(candidate, got) for candidate, got in ready if candidate.key not in out]

    def _place(self, ready: list, table, open_lines: list[Line], by_index: dict, plan: dict, uses: list) -> dict:
        """{line index: (row of ready, (score, look, said, words, may be a second use, how sure))}: the open lines with their
        best-looking picture. The lines with the fewest pictures to choose from go first, every picture is given once
        before any is given twice, and a second use must fit better (FILL_AGAIN). Then pictures are moved and exchanged
        between lines as long as the whole video gets better by it: the landing steps end up on the landing. Nothing
        is shown yet (_show)."""
        count = len(open_lines)
        # A word most of the pictures' titles hold ("lighthouse", in a lighthouse's own category) tells none apart.
        nouns = {noun for line in open_lines for noun in line.nouns}
        texts = [plain(f'{clean_title(candidate.title)} {candidate.description[:300]}') for candidate, _ in ready]
        usual = {noun for noun in nouns if sum(term_found(noun, text) for text in texts) > max(4, 0.2 * len(texts))}
        options: dict[int, dict[int, tuple]] = {line.index: {} for line in open_lines}
        groups, group_of = [(entry[0], [match.index for match in entry[2]]) for entry in uses], []
        for row, (candidate, got) in enumerate(ready):
            place = next((at for at, entry in enumerate(groups) if hamming(entry[0], got['hash']) <= SAME_PICTURE), None)
            if place is None:
                place = len(groups)
                groups.append((got['hash'], []))
            group_of.append(place)
            wide, high = got['picture'].size
            size = FILL_SIZE * min(1.0, min(wide, high) / FRAME_HEIGHT) - (FILL_TALL if wide < high else 0.0)
            for column, line in enumerate(open_lines):
                people = bool((got.get('safety') or {}).get('person')) or bool(says_group(candidate.text()))
                if not self._fill_pair(candidate, line, plan, people, getattr(self, '_told', None)):
                    continue
                look, said = float(table[row][column]), float(table[row][count + column])
                words = [word for word in fill_words(line, candidate) if word not in usual]
                sure = look + min(FILL_WORDS, FILL_WORD * len(words))
                if candidate.extra.get('seen') and look >= SEEN_FLOOR:
                    # Somebody looked at it and said "a box bed, a bedroom", and _fill_pair found that very thing in this line's
                    # picture: that is surer than any score. Among several, the one that looks most like the line.
                    sure, look = max(sure, SEEN_SURE + 0.1 * look), max(look, STOCK_FLOOR)
                # The picture must look like the line; the words of its title may carry it a little way, never far.
                if sure < FILL_FLOOR or look < (STOCK_FLOOR if tier_of(candidate) == 'stock' else FILL_FLOOR - FILL_WORDS):
                    continue
                # The lens itself, for "a large old lighthouse lens", goes before a view of the island that hardly looks like one.
                score = sure + size + (0.0 if candidate.extra.get('seen') else FILL_TIER.get(tier_of(candidate), 0.0)) \
                    + 0.2 * min(6.0, max(0.0, said - 2 * FILL_FLOOR))
                # A library photo is one thing seen once: the same lens on a second line would not be shown again by the edit.
                options[line.index][row] = (score, look, said, words, sure >= FILL_FLOOR + FILL_AGAIN and not candidate.extra.get('seen'), sure)
        for row, (candidate, got) in enumerate(ready):
            if ((got.get('safety') or {}).get('person') or says_group(candidate.text())) and not any(row in rows for rows in options.values()) \
                    and not any(names_people(candidate, line, plan) for line in open_lines):
                self._refused[candidate.key] = 'people in it, and not said to be this line\'s people'
        placed: dict[int, int] = {}

        def fits(index: int, row: int, but=()) -> bool:
            """The picture may be on this line, with the lines of but (being changed) left out."""
            held = [other for other, other_row in placed.items() if other != index and other not in but
                    and group_of[other_row] == group_of[row]]
            fixed = groups[group_of[row]][1]
            if len(held) + len(fixed) >= MAX_USES:
                return False
            if (held or fixed) and not options[index][row][4] and not any(options[other][placed[other]][4] for other in held):
                return False   # Shown twice, and a poor fit both times.
            for other in [*held, *fixed]:
                gap = abs(other - index)
                if gap == 0 or 1 < gap < REUSE_APART:
                    return False
                if gap == 1 and not one_thought(by_index[min(other, index)], by_index[max(other, index)]):
                    return False
            return True

        ranked = {index: sorted(rows, key=lambda row: -rows[row][0]) for index, rows in options.items()}
        for again in (False, True):
            for index in sorted((index for index in ranked if index not in placed and ranked[index]),
                                key=lambda index: (len(ranked[index]), index)):
                taken = {group_of[row] for row in placed.values()} | {at for at, entry in enumerate(groups) if entry[1]}
                row = next((row for row in ranked[index] if (again or group_of[row] not in taken) and fits(index, row)), None)
                if row is not None:
                    placed[index] = row
        for _ in range(6):
            better = False
            for index in list(placed):
                now = options[index][placed[index]][0]
                for row in ranked[index]:   # A better picture that is still free for this line.
                    if options[index][row][0] <= now + 0.05:
                        break
                    if fits(index, row):
                        placed[index], better = row, True
                        break
                for other in list(placed):   # Or an exchange that is better for the two lines together.
                    mine, theirs = placed[index], placed[other]
                    if other <= index or mine == theirs or theirs not in options[index] or mine not in options[other]:
                        continue
                    gain = (options[index][theirs][0] + options[other][mine][0]
                            - options[index][mine][0] - options[other][theirs][0])
                    if gain <= 0.05 or not fits(index, theirs, (other,)) or not fits(other, mine, (index,)):
                        continue
                    placed[index], placed[other] = theirs, mine
                    if fits(index, theirs) and fits(other, mine):   # Both changes together keep every rule too.
                        better = True
                    else:
                        placed[index], placed[other] = mine, theirs
            if not better:
                break
        return {index: (row, options[index][row]) for index, row in placed.items()}

    def _stock(self, plan: dict, open_lines: list[Line]) -> list:
        """Real stock photos, checked and ready ([(candidate, its picture)]), for the lines nothing else looks like (or only
        just): an object or the weather the archives do not hold. The searches are few and short (stock_queries); the
        candidates are ranked by their 150-pixel previews, and only a winner's full picture is downloaded, at the
        slowest pace, until the library's first 429 (Polite stops that host for the rest of the video). Every
        downloaded photo is cached like any other, so a remake downloads nothing twice."""
        import numpy as np
        source = self.stock
        turns = [stock_queries(line) for line in open_lines]
        wanted_by: dict[str, int] = {}
        for queries in turns:
            for query in queries:
                wanted_by[query] = wanted_by.get(query, 0) + 1
        # The searches several open lines share come first (one photo of an oil lamp serves them all), then the
        # two-word ones (a thing with its kind: "telegraph key"), every line's first before any line's second.
        asked = sorted(wanted_by, key=lambda query: (-wanted_by[query], ' ' not in query,
                                                     min(queries.index(query) for queries in turns if query in queries)))
        found: dict[str, Candidate] = {}
        # Choosing may take half of the time that is left: a picture that was chosen must still be downloaded.
        begun, deadline = self.http.clock(), getattr(self.http, 'deadline', None)

        def spent(share: float) -> bool:
            return self._out_of_time() or (deadline is not None and self.http.clock() - begun > share * (deadline - begun))

        for query in asked[:STOCK_SEARCHES]:
            if spent(0.25) or 'pixabay' in self.down:
                break
            rows = self._safe_call(f'pixabay "{query}"', source.search, query, source='pixabay')
            self.report['queries'].append(f'pixabay: {query} ({len(rows)})')
            kept = 0
            for candidate in rows:
                if candidate.key in found or candidate.key in self._pool:
                    continue
                self._pool[candidate.key] = candidate
                candidate.extra['via'] = f'pixabay:{query}'
                ok, why = gate(candidate)
                why = why or stock_refusal(candidate, plan) or resolution_score(candidate)[1]
                if min(fetched_size(candidate)) and min(fetched_size(candidate)) < STOCK_SIDE:
                    why = why or 'too small'
                if why:
                    self._refused[candidate.key] = why
                    continue
                if kept < STOCK_PREVIEWS:
                    found[candidate.key] = candidate
                    kept += 1
        # The photos every earlier video already downloaded come first and cost nothing (_shelf): the library serves two or
        # three full-size photos a visit before it asks us to wait, so what it gave is kept and offered again.
        looked = self._shelf(plan, found)
        for candidate in found.values():
            if any(candidate.key == kept.key for kept, _ in looked):
                continue
            if spent(0.5):
                break
            try:
                picture = source.preview(candidate)
            except (RateLimited, Budget) as exc:
                self.report['errors'].append(f'pixabay preview: {exc}')
                break
            except Exception as exc:  # noqa: BLE001
                self.report['errors'].append(f'pixabay preview: {type(exc).__name__}')
                continue
            if picture is not None:
                looked.append((candidate, picture))
        self._looked = {**getattr(self, '_looked', {}), **{candidate.key: (candidate, picture) for candidate, picture in looked}}
        if not looked:
            return []
        table = np.asarray(self.matcher.logits([picture for _, picture in looked],
                                               [fill_text(line) for line in open_lines]), np.float64)
        # Downloaded in turns: the best photo of every line first, then the second best, so that a few lines with many
        # good photos (a stormy sea) do not take the downloads of the lines with one (a telegraph key).
        turn_of: dict[str, tuple] = {}
        for column in range(len(open_lines)):
            order = sorted((row for row in range(len(looked))
                            if table[row][column] >= (SEEN_FLOOR if looked[row][0].extra.get('seen') else FILL_FLOOR)
                            and self._fill_pair(looked[row][0], open_lines[column], plan)),
                           key=lambda row: -table[row][column])
            for turn, row in enumerate(order):
                if turn > 1 and not looked[row][0].extra.get('seen'):   # One looked at by eye is on this computer and costs nothing.
                    continue
                key = looked[row][0].key
                turn_of[key] = min(turn_of.get(key, (9, 0.0)), (turn, -float(table[row][column])))
        ready, downloads = [], 0
        for candidate, _ in looked:
            if candidate.key not in turn_of:
                self._refused[candidate.key] = 'no open line\'s best look (its preview)'
        for candidate, _ in sorted((pair for pair in looked if pair[0].key in turn_of), key=lambda pair: turn_of[pair[0].key]):
            fresh = not self._cached(candidate)
            if fresh and (downloads >= STOCK_DOWNLOADS or self._out_of_time() or self.downloads_left <= 0
                          or 'pixabay.com' in getattr(self.http, 'blocked', {})):
                self._refused.setdefault(candidate.key, 'not downloaded: the library\'s limit or the time ran out')
                continue
            downloads += fresh
            try:
                got = self.check(candidate)
            except Exception as exc:  # noqa: BLE001
                got = None
                self.report['errors'].append(f'check stock photo: {type(exc).__name__}')
            if not got:
                self._refused.setdefault(candidate.key, self.why.get(candidate.key) or 'could not be downloaded')
                continue
            if got['safety'].get('person'):
                self._refused[candidate.key] = 'a person in a stock photo (the picture check)'
                continue
            ready.append((candidate, got))
        return self._not_another(ready, plan)

    def _shelf(self, plan: dict, found: dict) -> list:
        """[(candidate, its picture)]: the stock photos on this computer that this story may use. Their row of the library
        (maker, page, tags) is kept beside the picture, so they pass the same gates as a photo found today."""
        out = []
        try:
            seen = json.loads(SHELF_REVIEW.read_text(encoding='utf-8'))
            good, wrong = dict(seen.get('good') or {}), set(seen.get('wrong') or ())
        except (OSError, ValueError, AttributeError, TypeError):
            good, wrong = {}, set()
        for key in [key for key, candidate in found.items() if candidate.page_url in wrong]:   # Found again today, and still wrong.
            self._refused[key] = 'looked at, and wrong: see the photo library\'s review'
            found.pop(key)
        for side in sorted(Path(self.cache.folder).glob('*.json')):
            try:
                hit = json.loads(side.read_text(encoding='utf-8')).get('stock')
            except (OSError, ValueError, AttributeError):
                continue
            try:   # A photo of the library (Pixabay) is kept as its row, one of Commons as the candidate it was.
                candidate = None if not isinstance(hit, dict) else Candidate(**hit) if 'licence' in hit else stock_candidate(hit)
            except TypeError:
                continue
            # "Old Wall Clock" was a plastic quartz clock: a photo of the shelf's own builder waits until somebody looked at it.
            if candidate is None or candidate.page_url in wrong or 'licence' in hit and candidate.page_url not in good:
                continue
            # Its row was kept by the video that used it, with that video's marks: they say nothing about this one.
            candidate.extra = {key: value for key, value in candidate.extra.items() if key not in ('via', 'seen', 'when_said', 'cut')}
            if candidate.key in self._pool and self._pool[candidate.key].extra.get('via') == 'shelf':   # Offered already.
                continue
            candidate = found.get(candidate.key) or candidate
            if candidate.page_url in good:   # The words for what it shows, given by whoever looked at it: only these count.
                shows = list(good[candidate.page_url])
                only = [plain(word[5:]) for word in shows if word.startswith('only:')]   # The keepers' own house, in their story and no other.
                if only and not any(word in plain(f"{plan.get('wiki_title') or ''} {plan.get('topic') or ''} {plan.get('title') or ''}") for word in only):
                    continue
                if not at_home([word[3:] for word in shows if word.startswith('in:')], plan):   # An American jail stood in a Scottish lighthouse.
                    continue
                candidate.extra['things'], candidate.tags, candidate.extra['seen'] = [word for word in shows if not word.startswith(('only:', 'in:', 'when:', 'cut:'))], [], True
                candidate.extra.update({'cut': word[4:] for word in shows if word.startswith('cut:')})
                candidate.extra.update({'when_said': True} if 'when:said' in shows else {})
            candidate.extra['via'] = 'shelf'
            self._pool[candidate.key] = candidate
            why = gate(candidate)[1] or stock_refusal(candidate, plan) or resolution_score(candidate)[1]
            if why:
                self._refused[candidate.key] = why
                continue
            loaded = self.cache.load(candidate.key)
            if loaded and loaded[0] is not None:
                if candidate.extra.get('seen'):   # Found again today and refused for its tags ("technology"): somebody looked at it.
                    self._refused.pop(candidate.key, None)
                out.append((candidate, cut_by_eye(loaded[0], candidate)))
        return out

    def _summary(self, lines: list[Line], out: list) -> None:
        """The report's table by kind of source (found, passed the gates, shown, on how many lines, and why the
        others were refused) and the real share reached, so a video's record shows where its pictures came from
        and what stood in the way of more."""
        table: dict[str, dict] = {}

        def row(candidate: Candidate) -> dict:
            tier = tier_of(candidate)
            name = candidate.source if candidate.source != 'commons' else f'commons {tier or "search"}'
            return table.setdefault(name, {'found': 0, 'passed': 0, 'pictures': 0, 'lines': 0, 'refused': {}})

        for key, candidate in self._pool.items():
            entry = row(candidate)
            entry['found'] += 1
            why = self._refused.get(key) or ''
            if why.startswith('blocked') or not why:
                why = self.why.get(key, '') if key in self.report['blocked_keys'] else why
            if why:
                short = re.sub(r'\s*[("].*$', '', why).strip() or why   # "too small (640x428)" -> "too small"
                entry['refused'][short] = entry['refused'].get(short, 0) + 1
            else:
                entry['passed'] += 1
        shown: dict[str, set] = {}
        for match in out:
            if not match:
                continue
            key = str(match.licence.get('source_url') or match.licence.get('file_page') or match.path)
            candidate = self._pool.get(key)
            name = (candidate.source if candidate.source != 'commons' else f'commons {tier_of(candidate) or "search"}') \
                if candidate else 'other'
            entry = table.setdefault(name, {'found': 0, 'passed': 0, 'pictures': 0, 'lines': 0, 'refused': {}})
            entry['lines'] += 1
            shown.setdefault(name, set()).add(key)
        for name, keys in shown.items():
            table[name]['pictures'] = len(keys)
        share = real_share(out, lines)
        self.report.update(sources=table, real_share=share, real_target=REAL_TARGET, real_enough=share >= REAL_TARGET,
                           real_lines=sum(1 for match in out if match),
                           picture_lines=sum(1 for line in lines if line.say or line.picture),
                           most_uses=max((match.uses for match in out if match), default=0))

    def _sentence_check(self, lines: list[Line], checked: dict) -> dict:
        """{(line index, candidate key): {'own', 'rank', 'best_other'}} with SigLIP, or {} without a checker."""
        matcher = self.matcher
        keys = [key for key, got in checked.items() if got]
        if matcher is None or not keys:
            return {}
        import numpy as np
        texts = [clip_text(line) for line in lines]
        table = np.asarray(matcher.logits([checked[key]['picture'] for key in keys], texts), np.float64)
        out = {}
        for row, key in zip(table, keys):
            order = list(np.argsort(-row))
            for line in lines:
                own = float(row[line.index])
                others = [float(value) for position, value in enumerate(row) if position != line.index]
                out[(line.index, key)] = {'own': round(own, 3), 'rank': order.index(line.index) + 1,
                                          'best_other': round(max(others), 3) if others else None}
        return out


def clip_text(line: Line) -> str:
    text = line.picture or line.say
    return text if re.match(r'(?:a|an|the)\s', text, re.I) and len(text.split()) < 20 else f'a photo of {text}'


def combine(row: dict, clip: dict | None, *, have_matcher: bool, floor: float = CLIP_FLOOR,
            need_clip: bool = False) -> tuple[float, str]:
    """The confidence of one line and picture: metadata first, the SigLIP sentence check as a confirmation.
    A topic picture (need_clip, with floor=TOPIC_CLIP_FLOOR) has no story to be about, so the sentence check
    decides: it must pass the same check a stock clip does, or it is not used."""
    meta = row['meta']['score']
    base = 0.25 + 0.6 * meta + row['era'] + row['size']
    if not have_matcher or clip is None:
        if need_clip:
            return base, 'not checked against the line (a topic picture needs the picture check)'
        return base - 0.1, ''   # Unchecked: a little less sure.
    own, rank = clip['own'], clip['rank']
    if own < floor:
        return base, f'the picture does not look like the line (SigLIP {own:.1f})'
    sure = min(1.0, max(0.0, (own - CLIP_FLOOR) / (CLIP_GOOD - CLIP_FLOOR)))
    bonus = 0.15 * sure + (0.05 if rank == 1 else 0.0) - (0.1 if rank > 3 else 0.0)
    return base + bonus, ''


def line_people(line: Line, candidate: Candidate, plan: dict) -> list[dict]:
    """The plan's people a picture shows (any of them, not only the line's), with their role and whether they are
    alive. A picture of the line's people that names no one is taken to show them; a group picture of the story
    that names no one shows "the group" (dead when any plan person is)."""
    text, topic = candidate.text(), topic_words(plan)
    people = plan_people(plan)
    out = [{'name': person['name'], 'role': person.get('role') or '', 'living': person.get('living') or 'unknown'}
           for person in people if person['tokens'] and person_match(text, person, topic)]
    if not out and line.people and any(deceased(entry) for entry in line.people):
        out = [{'name': entry['name'], 'role': entry['role'], 'living': entry.get('living') or 'unknown'}
               for entry in line.people]
    if not out and people and GROUP_WORDS.search(text) and any(word in text for word in topic):
        dead = any(deceased(person) for person in people)
        out = [{'name': 'group', 'role': 'victim' if dead else '', 'living': 'no' if dead else 'unknown'}]
    # The dead person's house shows the house. Anybody living who is named keeps the protection, and so does whoever stands in front of it
    # (private_person: with nobody of the story in the picture, a person seen in it is a stranger).
    if out and HIS_PLACE.search(clean_title(candidate.title)) and kind_of(candidate) != 'portrait' and all(entry['living'] == 'no' for entry in out):
        return []
    return out


# ----- how many real pictures a story has, before its script is written ------------------------------------------

def photo_supply(title: str, article: str | None = None, *, finder: 'ArchiveFinder | None' = None, budget: int = 6,
                 time_limit: float = 20.0) -> dict:
    """A cheap look, BEFORE a script is written, at how many free, licence-clean pictures a story has of its own:
    its Wikipedia article's Commons files, its own Commons category (named like the article, else the one the
    article links to; without an article: the category named like the title) and the categories named after its
    place, one level up and down. {'pictures': how many pass the gates and are big enough to show, 'categories':
    the categories counted, 'titles': what the first of them show, 'enough': pictures >= SUPPLY_ENOUGH, 'asked': an archive answered, 'error': ''}.

    Never raises and never takes longer than time_limit seconds: at most budget requests, and the count so far is
    returned when the time is up. Offline it answers {'pictures': 0, 'asked': False}. An answer is kept in the
    finder's cache folder (supply/) for SUPPLY_DAYS days; one that came from there carries 'cached': True."""
    answer = {'pictures': 0, 'categories': [], 'titles': [], 'enough': False, 'asked': False, 'error': ''}
    name = ' '.join(str(article or title or '').split())
    if not name:
        return answer
    try:
        finder = finder or ArchiveFinder(matcher=None, budget=budget, time_limit=time_limit)
        kept = finder.cache.folder / 'supply' / f'{hashlib.sha1(fold(name).encode("utf-8")).hexdigest()}.json'
        try:
            if kept.is_file() and time.time() - kept.stat().st_mtime < SUPPLY_DAYS * 86400:
                stored = json.loads(kept.read_text(encoding='utf-8'))
                if isinstance(stored, dict) and isinstance(stored.get('pictures'), int) and stored.get('rules') == SUPPLY_RULES:
                    return {**answer, **{key: stored[key] for key in answer if key in stored}, 'cached': True}
        except (OSError, ValueError):
            pass
        state = dict(answer)
        done = threading.Event()

        def work() -> None:
            try:
                _count_supply(finder, str(title or ''), str(article or ''), budget, time_limit, state)
            except Exception as exc:  # noqa: BLE001 - a look that fails answers what it has
                state['error'] = state['error'] or f'{type(exc).__name__}: {exc}'
            finally:
                done.set()

        threading.Thread(target=work, name='photo-supply', daemon=True).start()
        if not done.wait(max(0.1, float(time_limit))):
            try:
                finder.http.deadline = finder.http.clock()   # Start nothing more; a request on the wire is left.
            except Exception:  # noqa: BLE001
                pass
            state['error'] = state['error'] or 'time limit reached'
        out = {key: (list(state[key]) if isinstance(state[key], list) else state[key]) for key in answer}
        out['enough'] = out['pictures'] >= SUPPLY_ENOUGH
        if out['asked'] and not out['error']:
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_text(json.dumps({**out, 'name': name, 'rules': SUPPLY_RULES}, ensure_ascii=False), encoding='utf-8')
            except OSError:
                pass
        return out
    except Exception as exc:  # noqa: BLE001 - never raises
        return {**answer, 'error': f'{type(exc).__name__}: {exc}'}


def _count_supply(finder: 'ArchiveFinder', title: str, article: str, budget: int, time_limit: float, state: dict) -> None:
    """photo_supply's walk: fills state as it goes, so a look cut short still says what it saw."""
    commons, http = finder.commons, finder.http
    if commons is None:
        state['error'] = 'no Commons source'
        return
    plan = {'wiki_title': article or title, 'topic': title}
    names = story_names(plan)
    pool: dict[str, Candidate] = {}
    before = (getattr(http, 'budget', None), getattr(http, 'deadline', None))
    start = getattr(http, 'calls', 0)
    own = ''

    def ask(call, *args):
        """One request, or None when it failed (the reason is kept) or the budget is spent."""
        if getattr(http, 'calls', 0) - start >= budget:
            return None
        try:
            found = call(*args)
        except (RateLimited, Budget, OSError, ValueError) as exc:
            state['error'] = state['error'] or str(exc)
            return None
        state['asked'] = True
        return found

    def add(found) -> None:
        for candidate in found or []:
            if candidate.key and candidate.key not in pool:
                candidate.extra['tier'] = 'own'
                pool[candidate.key] = candidate
        # Counted as it goes: licence-clean (gate), big enough to make a frame of, and a picture of a place or a
        # thing (a portrait or a scanned page fills no screen time by its looks). What assign refuses is not counted: 50 of
        # the 60 "free pictures" of Lizzie Borden were actors in a play of 2009, and the story looked rich (28 December 2026).
        good = [clean_title(candidate.title) for candidate in pool.values() if gate(candidate)[0]
                and not resolution_score(candidate)[1] and kind_of(candidate) in PLACE_KINDS
                and not staged(candidate, plan) and not found_person(candidate.text(), plan)
                and not another_ship([candidate.title, *candidate.categories], plan, own)
                and not BACK_OF_A_CARD.search(clean_title(candidate.title))]
        state['pictures'], state['titles'] = len(good), [' '.join(name.split())[:80] for name in dict.fromkeys(good)][:SUPPLY_TITLES]

    try:
        if budget is not None:
            http.budget = min(before[0], start + budget) if before[0] is not None else start + budget
        http.deadline = http.clock() + float(time_limit)
        if not article and title and callable(getattr(commons, 'article_for', None)):
            # An idea that is a sentence has no category of its name: the Waratah's 40 pictures counted as none.
            article = ask(commons.article_for, title) or ''
            if article:
                plan.update(wiki_title=article)
                names = story_names(plan)
        if article:
            images = ask(commons.article_images, article)
            # As the search does: an article also shows other things (the signal flags of the Waratah's last message).
            add([candidate for candidate in images or [] if not names or named_after(own_words(candidate), names)])
            wanted = plain(article)
            own = next((category for candidate in images or [] for category in candidate.categories
                        if plain(category) == wanted), '')
            if not own:
                linked = ask(commons.linked_categories, article) or []
                own = next((name for name in linked if not unsafe_words(name)), '')
        else:
            own = title
        listed: list[str] = []

        def tree(name: str) -> list[str]:
            if (not name or plain(name) in {plain(done) for done in listed} or unsafe_words(name) or ALL_OF_A_NAME.search(name)
                    or name != own and another_ship([name], plan, own)):
                return []
            got = ask(commons.tree, name)
            if not (isinstance(got, tuple) and len(got) == 2):
                return []
            add(got[0])
            if got[0]:
                listed.append(name)
                state['categories'] = list(listed)
            return [sub.split(':', 1)[-1] for sub in got[1]]

        below = tree(own)
        above = (ask(commons.parents, own) or []) if own and names and getattr(commons, 'parents', None) else []
        places = [place_named(plan), *(name for name in above if named_after(name, names))]
        for name in [name for name in dict.fromkeys(places) if name][:2]:
            below += tree(name)
        for name in [name for name in dict.fromkeys(below) if named_after(name, names)] + \
                [name for name in dict.fromkeys(below) if not named_after(name, names)]:
            if getattr(http, 'calls', 0) - start >= budget:
                break
            tree(name)
    finally:
        try:
            http.budget, http.deadline = before
        except Exception:  # noqa: BLE001
            pass
