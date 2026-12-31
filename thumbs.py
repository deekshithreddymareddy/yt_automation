"""Three thumbnails for every long video and a cover for every short, made on this PC for free.

Each thumbnail tests a different reason to click: the presenter's face, the most striking number the video
states, or one object that sums up the stakes. The plan (longform.py) brings the three ideas; here each is
checked against the finished script (a number or claim the video never says is dropped), drawn in one or two
layouts on the best pictures there are, and put through fixed checks: the words must still read at the size
of a phone's list, on a dark and on a light page, clear of YouTube's own badges. The survivors are scored and
the best three are saved as thumb1-3.jpg, each differing in idea and in picture, so YouTube's Test & Compare
has something real to compare.

Nothing here loads a model: the clip checker (fit.py) and the painter (imagegen.py) are passed in when the
caller already has them, and without them the scoring falls back to plain measurements. With the checker, a
picture painted for an idea must show that idea's scene (SCENE_FIT), or it is painted once more and else not
used, and the pictures that show who the title is about are preferred (SUBJECT_FIT).

A fear video (genre.of(plan) == 'fear': true crime, ghost stories, legends) has its own recipes, drawn by the
same layouts on the same checked pictures: the host beside one piece of evidence ('host_evidence', in one of
HOST_LAYOUTS picked per video, graded towards the evidence), an honest figure as a clue ('clue', the figure set
large with no box), one object, one place with a quiet wrong detail, or a silhouette painted as one. Its words
are white with the clue word in an accent (FEAR_ACCENTS, per video and idea), and may be left out ('place' and
'silhouette'). Every scene is made safe to paint (fearcheck.scene_safe) and every text must be backed by the
story (fearcheck.claim_flags), say a figure as the record has it (honest_years, bounded) and not be a famous
show's name (famous). Its gates allow a dark picture (FEAR_LIFT_TO, FEAR_LUMA, FEAR_DARK_SHARE) as long as one
subject in it is lit (LIT_LEVEL, LIT_SHARE, a small bright source: LIT_CORE, or a part that stands out of the
night: STANDOUT_BLOB), is not a bare lamp or glare (BLOWN_PART, BLOWN_MOST) and is not under the words; a
painted picture must keep the scene's sizes (opposites_of, SMALL_AREA), and show nobody where its scene is empty
(EMPTY, _peopled). The host is on one of the three at most, and a plain background or a below-average thumbnail
never takes a place a real one can (fear_pick); a thumbnail with words goes before one without (a wordless idea is
also drawn with the video's thumbnail_text). When fewer than three pictures pass, more of the video's pictures
are tried, then the contrast gate is relaxed, then a picture that failed only on its looks (SOFT_REASONS) fills
the place (fear_spares), and a run left short says why in the log. An explainer is drawn exactly as before:
every fear rule sits behind the genre.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import functools
import io
import logging
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

import fearcheck
from footage import PALETTES
import genre as genres
import kinds
from local_runtime import ROOT, executable
from longedit import clock
from longform import CLICKBAIT, THUMB_HYPE, clean_thumbnail_ideas, thumb_hype, thumb_words
import presenter
from seo.nlp import STOP

log = logging.getLogger('thumbs')
SIZE = (1920, 1080)
SHORT_SIZE = (1080, 1920)
SMALL = 168  # The width of a thumbnail in a phone's list (168x94): the words are checked at this size.
FONT_DIR = ROOT / 'assets' / 'fonts'  # Anton-Regular.ttf and its licence (OFL.txt): download_models.py --thumbs.
FONTS = [FONT_DIR / 'Anton-Regular.ttf', Path('C:/Windows/Fonts/seguibl.ttf'), Path('C:/Windows/Fonts/impact.ttf')]
FONT_SOURCE = 'https://github.com/google/fonts/raw/main/ofl/anton/'
FONT_FILES = ('Anton-Regular.ttf', 'OFL.txt')
# The optional face finder (YuNet, 232 KB, runs on the processor). Without it the host's face is where it is
# in his photograph, and painted pictures are not checked for faces.
YUNET = ROOT / 'models' / 'yunet' / 'face_detection_yunet_2023mar.onnx'
YUNET_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
YUNET_SIZE, YUNET_SHA256 = 232589, '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
YELLOW, TEAL, WHITE, INK = (255, 210, 31), (25, 227, 208), (255, 255, 255), (11, 11, 16)
GRAD = (14, 16, 28)  # Charcoal-indigo behind the words: never a flat black panel.
HYPE = THUMB_HYPE
THUMB_LOOK = ('dramatic low-key photograph, single hard key light from the right, dark charcoal background, '
              'shallow depth of field, real materials, sharp focus, empty dark space on the left')
THUMB_NEGATIVE_EXTRA = ', person, people, face, hands, fingers, screen, writing, signage, banknote portrait'
PAINT_SEED = 90001
REPAINT_SEED = 91001  # The second try for an idea whose first pictures did not show its scene.
MAX_PAINTS = 4  # New pictures per round; there are at most two rounds (the first, and one repaint).
MAX_COMPOSITES = 12
FEAR_COMPOSITES = 16  # A fear video draws more: its host has a second layout and his evidence is tried alone too.
# When fewer than three different pictures pass, a fear video tries SPARE_PICTURES more of its own pictures for
# each idea, FEAR_SPARES in all (fear_candidates): three thumbnails for Test & Compare, not one.
SPARE_PICTURES, FEAR_SPARES = 2, 8
# The reasons a fear thumbnail may still be used for when fewer than three passed (choose, fear_spares): how its
# picture looks, never whether its words read or where they are.
SOFT_REASONS = frozenset({'lit', 'sharpness'})
# Does a picture show its idea's scene? The clip checker (SigLIP 2) is asked about the scene's thing alone
# ("a photo of a bicorne military hat"), never the whole scene: the lighting, the dark background and the
# table match every thumbnail picture, so a flat cap scored 4.1 on "a black bicorne military hat resting on a
# dark wooden table, dramatic side light, ...", higher than most right pictures. On the thing alone it scored
# -6.2. Calibrated on 112 pictures painted by imagegen.Painter with THUMB_LOOK for 30 object scenes (3 or 4
# seeds each), each judged by eye: the 71 right ones had a median of 1.2 (10th percentile -1.0, lowest -5.0),
# the 30 wrong ones (caps and fedoras painted for a bicorne, a tricorne or a shako, spectacles for a monocle) a
# median of -4.5. At -2.5, 69 of the 71 right ones pass and 24 of the 30 wrong ones are turned down, among
# them all four caps painted for that bicorne with the run's own seeds (-6.2 to -8.8).
SCENE_FIT = -2.5
# Does a picture show who the title is about? The checker is asked "a photo of {name}". Measured on the 100
# sentence pictures of one Napoleon video (frames of the finished video, cropped clear of its captions, as the
# pictures themselves were gone): median -9.6, 90th percentile -7.2; the three above -5.5 are the three that
# show him (a man in a bicorne, a statue in one, a toy soldier in his uniform). Hats painted for him: -5.8
# to -11.3. One video only: the bonus it gives is small (SUBJECT_BONUS), and it never turns a picture down.
SUBJECT_FIT = -5.5
# A fear picture under SCENE_FIT is still taken by a close call (_close_call): within SCENE_CLOSE of it, and
# SCENE_MARGIN above the video's other things. Measured on 25 pictures painted for three fear plans (r5, r6a):
# the Mary Celeste logbook (-4.9 as itself, -2.7 plainly, the deck and the rope -9.3 and -15.4) passes; no
# picture of another thing comes within 3 of its own idea's best rival (bedroom candle as "log farmhouse":
# -3.2 against -3.4).
SCENE_CLOSE, SCENE_MARGIN = 2.5, 3.0
SUBJECT_MOST = 2  # Pictures of the title's subject brought in from the rest of the video.
PAD = 0.30  # How far right a painted thumbnail picture may be moved, as a share of the width (best_crop).
SUBJECT_BONUS = 0.15  # A thumbnail that shows who the video is about: as much as Claude's best idea gets.
# Real before painted (owner rule 11): a fear clue, object or place drawn on a real archive photo or page (its
# licence allows it: autopilot.thumbnail_reals) gains as much as Claude's best idea does.
REAL_BONUS = 0.15
# Claude puts its strongest idea first, and the honesty checks of fear_ideas_for keep it or drop it (rank 0 is the
# strongest honest one): it leads the fear thumbnails when it scores within this of the best. The first real
# video led with "FEB 1959" (0.96) over the plan's first idea "NO BOOTS" (0.67).
FIRST_IDEA_MARGIN = 0.35
MISFIT = 0.30  # A thumbnail whose picture was measured not to show its idea's scene.
# The words of a scene that say only how it looks, not what it shows; the words that end its thing; and the
# words that describe the thing too loosely to check ("old", "black").
LOOK_WORDS = re.compile(r'\b(?:light|lit|lighting|background|space|shadows?|focus|bokeh|blurred|blurry|close-?up|shot|'
                        r'photo|photograph|depth|backdrop|vignette|framing|composition)\b')
THING_END = re.compile(r'\s(?:on|in|at|against|resting|rests|lying|lies|standing|stands|sitting|sits|under|beside|next|'
                       r'near|over|with|inside|from|by|atop|hanging|leaning|placed|set|propped|floating|surrounded|'
                       r'and|holding|wearing|seen)\s')
THING_LEAD = re.compile(r'^(?:(?:a|an|the|one|single|lone|pair of|two|three|some)\s+)+')
LOOSE = {'small', 'large', 'big', 'tall', 'old', 'new', 'single', 'lone', 'dark', 'black', 'white', 'worn', 'vintage',
         'antique', 'tiny', 'huge', 'giant', 'heavy', 'simple', 'plain', 'shiny', 'dusty', 'battered', 'stack', 'pile'}
LEADING = 1.07  # A line's step in capital heights: Anton set at a line height of 0.92.
COLUMN = (0.05, 0.52)  # The words' column, as shares of the width.
CAP_MIN, CAP_MAX, CAP_ONE = 0.13, 0.26, 0.30  # Capital height as a share of the picture's height.
SHORT_CAP = (0.07, 0.10)
LIFT_TO = 92  # A picture whose free side is darker than this on average (0-255) is brightened towards it.
LIFT_MOST = 2.6  # By at most this much, and less in the shadows and the highlights (lift_curve).
BLACK = 12  # The darkest level, the same on every channel: black stays black, a dark page still sets it apart.
ALPHA, STRONG_ALPHA = 215, 240  # How dark the side under the words gets; the second is for a bright picture.
REACH, STRONG_REACH = 0.62, 0.78  # Where that darkening has faded to nothing, as a share of the width.
# Where the host's face is in his photograph, as shares of it (x, y, width, height): used when YuNet is not
# installed. Measured on assets/host/master.png.
HOST_FACE = (0.469, 0.140, 0.135, 0.292)
# The gates (check). A thumbnail that fails one is not used.
SMALL_CAP, SMALL_CAP_SHORT = 12, 8  # Capital height in pixels at 168x94, and on a short's 94x168.
CONTRAST, RELAXED_CONTRAST = 4.5, 3.0  # WCAG contrast of the letters against what is around them.
RETENTION = 0.5
UNDER = 0.40  # The most of a picture's detail the words may cover.
# A picture whose detail is spread this evenly (0-1, evenness) has no subject to look at: a forest canopy seen
# from above, a field of grass. Measured on real stock footage: such frames 0.99, frames with a subject 0.60-0.95.
EVEN = 0.97
FACE_TALL = 0.10  # A face this tall (a share of the picture's height) carries a 'face' idea in the footage look.
SHARPNESS = 60.0
LUMA = (50, 200)
DARK_SHARE = 0.25
EDGE_DARK, EDGE_FLOOR = 24, 18  # YouTube's dark page is #0F0F0F: a black edge would melt into it.

# ----- fear (genre 'fear'): build plan section 7.2. None of it is used for an explainer. -----
THUMB_STYLES_FEAR = ('host_evidence', 'clue', 'object', 'place', 'silhouette')
WORDLESS_STYLES = ('place', 'silhouette')  # The styles whose words may be left out ("" is a valid text).
FEAR_WORDS, FEAR_CHARS = 3, 22  # At most 3 words and 22 characters on a fear thumbnail.
# Fear thumbnails are dark on purpose (the observed fear channels' mean luma runs from 37 to 160): a dark
# picture is lifted only towards 58, may be mostly shadow, and passes the light gate from 30 up, as long as one
# subject is lit: LIT_SHARE of the picture before the words brighter than LIT_LEVEL, its centre not under the
# words. The plan's 8% was measured on whole thumbnails, words included: on the 29 of the 177 observed fear
# thumbnails (scratchpad/fear/thumbs) that are mostly below luma 30, 8.1% above 120 is the median and 4.3% the
# lower quartile, white words and all. Measured on the picture alone, 3% keeps a lamp on a desk or a lantern on
# a deck and still turns down a murky picture with nothing lit (0%).
FEAR_LIFT_TO = 58
FEAR_LUMA = (30, 200)
FEAR_DARK_SHARE = 0.55
LIT_LEVEL, LIT_SHARE = 120, 0.03
RED = (200, 24, 24)  # The clue word. Red points, it is never blood: one word only, never a whole line.
FEAR_STROKE = 7  # The near-black outline of the words, in pixels at 1920 wide.
# Red (200, 24, 24) is a dark colour (relative luminance 0.13): even on pure black it reaches only 3.6:1, so
# WCAG's 4.5 for small text could never pass. Thumbnail words are large text, whose WCAG level is 3:1; the
# white words keep the 4.5 gate. Where the red does not reach 3:1, the clue word is white with a red bar under it.
RED_CONTRAST = 3.0
# A median alone misses red on red: the host's studio has red light strips, and "NAMED" in red over them had a
# median of 3.1 but 19% of its surroundings under 2:1 (unreadable where it crossed them), against 8-9% for
# "VOICE" and "OPEN" over the same studio, which read well. Red also needs at most RED_CLASH_SHARE of the ring
# around it under RED_CLASH.
RED_CLASH, RED_CLASH_SHARE = 2.0, 0.12
UNDERLINE_LEADING = 0.40  # The extra room between lines, in capital heights, that a bar under a word needs.
# A silhouette is painted, then reduced to two tones and a highlight (duotone): near-black shadows, a dark red
# or a moonlit blue, and the lit window or lamp. The variant is picked by the scene (stable across runs).
# The plan's moonlit blue (27, 42, 68) is lifted to (44, 68, 110), the same hue: at its own level a moonlit
# silhouette averaged luma 22-25 and fell under FEAR_LUMA, a black smudge at phone size.
DUOTONES = (((10, 10, 10), (179, 22, 27), (244, 226, 214)),
            ((10, 10, 10), (44, 68, 110), (255, 190, 100)))
# The painter's look for a fear thumbnail picture (imagegen.FEAR_LOOK's night light, with THUMB_LOOK's room for
# the words): one lit subject in deep shadow. The light is a beam falling on the subject, not a lamp in the
# frame: "one practical light source" put a lamp, a lantern or a candle into every picture, and 5 of the 9
# thumbnails of batch r6 were the same warm lamp still life (judged on r6).
FEAR_THUMB_LOOK = ('cinematic film still, night, a single hard beam of light falling on the subject, deep shadows '
                   'around it, cool desaturated colours, light fog, fine film grain, sharp focus, '
                   'empty dark space on the left')
# What the clip checker prefers in a fear thumbnail, and what it marks down (score).
FEAR_ASK = 'a dark photo of a '  # How a fear scene's thing is asked (fear_thing).
FEAR_GOOD = 'a photo of one clear, lit subject in dramatic darkness'
FEAR_BAD = 'a muddy, blurry photo, too dark to see anything'
# A small bright source (a candle flame, a lantern, a lit window far off) lights a subject without reaching
# LIT_SHARE: a candle-lit bedside measured 1.9% above LIT_LEVEL graded, and lost to a worse picture. It counts as
# the lit subject when at least LIT_CORE_SHARE of the picture is brighter than LIT_CORE (the flame itself) and
# LIT_GLOW_SHARE brighter than LIT_LEVEL (what it lights). Measured on the 13 pictures painted for three fear
# plans (r5): the candle-lit rooms (0.26-0.56% core, 1.9-4.6% lit) and a farmhouse with lit windows (0.24%,
# 1.6%) pass; a fog-bound house with two faint windows (0.09%, 0.5%) and a deck with one far lamp (0.04%) do not.
LIT_CORE, LIT_CORE_SHARE, LIT_GLOW_SHARE = 200, 0.0015, 0.012
# A night picture's subject is lit relative to the night around it, not above a fixed level: the Mary Celeste
# rehearsal's painted place and clue pictures (a brigantine at dusk, barrels in a hold, mean luma 48-77 as
# drawn) had nothing above LIT_LEVEL and were all turned down, so the video got one thumbnail of three. A subject
# stands out when one connected part of the picture as seen (seen_grey: lifted as graded, without the shade for
# the words, which made a murky picture's free side stand out), smoothed by STANDOUT_SMOOTH of its width, is
# STANDOUT_RISE brighter than its wide surroundings (sigma STANDOUT_WIDE of the width) over at least
# STANDOUT_BLOB of the picture. Measured at 480 wide on the rehearsal's 36 video pictures, its 8 thumbnail paints
# and 10 more night paints: the flat fog and the murk with nothing to see (an empty grey sea, a far boat in grey
# fog, masts in fog, a pump in the dark) 0-0.014; a brigantine against a grey dusk 0.032, a ship in fog 0.033,
# barrels in a lantern's light 0.058-0.17, boats on a moonlit sea 0.08-0.16. Not a sharp line at the bottom:
# the clip checker's scoring (FEAR_GOOD, FEAR_BAD) ranks what passes.
STANDOUT_SMOOTH, STANDOUT_WIDE, STANDOUT_RISE, STANDOUT_BLOB = 1 / 96, 1 / 6, 17.0, 0.03
# A light that is only itself lights no subject: when near-white (BLOWN) pixels are BLOWN_PART or more of what is
# lit, the picture is the lamp, the bulb or the glare, and when BLOWN_MOST of the picture is near-white, the glare
# fills it. Both are 'lit' failures. A candle measured r5's core of 0.26-0.56% against 1.9-4.6% lit (0.14 at most);
# the rehearsal's pictures at most 0.46% near-white (a lantern by a sea chest) against 8.8% standing out.
BLOWN, BLOWN_PART, BLOWN_MOST = 235, 0.5, 0.08
# Fear accents: the clue word, the seam and the bar under a word. Red is the default; a video's thumbnails take
# one of these by a stable hash of the title and the idea (accent_of), so two videos do not look like one.
# Ember is a candle's orange: on near-black it reads at 7:1 against red's 3.6:1.
EMBER = (236, 128, 36)
FEAR_ACCENTS = (RED, EMBER)
# The host's layouts on a fear thumbnail, all with one piece of the story's evidence beside him: 'split' (the
# evidence left, the host right, a slanted seam, the words top left), 'mirror' (the host left, the evidence on
# the right two thirds, the words over it at the top right) and 'blend' (the evidence across the frame, the
# host fading in on the right with no seam, the words at the bottom left). A video draws its host in one of
# them, picked by a stable hash of its title (host_layout_for), so the channel's videos do not all look alike.
HOST_LAYOUTS = ('split', 'mirror', 'blend')
# A fear picture is sharpened gently and grained a little more than an explainer's: the host's photograph is
# enlarged about 1.4 times, and the explainer's sharpening (radius 2, 80%) drew halos round him and made his
# skin waxy (judged on r5).
FEAR_SHARPEN = (1.0, 30, 4)
# The host's photograph is graded towards the evidence beside him (match_tone): this share of the way in colour,
# and this share in lightness. At full colour his skin took the sea's blue; at 0.7 his studio's red strips turn
# the evidence's colour and his skin keeps some warmth. At 0.7 he still read blue and muddy beside the sea, and
# grey beside a grey beach (judged on r6): half the way in colour, and the lightness may lift him towards a
# brighter picture but never darken him (match_tone), so his face stays lit.
HOST_TONE = (0.5, 0.3)
HOST_CHROMA = (18.0, 0.45)  # Lab chroma over the first is compressed to the second share: skin is under it.
FEAR_GRAIN = 2.8
# The silhouette is painted as a silhouette (FEAR_SILHOUETTE_CUE) and drawn as painted. Reducing it to two tones
# (duotone) melted windows into blobs and read as clip art at phone size (r5: contrast 3.4); it stays available
# for a caller that asks for it, but is off by default.
FEAR_DUOTONE = False
FEAR_SILHOUETTE_CUE = 'seen as a dark silhouette against the lit sky'
# A fear thumbnail's words must not be the name of a famous show, film or brand: "THE VOICE" over a man in a
# studio reads as the singing show. Whole texts only ("THE VOICE KNEW" is fine); a leading THE is ignored on the
# thumbnail's side ("THE LOST" is LOST). An idea whose words collide is dropped and the next idea takes its place.
FAMOUS_TITLES = frozenset({
    'THE VOICE', 'LOST', 'FRIENDS', 'THE OFFICE', 'SURVIVOR', 'BIG BROTHER', 'AMERICAN IDOL', 'THE BACHELOR',
    'JEOPARDY', 'THE X FILES', 'X FILES', 'STRANGER THINGS', 'BREAKING BAD', 'THE WALKING DEAD', 'SUPERNATURAL',
    'DARK', 'THE DARK', 'MINDHUNTER', 'MAKING A MURDERER', 'DATELINE', '48 HOURS', 'COLD CASE', 'CRIMINAL MINDS',
    'CSI', 'UNSOLVED MYSTERIES', 'TWIN PEAKS', 'THE TWILIGHT ZONE', 'TWILIGHT', 'THE RING', 'THE GRUDGE', 'THE OTHERS',
    'THE CONJURING', 'THE EXORCIST', 'THE SHINING', 'THE THING', 'IT', 'US', 'SAW', 'SCREAM', 'HALLOWEEN', 'JAWS',
    'SIGNS', 'GET OUT', 'INSIDIOUS', 'SINISTER', 'HEREDITARY', 'THE BIRDS', 'PSYCHO', 'ALIEN', 'THE FOG', 'THE MIST',
    'THE VILLAGE', 'THE NUN', 'POLTERGEIST', 'THE BLAIR WITCH', 'THE WITCH', 'SMILE', 'NOPE', 'SEVEN', 'SE7EN',
    'ZODIAC', 'TITANIC', 'FROZEN', 'UP', 'CARS', 'THE HUNT', 'SQUID GAME', 'WEDNESDAY', 'YOU', 'THE CROWN',
    'NETFLIX', 'YOUTUBE', 'TIKTOK', 'DISNEY', 'MARVEL', 'GOOGLE', 'APPLE', 'AMAZON'})
# A title is not a collision when the video is about it ("TITANIC" for the Titanic, "ZODIAC" for the Zodiac
# killer: the plan's keyword or title names it), nor when it is a phrase of two words or more that the story
# itself says ("THE VOICE" for a story in which "the voice knew things": judged a false positive on r6). A
# one-word title ("IT", "LOST", "SAW") stays a collision however often the story says it.
# A bare figure ("4 YEARS", "73 YEARS": the number and its unit, nothing else) says nothing until the video is
# watched: 4 years of what? It loses BARE_FIGURE against a figure with a noun ("9 DAYS ADRIFT", "3 KEEPERS").
BARE_UNITS = frozenset({'YEAR', 'YEARS', 'MONTH', 'MONTHS', 'WEEK', 'WEEKS', 'DAY', 'DAYS', 'NIGHT', 'NIGHTS', 'HOUR',
                        'HOURS', 'MINUTE', 'MINUTES', 'SECOND', 'SECONDS', 'TIME', 'TIMES', 'LATER', 'AGO'})
BARE_FIGURE = 0.10
# Where a painted thing stands is part of the scene: "a candle on a bedside table" painted on the quilt of the
# bed the scene also names is an AI tell at full size (judged on r6). The thing on its own support must fit the
# picture at least about as well as the same thing on any other thing the scene names: measured with
# fit.Matcher on the four candle rooms painted for the Bell Witch (r5, r6), the candle on the quilt fit "on a
# bed" 2.8 better than "on a bedside table"; a candle on a shelf by the bed 1.7, the two on bedside tables 0.2
# and 0.7. PLACE_MARGIN sits between them.
PLACE_MARGIN = 2.0
# The kind of shot a fear picture is (shot_kind): the checker's best of these. A video's thumbnails are each of
# another kind where they can be (fear_pick), the host's being a kind of its own: on r6 the clip checker put
# every warm lamp, lantern and candle still life of the 26 painted pictures under the first, the farmhouse, the
# decks and the beach under the others.
SHOT_KINDS = {'lamp': 'a still life photo of a glowing lamp, lantern or candle beside other things',
              'wide': 'a wide photo of a building, a ship, a beach or a landscape at night',
              'room': 'a photo of a dark empty room',
              'object': 'a close-up photo of one small object'}
# A thumbnail whose words reach only this contrast is picked after every one that reads better (fear_pick):
# the host's thumbnail at 10.5 read grey on grey at phone size, those at 14 and over read (judged on r6).
FEAR_PICK_CONTRAST = 14.0
# A scene that says its thing bears words ("a scrap of paper with two printed words") is painted without
# "writing" in the negative: the painter left the Tamam Shud scrap blank (judged on r6). Its letters are the
# painter's, too small to read on a thumbnail, and the thumbnail's own words are drawn over the picture.
# A lamp, a lantern or a candle that a scene names only to light it ("..., one oil lamp, ...") is painted in one
# of a video's pictures at most (one_light): every scene of a plan asked for one, and the three videos' nine
# thumbnails were five warm lamp still lifes (judged on r6). One that is the scene's thing, or part of it ("a
# farmhouse with one candle burning in a small window"), stays. The light left out is replaced by MOONLIGHT:
# without any, a room with an empty rocking chair came out too dark for the lit gate, and "lit only by cold
# moonlight" was still mud (no pixel above 120, r7); a hard shaft of it lights the thing. Moonlight is a cold
# light where the lamps were warm, so the video's pictures differ in colour too.
MOONLIGHT = 'one hard shaft of cold moonlight lighting it brightly'
LAMP = re.compile(r'\b(?:lamps?|lanterns?|candles?|lamplight|candlelight|oil lights?|torch(?:es)?)\b', re.I)
WRITTEN = re.compile(r'\b(?:printed|handwritten|written|writing|words?|letters|inscri\w+|scrawl\w*|text)\b', re.I)
# A scene that says its place is empty: a picture for it must show nobody (_peopled). The Mary Celeste rehearsal
# put a man in "a small empty rowing boat" (the checker saw the boat, and no face was found at that size).
EMPTY = re.compile(r"\b(?:empty|abandoned|deserted|unmanned|unoccupied|uninhabited|vacant|nobody|no[- ]one|no crew"
                   r"|no (?:people|persons?|humans?|sailors|men)|without (?:anyone|a soul|people|(?:its |a )?crew))\b", re.I)
# Measured with fit.Matcher (people_texts) on 38 night pictures of boats, decks, ships, barrels and tents: a boat
# with anyone in it, down to one small rower, fit "with people in it" by 0.74 to 6.1 more than "an empty" one;
# empty boats, ships and tents by -6.2 to -0.3, barrels with nobody near them by up to 0.47. Below 0.6 is empty.
# (A foggy empty deck lit by lamps read as peopled, 3.2: it is turned down, and another picture is used.)
EMPTY_MARGIN = 0.6
# The story can say a thing is empty where the thumbnail idea's scene does not: the first real video's script
# said "found the tent empty", its idea painted "a section of canvas tent wall", and thumb1 showed a man in the
# tent. Words this near an EMPTY word name what is empty (empty_things); "empty space" is a layout note.
EMPTY_NEAR = 4
LAYOUT_EMPTY = re.compile(r'\bempty\s+(?:dark\s+|black\s+|negative\s+)?(?:space|area|room on|left|right)\b', re.I)
# A person in a thumbnail picture whose idea is an object or a place (person_in): the host is the only face
# a fear thumbnail shows. A scene that names a person or a figure is left alone.
PERSON_WORDS = re.compile(r'\b(?:man|men|woman|women|person|people|figure|figures|silhouette|hiker|hikers|keeper|'
                          r'keepers|sailor|sailors|crew|child|children|girl|boy|someone|stranger|body|bodies)\b',
                          re.I)
# The face finder on crops (_tiles) of the picture: a small figure has no face at 640 px. Measured on 112 object
# paintings with nobody in them (review1 thumbnail calibration): their crops gave false faces up to 0.83 (a crown,
# an abacus); the figures in 98 Napoleon paintings were found at 0.80 to 0.95.
PERSON_TILE_FACE = 0.85
# The clip checker asked about a crop: the first real video's thumb1 (a man in the tent's doorway) fit "a tent with
# people in it" over "an empty tent" by 0.55 on the whole picture (under EMPTY_MARGIN) and by 1.29 on its best
# crop (1.05 on a closer crop); its thumb3 (an empty slope) by -1.43 at most. Whole-picture checks on painted
# night scenes cannot tell a person from footprints (thumb3 read as a person by 2.15), so only crops of a thing
# the story says was empty are asked.
EMPTY_TILE_MARGIN = 1.0
# How a figure the plan marks as a bound is said (bounded): "9 DAYS ADRIFT" when the log only shows she drifted
# for at most nine days is "UP TO 9 DAYS ADRIFT". The plan's idea may carry 'bound' ('max' or 'min'); without it
# the story's own words around the figure decide ("up to nine days", "more than seventy years").
BOUND_WORDS = {'max': 'UP TO', 'min': 'OVER'}
BOUND_MARKS = {'max': ('max', 'maximum', 'up to', 'up_to', 'at most', 'at_most', 'upper'),
               'min': ('min', 'minimum', 'at least', 'at_least', 'over', 'more than', 'lower')}
BOUND_SAID = {'max': r'up to|as many as|at most|at the most|no more than|as long as|as much as|a maximum of|maximum of',
              'min': r'more than|over|at least|upwards of|in excess of|a minimum of'}
QUALIFIED = re.compile(r'^(?:UP TO|OVER|ABOUT|NEARLY|ALMOST|AROUND|MORE THAN|AT LEAST|AT MOST|UNDER|ONLY)\b')
MONTHS = ('january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november',
          'december')
ORDINALS = {word: number for number, word in enumerate(
    'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth '
    'fifteenth sixteenth seventeenth eighteenth nineteenth twentieth'.split(), 1)}
# A size word in a scene is part of what the picture must show: "a tiny torn scrap of paper" painted as a large
# sheet contradicts the story. The checker is asked with the size kept, and the picture must fit it better than
# the same thing with the opposite size (SIZE_OPPOSITE).
SIZES = {'tiny': 'large', 'small': 'large', 'little': 'large', 'miniature': 'large', 'large': 'tiny', 'big': 'tiny',
         'huge': 'tiny', 'giant': 'tiny', 'enormous': 'tiny', 'massive': 'tiny'}
SMALL_CUE = 'small and alone, seen from a little distance, with bare space all around it'
# A small thing must also look small: its lit area (lit_area) at most SMALL_AREA of the picture. The painter
# put the Somerton scrap on a large sheet (or in a frame) in most of 22 pictures, which the checker still
# called "a tiny torn scrap" (it fits the scrap on top). Lit area turned down 16 of the 19 sheets (10-15%) and
# none of the scraps alone on the wood (5-7%): one-sided, it lets a dim sheet through, never a good one out.
SMALL_AREA = 0.10

ONES = {word: value for value, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
    'seventeen eighteen nineteen'.split())}
TENS = {word: value for value, word in zip(range(20, 100, 10), 'twenty thirty forty fifty sixty seventy eighty ninety'.split())}
SCALES = {'hundred': 100, 'thousand': 10 ** 3, 'million': 10 ** 6, 'billion': 10 ** 9, 'trillion': 10 ** 12}
LETTER_SCALES = {'k': 10 ** 3, 'm': 10 ** 6, 'b': 10 ** 9, 'bn': 10 ** 9}
NOTHING = {'nothing', 'none', 'scratch'}  # "From nothing to ten thousand" pays off "$0 -> $10K".
FIGURE = re.compile(r'(\d[\d,]*(?:\.\d+)?)((?:bn|[kmb])(?![a-z]))?|([a-z]+)|(%)|([.;:!?,])')
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
# A retirement plan's name is not a sum: "401(k)" and "401K" are the same plan, never 401 or 401,000 dollars.
PLAN_NAME = re.compile(r'(?<![$\d])\b(?:401|403|457)\s*\(?\s*[kb]\s*\)?(?![a-z])')
PICTURE = re.compile(r'picture(\d+)-(\d+)\.png$')
# Words a short's cover never ends on ("...90% OF", "...SAVE THEIR"), and words that start a new clause, where
# a long hook is best cut ("STOP DOING THIS | IF YOU WANT...").
TAIL = {'a', 'an', 'the', 'and', 'or', 'but', 'nor', 'to', 'of', 'for', 'in', 'on', 'with', 'from', 'into', 'as', 'at', 'by',
        'is', 'are', 'was', 'were', 'be', 'been', 'if', 'so', 'than', 'because', 'your', 'our', 'their', 'my', 'his', 'her',
        'its', 'every', 'single', 'very', 'about'}
CLAUSE = {'that', 'because', 'and', 'so', 'if', 'when', 'which', 'who', 'until', 'unless', 'but', 'while', 'before', 'after'}
COVER_WORDS, COVER_CHARS = 4, 26


class ThumbError(RuntimeError):
    """The thumbnails could not be made at all. The caller makes the simple thumbnail instead."""


@dataclass(eq=False)  # Two of them are the same only when they are the same object.
class Source:
    """One picture a thumbnail can be built on."""
    image: Image.Image
    kind: str  # 'frame' | 'gallery' | 'paint' | 'host' | 'gradient'
    chapter: int = 0
    at: float = 0.0
    clip_id: str = ''
    ai: bool = False
    pre: float = 0.0  # How good it looks before anything is drawn on it (prescore).
    face_box: tuple | None = None  # The host's face: x, y, width, height in this picture's own pixels.
    owner: int = -1  # The idea a picture was painted for.
    seen: dict = field(default_factory=dict, repr=False)  # What was measured on it, kept for the next layout.
    record: dict | None = field(default=None, repr=False)  # A real archive picture's record (kind 'archive').


@dataclass(eq=False)  # Two of them are the same only when they are the same object.
class Composite:
    """One finished thumbnail, with what the checks need to know about it."""
    image: Image.Image
    text_mask: np.ndarray  # The letters alone, 0-255, the size of the image.
    text_box: tuple  # x0, y0, x1, y1 around the letters, their outline and any box.
    face_box: tuple | None  # x0, y0, x1, y1 of the host's face, when he is in it.
    idea: dict
    layout: str
    source: Source
    checks: dict = field(default_factory=dict)
    score: float = 0.0
    plate: Image.Image | None = None  # The graded picture before the words, small: what the scorer looks at.
    notes: dict = field(default_factory=dict)


# ----- the font ------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=96)
def _face(path: str, size: int):
    return ImageFont.truetype(path, size)


def font(size: int) -> ImageFont.FreeTypeFont:
    """The thumbnail font at a size: Anton when it is installed, else a heavy Windows font."""
    for path in FONTS:
        if Path(path).is_file():
            try:
                return _face(str(path), int(size))
            except OSError:
                continue
    raise ThumbError('No font for the thumbnail words was found. Run: .\\.venv\\Scripts\\python.exe download_models.py --thumbs')


def cap_ratio() -> float:
    """A capital's height as a share of the font size (0.86 for Anton, 0.70 for Segoe UI Black)."""
    box = font(400).getbbox('H')
    return (box[3] - box[1]) / 400


# ----- the ideas, checked against the finished script ----------------------------------------------------

def _spoken(tokens: list, index: int) -> tuple[float | None, int]:
    """A number said in words from tokens[index] on ("four thousand four hundred", "one point five million"):
    its value and where it ends, or (None, index) when no number starts there."""
    def word(at: int) -> str:
        return tokens[at][1] if at < len(tokens) and tokens[at][0] == 'word' else ''

    total, current, seen, at = 0.0, 0.0, False, index
    if word(at) == 'half' and word(at + 1) in ('a', 'an') and word(at + 2) in SCALES:
        return 0.5 * SCALES[word(at + 2)], at + 3
    if word(at) in ('a', 'an') and word(at + 1) in SCALES:
        current, seen, at = 1.0, True, at + 1
    while True:
        name = word(at)
        if name in ONES:
            value = ONES[name]
            after_tens = current % 100 in TENS.values() and 0 < value < 10
            if seen and not (after_tens or current % 100 == 0):
                break  # "One two three" is three numbers, not six.
            current += value
        elif name in TENS:
            if seen and current % 100:
                break
            current += TENS[name]
        elif name == 'hundred':
            if not seen or not 0 < current < 100:
                break
            current *= 100
        elif name in SCALES:
            if not seen:
                break
            total, current = total + (current or 1) * SCALES[name], 0.0
        elif name == 'and' and seen and current % 100 == 0 and (word(at + 1) in ONES or word(at + 1) in TENS):
            at += 1
            continue
        elif name == 'point' and seen and ONES.get(word(at + 1), 10) < 10:
            place = 0.1
            at += 1
            while ONES.get(word(at), 10) < 10:
                current, place, at = current + ONES[word(at)] * place, place / 10, at + 1
            while word(at) in SCALES:  # After a decimal only "million" and the like can follow.
                current, at = current * SCALES[word(at)], at + 1
            break
        else:
            break
        seen, at = True, at + 1
    return (total + current, at) if seen else (None, index)


def numbers(text: str, words: bool = True) -> set[tuple[float, bool]]:
    """Every figure a text states, as (value, is it a percentage).

    "$10K", "10,000", "10 thousand" and "ten thousand" are all 10000; "1.5M" is 1500000; "90%" and "ninety
    percent" are (90, True). With words=False only figures written in digits count (a thumbnail's "THE ONE
    MISTAKE" does not claim the number 1).
    """
    text = re.sub(r'(?<=[a-z])-(?=[a-z])', ' ', str(text).lower().replace('per cent', 'percent'))
    text = PLAN_NAME.sub(' plan ', text)
    tokens = []
    for digits, letter, name, sign, stop in FIGURE.findall(text):
        if digits:
            try:
                tokens.append(('figure', float(digits.replace(',', '')) * LETTER_SCALES.get(letter, 1)))
            except ValueError:
                continue
        else:  # Punctuation ends a number said in words: "four hundred. Nineteen..." is two numbers.
            tokens.append(('word', name) if name else ('percent', sign) if sign else ('stop', stop))
    found, at, before = [], 0, None  # before: where the last number in words ended, its value and its place in found.
    while at < len(tokens):
        kind, value = tokens[at]
        start, pair = at, None
        if kind == 'figure':
            at += 1
            while at < len(tokens) and tokens[at][0] == 'word' and tokens[at][1] in SCALES:
                value, at = value * SCALES[tokens[at][1]], at + 1
        elif kind == 'word' and words and value in NOTHING:
            value, at = 0.0, at + 1
        elif kind == 'word' and words:
            value, at = _spoken(tokens, at)
            if value is None:
                at += 1
                continue
            # A year said as two pairs: "nineteen ninety nine", "twenty twenty four". Its halves are no numbers.
            if before and before[0] == start and before[1] in (19, 20) and value < 100:
                pair = before[1] * 100 + value
                found[before[2]] = None
            before = (at, value, len(found))
        else:
            at += 1
            continue
        percent = at < len(tokens) and (tokens[at][0] == 'percent' or tokens[at] == ('word', 'percent'))
        found.append((round(pair, 6), False) if pair is not None else (round(value, 6), percent))
    return {figure for figure in found if figure is not None}


def _stated(figures: set, said: set) -> bool:
    """True when every figure is among those said. A percentage must be said as a percentage, and a sum as a
    sum: "ninety percent" does not pay off "$90"."""
    return all((value, percent) in said for value, percent in figures)


def _stem(word: str) -> str:
    """A word without its ending, so "paying" and "pays" match "pay"."""
    word = word.lower().split("'")[0]
    for ending in ('ing', 'ed', 'es', 'ly', 'er', 's'):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[:-len(ending)]
            break
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]  # "stopped" -> "stopp" -> "stop".
    return word[:-1] if len(word) > 3 and word[-1] == 'e' else word


def _chapter_text(plan: dict, chapters: list, index: int) -> str:
    """What chapter index says: its spoken lines, and the plan's beats for it."""
    parts = []
    written = chapters[index] if index < len(chapters) and isinstance(chapters[index], dict) else {}
    for segment in written.get('segments') or []:
        parts += [str(line) for line in segment.get('lines') or []]
    planned = plan.get('chapters') or []
    if index < len(planned) and isinstance(planned[index], dict):
        parts += [str(beat) for beat in planned[index].get('beats') or []]
    return ' '.join(parts)


def _names(*notes) -> set[str]:
    """Words the plan's own notes use as a name: capitalised inside a sentence and never written small.
    A sentence's first word is never counted: "Stop" is not a name."""
    names, small = set(), set()
    for note in notes:
        tokens = str(note or '').split()
        words = [re.sub(r"(?:['\u2019]s)?\W*$", '', token.lstrip('"(\'\u201c\u2018')) for token in tokens]
        for index, word in enumerate(words):
            if not word.isalpha() or len(word) < 3:
                continue
            start = index == 0 or tokens[index - 1][-1:] in '.!?:'
            if word[0].isupper() and not start:
                names.add(word.upper())
            elif word.islower():
                small.add(word.upper())
    return names - small


def scene_thing(scene: str) -> str:
    """What a scene shows, as the clip checker is asked about it: "A black bicorne military hat resting on a
    dark wooden table, dramatic side light, plain dark background" -> "a photo of a bicorne military hat".
    The lighting and framing, the place it is in and the loose words ("black", "old") are left out: they
    match any picture painted in the thumbnails' look. '' when the scene says nothing."""
    parts = [part for part in str(scene or '').split(',') if part.strip() and not LOOK_WORDS.search(part.lower())]
    text = ' ' + re.sub(r'\s+', ' ', re.sub(r"[^\w\s'-]", ' ', ' '.join(parts).lower())).strip() + ' '
    end = THING_END.search(text)
    words = THING_LEAD.sub('', (text[:end.start()] if end else text).strip()).split()
    words = [word for word in words if word not in LOOSE]
    while words and words[0] == 'of':  # "a tall stack of gold coins" -> "gold coins"
        words = words[1:]
    return f"a photo of a {' '.join(words)}" if words else ''


def title_subject(plan: dict, chapters: list | None = None) -> str:
    """Who the video is about, when its keyword or title names one: "Napoleon" for "Napoleon's Height: How a
    200-Year Myth Shrank Him". A name is a word the script and the plan's notes write capitalised inside a
    sentence and never small (_names); the keyword's names come first, then the title's. '' when there is none:
    "Calf raises benefits" names nobody."""
    try:
        count = max(len(chapters or []), len(plan.get('chapters') or []))
        notes = [plan.get(key) for key in ('promise', 'description', 'why_now', 'topic', 'hook_line')]
        names = _names(*(_chapter_text(plan, chapters or [], index) for index in range(count)), *notes)
        for source in (plan.get('keyword'), plan.get('title')):
            run = []
            for token in str(source or '').split():
                word = re.sub(r"(?:['’]s)?\W*$", '', token.strip('"(\'“‘'))
                if word.isalpha() and word.upper() in names:
                    run.append(word)
                elif run:
                    break
            if run:
                return ' '.join(run)
    except Exception:  # A subject is a bonus: never worth a thumbnail.
        log.exception('The title subject could not be found')
    return ''


def _home(plan: dict, stating: list[int], count: int) -> int | None:
    """The chapter that pays a number off, among those that say it. The opening teases the video's best
    figures before they are worked out, so the plan's best chapter or a chapter that answers one of its open
    questions comes first, then the first chapter after the opening that is not the last (the recap), and the
    opening last of all."""
    if not stating:
        return None
    paid = [loop.get('paid_in') for loop in plan.get('open_loops') or [] if isinstance(loop, dict)]
    for wanted in [plan.get('best_chapter'), *sorted((number for number in paid if isinstance(number, int)), reverse=True)]:
        if wanted in stating:
            return wanted
    middle = [number for number in stating if 1 < number < count]
    return (middle or [number for number in stating if number > 1] or stating)[0]


def _title_idea(plan: dict) -> dict:
    text = thumb_words(' '.join(str(plan.get('title') or '').split()[:3])) or 'WATCH THIS'
    return {'style': 'face', 'text': text, 'highlight': max(text.split(), key=len), 'chapter': 0, 'payoff': '', 'scene': ''}


def ideas_for(plan: dict, chapters: list[dict], starts: list[float] | None = None) -> list[dict]:
    """The plan's thumbnail ideas that the finished video really pays off, best first. Always at least one.

    An idea is dropped when its words state a number the script never says, or shout a hype word the script
    does not use. A name the plan's notes mention but the video never says is taken out of the words. An idea
    whose number is said in another chapter than the plan thought is pointed at that chapter. Each idea gets
    'rank' (0 is the best), 'clock' (when its chapter starts, from starts) and 'title_overlap' (its words
    mostly repeat the title, which costs it a little in the scoring). With nothing left, the title's first
    three words are the idea.

    A fear plan (genre.of) is checked by fear_ideas_for instead.
    """
    if genres.of(plan) == 'fear':
        return fear_ideas_for(plan, chapters, starts)
    try:
        count = max(len(chapters or []), len(plan.get('chapters') or []))
        ideas = clean_thumbnail_ideas(plan, plan.get('thumbnail_text') or '', count, keep_hype=True)
        said = [numbers(_chapter_text(plan, chapters or [], index)) for index in range(count)]
        script = ' '.join(_chapter_text(plan, chapters or [], index) for index in range(count))
        title = str(plan.get('title') or '')
        heard = {_stem(word) for word in WORD.findall(script.lower())}
        known = heard | {_stem(word) for word in WORD.findall(title.lower())}
        notes = [plan.get(key) for key in ('promise', 'description', 'why_now', 'pinned_comment')]
        title_stems = {_stem(word) for word in WORD.findall(title.lower()) if word not in STOP}
        kept = []
        for idea in ideas:
            idea = dict(idea)
            figures, chapter = numbers(idea['text'], words=False), idea['chapter']
            if figures and not (1 <= chapter <= count and _stated(figures, said[chapter - 1])):
                home = _home(plan, [index + 1 for index in range(count) if _stated(figures, said[index])], count)
                if home is None and not _stated(figures, set().union(*said)):
                    continue  # The video never says this number.
                chapter = home or 0
            words = idea['text'].split()
            if any(thumb_hype(word) and _stem(word.strip("'$%+-")) not in heard for word in words):
                continue
            if re.search(r"won'?t believe|don'?t want you to know", idea['text'], re.I):
                continue
            unsaid = {name for name in _names(idea.get('payoff'), idea.get('scene'), *notes) if _stem(name) not in known}
            words = [word for word in words if re.sub(r"['’]S$", '', word).strip("'\".,!?") not in unsaid]
            text = re.sub(r'^(?:-> ?)+|(?: ?->)+$', '', ' '.join(words)).strip()
            plain = [word for word in text.split() if word != '->']
            if not plain or text in {other['text'] for other in kept}:
                continue
            highlight = idea['highlight'] if idea['highlight'] in plain else (
                next((word for word in plain if re.search(r'\d', word)), '') or max(plain, key=len))
            content = [_stem(word) for word in WORD.findall(text.lower()) if word not in STOP]
            overlap = sum(word in title_stems for word in content) / len(content) if content else 0.0
            kept.append({**idea, 'text': text, 'highlight': highlight, 'chapter': chapter, 'title_overlap': overlap > 0.6})
    except Exception:  # A thumbnail never fails a finished video.
        log.exception('The thumbnail ideas could not be checked')
        kept = []
    kept = kept or [{**_title_idea(plan), 'title_overlap': False}]
    for rank, idea in enumerate(kept):
        chapter = idea['chapter']
        idea['rank'] = rank
        idea['clock'] = clock(starts[chapter - 1]) if starts and 1 <= chapter <= len(starts) else ''
    return kept


def fear_words(value) -> str:
    """The words on a fear thumbnail: capitals, at most FEAR_WORDS words and FEAR_CHARS characters. A clock
    keeps its colon ("3:17 AM"); a question mark, like any other sign, is taken out. '' when nothing is left."""
    text = ' '.join(str(value or '').upper().replace('’', "'").split())
    text = re.sub(r"[^A-Z0-9$%' .,:-]|(?<!\d)[.,:]|[.,:](?!\d)", ' ', text)
    words = [word.strip("'-") for word in text.split() if re.search(r'[A-Z0-9]', word)]
    short = len(words) == FEAR_WORDS + 1 and len(' '.join(words)) <= FEAR_CHARS - 2   # "80 MILES ON FOOT" became "80 MILES ON".
    cut = words if short else words[:FEAR_WORDS]
    while cut and len(' '.join(cut)) > FEAR_CHARS:
        cut = cut[:-1]
    if len(cut) < len(words):
        cut = _trim(cut) or cut
    return ' '.join(word for word in cut if word)


def _plain_words(text: str) -> str:
    return ' '.join(re.sub(r'[^A-Z0-9 ]', ' ', str(text or '').upper().replace("'", '').replace('’', '')).split())


def famous(text: str, story: str = '', about: str = '') -> bool:
    """Are these thumbnail words, whole, the name of a famous show, film or brand (FAMOUS_TITLES)?

    Not when the video is about it (about: the plan's keyword and title name the title, "TITANIC" for the
    Titanic), nor when the words are a phrase of two words or more that the story says itself ("THE VOICE"
    for a story in which "the voice knew things"). A one-word title stays famous however the story uses it."""
    plain = _plain_words(text)
    title = plain if plain in FAMOUS_TITLES else plain.removeprefix('THE ')
    if not plain or title not in FAMOUS_TITLES:
        return False
    if about and re.search(rf'(?<![A-Z0-9]){re.escape(title)}(?![A-Z0-9])', _plain_words(about)):
        return False
    said = f' {_plain_words(story)} '
    return not (len(plain.split()) >= 2 and f' {plain} ' in said)


def _dates(text: str) -> list[tuple[int, int | None, int | None]]:
    """The dates a text gives, as (year, month or None, day or None), in order: "the first of December 1948",
    "December 1, 1948", "July 2022" and a bare "2022" (1500-2099)."""
    lower = ' '.join(str(text or '').lower().replace(',', ' , ').split())
    month = '|'.join(MONTHS)
    day = r'(\d{1,2}|' + '|'.join(ORDINALS) + r')(?:st|nd|rd|th)?'
    patterns = ((rf'\b(?:the\s+)?{day}\s+(?:of\s+)?({month})\s*,?\s*(1[5-9]\d\d|20\d\d)\b', ('day', 'month', 'year')),
                (rf'\b({month})\s+{day}\s*,?\s*(1[5-9]\d\d|20\d\d)\b', ('month', 'day', 'year')),
                (rf'\b({month})\s*,?\s*(?:of\s+)?(1[5-9]\d\d|20\d\d)\b', ('month', 'year')),
                (r'\b(1[5-9]\d\d|20\d\d)\b', ('year',)))
    found, taken = [], []
    for pattern, names in patterns:
        for match in re.finditer(pattern, lower):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue
            parts = dict(zip(names, match.groups()))
            when = parts.get('day')
            day_of = None if when is None else ORDINALS.get(when) or (int(when) if when.isdigit() else None)
            found.append((match.start(), int(parts['year']),
                          MONTHS.index(parts['month']) + 1 if parts.get('month') else None, day_of))
            taken.append(match.span())
    return [(year, month_of, day_of) for _, year, month_of, day_of in sorted(found)]


def honest_years(text: str, story: str) -> str:
    """"N YEARS" on a thumbnail, rounded down to the full years the story's own dates prove.

    "74 YEARS" between "the first of December 1948" and "July 2022" is 73 years and 8 months: "73 YEARS". When a
    pair of the story's dates is N years apart by the calendar, N full years must be shown by its months (and
    days); a start whose month is known with an end that is earlier in the year, or whose month is not given,
    proves only N - 1. A pair with no months ("from 1817 to 1821") says nothing either way, and the words stay."""
    match = re.search(r'\b(\d{1,4})\s+YEARS?\b', str(text or ''))
    if not match:
        return text
    count = int(match.group(1))
    dates = _dates(story)
    proven = short = False
    for start in dates:
        for end in dates:
            if end[0] - start[0] != count or start[1] is None:
                continue
            if end[1] is not None and (end[1] > start[1] or (end[1] == start[1] and None not in (start[2], end[2])
                                                             and end[2] >= start[2])):
                proven = True
            else:
                short = True
    if proven or not short or count < 2:
        return text
    return f'{text[:match.start(1)]}{count - 1}{text[match.end(1):]}'


def bound_of(idea: dict, text: str, story: str) -> str:
    """'max' or 'min' when the thumbnail's figure is a bound, else ''. The plan's idea may say so ('bound': 'max'
    or 'min', BOUND_MARKS); otherwise the story's words do, when they put a bound word right before the same
    figure with the same unit ("up to nine days" for "9 DAYS ADRIFT", BOUND_SAID)."""
    mark = ' '.join(str(idea.get('bound') or '').lower().split())
    for kind, marks in BOUND_MARKS.items():
        if mark in marks:
            return kind
    words = str(text or '').split()
    at = next((index for index, word in enumerate(words) if re.search(r'\d', word)), None)
    if at is None:
        return ''
    values = {value for value, _ in numbers(words[at], words=False)}
    unit = _stem(words[at + 1].lower()) if at + 1 < len(words) and words[at + 1].isalpha() else ''
    lower = ' '.join(str(story or '').lower().split())
    for kind, said in BOUND_SAID.items():
        for found in re.finditer(rf'\b(?:{said})\s+((?:[\w-]+\s+){{0,3}}[\w-]+)', lower):
            phrase = found.group(1)
            if values & {value for value, _ in numbers(phrase)} and (
                    not unit or unit in {_stem(word) for word in WORD.findall(phrase)}):
                return kind
    return ''


def bounded(text: str, kind: str) -> str:
    """The thumbnail's words with their bound said before the figure ("UP TO 9 DAYS ADRIFT"), the last words
    dropped when they no longer fit FEAR_CHARS; unchanged when there is no bound or one is said already, and
    '' when even the bound and the figure do not fit."""
    if kind not in BOUND_WORDS or not text or QUALIFIED.match(text):
        return text
    words = text.split()
    at = next((index for index, word in enumerate(words) if re.search(r'\d', word)), None)
    if at is None:
        return text
    words = words[:at] + BOUND_WORDS[kind].split() + words[at:]
    last = at + len(BOUND_WORDS[kind].split())
    while len(words) > last + 1 and (len(' '.join(words)) > FEAR_CHARS or len(words) > FEAR_WORDS + 2):
        words = words[:-1]
    return ' '.join(words) if len(' '.join(words)) <= FEAR_CHARS else ''


# The end of a scene's part that says only how it is lit ("... under one hard light", "... in deep shadow").
FEAR_LOOK_TAIL = re.compile(
    r'\s+(?:under|in|with|lit by|against|beneath|by)\s+(?:(?:a|an|one|the|single|soft|hard|dim|harsh|warm|cold|cool|pale'
    r'|deep|faint|low)\s+)*(?:[\w-]+\s+)?(?:light|lamp|lamplight|lighting|shadows?|background|darkness|moonlight'
    r'|candlelight|glow)\b.*$', re.I)
# The same for a part lit by a source FEAR_LOOK_TAIL does not name ("... lit by one lantern", "... under the moon"):
# the Mary Celeste rehearsal's "nine barrels in a dim hold lit by one lantern" lost its whole part to LOOK_WORDS.
FEAR_SOURCE_TAIL = re.compile(
    r'\s+(?:under|in|with|lit by|against|beneath|by)\s+(?:(?:a|an|one|the|single|soft|hard|dim|harsh|warm|cold|cool|pale'
    r'|deep|faint|low|only)\s+)*(?:[\w-]+\s+)?(?:lamps|lanterns?|candles?|torch(?:es)?|torchlight|firelight|flames?|moon'
    r'|starlight)\b.*$', re.I)
# A count before a fear thing ("nine empty barrels"): the checker is asked about the thing, not how many.
FEAR_COUNT = re.compile(r'^(?:(?:a|an|the)\s+)?(?:\d+|' + '|'.join(
    'two three four five six seven eight nine ten eleven twelve dozen dozens several many'.split()) + r')\s+', re.I)


def fear_thing(scene: str, era: str = '', region: str = '') -> str:
    """scene_thing for a fear scene, which opens with its era and region ("December 1900, Outer Hebrides,
    Scotland, a lighthouse lamp room..."): those parts say when and where, not what, and are left out first.

    The checker is asked for "a dark photo of a ..." (FEAR_ASK): a night picture scores low on "a photo of a log
    farmhouse" however right it is. Measured with fit.Matcher on 22 pictures painted by imagegen.Painter in
    FEAR_THUMB_LOOK for 9 fear scenes, all right by eye: "a photo of a" gave them a median of -4.1 and passed 5
    of 22 at SCENE_FIT; "a dark photo of a" a median of 0.6 and passes 17 of 22 (the misses: "ship's logbook",
    a rare word, and a candle in a jar), while a picture asked about another scene's thing stays at -12.4
    (median) and -4.8 (95th percentile), passing 1% of the time."""
    stamp ={part.strip().casefold() for part in [era, *str(region or '').split(',')] if part and part.strip()}
    parts = [part.strip() for part in str(scene or '').replace(':', ',').split(',')]
    kept = [part for part in parts if part and part.casefold() not in stamp and not fearcheck.YEAR.fullmatch(part)
            and not re.fullmatch(r'(?:(?:early|late|mid|the|in|during|circa)\s+)*'
                                 r'(?:(?:january|february|march|april|may|june|july|august|september|october|november'
                                 r'|december)\s+)?(?:1[5-9]\d\d|20[0-2]\d)s?', part, re.I)]
    # "a scrap of paper on a table under one hard light": the light at the end would drop the whole part.
    kept = [FEAR_SOURCE_TAIL.sub('', FEAR_LOOK_TAIL.sub('', part)) for part in kept]
    # "inside a log farmhouse at night": a part that opens with where it is would end its thing at once.
    kept = [re.sub(r'^(?:inside|in|at|on|by|near|under|within|outside)\s+(?:of\s+)?', '', part, flags=re.I) for part in kept]
    kept = [FEAR_COUNT.sub('', part) for part in kept]
    joined = ', '.join(re.sub(r'\b(?:empty|deserted|abandoned|unmanned)\s+', '', part, flags=re.I) for part in kept)
    thing = scene_thing(joined)
    if not thing:
        # Every part named its light ("nine barrels in a dim hold lit by one lantern"): the part up to its first
        # word of light is the thing. Never the era and the region: "December 1872 north atlantic" is no thing,
        # and a painted picture checked against it is thrown away (the Mary Celeste rehearsal).
        for part in joined.split(','):
            look = LOOK_WORDS.search(part.lower())
            thing = scene_thing(part[:look.start()] if look else part)
            if thing:
                break
    # "a tent half buried in snow", "a door left ajar": what is done to the thing is not the thing.
    thing = re.sub(r'(?<=\S)\s+(?:half|partly|partially|almost|nearly|still|left)(?:\s+[a-z-]+)?$', '', thing)
    if not thing:
        return ''
    # Its size is part of what must be shown ("a tiny torn scrap"): scene_thing leaves size words out as loose.
    head = THING_END.search(' ' + ' '.join(joined.lower().split()) + ' ')
    lead = (' ' + ' '.join(joined.lower().split()) + ' ')[:head.start() if head else None]
    size = next((word for word in re.findall(r'[a-z]+', lead) if word in SIZES), '')
    if size and size not in thing.split():
        thing = thing.replace('a photo of a ', f'a photo of a {size} ', 1)
    return thing.replace('a photo of a ', FEAR_ASK, 1)


def lit_area(image: Image.Image) -> float:
    """The share of a picture that is its lit subject: brighter than its mean by 1.5 standard deviations (and
    than 80), measured small and softened, so that a lit sheet counts whole and a speck of noise not at all."""
    grey = cv2.GaussianBlur(np.asarray(image.convert('L').resize((160, 90)), np.float32), (0, 0), 1.5)
    return float((grey > max(80.0, float(grey.mean() + 1.5 * grey.std()))).mean())


def head_of(thing: str) -> str:
    """A fear thing said plainly, without whose it is: "a dark photo of a ship's logbook" -> "a dark photo of a
    logbook". The checker knows a rare possessive phrase less well than the plain word (measured: the logbook
    painted for the Mary Celeste scored -4.9 as "a ship's logbook" and -2.7 as "a logbook")."""
    return re.sub(r"\b[\w-]+'s\s+", '', str(thing or ''))


def _close_call(own: float, others: list[float]) -> bool:
    """A painted fear picture under SCENE_FIT that still shows its own thing: within SCENE_CLOSE of the gate,
    and at least SCENE_MARGIN above every other thing of the same video. The checker is unsure of rare words,
    but it can still tell a logbook from the deck and the rope of the same story. Needs another thing to
    compare with."""
    return bool(others) and own >= SCENE_FIT - SCENE_CLOSE and own >= max(others) + SCENE_MARGIN


def size_of(thing: str) -> str:
    """The size word in a fear scene's thing ("tiny" in "a dark photo of a tiny torn scrap of paper"), or ''."""
    return next((word for word in re.findall(r'[a-z]+', str(thing or '').lower()) if word in SIZES), '')


def opposite_size(thing: str) -> str:
    """The same thing at the opposite size ("a dark photo of a large torn scrap of paper"), or '' without one."""
    size = size_of(thing)
    return re.sub(rf'\b{size}\b', SIZES[size], thing, count=1) if size else ''


def opposites_of(thing: str) -> list[str]:
    """What a picture of a sized fear thing must fit worse than its own thing: the thing at the opposite size,
    and for a thing made "of" a material, a piece of that material at the opposite size ("a dark photo of a
    large piece of paper" for "a tiny torn scrap of paper"). Measured on 8 pictures painted for the Somerton
    scrap: the two that were a plain large sheet fit "a large piece of paper" better (6.3 against 2.7 and 4.6);
    the six with a small scrap fit their own thing better by 2.4 to 4.8. [] without a size."""
    size = size_of(thing)
    if not size:
        return []
    made = re.search(r'\bof ([a-z]+)$', thing)
    return [opposite_size(thing)] + ([f'{FEAR_ASK}{SIZES[size]} piece of {made.group(1)}'] if made else [])


SUPPORT = re.compile(r"\b(?:on top of|on|upon|atop)\s+(?:(?:a|an|the|one|its|his|her|their)\s+)?([a-z][a-z' -]*?)"
                     r"(?=\s+(?:in|at|under|beside|by|near|next|with|against|inside|of|beneath|below|above|while|as|where"
                     r"|that|and)\b|$)")


def _support(part: str) -> str:
    """What a scene's part puts its thing on ("bedside table" in "a candle on a bedside table in a cabin"), its
    loose words left out ("wooden table" for "a dark wooden table"), or ''."""
    found = SUPPORT.search(' '.join(str(part or '').lower().split()))
    words = [word for word in (found.group(1).split() if found else []) if word not in LOOSE | {'empty'}]
    return ' '.join(words)


def _a(noun: str) -> str:
    """The noun with its article: "a bed", "an oak chest", "folded clothes"."""
    if re.search(r'[^s]s$', noun):
        return noun
    return f"{'an' if noun[:1] in 'aeiou' else 'a'} {noun}"


def placement(idea: dict) -> tuple[str, list[str]]:
    """What a fear picture must show about where its thing is: the thing on its own support, as the checker is
    asked ("a dark photo of a candle on a bedside table"), and the same thing on each other thing the scene
    puts something on ("... on a bed", from "a quilt on an empty bed"), which must not fit better by PLACE_MARGIN.
    Only supports are compared: the checker reads a picture as a bag of things, and a logbook beside the lamp the
    scene names fits "a logbook on an oil lamp" best. ('', []) when the scene puts its thing on nothing, or
    nothing else on anything. What the thing is doing is left out ("candle", not "candle burning"), and the
    era and the region (parts that open with a capital or a figure) are not supports."""
    thing = head_of(str(idea.get('thing') or '')).removeprefix(FEAR_ASK).removeprefix('a photo of a ').strip()
    while len(thing.split()) > 1 and thing.split()[-1].endswith('ing'):
        thing = thing.rsplit(' ', 1)[0]
    parts = [part.strip() for part in str(idea.get('scene') or '').replace(':', ',').split(',') if part.strip()]
    words = thing.split()
    own = next((part for part in parts if words and all(re.search(rf'\b{re.escape(word)}\b', part.lower()) for word in words)), '')
    support = _support(own)
    if not support:
        return '', []
    others = []
    for part in parts:
        if part is own or part[:1].isupper() or part[:1].isdigit():
            continue
        other = _support(part)
        if other and other != support and not set(other.split()) & set(words) and other not in others:
            others.append(other)
    if not others:
        return '', []
    return f'{FEAR_ASK}{thing} on {_a(support)}', [f'{FEAR_ASK}{thing} on {_a(other)}' for other in others]


def fear_ideas(plan: dict, count: int, script: str = '') -> list[dict]:
    """The fear thumbnail concepts that came with the plan, cleaned: at most 6, each one of THUMB_STYLES_FEAR,
    its words (fear_words; "" only for 'place' and 'silhouette'), the red word, the chapter, the payoff and a
    scene made safe to paint (fearcheck.scene_safe: no bodies, children, faces or monsters the story lacks, the
    era and region first). An explainer style is read as its fear recipe: 'face' is the host with evidence,
    'number' the clue. Never raises."""
    ideas, seen = [], set()
    era, region = str(plan.get('era') or ''), str(plan.get('region') or '')
    entries = plan.get('thumbnail_ideas') if isinstance(plan, dict) else None
    for entry in entries if isinstance(entries, list) else []:
        try:
            if not isinstance(entry, dict):
                continue
            text = fear_words(entry.get('text')) if isinstance(entry.get('text'), str) else ''
            style = entry.get('style')
            style = style if style in THUMB_STYLES_FEAR else {'face': 'host_evidence', 'number': 'clue'}.get(style, 'object')
            if style == 'object' and re.search(r'\d', text):
                style = 'clue'  # A figure is the hook, whatever the idea was called.
            if (not text and style not in WORDLESS_STYLES) or (text and text in seen):
                continue
            words = text.split()
            wanted = fear_words(entry.get('highlight')) if isinstance(entry.get('highlight'), str) else ''
            highlight = (wanted if wanted in words else next((word for word in words if re.search(r'\d', word)), '')
                         or (max(words, key=len) if words else ''))
            chapter = entry.get('chapter')
            chapter = int(chapter) if isinstance(chapter, (int, float)) and not isinstance(chapter, bool) else 0
            chapter = 0 if chapter < 1 else min(chapter, max(1, count))
            scene = ' '.join(re.sub(r"[^\w\s,.:'-]", ' ', str(entry.get('scene') or '')).split())[:240]
            notes = []
            if scene:
                # "no people" names people: the safety pass would hide a face nobody asked for ("seen from behind").
                scene = re.sub(r'\bno (?:people|persons?|humans?|one)\b', 'nobody', scene, flags=re.I)
                scene, notes = fearcheck.scene_safe(scene, script, era, region)
            seen.add(text)
            ideas.append({'style': style, 'text': text, 'highlight': highlight, 'chapter': chapter,
                          'payoff': ' '.join(str(entry.get('payoff') or '').split())[:160], 'scene': scene,
                          'thing': fear_thing(scene, era, region) if scene else '', 'safety': notes,
                          'bound': ' '.join(str(entry.get('bound') or '').lower().split())[:20], **({'era': era} if era else {})})
        except Exception:  # A thumbnail idea is never worth a failed video.
            log.exception('A fear thumbnail idea could not be read')
    return ideas[:6]  # Three are used; the rest stand in for any the checks drop (fear_ideas_for).


def fear_ideas_for(plan: dict, chapters: list[dict], starts: list[float] | None = None) -> list[dict]:
    """ideas_for for a fear plan: the plan's fear concepts the finished story backs up, best first, at least one.

    An idea is dropped when its words state a figure the story never gives, or fail fearcheck.claim_flags: a
    claim the story does not support ("UNSOLVED" for a solved case, "NEVER FOUND", "REAL GHOST"), a banned word
    (TERRIFYING, SHOCKING, REAL, PROOF), gore, profanity, a monster the story lacks or a real person's name,
    and when its words are a famous show's, film's or brand's name (famous: "THE VOICE"). A dropped idea is
    replaced by the next one the plan has (up to three are kept). A figure is said as the record has it: full
    years only (honest_years: "74 YEARS" for 73 years and 8 months is "73 YEARS") and a bound as a bound
    (bound_of, bounded: "UP TO 9 DAYS ADRIFT").
    Each idea gets 'rank', 'clock' and 'title_overlap' as in ideas_for. With nothing left, the host carries the
    plan's thumbnail_text, or no words at all.
    """
    kept = []
    try:
        count = max(len(chapters or []), len(plan.get('chapters') or []))
        said = [numbers(_chapter_text(plan, chapters or [], index)) for index in range(count)]
        script = ' '.join(_chapter_text(plan, chapters or [], index) for index in range(count))
        title = str(plan.get('title') or '')
        known = {_stem(word) for word in WORD.findall((script + ' ' + title).lower())}
        notes = [plan.get(key) for key in ('promise', 'description', 'why_now', 'pinned_comment')]
        title_stems = {_stem(word) for word in WORD.findall(title.lower()) if word not in STOP}
        story = f"{plan.get('era') or ''}. {script}"
        about = f"{plan.get('keyword') or ''} | {title}"
        # What the story and the plan say was empty ("found the tent empty"): a picture of it must show nobody.
        said_empty = empty_things(' '.join([script, *(str(plan.get(key) or '') for key in (
            'topic', 'promise', 'description', 'hook_line'))]))
        for idea in fear_ideas(plan, count, script):
            chapter = idea['chapter']
            if famous(idea['text'], script, about):
                log.info('Fear thumbnail "%s" dropped: the name of a famous show, film or brand', idea['text'])
                continue
            # The figure as the record has it: full years only, and a bound said as one ("UP TO 9 DAYS").
            honest = honest_years(idea['text'], story)
            honest = bounded(honest, bound_of(idea, honest, story))
            if idea['text'] and not honest:
                log.info('Fear thumbnail "%s" dropped: its bound does not fit', idea['text'])
                continue
            if honest != idea['text']:
                log.info('Fear thumbnail "%s" said as the record has it: "%s"', idea['text'], honest)
            figures = numbers(idea['text'], words=False)
            stated = [index for index in range(count) if _stated(figures, said[index])
                      or _stated(numbers(honest, words=False), said[index])]
            if figures and chapter not in [index + 1 for index in stated]:
                home = _home(plan, [index + 1 for index in stated], count)
                if home is None and not (_stated(figures, set().union(*said))
                                         or _stated(numbers(honest, words=False), set().union(*said))):
                    log.info('Fear thumbnail "%s" dropped: a figure the story never gives', idea['text'])
                    continue
                chapter = home or 0
            problems = fearcheck.claim_flags('', [honest], script, plan) if honest else []
            if problems and honest != idea['text']:
                # A figure made honest from the story's own dates is backed by them: only a figure that neither
                # the words as planned nor as corrected are backed by counts against it.
                first = fearcheck.claim_flags('', [idea['text']], script, plan)
                problems = [problem for problem in problems if 'never gives' not in problem
                            or any('never gives' in other for other in first)]
            if problems:
                log.info('Fear thumbnail "%s" dropped: %s', honest, '; '.join(problems))
                continue
            idea = {**idea, 'text': honest, 'highlight': idea['highlight'] if idea['highlight'] in honest.split() else ''}
            unsaid = {name for name in _names(idea.get('payoff'), idea.get('scene'), *notes) if _stem(name) not in known}
            words = [word for word in idea['text'].split() if re.sub(r"'S$", '', word).strip("'\".,!") not in unsaid]
            text = ' '.join(words)
            if not text and idea['style'] not in WORDLESS_STYLES:
                continue
            if text and text in {other['text'] for other in kept}:
                continue
            highlight = idea['highlight'] if idea['highlight'] in words else (
                next((word for word in words if re.search(r'\d', word)), '') or (max(words, key=len) if words else ''))
            content = [_stem(word) for word in WORD.findall(text.lower()) if word not in STOP]
            overlap = sum(word in title_stems for word in content) / len(content) if content else 0.0
            empty = empty_subject(idea, said_empty | empty_things(idea.get('payoff')))
            if empty:
                log.info('Fear thumbnail "%s": the story says its %s was empty, a picture of it must show nobody',
                         text, empty)
            kept.append({**idea, 'text': text, 'highlight': highlight, 'chapter': chapter,
                         'title_overlap': overlap > 0.6, **({'empty': empty} if empty else {})})
        # Three are used. An idea with words comes before one without: a wordless picture gives the viewer no
        # reason to click (judged on r5 and r6: the wordless farmhouse read as a holiday card), so it takes a
        # place only when fewer than three ideas with words are left.
        kept = sorted(kept, key=lambda idea: not idea['text'])[:3]
        try:
            title_problems = fearcheck.claim_flags(title, [], script, plan)
            if title_problems:  # The title is the plan's (longform); here it can only be reported.
                log.warning('The fear title has unsupported claims: %s', '; '.join(title_problems))
        except Exception:
            pass
    except Exception:  # A thumbnail never fails a finished video.
        log.exception('The fear thumbnail ideas could not be checked')
        kept = []
    text = fear_thumbnail_text(plan, chapters)
    if not kept:
        kept = [{'style': 'host_evidence', 'text': text, 'chapter': 0, 'payoff': '', 'scene': '', 'thing': '',
                 'highlight': _key_word(text), 'title_overlap': False}]
    for rank, idea in enumerate(kept):
        chapter = idea['chapter']
        idea['rank'] = rank
        idea['clock'] = clock(starts[chapter - 1]) if starts and 1 <= chapter <= len(starts) else ''
        # A wordless place or silhouette is also drawn with the video's own thumbnail words (fear_candidates):
        # the Mary Celeste rehearsal shipped one thumbnail, its silhouette, with no words at all.
        if not idea['text'] and text:
            idea['lent'] = text
    return kept


def _key_word(text: str) -> str:
    """The word of a fear text set in the accent: its figure, else its longest word ('' without words)."""
    words = str(text or '').split()
    return next((word for word in words if re.search(r'\d', word)), '') or (max(words, key=len) if words else '')


def fear_thumbnail_text(plan: dict, chapters: list[dict] | None) -> str:
    """The plan's thumbnail_text as fear words, or '' when it is a famous name or a claim the story does not
    back (fearcheck.claim_flags). Never raises."""
    text = fear_words(plan.get('thumbnail_text')) if isinstance(plan, dict) else ''
    try:
        script = ' '.join(_chapter_text(plan, chapters or [], index) for index in range(len(chapters or [])))
        about = f"{plan.get('keyword') or ''} | {plan.get('title') or ''}"
        if text and (famous(text, script, about) or fearcheck.claim_flags('', [text], script, plan)):
            text = ''
    except Exception:
        text = ''
    return text


# ----- measuring pictures --------------------------------------------------------------------------------

def _grey(image: Image.Image, width: int = 480) -> np.ndarray:
    """A small grey copy: everything measured about a picture is measured on one of these."""
    height = max(2, round(image.height * width / image.width))
    return cv2.resize(np.asarray(image.convert('L')), (width, height), interpolation=cv2.INTER_AREA)


def sharpness(image: Image.Image, box: tuple | None = None) -> float:
    """How crisp a picture (or the box x0, y0, x1, y1 of it) is: the variance of its edges at 480 px wide."""
    grey = _grey(image)
    if box is not None:
        scale = grey.shape[1] / image.width
        x0, y0, x1, y1 = (round(value * scale) for value in box)
        grey = grey[max(0, y0):max(y0 + 2, y1), max(0, x0):max(x0 + 2, x1)]
    return float(cv2.Laplacian(grey, cv2.CV_64F).var()) if grey.size else 0.0


def colourfulness(image: Image.Image) -> float:
    """Hasler and Suesstrunk's measure: about 0 for grey, 60 and more for a vivid picture."""
    pixels = np.asarray(image.convert('RGB').resize((160, 90)), np.float32)
    red_green = pixels[..., 0] - pixels[..., 1]
    yellow_blue = (pixels[..., 0] + pixels[..., 1]) / 2 - pixels[..., 2]
    return float(math.hypot(red_green.std(), yellow_blue.std()) + 0.3 * math.hypot(red_green.mean(), yellow_blue.mean()))


def prescore(image: Image.Image) -> float:
    """How promising a picture is before anything is drawn on it, 0 to 1: well exposed, sharp and colourful."""
    mean = float(_grey(image, 160).mean())
    exposure = 1.0 if 70 <= mean <= 185 else 0.6 if 45 <= mean <= 215 else 0.25  # longedit.frame_score's rule.
    return exposure * (0.6 * min(1.0, sharpness(image) / 500) + 0.4 * min(1.0, colourfulness(image) / 80))


def _faces_of(source: Source) -> list[tuple]:
    """The faces in a picture or frame (never looked for in the host's own pictures or a plain background)."""
    if 'faces' not in source.seen:
        source.seen['faces'] = faces(_bgr(source.image)) if source.kind in ('frame', 'gallery', 'paint', 'archive') else []
    return source.seen['faces']


def interest(source: Source) -> np.ndarray:
    """Where a picture's detail is: a small map that adds up to 1. A face weighs as much as all the rest."""
    if 'interest' not in source.seen:
        grey = cv2.GaussianBlur(_grey(source.image, 240), (0, 0), 1.0)
        detail = cv2.GaussianBlur(np.abs(cv2.Laplacian(grey, cv2.CV_32F)), (0, 0), 3.0).astype(np.float64) ** 2
        total = float(detail.sum())
        detail = detail / total if total > 1e-9 else np.full(detail.shape, 1.0 / detail.size)
        scale = detail.shape[1] / source.image.width
        for x, y, wide, tall, _ in _faces_of(source)[:3]:
            x0, y0, x1, y1 = (max(0, round(value * scale)) for value in (x, y, x + wide, y + tall))
            if x1 > x0 and y1 > y0:
                detail[y0:y1, x0:x1] += 1.0 / ((y1 - y0) * (x1 - x0))
        source.seen['interest'] = detail / detail.sum()
    return source.seen['interest']


def evenness(source: Source) -> float:
    """How evenly a picture's detail is spread over it, 0 to 1: 1 when every part of a 6x6 grid holds as much
    as every other (no subject), lower the more one part stands out."""
    if 'even' not in source.seen:
        grid = interest(source)
        rows, columns = (np.linspace(0, side, 7).astype(int)[:-1] for side in grid.shape)
        cells = np.add.reduceat(np.add.reduceat(grid, rows, axis=0), columns, axis=1).ravel()
        cells = cells[cells > 0] / cells.sum()
        source.seen['even'] = float(-(cells * np.log(cells)).sum() / math.log(36)) if cells.size else 1.0
    return source.seen['even']


def salient(image: Image.Image) -> tuple[float, float, tuple | None]:
    """Where the eye goes: the centre of the picture's detail, as shares of its width and height, and the box
    around most of that detail (x0, y0, x1, y1 as shares) when it is compact enough to be one subject."""
    grey = cv2.GaussianBlur(_grey(image), (0, 0), 1.2)
    detail = np.abs(cv2.Laplacian(grey, cv2.CV_32F))
    detail = cv2.GaussianBlur(detail, (0, 0), 6) ** 2
    total = float(detail.sum())
    if total <= 1e-6:
        return 0.5, 0.5, None
    height, width = detail.shape
    across, down = detail.sum(axis=0) / total, detail.sum(axis=1) / total
    x, y = float(across @ np.arange(width)) / width, float(down @ np.arange(height)) / height
    spread_x = math.sqrt(float(across @ (np.arange(width) / width - x) ** 2))
    spread_y = math.sqrt(float(down @ (np.arange(height) / height - y) ** 2))
    box = (max(0.0, x - 1.3 * spread_x), max(0.0, y - 1.3 * spread_y),
           min(1.0, x + 1.3 * spread_x), min(1.0, y + 1.3 * spread_y))
    return x, y, box if box[2] - box[0] <= 0.45 else None


def busy_left(image: Image.Image) -> bool:
    """True when the side the words go on has much more detail than the other: the words would fight it."""
    detail = np.abs(cv2.Laplacian(_grey(image), cv2.CV_32F))
    middle = detail.shape[1] // 2
    return float(detail[:, :middle].mean()) >= 1.4 * float(detail[:, middle:].mean()) + 0.2


_detector, _detector_lock = None, threading.Lock()


def _finder() -> bool:
    """True when the face finder (YuNet) is installed."""
    return YUNET.is_file() and hasattr(cv2, 'FaceDetectorYN')


def faces(image_bgr: np.ndarray, threshold: float = 0.6) -> list[tuple]:
    """Faces in a picture as (x, y, width, height, score), best first. Empty when YuNet is not installed."""
    global _detector
    if not _finder():
        return []
    height, width = image_bgr.shape[:2]
    scale = min(1.0, 640 / max(width, height))
    small = cv2.resize(image_bgr, (max(2, round(width * scale)), max(2, round(height * scale))), interpolation=cv2.INTER_AREA)
    try:
        with _detector_lock:
            if _detector is None:
                _detector = cv2.FaceDetectorYN.create(str(YUNET), '', (320, 320), 0.3)
            _detector.setInputSize((small.shape[1], small.shape[0]))
            _, found = _detector.detect(small)
    except cv2.error:
        log.exception('The face finder failed')
        return []
    rows = [(float(row[0]) / scale, float(row[1]) / scale, float(row[2]) / scale, float(row[3]) / scale, float(row[-1]))
            for row in (found if found is not None else []) if float(row[-1]) >= threshold]
    return sorted(rows, key=lambda row: -row[4])


def _bgr(image: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(image.convert('RGB'))[..., ::-1])


# ----- where the pictures come from ----------------------------------------------------------------------

def _grab(path: str, at: float, shape: str) -> Image.Image | None:
    """One frame of a clip, read by FFmpeg. shape is the scale filter and gives the frame's width first."""
    width = int(re.search(r'\d+', shape).group())
    try:
        done = subprocess.run(
            [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-ss', f'{max(0.0, at):.2f}',
             '-i', str(path), '-frames:v', '1', '-vf', shape, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
            capture_output=True, timeout=30, check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None
    height = len(done.stdout) // (width * 3)
    if height < 2 or len(done.stdout) != width * height * 3:
        return None
    return Image.frombytes('RGB', (width, height), done.stdout)


def _length(clip: dict) -> float:
    length = clip.get('duration')
    if isinstance(length, (int, float)) and length > 0:
        return float(length)
    try:
        from render import probe
        return float(probe(Path(clip['file']))['format']['duration'])
    except Exception:
        return 0.0


def frames_from_clips(clips: list[dict], *, cover: dict | None = None, per_clip: int = 3, limit: int = 16,
                      workers: int = 4, keep: int = 8) -> list[Source]:
    """Still frames of the footage a video showed, the best looking first: the thumbnails of the footage look.

    The director's cover clip comes first. Each clip gives frames at 20, 50 and 80% of its length; with more
    clips than the limit allows, clips spread over the whole video give their middle frame instead.
    """
    ordered, seen = [], set()
    for clip in [cover, *(clips or [])]:
        if isinstance(clip, dict) and clip.get('file') and clip['file'] not in seen:
            seen.add(clip['file'])
            ordered.append(clip)
    jobs = []
    if len(ordered) * per_clip > limit:
        head, rest = ordered[:1], ordered[1:]
        room = max(0, limit - per_clip)
        step = max(1.0, len(rest) / max(1, room))
        spread = [rest[int(number * step)] for number in range(min(room, len(rest)))]
        plan = [(clip, (0.2, 0.5, 0.8)[:per_clip]) for clip in head] + [(clip, (0.5,)) for clip in spread]
    else:
        plan = [(clip, (0.2, 0.5, 0.8)[:per_clip]) for clip in ordered]
    for clip, shares in plan:
        length = _length(clip)
        jobs += [(clip, round(length * share, 2)) for share in (shares if length > 0 else shares[:1])]
    jobs = jobs[:limit]
    if not jobs:
        return []
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix='thumb-frame') as pool:
        pictures = list(pool.map(lambda job: _grab(job[0]['file'], job[1], f'scale={SIZE[0]}:-2'), jobs))
    found = []
    for (clip, at), picture in zip(jobs, pictures):
        if picture is not None and picture.height >= 360:
            found.append(Source(picture, 'frame', chapter=int(clip.get('chapter') or 0), at=at, clip_id=str(clip.get('id', '')),
                                pre=prescore(picture)))
    found.sort(key=lambda source: -source.pre)
    return found[:keep]


# Owner rule 11 (2026-12-21): a thumbnail may be built on a real archive picture, when its licence allows changing
# it (autopilot.thumbnail_reals already left out every person, every picture the archive's safety gate blocked and
# every licence that restricts thumbnails). A document or a newspaper page makes a good clue thumbnail.
PAGE_KINDS = ('document', 'newspaper')


def real_sources(real=(), genre: str = 'explainer', limit: int = 6, people: bool = False) -> list[Source]:
    """The real archive pictures a thumbnail may be built on (records with 'file' or 'path', 'kind', 'licence'),
    as Sources of kind 'archive'. In a fear video a picture in which a face is found is left out too: never a real
    face beside horror words. people gives those instead, and only those, that show the story's own people
    (people_sources)."""
    found = []
    for record in list(real or ())[:limit]:
        if not isinstance(record, dict) or bool(record.get('is_person') or record.get('victim')) != people:
            continue
        try:
            with Image.open(record.get('file') or record['path']) as picture:
                picture = picture.convert('RGB')
                picture.thumbnail((SIZE[0], SIZE[0]), Image.LANCZOS)
        except (OSError, ValueError, KeyError):
            continue
        source = Source(picture, 'archive', chapter=int(record.get('chapter') or 0), clip_id=str(record.get('key') or ''),
                        pre=prescore(picture), record=record)
        if genre == 'fear' and not people and _finder() and _faces_of(source):
            continue
        found.append(source)
    return found


# The nine men of the Lady Be Good in front of their plane were in the video, and its thumbnail was a dark smudge over clouds
# (29 December 2026). What makes a stranger stop is somebody's face.
PEOPLE_SIDE = (0.44, 0.985)    # Where on a thumbnail the people stand, as shares of its width: the words have the rest.
PEOPLE_ENLARGED = 2.6          # A photo is not blown up further than this for the 1920 px wide thumbnail.
PEOPLE_TALL = 0.055            # The usual face must be this share of the thumbnail's height, or nobody is recognised as one.
PEOPLE_LEFT = 0.2              # At most this share of the faces may stand on the words' side or be cut.
PEOPLE_BONUS = 0.35
PEOPLE_CLEAR = 0.16            # At this share of the height a face looks at you from a phone; nine men of a crew at 0.07 are nine dots, and led (30 December 2026).
PEOPLE_BEHIND = 92.0           # How light the lightest part of what is behind the words may be, of 255.
ACCUSES = re.compile(r"\b(?:kill\w*|murder\w*|monsters?|evil|guilty|liars?|lied|psycho\w*|maniacs?|butcher\w*|slayer|devil\w*|demons?|did it|"
                     r"dead|death|corpses?|bod(?:y|ies)|blood\w*)\b", re.I)   # Never beside a real person's face.


def without_paper(photo: Image.Image, most: float = 0.09) -> Image.Image:
    """A scanned print without the pale paper (or the black) around it: at each side, up to `most` of it, everything out to the last
    even, very light or very dark strip goes, and a little more, for the print's own soft edge."""
    grey = _grey(photo, 400)
    cuts = []
    for lines in (grey.T, grey, grey.T[::-1], grey[::-1]):   # left, top, right, bottom
        inner = lines[:, round(0.06 * lines.shape[1]):round(0.94 * lines.shape[1])]
        room = max(1, round(most * len(lines)))
        even = [at for at in range(room) if inner[at].std() < 22 and (inner[at].mean() > 188 or inner[at].mean() < 16)]
        cuts.append((even[-1] + 1) / len(lines) + 0.012 if even else 0.0)
    left, top, right, bottom = cuts
    return photo.crop((round(left * photo.width), round(top * photo.height), round((1 - right) * photo.width), round((1 - bottom) * photo.height)))


def people_sources(real=(), limit: int = 40, behind: Image.Image | None = None) -> list[Source]:
    """The photos of a story's own people, each set for a thumbnail: they stand on its right, whole, and where the photo ends on
    the left it fades into the dark behind the words, where behind (a photo of the story's place or machine) is just seen.
    The biggest faces first. [] without the face finder."""
    if not _finder():
        return []
    ready = []
    width, height = SIZE
    for source in real_sources(real, 'fear', limit, people=True):
        source = replace(source, image=without_paper(source.image), seen={})
        photo, seen = source.image, _faces_of(source)
        if not seen or (source.record or {}).get('kind') in PAGE_KINDS:
            continue
        few = 1.5 if len(seen) <= 2 else 1.0
        x0, x1 = min(x - 0.8 * w for x, _, w, _, _ in seen), max(x + 1.8 * w for x, _, w, _, _ in seen)
        y0, y1 = min(y - 0.9 * h for _, y, _, h, _ in seen), max(y + h + 1.3 * few * h for _, y, _, h, _ in seen)
        room = (PEOPLE_SIDE[1] - PEOPLE_SIDE[0]) * width
        scale = max(height / photo.height, min(room / (x1 - x0), 0.97 * height / (y1 - y0), PEOPLE_ENLARGED))
        if scale > PEOPLE_ENLARGED:
            continue
        big = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.LANCZOS)
        left = round((PEOPLE_SIDE[0] + PEOPLE_SIDE[1]) / 2 * width - (x0 + x1) / 2 * scale)
        left = max(left, width - big.width)   # The photo reaches the right edge; what is missing is on the words' side.
        top = min(0, max(height - big.height, round(0.5 * height - (y0 + y1) / 2 * scale)))
        side = np.asarray(big.crop((0, 0, max(2, big.width // 12), big.height)), np.float32).reshape(-1, 3).mean(axis=0)
        plate = Image.new('RGB', SIZE, tuple(int(value) for value in 0.6 * np.float32(GRAD) + 0.4 * side * 0.22))
        if behind is not None and left > 0 and len(seen) <= 2:
            back = np.asarray(ImageOps.fit(behind.convert('L'), SIZE, Image.LANCZOS).filter(ImageFilter.GaussianBlur(2)), np.float32)
            back = np.clip((back - np.percentile(back, 2)) / max(20.0, float(np.percentile(back, 98) - np.percentile(back, 2))), 0, 1)
            tint = np.float32(side) / max(1.0, float(side.max()))   # The colour of the print, so the two are one picture.
            plate = Image.fromarray((back[..., None] * PEOPLE_BEHIND * (0.5 + 0.5 * tint) + np.float32(GRAD) * 0.5).clip(0, 255).astype(np.uint8))
        mask = Image.new('L', big.size, 255)
        if left > 0:   # It ends on the words' side: from nothing there to the whole photo before the first face.
            soft = round(max(2, min(0.42 * big.width, (min(x for x, *_ in seen) - 0.15 * seen[0][2]) * scale)))
            rise = np.linspace(0.0, 1.0, soft) ** 1.5
            mask.paste(Image.fromarray(np.tile((255 * rise * rise * (3 - 2 * rise)).astype(np.uint8), (big.height, 1))), (0, 0))
        plate.paste(big, (left, top), mask)
        there = [(x * scale + left, y * scale + top, w * scale, h * scale, sure) for x, y, w, h, sure in seen]
        lost = sum(x < (PEOPLE_SIDE[0] - 0.02) * width or x + w > width or y < 0 or y + h > height for x, y, w, h, _ in there)
        tall = float(np.median([h for *_, h, _ in there])) / height
        if lost > PEOPLE_LEFT * len(there) or tall < PEOPLE_TALL:
            continue
        ready.append((tall, replace(source, image=plate, pre=prescore(plate), seen={'faces': there, 'framed': True, 'people': True, 'tall': round(tall, 4)})))
    return [source for _, source in sorted(ready, key=lambda row: -row[0])]


STORY_REALS = 60      # A told story is made of real photos: every one of them may be its thumbnail, not only the first six.
STORY_CUTS = 5        # Two of them are drawn first, the others when those fail a check.
SOMEBODY = re.compile(r"\b(?:\w*m[ae]n|\w*wom[ae]n|person|people|figures?|silhouettes?|soldiers?|sailors?|keepers?|hikers?|climbers?|crew|pilots?|gunners?|officers?|captain)\b(?!['\u2019])", re.I)
# Empty boots painted on somebody's legs, 12 pictures looked at: legs at most 0.2 under the empty boots there, 3.7 and more under in the good ones.
EMPTY_SHOES = re.compile(r'\b(?:boots?|shoes?|sandals?|slippers?)\b', re.I)
LEGS, SHOES, LEGS_NEAR = 'a photo of the legs of a person wearing boots', 'a photo of empty boots standing on the ground', 2.0
THING_MISSED = -8.0   # A real photo that looks this unlike an idea's scene does not show it: "TOES POINTING NORTH" stood over bombers above clouds.
STORY_LOOKED = 10     # Of those that suit an idea best, so many are compared by how the picture is built (composed).
SOFT_WIDTH = 900      # A cut-out narrower than this is soft over a whole thumbnail.
FREE = (0.44, 0.03, 0.99, 0.97)  # The part of a thumbnail the words leave free: what it is of must be seen whole in there.
PART_ROOM = 1.0
WORDS_SIDE = (0.02, 0.05, 0.48, 0.95)
FRAMES = (1.0, 1.25, 1.6, 2.1)   # How close a story's photo is cut.
A_NOTICE = 'a photo of a sign with text on it'
NIGHT_SAID = re.compile(r'\b(?:(?:mid)?night|moonlight|moonlit|dark(?:ness)?|a\.?m\.?)\b', re.I)


def cut_outs(source: Source) -> list[tuple[float, float, float, float]]:
    """The cuts of a photo a thumbnail could be, as (left, top, width, height) in its own pixels."""
    wide, high = source.image.size
    base = min(wide, high * SIZE[0] / SIZE[1])
    out = []
    for zoom in FRAMES:
        w, h = base / zoom, base / zoom * SIZE[1] / SIZE[0]
        if w < 420:
            break
        for left in np.linspace(0, wide - w, 1 if wide - w < 0.04 * wide else 4 if zoom > 1 else 3):
            for top in np.linspace(0, high - h, 1 if high - h < 0.04 * high else 3):
                out.append((float(left), float(top), w, h))
    return out


def cut_off(source: Source, box: tuple) -> float:
    """How much of what is in a cut of a photo runs out over its edges, 0 for a picture as busy there as everywhere: a plane whose lower half
    is outside has most of its detail in the last strip."""
    grid = interest(source)
    rows, columns = grid.shape
    left, top, w, h = (value * side / full for value, side, full in zip(box, (columns, rows) * 2, source.image.size * 2))
    seen = grid[round(top):max(round(top) + 8, round(top + h)), round(left):max(round(left) + 8, round(left + w))]
    high, wide = max(1, round(0.06 * seen.shape[0])), max(1, round(0.045 * seen.shape[1]))
    ring = 1.0 - seen[high:-high, wide:-wide].size / seen.size
    return max(0.0, 1.0 - float(seen[high:-high, wide:-wide].sum()) / (float(seen.sum()) or 1.0) - ring)


def by_night(source: Source, idea: dict) -> Source:
    """The photo as it looks at night when the thumbnail's own words are of the night: "12 PAST MIDNIGHT" stood over a sunny field."""
    said = f"{idea.get('text') or ''} {idea.get('lent') or ''}"
    if source.kind != 'archive' or (source.record or {}).get('kind') in PAGE_KINDS or not NIGHT_SAID.search(said) or float(_grey(source.image).mean()) < 55:
        return source
    from youtuber.scene_look import moonlit
    dark = Image.fromarray(np.ascontiguousarray(moonlit(_bgr(source.image))[..., ::-1]))
    return replace(source, image=dark, pre=prescore(dark), seen={key: value for key, value in source.seen.items() if key in ('faces', 'framed', 'behind')})


def story_subject(chapters: list[dict], real=()) -> str:
    """What a told story is about, as something one can see: the lost machine's type when its photos carry one ("B-24 Liberator"), else the
    thing most of its pictures are of ("sailing ship"). Its title says "Lady Be Good", and a photo of a lady was looked for."""
    types = [str(record.get('type')) for record in real or () if isinstance(record, dict) and record.get('type')]
    if types:
        name = max(set(types), key=types.count)
        short = re.sub(r'^(?:Consolidated|Boeing|Douglas|Lockheed|North American|Avro) ', '', name)
        return f'{short} flying' if re.search(r'\b[A-Z]{1,3}-\d', name) else name
    count: dict[str, float] = {}
    for chapter in chapters or ():
        for part in chapter.get('segments') or ():
            for picture in part.get('pictures') or ():
                for place, kind in enumerate(kinds.kinds_in(str(picture))[:2]):
                    count[kind] = count.get(kind, 0.0) + 1.0 - 0.5 * place
    return max(count, key=count.get) if count and max(count.values()) >= 2 else ''


# "80 MILES ON", a walk through the Sahara, stood over a wet beach at dusk. Asked straight out the picture model never took one for the other
# (45 photos, 29 December 2026: the right place at least 4 above the wrong one).
PLACES = (('desert', re.compile(r'\b(?:deserts?|dunes?|sand seas?|sahara)\b', re.I), 'a photo of a sandy desert'),
          ('sea', re.compile(r'\b(?:sea|ocean|waves|shore|beach|coast|harbou?r)\b', re.I), 'a photo of the sea or a wet beach'),
          ('snow', re.compile(r'\b(?:snow\w*|ice|glacier|arctic|antarctic)\b', re.I), 'a photo of a snowy landscape'),
          ('forest', re.compile(r'\b(?:forest|woods|jungle)\b', re.I), 'a photo of a forest'),
          ('town', re.compile(r'\b(?:street|town|city|village)\b', re.I), 'a photo of a town street'))
PLACE_SEEN, PLACE_AHEAD = -9.5, 2.0


def elsewhere(sources: list[Source], idea: dict, matcher) -> set[int]:
    """The ids of the pictures that plainly show another kind of place than the idea's scene names. None when it names none."""
    text = str(idea.get('scene') or '')
    own = next((number for number, (_, words, _) in enumerate(PLACES) if words.search(text)), None)
    if own is None or matcher is None or not sources:
        return set()
    try:
        table = _logits(sources, [label for _, _, label in PLACES], matcher)
    except Exception:  # noqa: BLE001 - unchecked: the other rules still choose
        log.warning('The place of the thumbnail pictures could not be checked', exc_info=True)
        return set()
    others = np.delete(table, own, axis=1).max(axis=1)
    return {id(source) for source, mine, other in zip(sources, table[:, own], others) if other >= PLACE_SEEN and other - mine >= PLACE_AHEAD}


def story_reals(reals: list[Source], ideas: list[dict], matcher, subject: str) -> list[list[Source]]:
    """For each idea of a told story its two best real photos, already cut, no photo first for two ideas. The picture model is asked what is
    seen in the part of every cut the words leave free: by its detail alone a bomber cut in half at three edges went before a whole one,
    and a museum's notice before both."""
    pool = [source for source in reals if (source.record or {}).get('kind') not in PAGE_KINDS]
    if matcher is None or not pool:
        return [[by_night(source, idea) for source in _ranked(pool, idea, None, turn)[0][:2]] for turn, idea in enumerate(ideas)]
    asked = [_wanted(idea) for idea in ideas] + [A_NOTICE] + ([f'a photo of {subject}'] if subject else [])
    whole = _logits(pool, asked, matcher)
    about = whole[:, -1] if subject else np.zeros(len(pool))
    keep = sorted({int(row) for turn in range(len(ideas)) for row in np.argsort(-(whole[:, turn] + 0.5 * about))[:STORY_LOOKED]})
    cuts = [(row, box) for row in keep for box in cut_outs(pool[row])]

    def seen(side: tuple, texts: list[str]) -> np.ndarray:
        parts = []
        for row, (left, top, w, h) in cuts:
            part = pool[row].image.crop((round(left + side[0] * w), round(top + side[1] * h), round(left + side[2] * w), round(top + side[3] * h)))
            part.thumbnail((448, 448), Image.BILINEAR)
            parts.append(Source(part, 'archive'))
        return _logits(parts, texts, matcher)

    table = seen(FREE, asked)
    under = np.maximum(0.0, seen(WORDS_SIDE, asked[-1:])[:, 0] + 8.0) if subject else 0.0   # Its nose and wing were behind the words.
    soft = np.array([0.8 * max(0.0, 1.0 - w / SOFT_WIDTH) * 4 for _, (_, _, w, _) in cuts])
    notice = np.maximum(0.0, np.maximum(table[:, len(ideas)], [whole[row, len(ideas)] for row, _ in cuts]) + 7.0)   # Its words fight with the thumbnail's.
    edges = np.array([14.0 * cut_off(pool[row], box) for row, box in cuts])
    if subject:   # Its belly alone is a plane to the picture model too: asked straight out, it knows a part from the whole.
        parts = seen((0.0, 0.0, 1.0, 1.0), [f'a photo of a whole {subject}, seen from a distance', f'a close-up photo of a part of a {subject}'])
        edges = edges + np.maximum(0.0, parts[:, 1] - parts[:, 0] + PART_ROOM)
    out, first = [], set()
    for turn, idea in enumerate(ideas):
        worth = table[:, turn] + (table[:, -1] if subject else 0.0) - 0.6 * under - soft - notice - edges
        best: dict[int, int] = {}
        for at in np.argsort(-worth, kind='stable'):
            best.setdefault(cuts[at][0], int(at))
        order = sorted(best.values(), key=lambda at: -(worth[at] - (3.0 if cuts[at][0] in first else 0.0)))[:STORY_CUTS]
        first.update(cuts[at][0] for at in order[:1])
        rows = []
        if idea.get('scene'):   # What the words name is seen, painted when there is no photo of it. In a real photo that may be used here nobody is seen.
            order = [at for at in order if whole[cuts[at][0], turn] >= THING_MISSED and not SOMEBODY.search(_wanted(idea))]
            away = elsewhere([pool[cuts[at][0]] for at in order], idea, matcher)
            order = [at for at in order if id(pool[cuts[at][0]]) not in away]
        for at in order:
            row, (left, top, w, h) = cuts[at]
            log.debug('thumbnail cut for %r: %s %s worth %.1f edges %.1f', idea.get('text'), pool[row].clip_id[:40], tuple(map(round, cuts[at][1])), worth[at], edges[at])
            image = pool[row].image.crop((round(left), round(top), round(left + w), round(top + h)))
            behind = float(worth[order[0]] - worth[at]) if at in best.values() else 0.0
            rows.append(by_night(replace(pool[row], image=image, pre=prescore(image), seen={'faces': [], 'framed': True, 'behind': max(0.0, behind)}), idea))
        out.append(rows)
    return out


def page_first(pictures: list[Source], pool: list[Source]) -> list[Source]:
    """A clue's pictures with the best real document or newspaper page of pool first, when it has one."""
    pages = [source for source in pool if source.kind == 'archive' and (source.record or {}).get('kind') in PAGE_KINDS]
    if not pages or any(source in pages for source in pictures):
        return pictures
    return [max(pages, key=lambda source: source.pre)] + pictures[:1]


def gallery(work: Path, wanted=(), limit: int = 24) -> list[Source]:
    """The pictures painted for the video's sentences (work/picture{chapter}-{n}.png), with their chapter.

    A long video has a hundred of them, so at most limit are read: those of the wanted chapters first, the
    rest spread over the video.
    """
    files = []
    for path in Path(work).glob('picture*-*.png'):
        match = PICTURE.search(path.name)
        if match:
            files.append((int(match.group(1)), int(match.group(2)), path))
    files.sort()
    if len(files) > limit:
        first = [row for row in files if row[0] in set(wanted)]
        rest = [row for row in files if row[0] not in set(wanted)]
        chosen = []
        for rows, room in ((first, limit), (rest, max(0, limit - len(first)))):
            step = max(1.0, len(rows) / max(1, room))
            chosen += [rows[int(number * step)] for number in range(min(room, len(rows)))]
        files = sorted(chosen[:limit])
    found = []
    for chapter, _, path in files:
        try:
            with Image.open(path) as picture:
                picture = picture.convert('RGB')
        except (OSError, ValueError):
            continue
        found.append(Source(picture, 'gallery', chapter=chapter, clip_id=path.name, ai=True, pre=prescore(picture)))
    return found


def _host_face(picture: Image.Image, strict: bool = False) -> tuple | None:
    """The host's face in one of his pictures. strict gives None when the face finder is there and sees none."""
    if YUNET.is_file():
        found = faces(_bgr(picture), 0.85 if strict else 0.6)
        if found:
            return found[0][:4]
        if strict:
            return None
    x, y, width, height = HOST_FACE
    return (x * picture.width, y * picture.height, width * picture.width, height * picture.height)


def host_sources(folder: Path | None = None, limit: int = 3) -> list[Source]:
    """The host's photograph, then the sharpest middle frames of his clips. Empty when he is not installed."""
    clips = Path(presenter.HOST_CLIPS if folder is None else Path(folder) / 'clips')
    folder = Path(presenter.HOST if folder is None else folder)
    found, frames = [], []
    try:
        with Image.open(folder / 'master.png') as picture:
            picture = picture.convert('RGB')
        found.append(Source(picture, 'host', clip_id='master.png', ai=True, pre=sharpness(picture),
                            face_box=_host_face(picture)))
    except (OSError, ValueError):
        pass
    if len(found) >= limit:
        return found

    def resting(name: str) -> bool:  # A resting clip's middle frame often catches him with his eyes shut.
        return any(word in name for word in ('idle', 'breathe', 'rest'))

    for path in sorted(clips.glob('*.mp4'), key=lambda path: (resting(path.name), path.name))[:3]:
        video = cv2.VideoCapture(str(path))
        try:
            video.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) // 2))
            good, frame = video.read()
        finally:
            video.release()
        if not good or frame is None or frame.shape[1] < 640:
            continue  # Too small to fill a thumbnail.
        picture = Image.fromarray(np.ascontiguousarray(frame[..., ::-1]))
        box = _host_face(picture, strict=True)
        if box is not None:
            frames.append(Source(picture, 'host', clip_id=path.name, ai=True, pre=sharpness(picture), face_box=box))
    frames.sort(key=lambda source: (resting(source.clip_id), -source.pre))
    return (found + frames)[:limit]


def repaint_prompt(scene: str, subject: str = '') -> str:
    """The second try at a scene whose first pictures showed something else.

    With the title's subject, its thing as the subject's alone ("Napoleon's bicorne military hat"): the
    painter knows what belongs to a famous name better than what a rare word means, and the rest of the scene
    pulls it back to the common thing. Measured with imagegen.Painter for the scene that came out as flat caps:
    "Napoleon's bicorne military hat" passed the check 4 times in 4 (-1.0 to 2.9, three of them a bicorne by
    eye); the same followed by the whole scene 0 in 2, followed by "on a dark wooden table" 0 in 4. The look
    (THUMB_LOOK) still brings the light, the dark background and the empty left. Without a subject, the thing
    is said first and the scene follows."""
    thing = scene_thing(scene).removeprefix('a photo of a ')
    if not thing:
        return scene
    return f"{subject}'s {thing}" if subject else f'{thing}, {scene}'


def _fear_repaint(idea: dict) -> str:
    """The second try at a fear scene: its thing said first (repaint_prompt without a subject), then the scene;
    a small thing is said small once more (SMALL_CUE)."""
    thing = str(idea.get('thing') or '').removeprefix(FEAR_ASK).removeprefix('a photo of a ')
    size = size_of(thing)
    cue = f', {SMALL_CUE}' if size and SIZES[size] == 'large' else ''
    if thing and _empty_scene(idea):
        thing = f'empty {thing}'  # Said first, the thing alone ("rowing boat") brings its rower back.
    return f"{thing}, {idea['scene']}{cue}" if thing else idea['scene'] + cue


def _empty_scene(idea: dict) -> bool:
    """Does a fear idea's scene say its place or thing is empty (EMPTY: "an empty boat", "nobody aboard"), or the
    story say its thing was (fear_ideas_for: 'empty', empty_things)? Only a fear idea carries a 'thing'
    (fear_ideas): an explainer's ideas are never asked."""
    if 'thing' not in idea:
        return False
    return bool(idea.get('empty')) or bool(EMPTY.search(LAYOUT_EMPTY.sub(' ', str(idea.get('scene') or ''))))


def empty_things(text: str) -> set[str]:
    """The word stems of what a story says was empty, abandoned or had nobody in it: the words within EMPTY_NEAR
    of an EMPTY word in the same sentence ("Sharavin found the tent empty" -> {'tent', 'found', 'sharavin'}).
    Read against a thumbnail idea's own thing words only, so the verbs and names around it match nothing."""
    found: set[str] = set()
    for sentence in re.split(r'(?<=[.!?])\s+', LAYOUT_EMPTY.sub(' ', str(text or ''))):
        for hit in EMPTY.finditer(sentence):
            before = WORD.findall(sentence[:hit.start()].lower())[-EMPTY_NEAR:]
            after = WORD.findall(sentence[hit.end():].lower())[:EMPTY_NEAR]
            found |= {_stem(word) for word in before + after if word not in STOP and len(word) > 2}
    return found


def empty_subject(idea: dict, said: set[str]) -> str:
    """The word of a fear idea's thing that the story says was empty ('tent'), or ''. said: empty_things."""
    thing = str(idea.get('thing') or '').removeprefix(FEAR_ASK).removeprefix('a photo of a ')
    words = [word for word in WORD.findall(thing.lower()) if word not in STOP and len(word) > 2]
    head = head_of(thing).split()
    # The head noun first ("tent" in "canvas tent"), then the thing's other words from the last.
    for word in [*(head[-1:] if head else []), *reversed(words)]:
        if _stem(word) in said:
            return word
    return ''


def people_texts(idea: dict) -> tuple[str, str]:
    """What the checker is asked to tell an occupied thing from an empty one: ("a dark photo of a rowing boat
    with people in it", "a dark photo of an empty rowing boat"). A thing the story says was empty is asked by
    the word the story used ('tent'), not by a long painted phrase."""
    subject = str(idea.get('empty') or '') if isinstance(idea.get('empty'), str) else ''
    plain = subject or head_of(str(idea.get('thing') or '')).removeprefix(FEAR_ASK).removeprefix('a photo of a ').strip()
    plain = re.sub(r'^(?:empty|abandoned|deserted)\s+', '', plain)
    return f'{FEAR_ASK}{plain} with people in it', f"{FEAR_ASK.removesuffix('a ')}an empty {plain}"


def no_person_idea(idea: dict) -> bool:
    """Is a fear idea's picture an object or a place, so that a person in it is wrong (person_in)? Every recipe
    but a silhouette, unless its scene names a person or a figure (PERSON_WORDS; "no people" names nobody). The
    host's evidence is painted without him: he is put beside it."""
    return (idea.get('style') in ('clue', 'object', 'place', 'host_evidence')
            and not PERSON_WORDS.search(EMPTY.sub(' ', str(idea.get('scene') or ''))))


def _tiles(image: Image.Image) -> list[Image.Image]:
    """Overlapping crops of a picture (2 x 2 and 3 x 3): a small figure in a doorway fills a crop."""
    width, height = image.size
    crops = []
    for count in (2, 3):
        tile_w, tile_h = int(width / count * 1.3), int(height / count * 1.3)
        for column in range(count):
            for row in range(count):
                left = min(width - tile_w, max(0, int((column + 0.5) * width / count - tile_w / 2)))
                top = min(height - tile_h, max(0, int((row + 0.5) * height / count - tile_h / 2)))
                crops.append(image.crop((left, top, left + tile_w, top + tile_h)))
    return crops


def person_in(source: Source) -> bool:
    """Does a painted picture or a frame show a person's face, at full size or in a crop (_tiles: the face finder
    looks at 640 px, where a small figure has no face; a crop's face counts from PERSON_TILE_FACE)? False for the
    host, a real archive picture (real_sources left out the ones with people), a plain background, and without
    the face finder."""
    if source.kind not in ('paint', 'gallery', 'frame'):
        return False
    if 'person' not in source.seen:
        source.seen['person'] = bool(_faces_of(source)) or any(
            faces(_bgr(crop), PERSON_TILE_FACE) for crop in _tiles(source.image))
    return source.seen['person']


def _peopled(source: Source, idea: dict, matcher) -> bool:
    """Does a picture for a scene that says it is empty (_empty_scene) show people? A face says so; so does the
    clip checker when the thing with people in it fits the picture EMPTY_MARGIN better than the thing empty
    (people_texts). False for any other scene, for the host and a plain background, and when nothing can tell."""
    if not _empty_scene(idea) or source.kind not in ('paint', 'gallery', 'frame'):
        return False
    if _faces_of(source):
        return True
    if matcher is None or not idea.get('thing'):
        return False
    try:
        people, empty = _logits([source], list(people_texts(idea)), matcher)[0]
        if float(people) - float(empty) > EMPTY_MARGIN:
            return True
        if not idea.get('empty'):
            return False
        # A thing the story says was empty: each crop is asked too (a small figure in a doorway, EMPTY_TILE_MARGIN).
        table = np.asarray(matcher.logits(_tiles(source.image), list(people_texts(idea))), np.float64)
    except Exception:
        log.exception('The clip checker could not look for people in a picture of an empty scene')
        _free_memory()
        return False
    return float((table[:, 0] - table[:, 1]).max()) > EMPTY_TILE_MARGIN


def _paint(painter, jobs: list[tuple], stop, look: str = THUMB_LOOK, extra: str = THUMB_NEGATIVE_EXTRA) -> list:
    """jobs: (prompt, seed). The pictures painted, in order; fewer when stopped, none when the painter fails.
    extra is added to the painter's negative (THUMB_NEGATIVE_EXTRA)."""
    if stop is not None and stop.is_set():
        return []
    try:
        from imagegen import NEGATIVE, WIDE
        return list(painter.paint([prompt for prompt, _ in jobs], seeds=[seed for _, seed in jobs], size=WIDE,
                                  look=look, negative=NEGATIVE + extra, stop=stop))
    except Exception:
        log.exception('The thumbnail pictures could not be painted')
        _free_memory()
        return []


def _logits(sources: list[Source], texts: list[str], matcher) -> np.ndarray:
    """[sources x texts] logits of the clip checker for each picture as it is (not as graded), each asked only
    once (kept in source.seen). Raises when the checker fails."""
    texts = list(texts)
    todo = [source for source in sources if any(text not in source.seen.get('logits', {}) for text in texts)]
    if todo:
        table = np.asarray(matcher.logits([source.image for source in todo], texts), np.float64)
        for source, row in zip(todo, table):
            source.seen.setdefault('logits', {}).update(zip(texts, map(float, row)))
    return np.array([[source.seen['logits'][text] for text in texts] for source in sources], np.float64).reshape(len(sources), len(texts))


def _wanted(idea: dict) -> str:
    """What a picture for an idea is checked against: its scene's thing, else its words and payoff. A fear
    idea brings its thing (fear_thing: the scene without its era and region), and without one its words and
    payoff: its scene opens with the era and the region, which are no thing."""
    if 'thing' in idea and not idea.get('thing'):
        return f"{idea.get('text', '')} {idea.get('payoff', '')}"
    return idea.get('thing') or scene_thing(idea.get('scene', '')) or f"{idea.get('text', '')} {idea.get('payoff', '')}"


def _shows_scene(sources: list[Source], ideas: list[dict], matcher, subject: str = '') -> list[bool] | None:
    """For each painted picture: does it show its own idea's scene (SCENE_FIT)? None when the checker fails.
    With a subject, whether it shows that too is measured in the same go, for the scoring."""
    texts = list(dict.fromkeys(_wanted(ideas[source.owner]) for source in sources))
    texts += [f'a photo of {subject}'] if subject else []
    # A fear thing with a size ("a tiny torn scrap") must also fit better than the same thing at the opposite
    # size: a large sheet painted for a tiny scrap contradicts the story.
    opposites = {_wanted(ideas[source.owner]): opposites_of(ideas[source.owner].get('thing', ''))
                 for source in sources if opposites_of(ideas[source.owner].get('thing', ''))}
    texts += [text for text in dict.fromkeys(text for group in opposites.values() for text in group) if text not in texts]
    # A fear thing is also asked plainly (its head: "a logbook" for "a ship's logbook"), and against the video's
    # other things, for the close call (_close_call).
    fear_things = [idea.get('thing') for idea in ideas if idea.get('thing')]
    heads = {thing: head_of(thing) for thing in fear_things if head_of(thing) != thing}
    texts += [text for text in dict.fromkeys([*fear_things, *heads.values()]) if text not in texts]
    # Where a fear thing stands: on its own support, not on another thing of the scene (placement).
    places = {_wanted(ideas[source.owner]): placement(ideas[source.owner]) for source in sources
              if ideas[source.owner].get('thing')}
    texts += [text for text in dict.fromkeys(text for own, others in places.values() if own for text in (own, *others))
              if text not in texts]
    shod = {wanted for wanted in map(_wanted, (ideas[source.owner] for source in sources)) if EMPTY_SHOES.search(wanted) and not SOMEBODY.search(wanted)}
    texts += [text for text in (LEGS, SHOES) if shod and text not in texts]
    try:
        table = _logits(sources, texts, matcher)
    except Exception:
        log.exception('The clip checker could not check the painted pictures')
        _free_memory()
        return None
    fits = [float(table[row, texts.index(_wanted(ideas[source.owner]))]) for row, source in enumerate(sources)]
    shown = []
    for row, (source, fit) in enumerate(zip(sources, fits)):
        wanted = _wanted(ideas[source.owner])
        if fit < SCENE_FIT and ideas[source.owner].get('thing'):
            own = max(fit, float(table[row, texts.index(heads[wanted])]) if wanted in heads else -math.inf)
            others = [float(table[row, texts.index(thing)]) for thing in dict.fromkeys(fear_things) if thing != wanted]
            if _close_call(own, others):
                log.info('Painted picture %s shows "%s" by a close call (%.2f, the video\'s other things at most %.2f)',
                         source.clip_id, wanted, own, max(others))
                fit = SCENE_FIT
                source.seen['close_call'] = True
        if wanted in shod and float(table[row, texts.index(LEGS)]) > float(table[row, texts.index(SHOES)]) - LEGS_NEAR:
            log.info('Painted picture %s shows "%s" on somebody\'s legs', source.clip_id, wanted)
            fit = SCENE_FIT - 100
        size = size_of(ideas[source.owner].get('thing', '')) if ideas[source.owner].get('thing') else ''
        if fit >= SCENE_FIT and size and SIZES[size] == 'large' and lit_area(source.image) > SMALL_AREA:
            log.info('Painted picture %s shows "%s" too large: %.0f%% of it is lit', source.clip_id, wanted,
                     100 * lit_area(source.image))
            fit = -math.inf
            source.seen['size_miss'] = True
        own, others = places.get(wanted, ('', []))
        if fit >= SCENE_FIT and own and others:
            rival = max(others, key=lambda text: float(table[row, texts.index(text)]))
            if float(table[row, texts.index(rival)]) > float(table[row, texts.index(own)]) + PLACE_MARGIN:
                log.info('Painted picture %s shows "%s" in the wrong place: "%s" fits it better than "%s"',
                         source.clip_id, wanted, rival, own)
                fit = -math.inf
        if fit >= SCENE_FIT and _peopled(source, ideas[source.owner], matcher):
            log.info('Painted picture %s shows people where its scene is empty: "%s"', source.clip_id,
                     ideas[source.owner].get('scene'))
            fit = -math.inf
            source.seen['peopled'] = True
        if fit < SCENE_FIT:
            log.info('Painted picture %s does not show "%s" (%.2f < %.2f)', source.clip_id, wanted, fit, SCENE_FIT)
        elif wanted in opposites and max(float(table[row, texts.index(text)]) for text in opposites[wanted]) > fit:
            worse = max(opposites[wanted], key=lambda text: float(table[row, texts.index(text)]))
            log.info('Painted picture %s shows "%s" at the wrong size (%.2f for "%s")', source.clip_id, wanted,
                     float(table[row, texts.index(worse)]), worse)
            fit = -math.inf
            source.seen['size_miss'] = True
        shown.append(fit >= SCENE_FIT)
    return shown


def paint_sources(painter, ideas: list[dict], needs: list[int], *, stop=None, matcher=None, subject: str = '',
                  genre: str = 'explainer') -> list[Source]:
    """New pictures for the ideas numbered in needs, two each, at most four in all.

    With a matcher (fit.Matcher) every picture must show its idea's scene (scene_thing, SCENE_FIT): when
    neither of an idea's two does, it is painted once more (repaint_prompt, other seeds, up to four times)
    and checked again; the pictures that show it are returned best first;
    an idea still without a picture that shows its scene gets none, and is drawn on the video's own pictures
    or the host instead. Without a matcher nothing can be checked and the pictures are used as painted.
    painter is anything with paint() (imagegen.Painter, already loaded by the caller). Any problem, a set
    stop flag or a painter that cannot paint gives fewer pictures or none.

    For a fear video (genre 'fear') the pictures are painted in FEAR_THUMB_LOOK, the first round gives every
    idea one picture before any gets a second (each fear recipe needs its own evidence), and the repaint never
    lends a name: a name in a fear title is a real person's.
    """
    if not hasattr(painter, 'paint') or (stop is not None and stop.is_set()):
        return []
    fear = genre == 'fear'
    look = FEAR_THUMB_LOOK if fear else THUMB_LOOK
    wanted = [index for index in needs if 0 <= index < len(ideas) and ideas[index].get('scene')]
    if fear:
        jobs = [(index, seed) for seed in (0, 1) for index in wanted][:MAX_PAINTS]
    else:
        jobs = [(index, seed) for index in wanted for seed in (0, 1)][:MAX_PAINTS]
    if not jobs:
        return []
    made = []

    def add(rows: list[tuple], prompts: list[tuple], name: str) -> list[Source]:
        # A fear thing that bears words (WRITTEN: "a scrap with two printed words") is painted without "writing"
        # in the negative: the jobs go to the painter in their order, a run of the same negative at a time, so
        # one cut short by the time limit loses the last jobs, as before, and never a written thing first.
        flags = [bool(fear and WRITTEN.search(ideas[index]['scene'])) for index, _ in rows]
        pictures, start = [None] * len(rows), 0
        while start < len(rows):
            end = next((k for k in range(start, len(rows)) if flags[k] != flags[start]), len(rows))
            options = {'extra': THUMB_NEGATIVE_EXTRA.replace(', writing', '')} if flags[start] else {}
            done = _paint(painter, prompts[start:end], stop, look, **options)
            pictures[start:start + len(done)] = done
            if len(done) < end - start:
                break  # Stopped: nothing after it is painted either.
            start = end
        new = [Source(picture.convert('RGB'), 'paint', chapter=ideas[index]['chapter'], clip_id=f'{name}{len(made) + number + 1}',
                      ai=True, pre=prescore(picture), owner=index)
               for number, ((index, _), picture) in enumerate((row, picture) for row, picture in zip(rows, pictures)
                                                              if picture is not None)]
        made.extend(new)
        return new

    if fear:   # What people wore then: "a 1943 flight suit" came out as a soldier of today, with a helmet and a rucksack.
        from imagegen import period_dress
        ideas = [{**idea, 'scene': period_dress(idea['scene'], str(idea.get('era') or ''))} if idea.get('scene') else idea for idea in ideas]

    def scene(index: int) -> str:  # A small fear thing is said small twice: the painter makes it fill the frame.
        size = size_of(ideas[index].get('thing', '')) if fear else ''
        return f"{ideas[index]['scene']}, {SMALL_CUE}" if size and SIZES[size] == 'large' else ideas[index]['scene']

    first = add(jobs, [(scene(index), PAINT_SEED + 2 * needs.index(index) + seed) for index, seed in jobs], 'paint')
    if matcher is None or not first:
        return first
    shown = _shows_scene(first, ideas, matcher, subject)
    if shown is None:  # A checker that fails is the same as none.
        return first
    kept = [source for source, good in zip(first, shown) if good]
    # The repaint shares the round's MAX_PAINTS among the ideas still without a picture: one idea gets four
    # tries. A picture can show its scene and still be turned down by the checks (too dark, the subject under
    # the words), so more than two tries is what makes it likely to be drawn at all.
    missing = [index for index in dict.fromkeys(index for index, _ in jobs) if not any(source.owner == index for source in kept)]
    each = max(2, MAX_PAINTS // max(1, len(missing)))
    again = [(index, seed) for index in missing for seed in range(each)][:MAX_PAINTS]
    if not again:
        return sorted(kept, key=lambda source: -source.seen['logits'][_wanted(ideas[source.owner])])
    # A name is lent only to an object: a person painted "as Napoleon" would be a real person's likeness.
    second = add(again, [(_fear_repaint(ideas[index]) if fear else
                          repaint_prompt(ideas[index]['scene'], subject if ideas[index]['style'] == 'object' else ''),
                          REPAINT_SEED + 10 * wanted.index(index) + seed) for index, seed in again], 'repaint')
    shown = (_shows_scene(second, ideas, matcher, subject) or []) if second else []
    kept += [source for source, good in zip(second, shown) if good]
    kept.sort(key=lambda source: -source.seen['logits'][_wanted(ideas[source.owner])])  # An idea is drawn on its first two.
    for index in dict.fromkeys(index for index, _ in again):
        # A thing shown at the wrong size is still the story's thing: when every picture of it was too large (the
        # painter made the Somerton scrap a card or a page 9 times in 10 even when told "tiny", r6 and r7), the
        # smallest of them is kept as a last resort, marked so that it scores MISFIT lower. It still beats the
        # plain card or the host repeated, which left that video one thumbnail short (judged on r7).
        missed = [source for source in first + second if source.owner == index and source.seen.get('size_miss')]
        if missed and not any(source.owner == index for source in kept):
            smallest = min(missed, key=lambda source: lit_area(source.image))
            log.info('Painted picture %s shows "%s" larger than the story says: kept as a last resort',
                     smallest.clip_id, _wanted(ideas[index]))
            kept.append(smallest)
        if not any(source.owner == index for source in kept):
            log.warning('No painted picture showed "%s", even painted twice: the thumbnail uses the video\'s own '
                        'pictures instead', _wanted(ideas[index]))
    return kept


def subject_sources(work: Path, skip: list[Source], matcher, subject: str, most: int = SUBJECT_MOST) -> list[Source]:
    """Up to most of the video's pictures that show the title's subject (SUBJECT_FIT), best first, from those
    gallery() left out (skip): it reads only some chapters' pictures, and the one picture of Napoleon in a
    Napoleon video may be in another chapter. Empty without a matcher or a subject, or when the checker fails."""
    if matcher is None or not subject:
        return []
    asked, have, found = f'a photo of {subject}', {source.clip_id for source in skip}, []
    files = []
    for path in Path(work).glob('picture*-*.png'):
        match = PICTURE.search(path.name)
        if match and path.name not in have:
            files.append((int(match.group(1)), int(match.group(2)), path))
    try:
        for start in range(0, len(files), 16):
            batch = []
            for chapter, _, path in sorted(files)[start:start + 16]:
                try:
                    with Image.open(path) as picture:
                        batch.append(Source(picture.convert('RGB'), 'gallery', chapter=chapter, clip_id=path.name, ai=True))
                except (OSError, ValueError):
                    continue
            if batch:
                shows = _logits(batch, [asked], matcher)[:, 0]
                found += [(float(value), source) for value, source in zip(shows, batch) if value >= SUBJECT_FIT]
    except Exception:
        log.exception('The clip checker could not look for the title subject')
        _free_memory()
        return []
    chosen = [source for _, source in sorted(found, key=lambda row: -row[0])[:most]]
    for source in chosen:
        source.pre = prescore(source.image)
    return chosen


def _free_memory() -> None:
    """After an out-of-memory error, give the graphics card's spare memory back (only if torch is in use)."""
    torch = sys.modules.get('torch')
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def gradient_source(mood: str | None, size: tuple = SIZE) -> Source:
    """A plain coloured background in the mood's colours, for when there is no picture at all."""
    colours = [tuple(int(colour[index:index + 2], 16) for index in (2, 4, 6))
               for colour in PALETTES.get(mood, PALETTES['chill'])[0]]
    width, height = size[0] // 8, size[1] // 8
    across, down = np.meshgrid(np.linspace(0, 1, width, dtype=np.float32), np.linspace(0, 1, height, dtype=np.float32))
    along = np.clip(0.75 * across + 0.25 * down, 0, 1)[..., None]
    first, middle, last = (np.float32(colour) for colour in colours)
    low = first + (middle - first) * np.clip(along * 2, 0, 1)
    pixels = np.where(along < 0.5, low, middle + (last - middle) * np.clip(along * 2 - 1, 0, 1))
    picture = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    return Source(picture, 'gradient')


def duotone(image: Image.Image, variant: int = 0) -> Image.Image:
    """A picture reduced to a painterly two-tone (fear 'silhouette'): its shadows near-black, its middle tones
    the variant's colour (dark red, or moonlit blue), and only its brightest few per cent the highlight (the lit
    window, the lamp, the moon). The tones are pushed apart, so the picture reads as shapes at phone size.

    Where shadow ends and the colour begins is Otsu's split of the picture's levels (between 0.08 and 0.5 of
    its range): a night sky is dim, and a fixed split turned half of it, and the trees against it, black."""
    shadow, middle, light = (np.float32(colour) for colour in DUOTONES[variant % len(DUOTONES)])
    grey = cv2.GaussianBlur(np.asarray(image.convert('L'), np.float32), (0, 0), 1.0)
    low, high = np.percentile(grey, (1, 99.9))
    level = np.clip((grey - low) / max(1.0, high - low), 0, 1)
    levels = (level * 255).astype(np.uint8)
    body = levels[levels < 200]
    split = cv2.threshold(body if body.size else levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] / 255

    def step(value: np.ndarray, at: float, width: float) -> np.ndarray:  # A steep, smooth step: few tones between.
        value = np.clip((value - at) / width + 0.5, 0, 1)
        return value * value * (3 - 2 * value)

    to_middle = step(level, float(np.clip(split, 0.08, 0.5)), 0.06)[..., None]
    to_light = step(level, 0.62, 0.06)[..., None]
    pixels = shadow + (middle - shadow) * to_middle
    pixels = pixels + (light - pixels) * to_light
    return Image.fromarray(np.clip(pixels + 0.5, 0, 255).astype(np.uint8))


def duotone_source(source: Source, variant: int) -> Source:
    """A silhouette's picture: the source reduced to two tones (duotone), keeping what the clip checker already
    measured on the picture as painted (its scene fit, its subject), not what depends on its pixels."""
    logits = dict(source.seen.get('logits', {}))
    made = Source(duotone(source.image, variant), source.kind, chapter=source.chapter, at=source.at,
                  clip_id=f'{source.clip_id}-duotone', ai=source.ai, owner=source.owner, face_box=source.face_box)
    made.pre = prescore(made.image)
    made.seen['duotone'] = True  # Two tones and a highlight: a shape, not asked for a lit subject (light_reasons).
    if logits:
        made.seen['logits'] = logits
    if 'faces' in source.seen:
        made.seen['faces'] = source.seen['faces']
    return made


# ----- framing and grading -------------------------------------------------------------------------------

def _crop(image: Image.Image, size: tuple, scale: float, left: float, top: float) -> Image.Image:
    """The part of image that, enlarged by scale, fills size with its corner at (left, top) of the enlarged picture.

    A negative left moves the picture right by that much: the gap on the left is the picture's own left edge,
    mirrored and blurred into the dark background a painted thumbnail picture has (best_crop's pad)."""
    gap = min(size[0] - 1, round(-left)) if left < 0 else 0
    if gap <= 0:
        box = (left / scale, top / scale, (left + size[0]) / scale, (top + size[1]) / scale)
        return image.resize(size, Image.Resampling.LANCZOS, box=box)
    part = image.resize((size[0] - gap, size[1]), Image.Resampling.LANCZOS,
                        box=(0, top / scale, (size[0] - gap) / scale, (top + size[1]) / scale))
    edge = part.crop((0, 0, min(gap, part.width), size[1])).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    canvas = Image.new('RGB', size)
    canvas.paste(edge.resize((gap, size[1]), Image.Resampling.BILINEAR), (0, 0))
    canvas.paste(part, (gap, 0))
    soft = canvas.filter(ImageFilter.GaussianBlur(max(6, gap // 8)))
    ramp = np.clip((gap + 0.3 * gap - np.arange(size[0], dtype=np.float32)) / (0.3 * gap), 0, 1)
    mask = Image.fromarray(np.repeat((ramp * 255).astype(np.uint8)[None, :], size[1], axis=0))
    return Image.composite(soft, canvas, mask)


def _cover(image: Image.Image, size: tuple, *, focus: tuple = (0.5, 0.5), at: tuple = (0.5, 0.5), zoom: float = 1.0,
           most: float = 1.0) -> tuple[Image.Image, float, float, float]:
    """Fill size with the picture so that its point focus lands at the point at (both as shares), as nearly
    as the picture allows. It is enlarged past zoom, up to most, only as far as that takes.
    Returns the framed picture, the scale used and the corner cut from the enlarged picture."""
    width, height = size
    base = max(width / image.width, height / image.height)
    scale = base * zoom
    want_left = focus[0] * image.width * scale - at[0] * width
    if want_left < 0 and focus[0] > 0.02:  # The subject sits too far left: come closer, which moves it right.
        scale = min(base * most, max(scale, at[0] * width / (focus[0] * image.width)))
    elif want_left > image.width * scale - width and focus[0] < 0.98:
        scale = min(base * most, max(scale, (1 - at[0]) * width / ((1 - focus[0]) * image.width)))
    left = min(max(0.0, focus[0] * image.width * scale - at[0] * width), image.width * scale - width)
    top = min(max(0.0, focus[1] * image.height * scale - at[1] * height), image.height * scale - height)
    return _crop(image, size, scale, left, top), scale, left, top


def best_crop(source: Source, size: tuple, words: tuple, *, zooms: tuple = (1.0, 1.1, 1.2, 1.3), mirror: bool = False,
              pad: float = 0.0) -> dict:
    """The crop of a picture that keeps its subject on the right and clear of the words.

    words is the box the words will cover, as shares of the frame (x0, y0, x1, y1). Every crop that fills the
    frame is tried, at a few sizes and places: the best keeps the most detail in the right part of the frame
    and the least under the words. mirror lets a painted picture be flipped when its subject is on the left;
    footage is never flipped (it would turn real writing backwards). pad (a share of the frame's width) lets a
    picture whose subject fills the middle move right, its dark background carried on behind the words
    (_crop): a painted thumbnail picture often ignores the "empty space on the left" it was asked for.
    Returns {'scale', 'left', 'top', 'mirrored', 'under'}: under is the share of the frame's detail the words cover.
    """
    if source.seen.get('framed'):
        zooms = (1.0,)   # Cut already, around what it is of (story_reals).
    grid = interest(source)
    rows, columns = grid.shape
    base = max(size[0] / source.image.width, size[1] / source.image.height)
    best = None
    for flipped in (False, True) if mirror else (False,):
        total = cv2.integral(np.ascontiguousarray(grid[:, ::-1]) if flipped else grid)

        def mass(x0: float, y0: float, x1: float, y1: float) -> float:
            x0, x1 = (min(columns, max(0, round(value))) for value in (x0, x1))
            y0, y1 = (min(rows, max(0, round(value))) for value in (y0, y1))
            return float(total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0])

        for zoom in zooms:
            scale = base * zoom
            wide = size[0] / scale * columns / source.image.width
            tall = size[1] / scale * rows / source.image.height
            lefts = np.linspace(0, columns - wide, 9 if columns - wide > 0.5 else 1)
            if pad > 0:
                lefts = np.concatenate([lefts, -np.linspace(pad, pad / 4, 4) * wide])
            for left in lefts:
                for top in np.linspace(0, rows - tall, 5 if rows - tall > 0.5 else 1):
                    under = mass(left + words[0] * wide, top + words[1] * tall, left + words[2] * wide, top + words[3] * tall)
                    shown = mass(left + 0.56 * wide, top + 0.04 * tall, left + 0.98 * wide, top + 0.96 * tall)
                    kept = mass(left, top, left + wide, top + tall)
                    # A closer crop and a flipped picture must earn their place.
                    value = (shown - 1.5 * under - 0.2 * (zoom - zooms[0]) - (0.03 if flipped else 0.0)
                             - 0.5 * max(0.0, -left) / wide)  # And a picture moved right.
                    if best is None or value > best[0] + 1e-9:
                        best = (value, {'scale': scale, 'left': left / columns * source.image.width * scale,
                                        'top': top / rows * source.image.height * scale, 'mirrored': flipped,
                                        'under': under / kept if kept > 1e-9 else 0.0})
    return best[1]


def _detail_share(source: Source, scale: float, left: float, top: float, inner: tuple, outer: tuple) -> float:
    """How much of the detail a framed picture shows inside outer lies inside inner (both boxes in the frame's
    pixels; the picture was enlarged by scale and cut at left, top)."""
    grid = interest(source)
    rows, columns = grid.shape
    total = cv2.integral(grid)

    def mass(box: tuple) -> float:
        x0, x1 = (min(columns, max(0, round((value + left) / scale * columns / source.image.width))) for value in (box[0], box[2]))
        y0, y1 = (min(rows, max(0, round((value + top) / scale * rows / source.image.height))) for value in (box[1], box[3]))
        return float(total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]) if x1 > x0 and y1 > y0 else 0.0

    seen = mass(outer)
    return mass(inner) / seen if seen > 1e-9 else 0.0


def _host_frame(source: Source, size: tuple, at: tuple, share: float = 0.30) -> tuple[Image.Image, tuple]:
    """The host with his face at the point at and at least share of the height tall. His real studio fills the
    rest: the photograph is enlarged until it covers with him there (he sits in its middle), never mirrored at
    its edges. Returns the picture and his face box."""
    picture = source.image
    x, y, face_width, face_height = source.face_box or tuple(
        share * side for share, side in zip(HOST_FACE, (picture.width, picture.height, picture.width, picture.height)))
    base = max(size[0] / picture.width, size[1] / picture.height)
    middle = x + face_width / 2
    scale = max(base, share * size[1] / max(1.0, face_height), at[0] * size[0] / max(1.0, middle),
                (1 - at[0]) * size[0] / max(1.0, picture.width - middle))
    scale = min(base * 1.5, scale)
    left = min(max(0.0, middle * scale - at[0] * size[0]), picture.width * scale - size[0])
    top = min(max(0.0, (y + face_height / 2) * scale - at[1] * size[1]), picture.height * scale - size[1])
    box = (x * scale - left, y * scale - top, (x + face_width) * scale - left, (y + face_height) * scale - top)
    return _crop(picture, size, scale, left, top), box


@functools.lru_cache(maxsize=4)
def _grain(size: tuple) -> np.ndarray:
    """Film grain: the same fine noise on every thumbnail. It hides the plastic look of a painted picture
    and makes footage and paint look like one photographer's work."""
    return np.round(np.random.default_rng(7).normal(0.0, 2.0, (size[1], size[0], 1))).astype(np.int16)


def _ramp(length: int, reach: float) -> np.ndarray:
    """How much of the darkening each column (or row) gets, 0 to 1: full at the words' edge, eased to nothing
    at reach, a share of the length. Only the part that gets any is returned."""
    along = np.arange(max(1, round(reach * length)), dtype=np.float32) / max(1.0, reach * length)
    return 0.5 * (1 + np.cos(np.pi * along))


def lift_edges(pixels: np.ndarray) -> np.ndarray:
    """Keep a dark picture's edge off pure black, so it does not melt into YouTube's dark page. When three
    or more sides are dark, the outer 3% is raised to a faint grey that fades out by 5%, so no frame line shows."""
    height, width = pixels.shape[:2]
    luma = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    thin_y, thin_x = max(1, round(height * 0.02)), max(1, round(width * 0.02))
    sides = (luma[:thin_y].mean(), luma[-thin_y:].mean(), luma[:, :thin_x].mean(), luma[:, -thin_x:].mean())
    if sum(side < EDGE_DARK for side in sides) < 3:
        return pixels
    rows = np.minimum(np.arange(height), np.arange(height)[::-1]) / height
    columns = np.minimum(np.arange(width), np.arange(width)[::-1]) / width
    depth = np.minimum(rows[:, None], columns[None, :])
    floor = np.round((EDGE_FLOOR + 2) * np.clip((0.05 - depth) / 0.02, 0, 1)).astype(np.uint8)
    return np.maximum(pixels, floor[..., None])


@functools.lru_cache(maxsize=1)
def _black_floor() -> list[int]:
    """Levels raised softly to BLACK at the bottom: 0 becomes 12, 10 becomes 16, from 40 up nothing changes much."""
    return [min(255, round(math.hypot(level, BLACK))) for level in range(256)] * 3


def lift_curve(gain: float) -> list[int]:
    """A brightening by gain that keeps blacks black: an exposure gain on the mid-tones, eased in from the
    shadows (a level under 20 moves by 4 at most, so black clothes stay black and do not go slate grey) and
    rolled off in the highlights so nothing bright burns out. 256 levels."""
    level = np.arange(256, dtype=np.float64)
    lifted = level / 255 * gain
    knee = 0.7
    room = 1 - np.exp(-(max(gain, 1.0) - knee) / (1 - knee))  # So that white stays white.
    lifted = np.where(lifted <= knee, lifted, knee + (1 - knee) * (1 - np.exp(-(lifted - knee) / (1 - knee))) / room) * 255
    toe = np.clip((level - 10) / 44, 0, 1)
    toe = toe * toe * (3 - 2 * toe)
    return [int(value) for value in np.round(np.clip(level + toe * (lifted - level), 0, 255))]


def grade(image: Image.Image, *, alpha: int = ALPHA, reach: float = REACH, vertical: bool = False,
          lift_to: float = LIFT_TO, sharpen: tuple = (2, 80, 3), grain: float = 2.0, zone: str | None = None) -> Image.Image:
    """The picture made ready for the words: brightened when dim, a little more contrast and colour, sharpened,
    darkened where the words go (the left, or the top when vertical), with film grain. lift_to is how bright
    the free side is lifted towards: a fear thumbnail stays dark (FEAR_LIFT_TO), is sharpened less
    (sharpen: radius, percent, threshold) and has a little more grain (its standard deviation in levels).
    zone darkens another corner for a fear host layout's words: 'bottom' (the bottom left, 'blend') or
    'top-right' ('mirror')."""
    image = image.convert('RGB')
    # A dim picture is a grey smudge in a phone's list: lift it, judged on the side the words leave free.
    grey = _grey(image, 160)
    mean = float((grey[grey.shape[0] // 2:] if vertical else grey[:, grey.shape[1] // 2:]).mean())
    if mean < lift_to:
        image = image.point(lift_curve(min(LIFT_MOST, lift_to / max(mean, 4.0))) * 3)
    image = ImageEnhance.Color(ImageEnhance.Contrast(image).enhance(1.06)).enhance(1.10)
    image = image.filter(ImageFilter.UnsharpMask(radius=sharpen[0], percent=sharpen[1], threshold=sharpen[2]))
    pixels = np.array(image.point(_black_floor()))
    if alpha > 0 and zone in ('bottom', 'top-right'):
        # Words in a corner: darkened from there, fading across and up (or down).
        across, down = np.zeros(image.width, np.float32), np.zeros(image.height, np.float32)
        ramp, rise = _ramp(image.width, reach), _ramp(image.height, 0.66)
        if zone == 'bottom':
            across[:len(ramp)] = ramp
            down[image.height - len(rise):] = rise[::-1]
        else:
            across[image.width - len(ramp):] = ramp[::-1]
            down[:len(rise)] = rise
        cover = (np.sqrt(across[None, :] * down[:, None]) * (alpha / 255))[..., None]
        pixels = (pixels * (1 - cover) + np.float32(GRAD) * cover + 0.5).astype(np.uint8)
    elif alpha > 0:
        cover = _ramp(image.height if vertical else image.width, reach) * (alpha / 255)
        part = pixels[:len(cover)] if vertical else pixels[:, :len(cover)]
        cover = cover[:, None, None] if vertical else cover[None, :, None]
        part[...] = (part * (1 - cover) + np.float32(GRAD) * cover + 0.5).astype(np.uint8)
    noise = _grain(image.size)
    if grain != 2.0:
        noise = np.round(noise * (grain / 2.0)).astype(np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(lift_edges(pixels))


def accent_for(image: Image.Image) -> tuple:
    """Yellow, or teal on a picture that is mostly yellow or orange itself. Never the studio's red."""
    small = np.asarray(image.convert('RGB').resize((64, 36)), np.float32).reshape(-1, 3)
    cv2.setRNGSeed(7)
    _, labels, centres = cv2.kmeans(small, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0), 2,
                                    cv2.KMEANS_PP_CENTERS)
    main = centres[int(np.bincount(labels.ravel(), minlength=3).argmax())]
    hue, saturation, value = cv2.cvtColor(np.uint8([[main]]), cv2.COLOR_RGB2HSV)[0, 0]
    yellow = int(cv2.cvtColor(np.uint8([[YELLOW]]), cv2.COLOR_RGB2HSV)[0, 0, 0])
    apart = min(abs(int(hue) - yellow), 180 - abs(int(hue) - yellow)) * 2  # OpenCV counts hue in half degrees.
    return TEAL if apart <= 40 and saturation >= 80 and value >= 80 else YELLOW


# ----- the words -----------------------------------------------------------------------------------------

def _advance(word: str, size: int) -> float:
    """How wide a word is at a font size. The arrow is drawn, not typed, and is as wide as a capital is tall."""
    return cap_ratio() * size * 1.05 if word == '->' else font(size).getlength(word)


def _line_width(words: list[str], size: int) -> float:
    return sum(_advance(word, size) for word in words) + font(size).getlength(' ') * (len(words) - 1)


def _groups(words: list[str]) -> list[list[str]]:
    """Words that must stay on one line together: a number, its arrow and what it points at."""
    groups = []
    for word in words:
        if groups and (word == '->' or groups[-1][-1] == '->'):
            groups[-1].append(word)
        else:
            groups.append([word])
    return groups


def _trim(words: list[str]) -> list[str]:
    """Words without a link word or an arrow at their end."""
    words = list(words)
    while words and (words[-1].lower() in TAIL or words[-1] == '->'):
        words = words[:-1]
    return words


def cover_words(hook: str) -> str:
    """The words for a short's cover, at most four: the hook up to where a new clause starts, or, when its
    number comes later than that, the words that lead to the number ("SAVE THEIR FIRST $10,000"). Never
    ending on a link word."""
    words = thumb_words(hook, 40, 400).split()
    cut = next((index for index, word in enumerate(words) if index >= 2 and word.lower() in CLAUSE), len(words))
    number = next((index for index, word in enumerate(words) if re.search(r'\d', word)), None)
    if number is not None and number >= min(cut, COVER_WORDS):
        chosen = words[max(0, number - COVER_WORDS + 1):number + 1]
        while len(' '.join(chosen)) > COVER_CHARS and len(chosen) > 1:
            chosen = chosen[1:]
        while len(chosen) > 1 and (chosen[0].lower() in TAIL or chosen[0] == '->'):
            chosen = chosen[1:]
    else:
        chosen = words[:min(cut, COVER_WORDS)]
        while len(' '.join(chosen)) > COVER_CHARS and len(chosen) > 1:
            chosen = chosen[:-1]
    return ' '.join(_trim(chosen) or _trim(words[:COVER_WORDS]) or words[:1])


def _splits(groups: list, most: int) -> list[list[list[str]]]:
    """Every way to set the groups on up to most lines, in order."""
    whole = [[word for group in groups for word in group]]
    if most <= 1 or len(groups) < 2:
        return [whole]
    return [whole] + [[[word for group in groups[:cut] for word in group]] + rest
                      for cut in range(1, len(groups)) for rest in _splits(groups[cut:], most - 1)]


def _steps(lines: list, size: int, leading: float = LEADING) -> list[float]:
    """How far each line's capitals start below the line before's: leading capital heights, or more when the
    line above hangs below its baseline ("$4,400": the comma and the dollar sign) or the next rises over its
    capitals, so one line's letters never run into the next one's outline."""
    face, cap = font(size), cap_ratio() * size
    stroke = max(1, round(0.06 * size))
    shown = [' '.join(word for word in line if word != '->') or 'H' for line in lines]
    return [max(leading * cap, cap + max(0, face.getbbox(upper, anchor='ls')[3])
                + max(0, -face.getbbox(lower, anchor='ls')[1] - cap) + stroke)
            for upper, lower in zip(shown, shown[1:])]


def _depth(lines: list, size: int, leading: float = LEADING, tail: bool = False) -> float:
    """From the first line's capital tops to the last line's capital feet, or with tail to the lowest ink."""
    depth = cap_ratio() * size + sum(_steps(lines, size, leading))
    if tail:
        depth += max(0, font(size).getbbox(' '.join(word for word in lines[-1] if word != '->') or 'H', anchor='ls')[3])
    return depth


def _fit(words: list[str], *, width: float, height: float, cap_min: float, cap_max: float, most: int = 2,
         leading: float = LEADING, tail: bool = False) -> tuple | None:
    """The largest setting of the words inside width x height: (lines, font size), or None when even the
    smallest allowed capital height does not fit. Every width is measured with the real font. With tail the
    height counts what hangs below the last line's capitals too."""
    ratio, best = cap_ratio(), None
    for lines in _splits(_groups(words), most):
        low, high = math.ceil(cap_min / ratio), int(cap_max / ratio)

        def fits(size: int) -> bool:
            block = _depth(lines, size, leading, tail=tail)
            return block <= height and max(_line_width(line, size) for line in lines) <= width

        if high < low or not fits(low):
            continue
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if fits(middle) else (low, middle - 1)
        rank = (low, -max(_line_width(line, low) for line in lines))
        if best is None or rank > best[0]:
            best = (rank, lines, low)
    return (best[1], best[2]) if best else None


def _set_lines(lines: list, size: int, x: float, y: float, accents: set, *, centre: float | None = None,
               leading: float = LEADING) -> tuple[list, list]:
    """Place lines of words with the first capital's top-left at (x, y), or each line centred on centre.
    Returns the words as dicts and each line's capital span (top, bottom)."""
    cap, items, rows = cap_ratio() * size, [], []
    space = font(size).getlength(' ')
    tops = np.cumsum([y, *_steps(lines, size, leading)])
    for number, line in enumerate(lines):
        top = float(tops[number])
        at = centre - _line_width(line, size) / 2 if centre is not None else x
        for word in line:
            wide = _advance(word, size)
            items.append({'word': word, 'x': at, 'y': top, 'size': size, 'cap': cap, 'width': wide,
                          'role': 'accent' if word in accents else 'white'})
            at += wide + space
        rows.append((top, top + cap))
    return items, rows


def _figure_block(words: list[str], hero: str, size: tuple, *, x: float, top: float, room: float,
                  underline: bool = False) -> dict | None:
    """A fear clue's figure set large with no box ('card' on a fear thumbnail): the words before it on a line
    above ("UP TO"), the figure in the accent colour (white with a bar under it when underline), the words after
    it on one or two lines below. A red rounded box behind a white figure looked like YouTube's own logo."""
    width, height = size
    ratio = cap_ratio()
    at = words.index(hero)
    before, after = words[:at], words[at + 1:]
    for share in (0.34, 0.31, 0.28, 0.25, 0.22, 0.19, 0.16):
        hero_size = round(share * height / ratio)
        hero_cap = ratio * hero_size
        if _advance(hero, hero_size) > room:
            continue
        small = (CAP_MIN * height, max(CAP_MIN * height, min(0.17 * height, 0.62 * hero_cap)))
        items, rows, y = [], [], top
        if before:
            fitted = _fit(before, width=room, height=small[1] * 1.3, cap_min=small[0], cap_max=small[1], most=1)
            if fitted is None:
                continue
            more, more_rows = _set_lines(fitted[0], fitted[1], x, y, set())
            items, rows, y = items + more, rows + more_rows, more_rows[-1][1] + 0.16 * hero_cap
        hero_item = {'word': hero, 'x': x, 'y': y, 'size': hero_size, 'cap': hero_cap,
                     'width': _advance(hero, hero_size), 'role': 'white' if underline else 'accent'}
        items, rows = items + [hero_item], rows + [(y, y + hero_cap)]
        bars = []
        y += hero_cap
        if underline:
            gap, thick = 0.08 * hero_cap, max(3.0, 0.07 * hero_cap)
            bars.append((x, y + gap, x + hero_item['width'], y + gap + thick))
            y += gap + thick
        if after:
            below = y + 0.10 * hero_cap
            limits = {'width': room, 'height': 0.86 * height - below, 'tail': True, 'cap_min': small[0], 'cap_max': small[1]}
            fitted = _fit(after, most=1, **limits) or _fit(after, **limits)
            if fitted is None:
                continue
            more, more_rows = _set_lines(fitted[0], fitted[1], x, below, set())
            items, rows = items + more, rows + more_rows
        return {'items': items, 'rows': rows, 'boxes': [], 'size': hero_size, 'text': ' '.join(words), 'bars': bars}
    return None


def _block(idea: dict, layout: str, size: tuple, *, column: tuple = COLUMN, cap: float | None = None, at: tuple | None = None,
           boxed: bool = False, on_box: str = 'ink', underline: bool = False, boxless: bool = False,
           band: tuple | None = None) -> dict | None:
    """Where every word of the idea goes for a layout, or None when the words cannot be set large enough.

    cap forces the capital height and at the top-left corner (both in pixels): the checks are tested with them.
    on_box is how a word on a box is drawn ('ink', or 'white' on a fear thumbnail's red box). underline puts a
    bar under the key word (a fear thumbnail whose red would not read), with the room between lines it needs.
    boxless sets a card's figure large with no box (_figure_block, fear). band is where the words go up and
    down, for a fear host layout: (top, height, 'centre' or 'bottom'), as shares of the height.
    """
    width, height = size
    words = str(idea.get('text') or '').upper().split()
    plain = [word for word in words if word != '->']
    if not plain:
        return None
    highlight = idea.get('highlight') if idea.get('highlight') in plain else max(plain, key=len)
    ratio = cap_ratio()
    left, room = column[0] * width, (column[1] - column[0]) * width
    if layout == 'cover':
        # A short's cover: the hook centred in the top third, inside the band every crop of a short keeps.
        fitted = None
        words = _trim(words)
        while cap is None and words:
            fitted = _fit(words, width=0.84 * width, height=0.24 * height, cap_min=SHORT_CAP[0] * height,
                          cap_max=SHORT_CAP[1] * height, most=3)
            if fitted:
                break
            words = _trim(words[:-1])  # Too long for three lines: end it a word sooner.
        if not words:
            return None
        highlight = highlight if highlight in words else max(words, key=len)
        lines, font_size = fitted if cap is None else ([words], round(cap / ratio))
        items, rows = _set_lines(lines, font_size, 0, at[1] if at else 0.17 * height, {highlight},
                                 centre=at[0] if at else width / 2)
        return {'items': items, 'rows': rows, 'boxes': [], 'size': font_size, 'text': ' '.join(words)}
    versus = '->' in words or 'VS' in words
    hero = highlight if re.search(r'\d', highlight) else next((word for word in plain if re.search(r'\d', word)), None)
    if boxless and layout == 'card' and hero and not versus and cap is None:
        return _figure_block(words, hero, size, x=at[0] if at else left, top=at[1] if at else 0.09 * height, room=room,
                             underline=underline)
    if layout == 'card' and hero and not versus and cap is None:
        # The data card: the number in a yellow box, the other words under it.
        pad_share, top = 0.18, (at[1] if at else 0.09 * height)
        x, rest = (at[0] if at else left), [word for word in words if word != hero]
        for share in (0.32, 0.29, 0.26, 0.23, 0.20, 0.17, 0.15, CAP_MIN):
            hero_size = round(share * height / ratio)
            if _advance(hero, hero_size) + 2 * pad_share * hero_size > room:
                continue
            pad, hero_cap = pad_share * hero_size, ratio * hero_size
            box = (x, top, x + _advance(hero, hero_size) + 2 * pad, top + hero_cap + 2 * pad, 0.08 * hero_size)
            items = [{'word': hero, 'x': x + pad, 'y': top + pad, 'size': hero_size, 'cap': hero_cap,
                      'width': _advance(hero, hero_size), 'role': on_box}]
            rows = [(top + pad, top + pad + hero_cap)]
            if rest:
                # Above the progress bar (0.88 of the height) with their outline, which is the number's.
                below = box[3] + 0.045 * height
                limits = {'width': room, 'height': 0.87 * height - round(0.06 * hero_size) - below, 'tail': True,
                          'cap_min': CAP_MIN * height, 'cap_max': max(CAP_MIN * height, min(0.17 * height, 0.62 * hero_cap))}
                fitted = _fit(rest, most=1, **limits) or _fit(rest, **limits)  # One line keeps the card compact.
                if fitted is None:
                    continue  # A smaller number leaves the words more room.
                more, more_rows = _set_lines(fitted[0], fitted[1], x, below, set())
                items, rows = items + more, rows + more_rows
            return {'items': items, 'rows': rows, 'boxes': [box], 'size': hero_size, 'text': ' '.join(words)}
        return None
    accents = {'->', 'VS'} if versus and layout == 'card' else {highlight}
    leading = LEADING + (0.27 if boxed else UNDERLINE_LEADING if underline else 0)  # A box needs room between the lines.
    area = 0.46 if layout == 'split' else 0.61  # The height the words are centred in, from 0.09 of it down.
    if band is not None:
        area = band[1]
    tallest = min(0.58, area)
    if cap is not None:
        lines, font_size = [words], max(4, round(cap / ratio))
    else:
        # A box around the key word is a tenth of the font size wider on each side, and must stay in the column too.
        inside = room - (0.2 * CAP_ONE * height / ratio if boxed else 0)
        fitted = _fit(words, width=inside, height=tallest * height, cap_min=CAP_MIN * height,
                      cap_max=(CAP_ONE if len(words) == 1 else CAP_MAX) * height, leading=leading)
        if fitted is None and len(plain) > 1:  # Too long to read at any honest size: the one word that matters.
            words, accents = [highlight], {highlight}
            fitted = _fit(words, width=inside, height=tallest * height, cap_min=CAP_MIN * height, cap_max=CAP_ONE * height)
        if fitted is None:
            return None
        lines, font_size = fitted
    block = _depth(lines, font_size, leading)
    # The block sits level with the host's eyes: centred between the top margin and the lower third. In the
    # split it stays in the top half, so the picture's subject can show under it.
    top = at[1] if at else 0.09 * height + max(0.0, (area * height - block) / 2)
    if band is not None and not at:
        top = band[0] * height + max(0.0, (area * height - block) / (1 if band[2] == 'bottom' else 2))
    items, rows = _set_lines(lines, font_size, at[0] if at else left + (0.10 * font_size if boxed else 0), top, accents,
                             leading=leading)
    boxes = []
    if boxed:  # The last resort on a bright picture: the word that matters on a yellow box.
        for item in items:
            if item['role'] == 'accent' and item['word'] != '->':
                pad = 0.10 * font_size
                boxes.append((item['x'] - pad, item['y'] - pad, item['x'] + item['width'] + pad, item['y'] + item['cap'] + pad,
                              0.08 * font_size))
                item['role'] = on_box
    bars = []
    if underline and not boxed:  # A bar under the key word, as wide as it, clear of the line below.
        for item in items:
            if item['role'] == 'accent' and item['word'] != '->':
                gap, thick = 0.11 * item['cap'], max(3.0, 0.10 * item['cap'])
                bars.append((item['x'], item['y'] + item['cap'] + gap, item['x'] + item['width'],
                             item['y'] + item['cap'] + gap + thick))
                item['role'] = 'white'
    return {'items': items, 'rows': rows, 'boxes': boxes, 'size': font_size, 'text': ' '.join(words), 'bars': bars}


def _arrow(draw: ImageDraw.ImageDraw, x: float, y: float, cap: float) -> None:
    """A solid arrow as tall as the capitals: "->" in the words, drawn instead of typed."""
    middle, shaft, head = y + cap / 2, 0.11 * cap, 0.36 * cap
    draw.rectangle((x + 0.04 * cap, middle - shaft, x + 0.62 * cap, middle + shaft), fill=255)
    draw.polygon(((x + 0.52 * cap, middle - head), (x + 1.0 * cap, middle), (x + 0.52 * cap, middle + head)), fill=255)


def _masks(block: dict, size: tuple) -> dict:
    """The words as full-size masks, one for each colour they are drawn in, and one for the boxes."""
    layers = {role: Image.new('L', size, 0) for role in ('white', 'accent', 'ink', 'box') + (('bar',) if block.get('bars') else ())}
    pens = {role: ImageDraw.Draw(layer) for role, layer in layers.items()}
    for bar in block.get('bars') or []:
        pens['bar'].rectangle(bar, fill=255)
    for x0, y0, x1, y1, radius in block['boxes']:
        pens['box'].rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=255)
    for item in block['items']:
        if item['word'] == '->':
            _arrow(pens[item['role']], item['x'], item['y'], item['cap'])
        else:
            pens[item['role']].text((item['x'], item['y'] + item['cap']), item['word'], font=font(item['size']), fill=255,
                                    anchor='ls')
    return {role: np.asarray(layer) for role, layer in layers.items()}


def _paint_words(pixels: np.ndarray, masks: dict, accent: tuple, *, stroke: int, shadow: tuple) -> tuple[np.ndarray, tuple]:
    """Draw the words on the picture (RGB bytes): a soft shadow, the ink outline, any box, then the letters.
    Returns the new picture and the box (x0, y0, x1, y1) around everything drawn except the shadow."""
    height, width = pixels.shape[:2]
    drawn = np.maximum(np.maximum(masks['white'], masks['accent']), np.maximum(masks['ink'], masks['box']))
    if 'bar' in masks:  # A fear thumbnail's bar under its key word: outlined like a letter, in the accent colour.
        drawn = np.maximum(drawn, masks['bar'])
    found = cv2.findNonZero((drawn > 24).astype(np.uint8))
    if found is None:
        return pixels, (0, 0, 0, 0)
    x, y, wide, tall = cv2.boundingRect(found)
    offset, blur = shadow
    room = stroke + offset + math.ceil(3 * blur) + 2
    x0, y0, x1, y1 = max(0, x - room), max(0, y - room), min(width, x + wide + room), min(height, y + tall + room)
    cut = (slice(y0, y1), slice(x0, x1))
    part = {role: mask[cut] for role, mask in masks.items()}  # Only this part of the picture changes.
    on_picture = np.maximum(part['white'], part['accent'])
    if 'bar' in part:
        on_picture = np.maximum(on_picture, part['bar'])
    outline = on_picture
    if stroke > 0 and on_picture.any():
        outline = cv2.dilate(on_picture, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke + 1, 2 * stroke + 1)))
    solid = np.maximum(outline, part['box'])
    plate = pixels[cut].astype(np.float32)
    if blur > 0:
        shade = np.zeros_like(solid)
        shade[offset:] = solid[:solid.shape[0] - offset]
        plate *= 1 - cv2.GaussianBlur(shade, (0, 0), blur).astype(np.float32)[..., None] * (0.65 / 255)
    layers = ((outline, INK), (part['box'], accent), (part['white'], WHITE), (part['accent'], accent), (part['ink'], INK))
    if 'bar' in part:
        layers += ((part['bar'], accent),)
    for mask, colour in layers:
        if mask.any():
            share = mask.astype(np.float32)[..., None] / 255
            plate = plate * (1 - share) + np.float32(colour) * share
    pixels = pixels.copy()
    pixels[cut] = np.clip(plate + 0.5, 0, 255).astype(np.uint8)
    found = cv2.findNonZero((solid > 24).astype(np.uint8))
    bx, by, wide, tall = cv2.boundingRect(found) if found is not None else (0, 0, 0, 0)
    return pixels, (x0 + bx, y0 + by, x0 + bx + wide, y0 + by + tall)


def _evidence_faces(src: Source, scale: float, left: float, top: float, shift: float, shown: tuple) -> list[tuple]:
    """The faces in an evidence picture framed beside the host (enlarged by scale, cut at left, top, moved right
    by shift), as boxes in the frame's pixels, when they show inside shown."""
    found = []
    for fx, fy, wide, tall, _ in _faces_of(src):
        box = (fx * scale - left + shift, fy * scale - top, (fx + wide) * scale - left + shift, (fy + tall) * scale - top)
        if _overlap(box, shown) > 0:
            found.append(box)
    return found


def match_tone(person: Image.Image, evidence: Image.Image, colour: float = HOST_TONE[0], light: float = HOST_TONE[1]) -> Image.Image:
    """The host's photograph graded towards the evidence beside him: its colour (Lab a and b: mean and spread)
    moved colour of the way to the evidence's, its lightness light of the way (never darker nor flatter than
    it was: his face stays lit). His studio's red light strips
    became the sea's blue or the candle's amber, and the two halves read as one picture, not a pasted one."""
    mine = cv2.cvtColor(np.asarray(person.convert('RGB')), cv2.COLOR_RGB2LAB).astype(np.float32)
    theirs = cv2.cvtColor(np.asarray(evidence.convert('RGB').resize((320, 180))), cv2.COLOR_RGB2LAB).astype(np.float32)
    # First the loudest colours are quietened (his studio's light strips): chroma over HOST_CHROMA is compressed.
    a, b = mine[..., 1] - 128, mine[..., 2] - 128
    chroma = np.hypot(a, b)
    calmer = np.where(chroma > HOST_CHROMA[0], HOST_CHROMA[0] + (chroma - HOST_CHROMA[0]) * HOST_CHROMA[1], chroma)
    ratio = calmer / np.maximum(chroma, 1e-3)
    mine[..., 1], mine[..., 2] = 128 + a * ratio, 128 + b * ratio
    for channel, share in ((0, light), (1, colour), (2, colour)):
        if share <= 0:
            continue
        mean, spread = float(mine[..., channel].mean()), float(mine[..., channel].std()) + 1e-3
        goal_mean, goal_spread = float(theirs[..., channel].mean()), float(theirs[..., channel].std()) + 1e-3
        if channel == 0:  # Never darker, nor flatter: a dark evidence picture left him a grey, muddy shape.
            goal_mean, goal_spread = max(goal_mean, mean), max(goal_spread, spread)
        moved = (mine[..., channel] - mean) * (goal_spread / spread) + goal_mean
        mine[..., channel] = mine[..., channel] * (1 - share) + moved * share
    return Image.fromarray(cv2.cvtColor(np.clip(mine, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))


def _fear_host_frame(src: Source, layout: str, size: tuple, host: Source, words: tuple) -> tuple[Image.Image, list, tuple, dict]:
    """_frame for a fear host layout (HOST_LAYOUTS): the host and one piece of evidence side by side. He is
    framed in a panel only as wide as his side, so his photograph is enlarged about 1.4 times, not twice
    (the explainer's split frames him across the whole width).

    'split': the evidence on the left 58%, the host on the right, a slanted seam. 'mirror': the host on the left,
    the evidence on the right two thirds, the seam slanted the other way. 'blend': the evidence across the frame
    with its subject up and to the left, the host fading in on the right with no seam."""
    width, height = size
    notes = {}
    under = (words[0] * width, words[1] * height, words[2] * width, words[3] * height)
    x, y, _ = salient(src.image)
    canvas = np.zeros((height, width, 3), np.uint8)
    if layout == 'split':
        line, panel = (0.575 * width, 0.505 * width), round(0.58 * width)
        person, face = _host_frame(host, (width - round(0.50 * width), height), (0.5, 0.37))
        person = match_tone(person, src.image)
        canvas[:, round(0.50 * width):] = np.asarray(person)
        face = (face[0] + round(0.50 * width), face[1], face[2] + round(0.50 * width), face[3])
        picture, scale, left, top = _cover(src.image, (panel, height), focus=(x, y), at=(0.5, 0.78), most=1.35)
        shift, shown = 0.0, (0.0, 0.0, 0.54 * width, float(height))
        seam = np.zeros((height, width), np.uint8)
        cv2.fillPoly(seam, [np.int32([(0, 0), (line[0], 0), (line[1], height), (0, height)])], 255, cv2.LINE_AA)
        share = (seam[:, :panel].astype(np.float32) / 255)[..., None]
        canvas[:, :panel] = (np.asarray(picture, np.float32) * share + canvas[:, :panel] * (1 - share)).astype(np.uint8)
        notes['seam'] = ((line[0], 0.0), (line[1], float(height)))
        subject = (0.55 * width, 0.0, float(width), float(height))
    elif layout == 'mirror':
        line, start = (0.40 * width, 0.46 * width), round(0.38 * width)
        person, face = _host_frame(host, (round(0.47 * width), height), (0.45, 0.37))
        person = match_tone(person, src.image)
        picture, scale, left, top = _cover(src.image, (width - start, height), focus=(x, y), at=(0.55, 0.80), most=1.35)
        canvas[:, start:] = np.asarray(picture)
        shift, shown = float(start), (0.44 * width, 0.0, float(width), float(height))
        seam = np.zeros((height, width), np.uint8)
        cv2.fillPoly(seam, [np.int32([(0, 0), (line[0], 0), (line[1], height), (0, height)])], 255, cv2.LINE_AA)
        share = (seam[:, :person.width].astype(np.float32) / 255)[..., None]
        canvas[:, :person.width] = (np.asarray(person, np.float32) * share
                                    + canvas[:, :person.width] * (1 - share)).astype(np.uint8)
        notes['seam'] = ((line[0], 0.0), (line[1], float(height)))
        subject = (0.0, 0.0, 0.44 * width, float(height))
    else:  # 'blend'
        start = round(0.48 * width)
        person, face = _host_frame(host, (width - start, height), (0.55, 0.37))
        person = match_tone(person, src.image)
        face = (face[0] + start, face[1], face[2] + start, face[3])
        picture, scale, left, top = _cover(src.image, size, focus=(x, y), at=(0.30, 0.34), most=1.35)
        shift, shown = 0.0, (0.0, 0.0, 0.62 * width, float(height))
        canvas[:] = np.asarray(picture)
        # A short feather: over a fifth of the width the evidence's masts and rigging ghosted across his
        # bookshelf (judged on r6); over a tenth the two meet without a seam or a double exposure.
        fade = np.clip((np.arange(width - start, dtype=np.float32) - 0.04 * width) / (0.10 * width), 0, 1)
        fade = (fade * fade * (3 - 2 * fade))[None, :, None]
        canvas[:, start:] = (np.asarray(person, np.float32) * fade + canvas[:, start:] * (1 - fade)).astype(np.uint8)
        subject = (0.62 * width, 0.0, float(width), float(height))
    inner = (under[0] - shift, under[1], under[2] - shift, under[3])
    outer = (shown[0] - shift, shown[1], shown[2] - shift, shown[3])
    notes['under'] = _detail_share(src, scale, left, top, inner, outer)
    found = [tuple(face)] + _evidence_faces(src, scale, left, top, shift, shown)
    return Image.fromarray(canvas), found, subject, notes


def _frame(src: Source, layout: str, size: tuple, host: Source | None, words: tuple,
           centre: bool = False, fear: bool = False) -> tuple[Image.Image, list, tuple, dict]:
    """The background for a layout, before grading: (picture, face boxes, subject box, what to remember).
    words is the box the words will cover, as shares of the frame. centre (a thumbnail with no words) frames
    a picture with its subject in the middle instead of on the right. fear draws the host's layouts as
    _fear_host_frame does."""
    width, height = size
    notes = {}
    if fear and layout in HOST_LAYOUTS and not centre:
        if host is None:
            raise ThumbError(f'The {layout} layout needs the host.')
        return _fear_host_frame(src, layout, size, host, words)
    right = (0.55 * width, 0.0, float(width), float(height))
    if centre and layout in ('picture', 'frame', 'frame-zoom', 'card'):
        x, y, _ = salient(src.image)
        framed, scale, left, top = _cover(src.image, size, focus=(x, y), at=(0.5, 0.5),
                                          zoom=1.15 if layout == 'frame-zoom' else 1.0, most=1.3)
        found = []
        for fx, fy, wide, tall, _ in _faces_of(src):
            box = (fx * scale - left, fy * scale - top, (fx + wide) * scale - left, (fy + tall) * scale - top)
            if _overlap(box, (0, 0, width, height)) > 0:
                found.append(box)
        notes.update(under=0.0, even=evenness(src))
        _, _, box = salient(framed)
        subject = (box[0] * width, box[1] * height, box[2] * width, box[3] * height) if box else (0.0, 0.0, float(width), float(height))
        return framed, found, subject, notes
    if layout == 'cover':  # The same centre crop the short itself uses, so the cover is a frame of the video.
        framed, *_ = _cover(src.image, size)
        return framed, [], (0.0, 0.3 * height, float(width), 0.75 * height), notes
    if layout == 'host':
        framed, face = _host_frame(src, size, (0.70, 0.36))
        return framed, [face], right, notes
    if layout == 'split':
        if host is None:
            raise ThumbError('The split layout needs the host.')
        # The picture on the left, the host on the right, a slanted seam with a thin accent line between them.
        # The words sit in the top half of the picture's side, so its subject goes low, under them.
        panel = (round(0.58 * width), height)
        x, y, _ = salient(src.image)
        picture, scale, left, top = _cover(src.image, panel, focus=(x, y), at=(0.5, 0.78), most=1.35)
        person, face = _host_frame(host, size, (0.775, 0.37))
        shown = (0.0, 0.0, 0.54 * width, float(height))  # The picture's side, left of the seam.
        under = (words[0] * width, words[1] * height, words[2] * width, words[3] * height)
        notes['under'] = _detail_share(src, scale, left, top, under, shown)
        found = [face]  # The host's face first: it is the one kept clear of YouTube's badges.
        for fx, fy, wide, tall, _ in _faces_of(src):  # A face in the picture must not be under the words either.
            box = (fx * scale - left, fy * scale - top, (fx + wide) * scale - left, (fy + tall) * scale - top)
            if _overlap(box, shown) > 0:
                found.append(box)
        canvas = np.asarray(person).copy()
        seam = np.zeros((height, width), np.uint8)
        top, bottom = 0.575 * width, 0.505 * width
        cv2.fillPoly(seam, [np.int32([(0, 0), (top, 0), (bottom, height), (0, height)])], 255, cv2.LINE_AA)
        share = (seam[:, :panel[0]].astype(np.float32) / 255)[..., None]
        canvas[:, :panel[0]] = (np.asarray(picture, np.float32) * share + canvas[:, :panel[0]] * (1 - share)).astype(np.uint8)
        notes['seam'] = ((top, 0.0), (bottom, float(height)))
        return Image.fromarray(canvas), found, right, notes
    crop = best_crop(src, size, words, zooms=(1.2, 1.3, 1.45) if layout == 'frame-zoom' else (1.0, 1.1, 1.2, 1.3),
                     mirror=src.ai and src.kind in ('gallery', 'paint'), pad=PAD if src.kind == 'paint' else 0.0)
    picture = src.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if crop['mirrored'] else src.image
    scale, left, top = crop['scale'], crop['left'], crop['top']
    framed = _crop(picture, size, scale, left, top)
    found = []
    for x, y, wide, tall, _ in _faces_of(src):
        x = src.image.width - x - wide if crop['mirrored'] else x
        box = (x * scale - left, y * scale - top, (x + wide) * scale - left, (y + tall) * scale - top)
        if _overlap(box, (0, 0, width, height)) > 0:
            found.append(box)
    notes.update(busy_left=busy_left(framed), under=crop['under'], mirrored=crop['mirrored'], even=evenness(src))
    _, _, box = salient(framed)
    compact = (box[0] * width, box[1] * height, box[2] * width, box[3] * height) if box else None
    return framed, found, compact if compact and compact[0] >= 0.35 * width else right, notes


def _luminance(pixels: np.ndarray) -> np.ndarray:
    """WCAG relative luminance of every pixel (RGB bytes)."""
    values = pixels.astype(np.float64) / 255
    values = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    return values @ np.float64((0.2126, 0.7152, 0.0722))


def red_reads(pixels: np.ndarray, red: np.ndarray, letters: np.ndarray, edge: int, width: int,
              colour: tuple = RED) -> bool:
    """Does the red key word read on this picture? red and letters are masks of the red word and of every
    word; edge is the outline's width. The ring just outside the red word's outline (and outside every other
    word's) must reach RED_CONTRAST at its median, with at most RED_CLASH_SHARE of it under RED_CLASH.
    colour is the key word's colour: RED, or another of FEAR_ACCENTS."""
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1))
    outline = cv2.dilate(letters, shape) if edge else letters
    around = cv2.dilate(red, shape) if edge else red
    ring_width = max(2, round(6 * width / 1920))
    wider = cv2.dilate(around, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1)))
    ring = (wider > 127) & (outline < 24)
    if not ring.any():
        return True
    seen, own = _luminance(pixels[ring]), _linear(colour)
    ratio = (np.maximum(seen, own) + 0.05) / (np.minimum(seen, own) + 0.05)
    return float(np.median(ratio)) >= RED_CONTRAST and float((ratio < RED_CLASH).mean()) <= RED_CLASH_SHARE


def _wordless(src: Source, idea: dict, layout: str, *, host: Source | None, size: tuple) -> Composite:
    """A fear thumbnail with no words ('place' and 'silhouette' may have none): the picture alone, its subject
    in the middle, graded for fear without the darkening the words would need."""
    width, height = size
    framed, found, subject, notes = _frame(src, layout, size, host, (0.0, 0.0, 0.0, 0.0), centre=True)
    # A silhouette's tones are set by duotone: lifting them turned the moonlit blue electric.
    plate = grade(framed, alpha=0, vertical=False, lift_to=0 if src.seen.get('duotone') else FEAR_LIFT_TO,
                  sharpen=FEAR_SHARPEN, grain=FEAR_GRAIN)
    pixels = np.asarray(plate)
    if 'seam' in notes:
        (x0, y0), (x1, y1) = notes['seam']
        pixels = pixels.copy()
        cv2.line(pixels, (round(x0), round(y0)), (round(x1), round(y1)), RED, max(2, round(10 * width / 1920)), cv2.LINE_AA)
    empty = np.zeros((height, width), np.uint8)
    notes.update(rows=[], text='', accent=tuple(idea.get('accent') or RED), short=False, subject=subject, stroke=0, fills=[], outline=empty, box=None,
                 alpha=0, sharp=sharpness(plate, subject), faces=found, wordless=True, genre='fear',
                 picture=seen_grey(framed, 0 if src.seen.get('duotone') else FEAR_LIFT_TO))
    face = None
    if found:
        face = found[0] if layout in ('host', 'split') else max(found, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    return Composite(image=Image.fromarray(pixels), text_mask=empty, text_box=(0, 0, 0, 0),
                     face_box=tuple(face) if face else None, idea=idea, layout=layout, source=src,
                     plate=plate.resize((480, round(480 * height / width)), Image.Resampling.BILINEAR), notes=notes)


def compose(src: Source, idea: dict, layout: str, *, host: Source | None = None, size: tuple = SIZE, alpha: int | None = None,
            reach: float | None = None, boxed: bool = False, stroke: bool = True, cap: float | None = None,
            at: tuple | None = None, genre: str = 'explainer') -> Composite | None:
    """One thumbnail: the picture framed for the layout, graded, with the idea's words on it.

    Layouts: 'host' (the presenter on the right of his studio), 'card' (the number in a yellow box over a
    picture), 'picture', 'frame' and 'frame-zoom' (one picture or frame, its subject on the right), 'split'
    (a picture on the left and the host on the right) and 'cover' (a short's 9:16 cover, the words on top).
    Returns None when the words cannot be set large enough to read. The keyword options are for the checks'
    second tries and for tests: a stronger darkening (alpha, reach), the key word on a box (boxed), no
    outline (stroke), a forced capital height (cap) and a forced position (at).

    genre 'fear' draws a fear thumbnail: lifted less (FEAR_LIFT_TO), white words with the key word in RED and a
    thin near-black outline (FEAR_STROKE), white on a red box for the card's figure, a red bar under the key
    word instead when the red would not read (RED_CONTRAST), and no words at all when the idea has none.
    """
    fear = genre == 'fear'
    if fear and not str(idea.get('text') or '').split():
        return _wordless(src, idea, layout, host=host, size=size)
    width, height = size
    short = layout == 'cover'
    column = (COLUMN[0], 0.47) if layout == 'split' else COLUMN
    options = {'column': column, 'cap': cap, 'at': at, 'boxed': boxed}
    zone = None  # Where the picture is darkened for the words: the left, unless a fear host layout says otherwise.
    if fear:
        options.update(on_box='white', boxless=True)
        if layout == 'mirror':
            # The words fill the evidence's side: at 0.40 of the height "AT LAST" was 15 px tall at phone size.
            options.update(column=(0.47, 0.95), band=(0.14, 0.50, 'centre'))
            zone = 'top-right'
        elif layout == 'blend':
            options.update(column=(COLUMN[0], 0.50), band=(0.40, 0.40, 'bottom'))
            zone = 'bottom'
    block = _block(idea, layout, size, **options)
    if block is None:
        return None
    if alpha is None:
        alpha = 200 if short else 190 if layout in ('split', 'mirror', 'blend') else ALPHA
    if reach is None:
        reach = 0.45 if short else 0.56 if layout in ('split', 'mirror', 'blend') else REACH

    def framing(block: dict) -> tuple:
        font_size = block['size']
        edge = (max(1, round(FEAR_STROKE * width / 1920)) if fear else max(1, round(0.06 * font_size))) if stroke else 0
        spans = ([(item['x'], item['y'], item['x'] + item['width'], item['y'] + item['cap']) for item in block['items']]
                 + [box[:4] for box in block['boxes']] + [bar[:4] for bar in block.get('bars') or []])
        words = ((min(span[0] for span in spans) - edge) / width, (min(span[1] for span in spans) - edge) / height,
                 (max(span[2] for span in spans) + edge) / width, (max(span[3] for span in spans) + edge) / height)
        framed, found, subject, notes = _frame(src, layout, size, host, words, fear=fear)
        if fear:
            lift = 0 if src.seen.get('duotone') else FEAR_LIFT_TO
            plate = grade(framed, alpha=alpha, reach=reach, vertical=short, lift_to=lift, sharpen=FEAR_SHARPEN,
                          grain=FEAR_GRAIN, zone=zone)
        else:
            plate = grade(framed, alpha=alpha, reach=reach, vertical=short)
        return font_size, edge, framed, found, subject, notes, plate, _masks(block, size)

    font_size, edge, framed, found, subject, notes, plate, masks = framing(block)
    accent = (tuple(idea.get('accent') or RED)) if fear else accent_for(framed)
    if fear and masks['accent'].any():
        letters = np.maximum(masks['white'], masks['accent'])
        if not red_reads(np.asarray(plate), masks['accent'], letters, edge, width, colour=accent):
            # The other accent first: a saturated word pops in a dark feed where a white one with a thin bar melts
            # into the other dark thumbnails (judged on r6). Only when neither reads, white with a bar.
            accent = next((other for other in FEAR_ACCENTS if other != accent
                           and red_reads(np.asarray(plate), masks['accent'], letters, edge, width, colour=other)), accent)
        if not red_reads(np.asarray(plate), masks['accent'], letters, edge, width, colour=accent):
            under = _block(idea, layout, size, **options, underline=True)
            if under is not None:
                block = under
                font_size, edge, framed, found, subject, notes, plate, masks = framing(block)
                notes['underline'] = True
    pixels = np.asarray(plate)
    if 'seam' in notes:  # Drawn on the graded picture, so the line stays bright across the darkened side.
        (x0, y0), (x1, y1) = notes['seam']
        pixels = pixels.copy()
        cv2.line(pixels, (round(x0), round(y0)), (round(x1), round(y1)), accent, max(2, round(10 * width / 1920)), cv2.LINE_AA)
    pixels, text_box = _paint_words(pixels, masks, accent, stroke=edge,
                                    shadow=(round(0.035 * font_size), 0.05 * font_size) if stroke else (0, 0))
    letters = np.maximum(np.maximum(masks['white'], masks['accent']), masks['ink'])
    notes.update(rows=block['rows'], text=block['text'], accent=accent, short=short, subject=subject, stroke=edge,
                 fills=[colour for role, colour in (('white', WHITE), ('accent', accent)) if masks[role].any()],
                 outline=np.maximum(masks['white'], masks['accent']) if not stroke else None,
                 box=masks['box'] if block['boxes'] else None, alpha=alpha, sharp=sharpness(plate, subject), faces=found)
    if fear:
        # The picture as it is seen, lifted but without the shade for the words: that shade made a murky
        # picture's free side stand out from it (standout).
        notes.update(genre='fear', on_box=WHITE,
                     picture=seen_grey(framed, 0 if src.seen.get('duotone') else FEAR_LIFT_TO))
        if masks['accent'].any():
            notes['red'] = masks['accent']
    small = plate.resize((480, round(480 * height / width)), Image.Resampling.BILINEAR)
    face = None
    if found:  # The host's own face when he is in it; else the largest face.
        face = found[0] if layout in ('host',) + HOST_LAYOUTS else max(found, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    return Composite(image=Image.fromarray(pixels), text_mask=letters, text_box=text_box,
                     face_box=tuple(face) if face else None, idea=idea, layout=layout, source=src, plate=small, notes=notes)


# ----- the checks ----------------------------------------------------------------------------------------

def _linear(colour) -> float:
    """WCAG relative luminance of an sRGB colour."""
    values = np.asarray(colour, np.float64)[:3] / 255
    values = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    return float(values @ (0.2126, 0.7152, 0.0722))


def contrast_ratio(first, second) -> float:
    """WCAG contrast between two colours: 1 (the same) to 21 (black on white)."""
    high, low = sorted((_linear(first), _linear(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _overlap(first: tuple, second: tuple) -> float:
    """The area two boxes (x0, y0, x1, y1) share."""
    across = min(first[2], second[2]) - max(first[0], second[0])
    down = min(first[3], second[3]) - max(first[1], second[1])
    return max(0.0, across) * max(0.0, down)


def _edges(grey: np.ndarray) -> np.ndarray:
    grey = grey.astype(np.float32)
    return cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))


def check(c: Composite, relaxed: bool = False) -> dict:
    """Put a thumbnail through the gates. Returns {'passed', 'reasons', 'contrast', 'cap_small', 'retention',
    'edge'} and keeps it as c.checks. reasons names each gate that failed:

    'cap' (the capitals are under 12 px tall at 168x94, or 8 px on a short's 94x168), 'contrast' (the letters
    against what is around them, WCAG 4.5), 'retention' (the letters' edges are lost at 168x94), 'badge',
    'bar' and 'icons' (words or a face under YouTube's duration badge, progress bar or hover icons), 'margin',
    'band' (a short's words outside the part every crop keeps), 'face' (words on the host's face), 'subject'
    (words over the picture's subject, or over too much of its detail, or a picture with no subject at all),
    'sharpness', 'luma' (too dark, too bright or too much black) and 'edge'.
    relaxed lowers the contrast gate to 3.0, for when nothing passes; the size and place gates never relax.

    A fear thumbnail (c.notes['genre']) has its own light gates (light_reasons: darker allowed, one lit subject
    'lit'), its red key word is held to RED_CONTRAST, and one with no words skips the gates about words.
    """
    width, height = c.image.size
    notes, reasons = c.notes, []
    fear, wordless = notes.get('genre') == 'fear', bool(notes.get('wordless'))
    short = bool(notes.get('short', height > width))
    pixels = np.asarray(c.image.convert('RGB'))
    scale = (94 if short else SMALL) / width
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    # 1. The capitals at the size of a phone's list.
    small_mask = cv2.resize(c.text_mask, small_size, interpolation=cv2.INTER_AREA)
    rows = notes.get('rows') or [(c.text_box[1], c.text_box[3])]
    caps = []
    for top, bottom in rows:
        band = small_mask[max(0, math.floor(top * scale)):max(1, math.ceil(bottom * scale))]
        caps.append(int((band.max(axis=1) >= 96).sum()) if band.size else 0)
    cap_small = min(caps) if caps else 0
    if cap_small < (SMALL_CAP_SHORT if short else SMALL_CAP) and not wordless:
        reasons.append('cap')
    # 2. The letters against a 6 px ring of what is just outside their outline.
    outline = notes.get('outline')
    if outline is None:
        on_picture = np.where(notes['box'] > 127, 0, c.text_mask) if notes.get('box') is not None else c.text_mask
        reach = int(notes.get('stroke', 0))
        outline = on_picture
        if reach:
            outline = cv2.dilate(on_picture, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
    fills = notes.get('fills', [WHITE])
    contrast = contrast_ratio(notes.get('on_box', INK), notes.get('accent', YELLOW))  # On the box, when every word is on one.
    red_ok, white_gate = True, True
    if fills and outline.any():
        ring_width = max(2, round(6 * width / 1920))
        wider = cv2.dilate(outline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1)))
        ring = (wider > 127) & (outline < 24)
        if notes.get('box') is not None:
            ring &= notes['box'] < 24
        around = np.median(pixels[ring], axis=0) if ring.any() else np.float64(GRAD)
        if fear:  # White words keep the 4.5 gate; the red (accent) word is held to RED_CONTRAST.
            key = tuple(notes.get('accent') or RED)
            whites = [fill for fill in fills if tuple(fill) != key]
            red = contrast_ratio(key, around)
            red_ok = len(whites) == len(fills) or notes.get('red') is None or red_reads(
                pixels, notes['red'], c.text_mask, int(notes.get('stroke', 0)), width, colour=key)
            white_gate = bool(whites)  # A single red word has only the red gate.
            contrast = min(contrast_ratio(fill, around) for fill in whites) if whites else red
        else:
            contrast = min(contrast_ratio(fill, around) for fill in fills)
    if ((white_gate and contrast < (RELAXED_CONTRAST if relaxed else CONTRAST)) or not red_ok) and not wordless:
        reasons.append('contrast')
    # 3. Do the letters' edges survive the picture at that size? Compared with the words alone on charcoal.
    x0, y0, x1, y1 = c.text_box
    pad = max(8, round(0.01 * width))
    region = (max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad))
    retention = 0.0
    if region[2] > region[0] and region[3] > region[1]:
        cut = (slice(region[1], region[3]), slice(region[0], region[2]))
        alone = np.full((region[3] - region[1], region[2] - region[0], 3), GRAD, np.float32)
        ink = (outline[cut].astype(np.float32) / 255)[..., None]
        alone = alone * (1 - ink) + np.float32(INK) * ink
        if notes.get('box') is not None:
            box = (notes['box'][cut].astype(np.float32) / 255)[..., None]
            alone = alone * (1 - box) + np.float32(notes.get('accent', YELLOW)) * box
        letters = (c.text_mask[cut].astype(np.float32) / 255)[..., None]
        on_box = notes['box'][cut] > 127 if notes.get('box') is not None else np.zeros(letters.shape[:2], bool)
        alone = alone * (1 - letters) + np.where(on_box[..., None], np.float32(notes.get('on_box', INK)), np.float32(WHITE)) * letters
        tiny = (max(2, round((region[2] - region[0]) * scale)), max(2, round((region[3] - region[1]) * scale)))
        seen = _edges(cv2.resize(cv2.cvtColor(pixels[cut], cv2.COLOR_RGB2GRAY), tiny, interpolation=cv2.INTER_AREA))
        alone = cv2.cvtColor(alone.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        wanted = _edges(cv2.resize(alone, tiny, interpolation=cv2.INTER_AREA))
        size = float(np.linalg.norm(seen) * np.linalg.norm(wanted))
        retention = float((seen * wanted).sum() / size) if size > 1e-6 else 0.0
    if retention < RETENTION and not wordless:
        reasons.append('retention')
    # 4. Clear of YouTube's own badges, the margins, the host's face and the picture's subject.
    text, face = c.text_box, c.face_box
    if wordless:  # No words to place: only the face must stay clear of YouTube's badges.
        if face is not None:
            if _overlap(face, (0.80 * width, 0.83 * height, width, height)) > 0:
                reasons.append('badge')
            if _overlap(face, (0.86 * width, 0, width, 0.12 * height)) > 0:
                reasons.append('icons')
        if notes.get('even', 0.0) >= EVEN:
            reasons.append('subject')
    elif short:
        if text[0] < 0.04 * width or text[2] > 0.96 * width:
            reasons.append('margin')
        if text[1] < 0.15 * height or text[3] > 0.75 * height:
            reasons.append('band')
    else:
        for box in (text, face):
            if box is None:
                continue
            if _overlap(box, (0.80 * width, 0.83 * height, width, height)) > 0:
                reasons.append('badge')
            if box[3] > 0.88 * height:
                reasons.append('bar')
            if _overlap(box, (0.86 * width, 0, width, 0.12 * height)) > 0:
                reasons.append('icons')
        if text[0] < 0.04 * width or text[1] < 0.04 * height or text[2] > 0.96 * width or text[3] > 0.96 * height:
            reasons.append('margin')
        if any(_overlap(text, box) > 0 for box in notes.get('faces') or ([face] if face else [])):
            reasons.append('face')
        area = max(1.0, (text[2] - text[0]) * (text[3] - text[1]))
        if (notes.get('subject') and _overlap(text, notes['subject']) / area > 0.08) or notes.get('under', 0.0) > UNDER:
            reasons.append('subject')
        if c.layout != 'card' and notes.get('even', 0.0) >= EVEN:  # The card's number is a subject of its own.
            reasons.append('subject')
    # 5. A crisp subject. A plain coloured background has none to be crisp.
    sharp = notes['sharp'] if 'sharp' in notes else sharpness(c.image, notes.get('subject'))
    if c.source.kind != 'gradient' and sharp < SHARPNESS:
        reasons.append('sharpness')
    # 6. Not a dark smudge and not washed out.
    luma = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    if fear:
        # The host is his own lit subject, and a plain background has none to light.
        reasons += light_reasons(luma, 'fear', plate=np.asarray((c.plate or c.image).convert('L')), picture=notes.get('picture'),
                                 text_box=None if wordless else c.text_box,
                                 silhouette=bool(c.source.seen.get('duotone')) or c.source.kind in ('host', 'gradient'))
    elif not LUMA[0] <= float(luma.mean()) <= LUMA[1] or float((luma < 12).mean()) >= DARK_SHARE:
        reasons.append('luma')
    # 7. An edge that does not melt into the dark page.
    thin_y, thin_x = max(1, round(height * 0.02)), max(1, round(width * 0.02))
    sides = [float(side.mean()) for side in (luma[:thin_y], luma[-thin_y:], luma[:, :thin_x], luma[:, -thin_x:])]
    if sum(side < EDGE_DARK for side in sides) >= 3 and min(sides) < EDGE_FLOOR - 0.5:
        reasons.append('edge')
    reasons = list(dict.fromkeys(reasons))
    # The first line is what is read first: on the data card it is the number, set larger than the rest.
    c.checks = {'passed': not reasons, 'reasons': reasons, 'contrast': round(contrast, 2), 'cap_small': cap_small,
                'cap_first': caps[0] if caps else 0,
                'retention': round(retention, 3), 'edge': round(min(sides), 1), 'sharpness': round(sharp, 1),
                'luma': round(float(luma.mean()), 1)}
    return c.checks


def _at_width(grey: np.ndarray, width: int = 480) -> np.ndarray:
    """Grey pixels as float32, made width wide (by area) when wider: what the light measures are made at."""
    grey = np.asarray(grey, np.float32)
    if grey.shape[1] > width:
        grey = cv2.resize(grey, (width, max(1, round(width * grey.shape[0] / grey.shape[1]))), interpolation=cv2.INTER_AREA)
    return grey


def seen_grey(image: Image.Image, lift_to: float = FEAR_LIFT_TO) -> np.ndarray:
    """A picture's grey pixels at 480 wide, lifted as grade lifts a dim one (lift_curve, judged on the free right
    half) but without the shade for the words: the picture as a viewer sees it. float32."""
    grey = _grey(image, 480)
    small = _grey(image, 160)
    mean = float(small[:, small.shape[1] // 2:].mean())
    if lift_to and mean < lift_to:
        grey = np.asarray(lift_curve(min(LIFT_MOST, lift_to / max(mean, 4.0))), np.uint8)[grey]
    return grey.astype(np.float32)


def standout(grey: np.ndarray) -> np.ndarray:
    """The largest connected part of a picture (grey pixels, 0-255) that stands out from what is around it: smoothed
    (STANDOUT_SMOOTH of the width), it is STANDOUT_RISE brighter than the picture blurred wide (STANDOUT_WIDE).
    A boolean mask at the picture's size, empty when nothing stands out. Measured on _at_width's pixels."""
    grey = np.asarray(grey, np.float32)
    width = grey.shape[1]
    smooth = cv2.GaussianBlur(grey, (0, 0), max(0.5, STANDOUT_SMOOTH * width))
    wide = cv2.GaussianBlur(grey, (0, 0), max(1.0, STANDOUT_WIDE * width))
    mask = (smooth > wide + STANDOUT_RISE).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros(grey.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def light_reasons(luma: np.ndarray, genre: str = 'explainer', *, plate: np.ndarray | None = None,
                  text_box: tuple | None = None, silhouette: bool = False, picture: np.ndarray | None = None) -> list[str]:
    """The light gates on a thumbnail's grey pixels (0-255): ['luma'] when it is too dark, too bright or too
    much of it black; for fear also ['lit'] when no subject in it is lit.

    An explainer needs a mean of LUMA and less than DARK_SHARE black. A fear thumbnail may be darker (FEAR_LUMA,
    FEAR_DARK_SHARE), but its picture before the words (plate, by default luma itself) must have one clear, lit
    subject, with the centre of that light outside the words (text_box, in luma's pixels): LIT_SHARE of it
    brighter than LIT_LEVEL; or a small bright source (a candle: LIT_CORE_SHARE brighter than LIT_CORE and
    LIT_GLOW_SHARE brighter than LIT_LEVEL), its core then being what must stay clear of the words; or, in a
    night picture with nothing that bright, one part of it that stands out from the night around it (standout,
    STANDOUT_BLOB), measured on the picture as seen without the shade for the words (picture: seen_grey, by
    default the plate). A light
    that is only itself (a bare lamp or glare: BLOWN_PART, BLOWN_MOST) is no lit subject.
    A duotone silhouette is a dark shape against its two tones and is not asked for a lit subject (silhouette is
    also set for the host's own picture and for a plain background).
    """
    reasons = []
    if genre != 'fear':
        if not LUMA[0] <= float(luma.mean()) <= LUMA[1] or float((luma < 12).mean()) >= DARK_SHARE:
            reasons.append('luma')
        return reasons
    if not FEAR_LUMA[0] <= float(luma.mean()) <= FEAR_LUMA[1] or float((luma < 12).mean()) >= FEAR_DARK_SHARE:
        reasons.append('luma')
    if silhouette:
        return reasons
    base = luma if plate is None else plate
    small = _at_width(base if picture is None else picture)
    lit = base > LIT_LEVEL
    blob = standout(small)
    blown = float((cv2.GaussianBlur(small, (0, 0), 1.0) > BLOWN).mean())
    if blown >= BLOWN_MOST or (blown > 0 and blown >= BLOWN_PART * max(float(lit.mean()), float(blob.mean()))):
        reasons.append('lit')  # The lamp, the bulb or the glare is all there is: nothing is lit by it.
        return reasons
    if float(lit.mean()) < LIT_SHARE:
        # A small bright source (a candle, a lantern, a lit window) lights its subject with less: its core and
        # what it lights must both be there (LIT_CORE_SHARE, LIT_GLOW_SHARE), and the core is what is placed.
        core = base > LIT_CORE
        if float(core.mean()) >= LIT_CORE_SHARE and float(lit.mean()) >= LIT_GLOW_SHARE:
            lit = core
        elif float(blob.mean()) >= STANDOUT_BLOB:
            lit = blob  # A night subject: lit against the night around it, and that is what is placed.
        else:
            reasons.append('lit')
            return reasons
    if text_box is not None and text_box[2] > text_box[0]:
        rows, columns = np.nonzero(lit)
        scale = luma.shape[1] / lit.shape[1]
        x, y = float(columns.mean()) * scale, float(rows.mean()) * scale
        if text_box[0] <= x <= text_box[2] and text_box[1] <= y <= text_box[3]:
            reasons.append('lit')
    return reasons


def settle(src: Source, idea: dict, layout: str, *, host: Source | None = None, size: tuple = SIZE,
           relaxed: bool = False, genre: str = 'explainer') -> Composite | None:
    """Compose and check. A thumbnail that fails only on contrast is drawn again with a stronger darkening,
    and once more with the key word on a yellow box. Returns the last try, passed or not."""
    tries = ({}, {'alpha': STRONG_ALPHA, 'reach': STRONG_REACH}, {'alpha': STRONG_ALPHA, 'reach': STRONG_REACH, 'boxed': True})
    made = None
    for options in tries[2:] if relaxed else tries:
        if size[1] > size[0]:
            options = {key: value for key, value in options.items() if key != 'reach'}
        if genre == 'fear':
            options = {**options, 'genre': 'fear'}
        made = compose(src, idea, layout, host=host, size=size, **options)
        if made is None or check(made, relaxed)['passed'] or made.checks['reasons'] != ['contrast']:
            break
    return made


# ----- scoring and picking -------------------------------------------------------------------------------

def _z(values: list[float]) -> list[float]:
    spread = float(np.std(values))
    return [(value - float(np.mean(values))) / spread if spread > 1e-6 else 0.0 for value in values]


def small_clarity(c: Composite) -> float:
    """Does the subject stand out at 168x94? Its contrast there, and its detail against the rest, 0 to 1."""
    picture = c.plate or c.image
    grey = cv2.resize(np.asarray(picture.convert('L')), (SMALL, 94), interpolation=cv2.INTER_AREA).astype(np.float32)
    box = c.notes.get('subject') or (0.55 * c.image.width, 0, c.image.width, c.image.height)
    x0, x1 = (min(SMALL, max(0, round(value * SMALL / c.image.width))) for value in (box[0], box[2]))
    y0, y1 = (min(94, max(0, round(value * 94 / c.image.height))) for value in (box[1], box[3]))
    inside = np.zeros(grey.shape, bool)
    inside[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)] = True
    if inside.all() or not inside.any():
        return 0.0
    detail = np.abs(cv2.Laplacian(grey, cv2.CV_32F))
    ratio = float(detail[inside].mean()) / max(1e-3, float(detail[~inside].mean()))
    return float(np.clip(0.5 * min(1.0, float(grey[inside].std()) / 255 / 0.22) + 0.5 * min(1.0, ratio / 2.5), 0, 1))


CUT_BEHIND = 0.10  # Per point story_reals put a photo's cut behind the idea's best: half a bomber led before the whole one.


def score(cands: list[Composite], matcher=None, subject: str = '') -> None:
    """Give every thumbnail a score (c.score), comparing them with each other.

    With a matcher (fit.Matcher) the picture's fit to the idea's thing (scene_thing) and its look weigh most.
    What was already measured on the picture itself (_ranked, paint_sources) counts too: a painted or video
    picture known not to show its scene (SCENE_FIT) loses MISFIT, one known to show the title's subject
    (title_subject, SUBJECT_FIT) gains SUBJECT_BONUS. Without a matcher, or when it fails, only what can be
    measured counts: how clearly the subject and the words read when small, and colour.
    """
    if not cands:
        return
    fear = cands[0].notes.get('genre') == 'fear'  # A fear thumbnail: lit-in-darkness wording, no colour bonus.
    plates = [c.plate or c.image for c in cands]
    fit_z = look_z = None
    if matcher is not None:
        try:
            wanted = [_wanted(c.idea) for c in cands]
            looks = [FEAR_GOOD, FEAR_BAD] if fear else ['a sharp, bright photo of one clear subject', 'a dark, blurry, cluttered photo']
            texts = list(dict.fromkeys(wanted)) + looks + ['a photo full of text']
            table = np.asarray(matcher.logits(plates, texts), np.float64)
            fit_z = _z([float(table[row, texts.index(text)]) for row, text in enumerate(wanted)])
            look_z = _z([float(table[row, -3] - max(table[row, -2], table[row, -1])) for row in range(len(cands))])
        except Exception:
            log.exception('The clip checker could not score the thumbnails')
            _free_memory()
            fit_z = look_z = None
    for index, c in enumerate(cands):
        checks = c.checks or {}
        floor = SMALL_CAP_SHORT if c.notes.get('short') else SMALL_CAP
        # The card sets the words under its number smaller on purpose: its size is the number's (the gate
        # still holds every line to the floor).
        size = checks.get('cap_first', checks.get('cap_small', 0)) if c.layout == 'card' else checks.get('cap_small', 0)
        legible = (min(float(checks.get('contrast', 0)), 10) / 10 * 0.5
                   + float(np.clip((float(size) - floor) / 8, 0, 1)) * 0.5)
        if c.notes.get('wordless'):
            legible = 0.5  # Nothing to read, nothing lost when small.
        colour = 0.0 if fear else 0.05 * min(1.0, colourfulness(plates[index]) / 100)
        measured = 0.20 * small_clarity(c) + 0.15 * legible + colour
        if fit_z is None:
            total = measured / (0.35 if fear else 0.40)  # The measured terms alone, at their full weight.
        else:
            total = 0.35 * fit_z[index] + 0.20 * look_z[index] + measured
            if c.source.seen.get('people'):   # It is of the story's people, not of the thing in the idea's scene.
                total = 0.35 * max(0.6, fit_z[index]) + 0.20 * max(0.0, look_z[index]) + measured
        known = c.source.seen.get('logits', {})
        fit = known.get(_wanted(c.idea))
        if c.source.kind in ('paint', 'gallery') and not c.source.seen.get('people') and fit is not None and fit < SCENE_FIT and not c.source.seen.get('close_call'):
            total -= MISFIT  # It was measured: this picture does not show what the idea is about.
        elif c.source.seen.get('size_miss'):
            total -= MISFIT  # Its thing, at the wrong size (paint_sources' last resort).
        if subject and c.source.kind not in ('host', 'gradient') and known.get(f'a photo of {subject}', -math.inf) >= SUBJECT_FIT:
            total += SUBJECT_BONUS
        rank = c.idea.get('rank', 0)
        total += 0.15 if rank == 0 else 0.05 if rank == 1 else 0.0  # Claude put its best idea first.
        if fear and bare_figure(c.notes.get('text') or c.idea.get('text', '')):
            total -= BARE_FIGURE  # "4 YEARS" of what?
        if fear and c.source.kind == 'archive' and c.idea.get('style') in ('clue', 'object', 'place'):
            total += REAL_BONUS  # A real photo or page of the case before a painting of it.
        if c.source.seen.get('people'):   # A face pulls when it can be seen: the bonus grows with its size.
            total += PEOPLE_BONUS * float(np.clip((float(c.source.seen.get('tall', PEOPLE_CLEAR)) - PEOPLE_TALL) / (PEOPLE_CLEAR - PEOPLE_TALL), 0.0, 1.0))
        total -= CUT_BEHIND * min(4.0, float(c.source.seen.get('behind') or 0.0))
        total -= 0.05 * bool(c.idea.get('title_overlap')) + 0.10 * bool(c.notes.get('busy_left'))
        c.score = round(float(total), 4)


def pick(cands: list[Composite], n: int = 3, face_first: bool = False) -> list[Composite]:
    """The thumbnails to save, best first. Each next one tests another idea on another picture (from another
    clip when there is one) and layout; when there is none, another wording is enough; when there is none of
    those either, fewer are returned.
    face_first (the presenter look) lets a thumbnail with the host win a near tie, so the channel keeps one face:
    his photograph alone, or beside a picture (the split), whichever scored higher.
    A fear video's thumbnails are picked by fear_pick."""
    if cands and cands[0].notes.get('genre') == 'fear':
        return fear_pick(cands, n, face_first=face_first)
    ranked = sorted(cands, key=lambda c: -c.score)
    if not ranked:
        return []
    first = ranked[0]
    if face_first:
        first = next((c for c in ranked if c.idea.get('style') in ('face', 'host_evidence')
                      and (c.source.kind == 'host' or c.layout == 'split')
                      and c.score >= ranked[0].score - 0.10), first)
    chosen = [first]

    def words(c: Composite) -> str:
        return c.notes.get('text') or c.idea.get('text', '')

    def picture(c: Composite):
        # Two frames of one clip look alike at a glance: a test between them would test the words only.
        return (c.source.kind, c.source.clip_id) if c.source.clip_id else id(c.source)

    while len(chosen) < n:
        fresh = [c for c in ranked if all(c is not other and words(c) != words(other) for other in chosen)]
        other = [c for c in fresh if all((c.layout, id(c.source)) != (other.layout, id(other.source))
                                         and c.idea.get('text') != other.idea.get('text') for other in chosen)]
        new = [c for c in other if all(picture(c) != picture(earlier) for earlier in chosen)]
        if not (other or fresh):
            break
        chosen.append((new or other or fresh)[0])
    return chosen


def bare_figure(text: str) -> bool:
    """Are these fear thumbnail words a figure with only its unit ("4 YEARS", "UP TO 73 YEARS"), saying nothing
    of what it counts? A time ("3:17 AM"), a date ("DEC 1900") or a figure with a noun ("3 KEEPERS") is not."""
    words = QUALIFIED.sub('', str(text or '').upper()).split()
    figures = [word for word in words if re.search(r'\d', word)]
    return bool(figures) and not any(':' in word for word in figures) and all(
        word in BARE_UNITS for word in words if word not in figures)


def shot_kinds(cands: list[Composite], matcher) -> None:
    """Note the kind of shot of every fear thumbnail (c.notes['shot']): 'host' when he is in it, else the clip
    checker's best of SHOT_KINDS for its picture. Nothing is noted without a checker or when it fails."""
    if matcher is None:
        return
    pictures = [c for c in cands if not with_host(c) and c.source.kind != 'gradient']
    try:
        table = _logits(list({id(c.source): c.source for c in pictures}.values()), list(SHOT_KINDS.values()), matcher)
    except Exception:
        log.exception('The clip checker could not tell the shots of the thumbnails apart')
        _free_memory()
        return
    rows = {id(source): row for source, row in zip({id(c.source): c.source for c in pictures}.values(), table)}
    for c in cands:
        if with_host(c):
            c.notes['shot'] = 'host'
        elif c.source.seen.get('people'):
            c.notes['shot'] = 'face' if len(c.source.seen['faces']) <= 2 else 'people'
        elif id(c.source) in rows:
            c.notes['shot'] = list(SHOT_KINDS)[int(np.argmax(rows[id(c.source)]))]


def with_host(c: Composite) -> bool:
    """Is the host in this thumbnail (his photograph, or beside a picture)?"""
    return c.source.kind == 'host' or c.layout in HOST_LAYOUTS


def weak(c: Composite) -> bool:
    """A thumbnail with no real reason to be picked when another is there: a plain background (no picture at
    all) or a score below zero (worse than the average candidate on fit, look and legibility).
    A fear thumbnail with words that reach less than FEAR_PICK_CONTRAST is weak too: it passed the gates, but
    reads grey on grey in a phone's list."""
    flat = (c.notes.get('genre') == 'fear' and not c.notes.get('wordless')
            and float((c.checks or {}).get('contrast', math.inf)) < FEAR_PICK_CONTRAST)
    return c.source.kind == 'gradient' or c.score < 0 or flat


def fear_pick(cands: list[Composite], n: int = 3, face_first: bool = False) -> list[Composite]:
    """pick for a fear video. The host is on one thumbnail at most: three videos whose every test led with him
    looked like one video. A weak thumbnail (weak: a plain background, or a negative score) is never picked
    while a strong one can still be: after the strong ones with new words, a strong one with words already
    used is drawn on another picture with no host (a test of the picture), and only then a weak one with new
    words on a new picture. A plain background never takes a place after the first: with nothing else left,
    fewer than n are returned. With no strong one at all, the best weak one alone.
    face_first lets a thumbnail with the host lead when it is within 0.10 of the best, as in pick.
    At each of those steps a thumbnail of a kind of shot not yet picked (c.notes['shot'], shot_kinds: a lamp
    still life, a wide place, a room, an object, the host) goes before one of a kind already picked: five warm
    lamp still lifes in nine thumbnails made three videos look alike (judged on r6). Words already picked are
    drawn again only on another kind of shot.
    A thumbnail with words goes before one without at every step, and leads whenever one with words is strong:
    the Mary Celeste rehearsal led, and ended, with a wordless silhouette. With no strong one at all, the weak
    real pictures are picked the same way (only a plain background alone is returned alone)."""
    ranked = sorted(cands, key=lambda c: -c.score)
    strong = [c for c in ranked if not weak(c)] or [c for c in ranked if c.source.kind != 'gradient']
    if not strong:
        return ranked[:1]
    first = next((c for c in strong if not c.notes.get('wordless')), strong[0])
    # The strongest honest idea leads when it is close (FIRST_IDEA_MARGIN): a date alone is a weaker click.
    first = next((c for c in strong if c.idea.get('rank') == 0 and not c.notes.get('wordless')
                  and c.score >= first.score - FIRST_IDEA_MARGIN), first)
    if face_first:
        first = next((c for c in strong if c.idea.get('style') in ('face', 'host_evidence') and with_host(c)
                      and not c.notes.get('wordless') and c.score >= first.score - 0.10), first)
    chosen = [first]

    def words(c: Composite) -> str:
        return c.notes.get('text') or c.idea.get('text', '')

    def picture(c: Composite):
        return (c.source.kind, c.source.clip_id) if c.source.clip_id else id(c.source)

    while len(chosen) < n:
        hosted = any(with_host(c) for c in chosen)
        left = [c for c in strong if c not in chosen and not (hosted and with_host(c))]
        fresh = [c for c in left if all(words(c) != words(other) for other in chosen)]
        new = [c for c in fresh if all(picture(c) != picture(other) for other in chosen)]
        again = [c for c in left if not with_host(c) and all(picture(c) != picture(other) for other in chosen)]
        # Words used already are a test of the picture only when it is another kind of shot: "4 YEARS" on a
        # second candle beside a second bed read as the same thumbnail twice (judged on r7).
        again = [c for c in again if c.notes.get('shot') is None or all(
            c.notes.get('shot') != other.notes.get('shot') for other in chosen if words(other) == words(c))]
        # Only then a weak one, and never a plain background: a real picture with new words, the best left.
        late = [c for c in ranked if c not in chosen and c.source.kind != 'gradient' and not (hosted and with_host(c))
                and all(words(c) != words(other) and picture(c) != picture(other) for other in chosen)]
        # And last a weak one with words already used, on another picture and another kind of shot (as again).
        last = [c for c in ranked if c not in chosen and c.source.kind != 'gradient' and not with_host(c)
                and all(picture(c) != picture(other) for other in chosen)
                and (c.notes.get('shot') is None or all(c.notes.get('shot') != other.notes.get('shot')
                                                        for other in chosen if words(other) == words(c)))]
        found = (new or fresh or again or late or last)
        if not found:
            break
        found = [c for c in found if not c.notes.get('wordless')] or found
        kinds = {c.notes.get('shot') for c in chosen} - {None}
        chosen.append(next((c for c in found if c.notes.get('shot') not in kinds), found[0]))
    return chosen


def _jpeg(image: Image.Image, quality: int, lean: bool = True) -> bytes | None:
    data = io.BytesIO()
    try:
        image.save(data, 'JPEG', quality=quality, subsampling=0, optimize=lean, progressive=lean)
    except OSError:  # Pillow packs a lean JPEG in one piece, and gives up on a picture too detailed for that.
        return None
    return data.getvalue()


def save_jpeg(image: Image.Image, path: Path, max_bytes: int = 1_900_000) -> Path:
    """Save at the best quality that stays under YouTube's 2 MB limit for thumbnails, with full colour detail."""
    image, quality = image.convert('RGB'), 92
    data = _jpeg(image, quality)
    while (data is None or len(data) > max_bytes) and quality > 76:
        quality -= 4
        data = _jpeg(image, quality)
    if data is None:
        data = _jpeg(image, quality, lean=False)
    if data is None:
        raise OSError(f'{Path(path).name} could not be saved as a JPEG.')
    if len(data) > max_bytes:
        log.warning('%s is %d bytes, over the %d wanted', Path(path).name, len(data), max_bytes)
    Path(path).write_bytes(data)
    return Path(path)


# ----- the whole job -------------------------------------------------------------------------------------

def _ranked(pool: list[Source], idea: dict, matcher, turn: int, *, text: str | None = None,
            subject: str = '') -> tuple[list[Source], float | None]:
    """The pictures that fit an idea, best first, and the best one's fit (None without a matcher).

    text is what they are checked against (by default the idea's scene, or its words and payoff). With a
    subject (title_subject), the pictures that show it (SUBJECT_FIT) come first among those that show the
    scene (SCENE_FIT), and among those that do not."""
    if not pool:
        return [], None
    if matcher is not None:
        try:
            wanted = text or idea.get('scene') or f"{idea.get('text', '')} {idea.get('payoff', '')}"
            asked = [wanted, f'a photo of {subject}'] if subject else [wanted]
            table = _logits(pool, asked, matcher)
            fits = table[:, 0]
            shows = table[:, 1] >= SUBJECT_FIT if subject else np.zeros(len(pool), bool)
            order = sorted(range(len(pool)), key=lambda index: (-int(bool(subject) and fits[index] >= SCENE_FIT),
                                                               -int(shows[index]), -fits[index]))
            return [pool[index] for index in order], float(fits.max())
        except Exception:
            log.exception('The clip checker could not rank the pictures')
            _free_memory()
    ordered = sorted(pool, key=lambda source: -source.pre)
    turn %= len(ordered)
    return ordered[turn:] + ordered[:turn], None  # Without a matcher each idea starts from a different picture.


def _no_people(source: Source, matcher, hands: bool = True) -> bool:
    """A painted picture behind a number or an object must not show a face (only the host shows his), and
    behind an object no hands either: painted hands come out wrong most often."""
    if source.kind not in ('paint', 'gallery'):
        return True
    if _faces_of(source):
        return False
    if matcher is not None and hands:
        try:
            hands, thing = np.asarray(matcher.logits([source.image], ['a photo of human hands', 'a photo of an object']))[0]
            return float(hands) - float(thing) <= 2.0
        except Exception:
            _free_memory()
    return True


def _jobs(ideas: list[dict], picks: list[list[Source]], hosts: list[Source], studio: bool, mood: str | None) -> list[tuple]:
    """What to draw: (picture, idea, layout, host) for each idea's main layout, then each one's second layout."""
    main, second = [], []
    host = hosts[0] if hosts else None
    plain = None
    for idea, pictures in zip(ideas, picks):
        style = idea['style']
        if not pictures and (style != 'face' or host is None or not studio):
            plain = plain or gradient_source(mood)
            pictures = [plain]
        if not studio:
            first, other = {'face': ('frame', 'frame-zoom'), 'number': ('card', 'frame')}.get(style, ('frame-zoom', 'frame'))
            main += [(picture, idea, first, None) for picture in pictures]
            second += [(picture, idea, other, None) for picture in pictures]
        elif style == 'face':
            # His photograph only: a clip's still frame can catch him mid-blink, and no check can see that.
            main += ([(person, idea, 'host', None) for person in hosts[:1]]
                     or [(picture, idea, 'picture', None) for picture in pictures])
            second += [(picture, idea, 'split', host) for picture in pictures if host and picture.kind != 'gradient']
        elif style == 'number':
            main += [(picture, idea, 'card', None) for picture in pictures]
            second += [(picture, idea, 'split', host) for picture in pictures if host and picture.kind != 'gradient']
            second += [(host, idea, 'host', None)] if host and pictures[0].kind == 'gradient' else []
        else:
            main += [(picture, idea, 'picture', None) for picture in pictures]
            # With no picture at all, the host carries this idea too.
            second += [(host, idea, 'host', None)] if host and pictures[0].kind == 'gradient' else []
    return (main + second)[:MAX_COMPOSITES]


def long_candidates(*, plan: dict, chapters: list[dict], starts: list[float], studio: bool, work: Path,
                    shown: list[dict], cover: dict | None, painter=None, matcher=None, stop=None,
                    real=()) -> list[Composite]:
    """Every thumbnail drawn for a finished long video, each checked (c.checks) and, if it passed, scored.

    The arguments are make_long_thumbnails'. This is the whole designer without the choosing and saving, so
    that scripts/thumb_preview.py can show every candidate with its score or the reason it was turned down.
    A fear plan (genre.of) is drawn by fear_candidates. real are the real archive pictures a thumbnail may be
    built on (real_sources): they join the video's own pictures, and are ranked with them.
    """
    if genres.of(plan) == 'fear':
        return fear_candidates(plan=plan, chapters=chapters, starts=starts, studio=studio, work=work, shown=shown,
                               cover=cover, painter=painter, matcher=matcher, stop=stop, real=real)
    font(64)
    ideas = ideas_for(plan, chapters, starts)
    subject = title_subject(plan, chapters) if matcher is not None else ''
    hosts, pools = [], []
    reals = real_sources(real) if real else []
    if studio:
        hosts = host_sources(limit=1)  # His photograph; a clip's frame only when it is missing.
        shots = gallery(Path(work), wanted={idea['chapter'] for idea in ideas}) + reals
        for turn, idea in enumerate(ideas):
            same = [source for source in shots if source.chapter == idea['chapter']]
            pools.append(_ranked(same or shots, idea, matcher, turn, text=_wanted(idea), subject=subject))
        # New pictures: always for the 'object' idea, and for a number none of the video's pictures fits. Never
        # for the face: the host carries it, and a picture beside him must show no face (THUMB_NEGATIVE_EXTRA),
        # so a person painted for it could never show its scene and would only spend the painting time.
        needs = [index for index, idea in enumerate(ideas) if idea['style'] == 'object']
        needs += [index for index, (pictures, fit) in enumerate(pools) if index not in needs and ideas[index]['style'] != 'face'
                  and (not pictures or (fit is not None and fit < SCENE_FIT))]
        paints = paint_sources(painter, ideas, needs, stop=stop, matcher=matcher, subject=subject)
        # Who the title is about (Napoleon), when the video's pictures show him: those pictures may stand behind
        # any idea, from whatever chapter they are in. Looked for after the painting, whose time is counted.
        if subject and matcher is not None:
            everything = shots + subject_sources(Path(work), shots, matcher, subject)
            try:
                shows = _logits(everything, [f'a photo of {subject}'], matcher)[:, 0] if everything else []
                famous = [source for source, value in zip(everything, shows) if value >= SUBJECT_FIT]
            except Exception:
                log.exception('The clip checker could not look for the title subject')
                _free_memory()
                famous = []
            for turn, (idea, (pictures, fit)) in enumerate(zip(ideas, pools)):
                more = [source for source in famous if source not in pictures]
                if more:
                    pools[turn] = (_ranked(pictures + more, idea, matcher, turn, text=_wanted(idea), subject=subject)[0], fit)
        picks = []
        for index, (idea, (pictures, _)) in enumerate(zip(ideas, pools)):
            painted = [source for source in paints if source.owner == index]
            mine = painted + pictures
            if idea['style'] != 'face':  # Only the host shows his face: a second one would compete with the words.
                mine = [source for source in mine[:6] if _no_people(source, matcher, idea['style'] == 'object')] or mine[:1]
            # With new pictures, one of the video's own too, should neither of them make a readable thumbnail.
            picks.append(mine[:2] + [source for source in mine[2:] if source.kind != 'paint'][:1] if painted else mine[:2])
    else:
        frames = frames_from_clips(shown, cover=cover) + reals
        look = 'a close-up photo of a person with a clear emotional expression'
        picks = []
        for turn, idea in enumerate(ideas):
            ranked = _ranked(frames, {**idea, 'scene': f'{look}, {idea.get("scene", "")}'} if idea['style'] == 'face' else idea,
                             matcher, turn)[0]
            if idea['style'] == 'face' and frames and _finder():
                # A face hook on a frame with nobody in it points at nothing: frames with a clear face only,
                # and with none the idea is tried as an object instead.
                people = [source for source in ranked if any(face[3] >= FACE_TALL * source.image.height
                                                             for face in _faces_of(source))]
                if not people:
                    ideas[turn] = idea = {**idea, 'style': 'object'}
                    ranked = _ranked(frames, idea, matcher, turn)[0]
                ranked = people or ranked
            picks.append(ranked[:2])
    jobs = _jobs(ideas, picks, hosts, studio, plan.get('mood'))
    made = [c for c in (settle(source, idea, layout, host=host) for source, idea, layout, host in jobs) if c is not None]
    if not any(c.checks['passed'] for c in made):
        # Nothing passed: once more with the strongest darkening, the key word on a box and a lower contrast
        # gate. The size and the place of the words are never relaxed.
        again = [c for c in (settle(source, idea, layout, host=host, relaxed=True) for source, idea, layout, host in jobs)
                 if c is not None]
        made = again if any(c.checks['passed'] for c in again) else made
    score([c for c in made if c.checks['passed']], matcher, subject)
    return made


def _fear_mood(mood: str | None) -> str:
    """The palette of a fear thumbnail's plain background: the plan's fear mood, or what it falls back to."""
    if mood in PALETTES:
        return mood
    fallback = genres.MOOD_FALLBACK.get(mood or 'dread', 'mysterious')
    return fallback if fallback in PALETTES else 'mysterious' if 'mysterious' in PALETTES else 'chill'


def _stable(*parts) -> int:
    """A number that is the same for the same words on every run and every PC (Python's hash is not)."""
    return zlib.crc32('|'.join(str(part or '') for part in parts).encode('utf-8'))


def host_layout_for(plan: dict) -> str:
    """The host layout of a fear video (HOST_LAYOUTS), the same on every run for the same video."""
    return HOST_LAYOUTS[_stable(plan.get('keyword') or plan.get('title')) % len(HOST_LAYOUTS)]


def accent_of(plan: dict, idea: dict) -> tuple:
    """The accent of one fear thumbnail (FEAR_ACCENTS), the same on every run for the same video and idea."""
    return FEAR_ACCENTS[_stable(plan.get('keyword') or plan.get('title'), idea.get('style'), idea.get('text'))
                        % len(FEAR_ACCENTS)]


def _fear_jobs(ideas: list[dict], picks: list[list[Source]], hosts: list[Source], studio: bool, mood: str | None,
               host_layout: str = 'split') -> list[tuple]:
    """_jobs for fear recipes: 'host_evidence' is the host beside one piece of evidence (host_layout, one of
    HOST_LAYOUTS) and the evidence alone, the host by himself only when there is no evidence to show; 'clue'
    the card (its figure large, no box) or the words over its picture; and 'object', 'place' and 'silhouette'
    one picture. In the footage look every recipe is a frame (there is no host, and no stock face is used)."""
    main, second = [], []
    host = hosts[0] if hosts else None
    plain, third = None, []
    for idea, pictures in zip(ideas, picks):
        style, worded = idea['style'], bool(str(idea.get('text') or '').split())
        figure = worded and bool(re.search(r'\d', idea['text']))
        if not pictures and (style != 'host_evidence' or host is None or not studio):
            plain = plain or gradient_source(_fear_mood(mood))
            pictures = [plain]
        real = [picture for picture in pictures if picture.kind != 'gradient']
        if not worded and not real:
            continue  # A picture with no words and no picture is nothing at all.
        if not studio:
            first, other = ('card', 'frame') if style == 'clue' and figure else ('frame-zoom', 'frame')
            main += [(picture, idea, first, None) for picture in pictures]
            second += [(picture, idea, other, None) for picture in pictures]
        elif style == 'host_evidence':
            if host is not None and real:
                main += [(picture, idea, host_layout, host) for picture in real]
                # The next layout in turn, should the first cover the evidence or fail a check; and the evidence
                # alone, should the host already be on another thumbnail (fear_pick).
                other = HOST_LAYOUTS[(HOST_LAYOUTS.index(host_layout) + 1) % len(HOST_LAYOUTS)] \
                    if host_layout in HOST_LAYOUTS else host_layout
                second += [(picture, idea, other, host) for picture in real[:1]]
                third += [(picture, idea, 'picture', None) for picture in real]
                # And the host by himself, full frame: beside a grey picture he read smaller and flatter than alone
                # (judged on r6); the scores decide.
                third += [(host, idea, 'host', None)] if worded else []
            elif host is not None and worded:
                main += [(host, idea, 'host', None)]
            else:
                main += [(picture, idea, 'picture', None) for picture in pictures]
        elif style == 'clue':
            main += [(picture, idea, 'card' if figure else 'picture', None) for picture in pictures]
            second += [(picture, idea, 'picture', None) for picture in real if figure]
        else:
            main += [(picture, idea, 'picture', None) for picture in pictures]
            second += [(host, idea, 'host', None)] if host and worded and not real else []
    return (main + second + third)[:FEAR_COMPOSITES]


def one_light(ideas: list[dict]) -> list[dict]:
    """The fear ideas with a lamp, lantern or candle that a scene names only for its light (a part of the scene
    apart from the one with its thing) left out of every scene after the first that has one (LAMP), and cold
    moonlight said in its place (MOONLIGHT)."""
    lit, kept = False, []
    for idea in ideas:
        scene = str(idea.get('scene') or '')
        words = head_of(str(idea.get('thing') or '')).removeprefix(FEAR_ASK).split()
        parts = [part.strip() for part in scene.split(',')]
        own = [bool(words) and all(re.search(rf'\b{re.escape(word)}\b', part, re.I) for word in words) for part in parts]
        if lit:
            dropped = [part for part, mine in zip(parts, own) if LAMP.search(part) and not mine]
            if dropped:
                scene = ', '.join([part for part, mine in zip(parts, own) if mine or not LAMP.search(part)] + [MOONLIGHT])
                log.info('Fear scene "%s": its light (%s) left out, another picture of the video has one',
                         idea.get('text'), '; '.join(dropped))
        lit = lit or bool(LAMP.search(scene))
        kept.append({**idea, 'scene': scene})
    return kept


def _pictures_passed(made: list[Composite]) -> int:
    """How many different real pictures (not a plain background) are behind the thumbnails that passed."""
    return len({id(c.source) for c in made if c.checks.get('passed') and c.source.kind != 'gradient'})


def followed(plan: dict) -> str:
    """The name of the person a told story follows. A finished story keeps it in its own plan ({'plan': {'person': {'name'}}}), a planned one says it
    plainly: only the second was read, so no video ever knew whose face to lead with, and a group stood there instead (30 December 2026)."""
    story = plan.get('story') if isinstance(plan.get('story'), dict) else {}
    inner = story.get('plan') if isinstance(story.get('plan'), dict) else {}
    for person in (story.get('person'), inner.get('person')):
        name = person.get('name') if isinstance(person, dict) else person
        if isinstance(name, str) and name.strip():
            return name.strip()
    return ''


def people_jobs(plan: dict, ideas: list[dict], real, reals: list[Source], matcher, subject: str) -> list[tuple]:
    """The thumbnails of a told story with its own people on them (people_sources): the person it follows, then the group, then somebody
    else of it, with the story's two best wordings. Never words that accuse or that name a death (ACCUSES)."""
    worded = [idea for idea in ideas if str(idea.get('text') or '').split() and not ACCUSES.search(str(idea['text']))]
    if not plan.get('story') or not worded:
        return []
    behind = None
    plain = [source for source in reals if (source.record or {}).get('kind') not in PAGE_KINDS]
    if plain:
        behind = plain[0].image
        if matcher is not None and subject:
            try:
                behind = plain[int(np.argmax(_logits(plain, [f'a photo of {subject}'], matcher)[:, 0]))].image
            except Exception:  # noqa: BLE001 - any photo of the story will do behind the words
                log.warning('The photo behind the words could not be chosen', exc_info=True)
    folks = people_sources(real, behind=behind)
    names = {word for word in re.findall(r'[a-z]{4,}', followed(plan).casefold())}

    def turn(source: Source) -> int:
        said = f"{(source.record or {}).get('title') or ''} {(source.record or {}).get('who') or ''}".casefold()
        return 0 if any(name in said for name in names) else 1 if len(source.seen['faces']) >= 3 else 2

    folks.sort(key=turn)   # The biggest faces stay first within each.
    first, group = folks[:1], next((source for source in folks[1:] if turn(source) == 1), None)
    others = ([group] if group is not None else []) + [source for source in folks[1:] if source is not group]
    pairs = [(source, idea) for source in first for idea in worded[:2]] + [(source, idea) for source in others[:2] for idea in worded[:2]]
    return [(source, idea, 'picture', None) for source, idea in pairs]


def ideas_without(ideas: list[dict], made: list[Composite]) -> list[dict]:
    """The ideas with words of which no thumbnail passed. "12 PAST MIDNIGHT" had its lit dials in the video, but three others had passed, so
    nobody tried them, and the second thumbnail was the first one's words again over an empty sea (29 December 2026)."""
    return [idea for idea in ideas if str(idea.get('text') or '').split() and not any(c.idea is idea and c.checks['passed'] for c in made)]


def fear_candidates(*, plan: dict, chapters: list[dict], starts: list[float], studio: bool, work: Path,
                    shown: list[dict], cover: dict | None, painter=None, matcher=None, stop=None,
                    real=()) -> list[Composite]:
    """long_candidates for a fear video: its recipes (fear_ideas_for) drawn and checked with the fear gates.

    The pictures are found as for an explainer: the video's own, ranked by the clip checker, and new ones painted
    for every recipe with a scene, each of which must show its scene (SCENE_FIT, one repaint). A picture with a
    face is never used (only the host shows his); a silhouette's pictures are reduced to two tones (duotone).
    In the footage look no frame with a face is used, and the host's recipe becomes a place. real are the real
    archive pictures a thumbnail may be built on (real_sources: no person, no face): a clue puts a real document
    or newspaper page first.
    """
    font(64)
    ideas = one_light(fear_ideas_for(plan, chapters, starts))
    reals = real_sources(real, 'fear', STORY_REALS if plan.get('story') else 6) if real else []
    for idea in ideas:
        idea['accent'] = accent_of(plan, idea)
        if idea['style'] == 'silhouette' and not FEAR_DUOTONE and idea.get('scene') \
                and 'silhouette' not in idea['scene'].lower():
            idea['scene'] = f"{idea['scene']}, {FEAR_SILHOUETTE_CUE}"  # Painted as one, not reduced to one.
    subject = title_subject(plan, chapters) if matcher is not None else ''
    hosts, picks = [], []
    if plan.get('story'):  # The masked host is not in a told story: his thumbnail would promise somebody else.
        ideas = [{**idea, 'style': 'place'} if idea['style'] == 'host_evidence' else idea for idea in ideas]
    if studio:
        hosts = [] if plan.get('story') else host_sources(limit=1)
        shots = gallery(Path(work), wanted={idea['chapter'] for idea in ideas}) + reals
        pools = []
        for turn, idea in enumerate(ideas):
            same = [source for source in shots if source.chapter == idea['chapter']]
            pools.append(_ranked(same or shots, idea, matcher, turn, text=_wanted(idea), subject=subject))
        # Every recipe with a scene gets pictures of its own, the host's evidence too: the evidence is an object
        # or a place, never a person, so it can show its scene.
        needs = [index for index, idea in enumerate(ideas) if idea.get('scene')]
        paints = paint_sources(painter, ideas, needs, stop=stop, matcher=matcher, subject=subject, genre='fear')
        for index, (idea, (pictures, _)) in enumerate(zip(ideas, pools)):
            painted = [source for source in paints if source.owner == index]
            away = elsewhere(pictures[:6], idea, matcher)
            mine = [source for source in (painted + pictures)[:6] if id(source) not in away and _no_people(source, matcher, idea['style'] == 'object')
                    and not _peopled(source, idea, matcher)
                    and not (no_person_idea(idea) and person_in(source))]
            mine = mine[:2] + [source for source in mine[2:] if source.kind != 'paint'][:1] if painted else mine[:2]
            picks.append(page_first(mine, reals) if idea['style'] == 'clue' else mine)
        if plan.get('story') and reals:   # Real photos lead a told story's thumbnails too; one painted picture stays to be compared.
            cut = story_reals(reals, ideas, matcher, story_subject(chapters, real))
            picks = [(best[:2] + mine)[:3] for best, mine in zip(cut, picks)]
            shots = [source for source in shots if source.kind != 'archive'] + [source for best in cut for source in best[2:]]
        everything = shots
    else:
        frames = frames_from_clips(shown, cover=cover)
        if _finder():  # Stock people are never put beside a crime story (Pexels' and Pixabay's licences).
            frames = [source for source in frames if not _faces_of(source)]
        frames += reals
        for turn, idea in enumerate(ideas):
            if idea['style'] == 'host_evidence':
                ideas[turn] = idea = {**idea, 'style': 'place'}
            mine = [source for source in _ranked(frames, idea, matcher, turn)[0][:4]
                    if not _peopled(source, idea, matcher)
                    and not (no_person_idea(idea) and person_in(source))][:2]
            picks.append(page_first(mine, reals) if idea['style'] == 'clue' else mine)
        everything = frames
    # A wordless place or silhouette is drawn with the video's thumbnail words too (fear_ideas_for: 'lent'), on
    # the same pictures: fear_pick takes a thumbnail with words before one without.
    for index in range(len(ideas)):
        idea = ideas[index]
        if not str(idea.get('text') or '').split() and idea.get('lent') and picks[index]:
            twin = {**idea, 'text': idea['lent'], 'highlight': _key_word(idea['lent'])}
            twin['accent'] = accent_of(plan, twin)
            ideas.append(twin)
            picks.append(list(picks[index]))
    for idea, pictures in zip(ideas, picks):
        if idea['style'] == 'silhouette' and FEAR_DUOTONE:
            variant = sum(map(ord, idea.get('scene') or str(plan.get('title') or ''))) % len(DUOTONES)
            pictures[:] = [duotone_source(source, variant) for source in pictures]
    jobs = people_jobs(plan, ideas, real, reals, matcher, story_subject(chapters, real)) if real else []
    jobs += _fear_jobs(ideas, picks, hosts, studio, plan.get('mood'), host_layout_for(plan))
    made = [c for c in (settle(source, idea, layout, host=host, genre='fear') for source, idea, layout, host in jobs)
            if c is not None]
    few, without = _pictures_passed(made) < 3, ideas_without(ideas, made)
    if few or without:
        # Fewer than three pictures passed, or a good idea has none: the next best of the video's own pictures for each idea, words first,
        # each picture tried for one idea only: first from the idea's own chapter, then from the others.
        taken = {id(source) for pictures in picks for source in pictures}
        spare = []
        order = sorted(enumerate(ideas), key=lambda row: not str(row[1].get('text') or '').split())
        for own in (True, False):
            for turn, idea in order:
                if not few and (not own or not any(idea is other for other in without)):
                    continue   # Three passed: only the ideas that have none are helped, and only from their own chapter.
                room = SPARE_PICTURES - sum(job[1] is idea for job in spare)
                rest = [source for source in everything if id(source) not in taken
                        and (source.chapter == idea['chapter']) == own]
                if room <= 0 or not rest:
                    continue
                ranked = _ranked(rest, idea, matcher, turn, text=_wanted(idea))[0]
                away = elsewhere(ranked[:6], idea, matcher)
                fresh = [source for source in ranked[:6] if id(source) not in away and _no_people(source, matcher, idea['style'] == 'object')
                         and not _peopled(source, idea, matcher)
                         and not (no_person_idea(idea) and person_in(source))][:room]
                taken |= {id(source) for source in fresh}
                figure = bool(re.search(r'\d', str(idea.get('text') or '')))
                spare += [(source, idea, 'card' if idea['style'] == 'clue' and figure else 'picture', None) for source in fresh]
        spare = spare[:FEAR_SPARES]
        if spare:
            log.info('Fear thumbnails: %d pictures passed, %d more of the video\'s pictures are tried',
                     _pictures_passed(made), len(spare))
        made += [c for c in (settle(source, idea, layout, host=host, genre='fear') for source, idea, layout, host in spare)
                 if c is not None]
        jobs = jobs + spare
    if _pictures_passed(made) < 3:
        # Still fewer: once more with the strongest darkening, the key word on a box and a lower contrast gate.
        # The size and the place of the words, and the light gates, are never relaxed.
        tried = {(id(c.source), id(c.idea), c.layout) for c in made if c.checks['passed']}
        again = [c for c in (settle(source, idea, layout, host=host, relaxed=True, genre='fear')
                             for source, idea, layout, host in jobs if (id(source), id(idea), layout) not in tried)
                 if c is not None]
        if any(c.checks['passed'] for c in again):
            log.info('Fear thumbnails: %d more passed with the contrast gate relaxed', sum(c.checks['passed'] for c in again))
            made = [c for c in made if c.checks['passed']] + again if any(c.checks['passed'] for c in made) else again
    score([c for c in made if c.checks['passed']], matcher, subject)
    shot_kinds([c for c in made if c.checks['passed']], matcher)
    return made


def choose(made: list[Composite], n: int = 3, face_first: bool = False) -> list[Composite]:
    """The thumbnails to save, best first: up to n that passed every check. When none passed, the single
    most readable one whose words are at least large enough and clear of YouTube's badges.

    A fear video that has fewer than n then takes, last, thumbnails that failed only on how their picture looks
    (SOFT_REASONS: no lit subject, not sharp), never on their words or where they are, each on a picture not yet
    used and with words not yet used or on another kind of shot (fear_spares): three to compare, not one."""
    good = [c for c in made if c.checks.get('passed')]
    fear = bool(made) and made[0].notes.get('genre') == 'fear'
    if good:
        chosen = pick(good, n, face_first=face_first)
        return chosen + fear_spares(made, chosen, n - len(chosen)) if fear and len(chosen) < n else chosen
    if fear:
        chosen = fear_spares(made, [], n)
        if chosen:
            return chosen
    misplaced = {'cap', 'badge', 'bar', 'icons', 'margin', 'band', 'face'}
    placed = [c for c in made if not set(c.checks.get('reasons', ())) & misplaced]
    return sorted(placed, key=lambda c: -(min(c.checks['contrast'], 10) / 10 + min(c.checks['cap_small'], 24) / 24))[:1]


def fear_spares(made: list[Composite], chosen: list[Composite], room: int) -> list[Composite]:
    """Up to room fear thumbnails that failed only SOFT_REASONS, to fill the places fear_pick left: each on a
    picture not yet used (not a plain background, the host once at most), words before none, new words before
    words already used, which are taken again only for another recipe (no kind of shot is measured on a failed
    thumbnail). The most readable first. Each is logged: it is a picture the gates would have turned down."""
    spares = []

    def picture(c: Composite):
        return (c.source.kind, c.source.clip_id) if c.source.clip_id else id(c.source)

    def words(c: Composite) -> str:
        return c.notes.get('text') or c.idea.get('text', '')

    soft = [c for c in made if not c.checks.get('passed') and c.checks.get('reasons')
            and set(c.checks['reasons']) <= SOFT_REASONS and c.source.kind != 'gradient']
    soft.sort(key=lambda c: (bool(c.notes.get('wordless')), -(min(c.checks.get('contrast', 0), 10) / 10
                                                              + min(c.checks.get('cap_small', 0), 24) / 24)))
    while len(spares) < room:
        taken = chosen + spares
        hosted = any(with_host(c) for c in taken)
        left = [c for c in soft if c not in taken and not (hosted and with_host(c))
                and all(picture(c) != picture(other) for other in taken)
                and all(words(c) != words(other) or c.idea.get('style') != other.idea.get('style') for other in taken)]
        if not left:
            break
        new = [c for c in left if all(words(c) != words(other) for other in taken)]
        spare = (new or left)[0]
        log.warning('Fear thumbnail "%s" on %s is used though it failed %s: fewer than %d passed',
                    words(spare), spare.source.clip_id or spare.source.kind, '/'.join(spare.checks['reasons']),
                    len(chosen) + room)
        spares.append(spare)
    return spares


def make_long_thumbnails(*, plan: dict, chapters: list[dict], starts: list[float], studio: bool, work: Path, folder: Path,
                         shown: list[dict], cover: dict | None, painter=None, matcher=None, stop=None,
                         real=()) -> list[dict]:
    """Make thumb1.jpg, thumb2.jpg and thumb3.jpg in folder for a finished long video.

    studio is the presenter look: the host, the pictures painted for the video (work/picture*.png) and up to
    four new ones from painter. Otherwise the thumbnails are real frames of the footage shown (shown, cover).
    matcher (fit.Matcher or None) ranks the pictures and scores the results; stop (an Event) ends the painting.
    Returns one row per file, best first: {'file', 'style', 'text', 'layout', 'source', 'chapter', 'clock',
    'payoff', 'score', 'ai'}. Fewer than three rows, or none, when the pictures allow no more: the caller
    falls back to the simple thumbnail when thumb1.jpg was not made. Raises ThumbError when no font is installed.
    real are the real archive pictures a thumbnail may be built on (autopilot.thumbnail_reals): a row built on
    one has source 'archive' and its 'licence', 'key' and 'title', for the description's credit.
    """
    made = long_candidates(plan=plan, chapters=chapters, starts=starts, studio=studio, work=work, shown=shown, cover=cover,
                           painter=painter, matcher=matcher, stop=stop, **({'real': real} if real else {}))
    rows = []
    for number, c in enumerate(choose(made, 3, face_first=studio), 1):
        save_jpeg(c.image, Path(folder) / f'thumb{number}.jpg')
        rows.append({'file': f'thumb{number}.jpg', 'style': c.idea['style'], 'text': c.notes.get('text') or c.idea['text'],
                     'layout': c.layout, 'source': c.source.kind, 'chapter': c.idea.get('chapter', 0),
                     'clock': c.idea.get('clock', ''), 'payoff': c.idea.get('payoff', ''), 'score': c.score,
                     'ai': bool(c.source.ai or c.layout == 'split'), 'people': bool(c.source.seen.get('people')), 'face': c.source.seen.get('tall'),
                     'clear': round(small_clarity(c), 2)})
        if c.source.kind == 'archive' and c.source.record:
            record = c.source.record
            rows[-1].update(licence=dict(record.get('licence') or {}), key=str(record.get('key') or ''),
                            title=str(record.get('title') or ''), path=str(record.get('path') or ''))
    if len(rows) < 3 and genres.of(plan) == 'fear':
        turned = {}
        for c in made:
            for reason in c.checks.get('reasons', ()):
                turned[reason] = turned.get(reason, 0) + 1
        log.warning('Only %d of 3 fear thumbnails made: %d drawn, %d passed on %d pictures; turned down for %s',
                    len(rows), len(made), sum(bool(c.checks.get('passed')) for c in made), _pictures_passed(made),
                    ', '.join(f'{reason} ({count})' for reason, count in sorted(turned.items(), key=lambda row: -row[1]))
                    or 'nothing')
    return rows


STILL_FILES = ('.jpg', '.jpeg', '.png', '.webp')  # A short's scene that is a picture, not a video (shortmaker).


def make_short_cover(*, clips: list, scenes: list[dict], hook: str, output: Path, matcher=None) -> dict | None:
    """A 1080x1920 cover for a short: a frame of its first seconds with the hook's first words on top.

    clips are the short's source clips, one per scene (None for a plain background); scenes give each one's
    'start' and 'end' in the short. The frame is taken at a whole second, so the same picture can be picked in
    the YouTube app. Returns {'file', 'at'} (at: that second), or None when no good cover can be made: the
    short is fine without one.
    """
    text = cover_words(hook)
    if not text:
        return None
    font(64)
    words = [word for word in text.split() if word != '->']
    highlight = next((word for word in words if re.search(r'\d', word)), '') or max(words, key=len)
    idea = {'style': 'cover', 'text': text, 'highlight': highlight}
    found = []
    last = max((float(scene.get('end') or 0) for scene in scenes), default=0.0)
    for second in range(1, 7):
        if second > last - 0.5:
            break
        index = next((number for number, scene in enumerate(scenes) if scene['start'] <= second < scene['end']), None)
        clip = clips[index] if index is not None and index < len(clips) else None
        if not isinstance(clip, dict) or not clip.get('file'):
            continue
        scene = scenes[index]
        wide, tall = SHORT_SIZE
        if Path(str(clip['file'])).suffix.lower() in STILL_FILES:  # A picture (its 9:16 framing): its one frame.
            picture = _grab(clip['file'], 0.0, f'scale={wide}:{tall}:force_original_aspect_ratio=increase,crop={wide}:{tall}')
        else:
            # The same place in the clip that the short shows at this second (shortmaker.scene_input).
            need, length = float(scene['end'] - scene['start']) + 0.3, _length(clip)
            skip = min(1.0, (length - need) / 2) if length >= need + 1 else 0.0
            at = skip + second - float(scene['start'])
            picture = _grab(clip['file'], at % length if length > 0 else at,
                            f'scale={wide}:{tall}:force_original_aspect_ratio=increase,crop={wide}:{tall}')
        if picture is not None and picture.size == SHORT_SIZE:
            found.append(Source(picture, 'frame', at=float(second), clip_id=str(clip.get('id', '')), pre=prescore(picture)))
    ordered, _ = _ranked(found, {'scene': hook}, matcher, 0)
    for source in ordered:
        made = settle(source, idea, 'cover', size=SHORT_SIZE)
        if made is not None and made.checks['passed']:
            save_jpeg(made.image, Path(output))
            return {'file': Path(output).name, 'at': int(source.at)}
    return None
