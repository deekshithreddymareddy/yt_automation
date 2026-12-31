"""Narration for generated shorts, made on this computer.

Kokoro (models/kokoro, about 350 MB, Apache-2.0 licence) gives a natural voice.
Without it the built-in Windows voice is used. No text or audio leaves the
computer. Lines are voiced separately and in parallel, so every line's start and
end are exact; the words inside a line are timed from their phonemes, for the
captions.

VOICE_ENGINE=chatterbox (in the environment or .env; the default is kokoro) voices with Chatterbox TTS instead.
Chatterbox lives in its own environment (.tools/tts-venv) and is reached through tools/chatterbox_bridge.py over
a pipe, so this app never imports it. It copies the channel's own Kokoro voice from a short reference clip, so the
channel keeps its sound with a more natural delivery. When the bridge fails, the Kokoro voice takes over.

Names are said right by every engine: SAY_AS (and a plan's 'say_as') respells them before synthesis, and Kokoro
gets exact phonemes for the built-in ones. The captions keep the real spelling. Ellipses and line breaks inside a
line become real pauses, longer before a short reveal, and Kokoro reads each sentence at a slightly different
pace, as a person does. Dates, years and acronyms are said the way a narrator says them (spoken_form), and Kokoro
reads two or three short sentences in one breath, cut apart again at their silences (find_splits), so the voice
does not start every sentence from the same pitch.

[pause] between two sentences (caption_rules.PAUSE_MARK) is a held silence of about a second (held_pause). narrate
takes the marks out before any engine sees the words, so no engine can say one and no caption can show one.
The storyteller's delivery (tell_story; a plan that carries a 'story' turns it on through apply_plan) is one calm
person telling it: slower words, but a long sentence runs on through its commas in one breath (run_on), short
sentences are left alone, and no two gaps in a row are alike (story_pauses). Without it nothing changes.
"""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import threading
import time
import wave
import weakref
import zlib

import numpy as np

from caption_rules import PAUSE_MARK, caption_text
from local_runtime import ROOT

SAMPLE_RATE = 24000
KOKORO_DIR = ROOT / 'models' / 'kokoro'
KOKORO_URL = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
# Size and SHA-256 of the official kokoro-onnx v1.0 release files.
KOKORO_FILES = {
    'kokoro-v1.0.onnx': (325532387, '7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5'),
    'voices-v1.0.bin': (28214398, 'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d'),
}
# The best-rated English Kokoro voices: id -> (label, espeak language).
VOICES = {
    'af_heart': ('Heart: US woman, warm', 'en-us'),
    'af_bella': ('Bella: US woman, lively', 'en-us'),
    'am_michael': ('Michael: US man, calm', 'en-us'),
    'am_fenrir': ('Fenrir: US man, deep', 'en-us'),
    'am_shadow': ('Shadow: US man, very deep and clear', 'en-us'),
    'bf_emma': ('Emma: UK woman', 'en-gb'),
    'bm_george': ('George: UK man', 'en-gb'),
}
DEFAULT_VOICE = 'af_heart'
# Voices mixed from Kokoro's own. Shadow is Onyx, the deepest (about 90 Hz, against Fenrir's 140 Hz), with some
# of Michael for crisper consonants; CLARITY then lifts the range that makes words easy to follow.
BLENDS = {'am_shadow': (('am_onyx', 0.7), ('am_michael', 0.3))}
# (from Hz, to Hz, gain in dB): rumble out, a little chest, less mud, more presence and air.
CLARITY = ((0, 55, -24.0), (70, 140, 1.5), (220, 420, -2.5), (1800, 5200, 5.0), (5200, 11000, 3.0))
SPEED = 1.1  # Shorts are paced a little faster than everyday speech.
HOOK_PAUSE, LINE_PAUSE, END_PAUSE = 0.22, 0.12, 0.6
COMMA_PAUSE, STOP_PAUSE = 0.1, 0.25  # Kokoro's own pauses inside a line.
# Pauses a person makes: at an ellipsis ("And then... nothing."), longer when a short reveal follows it, and at a
# line break inside a line. They are real silences in the audio, and the word timing leaves room for them.
ELLIPSIS_PAUSE, REVEAL_PAUSE, BREAK_PAUSE = 0.45, 0.7, 0.35
REVEAL_WORDS = 6  # A piece this short after an ellipsis is a reveal.
# Short sentences that follow each other closely are voiced in one Kokoro call (synthesize): at most this many, each
# this short, this many words in all, and no longer pause planned between them (a long pause is a new breath).
GROUP_LINES, GROUP_LINE_WORDS, GROUP_WORDS, GROUP_GAP = 3, 12, 30, 0.6
SPLIT_SILENCE = 0.13  # Kokoro's silence between two sentences is 0.15 s or more; inside a sentence under 0.12 s.
# A line's edges: a little room around the speech, and short fades so no line starts or ends with a tick.
TRIM_KEEP, FADE_IN, FADE_OUT = 0.06, 0.005, 0.018
# Kokoro's pace moves by up to this share from sentence to sentence: short punchy sentences and reveals slower,
# long ones a touch faster, never the same flat speed. VOICE_PACE_VARIATION overrides it; 0 turns it off.
PACE_VARIATION = 0.05
# [pause]: the silence between the two sentences' own edges (each edge keeps TRIM_KEEP of its own, so about 0.1 s more
# is heard). It stays under longedit.DUCK_JOIN and the edit style's duck_join_s (1.6 and 1.5 s): the music is then held
# down through it, instead of coming up for a moment and going down again.
# It is also at least a quarter second longer than the longest ordinary gap of a story (STORY_LONGEST): the ear must hear
# that this one is meant. The one before the story's last detail is the longest of all.
HELD_PAUSE = (1.15, 1.3)
# The storyteller. Measured on am_shadow at 0.89 (last night's delivery): inside a long sentence it stopped 0.3-0.45 s
# at every comma and hurried the words between, so a running sentence came out as a list of short fast ones. Here the
# words are slower and the commas shorter. VOICE_STORY_SPEED overrides the speed.
STORY_SPEED = 0.84
RUN_WORDS = 13  # A sentence this long runs on through its commas; a shorter one is left as Kokoro reads it.
RUN_SECONDS = 8.0  # Nobody says more than this in one breath: near its middle a longer sentence gets one quick breath.
RUN_COMMA, RUN_BREATH = (0.09, 0.2), (0.27, 0.36)
CLAUSE_MISS = 6.0  # What each second over 0.1 costs in a silence that belongs to no comma (clause_spans).
SHORT_WORDS = 6
STORY_GAPS = {'run': (0.4, 0.9), 'plain': (0.34, 0.86), 'short': (0.33, 0.9), 'scene': (0.74, 0.9)}
STORY_LONGEST = 0.9
STORY_JOIN = 0.62  # The next sentence carries on ("And", "But", "He"): this share of the gap.
STORY_JOINS = frozenset('and but so then or he she it they his her that which because'.split())
STORY_ALIKE = 0.09  # Two gaps in a row closer than this sound like a machine.
STRESS = re.compile(r'[ˈˌːˑ\s]')
PUNCTUATION = re.compile(r'[^\w]', re.UNICODE)
ELLIPSIS = r'(?:\.{3,}|…+|\.\s\.\s\.)'
SEPARATOR = re.compile(r'\s*' + ELLIPSIS + r'\s*|\s*\n\s*')
ENDS_IN_ELLIPSIS = re.compile(ELLIPSIS + r'["\'”’)]*$')
ABBREVIATIONS = {'mr.', 'mrs.', 'ms.', 'dr.', 'st.', 'mt.', 'jr.', 'sr.', 'vs.', 'no.', 'lt.', 'gen.', 'col.',
                 'sgt.', 'capt.', 'prof.', 'u.s.', 'e.g.', 'i.e.', 'etc.', 'approx.', 'fig.'}

# Names said right. name -> (a respelling any engine reads correctly, Kokoro phonemes in its espeak style or '').
# Stress follows the Russian (Zolotaryov on the last syllable, Dubinina on the second) in plain English sounds.
# The captions keep the real spelling; only the audio changes. A plan's 'say_as' adds to and overrides this.
SAY_AS = {
    'Dyatlov': ('Dyatloff', 'djˈɑːtlɔf'),
    'Kolmogorova': ('Kolmo-gorova', 'kˌoʊlməɡˈɔːɹəvə'),
    'Krivonischenko': ('Kreevo-neeshenko', 'kɹˌiːvənˈiːʃɛŋkoʊ'),
    'Thibeaux-Brignolles': ('Teeboh Breen-yol', 'tˌiːboʊbɹiːnjˈɔːl'),
    'Thibeaux': ('Teeboh', 'tˈiːboʊ'),
    'Brignolles': ('Breen-yol', 'bɹiːnjˈɔːl'),
    'Zolotaryov': ('Zolota-ryoff', 'zˌoʊlətɑːɹjˈɔːf'),
    'Kholat Syakhl': ('Kholat See-yakhl', 'xˈoʊlɑːt sjˈɑːxəl'),
    'Kholat': ('Kholat', 'xˈoʊlɑːt'),
    'Otorten': ('Oh-torten', 'oʊtˈɔːɹtɛn'),
    'Ivdel': ('Eev-del', 'ˈiːvdɛl'),
    'Sverdlovsk': ('Sverd-lovsk', 'svɛɹdlˈɔːfsk'),
    'Doroshenko': ('Doro-shenko', 'dˌɔːɹəʃˈɛŋkoʊ'),
    'Slobodin': ('Slobo-deen', 'slˌoʊbədˈiːn'),
    'Dubinina': ('Doo-beenina', 'duːbˈiːnɪnə'),
    'Kolevatov': ('Kole-vahtov', 'kˌoʊlɛvˈɑːtəf'),
    'Yudin': ('Yoodin', 'jˈuːdɪn'),
    'Zinaida': ('Zeena-eeda', 'zˌiːnəˈiːdə'),
    'Vizhai': ('Vee-zhigh', 'viːʒˈaɪ'),
    'Semyon': ('Sem-yohn', 'sɛmjˈɔːn'),
    'Eilean Mor': ('Ellen More', 'ˈɛlən mˈɔːɹ'),
}

# ----- spoken form (dates, years, acronyms) ---------------------------------------------------------------------
MONTHS = ('January February March April May June July August September October November December').split()
MONTH = r'(?P<month>' + '|'.join(MONTHS) + r')'
YEAR = r'(?P<year>1[1-9]\d\d|20[1-9]\d)'
DAY = r'(?P<day>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?'
DATE_DAY_FIRST = re.compile(r'(?<![\w$£€.,/:-])' + DAY + r'(?:\s?[-–]\s?(?P<until>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?)?\s+'
                            + MONTH + r'\b(?:,?\s+' + YEAR + r'(?![\w-]|[.,]\d))?')
DATE_MONTH_FIRST = re.compile(r'\b' + MONTH + r'\s+' + DAY + r'(?:\s?[-–]\s?(?P<until>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?)?'
                              r'(?![\w:%]|[.,]\d)(?:,?\s+' + YEAR + r'(?![\w-]|[.,]\d))?')
# A year on its own: 1100-1999 (2010-2099 only after a word that makes it one), never an amount or a measure.
NOT_A_MEASURE = (r"(?![\w%°]|[.,:]\d|\s?(?:m|km|kg|ft|metres?|"
                 r"meters?|miles?|feet|foot|kilomet\w+|kilos?|kilograms?|pounds?|tons?|tonnes?|dollars?|euros?|degrees?|"
                 r"people|men|women|years?|days?|hours?|minutes?|copies|pages|horses|soldiers|ships)\b)")
YEAR_ALONE = re.compile(r"(?:(?<![\w$£€#.,/:-])|(?<=[a-z]-))(?P<year>1[1-9]\d\d)(?P<plural>s)?" + NOT_A_MEASURE)
YEAR_RANGE = re.compile(r"(?<![\w$£€#.,/:-])(?P<year>1[1-9]\d\d)\s?[-–]\s?(?P<until>1[1-9]\d\d|20\d\d|\d\d)(?!-)" + NOT_A_MEASURE)
YEAR_RECENT = re.compile(r'\b(?P<lead>[Ii]n|[Ss]ince|[Bb]y|[Uu]ntil|[Ff]rom|[Oo]f|[Tt]he|[Aa]|[Ee]arly|[Ll]ate|[Dd]uring|[Bb]efore|'
                         r'[Aa]fter|[Bb]etween|and|(?:' + '|'.join(MONTHS) + r'),?)\s+(?P<year>20[1-9]\d)(?!-)' + NOT_A_MEASURE)
ACRONYM = re.compile(r"(?<![\w.])(?P<letters>[A-Z]{2,6})(?P<plural>s)?(?![\w.]*[A-Za-z0-9])")
# Said as words, or read letter by letter correctly by the phonemizer already.
WORD_ACRONYMS = frozenset('NASA UNESCO NATO UNICEF AIDS LASER RADAR SONAR OPEC INTERPOL SWAT SIM PIN GIF RAM NOAA FEMA '
                          'FIFA UEFA OSHA'.split())
LETTERS_ALREADY = frozenset('FBI CIA KGB USSR USA UK US DNA RNA CCTV BBC CNN TV PC CD DVD MRI UFO UFOS GPS PM AM OK HIV IQ '
                            'VHS NYPD LAPD PHD MP BC AD EU UN'.split())
WORLD_WARS = {'WWI': 'World War One', 'WWII': 'World War Two'}
ROMAN = re.compile(r'(?:X{0,3})(?:IX|IV|V?I{0,3})')
# Capitals used for stress, or a title's words, are not acronyms.
STRESSED = frozenset('''THE AND NOT BUT YOU HE SHE IT WAS WERE NO YES ALL ANY ONE TWO TEN WHO WHY HOW WHAT WHEN WHERE THIS
THAT THEY THEM HIM HER HIS NEVER EVERY EVER ONLY STILL ALONE NOW THEN HERE THERE GONE DEAD ALIVE TRUE REAL STOP HELP RUN
GO DO DID DOES HAD HAS HAVE IS ARE BE BEEN CAN COULD WILL WOULD OUT IN ON OFF UP DOWN OF TO FOR FROM WITH AT AN AS OR IF
SO TOO VERY MORE MOST LESS SAME INSIDE BEFORE AFTER FIRST LAST NEXT OPEN CLOSED EMPTY LOST FOUND LEFT RIGHT NIGHT DAY JAN
FEB MAR APR JUN JUL AUG SEP OCT NOV DEC BOOTS ROOM TENT DOOR WE MY ME OUR US BY NONE BOTH MUST SAW SEEN SAID EXIT KEEP
SOME DANGER WARNING MAYBE AGAIN'''.split())
ONES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen '
        'eighteen nineteen').split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
ORDINALS = {'one': 'first', 'two': 'second', 'three': 'third', 'five': 'fifth', 'eight': 'eighth', 'nine': 'ninth',
            'twelve': 'twelfth', 'twenty': 'twentieth', 'thirty': 'thirtieth'}
# What the phonemizer gets wrong: "$1,500" came out as "dollar one thousand five hundred", "World War II" as "World War
# roman two", "Mt." as "em tee", and the full stops of "St." and "a.m." as pauses inside the sentence.
CURRENCY = {'$': ('dollar', 'cent'), '£': ('pound', 'penny'), '€': ('euro', 'cent')}
MONEY = re.compile(r'(?<!\w)(?P<sign>[$£€])(?P<amount>\d[\d,]*(?<!,))(?:\.(?P<part>\d+))?(?P<scale>\s?(?:thousand|million|billion|trillion)\b)?'
                   r'(?!\w)(?P<kind>-(?=[a-z])|(?=\s(?:reward|ransom|bills?|fine|notes?|bail|bond|prize|bounty|loan|debt|deal|cheque|check)\b))?')
CLOCK = re.compile(r'(?<![\w:.,])(?P<hour>[1-9]|1\d|2[0-3]):(?P<minute>[0-5]\d)(?![\w:]|[.,]\d)(?P<half>(?=\s?[AaPp]\.?[Mm]\b))?')
HALF_DAY = re.compile(r'(?<=[\s\d])(?P<half>[AaPp])\.[Mm]\.(?P<ends>(?=["”’)]*(?:\s*$|\s+["“‘]?[A-Z])))?')
SHORTENED = {'Mt': 'Mount', 'St': 'Saint', 'Dr': 'Doctor', 'Mr': 'Mister', 'Mrs': 'Missus', 'Ms': 'Miz', 'Lt': 'Lieutenant',
             'Sgt': 'Sergeant', 'Capt': 'Captain', 'Col': 'Colonel', 'Gen': 'General', 'Prof': 'Professor'}
TITLE = re.compile(r'\b(?P<short>' + '|'.join(SHORTENED) + r')\.(?=\s+[A-Z])')
NUMBERED = re.compile(r'(?<=[a-z,] )No\.(?=\s?\d)')
DEGREES = re.compile(r'(?<=\d)\s?°\s?(?P<unit>[CF])\b')
ROOM = re.compile(r'\b(?:[Rr]oom|[Ff]light|[Hh]ighway|[Rr]oute)\s+(?P<number>[1-9]\d(?!00)\d\d)(?![\w,.-]*\d)')
NUMERAL = re.compile(r'\b(?P<before>[A-Z][a-z]+)\s+(?P<roman>I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI)(?!\w|[.-]\w)')
# "the U.S. Army", "D.B. Cooper", "John F. Kennedy": the full stops are not pauses, unless a new sentence starts there.
COUNTRY = re.compile(r'\bU\.\s?(?P<letter>[SK])\.(?!\w)(?=(?P<ends>["”’)]*\s*$)|(?:\s+(?P<next>[A-Za-z]+))?)')
INITIALS = re.compile(r'(?:(?<![\w.])(?P<many>[A-Z]\.(?:\s?[A-Z]\.){1,2})|\b[A-Z][a-z]+\s(?P<one>[A-Z])\.)(?=\s?(?P<next>[A-Z][a-z]+))')
STARTERS = frozenset('He She It They We You The But And In On At By With From When Then So Because Now Yet Or If For After Before His Her '
                     'Their That This There Nobody No Not Some What Why Who How'.split())
NUMERALS = 'I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI'.split()
COUNTED = frozenset('War Part Phase Chapter Act Type Apollo Volume Book Class Level Stage Mark Saturn Title'.split())  # "Part two".
NOT_NUMBERED = frozenset('The An His Her Their My Our On In At By With And But When Then So Because'.split())  # "The IV drip".
POSSESSIVE = re.compile(r"['’]s(?!\w)")
VOICELESS_END = tuple('fkptθs')

# Chatterbox: its own environment and models (installed by .tools; never into .venv), reached through the bridge.
ENV_FILE = ROOT / '.env'
ENV_PREFIXES = ('VOICE_', 'CHATTERBOX_')
TTS_VENV = ROOT / '.tools' / 'tts-venv'
TTS_PYTHON = TTS_VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
CHATTERBOX_MODELS = ROOT / '.tools' / 'models' / 'chatterbox'
BRIDGE_SCRIPT = ROOT / 'tools' / 'chatterbox_bridge.py'
BRIDGE_LOG = Path(tempfile.gettempdir()) / 'yt_shorts_chatterbox_bridge.log'
REFERENCE_DIR = ROOT / 'models' / 'voices'
# The clip Chatterbox copies the voice from: about 12 seconds of the channel's own Kokoro voice, spoken the way the
# channel talks. Chatterbox reads the first 10 seconds of it.
REFERENCE_LINES = ('Picture this.', 'A freezing night, deep in the mountains, and nine people who never came home.',
                   "Now, here's the thing.", 'Nobody has ever really explained what happened out there.',
                   "So let's walk through it together, piece by piece.")
CHATTERBOX_CHUNK = 260  # Characters per Chatterbox call: longer text drifts, so long pieces go in sentence groups.
LOAD_TIMEOUT = 900.0  # The first load reads about 3 GB of weights.
# The longest wait for one item (a line or a sentence group) before the bridge counts as stuck: the first items on
# a new graphics card took up to 80 s while its kernels warmed up; on the processor a sentence takes minutes.
STEP_TIMEOUT_GPU, STEP_TIMEOUT_CPU = 240.0, 1200.0

_model = None
_model_lock = threading.Lock()
_env_lock = threading.Lock()
_env_cache: dict = {'stamp': None, 'values': {}}
_bridges: 'weakref.WeakSet[ChatterboxBridge]' = weakref.WeakSet()
logger = logging.getLogger(__name__)
# The phonemizer warns "words count mismatch" for lines such as "twenty-three". Word timing
# already falls back to syllables then, so the warning is only noise in the logs.
logging.getLogger('phonemizer').setLevel(logging.ERROR)


class VoiceError(RuntimeError):
    """Narration could not be made. The message is safe to show."""


# ----- settings -------------------------------------------------------------------------------------------------

def _dotenv(path: Path | None = None) -> dict:
    """The VOICE_* and CHATTERBOX_* lines of .env, read again whenever the file changes. Values are never logged."""
    path = Path(path or ENV_FILE)
    try:
        stat = path.stat()
    except OSError:
        return {}
    stamp = (str(path), stat.st_mtime_ns, stat.st_size)
    with _env_lock:
        if _env_cache['stamp'] == stamp:
            return _env_cache['values']
        values = {}
        try:
            text = path.read_text(encoding='utf-8-sig')
        except OSError:
            text = ''
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key, value = key.strip().removeprefix('export ').strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
                value = value[1:-1]
            if key.startswith(ENV_PREFIXES) and value:
                values[key] = value
        _env_cache.update(stamp=stamp, values=values)
        return values


def voice_setting(name: str, default: str = '') -> str:
    """A voice setting: the real environment first, then .env, then the default."""
    return os.environ.get(name, '').strip() or _dotenv(ENV_FILE).get(name, '').strip() or default


def _number(name: str, default: float, low: float | None = None, high: float | None = None) -> float:
    try:
        value = float(voice_setting(name, str(default)))
    except ValueError:
        logger.warning('%s is not a number; using %s.', name, default)
        value = default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def voice_engine_setting() -> str:
    """kokoro (the default) or chatterbox, from VOICE_ENGINE."""
    chosen = voice_setting('VOICE_ENGINE', 'kokoro').lower()
    return chosen if chosen in ('kokoro', 'chatterbox') else 'kokoro'


def chatterbox_settings() -> dict:
    """Chatterbox's settings from CHATTERBOX_* (environment or .env)."""
    model = 'turbo' if voice_setting('CHATTERBOX_MODEL', 'standard').lower() == 'turbo' else 'standard'
    return {
        'backend': 'chatterbox',
        'python': voice_setting('CHATTERBOX_PYTHON', str(TTS_PYTHON)),
        'model': model,
        'model_dir': voice_setting('CHATTERBOX_MODEL_DIR',
                                   str(CHATTERBOX_MODELS / ('turbo' if model == 'turbo' else 'english'))),
        'device': voice_setting('CHATTERBOX_DEVICE', 'auto').lower(),  # auto | cuda | cpu
        'min_free_gb': _number('CHATTERBOX_MIN_FREE_GB', 3.0, 0.0),  # auto takes the GPU only with this much free
        # A WAV to copy the voice from; empty: the channel's Kokoro voice; 'builtin': Chatterbox's own voice.
        'reference': voice_setting('CHATTERBOX_REFERENCE', ''),
        'exaggeration': _number('CHATTERBOX_EXAGGERATION', 0.5, 0.25, 2.0),  # More is more dramatic.
        'cfg_weight': _number('CHATTERBOX_CFG', 0.5, 0.0, 1.0),  # Less is slower and more deliberate.
        'temperature': _number('CHATTERBOX_TEMPERATURE', 0.8, 0.05, 2.0),
        'seed': int(_number('CHATTERBOX_SEED', 1959)),
    }


def chatterbox_ready(settings: dict | None = None) -> bool:
    """True when the separate environment, the bridge and the model files are there. Imports nothing."""
    settings = settings or chatterbox_settings()
    if not Path(settings['python']).is_file() or not BRIDGE_SCRIPT.is_file():
        return False
    return settings.get('backend') != 'chatterbox' or Path(settings['model_dir']).is_dir()


# ----- pronunciation --------------------------------------------------------------------------------------------

def plan_say_as(plan) -> dict:
    """A plan's 'say_as' as {name: respelling}: a mapping, or a list of {name|word, say|as|respelling}."""
    table = plan.get('say_as') if isinstance(plan, dict) else None
    if isinstance(table, dict):
        pairs = table.items()
    elif isinstance(table, list):
        pairs = [((entry.get('name') or entry.get('word')),
                  (entry.get('say') or entry.get('as') or entry.get('respelling')))
                 for entry in table if isinstance(entry, dict)]
    else:
        return {}
    return {str(name).strip(): str(said).strip() for name, said in pairs
            if isinstance(name, str) and isinstance(said, str) and name.strip() and said.strip()}


def number_words(value: int) -> str:
    """0-99 in words: 59 -> 'fifty-nine'."""
    if value < 20:
        return ONES[value]
    return TENS[value // 10] + (f'-{ONES[value % 10]}' if value % 10 else '')


def ordinal_words(value: int) -> str:
    """1-31 as a date is said: 26 -> 'twenty-sixth'."""
    head, _, last = number_words(value).rpartition('-')
    return (f'{head}-' if head else '') + ORDINALS.get(last, last + 'th')


def year_words(year: int, plural: bool = False) -> str:
    """A year in pairs: 1959 -> 'nineteen fifty-nine', 1905 -> 'nineteen oh five', 1880s -> 'eighteen eighties'."""
    high, low = divmod(year, 100)
    said = f'{number_words(high)} ' + ('hundred' if low == 0 else f'oh {ONES[low]}' if low < 10 else number_words(low))
    if plural:
        said = said[:-1] + 'ies' if said.endswith('y') else said + 's'
    return said


def _spoken_edits(text: str, keep=(), letter_a: str = 'A') -> list[tuple[int, int, str]]:
    """What spoken_form changes, as (start, end, said) in text order."""
    edits: list[tuple[int, int, str]] = []
    kept = {str(name).casefold() for name in keep}

    def add(match, said: str, start: int | None = None) -> None:
        begin = match.start() if start is None else start
        if all(match.end() <= one or begin >= two for one, two, _ in edits):
            edits.append((begin, match.end(), said))

    def date(match, day_first: bool) -> None:
        until = match.groupdict().get('until')
        said = ordinal_words(int(match['day'])) + (f' to {ordinal_words(int(until))}' if until else '')
        before = text[:match.start()].rstrip().rsplit(None, 1)
        after_the = day_first and before and before[-1].casefold() == 'the'  # "the 26 February letter".
        said = f'{said} of {match["month"]}' if after_the else f'{match["month"]} {said}'
        if match['year']:
            said += ', ' + year_words(int(match['year']))
        add(match, said)

    for match in MONEY.finditer(text):
        (one, coin), amount, part, scale = CURRENCY[match['sign']], match['amount'], match['part'], match['scale'] or ''
        whole = amount if not part or (len(part) == 2 and not scale) else f'{amount}.{part}'
        name = one if match['kind'] is not None or (whole == '1' and not scale) else one + 's'
        said = f'{whole}{scale} {name}'
        if part and whole == amount and int(part):
            said += f' and {int(part)} ' + (coin if int(part) == 1 else 'pence' if coin == 'penny' else coin + 's')
        add(match, said + (match['kind'] or ''))
    for match in CLOCK.finditer(text):
        hour, minute = number_words(int(match['hour'])), int(match['minute'])
        add(match, hour + (f' {number_words(minute)}' if minute > 9 else f' oh {ONES[minute]}' if minute
                           else '' if match['half'] is not None else " o'clock"))
    for match in HALF_DAY.finditer(text):
        add(match, match['half'].upper() + 'M' + ('.' if match['ends'] is not None else ''))
    for match in TITLE.finditer(text):
        add(match, SHORTENED[match['short']])
    for match in COUNTRY.finditer(text):
        add(match, f'U{match["letter"]}' + ('.' if match['ends'] is not None or match['next'] in STARTERS else ''))
    for match in INITIALS.finditer(text):
        if match['next'] not in STARTERS:
            letters = re.findall('[A-Z]', match['many'] or match['one'])
            add(match, ' '.join(letter_a if letter == 'A' else letter for letter in letters), match.start('many' if match['many'] else 'one'))
    for match in NUMBERED.finditer(text):
        add(match, 'number')
    for match in DEGREES.finditer(text):
        add(match, ' degrees ' + ('Celsius' if match['unit'] == 'C' else 'Fahrenheit'))
    for match in ROOM.finditer(text):
        add(match, year_words(int(match['number'])), match.start('number'))
    for match in NUMERAL.finditer(text):
        before, value = match['before'], NUMERALS.index(match['roman']) + 1
        # "I" and "V" alone are numbers only after a word that counts ("World War I", never "Then I").
        if before in COUNTED or (len(match['roman']) > 1 and before not in NOT_NUMBERED):
            add(match, number_words(value) if before in COUNTED else f'the {ordinal_words(value)}', match.start('roman'))
    for match in DATE_DAY_FIRST.finditer(text):
        date(match, True)
    for match in DATE_MONTH_FIRST.finditer(text):
        date(match, False)
    for match in YEAR_RANGE.finditer(text):  # "1959-1960" and "1959-60": the dash is said as "to".
        first, until = int(match['year']), int(match['until'])
        if until > (first % 100 if until < 100 else first):
            said = number_words(until) if until < 100 else str(until) if 2000 <= until < 2010 else year_words(until)
            add(match, f'{year_words(first)} to {said}')
    for match in YEAR_ALONE.finditer(text):
        add(match, year_words(int(match['year']), bool(match['plural'])))
    for match in YEAR_RECENT.finditer(text):
        add(match, year_words(int(match['year'])), match.start('year'))
    words = re.findall(r"[A-Za-z']{2,}", text)
    shouted = sum(word.isupper() for word in words) >= max(3, 0.5 * len(words))  # A line in capitals has no acronyms.
    for match in ACRONYM.finditer(text) if not shouted else ():
        letters = match['letters']
        if (letters in WORD_ACRONYMS or letters in LETTERS_ALREADY or letters in STRESSED or ROMAN.fullmatch(letters)
                or letters.casefold() in kept):
            continue
        add(match, WORLD_WARS.get(letters) or ' '.join(letter_a if letter == 'A' else letter for letter in letters)
            + ("'s" if match['plural'] else ''))
    return sorted(edits)


def spoken_form(text: str, keep=(), letter_a: str = 'A') -> str:
    """A line as a narrator says it, for the voice only (the captions keep the written form): "26 February 1959" ->
    "February twenty-sixth, nineteen fifty-nine", "in 1905" -> "in nineteen oh five", "EPFL" -> "E P F L". NASA and
    other word acronyms stay, as do amounts ("1500 metres"). keep are names a say_as table already says; letter_a is
    how the letter A is written for this engine (Kokoro reads a lone 'A' as the article). A [pause] is never said."""
    text = caption_text(text)
    out, cursor = [], 0
    for start, end, said in _spoken_edits(text, keep, letter_a):
        out += [text[cursor:start], said]
        cursor = end
    return ''.join([*out, text[cursor:]])


def spoken_weights(text: str) -> list[float]:
    """How long each written word of a line takes to say, by the syllables of what is really said: '1959' weighs what
    "nineteen fifty-nine" does, and the words of a date share the date's length."""
    edits = _spoken_edits(text)
    weights = []
    for match in re.finditer(r'\S+', text):
        edit = next((edit for edit in edits if edit[0] < match.end() and match.start() < edit[1]), None)
        if edit is None:
            weights.append(syllables(match.group()))
        else:
            share = len(text[edit[0]:edit[1]].split())
            weights.append(sum(syllables(part) for part in re.split(r'[\s-]+', edit[2]) if part) / max(1, share))
    return weights


class Pronouncer:
    """Says names right: respellings for every engine, exact phonemes for Kokoro where they are known."""

    def __init__(self, extra: dict | None = None, builtin: bool = True):
        self.table = {name: tuple(entry) for name, entry in SAY_AS.items()} if builtin else {}
        known = {name.casefold() for name, (_, ipa) in self.table.items() if ipa}
        for name, said in (extra or {}).items():
            # A name with tested phonemes keeps them: a plan's guess ("dyat-lov") made Kokoro say "DIE-at-luv".
            # Any other name takes the plan's spelling; its phonemes are not known, so Kokoro reads the respelling.
            if name.casefold() not in known:
                self.table[name] = (said, '')
        self.lookup = {name.lower(): name for name in self.table}
        names = sorted(self.table, key=len, reverse=True)
        self.pattern = (re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(name) for name in names) + r')(?!\w)',
                                   re.IGNORECASE) if names else None)

    def respell(self, text: str) -> str:
        if self.pattern is None:
            return text
        return self.pattern.sub(lambda match: self.table[self.lookup[match.group().lower()]][0], text)

    def phonemes(self, text: str, phonemize) -> str:
        """Kokoro's phonemes for text: the known phonemes for names, phonemize(...) for the words around them."""
        if self.pattern is None:
            return phonemize(text)
        out, pending, cursor = [], [], 0

        def flush():
            words = ''.join(pending).strip()
            pending.clear()
            if words:
                said = phonemize(words)
                lead = re.match(r'[,.;:!?…—–-]+', said)
                if lead and out:  # Punctuation right after a name stays on the name.
                    out[-1] += lead.group()
                    said = said[lead.end():].strip()
                if said:
                    out.append(said)

        for match in self.pattern.finditer(text):
            name = self.lookup[match.group().lower()]
            said, ipa = self.table[name]
            pending.append(text[cursor:match.start()])
            cursor = match.end()
            if not ipa:
                pending.append(said)
                continue
            flush()
            owner = POSSESSIVE.match(text, cursor)
            if owner:  # Dyatlov's: the 's is said with the name, as s after a voiceless sound and z otherwise.
                ipa += 's' if ipa.endswith(VOICELESS_END) else 'z'
                cursor = owner.end()
            out.append(ipa)
        pending.append(text[cursor:])
        flush()
        return ' '.join(out).strip()


def apply_plan(engine, plan) -> None:
    """Give a voice the plan's say_as respellings (on top of the built-in names). Any voice object is accepted."""
    extra = plan_say_as(plan)
    if hasattr(engine, 'use_say_as'):
        engine.use_say_as(extra)
    elif hasattr(engine, 'say_as'):
        engine.say_as = Pronouncer(extra)
    if isinstance(plan, dict) and (plan.get('delivery') == 'story' or (isinstance(plan.get('story'), dict) and plan['story'])):
        tell_story(engine)
        engine.last_detail = str((plan.get('story') or {}).get('last_detail') or '') if isinstance(plan.get('story'), dict) else ''


def tell_story(engine, on: bool = True) -> None:
    """The storyteller's delivery for this voice (STORY_MODE's long videos), or the plain one again. Any voice object is
    accepted: Kokoro reads differently, and with every engine narrate leaves the storyteller's gaps."""
    engine.delivery = 'story' if on else 'plain'
    if getattr(engine, 'fallback', None) is not None:  # Chatterbox: the Kokoro voice behind it.
        tell_story(engine.fallback, on)


def _pronouncer(say_as) -> Pronouncer:
    return say_as if isinstance(say_as, Pronouncer) else Pronouncer(say_as or {})


# ----- natural pacing -------------------------------------------------------------------------------------------

def segments(text: str) -> list[tuple[str, float, bool]]:
    """A line cut at its ellipses and line breaks: (words to say, silence after them, follows a reveal pause).

    "And then... nothing." becomes ("And then,", 0.7, False) and ("nothing.", 0.0, True): the ellipsis is said as a
    held comma and becomes a real pause, longer when the piece after it is a short reveal.
    """
    pieces, cursor, matches = [], 0, list(SEPARATOR.finditer(text))
    for match in matches + [None]:
        piece = text[cursor:match.start() if match else len(text)].strip()
        kind = None if match is None else 'break' if not re.search(ELLIPSIS, match.group()) else 'ellipsis'
        cursor = match.end() if match else len(text)
        if match is not None and not text[cursor:].strip():
            # An ellipsis that ends the line stays in the words; the pause after the line is narrate's.
            piece = (piece + ('…' if kind == 'ellipsis' else '')).strip()
            kind = None
        if not re.search(r'\w', piece):
            if pieces and kind:
                pieces[-1][1] = kind  # A stray mark: its pause goes to the piece before it.
            continue
        if kind == 'ellipsis' and piece[-1] not in ',;:—–-!?.':
            piece += ','
        pieces.append([piece, kind])
    out = []
    for index, (piece, kind) in enumerate(pieces):
        after = pieces[index + 1][0] if index + 1 < len(pieces) else ''
        pause = (0.0 if not kind or not after else BREAK_PAUSE if kind == 'break'
                 else REVEAL_PAUSE if len(after.split()) <= REVEAL_WORDS else ELLIPSIS_PAUSE)
        reveal = index > 0 and out[-1][1] == REVEAL_PAUSE
        out.append((piece, pause, reveal))
    return out


def split_sentences(text: str) -> list[str]:
    """Sentences of a piece, not cut after abbreviations (Dr., St.) or initials (Igor A. Dyatlov)."""
    sentences, start = [], 0
    for match in re.finditer(r'(?<=[.!?])["\'”’)]*\s+(?=["\'“‘(]?[A-Z0-9])', text):
        before = text[start:match.start()].split()
        last = before[-1].lower() if before else ''
        if last in ABBREVIATIONS or re.fullmatch(r'[a-z]\.', last):
            continue
        sentences.append(text[start:match.end()].strip())
        start = match.end()
    sentences.append(text[start:].strip())
    return [sentence for sentence in sentences if sentence]


def chunk_sentences(text: str, limit: int = CHATTERBOX_CHUNK) -> list[str]:
    """Sentences grouped into pieces of at most `limit` characters (a single longer sentence stays whole)."""
    chunks = []
    for sentence in split_sentences(text):
        if chunks and len(chunks[-1]) + 1 + len(sentence) <= limit:
            chunks[-1] += ' ' + sentence
        else:
            chunks.append(sentence)
    return chunks


def pace(sentence: str, *, reveal: bool = False, amount: float = PACE_VARIATION) -> float:
    """A sentence's speed factor (1.0 is the voice's own speed): the same sentence always gets the same pace."""
    if amount <= 0:
        return 1.0
    words = len(sentence.split())
    jitter = ((zlib.crc32(sentence.encode('utf-8')) % 1001) / 1000 - 0.5) * 0.8 * amount
    shift = -amount if reveal else -0.7 * amount if words <= 5 else 0.5 * amount if words >= 18 else 0.0
    if sentence.rstrip('"\'”’) ').endswith('?'):
        shift -= 0.3 * amount
    return round(1.0 + max(-amount, min(0.6 * amount, shift + jitter)), 4)


def split_pauses(line: str) -> tuple[list[str], bool, bool]:
    """A line cut at its [pause] marks: (the pieces to say, a mark comes before the first, a mark comes after the last)."""
    parts = PAUSE_MARK.split(line)
    said = [part.strip() for part in parts if re.search(r'\w', part)]
    if len(parts) == 1:
        return [line], False, False
    return said, not re.search(r'\w', parts[0]), bool(said) and not re.search(r'\w', parts[-1])


def held_pause(before: str, after: str = '') -> float:
    """How long the silence at one [pause] is held (HELD_PAUSE): the same place in a story always gets the same length."""
    low, high = HELD_PAUSE
    return round(low + (high - low) * _chance('held', before, after), 3)


def _chance(*key) -> float:
    """0 to 1, from the words themselves: the same words always give the same number."""
    return (zlib.crc32('|'.join(map(str, key)).encode('utf-8')) % 10007) / 10006


def story_pace(sentence: str) -> float:
    """The storyteller's speed factor for a sentence. Kokoro itself hurries a long sentence and slows a very short one,
    so the long one is held back a little and the short one is left alone."""
    words = len(sentence.split())
    if words <= SHORT_WORDS:
        return 1.0
    return round((0.97 if words >= RUN_WORDS else 0.99) + 0.03 * (_chance('pace', sentence) - 0.5), 4)


def story_gap(line: str, following: str, before: float | None = None, scene: bool = False) -> float:
    """The silence between two sentences as a person leaves it: longer after a long sentence (a breath), short when the
    next one carries straight on, anything at all after a short one, and never the same twice running (before)."""
    words, after = len(line.split()), re.findall(r"[\w'’]+", following)
    low, high = STORY_GAPS['scene' if scene else 'run' if words >= RUN_WORDS else 'short' if words <= SHORT_WORDS else 'plain']
    # Skewed to the short end, with a few long ones: that is how a talker's pauses fall.
    gap = low + (high - low) * _chance('gap', line, following) ** 1.3
    joined = not scene and after and after[0].lower() in STORY_JOINS and not line.rstrip('"\'”’) ').endswith('?')
    if joined:
        gap *= STORY_JOIN + 0.16 * _chance('join', line)
    if before is not None and abs(gap - before) < STORY_ALIKE:
        longer = before + STORY_ALIKE * (1 + _chance('apart', line))
        gap = longer if (gap >= before or before < 0.45) and longer <= high else before - STORY_ALIKE * (1 + _chance('apart', line))
    return round(gap, 3)


def story_pauses(lines: list[str], planned: list[float] | None = None) -> list[float]:
    """The gaps of a told story, one after each line. planned (the edit's own pauses) says only where a scene or a
    chapter ends: a pause of STORY_LONGEST or more, and the last one, which leaves the chapter card its room."""
    gaps: list[float] = []
    for index, line in enumerate(lines):
        given = planned[index] if planned is not None else 0.0
        if index == len(lines) - 1:
            gaps.append(max(END_PAUSE, given))
        else:
            gaps.append(story_gap(line, lines[index + 1], gaps[-1] if gaps else None, scene=given >= STORY_LONGEST))
    return gaps


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(round(max(0.0, seconds) * SAMPLE_RATE), dtype=np.float32)


# ----- Kokoro ---------------------------------------------------------------------------------------------------

def kokoro_ready() -> bool:
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        return False
    return all((KOKORO_DIR / name).is_file() for name in KOKORO_FILES)


def kokoro_model():
    """The shared Kokoro model. Loading takes about 5 seconds, once per server."""
    global _model
    with _model_lock:
        if _model is None:
            if not kokoro_ready():
                raise VoiceError('The natural voice is not installed. Run: '
                                 '.\\.venv\\Scripts\\python.exe download_models.py --voice')
            import onnxruntime as rt
            from kokoro_onnx import Kokoro
            options = rt.SessionOptions()
            options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Several lines at once on 3 threads each is about 1.4x faster than
            # one line at a time on every core (measured on an 8-core laptop).
            options.intra_op_num_threads = 3
            session = rt.InferenceSession(str(KOKORO_DIR / 'kokoro-v1.0.onnx'), sess_options=options,
                                          providers=['CPUExecutionProvider'])
            _model = Kokoro.from_session(session, str(KOKORO_DIR / 'voices-v1.0.bin'))
        return _model


def syllables(token: str) -> float:
    """A rough spoken length for a word, when no phonemes are available."""
    word = token.lower()
    digits = sum(character.isdigit() for character in word)
    groups = len(re.findall(r'[aeiouy]+', re.sub(r'[^a-z]', '', word)))
    return max(1.0, groups + 1.5 * digits)


def phoneme_weights(tokens: list[str], phonemes: str) -> list[float] | None:
    """Phoneme counts per word when the phonemized line splits into the same words."""
    chunks = [STRESS.sub('', PUNCTUATION.sub('', chunk)) for chunk in phonemes.split()]
    chunks = [chunk for chunk in chunks if chunk]
    words = [token for token in tokens if PUNCTUATION.sub('', token)]
    if len(chunks) != len(words):
        return None
    lengths = iter(float(len(chunk)) for chunk in chunks)
    return [next(lengths) if PUNCTUATION.sub('', token) else 0.5 for token in tokens]


def _word_pauses(text: str, matches: list) -> list[float]:
    """The silence after each word: Kokoro's own at commas and full stops, the voices' longer ones at ellipses and
    line breaks (the same lengths segments() puts into the audio)."""
    tokens = [match.group() for match in matches]
    pauses = []
    for index, token in enumerate(tokens[:-1]):
        gap = text[matches[index].end():matches[index + 1].start()]
        if ENDS_IN_ELLIPSIS.search(token):
            following = 0
            for later in range(index + 1, len(tokens)):
                following += 1
                if ENDS_IN_ELLIPSIS.search(tokens[later]) or (
                        later + 1 < len(tokens) and '\n' in text[matches[later].end():matches[later + 1].start()]):
                    break
            pauses.append(REVEAL_PAUSE if following <= REVEAL_WORDS else ELLIPSIS_PAUSE)
        elif '\n' in gap:
            pauses.append(BREAK_PAUSE)
        elif token.endswith((',', ';', ':', '—', '–')):
            pauses.append(COMMA_PAUSE)
        elif token.endswith(('.', '!', '?')):
            pauses.append(STOP_PAUSE)
        else:
            pauses.append(0.0)
    return pauses + [0.0]


class LineWeights(list):
    """A line's word weights that also know where its parts really are: spans are (words, start, end) in seconds from
    the line's first sample, one per part, in order."""

    def __init__(self, weights=(), spans=()):
        super().__init__(weights)
        self.spans = list(spans)


def heard_words(weights) -> bool:
    """Whether a line's words have the times a listener heard (nearly every word its own span), not a share of the line's length."""
    spans = getattr(weights, 'spans', None)
    return bool(spans) and len(spans) >= HEARD_SHARE * len(weights)


HEARD_SHARE = 0.7


def time_words(text: str, start: float, end: float, weights: list[float] | None = None) -> list[dict]:
    """Spread a line's words over its spoken time, leaving the voice's pauses at punctuation. Weights that know their
    parts' real times (LineWeights) keep every word inside its own part."""
    matches = list(re.finditer(r'\S+', text))
    tokens = [match.group() for match in matches]
    if not tokens:
        return []
    spans = getattr(weights, 'spans', None)
    if spans and sum(count for count, _, _ in spans) == len(tokens) == len(weights):
        words, at = [], 0
        for number, (count, begin, finish) in enumerate(spans):
            finish = end if number == len(spans) - 1 else min(end, start + finish)
            words += time_words(' '.join(tokens[at:at + count]), min(finish, start + begin), finish, list(weights[at:at + count]))
            at += count
        return words
    if weights is None or len(weights) != len(tokens):
        weights = [syllables(token) for token in tokens]
    pauses = _word_pauses(text, matches)
    span = max(end - start, 0.01)
    # Kokoro's own pauses are short; a line with held pauses (ellipses, breaks) may spend more of its time silent.
    cap = 0.6 if any(pause >= BREAK_PAUSE for pause in pauses) else 0.3
    if sum(pauses) > span * cap:
        scale = span * cap / sum(pauses)
        pauses = [pause * scale for pause in pauses]
    speaking, total = span - sum(pauses), sum(weights)
    words, cursor = [], start
    for token, weight, pause in zip(tokens, weights, pauses):
        length = speaking * weight / total
        words.append({'word': token, 'start': round(cursor, 3), 'end': round(cursor + length, 3)})
        cursor += length + pause
    words[-1]['end'] = round(end, 3)
    return words


def _loud(audio: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    return np.flatnonzero(np.abs(audio) > threshold * max(float(np.max(np.abs(audio), initial=0.0)), 1e-6))


def _trimmed_head(audio: np.ndarray, keep: float = TRIM_KEEP) -> int:
    """How many samples trim_silence takes off the front."""
    loud = _loud(audio)
    return max(0, int(loud[0]) - round(keep * SAMPLE_RATE)) if len(loud) else 0


def trim_silence(audio: np.ndarray, threshold: float = 0.02, keep: float = TRIM_KEEP) -> np.ndarray:
    loud = _loud(audio, threshold)
    if not len(loud):
        return audio[:0]
    pad = round(keep * SAMPLE_RATE)
    return audio[max(0, loud[0] - pad):loud[-1] + pad + 1]


def fade_edges(audio: np.ndarray, rise: float = FADE_IN, fall: float = FADE_OUT) -> np.ndarray:
    """A line with a very short fade at each end, so its cut edges never tick."""
    audio = np.array(audio, dtype=np.float32)
    up, down = (min(round(seconds * SAMPLE_RATE), len(audio) // 2) for seconds in (rise, fall))
    if up:
        audio[:up] *= np.linspace(0.0, 1.0, up, dtype=np.float32)
    if down:
        audio[-down:] *= np.linspace(1.0, 0.0, down, dtype=np.float32)
    return audio


def find_splits(audio: np.ndarray, sizes: list[float]) -> list[int] | None:
    """Where to cut one recording of several sentences back into its sentences: the sample in the middle of each
    silence between them, or None when that is not certain (the sentences are then voiced one by one).

    sizes are the sentences' phoneme counts: each cut must be a real silence (SPLIT_SILENCE) near where that share
    of the speech ends, and every piece must be about as long as its size says."""
    hop = SAMPLE_RATE // 100
    count = len(audio) // hop
    if len(sizes) < 2 or count < 20 or min(sizes) <= 0:
        return None
    level = np.sqrt((audio[:count * hop].reshape(count, hop) ** 2).mean(axis=1))
    quiet = level < 0.03 * max(float(level.max()), 1e-6)
    silences, start = [], None
    for index, still in enumerate([*quiet, False]):
        if still and start is None:
            start = index
        elif not still and start is not None:
            if start > 0 and index < count and (index - start) / 100 >= SPLIT_SILENCE:
                silences.append(((start + index) / 200, (index - start) / 100))
            start = None
    total, reach, cuts, said = count / 100, 0.0, [], sum(sizes)
    window = max(0.45, 0.14 * total)
    for size in sizes[:-1]:
        reach += size
        near = [(abs(middle - total * reach / said) - 1.5 * length, middle) for middle, length in silences
                if abs(middle - total * reach / said) <= window and (not cuts or middle > cuts[-1])]
        if not near:
            return None
        cuts.append(min(near)[1])
    edges = [0.0, *cuts, total]
    for one, two, size in zip(edges, edges[1:], sizes):
        if not 0.6 <= ((two - one) / total) / (size / said) <= 1.7:
            return None
    return [round(cut * SAMPLE_RATE) for cut in cuts]


def quiet_stretches(audio: np.ndarray, shortest: float = 0.1) -> list[tuple[int, int]]:
    """The silences inside one recording as (first, last) sample, none at its edges."""
    hop = SAMPLE_RATE // 200
    count = len(audio) // hop
    if count < 40:
        return []
    level = np.sqrt((audio[:count * hop].reshape(count, hop) ** 2).mean(axis=1))
    quiet = level < 0.025 * max(float(np.percentile(level, 99)), 1e-6)
    found, start = [], None
    for index, still in enumerate([*quiet, False]):
        if still and start is None:
            start = index
        elif not still and start is not None:
            if start > 0 and index < count and (index - start) * hop >= shortest * SAMPLE_RATE:
                found.append((start * hop, index * hop))
            start = None
    return found


def run_on(audio: np.ndarray, sentence: str) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """A long sentence in one breath: the stops Kokoro makes at its commas become short ones (RUN_COMMA), each a little
    different, and a sentence too long for one breath keeps one real one near its middle. Only silence is taken out,
    never a sound. Returns the audio and its silences, (start, end, how long Kokoro made it) in seconds."""
    rests = quiet_stretches(audio)
    if len(sentence.split()) < RUN_WORDS or not rests:
        return audio, [(first / SAMPLE_RATE, last / SAMPLE_RATE, (last - first) / SAMPLE_RATE) for first, last in rests]
    breath = None
    if len(audio) > RUN_SECONDS * SAMPLE_RATE:  # The rest nearest the middle, a long one before a short one.
        breath = min(range(len(rests)), key=lambda at: abs(sum(rests[at]) / 2 / len(audio) - 0.5)
                     - 0.5 * (rests[at][1] - rests[at][0]) / SAMPLE_RATE)
        if not 0.25 < sum(rests[breath]) / 2 / len(audio) < 0.75:
            breath = None
    pieces, silences, cursor, length = [], [], 0, 0
    ease = round(0.004 * SAMPLE_RATE)
    for number, (first, last) in enumerate(rests):
        low, high = RUN_BREATH if number == breath else RUN_COMMA
        want = round((low + (high - low) * _chance('comma', sentence, number)) * SAMPLE_RATE)
        want = min(want, last - first)
        head = audio[cursor:first + want // 2].copy()
        cursor = last - (want - want // 2)
        if last - first > want:  # Both cut edges are eased, so the faint noise in the silence does not tick.
            head[-ease:] *= np.linspace(1, 0, ease, dtype=np.float32)
            audio = audio.copy()
            audio[cursor:cursor + ease] *= np.linspace(0, 1, ease, dtype=np.float32)
        pieces.append(head)
        length += len(head)
        silences.append(((length - want // 2) / SAMPLE_RATE, (length + want - want // 2) / SAMPLE_RATE,
                         (last - first) / SAMPLE_RATE))
    pieces.append(audio[cursor:])
    return np.concatenate(pieces), silences


def clause_spans(sentence: str, seconds: float, rests: list[tuple[float, float, float]],
                 weights: list[float] | None = None) -> list[tuple[int, float, float]]:
    """A sentence's parts between its commas as (words, start, end). Kokoro does not stop at every comma, and now and then
    it stops where there is none, so each silence goes to the comma nearest to where that many words would have been said;
    the whole sentence is one part when none fits."""
    tokens = sentence.split()
    if weights is None or len(weights) != len(tokens):
        weights = [syllables(token) for token in tokens]
    stops = [at + 1 for at, token in enumerate(tokens[:-1]) if re.search(r'[,;:—–]["\'”’)]*$', token)]
    # Every silence with every comma, and the cheapest chain through them: between two of its links the words must take
    # about as long as their weights say, and a silence that is given to no comma costs more the longer Kokoro made it
    # (0.12 s is a hard consonant, 0.4 s is a comma).
    share = (seconds - sum(end - start for start, end, _ in rests)) / max(1e-6, sum(weights))
    nodes = [(0, 0.0, 0.0, -1), *((stop, start, end, number) for number, (start, end, _) in enumerate(rests) for stop in stops),
             (len(tokens), seconds, seconds, len(rests))]
    best: list[tuple[float, tuple]] = [(0.0, (nodes[0],))]
    for at, start, end, number in nodes[1:]:
        ways = []
        for (word, _, begin, before), (cost, chain) in zip(nodes, best):
            if word < at and before < number:
                between = rests[before + 1:number]
                silent = sum(two - one for one, two, _ in between)
                ways.append((cost + abs(start - begin - silent - share * sum(weights[word:at]))
                             + sum(CLAUSE_MISS * max(0.0, was - 0.1) for _, _, was in between), chain + ((at, start, end, number),)))
        best.append(min(ways, key=lambda way: way[0]))
    chain = best[-1][1]
    return [(two[0] - one[0], one[2], two[1]) for one, two in zip(chain, chain[1:])]


def write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    samples = np.clip(audio, -1.0, 1.0)
    data = (samples * 32767).astype('<i2')
    channels = 1 if data.ndim == 1 else data.shape[1]
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(data.tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), 'rb') as stream:
        if stream.getsampwidth() != 2:
            raise VoiceError('The Windows voice wrote an unexpected audio format.')
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32) / 32768
        channels, rate = stream.getnchannels(), stream.getframerate()
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        positions = np.arange(0, len(data), rate / SAMPLE_RATE)
        data = np.interp(positions, np.arange(len(data)), data).astype(np.float32)
    return data


def clarify(audio: np.ndarray, rate: int = SAMPLE_RATE, bands=CLARITY) -> np.ndarray:
    """A deep voice made easy to follow: a gentle equaliser, applied to one line at a time without smearing."""
    if len(audio) < 64:
        return audio
    freqs = np.fft.rfftfreq(len(audio), 1 / rate)
    gain = np.zeros(len(freqs))
    for low, high, decibels in bands:
        # Each band fades in and out over a third of an octave, so no edge can ring.
        rise = np.clip(np.log2(np.maximum(freqs, 1e-3) / max(low, 1e-3)) * 3 + 0.5, 0, 1) if low else 1.0
        fall = np.clip(np.log2(high / np.maximum(freqs, 1e-3)) * 3 + 0.5, 0, 1)
        gain += decibels * rise * fall
    shaped = np.fft.irfft(np.fft.rfft(audio) * 10 ** (gain / 20), n=len(audio))
    return shaped.astype(np.float32)


class KokoroVoice:
    """Natural offline voice. Thread-safe: phonemization is locked inside kokoro-onnx."""

    name = 'kokoro'

    def __init__(self, voice: str = DEFAULT_VOICE, speed: float = SPEED, workers: int | None = None, *,
                 say_as=None, pace_variation: float | None = None):
        if voice not in VOICES:
            raise VoiceError(f'Unknown voice: {voice}.')
        self.voice, self.speed = voice, speed
        self.label, self.lang = VOICES[voice]
        self.workers = workers or max(1, min(5, (os.cpu_count() or 4) // 3))
        self.say_as = _pronouncer(say_as)
        self.pace_variation = (_number('VOICE_PACE_VARIATION', PACE_VARIATION, 0.0, 0.15)
                               if pace_variation is None else pace_variation)
        self._style = None
        self.hears = False  # make_voice: the finished words are heard back for their real times.
        self.delivery = 'plain'  # 'story': tell_story.

    def use_say_as(self, extra: dict | None) -> None:
        self.say_as = Pronouncer(extra)

    def pace_of(self, sentence: str, reveal: bool = False) -> float:
        """The speed one sentence is read at."""
        if self.delivery == 'story':
            return min(self.speed, _number('VOICE_STORY_SPEED', STORY_SPEED, 0.7, 1.1)) * story_pace(sentence)
        return self.speed * pace(sentence, reveal=reveal, amount=self.pace_variation)

    def style(self):
        """What Kokoro is asked to speak with: a voice's name, or the mix of several voices."""
        if self.voice not in BLENDS:
            return self.voice
        if self._style is None:
            model = kokoro_model()
            self._style = sum(model.get_voice_style(name) * share for name, share in BLENDS[self.voice]).astype(np.float32)
        return self._style

    def prepare(self) -> None:
        kokoro_model()

    def _phonemes(self, sentence: str) -> str:
        model = kokoro_model()
        return self.say_as.phonemes(sentence, lambda words: model.tokenizer.phonemize(words, self.lang))

    def _spoken(self, text: str) -> str:
        return spoken_form(text, self.say_as.table, letter_a='eigh')  # Kokoro reads a lone "A" as the article.

    @staticmethod
    def _weights(text: str, phonemes: str) -> list[float]:
        """Word lengths from the phonemes, else from the syllables really said (dates and years are longer)."""
        return phoneme_weights(text.split(), phonemes) or spoken_weights(text)

    def _line(self, text: str) -> tuple[np.ndarray, list[float] | None]:
        """One line: each sentence at its own pace, with real pauses at ellipses and line breaks."""
        model, story = kokoro_model(), self.delivery == 'story'

        def sentences(words: str) -> list[tuple[str, float, bool]]:
            """(sentence, the pause its ellipsis or line break asks for, follows a reveal pause), in order."""
            out = []
            for part, pause, reveal in segments(words):
                each = split_sentences(part)
                out += [(sentence, pause if number == len(each) - 1 else 0.0, reveal and number == 0)
                        for number, sentence in enumerate(each)]
            return out

        spoken = sentences(self._spoken(text))
        # The written sentences beside the spoken ones ("1959" is one word and three): the captions count these.
        written = [sentence for sentence, _, _ in sentences(text)] if story else []
        pieces, said, spans, gap, length = [], [], [], STOP_PAUSE, 0
        for at, (sentence, pause, reveal) in enumerate(spoken):
            phonemes = self._phonemes(sentence)
            audio = np.zeros(0, dtype=np.float32)
            if phonemes:
                audio, _ = model.create(phonemes, self.style(), speed=self.pace_of(sentence, reveal), lang=self.lang,
                                        is_phonemes=True)
                audio = trim_silence(np.asarray(audio, dtype=np.float32))
            if len(audio):
                rests = []
                if story:
                    audio, rests = run_on(audio, sentence)
                if pieces:
                    pieces.append(_silence(gap))
                    length += len(pieces[-1])
                pieces.append(fade_edges(audio))
                if len(written) == len(spoken):
                    begin = length / SAMPLE_RATE
                    spans += [(count, begin + first, begin + last) for count, first, last
                              in clause_spans(written[at], len(audio) / SAMPLE_RATE, rests, self._weights(written[at], phonemes))]
                length += len(audio)
                said.append(phonemes)
            if story and at + 1 < len(spoken):
                pause = (pause * (0.85 + 0.3 * _chance('held inside', sentence)) if pause
                         else story_gap(sentence, spoken[at + 1][0]))
            gap = pause or STOP_PAUSE
        if not pieces:
            raise VoiceError(f'Nothing to say in: {text!r}')
        audio = np.concatenate(pieces)
        if self.voice in BLENDS:
            audio = clarify(audio)
        weights = self._weights(text, ' '.join(said))
        return audio, LineWeights(weights, spans) if story else weights

    def _group(self, lines: list[str]) -> list[tuple[np.ndarray, list[float] | None]]:
        """Several short sentences in one breath: one Kokoro call, cut at the silences between them. The pitch then
        carries on from sentence to sentence. Voiced one by one when the cuts are not certain."""
        if len(lines) > 1:
            said = [self._phonemes(self._spoken(line)) for line in lines]
            if all(said):
                speed = float(np.mean([self.pace_of(line) for line in lines]))
                audio, _ = kokoro_model().create(' '.join(said), self.style(), speed=speed, lang=self.lang, is_phonemes=True)
                # The room at the edges stays: without it the group's first and last sounds were cut hard (a tick).
                audio = trim_silence(np.asarray(audio, dtype=np.float32))
                cuts = find_splits(audio, [len(STRESS.sub('', PUNCTUATION.sub('', part))) for part in said])
                if cuts is not None:
                    if self.voice in BLENDS:
                        audio = clarify(audio)
                    return [(piece, self._weights(line, part)) for piece, line, part
                            in zip(np.split(audio, cuts), lines, said)]
        return [self._line(line) for line in lines]

    def synthesize(self, lines: list[str], pauses: list[float] | None = None) -> list[tuple[np.ndarray, list[float] | None]]:
        """Every line's audio and word weights. pauses (narrate's, one per line) keep two sentences with a long
        silence between them out of one breath."""
        groups = line_groups(lines, pauses)
        # Longest groups first, so a long one never starts last while the other workers sit idle.
        order = sorted(range(len(groups)), key=lambda number: sum(len(lines[index]) for index in groups[number]),
                       reverse=True)
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='voice') as pool:
            futures = {number: pool.submit(self._group, [lines[index] for index in groups[number]]) for number in order}
            return [result for number in range(len(groups)) for result in futures[number].result()]


def line_groups(lines: list[str], pauses: list[float] | None = None) -> list[list[int]]:
    """Which lines are voiced in one breath: runs of short whole sentences (GROUP_*), as line numbers."""
    def short(line: str) -> bool:
        return (len(line.split()) <= GROUP_LINE_WORDS and line.rstrip('"\'”’) ')[-1:] in ('.', '!', '?')
                and not SEPARATOR.search(line) and not ENDS_IN_ELLIPSIS.search(line) and len(split_sentences(line)) == 1)

    groups: list[list[int]] = []
    for index, line in enumerate(lines):
        last = groups[-1] if groups else None
        if (last and len(last) < GROUP_LINES and short(line) and short(lines[last[-1]])
                and (pauses is None or pauses[last[-1]] <= GROUP_GAP)
                and sum(len(lines[at].split()) for at in last) + len(line.split()) <= GROUP_WORDS):
            last.append(index)
        else:
            groups.append([index])
    return groups


WINDOWS_SCRIPT = r'''
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = 1
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
Get-ChildItem -LiteralPath $env:LOCAL_SHORTS_VOICE_DIR -Filter *.txt | ForEach-Object {
  $synth.SetOutputToWaveFile([IO.Path]::ChangeExtension($_.FullName, '.wav'), $format)
  $synth.Speak([IO.File]::ReadAllText($_.FullName))
}
$synth.SetOutputToNull()
$synth.Dispose()
'''


class WindowsVoice:
    """The built-in Windows voice: always available, more robotic than Kokoro."""

    name = 'windows'
    label = 'Windows voice'

    def __init__(self, voice: str = 'windows', *, say_as=None):
        self.voice = 'windows'
        self.say_as = _pronouncer(say_as)

    def use_say_as(self, extra: dict | None) -> None:
        self.say_as = Pronouncer(extra)

    def prepare(self) -> None:
        return None

    def synthesize(self, lines: list[str]) -> list[tuple[np.ndarray, None]]:
        with tempfile.TemporaryDirectory(prefix='local-shorts-voice-') as temp:
            folder = Path(temp)
            for index, line in enumerate(lines):
                (folder / f'{index:03d}.txt').write_text(
                    self.say_as.respell(spoken_form(line, self.say_as.table)), encoding='utf-8')
            try:
                result = subprocess.run(
                    ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', WINDOWS_SCRIPT],
                    env={**os.environ, 'LOCAL_SHORTS_VOICE_DIR': str(folder)}, capture_output=True,
                    text=True, encoding='utf-8', errors='replace', timeout=300)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise VoiceError(f'The Windows voice is unavailable: {exc}') from None
            if result.returncode:
                raise VoiceError('The Windows voice failed: ' + (result.stderr.strip()[-300:] or 'no details'))
            return [(read_wav(folder / f'{index:03d}.wav'), None) for index in range(len(lines))]


# ----- Chatterbox, through the bridge ---------------------------------------------------------------------------

class ChatterboxBridge:
    """The Chatterbox process (tools/chatterbox_bridge.py in .tools/tts-venv), one JSON message per line each way.

    The model stays loaded between requests, so every chapter after the first starts at once.
    """

    def __init__(self, python: str | Path, script: str | Path = BRIDGE_SCRIPT, log_path: str | Path = BRIDGE_LOG):
        self.python, self.script, self.log_path = str(python), str(script), Path(log_path)
        self.process = None
        self._replies: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._log = None
        self._next = 0
        _bridges.add(self)

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> None:
        if self.alive():
            return
        if not Path(self.python).is_file():
            raise VoiceError(f'Chatterbox is not installed: {self.python} is missing.')
        # No keys go to the voice process; the models are read from disk only.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(('ANTHROPIC', 'CLAUDE', 'YOUTUBE', 'PEXELS', 'PIXABAY', 'COVERR'))}
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                   PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        env.pop('PYTHONPATH', None)
        env.pop('VIRTUAL_ENV', None)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, 'ab')
        self._replies = queue.Queue()
        try:
            self.process = subprocess.Popen(
                [self.python, '-u', self.script, '--serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log, cwd=str(ROOT), env=env,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0)
        except OSError as exc:
            self._close_log()
            raise VoiceError(f'Chatterbox could not start: {exc}') from None
        threading.Thread(target=self._read, args=(self.process, self._replies), daemon=True,
                         name='chatterbox-bridge').start()

    @staticmethod
    def _read(process, replies) -> None:
        try:
            for raw in process.stdout:
                replies.put(raw)
        except (OSError, ValueError):  # The pipe was closed under the reader.
            pass
        replies.put(None)

    def request(self, message: dict, timeout: float, step_timeout: float | None = None) -> dict:
        """Send one message and wait for its answer; any failure kills the process and raises VoiceError.

        timeout is the wait for the first word from the bridge; each progress line (one per finished item) gives
        it step_timeout more, so a stuck item is caught in minutes however long the chapter is.
        """
        with self._lock:
            self.start()
            self._next += 1
            ident = self._next
            try:
                self.process.stdin.write((json.dumps({**message, 'id': ident}) + '\n').encode('utf-8'))
                self.process.stdin.flush()
            except OSError as exc:
                self.close(kill=True)
                raise VoiceError(f'Chatterbox stopped: {exc}. {self.log_tail()}') from None
            deadline = time.monotonic() + timeout
            while True:
                left = deadline - time.monotonic()
                try:
                    if left <= 0:
                        raise queue.Empty
                    raw = self._replies.get(timeout=left)
                except queue.Empty:
                    self.close(kill=True)
                    raise VoiceError(f'Chatterbox took too long. {self.log_tail()}') from None
                if raw is None:  # The process closed its output: it has stopped.
                    code = None
                    try:
                        code = self.process.wait(timeout=5)
                    except (subprocess.TimeoutExpired, AttributeError):
                        pass
                    self.close(kill=True)
                    raise VoiceError(f'Chatterbox stopped (exit code {code}). {self.log_tail()}')
                try:
                    reply = json.loads(raw.decode('utf-8', 'replace'))
                except ValueError:
                    continue  # Anything a library printed to stdout.
                if not isinstance(reply, dict) or reply.get('id') != ident:
                    continue
                if 'ok' not in reply:  # Progress: one more item is done.
                    deadline = max(deadline, time.monotonic() + (step_timeout or timeout))
                    continue
                if not reply.get('ok'):
                    raise VoiceError('Chatterbox failed: ' + str(reply.get('error') or 'no details')[:400])
                return reply

    def log_tail(self, size: int = 400) -> str:
        try:
            data = self.log_path.read_bytes()[-size:]
        except OSError:
            return ''
        return 'Last log lines: ' + data.decode('utf-8', 'replace').strip() if data.strip() else ''

    def _close_log(self) -> None:
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    def close(self, kill: bool = False) -> None:
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            try:
                if not kill:
                    process.stdin.write(b'{"op": "quit", "id": 0}\n')
                    process.stdin.flush()
                    process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        if process is not None:
            for pipe in (process.stdin, process.stdout):
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        self._close_log()


@atexit.register
def _close_bridges() -> None:
    for bridge in list(_bridges):
        bridge.close()


def reference_clip(voice: str = 'am_shadow', folder: Path | None = None) -> Path | None:
    """The clip Chatterbox copies the channel's voice from, made once with Kokoro; None when it cannot be made."""
    folder = Path(folder or REFERENCE_DIR)
    path = folder / f'{voice}_reference.wav'
    if path.is_file():
        return path
    if voice not in VOICES or not kokoro_ready():
        return None
    folder.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part.wav')
    lines = list(REFERENCE_LINES)
    narrate(KokoroVoice(voice, 1.0, say_as=Pronouncer(builtin=False)), lines, temp,
            pauses=[0.3] * (len(lines) - 1) + [0.1])
    os.replace(temp, path)
    return path


class ChatterboxVoice:
    """Chatterbox TTS in its own environment, copying the channel's Kokoro voice; Kokoro takes over if it fails.

    Same interface as KokoroVoice: prepare(), synthesize(lines) -> [(audio, word weights or None)].
    """

    def __init__(self, voice: str = DEFAULT_VOICE, speed: float = SPEED, *, fallback=None, bridge=None,
                 settings: dict | None = None, say_as=None, reference_maker=None):
        self.voice, self.speed = voice, speed
        self.settings = dict(settings or chatterbox_settings())
        self.fallback = fallback if fallback is not None else base_voice(voice, speed)
        self.bridge = bridge
        self.say_as = _pronouncer(say_as)
        self.reference_maker = reference_maker or reference_clip
        self.failed: str | None = None
        self.notes: list[str] = []
        self.device = None
        self.timings: list[dict] = []  # Per synthesize call: lines, seconds of speech, seconds taken.
        self._reference = None
        self._ready = False
        self._lock = threading.RLock()

    @property
    def name(self) -> str:
        return getattr(self.fallback, 'name', 'kokoro') if self.failed else 'chatterbox'

    @property
    def label(self) -> str:
        if self.failed:
            return getattr(self.fallback, 'label', 'Kokoro')
        source = ('its own voice' if self._reference == '' else
                  VOICES[self.voice][0].split(':')[0] + ' copied' if self.voice in VOICES else 'a copied voice')
        return f'Chatterbox ({source})'

    def use_say_as(self, extra: dict | None) -> None:
        self.say_as = Pronouncer(extra)
        if hasattr(self.fallback, 'use_say_as'):
            self.fallback.use_say_as(extra)

    def _job_settings(self) -> dict:
        settings = {key: value for key, value in self.settings.items() if key != 'python'}
        settings['reference'] = self._reference or ''
        return settings

    def _resolve_reference(self) -> str:
        chosen = str(self.settings.get('reference') or '').strip()
        if chosen.lower() in ('builtin', 'none', 'default'):
            return ''
        if chosen:
            if not Path(chosen).is_file():
                raise VoiceError(f'The Chatterbox reference clip is missing: {chosen}')
            return str(Path(chosen).resolve())
        clip = self.reference_maker(self.voice) if self.voice in VOICES else None
        if clip is None:
            self.notes.append('No reference clip of the channel voice could be made; Chatterbox uses its own voice.')
            return ''
        return str(Path(clip).resolve())

    def _start(self) -> None:
        if self._reference is None:
            self._reference = self._resolve_reference()
        if self.bridge is None:
            self.bridge = ChatterboxBridge(self.settings['python'])
        reply = self.bridge.request({'op': 'load', 'settings': self._job_settings()}, timeout=LOAD_TIMEOUT)
        self.device = reply.get('device')
        self._ready = True
        logger.info('Chatterbox ready on %s in %.1f s.', self.device, float(reply.get('load_seconds') or 0))

    def _fail(self, reason) -> None:
        self.failed = str(reason)[:500] or 'no details'
        note = f'Chatterbox failed ({self.failed}); the Kokoro voice is used instead.'
        self.notes.append(note)
        logger.warning(note)
        if self.bridge is not None:
            self.bridge.close(kill=True)

    def prepare(self) -> None:
        with self._lock:
            if not self.failed and not self._ready:
                try:
                    self._start()
                except Exception as exc:  # noqa: BLE001 - any failure means the Kokoro voice takes over.
                    self._fail(exc)
            failed = self.failed
        if failed:
            self.fallback.prepare()

    def synthesize(self, lines: list[str], pauses: list[float] | None = None) -> list[tuple[np.ndarray, None]]:
        with self._lock:
            reason = None
            for attempt in range(2):  # One restart of the bridge, then Kokoro.
                if self.failed:
                    break
                try:
                    if not self._ready:
                        self._start()
                    return self._speak(lines)
                except Exception as exc:  # noqa: BLE001
                    reason = exc
                    self._ready = False
                    if self.bridge is not None:
                        self.bridge.close(kill=True)
                    logger.warning('Chatterbox attempt %d failed: %s', attempt + 1, exc)
            if not self.failed:
                self._fail(reason)
        if pauses is not None and isinstance(self.fallback, KokoroVoice):
            return self.fallback.synthesize(lines, pauses=pauses)
        return self.fallback.synthesize(lines)

    def _speak(self, lines: list[str]) -> list[tuple[np.ndarray, None]]:
        with tempfile.TemporaryDirectory(prefix='yt-shorts-chatterbox-') as temp:
            folder, items, layout = Path(temp), [], []
            for line in lines:
                units = []
                for part, pause, _reveal in segments(spoken_form(line, self.say_as.table)):
                    chunks = chunk_sentences(part)
                    for number, chunk in enumerate(chunks):
                        text = self.say_as.respell(chunk)
                        items.append({'text': text, 'out': str(folder / f'{len(items):04d}.wav'),
                                      # Longer than this is a glitch (a loop or a long hum): the bridge tries again.
                                      'max_seconds': round(max(4.0, 2.0 + 0.11 * len(text)), 2)})
                        units.append((len(items) - 1, STOP_PAUSE if number < len(chunks) - 1 else pause or STOP_PAUSE))
                if not units:
                    raise VoiceError(f'Nothing to say in: {line!r}')
                layout.append(units)
            began = time.monotonic()
            # The first item also warms the model up; on the processor every item is far slower.
            step = STEP_TIMEOUT_GPU if self.device in (None, 'cuda') else STEP_TIMEOUT_CPU
            reply = self.bridge.request({'op': 'speak', 'settings': self._job_settings(), 'items': items},
                                        timeout=step + 60, step_timeout=step)
            took = time.monotonic() - began
            self.device = reply.get('device', self.device)
            results, spoken = [], 0.0
            for line, units in zip(lines, layout):
                pieces, gap = [], 0.0
                for item, after in units:
                    audio = trim_silence(read_wav(Path(items[item]['out'])))
                    if not len(audio):
                        continue
                    if pieces:
                        pieces.append(_silence(gap))
                    pieces.append(audio)
                    gap = after
                if not pieces:
                    raise VoiceError(f'Chatterbox said nothing for: {line!r}')
                audio = np.concatenate(pieces)
                spoken += len(audio) / SAMPLE_RATE
                results.append((audio, None))
        self.timings.append({'lines': len(lines), 'speech_seconds': round(spoken, 2), 'seconds': round(took, 2),
                             'device': self.device})
        return results

    def close(self) -> None:
        if self.bridge is not None:
            self.bridge.close()


def base_voice(voice: str = DEFAULT_VOICE, speed: float = SPEED):
    """Kokoro when installed, else the Windows voice."""
    return KokoroVoice(voice, speed) if kokoro_ready() else WindowsVoice()


def make_voice(voice: str = DEFAULT_VOICE, speed: float = SPEED, engine: str | None = None):
    """The voice VOICE_ENGINE asks for: Chatterbox (Kokoro behind it), else Kokoro when installed, else Windows."""
    base = base_voice(voice, speed)
    if isinstance(base, KokoroVoice):
        import storyvoice
        base.hears = storyvoice.times_ready()   # narrate then asks a listener when each word was said.
    chosen = (engine or voice_engine_setting()).strip().lower()
    if chosen == 'chatterbox':
        settings = chatterbox_settings()
        if chatterbox_ready(settings):
            return ChatterboxVoice(voice, speed, fallback=base, settings=settings)
        logger.warning('VOICE_ENGINE=chatterbox, but Chatterbox is not installed in .tools/tts-venv; '
                       'the Kokoro voice is used.')
    return base


def _hear_back(texts: list[str], results: list) -> list:
    """The real times of a voice's words (storyvoice.timed). Without them the captions are what they were: a share of the line."""
    try:
        import storyvoice
        return storyvoice.timed(texts, list(results))
    except Exception:  # noqa: BLE001 - never without a video for it
        logger.warning('The voice could not be heard back: its word times are estimated.', exc_info=True)
        return results


def narrate(engine, lines: list[str], path: Path, pauses: list[float] | None = None) -> dict:
    """Voice every line, join them with short pauses and save one WAV with exact line and word times.

    pauses, when given, is the silence after each line (one per line); otherwise the shorts' pacing is used.
    A line that ends in an ellipsis is held a little longer, and longer still before a short reveal.
    A [pause], inside a line, at either end of one or as a line of its own, is a held silence (held_pause) in place of
    whatever pause was planned there. It is not in the 'lines' or 'words' that come back; a line of its own comes back
    as an empty line, so there is still one row per line. After tell_story the other gaps are story_pauses'.
    """
    if not lines:
        raise VoiceError('The script has no lines to voice.')
    if pauses is not None and len(pauses) != len(lines):
        raise ValueError('Give one pause per line.')
    cut = [split_pauses(line) for line in lines]
    # Every piece to say: (line number, words). held: the pieces a [pause] comes after; -1 is the narration's start.
    said, held = [], set()
    for index, (parts, lead, trail) in enumerate(cut):
        if lead:
            held.add(len(said) - 1)
        for number, part in enumerate(parts):
            if number:
                held.add(len(said) - 1)
            said.append((index, part))
        if trail:
            held.add(len(said) - 1)
    if not said:
        raise VoiceError('The script has no lines to voice.')
    texts = [part for _, part in said]
    # The planned pause belongs to the last piece of its line; one inside a line always has its mark.
    planned = [pauses[index] if pauses is not None else END_PAUSE if at == len(said) - 1 else HOOK_PAUSE if index == 0
               else LINE_PAUSE for at, (index, _) in enumerate(said)]
    if pauses is not None and said[-1][0] < len(lines) - 1:  # Only marks follow it: the end keeps its own pause.
        planned[-1] = max(planned[-1], pauses[-1])
    story = getattr(engine, 'delivery', 'plain') == 'story'
    detail = re.findall(r'\w+', str(getattr(engine, 'last_detail', '') or '').lower())[:5] if story else []
    if story:
        planned = story_pauses(texts, planned)
    gaps = []
    for at, (text, pause) in enumerate(zip(texts, planned)):
        following = texts[at + 1] if at + 1 < len(texts) else ''
        if at in held:
            pause = held_pause(text, following) if following else max(pause, held_pause(text))
            if detail and re.findall(r'\w+', following.lower())[:5] == detail:
                pause = HELD_PAUSE[1]
        elif following and ENDS_IN_ELLIPSIS.search(text.rstrip()):
            pause = max(pause, REVEAL_PAUSE if len(following.split()) <= REVEAL_WORDS else ELLIPSIS_PAUSE)
            if story:
                pause = min(pause, STORY_LONGEST)
        gaps.append(pause)
    # A voice that reads short sentences in one breath (Kokoro) is told where the long silences are.
    results = (engine.synthesize(texts, pauses=gaps) if isinstance(engine, KokoroVoice) or getattr(engine, 'takes_pauses', False) is True
               else engine.synthesize(texts))
    if getattr(engine, 'hears', False) is True:
        results = _hear_back(texts, results)
    pieces, words, cursor, times = [], [], 0, {}
    if -1 in held:
        pieces.append(_silence(held_pause('', texts[0])))
        cursor = len(pieces[0])
    for (index, text), pause, (audio, weights) in zip(said, gaps, results):
        audio = np.asarray(audio, dtype=np.float32)
        loud = trim_silence(audio)
        if not len(loud):
            raise VoiceError(f'Line {index + 1} produced no speech.')
        if getattr(weights, 'spans', None):  # They were counted from the first sample of the untrimmed audio.
            cut_off = _trimmed_head(audio) / SAMPLE_RATE
            weights = LineWeights(weights, [(count, max(0.0, first - cut_off), max(0.0, last - cut_off))
                                            for count, first, last in weights.spans])
        audio = fade_edges(loud)
        start, end = cursor / SAMPLE_RATE, (cursor + len(audio)) / SAMPLE_RATE
        times[index] = (times.get(index, (start, end))[0], end)
        words.extend({**word, 'line': index, **({'exact': True} if heard_words(weights) else {})} for word in time_words(text, start, end, weights))
        silence = _silence(pause)
        pieces += [audio, silence]
        cursor += len(audio) + len(silence)
    info, latest = [], 0.0
    for index in reversed(range(len(lines))):  # A line that was only a mark sits, with no length, where the voice goes on.
        start, end = times.get(index) or (latest or max(end for _, end in times.values()),) * 2
        latest = start
        info.insert(0, {'index': index, 'text': ' '.join(cut[index][0]), 'start': round(start, 3), 'end': round(end, 3)})
    audio = np.concatenate(pieces)
    audio *= min(1.0, 0.89 / max(float(np.max(np.abs(audio))), 1e-6))
    write_wav(path, audio)
    return {'file': str(path), 'duration': round(len(audio) / SAMPLE_RATE, 3), 'lines': info, 'words': words,
            'engine': engine.name, 'voice': engine.voice, 'voice_label': engine.label}
