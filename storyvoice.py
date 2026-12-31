"""The storyteller's voice of the long story videos: an open voice, recorded like a person would and checked like an editor would.

The voice is V1: a volunteer who gave a recording for making voices with (assets/host/voice, licence in its README). It is spoken
by Chatterbox on this PC, free. What this module adds to voice.ChatterboxVoice:

* Short sentences that follow each other are said in one breath and cut apart afterwards, so each has the melody it has in talk.
* Every line is heard back. A line with a wrong, missing or extra word, a rush or a hole in it is recorded again; the best take stays.
* What was heard gives every word its real time, for the captions, the labels and the host's cuts.

Nothing here can stop a video: when hearing fails the takes stay as they are, and when Chatterbox fails Kokoro speaks (voice.py).
STORY_VOICE=channel in .env gives the stories the channel's own voice back.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from local_runtime import executable
import melody
import voice as voices
from voice import SAMPLE_RATE

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'assets' / 'host' / 'voice' / 'story_reference.wav'
HEAR_SCRIPT = ROOT / 'tools' / 'hear_lines.py'
HEAR_MODEL = ROOT / 'models' / 'faster-whisper-large-v3' / 'model.bin'
# Calm, with room between the words. 0.3 and 0.2 until 29 December 2026: the melody inside a sentence was 5 semitones, 6 to 7 with these,
# as many words right and fewer lines recorded twice.
SETTINGS = {'exaggeration': 0.42, 'cfg_weight': 0.28, 'temperature': 0.8, 'seed': 1960}
LABEL = 'Open story voice (a volunteer\'s, free to use)'
TAKES = 3  # The first recording and at most two more of a line that was not right.
BREATH = 30  # Words said in one breath: short neighbours are joined up to this.
SAME_SCENE = 0.95  # Seconds: a longer planned gap is a new scene or a held pause, and never inside a breath.
FAST, SLOW, STEADY = 190, 135, 184  # Words a minute: above FAST a line is slowed down to STEADY, at most by SLOWEST.
SLOWEST = 0.89
RUSHED = 245  # Only this fast is a line recorded again: every reading of a short line is quick, and slowing it down is free.
HOLE = 1.0  # Seconds of silence between two words of one line that nobody planned.
CUT_QUIET = 0.09  # Seconds of quiet a cut between two sentences needs.
PAD = 0.4  # Seconds of silence before and after a recording while it is heard.
HEAR_TIMEOUT = 1800
QUICK_MODEL = ROOT / 'models' / 'faster-whisper-base' / 'model.bin'
QUICK_TIMEOUT = 600
WINDOW = 28.0  # Seconds: the listener takes 30 at a time, however short the sentence is.
BETWEEN = 0.6  # Seconds of quiet between two sentences in one window.
ROOM, ROOM_WAIT = 4.0, 150  # Gigabytes the voice needs on the graphics card, and how many seconds it waits for them.
log = logging.getLogger(__name__)


# ----- choosing the voice ------------------------------------------------------------------------------------------

def wanted() -> bool:
    return voices.voice_setting('STORY_VOICE', 'open').strip().lower() not in ('channel', 'kokoro', 'off')


def make(voice: str, speed: float, fallback=None):
    """The open story voice, or None where it is switched off or not installed (the channel's voice is used then)."""
    if not wanted() or not REFERENCE.is_file():
        return None
    settings = {**voices.chatterbox_settings(), 'model': 'standard', 'reference': str(REFERENCE), **SETTINGS}
    settings['model_dir'] = str(voices.CHATTERBOX_MODELS / 'english')
    if not voices.chatterbox_ready(settings):
        return None
    return StoryVoice(voice, speed, fallback=fallback, settings=settings)


ORDINALS = {'one': 'first', 'two': 'second', 'three': 'third', 'five': 'fifth', 'eight': 'eighth', 'nine': 'ninth', 'twelve': 'twelfth'}


def _number(value: int, ordinal: bool = False) -> str:
    """110 -> 'one hundred ten', 15th -> 'fifteenth'; the 'and' is left out on both sides."""
    words = []
    if value >= 1000:
        words += [_number(value // 1000), 'thousand']
    if value % 1000 >= 100:
        words += [voices.number_words(value % 1000 // 100), 'hundred']
    if value % 100 or not words:
        words.append(voices.number_words(value % 100).replace('-', ' '))
    words = ' '.join(words).split()
    if ordinal:
        last = words[-1]
        words[-1] = ORDINALS.get(last) or (last[:-1] + 'ieth' if last.endswith('y') else last + 'th')
    return ' '.join(words)


# ----- comparing what was written with what was heard ------------------------------------------------------------------

def plain(text: str, say_as=()) -> list[str]:
    """The words of a line as they sound: numbers and dates written out, no marks."""
    said = voices.spoken_form(text, say_as).lower().replace('’', "'").replace('-', ' ').replace('—', ' ')
    said = re.sub(r'(?<=\d),(?=\d{3})', '', said)
    said = re.sub(r'\b(\d{1,6})(st|nd|rd|th)?\b', lambda found: ' ' + _number(int(found[1]), bool(found[2])) + ' ', said)
    said = re.sub(r'\ba (?=hundred|thousand)', 'one ', said)
    said = re.sub(r'\b(hundred|thousand) and (?=[a-z]+)', r'\1 ', said)
    return [word.strip("'") for word in re.findall(r"[a-z0-9']+", said) if word.strip("'")]


def _skeleton(word: str) -> str:
    """How a word sounds, roughly: Ducat, Duckett and Duckat are the same here."""
    word = re.sub(r"[^a-z0-9]", '', word)
    word = re.sub(r'ph', 'f', re.sub(r'ck|q|c(?![eiyh])', 'k', re.sub(r'c(?=[eiy])', 's', word)))
    word = re.sub(r'(?<=\w)h|gh', '', word)
    head, tail = word[:1], re.sub(r'[aeiouyw]', '', word[1:])
    return re.sub(r'(.)\1+', r'\1', ('a' if head in 'aeiou' else head) + tail)


def alike(one: str, other: str) -> bool:
    """The same word, or one name spelled two ways. "he'd" said as "he" is what people do; "wasn't" said as "was" is another story."""
    if one == other or _skeleton(one) == _skeleton(other):
        return True
    if re.sub(r"'(d|ll|ve|s|re)$", '', one) == re.sub(r"'(d|ll|ve|s|re)$", '', other):
        return True
    return min(len(one), len(other)) >= 4 and SequenceMatcher(None, one, other).ratio() >= 0.75


def wrong_words(wanted_words: list[str], heard: list[str]) -> int:
    """How many words are missing, extra or different. Two words heard as one (light house) are not a mistake."""
    count = 0
    for kind, a, b, c, d in SequenceMatcher(None, wanted_words, heard, autojunk=False).get_opcodes():
        if kind == 'equal':
            continue
        one, other = wanted_words[a:b], heard[c:d]
        if one and other and alike(''.join(one), ''.join(other)):
            continue
        if len(one) == len(other):
            count += sum(not alike(x, y) for x, y in zip(one, other))
        else:
            count += max(len(one), len(other))
    return count


def match(tokens: list[str], heard: list[dict], length: float) -> list[tuple[int, float, float]] | None:
    """The written words' real times as voice.LineWeights spans (words, start, end), or None when they cannot be told apart.
    Written words that were not found by themselves ("1900", said as two) share the time between their neighbours."""
    written = [''.join(plain(token)) for token in tokens]
    said = [''.join(plain(word['word'])) for word in heard]
    found: dict[int, tuple[float, float]] = {}
    for kind, a, b, c, d in SequenceMatcher(None, written, said, autojunk=False).get_opcodes():
        if kind == 'equal' or (kind == 'replace' and b - a == d - c and all(alike(x, y) for x, y in zip(written[a:b], said[c:d]))):
            for index in range(b - a):
                if written[a + index]:
                    found[a + index] = (float(heard[c + index]['start']), float(heard[c + index]['end']))
    if len(found) < max(1, len(tokens) * 0.6):
        return None
    spans, at, clock = [], 0, 0.0
    while at < len(tokens):
        if at in found:
            start, end = max(clock, found[at][0]), found[at][1]
            end = min(length, max(end, start + 0.04))
            spans.append((1, start, end))
            clock, at = end, at + 1
            continue
        until = next((index for index in range(at, len(tokens)) if index in found), len(tokens))
        end = found[until][0] if until < len(tokens) else length
        end = max(clock + 0.04 * (until - at), end)
        spans.append((until - at, clock, min(length, end)))
        clock, at = min(length, end), until
    if any(end <= start for _, start, end in spans):
        return None
    return spans


# ----- hearing -----------------------------------------------------------------------------------------------------------

def hear(sounds: list[np.ndarray], stop=None, quick: bool = False) -> list[dict]:
    """What a listener hears in each recording, with every word's time from the recording's first sample. quick: the small listener on the
    processor, for the times of words that are known."""
    with tempfile.TemporaryDirectory(prefix='yt-shorts-hear-') as temp:
        folder, quiet = Path(temp), np.zeros(round(PAD * SAMPLE_RATE), np.float32)
        files = []
        for number, sound in enumerate(sounds):
            files.append(str(folder / f'{number:04d}.wav'))
            voices.write_wav(Path(files[-1]), np.concatenate([quiet, sound, quiet]))
        job = folder / 'job.json'
        job.write_text(json.dumps({'files': files, **({'quick': True} if quick else {})}), encoding='utf-8')
        done = subprocess.run([sys.executable, '-X', 'utf8', str(HEAR_SCRIPT), str(job)], capture_output=True, text=True, encoding='utf-8',
                              errors='replace', timeout=QUICK_TIMEOUT if quick else HEAR_TIMEOUT, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                              env={key: value for key, value in os.environ.items() if not key.endswith(('_KEY', '_TOKEN', '_SECRET'))})
        answer = job.with_suffix('.out.json')
        if done.returncode or not answer.is_file():
            raise voices.VoiceError(f'The recordings could not be heard back: {(done.stderr or "").strip()[-300:]}')
        answers = json.loads(answer.read_text(encoding='utf-8'))
    for sound, heard in zip(sounds, answers):
        length = len(sound) / SAMPLE_RATE
        for word in heard['words']:
            word['start'], word['end'] = (round(min(length, max(0.0, float(word[key]) - PAD)), 3) for key in ('start', 'end'))
    return answers


def times_ready() -> bool:
    """Whether the words of a voice that does not tell their times (Kokoro) can be heard back: the small listener is here and not switched off."""
    return voices.voice_setting('VOICE_WORD_TIMES', 'heard').strip().lower() not in ('estimate', 'estimated', 'off', '0') and QUICK_MODEL.is_file() and HEAR_SCRIPT.is_file()


def timed(lines: list[str], results: list[tuple], listener=None) -> list[tuple]:
    """[(audio, weights)] with the real time of every word (voice.LineWeights), for a voice that does not tell them. Kokoro's words were a share
    of the line's length: on the screen they came 0.15 to 0.19 seconds after they were said, one in ten more than 0.36 (40 sentences in two
    voices, 29 December 2026). Heard back they are 0.04 from the sound. A line that is not understood keeps its estimate."""
    quiet, windows, size = np.zeros(round(BETWEEN * SAMPLE_RATE), np.float32), [], 0
    for index, (sound, weights) in enumerate(results):
        if voices.heard_words(weights) or not lines[index].split():
            continue
        sound = np.asarray(sound, np.float32)
        if not windows or size + len(sound) > WINDOW * SAMPLE_RATE:
            windows.append([])
            size = 0
        windows[-1].append((index, size, sound))
        size += len(sound) + len(quiet)
    if not windows:
        return results
    answers = (listener or (lambda sounds: hear(sounds, quick=True)))([np.concatenate([part for _, _, sound in window for part in (sound, quiet)]) for window in windows])
    out = list(results)
    for window, answer in zip(windows, answers):
        for index, first, sound in window:
            begin, length = first / SAMPLE_RATE, len(sound) / SAMPLE_RATE
            mine = [{**word, 'start': min(length, max(0.0, word['start'] - begin)), 'end': min(length, max(0.0, word['end'] - begin))} for word in answer['words']
                    if begin - BETWEEN / 2 <= (word['start'] + word['end']) / 2 < begin + length + BETWEEN / 2]
            tokens = lines[index].split()
            spans = match(tokens, mine, length) if mine else None
            if spans:
                out[index] = (results[index][0], voices.LineWeights([voices.syllables(token) for token in tokens], spans))
    return out


# ----- how a line is told ----------------------------------------------------------------------------------------------------
# Every line came out equally loud (0.2-0.7 dB apart) and equally high (0.5-0.9 semitones): the one thing a listener hears as a machine
# within a minute. A person starts a new thought higher and louder, sinks as it runs on, and gets close and slow for the moment that was
# held back. All of it small: more than this and it is another person.
# The compressor of the voice chain (soundstyle.process_voice) takes back about half of the decibels: they are written for that.
THOUGHT = (2.2, 0.55)      # dB and semitones at the start of a thought...
SINK = (1.1, 0.28)         # ...and how much each further line of it lies lower...
LOWEST = (-2.2, -0.55)     # ...down to here.
CLOSE = (-3.8, -0.75, 0.94)  # The line after a held silence: dB, semitones, tempo.
STIRRED = (1.4, 0.30, 1.03)  # Something happens in it.
REACH = {'plain': melody.HUMAN, 'close': 6.2, 'stirred': 8.6}  # How far the melody moves inside a line, in semitones: less when he is close.
ROOM_ABOVE = 2.5           # dB every line gives up, so that the loudest one is never clipped; the voice chain brings the whole up again.
LEAST_TEMPO = 0.86         # Together with the slowing of a rushed line.
NEW_THOUGHT = re.compile(r"(?:then|now|so|but|back (?:at|in|on)|about|in|on|at|by|nearly|the next|five|that)\b", re.I)
STIR = re.compile(r"\b(?:shots?|fir(?:es|ed|ing)|scream\w*|shout\w*|yell\w*|crash\w*|explo\w+|runs?|ran|running|bang\w*|suddenly|slam\w*|burst\w*)\b", re.I)
SAD = re.compile(r"\b(?:died|dies|dead|death|killed|bod(?:y|ies)|graves?|buried|never (?:came|been|found|seen|heard)|none of|nobody|alone|can't go on|couldn't go on)\b", re.I)


def delivery(lines: list[str], gaps: list[float]) -> list[dict]:
    """How each line of a chapter is told: {'gain' (dB), 'pitch' (semitones), 'tempo', 'reach' (semitones)}, from where it stands in its thought. The same lines
    always get the same answer."""
    rows, place, since = [], 0, 0
    for index, line in enumerate(lines):
        held = index > 0 and index - 1 < len(gaps) and gaps[index - 1] >= SAME_SCENE
        if index == 0 or since >= 3 and NEW_THOUGHT.match(line.strip()) or since >= 6:
            place = since = 0
        sad = bool(SAD.search(line))
        place = max(place, 2) if sad else place   # Nobody comes up bright for a death.
        gain, pitch = (max(low, top - step * place) for top, step, low in zip(THOUGHT, SINK, LOWEST))
        tempo, reach = 1.0, REACH['close'] if sad else REACH['plain']
        if held:
            (gain, pitch, tempo), place, since = CLOSE, 2, 0   # He stays close for a while after it.
            reach = REACH['close']
        elif STIR.search(line) and not sad:
            gain, pitch, tempo = gain + STIRRED[0], pitch + STIRRED[1], STIRRED[2]
            reach = REACH['stirred']
        elif len(line.split()) <= 6:
            tempo = 0.97   # A short sentence is said with weight.
        chance = zlib.crc32(line.encode('utf-8'))   # Nobody does it twice the same.
        rows.append({'gain': round(gain - ROOM_ABOVE + (chance % 101 / 100 - 0.5) * 1.2, 2), 'pitch': round(pitch + (chance // 101 % 101 / 100 - 0.5) * 0.24, 3), 'tempo': tempo, 'reach': reach})
        place, since = place + 1, since + 1
    return rows


# Real readers stop 17 to 21 times a minute and say 2 to 3 seconds in one go; the voice stopped 29 times, at almost every comma, and said
# 1.1 to 1.9 seconds: it rushed, halted and rushed again (measured on 29 Dec 2026).
IN_ONE_GO = 1.9    # Seconds of talk after which a small stop inside a sentence may stay.
SMALL_STOP = 0.18  # Seconds of quiet that are heard as a stop.
TOUCH = 0.12       # What is left of a stop that is talked through...
BEFORE = 0.03      # ...this much of it before the next word, the rest after the last one: the "p" of "Rip" opens late and softly.
COMMA = 0.46       # The longest stop inside a sentence.
GIVEN_BACK = 0.92  # The time won goes back to the words: they are said this much slower at most.


def quiets(sound: np.ndarray) -> list[tuple[float, float, float]]:
    """(start, end, when the word before has really died away) in seconds of every stop inside a recording, not its own beginning and end."""
    step = SAMPLE_RATE // 100
    if len(sound) < 20 * step:
        return []
    loud = np.sqrt((np.asarray(sound[:len(sound) // step * step], np.float64).reshape(-1, step) ** 2).mean(1))
    loud = np.convolve(loud, np.ones(3) / 3, 'same')
    floor = 0.06 * float(np.percentile(loud, 90))
    quiet = loud < floor
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(int), [0]])))
    rows = []
    for first, last in zip(edges[::2], edges[1::2]):
        if first > 0 and last < len(loud) and last - first >= SMALL_STOP * 100:
            soft = np.flatnonzero(loud[first:min(last - 4, first + 22)] > 0.3 * floor)
            rows.append((first / 100, last / 100, (first + (int(soft[-1]) + 1 if len(soft) else 0)) / 100))
    return rows


def flowing(sound: np.ndarray, line: str, heard: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """The line said the way a person says it: straight through most of its commas. Full stops and planned silences ("...") stay."""
    if re.search(r'\.\.\.|…|\n', line.strip().rstrip('.…')) or not heard:
        return sound, heard
    tokens = line.split()
    spans = match(tokens, heard, len(sound) / SAMPLE_RATE)
    if spans is None:
        return sound, heard
    ends, at = [], 0
    for count, _, end in spans:
        at += count
        ends.append((end, tokens[at - 1]))
    cuts, since = [], heard[0]['start']
    for start, end, dead in quiets(sound):
        # The word that is still being said just before the quiet: the last one that begins before it, wherever its end was heard.
        before = next((token for (_, token), (_, begin, _) in zip(reversed(ends), reversed(spans)) if begin < start - 0.03), '')
        if before.rstrip('"”’\'')[-1:] in tuple('.?!'):
            since = end
            continue
        stays = start - since >= IN_ONE_GO
        left = min(end - start, COMMA) if stays else TOUCH
        if stays:
            since = end
        last = end - (BEFORE if left == TOUCH else left / 3)
        first = max(start + left - (end - last), dead + 0.02)
        if last - first > 0.03:
            cuts.append((first, last))
    if not cuts:
        return sound, heard
    fade = int(0.008 * SAMPLE_RATE)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    done = np.asarray(sound, np.float32)
    for first, last in reversed(cuts):
        a, b = int(first * SAMPLE_RATE), int(last * SAMPLE_RATE)
        joined = done[a:a + fade] * (1 - ramp) + done[b:b + fade] * ramp
        done = np.concatenate([done[:a], joined, done[b + fade:]])

    def moved(moment: float) -> float:
        return moment - sum(min(max(moment, first), last) - first for first, last in cuts)
    return done, [{**word, 'start': moved(word['start']), 'end': moved(word['end'])} for word in heard]


def slower(sound: np.ndarray, tempo: float, pitch: float = 0.0) -> np.ndarray:
    """The same voice, a little slower; pitch moves it by so many semitones (only fractions of one: it stays the same person)."""
    raw = ['-f', 'f32le', '-ar', str(SAMPLE_RATE), '-ac', '1']
    ratio = 2 ** (pitch / 12)
    chain = f'asetrate={SAMPLE_RATE * ratio:.2f},aresample={SAMPLE_RATE},atempo={tempo / ratio:.4f}' if abs(pitch) > 0.02 else f'atempo={tempo:.4f}'
    done = subprocess.run([executable('ffmpeg'), '-v', 'error', *raw, '-i', '-', '-af', chain, *raw, '-'],
                          input=np.asarray(sound, np.float32).tobytes(), capture_output=True, check=True, timeout=120)
    return np.frombuffer(done.stdout, np.float32)


# ----- one recording, cut into its lines and judged ----------------------------------------------------------------------

def breaths(lines: list[str], gaps: list[float]) -> list[list[int]]:
    """Which lines are said in one breath: neighbours without a held silence between them, up to BREATH words together."""
    groups: list[list[int]] = []
    for index, line in enumerate(lines):
        close = index > 0 and index - 1 < len(gaps) and gaps[index - 1] < SAME_SCENE and lines[index - 1].rstrip()[-1:] in '.!?"”\''
        if close and not re.search(r'\.\.\.|…|\n', lines[index - 1] + line) and (
                sum(len(lines[other].split()) for other in groups[-1]) + len(line.split()) <= BREATH):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def cut_apart(sound: np.ndarray, lines: list[str], heard: list[dict]) -> list[tuple[np.ndarray, list[dict]]] | None:
    """One breath cut into its lines at the quiet between them, each with its own heard words; None when a place is unsure."""
    if len(lines) == 1:
        return [(sound, heard)]
    length, counts = len(sound) / SAMPLE_RATE, [len(line.split()) for line in lines]
    spans = match([token for line in lines for token in line.split()], heard, length)
    if spans is None:
        return None
    ends, at = {}, 0
    for number, (count, _, end) in enumerate(spans):
        at += count
        ends[at] = (end, spans[number + 1][1] if number + 1 < len(spans) else length)
    step = SAMPLE_RATE // 100
    loud = np.sqrt(np.add.reduceat(sound.astype(np.float64) ** 2, np.arange(0, len(sound), step)) / step)
    floor = 0.06 * float(np.percentile(loud, 90))
    cuts, total = [], 0
    for count in counts[:-1]:
        total += count
        if total not in ends:
            return None  # The two lines meet inside words that could not be told apart.
        first, last = ends[total]
        low, high = max(0, int((first - 0.12) * 100)), min(len(loud), int((last + 0.12) * 100) + 1)
        best, run = (0, 0), 0
        for place in range(low, high):
            run = run + 1 if loud[place] <= floor else 0
            best = max(best, (run, place))
        if best[0] < CUT_QUIET * 100:
            return None
        cuts.append((best[1] + 1 - best[0] / 2) / 100)
    edges, pieces = [0.0, *cuts, length], []
    for begin, end in zip(edges, edges[1:]):
        inside = [{**word, 'start': max(0.0, word['start'] - begin), 'end': min(end - begin, word['end'] - begin)}
                  for word in heard if begin <= (word['start'] + word['end']) / 2 < end]
        pieces.append((sound[round(begin * SAMPLE_RATE):round(end * SAMPLE_RATE)], inside))
    return pieces


def canonical(words: list[str], names: dict) -> list[str]:
    """Names heard the way they are respelled for the voice ("Ellen More"), written as they are in the script ("Eilean Mor")."""
    for name, said in names.items():
        one, other = plain(name, names), plain(str(said))
        if not one or not other:
            continue
        at = 0
        while at + len(other) <= len(words):
            if all(alike(x, y) for x, y in zip(words[at:at + len(other)], other)):
                words = words[:at] + one + words[at + len(other):]
                at += len(one)
            else:
                at += 1
    return words


class Take:
    """One recording of one line and how good it is."""

    def __init__(self, line: str, sound: np.ndarray, heard: list[dict], seed: int, names: dict | None = None):
        self.line, self.sound, self.heard, self.seed = line, sound, heard, seed
        names = names or {}
        self.wrong = wrong_words(canonical(plain(line, names), names), canonical(plain(' '.join(word['word'] for word in heard)), names))
        spoken = max(0.2, heard[-1]['end'] - heard[0]['start']) if heard else 0.2
        count = len(line.split())
        self.pace = count / spoken * 60 if count >= 6 else None  # A short line says nothing about pace.
        planned = bool(re.search(r'\.\.\.|…|\n', line.strip().rstrip('.…')))
        self.hole = 0.0 if planned else max((b['start'] - a['end'] for a, b in zip(heard, heard[1:])), default=0.0)
        sure = min((word['sure'] for word in heard), default=0.0)
        pace = self.pace or STEADY
        self.score = -10 * self.wrong + 0.5 * sure - max(0, pace - STEADY) / 22 - max(0, SLOW - pace) / 22 - max(0, self.hole - 0.75)

    @property
    def good(self) -> bool:
        return not self.wrong and self.hole <= HOLE and (self.pace is None or SLOW * 0.85 <= self.pace <= RUSHED)

    def finished(self, level: float | None, told: dict | None = None) -> tuple[np.ndarray, voices.LineWeights | None]:
        """The line's sound at a calm pace, as loud and high as told (delivery) says, and its words' real times."""
        sound, tempo, told = np.asarray(self.sound, np.float32), 1.0, told or {}
        if self.pace and self.pace > FAST:
            tempo = max(SLOWEST, STEADY / self.pace)
        tempo = max(LEAST_TEMPO, tempo * float(told.get('tempo', 1.0)))
        lift, heard, length = float(told.get('pitch', 0.0)), self.heard, len(self.sound)
        if told:
            sound, heard = flowing(sound, self.line, heard)
            tempo, length = max(LEAST_TEMPO, tempo * max(GIVEN_BACK, len(sound) / max(1, length))), len(sound)
        if told.get('reach'):
            try:
                sound, lift = melody.livelier(sound, SAMPLE_RATE, float(told['reach']), lift)[0], 0.0
            except (ValueError, IndexError, FloatingPointError):  # An odd sound: it is told as it was recorded.
                log.warning('The melody of a line was left as it is', exc_info=True)
        if tempo != 1.0 or lift:
            sound = slower(sound, tempo, lift)
        if level:
            sound = sound * float(np.clip(level / max(loudness(sound), 1e-6), 0.8, 1.25)) * 10 ** (float(told.get('gain', 0.0)) / 20)
            top = float(np.abs(sound).max(initial=0.0))
            sound = sound * (0.97 / top) if top > 0.97 else sound
        tokens = self.line.split()
        spans = match(tokens, heard, length / SAMPLE_RATE) if heard else None
        if spans is None:
            return sound, None
        return sound, voices.LineWeights([voices.syllables(token) for token in tokens],
                                         [(count, start / tempo, end / tempo) for count, start, end in spans])


def card_room() -> float | None:
    """Free gigabytes on the graphics card; None when nobody can say."""
    try:
        done = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return float(done.stdout.split()[0]) / 1024 if done.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def loudness(sound: np.ndarray) -> float:
    active = sound[np.abs(sound) > 0.01]
    return float(np.sqrt(np.mean(active.astype(np.float64) ** 2))) if len(active) else 0.0


# ----- the voice -----------------------------------------------------------------------------------------------------------

class StoryVoice(voices.ChatterboxVoice):
    """Chatterbox with the open story voice; see the top of this file. narrate() tells it the silences between the lines."""

    takes_pauses = True

    def __init__(self, voice: str, speed: float, *, fallback=None, settings=None, bridge=None, listener=None, say_as=None):
        super().__init__(voice, speed, fallback=fallback, settings=settings, bridge=bridge, say_as=say_as)
        self.listener = listener or hear
        self.kept: list[Take] = []  # The take of every line, for the record.
        self._gaps: list[float] = []
        self._level = None
        self._deaf = listener is None and not HEAR_MODEL.is_file()

    @property
    def label(self) -> str:
        return super().label if self.failed else LABEL

    def synthesize(self, lines, pauses=None):
        self._gaps = list(pauses or [])
        return super().synthesize(lines, pauses)

    def _start(self) -> None:
        # On the processor a story takes hours. Often another step is just leaving the card: it is waited for a moment.
        until = time.monotonic() + ROOM_WAIT
        while self.settings.get('device') != 'cpu' and (free := card_room()) is not None and free < ROOM and time.monotonic() < until:
            time.sleep(5)
        super()._start()

    def _record(self, texts: list[str], seed: int) -> list[np.ndarray]:
        usual = self.settings['seed']
        self.settings['seed'] = seed
        try:
            return [sound for sound, _ in super()._speak(texts)]
        finally:
            self.settings['seed'] = usual

    def _speak(self, lines):
        if self._deaf:
            return super()._speak(lines)
        best: list[Take | None] = [None] * len(lines)
        names = {name: entry[0] for name, entry in self.say_as.table.items()}
        first = int(self.settings['seed'])

        def judge(groups: list[list[int]], seed: int) -> None:
            sounds = self._record([' '.join(lines[index].strip() for index in group) for group in groups], seed)
            for group, sound, heard in zip(groups, sounds, self.listener(sounds)):
                pieces = cut_apart(sound, [lines[index] for index in group], heard['words'])
                for index, (piece, words) in zip(group, pieces or ()):
                    take = Take(lines[index], piece, words, seed, names)
                    if best[index] is None or take.score > best[index].score:
                        best[index] = take
        try:
            judge(breaths(lines, self._gaps), first)
            for number in range(1, TAKES):
                again = [index for index, take in enumerate(best) if take is None or not take.good]
                if not again:
                    break
                judge([[index] for index in again], first + number)
        except voices.VoiceError as problem:
            if 'heard back' not in str(problem):
                raise
            self._cannot_hear(problem)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as problem:
            self._cannot_hear(problem)
        missing = [index for index, take in enumerate(best) if take is None]
        results: list = [None] * len(lines)
        if missing:  # Hearing failed, or a line could not be cut out of its breath: said by itself, unchecked.
            for index, sound in zip(missing, self._record([lines[index] for index in missing], first)):
                results[index] = (sound, None)
        chosen = [take for take in best if take is not None]
        if self._level is None and chosen:
            self._level = float(np.median([loudness(take.sound) for take in chosen]))  # Every chapter as loud as the first.
        told = delivery(lines, self._gaps)
        for index, take in enumerate(best):
            if take is not None:
                results[index] = take.finished(self._level, told[index])
        self.kept += chosen
        unsure = [take.line for take in chosen if take.wrong]
        if unsure:
            self.notes.append(f'Listen to {len(unsure)} line(s) of the voice before you post: a word may be said wrong in "'
                              + '", "'.join(line[:60] for line in unsure[:4]) + '".')
        return results

    def _cannot_hear(self, problem) -> None:
        self._deaf = True
        self.notes.append('The voice could not be checked word for word this time; listen to it before you post.')
        log.warning('The story voice is not heard back: %s', problem)
