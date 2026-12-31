"""Edit a long (10-20 minute) 16:9 video chapter by chapter, then join the chapters.

Each chapter is one FFmpeg run (video only, on the GPU encoder when it works):
a chapter title card, stock footage cut about every 6 seconds (or moving
gradients without a Pexels key), an on-screen headline and key points for every
segment, a chapter tag and subtitles. Chapters render while later chapters are
still being voiced. They are then joined without re-encoding, and the whole
soundtrack (voice, music ducked under it, a whoosh on every chapter card) is
mixed in one pass. The voice level is measured here (ITU-R BS.1770, the
measure YouTube uses), because FFmpeg's loudnorm needed a minute for 15 minutes
of speech.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
import subprocess
import wave

import numpy as np

from encoding import encode_video
from footage import FPS, PALETTES, snap
from local_runtime import executable
from render import ass_text, ass_time, probe, run

WIDTH, HEIGHT = 1920, 1080
CARD_SECONDS = 2.4
SHOT_SECONDS = 4.5  # The picture changes this often: long enough to read a shot, short enough to hold attention.
LONGEST_SHOT = 9.0  # With few clips that truly fit, each is held longer; a fitting clip beats a random one.
HOLD_HEADLINE, HOLD_POINT = 5.5, 4.5  # Over footage, captions leave the picture clear again after this long.
MIN_SEGMENT = 1.0
VOICE_LUFS = -14.5
MUSIC_GAIN = 0.22  # Quieter than in shorts: long videos are listened to for minutes.
BED_LOUDNESS = -18.2  # sounds.py beds (see shortmaker.BED_LOUDNESS).
MIX_RATE = 48000
RISER_LEAD = 1.8  # The riser ends as the chapter card lands.
EFFECT_GAINS = {'riser': 0.22, 'impact': 0.34, 'card_whoosh': 0.25, 'whoosh': 0.13, 'pop': 0.16, 'accent_whoosh': 0.18}
ACCENT_NEAR = 0.15  # A topic-change whoosh this close to an accent is left out: the accent has its own.
MUSIC_FADE_IN = 0.3  # The music is there almost at once: a slow fade made the first seconds sound empty.
# The second music bed a video alternates with, chapter by chapter.
COMPANION = {'upbeat': 'inspiring', 'inspiring': 'chill', 'chill': 'inspiring', 'dramatic': 'mysterious',
             'mysterious': 'dramatic',
             # Fear: chapters alternate dread and eerie; suspense only comes in under the build to a reveal.
             'dread': 'eerie', 'eerie': 'dread', 'suspense': 'dread'}
SUBTITLE_CHARS = 42
AUDIO_FORMAT = 'aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo'
YELLOW = '&H0000D7FF'
STUDIO_RED = '&H003A2AF0'  # The presenter look's accent (ASS colours are blue-green-red).
STUDIO_CARD_TAIL = 0.1  # The studio title leaves just after its card, before the first headline (fix 6: they overlapped 1.1 s).
TIMESCALE = '15360'  # Every chapter gets the same MP4 time base, so they join without re-encoding.

ASS_HEADER = '''[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
'''
STYLES = f'''Style: Sub,Segoe UI,66,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3.5,1.5,2,140,140,56,1
Style: Head,Segoe UI,50,&H00FFFFFF,&H00FFFFFF,&H5A000000,&H5A000000,-1,0,0,0,100,100,0,0,3,14,0,1,96,96,90,1
Style: Point,Segoe UI,40,&H00FFFFFF,&H00FFFFFF,&H5A000000,&H5A000000,0,0,0,0,100,100,0,0,3,12,0,1,96,96,90,1
Style: Big,Segoe UI Black,92,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,0,4,5,160,160,0,1
Style: List,Segoe UI,58,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,0,3,5,160,160,0,1
Style: Kicker,Segoe UI Black,46,{YELLOW},{YELLOW},&H00000000,&H64000000,-1,0,0,0,100,100,10,0,1,0,3,5,160,160,0,1
Style: Card,Segoe UI Black,104,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,0,5,5,180,180,0,1
Style: Tag,Segoe UI,30,&H30FFFFFF,&H30FFFFFF,&H50000000,&H50000000,-1,0,0,0,100,100,1,0,1,2,0,9,56,56,44,1
'''
EVENTS = '''
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''

# ----- fear videos (genre.of(plan) == 'fear'); every value above stays the explainer's ----------------------
# Slower cutting: dread grows in held shots. The opening still cuts faster, but a shot may run to 8 s.
FEAR_SHOT_SECONDS = 6.0
FEAR_OPENING_SHOT, FEAR_OPENING_LONGEST = 3.0, 8.0
REVEAL_HOLD = 10.0  # A reveal holds one picture this long at most (the whole reveal when it is shorter).
PUSH_IN = (0.03, 0.08)  # A reveal's slow push-in: 3% for a short hold, 8% for the longest.
FEAR_MOVES = ('push_in', 'pan', 'pull_out', 'tilt')  # Rotated so no move repeats twice in a row.
STILL_EVERY = 5  # One still in five is left static.
STILL_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp')
# One cool, desaturated grade for the whole video (stock clips and pictures alike), with a vignette and grain.
FEAR_GRADE = 'eq=saturation=0.72:contrast=1.08:brightness=-0.04,colorbalance=bs=0.06:bm=0.02,vignette=PI/5,noise=alls=5:allf=t'
# The presenter look's painted pictures are already lit for the night (imagegen.FEAR_LOOK): FEAR_GRADE's
# brightness cut and contrast on top of them crushed 14 of the 36 pictures of the Mary Celeste rehearsal to black
# (mean luma 3-15 of 255, unreadable on a phone). These keep the same cool, desaturated, vignetted look. The stills
# now get their levels set first (presenter.stretch_levels lifts a dark one), so instead of the old shadow lift
# (gamma 1.15, which turned the blacks of the darker, higher-contrast pictures back to grey) a gentle S-curve adds
# contrast: shadows a little deeper, highlights a little brighter.
FEAR_GRADE_PAINTED = ("eq=saturation=0.78,curves=m='0/0 0.2/0.19 0.5/0.5 0.85/0.88 1/1',"
                      'colorbalance=bs=0.06:bm=0.02,vignette=PI/6,noise=alls=5:allf=t')
HOLD_CAPTION = 4.5  # A date, place or name card stays this long, then the picture is clear again.
TYPE_STEP = 45  # Milliseconds per letter of the typewriter caption.
# The typewriter lower third: monospace, white, a thin outline; it sits above the subtitles, left of the host.
FEAR_STYLES = STYLES + 'Style: Type,Consolas,44,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,2,0,1,2,1,1,112,112,0,1\n'
# Fear sound: no whoosh, pop, riser or impact. Gains are for sounds.py's normalized effects.
FEAR_EFFECT_GAINS = {'swell': 0.28, 'boom': 0.5, 'heartbeat': 0.42, 'static': 0.22, 'roomtone': 1.0}
SWELL_LEAD = 2.0  # The swell (2 s of reversed noise) peaks as the chapter card lands.
OPENING_SWELL = 2.0  # The opening's reveal gets only silence, then a swell this long after its last word.
DUCK_BEFORE, DUCK_AFTER = 1.5, 0.8  # The bed is silent from 1.5 s before a reveal's first word to 0.8 s after it.
DUCK_RAMP, DUCK_RETURN = 0.4, 1.5  # It fades out fast and comes back slowly.
BUILD_SECONDS = 10.0  # The suspense bed comes in this long before each reveal line.
BOOM_FIRST, BOOM_EVERY = 2, 3  # A boom after the 2nd, 5th, 8th... reveal: at most a third of them.
BOOM_DELAY = 0.15
HEARTBEAT_LEAD = 5.0  # The one heartbeat starts this long before the best chapter's reveal.
BED_GAP = 9.0  # The bed sits this many LU under the voice before ducking (6-12 is acceptable).
# A fear bed is ducked from the voice's own sentence times (speech_duck), not by a compressor that follows every
# syllable: the review of the rehearsal measured the old sidechain swinging 3-16 dB inside sentences and jumping
# 8-12 dB in nearly every 0.24 s gap, an audible pumping on headphones. Sentences closer than DUCK_JOIN are one
# span; the bed eases down DUCK_DOWN s before a span, holds DUCK_DEPTH dB lower, and comes back over DUCK_UP s.
# DUCK_BAND takes a little of the bed's 2.5 kHz away, where the words are understood.
DUCK_DEPTH, DUCK_JOIN, DUCK_DOWN, DUCK_UP = 10.0, 1.6, 0.15, 0.7
DUCK_BAND = 'equalizer=f=2500:t=q:w=1:g=-2.5'
DUCK_FRAME = 480  # Samples per volume step (10 ms at 48 kHz): the ramps are smooth, not stepped.
DUCK_MAX_CHARS = 24000  # A longer expression would not fit Windows' command line: the gentle compressor is used.
GENTLE_SIDECHAIN = 'sidechaincompress=threshold=0.04:ratio=2:attack=60:release=1200:knee=6'
FEAR_LIMIT = 0.84  # -1.5 dBFS sample peak keeps the true peak at or under -1 dBTP after AAC.

# ----- one soundtrack for every genre (owner rules 8 and 10) -----------------------------------------------
# Music plays from the first second to the last: no gap, no digital silence, no hard cut. A change of cue
# cross-fades over 3-6 s, centred on a pause between sentences. Reveals, chill beats and cuts keep the SAME music
# playing, pulled down to a low background (-15..-18 dB under its bed level), then eased back. Effects sit only
# in the pauses between sentences, never on a word, and the narration is kept clear by the sidechain duck.
CUE_FADE = 4.0
CUE_FADE_RANGE = (3.0, 6.0)
CUE_SEARCH = 8.0  # A cue change looks this far either side of its chapter start for a sentence break.
LOOP_FADE = 4.0  # A track that is not a seamless loop cross-fades its end into its loop point.
LOOP_MIN = 20.0  # Shorter files (test tones, one-bar loops) are tiled as they are.
BED_TRIM_DB = -50.0  # A track's silent lead-in and fade-out tail (below this) are cut before it loops.
BED_MATCH = 1.0  # A bed more than this many LU from BED_LOUDNESS is brought to it, so cues sit at one level.
DIP_DB = -16.0  # A reveal, chill beat or cut: the same music, this far under its bed level.
DIP_RANGE = (-18.0, -15.0)  # Deepest (the strongest beat) to lightest (a plain reveal, the first beat).
DIP_RAMP, DIP_RETURN = 0.5, 2.5  # It eases down quickly and back up slowly.
SWELL_DB = 5.0  # A build swells the same bed by 4-6 dB, kept dark (brighter builds give fewer chills):
BUILD_DARK = 3500.0  # it is low-passed near this frequency as it swells.
TRUE_PEAK_LIMIT = FEAR_LIMIT  # -1.5 dBFS, limited at 4x oversampling: a real true-peak limiter (fix 8).
OVERSAMPLE = 4
TARGET_LUFS, LUFS_TOLERANCE, MAX_TRUE_PEAK = -14.0, 1.0, -1.0
CORRECTIONS = 2  # At most two corrective re-renders of an off-target mix (a good mix is encoded once).
MASTER_RANGE = 12.0  # dB one correction may move the whole mix.
PHONE_HIGHPASS = 200.0  # A phone speaker plays little below this: the phone check listens through it.
PHONE_DROP = 12.0  # A build or tone may lose at most this much through the phone high-pass.
PHONE_FLOOR = -60.0  # dBFS: quieter than this through the phone high-pass is not heard.
SILENCE_DB, SILENCE_LONGEST = -70.0, 0.5  # Quieter than this for longer than this is digital silence.
EFFECT_GAP = 0.08  # An effect starts this long after the last word and ends this long before the next one.
EFFECT_SHIFT = 1.5  # An effect that would land on a word moves up to this far into the next pause, else it goes.
EFFECT_MIN = 0.25  # An effect trimmed to fit a pause and left shorter than this is dropped.
EFFECT_FADE_IN, EFFECT_FADE_OUT = 0.03, 0.08  # The fades on a trimmed effect's cut edges.
AMBIENT = ('roomtone', 'wind')  # Air under the words, not effects: never moved, never trimmed.
LANDS_AT_END = ('swell', 'riser')  # These build to a moment: their end stays put and their start is trimmed.
VOICE_PRESENCE = (3000.0, 1.5, -1.5)  # A payoff line: +1.5 dB at 3 kHz, the voice 1.5 dB lower (close, dry).
# Chill beats (CHILL-BEATS.md 3; P = the end of the payoff line's last word). Five parts: a dark build, a dip of the
# same music, one held shot with a slow push-in, a pause in the narration, and a low boom (or tone) in that pause.
CHILL_BUILD, CHILL_BUILD_END = 12.0, 2.0  # The build runs from P-12 to P-2.
CHILL_DIP_LEAD = 1.5  # The dip starts 1.5 s before P (D2: its swell peaks on P and the dip starts there).
CHILL_RELEASE = 6.0  # The music stays low through the ~6 s chill window, then eases back.
CHILL_HOLD = (2.0, 4.0)  # Zero cuts from P-2 to P+4: one held picture.
CHILL_PUSH = (0.02, 0.04)  # Its slow push-in.
CHILL_PAUSE, CHILL_PAUSE_STRONGEST, MICRO_PAUSE = 1.5, 2.0, 0.6  # Narration silence after a payoff line.
CHILL_BOOM_DELAY, CHILL_TONE_DELAY, CHILL_STOP = 0.15, 0.25, 0.5
CHILL_MIN_GAP = 90.0  # A beat this close to the last full one gets only the dip: chills wear off when crowded.
# No fear chill beat in the video's last 20 s: the music fades out over its last 3 s and the viewer is leaving
# (the Mary Celeste rehearsal's last beat landed 1.5 s before the end). longform asks the writer for story after
# the last payoff; a beat that still lands here is dropped (no build, dip, hold or effect).
CHILL_END_GUARD = 20.0
CHILL_GAINS = {'boom': 0.32, 'boom_strongest': 0.5, 'cluster': 0.3, 'heartbeat': 0.42, 'wind': 0.35}
CHILL_DEVICES = ('D1', 'D2', 'D3', 'D4', 'D5')
DEVICE_ORDER = ('D1', 'D2', 'D4', 'D5', 'D3')  # Rotation order when a device has to be chosen here.
DEVICE_LIMITS, DEVICE_LIMIT = {'D1': 3}, 2  # D1 at most 3 times a video, any other device at most twice.
WOW_DEVICES = ('D1', 'D2')  # An explainer's wow beat: the music dips or swells to the line, never more.


# ----- timing --------------------------------------------------------------------------------------------

def plan_chapter(narration: dict, line_segments: list[int], card: float) -> dict:
    """Chapter-local times: the title card, then one span per script segment, cut just before it is spoken."""
    duration = snap(card + narration['duration'])
    firsts: dict[int, float] = {}
    for line, segment in zip(narration['lines'], line_segments):
        firsts.setdefault(segment, line['start'])
    segments: list[dict] = []
    for position, key in enumerate(sorted(firsts)):
        start = snap(card) if position == 0 else snap(card + max(0.0, firsts[key] - 0.05))
        if segments and start - segments[-1]['start'] < MIN_SEGMENT:
            segments[-1]['index'] = key  # The one before is too short to show: this segment takes its place.
            continue
        segments.append({'index': key, 'start': start})
    for segment, following in zip(segments, segments[1:] + [None]):
        segment['end'] = following['start'] if following else duration
    return {'duration': duration, 'card': snap(card), 'segments': segments}


def chapter_scenes(plan: dict, pools: dict[int, list], *, shot_seconds: float = SHOT_SECONDS,
                   longest: float = LONGEST_SHOT, holds: dict[int, float] | None = None) -> list[dict]:
    """The pictures: the chapter card over the chapter's first clip (blurred and dimmed), then stock shots of
    about 4.5 s per segment. A segment without clips of its own borrows the chapter's other clips, shown at a
    later moment; colour gradients appear only when the whole chapter has no footage.

    shot_seconds is how often the picture changes and longest how long one shot may be held: the opening of a
    video cuts faster than the rest. holds (fear reveals) maps a segment index to how long its first picture is
    held, as one 'hold' scene; the rest of that segment is cut as usual."""
    everything = [clip for index in sorted(pools) for clip in pools[index] or [] if clip]
    scenes, borrowed = [], 0
    shown: dict[int, list] = {}  # Per clip: [times shown, seconds shown] so far in this chapter.

    def scene(start: float, end: float, clip, kind: str) -> dict:
        """A clip shown again carries on from where it was last left, so no moment is seen twice."""
        item = {'start': start, 'end': end, 'clip': clip, 'kind': kind, 'reuse': 0}
        if clip is not None:
            times, seconds = shown.setdefault(id(clip), [0, 0.0])
            item.update(reuse=times, at=round(seconds, 4))
            shown[id(clip)] = [times + 1, seconds + (end - start) + 0.3]
        return item

    if plan['card'] > 0:
        scenes.append(scene(0.0, plan['card'], everything[0] if everything else None, 'card'))
    for segment in plan['segments']:
        pool = [clip for clip in pools.get(segment['index']) or [] if clip]
        span = segment['end'] - segment['start']
        if not pool and everything:
            wanted = max(1, math.ceil(span / longest))
            pool = [everything[(borrowed + step) % len(everything)] for step in range(min(wanted, len(everything)))]
            borrowed += len(pool)
        if not pool:
            scenes.append(scene(segment['start'], segment['end'], None, 'gradient'))
            continue
        begin = segment['start']
        hold = min(span, (holds or {}).get(segment['index'], 0.0))
        if hold > 0:
            # A leftover too short to read as a shot stays part of the hold.
            end = segment['end'] if span - hold < MIN_SEGMENT else snap(begin + hold)
            scenes.append(scene(begin, end, pool[0], 'hold'))
            pool = pool[1:] + pool[:1]  # The shots after the hold start on another clip.
            begin, span = end, segment['end'] - end
            if span <= 0:
                continue
        count = max(math.ceil(span / longest), min(max(1, round(span / shot_seconds)), 2 * len(pool)))
        cuts = [begin] + [snap(begin + span * step / count) for step in range(1, count)] + [segment['end']]
        for step in range(count):
            # The shot after the card is the card's clip: it carries on, and the picture comes into focus.
            scenes.append(scene(cuts[step], cuts[step + 1], pool[step % len(pool)], 'shot'))
    for item in scenes:
        item['duration'] = round(item['end'] - item['start'], 4)
    return [item for item in scenes if item['duration'] > 0]


def fear_scenes(plan: dict, pools: dict[int, list], segments: list[dict], *, opening: bool = False,
                seed: int = 0, holds_at=()) -> list[dict]:
    """The fear edit: slower shots (faster in the opening), one picture held on every reveal, and a camera move
    for each shot. segments are the chapter's script segments; a reveal is one with beat 'reveal'.

    holds_at are chill-beat windows in chapter seconds (picture_holds): no cut inside one, one held picture with
    a slow 2-4% push-in."""
    holds = {span['index']: REVEAL_HOLD for span in plan['segments']
             if span['index'] < len(segments) and (segments[span['index']] or {}).get('beat') == 'reveal'}
    timing = (dict(shot_seconds=FEAR_OPENING_SHOT, longest=FEAR_OPENING_LONGEST) if opening
              else dict(shot_seconds=FEAR_SHOT_SECONDS, longest=LONGEST_SHOT))
    scenes = chapter_scenes(plan, pools, **timing, holds=holds)
    if holds_at:
        scenes = hold_windows(scenes, holds_at)
    return fear_moves(scenes, seed=seed)


def hold_windows(scenes: list[dict], windows) -> list[dict]:
    """Take every cut out of each (start, end) window, chapter seconds: the shot on screen as the window opens is
    held to its end and marked a chill hold; the shot after it starts at the window's end. The card and
    colour gradients are left alone, and a leftover shorter than MIN_SEGMENT joins the hold."""
    scenes = [dict(scene) for scene in scenes]
    for start, end in sorted(windows):
        if not scenes:
            break
        card_end = max((scene['end'] for scene in scenes if scene['kind'] == 'card'), default=0.0)
        start, end = max(float(start), card_end), min(float(end), scenes[-1]['end'])
        if end - start < 0.5:
            continue
        first = next((n for n, scene in enumerate(scenes) if scene['start'] <= start < scene['end']), None)
        if first is None or scenes[first]['clip'] is None or scenes[first]['kind'] == 'card':
            continue
        last = next(n for n in range(first, len(scenes)) if scenes[n]['end'] >= end - 1e-6)
        held = scenes[first]
        if last > first:
            after = scenes[last]
            if after['end'] - end < MIN_SEGMENT:  # Too short to read as a shot: the hold runs on through it.
                held['end'] = after['end']
                del scenes[first + 1:last + 1]
            else:
                held['end'] = snap(end)
                if after['clip'] is not None:
                    after['at'] = round(float(after.get('at') or 0) + (held['end'] - after['start']), 4)
                after['start'] = held['end']
                del scenes[first + 1:last]
        held.update(kind='hold', chill=True)
        for scene in scenes:
            scene['duration'] = round(scene['end'] - scene['start'], 4)
    return [scene for scene in scenes if scene['duration'] > 0]


def push_amount(seconds: float, chill: bool = False) -> float:
    """How far a reveal's hold pushes in: further the longer it is held, never enough to notice as a zoom.
    A chill beat's hold pushes in 2-4%."""
    low, high = CHILL_PUSH if chill else PUSH_IN
    return round(low + (high - low) * min(1.0, max(0.0, (seconds - 3.0) / (REVEAL_HOLD - 3.0))), 3)


def fear_moves(scenes: list[dict], seed: int = 0) -> list[dict]:
    """Give each shot a camera move: push in, pull out, pan or tilt, never the same twice in a row, with one
    shot in five left still. A reveal's hold always pushes in slowly, so the shot before it never does."""
    moved, last, count = [], None, 0
    for position, scene in enumerate(scenes):
        scene = dict(scene)
        if scene['kind'] in ('card', 'gradient') or scene.get('clip') is None:
            moved.append(scene)
            continue
        if scene['kind'] == 'hold':
            scene.update(move='push_in', amount=push_amount(scene['duration'], bool(scene.get('chill'))))
            last = 'push_in'
            moved.append(scene)
            continue  # Holds are not counted: one ordinary shot in five stays still.
        if count % STILL_EVERY == STILL_EVERY - 1:
            scene.update(move='static', amount=0.0)
        else:
            following = scenes[position + 1]['kind'] if position + 1 < len(scenes) else ''
            avoid = {last} | ({'push_in'} if following == 'hold' else set())
            choices = [move for move in FEAR_MOVES if move not in avoid]
            scene.update(move=choices[(seed + count) % len(choices)], amount=0.06)
        last, count = scene['move'], count + 1
        moved.append(scene)
    return moved


def motion_filter(move: str, seconds: float, amount: float) -> str:
    """The FFmpeg filters for a slow camera move over one shot, at 1920x1080. The picture is doubled in size
    first, so zoompan's whole-pixel steps are half a screen pixel and the move does not judder."""
    frames = max(1, round(seconds * FPS) - 1)
    along = f'on/{frames}'
    zoom = {'push_in': f'1+{amount:.4f}*{along}', 'pull_out': f'{1 + amount:.4f}-{amount:.4f}*{along}'}.get(
        move, f'{1 + amount:.4f}')
    x = f'(iw-iw/zoom)*{along}' if move == 'pan' else '(iw-iw/zoom)/2'
    y = f'(ih-ih/zoom)*{along}' if move == 'tilt' else '(ih-ih/zoom)/2'
    return (f'scale={2 * WIDTH}:{2 * HEIGHT}:force_original_aspect_ratio=increase:flags=bicubic,crop={2 * WIDTH}:{2 * HEIGHT},'
            f'setsar=1,fps={FPS},zoompan=z={zoom}:x={x}:y={y}:d=1:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1')


def subtitle_cues(words: list[dict], offset: float = 0.0, limit: int = SUBTITLE_CHARS) -> list[dict]:
    """One-line subtitles: break at sentence ends, pauses, commas past half a line, or the line length."""
    groups: list[list[dict]] = []
    current: list[dict] = []

    def flush():
        if current:
            groups.append(list(current))
            current.clear()

    for word in words:
        if current:
            text = ' '.join(item['word'] for item in current) + ' ' + word['word']
            if (len(text) > limit or word['start'] - current[-1]['end'] > 0.5 or word.get('line') != current[-1].get('line')
                    or (current[-1]['word'].endswith((',', ';', ':')) and len(text) > limit * 0.6)):
                flush()
        current.append(word)
        if word['word'].endswith(('.', '!', '?')):
            flush()
    flush()
    cues = [{'start': round(group[0]['start'] + offset, 3), 'end': round(group[-1]['end'] + offset, 3),
             'text': ' '.join(word['word'] for word in group)} for group in join_short(groups, limit)]
    for cue, following in zip(cues, cues[1:]):
        if 0 < following['start'] - cue['end'] < 0.4:
            cue['end'] = following['start']
    for cue, following in zip(cues, [*cues[1:], None]):  # A short cue nothing could join ("No.") stays a little longer.
        if cue['end'] - cue['start'] < CUE_SHORTEST:
            until = cue['start'] + CUE_SHORTEST
            cue['end'] = round(max(cue['end'], until if following is None else min(until, following['start'])), 3)
    return cues


CUE_SHORTEST = 0.6  # A subtitle on screen for less than this cannot be read: it joins its neighbour.


def join_short(groups: list[list[dict]], limit: int) -> list[list[dict]]:
    """subtitle_cues' groups of words with none shorter than CUE_SHORTEST where a neighbour can take it: joined
    when both fit one line, else (inside one sentence) the words are shared out again between the two."""
    def text(words) -> str:
        return ' '.join(word['word'] for word in words)

    def seconds(words) -> float:
        return words[-1]['end'] - words[0]['start']
    groups = [list(group) for group in groups]
    at = 0
    while at < len(groups):
        if seconds(groups[at]) >= CUE_SHORTEST:
            at += 1
            continue
        pairs = [pair for pair in ((at - 1, at), (at, at + 1)) if 0 <= pair[0] and pair[1] < len(groups)
                 and groups[pair[1]][0]['start'] - groups[pair[0]][-1]['end'] <= 0.5]
        # The rest of its own sentence first; another sentence only when that cannot take it.
        pairs.sort(key=lambda pair: groups[pair[0]][-1]['word'].endswith(('.', '!', '?')))
        for first, second in pairs:
            words = groups[first] + groups[second]
            if len(text(words)) <= limit:
                groups[first:second + 1] = [words]
                at = first - 1  # Looked at again: it may still be short.
                break
            if groups[first][-1]['word'].endswith(('.', '!', '?')):
                continue
            splits = [cut for cut in range(1, len(words)) if len(text(words[:cut])) <= limit
                      and len(text(words[cut:])) <= limit
                      and min(seconds(words[:cut]), seconds(words[cut:])) >= CUE_SHORTEST]
            if splits:
                cut = min(splits, key=lambda cut: abs(len(text(words[:cut])) - len(text(words[cut:]))))
                groups[first], groups[second] = words[:cut], words[cut:]
                break
        at += 1
    return groups


def clock(seconds: float) -> str:
    """A YouTube chapter timestamp: 0:00, 12:34 or 1:02:03."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f'{hours}:{minutes:02d}:{secs:02d}' if hours else f'{minutes}:{secs:02d}'


def srt(cues: list[dict]) -> str:
    def stamp(value: float) -> str:
        millis = max(0, round(value * 1000))
        hours, rest = divmod(millis, 3600000)
        minutes, rest = divmod(rest, 60000)
        seconds, millis = divmod(rest, 1000)
        return f'{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}'
    return ''.join(f'{number}\n{stamp(cue["start"])} --> {stamp(cue["end"])}\n{cue["text"]}\n\n'
                   for number, cue in enumerate(cues, 1))


# ----- loudness ----------------------------------------------------------------------------------------

def _biquad_power(b, a, w: np.ndarray) -> np.ndarray:
    z = np.exp(-1j * w)
    return np.abs((b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)) ** 2


def k_weighting(freqs: np.ndarray, rate: int) -> np.ndarray:
    """The power response of BS.1770's K-weighting (high shelf and high-pass), designed for any sample rate."""
    w = 2 * np.pi * freqs / rate
    gain, q, centre = 4.0, 1 / math.sqrt(2), 1500.0
    big_a, w0 = 10 ** (gain / 40), 2 * math.pi * centre / rate
    alpha, cos = math.sin(w0) / (2 * q), math.cos(w0)
    root = 2 * math.sqrt(big_a) * alpha
    shelf_b = (big_a * ((big_a + 1) + (big_a - 1) * cos + root), -2 * big_a * ((big_a - 1) + (big_a + 1) * cos),
               big_a * ((big_a + 1) + (big_a - 1) * cos - root))
    shelf_a = ((big_a + 1) - (big_a - 1) * cos + root, 2 * ((big_a - 1) - (big_a + 1) * cos),
               (big_a + 1) - (big_a - 1) * cos - root)
    w0, q = 2 * math.pi * 38.0 / rate, 0.5
    alpha, cos = math.sin(w0) / (2 * q), math.cos(w0)
    pass_b, pass_a = ((1 + cos) / 2, -(1 + cos), (1 + cos) / 2), (1 + alpha, -2 * cos, 1 - alpha)
    return _biquad_power(shelf_b, shelf_a, w) * _biquad_power(pass_b, pass_a, w)


def loudness(audio: np.ndarray, rate: int) -> float:
    """Integrated loudness (LUFS) of mono audio: K-weighted 400 ms blocks, 75% overlap, both gates of BS.1770.

    Stereo audio, shaped (n, 2), sums the two channels' power, as BS.1770 does. FFmpeg plays a mono voice at
    -3 dB on each side, so a mono measure and the stereo measure of the same voice agree."""
    block, hop = round(0.4 * rate), round(0.1 * rate)
    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < block:
        return -70.0
    weights = k_weighting(np.fft.rfftfreq(block, 1 / rate), rate)
    weights[1:-1 if block % 2 == 0 else None] *= 2  # One-sided spectrum: count the mirrored half.

    def block_power(channel: np.ndarray) -> np.ndarray:
        frames = np.lib.stride_tricks.sliding_window_view(channel, block)[::hop]
        return np.concatenate([(np.abs(np.fft.rfft(frames[start:start + 256], axis=1)) ** 2 @ weights) / block ** 2
                               for start in range(0, len(frames), 256)])

    power = block_power(audio) if audio.ndim == 1 else sum(block_power(audio[:, side]) for side in range(audio.shape[1]))
    gated = power[-0.691 + 10 * np.log10(power + 1e-12) > -70]
    if not len(gated):
        return -70.0
    relative = -0.691 + 10 * math.log10(float(gated.mean())) - 10
    final = gated[-0.691 + 10 * np.log10(gated) > relative]
    return round(-0.691 + 10 * math.log10(float(final.mean())), 2)


# ----- pictures ----------------------------------------------------------------------------------------

def wide_gradient(index: int, mood: str, seconds: float) -> str:
    c0, c1, c2 = PALETTES.get(mood, PALETTES['chill'])[index % 3]
    return (f'gradients=s=960x540:r={FPS}:d={seconds + 0.5:.3f}:c0={c0}:c1={c1}:c2={c2}:'
            f'nb_colors=3:speed=0.01:seed={index + 1}:type=linear')


def scene_input(index: int, scene: dict, mood: str, genre: str = 'explainer') -> tuple[list[str], str]:
    """FFmpeg input options and the filter that turns them into one 1920x1080, 30 fps scene.

    A fear shot gets no grade of its own (render_chapter grades the whole chapter at once) and moves the
    camera when it is a still picture or a reveal's hold; moving footage keeps its own motion."""
    if real_of(scene.get('clip')) is not None and scene['kind'] != 'card':
        return _real_shot(index, scene, genre)
    if genre == 'fear' and scene['clip'] is not None and scene['kind'] != 'card':
        return _fear_shot(index, scene)
    seconds = scene['duration']
    tail = f'trim=duration={seconds:.4f},setpts=PTS-STARTPTS,format=yuv420p[s{index}]'
    clip = scene['clip']
    if clip is None:
        grade = ',eq=brightness=-0.12:saturation=0.85' if scene['kind'] == 'card' else ''
        return (['-f', 'lavfi', '-i', wide_gradient(index, mood, seconds)],
                f'[{index}:v:0]scale={WIDTH}:{HEIGHT}:flags=bicubic,setsar=1,fps={FPS}{grade},{tail}')
    need, length = seconds + 0.3, float(clip.get('duration') or 0)
    offset = min(1.0, (length - need) / 2) if length >= need + 1 else 0.0
    # A clip shown before carries on from there (after a chapter card, or when a segment has few clips), as
    # long as enough of it is left. Libraries round lengths up, hence the margin: a shot must not run off the
    # end of its file and jump back to the start.
    earlier = float(scene.get('at') or 0)
    if earlier and length - 0.6 >= offset + earlier + need:
        offset += earlier
    # Pexels' duration is rounded and can be longer than the file. Looping the input, and holding the last
    # frame as a final guard, keeps every shot exactly its length, so later chapters never drift from the voice.
    options = ['-stream_loop', '-1', '-ss', f'{offset:.3f}', '-t', f'{need:.3f}', '-i', clip['file']]
    if Path(str(clip['file'])).suffix.lower() in STILL_SUFFIXES:  # A picture behind the card: looped, not sought.
        options = ['-loop', '1', '-framerate', str(FPS), '-t', f'{need:.3f}', '-i', clip['file']]
    if scene['kind'] == 'card':
        # Behind the chapter title: the same real footage, out of focus and dimmed so the words stand out.
        return options, (f'[{index}:v:0]scale=480:270:force_original_aspect_ratio=increase:flags=bilinear,crop=480:270,'
                         f'gblur=sigma=7,scale={WIDTH}:{HEIGHT}:flags=bicubic,setsar=1,fps={FPS},'
                         f'eq=saturation=0.8:brightness=-0.2,tpad=stop_mode=clone:stop_duration=1,{tail}')
    return options, (f'[{index}:v:0]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=bicubic,'
                     f'crop={WIDTH}:{HEIGHT},setsar=1,fps={FPS},eq=saturation=1.08:contrast=1.03:brightness=-0.03,'
                     f'tpad=stop_mode=clone:stop_duration=1,{tail}')


def _fear_shot(index: int, scene: dict) -> tuple[list[str], str]:
    """One fear shot: footage as scene_input cuts it (without its grade), or a still picture filmed by a slow
    camera; a reveal's hold pushes in on either."""
    seconds, clip = scene['duration'], scene['clip']
    need = seconds + 0.3
    tail = f'trim=duration={seconds:.4f},setpts=PTS-STARTPTS,format=yuv420p[s{index}]'
    still = Path(str(clip['file'])).suffix.lower() in STILL_SUFFIXES
    move = scene.get('move', 'static')
    if still:
        options = ['-loop', '1', '-framerate', str(FPS), '-t', f'{need:.3f}', '-i', clip['file']]
    else:
        options, _ = scene_input(index, {**scene, 'kind': 'shot'}, 'chill')  # The same in-point and looping.
    moving = move != 'static' and (still or scene['kind'] == 'hold')
    fit = (motion_filter(move, seconds, float(scene.get('amount') or 0.06)) if moving else
           f'scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=bicubic,crop={WIDTH}:{HEIGHT},setsar=1,fps={FPS}')
    return options, f'[{index}:v:0]{fit},tpad=stop_mode=clone:stop_duration=1,{tail}'


def overlay_times(plan: dict, segments: list[dict], footage: set) -> list[dict]:
    """When each segment's headline and key points are on screen (chapter-local seconds).

    Over footage the text is a brief caption that then leaves the picture clear, one key point at a time; on a
    gradient the headline and points stay, because they are the picture. The sound design uses the same times.
    """
    rows = []
    for span in plan['segments']:
        segment = segments[span['index']]
        start, end = span['start'] + 0.12, span['end'] - 0.15
        bullets = segment.get('bullets') or []
        on_footage = span['index'] in footage
        step = min(4.5 if on_footage else 3.5, max(0.8, (end - start - 1.5) / max(1, len(bullets))))
        points = []
        for row, bullet in enumerate(bullets):
            at = start + (1.6 if on_footage else 0.9) + row * step
            until = min(end, at + step, at + HOLD_POINT) if on_footage else end
            if until - at >= 0.5:
                points.append({'text': bullet, 'start': round(at, 3), 'end': round(until, 3), 'row': row})
        rows.append({'index': span['index'], 'footage': on_footage, 'headline': segment.get('headline') or '',
                     'start': round(start, 3), 'end': round(min(end, start + HOLD_HEADLINE) if on_footage else end, 3),
                     'points': points})
    return rows


def fear_grade(archival: bool = False, painted: bool = False) -> str:
    """The fear grade as an FFmpeg filter chain. Old black-and-white archive pictures skip the desaturation.
    painted: the presenter look's night pictures, which are dark already (FEAR_GRADE_PAINTED: no darkening)."""
    grade = FEAR_GRADE_PAINTED if painted else FEAR_GRADE
    if not archival:
        return grade
    return grade.replace('eq=saturation=0.78,', '').replace('saturation=0.78:', '').replace('saturation=0.72:', '')


# ----- real archive pictures (archive.py) -------------------------------------------------------------------
# Owner rule 11: real photos and documents come first. A real still is filmed gently: a slow push or drift of
# 2-4% over its shot, never a zoom into a face, no shake. A page (document, newspaper, map) and a photo too narrow
# for the screen are shown whole on a dark, blurred copy of themselves, so nothing is cropped to nonsense. A clip or
# shot is real when it carries 'real': {'kind', 'is_person', 'victim', 'grayscale'} (archive.Match).
REAL_PUSH = (0.02, 0.04)  # 2% for a short shot, 4% once it is held REAL_PUSH_FULL seconds.
REAL_PUSH_FULL = 9.0
REAL_COVER_ASPECT = 1.45  # A photo at least this wide fills the screen (a 3:2 photo loses a sixth of its height).
REAL_PERSON_ASPECT = 1.6  # A photo of people fills it only when it is nearly as wide: no head is cut off.
PAGE_KINDS = ('document', 'newspaper', 'map')
PAGE_SHARE = 0.94  # A page as wide as the screen fills this much of it.
PAGE_ZOOM = 1.3  # A tall page is shown this much taller than the screen, from its top: the heading can be read.
REAL_MIN = {'person': 2.5, 'page': 3.5}  # Seconds a real person or a page is held at least.
PLAIN_GRADE = 'noise=alls=5:allf=t'  # A real person's photo: grain only, no tint, vignette or contrast (no horror grade).
STILL_CLIP = ('-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14')  # A real still filmed for the presenter look.


def real_of(item) -> dict | None:
    """The archive record of a clip, scene or shot, or None for stock footage and painted pictures."""
    real = (item or {}).get('real') if isinstance(item, dict) else None
    return real if isinstance(real, dict) else None


def real_person(real: dict | None) -> bool:
    return bool(real and (real.get('is_person') or real.get('victim') or real.get('kind') == 'portrait'))


def real_page(real: dict | None) -> bool:
    return bool(real and real.get('kind') in PAGE_KINDS)


def real_shortest(real: dict | None) -> float:
    """How long a real still is held at least: a page 3.5 s, a person 2.5 s, anything else as any shot."""
    return REAL_MIN['page'] if real_page(real) else REAL_MIN['person'] if real_person(real) else MIN_SEGMENT


def real_amount(seconds: float) -> float:
    """How far the camera travels over a real still: 2% over a short shot, 4% over a long one."""
    low, high = REAL_PUSH
    return round(low + (high - low) * min(1.0, max(0.0, (seconds - 3.0) / (REAL_PUSH_FULL - 3.0))), 4)


def real_move(real: dict | None, seed: int = 0) -> str:
    """'drift' (sideways, no zoom) for a photo of a person, 'page' (a push toward the upper third, where the
    heading is) for a page, else a push in, a drift or a pull out in turn."""
    if real_person(real):
        return 'drift'
    if real_page(real):
        return 'page'
    return ('push_in', 'drift', 'pull_out')[seed % 3]


def picture_size(path) -> tuple[int, int] | None:
    """(width, height) of a picture file, or None when it cannot be read."""
    try:
        from PIL import Image
        with Image.open(path) as picture:
            return int(picture.width), int(picture.height)
    except Exception:  # noqa: BLE001 - an unreadable picture is filmed as if it were screen-shaped
        return None


def real_still_filter(source: str, real: dict | None, seconds: float, size: tuple[int, int] | None, *,
                      seed: int = 0, tag: str = 'r') -> str:
    """The FFmpeg filters that film one real still, from the input pad named source to 1920x1080 at 30 fps (the
    caller adds the output pad). The picture is set at twice the screen first, so the move does not judder."""
    wide, high = size if size and min(size) > 0 else (WIDTH, HEIGHT)
    aspect = wide / high
    big_w, big_h = 2 * WIDTH, 2 * HEIGHT
    amount = real_amount(seconds)
    along = f'on/{max(1, round(seconds * FPS) - 1)}'
    move = real_move(real, seed)
    zoom = {'push_in': f'1+{amount:.4f}*{along}', 'page': f'1+{amount:.4f}*{along}',
            'pull_out': f'{1 + amount:.4f}-{amount:.4f}*{along}'}.get(move, f'{1 + amount:.4f}')
    x = '(iw-iw/zoom)/2'
    if move == 'drift':
        x = f'(iw-iw/zoom)*{along}' if seed % 2 == 0 else f'(iw-iw/zoom)*(1-{along})'
    y = '(ih-ih/zoom)/3' if move == 'page' else '(ih-ih/zoom)/2'
    camera = f'setsar=1,fps={FPS},zoompan=z={zoom}:x={x}:y={y}:d=1:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1'
    page = real_page(real)
    if not page and aspect >= (REAL_PERSON_ASPECT if real_person(real) else REAL_COVER_ASPECT):
        # Wide enough to fill the screen: a little is cropped, more from the bottom than from the top.
        return (f'[{source}]scale={big_w}:{big_h}:force_original_aspect_ratio=increase:flags=lanczos,'
                f'crop={big_w}:{big_h}:(iw-ow)/2:(ih-oh)*0.4,{camera}')
    if page and aspect < 1.0:
        tall = big_h * PAGE_ZOOM  # A tall page: larger than the screen and from its top, where the heading is.
        if tall * aspect > big_w * PAGE_SHARE:
            tall = big_w * PAGE_SHARE / aspect
    else:
        share = PAGE_SHARE if page else 1.0  # Whole, as large as the screen allows.
        tall = min(big_h * share, big_w * share / aspect)
    fit_h = max(2, 2 * round(tall / 2))
    fit_w = max(2, 2 * round(tall * aspect / 2))
    left = (big_w - fit_w) // 2
    top = round(big_h * 0.03) if fit_h > big_h else (big_h - fit_h) // 2
    behind = (f'scale={WIDTH // 4}:{HEIGHT // 4}:force_original_aspect_ratio=increase:flags=bilinear,'
              f'crop={WIDTH // 4}:{HEIGHT // 4},gblur=sigma=12,scale={big_w}:{big_h}:flags=bicubic,'
              'eq=brightness=-0.22:saturation=0.7')
    return (f'[{source}]split=2[{tag}a][{tag}b];[{tag}a]{behind}[{tag}c];'
            f'[{tag}b]scale={fit_w}:{fit_h}:flags=lanczos[{tag}d];'
            f'[{tag}c][{tag}d]overlay={left}:{top},{camera}')


def real_grade(real: dict | None, genre: str = 'explainer') -> str:
    """The grade of one real still as an FFmpeg filter chain ('' for none): a real person's photo gets grain only
    in a fear video and nothing in an explainer; a black-and-white picture the archival grade (no desaturation
    pass); a colour one the footage grade."""
    if genre == 'fear':
        if real_person(real):
            return PLAIN_GRADE
        return fear_grade(archival=bool((real or {}).get('grayscale')))
    if real_person(real):
        return ''
    return ('eq=contrast=1.03:brightness=-0.03' if (real or {}).get('grayscale')
            else 'eq=saturation=1.08:contrast=1.03:brightness=-0.03')


def _real_shot(index: int, scene: dict, genre: str = 'explainer') -> tuple[list[str], str]:
    """One real still of the footage look: filmed by real_still_filter. An explainer's still gets its grade here;
    a fear chapter is graded scene by scene in render_chapter (scene_grade)."""
    seconds, clip = scene['duration'], scene['clip']
    real = real_of(clip)
    options = ['-loop', '1', '-framerate', str(FPS), '-t', f'{seconds + 0.3:.3f}', '-i', clip['file']]
    grade = real_grade(real, genre) if genre != 'fear' else ''
    return options, (real_still_filter(f'{index}:v:0', real, seconds, picture_size(clip['file']), seed=index,
                                       tag=f'r{index}')
                     + f',tpad=stop_mode=clone:stop_duration=1,{grade + "," if grade else ""}'
                     + f'trim=duration={seconds:.4f},setpts=PTS-STARTPTS,format=yuv420p[s{index}]')


def scene_grade(scene: dict) -> str:
    """A fear scene's own grade: a real still's (real_grade), else the footage grade."""
    real = real_of(scene.get('clip'))
    return real_grade(real, 'fear') if real and scene.get('kind') != 'card' else fear_grade()


REAL_FOLLOW = 1.5  # A real still pushed back by the one before it (held longer) is still shown when this much is left.


def place_stills(scenes: list[dict], stills: list[dict], *, shortest: float = MIN_SEGMENT) -> list[dict]:
    """Show real stills in a footage chapter while their sentences are said. stills: {'start', 'end', 'clip'} in
    chapter seconds, the clip carrying 'real'. Each takes its time out of the shots under it (a stock shot cut in
    two carries on where it was left); a piece left shorter than `shortest` joins the still. A still is held at
    least real_shortest seconds when the shot after it has the room. The chapter card, a held chill or reveal shot
    and another real still are never cut into: that still is left out. Two stills in a row meet at the cut between
    their sentences: the first is never stretched over the next one's start, and when the first is held longer
    (a page, a person) the next begins where it ends, if REAL_FOLLOW seconds of it are left. Returns new scenes;
    the input is unchanged."""
    scenes = [dict(scene) for scene in scenes]
    ordered = sorted(stills or [], key=lambda row: row['start'])
    previous = 0.0  # Where the last still placed ends.
    for number, still in enumerate(ordered):
        if not scenes:
            break
        following = snap(float(ordered[number + 1]['start'])) if number + 1 < len(ordered) else None
        start = snap(max(0.0, float(still['start']), previous))
        end = snap(min(float(still['end']), scenes[-1]['end']))
        if start > float(still['start']) + 1e-6 and end - start < REAL_FOLLOW:
            continue  # The still before it took nearly all of its sentence.
        end = snap(min(max(end, start + real_shortest(real_of(still['clip']))), scenes[-1]['end']))
        under = [scene for scene in scenes if scene['end'] > start + 1e-6 and scene['start'] < end - 1e-6]
        if end - start < shortest or not under:
            continue
        if any(scene['kind'] in ('card', 'hold') or real_of(scene.get('clip')) for scene in under):
            continue
        first, last = under[0], under[-1]
        if start - first['start'] < shortest:
            start = first['start']
        if last['end'] - end < shortest:
            # The short rest of the shot joins the still, unless the next still starts inside it: then the two
            # meet at the next one's start (no flash of stock between them, and the next is not lost).
            end = last['end'] if following is None or last['end'] <= following + 1e-6 else max(end, following)
        placed = []
        for scene in scenes:
            if not any(scene is one for one in under):
                placed.append(scene)
                continue
            if scene is first:
                if scene['start'] < start - 1e-6:
                    placed.append({**scene, 'end': start})
                placed.append({'start': start, 'end': end, 'clip': still['clip'], 'kind': 'shot', 'reuse': 0, 'at': 0.0})
            if scene is last and scene['end'] > end + 1e-6:
                rest = {**scene, 'start': end}
                if scene.get('clip') is not None:  # The stock shot carries on from where the still cut in.
                    rest['at'] = round(float(scene.get('at') or 0) + (end - scene['start']), 4)
                placed.append(rest)
        scenes = placed
        previous = end
    for scene in scenes:
        scene['duration'] = round(scene['end'] - scene['start'], 4)
    return [scene for scene in scenes if scene['duration'] > 0]


def still_clip(source, output: Path, seconds: float, real: dict | None, *, seed: int = 0) -> Path:
    """Film one real still (real_still_filter) into output: H.264, no sound, half a second longer than seconds.
    The presenter look plays it as a clip, so the still keeps its own gentle move. It is not graded here: the
    chapter's grade covers it (studio_grade)."""
    need = seconds + 0.5
    chain = real_still_filter('0:v:0', real, seconds, picture_size(source), seed=seed) + ',format=yuv420p[v]'
    run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-loop', '1', '-framerate',
         str(FPS), '-t', f'{need:.3f}', '-i', str(source), '-filter_complex', chain, '-map', '[v]', '-t', f'{need:.3f}',
         '-r', str(FPS), *STILL_CLIP, '-pix_fmt', 'yuv420p', '-an', str(output)], timeout=300)
    return Path(output)


def shot_look(shot: dict) -> str:
    """What grade a presenter-look shot gets: 'plain' (a real person's photo), 'archival' (a black-and-white real
    picture), 'footage' (stock video, a colour archive photo) or 'painted' (a painted picture, the host)."""
    if shot.get('card'):  # A drawn card or the end bed (youtuber/cards.py) has its colours already: only the grain.
        return 'plain'
    if shot.get('kind') == 'clip' and shot.get('night'):
        return 'plain'  # scene_look.NightFilm made it night already: graded again, the bomber of the first line was a shape in the dark (mean 18 of 255).
    if (shot.get('camera') or {}).get('look') == 'story' and shot.get('kind') != 'clip':
        return 'plain'  # A told story's photo was graded as it was filmed (youtuber/scene_look.py): only the grain.
    real = real_of(shot)
    if real is not None:
        return 'plain' if real_person(real) else 'archival' if real.get('grayscale') else 'footage'
    return 'footage' if shot.get('kind') == 'clip' else 'painted'


def studio_grade(shots: list[dict]) -> str:
    """A fear chapter's grade in the presenter look, shot by shot: painted pictures and the host keep
    fear_grade(painted=True); stock video and colour archive photos get the footage grade's levels (fear_grade());
    black-and-white archive pictures the archival grade (fear_grade(archival=True): no desaturation pass); a real
    person's photo only the grain. One filter chain for the whole chapter: each part is switched on for its
    shots' times (FFmpeg's timeline, enable=). The tint, vignette and grain are shared. With painted pictures only
    it is exactly fear_grade(painted=True)."""
    spans: dict[str, list] = {'plain': [], 'archival': [], 'footage': []}
    for shot in shots:
        look = shot_look(shot)
        if look in spans:
            if spans[look] and abs(spans[look][-1][1] - shot['start']) < 1e-3:
                spans[look][-1][1] = shot['end']  # Neighbours of one look: one span.
            else:
                spans[look].append([shot['start'], shot['end']])
    if not any(spans.values()):
        return fear_grade(painted=True)

    def during(*looks) -> str:
        return '+'.join(f'between(t,{start:.3f},{end - 0.001:.3f})' for look in looks for start, end in spans[look])

    levels, curve, tint, vignette, grain = FEAR_GRADE_PAINTED.split(',')
    parts = [f"{levels}:enable='not({during(*spans)})'", f"{curve}:enable='not({during(*spans)})'"]
    if spans['footage']:
        parts.append(f"{FEAR_GRADE.split(',')[0]}:enable='{during('footage')}'")
    if spans['archival']:
        parts.append(f"{fear_grade(archival=True).split(',')[0]}:enable='{during('archival')}'")
    if spans['plain']:
        parts += [f"{tint}:enable='not({during('plain')})'", f"{vignette}:enable='not({during('plain')})'"]
    else:
        parts += [tint, vignette]
    return ','.join([*parts, grain])


def fear_captions(plan: dict, segments: list[dict]) -> list[dict]:
    """When each segment's caption (a date or place stamp, a name card, a short quoted line) is on screen.
    Fear videos show no headlines or key points: only these, and only when the segment has one.

    With the plan's 'said' (each sentence's start, segment and text) a label waits for the sentence that says it
    (label_line): the first real video showed dates and names a sentence early."""
    rows = []
    said = plan.get('said') or []
    for span in plan['segments']:
        segment = segments[span['index']] if span['index'] < len(segments) else {}
        text = ' '.join(str(segment.get('caption') or '').split())
        start = max(span['start'] + 0.4, plan['card'] + 1.3 if plan['card'] > 0 else 0.0)
        last = span['end'] - 0.15
        at = label_line(text, said, span['index']) if text else None
        if at is not None and at + 0.1 > start:
            start, last = at + 0.1, plan['duration'] - 0.15  # Said late in its segment: it may stay into the next.
        end = min(last, start + HOLD_CAPTION + TYPE_STEP * len(text) / 1000)
        if text and end - start >= 1.0:
            rows.append({'index': span['index'], 'text': text, 'start': round(start, 3), 'end': round(end, 3)})
    for row, following in zip(rows, rows[1:]):  # Never two labels at once.
        row['end'] = round(min(row['end'], following['start'] - 0.2), 3)
    return [row for row in rows if row['end'] - row['start'] >= 1.0]


LABEL_AHEAD = 2  # Sentences of the next segment that may be the one a label belongs to.
LABEL_STOP = frozenset('the and for from with that this near was were his her their into'.split())


def label_line(text: str, said: list[dict], segment: int) -> float | None:
    """When the sentence that says a label's words starts: the first of the segment's sentences (or the next two)
    that has the most of the label's names, numbers and words. None when no sentence says any of it."""
    def words(value) -> set[str]:
        found = re.findall(r"[^\W_]+", str(value or '').lower())
        return {word for word in found if (word.isdigit() or len(word) > 2) and word not in LABEL_STOP}
    wanted = words(text)
    own = [row for row in said if row['segment'] == segment]
    if not wanted or not own:
        return None
    after = [row for row in said if row['start'] > own[-1]['start']][:LABEL_AHEAD]
    rows = [(len(wanted & words(row['text'])), row) for row in [*own, *after]]
    best = max(score for score, _ in rows)
    if not best:
        return None
    ours = max(score for score, _ in rows[:len(own)])
    # Another segment's sentence takes the label only when it says clearly more of it.
    pool = rows[:len(own)] if ours and best < ours + 2 else rows
    top = max(score for score, _ in pool)
    return float(next(row['start'] for score, row in pool if score == top))


def typewriter(text: str, step: int = TYPE_STEP) -> str:
    """ASS text whose letters appear one after another, as if typed."""
    return ''.join(char if char == ' ' else rf'{{\alpha&HFF&\t({n * step},{n * step + 1},\alpha&H00&)}}' + ass_text(char)
                   for n, char in enumerate(text))


def chapter_ass(plan: dict, segments: list[dict], cues: list[dict], *, number: int, total: int, title: str,
                footage: set, subtitles: bool, studio: bool = False, genre: str = 'explainer', labels: list | None = None,
                accents: dict | None = None, tag: float | None = None) -> str:
    """Card, chapter tag, headlines and key points (big on gradients, brief captions over footage) and subtitles.

    footage holds the indexes of the segments shown over stock footage; the others are on gradients.
    studio is the presenter look: the chapter title sits beside him, not across his mask, in the studio's red.
    genre 'fear' shows each segment's caption as a typewriter lower third instead of headlines and key points.
    labels, accents and tag are the edit plan's (youtuber/edit_run.py, fear only): the lower thirds with their times
    instead of fear_captions, {subtitle number: the word in it to colour}, and how long the chapter tag stays.
    """
    if genre == 'fear':
        return _fear_ass(plan, segments, cues, number=number, total=total, title=title, subtitles=subtitles,
                         studio=studio, labels=labels, accents=accents, tag=tag)
    events = []

    def add(layer: int, start: float, end: float, style: str, text: str) -> None:
        if end - start >= 0.05:
            events.append(f'Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{text}')

    card = plan['card']
    if card > 0:
        # Napoleon fix 7: the last chapter shows its number too; 'WRAP-UP' told viewers the video was over.
        from longform import chapter_kicker  # Imported here: longform is the heavier module.
        kicker = chapter_kicker(number, total)
        if studio:
            add(2, 0.0, card + STUDIO_CARD_TAIL, 'Kicker', r'{\an1\pos(112,' + str(770 if len(title) <= 26 else 690) + r')\fs40\c' + STUDIO_RED
                + r'&\fad(150,250)}' + kicker)
            add(2, 0.12, card + STUDIO_CARD_TAIL, 'Card', r'{\an1\pos(110,872)\fs74\q0\fad(200,250)\clip(0,0,1500,1080)}'
                + '\\N'.join(ass_text(part) for part in wrap_title(title).split('\n')))
        else:
            add(2, 0.0, card, 'Kicker', r'{\pos(960,420)\fad(150,250)}' + kicker)
            add(2, 0.12, card, 'Card', r'{\pos(960,560)\fad(200,250)\fscx92\fscy92\t(0,320,\fscx100\fscy100)}' + ass_text(title))
        add(1, card + 0.3, plan['duration'], 'Tag', r'{\fad(400,0)}' + ass_text(f'{number - 1 if number < total else "★"} · {title}'))
    accent = '{\\c' + (STUDIO_RED if studio else YELLOW) + '&}'
    for row in overlay_times(plan, segments, footage):
        if row['footage']:
            if row['headline']:
                add(2, row['start'], row['end'], 'Head', r'{\fad(250,350)\move(60,880,96,880,0,300)}' + accent + '▌ {\\c&HFFFFFF&}'
                    + ass_text(row['headline']))
            for point in row['points']:
                add(2, point['start'], point['end'], 'Point', r'{\fad(220,300)\move(70,786,96,786,0,260)}' + ass_text(point['text']))
        else:
            top = 330 if row['points'] else 470
            if row['headline']:
                add(2, row['start'], row['end'], 'Big', rf'{{\pos(960,{top})\fad(220,200)\fscx90\fscy90\t(0,300,\fscx100\fscy100)}}'
                    + ass_text(row['headline'].upper()))
            for point in row['points']:
                y = top + 150 + point['row'] * 96
                add(2, point['start'], point['end'], 'List', rf'{{\fad(200,200)\move(930,{y},960,{y},0,240)}}' + accent
                    + '• {\\c&HFFFFFF&}' + ass_text(point['text']))
    if subtitles:
        for cue in cues:
            add(3, cue['start'], cue['end'], 'Sub', ass_text(cue['text']))
    return ASS_HEADER.format(width=WIDTH, height=HEIGHT) + STYLES + EVENTS + '\n'.join(events) + '\n'


NAME_SIZE, JOB_SIZE, NAME_ROOM = 66, 40, 506   # A name label stays left of a portrait that stands in the middle of the screen.
NAME_LEAST = 300  # ...but is never set smaller than for this room, however wide the portrait is ('room' of the label's row).


def _text_width(text: str, size: float) -> float:
    """About how wide Segoe UI Bold is drawn by the subtitle renderer at this size (its line height, 1.33 times the letters')."""
    try:
        from PIL import ImageFont
        return ImageFont.truetype('segoeuib.ttf', 100).getlength(text) * size / 133
    except OSError:
        return len(text) * size * 0.42


def _two_lines(text: str, room: float) -> list[str]:
    """What somebody was, on one line, or on two of about the same length when one would run into his photo: before "and" where it can."""
    words = text.split()
    if len(words) < 2 or _text_width(text, JOB_SIZE) * 0.95 <= room:
        return [text]
    ways = [(max(_text_width(' '.join(words[:cut]), JOB_SIZE), _text_width(' '.join(words[cut:]), JOB_SIZE))
             - 60 * (words[cut].lower() in ('and', 'of', 'in', 'on', 'at', 'for')), cut) for cut in range(1, len(words))]
    cut = min(ways)[1]
    return [' '.join(words[:cut]), ' '.join(words[cut:])]


def name_label(row: dict) -> list[tuple[int, float, float, str, str]]:
    """A person's name as a documentary shows it: a red rule that draws itself, the name large, what he was under it. The typed line of 34
    pixels said a name nobody could read on a phone, and not who he was."""
    name, job, start, end = str(row['name']), str(row.get('job') or ''), row['start'], row['end']
    room = min(NAME_ROOM, max(NAME_LEAST, float(row.get('room') or NAME_ROOM)))
    # Two people in one photo: on one line their names were 37 pixels high, and nobody reads that on a phone.
    pair = re.split(r'\s+(?=and\s)', name, maxsplit=1, flags=re.I) if _text_width(name, NAME_SIZE) > room else [name]
    size = min(NAME_SIZE, *(NAME_SIZE * room / max(1.0, _text_width(part, NAME_SIZE)) for part in pair))
    under = _two_lines(job, room) if job else []
    small = min(JOB_SIZE, *(JOB_SIZE * room / max(1.0, _text_width(line, JOB_SIZE) * 0.95) for line in under)) if job else 0
    more = round(1.02 * size) * (len(pair) - 1)
    top, wide = (816 - 42 * (len(under) - 1) if job else 838) - more, round(min(room, max(*(_text_width(part, size) for part in pair), 160)))
    rows = [(2, start, end, 'Sub', r'{\an7\pos(112,' + str(top) + r')\bord0\shad0\c' + STUDIO_RED + r'&\fad(150,300)\fscx0\t(0,380,0.5,\fscx100)\p1}m 0 0 l '
             + f'{wide} 0 {wide} 5 0 5' + r'{\p0}'),
            *((2, start + 0.1 + 0.1 * place, end, 'Sub', r'{\an7\move(94,' + f'{top + 10 + round(1.02 * size) * place},112,{top + 10 + round(1.02 * size) * place}' + r',0,320)\fs'
               + f'{size:.0f}' + r'\bord2.5\shad1\fad(220,300)}' + ass_text(part)) for place, part in enumerate(pair))]
    for number, line in enumerate(under):
        down = top + more + 14 + round(size) + round(1.05 * small) * number
        rows.append((2, start + 0.28, end, 'Sub', r'{\an7\move(94,' + f'{down},112,{down}' + r',0,320)\b0\fs' + f'{small:.0f}'
                     + r'\bord3\shad1\c&HF2F2F2&\fad(220,300)}' + ass_text(line)))
    return rows


def _fear_ass(plan: dict, segments: list[dict], cues: list[dict], *, number: int, total: int, title: str,
              subtitles: bool, studio: bool, labels: list | None = None, accents: dict | None = None,
              tag: float | None = None) -> str:
    """The fear captions: a quiet card in red and white, the chapter tag, typewriter stamps and subtitles."""
    events = []

    def add(layer: int, start: float, end: float, style: str, text: str) -> None:
        if end - start >= 0.05:
            events.append(f'Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{text}')

    red = r'\c' + STUDIO_RED + '&'
    card = plan['card']
    if card > 0 and tag != 0:  # tag 0 is a told story: no chapter title and no corner tag in it.
        # Napoleon fix 7 (owner decision): the last chapter shows its number like every other one; a 'FINAL
        # CHAPTER' card told viewers the video was nearly over, and they left.
        from longform import chapter_kicker  # Imported here: longform is the heavier module.
        kicker = chapter_kicker(number, total)
        if studio:
            add(2, 0.0, card + STUDIO_CARD_TAIL, 'Kicker', r'{\an1\pos(112,' + str(770 if len(title) <= 26 else 690) + r')\fs40' + red
                + r'\fad(300,300)}' + kicker)
            add(2, 0.12, card + STUDIO_CARD_TAIL, 'Card', r'{\an1\pos(110,872)\fs74\q0\fad(400,300)\clip(0,0,1500,1080)}'
                + '\\N'.join(ass_text(part) for part in wrap_title(title).split('\n')))
        else:  # No pop-in: the title fades up slowly, like a title card in a documentary.
            add(2, 0.0, card, 'Kicker', r'{\pos(960,420)' + red + r'\fad(300,300)}' + kicker)
            add(2, 0.12, card, 'Card', r'{\pos(960,560)\fad(500,300)}' + ass_text(title))
        # The corner tag carries the number too, the last chapter's included (no end-of-video star).
        until = plan['duration'] if tag is None else min(plan['duration'], card + 0.3 + tag)
        add(1, card + 0.3, until, 'Tag', (r'{\fad(400,0)}' if tag is None else r'{\fad(400,400)}')
            + ass_text(f'{max(1, number - 1)} · {title}'))
    for row in fear_captions(plan, segments) if labels is None else labels:
        if row.get('name'):
            for piece in name_label(row):
                add(*piece)
            continue
        width = round(len(row['text']) * 23)  # Measured: Consolas at 44 px with spacing 2 is about 23 px a letter.
        add(2, row['start'], row['end'], 'Type', r'{\an7\pos(112,836)\bord0\shad0' + red
            + r'\fad(300,300)\p1}m 0 0 l ' + f'{width} 0 {width} 4 0 4' + r'{\p0}')
        add(2, row['start'] + 0.15, row['end'], 'Type', r'{\an1\pos(112,900)\fad(0,300)}' + typewriter(row['text'], row.get('step') or TYPE_STEP))
    if subtitles:
        for place, cue in enumerate(cues):
            text, words = ass_text(cue['text']), str(cue['text']).split()
            word = (accents or {}).get(place)
            if word is not None and word < len(words):  # One word in the accent colour: a name or a number.
                parts = [ass_text(part) for part in words]
                parts[word] = '{' + red + '}' + parts[word] + r'{\c}'
                text = ' '.join(parts)
            add(3, cue['start'], cue['end'], 'Sub', text)
    return ASS_HEADER.format(width=WIDTH, height=HEIGHT) + FEAR_STYLES + EVENTS + '\n'.join(events) + '\n'


def wrap_title(title: str, limit: int = 26) -> str:
    """A chapter title on at most two lines, broken near the middle (for the title beside the presenter)."""
    words = title.split()
    if len(title) <= limit or len(words) < 2:
        return title
    best = min(range(1, len(words)), key=lambda cut: abs(len(' '.join(words[:cut])) - len(' '.join(words[cut:]))))
    return ' '.join(words[:best]) + '\n' + ' '.join(words[best:])


def render_chapter(*, work: Path, number: int, scenes: list[dict], ass: str, duration: float, mood: str,
                   encoder: str | None = None, genre: str = 'explainer') -> dict:
    """Render chapterN.mp4 (video only) in work. encoder pins the encoder, so every chapter matches.

    A fear chapter gets one grade over every picture (fear_grade), under the captions so they stay white. With
    a real archive still in it, every scene gets its own grade instead (scene_grade: the archival grade for a
    black-and-white picture, grain only for a real person, the footage grade for everything else)."""
    if not scenes:
        raise ValueError('A chapter needs at least one scene.')
    name = f'chapter{number}'
    (work / f'{name}.ass').write_text(ass, encoding='utf-8')
    inputs, graph = [], []
    for index, scene in enumerate(scenes):
        options, chain = scene_input(index, scene, mood, genre) if genre == 'fear' else scene_input(index, scene, mood)
        inputs += options
        graph.append(chain)
    grade = f'{fear_grade()},' if genre == 'fear' else ''
    if genre == 'fear' and any(real_of(scene.get('clip')) is not None for scene in scenes):
        for index, scene in enumerate(scenes):
            graph[index] = graph[index].replace(f'format=yuv420p[s{index}]', f'{scene_grade(scene)},format=yuv420p[s{index}]')
        grade = ''
    graph.append(''.join(f'[s{i}]' for i in range(len(scenes))) + f'concat=n={len(scenes)}:v=1:a=0,'
                 f'{grade}ass={name}.ass,format=yuv420p[outv]')
    encoded = encode_video(
        [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *inputs,
         '-filter_complex', ';'.join(graph), '-map', '[outv]', '-t', f'{duration:.3f}', '-r', str(FPS)],
        ['-pix_fmt', 'yuv420p', '-an', '-video_track_timescale', TIMESCALE, f'{name}.mp4'],
        cwd=work, timeout=1800, encoder=encoder)
    actual = float(probe(work / f'{name}.mp4')['format']['duration'])
    if abs(actual - duration) > 0.05:  # A short chapter would put every later one out of sync with the voice.
        raise RuntimeError(f'Chapter {number} rendered {actual:.3f} s, wanted {duration:.3f} s.')
    return {'file': str(work / f'{name}.mp4'), 'encoder': encoded['encoder'], 'duration': duration,
            'scenes': len(scenes), 'stock_scenes': sum(scene['clip'] is not None for scene in scenes)}


def frame_score(path: str, at: float) -> float:
    """How clear a frame is as a thumbnail: contrast, marked down when it is too dark or washed out."""
    try:
        done = subprocess.run(
            [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-ss', f'{at:.2f}', '-i', str(path),
             '-frames:v', '1', '-vf', 'scale=64:36,format=gray', '-f', 'rawvideo', '-'],
            capture_output=True, timeout=30, check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        return -1.0
    frame = np.frombuffer(done.stdout, dtype=np.uint8)
    if frame.size < 64 * 36:
        return -1.0
    mean = float(frame.mean())
    return float(frame.std()) * (1.0 if 70 <= mean <= 185 else 0.6 if 45 <= mean <= 215 else 0.25)


def best_moment(path: str, length: float) -> float:
    """The second of the clip that makes the clearest still (bright, with contrast)."""
    if length < 1.5:
        return 0.0
    moments = [round(length * share, 2) for share in (0.15, 0.35, 0.55, 0.75)]
    scores = [frame_score(path, moment) for moment in moments]
    return moments[scores.index(max(scores))] if max(scores) > 0 else min(2.0, length / 3)


def thumbnail(*, work: Path, text: str, clip: dict | None, mood: str, output: Path, picture: Path | None = None,
              accent: str = YELLOW) -> Path:
    """A 1280x720 JPEG: a footage frame (or a picture, or a gradient), darkened on the left, with big two-colour text."""
    words = text.upper().split() or ['WATCH']
    split = max(1, min(len(words) - 1, math.ceil(len(words) / 2))) if len(words) > 1 else 1
    first, second = ' '.join(words[:split]), ' '.join(words[split:])
    longest = max(len(first), len(second), 1)
    size = max(70, min(140, int(1060 / (0.62 * longest))))
    lines = r'{\c' + accent + '&}' + ass_text(first) + (r'\N{\c&HFFFFFF&}' + ass_text(second) if second else '')
    panel = r'{\an7\pos(0,0)\bord0\shad0\1c&H000000&\1a&H50&\blur60\p1}m 0 0 l 860 0 860 720 0 720{\p0}'
    ass = (ASS_HEADER.format(width=1280, height=720)
           + f'Style: Thumb,Segoe UI Black,{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,9,6,4,64,64,0,1\n'
           + EVENTS + f'Dialogue: 0,0:00:00.00,0:00:05.00,Thumb,,0,0,0,,{panel}\n'
           + f'Dialogue: 1,0:00:00.00,0:00:05.00,Thumb,,0,0,0,,{{\\an4\\pos(64,360)}}{lines}\n')
    (work / 'thumb.ass').write_text(ass, encoding='utf-8')
    if picture is not None:
        source = ['-i', str(picture)]
    elif clip is not None:
        source = ['-ss', f'{best_moment(clip["file"], float(clip.get("duration") or 0)):.2f}', '-i', clip['file']]
    else:
        palette = PALETTES.get(mood, PALETTES['chill'])[0]
        source = ['-f', 'lavfi', '-i', f'gradients=s=1280x720:d=1:c0={palette[0]}:c1={palette[1]}:c2={palette[2]}:nb_colors=3:seed=3']
    run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *source, '-frames:v', '1',
         '-vf', 'scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1,'
         'eq=saturation=1.3:contrast=1.12,ass=thumb.ass', '-q:v', '2', 'thumb.jpg'], cwd=work, timeout=120)
    output.write_bytes((work / 'thumb.jpg').read_bytes())
    return output


def read_stereo(path: Path) -> np.ndarray:
    """A 48 kHz 16-bit WAV from sounds.py as int16 frames (n, 2)."""
    with wave.open(str(path), 'rb') as stream:
        if (stream.getframerate(), stream.getsampwidth()) != (MIX_RATE, 2):
            raise ValueError(f'{Path(path).name} must be a 48 kHz 16-bit WAV.')
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2')
        channels = stream.getnchannels()
    data = data.reshape(-1, channels)
    return np.repeat(data, 2, axis=1) if channels == 1 else data[:, :2]


def write_stereo(path: Path, frames: np.ndarray) -> None:
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(MIX_RATE)
        stream.writeframes(np.ascontiguousarray(frames, dtype='<i2').tobytes())


def music_track(path: Path, duration: float, sections: list[tuple[float, Path]], fade: float = CUE_FADE) -> Path:
    """One music file for the whole video, from its first second to its last: each section (start time, bed)
    plays its bed, and beds cross-fade (equal power, `fade` seconds ending at the section's start) where they
    change, so the music moves with the chapters instead of one loop for twenty minutes.

    A bed is a path, a (path, loop point in seconds) pair or musicbank's cue dict ('mix_path'/'path',
    'loop_point'). A bed that comes back carries on from where it left off instead of starting again. A long
    track that is not a seamless loop (a library song) loses its silent ends and cross-fades its end into its
    loop point, so it never stops or jumps; beds far from BED_LOUDNESS are brought to it."""
    write_stereo(path, _music_frames(duration, sections, fade)[0])
    return path


def _bed_key(bed) -> tuple[Path, float | None]:
    """(path, loop point) of a bed given as a path, a (path, loop point) pair or a musicbank cue dict."""
    if isinstance(bed, dict):
        return Path(bed.get('mix_path') or bed.get('path') or bed.get('file')), bed.get('loop_point')
    if isinstance(bed, (tuple, list)):
        return Path(bed[0]), (bed[1] if len(bed) > 1 else None)
    return Path(bed), None


def _section_key(section) -> tuple[Path, float | None]:
    return _bed_key(section[1]) if len(section) == 2 else _bed_key(tuple(section[1:]))


def _seamless(audio: np.ndarray) -> bool:
    """A loop made to repeat (sounds.py's beds): its last sample runs into its first like any other step, and
    its two ends are equally loud. A song's ending or fade-out is not."""
    second = min(len(audio) // 4, MIX_RATE)
    steps = np.abs(np.diff(audio[-second:], axis=0))
    jump = float(np.max(np.abs(audio[0] - audio[-1])))
    head = float(np.sqrt(np.mean(audio[:second].astype(np.float64) ** 2)) + 1e-9)
    tail = float(np.sqrt(np.mean(audio[-second:].astype(np.float64) ** 2)) + 1e-9)
    return jump <= 4 * float(np.percentile(steps, 99)) + 8 and abs(20 * math.log10(head / tail)) <= 4.0


def _quiet_ends(audio: np.ndarray, head: bool = True) -> tuple[int, int]:
    """The first and last sample of a track above BED_TRIM_DB (in 50 ms frames): its silent lead-in and its
    fade-out tail are left out of the loop."""
    frame = MIX_RATE // 20
    count = len(audio) // frame
    if count < 3:
        return 0, len(audio)
    power = np.mean(audio[:count * frame].astype(np.float64).reshape(count, frame, 2) ** 2, axis=(1, 2))
    loud = np.nonzero(10 * np.log10(power / 32768 ** 2 + 1e-20) > BED_TRIM_DB)[0]
    if not len(loud):
        return 0, len(audio)
    first = int(loud[0]) * frame if head else 0
    last = len(audio) if int(loud[-1]) == count - 1 else (int(loud[-1]) + 1) * frame  # A loud end is kept whole.
    return first, last


def _load_bed(key: tuple[Path, float | None]) -> dict:
    """A bed ready to play for any length: 'prefix' plays once, then 'cycle' repeats; 'level' is its loudness."""
    path, loop_point = key
    audio = read_stereo(path).astype(np.float32)
    fade = 0
    point = 0
    if len(audio) >= LOOP_MIN * MIX_RATE:
        first, last = _quiet_ends(audio, head=loop_point is None)
        audio = audio[first:last]
        point = min(max(0, round(float(loop_point or 0) * MIX_RATE) - first), len(audio) // 2)
        if loop_point is not None or not _seamless(audio):
            fade = min(round(LOOP_FADE * MIX_RATE), (len(audio) - point) // 3)
    level = loudness(audio[:120 * MIX_RATE].astype(np.float64) / 32768, MIX_RATE)
    if len(audio) >= 10 * MIX_RATE and level > -60 and abs(level - BED_LOUDNESS) > BED_MATCH:
        audio *= np.float32(10 ** ((BED_LOUDNESS - level) / 20))
        level = BED_LOUDNESS
    if fade:  # The end blends into the loop point, so the repeat has no seam (equal power: unrelated sound).
        angle = np.linspace(0.0, math.pi / 2, fade, dtype=np.float32)[:, None]
        cycle = audio[point:len(audio) - fade].copy()
        cycle[:fade] = audio[point:point + fade] * np.sin(angle) + audio[len(audio) - fade:] * np.cos(angle)
        prefix = audio[:len(audio) - fade]
    else:
        prefix, cycle = audio[:point], audio[point:]
    return {'buffer': np.concatenate([prefix, cycle]), 'prefix': len(prefix), 'cycle': max(1, len(cycle)),
            'level': level}


def _play(bed: dict, head: int, count: int) -> np.ndarray:
    """count frames of a bed from position head (prefix once, then the cycle again and again)."""
    position = head + np.arange(count, dtype=np.int64)
    prefix = bed['prefix']
    index = np.where(position < prefix, position, prefix + (position - prefix) % bed['cycle'])
    return bed['buffer'][index]


# A bed's own quiet moment (a bar of rest, a bass note alone) fell in a pause of the voice and was 14-18 dB down on a phone: the
# music seemed to stop. What is more than LULL_UNDER below the usual level is lifted, by LULL_LIFT at most; nothing is turned down.
LULL_UNDER, LULL_LIFT, LULL_STEP, LULL_SMOOTH = 5.0, 9.0, 0.25, 1.0


def fill_lulls(frames: np.ndarray, rate: int = MIX_RATE) -> np.ndarray:
    """frames (int16, (n, 2)), changed in place: the music's own quiet moments lifted, before any planned dip or swell is written
    in. Measured as a phone plays it; a moment that is only thin on a phone is not made louder than usual for headphones."""
    from youtuber import soundstyle  # noqa: PLC0415
    step = round(LULL_STEP * rate)
    count = len(frames) // step
    if count < 40:
        return frames
    mono = frames[:count * step].mean(axis=1, dtype=np.float32) / 32768

    def levels(sound) -> np.ndarray:
        power = (np.asarray(sound, dtype=np.float32).reshape(count, step) ** 2).mean(axis=1)
        return 10 * np.log10(np.maximum(np.convolve(np.pad(power, 1, mode='edge'), np.ones(3) / 3, 'valid'), 1e-9))

    minute = 240 * step  # In parts: twenty minutes at once need over a gigabyte.
    thin = np.concatenate([soundstyle.highpass(mono[at:at + minute], 200.0, rate).astype(np.float32) for at in range(0, len(mono), minute)])
    full, phone = levels(mono), levels(thin)
    heard = phone > -75  # Digital silence is not music.
    if heard.sum() < 40:
        return frames
    lift = np.minimum(np.median(phone[heard]) - LULL_UNDER - phone, np.median(full[heard]) + 1.0 - full)
    lift = np.where(heard, np.clip(lift, 0.0, LULL_LIFT), 0.0)
    if lift.max() < 0.5:
        return frames
    width = max(1, round(LULL_SMOOTH / LULL_STEP))
    wide = np.pad(lift, width, mode='edge')
    wide = np.array([wide[at:at + 2 * width + 1].max() for at in range(count)])  # Up before the lull, down after it.
    window = np.hanning(2 * width + 3)[1:-1]
    lift = np.convolve(np.pad(wide, width, mode='edge'), window / window.sum(), 'valid')
    middle, block = (np.arange(count) + 0.5) * step, 30 * rate
    for start in range(0, len(frames), block):
        piece = frames[start:start + block]
        gain = 10 ** (np.interp(np.arange(start, start + len(piece)), middle, lift) / 20)
        frames[start:start + block] = np.clip(piece * gain[:, None], -32000, 32000).astype(np.int16)
    return frames


def _music_frames(duration: float, sections: list, fade: float) -> tuple[np.ndarray, float]:
    """music_track's frames (int16, (n, 2)) and the music's loudness before any dips (LUFS, weighted by time)."""
    total = round(duration * MIX_RATE)
    out = np.zeros((total, 2), dtype=np.int16)
    beds: dict = {}
    heads: dict = {}
    power: dict = {}
    ramp = round(fade * MIX_RATE)
    kept = []
    for section in sections:  # The same bed twice in a row simply plays on.
        if not kept or _section_key(section) != _section_key(kept[-1]):
            kept.append(section)
    sections = kept
    for number, section in enumerate(sections):
        key = _section_key(section)
        start = float(section[0])
        following = float(sections[number + 1][0]) if number + 1 < len(sections) else duration
        begin = 0 if number == 0 else max(0, round(start * MIX_RATE) - ramp)  # Music from the very first second.
        finish = min(total, round(following * MIX_RATE))
        if finish <= begin:
            continue
        bed = beds.get(key) or beds.setdefault(key, _load_bed(key))
        piece = _play(bed, heads.get(key, 0), finish - begin)
        heads[key] = heads.get(key, 0) + finish - begin
        power[key] = power.get(key, 0.0) + max(0.0, following - start) * 10 ** (bed['level'] / 10)
        if number:  # An equal-power cross-fade over the tail of the section before.
            width = min(ramp, len(piece))
            angle = np.linspace(0.0, math.pi / 2, width, dtype=np.float32)[:, None]
            piece[:width] = piece[:width] * np.sin(angle) + out[begin:begin + width].astype(np.float32) * np.cos(angle)
        out[begin:finish] = np.clip(piece, -32768, 32767).astype(np.int16)
    seconds = max(1e-9, duration - float(sections[0][0])) if sections else 1.0
    level = sum(power.values()) / seconds
    return fill_lulls(out), (round(10 * math.log10(level), 2) if level > 0 else -70.0)


def bed_loudness(sections: list[tuple[float, Path]], duration: float) -> float:
    """The integrated loudness (LUFS) of the music before any ducking: each bed is measured once (they are
    64 s loops) and weighted by how long it plays, so twenty minutes need not be measured."""
    starts = [start for start, _ in sections] + [duration]
    power, measured = {}, {}
    for (start, bed), finish in zip(sections, starts[1:]):
        if bed not in measured:
            measured[bed] = loudness(read_stereo(bed)[:120 * MIX_RATE].astype(np.float64) / 32768, MIX_RATE)
        power[bed] = power.get(bed, 0.0) + max(0.0, finish - start) * 10 ** (measured[bed] / 10)
    seconds = max(1e-9, starts[-1] - starts[0])
    total = sum(power.values()) / seconds
    return round(10 * math.log10(total), 2) if total > 0 else -70.0


def music_score(path: Path, duration: float, sections: list, *, dips=(), builds=(), suspense: Path | None = None,
                fade: float = CUE_FADE) -> dict:
    """The whole video's music, for every genre: music_track's beds, from the first second to the last, with the
    moments of the story written into it.

    dips are (start, end) or (start, end, dB) windows (reveals, chill beats, cuts): the SAME music keeps
    playing, eased down to dB under its bed level (DIP_DB when not given; -15..-18) by start, held there to end,
    then eased back up over DIP_RETURN. It never stops, so there is never digital silence.
    builds are (start, end) or (start, end, dB) windows before a moment: the same bed swells by dB (SWELL_DB)
    and turns darker (low-passed, its 1.4-3 kHz shimmer 6 dB down) as it rises, peaking at end.
    suspense, when given, is a second bed laid quietly UNDER each build; the main bed never sinks for it.

    Returns {'file': path, 'lufs': the music's loudness before any dip (for assemble's 9 LU rule),
    'silent': digital-silence spans found in the written track (always [] unless a bed is silent)}."""
    out, lufs = _music_frames(duration, sections, fade)
    _shape_music(out, dips, builds, read_stereo(suspense).astype(np.float32) if suspense else None)
    write_stereo(path, out)
    return {'file': path, 'lufs': lufs, 'silent': silent_spans(out)}


def fear_music_track(path: Path, duration: float, sections: list, *, ducks=(), builds=(),
                     suspense: Path | None = None, fade: float = CUE_FADE) -> dict:
    """The fear music (sound_design_fear's ducks and builds): music_score. Reveals no longer go silent (owner
    rule 8): the same bed dips under them and eases back."""
    return music_score(path, duration, sections, dips=ducks, builds=builds, suspense=suspense, fade=fade)


def _smooth(x: np.ndarray) -> np.ndarray:
    """0..1 eased in and out (a raised cosine), so no level change has a corner."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def _dark(piece: np.ndarray) -> np.ndarray:
    """The piece low-passed near BUILD_DARK, with everything over 1.4 kHz 6 dB down: a darker build."""
    frequencies = np.fft.rfftfreq(len(piece), 1 / MIX_RATE)
    shelf = np.clip((frequencies - 1000.0) / 400.0, 0.0, 1.0)
    response = 10 ** (-6 * shelf / 20) / np.sqrt(1 + (frequencies / BUILD_DARK) ** 4)
    return np.fft.irfft(np.fft.rfft(piece, axis=0) * response[:, None], len(piece), axis=0).astype(np.float32)


def _shape_music(out: np.ndarray, dips, builds, tension: np.ndarray | None = None) -> None:
    """Write music_score's dips and builds into out (int16 frames), in place, one stretch of moments at a time."""
    moments = []
    for build in builds:
        start, end = float(build[0]), float(build[1])
        if end - start >= 1.0:
            moments.append(('build', start, end, float(build[2]) if len(build) > 2 else SWELL_DB,
                            start, end + DIP_RAMP + 0.3))
    for dip in dips:
        start, end = float(dip[0]), float(dip[1])
        if end > start:
            moments.append(('dip', start, end, float(dip[2]) if len(dip) > 2 else DIP_DB,
                            start - DIP_RAMP, end + DIP_RETURN))
    moments.sort(key=lambda moment: moment[4])
    stretches: list[list] = []
    for moment in moments:  # Moments that touch are shaped together, so their curves combine.
        if stretches and moment[4] <= stretches[-1][-1][5]:
            stretches[-1].append(moment)
            stretches[-1].sort(key=lambda item: item[5])
        else:
            stretches.append([moment])
    total = len(out)
    for stretch in stretches:
        begin = max(0, round(min(item[4] for item in stretch) * MIX_RATE))
        finish = min(total, round(max(item[5] for item in stretch) * MIX_RATE))
        if finish - begin < 2:
            continue
        clock = np.arange(begin, finish, dtype=np.float64) / MIX_RATE
        swell, lowest, dark, engaged = (np.zeros_like(clock) for _ in range(4))
        for kind, start, end, decibels, _, _ in stretch:
            if kind == 'build':  # Up over the build, peaking at its end, then straight back down.
                curve = np.where(clock <= end, _smooth((clock - start) / (end - start)),
                                 1.0 - _smooth((clock - end) / DIP_RAMP))
                swell += decibels * curve
                dark = np.maximum(dark, curve)
            else:  # Down by the dip's start, held, then eased back up.
                curve = np.where(clock < start, _smooth((clock - start + DIP_RAMP) / DIP_RAMP),
                                 np.where(clock <= end, 1.0, 1.0 - _smooth((clock - end) / DIP_RETURN)))
                lowest = np.minimum(lowest, decibels * curve)
                engaged = np.maximum(engaged, curve)
        swell *= 1.0 - engaged  # A dip wins: the swell gives way as the music goes down, so the dip is exact.
        piece = out[begin:finish].astype(np.float32)
        if dark.any():
            weight = dark.astype(np.float32)[:, None]
            darker = _dark(piece)
            if tension is not None:  # A quiet second bed under the build; the main bed never sinks for it.
                darker += (np.resize(tension, piece.shape) * np.float32(10 ** (-6 / 20))
                           * (1.0 - engaged).astype(np.float32)[:, None])
            piece = piece * (1 - weight) + darker * weight
        piece *= (10 ** ((swell + lowest) / 20)).astype(np.float32)[:, None]
        if swell.any():  # A swell over a loud passage is rounded off softly instead of clipping.
            knee = 0.85 * 32767
            over = np.abs(piece) > knee
            piece[over] = np.sign(piece[over]) * (knee + (32767 - knee) * np.tanh((np.abs(piece[over]) - knee)
                                                                                   / (32767 - knee)))
        out[begin:finish] = np.clip(piece, -32768, 32767).astype(np.int16)


def silent_spans(audio: np.ndarray, rate: int = MIX_RATE, *, threshold: float = SILENCE_DB,
                 longest: float = SILENCE_LONGEST) -> list[tuple[float, float]]:
    """Stretches of digital silence (quieter than threshold dBFS for longer than longest seconds) in int16 or
    float frames, as (start, end) seconds. A soundtrack built here has none."""
    audio = np.asarray(audio)
    scale = 32768.0 if audio.dtype == np.int16 else 1.0
    frame = max(1, rate // 20)
    count = len(audio) // frame
    if not count:
        return []
    quiet = []
    for begin in range(0, count, 1200):  # A minute at a time: twenty minutes at once needed over 2 GB.
        body = audio[begin * frame:min(count, begin + 1200) * frame].astype(np.float32) / scale
        power = np.mean(body.reshape(-1, frame, *(audio.shape[1:] or (1,))).astype(np.float64) ** 2, axis=(1, 2))
        quiet.extend(10 * np.log10(power + 1e-20) < threshold)
    spans, start = [], None
    for index, value in enumerate(list(quiet) + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if (index - start) * frame / rate > longest:
                spans.append((round(start * frame / rate, 3), round(index * frame / rate, 3)))
            start = None
    return spans


def effects_track(path: Path, duration: float, events: list[dict]) -> Path:
    """Every sound effect on one track. events: {'file': Path, 'time': seconds, 'gain': 0-1}, and optionally
    'skip' (seconds cut from the effect's head, faded in) and 'length' (seconds kept, faded out): fit_to_pauses
    trims an effect this way so it ends before the next word."""
    total = round(duration * MIX_RATE)
    out = np.zeros((total, 2), dtype=np.int16)  # 16-bit keeps twenty minutes of stereo at 230 MB.
    sounds: dict = {}
    for event in events:
        sound = sounds.get(event['file'])
        if sound is None:
            sound = sounds[event['file']] = read_stereo(event['file']).astype(np.float32)
        skip, keep = event.get('skip'), event.get('length')
        if skip or keep:
            sound = sound[round(float(skip or 0) * MIX_RATE):]
            if keep:
                sound = sound[:round(float(keep) * MIX_RATE)]
            sound = sound.copy()
            if skip:
                width = min(len(sound), round(EFFECT_FADE_IN * MIX_RATE))
                sound[:width] *= np.linspace(0.0, 1.0, width, dtype=np.float32)[:, None]
            if keep:
                width = min(len(sound), round(EFFECT_FADE_OUT * MIX_RATE))
                sound[len(sound) - width:] *= np.linspace(1.0, 0.0, width, dtype=np.float32)[:, None]
        begin = round(event['time'] * MIX_RATE)
        if begin < 0:
            sound, begin = sound[-begin:], 0
        length = min(len(sound), total - begin)
        if length > 0:
            mixed = out[begin:begin + length].astype(np.float32) + sound[:length] * event['gain']
            out[begin:begin + length] = np.clip(mixed, -32768, 32767).astype(np.int16)
    write_stereo(path, out)
    return path


# ----- when the voice speaks: cue changes and effects go in the pauses ---------------------------------------

def chapter_speech(narration: dict, offset: float = 0.0) -> list[tuple[float, float]]:
    """When one chapter's voice speaks, as (start, end) per sentence in video seconds. offset is where the
    chapter's voice starts in the video: the chapter's start plus its card."""
    return [(round(offset + float(line['start']), 3), round(offset + float(line['end']), 3))
            for line in narration.get('lines') or []]


def speech_pauses(speech, duration: float) -> list[tuple[float, float]]:
    """The pauses between sentences (and before the first and after the last), as (start, end) seconds."""
    spans = sorted((float(start), float(end)) for start, end in speech if end > start)
    merged: list[list[float]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    pauses, cursor = [], 0.0
    for start, end in merged:
        if start > cursor:
            pauses.append((cursor, start))
        cursor = max(cursor, end)
    if duration > cursor:
        pauses.append((cursor, float(duration)))
    return pauses


def sentence_break(speech, at: float, duration: float, *, within: float = CUE_SEARCH) -> float:
    """The middle of the pause between sentences nearest the moment at (the widest of equally near ones), or at
    itself when no pause lies within `within` seconds."""
    best = None
    for start, end in speech_pauses(speech, duration):
        distance = 0.0 if start <= at <= end else min(abs(at - start), abs(at - end))
        if distance <= within and (best is None or (distance, -(end - start)) < best[0]):
            best = ((distance, -(end - start)), (start + end) / 2)
    return round(best[1], 3) if best else float(at)


def cue_sections(starts: list[float], beds: list, speech=(), duration: float | None = None, *,
                 fade: float = CUE_FADE) -> list[tuple]:
    """Chapter beds (one per chapter start) as music_track sections. A bed that does not change plays on; a
    change of cue is timed so its cross-fade (fade seconds, 3-6) is centred on the pause between sentences
    nearest the chapter's start: the card's pause, usually. A chapter with no bed (None) keeps the one before."""
    fade = min(max(fade, CUE_FADE_RANGE[0]), CUE_FADE_RANGE[1])
    end = float(duration) if duration is not None else (max(starts) + 3600.0 if starts else 0.0)
    sections: list[tuple] = []
    for start, bed in zip(starts, beds):
        if bed is None or (sections and _bed_key(sections[-1][1]) == _bed_key(bed)):
            continue
        if not sections:
            sections.append((0.0, bed))
            continue
        centre = sentence_break(speech, float(start), end) if speech else float(start)
        begin = round(max(centre + fade / 2, sections[-1][0] + fade), 3)
        sections.append((begin, bed))
    return sections


def effect_name(event: dict) -> str:
    """An effect's category: its 'kind', else its file name's first part (boom_1.wav -> boom)."""
    return str(event.get('kind') or Path(str(event['file'])).stem.split('_')[0])


CUT_ACCENTS = ('boom', 'cluster', 'impact', 'static', 'pop', 'whoosh', 'ding')  # Effects that land on a moment.


def quiet_cuts(events: list[dict], cuts, within: float = 1.0) -> list[dict]:
    """events without the accents that would land on a cut to a real victim's photo (cuts: video seconds): no
    jump-scare sound within `within` seconds of such a shot's start. Air, swells and heartbeats are left."""
    cuts = [float(cut) for cut in cuts or ()]
    if not cuts:
        return list(events)
    return [event for event in events
            if effect_name(event) not in CUT_ACCENTS
            or all(abs(float(event.get('time') or 0.0) - cut) > within for cut in cuts)]


def fit_to_pauses(events: list[dict], speech, duration: float, *, gap: float = EFFECT_GAP,
                  shift: float = EFFECT_SHIFT, shortest: float = EFFECT_MIN, keep=AMBIENT) -> tuple[list, dict]:
    """Move every effect into the pauses between sentences, so none is ever heard over a word (owner rule 8).

    A swell or riser builds to its moment: its end stays where it lands (moved into the nearest pause when that
    is on a word) and its head is cut to start after the last word. Any other effect (boom, heartbeat, tone,
    whoosh, pop...) starts in a pause, moved up to `shift` seconds later to the next pause when it would start on
    a word, and is cut, faded out, before the next word. An effect left shorter than `shortest` is dropped.
    Room tone and wind (keep) are air under the words and stay as they are.

    Returns (events, {'moved': n, 'trimmed': n, 'dropped': [names]})."""
    pauses = speech_pauses(speech, duration)
    report = {'moved': 0, 'trimmed': 0, 'dropped': []}
    if not speech:
        return list(events), report
    fitted = []
    for event in events:
        name = effect_name(event)
        if name in keep:
            fitted.append(event)
            continue
        full = float(event.get('length') or max(0.0, sound_seconds(Path(event['file']), 1.0) - float(event.get('skip') or 0)))
        start, end = float(event['time']), float(event['time']) + full
        placed = None
        if name in LANDS_AT_END:
            room = [(a, b) for a, b in pauses if b - a >= 2 * gap + shortest]
            near = min(room, key=lambda pause: 0.0 if pause[0] + gap <= end <= pause[1] - gap
                       else min(abs(end - pause[0] - gap), abs(end - pause[1] + gap)), default=None)
            if near is not None:
                landing = min(max(end, near[0] + gap + shortest), near[1] - gap)
                if abs(landing - end) <= shift:
                    begin = max(landing - full, near[0] + gap)
                    if landing - begin >= shortest:
                        placed = {**event, 'time': round(begin, 3)}
                        cut = begin - (landing - full)
                        if cut > 1e-3:
                            placed['skip'] = round(float(event.get('skip') or 0) + cut, 3)
                            placed['length'] = round(landing - begin, 3)
                        report['moved'] += abs(landing - end) > 1e-3
        else:
            for a, b in pauses:
                begin = max(start, a + gap)
                if b - gap - begin < shortest or begin - start > shift:
                    continue
                placed = {**event, 'time': round(begin, 3)}
                report['moved'] += begin - start > 1e-3
                if begin + full > b - gap:
                    placed['length'] = round(b - gap - begin, 3)
                break
        if placed is None:
            report['dropped'].append(name)
            continue
        if 'length' in placed and placed['length'] < full - 1e-3:
            report['trimmed'] += 1
        fitted.append(placed)
    return sorted(fitted, key=lambda event: event['time']), report


def sound_design(chapter_starts: list[float], cards: list[float], changes: list[float], points: list[float],
                 effects: dict, accents=()) -> list[dict]:
    """The sound edits that keep attention: a riser into every chapter card with a hit as it lands, a soft
    whoosh when the topic changes inside a chapter, and a pop as each key point appears.

    accents are moments that must land, as (time, strength): a hit of that strength, with a whoosh into it
    when it is not the very start of the video. Without accents nothing changes."""
    def pick(category: str, index: int = 0):
        files = effects.get(category) or []
        return files[index % len(files)] if files else None

    events = []
    for at in cards:
        riser, impact, whoosh = pick('riser'), pick('impact'), pick('whoosh')
        if riser:
            events.append({'file': riser, 'time': at - RISER_LEAD, 'gain': EFFECT_GAINS['riser']})
        if impact:
            events.append({'file': impact, 'time': at, 'gain': EFFECT_GAINS['impact']})
        elif whoosh:
            events.append({'file': whoosh, 'time': at - 0.25, 'gain': EFFECT_GAINS['card_whoosh']})
    for at, strength in accents:
        if at >= 0.3 and pick('whoosh'):
            events.append({'file': pick('whoosh'), 'time': at - 0.3, 'gain': EFFECT_GAINS['accent_whoosh']})
        if pick('impact'):
            events.append({'file': pick('impact'), 'time': at, 'gain': strength})
    for number, at in enumerate(changes):
        if any(abs(at - accent) <= ACCENT_NEAR for accent, _ in accents):
            continue
        if pick('whoosh', number):
            events.append({'file': pick('whoosh', number), 'time': at - 0.3, 'gain': EFFECT_GAINS['whoosh']})
    for at in points:
        if pick('pop'):
            events.append({'file': pick('pop'), 'time': at, 'gain': EFFECT_GAINS['pop']})
    return sorted(events, key=lambda event: event['time'])


def sound_seconds(path: Path, default: float = 60.0) -> float:
    """A WAV file's length, from its header."""
    try:
        with wave.open(str(path), 'rb') as stream:
            return stream.getnframes() / stream.getframerate()
    except (OSError, EOFError, wave.Error):
        return default


def sound_design_fear(duration: float, cards: list[float], reveals: list[tuple[float, float]], effects: dict, *,
                      opening: bool = True, best: int | None = None, statics=(), beats=None, speech=None,
                      minutes: float | None = None) -> dict:
    """The fear sound edits. Quiet does the work: no whoosh, pop, riser or impact anywhere.

    reveals are the (first word, end of last word) times of each beat 'reveal' segment, in video seconds and in
    order; opening says the first one is the opening's wrong detail. best is the index in reveals of the best
    chapter's reveal (its build gets the video's one heartbeat). statics are moments a recording, call or radio
    is heard in the story.

    Returns {'events': effects_track events, 'ducks': windows where the same music dips to a low background,
    'builds': windows where it swells, dark, towards a reveal}; music_score (fear_music_track) applies the last
    two.
    - A soft swell peaks as each chapter card lands.
    - Every reveal: the music dips (DIP_DB, never silence: owner rule 8) from 1.5 s before its first word to
      0.8 s after its last, so the voice lands in near quiet over room tone; the bed swells for 10 s before.
    - A boom after the 2nd, 5th, 8th... reveal (a third of them at most); the opening's reveal gets only its
      dip and a swell 2 s later.
    - Room tone runs under the whole video, so there is never digital silence.

    beats (chill_moments: the plan's chill beats placed on the voice) switch to chill_design: each beat gets its
    build, dip, held shot, pause and low boom or tone, with the devices rotated, and a reveal that is not a beat
    gets only a light dip. The result then also has 'voice', 'holds' and 'beats' (see chill_design).
    speech (chapter_speech of every chapter) moves every effect into the pauses between sentences
    (fit_to_pauses); the result then also has 'fitted', the report.
    """
    def pick(category: str):
        files = effects.get(category) or []
        return files[0] if files else None

    def add(category: str, at: float) -> None:
        if pick(category) and at < duration:
            events.append({'file': pick(category), 'time': round(at, 3), 'gain': FEAR_EFFECT_GAINS[category]})

    events, ducks, builds = [], [], []
    tone = pick('roomtone')
    if tone:
        step = max(1.0, sound_seconds(tone))
        for number in range(math.ceil(duration / step)):
            add('roomtone', number * step)
    for at in cards:
        add('swell', at - SWELL_LEAD)
    extra = {}
    if beats:
        design = chill_design(duration, beats, effects, genre='fear', minutes=minutes, opening=opening)
        events += design['events']
        ducks += design['ducks']
        builds += design['builds']
        windows = [(beat['P'] - 3.0, beat['P'] + 1.0) for beat in design['beats']]
        for start, end in reveals:  # A reveal that is not a chill beat: a light dip, no build and no boom.
            if not any(low <= end <= high for low, high in windows):
                ducks.append((round(max(0.0, start - DUCK_BEFORE), 3), round(end + DUCK_AFTER, 3), DIP_RANGE[1]))
        extra = {key: design[key] for key in ('voice', 'holds', 'beats')}
    else:
        quiet_until = 0.0
        for number, (start, end) in enumerate(reveals, 1):
            duck = (round(max(0.0, start - DUCK_BEFORE), 3), round(end + DUCK_AFTER, 3))
            build = (round(max(quiet_until, start - BUILD_SECONDS), 3), duck[0])
            if build[1] - build[0] >= 2.0:  # A build squeezed between two reveals is no build.
                builds.append(build)
            ducks.append(duck)
            quiet_until = duck[1] + DUCK_RETURN
            if opening and number == 1:
                add('swell', end + OPENING_SWELL)
            elif number >= BOOM_FIRST and (number - BOOM_FIRST) % BOOM_EVERY == 0:
                add('boom', end + BOOM_DELAY)
        if best is not None and 0 <= best < len(reveals):
            add('heartbeat', max(0.0, reveals[best][0] - HEARTBEAT_LEAD))
    for at in statics:
        add('static', at)
    events = sorted(events, key=lambda event: event['time'])
    if speech:
        events, extra['fitted'] = fit_to_pauses(events, speech, duration)
    return {'events': events, 'ducks': sorted(ducks), 'builds': sorted(builds), **extra}


# ----- chill beats (fear) and wow beats (explainer) ------------------------------------------------------------

def beat_count(minutes: float) -> int:
    """How many major chill beats a video of this length carries: clamp(round(minutes / 3.2), 3, 6)."""
    return min(6, max(3, round(float(minutes) / 3.2)))


def chill_pause(segment: dict, beats=()) -> float | None:
    """The narration pause after a segment's last line when it holds a chill beat's payoff: 2.0 s for the
    strongest beat, 1.5 s for the others, 0.6 s after a micro beat (chill -1); None when it holds none."""
    number = segment.get('chill') if isinstance(segment, dict) else None
    if not isinstance(number, int) or isinstance(number, bool) or number == 0:
        return None
    if number < 0:
        return MICRO_PAUSE
    strongest = any(isinstance(beat, dict) and beat.get('n') == number and beat.get('strongest') for beat in beats)
    return CHILL_PAUSE_STRONGEST if strongest else CHILL_PAUSE


def chill_moments(segments: list[dict], narration: dict, owners: list[int], offset: float, beats=(), *,
                  end: float | None = None) -> list[dict]:
    """Where a chapter's chill (or wow) beats land in the video. A segment marked chill n > 0 ends on beat n's
    payoff line (its last sentence): P is the end of that line's last word. offset is where the chapter's voice
    starts in the video (its start plus its card); beats are the plan's chill_beats (or wow_beats), whose
    device, family and strongest mark are carried over. end (the video's end, given for a fear video's last
    chapter) drops a beat whose P falls in the last CHILL_END_GUARD seconds, where the music fades out.

    Returns [{'n', 'P', 'start' (the payoff line's first word), 'next' (the next sentence's first word, or None),
    'device', 'strongest', 'family', 'chapter'}] in video seconds."""
    planned = {beat.get('n'): beat for beat in beats if isinstance(beat, dict)}
    lines = narration.get('lines') or []
    last: dict[int, int] = {}
    for number, owner in enumerate(owners[:len(lines)]):
        last[owner] = number
    moments = []
    for index, segment in enumerate(segments):
        mark = segment.get('chill') if isinstance(segment, dict) else None
        if not isinstance(mark, int) or isinstance(mark, bool) or mark <= 0 or index not in last:
            continue
        line = last[index]
        info = planned.get(mark) or {}
        following = lines[line + 1]['start'] if line + 1 < len(lines) else None
        moments.append({'n': mark, 'P': round(offset + float(lines[line]['end']), 3),
                        'start': round(offset + float(lines[line]['start']), 3),
                        'next': None if following is None else round(offset + float(following), 3),
                        'device': info.get('device'), 'strongest': bool(info.get('strongest')),
                        'family': info.get('family', ''), 'chapter': info.get('chapter')})
    return moments if end is None else before_end(moments, end)


def before_end(moments: list[dict], end: float) -> list[dict]:
    """The chill moments outside the video's last CHILL_END_GUARD seconds (end: the video's end, in the same
    seconds as their P): the music fades out there and the viewer is leaving, so a beat there is dropped."""
    return [moment for moment in moments if float(moment['P']) <= float(end) - CHILL_END_GUARD]


def picture_holds(moments: list[dict], chapter_start: float, chapter_duration: float | None = None) -> list:
    """The chill beats' zero-cut windows (P-2 .. P+4) in one chapter's own seconds, for fear_scenes(holds_at=)."""
    before, after = CHILL_HOLD
    windows = []
    for moment in moments:
        start, end = moment['P'] - chapter_start - before, moment['P'] - chapter_start + after
        if chapter_duration is not None:
            end = min(end, chapter_duration)
        if end > max(0.0, start):
            windows.append((round(max(0.0, start), 3), round(end, 3)))
    return windows


def assign_devices(beats: list[dict], allowed=CHILL_DEVICES) -> list[str]:
    """One device per beat, in order: the plan's choice when it keeps the rules, else the next in DEVICE_ORDER
    that does. Rules: never the same device twice in a row, D1 at most 3 times, any other at most twice; the
    strongest beat prefers D1 (the deepest dip). With every device used up, the least used one that differs
    from the last is taken."""
    order = [device for device in DEVICE_ORDER if device in allowed] or list(allowed)
    used: dict[str, int] = {}
    chosen: list[str] = []
    for number, beat in enumerate(beats):
        last = chosen[-1] if chosen else None

        def fits(device: str) -> bool:
            return (device in allowed and device != last
                    and used.get(device, 0) < DEVICE_LIMITS.get(device, DEVICE_LIMIT))

        wish = beat.get('device')
        if beat.get('strongest') and fits('D1') and wish not in ('D2', 'D3', 'D4', 'D5'):
            wish = 'D1'
        if not (isinstance(wish, str) and fits(wish)):
            wish = next((order[(number + step) % len(order)] for step in range(len(order))
                         if fits(order[(number + step) % len(order)])), None)
        if wish is None:
            wish = min((device for device in order if device != last), key=lambda device: used.get(device, 0),
                       default=order[0])
        used[wish] = used.get(wish, 0) + 1
        chosen.append(wish)
    return chosen


def chill_design(duration: float, beats: list[dict], effects: dict | None = None, *, genre: str = 'fear',
                 minutes: float | None = None, opening: bool = False) -> dict:
    """The music, effects, voice and picture moves for the video's chill beats (fear) or wow beats (explainer),
    timed on each payoff P (chill_moments). Five parts make a major beat:
    - build, P-12 .. P-2: the same bed swells 4-6 dB and turns darker (D2: it peaks on P itself);
    - dip, from P-1.5 (D2: from P) to P+6: the SAME music, 15-18 dB down, deeper as the video goes on and
      deepest (-18) on the strongest beat, then eased back;
    - held shot, P-2 .. P+4: zero cuts, one picture with a slow push-in ('holds', for picture_holds);
    - pause: the narration stops after the payoff line (chill_pause: 1.5 s, 2.0 s on the strongest);
    - a low boom in that pause on the strongest beat and every third beat after the first (never the opening's),
      or with D4 a low cluster tone (a heartbeat on the strongest), or with D5 the wind under the build stops
      0.5 s before P. The payoff line is voiced close and dry ('voice': presence windows for assemble).
    Devices rotate (assign_devices). Beats are kept to beat_count(minutes) (the strongest always kept), and a
    beat closer than CHILL_MIN_GAP to the last full one gets only a light dip: crowded chills wear off.
    An explainer ('explainer' genre) gets only the dip or the swell to the line (WOW_DEVICES), no effects.

    Returns {'events', 'ducks': (start, end, dB), 'builds': (start, end, dB), 'voice': (start, end),
    'holds': (start, end), 'beats': the beats with 'device', 'depth', 'full', 'pause'}."""
    effects = effects or {}
    fear = genre == 'fear'
    beats = sorted((dict(beat) for beat in beats if isinstance(beat, dict) and beat.get('P') is not None
                    and not (fear and float(beat['P']) > duration - CHILL_END_GUARD)),  # Never in the fade-out.
                   key=lambda beat: float(beat['P']))
    peak = any(beat.get('strongest') for beat in beats)
    limit = (beat_count(minutes) if minutes else len(beats)) - peak  # One place is kept for the strongest.
    full_count, last_full = 0, None
    for beat in beats:
        beat['P'] = float(beat['P'])
        if beat.get('strongest'):
            beat['full'] = True
        else:
            crowded = last_full is not None and beat['P'] - last_full < CHILL_MIN_GAP
            beat['full'] = full_count < limit and not crowded
            full_count += beat['full']
        if beat['full']:
            last_full = beat['P']
    full = [beat for beat in beats if beat['full']]
    devices = assign_devices(full, CHILL_DEVICES if fear else WOW_DEVICES)
    strongest = next((number for number, beat in enumerate(full) if beat.get('strongest')), None)
    deep, light = DIP_RANGE
    events, ducks, builds, voice, holds = [], [], [], [], []

    def pick(category: str):
        files = effects.get(category) or []
        return files[0] if files else None

    def add(category: str, at: float, gain: float, **more) -> None:
        if pick(category) and 0 <= at < duration:
            events.append({'file': pick(category), 'time': round(at, 3), 'gain': gain, 'kind': category, **more})

    heartbeat_used, quiet_until = False, 0.0
    for number, beat in enumerate(full):
        device, point = devices[number], beat['P']
        is_strongest = number == strongest
        if is_strongest:
            depth = deep
        elif strongest is None or number < strongest:  # Early beats dip less; the dips deepen towards the peak.
            span = max(1, (strongest if strongest is not None else len(full)) - 1)
            depth = round(light + (deep + 1.0 - light) * min(1.0, number / span), 2)
        else:
            depth = round(light - 1.0, 2)
        if device == 'D3':
            depth = min(depth, deep + 1.0)  # A close, dry quote over a near-empty bed.
        if device == 'D5' and not pick('wind'):
            device = 'D1'  # No story sound to stop: the dip does the work.
        beat.update(device=device, depth=depth,
                    pause=CHILL_PAUSE_STRONGEST if is_strongest else CHILL_PAUSE)
        peak = point if device == 'D2' else point - CHILL_BUILD_END
        build_start = max(quiet_until, point - CHILL_BUILD)
        if peak - build_start >= 2.0:
            builds.append((round(build_start, 3), round(peak, 3), 6.0 if device == 'D2' else SWELL_DB))
        dip_start = point if device == 'D2' else point - CHILL_DIP_LEAD
        ducks.append((round(max(0.0, dip_start), 3), round(point + CHILL_RELEASE, 3), depth))
        quiet_until = point + CHILL_RELEASE + DIP_RETURN
        if not fear:
            continue
        holds.append((round(point - CHILL_HOLD[0], 3), round(point + CHILL_HOLD[1], 3)))
        if beat.get('start') is not None and float(beat['start']) < point:
            voice.append((round(float(beat['start']), 3), round(point, 3)))
        first_of_opening = opening and number == 0
        if device == 'D4':
            if is_strongest and not heartbeat_used and pick('heartbeat'):
                add('heartbeat', point + CHILL_TONE_DELAY, CHILL_GAINS['heartbeat'])
                heartbeat_used = True
            else:
                add('cluster', point + CHILL_TONE_DELAY, CHILL_GAINS['cluster'])
        elif not first_of_opening and (is_strongest or number % 3 == 1):
            add('boom', point + CHILL_BOOM_DELAY, CHILL_GAINS['boom_strongest' if is_strongest else 'boom'])
        if device == 'D5':  # The wind under the build stops just before the line lands: absence does the work.
            begin = max(build_start, point - CHILL_BUILD)
            add('wind', begin, CHILL_GAINS['wind'], length=round(point - CHILL_STOP - begin, 3))
    for beat in beats:  # Crowded beats: only a light dip.
        if not beat['full']:
            beat.update(device=None, depth=light, pause=CHILL_PAUSE)
            ducks.append((round(max(0.0, beat['P'] - CHILL_DIP_LEAD), 3), round(beat['P'] + 3.0, 3), light))
    return {'events': sorted(events, key=lambda event: event['time']), 'ducks': sorted(ducks),
            'builds': sorted(builds), 'voice': voice, 'holds': holds, 'beats': beats}


def assemble(*, work: Path, chapters: list[str], duration: float, narration: str, gain_db: float,
             music: Path | None, effects: Path | None = None, output: str = 'video.mp4',
             reencode: bool = False, genre: str = 'explainer', bed_lufs: float | None = None,
             master_db: float = 0.0, limit: float | None = None, voice_windows=(), speech=(),
             duck: str | None = None, fade_out: float = 3, fade_curve: str = '', audio_kbps: int = 192,
             bed_gap: float | None = None, _premix: bool = False):
    """Join the chapters and mix the soundtrack: voice, music ducked under it, and the effects track.

    music may be one bed (it is looped) or a full-length track from music_track. The chapters are joined
    without re-encoding, unless reencode is set (they were made by different encoders).
    gain_db brings the voice to VOICE_LUFS. In a fear video the bed is set 9 LU under that (bed_lufs is its
    loudness before ducking, from fear_music_track; without it the first two minutes of music are measured).
    Every mix ends in a true-peak limiter (true_peak_limiter: 4x oversampled, ceiling `limit`, TRUE_PEAK_LIMIT by
    default), so the true peak stays at or under -1 dBTP after AAC; master_db moves the whole mix before it
    (assemble_checked uses both for its one correction). voice_windows are payoff lines (chill_design's 'voice'):
    there the voice is close and dry, a touch of presence at 3 kHz and 1.5 dB lower.
    speech (fear only): the voice's (start, end) sentence times in video seconds; the bed is then ducked from them
    (speech_duck) instead of by a sidechain compressor. The explainer mix is unchanged.
    duck (fear only) is a volume filter to use instead of speech_duck(speech); fade_out, fade_curve (an afade curve) and
    audio_kbps are the edit style's (soundstyle.mix_options), and so is bed_gap (LU under the voice before ducking; BED_GAP
    without it: the style said 7.8 for a day and every mix went on at 9). Their defaults write the same command as before.
    (_premix is premix_loudness's: the same soundtrack, unlimited, only measured.)
    """
    fear = genre == 'fear'
    (work / 'chapters.txt').write_text(''.join(f"file '{Path(name).name}'\n" for name in chapters), encoding='utf-8')
    inputs = ['-f', 'concat', '-safe', '0', '-i', 'chapters.txt', '-i', narration]
    voice = (f'[1:a:0]{AUDIO_FORMAT},volume={gain_db:.2f}dB,{presence_filter(voice_windows)}'
             f'apad,atrim=duration={duration:.3f}')
    graph, labels, index = [], [], 2
    if music:
        inputs += ['-stream_loop', '-1', '-i', str(music)]
        bed_gain = MUSIC_GAIN * 10 ** ((-20 - BED_LOUDNESS) / 20)
        if fear:
            if bed_lufs is None:
                bed_lufs = bed_loudness([(0.0, Path(work) / music)], min(duration, 120.0))
            bed_gain = 10 ** ((VOICE_LUFS - (BED_GAP if bed_gap is None else bed_gap) - bed_lufs) / 20) if bed_lufs > -70 else 0.0
        bed = (f'[{index}:a:0]{AUDIO_FORMAT},atrim=duration={duration:.3f},asetpts=PTS-STARTPTS,volume={bed_gain:.4f},'
               f'afade=t=in:st=0:d={MUSIC_FADE_IN},afade=t=out:st={max(0.0, duration - fade_out):.3f}:d={fade_out:g}'
               + (f':curve={fade_curve}' if fade_curve else ''))
        duck = (duck or speech_duck(speech)) if fear else ''
        if duck:
            graph += [voice + '[voice]', f'{bed},{DUCK_BAND},asetnsamples=n={DUCK_FRAME},{duck}[ducked]']
        else:
            compressor = GENTLE_SIDECHAIN if fear else 'sidechaincompress=threshold=0.04:ratio=4:attack=15:release=400'
            graph += [voice + ',asplit=2[voice][key]', f'{bed}[bed]', f'[bed][key]{compressor}[ducked]']
        labels += ['[voice]', '[ducked]']
        index += 1
    else:
        graph.append(voice + '[voice]')
        labels.append('[voice]')
    if effects:
        inputs += ['-i', str(effects)]
        graph.append(f'[{index}:a:0]{AUDIO_FORMAT},apad,atrim=duration={duration:.3f}[fx]')
        labels.append('[fx]')
    master = f'volume={master_db:.2f}dB,' if abs(master_db) >= 0.005 else ''
    if _premix:
        graph.append(''.join(labels) + f'amix=inputs={len(labels)}:duration=first:normalize=0:dropout_transition=0,'
                     f'{master}atrim=duration={duration:.3f},ebur128=framelog=quiet[mixed]')
        done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-nostats', '-nostdin', *inputs, '-filter_complex',
                               ';'.join(graph), '-map', '[mixed]', '-f', 'null', '-'], cwd=work, capture_output=True,
                              text=True, encoding='utf-8', errors='replace', timeout=900,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        log = done.stderr or ''
        match = _SUMMARY['lufs'].search(log[log.rfind('Summary:'):] if 'Summary:' in log else '')
        if not match:
            raise RuntimeError(f'Could not measure the mix before its limiter: {log.strip()[-300:]}')
        return -70.0 if match.group(1) == '-inf' else float(match.group(1))
    graph.append(''.join(labels) + f'amix=inputs={len(labels)}:duration=first:normalize=0:dropout_transition=0,'
                 f'{master}{true_peak_limiter(limit)},atrim=duration={duration:.3f}[mixed]')
    run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *inputs,
         '-filter_complex', ';'.join(graph), '-map', '0:v:0', '-map', '[mixed]',
         *(['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p'] if reencode else ['-c:v', 'copy']),
         '-c:a', 'aac', '-b:a', f'{audio_kbps:d}k', '-ar', '48000', '-ac', '2', '-movflags', '+faststart',
         '-t', f'{duration:.3f}', output], cwd=work, timeout=1800)
    return work / output


def duck_spans(speech, join: float = DUCK_JOIN) -> list[tuple[float, float]]:
    """The voice's sentences as ducking spans: sorted, and joined where the gap between two is under join."""
    spans: list[list[float]] = []
    for start, end in sorted((float(start), float(end)) for start, end in speech or () if float(end) > float(start)):
        if spans and start - spans[-1][1] < join:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return [(round(start, 3), round(end, 3)) for start, end in spans]


def speech_duck(speech, *, depth: float = DUCK_DEPTH, down: float = DUCK_DOWN, up: float = DUCK_UP) -> str:
    """FFmpeg's volume filter that holds the bed depth dB lower while the voice speaks: it eases down over `down`
    seconds before each span (duck_spans) and back up over `up` seconds after it. The joined spans are at least
    DUCK_JOIN apart, more than down + up, so the ramps never overlap and the gain is steady inside a sentence and
    across short gaps. '' without speech, or when the expression would be too long for one command line."""
    spans = duck_spans(speech)
    if not spans:
        return ''
    terms = '+'.join(f'clip((t-{start:.3f})/{down:g}+1,0,1)*clip(({end:.3f}-t)/{up:g}+1,0,1)' for start, end in spans)
    expression = f"volume='pow(10,{-depth / 20:.4f}*({terms}))':eval=frame"
    return expression if len(expression) <= DUCK_MAX_CHARS else ''


def true_peak_limiter(limit: float | None = None, rate: int = MIX_RATE) -> str:
    """A real true-peak limiter (napoleon fix 8): the mix is limited at 4x its sample rate, where the peaks
    between samples are visible, then brought back. The ceiling (TRUE_PEAK_LIMIT, -1.5 dBFS) leaves room for
    the AAC encoder, so the upload measures at or under -1 dBTP."""
    ceiling = TRUE_PEAK_LIMIT if limit is None else max(0.0625, min(1.0, float(limit)))
    return (f'aresample={rate * OVERSAMPLE},alimiter=limit={ceiling:.4g}:level=false:latency=true,'
            f'aresample={rate}')


def presence_filter(windows) -> str:
    """The voice filters for payoff lines (close and dry): +1.5 dB at 3 kHz and 1.5 dB lower, only inside the
    windows. Empty (nothing changes) without windows."""
    spans = [(float(start), float(end)) for start, end in windows or () if float(end) > float(start)]
    if not spans:
        return ''
    when = '+'.join(f'between(t,{start:.3f},{end:.3f})' for start, end in spans)
    frequency, lift, drop = VOICE_PRESENCE
    return (f"equalizer=f={frequency:g}:t=q:w=1:g={lift:g}:enable='{when}',"
            f"volume={drop:g}dB:enable='{when}',")


_SUMMARY = {'lufs': re.compile(r'I:\s+(-?[\d.]+|-inf)\s+LUFS'), 'true_peak': re.compile(r'Peak:\s+(-?[\d.]+|-inf)\s+dBFS')}


def _ebur128(path: Path, chain: str, *, true_peak: bool) -> tuple[dict, str]:
    """FFmpeg's EBU R128 meter (ITU-R BS.1770, true peak at 4x) over a file's audio after chain."""
    meter = f"{chain}{',' if chain else ''}ebur128=framelog=quiet{':peak=true' if true_peak else ''}"
    done = subprocess.run([executable('ffmpeg'), '-hide_banner', '-nostats', '-nostdin', '-i', str(path), '-vn',
                           '-af', meter, '-f', 'null', '-'], capture_output=True, text=True, encoding='utf-8',
                          errors='replace', timeout=900, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    log = done.stderr or ''
    summary = log[log.rfind('Summary:'):] if 'Summary:' in log else ''
    found = {}
    for key, pattern in _SUMMARY.items():
        match = pattern.search(summary)
        if match:
            found[key] = -70.0 if match.group(1) == '-inf' else float(match.group(1))
    if 'lufs' not in found:
        raise RuntimeError(f'Could not measure the loudness of {Path(path).name}: {log.strip()[-300:]}')
    return found, log


def measure_mix(path: Path) -> dict:
    """The finished video's soundtrack as YouTube hears it, and through a phone: integrated loudness (LUFS),
    true peak (dBTP), the loudness through a 200 Hz high-pass (a phone speaker), and any digital silence longer
    than half a second. Two FFmpeg passes run side by side (about 7 s for 15 minutes)."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        full = pool.submit(_ebur128, path, f'silencedetect=n={SILENCE_DB:g}dB:d={SILENCE_LONGEST:g}', true_peak=True)
        phone = pool.submit(_ebur128, path, f'highpass=f={PHONE_HIGHPASS:g}:poles=2', true_peak=False)
        (measured, log), (heard, _) = full.result(), phone.result()
    starts = [float(value) for value in re.findall(r'silence_start:\s*(-?[\d.]+)', log)]
    ends = [float(value) for value in re.findall(r'silence_end:\s*(-?[\d.]+)', log)]
    silent = [(round(start, 3), round(ends[number], 3) if number < len(ends) else None)
              for number, start in enumerate(starts)]
    report = {'lufs': measured['lufs'], 'true_peak': measured.get('true_peak', 0.0), 'phone_lufs': heard['lufs'],
              'silent': silent}
    report['phone_drop'] = round(report['lufs'] - report['phone_lufs'], 2)
    report['ok'] = (abs(report['lufs'] - TARGET_LUFS) <= LUFS_TOLERANCE and report['true_peak'] <= MAX_TRUE_PEAK
                    and not silent)
    return report


def premix_loudness(**options) -> float:
    """The integrated loudness (LUFS) of assemble's soundtrack before its limiter, measured without encoding
    anything (one audio-only FFmpeg pass). A mix that is too hot is squashed by the limiter, so its finished
    loudness says little about how far to move it; this does. Takes assemble's arguments."""
    return assemble(**{**options, '_premix': True})


def assemble_checked(*, mix: dict | None = None, **options) -> dict:
    """assemble, then measure_mix; when the loudness is more than LUFS_TOLERANCE from -14 LUFS or the true peak
    is over -1 dBTP, the soundtrack is mixed again with the whole mix moved to -14 (by at most MASTER_RANGE dB)
    and the limiter's ceiling lowered by the overshoot. The first move is measured before the limiter
    (premix_loudness), since a mix far too hot is squashed by it; up to CORRECTIONS re-renders, each only while
    the file is still off target. A good mix is encoded once. Takes assemble's arguments.
    mix (youtuber/edit_run.Edit.mix) holds the edit style's 'duck', 'fade_out', 'fade_curve', 'audio_kbps' and 'bed_gap' for
    assemble, 'correct_over' (LU off target from which a mix is corrected) and 'step' (finished, premix) -> dB.

    Returns {'file', 'lufs', 'true_peak', 'phone_lufs', 'phone_drop', 'silent', 'ok', 'passes', 'master_db',
    'limit'}: the measured numbers of the file that was kept, for the run report."""
    mix = dict(mix or {})
    near, move = float(mix.get('correct_over') or LUFS_TOLERANCE), mix.get('step')
    options.update({key: mix[key] for key in ('duck', 'fade_out', 'fade_curve', 'audio_kbps', 'bed_gap') if mix.get(key)})
    path = assemble(**options)
    report = measure_mix(path)
    master, limit = float(options.get('master_db') or 0.0), float(options.get('limit') or TRUE_PEAK_LIMIT)
    passes = 1
    while passes <= CORRECTIONS and (abs(report['lufs'] - TARGET_LUFS) > near
                                     or report['true_peak'] > MAX_TRUE_PEAK):
        if abs(report['lufs'] - TARGET_LUFS) > near:
            step = TARGET_LUFS - report['lufs']
            if passes == 1:  # How loud the mix really is, before the limiter squashed it.
                premix = premix_loudness(**{**options, 'master_db': master})
                step = move(report['lufs'], premix) if move is not None else TARGET_LUFS - premix
            master = round(master + max(-MASTER_RANGE, min(MASTER_RANGE, step)), 2)
        if report['true_peak'] > MAX_TRUE_PEAK:
            limit = round(limit * 10 ** ((MAX_TRUE_PEAK - 0.3 - report['true_peak']) / 20), 4)
        path = assemble(**{**options, 'master_db': master, 'limit': limit})
        report = measure_mix(path)
        passes += 1
    return {'file': path, **report, 'passes': passes, 'master_db': master, 'limit': limit}


def phone_check(windows, *tracks, rate: int = MIX_RATE) -> list[dict]:
    """Can a phone play each moment? For each (start, end) window (a build, a tone), the level of the tracks
    added together (the music and effects WAVs, before the mix) with and without a 200 Hz high-pass, which is
    about all a phone speaker gives. A moment passes when it loses at most PHONE_DROP dB and stays above
    PHONE_FLOOR.

    Returns [{'start', 'end', 'full_db', 'phone_db', 'drop', 'ok'}]."""
    sources = [read_stereo(Path(track)) if not isinstance(track, np.ndarray) else track for track in tracks]
    rows = []
    for start, end in windows:
        begin, finish = max(0, round(float(start) * rate)), round(float(end) * rate)
        mixed = None
        for source in sources:
            piece = np.asarray(source[begin:min(finish, len(source))], dtype=np.float64)
            piece = piece / 32768 if np.asarray(source).dtype == np.int16 else piece
            if mixed is None:
                mixed = piece
            else:
                size = min(len(mixed), len(piece))
                mixed = mixed[:size] + piece[:size]
        if mixed is None or len(mixed) < rate // 10:
            continue
        spectrum = np.abs(np.fft.rfft(mixed, axis=0)) ** 2
        frequencies = np.fft.rfftfreq(len(mixed), 1 / rate)
        highpass = frequencies ** 4 / (frequencies ** 4 + PHONE_HIGHPASS ** 4)  # Second order, like the phone.
        full = float(spectrum.sum())
        heard = float((spectrum * highpass[:, None]).sum())
        scale = len(mixed) ** 2 * mixed.shape[1] / 2 if mixed.ndim > 1 else len(mixed) ** 2 / 2
        full_db = 10 * math.log10(full / scale + 1e-20)
        phone_db = 10 * math.log10(heard / scale + 1e-20)
        rows.append({'start': round(float(start), 3), 'end': round(float(end), 3), 'full_db': round(full_db, 2),
                     'phone_db': round(phone_db, 2), 'drop': round(full_db - phone_db, 2),
                     'ok': full_db - phone_db <= PHONE_DROP and phone_db > PHONE_FLOOR})
    return rows


def check_video(path: Path, duration: float) -> dict:
    """1920x1080 H.264 with AAC audio and the expected length (a full decode of 15 minutes would cost a minute)."""
    metadata = probe(path)
    video = next((s for s in metadata['streams'] if s.get('codec_type') == 'video'), None)
    audio = next((s for s in metadata['streams'] if s.get('codec_type') == 'audio'), None)
    if not video or (video.get('width'), video.get('height'), video.get('codec_name')) != (WIDTH, HEIGHT, 'h264'):
        raise RuntimeError('The long video is not 1920x1080 H.264.')
    if not audio or audio.get('codec_name') != 'aac':
        raise RuntimeError('The long video has no AAC audio.')
    actual = float(metadata['format']['duration'])
    if abs(actual - duration) > 0.3:
        raise RuntimeError(f'Unexpected long video length: {actual:.2f} s, wanted {duration:.2f} s.')
    return {'duration': round(actual, 3), 'width': WIDTH, 'height': HEIGHT, 'size_mb': round(path.stat().st_size / 2 ** 20, 1)}
