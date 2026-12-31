"""The sound of a skilled YouTuber's edit: hooks H5, H6, H12 and H13 of youtuber/EDIT_HOOKS.md.

- H5  pauses that follow the meaning of the lines (chapter_pauses), instead of three exact values;
- H6  music that can be heard, shallow slow ducking, dips that never sound like a dropout, checked through a phone;
- H12 the voice in a small room: light compression, de-essing only when needed, early reflections (process_voice);
- H13 sound from the pictures: wind in a storm, a fire in a camp (ambience_for, ambience_rows, add_ambience), softer
      booms, a short swell before a card, and caps on the accents (style_events).

`style` is the resolved edit style (EDIT_HOOKS.md H0: youtuber/edit_style.json merged for the genre). With style=None
every function gives back what it was given, or today's own result, so nothing changes. Everything is seeded: the same
run and the same words give the same sound. Free and local: numpy and the project's ffmpeg. The project's own files
are only imported, never changed; each docstring says where its function is called.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import wave
import zlib

import numpy as np

from caption_rules import PAUSE_MARK, caption_text

RATE = 48000
FPS = 30.0


def get(style: dict | None, dotted: str, default=None):
    """style['sound']['music']['duck_depth_db'] as get(style, 'sound.music.duck_depth_db')."""
    node = style
    for part in dotted.split('.'):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node


def _pair(style, dotted: str, default: tuple[float, float]) -> tuple[float, float]:
    value = get(style, dotted, default)
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError):
        return default
    return (low, high) if low <= high else (high, low)


def _rng(*key) -> random.Random:
    return random.Random('|'.join(str(part) for part in key))


def _db(power: float) -> float:
    return 10 * math.log10(max(float(power), 1e-20))


# ----- H5: pauses -----------------------------------------------------------------------------------------------

ELLIPSIS_END = re.compile(r'(?:\.{3,}|…+)["\'”’)]*$')
# The next sentence carries the same thought on: it points back at what was just said.
BACK_REFERENCE = frozenset('it he she they this that these those there his her their its which who'.split())
QUICK_STARTS = ('and', 'but', 'so')
QUICK_IN_A_ROW = 2  # Two sentences may follow quickly; a third in a row sounds like a machine gun.
THOUGHT_WORDS = 14  # Two sentences this short or shorter can be one thought.


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'’-]+", text or '')


def _question(line: str) -> bool:
    return line.rstrip('"\'”’) ').endswith('?')


def chapter_pauses(segments: list[dict], today: list[float], style: dict | None = None, *, seed: str = '',
                   beats=(), reveals: dict | list | None = None) -> list[float]:
    """The silence after each line of a chapter, by meaning (VO10). It REPLACES today's list, it adds nothing to it.

    segments: the chapter's segments ('lines', 'beat', 'chill'), in the order _chapter_lines walks them.
    today: the pauses _chapter_lines worked out, one per line (whatever their source: the fixed constants, or
    longform.fear_pause). A pause that is there for the story (after the cold open, after a reveal, before a card, after
    a burst of short lines in a build) is kept when it is longer than the range here, and varied by up to 15%.
    beats: the plan's chill beats. reveals: budget.treat_reveals' list (one row per beat, in the order of beats), or
    {beat number: row}: a row's 'pause' (None: the beat is played without one) then decides; without a row a payoff gets
    sound.pauses.after_payoff_s. The chapter's last pause always has room for the card's whole swell.

    A line that ends in '...' keeps at least voice.narrate's own hold, which takes the longer of the two, so that pause
    is never added twice either.

    Where the story has its [pause] mark the pause is voice.held_pause, the one voice.narrate makes there, whatever the
    meaning of the lines would ask for: under duck_join_s, so the music does not come up inside it."""
    if style is None:
        return list(today)
    lines = [(segment, line, position == len(segment['lines']) - 1)
             for segment in segments for position, line in enumerate(segment['lines'])]
    if len(lines) != len(today):
        raise ValueError('Give one pause per line.')
    ranges = {name: _pair(style, f'sound.pauses.{key}', default) for name, key, default in (
        ('thought', 'within_thought_s', (0.25, 0.45)), ('sentence', 'sentence_end_s', (0.45, 0.75)),
        ('segment', 'segment_end_s', (0.70, 1.00)), ('quick', 'fast_follow_s', (0.18, 0.30)),
        ('tension', 'tension_s', (0.55, 0.85)), ('ellipsis', 'before_reveal_ellipsis_s', (0.7, 1.2)),
        ('plain', 'after_payoff_s.plain', (1.1, 1.8)), ('strongest', 'after_payoff_s.strongest', (1.7, 2.6)),
        ('micro', 'after_payoff_s.micro', (0.4, 0.8)))}
    jitter = float(get(style, 'sound.pauses.jitter', 0.15))
    strongest = {beat.get('n') for beat in beats if isinstance(beat, dict) and beat.get('strongest')}
    if isinstance(reveals, (list, tuple)):
        reveals = {beat.get('n'): row for beat, row in zip((beat for beat in beats if isinstance(beat, dict)), reveals)}
    held = _held(lines)
    lines = [(segment, caption_text(line), last) for segment, line, last in lines]  # The mark is not one of the words.
    out, quick_run = [], 0
    for number, (segment, line, last) in enumerate(lines):
        rng = _rng('pause', seed, line)
        draw = lambda name: rng.uniform(*ranges[name])  # noqa: E731 - three letters used on every branch below
        planned = float(today[number])
        following = lines[number + 1] if number + 1 < len(lines) else None
        after = _words(following[1]) if following else []
        mark = segment.get('chill')
        mark = mark if last and isinstance(mark, int) and not isinstance(mark, bool) and mark != 0 else None
        heavy = segment.get('beat') in ('tension', 'reveal')
        # The next line is a payoff, or the last line of a reveal: nothing hurries it.
        payoff_next = bool(following and following[2] and ((following[0].get('chill') or 0) not in (0, None, False)
                                                           or following[0].get('beat') == 'reveal'))
        quick = False
        story = heavy and planned > ranges['tension'][1]  # A pause the story asked for: after a burst of short lines.
        if mark is not None and mark > 0:
            row = (reveals or {}).get(mark)
            if row is not None:
                pause = float(row['pause']) if row.get('pause') else draw('segment')
            else:
                pause = draw('strongest' if mark in strongest else 'plain')
            if following is None:  # Before a card the voice still leaves the card its room.
                pause = max(pause, planned)
        elif last:
            pause = max(draw('segment'), draw('micro') if mark is not None else 0.0)
            if planned > pause or following is None or segment.get('beat') == 'reveal':
                pause = max(pause, planned * rng.uniform(1.0, 1.0 + jitter))
        elif story:
            pause = planned * rng.uniform(1.0 - jitter / 3, 1.0 + jitter / 3)
        elif ELLIPSIS_END.search(line.rstrip()):
            pause = draw('ellipsis' if len(after) <= 6 else 'tension')
        elif heavy or payoff_next:
            pause = draw('tension')
        else:
            starts = after[0].lower() if after else ''
            quick = ((len(after) <= 5 or starts in QUICK_STARTS) and quick_run < QUICK_IN_A_ROW
                     and (not _question(line) or _question(following[1])))
            thought = (starts in BACK_REFERENCE and len(after) <= THOUGHT_WORDS and len(_words(line)) <= THOUGHT_WORDS
                       and not _question(line))
            pause = draw('quick' if quick else 'thought' if thought else 'sentence')
        if number in held:
            pause, quick = held[number], False
        if following is None:
            pause = max(pause, planned if number in held else 0.0, CARD_SWELL + 0.2)  # The swell and its 0.08 s of air on both sides.
        quick_run = quick_run + 1 if quick else 0
        out.append(round(pause, 3))
    return out


def _held(lines: list[tuple]) -> dict[int, float]:
    """{line number: the held silence after it} for the lines a [pause] comes after."""
    if not any(PAUSE_MARK.search(line) for _, line, _ in lines):
        return {}
    import voice  # noqa: PLC0415 - voice never imports this package
    cut = [voice.split_pauses(line) for _, line, _ in lines]
    out = {}
    for number, ((parts, _, trail), after) in enumerate(zip(cut, [*cut[1:], ([], False, False)])):
        if trail or after[1] or not parts:
            out[number] = voice.held_pause(parts[-1] if parts else '', after[0][0] if after[0] else '')
    return out


def inner_pause(today: float, line: str, mark: int = 0, style: dict | None = None) -> float:
    """The silence at the mark-th '...' or line break INSIDE a line (voice.ELLIPSIS_PAUSE, REVEAL_PAUSE, BREAK_PAUSE),
    moved by up to 15% from the line's own words. voice.segments, voice._word_pauses and the hold in voice.narrate must
    all ask with the same line and mark, or the captions drift from the voice."""
    if style is None or today <= 0:
        return today
    jitter = float(get(style, 'sound.pauses.jitter', 0.15))
    return round(today * _rng('inner', line, mark).uniform(1.0 - jitter, 1.0 + jitter), 3)


def voice_speed(today: float, style: dict | None = None) -> float:
    """Kokoro's speed: today's when it is inside sound.pauses.speed, else the nearest end of that range. An absolute
    speed, never a factor, so a voice already slowed (longform.FEAR_VOICE_SPEED is 0.89 now) is not slowed twice. Only
    fear is slowed: an explainer reads at 1.0, and its scripts are written for that many words a minute."""
    if style is None or get(style, 'parent', 'fear') != 'fear':
        return today
    low, high = _pair(style, 'sound.pauses.speed', (0.88, 0.90))
    return min(high, max(low, float(today)))


def pause_stats(pauses, step: float = 0.05) -> dict:
    """How even the pauses are. top3 is the share of the three commonest values (K31: at most 0.6), counted in steps of
    50 ms, because nobody hears 0.30 and 0.31 s as different pauses."""
    values = [float(value) for value in pauses if value > 0]
    if not values:
        return {'count': 0, 'top3': 0.0, 'mean': 0.0, 'low': 0.0, 'high': 0.0, 'spread': 0.0, 'under_0_35': 0}
    counts: dict[int, int] = {}
    for value in values:
        counts[round(value / step)] = counts.get(round(value / step), 0) + 1
    top = sum(sorted(counts.values(), reverse=True)[:3])
    return {'count': len(values), 'top3': round(top / len(values), 3), 'mean': round(float(np.mean(values)), 3),
            'low': round(min(values), 3), 'high': round(max(values), 3), 'spread': round(float(np.std(values)), 3),
            'under_0_35': sum(value < 0.35 for value in values)}


# ----- H6: music level, ducks and dips --------------------------------------------------------------------------

def mix_options(style: dict | None = None) -> dict:
    """The numbers longedit's sound functions need, by the argument names of EDIT_HOOKS.md. {} without a style, so
    f(**mix_options(None)['duck']) is written as f(**mix_options(style).get('duck', {}))."""
    if style is None:
        return {}
    music, master = 'sound.music.', 'sound.mastering.'
    depth, join = float(get(style, music + 'duck_depth_db', 4.0)), float(get(style, music + 'duck_join_s', 1.5))
    down, up = float(get(style, music + 'duck_down_s', 0.3)), float(get(style, music + 'duck_up_s', 1.0))
    deep, light = _pair(style, 'long.reveal.music_dip.depth_db', (-9.0, -6.0))
    return {
        'duck': {'depth': depth, 'down': down, 'up': up, 'join': max(join, down + up + 0.05)},
        'dip_range': (deep, light),
        'dip_db': min(light, max(deep, float(get(style, 'long.reveal.music_dip.depth_start_db', -8.0)))),
        'bed_gap': float(get(style, music + 'bed_gap_lu_before_duck', 9.0)),
        'tolerance': float(get(style, master + 'tolerance_lu', 1.0)),
        'correct_over': float(get(style, master + 'correct_once_over_lu', 0.5)),
        'fade_in': float(get(style, music + 'fade_in_s', 0.3)),
        'fade_out': float(get(style, music + 'fade_out_s', 4.0)),
        'fade_curve': str(get(style, music + 'fade_out_curve', 'qsin')),
        'audio_kbps': int(get(style, master + 'aac_kbps', 384)),
    }


def speech_duck(speech, style: dict | None = None) -> str:
    """longedit.speech_duck with the style's depth, ramps and join (4 dB, 0.3 s down, 1.0 s up): a duck nobody hears
    move. longedit's own filter without a style."""
    import longedit  # noqa: PLC0415 - longedit never imports this package
    if style is None:
        return longedit.speech_duck(speech)
    duck = mix_options(style)['duck']
    spans = longedit.duck_spans(speech, duck['join'])
    if not spans:
        return ''
    down, up = duck['down'], duck['up']
    terms = '+'.join(f'clip((t-{start:.3f})/{down:g}+1,0,1)*clip(({end:.3f}-t)/{up:g}+1,0,1)' for start, end in spans)
    expression = f"volume='pow(10,{-duck['depth'] / 20:.4f}*({terms}))':eval=frame"
    return expression if len(expression) <= longedit.DUCK_MAX_CHARS else ''


THIN_DIP, THIN_RELEASE = -4.0, 3.0  # dB and seconds after P: a light beat's "thinner music", no more than that.
BEAT_KINDS = ('boom', 'cluster', 'heartbeat', 'wind')  # What chill_design adds for one beat.


def treat_design(design: dict, rows: dict | None, style: dict | None = None, *, effects: dict | None = None, speech=(),
                 duration: float = 0.0) -> dict:
    """sound_design_fear's answer with each chill beat played as its treatment says (H17b, RV8). chill_design gives every
    beat its build, dip and hit; the picture and the pauses already follow budget.treat_reveals, so without this a beat
    that is meant to pass quietly would still get the whole machinery in the sound.

    rows: {beat number: treat_reveals row}. A full beat keeps its build, dip and close voice, and has a boom only when its
    row gives a 'boom_delay' (that long after P, moved into the pause). 'thin_music' is a small dip and nothing else; every
    other light beat gets no build, no dip and no hit. A beat without a row stays as it is, and so does everything that
    belongs to no beat (room tone, card swells, other reveals). Call it before quiet_cuts, style_dips and style_builds."""
    if style is None or not rows or not design.get('beats'):
        return design
    import longedit  # noqa: PLC0415
    events, ducks, builds = list(design['events']), list(design['ducks']), list(design['builds'])
    voice, beats, hits, treated = list(design.get('voice') or ()), [], [], []
    near = lambda a, b: abs(float(a) - float(b)) < 0.02  # noqa: E731
    for beat in design['beats']:
        row = rows.get(beat.get('n'))
        if row is None:
            beats.append(beat)
            continue
        point, full = float(beat['P']), row.get('treatment') == 'full'
        treated.append((point, full))
        beats.append({**beat, 'treatment': row.get('treatment'), 'elements': list(row.get('elements') or ())})
        if not full:
            mine = [duck for duck in ducks if near(duck[1], point + longedit.CHILL_RELEASE) or near(duck[1], point + 3.0)]
            ducks = [duck for duck in ducks if duck not in mine]
            if 'thin_music' in (row.get('elements') or ()):
                ducks.append((round(max(0.0, point - longedit.CHILL_DIP_LEAD), 3), round(point + THIN_RELEASE, 3), THIN_DIP))
            builds = [build for build in builds if not (near(build[1], point) or near(build[1], point - longedit.CHILL_BUILD_END))]
            voice = [span for span in voice if not near(span[1], point)]
        elif not beat.get('full'):
            # chill_design counts its own full beats, light ones too, so it may have found this one crowded: one light dip.
            ducks = [duck for duck in ducks if not near(duck[1], point + 3.0)]
            ducks.append((round(max(0.0, point - longedit.CHILL_DIP_LEAD), 3), round(point + longedit.CHILL_RELEASE, 3),
                          sum(longedit.DIP_RANGE) / 2))
            if point >= longedit.CHILL_BUILD_END + 2.0:
                builds.append((round(max(0.0, point - longedit.CHILL_BUILD), 3), round(point - longedit.CHILL_BUILD_END, 3),
                               longedit.SWELL_DB))
            if beat.get('start') is not None and float(beat['start']) < point:
                voice.append((round(float(beat['start']), 3), round(point, 3)))
        files = (effects or {}).get('boom') or []
        if full and row.get('boom_delay') is not None and files:
            gain = longedit.CHILL_GAINS['boom_strongest' if beat.get('strongest') else 'boom']
            hits.append({'file': files[0], 'time': round(point + float(row['boom_delay']), 3), 'gain': gain, 'kind': 'boom'})

    def stays(event: dict) -> bool:
        kind, at = _kind(event), float(event['time'])
        if kind not in BEAT_KINDS:
            return True
        for point, full in treated:
            if point - longedit.CHILL_BUILD - 0.1 <= at <= point + 0.1 and kind == 'wind':
                return full
            if point <= at <= point + 1.5 + longedit.EFFECT_SHIFT and kind != 'wind':
                return full and kind != 'boom'  # The booms are dealt by the rows, not by every third beat.
        return True

    events = [event for event in events if stays(event)]
    if hits and speech:
        hits, _ = longedit.fit_to_pauses(hits, speech, duration)
    return {**design, 'events': sorted(events + hits, key=lambda event: float(event['time'])), 'ducks': sorted(ducks),
            'builds': sorted(builds), 'voice': voice, 'beats': beats}


def style_dips(ducks, style: dict | None = None) -> list[tuple]:
    """The dips of sound_design_fear or chill_design ((start, end[, dB])) at the style's depth: today's -18..-15 dB
    becomes -9..-6 in the same order, so the strongest beat stays the deepest. Nothing else about them changes, and
    nothing in longedit has to: call it on design['ducks'] before music_score."""
    if style is None:
        return list(ducks)
    import longedit  # noqa: PLC0415
    options = mix_options(style)
    deep, light = options['dip_range']
    old_deep, old_light = longedit.DIP_RANGE
    rows = []
    for dip in ducks:
        if len(dip) < 3:
            depth = options['dip_db']
        elif float(dip[2]) > old_light + 0.01:  # Already a shallow dip: made by a styled design, kept.
            depth = float(dip[2])
        else:
            share = min(1.0, max(0.0, (float(dip[2]) - old_deep) / (old_light - old_deep)))
            depth = deep + (light - deep) * share
        rows.append((dip[0], dip[1], round(depth, 2)))
    return rows


def style_builds(builds, style: dict | None = None) -> list[tuple]:
    """The builds before a reveal ((start, end[, dB])), kept off the voice. Today's bed sits 19 LU down, so a swell of
    5-6 dB was harmless; with the style's bed (about 13 LU as heard) the same swell comes within 8 LU of the words. It may
    use only what is left above as_heard_gap_lu_min (10 LU): 3 dB. Call it beside style_dips, before music_score."""
    if style is None:
        return list(builds)
    options = mix_options(style)
    room = options['bed_gap'] + options['duck']['depth'] + float(get(style, 'sound.music.heard_below_design_lu', 0.0)) \
        - float(get(style, 'sound.music.as_heard_gap_lu_min', 10))
    most = max(1.0, min(room, float(get(style, 'long.reveal.build.swell_db', 5.0))))
    return [(build[0], build[1], round(min(most, float(build[2]) if len(build) > 2 else most), 2)) for build in builds]


RISE, RISE_LEAST = 35.0, 14.0   # Seconds a told story's music takes to rise towards a held moment; with less room than the second it stays level.
RISE_DB, RISE_DB_MOST = 2.5, 4.0   # A plain held moment and the strongest one.


def slow_rises(beats) -> list[tuple]:
    """A told story's builds: the same music comes up so slowly that nobody hears it move, over the half minute before a held
    moment, and is thin when the moment lands. No swell, riser or boom announces it (_reveals), but without this the music of
    the second Lady Be Good test stood at one level for nine minutes (loudness range 3.1)."""
    import longedit  # noqa: PLC0415
    rows, free = [], 0.0
    for beat in sorted((beat for beat in beats or () if beat.get('P') is not None), key=lambda beat: float(beat['P'])):
        point = float(beat['P'])
        start, end = max(free, point - RISE), point - longedit.CHILL_DIP_LEAD
        if end - start >= RISE_LEAST:
            rows.append((round(start, 3), round(end, 3), RISE_DB_MOST if beat.get('strongest') else RISE_DB))
        free = point + THIN_RELEASE + longedit.DIP_RETURN
    return rows


DIP_LEAST = -3.0  # dB: a dip raised by safe_dips is still a dip.


def safe_dips(music, dips, speech, style: dict | None = None, bed_lufs: float | None = None) -> list[tuple]:
    """The dips again, each no deeper than a phone can still play (K26, a hard gate: -46 dBFS in every pause).

    A dip of 6-9 dB is measured on the bed alone, but in a pause shorter than duck_join_s the duck stays on too: 13 dB
    in all, and a dark bed ('cold', the lulls of 'eerie') then falls to -45..-55 dBFS in mono through the high-pass. Call it
    after music_score with the track it wrote and its 'lufs'; when the result differs from dips, write the track again with
    it. Everything is worked out from the music file, so no mix has to be made first."""
    if style is None or not dips:
        return list(dips)
    import longedit  # noqa: PLC0415
    options, frames = mix_options(style), music if isinstance(music, np.ndarray) else _read_wav(music)[0]
    if bed_lufs is None:
        bed_lufs = longedit.loudness(frames[:120 * RATE], RATE)
    if bed_lufs <= -69:
        return list(dips)
    gain, duck = longedit.VOICE_LUFS - options['bed_gap'] - bed_lufs, options['duck']
    hz, spans = float(get(style, 'sound.music.phone.highpass_hz', 200)), longedit.duck_spans(speech, duck['join'])
    # 1.5 dB of margin: the cut at 2.5 kHz and the AAC encoder are not in this estimate.
    floor = float(get(style, 'sound.music.phone.pause_floor_dbfs', -46.0)) + 1.5
    said = longedit.duck_spans(speech, 0.5)
    pauses = [(before[1], after[0]) for before, after in zip(said, said[1:])]
    rows = []
    for dip in dips:
        start, end, depth = float(dip[0]), float(dip[1]), float(dip[2]) if len(dip) > 2 else options['dip_db']
        lack = 0.0
        for low, high in pauses:
            if high <= start - 0.4 or low >= end + 2.5:  # The dip's own ramps (longedit.DIP_RAMP, DIP_RETURN).
                continue
            head = max(0, round((low - 0.5) * RATE))
            piece = np.asarray(frames[head:round((high + 0.5) * RATE)], dtype=np.float64)
            if len(piece) < RATE // 2:
                continue
            t = (head + np.arange(len(piece))) / RATE
            held = sum(np.clip((t - a) / duck['down'] + 1, 0, 1) * np.clip((b - t) / duck['up'] + 1, 0, 1)
                       for a, b in spans if a - duck['down'] < t[-1] and b + duck['up'] > t[0])
            heard = highpass(piece.mean(axis=1), hz) * 10 ** ((gain - duck['depth'] * held) / 20)
            lack = max(lack, floor - level_db(heard, low + 0.08 - head / RATE, high - 0.08 - head / RATE))
        rows.append((dip[0], dip[1], round(max(depth, min(DIP_LEAST, depth + lack)), 2)) if lack > 0.05 else tuple(dip))
    return rows


def master_step(finished: float, premix: float, style: dict | None = None, target: float = -14.0) -> float:
    """How far to move the mix (dB) after the first pass. Without a style: today's step, target - premix.

    The limiter eats part of every lift. A mix whose premix already is over the target was squashed: it goes down by
    what the premix says. A quiet mix goes up by what is missing in the FINISHED file, plus the share the limiter took
    of the level it was given, because it takes that share of the new lift too. 0 inside correct_once_over_lu."""
    if style is None:
        return round(target - premix, 2)
    if abs(target - finished) <= mix_options(style)['correct_over']:
        return 0.0
    if premix > target + 0.5 and finished > target:
        return round(target - premix, 2)
    missing, lost = target - finished, max(0.0, premix - finished)
    return round(missing * (1.0 + min(0.6, 0.35 * lost)), 2)


def _read_wav(path) -> tuple[np.ndarray, int]:
    """A 16-bit WAV as float32 frames (n, channels) and its rate."""
    with wave.open(str(path), 'rb') as stream:
        if stream.getsampwidth() != 2:
            raise ValueError(f'{Path(path).name} must be a 16-bit WAV.')
        data = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2')
        return data.reshape(-1, stream.getnchannels()).astype(np.float32) / 32768, stream.getframerate()


def _write_wav(path, audio: np.ndarray, rate: int = RATE) -> Path:
    """Written beside its final name and moved there, so a half-written sound is never picked up."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = audio[:, None] if audio.ndim == 1 else audio
    handle, temp = tempfile.mkstemp(prefix='.sound-', suffix='.wav', dir=path.parent)
    os.close(handle)
    try:
        with wave.open(temp, 'wb') as stream:
            stream.setnchannels(audio.shape[1])
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes(np.round(np.clip(audio, -1.0, 32767 / 32768) * 32768).astype('<i2').tobytes())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return path


def _band_share(audio: np.ndarray, low: float, high: float, rate: int = RATE) -> float:
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    power = np.abs(np.fft.rfft(mono)) ** 2
    frequencies = np.fft.rfftfreq(len(mono), 1 / rate)
    return float(power[(frequencies >= low) & (frequencies < high)].sum() / max(float(power.sum()), 1e-20))


def phone_bed(bed, folder, style: dict | None = None):
    """The bed with enough of its energy at 200-1,500 Hz for a phone speaker (MU6: 35%), as a new WAV in folder; the bed
    itself when it already has it, when there is no style, or when it is not a 48 kHz WAV. A bank bed given as (path, loop
    point), as autopilot._music_beds makes them, comes back as a pair with the same loop point. Made once per folder.

    Works on whatever bed was chosen (made here, the owner's own, the music bank's), so no generator has to change and
    cold.wav and case_file.wav need no remaking. Half the change lifts the middle, half lowers the bass, at most 11 dB in
    all, and the loudness stays the same. The change is made on the whole loop at once, so it still loops."""
    if style is not None and isinstance(bed, tuple) and len(bed) == 2:
        made = phone_bed(bed[0], folder, style)
        return bed if made is bed[0] else (made, bed[1])
    if style is None or not isinstance(bed, (str, Path)) or Path(bed).suffix.lower() != '.wav':
        return bed
    import longedit  # noqa: PLC0415
    target = Path(folder) / f'{Path(bed).stem}-phone-{zlib.crc32(str(Path(bed).resolve()).encode()):08x}.wav'
    if target.is_file() and Path(bed).is_file() and target.stat().st_mtime >= Path(bed).stat().st_mtime:
        return target
    share = float(get(style, 'sound.music.phone.energy_share_200_1500hz_min', 0.35))
    try:
        audio, rate = _read_wav(bed)
    except (OSError, ValueError, wave.Error, EOFError):
        return bed
    if rate != RATE or len(audio) < RATE or len(audio) > 600 * RATE:
        return bed
    now = _band_share(audio, 200, 1500)
    if now >= share or now < 1e-4:
        return bed
    aim = min(0.9, share + 0.03)
    change = min(11.0, _db(aim / (1 - aim)) - _db(now / (1 - now)))
    frequencies = np.maximum(np.fft.rfftfreq(len(audio), 1 / RATE), 1.0)
    # 1 inside 200-1,500 Hz, 0 far outside, with soft edges (about a third of an octave).
    middle = 1 / (1 + (185 / frequencies) ** 8) / (1 + (frequencies / 1650) ** 8)
    low = 1 / (1 + (frequencies / 185) ** 8)
    spectrum = np.fft.rfft(audio, axis=0)
    level = longedit.loudness(audio[:120 * RATE], RATE)
    for _ in range(3):  # The soft edges take a little of the change: ask again for what is missing.
        curve = 10 ** ((change / 2 * middle - change / 2 * low) / 20)
        out = np.fft.irfft(spectrum * curve[:, None], len(audio), axis=0)
        got = _band_share(out, 200, 1500)
        if got >= share or change >= 11.0:
            break
        change = min(11.0, change + _db(aim / (1 - aim)) - _db(got / (1 - got)) + 0.3)
    out *= 10 ** ((level - longedit.loudness(out[:120 * RATE], RATE)) / 20)
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out *= 0.98 / peak
    return _write_wav(target, out)


def fresh_bed(mood: str, bed, run_id: str, folder, style: dict | None = None):
    """A new take of a bed this app makes, seeded by the run (MU10), so two uploads never share one. The bed itself
    without a style, for a bed that was not made here (the owner's own file, the music bank) or for a mood with chords."""
    if style is None or not get(style, 'sound.music.new_bed_seed_per_video', False) or not isinstance(bed, (str, Path)):
        return bed
    import sounds  # noqa: PLC0415
    path = Path(bed)
    if path.stem.split('-')[0] != mood or path.parent.name != 'music' or path.parent.parent.name != 'generated':
        return bed
    if mood not in sounds.FEAR_MOODS and mood not in sounds.TEXTURES:
        return bed
    number = zlib.crc32(f'{run_id}|{mood}'.encode())
    target = Path(folder) / f'{mood}-run-{number:08x}.wav'
    if target.is_file():
        return target
    if mood in sounds.FEAR_MOODS:
        audio = sounds.fear_bed(mood, 10 + number % 900)
    else:
        from longedit import BED_LOUDNESS, loudness  # noqa: PLC0415
        audio = sounds.TEXTURES[mood](64.0, np.random.default_rng(number))
        audio = audio * 10 ** ((BED_LOUDNESS - loudness(audio, RATE)) / 20)
        if float(np.max(np.abs(audio))) > 0.9:
            audio = np.tanh(audio * 1.1) / np.tanh(1.1)
    return _write_wav(target, audio)


# ----- measuring a mix ------------------------------------------------------------------------------------------

def _ffmpeg() -> str:
    from local_runtime import executable  # noqa: PLC0415
    return executable('ffmpeg')


def _quiet_window() -> int:
    return getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def decode(path, rate: int = RATE, channels: int = 2) -> np.ndarray:
    """Any file's sound as float32 frames (n, channels)."""
    done = subprocess.run([_ffmpeg(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-threads', '2', '-i', str(path),
                           '-vn', '-ar', str(rate), '-ac', str(channels), '-f', 'f32le', '-'], capture_output=True,
                          timeout=900, creationflags=_quiet_window())
    if done.returncode:
        raise RuntimeError(f'Could not read the sound of {Path(path).name}: {done.stderr.decode(errors="replace")[-300:]}')
    return np.frombuffer(done.stdout, dtype='<f4').reshape(-1, channels)


def highpass(audio: np.ndarray, hz: float, rate: int = RATE) -> np.ndarray:
    """What a phone speaker leaves: a second-order high-pass (levels only; it is not meant to be listened to)."""
    frequencies = np.fft.rfftfreq(len(audio), 1 / rate)
    response = frequencies ** 2 / np.sqrt(frequencies ** 4 + hz ** 4)
    shape = response if audio.ndim == 1 else response[:, None]
    return np.fft.irfft(np.fft.rfft(audio, axis=0) * shape, len(audio), axis=0)


def level_db(audio: np.ndarray, start: float, end: float, rate: int = RATE) -> float:
    piece = np.asarray(audio[max(0, round(start * rate)):max(0, round(end * rate))], dtype=np.float64)
    return round(_db(np.mean(piece ** 2)), 2) if len(piece) else -200.0


def pause_floor(source, speech, *, highpass_hz: float = 200.0, floor: float | None = None, style: dict | None = None,
                shortest: float = 0.5, edge: float = 0.08) -> list[dict]:
    """The level (dBFS) of the FINISHED sound in every pause of `shortest` seconds or more, through a phone's high-pass
    (K26). source: the video file, or stereo float frames at 48 kHz; both are heard in mono, (L + R) / 2, as a phone plays
    them (FFmpeg's own -ac 1 reads 3 dB too loud on float sound). edge leaves the words' own tails out.
    'ok' is False under the floor (the style's pause_floor_dbfs, -46): that pause sounds like a dropout."""
    if floor is None:
        floor = float(get(style, 'sound.music.phone.pause_floor_dbfs', -46.0))
    if isinstance(source, np.ndarray):
        audio, rate = source, RATE
    else:
        audio, rate = decode(source, 24000), 24000
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    heard = np.zeros_like(audio, dtype=np.float32)
    size, room = 60 * rate, rate  # A minute at a time, with a second of room: a long video needs little memory.
    for begin in range(0, len(audio), size):
        head = max(0, begin - room)
        piece = highpass(np.asarray(audio[head:begin + size + room], dtype=np.float64), highpass_hz, rate)
        heard[begin:begin + size] = piece[begin - head:begin - head + len(heard[begin:begin + size])]
    spans = sorted((float(a), float(b)) for a, b in speech if b > a)
    rows, cursor = [], None
    for start, end in spans + [(len(audio) / rate, None)]:
        if cursor is not None and start - cursor >= shortest:
            level = level_db(heard, cursor + edge, start - edge, rate)
            rows.append({'start': round(cursor, 3), 'end': round(start, 3), 'db': level, 'ok': level >= floor})
        if end is not None:
            cursor = end if cursor is None else max(cursor, end)
    return rows


def _in_spans(audio: np.ndarray, spans, rate: int) -> np.ndarray:
    parts = [audio[max(0, round(a * rate)):round(b * rate)] for a, b in spans]
    return np.concatenate(parts) if parts else audio[:0]


def heard_gap(voice: np.ndarray, bed: np.ndarray, speech, rate: int = RATE) -> float:
    """How far the music sits under the voice while it speaks, in LU, both measured over the same words (MU2, K25: 12-14,
    never under 10). voice and bed are the two stems as they go into the mix."""
    import longedit  # noqa: PLC0415
    return round(longedit.loudness(_in_spans(voice, speech, rate), rate)
                 - longedit.loudness(_in_spans(bed, speech, rate), rate), 2)


def k_levels(audio: np.ndarray, rate: int = RATE, window: float = 0.4, hop: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """(middle of each window in seconds, its loudness in LUFS): momentary with 0.4 s, short-term with 3 s."""
    import longedit  # noqa: PLC0415
    block, step = round(window * rate), round(hop * rate)
    audio = audio[:, None] if audio.ndim == 1 else audio
    if len(audio) < block:
        return np.zeros(0), np.zeros(0)
    weights = longedit.k_weighting(np.fft.rfftfreq(block, 1 / rate), rate)
    weights[1:-1 if block % 2 == 0 else None] *= 2
    total = 0.0
    for side in range(audio.shape[1]):
        frames = np.lib.stride_tricks.sliding_window_view(np.asarray(audio[:, side], dtype=np.float64), block)[::step]
        total = total + np.concatenate([(np.abs(np.fft.rfft(frames[at:at + 64], axis=1)) ** 2 @ weights) / block ** 2
                                        for at in range(0, len(frames), 64)])
    return (np.arange(len(total)) * step + block / 2) / rate, -0.691 + 10 * np.log10(total + 1e-12)


def loud_jumps(audio: np.ndarray, events, style: dict | None = None, rate: int = RATE) -> list[dict]:
    """The accents that would startle somebody on headphones (FX7): 'jump' is the loudest 0.4 s in the two seconds after
    the event starts over the 3 s before it, 'over' the same against the whole mix. audio: the finished mix."""
    import longedit  # noqa: PLC0415
    jump_max = float(get(style, 'sound.sfx.jump_over_previous_3s_lu_max', 8.0))
    over_max = float(get(style, 'sound.sfx.momentary_over_integrated_lu_max', 6.0))
    whole = longedit.loudness(audio, rate)
    rows = []
    for event in events:
        at = float(event['time'])
        before = audio[max(0, round((at - 3) * rate)):round(at * rate)]
        after = k_levels(audio[round(at * rate):round((at + 2) * rate)], rate)[1]
        if len(before) < rate or not len(after):
            continue
        jump = float(after.max()) - float(k_levels(before, rate, len(before) / rate, 1.0)[1][0])
        over = float(after.max()) - whole
        rows.append({'time': at, 'kind': _kind(event), 'jump': round(jump, 1), 'over': round(over, 1),
                     'ok': jump <= jump_max and over <= over_max})
    return rows


# ----- H12: a voice in a room -----------------------------------------------------------------------------------

def _bands(audio: np.ndarray, rate: int) -> dict:
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    mono = mono[:120 * rate]
    power = np.abs(np.fft.rfft(mono)) ** 2
    frequencies = np.fft.rfftfreq(len(mono), 1 / rate)
    level = lambda low, high: _db(power[(frequencies >= low) & (frequencies < high)].sum())  # noqa: E731
    return {'mud': level(200, 450), 'body': level(450, 1000), 'presence': level(2000, 5000), 'sibilance': level(5000, 9000)}


BOOMY = 3.0  # dB: 200-450 Hz this much over 450-1,000 Hz is a boomy voice.
DULL = 14.0  # dB: 2-5 kHz this far under 450-1,000 Hz is a dull voice.
SIBILANT = -2.0  # dB: 5-9 kHz louder than this under 2-5 kHz needs the de-esser.
CHAIN_LUFS = -20.0  # The voice is brought here before the compressor, whatever level the narration was written at.
ROOM_SPREAD = ((-1, 0.25), (0, 0.5), (1, 0.25))  # Each reflection is a little duller than the voice: walls soak up highs.


def voice_filters(style: dict | None, bands: dict | None = None, payoffs=(), lift: float = 0.0) -> str:
    """The ffmpeg part of the voice chain (everything but the room). '' without a style.

    voice.CLARITY already cuts 220-420 Hz by 2.5 dB and lifts 1.8-5.2 kHz by 5 dB in Kokoro's am_shadow, so the mud cut
    and the presence lift are added only when the voice itself measures boomy or dull: never the same correction twice."""
    if style is None:
        return ''
    voice, bands = 'sound.voice.', bands or {}
    parts = [f"highpass=f={float(get(style, voice + 'highpass_hz', 70)):g}:poles=2"]
    if abs(lift) >= 0.05:
        parts.append(f'volume={lift:.2f}dB')
    if bands and bands['mud'] - bands['body'] > BOOMY:
        parts.append(f"equalizer=f={get(style, voice + 'mud_cut.hz', 300):g}:t=q:w=1.2:g={get(style, voice + 'mud_cut.db', -2.0):g}")
    press = get(style, voice + 'compressor', {})
    parts.append(f"acompressor=threshold={press.get('threshold_db', -20):g}dB:ratio={press.get('ratio', 2.5):g}"
                 f":attack={press.get('attack_ms', 15):g}:release={press.get('release_ms', 120):g}:knee={press.get('knee_db', 6):g}")
    if not bands or bands['sibilance'] - bands['presence'] > SIBILANT:
        parts.append(f"deesser=i={get(style, voice + 'deesser.intensity', 0.4):g}:m=0.5:f=0.5")
    if bands and bands['body'] - bands['presence'] > DULL:
        skip = ''
        spans = [(float(a), float(b)) for a, b in payoffs or () if b > a]
        if spans and get(style, voice + 'presence.skip_on_payoff_lines', True):
            skip = ":enable='not(" + '+'.join(f'between(t,{a:.3f},{b:.3f})' for a, b in spans) + ")'"
        parts.append(f"equalizer=f={get(style, voice + 'presence.hz', 3500):g}:t=q:w=1:g={get(style, voice + 'presence.db', 1.5):g}{skip}")
    return ','.join(parts)


def add_room(audio: np.ndarray, rate: int, style: dict | None = None, payoffs=()) -> np.ndarray:
    """The voice with three early reflections (11, 19 and 29 ms, 20 dB down or more) and no tail: a small, constant room.
    The payoff lines stay dry and close (VO8). The length does not change."""
    if style is None:
        return audio
    room = get(style, 'sound.voice.room', {})
    delays, gains = room.get('early_reflections_ms', (11, 19, 29)), room.get('gains', (0.10, 0.07, 0.04))
    source = np.asarray(audio, dtype=np.float32)
    wet = np.zeros_like(source)
    for delay, gain in zip(delays, gains):
        for shift, share in ROOM_SPREAD:
            offset = max(1, round(delay / 1000 * rate) + shift)
            if offset < len(source):
                wet[offset:] += source[:-offset] * np.float32(gain * share)
    for start, end in payoffs or ():  # Faded, not switched, so the room does not click off.
        ramp = round(0.03 * rate)
        begin, finish = max(0, round(start * rate) - ramp), min(len(source), round(end * rate) + ramp)
        if finish <= begin or end <= start:
            continue
        gate = np.interp(np.arange(begin, finish), (start * rate - ramp, start * rate, end * rate, end * rate + ramp),
                         (1.0, 0.0, 0.0, 1.0)).astype(np.float32)
        wet[begin:finish] *= gate if wet.ndim == 1 else gate[:, None]
    return source + wet


def process_voice(source, target, style: dict | None = None, *, payoffs=()) -> dict | None:
    """Run the voice chain over narration.wav and write target (it may be the same file). None, and nothing written,
    without a style.

    Call it in _make_long after narration.wav is written and BEFORE its loudness is measured for the gain: compression
    changes the level, so the gain must be worked out afterwards (use the returned 'lufs'). The length stays the same to
    the sample, so nothing after it drifts. payoffs: the payoff lines' (start, end) seconds (chill_moments 'start', 'P').

    Returns {'lufs', 'lufs_before', 'samples', 'filters', 'crest_before', 'crest'}; crest is peak minus loudness."""
    if style is None:
        return None
    import longedit  # noqa: PLC0415
    audio, rate = _read_wav(source)
    if not len(audio):
        raise ValueError('There is no voice to process.')
    mono = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
    before = longedit.loudness(mono, rate)
    lift = CHAIN_LUFS - before if before > -60 else 0.0
    filters = voice_filters(style, _bands(mono, rate), payoffs, max(-12.0, min(12.0, lift)))
    done = subprocess.run([_ffmpeg(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-threads', '2', '-f', 'f32le',
                           '-ar', str(rate), '-ac', '1', '-i', '-', '-af', filters, '-ar', str(rate), '-ac', '1',
                           '-f', 'f32le', '-'], input=mono.astype('<f4').tobytes(), capture_output=True, timeout=900,
                          creationflags=_quiet_window())
    if done.returncode:
        raise RuntimeError(f'The voice chain failed: {done.stderr.decode(errors="replace")[-300:]}')
    out = np.frombuffer(done.stdout, dtype='<f4')
    out = np.pad(out, (0, max(0, len(mono) - len(out))))[:len(mono)]  # The same length, to the sample.
    out = add_room(out, rate, style, payoffs)
    peak_before, peak = float(np.max(np.abs(mono), initial=0.0)), float(np.max(np.abs(out), initial=0.0))
    level = longedit.loudness(out, rate)
    if peak > 0.89:  # The same ceiling voice.narrate writes at; 16-bit samples must not clip.
        out = out * (0.89 / peak)
        level = round(level + 20 * math.log10(0.89 / peak), 2)
        peak = 0.89
    _write_wav(target, out, rate)
    crest = lambda top, lufs: round(20 * math.log10(max(top, 1e-9)) - lufs, 1)  # noqa: E731
    return {'lufs': level, 'lufs_before': before, 'samples': len(out), 'filters': filters,
            'crest_before': crest(peak_before, before), 'crest': crest(peak, level)}


# ----- H13: sounds made here --------------------------------------------------------------------------------------

def _made(name: str, seconds: float, seed: int) -> np.ndarray:
    """One ambience loop, (n, 2) floats. All of it wraps round, so it repeats without a click."""
    import sounds  # noqa: PLC0415
    rng = np.random.default_rng(seed)
    count = round(seconds * RATE)
    t = np.arange(count) / RATE
    noise = lambda shape: np.stack([sounds.noise_loop(rng, count, shape) for _ in range(2)], axis=1)  # noqa: E731
    band = sounds.band

    def grains(per_second: float, low: float, high: float, length: tuple, gain: tuple, bus: np.ndarray) -> None:
        for _ in range(int(per_second * seconds)):
            size = max(24, int(rng.uniform(*length) * RATE))
            centre = rng.uniform(low, high)
            grain = (sounds.noise_loop(rng, size, band(centre, 0.7)) * np.exp(-np.arange(size) / size * 6)
                     * np.minimum(1.0, np.arange(size) / 12))
            sounds.add_looped(bus, sounds.stereo(grain, rng.uniform(-0.7, 0.7)), rng.uniform(0, seconds),
                              rng.uniform(*gain) ** 2)

    if name == 'wind':
        return sounds.wind(seconds, seed)
    if name == 'rain':
        slow = sounds.drift(rng, t, seconds, 0.09, 0.15)[:, None]
        out = (noise(band(3800, 1.1)) * 0.55 + noise(band(900, 0.9)) * 0.45) * slow
        grains(28, 1500, 5000, (0.004, 0.012), (0.5, 1.2), out)
        return out
    if name == 'fire':
        flicker = np.clip(1 + sum(np.sin(2 * np.pi * sounds.loop_hz(rate, seconds) * t + rng.uniform(0, 6.3)) * depth
                                  for rate, depth in ((0.6, 0.2), (1.7, 0.15), (4.3, 0.12))), 0.2, None)[:, None]
        out = noise(band(260, 0.9)) * 0.6 * flicker + noise(band(1800, 1.0)) * 0.12 * flicker
        grains(7, 900, 4500, (0.003, 0.018), (0.5, 1.5), out)
        return out
    if name == 'forest_night':  # Air in the branches and a creaking trunk. No insects: most of these nights are winter.
        gust = np.clip(0.6 + 0.4 * np.sin(2 * np.pi * sounds.loop_hz(0.08, seconds) * t + rng.uniform(0, 6.3)), 0.2, None)
        out = noise(band(520, 0.7)) * gust[:, None] * 0.7 + noise(band(2200, 0.7)) * gust[:, None] ** 2 * 0.18
        for at in np.arange(rng.uniform(1, 5), seconds, 9.0):
            size = int(0.7 * RATE)
            clock = np.arange(size) / RATE
            tone = np.sin(2 * np.pi * np.cumsum(rng.uniform(170, 260) * (1 + 0.12 * np.sin(2 * np.pi * 3 * clock))) / RATE)
            rasp = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 23 * clock))
            rasp = np.convolve(rasp, np.ones(400) / 400, mode='same')
            sounds.add_looped(out, sounds.stereo(tone * rasp * np.sin(np.pi * clock / 0.7) ** 2, rng.uniform(-0.6, 0.6)),
                              float(at), 0.25)
        return out
    if name == 'train':
        out = noise(band(170, 1.0)) * 0.55 + noise(band(700, 0.8)) * 0.2 * sounds.drift(rng, t, seconds, 0.4, 0.3)[:, None]
        joints = max(1, round(seconds / 1.5))
        for joint in range(joints):  # Two wheels over a rail joint, then the next two.
            for offset, gain in ((0.0, 1.0), (0.17, 0.8), (0.62, 0.7), (0.79, 0.55)):
                size = int(0.09 * RATE)
                knock = (sounds.noise_loop(rng, size, band(420, 0.8)) * np.exp(-np.arange(size) / RATE * 45)
                         * np.minimum(1.0, np.arange(size) / 240))
                sounds.add_looped(out, sounds.stereo(knock, -0.2 if offset < 0.5 else 0.2), joint * seconds / joints + offset,
                                  gain * 1.3)
        return out
    if name == 'sea':
        out = np.zeros((count, 2))
        for period, share in ((7.5, 1.0), (11.0, 0.7)):
            beats = max(1, round(seconds / period))
            phase = (t * beats / seconds + rng.uniform()) % 1.0
            wave_shape = np.where(phase < 0.35, phase / 0.35, np.exp(-(phase - 0.35) * 4.5)) ** 1.5
            wave_shape = np.maximum(wave_shape, 0.12)[:, None]
            out += (noise(band(500, 1.0)) * 0.7 + noise(band(2600, 1.0)) * 0.4 * wave_shape) * wave_shape * share
        return out
    if name == 'crowd':  # A murmur: sixteen mouths at their own pace, no words.
        out = np.zeros((count, 2))
        for _ in range(16):
            voice = sounds.noise_loop(rng, count, band(rng.uniform(280, 900), 0.35))
            pace = rng.uniform(2.5, 5.0)
            speak = np.clip(np.sin(2 * np.pi * sounds.loop_hz(pace, seconds) * t + rng.uniform(0, 6.3)) * 0.6 + 0.4, 0, None)
            turn = np.clip(np.sin(2 * np.pi * sounds.loop_hz(rng.uniform(0.1, 0.3), seconds) * t + rng.uniform(0, 6.3)) + 0.5, 0, 1)
            out += sounds.stereo(voice * speak * turn, rng.uniform(-0.9, 0.9))
        return out
    if name == 'clock':
        out = noise(band(400, 1.2)) * 0.015
        ticks = max(2, 2 * round(seconds / 2))
        for tick in range(ticks):
            size = int(0.03 * RATE)
            click = (sounds.noise_loop(rng, size, band(1500 if tick % 2 == 0 else 1150, 0.5)) * np.exp(-np.arange(size) / RATE * 160)
                     * np.minimum(1.0, np.arange(size) / 60))
            sounds.add_looped(out, sounds.stereo(click, 0.15), tick * seconds / ticks, 1.0 if tick % 2 == 0 else 0.75)
        return out
    if name == 'room':
        return noise(lambda f: 1 / np.sqrt(f) / np.sqrt(1 + (f / 900) ** 4) / np.sqrt(1 + (130 / f) ** 4))
    raise ValueError(f'No such ambience: {name}')


AMBIENCES = ('wind', 'rain', 'fire', 'forest_night', 'room', 'train', 'sea', 'crowd', 'clock')
REAL_ONLY = ('horses', 'traffic', 'plane', 'ship', 'jungle', 'stream', 'radio', 'steps', 'steps_snow', 'steps_leaves', 'steps_wood')  # No made version: heard only when the recording is there.
REAL_FOLDER = Path(__file__).resolve().parent.parent / 'assets' / 'sfx' / 'real'  # Real recordings (tools/sound_library_build.py).
LOOP_SECONDS = 32.0
FILE_LUFS = -30.0  # Every made ambience file is written at this loudness; the mix gain is worked out from it.


def roomtone(seconds: float = 60.0, seed: int = 29, style: dict | None = None) -> np.ndarray:
    """Room tone a phone can play (VO6): noise between 120 Hz and 6 kHz at -58 dBFS. sounds.roomtone without a style
    (that one is all below 250 Hz)."""
    import sounds  # noqa: PLC0415
    if style is None:
        return sounds.roomtone(seconds, seed)
    low, high = _pair(style, 'sound.voice.room_tone.band_hz', (120, 6000))
    level = float(get(style, 'sound.voice.room_tone.dbfs_rms', -58))
    rng, count = np.random.default_rng(seed), round(seconds * RATE)
    shape = lambda f: f ** -0.5 / np.sqrt(1 + (low / f) ** 6) / np.sqrt(1 + (f / high) ** 6)  # noqa: E731
    return sounds.ambience(np.stack([sounds.noise_loop(rng, count, shape) for _ in range(2)], axis=1), level)


def boom(seed: int = 17, style: dict | None = None) -> np.ndarray:
    """The hit after a reveal: it blooms over 40 ms instead of striking (FX7), and has a layer at 150-250 Hz that a phone
    speaker plays (FX8). seed also moves its pitch by up to 3%. sounds.boom without a style."""
    import sounds  # noqa: PLC0415
    if style is None:
        return sounds.boom(seed=seed)
    attack = float(get(style, 'sound.sfx.attack_ms_min', 40)) / 1000
    pitch = 1 + float(get(style, 'sound.sfx.pitch_vary_pct', 3)) / 100 * _rng('boom', seed).uniform(-1, 1)
    t = sounds.times(1.4)
    falling = lambda low, drop: np.sin(2 * np.pi * np.cumsum((low + drop * np.exp(-t * 3.5)) * pitch) / RATE)  # noqa: E731
    tone = falling(32, 25) * np.exp(-t * 2.8)
    heard = (falling(150, 60) + 0.5 * falling(196, 40)) * np.exp(-t * 4.0) * 0.7
    thud = sounds.noise_loop(np.random.default_rng(seed), len(t), sounds.band(190, 0.7)) * np.exp(-t * 7) * 0.3
    mono = np.tanh(1.2 * sounds.normalize(tone + heard + thud)) * np.sin(np.pi / 2 * np.minimum(1.0, t / attack)) ** 2
    return sounds.normalize(sounds.fade_ends(sounds.stereo(mono)))


def heartbeat(style: dict | None = None) -> np.ndarray:
    """Four slow heartbeats that swell in over 40 ms (FX7) and have a layer at 165 Hz for a phone (FX8): sounds.heartbeat
    strikes in 10 ms and loses 18 dB on a phone. sounds.heartbeat without a style."""
    import sounds  # noqa: PLC0415
    if style is None:
        return sounds.heartbeat()
    attack = float(get(style, 'sound.sfx.attack_ms_min', 40)) / 1000
    t = sounds.times(0.5)
    thump = ((np.sin(2 * np.pi * 55 * t) * np.exp(-t * 9) + 0.75 * np.sin(2 * np.pi * 165 * t) * np.exp(-t * 11))
             * np.sin(np.pi / 2 * np.minimum(1.0, t / attack)) ** 2 * np.minimum(1.0, (0.5 - t) / 0.05))
    out = np.zeros(round((3 * 0.95 + 0.28) * RATE) + len(thump))
    for beat in range(4):
        for later, gain in ((0.0, 1.0), (0.28, 0.7)):
            at = round((beat * 0.95 + later) * RATE)
            out[at:at + len(thump)] += thump * gain
    return sounds.normalize(sounds.fade_ends(sounds.stereo(out)))


def static(style: dict | None = None) -> np.ndarray:
    """sounds.static, coming in over 40 ms with a style."""
    import sounds  # noqa: PLC0415
    audio = sounds.static()
    if style is None:
        return audio
    ramp = round(float(get(style, 'sound.sfx.attack_ms_min', 40)) / 1000 * RATE)
    audio[:ramp] *= np.sin(np.linspace(0, math.pi / 2, ramp))[:, None] ** 2
    return audio


def paper(seed: int = 41) -> np.ndarray:
    """A sheet laid down: a soft slide and a settle, under a second."""
    import sounds  # noqa: PLC0415
    rng, t = np.random.default_rng(seed), sounds.times(0.75)
    slide = np.exp(-((t - 0.2) / 0.12) ** 2)
    settle = np.exp(-((t - 0.5) / 0.05) ** 2) * 0.6
    grit = np.interp(t, np.linspace(0, 0.75, 60), rng.uniform(0.35, 1.0, 60))
    sides = [sounds.noise_loop(rng, len(t), sounds.band(2300, 0.9)) * (slide + settle) * grit for _ in range(2)]
    return sounds.normalize(sounds.fade_ends(np.stack(sides, axis=1), 0.02, 0.08), 0.6)


def _cached(folder, name: str, make, lufs: float | None = None) -> Path:
    path = Path(folder) / f'{name}.wav'
    if not path.is_file():
        import longedit  # noqa: PLC0415
        audio = make()
        if lufs is not None:
            audio = audio * 10 ** ((lufs - longedit.loudness(audio, RATE)) / 20)
            top = float(np.max(np.abs(audio)))
            if top > 0.9:
                audio = np.tanh(audio / top * 1.5) / np.tanh(1.5) * 0.9
        _write_wav(path, audio)
    return path


def fear_effects(effects: dict, folder, style: dict | None = None, seed: str = '') -> dict:
    """effects_for(sounds, 'fear') with the styled boom, heartbeat, static and room tone in front, when they are the
    ones made here (the owner's own files stay first). sound_design_fear takes the first file of each category, so it needs no change."""
    if style is None:
        return effects
    out = {name: list(files) for name, files in effects.items()}
    ours = lambda files: not files or 'generated' in Path(files[0]).parts  # noqa: E731
    number = 1 + zlib.crc32(f'boom|{seed}'.encode()) % 6
    if ours(out.get('roomtone') or []):
        out['roomtone'] = [_cached(folder, 'roomtone_styled', lambda: roomtone(style=style))]
    for name, make in (('heartbeat', heartbeat), ('static', static)):
        if out.get(name) and ours(out[name]):
            out[name] = [_cached(folder, f'{name}_styled', lambda make=make: make(style))]
    if ours(out.get('boom') or []):
        out['boom'] = [_cached(folder, f'boom_styled_{number}', lambda: boom(number, style))]
    return out


# ----- H13: which sound a picture has ------------------------------------------------------------------------------

def _rx(*words: str) -> re.Pattern:
    return re.compile(r'\b(?:' + '|'.join(words) + r')\b', re.I)


# What must be SEEN for a sound (the picture's description). Tested in this order: the most particular sound wins.
SOUND_WORDS = (
    ('fire', _rx('camp ?fires?', 'bonfires?', 'fireplace', 'fires?', 'flames?', 'burning', 'hearth')),
    ('train', _rx('(?<!to )trains?', 'locomotives?', 'railway carriage', 'rail ?car')),
    ('horses', _rx('horse[- ]drawn', 'horses', 'horse and (?:cart|wagon|carriage|buggy)', '(?<!shopping )(?<!golf )carts', '(?<!station )wagons', '(?<!baby )carriages')),
    ('rain', _rx('rain', 'raining', 'rainy', 'rainstorm', 'downpour', 'drizzle', 'thunderstorms?')),
    ('wind', _rx('winds?', 'windy', 'windswept', 'storms?', 'stormy', 'blizzards?', 'snowstorms?', 'gales?', 'gusts?')),
    ('sea', _rx('sea', 'ocean', 'waves', 'surf', 'shoreline', 'breakers')),
    # The recording is of the 1930s: only for a street of about that time.
    ('traffic', re.compile(r'\b19[2-5]\d\b.*\b(?:traffic|(?:city|busy|downtown|main) streets?|old cars)\b', re.I)),
    ('crowd', _rx('crowds?', 'crowded', 'onlookers', 'spectators')),
    ('clock', _rx('(?<!o\')(?<!o’)clocks?', 'pendulum')),
)
# What must be SAID: the thing is there and doing something. A line that only names it ("A fire took the north wing in
# 1962", "the clock in the photo", "the storms were the official reason") puts no sound under another picture.
_STORM = '(?:storm|snowstorm|blizzard|gale|wind|gusts?)'
SAID_WORDS = (
    ('fire', _rx('(?:lit|built|started|made|around|beside|by) (?:a|the|their) (?:\\w+ )?(?:camp ?)?fire',
                 '(?:camp ?)?fire (?:was |is |still )*(?:burning|burned|burns|crackled|crackles|roared|roars|lit)',
                 'flames (?:rose|climbed|spread|licked)')),
    ('train', _rx('(?:by|aboard (?:a|the)|boarded (?:a|the)|on (?:a|the)) (?:\\w+ )?train',
                  'train (?:\\w+ )?(?:rolled|rolls|pulled|pulls|rattled|rattles|slowed|slows)')),
    ('rain', _rx('(?:in|through) (?:the |a )?(?:\\w+ )?(?:rain|downpour)', 'rain (?:fell|falls|was falling|hammered|poured|lashed)',
                 '(?:it was|it is|it\'s) raining', 'raining hard')),
    ('wind', _rx(f'(?:in|into|through|against) (?:a|the) (?:\\w+ )?{_STORM}', 'stormy', 'windswept',
                 f'{_STORM} (?:was |is |had )?(?:blew|blows|blowing|howl\\w*|raged|rages|raging|roared|roars|rose|tore|tears|'
                 'scoured|scours|screamed|battered|hit|closed in|picked up|coming|came down)',
                 f'(?:heard|hear) (?:only )?(?:the )?{_STORM}')),
    ('sea', _rx('at sea', '(?:sea|waves) (?:crash\\w*|broke|breaks?|roared|pounded|battered)')),
    ('crowd', _rx('crowds? (?:\\w+ )?(?:gathered|gathers|shouted|cheered|roared|waited|pushed)', 'cheering crowds?')),
    ('clock', _rx('clocks? (?:was |were )?(?:ticks?|ticked|ticking|struck|strikes)')),
)
_THING = '(?:wind|storm|snowstorm|blizzard|fires?|flames?|rain|crowds?|waves?|trains?)'
_WAS = "(?:had |has |was |were |is |did |does |never |not |hadn't |didn't |doesn't )"
# These words around a match mean something else, or that the sound is not there.
NOT_THAT = re.compile(
    rf"\b(?:no|not|without|never|neither|nor|isn't|wasn't|before|after|if|whether|instead of|shelter from) (?:\w+ ){{0,3}}?{_THING}\b"
    rf"|\b{_THING} {_WAS}*(?:gone out|died|burn(?:ed|t) out|passed|stopped|dropped|cleared|not|never)\b"
    rf"|\b{_THING} {_WAS}+(?:out|over|cold)\b"
    r"|\b(?:ceasefire|cease fire|opened fire|under fire|gun ?fire|fires? (?:brigade|department|station|engines?|truck|alarm|"
    r"escape|exit|service|chief|hydrant|damage)|fires (?:its|his|her|twice|shots?|a|the)|(?:dead|cold|old) (?:camp ?)?fire|"
    r"(?:remains|ashes|ash|embers|traces) (?:of|from) (?:\w+ ){0,3}(?:camp ?)?fires?|"
    r"burnt[- ]out|burning (?:question|issue|calories|fat|fuel|desire|need)|"
    r"trains? (?:of thought|stations?|tickets?|timetables?|tracks?)|"
    r"sea (?:level|of)|"
    r"(?:radio|sound|shock|heat|brain|light|gravity|gravitational|electromagnetic|seismic|shorter|longer|its|their) ?waves|"
    r"waves (?:of|goodbye)|(?:brain|heat|fire)storms?|"
    r"(?:second|solar|stellar|head|tail) winds?|winds? of change|wind(?:ing|s) (?:up|down|road|its way|it|them)|"
    r"(?:by|perfect|political|media|solar|geomagnetic) storms?|storms? of|"
    r"sand[- ]seas?|archive film|"   # The Great Sand Sea is a desert (waves were heard there), and a film's label is no room.
    r"o['’]clock|clock speed|(?:around|against) the clock|(?:body|biological|atomic|stopped|broken|dead) clocks?|"
    r"crowds? out|crowd ?(?:fund\w*|sourc\w*))\b", re.I)
FOREST, NIGHT = _rx('forests?', 'woods', 'pines?', 'taiga', 'trees'), _rx('night', 'midnight', 'dark', 'darkness', 'dusk', 'moonlit', 'moonlight')
INDOORS = _rx('room', 'bedroom', 'office(?! (?:tower|building|block))', 'corridor', 'hallway', 'kitchen', 'study', 'courtroom', 'ward', 'cellar',
              'basement', 'attic', 'library', 'archive', 'laboratory', 'indoors', 'interior', 'desk')
BARE_COLD = _rx('snowy', 'snow-covered', 'snowfield', 'mountain', 'mountains', 'ridge', 'summit', 'slope', 'tundra')
SILENT_KINDS = ('map', 'timeline', 'quote_card', 'theory_card', 'card', 'host', 'host_full', 'black_beat', 'end_bed')
PAGE_KINDS = ('document', 'page', 'newspaper', 'letter', 'scan')


def ambience_for(line: str, picture: str = '', kind: str = '', style: dict | None = None) -> tuple[str, bool] | None:
    """(ambience, strong) for one shot, or None: no match, no sound. What the picture shows comes first (SOUND_WORDS), then
    what the line says, in a fear story only and only when the line has the thing happening (SAID_WORDS) and is no question;
    a line never puts weather into an indoor picture. An explainer's lines are full of trains, clocks and storms that are
    figures of speech, so there only the picture counts. strong: the storm or fire is really there; False
    for a bare snowy slope or a quiet room, which get the same kind of air, fainter. kind is the shot's kind
    (document, map, host...): a page gets a sheet of paper, cards and the host get nothing."""
    if style is None or kind in SILENT_KINDS:
        return None
    allowed = tuple(get(style, 'sound.sfx.ambience.kinds', AMBIENCES + ('paper',)))
    if kind in PAGE_KINDS:
        return ('paper', True) if get(style, 'sound.sfx.document_paper.enabled', True) else None
    seen, said = NOT_THAT.sub(' ', picture or ''), NOT_THAT.sub(' ', line or '')
    inside = bool(INDOORS.search(seen))
    if get(style, 'parent', 'fear') != 'fear' or _question(line or ''):
        said = ''
    for text, table in ((seen, SOUND_WORDS), (said, SAID_WORDS)):
        for name, words in table:
            if name not in allowed or not words.search(text):
                continue
            if text is said and inside and name not in ('fire', 'clock', 'crowd'):
                continue
            return name, True
        if text is seen and 'forest_night' in allowed and FOREST.search(seen) and NIGHT.search(seen):
            return 'forest_night', False
    if inside:
        return ('room', False) if 'room' in allowed else None
    if 'wind' in allowed and len(set(match.lower() for match in BARE_COLD.findall(seen))) >= 2:
        return 'wind', False
    return None


AMBIENCE_JOIN = 2.5  # Shots with the same sound this close together share one stretch: a storm does not stop at a cut.
AMBIENCE_SHORTEST = 2.0  # Less than this is a blip, not a place.
AMBIENCE_SHARE = 0.4  # At most this share of the video; the faint ones go first.


def ambience_rows(shots: list[dict], style: dict | None = None, *, seed: str = '', quiet=(), duration: float | None = None
                  ) -> list[dict]:
    """The picture sounds of a video: [{'kind', 'start', 'end', 'fade_in', 'fade_out', 'under' (LU under the voice)}].

    shots, in video seconds: {'start', 'end', 'say' (the line), 'about' (what the picture shows: the stock tags, the
    painter's prompt or the archive title), 'kind'}. Each sound comes in 6-12 frames before its picture and leaves 6-15
    after it, so the ear is there first and the cut is not a switch. quiet: windows with none of it (a D5 beat's own
    wind and its planned stop, from P-12 to P+4). Paper is one soft sheet per document, at most six a video."""
    if style is None:
        return []
    base = 'sound.sfx.ambience.'
    leads, tails = _pair(style, base + 'leads_picture_frames', (6, 12)), _pair(style, base + 'tails_frames', (6, 15))
    fades, under = _pair(style, base + 'fade_s', (0.3, 0.6)), _pair(style, base + 'level_under_voice_lu', (15, 20))
    kinds = tuple(get(style, base + 'kinds', AMBIENCES))
    stretches: list[dict] = []
    papers, last_page = [], -1e9
    for shot in sorted(shots, key=lambda shot: float(shot['start'])):
        found = ambience_for(shot.get('say') or '', shot.get('about') or '', shot.get('kind') or '', style)
        start, end = float(shot['start']), float(shot['end'])
        if found is None or end <= start:
            continue
        name, strong = found
        if name == 'paper':
            if len(papers) < int(get(style, 'sound.sfx.document_paper.per_video_max', 6)) and start - last_page >= 20:
                papers.append({'kind': 'paper', 'start': round(max(0.0, start - 0.1), 3), 'end': round(start + 0.65, 3),
                               'fade_in': 0.02, 'fade_out': 0.05, 'under': under[0] + 1.0, 'strong': True})
                last_page = start
            continue
        # A storm at sea is wind and waves.
        storm = name == 'wind' and strong and 'sea' in kinds and dict(SOUND_WORDS)['sea'].search(NOT_THAT.sub(' ', shot.get('about') or ''))
        for name in (name, 'sea') if storm else (name,):
            same = next((row for row in reversed(stretches) if row['kind'] == name), None)
            if same is not None and start - same['end'] <= AMBIENCE_JOIN:
                same['end'], same['strong'] = max(same['end'], end), same['strong'] or strong
            else:
                stretches.append({'kind': name, 'start': start, 'end': end, 'strong': strong})
    rows = []
    for row in stretches:
        if row['end'] - row['start'] < AMBIENCE_SHORTEST:
            continue
        rng = _rng('ambience', seed, row['kind'], round(row['start'], 2))
        middle = (under[0] + under[1]) / 2
        rows.append({'kind': row['kind'], 'start': round(max(0.0, row['start'] - rng.uniform(*leads) / FPS), 3),
                     'end': round(row['end'] + rng.uniform(*tails) / FPS, 3), 'fade_in': round(rng.uniform(*fades), 2),
                     'fade_out': round(rng.uniform(*fades), 2), 'strong': row['strong'],
                     'under': round(rng.uniform(under[0] + 0.5, middle) if row['strong'] else rng.uniform(middle, under[1]), 1)})
    if duration:
        room = AMBIENCE_SHARE * duration - sum(row['end'] - row['start'] for row in rows if row['strong'])
        kept = [row for row in rows if row['strong']]
        for row in (row for row in rows if not row['strong']):
            if row['end'] - row['start'] <= room:
                kept.append(row)
                room -= row['end'] - row['start']
        rows = kept
    return sorted(out_of(rows + papers, quiet), key=lambda row: row['start'])


def out_of(rows: list[dict], quiet=()) -> list[dict]:
    """The rows without what falls into the windows that are to be quiet."""
    for low, high in quiet or ():
        split = []
        for row in rows:
            if row['end'] <= low or row['start'] >= high:
                split.append(row)
                continue
            if row['start'] < low - AMBIENCE_SHORTEST:
                split.append({**row, 'end': round(float(low), 3)})
            if row['end'] > high + AMBIENCE_SHORTEST:
                split.append({**row, 'start': round(float(high), 3)})
        rows = split
    return list(rows)


def real_sounds(seed: str = '', folder=REAL_FOLDER) -> dict[str, list[Path]]:
    """{kind: [files]}: the real recordings on this PC. Which one comes first depends on the seed: the same sea through one
    video, another one in the next. Without the folder it is empty, and the made sounds are used as before."""
    found: dict[str, list[Path]] = {}
    for path in sorted(Path(folder).glob('*-*.wav')):
        found.setdefault(path.stem.split('-', 1)[0], []).append(path)
    for kind, files in found.items():
        turn = zlib.crc32(f'{seed}|{kind}'.encode()) % len(files)
        found[kind] = files[turn:] + files[:turn]
    return found


def ambience_file(kind: str, folder, own=None) -> Path:
    """The loop for one kind: the owner's own file (own: {kind: [paths]}, 48 kHz 16-bit WAV) first, else made once."""
    files = (own or {}).get(kind) or []
    if files:
        return Path(files[0])
    if kind == 'paper':
        return _cached(folder, 'ambience_paper', paper)
    return _cached(folder, f'ambience_{kind}', lambda: _made(kind, LOOP_SECONDS, 101 + zlib.crc32(kind.encode()) % 97),
                   FILE_LUFS)


def add_ambience(path, duration: float, rows: list[dict], folder, style: dict | None = None, *, seed: str = '', own=None,
                 voice_lufs: float = -14.5) -> Path | None:
    """Mix the picture sounds into the effects file (effects_track's, or a new one at path), so assemble needs no new
    input. Call it AFTER effects_track: fit_to_pauses never sees these, so it cannot cut a wind at a pause.
    Returns the file, or None when there is nothing to add and no file. Each stretch starts at its own place in the
    loop, so two storms in one video are not the same storm."""
    path = Path(path)
    if style is None or not rows:
        return path if path.is_file() else None
    import longedit  # noqa: PLC0415
    total = round(duration * RATE)
    out = np.zeros((total, 2), dtype=np.int16)
    if path.is_file():
        old = longedit.read_stereo(path)
        out[:min(total, len(old))] = old[:total]
    loops: dict = {}
    for row in rows:
        kind = row['kind']
        if kind not in loops:
            file = ambience_file(kind, folder, own)
            loop = _read_wav(file)[0]
            loop = np.repeat(loop, 2, axis=1) if loop.shape[1] == 1 else loop[:, :2]
            # Paper is too short for a gated loudness: its level is that of its loudest 0.4 s.
            loops[kind] = (loop, float(k_levels(loop)[1].max()) if kind == 'paper' else longedit.loudness(loop, RATE))
        loop, level = loops[kind]
        begin, finish = max(0, round(row['start'] * RATE)), min(total, round(row['end'] * RATE))
        count = finish - begin
        if count < RATE // 10 or level <= -69:
            continue
        if kind == 'paper':
            piece = np.zeros((count, 2), dtype=np.float32)
            piece[:min(count, len(loop))] = loop[:count]
        else:
            head = zlib.crc32(f"{seed}|{kind}|{row['start']}".encode()) % len(loop)
            piece = loop[(head + np.arange(count)) % len(loop)].copy()
            # The level of this very stretch: a gust or a wave is up to 10 dB off the level of its whole loop.
            level = min(level + 8, max(level - 8, longedit.loudness(piece, RATE)))
        rise, fall = (max(1, min(count // 2, round(row[name] * RATE))) for name in ('fade_in', 'fade_out'))
        piece[:rise] *= np.sin(np.linspace(0, math.pi / 2, rise, dtype=np.float32))[:, None]
        piece[count - fall:] *= np.cos(np.linspace(0, math.pi / 2, fall, dtype=np.float32))[:, None]
        piece *= np.float32(32768 * 10 ** ((voice_lufs - row['under'] - level) / 20))
        out[begin:finish] = np.clip(out[begin:finish].astype(np.float32) + piece, -32768, 32767).astype(np.int16)
    longedit.write_stereo(path, out)
    return path


# ----- H13: the accents --------------------------------------------------------------------------------------------

AIR = ('roomtone', 'wind', 'ambience')  # Not accents.
CARD_SWELL = 0.6  # Seconds: it fits the pause before a card whole, instead of a 2 s swell cut down to it.
# Which accent goes first when there are too many: the strongest beat's hit is the last to go.
KEEP_ORDER = {'heartbeat': 1, 'cluster': 2, 'boom': 3, 'static': 4, 'cardswell': 5, 'swell': 6}
STRONG_BOOM = 0.45  # chill_design's gain for the strongest beat's boom is 0.5, for the others 0.32.


def _kind(event: dict) -> str:
    return str(event.get('kind') or Path(str(event['file'])).stem.split('_')[0])


def _vary(file, folder, number: int, percent: float) -> Path:
    """The same effect at a slightly different pitch, so a repeat is not a copy."""
    amount = percent / 100 * (1 if number % 2 else -1) * (1 if number < 3 else 0.5)
    source = Path(file)

    def make() -> np.ndarray:
        audio, _ = _read_wav(source)
        at = np.arange(0, len(audio) - 1, 1 + amount)
        return np.stack([np.interp(at, np.arange(len(audio)), audio[:, side]) for side in range(audio.shape[1])], axis=1)

    return _cached(folder, f'{source.stem}_v{number}_{zlib.crc32(str(source.resolve()).encode()):08x}', make)


def style_events(events: list[dict], duration: float, style: dict | None = None, *, cards=(), folder=None, quiet=(),
                 seed: str = '') -> tuple[list[dict], dict]:
    """The effects after the style's rules (FX3, FX6, FX9), for effects_track. Call it on design['events'] (already
    fitted to the pauses) and after quiet_cuts. Returns (events, report).

    - the 2 s swell before a chapter card, cut down by fit_to_pauses every time, becomes a whole 0.6 s one that ends where
      the old one ended;
    - a sample is not heard again within 60 s, and a repeat is a slightly different take (3% in pitch);
    - at most accents_per_min_max a minute, min_gap_s apart; the least important goes first, the strongest beat's boom last;
    - banned kinds go; nothing lands within a second of a real person's photo (quiet: those cuts, in video seconds)."""
    if style is None:
        return list(events), {}
    import sounds  # noqa: PLC0415
    folder = Path(folder) if folder else None
    base = 'sound.sfx.'
    banned = set(get(style, base + 'banned', ()))
    gap, again = float(get(style, base + 'min_gap_s', 4.0)), float(get(style, base + 'same_sample_min_gap_s', 60))
    most = max(1, round(float(get(style, base + 'accents_per_min_max', 1.2)) * duration / 60))
    calm = float(get(style, base + 'quiet_near_victim_photo_s', 1.0))
    air, accents, report = [], [], {'dropped': [], 'card_swells': 0, 'varied': 0}
    for event in events:
        name = _kind(event)
        if name in AIR:
            air.append(event)
            continue
        if name in banned:
            report['dropped'].append((name, 'banned'))
            continue
        event = dict(event, kind=name)
        if name == 'swell' and folder is not None:
            length = float(event.get('length') or 2.0 - float(event.get('skip') or 0))
            end = float(event['time']) + length
            if any(-1.6 <= end - float(card) <= 0.6 for card in cards):
                size = min(CARD_SWELL, length)
                event = {**{key: value for key, value in event.items() if key not in ('skip', 'length')},
                         'file': _cached(folder, 'cardswell_styled', lambda: sounds.swell(CARD_SWELL)), 'kind': 'cardswell',
                         'time': round(end - size, 3)}
                if size < CARD_SWELL - 1e-3:
                    event.update(skip=round(CARD_SWELL - size, 3), length=round(size, 3))
                report['card_swells'] += 1
        if any(abs(float(event['time']) - float(cut)) <= calm for cut in quiet or ()):
            report['dropped'].append((event['kind'], 'beside a real person'))
            continue
        accents.append(event)

    def rank(event: dict) -> tuple:
        strongest = event['kind'] == 'boom' and float(event.get('gain') or 0) >= STRONG_BOOM
        return (0 if strongest else KEEP_ORDER.get(event['kind'], 7), float(event['time']))

    kept: list[dict] = []
    for event in sorted(accents, key=rank):  # The important ones take their places first.
        at = float(event['time'])
        if len(kept) >= most:
            report['dropped'].append((event['kind'], 'over the cap'))
        elif any(abs(at - float(other['time'])) < gap for other in kept):
            report['dropped'].append((event['kind'], 'too close'))
        elif any(other['kind'] == event['kind'] and abs(at - float(other['time'])) < again for other in kept):
            report['dropped'].append((event['kind'], 'the same sound again'))
        else:
            kept.append(event)
    kept.sort(key=lambda event: float(event['time']))
    uses: dict = {}
    for event in kept:
        number = uses[str(event['file'])] = uses.get(str(event['file']), -1) + 1
        turn = (number + zlib.crc32(f'vary|{seed}'.encode())) % 4 if number else 0
        if number and folder is not None and turn:
            event['file'] = _vary(event['file'], folder, turn, float(get(style, base + 'pitch_vary_pct', 3)))
            report['varied'] += 1
    report['accents'] = len(kept)
    return sorted(air + kept, key=lambda event: float(event['time'])), report
