"""Edit a generated short: background scenes, captions, hook title, progress bar, voice, music and effects.

Everything is one FFmpeg run: scenes are cut on the 30 fps grid, the narration
is normalized to -14 LUFS (YouTube's playback level), the music is ducked under
the voice, and transitions get a whoosh. The result is checked like every clip:
1080x1920 H.264 with AAC audio, the expected length, and no decode errors.

The music is continuous (the owner's rule for every video, shorts included): one
bed plays from the first frame to the last, never fades to digital silence, and a
fear short's payoff line dips the same bed far down instead of stopping it. Sound
effects play only in the pauses between sentences, never over a word.

Real visuals first (the owner's rule for every video and genre): find_visuals picks, for
each line, a real archive photo or document (archive.py), else a real stock video that
passes the fit check, else an AI picture as fill. A picture is framed for 9:16 (a
landscape photo on a blurred fill of itself, a document whole and readable) and filmed
with a slow push; visual_shares says how the picture time is split, for run.json.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time

from encoding import encode_video
from footage import FPS, MIN_SCENE, PALETTES, FootageError, fallback_queries, gradient, snap, unfit
from genre import FEAR_MOODS, MOOD_FALLBACK
from local_runtime import executable
from render import ass_text, ass_time, caption_events, caption_groups, check_render

log = logging.getLogger('shortmaker')

WIDTH, HEIGHT = 1080, 1920
FONT = 'Segoe UI Black'
HOOK_SECONDS = (1.6, 2.8)
MUSIC_GAIN = 0.35  # Relative to a -20 LUFS bed.
# sounds.py beds all measure -18.2 LUFS (within 0.2 LU), so a fixed gain replaces a loudnorm pass:
# loudnorm works at 192 kHz and cost about 2 s per short.
BED_LOUDNESS = -18.2
EFFECT_GAIN = {'whoosh': 0.28, 'pop': 0.35, 'ding': 0.22, 'impact': 0.4, 'boom': 0.45, 'swell': 0.3}
MAX_EFFECTS = 12
# Fear shorts get the long videos' cool, desaturated grade (fear plan 5.3) without the vignette and grain, which
# cost edit time for a barely visible change at 1080x1920 (see build_command).
FEAR_GRADE = 'eq=saturation=0.72:contrast=1.08:brightness=-0.04,colorbalance=bs=0.06:bm=0.02'
SWELL_LEAD = 2.0  # sounds.py's swell is a 2 s reversed noise: it peaks as the last line starts.
AUDIO_FORMAT = 'aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo'
# Continuous music: the one bed plays from the first frame to the last. It rises from, and falls back to, a quiet
# but audible level (never from or to digital silence), and a fear short's payoff line, its chill beat, pulls the
# SAME bed down DIP_DB under its normal level and then eases it back up: a dip, never a cut or a track change.
MUSIC_IN, MUSIC_OUT = 0.4, 1.2  # Seconds of the opening rise and the closing fall.
MUSIC_EDGE_GAIN = 0.32          # About -10 dB under the bed's level, at the very first and last frame.
DIP_DB = -16.0                  # The chill dip: 15-18 dB under the bed's normal level, still audible.
DIP_RAMP = 1.0                  # The dip glides down under the line before the payoff, where the voice ducks the bed.
# Effects only in the pauses between sentences, never over a word: each moves into the nearest pause (at most
# EFFECT_SHIFT seconds from where it was meant to be, else it is left out), is cut to that pause with a short fade,
# and a pause holds one effect (the lowest EFFECT_RANK wins).
EFFECT_MIN = 0.08               # A shorter pause has no room for a sound.
EFFECT_SHIFT = 0.6
EFFECT_FADE = 0.06
EFFECT_RANK = {'boom': 0, 'impact': 0, 'ding': 0, 'swell': 1, 'whoosh': 2, 'pop': 3}
TAIL_EFFECTS = ('swell',)       # A swell peaks at its end: its last part plays, peaking as the next line starts.
# Real visuals first (owner rule 11). Pictures (real archive photos and documents, AI fill pictures) are framed
# on a canvas of twice the frame, so zoompan's whole-pixel steps are half a screen pixel and the push is smooth.
STILL_SUFFIXES = ('.jpg', '.jpeg', '.png', '.webp')
CANVAS = (2 * WIDTH, 2 * HEIGHT)
STILL_PUSH = 0.03               # A slow, linear push of 3 % over the scene (the archive wiring rule: 2-4 %).
STILL_PUSH_PERSON = 0.02        # A picture with people in it: slower, toward the middle, never into a face.
STILL_GRADE = 'eq=contrast=1.04:brightness=-0.03'  # A real photo keeps its colours: no tint, no horror grade.
PHOTO_CENTRE = 0.44             # A landscape photo sits a little above the middle: clear of the captions.
PHOTO_HEIGHT = 0.4              # A photo is enlarged (its sides cut) until it is this tall, as far as allowed:
PHOTO_OVERSCAN = 1.2            # a real photo by at most 20 %,
AI_OVERSCAN = 1.6               # an AI picture by 60 % (nothing in it must stay whole).
COVER_FROM = 0.9                # A picture this tall on the frame fills it instead.
FILL_BLUR, FILL_DARK, FILL_COLOUR = 6, 0.35, 0.6  # The fill behind a photo: the same photo, blurred and dark.
PAGE_TOP, PAGE_FOCUS = 0.25, 0.33  # A document sits high, and the push aims at its upper third (the heading).
VISUAL_KINDS = ('archive', 'stock', 'ai', 'filler', 'plain', 'unchecked')
AI_SHARE = 1 / 3                # The owner's target: AI pictures fill at most a third of the picture time.
# The archive may never hold a short up: this much network time, and never waited for longer than ARCHIVE_WAIT
# from the start of the search (it runs beside the stock search and the voice). The cache is used first.
ARCHIVE_SECONDS = 45.0
ARCHIVE_WAIT = 60.0
ARCHIVE_DOWNLOADS = 8
ARCHIVE_REQUESTS = 24
# The stock fit check (fit.py, as the long videos' mixer does it): previews of the first STOCK_CANDIDATES results
# must beat fit.FLOOR by THUMB_EXTRA, then the frames that will be shown must pass matcher.judge.
STOCK_CANDIDATES = 8
STOCK_TRIES = 2
THUMB_EXTRA = 2.0
# Things a stock library can film, named in a sentence (stock_queries), and the words for a season, the weather
# and the time of day.
SCENERY = frozenset('''snow forest mountain slope tent river train railway cabin hut lighthouse sea ocean waves road
    fog storm rain lake cave ravine cedar pine tree village church house farmhouse barn bridge castle ship boat
    harbor island cliff desert field moon stars sky fire campfire candle lantern footprints ski window door stairs
    corridor hallway attic cellar clock letter map compass radio telephone car truck plane tracks tunnel mine city
    street town hotel prison courtroom ruins tower wall gate garden beach shore ice glacier volcano night winter
    autumn dusk dawn sunset sunrise wind clouds lightning coins money desk office kitchen library books telescope
    rocket planet galaxy pyramid temple statue museum'''.split())
SCENERY_ALIASES = {'snowy': 'snow', 'woods': 'forest', 'forests': 'forest', 'mountains': 'mountain', 'trees': 'tree',
                   'mist': 'fog', 'foggy': 'fog', 'misty': 'fog', 'stormy': 'storm', 'skis': 'ski', 'skiing': 'ski',
                   'airplane': 'plane', 'aircraft': 'plane', 'ships': 'ship', 'boats': 'boat',
                   'rivers': 'river', 'trains': 'train', 'tents': 'tent', 'roads': 'road', 'houses': 'house',
                   'candles': 'candle', 'letters': 'letter', 'maps': 'map', 'cars': 'car', 'streets': 'street',
                   'midnight': 'night', 'evening': 'dusk', 'frozen': 'ice', 'icy': 'ice', 'rainy': 'rain',
                   'harbour': 'harbor', 'cliffs': 'cliff', 'caves': 'cave', 'lakes': 'lake', 'fields': 'field',
                   'windows': 'window', 'doors': 'door', 'footprint': 'footprints', 'planets': 'planet'}
SETTING_WORDS = frozenset(('night', 'winter', 'autumn', 'snow', 'fog', 'storm', 'rain', 'dusk', 'dawn', 'ice'))
# Capitalised words of a title that are not part of a name (proper_names).
NOT_NAMES = frozenset('''the a an in on of at and or who what why how when where that this these those it its he she they
    his her their was were is are true real unsolved mystery mysterious story case haunted ghost ghosts legend curse
    cursed lost last night day one two three four five six seven eight nine ten january february march april may
    june july august september october november december monday tuesday wednesday thursday friday saturday sunday
    after before inside into from with without never nobody nothing still just then there here'''.split())


def genre_of(mood: str, genre: str | None = None) -> str:
    """The short's genre as given; without one, a fear mood means a fear short (so a dread short never pops)."""
    if genre in ('explainer', 'fear'):
        return genre
    return 'fear' if mood in FEAR_MOODS else 'explainer'


def palette_mood(mood: str) -> str:
    """The gradient palette for a mood: a fear mood borrows its fallback until footage.py has its own."""
    return mood if mood in PALETTES else MOOD_FALLBACK.get(mood, mood)


def short_bed(beds: dict, mood: str, key: str = ''):
    """music_for(), and when the mood has no bed at all, any bed: a short is never left without music."""
    found = music_for(beds or {}, mood, key)
    if found is not None:
        return found
    for name in sorted(beds or {}, key=str):
        found = music_for(beds, str(name).split('-')[0] if re.fullmatch(r'.+-\d+', str(name)) else name, key)
        if found is not None:
            return found
    return None


def music_for(beds: dict, mood: str, key: str = ''):
    """The bed for a mood from sounds.ensure_pack()['music'], or None.

    A fear mood uses its own bed, or one of its seeded variants ('dread-1'...) picked by key (the title) so
    uploads do not share one bed; until sounds.py has them it falls back through genre.MOOD_FALLBACK.
    """
    pick = sum(map(ord, key or ''))  # Stable across runs, unlike hash().
    for name in (mood, MOOD_FALLBACK.get(mood)):
        if not name:
            continue
        found = beds.get(name)
        if isinstance(found, (list, tuple)):
            variants = list(found)
        else:
            variant = re.compile(rf'{re.escape(name)}-\d+')
            variants = [beds[other] for other in sorted(beds) if variant.fullmatch(str(other))]
        if variants:
            return variants[pick % len(variants)]
        if found:
            return found
    return None


def write_captions(path: Path, words: list[dict], hook: str, hook_end: float, *, centered: bool,
                   calm: bool = False) -> int:
    """Word-highlighted captions (the clips' colorful style) plus the hook in a yellow box at the top.

    calm (fear shorts) fades the hook in without the bounce.
    """
    # Over plain gradients the captions are the picture: bigger and centred. Over footage: lower, a little smaller.
    margin, scale = (820, 120) if centered else (560, 108)
    header = f'''[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{FONT},82,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,{scale},{scale},0,0,1,7,3,2,60,60,{margin},1
Style: Hook,{FONT},70,&H00111111,&H00111111,&H0000D7FF,&H0000D7FF,-1,0,0,0,100,100,0,0,3,22,0,8,90,90,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    cues = caption_groups([{**word, 'section': word.get('line')} for word in words], 0, 10 ** 6)
    events, offset = [], 0
    if hook.strip():
        pop_in = r'{\fad(90,220)\t(0,150,\fscx106\fscy106)\t(150,300,\fscx100\fscy100)}'
        if calm:
            pop_in = r'{\fad(260,320)}'  # A slow fade: a bounce reads as playful in a fear short.
        events.append(f'Dialogue: 1,{ass_time(0)},{ass_time(hook_end)},Hook,hook,0,0,0,,{pop_in}{ass_text(hook.upper())}')
    for index, cue in enumerate(cues):
        for start, end, text in caption_events(cue, 'colorful', offset):
            events.append(f'Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,g{index},0,0,0,,{text}')
        offset += cue.get('word_count', 0)
    path.write_text(header + '\n'.join(events) + '\n', encoding='utf-8')
    return len(cues)


def plan_effects(scenes: list[dict], lines: list[dict], effects: dict, mood: str,
                 genre: str | None = None) -> list[dict]:
    """Restrained accents: a pop as the hook appears, a whoosh on each cut, one hit on the payoff line."""
    def pick(category: str, index: int = 0):
        files = effects.get(category) or []
        return str(files[index % len(files)]) if files else None

    if genre_of(mood, genre) == 'fear':
        return fear_effects(lines, pick)
    planned = [{'category': 'pop', 'time': 0.05, 'file': pick('pop')}]
    for index, scene in enumerate(scenes[1:]):
        planned.append({'category': 'whoosh', 'time': max(0.0, scene['start'] - 0.3), 'file': pick('whoosh', index)})
    if len(lines) > 2:
        category = 'impact' if mood in ('dramatic', 'mysterious') else 'ding'
        planned.append({'category': category, 'time': lines[-1]['start'], 'file': pick(category)})
    return [event for event in planned if event['file']][:MAX_EFFECTS]


def fear_effects(lines: list[dict], pick) -> list[dict]:
    """Fear (plan 6.3): no pop on the hook, no whoosh on cuts, no ding at the end.

    The story carries itself; only the last line, the twist or the open mystery, gets a soft swell into it and
    one low hit (sounds.py's boom, else the impact). With the voice's real line times the swell sits in the pause
    before the payoff line and the hit in the pause after it, so neither covers a word (see fit_effects).
    """
    if len(lines) <= 2:
        return []
    hit = 'boom' if pick('boom') else 'impact'
    if all('end' in line for line in lines[-2:]):
        swell, end = lines[-2]['end'], lines[-1]['end']
    else:  # No line ends: the times the hit and swell are meant for (fit_effects needs the ends).
        end = lines[-1]['start']
        swell = round(max(0.0, end - SWELL_LEAD), 3)
    planned = [{'category': 'swell', 'time': swell, 'file': pick('swell')},
               {'category': hit, 'time': end, 'file': pick(hit)}]
    return [event for event in planned if event['file']]


def pauses_of(lines: list[dict], duration: float) -> list[tuple[float, float]]:
    """The stretches with no voice, long enough for a sound: before the first line, between lines, after the last.
    Empty when the line times are unknown (no 'end'): then nothing may be placed."""
    if not lines or any('start' not in line or 'end' not in line for line in lines):
        return []
    edges = [0.0] + [edge for line in lines for edge in (float(line['start']), float(line['end']))] + [float(duration)]
    # Rounded inwards to the millisecond, so a pause never reaches into a word or past the end.
    found = [(math.ceil(round(start * 1000, 6)) / 1000, math.floor(round(end * 1000, 6)) / 1000)
             for start, end in zip(edges[::2], edges[1::2])]
    return [(start, end) for start, end in found if end - start >= EFFECT_MIN]


def fit_effects(events: list[dict], lines: list[dict], duration: float) -> list[dict]:
    """Effects moved into pauses so none plays over a word (the owner's rule: never interrupt the narration).

    Each effect goes to the pause it was meant for, or the nearest one within EFFECT_SHIFT seconds; it starts
    there and is cut to the pause's length ('length'), and a swell plays its peaking end ('tail'). One effect per
    pause: a hit before a swell before a whoosh before a pop. Effects with no pause near them are left out."""
    pauses, taken, fitted = pauses_of(lines, duration), set(), []
    order = sorted(events, key=lambda event: (EFFECT_RANK.get(event['category'], 9), event['time']))
    for event in order:
        def distance(pause):
            start, end = pause
            return 0.0 if start <= event['time'] <= end else min(abs(event['time'] - start), abs(event['time'] - end))
        free = sorted((pause for pause in pauses if pause not in taken and distance(pause) <= EFFECT_SHIFT),
                      key=lambda pause: (distance(pause), pause[0]))
        if not free:
            continue
        start, end = free[0]
        taken.add(free[0])
        fitted.append({**event, 'time': start, 'length': round(end - start, 3),
                       **({'tail': True} if event['category'] in TAIL_EFFECTS else {})})
    return sorted(fitted, key=lambda event: event['time'])[:MAX_EFFECTS]


def music_envelope(lines: list[dict], duration: float, genre: str) -> list[tuple[float, float]]:
    """The bed's gain over time, as (second, gain) corners joined by straight lines.

    It rises over MUSIC_IN from MUSIC_EDGE_GAIN to full and falls back to it over the last MUSIC_OUT seconds, so
    the music is heard from the first frame to the last. A fear short's last line (its chill beat) dips the bed
    DIP_DB down, gliding there under the line before; after the payoff it eases back up until the end."""
    duration = float(duration)
    rise = min(MUSIC_IN, duration / 4)
    points = [(0.0, MUSIC_EDGE_GAIN), (rise, 1.0)]
    last = lines[-1] if lines else {}
    if genre == 'fear' and len(lines) > 2 and 'start' in last and 'end' in last and last['start'] > rise:
        dip, low = float(last['start']), 10 ** (DIP_DB / 20)
        points += [(max(rise, dip - DIP_RAMP), 1.0), (dip, low), (max(dip, min(float(last['end']), duration)), low)]
    else:
        points.append((max(rise, duration - MUSIC_OUT), 1.0))
    points.append((max(points[-1][0], duration), MUSIC_EDGE_GAIN))
    return [(round(time, 3), round(gain, 4)) for time, gain in points]


def envelope_expression(points: list[tuple[float, float]]) -> str:
    """An FFmpeg volume expression (of t) that follows the corners in points."""
    expression = f'{points[-1][1]:.4f}'
    for (start, low), (end, high) in reversed(list(zip(points, points[1:]))):
        if end <= start:
            continue
        expression = (f'if(lt(t,{end:.3f}),{low:.4f}+({high - low:.4f})*(t-{start:.3f})/{end - start:.3f},'
                      f'{expression})')
    return expression


def scene_input(index: int, scene: dict, clip: dict | None, mood: str,
                genre: str | None = None) -> tuple[list[str], str]:
    """FFmpeg input options and the filter that turns them into one 1080x1920, 30 fps scene."""
    seconds = scene['duration']
    tail = f'trim=duration={seconds:.4f},setpts=PTS-STARTPTS,format=yuv420p[s{index}]'
    if clip is None:
        return (['-f', 'lavfi', '-i', gradient(index, palette_mood(mood), seconds)],
                f'[{index}:v:0]scale={WIDTH}:{HEIGHT}:flags=bicubic,setsar=1,fps={FPS},{tail}')
    if is_still(clip):
        return still_input(index, scene, clip, mood, genre)
    need, length = seconds + 0.3, float(clip.get('duration') or 0)
    offset = clip_offset(length, need)
    # Pexels' duration is rounded and can be longer than the file: always loop, so a scene is never short.
    options = ['-stream_loop', '-1', '-ss', f'{offset:.3f}', '-t', f'{need:.3f}', '-i', clip['file']]
    # A slightly darker, punchier grade keeps white captions readable on any footage.
    grade = FEAR_GRADE if genre_of(mood, genre) == 'fear' else 'eq=saturation=1.1:contrast=1.04:brightness=-0.04'
    return options, (f'[{index}:v:0]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=bicubic,'
                     f'crop={WIDTH}:{HEIGHT},setsar=1,fps={FPS},{grade},{tail}')


def build_command(scenes: list[dict], clips: list, narration: dict, *, music: Path | None,
                  events: list[dict], mood: str, genre: str | None = None) -> tuple[list[str], list[str], float]:
    """FFmpeg inputs, the filter graphs (video, then audio) and the exact duration.

    Video and audio are separate graphs because FFmpeg runs each graph on its own
    thread: together in one graph they took 14.4 s for a 37 s short, apart 8.0 s.
    music must be a bed from sounds.py (see BED_LOUDNESS).
    """
    duration = snap(narration['duration'])
    inputs, graph = [], []
    for index, (scene, clip) in enumerate(zip(scenes, clips)):
        options, chain = scene_input(index, scene, clip, mood, genre)
        inputs += options
        graph.append(chain)
    count = len(scenes)
    # No vignette: at 1080x1920 it doubled the edit time (measured), for a barely visible change.
    graph.append(''.join(f'[s{i}]' for i in range(count)) + f'concat=n={count}:v=1:a=0,ass=captions.ass[captioned]')
    graph.append(f'color=c=0xFFD400:s={WIDTH}x10:r={FPS}:d={duration:.3f}[bar]')
    graph.append(f"[captioned][bar]overlay=x='-w+W*t/{duration:.3f}':y=H-h:eval=frame:shortest=1,format=yuv420p[outv]")
    video, graph = ';'.join(graph), []
    voice_index = count
    inputs += ['-i', narration['file']]
    voice = (f'[{voice_index}:a:0]{AUDIO_FORMAT},loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,'
             f'apad,atrim=duration={duration:.3f}')
    labels, next_index = [], voice_index + 1
    if music:
        inputs += ['-stream_loop', '-1', '-i', str(music)]
        bed_gain = MUSIC_GAIN * 10 ** ((-20 - BED_LOUDNESS) / 20)
        # One bed, looped, from the first frame to the last: its envelope never reaches silence (music_envelope).
        envelope = envelope_expression(music_envelope(narration['lines'], duration, genre_of(mood, genre)))
        graph += [voice + ',asplit=2[voice][key]',
                  f'[{next_index}:a:0]{AUDIO_FORMAT},'
                  f'atrim=duration={duration:.3f},asetpts=PTS-STARTPTS,volume={bed_gain:.4f},'
                  f"volume='{envelope}':eval=frame[bed]",
                  '[bed][key]sidechaincompress=threshold=0.04:ratio=4:attack=15:release=350[ducked]']
        labels += ['[voice]', '[ducked]']
        next_index += 1
    else:
        graph.append(voice + '[voice]')
        labels.append('[voice]')
    for event in events:
        inputs += ['-i', event['file']]
        label = f'[fx{next_index}]'
        delay = round(event['time'] * 1000)
        graph.append(f'[{next_index}:a:0]{AUDIO_FORMAT},{effect_cut(event)}'
                     f'volume={EFFECT_GAIN.get(event["category"], 0.25)},adelay={delay}:all=1{label}')
        labels.append(label)
        next_index += 1
    graph.append(''.join(labels) + f'amix=inputs={len(labels)}:duration=first:normalize=0:dropout_transition=0,'
                 f'alimiter=limit=0.891:level=false,atrim=duration={duration:.3f}[mixed]')  # -1 dBFS: room for AAC
    return inputs, [video, ';'.join(graph)], duration


def effect_cut(event: dict) -> str:
    """The filters that fit an effect into its pause (fit_effects): cut to 'length' with a short fade out, or for
    a swell ('tail') its last 'length' seconds, so it peaks as the next line starts. '' for an unfitted event."""
    if 'length' not in event:
        return ''
    length = max(0.01, float(event['length']))
    fade = min(EFFECT_FADE, length / 3)
    if event.get('tail'):
        return (f'areverse,atrim=duration={length:.3f},asetpts=PTS-STARTPTS,areverse,afade=t=in:d=0.01,'
                f'afade=t=out:st={length - 0.015:.3f}:d=0.015,')
    return f'atrim=duration={length:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={length - fade:.3f}:d={fade:.3f},'


def make_short(*, narration: dict, scenes: list[dict], clips: list, hook: str, mood: str,
               music: Path | None, effects: dict, output: Path, fast: bool = False, genre: str | None = None,
               beds: dict | None = None, key: str = '') -> dict:
    """Render one short to output (replaced atomically). Returns what was made and how long it took.

    genre 'fear' (or, without a genre, a fear mood) gets the fear grade, a calm hook and no pop, whoosh or ding.
    clips: one entry per scene, from find_visuals (a stock video, a real archive picture, an AI picture) or None
    for a gradient. The result's 'visuals' says how the picture time is split (visual_shares), for run.json.
    beds (sounds.ensure_pack()['music']) and key (the title): with no music given, the bed is chosen from them,
    so a short always has music. Effects are placed in the voice's pauses only (fit_effects).
    """
    genre = genre_of(mood, genre)
    if music is None and beds:
        music = short_bed(beds, mood, key)
    started = time.perf_counter()
    if len(scenes) != len(clips) or not scenes:
        raise ValueError('Each scene needs one footage entry (or None for a gradient).')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.short-', dir=output.parent) as temp:
        work = Path(temp)
        lines = narration['lines']
        clips = prepare_stills(clips, work)
        hook_end = min(HOOK_SECONDS[1], max(HOOK_SECONDS[0], lines[0]['end'] + 0.4))
        centered = all(clip is None for clip in clips)
        groups = write_captions(work / 'captions.ass', narration['words'], hook, hook_end, centered=centered,
                                calm=genre == 'fear')
        events = fit_effects(quiet_for_victims(plan_effects(scenes, lines, effects, mood, genre), scenes, clips),
                             lines, snap(narration['duration']))
        inputs, graphs, duration = build_command(scenes, clips, narration, music=music, events=events, mood=mood,
                                                 genre=genre)
        encoded = encode_video(
            [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', *inputs,
             *(option for graph in graphs for option in ('-filter_complex', graph)),
             '-map', '[outv]', '-map', '[mixed]', '-t', f'{duration:.3f}', '-r', str(FPS)],
            ['-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2',
             '-movflags', '+faststart', 'short.mp4'], cwd=work, timeout=900, fast=fast)
        checked = check_render(work / 'short.mp4', duration)
        os.replace(work / 'short.mp4', output)
        shutil.copyfile(work / 'captions.ass', output.with_suffix('.ass'))
    visuals = visual_shares(scenes, clips)
    return {'file': str(output), **checked, 'encoder': encoded['encoder'], 'scenes': len(scenes),
            'stock_scenes': sum(clip is not None and not is_still(clip) for clip in clips),
            'real_scenes': visuals['scenes']['archive'], 'ai_scenes': visuals['scenes']['ai'], 'visuals': visuals,
            'caption_groups': groups,
            'effects': [{'category': event['category'], 'time': round(event['time'], 3),
                         'length': event.get('length')} for event in events],
            'music': Path(music).name if music else None, 'seconds': round(time.perf_counter() - started, 2)}


# ----- real visuals first (owner rule 11): archive picture -> fit-checked stock video -> AI picture ------------

def is_still(clip) -> bool:
    """A clip that is a picture (a real archive photo or document, or an AI picture), not a video."""
    return bool(clip) and (bool(clip.get('still')) or Path(str(clip.get('file') or '')).suffix.lower() in STILL_SUFFIXES)


def clip_kind(clip) -> str:
    """'archive' (a real photo or document), 'stock' (a real video that passed the fit check), 'ai' (a made
    picture), 'filler' (a stock video that did NOT pass the check, shown only so a scene is not empty),
    'unchecked' (a stock video taken without the clip checker, which is not installed: never counted as a real
    match) or 'plain' (a gradient)."""
    if not clip:
        return 'plain'
    if clip.get('kind') in ('archive', 'ai'):
        return clip['kind']
    if clip.get('filler'):
        return 'filler'
    return 'unchecked' if 'fit' in clip and clip['fit'] is None else 'stock'


def clip_offset(length: float, need: float) -> float:
    """Where a stock clip starts being shown (scene_input), so the fit check looks at the same part."""
    return min(1.0, (length - need) / 2) if length >= need + 1 else 0.0


def still_canvas(source, output, *, look: str = 'photo', person: bool = False) -> dict:
    """A picture framed for a 9:16 short, written to output as a CANVAS-size JPEG: {'canvas', 'layout', 'focus'}.

    A landscape photo keeps its whole width and sits a little above the middle on a blurred, darkened fill of the
    same photo (a photo without people may be enlarged by up to PHOTO_OVERSCAN, an AI picture by AI_OVERSCAN, so
    a very wide one is not a thin strip). A picture tall enough fills the frame. A document or newspaper page is
    never cropped: the whole page, its full width, top first, so it can be read. focus is where the slow push
    aims: the picture's middle, or a page's upper third (its heading)."""
    from PIL import Image, ImageEnhance, ImageFilter
    wide, high = CANVAS
    with Image.open(source) as opened:
        picture = opened.convert('RGB')
    width, height = picture.size
    page = look == 'document'
    scale = wide / width
    if not page and not person:
        fitted = height * scale
        scale *= max(1.0, min(AI_OVERSCAN if look == 'ai' else PHOTO_OVERSCAN, high * PHOTO_HEIGHT / fitted))
    if page:
        scale = min(wide / width, high / height)   # The whole page, never cropped.
    elif height * scale >= high * COVER_FROM:
        scale = max(wide / width, high / height)   # Tall enough: it fills the frame.
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    front = picture.resize(size, Image.Resampling.LANCZOS)
    if size[0] >= wide and size[1] >= high:
        left, top = (size[0] - wide) // 2, (size[1] - high) // 2
        canvas = front.crop((left, top, left + wide, top + high))
        layout, focus = 'cover', 0.5
    else:
        if size[0] > wide:   # Enlarged: the sides are cut evenly.
            left = (size[0] - wide) // 2
            front = front.crop((left, 0, left + wide, size[1]))
        small = (wide // 8, high // 8)
        cover = max(small[0] / width, small[1] / height)
        back = picture.resize((max(small[0], round(width * cover)), max(small[1], round(height * cover))),
                              Image.Resampling.BILINEAR)
        left, top = (back.size[0] - small[0]) // 2, (back.size[1] - small[1]) // 2
        back = back.crop((left, top, left + small[0], top + small[1])).filter(ImageFilter.GaussianBlur(FILL_BLUR))
        back = ImageEnhance.Color(back).enhance(FILL_COLOUR)
        canvas = ImageEnhance.Brightness(back.resize((wide, high), Image.Resampling.BICUBIC)).enhance(FILL_DARK)
        room = high - front.size[1]
        top = round(room * PAGE_TOP) if page else round(min(max(0, high * PHOTO_CENTRE - front.size[1] / 2), room))
        canvas.paste(front, ((wide - front.size[0]) // 2, top))
        layout = 'fill'
        focus = (top + front.size[1] * (PAGE_FOCUS if page else 0.5)) / high
    output = Path(output)
    canvas.save(output, 'JPEG', quality=90)
    return {'canvas': str(output), 'layout': layout, 'focus': round(focus, 3)}


def prepare_stills(clips: list, work: Path) -> list:
    """clips with every picture framed for the short (still_canvas) in work. A picture that cannot be framed is
    shown as it is (scene_input then crops it to fill the frame)."""
    made: dict[tuple, dict] = {}
    out = []
    for index, clip in enumerate(clips):
        if not is_still(clip) or clip.get('canvas'):
            out.append(clip)
            continue
        key = (str(clip['file']), clip.get('look') or 'photo', bool(clip.get('is_person')))
        if key not in made:
            try:
                made[key] = still_canvas(clip['file'], Path(work) / f'still{index}.jpg', look=key[1], person=key[2])
            except Exception:  # noqa: BLE001 - an unreadable picture: FFmpeg crops the file itself
                log.warning('The picture %s could not be framed', clip.get('file'), exc_info=True)
                made[key] = {}
        out.append({**clip, **made[key]})
    return out


def still_input(index: int, scene: dict, clip: dict, mood: str, genre: str | None = None) -> tuple[list[str], str]:
    """One picture as a 1080x1920, 30 fps scene with a slow, linear push (STILL_PUSH over the scene; a picture
    with people in it: STILL_PUSH_PERSON, toward the middle of the picture, never into a face). The picture is
    read once and zoompan makes every frame from it at twice the frame size, so the move does not judder.
    A real photo gets no tint, only a little contrast for the captions; an AI picture gets the short's grade."""
    seconds = scene['duration']
    frames = max(1, round(seconds * FPS))
    push = STILL_PUSH_PERSON if clip.get('is_person') else STILL_PUSH
    focus = min(1.0, max(0.0, float(clip.get('focus', 0.5))))
    wide, high = CANVAS
    if clip.get('kind') == 'ai':
        grade = FEAR_GRADE if genre_of(mood, genre) == 'fear' else 'eq=saturation=1.1:contrast=1.04:brightness=-0.04'
    else:
        grade = STILL_GRADE
    tail = f'trim=duration={seconds:.4f},setpts=PTS-STARTPTS,format=yuv420p[s{index}]'
    return (['-i', str(clip.get('canvas') or clip['file'])],
            f'[{index}:v:0]scale={wide}:{high}:force_original_aspect_ratio=increase:flags=bicubic,crop={wide}:{high},'
            f"setsar=1,zoompan=z='min(1+{push:.4f}*on/{frames},{1 + push:.4f})':x='(iw-iw/zoom)/2':"
            f"y='(ih-ih/zoom)*{focus:.3f}':d={frames + FPS}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1,{grade},{tail}")


def archive_clip(match, index: int = 0) -> dict:
    """A real archive picture (an archive.Match, or its to_dict()) as a clip for make_short."""
    data = match if isinstance(match, dict) else match.to_dict()
    record = data.get('licence') or {}
    author = str(record.get('author') or '')
    name = hashlib.sha1(str(record.get('source_url') or data.get('path') or index).encode('utf-8')).hexdigest()[:12]
    return {'id': f'archive-{name}', 'file': str(data['path']), 'kind': 'archive', 'still': True, 'source': 'archive',
            'look': 'document' if data.get('kind') in ('document', 'newspaper') else 'photo',
            'picture_kind': data.get('kind') or 'photo', 'is_person': bool(data.get('is_person')),
            'victim': bool(data.get('victim')), 'grayscale': bool(data.get('grayscale')), 'licence': record,
            'author': f'{author} (archive photo)' if author and author.casefold() != 'unknown author' else 'Archive photo',
            'page': record.get('short_page') or record.get('file_page') or '', 'about': record.get('title') or '',
            'duration': 0.0, 'score': data.get('score')}


def ai_clip(path, index: int = 0) -> dict:
    """An AI picture as a clip for make_short (the fill for a line with no real picture or video)."""
    return {'id': f'ai-{index}', 'file': str(path), 'kind': 'ai', 'still': True, 'source': 'ai', 'look': 'ai',
            'author': 'AI picture', 'page': '', 'about': '', 'duration': 0.0}


def cover_allowed(clip) -> bool:
    """May this clip be the short's cover picture under its hook text? Never a real person of the story (a
    victim's or subject's face under horror text), never a picture whose licence record rules a thumbnail out."""
    if not clip or clip.get('kind') != 'archive':
        return True
    record = clip.get('licence') or {}
    return not (clip.get('victim') or clip.get('is_person') or record.get('thumbnail_allowed') is False
                or record.get('modification_allowed') is False)


def visual_shares(scenes: list[dict], clips: list) -> dict:
    """How the picture time of a short is split: real archive pictures, fit-checked stock video, AI pictures,
    filler (stock that did not pass the check) and plain gradients, as shares of the seconds shown. For run.json:
    the owner's target is AI_SHARE of the time at most on AI pictures, and no long run of them."""
    seconds = {kind: 0.0 for kind in VISUAL_KINDS}
    counts = {kind: 0 for kind in VISUAL_KINDS}
    run = longest = 0.0
    for scene, clip in zip(scenes, clips):
        kind, length = clip_kind(clip), float(scene.get('duration') or 0.0)
        seconds[kind] += length
        counts[kind] += 1
        run = run + length if kind == 'ai' else 0.0
        longest = max(longest, run)
    total = sum(seconds.values()) or 1.0
    shares = {kind: round(seconds[kind] / total, 3) for kind in VISUAL_KINDS}
    real = round(shares['archive'] + shares['stock'], 3)
    return {'shares': shares, 'seconds': {kind: round(value, 2) for kind, value in seconds.items()}, 'scenes': counts,
            'real_share': real, 'ai_share': shares['ai'], 'ai_target': round(AI_SHARE, 3),
            'ai_over_target': shares['ai'] > AI_SHARE + 0.02, 'longest_ai_run': round(longest, 2)}


def quiet_for_victims(events: list[dict], scenes: list[dict], clips: list) -> list[dict]:
    """The planned effects without any hit or swell on a scene that shows a real victim or subject of the story
    (from one second before the scene starts to its end): no jump-scare sound on a dead person's photograph."""
    spans = [(float(scene['start']) - 1.0, float(scene['start']) + float(scene['duration']))
             for scene, clip in zip(scenes, clips) if clip and clip.get('victim') and 'start' in scene]
    return [event for event in events
            if not any(start <= float(event['time']) <= end for start, end in spans)]


def proper_names(*texts) -> str:
    """The capitalised name words of a title or keyword ("The Flannan Isles keepers" -> "Flannan Isles"): what a
    real picture of a story must name. Plain nouns ("keepers", "mystery") name any story."""
    found = []
    for text in texts:
        for word in re.findall(r"\b[A-Z][a-z'\u2019-]{2,}\b", str(text or '')):
            if word.casefold() not in NOT_NAMES and word not in found:
                found.append(word)
    return ' '.join(found)


def archive_plan(short: dict, niche: str, genre: str) -> dict:
    """What archive.py needs to know about a short. A fear short is a story: its pictures must name it (every
    word of its proper name, since a short has no Wikipedia article to anchor it) and be of its time. An
    explainer is a topic: its pictures must show what the line says (the stock fit check decides)."""
    plan = {'title': short.get('title') or '', 'niche': niche, 'genre': genre, 'keyword': short.get('keyword') or '',
            'wiki_title': short.get('wiki_title') or '', 'era': short.get('era') or '', 'region': short.get('region') or '',
            'people': short.get('people') or [], 'resolution': short.get('resolution') or ''}
    if genre == 'fear':
        named = proper_names(short.get('keyword'), short.get('title'), short.get('topic'))
        return {**plan, 'topic': plan['wiki_title'] or named, 'subject': '', 'strict_topic': not plan['wiki_title']}
    return {**plan, 'topic': short.get('topic') or plan['title'], 'subject': plan['keyword']}


def archive_lines(short: dict, genre: str) -> list[dict]:
    """The short's lines for archive.plan_video. A fear line's visual is a night-scenery stock search, not what a
    real picture of the story would show, so only what is said counts; an explainer's visual says what to show."""
    return [{'line': line.get('say') or '', 'picture': '' if genre == 'fear' else line.get('visual') or ''}
            for line in short.get('lines') or []]


def wants_archive(short: dict, genre: str) -> bool:
    """A legend has no real record, and a fear short that names no place, case or person has nothing to look
    up: no archive search for those."""
    if genre != 'fear':
        return True
    if short.get('resolution') == 'legend':
        return False
    return bool(short.get('wiki_title') or proper_names(short.get('keyword'), short.get('title'), short.get('topic')))


def find_archive(short: dict, niche: str, genre: str, *, matcher, finder=None, cache_dir=None,
                 seconds: float = ARCHIVE_SECONDS) -> dict:
    """Real archive pictures for a short's lines: {'matches': [archive.Match or None per line], 'report'}.
    Never raises. The finder gets a short's small budget (ARCHIVE_SECONDS of network, ARCHIVE_DOWNLOADS fresh
    pictures); the cache it shares with every other video is used first and costs nothing."""
    lines = archive_lines(short, genre)
    try:
        import archive
        if finder is None:
            finder = archive.ArchiveFinder(cache_dir=Path(cache_dir) if cache_dir else archive.CACHE_DIR, matcher=matcher,
                                           time_limit=seconds, downloads=ARCHIVE_DOWNLOADS, budget=ARCHIVE_REQUESTS)
        matches = finder.plan_video(archive_plan(short, niche, genre), lines)
        return {'matches': list(matches), 'report': dict(finder.report)}
    except Exception as exc:  # noqa: BLE001 - the short is made without real pictures
        log.warning('The archive search for a short failed', exc_info=True)
        return {'matches': [None] * len(lines), 'report': {'errors': [f'{type(exc).__name__}: {exc}']}}


def scenery(text: str) -> list[str]:
    """The filmable things a sentence names (snow, forest, train, lighthouse...), in the order said."""
    found = []
    for word in re.findall(r"[a-z]+", str(text or '').lower()):
        word = SCENERY_ALIASES.get(word, word)
        if word in SCENERY and word not in found:
            found.append(word)
    return found


def stock_queries(line: dict, niche: str, genre: str = 'explainer', setting: str = '') -> list[str]:
    """The stock searches for one line, most exact first: the script's own search words, then the concrete things
    the sentence itself names with the story's season or time of day ("snow forest winter night": a library
    matches loose keywords, so a search of plain visual nouns finds more that truly fits), then the first two
    words of the script's search, then the genre's fallback searches (footage.fallback_queries). Every clip is
    checked against the search that found it, so a broader search never lets a wrong clip through."""
    visual = ' '.join(str(line.get('visual') or '').split())
    queries = [visual] if visual else []
    things = scenery(line.get('say') or '')
    extra = [word for word in scenery(setting) if word in SETTING_WORDS and word not in things]
    if len(things) >= 2 or (things and extra):
        queries.append(' '.join([*things[:3], *extra[:2]][:4]))
    if len(visual.split()) > 2:
        queries.append(' '.join(visual.split()[:2]))
    queries += fallback_queries(niche, genre, visual)
    return list(dict.fromkeys(query for query in queries if query.strip()))


def pick_stock(library, matcher, wishes: list[dict], niche: str, *, genre: str = 'explainer', era: str = '',
               used: set | None = None, lock=None, workers: int = 4, fault=None) -> tuple[list, list[str], list[dict]]:
    """A fit-checked stock clip for each wish ({'queries', 'duration'}), in parallel: (clips, notes, rows).

    Each search's first STOCK_CANDIDATES results are scored by their preview pictures against the search words
    (fit.Matcher: the mixer's own thresholds, never looser), the best is downloaded, and frames from the part
    that will be shown are checked again (matcher.judge); a fear short set in the past also needs a clip that
    does not look like today (mixer.in_period). At most STOCK_TRIES downloads per wish. A wish no clip fits gets
    None; rows[n]['spare'] then holds the best-scoring clip that did NOT pass, and rows[n]['background'] the best
    one of the wish's 'background' searches (the niche's generic ones), which find_visuals may show as a marked
    filler in an explainer when nothing else fills the scene.
    Without a matcher (SigLIP not installed) nothing can be checked: the first result is taken, as before, and
    marked 'fit': None. fault (youtuber/edit_run.short_fault) says why a clip may not be used, or ''."""
    used, lock, notes = (set() if used is None else used), lock or threading.Lock(), []
    rows = [{'queries': [], 'checked': 0, 'reason': '', 'spare': None, 'background': None} for _ in wishes]

    def note(text: str) -> None:
        with lock:
            if text not in notes:
                notes.append(text)

    def choose(pair):
        number, wish = pair
        row, need = rows[number], float(wish.get('duration') or 0) + 0.3
        tries = 0
        for query in wish.get('queries') or []:
            try:
                results = library.search(query)
            except FootageError as exc:
                note(str(exc))
                row['reason'] = row['reason'] or 'the stock library could not be searched'
                return None
            row['queries'].append(query)
            with lock:
                fresh = [item for item in results if item['id'] not in used and not unfit(item, genre)
                         and not (fault is not None and fault({'want': query, 'line': wish.get('say') or ''}, item))]
            fresh.sort(key=lambda item: float(item.get('duration') or 0) < need + 0.2)   # Long enough first.
            if not fresh:
                continue
            if matcher is None:
                with lock:
                    item = next((item for item in fresh if item['id'] not in used), None)
                    if item is not None:
                        used.add(item['id'])
                if item is None:
                    continue
                try:
                    return {**item, 'file': str(library.download(item)), 'kind': 'stock', 'fit': None, 'query': query}
                except FootageError as exc:
                    note(str(exc))
                    return None
            ranked = _rank_stock(library, matcher, fresh[:STOCK_CANDIDATES], query, era if genre == 'fear' else '')
            row['checked'] += len(fresh[:STOCK_CANDIDATES])
            best = max(ranked, key=lambda entry: entry['score'], default=None)
            if best and (row['spare'] is None or best['score'] > row['spare']['score']):
                row['spare'] = {'score': best['score'], 'clip': best['clip'], 'query': query}
            if best and query in (wish.get('background') or ()) and (
                    row['background'] is None or best['score'] > row['background']['score']):
                row['background'] = {'score': best['score'], 'clip': best['clip'], 'query': query}
            for entry in sorted((entry for entry in ranked if entry['passed']), key=lambda entry: -entry['score']):
                if tries >= STOCK_TRIES:
                    break
                clip = entry['clip']
                with lock:
                    if clip['id'] in used:
                        continue
                    used.add(clip['id'])
                tries += 1
                try:
                    file = str(library.download(clip))
                except FootageError as exc:
                    note(str(exc))
                    continue
                verdict = _judge_stock(matcher, file, clip, entry, query, need, fault, wish.get('say') or '')
                if verdict['fits']:
                    return {**clip, 'file': file, 'kind': 'stock', 'fit': verdict, 'query': query}
                row['reason'] = 'the frames did not show the search words'
            if tries >= STOCK_TRIES:
                break
        row['reason'] = row['reason'] or 'no clip showed the search words'
        return None

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='short-stock') as pool:
        chosen = list(pool.map(choose, enumerate(wishes)))
    return chosen, notes, rows


def _rank_stock(library, matcher, items: list[dict], query: str, era: str) -> list[dict]:
    """[{'clip', 'score', 'passed', 'thumb', 'twins'}] for stock results, from their preview pictures. A library
    that has no previews gets every clip 'passed' here: the frames decide alone (_judge_stock)."""
    from fit import FLOOR, MARGIN, near_misses
    twins = _twins(query, era)
    if not callable(getattr(library, 'thumbnail', None)):
        return [{'clip': clip, 'score': 0.0, 'passed': True, 'thumb': None, 'twins': twins} for clip in items]

    def preview(clip):
        try:
            return library.thumbnail(clip)
        except Exception:  # noqa: BLE001 - a clip without a preview picture is not considered
            return None
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix='short-thumbs') as pool:
        seen = [(clip, data) for clip, data in zip(items, pool.map(preview, items)) if data]
    if not seen:
        return []
    misses = near_misses(query)
    try:
        table = matcher.logits([data for _, data in seen], [query, *misses, *(twins or ())])
    except Exception:  # noqa: BLE001 - a preview that cannot be read: nothing of this search is used
        log.info('Stock previews for "%s" could not be checked', query, exc_info=True)
        return []
    ranked = []
    for row, (clip, data) in zip(table, seen):
        margin = float(row[0] - max(row[1:1 + len(misses)])) if misses else float('inf')
        period = not twins or float(row[-2] - row[-1]) >= _period_gap()
        ranked.append({'clip': clip, 'score': float(row[0]), 'thumb': data, 'twins': twins,
                       'passed': bool(row[0] >= FLOOR + THUMB_EXTRA and margin >= MARGIN and period)})
    return ranked


def _twins(query: str, era: str):
    """imagegen.period_twins for a search set in the past (a fear short's era), or None."""
    if not era:
        return None
    try:
        from imagegen import period_twins
        return period_twins(query, era)
    except Exception:  # noqa: BLE001 - no period check without it
        return None


def _period_gap() -> float:
    from mixer import PERIOD_GAP
    return PERIOD_GAP


def _judge_stock(matcher, file: str, clip: dict, entry: dict, query: str, need: float, fault=None, say: str = '') -> dict:
    """The frame check of a downloaded clip, on the part scene_input will show."""
    try:
        from mixer import frames_from, in_period
        frames = frames_from(file, clip_offset(float(clip.get('duration') or 0), need), max(0.5, need - 0.3))
        if len(frames) < 3:
            return {'fits': False, 'reason': 'too few frames could be read'}
        pictures = [entry['thumb'], *frames] if entry.get('thumb') else frames
        verdict = matcher.judge(query, pictures, tags=clip.get('about') or '')
        if verdict['fits'] and entry.get('twins'):
            verdict = {**verdict, 'period': in_period(matcher, pictures, entry['twins'])}
            verdict['fits'] = bool(verdict['period']['fits'])
        wrong = fault({'want': query, 'line': say}, clip, frames, matcher) if verdict['fits'] and fault is not None else ''
        return {**verdict, 'fits': False, 'reason': wrong} if wrong else verdict
    except Exception as exc:  # noqa: BLE001 - a clip that cannot be checked is not used
        log.info('Stock clip %s could not be checked', clip.get('id'), exc_info=True)
        return {'fits': False, 'reason': f'check failed ({type(exc).__name__})'}


def _shared_matcher():
    try:
        import fit
        return fit.matcher()
    except Exception:  # noqa: BLE001 - no checker: stock is taken unchecked and no archive picture is used
        log.warning('The clip checker could not load', exc_info=True)
        return None


def _edit_fault(short: dict, genre: str):
    """The edit style's check of a stock clip for a fear short (youtuber/edit_run.short_fault), or None: only today's checks."""
    try:
        from youtuber import edit_run
        return edit_run.short_fault(short, genre)
    except Exception:  # noqa: BLE001 - without it the short is made as before
        log.warning('The edit style could not be loaded for a short', exc_info=True)
        return None


def _stock_fault(short: dict, genre: str):
    """Why a clip may not be used in a fear short, or None for any other genre: the edit style's check, then the one the
    long videos make on the frames (mixer.contradiction: a black screen, today's things, a whole tent, alpine peaks)."""
    if genre != 'fear':
        return None
    styled, era, region = _edit_fault(short, genre), str(short.get('era') or ''), str(short.get('region') or '')

    def fault(sentence: dict, clip: dict, frames=(), matcher=None) -> str:
        wrong = styled(sentence, clip, frames, matcher) if styled is not None else ''
        if wrong or not len(frames) or matcher is None:
            return wrong
        from mixer import contradiction, must_not_show
        flags = must_not_show(sentence.get('line') or '', sentence.get('want') or '', genre=genre, era=era, region=region)
        return contradiction(matcher, flags, frames[0], list(frames))
    return fault


def find_visuals(short: dict, niche: str, *, library=None, genre: str | None = None, matcher='auto', finder=None,
                 painter=None, cache_dir=None, archive: bool = True, archive_seconds: float = ARCHIVE_SECONDS,
                 archive_wait: float = ARCHIVE_WAIT, used: set | None = None, lock=None, fill: bool = True,
                 clock=time.monotonic) -> dict:
    """The picture for every line of a short, real first (owner rule 11), for every genre:

      1. a real archive photo or document that matches the line (archive.py: licence, safety and match gates);
      2. a real stock video that passes the fit check (pick_stock);
      3. an AI picture from painter, as fill only: painter([{'index', 'line', 'visual', 'seconds'}]) returns
         {index: picture file} for the lines it could paint;
      4. when fill is True and nothing else is left, in an explainer only, the best clip of the niche's own
         generic background search (footage.fallback_queries) even though it did NOT pass the check, marked
         'filler' (never counted as real), so a scene is not an empty gradient. A clip found by the line's own
         words that failed the check (the cow for "calf muscles") is never shown, and a fear short never shows a
         filler: it gets a gradient.

    The archive search runs beside the stock search and is never waited for longer than archive_wait seconds
    from the start (then the short is made without it; what it downloaded stays in the cache for next time).
    library: a footage.Pexels, Pixabay, Coverr or FootageMix (all of them, when their keys exist), or None.
    matcher: a fit.Matcher, 'auto' (fit.matcher()) or None. Without one no archive picture is used (its safety
    check cannot run) and stock is taken unchecked, as before.

    Returns {'clips': one clip or None per LINE (give a scene its first line's clip), 'notes': [text for the
    page], 'matches': [archive.Match or None per line], 'report': {...}}. Never raises."""
    genre = genre_of(short.get('mood') or '', genre or short.get('genre'))
    lines = list(short.get('lines') or [])
    count, started = len(lines), clock()
    if matcher == 'auto':
        matcher = _shared_matcher()
    notes: list[str] = []
    used, lock = (set() if used is None else used), lock or threading.Lock()
    report: dict = {'archive': {}, 'stock': [], 'kinds': [], 'archive_seconds': 0.0, 'checked': matcher is not None}
    box: dict = {}
    worker = None
    if archive and matcher is not None and count and wants_archive(short, genre):
        def look() -> None:
            box.update(find_archive(short, niche, genre, matcher=matcher, finder=finder, cache_dir=cache_dir,
                                    seconds=archive_seconds))
            box['seconds'] = round(clock() - started, 1)
        worker = threading.Thread(target=look, name='short-archive', daemon=True)
        worker.start()
    seconds = [max(MIN_SCENE, len(str(line.get('say') or '').split()) / 2.9) for line in lines]
    stock, rows = [None] * count, [{} for _ in lines]
    if library is not None and count:
        setting = ' '.join(str(short.get(key) or '') for key in ('era', 'region', 'topic', 'title'))
        wishes = [{'say': str(line.get('say') or ''), 'queries': stock_queries(line, niche, genre, f'{setting} {" ".join(str(row.get("say") or "") for row in lines)}'),
                   'duration': length, 'background': fallback_queries(niche, genre, str(line.get('visual') or ''))}
                  for line, length in zip(lines, seconds)]
        try:
            stock, stock_notes, rows = pick_stock(library, matcher, wishes, niche, genre=genre,
                                                  era=str(short.get('era') or ''), used=used, lock=lock,
                                                  fault=_stock_fault(short, genre))
            notes += stock_notes
        except Exception:  # noqa: BLE001 - no stock: the archive pictures and the fill still make the short
            log.exception('The stock search for a short failed')
            stock, rows = [None] * count, [{} for _ in lines]
    matches = [None] * count
    if worker is not None:
        worker.join(max(0.0, archive_wait - (clock() - started)))
        if worker.is_alive() or 'matches' not in box:
            notes.append('The archive search took too long for this short; it was made with stock video and '
                         'pictures only (what the search found is kept for the next video).')
            report['archive'] = {'timed_out': True}
        else:
            found = list(box.get('matches') or [])
            matches = (found + [None] * count)[:count]
            report['archive'] = {key: box.get('report', {}).get(key) for key in
                                 ('kind', 'story', 'requests', 'seconds', 'errors', 'blocked_keys', 'lines')}
            report['archive_seconds'] = box.get('seconds', 0.0)
    clips: list = [None] * count
    for index in range(count):
        if matches[index] is not None:
            try:
                clips[index] = archive_clip(matches[index], index)
                continue
            except Exception:  # noqa: BLE001 - an odd match: the line keeps its stock clip
                log.warning('An archive match could not be used', exc_info=True)
                matches[index] = None
        clips[index] = stock[index]
    missing = [index for index in range(count) if clips[index] is None]
    if painter is not None and missing:
        try:
            painted = painter([{'index': index, 'line': lines[index].get('say') or '',
                                'visual': lines[index].get('visual') or '', 'seconds': seconds[index]}
                               for index in missing]) or {}
            for index in missing:
                if painted.get(index) and Path(str(painted[index])).is_file():
                    clips[index] = ai_clip(painted[index], index)
        except Exception:  # noqa: BLE001 - no fill pictures: the filler below, or a gradient
            log.exception('The fill pictures for a short could not be made')
    if fill and library is not None and genre != 'fear':
        for index in range(count):
            # Only the niche's background search: never a near miss of the line's own words.
            spare = (rows[index] or {}).get('background') if clips[index] is None else None
            if not spare:
                continue
            with lock:
                if spare['clip']['id'] in used:
                    continue   # Already on screen in another scene.
                used.add(spare['clip']['id'])
            try:
                clips[index] = {**spare['clip'], 'file': str(library.download(spare['clip'])), 'kind': 'stock',
                                'filler': True, 'fit': {'fits': False, 'score': round(spare['score'], 3)},
                                'query': spare['query']}
            except Exception:  # noqa: BLE001 - no filler: a gradient
                log.info('A filler clip could not be downloaded', exc_info=True)
    report['stock'] = [{key: value for key, value in (row or {}).items() if key not in ('spare', 'background')}
                       for row in rows]
    report['kinds'] = [clip_kind(clip) for clip in clips]
    real = sum(1 for kind in report['kinds'] if kind == 'archive')
    if real:
        notes.append(f'{real} of {count} pictures are real archive photos (credits in the description).')
    return {'clips': clips, 'notes': notes, 'matches': matches, 'report': report}
