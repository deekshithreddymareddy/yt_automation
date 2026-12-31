"""One explicit source-to-output timeline shared by media, captions and effects."""
from __future__ import annotations

import math
from caption_rules import important_word

FPS = 30


def make_timeline(words, start, end, effects=True):
    selected = [w for w in words if w['end'] > start and w['start'] < end]
    speech = []
    for word in selected:
        a, b = max(start, word['start']) - start, min(end, word['end']) - start
        if speech and a <= speech[-1][1]:
            speech[-1][1] = max(speech[-1][1], b)
        else:
            speech.append([a, b])
    duration = end - start
    removals = []
    if effects and speech:
        gaps = [(0.0, speech[0][0]), *[(a[1], b[0]) for a, b in zip(speech, speech[1:])],
                (speech[-1][1], duration)]
        for a, b in gaps:
            if b - a > .6 + 1e-9:
                # Outward speech padding; interior cuts land on a common 30 fps grid.
                left = math.ceil((a + .1) * FPS - 1e-9) / FPS
                right = math.floor((b - .1) * FPS + 1e-9) / FPS
                if right > left:
                    removals.append((left, right))
    kept, cursor, output = [], 0.0, 0.0
    for a, b in [*removals, (duration, duration)]:
        if a > cursor:
            kept.append({'start': cursor, 'end': a, 'output_start': output})
            output += a - cursor
        cursor = b
    return {'source_start': start, 'source_end': end, 'kept': kept,
            'removed': [{'start': a, 'end': b} for a, b in removals],
            'duration': output, 'removed_seconds': duration - output}


def map_time(time, timeline):
    relative = time - timeline['source_start']
    for section in timeline['kept']:
        if section['start'] - 1e-8 <= relative <= section['end'] + 1e-8:
            return section['output_start'] + min(section['end'], max(section['start'], relative)) - section['start']
    return None


def retime_words(words, timeline):
    result = []
    origin = timeline['source_start']
    for word in words:
        for index, section in enumerate(timeline['kept']):
            a, b = max(word['start'], origin + section['start']), min(word['end'], origin + section['end'])
            if b > a:
                result.append({**word, 'source_start': a, 'source_end': b, 'section': index,
                               'start': map_time(a, timeline), 'end': map_time(b, timeline)})
    return sorted(result, key=lambda w: (w['start'], w['end']))


def retime_sfx(plan, timeline, words):
    """No clamping invented onset: effects must match a real in-clip word start."""
    accepted, skipped = [], list(plan.get('skipped_events', []))
    starts = {round(w['start'], 6) for w in words
              if timeline['source_start'] <= w['start'] < timeline['source_end']}
    for event in plan['events']:
        moment = map_time(event['source_time'], timeline)
        if round(event['source_time'], 6) not in starts or moment is None:
            skipped.append({**event, 'status': 'skipped', 'skip_reason': 'No retained word start'})
            continue
        event = {**event, 'original_clip_time': event['time'], 'time': moment}
        accepted.append(event)
    return {**plan, 'events': accepted, 'skipped_events': skipped, 'edited_duration': timeline['duration']}


def zoom_plan(words, duration):
    moments = []
    for index, word in enumerate(words):
        new_point = index == 0 or words[index - 1].get('section') != word.get('section')
        if new_point or important_word(word['word']):
            if not moments or word['start'] - moments[-1]['start'] >= 4:
                moments.append({'start': word['start'], 'end': min(duration, word['start'] + .8),
                                'zoom': 1.08, 'word': word['word']})
        if len(moments) == 4:
            break
    return moments


def media_graph(timeline, video_filter):
    """Input -ss uses accurate decode/discard. Preserve its zero-based clock.

    fps(start_time=0) anchors frame rounding once BEFORE the cuts. Interior cuts
    use that grid, so concat cannot accumulate one rounded frame per pause.
    It also runs before the crop/scale filter: frame selection depends only on
    timestamps, so a 60 fps source is never scaled twice per output frame.
    Subtitles are applied downstream on the final output clock.
    """
    count = len(timeline['kept'])
    graph = [f'[0:v:0]fps=fps=30:start_time=0,{video_filter},split={count}'
             + ''.join(f'[vsrc{i}]' for i in range(count)),
             f'[0:a:0]aresample=48000,asplit={count}' + ''.join(f'[asrc{i}]' for i in range(count))]
    for index, section in enumerate(timeline['kept']):
        a, b = section['start'], section['end']
        graph += [f'[vsrc{index}]trim=start={a:.9f}:end={b:.9f},setpts=PTS-{a:.9f}/TB[vcut{index}]',
                  f'[asrc{index}]atrim=start={a:.9f}:end={b:.9f},asetpts=PTS-{a:.9f}/TB[acut{index}]']
    graph.append(''.join(f'[vcut{i}][acut{i}]' for i in range(count))
                 + f'concat=n={count}:v=1:a=1[edited_video][edited_audio]')
    return graph


def zoom_filter(moments):
    if not moments:
        return 'null'
    # zoompan d=1 emits exactly one frame per input frame: no speed change.
    enabled = '+'.join(f'between(in_time,{p["start"]:.6f},{p["end"]:.6f})' for p in moments)
    return (f"zoompan=z='if(gt({enabled},0),1.08,1)':x='iw/2-iw/zoom/2':"
            "y='ih/2-ih/zoom/2':d=1:s=1080x1920:fps=30")
