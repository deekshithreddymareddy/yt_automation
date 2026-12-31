"""How much an edit may do: hook H17b (reveals that differ) and H17c (one budget for every treatment). H17a, enough real
pictures, is pictures.real_supply.

Pure functions with the edit style (youtuber/editstyle.py) as an argument. style=None: treat_reveals gives None (every beat
is played as today) and edit_budget keeps everything. Seeded, so the same video is planned the same way twice.
"""
from __future__ import annotations

import random

from .editstyle import get

# ----- H17b: how each chill beat is played ------------------------------------------------------------------------------

LIGHT = (('pause',), ('hold',), ('thin_music',), ('document_cut',), ('pause', 'hold'), ('hold', 'thin_music'),
         ('pause', 'document_cut'), ('plain',))
FULL = ('build', 'hold', 'dip', 'dry_voice', 'pause')


def treat_reveals(beats, minutes: float, style, *, seed='') -> list[dict] | None:
    """One row per chill beat, decided from the script before the voice is recorded (the pause is part of the narration), or
    None without a style. beats, in order: {'at' (seconds, estimated from the words), 'strongest', 'victim', 'document' (a
    real page is at hand)}. Rows: {'treatment': 'full' | 'light', 'elements', 'pause' (seconds or None), 'boom_delay'
    (seconds after the payoff, or None), 'burst'}; cutplan.cut_plan and soundstyle.chapter_pauses read them.

    The strongest beat is always full; others are while the ration (2 in 10 minutes, 1 in true crime) and the gap (90 s)
    allow. The rest get one or two quiet elements, no mix twice while one is left. One burst before a reveal a video, a boom
    on two at most, neither near a victim, and no full one in the last 20 s."""
    if style is None:
        return None
    rule = 'long.reveal.'
    rng = random.Random(f'reveals:{seed}')
    most = max(1, round(get(style, rule + 'full_devices_per_10min_max', 2) * float(minutes) / 10))
    gap, tail = get(style, rule + 'full_device_min_gap_s', 90), get(style, rule + 'none_in_last_s', 20)
    pauses = get(style, rule + 'pause_after_s', {}) or {}
    end = float(minutes) * 60 - tail
    top = next((n for n, beat in enumerate(beats) if beat.get('strongest') and beat['at'] <= end), None)
    full = [] if top is None else [top]
    for n, beat in enumerate(beats):
        if len(full) < most and n not in full and beat['at'] <= end and all(abs(beat['at'] - beats[m]['at']) >= gap for m in full):
            full.append(n)
    booms = 0 if get(style, rule + 'hit.kind', 'boom') == 'none' else get(style, rule + 'hit.per_video_max', 2)
    loud = [n for n in full if not beats[n].get('victim')][:booms]  # The strongest is first in the list.
    delay = get(style, rule + 'hit.delay_s', (0.1, 0.6))
    bursts = get(style, rule + 'burst_before.shots', (0, 0))[1] > 0 and get(style, rule + 'burst_before.per_video_max', 1) > 0
    burst = next((n for n in ([top] if top is not None else full) if bursts and not beats[n].get('victim')), None)
    deck, rows = rng.sample(LIGHT, len(LIGHT)), []
    for n, beat in enumerate(beats):
        if n in full:
            row = {'treatment': 'full', 'elements': FULL, 'burst': n == burst,
                   'boom_delay': round(rng.uniform(*delay), 2) if n in loud else None}
        else:
            mix = next((mix for mix in deck if beat.get('document') or 'document_cut' not in mix), ('plain',))
            if mix in deck:
                deck.remove(mix)
            row = {'treatment': 'light', 'elements': mix, 'burst': False, 'boom_delay': None}
        low, high = pauses.get('strongest', (1.7, 2.6)) if n == top else pauses.get('plain', (1.1, 1.8))
        row['pause'] = round(rng.uniform(low, high), 2) if 'pause' in row['elements'] else None
        rows.append(row)
    return rows


# ----- H17c: one budget ---------------------------------------------------------------------------------------------------

TEXT = ('stamp', 'name_card', 'number_callout', 'quote_card', 'full_card', 'theory_card', 'chapter_card', 'term_card',
        'item_card', 'timeline', 'provenance_tag')
SOUND = ('boom', 'cluster', 'swell', 'heartbeat', 'static', 'paper', 'riser', 'impact', 'ding', 'pop', 'whoosh')
# Never dropped: the story's evidence, what keeps us honest, the chapters, and a reveal the script was built on.
KEPT = frozenset({'full_reveal', 'document', 'document_cut', 'map', 'timeline', 'quote_card', 'provenance_tag',
                  'provenance_tag_ai', 'safety_tag', 'chapter_card', 'host_turn'})
SOFT_TEXT = ('number_callout', 'item_card', 'term_card', 'stamp', 'name_card', 'theory_card', 'full_card')
WINDOW = 30.0


def _stretches(times: list[float], start: float, end: float, low: float, high: float) -> int:
    """How many plain stretches of low-high seconds lie between the events."""
    marks = [start, *sorted(times), end]
    return sum(max(1, int((b - a) // high)) for a, b in zip(marks, marks[1:]) if b - a >= low)


def edit_budget(events: list[dict], style, *, start: float = 0.0, end: float, carry: dict | None = None
                ) -> tuple[list[dict], list[dict]]:
    """(the events kept, the events dropped with 'why') for the video, or for one chapter of it, start to end in video
    seconds. events: {'kind', 'at' (video seconds)} and optionally 'keep' (True: this one stays) and 'strength' (0-1: the
    weakest goes first); anything else is passed through. Kinds: the style's heavy ones (burst, full_reveal, zoom_punch,
    dissolve, black_beat, full_card, number_callout), TEXT, SOUND, 'host_turn', 'document', 'map'.

    Fear, for 10 minutes: 14 heavy ones, two in any 30 s; 18 pieces of text, 8 s apart; 12 sound accents; three plain
    stretches of 40-60 s; three things in the first 30 s. Dropped first: a zoom punch, then a number, a burst, a dissolve;
    never a full reveal, a document or a tag. carry is one dict for the video: each chapter gets its share by length plus what
    the ones before left over. Without a style, or for one without a budget (explainers), everything is kept."""
    rules = get(style, 'long.budget')
    kept = sorted((dict(event) for event in events), key=lambda event: float(event['at']))
    if not rules:
        return kept, []
    carry = {} if carry is None else carry
    share = max(0.0, end - start) / 600
    dropped: list[dict] = []
    order = {kind: place for place, kind in enumerate(rules.get('drop_order') or ())}
    heavy_kinds, first = set(rules['heavy']), rules.get('first_30s') or {}
    before = list(carry.get('heavy_before') or ())  # Heavy moments of the chapter before, for the 30 s rule.

    def cap(name: str, per_ten: float) -> int:
        carry[name] = carry.get(name, 0.0) + per_ten * share
        return int(carry[name] + 1e-6)

    def heavy():
        return [event for event in kept if event['kind'] in heavy_kinds]

    def drop(choices: list[dict], why: str, rank: dict) -> bool:
        choices = [event for event in choices if not event.get('keep') and event['kind'] not in KEPT and event['kind'] in rank]
        if not choices:
            return False

        def crowd(event):
            return min([abs(event['at'] - other['at']) for other in kept if other is not event] or [1e9])

        gone = min(choices, key=lambda event: (rank[event['kind']], float(event.get('strength', 0.5)), crowd(event), -event['at']))
        kept.remove(gone)
        dropped.append({**gone, 'why': why})
        return True

    rank = {**{kind: 10 + place for place, kind in enumerate(SOFT_TEXT)}, 'black_beat': 9, **order}
    # The first 30 seconds: the picture and the voice open the story, not the graphics.
    while start < WINDOW and first:
        early = [event for event in kept if event['at'] < WINDOW and event['kind'] in first['of']]
        if len(early) <= first['max'] or not drop(early, 'the first 30 seconds are full', rank):
            break
    # Two heavy ones in any 30 s.
    while True:
        times = sorted([*before, *(event['at'] for event in heavy())])
        most = rules['heavy_in_any_30s_max']
        crowded = [times[n] for n in range(len(times) - most) if times[n + most] - times[n] < WINDOW]
        # A window of nothing but kept ones (reveals) stays; the next one is still thinned out.
        if not any(drop([event for event in heavy() if full - 1e-6 <= event['at'] < full + WINDOW],
                        'too much within 30 seconds', rank) for full in crowded):
            break
    limit = cap('heavy', rules['heavy_per_10min_max'])
    while len(heavy()) > limit and drop(heavy(), 'the budget of heavy treatments is spent', rank):
        pass
    # Text: one thing to read at a time.
    softness = {kind: place for place, kind in enumerate(SOFT_TEXT)}
    while True:
        text = [event for event in kept if event['kind'] in TEXT]
        near = next(((a, b) for a, b in zip(text, text[1:]) if b['at'] - a['at'] < rules['text_events_min_gap_s']
                     and any(event['kind'] in softness and not event.get('keep') for event in (a, b))), None)
        if near is None or not drop(list(near), 'other text is on screen within 8 seconds', softness):
            break
    limit = cap('text', rules['text_events_per_10min_max'])
    while sum(event['kind'] in TEXT for event in kept) > limit and drop(kept, 'enough text already', softness):
        pass
    limit, loudness = cap('sound', rules['sound_accents_per_10min_max']), {kind: 0 for kind in SOUND}
    while sum(event['kind'] in SOUND for event in kept) > limit and drop(kept, 'enough sound accents already', loudness):
        pass
    # Plain stretches: only cuts, pictures, captions, music and the voice.
    low, high = rules.get('plain_stretch_s') or (40, 60)
    need = cap('plain', rules.get('plain_stretches_per_10min_min') or 0)
    counted = lambda without=None: _stretches([event['at'] for event in kept if event is not without
                                               and event['kind'] != 'provenance_tag_ai'], start, end, low, high)
    while counted() < need:
        better = [event for event in kept if counted(event) > counted()]
        if not drop(better, 'a plain stretch is wanted here', {**{kind: 20 for kind in SOUND}, **rank}):
            break
    carry['heavy'] = max(0.0, min(3.0, carry['heavy'] - len(heavy())))
    carry['text'] = max(0.0, min(4.0, carry['text'] - sum(event['kind'] in TEXT for event in kept)))
    carry['sound'] = max(0.0, min(3.0, carry['sound'] - sum(event['kind'] in SOUND for event in kept)))
    carry['plain'] = max(0.0, min(2.0, carry['plain'] - counted()))
    carry['heavy_before'] = [event['at'] for event in heavy() if event['at'] > end - WINDOW]
    return kept, dropped
