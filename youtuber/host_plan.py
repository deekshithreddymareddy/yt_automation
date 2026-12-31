"""When the host is on screen: hook H8. Full frame when he speaks to the viewer, in his corner for short visits, absent
over evidence, reveals and the cold open.

Pure functions with the edit style (youtuber/editstyle.py) as an argument; style=None gives None (turns, the schedule) or the
shots as they came. Everything is seeded by the run, so the same video is planned the same way twice.

    turns = host_turns(chapters, style, seed=run['id'])            # before the voice: {chapter: {sentence}}
    host = HostState(style, minutes, seed=run['id'], clips=len(...), full_frame=turn_seconds(turns, chapters))  # one per video
    shots = zooms(shots, style, words=words, turn=...)             # a long turn is cut where its first sentence ends
    shots = place_box(shots, style, host, start=begin)             # per chapter, after _film_stills
    schedule = host_clips(shots, words, clips, style, host, start=begin)
"""
from __future__ import annotations

import math
import random
import re

from .editstyle import get

WORDS_PER_SECOND = 2.6  # The fear voice at the style's speed (mixer.WORDS_PER_SECOND is 2.85, before it was slowed).
CLIP_SECONDS = 4.97  # The length of every host clip.
REST = 0.7  # So long he may stand still on a clip's last frame (his rest pose), rather than start another clip for it.

_QUOTED = re.compile(r"[\"“][^\"”]*[\"”]|(?<!\w)['‘][^'’]*(?:['’](?=\w)[^'’]*)*['’](?!\w)")
_YOU = re.compile(r"\b(?:you|your|yours|yourself|you're|you'd|you'll|you've)\b", re.I)
_SPOKEN_TO = re.compile(r"^(?:and |but |so |now,? )?(?:imagine|picture this|remember|think about|look at|look closer|listen|notice|"
                        r"ask yourself|keep that|hold on to|stay with me|tell me|let me|let's|here's the (?:thing|part|problem)|"
                        r"here is the (?:thing|part|problem)|i want|i think|i don't think|i keep|if i had to)\b", re.I)


def host_line(line: str) -> str:
    """Why a sentence is one he should say to the viewer's face: 'address' (you, imagine, here's the thing, I think),
    'question', or ''. What somebody said in quotes does not count, nor does a question inside a report."""
    text = _QUOTED.sub(' ', ' '.join(str(line or '').split())).strip()
    if not text:
        return ''
    if _YOU.search(text) or _SPOKEN_TO.search(text):
        return 'address'
    return 'question' if text.rstrip(' "\'”’').endswith('?') else ''


def address_lines(lines) -> set[int]:
    """The sentences that speak to the viewer (host_line)."""
    return {index for index, line in enumerate(lines) if host_line(line)}


def _spoken(line: str, wps: float) -> float:
    return len(str(line).split()) / wps + 0.3  # With the breath after it.


def _inner_end(line: str) -> bool:
    """True when a line holds two sentences or more ("Where were they? And with no one else...")."""
    return bool(re.search(r"[.!?…][\"'”’)]*\s+[\"'“‘(]*[A-Z]", str(line)))


def turn_seconds(turns: dict[int, set[int]] | None, chapters, wps: float = WORDS_PER_SECOND) -> float | None:
    """The seconds of his clips that his full-frame turns take in the video (HostState's full_frame), or None without turns.
    Whole clips: a turn of 2 s uses one up as much as a turn of 4.9 s does."""
    if turns is None:
        return None
    chapters = [list(lines) for lines in chapters]
    return round(CLIP_SECONDS * sum(_plays(_spoken(chapters[number - 1][line], wps)) for number, lines in turns.items() for line in lines), 2)


def host_turns(chapters, style, *, seed='', never=(), ask=None, wps: float = WORDS_PER_SECOND) -> dict[int, set[int]] | None:
    """{chapter number (from 1): the sentences he has the screen for}, decided from the finished script before the voice is
    recorded, or None without a style. chapters: each chapter's sentences, in order. never: (chapter, sentence) pairs that
    belong to a picture (a payoff, a real photo or page, a quote card). ask: the (chapter, sentence) of the spoken ask.

    A turn is one line, or two short ones (each a host line, or the answer to his question), 5 s at most: one clip. Up to 8 s
    only for a line of two sentences: zooms cuts it to a second clip and size between them. No turn in the first 6 s. At most one chapter in two opens on him, never two running, and only when its first sentence
    speaks to the viewer. His last sentence of the video stays his. 6-10 turns and 5-10% of the running time for ten
    minutes, the best first: the ask, then lines to the viewer, then questions. A script with fewer gets fewer: he is never put
    over a sentence that has nothing to do with him (turn_note says so)."""
    if style is None:
        return None
    rows, at = [], 0.0
    for number, lines in enumerate(chapters, 1):
        for index, line in enumerate(lines):
            rows.append({'chapter': number, 'line': index, 'text': str(line), 'at': at, 'seconds': _spoken(line, wps)})
            at += rows[-1]['seconds']
        at += 2.4 if number < len(chapters) else 0.0
    if not rows:
        return {}
    total, never = max(at, 1.0), {tuple(pair) for pair in never or ()}
    top, longest = get(style, 'long.host.full_frame_turn_s', (3.0, 4.9)), get(style, 'long.host.full_frame_turn_max_s', 8.0)
    most = max(1, round(get(style, 'long.host.full_frame_turns_per_10min', (6, 10))[1] * total / 600))
    share = get(style, 'long.host.full_frame_share', (0.05, 0.10))[1]
    hidden = get(style, 'long.host.cold_open_pictures_only_s', 6.0)
    rng = random.Random(f'host-turns:{seed}')
    turns = []
    for place, row in enumerate(rows):
        pair = (row['chapter'], row['line'])
        kind = 'ask' if ask is not None and tuple(ask) == pair else host_line(row['text'])
        if not kind or pair in never or row['at'] < hidden:
            continue
        lines, seconds = [row['line']], row['seconds']
        after = rows[place + 1] if place + 1 < len(rows) and rows[place + 1]['chapter'] == row['chapter'] else None
        if after and (row['chapter'], after['line']) not in never and seconds < top[0] and seconds + after['seconds'] <= top[1] + 0.3 \
                and (host_line(after['text']) or kind == 'question'):
            lines, seconds = [row['line'], after['line']], seconds + after['seconds']
        if seconds > longest or seconds > top[1] + 0.3 and kind != 'ask' and not _inner_end(row['text']):
            continue
        first30 = kind == 'address' and row['at'] < 30.0
        turns.append({**row, 'lines': lines, 'seconds': seconds, 'kind': kind,
                      'rank': (0 if kind == 'ask' or first30 else 1 if kind == 'address' else 2, seconds > top[1], rng.random())})
    last = rows[-1]
    chosen = [{**last, 'lines': [last['line']], 'kind': 'sign_off'}]
    spent, openers = last['seconds'], set()
    limit = max(1, int(len(chapters) * get(style, 'long.host.chapters_opened_by_host_share_max', 0.5)))
    for turn in sorted(turns, key=lambda turn: turn['rank']):
        if len(chosen) >= most or spent + turn['seconds'] > share * total + 1e-6 and turn['kind'] != 'ask':
            continue
        if any(turn['chapter'] == one['chapter'] and set(turn['lines']) & {n + d for n in one['lines'] for d in (-1, 0, 1)}
               for one in chosen):
            continue  # Two turns side by side would be one long one.
        if turn['line'] == 0:
            if len(openers) >= limit or {turn['chapter'] - 1, turn['chapter'] + 1} & openers:
                continue
            openers.add(turn['chapter'])
        chosen.append(turn)
        spent += turn['seconds']
    out: dict[int, set[int]] = {number: set() for number in range(1, len(chapters) + 1)}
    for turn in chosen:
        out[turn['chapter']] |= set(turn['lines'])
    return out


def story_turns(chapters, wps: float = WORDS_PER_SECOND, *, ends: bool = False) -> dict[int, set[int]]:
    """host_turns for a told story: he is not in it at all, or (ends) he says its first and its last sentence, when each is short
    enough for one clip. Everything between belongs to the place and the person of the story."""
    chapters = [list(lines) for lines in chapters]
    out: dict[int, set[int]] = {number: set() for number in range(1, len(chapters) + 1)}
    if ends and chapters and chapters[0] and chapters[-1]:
        for number, line in ((1, 0), (len(chapters), len(chapters[-1]) - 1)):
            if _spoken(chapters[number - 1][line], wps) <= CLIP_SECONDS:
                out[number].add(line)
    return out


def turn_note(turns: dict[int, set[int]] | None, minutes: float, style) -> str:
    """One line for run['notes'] when the script gives him too little to say, or ''."""
    if not turns:
        return ''
    count, least = sum(len(lines) for lines in turns.values()), get(style, 'long.host.full_frame_turns_per_10min', (6, 10))[0]
    want = round(least * minutes / 10)
    return ('' if count >= want else f'The script speaks to the viewer in only {count} places ({want} wanted), so the host is on '
            'screen less: lines like "Imagine..." or a question would bring him in.')


# ----- the corner box ----------------------------------------------------------------------------------------------------

class HostState:
    """What one video has used of him so far: seconds on screen, and when each clip last played. The editor has one worker,
    so the chapters come one after another and need no lock."""

    def __init__(self, style, minutes: float, *, seed='', clips: int = 7, full_frame: float | None = None):
        """clips: how many different clips he has. full_frame: the seconds his full-frame turns take (turn_seconds); without it
        the most the style allows is set aside for them, and in a long video little is left for the box."""
        self.style, self.seconds, self.seed, self.clips = style, float(minutes) * 60, str(seed), int(clips)
        self.full = (get(style, 'long.host.full_frame_share', (0.05, 0.10))[1] * self.seconds if full_frame is None else float(full_frame))
        self.box_plays = 0  # Clips the box visits so far need.
        self.seen: list[tuple[float, float]] = []  # When he was on screen so far, turns and visits (video seconds).
        self.uses: dict[str, int] = {}
        self.last: dict[str, float] = {}
        self.deck: list[str] = []
        self.played = 0  # Clips dealt so far (the deck is shuffled anew, seeded, when it runs out).
        self.owed = 0.0  # Box seconds earlier chapters could not place.
        self.last_visit = -1e9  # When the last visit ended, in the video.
        self.notes: list[str] = []
        self.once = False  # A told story: no clip of his a second time in the video.


def box_share_cap(clips: int, runtime: float, full_frame_s: float, *, clip_s: float = CLIP_SECONDS, uses: int = 4) -> float:
    """The largest share of the video the corner box can fill when no clip plays more than uses times: his full-frame turns
    play the same clips, so their seconds come off first."""
    return max(0.0, clips * clip_s * uses - full_frame_s) / max(1.0, runtime)


def _plays(seconds: float) -> int:
    return max(1, math.ceil((seconds - REST) / CLIP_SECONDS))


def box_off(shot: dict, style) -> bool:
    """True for a shot his box must keep off: the evidence itself (a real page, map or newspaper, a real person's photo), a
    card, a held reveal or dread shot, the end."""
    if style is None:
        return False
    real = shot.get('real') if isinstance(shot.get('real'), dict) else {}
    return bool(shot.get('kind') == 'presenter' or shot.get('chill') or shot.get('tail') or shot.get('card') or shot.get('reason')
                or shot.get('burst') or real.get('victim') or real.get('is_person')
                or real.get('kind') in ('portrait', 'document', 'newspaper', 'map'))


def place_box(shots: list[dict], style, state: HostState | None = None, *, start: float = 0.0) -> list[dict]:
    """The shots with 'corner' set: his box comes for visits of 8-25 s, on and off on a cut, and is away the rest of the time.
    start is the chapter's start in the video. How much: the middle of the style's share (12-35% in fear), never more than
    his clips can fill (box_share_cap). A visit starts over ordinary pictures, never over what box_off names, never in the
    first 6 s of the video or over the chapter's best real picture (HO7), and 20 s or more after the last one. The shots come back as they are without a style."""
    if style is None or not shots:
        return shots
    state = state or HostState(style, (shots[-1]['end'] - shots[0]['start']) / 60)
    length = shots[-1]['end'] - shots[0]['start']
    low, high = get(style, 'long.host.box_visible_share', (0.12, 0.35))
    uses = get(style, 'long.host.clip.max_uses_per_video', 4)
    cap = box_share_cap(state.clips, state.seconds, state.full, uses=uses)
    if state.clips < get(style, 'long.host.box_over_25pct_needs_distinct_clips', 0):
        cap = min(cap, 0.25)
    high = min(high, cap)
    share = (low + high) / 2 if high > low else high
    if share < low and not any('his box' in note for note in state.notes):
        state.notes.append(f'The host has only {state.clips} clips, so his box is on screen {share:.0%} of this video ({low:.0%} wanted).')
    # A visit cuts its last clip short, so clips run out before their seconds do: they are counted too, and shared by
    # length; two are kept for the end, so that his last line gets a clip not just seen.
    plays = (state.clips * uses - 2 - math.ceil(state.full / CLIP_SECONDS)) * min(1.0, (start + length) / state.seconds)
    shortest, longest = get(style, 'long.host.box_appearance_s', (8, 25))
    fewest, most = get(style, 'long.host.box_appearances_per_10min', (4, 9))
    hidden = get(style, 'long.host.cold_open_pictures_only_s', 6.0)
    owed = share * length + state.owed
    free = [not box_off(shot, style) and shot.get('corner', True) and start + shot['start'] >= hidden - 1e-6 for shot in shots]
    real = [place for place, shot in enumerate(shots) if isinstance(shot.get('real'), dict)]
    if real:  # The best match, then the longest.
        free[max(real, key=lambda place: (float(shots[place]['real'].get('score') or 0), shots[place]['end'] - shots[place]['start']))] = False
    visits = []
    for first in range(len(shots)):
        for last in range(first, len(shots)):
            if not free[last]:
                break
            seconds = shots[last]['end'] - shots[first]['start']
            if seconds > longest + 1e-6:
                break
            if seconds >= shortest - 1e-6:
                visits.append((first, last, seconds))
    ideal = min(longest, max(shortest + 2, share * 600 / ((fewest + most) / 2)))
    rng = random.Random(f'box:{state.seed}:{round(start, 1)}')
    chosen: list[tuple] = []
    gap = get(style, 'long.host.clip.same_clip_min_gap_s', 60)
    turns = [(start + shot['start'], start + shot['end']) for shot in shots if shot['kind'] == 'presenter']

    def rested(visit) -> bool:
        """Every clip he needs within a minute of this visit can be a different one."""
        begin, end = start + shots[visit[0]]['start'], start + shots[visit[1]]['end']
        near = [*state.seen, *turns, *((start + shots[a]['start'], start + shots[b]['end']) for a, b, _ in chosen)]
        return all(_plays(end - begin) + sum(_plays(b - a) for a, b in near if b > low_ and a < high_) <= state.clips
                   for low_, high_ in ((begin - gap, end), (begin, end + gap)))

    allowed = max(1, round(most * length / 600))
    while visits and len(chosen) < allowed and owed >= shortest * 0.6:
        def cost(visit):
            first, last, seconds = visit
            alone = first == 0 or shots[first - 1]['kind'] != 'presenter'
            alone = alone and (last + 1 >= len(shots) or shots[last + 1]['kind'] != 'presenter')
            middle = (shots[first]['start'] + shots[last]['end']) / 2
            near = min([abs(middle - (shots[a]['start'] + shots[b]['end']) / 2) for a, b, _ in chosen] or [length])
            return abs(seconds - min(ideal, max(shortest, owed))) / ideal + (0.0 if alone else 0.3) - 0.4 * near / length
        fits = [visit for visit in visits if visit[2] <= owed + 4.0
                and state.box_plays + _plays(visit[2]) <= math.ceil(plays) and rested(visit)
                and start + shots[visit[0]]['start'] - state.last_visit >= 20.0
                and all(shots[visit[0]]['start'] - shots[b]['end'] >= 20.0 or shots[a]['start'] - shots[visit[1]]['end'] >= 20.0
                        for a, b, _ in chosen)]
        if not fits:
            break
        best = min(cost(visit) for visit in fits)
        visit = rng.choice([visit for visit in fits if cost(visit) <= best + 0.08])
        chosen.append(visit)
        owed -= visit[2]
        state.box_plays += _plays(visit[2])
    state.owed = max(-longest, min(longest, owed))
    if chosen:
        state.last_visit = start + max(shots[last]['end'] for _, last, _ in chosen)
    state.seen += sorted([*turns, *((start + shots[a]['start'], start + shots[b]['end']) for a, b, _ in chosen)])
    seen = {place for first, last, _ in chosen for place in range(first, last + 1)}
    return [shot if shot['kind'] == 'presenter' else {**shot, 'corner': place in seen} for place, shot in enumerate(shots)]


# ----- his clips -----------------------------------------------------------------------------------------------------------

def host_spans(shots: list[dict]) -> list[tuple[float, float]]:
    """When he can be seen in a chapter, full frame or in his corner, neighbours joined; two full-frame shots in a row (zooms
    cut them) stay two, so that each starts its own clip."""
    spans: list[list[float]] = []
    for before, shot in zip([None, *shots], shots):
        if shot['kind'] == 'presenter' or shot.get('corner', True):
            twice = before is not None and before['kind'] == shot['kind'] == 'presenter'
            if spans and shot['start'] - spans[-1][1] < 1e-3 and not twice:
                spans[-1][1] = shot['end']
            else:
                spans.append([shot['start'], shot['end']])
    return [tuple(span) for span in spans]


def host_clips(shots: list[dict], words: list[dict], clips: dict, style, state: HostState, *, start: float = 0.0,
               lengths: dict | None = None) -> list[tuple[float, str]] | None:
    """presenter.host_schedule's answer, [(start, file)], but only for the seconds he is seen, dealt from one shuffled deck
    for the whole video: no clip more than 4 times, none again within 60 s. None without a style. clips is
    presenter.host_clips(exclude=FEAR_EXCLUDE): {'talk': [...], 'idle': [...]}; he talks while the voice does, and an idle clip
    stands in when no talking one is free. When every clip was seen within the minute, the one unseen for longest plays,
    and state.notes says so."""
    if style is None:
        return None
    kinds = {str(path): kind for kind in ('talk', 'idle') for path in clips.get(kind) or ()}
    if not kinds:
        raise RuntimeError('The host clips are not installed (assets/host/clips).')
    lengths = {str(path): float(value) for path, value in (lengths or {}).items()}
    gap, uses = get(style, 'long.host.clip.same_clip_min_gap_s', 60), 1 if state.once else get(style, 'long.host.clip.max_uses_per_video', 4)
    spoken = [(float(word['start']), float(word['end'])) for word in words]
    schedule: list[tuple[float, str]] = []
    for begin, end in host_spans(shots):
        at = begin
        while at < end - (0.05 if at == begin else REST):
            until = min(end, at + CLIP_SECONDS)
            busy = sum(max(0.0, min(until, b) - max(at, a)) for a, b in spoken) / max(1e-6, until - at)
            want, now = 'talk' if busy >= 0.45 else 'idle', start + at
            if len(state.deck) < len(kinds):  # The next shuffled deck goes under the cards left.
                fresh = sorted(kinds)
                random.Random(f'deck:{state.seed}:{state.played}').shuffle(fresh)
                state.deck += fresh
            free = [path for path in state.deck
                    if state.uses.get(path, 0) < uses and now - state.last.get(path, -1e9) >= gap]
            # The least played of the right kind; one of the other kind once those are two plays ahead, or the talking
            # clips would be used up before the end of the video.
            path = min(free, key=lambda path: state.uses.get(path, 0) + (0 if kinds[path] == want else 1.5), default=None)
            if path is None:
                left = [path for path in kinds if state.uses.get(path, 0) < uses] or list(kinds)
                path = min(left, key=lambda path: (state.last.get(path, -1e9), path))
                state.notes.append(f'A host clip played again after {now - state.last.get(path, now):.0f} s at {now:.0f} s: '
                                   'more clips are needed.')
            state.deck.remove(path)
            state.uses[path], state.last[path] = state.uses.get(path, 0) + 1, now
            state.played += 1
            schedule.append((round(at, 4), path))
            at += max(0.5, lengths.get(path, CLIP_SECONDS))
    return schedule or [(0.0, sorted(kinds)[0])]  # He is not seen: the renderer still wants one clip.


def zooms(shots: list[dict], style, *, turn: int = 0, words=()) -> list[dict]:
    """The full-frame shots with 'zoom' 1.0 and 1.12 in turn, so two turns never look like one jump cut. turn: how many the
    earlier chapters had. words (chapter time): a turn over 4.9 s is cut where a sentence ends inside it, and the second part
    is closer (HO2, HO5). Call it before host_clips, which gives each part its own clip."""
    sizes = get(style, 'long.host.framings')
    if not sizes:
        return shots
    longest = get(style, 'long.host.full_frame_turn_s', (3.0, 4.9))[1]
    out = []
    for shot in shots:
        if shot['kind'] != 'presenter':
            out.append(shot)
            continue
        parts = [shot]
        if shot['end'] - shot['start'] > longest + 0.3:
            rows = [word for word in words or () if shot['start'] < float(word['start']) < shot['end']]
            # Two frames before the next sentence, and never inside the last word of the one before.
            marks = [min(float(after['start']), max(float(word['end']), float(after['start']) - 0.08)) for word, after in zip(rows, rows[1:])
                     if str(word['word']).rstrip('"\'”’)').endswith(('.', '!', '?', '…'))]
            marks = [round(round(mark * 30) / 30, 4) for mark in marks if mark - shot['start'] >= 1.2 and shot['end'] - mark >= 1.2]
            if marks:
                middle = (shot['start'] + shot['end']) / 2
                cut = min(marks, key=lambda mark: abs(mark - middle))
                parts = [{**shot, 'end': cut}, {**shot, 'start': cut}]
        for part in parts:
            out.append({**part, 'zoom': sizes[turn % len(sizes)]})
            turn += 1
    return out
