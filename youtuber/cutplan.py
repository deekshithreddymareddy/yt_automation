"""The cut planner (EDIT_HOOKS.md H1; rules SL1-SL8, CT1-CT10, HD1-HD8, RV3, RV4 of EDIT_STYLE.md).

One picture per sentence, every time, is the first thing that made our first long video read as a machine. This module
decides where the picture changes in one chapter from what is said and how tense it is: some cuts on a sentence, some
on a phrase inside it, fast in the hook and in a run-up, slow in a build, one held picture on a payoff line.

    style = editstyle.load(genre_key)            # once a run
    state = new_state()                          # once a run: what the chapters before this one already used
    cuts = cut_plan(lines, words, owners, segments, card=, duration=, style=style, state=state, ...)
    shots = shots_from_cuts(cuts, plan, lines, pictures, ...)

It is pure (no files, no video) and the same seed always gives the same cuts. With style=None both the planner and
measure's caller are switched off: cut_plan returns None and the old code runs.
"""
from __future__ import annotations

import math
import random
import re
import statistics

import numpy as np

from kinds import PAGE_SAID
from youtuber.editstyle import get

FPS = 30
VARIANTS = 160  # Plans tried for a chapter (other waves, other costs); the one nearest the targets is kept.
CLAUSE_END = re.compile(r"[,;:\u2014\u2013]['\"\u2019\u201d)]*$")
ELLIPSIS = re.compile(r"(\.\.\.|\u2026)['\"\u2019\u201d)]*$")
QUESTION = re.compile(r"\?['\"\u2019\u201d)]*\s*$")
# A new idea often starts on one of these: the places an editor cuts inside a sentence that has no comma.
JOINS = frozenset('and but so then that which who whose where when while because before after as if with without from '
                  'under over above below behind beyond beneath toward towards into onto across through along between '
                  'until near beside inside outside around about'.split())
SMALL = frozenset('a an the of in on at to by for or his her their its was were is are be been had has have not'.split())
SOURCES = ('ai_still', 'stock', 'real_photo', 'person', 'page', 'map', 'host')
NO_BURST = ('person', 'page', 'map', 'host')  # Never flashed past: they are promised time (SL6, HD7).
REAL = ('real_photo', 'person', 'page', 'map', 'stock')
CAP_KEY = {'ai_still': 'ai_still', 'stock': 'stock', 'host': 'host_full'}


def snap(seconds: float) -> float:
    """On the 30 fps frame grid (the same rounding as footage.snap)."""
    return round(round(seconds * FPS) / FPS, 4)


def new_state() -> dict:
    """What earlier chapters of the same video used: passed to every cut_plan call of a run, in chapter order."""
    return {'bursts': [], 'run_up': False, 'dread': [], 'lengths': [], 'at_sentence': 0, 'cuts': 0, 'points': []}


# ----- quiet moments in the voice ---------------------------------------------------------------------------

def quiet_spans(samples, rate: int, *, window: float = 0.04, below_db: float = 12.0) -> list[tuple[float, float]]:
    """The stretches of a voice recording where nothing is said: 40 ms windows at least 12 dB under the speech
    around them (the 75th percentile of the second before and after). (start, end) in seconds of the recording."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hop, wide = max(1, rate // 100), max(1, round(rate * window))
    if len(audio) < wide * 3:
        return []
    # Rumble (music, room) does not count as speech: take a short moving average away, a plain high-pass near 150 Hz.
    short = max(1, rate // 330)
    total = np.concatenate([[0.0], np.cumsum(audio, dtype=np.float64)])
    low = (total[short:] - total[:-short]) / short
    low = np.pad(low, (short // 2, len(audio) - len(low) - short // 2), mode='edge')
    power = np.concatenate([[0.0], np.cumsum((audio - low) ** 2, dtype=np.float64)])
    starts = np.arange(0, len(audio) - wide, hop)
    level = 10 * np.log10((power[starts + wide] - power[starts]) / wide + 1e-10)
    padded = np.pad(level, 100, mode='edge')
    around = np.percentile(np.lib.stride_tricks.sliding_window_view(padded, 201), 75, axis=1)[:len(level)]
    still = np.concatenate([[False], (level <= around - below_db) | (level < -62), [False]])
    edges = np.flatnonzero(still[1:] != still[:-1])
    return [(round(float(a) * hop / rate, 3), round(float((b - 1) * hop + wide) / rate, 3))
            for a, b in zip(edges[::2], edges[1::2])]


def retime(words: list[dict], spans, *, reach: float = 1.0) -> list[dict]:
    """The words with better times: a line's own times are estimates (its words spread over its length), off by up to
    a second in a long line. The pauses the voice makes at its commas are found in the recording and the words between
    them moved to fit. Line starts and ends stay as they are (they are exact). spans: quiet_spans of the recording.
    Words that were heard ('exact', voice.heard_words) stay where they are: measured against a recogniser on two videos (29 December 2026) they
    were right to 0.01 s, and this step had made half of them late by more than 0.25 s, the captions and the names with them."""
    out = [dict(word) for word in words]
    lines: dict[int, list[dict]] = {}
    for word in out:
        lines.setdefault(int(word.get('line', 0)), []).append(word)
    for mine in lines.values():
        if all(word.get('exact') for word in mine):
            continue
        stops = [n for n in range(1, len(mine)) if re.search(r"[,;:.!?\u2014\u2013\u2026]['\"\u2019\u201d)]*$", mine[n - 1]['word'])]
        first, last = float(mine[0]['start']), float(mine[-1]['end'])
        rests = [(a, b) for a, b in spans if b - a >= 0.12 and a > first + 0.15 and b < last - 0.1]
        if not stops or not rests:
            continue
        # The cheapest way to give the punctuation its pauses, in order: near the estimate, and long.
        best: dict[int, tuple[float, tuple]] = {-1: (0.0, ())}
        for stop in stops:
            following = {place: (cost + 0.45, chain) for place, (cost, chain) in best.items()}
            for place, (a, b) in enumerate(rests):
                away = abs((a + b) / 2 - (float(mine[stop - 1]['end']) + float(mine[stop]['start'])) / 2)
                if away > reach:
                    continue
                price = away - 1.5 * min(0.4, b - a)
                for earlier, (cost, chain) in best.items():
                    if earlier < place and (place not in following or cost + price < following[place][0]):
                        following[place] = (cost + price, chain + ((stop, a, b),))
            best = following
        anchors = min(best.values())[1]
        # Between two found pauses the words keep their shares of the time.
        edges = [(0, first, first)] + list(anchors) + [(len(mine), last, last)]
        for (begin, _, begin_at), (stop, stop_at, _) in zip(edges, edges[1:]):
            group = mine[begin:stop]
            if not group or stop_at - begin_at < 0.05 * len(group):
                continue
            low, high = float(group[0]['start']), float(group[-1]['end'])
            scale = (stop_at - begin_at) / max(1e-6, high - low)
            for word in group:
                word['start'], word['end'] = (round(begin_at + (float(word[key]) - low) * scale, 3) for key in ('start', 'end'))
    return out


GAP_MIN = {'word': 0.14, 'phrase': 0.12, 'name': 0.12, 'clause': 0.12, 'sentence': 0.0}
# How long a quiet stretch must be to count as a gap between words, not a closed consonant inside one. Measured on the
# first video against a speech recogniser: of the stretches under 0.09 s more than half were inside a word, of those
# of 0.12 s and over 1 in 25.


def quiet_near(spans, at: float, within: float = 0.25, *, land: bool = False, shortest: float = 0.0) -> float | None:
    """A quiet moment of `shortest` seconds or more within `within` seconds of at, or None. The longer stretch wins over a
    slightly nearer one: a real gap between words is longer than the closed consonant inside one. land gives the end of
    the stretch (the next word's first frame), otherwise the cut sits inside it, at most two frames before the next word."""
    best = None
    for start, end in spans or ():
        if end < at - within or start > at + within or end - start < shortest - 1e-6:
            continue
        distance = max(0.0, start - at, at - end)
        score = distance - 0.8 * min(0.3, end - start)
        if best is None or score < best[0]:
            best = (score, start, end)
    if best is None:
        return None
    _, start, end = best
    middle = (start + end) / 2
    return end - 0.5 / FPS if land else max(middle, end - 0.02 - 2 / FPS)


# ----- what kind of moment it is ----------------------------------------------------------------------------

def sections(lines: list[dict], owners: list[int], segments: list[dict], *, card: float, duration: float,
             number: int = 1, first: bool = False, turn: float | None = None, hook_s: float = 30.0) -> list[dict]:
    """The chapter's tension map: [{'start', 'end', 'name'}] in chapter seconds, without gaps. hook (the first
    chapter up to its turn, 30 s at most), dread (beat 'tension'), reveal, setup (calm in chapters 1-2 and in the
    first 15% of a later one), evidence (any other calm)."""
    spans = []
    for index, line in enumerate(lines):
        beat = str((segments[owners[index]] or {}).get('beat') or 'calm') if owners[index] < len(segments) else 'calm'
        start = 0.0 if index == 0 else card + float(line['start'])
        name = {'tension': 'dread', 'reveal': 'reveal'}.get(beat)
        if name is None:
            name = 'setup' if number <= 2 or (start - card) < 0.15 * (duration - card) else 'evidence'
        spans.append({'start': start, 'name': name, 'segment': owners[index]})
    if first:
        until = min(hook_s, turn if turn else hook_s)
        spans = [{**span, 'name': 'hook'} if span['start'] < until else span for span in spans]
    for span, after in zip(spans, spans[1:] + [None]):
        span['end'] = after['start'] if after else duration
    return spans


def _section_at(spans: list[dict], at: float) -> dict:
    found = spans[0]
    for span in spans:
        if span['start'] <= at + 0.65:  # A cut a little before a line already belongs to it.
            found = span
    return found


def _along(spans: list[dict], at: float) -> float:
    """How far through its passage (neighbouring lines of one kind) a moment is, 0 to 1."""
    here = _section_at(spans, at)
    place = spans.index(here)
    low = high = place
    while low and spans[low - 1]['name'] == here['name'] and spans[low - 1]['segment'] == here['segment']:
        low -= 1
    while high + 1 < len(spans) and spans[high + 1]['name'] == here['name'] \
            and spans[high + 1]['segment'] == here['segment']:
        high += 1
    start, end = spans[low]['start'], spans[high]['end']
    return min(1.0, max(0.0, (at - start) / max(1e-6, end - start)))


def pace(style: dict, name: str, along: float) -> float:
    """Cuts a minute wanted at this point. The hook starts at its fastest and settles; a build starts slow and
    quickens toward what it leads to; the rest sits in the middle of its range."""
    low, high = get(style, f'long.pace.sections.{"evidence" if name == "reveal" else name}.cuts_per_min', [11, 15])
    if name == 'hook':
        return high - (high - low) * along
    if name in ('dread', 'reveal'):
        return low + (high - low) * along
    return (low + high) / 2


def list_items(text: str) -> list[str]:
    """The items of a spoken list ('rockets, nuclear tests, spies, ball lightning'): three or more short things side
    by side. [] when the sentence is no list or names people (they are never flashed past, SL6)."""
    body = re.sub(r'\s+', ' ', text).strip()
    body = body.split(':', 1)[1] if ':' in body else body
    parts = [part.strip(' .!?\u2026') for part in re.split(r',\s*(?:and\s+|or\s+)?|\s+and\s+|;\s*', body)]
    parts = [part for part in parts if part]
    if ':' not in text and not re.search(r',?\s(and|or)\s[^,]+$', body):
        return []  # 'Nine trails left the tent, on foot, most without boots' is one thought, not a list.
    if len(parts) < 3 or any(len(part.split()) > 5 for part in parts):
        return []
    if ':' not in text and re.search(r'\b(was|were|is|are|be|been|felt|looked|seemed|grew)\s+\S+$', parts[0]):
        return []  # 'He was cold, tired and hungry': nothing to show.
    if any(word[:1].isupper() for number, part in enumerate(parts)
           for place, word in enumerate(part.split()) if number or place or ':' in text):
        return []
    return parts


MONTHS = frozenset('january february march april may june july august september october november december'.split())
# What a sentence may start with without naming anyone.
OPENERS = SMALL | JOINS | MONTHS | frozenset(
    'i they we you it its this these those there their our your my all both some many most few none no nothing nobody someone '
    'somebody something everything everyone each every one two three four five six seven eight nine ten eleven twelve what why how '
    'yet still even only just now later soon today tonight once again never always maybe perhaps instead inside outside here '
    'days weeks hours minutes years somehow suddenly footprints tracks boots clothes police investigators searchers'.split())
SOMEONE = re.compile(r"\b(he|she|him|her|his|hers|himself|herself|body|bodies|corpses?|died|dead|deaths?|killed|murdered|grave|victims?)\b", re.I)


def names_someone(text: str) -> bool:
    """Whether a payoff line is about a real person, by name, as he or she, or as a death: no quick shots before it (RV3).
    A first word that is no ordinary opener counts as a name: a run-up lost costs little, one before a victim is cheap."""
    if SOMEONE.search(text):
        return True
    words = re.findall(r"[A-Za-z][\w'\u2019-]*", text)
    bare = [re.split(r"['\u2019]", word)[0] for word in words]
    return any(word[0].isupper() and word != 'I' and word.lower() not in MONTHS and (place or word.lower() not in OPENERS)
               for place, word in enumerate(bare))


# ----- the places a cut may go --------------------------------------------------------------------------------

def _candidates(lines, words, *, card, spans, rules, rng, hosted=False) -> tuple[list[dict], list[dict]]:
    """(nodes, gaps): every place the plan may cut, and every word gap (used by the quick runs and the holds' ends).
    Times are final: the lead of a cut on a line is already in them."""
    within = float(get(rules, 'inner_cut_quiet_within_s', 0.25))
    cost = {'sentence': 0.0, 'clause': 0.10, 'word_gap': 0.30, **get(rules, 'boundary_cost', {})}
    lead_low, lead_high = (frames / FPS for frames in get(rules, 'on_line_lead_frames', [2, 4]))
    early = get(rules, 'picture_leads', {})
    after_question = float(get(rules, 'hold_after_question_s', 0.4))
    nodes, gaps = [], []
    by_line: dict[int, list[dict]] = {}
    for word in words:
        by_line.setdefault(int(word.get('line', 0)), []).append(word)

    def place(word, before, kind, line, price) -> dict | None:
        held = bool(ELLIPSIS.search(before['word']))
        estimate = float(word['start'])
        if spans is not None:
            at = quiet_near(spans, estimate, within, land=held, shortest=GAP_MIN[kind])
            if at is None:
                return None  # Nothing quiet near the estimated time: a cut there would land inside a word.
        elif held or estimate - float(before['end']) < 0.04:
            at = estimate
        else:
            at = max((float(before['end']) + estimate) / 2, estimate - 2 / FPS)
        return {'t': card + at, 'kind': kind, 'line': line, 'cost': price, 'mode': kind}

    for index, line in enumerate(lines):
        start, end = float(line['start']), float(line['end'])
        before = lines[index - 1] if index else None
        gap = start - float(before['end']) if before else 9.0
        lead, mode = rng.uniform(lead_low, lead_high), 'on_line'
        if before is not None:
            asked = QUESTION.search(before['text'])
            if ELLIPSIS.search(before['text']):
                lead = 0.0  # The picture holds through the held breath; the cut lands with the reveal (CT10).
            elif gap >= float(early.get('needs_pause_s', 0.75)) and rng.random() < 0.6:
                lead, mode = rng.uniform(*early.get('lead_s', [0.3, 0.6])), 'lead'
            room = gap - (after_question if asked else 0.06)
            lead = min(lead, max(0.0, room))  # At the latest on the word's first frame, never inside it.
            crowded = asked and room < -1e-6  # The answer comes at once: better no cut here at all (CT10).
        if index:
            nodes.append({'t': card + start - lead, 'kind': 'sentence', 'line': index,
                          'cost': cost['sentence'] + (1.0 if crowded else 0.0), 'mode': mode})
        elif card > 0 and not hosted:
            nodes.append({'t': card + max(0.0, start - lead), 'kind': 'sentence', 'line': 0, 'cost': 0.05, 'mode': 'on_line'})
        mine = by_line.get(index, [])
        inner = []
        for number in range(1, len(mine)):
            word, prior = mine[number], mine[number - 1]
            if float(word['start']) - start < 0.55 or end - float(word['start']) < 0.45:
                continue
            clean = re.sub(r"[^A-Za-z0-9'-]", '', word['word'])
            earlier = re.sub(r"[^A-Za-z0-9'-]", '', prior['word']).lower()
            kind, price = 'word', cost['word_gap']
            if ELLIPSIS.search(prior['word']) or CLAUSE_END.search(prior['word']) or re.search(r'[.!?]$', prior['word']):
                kind, price = 'clause', cost['clause']
            elif clean.lower() in JOINS and earlier not in JOINS and number >= 3 and len(mine) - number >= 3:
                kind, price = 'phrase', (cost['clause'] + cost['word_gap']) / 2
            elif clean[:1].isupper() and not prior['word'][:1].isupper() and number >= 3 and len(mine) - number >= 2:
                kind, price = 'name', (cost['clause'] + cost['word_gap']) / 2  # The name as it is said (CT5).
            node = place(word, prior, kind, index, price)
            if node is None or not (card + start + 0.45 <= node['t'] <= card + end - 0.35):
                continue
            node['weak'] = earlier in SMALL  # 'the | tent': a gap no editor would choose.
            gaps.append(node)
            if kind != 'word':
                inner.append(node)
        # A long stretch without a comma or a joining word: the word gap nearest its middle.
        edges = [card + start] + [node['t'] for node in inner] + [card + end]
        for a, b in zip(edges, edges[1:]):
            if b - a > 4.0:
                free = [node for node in gaps if node['line'] == index and node['kind'] == 'word' and not node['weak']
                        and a + 1.0 < node['t'] < b - 1.0]
                if free:
                    inner.append(min(free, key=lambda node: abs(node['t'] - (a + b) / 2)))
        inner += _rescue(line, mine, [card + start] + sorted(node['t'] for node in inner) + [card + end], index, card=card,
                         spans=spans)
        nodes += inner
    return _spread(nodes), _spread(gaps, 0.12)


def _rescue(line, words, edges, index, *, card, spans, longest: float = 5.0) -> list[dict]:
    """Places for a stretch over `longest` seconds without a single good one, so that no picture is stuck past its cap: the
    longest quiet moment near its middle, else the estimated gap between two words there. Dear, so only taken in need."""
    out, held = [], [(float(a['end']), float(b['start'])) for a, b in zip(words, words[1:]) if ELLIPSIS.search(a['word'])]
    todo = list(zip(edges, edges[1:]))
    while todo:
        a, b = todo.pop()
        if b - a <= longest:
            continue
        middle, best = (a + b) / 2, None
        for start, end in spans or ():
            at = card + max((start + end) / 2, end - 0.02 - 2 / FPS)
            if end - start >= 0.06 and a + 1.0 < at < b - 1.0:
                score = abs(at - middle) - 8 * min(0.3, end - start)
                if best is None or score < best[0]:
                    best = (score, at, 0.6)
        if best is None:
            for before, word in zip(words, words[1:]):
                at = card + float(word['start'])
                if a + 1.0 < at < b - 1.0 and not any(low - 0.05 < at - card < high + 0.05 for low, high in held):
                    weak = re.sub(r'\W', '', before['word']).lower() in SMALL
                    score = abs(at - middle) + (1.0 if weak else 0.0)
                    if best is None or score < best[0]:
                        best = (score, at, 0.9)
        if best is None:
            continue
        at = best[1]
        out.append({'t': at, 'kind': 'word', 'line': index, 'cost': best[2], 'mode': 'word'})
        todo += [(a, at), (at, b)]
    return out


def _all_words(lines, words) -> list[dict]:
    """The words, with estimates (by length, over the line's time) for every line that has none."""
    known = {int(word.get('line', 0)) for word in words or ()}
    out = [dict(word) for word in words or ()]
    for index, line in enumerate(lines):
        said = re.findall(r'\S+', str(line['text']))
        if index in known or not said:
            continue
        at, whole = float(line['start']), sum(len(word) + 2 for word in said)
        for word in said:
            share = (len(word) + 2) / whole * (float(line['end']) - float(line['start']))
            out.append({'word': word, 'start': at, 'end': at + 0.9 * share, 'line': index})
            at += share
    return out


def _spread(nodes: list[dict], apart: float = 0.3) -> list[dict]:
    """In order, on the frame grid, and never two places for one gap: the cheaper of two that nearly touch stays."""
    kept: list[dict] = []
    for node in sorted(nodes, key=lambda node: (node['t'], node['cost'])):
        node = {**node, 't': snap(node['t'])}
        if kept and node['t'] - kept[-1]['t'] < apart:
            if node['cost'] < kept[-1]['cost']:
                kept[-1] = node
            continue
        kept.append(node)
    return kept


# ----- fixed blocks: a reveal's hold, a quick run, a planned slow hold ---------------------------------------

def _quick_run(nodes, start, end, *, low, high, shots, wants=None) -> list[dict] | None:
    """A chain of `shots` (least, most) quick shots from start to end on the given places, each low..high seconds."""
    inside = [node for node in nodes if start + low - 1e-6 <= node['t'] <= end - low + 1e-6]
    best: dict[tuple[int, int], tuple[float, tuple]] = {(-1, 0): (0.0, ())}
    want = wants or (low + high) / 2 * 0.95
    for place, node in enumerate(inside):
        for (earlier, count), (cost, chain) in list(best.items()):
            length = node['t'] - (start if earlier < 0 else inside[earlier]['t'])
            if low - 1e-6 <= length <= high + 1e-6 and count + 1 < shots[1]:
                total = cost + ((length - want) / want) ** 2 + (0.5 if node.get('weak') else 0.0)
                if (place, count + 1) not in best or total < best[(place, count + 1)][0]:
                    best[(place, count + 1)] = (total, chain + (place,))
    ends = [(cost, chain) for (earlier, count), (cost, chain) in best.items()
            if count + 1 >= shots[0] and earlier >= 0 and low - 1e-6 <= end - inside[earlier]['t'] <= high + 1e-6]
    return [inside[place] for place in min(ends)[1]] if ends else None


def _reveal_blocks(moments, nodes, gaps, lines, *, card, duration, style, state, quiet, sources) -> list[dict]:
    """The held picture of every beat that gets one, and the quick shots before the one beat that has them."""
    after_low, after_high = get(style, 'long.reveal.hold.to_s_after_P', [2.5, 4.0])
    longest = float(get(style, 'long.reveal.hold.max_s', 10.0))
    burst = get(style, 'long.reveal.burst_before', {})
    blocks, texts = [], [str(line['text']) for line in lines]
    keep = []
    for moment in sorted(moments, key=lambda row: float(row['P'])):
        row = moment.get('treatment')
        elements = row.get('elements', ()) if isinstance(row, dict) else None
        if elements is not None and 'hold' not in elements:
            continue  # H17b gave this beat something else: the pause alone, thinner music, plain delivery.
        keep.append(moment)
    chosen = None  # The one beat a video with quick shots before it.
    if not state['run_up'] and int((burst.get('shots') or [0, 0])[1]) > 0:
        def allowed(moment) -> bool:
            row = moment.get('treatment')
            if isinstance(row, dict) and 'burst' in row and not row['burst']:
                return False
            line = min(range(len(lines)), key=lambda n: abs(card + float(lines[n]['start']) - float(moment['start'])))
            victim = moment.get('victim')  # Nobody said: the line's own words decide, also when the row asks for a burst.
            return not (names_someone(texts[line]) if victim is None else victim)
        chosen = next((moment for moment in keep if allowed(moment)), None)
    for moment in keep:
        begin = next((node for node in nodes if node['kind'] == 'sentence'
                      and abs(node['t'] - float(moment['start'])) < 0.65), None)
        if begin is None and float(moment['start']) > 1.0:
            continue
        start = begin['t'] if begin else 0.0
        P = float(moment['P'])
        if P + after_low - start > longest:  # A payoff line too long for one held picture: its last part is held.
            late = [node for node in nodes + gaps if P + after_low - longest <= node['t'] <= P - 2.0 and not node.get('weak')]
            if late:
                begin = min(late, key=lambda node: node['t'])
                start = begin['t']
                if not any(abs(node['t'] - start) < 1e-6 for node in nodes):
                    nodes.append(begin)
        low, high = min(duration, P + after_low), min(duration, P + after_high, start + longest)
        if low >= duration - 1.0:
            ends = [duration]
        else:
            ends = [node['t'] for node in nodes if low - 1e-6 <= node['t'] <= high + 1e-6]
            ends += [node['t'] for node in gaps if low - 1e-6 <= node['t'] <= high + 1e-6 and not node.get('weak')]
            if not ends:  # No good gap there: the longest quiet moment of the window, else the nearest place after it.
                still = [(b - a, card + (a + b) / 2) for a, b in quiet or () if b - a >= 0.08
                         and low <= card + (a + b) / 2 <= high]
                later = [node['t'] for node in nodes + gaps if P + 0.8 <= node['t'] <= start + longest]
                ends = [snap(max(still)[1])] if still else \
                    [min(later, key=lambda at: (at - low) if at >= low else 4 * (low - at))] if later else [snap(high)]
        block = {'start': start, 'ends': sorted(set(ends)), 'reason': 'reveal', 'inner': [], 'section': 'reveal',
                 'want': P + (after_low + after_high) / 2 - start}
        if blocks and block['start'] < blocks[-1]['ends'][-1]:
            blocks[-1]['ends'] = [at for at in blocks[-1]['ends'] if at <= start] or [start]
        if moment is chosen:
            window = float(burst.get('window_s', 4.6))
            shot_low, shot_high = burst.get('shot_s', [0.8, 1.5])
            places = _spread([node for node in nodes + gaps if start - window - 1.0 < node['t'] < start
                              and sources[node['line']] not in NO_BURST], 0.12)
            shown = [node for node in nodes if node['t'] < start and sources[node['line']] in NO_BURST]
            wall = max((node['t'] for node in shown), default=-1.0)  # The run begins after the last of these.
            for opening in sorted(places, key=lambda node: (node.get('kind') != 'sentence', abs(start - node['t'] - window))):
                if not 2.6 <= start - opening['t'] <= window + 0.9 or opening.get('weak') or opening['t'] < wall:
                    continue
                if blocks and opening['t'] < blocks[-1]['ends'][-1]:
                    continue
                run = next((found for slack in (1.0, 1.25) if (found := _quick_run(
                    places, opening['t'], start, low=shot_low / slack, high=shot_high * slack + 0.05,
                    shots=burst.get('shots', [3, 6])))), None)
                if run:
                    if not any(abs(node['t'] - opening['t']) < 1e-6 for node in nodes):
                        nodes.append(opening)
                    blocks.append({'start': opening['t'], 'ends': [start], 'inner': run, 'burst': True, 'reason': None,
                                   'section': 'reveal'})
                    state['run_up'] = True
                    break
        blocks.append(block)
    nodes.sort(key=lambda node: node['t'])
    return blocks


def _free(blocks, start, end) -> bool:
    return all(end <= block['start'] + 1e-6 or start >= block['ends'][-1] - 1e-6 for block in blocks)


def _list_blocks(lines, nodes, gaps, blocks, *, card, duration, style, state, offset, extras, sources) -> list[dict]:
    """A quick run of pictures over a spoken list, one shot an item (SL6), when the ration allows it. extras: how many
    pictures of its own a line has ({line: count}); None plans the run and leaves the pictures to the caller."""
    rule = get(style, 'long.pace.burst', {})
    every = float((rule.get('every_s') or [120])[0])
    most = float(rule.get('per_10min_max', 5))
    low, high = rule.get('shot_s', [0.6, 1.5])
    out = []
    for index, line in enumerate(lines):
        items = list_items(line['text'])
        if not items or sources[index] in NO_BURST or (extras is not None and extras.get(index, 0) < min(3, len(items))):
            continue
        at = offset + card + float(line['start'])
        used = state['bursts'] + [offset + block['start'] for block in out]
        recent = [t for t in used if at - t < 600]
        if len(recent) >= most or any(abs(at - t) < every for t in used):
            continue
        places = sorted([node for node in gaps if node['line'] == index], key=lambda node: node['t'])
        breaks = [node for node in places if node['kind'] == 'clause']
        if ':' in line['text']:
            head = len(re.findall(r'\S+', line['text'].split(':', 1)[0]))
            share = head / max(1, len(line['text'].split()))
            guess = card + line['start'] + share * (line['end'] - line['start'])
            opening = min(breaks, key=lambda node: abs(node['t'] - guess), default=None)
        else:
            opening = next((node for node in nodes if node['kind'] == 'sentence' and node['line'] == index), None)
        after = next((node['t'] for node in nodes if node['kind'] == 'sentence' and node['line'] == index + 1), duration)
        if opening is None or not _free(blocks + out, opening['t'], after):
            continue
        # One shot an item: the places after the commas; the last shot runs to the next line, over the pause.
        inner = []
        for node in breaks:
            if node['t'] - (inner[-1] if inner else opening)['t'] >= low and node['t'] <= after - low:
                inner.append(node)
        lengths = [b - a for a, b in zip([opening['t']] + [n['t'] for n in inner], [n['t'] for n in inner] + [after])]
        if len(lengths) < 3 or max(lengths[:-1]) > high + 0.4 or lengths[-1] > high + 0.9:
            continue
        if not any(abs(node['t'] - opening['t']) < 1e-6 for node in nodes):
            nodes.append(opening)
            nodes.sort(key=lambda node: node['t'])
        out.append({'start': opening['t'], 'ends': [after], 'inner': inner, 'burst': True, 'reason': None, 'section': None})
    return out


def _dread_blocks(lines, nodes, blocks, spans, *, sources, style, state, offset, seconds, rng) -> list[dict]:
    """The slow holds a fear video plans (HD8): 8-10 s on a real or moving picture inside a build."""
    rule = get(style, 'long.holds.planned_dread_holds')
    if not rule:
        return []
    low, high = rule.get('s', [8.0, 10.0])
    apart = 600.0 / max(1.0, float(rule.get('per_10min_min', 2)) + 1)
    out = []
    for index, line in enumerate(lines):
        if sources[index] not in rule.get('on', ()):
            continue
        begin = next((node for node in nodes if node['kind'] == 'sentence' and node['line'] == index), None)
        if begin is None or _section_at(spans, begin['t'])['name'] != 'dread':
            continue
        used = state['dread'] + [offset + block['start'] for block in out]
        if any(abs(offset + begin['t'] - t) < apart for t in used):
            continue
        ends = [node['t'] for node in nodes if low <= node['t'] - begin['t'] <= high
                and _section_at(spans, node['t'] - 1.0)['name'] == 'dread'
                and (seconds.get(index) is None or node['t'] - begin['t'] <= seconds[index] - 0.5)]
        ends = [at for at in ends if _free(blocks + out, begin['t'], at)]
        if ends:
            out.append({'start': begin['t'], 'ends': ends, 'inner': [], 'reason': 'dread', 'section': 'dread',
                        'want': rng.uniform(low, high)})
    return out


# ----- the plan -------------------------------------------------------------------------------------------------

def _solve(nodes, blocks, spans, *, duration, style, sources, first, tune, seconds, relax=0) -> list[tuple] | None:
    """The cheapest way through the chapter: [(node, end, block or None)]. A dynamic programme over the places."""
    phase, period, jitter, bias, weight = (tune[key] for key in ('phase', 'period', 'jitter', 'bias', 'weight'))
    offset, depth = tune['offset'], tune['depth']
    opening = get(style, 'long.pace.opening', {}) if first else {}
    caps, reasons = get(style, 'long.holds.cap_without_reason_s', {}), get(style, 'long.holds.cap_with_reason_s', {})
    whole = float(get(style, 'long.cut.split_sentence_over_s', 4.5))
    starts = {round(block['start'], 4): block for block in blocks}
    inside = [node for node in nodes
              if not any(block['start'] + 1e-6 < node['t'] < block['ends'][-1] - 1e-6
                         and not any(abs(node['t'] - at) < 1e-6 for at in block['ends']) for block in blocks)]
    places = [{'t': 0.0, 'kind': 'sentence', 'line': 0, 'cost': 0.0, 'mode': 'card'}] + \
             [node for node in inside if 0.3 < node['t'] < duration - 0.3]
    known = {round(node['t'], 4) for node in places}
    for block in blocks:  # A hold may end on a word gap that is no ordinary place to cut.
        for at in block['ends']:
            if round(at, 4) not in known and at < duration - 0.3:
                line = max((node['line'] for node in nodes if node['t'] <= at), default=0)
                places.append({'t': at, 'kind': 'word', 'line': line, 'cost': 0.2, 'mode': 'word'})
                known.add(round(at, 4))
    places.sort(key=lambda node: node['t'])
    times = [node['t'] for node in places] + [duration]
    count = len(places)
    best, back = [math.inf] * (count + 1), [None] * (count + 1)
    best[0] = 0.0
    block_starts = sorted(block['start'] for block in blocks)
    line_starts = [span['start'] for span in spans]
    least = get(style, 'long.holds.real_min_s', {'person': 2.5, 'page': 3.5})
    real_starts = [(start, 0.4 if source == 'stock' else 1.2) for start, source in zip(line_starts, sources) if source in REAL]
    for i in range(count):
        if best[i] == math.inf:
            continue
        node, at = places[i], times[i]
        block = starts.get(round(at, 4))
        if block is not None:
            for j in range(i + 1, count + 1):
                if any(abs(times[j] - end) < 1e-3 for end in block['ends']):
                    want = block.get('want')
                    price = best[i] + (0.0 if want is None else ((times[j] - at - want) / want) ** 2)
                    if j < count:
                        price += places[j]['cost']
                    if price < best[j]:
                        best[j], back[j] = price, (i, block)
            continue
        barrier = next((start for start in block_starts if start > at + 1e-6), math.inf)
        name = _section_at(spans, at)['name']
        section = 'evidence' if name == 'reveal' else name
        shortest = float(get(style, f'long.pace.sections.{section}.min_shot_s', 1.2)) * (0.6 if relax else 1.0)
        source = _source(sources, node)
        cap = float(caps.get(CAP_KEY.get(source, 'real_photo'), 8.0))
        if source == 'host' and not (i == 0 and places[0]['mode'] == 'card' and tune['card']):
            cap = min(cap, float((get(style, 'long.host.full_frame_turn_s') or [3.0, cap])[1]))  # One clip of his.
        if source == 'page':
            cap = float(reasons.get('document', 10.0))
        elif name == 'dread':  # In a build the reason is 'dread': longer, but not for a painted picture.
            cap = float(reasons.get('dread_ai_still' if source == 'ai_still' else 'dread', cap))
            cap = min(cap, 8.0)  # Over 8 s only as one of the planned holds.
        if first and i == 0:
            cap = min(cap, float(opening.get('first_shot_max_s', 4.0)))
        elif first and at < 30:
            cap = min(cap, float(opening.get('first_30s_longest_s', 5.0)))
        if source == 'stock' and seconds.get(node['line']) is not None:
            cap = min(cap, max(2.0, float(seconds[node['line']])))  # A clip that is over stands still.
        reach = cap * {0: 1.0, 1: 1.0, 2: 1.5}.get(relax, 4.0)  # Past its cap only where nothing else is left, and dear.
        # How long this shot should be: the section's pace in a slow wave, never one number (SL5).
        wave = 1 + depth * math.sin(2 * math.pi * (offset + at) / period + phase) + jitter[i % len(jitter)]
        want = min(60.0 / pace(style, name, _along(spans, at)) * wave * tune['tempo'], cap * 0.97)
        real = float(least.get(source, 0.0)) if node['kind'] == 'sentence' or source != 'host' else 0.0
        for j in range(i + 1, count + 1):
            length = times[j] - at
            if times[j] > barrier + 1e-6 or length > reach + 1e-6:
                break
            if length < shortest - 1e-6:
                continue
            price = best[i] + weight * math.log(length / want) ** 2
            if length < real:
                price += 3.0
            if length > cap + 1e-6:
                price += 4.0 + 2.0 * (length - cap)
            # A real picture whose own sentence gets no cut is lost: real first (BR8).
            price += sum(worth for start, worth in real_starts if at + 0.7 < start < times[j] - 0.7)
            if j < count:
                after = places[j]
                price += after['cost']
                if after['kind'] == 'sentence':
                    price += bias
                    if tune['short'][after['line']]:
                        price += 0.15  # A few words about the same thing: they stay on the picture before (CT2).
                # Alternating places read as alive; the same kind of cut again and again as a machine.
                price += 0.03 if after['kind'] == node['kind'] else 0.0
            if name != 'dread' and any(at <= start + 0.2 and end - 0.6 <= times[j] and end - start > whole + 0.6
                                       for start, end in zip(line_starts, line_starts[1:] + [duration])):
                price += 0.15  # A long sentence on one picture (CT2).
            if price < best[j]:
                best[j], back[j] = price, (i, None)
    if best[count] == math.inf:
        return None
    path, j = [], count
    while j > 0:
        i, block = back[j]
        path.append((places[i], times[j], block))
        j = i
    return path[::-1]


def _source(sources, node) -> str:
    """What a shot shows: the host only from the start of his line; after his turn the line's own picture takes over."""
    source = sources[node['line']]
    return 'ai_still' if source == 'host' and node['kind'] != 'sentence' else source


def _expand(path, spans, *, sources, style, duration) -> list[dict]:
    """The chosen path as cuts, quick runs opened up into their shots."""
    caps = get(style, 'long.holds.cap_without_reason_s', {})
    cuts = []
    for node, end, block in path:
        run = [node] + list(block['inner'] if block else [])
        edges = [place['t'] for place in run] + [end]
        for number, place in enumerate(run):
            start, stop = edges[number], edges[number + 1]
            name = (block or {}).get('section') or _section_at(spans, start)['name']
            burst = bool(block and block.get('burst'))
            reason = block.get('reason') if block else None
            source = _source(sources, place)
            if reason is None and not burst and stop - start > float(caps.get(CAP_KEY.get(source, 'real_photo'), 8.0)) + 1e-6:
                reason = 'document' if source == 'page' else 'dread' if name == 'dread' else None
            cuts.append({'start': start, 'end': stop, 'line': place['line'], 'part': 0, 'section': name,
                         'mode': 'burst' if burst else 'hold' if reason == 'reveal' else place['mode'],
                         'reason': reason, 'burst': burst})
    return cuts


def _numbers(cuts, lines, card) -> tuple[list[float], int]:
    lengths = [cut['end'] - cut['start'] for cut in cuts]
    starts = [card + float(line['start']) for line in lines]
    return lengths, sum(any(-0.6 - 1e-6 <= cut['start'] - at <= 0.25 + 1e-6 for at in starts) for cut in cuts[1:])


def _minutes(points, end: float) -> list[int]:
    """Cuts in each whole minute of the video so far."""
    counts = [0] * int(end // 60)
    for point in points:
        if 0 < point < 60 * len(counts):
            counts[int(point // 60)] += 1
    return counts


def _outside(value: float, low: float, high: float) -> float:
    return max(0.0, low - value, value - high)


def _score(cuts, lines, *, card, style, state, spans, offset=0.0) -> float:
    """How far the video so far, with this plan for its next chapter, is from the targets (0 is on all of them)."""
    lengths, at_sentence = _numbers(cuts, lines, card)
    every = state['lengths'] + lengths
    targets = get(style, 'long.pace.targets', {})
    low, high = get(style, 'long.cut.share_at_sentence_start', [0.45, 0.65])
    total = state['cuts'] + len(cuts) - 1
    # Aimed a little inside every range, so later chapters have room.
    score = 14 * _outside((state['at_sentence'] + at_sentence) / max(1, total), low + 0.05, high - 0.07)
    a, b = targets.get('shot_median_s', [3.8, 5.0])
    score += 5 * _outside(statistics.median(every), a + 0.2, b - 0.35)
    a, b = targets.get('share_under_2s', [0.06, 0.16])
    score += 30 * _outside(sum(length < 2 for length in every) / len(every), a + 0.025, b - 0.03)
    if len(every) >= 8:
        quarter = statistics.quantiles(every, n=4)
        score += _outside(quarter[0], *targets.get('shot_p25_s', [2.3, 3.6]))
        score += _outside(quarter[2], *targets.get('shot_p75_s', [5.0, 6.5]))
        score += 1.5 * max(0.0, 0.25 - autocorrelation(every))
    held = sum(length for length in every if length >= 8) / max(1e-6, sum(every))
    score += 10 * max(0.0, held - float(targets.get('runtime_in_holds_of_8s_or_more_max', 0.18)) + 0.03)
    minutes = _minutes(state['points'] + [offset + cut['start'] for cut in cuts], offset + cuts[-1]['end'])
    if len(minutes) >= 3:
        wanted = float(targets.get('fastest_over_slowest_minute_min', 1.5)) + 0.1
        score += 2 * max(0.0, wanted - max(minutes) / max(1, min(minutes)))
    score += 0.7 * equal_runs(cuts, float(get(style, 'long.pace.wave.equal_neighbours_tolerance', 0.10)))
    # Each kind of passage keeps its own pace: the edit follows the tension.
    for name, (seconds, shots) in section_pace(cuts).items():
        rate = get(style, f'long.pace.sections.{name}.cuts_per_min')
        if rate and seconds >= 12:
            score += 0.4 * _outside(shots * 60 / seconds, *rate)
    if state['lengths'] == [] and get(style, 'long.pace.opening'):
        early = [cut['end'] - cut['start'] for cut in cuts if cut['start'] < 30]
        if spans[0]['name'] == 'hook' and early:
            score += 3 * max(0.0, statistics.median(early) - float(get(style, 'long.pace.opening.first_30s_median_max_s', 3.5)))
    return score


def cut_plan(lines: list[dict], words: list[dict], owners: list[int], segments: list[dict], *, card: float,
             duration: float, style: dict | None, seed=0, beats=(), first: bool = False, number: int = 1,
             offset: float = 0.0, turn: float | None = None, sources=None, quiet=None, tail: float = 0.0,
             extras: dict | None = None, clip_seconds: dict | None = None, state: dict | None = None) -> list[dict] | None:
    """Where the picture changes in one chapter. None without a style (the old code then cuts as it always did).

    lines and words are the narration's, in seconds of the chapter's voice; owners the segment of each line; segments
    carry 'beat'. card, duration and tail are plan_chapter's. beats are the chapter's chill moments in CHAPTER seconds
    ({'start', 'P', optional 'victim' and 'treatment': a row of treat_reveals}). number counts chapters from 1, offset
    is where the chapter starts in the video, turn where chapter 1 turns. sources says what each line's picture is
    (SOURCES; source_kinds makes it), quiet is quiet_spans of the voice file, extras how many pictures of its own a
    spoken list has, clip_seconds how long each stock clip runs. state (new_state) is shared by the chapters of a run
    and is changed here.

    Returns [{'start', 'end', 'line', 'part', 'section', 'mode', 'reason', 'burst'}] in chapter seconds, in order,
    without gaps, on the frame grid. mode: card, on_line, lead, clause, phrase, name, word, burst, hold or end."""
    if style is None or not lines:
        return None
    state = new_state() if state is None else state
    sources = list(sources or ['ai_still'] * len(lines))
    sources += ['ai_still'] * (len(lines) - len(sources))
    key = f'{seed}:{number}'
    rng = random.Random(f'cuts:{key}')
    end = snap(duration)
    seconds = clip_seconds or {}
    if tail > 0:
        last_word = snap(card + float(lines[-1]['end']) + 0.5)
        end = last_word if snap(duration) - last_word >= 2.0 else end
    spans = sections(lines, owners, segments, card=card, duration=end, number=number, first=first, turn=turn)
    words = _all_words(lines, words)
    quiet = quiet or None  # Nothing quiet found at all: the recording told us nothing, the estimates decide.
    if quiet is not None:
        words = retime(words, quiet)
    nodes, gaps = _candidates(lines, words, card=card, spans=quiet, rules=get(style, 'long.cut', {}), rng=rng,
                              hosted=sources[0] == 'host')
    if first and nodes:  # No sentence break in time for the first cut: any word gap will do.
        limit = float(get(style, 'long.pace.opening.first_shot_max_s', 4.0))
        if not any(1.2 <= node['t'] <= limit for node in nodes):
            nodes = _spread(nodes + [node for node in gaps if 1.2 <= node['t'] <= limit])
        if not any(1.2 <= node['t'] <= limit for node in nodes):
            mine = [word for word in words if int(word.get('line', 0)) == 0]
            stop = min(limit + 1.0, card + float(lines[0]['end']))
            nodes = _spread(nodes + [node for node in _rescue(lines[0], mine, [0.4, stop], 0, card=card, spans=quiet, longest=1.5)
                                     if 1.2 <= node['t'] <= limit])
    before = dict(state)
    blocks = _reveal_blocks(list(beats or ()), nodes, gaps, lines, card=card, duration=end, style=style, state=state,
                            quiet=quiet, sources=sources)
    lists = _list_blocks(lines, nodes, gaps, blocks, card=card, duration=end, style=style, state=state, offset=offset,
                         extras=extras, sources=sources)
    slow = _dread_blocks(lines, nodes, blocks + lists, spans, sources=sources, style=style, state=state, offset=offset,
                         seconds=seconds, rng=rng)
    texts = [str(line['text']) for line in lines]
    under_words, under_s = (get(style, 'long.cut.merge_sentence_under_words', 5), get(style, 'long.cut.merge_sentence_under_s', 1.8))
    short = [len(text.split()) < under_words or float(line['end']) - float(line['start']) < under_s
             for text, line in zip(texts, lines)]
    wave = get(style, 'long.pace.wave', {})
    period = random.Random(f'wave:{seed}').uniform(*wave.get('period_s', [30, 45]))  # One wave runs through the video.
    most_quick = float(get(style, 'long.pace.targets.share_under_2s', [0.06, 0.16])[1])
    chosen, dropped = None, 0
    sets = [(blocks + lists + slow, 0), (blocks + lists, 0), (blocks, 0), (blocks, 1), (blocks, 2), ([], 2), ([], 3)]
    for used, relax in sets:
        options = []
        for variant in range(VARIANTS if relax < 2 else 6):
            dice = random.Random(f'{key}:{variant}')
            spread = float(wave.get('jitter', 0.08))
            quick = dice.uniform(0.0, 2 * most_quick)  # Now and then a quick shot between ordinary ones.
            tune = {'phase': random.Random(f'phase:{seed}').uniform(0, 6.28) + dice.uniform(-0.7, 0.7), 'period': period,
                    'depth': float(wave.get('depth', 0.2)) * dice.uniform(1.0, 1.6), 'offset': offset, 'short': short, 'card': card > 0,
                    'tempo': dice.uniform(0.8, 1.08),
                    'jitter': [-0.5 if dice.random() < quick else dice.uniform(-spread, spread) for _ in range(61)], 'bias': dice.uniform(-0.05, 0.4),
                    'weight': dice.uniform(0.6, 1.6)}
            path = _solve(nodes, used, spans, duration=end, style=style, sources=sources, first=first, tune=tune,
                          seconds=seconds, relax=relax)
            if path is not None:
                cuts = _expand(path, spans, sources=sources, style=style, duration=end)
                options.append((round(_score(cuts, lines, card=card, style=style, state=state, spans=spans,
                                              offset=offset), 6), variant, cuts))
        if options:
            chosen = min(options, key=lambda row: row[:2])[2]
            break
        dropped += 1
    if chosen is None:  # Nothing fits (one word, a broken timeline): one picture a line, as before.
        chosen = [{'start': node['t'], 'line': node['line'], 'part': 0, 'section': 'evidence', 'mode': node['mode'],
                   'reason': None, 'burst': False} for node in [{'t': 0.0, 'line': 0, 'mode': 'card'}] + nodes
                  if node.get('kind') in (None, 'sentence') and (node['t'] == 0.0 or node['t'] > 0.5)]
        for cut, after in zip(chosen, chosen[1:] + [None]):
            cut['end'] = after['start'] if after else end
    if not any(cut['burst'] and cut['section'] == 'reveal' for cut in chosen):
        state['run_up'] = before['run_up']
    parts: dict[int, int] = {}
    for cut in chosen:
        cut['part'] = parts.get(cut['line'], 0)
        parts[cut['line']] = cut['part'] + 1
        cut['start'], cut['end'] = snap(cut['start']), snap(cut['end'])
    lengths, at_sentence = _numbers(chosen, lines, card)
    if state['cuts'] or state['lengths']:
        joins = len(chosen)  # The chapter's own first frame is a cut too, on a sentence when it has no card.
        at_sentence += int(card + float(lines[0]['start']) <= 0.6)
    else:
        joins = len(chosen) - 1
    state['lengths'] = state['lengths'] + lengths
    state['at_sentence'] += at_sentence
    state['points'] = state['points'] + [offset + cut['start'] for cut in chosen]
    state['cuts'] += joins
    runs = [cut for n, cut in enumerate(chosen) if cut['burst'] and not (n and chosen[n - 1]['burst'])]
    state['bursts'] = state['bursts'] + [offset + cut['start'] for cut in runs]
    state['dread'] = state['dread'] + [offset + cut['start'] for cut in chosen
                                       if cut['reason'] == 'dread' and cut['end'] - cut['start'] >= 8.0 - 1e-6]
    if end < snap(duration) - 1e-6:
        chosen.append({'start': end, 'end': snap(duration), 'line': len(lines) - 1, 'part': parts.get(len(lines) - 1, 0),
                       'section': 'end', 'mode': 'end', 'reason': 'end_bed', 'burst': False})
    return chosen


# ----- from cuts to the studio's shots ------------------------------------------------------------------------

def source_kinds(lines: list, pictures: list, reals: dict | None = None, hosts=()) -> list[str]:
    """What each line's picture is, for cut_plan: from _paint_chapter's list and its real records. A line without a
    picture of its own counts as painted (the one before is held or framed again)."""
    kinds = []
    for index in range(len(lines)):
        picture = pictures[index] if index < len(pictures) else None
        real = (reals or {}).get(index)
        if index in (hosts or ()):
            kinds.append('host')
        elif isinstance(real, dict):
            page, face = real.get('kind') in ('document', 'newspaper'), real.get('is_person') or real.get('victim')
            kinds.append('page' if page else 'map' if real.get('kind') == 'map' else 'person'
                         if face or real.get('kind') == 'portrait' else 'real_photo')
        else:
            kinds.append('stock' if isinstance(picture, dict) else 'ai_still')
    return kinds


def framings(source: str, width: int | None = None, style: dict | None = None) -> list[float]:
    """The sizes one picture may be shown at, widest first: each at least 1.3 times the one before, never under 960
    of its own pixels across the screen. A page and a person's photo have one (never into a face)."""
    if source in ('page', 'person', 'map', 'host'):
        return [1.0]
    step = float(get(style, 'long.cut.size_change_between_framings_min', 1.3))
    most = int(get(style, 'long.dedupe.framings_of_one_real_photo_max', 3)) if source == 'real_photo' else 2
    sizes = [round((step + 0.02) ** place, 3) for place in range(most)]
    return [size for size in sizes if size == 1.0 or width is None or width / size >= 960]


def shots_from_cuts(cuts: list[dict], plan: dict, lines: list[dict], pictures: list, *, reals: dict | None = None,
                    hosts=(), hidden: float = 0.0, extras: dict | None = None, sizes: dict | None = None,
                    style: dict | None = None) -> list[dict]:
    """The planned cuts as the presenter look's shots (the form presenter.studio_shots returns), plus 'framing',
    'part', 'section', 'reason' and 'burst' on each. hosts are the lines he fills the screen for, hidden until when he
    stays off screen (the cold open), extras {line: [files]} the pictures of a spoken list, sizes {file: width}.

    A later part of a line shows its picture clearly closer (or a stock clip further on), or the picture of the line
    that starts inside the shot and has no shot of its own (a real one before a painted one). A line without a picture
    keeps the one before, up to its cap: he is not a patch (H8c), and takes the screen only when nothing else is left.
    A picture never comes back after another one was shown; a second framing follows the first at once. A clip is not
    shown past its end while anything else is there, a page or a person not for less than they need."""
    kinds = source_kinds(lines, pictures, reals, ())
    caps = get(style, 'long.holds.cap_without_reason_s', {})
    least = get(style, 'long.holds.real_min_s', {'person': 2.5, 'page': 3.5})
    card = float(plan['card'])
    sizes = sizes or {}
    own = {cut['line'] for cut in cuts if cut['mode'] in ('on_line', 'lead', 'card', 'hold')}
    shown: dict[str, list] = {}  # file: the framings already used; for a stock clip the seconds already played.
    shots: list[dict] = []

    def file_of(index: int) -> str | None:
        picture = pictures[index] if 0 <= index < len(pictures) else None
        return None if not picture else str(picture['file'] if isinstance(picture, dict) else picture)

    def cap_of(place: int, cut: dict) -> float:
        if cut['reason']:
            return 12.0
        if kinds[place] == 'page':
            return 10.0
        return 8.0 if cut['section'] == 'dread' else float(caps.get(CAP_KEY.get(kinds[place], 'real_photo'), 8.0))

    def clip_left(place: int) -> float:
        picture = pictures[place] if place < len(pictures) else None
        if not isinstance(picture, dict):
            return 1e9
        played = shown.get(file_of(place)) or [0.0]
        return float(picture.get('duration') or 1e9) - float(picture.get('skip', 0.5)) - played[-1]

    def fits(place: int, cut: dict) -> bool:
        """Whether a line's picture suits a cut: not too long for it, long enough to be read, and a clip that lasts."""
        length = cut['end'] - cut['start']
        if cut['burst'] and kinds[place] in NO_BURST:
            return False
        return length >= float(least.get(kinds[place], 0.0)) - 0.05 and length <= cap_of(place, cut) + 1e-6 \
            and length <= clip_left(place) + 1e-6

    def picture_shot(index: int, cut: dict, again: bool = False) -> dict | None:
        """The line's picture for a cut: new, or closer when it is what the last shot showed. again: any time."""
        picture, file = pictures[index] if index < len(pictures) else None, file_of(index)
        if file is None:
            return None
        used = shown.get(file, [])
        if used and not again and (not shots or shots[-1].get('file') != file):
            return None  # Seen before, and something else since: it does not come back.
        base = {'start': cut['start'], 'end': cut['end'], 'line': index, 'corner': True}
        if isinstance(picture, dict):
            played, seconds = used[-1] if used else 0.0, cut['end'] - cut['start']
            if used and seconds > clip_left(index) + 1e-6:
                return None  # The clip is over: it would freeze on its last frame.
            shown[file] = used + [played + seconds]
            return {**base, 'kind': 'clip', 'file': file, 'skip': round(float(picture.get('skip', 0.5)) + played, 4),
                    'stock': picture, 'framing': 1.32 if len(used) % 2 else 1.0}
        free = [size for size in framings(kinds[index], sizes.get(file), style) if size not in used]
        if not free:
            return None
        shown[file] = used + [free[0]]
        shot = {**base, 'kind': 'picture', 'file': file, 'move': index, 'framing': free[0]}
        return {**shot, 'real': reals[index]} if (reals or {}).get(index) else shot

    def first(places, cut: dict, *, fitting: bool = True) -> dict | None:
        """The first of the lines whose picture nobody has seen yet (and which fits the cut)."""
        for place in places:
            if file_of(place) and not shown.get(file_of(place)) and (not fitting or fits(place, cut)):
                return picture_shot(place, cut)
        return None

    def longer(cut: dict, limit: float | None = None) -> bool:
        """The shot before stays on through this cut, when it may."""
        before = shots[-1] if shots else None
        if before is None or before['kind'] == 'presenter' or cut['mode'] == 'end':
            return False
        if limit is None:
            if before.get('burst') and not cut['burst']:
                return False
            limit = 1.6 if before.get('burst') else 12.0 if before.get('reason') else \
                float(caps.get(CAP_KEY.get(kinds[before['line']], 'real_photo'), 8.0))
            if before['kind'] == 'clip' and cut['end'] - cut['start'] > clip_left(before['line']) + 1e-6:
                return False
        if cut['end'] - before['start'] > limit + 1e-6:
            return False
        if before['kind'] == 'clip':
            shown[before['file']][-1] += cut['end'] - cut['start']
        before['end'] = cut['end']
        if cut['reason']:
            before.update(reason=cut['reason'], chill=cut['reason'] == 'reveal', corner=False)
        return True

    def him(cut: dict) -> dict:
        shot = {'start': cut['start'], 'end': cut['end'], 'kind': 'presenter', 'line': cut['line']}
        if shots and shots[-1]['kind'] == 'presenter':
            # A clear change of size, so it is a cut and not a jump (HO5).
            shot['zoom'] = 1.0 if shots[-1].get('zoom', 1.0) > 1.0 else 1.12
        return shot

    lists = {line: list(files) for line, files in (extras or {}).items()}
    for cut in cuts:
        index, span = cut['line'], (cut['start'], cut['end'])
        quiet, ending = cut['start'] < hidden, cut['mode'] == 'end'
        near = sorted(range(len(lines)), key=lambda place: (abs(place - index), place))
        spare = [place for place in near if place not in own]
        shot = None
        if index in (hosts or ()) and not quiet and not ending and cut['reason'] != 'reveal' \
                and (cut['part'] == 0 or file_of(index) is None):
            shot = him(cut)
        if shot is None and cut['burst'] and lists.get(index):
            file = str(lists[index].pop(0))
            shown[file] = [1.0]
            shot = {'start': span[0], 'end': span[1], 'kind': 'picture', 'file': file, 'move': index, 'line': index,
                    'corner': True, 'framing': 1.0}
        if shot is None and ending:  # Twelve seconds behind the end screen: a new picture, never a clip that runs out.
            calm = [place for place in near if kinds[place] in ('ai_still', 'real_photo')]
            shot = first(calm, cut)
            if shot is None:
                last = shots[-1].get('file') if shots else None
                order = [place for place in calm if file_of(place) and file_of(place) != last] + calm
                shot = next((found for place in order if (found := picture_shot(place, cut, again=True))), None)
        if shot is None and not ending:
            tries = [index]
            # The line that starts inside this shot and gets no cut of its own: its picture, when most of the shot
            # is about it (its own first words are then never more than a moment after its picture).
            for later in range(index + 1, len(lines)):
                begins = card + float(lines[later]['start'])
                if begins >= cut['end'] - 0.3:
                    break
                if later not in own and (cut['end'] - begins > begins - cut['start'] or file_of(index) is None
                                         or shown.get(file_of(index))):
                    tries.insert(0, later)
            tries.sort(key=lambda place: kinds[place] == 'ai_still')  # Real first (BR8).
            shot = first(tries, cut)
            if shot is None and fits(index, cut):
                shot = picture_shot(index, cut)
            if shot is None and longer(cut):
                continue  # Nothing new to show: the picture before stays.
            if shot is None and shots and shots[-1]['kind'] != 'presenter' and fits(shots[-1]['line'], cut):
                shot = picture_shot(shots[-1]['line'], cut)
            if shot is None:  # The nearest line's picture that has not been seen, before he has to stand in.
                shot = first(spare, cut) or first(tries, cut, fitting=False)
        if shot is None and quiet and not shots:
            shot = first(near, cut) or first(near, cut, fitting=False)  # The first picture opens the video.
        if shot is None and (quiet or cut['burst'] or cut['reason'] == 'reveal') and longer(cut, 12.0):
            continue
        if shot is None:
            shot = him(cut)
        # A picture that was put up before its own sentence waits for it, where the shot before can stay that long (CT4)
        # and does not become more than twice as long as this one: every cut on a sentence would sound the rhythm flat.
        begins, before = snap(card + float(lines[shot['line']]['start']) - 0.1), shots[-1] if shots else None
        if (before and shot['kind'] != 'presenter' and not cut['burst'] and not ending and not cut['reason']
                and begins - shot['start'] > 0.5 and begins - before['start'] <= 2.0 * (shot['end'] - begins)
                and shot['end'] - begins >= max(1.2, float(least.get(kinds[shot['line']], 0.0)))
                and begins - before['start'] <= (1.6 if before.get('burst') else 8.0 if before.get('reason') == 'dread' else
                                                 12.0 if before.get('reason') else float(
                    caps.get(CAP_KEY.get(kinds[before['line']], 'real_photo'), 8.0)))
                and (before['kind'] != 'clip' or begins - before['end'] <= clip_left(before['line']))):
            if before['kind'] == 'clip' and shown.get(before['file']):
                shown[before['file']][-1] += begins - before['end']
            before['end'] = shot['start'] = begins
        if shot['kind'] != 'presenter':
            real = (reals or {}).get(shot['line'])
            evidence = kinds[shot['line']] in ('page', 'person', 'map') and isinstance(real, dict)
            shot['corner'] = not (quiet or cut['reason'] or evidence)
            if not cut['reason'] and cut['section'] == 'dread' and kinds[shot['line']] == 'ai_still' \
                    and shot['end'] - shot['start'] > float(caps.get('ai_still', 6.0)):
                cut = {**cut, 'reason': 'dread'}  # The painting of the next line, held as long as a build allows.
            shot['chill'] = bool(cut['reason'] == 'reveal' or cut['burst'])  # hold_real takes no time from these.
            if ending:
                shot['tail'] = True
        shots.append({**shot, 'part': cut['part'], 'section': cut['section'], 'reason': cut['reason'], 'burst': cut['burst']})
    if shots:
        shots[0]['start'] = 0.0
        shots[-1]['end'] = snap(float(plan['duration']))
    return shots


# ----- measuring -----------------------------------------------------------------------------------------------

def autocorrelation(lengths: list[float]) -> float:
    """How alike neighbouring shot lengths are (lag 1): about 0 for random lengths, more when tempo comes in waves."""
    if len(lengths) < 3:
        return 0.0
    mean = statistics.fmean(lengths)
    spread = sum((length - mean) ** 2 for length in lengths)
    return sum((a - mean) * (b - mean) for a, b in zip(lengths, lengths[1:])) / spread if spread > 1e-9 else 0.0


def equal_runs(cuts: list[dict], tolerance: float = 0.10) -> int:
    """How many times three shots in a row have about the same length (bursts do not count)."""
    alike = lambda a, b: abs(a - b) <= tolerance * max(a, b)
    size = [cut['end'] - cut['start'] for cut in cuts]
    return sum(alike(a, b) and alike(b, c) and not any(cut.get('burst') for cut in cuts[n:n + 3])
               for n, (a, b, c) in enumerate(zip(size, size[1:], size[2:])))


def _spoken(start: float, end: float, quiet) -> tuple[float, float]:
    """A recognised word without the pause at either end."""
    for a, b in quiet:
        if b - a >= 0.08 and a <= start + 0.12 and b > start:
            start = max(start, min(b, end))
        if b - a >= 0.08 and b >= end - 0.12 and a < end:
            end = min(end, max(a, start))
    return start, end


def section_pace(cuts: list[dict]) -> dict[str, tuple[float, int]]:
    """{section: (seconds, shots)}, without the quick runs: they have their own pace."""
    out: dict[str, tuple[float, int]] = {}
    for cut in cuts:
        if cut.get('burst'):
            continue
        seconds, shots = out.get(cut['section'], (0.0, 0))
        out[cut['section']] = (seconds + cut['end'] - cut['start'], shots + 1)
    return out


def measure(cuts: list[dict], sentence_starts: list[float], *, words=None, quiet=None,
            style: dict | None = None) -> dict:
    """The numbers of edit_style.json's checks K01-K08 and K51 for a whole video's cuts (all in video seconds; each cut
    may carry 'source'). words are measured word times: a cut more than 60 ms inside one counts as inside a word. A
    recogniser often starts a word at the end of the one before, pause and all: quiet (quiet_spans, video seconds)
    takes the pauses off the words' ends first."""
    body = [cut for cut in cuts if cut.get('reason') != 'end_bed']
    lengths = [cut['end'] - cut['start'] for cut in body]
    points = [cut['start'] for cut in body[1:]]
    minutes = _minutes(points, body[-1]['end']) or [len(points)]
    quarter = statistics.quantiles(lengths, n=4)
    caps, reasons = get(style, 'long.holds.cap_without_reason_s', {}), get(style, 'long.holds.cap_with_reason_s', {})

    def over(cut) -> bool:
        source, length = cut.get('source', 'ai_still'), cut['end'] - cut['start']
        plain = float(caps.get(CAP_KEY.get(source, 'real_photo'), 8.0))
        reason = cut.get('reason')
        if reason == 'dread' and source == 'ai_still':
            reason = 'dread_ai_still'
        return length > (float(reasons.get(reason, 12.0)) if reason else plain) + 0.02

    rate = {name: round(shots * 60 / seconds, 1) for name, (seconds, shots) in section_pace(body).items()
            if name and seconds > 0} if all('section' in cut for cut in body) else {}
    result = {
        'shots': len(body), 'first_shot_s': round(lengths[0], 2),
        'first_30s_median_s': round(statistics.median([length for cut, length in zip(body, lengths) if cut['start'] < 30]), 2),
        'first_30s_longest_s': round(max(length for cut, length in zip(body, lengths) if cut['start'] < 30), 2),
        'shot_median_s': round(statistics.median(lengths), 2), 'shot_mean_s': round(statistics.fmean(lengths), 2),
        'shot_p25_s': round(quarter[0], 2), 'shot_p75_s': round(quarter[2], 2), 'longest_shot_s': round(max(lengths), 2),
        'share_under_2s': round(sum(length < 2 for length in lengths) / len(lengths), 3),
        'share_12s_or_more': round(sum(length >= 12 for length in lengths) / len(lengths), 3),
        'runtime_in_holds_of_8s_or_more': round(sum(length for length in lengths if length >= 8) / sum(lengths), 3),
        'cuts_at_sentence_start': round(sum(any(-0.6 - 1e-6 <= point - at <= 0.25 + 1e-6 for at in sentence_starts)
                                            for point in points) / max(1, len(points)), 3),
        'holds_over_cap_without_reason': sum(over(cut) for cut in body),
        'lag1_autocorrelation': round(autocorrelation(lengths), 3), 'equal_runs_of_three': equal_runs(body),
        'cuts_per_minute': minutes, 'fastest_over_slowest_minute': round(max(minutes) / max(1, min(minutes)), 2),
        'cuts_per_min_by_section': rate,
        'bursts': sum(bool(cut.get('burst')) and not (n and body[n - 1].get('burst')) for n, cut in enumerate(body)),
        'burst_shots': sum(bool(cut.get('burst')) for cut in body),
        'reveal_holds': sum(cut.get('reason') == 'reveal' for cut in body),
        'planned_dread_holds': sum(cut.get('reason') == 'dread' and cut['end'] - cut['start'] >= 8 - 1e-6 for cut in body)}
    if words is not None:
        said = [(float(word['start']), float(word['end'])) for word in words]
        if quiet:
            said = [_spoken(start, end, quiet) for start, end in said]
        inside = [round(point, 2) for point in points if any(start + 0.06 < point < end - 0.06 for start, end in said)]
        result['cuts_inside_a_word'], result['inside_at'] = len(inside), inside
    return result


# ----- a told story: the pictures follow the scenes ---------------------------------------------------------------------------
#
# A told story (youtuber/story.py) is not cut to a beat. In its biggest scenes a picture stays and stays; while our person
# walks, climbs or rows it changes sooner; and in a held silence nothing moves at all. A picture comes in with the sentence
# it belongs to and never comes back, unless the story itself returns to that place.

MOVING = re.compile(r"\b(?:walk(?:s|ed|ing)?|climb(?:s|ed|ing)?|r[ua]n(?:s|ning)?|row(?:s|ed|ing)|sail(?:s|ed|ing)?|hurr(?:y|ied|ies|ying)|cross(?:es|ed|ing)?|"
                    r"follow(?:s|ed|ing)?|search(?:es|ed|ing)?|rush(?:es|ed|ing)?|drove|driv(?:es|ing)|rode|riding|jump(?:s|ed)?|went (?:up|down|back|out|in|"
                    r"round|along|through|from)|goes (?:up|down|back|out|in|round|along|through|from)|came (?:up|down|back|ashore)|landed|steamed|set off|headed|"
                    r"heads|made (?:his|her|their) way|steps? (?:out|in|off|down|up|ashore)|stepped)\b", re.I)
PAUSE = re.compile(r'\[\s*pause\s*\]', re.I)
# Shortest, best, longest (seconds). The first told story aimed at 10.5 and 7.0: its pictures stayed 10.4 s on average, one 23 s,
# and it felt like a slide show. A calm documentary changes its picture about every 4 to 7 seconds.
STORY_LENGTH = {'big': (5.0, 7.5, 11.0), 'moving': (2.4, 3.8, 6.0), '': (3.0, 5.0, 7.5)}
STORY_REAL = 3.5  # A real photo may stay this much longer than a painted one: closer_looks shows it from nearer by meanwhile.
STORY_BARE = (2.4, 3.6, 5.0)  # An almost empty photo (pictures.bare), in any scene: after this there is nothing left to see in it.
STORY_SHORT = 2.8  # In a biggest scene too a picture may leave with its own sentence, when that is a short one; never sooner than this.
STORY_LEFT = (9.0, 0.3)  # Keeping a picture for more than so many seconds, while the next sentences have real photos of their own, costs so much a second.
STORY_PASSED = 0.12  # The price of a real photo that is passed over because the one before it stays on: the real iron bed was, under "the bedrooms".
STORY_PASSED_OWN = 3.0  # ...and of a photo of the story's very own thing: the wreck itself was, under "two geologists spot a plane", for more desert.
STORY_FILM_LATE = 4.5  # A film shorter than its time on screen may come in this many seconds into its sentence, and ends on the next cut.
STORY_BIG = 2  # The plan gives its two biggest scenes about 40% of the words.
STORY_FORWARD = 9.0  # Seconds the second picture of a chapter may stand in all when it is brought forward over a painted first one: a bomber stood for 14, sandstorm and all.
RETURN_GAP = 60.0  # A picture the story comes back to was away at least this long.
STORY_LONGEST = {'big': 9.0, 'moving': 5.5, '': 6.5}  # Longer than this a photo is cut to a closer look at itself (closer_looks);
STORY_FIRST = 5.0  # ...and the first picture of the video sooner: the viewer is still deciding.
STORY_PART = 2.4  # The shortest part of such a cut,
STORY_CLOSER = (1.45, 0.0)  # ...and how much closer its second and third part are (0: the whole picture again). A third part at 1.22 was the
# second one a little wider: two cuts between almost the same view (29 December 2026).
STORY_LITTLE = (1.22,)  # The one closer look of a picture with less detail.
AWAY_OVER = 8.0  # A real photo that nothing else breaks up is left for a shot of film after so many seconds (cutaways),
AWAY_AFTER, AWAY_LEAST = 3.4, 2.6  # ...not before this long, and for this long at least.
BACK_OVER = 15.0  # A picture that no film was found for and that stands longer than this is left once for one the chapter showed before (looks_back),
BACK_REST = 9.0  # ...which was away at least this long,
BACK_FAR = 60.0  # ...and one of an earlier chapter this long,
BACK_STAYS = (3.6, 5.2, 7.0)  # ...for this long: at least, best, at most.
STORY_DISSOLVE = 0.7  # Seconds: the first picture of a new place or time comes up through the last one.


def _story_words(text) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", '', PAUSE.sub(' ', str(text or '')).lower().replace('-', ' ').replace('\u2014', ' ')).split()


def _place_key(where) -> str:
    return ' '.join(_story_words(where))


def biggest_scenes(story: dict, count: int = STORY_BIG) -> set[int]:
    """The places (from 0) of the story's biggest scenes: the ones the plan marks or gives the most words, else the longest texts.
    Never more than a third of the scenes: where everything is big, nothing is."""
    scenes = [scene for scene in story.get('scenes') or () if isinstance(scene, dict)]
    count = min(count, len(scenes) // 3 or (1 if len(scenes) > 1 else 0))
    planned = {str(row.get('id')): row for row in (story.get('plan') or {}).get('scenes') or () if isinstance(row, dict)}

    def size(place: int) -> tuple:
        rows = (scenes[place], planned.get(str(scenes[place].get('id')), {}))
        marked = any(row.get('big') or row.get('biggest') for row in rows)
        words = next((float(row[key]) for row in rows[::-1] for key in ('words', 'word_count') if isinstance(row.get(key), (int, float))), 0.0)
        return marked, words or float(len(_story_words(scenes[place].get('text')))), -place

    return set(sorted(range(len(scenes)), key=size, reverse=True)[:count])


def story_marks(story: dict, chapters: list[list[str]]) -> list[list[dict]]:
    """What every sentence of every chapter is, in the story: {'scene', 'where', 'when', 'big', 'moving', 'opens' (its scene's first
    sentence), 'pause' (a held silence comes just before it), 'last' (the last detail)}.

    chapters are the finished script's sentences. They are found again in the scenes by their words, in order, because the
    human pass may have changed a scene's text after it was written; the marks [pause] come from the script itself."""
    scenes = [scene for scene in story.get('scenes') or () if isinstance(scene, dict)]
    big = biggest_scenes(story)
    texts = [_story_words(scene.get('text')) for scene in scenes]
    bags = [set(words) for words in texts]
    pairs = [set(zip(words, words[1:])) for words in texts]
    full = str(story.get('script') or '')
    if not PAUSE.search(full):
        full = '\n'.join(str(scene.get('text') or '') for scene in scenes)
    after_pause = [_story_words(part)[:7] for part in PAUSE.split(full)[1:]]
    detail, now, out, before = set(_story_words(story.get('last_detail'))), 0, [], None
    flat = [str(line) for lines in chapters for line in lines]
    lengths = [max(1, len(words)) for words in texts]
    share, said, total = np.cumsum([0, *lengths]) / max(1, sum(lengths)), 0, max(1, sum(len(_story_words(line)) for line in flat))
    for lines in chapters:
        rows = []
        for line in lines:
            words = _story_words(line)
            if scenes and words:
                def like(place: int) -> float:
                    two = set(zip(words, words[1:]))
                    return (len(two & pairs[place]) / len(two) if two else 0.0) + 0.3 * len(set(words) & bags[place]) / len(set(words))
                best = max(range(now, min(len(scenes), now + 3)), key=lambda place: (round(like(place), 3), -place))
                if best != now and like(best) > like(now) + 0.25:
                    now = best
                elif like(now) < 0.2 and now + 1 < len(scenes) and said / total > share[now + 1] + 0.03:
                    now += 1  # Nothing matches any more: by its place in the story it is the next scene.
            said += len(words)
            scene = scenes[now] if scenes else {}
            pause = bool(PAUSE.match(str(line).strip()))
            for number, start in enumerate(after_pause):
                if start and words[:len(start)] == start[:len(words)] and len(words) >= min(2, len(start)):
                    pause = True
                    del after_pause[number]
                    break
            rows.append({'scene': now, 'where': str(scene.get('where') or ''), 'when': str(scene.get('when') or ''), 'big': now in big,
                         'moving': bool(MOVING.search(str(line))) and now not in big, 'opens': now != before, 'pause': pause,
                         'last': bool(detail and words) and len(set(words) & detail) >= 0.6 * min(len(set(words)), len(detail)) and len(words) > 3})
            before = now
        out.append(rows)
    return out


def held_silences(lines: list[dict], marks: list[dict], *, card: float = 0.0, least: float = 0.45) -> list[tuple[float, float]]:
    """The held silences of a chapter in chapter seconds: from the end of the last word before a [pause] to the first word after
    it. One that voice.py did not hold (under `least` seconds) is no silence."""
    out = []
    for number, (line, mark) in enumerate(zip(lines, marks)):
        start, end = float(lines[number - 1]['end']) if number else 0.0, float(line['start'])
        if mark.get('pause') and end - start >= least:
            out.append((round(card + start, 3), round(card + end, 3)))
    return out


def unseen_views(pictures: list, reals: dict | None, free, signatures, alike, shown=()) -> tuple[list, dict]:
    """(pictures, reals) where a sentence whose own photo was on the screen before has the other view that came along with it instead
    (archive.Match.more). It was dropped with its spare view, and the dunes of the sentence before stood for thirteen seconds. free(index,
    file): story_shots' own rule. shown: the keys of views the video has had. A view lent to a painted sentence stays with that one."""
    pictures, reals, mine = list(pictures), dict(reals or {}), []
    sign = lambda file: signatures(file) if signatures else None  # noqa: E731
    again = lambda index, file, sig: not free(index, file) or any(file == other or sig and alike and seen and alike(seen, sig) for other, seen in mine)  # noqa: E731
    for index, picture in enumerate(pictures):
        if not picture:
            continue
        file = str(picture['file'] if isinstance(picture, dict) else picture)
        real, sig = reals.get(index) or {}, sign(file)
        if real.get('more') and not isinstance(picture, dict) and again(index, file, sig):
            plain = real.get('kind') == 'photo' and not real.get('is_person') and not real.get('victim')
            for view in real['more']:
                if view.get('lent') or not (plain or view.get('cutaway')) or str(view.get('key') or view['file']) in shown or again(index, str(view['file']), sign(str(view['file']))):
                    continue
                rest = [other for other in real['more'] if other is not view]
                reals[index] = {**view, **({'more': rest} if rest else {}), **({'faces': real['faces']} if real.get('faces') else {})}
                pictures[index] = file = str(view['file'])
                sig = sign(file)
                break
        mine.append((file, sig))
    return pictures, reals


def story_shots(lines: list[dict], pictures: list, marks: list[dict], *, reals: dict | None = None, card: float = 0.0, duration: float,
                state: dict, offset: float = 0.0, signatures=None, alike=None, bare=None) -> list[dict]:
    """The shots of one chapter of a told story. lines are the narration's ({'text', 'start', 'end'}), pictures one entry a sentence (a
    file, a stock clip or None), marks story_marks' rows for it, duration the seconds to fill. state is shared by the chapters of a
    video: which pictures were shown, when and where. signatures(file) and alike(one, other) find a photo that came twice
    under two names (youtuber/pictures.py); without them only the file's name counts.

    Which pictures are used is chosen as a whole: each comes in with its own sentence, and the chosen ones are those whose
    times on screen come nearest to what the scene asks for (STORY_LENGTH). A real photo goes before a painted one. What has
    no picture of its own is said over the picture before it: a long, quiet hold is better than the same photo twice.
    bare(file) says that a photo is almost empty: it stays for a moment (STORY_BARE), whatever the scene asks for."""
    seen = state.setdefault('story_seen', [])
    end = snap(duration)

    def file_of(picture) -> str:
        return str(picture['file'] if isinstance(picture, dict) else picture)

    def free(index: int, file: str = '') -> int:
        """Whether the sentence's picture may be shown: 1 new, 2 the story is at that very place again after being elsewhere, or with the same
        people (the crew's photo, for "there's eight of them there together": without it a painted flare stood there for 31 seconds)."""
        file, place, fresh = file or file_of(pictures[index]), _place_key(marks[index].get('where')), 1
        people = bool(((reals or {}).get(index) or {}).get('is_person'))
        sig = signatures(file) if signatures else None
        for row in seen:
            if row['file'] != file and not (sig and alike and row.get('sig') and alike(row['sig'], sig)):
                continue
            back = (people or place and place == row['where'] and row['scene'] != marks[index]['scene']) and offset + lines[index]['start'] - row['at'] >= RETURN_GAP
            if not back or row.get('back'):
                return 0
            fresh = 2
        return fresh

    pictures, reals = unseen_views(pictures, reals, free, signatures, alike, state.get('views_shown') or ())
    kinds = source_kinds(lines, pictures, reals, ())
    nodes, used = [], []
    for index, line in enumerate(lines):
        picture = pictures[index] if index < len(pictures) else None
        fresh = free(index) if picture else 0
        if not fresh:
            continue
        file = file_of(picture)
        sig = signatures(file) if signatures else None
        if any(row[0] == file or sig and alike and row[1] and alike(row[1], sig) for row in used):
            continue  # Two sentences share a picture: it comes with the first.
        used.append((file, sig))
        nodes.append({'index': index, 't': 0.0 if not nodes else snap(card + max(0.0, float(line['start']) - 0.1)), 'sig': sig,
                      'kind': kinds[index], 'mark': marks[index], 'back': fresh == 2})
    if not nodes:
        # Nothing new at all: the last picture of the video stays (it is still on the screen).
        last = state.get('story_last')
        if not last:
            return []
        return [{**last, 'start': 0.0, 'end': end, 'line': 0, 'section': 'story', 'part': 0}]

    def plays(node: dict) -> float:
        """How many seconds the sentence's film lasts; a photo stays as long as it is asked to."""
        clip = pictures[node['index']]
        return float(clip.get('duration') or 1e9) - float(clip.get('skip', 0.5)) - 0.1 if node['kind'] == 'stock' else 1e9

    def empty(node: dict) -> bool:
        real = (reals or {}).get(node['index']) or {}
        return (bare is not None and node['kind'] not in ('ai_still', 'stock') and real.get('kind') == 'photo' and real.get('tier') != 'own'
                and not real.get('is_person') and not real.get('faces') and bool(bare(file_of(pictures[node['index']]))))
    hollow = {node['index'] for node in nodes if empty(node)}

    def views(node: dict) -> int:
        """How many other views of the same thing, not shown yet, the sentence's photo can be cut to (at most two are counted)."""
        real = (reals or {}).get(node['index']) or {}
        plain = real.get('kind') == 'photo' and not real.get('is_person') and not real.get('victim')
        shown = state.get('views_shown') or ()
        return min(2, sum(1 for view in real.get('more') or () if not view.get('lent') and (plain or view.get('cutaway'))
                          and str(view.get('key') or view.get('file')) not in shown))

    def passed(node: dict) -> float:
        real = (reals or {}).get(node['index']) or {}
        return 0.0 if node['kind'] == 'ai_still' else STORY_PASSED_OWN if real.get('tier') == 'own' and real.get('kind') == 'photo' and not real.get('is_person') else STORY_PASSED

    def late(place: int, until: float) -> float:
        """The seconds a film that is too short for its time on screen comes in after its sentence began (0.0: it is long enough, or it
        cannot). The picture before it stays that much longer. The storm film of the story's huge wave lasted 12 seconds, the
        sentence and the silence after it 16, and it was left out: the photo of the sentence before was held instead."""
        node = nodes[place]
        if not place or node['kind'] != 'stock':
            return 0.0
        line, short = lines[node['index']], until - node['t'] - plays(node)
        return snap(short + 0.05) if 0.0 < short <= min(STORY_FILM_LATE, (float(line['end']) - float(line['start'])) / 2) - 0.05 else 0.0

    def cost(place: int, until: float) -> float:
        node, length = nodes[place], until - nodes[place]['t'] - late(place, until)
        mode = 'big' if node['mark'].get('big') else 'moving' if node['mark'].get('moving') else ''
        low, best, high = STORY_LENGTH[mode]
        if offset + node['t'] < 30.0:  # The opening half minute: the viewer is still deciding.
            low, best, high = 2.4, min(best, 5.2), min(high, 8.0)
        low = max(low, {'page': 3.5, 'person': 3.0, 'map': 3.5}.get(node['kind'], 0.0))
        if mode == 'big':   # "Then it's Friday, the ninth of April." is three seconds long, and its picture was held for seventeen.
            low = min(low, max(STORY_SHORT, float(lines[node['index']]['end']) - float(lines[node['index']]['start'])))
        if node['index'] in hollow:
            low, best, high = STORY_BARE
        elif node['kind'] not in ('ai_still', 'stock'):
            high += STORY_REAL
        # A photo with other views of the same thing is cut to them while it stands (closer_looks), so its time is shared, as long as
        # it stays inside its own sentence (over the next one it would push that one's photo out): the wreck, with two more views, was passed
        # over because one picture for seventeen seconds is too long.
        more = views(node)
        if more and length > best:
            after = card + float(lines[node['index'] + 1]['start']) - 0.1 if node['index'] + 1 < len(lines) else end
            if until <= after + 0.2:
                length = max(best, length / (1 + more))
        price = abs(math.log(max(length, 0.05) / best)) ** 1.6
        price += 3.0 * max(0.0, low - length) + 0.9 * max(0.0, length - high)
        if length < 1.2:
            price += 50
        if node['kind'] == 'stock':
            price += 1.5 * max(0.0, length - plays(node))
        return price + (0.9 if node['kind'] == 'ai_still' else 0.0)  # Painted pictures only fill.

    count = len(nodes)
    totals, back = [math.inf] * count + [0.0], [count] * count  # From each picture to the end of the chapter.
    for place in range(count - 1, -1, -1):
        for after in range(place + 1, count + 1):
            until = nodes[after]['t'] if after < count else end
            price = cost(place, until) + totals[after]
            # A real photo that is passed over is a loss, and so is a scene that begins on the last scene's picture.
            for skipped in nodes[place + 1:after]:
                price += passed(skipped) + (0.8 if skipped['mark'].get('opens') else 0.0) \
                    + (0.8 if skipped['mark'].get('last') else 0.0)
            if nodes[place]['kind'] not in ('stock', 'page') and any(node['kind'] != 'ai_still' for node in nodes[place + 1:after]):
                price += STORY_LEFT[1] * max(0.0, until - nodes[place]['t'] - (STORY_BARE[2] if nodes[place]['index'] in hollow else STORY_LEFT[0]))
            if price < totals[place]:
                totals[place], back[place] = price, after
        nodes[place]['t'] += late(place, nodes[back[place]]['t'] if back[place] < count else end)
    # The first picture may be the second one there is, brought forward: only when the first is a painted one.
    place, shots = 0, []
    if nodes[0]['kind'] == 'ai_still' and count > 1 and nodes[1]['kind'] != 'ai_still' and nodes[1]['t'] < 5.0 \
            and plays(nodes[1]) >= (nodes[back[1]]['t'] if back[1] < count else end) \
            and (nodes[back[1]]['t'] if back[1] < count else end) <= STORY_FORWARD:
        place, nodes[1]['t'] = 1, 0.0
    while place < count:
        node, after = nodes[place], back[place]
        index, until = node['index'], nodes[after]['t'] if after < count else end
        picture, mark = pictures[index], node['mark']
        shot = {'start': node['t'], 'end': until, 'line': index, 'corner': False, 'framing': 1.0, 'part': 0, 'burst': False, 'section': 'story',
                'reason': 'dread' if mark.get('big') and until - node['t'] >= 8.0 else None}
        if isinstance(picture, dict):
            shot.update(kind='clip', file=str(picture['file']), skip=round(float(picture.get('skip', 0.5)), 4), stock=picture)
        else:
            shot.update(kind='picture', file=str(picture), move=index)
            if (reals or {}).get(index):
                shot['real'] = reals[index]
        # Across two chapters it is a cut: each is a file of its own. So it is between two views of one place: mixed into each
        # other they are a double image, not a change of place.
        there = _place_key(marks[shots[-1]['line']].get('where')) if shots else ''
        if mark.get('opens') and shots and _place_key(mark.get('where')) != there:
            shot['dissolve'] = STORY_DISSOLVE
        again = node['back'] or any(row['file'] == shot['file'] for row in seen)
        if again:
            shot['callback'] = True  # The check knows it: the story is back at this place.
        seen.append({'file': shot['file'], 'sig': node['sig'], 'where': _place_key(mark.get('where')), 'scene': mark['scene'],
                     'at': offset + until, 'back': again})
        shots.append(shot)
        place = after
    state['story_last'] = {key: value for key, value in shots[-1].items() if key not in ('dissolve', 'callback', 'reason')}
    return shots


FILM_OPENING = (2.6, 5.5)  # Seconds a shot of old film that opens a sentence is shown: under it it is a flash, over it the film runs out.
FILM_LEAVES = 2.4          # And this many are left at least for the picture before it and the one after it.


def film_openings(shots: list[dict], films: dict, lines: list[dict], words: list[dict], *, card: float = 0.0, held=()) -> list[dict]:
    """The shots with a few seconds of old film where a sentence begins (films: {sentence: clip}, autopilot._film_cuts); then its own
    picture comes. A sentence with a real photo shows the photo first and ends on the film. Never in a held silence, and never where
    a picture before or after would be left with a flash."""
    starts = sorted(float(word['start']) for word in words)
    for index in sorted(films or {}):
        clip, line = films[index], lines[index] if index < len(lines) else None
        if line is None:
            continue
        lasts = min(FILM_OPENING[1], float(clip.get('duration') or 0.0) - float(clip.get('skip', 0.5)) - 0.1)
        begins, over = card + float(line['start']) - 0.1, card + float(line['end'])
        place = next((place for place, shot in enumerate(shots) if shot['start'] - 0.2 <= begins < shot['end'] - 0.2), None)
        if place is None or lasts < FILM_OPENING[0]:
            continue
        if shots[place].get('real') and shots[place]['line'] == index:
            begins = next((at - 0.1 for at in starts if at >= over - lasts), over - lasts)
            place = next((place for place, shot in enumerate(shots) if shot['start'] - 0.2 <= begins < shot['end'] - 0.2), place)
        shot = shots[place]
        if shot['kind'] != 'picture' or shot.get('card') or (shot.get('real') or {}).get('faces') and shot['line'] == index:
            continue
        start = snap(max(shot['start'], begins))
        if start - shot['start'] < FILM_LEAVES:
            if start - shot['start'] > 0.6:
                continue
            start = shot['start']
        end = snap(next((at - 0.08 for at in reversed(starts) if start + FILM_OPENING[0] <= at - 0.08 <= start + lasts), start + lasts))   # Between two words.
        if shot['end'] - end < FILM_LEAVES:
            if shot['end'] - start > lasts:
                end = snap(shot['end'] - FILM_LEAVES)
            else:
                end = shot['end']
        if end - start < FILM_OPENING[0] or any(start < b and end > a for a, b in held):
            continue
        film = {**{key: shot[key] for key in ('corner', 'framing', 'burst', 'section') if key in shot}, 'start': start, 'end': end, 'line': index,
                'kind': 'clip', 'file': str(clip['file']), 'skip': round(float(clip.get('skip', 0.5)), 4), 'stock': clip, 'part': 0, 'reason': None}
        parts = []
        if start > shot['start']:
            parts.append({**shot, 'end': start})
        elif shot.get('dissolve'):
            film['dissolve'] = shot['dissolve']
        parts.append(film)
        if end < shot['end']:
            rest = {key: value for key, value in shot.items() if key != 'dissolve'}
            if start > shot['start']:
                rest['callback'] = True   # The photo comes back when its film is over: on purpose, for the check (editcheck).
            parts.append({**rest, 'start': end, 'part': int(shot.get('part') or 0) + (start > shot['start'])})
        for part in parts:
            if part.get('reason') == 'dread' and part['end'] - part['start'] < 8.0:
                part['reason'] = None
        shots = [*shots[:place], *parts, *shots[place + 1:]]
    return shots


TAKE_LEAST, TAKE_MOST = 2.4, 8.5  # Seconds a shot of film stays in a photo's place, and the photo beside it at least.


def film_takes(shots: list[dict], takes: dict) -> list[dict]:
    """The shots with moving film in the place of a still of "another one of its type" (takes: {sentence: clip}, autopilot._film_takes). What
    is longer than the film, or than TAKE_MOST, ends on the photo; where a face came between, the film goes on from where it would be.
    A take with 'painted' stands for a painted plane: its film, and the shots that go on from it ('then'), cover as much as they can."""
    out, played = [], {}
    for shot in shots:
        index = shot.get('line')
        take = (takes or {}).get(index)
        if take and take.get('painted') and shot['kind'] == 'picture' and not shot.get('real') and not shot.get('card') and not shot.get('ending'):
            out += _film_over(shot, [take, *(take.get('then') or ())])
            continue
        if take and take.get('act') and shot['kind'] == 'picture' and not shot.get('card') and not shot.get('ending') and not (shot.get('real') or {}).get('is_person'):
            if index not in played:   # The thing is done once, over the sentence that says it, whatever its picture is.
                out += _film_over(shot, [take, *(take.get('then') or ())])
                played[index] = 0.0
                continue
        if not take or shot['kind'] != 'picture' or shot.get('card') or shot.get('ending') or not ((shot.get('real') or {}).get('type') or (shot.get('real') or {}).get('of')):
            out.append(shot)
            continue
        length, begins = shot['end'] - shot['start'], float(take.get('skip', 0.0)) + played.get(index, 0.0)
        lasts = min(length, TAKE_MOST, float(take.get('duration') or 0.0) - begins - 0.1)
        if 0.0 < length - lasts < TAKE_LEAST:
            lasts = length if float(take.get('duration') or 0.0) - begins - 0.1 >= length else length - TAKE_LEAST
        if lasts < min(length, TAKE_LEAST) - 1e-6:
            out.append(shot)
            continue
        end = shot['end'] if length - lasts < 1e-6 else snap(shot['start'] + lasts)
        out.append({**{key: value for key, value in shot.items() if key not in ('real', 'move', 'reason')}, 'end': end, 'kind': 'clip',
                    'file': str(take['file']), 'skip': round(begins, 4), 'stock': take, 'reason': None})
        played[index] = played.get(index, 0.0) + (end - shot['start'])
        if end < shot['end']:
            out.append({**{key: value for key, value in shot.items() if key != 'dissolve'}, 'start': end, 'part': int(shot.get('part') or 0) + 1})
    return out


def _film_over(shot: dict, films: list[dict]) -> list[dict]:
    """A painted shot covered from its start by films, one after the other; what they leave (never a flash) stays painted."""
    out, at = [], shot['start']
    for film in films:
        left, skip = shot['end'] - at, float(film.get('skip', 0.0))
        lasts = min(left, float(film.get('duration') or 0.0) - skip - 0.1)
        if 1e-6 < left - lasts < TAKE_LEAST:
            lasts = left - TAKE_LEAST
        if left < 1e-6 or lasts < min(left, TAKE_LEAST) - 1e-6:
            continue
        end = shot['end'] if left - lasts < 1e-6 else snap(at + lasts)
        out.append({**{key: value for key, value in shot.items() if key not in ('move', 'reason', 'real', 'credit', *(('dissolve',) if out else ()))}, 'start': at, 'end': end,
                    'kind': 'clip', 'file': str(film['file']), 'skip': round(skip, 4), 'stock': film, 'reason': None, 'part': int(shot.get('part') or 0) + len(out)})
        at = end
    if shot['end'] - at > 1e-6:
        out.append({**{key: value for key, value in shot.items() if key != 'dissolve' or not out}, 'start': at, 'part': int(shot.get('part') or 0) + len(out)})
    return out


FACE_SHORTEST = 1.1  # Seconds one face stays, at least: under it a name goes by without one.
FACE_EARLY = 0.05    # He comes this much before his name, between two words: 0.15 was inside the word before it.
FACE_TURN = 4.5      # "Toner, and the navigator, a second lieutenant named Dp Hays": Toner's face goes at the "and", so many seconds early at most.
FACE_STAYS = 2.6     # One man's face over a line that has a picture of its own: after this long the line's picture comes back.
FACE_LEAD = 2.0      # What stood there before the first name stays at least so long, or he is there from the first word: 1.2 s of night sky before "John Woravka" was a flicker.
FACE_LAST, FACE_LENDER = 1.5, 5.0  # The last name of a line gets this long, lent by the next picture when that is on screen for so many seconds.


def _same_photo(one: dict | None, other: dict | None) -> bool:
    """Two records of one photo: a man's portrait is copied once as the line's picture and once as his face."""
    names = [str((record or {}).get('key') or (record or {}).get('source_url') or (record or {}).get('file') or '') for record in (one, other)]
    return bool(names[0]) and names[0] == names[1]


def faces_on_names(shots: list[dict], words: list[dict], *, reals: dict | None = None, lines=(), card: float = 0.0) -> list[dict]:
    """The shots with a cut to each person's face at the moment the voice says the name (a line's real picture brings them along:
    archive.Match.faces, in the order they are said). words and lines are the chapter's; a shot often goes on over the next lines,
    whose own picture was shown before, and their names count too. What stood there before the first name stays until then, and
    comes back when a line names nobody more; who has no photo has the crew's, so no face stands under another name."""
    spoken = [(float(word['start']), re.sub(r"['\u2019]s$|[^\w'\u2019]", '', str(word['word']).casefold()).strip("'\u2019")) for word in words]
    small, stops = SMALL | JOINS, re.compile(r'[,.;:!?\u2014]["\'\u201d\u2019)]*$')
    # Where a sentence may change its picture: after a comma, or before "to Libya".
    gaps = [(at, bool(stops.search(str(before['word'])))) for before, (_, last), (at, word) in zip(words, spoken, spoken[1:])
            if stops.search(str(before['word'])) or word in small and last not in small]
    out, shots = [], [dict(shot) for shot in shots]
    for number, shot in enumerate(shots):
        first = int(shot.get('line') or 0)
        here = [first, *(index for index in range(first + 1, len(lines)) if shot['start'] - 0.3 <= card + float(lines[index]['start']) < shot['end'] - 0.3)]
        record = lambda index: (shot.get('real') if index == first else (reals or {}).get(index)) or {}  # noqa: E731, B023
        if shot['kind'] != 'picture' or shot.get('card') or not any(record(index).get('faces') for index in here):
            out.append(shot)
            continue
        cuts, after = [], shot['start'] - 0.4   # (when, whose picture or None for the shot's own, the line)
        opened = []   # Who is named first in this shot.

        own = shot.get('real') or {}
        his = any(_same_photo(face, own) for face in own.get('faces') or ())   # The line's own picture is the man's portrait.

        def cut(at: float, face, index: int, left: float = FACE_SHORTEST) -> bool:
            if cuts and at - cuts[-1][0] < FACE_SHORTEST or shot['end'] - at < left:  # noqa: B023
                return False
            there = cuts[-1][1] if cuts and cuts[-1][1] is not None else own  # noqa: B023
            if _same_photo(there, own if face is None else face):   # "One of the three is Rip", over Rip: a jump to where it was.
                return False
            cuts.append((at, face, index))  # noqa: B023
            return True

        def turns(at: float, index: int) -> float:
            """Where the sentence turns from the last man to the one named at this time: at its last "and", or the first comma after that
            with time for his face. Everything from there on is said of the next man, and is not said over this one's picture."""
            if not cuts or cuts[-1][1] is None or cuts[-1][2] != index:  # noqa: B023
                return at
            since = cuts[-1][0]  # noqa: B023
            between = [number for number in range(1, len(spoken)) if max(since, at - FACE_TURN) < spoken[number][0] < at]  # noqa: B023
            full = max((number for number in between if re.search(r'[.!?]["\'\u201d\u2019)]*$', str(words[number - 1]['word']))), default=0)
            ands = [number for number in between if number >= full and spoken[number][1] == 'and' and stops.search(str(words[number - 1]['word']))]
            return next((spoken[number][0] for number in between if ands and number >= ands[-1] and stops.search(str(words[number - 1]['word']))
                         and spoken[number][0] - FACE_EARLY - since >= FACE_SHORTEST), at)

        def named(number: int, face: dict) -> float:
            """When the voice begins his name: at "Robert" of "Lieutenant Robert Toner". His face came half a second late, at the surname."""
            calls = {re.sub(r'\W', '', part.casefold()) for part in str(face.get('who') or '').split()} - {'and', ''}
            while number and spoken[number - 1][1] in calls and spoken[number - 1][0] >= max(after, spoken[number][0] - 1.2) and not stops.search(str(words[number - 1]['word'])):  # noqa: B023
                number -= 1
            return spoken[number][0]
        for index in here:
            faces = record(index).get('faces') or ()
            if index != first and (cuts and cuts[-1][1] is not None or his and not cuts):   # A new thought: not under the last man's face.
                base = record(index) if faces and record(index).get('file') else None
                cut(snap(card + float(lines[index]['start']) - 0.1), base, index, 1.6)
            for face in faces:
                place = next((place for place, (at, word) in enumerate(spoken) if after <= at < shot['end'] - 0.3 and word == face.get('said')), None)
                if place is not None:
                    opened.append(face)
                    at, after = named(place, face), spoken[place][0]
                    following = shots[number + 1] if number + 1 < len(shots) else None
                    if shot['end'] - (at - 0.15) < FACE_LAST and following and following['kind'] == 'picture' and not following.get('card') \
                            and following['end'] - following['start'] >= FACE_LENDER:   # "...and Vernon Moore." is the last thing said.
                        shot['end'] = following['start'] = snap(at - 0.15 + FACE_LAST)
                    cut(snap(max(shot['start'], turns(at, index) - FACE_EARLY)), face, index)
            if len(faces) == 1 and cuts and cuts[-1][1] is faces[0] and record(index).get('kind') == 'document':   # The page comes when it is said.
                page = next((at for at, word in spoken if at >= cuts[-1][0] + FACE_SHORTEST and PAGE_SAID.fullmatch(word)), None)
                free = [(at, stop) for at, stop in gaps if page is not None and cuts[-1][0] + FACE_SHORTEST <= at <= page]
                back = next((at for at, stop in reversed(free) if stop), free[-1][0] if free else page)
                if back is None or not cut(snap(back - 0.05), None if index == first else record(index), index, STORY_PART):
                    cuts.pop()   # No room for the page after him: the page alone, as it was.
                    continue
                # "His real name's Harold Ripslinger": it is him from the sentence's first word, not the page for a second and then him.
                since = shot['start'] if index == first else snap(card + float(lines[index]['start']) - 0.1)
                before = [one for one in cuts[:-2] if one[0] < since - 0.01]
                if cuts[-2][0] - since < FACE_TURN and (not before or since - before[-1][0] >= FACE_SHORTEST):
                    cuts[:] = [*before, (since, *cuts[-2][1:]), cuts[-1]]
                continue
            if len(faces) == 1 and cuts and cuts[-1][1] is faces[0] and faces[0].get('kind') != 'document' and not record(index).get('is_person') and (index == first or record(index).get('file')):
                until = card + float(lines[index]['end']) if index < len(lines) else shot['end']
                free = [(at, stop) for at, stop in gaps if cuts[-1][0] + FACE_STAYS <= at < min(until, shot['end'] - STORY_PART)]
                back = next((at for at, stop in free if stop and at - free[0][0] <= 1.2), free[0][0]) if free else None
                if back is not None:
                    cut(snap(back - 0.05), None if index == first else record(index), index, STORY_PART)
        if not cuts:
            out.append(shot)
            continue
        # The first one named, not the second under the first one's name ("That's Hatton and Toner", where Hatton has the crew's photo).
        lead = FACE_LEAD if opened and cuts[0][1] is opened[0] else FACE_SHORTEST
        if cuts[0][0] - shot['start'] < lead and cuts[0][1] is not None and out and _same_photo(out[-1].get('real'), cuts[0][1]):
            cuts.pop(0)   # The same nine men stood there until now: the line's own picture comes, and they are not cut to again.
            if not cuts:
                out.append(shot)
                continue
            cuts[:1] = [(shot['start'], None, first)] if cuts[0][1] is None else [(shot['start'], None, first), cuts[0]]
        elif cuts[0][0] - shot['start'] < lead:
            cuts[0] = (shot['start'], *cuts[0][1:])
        else:
            cuts.insert(0, (shot['start'], None, first))
        for part, (start, face, index) in enumerate(cuts):
            row = {**shot, 'start': start, 'end': cuts[part + 1][0] if part + 1 < len(cuts) else shot['end'], 'part': part, 'line': index}
            if face is not None:
                row.update(file=str(face['file']), real=face, credit=face, move=int(shot.get('move') or 0) + part)
            if part or face is not None:
                row['callback'] = True   # The check knows it: a face comes back on purpose.
            if part:
                row.pop('dissolve', None)
            if row.get('reason') == 'dread' and row['end'] - row['start'] < 8.0:
                row['reason'] = None
            out.append(row)
    return out


WORD_INSIDE = 0.04  # A cut this far inside a word is heard as a slip (measure, editcheck._words_and_effects)...
WORD_LEADS = 0.1    # ...except just before the next word, where an editor puts it. At 0.06 for both, a cut 0.059 inside "finder" was left.
WORD_MOVES = 0.7    # ...and is moved to the nearest gap between two words, at most so many seconds away.


def between_words(shots: list[dict], words: list[dict], *, held=()) -> list[dict]:
    """The shots with every cut that falls inside a word moved to the nearest place between two words. A film ends when it is over, a
    borrowed second when it is used up, and the voice does not wait: four cuts of a video split a word (30 December 2026). No film is asked
    to last longer than it does, no shot becomes a flash, and nothing is cut into a held silence."""
    def lasts(shot: dict) -> float:
        clip = shot.get('stock') or {}
        return float(clip.get('duration') or 1e9) - float(shot.get('skip') or 0.0) - 0.1 if shot['kind'] == 'clip' else 1e9
    shots = [dict(shot) for shot in shots]
    for one, two in zip(shots, shots[1:]):
        at = two['start']
        place = next((place for place, word in enumerate(words) if float(word['start']) + WORD_INSIDE < at < float(word['end']) - WORD_INSIDE), None)
        if place is not None and place + 1 < len(words) and 0 <= float(words[place + 1]['start']) - at <= WORD_LEADS:
            continue
        if place is None or abs(one['end'] - at) > 0.02 or one.get('card') or two.get('card'):
            continue
        near = [snap(float(word['start']) - FACE_EARLY) for word in words[max(0, place - 1):place + 3]]
        if place + 1 == len(words) or float(words[place + 1]['start']) - float(words[place]['end']) > 0.3:
            near.append(snap(float(words[place]['end']) + 0.03))
        free = [to for to in near if abs(to - at) <= WORD_MOVES and to - one['start'] >= min(FACE_SHORTEST, at - one['start'])
                and two['end'] - to >= min(FACE_SHORTEST, two['end'] - at) and to - one['start'] <= max(lasts(one), at - one['start'])
                and two['end'] - to <= max(lasts(two), two['end'] - at) and not any(a < to < b for a, b in held)]
        if free:
            one['end'] = two['start'] = min(free, key=lambda to: abs(to - at))
    return shots


def _breaths(words: list[dict]) -> list[tuple]:
    """Where a sentence may change its picture, as (time, how poor the place is: 0 to 2)."""
    out = []
    for one, two in zip(words, words[1:]):
        gap = float(two['start']) - float(one['end'])
        weight = 0 if re.search(r'[.?!;:\u2014]["\'\u201d\u2019)]*$', one['word']) else 1 if one['word'].rstrip().endswith(',') else 2 if gap >= 0.18 else 3
        if weight < 3:
            out.append((snap(max(float(one['end']) + 0.02, float(two['start']) - 0.08)), weight))
    return out


def standing(shots: list[dict], lines: list[dict], *, card: float, spoken: float) -> dict[int, dict]:
    """{sentence: {'last': the last sentence that begins over its picture, 'file': the picture}} for every picture, painted or real, that the
    finished plan holds longer than AWAY_OVER and that may be left for film. A sentence whose own picture was shown before is said over
    the picture of the sentence before it: a cockpit stood for eighteen seconds under two of them."""
    out: dict[int, dict] = {}
    for shot in shots:
        end = min(shot['end'], max(spoken, shot['start']))
        if (shot['kind'] != 'picture' or shot.get('card') or shot.get('ending') or (shot.get('real') or {}).get('kind') == 'document'
                or shot.get('line') is None or end - shot['start'] <= AWAY_OVER):
            continue
        said = [index for index, line in enumerate(lines) if index >= shot['line'] and card + float(line['start']) < end - AWAY_LEAST]
        out.setdefault(shot['line'], {'last': max(said, default=shot['line']), 'file': str(shot.get('file') or '')})
    return out


def cutaways(shots: list[dict], films: dict, words: list[dict], *, spoken: float, held=()) -> list[dict]:
    """The shots with every picture that would still stand longer than AWAY_OVER left once for moving film of the scene around it
    (films: {sentence: clip}), on a breath, and come back to when the film ends before the sentence does. A man's portrait has no other
    view and is never shown from nearer (closer_looks), so it stood still for twelve seconds. A page is there to be read: it stays."""
    breaths, out, shown = _breaths(words), [], set()
    for shot in shots:
        film, real = films.get(shot.get('line')), shot.get('real') or {}
        end = min(shot['end'], max(spoken, shot['start']))
        if (not film or shot.get('line') in shown or shot['kind'] != 'picture' or shot.get('card') or shot.get('ending')
                or real.get('kind') == 'document' or end - shot['start'] <= AWAY_OVER):
            out.append(shot)
            continue
        skip = float(film.get('skip') or 0.0)
        lasts = float(film.get('duration') or 0.0) - skip - 0.1
        free = [(at, weight) for at, weight in breaths if shot['start'] + AWAY_AFTER <= at <= end - AWAY_LEAST and not any(a - 0.4 < at < b + 0.4 for a, b in held)]
        plans = []
        for at, weight in free:
            if shot['end'] - at <= lasts and not any(at < b and a < shot['end'] for a, b in held):   # The film carries the rest of the sentence.
                plans.append((abs(at - (shot['start'] + (end - shot['start']) * .5)) + 0.6 * weight, at, shot['end']))
            for back, poor in free:
                if AWAY_LEAST <= back - at <= lasts and shot['end'] - back >= STORY_PART:
                    plans.append((abs(at - (shot['start'] + (end - shot['start']) * .38)) + abs(back - at - 4.5) * .5 + 0.6 * (weight + poor), at, back))
        if not plans:
            out.append(shot)
            continue
        _, at, back = min(plans)
        shown.add(shot.get('line'))
        out.append({**shot, 'end': at})
        out.append({**{key: value for key, value in shot.items() if key not in ('real', 'credit', 'move', 'reason', 'closer', 'dissolve', 'callback')},
                    'start': at, 'end': back, 'kind': 'clip', 'file': str(film['file']), 'skip': round(skip, 4), 'stock': film, 'reason': None,
                    'part': int(shot.get('part') or 0) + 1})
        if back < shot['end']:
            out.append({**{key: value for key, value in shot.items() if key != 'dissolve'}, 'start': back, 'part': int(shot.get('part') or 0) + 2,
                        'callback': True, 'move': int(shot.get('move') or 0) + 1})
    return out


def looks_back(shots: list[dict], words: list[dict], *, spoken: float, held=(), earlier=(), suits=None) -> list[dict]:
    """The shots with every picture that still stands longer than BACK_OVER left once, on a breath, for a picture this chapter showed
    earlier: a real one first, then a painted one. Never a page or a person (his face belongs to his own sentence), and never one that
    comes later: it would give the story away. When the chapter has none, a real photo of an earlier chapter (earlier: its shots, with the
    chapter's own seconds since: a negative 'gone') that suits(shot, seconds) says fits what is said there: the sunset of "nearly sixteen
    years go by" stood for twenty seconds, over the men who find the plane too."""
    breaths, out, lent = _breaths(words), [], set()

    def plain(shot: dict) -> bool:
        real = shot.get('real') or {}
        return (shot['kind'] == 'picture' and not shot.get('card') and not shot.get('ending')
                and not (real.get('kind') in ('document', 'portrait') or real.get('is_person') or real.get('victim')))
    for shot in shots:
        start, end = shot['start'], min(shot['end'], max(spoken, shot['start']))
        if shot['kind'] != 'picture' or shot.get('card') or (shot.get('real') or {}).get('kind') == 'document' or end - start <= BACK_OVER:
            out.append(shot)
            continue
        gone = {}
        for other in out:
            gone[other['file']] = other['end']
        free = [(at, weight) for at, weight in breaths if start + 4.5 <= at <= end - 3.0 and not any(a - 0.4 < at < b + 0.4 for a, b in held)]
        plans = [(abs(at - (start + (end - start) * 0.45)) + abs(back - at - BACK_STAYS[1]) + 0.6 * (one + two), at, back)
                 for at, one in free for back, two in free
                 if BACK_STAYS[0] <= back - at <= BACK_STAYS[2] and not any(at < b and a < back for a, b in held)]
        choice = None
        for _, at, back in sorted(plans):
            rested = [other for other in out if plain(other) and other['file'] != shot['file'] and at - gone[other['file']] >= BACK_REST]
            if rested:
                choice = at, back, max(rested, key=lambda other: (bool(other.get('real')), other['end']))
                break
        if choice is None and suits is not None:
            for _, at, back in sorted(plans)[:3]:
                fitting = [(score, number) for number, other in enumerate(earlier) if plain(other) and other.get('real') and other['file'] not in lent
                           and other['file'] != shot['file'] and at - other['gone'] >= BACK_FAR and (score := suits(other, at)) is not None]
                if fitting:
                    choice = at, back, {key: value for key, value in earlier[max(fitting)[1]].items() if key != 'gone'}
                    lent.add(choice[2]['file'])
                    break
        if choice is None:
            out.append(shot)
            continue
        at, back, other = choice
        part, move = int(shot.get('part') or 0), int(shot.get('move') or 0)
        out.append({**shot, 'end': at})
        out.append({**{key: value for key, value in other.items() if key not in ('reason', 'closer', 'dissolve')}, 'line': shot.get('line'), 'start': at,
                    'end': back, 'part': part + 1, 'callback': True, 'move': int(other.get('move') or 0) + 1})
        out.append({**{key: value for key, value in shot.items() if key != 'dissolve'}, 'start': back, 'part': part + 2, 'callback': True, 'move': move + 1})
    return out


def closer_looks(shots: list[dict], marks: list[dict], words: list[dict], *, spoken: float, offset: float = 0.0, held=(), may=None,
                 views=None) -> list[dict]:
    """The shots with every photo that stays too long (STORY_LONGEST) cut, on a breath of the sentence, to a closer look at
    itself: one long line once held one still for 20 seconds. words are the chapter's, in its own seconds; spoken is when the
    last one ends (the quiet end of the video after it is not counted); held are the held silences: nobody cuts into one, and
    the picture of the biggest scene stays through its own. may(shot): whether this photo has the detail for it and shows no
    face (nobody's face is gone close to); 'little' when it only has it for the smaller step, once. The last picture of all ends
    on its wide view. views(shot, count): up to count other real photos of the same place (their records, with 'file'): where
    there are any, the shot is cut to them instead, which is what a film does."""
    breaths, out = _breaths(words), []
    for place, shot in enumerate(shots):
        mark = marks[shot['line']] if shot.get('line', 0) < len(marks) else {}
        end, last = min(shot['end'], max(spoken, shot['start'])), place == len(shots) - 1 and shot['end'] - spoken > 2.0
        length = end - shot['start']
        most = STORY_LONGEST['big' if mark.get('big') else 'moving' if mark.get('moving') else '']
        opening = offset + shot['start'] < 0.05
        if shot['kind'] != 'picture' or shot.get('card') or length <= (STORY_FIRST + 0.6 if opening else most):
            out.append(shot)
            continue
        others = list(views(shot, min(3, max(2, math.ceil(length / most))) - 1)) if views is not None else []
        allowed = True if others else may(shot) if may is not None else True
        if not allowed:
            out.append(shot)
            continue
        steps = others or (STORY_LITTLE if allowed == 'little' else STORY_CLOSER)
        inside = [(at, weight) for at, weight in breaths if shot['start'] + STORY_PART <= at <= end - STORY_PART
                  and not any(a - 0.4 < at < b + 0.4 for a, b in held)]
        cuts, count = [], min(len(steps) + 1, max(2, math.ceil(length / most)))
        for number in range(1, count):
            aim = STORY_FIRST if opening and number == 1 else shot['start'] + length * number / count
            free = [(abs(at - aim) + 0.6 * weight, at) for at, weight in inside if all(abs(at - cut) >= STORY_PART for cut in cuts)]
            if free and min(free)[0] < 0.5 * length:
                cuts.append(min(free)[1])
        if not cuts:
            out.append(shot)
            continue
        times = [shot['start'], *sorted(cuts), shot['end']]
        near = [0.0, *steps][:len(times) - 1]
        if others:
            for part, (start, until) in enumerate(zip(times, times[1:])):
                row = {**shot, 'start': start, 'end': until, 'part': part}
                if part:
                    row.update(file=str(others[part - 1]['file']), real=others[part - 1], move=int(shot.get('move') or 0) + part)
                    row.pop('dissolve', None)
                    row.pop('callback', None)
                if row.get('reason') == 'dread' and until - start < 8.0:
                    row['reason'] = None
                out.append(row)
            continue
        if last:  # The end screen stands on the whole place, not on a detail of it.
            near = near[:0:-1] + [0.0]
        for part, (start, until) in enumerate(zip(times, times[1:])):
            row = {**shot, 'start': start, 'end': until, 'part': part}
            if part:
                row.pop('dissolve', None)
            if near[part]:
                row['closer'] = near[part]
            if part:
                row['callback'] = True  # The same photo on purpose, for the check (editcheck).
            if row.get('reason') == 'dread' and until - start < 8.0:
                row['reason'] = None
            out.append(row)
    return out
