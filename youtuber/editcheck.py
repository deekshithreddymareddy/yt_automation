"""The edit check (EDIT_HOOKS.md H16): does a finished video keep the rules of EDIT_STYLE.md? K01-K51 and a few more.

    python -m youtuber.editcheck outputs/autopilot/<run>              the report in plain words
    python -m youtuber.editcheck <folder> --like outputs/autopilot/<run>   a repaired copy: its pictures are looked up
                                                                      in the run they came from

    result = check(folder, style=editstyle.load(key))     # result['rows'], result['report'], result['before_posting']

A row is pass, warn, fail or skip. Hard rules fail, soft ones warn, and a rule that could not be measured is skipped and
says why: nothing is guessed. A hard rule that was only estimated (no records, so read from the picture or the captions)
warns at most. style=None checks nothing.

The check reads two kinds of evidence. The records say what was meant (shots1.json, captions1.srt, run.json) and the file
says what is there (editscan.py). Old shot lists have no times: the cuts are then found in the picture itself. A shot
list with 'start' and 'end' (shot_rows) is trusted for the times, and the picture is only sampled.

It writes nothing, asks no network and no model, and runs one ffmpeg at a time.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

import numpy as np

from . import editscan, scene_sound
from .editstyle import get, load
from .screen_text import place_name

REAL = ('archive', 'document', 'map', 'stock')
RECORDS = ('archive', 'document', 'map')  # Real pictures of the story itself; stock is real but proves nothing.
FORMATS = ('host', 'document', 'map', 'quote', 'timeline', 'number', 'theory', 'item', 'black', 'photo_run', 'burst')
DRAWN = ('number', 'quote', 'timeline', 'theory', 'item', 'full_card', 'end_bed', 'black')  # Two of one design look the same.
HEAVY = {'number': 'number_callout', 'black': 'black_beat', 'full_card': 'full_card'}  # A shot's kind: its name in the budget.
TAGS = re.compile(r'(?i)^\W*(?:illustration|reconstruction|archive|ai[- ](?:generated|image|picture))\b')  # Says what a picture is, not the story.
CARDS = {'number_card': 'number', 'quote_card': 'quote', 'timeline_card': 'timeline', 'document_card': 'document',
         'map_card': 'map', 'theory_card': 'theory', 'item_card': 'item', 'black_beat': 'black', 'photo': 'archive'}
SOFT_AT_FIRST = ('K37', 'K38', 'K39', 'K40')  # The only hard gates from the first video on; the others warn for three.
# A picture that stays this long makes viewers leave, in any video: over it these rules fail even while the others only warn.
# (A finished video once opened on one house for 66 seconds and was still called ready.)
STUCK = {'K01': 10.0, 'K06': 24.0}
WITH_HIS_FACE = 2.5  # Seconds a name may be read before it is said, when it comes in with the man's own face.
SLACK = 0.9  # Word times read from the captions are estimates: a label may be this much further off before it counts.
# The owner's standing rule (2026-12-22): at least 70% of the picture time of every long video is real, so AI pictures
# fill 30% at most. K15 (warn) and K37 (fail, from the first video on) both read that one number, whatever
# edit_style.json still says (it was written for the older aim of a third, with a hard stop at 45%).
REAL_RULE = ('K15', 'K37')
# A told story (youtuber/story.py) is cut to its scenes, not to a beat: it has no host, no cards and long pictures by design. The
# rules for those do not apply to it (None), and its own limits (cutplan.STORY_LONGEST, STORY_FIRST) stand in for the others.
STORY_RULES = {'K01': 5.8, 'K02': None, 'K03': None, 'K05': None, 'K06': 16.0, 'K07': None, 'K08': None, 'K19': None, 'K20': None, 'K21': None,
               'K22': None, 'K33': None, 'K48': None, 'K51': None, 'X02': (4.0, 9.0), 'X03': None, 'X04': 9.5, 'X05': None, 'X06': None, 'X09': None}
AI_SHARE_MAX = 0.30  # When archive.REAL_TARGET cannot be read.

# Rules of the style that have no K number yet, and the owner's rule on the music. (id, rule, metric, op, value, gate)
EXTRA = (
    ('X01', 'MU1', 'music_gaps', '==', 0, 'hard'),
    ('X02', 'SL1', 'shot_median_s', 'between', 'long.pace.targets.shot_median_s', 'warn'),
    ('X03', 'SL1', 'share_under_2s', 'between', 'long.pace.targets.share_under_2s', 'warn'),
    ('X04', 'SL3', 'first_30s_longest_s', '<=', 'long.pace.opening.first_30s_longest_s', 'warn'),
    ('X05', 'CT1', 'shots_of_exactly_one_sentence', '<=', 0.65, 'warn'),
    ('X06', 'SL5', 'three_equal_shots_in_a_row', '==', 0, 'warn'),
    ('X07', 'GR3', 'shots_darker_than_35', '==', 0, 'warn'),
    ('X08', 'MU6', 'deepest_music_dip_db', '<=', 'long.reveal.music_dip.depth_db', 'warn'),
    ('X10', 'BR6', 'ai_faces_while_a_person_is_named', '==', 0, 'warn'),
    ('X11', 'CT4', 'pictures_before_their_sentence', '<=', 0.05, 'warn'),
    ('X09', 'HO2', 'longest_host_turn_s', '<=', 'long.host.full_frame_turn_max_s', 'warn'),
)

SAYS = {  # metric: (what it is, how a value is written)
    'first_shot_s': ('The first picture stays on for', 's'),
    'first_30s_median_s': ('A usual shot in the first 30 seconds lasts', 's'),
    'cuts_at_sentence_start': ('Cuts that land on the start of a sentence', '%'),
    'cuts_inside_a_word': ('Cuts inside a word', 'n'),
    'holds_over_cap_without_reason': ('Pictures held too long for no reason', 'n'),
    'longest_framing_s': ('The longest single picture', 's'),
    'lag1_autocorrelation': ('Shot lengths come in waves (0 = random, 1 = smooth)', 'x'),
    'fastest_over_slowest_minute': ('The fastest minute against the slowest', 'x'),
    'same_move_twice_in_a_row': ('The same camera move twice running', 'n'),
    'share_of_shots_with_no_motion': ('Shots where the camera stands still', '%'),
    'same_picture_reused_without_callback': ('The same picture shown again (pairs)', 'n'),
    'look_alike_pairs_closer_than_60s': ('Look-alike pictures less than a minute apart (pairs)', 'n'),
    'stock_clips_with_vetoed_tags': ('Stock clips that do not belong in this story', 'n'),
    'shots_with_mean_luma_under_22': ('Almost black shots', 'n'),
    'ai_share_of_picture_time': ('AI pictures, of all picture time', '%'),
    'labels_outside_in_time_tolerance': ('Labels that do not come with the spoken word', 'n'),
    'labels_gone_before_said': ('Labels gone before their fact is spoken', 'n'),
    'names_on_ai_faces': ("A real person's name on an AI face", 'n'),
    'format_changes_per_10min': ('Changes of format in 10 minutes', 'x'),
    'longest_stretch_one_format_s': ('The longest stretch in one format', 's'),
    'host_box_visible_share': ('The host in his corner, of the whole video', '%'),
    'host_full_frame_share': ('The host full screen, of the whole video', '%'),
    'caption_cues_under_0_83s': ('Captions that flash by (under 0.83 s)', 'n'),
    'one_word_caption_cues': ('Captions of one left-over word', 'n'),
    'voice_minus_bed_lu_while_speaking': ('The music sits under the voice by', 'LU'),
    'lowest_pause_level_through_phone_highpass_dbfs': ('The quietest pause, as a phone plays it', 'dB'),
    'effects_on_a_word': ('Sound effects on a spoken word', 'n'),
    'accents_per_min': ('Sound accents a minute', 'x'),
    'integrated_lufs': ('Loudness', 'LUFS'),
    'true_peak_dbtp': ('True peak', 'dB'),
    'top3_pause_values_share': ('Pauses that have one of three exact lengths', '%'),
    'end_bed_s': ('Room for the end screen (a new picture after the last word)', 's'),
    'last_story_picture_s': ('The last picture of the story is held', 's'),
    'short_shot_median_s': ('A usual shot', 's'),
    'short_first_cut_s': ('The first cut comes at', 's'),
    'altered_content_disclosure_on': ('The AI disclosure for YouTube is on', 'yes'),
    'longest_ai_run_shots': ('The longest run of AI pictures', 'n'),
    'longest_ai_run_s': ('The longest run of AI pictures lasts', 's'),
    'longest_stretch_without_real_material_s': ('The longest stretch with nothing real', 's'),
    'real_share_of_screen_time': ('Real footage and photos, of the whole video', '%'),
    'archive_share_of_screen_time': ('Real records of the story (photos, pages, maps), of the whole video', '%'),
    'stock_share_of_screen_time': ('Stock footage, of the whole video', '%'),
    'heavy_treatments_per_10min': ('Heavy effects in 10 minutes', 'x'),
    'heavy_treatments_in_any_30s': ('Heavy effects inside 30 seconds', 'n'),
    'text_events_per_10min': ('Texts on the screen in 10 minutes', 'x'),
    'plain_stretches_per_10min': ('Calm stretches of 40 s or more in 10 minutes', 'x'),
    'full_reveal_devices_per_10min': ('Full reveal treatments in 10 minutes', 'x'),
    'most_plays_of_one_host_clip': ('One host clip is played at least', 'n'),
    'runtime_in_holds_of_8s_or_more': ('Time spent in shots of 8 s or more', '%'),
    'music_gaps': ('Moments where the music stops', 'n'),
    'shot_median_s': ('A usual shot lasts', 's'),
    'share_under_2s': ('Shots under 2 s', '%'),
    'first_30s_longest_s': ('The longest shot in the first 30 seconds', 's'),
    'shots_of_exactly_one_sentence': ('Shots that are exactly one sentence long', '%'),
    'three_equal_shots_in_a_row': ('Three shots of the same length in a row', 'n'),
    'shots_darker_than_35': ('Very dark shots', 'n'),
    'deepest_music_dip_db': ('The deepest music dip, under its usual level', 'dB'),
    'ai_faces_while_a_person_is_named': ("An AI face on the screen while the voice names a real person", 'n'),
    'pictures_before_their_sentence': ('Time a picture is up before the sentence it belongs to', '%'),
    'longest_host_turn_s': ('The longest turn of the host full screen', 's'),
}


def clock(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f'{int(seconds // 60)}:{seconds % 60:04.1f}'


# ----- the records -----------------------------------------------------------------------------------------------

def read_srt(path) -> list[dict]:
    """The captions of an .srt file: {'start', 'end', 'text'}."""
    def at(text: str) -> float:
        hours, minutes, seconds = text.strip().replace(',', '.').split(':')
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    cues = []
    for block in re.split(r'\n\s*\n', Path(path).read_text(encoding='utf-8-sig').strip()):
        rows = block.strip().splitlines()
        number = next((n for n, row in enumerate(rows) if '-->' in row), None)
        if number is not None:
            start, _, end = rows[number].partition('-->')
            cues.append({'start': at(start), 'end': at(end), 'text': ' '.join(rows[number + 1:]).strip()})
    return cues


def words_of(cues: list[dict]) -> list[dict]:
    """The captions' words with estimated times: a cue's words share its time by their length."""
    words = []
    for cue in cues:
        parts = cue['text'].split()
        weight = sum(len(part) + 1 for part in parts) or 1
        at, step = cue['start'], (cue['end'] - cue['start']) / weight
        for part in parts:
            words.append({'word': part, 'start': at, 'end': at + step * (len(part) + 1), 'estimate': True})
            at = words[-1]['end']
    return words


_STOP = re.compile(r"[.!?\u2026]['\"\u2019\u201d)]*$")
_SHORT = re.compile(r"(?:^|\s)(?:mr|mrs|ms|dr|st|no|vs|jr|sr|prof|gen|col|lt|sgt|capt|approx)\.$", re.I)


def sentences_of(words: list[dict]) -> list[dict]:
    """Sentences with their times, from the words."""
    rows, open_ = [], []
    for number, word in enumerate(words):
        open_.append(word)
        text = word['word'].strip()
        after = words[number + 1] if number + 1 < len(words) else None
        ends = bool(_STOP.search(text)) and not _SHORT.search(text)
        if ends and after is not None and not text.endswith(('!', '?')) and after['word'][:1].islower():
            ends = False  # "a car ... on the road", "at 4 p.m. that day"
        if ends or after is None:
            rows.append({'start': open_[0]['start'], 'end': open_[-1]['end'], 'text': ' '.join(w['word'] for w in open_),
                         'words': len(open_)})
            open_ = []
    return rows


def kind_of(row: dict) -> str:
    """What a shot shows: 'ai', 'stock', 'archive', 'document', 'map', 'host', a card's kind, or 'unknown'."""
    source = str(row.get('source') or '')
    if source:
        return {'ai_still': 'ai', 'real_photo': 'archive', 'person': 'archive', 'page': 'document',
                'presenter': 'host'}.get(source, source)
    card = str(row.get('card') or '')
    if card:
        return CARDS.get(card, card)
    if row.get('archive') or row.get('licence'):
        return 'document' if row.get('kind') == 'document' else 'map' if row.get('kind') == 'map' else 'archive'
    if row.get('stock'):
        return 'stock'
    if row.get('kind') in ('host', 'presenter'):
        return 'host'
    name = str(row.get('picture') or row.get('file') or '')
    if name.startswith('picture') or row.get('kind') in ('ai', 'picture'):
        return 'ai'
    return 'stock' if name.lower().endswith('.mp4') else 'archive' if name.startswith('archive') else 'unknown'


def shot_rows(shots: list[dict], lines: list[str], offset: float = 0.0, *, real_of=None) -> list[dict]:
    """For the call site (_studio_chapter): one row for every shot of a chapter, the host's too, with its times in the
    whole video. Everything the check would otherwise have to find in the picture."""
    rows = []
    for shot in shots:
        real = real_of(shot) if real_of else None
        host = shot['kind'] == 'presenter'
        line = shot.get('line')
        row = {'start': round(offset + shot['start'], 3), 'end': round(offset + shot['end'], 3),
               'say': lines[line] if line is not None and 0 <= line < len(lines) else '',
               'picture': '' if host else Path(str(shot.get('picture') or shot.get('file') or '')).name}
        if host:
            row['source'] = 'host'
        elif shot.get('card'):
            row.update(source=CARDS.get(shot['card'], shot['card']), card=shot['card'])
        elif real is not None:
            row['source'] = ('stock' if (real.get('licence') or {}).get('source') == 'Pixabay' else  # A real stock photo (archive.PixabayPhotos).
                             {'document': 'document', 'newspaper': 'document', 'map': 'map'}.get(real.get('kind'), 'archive'))
            row.update(archive=real.get('title'), licence=(real.get('licence') or {}).get('licence'), kind=real.get('kind'),
                       score=real.get('score'))
        elif shot['kind'] == 'clip':
            row.update(source='stock', stock=(shot.get('stock') or {}).get('about'), fit=(shot.get('stock') or {}).get('fit'))
        else:
            row['source'] = 'ai'
        for key in ('corner', 'framing', 'reason', 'section', 'burst', 'tail', 'callback', 'transition', 'punch', 'end_bed'):
            if shot.get(key) is not None:
                row[key] = shot[key]
        move = (shot.get('camera') or {}).get('kind') or (shot['move'] if isinstance(shot.get('move'), str) else None)
        if move:
            row['move'] = move
        for key in ('camera', 'zoom', 'hash'):  # For whoever looks into a video afterwards; the check reads 'move'.
            if shot.get(key) is not None:
                row[key] = shot[key]
        rows.append(row)
    return rows


def read_records(folder, number: int = 1) -> dict:
    """Everything a run's folder says about video number: {'video', 'shots', 'cues', 'about', 'run', 'timed'}."""
    folder = Path(folder)
    run = _json(folder / 'run.json') or {}
    about = next((row for row in run.get('shorts') or [] if row.get('index') == number), None) or {}
    kind = about.get('kind') or run.get('kind') or 'long'
    video = next((folder / name for name in (f'{kind}{number}.mp4', f'long{number}.mp4', f'short{number}.mp4')
                  if (folder / name).is_file()), None)
    if video is None:
        video = next(iter(sorted(folder.glob('*.mp4'), key=lambda path: -path.stat().st_size)), None)
    captions = folder / f'captions{number}.srt'
    if not captions.is_file():
        captions = next(iter(sorted(folder.glob('*.srt'))), None)
    chapters = _json(folder / f'shots{number}.json') or []
    shots = [{**part, 'chapter': index} for index, chapter in enumerate(chapters) for part in chapter.get('parts') or []]
    extra = _json(folder / f'edit{number}.json') or {}  # Labels, sound events and the voice's words, when they are kept.
    return {'folder': folder, 'video': video, 'cues': read_srt(captions) if captions else [], 'shots': shots,
            'about': about, 'run': run, 'labels': extra.get('labels') or about.get('labels'),
            'events': extra.get('events') or about.get('events'), 'words': extra.get('words'),
            'timed': bool(shots) and all('start' in row and 'end' in row for row in shots)}


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _plain(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(text).lower())


def spoken_from(rows: list[dict], sentences: list[dict]) -> list[float | None]:
    """When the sentence of each row starts, both lists in order. A row says one or more whole sentences."""
    said, at = [], 0
    keys = [_plain(sentence['text']) for sentence in sentences]
    for row in rows:
        want, found = _plain(row.get('say')), None
        for start in range(at, min(at + 15, len(keys))):
            joined = ''
            for stop in range(start, min(start + 4, len(keys))):
                joined += keys[stop]
                if joined == want:
                    found = (start, stop)
                    break
                if len(joined) > len(want):
                    break
            if found:
                break
        if found and want:
            said.append(sentences[found[0]]['start'])
            at = found[1] + 1
        else:
            said.append(None)
    return said


# ----- the shots, when the shot list has no times ----------------------------------------------------------------

def measured_shots(seen: dict, rows: list[dict], sentences: list[dict]) -> list[dict]:
    """The shots found in the picture, each with the row of the shot list that belongs to it."""
    end = float(seen['duration'])
    hosts = editscan.host_runs(seen)
    edges = {0.0, end}
    for start, stop in hosts:
        edges |= {round(start, 3), round(min(end, stop), 3)}
    for cut in editscan.find_cuts(seen):
        if not any(start - 0.55 < cut < stop + 0.55 for start, stop in hosts):  # His glide into the corner is no cut.
            edges.add(round(cut, 3))
    marks: list[float] = []
    for edge in sorted(edges):
        if not marks or edge - marks[-1] > 0.12:
            marks.append(edge)
        elif edge == end:
            marks[-1] = end
    starts = spoken_from(rows, sentences)
    free = lambda at: not any(start - 0.3 < at < stop - 0.3 for start, stop in hosts)
    owner: dict[float, dict] = {}
    pops: list[float] = []
    for index, (row, said) in enumerate(zip(rows, starts)):
        if said is None:
            continue
        expect = max(0.0, said - 0.08)
        after = next((value for value in starts[index + 1:] if value is not None), end)
        near = [mark for mark in marks[:-1] if expect - 0.45 <= mark < after - 0.5 and mark not in owner and free(mark)]
        if near and abs(near[0] - expect) < 0.6:
            owner[near[0]] = row
        elif free(expect) and not any(abs(mark - expect) < 0.6 for mark in marks):
            # The list has a new picture here and the file shows no change.
            if near and near[0] - expect < 6.5 and _same_side(seen, expect):
                owner[near[0]] = row  # A planned hold ran on: this row's picture came after it.
            elif _same_picture(seen, expect):
                pops.append(round(expect, 3))  # The same picture, filmed again: the viewer sees one long shot that jumps.
            else:
                marks = sorted(marks + [round(expect, 3)])  # Two very dark pictures, or too little change to see.
                owner[round(expect, 3)] = row
        elif near:
            owner[near[0]] = row
    shots = []
    for start, stop in zip(marks, marks[1:]):
        middle = (start + stop) / 2
        if any(a <= middle < b for a, b in hosts):
            shots.append({'start': start, 'end': stop, 'kind': 'host'})
            continue
        row = owner.get(start)
        shots.append({**(row or {}), 'start': start, 'end': stop, 'kind': kind_of(row) if row else 'unknown',
                      'pops': [at for at in pops if start < at < stop]})
    if len(rows) > 1 and rows[-1].get('say') == rows[-2].get('say') and shots[-1]['kind'] == 'unknown':
        shots[-1].update(rows[-1], kind=kind_of(rows[-1]), tail=True)  # The list's last row is the held last picture.
    return shots


def _same_picture(seen: dict, at: float) -> bool:
    before, after = editscan.copies_in(seen, at - 1.0, at - 0.1, 0.0), editscan.copies_in(seen, at + 0.1, at + 1.0, 0.0)
    if not len(before) or not len(after):
        return False
    return editscan.relation(editscan.signature(before[-1]), editscan.signature(after[0]), {}, 0.86)[0] == 'same'


def _same_side(seen: dict, at: float) -> bool:
    """True when the picture is the same just before and just after at (a hold runs on over a sentence)."""
    before, after = editscan.copies_in(seen, at - 0.7, at), editscan.copies_in(seen, at + 0.1, at + 0.9)
    if not len(before) or not len(after):
        return True
    move = editscan.motion(before[-1], after[0])
    # A new camera move on the same picture jumps by more than a slow push does in half a second.
    return move is not None and abs(move['zoom']) < 2.0 and max(abs(move['x']), abs(move['y'])) < 0.8


def normal_shots(rows: list[dict]) -> list[dict]:
    """The rows of a full shot list (shot_rows) in the check's form. Two rows with one picture in one framing are one
    shot to the viewer, with a jump of the camera in it."""
    shots: list[dict] = []
    for row in sorted(rows, key=lambda row: float(row['start'])):
        shot = {**row, 'start': float(row['start']), 'end': float(row['end']), 'kind': kind_of(row), 'pops': []}
        last = shots[-1] if shots else None
        # A told story's last picture goes dark as its end bed: joined to the story's last shot it was lost, and the check called
        # the ending "a picture held for 30 seconds" with no room for the end screen.
        if last and shot.get('picture') and last.get('picture') == shot['picture'] and not _framings(last, shot) and not shot.get('end_bed'):
            last['pops'].append(shot['start'])
            if isinstance(shot.get('move'), str):
                last['move_out'] = shot['move']  # The move the viewer saw last on this picture.
            last['end'] = shot['end']
        else:
            shots.append(shot)
    return shots


def look(shots: list[dict], seen: dict | None, style: dict) -> None:
    """Adds what the picture itself shows to every shot: brightness, signature and camera move."""
    if seen is None:
        return
    at = seen['at']
    for shot in shots:
        inside = (at >= shot['start'] + 0.15) & (at <= shot['end'] - 0.15)
        if not inside.any():
            inside = (at >= shot['start']) & (at < shot['end'])
        if not inside.any():
            continue
        shot['luma'] = float(seen['luma'][inside].mean())
        copies = editscan.copies_in(seen, shot['start'], shot['end'], 0.3 if shot['end'] - shot['start'] > 1.0 else 0.1)
        if not len(copies):
            continue
        shot['view'] = copies[len(copies) // 2]
        shot['bright'] = float(np.percentile(editscan._full(shot['view'][editscan.PICTURE]), 95))
        if shot['kind'] != 'host':
            shot['signature'] = editscan.signature(shot['view'])
            if len(copies) >= 3 and not seen['keys']:
                shot['camera'] = editscan.motion(copies[0], copies[-1])


def borrow(shots: list[dict], other: list[dict], style: dict) -> int:
    """Shots nobody described get the row of the same picture in another video (--like). How many were found."""
    same, alike = get(style, 'long.dedupe.same_picture', {}), get(style, 'long.dedupe.look_alike.thumb_correlation_min', 0.86)
    count = 0
    for shot in shots:
        if shot['kind'] != 'unknown' or 'signature' not in shot:
            continue
        best = (0.0, None)
        for row in other:
            if 'signature' in row and row['kind'] not in ('unknown', 'host'):
                name, match = editscan.relation(shot['signature'], row['signature'], same, alike)
                if name == 'same' and match > best[0]:
                    best = (match, row)
        if best[1] is not None:
            shot.update({key: value for key, value in best[1].items()
                         if key in ('kind', 'picture', 'stock', 'archive', 'licence', 'fit')}, borrowed=True)
            count += 1
    return count


# ----- the measuring ---------------------------------------------------------------------------------------------

class Notes:
    """The measures with where they were found and how sure they are."""

    def __init__(self):
        self.value, self.where, self.basis, self.missing = {}, {}, {}, {}

    def add(self, metric: str, value, where=(), basis: str = 'measured') -> None:
        if value is None:
            self.missing.setdefault(metric, 'there was nothing to measure')
            return
        self.value[metric] = round(value, 3) if isinstance(value, float) else value
        self.where[metric], self.basis[metric] = list(where), basis

    def skip(self, why: str, *metrics: str) -> None:
        for metric in metrics:
            if metric not in self.value:
                self.missing[metric] = why


def autocorrelation(lengths: list[float]) -> float:
    if len(lengths) < 4:
        return 0.0
    values = np.asarray(lengths, float) - np.mean(lengths)
    power = float((values ** 2).sum())
    return float((values[1:] * values[:-1]).sum() / power) if power > 1e-9 else 0.0


def measure(shots, words, cues, labels, events, mix, video=None, *, style: dict, about: dict | None = None,
            run: dict | None = None, seen: dict | None = None, timed: bool = True) -> dict:
    """Every number the rules ask for. shots: rows with 'start', 'end' and 'kind' (normal_shots or measured_shots);
    words: with times; labels: {'start', 'end', 'text'} or None when they are not known; events: the sound effects
    ({'time', 'length', 'name'}) or None; mix: editscan.sound(video). seen (editscan.scan) is only made here when
    video is given and it is missing. timed: the shots come from the records, not from the picture."""
    about, run, note = about or {}, run or {}, Notes()
    if seen is None and video is not None:
        seen = editscan.scan(video, keys=timed and editscan.keys_will_do(video))
        look(shots, seen, style)
    sentences = sentences_of(words)
    duration = float(seen['duration'] if seen else max([s['end'] for s in shots] or [0.0]))
    if not shots or duration <= 0:
        note.skip('no shots were found', *(row['metric'] for row in checks_of(style)))
        return {'value': note.value, 'where': note.where, 'basis': note.basis, 'missing': note.missing,
                'duration': duration, 'shots': 0}
    portrait = bool(seen) and seen['height'] > seen['width']
    if portrait or about.get('kind') == 'short':
        _short(note, shots, duration)
    else:
        _ending(note, shots, sentences[-1]['end'] if sentences else None, duration, style, story=bool(about.get('story')))
        _pace(note, shots, sentences, duration, timed)
        _holds(note, shots, about, style)
        _sources(note, shots, duration)
        _labels(note, shots, labels, sentences, words, about, run)
        _faces_and_names(note, shots, sentences, about, seen)
        _formats(note, shots, labels, about, duration, style)
        _host(note, shots, seen, duration, str(about.get('look') or run.get('look') or ''))
        _captions(note, cues)
    _pictures(note, shots, about, style, seen)
    _moves(note, shots, seen, timed)
    _words_and_effects(note, shots, words, events, mix, duration)
    _sound(note, mix, sentences, duration, about, style)
    _disclosure(note, about, run)
    return {'value': note.value, 'where': note.where, 'basis': note.basis, 'missing': note.missing,
            'duration': duration, 'shots': len(shots)}


def _length(shot: dict) -> float:
    return shot['end'] - shot['start']


def _story(shots: list[dict]) -> list[dict]:
    return [shot for shot in shots if not shot.get('end_bed') and not shot.get('tail')]


def _at(shot: dict, text: str = '') -> str:
    return f"{clock(shot['start'])} {text}".strip()


def _bed_at(shots: list[dict]) -> int | None:
    """Where the shot list puts the end bed: the bed itself, or (without one) the picture planned for the end."""
    sure = next((n for n, shot in enumerate(shots) if shot.get('end_bed') or shot['kind'] == 'end_bed'), None)
    return sure if sure is not None else next((n for n, shot in enumerate(shots) if shot.get('reason') == 'end_bed'), None)


def _ending(note: Notes, shots: list[dict], last_word: float | None, duration: float, style: dict, story: bool = False) -> None:
    """Marks the end bed: what is shown after the last word, when it is not a picture we have just seen. The shot list may
    name it (the voice may still run over its first seconds); the last story picture may be a shot of its own before it.
    story: a told story ends on its last picture growing dark, by design: that is its room for the end screen."""
    same = get(style, 'long.dedupe.same_picture', {})
    named = _bed_at(shots)
    if named is None and last_word is None:
        return note.skip('there are no captions, so the last word is not known', 'end_bed_s', 'last_story_picture_s')
    after = shots[named:] if named is not None else [shot for shot in shots if shot['start'] >= last_word - 0.25]
    told, story = story and named is not None, shots[:len(shots) - len(after)]
    if not after:
        final = shots[-1]
        note.add('end_bed_s', 0.0, [f'the last picture runs to the end ({clock(duration)})'])
        note.add('last_story_picture_s', _length(final), [_at(final)])
        return
    first, repeat = after[0], None
    for shot in reversed(story):
        if first['start'] - shot['end'] >= 60:
            break
        named_same = first.get('picture') and first.get('picture') == shot.get('picture')
        if named_same or 'signature' in first and 'signature' in shot \
                and editscan.relation(first['signature'], shot['signature'], same, 0.86)[0] == 'same':
            repeat = shot
            break
    if first.get('kind') == 'unknown' and repeat is not None:
        first['kind'] = repeat['kind']
    # An old shot list's last row is the held last picture ('tail'); with no look at the picture that is all there is to go by.
    if told:
        repeat = None
    held_over = bool(first.get('tail')) and named is None and 'signature' not in first and not first.get('picture')
    if repeat is not None or held_over:
        first['tail'] = True
        final = story[-1] if story else first
        held = duration - final['start'] if repeat is final or repeat is None else duration - first['start']
        note.add('end_bed_s', 0.0, [_at(first, f'{duration - first["start"]:.1f} s of a picture the viewer has just seen')])
        note.add('last_story_picture_s', held, [_at(final if repeat is final else first)])
        for shot in after:
            shot['tail'] = True  # Judged by the two rules above, not again as a long hold.
        return
    for shot in after:
        shot['end_bed'] = True
    note.add('end_bed_s', duration - first['start'], [_at(first)])
    if story:
        note.add('last_story_picture_s', _length(story[-1]), [_at(story[-1])])


def _pace(note: Notes, shots: list[dict], sentences: list[dict], duration: float, timed: bool) -> None:
    story = _story(shots)
    if len(story) < 3:
        note.skip('fewer than three shots were found', 'first_shot_s', 'first_30s_median_s', 'cuts_at_sentence_start')
        return
    lengths = [_length(shot) for shot in story]
    opening = [shot for shot in story if shot['start'] < 30.0]
    note.add('first_shot_s', lengths[0], [_at(story[0])])
    note.add('first_30s_median_s', statistics.median(map(_length, opening)),
             [f'{_length(shot):.1f}' for shot in opening])
    longest = max(opening, key=_length)
    note.add('first_30s_longest_s', _length(longest), [_at(longest)])
    note.add('shot_median_s', statistics.median(lengths))
    note.add('share_under_2s', sum(value < 2.0 for value in lengths) / len(lengths))
    held = [shot for shot in shots if _length(shot) >= 8.0 and not shot.get('end_bed')]
    note.add('runtime_in_holds_of_8s_or_more', sum(map(_length, held)) / duration,
             [_at(shot, f'{_length(shot):.1f} s') for shot in sorted(held, key=_length, reverse=True)])
    note.add('lag1_autocorrelation', autocorrelation(lengths))
    triples = [story[i] for i in range(len(story) - 2) if min(lengths[i:i + 3]) >= 1.6
               and max(lengths[i:i + 3]) - min(lengths[i:i + 3]) <= 0.1 * max(lengths[i:i + 3])]
    note.add('three_equal_shots_in_a_row', len(triples), [_at(shot) for shot in triples])
    end = story[-1]['end']
    minutes = [sum(m * 60 <= shot['start'] < m * 60 + 60 for shot in story[1:]) for m in range(int(end // 60))]
    if len(minutes) >= 3 and min(minutes) > 0:
        note.add('fastest_over_slowest_minute', max(minutes) / min(minutes),
                 ['cuts in each minute: ' + ', '.join(map(str, minutes))])
    else:
        note.skip('the video is under three minutes', 'fastest_over_slowest_minute')
    if not sentences:
        note.skip('there are no captions to compare with', 'cuts_at_sentence_start', 'shots_of_exactly_one_sentence',
                  'pictures_before_their_sentence')
        return
    if timed:
        ahead = [(shot, min(said - shot['start'], _length(shot))) for shot, said in zip(story, spoken_from(story, sentences))
                 if said is not None and said - shot['start'] > 0.5 and shot['kind'] in ('ai', 'archive', 'stock') and not shot.get('burst')]
        note.add('pictures_before_their_sentence', sum(early for _, early in ahead) / duration,
                 [_at(shot, f'{early:.1f} s early') for shot, early in sorted(ahead, key=lambda row: -row[1])])
    else:
        note.skip('the shot list has no times', 'pictures_before_their_sentence')
    starts = np.array([sentence['start'] for sentence in sentences])
    cuts = np.array([shot['start'] for shot in story[1:]])
    gap = cuts[:, None] - starts[None, :]
    on = ((gap >= -0.6) & (gap <= 0.25)).any(axis=1)
    note.add('cuts_at_sentence_start', float(on.mean()), [f'{int(on.sum())} of {len(cuts)} cuts'])
    one = 0
    for shot in story:
        inside = [s for s in sentences if shot['start'] - 0.25 <= s['start'] < shot['end'] - 0.35]
        one += len(inside) == 1 and abs(inside[0]['start'] - shot['start']) < 0.7 and inside[0]['end'] <= shot['end'] + 0.25
    note.add('shots_of_exactly_one_sentence', one / len(story), [f'{one} of {len(story)} shots'])


def _reason(shot: dict, beats: list[float]) -> str:
    if shot.get('reason'):
        return str(shot['reason'])
    if shot['kind'] in ('document', 'map', 'timeline', 'quote'):
        return shot['kind']
    # A held chill beat covers its payoff line: from about two seconds before its last word to after it.
    return 'reveal' if any(shot['start'] <= at - 1.0 and shot['end'] >= at + 1.0 for at in beats) else ''


def _holds(note: Notes, shots: list[dict], about: dict, style: dict) -> None:
    free, known = get(style, 'long.holds.cap_without_reason_s', {}), get(style, 'long.holds.cap_with_reason_s', {})
    limit = float(get(style, 'long.holds.absolute_cap_s', 12.0))
    beats = [float(row['at']) for row in about.get('chill_beats') or [] if row.get('at') is not None]
    over = []
    for shot in _story(shots):
        reason = _reason(shot, beats)
        if reason == 'dread' and shot['kind'] == 'ai':
            reason = 'dread_ai_still'
        plain = {'ai': 'ai_still', 'stock': 'stock', 'host': 'host_full'}.get(shot['kind'], 'real_photo')
        cap = min(limit, max(float(free.get(plain, 8.0)), float(known.get(reason, 0.0))))
        if _length(shot) > cap + 0.15:
            over.append((shot, cap))
    note.add('holds_over_cap_without_reason', len(over),
             [_at(shot, f'{_length(shot):.1f} s (at most {cap:g}, {NAME.get(shot["kind"], shot["kind"])})')
              for shot, cap in sorted(over, key=lambda row: -_length(row[0]))])
    longest = max(_story(shots), key=_length, default=None)
    if longest:
        note.add('longest_framing_s', _length(longest), [_at(longest, NAME.get(longest['kind'], longest['kind']))])


NAME = {'ai': 'AI picture', 'stock': 'stock video', 'archive': 'real photo', 'document': 'real page', 'map': 'map',
        'host': 'the host', 'unknown': 'picture'}


UNKNOWN = 'the shot list does not say where the pictures come from (use --like with the run they came from)'


def _unknown(shots: list[dict]) -> float:
    """The share of the picture time whose source nobody wrote down."""
    pictures = [shot for shot in shots if shot['kind'] not in ('host', 'end_bed', 'black')]
    return sum(_length(shot) for shot in pictures if shot['kind'] == 'unknown') / max(sum(map(_length, pictures)), 0.001)


def _sources(note: Notes, shots: list[dict], duration: float) -> None:
    metrics = ('ai_share_of_picture_time', 'longest_ai_run_shots', 'longest_ai_run_s', 'real_share_of_screen_time',
               'longest_stretch_without_real_material_s', 'archive_share_of_screen_time', 'stock_share_of_screen_time')
    seconds = Counter()
    for shot in shots:
        seconds[shot['kind']] += _length(shot)
    pictures = sum(value for kind, value in seconds.items() if kind not in ('host', 'end_bed', 'black'))
    if not pictures:
        return note.skip('no picture shots were found', *metrics)
    if _unknown(shots) > 0.1:
        return note.skip(UNKNOWN, *metrics)
    basis = 'measured' if not seconds['unknown'] else 'estimate'
    note.add('ai_share_of_picture_time', seconds['ai'] / pictures, basis=basis)
    real = sum(seconds[kind] for kind in REAL)
    records = sum(seconds[kind] for kind in RECORDS)
    count = sum(shot['kind'] in RECORDS for shot in shots)
    note.add('real_share_of_screen_time', real / duration, basis=basis)
    note.add('archive_share_of_screen_time', records / duration, [f'{count} real picture{"" if count == 1 else "s"} of the story'], basis)
    note.add('stock_share_of_screen_time', seconds['stock'] / duration, basis=basis)
    rows, open_ = [], []
    for shot in shots + [{'kind': 'end'}]:
        if shot['kind'] == 'ai':
            open_.append(shot)
        elif open_:
            rows.append(open_)
            open_ = []
    span = lambda run: run[-1]['end'] - run[0]['start']
    most, long = max(rows, key=len, default=[]), max(rows, key=span, default=[])
    note.add('longest_ai_run_shots', len(most), [f"{clock(most[0]['start'])}-{clock(most[-1]['end'])}"] if most else [], basis)
    note.add('longest_ai_run_s', span(long) if long else 0.0,
             [f"{clock(run[0]['start'])} {span(run):.0f} s" for run in sorted(rows, key=span, reverse=True)[:4]], basis)
    story_end = next((shot['start'] for shot in shots if shot.get('end_bed') or shot.get('tail')), duration)
    gaps, at = [], 0.0
    for shot in shots:
        if shot['kind'] in REAL:
            gaps.append((shot['start'] - at, at))
            at = shot['end']
    gaps.append((story_end - at, at))
    gaps.sort(reverse=True)
    note.add('longest_stretch_without_real_material_s', gaps[0][0],
             [f'{clock(start)}-{clock(start + long)} ({long:.0f} s)' for long, start in gaps[:4] if long > 20], basis)


def _pictures(note: Notes, shots: list[dict], about: dict, style: dict, seen: dict | None) -> None:
    metrics = ('same_picture_reused_without_callback', 'look_alike_pairs_closer_than_60s', 'shots_with_mean_luma_under_22',
               'shots_darker_than_35')
    stock = [shot for shot in shots if shot['kind'] == 'stock' and shot.get('stock')]
    if stock:
        from . import pictures as rules  # The veto words' own rules (weak words, story years) live there.
        terms = rules.veto_terms(style, genre=about.get('genre') or style.get('parent', ''), era=str(about.get('era') or ''),
                                 region=str(about.get('region') or ''), story=f"{about.get('title', '')} {about.get('topic', '')}")
        wrong = [(shot, rules.vetoed(shot['stock'], terms)) for shot in stock] if terms else []
        note.add('stock_clips_with_vetoed_tags', sum(bool(found) for _, found in wrong),
                 [_at(shot, 'tagged ' + ', '.join(found[:3])) for shot, found in wrong if found], 'record')
    else:
        note.skip('the shot list names no stock clip', 'stock_clips_with_vetoed_tags')
    judged = [shot for shot in shots if shot['kind'] not in ('host', 'black') and shot.get('luma') is not None]
    if seen is None or not judged:
        return note.skip('the picture was not looked at', *metrics)
    unseen = sum(shot['kind'] not in ('host', 'black') for shot in shots) - len(judged)
    basis = 'measured' if not unseen else 'estimate'
    floor, low = float(get(style, 'long.grade.never_below_mean_luma', 22)), float(get(style, 'long.grade.mean_luma', [35, 170])[0])
    night, light = get(style, 'long.grade.night_shot_mean_luma_min', 28), get(style, 'long.grade.night_shot_p95_luma_min', 110)
    black = [shot for shot in judged if shot['luma'] < floor]
    dark = [shot for shot in judged if floor <= shot['luma'] < low
            and not (shot['luma'] >= night and shot.get('bright', 0) >= light)]
    say = lambda shot: _at(shot, f"brightness {shot['luma']:.0f} of 255 for {_length(shot):.1f} s")
    note.add('shots_with_mean_luma_under_22', len(black), map(say, black), 'measured' if black else basis)
    note.add('shots_darker_than_35', len(dark), map(say, dark), 'measured' if dark else basis)
    same_rule, alike_rule = get(style, 'long.dedupe.same_picture', {}), get(style, 'long.dedupe.look_alike', {})
    limit, apart = float(alike_rule.get('thumb_correlation_min', 0.86)), float(alike_rule.get('min_gap_s', 60))
    same, alike = [], []
    # A card is drawn over a dimmed picture of the story, and two cards of one design are alike on purpose.
    # A chapter's title is drawn over its own first picture, dimmed.
    titles = [float(row['start']) for row in (about.get('chapters') or [])[1:]]
    title = lambda shot: _length(shot) <= 3.2 and any(abs(shot['start'] - at) < 0.6 for at in titles)
    rows = [shot for shot in shots if ('signature' in shot or shot.get('picture')) and shot['kind'] not in ('host', *DRAWN)
            and not shot.get('card') and not title(shot)]
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a.get('callback') or b.get('callback') or b.get('end_bed') or _framings(a, b):   # The last picture grows quiet: it does not come back.
                continue
            name = editscan.relation(a['signature'], b['signature'], same_rule, limit)[0] if 'signature' in a and 'signature' in b else None
            if a.get('picture') and a.get('picture') == b.get('picture') and not (a['kind'] == 'stock' and b['start'] - a['end'] >= apart):
                name = 'same'  # A stock clip may come back after a minute with another part of it (DD3): then only its look counts.
            if name is None:
                continue
            if name == 'same':
                same.append((a, b))
            elif b['start'] - a['end'] < apart and not a['kind'] == b['kind'] == 'document':  # Two pages of one file look alike.
                alike.append((a, b))
    note.add('same_picture_reused_without_callback', len(same), _groups(same), 'measured' if same else basis)
    group = {}
    for a, b in same:
        ids = {id(a), id(b)} | group.get(id(a), set()) | group.get(id(b), set())
        group.update((one, ids) for one in ids)
    alike = [(a, b) for a, b in alike if id(b) not in group.get(id(a), ())]  # Already counted as the same picture.
    note.add('look_alike_pairs_closer_than_60s', len(alike), [f"{clock(a['start'])} and {clock(b['start'])}" for a, b in alike], basis)


def _framings(a: dict, b: dict) -> bool:
    """A planned second framing of one picture: the shot list says so, and it is clearly closer or wider (CT8)."""
    if not a.get('picture') or a.get('picture') != b.get('picture'):
        return False
    first, second = float(a.get('framing') or 1.0), float(b.get('framing') or 1.0)
    return max(first, second) / min(first, second) >= 1.25


def _groups(pairs) -> list[str]:
    """Pairs of the same picture as groups: '3:18.9 = 3:28.7 = 3:59.3'."""
    groups: list[list[float]] = []
    for a, b in pairs:
        found = [group for group in groups if a['start'] in group or b['start'] in group]
        joined = sorted({a['start'], b['start'], *(at for group in found for at in group)})
        groups = [group for group in groups if group not in found] + [joined]
    return [' = '.join(clock(at) for at in group) for group in sorted(groups)]


def _moves(note: Notes, shots: list[dict], seen: dict | None, timed: bool) -> None:
    metrics = ('same_move_twice_in_a_row', 'share_of_shots_with_no_motion')
    stills = ('ai', 'archive', 'document')
    named = [shot for shot in shots if shot['kind'] in stills and isinstance(shot.get('move'), str)]
    record = bool(named) and len(named) >= 0.8 * sum(shot['kind'] in stills for shot in shots)
    if not record and (seen is None or seen['keys']):
        return note.skip('the shot list names no camera moves and only sample frames were looked at', *metrics)
    move = lambda shot: shot.get('move') if record else editscan.move_name(shot.get('camera'))
    # A picture held over a long sentence gets a second move: what follows is compared with that one, the last the viewer saw.
    # (A push in, then a pull out, then the next picture's push in was counted as two push-ins running, nine times in a video.)
    leaves = lambda shot: (shot.get('move_out') or shot.get('move')) if record else move(shot)
    basis = 'record' if record else 'estimate'  # Falling snow and walking people blur the measured move.
    twice = [(a, leaves(a)) for a, b in zip(shots, shots[1:]) if a['kind'] in stills and b['kind'] in stills
             and leaves(a) and leaves(a) == move(b) and leaves(a) != 'static'
             and not (b.get('end_bed') and a.get('picture') and a.get('picture') == b.get('picture'))]  # One move, going dark.
    note.add('same_move_twice_in_a_row', len(twice), [_at(shot, name.replace('_', ' ')) for shot, name in twice], basis)
    judged = [shot for shot in shots if shot['kind'] not in ('host', 'black') and _length(shot) >= 1.5]
    known = [shot for shot in judged if move(shot)]
    if not known:  # The host alone, or nothing at all: there is no picture whose movement could be judged.
        return note.skip('no pictures are shown', 'share_of_shots_with_no_motion')
    if len(known) < 0.5 * len(judged):
        return note.skip('too few camera moves could be followed', 'share_of_shots_with_no_motion')
    still = [shot for shot in known if move(shot) == 'static']
    note.add('share_of_shots_with_no_motion', len(still) / len(known),
             [_at(shot, NAME.get(shot['kind'], '')) for shot in still], basis)


# ----- labels ----------------------------------------------------------------------------------------------------

_CARDINAL = {word: n for n, word in enumerate('one two three four five six seven eight nine ten eleven twelve thirteen '
                                              'fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(), 1)}
_ORDINAL = {word: n for n, word in enumerate('first second third fourth fifth sixth seventh eighth ninth tenth eleventh '
                                             'twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth '
                                             'nineteenth twentieth'.split(), 1)}
_ORDINAL.update({f'{tens}{word}': base + n for tens, base in (('twenty', 20), ('thirty', 30))
                 for word, n in list(_ORDINAL.items())[:9]}, thirtieth=30)
_MONTHS = set('january february march april may june july august september october november december'.split())
_SMALL = set('the of a an in on at and to by for from late early mid'.split())
_PLACE = set('pass river lake street road mountain mountains mount forest oblast county city town village island valley '
             'peak hill hills camp ravine slope tent house hotel station bridge highway state province district north '
             'south east west northern southern eastern western sea bay coast park woods case file court'.split())


def _tokens(text: str, count: bool = False) -> list[str]:
    """Lower-case words; numbers as digits ('twentieth' and '20th' are 20). count: 'nine' is 9 too (not in a date:
    'the only one of the ten' is not the first of the month)."""
    out = []
    for word in re.findall(r"[^\W_]+", re.sub(r'(?i)\b(twenty|thirty)-(?=\w)', r'\1', str(text).lower())):
        digits = re.fullmatch(r'(\d+)(?:st|nd|rd|th|s)?', word)
        out.append(digits.group(1) if digits else str(_ORDINAL.get(word, _CARDINAL.get(word, word) if count else word)))
    return out


def _weight(token: str) -> float:
    return 0.5 if re.fullmatch(r'1\d{3}|20\d\d', token) or token in _MONTHS else 2.0


def spoken_at(label: str, start: float, words: list[dict], before: float = 12.0, after: float = 15.0):
    """(first, last) time at which the voice says what the label says, near its start; None when it never does. A label
    of two parts ('26 FEBRUARY 1959 \u00b7 KHOLAT SYAKHL') may come with either one: the nearer of the two counts."""
    near = [word for word in words if start - before <= word['start'] <= start + after]
    found = []
    for part in re.split(r'[,\u00b7|\n]|\s[-\u2013\u2014]\s', label):
        want = [token for token in _tokens(part) if token not in _SMALL]
        dated = any(token in _MONTHS for token in want)
        want = list(dict.fromkeys(token for token in _tokens(part, not dated) if token not in _SMALL))
        if not want:
            continue
        total, best = sum(map(_weight, want)), None
        heard = [set(_tokens(word['word'], not dated)) & set(want) for word in near]
        for i, first in enumerate(heard):
            if not first:
                continue
            seen, last = set(), i
            for j in range(i, min(len(near), i + 5 + len(want))):
                if heard[j] - seen:
                    seen |= heard[j]
                    last = j
            value = sum(map(_weight, seen))
            # Half of it must be said; of a name of two words the last one, or both ("Yuri" alone may be another Yuri).
            if value < 0.5 * total or (value <= 0.5 * total and len(want) > 1 and want[-1] not in seen):
                continue
            row = (value, -abs(near[i]['start'] - start), near[i]['start'], near[last]['end'])
            if best is None or row[:2] > best[:2]:
                best = row
        if best is not None:
            found.append(best[2:])
    return min(found, key=lambda row: abs(row[0] - start), default=None)


def tidy_labels(labels: list[dict], text: str) -> list[dict]:
    """Labels read from the picture, with a misread letter put right when the word is one of the script's."""
    import difflib
    known = {}
    for word in re.findall(r"[^\W\d_][\w'\u2019-]{3,}", text + ' ' + ' '.join(_MONTHS)):
        known.setdefault(word.lower(), word)

    def right(match) -> str:
        word = match.group(0)
        if word.lower() in known:
            return word
        close = difflib.get_close_matches(word.lower(), known, 1, 0.8)
        return word if not close else close[0].upper() if word.isupper() else close[0].capitalize() if word[0].isupper() else close[0]

    return [{**label, 'text': re.sub(r"[^\W\d_]{4,}", right, label['text'])} for label in labels]


def _is_name(text: str, region: str) -> bool:
    """A label that names a person: capitalised words only, no digits, nothing that is a place."""
    head = re.split(r'[,\u00b7\n]', text)[0].strip()
    words = re.findall(r"[^\W\d_][\w'\u2019-]*", head)
    places = _PLACE | set(_tokens(region))
    return 2 <= len(words) <= 4 and not re.search(r'\d', text) and all(w[:1].isupper() for w in words) \
        and not any(w.lower() in places or w.lower() in _MONTHS for w in words) and not place_name(words)


def _told(labels) -> list[dict]:
    """The labels that tell the story: not the tags that say what a picture is (ILLUSTRATION, ARCHIVE \u00b7 1959)."""
    return [label for label in labels or [] if not TAGS.match(str(label.get('text') or ''))
            and not str(label.get('kind') or '').startswith(('provenance', 'safety', 'chapter'))]


def _labels(note: Notes, shots, labels, sentences, words, about: dict, run: dict) -> None:
    metrics = ('labels_outside_in_time_tolerance', 'labels_gone_before_said', 'names_on_ai_faces')
    if labels is None:
        return note.skip('the labels are not in the records and none of the typewriter kind was found', *metrics)
    if not words:
        return note.skip('there are no captions to compare with', *metrics)
    known = [label for label in _told(labels) if label.get('text') and label.get('sure', 1.0) >= 0.6]
    sure = not any(word.get('estimate') for word in words)
    slack = 0.0 if sure else SLACK
    off, gone, region = [], [], f"{about.get('region') or ''}"
    for label in known:
        said = spoken_at(label['text'], label['start'], words)
        if said is None:
            continue
        lead = said[0] - label['start']  # Over 0: the label comes before the word.
        if (label.get('kind') == 'name' or _is_name(label['text'], region)) and 0 < lead <= WITH_HIS_FACE and any(abs(label['start'] - shot['start']) <= 0.3 for shot in shots):
            continue   # "...and the radio operator, Robert LaMotte": his name stands under his face from the moment it comes.
        if label['end'] < said[0] - 0.05:
            gone.append((label, lead))
        if lead > 0.1 + slack or lead < -0.3 - slack - (0.4 if not sure else 0.0):
            off.append((label, lead))
    say = lambda row: f"{clock(row[0]['start'])} \"{row[0]['text']}\" " + (f'{row[1]:.1f} s early' if row[1] > 0 else f'{-row[1]:.1f} s late')
    basis = 'record' if sure else 'measured'
    note.add('labels_outside_in_time_tolerance', len(off), map(say, off), basis)
    note.add('labels_gone_before_said', len(gone), map(say, gone), basis)
    names = [label for label in known if label.get('kind') == 'name' or _is_name(label['text'], region)]
    wrong = []
    for label in names:
        for shot in shots:
            shared = min(shot['end'], label['end']) - max(shot['start'], label['start'])
            if shot['kind'] == 'ai' and shared > 0.5 and _face(shot.get('view')):
                wrong.append((label, shot))
                break
    note.add('names_on_ai_faces', len(wrong), [f"{clock(label['start'])} \"{label['text']}\"" for label, _ in wrong], 'measured')


_BODY = set('institute university college school academy polytechnical grade office department police army church museum '
            'union company press times news journal research review act war world day night the'.split())


def named_people(text: str, region: str = '') -> list[str]:
    """People named in full in a sentence: two or three capitalised words in a row, no place and no institution."""
    places, found = _PLACE | _MONTHS | _BODY | set(_tokens(region)), []
    for match in re.finditer(r"[A-Z][\w'\u2019-]*[a-z](?:\s+[A-Z][\w'\u2019-]*[a-z]){1,2}\b", text):
        words = re.sub(r"['\u2019]s\b", '', match.group(0)).split()
        if match.start() == 0 and words[0].lower() in _COMMON:
            words = words[1:]
        if len(words) >= 2 and not any(word.lower() in places for word in words) and not place_name(words):
            found.append(' '.join(words))
    return found


_COMMON = set('the a an in on at by but and so then when after before investigators students deputy mr mrs dr captain '
              'only even both here there her his their its this that these those local some many most every one two three'.split())


def _faces_and_names(note: Notes, shots, sentences, about: dict, seen) -> None:
    if seen is None or not sentences:
        return note.skip('the picture or the captions are missing', 'ai_faces_while_a_person_is_named')
    if _unknown(shots) > 0.1:
        return note.skip(UNKNOWN, 'ai_faces_while_a_person_is_named')
    region, wrong = f"{about.get('region') or ''} {about.get('era') or ''}", []
    for shot in _story(shots):
        if shot['kind'] != 'ai':
            continue
        said = [name for s in sentences if min(s['end'], shot['end']) - max(s['start'], shot['start']) > 0.8
                for name in named_people(s['text'], region)]
        if said and _face(shot.get('view')):
            wrong.append(_at(shot, said[0]))
    note.add('ai_faces_while_a_person_is_named', len(wrong), wrong)


_FINDER = []


def _face(view) -> bool:
    """A face in the picture zone, by the YuNet model the thumbnails use. False when the model is not there."""
    if view is None:
        return False
    if not _FINDER:
        import cv2
        path = editscan.ROOT / 'models' / 'yunet' / 'face_detection_yunet_2023mar.onnx'
        _FINDER.append(cv2.FaceDetectorYN.create(str(path), '', (640, 360), 0.8)
                       if path.is_file() and hasattr(cv2, 'FaceDetectorYN') else None)
    if _FINDER[0] is None:
        return False
    import cv2
    picture = cv2.resize(view, (640, 360), interpolation=cv2.INTER_CUBIC)
    picture = cv2.cvtColor(editscan._full(picture).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    _FINDER[0].setInputSize((640, 360))
    found = _FINDER[0].detect(picture)[1]
    return found is not None and any(row[2] >= 26 and not (row[0] + row[2] / 2 > 480 and row[1] + row[3] / 2 > 255) for row in found)  # Not him.


# ----- format, budget, host, captions ----------------------------------------------------------------------------

def _formats(note: Notes, shots, labels, about: dict, duration: float, style: dict) -> None:
    story = _story(shots)
    ten = duration / 600.0
    bursts, i = [], 0
    while i < len(story):
        j = i
        while j < len(story) and _length(story[j]) <= 1.6 and story[j]['kind'] != 'host':
            j += 1
        if j - i >= 3:
            bursts.append((story[i]['start'], story[j - 1]['end']))
        i = max(j, i + 1)
    # A format counts when it is given the time its own rule asks for: a page flashed by is just another picture.
    least = {'host': get(style, 'long.host.full_frame_turn_s', [3.0])[0], 'document': get(style, 'long.documents.total_s', [5.0])[0],
             'map': get(style, 'long.maps.on_screen_s', [5.0])[0]}
    marks = [(shot['start'], shot['end'], shot['kind']) for shot in story
             if shot['kind'] in FORMATS and _length(shot) >= least.get(shot['kind'], 0.5) - 0.2]
    marks += [(a, b, 'burst') for a, b in bursts]
    photos = [(a['start'], b['end'], 'photo_run') for a, b in zip(story, story[1:]) if a['kind'] == b['kind'] == 'archive']
    marks = sorted(marks + photos)
    turns = [row for n, row in enumerate(marks) if n == 0 or row[2] != marks[n - 1][2] or row[0] - marks[n - 1][1] > 3.0]
    note.add('format_changes_per_10min', len(turns) / ten,
             [f'{count} x {name.replace("_", " ")}' for name, count in Counter(row[2] for row in turns).most_common()])
    end = next((shot['start'] for shot in shots if shot.get('end_bed') or shot.get('tail')), duration)
    gaps, at = [], 0.0
    for start, stop, _ in marks:
        gaps.append((start - at, at))
        at = max(at, stop)
    gaps.append((end - at, at))
    longest = max(gaps)
    note.add('longest_stretch_one_format_s', longest[0], [f'{clock(longest[1])}-{clock(longest[1] + longest[0])}'])

    planned = about.get('chill_beats') or []
    beats = [row for row in planned if row.get('at') is not None]
    listed = 'chill_beats' in about and (bool(beats) or not planned)  # Planned but never timed: the record is not finished.
    full = [float(row['at']) for row in beats if row.get('treatment', 'full') == 'full' and row.get('kind', 'chill') != 'micro']
    if listed:
        note.add('full_reveal_devices_per_10min', len(full) / ten, map(clock, full), 'record')
    else:
        note.skip('the records do not list the reveals', 'full_reveal_devices_per_10min')
    cards = [shot['start'] for shot in story if shot['kind'] in ('number', 'quote', 'timeline', 'theory', 'item', 'full_card')]
    counted = set(get(style, 'long.budget.heavy', HEAVY.values()))
    big = [shot['start'] for shot in story if HEAVY.get(shot['kind']) in counted]
    big += [label['start'] for label in labels or [] if label.get('kind') in ('number', 'number_callout', 'full_card')]
    extra = [shot['start'] for shot in story if shot.get('punch') or shot.get('transition') in ('dissolve', 'fade')]
    # The quick shots that run up to a reveal belong to it: the two are one treatment.
    run_up = [shot['start'] for shot in story if shot.get('section') == 'reveal']
    heavy = sorted(full + [a for a, b in bursts if not (full and any(a - 1e-6 <= at < b for at in run_up))] + big + extra)
    known = listed or not planned and any('reason' in shot for shot in story)
    if known:
        close = [sum(at <= other < at + 30.0 for other in heavy) for at in heavy] or [0]
        note.add('heavy_treatments_per_10min', len(heavy) / ten, map(clock, heavy))
        note.add('heavy_treatments_in_any_30s', max(close), [f'from {clock(heavy[close.index(max(close))])}'] if max(close) > 1 else [])
    else:
        note.skip('the records do not list the effects', 'heavy_treatments_per_10min', 'heavy_treatments_in_any_30s')
    chapters = [float(row['start']) for row in (about.get('chapters') or [])[1:]]
    if labels is None:
        return note.skip('the labels are not in the records and none was found', 'text_events_per_10min', 'plain_stretches_per_10min')
    labels = [label for label in _told(labels)]
    texts = sorted([label['start'] for label in labels] + chapters + cards)
    note.add('text_events_per_10min', len(texts) / ten, [f'{len(labels)} labels, {len(chapters)} chapter cards, {len(cards)} other cards'])
    busy = sorted([(label['start'], label['end']) for label in labels] + [(at, at + 2.5) for at in chapters]
                  + [(at - 2.0, at + 4.0) for at in full] + bursts
                  + [(shot['start'], shot['end']) for shot in story if shot['kind'] not in ('ai', 'stock', 'archive', 'unknown')])
    calm, at = [], 0.0
    for start, stop in busy + [(end, end)]:
        if start - at >= 40.0:
            calm += [at + 50.0 * n for n in range(max(1, int((start - at) // 50)))]
        at = max(at, stop)
    note.add('plain_stretches_per_10min', len(calm) / ten, map(clock, calm))


def _host(note: Notes, shots, seen: dict | None, duration: float, look_: str = '') -> None:
    turns = [shot for shot in shots if shot['kind'] == 'host']
    full = sum(map(_length, turns))
    cornered = any(shot.get('corner') for shot in shots) or seen is not None and seen.get('host_box') is not None \
        and any(b - a >= 8 for a, b in editscan.runs(seen['host_box'] > editscan.BOX_LEVEL))
    if look_ != 'presenter' and not turns and not cornered:
        return note.skip('this video has no host', 'host_full_frame_share', 'host_box_visible_share', 'most_plays_of_one_host_clip',
                         'longest_host_turn_s')
    note.add('host_full_frame_share', full / duration, [f'{len(turns)} turns, {full:.0f} s'])
    if turns:
        joined = []
        for shot in turns:
            if joined and shot['start'] - joined[-1][1] < 0.05:
                joined[-1][1] = shot['end']
            else:
                joined.append([shot['start'], shot['end']])
        longest = max(joined, key=lambda row: row[1] - row[0])
        note.add('longest_host_turn_s', longest[1] - longest[0], [clock(longest[0])])
    others = [shot for shot in shots if shot['kind'] != 'host']
    if others and all('corner' in shot for shot in others):
        box, basis = sum(_length(shot) for shot in others if shot['corner']), 'record'
    elif seen is not None and seen.get('host_box') is not None:
        at = seen['at']
        free = np.ones(len(at), bool)
        for shot in turns:
            free &= ~((at >= shot['start'] - 0.4) & (at < shot['end'] + 0.4))
        mask = (seen['host_box'] > editscan.BOX_LEVEL) & free
        if seen['keys']:  # A look about once a second: each stands for the time up to the next one.
            box, basis = float((np.diff(np.append(at, duration)) * mask).sum()), 'estimate'
        else:
            box, basis = float(sum(b - a for a, b in editscan.runs(mask, 8))) / editscan.RATE, 'measured'
    else:
        note.skip('the shot list does not say when he is in the corner', 'host_box_visible_share', 'most_plays_of_one_host_clip')
        return
    note.add('host_box_visible_share', box / duration, [f'{box:.0f} s'], basis)
    clips = len(list((editscan.ROOT / 'assets' / 'host' / 'clips').glob('*.mp4')))
    if clips and full + box > 0:
        # Counted from below: seen this long with so few clips, one of them must have played at least this often.
        least = math.ceil(round((full + box) / (clips * 4.97), 3))
        note.add('most_plays_of_one_host_clip', least, [f'{full + box:.0f} s of him from {clips} clips of 5 s'])


def _captions(note: Notes, cues) -> None:
    metrics = ('caption_cues_under_0_83s', 'one_word_caption_cues')
    if not cues:
        return note.skip('there is no caption file', *metrics)
    flash = [cue for cue in cues if cue['end'] - cue['start'] < 0.825]
    single = [cue for n, cue in enumerate(cues) if len(cue['text'].split()) == 1
              and not (_STOP.search(cue['text']) and (n == 0 or _STOP.search(cues[n - 1]['text'])))]  # "Why?" is whole.
    say = lambda cue: f"{clock(cue['start'])} \"{cue['text']}\""
    note.add('caption_cues_under_0_83s', len(flash), [f"{say(cue)} {cue['end'] - cue['start']:.2f} s" for cue in flash])
    note.add('one_word_caption_cues', len(single), map(say, single))


# ----- sound -----------------------------------------------------------------------------------------------------

CUT_LEADS = 0.1   # The picture leads the word it belongs to by up to so many seconds (cutplan._breaths: 0.08 and a frame).


def _words_and_effects(note: Notes, shots, words, events, mix: dict | None, duration: float) -> None:
    placed = bool(words) and not any(word.get('estimate') for word in words)
    exact = bool(words) and all(word.get('exact') for word in words)  # Heard in the recording, not spread over the line.
    cuts = [shot['start'] for shot in _story(shots)[1:]]
    if exact:
        # A cut a moment before a word is where an editor puts it, also where the word before runs right up to that one.
        inside = [cut for cut in cuts if any(w['start'] + 0.04 < cut < w['end'] - 0.04 for w in words)
                  and not any(0 <= w['start'] - cut <= CUT_LEADS for w in words)]
        note.add('cuts_inside_a_word', len(inside), map(clock, inside), 'record')
    elif words and mix is not None:
        # The app's word times share a line's time out by syllables, so they cannot prove this. The sound can: a cut in the
        # middle of a sentence with the voice running on through it. Between two words only the music is left.
        audio, bad = editscan._shaped(mix['audio'], lambda f: ((f > 300) & (f < 3400)).astype(float)), []
        said = sentences_of(words)
        beds = [(a['end'], editscan.level(audio, a['end'] + 0.12, b['start'] - 0.08)) for a, b in zip(said, said[1:])
                if b['start'] - a['end'] >= 0.4]
        for cut in cuts:
            row = next((s for s in said if s['start'] + 0.3 < cut < s['end'] - 0.3), None)
            if row is None:
                continue
            loud = editscan.level(audio, row['start'] + 0.1, row['end'] - 0.1)
            quiet = min(editscan.level(audio, cut + step / 100 - 0.02, cut + step / 100 + 0.02) for step in range(-9, 10))
            bed = min(beds, key=lambda near: abs(near[0] - cut), default=(0.0, -100.0))[1]
            if quiet > min(loud - 5, max(loud - 12, bed + 3)):
                bad.append(cut)
        note.add('cuts_inside_a_word', len(bad), map(clock, bad), 'estimate')
    else:
        note.skip('there are no exact word times' if words else 'there are no word times', 'cuts_inside_a_word')
    if events is None:
        return note.skip('the sound effects are not in the records', 'effects_on_a_word', 'accents_per_min')
    quiet = ('roomtone', 'ambience', *scene_sound.PLACES, *scene_sound.DEEDS)   # What lies under the voice from fade to fade is no accent.
    name = lambda event: str(event.get('name') or event.get('kind') or Path(str(event.get('file', ''))).stem).lower()
    accents = [event for event in events if not name(event).startswith(quiet) and not event.get('ambient')]
    unsure = [event for event in accents if not _sounds_for(event)]
    hit = [event for event in accents if any(w['start'] + 0.02 < event['time'] + (_sounds_for(event) or 0.3)
                                             and event['time'] < w['end'] - 0.02 for w in words)]
    note.add('effects_on_a_word', len(hit), [f"{clock(event['time'])} {name(event)}" for event in hit],
             'record' if placed and (hit or not unsure) else 'estimate')
    note.add('accents_per_min', len(accents) / (duration / 60), [f'{len(accents)} in all'], 'record')


def _sounds_for(event: dict) -> float:
    """How many seconds an effect sounds: its own 'length', else what is left of its file (as longedit.fit_to_pauses reads
    it); 0 when neither is known."""
    if event.get('length'):
        return float(event['length'])
    try:
        import wave
        with wave.open(str(event['file'])) as sound:
            return max(0.0, sound.getnframes() / sound.getframerate() - float(event.get('skip') or 0))
    except Exception:  # noqa: BLE001 - the working folder is gone, or it is not a wave file
        return 0.0


def _sound(note: Notes, mix: dict | None, sentences, duration: float, about: dict, style: dict) -> None:
    metrics = ('integrated_lufs', 'true_peak_dbtp', 'voice_minus_bed_lu_while_speaking', 'music_gaps',
               'lowest_pause_level_through_phone_highpass_dbfs', 'deepest_music_dip_db')
    gaps = [(a['end'], b['start']) for a, b in zip(sentences, sentences[1:]) if b['start'] - a['end'] > 0.05]
    if len(gaps) >= 12:
        counted = Counter(round(b - a, 2) for a, b in gaps).most_common()
        top = [counted[0]] if counted else []
        for value, count in counted[1:]:  # Values a hundredth apart are one value, written in two ways.
            near = next((n for n, (v, _) in enumerate(top) if abs(v - value) < 0.015), None)
            if near is None:
                top.append((value, count))
            else:
                top[near] = (top[near][0], top[near][1] + count)
        top = sorted(top, key=lambda row: -row[1])[:3]
        note.add('top3_pause_values_share', sum(count for _, count in top) / len(gaps),
                 [f'{value:.2f} s x {count}' for value, count in top])
    else:
        note.skip('there are too few sentences', 'top3_pause_values_share')
    if mix is None:
        return note.skip('the sound was not measured', *metrics)
    note.add('integrated_lufs', mix.get('lufs'))
    note.add('true_peak_dbtp', mix.get('true_peak'))
    audio, level = mix['audio'], editscan.level
    story_end = sentences[-1]['end'] if sentences else duration
    # A gap: nothing but room tone where the music should be. Under the voice it cannot be told, in the pauses it can.
    spans = [(a + 0.12, b - 0.08) for a, b in gaps if b - a >= 0.6] + ([(story_end + 0.5, duration - 4.0)] if duration - story_end > 6 else [])
    lost = list(mix.get('silent') or [])
    for start, stop in spans:
        steps = np.arange(start, stop - 0.24, 0.1)
        low = [level(audio, at, at + 0.25) < -52.0 for at in steps]
        for a, b in editscan.runs(low, 3):
            lost.append((round(float(steps[a]), 2), round(float(steps[b - 1]) + 0.25, 2)))
    lost = [span for span in lost if span[1] < duration - 1.0]  # The very end of the last fade is meant to be quiet.
    note.add('music_gaps', len(lost), [f'{clock(a)} for {b - a:.1f} s' for a, b in lost])
    if not sentences:
        return note.skip('there are no captions to find the pauses with', *metrics)
    phone = editscan.through_phone(audio, float(get(style, 'sound.music.phone.highpass_hz', 200)))
    pauses = [(a, b, level(phone, a + 0.12, b - 0.08), level(audio, a + 0.12, b - 0.08)) for a, b in gaps if b - a >= 0.5]
    floor = float(get(style, 'sound.music.phone.pause_floor_dbfs', -46.0))
    if pauses:
        quiet = sorted(pauses, key=lambda row: row[2])
        note.add('lowest_pause_level_through_phone_highpass_dbfs', quiet[0][2],
                 [f'{clock(a)} {heard:.0f} dB' for a, _, heard, _ in quiet if heard < floor])
        usual = statistics.median(row[3] for row in pauses)
        deep = sorted(pauses, key=lambda row: row[3])
        note.add('deepest_music_dip_db', usual - deep[0][3], [f'{clock(a)} {usual - full:.0f} dB down' for a, _, _, full in deep[:6]
                                                              if usual - full > 9])
    weighted = editscan.k_weighted(audio)
    voice = [level(weighted, s['start'] + 0.1, s['end'] - 0.1) for s in sentences if s['end'] - s['start'] > 0.6]
    bed = [level(weighted, a + 0.12, b - 0.08) for a, b in gaps if 0.4 <= b - a <= 1.5]
    if voice and len(bed) >= 5:
        power = np.array([10 ** (value / 10) for value in voice])
        power = power[power > power.mean() / 10]
        note.add('voice_minus_bed_lu_while_speaking', 10 * math.log10(power.mean()) - statistics.median(bed),
                 ['read in the short pauses, where the music is still held down'], 'estimate')
    else:
        note.skip('there are too few pauses', 'voice_minus_bed_lu_while_speaking')


def _short(note: Notes, shots, duration: float) -> None:
    lengths = [_length(shot) for shot in shots]
    note.add('short_shot_median_s', statistics.median(lengths) if lengths else None)
    note.add('short_first_cut_s', shots[1]['start'] if len(shots) > 1 else duration)


def _disclosure(note: Notes, about: dict, run: dict) -> None:
    for box in (about, run, about.get('upload') or {}):
        for key in ('altered_content', 'altered_content_disclosure', 'containsSyntheticMedia'):
            if key in box:
                return note.add('altered_content_disclosure_on', bool(box[key]), basis='record')
    text = about.get('_post_text') or ''
    match = re.search(r'altered or synthetic content.{0,200}?\byes\b', text, re.I | re.S)
    if match:
        note.add('altered_content_disclosure_on', True, ['the upload notes tell you to answer Yes'], 'record')
    else:
        note.skip('nothing in the folder says how the question was answered', 'altered_content_disclosure_on')


# ----- the verdict -----------------------------------------------------------------------------------------------

def ai_share_max() -> float:
    """The most AI pictures may fill of the picture time: 1 - archive.REAL_TARGET, the number the app's own gate uses
    (autopilot.AI_TARGET). AI_SHARE_MAX when the archive module or its target cannot be read."""
    try:
        import archive
        real = float(archive.REAL_TARGET)
        return round(1 - real, 6) if 0 < real < 1 else AI_SHARE_MAX
    except Exception:  # noqa: BLE001 - checked from another folder, or an archive.py without the target
        return AI_SHARE_MAX


def checks_of(style: dict) -> list[dict]:
    """K01-K51 from edit_style.json, then the extra rules of this module, with each target filled in. The limit on AI
    pictures (REAL_RULE) is the owner's rule, not the style's: a long video's K15 and K37 read ai_share_max()."""
    rows = [dict(row) for row in style.get('checks') or []]
    for number, rule, metric, op, value, gate in EXTRA:
        rows.append({'id': number, 'rule': rule, 'metric': metric, 'op': op, 'gate': gate,
                     **({'value_from': value} if isinstance(value, str) else {'value': value})})
    for row in rows:
        if 'value' not in row:
            row['value'] = get(style, row.get('value_from', ''))
            if row['metric'] == 'deepest_music_dip_db' and row['value']:
                row['value'] = -min(row['value']) + 1.5  # The deepest dip that is allowed, and what a pause can hide of it.
        if row.get('id') in REAL_RULE and row['metric'] == 'ai_share_of_picture_time' and row['value'] is not None:
            row['value'] = ai_share_max()  # A style with no rule for it (None) still has none.
    return rows


def _holds_true(value, op: str, target) -> bool:
    slip = 1e-6
    if op == '<=':
        return value <= target + slip
    if op == '>=':
        return value >= target - slip
    if op == 'between':
        return target[0] - slip <= value <= target[1] + slip
    return value == target


def _written(value, unit: str) -> str:
    if isinstance(value, bool) or unit == 'yes':
        return 'yes' if value else 'no'
    return {'%': f'{100 * value:.0f}%' if value >= 0.1 or not value else f'{100 * value:.1f}%', 's': f'{value:.1f} s', 'n': f'{value:g}', 'x': f'{value:.2f}'.rstrip('0').rstrip('.'),
            'dB': f'{value:.1f} dB', 'LU': f'{value:.1f} LU', 'LUFS': f'{value:.1f} LUFS'}[unit]


OTHER = 'it does not apply to this video'


def verdict(measures: dict, style: dict | None, *, soft: bool = False, story: bool = False) -> list[dict]:
    """One row a rule: {'id', 'rule', 'metric', 'value', 'target', 'gate', 'ok', 'status', 'text', 'where', 'basis'}.
    soft: the first three videos, when only the limits on real pictures (K37-K40) and a stuck picture (STUCK) may fail. story: a told story, judged by its own rules
    (STORY_RULES)."""
    if style is None:
        return []
    rows = []
    for row in checks_of(style):
        metric, target = row['metric'], STORY_RULES.get(row['id'], row['value']) if story else row['value']
        what, unit = SAYS.get(metric, (metric.replace('_', ' '), 'x'))
        out = {'id': row['id'], 'rule': row['rule'], 'metric': metric, 'target': target, 'gate': row['gate'], 'value': None,
               'ok': None, 'status': 'skip', 'where': [], 'basis': None}
        if target is None:
            out['text'], reason = f'{what}: this kind of video has no rule for it.', OTHER
            out['reason'] = reason
        elif metric not in measures['value']:
            if metric.startswith('short_') and measures['value'].get('shot_median_s') is not None:
                out['text'], reason = f'{what}: only for Shorts.', OTHER
            else:
                reason = measures['missing'].get(metric, OTHER)
                out['text'] = f'{what}: not checked, {reason}.'
            out['reason'] = reason
        else:
            value, basis = measures['value'][metric], measures['basis'][metric]
            value = value.item() if hasattr(value, 'item') else value
            ok = bool(_holds_true(value, row['op'], target))
            hard = row['gate'] == 'hard' and basis != 'estimate' and not (soft and row['id'] not in SOFT_AT_FIRST)
            stuck = not ok and basis != 'estimate' and value > STUCK.get(row['id'], float('inf'))
            hard = hard or stuck
            aim = {'<=': 'at most ', '>=': 'at least ', '==': '', 'between': ''}[row['op']] + (
                f'{_written(target[0], unit)} to {_written(target[1], unit)}' if row['op'] == 'between' else _written(target, unit))
            out.update(value=value, ok=ok, stuck=stuck, status='pass' if ok else 'fail' if hard else 'warn', basis=basis,
                       where=measures['where'][metric],
                       text=f"{what}: {_written(value, unit)} (should be {aim}){' - an estimate' if basis == 'estimate' else ''}")
        rows.append(out)
    return rows


def report(result: dict, *, most: int = 6) -> str:
    """The check in plain words, the worst first."""
    rows, lines = result['rows'], []
    count = Counter(row['status'] for row in rows)
    lines.append(f"EDIT CHECK  {result['name']}  ({clock(result['duration'])}, {result['shots']} shots, {result['seconds']:.0f} s to check)")
    lines.append(f"{count['fail']} fail, {count['warn']} warn, {count['pass']} pass, {count['skip']} not checked")
    for status, title in (('fail', 'FAIL: fix before posting'), ('warn', 'WARN: look at these'), ('pass', 'PASS'), ('skip', 'NOT CHECKED')):
        chosen = [row for row in rows if row['status'] == status]
        if not chosen:
            continue
        lines += ['', title]
        if status == 'skip':  # By reason, so that the list stays short.
            reasons: dict[str, list[str]] = {}
            for row in chosen:
                reasons.setdefault(row.get('reason') or OTHER, []).append(row['id'])
            lines += [f"  {reason[0].upper()}{reason[1:]}: {', '.join(ids)}" for reason, ids in reasons.items()]
            continue
        for row in chosen:
            lines.append(f"  {row['id']} {row['rule']:5s} {row['text']}")
            where = [text for text in row['where'] if text] if status in ('fail', 'warn') else []
            if where:
                more = f' ... and {len(where) - most} more' if len(where) > most else ''
                lines.append('        ' + '; '.join(where[:most]) + more)
    return '\n'.join(lines)


def counts(result: dict | None) -> dict:
    """What is kept with a finished video (its 'edit_counts'): how many rules failed and warned, and the longest picture of the
    first half minute when it was measured. The page and the view potential read these."""
    rows = [row.get('status') for row in (result or {}).get('rows') or ()]
    values = ((result or {}).get('measures') or {}).get('value')
    longest = values.get('first_30s_longest_s') if isinstance(values, dict) else None
    kept = {'fail': rows.count('fail'), 'warn': rows.count('warn')}
    if isinstance(longest, (int, float)) and not isinstance(longest, bool):
        kept['longest'] = round(float(longest), 1)
    return kept


def key_of(about: dict, run: dict) -> str:
    """The genre key of a run (the keys of genres.json)."""
    for box in (about, run):
        if box.get('genre_key') or box.get('style_key'):
            return box.get('genre_key') or box.get('style_key')
    parent = about.get('genre') or run.get('genre') or 'explainer'
    try:
        from .writer import resolve_genre
        return resolve_genre(parent, resolution=str(about.get('resolution') or ''),
                             text=' '.join(str(about.get(key) or run.get(key) or '') for key in ('topic', 'title', 'niche')))
    except Exception:  # noqa: BLE001 - the parent's own rules will do
        return parent


def check(folder, *, style: dict | None, number: int = 1, video=None, captions=None, like=None, full: bool = False,
          soft: bool = False, threads: int = 2, hwaccel: str | None = None, cache=None, about: dict | None = None,
          run: dict | None = None, post: str | None = None) -> dict:
    """Checks one finished video. folder: a run's folder, or any folder with a video and its .srt. like: the run a
    repaired copy was made from (its pictures are then known by sight). full: look at every other frame even when the
    records hold the times. cache: a folder to keep the measured picture in (used by --cache and the tests). about, run and
    post: the video's record, the run's and the text of the post kit when they are newer than the folder's files (inside a
    run, run.json and post1.txt are written after the check)."""
    begun = time.perf_counter()
    if style is None:
        return {'rows': [], 'report': '', 'before_posting': [], 'measures': {}, 'name': str(folder), 'seconds': 0.0,
                'duration': 0.0, 'shots': 0}
    records = read_records(folder, number)
    video = Path(video) if video else records['video']
    if video is None or not Path(video).is_file():
        raise FileNotFoundError(f'There is no video in {folder}.')
    if captions:
        records['cues'] = read_srt(captions)
    records['run'] = {**records['run'], **(run or {})}
    about = {**records['about'], **(about or {})}
    about['_post_text'] = post if post is not None else '\n'.join(_text(path) for path in sorted(Path(folder).glob('*.txt')))
    source, borrowed = records, None
    if like:
        source = read_records(like, number)
        for key in ('genre', 'era', 'region', 'title', 'topic', 'resolution'):
            about.setdefault(key, source['about'].get(key))
    keys = False
    if records['timed'] and not full:
        keys = editscan.keys_will_do(video)
    seen = _scan(video, keys, threads, hwaccel, cache)
    words = records['words'] or words_of(records['cues'])
    sentences = sentences_of(words)
    shots = normal_shots(records['shots']) if records['timed'] else measured_shots(seen, records['shots'], sentences)
    look(shots, seen, style)
    if like:
        first = _scan(source['video'], False, threads, hwaccel, cache)
        rows = measured_shots(first, source['shots'], sentences_of(words_of(source['cues'])))
        look(rows, first, style)
        borrowed = borrow(shots, rows, style)
    _own(shots, style)
    labels = records['labels'] if records['labels'] is not None else editscan.find_labels(seen) or None  # None found: maybe another style.
    if labels and records['labels'] is None:
        labels = tidy_labels(labels, ' '.join(str(part) for part in (
            ' '.join(cue['text'] for cue in records['cues']), about.get('script'), about.get('region'), about.get('era'),
            about.get('title'), about.get('topic'))))
    mix = editscan.sound(video) if seen['audio'] else None
    measures = measure(shots, words, records['cues'], labels, records['events'], mix, style=style, about=about,
                       run=records['run'], seen=seen, timed=records['timed'])
    rows = verdict(measures, style, soft=soft, story=bool(about.get('story')))
    result = {'name': Path(video).name, 'video': str(video), 'genre': style.get('genre'), 'rows': rows, 'measures': measures,
              'duration': measures['duration'], 'shots': measures['shots'], 'borrowed': borrowed, 'labels': labels,
              'shot_list': [{key: value for key, value in shot.items() if key not in ('view', 'signature')} for shot in shots],
              'seconds': time.perf_counter() - begun}
    result['before_posting'] = [f"{row['text']}{': ' + '; '.join(row['where'][:4]) if row['where'] else ''}"
                                for row in rows if row['status'] == 'fail']
    result['report'] = report(result)
    return result


def _own(shots: list[dict], style: dict) -> None:
    """A shot without a row that shows the same picture as one with a row is the same kind of picture."""
    same = get(style, 'long.dedupe.same_picture', {})
    for shot in shots:
        if shot['kind'] == 'unknown' and 'signature' in shot:
            for other in shots:
                if other['kind'] not in ('unknown', 'host') and 'signature' in other and \
                        editscan.relation(shot['signature'], other['signature'], same, 0.86)[0] == 'same':
                    shot['kind'] = other['kind']
                    break


def _text(path) -> str:
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace')[:20000]
    except OSError:
        return ''


def _scan(video, keys: bool, threads: int, hwaccel, cache) -> dict:
    if not cache:
        return editscan.scan(video, keys=keys, threads=threads, hwaccel=hwaccel)
    import pickle
    path = Path(video)
    kept = Path(cache) / f"{path.stem}-{path.stat().st_size}-{'keys' if keys else 'full'}.pkl"
    if kept.is_file():
        with kept.open('rb') as file:
            return pickle.load(file)
    seen = editscan.scan(video, keys=keys, threads=threads, hwaccel=hwaccel)
    kept.parent.mkdir(parents=True, exist_ok=True)
    with kept.open('wb') as file:
        pickle.dump(seen, file, protocol=4)
    return seen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m youtuber.editcheck', description='Checks the edit of a finished video.')
    parser.add_argument('folder', help='a run folder (outputs/autopilot/<id>), or a folder with a video and its .srt')
    parser.add_argument('--video', help='another video file, with the records of the folder')
    parser.add_argument('--captions', help='another .srt file')
    parser.add_argument('--number', type=int, default=1, help='which video of the run (1)')
    parser.add_argument('--genre', help='the genre key whose rules count (found from the run when left out)')
    parser.add_argument('--like', help='the run folder a repaired copy was made from')
    parser.add_argument('--full', action='store_true', help='look at every other frame even when the shot list has times')
    parser.add_argument('--soft', action='store_true', help='the first three videos: only the real-picture limits can fail')
    parser.add_argument('--threads', type=int, default=2, help='processor threads for reading the video (2)')
    parser.add_argument('--gpu', action='store_true', help='let the graphics card read the video (not while it paints)')
    parser.add_argument('--cache', help='keep the measured picture in this folder, for a second check')
    parser.add_argument('--json', action='store_true', help='print the rows as JSON')
    options = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    records = read_records(options.like or options.folder, options.number)
    style = load(options.genre or key_of(records['about'], records['run']))
    result = check(options.folder, style=style, number=options.number, video=options.video, captions=options.captions,
                   like=options.like, full=options.full, soft=options.soft, threads=options.threads,
                   hwaccel='cuda' if options.gpu else None, cache=options.cache)
    if options.json:
        print(json.dumps({key: result[key] for key in ('name', 'genre', 'duration', 'shots', 'seconds', 'rows', 'before_posting')},
                         ensure_ascii=False, indent=1))
    else:
        print(result['report'])
    return 1 if result['before_posting'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
