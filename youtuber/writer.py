"""What the writer prompts get from the playbook: the cached YOUTUBER block (prompt core + genre card + 2-4 examples +
channel lessons), the shapes code hands out so no two videos share a skeleton, and the per-chapter tail (loop ledger,
re-hook device, plants, signposts, subscribe spot). Free, local, no network. INTEGRATION.md shows where it plugs in.

    kit = writer.start('fear', niche, idea_text, seed=run_id)        # before the plan
    system = writer.wire(PLAN_SYSTEM, kit['plan_block'], SPOKEN_STYLE)
    plan['youtuber'] = writer.settle(kit, plan, data.get('retention_map'))
    system = writer.wire(CHAPTER_SYSTEM, plan['youtuber']['block'], SPOKEN_STYLE)   # same text for every chapter: cached
    prompt += writer.tail(plan, index)                               # after </video_plan>: not cached
    writer.record(run_id, plan['youtuber'])                          # once the script is final
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
USAGE = HERE / 'data' / 'usage.json'
LIGHT_MINUTES = 20  # from this length the block is short: these videos already spend $1.99 of the $2 cap (INTEGRATION.md)
KEEP = 60  # videos remembered by the rotation
CHARS_PER_TOKEN = 3.6
SLICES = {'plan': ('all', 'long', 'plan'), 'long': ('all', 'long'), 'short': ('all', 'short')}
KINDS_SHOWN = {'long': ('opening', 'passage', 'pair', 'ending'), 'short': ('short', 'pair')}
SIGNPOSTS = (  # one pair per chapter, each phrase once per video; the writer may use one or none
    'that detail matters', 'keep that number', 'here\'s what we know for sure', 'and that\'s where it stops adding up',
    'there\'s a simpler explanation', 'look at the order of things', 'that should have been the end of it',
    'one thing in that list is wrong', 'this is the part on paper', 'that\'s the official version', 'go back to that first line',
    'which leaves one person', 'nobody asked about it at the time', 'that\'s a guess, and I\'ll call it one',
    'it gets harder from here', 'the dates don\'t line up')
EXIT_MEANS = {'time_jump': 'a spoken jump back in time', 'person': 'go straight to who they were',
              'record': 'what the file does give us', 'scene': 'no bridge, the earlier scene just starts',
              'stakes': 'what the answer cost, or how long it took'}
END_MEANS = {'last_record': 'end on the last dated fact in the record', 'hook_object': 'end on the hook\'s object, exactly as the record leaves it',
             'open_question': 'end on the one concrete question the evidence leaves', 'person': 'end on one true detail of the person\'s life'}
SHORT_MEANS = {'straight': 'the anomaly, facts in order, the only question is the last line',
               'question_first': 'the question in line 1 or 2, answered or honestly left open at the end',
               'object_last': 'line 1\'s object is the final word', 'countdown': 'three timed facts, each shorter'}
RETENTION_SCHEMA = {'type': 'object', 'properties': {
    'plants': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'detail': {'type': 'string'}, 'planted_in': {'type': 'integer'}, 'paid_in': {'type': 'integer'}},
        'required': ['detail', 'planted_in', 'paid_in']}},
    'rehooks': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'chapter': {'type': 'integer'},
        'device': {'type': 'string', 'enum': ['question', 'callback', 'stakes', 'evidence', 'time_jump']},
        'hint': {'type': 'string'}}, 'required': ['chapter', 'device', 'hint']}},
    'last_image': {'type': 'string'}}, 'required': ['plants', 'rehooks', 'last_image']}
_lock = threading.Lock()


# ----- files ------------------------------------------------------------------------------------------------------

def _json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def genres() -> dict:
    return _json(HERE / 'genres.json', {}) or {}


def core(step: str, fear: bool, light: bool = False) -> str:
    """The prompt core's sections for one step ('plan', 'long' or 'short')."""
    text = re.sub(r'<!--.*?-->', '', (HERE / 'prompt_core.md').read_text(encoding='utf-8'), flags=re.S)
    # Light: the app's own chapter prompt already holds the fear safety rules and word bans: not said twice.
    skip = ('BANNED', 'GENRE SWITCH') if light and fear else ('BANNED',) if light else ()
    wanted = SLICES[step] + (('fear',) if fear and not light else ())
    out = []
    for chunk in re.split(r'\n(?=## )', text):
        head = re.match(r'## (.+?) \[(\w+)\]', chunk)
        if head and head.group(2) in wanted and not head.group(1).startswith(skip or ('\0',)):
            out.append(chunk.replace(f' [{head.group(2)}]', '', 1).strip())
    return '\n'.join(out)


def library() -> list[dict]:
    items = []
    for path in sorted((HERE / 'examples').glob('*.json')):
        doc = _json(path, {})
        items += [x for x in doc.get('items') or [] if isinstance(x, dict) and not x.get('retired')]
    return items


# ----- choices code makes, so two videos never share a skeleton -----------------------------------------------------

def _rank(seed: str, value) -> str:
    return hashlib.sha256(f'{seed}|{value}'.encode()).hexdigest()


def usage(path: Path | None = None) -> list[dict]:
    data = _json(path or USAGE, {})
    return [v for v in data.get('videos') or [] if isinstance(v, dict)] if isinstance(data, dict) else []


def rotate(field: str, values, seed: str, past: list[dict]) -> str:
    """The value used longest ago (never used first); ties are broken by the seed."""
    last = {str(v.get(field)): n for n, v in enumerate(past)}
    return min(values, key=lambda value: (last.get(str(value), -1), _rank(seed, value)))


def resolve_genre(parent: str, *, resolution: str = '', fmt: str = '', text: str = '') -> str:
    data = genres()
    table, defaults = data.get('genres') or {}, data.get('defaults') or {}
    parent = 'fear' if parent == 'fear' else 'explainer'
    mine = {key: g for key, g in table.items() if g.get('parent') == parent}
    words = f' {text.lower()} '

    def hit(g: dict) -> bool:
        return any(re.search(r'\b' + re.escape(k) + r's?\b', words) for k in g['match'].get('keywords') or [])

    if parent == 'fear':
        by = [key for key, g in mine.items() if resolution and resolution in (g['match'].get('resolution') or [])]
        # A solved historical disaster is dark history, not true crime: its keywords decide.
        if hit(mine.get('creepy_history', {'match': {}})) and resolution != 'legend' and not (
                'true_crime' in mine and hit(mine['true_crime'])):
            return 'creepy_history'
        if by:
            return by[0]
        for key, g in mine.items():
            if fmt and fmt in (g['match'].get('formats') or []):
                return key
    return next((key for key, g in mine.items() if hit(g)), defaults.get(parent, parent))


def pick_examples(genre: str, step: str, seed: str, past: list[dict], *, topic: str = '', hook_type: str = '',
                  ending_shape: str = '', short_shape: str = '') -> list[dict]:
    """2-4 library items: least recently shown first, matching the shapes handed out, never two on one subject, and
    never an invented scene that sits close to the real event the video is about."""
    last: dict = {}
    for n, video in enumerate(past):
        for item in video.get('examples') or []:
            last[item] = n
    topic = topic.lower()
    pool = [x for x in library() if x.get('genre') == genre
            and not any(t in topic for t in x.get('skip_topics') or [])]
    if not pool:
        return []
    want = {'opening': ('hook_type', hook_type), 'ending': ('ending_shape', ending_shape), 'short': ('short_shape', short_shape)}
    kinds = list(KINDS_SHOWN[step])
    if step == 'long' and not any(x['kind'] == 'passage' for x in pool):
        kinds[kinds.index('passage')] = 'chapter_open'
    out, subjects = [], set()
    for kind in kinds:
        field, value = want.get(kind, ('', ''))
        rows = [x for x in pool if x['kind'] == kind and (not x.get('topic') or x['topic'] not in subjects)]
        if not rows:
            continue
        item = min(rows, key=lambda x: (bool(value) and x.get(field) != value, last.get(x['id'], -1), _rank(seed, x['id'])))
        subjects.add(item.get('topic'))
        out.append(item)
    return out


def _show(item: dict) -> str:
    if item['kind'] == 'pair':
        return f'STIFF: {item["before"]}\nSPOKEN: {item["after"]}'
    text = '\n'.join(item['lines']) if item.get('lines') else item['text']
    label = {'passage': 'MID-CHAPTER PASSAGE', 'chapter_open': 'CHAPTER OPENING'}.get(item['kind'], item['kind'].upper())
    shape = item.get('hook_exit') or item.get('ending_shape') or item.get('short_shape')
    return f'{label}{f" ({shape})" if shape else ""}: {text}'


def block(genre: str, step: str, examples=(), lessons: str = '', *, light: bool = False) -> str:
    """The cached text appended to a step's system prompt. Same inputs, same bytes."""
    g = (genres().get('genres') or {}).get(genre) or {}
    parts = [core(step, g.get('parent') == 'fear', light), g.get('card') or '']
    if examples:
        parts.append('EXAMPLES (invented: voice and rhythm only; never reuse their words, facts, names or structure; '
                     'a line break marks a reveal that ends its line):\n' + '\n\n'.join(_show(x) for x in examples))
    if lessons:
        parts.append(lessons)
    return '<youtuber>\n' + '\n\n'.join(p for p in parts if p) + '\n</youtuber>'


# Sentences of the app's own prompts that contradict the block, replaced only when the block is added. A sentence that is
# no longer there is skipped (tests/test_youtuber_wiring.py says which ones went missing).
OVERRIDES = (
    # longform, body chapters
    ('Never ask for subscribes or comments.', 'Ask for a subscribe only where this chapter\'s request says so, and never '
                                              'for comments.'),
    ('Ask for subscribes or comments only in the wrap-up chapter.', 'Ask for a subscribe only where this chapter\'s '
                                                                    'request says so, and never for comments.'),
    # longform, the fear plan
    ('sentences, a real question now and then, a pause before each reveal.', 'sentences, a pause before each reveal.'),
    # scriptwriter, fear Shorts
    ('A calm, grave AI narrator reads', 'A calm narrator reads'),
    ('No greeting, no "in this video", no question.', 'No greeting, no "in this video". A question only when the '
                                                      'short_shape asks for one.'),
    ('Never an invented answer, never a question to the viewer.', 'Never an invented answer. End on a question only when '
                                                                  'the short_shape does.'),
    ('''"you" as the listener ("you'd think someone heard it"), contractions, one natural turn that names
  the thing ("Except the stove was still cold."), "..." before the twist so the voice pauses.''', 'see the <youtuber> block for the voice.'),
    ('''
  Stiff: "The relief crew observed that the door had been secured from within."
  Spoken: "The crew tried the door. It was locked... from the inside."''', ''),
    # scriptwriter, explainer Shorts
    ('''"you", contractions (it's, you're, don't), a real
  question now and then, a natural turn that names the thing ("Except the stove was still cold."), and "..."
  before the payoff so the voice pauses ("And the fix... takes ten seconds.").''', 'see the <youtuber> block for the voice.'),
    ('''
  Spoken: "Here's the thing. Most of us use this button wrong... every single day."''', ''),
    ('then end with a light question or call to follow.', 'then stop. Never ask for a follow.'),
)


def override(text: str) -> str:
    for old, new in OVERRIDES:
        text = text.replace(old, new)
    return text


def wire(system: str, text: str, old_style: str = '') -> str:
    """The step's system prompt with the block added and the older style paragraph (longform.SPOKEN_STYLE) removed, so
    the two never disagree. An empty block returns the prompt unchanged."""
    if not text:
        return system
    if old_style and old_style in system:
        system = system.replace(old_style, '- Voice: follow the <youtuber> block at the end. Where this prompt and the '
                                'block differ on voice, wording or how to open, link and end, the block wins. Facts, '
                                'safety, format and output rules here always win.')
    return f'{override(system)}\n\n{text}'


# ----- one video ----------------------------------------------------------------------------------------------------

def _lessons(genre: str, kind: str) -> str:
    try:
        from . import feedback
        return feedback.lessons_prompt(genre, kind)
    except Exception:  # noqa: BLE001 - the lessons are optional
        log.warning('The channel lessons could not be read', exc_info=True)
        return ''


def start(parent: str, niche: str = '', idea: str = '', *, seed: str, minutes: int = 10, path: Path | None = None) -> dict:
    """Before the plan: the genre guess, the shapes for this video and the plan step's block. A video of LIGHT_MINUTES or
    more gets no plan block and no retention_map request (code fills the map) and a chapter block without examples."""
    past, text = usage(path), f'{niche} {idea}'  # path: the app's own store, kept in the kit for settle and record
    genre = resolve_genre(parent, text=text)
    shapes = genres().get('rotation') or {}
    kit = {'version': 1, 'seed': str(seed), 'parent': parent, 'genre': genre, 'topic_text': text[:400],
           'hook_exit': rotate('hook_exit', shapes['hook_exit'], seed, past),
           'ending_shape': rotate('ending_shape', shapes['ending_shape'], seed, past)}
    kit['usage'] = str(path or '')
    kit['light'] = minutes >= LIGHT_MINUTES
    kit['plan_block'] = '' if kit['light'] else block(genre, 'plan', lessons=_lessons(genre, 'long'))
    return kit


def plan_tail(kit: dict) -> str:
    """Added to the plan prompt: the shapes to plan for and what retention_map must hold."""
    if kit.get('light'):
        return ''
    return (f'\n\nGiven for this video: hook_exit = {kit["hook_exit"]} ({EXIT_MEANS[kit["hook_exit"]]}); ending_shape = '
            f'{kit["ending_shape"]} ({END_MEANS[kit["ending_shape"]]}). Your open_loops are the loops of retention_map. '
            'Also return retention_map: 1-2 plants from the sources, one rehook per body chapter, and last_image.')


def _int(value, low: int, high: int) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and low <= value <= high else None


def clean_retention(raw, plan: dict, genre: str, seed: str) -> dict:
    """A valid retention map whatever the plan returned: code fills every gap, so a missing map never costs a retry."""
    raw, count = raw if isinstance(raw, dict) else {}, len(plan.get('chapters') or [])
    plants = []
    for row in raw.get('plants') or []:
        if isinstance(row, dict) and isinstance(row.get('detail'), str) and row['detail'].strip():
            a, b = _int(row.get('planted_in'), 1, count), _int(row.get('paid_in'), 1, count)
            if a and b and a < b:
                plants.append({'detail': row['detail'].strip()[:120], 'planted_in': a, 'paid_in': b})
    plants = plants[:2]
    asked = {row['chapter']: row for row in raw.get('rehooks') or [] if isinstance(row, dict)
             and _int(row.get('chapter'), 2, count)}
    devices = (genres().get('rotation') or {}).get('rehook') or ['question', 'callback', 'stakes', 'evidence', 'time_jump']
    rehooks, before, turn = [], '', int(_rank(seed, 'rehook')[:6], 16)
    for number in range(2, count):
        row = asked.get(number) or {}
        device = row.get('device') if row.get('device') in devices else ''
        ready = any(p['planted_in'] < number for p in plants) or number > 2
        if not device or device == before or (device == 'callback' and not ready):
            choices = [d for d in devices if d != before and (d != 'callback' or ready)]
            device = choices[(turn + number) % len(choices)]
        hint = row.get('hint') if isinstance(row.get('hint'), str) and device == row.get('device') else ''
        rehooks.append({'chapter': number, 'device': device, 'hint': ' '.join(hint.split()[:12])})
        before = device
    g = (genres().get('genres') or {}).get(genre) or {}
    cta = None
    if (g.get('cta') or {}).get('mid_ask') and count >= 4:
        paid = [loop.get('paid_in') for loop in plan.get('open_loops') or [] if isinstance(loop, dict)]
        middle = [n for n in paid if _int(n, 2, count - 1) and 0.3 <= n / count <= 0.6]
        cta = min(middle, key=lambda n: abs(n / count - 0.43)) if middle else None
    image = raw.get('last_image')
    return {'plants': plants, 'rehooks': rehooks, 'cta_after': cta,
            'last_image': image.strip()[:160] if isinstance(image, str) else ''}


def settle(kit: dict, plan: dict, retention=None, *, path: Path | None = None) -> dict:
    """After the plan: the final genre, the examples and the frozen chapter block. Store it as plan['youtuber']."""
    path = path or (Path(kit['usage']) if kit.get('usage') else None)
    past, seed = usage(path), kit['seed']
    text = ' '.join(str(plan.get(k) or '') for k in ('topic', 'title', 'keyword')) + ' ' + kit.get('topic_text', '')
    genre = resolve_genre(kit['parent'], resolution=str(plan.get('resolution') or ''), text=text)
    hook = str((plan.get('opening') or {}).get('hook_type') or '')
    light = bool(kit.get('light'))
    shown = [] if light else pick_examples(genre, 'long', seed, past, topic=text, hook_type=hook, ending_shape=kit['ending_shape'])
    count = len(plan.get('chapters') or [])
    first = int(_rank(seed, 'signposts')[:6], 16) % len(SIGNPOSTS)
    order = SIGNPOSTS[first:] + SIGNPOSTS[:first]
    pairs = {str(n + 1): list(order[2 * n:2 * n + 2]) for n in range(count) if order[2 * n:2 * n + 2]}
    return {**{k: kit[k] for k in ('version', 'seed', 'parent', 'hook_exit', 'ending_shape')}, 'usage': str(path or ''), 'light': light, 'genre': genre, 'kind': 'long',
            'hook_type': hook, 'examples': [x['id'] for x in shown], 'signposts': pairs,
            'retention': clean_retention(retention, plan, genre, seed),
            'block': block(genre, 'long', shown, '' if light else _lessons(genre, 'long'), light=light)}


def tail(plan: dict, index: int) -> str:
    """The chapter's own duties, for the part of the prompt after </video_plan> (never cached)."""
    kit = plan.get('youtuber')
    if not isinstance(kit, dict):
        return ''
    from . import ledger
    number, count, keep = index + 1, len(plan.get('chapters') or []), kit.get('retention') or {}
    lines = [ledger.line(plan, number)]
    if number == 1:
        lines.append(f'Leave the hook by hook_exit = {kit["hook_exit"]}: {EXIT_MEANS[kit["hook_exit"]]}.')
    if number == count:
        lines.append(f'ending_shape = {kit["ending_shape"]}: {END_MEANS[kit["ending_shape"]]}.')
        if keep.get('last_image'):
            lines.append(f'Planned last image: {keep["last_image"]}')
    for row in keep.get('rehooks') or []:
        if row['chapter'] == number:
            lines.append(f'Re-hook this chapter with: {row["device"]}' + (f' ({row["hint"]}).' if row['hint'] else '.'))
    for plant in keep.get('plants') or []:
        if plant['planted_in'] == number:
            lines.append(f'Plant casually, without pointing at it: {plant["detail"]}.')
        elif plant['paid_in'] == number:
            lines.append(f'Pay off the plant from chapter {plant["planted_in"]}: {plant["detail"]}.')
    pair = (kit.get('signposts') or {}).get(str(number))
    if pair and number < count and not kit.get('light'):
        lines.append('Signposts (use one or neither): ' + ' / '.join(f'"{p}"' for p in pair) + '.')
    lines.append('One subscribe line goes right after this chapter\'s main payoff.' if keep.get('cta_after') == number
                 else 'No subscribe line in this chapter.')
    return '\n' + '\n'.join(x for x in lines if x)


def shorts(parent: str, niche: str, count: int, *, seed: str, path: Path | None = None) -> dict:
    """The Shorts step: one shared block and one short_shape per script. 'tail' goes at the end of the prompt."""
    past = usage(path)
    genre = resolve_genre(parent, text=niche)
    shapes, seen = [], list(past)
    for n in range(max(1, count)):
        shape = rotate('short_shape', (genres().get('rotation') or {})['short_shape'], f'{seed}{n}', seen)
        shapes.append(shape)
        seen.append({'short_shape': shape})
    shown = pick_examples(genre, 'short', seed, past, topic=niche, short_shape=shapes[0])
    lines = [f'short {n}: short_shape = {s} ({SHORT_MEANS[s]})' for n, s in enumerate(shapes, 1)]
    return {'version': 1, 'seed': str(seed), 'parent': parent, 'genre': genre, 'kind': 'short', 'usage': str(path or ''), 'short_shapes': shapes,
            'examples': [x['id'] for x in shown], 'block': block(genre, 'short', shown, _lessons(genre, 'short')),
            'tail': '\n\nGiven for this answer:\n' + '\n'.join(lines)}


def saved(kit: dict, gate: dict | None = None) -> dict:
    """What run.json keeps as run['youtuber'] for the learning loop (feedback.py): labels and numbers, no prompt text."""
    keep = {k: kit.get(k) for k in ('hook_type', 'hook_exit', 'ending_shape', 'short_shapes', 'examples') if kit.get(k)}
    keep['genre_key'] = kit.get('genre')
    if kit.get('kind') == 'long':
        keep['cta_mid_ask'] = bool((kit.get('retention') or {}).get('cta_after'))
    if gate and gate.get('mean') is not None:
        keep['score'] = gate['mean']
    return keep


def record(video_id: str, kit: dict, path: Path | None = None) -> None:
    """Remember what this video used, so the next one gets something else. Never raises."""
    path = path or Path(kit.get('usage') or USAGE)
    try:
        with _lock:
            videos = [v for v in usage(path) if v.get('id') != str(video_id)]
            row = {'id': str(video_id), 'at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'kind': kit.get('kind'),
                   'genre': kit.get('genre'), 'hook_type': kit.get('hook_type'), 'examples': kit.get('examples') or []}
            for shape in kit.get('short_shapes') or [None]:
                extra = {'short_shape': shape} if shape else {k: kit.get(k) for k in ('hook_exit', 'ending_shape')}
                videos.append({**row, **extra})
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
            with os.fdopen(handle, 'w', encoding='utf-8') as out:
                json.dump({'videos': videos[-KEEP:]}, out, ensure_ascii=False, indent=1)
            os.replace(name, path)
    except Exception:  # noqa: BLE001 - rotation memory is a nicety, never a failure
        log.warning('The playbook usage file could not be written', exc_info=True)


def tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)
