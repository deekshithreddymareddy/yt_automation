"""One video's edit: the only door between autopilot.py and the edit modules (EDIT_WIRING.md).

    edit = edit_run.start(run, plan, chapters, beats=beats, ...)     # None: this video is made as before
    if edit: lines_pauses = edit.pauses(...)                         # every step is one short call

One object holds what must be shared by all chapters: the style, the planners' states, one budget, one book of pictures,
one set of voice times, one list of notes. The chapters are painted by one worker and edited by one other, in order, so
nothing here is written by two threads at once except the notes (they have a lock).

The rules every method keeps:
- It never raises. When something fails it logs it, writes one note for run['notes'] and gives back what it was given (or
  None), so the caller goes on the way it did before these modules. A failed chapter leaves no trace in the shared states.
- Pictures are one list with one entry a sentence: a file, a stock clip (dict with 'file', 'skip', 'duration') or None. None
  means "no picture of its own": the picture before stays, is framed again, or a card stands there.
- Voice times are moved to the real pauses once, in hear(), and everybody uses those.
- The pause after a line comes from pauses() alone, a camera move from moves.py alone, a cut from cutplan.py alone.
"""
from __future__ import annotations

from collections import Counter
import copy
import functools
import json
import logging
import os
from pathlib import Path
import re
import threading
import zlib

import fit
import oldfilm
from . import budget, cards, cards_plan, cutplan, editcheck, editstyle, host_plan, moves, pictures, scene_sound, screen_text, soundstyle
from .editstyle import get

WPS = 2.6  # Words a second of the slowed fear voice: only for plans made before the voice is recorded.
CARD = 2.4  # A chapter card's seconds, for the same estimates.
CARD_KINDS = {'number_card': 'card', 'quote_card': 'quote_card', 'timeline_card': 'timeline', 'document_card': 'document',
              'map_card': 'map', 'end_bed': 'end_bed'}  # The names soundstyle.ambience_for knows.
log = logging.getLogger(__name__)
STORY_MAPS = 3  # Travelling maps in one told story, at most...
STORY_MAP_GAP = 75.0  # ...and this many seconds apart.
STORY_MAP_SECONDS = (3.4, 4.4)  # Long enough to read two names and see the line go; five seconds of drawn map was a stop.
BACK_SUITS = -4.0  # How well a photo of an earlier chapter must show what is said to come back (_suits); measured in tests of 29 December 2026.
STORY_HOLD = 6.0  # The last picture of a told story is held this long after the last word before it goes quiet.


def story_of(plan: dict, story=None) -> dict | None:
    """The told story a video is made from (youtuber/story.py's result: 'scenes', 'script', 'plan', 'last_detail'), or None: the
    video is edited by the older rules. It is handed to start(), or lies in the plan as 'story'."""
    found = story if story is not None else plan.get('story')
    if not isinstance(found, dict) or not any(isinstance(scene, dict) and str(scene.get('text') or '').strip() for scene in found.get('scenes') or ()):
        return None
    return found


def unseen(records, used) -> list[dict]:
    """Those of the photos that the video has not shown yet (used: the keys of those it has)."""
    return [record for record in records if str(record.get('key') or record['file']) not in used and Path(record['file']).is_file()]


def own_views(real: dict) -> list[dict]:
    """The other photos a real picture brought along that may stand in for it. Nobody's portrait turns into a hill, but where one was
    chosen for it."""
    plain = real.get('kind') == 'photo' and not real.get('is_person') and not real.get('victim')
    return [one for one in real.get('more') or () if (plain or one.get('cutaway')) and not one.get('lent')]


def story_host() -> str:
    """STORY_HOST: 'none' (the default) keeps the masked host out of a told story; 'ends' gives him its first and its last
    sentence, each with a clip of its own."""
    return 'ends' if os.environ.get('STORY_HOST', 'none').strip().lower() == 'ends' else 'none'


def enabled() -> bool:
    """The switch in .env: EDIT_STYLE=0 makes every video the way it was made before."""
    return os.environ.get('EDIT_STYLE', '1').strip().lower() not in ('0', 'off', 'no', 'false')


def _safe(what: str, given: int | None = None):
    """A method that never raises: on a failure it gives back its given-th argument (1 is the first after self), or None."""
    def wrap(method):
        @functools.wraps(method)
        def call(self, *args, **options):
            try:
                return method(self, *args, **options)
            except Exception:  # noqa: BLE001 - whatever went wrong, the video is made the way it was before
                log.warning('Edit style: %s failed', what, exc_info=True)
                self.note(f'The new edit rules could not be used for {what}; that part was made the old way.')
                return args[given - 1] if given else None
        return call
    return wrap


def start(run: dict, plan: dict, chapters: list[dict], *, beats=(), case_file: str = '', wiki: str = '', places=(),
          clips: int | None = None, host_from_start: bool = False, note=None, story: dict | None = None) -> 'Edit | None':
    """The edit of one long video, or None when it is to be made as before: the switch is off, it is no fear story, it has
    not the presenter's look, or the style cannot be read. Call it once, when the script is final and nothing is made yet.

    beats are the plan's chill beats, case_file the sources' text, wiki the article's title, places the story's places with
    coordinates (cards_plan.places_from_answer; without them no map), clips how many clips the host has. story, or
    plan['story'], is the told story the script came from (story_of): its scenes then lead the edit, not the older playbook."""
    try:
        if not enabled() or run.get('look') != 'presenter':
            return None
        genre = plan.get('genre') or run.get('genre')
        if genre != 'fear':
            return None  # Explainers stay as they are until the owner wants them changed (test_explainer_unchanged).
        key = (plan.get('youtuber') or {}).get('genre') if isinstance(plan.get('youtuber'), dict) else None
        if not key:
            key = editcheck.key_of({**plan, 'genre': genre}, run)
        style, problem = editstyle.load_or_none(key)
        if problem and note:
            note([problem])
        if style is None:
            return None
        return Edit(run, plan, chapters, style, beats=beats, case_file=case_file, wiki=wiki, places=places, clips=clips,
                    host_from_start=host_from_start, story=story_of(plan, story))
    except Exception:  # noqa: BLE001 - as before, then
        log.warning('Edit style: it could not be started', exc_info=True)
        if note:
            note(['The new edit rules could not be started; the video was edited the old way.'])
        return None


def short_fault(short: dict, genre: str):
    """The stock check for one fear Short, for shortmaker.pick_stock(fault=), or None: only today's checks. Shorts get no
    more than this from here (no planner is made for them yet, EDIT_HOOKS.md H14)."""
    try:
        if not enabled() or genre != 'fear':
            return None
        style, _ = editstyle.load_or_none(editcheck.key_of({**short, 'genre': genre}, {}))
        if style is None:
            return None
    except Exception:  # noqa: BLE001 - as before, then
        log.warning('Edit style: it could not be loaded for a short', exc_info=True)
        return None
    era, region = str(short.get('era') or ''), str(short.get('region') or '')
    story = f"{short.get('title') or ''} {short.get('topic') or ''}"

    def fault(sentence: dict, clip: dict, frames=(), matcher=None) -> str:
        try:
            terms = pictures.veto_terms(style, genre='fear', era=era, region=region, story=f"{story} {sentence.get('want') or ''}")
            return pictures.stock_fault(clip, style, terms, frames=frames, matcher=matcher, era=era)
        except Exception:  # noqa: BLE001 - the checks shortmaker has always made still stand
            log.warning('Edit style: a stock clip for a short could not be checked', exc_info=True)
            return ''
    return fault


NAME_SHORTEST = 1.4  # Seconds a name over a face is on screen, at least, its letters being typed included.


class Edit:
    def __init__(self, run: dict, plan: dict, chapters: list[dict], style: dict, *, beats=(), case_file: str = '', wiki: str = '',
                 places=(), clips: int | None = None, host_from_start: bool = False, story: dict | None = None):
        self.style, self.seed, self.plan, self.chapters = style, str(run['id']), plan, chapters
        self.number = zlib.crc32(self.seed.encode()) % 100000  # The same seed as a number, for the drawing functions.
        self.beats = [beat for beat in beats or () if isinstance(beat, dict)]
        self.case_file, self.places = str(case_file or ''), list(places or ())
        self.source_line = f'Wikipedia, \u201c{wiki}\u201d' if wiki else ''
        self.era, self.region = str(plan.get('era') or ''), str(plan.get('region') or '')
        self.year = pictures.story_year(self.era) or 0
        self.people = [person for person in plan.get('people') or () if isinstance(person, dict) and person.get('name')]
        self.names = [str(person['name']) for person in self.people]
        sheet = ((plan.get('story') or {}).get('fact_sheet') or {}) if isinstance(plan.get('story'), dict) else {}
        self.jobs = {str(row.get('name')): screen_text.job_of(row.get('text')) for row in sheet.get('people') or [] if row.get('status') == 'SURE'}
        self.story = f"{plan.get('title') or ''} {plan.get('topic') or ''}"
        self.hidden = 0.0 if host_from_start else float(get(style, 'long.host.cold_open_pictures_only_s', 6.0))
        self.lock, self.said_notes, self.rejected = threading.Lock(), [], Counter()
        # What the chapters share.
        self.cuts, self.cards, self.shown, self.carry = cutplan.new_state(), {}, {}, {}
        self.book = pictures.Lookbook(style)
        self.quiet: dict[int, list] = {}
        self.reals: list[dict] = []  # Every real picture of the video, with when it was last on screen.
        self.rows: list[dict] = []  # What was on screen, in video seconds, for the picture sounds.
        self.labels: list[dict] = []
        self.words: list[dict] = []
        self.missed: list[dict] = []  # The words of chapters cut the old way.
        self.named: set[str] = set()
        self.turns_done = 0
        self.uncounted = False  # A chapter cut the old way: its real pictures are not in self.reals.
        self.terms: dict[str, tuple] = {}
        self.story_told, self.marks, self.signs, self.routes = story, None, {}, []
        if story:
            self.marks = cutplan.story_marks(story, [chapter_lines(chapter) for chapter in chapters])
        # What is decided from the script.
        self.at, self.minutes = self._estimate()
        self.reveals = self._reveals()
        self.turns = self._turns()
        if clips is None:
            clips = 7
        told = [chapter_lines(chapter) for chapter in chapters]
        self.host = host_plan.HostState(style, self.minutes, seed=self.seed, clips=clips,
                                        full_frame=host_plan.turn_seconds(self.turns, told, WPS))
        self.host.once = bool(story)
        if not story:
            self.note(host_plan.turn_note(self.turns, self.minutes, style))

    # ----- notes ------------------------------------------------------------------------------------------------------

    def note(self, text: str) -> None:
        with self.lock:
            if text and text not in self.said_notes:
                self.said_notes.append(text)

    def notes(self) -> list[str]:
        """What the creator should know, each said once; the caller puts them into run['notes']."""
        with self.lock:
            said, self.said_notes = [*self.said_notes, *dict.fromkeys(self.host.notes)], []
        self.host.notes = []
        return said

    # ----- before the voice -------------------------------------------------------------------------------------------

    def _estimate(self) -> tuple[dict, float]:
        """({(chapter, sentence): about when it is said}, minutes), from the number of words."""
        at, times = 0.0, {}
        for number, chapter in enumerate(self.chapters):
            at += CARD if number and not self.story_told else 0.0  # A told story has no chapter cards.
            for index, line in enumerate(chapter_lines(chapter)):
                times[number, index] = at
                at += len(str(line).split()) / WPS
        return times, max(at, 1.0) / 60

    def _reveals(self) -> dict[int, dict]:
        """{beat number: how it is played} (budget.treat_reveals), by the beat's own number, so that no list has to be in
        the same order as another. A row also says whether its payoff is about somebody."""
        planned, found = {beat.get('n'): beat for beat in self.beats}, []
        for number, chapter in enumerate(self.chapters):
            index = -1
            for segment in chapter['segments']:
                index += len(segment['lines'])
                mark = segment.get('chill')
                if isinstance(mark, int) and not isinstance(mark, bool) and mark > 0 and segment['lines']:
                    found.append({'n': mark, 'at': self.at[number, index], 'place': (number, index),
                                  'strongest': bool((planned.get(mark) or {}).get('strongest')),
                                  'victim': cutplan.names_someone(segment['lines'][-1])})
        found.sort(key=lambda beat: beat['at'])
        rows = budget.treat_reveals(found, self.minutes, self.style, seed=self.seed) or []
        self.payoffs = {beat['place'] for beat in found}
        if self.story_told:  # Its held moments are silences: the music thins, and no swell, no boom and no quick cuts announce them.
            rows = [{'treatment': 'light', 'elements': ('thin_music',), 'burst': False, 'boom_delay': None, 'pause': None} for _ in rows]
        return {beat['n']: {**row, 'victim': beat['victim']} for beat, row in zip(found, rows)}

    def _turns(self) -> dict[int, set[int]]:
        """The sentences he has the screen for. A payoff and a quote that gets a card belong to their picture."""
        told = [chapter_lines(chapter) for chapter in self.chapters]
        if self.story_told:
            return host_plan.story_turns(told, WPS, ends=story_host() == 'ends')
        never = {(number + 1, index) for number, index in self.payoffs}
        ask, asked = None, ((self.plan.get('youtuber') or {}).get('retention') or {}).get('cta_after')
        for number, lines in enumerate(told, 1):
            for index, line in enumerate(lines):
                if self.source_line and cards_plan.spoken_quote(line, sources=self.case_file):
                    never.add((number, index))
                if re.search(r'\bsubscri', line, re.I) and (ask is None or number == asked):
                    ask = (number, index)
        return host_plan.host_turns(told, self.style, seed=self.seed, never=never, ask=ask, wps=WPS) or {}

    @_safe('the choice of the host\'s lines', given=2)
    def hosted(self, place: int, today: set) -> set:
        """The sentences of chapter place (from 0) he has the screen for: no search and no painting is spent on them."""
        return set(self.turns.get(place + 1, ()))

    def fault(self, sentence: dict, clip: dict, frames=(), matcher=None) -> str:
        """Why a stock clip may not stand for a sentence, or ''. Called twice: before the download with its tags only, after
        it with its frames. The clip checker is asked about modern things only where mixer has not asked already ('wild')."""
        try:
            want = str(sentence.get('want') or '')
            if self._stranger(str(sentence.get('line') or ''), clip):
                with self.lock:
                    self.rejected['strangers while a person of the story is named'] += 1
                return 'strangers while a person of the story is named'
            terms = self.terms.get(want)
            if terms is None:
                terms = self.terms[want] = pictures.veto_terms(self.style, genre='fear', era=self.era, region=self.region,
                                                               story=f'{self.story} {want}')
            why = pictures.stock_fault(clip, self.style, terms, frames=frames, era=self.era,
                                       matcher=None if sentence.get('wild') else matcher)
            if why:
                with self.lock:
                    self.rejected[re.split(r',|:| \d', why)[0]] += 1
            return why
        except Exception:  # noqa: BLE001 - the checks the mixer has always made still stand
            log.warning('Edit style: a stock clip could not be checked', exc_info=True)
            return ''

    def _stranger(self, line: str, clip: dict) -> bool:
        """People in a clip under a sentence that names somebody of the story: the viewer takes them for that person. Three men of an
        oyster boat in America were "McCormack and his men"."""
        import mixer  # noqa: PLC0415
        shown = clip.get('people') or not clip.get('real_film') and mixer.THINGS['people'].search(str(clip.get('about') or ''))
        words = lambda text: set(re.findall(r"[^\W\d_][\w'\u2019-]{2,}", re.sub(r"['\u2019]s\b", '', text)))  # noqa: E731
        names = {word for name in self.names for word in words(name) if word[0].isupper()}
        return bool(shown and names & words(line))

    @_safe('the check for repeated pictures')
    def repeats(self, files: list, texts: list, number: int, paint, matcher=None) -> None:
        """After chapter number is painted: what repeats an earlier picture, or shows our own time in an old story, is painted
        once more, and what still repeats loses its place (None: the picture before stays). files is changed in place. texts:
        the description of each sentence that was painted, else None. paint(prompts, seeds) -> [file or None]."""
        reals = getattr(files, 'real', None) or {}
        when = lambda index: self.at.get((number - 1, index))  # noqa: E731
        for index, file in enumerate(files):
            if file is None or texts[index]:
                continue
            if isinstance(file, dict):
                sig, name = _clip_signature(file), str(file.get('about') or file.get('id') or 'stock')
            else:
                sig, name = pictures.signature(file), str((reals.get(index) or {}).get('title') or Path(file).name)
            if sig is not None:
                self.book.add(sig, name, at=when(index), chapter=number, source=str((reals.get(index) or {}).get('key') or ''))
        painted = {}
        for index, file in enumerate(files):
            if texts[index] and isinstance(file, str) and file not in {row['file'] for row in painted.values()}:
                painted[texts[index]] = {'text': texts[index], 'file': file, 'at': when(index)}
        rows = list(painted.values())
        odd = []
        if rows and matcher is not None:
            terms = pictures.veto_terms(self.style, genre='fear', era=self.era, region=self.region, story=self.story)
            looks = pictures.modern_look(matcher, [Path(row['file']).read_bytes() for row in rows], terms, era=self.era)
            odd = [row for row, look in zip(rows, looks) if look]
        again, over = pictures.repaint_plan([row for row in rows if row not in odd], self.book, chapter=number, seed=self.seed)
        again += [{'text': row['text'], 'prompt': row['text'], 'seed': 800000 + number * 1000 + place}
                  for place, row in enumerate(odd)]
        made = paint([row['prompt'] for row in again], [row['seed'] for row in again]) if again else []
        fresh = {row['text']: file for row, file in zip(again, made) if file}
        still = {row['text'] for row in again} - set(fresh)  # One from our own time goes too: the picture before stays.
        if fresh:
            _, more = pictures.repaint_plan([{'text': text, 'file': file, 'at': painted[text]['at']} for text, file in fresh.items()],
                                            self.book, chapter=number, seed=self.seed, last=True)
            still |= set(more)
        for index, text in enumerate(texts):
            if not text or not isinstance(files[index], str):
                continue
            if text in still or text in over:
                files[index] = None
            elif text in fresh:
                files[index] = fresh[text]

    # ----- the voice --------------------------------------------------------------------------------------------------

    @_safe('the pauses', given=2)
    def pauses(self, chapter: dict, today: list[float]) -> list[float]:
        """The silence after each line. It replaces _chapter_lines' list and adds nothing to it."""
        return soundstyle.chapter_pauses(chapter['segments'], today, self.style, seed=self.seed, beats=self.beats,
                                         reveals=self.reveals)

    @_safe('the times of the words', given=2)
    def hear(self, number: int, narration: dict, samples, rate: int) -> dict:
        """The narration with its words moved to the pauses that are really in the recording. The one source of word times:
        captions, labels, cards, cuts and the host all read these. Sentence times are exact already and stay."""
        self.quiet[number] = cutplan.quiet_spans(samples, rate)
        return {**narration, 'words': cutplan.retime(narration['words'], self.quiet[number])}

    @_safe('the length of the ending', given=2)
    def tail(self, narration: dict, today: float) -> float:
        """Seconds to add after the last chapter's narration, its own closing silence counted once."""
        times = cards.end_times(float(narration['lines'][-1]['end']), self.style)
        return round(max(0.0, times['duration'] - float(narration['duration'])), 3)

    @_safe('the captions', given=1)
    def cues(self, cues: list[dict], words: list[dict], card: float) -> list[dict]:
        return screen_text.tidy_cues(cues, self.style, words=_shifted(words, card))

    @_safe('the sound of the voice')
    def voice(self, path, moments=()) -> float | None:
        """Runs the voice chain over narration.wav in place; its new loudness, for the gain (None: nothing was changed)."""
        full = [(moment['start'], moment['P']) for moment in moments if self._full(moment.get('n'))]
        return (soundstyle.process_voice(path, path, self.style, payoffs=full) or {}).get('lufs')

    def _full(self, n) -> bool:
        return (self.reveals.get(n) or {}).get('treatment') == 'full'

    # ----- one chapter's picture --------------------------------------------------------------------------------------

    def chapter(self, number: int, count: int, chapter: dict, plan: dict, narration: dict, owners: list[int], cues: list[dict],
                files: list, work, *, moments=(), offset: float = 0.0, turn: float | None = None) -> dict | None:
        """Everything on screen in one chapter, or None: then today's studio_shots, holds and labels are used.

        moments are chill_moments' (video seconds), offset is where the chapter starts in the video. Returns {'shots',
        'schedule' (the host's clips), 'cues' (all), 'burned' (without those under a quote card), 'labels', 'accents',
        'tag' (seconds the chapter tag stays), 'rows' (for shots1.json)}."""
        kept = self._remember()
        try:
            return self._chapter(number, count, chapter, plan, narration, owners, cues, files, Path(work), moments=moments,
                                 offset=float(offset), turn=turn)
        except Exception:  # noqa: BLE001 - this chapter is cut as before; the next one gets the rules again
            log.warning('Edit style: chapter %s could not be planned', number, exc_info=True)
            self._restore(kept)
            self.uncounted = True
            try:  # The check of the finished edit still needs this chapter's words.
                self.missed += _in_video(_shifted(narration['words'], float(plan['card'])), float(offset))
            except Exception:  # noqa: BLE001
                log.warning('Edit style: the words of chapter %s were not kept', number, exc_info=True)
            self.note(f'Chapter {number} was cut the old way: the new edit rules failed there.')
            return None

    def _remember(self) -> dict:
        names = ('cuts', 'cards', 'shown', 'carry', 'reals', 'rows', 'labels', 'words', 'named', 'turns_done', 'routes')
        kept = {name: copy.deepcopy(getattr(self, name)) for name in names}
        return {**kept, 'host': {key: copy.deepcopy(value) for key, value in vars(self.host).items() if key != 'style'}}

    def _restore(self, kept: dict) -> None:
        vars(self.host).update(kept.pop('host'))
        for name, value in kept.items():
            setattr(self, name, value)

    def _chapter(self, number, count, chapter, plan, narration, owners, cues, files, work, *, moments, offset, turn) -> dict | None:
        style, lines, card, duration = self.style, narration['lines'], float(plan['card']), float(plan['duration'])
        words, texts = _shifted(narration['words'], card), chapter_lines(chapter)
        reals = {index: real for index, real in (getattr(files, 'real', None) or {}).items() if index < len(lines)}
        his, last = set(self.turns.get(number, ())), number == count
        if self.story_told and self.marks:
            return self._story_chapter(number, chapter, plan, lines, words, texts, cues, files, reals, work, offset, last, his)
        beats = [{**moment, 'start': moment['start'] - offset, 'P': moment['P'] - offset,
                  **({'treatment': self.reveals[moment['n']], 'victim': self.reveals[moment['n']]['victim']}
                     if moment.get('n') in self.reveals else {})} for moment in moments or ()]
        seconds = {index: float(clip['duration']) - float(clip.get('skip', 0.5)) - 0.1 for index, clip in enumerate(files)
                   if isinstance(clip, dict) and clip.get('duration')}
        cuts = cutplan.cut_plan(lines, narration['words'], owners, chapter['segments'], card=card, duration=duration, style=style,
                                seed=self.seed, beats=beats, first=number == 1, number=number, offset=offset,
                                turn=turn if number == 1 else None, sources=cutplan.source_kinds(lines, files, reals, his),
                                quiet=self.quiet.get(number), tail=float(plan.get('tail') or 0.0), extras={},
                                clip_seconds=seconds, state=self.cuts)
        if not cuts:
            return None
        shots = cutplan.shots_from_cuts(cuts, plan, lines, files, reals=reals, hosts=his, style=style,
                                        hidden=self.hidden if number == 1 else 0.0,
                                        sizes={real['file']: _width(real['file']) for real in reals.values()})
        shots, labels = self._events(number, chapter, plan, lines, words, owners, shots, reals, beats, work, offset)
        if last:
            shots = self._ending(shots, plan, lines, reals, work, offset)
        shots = moves.plan_moves(shots, lines, style, seed=self.seed, number=number, state=self.cuts)
        shots = host_plan.zooms(shots, style, turn=self.turns_done, words=words)
        shots = host_plan.place_box(shots, style, self.host, start=offset)
        check_shots(shots, duration)
        self.turns_done += sum(shot['kind'] == 'presenter' for shot in shots)
        schedule = self._schedule(shots, words, offset)
        cues = screen_text.tidy_cues(cues, style, words=words, cuts=[shot['start'] for shot in shots[1:]])
        burned = cards.hide_captions(cues, [shot for shot in shots if shot.get('card')])
        accents = screen_text.emphasis(burned, style, names=[name for name in self.names if name not in self.named])
        for name in self.names:
            if re.search(r'\b' + re.escape(name.split()[-1]) + r'\b', ' '.join(texts)):
                self.named.add(name)
        rows = editcheck.shot_rows(shots, texts, offset, real_of=lambda shot: shot.get('real'))
        self._keep(shots, rows, files, chapter, reals, labels, words, offset)
        return {'shots': shots, 'schedule': schedule, 'cues': cues, 'burned': burned, 'labels': labels, 'accents': accents,
                'tag': float(get(style, 'long.text.chapter_tag.show_s', 6.0)), 'rows': rows}

    def _story_chapter(self, number, chapter, plan, lines, words, texts, cues, files, reals, work, offset, last, his) -> dict | None:
        """One chapter of a told story: the pictures follow its scenes (cutplan.story_shots), the camera stops in its held
        silences, a map goes along when our person travels, and there is no chapter title, no list of points and (STORY_HOST) no
        host between its first and last sentence. The only words are a real person's name, once, over his own photo."""
        style, card, duration = self.style, float(plan['card']), float(plan['duration'])
        marks = self.marks[number - 1]
        shots = cutplan.story_shots(lines, files, marks, reals=reals, card=card, duration=duration, state=self.cuts, offset=offset,
                                    signatures=self._sign, alike=lambda one, other: pictures.relation(one, other, style) == 'same', bare=pictures.bare)
        if not shots:
            return None
        # A second view may have taken its sentence (cutplan.unseen_views): it is not brought in again as another view.
        self.cuts.setdefault('views_shown', set()).update(str(shot['real'].get('key') or shot['real'].get('file')) for shot in shots if shot.get('real'))
        silences = cutplan.held_silences(lines, marks, card=card)
        after = self.marks[number] if number < len(self.marks) else []
        if after and after[0].get('pause') and duration - (card + float(lines[-1]['end'])) >= 0.45:
            # The silence before the next scene is the end of this chapter (story.chapters_of): the camera stands still in it too.
            silences.append((round(card + float(lines[-1]['end']), 3), round(duration, 3)))
        shots = cutplan.faces_on_names(shots, words, reals=reals, lines=lines, card=card)
        shots = cutplan.film_takes(shots, getattr(files, 'takes', None) or {})
        shots = cutplan.film_openings(shots, getattr(files, 'films', None) or {}, lines, words, card=card, held=silences)
        spoken = card + float(lines[-1]['end'])

        def leave(shots, spare) -> list[dict]:
            """Every picture that stands too long, left once for film. Only here is it known which ones do. spare(real): not this one, yet."""
            away = dict(getattr(files, 'away', None) or {})
            still = {index: row for index, row in cutplan.standing(shots, lines, card=card, spoken=spoken).items() if not spare((reals or {}).get(index) or {})}
            if still and callable(getattr(files, 'aside', None)):
                away.update(files.aside(reals, taken=getattr(files, 'takes', None) or {}, standing=still))
            return cutplan.cutaways(shots, away, words, spoken=spoken, held=silences)
        # Film first: a closer look at the same painted dials is still the same picture for fifteen seconds. A photo of a place that was
        # photographed twice goes to its other view first, and to film only when it still stands. A view that was shown before is none: one
        # bomber stood for twenty seconds, from nearer and nearer, because its other photo was already used (29 December 2026).
        shots = leave(shots, lambda real: bool(unseen(own_views(real), self.cuts['views_shown'])))
        shots = leave(shots, bool)   # Painted dials that still stand on both sides of their film are left once more: twenty seconds of them.
        shots = cutplan.looks_back(shots, words, spoken=spoken, held=silences, suits=self._suits(chapter, lines, card),
                                   earlier=[{**shot, 'gone': shot['gone'] - offset} for shot in self.cuts.get('earlier') or ()])
        shots = cutplan.closer_looks(shots, marks, words, spoken=spoken, offset=offset, held=silences,
                                     may=self._has_detail, views=self._other_views(reals, descriptions(chapter)))
        shots = leave(shots, lambda real: False)
        shots = cutplan.between_words(shots, words, held=silences)
        if last:
            shots = self._story_ending(shots, plan, lines, reals, offset)
        shots = self._story_host(shots, lines, his, card)
        shots = self._travel(shots, number, lines, marks, silences, work, card, offset)
        shots = moves.story_moves(shots, lines, marks, style, seed=self.seed, number=number, state=self.cuts, pauses=silences,
                                  look=getattr(fit, '_shared', None))
        shots = host_plan.zooms(shots, style, turn=self.turns_done, words=words)
        check_shots(shots, duration)
        self.turns_done += sum(shot['kind'] == 'presenter' for shot in shots)
        schedule = self._schedule(shots, words, offset)
        cues = screen_text.tidy_cues(cues, style, words=words, cuts=[shot['start'] for shot in shots[1:]])
        labels = self._story_names(shots, words)
        rows = _with_end_bed(editcheck.shot_rows(shots, texts, offset, real_of=lambda shot: shot.get('real')), shots, offset)
        held = [shot for shot in shots if shot['kind'] == 'picture' and shot['end'] - shot['start'] > 18.0 and not shot.get('ending')]
        if held:
            self.note(f'Chapter {number}: {len(held)} picture(s) stay on screen longer than 18 s, for want of another that fits: more real '
                      'pictures of these moments would help.')
        self.cuts.setdefault('earlier', []).extend({**{key: value for key, value in shot.items() if key not in ('camera', 'dissolve', 'closer')}, 'gone': offset + shot['end']}
                                                   for shot in shots if shot['kind'] == 'picture' and shot.get('real'))
        self._keep(shots, rows, files, chapter, reals, labels, words, offset)
        return {'shots': shots, 'schedule': schedule, 'cues': cues, 'burned': cues, 'labels': labels, 'accents': {}, 'tag': 0.0, 'rows': rows}

    @staticmethod
    def _suits(chapter: dict, lines: list[dict], card: float):
        """suits(shot, seconds) for cutplan.looks_back: how well a photo shows what is said then (its words and what its picture was to
        show), or None when it does not. Without the clip checker no photo of an earlier chapter comes back."""
        look, wanted, known = getattr(fit, '_shared', None), descriptions(chapter), {}

        def suits(shot: dict, at: float) -> float | None:
            index = max((n for n, line in enumerate(lines) if card + float(line['start']) - 0.3 <= at), default=0)
            key = (str(shot['file']), index)
            if key not in known:
                try:
                    # The sentence whole: "In February of 1959 an oil surveyor ... spot a plane" is no date to be left out.
                    texts = [text for text in (str(lines[index].get('text') or ''), oldfilm.LEAD_DATE.sub('', wanted[index]) if index < len(wanted) else '') if text]
                    known[key] = max(float(score) for score in look.logits([Path(shot['file']).read_bytes()], texts)[0])
                except Exception:  # noqa: BLE001 - the picture on the screen stays
                    known[key] = -99.0
            return known[key] if known[key] >= BACK_SUITS else None
        return suits if look is not None else None

    def _story_names(self, shots: list[dict], words: list[dict] = ()) -> list[dict]:
        """The name of each real person over his own photo, the first time it is on screen long enough to be read (real['who']:
        archive._faces), when the voice says it (words, in the chapter's seconds). Never over the crew's photo or a painted picture: nobody is given a face that is not his."""
        shown, rows = self.cuts.setdefault('names_shown', set()), []
        for place, shot in enumerate(shots):
            who = str((shot.get('real') or {}).get('who') or '') if shot['kind'] == 'picture' and not shot.get('card') else ''
            if not who or who in shown:
                continue
            end = shot['end']
            for after in shots[place + 1:]:
                if (after.get('real') or {}).get('who') != who or after['start'] > end + 0.01:
                    break
                end = after['end']
            text, start = who.upper(), shot['start'] + 0.1
            surname = who.split()[-1].casefold()
            # "Clyde slows down": a first name is his name too, and either of two people is theirs. ("Rip" is not in "Harold J. Ripslinger".)
            pair = ' and ' in who
            calls = {part.casefold().strip('."') for part in who.split() if len(part) > 2 and part != 'and'} if pair else {surname, who.split()[0].casefold()}
            here = [(float(word['start']), re.sub(r"['\u2019]s$|[^\w]", '', str(word['word']).casefold())) for word in words if start - 0.2 <= float(word['start']) < end]
            said = next((at for at, word in here if word in calls), None)
            if not pair:   # "Robert Toner" is said at "Toner"; "Clyde slows down. Buck Barrow is dead." is not Clyde at "Barrow".
                first = next((place for place, (_, word) in enumerate(here) if word in calls), None)
                said = next((at for at, word in here[first:first + 4] if word == surname), said) if first is not None else None
            if said is None and not pair and any(float(word['start']) >= end and re.sub(r"['\u2019]s$|[^\w]", '', str(word['word']).casefold()) == surname for word in words):
                continue   # "a sergeant they call Rip": his whole name comes when the voice says it.
            start = max(start, said - 0.25) if said is not None and end - said >= NAME_SHORTEST else start
            step = min(30, screen_text.type_step(text, self.style))
            end = min(end - 0.1, start + step * len(text) / 1000 + screen_text.label_hold(text, self.style))
            if end - start < NAME_SHORTEST:
                continue
            shown.add(who)
            rows.append({'index': 0, 'text': text, 'start': round(start, 3), 'end': round(end, 3), 'step': step, 'said': (round(start, 3), round(end, 3)),
                         'name': who, 'job': self.jobs.get(who, ''), **_label_room(shot)})
        return rows

    def _other_views(self, reals: dict, described: list[str]):
        """views(shot, count) for cutplan.closer_looks: the other photos the shot's own real picture brought along (archive.Match.more),
        then, for a painted picture of a place out of doors, those its chapter has left. Each photo is shown once in the video."""
        used = self.cuts.setdefault('views_shown', set())

        def take(records, count: int) -> list[dict]:
            free = unseen(records, used)[:count]
            used.update(str(record.get('key') or record['file']) for record in free)
            return free

        def views(shot: dict, count: int) -> list[dict]:
            real, line = shot.get('real') or {}, int(shot.get('line') or 0)
            if real:
                return take(own_views(real), count)
            scene = described[line] if line < len(described) else ''
            outside = bool(scene) and out_of_doors(scene)
            if not outside and not (scene and _open_ground(scene)):
                return []
            near = sorted(reals, key=lambda index: (abs(index - line), index))
            rows = [record for index in near for record in reversed(reals[index].get('more') or ()) if outside or record.get('lent')]
            return take(sorted(rows, key=lambda record: not record.get('lent')), count)   # What was brought along for a painted line comes first.
        return views

    def _has_detail(self, shot: dict) -> bool | str:
        """May this photo be shown again closer? Not a person's, and only when it is large enough to stay sharp. A painted one
        (1344 wide) has the detail for the small step only ('little')."""
        real = shot.get('real') or {}
        if real.get('is_person') or real.get('victim') or real.get('kind') == 'portrait':
            return False
        wide = _width(shot['file']) or 0
        little = not real and 1300 <= wide < 1500
        if wide < 1500 and not little:
            return False
        try:
            return moves._face_of(moves.read_picture(shot['file']))[0] is None and ('little' if little else True)
        except (RuntimeError, OSError):
            return False

    def _sign(self, file: str) -> dict | None:
        """A picture's signature, worked out once a video."""
        if file not in self.signs:
            try:
                self.signs[file] = None if Path(file).suffix.lower() in ('.mp4', '.webm', '.mov') else pictures.signature(file)
            except (ValueError, OSError):
                self.signs[file] = None
        return self.signs[file]

    def _story_ending(self, shots, plan, lines, reals, offset) -> list[dict]:
        """After the last word its picture is held, and then the same place grows quiet and dark for YouTube's end screen: no cut
        to a grey plate. Where the last picture is a person, a page, a clip or painted, a wide real place comes up instead."""
        duration, spoken = float(plan['duration']), float(plan['card']) + float(lines[-1]['end'])
        if duration - spoken < 4.0:
            return shots  # No room was left after the voice: it ends on its picture.
        shots = [dict(shot) for shot in shots]
        final, quiet = shots[-1], cutplan.snap(spoken + min(STORY_HOLD, (duration - spoken) * 0.4))
        real = final.get('real') or {}
        wide = _width(final['file']) if final['kind'] == 'picture' else None
        if final['kind'] == 'picture' and real.get('kind') == 'photo' and not real.get('is_person') and not real.get('victim') and wide:
            final['ending'] = {'at': round(quiet - final['start'], 3)}
            final['credit'] = real
            return shots
        source = cards.end_source([*self.reals, *(_real_row(row, None) for row in reals.values())], offset + quiet, final=final['file'])
        if source is None:  # No other real place: what is there grows quiet, whatever it is.
            if final['kind'] == 'picture':
                final['ending'] = {'at': round(quiet - final['start'], 3)}
            return shots
        final['end'] = quiet
        real = {key: value for key, value in source.items() if key not in ('end', 'person')}
        shots.append({'start': quiet, 'end': cutplan.snap(duration), 'kind': 'picture', 'file': str(source['file']), 'move': 0, 'line': final.get('line', 0),
                      'corner': False, 'framing': 1.0, 'part': 0, 'section': 'story', 'reason': None, 'burst': False, 'real': real, 'credit': real,
                      'dissolve': 1.2, 'ending': {'at': 0.6}, 'callback': True})
        return shots

    @staticmethod
    def _story_host(shots, lines, his, card) -> list[dict]:
        """The sentences the host says himself (story_turns), cut into the shots; the picture under one waits or goes on."""
        for line in sorted(his):
            start = 0.0 if line == 0 and card <= 0.05 else cutplan.snap(card + max(0.0, float(lines[line]['start']) - 0.08))
            end = cutplan.snap(card + (float(lines[line + 1]['start']) - 0.1 if line + 1 < len(lines) else float(lines[line]['end']) + 0.5))
            placed = []
            for shot in shots:
                if shot['end'] <= start + 1e-6 or shot['start'] >= end - 1e-6:
                    placed.append(shot)
                    continue
                if start - shot['start'] > 1e-3:
                    placed.append({**shot, 'end': start})
                if not any(row['kind'] == 'presenter' and row['line'] == line for row in placed):
                    placed.append({'start': start, 'end': end, 'kind': 'presenter', 'line': line})
                if shot['end'] - end > 1e-3:
                    later = {**shot, 'start': end}
                    if shot.get('ending'):
                        later['ending'] = {**shot['ending'], 'at': max(0.0, round(shot['ending']['at'] - (end - shot['start']), 3))}
                    later.pop('dissolve', None)
                    placed.append(later)
            shots = placed
        return shots

    def _travel(self, shots, number, lines, marks, silences, work, card, offset) -> list[dict]:
        """The map that goes along: when our person goes from one known place to another, the line is drawn from there to here
        while the going is told: under the last lines of the scene he leaves or the first of the one he comes to, whichever
        says that he goes. Where no line does, there is no map: once he is there it is late, and over anything else it is a
        lesson. Never over a held silence or in a biggest scene."""
        if not self.places or not _map_ready():
            return shots
        planned = []

        def going(index: int, before: dict | None, here: dict | None) -> bool:
            if before is None or here is None or before['name'] == here['name'] or not 0 <= index < len(lines) or marks[index].get('big'):
                return False
            if index == 0 and offset < 1.0 or not cutplan.MOVING.search(str(lines[index]['text'])) or not cards_plan._one_map(before, here):
                return False
            start = cutplan.snap(card + max(0.0, float(lines[index]['start']) - 0.1)) if index or card > 0.05 else 0.0
            if len(self.routes) + len(planned) >= STORY_MAPS or any(offset + start - at < STORY_MAP_GAP for at in (
                    *self.routes, *(offset + row['start'] for row in planned))):
                return False
            room = card + float(lines[index + 1]['start'] if index + 1 < len(lines) else lines[index]['end']) - start
            seconds = min(STORY_MAP_SECONDS[1], max(STORY_MAP_SECONDS[0], room))
            if card + float(lines[-1]['end']) - start < STORY_MAP_SECONDS[0] or any(a < start + seconds and b > start - 0.2 for a, b in silences):
                return False
            planned.append({'index': index, 'start': start, 'seconds': seconds, 'places': [before, here]})
            return True

        for index, mark in enumerate(marks):
            if not mark.get('opens'):
                continue
            here = self._place_in(mark.get('where')) or self._place_in(lines[index]['text'], line=True)
            if here is None:
                continue
            before, self.cuts['place'] = self.cuts.get('place'), here
            if self.cuts.pop('mapped', None) == here['name']:
                continue  # It was drawn as he left.
            for at in (index - 2, index - 1, index, index + 1):
                if at < len(marks) and going(at, before, here):
                    break
        # The scene after this one is a chapter of its own: the way there may be told in this one's last lines.
        after = self.marks[number] if number < len(self.marks) else []
        there = self._place_in(after[0].get('where')) if after else None
        if there is not None and any(going(at, self.cuts.get('place'), there) for at in (len(lines) - 2, len(lines) - 1)):
            self.cuts['mapped'] = there['name']
        for row in planned:
            try:
                stops = [{**row['places'][0], 'at': 0.2}, {**row['places'][1], 'at': round(row['seconds'] - 1.4, 2)}]
                made = cards.map_card(stops, [0, 1], row['seconds'], self.style, work / f"card{number}-travel{row['index']}.mp4", year=self.year or None,
                                      seed=self.number, travel=True)
                if not made:
                    continue
                shot = cards.card_shot(made, row['start'], row['index'], row['start'] + row['seconds'])
                # A big scene may begin with the way there: only its long hold afterwards is not to be cut into.
                placed = cards.insert_cards([{**one, 'reason': None} if one.get('reason') == 'dread' else one for one in shots], [shot])
                for one in placed:
                    if one['kind'] == 'picture' and one['end'] - one['start'] >= 8.0 and marks[one['line']].get('big'):
                        one['reason'] = 'dread'
                if any(one.get('card') == 'map_card' and abs(one['start'] - row['start']) < 0.05 for one in placed):
                    shots = placed
                    self.routes.append(offset + row['start'])
            except Exception:  # noqa: BLE001 - a map is never worth a chapter
                log.warning('Edit style: the travelling map of chapter %s was not made', number, exc_info=True)
        for shot in shots:
            shot.pop('tight', None)
            if shot.get('dissolve') and shot['end'] - shot['start'] < 2 * shot['dissolve']:
                shot.pop('dissolve')
        return shots

    def _place_in(self, text, line: bool = False) -> dict | None:
        """The known place a scene's own place line names, or (line) that its first sentence names: the longest name counts."""
        said = ' '.join(re.findall(r'\w+', str(text or '').lower()))
        found = [place for place in self.places if place.get('name') and re.search(
            r'\b' + re.escape(' '.join(re.findall(r'\w+', str(place['name']).lower()))) + r'\b', said)]
        if line and len(found) != 1:
            return None  # Two places in one sentence: which one he is at is not said.
        return max(found, key=lambda place: len(str(place['name'])), default=None)

    def _events(self, number, chapter, plan, lines, words, owners, shots, reals, beats, work, offset):
        """The cards and labels of a chapter, chosen under one budget: proposed first, then thinned out together, and only
        what is left is drawn. Quick runs and full reveals are counted, never dropped: they are rationed already."""
        style, card = self.style, float(plan['card'])
        held = [(shot['start'], shot['end']) for shot in shots if shot.get('reason') == 'reveal']
        his = [(shot['start'], shot['end']) for shot in shots if shot['kind'] == 'presenter']
        ending = [(shot['start'], shot['end']) for shot in shots if shot.get('tail')]
        bursts = [shot for before, shot in zip([{}, *shots], shots) if shot.get('burst') and not before.get('burst')]
        planner, seen = copy.deepcopy(self.cards), dict(self.shown)
        proposed = cards_plan.plan_interrupts(
            lines, words=_shifted(words, -card), segments=chapter['segments'], reals=reals, style=style, owners=owners,
            offset=offset + card, state=planner, sources=self.case_file, source_line=self.source_line, people=self.people,
            places=self.places, year=self.year, maps=bool(self.places) and _map_ready(),
            others=[*((start - card, 'host_full') for start, _ in his), *((shot['start'] - card, 'burst') for shot in bursts)],
            avoid=[(start - card, end - card) for start, end in (*held, *his, *ending)])
        made = screen_text.label_rows(plan, chapter['segments'], words, style, shown=seen, offset=offset, quiet=held,
                                      sources=self.case_file)
        labels, notes = made if made is not None else ([], [])
        for text in notes:
            log.info('Chapter %s: %s', number, text)
        people = [{part.lower() for part in name.split()} for name in self.names]
        named = lambda text: any(name <= {part.lower().strip('.,') for part in text.split()} for name in people)  # noqa: E731
        events = [{'kind': row['event'], 'at': offset + card + row['start'], 'card': row} for row in proposed]
        events += [{'kind': 'name_card' if named(row['text']) else 'stamp', 'at': offset + row['start'], 'label': row} for row in labels]
        events += [{'kind': 'burst', 'at': offset + shot['start'], 'keep': True} for shot in bursts]
        events += [{'kind': 'full_reveal', 'at': offset + beat['P'], 'keep': True} for beat in beats if self._full(beat.get('n'))]
        events += [{'kind': 'host_turn', 'at': offset + start} for start, _ in his]
        # A label may follow its own chapter's card at once: the card is gone by then. (At the card's own time every chapter
        # lost its opening date or place to the rule of one text in 8 seconds.)
        gap = float(get(style, 'long.budget.text_events_min_gap_s', 8.0) or 0.0)
        events += [{'kind': 'chapter_card', 'at': offset + min(0.0, card - gap)}] if card > 0 else []
        stay, gone = budget.edit_budget(events, style, start=offset, end=offset + float(plan['duration']), carry=self.carry)
        for event in gone:
            log.info('Chapter %s: %s at %.0f s is left out: %s', number, event['kind'], event['at'], event['why'])
        mapped, self.cards = self.cards.get('map'), planner
        behind = {index: real['file'] for index, real in reals.items() if real.get('kind') == 'photo'
                  and not real.get('is_person') and not real.get('victim')}
        drawn = cards_plan.make_cards([event['card'] for event in stay if 'card' in event], work, style, number=number,
                                      voice_start=card, seed=self.number, pictures=behind, photos=behind, sources=self.case_file,
                                      year=self.year or None) if any('card' in event for event in stay) else []
        for shot in drawn:  # The real picture on or behind a card needs its credit line too.
            if shot['card'] == 'document_card' or shot['card'] in ('quote_card', 'number_card') and shot['line'] in behind:
                shot['credit'] = reals.get(shot['line'])
        if self.cards.get('map') and not mapped and not any(shot['card'] == 'map_card' for shot in drawn):
            self.cards['map'] = False  # It was not drawn: the story may still get its map.
        shots = cards.insert_cards(shots, drawn)
        over = [(shot['start'], shot['end']) for shot in shots if shot.get('card')]
        labels = [event['label'] for event in stay if 'label' in event]
        wrong = set(screen_text.names_on_paintings(labels, shots, self.names))
        labels = [row for place, row in enumerate(labels) if place not in wrong
                  and not any(row['start'] < end and row['end'] > start for start, end in over)]
        # Only what is really shown counts as shown: a label left out here may still come later.
        starts = {round(offset + row['start'], 2) for row in labels}
        self.shown.update({key: at for key, at in seen.items() if self.shown.get(key) != at and round(at, 2) in starts})
        return shots, labels

    def _ending(self, shots, plan, lines, reals, work, offset):
        """The last chapter: the final story picture is held, then a calm new picture behind YouTube's end screen."""
        times = cards.end_times(float(plan['card']) + float(lines[-1]['end']), self.style)
        final = next((shot.get('file') for shot in reversed(shots) if shot['start'] < times['picture'][0] and not shot.get('card')
                      and shot['kind'] != 'presenter'), None)
        known = [*self.reals, *(_real_row(real, None) for real in reals.values())]
        source = cards.end_source(known, offset + times['bed'][0], final=final)
        bed = cards.end_bed(source['file'] if source else None, times['bed_seconds'], self.style, work / 'endbed.mp4', seed=self.number)
        shots = cards.end_shots(shots, bed, times)
        shots[-1]['end'] = float(plan['duration'])  # The chapter's own length is rounded to a frame.
        if source and bed:
            shots[-1]['credit'] = source
        return shots

    def _schedule(self, shots, words, offset):
        import presenter  # Here: presenter is a main file, and heavy.
        clips = presenter.host_clips(exclude=presenter.FEAR_EXCLUDE)
        lengths = {str(path): presenter._length(str(path)) for paths in clips.values() for path in paths}
        return host_plan.host_clips(shots, words, clips, self.style, self.host, start=offset, lengths=lengths)

    def _keep(self, shots, rows, files, chapter, reals, labels, words, offset) -> None:
        described = descriptions(chapter)
        for shot, row in zip(shots, rows):
            line = shot.get('line') or 0
            real = shot.get('real') or {}
            about = (shot.get('stock') or {}).get('about') or real.get('title') or (
                described[line] if shot['kind'] == 'picture' and line < len(described) else '')
            kind = 'host' if shot['kind'] == 'presenter' else CARD_KINDS.get(shot.get('card'), shot.get('card') or real.get('kind') or '')
            self.rows.append({'start': row['start'], 'end': row['end'], 'say': row['say'], 'about': about, 'kind': kind, 'chapter': round(offset, 1),
                              'want': described[line] if line < len(described) else ''})
        ended = {}
        for shot, row in zip(shots, rows):
            if shot.get('real'):
                ended[shot['real']['file']] = row['end']
        self.reals += [_real_row(real, ended.get(real['file'])) for real in reals.values()]
        self.labels += [{'text': row['text'], 'start': round(offset + row['start'], 3), 'end': round(offset + row['end'], 3)}
                        for row in labels]
        self.words += _in_video(words, offset)

    # ----- the soundtrack ---------------------------------------------------------------------------------------------

    @_safe('the music beds', given=1)
    def beds(self, beds: list, moods: list[str], folder) -> list:
        """The chapters' beds: a take of its own for this video, with enough middle for a phone."""
        return [None if bed is None else soundstyle.phone_bed(soundstyle.fresh_bed(mood, bed, self.seed, folder, self.style),
                                                              folder, self.style) for bed, mood in zip(beds, moods)]

    @_safe('the sound effects', given=1)
    def effects(self, effects: dict, folder) -> dict:
        return soundstyle.fear_effects(effects, folder, self.style, self.seed)

    @_safe('the sound design', given=1)
    def design(self, design: dict, *, effects: dict, speech, duration: float, cards_at=(), faces=(), folder=None) -> dict:
        """sound_design_fear's answer after the style: each beat as its treatment says, shallow dips, rationed accents."""
        made = soundstyle.treat_design(design, self.reveals, self.style, effects=effects, speech=speech, duration=duration)
        if self.story_told:
            made = {**made, 'builds': sorted([*made['builds'], *soundstyle.slow_rises(made.get('beats'))])}
        events, report = soundstyle.style_events(made['events'], duration, self.style, cards=cards_at, folder=folder,
                                                 quiet=faces, seed=self.seed)
        return {**made, 'events': events, 'ducks': soundstyle.style_dips(made['ducks'], self.style),
                'builds': soundstyle.style_builds(made['builds'], self.style), 'accents': report}

    @_safe('the sounds of the pictures', given=1)
    def ambience(self, effects, path, duration: float, folder, beats=()):
        """The effects file with wind, fire or rain where the picture shows them. Rows of chapters planned the old way are
        missing: those stay as they are."""
        quiet = [(float(beat['P']) - 12.0, float(beat['P']) + 4.0) for beat in beats or ()
                 if beat.get('device') == 'D5' and beat.get('P') is not None and self._full(beat.get('n'))]
        real = soundstyle.real_sounds(self.seed)
        have = {kind for kind in (*scene_sound.PLACES, *scene_sound.DEEDS, *soundstyle.AMBIENCES) if kind in real or kind not in soundstyle.REAL_ONLY}
        if self.marks:   # A told story: the sound of the place its scene plays in, held until the story leaves it.
            rows = scene_sound.rows(self.rows, self.style, seed=self.seed, quiet=quiet, kinds=have)
            log.info('The sound of its places is heard in %.0f%% of the story: %s', 100 * scene_sound.share(rows, duration), ', '.join(sorted({row['kind'] for row in rows})))
        else:
            rows = [row for row in soundstyle.ambience_rows(self.rows, self.style, seed=self.seed, quiet=quiet, duration=duration)
                    if row['kind'] in real or row['kind'] not in soundstyle.REAL_ONLY]
        return soundstyle.add_ambience(path, duration, rows, folder, self.style, seed=self.seed, own=real) or effects if rows else effects

    @_safe('the quiet moments of the music')
    def safe_dips(self, track: dict, dips, speech) -> list | None:
        """The dips again when one of them would sound like a dropout on a phone (the music is then written once more), else
        None."""
        safe = soundstyle.safe_dips(track['file'], dips, speech, self.style, track['lufs'])
        return safe if [tuple(dip) for dip in safe] != [tuple(dip) for dip in dips] else None

    @_safe('the mix')
    def mix(self, speech) -> dict | None:
        """assemble_checked's mix= : how the music gives way to the voice, its end, and how far the mix is corrected."""
        options = soundstyle.mix_options(self.style)
        return {'duck': soundstyle.speech_duck(speech, self.style), 'fade_out': options['fade_out'],
                'fade_curve': options['fade_curve'], 'audio_kbps': options['audio_kbps'], 'bed_gap': options['bed_gap'], 'tolerance': options['tolerance'],
                'correct_over': options['correct_over'], 'step': functools.partial(soundstyle.master_step, style=self.style)}

    # ----- after the video --------------------------------------------------------------------------------------------

    @_safe('the edit check')
    def check(self, folder, *, about: dict, run: dict, events=(), number: int = 1) -> dict | None:
        """Writes edit1.json (labels, sounds, words) and edit-check1.txt, and puts what is wrong into the notes. The first
        videos are only warned about, except for what misleads a viewer (editcheck.SOFT_AT_FIRST)."""
        folder = Path(folder)
        sounds = [{'time': event['time'], 'kind': event.get('kind') or Path(str(event['file'])).stem.split('_')[0],
                   'length': event.get('length') or editcheck._sounds_for(event)} for event in events or ()]
        (folder / f'edit{number}.json').write_text(json.dumps({'labels': self.labels, 'events': sounds, 'words': sorted(
            [*self.words, *self.missed], key=lambda word: word['start'])},
                                                              ensure_ascii=False), encoding='utf-8')
        result = editcheck.check(folder, style=self.style, number=number, about=about, run=run, soft=True)
        (folder / f'edit-check{number}.txt').write_text(result['report'], encoding='utf-8')
        for line in result['before_posting']:
            self.note(f'Before posting: {line}')
        return result

    @_safe('the count of real pictures')
    def supply(self) -> dict:
        """After the video: did it have enough real pictures (H17a)? Only a note until the count can be made before the script."""
        answer = pictures.real_supply(self.reals, round(self.minutes, 1), self.style)
        if not self.uncounted and answer['needed'] and answer['count'] < answer['needed']:  # Its own note speaks of a video not made yet.
            self.note(f"{answer['count']} real pictures of this story were shown; {answer['needed']} are wanted for a video "
                      'this long, or it leans on stock and painted pictures.')
        if self.rejected:
            self.note('Stock clips left out: ' + ', '.join(f'{many} ({why})' for why, many in self.rejected.most_common(4)) + '.')
        return answer


# ----- small things ----------------------------------------------------------------------------------------------------

def chapter_lines(chapter: dict) -> list[str]:
    return [str(line) for segment in chapter['segments'] for line in segment['lines']]


def _with_end_bed(rows: list[dict], shots: list[dict], offset: float) -> list[dict]:
    """The rows with the quiet end of the last picture as a row of its own, as the check reads it."""
    if not shots or not shots[-1].get('ending') or not rows:
        return rows
    quiet = round(offset + shots[-1]['start'] + float(shots[-1]['ending']['at']), 3)
    if quiet - rows[-1]['start'] < 0.7:
        return [*rows[:-1], {**rows[-1], 'end_bed': True}]
    return [*rows[:-1], {**rows[-1], 'end': quiet}, {**rows[-1], 'start': quiet, 'end_bed': True}]


def out_of_doors(scene: str) -> bool:
    """A picture set in the open by day, with nothing in it that must be seen itself: a real view of the place can follow it."""
    import archive
    return not any(rule.search(scene) for rule in (archive.INDOORS, archive.BY_NIGHT, archive.STORMY))


def _open_ground(scene: str) -> bool:
    import archive
    return archive.on_open_ground(scene)


def descriptions(chapter: dict) -> list[str]:
    """What each sentence's picture is to show, the way autopilot._paint_chapter reads the script."""
    out = []
    for segment in chapter['segments']:
        described = segment.get('pictures') or []
        for position in range(len(segment['lines'])):
            out.append(str(described[min(position, len(described) - 1)] if described else segment.get('visual') or ''))
    return out


def check_shots(shots: list[dict], duration: float) -> None:
    """What render_studio needs: from 0 to the chapter's end without a gap, and every file there. Raises otherwise."""
    if not shots or abs(shots[0]['start']) > 1e-6 or abs(shots[-1]['end'] - duration) > 0.034:
        raise ValueError('The shots do not cover the chapter.')
    for before, after in zip(shots, shots[1:]):
        if abs(before['end'] - after['start']) > 1e-3:
            raise ValueError(f"A gap in the shots at {before['end']:.2f} s.")
    for shot in shots:
        if shot['end'] - shot['start'] < 0.03:
            raise ValueError(f"A shot of no length at {shot['start']:.2f} s.")
        if shot['kind'] != 'presenter' and not Path(str(shot['file'])).is_file():
            raise ValueError(f"A picture is missing: {shot['file']}")


def _shifted(words, by: float) -> list[dict]:
    return [{**word, 'start': word['start'] + by, 'end': word['end'] + by} for word in words]


def _in_video(words, offset: float) -> list[dict]:
    return [{'word': word['word'], 'start': round(offset + word['start'], 3), 'end': round(offset + word['end'], 3),
             **({'exact': True} if word.get('exact') else {'estimate': True})} for word in words]


def _label_room(shot: dict) -> dict:
    """{'room': pixels} between where a name label starts and the photo beside it, when that photo lies as a print."""
    camera = shot.get('camera') or {}
    if camera.get('stage') != 'print':
        return {}
    from PIL import Image
    from .scene_look import print_left
    try:
        with Image.open(shot['file']) as picture:
            return {'room': round(print_left(*picture.size, camera) - 112 - 26)}
    except (OSError, KeyError):
        return {}


def _width(file) -> int | None:
    from PIL import Image
    try:
        with Image.open(file) as picture:
            return picture.size[0]
    except OSError:
        return None


def _real_row(real: dict, end: float | None) -> dict:
    """One real picture as cards.end_source and pictures.real_supply read it."""
    return {**real, 'end': end, 'person': bool(real.get('is_person') or real.get('victim'))}


def _clip_signature(clip: dict) -> dict | None:
    import cv2
    video = cv2.VideoCapture(str(clip['file']))
    try:
        video.set(cv2.CAP_PROP_POS_MSEC, float(clip.get('skip', 0.5)) * 1000)
        good, frame = video.read()
        return pictures.signature(frame) if good else None
    finally:
        video.release()


def _map_ready() -> bool:
    from . import cards_map
    return bool(cards_map.map_ready())
