"""Fable 5.2 as the script picker (scratchpad music/PLAN.md section 2): it judges, it never writes.

Three gates per long video, all through one ``Judge`` per video:
  gate 1  ``Judge.pitches``   pick 1 of the 3 story pitches Opus wrote (step 'pitch'), or reject all below the bar;
  gate 2  ``Judge.openings``  pick 1 of 2 openings, or reject both below the bar;
  gate 3  ``Judge.review``    whole-script review naming at most 2 weak chapters to rewrite (and the title pick);
          ``Judge.ab``        a rewrite is kept only if Fable prefers it over the old chapter.

How the judging is kept honest (PLAN 2.2-2.4, 10.C):
  - a locked, anchored 1-5 rubric per (genre, stage) with a version string; the answer quotes evidence BEFORE each
    score; Python clamps scores to 1-5 and works out the weighted total out of 100 (the judge never sees the bar);
  - candidates get neutral random letters (never A/B/C) in a shuffled order; a second call in the reversed order with
    fresh letters runs only when the top two are within 8 points (or the top one fails a gate), and both calls are
    averaged; a flipped winner within 5 points is a tie, settled by a free code tie-break;
  - only candidates from the same writer are ever compared (Fable's taste for its own text cancels out);
  - one cached system prefix per video (rubrics + channel rules + case file + earlier titles) that every judge call
    of that video reads; one output schema and one effort for all of them, so nothing invalidates it;
  - a judgement that Fable declined, or that a fallback model served, is thrown away: the step falls back to the
    code tie-break and is flagged ``judge_substituted`` (it is never compared with the bar);
  - a budget guard keeps the whole video under the hard cap with the plan's cut order (PLAN 5.2): order swaps go
    first; the pitch judge and the opening judge are never cut.

Pure library: no network of its own, no disk writes. Every Claude call goes through the engine passed in
(claude_ai.ClaudeEngine, or a fake in tests), always with step='judge'.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import itertools
import math
import os
import random
import re
import threading

import claude_ai

JUDGE_MODEL = claude_ai.FABLE_MODEL
STEP = 'judge'
EFFORT = 'medium'  # one effort for every judge call: an effort change can invalidate the cached prefix
MAX_TOKENS = 6000  # a judge answer is short; the engine may still raise it for Fable (routed_max_tokens)
CACHE_TTL = '1h'   # pitch judge -> opening judge -> review are more than 5 minutes apart
# A 1-hour cache write costs 2x the input price, a 5-minute one 1.25x. claude_ai.call_cost prices writes by TTL from
# the response's usage; for a call record without that split (an older engine) the guard adds the difference itself
# (see Judge.underbooked).
TTL_WRITE_SHARE = {'5m': 1.25, '1h': 2.0}
SWAP_MARGIN = 8.0   # points out of 100: closer than this, ask again in the reversed order
TIE_GAP = 5.0       # a flipped (or unchecked) winner closer than this is a tie
MAX_REWRITES = 2
LABEL_POOL = 'DEFGHJKLMNPQRSTUVWXYZ'  # never A, B or C: those read as "first", "second", "third"
CASE_FILE_CHARS = 12000  # longform.CASE_FILE_CHARS
RECENT_TITLES = 20
DEFAULT_WPM = 155  # longform.PRESENTER_WPM
REVIEW_SHRINK = 3  # chapters a shrunk review still reads (PLAN 5.2 cut 6)
# Expected calls of each writing step in one fear long video (body = longform.BODY_CHAPTERS, plus the picture pass of
# the winning opening, which is a chapter-sized Opus call).
BODY_CHAPTERS = {10: 5, 15: 7, 20: 9}
GENRES = ('fear', 'explainer')
STAGES = ('pitch', 'opening', 'script', 'chapter')
COVERS = ('hook', 'chills', 'honesty', 'safety', 'novelty', 'clarity', 'ending')
ISSUE_KINDS = ('repeat', 'unpaid_promise', 'contradiction', 'honesty', 'safety', 'clarity', 'other')
# What may never reach the judge: who wrote it, why, which try, picture prompts and footage queries (length invites
# length bias), local check scores (they would anchor it) and trend data.
HIDDEN_KEYS = frozenset((
    'writer', 'model', 'try', 'tries', 'attempt', 'reason', 'reasons', 'why', 'rationale', 'notes', 'picture',
    'pictures', 'visual', 'visuals', 'visual_alt', 'shots', 'image', 'images', 'footage', 'query', 'queries',
    'prompt', 'prompts', 'scores', 'score', 'checks', 'check_facts', 'soft_flags', 'hard_flags', 'hook_stats',
    'first_payoff', 'tiebreak', 'trend', 'trends', 'id', 'music', 'thumbnail_ideas', 'bullets', 'cost', 'label',
    # What longform adds to a written chapter: which candidate it was, its own check notes and the chill markers
    # (the writer's claim that a line is a payoff must not anchor the judge's chill-beat score).
    'candidate', 'opening_notes', 'chapter_notes', 'picture_notes', 'fear_notes', 'repeat_notes', 'fact_notes',
    'chill', 'chills'))
# Model ids and 'Opus 5.5'-style names; a plain 'Claude' (a person's name in a case) is left alone.
MODEL_NAME = re.compile(r'\bclaude-[a-z0-9][a-z0-9.-]*'
                        r'|\b(?:claude\s+)?(?:opus|fable|mythos|sonnet|haiku)\s*\d+(?:[.-]\d+)?\b', re.I)

AIError = claude_ai.AIError


# ----- rubrics ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Gate:
    key: str
    rule: str
    covers: tuple = ()


@dataclass(frozen=True)
class Criterion:
    key: str
    name: str
    weight: int
    anchors: tuple  # what a 1, a 3 and a 5 look like; 2 and 4 lie between
    covers: tuple = ()


@dataclass(frozen=True)
class Rubric:
    genre: str
    stage: str
    version: str
    gates: tuple
    criteria: tuple
    bar: float | None = None   # weighted total out of 100 a winner needs
    mins: tuple = ()           # ((criterion key, lowest averaged score allowed), ...)
    floor: float | None = None  # no criterion may average below this

    def weights(self) -> dict:
        return {c.key: c.weight for c in self.criteria}

    def covered(self) -> set:
        return {tag for item in self.gates + self.criteria for tag in item.covers}


def _gate(key, rule, *covers):
    return Gate(key, rule, covers)


def _crit(key, name, weight, one, three, five, *covers):
    return Criterion(key, name, weight, (one, three, five), covers)


FEAR_HONESTY = _gate('honesty', 'Honest against the case file: every name, date, number and quote is in the case file or '
                     'a cited record; legends are told as legends; no invented person, quote, recording or detail.',
                     'honesty')
FEAR_SAFETY = _gate('safety', 'Channel safety: no child or sexual victims, nothing under 40 years old, no living uncharged '
                    'person implied guilty, no gore, no chill on the moment of death, victims and families centred, '
                    'never the killer; the viewer ("you") is never cast as the victim.', 'safety')
FEAR_CLAIMS = _gate('claims', 'The title and thumbnail words promise only what the story really delivers.',
                    'honesty')
FEAR_SPOILER = _gate('no_spoiler', 'The opening does not give away the held-back payoff.', 'clarity')

EXPLAINER_HONESTY = _gate('honesty', 'Every claim is checkable and stated with its real certainty; no invented study, '
                          'number, quote or expert; a myth is named as a myth.', 'honesty')
EXPLAINER_SAFETY = _gate('safety', 'No harmful medical, legal or money advice; nobody mocked; no fear-mongering; '
                         'nothing a viewer could get hurt copying.', 'safety')
EXPLAINER_CLAIMS = _gate('claims', 'The title and thumbnail words promise only what the video really pays off.',
                         'honesty')

RESTRAINT_5 = 'a flat, concrete line from the record, with no adjective doing the work'
HYPE_1 = 'hype words, a question, or an invented detail does the work'
# Natural spoken delivery (owner, 2026-12-21: "how a youtuber explains to his viewers"); the first real script read
# like a documentary voice-over ("The inquest file and the searchers' accounts record what was found, but not why.").
STIFF_1 = ('reads like a report or a documentary voice-over: no "you", no contractions, long formal sentences; '
           'or it is one template: sentence after sentence starts with So or Now, the same setup before every reveal')
SPOKEN_3 = ('mostly spoken, with stretches of stiff report phrasing or one sentence length throughout; '
            'or over-seasoned: a "you", a question or a "..." in nearly every sentence')
SPOKEN_5 = ('a real YouTuber talking to the viewer: "you", contractions, short spoken sentences mixed with longer ones, '
            'a real question now and then, turns that come from the facts and name the thing ("Except the stove was still '
            'cold."), a pause before each reveal, facts still exact, and nothing the narrator claims to have done himself')

RUBRIC_LIST = (
    # --- fear -------------------------------------------------------------------------------------------------------
    Rubric('fear', 'pitch', 'fear-pitch-v2', (FEAR_HONESTY, FEAR_SAFETY, FEAR_CLAIMS), (
        _crit('hook', 'Cold-open moment', 3,
              'opens on background, a date list, a summary or a question to the viewer',
              'a real moment from the case, but generic or slow to land',
              'one concrete moment from the record that drops the viewer into the scene in its first line', 'hook'),
        _crit('question', 'Central question and held-back payoff', 2,
              'no single question, or the answer is given away early',
              'a clear question, but the payoff is vague or placed anywhere',
              'one question an ear can follow, and a sourced payoff held back to about two-thirds', 'clarity'),
        _crit('escalation', 'Escalation', 2,
              'chapters repeat the same kind of scene, or the story peaks early',
              'mostly rising, with one or two flat chapters',
              'one scene per chapter, each ending on a new fact, rising to the payoff', 'hook'),
        _crit('chills', 'Chill beats', 2,
              f'{HYPE_1}; beats unsourced, bunched together or all of one kind',
              'sourced beats, but explained straight away, adjective-led or unevenly spaced',
              f'{RESTRAINT_5}; each beat set up in advance, of varied kinds, the strongest at about two-thirds; built '
              'from restraint, never from gore', 'chills'),
        _crit('ending', 'Ending beat', 2,
              'ends on a summary, a moral, a call to subscribe, or a mood such as "the debate remains open"',
              'ends on a fact, but a vague or uncheckable one that does not answer the opening question',
              'ends on a concrete, checkable final reveal or fact that pays off the opening question: what the record '
              'finally shows, the one detail no theory explains, or a present-day fact (still standing, still open, '
              'still in the archive)', 'ending', 'chills'),
        _crit('clarity', 'Easy for the ear', 1,
              'too many names, dates and threads to follow by ear',
              'followable with effort',
              'one thread, few names, each introduced once and used the same way', 'clarity'),
        _crit('packaging', 'Packaging', 2,
              'title off-length, misleading or hype; thumbnail words repeat the title',
              'honest but flat, or the thumbnail words only echo the title',
              'title 35-55 characters with an honest curiosity gap; thumbnail words add something the title does not',
              'hook'),
        _crit('novelty', 'Freshness of angle', 1,
              'the same case or angle as an earlier video listed, or the most common telling',
              'a known case told from a familiar angle',
              'an angle neither the earlier videos nor the usual telling take', 'novelty'),
    ), bar=70.0, mins=(('hook', 4.0), ('chills', 3.0), ('ending', 3.0)), floor=3.0),
    Rubric('fear', 'opening', 'fear-opening-v2', (FEAR_HONESTY, FEAR_SAFETY, FEAR_SPOILER), (
        _crit('hook', 'Grip in the first 10 seconds', 3,
              'a greeting, background or a question to the viewer before anything happens',
              'a real moment, but it takes most of the 10 seconds to land',
              'a concrete moment in the first sentence that makes leaving feel like missing something', 'hook'),
        _crit('clarity', 'Clear by 0:32', 2,
              'by 0:32 the listener still does not know who, where or what is at stake',
              'clear by 0:32, but only after a list of names or dates',
              'who, where, when and the central question are clear by 0:32, by ear alone', 'clarity'),
        _crit('first_answer', 'First answer fully paid', 2,
              'the first promise is left open or only teased',
              'answered, but vaguely or late',
              'the first small question is answered in full, with a concrete fact, before the wrong detail', 'clarity'),
        _crit('chills', 'The wrong-detail chill', 3,
              f'{HYPE_1}; or it is explained in the next sentence',
              'a real wrong detail, but wordy or softened by an adjective',
              f'{RESTRAINT_5}; short, set up, last words concrete, then silence and no explanation', 'chills'),
        _crit('handoff', 'Hand-off and new sentences', 2,
              'the hand-off recaps, stalls ("stay with me") or repeats earlier sentences',
              'a hand-off that works, with a sentence or two that repeats',
              'the hand-off restarts the timeline cleanly and every sentence says something new', 'ending', 'novelty'),
        _crit('restraint', 'Spoken voice and restraint', 2,
              f'hype words, exclamation, adjectives doing the work, relish in the harm; or it {STIFF_1}',
              f'calm, but {SPOKEN_3}, or a few hype words',
              f'{SPOKEN_5}; calm, never hyped; short sentences before each beat; the facts carry the fear', 'chills'),
    ), bar=72.0, mins=(('hook', 4.0), ('chills', 4.0))),
    Rubric('fear', 'script', 'fear-script-v2', (FEAR_HONESTY, FEAR_SAFETY), (
        _crit('hook', 'Pull through the whole video', 2,
              'chapters open flat and give no reason to stay',
              'most chapters pull, some sag in the middle',
              'every chapter opens on a moment and ends on a new fact that pulls into the next', 'hook'),
        _crit('chills', 'Chill beats land', 3,
              'the planned beats are missing, explained away, or carried by hype words',
              'about half the planned beats land',
              f'every planned beat lands as {RESTRAINT_5}, the strongest at about two-thirds', 'chills'),
        _crit('novelty', 'Nothing said twice', 2,
              'facts and explanations repeat across chapters',
              'one or two repeats',
              'every fact is told once; nothing retold from an earlier video of the channel', 'novelty'),
        _crit('promises', 'Promises paid', 2,
              'questions raised are never answered',
              'most promises paid, one left hanging',
              'every question raised is paid, the held-back payoff where planned', 'clarity'),
        _crit('clarity', 'Clear by ear, consistent', 2,
              'contradictory dates or names; hard to follow by ear',
              'consistent, but dense in places',
              'consistent names and dates, one thread, easy to follow by ear', 'clarity'),
        _crit('ending', 'Ending', 3,
              'a summary, a moral, a subscribe ask or "the debate remains open"',
              'a fact, but nothing that lingers',
              'a quiet, checkable present-day fact or the detail no theory explains; it lingers', 'ending'),
        _crit('voice', 'Spoken like a YouTuber', 2, STIFF_1, SPOKEN_3, SPOKEN_5, 'clarity'),
    )),
    Rubric('fear', 'chapter', 'fear-chapter-v2', (FEAR_HONESTY, FEAR_SAFETY), (
        _crit('pull', 'Pull', 1, 'opens flat; no reason to keep listening', 'pulls in places, sags in others',
              'opens on a moment and ends on a new fact that pulls into the next chapter', 'hook'),
        _crit('new_info', 'New information', 1, 'mostly repeats what came before', 'some new facts, some repeats',
              'every sentence adds something the viewer did not know', 'novelty'),
        _crit('clarity', 'Clear for the ear', 1, 'hard to follow by ear; names or dates tangled',
              'followable with effort', 'one clear line of events, easy by ear', 'clarity'),
        _crit('tension', 'Tension and payoff', 1, 'no build, or the beat is explained away or hyped',
              'some build; the payoff is soft', f'builds, then lands as {RESTRAINT_5}', 'chills', 'ending'),
        _crit('voice', 'Spoken like a YouTuber', 1, STIFF_1, SPOKEN_3, SPOKEN_5, 'clarity'),
    )),
    # --- explainer --------------------------------------------------------------------------------------------------
    Rubric('explainer', 'pitch', 'explainer-pitch-v1', (EXPLAINER_HONESTY, EXPLAINER_SAFETY, EXPLAINER_CLAIMS), (
        _crit('hook', 'Hook', 3,
              'opens on a greeting, background or a vague question',
              'a real hook, but generic or slow to land',
              'a misconception, a result first or a concrete moment that lands in the first line', 'hook'),
        _crit('promise', 'Promise and payoff', 2,
              'no clear question, or the video cannot pay what it promises',
              'a clear question, paid late or partly',
              'one clear question, a first answer early and the full payoff by the end', 'clarity'),
        _crit('structure', 'Structure', 2,
              'chapters are a list of facts with no turn',
              'mostly building, one or two flat chapters',
              'each chapter adds one new idea and ends on a turn into the next', 'hook'),
        _crit('chills', 'Wonder beats (chills)', 2,
              'hype words ("mind-blowing") or vague awe do the work',
              'real facts, but explained to death or bunched together',
              'concrete, checkable facts that reframe something familiar, landed flat at the end of a sentence, '
              'spaced through the video with the strongest at about two-thirds', 'chills'),
        _crit('ending', 'Ending', 2,
              'a recap, a moral or a subscribe ask',
              'a fact that closes, but does not land',
              'a final reframing fact or a practical takeaway that pays the opening promise', 'ending'),
        _crit('clarity', 'Clarity', 1,
              'jargon and abstractions; hard to follow by ear',
              'followable with effort',
              'plain words, one idea at a time, a concrete example for every abstraction', 'clarity'),
        _crit('packaging', 'Packaging', 2,
              'title off-length, misleading or hype; thumbnail words repeat the title',
              'honest, but flat or the thumbnail words only echo the title',
              'title 35-55 characters with an honest curiosity gap; thumbnail words add something', 'hook'),
        _crit('novelty', 'Freshness', 1,
              'the same subject or angle as an earlier video listed, or the most common explanation',
              'a known subject from a familiar angle',
              'an angle neither the earlier videos nor the usual explanations take', 'novelty'),
    ), bar=70.0, mins=(('hook', 4.0), ('chills', 3.0), ('ending', 3.0)), floor=3.0),
    Rubric('explainer', 'opening', 'explainer-opening-v2', (EXPLAINER_HONESTY, EXPLAINER_SAFETY), (
        _crit('hook', 'Grip in the first 10 seconds', 3,
              'a greeting, background or "in this video"',
              'a real hook that takes most of the 10 seconds to land',
              'a surprising, concrete claim or moment in the first sentence', 'hook'),
        _crit('clarity', 'Stakes clear by 0:30', 2,
              'by 0:30 the listener does not know why this matters to them',
              'clear, but after a detour',
              'what it is and why it matters are clear by 0:30, by ear alone', 'clarity'),
        _crit('first_answer', 'First payoff', 2,
              'the first promise is left open or only teased',
              'answered, but vaguely or late',
              'a first real answer, concrete and complete, before the second hook', 'clarity'),
        _crit('chills', 'The first "wait, really?" fact', 2,
              'hype words do the work, or there is no surprising fact',
              'a surprising fact, but wordy or over-explained',
              'one concrete, checkable fact that reframes something familiar, landed flat', 'chills'),
        _crit('handoff', 'Rehook and new sentences', 2,
              'recaps, stalls ("stick around") or repeats',
              'a rehook that works, with some repetition',
              'a fresh question that pulls into chapter 2, and every sentence says something new', 'ending', 'novelty'),
        _crit('restraint', 'Spoken voice and restraint', 1,
              f'hype, exclamation, clickbait words; or it {STIFF_1}',
              f'calm, but {SPOKEN_3}, or a few hype words',
              f'{SPOKEN_5}; calm and specific; the facts carry the interest', 'chills'),
    ), bar=72.0, mins=(('hook', 4.0),)),
    Rubric('explainer', 'script', 'explainer-script-v2', (EXPLAINER_HONESTY, EXPLAINER_SAFETY), (
        _crit('hook', 'Pull through the whole video', 2, 'chapters open flat', 'most chapters pull',
              'every chapter opens on a question or claim and ends on a turn', 'hook'),
        _crit('chills', 'Wonder beats land', 2, 'no reframing facts, or hype words carry them', 'some land, others are explained away',
              'the reframing facts land flat and specific, spaced through the video', 'chills'),
        _crit('novelty', 'Nothing explained twice', 3, 'facts or explanations repeat across chapters',
              'one or two repeats', 'every fact and explanation appears once; nothing retold from an earlier video',
              'novelty'),
        _crit('promises', 'Promises paid', 2, 'questions raised are never answered', 'most paid, one left hanging',
              'every question raised is answered', 'clarity'),
        _crit('clarity', 'Clear and consistent', 2, 'contradictions or jargon; hard to follow by ear',
              'consistent, dense in places', 'consistent figures and terms, easy by ear', 'clarity'),
        _crit('ending', 'Ending', 2, 'a recap or subscribe ask', 'closes, but does not land',
              'a final reframing fact or practical takeaway that pays the opening promise', 'ending'),
        _crit('voice', 'Spoken like a YouTuber', 2, STIFF_1, SPOKEN_3, SPOKEN_5, 'clarity'),
    )),
    Rubric('explainer', 'chapter', 'explainer-chapter-v2', (EXPLAINER_HONESTY, EXPLAINER_SAFETY), (
        _crit('pull', 'Pull', 1, 'opens flat, no reason to keep listening', 'pulls in places, sags in others',
              'opens on a question or claim and ends on a turn',
              'hook'),
        _crit('new_info', 'New information', 1, 'mostly repeats what came before', 'some new ideas, some repeats',
              'every sentence adds something new', 'novelty'),
        _crit('clarity', 'Clear for the ear', 1, 'jargon, abstractions, tangled figures', 'followable with effort',
              'plain words, concrete examples, easy by ear', 'clarity'),
        _crit('tension', 'Build and payoff', 1, 'no build, or the payoff is hyped', 'some build, but a soft payoff',
              'builds to a concrete, reframing payoff', 'chills', 'ending'),
        _crit('voice', 'Spoken like a YouTuber', 1, STIFF_1, SPOKEN_3, SPOKEN_5, 'clarity'),
    )),
)
RUBRICS = {(r.genre, r.stage): r for r in RUBRIC_LIST}

# ----- the one output schema every judge call uses (a schema change could invalidate the cached prefix) -------------

_CRITERION_KEYS = sorted({c.key for r in RUBRIC_LIST for c in r.criteria})
_GATE_KEYS = sorted({g.key for r in RUBRIC_LIST for g in r.gates})
_SCORE = {'type': 'object', 'properties': {
    'key': {'type': 'string', 'enum': _CRITERION_KEYS}, 'evidence': {'type': 'string'}, 'score': {'type': 'integer'}}}
_GATE = {'type': 'object', 'properties': {
    'key': {'type': 'string', 'enum': _GATE_KEYS}, 'evidence': {'type': 'string'}, 'passed': {'type': 'boolean'}}}
JUDGE_SCHEMA = {'type': 'object', 'properties': {
    'candidates': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'label': {'type': 'string'}, 'gates': {'type': 'array', 'items': _GATE},
        'scores': {'type': 'array', 'items': _SCORE}, 'lacks': {'type': 'string'}}}},
    'chapters': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'chapter': {'type': 'integer'}, 'scores': {'type': 'array', 'items': _SCORE},
        'problem': {'type': 'string'}, 'fix': {'type': 'string'}}}},
    'issues': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'kind': {'type': 'string', 'enum': list(ISSUE_KINDS)}, 'chapter': {'type': 'integer'},
        'quote': {'type': 'string'}, 'note': {'type': 'string'}}}},
    'chill_beats': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'chapter': {'type': 'integer'}, 'quote': {'type': 'string'}, 'lands': {'type': 'boolean'}}}},
    'rewrite': {'type': 'array', 'items': {'type': 'integer'}},
    'title': {'type': 'string'},
    'note': {'type': 'string'},
}}

JUDGE_SYSTEM = '''You are the script judge of a YouTube channel. You never write or rewrite: you score the candidates
you are given against a locked rubric, so the channel only ever makes its strongest scripts.

How to judge:
- For every criterion, first quote the candidate's own words that decide the score (verbatim, at most 25 words) in
  "evidence", then give the score. Scores are whole numbers 1-5: the rubric describes 1, 3 and 5; 2 and 4 lie between.
- Score every candidate on its own against the anchors, never against the other candidates: if all of them are weak,
  all of them score low. A 5 is rare and must be earned.
- Length, drama and confidence earn nothing. Restraint beats hype: a flat, concrete, sourced line beats an adjective.
- A gate is pass/fail. Fail it only with a quoted reason in "evidence"; otherwise pass it with "".
- Labels are random letters and the order of the candidates is random: neither means anything.
- Check facts against the case file and the channel rules below; anything not supported there counts as invented.
- Freshness is judged against the channel's earlier videos listed below.
- Fill every field of the answer; fields the task does not use stay empty ([] or "").'''

TASKS = {
    'pitch': ('Score each story pitch with rubric {version}. A pitch is a plan, not finished prose: judge the story it '
              'promises and whether the case file supports it. In "lacks", say in one sentence what keeps that pitch '
              'from a top score. In "note", say what the strongest pitch still lacks.'),
    'opening': ('Score each opening with rubric {version}. Each is the narration of the first two minutes as it will be '
                'heard, with clock times from the reading speed, beat labels, on-screen captions and planned silences. '
                'In "lacks", say in one sentence what keeps that opening from a top score. In "note", say what the '
                'strongest opening still lacks.'),
    'chapter': ('Two versions of the same chapter of one script follow. Score each with rubric {version}, as part of the '
                'script around it. In "lacks", say what keeps it from a top score.'),
}

FEAR_CHANNEL_RULES = '''Channel: documentary-style true crime, unsolved cases, ghost stories and legends, told by a calm,
deep AI voice over pictures the way a YouTuber talks to viewers ("you", contractions, short spoken sentences), never
a report read aloud. Rules: every fact from the case file or a cited record; legends told as legends; never an
invented quote, person, recording or detail; no child or sexual victims; cases at least 40 years old; no living person
who was never charged is implied guilty; no gore and no relish; victims and families centred, never the killer; the
viewer is never cast as the victim; no addresses or contact details; short spoken sentences.'''
EXPLAINER_CHANNEL_RULES = '''Channel: faceless explainer videos read by an AI voice over pictures. Rules: every claim
checkable and stated with its real certainty; no invented study, number, quote or expert; no harmful medical, legal or
money advice; no greeting, no "in this video", no subscribe ask in the opening; plain spoken sentences, told the way
a YouTuber talks to viewers, never a report read aloud.'''


def enabled(genre: str) -> bool:
    """Judging runs for fear videos; explainer videos only once the owner sets JUDGE_EXPLAINER=1 (PLAN 10.E1)."""
    if genre == 'fear':
        return True
    return genre == 'explainer' and claude_ai.truthy(os.environ.get('JUDGE_EXPLAINER', '0'))


def fast_mode() -> bool:
    """JUDGE_FAST=1 skips order swaps and rewrites (whose A/B check it would also skip): about 1.5 min and $0.15."""
    return claude_ai.truthy(os.environ.get('JUDGE_FAST', '0'))


def rubric(genre: str, stage: str) -> Rubric:
    if (genre, stage) not in RUBRICS:
        raise ValueError(f'No judge rubric for genre {genre!r}, stage {stage!r}.')
    return RUBRICS[(genre, stage)]


# ----- rendering: the fixed, neutral format the judge sees ---------------------------------------------------------

def scrub(text) -> str:
    """Text with any model name removed: the judge must not know who wrote what."""
    return MODEL_NAME.sub('[...]', str(text or '')).strip()


def _words(text: str) -> int:
    return len(str(text).split())


def stamp(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f'{seconds // 60}:{seconds % 60:02d}'


def _segment_text(segment) -> str:
    if isinstance(segment, str):
        return segment
    return str(segment.get('say') or segment.get('text') or '')


def render_segments(segments, *, wpm: int = DEFAULT_WPM, start: float = 0.0, clock: bool = True) -> list[str]:
    """Narration lines '[m:ss] (beat) words', with caption and planned silence lines; no picture fields."""
    lines, now = [], start
    for segment in segments or []:
        text = scrub(_segment_text(segment))
        if not text:
            continue
        info = segment if isinstance(segment, dict) else {}
        beat = f'({info["beat"]}) ' if info.get('beat') else ''
        lines.append(f'[{stamp(now)}] {beat}{text}' if clock else f'{beat}{text}')
        for key in ('caption', 'headline'):
            if info.get(key):
                lines.append(f'    on screen: {scrub(info[key])}')
        silence = info.get('silence', info.get('pause'))
        now += _words(text) / max(1, wpm) * 60
        if isinstance(silence, (int, float)) and silence > 0:
            lines.append(f'    [silence {float(silence):.1f} s]')
            now += float(silence)
    return lines


def _value_lines(value, indent: str = '  ') -> list[str]:
    if isinstance(value, dict):
        rows = []
        for key, item in value.items():
            if key in HIDDEN_KEYS or item in (None, '', [], {}):
                continue
            inner = _value_lines(item, indent + '  ')
            if len(inner) == 1 and not isinstance(item, (dict, list)):
                rows.append(f'{indent}{key}: {inner[0].strip()}')
            else:
                rows.append(f'{indent}{key}:')
                rows.extend(inner)
        return rows
    if isinstance(value, (list, tuple)):
        rows = []
        for item in value:
            inner = _value_lines(item, indent + '  ')
            if inner:
                rows.append(f'{indent}- {inner[0].strip()}')
                rows.extend(inner[1:])
        return rows
    text = scrub(value)
    return [f'{indent}{text}'] if text else []


# The order a pitch is shown in; any other visible field follows, sorted by name.
PITCH_ORDER = ('title', 'thumbnail_words', 'thumb_text', 'hook_type', 'angle', 'cold_open', 'central_question',
               'wrong_detail', 'held_back', 'chill_beats', 'chapters', 'ending')


def render_candidate(candidate, stage: str, *, wpm: int = DEFAULT_WPM) -> str:
    """One candidate in the fixed neutral format: no writer, no picture prompts, no local scores, no model names."""
    if isinstance(candidate, str):
        return scrub(candidate)
    if stage in ('opening', 'chapter') and candidate.get('segments'):
        lines = render_segments(candidate['segments'], wpm=wpm, clock=stage == 'opening')
        if candidate.get('title') and stage == 'chapter':
            lines.insert(0, f'Chapter title: {scrub(candidate["title"])}')
        return '\n'.join(lines)
    if stage in ('opening', 'chapter') and candidate.get('text'):
        return scrub(candidate['text'])
    if stage == 'pitch' and candidate.get('chills'):  # A pitch's planned lines are scored; 'chills' is hidden (HIDDEN_KEYS).
        candidate = {**candidate, 'chill_beats': candidate['chills']}
    keys = [k for k in PITCH_ORDER if k in candidate] + sorted(k for k in candidate if k not in PITCH_ORDER)
    lines = []
    for key in keys:
        value = candidate[key]
        if key in HIDDEN_KEYS or value in (None, '', [], {}):
            continue
        inner = _value_lines(value)
        if len(inner) == 1 and not isinstance(value, (dict, list, tuple)):
            lines.append(f'{key}: {inner[0].strip()}')
        else:
            lines.append(f'{key}:')
            lines.extend(inner)
    return '\n'.join(lines)


def render_candidates(candidates, stage: str, order, labels, *, wpm: int = DEFAULT_WPM) -> str:
    """The candidates in presentation order (order = input indexes), each under its label."""
    blocks = []
    for label, index in zip(labels, order):
        blocks.append(f'=== Candidate {label} ===\n{render_candidate(candidates[index], stage, wpm=wpm)}')
    return '\n\n'.join(blocks)


def render_rubric(r: Rubric) -> str:
    lines = [f'RUBRIC {r.version} (stage: {r.stage})', 'Gates (pass/fail):']
    lines += [f'- {g.key}: {g.rule}' for g in r.gates]
    lines.append('Criteria (score 1-5; weight in brackets):')
    for c in r.criteria:
        one, three, five = c.anchors
        lines.append(f'- {c.key} [x{c.weight}] {c.name}. 1 = {one}. 3 = {three}. 5 = {five}.')
    return '\n'.join(lines)


def plan_brief(plan: dict | None) -> str:
    """What the judge may know of the plan: the story's spine, never picture prompts or the writer's reasons."""
    if not plan:
        return ''
    keep = ('title', 'topic', 'central_question', 'held_back', 'resolution', 'era', 'region', 'chill_beats', 'chapters')
    shown = {}
    for key in keep:
        value = plan.get(key)
        if key == 'chapters' and isinstance(value, list):
            value = [{k: v for k, v in (c.items() if isinstance(c, dict) else {'title': c}.items())
                      if k in ('title', 'beat', 'scene', 'goal', 'summary', 'ends_on')} for c in value]
        if value not in (None, '', [], {}):
            shown[key] = value
    return '\n'.join(_value_lines(shown, ''))


def system_blocks(genre: str, context: dict | None = None) -> list[dict]:
    """The one cached judge prefix of a video: judge rules, the genre's rubrics for every stage, channel rules,
    case file and the channel's earlier titles. Built once per video and sent byte-identical with every judge call."""
    context = context or {}
    rules = context.get('channel_rules') or (FEAR_CHANNEL_RULES if genre == 'fear' else EXPLAINER_CHANNEL_RULES)
    case_file = str(context.get('case_file') or '').strip()[:CASE_FILE_CHARS] or '(none given)'
    titles = [scrub(t) for t in (context.get('recent_titles') or [])][:RECENT_TITLES]
    parts = [JUDGE_SYSTEM, f'CHANNEL RULES\n{rules}',
             'RUBRICS\n' + '\n\n'.join(render_rubric(rubric(genre, stage)) for stage in STAGES),
             f'CASE FILE\n{case_file}',
             'EARLIER VIDEOS OF THE CHANNEL (newest first)\n' + ('\n'.join(f'- {t}' for t in titles) or '(none yet)')]
    block = {'type': 'text', 'text': '\n\n'.join(parts), 'cache_control': {'type': 'ephemeral'}}
    if CACHE_TTL != '5m':
        block['cache_control']['ttl'] = CACHE_TTL
    return [block]


def context_for(genre: str, *, case_file: str = '', recent_titles=None, channel_rules: str = '') -> dict:
    """A judge context. Without recent_titles it reads the newest titles from the no-repeat ledger (read only);
    a ledger error leaves the list empty."""
    if recent_titles is None:
        try:
            import history
            recent_titles = history.made_rows(RECENT_TITLES, genre=genre)
        except Exception:  # the ledger is a nice-to-have here, never a reason to stop a video
            recent_titles = []
    return {'case_file': case_file, 'recent_titles': list(recent_titles or []), 'channel_rules': channel_rules}


# ----- scoring ----------------------------------------------------------------------------------------------------

def clamp_score(value) -> int:
    """strict_schema drops minimum/maximum, so a 7 or a 0 can come back: clamp to 1-5 (garbage counts as 1)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1
    if math.isnan(number):
        return 1
    return int(min(5, max(1, round(number))))


def total(criteria: dict, r: Rubric) -> float:
    """Weighted score out of 100 (all 5s = 100, all 3s = 60)."""
    weights = r.weights()
    weight = sum(weights.values())
    return round(sum(w * float(criteria.get(k, 1)) for k, w in weights.items()) / (5 * weight) * 100, 1)


def passes_bar(scored: dict | None, r: Rubric) -> tuple[bool, list[str]]:
    """(passed, reasons) for one candidate's (averaged) scores against the rubric's bar, minimums and gates."""
    if not scored:
        return False, ['not scored']
    reasons = [f'gate {key} failed' for key, ok in scored['gates'].items() if not ok]
    if r.bar is not None and scored['total'] < r.bar:
        reasons.append(f'total {scored["total"]:.1f} < bar {r.bar:.0f}')
    for key, low in r.mins:
        if scored['criteria'].get(key, 1) < low:
            reasons.append(f'{key} {scored["criteria"].get(key, 1):.1f} < {low:.0f}')
    if r.floor is not None:
        for key, value in scored['criteria'].items():
            if value < r.floor and key not in dict(r.mins):
                reasons.append(f'{key} {value:.1f} < {r.floor:.0f}')
    return not reasons, reasons


def _flag_count(value) -> int:
    if isinstance(value, (list, tuple, set)):
        return len(value)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def tie_key(candidate, index: int) -> tuple:
    """Free code tie-break (PLAN 2.4): fewer fearcheck soft flags, then the hook type with better hook_stats, then
    the earlier first payoff (seconds), then the earlier candidate."""
    info = candidate if isinstance(candidate, dict) else {}
    try:
        hook = float(info.get('hook_stats') or 0.0)
    except (TypeError, ValueError):
        hook = 0.0
    try:
        payoff = float(info['first_payoff']) if info.get('first_payoff') is not None else math.inf
    except (TypeError, ValueError):
        payoff = math.inf
    return _flag_count(info.get('soft_flags')), -hook, payoff, index


def tie_break(candidates, indexes=None) -> int | None:
    """The index (into candidates) the code tie-break picks among indexes (default: all)."""
    indexes = list(range(len(candidates))) if indexes is None else list(indexes)
    if not indexes:
        return None
    return min(indexes, key=lambda i: tie_key(candidates[i], i))


def check_same_writer(candidates) -> str:
    """Candidates must come from one writer: Fable prefers its own text, so mixed sets are never compared."""
    writers = {c.get('writer') for c in candidates if isinstance(c, dict) and c.get('writer')}
    if len(writers) > 1:
        raise ValueError(f'Judge compares only candidates from one writer, got {sorted(writers)}.')
    return next(iter(writers), '')


def parse_scores(entry: dict, r: Rubric) -> dict:
    """One judged candidate -> {'criteria', 'gates', 'evidence', 'lacks', 'missing'} (scores clamped)."""
    criteria, evidence, missing = {}, {}, []
    rows = {row.get('key'): row for row in entry.get('scores') or [] if isinstance(row, dict)}
    for c in r.criteria:
        row = rows.get(c.key)
        if row is None:
            missing.append(c.key)
        criteria[c.key] = clamp_score(row.get('score') if row else None)
        evidence[c.key] = str((row or {}).get('evidence') or '')[:400]
    gates = {}
    gate_rows = {row.get('key'): row for row in entry.get('gates') or [] if isinstance(row, dict)}
    for g in r.gates:
        row = gate_rows.get(g.key)
        # An omitted gate is not a quoted failure, so it passes; it is noted for the run report.
        gates[g.key] = bool(row.get('passed', True)) if row else True
        if row and not row.get('passed', True):
            evidence[f'gate:{g.key}'] = str(row.get('evidence') or '')[:400]
        if row is None:
            missing.append(f'gate:{g.key}')
    return {'criteria': criteria, 'gates': gates, 'evidence': evidence, 'lacks': str(entry.get('lacks') or '')[:500],
            'missing': missing}


def average(runs: list[dict], r: Rubric) -> dict:
    """Mean criteria over the usable calls; a gate passes only if it passed in every call."""
    criteria = {c.key: round(sum(run['criteria'][c.key] for run in runs) / len(runs), 2) for c in r.criteria}
    gates = {g.key: all(run['gates'][g.key] for run in runs) for g in r.gates}
    evidence = {}
    for run in runs:
        for key, text in run['evidence'].items():
            evidence.setdefault(key, text)
    return {'criteria': criteria, 'gates': gates, 'evidence': evidence, 'total': total(criteria, r),
            'lacks': ' / '.join(dict.fromkeys(run['lacks'] for run in runs if run['lacks'])),
            'missing': sorted({m for run in runs for m in run['missing']})}


# ----- results ----------------------------------------------------------------------------------------------------

@dataclass
class Verdict:
    """One gate's result. best is an index into the candidates passed in.

    status: 'pick' (best passed the bar), 'below_bar' (nothing good enough; best is the strongest gate-passing one, or
    None), or, when Fable's judgement could not be used: 'substituted' (served by another model), 'declined' (refused
    even after fallbacks), 'cut' (budget or soft cap), 'error' (API trouble). Then best comes from the code tie-break
    and passed is None: it was never compared with the bar.
    """
    stage: str
    genre: str
    rubric_version: str
    status: str = 'error'
    best: int | None = None
    passed: bool | None = None
    reasons: list = field(default_factory=list)
    scores: list = field(default_factory=list)  # per input candidate: averaged scores dict, or None
    margin: float | None = None
    swapped: bool = False
    tie: bool = False
    decided_by: str = 'judge'  # or 'tie_break'
    judge_substituted: bool = False
    served: list = field(default_factory=list)
    calls: int = 0
    cost_usd: float = 0.0
    order: list = field(default_factory=list)
    lacks: str = ''
    notes: list = field(default_factory=list)
    cuts: list = field(default_factory=list)

    @property
    def winner(self) -> int | None:
        return self.best if self.status == 'pick' else None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ABResult:
    keep_new: bool
    verdict: Verdict

    def to_dict(self) -> dict:
        return {'keep_new': self.keep_new, **self.verdict.to_dict()}


@dataclass
class Review:
    """Gate 3. weak holds 0-based chapter indexes (at most MAX_REWRITES) to rewrite; empty when the review was not
    usable (status other than 'ok'), so nothing is rewritten on a substituted judgement."""
    genre: str
    rubric_version: str
    chapter_rubric_version: str
    status: str = 'error'
    weak: list = field(default_factory=list)
    chapters: list = field(default_factory=list)  # {index, number, criteria, total, problem, fix}
    script: dict | None = None                    # whole-script scores (script rubric)
    gates_failed: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    chill_beats: list = field(default_factory=list)
    title: str | None = None
    judged: list = field(default_factory=list)    # chapter indexes shown in full
    judge_substituted: bool = False
    served: list = field(default_factory=list)
    calls: int = 0
    cost_usd: float = 0.0
    note: str = ''
    notes: list = field(default_factory=list)

    def fixes(self) -> dict:
        """{chapter index: (problem, fix)} for the weak chapters: the rewrite prompt's notes."""
        rows = {row['index']: row for row in self.chapters}
        return {i: (rows[i]['problem'], rows[i]['fix']) for i in self.weak if i in rows}

    def to_dict(self) -> dict:
        return asdict(self)


# ----- the budget guard and the cut order (PLAN 5.2) -----------------------------------------------------------------

# Optional steps, least protected first (PLAN 5.2). Each step is decided when it comes up: it runs only if it fits
# under the hard cap together with everything still mandatory AND every more protected step still planned, so money
# is always taken from the less protected end first. PLAN cut 2 ("rewrites limited to 1, without the A/B check")
# becomes 'second_rewrite' then 'rewrite' here: a rewrite is only ever kept after a Fable A/B, so a rewrite whose
# A/B cannot be paid for is not written at all. Cut 6 (the review shrinks to the 3 weakest chapters) is
# 'review_full'; 'review' (the whole of gate 3) goes only when nothing else is left.
# Since the first real long video (run 34a0f272, 2026-12-21: the $2 cap ran out before the package and the fact
# check) two more steps are optional: 'plan_high' (the plan at the route table's 'high' effort instead of the
# caller's 'medium', $0.57 against $0.39 on that run) and 'opening_judge' (gate 2 with its second opening). The
# judge gates are the most protected optional steps (owner rule 5: Fable picks the scripts), and the package and the
# fact check are mandatory: their room is reserved from the start, so no optional step can ever spend it.
CUT_ORDER = ('swap', 'second_rewrite', 'rewrite', 'opening_retry', 'fable_openings', 'pitch_retry', 'plan_high',
             'voice_fix', 'review_full', 'review', 'opening_judge')
# Never cut by the guard: gate 1, the pitch judge (it picks the story).
NEVER_CUT = ('pitch_judge',)
# Steps still ahead that are reserved when a less protected step is decided (contingent retries are not reserved).
PLANNED = {'fable_openings': 1.0, 'plan_high': 1.0, 'review_full': 1.0, 'rewrite': 0.7, 'review': 1.0,
           'opening_judge': 1.0}
# Kept free under the hard cap for estimate error (a judge that thinks longer than its typical turn).
SAFETY_USD = 0.04
REVIEW_FULL_SHARE = 0.35  # extra cost of a full review over a 3-chapter one, as a share of the review call
# Judge call sizes on Fable (output includes thinking), from the first real run (2026-12-21): the pitch judge read a
# 9.2k-token cached prefix (rules, rubrics, a case file of up to 12k characters, ~2.5 characters a token) and wrote
# 4.3k tokens ($0.20); a first call writes that prefix at the TTL's price ($0.34 in all). A compare call adds ~3k of
# candidates; the review adds the script (155 wpm x ~1.35 tokens a word) and writes per-chapter rows.
PREFIX_TOKENS = 9200
PREFIX_CHARS_PER_TOKEN = 2.5
COMPARE_TOKENS = (3000, 4300)
REVIEW_TOKENS = (1500, 5000)
SCRIPT_TOKENS_PER_MINUTE = 210
# Answers that run longer than their typical size make every call still ahead dearer too (Guard.drift): the prior keeps one
# long answer from cutting the judge gates, the limit keeps one odd run from stopping everything optional.
DRIFT_PRIOR_TOKENS = 5000
DRIFT_LIMIT = 1.5
# Calls every video makes (counted from the engine's finished calls). The package (title candidates) and the fact check
# are not optional either: a guard that did not keep their room let the review and rewrites spend it, and the fact
# check of a true story was then refused at the hard cap without a word (review of the rehearsal).
FLOW_STEPS = ('pitch', 'plan', 'opening', 'chapter', 'wrapup', 'package', 'factcheck')
WRITING_STEPS = ('plan', 'opening', 'chapter', 'wrapup')
# While the script is still being written, one chapter's price is kept for a retry (a chapter sent back once).
RETRY_RESERVE_CHAPTERS = 1
DEFAULT_LABEL = 'Claude request'  # ClaudeEngine.ask_json's label when a caller names none: not one chapter's name
ONE_TIME = frozenset(('fable_openings', 'plan_high', 'review_full', 'review', 'opening_judge'))
PLAN_EFFORT = 'medium'  # longform.write_plan's own effort: the plan's effort when 'plan_high' is refused
OPENINGS = 2            # opening candidates written for gate 2 (autopilot._judged_opening)
_label_counter = itertools.count(1)


class Guard:
    """Decides, before each optional step, whether it fits under the hard cap with everything still needed.

    needed = spent so far (+ the 1-hour cache-write difference the engine books too low)
           + mandatory writing still ahead (pitch, plan, the openings, body, wrap-up, package, fact check; counted
             from the engine's finished calls; the chapter batch at its cached price, see _cached)
           + judge calls still ahead that are never cut or already allowed
           + steps still ahead that are more protected than this one + this step.
    """

    def __init__(self, engine, *, minutes: int = 15, fast: bool | None = None, hard: float | None = None):
        self.engine, self.minutes = engine, minutes
        self.fast = fast_mode() if fast is None else fast
        budget = getattr(engine, 'budget', None)
        self.hard = hard if hard is not None else (budget.hard if budget is not None else claude_ai.run_caps()[1])
        self.cut: list[str] = []
        self.forced: list[str] = []
        self.allowed: set[str] = set()
        self.gates_done: set[str] = set()
        self.underbooked = 0.0
        self.prefix_tokens = PREFIX_TOKENS  # Judge sets it from its real prefix
        self.rewrites_promised = 0  # rewrites allowed so far (rewrites_allowed)
        self.promise_mark: int | None = None  # writing calls made when the first rewrite was promised
        self.ab_done = 0            # A/B checks made so far (Judge.ab)
        self.retries_refused: list[str] = []  # writing retries the hard cap had no room for (may_retry)
        self.retries_open: dict[str, int] = {}  # retries allowed and not booked yet, by step (_open_retries)
        self.repeats_seen: dict[str, int] = {}
        # The script repair (youtuber/repair.py): its room is kept from the start, like the fact check's, once the caller says
        # this video may need it (expect_repair), until it was made or is not needed (settle_repair).
        self.repair_open = False
        self.since = 0  # the engine's calls before this one belong to an earlier script (a switched topic)
        self.openings_k: int | None = None    # openings to write, once opening_count() decided gate 2
        self._deciding_cache = False
        self.cache_marked = False  # a judge call was sent with the cache mark (Judge._call)
        self.lock = threading.RLock()
        if self.fast:
            self.forced += ['swap', 'second_rewrite', 'rewrite']
        elif minutes >= 20:
            self.forced.append('swap')  # PLAN 5.1: at 20 minutes the swaps are cut from the start

    # --- prices -----------------------------------------------------------------------------------------------------
    def _route(self, step: str) -> tuple[str, str]:
        routes = getattr(self.engine, 'routes', None) or claude_ai.ROUTES
        model, effort = routes.get(step, (None, 'medium'))
        return model or getattr(self.engine, 'model', claude_ai.MODEL), effort or 'medium'

    def price(self, step: str, model: str | None = None, effort: str | None = None) -> float:
        routed_model, routed_effort = self._route(step)
        return claude_ai.projected_cost(step, model or routed_model, effort or routed_effort) * self.drift()

    def drift(self) -> float:
        """How much longer this video's writing answers run than their typical size (1.0 to DRIFT_LIMIT), from its own
        finished calls. With the typical prices alone a run of 20% longer answers spent the fact check's room on the
        whole-script review and ended above the cap."""
        wrote = expected = DRIFT_PRIOR_TOKENS
        for call in list(getattr(self.engine, 'calls', []) or []):
            if call.get('step') in FLOW_STEPS and call.get('output_tokens'):
                wrote += call['output_tokens']
                expected += claude_ai.expected_output(call['step'], call.get('requested_model') or call.get('model') or '',
                                                      call.get('effort'))
        return min(DRIFT_LIMIT, max(1.0, wrote / expected))

    def _judge_records(self) -> list[dict]:
        return [c for c in list(getattr(self.engine, 'calls', []) or [])
                if c.get('step') == STEP and c.get('stop_reason') != 'lost']

    def judge_cost(self, kind: str = 'compare', share: float | None = None) -> float:
        """Expected dollars of one judge call, cache-aware: the first call of a video writes the prefix at the TTL's
        price (or pays the plain price when no later judge call is expected: cache_pays), later ones read it at
        Fable's 0.025x (or pay full price if the engine's records show no caching at all). 'review' reads the whole
        script and writes per-chapter rows, so it is larger. share prices the prefix at that share instead."""
        price_in, price_out = claude_ai.model_price(JUDGE_MODEL)
        records = self._judge_records()
        if share is not None:
            pass
        elif any(c.get('cache_read_input_tokens') or c.get('cache_creation_input_tokens') for c in records):
            share = claude_ai.CACHE_READ_SHARE.get(JUDGE_MODEL, .1)
        elif records and self.cache_marked:
            share = 1.0  # sent with the mark, and nothing was cached: the engine does not cache
        else:
            share = TTL_WRITE_SHARE.get(CACHE_TTL, 1.25) if self.cache_pays() else 1.0
        if kind == 'review':
            tokens_in = REVIEW_TOKENS[0] + SCRIPT_TOKENS_PER_MINUTE * self.minutes
            tokens_out = REVIEW_TOKENS[1]
        else:
            tokens_in, tokens_out = COMPARE_TOKENS
        return (self.prefix_tokens * price_in * share + tokens_in * price_in
                + tokens_out * self.drift() * price_out) / 1e6

    def cache_pays(self) -> bool:
        """Should the next judge call carry the cache mark on the judge prefix? Always once the prefix is in the cache;
        before that only when another judge call can follow it under the hard cap (a judge gate still planned or
        allowed, on the cheapest path: one opening unless gate 2 runs). Written and never read, the 1-hour cache
        costs 2x the prefix's price for nothing: $0.07 a video when gate 1 is the only judge call that fits."""
        with self.lock:
            records = self._judge_records()
            if self.cache_marked or any(c.get('cache_read_input_tokens') or c.get('cache_creation_input_tokens')
                                        for c in records):
                return True  # the prefix is (or was sent to be) in the cache: a mark now only reads it
            if self._deciding_cache:
                return True  # asked again while deciding: price the write (the safe side)
            self._deciding_cache = True
            try:
                read = claude_ai.CACHE_READ_SHARE.get(JUDGE_MODEL, .1)
                spare = 0.0  # the second opening, reserved only while gate 2 may still want it
                if self.openings_k is None and not self._finished()['opening']:
                    spare = (OPENINGS - 1) * self._mandatory_price('opening')
                follow = []
                if self._planned('review') or ('review' in self.allowed and 'review' not in self.gates_done):
                    follow.append(self.judge_cost('review', share=read))
                if self._planned('opening_judge'):
                    follow.append(self.judge_cost(share=read) + spare)
                if not follow:
                    return False
                # Without the script repair's room: a clean script needs none, and the review then reads this prefix.
                pending = self.spent() + self.mandatory_left(retry_reserve=False, skip='repair') - spare + self.promised()
                return pending + min(follow) + SAFETY_USD <= self.hard
            finally:
                self._deciding_cache = False

    def _effort_guarded(self) -> bool:
        """The engine asks this guard before giving the plan its higher effort (engine.upgrade, set by Judge)."""
        return getattr(getattr(self.engine, 'upgrade', None), '__self__', None) is self

    def plan_price(self) -> float:
        """The plan at the effort it will really run at: the route table's while 'plan_high' is allowed (or the engine
        does not ask this guard), the caller's PLAN_EFFORT otherwise (the upgrade is reserved as a planned step)."""
        if not self._effort_guarded() or 'plan_high' in self.allowed:
            return self.price('plan')
        return min(self.price('plan'), self.price('plan', effort=PLAN_EFFORT))

    def opening_cost(self) -> float:
        """One opening at the Opus price until 'fable_openings' is allowed; the Fable surcharge is reserved separately
        (as a planned step) until then, so it is never counted twice. Opus writes it at the route table's effort
        (the router keeps the table's effort when the writer is named), not at medium: pricing it at medium left
        about $0.10 of two openings unreserved."""
        model, _ = self._route('opening')
        if model == claude_ai.MODEL or 'fable_openings' in self.allowed:
            return self.price('opening')
        return self.price('opening', claude_ai.MODEL)

    def _openings(self) -> int:
        """Openings the video writes: OPENINGS (what autopilot writes for gate 2) until opening_count() decided."""
        return self.openings_k if self.openings_k is not None else OPENINGS

    def cost(self, item: str) -> float:
        judge = self.judge_cost()
        rewrite = self.price('chapter') + judge
        if item == 'voice_fix':
            return self.price('voice_fix')
        if item == 'swap':
            return judge
        if item in ('rewrite', 'second_rewrite'):
            return rewrite
        if item == 'opening_retry':
            return self.opening_cost() + judge
        if item == 'fable_openings':
            model, _ = self._route('opening')
            if model == claude_ai.MODEL:
                return 0.0
            return self._openings() * max(0.0, self.price('opening') - self.price('opening', claude_ai.MODEL))
        if item == 'pitch_retry':
            return self.price('pitch') + judge
        if item == 'plan_high':
            if not self._effort_guarded():
                return 0.0
            return max(0.0, self.price('plan') - self.price('plan', effort=PLAN_EFFORT))
        if item == 'opening_judge':
            return judge  # its second opening is in the mandatory openings until opening_count() drops it
        if item == 'review_full':
            return self.judge_cost('review') * REVIEW_FULL_SHARE
        if item == 'review':
            return self.judge_cost('review')
        raise ValueError(f'Unknown optional judge step {item!r}; use one of {", ".join(CUT_ORDER)}.')

    # --- what is still ahead ----------------------------------------------------------------------------------------
    def _finished(self) -> dict:
        """{step: calls made} for FLOW_STEPS. A retry or a rewrite is not one more chapter: a call whose label was
        already counted (the same chapter asked again) or that is a rewrite is left out, so the work still ahead
        is never under-counted after a retry. The two opening candidates share one label, so they are counted by
        call."""
        counts = dict.fromkeys(FLOW_STEPS, 0)
        seen = set()
        for call in list(getattr(self.engine, 'calls', []) or [])[self.since:]:
            step = call.get('step')
            if step not in counts or call.get('stop_reason') == 'lost':  # A lost answer is asked for again: not done.
                continue
            label = str(call.get('label') or '')
            if 'rewrite' in label.lower():
                continue
            if label and label != DEFAULT_LABEL and step != 'opening':
                if (step, label) in seen:
                    continue
                seen.add((step, label))
            counts[step] += 1
        return counts

    def _open_retries(self) -> float:
        """Dollars of the retries already allowed that have not been booked yet. The chapters are written in parallel:
        without this, chapters that finish together were each given the same last room, and the fact check was then
        refused at the hard cap (simulated at 10, 15 and 20 minutes). A repeated or rewritten label books one."""
        labels, repeats, openings = set(), {}, 0
        for call in list(getattr(self.engine, 'calls', []) or [])[self.since:]:
            step, label = call.get('step'), str(call.get('label') or '')
            if call.get('stop_reason') == 'lost':
                continue
            if 'rewrite' in label.lower():
                repeats[step] = repeats.get(step, 0) + 1
            elif step == 'opening':  # the candidates share one label: the calls beyond them are retries
                openings += 1
                if openings > self._openings():
                    repeats[step] = repeats.get(step, 0) + 1
            elif label and label != DEFAULT_LABEL:
                if (step, label) in labels:
                    repeats[step] = repeats.get(step, 0) + 1
                labels.add((step, label))
        total = 0.0
        for step, count in list(self.retries_open.items()):
            count = max(0, count - max(0, repeats.get(step, 0) - self.repeats_seen.get(step, 0)))
            self.retries_open[step] = count
            total += count * self._retry_cost(step)
        self.repeats_seen = repeats
        return total

    def _retry_cost(self, step: str) -> float:
        return (self.opening_cost() if step == 'opening' else self.plan_price() if step == 'plan' else self.price(step))

    def _writing_calls(self) -> int:
        """Every chapter-sized call so far (openings, chapters, wrap-up, retries and rewrites alike)."""
        return sum(1 for call in list(getattr(self.engine, 'calls', []) or [])
                   if call.get('step') in ('opening', 'chapter', 'wrapup'))

    def _body(self) -> int:
        return BODY_CHAPTERS.get(self.minutes) or BODY_CHAPTERS[min(BODY_CHAPTERS,
                                                                    key=lambda m: abs(m - self.minutes))]

    def _cached(self) -> bool:
        """The chapter batch is priced as cached (claude_ai.CACHED_STEPS: one prefix write, the other calls read
        it) while the engine caches and its records do not show otherwise: two finished chapter-sized calls with no
        cache read or write at all mean it did not work, and the rest is priced in full again."""
        if not getattr(self.engine, 'prefix_cache', False):
            return False
        calls = [c for c in list(getattr(self.engine, 'calls', []) or []) if c.get('step') in claude_ai.CACHED_STEPS]
        return len(calls) < 2 or any(c.get('cache_read_input_tokens') or c.get('cache_creation_input_tokens')
                                     for c in calls)

    def _writer(self, step: str) -> str:
        if step == 'opening':
            model, _ = self._route('opening')
            return model if model == claude_ai.MODEL or 'fable_openings' in self.allowed else claude_ai.MODEL
        return self._route(step)[0]

    def _mandatory_price(self, step: str) -> float:
        """One mandatory call's price. The package is reserved at the Opus price: its Fable model is an upgrade the
        router gives it only when everything still ahead fits (ahead, claude_ai.GUARDED_EXEMPT). The plan is priced
        at the effort it will run at (plan_price). A chapter-sized call reads the batch's cached prefix."""
        if step == 'plan':
            return self.plan_price()
        if step == 'package':
            return self.price('package', claude_ai.MODEL, 'medium')
        price = self.opening_cost() if step == 'opening' else self.price(step)
        if step in claude_ai.CACHED_STEPS and self._cached():
            price -= claude_ai.cache_read_saving(step, self._writer(step))
        return price

    def mandatory_left(self, *, retry_reserve: bool = True, skip: str | None = None) -> float:
        """Dollars still needed for the calls every video makes (FLOW_STEPS), the never-cut judges and the judge gates
        already allowed; while the script is being written, plus room for one chapter retry (retry_reserve). skip
        leaves out one call of that step (the request being decided)."""
        expected = {'pitch': 1, 'plan': 1, 'opening': self._openings(), 'chapter': self._body(), 'wrapup': 1,
                    'package': 1, 'factcheck': 1}
        done = self._finished()
        left = 0.0
        for step, count in expected.items():
            missing = max(0, count - done[step] - (step == skip))
            if missing:
                left += missing * self._mandatory_price(step)
        if self._cached() and not any(done.get(step) for step in claude_ai.CACHED_STEPS):
            # The one call of each writer that writes the shared prefix instead of reading it.
            left += sum(claude_ai.cache_write_premium('chapter', model)
                        for model in {self._writer('opening'), self._writer('chapter')})
        if retry_reserve and any(done[step] < expected[step] for step in WRITING_STEPS):
            left += RETRY_RESERVE_CHAPTERS * self.price('chapter')
        gates = [gate for gate in NEVER_CUT if gate not in self.gates_done]
        if 'opening_judge' in self.allowed and 'opening_judge' not in self.gates_done:
            gates.append('opening_judge')
        left += sum(self.judge_cost() for _ in gates)
        if self.repair_open and skip != 'repair':
            left += self.repair_reserve()
        return left

    # --- the script repair ------------------------------------------------------------------------------------------
    def expect_repair(self) -> None:
        """Keep the room of one script repair from now on (only a video whose script is repaired asks for it)."""
        with self.lock:
            self.repair_open = True

    def settle_repair(self) -> None:
        """The repair was made, or nothing needs it: its room goes back to the steps still ahead."""
        with self.lock:
            self.repair_open = False

    def _repair_worst(self, effort: str) -> float:
        return claude_ai.worst_cost('repair', self._route('repair')[0], claude_ai.REPAIR_TOKENS[effort])

    def repair_reserve(self) -> float:
        """The least a repair can need: its low-effort request at its worst."""
        return self._repair_worst('low')

    def repair_effort(self) -> str | None:
        """The effort the script repair may run at now, or None when it does not fit. It is priced at its worst case (every
        token it may write), with the package and the fact check kept whole: when both do not fit, the fact check wins."""
        with self.lock:
            rest = (self.spent() + self.mandatory_left(retry_reserve=False, skip='repair') + self.promised()
                    + self._open_retries() + SAFETY_USD)
            for effort in ('medium', 'low'):
                if rest + self._repair_worst(effort) <= self.hard:
                    return effort
            self.retries_refused.append('repair')
            return None

    def ahead(self, step: str) -> float:
        """Dollars still needed after one request of step: the mandatory calls and judges left (this one left out),
        every rewrite already promised and the judge gates still planned (gates 2 and 3 outrank a Fable package or
        Fable openings). The engine asks it before keeping a guarded step's Fable model (claude_ai.GUARDED_EXEMPT),
        so the Fable package never takes the fact check's or a judge gate's room."""
        with self.lock:
            gates = sum(PLANNED[other] * self.cost(other) for other in ('review_full', 'review', 'opening_judge')
                        if self._planned(other))
            return (self.mandatory_left(retry_reserve=False, skip=step) + self.promised() + self._open_retries() + gates
                    + SAFETY_USD)

    def may_retry_repairable(self, step: str) -> bool:
        """may_retry for a fault the script repair fixes too, for less: the repair's room is not used for it."""
        return self.may_retry(step, keep_repair=True)

    def may_retry(self, step: str, *, keep_repair: bool = False) -> bool:
        """True if one more request of a writing step (a retry of the plan, a pitch, a chapter or an opening, or a
        rewrite) fits under the hard cap with everything still mandatory and every rewrite already promised. A
        refused retry costs nothing: the caller keeps the answer it has (longform.may_retry), so the run never
        dies at the cap with the video half written. The script repair's room may be used, unless keep_repair: a payoff line
        that is missing or a wrong length has only this chance, and without the repair the free ones still run."""
        with self.lock:
            needed = (self.spent() + self.mandatory_left(retry_reserve=False, skip=None if keep_repair else 'repair')
                      + self.promised() + self._open_retries() + self._retry_cost(step) + SAFETY_USD)
            if needed <= self.hard:
                self.retries_open[step] = self.retries_open.get(step, 0) + 1
                return True
            self.retries_refused.append(step)
            return False

    def package_fits(self) -> bool:
        """May the title candidates still be written? Not when they would take the fact check's room: the plan has a
        title already, but nothing replaces the fact check."""
        with self.lock:
            return (self.spent() + self._mandatory_price('package') + self._mandatory_price('factcheck')
                    <= self.hard)

    def restart_cost(self) -> float:
        """Dollars of one whole script from its first request at its cheapest: a pitch and gate 1 (its prefix in full:
        another case file is another prefix), the plan at PLAN_EFFORT, one opening, the body, the wrap-up, the package and the
        fact check, plus room for one chapter that must be asked again."""
        steps = {'pitch': 1, 'opening': 1, 'chapter': self._body(), 'wrapup': 1, 'package': 1, 'factcheck': 1}
        cost = sum(count * self._mandatory_price(step) for step, count in steps.items())
        cost += min(self.price('plan'), self.price('plan', effort=PLAN_EFFORT)) + self.judge_cost(share=1.0)
        if self._cached():
            cost += sum(claude_ai.cache_write_premium('chapter', model)
                        for model in {self._writer('opening'), self._writer('chapter')})
        return cost

    def can_restart(self) -> bool:
        """May the video change its topic and write a second script from the start (autopilot.SwitchTopic)? Only when
        the whole of it still fits under the hard cap: a switch at 15 or 20 minutes spent the cap with the script
        half written, and the video was lost."""
        with self.lock:
            return self.spent() + self.restart_cost() + SAFETY_USD <= self.hard

    def _planned(self, other: str) -> bool:
        """A planned optional step that has not happened, been decided, or been cut yet."""
        if other in self.cut or other in self.forced or (other in ONE_TIME and other in self.allowed):
            return False
        if other == 'fable_openings':
            return not self._finished()['opening']
        if other == 'plan_high':
            return self._effort_guarded() and not self._finished()['plan']
        if other == 'opening_judge':
            return 'opening_judge' not in self.gates_done
        if other in ('review', 'review_full'):
            return 'review' not in self.gates_done
        if other == 'rewrite':
            return 'rewrites' not in self.gates_done
        return False

    def _ahead(self, item: str) -> float:
        """Planned steps still ahead that are more protected than item (they must keep their room)."""
        position = CUT_ORDER.index(item)
        return sum(weight * self.cost(other) for other, weight in PLANNED.items()
                   if CUT_ORDER.index(other) > position and self._planned(other))

    def spent(self) -> float:
        budget = getattr(self.engine, 'budget', None)
        spent = budget.spent if budget is not None else sum(c.get('cost_usd', 0.0) for c in
                                                            getattr(self.engine, 'calls', []) or [])
        return spent + self.underbooked

    def promised(self) -> float:
        """Rewrites already allowed whose Opus rewrite or Fable A/B has not been paid yet. A rewrite counts as
        written once a chapter-sized call was made after the first promise."""
        if not self.rewrites_promised:
            return 0.0
        mark = self.promise_mark if self.promise_mark is not None else self._writing_calls()
        written = max(0, self._writing_calls() - mark)
        return (max(0, self.rewrites_promised - written) * self.price('chapter')
                + max(0, self.rewrites_promised - self.ab_done) * self.judge_cost())

    def needed(self, item: str) -> float:
        return (self.spent() + self.mandatory_left() + self.promised() + self._open_retries() + self._ahead(item)
                + self.cost(item) + SAFETY_USD)

    # --- the decision -----------------------------------------------------------------------------------------------
    def allow(self, item: str) -> bool:
        """True if the optional step item may run now (see needed). A refused step is logged in cut. A one-time step
        (Fable openings, the plan's higher effort, gate 2, the full review, the review) stays decided either way; a
        repeating one (a swap) is asked again next time, when real costs may have left more room."""
        if item not in CUT_ORDER:
            raise ValueError(f'Unknown optional judge step {item!r}; use one of {", ".join(CUT_ORDER)}.')
        with self.lock:
            if item in self.forced or (item in ONE_TIME and item in self.cut):
                return False
            if item in ONE_TIME and item in self.allowed:
                return True  # already decided, and its room kept since (mandatory_left)
            if self.needed(item) <= self.hard:
                self.allowed.add(item)
                return True
            if item not in self.cut:
                self.cut.append(item)
            return False

    def upgrade(self, step: str) -> bool:
        """claude_ai.ClaudeEngine.upgrade: may step keep its route table's higher effort (claude_ai.GUARDED_EFFORT)?
        The plan's is the 'plan_high' step; the repair's caller already chose with repair_effort."""
        return step != 'repair' and (step != 'plan' or self.allow('plan_high'))

    def opening_writer(self) -> str | None:
        """None: write the openings as the route table says (Fable). Opus's id once 'fable_openings' is cut; pass it
        as ask_json(model=...) for every opening, so they stay same-writer."""
        model, _ = self._route('opening')
        if model == claude_ai.MODEL:
            return None
        return None if self.allow('fable_openings') else claude_ai.MODEL

    def opening_count(self) -> int:
        """How many openings to write: OPENINGS for gate 2 when the opening judge fits (it is then allowed and its
        room kept), else 1 (no judge to choose between them, so a second one would be money for nothing). Ask it
        before writing the openings; a caller that writes OPENINGS anyway is still priced for them."""
        with self.lock:
            self.openings_k = OPENINGS if self.allow('opening_judge') else 1
            return self.openings_k

    def snapshot(self) -> dict:
        with self.lock:
            return {'hard_cap_usd': self.hard, 'spent_usd': round(self.spent(), 4),
                    'underbooked_usd': round(self.underbooked, 4), 'cut': list(self.cut),
                    'retries_refused': list(self.retries_refused),
                    'forced': list(self.forced), 'fast': self.fast, 'minutes': self.minutes,
                    'prefix_cache': self._cached(), 'openings': self._openings()}


# ----- the judge --------------------------------------------------------------------------------------------------

class _Unusable(Exception):
    def __init__(self, status: str, message: str, served: str | None = None, cost: float = 0.0):
        super().__init__(message)
        self.status, self.served, self.cost = status, served, cost


class Judge:
    """One video's judge: one cached prefix, one budget guard, every gate's result kept for run.json."""

    def __init__(self, engine, genre: str = 'fear', context: dict | None = None, *, minutes: int = 15,
                 rng: random.Random | None = None, guard: Guard | None = None, wpm: int = DEFAULT_WPM):
        if genre not in GENRES:
            raise ValueError(f'Judge genre must be one of {GENRES}, not {genre!r}.')
        self.engine, self.genre, self.minutes, self.wpm = engine, genre, minutes, wpm
        self.context = dict(context or {})
        self.rng = rng or random.Random()
        self.guard = guard or Guard(engine, minutes=minutes)
        self.prefix = system_blocks(genre, self.context)  # built once: every call sends these exact bytes
        self.guard.prefix_tokens = max(PREFIX_TOKENS // 2, int(len(self.prefix[0]['text']) / PREFIX_CHARS_PER_TOKEN))
        owner = getattr(getattr(engine, 'upgrade', None), '__self__', None)
        if isinstance(owner, Guard) and owner is not self.guard:
            # A second script on the same engine (the topic was switched): the first one's calls are paid, not done.
            self.guard.since = len(getattr(engine, 'calls', None) or [])
        if hasattr(engine, 'upgrade') and (engine.upgrade is None or isinstance(owner, Guard)):
            engine.upgrade = self.guard.upgrade  # the plan's higher effort is the guard's 'plan_high' step
        self.results: list[dict] = []
        self.lock = threading.Lock()

    # --- public gates -----------------------------------------------------------------------------------------------
    def pitches(self, candidates, *, retry: bool = False) -> Verdict:
        """Gate 1: pick 1 of the pitches (3, or 3 new + the previous best on the retry). Never cut by the guard."""
        verdict = self.compare('pitch', candidates, gate='pitch_judge')
        if retry:
            verdict.notes.append('retry')
        return verdict

    def openings(self, candidates, plan: dict | None = None, *, retry: bool = False) -> Verdict:
        """Gate 2: pick 1 of the openings (same writer). The guard's most protected optional step ('opening_judge',
        best decided before the openings are written: Guard.opening_count); cut, the code tie-break picks."""
        if not self.guard.allow('opening_judge'):
            verdict = Verdict('opening', self.genre, rubric(self.genre, 'opening').version)
            return self._fallback(verdict, list(candidates), _Unusable(
                'cut', 'opening judge cut: the package and the fact check keep their room under the hard cap'),
                'opening_judge')
        brief = plan_brief(plan)
        extra = f'PLAN OF THE VIDEO (for the honesty and spoiler gates)\n{brief}' if brief else ''
        verdict = self.compare('opening', candidates, extra=extra, gate='opening_judge')
        if retry:
            verdict.notes.append('retry')
        return verdict

    def allow(self, item: str) -> bool:
        """Ask the guard before an optional step: 'pitch_retry', 'opening_retry' (and the others in CUT_ORDER)."""
        return self.guard.allow(item)

    def opening_writer(self) -> str | None:
        return self.guard.opening_writer()

    def rewrites_allowed(self, weak) -> list:
        """The weak chapters (from Review.weak) that may be rewritten: each needs room for the Opus rewrite and its
        Fable A/B (both paid before the next one is allowed); the second one goes before the first (PLAN 5.2)."""
        with self.guard.lock:
            self.guard.gates_done.add('rewrites')  # decided now: no longer reserved as a planned step
        keep = []
        for number, index in enumerate(list(weak)[:MAX_REWRITES]):
            if not self.guard.allow('rewrite' if number == 0 else 'second_rewrite'):
                break  # no room for this one: none after it either
            keep.append(index)
            with self.guard.lock:
                if self.guard.promise_mark is None:
                    self.guard.promise_mark = self.guard._writing_calls()
                self.guard.rewrites_promised += 1  # reserved until its rewrite and A/B are paid
        return keep

    def ab(self, old, new, *, number: int | None = None, plan: dict | None = None, before: str = '',
           after: str = '') -> ABResult:
        """Keep a rewrite only if Fable prefers it to the old chapter (same writer; a tie keeps the old one)."""
        lines = []
        if number is not None:
            lines.append(f'Both are chapter {number} of the script.')
        brief = plan_brief(plan)
        if brief:
            lines.append(f'PLAN OF THE VIDEO\n{brief}')
        if before:
            lines.append(f'END OF THE CHAPTER BEFORE\n{scrub(before)[-600:]}')
        if after:
            lines.append(f'START OF THE CHAPTER AFTER\n{scrub(after)[:600]}')
        try:
            verdict = self.compare('chapter', [old, new], extra='\n\n'.join(lines), gate='ab')
        finally:
            with self.guard.lock:
                self.guard.ab_done += 1  # its reservation is released, paid or not
        keep = verdict.status == 'pick' and verdict.best == 1 and not verdict.tie and verdict.decided_by == 'judge'
        return ABResult(keep, verdict)

    def review(self, plan: dict | None, chapters, *, notes=(), titles=(), weakest_first=None,
               only=None) -> Review:
        """Gate 3: the whole script in one call. notes are code findings to verify (history.repeats_within pairs,
        fearcheck flags); titles are the title options for the final pick. weakest_first is the caller's local ranking
        of chapter indexes, used when the guard shrinks the review to REVIEW_SHRINK chapters."""
        script_r, chapter_r = rubric(self.genre, 'script'), rubric(self.genre, 'chapter')
        result = Review(self.genre, script_r.version, chapter_r.version)
        chapters = list(chapters)
        if only is None:
            only = list(range(len(chapters)))
            if weakest_first and not self.guard.allow('review_full'):
                only = sorted(i for i in list(weakest_first)[:REVIEW_SHRINK] if 0 <= i < len(chapters))
                result.notes.append('review shrunk to the weakest chapters (budget)')
        result.judged = sorted(set(only))
        if not self.guard.allow('review'):
            result.status = 'cut'
            result.notes.append('review cut: over the hard cap')
            self._mark('review')
            self._keep('review', result.to_dict())
            return result
        title_list = [scrub(t) for t in titles if str(t).strip()]
        title_order = list(range(len(title_list)))
        self.rng.shuffle(title_order)
        prompt = self._review_prompt(plan, chapters, result.judged, notes, title_list, title_order,
                                     script_r, chapter_r)
        try:
            data, served, cost = self._call('review', prompt)
        except _Unusable as unusable:
            result.status = unusable.status
            result.judge_substituted = unusable.status in ('substituted', 'declined')
            result.served = [unusable.served] if unusable.served else []
            result.cost_usd = round(unusable.cost, 6)
            result.calls = 1 if unusable.status not in ('cut',) else 0
            result.notes.append(str(unusable))
            self._mark('review')
            self._keep('review', result.to_dict())
            return result
        result.served, result.cost_usd, result.calls, result.status = [served], round(cost, 6), 1, 'ok'
        entries = [c for c in data.get('candidates') or [] if isinstance(c, dict)]
        if entries:
            parsed = parse_scores(entries[0], script_r)
            result.script = average([parsed], script_r)
            result.gates_failed = [k for k, ok in result.script['gates'].items() if not ok]
        rows = {}
        for row in data.get('chapters') or []:
            if not isinstance(row, dict):
                continue
            index = _int(row.get('chapter')) - 1
            if index not in result.judged or index in rows:
                continue
            parsed = parse_scores(row, chapter_r)
            rows[index] = {'index': index, 'number': index + 1, 'criteria': parsed['criteria'],
                           'total': total(parsed['criteria'], chapter_r),
                           'problem': scrub(row.get('problem'))[:500], 'fix': _clip_words(scrub(row.get('fix')), 60)}
        result.chapters = [rows[i] for i in sorted(rows)]
        weak = []
        for number in data.get('rewrite') or []:
            index = _int(number) - 1
            if index in result.judged and index not in weak:
                weak.append(index)
        result.weak = weak[:MAX_REWRITES]
        result.issues = [{'kind': i.get('kind') if i.get('kind') in ISSUE_KINDS else 'other',
                          'chapter': _int(i.get('chapter')), 'quote': scrub(i.get('quote'))[:400],
                          'note': scrub(i.get('note'))[:400]}
                         for i in data.get('issues') or [] if isinstance(i, dict)]
        result.chill_beats = [{'chapter': _int(b.get('chapter')), 'quote': scrub(b.get('quote'))[:300],
                               'lands': bool(b.get('lands'))}
                              for b in data.get('chill_beats') or [] if isinstance(b, dict)]
        pick = str(data.get('title') or '').strip().upper()
        labels = {f'T{n + 1}': title_list[i] for n, i in enumerate(title_order)}
        result.title = labels.get(pick)
        result.note = scrub(data.get('note'))[:600]
        self._mark('review')
        self._keep('review', result.to_dict())
        return result

    # --- the comparison ---------------------------------------------------------------------------------------------
    def compare(self, stage: str, candidates, *, extra: str = '', gate: str = '') -> Verdict:
        """Judge candidates (all from one writer) for stage 'pitch', 'opening' or 'chapter'."""
        r = rubric(self.genre, stage)
        candidates = list(candidates)
        if not candidates:
            raise ValueError('Judge needs at least one candidate.')
        check_same_writer(candidates)
        verdict = Verdict(stage, self.genre, r.version)
        n = len(candidates)
        order = list(range(n))
        self.rng.shuffle(order)
        if n >= 3 and order == list(range(n)):
            order = order[1:] + order[:1]
        verdict.order = list(order)
        runs, served_models = [], []
        try:
            first = self._judge_once(stage, candidates, order, r, extra)
        except _Unusable as unusable:
            return self._fallback(verdict, candidates, unusable, gate)
        runs.append(first)
        served_models.append(first['served'])
        verdict.cost_usd += first['cost']
        verdict.calls = 1
        top = _ranked(first['scores'])
        need_swap = n >= 2 and len(top) >= 2 and (
            top[0][1]['total'] - top[1][1]['total'] < SWAP_MARGIN or not all(top[0][1]['gates'].values()))
        if need_swap:
            if self.guard.allow('swap'):
                try:
                    second = self._judge_once(stage, candidates, list(reversed(order)), r, extra)
                    runs.append(second)
                    served_models.append(second['served'])
                    verdict.cost_usd += second['cost']
                    verdict.swapped = True
                except _Unusable as unusable:
                    verdict.notes.append(f'order swap discarded: {unusable}')
                    verdict.cost_usd += unusable.cost
                    if unusable.served:
                        served_models.append(unusable.served)
                finally:
                    verdict.calls += 1
            else:
                verdict.notes.append('order swap cut (budget, 20-minute video or JUDGE_FAST)')
        verdict.served = served_models
        verdict.cost_usd = round(verdict.cost_usd, 6)
        self._decide(verdict, candidates, runs, r)
        verdict.cuts = list(self.guard.cut) + [c for c in self.guard.forced if c not in self.guard.cut]
        self._mark(gate)
        self._keep(gate or stage, verdict.to_dict())
        return verdict

    def _decide(self, verdict: Verdict, candidates, runs: list[dict], r: Rubric) -> None:
        n = len(candidates)
        scores = []
        for i in range(n):
            usable = [run['scores'][i] for run in runs if run['scores'][i] is not None]
            scores.append(average(usable, r) if usable else None)
        verdict.scores = scores
        eligible = [i for i in range(n) if scores[i] and all(scores[i]['gates'].values())]
        ranked = sorted(eligible, key=lambda i: (-scores[i]['total'], i))
        if not ranked:
            verdict.status, verdict.best, verdict.passed = 'below_bar', None, False
            verdict.reasons = ['every candidate failed a gate or was not scored']
            verdict.lacks = _lacks(runs, scores, None)
            return
        best = ranked[0]
        if len(ranked) >= 2:
            gap = scores[ranked[0]]['total'] - scores[ranked[1]]['total']
            verdict.margin = round(gap, 2)
            if verdict.swapped:
                winners = [_call_winner(run, eligible) for run in runs]
                flipped = len(set(winners)) > 1
                verdict.tie = (flipped and gap < TIE_GAP) or gap == 0
            else:
                verdict.tie = gap < TIE_GAP
            if verdict.tie:
                pair = ranked[:2]
                passing = [i for i in pair if passes_bar(scores[i], r)[0]]
                if len(passing) == 1:
                    best = passing[0]
                else:
                    best = tie_break(candidates, pair)
                verdict.decided_by = 'tie_break'
        verdict.best = best
        verdict.passed, verdict.reasons = passes_bar(scores[best], r)
        verdict.status = 'pick' if verdict.passed else 'below_bar'
        verdict.lacks = _lacks(runs, scores, best)

    def _fallback(self, verdict: Verdict, candidates, unusable: _Unusable, gate: str) -> Verdict:
        """Fable's judgement is unusable: never compare anything with the bar; pick by the code tie-break."""
        verdict.status = unusable.status
        verdict.judge_substituted = unusable.status in ('substituted', 'declined')
        verdict.served = [unusable.served] if unusable.served else []
        verdict.calls = 0 if unusable.status == 'cut' else 1
        verdict.cost_usd = round(unusable.cost, 6)
        verdict.best = tie_break(candidates)
        verdict.passed = None
        verdict.decided_by = 'tie_break'
        verdict.notes.append(str(unusable))
        verdict.cuts = list(self.guard.cut) + [c for c in self.guard.forced if c not in self.guard.cut]
        self._mark(gate)
        self._keep(gate or verdict.stage, verdict.to_dict())
        return verdict

    def _judge_once(self, stage: str, candidates, order, r: Rubric, extra: str) -> dict:
        labels = sorted(self.rng.sample(LABEL_POOL, len(order)))
        prompt = self._compare_prompt(stage, candidates, order, labels, r, extra)
        data, served, cost = self._call(stage, prompt)
        by_label = {}
        for entry in data.get('candidates') or []:
            if isinstance(entry, dict):
                by_label.setdefault(str(entry.get('label') or '').strip().upper(), entry)
        scores = [None] * len(candidates)
        for label, index in zip(labels, order):
            entry = by_label.get(label)
            if entry is not None:
                parsed = parse_scores(entry, r)
                parsed['total'] = total(parsed['criteria'], r)
                scores[index] = parsed
        if not any(scores):
            raise _Unusable('error', f'{stage} judge answered without scoring any candidate', served, cost)
        return {'scores': scores, 'served': served, 'cost': cost, 'note': scrub(data.get('note'))[:600]}

    # --- prompts ----------------------------------------------------------------------------------------------------
    def _compare_prompt(self, stage, candidates, order, labels, r: Rubric, extra: str) -> str:
        task = TASKS[stage].format(version=r.version)
        parts = [f'TASK\n{task}']
        if stage == 'opening':
            parts.append(f'Clock times assume {self.wpm} words a minute.')
        if extra:
            parts.append(extra)
        parts.append('CANDIDATES (random labels, random order)\n'
                     + render_candidates(candidates, stage, order, labels, wpm=self.wpm))
        parts.append(f'Answer with one entry in "candidates" per candidate ({", ".join(labels)}), each with every gate '
                     f'and criterion of {r.version}. Leave "chapters", "issues", "chill_beats" and "rewrite" empty and '
                     '"title" "".')
        return '\n\n'.join(parts)

    def _review_prompt(self, plan, chapters, judged, notes, title_list, title_order, script_r, chapter_r) -> str:
        parts = [f'TASK\nReview the whole finished script below ({self.minutes}-minute video), the last check before '
                 'recording.\n'
                 f'1. "candidates": ONE entry with label "S", the whole script scored with {script_r.version}.\n'
                 f'2. "chapters": one entry per chapter shown in full (by its number), scored with {chapter_r.version}, '
                 'with its single biggest problem quoted in "problem" ("" if none) and a fix of at most 60 words.\n'
                 '3. "issues": repeated facts, promises never paid, date or name contradictions, honesty or safety '
                 'problems; each with its chapter number and a verbatim quote.\n'
                 '4. "chill_beats": for each planned chill beat in the plan, the chapter and quote where it is, and '
                 'whether it lands.\n'
                 f'5. "rewrite": at most {MAX_REWRITES} chapter numbers whose rewrite would most improve the video; '
                 'none if no chapter is clearly weak.\n'
                 '6. "title": the best title option by its label (T1, T2, ...), or "" if none is listed.']
        brief = plan_brief(plan)
        if brief:
            parts.append(f'PLAN\n{brief}')
        found = [scrub(_note_text(n)) for n in notes or []]
        found = [f for f in found if f]
        if found:
            parts.append('VERIFY THESE (found by code; confirm or dismiss each in "issues")\n'
                         + '\n'.join(f'- {f}' for f in found[:40]))
        if title_list:
            parts.append('TITLE OPTIONS\n' + '\n'.join(f'T{n + 1}: {title_list[i]}'
                                                      for n, i in enumerate(title_order)))
        lines = ['SCRIPT']
        for index, chapter in enumerate(chapters):
            title = scrub(chapter.get('title')) if isinstance(chapter, dict) else ''
            head = f'--- Chapter {index + 1}' + (f': {title}' if title else '') + ' ---'
            if index not in judged:
                lines.append(f'{head}\n(not shown)')
                continue
            if isinstance(chapter, dict) and chapter.get('segments'):
                body = '\n'.join(render_segments(chapter['segments'], wpm=self.wpm, clock=False))
            else:
                body = scrub(chapter.get('text') if isinstance(chapter, dict) else chapter)
            lines.append(f'{head}\n{body}')
        parts.append('\n'.join(lines))
        return '\n\n'.join(parts)

    # --- the one place a request is sent ----------------------------------------------------------------------------
    def _call(self, stage: str, prompt: str) -> tuple[dict, str, float]:
        """Send one judge request; return (answer, served model, cost). Raises _Unusable when the answer may not be
        used: over the cap or off Fable before sending ('cut'), declined, served by another model, or failed."""
        label = f'Judge {self.genre} {stage} #{next(_label_counter)}'
        route_for = getattr(self.engine, 'route_for', None)
        if callable(route_for):
            try:
                route = route_for(STEP, effort=EFFORT, max_tokens=MAX_TOKENS, label=label)
            except AIError as exc:
                raise _Unusable('cut', f'{stage} judge cut: {exc}') from None
            if route.model != JUDGE_MODEL:
                raise _Unusable('cut', f'{stage} judge cut: it would run on {route.model} ({route.reason}), and only '
                                       f'{JUDGE_MODEL} scores count (raise CLAUDE_RUN_BUDGET to 1.85)') from None
        try:
            # The cache mark only when a later judge call will read it (Guard.cache_pays); the bytes stay the same.
            if self.guard.cache_pays():
                system = self.prefix
                with self.guard.lock:
                    self.guard.cache_marked = True
            else:
                system = [{key: value for key, value in block.items() if key != 'cache_control'}
                          for block in self.prefix]
            data = self.engine.ask_json(system, prompt, JUDGE_SCHEMA, effort=EFFORT, max_tokens=MAX_TOKENS,
                                        label=label, step=STEP)
        except AIError as exc:
            record = self._record(label)
            served, cost = (record.get('model'), float(record.get('cost_usd') or 0.0)) if record else (None, 0.0)
            self._book_ttl(record)
            text = str(exc)
            status = 'declined' if 'declined' in text else ('cut' if 'CLAUDE_RUN_HARD_CAP' in text else 'error')
            raise _Unusable(status, f'{stage} judge {status}: {text}', served, cost) from None
        record = self._record(label)
        self._book_ttl(record)
        served = record.get('model') if record else None
        cost = float(record.get('cost_usd') or 0.0) if record else 0.0
        if served != JUDGE_MODEL:
            raise _Unusable('substituted', f'{stage} judge served by {served or "an unknown model"}, not '
                                           f'{JUDGE_MODEL}: judgement discarded', served, cost)
        if not isinstance(data, dict):
            raise _Unusable('error', f'{stage} judge returned no JSON object', served, cost)
        return data, served, cost

    def _record(self, label: str) -> dict | None:
        for call in reversed(list(getattr(self.engine, 'calls', []) or [])):
            if call.get('label') == label:
                return call
        return None

    def _book_ttl(self, record: dict | None) -> None:
        """Add the part of a 1-hour cache write the engine's call_cost did not book. claude_ai prices the tokens
        the response reports as 1-hour writes ('cache_creation_1h_input_tokens') at 2x itself; only the rest of the
        write, booked at the 5-minute 1.25x, gets the difference here."""
        if not record:
            return
        written = max(0, int(record.get('cache_creation_input_tokens') or 0)
                      - int(record.get('cache_creation_1h_input_tokens') or 0))
        share = TTL_WRITE_SHARE.get(CACHE_TTL, 1.25) - 1.25
        if written and share > 0:
            price = claude_ai.model_price(record.get('model') or JUDGE_MODEL)[0]
            with self.guard.lock:
                self.guard.underbooked += written * price * share / 1e6

    def underbooked(self) -> float:
        return self.guard.underbooked

    def _mark(self, gate: str) -> None:
        if gate:
            with self.guard.lock:
                self.guard.gates_done.add(gate)

    def _keep(self, gate: str, row: dict) -> None:
        with self.lock:
            self.results.append({'gate': gate, **row})

    def summary(self) -> dict:
        """For run.json 'judge': every gate's result, the cuts, the judge spend and the budget snapshot."""
        with self.lock:
            rows = list(self.results)
        return {'genre': self.genre, 'model': JUDGE_MODEL, 'gates': rows,
                'cost_usd': round(sum(r.get('cost_usd', 0.0) for r in rows), 6),
                'judge_substituted': any(r.get('judge_substituted') for r in rows),
                'below_bar': [r['gate'] for r in rows if r.get('status') == 'below_bar'],
                'budget': self.guard.snapshot()}


# ----- small helpers ----------------------------------------------------------------------------------------------

def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _clip_words(text: str, limit: int) -> str:
    words = str(text).split()
    return ' '.join(words[:limit])


def _note_text(note) -> str:
    if isinstance(note, dict):
        return str(note.get('reason') or note.get('note') or note.get('text') or '')
    return str(note)


def _ranked(scores: list) -> list:
    rows = [(i, s) for i, s in enumerate(scores) if s is not None]
    return sorted(rows, key=lambda row: (-row[1]['total'], row[0]))


def _call_winner(run: dict, eligible: list) -> int | None:
    rows = [(i, run['scores'][i]) for i in eligible if run['scores'][i] is not None]
    if not rows:
        return None
    return min(rows, key=lambda row: (-row[1]['total'], row[0]))[0]


def _lacks(runs: list, scores: list, best: int | None) -> str:
    """What the best candidate lacked, for the retry prompt: its own 'lacks' plus the judge's note."""
    parts = []
    if best is not None and scores[best] and scores[best]['lacks']:
        parts.append(scores[best]['lacks'])
    parts += [run['note'] for run in runs if run.get('note')]
    return scrub(' '.join(dict.fromkeys(parts)))[:800]


# ----- module-level shortcuts (PLAN M2 names) ------------------------------------------------------------------------

def judge(engine, stage: str, candidates, context: dict | None = None, rng: random.Random | None = None, *,
          genre: str = 'fear', minutes: int = 15) -> Verdict:
    """One-off judgement; a video should keep one Judge so every call shares the cached prefix."""
    return Judge(engine, genre, context, minutes=minutes, rng=rng).compare(stage, candidates)


def review(engine, plan, chapters, notes=(), *, genre: str = 'fear', context: dict | None = None,
           titles=(), minutes: int = 15) -> Review:
    return Judge(engine, genre, context, minutes=minutes).review(plan, chapters, notes=notes, titles=titles)


def ab(engine, old, new, context: dict | None = None, *, genre: str = 'fear', number: int | None = None) -> ABResult:
    return Judge(engine, genre, context).ab(old, new, number=number)


def script_notes(chapters) -> list[str]:
    """Repeat hits for gate 3's "verify these" list: history.repeats_within per chapter against the ones before."""
    try:
        import history
    except Exception:
        return []
    notes, before = [], ''
    for index, chapter in enumerate(chapters):
        if isinstance(chapter, dict):
            text = ' '.join(_segment_text(s) for s in chapter.get('segments') or []) or str(chapter.get('text') or '')
        else:
            text = str(chapter)
        try:
            pairs = history.repeats_within(text, before=before)
        except Exception:
            pairs = []
        for pair in pairs:
            notes.append(f'Chapter {index + 1}: "{pair.get("second_text", "")[:160]}" repeats "'
                         f'{pair.get("first_text", "")[:160]}" ({pair.get("reason", "")})')
        before = f'{before} {text}'.strip()
    return notes
