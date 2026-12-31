"""Free, local naturalness checker: does a script sound like a YouTuber talking to one viewer?

Standard library only. No network (except the optional, off-by-default qwen check), no GPU, no Claude.
Spec: scratchpad/youtuber/design/checker_spec.md. Thresholds come from youtuber/BIBLE.md and genres.json
`checker_defaults`; calibrated on the first long video (Dyatlov, run 34a0f272: fails) and its 25-line gap rewrite
(youtuber/data/dyatlov_before_after.json: `before` fails, `after` passes).

    check(text, genre='fear', kind='long', ...) -> {score, grade, verdict, passed, hard_fails, metrics, components,
                                                    failures, flags: [{i, chapter, sentence, codes, problem, hint}],
                                                    chapters, rewrite, summary}
    chapter_check(plan)   -> (chapter, plan, words) -> (hard, soft)     for longform.combine_checks
    short_check(genre)    -> (short, batch) -> problems                   for scriptwriter.write_shorts(check=...)
    autofix(text)         -> (text, changes)                              meaning-preserving edits only
    from_srt(path_or_text) -> narration text;  srt_minutes(path_or_text) -> spoken length in minutes
    sentences(text)       -> [Sentence]

A checker bug must never stop a video: check() never raises (it returns score None, passed True, error '...').
"""
from __future__ import annotations

import json
import math
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from typing import NamedTuple

VERSION = 'naturalness-2026-12-22.1'
HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OLLAMA = 'http://127.0.0.1:11434'
QWEN = 'qwen2.5:7b'

# --------------------------------------------------------------------------------------------------------------
# Thresholds (genres.json checker_defaults -> genre card 'checker' -> lessons.json 'thresholds' -> call argument),
# each clamped inside BOUNDS so the learning loop can never relax a rule past what the research supports.
# --------------------------------------------------------------------------------------------------------------
DEFAULTS = {'you_per_100w': [1.0, 4.0], 'first_person_min': 3, 'contractions_per_100w_min': 2.0,
            'contraction_ratio_min': 0.6, 'sentence_mean': [8, 14], 'sentence_sd_min': 3.0, 'sentence_max': 25,
            'words_between_turns_max': 160, 'questions_per_300w_min': 1.0, 'ellipsis_per_120w_max': 1.0,
            'scare_adjectives_max': 1, 'wpm': 155}
BOUNDS = {'you_per_100w': ((0.6, 1.6), (3.0, 5.0)), 'first_person_min': (0, 10),
          'contractions_per_100w_min': (1.5, 3.5), 'contraction_ratio_min': (0.3, 0.9),
          'sentence_mean': ((7, 16), (7, 16)), 'sentence_sd_min': (2.5, 6.0), 'sentence_max': (20, 30),
          'words_between_turns_max': (100, 200), 'questions_per_300w_min': (0.5, 2.0),
          'ellipsis_per_120w_max': (0.5, 1.5), 'scare_adjectives_max': (0, 3), 'wpm': (120, 200)}
# Never tunable, never relaxed by a lesson or a caller.
HARD_CODES = ('CLAIMED_ACTION', 'FUN_TONE', 'INVENTED_QUOTE', 'COPIED_EXAMPLE', 'DATE_FIRST', 'GREETING', 'CTA_EARLY', 'SHORT_CTA', 'END_SIGNAL',
              'STALL', 'AI_WORDS', 'HYPE', 'DOCUMENTARY', 'VERDICT', 'REPEATS_PREVIOUS')
# The hard fails that use longform's single retry at write time (ARCHITECTURE section 7, Tier 0).
TIER0 = ('DOCUMENTARY', 'AI_WORDS', 'DATE_FIRST', 'GREETING', 'INVENTED_QUOTE', 'COPIED_EXAMPLE', 'END_SIGNAL',
         'REPEATS_PREVIOUS', 'CLAIMED_ACTION', 'FUN_TONE')
FIXABLE = {'NO_CONTRACTION', 'REPORT_VOICE', 'PASSIVE', 'DATE_LEAD', 'NO_TURN', 'MISSING_REHOOK', 'MOOD_FILLER',
           'REVEAL_FLAT', 'LONG', 'AI_WORD', 'CONSTRUCTION', 'FIRST_LONG', 'PROMISE_LATE', 'NO_CALLBACK',
           'CLAIMED_ACTION', 'FUN_TONE', 'GUESS_FACT', 'YOU_IN_SCENE', 'EXPECT_TIC', 'OPENER_TIC', 'REVEAL_NOT_LAST'}
# Style tics: named in the rewrite brief when a rewrite happens anyway, never the reason to pay for one.
RETRY = {'INVENTED_QUOTE', 'COPIED_EXAMPLE'}  # worth a whole paid chapter retry: a line fix cannot be trusted here
FREE_ONLY = {'GUESS_FACT', 'YOU_IN_SCENE', 'EXPECT_TIC', 'OPENER_TIC', 'REVEAL_NOT_LAST'}
POINTS = {  # component points per kind (spec section 4)
    'long': {'voice': 30, 'spine': 20, 'rhythm': 10, 'hook': 15, 'language': 15, 'ending': 10},
    'opening': {'voice': 30, 'spine': 15, 'rhythm': 10, 'hook': 25, 'language': 15, 'ending': 5},
    'chapter': {'voice': 30, 'spine': 25, 'rhythm': 10, 'hook': 10, 'language': 15, 'ending': 10},
    'ending': {'voice': 30, 'spine': 15, 'rhythm': 10, 'hook': 5, 'language': 15, 'ending': 25},
    'short': {'voice': 30, 'spine': 10, 'rhythm': 10, 'hook': 25, 'language': 15, 'ending': 10},
}
SCORED_WORDS = 60  # below this a per-100-word rate is noise: only hard fails count, the grade is 'n/a'
PSEUDO_CHAPTER_WORDS = 300  # an unsplit long text is judged per ~2 minutes, like a chapter
SHORT_SCENES = {30: (5, 7), 45: (8, 10), 60: (11, 14)}

# --------------------------------------------------------------------------------------------------------------
# Lexicons. Copied, not imported, from longform / fearcheck / voice (those modules are heavy and being edited).
# --------------------------------------------------------------------------------------------------------------
ABBREVIATION = re.compile(r'(?:\b(?:Dr|Mr|Mrs|Ms|St|Mt|Jr|Sr|Prof|vs|No|etc|approx|e\.g|i\.e|a\.m|p\.m)\.'
                          r'|\b(?:[A-Za-z]\.){2,}|\b[A-Z]\.)$')
SENTENCE_END = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["”’)\']))(\s+)(?=["“‘\'(]?[A-Z0-9])')
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?(?:-[^\W_]+(?:['’][^\W_]+)?)*")
# Double or curly quotes; a single-quoted span only opens after a non-word character and closes before one, so
# apostrophes ("didn't", "the hikers' tent") are not quotes.
QUOTE = re.compile(r'"([^"\n]{1,400})"|“([^”\n]{1,400})”'
                   r"|(?<![\w'’])'(?=[A-Za-z0-9])([^\n]{1,400}?)(?<=[\w.,!?])'(?![\w'’])")
REVEAL_WORDS = 6  # voice.py: a piece this short after "..." gets the longer, reveal pause

YOU = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I)
FIRST_PERSON = re.compile(r"\bI\b|\bI['’](?:m|ve|d|ll)\b|\b(?:[Mm]e|[Mm]y|[Ww]e|[Uu]s|[Oo]ur|[Oo]urs|[Ll]et['’]s)\b")
CONTRACTION = re.compile(
    r"\b[^\W_]+n['’]t\b|\b[^\W_]+['’](?:re|ve|ll|d|m)\b|\b(?:it|that|what|there|here|who|he|she|where|how|nobody"
    r"|everyone|everybody|let|this|when|why|everything|something|nothing|someone|one)['’]s\b", re.I)
FULL_FORM = re.compile(
    r"\b(?:(?:do|does|did|is|was|were|are|have|has|had|could|would|should|will|must) not|cannot"
    r"|(?:it|that|there|here|what|who|he|she|where) is|(?:they|we|you) are|I am|let us"
    r"|(?:it|they|we|you|he|she|I) would|(?:it|they|we|you|he|she|I) will"
    r"|(?:they|we|you|I) have(?= (?:been|got|never|always|just|already)\b))\b", re.I)
AUTOFIX_CONTRACTIONS = {
    'do not': "don't", 'does not': "doesn't", 'did not': "didn't", 'is not': "isn't", 'was not': "wasn't",
    'were not': "weren't", 'are not': "aren't", 'have not': "haven't", 'has not': "hasn't", 'had not': "hadn't",
    'could not': "couldn't", 'would not': "wouldn't", 'should not': "shouldn't", 'cannot': "can't",
    'will not': "won't", 'it is': "it's", 'that is': "that's", 'there is': "there's", 'here is': "here's",
    'what is': "what's", 'they are': "they're", 'we are': "we're", 'you are': "you're", 'let us': "let's"}
# "who you are and where you live", "let us into the building": the full form is the only correct one there.
NO_CONTRACT_NEXT = re.compile(r"[ \t]+(?:and|or|but|now|then|today|yet|so|because|when|while|if|than|as|anymore|either"
                              r"|too|here|there)\b", re.I)
WH_BEFORE = re.compile(r"\b(?:who|what|where|how|why|whatever|wherever|whoever|which|when)(?:[ \t]+[^\W_]+){0,3}[ \t]+$", re.I)
LET_US_OK = re.compile(r"(?:^\W*|,\s*|\b(?:so|now|and|but|then)[ \t]+)$", re.I)
BE_PAIRS = {'it is', 'that is', 'there is', 'here is', 'what is', 'they are', 'we are', 'you are'}


def _can_contract(phrase: str, before: str, after: str) -> bool:
    low = phrase.lower()
    if not re.match(r'[ \t]+[^\W_]', after) or (low == 'it is' and re.match(r'[ \t]+not\b', after, re.I)):
        return False
    if low == 'let us':
        return bool(LET_US_OK.search(before))
    return not (low in BE_PAIRS and (NO_CONTRACT_NEXT.match(after) or WH_BEFORE.search(before)))


AUTOFIX_RE = re.compile(r"\b(?:" + '|'.join(sorted((re.escape(k) for k in AUTOFIX_CONTRACTIONS), key=len,
                                                   reverse=True)) + r")\b", re.I)
PLAIN_WORDS = [(re.compile(r'\bapproximately\b', re.I), 'about'), (re.compile(r'\bsubsequently\b', re.I), 'later'),
               (re.compile(r'\bcommenced\b', re.I), 'began'), (re.compile(r'\butilized\b', re.I), 'used'),
               (re.compile(r'\butilizes\b', re.I), 'uses'), (re.compile(r'\butilizing\b', re.I), 'using'),
               (re.compile(r'\butilize\b', re.I), 'use'), (re.compile(r'\bin order to\b', re.I), 'to'),
               (re.compile(r'\bprior to\b', re.I), 'before')]
LEADING_FILLER = re.compile(r'^(?:In conclusion|Overall|To sum up|Additionally|In summary),\s+', re.I)

TURN_START = ('but ', 'so ', 'now ', 'then ', 'except ', 'nobody', 'no one ', 'until ', 'yet ', 'still ',
              'remember', "here's ", "that's when", "and here's", 'which means', 'instead', 'meanwhile',
              "let's ", 'and yet', 'and so ', 'and now', 'only ', 'none of', 'not one', 'and not one')
REHOOK_START = ('remember', 'but ')
SIGNPOSTS_BASE = ["now here's the thing", "but here's where it gets strange", 'remember that detail', 'hold on to that',
                  'so what actually happened', 'and this is the part that bothers me', "here's what we know for sure",
                  'keep that number in your head', 'this is where the story turns', 'now think about that',
                  "here's the thing", "here's where", "here's what", 'remember that', 'keep that in mind',
                  'this is where', 'and this is the part', 'so what actually']
LOOP_MARKER = re.compile(r"\b(?:why would|why did|how did|how do|what happened to|nobody knows why|what made|"
                         r"no one knows why|how could)\b", re.I)
TIME_JUMP = re.compile(r"\b(?:let['’]s go back|we have to go back|go back to|to understand|rewind|"
                       r"(?:a few |several |two |three |four |five |six )?(?:hours?|days?|weeks?|months?|years?) "
                       r"(?:earlier|before)|a few days before)\b", re.I)
MONTH = (r'(?:january|february|march|april|may|june|july|august|september|october|november|december'
         r'|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)')
_YEAR = r"(?:1[5-9]|20)\d\d"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE_FIRST = re.compile(
    r"^\W*(?:(?:it['’]s|it is|it was|this is|that['’]s|that was)\s+)?(?:(?:on|in|by|during|since)\s+(?:the\s+)?(?:(?:early|late|mid)[- ])?(?:(?:night|morning|evening|afternoon)\s+of\s+(?:the\s+)?)?"
    r"(?:" + _DAY + r"\s+(?:of\s+)?" + MONTH + r"\b|" + MONTH + r"\b|" + _YEAR + r"|(?:spring|summer|autumn|fall|winter)\s+of\s+\d)"
    r"|" + MONTH + r"\b\.?\s+(?:" + _DAY + r"\b|(?:of\s+)?" + _YEAR + r")"
    r"|(?:the\s+)?" + _DAY + r"\s+(?:of\s+)?" + MONTH + r"\b"
    r"|(?:the\s+year\s+(?:is|was)\s+)?" + _YEAR + r"\b"
    r"|at\s+[\w:. ]{1,20}?\s+on\s+(?:the\s+)?(?:\d|" + MONTH + r"\b))", re.I)
MONTH_BEFORE = re.compile(r"\b" + MONTH + r"\.? $", re.I)
DATE_LEAD3 = re.compile(r"\b(?:" + MONTH + r"|1[5-9]\d\d|20[0-2]\d|\d{1,2}(?:st|nd|rd|th))\b", re.I)
DATE_STAMP5 = re.compile(r"(?:\bthat same (?:day|night|morning|evening)\b|^(?:and )?that (?:night|morning|evening|"
                         r"afternoon)\b|^(?:and )?the (?:next|following) (?:day|morning|night|evening)\b|^on the "
                         r"\w+ of\b|^by the (?:morning|evening|next)\b)", re.I)
DATE_WORDS = re.compile(r"\b(?:1[5-9]\d\d|20[0-2]\d)s?\b|\b(?:January|February|March|April|May|June|July|August"
                        r"|September|October|November|December)\b")
PLACE_NOUN = re.compile(r"\b(?:mountain|slope|forest|village|town|city|house|road|river|lake|island|pass|valley|"
                        r"farm|street|county|state|hospital|school|church|camp|woods|desert|coast|bay)\b", re.I)
GREETING = re.compile(r"^\W*(?:(?:hi|hey|hello)(?:,|!| guys| everyone| everybody| there| folks| friends| again| and welcome)"
                      r"|welcome (?:back\b|to (?:the|my|this|another|today['’]?s) (?:channel|video|episode|show))"
                      r"|what['’]?s up\b|in (?:this|today['’]?s) (?:video|episode)\b|today,? we\b)", re.I)
CTA = re.compile(r"\b(?:subscrib\w*|hit the bell|bell icon|smash (?:that|the) like|(?:leave|drop) a like"
                 r"|my channel|this channel|like and subscribe)\b", re.I)
SHORT_CTA = re.compile(r"\b(?:watch the full video|full video|follow for more|subscrib\w*|like and|part (?:2|two))\b",
                       re.I)
PART_TWO = re.compile(r"\bpart (?:2|two)\b", re.I)
STALL = re.compile(r"\b(?:stay with me|stick around|coming up (?:next|later|soon|shortly|in (?:a|just a) (?:moment|minute|second|bit))"
                   r"|still to come|still ahead in (?:the|this) (?:video|story)|later on in (?:the|this) (?:video|story)"
                   r"|later in (?:the|this) video|later,? (?:you|we|i)['’]ll|by the end,? (?:you|of (?:the|this) video)"
                   r"|worth (?:the wait|waiting for|sticking around)|before we (?:answer|get to)"
                   r"|we['’]ll get to (?:it|that|this)|more on that|(?<!at )first,? though|first,? (?:let['’]?s|we['’]ll)"
                   r"|let['’]?s (?:start with|begin with|talk about|turn to)|before we['’]re done"
                   r"|you['’]ll (?:see|hear|get|find out|learn)\b[^.?!\n]{0,45}\b(?:in a (?:minute|moment|second)|later|soon))\b", re.I)
# The narrator never claims work nobody did ("I read the inquiry papers twice"): exact facts cover the host too.
CLAIMED_ACTION = re.compile(
    r"\bI(?:['’]ve| have|['’]d)?(?: (?:just|also|even|once|personally|actually|went and))? (?:read|re-?read|counted|checked"
    r"|visited|interviewed|spoke (?:to|with)|spoken (?:to|with)|called|dug|went through|gone (?:through|over)|went (?:over|back|there)"
    r"|combed|searched|looked (?:through|up|into)|tracked down|spent (?:\w+ ){0,3}(?:hours?|days?|weeks?|months?|years?)|watched"
    r"|studied|researched|walked|drove|flew|stood|tried|tested|measured)\b"
    r"|\bI (?:spend|dig|comb|read) (?:\w+ ){0,4}(?:records|archives?|ledgers|files|papers|hours|weeks|days)\b", re.I)
FUN_TONE = re.compile(r"\byou['’]ll (?:like|love|enjoy) (?:this|that|it)\b|\b(?:part|bit) you['’]ll (?:like|love|enjoy)\b"
                      r"|\b(?:fun|funny|best) part\b|\bkick yourself\b", re.I)
GUESS_FACT = re.compile(r"\b(?:can you guess|want to guess|you can (?:probably )?guess|how many would you guess|care to guess"
                        r"|what do you think (?:he|she|they|it|police|the \w+) (?:\w+)|you know (?:who|what|where|how many)\b"
                        r"[^.?!\n]*\?|could you do that|can you explain that|can you picture)", re.I)
YOU_IN_SCENE = re.compile(r"\b(?:you['’]d (?:see|hear|smell|find|have (?:seen|heard)) (?:his|her|their|him|them)\b|(?:he|she|they)['’](?:ll|d) tell you\b"
                          r"|(?:told|mentioned to|said to|asked) you\b|because you would\b|like you['’]re taught|in case you['’]re wondering"
                          r"|imagine you['’]re|if you['’]d (?:walked|been|stood|lost))", re.I)
EXPECT_SETUP = re.compile(r"\byou(?:['’]d| would| might| may)(?: probably| naturally)? (?:think|expect|assume|guess|bet|figure)\b"
                          r"|\bwould you expect\b", re.I)
SO_NOW = ('so', 'now')
END_SIGNAL = re.compile(r"\b(?:in conclusion|to sum up|to wrap up|to wrap things up|before we wrap up|before we finish"
                        r"|thanks for watching|that['’]s it for today|see you next time)\b", re.I)
BANNED = re.compile(r"\b(?:delv\w*|tapestr\w*|(?<!will and )(?-i:testaments?)|pivotal|intricate\w*|underscor\w*|showcas\w*"
                    r"|boasts?|boasted|boasting|realms?|garner\w*|groundbreaking|meticulous\w*|crucial\w*"
                    r"|comprehensive\w*|multifaceted|vibrant\w*|enduring (?:legacy|mystery|appeal|fascination|impact"
                    r"|question|power|image)|interplay|foster(?:s|ed|ing)?(?! (?:home|homes|parents?|care|famil\w*"
                    r"|child\w*|mother|father|kids?))|robust\w*|leverag\w*|notably|nuanced|rich history)\b", re.I)
BANNED_OPENER = re.compile(r"^\W*Additionally,")
BANNED_OPENER_M = re.compile(r"^[^\w\n]*Additionally,", re.M)
CONSTRUCTION = re.compile(
    r", (?:highlighting|underscoring|showcasing|reflecting|emphasizing|emphasising|signaling|signalling"
    r"|illustrating)\b|\bnot just .{1,40}?, (?:but|it['’]s)\b|\bserves? as an? (?:testament|reminder)"
    r"|\bstands? as an? testament|\ba pivotal moment|\bleft an indelible mark|\bdeeply rooted|\bsetting the stage for"
    r"|\bin (?:conclusion|summary)\b|^\W*overall,|\bto sum up\b|\bsome experts (?:argue|say|believe)", re.I)
CONSTRUCTION_M = re.compile(
    r", (?:highlighting|underscoring|showcasing|reflecting|emphasizing|emphasising|signaling|signalling"
    r"|illustrating)\b|\bnot just .{1,40}?, (?:but|it['’]s)\b|\bserves? as an? (?:testament|reminder)"
    r"|\bstands? as an? testament|\ba pivotal moment|\bleft an indelible mark|\bdeeply rooted|\bsetting the stage for"
    r"|\bin (?:conclusion|summary)\b|^[^\w\n]*overall,|\bto sum up\b|\bsome experts (?:argue|say|believe)", re.I | re.M)
REPORT = re.compile(
    r"\b(?:the (?:file|record|records|inquest file|case file|report) (?:records|shows|showed|holds|held|set down"
    r"|sets down|notes|noted|states|stated)|(?:investigators|officials|authorities) (?:believed|would later say"
    r"|would later|read)|medical examiners found|it is important to note|it should be noted|according to reports"
    r"|the aforementioned|the individuals?|approximately|subsequently|commenced|detected|account for|belonged to"
    r"|it stood on"
    r"|(?:was|were|is|are|been|being)(?: \w+ly)? (?:discovered|located|identified|observed|obtained|recorded|conducted"
    r"|carried out|determined|pronounced|transported|apprehended|constructed|established|decommissioned|classified"
    r"|estimated|considered|regarded|attributed|preserved|recovered|documented|deemed|initiated|undertaken|situated"
    r"|utili[sz]ed)"
    r"|it (?:is|was|has been|had been) (?:\w+ly )?(?:believed|determined|reported|estimated|thought|concluded|noted"
    r"|established|assumed|said|known) that"
    r"|(?:is|are|was|were) (?:said|reported|believed|estimated|thought|considered|alleged|presumed|understood) to"
    r"|according to (?:local tradition|tradition|official\w*|the official|records|sources|contemporary|legend|accounts)"
    r"|prior to|in order to|by means of|with the exception of|in the vicinity of|the subject of|a number of"
    r"|consist(?:s|ed) of|indicat(?:e|es|ed|ing)|concluded that|stat(?:ed|ing|es) that|the deceased|the perpetrators?"
    r"|the (?:premises|residence)|resid(?:ed|es|ing)|utili[sz]\w*|numerous|ceased|following the|whilst"
    r"|there(?:after|by|in|of)|the (?:former|latter)|in question|remained (?:in operation|unknown|unclear|unidentified)"
    r"|significant|considerable|substantial|regarding|concerning|pertaining to|respectively"
    r"|(?:took place|occurred|occurs)|(?:in the year|(?:during|in) the month of)"
    r"|of (?:great|considerable|particular) (?:importance|interest|significance)"
    r"|(?:observed|noted|reported|confirmed|recorded) that"
    r"|(?:enquired|inquired|departed|obtained|exceeded|attributes?|attributed|emphasi[sz]es?|undergoes|exhausts))\b"
    r"|(?:^|(?<=[.!?] ))(?:However|Furthermore|Moreover|Consequently|Nevertheless|Nonetheless|Thus|Therefore|Hence"
    r"|In addition),", re.I | re.M)
PASSIVE = re.compile(r"\b(?:was|were|been|being|is|are|had been)[ \t]+(?:\w{2,}ed|found|taken|seen|known|made|given"
                     r"|told|held|kept|left|written)\b", re.I)
HYPE = re.compile(
    r"\b(?:terrifying|horrifying|horrific|(?:bone|spine)[- ]chilling|chilling|disturbing(?! the peace)|disturbingly"
    r"|scariest|creepiest|most terrifying|shocking|shockingly|insane|unbelievable|you won['’]?t believe"
    r"|mind[- ]blowing|jaw[- ]dropping|nightmare fuel|sickening|messed up|craziest|most evil|pure evil"
    r"|blood[- ]curdling|hair[- ]raising|petrifying|will haunt you|can['’]?t unsee"
    r"|graphic(?! (?:designers?|design|novels?))|the most \w+(?: \w+){0,3} ever)\b", re.I)
HYPE_NEUTRAL = re.compile(r"\b(?:insane asylum|(?:declared|found|ruled|judged|certified|pronounced|adjudged)(?: \w+){0,2} insane|(?:criminally|legally) insane"
                          r"|too graphic|a disturbing (?:phone call|call|letter|note|smell|report|discovery))\b", re.I)
SCARE_ADJ = re.compile(r"\b(?:eerie|eerily|sinister|gruesome|spine-tingling|creepy|ominous)\b", re.I)
STOCK = re.compile(r"\b(?:shrouded in mystery|little did (?:they|he|she|we) know|remains? a mystery"
                   r"|to this day,? no one knows|the debate remains open|only time will tell|the rest is history"
                   r"|what happened next will shock you)\b", re.I)
VERDICT = re.compile(r"\b(?:remains? a mystery|the debate remains open|to this day,? no one knows)\b", re.I)
MOOD = re.compile(r"\b(?:silent|silence|stillness|nothing (?:\w+ ){0,3}(?:moved|stirred)|wind (?:scours|scoured"
                  r"|howls|howled|whispers|whispered)|snow (?:settles|settled|kept|keeps)|stayed (?:empty|white"
                  r"|silent)|the night (?:was|held)|darkness (?:fell|crept))\b", re.I)
RECORD_WORDS = re.compile(
    r"\b(?:police|court|records?|newspapers?|coroner|inquest|investigators?|detectives?|the log|logbook|log book"
    r"|according to|reported|reports?|prosecutors?|trial|testif\w*|testimony|archives?|inquiry|sheriff|constables?"
    r"|autopsy|post-mortem|official|documents?|census|diary|letters?|telegrams?|file)\b", re.I)
NUMBER_WORDS = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
                          r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
                          r"|eighty|ninety|hundred|thousand|million|dozen|first|second|third|fourth|fifth|sixth"
                          r"|seventh|eighth|ninth|tenth|twelfth|half)\b", re.I)
NUMERAL = re.compile(r"(?<![:\d,.])\b(?!(?:1[0-9]{3}|20[0-9]{2})s?\b)(?!\d{1,2}:\d{2}\b)\d+(?:[,.]\d+)*(?:st|nd|rd|th|s)?\b")
EPITHET = re.compile(r"\bthe (?:young|experienced|veteran|[\w]+-year-old) [a-z]+\b", re.I)
PRONOUN_FIRST = re.compile(r"^\W*(?:He|She|They|Her|His|Their)\b")
AND_THEN = re.compile(r"^\W*and then\b|, and then\b", re.I)
AND_THEN_M = re.compile(r"^[^\w\n]*and then\b|, and then\b", re.I | re.M)
READ_ALOUD = re.compile(r"[;()]")
DIGIT = re.compile(r'\d')
FIGURE = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty"
                    r"|fifty|hundred)\s+([a-z]{3,}s)\b", re.I)
PLAIN_MAP = {'approximately': 'about', 'subsequently': 'later', 'commenced': 'began', 'utilize': 'use',
             'the record shows': "here's what we know", 'the file records': "here's what's in the file",
             'investigators would later say': 'investigators later said', 'investigators believed':
             'investigators think', 'it is important to note': '(delete it)', 'it should be noted': '(delete it)',
             'belonged to': "was <name>'s", 'detected': 'picked up', 'account for': 'explain', 'the individual':
             'the name, or he/she', 'the aforementioned': 'that', 'according to reports': 'name the source first',
             'it stood on': "it's on", 'medical examiners found': 'the doctors found'}
STOPWORDS = set('''a about above after again against all almost also always am an and any are around as at away back
be because been before being below between both but by came can come could day days did do does doing done down
during each even ever every few first for from get go going got had has have having he her here hers herself him
himself his how i if in into is it its itself just know last later least like little long made make many may me
might more most much must my myself never new next no nobody nor not nothing now of off often on once one only or
other our ours out over own people put really right said same say says see seen she should so some something still
such take than that the their theirs them themselves then there these they thing things think this those though
three through time to too two under until up upon us very was way we well went were what when where which while who
whom why will with without would year years yet you your yours yourself let lets it's that's there's here's what's
don't didn't doesn't isn't wasn't weren't can't couldn't wouldn't won't they're we're you're he's she's i'm i've
we've they've you've let's ok okay oh yes also tell told look looked looks find found night nine ten'''.split())
STOPWORDS -= {'nine', 'ten', 'night', 'found', 'find'}  # concrete enough to be a callback


# Token lexicons: set lookups are much faster than long regex alternations.
YOU_WORDS = {'you', 'your', 'yours', 'yourself', 'yourselves'}
FP_WORDS = {'me', 'my', 'we', 'our', 'ours'}
S_CONTRACTS = {'it', 'that', 'what', 'there', 'here', 'who', 'he', 'she', 'where', 'how', 'nobody', 'everyone',
               'everybody', 'let', 'this', 'when', 'why', 'everything', 'something', 'nothing', 'someone', 'one'}
NUMBER_SET = set('''one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million dozen first
second third fourth fifth sixth seventh eighth ninth tenth twelfth half'''.split())
RECORD_SET = set('''police court record records newspaper newspapers coroner inquest investigator investigators
detective detectives logbook reported report reports prosecutor prosecutors trial testimony archive archives inquiry
sheriff constable constables autopsy post-mortem official document documents census diary letter letters telegram
telegrams file'''.split())
RECORD_PHRASES = ('the log', 'log book', 'according to', 'testif')
FULL_PAIRS = ({(x, 'not') for x in ('do', 'does', 'did', 'is', 'was', 'were', 'are', 'have', 'has', 'had', 'could',
                                     'would', 'should', 'will', 'must')}
              | {(x, 'is') for x in ('it', 'that', 'there', 'here', 'what', 'who', 'he', 'she', 'where')}
              | {(x, 'are') for x in ('they', 'we', 'you')} | {('i', 'am'), ('let', 'us')}
              | {(x, y) for x in ('it', 'they', 'we', 'you', 'he', 'she', 'i') for y in ('would', 'will')})
HAVE_SUBJECTS, HAVE_NEXT = {'they', 'we', 'you', 'i'}, {'been', 'got', 'never', 'always', 'just', 'already'}
# A pattern runs only when one of its trigger substrings is in the (lowercased) text: a match always contains one.
TRIGGERS = {
    'banned': ('delv', 'tapestr', 'testament', 'pivotal', 'intricate', 'underscor', 'showcas', 'boast', 'realm',
               'garner', 'groundbreaking', 'meticulous', 'crucial', 'comprehensive', 'multifaceted', 'vibrant',
               'enduring', 'interplay', 'foster', 'robust', 'leverag', 'notably', 'nuanced', 'rich history'),
    'opener': ('additionally',),
    'construction': ('highlighting', 'underscoring', 'showcasing', 'reflecting', 'emphasi', 'signal', 'illustrating',
                     'not just', 'serve', 'stand', 'pivotal moment', 'indelible', 'deeply rooted', 'setting the stage',
                     'in conclusion', 'in summary', 'overall', 'to sum up', 'some experts'),
    'hype': ('terrif', 'horrif', 'chilling', 'disturbing', 'scariest', 'creepiest', 'shocking', 'insane',
             'unbelievable', "won't believe", 'wont believe', 'mind', 'jaw', 'nightmare', 'sickening', 'messed up',
             'craziest', 'evil', 'curdling', 'hair', 'petrifying', 'haunt you', 'unsee', 'graphic', 'the most '),
    'scare': ('eerie', 'eerily', 'sinister', 'gruesome', 'spine-tingling', 'creepy', 'ominous'),
    'stock': ('shrouded', 'little did', 'mystery', 'no one knows', 'debate remains', 'time will tell',
              'rest is history', 'will shock you'),
    'verdict': ('mystery', 'debate remains', 'no one knows'),
    'mood': ('silen', 'stillness', 'nothing', 'wind ', 'snow ', 'stayed ', 'the night', 'darkness'),
    'cta': ('subscrib', 'bell', 'like', 'channel'),
    'claimed': ('i ', "i've ", "i'd "), 'fun': ("you'll ", 'part', 'kick yourself'), 'guess': ('you',),
    'in_scene': ('you',), 'expect': ('you',),
    'short_cta': ('full video', 'follow for more', 'subscrib', 'like and', 'part 2', 'part two'),
    'stall': ("you'll ", 'stay with me', 'stick around', 'coming up', 'still to come', 'still ahead', 'later', 'by the end',
              'worth ', 'before we', "we'll get", 'more on that', 'first', 'let'),
    'end_signal': ('in conclusion', 'to sum up', 'to wrap', 'before we wrap', 'before we finish',
                   'thanks for watching', "that's it", 'see you next time'),
    'read': (';', '(', ')'),
    'epithets': ('the young', 'the experienced', 'the veteran', '-year-old'),
    'loop': ('why would', 'why did', 'how did', 'how do', 'what happened to', 'knows why', 'what made', 'how could'),
    'time_jump': ('go back', 'to understand', 'rewind', 'earlier', 'before'),
    'and_then': ('and then',),
    'numerals': tuple('0123456789'),
}


class Sentence(NamedTuple):
    i: int
    chapter: int
    text: str
    words: list
    quoted_spans: list
    start_word: int
    bare: str = ''
    para_first: bool = False
    chapter_first: bool = False
    ends_paragraph: bool = False
    ends_line: bool = True


# --------------------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------------------
_JSON_CACHE: dict = {}


def _load_json(path: Path):
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    hit = _JSON_CACHE.get(path)
    if hit and hit[0] == stamp:
        return hit[1]
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        value = None
    _JSON_CACHE[path] = (stamp, value)
    return value


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _up(x, fail, target):
    """1 at or above target, 0 at or below fail, linear between."""
    if x is None:
        return None
    if target == fail:
        return 1.0 if x >= target else 0.0
    return _clamp((x - fail) / (target - fail))


def _down(x, target, fail):
    """A ceiling: 1 at or below target, 0 at or above fail."""
    if x is None:
        return None
    if target == fail:
        return 1.0 if x <= target else 0.0
    return _clamp((fail - x) / (fail - target))


def _band(x, lo, hi, flo, fhi):
    if x is None:
        return None
    if lo <= x <= hi:
        return 1.0
    return _up(x, flo, lo) if x < lo else _down(x, hi, fhi)


def _norm_words(text: str) -> list[str]:
    return [w.lower().replace('’', "'") for w in WORD.findall(text)]


def _norm(text: str) -> str:
    return ' '.join(_norm_words(text))


def _stem(word: str) -> str:
    w = word.lower().replace('’', "'")
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) > 5 and w.endswith('ing'):
        return w[:-3]
    if len(w) > 4 and w.endswith('ed'):
        return w[:-2]
    if len(w) > 4 and w.endswith(('ches', 'shes', 'sses', 'xes')):
        return w[:-2]
    if len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
        return w[:-1]
    return w


def _content(words) -> set[str]:
    return {_stem(w) for w in words if len(w) >= 3 and w.lower() not in STOPWORDS and not w.isdigit()}


def _r2(x):
    return round(x, 2) if isinstance(x, float) else x


# --------------------------------------------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------------------------------------------
def _segment_text(segment) -> str:
    if isinstance(segment, str):
        return segment
    if not isinstance(segment, dict):
        return ''
    lines = segment.get('lines')
    if isinstance(lines, list):
        return '\n'.join(_segment_text(line) for line in lines)
    return str(segment.get('say') or segment.get('text') or '')


def _chapter_text(chapter) -> str:
    """A chapter dict (segments[].lines / segments[].say) or a Short dict (lines[].say) as text; segments become
    paragraphs."""
    if isinstance(chapter, str):
        return chapter
    if isinstance(chapter, dict):
        if isinstance(chapter.get('segments'), list):
            return '\n\n'.join(_segment_text(seg) for seg in chapter['segments'])
        if isinstance(chapter.get('lines'), list):
            return '\n'.join(_segment_text(line) for line in chapter['lines'])
        return str(chapter.get('text') or chapter.get('say') or '')
    if isinstance(chapter, (list, tuple)):
        return '\n'.join(_chapter_text(item) for item in chapter)
    return str(chapter or '')


def _split_chapters(text, chapters=None) -> list[str]:
    if chapters is not None:
        return [_chapter_text(c) for c in chapters] or ['']
    if isinstance(text, (list, tuple)):
        return [_chapter_text(c) for c in text] or ['']
    if isinstance(text, dict):
        return [_chapter_text(text)]
    text = str(text or '')
    parts, current = [], []
    lines = text.splitlines()
    for n, line in enumerate(lines):
        is_head = line.startswith('## ') or (line.strip().lower() == '[chapter]' and (n == 0 or not lines[n - 1].strip()))
        if is_head:
            if any(x.strip() for x in current):
                parts.append('\n'.join(current))
            current = []
            continue
        current.append(line)
    if any(x.strip() for x in current) or not parts:
        parts.append('\n'.join(current))
    return parts


def _mask_quotes(text: str):
    spans, masked = [], list(text)
    for m in QUOTE.finditer(text):
        inner = next(g for g in m.groups() if g is not None)
        start = m.start() + 1
        spans.append((m.start(), inner))
        for k in range(start, m.end() - 1):
            if masked[k] != '\n':
                masked[k] = ' '
    return spans, ''.join(masked)


def _split_paragraph(p: str):
    """[(start, end)] sentence spans of one paragraph. An ellipsis inside a line never ends a sentence."""
    out, start = [], 0
    for m in SENTENCE_END.finditer(p):
        chunk = p[start:m.start()]
        if ABBREVIATION.search(chunk):
            continue
        if (chunk.endswith('...') or chunk.endswith('…')) and '\n' not in m.group(1):
            continue
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(p)))
    return out


def sentences(text, chapters=None) -> list[Sentence]:
    """Every sentence of the script, numbered across chapters (Sentence.i), with its quotes masked in .bare."""
    result, word_at = [], 0
    for ch, chapter in enumerate(_split_chapters(text, chapters)):
        chapter = chapter.replace('\r\n', '\n').replace('…', '...')
        paragraphs = [p for p in re.split(r'\n\s*\n', chapter) if p.strip()]
        first_in_chapter = True
        for p in paragraphs:
            spans, masked = _mask_quotes(p)
            pieces = [(a, b) for a, b in _split_paragraph(p) if p[a:b].strip()]
            for n, (a, b) in enumerate(pieces):
                lead = len(p[a:b]) - len(p[a:b].lstrip())
                s0, e0 = a + lead, a + len(p[a:b].rstrip())
                body = re.sub(r'\s+', ' ', p[s0:e0])
                bare = re.sub(r'\s+', ' ', masked[s0:e0])
                quoted = [inner for at, inner in spans if s0 <= at < e0]
                words = WORD.findall(body)
                result.append(Sentence(len(result), ch, body, words, quoted, word_at, bare, n == 0,
                                       first_in_chapter, n == len(pieces) - 1,
                                       p[e0:].split('\n', 1)[0].strip() == ''))
                word_at += len(words)
                first_in_chapter = False
    return result


def from_srt(path_or_text) -> str:
    """SRT cues -> plain narration (index lines, timestamps and blank lines dropped; cues joined with spaces)."""
    raw = _read_maybe_path(path_or_text)
    keep = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.isdigit() or '-->' in s:
            continue
        keep.append(s)
    return re.sub(r'\s+', ' ', ' '.join(keep)).strip()


def srt_minutes(path_or_text) -> float | None:
    """Spoken length of an SRT in minutes (its last cue's end time), or None."""
    raw = _read_maybe_path(path_or_text)
    stamps = re.findall(r'-->\s*(\d+):(\d+):(\d+)[,.](\d+)', raw)
    if not stamps:
        return None
    h, m, s, ms = (int(x) for x in stamps[-1])
    return round((h * 3600 + m * 60 + s + ms / 1000) / 60, 3)


def _read_maybe_path(path_or_text) -> str:
    if isinstance(path_or_text, Path):
        return path_or_text.read_text(encoding='utf-8', errors='replace')
    text = str(path_or_text or '')
    if '\n' not in text and len(text) < 400 and text.lower().endswith('.srt'):
        try:
            return Path(text).read_text(encoding='utf-8', errors='replace')
        except OSError:
            return ''
    return text


# --------------------------------------------------------------------------------------------------------------
# Genre, thresholds, lexicons from data files
# --------------------------------------------------------------------------------------------------------------
def _genre(genre) -> tuple[str, dict, dict]:
    data = _load_json(HERE / 'genres.json') or {}
    cards = data.get('genres') or {}
    key = str(genre or 'fear')
    if key not in cards:
        defaults = data.get('defaults') or {'fear': 'unsolved_mystery', 'explainer': 'explainer'}
        key = defaults.get(key, defaults.get('explainer', 'explainer') if key != 'fear' else 'unsolved_mystery')
    card = cards.get(key) or {'parent': 'fear' if key in ('fear', 'unsolved_mystery') else 'explainer'}
    return key, card, data.get('checker_defaults') or {}


def _clamp_threshold(name, value):
    bound = BOUNDS.get(name)
    if bound is None or value is None:
        return value
    try:
        if isinstance(bound[0], tuple):
            lo, hi = list(value)[:2]
            return [_clamp(float(lo), *bound[0]), _clamp(float(hi), *bound[1])]
        return _clamp(float(value), *bound)
    except (TypeError, ValueError):
        return None


def thresholds_for(genre='fear', override=None) -> dict:
    """The effective thresholds: defaults -> genres.json -> genre card -> lessons.json -> override, all clamped."""
    _, card, base = _genre(genre)
    lessons = _load_json(DATA / 'lessons.json') or {}
    merged = dict(DEFAULTS)
    for layer in (base, card.get('checker') or {}, lessons.get('thresholds') or {}, override or {}):
        if not isinstance(layer, dict):
            continue
        for name, value in layer.items():
            if name in DEFAULTS:
                fixed = _clamp_threshold(name, value)
                if fixed is not None:
                    merged[name] = fixed
    return merged


def _signposts() -> list[str]:
    data = _load_json(DATA / 'signposts.json')
    items = data.get('items', data.get('signposts', [])) if isinstance(data, dict) else data or []
    phrases = list(SIGNPOSTS_BASE)
    for item in items:
        text = item.get('text') if isinstance(item, dict) else item
        if isinstance(text, str) and text.strip():
            phrases.append(text)
    out, seen = [], set()
    for p in phrases:
        n = _norm(p)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return sorted(out, key=len, reverse=True)


def _example_texts() -> list[str]:
    """Texts of the example library: data/examples.json (text / after / lines) and any youtuber/examples/ files."""
    texts = []

    def take(item):
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict):
            for key in ('text', 'after'):
                if isinstance(item.get(key), str):
                    texts.append(item[key])
            if isinstance(item.get('lines'), list):
                texts.append(' '.join(_segment_text(x) for x in item['lines']))
        elif isinstance(item, list):
            for x in item:
                take(x)

    data = _load_json(DATA / 'examples.json')
    take(data.get('items', []) if isinstance(data, dict) else data or [])
    folder = HERE / 'examples'
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if path.suffix == '.json':
                value = _load_json(path)
                for part in value.values() if isinstance(value, dict) else [value or []]:
                    if isinstance(part, list):  # items, cold_opens, reveal_setups, pattern_interrupts, passages
                        take(part)
            elif path.suffix in ('.txt', '.md'):
                try:
                    texts.append(path.read_text(encoding='utf-8'))
                except OSError:
                    pass
    return [t for t in texts if t and t.strip()]


def _shingles(words: list[str], n: int) -> set[tuple]:
    return {tuple(words[k:k + n]) for k in range(len(words) - n + 1)}


def _strip_for_shingles(text: str, signposts: list[str]) -> list[str]:
    _, masked = _mask_quotes(text.replace('…', '...'))
    norm = ' ' + _norm(masked) + ' '
    for phrase in signposts:
        norm = norm.replace(' ' + phrase + ' ', ' | ')
    return norm.split()


_EX_CACHE: dict = {}


def _example_shingles(texts: tuple, signposts: tuple) -> set:
    key = hash((texts, signposts))
    if key not in _EX_CACHE:
        grams = set()
        for text in texts:
            grams |= {g for g in _shingles(_strip_for_shingles(text, list(signposts)), 6) if _informative(g)}
        if len(_EX_CACHE) > 8:
            _EX_CACHE.clear()
        _EX_CACHE[key] = grams
    return _EX_CACHE[key]


def _informative(gram) -> bool:
    return sum(1 for w in gram if w not in STOPWORDS and w != '|') >= 2 and '|' not in gram


# --------------------------------------------------------------------------------------------------------------
# Per-sentence features
# --------------------------------------------------------------------------------------------------------------
def _all_features(S: list, signposts: list[str], genre_banned=None, allow=()) -> list[dict]:
    """Per-sentence features. Each pattern runs once over all sentences (joined by newlines) and its matches are
    mapped back with bisect: ~30 regex calls per script instead of ~30 per sentence."""
    offsets, pos = [], 0
    for s in S:
        offsets.append(pos)
        pos += len(s.bare) + 1
    joined = '\n'.join(s.bare for s in S)

    low = joined.lower().replace('’', "'")

    def per(name, pattern):
        out = [[] for _ in S]
        if pattern is None or not S:
            return out
        triggers = TRIGGERS.get(name)
        if triggers is not None and not any(t in low for t in triggers):
            return out
        for m in pattern.finditer(joined):
            out[bisect_right(offsets, m.start()) - 1].append(m)
        return out

    hits = {name: per(name, pattern) for name, pattern in (
        ('banned', BANNED), ('opener', BANNED_OPENER_M), ('construction', CONSTRUCTION_M), ('report', REPORT),
        ('passive', PASSIVE), ('hype', HYPE), ('scare', SCARE_ADJ), ('stock', STOCK), ('genre_banned', genre_banned),
        ('verdict', VERDICT), ('mood', MOOD), ('numerals', NUMERAL), ('cta', CTA), ('short_cta', SHORT_CTA),
        ('stall', STALL), ('end_signal', END_SIGNAL), ('read', READ_ALOUD), ('epithets', EPITHET),
        ('loop', LOOP_MARKER), ('time_jump', TIME_JUMP), ('and_then', AND_THEN_M), ('claimed', CLAIMED_ACTION),
        ('fun', FUN_TONE), ('guess', GUESS_FACT), ('in_scene', YOU_IN_SCENE), ('expect', EXPECT_SETUP))}
    neutral = [(m.start(), m.end()) for m in HYPE_NEUTRAL.finditer(joined)]  # "the county insane asylum" is a fact
    if neutral:
        hits['hype'] = [[m for m in row if not any(a <= m.start() and m.end() <= b for a, b in neutral)]
                        for row in hits['hype']]
    if allow:  # a genre's own terms (finance: leverage; history: realm) are not AI words there
        hits['banned'] = [[m for m in row if not m.group(0).lower().startswith(allow)] for row in hits['banned']]
    # "November 14th" is the spoken form the prompt asks for, not a numeral to spell out
    hits['numerals'] = [[m for m in row if not MONTH_BEFORE.search(joined, max(0, m.start() - 12), m.start())]
                        for row in hits['numerals']]
    out = []
    for k, s in enumerate(S):
        bare, text = s.bare, s.text
        nwords = len(s.words)
        spans = [(m.group(0), m.start(), m.end()) for m in WORD.finditer(bare)]
        raw_words = [w for w, _, _ in spans]
        words_bare = [w.lower().replace('’', "'") for w in raw_words]
        you = fp = contr = 0
        has_number = has_record = False
        has_name = False
        for n_w, (raw, w) in enumerate(zip(raw_words, words_bare)):
            if n_w and raw[:1].isupper() and raw != 'I':
                has_name = True
            base, _, suffix = w.partition("'")
            if base in YOU_WORDS:
                you += 1
            if raw == 'I' or raw.startswith(("I'", 'I’')) or base in FP_WORDS or w == "let's" or \
                    (base == 'us' and raw[:2] != 'US'):
                fp += 1
            if suffix and ((suffix == 't' and base.endswith('n')) or suffix in ('re', 've', 'll', 'd', 'm')
                           or (suffix == 's' and base in S_CONTRACTS)):
                contr += 1
            if base in NUMBER_SET:
                has_number = True
            if base in RECORD_SET:
                has_record = True
        if not has_record:
            lowered = bare.lower()
            has_record = any(phrase in lowered for phrase in RECORD_PHRASES)
        full, j = [], 0
        while j < len(spans):
            w1 = words_bare[j]
            w2 = words_bare[j + 1] if j + 1 < len(spans) else ''
            between = bare[spans[j][2]:spans[j + 1][1]] if w2 else ''
            hit = None
            if w1 == 'cannot':
                hit = (spans[j][1], spans[j][2])
            elif between == ' ' and ((w1, w2) in FULL_PAIRS or (
                    w1 in HAVE_SUBJECTS and w2 == 'have' and j + 2 < len(spans) and words_bare[j + 2] in HAVE_NEXT
                    and bare[spans[j + 1][2]:spans[j + 2][1]] == ' ')):
                hit = (spans[j][1], spans[j + 1][2])
            if hit is None:
                j += 1
                continue
            phrase, rest = bare[hit[0]:hit[1]], bare[hit[1]:]
            low_phrase = phrase.lower()
            fixable = low_phrase in AUTOFIX_CONTRACTIONS and nwords > 5 and _can_contract(phrase, bare[:hit[0]], rest)
            if fixable or low_phrase not in AUTOFIX_CONTRACTIONS or _can_contract(phrase, bare[:hit[0]], rest):
                full.append((phrase, fixable))
            j += 1 if w1 == 'cannot' else 2
        norm = ' '.join(words_bare)
        padded = ' ' + norm + ' '
        sp_unique = []
        for phrase in signposts:  # longest first: a long phrase hides the generic one inside it
            if ' ' + phrase + ' ' in padded and not any(phrase in q for q in sp_unique):
                sp_unique.append(phrase)
        shingle = padded
        for phrase in sp_unique:
            shingle = shingle.replace(' ' + phrase + ' ', ' | ')
        question = text.rstrip().rstrip('"”’)').endswith('?')
        punch = 0 < nwords <= 5
        starts_turn = (norm + ' ').startswith(TURN_START)
        opener = words_bare[0] if words_bare else ''
        substance = question or has_number or has_record or has_name or DIGIT.search(bare) is not None
        if opener in SO_NOW and not substance and not sp_unique:
            starts_turn = False  # a bare "So" or "Now" in front of a sentence turns nothing
        reveal = False
        at = bare.rfind('...')
        if 0 <= at < len(bare.rstrip()) - 3:
            reveal = 1 <= len(WORD.findall(bare[at + 3:])) <= REVEAL_WORDS
        first3, first5 = ' '.join(words_bare[:3]), ' '.join(words_bare[:5])
        has_digit = DIGIT.search(bare) is not None
        has_number = has_number or has_digit
        banned = [m.group(0) for m in hits['banned'][k]] + ['Additionally,' for _ in hits['opener'][k]]
        stock = [m.group(0) for m in hits['stock'][k]]
        stock += [m.group(0) for m in hits['genre_banned'][k] if m.group(0).lower() not in (x.lower() for x in stock)]
        out.append({
            'n': nwords, 'you': you, 'fp': fp, 'contr': contr,
            'full': full, 'question': question, 'punch': punch, 'signposts': sp_unique,
            'turn': question or punch or starts_turn or bool(sp_unique),
            'rehook_start': (norm + ' ').startswith(REHOOK_START) or (
                (opener in SO_NOW or has_record or bool(hits['time_jump'][k])) and substance and
                bool(contr or you or fp or nwords <= 8)),
            'opener': opener, 'claimed': [m.group(0) for m in hits['claimed'][k]],
            'fun': [m.group(0) for m in hits['fun'][k]], 'guess': [m.group(0) for m in hits['guess'][k]],
            'in_scene': [m.group(0) for m in hits['in_scene'][k]], 'expect': len(hits['expect'][k]),
            'reveal_buried': reveal and not s.ends_line,
            'and_then': bool(hits['and_then'][k]),
            'date_led': bool(DATE_LEAD3.search(first3) or DATE_STAMP5.search(first5)),
            'ellipses': bare.count('...'), 'reveal': reveal,
            'ends_ellipsis': bare.rstrip().rstrip('"”’)').endswith('...'), 'banned': banned,
            'construction': [m.group(0) for m in hits['construction'][k]],
            'report': [m.group(0) for m in hits['report'][k]], 'passive': [m.group(0) for m in hits['passive'][k]],
            'hype': [m.group(0) for m in hits['hype'][k]], 'scare': [m.group(0) for m in hits['scare'][k]],
            'stock': stock, 'verdict': bool(hits['verdict'][k]),
            'mood': bool(hits['mood'][k]) and not has_number and not has_name and not has_record,
            'numerals': [m.group(0) for m in hits['numerals'][k]], 'cta': bool(hits['cta'][k]),
            'short_cta': [m.group(0) for m in hits['short_cta'][k]], 'stall': [m.group(0) for m in hits['stall'][k]],
            'end_signal': [m.group(0) for m in hits['end_signal'][k]],
            'read_aloud': bool(hits['read'][k]) or bare.count(',') >= 3,
            'pronoun_first': (s.para_first or s.chapter_first) and bool(PRONOUN_FIRST.search(bare)),
            'epithets': [m.group(0).lower() for m in hits['epithets'][k]], 'record': has_record,
            'has_name': has_name, 'has_number': has_number,
            'loop_marker': bool(hits['loop'][k]), 'time_jump': bool(hits['time_jump'][k]),
            'words_bare': words_bare, 'shingle': shingle.split(),
        })
    return out


# --------------------------------------------------------------------------------------------------------------
# Evaluation of a sentence list
# --------------------------------------------------------------------------------------------------------------
def _units(S, F, chapter_ids):
    """Index lists per real chapter; an unsplit long text is cut into ~300-word pseudo-chapters."""
    by_chapter = {}
    for k, s in enumerate(S):
        by_chapter.setdefault(s.chapter, []).append(k)
    real = [by_chapter[c] for c in chapter_ids if c in by_chapter]
    if len(real) > 1:
        return real, True
    total = sum(F[k]['n'] for k in range(len(S)))
    if total <= 2 * PSEUDO_CHAPTER_WORDS:
        return [list(range(len(S)))], False
    pieces, current, count = [], [], 0
    for k in range(len(S)):
        current.append(k)
        count += F[k]['n']
        if count >= PSEUDO_CHAPTER_WORDS:
            pieces.append(current)
            current, count = [], 0
    if current:
        if pieces and count < PSEUDO_CHAPTER_WORDS / 2:
            pieces[-1].extend(current)
        else:
            pieces.append(current)
    return pieces, False


def _evaluate(S, F, kind, ctx, collect=True):
    """metrics, component scores, hard fails, per-sentence codes {k: {code: hint}}, failures."""
    th, fear = ctx['th'], ctx['fear']
    n_sent = len(S)
    N = sum(f['n'] for f in F)
    codes: dict[int, dict] = {}
    hard: list[dict] = []
    metrics: dict = {}
    sub: dict = {}  # metric -> (score 0-1, target text, hint)

    def flag(k, code, hint):
        if collect and 0 <= k < n_sent:
            codes.setdefault(k, {}).setdefault(code, hint)

    def add_hard(code, where, hint):
        if not any(h['code'] == code for h in hard):
            hard.append({'code': code, 'where': where, 'hint': hint})

    def sid(k):
        return f's{S[k].i}' if 0 <= k < n_sent else ''

    chapter_ids = sorted({s.chapter for s in S})
    units, real_chapters = _units(S, F, chapter_ids)
    per100 = (lambda x: 100.0 * x / N) if N else (lambda x: 0.0)
    small = N < 25
    rates_ok = N >= 80

    # ---- voice --------------------------------------------------------------------------------------------
    you_lo, you_hi = th['you_per_100w']
    you = sum(f['you'] for f in F)
    contr = sum(f['contr'] for f in F)
    full = sum(len(f['full']) for f in F)
    fp = sum(f['fp'] for f in F)
    metrics['words'] = N
    metrics['sentences'] = n_sent
    metrics['you_per_100w'] = per100(you)
    metrics['contractions_per_100w'] = per100(contr)
    metrics['contraction_ratio'] = contr / (contr + full) if (contr + full) else None
    metrics['first_person'] = fp
    plain_w = sum(f['n'] for f in F if not (f['you'] or f['fp'] or f['contr'] or f['question'] or f['turn']))
    metrics['plain_share'] = plain_w / N if N else 0.0
    first75 = [k for k in range(n_sent) if S[k].start_word - S[0].start_word < 75]
    metrics['you_first_75w'] = int(any(F[k]['you'] for k in first75))
    unit_you = [sum(F[k]['you'] for k in u) for u in units if sum(F[k]['n'] for k in u) >= 120]
    metrics['you_per_chapter_min'] = min(unit_you) if unit_you else None
    for u in units:
        if sum(F[k]['n'] for k in u) >= 120 and not any(F[k]['you'] for k in u):
            flag(u[0], 'NO_YOU_CHAPTER', "speak to the viewer once here ('you'd think...', 'here's what you need "
                                        "to know')")
    if kind == 'short':
        s_you = _up(metrics['you_per_100w'], 0.5, 1.5)
    else:
        address = metrics['you_per_100w'] + 0.5 * per100(fp)  # "I" and "we" are talking to the viewer too
        s_you = min(_up(address, 0.3 * you_lo / 1.0, you_lo),
                    _down(metrics['you_per_100w'], you_hi, you_hi + 2.0))
    cmin = th['contractions_per_100w_min']
    s_con = _up(metrics['contractions_per_100w'], 0.4 * cmin, cmin)
    rmin = th['contraction_ratio_min']
    s_ratio = _up(metrics['contraction_ratio'], 0.5 * rmin, rmin)
    if kind == 'long':
        s_fp = _up(fp, 0, th['first_person_min'])
    elif kind == 'short' or N < 150:
        s_fp = None
    else:
        s_fp = _up(fp, 0, 1)
    s_y75 = float(metrics['you_first_75w']) if kind in ('long', 'opening', 'short') else None
    sub['you_per_100w'] = (s_you, f'>= {you_lo} and <= {you_hi}',
                           "talk to the viewer: 'you'd think...', 'here's what you need to know'")
    sub['contractions_per_100w'] = (s_con, f'>= {cmin}', "contract it: 'didn't', 'it's', 'they're'")
    sub['contraction_ratio'] = (s_ratio, f'>= {rmin}', 'use the contracted form unless it is emphasis')
    sub['first_person'] = (s_fp, f'>= {th["first_person_min"]}', "let the narrator in: 'I', 'we', 'let's'")
    sub['you_first_75w'] = (s_y75, '1', "say 'you' in the first 75 words")
    for k, f in enumerate(F):
        unfixed = [w for w, fixable in f['full']]
        if unfixed and f['n'] > 5:
            flag(k, 'NO_CONTRACTION', f"contract it: '{unfixed[0]}' -> "
                                      f"'{AUTOFIX_CONTRACTIONS.get(unfixed[0].lower(), 'the short form')}'")
    if N >= 120 and metrics['plain_share'] >= 0.75 and not (
            metrics['you_per_100w'] < 0.3 and metrics['contractions_per_100w'] < 0.8):
        add_hard('DOCUMENTARY', 'all', f"reads like a documentary with a few viewer lines added: "
                                       f"{100 * metrics['plain_share']:.0f}% of the words sit in sentences with no 'you', "
                                       "no 'I/we', no contraction, no question and no turn; rewrite the fact "
                                       "sentences themselves in the talking voice")
    if not small and N >= 60 and metrics['you_per_100w'] < 0.3 and metrics['contractions_per_100w'] < 0.8:
        add_hard('DOCUMENTARY', 'all', f"reads like a documentary: {metrics['you_per_100w']:.1f} 'you' and "
                                       f"{metrics['contractions_per_100w']:.1f} contractions per 100 words; talk to "
                                       "the viewer, use contractions, keep every fact")

    # ---- spine: turns, questions, signposts, dates, pauses -------------------------------------------------
    turns = sum(1 for f in F if f['turn'])
    gap_max_allowed = th['words_between_turns_max']
    gap, gaps, flagged_gap, fact_run = 0, [], False, 0
    for k, f in enumerate(F):
        if f['turn']:
            gaps.append(gap)
            gap, flagged_gap = 0, False
        else:
            gap += f['n']
            if gap > gap_max_allowed and not flagged_gap:
                flag(k, 'NO_TURN', "add a turn here: a question, a 'but', or a short punch line")
                flagged_gap = True
        plain = not (f['turn'] or f['you'] or f['question'])
        fact_run = fact_run + 1 if plain else 0
        if fact_run == 5:
            flag(k, 'FACT_RUN', "link with 'but' or 'so'; never a list of facts")
    gaps.append(gap)
    metrics['turns'] = turns
    metrics['turn_gap_mean_w'] = N / turns if turns else float(N)
    metrics['turn_gap_max_w'] = max(gaps) if gaps else 0
    metrics['turn_gap_max_s'] = round(60.0 * metrics['turn_gap_max_w'] / ctx['wpm'], 1)
    questions = sum(1 for f in F if f['question'])
    metrics['questions_per_300w'] = 300.0 * questions / N if N else 0.0
    pairs = 0
    for k in range(1, n_sent):
        if F[k]['question'] and F[k - 1]['question']:
            pairs += 1
            flag(k, 'Q_PAIR', 'never two questions in a row; answer the first or cut one')
    metrics['question_pairs'] = pairs
    and_then = sum(1 for f in F if f['and_then'])
    metrics['and_then_per_500w'] = 500.0 * and_then / N if N else 0.0
    for k, f in enumerate(F):
        if f['and_then']:
            flag(k, 'AND_THEN', "link with 'but' or 'so' instead of 'and then'")
    minutes_est = N / ctx['wpm'] if N else 0.0
    metrics['minutes_estimate'] = minutes_est
    metrics['turns_per_min'] = turns / minutes_est if minutes_est else 0.0
    metrics['questions_per_min'] = questions / minutes_est if minutes_est else 0.0
    if ctx.get('minutes'):
        metrics['wpm_estimate'] = N / float(ctx['minutes'])
    # signposts
    unit_sp = [sum(len(F[k]['signposts']) for k in u) for u in units]
    body = units[1:-1] if real_chapters and len(units) > 2 else units
    body_sp = [sum(len(F[k]['signposts']) for k in u) for u in body if sum(F[k]['n'] for k in u) >= 120]
    metrics['signposts'] = sum(unit_sp)
    metrics['signposts_per_chapter_min'] = min(body_sp) if body_sp else None
    used = Counter(p for f in F for p in f['signposts'])
    metrics['signpost_repeats'] = sum(c - 1 for c in used.values() if c > 1)
    seen_sp = set()
    for k, f in enumerate(F):
        for p in f['signposts']:
            if p in seen_sp:
                flag(k, 'SIGNPOST_REPEAT', f"'{p}' is already used; pick another signpost")
            seen_sp.add(p)
    positions = [S[k].start_word for k, f in enumerate(F) for _ in f['signposts']]
    dens, lo = 0, 0
    for hi in range(len(positions)):
        while positions[hi] - positions[lo] >= 150:
            lo += 1
        dens = max(dens, hi - lo + 1)
    metrics['signposts_per_150w_max'] = dens
    # dates
    date_led = [bool(f['date_led']) for f in F]
    metrics['date_led_share'] = sum(date_led) / n_sent if n_sent else 0.0
    run = best = 0
    for k, d in enumerate(date_led):
        run = run + 1 if d else 0
        best = max(best, run)
        if d and (run >= 2 or metrics['date_led_share'] > 0.08) and k > 0:
            flag(k, 'DATE_LEAD', "don't lead with the date; lead with the action and tuck the date in")
    metrics['date_led_run'] = best
    # pauses
    reveals = []
    for k, f in enumerate(F):
        r = f['reveal'] or (f['ends_ellipsis'] and k + 1 < n_sent and F[k + 1]['n'] <= REVEAL_WORDS)
        reveals.append(r)
    metrics['reveal_pauses'] = sum(reveals)
    ellipses = sum(f['ellipses'] for f in F)
    metrics['ellipsis_per_120w'] = 120.0 * ellipses / N if N else 0.0
    if metrics['ellipsis_per_120w'] > th['ellipsis_per_120w_max'] and N >= 120:
        for k, f in enumerate(F):
            if f['ellipses']:
                flag(k, 'PAUSE_OVERUSE', "too many '...' pauses; keep one for the real reveal")
    need = [u for u in units if sum(F[k]['n'] for k in u) >= 150]
    if kind == 'short':
        s_rev = 1.0 if any(reveals) else 0.0
    elif need:
        s_rev = sum(1 for u in need if any(reveals[k] for k in u)) / len(need)
    else:
        s_rev = None
    payoffs = [_norm(b.get('payoff_line') or '') for b in (ctx.get('plan') or {}).get('chill_beats') or []
               if isinstance(b, dict)]
    for k, s in enumerate(S):
        n = _norm(s.text)
        if n and any(p and (p in n or n in p) and len(n.split()) >= 3 for p in payoffs):
            prev = range(max(0, k - 2), k)
            if not any(F[j]['ellipses'] or S[j].ends_paragraph for j in prev):
                flag(k, 'REVEAL_FLAT', "setup line, then '...', then the reveal in 6 words or fewer")
    # rehooks
    rehooks = []
    if real_chapters:
        for u in units[1:]:
            first2 = u[:2]
            ok = any(F[k]['question'] or F[k]['rehook_start'] or F[k]['signposts'] for k in first2)
            loops = ctx.get('loops') or []
            if not ok and loops:
                terms = _content(sum((F[k]['words_bare'] for k in first2), []))
                ok = any(len(terms & lp) >= max(1, 0.4 * len(lp)) for lp in loops)
            rehooks.append(ok)
            if not ok:
                flag(u[0], 'MISSING_REHOOK', "open this chapter with the live question in new words, a "
                                             "'remember...' callback, the stakes, or a new piece of evidence")
    elif kind in ('chapter', 'ending') and n_sent:
        first2 = list(range(min(2, n_sent)))
        ok = any(F[k]['question'] or F[k]['rehook_start'] or F[k]['signposts'] for k in first2)
        loops = ctx.get('loops') or []
        if not ok and loops:
            terms = _content(sum((F[k]['words_bare'] for k in first2), []))
            ok = any(len(terms & lp) >= max(1, 0.4 * len(lp)) for lp in loops)
        rehooks.append(ok)
        if not ok:
            flag(0, 'MISSING_REHOOK', "open this chapter with the live question in new words, a 'remember...' "
                                      "callback, the stakes, or a new piece of evidence")
    metrics['rehook_share'] = sum(rehooks) / len(rehooks) if rehooks else None
    for k, f in enumerate(F):
        if f['stall']:
            flag(k, 'STALL', "tell the story; never talk about the video")
            add_hard('STALL', sid(k), f"'{f['stall'][0]}': tell the story; never talk about the video")

    tmax = gap_max_allowed
    tmean_target = 110.0 * tmax / 160.0
    sub['turn_gap_max_w'] = (_down(metrics['turn_gap_max_w'], tmax, tmax + 60) if not small else None, f'<= {tmax}',
                             "add a question, a 'but' or a short punch at least every ~100 words")
    sub['questions_per_300w'] = (
        min(_up(metrics['questions_per_300w'], 0.3 * th['questions_per_300w_min'], th['questions_per_300w_min']),
            _down(pairs, 0, 2)) if rates_ok and (N >= 250 or kind == 'long' or (kind == 'short' and questions)) else None,
        f">= {th['questions_per_300w_min']}", 'ask the viewer one real question every 150-300 words')
    sp_parts = [x for x in (_down(metrics['signpost_repeats'], 0, 2),
                            _down(dens, 1, 3)) if x is not None]
    sub['signposts'] = (sum(sp_parts) / len(sp_parts) if sp_parts and not small else None, 'never repeated, <= 1 per 150 words',
                        'use a signpost once, or skip it when the chapter does not need one')
    sub['date_led_share'] = (min(_down(metrics['date_led_share'], 0.08, 0.15), _down(best, 2, 4))
                             if n_sent >= 4 else None, '<= 0.08',
                             'lead with the action, not the date')
    sub['turn_gap_mean_w'] = (min(_down(metrics['turn_gap_mean_w'], tmean_target, tmax),
                                  _down(metrics['and_then_per_500w'], 1, 3) if N >= 300 else 1.0)
                              if rates_ok else None,
                              f'<= {round(tmean_target)}', 'more turns; fewer "and then" links')
    sub['reveal_pauses'] = (s_rev, '>= 1 per chapter', "setup line, then '...', then the reveal in 6 words or fewer")
    if real_chapters or kind in ('chapter', 'ending'):
        sub['rehook_share'] = (metrics['rehook_share'] if kind == 'long' else None, '1.0',
                               'open each chapter with a re-hook')

    # ---- tics: a device that works once and grates when every line uses it -----------------------------------
    openers = 0
    for u in units:
        starts = [F[k]['opener'] in SO_NOW for k in u]
        openers += sum(starts)
        crowded = len(u) >= 8 and sum(starts) >= 3 and sum(starts) > len(u) / 6
        for n, k in enumerate(u):
            if starts[n] and (crowded or (n and starts[n - 1])):
                flag(k, 'OPENER_TIC', "too many sentences start with 'So' or 'Now'; start on the person or the fact")
    if real_chapters:
        for before, after in zip(units, units[1:]):
            word = F[after[0]]['opener']
            if word in SO_NOW and word == F[before[0]]['opener']:
                flag(after[0], 'OPENER_TIC', f"two chapters in a row open on '{word}'; open this one another way")
    metrics['so_now_share'] = openers / n_sent if n_sent else 0.0
    metrics['expect_setups'] = sum(f['expect'] for f in F)
    seen_expect = 0
    for k, f in enumerate(F):
        if f['expect']:
            seen_expect += 1
            if seen_expect > 1:
                flag(k, 'EXPECT_TIC', "a second 'you'd think/expect' set-up; let the fact set its own expectation")
        if f['guess'] and fear:
            flag(k, 'GUESS_FACT', "don't quiz the viewer on a fact you're about to give; just give it")
        if f['in_scene']:
            flag(k, 'YOU_IN_SCENE', "'you' is the viewer today, never someone in the room; cut it")
        if f['reveal_buried'] and ctx.get('lined'):
            flag(k, 'REVEAL_NOT_LAST', 'end the line on the reveal and start a new line, or the voice shortens the pause')
        if f['claimed']:
            flag(k, 'CLAIMED_ACTION', f"'{f['claimed'][0]}': never claim research or visits; state the fact itself")
            add_hard('CLAIMED_ACTION', sid(k), f"'{f['claimed'][0]}': the narrator never claims to have read, counted or "
                                               "visited anything; state what the record says")
        if f['fun'] and fear:
            flag(k, 'FUN_TONE', f"'{f['fun'][0]}': never amused about a real person's death")
            add_hard('FUN_TONE', sid(k), f"'{f['fun'][0]}': never amused in a fear story; say it plainly")
    metrics['guess_questions'] = sum(1 for f in F if f['guess']) if fear else 0
    metrics['you_in_scene'] = sum(1 for f in F if f['in_scene'])
    metrics['words_per_question'] = N / questions if questions else None
    over = [_down(metrics['so_now_share'], 1 / 6, 1 / 3) if n_sent >= 8 else 1.0,
            _down(metrics['expect_setups'], 1, 4), _down(metrics['guess_questions'], 0, 3),
            _down(metrics['you_in_scene'], 0, 3)]
    if N >= 180 and kind != 'short':
        over.append(_down(100.0 * questions / N, 100 / 90, 100 / 45))  # more than one question every 90 words
    metrics['overdone'] = min(over)

    # ---- rhythm -------------------------------------------------------------------------------------------
    lens = [f['n'] for f in F if f['n']]
    mean = sum(lens) / len(lens) if lens else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in lens) / len(lens)) if lens else 0.0
    metrics['sentence_mean'] = mean
    metrics['sentence_sd'] = sd
    metrics['sentence_cv'] = sd / mean if mean else 0.0
    metrics['sentence_max'] = max(lens) if lens else 0
    metrics['punch_share'] = sum(1 for x in lens if x <= 5) / len(lens) if lens else 0.0
    runs, start = 0, 0
    for k in range(n_sent):
        while start < k and (max(F[j]['n'] for j in range(start, k + 1)) -
                             min(F[j]['n'] for j in range(start, k + 1))) > 4:
            start += 1
        if k - start + 1 == 4 and max(F[j]['n'] for j in range(start, k + 1)) > 6:  # "No oars. No rope." is a style
            runs += 1
            flag(k, 'UNIFORM', 'break the rhythm: one 3-word punch or one longer line')
    metrics['uniform_runs'] = runs
    smax = th['sentence_max']
    for k, f in enumerate(F):
        if f['n'] > smax:
            flag(k, 'LONG', 'split into two sentences, one idea each')
        if f['read_aloud']:
            flag(k, 'READ_ALOUD', 'no semicolons or parentheses; say it in two breaths')
    lo_m, hi_m = th['sentence_mean']
    ok_rhythm = n_sent >= 4
    sub['sentence_sd'] = (_up(sd, th['sentence_sd_min'] - 1.0, th['sentence_sd_min']) if ok_rhythm else None,
                          f">= {th['sentence_sd_min']}", 'mix 3-word punches with 15-20-word lines')
    sub['sentence_mean'] = (_band(mean, lo_m, hi_m, lo_m - 2, hi_m + 4) if ok_rhythm else None,
                            f'{lo_m}-{hi_m}', 'aim for about 11 words a sentence')
    sub['uniform_runs'] = (_down(runs, 0, 3) if ok_rhythm else None, '0', 'vary sentence lengths')
    sub['sentence_max'] = (_down(metrics['sentence_max'], smax, smax + 10) if lens else None, f'<= {smax}',
                           'split the longest sentences')

    # ---- hook ---------------------------------------------------------------------------------------------
    hook_kind = kind in ('long', 'opening', 'short')
    first = S[0] if S else None
    metrics['first_words'] = F[0]['n'] if F else 0
    if first is not None and hook_kind:
        first_bare = first.bare  # quotes masked: a caller's "Hello?" is not a greeting
        metrics['date_first'] = bool(DATE_FIRST.search(first_bare))
        metrics['greeting'] = bool(GREETING.search(first_bare))
        if metrics['date_first']:
            add_hard('DATE_FIRST', 's%d' % first.i, 'open on the one strange detail; the date and place come by '
                                                    'sentence 2 or 3')
            flag(0, 'DATE_FIRST', "don't open on the date; open on the strange detail")
        elif DATE_WORDS.search(' '.join(first_bare.split()[:8])):
            flag(0, 'DATE_LEAD', 'the date comes in the first eight words; lead with the strange detail')
        if metrics['greeting']:
            add_hard('GREETING', 's%d' % first.i, 'no greeting: start inside the story')
            flag(0, 'GREETING', 'no greeting: start inside the story')
        fl_target, fl_fail = (12, 20) if kind == 'short' else (15, 25)
        if F[0]['n'] > fl_target:
            flag(0, 'FIRST_LONG', 'cut line 1 to the one strange detail, 15 words max')
        early = [k for k in range(n_sent) if S[k].start_word - S[0].start_word < 40]
        early_words = set()
        for k in early:
            early_words |= _content(F[k]['words_bare'])
        promise_terms = _content(_norm_words(ctx.get('title') or '') + _norm_words(ctx.get('thumbnail') or ''))
        metrics['promise_by_40w'] = bool(promise_terms & early_words) if promise_terms else None
        if metrics['promise_by_40w'] is False:
            flag(0, 'PROMISE_LATE', f"say '{sorted(promise_terms)[0]}' in the first 15 seconds")
        # A Short may keep its only question for the last line, or ask none and let its last line close the loop
        # (short_shape: straight, object_last, countdown); an opening asks before it leaves the hook (about 80 s).
        reach = 200 if kind == 'opening' else 120
        loop_idx = range(n_sent) if kind == 'short' else [
            k for k in range(n_sent) if S[k].start_word - S[0].start_word < reach]
        metrics['loop_by_120w'] = any(F[k]['question'] or F[k]['loop_marker'] for k in loop_idx) or (
            kind == 'short' and any(F[k]['ellipses'] for k in range(max(0, n_sent - 3), n_sent)))
        if not metrics['loop_by_120w']:
            flag(max(loop_idx) if loop_idx else 0, 'HOOK_NO_LOOP', 'end the hook on a concrete question')
        if fear and kind == 'opening':
            half = S[0].start_word + N / 2
            metrics['question_late'] = any(F[k]['question'] and S[k].start_word >= half for k in range(n_sent))
        s12 = ' '.join(S[k].text for k in range(min(2, n_sent)))
        if fear:
            metrics['date_place_by_s2'] = bool(DATE_WORDS.search(s12)) and bool(
                PLACE_NOUN.search(s12) or any(w[:1].isupper() for w in WORD.findall(s12)[1:]))
        cta75 = [k for k in range(n_sent) if S[k].start_word - S[0].start_word < 75 and F[k]['cta']]
        metrics['cta_early'] = bool(cta75)
        if cta75 and kind != 'short':
            add_hard('CTA_EARLY', sid(cta75[0]), 'no subscribe ask in the first 30 seconds')
            flag(cta75[0], 'CTA_EARLY', 'no subscribe ask in the first 30 seconds')
        sub['first_words'] = (_down(F[0]['n'], fl_target, fl_fail), f'<= {fl_target}',
                              'cut line 1 to the one strange detail')
        sub['promise_by_40w'] = (None if metrics['promise_by_40w'] is None else float(metrics['promise_by_40w']),
                                 'True', "say the title's promise in the first 15 seconds")
        sub['loop_by_120w'] = (float(metrics['loop_by_120w']), 'True', 'end the hook on a concrete question')
        sub['you_first_75w_hook'] = (float(metrics['you_first_75w']), '1', "say 'you' in the first 75 words")

    # ---- language -----------------------------------------------------------------------------------------
    banned = sum(len(f['banned']) for f in F)
    constr = sum(len(f['construction']) for f in F)
    report = sum(len(f['report']) for f in F)
    passive = sum(len(f['passive']) for f in F)
    hype = sum(len(f['hype']) for f in F)
    scare = sum(len(f['scare']) for f in F)
    stock = 0
    for k, f in enumerate(F):
        stock += len(f['stock'])
        if f['stock']:
            flag(k, 'STOCK', f"'{f['stock'][0]}' is a stock phrase; say the concrete fact instead")
    mood = sum(1 for f in F if f['mood'])
    metrics.update({'banned_words': banned, 'banned_constructions': constr,
                    'report_voice_per_1000w': 1000.0 * report / N if N else 0.0,
                    'passive_per_100w': per100(passive), 'hype': hype, 'scare_adjectives': scare,
                    'stock_phrases': stock, 'mood_filler_per_1000w': 1000.0 * mood / N if N else 0.0})
    epi = Counter(e for f in F for e in f['epithets'])
    metrics['epithets'] = sum(1 for c in epi.values() if c >= 3)
    for k, f in enumerate(F):
        if f['banned']:
            flag(k, 'AI_WORD', f"'{f['banned'][0]}' sounds like AI text; say it plainly")
        if f['construction']:
            flag(k, 'CONSTRUCTION', f"'{f['construction'][0].strip(', ')}' is an AI construction; cut it")
        if f['report']:
            hit = f['report'][0]
            alt = PLAIN_MAP.get(hit.lower())
            flag(k, 'REPORT_VOICE', f"'{hit}' reads like a report" + (f"; say '{alt}'" if alt else
                                                                      '; say it like a person'))
        if f['passive']:
            flag(k, 'PASSIVE', f"'{f['passive'][0]}': active voice only if the source says who did it")
        if f['hype']:
            flag(k, 'HYPE', f"'{f['hype'][0]}': no hype words; let the fact do it")
        if f['mood']:
            flag(k, 'MOOD_FILLER', 'mood line with no fact; replace it with a real detail or cut it')
        if any(epi[e] >= 3 for e in f['epithets']):
            flag(k, 'EPITHET', 'use the name or he/she, not a rotating epithet')
        if f['numerals']:
            flag(k, 'NUMERAL', f"'{f['numerals'][0]}': say it as spoken")
        if f['pronoun_first']:
            flag(k, 'PRONOUN_FIRST', 'name the person before any pronoun at the start of a scene')
    if scare > th['scare_adjectives_max']:
        for k, f in enumerate(F):
            if f['scare']:
                flag(k, 'SCARE_ADJ', f"'{f['scare'][0]}': show what was seen or heard instead")
    if fear and hype:
        k = next(k for k, f in enumerate(F) if f['hype'])
        add_hard('HYPE', sid(k), f"'{F[k]['hype'][0]}': no hype words in fear videos")
    for u in units:
        if len({w.lower()[:5] for k in u for w in F[k]['banned']}) >= 2:  # two different words, not one twice
            k = next(k for k in u if F[k]['banned'])
            add_hard('AI_WORDS', sid(k), 'two or more AI words in one chapter: ' +
                     ', '.join(sorted({w for j in u for w in F[j]['banned']}))[:120])
            break
    # repeats inside the text, and against earlier scripts (owner rule: scripts never repeat)
    seen8, rep_self, seen_full = {}, 0, {}
    sp = ctx['signposts']
    for k, s in enumerate(S):
        words = F[k]['shingle']
        hit = False
        for g in _shingles(words, 8):
            if not _informative(g):
                continue
            if g in seen8 and seen8[g] != k:
                hit = True
            seen8.setdefault(g, k)
        full_norm = ' '.join(w for w in words if w != '|')
        if len(full_norm.split()) >= 5:
            if full_norm in seen_full:
                hit = True
            seen_full.setdefault(full_norm, k)
        if hit:
            rep_self += 1
            flag(k, 'REPEAT_SELF', 'this repeats an earlier line; say it in new words or cut it')
    metrics['repeat_self'] = rep_self
    prev = ctx['previous8']
    rep_prev, all8, hit8, first_prev = 0, 0, 0, -1
    if prev:
        for k, s in enumerate(S):
            grams = [g for g in _shingles(F[k]['shingle'], 8) if _informative(g)]
            all8 += len(grams)
            found = sum(1 for g in grams if g in prev)
            hit8 += found
            if found:
                rep_prev += 1
                first_prev = k if first_prev < 0 else first_prev
                flag(k, 'REPEAT_PREVIOUS', 'this line is in an earlier script; write it fresh')
        metrics['repeat_previous'] = rep_prev
        metrics['previous_overlap'] = hit8 / all8 if all8 else 0.0
        if rep_prev >= 2 or (rep_prev and metrics['previous_overlap'] >= 0.25):
            add_hard('REPEATS_PREVIOUS', sid(first_prev), f'{rep_prev} lines repeat earlier scripts; scripts never repeat')
    else:
        metrics['repeat_previous'] = 0
    # honesty and copying
    src = ctx['sources_norm']
    invented, unverified = [], []
    for k, s in enumerate(S):
        for q in s.quoted_spans:
            qn = _norm(q)
            if len(qn.split()) < 3:
                continue
            if src is None:
                unverified.append(k)
                flag(k, 'QUOTE_UNVERIFIED', 'check this quote against the source, word for word')
            elif qn not in src:
                invented.append(k)
                flag(k, 'INVENTED_QUOTE', 'remove the quotation marks and paraphrase with attribution, or quote '
                                          'the source exactly')
    metrics['invented_quotes'] = len(invented)
    metrics['unverified_quotes'] = len(unverified)
    if invented:
        add_hard('INVENTED_QUOTE', sid(invented[0]), 'a quote is not in the sources: paraphrase it, or quote exactly')
    ex6 = ctx['examples6']
    copied = []
    if ex6:
        for k, s in enumerate(S):
            grams = _shingles(F[k]['shingle'], 6)
            if any(g in ex6 for g in grams if _informative(g)):
                copied.append(k)
                flag(k, 'COPIED_EXAMPLE', 'examples are for rhythm only; write this line fresh')
    metrics['copied_example'] = len(copied)
    if copied:
        add_hard('COPIED_EXAMPLE', sid(copied[0]), 'a line copies the example library; write it fresh')
    figures: dict = {}
    for s in S:
        for num, noun in FIGURE.findall(s.bare):
            figures.setdefault(noun.lower(), set()).add(num.lower())
    metrics['figure_conflict'] = sorted(noun for noun, nums in figures.items() if len(nums) > 1)

    lang1 = [x for x in (_down(banned, 0, 3), _down(constr, 1, 3)) if x is not None]
    lang2 = [_down(metrics['report_voice_per_1000w'], 2, 8), _down(metrics['passive_per_100w'], 0.5, 1.5)]
    lang3 = [_down(hype, 0, 2), _down(stock, 0, 2), _down(metrics['mood_filler_per_1000w'], 1, 4),
             _down(scare, th['scare_adjectives_max'], th['scare_adjectives_max'] + 2), _down(rep_self, 0, 3),
             _down(metrics['ellipsis_per_120w'], th['ellipsis_per_120w_max'], th['ellipsis_per_120w_max'] + 0.5)
             if N >= 120 else 1.0, _down(metrics['epithets'], 0, 2)]
    sub['banned'] = (sum(lang1) / len(lang1), '0', 'cut AI words and constructions')
    sub['report_voice'] = (lang2[0] if not small else None, '<= 2 per 1000w', 'say it like a person; no report wording')
    sub['passive'] = (lang2[1] if not small else None, '<= 0.5 per 100w', 'active voice where the source names who did it')
    sub['overdone'] = (metrics['overdone'] if not small else None, 'no tic used too often',
                       'too many devices: cut So/Now openers, questions or repeated set-ups')
    sub['hype_stock_mood'] = (sum(lang3) / len(lang3), '0', 'no hype, stock phrases, mood filler or repeats')

    # ---- ending -------------------------------------------------------------------------------------------
    last_unit = units[-1] if units else []
    if kind in ('long', 'ending') and n_sent:
        sig = [k for k in last_unit if F[k]['end_signal']]
        metrics['end_signal'] = bool(sig)
        if sig:
            add_hard('END_SIGNAL', sid(sig[0]), "never announce the end ('in conclusion'); land the payoff and stop")
            flag(sig[0], 'END_SIGNAL', "never announce the end; land the payoff and stop")
        if fear:
            ver = [k for k in last_unit if F[k]['verdict']]
            if ver:
                add_hard('VERDICT', sid(ver[0]), "no 'remains a mystery' verdict: one honest status line, then the "
                                                 "hook's detail")
                flag(ver[0], 'VERDICT', "end on the hook's concrete detail, not a verdict cliche")
        hook_words = ctx.get('hook_words')
        if kind == 'long':
            early = [k for k in range(n_sent) if S[k].start_word - S[0].start_word < 40]
            hook_words = set()
            for k in early:
                hook_words |= _content(F[k]['words_bare'])
        end_from = S[-1].start_word + F[-1]['n'] - 80
        late = set()
        for k in range(n_sent):
            if S[k].start_word + F[k]['n'] > end_from:
                late |= _content(F[k]['words_bare'])
        metrics['callback'] = bool(hook_words & late) if hook_words else None
        if metrics['callback'] is False:
            flag(n_sent - 1, 'NO_CALLBACK', "bring back one concrete detail from the hook in the last lines")
        metrics['last_words'] = F[-1]['n']
        last3 = sum(1 for k in range(max(0, n_sent - 3), n_sent) if F[k]['question'])
        metrics['end_questions'] = last3
        allowed = 1 if ctx['end_question'] else 0
        sub['callback'] = (None if metrics['callback'] is None else float(metrics['callback']), 'True',
                           "bring back the hook's detail at the end")
        sub['end_signal'] = (0.0 if sig else 1.0, 'False', "don't announce the end")
        sub['last_words'] = (_down(F[-1]['n'], 12, 22), '<= 12', 'keep the last line short')
        sub['end_questions'] = (_down(last3, allowed, allowed + 1), f'<= {allowed}', 'at most one closing question')
    elif kind == 'chapter' and n_sent:
        f = F[-1]
        ok = f['has_number'] or f['has_name'] or f['record'] or f['question'] or any(
            reveals[j] or F[j]['ellipses'] for j in range(max(0, n_sent - 2), n_sent))  # or it lands on a reveal
        metrics['ends_on_fact'] = bool(ok)
        sub['ends_on_fact'] = (float(ok), 'True', 'end the chapter on a new fact or a question')
    elif kind == 'opening' and n_sent:
        late = metrics.get('question_late')
        sub['question_late'] = (None if late is None else float(late), 'True',
                                'close the hook on a concrete question, then leave by the hook_exit you were given')
    elif kind == 'short' and n_sent:
        lines = ctx.get('short_lines') or [s.text for s in S]
        lw = [len(WORD.findall(x)) for x in lines]
        metrics['lines'] = len(lines)
        loop_back = bool(_content(_norm_words(lines[0])) & _content(_norm_words(lines[-1]))) if lines else False
        reveal_last = any(F[k]['turn'] or F[k]['ellipses'] for k in range(max(0, n_sent - 2), n_sent))
        metrics['loop_back'] = loop_back
        metrics['reveal_last'] = reveal_last
        bad_len = [n for n in lw if n < 4 or n > 16]
        seconds = ctx.get('seconds')
        if seconds:
            lo_n, hi_n = SHORT_SCENES.get(int(seconds), (round(seconds / 4.3) - 2, round(seconds / 4.3) + 2))
            count_ok = lo_n <= len(lines) <= hi_n
        else:
            count_ok = True
        metrics['line_count_ok'] = count_ok
        if not loop_back:
            flag(n_sent - 1, 'NO_LOOP_BACK', 'echo line 1 in the last line so the replay loops')
        if bad_len:
            for k, s in enumerate(S):
                if F[k]['n'] > 16:
                    flag(k, 'LINE_LEN', 'one scene line: 4-16 words')
        sub['loop_back'] = (float(loop_back), 'True', 'echo line 1 in the last line')
        sub['reveal_last'] = (float(reveal_last), 'True', 'save the reveal or the honest unknown for last')
        sub['lines_shape'] = (float(count_ok and not bad_len), 'True', 'one 4-16-word line per scene')
        series_next = bool((ctx.get('plan') or {}).get('series_next'))
        for k, f in enumerate(F):
            hits = [h for h in f['short_cta'] if not (series_next and PART_TWO.fullmatch(h))]
            if hits:
                add_hard('SHORT_CTA', sid(k), f"'{hits[0]}': no calls to action in Shorts")
                flag(k, 'SHORT_CTA', 'no calls to action in Shorts')

    # ---- calls to action (long) ---------------------------------------------------------------------------
    cta = [k for k, f in enumerate(F) if f['cta']]
    metrics['subscribe_mentions'] = len(cta)
    if kind == 'long' and N:
        if len(cta) > 2:
            for k in cta[2:]:
                flag(k, 'CTA_COUNT', 'at most two asks per video')
        for k in cta:
            pos = (S[k].start_word - S[0].start_word) / N
            if 75 <= S[k].start_word - S[0].start_word and not (0.30 <= pos <= 0.55) and pos < 0.85:
                flag(k, 'CTA_POSITION', 'put the one mid-video ask right after the first payoff (30-55% in)')
            if k + 1 < n_sent and reveals[k + 1]:
                flag(k, 'CTA_REVEAL', 'never ask between a setup and its reveal')

    # ---- length -------------------------------------------------------------------------------------------
    target = ctx.get('target_words')
    if target:
        dev = (N - target) / float(target)
        metrics['length_vs_target'] = dev
        if abs(dev) > 0.10:
            metrics['length_ok'] = abs(dev) <= 0.25
    return metrics, sub, hard, codes


COMPONENT_OF = {
    'voice': {'you_per_100w': .40, 'contractions_per_100w': .30, 'contraction_ratio': .15, 'first_person': .10,
              'you_first_75w': .05},
    'spine': {'turn_gap_max_w': .30, 'questions_per_300w': .20, 'signposts': .15, 'date_led_share': .15,
              'turn_gap_mean_w': .10, 'reveal_pauses': .10, 'rehook_share': .10},
    'rhythm': {'sentence_sd': .30, 'sentence_mean': .25, 'uniform_runs': .25, 'sentence_max': .20},
    'hook': {'first_words': .30, 'promise_by_40w': .25, 'loop_by_120w': .25, 'you_first_75w_hook': .20},
    'language': {'banned': .30, 'report_voice': .45, 'passive': .10, 'hype_stock_mood': .25, 'overdone': .30},
    'ending': {'callback': .40, 'end_signal': .30, 'last_words': .15, 'end_questions': .15, 'ends_on_fact': 1.0,
               'question_late': 1.0, 'loop_back': .40, 'reveal_last': .30, 'lines_shape': .30},
}


def _components(sub, kind):
    points = POINTS[kind]
    out = {}
    for comp, weights in COMPONENT_OF.items():
        pairs = [(sub[m][0], w) for m, w in weights.items() if m in sub and sub[m][0] is not None]
        if comp == 'hook' and kind in ('chapter', 'ending'):
            pairs = [(sub['rehook'][0], 1.0)] if 'rehook' in sub and sub['rehook'][0] is not None else []
        if pairs:
            value = sum(s * w for s, w in pairs) / sum(w for _, w in pairs)
        else:
            value = 1.0
        out[comp] = round(points[comp] * value, 2)
    return out


def _score(metrics, sub, hard, kind):
    if kind in ('chapter', 'ending'):
        share = metrics.get('rehook_share')
        sub['rehook'] = (share, '1.0', 'open the chapter with a re-hook')
    comps = _components(sub, kind)
    score = int(round(sum(comps.values())))
    if hard:
        score = min(score, 49)
    return score, comps


def _grade(score):
    return 'youtuber' if score >= 85 else 'ok' if score >= 70 else 'stiff' if score >= 50 else 'documentary'


# --------------------------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------------------------
_CODE_TEXT = {
    'CLAIMED_ACTION': 'narrator claims research nobody did', 'FUN_TONE': 'amused about a death',
    'GUESS_FACT': 'quizzes the viewer on a fact', 'YOU_IN_SCENE': 'puts the viewer in the scene',
    'EXPECT_TIC': "another 'you'd think' set-up", 'OPENER_TIC': 'too many So/Now openers',
    'REVEAL_NOT_LAST': 'reveal is not the end of its line',
    'NO_CONTRACTION': 'full form where a person would contract', 'NO_YOU_CHAPTER': "no 'you' in this chapter",
    'NO_TURN': 'too long without a turn', 'FACT_RUN': 'a list of plain facts', 'Q_PAIR': 'two questions in a row',
    'AND_THEN': "'and then' link", 'DATE_LEAD': 'date-led sentence', 'SIGNPOST_REPEAT': 'signpost used twice',
    'PAUSE_OVERUSE': "too many '...'", 'REVEAL_FLAT': 'reveal with no pause before it',
    'MISSING_REHOOK': 'chapter opens with no re-hook', 'STALL': 'talks about the video',
    'UNIFORM': 'sentences all the same length', 'LONG': 'sentence too long', 'READ_ALOUD': 'hard to say aloud',
    'DATE_FIRST': 'opens on a date', 'GREETING': 'opens with a greeting', 'FIRST_LONG': 'first line too long',
    'PROMISE_LATE': "title's promise comes late", 'HOOK_NO_LOOP': 'hook has no question',
    'CTA_EARLY': 'subscribe ask too early', 'AI_WORD': 'AI word', 'CONSTRUCTION': 'AI construction',
    'REPORT_VOICE': 'report wording', 'PASSIVE': 'passive voice', 'HYPE': 'hype word', 'SCARE_ADJ': 'scare adjective',
    'STOCK': 'stock phrase', 'MOOD_FILLER': 'mood line with no fact', 'EPITHET': 'rotating epithet',
    'PRONOUN_FIRST': 'scene opens on a pronoun', 'NUMERAL': 'digits in narration', 'END_SIGNAL': 'announces the end',
    'VERDICT': 'verdict cliche', 'NO_CALLBACK': "ending doesn't call back the hook", 'REPEAT_SELF': 'repeats a line',
    'REPEAT_PREVIOUS': 'repeats an earlier script', 'INVENTED_QUOTE': 'quote not in the sources',
    'QUOTE_UNVERIFIED': 'quote not checked', 'COPIED_EXAMPLE': 'copies the example library',
    'SHORT_CTA': 'call to action in a Short', 'NO_LOOP_BACK': "last line doesn't echo line 1",
    'LINE_LEN': 'scene line too long', 'CTA_COUNT': 'too many asks', 'CTA_POSITION': 'ask in the wrong place',
    'CTA_REVEAL': 'ask before a reveal'}
_SEVERITY = {code: 0 for code in HARD_CODES}


def check(text, genre='fear', kind='long', *, chapters=None, sources=None, title='', thumbnail='',
          target_words=None, minutes=None, seconds=None, plan=None, examples=None, previous=None,
          thresholds=None, qualitative=False, hook=None) -> dict:
    """Score a script for the YouTuber voice. Never raises (an internal error returns score None, passed True)."""
    try:
        return _check(text, genre, kind, chapters=chapters, sources=sources, title=title, thumbnail=thumbnail,
                      target_words=target_words, minutes=minutes, seconds=seconds, plan=plan, examples=examples,
                      previous=previous, thresholds=thresholds, qualitative=qualitative, hook=hook)
    except Exception as error:  # a checker bug must never stop a video
        return {'version': VERSION, 'score': None, 'passed': True, 'verdict': 'error', 'grade': None,
                'error': f'{type(error).__name__}: {error}'[:300], 'hard_fails': [], 'metrics': {}, 'flags': [],
                'failures': [], 'components': {}, 'chapters': [],
                'rewrite': {'needed': False, 'targets': [], 'brief': ''}, 'summary': 'checker: error'}


def _check(text, genre, kind, *, chapters, sources, title, thumbnail, target_words, minutes, seconds, plan,
           examples, previous, thresholds, qualitative, hook):
    kind = kind if kind in POINTS else 'long'
    key, card, _ = _genre(genre)
    fear = card.get('parent') == 'fear'
    th = thresholds_for(key, thresholds)
    short_lines = None
    if kind == 'short':
        if isinstance(text, dict) and isinstance(text.get('lines'), list):
            short_lines = [_segment_text(x) for x in text['lines']]
        elif isinstance(text, (list, tuple)) and all(isinstance(x, (str, dict)) for x in text) and chapters is None:
            short_lines = [_chapter_text(x) for x in text]
            text = ' '.join(short_lines)
    S = sentences(text, chapters)
    signposts = _signposts()
    wpm = (card.get('pacing_wpm') or {}).get('short' if kind == 'short' else 'long') or th.get('wpm') or 155
    if not target_words and minutes and kind != 'short':
        target_words = round(float(minutes) * wpm)
    if examples is None:
        examples = _example_texts()
    ex6 = _example_shingles(tuple(_chapter_text(ex) for ex in examples or []), tuple(signposts))
    prev8 = set()
    for old in previous or []:
        prev8 |= {g for g in _shingles(_strip_for_shingles(_chapter_text(old), signposts), 8) if _informative(g)}
    if sources is None:
        src = None
    else:
        src = ' ' + _norm(sources if isinstance(sources, str) else ' '.join(
            _chapter_text(x) if not isinstance(x, str) else x for x in sources)) + ' '
    banned_extra = [b for b in card.get('banned') or [] if isinstance(b, str) and b.strip()]
    genre_banned = re.compile(r'\b(?:' + '|'.join(re.escape(b) for b in banned_extra) + r')\b', re.I) \
        if banned_extra else None
    loops = []
    for loop in (plan or {}).get('loops') or (plan or {}).get('open_loops') or []:
        q = loop.get('question') if isinstance(loop, dict) else loop
        if isinstance(q, str):
            terms = _content(_norm_words(q))
            if terms:
                loops.append(terms)
    hook_words = _content(_norm_words(_chapter_text(hook))) if hook else None
    F = _all_features(S, signposts, genre_banned, tuple(str(w).lower() for w in card.get('allow_words') or []))
    ctx = {'th': th, 'fear': fear, 'wpm': wpm, 'minutes': minutes, 'target_words': target_words, 'title': title,
           'thumbnail': thumbnail, 'plan': plan, 'signposts': signposts, 'examples6': ex6, 'previous8': prev8,
           'sources_norm': src, 'genre_banned': genre_banned, 'loops': loops, 'hook_words': hook_words,
           'end_question': (card.get('cta') or {}).get('end_question', True), 'seconds': seconds,
           'short_lines': short_lines, 'lined': kind != 'short' and any('\n' in c for c in _split_chapters(text, chapters))}
    metrics, sub, hard, codes = _evaluate(S, F, kind, ctx)
    score, comps = _score(metrics, sub, hard, kind)
    scored = metrics['words'] >= SCORED_WORDS
    passed = not hard and (score >= 70 or not scored)

    # chapters
    chapter_rows = []
    chapter_ids = sorted({s.chapter for s in S})
    if len(chapter_ids) > 1:
        for pos, c in enumerate(chapter_ids):
            idx = [k for k, s in enumerate(S) if s.chapter == c]
            ck = kind if kind != 'long' else ('opening' if pos == 0 else 'ending' if pos == len(chapter_ids) - 1
                                              else 'chapter')
            cctx = dict(ctx, previous8=set(), examples6=set(), sources_norm=src)
            m2, sub2, hard2, _ = _evaluate([S[k] for k in idx], [F[k] for k in idx], ck, cctx, collect=False)
            sc2, _ = _score(m2, sub2, hard2, ck)
            counts = Counter(code for k in idx for code in codes.get(k, {}))
            chapter_rows.append({'index': c, 'words': m2['words'], 'score': sc2,
                                 'passed': not hard2 and (sc2 >= 70 or m2['words'] < SCORED_WORDS),
                                 'codes': dict(counts)})
    else:
        counts = Counter(code for k in codes for code in codes[k])
        chapter_rows.append({'index': chapter_ids[0] if chapter_ids else 0, 'words': metrics['words'],
                             'score': score, 'passed': passed, 'codes': dict(counts)})

    # flags (sentence order)
    flags = []
    for k in sorted(codes):
        s = S[k]
        cs = codes[k]
        flags.append({'i': s.i, 'chapter': s.chapter, 'sentence': s.text, 'codes': list(cs),
                      'problem': '; '.join(_CODE_TEXT.get(c, c.lower()) for c in cs),
                      'hint': '; '.join(dict.fromkeys(cs.values()))})

    # failures, worst first
    failures = []
    for name, (value_s, target, hint) in sub.items():
        if value_s is None or value_s >= 1.0 or name == 'rehook':
            continue
        value = metrics.get(name, metrics.get(name.replace('_hook', ''), round(value_s, 2)))
        failures.append({'metric': name, 'value': _r2(value) if not isinstance(value, bool) else value,
                         'target': target, 'hint': hint, '_s': value_s})
    if 'length_ok' in metrics:
        failures.append({'metric': 'length_vs_target', 'value': _r2(metrics['length_vs_target']),
                         'target': 'within 10%', 'hint': 'cut or add to hit the target length',
                         '_s': 0.0 if metrics['length_ok'] is False else 0.5})
    failures.sort(key=lambda f: f['_s'])
    for f in failures:
        f.pop('_s')

    # rewrite brief
    fixable_counts = Counter()
    for k, cs in codes.items():
        n_fix = sum(1 for c in cs if c in FIXABLE - FREE_ONLY and not (c == 'NO_CONTRACTION' and
                                                                       all(fx for _, fx in F[k]['full']))
                    and not (c == 'PASSIVE' and ' by ' not in S[k].bare))  # nobody named: nothing to rewrite honestly
        if n_fix:
            fixable_counts[S[k].chapter] += 1
    per_chapter = Counter(s.chapter for s in S)
    needed = (not passed or any(r['score'] < 65 and r['words'] >= SCORED_WORDS for r in chapter_rows)
              or any(v >= 3 and v >= 0.15 * per_chapter[c] for c, v in fixable_counts.items()))
    ranked = sorted(flags, key=lambda f: (min(_SEVERITY.get(c, 1) for c in f['codes']), -len(f['codes']),
                                          f['chapter'], f['i']))
    ranked = [f for f in ranked if set(f['codes']) - {'NUMERAL', 'QUOTE_UNVERIFIED', 'PRONOUN_FIRST'}][:25]
    tail = 'Keep every name, number, date and quote exactly; add nothing new.'
    lines, size = [], len(tail)
    for f in ranked:
        sentence = f['sentence'] if len(f['sentence']) <= 120 else f['sentence'][:117] + '...'
        line = f"s{f['i']} [{','.join(f['codes'])}] \"{sentence}\" -> {f['hint'][:160]}"
        if size + len(line) + 1 > 1500:
            break
        lines.append(line)
        size += len(line) + 1
    rewrite = {'needed': bool(needed), 'targets': [f['i'] for f in ranked],
               'brief': '\n'.join(lines + [tail]) if needed else ''}

    rounded = {name: _r2(value) for name, value in metrics.items()}
    grade = _grade(score) if scored else 'n/a'
    verdict = 'fail' if hard else 'pass' if passed and not needed else 'fix'
    result = {'version': VERSION, 'genre': key, 'kind': kind, 'score': score, 'grade': grade, 'verdict': verdict,
              'passed': passed, 'hard_fails': hard, 'metrics': rounded, 'components': comps,
              'failures': failures, 'flags': flags, 'chapters': chapter_rows, 'rewrite': rewrite}
    if plan and not plan.get('no_ledger'):
        result['ledger'] = _ledger_issues(chapters if chapters is not None else text, plan)
    if qualitative:
        result['notes'] = qualitative_notes(_split_chapters(text, chapters))
    result['summary'] = summary_line(result)
    return result


def summary_line(result: dict) -> str:
    """One line for judge.render_candidate: 'checker: 78/100; you 1.4/100w; contractions 2.6/100w; ...'."""
    if not result or result.get('score') is None:
        return 'checker: n/a'
    m = result.get('metrics') or {}
    hard = ','.join(h['code'] for h in result.get('hard_fails') or [])
    return (f"checker: {result['score']}/100 ({result.get('grade')}); you {m.get('you_per_100w', 0)}/100w; "
            f"contractions {m.get('contractions_per_100w', 0)}/100w; longest no-turn {m.get('turn_gap_max_w', 0)}w; "
            f"flags: {len(result.get('flags') or [])}" + (f'; hard: {hard}' if hard else ''))


def _ledger_issues(text, plan):
    try:
        from . import ledger  # built by another step; optional
    except Exception:
        return []
    try:
        return list(ledger.verify(text if isinstance(text, list) else [text], plan) or [])
    except Exception:
        try:
            return list(ledger.verify(text if isinstance(text, list) else [text]) or [])
        except Exception:
            return []


# --------------------------------------------------------------------------------------------------------------
# Adapters for the existing writer
# --------------------------------------------------------------------------------------------------------------
def genre_key_of(plan: dict | None) -> str:
    """The genres.json key for a plan: plan['youtuber']['genre'], plan['genre_key'], the fear resolution, or the
    parent genre's default."""
    plan = plan or {}
    for value in ((plan.get('youtuber') or {}).get('genre'), plan.get('genre_key'), plan.get('style_key')):
        if isinstance(value, str) and value:
            return value
    resolution = str(plan.get('resolution') or '').lower()
    by_resolution = {'solved': 'true_crime', 'unsolved': 'unsolved_mystery', 'legend': 'ghost_legend'}
    if resolution in by_resolution:
        return by_resolution[resolution]
    return 'fear' if str(plan.get('genre') or '').lower() == 'fear' else 'explainer'


def _chapter_kind(chapter: dict, plan: dict) -> str:
    planned = plan.get('chapters') or []
    title = chapter.get('title') if isinstance(chapter, dict) else None
    index = chapter.get('index') if isinstance(chapter, dict) else None
    if not isinstance(index, int) and title:
        index = next((n for n, c in enumerate(planned) if isinstance(c, dict) and c.get('title') == title), None)
    if not isinstance(index, int):
        return 'chapter'
    if index == 0:
        return 'opening'
    return 'ending' if planned and index == len(planned) - 1 else 'chapter'


def chapter_check(plan=None, *, genre_key=None, sources=None, examples=None, previous=None, retry_only=False):
    """A (chapter, plan, words) -> (hard, soft) check for longform.combine_checks. Only Tier 0 voice failures are
    hard (they use the writer's existing single retry); the rest are at most 4 short soft notes. retry_only returns just the
    RETRY codes and no soft notes: longform sends a chapter back at 3 soft notes, a paid call, while youtuber/gate.py
    fixes single lines for a quarter of that."""

    def run(chapter, plan_now=None, words=0):
        try:
            current = plan_now or plan or {}
            kind = _chapter_kind(chapter, current)
            src = sources
            if src is None:
                text = current.get('case_file') or current.get('sources_text')
                src = text if isinstance(text, str) and len(text) >= 200 else None
            loops = current.get('loops') or current.get('open_loops')
            result = check(chapter, genre_key or genre_key_of(current), kind, sources=src, examples=examples,
                           previous=previous, plan={'loops': loops, 'no_ledger': True} if loops else None, title=current.get('title') if kind == 'opening' else '')
            if result.get('score') is None:
                return [], []
            hard = [f"YouTuber voice ({h['code']}): {h['hint']}" for h in result['hard_fails']
                    if h['code'] in (RETRY if retry_only else TIER0) and (h['code'] not in ('DATE_FIRST', 'GREETING') or kind == 'opening')]
            soft = []
            if retry_only:
                return hard, soft
            for f in sorted(result['flags'], key=lambda f: -len(f['codes'])):
                if set(f['codes']) & (FIXABLE | {'NO_YOU_CHAPTER', 'FACT_RUN'}):
                    sentence = f['sentence'] if len(f['sentence']) <= 70 else f['sentence'][:67] + '...'
                    soft.append(f"voice: \"{sentence}\" -> {f['hint'][:90]}")
                if len(soft) >= 4:
                    break
            return hard, soft
        except Exception:
            return [], []
    return run


def short_check(genre_key='fear', *, seconds=None, sources=None, examples=None):
    """A (short, batch) -> problems check for scriptwriter.write_shorts: the Short's hard voice fails, including
    a repeat of another Short in the same batch."""

    def run(short, batch=None):
        try:
            others = [_chapter_text(item) for item in batch or [] if item is not short]
            result = check(short, genre_key, 'short', seconds=seconds or (short.get('seconds')
                                                                          if isinstance(short, dict) else None),
                           sources=sources, examples=examples, previous=others)
            return [f"YouTuber voice ({h['code']}): {h['hint']}" for h in result.get('hard_fails') or []]
        except Exception:
            return []
    return run


# --------------------------------------------------------------------------------------------------------------
# Autofix (free, meaning-preserving) and its fact lock
# --------------------------------------------------------------------------------------------------------------
FUNCTION_WORDS = {'it', 'that', 'there', 'here', 'what', 'they', 'we', 'you', 'let', 'do', 'does', 'did', 'is',
                  'was', 'were', 'are', 'have', 'has', 'had', 'could', 'would', 'should', 'will', 'cannot', 'can',
                  'won', 'don', 'doesn', 'didn', 'isn', 'wasn', 'weren', 'aren', 'haven', 'hasn', 'hadn', 'couldn',
                  'wouldn', 'shouldn', 'in', 'overall', 'to', 'additionally', 'approximately', 'subsequently',
                  'commenced', 'about', 'later', 'began', 'prior', 'before', 'utilize', 'use', 'used', 'utilized',
                  'conclusion', 'sum', 'summary', 'order', 'let'}


def _facts(text: str):
    _, masked = _mask_quotes(text)
    quotes = [m.group(0) for m in QUOTE.finditer(text)]
    numbers = re.findall(r'\d[\d,.:]*', masked) + [w.lower() for w in NUMBER_WORDS.findall(masked)]
    names = []
    for w in WORD.findall(masked):
        base = re.split(r"['’]", w)[0]
        if base[:1].isupper() and base.lower() not in FUNCTION_WORDS:
            names.append(base)
    return Counter(numbers), Counter(names), Counter(quotes)


def _fix_piece(piece: str, at_sentence_start: bool, sentence_words: int, log: list, i: int) -> str:
    out = piece
    if sentence_words > 5:
        def swap(m):
            phrase = m.group(0)
            rest = out_ref[0][m.end():]
            low = phrase.lower()
            if not _can_contract(phrase, out_ref[0][:m.start()], rest):
                return phrase
            short = AUTOFIX_CONTRACTIONS[low]
            fixed = short[0].upper() + short[1:] if phrase[0].isupper() else short
            log.append({'i': i, 'from': phrase, 'to': fixed})
            return fixed
        out_ref = [out]
        out = AUTOFIX_RE.sub(swap, out)
    for pattern, plain in PLAIN_WORDS:
        def plain_swap(m, plain=plain):
            fixed = plain[0].upper() + plain[1:] if m.group(0)[0].isupper() else plain
            log.append({'i': i, 'from': m.group(0), 'to': fixed})
            return fixed
        out = pattern.sub(plain_swap, out)
    if at_sentence_start:
        m = LEADING_FILLER.match(out)
        if m and len(out) > m.end():
            log.append({'i': i, 'from': m.group(0).strip(), 'to': ''})
            out = out[m.end()].upper() + out[m.end() + 1:]
    return out


def autofix(text):
    """Meaning-preserving swaps outside quotes: contractions, plain words, 'In conclusion,'-type openers deleted.
    Returns (new_text, [{'i', 'from', 'to'}]). If the fact lock (numbers, names, quotes) breaks, nothing changes.
    A list of strings (e.g. a chapter's lines) returns a list."""
    if isinstance(text, (list, tuple)):
        fixed, changes = [], []
        for line in text:
            new, log = autofix(line)
            fixed.append(new)
            changes.extend(log)
        return fixed, changes
    original = str(text or '')
    try:
        log: list = []
        out = []
        n_sentence = 0
        for para_match in re.finditer(r'[^\n]+|\n', original):
            chunk = para_match.group(0)
            if chunk == '\n':
                out.append(chunk)
                continue
            spans = _split_paragraph(chunk)
            last = 0
            for a, b in spans:
                out.append(chunk[last:a])
                sentence = chunk[a:b]
                nwords = len(WORD.findall(sentence))
                pieces, cursor = [], 0
                for m in QUOTE.finditer(sentence):
                    pieces.append((sentence[cursor:m.start()], True))
                    pieces.append((m.group(0), False))
                    cursor = m.end()
                pieces.append((sentence[cursor:], True))
                rebuilt = []
                for n, (piece, editable) in enumerate(pieces):
                    if editable and piece:
                        lead = len(piece) - len(piece.lstrip())
                        start = n == 0
                        rebuilt.append(piece[:lead] + _fix_piece(piece[lead:], start, nwords, log, n_sentence))
                    else:
                        rebuilt.append(piece)
                out.append(''.join(rebuilt))
                last = b
                n_sentence += 1
            out.append(chunk[last:])
        new = ''.join(out)
        if _facts(new) != _facts(original):
            return original, []
        return new, log
    except Exception:
        return original, []


def autofix_chapter(chapter: dict) -> tuple[dict, list]:
    """autofix() for a longform chapter dict (segments[].lines or segments[].say); returns (new dict, changes)."""
    if not isinstance(chapter, dict) or not isinstance(chapter.get('segments'), list):
        return chapter, []
    changes, segments = [], []
    for segment in chapter['segments']:
        seg = dict(segment) if isinstance(segment, dict) else segment
        if isinstance(seg, dict) and isinstance(seg.get('lines'), list):
            seg['lines'], log = autofix([str(x) for x in seg['lines']])
            changes += log
        elif isinstance(seg, dict) and isinstance(seg.get('say'), str):
            seg['say'], log = autofix(seg['say'])
            changes += log
        segments.append(seg)
    return dict(chapter, segments=segments), changes


# --------------------------------------------------------------------------------------------------------------
# Optional qualitative notes (local qwen2.5:7b via Ollama). Off by default; never scored, never blocks.
# --------------------------------------------------------------------------------------------------------------
QWEN_QUESTIONS = (
    ('QWEN_NO_REHOOK', 'Does the first or second sentence re-raise a question the viewer already has, or bring back '
                       'an earlier detail?', False),
    ('QWEN_TELEGRAPH', "Is any twist announced before it happens (like 'the shocking truth is coming')?", True),
    ('QWEN_VICTIM', "Does any sentence put the viewer in a real victim's place?", True),
)


def qualitative_notes(chapter_texts, timeout=20.0) -> list[dict]:
    """Soft notes from the local qwen model, or [] when it is not running (checked within 2 s)."""
    import urllib.request
    headers = {'User-Agent': 'yt-shorts-checker', 'Content-Type': 'application/json'}
    try:
        with urllib.request.urlopen(urllib.request.Request(OLLAMA + '/api/tags', headers=headers), timeout=2) as r:
            tags = json.loads(r.read().decode('utf-8'))
        if not any(str(m.get('name', '')).startswith(QWEN) for m in tags.get('models') or []):
            return []
    except Exception:
        return []
    notes = []
    for index, text in enumerate(chapter_texts):
        for code, question, flag_when in QWEN_QUESTIONS:
            if code == 'QWEN_NO_REHOOK' and index == 0:
                continue
            prompt = (f'Chapter of a narrated video script:\n"""\n{text[:6000]}\n"""\n{question}\n'
                      'Answer as JSON: {"yes": true or false, "quote": "at most 15 words from the text"}')
            body = json.dumps({'model': QWEN, 'prompt': prompt, 'format': 'json', 'stream': False,
                               'options': {'temperature': 0, 'num_ctx': 4096}}).encode('utf-8')
            try:
                request = urllib.request.Request(OLLAMA + '/api/generate', data=body, headers=headers)
                with urllib.request.urlopen(request, timeout=timeout) as r:
                    answer = json.loads(json.loads(r.read().decode('utf-8')).get('response') or '{}')
            except Exception:
                return notes
            if bool(answer.get('yes')) == flag_when:
                notes.append({'code': code, 'chapter': index, 'quote': str(answer.get('quote') or '')[:120]})
    return notes
