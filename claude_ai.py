"""Claude API access for Local Shorts: credentials, JSON requests, parallel work, usage.

The API key comes from the process environment or the project's git-ignored .env
file. It is sent only to the Anthropic API, never to the browser or into logs.
Every request uses structured JSON output, so a response always parses; callers
still validate its meaning (unit ranges, quotes, word indexes) in Python.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import json
import logging
import os
import re
from pathlib import Path
import threading
import time
from typing import NamedTuple

from local_runtime import ROOT

log = logging.getLogger(__name__)

ENV_FILE = ROOT / '.env'
MODEL = 'claude-opus-5-6'
# Stronger writer for the steps viewers feel most (plan, opening, packaging) and for CLAUDE_OPENING_MODEL.
FABLE_MODEL = 'claude-fable-5-2'
# The second-opinion critic. The owner asked for Fable 5.2 and Opus 5.6 only (26 December 2026); it was Fable 5.1.
CRITIC_MODEL = FABLE_MODEL
FALLBACK_BETA = 'server-side-fallback-2026-07-01'
# USD per million input/output tokens, used for the estimate shown in reports and by the run budget.
# Models a CLAUDE_MODEL or CLAUDE_ROUTE_* line might name are listed too, so their calls are counted at
# their real price; a model missing here is priced as the dearest one (see model_price).
PRICES = {'claude-opus-5-6': (4.0, 20.0), 'claude-opus-5-5': (4.0, 20.0), 'claude-fable-5-2': (8.0, 40.0), 'claude-fable-5-1': (10.0, 50.0),
          'claude-mythos-5-2': (8.0, 40.0), 'claude-mythos-5-1': (10.0, 50.0), 'claude-fable-5': (10.0, 50.0),
          'claude-opus-5': (5.0, 25.0), 'claude-opus-4-8': (5.0, 25.0), 'claude-opus-4-7': (5.0, 25.0),
          'claude-opus-4-6': (5.0, 25.0), 'claude-sonnet-5-5': (2.0, 10.0), 'claude-sonnet-5': (2.0, 10.0),
          'claude-sonnet-4-6': (3.0, 15.0), 'claude-haiku-5-5': (0.1, 0.5), 'claude-haiku-4-5': (1.0, 5.0)}
# A cache hit costs this share of the input price (Anthropic pricing page); other models pay 0.1.
CACHE_READ_SHARE = {'claude-opus-5-6': .05, 'claude-opus-5-5': .05, 'claude-fable-5-2': .025, 'claude-fable-5-1': .025,
                    'claude-mythos-5-2': .025, 'claude-sonnet-5-5': .05}
FAST_MULTIPLIER = 2.0
# Only these take speed='fast' on a plain request. Any other model (the Fable 5.1 critic, say) answers it with
# a 400, so fast mode is never tried there, and the budget never prices it there.
FAST_MODELS = frozenset({'claude-opus-5-6', 'claude-opus-5-5', 'claude-fable-5-2', 'claude-mythos-5-2'})
# Fable and Mythos turns can run for minutes, so their requests get at least this many seconds.
SLOW_MODEL_PREFIXES = ('claude-fable', 'claude-mythos')
SLOW_MODEL_TIMEOUT = 420.0
UNSUPPORTED_SCHEMA_KEYS = {'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf',
                           'minLength', 'maxLength', 'minItems', 'maxItems', 'uniqueItems', 'pattern'}
# A strict answer format the API cannot compile ("The compiled grammar is too large") is sent again as written
# instructions instead, and the answer is checked here (form_problems). The 400 costs nothing; the format's hash
# is remembered for the life of the process, so later requests skip the refused attempt.
GRAMMAR_REFUSALS = ('compiled grammar is too large', 'grammar is too large', 'schema is too complex',
                    'too many strict tools')
LOOSE_FORM_NOTE = ('\n\nAnswer format: think about the content, but do not draft or write out the JSON in your reasoning; write it once, in your answer. Reply with ONE JSON object only (no prose, no code fences) that matches this '
                   'JSON schema exactly. Every property listed is required, no other properties are allowed, and '
                   'enum fields must use one of the listed values:\n')
# The owner's rule of 1 January 2027, after a story plan was paid for and thrown away ("cut off at max_tokens"): no
# answer is cut short by a limit of the app. Every request is sent with the most its model can write (Anthropic's
# Models API, asked that day: 128,000 tokens for both models the app uses). The max_tokens a caller passes, and what
# the route makes of it, is from then on only the size the money guard counts with: it decides whether a request may
# start, never how long its answer may be.
MODEL_MAX_OUTPUT = {'claude-fable-5-2': 128_000, 'claude-opus-5-6': 128_000}
_asked_output: dict[str, int] = {}
_loose_forms: set[str] = set()
_loose_lock = threading.Lock()

# Per-step model routing. A step names what a request is for; callers that pass no step keep the
# engine's model and their own effort, exactly as before. None as the model means the engine's own
# model (CLAUDE_MODEL, default Opus 5.6), so a changed CLAUDE_MODEL still drives the bulk of the work.
# Fable 5.2 runs at 'high': below it the extra price buys little, above it gains are uneven.
ROUTES = {
    'idea': (None, 'medium'),            # topic ideas: many candidates, judged later by numbers
    # Measured on the first real Dyatlov run (2026-12-21): a Fable 'high' plan passed 16k output tokens, so the plan
    # moved to Opus at 'high'; that plan still cost $0.57 of the $2 cap. On a judged video the 'high' effort, the
    # Fable openings and the Fable package are upgrades the budget guard buys only when they fit (GUARDED_EFFORT,
    # GUARDED_EXEMPT, judge.Guard); the judges stay on Fable.
    'plan': (None, 'high'),              # the story shape every chapter follows
    'opening': (FABLE_MODEL, 'medium'),  # chapter 1: decides whether viewers stay
    'chapter': (None, 'medium'),         # bulk chapters follow the plan
    'wrapup': (None, 'medium'),          # last chapter
    'critic': (CRITIC_MODEL, 'medium'),  # a second model's opinion of the finished script
    'package': (FABLE_MODEL, 'high'),    # titles, thumbnail words, description: what makes the click
    'factcheck': (None, 'medium'),
    'short': (None, 'medium'),
    # The script picker (judge.py): Opus writes 3 story pitches in one call, Fable 5.2 picks one of them, one of two
    # openings, reviews the whole script and A/B-checks each rewrite. Every judge call uses one effort, because an
    # effort change can invalidate the cached judge prefix (rubrics + case file) that all of a video's judge calls share.
    'pitch': (None, 'medium'),
    'judge': (FABLE_MODEL, 'medium'),
    # At most 16 stiff lines the free voice gate flagged, rewritten one by one (youtuber/gate.py).
    'voice_fix': (None, 'low'),
    # The chapters that still repeat another one or read like a documentary, repaired line by line with the whole script in
    # view (youtuber/repair.py). Its caller asks for 'low' when the budget guard has no room for 'medium' (GUARDED_EFFORT).
    'repair': (None, 'medium'),
    # A story told the owner's way (youtuber/story.py, STORY_MODE). Opus reads the case file, plans, mends and describes the
    # pictures; Fable writes what is spoken, for as long as story.Purse finds room for it under the hard cap.
    'facts': (None, 'medium'),       # Step 2: the fact sheet
    'story_plan': (FABLE_MODEL, 'high'),  # Step 3: the plan the owner approves
    'scene': (FABLE_MODEL, 'medium'),  # Step 4: one scene of 100-400 words
    'human': (FABLE_MODEL, 'medium'),  # Step 5: the whole script said out loud and rewritten
    'telling': (FABLE_MODEL, 'medium'),  # the same story told once more, in one go
    'look': (None, 'medium'),  # every real picture next to its sentence, before the edit (youtuber/lookover.py)
    'painted': (None, 'medium'),  # a chapter's paintings next to their sentences (youtuber/lookover.painted_prompt)
    'pick': (FABLE_MODEL, 'medium'),  # which of the two a listener stays with
    'story_fix': (None, 'medium'),   # the lines the free checks still object to, once
    'pictures': (None, 'medium'),    # one picture for every spoken line, and the stock searches
}
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
# Over the soft cap a routed step drops to this model, the cheapest of the three.
BUDGET_FALLBACK_MODEL = MODEL
# Steps that keep their routed model past the soft cap, up to the hard cap. The judge (Fable 5.2) is the one
# picker of scripts (owner rule 5): judged by Opus, gate 3 would grade Opus's own chapters, so it is never
# downgraded; only the hard cap stops it. The owner's budget is $1.5-2 a video, so the soft cap is not a reason to
# write the opening (what keeps viewers) or the package (titles and thumbnail words: the click) on Opus: on a long
# fear video the package ran at about $1.42 and was always moved to Opus. judge.Guard keeps their room under the
# hard cap (the package is mandatory there; the Fable openings are its 'fable_openings' step).
SOFT_CAP_EXEMPT = frozenset({'judge', 'opening', 'package', 'scene', 'human', 'story_plan', 'telling', 'pick'})
# These are exempt only on an engine with a budget guard (engine.ahead, judge.Guard.ahead: the mandatory calls still
# to come), and keep their routed model (under the soft cap or past it) only when what is ahead still fits under
# the hard cap after them; otherwise they drop to Opus like a capped step.
GUARDED_EXEMPT = frozenset({'opening', 'package', 'scene', 'human', 'story_plan', 'telling', 'pick'})
# Steps whose route-table effort is above the caller's, where the higher effort is an upgrade the budget guard may
# refuse (engine.upgrade, judge.Guard.upgrade: its 'plan_high' step). On the first real run the plan at 'high' cost
# $0.57 of the $2 cap; refused, the plan runs at the caller's effort. Without a guard nothing changes.
GUARDED_EFFORT = frozenset({'plan', 'repair'})
# Dollars of Claude per long video: routed steps stay under the soft cap, nothing crosses the hard cap. The owner's word of 26 December
# 2026: $4 a video once the Lady Be Good was finished and checked (27 December), spent on the better writer everywhere and a second telling.
RUN_BUDGET = 3.00
RUN_HARD_CAP = 4.00
# A short gets this share of the long-video budget (CLAUDE_RUN_BUDGET / CLAUDE_RUN_HARD_CAP).
RUN_SHARE = {'long': 1.0, 'short': 0.15}  # A short's own cap did not change: 60 cents.
# Typical (input, output) tokens per step on Opus 5.5 at medium effort (output includes thinking; a higher effort
# scales it by EFFORT_OUTPUT_SCALE). Calibrated 2026-12-21 from the first real long fear video (run 34a0f272,
# Dyatlov Pass, 10 minutes: 13 calls, 94.3k in / 76.3k out, $2.00): 3 pitches $0.100, the plan $0.567 (Opus at
# 'high', answer written without the strict format), 6 chapter calls $0.678 ($0.113 each), 3 openings $0.397
# ($0.132 each), wrap-up $0.062. A chapter-sized call reads ~7k tokens (system prompt, the whole plan outline, its
# own role, the picture rules), ~5k of them the prefix every chapter shares (PREFIX_CACHE_TOKENS).
# Steps not seen in that run (idea, critic, package, factcheck, short) are sized from their prompts: the package
# and the fact check read the finished script (~1.4k words) and the fact check the case file too.
STEP_TOKENS = {
    'voice_fix': (1700, 1400),
    # Sized from its prompt on the first real script (4.6k tokens for 2 chapters of 10 minutes; 15 minutes and 3 chapters are
    # longer) and an answer of ~40 lines with a few new pictures, thinking included.
    'repair': (7000, 3600),
    'idea': (6000, 4000), 'plan': (9000, 17700), 'opening': (7500, 5100), 'chapter': (7000, 4250),
    'wrapup': (6000, 1900), 'critic': (8000, 2000), 'package': (6000, 3000), 'factcheck': (9000, 4000),
    'short': (3000, 4000),
    'pitch': (8000, 3400),
    # Sized from the prompts (music/PLAN.md 5.1): 3 pitches = 8k in / 4.5k out ($0.12 on Opus). A judge call reads
    # a ~5.4k cached prefix plus ~2.2k of candidates and writes ~2.4k on Fable (2.1k x FABLE_THINKING_SCALE); the
    # estimate prices the prefix as uncached, so it stays on the safe side of the real ~$0.11.
    # judge: measured 2026-12-21, a real Fable judge call cost $0.305 (~6.1k output tokens with its thinking).
    'judge': (7600, 5300),
    # The story steps, for 10 minutes (about 1,450 words), sized from their prompts (tests/test_story_cost.py prints them) and
    # from what answers of the same length cost in run 34a0f272, thinking included. A scene also reads the scenes before it.
    'facts': (4900, 5600), 'story_plan': (2900, 3300), 'scene': (3900, 1900), 'human': (5000, 5200),
    'telling': (3600, 5400), 'pick': (5600, 1800),
    'look': (30000, 3500),  # About 90 pictures on ten sheets of 2,400 tokens, and what each stands for.
    'painted': (5500, 1100),  # Up to 18 paintings on two sheets, and what to paint instead.
    'story_fix': (4300, 2600), 'pictures': (4300, 7600),
}
# Prompt caching of the prefix a video's chapter calls share (2026-12-21). The 2 openings, the body chapters and the
# wrap-up are sent at the same moment with the same system prompt and the same <video_plan> outline; only the text
# after '</video_plan>' differs. That prefix is sent as its own content block with a cache mark: the first request
# writes it (1.25x the input price, 5-minute cache), every other one reads it (CACHE_READ_SHARE: 0.05x on Opus 5.5).
# A cache entry is readable only once the request that writes it has started streaming, so of the requests with one
# prefix the first is sent alone and the others wait for its first streamed event (a few seconds of prompt reading;
# never more than CACHE_LEAD_WAIT) before they are sent: sent together, every one of them would pay the full price.
CACHED_STEPS = frozenset({'opening', 'chapter', 'wrapup', 'scene'})
CACHE_PREFIX_END = '</video_plan>'
CACHE_MIN_CHARS = 2000      # shorter than ~512 tokens the API caches nothing, so no mark is sent
CACHE_LEAD_WAIT = 90.0      # seconds a request waits for the one writing its prefix to start streaming
CACHE_FRESH_SECONDS = 270.0  # a prefix not used for this long may have left the 5-minute cache: write it again
# Tokens of that shared prefix in one call (run 34a0f272: system prompt ~1k + plan outline ~4k of ~7k), for the
# budget guard's expected price of the chapter batch (judge.Guard); the router keeps pricing calls uncached.
PREFIX_CACHE_TOKENS = {'opening': 5000, 'chapter': 5000, 'wrapup': 5000}  # 'scene' is added below: it has no playbook
# What the YouTuber playbook adds to those measured sizes (youtuber/writer.py): (input, output) tokens a call, and its
# share of the cached prefix. Videos of 20 minutes get a shorter block (writer.LIGHT_MINUTES) and spend less than this.
PLAYBOOK_TOKENS = {'plan': (2400, 300), 'opening': (1870, 0), 'chapter': (2150, 0), 'wrapup': (2130, 0)}
PLAYBOOK_PREFIX = 2080
STEP_TOKENS.update({step: (STEP_TOKENS[step][0] + more, STEP_TOKENS[step][1] + out)
                    for step, (more, out) in PLAYBOOK_TOKENS.items()})
PREFIX_CACHE_TOKENS.update({step: size + PLAYBOOK_PREFIX for step, size in PREFIX_CACHE_TOKENS.items()})
PREFIX_CACHE_TOKENS['scene'] = 2400
DEFAULT_STEP_TOKENS = (4000, 3200)
# The most a script repair may write, thinking included, by effort: the budget guard keeps its worst case, not its typical one.
REPAIR_TOKENS = {'medium': 6000, 'low': 4000}
# Since 1 January 2027 the sizes below are what the money guard counts with, not what is sent (MODEL_MAX_OUTPUT).
# Callers size max_tokens for their own effort on Opus. A step routed to Fable, or to a higher effort, thinks
# longer, so the guard counts it with at least this much.
ROUTED_MAX_TOKENS = 16000
# Near the hard cap the guard counts a request with a smaller size (capped_max_tokens): does even a turn that thinks
# that far stay under the cap? Never below this many times the step's expected output, nor below MIN_CAPPED_TOKENS.
CAPPED_OUTPUT_SHARE = 1.25
# The judge's expected output is measured with its thinking and it runs late in the script, near the cap: at 2x its
# worst case crossed the hard cap ($2.15). A judge request that does not fit even at this floor is refused (_choose),
# which the judge records as "cut": the free checks decide.
# The fact check runs last: the same limit, but where the judge is refused it runs at its caller's lower effort instead
# (_choose): a shorter fact check is worth far more than none.
CAPPED_SHARES = {'judge': 1.25, 'factcheck': 1.25, 'voice_fix': 1.25}
MIN_CAPPED_TOKENS = 4000
# Output tokens include thinking, which grows with effort; Fable thinks longer than Opus at the same level.
EFFORT_OUTPUT_SCALE = {'low': .6, 'medium': 1.0, 'high': 1.5, 'xhigh': 2.0, 'max': 3.0}
FABLE_THINKING_SCALE = 1.15

# The only settings read from .env; everything else keeps coming from the real environment.
# YOUTUBE_API_KEY (video discovery, SEO Studio, autopilot trends) and PEXELS_API_KEY (autopilot stock
# footage) are here so that they, too, can live in the git-ignored .env.
ENV_KEYS = {'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_MODEL', 'CLAUDE_OPENING_MODEL', 'CLAUDE_FAST_MODE',
            'CLAUDE_MAX_PARALLEL', 'LOCAL_SHORTS_AI', 'LOCAL_SHORTS_PUBLIC_CLAUDE', 'YOUTUBE_API_KEY',
            'PEXELS_API_KEY', 'PIXABAY_API_KEY', 'COVERR_API_KEY',
            'CLAUDE_ROUTES', 'CLAUDE_RUN_BUDGET', 'CLAUDE_RUN_HARD_CAP', 'CLAUDE_PREFIX_CACHE',
            'FEAR_HOST_FROM_START', 'WIKI_CONTACT', 'EDIT_STYLE', 'STORY_MODE', 'STORY_APPROVAL', 'STORY_HOST', 'VOICE_STORY_SPEED'} | {f'CLAUDE_ROUTE_{step.upper()}' for step in ROUTES}

_client = None
_client_lock = threading.Lock()
# Models whose fast request came back 'not supported' in this process. Only that model loses fast mode:
# one model's answer says nothing about another's.
_fast_rejected: set[str] = set()
_env_loaded = False


class AIError(RuntimeError):
    """A Claude request failed after the SDK's own retries. The message is safe to display."""


class AnswerLost(AIError):
    """The connection dropped while an answer was streaming: it is paid for (booked at its expected size) and gone."""


class ModelUnavailable(AIError):
    """The requested model is missing or not allowed for this key; a routed step can retry on Opus."""


def is_claude(client) -> bool:
    """True for a Claude engine, or a stand-in that declares ``name = 'claude'``.

    Deliberately not ``hasattr(client, 'ask_json')``: a Mock, or any object that
    happens to have that attribute, would be mistaken for Claude.
    """
    return getattr(client, 'name', None) == 'claude'


def load_env(path: Path = ENV_FILE, *, force: bool = False) -> None:
    """Read the AI settings (ENV_KEYS) from .env without overriding the real environment."""
    global _env_loaded
    if _env_loaded and not force:
        return
    _env_loaded = True
    try:
        text = Path(path).read_text(encoding='utf-8-sig')
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip().removeprefix('export ').strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        # Empty lines in .env are placeholders: skip them, so a key pasted in later is still picked up.
        if key in ENV_KEYS and value and not os.environ.get(key, '').strip():
            os.environ[key] = value


def setting(name: str, default: str = '') -> str:
    load_env()
    return os.environ.get(name, '').strip() or default


def routes_enabled() -> bool:
    """Per-step routing is on unless CLAUDE_ROUTES=off, which restores the single-model behaviour."""
    return setting('CLAUDE_ROUTES', 'on').lower() not in ('off', '0', 'false', 'no')


def route_table() -> dict:
    """ROUTES with any CLAUDE_ROUTE_<STEP> overrides, written as 'model', 'model:effort' or ':effort'."""
    table = dict(ROUTES)
    for step, (model, effort) in ROUTES.items():
        value = setting(f'CLAUDE_ROUTE_{step.upper()}')
        if not value:
            continue
        name, _, level = value.partition(':')
        name, level = name.strip(), level.strip().lower()
        # 'default' sends the step to the engine's own model; an unknown effort keeps the table's.
        model = None if name.lower() == 'default' else (name or model)
        table[step] = (model, level if level in EFFORTS else effort)
    return table


def _money(name: str, default: float) -> float:
    try:
        value = float(setting(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def run_caps(kind: str = 'long') -> tuple[float, float]:
    """(soft, hard) dollar caps for one run; a short gets RUN_SHARE of the long-video caps."""
    # A misspelt kind ('shorts') would quietly get the long-video caps, so it fails at once instead.
    if kind not in RUN_SHARE:
        raise ValueError(f"Claude run kind must be one of {', '.join(RUN_SHARE)}, not {kind!r}.")
    share = RUN_SHARE[kind]
    hard = _money('CLAUDE_RUN_HARD_CAP', RUN_HARD_CAP) * share
    soft = min(_money('CLAUDE_RUN_BUDGET', RUN_BUDGET) * share, hard)
    return round(soft, 4), round(hard, 4)


def check_step(step: str) -> str:
    """A ROUTES key, or ValueError: a misspelt step ('chapters') would silently skip its route and budget row."""
    if step not in ROUTES:
        raise ValueError(f"Unknown Claude step {step!r}; use one of: {', '.join(ROUTES)}.")
    return step


def model_price(model: str | None) -> tuple[float, float]:
    """(input, output) USD per million tokens. An unknown model is priced as the dearest known one, the same
    way when a request is estimated and when it is booked, so the guard never under-counts it."""
    return PRICES.get(model) or max(PRICES.values())


def fast_supported(model: str) -> bool:
    """Fast mode can be asked of this model: it has fast mode, and has not refused it in this process."""
    return model in FAST_MODELS and model not in _fast_rejected


def _effort_rank(effort: str | None) -> int:
    # An omitted effort means ask_json's own default, 'low'.
    return EFFORTS.index(effort) if effort in EFFORTS else 0


def routed_max_tokens(model: str, effort: str | None, caller_effort: str | None,
                      max_tokens: int | None) -> int | None:
    """max_tokens for a routed request: at least ROUTED_MAX_TOKENS on Fable or above the caller's effort."""
    if not max_tokens:
        return max_tokens
    thinks_longer = model.startswith(SLOW_MODEL_PREFIXES) or _effort_rank(effort) > _effort_rank(caller_effort)
    return max(max_tokens, ROUTED_MAX_TOKENS) if thinks_longer else max_tokens


def projected_cost(step: str | None, model: str, effort: str | None, max_tokens: int | None = None, *,
                   fast: bool = False) -> float:
    """Expected dollars for one request of this step, before it is sent (input uncached, worst case).

    fast prices fast mode, as call_cost will book it; pass it only when the request will really ask for it.
    """
    tokens_in, tokens_out = STEP_TOKENS.get(step, DEFAULT_STEP_TOKENS)
    tokens_out *= EFFORT_OUTPUT_SCALE.get(effort or 'medium', 1.0)
    if model.startswith('claude-fable'):
        tokens_out *= FABLE_THINKING_SCALE
    if max_tokens:
        tokens_out = min(tokens_out, max_tokens)
    input_price, output_price = model_price(model)
    multiplier = FAST_MULTIPLIER if fast else 1.0
    return multiplier * (tokens_in * input_price + tokens_out * output_price) / 1e6


def expected_output(step: str | None, model: str, effort: str | None) -> float:
    """Output tokens (thinking included) one request of this step is expected to write (projected_cost's)."""
    tokens_out = STEP_TOKENS.get(step, DEFAULT_STEP_TOKENS)[1] * EFFORT_OUTPUT_SCALE.get(effort or 'medium', 1.0)
    return tokens_out * (FABLE_THINKING_SCALE if model.startswith('claude-fable') else 1.0)


def worst_cost(step: str | None, model: str, max_tokens: int | None, *, fast: bool = False) -> float:
    """Dollars one request can cost at most: its input (uncached) and every output token up to max_tokens."""
    tokens_in = STEP_TOKENS.get(step, DEFAULT_STEP_TOKENS)[0]
    input_price, output_price = model_price(model)
    tokens_out = max_tokens or ROUTED_MAX_TOKENS
    return (FAST_MULTIPLIER if fast else 1.0) * (tokens_in * input_price + tokens_out * output_price) / 1e6


def capped_max_tokens(step: str | None, model: str, effort: str | None, max_tokens: int | None, room: float, *,
                      fast: bool = False) -> int | None:
    """The size the money guard counts a request with near the cap: lowered so that its worst case fits in room (dollars
    left under the hard cap), but never below CAPPED_OUTPUT_SHARE (CAPPED_SHARES) x the expected output or MIN_CAPPED_TOKENS.
    Not what is sent: since 1 January 2027 every request goes out with all its model can write (most_output), so an answer
    that runs far past its estimate can take a run over the cap. No request is started after that."""
    if not max_tokens or worst_cost(step, model, max_tokens, fast=fast) <= room:
        return max_tokens
    input_price, output_price = model_price(model)
    multiplier = FAST_MULTIPLIER if fast else 1.0
    tokens_in = STEP_TOKENS.get(step, DEFAULT_STEP_TOKENS)[0]
    fits = int((room / multiplier - tokens_in * input_price / 1e6) * 1e6 / output_price)
    floor = max(MIN_CAPPED_TOKENS, int(CAPPED_SHARES.get(step, CAPPED_OUTPUT_SHARE)
                                       * expected_output(step, model, effort)))
    return min(max_tokens, max(floor, fits))


# What a cache write costs, as a share of the input price, by how long the cache lives.
CACHE_WRITE_SHARE = {'5m': 1.25, '1h': 2.0}


def call_cost(call: dict) -> float:
    """Dollars for one recorded call, priced by the serving model (or the requested one if unpriced).

    A cache write is priced by its lifetime: the 1-hour part ('cache_creation_1h_input_tokens', from the
    response's usage) at 2x the input price, the rest at 1.25x."""
    priced = next((m for m in (call['model'], call.get('requested_model')) if m in PRICES), None)
    input_price, output_price = model_price(priced)
    multiplier = FAST_MULTIPLIER if call['speed'] == 'fast' else 1.0
    written = call['cache_creation_input_tokens']
    hour = min(written, int(call.get('cache_creation_1h_input_tokens') or 0))
    return multiplier * (call['input_tokens'] * input_price + call['output_tokens'] * output_price
                         + call['cache_read_input_tokens'] * input_price * CACHE_READ_SHARE.get(priced, .1)
                         + (written - hour) * input_price * CACHE_WRITE_SHARE['5m']
                         + hour * input_price * CACHE_WRITE_SHARE['1h']) / 1e6


def cache_read_saving(step: str | None, model: str) -> float:
    """Dollars one call of a cached step saves when it reads its shared prefix instead of paying for it in full."""
    price_in = model_price(model)[0]
    return PREFIX_CACHE_TOKENS.get(step, 0) * price_in * (1.0 - CACHE_READ_SHARE.get(model, .1)) / 1e6


def cache_write_premium(step: str | None, model: str) -> float:
    """Dollars the one call that writes a cached step's prefix pays above a call that reads it."""
    price_in = model_price(model)[0]
    return (PREFIX_CACHE_TOKENS.get(step, 0) * price_in
            * (CACHE_WRITE_SHARE['5m'] - CACHE_READ_SHARE.get(model, .1)) / 1e6)


def split_prefix(prompt) -> list[dict] | None:
    """The prompt as two text blocks, the shared prefix (up to and with CACHE_PREFIX_END) marked for the cache, or
    None when it has no such prefix (or one too short to be cached)."""
    if not isinstance(prompt, str):
        return None
    end = prompt.find(CACHE_PREFIX_END)
    if end < 0:
        return None
    end += len(CACHE_PREFIX_END)
    head, tail = prompt[:end], prompt[end:]
    if len(head) < CACHE_MIN_CHARS or not tail.strip():
        return None
    return [{'type': 'text', 'text': head, 'cache_control': {'type': 'ephemeral'}}, {'type': 'text', 'text': tail}]


class _PrefixGate:
    """One cached prefix of an engine: set once the request that writes it has started streaming."""

    def __init__(self):
        self.started = threading.Event()
        self.used = time.monotonic()


class Route(NamedTuple):
    """Where one step's request goes. routed_model is the route-table choice before the budget spoke."""
    step: str
    model: str
    effort: str | None
    routed_model: str
    reason: str  # 'route', 'over_soft_cap', 'soft_cap', 'unavailable' or 'off'
    projected_usd: float
    max_tokens: int | None = None  # the caller's, raised by routed_max_tokens when the route thinks longer


class Budget:
    """Dollars one run has spent, plus what in-flight requests are expected to spend.

    Reservations matter because chapters run in parallel: without them every parallel request
    would see the same spent total and could together cross the hard cap.
    """

    def __init__(self, soft: float = RUN_BUDGET, hard: float = RUN_HARD_CAP):
        self.soft, self.hard = soft, hard
        self.spent = 0.0
        self.reserved = 0.0
        self.lock = threading.Lock()

    def committed(self) -> float:
        return self.spent + self.reserved

    def snapshot(self) -> dict:
        with self.lock:
            return {'soft_cap_usd': self.soft, 'hard_cap_usd': self.hard, 'spent_usd': round(self.spent, 4),
                    'reserved_usd': round(self.reserved, 4)}

    def book(self, cost: float, hold: 'Hold | None' = None) -> None:
        """Add a finished call's real cost and drop its reservation in the same step, so a parallel
        check never sees the call twice (once spent, once still reserved)."""
        with self.lock:
            self.spent += cost
            if hold is not None:
                hold.drop()


class Hold:
    """One routed request's reservation, from routing until its cost is booked or it fails."""

    def __init__(self, budget: Budget, amount: float):
        # The caller holds budget.lock, so choosing the route and reserving it are one step.
        self.budget, self.amount = budget, amount
        budget.reserved += amount

    def drop(self) -> None:
        """Release the reservation; the caller holds budget.lock. A second call does nothing."""
        self.budget.reserved = max(0.0, self.budget.reserved - self.amount)
        self.amount = 0.0

    def release(self) -> None:
        with self.budget.lock:
            self.drop()


def opening_model() -> str:
    """Model for the fear opening chapter, or '' (the default) to keep the engine's own model.

    Off unless CLAUDE_OPENING_MODEL is set, e.g. to claude-fable-5-2 after it wins the blind test.
    """
    return setting('CLAUDE_OPENING_MODEL', '')


def has_credentials() -> bool:
    return bool(setting('ANTHROPIC_API_KEY') or setting('ANTHROPIC_AUTH_TOKEN'))


def public_blocked() -> bool:
    """A shared link lets other people start jobs. Never spend the owner's Claude
    credits on them unless LOCAL_SHORTS_PUBLIC_CLAUDE=1 allows it."""
    return (bool(os.environ.get('LOCAL_SHORTS_PUBLIC_ORIGIN', '').strip())
            and not truthy(setting('LOCAL_SHORTS_PUBLIC_CLAUDE', '0')))


def claude_allowed() -> bool:
    """Claude may be offered (for example in SEO Studio): a key is set and sharing permits it."""
    return has_credentials() and not public_blocked()


def engine_name() -> str:
    """'claude' when credentials exist (default), else 'ollama'. LOCAL_SHORTS_AI overrides."""
    if public_blocked():
        return 'ollama'
    choice = setting('LOCAL_SHORTS_AI', 'auto').lower()
    if choice in ('claude', 'ollama'):
        return choice
    return 'claude' if has_credentials() else 'ollama'


def default_engine(*, kind: str = 'long') -> 'ClaudeEngine | None':
    """A new per-job ClaudeEngine when Claude is selected; None selects the local Ollama path."""
    return engine_for('auto', kind=kind)


def engine_for(choice: str = 'auto', *, kind: str = 'long') -> 'ClaudeEngine | None':
    """Engine for an explicit choice: 'claude', 'ollama', or 'auto' (LOCAL_SHORTS_AI / key present).

    kind ('long' or 'short') sizes the run's Claude budget.
    """
    choice = engine_name() if choice == 'auto' else choice
    if choice == 'ollama':
        return None
    if choice != 'claude':
        raise ValueError("AI engine must be 'auto', 'claude' or 'ollama'.")
    if not has_credentials():
        raise AIError('Claude is selected but no ANTHROPIC_API_KEY is set. Add it to the .env file.')
    return ClaudeEngine(kind=kind)


def status() -> dict:
    """Display-safe engine description; never includes credentials."""
    name = engine_name()
    return {'engine': name, 'model': setting('CLAUDE_MODEL', MODEL) if name == 'claude' else 'local Ollama',
            'configured': has_credentials() if name == 'claude' else True,
            'fast_mode': name == 'claude' and truthy(setting('CLAUDE_FAST_MODE', '0'))}


def truthy(value: str) -> bool:
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def strict_schema(schema):
    """Adapt a JSON schema for structured outputs: closed objects, every field required,
    and constraints the API does not accept removed (callers validate them in Python)."""
    if isinstance(schema, list):
        return [strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {key: strict_schema(value) for key, value in schema.items() if key not in UNSUPPORTED_SCHEMA_KEYS}
    if result.get('type') == 'object' or 'properties' in result:
        properties = result.get('properties', {})
        result['additionalProperties'] = False
        result['required'] = list(properties)
    return result


def form_key(schema) -> str:
    return hashlib.sha1(json.dumps(schema, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def grammar_refused(exc) -> bool:
    """True for the 400 the API gives when a strict answer format is too large to compile."""
    text = str(getattr(exc, 'message', '') or exc).lower()
    return any(hint in text for hint in GRAMMAR_REFUSALS)


def form_problems(data, schema, path: str = '$', limit: int = 6) -> list[str]:
    """Where data breaks a strict_schema()-style schema: types, required and unknown properties, enums.
    Used only for answers written without the API's strict format. At most limit problems, first found first."""
    problems: list[str] = []

    def walk(value, node, where):
        if len(problems) >= limit or not isinstance(node, dict):
            return
        options = node.get('anyOf') or node.get('oneOf')
        if options:
            if not any(not form_problems(value, option, where, 1) for option in options):
                problems.append(f'{where}: matches none of the allowed shapes')
            return
        kinds = node.get('type')
        kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
        checks = {'object': lambda v: isinstance(v, dict), 'array': lambda v: isinstance(v, list),
                  'string': lambda v: isinstance(v, str), 'boolean': lambda v: isinstance(v, bool),
                  'integer': lambda v: isinstance(v, int) and not isinstance(v, bool),
                  'number': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                  'null': lambda v: v is None}
        if kinds and not any(checks.get(kind, lambda v: True)(value) for kind in kinds):
            problems.append(f'{where}: expected {"/".join(kinds)}')
            return
        if 'enum' in node and value not in node['enum']:
            problems.append(f'{where}: {str(value)[:40]!r} is not one of {node["enum"][:8]}')
        if isinstance(value, dict):
            properties = node.get('properties') or {}
            for key in node.get('required') or []:
                if key not in value:
                    problems.append(f'{where}.{key}: missing')
            if node.get('additionalProperties') is False:
                for key in value:
                    if key not in properties:
                        problems.append(f'{where}.{key}: not allowed')
            for key, child in properties.items():
                if key in value:
                    walk(value[key], child, f'{where}.{key}')
        elif isinstance(value, list) and isinstance(node.get('items'), dict):
            for index, item in enumerate(value):
                walk(item, node['items'], f'{where}[{index}]')

    walk(data, schema, path)
    return problems[:limit]


def allowed_output(exc, body: dict) -> int:
    """The answer length to send a request once more with, when the API refused it as more than the model may write (a model
    set in .env whose limit nobody could say, a limit that changed), else 0: the length the refusal names, or
    ROUTED_MAX_TOKENS when it names none. A named length is remembered for the model, so its next request asks for that at
    once."""
    asked = body.get('max_tokens') or 0
    text = str(getattr(exc, 'message', '') or exc)
    if type(exc).__name__ != 'BadRequestError' or 'max_tokens' not in text or asked <= ROUTED_MAX_TOKENS:
        return 0
    named = [int(number.replace(',', '')) for number in re.findall(r'\d[\d,]{3,}', text)]
    allowed = max((number for number in named if ROUTED_MAX_TOKENS <= number < asked), default=0)
    if allowed:
        with _loose_lock:
            _asked_output[body.get('model') or ''] = allowed
    return allowed or ROUTED_MAX_TOKENS


def send(sdk, body: dict, on_start=None):
    """One request (send_once), and once more with a shorter answer length when the API refuses the length asked for: a
    refused request costs nothing, and a video must not stop on it."""
    try:
        return send_once(sdk, body, on_start)
    except Exception as exc:  # noqa: BLE001 - only the one refusal is handled; everything else is raised as it came
        allowed = allowed_output(exc, body)
        if not allowed:
            raise
        log.warning('%s may write %s tokens at most, not %s: asked again with that', body.get('model'), allowed, body.get('max_tokens'))
        return send_once(sdk, dict(body, max_tokens=allowed), on_start)


def send_once(sdk, body: dict, on_start=None):
    """One request. The real SDK streams it (a long thinking turn never hits a read timeout, and max_tokens can go
    past the non-streaming limit); a client without .stream (the test fakes) is sent a plain create.
    on_start is called once the answer has started streaming (its first event: the prompt is read and its cache
    written), or when the request ends or fails before that."""
    messages = sdk.beta.messages
    stream = getattr(messages, 'stream', None)
    try:
        if stream is None:
            return messages.create(**body)
        with stream(**body) as events:
            if on_start is not None and hasattr(type(events), '__next__'):
                try:
                    next(events)
                except StopIteration:
                    pass
                on_start()
            return events.get_final_message()
    finally:
        if on_start is not None:
            on_start()


def most_output(model: str, sized: int | None = None) -> int:
    """The max_tokens a request is sent with: all its model can write. A model that is not in MODEL_MAX_OUTPUT (one set
    in .env) is asked about once, a free request; when nobody can say, the caller's own size is kept, so a request is never
    refused as larger than its model allows."""
    with _loose_lock:
        asked = _asked_output.get(model)  # What the API itself said (the Models API, or a refusal: allowed_output).
    if asked is None and model in MODEL_MAX_OUTPUT:
        return MODEL_MAX_OUTPUT[model]
    if asked is None:
        try:
            asked = int(getattr(_sdk_client().models.retrieve(model), 'max_tokens', 0) or 0)
        except Exception:  # noqa: BLE001 - no network, no such model, a client that cannot ask: the caller's size
            asked = 0
        with _loose_lock:
            _asked_output[model] = asked
    return asked or max(sized or 0, ROUTED_MAX_TOKENS)


def with_form(system, form: dict):
    """The system prompt with the answer format written out. A list of blocks (a cached prefix) keeps its blocks
    and their cache marks unchanged and gets the format as one more block after them."""
    note = LOOSE_FORM_NOTE.lstrip(chr(10)) + json.dumps(form, ensure_ascii=False)
    if isinstance(system, list):
        return list(system) + [{'type': 'text', 'text': note}]
    return (system or '') + chr(10) * 2 + note


def loose_json(text: str):
    """The JSON object in an answer written without the strict format (code fences and stray prose removed)."""
    text = (text or '').strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end <= start:
        raise json.JSONDecodeError('no JSON object found', text, 0)
    return json.loads(text[start:end + 1])


def _sdk_client():
    global _client
    with _client_lock:
        if _client is None:
            import anthropic
            load_env()
            # Requests retry on rate limits, overload and connection errors.
            _client = anthropic.Anthropic(max_retries=3, timeout=300.0)
        return _client


def _dropped():
    """The errors of the SDK's own transport. It wraps them before an answer starts, but not while one is streaming."""
    try:
        import httpx2 as transport
    except ImportError:  # an older SDK
        import httpx as transport
    return transport.HTTPError


def _friendly(exc: Exception, label: str, override: str | None = None,
              hint: str = 'CLAUDE_OPENING_MODEL') -> AIError:
    """A display-safe AIError; hint names the setting that chose an override model."""
    import anthropic
    if isinstance(exc, anthropic.AuthenticationError):
        message = 'Claude rejected the API key. Check ANTHROPIC_API_KEY in the .env file.'
    elif isinstance(exc, anthropic.PermissionDeniedError):
        return ModelUnavailable(f'{label}: This API key is not allowed to use the requested Claude model or feature.')
    elif isinstance(exc, anthropic.NotFoundError):
        return ModelUnavailable(f'{label}: ' + (f'The Claude model {override} was not found. Check {hint}.' if override
                                                else 'The configured Claude model was not found. Check CLAUDE_MODEL.'))
    elif isinstance(exc, anthropic.RateLimitError):
        message = 'Claude rate limit reached after retries. Wait a minute, then retry.'
    elif isinstance(exc, anthropic.BadRequestError):
        message = f'Claude rejected the request: {getattr(exc, "message", exc)}'
    elif isinstance(exc, anthropic.APITimeoutError):
        message = 'Claude did not respond in time. Retry; long videos may need a stable connection.'
    elif isinstance(exc, anthropic.APIConnectionError):
        message = 'Cannot reach the Claude API. Check the internet connection.'
    elif isinstance(exc, anthropic.APIStatusError):
        message = f'Claude API error {exc.status_code}. Retry shortly.'
    else:
        message = str(exc)
    return AIError(f'{label}: {message}')


class ClaudeEngine:
    """One job's Claude access. Shares the HTTP client; records its own usage and guards its budget."""

    name = 'claude'

    def __init__(self, model: str | None = None, *, fast: bool | None = None,
                 max_parallel: int | None = None, kind: str = 'long'):
        self.model = model or setting('CLAUDE_MODEL', MODEL)
        self.fast = truthy(setting('CLAUDE_FAST_MODE', '0')) if fast is None else bool(fast)
        self.max_parallel = max(1, max_parallel or int(setting('CLAUDE_MAX_PARALLEL', '8')))
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self.max_parallel)
        # Read once per job, like the model: a run never changes routes half way through.
        self.routes_on = routes_enabled()
        self.routes = route_table()
        self.budget = Budget(*run_caps(kind))
        # Optional: step -> dollars still needed after one request of it (judge.Guard.ahead, set by autopilot).
        self.ahead = None
        # Optional: step -> may it keep its route table's higher effort (judge.Guard.upgrade, GUARDED_EFFORT)?
        self.upgrade = None
        # Prompt caching of the prefix the chapter calls share (CACHED_STEPS); CLAUDE_PREFIX_CACHE=off turns it off.
        self.prefix_cache = setting('CLAUDE_PREFIX_CACHE', 'on').lower() not in ('off', '0', 'false', 'no')
        self._prefix_gates: dict[str, _PrefixGate] = {}
        self._gate_lock = threading.Lock()

    def _after(self, step: str) -> float:
        """Dollars still needed after this request (0 without a guard). Never takes the budget lock."""
        if not callable(self.ahead):
            return 0.0
        try:
            return max(0.0, float(self.ahead(step)))
        except Exception:  # noqa: BLE001 - without an answer the exemption is not given (see _choose)
            return float('inf')

    def _upgraded(self, step: str) -> bool:
        """May a GUARDED_EFFORT step keep its route table's higher effort? Yes without a guard (as before)."""
        if not callable(self.upgrade):
            return True
        try:
            return bool(self.upgrade(step))
        except Exception:  # noqa: BLE001 - the guard is a help, never a new way for a run to fail
            return True

    def _fast_for(self, model: str) -> bool:
        """This engine will ask model for fast mode (and the budget must price it that way)."""
        return self.fast and fast_supported(model)

    def _prefix_turn(self, key: str) -> tuple[_PrefixGate, bool]:
        """(the gate of this prefix, True if this request writes it). A prefix unused for CACHE_FRESH_SECONDS is
        written again by the next request."""
        now = time.monotonic()
        with self._gate_lock:
            gate = self._prefix_gates.get(key)
            if gate is None or (gate.started.is_set() and now - gate.used > CACHE_FRESH_SECONDS):
                gate = self._prefix_gates[key] = _PrefixGate()
                return gate, True
            gate.used = now
            return gate, False

    def route_for(self, step: str, *, effort: str | None = None, model: str | None = None,
                  max_tokens: int | None = None, label: str = 'Claude request') -> Route:
        """The model and effort this step would use now, given what the run has spent.

        The routed model is kept only while the projected cost keeps the run under the soft cap;
        otherwise the step falls back to Opus 5.5, and if even Opus would cross the hard cap this
        raises AIError, so no request is sent. effort is the caller's own, used for the fallback.
        model is an explicit choice (such as CLAUDE_OPENING_MODEL) that replaces the table's.
        An unknown step raises ValueError.
        """
        check_step(step)
        with self.budget.lock:
            return self._choose(step, effort, model, max_tokens, label)

    def _choose(self, step, effort, model, max_tokens, label, *, unavailable=False) -> Route:
        if not self.routes_on:
            chosen = model or self.model
            return Route(step, chosen, effort, chosen, 'off', 0.0, max_tokens)
        table_model, table_effort = self.routes[step]
        wanted, wanted_effort = model or table_model or self.model, table_effort or effort
        if (step in GUARDED_EFFORT and effort and _effort_rank(wanted_effort) > _effort_rank(effort)
                and not self._upgraded(step)):
            wanted_effort = effort  # the guard refused the higher effort: the caller's own
        committed, budget = self.budget.committed(), self.budget
        room = budget.hard - committed  # The worst case of a request (every token it may write) must fit here too.
        tokens = routed_max_tokens(wanted, wanted_effort, effort, max_tokens)
        cost = projected_cost(step, wanted, wanted_effort, tokens, fast=self._fast_for(wanted))
        # A guarded step keeps its routed (dearer) model only when the mandatory calls still ahead fit after it,
        # under the soft cap or past it. Without a guard (the explainer) nothing changes: it routes as before and
        # drops to Opus past the soft cap.
        lighter = bool(effort) and _effort_rank(effort) < _effort_rank(wanted_effort)  # the caller has a cheaper way
        if step in CAPPED_SHARES and committed + cost <= budget.hard:
            least = capped_max_tokens(step, wanted, wanted_effort, tokens, room, fast=self._fast_for(wanted))
            over = worst_cost(step, wanted, least, fast=self._fast_for(wanted)) > room + 1e-9
            if over and lighter:
                wanted_effort = effort
                tokens = routed_max_tokens(wanted, wanted_effort, effort, max_tokens)
                cost = projected_cost(step, wanted, wanted_effort, tokens, fast=self._fast_for(wanted))
            elif over and step == 'judge':
                raise AIError(f'{label}: this run has about ${committed:.2f} of Claude spent or in progress, and the '
                              f'"{step}" step could cross the ${budget.hard:.2f} limit (CLAUDE_RUN_HARD_CAP).')
        guarded = step in GUARDED_EXEMPT and callable(self.ahead) and wanted != BUDGET_FALLBACK_MODEL
        fits_ahead = not guarded or committed + cost + self._after(step) <= budget.hard
        if not unavailable and fits_ahead and committed + cost <= budget.soft:
            return Route(step, wanted, wanted_effort, wanted, 'route', cost,
                         capped_max_tokens(step, wanted, wanted_effort, tokens, room,
                                           fast=self._fast_for(wanted)))
        # Opus is already the cheapest choice: between the caps it still runs. So does an exempt step (the judge),
        # and a guarded one (the opening, the package) when what is still ahead fits after it.
        exempt = step in SOFT_CAP_EXEMPT and (guarded and fits_ahead if step in GUARDED_EXEMPT else True)
        if (not unavailable and (wanted == BUDGET_FALLBACK_MODEL or exempt)
                and committed + cost <= budget.hard):
            return Route(step, wanted, wanted_effort, wanted, 'over_soft_cap', cost,
                         capped_max_tokens(step, wanted, wanted_effort, tokens, room,
                                           fast=self._fast_for(wanted)))
        # The fallback runs at the caller's effort (what the call was before routing), or the table's if the
        # caller gave none.
        fallback_effort = effort or wanted_effort
        tokens = routed_max_tokens(BUDGET_FALLBACK_MODEL, fallback_effort, effort, max_tokens)
        cost = projected_cost(step, BUDGET_FALLBACK_MODEL, fallback_effort, tokens,
                              fast=self._fast_for(BUDGET_FALLBACK_MODEL))
        if committed + cost <= budget.hard:
            return Route(step, BUDGET_FALLBACK_MODEL, fallback_effort, wanted,
                         'unavailable' if unavailable else 'soft_cap', cost,
                         capped_max_tokens(step, BUDGET_FALLBACK_MODEL, fallback_effort, tokens, room,
                                           fast=self._fast_for(BUDGET_FALLBACK_MODEL)))
        # committed, not spent: requests still running count too, and the message must match the check.
        raise AIError(f'{label}: this run has about ${committed:.2f} of Claude spent or in progress, and the '
                      f'"{step}" step (about ${cost:.2f}) would cross the ${budget.hard:.2f} limit. '
                      'Raise CLAUDE_RUN_HARD_CAP in the .env file to allow more.')

    def ask_json(self, system: str, prompt: str, schema: dict, *, effort: str | None = None,
                 max_tokens: int = 8000, label: str = 'Claude request', timeout: float = 240,
                 images: list[tuple[str, bytes]] | None = None, retries: int = 3,
                 model: str | None = None, step: str | None = None) -> dict:
        """One structured-output request. Raises AIError on refusal, truncation or API failure.

        images are (caption, JPEG bytes) pairs shown to Claude before the prompt, each under its caption.
        timeout is per attempt: a request that may not hold up the work passes a small retries.
        model overrides the engine's model for this request only (the optional Fable opening).
        step (a ROUTES key such as 'plan' or 'chapter') lets the route table and the run budget pick the
        model and effort; without it the request is exactly what it was before routing existed. An unknown
        step raises ValueError. effort defaults to 'low'; with a step, always pass the effort the call used
        before routing, because a step pushed back to Opus by the budget runs at that effort.
        """
        options = dict(label=label, timeout=timeout, images=images, retries=retries)
        if step is None and callable(self.ahead):  # A guarded video: no call may cross the cap, named or not.
            with self.budget.lock:
                worst = worst_cost(None, model or self.model, max_tokens, fast=self._fast_for(model or self.model))
                if self.budget.committed() + worst > self.budget.hard:
                    raise AIError(f'{label}: this request could cross the ${self.budget.hard:.2f} limit '
                                  '(CLAUDE_RUN_HARD_CAP).')
                hold = Hold(self.budget, worst)
            return self._release(hold, lambda: self._ask(system, prompt, schema, effort=effort or 'low', model=model,
                                                         max_tokens=max_tokens, hold=hold, **options))
        if step is None:
            return self._ask(system, prompt, schema, effort=effort or 'low', model=model, max_tokens=max_tokens,
                             **options)
        check_step(step)
        with self.budget.lock:
            route = self._choose(step, effort, model, max_tokens, label)
            hold = Hold(self.budget, route.projected_usd)
        if route.reason == 'off':
            return self._release(hold, lambda: self._ask(system, prompt, schema, effort=effort or 'low',
                                                          model=model, max_tokens=max_tokens, step=step,
                                                          route=route, hold=hold, **options))
        # Name the setting that picked a model, so a missing model points at the right line of .env.
        hint = 'CLAUDE_OPENING_MODEL' if model else f'CLAUDE_ROUTE_{step.upper()}'
        try:
            return self._release(hold, lambda: self._ask(system, prompt, schema, effort=route.effort,
                                                          model=route.model, max_tokens=route.max_tokens,
                                                          step=step, route=route, hint=hint, hold=hold, **options))
        except AnswerLost:  # Booked in _ask. Asked once more, when the cap has room for it.
            log.warning('%s: the answer was lost on the way; it is asked for once more', label)
            with self.budget.lock:
                route = self._choose(step, effort, model, max_tokens, label)
                hold = Hold(self.budget, route.projected_usd)
            return self._release(hold, lambda: self._ask(system, prompt, schema, effort=route.effort,
                                                          model=route.model, max_tokens=route.max_tokens, step=step,
                                                          route=route, hint=hint, hold=hold, **options))
        except ModelUnavailable:
            # A key without access to a model the route table chose still gets the video. An explicit model,
            # or the engine's own CLAUDE_MODEL, must fail loudly so a wrong setting is seen, not hidden.
            if model or route.model in (BUDGET_FALLBACK_MODEL, self.model):
                raise
        with self.budget.lock:
            route = self._choose(step, effort, None, max_tokens, label, unavailable=True)
            hold = Hold(self.budget, route.projected_usd)
        return self._release(hold, lambda: self._ask(system, prompt, schema, effort=route.effort,
                                                      model=route.model, max_tokens=route.max_tokens, step=step,
                                                      route=route, hold=hold, **options))

    def _release(self, hold: Hold, send):
        """Run send(). A booked call already dropped its reservation; a failed one drops it here."""
        try:
            return send()
        finally:
            hold.release()

    def _ask(self, system: str, prompt: str, schema: dict, *, effort: str, max_tokens: int, label: str,
             timeout: float, images, retries: int, model: str | None, step: str | None = None,
             route: Route | None = None, hint: str = 'CLAUDE_OPENING_MODEL', hold: Hold | None = None) -> dict:
        import anthropic
        content = prompt
        if images:
            content = []
            for caption, data in images:
                content.append({'type': 'text', 'text': caption})
                content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                                            'data': base64.b64encode(data).decode('ascii')}})
            content.append({'type': 'text', 'text': prompt})
        override = model if model and model != self.model else None
        model = override or self.model
        if model.startswith(SLOW_MODEL_PREFIXES):
            timeout = max(timeout, SLOW_MODEL_TIMEOUT)
        form = strict_schema(schema)
        key = form_key(form)
        with _loose_lock:
            loose = key in _loose_forms

        def build(loose: bool, extra: str = '') -> dict:
            # No 'thinking' field: Opus 5.6 and Fable 5.x always think adaptively and reject other settings.
            request = {
                'model': model, 'max_tokens': most_output(model, max_tokens),  # never the caller's size: see MODEL_MAX_OUTPUT
                'system': with_form(system, form) if loose else system,
                'messages': [{'role': 'user', 'content': content if not extra else
                              (content + extra if isinstance(content, str) else content + [{'type': 'text',
                                                                                           'text': extra}])}],
                'output_config': ({'effort': effort} if loose else
                                  {'effort': effort, 'format': {'type': 'json_schema', 'schema': form}}),
                # A safety decline is re-run on Anthropic's recommended fallback model.
                'betas': [FALLBACK_BETA], 'fallbacks': 'default',
            }
            return request

        on_start = None
        cached = split_prefix(content) if self.prefix_cache and step in CACHED_STEPS and not images else None
        if cached is not None:
            content = cached
            # One cache entry per model, effort, system prompt, answer format and prefix (any change is a miss).
            gate_key = hashlib.sha256(json.dumps(
                [model, effort, self._fast_for(model), system, key, cached[0]['text']], ensure_ascii=False,
                sort_keys=True, default=str).encode('utf-8')).hexdigest()
            gate, leader = self._prefix_turn(gate_key)
            if leader:
                on_start = gate.started.set
            else:
                gate.started.wait(CACHE_LEAD_WAIT)  # before taking a slot: the writer may need one
        request = build(loose)
        client = _sdk_client()
        started = time.perf_counter()
        attempts = [True, False] if self._fast_for(model) else [False]
        response, speed = None, 'standard'
        with self._slots:
            for fast in attempts:
                body = dict(request, speed='fast') if fast else request
                try:
                    # Fast mode has its own rate limit: fall back to standard speed at once.
                    sdk = client.with_options(timeout=timeout, max_retries=0 if fast else max(0, retries))
                    try:
                        response = send(sdk, body, on_start)
                    except anthropic.BadRequestError as exc:
                        if loose or not grammar_refused(exc):
                            raise
                        # The format is too large to compile: the same request again, with the format written out.
                        with _loose_lock:
                            _loose_forms.add(key)
                        loose, request = True, build(True)
                        body = dict(request, speed='fast') if fast else request
                        response = send(sdk, body, on_start)
                    speed = 'fast' if fast else 'standard'
                    break
                except (anthropic.RateLimitError, anthropic.BadRequestError,
                        anthropic.PermissionDeniedError) as exc:
                    if not fast:
                        raise _friendly(exc, label, override, hint) from None
                    text = str(getattr(exc, 'message', exc)).lower()
                    if not isinstance(exc, anthropic.RateLimitError) and ('speed' in text or 'fast' in text):
                        _fast_rejected.add(model)
                except _dropped() as exc:
                    self._book_lost(label, model, effort, max_tokens, started, step=step, route=route, hold=hold)
                    raise AnswerLost(f'{label}: the connection dropped while Claude was answering '
                                     f'({type(exc).__name__}). Check the internet connection.') from None
                except anthropic.APIError as exc:
                    if not fast:
                        raise _friendly(exc, label, override, hint) from None
        seconds = time.perf_counter() - started
        usage = getattr(response, 'usage', None)
        # 'model' is the one that served the answer (a fallback model after a decline); 'requested_model' is
        # the one asked for, which prices the call when the serving model has no price here. 'routed_model'
        # is the route table's choice before the budget or a missing model moved the step elsewhere.
        record = {'label': label, 'model': getattr(response, 'model', None) or model, 'requested_model': model,
                  'speed': speed,
                  'effort': effort, 'seconds': round(seconds, 3),
                  'input_tokens': int(getattr(usage, 'input_tokens', 0) or 0),
                  'output_tokens': int(getattr(usage, 'output_tokens', 0) or 0),
                  'cache_read_input_tokens': int(getattr(usage, 'cache_read_input_tokens', 0) or 0),
                  'cache_creation_input_tokens': int(getattr(usage, 'cache_creation_input_tokens', 0) or 0),
                  # The 1-hour part of the cache write (priced at 2x in call_cost); 0 when there was none.
                  'cache_creation_1h_input_tokens': int(getattr(getattr(usage, 'cache_creation', None),
                                                                'ephemeral_1h_input_tokens', 0) or 0),
                  'stop_reason': response.stop_reason}
        if step is not None:
            record.update(step=step, routed_model=route.routed_model if route else model,
                          route=route.reason if route else 'off')
        cost = call_cost(record)
        record['cost_usd'] = round(cost, 6)
        with self._lock:
            self.calls.append(record)
        # Every call counts toward the run, including ones without a step and ones that end in an error.
        self.budget.book(cost, hold)
        if response.stop_reason == 'refusal':
            details = getattr(response, 'stop_details', None)
            category = getattr(details, 'category', None) or 'policy'
            raise AIError(f'{label}: Claude declined this content ({category}).')
        if response.stop_reason == 'max_tokens':
            raise AIError(f'{label}: the response was cut off at max_tokens.')
        # After a server-side fallback, only the text following the last switch is the answer.
        blocks = list(response.content)
        last_switch = max((i for i, block in enumerate(blocks) if block.type == 'fallback'), default=-1)
        text = ''.join(block.text for block in blocks[last_switch + 1:] if block.type == 'text')
        # Opus 5.6 ends an answer that broke the strict format with a reason of its own. It is paid for, so it is read and
        # mended like an answer written without the format, not thrown away.
        if loose or response.stop_reason == 'schema_enforcement_failed':
            return self._loose_answer(text, form, label=label, repair=lambda note: self._repair(
                client, build(True, note), timeout=timeout, retries=retries, model=model, label=label,
                step=step, route=route, effort=effort, hold=hold, override=override, hint=hint))
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AIError(f'{label}: Claude returned invalid JSON ({exc}).') from None
        if not isinstance(data, dict):
            raise AIError(f'{label}: expected a JSON object.')
        return data

    def _book_lost(self, label, model, effort, max_tokens, started, *, step, route, hold) -> None:
        """An answer that never arrived is paid for all the same: its call is recorded at its expected size."""
        lost = {'label': label, 'model': model, 'requested_model': model, 'speed': 'standard', 'effort': effort,
                'seconds': round(time.perf_counter() - started, 3),
                'input_tokens': STEP_TOKENS.get(step, DEFAULT_STEP_TOKENS)[0],
                'output_tokens': int(min(max_tokens, expected_output(step, model, effort))),
                'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0,
                'cache_creation_1h_input_tokens': 0, 'stop_reason': 'lost'}
        if step is not None:
            lost.update(step=step, routed_model=route.routed_model if route else model,
                        route=route.reason if route else 'off')
        lost['cost_usd'] = round(call_cost(lost), 6)
        with self._lock:
            self.calls.append(lost)
        self.budget.book(lost['cost_usd'], hold)

    def _loose_answer(self, text: str, form: dict, *, label: str, repair) -> dict:
        """An answer written without the strict format: parsed and checked here. One repair request (booked like
        any other) is sent when it does not fit; a second misfit is an AIError."""
        for attempt in (1, 2):
            try:
                data = loose_json(text)
                problems = form_problems(data, form) if isinstance(data, dict) else ['$: expected a JSON object']
            except json.JSONDecodeError as exc:
                data, problems = None, [f'invalid JSON ({exc})']
            if not problems:
                return data
            if attempt == 2:
                raise AIError(f'{label}: Claude returned an answer that does not fit the form '
                              f'({"; ".join(problems[:3])}).')
            text = repair('\n\nYour previous answer could not be used: ' + '; '.join(problems) +
                          '. Return the complete JSON object again, following the schema exactly.')
        raise AIError(f'{label}: no usable answer.')  # not reached

    def _repair(self, client, request: dict, *, timeout: float, retries: int, model: str, label: str, step,
                route, effort: str, hold, override, hint) -> str:
        """Send one repair request for a loose-format answer; book its cost; return its answer text."""
        import anthropic
        last = next((c.get('cost_usd', 0.0) for c in reversed(self.calls) if c.get('label') == label), 0.0)
        with self.budget.lock:
            room = self.budget.hard - self.budget.spent - self.budget.reserved
        if last > room:
            raise AIError(f'{label}: a repair request would pass the run hard cap (CLAUDE_RUN_HARD_CAP '
                          f'${self.budget.hard:.2f}); the answer did not fit the form.')
        started = time.perf_counter()
        try:
            with self._slots:
                response = send(client.with_options(timeout=timeout, max_retries=max(0, retries)), request)
        except _dropped() as exc:
            self._book_lost(label + ' (repair)', model, effort, request['max_tokens'], started, step=step, route=route,
                            hold=None)
            raise AIError(f'{label}: the connection dropped during the repair ({type(exc).__name__}).') from None
        except anthropic.APIError as exc:
            raise _friendly(exc, label, override, hint) from None
        usage = getattr(response, 'usage', None)
        record = {'label': label + ' (repair)', 'model': getattr(response, 'model', None) or model,
                  'requested_model': model, 'speed': 'standard', 'effort': effort,
                  'seconds': round(time.perf_counter() - started, 3),
                  'input_tokens': int(getattr(usage, 'input_tokens', 0) or 0),
                  'output_tokens': int(getattr(usage, 'output_tokens', 0) or 0),
                  'cache_read_input_tokens': int(getattr(usage, 'cache_read_input_tokens', 0) or 0),
                  'cache_creation_input_tokens': int(getattr(usage, 'cache_creation_input_tokens', 0) or 0),
                  'cache_creation_1h_input_tokens': 0, 'stop_reason': response.stop_reason}
        if step is not None:
            record.update(step=step, routed_model=route.routed_model if route else model,
                          route=route.reason if route else 'off')
        cost = call_cost(record)
        record['cost_usd'] = round(cost, 6)
        with self._lock:
            self.calls.append(record)
        self.budget.book(cost, None)
        if response.stop_reason in ('refusal', 'max_tokens'):
            raise AIError(f'{label}: the repair answer ended with {response.stop_reason}.')
        blocks = list(response.content)
        last_switch = max((i for i, block in enumerate(blocks) if block.type == 'fallback'), default=-1)
        return ''.join(block.text for block in blocks[last_switch + 1:] if block.type == 'text')

    def map(self, function, items) -> list:
        """Run function over items concurrently (I/O bound); keeps order, re-raises the first error."""
        items = list(items)
        if len(items) <= 1:
            return [function(item) for item in items]
        with ThreadPoolExecutor(max_workers=min(len(items), self.max_parallel),
                                thread_name_prefix='claude') as pool:
            return list(pool.map(function, items))

    def summary(self, since: int = 0) -> dict:
        """Usage and estimated cost of this engine's calls (optionally from call index since).

        by_step shows where the money went (calls without a step are grouped as 'other'), and
        budget shows the run's caps and its whole spend so far, whatever since is.
        """
        with self._lock:
            calls = list(self.calls[since:])
        totals = {key: sum(c[key] for c in calls) for key in
                  ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens')}
        cost = sum(call_cost(call) for call in calls)
        return {'engine': 'claude', 'model': self.model, 'fast_mode': self._fast_for(self.model),
                'calls': len(calls), **totals, 'estimated_cost_usd': round(cost, 4),
                'request_seconds': round(sum(c['seconds'] for c in calls), 3),
                'routes': 'on' if self.routes_on else 'off', 'by_step': step_breakdown(calls),
                'budget': self.budget.snapshot()}


def step_breakdown(calls: list[dict]) -> dict:
    """{step: calls, cost, serving models, and how many times the budget or a missing model moved it}."""
    steps: dict[str, dict] = {}
    for call in calls:
        row = steps.setdefault(call.get('step') or 'other', {'calls': 0, 'cost_usd': 0.0, 'models': {},
                                                             'fallbacks': 0})
        row['calls'] += 1
        row['cost_usd'] += call_cost(call)
        row['models'][call['model']] = row['models'].get(call['model'], 0) + 1
        row['fallbacks'] += call.get('route') in ('soft_cap', 'unavailable')
    for row in steps.values():
        row['cost_usd'] = round(row['cost_usd'], 4)
    return steps
