# SEO Studio: setup, APIs, scoring and limitations

SEO Studio extends the existing local FastAPI application at `/seo`. Video
generation remains at `/`. This is a **single-owner local creator workspace**,
not a multi-tenant hosted service. It never publishes to YouTube automatically.

## Start

Restart the existing app, then select **Open SEO Studio** or visit
`http://127.0.0.1:8000/seo`. Use `start_desktop.bat`, the existing desktop launcher,
or:

```powershell
.\.venv\Scripts\python.exe main.py
```

The EXE launcher reads the project source; no launcher rebuild is needed. Keep
the new `seo/` and `static/seo.*` files in the project. Default local rules need
no extra dependency, API key, model download, or GPU. FastAPI and Pydantic are
already dependencies; persistence and NLP use Python's standard library.

`.env.example` documents process environment settings. Only its AI and YouTube
keys (above its "process environment" line) are read from the git-ignored
`.env` file. Set the other variables before starting the app:

```powershell
$env:SEO_OLLAMA_MODEL = 'qwen2.5:7b'
$env:SEO_OLLAMA_GPU_LAYERS = '0' # CPU; optionally 99 for the configured NVIDIA GPU
$env:SEO_YOUTUBE_DAILY_SEARCH_LIMIT = '50'
.\.venv\Scripts\python.exe main.py
```

Optional `SEO_ACCESS_TOKEN` protects session creation with a workspace token.
Optional `YOUTUBE_API_KEY`, in the environment or in `.env`, enables official
public video discovery. Restrict the key to YouTube Data API v3. The main page's
"Find a video for me" uses the same key. Secrets stay on the server and are excluded from
exports, model prompts, client JavaScript and returned error messages.

## Modules and workflow

| Module | Implemented behavior |
|---|---|
| Keyword research | Unicode phrase extraction; related, long-tail and question ideas; lexical/concept clustering; intent; regional dataset matching; filtering/sorting; CSV export |
| Title generator | 10–20 unique options when enough candidates pass validation; styles, evidence, quality ranking, copying, selection, customization and regeneration |
| Tag generator | Source-relevant phrases, deduplication, relevance scores, editable chips, copying and a character budget |
| SEO generator | Primary/secondary phrases, alternatives, extractive description, tags, hashtags, audience suggestions, CTA, valid chapters and per-component regeneration |
| Score analyzer | Live deterministic score, all deductions, field-specific suggestions and safe mechanical fixes |

Saved projects, local search history, JSON exports, creator feedback, light/dark
themes and responsive CSS are included. The **Optimize SEO** button on newly
generated video clips transfers the clip's title, spoken text and language to
the studio using browser session storage. Old jobs may require pasting a script.

English, Telugu and Hindi text are supported, including combining marks. Scripts
are the source of factual content. The offline description generator extracts
sentences and does not translate source text silently. Local AI uses the requested
language, tone and audience; offline tone prioritizes different title styles.
Audience assessment is a readability/source-fit heuristic, not demographic data.

## Video accuracy improvement

When clips are still missing, the pipeline now tries a bounded third pass: extend
a rejected cut to the next spoken unit or combine a nearby proposed setup and
payoff. Up to four repaired proposals per window are independently rescored.
They must pass the existing duration, overlap, hook, context and ending checks;
scores are never inherited from the incomplete cut. The clearly labeled draft
fallback remains available. Clip-only text is passed to SEO to reduce reliance
on unrelated portions of the source video.

This is improved boundary handling, not a measured claim of higher audience
engagement. Transcript-only selection still cannot reliably interpret silent
visual action.

## Sources and provenance

Local ideas are labeled `generated_idea`. Their demand, competition, opportunity
and trend remain `null`. Optional YouTube `search.list` results display original
titles, channels and links attributed to YouTube, and **never** enter keyword
NLP, scoring, model prompts, caches, or stored history. No scraping is used.

The implementation avoids restricted derived YouTube metrics under the
[developer policies](https://developers.google.com/youtube/terms/developer-policies)
and [derived-metrics rules](https://developers.google.com/youtube/terms/derived-metrics-policy).
Explicitly labeled YouTube API metrics are rejected as keyword scoring datasets.
Only import data you have permission to use; provenance claims cannot be
independently authenticated by the app.

Google Trends and commercial keyword providers are **not connected**. Authorized
exports can be imported as JSON; missing live data is never fabricated.

### Dataset format

Upload an array with at most 200 rows. This is a schema example, not a real metric:

```json
[{"keyword":"your phrase","source":"Your licensed dataset name",
  "country":"IN","language":"en","measured_on":"2026-01-01",
  "unit":"monthly_searches","demand":null,"competition":null,"observations":[]}]
```

Demand is nonnegative; unit is `monthly_searches` or `relative_index`. Competition
is the source's normalized 0–100 estimate. Rows match only the selected country
and language and remain `user_supplied_unverified`. Measurements older than 90
days are marked old. Future dates and unordered/duplicate observation dates are
rejected. Optional observations use `{"date":"YYYY-MM-DD","value":0}`.

Trend requires three dated observations in the same series. First-to-last change
above +10% is rising, below −10% is falling, otherwise stable. Opportunity requires
both demand and competition and is a disclosed dataset-derived heuristic:

```
demand signal = min(1, log(1 + monthly searches) / log(100001))
             or min(1, relative index / 100)
opportunity = 100 × demand signal × (1 − competition/100) × relevance/100
```

This arbitrary normalization is not a ranking forecast. Keyword relevance uses
80% token coverage and 20% cosine similarity of term counts with a small curated
multilingual concept dictionary. Clustering uses lexical/concept similarity,
not a trained embedding model.

## Deterministic scoring

Version `local-quality-1.0`; all inputs are independently supplied metadata and
source content. No platform statistics are accepted.

| Component | Checks and points | Maximum |
|---|---|---:|
| Title | Valid limit/characters 8; primary phrase 6; clarity 4; audience fit 2; case/punctuation 5; no absolute promises 5 | 30 |
| Keywords | Grounding 10; secondary relevance 7; question/source sufficiency 4; language 4 | 25 |
| Description | Byte limit/characters 8; opening phrase 5; summary completeness 6; CTA 3; no stuffing 3 | 25 |
| Alignment | Source lexical alignment 10; grounded numbers 5 | 15 |
| Tags | Relevance 2; unique 1; budget 1; presence 1 | 5 |

Every check returns maximum, earned, deducted, field, problem, suggestion and
whether a mechanical fix is available. Deductions account for 100 minus the
score within three-decimal rounding. No metadata earns zero. Missing scripts
reduce confidence. Title rankings scale only the title component to 100.

Classification uses the unrounded score: below 40 Poor; 40–59 Needs improvement;
60–79 Good; 80–89 Excellent; 90–100 Highly optimized. This is an independent
metadata assessment, **not** an official YouTube score, CTR estimate or ranking
guarantee. Lexical matching cannot verify facts.

`SEO_SCORE_WEIGHTS` accepts JSON with the five positive component maxima summing
to 100. Invalid settings fail at startup. Safe optimization removes unsupported
characters, duplicate/irrelevant tags, excessive punctuation and excess length.
It keeps the original if the configured score would decrease. It never invents
facts or automatically repairs unsupported claims.

The editor debounces by 180 ms and calls this same backend scorer; it cancels
stale requests so old scores cannot overwrite newer edits.

## Limits

The generator enforces 100 title characters, 5,000 UTF-8 description bytes, and
500 combined tag characters including commas and phrase quotes, following the
[video resource reference](https://developers.google.com/youtube/data/reference/rest/v3/videos).
The analyzer accepts over-limit inputs to diagnose them. Tags receive only five
points, consistent with their minor role described in
[YouTube's tag guidance](https://support.google.com/youtube/answer/146402).

Chapters require long-form format, actual ordered non-overlapping timestamps,
known duration, a 00:00 start, at least three sections and ten seconds per chapter,
including the last. See [chapter requirements](https://support.google.com/youtube/answer/9884579).
They are suggestions requiring review, not invented times.

## Provider architecture

`seo.providers.GenerationProvider` is the provider interface. The implemented
local AI provider reuses Ollama, with JSON schema generation, two total attempts,
bounded prompts, 120 seconds per generation request and model unloading.
The video pipeline lock prevents concurrent GPU competition. CPU is default;
GPU is optional. Long-script truncation for model prompts produces a warning;
deterministic checks use the full accepted script.

AI titles must have exact source evidence, no new numbers, valid language and
length, and vocabulary grounded in the source or conservative editorial words.
Duplicates and overly similar options are filtered. Rule alternatives are
explicitly labeled when AI is unavailable or validation rejects suggestions.
No paid cloud generation provider is installed.

Sentence Transformers, KeyBERT and spaCy were considered but not installed because
of additional model provisioning/memory costs and the need for a labeled
multilingual evaluation. The current baseline uses Unicode phrase frequency,
curated concepts, cosine similarity and standard-library duplicate matching.
Descriptions are extractive. These choices are transparent and inexpensive;
they are not equivalent to a validated semantic model.

## API and local security

All SEO endpoints except session creation require the HttpOnly SameSite=Strict
`seo_session` cookie and matching `X-SEO-CSRF` header from `POST /api/seo/session`.
Sessions last 24 hours or until server restart. Optional workspace access uses
`Authorization: Bearer <SEO_ACCESS_TOKEN>` only when creating the session.

| Method | Endpoint | Behavior |
|---|---|---|
| POST | `/api/seo/session` | Establish local session |
| GET | `/api/seo/status` | Configuration, usage, local budget |
| POST | `/api/seo/keywords/research` | Source-labeled research |
| POST | `/api/seo/titles/generate` | Ranked title variants |
| POST | `/api/seo/tags/generate` | Tags and budget |
| POST | `/api/seo/metadata/generate` | Full package or requested component |
| POST | `/api/seo/score` | Explainable score |
| POST | `/api/seo/optimize` | Safe fixes with before/after scores |
| GET / DELETE | `/api/seo/history` | List / clear history |
| GET | `/api/seo/history/{id}` | Restore retained search |
| GET / POST | `/api/seo/projects` | List / create projects |
| GET / PUT / DELETE | `/api/seo/projects/{id}` | Read / update / delete |
| GET | `/api/seo/projects/{id}/export` | JSON export |
| POST / DELETE | `/api/seo/feedback` | Save explicit feedback / clear it |

Full schemas: [seo-openapi.json](seo-openapi.json). Inputs reject extra fields,
invalid timelines, nonfinite numbers and oversized content. SEO bodies are capped
at 2 MB. Cross-site requests and untrusted hosts are rejected. Frontend results
use textContent, CSV exports protect against formula injection, and the dashboard
uses a self-only Content Security Policy.

Budgets: 30 generation requests/minute, two simultaneous generation jobs, 300
API requests/minute, 30 session requests/minute. Budgets are shared across the
single-owner workspace. Local results are cached in memory for 15 minutes, up to
128 entries. No external YouTube snippets are cached.

Do not expose this application using `0.0.0.0`. Public hosting needs real
multi-user identity, tenant isolation, TLS, distributed queues/rate limits,
operational monitoring and a separate security review.

## Storage, retention and feedback

Database: `outputs/seo/workspace.sqlite3`, using WAL and short-lived connections.
`seo/migrations/001_initial.sql` creates projects, history, usage and feedback;
`PRAGMA user_version` makes migration idempotent and prevents incompatible
downgrades. SQL values are parameterized. Quota reservations are atomic.

Projects persist until deleted. History retains at most 100 entries for 30 days,
with an opt-out checkbox and separate clear action. Feedback is optional, stores
explicit personalization consent and is **not used for training**. Project
deletion removes its feedback. Usage retains service counts, failures and
processing time for 30 days, without prompt text or keys.

Storage is local but not application-encrypted. Back up the entire `outputs/seo`
directory with the app stopped; restore it before restarting. Do not copy only
the database file while its WAL is changing.

## Cost and quota estimates

Local rules and Ollama incur $0 paid API charges; electricity/hardware cost is
not measured. Status reports actual local call counts and elapsed time, not an
invented provider balance. Optional YouTube discovery attempts one official
search call per request and defaults to 50 attempted calls per UTC day, including
failures. Provider reset times and other applications sharing a project are not
tracked by this counter.

The current [official quota reference](https://developers.google.com/youtube/data/determine_quota_cost)
describes a default of 100 search.list calls per day. Confirm allocation in your
own project console. There is no quota circumvention, automatic paid upgrade,
or paid keyword-data subscription in this implementation.

## Verification and known limits

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
node --check static/seo.js
```

The suite covers existing rendering/queue/download behavior, scoring consistency,
point accounting, multilingual text, input validation, provider failure, local
auth, CSRF, limits, persistence, quotas and the complete metadata API workflow.

The frontend interaction harness uses actual dashboard JavaScript and the real
HTTP API with a small DOM test double:

```powershell
# Start this isolated preview in another terminal first:
.\.venv\Scripts\python.exe -c "from pathlib import Path; import uvicorn; from main import create_app; uvicorn.run(create_app(output_root=Path('outputs/seo-preview')), host='127.0.0.1', port=8003)"
node tests/seo_frontend.mjs
```

It verifies sessions, research/titles/package rendering, isolated regeneration,
live scoring, tags, copy behavior, project saving, themes and limit feedback.
It does **not** verify browser layout or actual clipboard permissions.

Optional actual model check: `python tests/smoke_seo.py`. The observed GPU-backed
run produced ten validated options, six from Ollama and four local alternatives,
in 35.129 seconds. Report: `outputs/seo-verification/live-provider.json`.
This proves integration, not SEO effectiveness. Live YouTube calls were not
verified because no API key was supplied.

Visual browser QA was blocked: browser host unavailable, and native Chrome
remained minimized. Desktop/mobile/light/dark visual and accessibility checks
are still needed before a public release.

## Roadmap

1. Human-labeled clip/keyword evaluation in English, Telugu and Hindi before
   claiming measured accuracy gains.
2. Optional multilingual embedding models behind the provider boundary, with
   offline provisioning and reproducible evaluation.
3. Authorized trend/licensed keyword integrations after access, retention and
   commercial terms are verified.
4. Consent-based creator style preferences and controlled title experiments.
   Performance prediction requires legitimate data, training and validation;
   no current model predicts CTR, reach or ranking.
5. Multi-user identity and tenant storage only if the local product becomes a
   hosted service.
