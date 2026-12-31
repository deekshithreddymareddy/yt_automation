# YouTuber writer architecture (long videos and Shorts, inside the $2 cap)

Version 2026-12-22.1. Describes the package as built. The first design (2026-12-21) named modules that were never
written (`prompt.py`, `rotation.py`, `retention.py`, `style.py`, `loop.py`); their jobs are in the four files below.
The app files are not edited by this package: the patch for them is in `INTEGRATION.md`.

## 1. Pieces

| File | Job | Cost |
|---|---|---|
| `prompt_core.md` | the rules, split into sections by step | prompt text |
| `genres.json` | 13 genres (4 fear): card, hook types, thresholds, CTA rule, rotation lists | prompt text (the card) |
| `examples/*.json` | original example library; 2-4 items are shown per video | prompt text |
| `writer.py` | genre choice, rotation, example picking, the cached block, each chapter's tail and the usage file | free |
| `ledger.py` | open and closed questions per chapter, then a check of the finished script | free |
| `naturalness.py` | the checker (0-100), autofix, checks for the writers' existing retry | free |
| `gate.py` | whole-script gate, and the one small paid call (voice_fix) with a fact lock | free, or about $0.024 |
| `feedback.py` | the learning loop: Studio CSV and channel statistics to `data/lessons.json` | free |

## 2. Flow of a long video

```
pitch -> judge 1 -> writer.start -> plan (+ retention_map) -> writer.settle -> plan['youtuber'] (frozen)
      -> openings and chapters (system + block: cached; writer.tail: per chapter)
      -> fix_repeats -> gate.run (free)
      -> package -> judge 3 -> fact check -> voice_fix if needed and the guard agrees
      -> history gate -> gate.run again (free)
      -> run['youtuber'] + usage file -> feedback.py -> lessons.json -> the next video
```

The pitch step is not wired: its system prompt is shared with the plan's, and the hook and title are judged there.

## 3. Retention map

The plan returns one extra object, `retention_map`: `plants` (detail, planted_in, paid_in), `rehooks` (chapter, device,
hint) and `last_image`. The questions stay in the existing `open_loops`. `writer.clean_retention` repairs whatever comes
back: bad plants are dropped, missing or repeated devices are filled by code, and `cta_after` is worked out from the loop
paid nearest 43% of the video. A missing map never costs a retry.

## 4. The open-loop ledger

Chapters are written at the same time, so `ledger.line` tells each one what to close, open, keep alive and never ask
again. `ledger.verify` then reports LOOP_UNPAID and LOOP_REASKED. It works on word overlap, so its results are notes for
the creator and never trigger a paid call.

## 5. Rotation: no two videos share a skeleton

Code picks the value used longest ago, from the usage file (60 entries kept):

- `hook_exit`: time_jump, person, record, scene, stakes
- `ending_shape`: last_record, hook_object, open_question, person
- `short_shape`: straight, question_first, object_last, countdown (a different one for each Short of a batch)
- examples and signposts (two per chapter, each once per video, use one or neither)

`hook_type` stays with the pitch judge.

## 6. The cached block

Built once per video and frozen in `plan['youtuber']['block']`, so every chapter call sends the same bytes.

| Step | Contents | Tokens (characters / 3.6) |
|---|---|---|
| plan | core without SHORTS, card, lessons | about 2,230 fear |
| opening, chapter, wrapup | core without SHORTS and PLANNING, card, 4 examples, lessons | about 2,570 fear, 2,100 explainer |
| opening, chapter, wrapup of a 20-minute video | core without fear rules and word bans (the app's prompt has them), card; no examples or lessons | about 1,500 |
| Shorts | shared sections, SHORTS, card, 2 examples, lessons | about 1,930 fear, 1,560 explainer |

The four long examples are an opening, a **mid-chapter passage** (110-140 words of plain timeline: where the first real
video went flat), a stiff/spoken pair and an ending. A genre with no passage shows a chapter opening instead.
`writer.wire` adds the block, takes out `SPOKEN_STYLE` and replaces the few sentences that contradict it
(`writer.OVERRIDES`). A 20-minute video also gets no plan block: it already spends $1.99 of the $2 cap. Without a kit every prompt is byte-identical to today's.

## 7. The naturalness gate

1. **Autofix**: contractions and plain words, meaning kept. The hook line and chill payoffs are never touched, because the
   edit looks for them word for word.
2. **Check**: a score and flags per chapter. 70 passes.
3. **voice_fix**: only when a chapter needs it and `Guard.allow('voice_fix')` says there is room, after the review and the fact check. One Opus call at low
   effort, at most 16 lines. A new line is refused if a name, number, quote, "not" or hedge changed, and a chapter keeps
   its old lines unless its score rises.

Style tics (`FREE_ONLY`) lower the score but never trigger the paid call. Whole-chapter retries are kept for an invented
quote or a copied example (`RETRY`). Everything else is fixed by the line, for about a quarter of the price.

## 8. Lessons

`feedback.lessons_prompt` adds at most 5 lines (150 tokens) made from fixed templates, so no title, comment or model text
can reach the prompt. Fewer than 3 videos on either side of a comparison never makes a lesson.

## 9. Token and dollar impact

Prices are those in `claude_ai.py`. Measured on the patched copy; the table is in `INTEGRATION.md` section 4.

| | Per 10-minute fear video |
|---|---|
| always on | about $0.05 |
| with voice_fix | about $0.07 |
| worst case (no cache hit at all, plus voice_fix) | about $0.15 |
| one Shorts request | about $0.008 |

## 10. Integration hooks

The exact patch is in `INTEGRATION.md`. In short:

### longform.py
`write_plan(youtuber=kit)`, `chapter_system(genre, plan)`, `writer.tail` in both chapter prompts, and the opening and
ending roles that follow hook_exit and ending_shape.

### scriptwriter.py
`write_shorts(youtuber=kit)`.

### judge.py
Voice anchors for templated and over-seasoned scripts; `voice_fix` is cut before the review and the judge gates.

### claude_ai.py
The `voice_fix` route, and token estimates that include the block.

### autopilot.py
The kit, the free gate before judge 3, voice_fix after the fact check, a free pass at the end and `run['youtuber']`.
Rotation memory is kept in `outputs/autopilot/playbook_usage.json`.

### voice.py (optional)
`segments()` gives the long reveal pause only when 6 words or fewer follow "..." up to the next line break. Measuring to
the end of the sentence instead would make the pause independent of line breaks.

### longform.py STALL (optional)
Its "coming up" also matches "coming up too fast". The same false positive is fixed in `naturalness.py`.
