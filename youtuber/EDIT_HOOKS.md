# Edit Hooks: the exact code changes (yt_shorts)

Version 2026-12-22.2 (reviewed against the code; the wrong instructions are corrected in place). How to make the edit code obey `EDIT_STYLE.md` (rule ids such as SL3) using the numbers in
`edit_style.json`. **None of this is applied.** The project files were only read, on 2026-12-22, while other jobs
were editing them: match on the symbol name, not on a line number, and re-read the function before changing it.

Everything here is free and local: Python, numpy, OpenCV and the ffmpeg already in the project. Nothing is
installed. The one download is optional map data (H9).

## How to read a hook

- **Kind.** CHEAP = constants or a few lines. NEW = a new function. BIG = a new module or a day's care.
- **Render time** is for a 10-minute video. "Measured" was timed on this PC's CPU; "estimate" was not. For scale,
  the first video took 1,688 s in all, of which 1,118 s was the edit step (painting included) and 107 s the join.
- **Switch.** Every hook reads its numbers through H0. Without a style (`style=None`) the code must behave exactly
  as today. Fear uses the hooks first. Explainers stay byte-identical (`tests/test_explainer_unchanged.py`) until the
  owner wants them changed too; that test's snapshot then has to be rewritten on purpose.
- **Never edit an existing constant.** `tests/test_explainer_unchanged.py` compares every capitalised constant of
  `longedit`, `longform`, `presenter`, `sounds`, `shortmaker` and others with its snapshot, the fear ones too. Checked
  in memory on 2026-12-22: changing `DUCK_DEPTH`, `TYPE_STEP`, `COLD_OPEN`, `FEAR_VOICE_SPEED`, `sounds.VARIANTS` or
  `shortmaker.DIP_DB` fails it. It also holds `'192k'` and `afade=t=out` inside whole FFmpeg commands. Some constants
  really are shared: `chill_design(genre='explainer')` reads `DIP_RANGE`, `assemble_checked` reads `LUFS_TOLERANCE`.
  So pass each value as an argument that defaults to today's constant, and fill it from the style only when there is one:
  `speech_duck(speech, depth=, down=, up=, join=)` (`join` goes on to `duck_spans`), `chill_design(..., dip_range=None)`,
  `sound_design_fear(..., dip_range=None)`, `music_score(..., dip_db=None)`,
  `measure_mix(path, tolerance=None)` and `assemble_checked(..., tolerance=None, correct_over=None)`,
  `host_hidden_until(genre, first, cold_open=None)`, `voice_speed(genre, style=None)`,
  `assemble(..., audio_kbps=192, fade_out=3, fade_curve=None)` with no curve text in the filter by default.
  New constants, and new keys in a dict constant, are free. Not in the snapshot today, but pinned by other tests:
  `FEAR_END_TAIL`, `REAL_PUSH`, `STILL_PUSH`.
- **The lock already fails today** on `topicbank.SOURCES` (another job added `'market'`). That is not caused by a hook;
  compare the failures before and after.
- **The presenter look matters most.** The first video was made by `presenter.studio_shots` and
  `presenter.render_studio`. Changes made only in `longedit.fear_scenes` or `chapter_scenes` never reach that look.

## Order, by viewer impact

| Hook | What the viewer notices | Kind | Render time |
|---|---|---|---|
| H0 | nothing (loads the style) | NEW, small | 0 |
| H1 | the picture changes with the meaning, no dead holds, a real reveal | BIG | about 0 to +1 min, estimate |
| H2 | no ski resort, road or black screen in a 1959 story | CHEAP | 0, saves downloads |
| H3 | no picture seen twice | NEW | +3 s, plus one repaint per duplicate |
| H4 | the date appears as it is said | NEW, small | 0 |
| H5 | the voice stops ticking like a clock | CHEAP | 0 |
| H6 | music you can hear, dips that do not sound broken | CHEAP + NEW | +5 s; +30-50 s when a third mix is needed, estimate |
| H7 | camera moves that mean something | NEW | +25 s, estimate |
| H8 | the host appears when he has something to say | CHEAP + NEW | 0 |
| H9 | maps, quote cards, numbers, timelines | BIG | +5 s a card, estimate |
| H10 | captions without flashes | NEW, small | 0 |
| H11 | an ending instead of a frozen picture | NEW, small | +5 s, estimate |
| H12 | a voice in a room | CHEAP | +5 s, estimate |
| H13 | wind in the blizzard, a fire in the camp | NEW | +15 s, estimate |
| H14 | the same rules in Shorts | CHEAP + NEW | under +5 s a Short, estimate |
| H15 | small leftovers | CHEAP | 0 |
| H16 | nothing (stops a bad video before upload) | NEW | +60 s, estimate |
| H17 | real evidence on screen, and an edit that is not overdone | NEW | 0 |

**H17a comes before everything in effect:** without enough real pictures no edit saves the video.

**If only one day is available:** H2, H4, H5, H8a, H10 and the duck and dip values of H6. They are small, they do not touch the
renderer, and they remove the wrong stock, the early labels, the metronome, the box over evidence, the flash captions
and the dropouts. H1 is the largest single gain, but it is a real piece of work.

---

## H0. Load the style (NEW, small)

- **File:** new `youtuber/editstyle.py`. Code: appendix A (run and checked against all 13 genres).
- **Signatures:** `load(genre_key: str, path=...) -> dict`, `get(style, 'long.pace.opening.first_shot_max_s', default)`.
- **Call site:** `autopilot.AutopilotService._make_long` and `_make`, once a run. The key is
  `plan['youtuber']['genre_key']` when the writer hooks of `ARCHITECTURE.md` are in, else `genre_of(run)` (`'fear'` or
  `'explainer'`; `load` accepts both). Pass `style=` down to the functions below, default `None`.
- **Failure:** a missing or broken file gives `None` and one line in `run['notes']`. It never stops a video.
- **Test:** every key of `genres.json` loads; ranges run low to high; `style=None` leaves the explainer snapshot
  unchanged.

## H1. The cut planner (BIG): SL1-SL8, CT1-CT10, HD1-HD7, RV3, RV4

**Now.** `presenter.studio_shots` starts one shot per sentence at `card + line['start'] - 0.08`. There is no cap. A
sentence is one picture however long it is.

**New function** in `presenter.py`:

```python
def cut_plan(lines, words, owners, segments, *, card, duration, style, seed=0, beats=(), first=False) -> list[dict]:
    """Where the picture changes in one chapter. Pure: no files, no video. Same seed, same cuts.
    [{'start', 'end', 'line', 'part' (0, 1, 2 within the line), 'section', 'mode', 'reason' (None or
    'reveal' | 'document' | 'quote' | 'map' | 'evidence' | 'dread'), 'burst' (bool)}], in order, without gaps, on the frame grid."""
```

What it does, in order:

1. **Candidates.** Every sentence start (cost 0), every clause start after a comma, semicolon or dash (0.10), and the
   gap nearest the middle of any phrase over 4 s (0.30). None inside a "..." pause; none within 0.4 s after a question.
2. **Target length** at each time: 60 / cuts per minute of the section (`long.pace.sections`), times a slow wave
   (period 30-45 s, depth 0.20, jitter 0.08). Section: `hook` = chapter 1 up to its turn or 30 s; `dread` = a `tension`
   segment; `setup` = `calm` early in a chapter or in chapters 1-2; `evidence` = every other `calm`.
3. **Dynamic programme** over the candidates: cost = ((length - target) / target)^2 + boundary cost; lengths limited to
   the section's minimum and the source's cap (6 s for an AI still, 8 s for stock, a real photo or the host; in a
   `tension` segment the reason is `dread`: 10 s, 8 s for an AI still, and long sentences are not split). Plan at
   least two holds of 8-10 s per 10 minutes on real or moving pictures in dread (HD8). Core code: appendix B.
4. **Bursts.** On a sentence with two or more commas, in fear at most once every 180 s and 3 in 10 minutes, inside the
   budget (H17c): one shot per item, 0.8-1.5 s each, marked `'burst': True`. Never with a real person or a page in it.
5. **Reveals.** For each chill beat (`longedit.chill_moments` already gives `start` = the payoff line's first word and
   `P`) whose treatment holds the picture (H17b): one held shot from `start` to P + 2.5-4 s with `reason='reveal'`. Only
   the one beat a video whose row says `burst` gets 3-6 shots of 0.8-1.5 s before `start`; never one about a victim.
6. **Timing.** A cut on a sentence start goes 2-4 frames early; a quarter of those after a pause of 0.75 s or more go
   0.3-0.6 s early.

**Changes to callers.**

- `presenter.studio_shots(..., cuts=None)`. With `cuts`, loop over cuts instead of lines. Part 0 of a line shows its
  picture. Later parts show a tighter framing of it (`'framing': 1.3` or more, up to three framings for a real photo,
  two for a painting) or the next line's picture when that line was merged.
- **Keep the flags `studio_holds` sets.** It does more than move times: a held shot gets `'chill': True` and
  `'corner': False`. With `cuts`, `studio_holds` is not called, so `studio_shots` must set both on a cut with
  `reason='reveal'`. Otherwise `hold_real` (inside `_film_stills`) lets a real page or person before the reveal eat
  into it, and the host box comes back over it.
- **`hold_real` must respect the plan:** skip a shot marked `burst`, and never take time from a shot marked `burst` or
  `reason`. `studio_shots` also drops any shot that starts under 0.7 s after the last one: skip that rule with `cuts`.
- **Where the inputs come from.** `_studio_chapter` today gets only `holds=` (windows), not the beats' `start` and `P`,
  and `samples` is a local of `_make_long`. In `_make_long`'s `editor.submit(self._studio_chapter, ...)` also pass
  `moments=[{**m, 'start': m['start'] - begin, 'P': m['P'] - begin} for m in found]`, where `begin` is `elapsed` BEFORE
  the line `elapsed += timeline['duration']` (`holds` is computed at that same place). In `_studio_chapter` read the
  voice again with `read_wav(work / f'voice{number}.wav')`; the file is there until the run's `finally`. That audio has
  no card: call `quiet_near(samples, rate, at - plan['card'])` and add the card back to the answer.
- `autopilot._studio_chapter`: call `cut_plan` first; call `studio_holds` (with `holds=`) only when `cuts is None`. Run
  `_film_stills` after either.
- **A second framing needs three changes, not one,** because real photos never reach `presenter.Still`:
  - paintings: `presenter.Still(..., framing=)` (H7);
  - real photos: `_film_stills` films them with `longedit.still_clip`. Give `still_clip` and `real_still_filter`
    `framing=1.0` and an anchor: a crop placed before the scaling to twice the screen, so before `zoompan`. Refuse it
    when fewer than 960 source pixels would remain, and never aim it at a face. `_film_stills` passes
    `shot.get('framing', 1.0)`. Default 1.0 leaves the filter text as it is;
  - stock: `presenter.Clip(..., framing=1.0)`, and part n starts at `skip + (part start - line start)`, or the viewer
    sees the same seconds twice. Check that the clip is long enough: `Clip` freezes on its last frame when it ends.
- `longedit.fear_scenes` and `chapter_scenes` (the footage look): take the same `cuts`; replace the equal split
  `span * step / count`. Do this second.

**Two facts to respect.**

- *Word times are estimates.* `voice.time_words` spreads a line's words over its length by phoneme or syllable weight;
  only line starts and ends are exact. On the first video's audio, an estimated time in the middle of a phrase fell in
  a quiet moment 12% of the time (62% after a comma). A quiet moment (40 ms, 12 dB under the speech around it) existed
  within 0.25 s in 92% of the mid-phrase cases and in all of the comma cases. So add to `voice.py`:
  `quiet_near(samples, rate, at, within=0.25) -> float`, the middle of the nearest quiet stretch, or `at` when there is
  none. Use it on every inner cut (see above for where the samples come from). A closed consonant
  can also look quiet, so this makes a cut inside a word unlikely, not impossible.
- *Painted pictures are 1344x768.* A 1.3 framing leaves about 1,034 source pixels across a 1,920-pixel frame. That is
  soft but usable in motion; do not go tighter on a painting. Do not frame any scan under 960 source pixels.

**Extra pictures needed:** about 10-20 a video more than one per sentence. Take them from second framings of real
photos and stock first. Painting more is the last choice (BR8).

**Prototype result** on the first video's sentences, three seeds: 136-144 shots, median 4.3-4.5 s, longest 7.6-8.1 s,
12.5-16% under 2 s, 57-59% of cuts at a sentence start, lag-1 correlation 0.45-0.47, first shot 3.9 s. It used caption
boundaries in place of word times and rendered no pictures. Its cap was 8 s for everything, so up to 21 holds of 6-8 s
would break the 6 s cap for paintings: apply the cap by source. It also used the first pace numbers (dread 6-9 cuts a
minute, a burst before each reveal): run it again with today's before trusting these shares.

- **Offline test:** `tests/test_cut_plan.py` with a saved chapter (lines, words, segments). Assert K01-K08 of
  `edit_style.json`, no gaps or overlaps, frame grid, every held payoff line inside one shot, same seed gives the same
  plan. Then one `_studio_chapter` run: a real page right before a reveal leaves the reveal whole and without the box.
- **Render time:** the planner takes well under a second. About 15 more stills to load is a few seconds; any extra
  painting costs what a painting costs today.
- **Existing tests touched:** `test_autopilot_studio_holds`, `test_fear_look`, `test_host_fear`, `test_presenter`,
  `test_wire_review`, `test_edit_dyatlov_fixes` call `studio_shots`; they keep passing if `cuts=None` is unchanged.

## H2. Wrong and too-dark stock (CHEAP): BR3, GR3

- **`footage.unfit(item, genre, veto=())`**: also true when a veto term is among the clip's tags. Code: `vetoed` in
  appendix C. `mixer.pick_stock(..., veto=())` passes it on. The footage look calls `unfit` from `director.py` (twice)
  and from `footage.py`'s own fetch, so `veto=` has to go through `director`'s gather and choose and `fetch_footage`
  too, or that look keeps the ski resort; `shortmaker.pick_stock` calls it too. `autopilot._find_stock` supplies
  `long.broll.tag_veto.historical_or_remote` when the story is fear with an `era` before 1980 or a remote `region`.
  `take_spare` needs no veto: its clips passed the same filter.
- **Result on the first video:** of 15 stock clips it removes exactly three, the ski resort and the two roads with
  cars, and no good one. Raising the fit floor would not have done this: the clips judged wrong scored -2.59 to -0.68
  and the right ones -2.02 to +3.99.
- **Watch for:** broad terms ("travel", "city") may reject good clips in other stories. Log every veto in the
  `stock_report` row (`'vetoed': n`) and trim the list from real runs.
- **Luma floor (fear only).** `mixer._try_clip` does not know the genre, and the formula below is the fear grade: add
  `genre='explainer'` to it and to `take_spare`, and apply the floor only in fear, or explainers lose clips too. In
  `_try_clip`, after `frames_from`: reject when the mean luma of the frames, as graded, is
  under 35, unless their 95th percentile is 110 or more and the mean at least 28. The fear grade lowers a dark
  picture: graded = (mean - 128) x 1.08 + 128 - 10, before the vignette, so 35 graded is about 51 raw. Let H16 confirm
  it on the finished video.
- **Offline test:** the 15 tag strings of the first run as a fixture (3 vetoed, 12 kept); two synthetic clips, one at
  luma 10 and one at 80; an explainer keeps the dark one.
- **Render time:** none; it saves downloads and frame checks.

## H3. No picture twice (NEW): DD1-DD4

- **New file** `lookalike.py`:
  `signature(path) -> {'d8': int, 'd16': int, 'thumb': ndarray}` and
  `relation(a, b) -> 'same' | 'alike' | None`.
  Same: `d8` within 2 bits, or `d16` within 20. Alike: correlation of the two 28x14 grey thumbnails 0.86 or more.
  `archive.dhash(picture, size)` already gives both hashes. Do not use the hash for look-alikes: at 10 bits it finds a
  quarter of them and flags 271 unrelated pairs.
- **`autopilot._paint_chapter`, after `paint_sentences` returns.** Leave its inner `keep` alone: that is the painter's
  callback, it runs after the body check and the sentence check, so a picture repainted there would never be checked,
  and it can run inside a painting (a second diffusion call on the 8 GB card). Instead:
  1. compare the chapter's new files with `looks['shown']` (the video's list) and with each other, and collect the
     `same` and `alike` ones by description, not by sentence: `keep` writes one file to every sentence that shares one;
  2. call `imagegen.paint_sentences` ONCE more for those, with new seeds, a framing word in the prompt (wide, close,
     from above) and the same `matcher`, `safety`, `lamp_lit` and `motifs`;
  3. compare again; what still matches is marked as below. At most 12 repaints a video (count them in `looks`).
  No lock is needed: `artist` has one worker, so chapters are painted one after another.
- **A sentence that stays on the picture before is marked, never set to None.** Today a line without a picture gives
  `{'kind': 'presenter'}` outside the cold open: the host as a patch, which H8c forbids. And `mixer.run_breaks` and
  `guard_hosts` count None as the END of a painted run, so ten sentences on one painting would look like no run at all.
  Use `files.same = {sentence: earlier sentence}` on the `Pictures` list (add it to the class and to `Pictures.carry`,
  or `_late_reals` loses it), keep the kind `'ai'` for it in both `kinds` lists, and let `studio_shots` continue the
  earlier shot for it, up to that shot's cap.
- **`autopilot._paint_chapter`, `wanted`:** when a segment has fewer descriptions than sentences the last one carries
  on, which asks for the same picture again. With a style, mark such a line in `files.same`. **Do not ship this before
  H1 and the `studio_shots` change above.**
- **`autopilot._reuse_real`:** allowed only as a different framing (1.3 or more), at most three framings.
  `REUSE_MOST` 2 -> 1 for the same framing.
- **`shot_row` in `_studio_chapter`:** add `'hash'` (16 hex digits), so `shots1.json` shows a repeat under a new name.
- **Offline test:** a picture, its 1.08 zoom and its JPEG copy are `same`; a flipped and a different one are not. On the
  first run's 113 pictures: 17 same, 20 alike (`calib_dedupe.py` did this).
- **Render time:** measured 9 ms for a thumbnail; the hashes are of the same order. One extra painting per duplicate,
  12 at most (the first video would have asked for up to 37).
- **Limit:** the 0.86 line was set on one snowy video with the same measure that defined the classes. Check it on the
  next two videos.

## H4. Labels on the spoken word (NEW, small): TX2-TX5

- **`longedit.fear_captions(plan, segments, words=None, style=None)`.** Now: start = the segment's start + 0.4 s,
  whichever sentence says the fact. New: `spoken_at(text, words, segment start, segment end)` (appendix C) finds the
  shortest stretch of speech holding most of the label's words. In-time = that start; out-time = in-time + typing time
  + `label_hold(text)`; never before `card + 1.3`.
- **Not said by the voice: not shown,** with one line in the run notes. Of the first video's 15 labels, 11 get a time
  inside the sentence that says them and 4 are dropped, because the voice never says most of what they state
  ("Ivdel, Sverdlovsk Oblast").
- **Typing speed.** Each row of `fear_captions` gets `'step': type_step(text)` (appendix C: a whole number, at most 45 ms
  and 1.0 s in all; an ASS `\t` tag takes no fractions). `_fear_ass` calls `typewriter(row['text'])` without a step
  today, so change it to `typewriter(row['text'], row.get('step', TYPE_STEP))` or the new speed never arrives. The hold is
  `label_hold(text)` (2.0-7.0 s). `TYPE_STEP` and `HOLD_CAPTION` themselves stay.
- **Pass-through:** `chapter_ass(..., words=None)` and `_fear_ass(..., words=None)`; `_studio_chapter` already has
  `words` in chapter time. `_edit_chapter` does not: `narration['words']` counts from the start of the voice, 2.4 s
  (`CARD_SECONDS`) before chapter time in every chapter with a card. Build the same shifted list there:
  `[{**w, 'start': w['start'] + plan['card'], 'end': w['end'] + plan['card']} for w in narration['words']]`, or `[]`
  when `narration` is None. Without it the footage look shows its labels 2.4 s early, the very fault this hook removes.
- **Repeats and format:** drop a label whose text was shown before in the video (one set, made in `_make_long` and
  passed to every chapter; safe because `editor` has one worker); upper-case all of them (TX4).
- **Writer side:** `longform`'s prompt for `caption` should ask for words the segment actually says.
- **Offline test:** the 15 labels and cues of the first run as a fixture; each in-time lies in the sentence that says
  it; none starts before the sentence before it ends; the same with `card=2.4`. `test_fear_edit` pins the old timing: keep it for `words=None`.
- **Render time:** none.

## H5. Varied pauses, slower voice (CHEAP): VO10

- **`autopilot._chapter_lines(..., style=None, seed='')`:** with a style, use `pause_after(line, next line, kind, seed,
  payoff_next=)` (appendix C). Kinds: `thought` 0.25-0.45, `sentence` 0.45-0.75, `tension` 0.55-0.85, `segment` 0.70-1.00; a fast follow of
  0.18-0.30 before a sentence of five words or fewer or one that starts And, But or So. **Not** before a payoff line or
  the last line of a reveal segment (`payoff_next=True`), and not in a tension segment: "He was barefoot." is five words
  or fewer and must not be rushed. `FEAR_SILENCE` and `CHAPTER_END_PAUSE` stay and win when longer. The pause after a
  payoff comes from H17b instead of the fixed 1.5, 2.0 and 0.6 s of `chill_pause`.
- **Voice speed** 0.93 -> 0.89 through `voice_speed(genre, style)`, not by editing `FEAR_VOICE_SPEED`. The same words then last about 4% longer: lower the fear words-per-minute
  figure with it, or the video overshoots its length. Listen before keeping it.
- **`voice.ELLIPSIS_PAUSE, REVEAL_PAUSE`** 0.45, 0.70 -> keep; jitter by 15% from the line's own text.
- **Result on the first video's 129 sentences:** the three commonest pauses cover 16% (was 91%); 17 fast follows; mean
  0.56 s. Run with every line as a plain `sentence`: the real script's segments, tension and payoffs make it longer.
- **Offline test:** top three values under 60% (K31); same line and seed give the same pause; a payoff line never follows
  a pause under 0.45 s; the pause after a payoff matches H17b. `test_autopilot_fear` and `test_fear_look` pin `FEAR_SENTENCE_PAUSE`.
- **Render time:** none.

## H6. Music level, dips and the phone (CHEAP + NEW): MU2-MU8, RV5, MA1

The constants stay (they are locked, and `DIP_RANGE` and `LUFS_TOLERANCE` are shared with explainers). Fear passes these
values as arguments:

| Argument (constant it defaults to) | Now | Fear, from the style | Why |
|---|---|---|---|
| `depth` (`DUCK_DEPTH`) | 10.0 | 4.0 | with `BED_GAP` 9.0 the bed then sits 13 LU under the voice; measured 18.6 now |
| `down`, `up` (`DUCK_DOWN`, `DUCK_UP`) | 0.15, 0.7 | 0.3, 1.0 | a duck you do not hear move |
| `join` (`DUCK_JOIN`) | 1.6 | 1.5 | must stay above down + up (1.3); a 1.5 s pause now lets the bed rise |
| `dip_db` (`DIP_DB`) | -16.0 | -8.0 | see the note below |
| `dip_range` (`DIP_RANGE`) | (-18.0, -15.0) | (-9.0, -6.0) | |
| `correct_over` (new) | 1.0 | 0.5 | correct once when the mix is more than 0.5 LU off |
| `tolerance` (`LUFS_TOLERANCE`) | 1.0 | 1.0 | still the limit for a pass |

- **Do not just tighten the tolerance.** The first video's -14.6 already is the corrected mix (`run.json`: 2 passes,
  master +0.7 dB). At 0.5 it would get a third full mix with 4x oversampled limiting, some 30-50 s more. Aim the first
  correction better: the limiter eats part of the lift, so add what the first pass lost to it (the premix loudness
  minus the finished loudness) to the step.
- **Owner decision.** The code's comments give a dip of 15-18 dB as the owner's rule. The rule as remembered is "dips,
  not cuts", and the music plays on in every case here. Measured at the mixer's level through a phone's 200 Hz
  high-pass, before any duck: at -16 dB our beds sit at -45.0 to -46.6 dBFS (a dropout), at -8 dB at -37.0 to -38.6. Play
  the same reveal both ways on a phone before changing it.
- **No darkening in the dip.** An earlier version of this hook low-passed the dip at 1,200 Hz. On `dread-1`,
  `suspense-1`, `mysterious`, `case_file` and `dramatic` that changes the phone level by 0.1 dB or less and on `cold` by
  0.6 dB: nobody hears it. On `eerie-1` it takes 4.2 dB, to -42.2, and under the 4 dB duck below the -46 floor. Change the
  depth only.
- **Beds a phone can play: a small change.** Through the high-pass the beds lose 3.8-6.6 dB, so all pass the 8 dB limit
  already. Only the share of energy at 200-1,500 Hz is open (aim 35%): `eerie-1` 12%, `cold` 18%, `suspense-1` 24%,
  `dread-1` and `case_file` 27%; `mysterious` 36% and `dramatic` 43% pass. Raise that band in the generators
  (`sounds.dread`: `stereo(sub) * 0.25 + cluster * 0.3` toward `* 0.15` and `* 0.45`, or a quiet layer at 150-400 Hz); no
  rewrite. Locked: the explainer beds and `sounds`' constants, so check the snapshot after it.
- **Making the beds again.** `sounds.ensure_pack(force=True)` does NOT remake `cold.wav` and `case_file.wav`:
  `family_bed_file` writes only a missing file. They carried 4 of the first video's 7 chapters. Write them with
  `sounds._write(path, sounds.family_bed(mood))`, or delete the two files first, while no video is rendering. A track in
  `assets/music` or from the music bank replaces these beds altogether, so test the bed that was chosen, not only the
  generator.
- **Check the finished mix.** `phone_check` reads the music file before gain and duck, so its levels are not what a
  viewer hears. Do not just raise `PHONE_FLOOR`. Add `pause_floor(path, speech, highpass=200.0) -> list[dict]`: the RMS
  of the finished audio in every pause of 0.5 s or more, through the high-pass; fail under -46 dBFS (K26). Call it at
  the end of `_soundtrack` on `video.mp4`.
- **A different bed set each video.** Seed `fear_bed` from the run id (or an argument for the number of variants;
  `sounds.VARIANTS` is locked); `bed_for` skips the
  set of the previous upload.
- **Offline test:** `test_integration_sound` and `test_fear_edit` assert -18 <= `DIP_DB` <= -15; they keep passing because
  the constant stays. New: a
  synthetic voice (tone bursts) over a bed measures 12-14 LU apart; a mix with an emptied pause fails `pause_floor`.
- **Render time:** `pause_floor` decodes the audio once, a few seconds. A third mix, when needed, costs
  30-50 s (the join of the first video took 107 s with two).

## H7. Camera moves with a reason (NEW): MV1-MV9, HD3

- **Now.** `presenter.MOVES[move % 6]` with `move = ` the sentence number; travel stops growing at 5 s
  (`reach = min(1, seconds / 5)`); linear. The six moves alternate in and out.
- **New function** `presenter.still_move(line, last, seconds, style, rng, *, person=False, dread=False, anchor=None) ->
  dict`: the kind from `pick_move` (appendix C), the speed from `long.motion.speed_pct_per_s` by role, +/-25%. On the
  first video's 129 sentences 53 moves came from the words, all five moving kinds were used and none repeated.
- **`presenter.Still(path, move, seconds, levels, framing=1.0)`**: `move` may be that dict. Replace `reach` by
  total = speed x seconds, capped at 15% (30% for a planned long push). The canvas is 1.2 times the frame: enlarge it to
  `1.2 x framing` when a tighter framing is asked for. Under 5 s constant speed; from 6 s ease out over the last second;
  over 6 s a second stage from 4.5 s toward another anchor.
- **Anchor.** First version: the largest face or person found by the YuNet detector in `models/yunet` is a place to
  avoid, not a target; otherwise the nearer thirds point. Later: score a 3x3 grid of crops against the line's noun with
  the clip checker already in memory.
- **Locked-off stock.** `presenter.Clip(..., push=0.0)`: when the mean difference between frames half a second apart
  is under 0.9 levels, warp each frame with a 1.0-1.5% a second push. Do it before the resize where the clip is larger
  than the frame.
- **Real photos** are filmed by `longedit.still_clip`, not by `Still`. `REAL_PUSH` (0.02, 0.04) is a total. Add
  `real_amount(seconds, per_second=None)`: today's 2-4% when None (`test_wire_real_visuals` pins 0.02, 0.04 and the filter
  text), else per_second x seconds, capped at 10%: 1.4% for a place or a thing. A person keeps `drift`
  (`test_no_zoom_into_a_persons_face`): 0.6% a second applies to the sideways drift only, never to a zoom. `real_move` picks by
  `seed % 3`: pass the last move and never repeat it.
- **`longedit.fear_moves`** (footage look): call the same picker; drop the fixed `FEAR_MOVES` rota and `STILL_EVERY`.
- **Offline test:** no move twice running in 200 seeded picks; scale at the last frame equals speed x seconds; the
  crop never leaves the picture; two frames 0.2 s apart always differ (`pick_move` never returns `static`; a real photo
  that stands still by choice, HD4, is exempt).
- **Render time:** measured 4.9 ms for one 1920x1080 warp and 5.1 ms from a canvas 1.5 times the frame, so stills cost
  about the same as today. Pushing half the stock (about 30 s of video) adds some 5 s; face detection about 0.1 s a
  picture (estimate).

## H8. The host when he matters (CHEAP + NEW): HO1-HO8

- **H8a, CHEAP: box off over evidence.** `studio_shots` shots already carry `'corner'`. Set it `False` when `real_of`
  the shot is a person, page, map or newspaper (in `_film_stills`), on cards (H9) and on held reveals (already done).
  Then give the box as visits: 4-9 in 10 minutes, 8-25 s each, on and off on a cut. Target 12-35% of a fear video (80%
  now), and never more than `box_share_cap` (appendix C) allows: with 7 clips of 4.97 s, 4 plays each and 45 s of full
  frame, that is 16%. Without the full-frame seconds it would look like 23%, but those turns play the same clips.
- **H8b: full frame on the right lines.** Changing `host_lines` alone does nothing useful: it runs before the voice is
  recorded and only tells the stock and archive searches which sentences to skip. What is shown is decided in
  `studio_shots`, and `_studio_chapter` passes `hosts=` only for chapter 1. Real stock would be skipped for those lines and
  a painting shown instead. So make one set per fear chapter from the script, once, and use it in three places:
  1. the set: `address_lines(lines) -> set[int]` (sentences that speak to the viewer: you, your, imagine, remember,
     "here's the thing"; questions; the spoken ask in the chapter named by `retention['cta_after']`, once the writer hooks
     of `ARCHITECTURE.md` are in), 6-10 turns in 10 minutes, each of 3-4.9 s by words / `mixer.WORDS_PER_SECOND`, 5-10% of
     the runtime in all. A chapter's first sentence is in it only when it is a question or speaks to the viewer, for
     half the chapters at most and never two in a row; the last sentence stays his sign-off;
  2. `host_lines` returns it (search skip); `_paint_chapter(hosted=)` gets it and must also set `wanted[index] = None` for
     those sentences: today a hosted sentence is still painted and the painting thrown away. Leave the cold open's
     sentences out of the set, since he is hidden there and a line without a picture keeps the one before;
  3. `studio_shots(hosts=...)` gets it for every fear chapter, in chapter 1 joined with `_opening_hosts`. `studio_shots`
     itself also gives him sentence 0 of every chapter with a card (`card > 0 and index == 0`): switch that off when
     `hosts` comes from this set. Explainers keep `hosts=None`.
- **Cold open** 12 -> 6 s, as `host_hidden_until(genre, first, cold_open=6.0)` (`COLD_OPEN` is locked; `guard_hosts` and
  `studio_shots` both call it, so pass the same value to both). He then may appear from 6 s, and his first full-frame turn is the first line
  after that which addresses the viewer.
- **H8c: he is not a patch.** Two places use him for missing pictures: `studio_shots` (a line with no picture) and
  `guard_hosts` (the last resort for a run of paintings, added on 21 Dec after the first video). HO2 and BR4 disagree
  with the second. Suggested order inside `_paint_chapter`: stock, spare stock, a second framing of a real picture, a
  map or card (H9), and only then the host. For a missing picture: hold the one before up to its cap
  (`files.same`, H3).
- **H8d: he does not loop.** `host_schedule` fills the whole chapter with clips back to back, whether he is seen or not,
  and starts fresh in each chapter. Give it `spans=` (the seconds he is on screen, from the shots) and `deck=` (one
  shuffled deck for the video, passed from `_make_long`; safe because `editor` has one worker): no clip more than 4 times
  a video, none again within 60 s, speed 0.92-1.0. `HostStage._frame`: cross-fade 8 frames where clips join. Fear leaves
  7 clips, 35 s in all, so four plays of each are 139 s of him: let an idle clip stand in for a talking one, and film more
  clips (18 distinct ones for a box over 25%).
- **H8e: two framings.** `HostStage.draw(..., zoom)`: 1.0 and 1.12 on alternate full-frame turns. `draw` already takes `zoom`, but
  `Stage.place` calls `draw(at, (WIDTH, HEIGHT))` without it at full frame: pass `shot.get('zoom', 1.0)` from
  `render_studio` through `place()` to `draw()`. A turn over 4.9 s cuts to a second clip and size at a sentence boundary.
- **Offline test:** shares and turn lengths on a saved chapter (K21, K22); no clip twice within 60 s or more than 4
  times; no two chapters running that open on him; box off on a shot whose record is a page. `test_host_fear`, `test_edit_dyatlov_fixes` and the explainer snapshot pin the schedule.
- **Render time:** none; two decoders are open for 8 frames at each join.

## H9. Maps, quote cards, numbers and timelines (BIG): TX7-TX9, MP1-MP6, DC1, PI1

- **New module `cards.py`,** drawn with PIL and OpenCV and written as short silent MP4s, exactly as `still_clip` does
  for real photos, so `studio_shots` plays them as `'kind': 'clip'` with `'corner': False`, a `'reason'`,
  **`'card': '<type>'` and a valid `'line'` index** (see "Cards crash today" below):
  - `number_card(text, unit, seconds, look, output)`: "-30 C", "9 hikers". Trigger: a number with a unit in the line.
  - `quote_card(quote, name, year, times, look, output, photo=None)`: phrases appear with the voice. Trigger: a quoted
    line of 8-30 words **whose source is in the case file**; without a source, no card.
  - `timeline_card(dates, current, seconds, look, output)`: when three dates fall inside 60 s (two in true crime).
  - `document_card(page, quote, seconds, look, output)`: the whole page, a move to its heading, the quoted line set
    beside it.
  - `map_card(places, route, seconds, look, output)`: region to site, one marker, labels on their spoken names.
- **Cards crash today.** `_studio_chapter` reads `shot['stock']` for every clip that is not a real picture (`shown`, and
  `shot_row`), so a card or an end bed raises KeyError after the chapter was rendered and the run fails. Also needed:
  leave `shot.get('card')` out of `shown`; a card branch in `shot_row`; count cards as `'other'` in `shot_seconds` (the
  key is already in `SCREEN_KINDS`), not as stock; let `painted_run` skip them, or a card "breaks" a run of paintings.
- **Cards are graded today.** `longedit.shot_look` calls such a clip `'footage'`, so `studio_grade` would put saturation
  0.72, contrast 1.08, brightness -0.04 and the vignette on the text. Return `'plain'` (grain only) for a card, and
  measure the 4.5 contrast on the rendered chapter, not on the card file.
- **Planner:** `plan_interrupts(lines, words, segments, reals, style) -> list[dict]`: the first at 25-35 s, then every
  45-90 s, on a script turn within 10 s, never the same type twice running. It hands H1 its forced cuts and reasons.
- **Order to build:** number, quote and timeline first (they need only the script), then the document, then the map.
- **Map data is the one missing piece.** No coordinates or map tiles are in the project. Free options: Natural Earth
  (public domain) relief and coastlines, downloaded once; coordinates from the story's Wikipedia article, a site the
  app already reads. OpenStreetMap tiles need the credit on the picture and must not be bulk-downloaded. Until then use
  an archive map when one is found. Never paint a map.
- **Captions:** while a quote card shows the same words, drop those cues (CP6).
- **Offline test:** each card renders 3 s at 1920x1080; text stays inside title-safe and is never cut; contrast 4.5 or
  more; a quote without a source raises; the planner's gaps are 45-90 s on a saved script; one
  whole `_studio_chapter` run with a card and an end bed.
- **Render time:** estimate 5 s a card, 5-8 cards a video.

## H10. Captions without flashes (NEW, small): CP2-CP8

- **`longedit.subtitle_cues`:** return `tidy_cues(cues)` (appendix C) when a style is given. On the first video's 268
  cues it takes cues under 0.83 s from 33 to 1, one-word cues from 21 to 0 and cues ending on a weak word from 27 to
  2, with no line over 42 characters and no word lost. Cues over 20 characters a second fall from 26 to 17; the rest
  are fast speech, which H5 slows.
- **Emphasis:** in `_fear_ass`, wrap one word a cue in the accent colour: a number, or a name the first time it is
  said, in at most 15% of cues. Leave the SRT plain.
- **Do not tell the owner to upload burned subtitles twice.** The post kit's step 5 ("Subtitles: Add > Upload file >
  With timing > captions1.srt") should be left out only when `run.get('subtitles') is True` and a style is given
  (CP8). `long_post_text` is in the explainer snapshot and that run has no `'subtitles'` key, so a plain
  `if not run['subtitles']` breaks it. Renumber the steps after it.
- **`caption_rules.important_word(text, *, genre='explainer', first=False)`:** used by `render.py`,
  `edit_timeline.py` and `sfx_plan.py` (the clip tool). Now any capitalised word of three letters counts, so every
  sentence start does. Pass `first=True` for a sentence's first word and ignore its capital; in fear keep only numbers
  and names, and drop the STRONG list.
- **Offline test:** the first run's `captions1.srt` as a fixture: same words in the same order, no overlap, K23 and K24.
- **Render time:** none.

## H11. An ending (NEW, small): EN1-EN5

- **The tail** is the whole time after the last word, not the bed. With a style take `long.end_screen.tail_after_last_word_s`
  (19.0) instead of `FEAR_END_TAIL` (12.0, unchanged): 0.5 s gap, 4 s of final picture, about 14.5-15 s of bed. 15 s in all
  would leave a bed of 9-12 s, under its own 12-20 s rule.
- **`presenter.studio_shots`, the tail:** now the last picture again, which froze a repeat for 12.7 s. New, only with a
  style (`test_the_end_tail_holds_the_last_picture_full_screen` in `test_fear_look` pins today's): hold the final story
  picture (the plan's `ending.last_image` once the writer hooks are in, else the last line's own picture) 4 s, then
  `end_bed(source, seconds, output)`: a wide real picture from the video through `longedit.still_clip`, blurred, darkened
  to about 45% and drifting slowly, left third free for the host or nothing, right two thirds free for the end-screen
  elements. Not a picture shown in the last 60 s. Mark it `'card': 'end_bed'` with a valid `'line'` (H9: without it the
  chapter crashes). The music plays to the last frame.
- **`longedit.assemble`:** `fade_out=4, fade_curve='qsin'` in fear; the default text stays `afade=t=out:...:d=3` (locked).
- **Voice over the bed:** needs one closing line from the writer (12 words or fewer, pointing to the next video). There
  is no field for it today; without it the bed carries music only.
- **Offline test:** the tail's picture hash differs from the last ten shots; bed 12-20 s; frames keep changing to the
  end; audio above -50 dBFS until the final fade.
- **Render time:** estimate 5 s.

## H12. A voice in a room (CHEAP): VO1-VO9, MA5

- **`longedit.VOICE_CHAIN`** (new constant): `sound.voice.ffmpeg` from the style. Run it over `narration.wav` before
  `loudness()` is measured in `_make_long`: compression changes the level, so the gain must be worked out after it. End
  the chain with `atrim=end_sample=<samples of the input>`: the room's tail adds 29 ms (measured), and everything after
  it would drift. On our voice the level fell 3.3 LU here and 6.1 LU in the review; the gain has room (capped at +20 dB).
  Payoff windows keep `presence_filter`; leave the chain's 3.5 kHz boost out if payoff lines stop standing out.
- **`sounds.roomtone`:** `brown(250)` at -45 dB -> noise between 120 Hz and 6 kHz at -58 dB. The present one is all below
  250 Hz, which a phone cannot play.
- **`longedit.assemble(audio_kbps=192)`:** pass 384 in fear; the default is locked. Same in `shortmaker.build_command`. A 10-minute file grows by
  about 14 MB.
- **Breaths:** later. Mixing a recorded or synthetic breath badly is worse than none.
- **Offline test:** with `atrim` the chain keeps the length to the sample, and the integrated level is within 0.5 LU after gain; room tone
  measures -58 +/- 1 dBFS with most energy above 200 Hz. `test_fear_sounds` pins the room tone.
- **Render time:** estimate 5 s.
- **Listen first.** The chain was run on this voice only to measure length and level. Nobody has judged its sound.

## H13. Sound from the pictures (NEW): FX1-FX9, RV7

- **`sounds.py`, new generators** beside `wind`: `rain`, `fire`, `forest_night`, `train`, `sea`, `crowd`, `clock`,
  `paper`, 20-60 s loops made from filtered noise like `wind`. The owner's own free recordings in `assets/` win when
  present.
- **`sfx_plan.py`, new** `ambience_for(line, picture, genre) -> str | None`: words of the line and of the picture's
  description to one kind ("storm", "blizzard" -> wind; "fire", "campfire" -> fire). No match, no sound.
- **`longedit.ambience_track(path, duration, rows)`:** each sound starts 6-12 frames before its picture, ends 6-15
  after, fades 0.3-0.6 s, 15-20 LU under the voice. Neighbouring shots with the same sound share one stretch. Mix it
  into the effects file so `assemble` needs no new input. `fit_to_pauses` moves or trims every effect not in `keep`: pass
  `keep=AMBIENT + (new names)`; `AMBIENT` is locked. Skip story wind while a D5 beat's own wind plays, or its planned
  stop is masked.
- **`sounds.boom`:** attack `t / 0.005` -> `t / 0.04`; add a layer at 150-250 Hz so a phone plays it.
- **The clipped swell.** `fit_to_pauses` cuts the 2 s swell to the pause before a card, all six times. A shorter file alone
  does not fix it: `sound_design_fear` starts the swell `SWELL_LEAD` (2.0 s) before the card, so a 1.1 s one would end
  0.9 s early and be placed there; and a chapter that ends on a plain line leaves only about 0.62 s
  (`CHAPTER_END_PAUSE` 0.7 less the gap), so 1.1 s is still cut. Add `'cardswell_1': lambda: swell(0.6)` to `FEAR_EFFECTS`
  (new keys are allowed) and its gain under `'cardswell'` in `FEAR_EFFECT_GAINS` (`add` looks it up by category). Its
  event: `'kind': 'swell'`, so it still counts as one that lands at its end, and time = card - its own length. Do not
  name it `card_swell_1` (the category is the part before the first `_`) or `swell_2` (`pick` always takes the first file).
- **Caps in `sound_design_fear`:** 12 accents in 10 minutes (10 in ghost stories), 4 s apart, the same file not within 60 s; nothing within 1 s of a
  victim's photo (`quiet_cuts` already does part of this).
- **`sfx_plan.build_plan(..., genre='explainer')`** (the clip tool only; the long and Short autopilots do not use it).
  In fear: no opening whoosh, no "middle phrase" pop, no ding or meme; at most one low hit after the last line. In every
  genre an event should sit in the gap before its word, not on the word.
- **Offline test:** no effect inside a sentence (K27); accents a minute (K28); every loop joins without a click; a
  boom keeps at least a third of its level through the 200 Hz high-pass.
- **Render time:** estimate 15 s; the loops are made once.

## H14. Shorts (CHEAP + NEW): SH1-SH9

| `shortmaker.py` | Now | New |
|---|---|---|
| `still_input(..., per_second=None)` (`STILL_PUSH`) | 0.03 a scene | 2.5% a second, 12% at most: `min(0.12, per_second * seconds)`; None keeps today's |
| the same for a person (`STILL_PUSH_PERSON`) | 0.02 a scene | 0.8% a second |
| the dip, as an argument (`DIP_DB`, locked) | -16.0 | -9.0 (same listening test as H6) |
| `write_captions` margins | left and right 60 | right 150 (the app's buttons) |

- **`footage.plan_scenes(lines, visuals, duration, *, style=None, words=None)`:** one scene a line now. New: split a
  line over 3.5 s at a word gap (`quiet_near`), and any scene over 5 s; the first cut within 2 s. A split scene takes a
  second framing (`'framing': 1.3`) of the same picture, so no extra search is needed. For stock the second half also carries an
  `'offset'` that `scene_input` uses: `clip_offset` depends only on lengths, so without it both halves can replay the
  same seconds.
- **`still_input`:** push toward a point (`focus_x`, `focus_y`), alternate in and out, never the same twice.
- **`plan_effects`** (explainers): remove the whoosh on every cut; keep the hook pop, at most one whoosh on a change of
  format, and the payoff hit. This changes the explainer snapshot, so it needs the owner's yes.
- **`write_captions(calm=True)`** (fear): white plus one accent instead of the five-colour palette of
  `render.caption_events`.
- **Offline test:** K34 and K35 on a saved Short; the longest scene 5 s or less; the caption box inside the safe area.
  `test_wire_shorts_real` looks for `STILL_PUSH` in the filter and wants it at 0.04 or less: it passes with
  `per_second=None`.
- **Render time:** under 5 s a Short (estimate).

## H15. Small leftovers (CHEAP)

- **Chapter tag:** in `_fear_ass` the `Tag` runs to the chapter's end; end it at `card + 0.3 + 6.0` (TX11).
- **Dissolves** (TR2): `render_studio` cuts hard. For a shot marked `'dissolve': frames` keep the previous source open
  and blend; measured 3.2 ms a frame, so 4 dissolves of 16 frames (the fear cap) cost under 1 s. Mark only spoken time jumps.
- **Provenance tag** (TX10): a small "ILLUSTRATION" on paintings of real events and "ARCHIVE · year" on a real
  picture's first use, drawn in the ASS file from `shots`.
- **Name on an AI face** (TX8): skip a name label when the shot under it is a painting with a person.
- **Already fixed on 21 December:** the description's chapter list now starts with "Intro", so its numbers match the
  cards; clips found but never tried are used to break runs of paintings. Leave both alone.

## H16. The edit check (NEW): K01-K51

- **New file** `youtuber/editcheck.py`: `measure(shots, words, cues, labels, events, mix, video=None) -> dict` and
  `verdict(measures, style) -> [{'id', 'rule', 'value', 'target', 'ok', 'gate'}]`, from the `checks` list of
  `edit_style.json`.
- **It needs a fuller `shots1.json`.** `shot_row` writes no times and leaves the host out. Add `start`, `end`, `kind`,
  `corner`, `move`, `framing`, `reason`, `section`, `hash`, `luma`, and `card`; add the labels and the sound events. Store
  archive, stock, AI, host and card seconds separately, so stock cannot pass as evidence.
- **Where to call it.** Picture checks: when the last chapter is edited. Sound events are made inside `_soundtrack`, which
  also does the join, so they are not ready "before the join": call that part inside `_soundtrack`, between
  `effects_track` and `assemble_checked`.
- **`value_from`** is a path in the resolved style. A genre without that value skips the check.
- **Gates:** `hard` failures are listed at the top of the post kit under CHECK BEFORE POSTING, `warn` ones in the run
  notes. Start with every gate as a warning for three videos, then turn on the hard ones that proved right.
  Exception: the real-picture limits K37-K40 are hard from the first video.
- **Offline test:** the first video must fail K01, K02, K03, K05, K06, K08, K11, K13-K17, K20-K22, K37-K43, K50 and
  K51, and pass K29 and K30 (-14.6 LUFS: the old -14.5 limit would have failed it).
- **Render time:** estimate 60 s, only for the checks that read the finished file (luma, loudness, pauses).

## H17. Enough real pictures, and one budget (NEW): BR11, RV8, PI7

**H17a. The supply gate.** Before the script is final, count the distinct, story-specific real assets: photos of the
people or the place, scans, newspaper pages, real-data maps. `autopilot._start_archive` asks the archives only once the
script is final, so this needs an earlier, cheaper call for the topic (titles and licences, no downloads), after the topic
is chosen and before the chapters are written.

- 12 or more for each 10 minutes: go on. 6-11: make it shorter. Fewer than 6: the next topic from the bank.
- **"Shorter" does not exist yet.** `longform.MINUTES` is (10, 15, 20) and locked, so an 8-minute video needs a new
  constant and the plan's word counts for it. Until then 6-11 assets means the 10-minute length with a warning, or the
  next topic when one with 12 is waiting.
- Log the count and the decision in `run['notes']`. An archive that does not answer is not "0 assets": retry, then warn.
- The same gate counts for a legend, with photos of the place and old prints. Explainers have no gate.
- **Test:** fixtures with 2, 8 and 14 records, duplicates of one photo counted once, a failed archive call.

**H17b. Reveals that differ.** `treat_reveals` (appendix C) decides each beat's treatment from the script: at most 2 full
devices per 10 minutes (`long.reveal.full_devices_per_10min_max`, 1 in true crime), the strongest always; the others one or
two light elements, no mix twice; one pre-reveal burst a video; a boom on two beats at most, 0.1-0.6 s after P.

- **It must run before the voice is recorded,** because the pause is part of the narration: call it in `_make_long` before
  the chapter loop, with times estimated from the words (`mixer.WORDS_PER_SECOND`). `_chapter_lines` takes its `pause`.
- `chill_moments` carries the row on each moment. `chill_design(..., treatments=None)`: with rows, a beat gets only its own
  elements. `full` = build, dip, hold, voice; `pause` and `document_cut` add nothing to the sound; `hold` only the held
  picture; `thin_music` a dip of 4 dB without a build; `plain` nothing. Without rows (explainers) it is unchanged: there
  the code allows a full device every 90 s and a boom on every third beat, always 0.15 s after P.
- `picture_holds` keeps only beats whose elements hold the picture.
- One strong fact a video is left alone: the writer simply does not mark it as a chill beat.
- **Test:** ran 300 seeds, 1-6 beats, 10-20 minutes: the ration, the unique mixes and the victim rule held every time.

**H17c. The budget.** `edit_budget(events, minutes, style) -> list` over all planned treatments (`long.budget`, fear only):
14 heavy ones per 10 minutes, 2 in any 30 s, text events 18 and 8 s apart, accents 12, three plain stretches of 40-60 s, 3
of the listed things in the first 30 s. Over budget it drops in the order punch, callout, burst, dissolve; never a full
reveal, a document or a safety tag. Run it after `cut_plan` and `plan_interrupts` have proposed and before anything is
rendered. It needs the whole video's events, but chapters are edited while later ones are still being voiced: give each
chapter its share by length, and carry what is unused to the next.

- **Test:** a plan at every single cap (10 punches, 8 dissolves, 30 callouts) comes out at 14 or fewer and in the drop order.
- **Render time:** none.

---

## What must be decided or judged by a person

1. **Dip depth** (H6): -16 dB as the code's comments say, or about -8 dB. Listen on a phone.
2. **Host as a last resort** (H8c): the 21 December guard uses him to break runs of paintings; these rules prefer a
   second framing or a card.
3. **Explainers** (H14 and every hook with a style): changing them breaks the "explainers unchanged" snapshot by design.
4. **Map data** (H9): one free download.
5. **By eye and ear:** move speeds, dread pace, the voice chain, room tone and ambience levels. All are starting values.

Order of work that keeps every step testable: H0, H2, H4, H10, H8a, H17a; then H17b with H5; then H1 with H7 and H17c;
then H3 (never before H1), H6, H12; then H9, then H11 (its bed is a card), H13; then H14-H16. Write the measuring half of H16 early if you can: it tells you whether each step helped.

---

The code below was run on 2026-12-22 on the first video's sentences, cues, labels and stock tags. It was copied from
the scratch folder, which can be cleared. `pause_after`, `type_step`, `treat_reveals` and `box_share_cap` were rewritten
and run in the review of version 2. It is reference code: it has no project imports and no tests yet.

## Appendix A. The style loader (H0)

```python
import json
from pathlib import Path


def _strip(node):
    """The node without the notes for people (keys that start with '_')."""
    if isinstance(node, dict):
        return {key: _strip(value) for key, value in node.items() if not key.startswith('_')}
    return node


def _merge(base, over):
    """Dicts merge key by key; anything else (lists, numbers, text) is replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        merged = dict(base)
        for key, value in over.items():
            merged[key] = _merge(base[key], value) if key in base else value
        return merged
    return over


def load(genre_key: str, path) -> dict:
    """The resolved style for one genre key of youtuber/genres.json. An unknown key gets its parent's defaults
    when it is 'fear' or 'explainer', else the explainer's."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    genre = data['genres'].get(genre_key) or {'parent': genre_key if genre_key in data['parents'] else 'explainer'}
    style = _merge(data['defaults'], data['parents'].get(genre['parent'], {}))
    style = _merge(style, {key: value for key, value in genre.items() if key != 'parent'})
    return {**_strip(style), 'genre': genre_key, 'parent': genre['parent'], 'version': data['version']}


def get(style: dict, dotted: str, default=None):
    """style['long']['pace']['opening']['first_shot_max_s'] as get(style, 'long.pace.opening.first_shot_max_s')."""
    node = style
    for part in dotted.split('.'):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
```

## Appendix B. The cut planner's core (H1)

From the prototype. `sents` are sentences with times, `cues` stand in for clause boundaries, and `section_of` guesses the
section from the time; the real hook uses the word times, `quiet_near` and the segments' beats. `candidates` returns
`(time, kind, sentence)` rows; `SECTION_CPM`, `COST`, `MIN_SHOT`, `CAP` and `LEAD` are in `edit_style.json` as
`long.pace.sections`, `long.cut.boundary_cost`, the section minimums, `long.holds.cap_without_reason_s` and
`long.cut.on_line_lead_frames` / `picture_leads`.

```python
def plan(sents, cues, chapters, seed=0):
    rng = random.Random(seed)
    end = sents[-1]['end'] + 0.5
    cands = candidates(sents, cues, chapters)
    times = [c[0] for c in cands] + [end]
    n = len(cands)
    phase = rng.uniform(0, 6.28)

    def target(t):
        low, high = SECTION_CPM[section_of(t, chapters, end)]
        cpm = (low + high) / 2
        wave = 1 + 0.20 * math.sin(2 * math.pi * t / 38.0 + phase) + 0.08 * math.sin(2 * math.pi * t / 11.0)
        return 60.0 / cpm * wave

    best = [math.inf] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if best[i] == math.inf:
            continue
        want = target(times[i])
        for j in range(i + 1, n + 1):
            length = times[j] - times[i]
            if length < MIN_SHOT:
                continue
            if length > CAP:
                break
            kind = 'sentence' if j == n else cands[j][1]
            # Chapter starts must be cuts.
            crosses = any(times[i] < c['start'] - 1e-3 and c['start'] + 1e-3 < times[j] for c in chapters)
            if crosses:
                break
            cost = best[i] + ((length - want) / want) ** 2 + COST[kind]
            if cost < best[j]:
                best[j], back[j] = cost, i
    cuts, j = [], n
    while j > 0:
        j = back[j]
        if j < 0:
            raise SystemExit('no plan: loosen MIN_SHOT or CAP')
        cuts.append(j)
    cuts.reverse()
    shots = []
    for a, b in zip(cuts, cuts[1:] + [n]):
        t, kind, sentence = cands[a]
        mode = kind
        start = t
        if kind == 'sentence' and a:
            gap = t - sents[sentence - 1]['end'] if sentence else 0.0
            mode = 'lead' if (gap >= 0.75 and rng.random() < 0.25) else 'on_line'
            low, high = LEAD[mode]
            start = t - min(rng.uniform(low, high), max(0.0, gap - 0.1))
        shots.append({'start': snap(max(0.0, start)), 'kind': kind, 'mode': mode, 'sentence': sentence,
                      'section': section_of(t, chapters, end)})
    for shot, nxt in zip(shots, shots[1:] + [None]):
        shot['end'] = nxt['start'] if nxt else snap(end)
    return shots
```

## Appendix C. Small pure functions (H2, H4, H5, H7, H8, H10, H17)

```python
import random
import re


def vetoed(tags: str, terms) -> list[str]:
    """The veto terms found among a clip's comma-separated tags (whole tags or whole words; '-' reads as a space)."""
    text = ' ' + re.sub(r'[^a-z0-9]+', ' ', str(tags or '').lower()) + ' '
    return [term for term in terms if f" {re.sub(r'[^a-z0-9]+', ' ', term.lower()).strip()} " in text]


def spoken_at(label: str, words, start: float, end: float):
    """(first, last) time in start..end at which the label's own words are said: the shortest stretch of words that
    holds the most label tokens. None when the voice never says them: then the label is not shown."""
    clean = lambda text: re.sub(r'[^a-z0-9]', '', text.lower())
    want = {clean(part) for part in re.split(r'\W+', label) if clean(part)} - {'the', 'of', 'a', 'in', 'on', 'at'}
    inside = [(clean(w['word']), w['start'], w['end']) for w in words if start - 0.01 <= w['start'] < end]
    best = None
    for i in range(len(inside)):
        if inside[i][0] not in want: continue
        seen = set()
        for j in range(i, min(len(inside), i + 14)):
            if inside[j][0] in want and inside[j][0] not in seen:
                seen.add(inside[j][0])
                row = (len(seen), -(j - i), inside[i][1], inside[j][2])
                if best is None or row[:2] > best[:2]: best = row
    if best is None or best[0] * 2 < len(want): return None   # Less than half of the label is ever said.
    return best[2], best[3]


def label_hold(text: str, per_word=0.6, floor=1.5, plus=0.5, cap=7.0) -> float:
    return min(cap, max(floor, per_word * len(re.findall(r'\w+', text))) + plus)


def pause_after(line: str, following: str | None, kind: str, key: str, *, payoff_next: bool = False) -> float:
    """kind: 'thought' | 'sentence' | 'segment' | 'tension' | 'ellipsis'. Same line, same pause (seeded by its text).
    payoff_next: the next line is a payoff or ends a reveal segment. A fast follow never rushes that one."""
    rng = random.Random(key + line)
    low, high = {'thought': (0.25, 0.45), 'sentence': (0.45, 0.75), 'segment': (0.70, 1.00), 'tension': (0.55, 0.85),
                 'ellipsis': (0.70, 1.20)}[kind]
    first = (following or '').split()
    quick = first and (len(first) <= 5 or first[0].strip(',').lower() in ('and', 'but', 'so'))
    if kind == 'sentence' and quick and not payoff_next:
        low, high = 0.18, 0.30
    return round(rng.uniform(low, high), 2)


def type_step(text: str) -> int:
    """Milliseconds a letter: a whole number (ASS \\t takes no fractions), so that typing ends within 1.0 s."""
    return max(1, int(min(45, 1000 / max(1, len(text)))))


LIGHT = (('pause',), ('hold',), ('thin_music',), ('document_cut',), ('pause', 'hold'), ('hold', 'thin_music'),
         ('pause', 'document_cut'), ('plain',))


def treat_reveals(beats, minutes: float, key: str, *, full_per_10min: int = 2, gap: float = 90.0) -> list[dict]:
    """How each chill beat is played, decided from the script (the pause is recorded with the voice). beats, in order:
    {'at' (seconds, estimated from the words), 'strongest', 'victim', 'document' (a real page is at hand)}.
    'full' = build, hold, dip, dry voice and pause. The strongest is always full, the others while the ration and the
    gap allow; the rest get one or two elements, no combination twice while one is left. One pre-reveal burst a video,
    a boom on at most two beats, neither near a victim."""
    rng = random.Random(key)
    most = max(1, round(full_per_10min * minutes / 10))
    top = next((n for n, beat in enumerate(beats) if beat.get('strongest')), None)
    full = [] if top is None else [top]
    for n, beat in enumerate(beats):
        if len(full) < most and n not in full and all(abs(beat['at'] - beats[m]['at']) >= gap for m in full):
            full.append(n)
    loud = [n for n in full if not beats[n].get('victim')][:2]  # The strongest is first in the list.
    deck, rows, burst = rng.sample(LIGHT, len(LIGHT)), [], False
    for n, beat in enumerate(beats):
        safe = not beat.get('victim')
        if n in full:
            row = {'treatment': 'full', 'elements': ('build', 'hold', 'dip', 'dry_voice', 'pause')}
            row['boom_delay'] = round(rng.uniform(0.1, 0.6), 2) if n in loud else None
            row['burst'] = safe and not burst and n == (top if top is not None else full[0])
            burst = burst or row['burst']
        else:
            usable = [mix for mix in deck if beat.get('document') or 'document_cut' not in mix]
            mix = usable[0] if usable else ('plain',)
            if mix in deck:
                deck.remove(mix)
            row = {'treatment': 'light', 'elements': mix, 'boom_delay': None, 'burst': False}
        low, high = (1.7, 2.6) if n == top else (1.1, 1.8)
        row['pause'] = round(rng.uniform(low, high), 2) if 'pause' in row['elements'] else None
        rows.append(row)
    return rows


def box_share_cap(clips: int, runtime: float, full_frame_s: float, *, clip_s: float = 4.97, uses: int = 4) -> float:
    """The largest share of the video the corner box can fill when no host clip plays more than `uses` times. The
    full-frame turns play the same clips, so their seconds come off first."""
    return max(0.0, clips * clip_s * uses - full_frame_s) / runtime


WEAK = set('a an the of in on at to and but or his her their'.split())


def tidy_cues(cues, shortest=0.83, limit=42):
    """Cues under `shortest` seconds or of one word join the neighbour in the same sentence: the cue before when both
    fit on the line, else a word (or more) moves over from the cue before. A cue never ends on a weak word."""
    ends = lambda c: c['text'].rstrip().endswith(('.', '!', '?'))
    out = []
    for cue in cues:
        cue = dict(cue)
        if out and not ends(out[-1]):
            before = out[-1]
            short = cue['end'] - cue['start'] < shortest or len(cue['text'].split()) == 1
            if short and len(before['text']) + 1 + len(cue['text']) <= limit:
                before['text'] += ' ' + cue['text']; before['end'] = cue['end']; continue
            while len(before['text'].split()) > 2 and (short or before['text'].split()[-1].lower() in WEAK):
                words = before['text'].split()
                if len(words[-1]) + 1 + len(cue['text']) > limit: break
                share = (before['end'] - before['start']) * (len(words[-1]) + 1) / len(before['text'])
                before['text'], before['end'] = ' '.join(words[:-1]), before['end'] - share
                cue['text'], cue['start'] = words[-1] + ' ' + cue['text'], before['end']
                short = cue['end'] - cue['start'] < shortest or len(cue['text'].split()) == 1
        out.append(cue)
    return out


def pick_move(line: str, last: str | None, motives: dict, mix: dict, rng) -> str:
    said = ' ' + re.sub(r'[^a-z]+', ' ', line.lower()) + ' '
    named = [move for move in ('pull_out', 'tilt_down', 'tilt_up', 'pan', 'push_in') if any(f' {w} ' in said for w in motives[move])]
    for move in named:
        if move != last: return move, True
    pool = {'push_in': mix['push_in'], 'pull_out': mix['pull_out'], 'pan': mix['pan'], 'tilt_up': mix['tilt'] / 2, 'tilt_down': mix['tilt'] / 2}
    pool.pop(last, None)
    return rng.choices(list(pool), list(pool.values()))[0], False
```
