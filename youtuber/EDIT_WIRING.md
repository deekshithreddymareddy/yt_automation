# Wiring the edit modules (after INTEGRATION.md)

One plan for all five edit modules: cuts, cards, pictures, sound, check. The rules are in EDIT_STYLE.md, the numbers in
edit_style.json, the reasons per hook in EDIT_HOOKS.md. Where this file and EDIT_HOOKS.md differ, this file is right: its
code was run.

**Status: applied (22 December 2026).** Do not apply the patch again; where this note and the code differ, the code is right.

**The exact code was `youtuber/edit_wiring.patch`** (autopilot, longedit, presenter, mixer, shortmaker). It was made on the
main files of 22 Dec 13:37 (md5 at the end). Names below are functions, not line numbers.

    cd yt_shorts
    patch --dry-run --binary -p1 < youtuber/edit_wiring.patch     # Git Bash; must say no "FAILED"
    patch --binary -p1 < youtuber/edit_wiring.patch

If a hunk fails because a file changed, place that hunk by hand from the step below.

## 0. How it is built

- The main files never call the modules. They call one object, `edit` (`youtuber/edit_run.py`, class `Edit`), made once per
  video. `edit is None` means: today's code, unchanged. That is the case for explainers, the footage look, a broken
  edit_style.json, and `EDIT_STYLE=0` in the environment (the kill switch).
- Every method of `edit` catches its own errors, logs them, adds one line to `run['notes']` and gives back what the main file
  had before. So a broken module costs its own part of the edit, never the video.
- `edit.chapter(...)` returns the whole planned chapter or None. None means the chapter is edited the old way, all of it.
  There is no half-planned chapter.
- New arguments of main functions default to today's value, so tests/test_explainer_unchanged.py stays green.

What the modules agreed on (checked, and locked by tests/test_youtuber_edit_run.py):

| Thing | The one source |
|---|---|
| Pictures | the `Pictures` list of `_paint_chapter`: a path, a stock dict or None per sentence, real records in `.real`. None = the picture before stays. `files.same` is not used |
| Shots | studio_shots' dicts plus framing, camera, zoom, card, reason, burst, real |
| Word times | `edit.hear`: words moved once to the real pauses of the recording. Captions, labels, cards, cuts and the host read these. Doing it twice changes nothing |
| Pauses | `edit.pauses` REPLACES the list of `_chapter_lines`. `narrate` takes the longer of that and an ellipsis hold, so nothing is added twice |
| Reveals | `budget.treat_reveals`, once per video, keyed by the beat's `n`. Pauses, cuts, sound and voice read the same row |
| Pictures and text on screen | `budget.edit_budget`, one carry dict per video |
| Sound accents | `soundstyle.style_events` only. edit_budget does not count them |
| Host clips and box | one `HostState` per video |
| Repeats | one `Lookbook` per video |

## 1. Order

1. `youtuber/wiring.patch` (INTEGRATION.md), by the job that owns the main files. This plan's patch also
   applies on top of those of its hunks that still fit (tried). **It no longer applies cleanly**: 6 hunks
   fail on today's files and must be placed by hand: judge.py 1 (STIFF_1 / SPOKEN), longform.py 10-12 (`write_plan`),
   autopilot.py 6-7 (`chapters = voice_gate.run(chapters, plan)['chapters']` after the repeat check, and
   `chapters = self._voice_gate(run, engine, jdg, plan, chapters, case_file)` after the fact check). The two patches touch
   different functions, so the order is a habit, not a need; with it first, the edit plan sees the final script.
2. Steps 2-9 below, or the patch at once. Each step can go in alone: with a later step missing the earlier ones still work.
3. The tests of section 10, then one real video of 10 minutes, watched with sound.

## 2. longedit.py

| Function | Code | Replaces |
|---|---|---|
| `shot_look` | first line: `if shot.get('card'): return 'plain'` | nothing (cards have their colours; only grain is added) |
| `chapter_ass`, `_fear_ass` | new `labels=None, accents=None, tag=None`; rows are `fear_captions(plan, segments) if labels is None else labels`; `typewriter(row['text'], row.get('step') or TYPE_STEP)`; one word per subtitle in the accent red; the chapter tag ends after `tag` seconds | with an edit: `fear_captions` and `label_line` |
| `assemble` | new `duck=None, fade_out=3, fade_curve='', audio_kbps=192` | with an edit: `speech_duck(speech)` and the 3 s fade |
| `assemble_checked` | new `mix=None`: passes those four on, `correct_over` instead of LUFS_TOLERANCE, `step(finished, premix)` for the first correction | nothing by default |

Fallback: `mix` is None when soundstyle fails. Tests: test_explainer_unchanged, test_fear_look, test_integration_sound.

## 3. presenter.py

- `Stage.place(frame, at, amount, zoom=1.0)`: passes the zoom to `draw`. The render loop gives it the host shot's `zoom`, so
  two host shots in a row have two sizes.
- `_planned_camera(shot, levels)`, new, and `source = _planned_camera(shot, levels) or (Clip(...) if ... else Still(...))`.
  It imports `moves.camera_for` inside the function (moves reads presenter).

Fallback: a camera that fails gives today's Clip or Still for that shot. `presence`, `Clip`, `Still`, the grade and the
encoder are untouched. Tests: test_presenter, test_host, test_host_fear.

## 4. mixer.py and shortmaker.py

- mixer: `fault=None` in `pick_stock`, `_try_clip`, `take_spare`. Asked with the tags before the download and with the frames
  after it. A reason goes into the stock report like today's `contradicts`.
- shortmaker: `fault=None` in `pick_stock` and `_judge_stock`; `find_visuals` passes `_edit_fault(short, genre)` (guarded).

Fallback: `edit.fault` returns '' on an error: the clip is judged by today's checks only. Tests: test_fear_pictures,
test_wire_real_visuals, test_wire_shorts_real, test_fear_shorts.

## 5. autopilot.py: once per video (`_make_long`)

After `hosted = [...]`, before `_start_archive`:

    edit = self._edit_plan(run, plan, chapters, beats, case_file, wiki) if studio and fear else None
    if edit is not None:
        hosted = [edit.hosted(place, lines) for place, lines in enumerate(hosted)]

`_edit_plan` is new: a guarded import and `edit_run.start(...)`. It must come before the archive search, because no picture
is looked for where the host has the screen. It replaces `host_lines` (he no longer opens every chapter).

## 6. autopilot.py: pictures

- `_find_stock`, `_take_spare`: `edit=None`, passed on as `fault=edit.fault`.
- `_paint_chapter(edit=None)`: hosted sentences are not painted; `guard_hosts` is skipped; at the end
  `edit.repeats(files, wanted, number, again, matcher)`. `again` paints through `imagegen.paint_sentences` with the same
  safety checks. What still repeats becomes None, so the picture before it stays.
- `_make_long` passes `edit=edit` to both `submit` calls (scout and artist).
- `shot_seconds`: a card counts as 'other'. `painted_run`: a card neither counts nor ends a run.

`edit.repeats` is skipped in a rehearsal, like the other guards. Tests: test_integration_pictures, test_edit_dyatlov_fixes.

## 7. autopilot.py: voice and times (`_make_long`, chapter loop), in this order

    pauses = edit.pauses(chapter, pauses)                              # before narrate
    tail = edit.tail(narration, tail)                                  # last chapter; replaces FEAR_END_TAIL
    narration = edit.hear(index + 1, narration, samples, SAMPLE_RATE)  # right after read_wav, before any cue
    cues = edit.cues(cues, narration['words'], timeline['card'])       # before all_cues
    begin = elapsed                                                    # before elapsed += duration

After the loop: `write_wav(narration.wav)`, then `edit.voice(path, moments)`, then the gain from the loudness it returns. The
voice chain changes the level, so a gain measured before it would be wrong. `all_cues` is built again from `result['cues']`,
so the SRT and the burned subtitles are the same.

## 8. autopilot.py: the chapter (`_studio_chapter(edit=None, moments=(), offset=0.0)`)

    planned = edit.chapter(number, count, chapter, plan, narration, owners, cues, pictures, work,
                           moments=moments, offset=offset, turn=...) if edit is not None else None

`planned` holds shots, schedule, cues (SRT), burned (without the lines a card shows), labels, accents, tag and rows
(shots1.json). With it these are NOT called: `_opening_hosts`, `studio_shots`, `studio_holds`, `cap_holds`, `_film_stills`,
`host_schedule`, `shot_row`. With None they run as today, in the `else` branch.

Inside, in this order: cuts, shots, proposed cards and labels, the budget, drawn cards, the ending (last chapter), camera
moves, host zooms, host box, a check of the shot list, host clips, captions on the cuts. A card is drawn only after the
budget kept it.

Also here: `shown` skips cards (they have no 'stock' key) and lists a clip framed twice once.
Tests: test_autopilot, test_autopilot_studio_holds, test_fear_edit, test_youtuber_edit_run.

## 9. autopilot.py: sound and check

`_soundtrack(edit=None)`:

1. `beds, fear_sounds = edit.beds(...), edit.effects(...)` after `_music_beds`.
2. `sound_design_fear(...)` and `fit_to_pauses` and `quiet_cuts` as today.
3. `design = edit.design(...)` after `quiet_cuts`: each beat as its reveal is played, dips a phone still hears, few accents.
4. `effects = edit.ambience(...)` after `effects_track`.
5. `edit.safe_dips(...)` after `music_score`; when it answers, `music_score` runs once more. Music never stops.
6. `mix=edit.mix(speech)` to `assemble_checked`.

At the end of `_make_long`, after post1.txt: `edit.supply()`, `edit.check(...)` (writes edit1.json and edit-check1.txt),
`self._note(run, edit.notes())`. The check only writes notes; it never blocks a video. It takes about 1 minute for 3.4
minutes of video.

**voice.py, sounds.py, caption_rules.py: no edit.** The modules use their functions as they are. `inner_pause` and
caption_rules' important-word pick stay unused.

## 10. Guards of the main files: keep or drop

| Guard | With an edit |
|---|---|
| mixer.contradiction, modern_sights, in_period, footage.unfit | keep; `edit.fault` adds tags, graded brightness, puffer jackets |
| imagegen.twin_of, looks['seen'] | keep; the Lookbook adds stock against paintings and look-alikes |
| body_flags, fearcheck.scene_safe | keep, and used again for repaints |
| fit_to_pauses, quiet_cuts | keep; they run before `edit.design` |
| assemble's voice_windows | keep; `process_voice` only makes payoffs dry, it adds no second presence |
| assemble_checked's limiter and -14 LUFS | keep |
| guard_hosts, cap_holds, studio_holds, hold_real | dropped (cutplan sets the holds; a second framing breaks a painted run) |
| _opening_hosts, host_lines, host_schedule | dropped (host_plan) |
| fear_captions, label_line, FEAR_END_TAIL | dropped (screen_text, cards) |
| subtitle_cues with join_short | keep; `edit.cues` tidies its result |

All dropped ones stay in the files: explainers and the fallback need them.

## 11. Changes made to the modules for this

- moves.plan_moves leaves cards alone (they move by themselves).
- soundstyle.treat_design, new: the sound of a beat follows its reveal row (full, thin music, or plain).
- editcheck.shot_rows also writes camera, zoom and hash.
- screen_text.label_rows: "DECEMBER 4, 1872" over a voice that says "In December 1872" is now DECEMBER 1872. Before, the
  opening stamp was lost.
- edit_run.py is new.

## 12. Results

All on a scratch copy with the patch applied. The real main files were not changed.

- **27 main test files (610 tests)**: the same 7 failures with and without the patch. All 7 pass in the real project; the copy
  has no painter tokenizer.
- **A whole video**, 3:24, the real `_make_long` with the real Kokoro voice, host, renderer, music and mix. Faked: Claude, the
  painter (older paintings), the archive (4 cached files), no stock, no clip checker, no graphics card. It ended "ready".
  editcheck: 39 pass, 15 warnings, 4 fails. All 4 fails are about too few real pictures, which the test was given.
  Measured: no picture twice, no cut inside a word, every label on its spoken word, music never stops, -14.1 LUFS, true peak
  -1.4 dB, host box 12%, last word to end 14.5 s. Frames were looked at: stamp, chapter card, number card, host, end bed.
- **The same video with cuts, word times, pauses, voice, sound design, mix, labels, repeats and the check all made to fail**:
  it also ended "ready", edited the old way, with a note for each part.
- **All tests/test_youtuber_*.py**: 379 tests, OK, 2 skipped.

md5 of the files the patch was made on: autopilot b7257d31, longedit fbd1b536, presenter b78534d7, mixer c7327591,
shortmaker e3931cad.

## 13. Open

- Maps: `autopilot._story_places` reads the places from the story's Wikipedia article and passes them as `places=`. Places too
  far apart for one map get a map of one place. Look at the first map before trusting it.
- A picture that belongs to the next sentence can still come early, where a shot may not be held longer. X11 in the edit check
  counts it (a warning).
- H17a, enough real pictures: today only a note after the video. The gate before the script needs a cheap, titles-only
  archive call.
- Shorts get only the stock check. The splitter for Shorts (H14) is not built.
- The footage look (`_edit_chapter`, fear_scenes) and explainers are not wired; they are made as today.
- Cards for each item of a spoken list, and the 8-frame cross-fade between host clips, are not built.
- The host has 7 clips. More clips give more of him in a 20-minute video. The script must also speak to the viewer more.
- The test used old paintings and 4 photos of another story, so what is said there about AI share and dark shots does not
  judge the edit. No real story with stock clips, the clip checker and the graphics card has gone through this code yet.
